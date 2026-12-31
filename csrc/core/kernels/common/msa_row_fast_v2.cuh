// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// W5-MR: Zero-cuBLAS, zero-mutex, zero-atomicAdd fused MSARowAttentionWithPairBias
// kernels for shallow MSA (1 <= S <= 8, C_m=256, C_z=128, H=8, D=32, 16 <= L <= 1920).
//
// Included inside namespace tc2::trunk::mr_v2 of msa_row_fast_v2_tu.cu.
// Guarantees:
//   - Zero cuBLAS / ScopedCublasHandle / mutex / cudaMemsetAsync / atomicAdd.
//   - Zero dynamic SMEM > 48 KiB (all kernels <= 43.1 KiB static SMEM, 0 cudaFuncSetAttribute).
//   - Exact AF2-Multimer 16-bit BF16 math: global cross-warp max + round_bf16(expf),
//     exact 0-ULP BF16 row dropout (keep_u8[i, c], keep_rate_ptr), NaN-safe physical pad
//     and logical MSA mask semantics (incl. all-logically-masked 1/n_phys & singleton live).
//   - 0 B stack frame and 0 B local spills across sm_80/86/89/90a/120a.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace tc2::trunk::mr_v2 {

constexpr int kCm = 256;
constexpr int kCz = 128;
constexpr int kHeads = 8;
constexpr int kDh = 32;
constexpr int kMaxShallowMsa = 8;
constexpr float kLogitClip = 1e8f;
constexpr float kMaskBias = -1e9f;
constexpr float kAttnScale = 0.17677669529663689f;  // 1 / sqrt(32)

// ============================================================================
// Device PTX & Math Helpers (isolated inside namespace mr_v2)
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float round_bf16(float x) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;\n" : "=r"(r) : "f"(x));
  return __uint_as_float(r << 16);
}

__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

__device__ __forceinline__ uint32_t sanitize_bf16x2(uint32_t v) {
  const float lo = bf16_lo(v);
  const float hi = bf16_hi(v);
  return pack_bf16x2(isfinite(lo) ? lo : 0.0f, isfinite(hi) ? hi : 0.0f);
}

__device__ __forceinline__ uint4 sanitize_u4_bf16(uint4 v) {
  return make_uint4(
      sanitize_bf16x2(v.x), sanitize_bf16x2(v.y),
      sanitize_bf16x2(v.z), sanitize_bf16x2(v.w));
}

__device__ __forceinline__ float fast_expf(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x * 1.4426950408889634f));
  return r;
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ bool seq_ok(int i, const uint8_t* __restrict__ seq_mask) {
  return (seq_mask == nullptr) || (seq_mask[i] != 0);
}

__device__ __forceinline__ bool msa_ok(int s, int i, int L, const uint8_t* __restrict__ msa_mask) {
  return (msa_mask == nullptr) || (msa_mask[static_cast<int64_t>(s) * L + i] != 0);
}

__device__ __forceinline__ float bf16_drop_fwd(float x_bf16, bool keep, float kr_bf16) {
  if (!keep) return 0.0f;
  return round_bf16(__fdiv_rn(x_bf16, kr_bf16));
}

__device__ __forceinline__ float bf16_drop_bwd(float g_bf16, bool keep, float kr_bf16) {
  if (!keep) return 0.0f;
  return round_bf16(__fdiv_rn(g_bf16, kr_bf16));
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

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
      : "=r"(r[0]), "=r"(r[1])
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t (&r)[2], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
      : "=r"(r[0]), "=r"(r[1])
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

template <int ROW_CHUNKS>
__device__ __forceinline__ int swz(int row, int c8) {
  constexpr int kMask = (ROW_CHUNKS >= 8) ? 7 : (ROW_CHUNKS - 1);
  return row * ROW_CHUNKS + (c8 ^ (row & kMask));
}

__device__ __forceinline__ void cp_async_16b_z(uint32_t dst_smem, const void* src_gmem, bool pred) {
  uint32_t sz = pred ? 16u : 0u;
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(dst_smem), "l"(src_gmem), "r"(sz) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// Prepacked 1x per fwd/bwd inside mr_v2_ln_m_kernel (blockIdx.x == 0).
// Eliminates redundant O(L) byte mask scans & __ballot_sync loops across 1,521+ CTAs!
struct alignas(256) MrMaskMeta {
  uint32_t seq_bits[64];
  uint32_t live_bits[kMaxShallowMsa][64];
  int32_t n_phys;
  int32_t n_live[kMaxShallowMsa];
  uint32_t all_unmasked;
};

__device__ __forceinline__ uint32_t meta_full_word(int k0, int L) {
  if (k0 >= L) return 0u;
  const int rem = L - k0;
  return (rem >= 32) ? 0xffffffffu : ((1u << rem) - 1u);
}

__device__ __forceinline__ uint32_t meta_seq_word(
    const MrMaskMeta* __restrict__ meta, int k0, int L, bool all_ok) {
  return all_ok ? meta_full_word(k0, L) : __ldg(&meta->seq_bits[k0 >> 5]);
}

__device__ __forceinline__ uint32_t meta_live_word(
    const MrMaskMeta* __restrict__ meta, int s, int k0, int L, bool all_ok) {
  return all_ok ? meta_full_word(k0, L) : __ldg(&meta->live_bits[s][k0 >> 5]);
}

__device__ __forceinline__ bool meta_seq_ok(
    const MrMaskMeta* __restrict__ meta, int k, int L, bool all_ok) {
  if (k >= L) return false;
  return all_ok || (((__ldg(&meta->seq_bits[k >> 5]) >> (k & 31)) & 1u) != 0u);
}

__device__ __forceinline__ bool meta_live_ok(
    const MrMaskMeta* __restrict__ meta, int s, int k, int L, bool all_ok) {
  if (k >= L) return false;
  return all_ok || (((__ldg(&meta->live_bits[s][k >> 5]) >> (k & 31)) & 1u) != 0u);
}

__device__ __forceinline__ uint32_t meta_half_word(
    const uint32_t* __restrict__ bits, int base16, int L, bool all_ok) {
  if (base16 >= L) return 0u;
  if (all_ok) {
    const int rem = L - base16;
    return (rem >= 16) ? 0xffffu : ((1u << rem) - 1u);
  }
  return (__ldg(&bits[base16 >> 5]) >> (base16 & 16)) & 0xffffu;
}

__device__ __forceinline__ void load_pb_pair(
    const __nv_bfloat16* row_ptr, int k0, bool even_L, bool p0, bool p1,
    float* out0, float* out1) {
  if (even_L && (p0 || p1)) {
    const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(row_ptr + k0));
    *out0 = p0 ? bf16_lo(v) : 0.0f;
    *out1 = p1 ? bf16_hi(v) : 0.0f;
  } else {
    *out0 = p0 ? bf16_to_f32(__ldg(row_ptr + k0)) : 0.0f;
    *out1 = p1 ? bf16_to_f32(__ldg(row_ptr + k0 + 1)) : 0.0f;
  }
}

__device__ __forceinline__ void count_row_keys(
    int s, int L, int lane,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int* out_n_phys, int* out_n_live) {
  if (seq_mask == nullptr && msa_mask == nullptr) {
    *out_n_phys = L;
    *out_n_live = L;
    return;
  }
  int np = 0, nl = 0;
  for (int base = 0; base < L; base += 32) {
    const int k = base + lane;
    const bool p = (k < L) && seq_ok(k, seq_mask);
    const bool l = p && msa_ok(s, k, L, msa_mask);
    np += __popc(__ballot_sync(0xffffffffu, p));
    nl += __popc(__ballot_sync(0xffffffffu, l));
  }
  *out_n_phys = np;
  *out_n_live = nl;
}

// ============================================================================
// 1. Tensor-Core SMEM-Transposed pair_ln_proj_fwd: Z[L,L,128] -> pb[8,L,L] BF16
//    Grid: (L, ceil(L / 64)), 128 threads (4 warps x 16 j's each).
//    Fuses LN(Z) -> BF16 sXn[4][16,128] -> mma.sync.m16n8k16([16,128]@[128,8])!
//    Zero head shuffles, zero sW4 bank conflicts, coalesced uint4 R/W!
// ============================================================================

__global__ void __launch_bounds__(128, 4) mr_v2_pair_ln_proj_fwd_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w_feat2d,  // [128, 8]
    __nv_bfloat16* __restrict__ pair_bias,       // [8, L, L]
    const MrMaskMeta* __restrict__ meta,
    int L, float eps) {
  __shared__ uint4 sXn[4][16 * 16];            // 16 KiB ([4 warps][16 j, 128 c] bf16)
  __shared__ uint4 sWt[8 * 16];                // 2 KiB ([8 h, 128 c] bf16)
  __shared__ __nv_bfloat16 sOut[kHeads][64];   // 1 KiB

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = lane & 7;
  const int bt_k8 = (lane >> 3) & 1;

  // Transpose w_feat2d[128, 8] -> swizzled sWt[8, 128] BF16 (1 uint4 LDG.E.128 per thread!).
  uint16_t* sWt_u16 = reinterpret_cast<uint16_t*>(sWt);
  {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_feat2d) + tid);
    const uint32_t wp[4] = {wv.x, wv.y, wv.z, wv.w};
    const int c_off = tid & 7;
    const int c_blk = tid >> 3;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      sWt_u16[swz<16>(p * 2 + 0, c_blk) * 8 + c_off] = static_cast<uint16_t>(wp[p] & 0xffffu);
      sWt_u16[swz<16>(p * 2 + 1, c_blk) * 8 + c_off] = static_cast<uint16_t>(wp[p] >> 16);
    }
  }

  const int i = blockIdx.x;
  if (i >= L) return;
  const int j0 = blockIdx.y * 64;
  const int j_cnt = min(64, L - j0);
  if (j_cnt <= 0) return;

  const bool all_ok = (__ldg(&meta->all_unmasked) != 0u);
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_i_base = static_cast<int64_t>(i) * L;
  if (!meta_seq_ok(meta, i, L, all_ok)) {
    const __nv_bfloat16 z0 = f32_to_bf16(0.0f);
    #pragma unroll
    for (int hh = warp_id; hh < kHeads; hh += 4) {
      __nv_bfloat16* dst = pair_bias + static_cast<int64_t>(hh) * T + row_i_base + j0;
      if (lane < j_cnt) dst[lane] = z0;
      if (lane + 32 < j_cnt) dst[lane + 32] = z0;
    }
    return;
  }

  // Each warp computes LN(Z) for 16 j's (2 j's/iter x 8 iters) with 2-way z_in prefetch!
  const int hw = lane >> 4;
  const int c8 = lane & 15;
  const uint32_t hw_mask = hw ? 0xffff0000u : 0x0000ffffu;
  const float4 sc0 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8 * 2 + 0);
  const float4 sc1 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8 * 2 + 1);
  const float4 of0 = __ldg(reinterpret_cast<const float4*>(ln_offset) + c8 * 2 + 0);
  const float4 of1 = __ldg(reinterpret_cast<const float4*>(ln_offset) + c8 * 2 + 1);
  const int wj0 = warp_id * 16;
  const uint32_t wj_bits =
      meta_half_word(meta->seq_bits, j0 + wj0, L, all_ok);

  auto load_z = [&](int it) -> uint4 {
    const int j_loc = it * 2 + hw;
    const int j = j0 + wj0 + j_loc;
    const bool ok = (j < L) && (((wj_bits >> j_loc) & 1u) != 0u);
    return ok ? *reinterpret_cast<const uint4*>(z_in + (row_i_base + j) * kCz + c8 * 8)
              : make_uint4(0u, 0u, 0u, 0u);
  };

  uint4 u_cur = load_z(0);
  #pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int j_loc = it * 2 + hw;
    const bool ok = (j0 + wj0 + j_loc < L) && (((wj_bits >> j_loc) & 1u) != 0u);
    const uint4 u = u_cur;
    if (it + 1 < 8) u_cur = load_z(it + 1);
    if (!ok) {
      sXn[warp_id][swz<16>(j_loc, c8)] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    float v[8] = {bf16_lo(u.x), bf16_hi(u.x), bf16_lo(u.y), bf16_hi(u.y),
                  bf16_lo(u.z), bf16_hi(u.z), bf16_lo(u.w), bf16_hi(u.w)};
    float sum = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
    sum += __shfl_xor_sync(hw_mask, sum, 1);
    sum += __shfl_xor_sync(hw_mask, sum, 2);
    sum += __shfl_xor_sync(hw_mask, sum, 4);
    sum += __shfl_xor_sync(hw_mask, sum, 8);
    const float mean = sum * (1.0f / 128.0f);

    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { float d = v[e] - mean; v[e] = d; var += d * d; }
    var += __shfl_xor_sync(hw_mask, var, 1);
    var += __shfl_xor_sync(hw_mask, var, 2);
    var += __shfl_xor_sync(hw_mask, var, 4);
    var += __shfl_xor_sync(hw_mask, var, 8);
    const float rstd = rsqrtf(var * (1.0f / 128.0f) + eps);

    sXn[warp_id][swz<16>(j_loc, c8)] = make_uint4(
        pack_bf16x2(v[0] * rstd * sc0.x + of0.x, v[1] * rstd * sc0.y + of0.y),
        pack_bf16x2(v[2] * rstd * sc0.z + of0.z, v[3] * rstd * sc0.w + of0.w),
        pack_bf16x2(v[4] * rstd * sc1.x + of1.x, v[5] * rstd * sc1.y + of1.y),
        pack_bf16x2(v[6] * rstd * sc1.z + of1.z, v[7] * rstd * sc1.w + of1.w));
  }
  __syncthreads();  // Ensures sWt is visible to all warps (sXn is warp-private!).

  // Tensor-Core projection [16, 128] @ [128, 8] -> 8 heads simultaneously!
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  #pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    uint32_t af[4], b0[2];
    ldmatrix_x4(af, smem_u32(&sXn[warp_id][swz<16>(lm_r, kk * 2 + lm_c8)]));
    ldmatrix_x2(b0, smem_u32(&sWt[swz<16>(bt_n, kk * 2 + bt_k8)]));
    mma_m16n8k16_bf16(acc, af, b0, acc);
  }
  sOut[2 * t + 0][wj0 + g]     = f32_to_bf16(acc[0]);
  sOut[2 * t + 1][wj0 + g]     = f32_to_bf16(acc[1]);
  sOut[2 * t + 0][wj0 + g + 8] = f32_to_bf16(acc[2]);
  sOut[2 * t + 1][wj0 + g + 8] = f32_to_bf16(acc[3]);
  __syncthreads();

  // Coalesced 128 B/head store (uint4 fast path when 16B-aligned full tile, else coalesced 2B).
  #pragma unroll
  for (int hh = warp_id; hh < kHeads; hh += 4) {
    __nv_bfloat16* dst = pair_bias + static_cast<int64_t>(hh) * T + row_i_base + j0;
    if (j_cnt == 64 && (reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) {
      if (lane < 8) {
        *reinterpret_cast<uint4*>(dst + lane * 8) =
            *reinterpret_cast<const uint4*>(&sOut[hh][lane * 8]);
      }
    } else {
      if (lane < j_cnt) dst[lane] = sOut[hh][lane];
      if (lane + 32 < j_cnt) dst[lane + 32] = sOut[hh][lane + 32];
    }
  }
}

// ============================================================================
// 2. Split 1x LN(M_in) + Pure cp.async QKVG Tensor-Core GEMM
// ============================================================================

// ============================================================================
// 2a. Coalesced 1x GUARD_NONFINITE_MASKED LayerNorm(M_in) -> mn (0 extra scratch!)
//     Reuses dead og (FWD) or dead dwa (BWD). Eliminates 16x redundant LN!
// ============================================================================

__device__ __forceinline__ uint32_t nz4_bits(uint32_t v, int shift) {
  const uint32_t nz = ~__vcmpeq4(v, 0u);
  return (((nz & 0x00000001u)      ) |
          ((nz & 0x00000100u) >> 7 ) |
          ((nz & 0x00010000u) >> 14) |
          ((nz & 0x01000000u) >> 21)) << shift;
}

__device__ __forceinline__ uint32_t pack_32_nz(const uint8_t* p, int vn) {
  if (p == nullptr) return (vn >= 32) ? 0xffffffffu : ((1u << vn) - 1u);
  if (vn == 32 && ((reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL)) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 16);
    return nz4_bits(a.x, 0) | nz4_bits(a.y, 4) | nz4_bits(a.z, 8) | nz4_bits(a.w, 12) |
           nz4_bits(b.x, 16) | nz4_bits(b.y, 20) | nz4_bits(b.z, 24) | nz4_bits(b.w, 28);
  }
  uint32_t m = 0u;
  if (((reinterpret_cast<uintptr_t>(p) & 3ULL) == 0ULL)) {
    int i = 0;
    for (; i + 4 <= vn; i += 4) {
      m |= nz4_bits(*reinterpret_cast<const uint32_t*>(p + i), i);
    }
    for (; i < vn; ++i) {
      if (p[i] != 0) m |= (1u << i);
    }
    return m;
  }
  for (int i = 0; i < vn; ++i) {
    if (p[i] != 0) m |= (1u << i);
  }
  return m;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// Shared block-0 mask bitmask packer (used by mr_v2_ln_m_kernel, fused ln_qkvg, and drop_bwd_pack_meta).
__device__ __forceinline__ void pack_mr_mask_meta_block0(
    MrMaskMeta* __restrict__ meta,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L, int tid, int warp_id, int lane) {
  if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && meta != nullptr) {
    const int n_words = (L + 31) >> 5;
    if (warp_id == 0) {
      int np = 0;
      for (int w = lane; w < n_words; w += 32) {
        const int k0 = w << 5;
        const int vn = min(32, L - k0);
        const uint32_t bp = pack_32_nz(seq_mask ? (seq_mask + k0) : nullptr, vn);
        meta->seq_bits[w] = bp;
        np += __popc(bp);
      }
      np = warp_sum_i32(np);
      if (lane == 0) meta->n_phys = np;
    }
    __syncthreads();
    for (int s = warp_id; s < S; s += 4) {
      int nl = 0;
      for (int w = lane; w < n_words; w += 32) {
        const int k0 = w << 5;
        const int vn = min(32, L - k0);
        const uint32_t bm =
            pack_32_nz(msa_mask ? (msa_mask + static_cast<int64_t>(s) * L + k0) : nullptr, vn);
        const uint32_t bl = meta->seq_bits[w] & bm;
        meta->live_bits[s][w] = bl;
        nl += __popc(bl);
      }
      nl = warp_sum_i32(nl);
      if (lane == 0) meta->n_live[s] = nl;
    }
    __syncthreads();
    if (tid == 0) {
      bool all_ok = (meta->n_phys == L);
      for (int s = 0; s < S; ++s) all_ok = all_ok && (meta->n_live[s] == L);
      meta->all_unmasked = all_ok ? 1u : 0u;
    }
  }
}

__global__ void __launch_bounds__(128, 4) mr_v2_pack_meta_only_kernel(
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    MrMaskMeta* __restrict__ meta,
    int S, int L) {
  const int tid = threadIdx.x;
  pack_mr_mask_meta_block0(meta, seq_mask, msa_mask, S, L, tid, tid >> 5, tid & 31);
}

// Fused 1x GUARD_NONFINITE_MASKED LayerNorm(M_in) + pure cp.async QKVG GEMM (S=2 fast path).
// Eliminates mr_v2_ln_m_kernel launch and mn HBM roundtrip (16 KiB static SMEM).
template <bool PACK_META>
__global__ void __launch_bounds__(128, 4) mr_v2_ln_qkvg_s2_fwd_kernel(
    const __nv_bfloat16* __restrict__ m_in,    // [S*L, 256]
    const float* __restrict__ ln_scale,        // [256]
    const float* __restrict__ ln_offset,       // [256]
    const __nv_bfloat16* __restrict__ w_qkvg,  // [4, 256, 256]
    __nv_bfloat16* __restrict__ qkvg,          // [4, S*L, 256]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    MrMaskMeta* __restrict__ meta,
    int S, int L, float eps) {
  __shared__ uint4 sXn[16 * 32];   // [16, 256] bf16 = 8 KiB (4 panels of [16, 64])
  __shared__ uint4 sW[2][32 * 8];  // [32, 64] x 2 = 8 KiB (total 16 KiB!)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;

  if constexpr (PACK_META) {
    pack_mr_mask_meta_block0(meta, seq_mask, msa_mask, S, L, tid, warp_id, lane);
  }

  const int M = S * L;
  const int m0 = blockIdx.x * 16;
  const int n0 = blockIdx.y * 64;
  const int p_idx = blockIdx.z;
  const __nv_bfloat16* w_base = w_qkvg + static_cast<int64_t>(p_idx) * (kCm * kCm) + n0;

  for (int rl = warp_id; rl < 16; rl += 4) {
    const int row = m0 + rl;
    uint32_t out[4] = {0u, 0u, 0u, 0u};
    if (row < M) {
      const int s = row / L;
      const int i = row - s * L;
      if (seq_ok(i, seq_mask)) {
        const bool m_ok = msa_ok(s, i, L, msa_mask);
        const uint4 xv = *reinterpret_cast<const uint4*>(
            m_in + static_cast<int64_t>(row) * kCm + lane * 8);
        const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
        float vals[8];
        float sum = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          float v = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
          if (!m_ok && !isfinite(v)) v = 0.0f;
          vals[e] = v;
          sum += v;
        }
        const float mean = warp_sum(sum) * (1.0f / 256.0f);
        float var = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
        const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int c = lane * 8 + q * 2;
          out[q] = pack_bf16x2(
              vals[q * 2 + 0] * rstd * __ldg(ln_scale + c) + __ldg(ln_offset + c),
              vals[q * 2 + 1] * rstd * __ldg(ln_scale + c + 1) + __ldg(ln_offset + c + 1));
        }
      }
    }
    sXn[(lane >> 3) * (16 * 8) + swz<8>(rl, lane & 7)] = make_uint4(out[0], out[1], out[2], out[3]);
  }
  __syncthreads();

  auto issue_w = [&](int buf, int k0) {
    #pragma unroll
    for (int idx = tid; idx < 32 * 8; idx += 128) {
      const int kr = idx >> 3;
      const int c8 = idx & 7;
      cp_async_16b_z(
          smem_u32(&sW[buf][swz<8>(kr, c8)]),
          w_base + static_cast<int64_t>(k0 + kr) * kCm + c8 * 8, true);
    }
    cp_async_commit();
  };

  float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  issue_w(0, 0);
  #pragma unroll
  for (int st = 0; st < 8; ++st) {
    const int cur = st & 1;
    if (st + 1 < 8) {
      issue_w(cur ^ 1, (st + 1) * 32);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    const int k0 = st * 32;
    const int panel = k0 >> 6;
    const int kc_base = (k0 & 32) >> 3;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4], bf[4];
      ldmatrix_x4(af, smem_u32(&sXn[panel * (16 * 8) + swz<8>(lm_r, kc_base + kk * 2 + lm_c8)]));
      ldmatrix_x4_trans(bf, smem_u32(&sW[cur][swz<8>(kk * 16 + lm_r, warp_id * 2 + lm_c8)]));
      uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
      mma_m16n8k16_bf16(acc[0], af, b0, acc[0]);
      mma_m16n8k16_bf16(acc[1], af, b1, acc[1]);
    }
    __syncthreads();
  }

  uint32_t* sOut_u32 = reinterpret_cast<uint32_t*>(sW[0]);
  #pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int c_loc = warp_id * 16 + q * 8 + 2 * t;
    sOut_u32[g * 32 + (c_loc >> 1)] = pack_bf16x2(acc[q][0], acc[q][1]);
    sOut_u32[(g + 8) * 32 + (c_loc >> 1)] = pack_bf16x2(acc[q][2], acc[q][3]);
  }
  __syncthreads();
  __nv_bfloat16* dst = qkvg + static_cast<int64_t>(p_idx) * (static_cast<int64_t>(M) * kCm) + n0;
  const uint4* sOut4 = reinterpret_cast<const uint4*>(sW[0]);
  const int rl = tid >> 3;
  const int c8 = tid & 7;
  const int row = m0 + rl;
  if (row < M) {
    *reinterpret_cast<uint4*>(dst + static_cast<int64_t>(row) * kCm + c8 * 8) = sOut4[tid];
  }
}

__global__ void __launch_bounds__(128, 8) mr_v2_ln_m_kernel(
    const __nv_bfloat16* __restrict__ m_in,
    __nv_bfloat16* __restrict__ mn_out,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    MrMaskMeta* __restrict__ meta,
    int S, int L, float eps) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  // Block 0 packs seq_mask & all S rows' msa_mask ONCE in parallel via uint4 + __vcmpeq4!
  if (blockIdx.x == 0 && meta != nullptr) {
    const int n_words = (L + 31) >> 5;
    if (warp_id == 0) {
      int np = 0;
      for (int w = lane; w < n_words; w += 32) {
        const int k0 = w << 5;
        const int vn = min(32, L - k0);
        const uint32_t bp = pack_32_nz(seq_mask ? (seq_mask + k0) : nullptr, vn);
        meta->seq_bits[w] = bp;
        np += __popc(bp);
      }
      np = warp_sum_i32(np);
      if (lane == 0) meta->n_phys = np;
    }
    __syncthreads();
    for (int s = warp_id; s < S; s += 4) {
      int nl = 0;
      for (int w = lane; w < n_words; w += 32) {
        const int k0 = w << 5;
        const int vn = min(32, L - k0);
        const uint32_t bm =
            pack_32_nz(msa_mask ? (msa_mask + static_cast<int64_t>(s) * L + k0) : nullptr, vn);
        const uint32_t bl = meta->seq_bits[w] & bm;
        meta->live_bits[s][w] = bl;
        nl += __popc(bl);
      }
      nl = warp_sum_i32(nl);
      if (lane == 0) meta->n_live[s] = nl;
    }
    __syncthreads();
    if (tid == 0) {
      bool all_ok = (meta->n_phys == L);
      for (int s = 0; s < S; ++s) all_ok = all_ok && (meta->n_live[s] == L);
      meta->all_unmasked = all_ok ? 1u : 0u;
    }
  }
  const int M = S * L;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= M) return;
  const int s = row / L;
  const int i = row - s * L;
  const int64_t off = static_cast<int64_t>(row) * kCm + lane * 8;
  if (!seq_ok(i, seq_mask)) {
    *reinterpret_cast<uint4*>(mn_out + off) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const bool m_ok = msa_ok(s, i, L, msa_mask);
  const uint4 xv = *reinterpret_cast<const uint4*>(m_in + off);
  const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
  float vals[8];
  float sum = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    float v = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
    if (!m_ok && !isfinite(v)) v = 0.0f;
    vals[e] = v;
    sum += v;
  }
  const float mean = warp_sum(sum) * (1.0f / 256.0f);
  float var = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
  const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
  uint32_t out[4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = lane * 8 + q * 2;
    out[q] = pack_bf16x2(
        vals[q * 2 + 0] * rstd * __ldg(ln_scale + c) + __ldg(ln_offset + c),
        vals[q * 2 + 1] * rstd * __ldg(ln_scale + c + 1) + __ldg(ln_offset + c + 1));
  }
  *reinterpret_cast<uint4*>(mn_out + off) = make_uint4(out[0], out[1], out[2], out[3]);
}

// ============================================================================
// 2b. Pure cp.async QKVG Tensor-Core GEMM (BM=16, BN=64, BK=32, 0 cuBLAS!)
//     Grid: (ceil(M / 16), 4, 4) -> 400 CTAs @ M=400, 10 KiB SMEM!
// ============================================================================

__global__ void __launch_bounds__(128, 4) mr_v2_qkvg_gemm_kernel(
    const __nv_bfloat16* __restrict__ mn,      // [S*L, 256]
    const __nv_bfloat16* __restrict__ w_qkvg,  // [4, 256, 256]
    __nv_bfloat16* __restrict__ qkvg,          // [4, S*L, 256]
    int M) {
  __shared__ uint4 sA[2][16 * 4];  // [16, 32] x 2 = 2 KiB
  __shared__ uint4 sW[2][32 * 8];  // [32, 64] x 2 = 8 KiB (total 10 KiB!)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;

  const int m0 = blockIdx.x * 16;
  const int n0 = blockIdx.y * 64;
  const int p_idx = blockIdx.z;
  const __nv_bfloat16* w_base = w_qkvg + static_cast<int64_t>(p_idx) * (kCm * kCm) + n0;

  auto issue = [&](int buf, int k0) {
    if (tid < 16 * 4) {
      const int r = tid >> 2;
      const int c8 = tid & 3;
      const int row = m0 + r;
      const bool ok = (row < M);
      cp_async_16b_z(
          smem_u32(&sA[buf][swz<4>(r, c8)]),
          mn + static_cast<int64_t>(ok ? row : 0) * kCm + k0 + c8 * 8, ok);
    }
    #pragma unroll
    for (int idx = tid; idx < 32 * 8; idx += 128) {
      const int kr = idx >> 3;
      const int c8 = idx & 7;
      cp_async_16b_z(
          smem_u32(&sW[buf][swz<8>(kr, c8)]),
          w_base + static_cast<int64_t>(k0 + kr) * kCm + c8 * 8, true);
    }
    cp_async_commit();
  };

  float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  issue(0, 0);
  #pragma unroll
  for (int st = 0; st < 8; ++st) {
    const int cur = st & 1;
    if (st + 1 < 8) {
      issue(cur ^ 1, (st + 1) * 32);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4], bf[4];
      ldmatrix_x4(af, smem_u32(&sA[cur][swz<4>(lm_r, kk * 2 + lm_c8)]));
      ldmatrix_x4_trans(bf, smem_u32(&sW[cur][swz<8>(kk * 16 + lm_r, warp_id * 2 + lm_c8)]));
      uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
      mma_m16n8k16_bf16(acc[0], af, b0, acc[0]);
      mma_m16n8k16_bf16(acc[1], af, b1, acc[1]);
    }
    __syncthreads();
  }

  uint32_t* sOut_u32 = reinterpret_cast<uint32_t*>(sW[0]);  // [16][32] uint32 = 2 KiB
  #pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int c_loc = warp_id * 16 + q * 8 + 2 * t;
    sOut_u32[g * 32 + (c_loc >> 1)] = pack_bf16x2(acc[q][0], acc[q][1]);
    sOut_u32[(g + 8) * 32 + (c_loc >> 1)] = pack_bf16x2(acc[q][2], acc[q][3]);
  }
  __syncthreads();
  __nv_bfloat16* dst = qkvg + static_cast<int64_t>(p_idx) * (static_cast<int64_t>(M) * kCm) + n0;
  const uint4* sOut4 = reinterpret_cast<const uint4*>(sW[0]);
  const int rl = tid >> 3;
  const int c8 = tid & 7;
  const int row = m0 + rl;
  if (row < M) {
    *reinterpret_cast<uint4*>(dst + static_cast<int64_t>(row) * kCm + c8 * 8) = sOut4[tid];
  }
}

// Legacy mr_v2_ln_qkvg_fwd_kernel removed in v3 (superseded by 2a + 2b).

// ============================================================================
// 3. Fused 8-Warp 2-Pass Global-Max Attention + Gate Forward (0 atomics!)
//    TPW=1 (L<=256), TPW=2 (L<=512), TPW=3 (L<=768), TPW=0 (L>768).
//    Exact round_bf16(fast_expf(sc - m_global)) parity, NaN-safe, all-masked 1/n_phys.
// ============================================================================

template <int TPW>
__global__ void __launch_bounds__(256, 2) mr_v2_attn_gate_fwd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    const __nv_bfloat16* __restrict__ pair_bias,  // [8, L, L]
    __nv_bfloat16* __restrict__ O_gated,
    const MrMaskMeta* __restrict__ meta,
    int S, int L) {
  __shared__ uint4 sK[8][32 * 4];            // 16 KiB (reused as sRed[8][16][32] = 16 KiB!)
  __shared__ uint4 sV[8][32 * 4];            // 16 KiB
  __shared__ __nv_bfloat16 sPB[8][16][32];   // 8 KiB coalesced uint4 cp.async PB tile
  __shared__ float sMax[8][16];              // 512 B
  __shared__ float sLsum[8][16];             // 512 B (total 41.0 KiB static SMEM!)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int sh = blockIdx.y;
  const int s = sh >> 3;
  const int h = sh & 7;
  const int q_blk = blockIdx.x * 16;
  // Fast path guarantees S<=8, L<=1920 -> T<=3.69M, h*T<=25.8M, s_row_base*kCm<=3.93M.
  const int T = L * L;
  const int s_row_base = s * L;
  const int hd_off = h * kDh;
  const bool even_L = ((L & 1) == 0);

  const bool all_ok = (__ldg(&meta->all_unmasked) != 0u);
  const int n_phys = all_ok ? L : __ldg(&meta->n_phys);
  const int n_live = all_ok ? L : __ldg(&meta->n_live[s]);
  const bool all_log_masked = (n_phys > 0) && (n_live == 0);

  const int r_lo = q_blk + g;
  const int r_hi = r_lo + 8;
  const bool lo_ok = meta_seq_ok(meta, r_lo, L, all_ok);
  const bool hi_ok = meta_seq_ok(meta, r_hi, L, all_ok);
  const bool lo_msa = lo_ok && meta_live_ok(meta, s, r_lo, L, all_ok);
  const bool hi_msa = hi_ok && meta_live_ok(meta, s, r_hi, L, all_ok);

  if (n_phys == 0) {
    if (warp_id == 0) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        if (r_lo < L) *reinterpret_cast<uint32_t*>(O_gated + (s_row_base + r_lo) * kCm + hd_off + d0) = 0u;
        if (r_hi < L) *reinterpret_cast<uint32_t*>(O_gated + (s_row_base + r_hi) * kCm + hd_off + d0) = 0u;
      }
    }
    return;
  }

  if (all_log_masked) {
    if (warp_id == 0) {
      const float inv_p = round_bf16(1.0f / static_cast<float>(n_phys));
      float acc_u[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
      for (int kj = 0; kj < L; ++kj) {
        if (!meta_seq_ok(meta, kj, L, all_ok)) continue;
        const int64_t v_row = (s_row_base + kj) * kCm + hd_off;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int d0 = q * 8 + 2 * t;
          const uint32_t vv = *reinterpret_cast<const uint32_t*>(V + v_row + d0);
          float v0 = bf16_lo(vv), v1 = bf16_hi(vv);
          acc_u[q][0] += isfinite(v0) ? v0 : 0.0f;
          acc_u[q][1] += isfinite(v1) ? v1 : 0.0f;
        }
      }
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
        const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
        const float o0 = acc_u[q][0] * inv_p, o1 = acc_u[q][1] * inv_p;
        if (r_lo < L) {
          const int64_t off = (s_row_base + r_lo) * kCm + hd_off + d0;
          uint32_t out = 0u;
          if (lo_ok) {
            uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
            if (!lo_msa) gv = sanitize_bf16x2(gv);
            out = pack_bf16x2(o0 * sigmoidf_fast(bf16_lo(gv) + gb0),
                              o1 * sigmoidf_fast(bf16_hi(gv) + gb1));
          }
          *reinterpret_cast<uint32_t*>(O_gated + off) = out;
        }
        if (r_hi < L) {
          const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
          uint32_t out = 0u;
          if (hi_ok) {
            uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
            if (!hi_msa) gv = sanitize_bf16x2(gv);
            out = pack_bf16x2(o0 * sigmoidf_fast(bf16_lo(gv) + gb0),
                              o1 * sigmoidf_fast(bf16_hi(gv) + gb1));
          }
          *reinterpret_cast<uint32_t*>(O_gated + off) = out;
        }
      }
    }
    return;
  }

  if (tid < 16 * 4) {
    const int r = tid >> 2;
    const int c8 = tid & 3;
    const int qi = q_blk + r;
    const bool ok = meta_seq_ok(meta, qi, L, all_ok);
    cp_async_16b_z(smem_u32(&sK[0][swz<4>(r, c8)]),
                   Q + (s_row_base + (ok ? qi : 0)) * kCm + hd_off + c8 * 8, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  uint32_t q_frag[2][4];
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    ldmatrix_x4(q_frag[kk], smem_u32(&sK[0][swz<4>(lm_r, kk * 2 + lm_c8)]));
  }
  __syncthreads();

  const bool mult8_L = ((L & 7) == 0);

  float sc[TPW > 0 ? TPW : 1][4][4];
  float mw_lo = -INFINITY, mw_hi = -INFINITY;

  if constexpr (TPW > 0) {
    #pragma unroll
    for (int ti = 0; ti < TPW; ++ti) {
      const int k0 = (ti * 8 + warp_id) * 32;
      if (k0 < L) {
        const uint32_t p_word = meta_seq_word(meta, k0, L, all_ok);
        const uint32_t l_word = meta_live_word(meta, s, k0, L, all_ok);
        #pragma unroll
        for (int idx = lane; idx < 32 * 4; idx += 32) {
          const int r = idx >> 2;
          const int c8 = idx & 3;
          const int kj = k0 + r;
          const bool l_ok = ((l_word >> r) & 1u) != 0u;
          const int64_t off = (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8;
          cp_async_16b_z(smem_u32(&sK[warp_id][swz<4>(r, c8)]), K + off, l_ok);
          if constexpr (TPW == 1) {
            cp_async_16b_z(smem_u32(&sV[warp_id][swz<4>(r, c8)]), V + off, l_ok);
          }
        }
        if (mult8_L) {
          const __nv_bfloat16* pb_h = pair_bias + h * T;
          #pragma unroll
          for (int idx = lane; idx < 16 * 4; idx += 32) {
            const int r = idx >> 2;
            const int c8 = idx & 3;
            const bool q_ok = meta_seq_ok(meta, q_blk + r, L, all_ok);
            const bool k_ok = (k0 + c8 * 8 < L);
            cp_async_16b_z(
                smem_u32(&sPB[warp_id][r][c8 * 8]),
                pb_h + (q_ok ? (q_blk + r) : 0) * L + k0 + c8 * 8,
                q_ok && k_ok);
          }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncwarp();

        #pragma unroll
        for (int q = 0; q < 4; ++q) sc[ti][q][0] = sc[ti][q][1] = sc[ti][q][2] = sc[ti][q][3] = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          #pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t bf[4];
            ldmatrix_x4(bf, smem_u32(&sK[warp_id][swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
            uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
            mma_m16n8k16_bf16(sc[ti][np * 2 + 0], q_frag[kk], b0, sc[ti][np * 2 + 0]);
            mma_m16n8k16_bf16(sc[ti][np * 2 + 1], q_frag[kk], b1, sc[ti][np * 2 + 1]);
          }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int bit0 = j * 8 + 2 * t;
          const int kg0 = k0 + bit0;
          const bool p0 = ((p_word >> bit0) & 1u) != 0u;
          const bool p1 = ((p_word >> (bit0 + 1)) & 1u) != 0u;
          const float mb0 = ((l_word >> bit0) & 1u) ? 0.0f : kMaskBias;
          const float mb1 = ((l_word >> (bit0 + 1)) & 1u) ? 0.0f : kMaskBias;
          float b_lo0, b_lo1, b_hi0, b_hi1;
          if (mult8_L) {
            const uint32_t vlo = *reinterpret_cast<const uint32_t*>(&sPB[warp_id][g][bit0]);
            const uint32_t vhi = *reinterpret_cast<const uint32_t*>(&sPB[warp_id][g + 8][bit0]);
            b_lo0 = (lo_ok && p0) ? bf16_lo(vlo) : 0.0f;
            b_lo1 = (lo_ok && p1) ? bf16_hi(vlo) : 0.0f;
            b_hi0 = (hi_ok && p0) ? bf16_lo(vhi) : 0.0f;
            b_hi1 = (hi_ok && p1) ? bf16_hi(vhi) : 0.0f;
          } else {
            const __nv_bfloat16* pb_h = pair_bias + h * T;
            const __nv_bfloat16* pb_lo = pb_h + (lo_ok ? r_lo : 0) * L;
            const __nv_bfloat16* pb_hi = pb_h + (hi_ok ? r_hi : 0) * L;
            load_pb_pair(pb_lo, kg0, even_L, lo_ok && p0, lo_ok && p1, &b_lo0, &b_lo1);
            load_pb_pair(pb_hi, kg0, even_L, hi_ok && p0, hi_ok && p1, &b_hi0, &b_hi1);
          }
          float s0 = p0 ? fminf(fmaxf(sc[ti][j][0] * kAttnScale + b_lo0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
          float s1 = p1 ? fminf(fmaxf(sc[ti][j][1] * kAttnScale + b_lo1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
          float s2 = p0 ? fminf(fmaxf(sc[ti][j][2] * kAttnScale + b_hi0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
          float s3 = p1 ? fminf(fmaxf(sc[ti][j][3] * kAttnScale + b_hi1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
          sc[ti][j][0] = s0; sc[ti][j][1] = s1; sc[ti][j][2] = s2; sc[ti][j][3] = s3;
          mw_lo = fmaxf(mw_lo, fmaxf(s0, s1));
          mw_hi = fmaxf(mw_hi, fmaxf(s2, s3));
        }
        __syncwarp();
      } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) sc[ti][q][0] = sc[ti][q][1] = sc[ti][q][2] = sc[ti][q][3] = -INFINITY;
      }
    }
  } else {
    for (int k0 = warp_id * 32; k0 < L; k0 += 256) {
      const uint32_t p_word = meta_seq_word(meta, k0, L, all_ok);
      const uint32_t l_word = meta_live_word(meta, s, k0, L, all_ok);
      #pragma unroll
      for (int idx = lane; idx < 32 * 4; idx += 32) {
        const int r = idx >> 2;
        const int c8 = idx & 3;
        const int kj = k0 + r;
        const bool l_ok = ((l_word >> r) & 1u) != 0u;
        cp_async_16b_z(smem_u32(&sK[warp_id][swz<4>(r, c8)]),
                       K + (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8, l_ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncwarp();
      float acc_s[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4(bf, smem_u32(&sK[warp_id][swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_s[np * 2 + 0], q_frag[kk], b0, acc_s[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_s[np * 2 + 1], q_frag[kk], b1, acc_s[np * 2 + 1]);
        }
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int bit0 = j * 8 + 2 * t;
        const int kg0 = k0 + bit0;
        const bool p0 = ((p_word >> bit0) & 1u) != 0u;
        const bool p1 = ((p_word >> (bit0 + 1)) & 1u) != 0u;
        const float mb0 = ((l_word >> bit0) & 1u) ? 0.0f : kMaskBias;
        const float mb1 = ((l_word >> (bit0 + 1)) & 1u) ? 0.0f : kMaskBias;
        float b_lo0, b_lo1, b_hi0, b_hi1;
        const __nv_bfloat16* pb_h = pair_bias + h * T;
        const __nv_bfloat16* pb_lo = pb_h + (lo_ok ? r_lo : 0) * L;
        const __nv_bfloat16* pb_hi = pb_h + (hi_ok ? r_hi : 0) * L;
        load_pb_pair(pb_lo, kg0, even_L, lo_ok && p0, lo_ok && p1, &b_lo0, &b_lo1);
        load_pb_pair(pb_hi, kg0, even_L, hi_ok && p0, hi_ok && p1, &b_hi0, &b_hi1);
        float s0 = p0 ? fminf(fmaxf(acc_s[j][0] * kAttnScale + b_lo0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        float s1 = p1 ? fminf(fmaxf(acc_s[j][1] * kAttnScale + b_lo1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        float s2 = p0 ? fminf(fmaxf(acc_s[j][2] * kAttnScale + b_hi0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        float s3 = p1 ? fminf(fmaxf(acc_s[j][3] * kAttnScale + b_hi1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        mw_lo = fmaxf(mw_lo, fmaxf(s0, s1));
        mw_hi = fmaxf(mw_hi, fmaxf(s2, s3));
      }
      __syncwarp();
    }
  }

  mw_lo = fmaxf(mw_lo, __shfl_xor_sync(0xffffffffu, mw_lo, 1));
  mw_lo = fmaxf(mw_lo, __shfl_xor_sync(0xffffffffu, mw_lo, 2));
  mw_hi = fmaxf(mw_hi, __shfl_xor_sync(0xffffffffu, mw_hi, 1));
  mw_hi = fmaxf(mw_hi, __shfl_xor_sync(0xffffffffu, mw_hi, 2));
  if (t == 0) { sMax[warp_id][g] = mw_lo; sMax[warp_id][g + 8] = mw_hi; }
  __syncthreads();

  float mt_lo = -INFINITY, mt_hi = -INFINITY;
  #pragma unroll
  for (int w = 0; w < 8; ++w) {
    mt_lo = fmaxf(mt_lo, sMax[w][g]);
    mt_hi = fmaxf(mt_hi, sMax[w][g + 8]);
  }

  float acc_o[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  float l_lo = 0.0f, l_hi = 0.0f;

  if constexpr (TPW > 0) {
    #pragma unroll
    for (int ti = 0; ti < TPW; ++ti) {
      const int k0 = (ti * 8 + warp_id) * 32;
      if (k0 < L) {
        const uint32_t p_word = meta_seq_word(meta, k0, L, all_ok);
        if constexpr (TPW > 1) {
          const uint32_t l_word = meta_live_word(meta, s, k0, L, all_ok);
          #pragma unroll
          for (int idx = lane; idx < 32 * 4; idx += 32) {
            const int r = idx >> 2;
            const int c8 = idx & 3;
            const int kj = k0 + r;
            const bool l_ok = ((l_word >> r) & 1u) != 0u;
            cp_async_16b_z(smem_u32(&sV[warp_id][swz<4>(r, c8)]),
                           V + (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8, l_ok);
          }
          cp_async_commit();
          cp_async_wait<0>();
          __syncwarp();
        }
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          uint32_t pf_kt[4];
          #pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            const int j = kt * 2 + jj;
            const int bit0 = j * 8 + 2 * t;
            const bool p0_ok = ((p_word >> bit0) & 1u) != 0u;
            const bool p1_ok = ((p_word >> (bit0 + 1)) & 1u) != 0u;
            const float p0 = (lo_ok && p0_ok && mt_lo > -INFINITY) ? round_bf16(fast_expf(sc[ti][j][0] - mt_lo)) : 0.0f;
            const float p1 = (lo_ok && p1_ok && mt_lo > -INFINITY) ? round_bf16(fast_expf(sc[ti][j][1] - mt_lo)) : 0.0f;
            const float p2 = (hi_ok && p0_ok && mt_hi > -INFINITY) ? round_bf16(fast_expf(sc[ti][j][2] - mt_hi)) : 0.0f;
            const float p3 = (hi_ok && p1_ok && mt_hi > -INFINITY) ? round_bf16(fast_expf(sc[ti][j][3] - mt_hi)) : 0.0f;
            l_lo += p0 + p1; l_hi += p2 + p3;
            pf_kt[jj * 2 + 0] = pack_bf16x2(p0, p1);
            pf_kt[jj * 2 + 1] = pack_bf16x2(p2, p3);
          }
          #pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t bf[4];
            ldmatrix_x4_trans(bf, smem_u32(&sV[warp_id][swz<4>(kt * 16 + lm_r, np * 2 + lm_c8)]));
            uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
            mma_m16n8k16_bf16(acc_o[np * 2 + 0], pf_kt, b0, acc_o[np * 2 + 0]);
            mma_m16n8k16_bf16(acc_o[np * 2 + 1], pf_kt, b1, acc_o[np * 2 + 1]);
          }
        }
        __syncwarp();
      }
    }
  } else {
    for (int k0 = warp_id * 32; k0 < L; k0 += 256) {
      const uint32_t p_word = meta_seq_word(meta, k0, L, all_ok);
      const uint32_t l_word = meta_live_word(meta, s, k0, L, all_ok);
      #pragma unroll
      for (int idx = lane; idx < 32 * 4; idx += 32) {
        const int r = idx >> 2;
        const int c8 = idx & 3;
        const int kj = k0 + r;
        const bool l_ok = ((l_word >> r) & 1u) != 0u;
        const int64_t off = (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8;
        cp_async_16b_z(smem_u32(&sK[warp_id][swz<4>(r, c8)]), K + off, l_ok);
        cp_async_16b_z(smem_u32(&sV[warp_id][swz<4>(r, c8)]), V + off, l_ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncwarp();
      float acc_s[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4(bf, smem_u32(&sK[warp_id][swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_s[np * 2 + 0], q_frag[kk], b0, acc_s[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_s[np * 2 + 1], q_frag[kk], b1, acc_s[np * 2 + 1]);
        }
      }
      uint32_t p_frag[2][4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int bit0 = j * 8 + 2 * t;
        const int kg0 = k0 + bit0;
        const bool p0_ok = ((p_word >> bit0) & 1u) != 0u;
        const bool p1_ok = ((p_word >> (bit0 + 1)) & 1u) != 0u;
        const float mb0 = ((l_word >> bit0) & 1u) ? 0.0f : kMaskBias;
        const float mb1 = ((l_word >> (bit0 + 1)) & 1u) ? 0.0f : kMaskBias;
        float b_lo0, b_lo1, b_hi0, b_hi1;
        const __nv_bfloat16* pb_h = pair_bias + h * T;
        const __nv_bfloat16* pb_lo = pb_h + (lo_ok ? r_lo : 0) * L;
        const __nv_bfloat16* pb_hi = pb_h + (hi_ok ? r_hi : 0) * L;
        load_pb_pair(pb_lo, kg0, even_L, lo_ok && p0_ok, lo_ok && p1_ok, &b_lo0, &b_lo1);
        load_pb_pair(pb_hi, kg0, even_L, hi_ok && p0_ok, hi_ok && p1_ok, &b_hi0, &b_hi1);
        float s0 = p0_ok ? fminf(fmaxf(acc_s[j][0] * kAttnScale + b_lo0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        float s1 = p1_ok ? fminf(fmaxf(acc_s[j][1] * kAttnScale + b_lo1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        float s2 = p0_ok ? fminf(fmaxf(acc_s[j][2] * kAttnScale + b_hi0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        float s3 = p1_ok ? fminf(fmaxf(acc_s[j][3] * kAttnScale + b_hi1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        const float p0 = (lo_ok && p0_ok && mt_lo > -INFINITY) ? round_bf16(fast_expf(s0 - mt_lo)) : 0.0f;
        const float p1 = (lo_ok && p1_ok && mt_lo > -INFINITY) ? round_bf16(fast_expf(s1 - mt_lo)) : 0.0f;
        const float p2 = (hi_ok && p0_ok && mt_hi > -INFINITY) ? round_bf16(fast_expf(s2 - mt_hi)) : 0.0f;
        const float p3 = (hi_ok && p1_ok && mt_hi > -INFINITY) ? round_bf16(fast_expf(s3 - mt_hi)) : 0.0f;
        l_lo += p0 + p1; l_hi += p2 + p3;
        const int kt = j >> 1;
        if ((j & 1) == 0) {
          p_frag[kt][0] = pack_bf16x2(p0, p1);
          p_frag[kt][1] = pack_bf16x2(p2, p3);
        } else {
          p_frag[kt][2] = pack_bf16x2(p0, p1);
          p_frag[kt][3] = pack_bf16x2(p2, p3);
        }
      }
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4_trans(bf, smem_u32(&sV[warp_id][swz<4>(kt * 16 + lm_r, np * 2 + lm_c8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_o[np * 2 + 0], p_frag[kt], b0, acc_o[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_o[np * 2 + 1], p_frag[kt], b1, acc_o[np * 2 + 1]);
        }
      }
      __syncwarp();
    }
  }
  __syncthreads();  // Ensure all warps finished reading sK before reusing as sRed.

  l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 1);
  l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 2);
  l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 1);
  l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 2);
  if (t == 0) { sLsum[warp_id][g] = l_lo; sLsum[warp_id][g + 8] = l_hi; }

  // Single-shot sRed[8][16][32] inside dead sK (16 KiB) -> 1 barrier instead of 2!
  float (*sRed)[16][32] = reinterpret_cast<float (*)[16][32]>(sK);
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int d0 = q * 8 + 2 * t;
    sRed[warp_id][g][d0] = acc_o[q][0];         sRed[warp_id][g][d0 + 1] = acc_o[q][1];
    sRed[warp_id][g + 8][d0] = acc_o[q][2];     sRed[warp_id][g + 8][d0 + 1] = acc_o[q][3];
  }
  __syncthreads();
  if (warp_id == 0) {
    float lt_lo = 0.0f, lt_hi = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { lt_lo += sLsum[w][g]; lt_hi += sLsum[w][g + 8]; }
    const float inv_l_lo = (lo_ok && lt_lo > 0.0f) ? (1.0f / lt_lo) : 0.0f;
    const float inv_l_hi = (hi_ok && lt_hi > 0.0f) ? (1.0f / lt_hi) : 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        o0 += sRed[w][g][d0];     o1 += sRed[w][g][d0 + 1];
        o2 += sRed[w][g + 8][d0]; o3 += sRed[w][g + 8][d0 + 1];
      }
      const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
      const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
      if (r_lo < L) {
        const int64_t off = (s_row_base + r_lo) * kCm + hd_off + d0;
        uint32_t out = 0u;
        if (lo_ok) {
          uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
          if (!lo_msa) gv = sanitize_bf16x2(gv);
          out = pack_bf16x2(o0 * inv_l_lo * sigmoidf_fast(bf16_lo(gv) + gb0),
                            o1 * inv_l_lo * sigmoidf_fast(bf16_hi(gv) + gb1));
        }
        *reinterpret_cast<uint32_t*>(O_gated + off) = out;
      }
      if (r_hi < L) {
        const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
        uint32_t out = 0u;
        if (hi_ok) {
          uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
          if (!hi_msa) gv = sanitize_bf16x2(gv);
          out = pack_bf16x2(o2 * inv_l_hi * sigmoidf_fast(bf16_lo(gv) + gb0),
                            o3 * inv_l_hi * sigmoidf_fast(bf16_hi(gv) + gb1));
        }
        *reinterpret_cast<uint32_t*>(O_gated + off) = out;
      }
    }
  }
}

// ============================================================================
// 4. Fused W_o + b_o + dropout(keep_u8) + residual + seq_mask (0 cuBLAS!)
//    Grid: (ceil(M / 16), 256 / BN), 128 threads.
//    BN=32 (M<=512 -> 200 CTAs @ L=200, S=2), BN=64 (M>512).
// ============================================================================

__device__ __forceinline__ uint2 load_keep_u8x8(const uint8_t* kp) {
  if ((reinterpret_cast<uintptr_t>(kp) & 7ULL) == 0ULL) {
    return *reinterpret_cast<const uint2*>(kp);
  }
  const uint32_t k0 = static_cast<uint32_t>(kp[0]) |
                      (static_cast<uint32_t>(kp[1]) << 8) |
                      (static_cast<uint32_t>(kp[2]) << 16) |
                      (static_cast<uint32_t>(kp[3]) << 24);
  const uint32_t k1 = static_cast<uint32_t>(kp[4]) |
                      (static_cast<uint32_t>(kp[5]) << 8) |
                      (static_cast<uint32_t>(kp[6]) << 16) |
                      (static_cast<uint32_t>(kp[7]) << 24);
  return make_uint2(k0, k1);
}

template <int BN>
__global__ void __launch_bounds__(128, 4) mr_v2_wo_drop_res_fwd_kernel(
    const __nv_bfloat16* __restrict__ og,
    const __nv_bfloat16* __restrict__ w_o,  // [256, 256]
    const float* __restrict__ b_o,          // [256]
    const __nv_bfloat16* __restrict__ m_in,
    __nv_bfloat16* __restrict__ m_out,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ keep_rate_ptr,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L, bool add_res) {
  static_assert(BN == 32 || BN == 64, "BN must be 32 or 64");
  constexpr int kWChunks = BN / 8;       // 4 or 8
  constexpr int kWarpsN = BN / 4;        // 8 or 16
  constexpr int kNTiles = kWarpsN / 8;   // 1 or 2

  __shared__ uint4 sA[2][16 * 4];        // [16, 32] x 2 = 2 KiB
  __shared__ uint4 sW[2][32 * kWChunks]; // [32, BN] x 2 = 4 or 8 KiB
  __shared__ float sB[BN];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;

  const int M = S * L;
  const int m0 = blockIdx.x * 16;
  const int n0 = blockIdx.y * BN;
  if (tid < BN) sB[tid] = round_bf16(__ldg(b_o + n0 + tid));

  auto issue_ab = [&](int buf, int k0) {
    if (tid < 16 * 4) {
      const int r = tid >> 2;
      const int c8 = tid & 3;
      const int row = m0 + r;
      const bool ok = (row < M);
      cp_async_16b_z(
          smem_u32(&sA[buf][swz<4>(r, c8)]),
          og + static_cast<int64_t>(ok ? row : 0) * kCm + k0 + c8 * 8, ok);
    }
    #pragma unroll
    for (int idx = tid; idx < 32 * kWChunks; idx += 128) {
      const int kr = idx / kWChunks;
      const int c8 = idx - kr * kWChunks;
      cp_async_16b_z(
          smem_u32(&sW[buf][swz<kWChunks>(kr, c8)]),
          w_o + static_cast<int64_t>(k0 + kr) * kCm + n0 + c8 * 8, true);
    }
    cp_async_commit();
  };

  float acc[kNTiles][4];
  #pragma unroll
  for (int q = 0; q < kNTiles; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.0f;

  issue_ab(0, 0);
  #pragma unroll
  for (int st = 0; st < 8; ++st) {
    const int cur = st & 1;
    if (st + 1 < 8) {
      issue_ab(cur ^ 1, (st + 1) * 32);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sA[cur][swz<4>(lm_r, kk * 2 + lm_c8)]));
      if constexpr (kNTiles == 1) {
        // BN=32: 4 warps x 8 cols each -> single ldmatrix.m8n8.x2.trans (lanes 0..15).
        uint32_t b0[2];
        ldmatrix_x2_trans(b0, smem_u32(&sW[cur][swz<kWChunks>(kk * 16 + lm_r, warp_id)]));
        mma_m16n8k16_bf16(acc[0], af, b0, acc[0]);
      } else {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sW[cur][swz<kWChunks>(kk * 16 + lm_r, warp_id * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc[0], af, b0, acc[0]);
        mma_m16n8k16_bf16(acc[1], af, b1, acc[1]);
      }
    }
    __syncthreads();
  }

  // Coalesced uint4 epilogue via dead sW[0] (2 KiB >= 1 KiB for BN=32, 4 KiB >= 2 KiB for BN=64)!
  uint32_t* sOut_u32 = reinterpret_cast<uint32_t*>(sW[0]);
  constexpr int kHalfBN = BN / 2;
  #pragma unroll
  for (int q = 0; q < kNTiles; ++q) {
    const int c_loc = warp_id * kWarpsN + q * 8 + 2 * t;
    const float b0 = sB[c_loc], b1 = sB[c_loc + 1];
    sOut_u32[g * kHalfBN + (c_loc >> 1)] =
        pack_bf16x2(round_bf16(acc[q][0] + b0), round_bf16(acc[q][1] + b1));
    sOut_u32[(g + 8) * kHalfBN + (c_loc >> 1)] =
        pack_bf16x2(round_bf16(acc[q][2] + b0), round_bf16(acc[q][3] + b1));
  }
  __syncthreads();

  const float kr = (keep_u8 != nullptr) ? round_bf16(__ldg(keep_rate_ptr)) : 1.0f;
  const uint4* sOut4 = reinterpret_cast<const uint4*>(sW[0]);
  #pragma unroll
  for (int idx = tid; idx < 16 * kWChunks; idx += 128) {
    const int rl = idx / kWChunks;
    const int c8 = idx - rl * kWChunks;
    const int row = m0 + rl;
    if (row >= M) continue;
    const int s = row / L;
    const int i = row - s * L;
    const int col = n0 + c8 * 8;
    const int64_t off = static_cast<int64_t>(row) * kCm + col;
    if (!seq_ok(i, seq_mask)) {
      *reinterpret_cast<uint4*>(m_out + off) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    uint4 v = sOut4[idx];
    if (keep_u8 != nullptr) {
      if (!(kr > 0.0f)) {
        v = make_uint4(0u, 0u, 0u, 0u);
      } else {
        const uint2 kb = load_keep_u8x8(keep_u8 + static_cast<int64_t>(i) * kCm + col);
        const uint32_t k0 = kb.x, k1 = kb.y;
        v = make_uint4(
            pack_bf16x2(bf16_drop_fwd(bf16_lo(v.x), (k0 & 0xffu) != 0u, kr),
                        bf16_drop_fwd(bf16_hi(v.x), (k0 & 0xff00u) != 0u, kr)),
            pack_bf16x2(bf16_drop_fwd(bf16_lo(v.y), (k0 & 0xff0000u) != 0u, kr),
                        bf16_drop_fwd(bf16_hi(v.y), (k0 & 0xff000000u) != 0u, kr)),
            pack_bf16x2(bf16_drop_fwd(bf16_lo(v.z), (k1 & 0xffu) != 0u, kr),
                        bf16_drop_fwd(bf16_hi(v.z), (k1 & 0xff00u) != 0u, kr)),
            pack_bf16x2(bf16_drop_fwd(bf16_lo(v.w), (k1 & 0xff0000u) != 0u, kr),
                        bf16_drop_fwd(bf16_hi(v.w), (k1 & 0xff000000u) != 0u, kr)));
      }
    }
    if (add_res) {
      uint4 rv = *reinterpret_cast<const uint4*>(m_in + off);
      if (!msa_ok(s, i, L, msa_mask)) rv = sanitize_u4_bf16(rv);
      v = make_uint4(
          pack_bf16x2(bf16_lo(rv.x) + bf16_lo(v.x), bf16_hi(rv.x) + bf16_hi(v.x)),
          pack_bf16x2(bf16_lo(rv.y) + bf16_lo(v.y), bf16_hi(rv.y) + bf16_hi(v.y)),
          pack_bf16x2(bf16_lo(rv.z) + bf16_lo(v.z), bf16_hi(rv.z) + bf16_hi(v.z)),
          pack_bf16x2(bf16_lo(rv.w) + bf16_lo(v.w), bf16_hi(rv.w) + bf16_hi(v.w)));
    }
    *reinterpret_cast<uint4*>(m_out + off) = v;
  }
}

// ============================================================================
// 5a. Coalesced 0-ULP drop_bwd + sanitize (1x pass, uint4+uint64_t!)
//     Runs 1x instead of 4x redundantly inside W_o^T K-loop (zero extra scratch!).
// ============================================================================

// Variant of drop_bwd that also packs MrMaskMeta in blockIdx.x == 0 so cached
// rec1 mr_v2_bwd skips mr_v2_ln_m_kernel, pair_ln_proj_fwd, and qkvg_gemm!
__global__ void __launch_bounds__(128, 8) mr_v2_drop_bwd_pack_meta_kernel(
    const __nv_bfloat16* __restrict__ dm_out,
    __nv_bfloat16* __restrict__ ddel_out,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ keep_rate_ptr,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    MrMaskMeta* __restrict__ meta,
    int S, int L) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  pack_mr_mask_meta_block0(meta, seq_mask, msa_mask, S, L, tid, warp_id, lane);
  const int M = S * L;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= M) return;
  const int s = row / L;
  const int i = row - s * L;
  const int col = lane * 8;
  const int64_t off = static_cast<int64_t>(row) * kCm + col;
  if (!seq_ok(i, seq_mask)) {
    *reinterpret_cast<uint4*>(ddel_out + off) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  uint4 v = *reinterpret_cast<const uint4*>(dm_out + off);
  if (!msa_ok(s, i, L, msa_mask)) v = sanitize_u4_bf16(v);
  if (keep_u8 != nullptr) {
    const float kr = round_bf16(__ldg(keep_rate_ptr));
    if (!(kr > 0.0f)) {
      v = make_uint4(0u, 0u, 0u, 0u);
    } else {
      const uint8_t* kp = keep_u8 + static_cast<int64_t>(i) * kCm + col;
      const uint2 kb = load_keep_u8x8(kp);
      const uint32_t k0 = kb.x, k1 = kb.y;
      v = make_uint4(
          pack_bf16x2(bf16_drop_bwd(bf16_lo(v.x), (k0 & 0xffu) != 0u, kr),
                      bf16_drop_bwd(bf16_hi(v.x), (k0 & 0xff00u) != 0u, kr)),
          pack_bf16x2(bf16_drop_bwd(bf16_lo(v.y), (k0 & 0xff0000u) != 0u, kr),
                      bf16_drop_bwd(bf16_hi(v.y), (k0 & 0xff000000u) != 0u, kr)),
          pack_bf16x2(bf16_drop_bwd(bf16_lo(v.z), (k1 & 0xffu) != 0u, kr),
                      bf16_drop_bwd(bf16_hi(v.z), (k1 & 0xff00u) != 0u, kr)),
          pack_bf16x2(bf16_drop_bwd(bf16_lo(v.w), (k1 & 0xff0000u) != 0u, kr),
                      bf16_drop_bwd(bf16_hi(v.w), (k1 & 0xff000000u) != 0u, kr)));
    }
  }
  *reinterpret_cast<uint4*>(ddel_out + off) = v;
}

__global__ void __launch_bounds__(128, 8) mr_v2_drop_bwd_kernel(
    const __nv_bfloat16* __restrict__ dm_out,
    __nv_bfloat16* __restrict__ ddel_out,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ keep_rate_ptr,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L) {
  const int M = S * L;
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= M) return;
  const int lane = threadIdx.x & 31;
  const int s = row / L;
  const int i = row - s * L;
  const int col = lane * 8;
  const int64_t off = static_cast<int64_t>(row) * kCm + col;
  if (!seq_ok(i, seq_mask)) {
    *reinterpret_cast<uint4*>(ddel_out + off) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  uint4 v = *reinterpret_cast<const uint4*>(dm_out + off);
  if (!msa_ok(s, i, L, msa_mask)) v = sanitize_u4_bf16(v);
  if (keep_u8 != nullptr) {
    const float kr = round_bf16(__ldg(keep_rate_ptr));
    if (!(kr > 0.0f)) {
      v = make_uint4(0u, 0u, 0u, 0u);
    } else {
      const uint8_t* kp = keep_u8 + static_cast<int64_t>(i) * kCm + col;
      const uint2 kb = load_keep_u8x8(kp);
      const uint32_t k0 = kb.x, k1 = kb.y;
      v = make_uint4(
          pack_bf16x2(bf16_drop_bwd(bf16_lo(v.x), (k0 & 0xffu) != 0u, kr),
                      bf16_drop_bwd(bf16_hi(v.x), (k0 & 0xff00u) != 0u, kr)),
          pack_bf16x2(bf16_drop_bwd(bf16_lo(v.y), (k0 & 0xff0000u) != 0u, kr),
                      bf16_drop_bwd(bf16_hi(v.y), (k0 & 0xff000000u) != 0u, kr)),
          pack_bf16x2(bf16_drop_bwd(bf16_lo(v.z), (k1 & 0xffu) != 0u, kr),
                      bf16_drop_bwd(bf16_hi(v.z), (k1 & 0xff00u) != 0u, kr)),
          pack_bf16x2(bf16_drop_bwd(bf16_lo(v.w), (k1 & 0xff0000u) != 0u, kr),
                      bf16_drop_bwd(bf16_hi(v.w), (k1 & 0xff000000u) != 0u, kr)));
    }
  }
  *reinterpret_cast<uint4*>(ddel_out + off) = v;
}

// ============================================================================
// 5b. Pure cp.async W_o^T Tensor-Core GEMM (0 __fdiv_rn in K-loop, 0 cuBLAS!)
//     Grid: (ceil(M / 16), 256 / 64 = 4), or BN=32 (8 N-tiles -> 200 CTAs @ L=200!)
// ============================================================================

__global__ void __launch_bounds__(128, 4) mr_v2_wo_t_bwd_kernel(
    const __nv_bfloat16* __restrict__ ddel,
    const __nv_bfloat16* __restrict__ w_o,  // [256 (in=n), 256 (out=k)]
    __nv_bfloat16* __restrict__ dog,
    int M) {
  __shared__ uint4 sA[2][16 * 4];  // [16, 32] x 2 = 2 KiB
  __shared__ uint4 sW[2][32 * 4];  // [32 n-rows, 32 k-cols] x 2 = 4 KiB

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // 0..3 -> 8 n-rows each
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = lane & 7;
  const int bt_k8 = (lane >> 3) & 1;

  const int m0 = blockIdx.x * 16;
  const int n0 = blockIdx.y * 32;

  auto issue = [&](int buf, int k0) {
    if (tid < 16 * 4) {
      const int r = tid >> 2;
      const int c8 = tid & 3;
      const int row = m0 + r;
      const bool ok = (row < M);
      cp_async_16b_z(
          smem_u32(&sA[buf][swz<4>(r, c8)]),
          ddel + static_cast<int64_t>(ok ? row : 0) * kCm + k0 + c8 * 8, ok);
    }
    {
      const int nr = tid >> 2;
      const int c8 = tid & 3;
      cp_async_16b_z(
          smem_u32(&sW[buf][swz<4>(nr, c8)]),
          w_o + static_cast<int64_t>(n0 + nr) * kCm + k0 + c8 * 8, true);
    }
    cp_async_commit();
  };

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  issue(0, 0);
  #pragma unroll
  for (int st = 0; st < 8; ++st) {
    const int cur = st & 1;
    if (st + 1 < 8) {
      issue(cur ^ 1, (st + 1) * 32);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4], bf[4];
      ldmatrix_x4(af, smem_u32(&sA[cur][swz<4>(lm_r, kk * 2 + lm_c8)]));
      ldmatrix_x4(bf, smem_u32(&sW[cur][swz<4>(warp_id * 8 + bt_n, kk * 2 + bt_k8)]));
      uint32_t b0[2] = {bf[0], bf[1]};
      mma_m16n8k16_bf16(acc, af, b0, acc);
    }
    __syncthreads();
  }

  uint32_t* sOut_u32 = reinterpret_cast<uint32_t*>(sA[0]);  // [16][16] uint32 = 1 KiB
  const int c_loc = warp_id * 8 + 2 * t;
  sOut_u32[g * 16 + (c_loc >> 1)] = pack_bf16x2(acc[0], acc[1]);
  sOut_u32[(g + 8) * 16 + (c_loc >> 1)] = pack_bf16x2(acc[2], acc[3]);
  __syncthreads();
  if (tid < 16 * 4) {
    const int rl = tid >> 2;
    const int c8 = tid & 3;
    const int row = m0 + rl;
    if (row < M) {
      *reinterpret_cast<uint4*>(dog + static_cast<int64_t>(row) * kCm + n0 + c8 * 8) =
          reinterpret_cast<const uint4*>(sA[0])[tid];
    }
  }
}

// ============================================================================
// 6. Pass 1 (Q-outer) Attention Backward: dQ, dG, dWA, m, inv_l, delta
//    ZERO atomicAdd! Writes dQ, dG, dWA, m, inv_l, delta ONCE!
//    Static SMEM = 43.1 KiB (< 48 KiB default).
// ============================================================================

template <int TPW>
__global__ void __launch_bounds__(256, 2) mr_v2_attn_bwd_q_pass_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    const __nv_bfloat16* __restrict__ pair_bias,  // [8, L, L]
    const __nv_bfloat16* __restrict__ d_ogated,
    __nv_bfloat16* __restrict__ dQ,
    __nv_bfloat16* __restrict__ dG,
    __nv_bfloat16* __restrict__ dWA_out,          // [S*L, 256] BF16
    float* __restrict__ m_out,                    // [S*8, L] F32
    float* __restrict__ inv_l_out,                // [S*8, L] F32
    float* __restrict__ delta_out,                // [S*8, L] F32
    const MrMaskMeta* __restrict__ meta,
    int S, int L) {
  __shared__ uint4 sK[8][32 * 4];            // 16 KiB (reused as sRed[8][16][32] for TPW!=1 Step 2 and all Step 5!)
  __shared__ uint4 sV[8][32 * 4];            // 16 KiB
  __shared__ __nv_bfloat16 sPB[8][16][32];   // 8 KiB coalesced PB tile (reused as sRed[8][16][16] for TPW==1 Step 2!)
  __shared__ uint4 sQ[16 * 4];               // 1 KiB
  __shared__ uint4 sDWA[16 * 4];             // 1 KiB
  __shared__ float sMax[8][16];              // 512 B
  __shared__ float sLsum[8][16];             // 512 B
  __shared__ float sDelta[16];               // 64 B (total 43.1 KiB static SMEM!)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int sh = blockIdx.y;
  const int s = sh >> 3;
  const int h = sh & 7;
  const int q_blk = blockIdx.x * 16;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t s_row_base = static_cast<int64_t>(s) * L;
  const int hd_off = h * kDh;
  const bool even_L = ((L & 1) == 0);

  const bool all_ok = (__ldg(&meta->all_unmasked) != 0u);
  const int n_phys = all_ok ? L : __ldg(&meta->n_phys);
  const int n_live = all_ok ? L : __ldg(&meta->n_live[s]);
  const bool all_log_masked = (n_phys > 0) && (n_live == 0);
  const bool singleton_live = (n_live == 1);

  const int r_lo = q_blk + g;
  const int r_hi = r_lo + 8;
  const bool lo_ok = meta_seq_ok(meta, r_lo, L, all_ok);
  const bool hi_ok = meta_seq_ok(meta, r_hi, L, all_ok);
  const bool lo_msa = lo_ok && meta_live_ok(meta, s, r_lo, L, all_ok);
  const bool hi_msa = hi_ok && meta_live_ok(meta, s, r_hi, L, all_ok);

  if (n_phys == 0 || all_log_masked) {
    if (warp_id == 0) {
      const float pu = all_log_masked ? round_bf16(1.0f / static_cast<float>(n_phys)) : 0.0f;
      float acc_u[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
      if (all_log_masked) {
        for (int kj = 0; kj < L; ++kj) {
          if (!meta_seq_ok(meta, kj, L, all_ok)) continue;
          const int64_t v_row = (s_row_base + kj) * kCm + hd_off;
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int d0 = q * 8 + 2 * t;
            const uint32_t vv = *reinterpret_cast<const uint32_t*>(V + v_row + d0);
            float v0 = bf16_lo(vv), v1 = bf16_hi(vv);
            acc_u[q][0] += isfinite(v0) ? v0 : 0.0f;
            acc_u[q][1] += isfinite(v1) ? v1 : 0.0f;
          }
        }
      }
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
        const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
        const float o0 = acc_u[q][0] * pu, o1 = acc_u[q][1] * pu;
        if (r_lo < L) {
          const int64_t off = (s_row_base + r_lo) * kCm + hd_off + d0;
          uint32_t dgo = 0u, dw = 0u;
          if (lo_ok) {
            uint32_t dog = *reinterpret_cast<const uint32_t*>(d_ogated + off);
            uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
            if (!lo_msa) { dog = sanitize_bf16x2(dog); gv = sanitize_bf16x2(gv); }
            float gs0 = sigmoidf_fast(bf16_lo(gv) + gb0), gs1 = sigmoidf_fast(bf16_hi(gv) + gb1);
            dw = pack_bf16x2(bf16_lo(dog) * gs0, bf16_hi(dog) * gs1);
            dgo = pack_bf16x2(bf16_lo(dog) * round_bf16(o0 * gs0) * (1.0f - gs0),
                              bf16_hi(dog) * round_bf16(o1 * gs1) * (1.0f - gs1));
          }
          *reinterpret_cast<uint32_t*>(dG + off) = dgo;
          *reinterpret_cast<uint32_t*>(dQ + off) = 0u;
          *reinterpret_cast<uint32_t*>(dWA_out + off) = dw;
        }
        if (r_hi < L) {
          const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
          uint32_t dgo = 0u, dw = 0u;
          if (hi_ok) {
            uint32_t dog = *reinterpret_cast<const uint32_t*>(d_ogated + off);
            uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
            if (!hi_msa) { dog = sanitize_bf16x2(dog); gv = sanitize_bf16x2(gv); }
            float gs0 = sigmoidf_fast(bf16_lo(gv) + gb0), gs1 = sigmoidf_fast(bf16_hi(gv) + gb1);
            dw = pack_bf16x2(bf16_lo(dog) * gs0, bf16_hi(dog) * gs1);
            dgo = pack_bf16x2(bf16_lo(dog) * round_bf16(o0 * gs0) * (1.0f - gs0),
                              bf16_hi(dog) * round_bf16(o1 * gs1) * (1.0f - gs1));
          }
          *reinterpret_cast<uint32_t*>(dG + off) = dgo;
          *reinterpret_cast<uint32_t*>(dQ + off) = 0u;
          *reinterpret_cast<uint32_t*>(dWA_out + off) = dw;
        }
      }
      if (t == 0) {
        const int64_t sh_base = static_cast<int64_t>(sh) * L;
        if (r_lo < L) { m_out[sh_base + r_lo] = -INFINITY; inv_l_out[sh_base + r_lo] = 0.0f; delta_out[sh_base + r_lo] = 0.0f; }
        if (r_hi < L) { m_out[sh_base + r_hi] = -INFINITY; inv_l_out[sh_base + r_hi] = 0.0f; delta_out[sh_base + r_hi] = 0.0f; }
      }
    }
    return;
  }

  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  if (tid < 16 * 4) {
    const int r = tid >> 2;
    const int c8 = tid & 3;
    const int qi = q_blk + r;
    const bool ok = meta_seq_ok(meta, qi, L, all_ok);
    cp_async_16b_z(smem_u32(&sQ[swz<4>(r, c8)]),
                   Q + (s_row_base + (ok ? qi : 0)) * kCm + hd_off + c8 * 8, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t q_frag[2][4];
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    ldmatrix_x4(q_frag[kk], smem_u32(&sQ[swz<4>(lm_r, kk * 2 + lm_c8)]));
  }

  const __nv_bfloat16* pb_h = pair_bias + static_cast<int64_t>(h) * T;
  const bool mult8_L = (TPW == 1 || TPW == 2) && ((L & 7) == 0);

  // Step 1: Q @ K^T + pb + mask + clip -> global cross-warp max!
  float sc[TPW > 0 ? TPW : 1][4][4];
  uint32_t unclip_mask[TPW > 0 ? TPW : 1];
  float mw_lo = -INFINITY, mw_hi = -INFINITY;

  if constexpr (TPW > 0) {
    #pragma unroll
    for (int ti = 0; ti < TPW; ++ti) {
      const int k0 = (ti * 8 + warp_id) * 32;
      unclip_mask[ti] = 0u;
      if (k0 < L) {
        const uint32_t p_word = meta_seq_word(meta, k0, L, all_ok);
        const uint32_t l_word = meta_live_word(meta, s, k0, L, all_ok);
        #pragma unroll
        for (int idx = lane; idx < 32 * 4; idx += 32) {
          const int r = idx >> 2;
          const int c8 = idx & 3;
          const int kj = k0 + r;
          const bool l_ok = ((l_word >> r) & 1u) != 0u;
          const int64_t off = (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8;
          cp_async_16b_z(smem_u32(&sK[warp_id][swz<4>(r, c8)]), K + off, l_ok);
          if constexpr (TPW == 1) {
            cp_async_16b_z(smem_u32(&sV[warp_id][swz<4>(r, c8)]), V + off, l_ok);
          }
        }
        if constexpr (TPW == 1 || TPW == 2) {
          if (mult8_L) {
            #pragma unroll
            for (int idx = lane; idx < 16 * 4; idx += 32) {
              const int r = idx >> 2;
              const int c8 = idx & 3;
              const bool q_ok = meta_seq_ok(meta, q_blk + r, L, all_ok);
              const bool k_ok = (k0 + c8 * 8 < L);
              cp_async_16b_z(
                  smem_u32(&sPB[warp_id][r][c8 * 8]),
                  pb_h + static_cast<int64_t>(q_ok ? (q_blk + r) : 0) * L + k0 + c8 * 8,
                  q_ok && k_ok);
            }
          }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncwarp();
        #pragma unroll
        for (int q = 0; q < 4; ++q) sc[ti][q][0] = sc[ti][q][1] = sc[ti][q][2] = sc[ti][q][3] = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          #pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t bf[4];
            ldmatrix_x4(bf, smem_u32(&sK[warp_id][swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
            uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
            mma_m16n8k16_bf16(sc[ti][np * 2 + 0], q_frag[kk], b0, sc[ti][np * 2 + 0]);
            mma_m16n8k16_bf16(sc[ti][np * 2 + 1], q_frag[kk], b1, sc[ti][np * 2 + 1]);
          }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int bit0 = j * 8 + 2 * t;
          const int kg0 = k0 + bit0;
          const bool p0 = ((p_word >> bit0) & 1u) != 0u;
          const bool p1 = ((p_word >> (bit0 + 1)) & 1u) != 0u;
          const float mb0 = ((l_word >> bit0) & 1u) ? 0.0f : kMaskBias;
          const float mb1 = ((l_word >> (bit0 + 1)) & 1u) ? 0.0f : kMaskBias;
          float b0, b1;
          if constexpr (TPW == 1 || TPW == 2) {
            if (mult8_L) {
              const uint32_t v = *reinterpret_cast<const uint32_t*>(&sPB[warp_id][g][bit0]);
              b0 = (lo_ok && p0) ? bf16_lo(v) : 0.0f;
              b1 = (lo_ok && p1) ? bf16_hi(v) : 0.0f;
            } else {
              const __nv_bfloat16* pb_lo = pb_h + static_cast<int64_t>(lo_ok ? r_lo : 0) * L;
              load_pb_pair(pb_lo, kg0, even_L, lo_ok && p0, lo_ok && p1, &b0, &b1);
            }
          } else {
            const __nv_bfloat16* pb_lo = pb_h + static_cast<int64_t>(lo_ok ? r_lo : 0) * L;
            load_pb_pair(pb_lo, kg0, even_L, lo_ok && p0, lo_ok && p1, &b0, &b1);
          }
          float r0 = sc[ti][j][0] * kAttnScale + b0 + mb0;
          float r1 = sc[ti][j][1] * kAttnScale + b1 + mb1;
          if (p0 && r0 >= -kLogitClip && r0 <= kLogitClip) unclip_mask[ti] |= (1u << (j * 4 + 0));
          if (p1 && r1 >= -kLogitClip && r1 <= kLogitClip) unclip_mask[ti] |= (1u << (j * 4 + 1));
          sc[ti][j][0] = p0 ? fminf(fmaxf(r0, -kLogitClip), kLogitClip) : -INFINITY;
          sc[ti][j][1] = p1 ? fminf(fmaxf(r1, -kLogitClip), kLogitClip) : -INFINITY;
          mw_lo = fmaxf(mw_lo, fmaxf(sc[ti][j][0], sc[ti][j][1]));

          if constexpr (TPW == 1 || TPW == 2) {
            if (mult8_L) {
              const uint32_t v = *reinterpret_cast<const uint32_t*>(&sPB[warp_id][g + 8][bit0]);
              b0 = (hi_ok && p0) ? bf16_lo(v) : 0.0f;
              b1 = (hi_ok && p1) ? bf16_hi(v) : 0.0f;
            } else {
              const __nv_bfloat16* pb_hi = pb_h + static_cast<int64_t>(hi_ok ? r_hi : 0) * L;
              load_pb_pair(pb_hi, kg0, even_L, hi_ok && p0, hi_ok && p1, &b0, &b1);
            }
          } else {
            const __nv_bfloat16* pb_hi = pb_h + static_cast<int64_t>(hi_ok ? r_hi : 0) * L;
            load_pb_pair(pb_hi, kg0, even_L, hi_ok && p0, hi_ok && p1, &b0, &b1);
          }
          r0 = sc[ti][j][2] * kAttnScale + b0 + mb0;
          r1 = sc[ti][j][3] * kAttnScale + b1 + mb1;
          if (p0 && r0 >= -kLogitClip && r0 <= kLogitClip) unclip_mask[ti] |= (1u << (j * 4 + 2));
          if (p1 && r1 >= -kLogitClip && r1 <= kLogitClip) unclip_mask[ti] |= (1u << (j * 4 + 3));
          sc[ti][j][2] = p0 ? fminf(fmaxf(r0, -kLogitClip), kLogitClip) : -INFINITY;
          sc[ti][j][3] = p1 ? fminf(fmaxf(r1, -kLogitClip), kLogitClip) : -INFINITY;
          mw_hi = fmaxf(mw_hi, fmaxf(sc[ti][j][2], sc[ti][j][3]));
        }
        __syncwarp();
      } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) sc[ti][q][0] = sc[ti][q][1] = sc[ti][q][2] = sc[ti][q][3] = -INFINITY;
      }
    }
  } else {
    for (int k0 = warp_id * 32; k0 < L; k0 += 256) {
      const uint32_t p_word = meta_seq_word(meta, k0, L, all_ok);
      const uint32_t l_word = meta_live_word(meta, s, k0, L, all_ok);
      #pragma unroll
      for (int idx = lane; idx < 32 * 4; idx += 32) {
        const int r = idx >> 2;
        const int c8 = idx & 3;
        const int kj = k0 + r;
        const bool l_ok = ((l_word >> r) & 1u) != 0u;
        cp_async_16b_z(smem_u32(&sK[warp_id][swz<4>(r, c8)]),
                       K + (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8, l_ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncwarp();
      float acc_s[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4(bf, smem_u32(&sK[warp_id][swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_s[np * 2 + 0], q_frag[kk], b0, acc_s[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_s[np * 2 + 1], q_frag[kk], b1, acc_s[np * 2 + 1]);
        }
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int bit0 = j * 8 + 2 * t;
        const int kg0 = k0 + bit0;
        const bool p0 = ((p_word >> bit0) & 1u) != 0u;
        const bool p1 = ((p_word >> (bit0 + 1)) & 1u) != 0u;
        const float mb0 = ((l_word >> bit0) & 1u) ? 0.0f : kMaskBias;
        const float mb1 = ((l_word >> (bit0 + 1)) & 1u) ? 0.0f : kMaskBias;
        float b_lo0, b_lo1, b_hi0, b_hi1;
        const __nv_bfloat16* pb_lo = pb_h + static_cast<int64_t>(lo_ok ? r_lo : 0) * L;
        const __nv_bfloat16* pb_hi = pb_h + static_cast<int64_t>(hi_ok ? r_hi : 0) * L;
        load_pb_pair(pb_lo, kg0, even_L, lo_ok && p0, lo_ok && p1, &b_lo0, &b_lo1);
        load_pb_pair(pb_hi, kg0, even_L, hi_ok && p0, hi_ok && p1, &b_hi0, &b_hi1);
        float s0 = p0 ? fminf(fmaxf(acc_s[j][0] * kAttnScale + b_lo0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        float s1 = p1 ? fminf(fmaxf(acc_s[j][1] * kAttnScale + b_lo1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        float s2 = p0 ? fminf(fmaxf(acc_s[j][2] * kAttnScale + b_hi0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        float s3 = p1 ? fminf(fmaxf(acc_s[j][3] * kAttnScale + b_hi1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        mw_lo = fmaxf(mw_lo, fmaxf(s0, s1));
        mw_hi = fmaxf(mw_hi, fmaxf(s2, s3));
      }
      __syncwarp();
    }
  }

  mw_lo = fmaxf(mw_lo, __shfl_xor_sync(0xffffffffu, mw_lo, 1));
  mw_lo = fmaxf(mw_lo, __shfl_xor_sync(0xffffffffu, mw_lo, 2));
  mw_hi = fmaxf(mw_hi, __shfl_xor_sync(0xffffffffu, mw_hi, 1));
  mw_hi = fmaxf(mw_hi, __shfl_xor_sync(0xffffffffu, mw_hi, 2));
  if (t == 0) { sMax[warp_id][g] = mw_lo; sMax[warp_id][g + 8] = mw_hi; }
  __syncthreads();

  float m_lo = -INFINITY, m_hi = -INFINITY;
  #pragma unroll
  for (int w = 0; w < 8; ++w) {
    m_lo = fmaxf(m_lo, sMax[w][g]);
    m_hi = fmaxf(m_hi, sMax[w][g + 8]);
  }

  // Step 2: O = P @ V with exact round_bf16(fast_expf(sc - m_global)).
  uint32_t p_frag[TPW > 0 ? TPW : 1][2][4];
  float l_lo = 0.0f, l_hi = 0.0f;
  float acc_o[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

  if constexpr (TPW > 0) {
    #pragma unroll
    for (int ti = 0; ti < TPW; ++ti) {
      const int k0 = (ti * 8 + warp_id) * 32;
      if (k0 < L) {
        const uint32_t p_word = meta_seq_word(meta, k0, L, all_ok);
        if constexpr (TPW > 1) {
          const uint32_t l_word = meta_live_word(meta, s, k0, L, all_ok);
          #pragma unroll
          for (int idx = lane; idx < 32 * 4; idx += 32) {
            const int r = idx >> 2;
            const int c8 = idx & 3;
            const int kj = k0 + r;
            const bool l_ok = ((l_word >> r) & 1u) != 0u;
            cp_async_16b_z(smem_u32(&sV[warp_id][swz<4>(r, c8)]),
                           V + (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8, l_ok);
          }
          cp_async_commit();
          cp_async_wait<0>();
          __syncwarp();
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int bit0 = j * 8 + 2 * t;
          const bool p0_ok = ((p_word >> bit0) & 1u) != 0u;
          const bool p1_ok = ((p_word >> (bit0 + 1)) & 1u) != 0u;
          const float pl0 = (lo_ok && p0_ok && m_lo > -INFINITY) ? round_bf16(fast_expf(sc[ti][j][0] - m_lo)) : 0.0f;
          const float pl1 = (lo_ok && p1_ok && m_lo > -INFINITY) ? round_bf16(fast_expf(sc[ti][j][1] - m_lo)) : 0.0f;
          const float ph0 = (hi_ok && p0_ok && m_hi > -INFINITY) ? round_bf16(fast_expf(sc[ti][j][2] - m_hi)) : 0.0f;
          const float ph1 = (hi_ok && p1_ok && m_hi > -INFINITY) ? round_bf16(fast_expf(sc[ti][j][3] - m_hi)) : 0.0f;
          l_lo += pl0 + pl1; l_hi += ph0 + ph1;
          const int kt = j >> 1;
          if ((j & 1) == 0) {
            p_frag[ti][kt][0] = pack_bf16x2(pl0, pl1);
            p_frag[ti][kt][1] = pack_bf16x2(ph0, ph1);
          } else {
            p_frag[ti][kt][2] = pack_bf16x2(pl0, pl1);
            p_frag[ti][kt][3] = pack_bf16x2(ph0, ph1);
          }
        }
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          #pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t bv[4];
            ldmatrix_x4_trans(bv, smem_u32(&sV[warp_id][swz<4>(kt * 16 + lm_r, np * 2 + lm_c8)]));
            uint32_t bv0[2] = {bv[0], bv[1]}, bv1[2] = {bv[2], bv[3]};
            mma_m16n8k16_bf16(acc_o[np * 2 + 0], p_frag[ti][kt], bv0, acc_o[np * 2 + 0]);
            mma_m16n8k16_bf16(acc_o[np * 2 + 1], p_frag[ti][kt], bv1, acc_o[np * 2 + 1]);
          }
        }
        __syncwarp();
      } else {
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          p_frag[ti][kt][0] = p_frag[ti][kt][1] = p_frag[ti][kt][2] = p_frag[ti][kt][3] = 0u;
        }
      }
    }
  } else {
    for (int k0 = warp_id * 32; k0 < L; k0 += 256) {
      const uint32_t p_word = meta_seq_word(meta, k0, L, all_ok);
      const uint32_t l_word = meta_live_word(meta, s, k0, L, all_ok);
      #pragma unroll
      for (int idx = lane; idx < 32 * 4; idx += 32) {
        const int r = idx >> 2;
        const int c8 = idx & 3;
        const int kj = k0 + r;
        const bool l_ok = ((l_word >> r) & 1u) != 0u;
        const int64_t off = (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8;
        cp_async_16b_z(smem_u32(&sK[warp_id][swz<4>(r, c8)]), K + off, l_ok);
        cp_async_16b_z(smem_u32(&sV[warp_id][swz<4>(r, c8)]), V + off, l_ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncwarp();
      float acc_s[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4(bf, smem_u32(&sK[warp_id][swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_s[np * 2 + 0], q_frag[kk], b0, acc_s[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_s[np * 2 + 1], q_frag[kk], b1, acc_s[np * 2 + 1]);
        }
      }
      uint32_t pf[2][4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int bit0 = j * 8 + 2 * t;
        const int kg0 = k0 + bit0;
        const bool p0_ok = ((p_word >> bit0) & 1u) != 0u;
        const bool p1_ok = ((p_word >> (bit0 + 1)) & 1u) != 0u;
        const float mb0 = ((l_word >> bit0) & 1u) ? 0.0f : kMaskBias;
        const float mb1 = ((l_word >> (bit0 + 1)) & 1u) ? 0.0f : kMaskBias;
        float b_lo0, b_lo1, b_hi0, b_hi1;
        const __nv_bfloat16* pb_lo = pb_h + static_cast<int64_t>(lo_ok ? r_lo : 0) * L;
        const __nv_bfloat16* pb_hi = pb_h + static_cast<int64_t>(hi_ok ? r_hi : 0) * L;
        load_pb_pair(pb_lo, kg0, even_L, lo_ok && p0_ok, lo_ok && p1_ok, &b_lo0, &b_lo1);
        load_pb_pair(pb_hi, kg0, even_L, hi_ok && p0_ok, hi_ok && p1_ok, &b_hi0, &b_hi1);
        float s0 = p0_ok ? fminf(fmaxf(acc_s[j][0] * kAttnScale + b_lo0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        float s1 = p1_ok ? fminf(fmaxf(acc_s[j][1] * kAttnScale + b_lo1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        float s2 = p0_ok ? fminf(fmaxf(acc_s[j][2] * kAttnScale + b_hi0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        float s3 = p1_ok ? fminf(fmaxf(acc_s[j][3] * kAttnScale + b_hi1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        const float pl0 = (lo_ok && p0_ok && m_lo > -INFINITY) ? round_bf16(fast_expf(s0 - m_lo)) : 0.0f;
        const float pl1 = (lo_ok && p1_ok && m_lo > -INFINITY) ? round_bf16(fast_expf(s1 - m_lo)) : 0.0f;
        const float ph0 = (hi_ok && p0_ok && m_hi > -INFINITY) ? round_bf16(fast_expf(s2 - m_hi)) : 0.0f;
        const float ph1 = (hi_ok && p1_ok && m_hi > -INFINITY) ? round_bf16(fast_expf(s3 - m_hi)) : 0.0f;
        l_lo += pl0 + pl1; l_hi += ph0 + ph1;
        const int kt = j >> 1;
        if ((j & 1) == 0) {
          pf[kt][0] = pack_bf16x2(pl0, pl1);
          pf[kt][1] = pack_bf16x2(ph0, ph1);
        } else {
          pf[kt][2] = pack_bf16x2(pl0, pl1);
          pf[kt][3] = pack_bf16x2(ph0, ph1);
        }
      }
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bv[4];
          ldmatrix_x4_trans(bv, smem_u32(&sV[warp_id][swz<4>(kt * 16 + lm_r, np * 2 + lm_c8)]));
          uint32_t bv0[2] = {bv[0], bv[1]}, bv1[2] = {bv[2], bv[3]};
          mma_m16n8k16_bf16(acc_o[np * 2 + 0], pf[kt], bv0, acc_o[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_o[np * 2 + 1], pf[kt], bv1, acc_o[np * 2 + 1]);
        }
      }
      __syncwarp();
    }
  }

  l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 1);
  l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 2);
  l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 1);
  l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 2);
  if (t == 0) { sLsum[warp_id][g] = l_lo; sLsum[warp_id][g + 8] = l_hi; }

  // For TPW==1, reuse dead sPB (8 KiB) as sRed[8][16][16] so sK stays 100% cached for Step 4!
  // For TPW!=1, reuse sK (16 KiB) as single-shot sRed[8][16][32] (1 barrier!).
  float (*sRed)[16][32] = reinterpret_cast<float (*)[16][32]>(sK);
  float l_tot_lo = 0.0f, l_tot_hi = 0.0f;
  float o_lo[4][2], o_hi[4][2];
  if constexpr (TPW == 1) {
    float (*sRed16)[16][16] = reinterpret_cast<float (*)[16][16]>(sPB);
    __syncthreads();  // Ensure all warps finished reading sPB in Step 1.
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      #pragma unroll
      for (int qh = 0; qh < 2; ++qh) {
        const int q = half * 2 + qh;
        const int d_loc = qh * 8 + 2 * t;
        sRed16[warp_id][g][d_loc] = acc_o[q][0];     sRed16[warp_id][g][d_loc + 1] = acc_o[q][1];
        sRed16[warp_id][g + 8][d_loc] = acc_o[q][2]; sRed16[warp_id][g + 8][d_loc + 1] = acc_o[q][3];
      }
      __syncthreads();
      if (half == 0) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) { l_tot_lo += sLsum[w][g]; l_tot_hi += sLsum[w][g + 8]; }
      }
      const float il_lo = (lo_ok && l_tot_lo > 0.0f) ? (1.0f / l_tot_lo) : 0.0f;
      const float il_hi = (hi_ok && l_tot_hi > 0.0f) ? (1.0f / l_tot_hi) : 0.0f;
      if (warp_id == 0) {
        #pragma unroll
        for (int qh = 0; qh < 2; ++qh) {
          const int q = half * 2 + qh;
          const int d_loc = qh * 8 + 2 * t;
          float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
          #pragma unroll
          for (int w = 0; w < 8; ++w) {
            s0 += sRed16[w][g][d_loc];     s1 += sRed16[w][g][d_loc + 1];
            s2 += sRed16[w][g + 8][d_loc]; s3 += sRed16[w][g + 8][d_loc + 1];
          }
          o_lo[q][0] = s0 * il_lo; o_lo[q][1] = s1 * il_lo;
          o_hi[q][0] = s2 * il_hi; o_hi[q][1] = s3 * il_hi;
        }
      }
      if (half == 0) __syncthreads();
    }
  } else {
    __syncthreads();  // Ensure all warps finished reading sK in Step 1 (TPW == 0) before reusing as sRed.
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      sRed[warp_id][g][d0] = acc_o[q][0];     sRed[warp_id][g][d0 + 1] = acc_o[q][1];
      sRed[warp_id][g + 8][d0] = acc_o[q][2]; sRed[warp_id][g + 8][d0 + 1] = acc_o[q][3];
    }
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < 8; ++w) { l_tot_lo += sLsum[w][g]; l_tot_hi += sLsum[w][g + 8]; }
    const float il_lo = (lo_ok && l_tot_lo > 0.0f) ? (1.0f / l_tot_lo) : 0.0f;
    const float il_hi = (hi_ok && l_tot_hi > 0.0f) ? (1.0f / l_tot_hi) : 0.0f;
    if (warp_id == 0) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          s0 += sRed[w][g][d0];     s1 += sRed[w][g][d0 + 1];
          s2 += sRed[w][g + 8][d0]; s3 += sRed[w][g + 8][d0 + 1];
        }
        o_lo[q][0] = s0 * il_lo; o_lo[q][1] = s1 * il_lo;
        o_hi[q][0] = s2 * il_hi; o_hi[q][1] = s3 * il_hi;
      }
    }
    __syncthreads();
  }

  // Step 3: Warp 0 writes dG, dWA_out, m_out, inv_l_out, delta_out (zero atomics!).
  const float inv_l_lo = (lo_ok && l_tot_lo > 0.0f) ? (1.0f / l_tot_lo) : 0.0f;
  const float inv_l_hi = (hi_ok && l_tot_hi > 0.0f) ? (1.0f / l_tot_hi) : 0.0f;
  if (warp_id == 0) {
    uint32_t* sDWA_u32 = reinterpret_cast<uint32_t*>(sDWA);
    float d_lo = 0.0f, d_hi = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
      const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
      float w0 = 0, w1 = 0, w2 = 0, w3 = 0;
      if (r_lo < L) {
        const int64_t off = (s_row_base + r_lo) * kCm + hd_off + d0;
        uint32_t dgo = 0u, dw = 0u;
        if (lo_ok) {
          uint32_t dog = *reinterpret_cast<const uint32_t*>(d_ogated + off);
          uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
          if (!lo_msa) { dog = sanitize_bf16x2(dog); gv = sanitize_bf16x2(gv); }
          float gs0 = sigmoidf_fast(bf16_lo(gv) + gb0), gs1 = sigmoidf_fast(bf16_hi(gv) + gb1);
          w0 = round_bf16(bf16_lo(dog) * gs0); w1 = round_bf16(bf16_hi(dog) * gs1);
          dw = pack_bf16x2(w0, w1);
          d_lo += w0 * o_lo[q][0] + w1 * o_lo[q][1];
          dgo = pack_bf16x2(bf16_lo(dog) * round_bf16(o_lo[q][0] * gs0) * (1.0f - gs0),
                            bf16_hi(dog) * round_bf16(o_lo[q][1] * gs1) * (1.0f - gs1));
        }
        *reinterpret_cast<uint32_t*>(dG + off) = dgo;
        *reinterpret_cast<uint32_t*>(dWA_out + off) = dw;
      }
      if (r_hi < L) {
        const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
        uint32_t dgo = 0u, dw = 0u;
        if (hi_ok) {
          uint32_t dog = *reinterpret_cast<const uint32_t*>(d_ogated + off);
          uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
          if (!hi_msa) { dog = sanitize_bf16x2(dog); gv = sanitize_bf16x2(gv); }
          float gs0 = sigmoidf_fast(bf16_lo(gv) + gb0), gs1 = sigmoidf_fast(bf16_hi(gv) + gb1);
          w2 = round_bf16(bf16_lo(dog) * gs0); w3 = round_bf16(bf16_hi(dog) * gs1);
          dw = pack_bf16x2(w2, w3);
          d_hi += w2 * o_hi[q][0] + w3 * o_hi[q][1];
          dgo = pack_bf16x2(bf16_lo(dog) * round_bf16(o_hi[q][0] * gs0) * (1.0f - gs0),
                            bf16_hi(dog) * round_bf16(o_hi[q][1] * gs1) * (1.0f - gs1));
        }
        *reinterpret_cast<uint32_t*>(dG + off) = dgo;
        *reinterpret_cast<uint32_t*>(dWA_out + off) = dw;
      }
      const int c8 = d0 >> 3;
      sDWA_u32[(swz<4>(g, c8) << 2) + t] = pack_bf16x2(w0, w1);
      sDWA_u32[(swz<4>(g + 8, c8) << 2) + t] = pack_bf16x2(w2, w3);
    }
    d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 1);
    d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 2);
    d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 1);
    d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 2);
    if (t == 0) {
      const int64_t sh_base = static_cast<int64_t>(sh) * L;
      sDelta[g] = d_lo;
      sDelta[g + 8] = d_hi;
      if (r_lo < L) {
        m_out[sh_base + r_lo] = m_lo;
        inv_l_out[sh_base + r_lo] = inv_l_lo;
        delta_out[sh_base + r_lo] = d_lo;
      }
      if (r_hi < L) {
        m_out[sh_base + r_hi] = m_hi;
        inv_l_out[sh_base + r_hi] = inv_l_hi;
        delta_out[sh_base + r_hi] = d_hi;
      }
    }
  }
  __syncthreads();

  if (singleton_live) {
    if (warp_id == 0) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        if (r_lo < L) *reinterpret_cast<uint32_t*>(dQ + (s_row_base + r_lo) * kCm + hd_off + d0) = 0u;
        if (r_hi < L) *reinterpret_cast<uint32_t*>(dQ + (s_row_base + r_hi) * kCm + hd_off + d0) = 0u;
      }
    }
    return;
  }

  const float delta_lo = sDelta[g];
  const float delta_hi = sDelta[g + 8];
  uint32_t dwa_frag[2][4];
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    ldmatrix_x4(dwa_frag[kk], smem_u32(&sDWA[swz<4>(lm_r, kk * 2 + lm_c8)]));
  }

  // Step 4: dP = dWA @ V^T -> dS -> dQ = (dS @ K) * scale (zero atomics!).
  float acc_dq[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  if constexpr (TPW > 0) {
    #pragma unroll
    for (int ti = 0; ti < TPW; ++ti) {
      const int k0 = (ti * 8 + warp_id) * 32;
      if (k0 < L) {
        // For TPW==1, both sK and sV stay cached across Step 2 (sRed used sPB)!
        if constexpr (TPW > 1) {
          const uint32_t l_word = meta_live_word(meta, s, k0, L, all_ok);
          #pragma unroll
          for (int idx = lane; idx < 32 * 4; idx += 32) {
            const int r = idx >> 2;
            const int c8 = idx & 3;
            const int kj = k0 + r;
            const bool l_ok = ((l_word >> r) & 1u) != 0u;
            const int64_t off = (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8;
            cp_async_16b_z(smem_u32(&sK[warp_id][swz<4>(r, c8)]), K + off, l_ok);
            cp_async_16b_z(smem_u32(&sV[warp_id][swz<4>(r, c8)]), V + off, l_ok);
          }
          cp_async_commit();
          cp_async_wait<0>();
          __syncwarp();
        }
        float acc_dp[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          #pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t bv[4];
            ldmatrix_x4(bv, smem_u32(&sV[warp_id][swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
            uint32_t bv0[2] = {bv[0], bv[1]}, bv1[2] = {bv[2], bv[3]};
            mma_m16n8k16_bf16(acc_dp[np * 2 + 0], dwa_frag[kk], bv0, acc_dp[np * 2 + 0]);
            mma_m16n8k16_bf16(acc_dp[np * 2 + 1], dwa_frag[kk], bv1, acc_dp[np * 2 + 1]);
          }
        }
        uint32_t ds_frag[2][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kt = j >> 1;
          const uint32_t u_lo = ((j & 1) == 0) ? p_frag[ti][kt][0] : p_frag[ti][kt][2];
          const uint32_t u_hi = ((j & 1) == 0) ? p_frag[ti][kt][1] : p_frag[ti][kt][3];
          const bool uc0 = ((unclip_mask[ti] >> (j * 4 + 0)) & 1u) != 0u;
          const bool uc1 = ((unclip_mask[ti] >> (j * 4 + 1)) & 1u) != 0u;
          const bool uc2 = ((unclip_mask[ti] >> (j * 4 + 2)) & 1u) != 0u;
          const bool uc3 = ((unclip_mask[ti] >> (j * 4 + 3)) & 1u) != 0u;
          const float ds0 = (lo_ok && uc0) ? ((bf16_lo(u_lo) * inv_l_lo) * (acc_dp[j][0] - delta_lo)) : 0.0f;
          const float ds1 = (lo_ok && uc1) ? ((bf16_hi(u_lo) * inv_l_lo) * (acc_dp[j][1] - delta_lo)) : 0.0f;
          const float ds2 = (hi_ok && uc2) ? ((bf16_lo(u_hi) * inv_l_hi) * (acc_dp[j][2] - delta_hi)) : 0.0f;
          const float ds3 = (hi_ok && uc3) ? ((bf16_hi(u_hi) * inv_l_hi) * (acc_dp[j][3] - delta_hi)) : 0.0f;
          if ((j & 1) == 0) {
            ds_frag[kt][0] = pack_bf16x2(ds0, ds1);
            ds_frag[kt][1] = pack_bf16x2(ds2, ds3);
          } else {
            ds_frag[kt][2] = pack_bf16x2(ds0, ds1);
            ds_frag[kt][3] = pack_bf16x2(ds2, ds3);
          }
        }
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          #pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t bf[4];
            ldmatrix_x4_trans(bf, smem_u32(&sK[warp_id][swz<4>(kt * 16 + lm_r, np * 2 + lm_c8)]));
            uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
            mma_m16n8k16_bf16(acc_dq[np * 2 + 0], ds_frag[kt], b0, acc_dq[np * 2 + 0]);
            mma_m16n8k16_bf16(acc_dq[np * 2 + 1], ds_frag[kt], b1, acc_dq[np * 2 + 1]);
          }
        }
        __syncwarp();
      }
    }
  } else {
    for (int k0 = warp_id * 32; k0 < L; k0 += 256) {
      const uint32_t p_word = meta_seq_word(meta, k0, L, all_ok);
      const uint32_t l_word = meta_live_word(meta, s, k0, L, all_ok);
      #pragma unroll
      for (int idx = lane; idx < 32 * 4; idx += 32) {
        const int r = idx >> 2;
        const int c8 = idx & 3;
        const int kj = k0 + r;
        const bool l_ok = ((l_word >> r) & 1u) != 0u;
        const int64_t off = (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8;
        cp_async_16b_z(smem_u32(&sK[warp_id][swz<4>(r, c8)]), K + off, l_ok);
        cp_async_16b_z(smem_u32(&sV[warp_id][swz<4>(r, c8)]), V + off, l_ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncwarp();
      // Compute S -> exact BF16 exp(S-m) (0 if clipped) BEFORE acc_dp to cut peak regs!
      uint32_t pf_loc[2][4];
      {
        float acc_s[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          #pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t bk[4];
            ldmatrix_x4(bk, smem_u32(&sK[warp_id][swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
            uint32_t bk0[2] = {bk[0], bk[1]}, bk1[2] = {bk[2], bk[3]};
            mma_m16n8k16_bf16(acc_s[np * 2 + 0], q_frag[kk], bk0, acc_s[np * 2 + 0]);
            mma_m16n8k16_bf16(acc_s[np * 2 + 1], q_frag[kk], bk1, acc_s[np * 2 + 1]);
          }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int bit0 = j * 8 + 2 * t;
          const int kg0 = k0 + bit0;
          const bool p0 = ((p_word >> bit0) & 1u) != 0u;
          const bool p1 = ((p_word >> (bit0 + 1)) & 1u) != 0u;
          const float mb0 = ((l_word >> bit0) & 1u) ? 0.0f : kMaskBias;
          const float mb1 = ((l_word >> (bit0 + 1)) & 1u) ? 0.0f : kMaskBias;
          float b0, b1;
          load_pb_pair(pb_h + static_cast<int64_t>(lo_ok ? r_lo : 0) * L, kg0, even_L, lo_ok && p0, lo_ok && p1, &b0, &b1);
          float r0 = acc_s[j][0] * kAttnScale + b0 + mb0;
          float r1 = acc_s[j][1] * kAttnScale + b1 + mb1;
          const float pl0 = (lo_ok && p0 && r0 >= -kLogitClip && r0 <= kLogitClip && m_lo > -INFINITY) ? round_bf16(fast_expf(r0 - m_lo)) : 0.0f;
          const float pl1 = (lo_ok && p1 && r1 >= -kLogitClip && r1 <= kLogitClip && m_lo > -INFINITY) ? round_bf16(fast_expf(r1 - m_lo)) : 0.0f;
          load_pb_pair(pb_h + static_cast<int64_t>(hi_ok ? r_hi : 0) * L, kg0, even_L, hi_ok && p0, hi_ok && p1, &b0, &b1);
          r0 = acc_s[j][2] * kAttnScale + b0 + mb0;
          r1 = acc_s[j][3] * kAttnScale + b1 + mb1;
          const float ph0 = (hi_ok && p0 && r0 >= -kLogitClip && r0 <= kLogitClip && m_hi > -INFINITY) ? round_bf16(fast_expf(r0 - m_hi)) : 0.0f;
          const float ph1 = (hi_ok && p1 && r1 >= -kLogitClip && r1 <= kLogitClip && m_hi > -INFINITY) ? round_bf16(fast_expf(r1 - m_hi)) : 0.0f;
          const int kt = j >> 1;
          if ((j & 1) == 0) {
            pf_loc[kt][0] = pack_bf16x2(pl0, pl1);
            pf_loc[kt][1] = pack_bf16x2(ph0, ph1);
          } else {
            pf_loc[kt][2] = pack_bf16x2(pl0, pl1);
            pf_loc[kt][3] = pack_bf16x2(ph0, ph1);
          }
        }
      }
      float acc_dp[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bv[4];
          ldmatrix_x4(bv, smem_u32(&sV[warp_id][swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
          uint32_t bv0[2] = {bv[0], bv[1]}, bv1[2] = {bv[2], bv[3]};
          mma_m16n8k16_bf16(acc_dp[np * 2 + 0], dwa_frag[kk], bv0, acc_dp[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_dp[np * 2 + 1], dwa_frag[kk], bv1, acc_dp[np * 2 + 1]);
        }
      }
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = kt * 2 + jj;
          const uint32_t u_lo = pf_loc[kt][jj * 2 + 0];
          const uint32_t u_hi = pf_loc[kt][jj * 2 + 1];
          const float ds0 = (bf16_lo(u_lo) * inv_l_lo) * (acc_dp[j][0] - delta_lo);
          const float ds1 = (bf16_hi(u_lo) * inv_l_lo) * (acc_dp[j][1] - delta_lo);
          const float ds2 = (bf16_lo(u_hi) * inv_l_hi) * (acc_dp[j][2] - delta_hi);
          const float ds3 = (bf16_hi(u_hi) * inv_l_hi) * (acc_dp[j][3] - delta_hi);
          pf_loc[kt][jj * 2 + 0] = pack_bf16x2(ds0, ds1);
          pf_loc[kt][jj * 2 + 1] = pack_bf16x2(ds2, ds3);
        }
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4_trans(bf, smem_u32(&sK[warp_id][swz<4>(kt * 16 + lm_r, np * 2 + lm_c8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_dq[np * 2 + 0], pf_loc[kt], b0, acc_dq[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_dq[np * 2 + 1], pf_loc[kt], b1, acc_dq[np * 2 + 1]);
        }
      }
      __syncwarp();
    }
  }

  __syncthreads();  // Ensure all warps finished reading sK before reusing as sRed[8][16][32]!
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int d0 = q * 8 + 2 * t;
    sRed[warp_id][g][d0] = acc_dq[q][0];     sRed[warp_id][g][d0 + 1] = acc_dq[q][1];
    sRed[warp_id][g + 8][d0] = acc_dq[q][2]; sRed[warp_id][g + 8][d0 + 1] = acc_dq[q][3];
  }
  __syncthreads();
  if (warp_id == 0) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        s0 += sRed[w][g][d0];     s1 += sRed[w][g][d0 + 1];
        s2 += sRed[w][g + 8][d0]; s3 += sRed[w][g + 8][d0 + 1];
      }
      if (r_lo < L) {
        *reinterpret_cast<uint32_t*>(dQ + (s_row_base + r_lo) * kCm + hd_off + d0) =
            lo_ok ? pack_bf16x2(s0 * kAttnScale, s1 * kAttnScale) : 0u;
      }
      if (r_hi < L) {
        *reinterpret_cast<uint32_t*>(dQ + (s_row_base + r_hi) * kCm + hd_off + d0) =
            hi_ok ? pack_bf16x2(s2 * kAttnScale, s3 * kAttnScale) : 0u;
      }
    }
  }
}

// ============================================================================
// 7. Pass 2 (KV-outer) Attention Backward: dK, dV (ZERO atomics, ZERO sPt/sDSt!)
//    Uses S^T = K @ Q^T and dP^T = V @ dWA^T so P^T and dS^T are ALREADY in
//    exact mma.sync.m16n8k16 A-operand register layout!
//    Grid: (ceil(L / 16), S * 8), 128 threads (4 warps split Q tiles of 16).
//    Total static SMEM: 12 KiB (massive occupancy on ALL 5 arches!).
// ============================================================================

__global__ void __launch_bounds__(128, 4) mr_v2_attn_bwd_kv_pass_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dWA,
    const __nv_bfloat16* __restrict__ pair_bias,  // [8, L, L]
    const float* __restrict__ m_in,               // [S*8, L]
    const float* __restrict__ inv_l_in,           // [S*8, L]
    const float* __restrict__ delta_in,           // [S*8, L]
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    const MrMaskMeta* __restrict__ meta,
    int S, int L) {
  __shared__ uint4 sQ[4][16 * 4];    // 4 KiB (reused as sRed[4][16][16] = 4 KiB)
  __shared__ uint4 sDWA[4][16 * 4];  // 4 KiB
  __shared__ __nv_bfloat16 sPB[4][16][16];  // 2 KiB
  __shared__ float sM[4][16];        // 256 B
  __shared__ float sInv[4][16];      // 256 B
  __shared__ float sDel[4][16];      // 256 B (total ~11.0 KiB static SMEM!)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // 0..3
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int sh = blockIdx.y;
  const int s = sh >> 3;
  const int h = sh & 7;
  const int k_blk = blockIdx.x * 16;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t s_row_base = static_cast<int64_t>(s) * L;
  const int64_t sh_base = static_cast<int64_t>(sh) * L;
  const int hd_off = h * kDh;

  const bool all_ok = (__ldg(&meta->all_unmasked) != 0u);
  const int n_phys = all_ok ? L : __ldg(&meta->n_phys);
  const int n_live = all_ok ? L : __ldg(&meta->n_live[s]);
  const bool all_log_masked = (n_phys > 0) && (n_live == 0);
  const bool singleton_live = (n_live == 1);

  const int k_lo = k_blk + g;
  const int k_hi = k_lo + 8;
  const bool k_lo_phys = meta_seq_ok(meta, k_lo, L, all_ok);
  const bool k_hi_phys = meta_seq_ok(meta, k_hi, L, all_ok);
  const bool k_lo_msa = k_lo_phys && meta_live_ok(meta, s, k_lo, L, all_ok);
  const bool k_hi_msa = k_hi_phys && meta_live_ok(meta, s, k_hi, L, all_ok);

  if (n_phys == 0) {
    if (warp_id == 0) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        if (k_lo < L) {
          *reinterpret_cast<uint32_t*>(dK + (s_row_base + k_lo) * kCm + hd_off + d0) = 0u;
          *reinterpret_cast<uint32_t*>(dV + (s_row_base + k_lo) * kCm + hd_off + d0) = 0u;
        }
        if (k_hi < L) {
          *reinterpret_cast<uint32_t*>(dK + (s_row_base + k_hi) * kCm + hd_off + d0) = 0u;
          *reinterpret_cast<uint32_t*>(dV + (s_row_base + k_hi) * kCm + hd_off + d0) = 0u;
        }
      }
    }
    return;
  }

  if (all_log_masked) {
    // Exact uniform 1/n_phys backward: dK = 0, dV[kj] = pu * sum_{q: seq_ok(q)} dWA[q].
    const float pu = round_bf16(1.0f / static_cast<float>(n_phys));
    float dv_acc[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
    for (int qi = warp_id; qi < L; qi += 4) {
      if (!meta_seq_ok(meta, qi, L, all_ok)) continue;
      const int64_t off_q = (s_row_base + qi) * kCm + hd_off;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        const uint32_t dw = *reinterpret_cast<const uint32_t*>(dWA + off_q + d0);
        dv_acc[q][0] += bf16_lo(dw);
        dv_acc[q][1] += bf16_hi(dw);
      }
    }
    // Reduce dv_acc[4][2] across 4 warps using sQ (4 KiB).
    float* sRedFlat = reinterpret_cast<float*>(sQ);  // [4][32] = 512 B (reused across g=0..7)
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      if (g == 0) {
        sRedFlat[warp_id * 32 + d0] = dv_acc[q][0];
        sRedFlat[warp_id * 32 + d0 + 1] = dv_acc[q][1];
      }
    }
    __syncthreads();
    if (warp_id == 0) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        const float v0 = (sRedFlat[0 * 32 + d0] + sRedFlat[1 * 32 + d0] +
                          sRedFlat[2 * 32 + d0] + sRedFlat[3 * 32 + d0]) * pu;
        const float v1 = (sRedFlat[0 * 32 + d0 + 1] + sRedFlat[1 * 32 + d0 + 1] +
                          sRedFlat[2 * 32 + d0 + 1] + sRedFlat[3 * 32 + d0 + 1]) * pu;
        const uint32_t packed = pack_bf16x2(v0, v1);
        if (k_lo < L) {
          *reinterpret_cast<uint32_t*>(dK + (s_row_base + k_lo) * kCm + hd_off + d0) = 0u;
          *reinterpret_cast<uint32_t*>(dV + (s_row_base + k_lo) * kCm + hd_off + d0) = k_lo_phys ? packed : 0u;
        }
        if (k_hi < L) {
          *reinterpret_cast<uint32_t*>(dK + (s_row_base + k_hi) * kCm + hd_off + d0) = 0u;
          *reinterpret_cast<uint32_t*>(dV + (s_row_base + k_hi) * kCm + hd_off + d0) = k_hi_phys ? packed : 0u;
        }
      }
    }
    return;
  }

  // Load K[16, 32] and V[16, 32] once into sQ[0]/sDWA[0] -> register fragments k_frag/v_frag!
  if (tid < 16 * 4) {
    const int r = tid >> 2;
    const int c8 = tid & 3;
    const int kj = k_blk + r;
    const bool l_ok = meta_live_ok(meta, s, kj, L, all_ok);
    const int64_t off = (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8;
    cp_async_16b_z(smem_u32(&sQ[0][swz<4>(r, c8)]), K + off, l_ok);
    cp_async_16b_z(smem_u32(&sDWA[0][swz<4>(r, c8)]), V + off, l_ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  uint32_t k_frag[2][4], v_frag[2][4];
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    ldmatrix_x4(k_frag[kk], smem_u32(&sQ[0][swz<4>(lm_r, kk * 2 + lm_c8)]));
    ldmatrix_x4(v_frag[kk], smem_u32(&sDWA[0][swz<4>(lm_r, kk * 2 + lm_c8)]));
  }
  __syncthreads();

  const __nv_bfloat16* pb_h = pair_bias + static_cast<int64_t>(h) * T;
  float acc_dk[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  float acc_dv[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

  for (int q0 = warp_id * 16; q0 < L; q0 += 64) {
    // Load Q[16, 32], dWA[16, 32], pb[16, 16], m/inv_l/delta[16] for this warp (pure cp.async)!
    #pragma unroll
    for (int idx = lane; idx < 16 * 4; idx += 32) {
      const int r = idx >> 2;
      const int c8 = idx & 3;
      const int qi = q0 + r;
      const bool ok = meta_seq_ok(meta, qi, L, all_ok);
      const int64_t off = (s_row_base + (ok ? qi : 0)) * kCm + hd_off + c8 * 8;
      cp_async_16b_z(smem_u32(&sQ[warp_id][swz<4>(r, c8)]), Q + off, ok);
      cp_async_16b_z(smem_u32(&sDWA[warp_id][swz<4>(r, c8)]), dWA + off, ok);
    }
    // Coalesced PB load: uint4 fast path when (L % 8 == 0), else scalar.
    if ((L & 7) == 0) {
      const int rl = lane >> 1;
      const int c8 = lane & 1;
      const int qi = q0 + rl;
      const bool q_ok = meta_seq_ok(meta, qi, L, all_ok);
      cp_async_16b_z(
          smem_u32(&sPB[warp_id][rl][c8 * 8]),
          pb_h + static_cast<int64_t>(q_ok ? qi : 0) * L + k_blk + c8 * 8,
          q_ok && (k_blk + c8 * 8 < L));
    } else {
      const int kl = lane & 15;
      const int kj = k_blk + kl;
      const bool k_ok = meta_seq_ok(meta, kj, L, all_ok);
      #pragma unroll
      for (int rl = (lane >> 4); rl < 16; rl += 2) {
        const int qi = q0 + rl;
        const bool q_ok = meta_seq_ok(meta, qi, L, all_ok);
        sPB[warp_id][rl][kl] =
            (q_ok && k_ok) ? __ldg(pb_h + static_cast<int64_t>(qi) * L + kj) : f32_to_bf16(0.0f);
      }
    }
    if (lane < 16) {
      const int qi = q0 + lane;
      const bool ok = meta_seq_ok(meta, qi, L, all_ok);
      sM[warp_id][lane] = ok ? __ldg(m_in + sh_base + qi) : -INFINITY;
      sInv[warp_id][lane] = ok ? __ldg(inv_l_in + sh_base + qi) : 0.0f;
      sDel[warp_id][lane] = ok ? __ldg(delta_in + sh_base + qi) : 0.0f;
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncwarp();

    // S^T[16, 16] = K[16, 32] @ Q[16, 32]^T  and  dP^T[16, 16] = V[16, 32] @ dWA[16, 32]^T
    float st[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    float dpt[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t bq[4], bd[4];
      ldmatrix_x4(bq, smem_u32(&sQ[warp_id][swz<4>(bt_n, kk * 2 + bt_k8)]));
      uint32_t bq0[2] = {bq[0], bq[1]}, bq1[2] = {bq[2], bq[3]};
      mma_m16n8k16_bf16(st[0], k_frag[kk], bq0, st[0]);
      mma_m16n8k16_bf16(st[1], k_frag[kk], bq1, st[1]);
      if (!singleton_live) {
        ldmatrix_x4(bd, smem_u32(&sDWA[warp_id][swz<4>(bt_n, kk * 2 + bt_k8)]));
        uint32_t bd0[2] = {bd[0], bd[1]}, bd1[2] = {bd[2], bd[3]};
        mma_m16n8k16_bf16(dpt[0], v_frag[kk], bd0, dpt[0]);
        mma_m16n8k16_bf16(dpt[1], v_frag[kk], bd1, dpt[1]);
      }
    }

    // Build P^T and dS^T directly in exact A-operand registers (ZERO SMEM transpose!).
    const float mb_lo = k_lo_msa ? 0.0f : kMaskBias;
    const float mb_hi = k_hi_msa ? 0.0f : kMaskBias;
    uint32_t af_p[4], af_ds[4];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int ql0 = j * 8 + 2 * t;
      const int ql1 = ql0 + 1;
      const int qg0 = q0 + ql0;
      const int qg1 = q0 + ql1;
      const bool q0_ok = meta_seq_ok(meta, qg0, L, all_ok);
      const bool q1_ok = meta_seq_ok(meta, qg1, L, all_ok);
      const float m0 = sM[warp_id][ql0], m1 = sM[warp_id][ql1];
      const float il0 = sInv[warp_id][ql0], il1 = sInv[warp_id][ql1];
      const float del0 = sDel[warp_id][ql0], del1 = sDel[warp_id][ql1];

      const float r0 = st[j][0] * kAttnScale + bf16_to_f32(sPB[warp_id][ql0][g]) + mb_lo;
      const float r1 = st[j][1] * kAttnScale + bf16_to_f32(sPB[warp_id][ql1][g]) + mb_lo;
      const float r2 = st[j][2] * kAttnScale + bf16_to_f32(sPB[warp_id][ql0][g + 8]) + mb_hi;
      const float r3 = st[j][3] * kAttnScale + bf16_to_f32(sPB[warp_id][ql1][g + 8]) + mb_hi;

      const float c0 = fminf(fmaxf(r0, -kLogitClip), kLogitClip);
      const float c1 = fminf(fmaxf(r1, -kLogitClip), kLogitClip);
      const float c2 = fminf(fmaxf(r2, -kLogitClip), kLogitClip);
      const float c3 = fminf(fmaxf(r3, -kLogitClip), kLogitClip);

      const float pn0 = (k_lo_msa && q0_ok && m0 > -INFINITY) ? (round_bf16(fast_expf(c0 - m0)) * il0) : 0.0f;
      const float pn1 = (k_lo_msa && q1_ok && m1 > -INFINITY) ? (round_bf16(fast_expf(c1 - m1)) * il1) : 0.0f;
      const float pn2 = (k_hi_msa && q0_ok && m0 > -INFINITY) ? (round_bf16(fast_expf(c2 - m0)) * il0) : 0.0f;
      const float pn3 = (k_hi_msa && q1_ok && m1 > -INFINITY) ? (round_bf16(fast_expf(c3 - m1)) * il1) : 0.0f;

      const bool uc0 = (!singleton_live && k_lo_msa && q0_ok && r0 >= -kLogitClip && r0 <= kLogitClip);
      const bool uc1 = (!singleton_live && k_lo_msa && q1_ok && r1 >= -kLogitClip && r1 <= kLogitClip);
      const bool uc2 = (!singleton_live && k_hi_msa && q0_ok && r2 >= -kLogitClip && r2 <= kLogitClip);
      const bool uc3 = (!singleton_live && k_hi_msa && q1_ok && r3 >= -kLogitClip && r3 <= kLogitClip);

      const float ds0 = uc0 ? (pn0 * (dpt[j][0] - del0)) : 0.0f;
      const float ds1 = uc1 ? (pn1 * (dpt[j][1] - del1)) : 0.0f;
      const float ds2 = uc2 ? (pn2 * (dpt[j][2] - del0)) : 0.0f;
      const float ds3 = uc3 ? (pn3 * (dpt[j][3] - del1)) : 0.0f;

      af_p[j * 2 + 0] = pack_bf16x2(pn0, pn1);
      af_p[j * 2 + 1] = pack_bf16x2(pn2, pn3);
      af_ds[j * 2 + 0] = pack_bf16x2(ds0, ds1);
      af_ds[j * 2 + 1] = pack_bf16x2(ds2, ds3);
    }

    // acc_dk += dS^T @ Q  and  acc_dv += P^T @ dWA
    #pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t bq[4], bd[4];
      ldmatrix_x4_trans(bq, smem_u32(&sQ[warp_id][swz<4>(lm_r, np * 2 + lm_c8)]));
      ldmatrix_x4_trans(bd, smem_u32(&sDWA[warp_id][swz<4>(lm_r, np * 2 + lm_c8)]));
      uint32_t bq0[2] = {bq[0], bq[1]}, bq1[2] = {bq[2], bq[3]};
      uint32_t bd0[2] = {bd[0], bd[1]}, bd1[2] = {bd[2], bd[3]};
      if (!singleton_live) {
        mma_m16n8k16_bf16(acc_dk[np * 2 + 0], af_ds, bq0, acc_dk[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_dk[np * 2 + 1], af_ds, bq1, acc_dk[np * 2 + 1]);
      }
      mma_m16n8k16_bf16(acc_dv[np * 2 + 0], af_p, bd0, acc_dv[np * 2 + 0]);
      mma_m16n8k16_bf16(acc_dv[np * 2 + 1], af_p, bd1, acc_dv[np * 2 + 1]);
    }
    __syncwarp();
  }
  __syncthreads();

  // Reduce acc_dk and acc_dv across 4 warps inside sQ (4 KiB) + sDWA (4 KiB) half-D -> BF16 write!
  float (*sRedK)[16][16] = reinterpret_cast<float (*)[16][16]>(sQ);    // 4 KiB
  float (*sRedV)[16][16] = reinterpret_cast<float (*)[16][16]>(sDWA);  // 4 KiB
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    #pragma unroll
    for (int qh = 0; qh < 2; ++qh) {
      const int q = half * 2 + qh;
      const int d_loc = qh * 8 + 2 * t;
      sRedK[warp_id][g][d_loc] = acc_dk[q][0];     sRedK[warp_id][g][d_loc + 1] = acc_dk[q][1];
      sRedK[warp_id][g + 8][d_loc] = acc_dk[q][2]; sRedK[warp_id][g + 8][d_loc + 1] = acc_dk[q][3];
      sRedV[warp_id][g][d_loc] = acc_dv[q][0];     sRedV[warp_id][g][d_loc + 1] = acc_dv[q][1];
      sRedV[warp_id][g + 8][d_loc] = acc_dv[q][2]; sRedV[warp_id][g + 8][d_loc + 1] = acc_dv[q][3];
    }
    __syncthreads();
    if (warp_id == 0) {
      #pragma unroll
      for (int qh = 0; qh < 2; ++qh) {
        const int q = half * 2 + qh;
        const int d0 = q * 8 + 2 * t;
        const int d_loc = qh * 8 + 2 * t;
        float k0 = 0, k1 = 0, k2 = 0, k3 = 0;
        float v0 = 0, v1 = 0, v2 = 0, v3 = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
          k0 += sRedK[w][g][d_loc];     k1 += sRedK[w][g][d_loc + 1];
          k2 += sRedK[w][g + 8][d_loc]; k3 += sRedK[w][g + 8][d_loc + 1];
          v0 += sRedV[w][g][d_loc];     v1 += sRedV[w][g][d_loc + 1];
          v2 += sRedV[w][g + 8][d_loc]; v3 += sRedV[w][g + 8][d_loc + 1];
        }
        if (k_lo < L) {
          const int64_t off = (s_row_base + k_lo) * kCm + hd_off + d0;
          *reinterpret_cast<uint32_t*>(dK + off) =
              (k_lo_msa && !singleton_live) ? pack_bf16x2(k0 * kAttnScale, k1 * kAttnScale) : 0u;
          *reinterpret_cast<uint32_t*>(dV + off) =
              k_lo_msa ? pack_bf16x2(v0, v1) : 0u;
        }
        if (k_hi < L) {
          const int64_t off = (s_row_base + k_hi) * kCm + hd_off + d0;
          *reinterpret_cast<uint32_t*>(dK + off) =
              (k_hi_msa && !singleton_live) ? pack_bf16x2(k2 * kAttnScale, k3 * kAttnScale) : 0u;
          *reinterpret_cast<uint32_t*>(dV + off) =
              k_hi_msa ? pack_bf16x2(v2, v3) : 0u;
        }
      }
    }
    if (half == 0) __syncthreads();
  }
}

// ============================================================================
// 8a. Pass 3a: Zero-Atomic dB written IN-PLACE over dead pair_bias[8, L, L]!
//     Each CTA owns a disjoint [8, 16, 16] tile; reads pb completely during S
//     loop before overwriting with BF16 dB (0 extra scratch bytes for ALL L!).
//     Grid: (ceil(L / 16), ceil(L / 16)), 256 threads (8 warps = 1 warp/head).
// ============================================================================

// Const-safe Pass 3a variant: reads const saved pb_in, writes disjoint dB_out.
__global__ void __launch_bounds__(256, 3) mr_v2_db_bwd_ro_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dWA,
    const __nv_bfloat16* __restrict__ pb_in,      // IN (read-only): pair_bias [8, L, L]
    __nv_bfloat16* __restrict__ dB_out,           // OUT (disjoint): dB [8, L, L]
    const float* __restrict__ m_in,
    const float* __restrict__ inv_l_in,
    const float* __restrict__ delta_in,
    const MrMaskMeta* __restrict__ meta,
    int S, int L) {
  __shared__ uint4 sQ[8][16 * 4];
  __shared__ uint4 sK[8][16 * 4];
  __shared__ float sDB[8][16][16];
  __shared__ float sM[8][16];
  __shared__ float sInv[8][16];
  __shared__ float sDel[8][16];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int i0 = blockIdx.x * 16;
  const int j0 = blockIdx.y * 16;
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int jl0 = j * 8 + 2 * t;
    sDB[warp_id][g][jl0] = 0.0f;
    sDB[warp_id][g][jl0 + 1] = 0.0f;
    sDB[warp_id][g + 8][jl0] = 0.0f;
    sDB[warp_id][g + 8][jl0 + 1] = 0.0f;
  }

  if ((__ldg(&meta->all_unmasked) != 0u) || (__ldg(&meta->n_phys) > 0)) {
    for (int s = 0; s < S; ++s) {
      const bool all_ok = (__ldg(&meta->all_unmasked) != 0u);
      const int n_live_s = all_ok ? L : __ldg(&meta->n_live[s]);
      if (n_live_s <= 1) continue;
      const uint32_t i_bits = meta_half_word(meta->seq_bits, i0, L, all_ok);
      const uint32_t j_bits = meta_half_word(meta->seq_bits, j0, L, all_ok);
      const uint32_t jl_bits = meta_half_word(meta->live_bits[s], j0, L, all_ok);
      const int64_t s_row_base = static_cast<int64_t>(s) * L;

      #pragma unroll
      for (int idx = tid; idx < 16 * 32; idx += 256) {
        const int r = idx >> 5;
        const int col8 = idx & 31;
        const int h_l = col8 >> 2;
        const int c8 = col8 & 3;
        const bool q_ok = ((i_bits >> r) & 1u) != 0u;
        const bool k_ok = ((jl_bits >> r) & 1u) != 0u;
        cp_async_16b_z(smem_u32(&sQ[h_l][swz<4>(r, c8)]),
                       Q + (s_row_base + (q_ok ? (i0 + r) : 0)) * kCm + col8 * 8, q_ok);
        cp_async_16b_z(smem_u32(&sK[h_l][swz<4>(r, c8)]),
                       K + (s_row_base + (k_ok ? (j0 + r) : 0)) * kCm + col8 * 8, k_ok);
      }
      if (tid < 8 * 16) {
        const int h_l = tid >> 4;
        const int rl = tid & 15;
        const int qi = i0 + rl;
        const int64_t sh_base = static_cast<int64_t>(s * 8 + h_l) * L;
        const bool q_ok = ((i_bits >> rl) & 1u) != 0u;
        sM[h_l][rl] = q_ok ? __ldg(m_in + sh_base + qi) : -INFINITY;
        sInv[h_l][rl] = q_ok ? __ldg(inv_l_in + sh_base + qi) : 0.0f;
        sDel[h_l][rl] = q_ok ? __ldg(delta_in + sh_base + qi) : 0.0f;
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();

      float pn[2][4];
      uint32_t uc_bits = 0u;
      {
        float sc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t qf[4], bk[4];
          ldmatrix_x4(qf, smem_u32(&sQ[warp_id][swz<4>(lm_r, kk * 2 + lm_c8)]));
          ldmatrix_x4(bk, smem_u32(&sK[warp_id][swz<4>(bt_n, kk * 2 + bt_k8)]));
          uint32_t bk0[2] = {bk[0], bk[1]}, bk1[2] = {bk[2], bk[3]};
          mma_m16n8k16_bf16(sc[0], qf, bk0, sc[0]);
          mma_m16n8k16_bf16(sc[1], qf, bk1, sc[1]);
        }
        const float m_lo = sM[warp_id][g], m_hi = sM[warp_id][g + 8];
        const float il_lo = sInv[warp_id][g], il_hi = sInv[warp_id][g + 8];
        const bool i_lo_ok = ((i_bits >> g) & 1u) != 0u;
        const bool i_hi_ok = ((i_bits >> (g + 8)) & 1u) != 0u;
        const bool even_L = ((L & 1) == 0);
        const __nv_bfloat16* pb_h = pb_in + static_cast<int64_t>(warp_id) * (static_cast<int64_t>(L) * L);
        const __nv_bfloat16* pb_lo_p = pb_h + (i_lo_ok ? (static_cast<int64_t>(i0 + g) * L + j0) : 0);
        const __nv_bfloat16* pb_hi_p = pb_h + (i_hi_ok ? (static_cast<int64_t>(i0 + g + 8) * L + j0) : 0);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int kl0 = j * 8 + 2 * t;
          const bool p0 = ((j_bits >> kl0) & 1u) != 0u;
          const bool p1 = ((j_bits >> (kl0 + 1)) & 1u) != 0u;
          const float mb0 = ((jl_bits >> kl0) & 1u) ? 0.0f : kMaskBias;
          const float mb1 = ((jl_bits >> (kl0 + 1)) & 1u) ? 0.0f : kMaskBias;
          float b0, b1;
          load_pb_pair(pb_lo_p, kl0, even_L, i_lo_ok && p0, i_lo_ok && p1, &b0, &b1);
          float r0 = sc[j][0] * kAttnScale + b0 + mb0;
          float r1 = sc[j][1] * kAttnScale + b1 + mb1;
          if (i_lo_ok && p0 && r0 >= -kLogitClip && r0 <= kLogitClip) uc_bits |= (1u << (j * 4 + 0));
          if (i_lo_ok && p1 && r1 >= -kLogitClip && r1 <= kLogitClip) uc_bits |= (1u << (j * 4 + 1));
          pn[j][0] = (i_lo_ok && p0 && m_lo > -INFINITY) ? (round_bf16(fast_expf(fminf(fmaxf(r0, -kLogitClip), kLogitClip) - m_lo)) * il_lo) : 0.0f;
          pn[j][1] = (i_lo_ok && p1 && m_lo > -INFINITY) ? (round_bf16(fast_expf(fminf(fmaxf(r1, -kLogitClip), kLogitClip) - m_lo)) * il_lo) : 0.0f;
          load_pb_pair(pb_hi_p, kl0, even_L, i_hi_ok && p0, i_hi_ok && p1, &b0, &b1);
          r0 = sc[j][2] * kAttnScale + b0 + mb0;
          r1 = sc[j][3] * kAttnScale + b1 + mb1;
          if (i_hi_ok && p0 && r0 >= -kLogitClip && r0 <= kLogitClip) uc_bits |= (1u << (j * 4 + 2));
          if (i_hi_ok && p1 && r1 >= -kLogitClip && r1 <= kLogitClip) uc_bits |= (1u << (j * 4 + 3));
          pn[j][2] = (i_hi_ok && p0 && m_hi > -INFINITY) ? (round_bf16(fast_expf(fminf(fmaxf(r0, -kLogitClip), kLogitClip) - m_hi)) * il_hi) : 0.0f;
          pn[j][3] = (i_hi_ok && p1 && m_hi > -INFINITY) ? (round_bf16(fast_expf(fminf(fmaxf(r1, -kLogitClip), kLogitClip) - m_hi)) * il_hi) : 0.0f;
        }
      }
      __syncthreads();

      #pragma unroll
      for (int idx = tid; idx < 16 * 32; idx += 256) {
        const int r = idx >> 5;
        const int col8 = idx & 31;
        const int h_l = col8 >> 2;
        const int c8 = col8 & 3;
        const bool q_ok = ((i_bits >> r) & 1u) != 0u;
        const bool k_ok = ((jl_bits >> r) & 1u) != 0u;
        cp_async_16b_z(smem_u32(&sQ[h_l][swz<4>(r, c8)]),
                       dWA + (s_row_base + (q_ok ? (i0 + r) : 0)) * kCm + col8 * 8, q_ok);
        cp_async_16b_z(smem_u32(&sK[h_l][swz<4>(r, c8)]),
                       V + (s_row_base + (k_ok ? (j0 + r) : 0)) * kCm + col8 * 8, k_ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();

      float dp[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t df[4], bv[4];
        ldmatrix_x4(df, smem_u32(&sQ[warp_id][swz<4>(lm_r, kk * 2 + lm_c8)]));
        ldmatrix_x4(bv, smem_u32(&sK[warp_id][swz<4>(bt_n, kk * 2 + bt_k8)]));
        uint32_t bv0[2] = {bv[0], bv[1]}, bv1[2] = {bv[2], bv[3]};
        mma_m16n8k16_bf16(dp[0], df, bv0, dp[0]);
        mma_m16n8k16_bf16(dp[1], df, bv1, dp[1]);
      }
      const float del_lo = sDel[warp_id][g], del_hi = sDel[warp_id][g + 8];
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int jl0 = j * 8 + 2 * t;
        if ((uc_bits >> (j * 4 + 0)) & 1u) sDB[warp_id][g][jl0] += pn[j][0] * (dp[j][0] - del_lo);
        if ((uc_bits >> (j * 4 + 1)) & 1u) sDB[warp_id][g][jl0 + 1] += pn[j][1] * (dp[j][1] - del_lo);
        if ((uc_bits >> (j * 4 + 2)) & 1u) sDB[warp_id][g + 8][jl0] += pn[j][2] * (dp[j][2] - del_hi);
        if ((uc_bits >> (j * 4 + 3)) & 1u) sDB[warp_id][g + 8][jl0 + 1] += pn[j][3] * (dp[j][3] - del_hi);
      }
      __syncthreads();
    }
  }

  __nv_bfloat16* db_h = dB_out + static_cast<int64_t>(warp_id) * (static_cast<int64_t>(L) * L);
  const int ig_lo = i0 + g;
  const int ig_hi = ig_lo + 8;
  const bool even_L = ((L & 1) == 0);
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int jl0 = j * 8 + 2 * t;
    const int jg0 = j0 + jl0;
    if (ig_lo < L) {
      if (even_L && jg0 + 1 < L) {
        *reinterpret_cast<uint32_t*>(db_h + static_cast<int64_t>(ig_lo) * L + jg0) =
            pack_bf16x2(sDB[warp_id][g][jl0], sDB[warp_id][g][jl0 + 1]);
      } else {
        if (jg0 < L) db_h[static_cast<int64_t>(ig_lo) * L + jg0] = f32_to_bf16(sDB[warp_id][g][jl0]);
        if (jg0 + 1 < L) db_h[static_cast<int64_t>(ig_lo) * L + jg0 + 1] = f32_to_bf16(sDB[warp_id][g][jl0 + 1]);
      }
    }
    if (ig_hi < L) {
      if (even_L && jg0 + 1 < L) {
        *reinterpret_cast<uint32_t*>(db_h + static_cast<int64_t>(ig_hi) * L + jg0) =
            pack_bf16x2(sDB[warp_id][g + 8][jl0], sDB[warp_id][g + 8][jl0 + 1]);
      } else {
        if (jg0 < L) db_h[static_cast<int64_t>(ig_hi) * L + jg0] = f32_to_bf16(sDB[warp_id][g + 8][jl0]);
        if (jg0 + 1 < L) db_h[static_cast<int64_t>(ig_hi) * L + jg0 + 1] = f32_to_bf16(sDB[warp_id][g + 8][jl0 + 1]);
      }
    }
  }
}

__global__ void __launch_bounds__(256, 3) mr_v2_db_bwd_inplace_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dWA,
    __nv_bfloat16* __restrict__ pb_inout,         // IN: pair_bias, OUT: dB [8, L, L]
    const float* __restrict__ m_in,               // [S*8, L]
    const float* __restrict__ inv_l_in,           // [S*8, L]
    const float* __restrict__ delta_in,           // [S*8, L]
    const MrMaskMeta* __restrict__ meta,
    int S, int L) {
  __shared__ uint4 sQ[8][16 * 4];          // 8 KiB (reused as sDWA)
  __shared__ uint4 sK[8][16 * 4];          // 8 KiB (reused as sV)
  __shared__ float sDB[8][16][16];         // 8 KiB
  __shared__ float sM[8][16];              // 512 B
  __shared__ float sInv[8][16];            // 512 B
  __shared__ float sDel[8][16];            // 512 B (total 25.5 KiB static SMEM!)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // head h = 0..7
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int i0 = blockIdx.x * 16;
  const int j0 = blockIdx.y * 16;
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int jl0 = j * 8 + 2 * t;
    sDB[warp_id][g][jl0] = 0.0f;
    sDB[warp_id][g][jl0 + 1] = 0.0f;
    sDB[warp_id][g + 8][jl0] = 0.0f;
    sDB[warp_id][g + 8][jl0 + 1] = 0.0f;
  }

  // Note: this CTA's [8, 16, 16] pb_h tile is disjoint across CTAs; all reads finish
  // before writing dB in-place over pb_h. Q is already sanitized by mr_v2_ln_m_kernel!
  if ((__ldg(&meta->all_unmasked) != 0u) || (__ldg(&meta->n_phys) > 0)) {
    for (int s = 0; s < S; ++s) {
      const bool all_ok = (__ldg(&meta->all_unmasked) != 0u);
      const int n_live_s = all_ok ? L : __ldg(&meta->n_live[s]);
      if (n_live_s <= 1) continue;
      const uint32_t i_bits = meta_half_word(meta->seq_bits, i0, L, all_ok);
      const uint32_t j_bits = meta_half_word(meta->seq_bits, j0, L, all_ok);
      const uint32_t jl_bits = meta_half_word(meta->live_bits[s], j0, L, all_ok);
      const int64_t s_row_base = static_cast<int64_t>(s) * L;

      #pragma unroll
      for (int idx = tid; idx < 16 * 32; idx += 256) {
        const int r = idx >> 5;
        const int col8 = idx & 31;
        const int h_l = col8 >> 2;
        const int c8 = col8 & 3;
        const bool q_ok = ((i_bits >> r) & 1u) != 0u;
        const bool k_ok = ((jl_bits >> r) & 1u) != 0u;
        cp_async_16b_z(smem_u32(&sQ[h_l][swz<4>(r, c8)]),
                       Q + (s_row_base + (q_ok ? (i0 + r) : 0)) * kCm + col8 * 8, q_ok);
        cp_async_16b_z(smem_u32(&sK[h_l][swz<4>(r, c8)]),
                       K + (s_row_base + (k_ok ? (j0 + r) : 0)) * kCm + col8 * 8, k_ok);
      }
      if (tid < 8 * 16) {
        const int h_l = tid >> 4;
        const int rl = tid & 15;
        const int qi = i0 + rl;
        const int64_t sh_base = static_cast<int64_t>(s * 8 + h_l) * L;
        const bool q_ok = ((i_bits >> rl) & 1u) != 0u;
        sM[h_l][rl] = q_ok ? __ldg(m_in + sh_base + qi) : -INFINITY;
        sInv[h_l][rl] = q_ok ? __ldg(inv_l_in + sh_base + qi) : 0.0f;
        sDel[h_l][rl] = q_ok ? __ldg(delta_in + sh_base + qi) : 0.0f;
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();

      float pn[2][4];
      uint32_t uc_bits = 0u;
      {
        float sc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t qf[4], bk[4];
          ldmatrix_x4(qf, smem_u32(&sQ[warp_id][swz<4>(lm_r, kk * 2 + lm_c8)]));
          ldmatrix_x4(bk, smem_u32(&sK[warp_id][swz<4>(bt_n, kk * 2 + bt_k8)]));
          uint32_t bk0[2] = {bk[0], bk[1]}, bk1[2] = {bk[2], bk[3]};
          mma_m16n8k16_bf16(sc[0], qf, bk0, sc[0]);
          mma_m16n8k16_bf16(sc[1], qf, bk1, sc[1]);
        }
        const float m_lo = sM[warp_id][g], m_hi = sM[warp_id][g + 8];
        const float il_lo = sInv[warp_id][g], il_hi = sInv[warp_id][g + 8];
        const bool i_lo_ok = ((i_bits >> g) & 1u) != 0u;
        const bool i_hi_ok = ((i_bits >> (g + 8)) & 1u) != 0u;
        const bool even_L = ((L & 1) == 0);
        const __nv_bfloat16* pb_h = pb_inout + static_cast<int64_t>(warp_id) * (static_cast<int64_t>(L) * L);
        const __nv_bfloat16* pb_lo_p = pb_h + (i_lo_ok ? (static_cast<int64_t>(i0 + g) * L + j0) : 0);
        const __nv_bfloat16* pb_hi_p = pb_h + (i_hi_ok ? (static_cast<int64_t>(i0 + g + 8) * L + j0) : 0);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int kl0 = j * 8 + 2 * t;
          const bool p0 = ((j_bits >> kl0) & 1u) != 0u;
          const bool p1 = ((j_bits >> (kl0 + 1)) & 1u) != 0u;
          const float mb0 = ((jl_bits >> kl0) & 1u) ? 0.0f : kMaskBias;
          const float mb1 = ((jl_bits >> (kl0 + 1)) & 1u) ? 0.0f : kMaskBias;
          float b0, b1;
          load_pb_pair(pb_lo_p, kl0, even_L, i_lo_ok && p0, i_lo_ok && p1, &b0, &b1);
          float r0 = sc[j][0] * kAttnScale + b0 + mb0;
          float r1 = sc[j][1] * kAttnScale + b1 + mb1;
          if (i_lo_ok && p0 && r0 >= -kLogitClip && r0 <= kLogitClip) uc_bits |= (1u << (j * 4 + 0));
          if (i_lo_ok && p1 && r1 >= -kLogitClip && r1 <= kLogitClip) uc_bits |= (1u << (j * 4 + 1));
          pn[j][0] = (i_lo_ok && p0 && m_lo > -INFINITY) ? (round_bf16(fast_expf(fminf(fmaxf(r0, -kLogitClip), kLogitClip) - m_lo)) * il_lo) : 0.0f;
          pn[j][1] = (i_lo_ok && p1 && m_lo > -INFINITY) ? (round_bf16(fast_expf(fminf(fmaxf(r1, -kLogitClip), kLogitClip) - m_lo)) * il_lo) : 0.0f;
          load_pb_pair(pb_hi_p, kl0, even_L, i_hi_ok && p0, i_hi_ok && p1, &b0, &b1);
          r0 = sc[j][2] * kAttnScale + b0 + mb0;
          r1 = sc[j][3] * kAttnScale + b1 + mb1;
          if (i_hi_ok && p0 && r0 >= -kLogitClip && r0 <= kLogitClip) uc_bits |= (1u << (j * 4 + 2));
          if (i_hi_ok && p1 && r1 >= -kLogitClip && r1 <= kLogitClip) uc_bits |= (1u << (j * 4 + 3));
          pn[j][2] = (i_hi_ok && p0 && m_hi > -INFINITY) ? (round_bf16(fast_expf(fminf(fmaxf(r0, -kLogitClip), kLogitClip) - m_hi)) * il_hi) : 0.0f;
          pn[j][3] = (i_hi_ok && p1 && m_hi > -INFINITY) ? (round_bf16(fast_expf(fminf(fmaxf(r1, -kLogitClip), kLogitClip) - m_hi)) * il_hi) : 0.0f;
        }
      }
      __syncthreads();

      #pragma unroll
      for (int idx = tid; idx < 16 * 32; idx += 256) {
        const int r = idx >> 5;
        const int col8 = idx & 31;
        const int h_l = col8 >> 2;
        const int c8 = col8 & 3;
        const bool q_ok = ((i_bits >> r) & 1u) != 0u;
        const bool k_ok = ((jl_bits >> r) & 1u) != 0u;
        cp_async_16b_z(smem_u32(&sQ[h_l][swz<4>(r, c8)]),
                       dWA + (s_row_base + (q_ok ? (i0 + r) : 0)) * kCm + col8 * 8, q_ok);
        cp_async_16b_z(smem_u32(&sK[h_l][swz<4>(r, c8)]),
                       V + (s_row_base + (k_ok ? (j0 + r) : 0)) * kCm + col8 * 8, k_ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();

      float dp[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t df[4], bv[4];
        ldmatrix_x4(df, smem_u32(&sQ[warp_id][swz<4>(lm_r, kk * 2 + lm_c8)]));
        ldmatrix_x4(bv, smem_u32(&sK[warp_id][swz<4>(bt_n, kk * 2 + bt_k8)]));
        uint32_t bv0[2] = {bv[0], bv[1]}, bv1[2] = {bv[2], bv[3]};
        mma_m16n8k16_bf16(dp[0], df, bv0, dp[0]);
        mma_m16n8k16_bf16(dp[1], df, bv1, dp[1]);
      }
      const float del_lo = sDel[warp_id][g], del_hi = sDel[warp_id][g + 8];
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int jl0 = j * 8 + 2 * t;
        if ((uc_bits >> (j * 4 + 0)) & 1u) sDB[warp_id][g][jl0] += pn[j][0] * (dp[j][0] - del_lo);
        if ((uc_bits >> (j * 4 + 1)) & 1u) sDB[warp_id][g][jl0 + 1] += pn[j][1] * (dp[j][1] - del_lo);
        if ((uc_bits >> (j * 4 + 2)) & 1u) sDB[warp_id][g + 8][jl0] += pn[j][2] * (dp[j][2] - del_hi);
        if ((uc_bits >> (j * 4 + 3)) & 1u) sDB[warp_id][g + 8][jl0 + 1] += pn[j][3] * (dp[j][3] - del_hi);
      }
      __syncthreads();
    }
  }

  // Write BF16 dB in-place over dead pb_inout (all S-loop reads finished!).
  __nv_bfloat16* pb_h = pb_inout + static_cast<int64_t>(warp_id) * (static_cast<int64_t>(L) * L);
  const int ig_lo = i0 + g;
  const int ig_hi = ig_lo + 8;
  const bool even_L = ((L & 1) == 0);
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int jl0 = j * 8 + 2 * t;
    const int jg0 = j0 + jl0;
    if (ig_lo < L) {
      if (even_L && jg0 + 1 < L) {
        *reinterpret_cast<uint32_t*>(pb_h + static_cast<int64_t>(ig_lo) * L + jg0) =
            pack_bf16x2(sDB[warp_id][g][jl0], sDB[warp_id][g][jl0 + 1]);
      } else {
        if (jg0 < L) pb_h[static_cast<int64_t>(ig_lo) * L + jg0] = f32_to_bf16(sDB[warp_id][g][jl0]);
        if (jg0 + 1 < L) pb_h[static_cast<int64_t>(ig_lo) * L + jg0 + 1] = f32_to_bf16(sDB[warp_id][g][jl0 + 1]);
      }
    }
    if (ig_hi < L) {
      if (even_L && jg0 + 1 < L) {
        *reinterpret_cast<uint32_t*>(pb_h + static_cast<int64_t>(ig_hi) * L + jg0) =
            pack_bf16x2(sDB[warp_id][g + 8][jl0], sDB[warp_id][g + 8][jl0 + 1]);
      } else {
        if (jg0 < L) pb_h[static_cast<int64_t>(ig_hi) * L + jg0] = f32_to_bf16(sDB[warp_id][g + 8][jl0]);
        if (jg0 + 1 < L) pb_h[static_cast<int64_t>(ig_hi) * L + jg0 + 1] = f32_to_bf16(sDB[warp_id][g + 8][jl0 + 1]);
      }
    }
  }
}

// ============================================================================
// 8b. Pass 3b: Coalesced High-Occupancy pair_ln_bwd: dB[8,L,L] + Z -> dZ!
//     Grid: (L, ceil(L / 64)), 128 threads (4 warps x 16 j's each).
//     2-way z_in/dz_in prefetch, 1x uint4 w_feat2d load, 3.2 KiB SMEM!
// ============================================================================

__global__ void __launch_bounds__(128, 8) mr_v2_pair_ln_bwd_kernel(
    const __nv_bfloat16* __restrict__ dB,        // [8, L, L]
    const __nv_bfloat16* __restrict__ z_in,      // [L, L, 128]
    const float* __restrict__ ln_scale,          // [128]
    const __nv_bfloat16* __restrict__ w_feat2d,  // [128, 8]
    __nv_bfloat16* dz_in,                        // [L, L, 128]
    const MrMaskMeta* __restrict__ meta,
    int L, float eps, bool add_dz) {
  __shared__ uint4 sWb[kHeads * (kCz / 8)];   // 2 KiB BF16 [8, 128]
  __shared__ __nv_bfloat16 sDB[64][kHeads];   // 1 KiB

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int i = blockIdx.x;
  const int j0 = blockIdx.y * 64;
  if (i >= L) return;
  const int j_cnt = min(64, L - j0);
  if (j_cnt <= 0) return;

  const bool all_ok = (__ldg(&meta->all_unmasked) != 0u);
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_i_base = static_cast<int64_t>(i) * L;
  const bool i_ok = meta_seq_ok(meta, i, L, all_ok);
  const int hw = lane >> 4;
  const int c8 = lane & 15;
  const uint32_t hw_mask = hw ? 0xffff0000u : 0x0000ffffu;
  const int wj0 = warp_id * 16;

  if (!i_ok) {
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int jl = wj0 + it * 2 + hw;
      if (jl < j_cnt) {
        *reinterpret_cast<uint4*>(dz_in + (row_i_base + j0 + jl) * kCz + c8 * 8) =
            make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  // Load w_feat2d[128, 8] -> sWb[8, 128] with 1 uint4 LDG.E.128 per thread!
  uint16_t* sWb_u16 = reinterpret_cast<uint16_t*>(sWb);
  {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_feat2d) + tid);
    const uint32_t wp[4] = {wv.x, wv.y, wv.z, wv.w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      sWb_u16[(p * 2 + 0) * kCz + tid] = static_cast<uint16_t>(wp[p] & 0xffffu);
      sWb_u16[(p * 2 + 1) * kCz + tid] = static_cast<uint16_t>(wp[p] >> 16);
    }
  }
  #pragma unroll
  for (int hh = warp_id; hh < kHeads; hh += 4) {
    const __nv_bfloat16* src = dB + static_cast<int64_t>(hh) * T + row_i_base + j0;
    sDB[lane][hh] = (lane < j_cnt) ? src[lane] : f32_to_bf16(0.0f);
    sDB[lane + 32][hh] = (lane + 32 < j_cnt) ? src[lane + 32] : f32_to_bf16(0.0f);
  }
  __syncthreads();

  const uint32_t wj_bits = meta_half_word(meta->seq_bits, j0 + wj0, L, all_ok);
  const float4 sc0 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8 * 2 + 0);
  const float4 sc1 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8 * 2 + 1);
  const float sv[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};

  auto load_z_pair = [&](int it, uint4* zu, uint4* pvu) {
    const int j_loc = it * 2 + hw;
    const int j = j0 + wj0 + j_loc;
    if (j < L && (((wj_bits >> j_loc) & 1u) != 0u)) {
      const int64_t r = row_i_base + j;
      *zu = *reinterpret_cast<const uint4*>(z_in + r * kCz + c8 * 8);
      *pvu = add_dz ? *reinterpret_cast<const uint4*>(dz_in + r * kCz + c8 * 8)
                    : make_uint4(0u, 0u, 0u, 0u);
    } else {
      *zu = make_uint4(0u, 0u, 0u, 0u);
      *pvu = make_uint4(0u, 0u, 0u, 0u);
    }
  };

  uint4 u_cur, prev_cur;
  load_z_pair(0, &u_cur, &prev_cur);
  #pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int j_loc = it * 2 + hw;
    const int jl_cta = wj0 + j_loc;
    const bool ok = (j0 + jl_cta < L) && (((wj_bits >> j_loc) & 1u) != 0u);
    const uint4 u = u_cur;
    const uint4 prev = prev_cur;
    if (it + 1 < 8) load_z_pair(it + 1, &u_cur, &prev_cur);
    if (jl_cta >= j_cnt) continue;
    const int64_t r = row_i_base + j0 + jl_cta;
    if (!ok) {
      *reinterpret_cast<uint4*>(dz_in + r * kCz + c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    float v[8] = {bf16_lo(u.x), bf16_hi(u.x), bf16_lo(u.y), bf16_hi(u.y),
                  bf16_lo(u.z), bf16_hi(u.z), bf16_lo(u.w), bf16_hi(u.w)};
    float dzn[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      const float dbh = bf16_to_f32(sDB[jl_cta][h]);
      const uint4 wu = sWb[h * 16 + c8];
      dzn[0] += dbh * bf16_lo(wu.x); dzn[1] += dbh * bf16_hi(wu.x);
      dzn[2] += dbh * bf16_lo(wu.y); dzn[3] += dbh * bf16_hi(wu.y);
      dzn[4] += dbh * bf16_lo(wu.z); dzn[5] += dbh * bf16_hi(wu.z);
      dzn[6] += dbh * bf16_lo(wu.w); dzn[7] += dbh * bf16_hi(wu.w);
    }
    float gs[8];
    float sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { gs[e] = round_bf16(dzn[e]) * sv[e]; sum += v[e]; }
    sum += __shfl_xor_sync(hw_mask, sum, 1);
    sum += __shfl_xor_sync(hw_mask, sum, 2);
    sum += __shfl_xor_sync(hw_mask, sum, 4);
    sum += __shfl_xor_sync(hw_mask, sum, 8);
    const float mean = sum * (1.0f / 128.0f);

    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { v[e] -= mean; var += v[e] * v[e]; }
    var += __shfl_xor_sync(hw_mask, var, 1);
    var += __shfl_xor_sync(hw_mask, var, 2);
    var += __shfl_xor_sync(hw_mask, var, 4);
    var += __shfl_xor_sync(hw_mask, var, 8);
    const float rstd = rsqrtf(var * (1.0f / 128.0f) + eps);

    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float xh = v[e] * rstd;
      v[e] = xh;
      c1 += gs[e];
      c2 += gs[e] * xh;
    }
    c1 += __shfl_xor_sync(hw_mask, c1, 1);
    c1 += __shfl_xor_sync(hw_mask, c1, 2);
    c1 += __shfl_xor_sync(hw_mask, c1, 4);
    c1 += __shfl_xor_sync(hw_mask, c1, 8);
    c2 += __shfl_xor_sync(hw_mask, c2, 1);
    c2 += __shfl_xor_sync(hw_mask, c2, 2);
    c2 += __shfl_xor_sync(hw_mask, c2, 4);
    c2 += __shfl_xor_sync(hw_mask, c2, 8);
    c1 *= (1.0f / 128.0f);
    c2 *= (1.0f / 128.0f);

    float out_f[8];
    const uint32_t pp[4] = {prev.x, prev.y, prev.z, prev.w};
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      out_f[e] = rstd * (gs[e] - c1 - v[e] * c2);
      if (add_dz) out_f[e] += ((e & 1) == 0) ? bf16_lo(pp[e >> 1]) : bf16_hi(pp[e >> 1]);
    }
    *reinterpret_cast<uint4*>(dz_in + r * kCz + c8 * 8) = make_uint4(
        pack_bf16x2(out_f[0], out_f[1]), pack_bf16x2(out_f[2], out_f[3]),
        pack_bf16x2(out_f[4], out_f[5]), pack_bf16x2(out_f[6], out_f[7]));
  }
}

// ============================================================================
// 9. Fused 4-Way Split-K dQKVG @ W_qkvg^T -> dmn (4 warps = Q/K/V/G, ZERO
//    __syncthreads() in K loop, 4 stages of BK=64, BN=16 -> 400 CTAs @ L=200!)
//    Static SMEM = 32 KiB.
// ============================================================================

__global__ void __launch_bounds__(128, 4) mr_v2_dqkvg_wt_bwd_kernel(
    const __nv_bfloat16* __restrict__ dqkvg,   // [4, S*L, 256]
    const __nv_bfloat16* __restrict__ w_qkvg,  // [4, 256 (in=n), 256 (out=k)]
    __nv_bfloat16* __restrict__ dmn_out,       // [S*L, 256]
    const MrMaskMeta* __restrict__ meta,
    int S, int L) {
  __shared__ uint4 sA[2][4][16 * 8];  // [2][4 warps][16, 64] = 16 KiB
  __shared__ uint4 sW[2][4][16 * 8];  // [2][4 warps][16, 64] = 16 KiB

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // p_idx = 0..3 (Q, K, V, G)
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int M = S * L;
  const int m0 = blockIdx.x * 16;
  const int n0 = blockIdx.y * 16;
  const int64_t me = static_cast<int64_t>(M) * kCm;
  const __nv_bfloat16* a_proj = dqkvg + static_cast<int64_t>(warp_id) * me;
  const __nv_bfloat16* w_proj =
      w_qkvg + static_cast<int64_t>(warp_id) * (kCm * kCm) + static_cast<int64_t>(n0) * kCm;

  const bool all_ok = (__ldg(&meta->all_unmasked) != 0u);
  auto issue_stage = [&](int buf, int st) {
    const int k0 = st * 64;
    #pragma unroll
    for (int idx = lane; idx < 16 * 8; idx += 32) {
      const int r = idx >> 3;
      const int c8 = idx & 7;
      const int row = m0 + r;
      const bool ok_a = (row < M) && (all_ok || meta_seq_ok(meta, row % L, L, false));
      cp_async_16b_z(
          smem_u32(&sA[buf][warp_id][swz<8>(r, c8)]),
          a_proj + static_cast<int64_t>(ok_a ? row : 0) * kCm + k0 + c8 * 8, ok_a);
      cp_async_16b_z(
          smem_u32(&sW[buf][warp_id][swz<8>(r, c8)]),
          w_proj + static_cast<int64_t>(r) * kCm + k0 + c8 * 8, true);
    }
    cp_async_commit();
  };

  float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  issue_stage(0, 0);
  #pragma unroll
  for (int st = 0; st < 4; ++st) {
    const int cur = st & 1;
    if (st + 1 < 4) {
      issue_stage(cur ^ 1, st + 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncwarp();
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t af[4], bf[4];
      ldmatrix_x4(af, smem_u32(&sA[cur][warp_id][swz<8>(lm_r, kk * 2 + lm_c8)]));
      ldmatrix_x4(bf, smem_u32(&sW[cur][warp_id][swz<8>(bt_n, kk * 2 + bt_k8)]));
      uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
      mma_m16n8k16_bf16(acc[0], af, b0, acc[0]);
      mma_m16n8k16_bf16(acc[1], af, b1, acc[1]);
    }
    __syncwarp();
  }

  __syncthreads();  // Ensure all warps finished reading sA[0] before reusing as sRed.
  float (*sRed)[16][16] = reinterpret_cast<float (*)[16][16]>(sA[0]);  // 4 KiB
  #pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int c0 = q * 8 + 2 * t;
    sRed[warp_id][g][c0] = acc[q][0];     sRed[warp_id][g][c0 + 1] = acc[q][1];
    sRed[warp_id][g + 8][c0] = acc[q][2]; sRed[warp_id][g + 8][c0 + 1] = acc[q][3];
  }
  __syncthreads();
  if (warp_id == 0) {
    uint32_t* sOut_u32 = reinterpret_cast<uint32_t*>(sW[0]);  // [16][8] uint32 = 512 B
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int c0 = q * 8 + 2 * t;
      const float r0 = sRed[0][g][c0] + sRed[1][g][c0] + sRed[2][g][c0] + sRed[3][g][c0];
      const float r1 = sRed[0][g][c0 + 1] + sRed[1][g][c0 + 1] + sRed[2][g][c0 + 1] + sRed[3][g][c0 + 1];
      const float r2 = sRed[0][g + 8][c0] + sRed[1][g + 8][c0] + sRed[2][g + 8][c0] + sRed[3][g + 8][c0];
      const float r3 = sRed[0][g + 8][c0 + 1] + sRed[1][g + 8][c0 + 1] + sRed[2][g + 8][c0 + 1] + sRed[3][g + 8][c0 + 1];
      sOut_u32[g * 8 + (c0 >> 1)] = pack_bf16x2(r0, r1);
      sOut_u32[(g + 8) * 8 + (c0 >> 1)] = pack_bf16x2(r2, r3);
    }
    __syncwarp();
    const int rl = lane >> 1;
    const int c8 = lane & 1;
    const int row = m0 + rl;
    if (row < M) {
      *reinterpret_cast<uint4*>(dmn_out + static_cast<int64_t>(row) * kCm + n0 + c8 * 8) =
          reinterpret_cast<const uint4*>(sW[0])[lane];
    }
  }
}

// ============================================================================
// 10. Coalesced LayerNorm Backward + Residual + GUARD_NONFINITE_MASKED
//     Matches msa_opm_tu.cu:622-725 bit-for-bit (0 B SMEM, uint4 coalesced!).
// ============================================================================

template <bool ADD_RES>
__global__ void __launch_bounds__(128, 8) mr_v2_ln_bwd_res_kernel(
    const __nv_bfloat16* __restrict__ m_in,
    const __nv_bfloat16* __restrict__ dmn,
    const __nv_bfloat16* __restrict__ dm_out,
    __nv_bfloat16* __restrict__ dm_in,
    const float* __restrict__ ln_scale,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L, int num_rows, float eps) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= num_rows) return;
  const int lane = threadIdx.x & 31;
  const int s = row / L;
  const int i = row - s * L;
  const int64_t off = static_cast<int64_t>(row) * kCm + lane * 8;
  if (!seq_ok(i, seq_mask)) {
    *reinterpret_cast<uint4*>(dm_in + off) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const bool m_valid = msa_ok(s, i, L, msa_mask);
  const uint4 xv = *reinterpret_cast<const uint4*>(m_in + off);
  const uint4 dv = *reinterpret_cast<const uint4*>(dmn + off);
  const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
  const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
  float raw_x[8], vals[8], gs[8];
  float sum = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int c = lane * 8 + e;
    const float rv = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
    raw_x[e] = rv;
    const float v = (!m_valid && !isfinite(rv)) ? 0.0f : rv;
    vals[e] = v;
    sum += v;
    float dval = ((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1]);
    if (!isfinite(dval)) dval = 0.0f;
    gs[e] = dval * __ldg(ln_scale + c);
  }
  const float mean = warp_sum(sum) * (1.0f / 256.0f);
  float var = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
  const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
  float c1 = 0.0f, c2 = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float xh = vals[e] * rstd;
    vals[e] = xh;
    c1 += gs[e];
    c2 += gs[e] * xh;
  }
  c1 = warp_sum(c1) * (1.0f / 256.0f);
  c2 = warp_sum(c2) * (1.0f / 256.0f);

  float res_f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if constexpr (ADD_RES) {
    const uint4 rv4 = *reinterpret_cast<const uint4*>(dm_out + off);
    const uint32_t rp[4] = {rv4.x, rv4.y, rv4.z, rv4.w};
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      float dr = ((e & 1) == 0) ? bf16_lo(rp[e >> 1]) : bf16_hi(rp[e >> 1]);
      if (!m_valid && !isfinite(dr)) dr = 0.0f;
      res_f[e] = dr;
    }
  }
  float out_f[8];
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    float dx = round_bf16(rstd * (gs[e] - c1 - vals[e] * c2));
    if constexpr (ADD_RES) dx = round_bf16(res_f[e] + dx);
    if (!m_valid && !isfinite(raw_x[e])) dx = 0.0f;
    out_f[e] = dx;
  }
  *reinterpret_cast<uint4*>(dm_in + off) = make_uint4(
      pack_bf16x2(out_f[0], out_f[1]), pack_bf16x2(out_f[2], out_f[3]),
      pack_bf16x2(out_f[4], out_f[5]), pack_bf16x2(out_f[6], out_f[7]));
}

}  // namespace tc2::trunk::mr_v2
