// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// W3B-4 fast-path kernels for shallow-MSA (S <= 8, especially S == 2) & OPM.
// Included inside namespace tc2::trunk { namespace { ... } } of msa_opm_tu.cu.
// Preserves exact AF2-Multimer math, V4 MR round_bf16(expf) consistency,
// exact 0-ULP BF16 0.15 dropout, NaN-safe masked semantics, and 0 B spills.

#pragma once

// ============================================================================
// 1. Coalesced uint4-epilogue OPM Forward (all S=1..8, BM_i=32, 4 warps)
//    Fixes 50%-wasted 16B/32B DRAM sector traffic in baseline ld_cs_u32 epilogue!
// ============================================================================

template <bool ADD_RES>
__global__ void __launch_bounds__(128, 4) opm_factor_z_fwd_coal_kernel(
    const __nv_bfloat16* __restrict__ L_proj,    // [S, L, 32]
    const __nv_bfloat16* __restrict__ T_buf,     // [S*32, L*128]
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    const float* __restrict__ b_out,
    const float* __restrict__ opm_inv_norm,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L, bool use_inv_norm) {
  __shared__ uint4 sA[32 * 4];   // [32, 32] bf16 = 2 KiB
  __shared__ uint4 sB[32 * 16];  // [32, 128] bf16 = 8 KiB (reused for coalesced epilogue!)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int wy = warp_id >> 1;  // 0..1 (16 i-rows each)
  const int wx = warp_id & 1;   // 0..1 (64 f-cols each)
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int i0 = blockIdx.x * 32;
  const int j = blockIdx.y;
  const int N = L * kCz;
  const int jf0 = j * kCz;
  const bool j_ok = (j < L) && seq_ok(j, seq_mask);

  float acc[8][4];
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    acc[q][0] = 0.0f; acc[q][1] = 0.0f; acc[q][2] = 0.0f; acc[q][3] = 0.0f;
  }

  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;

  // Early dead-j zero store (100% coalesced uint4!).
  if (!j_ok) {
    if (j < L) {
      const int r = tid >> 4;
      const int f8 = tid & 15;
      const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int rr = r; rr < 32; rr += 8) {
        const int ig = i0 + rr;
        if (ig < L) {
          st_cs_u4(z_out + (static_cast<int64_t>(ig) * L + j) * kCz + f8 * 8, z0);
        }
      }
    }
    return;
  }

  for (int s = 0; s < S; ++s) {
    const int ar = tid >> 2;
    const int ac8 = tid & 3;
    const int i_g = i0 + ar;
    const bool a_ok = (i_g < L) && seq_ok(i_g, seq_mask) && msa_ok(s, i_g, L, msa_mask);
    cp_async_16b_z(
        smem_u32(&sA[swz<4>(ar, ac8)]),
        reinterpret_cast<const uint4*>(L_proj + (s * L + (a_ok ? i_g : 0)) * kCo) + ac8, a_ok);

    const bool b_s_ok = msa_ok(s, j, L, msa_mask);
    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int br = idx >> 4;
      const int bc8 = idx & 15;
      cp_async_16b_z(
          smem_u32(&sB[swz<16>(br, bc8)]),
          reinterpret_cast<const uint4*>(T_buf + static_cast<int64_t>(s * kCo + br) * N + jf0) + bc8,
          b_s_ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sA[swz<4>(wy * 16 + lm_r, kk * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sB[swz<16>(kk * 16 + lm_r, wx * 8 + np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]};
        uint32_t b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc[np * 2 + 0], af, b0, acc[np * 2 + 0]);
        mma_m16n8k16_bf16(acc[np * 2 + 1], af, b1, acc[np * 2 + 1]);
      }
    }
    __syncthreads();
  }

  // Stage exact BF16((acc + bf16(b_out)) * inv_norm) into sB (8 KiB, [32][128] bf16)
  // so global z_in reads and z_out writes are 100% coalesced 256 B/row (uint4)!
  const int i_lo_loc = wy * 16 + g;
  const int i_hi_loc = i_lo_loc + 8;
  const int i_lo = i0 + i_lo_loc;
  const int i_hi = i0 + i_hi_loc;

  auto compute_inv = [&](int i_idx) -> float {
    if (use_inv_norm) return __ldg(opm_inv_norm + static_cast<int64_t>(i_idx) * L + j);
    float norm = 0.0f;
    for (int s = 0; s < S; ++s) {
      if (msa_ok(s, i_idx, L, msa_mask) && msa_ok(s, j, L, msa_mask)) norm += 1.0f;
    }
    return 1.0f / (kOpmEps + norm);
  };
  const bool lo_live = (i_lo < L) && seq_ok(i_lo, seq_mask);
  const bool hi_live = (i_hi < L) && seq_ok(i_hi, seq_mask);
  const float inv_lo = lo_live ? compute_inv(i_lo) : 0.0f;
  const float inv_hi = hi_live ? compute_inv(i_hi) : 0.0f;

  uint32_t* sOut_u32 = reinterpret_cast<uint32_t*>(sB);  // [32][64] uint32 = 8 KiB
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    const int f = wx * 64 + q * 8 + 2 * t;
    const float bv0 = round_bf16(__ldg(b_out + f));
    const float bv1 = round_bf16(__ldg(b_out + f + 1));
    sOut_u32[i_lo_loc * 64 + (f >> 1)] = lo_live
        ? pack_bf16x2(round_bf16((acc[q][0] + bv0) * inv_lo),
                      round_bf16((acc[q][1] + bv1) * inv_lo))
        : 0u;
    sOut_u32[i_hi_loc * 64 + (f >> 1)] = hi_live
        ? pack_bf16x2(round_bf16((acc[q][2] + bv0) * inv_hi),
                      round_bf16((acc[q][3] + bv1) * inv_hi))
        : 0u;
  }
  __syncthreads();

  // Coalesced 16-lane x 16B = 256B full-cacheline read/write per (i, j) row!
  const int r_base = tid >> 4;  // 0..7
  const int f8 = tid & 15;      // 0..15 -> 8 bf16 = 16 B
  #pragma unroll
  for (int rr = r_base; rr < 32; rr += 8) {
    const int ig = i0 + rr;
    if (ig >= L) continue;
    const int64_t off = (static_cast<int64_t>(ig) * L + j) * kCz + f8 * 8;
    const bool row_live = seq_ok(ig, seq_mask);
    if (!row_live) {
      st_cs_u4(z_out + off, make_uint4(0u, 0u, 0u, 0u));
    } else {
      uint4 ov = sB[rr * 16 + f8];
      if constexpr (ADD_RES) {
        const uint4 zv = ld_cs_u4(z_in + off);
        ov = make_uint4(
            pack_bf16x2(bf16_lo(zv.x) + bf16_lo(ov.x), bf16_hi(zv.x) + bf16_hi(ov.x)),
            pack_bf16x2(bf16_lo(zv.y) + bf16_lo(ov.y), bf16_hi(zv.y) + bf16_hi(ov.y)),
            pack_bf16x2(bf16_lo(zv.z) + bf16_lo(ov.z), bf16_hi(zv.z) + bf16_hi(ov.z)),
            pack_bf16x2(bf16_lo(zv.w) + bf16_lo(ov.w), bf16_hi(zv.w) + bf16_hi(ov.w)));
      }
      st_cs_u4(z_out + off, ov);
    }
  }
}

// ============================================================================
// 1b. Factored [32, 4096] OPM Forward (zero cuBLAS, zero cublas_ws_ptr!)
//     Computes T_flat[S, L, 32, 128] = R[S*L, 32] @ W_out[cl, cr, f] directly,
//     giving contiguous 8 KiB (s, j) blocks for both fwd and bwd consumers!
// ============================================================================

__global__ void __launch_bounds__(128, 4) opm_r_times_w_factored_kernel(
    const __nv_bfloat16* __restrict__ R_proj,  // [S*L, 32]
    const __nv_bfloat16* __restrict__ w_out,   // [cl=32, cr=32, f=128]
    __nv_bfloat16* __restrict__ T_flat,        // [S, L, 32, 128]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L) {
  __shared__ uint4 sR[32 * 4];   // [32 rows, 32 cr] bf16 = 2 KiB
  __shared__ uint4 sW[32 * 16];  // [32 cr, 128 f] bf16 = 8 KiB (reused for epilogue!)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int wy = warp_id >> 1;  // 0..1 (16 rows each)
  const int wx = warp_id & 1;   // 0..1 (64 f-cols each)
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;

  const int r0 = blockIdx.x * 32;
  const int cl = blockIdx.y;
  const int total_rows = S * L;
  if (cl >= kCo || r0 >= total_rows) return;

  {
    const int rr = tid >> 2;
    const int cr8 = tid & 3;
    const int rg = r0 + rr;
    bool ok = false;
    if (rg < total_rows) {
      const int s = rg / L;
      const int j = rg - s * L;
      ok = seq_ok(j, seq_mask) && msa_ok(s, j, L, msa_mask);
    }
    cp_async_16b_z(
        smem_u32(&sR[swz<4>(rr, cr8)]),
        reinterpret_cast<const uint4*>(R_proj + static_cast<int64_t>(ok ? rg : 0) * kCo) + cr8,
        ok);
  }
  const __nv_bfloat16* w_cl = w_out + static_cast<int64_t>(cl) * (kCo * kCz);
  #pragma unroll
  for (int idx = tid; idx < 32 * 16; idx += 128) {
    const int cr = idx >> 4;
    const int f8 = idx & 15;
    cp_async_16b_z(
        smem_u32(&sW[swz<16>(cr, f8)]),
        reinterpret_cast<const uint4*>(w_cl + cr * kCz) + f8,
        true);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  float acc[8][4];
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    acc[q][0] = 0.0f; acc[q][1] = 0.0f; acc[q][2] = 0.0f; acc[q][3] = 0.0f;
  }
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    uint32_t af[4];
    ldmatrix_x4(af, smem_u32(&sR[swz<4>(wy * 16 + lm_r, kk * 2 + lm_c8)]));
    #pragma unroll
    for (int np = 0; np < 4; ++np) {
      uint32_t bf[4];
      ldmatrix_x4_trans(bf, smem_u32(&sW[swz<16>(kk * 16 + lm_r, wx * 8 + np * 2 + lm_c8)]));
      uint32_t b0[2] = {bf[0], bf[1]};
      uint32_t b1[2] = {bf[2], bf[3]};
      mma_m16n8k16_bf16(acc[np * 2 + 0], af, b0, acc[np * 2 + 0]);
      mma_m16n8k16_bf16(acc[np * 2 + 1], af, b1, acc[np * 2 + 1]);
    }
  }
  __syncthreads();

  uint32_t* sOut_u32 = reinterpret_cast<uint32_t*>(sW);  // [32][64] uint32 = 8 KiB
  const int r_lo_loc = wy * 16 + g;
  const int r_hi_loc = r_lo_loc + 8;
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    const int f = wx * 64 + q * 8 + 2 * t;
    sOut_u32[r_lo_loc * 64 + (f >> 1)] = pack_bf16x2(acc[q][0], acc[q][1]);
    sOut_u32[r_hi_loc * 64 + (f >> 1)] = pack_bf16x2(acc[q][2], acc[q][3]);
  }
  __syncthreads();

  const int r_base = tid >> 4;
  const int f8 = tid & 15;
  #pragma unroll
  for (int rr = r_base; rr < 32; rr += 8) {
    const int rg = r0 + rr;
    if (rg < total_rows) {
      const int64_t off = (static_cast<int64_t>(rg) * kCo + cl) * kCz + f8 * 8;
      *reinterpret_cast<uint4*>(T_flat + off) = sW[rr * 16 + f8];
    }
  }
}

template <bool ADD_RES>
__global__ void __launch_bounds__(128, 4) opm_factor_z_fwd_coal_flat_kernel(
    const __nv_bfloat16* __restrict__ L_proj,    // [S, L, 32]
    const __nv_bfloat16* __restrict__ T_flat,    // [S, L, 32, 128] contiguous!
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    const float* __restrict__ b_out,
    const float* __restrict__ opm_inv_norm,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L, bool use_inv_norm) {
  __shared__ uint4 sA[32 * 4];   // [32, 32] bf16 = 2 KiB
  __shared__ uint4 sB[32 * 16];  // [32, 128] bf16 = 8 KiB

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int wy = warp_id >> 1;
  const int wx = warp_id & 1;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;

  const int i0 = blockIdx.x * 32;
  const int j = blockIdx.y;
  const bool j_ok = (j < L) && seq_ok(j, seq_mask);

  if (!j_ok) {
    if (j < L) {
      const int r = tid >> 4;
      const int f8 = tid & 15;
      const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int rr = r; rr < 32; rr += 8) {
        const int ig = i0 + rr;
        if (ig < L) {
          st_cs_u4(z_out + (static_cast<int64_t>(ig) * L + j) * kCz + f8 * 8, z0);
        }
      }
    }
    return;
  }

  float acc[8][4];
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    acc[q][0] = 0.0f; acc[q][1] = 0.0f; acc[q][2] = 0.0f; acc[q][3] = 0.0f;
  }

  for (int s = 0; s < S; ++s) {
    const int ar = tid >> 2;
    const int ac8 = tid & 3;
    const int i_g = i0 + ar;
    const bool a_ok = (i_g < L) && seq_ok(i_g, seq_mask) && msa_ok(s, i_g, L, msa_mask);
    cp_async_16b_z(
        smem_u32(&sA[swz<4>(ar, ac8)]),
        reinterpret_cast<const uint4*>(L_proj + (static_cast<int64_t>(s) * L + (a_ok ? i_g : 0)) * kCo) + ac8, a_ok);

    const bool b_s_ok = msa_ok(s, j, L, msa_mask);
    const __nv_bfloat16* t_sj = T_flat + (static_cast<int64_t>(s) * L + j) * (kCo * kCz);
    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int br = idx >> 4;
      const int bc8 = idx & 15;
      cp_async_16b_z(
          smem_u32(&sB[swz<16>(br, bc8)]),
          reinterpret_cast<const uint4*>(t_sj + br * kCz) + bc8,
          b_s_ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sA[swz<4>(wy * 16 + lm_r, kk * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sB[swz<16>(kk * 16 + lm_r, wx * 8 + np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]};
        uint32_t b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc[np * 2 + 0], af, b0, acc[np * 2 + 0]);
        mma_m16n8k16_bf16(acc[np * 2 + 1], af, b1, acc[np * 2 + 1]);
      }
    }
    __syncthreads();
  }

  const int i_lo_loc = wy * 16 + g;
  const int i_hi_loc = i_lo_loc + 8;
  const int i_lo = i0 + i_lo_loc;
  const int i_hi = i0 + i_hi_loc;

  auto compute_inv = [&](int i_idx) -> float {
    if (use_inv_norm) return __ldg(opm_inv_norm + static_cast<int64_t>(i_idx) * L + j);
    float norm = 0.0f;
    for (int s = 0; s < S; ++s) {
      if (msa_ok(s, i_idx, L, msa_mask) && msa_ok(s, j, L, msa_mask)) norm += 1.0f;
    }
    return 1.0f / (kOpmEps + norm);
  };
  const bool lo_live = (i_lo < L) && seq_ok(i_lo, seq_mask);
  const bool hi_live = (i_hi < L) && seq_ok(i_hi, seq_mask);
  const float inv_lo = lo_live ? compute_inv(i_lo) : 0.0f;
  const float inv_hi = hi_live ? compute_inv(i_hi) : 0.0f;

  uint32_t* sOut_u32 = reinterpret_cast<uint32_t*>(sB);
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    const int f = wx * 64 + q * 8 + 2 * t;
    const float bv0 = round_bf16(__ldg(b_out + f));
    const float bv1 = round_bf16(__ldg(b_out + f + 1));
    sOut_u32[i_lo_loc * 64 + (f >> 1)] = lo_live
        ? pack_bf16x2(round_bf16((acc[q][0] + bv0) * inv_lo),
                      round_bf16((acc[q][1] + bv1) * inv_lo))
        : 0u;
    sOut_u32[i_hi_loc * 64 + (f >> 1)] = hi_live
        ? pack_bf16x2(round_bf16((acc[q][2] + bv0) * inv_hi),
                      round_bf16((acc[q][3] + bv1) * inv_hi))
        : 0u;
  }
  __syncthreads();

  const int r_base = tid >> 4;
  const int f8 = tid & 15;
  #pragma unroll
  for (int rr = r_base; rr < 32; rr += 8) {
    const int ig = i0 + rr;
    if (ig >= L) continue;
    const int64_t off = (static_cast<int64_t>(ig) * L + j) * kCz + f8 * 8;
    if (!seq_ok(ig, seq_mask)) {
      *reinterpret_cast<uint4*>(z_out + off) = make_uint4(0u, 0u, 0u, 0u);
    } else {
      uint4 ov = sB[rr * 16 + f8];
      if constexpr (ADD_RES) {
        const uint4 zv = *reinterpret_cast<const uint4*>(z_in + off);
        ov = make_uint4(
            pack_bf16x2(bf16_lo(zv.x) + bf16_lo(ov.x), bf16_hi(zv.x) + bf16_hi(ov.x)),
            pack_bf16x2(bf16_lo(zv.y) + bf16_lo(ov.y), bf16_hi(zv.y) + bf16_hi(ov.y)),
            pack_bf16x2(bf16_lo(zv.z) + bf16_lo(ov.z), bf16_hi(zv.z) + bf16_hi(ov.z)),
            pack_bf16x2(bf16_lo(zv.w) + bf16_lo(ov.w), bf16_hi(zv.w) + bf16_hi(ov.w)));
      }
      *reinterpret_cast<uint4*>(z_out + off) = ov;
    }
  }
}

template <int S_FIX, bool WRITE_DZ>
__global__ void __launch_bounds__(128, 2) opm_fused_bwd_s_flat_kernel(
    const __nv_bfloat16* __restrict__ L_proj,    // [S, L, 32]
    const __nv_bfloat16* __restrict__ T_flat,    // [S, L, 32, 128] contiguous!
    const __nv_bfloat16* __restrict__ dz_out,    // [L, L, 128]
    __nv_bfloat16* dz_in,                        // [L, L, 128] or nullptr
    const float* __restrict__ opm_inv_norm,      // optional [L, L]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    float* __restrict__ dL_f32,                  // [S, L, 32] pre-zeroed!
    __nv_bfloat16* __restrict__ dT_out,          // [S, L, 32, 128]
    int L, bool use_inv_norm, bool add_res, bool add_dz) {
  __shared__ uint4 sT[S_FIX * 32 * 16];   // S=1: 8 KiB, S=2: 16 KiB
  __shared__ uint4 sG[32 * 16];           // 8 KiB
  __shared__ uint4 sL[S_FIX * 32 * 4];    // S=1: 2 KiB, S=2: 4 KiB

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int wy = warp_id >> 1;
  const int wx = warp_id & 1;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int j = blockIdx.x;
  if (j >= L) return;
  const bool j_ok = seq_ok(j, seq_mask);

  if (!j_ok) {
    if constexpr (WRITE_DZ) {
      const int r0 = tid >> 4;
      const int f8 = tid & 15;
      const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
      for (int i = r0; i < L; i += 8) {
        *reinterpret_cast<uint4*>(dz_in + (static_cast<int64_t>(i) * L + j) * kCz + f8 * 8) = z0;
      }
    }
    return;
  }

  bool mj_ok[S_FIX];
  #pragma unroll
  for (int s = 0; s < S_FIX; ++s) {
    mj_ok[s] = msa_ok(s, j, L, msa_mask);
    uint4* sTs = sT + s * (32 * 16);
    const __nv_bfloat16* t_sj = T_flat + (static_cast<int64_t>(s) * L + j) * (kCo * kCz);
    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int cl = idx >> 4;
      const int f8 = idx & 15;
      cp_async_16b_z(
          smem_u32(&sTs[swz<16>(cl, f8)]),
          reinterpret_cast<const uint4*>(t_sj + cl * kCz) + f8,
          mj_ok[s]);
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  float dT_acc[S_FIX][8][4];
  #pragma unroll
  for (int s = 0; s < S_FIX; ++s) {
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      dT_acc[s][q][0] = 0.0f; dT_acc[s][q][1] = 0.0f;
      dT_acc[s][q][2] = 0.0f; dT_acc[s][q][3] = 0.0f;
    }
  }

  const int n_itiles = (L + 31) / 32;
  const int r_base = tid >> 4;
  const int f8 = tid & 15;

  for (int step = 0; step < n_itiles; ++step) {
    const int it = (step + j) % n_itiles;
    const int i0 = it * 32;

    #pragma unroll
    for (int rr = r_base; rr < 32; rr += 8) {
      const int ig = i0 + rr;
      const bool i_ok = (ig < L) && seq_ok(ig, seq_mask);
      if (!i_ok) {
        sG[swz<16>(rr, f8)] = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (WRITE_DZ) {
          if (ig < L) {
            *reinterpret_cast<uint4*>(dz_in + (static_cast<int64_t>(ig) * L + j) * kCz + f8 * 8) =
                make_uint4(0u, 0u, 0u, 0u);
          }
        }
      } else {
        const int64_t off = (static_cast<int64_t>(ig) * L + j) * kCz + f8 * 8;
        const uint4 v = ld_cs_u4(dz_out + off);
        float inv_n;
        if (use_inv_norm) {
          inv_n = __ldg(opm_inv_norm + static_cast<int64_t>(ig) * L + j);
        } else {
          float norm = 0.0f;
          #pragma unroll
          for (int s = 0; s < S_FIX; ++s) {
            if (mj_ok[s] && msa_ok(s, ig, L, msa_mask)) norm += 1.0f;
          }
          inv_n = 1.0f / (kOpmEps + norm);
        }
        sG[swz<16>(rr, f8)] = make_uint4(
            pack_bf16x2(bf16_lo(v.x) * inv_n, bf16_hi(v.x) * inv_n),
            pack_bf16x2(bf16_lo(v.y) * inv_n, bf16_hi(v.y) * inv_n),
            pack_bf16x2(bf16_lo(v.z) * inv_n, bf16_hi(v.z) * inv_n),
            pack_bf16x2(bf16_lo(v.w) * inv_n, bf16_hi(v.w) * inv_n));
        if constexpr (WRITE_DZ) {
          uint4 out_v = add_res ? v : make_uint4(0u, 0u, 0u, 0u);
          if (add_dz) {
            const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + off);
            out_v = make_uint4(
                pack_bf16x2(bf16_lo(out_v.x) + bf16_lo(pv.x), bf16_hi(out_v.x) + bf16_hi(pv.x)),
                pack_bf16x2(bf16_lo(out_v.y) + bf16_lo(pv.y), bf16_hi(out_v.y) + bf16_hi(pv.y)),
                pack_bf16x2(bf16_lo(out_v.z) + bf16_lo(pv.z), bf16_hi(out_v.z) + bf16_hi(pv.z)),
                pack_bf16x2(bf16_lo(out_v.w) + bf16_lo(pv.w), bf16_hi(out_v.w) + bf16_hi(pv.w)));
          }
          *reinterpret_cast<uint4*>(dz_in + off) = out_v;
        }
      }
    }

    const int lr = tid >> 2;
    const int lc8 = tid & 3;
    const int ig_l = i0 + lr;
    #pragma unroll
    for (int s = 0; s < S_FIX; ++s) {
      const bool lok = (ig_l < L) && seq_ok(ig_l, seq_mask) && msa_ok(s, ig_l, L, msa_mask);
      cp_async_16b_z(
          smem_u32(&sL[s * (32 * 4) + swz<4>(lr, lc8)]),
          reinterpret_cast<const uint4*>(L_proj + (static_cast<int64_t>(s) * L + (lok ? ig_l : 0)) * kCo) + lc8,
          lok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < S_FIX; ++s) {
      const uint4* sTs = sT + s * (32 * 16);
      const uint4* sLs = sL + s * (32 * 4);
      if (mj_ok[s]) {
        float dl[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          uint32_t ag[4];
          ldmatrix_x4(ag, smem_u32(&sG[swz<16>(wy * 16 + lm_r, kk * 2 + lm_c8)]));
          uint32_t bt[4];
          ldmatrix_x4(bt, smem_u32(&sTs[swz<16>(wx * 16 + bt_n, kk * 2 + bt_k8)]));
          uint32_t b0[2] = {bt[0], bt[1]};
          uint32_t b1[2] = {bt[2], bt[3]};
          mma_m16n8k16_bf16(dl[0], ag, b0, dl[0]);
          mma_m16n8k16_bf16(dl[1], ag, b1, dl[1]);
        }
        const int il0 = i0 + wy * 16 + g;
        const int il1 = il0 + 8;
        const bool ok0 = (il0 < L) && seq_ok(il0, seq_mask) && msa_ok(s, il0, L, msa_mask);
        const bool ok1 = (il1 < L) && seq_ok(il1, seq_mask) && msa_ok(s, il1, L, msa_mask);
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int cl0 = wx * 16 + np * 8 + 2 * t;
          if (ok0) {
            float* p0 = dL_f32 + (static_cast<int64_t>(s) * L + il0) * kCo + cl0;
            atomicAdd(p0, dl[np][0]);
            atomicAdd(p0 + 1, dl[np][1]);
          }
          if (ok1) {
            float* p1 = dL_f32 + (static_cast<int64_t>(s) * L + il1) * kCo + cl0;
            atomicAdd(p1, dl[np][2]);
            atomicAdd(p1 + 1, dl[np][3]);
          }
        }
      }

      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t al[4];
        ldmatrix_x4_trans(al, smem_u32(&sLs[swz<4>(kk * 16 + lm_r, wy * 2 + lm_c8)]));
        uint32_t al_tmp = al[1]; al[1] = al[2]; al[2] = al_tmp;
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bg[4];
          ldmatrix_x4_trans(bg, smem_u32(&sG[swz<16>(kk * 16 + lm_r, wx * 8 + np * 2 + lm_c8)]));
          uint32_t b0[2] = {bg[0], bg[1]};
          uint32_t b1[2] = {bg[2], bg[3]};
          mma_m16n8k16_bf16(dT_acc[s][np * 2 + 0], al, b0, dT_acc[s][np * 2 + 0]);
          mma_m16n8k16_bf16(dT_acc[s][np * 2 + 1], al, b1, dT_acc[s][np * 2 + 1]);
        }
      }
    }
    __syncthreads();
  }

  uint32_t* sDT_u32 = reinterpret_cast<uint32_t*>(sT);
  const int cl_lo = wy * 16 + g;
  const int cl_hi = cl_lo + 8;
  #pragma unroll
  for (int s = 0; s < S_FIX; ++s) {
    if (!mj_ok[s]) continue;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int f = wx * 64 + q * 8 + 2 * t;
      sDT_u32[cl_lo * 64 + (f >> 1)] = pack_bf16x2(dT_acc[s][q][0], dT_acc[s][q][1]);
      sDT_u32[cl_hi * 64 + (f >> 1)] = pack_bf16x2(dT_acc[s][q][2], dT_acc[s][q][3]);
    }
    __syncthreads();
    __nv_bfloat16* dst_base = dT_out + (static_cast<int64_t>(s) * L + j) * (kCo * kCz);
    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      *reinterpret_cast<uint4*>(dst_base + idx * 8) = sT[idx];
    }
    __syncthreads();
  }
}

// ============================================================================
// 2. Single-pass Fused OPM Backward for S == 1 or S == 2 (ZERO g_buf/dT_buf!)
//    Reads dz_out ONCE (100% coalesced 256B/row), writes dz_in ONCE,
//    computes dL_f32 [S, L, 32] (atomicAdd) + register-resident dT_acc + dR_f32!
// ============================================================================

template <int S_FIX, bool WRITE_DZ>
__global__ void __launch_bounds__(128, 2) opm_fused_bwd_s_kernel(
    const __nv_bfloat16* __restrict__ L_proj,    // [S, L, 32]
    const __nv_bfloat16* __restrict__ T_buf,     // [S*32, L*128]
    const __nv_bfloat16* __restrict__ w_out,     // [32, 32, 128]
    const __nv_bfloat16* __restrict__ dz_out,    // [L, L, 128]
    __nv_bfloat16* dz_in,                        // [L, L, 128] or nullptr
    const float* __restrict__ opm_inv_norm,      // optional [L, L]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    float* __restrict__ dL_f32,                  // [S, L, 32] pre-zeroed!
    __nv_bfloat16* __restrict__ dT_out,          // [S, L, 32, 128]
    int L, bool use_inv_norm, bool add_res, bool add_dz) {
  __shared__ uint4 sT[S_FIX * 32 * 16];   // S=1: 8 KiB, S=2: 16 KiB
  __shared__ uint4 sG[32 * 16];           // 8 KiB ([32 i, 128 f])
  __shared__ uint4 sL[S_FIX * 32 * 4];    // S=1: 2 KiB, S=2: 4 KiB

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int wy = warp_id >> 1;  // 0..1
  const int wx = warp_id & 1;   // 0..1
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int j = blockIdx.x;
  if (j >= L) return;
  const bool j_ok = seq_ok(j, seq_mask);

  const __nv_bfloat16* __restrict__ w_out_unused = w_out; (void)w_out_unused;
  if (!j_ok) {
    if constexpr (WRITE_DZ) {
      const int r0 = tid >> 4;
      const int f8 = tid & 15;
      const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
      for (int i = r0; i < L; i += 8) {
        st_cs_u4(dz_in + (static_cast<int64_t>(i) * L + j) * kCz + f8 * 8, z0);
      }
    }
    return;
  }

  const int N = L * kCz;
  const int jf0 = j * kCz;
  bool mj_ok[S_FIX];
  #pragma unroll
  for (int s = 0; s < S_FIX; ++s) {
    mj_ok[s] = msa_ok(s, j, L, msa_mask);
    uint4* sTs = sT + s * (32 * 16);
    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int cl = idx >> 4;
      const int f8 = idx & 15;
      cp_async_16b_z(
          smem_u32(&sTs[swz<16>(cl, f8)]),
          reinterpret_cast<const uint4*>(T_buf + static_cast<int64_t>(s * kCo + cl) * N + jf0) + f8,
          mj_ok[s]);
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  float dT_acc[S_FIX][8][4];
  #pragma unroll
  for (int s = 0; s < S_FIX; ++s) {
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      dT_acc[s][q][0] = 0.0f; dT_acc[s][q][1] = 0.0f;
      dT_acc[s][q][2] = 0.0f; dT_acc[s][q][3] = 0.0f;
    }
  }

  const int n_itiles = (L + 31) / 32;
  const int r_base = tid >> 4;  // 0..7
  const int f8 = tid & 15;      // 0..15

  for (int step = 0; step < n_itiles; ++step) {
    // Stagger start tile by j so concurrent CTAs hit disjoint dL rows -> ~0 atomic contention!
    const int it = (step + j) % n_itiles;
    const int i0 = it * 32;

    // 1. Coalesced 256B/row read of dz_out -> sG = g (BF16) + streaming write dz_in!
    #pragma unroll
    for (int rr = r_base; rr < 32; rr += 8) {
      const int ig = i0 + rr;
      const bool i_ok = (ig < L) && seq_ok(ig, seq_mask);
      if (!i_ok) {
        sG[swz<16>(rr, f8)] = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (WRITE_DZ) {
          if (ig < L) {
            st_cs_u4(dz_in + (static_cast<int64_t>(ig) * L + j) * kCz + f8 * 8,
                     make_uint4(0u, 0u, 0u, 0u));
          }
        }
      } else {
        const int64_t off = (static_cast<int64_t>(ig) * L + j) * kCz + f8 * 8;
        const uint4 v = ld_cs_u4(dz_out + off);
        float inv_n;
        if (use_inv_norm) {
          inv_n = __ldg(opm_inv_norm + static_cast<int64_t>(ig) * L + j);
        } else {
          float norm = 0.0f;
          #pragma unroll
          for (int s = 0; s < S_FIX; ++s) {
            if (mj_ok[s] && msa_ok(s, ig, L, msa_mask)) norm += 1.0f;
          }
          inv_n = 1.0f / (kOpmEps + norm);
        }
        sG[swz<16>(rr, f8)] = make_uint4(
            pack_bf16x2(bf16_lo(v.x) * inv_n, bf16_hi(v.x) * inv_n),
            pack_bf16x2(bf16_lo(v.y) * inv_n, bf16_hi(v.y) * inv_n),
            pack_bf16x2(bf16_lo(v.z) * inv_n, bf16_hi(v.z) * inv_n),
            pack_bf16x2(bf16_lo(v.w) * inv_n, bf16_hi(v.w) * inv_n));
        if constexpr (WRITE_DZ) {
          uint4 out_v = add_res ? v : make_uint4(0u, 0u, 0u, 0u);
          if (add_dz) {
            const uint4 pv = ld_cs_u4(dz_in + off);
            out_v = make_uint4(
                pack_bf16x2(bf16_lo(out_v.x) + bf16_lo(pv.x), bf16_hi(out_v.x) + bf16_hi(pv.x)),
                pack_bf16x2(bf16_lo(out_v.y) + bf16_lo(pv.y), bf16_hi(out_v.y) + bf16_hi(pv.y)),
                pack_bf16x2(bf16_lo(out_v.z) + bf16_lo(pv.z), bf16_hi(out_v.z) + bf16_hi(pv.z)),
                pack_bf16x2(bf16_lo(out_v.w) + bf16_lo(pv.w), bf16_hi(out_v.w) + bf16_hi(pv.w)));
          }
          st_cs_u4(dz_in + off, out_v);
        }
      }
    }

    // 2. Load L_proj[s, i0:i0+32, 0:32] into sL (NaN-safe masked).
    const int lr = tid >> 2;
    const int lc8 = tid & 3;
    const int ig_l = i0 + lr;
    #pragma unroll
    for (int s = 0; s < S_FIX; ++s) {
      const bool lok = (ig_l < L) && seq_ok(ig_l, seq_mask) && msa_ok(s, ig_l, L, msa_mask);
      cp_async_16b_z(
          smem_u32(&sL[s * (32 * 4) + swz<4>(lr, lc8)]),
          reinterpret_cast<const uint4*>(L_proj + (static_cast<int64_t>(s) * L + (lok ? ig_l : 0)) * kCo) + lc8,
          lok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // 3. Tensor-Core MMAs for each s:
    //    dL_tile[32, 32] = sG[32, 128] @ sT_s[32, 128]^T   (atomicAdd FP32 -> dL_f32)
    //    dT_acc_s[32, 128] += sL_s[32, 32]^T @ sG[32, 128]
    #pragma unroll
    for (int s = 0; s < S_FIX; ++s) {
      const uint4* sTs = sT + s * (32 * 16);
      const uint4* sLs = sL + s * (32 * 4);

      if (mj_ok[s]) {
        float dl[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          uint32_t ag[4];
          ldmatrix_x4(ag, smem_u32(&sG[swz<16>(wy * 16 + lm_r, kk * 2 + lm_c8)]));
          uint32_t bt[4];
          ldmatrix_x4(bt, smem_u32(&sTs[swz<16>(wx * 16 + bt_n, kk * 2 + bt_k8)]));
          uint32_t b0[2] = {bt[0], bt[1]};
          uint32_t b1[2] = {bt[2], bt[3]};
          mma_m16n8k16_bf16(dl[0], ag, b0, dl[0]);
          mma_m16n8k16_bf16(dl[1], ag, b1, dl[1]);
        }
        const int il0 = i0 + wy * 16 + g;
        const int il1 = il0 + 8;
        const bool ok0 = (il0 < L) && seq_ok(il0, seq_mask) && msa_ok(s, il0, L, msa_mask);
        const bool ok1 = (il1 < L) && seq_ok(il1, seq_mask) && msa_ok(s, il1, L, msa_mask);
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int cl0 = wx * 16 + np * 8 + 2 * t;
          if (ok0) {
            float* p0 = dL_f32 + (static_cast<int64_t>(s) * L + il0) * kCo + cl0;
            atomicAdd(p0, dl[np][0]);
            atomicAdd(p0 + 1, dl[np][1]);
          }
          if (ok1) {
            float* p1 = dL_f32 + (static_cast<int64_t>(s) * L + il1) * kCo + cl0;
            atomicAdd(p1, dl[np][2]);
            atomicAdd(p1 + 1, dl[np][3]);
          }
        }
      }

// 1-line fix: ldmatrix_x4_trans as A-operand flips middle two 8x8 tiles (r[1] <-> r[2])!
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t al[4];
        ldmatrix_x4_trans(al, smem_u32(&sLs[swz<4>(kk * 16 + lm_r, wy * 2 + lm_c8)]));
        uint32_t al_tmp = al[1]; al[1] = al[2]; al[2] = al_tmp;
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bg[4];
          ldmatrix_x4_trans(bg, smem_u32(&sG[swz<16>(kk * 16 + lm_r, wx * 8 + np * 2 + lm_c8)]));
          uint32_t b0[2] = {bg[0], bg[1]};
          uint32_t b1[2] = {bg[2], bg[3]};
          mma_m16n8k16_bf16(dT_acc[s][np * 2 + 0], al, b0, dT_acc[s][np * 2 + 0]);
          mma_m16n8k16_bf16(dT_acc[s][np * 2 + 1], al, b1, dT_acc[s][np * 2 + 1]);
        }
      }
    }
    __syncthreads();
  }

  // 4. Epilogue: stage BF16 dT[s, 32, 128] -> coalesced uint4 write to dT_buf[s, j, cl, f]!
  //    (Replaces L-times 118 MB scalar W_out loop with 1x 32x-cheaper Tensor-Core dR kernel!)
  uint32_t* sDT_u32 = reinterpret_cast<uint32_t*>(sT);  // [32][64] uint32 = 8 KiB
  const int cl_lo = wy * 16 + g;
  const int cl_hi = cl_lo + 8;
  #pragma unroll
  for (int s = 0; s < S_FIX; ++s) {
    if (!mj_ok[s]) continue;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int f = wx * 64 + q * 8 + 2 * t;
      sDT_u32[cl_lo * 64 + (f >> 1)] = pack_bf16x2(dT_acc[s][q][0], dT_acc[s][q][1]);
      sDT_u32[cl_hi * 64 + (f >> 1)] = pack_bf16x2(dT_acc[s][q][2], dT_acc[s][q][3]);
    }
    __syncthreads();
    __nv_bfloat16* dst_base = dT_out + (static_cast<int64_t>(s) * L + j) * (kCo * kCz);
    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      *reinterpret_cast<uint4*>(dst_base + idx * 8) = sT[idx];
    }
    __syncthreads();
  }
}

// Tensor-Core OPM LN + L/R projection [S*L, 256] -> L_buf/R_buf [S*L, 32] (3x faster than scalar!)
__global__ void __launch_bounds__(128, 2) opm_ln_lr_fwd_mma_kernel(
    const __nv_bfloat16* __restrict__ m_in,
    __nv_bfloat16* __restrict__ l_out,
    __nv_bfloat16* __restrict__ r_out,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w_l,
    const __nv_bfloat16* __restrict__ w_r,
    const float* __restrict__ b_l,
    const float* __restrict__ b_r,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L, float eps) {
  __shared__ uint4 sXn[16 * 32];   // [16, 256] bf16 = 8 KiB (4 panels of [16, 64])
  __shared__ uint4 sW[4][32 * 2];  // 4 warps x [32, 16] bf16 = 4 KiB

  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..1: L (16 cols each), 2..3: R (16 cols each)
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int r0 = blockIdx.x * 16;
  const int total_rows = S * L;

  for (int rl = warp; rl < 16; rl += 4) {
    const int rg = r0 + rl;
    bool ok = false;
    if (rg < total_rows) {
      const int s = rg / L;
      const int i = rg - s * L;
      ok = seq_ok(i, seq_mask) && msa_ok(s, i, L, msa_mask);
    }
    float vals[8];
    float sum = 0.0f;
    if (!ok) {
      #pragma unroll
      for (int e = 0; e < 8; ++e) vals[e] = 0.0f;
    } else {
      const uint4 xv = *reinterpret_cast<const uint4*>(m_in + static_cast<int64_t>(rg) * kCm + lane * 8);
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        vals[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
        sum += vals[e];
      }
    }
    const float mean = warp_sum(sum) * (1.0f / 256.0f);
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
    const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
    uint32_t out[4] = {0u, 0u, 0u, 0u};
    if (ok) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c = lane * 8 + q * 2;
        out[q] = pack_bf16x2(
            vals[q * 2 + 0] * rstd * __ldg(ln_scale + c) + __ldg(ln_offset + c),
            vals[q * 2 + 1] * rstd * __ldg(ln_scale + c + 1) + __ldg(ln_offset + c + 1));
      }
    }
    sXn[(lane >> 3) * (16 * 8) + swz<8>(rl, lane & 7)] = make_uint4(out[0], out[1], out[2], out[3]);
  }
  __syncthreads();

  const bool is_r = (warp >= 2);
  const int n0 = (warp & 1) * 16;
  const __nv_bfloat16* w_ptr = is_r ? w_r : w_l;
  const float* b_ptr = is_r ? b_r : b_l;
  __nv_bfloat16* dst = is_r ? r_out : l_out;

  float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  for (int k0 = 0; k0 < kCm; k0 += 32) {
    #pragma unroll
    for (int idx = lane; idx < 32 * 2; idx += 32) {
      const int kr = idx >> 1;
      const int c8 = idx & 1;
      cp_async_16b_z(smem_u32(&sW[warp][kr * 2 + c8]),
                     w_ptr + static_cast<int64_t>(k0 + kr) * kCo + n0 + c8 * 8, true);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncwarp();
    const int panel = k0 >> 6;
    const int kc_base = (k0 & 32) >> 3;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4], bf[4];
      ldmatrix_x4(af, smem_u32(&sXn[panel * (16 * 8) + swz<8>(lm_r, kc_base + kk * 2 + lm_c8)]));
      ldmatrix_x4_trans(bf, smem_u32(&sW[warp][(kk * 16 + lm_r) * 2 + lm_c8]));
      uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
      mma_m16n8k16_bf16(acc[0], af, b0, acc[0]);
      mma_m16n8k16_bf16(acc[1], af, b1, acc[1]);
    }
    __syncwarp();
  }
  const int rg0 = r0 + g, rg1 = rg0 + 8;
  const bool ok0 = (rg0 < total_rows) && seq_ok(rg0 % L, seq_mask) && msa_ok(rg0 / L, rg0 % L, L, msa_mask);
  const bool ok1 = (rg1 < total_rows) && seq_ok(rg1 % L, seq_mask) && msa_ok(rg1 / L, rg1 % L, L, msa_mask);
  #pragma unroll
  for (int np = 0; np < 2; ++np) {
    const int col = n0 + np * 8 + 2 * t;
    const float bv0 = round_bf16(__ldg(b_ptr + col));
    const float bv1 = round_bf16(__ldg(b_ptr + col + 1));
    if (rg0 < total_rows) {
      *reinterpret_cast<uint32_t*>(dst + static_cast<int64_t>(rg0) * kCo + col) = ok0
          ? pack_bf16x2(round_bf16(acc[np][0]) + bv0, round_bf16(acc[np][1]) + bv1) : 0u;
    }
    if (rg1 < total_rows) {
      *reinterpret_cast<uint32_t*>(dst + static_cast<int64_t>(rg1) * kCo + col) = ok1
          ? pack_bf16x2(round_bf16(acc[np][2]) + bv0, round_bf16(acc[np][3]) + bv1) : 0u;
    }
  }
}

// Tensor-Core OPM dR[s, j, cr] = sum_{cl, f} dT[s, j, cl, f] * W_out[cl, cr, f] (32x less L2 traffic!)
// Grid: (ceil(L/16), S * 4) -> 4-way split across cl=0..31 (8 cl per CTA).
__global__ void __launch_bounds__(128, 4) opm_bwd_dr_mma_kernel(
    const __nv_bfloat16* __restrict__ dT_j,    // [S, L, 32, 128]
    const __nv_bfloat16* __restrict__ w_out,   // [32, 32, 128]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    float* __restrict__ dR_f32,                // [S, L, 32] pre-zeroed!
    int S, int L) {
  __shared__ uint4 sDT[16 * 16];  // [16 j, 128 f] = 4 KiB
  __shared__ uint4 sW[32 * 16];   // [32 cr, 128 f] = 8 KiB

  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..3 -> 8 cr cols each!
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int nr = lane & 7;
  const int k8 = (lane >> 3) & 1;

  const int j0 = blockIdx.x * 16;
  const int s_cl = blockIdx.y;
  const int s = s_cl >> 2;
  const int cl_base = (s_cl & 3) * 8;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int cl_off = 0; cl_off < 8; ++cl_off) {
    const int cl = cl_base + cl_off;
    #pragma unroll
    for (int idx = tid; idx < 16 * 16; idx += 128) {
      const int jl = idx >> 4;
      const int f8 = idx & 15;
      const int jg = j0 + jl;
      const bool ok = (jg < L) && seq_ok(jg, seq_mask) && msa_ok(s, jg, L, msa_mask);
      cp_async_16b_z(
          smem_u32(&sDT[swz<16>(jl, f8)]),
          dT_j + (static_cast<int64_t>(s) * L + (ok ? jg : 0)) * (kCo * kCz) + cl * kCz + f8 * 8, ok);
    }
    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int cr = idx >> 4;
      const int f8 = idx & 15;
      cp_async_16b_z(smem_u32(&sW[swz<16>(cr, f8)]),
                     w_out + (static_cast<int64_t>(cl) * kCo + cr) * kCz + f8 * 8, true);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      uint32_t af[4], bf[2];
      ldmatrix_x4(af, smem_u32(&sDT[swz<16>(lm_r, kk * 2 + lm_c8)]));
      uint32_t b_addr = smem_u32(&sW[swz<16>(warp * 8 + nr, kk * 2 + k8)]);
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                   : "=r"(bf[0]), "=r"(bf[1]) : "r"(b_addr));
      mma_m16n8k16_bf16(acc, af, bf, acc);
    }
    __syncthreads();
  }

  const int j_lo = j0 + g, j_hi = j_lo + 8;
  const int cr0 = warp * 8 + 2 * t;
  if (j_lo < L && seq_ok(j_lo, seq_mask) && msa_ok(s, j_lo, L, msa_mask)) {
    float* dst = dR_f32 + (static_cast<int64_t>(s) * L + j_lo) * kCo + cr0;
    atomicAdd(dst, acc[0]); atomicAdd(dst + 1, acc[1]);
  }
  if (j_hi < L && seq_ok(j_hi, seq_mask) && msa_ok(s, j_hi, L, msa_mask)) {
    float* dst = dR_f32 + (static_cast<int64_t>(s) * L + j_hi) * kCo + cr0;
    atomicAdd(dst, acc[2]); atomicAdd(dst + 1, acc[3]);
  }
}

// Fast Tensor-Core dM_n = dL @ W_l^T + dR @ W_r^T + LN backward (takes [S, L, 32] dL & dR!).
__global__ void __launch_bounds__(128, 2) opm_bwd_dm_mma_kernel(
    const __nv_bfloat16* __restrict__ m_in,
    const float* __restrict__ dL_f32,       // [S, L, 32]
    const float* __restrict__ dR_f32,       // [S, L, 32]
    const float* __restrict__ ln_scale,
    const __nv_bfloat16* __restrict__ w_l,  // [256, 32]
    const __nv_bfloat16* __restrict__ w_r,  // [256, 32]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    __nv_bfloat16* __restrict__ dm_in,
    int S, int L, float eps) {
  __shared__ uint4 sWL[kCm * 4];  // 16 KiB
  __shared__ uint4 sWR[kCm * 4];  // 16 KiB
  __shared__ uint4 sDL[16 * 4];   // 1 KiB ([16, 32] bf16)
  __shared__ uint4 sDR[16 * 4];   // 1 KiB

  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..3 -> 64 output C cols each!
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int r0 = blockIdx.x * 16;
  const int total_rows = S * L;
  const uint4* wl4 = reinterpret_cast<const uint4*>(w_l);
  const uint4* wr4 = reinterpret_cast<const uint4*>(w_r);
  #pragma unroll
  for (int idx = tid; idx < kCm * 4; idx += 128) {
    const int k = idx >> 2;
    const int n8 = idx & 3;
    sWL[swz<4>(k, n8)] = __ldg(wl4 + idx);
    sWR[swz<4>(k, n8)] = __ldg(wr4 + idx);
  }
  __nv_bfloat16* sDL_b = reinterpret_cast<__nv_bfloat16*>(sDL);
  __nv_bfloat16* sDR_b = reinterpret_cast<__nv_bfloat16*>(sDR);
  for (int idx = tid; idx < 16 * kCo; idx += 128) {
    const int rl = idx >> 5;
    const int cl = idx & 31;
    const int rg = r0 + rl;
    bool ok = false;
    if (rg < total_rows) {
      const int s = rg / L;
      const int i = rg - s * L;
      ok = seq_ok(i, seq_mask) && msa_ok(s, i, L, msa_mask);
    }
    const int c8 = cl >> 3;
    const int off_in = (swz<4>(rl, c8) << 3) + (cl & 7);
    sDL_b[off_in] = ok ? f32_to_bf16(dL_f32[static_cast<int64_t>(rg) * kCo + cl]) : f32_to_bf16(0.0f);
    sDR_b[off_in] = ok ? f32_to_bf16(dR_f32[static_cast<int64_t>(rg) * kCo + cl]) : f32_to_bf16(0.0f);
  }
  __syncthreads();

  // Compute dM_n[16, 64] per warp (4 warps x 64 = 256 cols!).
  float acc[8][4];
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    acc[q][0] = 0.0f; acc[q][1] = 0.0f; acc[q][2] = 0.0f; acc[q][3] = 0.0f;
  }
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    uint32_t al[4], ar[4];
    ldmatrix_x4(al, smem_u32(&sDL[swz<4>(lm_r, kk * 2 + lm_c8)]));
    ldmatrix_x4(ar, smem_u32(&sDR[swz<4>(lm_r, kk * 2 + lm_c8)]));
    #pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int c_blk = warp * 64 + np * 16;
      uint32_t bl[4], br[4];
      ldmatrix_x4(bl, smem_u32(&sWL[swz<4>(c_blk + bt_n, kk * 2 + bt_k8)]));
      ldmatrix_x4(br, smem_u32(&sWR[swz<4>(c_blk + bt_n, kk * 2 + bt_k8)]));
      uint32_t bl0[2] = {bl[0], bl[1]}, bl1[2] = {bl[2], bl[3]};
      uint32_t br0[2] = {br[0], br[1]}, br1[2] = {br[2], br[3]};
      mma_m16n8k16_bf16(acc[np * 2 + 0], al, bl0, acc[np * 2 + 0]);
      mma_m16n8k16_bf16(acc[np * 2 + 1], al, bl1, acc[np * 2 + 1]);
      mma_m16n8k16_bf16(acc[np * 2 + 0], ar, br0, acc[np * 2 + 0]);
      mma_m16n8k16_bf16(acc[np * 2 + 1], ar, br1, acc[np * 2 + 1]);
    }
  }
  __syncthreads();

  // Stage dM_n[16, 256] BF16 (8 KiB!) into sWL (16 KiB) for coalesced 1-warp-per-row LN bwd!
  uint32_t* sDM_u32 = reinterpret_cast<uint32_t*>(sWL);  // [16][128] uint32 = 8 KiB
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    const int c = warp * 64 + q * 8 + 2 * t;
    sDM_u32[g * 128 + (c >> 1)] = pack_bf16x2(acc[q][0], acc[q][1]);
    sDM_u32[(g + 8) * 128 + (c >> 1)] = pack_bf16x2(acc[q][2], acc[q][3]);
  }
  __syncthreads();

  // 4 warps loop over 16 rows (4 rows/warp), 100% coalesced uint4 read/write!
  for (int rl = warp; rl < 16; rl += 4) {
    const int row = r0 + rl;
    if (row >= total_rows) continue;
    const int s = row / L;
    const int i = row - s * L;
    const bool valid = seq_ok(i, seq_mask) && msa_ok(s, i, L, msa_mask);
    if (!valid) {
      *reinterpret_cast<uint4*>(dm_in + static_cast<int64_t>(row) * kCm + lane * 8) =
          make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const uint4 xv = *reinterpret_cast<const uint4*>(m_in + static_cast<int64_t>(row) * kCm + lane * 8);
    const uint4 dv = reinterpret_cast<const uint4*>(sWL)[rl * 32 + lane];
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
    float xf[8], gs[8];
    float sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float xval = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      const float dval = ((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1]);
      xf[e] = xval;
      sum += xval;
      gs[e] = dval * __ldg(ln_scale + lane * 8 + e);
    }
    const float mean = warp_sum(sum) * (1.0f / 256.0f);
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
    const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float xh = xf[e] * rstd;
      xf[e] = xh;
      c1 += gs[e];
      c2 += gs[e] * xh;
    }
    c1 = warp_sum(c1) * (1.0f / 256.0f);
    c2 = warp_sum(c2) * (1.0f / 256.0f);
    *reinterpret_cast<uint4*>(dm_in + static_cast<int64_t>(row) * kCm + lane * 8) = make_uint4(
        pack_bf16x2(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2)),
        pack_bf16x2(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2)),
        pack_bf16x2(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2)),
        pack_bf16x2(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2)));
  }
}

// ============================================================================
// 3. Barrier-Free, Div-Free, L2-Preserving pair_ln_proj_bhs_{fwd, bwd_f32}
//    Grid: (L, j_chunks) -> ZERO r/L division, ZERO __syncthreads() in loop,
//    keeps z_in & dz_in hot in L2 (no ld_cs/st_cs eviction!)
// ============================================================================

__global__ void __launch_bounds__(128, 4) pair_ln_proj_bhs_fwd_fast_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w_feat2d,
    __nv_bfloat16* __restrict__ pair_bias,
    const uint8_t* __restrict__ seq_mask,
    int L, float eps) {
  __shared__ float4 sW4[kHeads][kCz / 4];  // 4 KiB
  __shared__ float4 sSc4[kCz / 4];         // 512 B
  __shared__ float4 sOf4[kCz / 4];         // 512 B

  const int tid = threadIdx.x;
  #pragma unroll
  for (int idx = tid; idx < kCz * kHeads; idx += 128) {
    const int h = idx & 7;
    const int c = idx >> 3;
    reinterpret_cast<float*>(sW4[h])[c] = bf16_to_f32(__ldg(w_feat2d + idx));
  }
  if (tid < kCz / 4) {
    sSc4[tid] = __ldg(reinterpret_cast<const float4*>(ln_scale) + tid);
    sOf4[tid] = __ldg(reinterpret_cast<const float4*>(ln_offset) + tid);
  }
  __syncthreads();

  const int i = blockIdx.x;
  if (i >= L) return;
  const bool i_ok = seq_ok(i, seq_mask);
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_i_base = static_cast<int64_t>(i) * L;
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int half_w = lane >> 4;  // 0 or 1 (2 j's per warp!)
  const int c8 = lane & 15;      // 0..15 -> 8 bf16 each (256 B full cacheline!)
  const uint32_t hw_mask = half_w ? 0xffff0000u : 0x0000ffffu;
  const float4 sc0 = sSc4[c8 * 2 + 0], sc1 = sSc4[c8 * 2 + 1];
  const float4 of0 = sOf4[c8 * 2 + 0], of1 = sOf4[c8 * 2 + 1];

  const int j_start = (blockIdx.y * 4 + warp) * 2 + half_w;
  const int j_stride = static_cast<int>(gridDim.y) * 8;

  for (int j = j_start; j < L; j += j_stride) {
    const int64_t r = row_i_base + j;
    const bool valid = i_ok && seq_ok(j, seq_mask);
    if (!valid) {
      if (c8 == 0) {
        #pragma unroll
        for (int h = 0; h < kHeads; ++h) {
          pair_bias[static_cast<int64_t>(h) * T + r] = f32_to_bf16(0.0f);
        }
      }
      continue;
    }
    const uint4 u = *reinterpret_cast<const uint4*>(z_in + r * kCz + c8 * 8);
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

    const float xn[8] = {
        round_bf16(v[0] * rstd * sc0.x + of0.x), round_bf16(v[1] * rstd * sc0.y + of0.y),
        round_bf16(v[2] * rstd * sc0.z + of0.z), round_bf16(v[3] * rstd * sc0.w + of0.w),
        round_bf16(v[4] * rstd * sc1.x + of1.x), round_bf16(v[5] * rstd * sc1.y + of1.y),
        round_bf16(v[6] * rstd * sc1.z + of1.z), round_bf16(v[7] * rstd * sc1.w + of1.w),
    };
    #pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      const float4 w0 = sW4[h][c8 * 2 + 0];
      const float4 w1 = sW4[h][c8 * 2 + 1];
      float dot = xn[0] * w0.x + xn[1] * w0.y + xn[2] * w0.z + xn[3] * w0.w +
                  xn[4] * w1.x + xn[5] * w1.y + xn[6] * w1.z + xn[7] * w1.w;
      dot += __shfl_xor_sync(hw_mask, dot, 1);
      dot += __shfl_xor_sync(hw_mask, dot, 2);
      dot += __shfl_xor_sync(hw_mask, dot, 4);
      dot += __shfl_xor_sync(hw_mask, dot, 8);
      if (c8 == 0) pair_bias[static_cast<int64_t>(h) * T + r] = f32_to_bf16(dot);
    }
  }
}

__global__ void __launch_bounds__(128, 4) pair_ln_proj_bhs_bwd_f32_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    const float* __restrict__ dB_f32,       // [8, L, L] FP32
    const float* __restrict__ ln_scale,
    const __nv_bfloat16* __restrict__ w_feat2d,
    __nv_bfloat16* dz_in,
    const uint8_t* __restrict__ seq_mask,
    int L, float eps, bool add_dz) {
  __shared__ float4 sW4[kHeads][kCz / 4];
  __shared__ float4 sSc4[kCz / 4];

  const int tid = threadIdx.x;
  #pragma unroll
  for (int idx = tid; idx < kCz * kHeads; idx += 128) {
    const int h = idx & 7;
    const int c = idx >> 3;
    reinterpret_cast<float*>(sW4[h])[c] = bf16_to_f32(__ldg(w_feat2d + idx));
  }
  if (tid < kCz / 4) sSc4[tid] = __ldg(reinterpret_cast<const float4*>(ln_scale) + tid);
  __syncthreads();

  const int i = blockIdx.x;
  if (i >= L) return;
  const bool i_ok = seq_ok(i, seq_mask);
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_i_base = static_cast<int64_t>(i) * L;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int half_w = lane >> 4;
  const int c8 = lane & 15;
  const uint32_t hw_mask = half_w ? 0xffff0000u : 0x0000ffffu;
  const float4 sc0 = sSc4[c8 * 2 + 0], sc1 = sSc4[c8 * 2 + 1];
  const float sv[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};

  const int j_start = (blockIdx.y * 4 + warp) * 2 + half_w;
  const int j_stride = static_cast<int>(gridDim.y) * 8;

  for (int j = j_start; j < L; j += j_stride) {
    const int64_t r = row_i_base + j;
    const bool valid = i_ok && seq_ok(j, seq_mask);
    if (!valid) {
      *reinterpret_cast<uint4*>(dz_in + r * kCz + c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const uint4 u = *reinterpret_cast<const uint4*>(z_in + r * kCz + c8 * 8);
    float v[8] = {bf16_lo(u.x), bf16_hi(u.x), bf16_lo(u.y), bf16_hi(u.y),
                  bf16_lo(u.z), bf16_hi(u.z), bf16_lo(u.w), bf16_hi(u.w)};
    float sum = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
    float dzn[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      const float dbh = __ldg(dB_f32 + static_cast<int64_t>(h) * T + r);
      const float4 w0 = sW4[h][c8 * 2 + 0];
      const float4 w1 = sW4[h][c8 * 2 + 1];
      dzn[0] += dbh * w0.x; dzn[1] += dbh * w0.y; dzn[2] += dbh * w0.z; dzn[3] += dbh * w0.w;
      dzn[4] += dbh * w1.x; dzn[5] += dbh * w1.y; dzn[6] += dbh * w1.z; dzn[7] += dbh * w1.w;
    }
    float gs[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) gs[e] = round_bf16(dzn[e]) * sv[e];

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
      float xh = v[e] * rstd;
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
    #pragma unroll
    for (int e = 0; e < 8; ++e) out_f[e] = rstd * (gs[e] - c1 - v[e] * c2);
    if (add_dz) {
      const uint4 prev = *reinterpret_cast<const uint4*>(dz_in + r * kCz + c8 * 8);
      const uint32_t pp[4] = {prev.x, prev.y, prev.z, prev.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_f[e] += ((e & 1) == 0) ? bf16_lo(pp[e >> 1]) : bf16_hi(pp[e >> 1]);
      }
    }
    // Normal write-allocate store keeps dz_in hot in L2 for immediately following opm_bwd!
    *reinterpret_cast<uint4*>(dz_in + r * kCz + c8 * 8) = make_uint4(
        pack_bf16x2(out_f[0], out_f[1]), pack_bf16x2(out_f[2], out_f[3]),
        pack_bf16x2(out_f[4], out_f[5]), pack_bf16x2(out_f[6], out_f[7]));
  }
}

// ============================================================================
// 4. 8-Warp 2-Pass Global-Max MSARowAttention Forward (BM=16, BK=32)
//    Global cross-warp max FIRST -> exact round_bf16(expf(sc - m_tot))!
// ============================================================================

template <int TPW>
__global__ void __launch_bounds__(256, 2) msa_row_attn_gate_fwd_splitk_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    const __nv_bfloat16* __restrict__ pair_bias,
    __nv_bfloat16* __restrict__ O_gated,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L) {
  __shared__ uint4 sK[8][32 * 4];    // 16 KiB (reused as sRed[8][16][16] = 8 KiB after Pass 1/2!)
  __shared__ uint4 sV[8][32 * 4];    // 16 KiB
  __shared__ float sMax[8][16];      // 512 B
  __shared__ float sLsum[8][16];     // 512 B (total 33 KiB static SMEM!)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // 0..7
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

  int n_phys = 0, n_live = 0;
  count_row_keys(s, L, lane, seq_mask, msa_mask, &n_phys, &n_live);
  const bool all_log_masked = (n_phys > 0) && (n_live == 0);

  const int r_lo = q_blk + g;
  const int r_hi = r_lo + 8;
  const bool lo_ok = (r_lo < L) && seq_ok(r_lo, seq_mask);
  const bool hi_ok = (r_hi < L) && seq_ok(r_hi, seq_mask);
  const bool lo_msa = lo_ok && msa_ok(s, r_lo, L, msa_mask);
  const bool hi_msa = hi_ok && msa_ok(s, r_hi, L, msa_mask);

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
        if (!seq_ok(kj, seq_mask)) continue;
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

  // Load shared Q[16, 32] into sK[0] (sanitizing nonfinite logically masked queries!).
  if (tid < 16 * 4) {
    const int r = tid >> 2;
    const int c8 = tid & 3;
    const int qi = q_blk + r;
    const bool ok = (qi < L) && seq_ok(qi, seq_mask);
    uint4 qv = ok ? *reinterpret_cast<const uint4*>(
                        Q + (s_row_base + qi) * kCm + hd_off + c8 * 8)
                  : make_uint4(0u, 0u, 0u, 0u);
    if (ok && !msa_ok(s, qi, L, msa_mask)) qv = sanitize_u4_bf16(qv);
    sK[0][swz<4>(r, c8)] = qv;
  }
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

  const __nv_bfloat16* pb_lo = pair_bias + static_cast<int64_t>(h) * T + static_cast<int64_t>(lo_ok ? r_lo : 0) * L;
  const __nv_bfloat16* pb_hi = pair_bias + static_cast<int64_t>(h) * T + static_cast<int64_t>(hi_ok ? r_hi : 0) * L;

  // Pass 1: Compute scores & warp-local max across ALL key tiles before rounding expf!
  float sc[TPW > 0 ? TPW : 1][4][4];
  float mw_lo = -INFINITY, mw_hi = -INFINITY;

  if constexpr (TPW > 0) {
    #pragma unroll
    for (int ti = 0; ti < TPW; ++ti) {
      const int k0 = (ti * 8 + warp_id) * 32;
      if (k0 < L) {
        #pragma unroll
        for (int idx = lane; idx < 32 * 4; idx += 32) {
          const int r = idx >> 2;
          const int c8 = idx & 3;
          const int kj = k0 + r;
          const bool l_ok = (kj < L) && seq_ok(kj, seq_mask) && msa_ok(s, kj, L, msa_mask);
          const int64_t off = (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8;
          cp_async_16b_z(smem_u32(&sK[warp_id][swz<4>(r, c8)]), K + off, l_ok);
          if constexpr (TPW == 1) {
            cp_async_16b_z(smem_u32(&sV[warp_id][swz<4>(r, c8)]), V + off, l_ok);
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
          const int kg0 = k0 + j * 8 + 2 * t;
          const int kg1 = kg0 + 1;
          const bool p0 = (kg0 < L) && seq_ok(kg0, seq_mask);
          const bool p1 = (kg1 < L) && seq_ok(kg1, seq_mask);
          const float mb0 = (p0 && msa_ok(s, kg0, L, msa_mask)) ? 0.0f : kMaskBias;
          const float mb1 = (p1 && msa_ok(s, kg1, L, msa_mask)) ? 0.0f : kMaskBias;
          float s0 = p0 ? fminf(fmaxf(sc[ti][j][0] * kAttnScale + (lo_ok ? bf16_to_f32(__ldg(pb_lo + kg0)) : 0.0f) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
          float s1 = p1 ? fminf(fmaxf(sc[ti][j][1] * kAttnScale + (lo_ok ? bf16_to_f32(__ldg(pb_lo + kg1)) : 0.0f) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
          float s2 = p0 ? fminf(fmaxf(sc[ti][j][2] * kAttnScale + (hi_ok ? bf16_to_f32(__ldg(pb_hi + kg0)) : 0.0f) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
          float s3 = p1 ? fminf(fmaxf(sc[ti][j][3] * kAttnScale + (hi_ok ? bf16_to_f32(__ldg(pb_hi + kg1)) : 0.0f) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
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
      #pragma unroll
      for (int idx = lane; idx < 32 * 4; idx += 32) {
        const int r = idx >> 2;
        const int c8 = idx & 3;
        const int kj = k0 + r;
        const bool l_ok = (kj < L) && seq_ok(kj, seq_mask) && msa_ok(s, kj, L, msa_mask);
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
        const int kg0 = k0 + j * 8 + 2 * t;
        const int kg1 = kg0 + 1;
        const bool p0 = (kg0 < L) && seq_ok(kg0, seq_mask);
        const bool p1 = (kg1 < L) && seq_ok(kg1, seq_mask);
        const float mb0 = (p0 && msa_ok(s, kg0, L, msa_mask)) ? 0.0f : kMaskBias;
        const float mb1 = (p1 && msa_ok(s, kg1, L, msa_mask)) ? 0.0f : kMaskBias;
        float s0 = p0 ? fminf(fmaxf(acc_s[j][0] * kAttnScale + (lo_ok ? bf16_to_f32(__ldg(pb_lo + kg0)) : 0.0f) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        float s1 = p1 ? fminf(fmaxf(acc_s[j][1] * kAttnScale + (lo_ok ? bf16_to_f32(__ldg(pb_lo + kg1)) : 0.0f) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        float s2 = p0 ? fminf(fmaxf(acc_s[j][2] * kAttnScale + (hi_ok ? bf16_to_f32(__ldg(pb_hi + kg0)) : 0.0f) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        float s3 = p1 ? fminf(fmaxf(acc_s[j][3] * kAttnScale + (hi_ok ? bf16_to_f32(__ldg(pb_hi + kg1)) : 0.0f) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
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

  // Pass 2: EXACT round_bf16(expf(s - m_global)) matching backward bit-for-bit!
  float acc_o[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  float l_lo = 0.0f, l_hi = 0.0f;

  if constexpr (TPW > 0) {
    #pragma unroll
    for (int ti = 0; ti < TPW; ++ti) {
      const int k0 = (ti * 8 + warp_id) * 32;
      if (k0 < L) {
        if constexpr (TPW > 1) {
          #pragma unroll
          for (int idx = lane; idx < 32 * 4; idx += 32) {
            const int r = idx >> 2;
            const int c8 = idx & 3;
            const int kj = k0 + r;
            const bool l_ok = (kj < L) && seq_ok(kj, seq_mask) && msa_ok(s, kj, L, msa_mask);
            cp_async_16b_z(smem_u32(&sV[warp_id][swz<4>(r, c8)]),
                           V + (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8, l_ok);
          }
          cp_async_commit();
          cp_async_wait<0>();
          __syncwarp();
        }
        uint32_t p_frag[2][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kg0 = k0 + j * 8 + 2 * t;
          const int kg1 = kg0 + 1;
          const bool p0_ok = (kg0 < L) && seq_ok(kg0, seq_mask);
          const bool p1_ok = (kg1 < L) && seq_ok(kg1, seq_mask);
          const float p0 = (lo_ok && p0_ok && mt_lo > -INFINITY) ? round_bf16(expf(sc[ti][j][0] - mt_lo)) : 0.0f;
          const float p1 = (lo_ok && p1_ok && mt_lo > -INFINITY) ? round_bf16(expf(sc[ti][j][1] - mt_lo)) : 0.0f;
          const float p2 = (hi_ok && p0_ok && mt_hi > -INFINITY) ? round_bf16(expf(sc[ti][j][2] - mt_hi)) : 0.0f;
          const float p3 = (hi_ok && p1_ok && mt_hi > -INFINITY) ? round_bf16(expf(sc[ti][j][3] - mt_hi)) : 0.0f;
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
  } else {
    for (int k0 = warp_id * 32; k0 < L; k0 += 256) {
      #pragma unroll
      for (int idx = lane; idx < 32 * 4; idx += 32) {
        const int r = idx >> 2;
        const int c8 = idx & 3;
        const int kj = k0 + r;
        const bool l_ok = (kj < L) && seq_ok(kj, seq_mask) && msa_ok(s, kj, L, msa_mask);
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
        const int kg0 = k0 + j * 8 + 2 * t;
        const int kg1 = kg0 + 1;
        const bool p0_ok = (kg0 < L) && seq_ok(kg0, seq_mask);
        const bool p1_ok = (kg1 < L) && seq_ok(kg1, seq_mask);
        const float mb0 = (p0_ok && msa_ok(s, kg0, L, msa_mask)) ? 0.0f : kMaskBias;
        const float mb1 = (p1_ok && msa_ok(s, kg1, L, msa_mask)) ? 0.0f : kMaskBias;
        float s0 = p0_ok ? fminf(fmaxf(acc_s[j][0] * kAttnScale + (lo_ok ? bf16_to_f32(__ldg(pb_lo + kg0)) : 0.0f) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        float s1 = p1_ok ? fminf(fmaxf(acc_s[j][1] * kAttnScale + (lo_ok ? bf16_to_f32(__ldg(pb_lo + kg1)) : 0.0f) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        float s2 = p0_ok ? fminf(fmaxf(acc_s[j][2] * kAttnScale + (hi_ok ? bf16_to_f32(__ldg(pb_hi + kg0)) : 0.0f) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        float s3 = p1_ok ? fminf(fmaxf(acc_s[j][3] * kAttnScale + (hi_ok ? bf16_to_f32(__ldg(pb_hi + kg1)) : 0.0f) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        const float p0 = (lo_ok && p0_ok && mt_lo > -INFINITY) ? round_bf16(expf(s0 - mt_lo)) : 0.0f;
        const float p1 = (lo_ok && p1_ok && mt_lo > -INFINITY) ? round_bf16(expf(s1 - mt_lo)) : 0.0f;
        const float p2 = (hi_ok && p0_ok && mt_hi > -INFINITY) ? round_bf16(expf(s2 - mt_hi)) : 0.0f;
        const float p3 = (hi_ok && p1_ok && mt_hi > -INFINITY) ? round_bf16(expf(s3 - mt_hi)) : 0.0f;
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
    __syncthreads();  // Ensure all warps finished reading sK before reusing as sRed.
  }

  l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 1);
  l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 2);
  l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 1);
  l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 2);
  if (t == 0) { sLsum[warp_id][g] = l_lo; sLsum[warp_id][g + 8] = l_hi; }

  float (*sRed)[16][16] = reinterpret_cast<float (*)[16][16]>(sK);  // 8 KiB <= 16 KiB
  float lt_lo = 0.0f, lt_hi = 0.0f;
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    #pragma unroll
    for (int qh = 0; qh < 2; ++qh) {
      const int q = half * 2 + qh;
      const int d_loc = qh * 8 + 2 * t;
      sRed[warp_id][g][d_loc] = acc_o[q][0];     sRed[warp_id][g][d_loc + 1] = acc_o[q][1];
      sRed[warp_id][g + 8][d_loc] = acc_o[q][2]; sRed[warp_id][g + 8][d_loc + 1] = acc_o[q][3];
    }
    __syncthreads();
    if (warp_id == 0) {
      if (half == 0) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) { lt_lo += sLsum[w][g]; lt_hi += sLsum[w][g + 8]; }
      }
      const float inv_l_lo = (lo_ok && lt_lo > 0.0f) ? (1.0f / lt_lo) : 0.0f;
      const float inv_l_hi = (hi_ok && lt_hi > 0.0f) ? (1.0f / lt_hi) : 0.0f;
      #pragma unroll
      for (int qh = 0; qh < 2; ++qh) {
        const int q = half * 2 + qh;
        const int d0 = q * 8 + 2 * t;
        const int d_loc = qh * 8 + 2 * t;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          o0 += sRed[w][g][d_loc];     o1 += sRed[w][g][d_loc + 1];
          o2 += sRed[w][g + 8][d_loc]; o3 += sRed[w][g + 8][d_loc + 1];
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
    if (half == 0) __syncthreads();
  }
}

// ============================================================================
// 5. 1-Pass Fused MSARowAttention Backward (L <= 512, 8 warps, ZERO P_s/dS_s!)
//    TILES_PER_WARP = 1 (L <= 256) or 2 (256 < L <= 512):
//      - Q @ K^T, pair_bias, expf ALL execute EXACTLY ONCE!
//      - Exact V4 constant-V & nonuniform-V parity: p_frag saved as EXACT
//        round_bf16(expf(sc - m_tot)) and reused verbatim in dS!
//      - Fuses dQ, dG, dK (atomicAdd FP32), dV (atomicAdd FP32), dB (atomicAdd FP32)!
//      - Fits inside 45 KiB static SMEM (zero cudaFuncSetAttribute needed!).
// ============================================================================

template <int TPW>
__global__ void __launch_bounds__(256, 2) msa_row_attn_bwd_fused_qkv_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    const __nv_bfloat16* __restrict__ pair_bias,
    const __nv_bfloat16* __restrict__ d_ogated,
    __nv_bfloat16* __restrict__ dQ,
    __nv_bfloat16* __restrict__ dG,
    float* __restrict__ dK_f32,     // [S, L, 256] pre-zeroed!
    float* __restrict__ dV_f32,     // [S, L, 256] pre-zeroed!
    float* __restrict__ dB_f32,     // [8, L, L]   pre-zeroed!
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L) {
  // Total static SMEM: 16K + 16K + 8K + 1K + 1K + 1K = 43 KiB (< 48 KiB default!).
  __shared__ uint4 sK[8][32 * 4];    // 16 KiB (reused as sDSt[32][24] in step 5!)
  __shared__ uint4 sV[8][32 * 4];    // 16 KiB (reused as sPt[32][24] in step 5!)
  __shared__ float sRed[8][16][16];  // 8 KiB (half-D reduction for O and dQ!)
  __shared__ uint4 sQ[16 * 4];       // 1 KiB
  __shared__ uint4 sDWA[16 * 4];     // 1 KiB
  __shared__ float sMax[8][16];      // 512 B
  __shared__ float sLsum[8][16];     // 512 B
  __shared__ float sDelta[16];       // 64 B

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // 0..7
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

  int n_phys = 0, n_live = 0;
  count_row_keys(s, L, lane, seq_mask, msa_mask, &n_phys, &n_live);
  const bool all_log_masked = (n_phys > 0) && (n_live == 0);
  const bool singleton_live = (n_live == 1);

  const int r_lo = q_blk + g;
  const int r_hi = r_lo + 8;
  const bool lo_ok = (r_lo < L) && seq_ok(r_lo, seq_mask);
  const bool hi_ok = (r_hi < L) && seq_ok(r_hi, seq_mask);

  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  // Stage Q[16, 32] -> sQ (1 KiB), sanitizing nonfinite logically masked queries!
  const bool lo_msa = lo_ok && msa_ok(s, r_lo, L, msa_mask);
  const bool hi_msa = hi_ok && msa_ok(s, r_hi, L, msa_mask);
  if (tid < 16 * 4) {
    const int r = tid >> 2;
    const int c8 = tid & 3;
    const int qi = q_blk + r;
    const bool ok = (qi < L) && seq_ok(qi, seq_mask);
    const int64_t off = (s_row_base + (ok ? qi : 0)) * kCm + hd_off + c8 * 8;
    uint4 qv = ok ? *reinterpret_cast<const uint4*>(Q + off) : make_uint4(0u, 0u, 0u, 0u);
    if (ok && !msa_ok(s, qi, L, msa_mask)) qv = sanitize_u4_bf16(qv);
    sQ[swz<4>(r, c8)] = qv;
  }
  __syncthreads();

  if (n_phys == 0 || all_log_masked) {
    // Explicit uniform finite-value attention (dS = 0, dQ = 0, dK = 0, dB = 0; exact dG & dV).
    if (warp_id == 0) {
      const float pu = all_log_masked ? round_bf16(1.0f / static_cast<float>(n_phys)) : 0.0f;
      float acc_u[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
      if (all_log_masked) {
        for (int kj = 0; kj < L; ++kj) {
          if (!seq_ok(kj, seq_mask)) continue;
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
      // Sum dWA across valid q rows in this tile -> atomicAdd dV_f32!
      float dwa_sum[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
        const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
        const float o0 = acc_u[q][0] * pu, o1 = acc_u[q][1] * pu;
        if (r_lo < L) {
          const int64_t off = (s_row_base + r_lo) * kCm + hd_off + d0;
          uint32_t dgo = 0u;
          if (lo_ok) {
            uint32_t dog = *reinterpret_cast<const uint32_t*>(d_ogated + off);
            uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
            if (!lo_msa) { dog = sanitize_bf16x2(dog); gv = sanitize_bf16x2(gv); }
            float gs0 = sigmoidf_fast(bf16_lo(gv) + gb0), gs1 = sigmoidf_fast(bf16_hi(gv) + gb1);
            dwa_sum[q][0] += round_bf16(bf16_lo(dog) * gs0);
            dwa_sum[q][1] += round_bf16(bf16_hi(dog) * gs1);
            dgo = pack_bf16x2(bf16_lo(dog) * round_bf16(o0 * gs0) * (1.0f - gs0),
                              bf16_hi(dog) * round_bf16(o1 * gs1) * (1.0f - gs1));
          }
          *reinterpret_cast<uint32_t*>(dG + off) = dgo;
          *reinterpret_cast<uint32_t*>(dQ + off) = 0u;
        }
        if (r_hi < L) {
          const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
          uint32_t dgo = 0u;
          if (hi_ok) {
            uint32_t dog = *reinterpret_cast<const uint32_t*>(d_ogated + off);
            uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
            if (!hi_msa) { dog = sanitize_bf16x2(dog); gv = sanitize_bf16x2(gv); }
            float gs0 = sigmoidf_fast(bf16_lo(gv) + gb0), gs1 = sigmoidf_fast(bf16_hi(gv) + gb1);
            dwa_sum[q][0] += round_bf16(bf16_lo(dog) * gs0);
            dwa_sum[q][1] += round_bf16(bf16_hi(dog) * gs1);
            dgo = pack_bf16x2(bf16_lo(dog) * round_bf16(o0 * gs0) * (1.0f - gs0),
                              bf16_hi(dog) * round_bf16(o1 * gs1) * (1.0f - gs1));
          }
          *reinterpret_cast<uint32_t*>(dG + off) = dgo;
          *reinterpret_cast<uint32_t*>(dQ + off) = 0u;
        }
        dwa_sum[q][0] += __shfl_xor_sync(0xffffffffu, dwa_sum[q][0], 4);
        dwa_sum[q][0] += __shfl_xor_sync(0xffffffffu, dwa_sum[q][0], 8);
        dwa_sum[q][0] += __shfl_xor_sync(0xffffffffu, dwa_sum[q][0], 16);
        dwa_sum[q][1] += __shfl_xor_sync(0xffffffffu, dwa_sum[q][1], 4);
        dwa_sum[q][1] += __shfl_xor_sync(0xffffffffu, dwa_sum[q][1], 8);
        dwa_sum[q][1] += __shfl_xor_sync(0xffffffffu, dwa_sum[q][1], 16);
      }
      if (all_log_masked && g == 0) {
        // Note: all_log_masked baseline multiplies bf16 P_s (1/n_phys) * dWA -> accumulate across kj.
        for (int kj = 0; kj < L; ++kj) {
          if (!seq_ok(kj, seq_mask)) continue;
          const int64_t off = (s_row_base + kj) * kCm + hd_off;
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int d0 = q * 8 + 2 * t;
            atomicAdd(dV_f32 + off + d0, dwa_sum[q][0] * pu);
            atomicAdd(dV_f32 + off + d0 + 1, dwa_sum[q][1] * pu);
          }
        }
      }
    }
    return;
  }

  uint32_t q_frag[2][4];
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    ldmatrix_x4(q_frag[kk], smem_u32(&sQ[swz<4>(lm_r, kk * 2 + lm_c8)]));
  }

  const __nv_bfloat16* pb_lo = pair_bias + static_cast<int64_t>(h) * T + static_cast<int64_t>(lo_ok ? r_lo : 0) * L;
  const __nv_bfloat16* pb_hi = pair_bias + static_cast<int64_t>(h) * T + static_cast<int64_t>(hi_ok ? r_hi : 0) * L;

  // Step 1: Compute Q @ K^T + pair_bias + mask + clip ONCE per tile!
  float sc[TPW][4][4];
  uint32_t unclip_mask[TPW];
  float mw_lo = -INFINITY, mw_hi = -INFINITY;

  #pragma unroll
  for (int ti = 0; ti < TPW; ++ti) {
    const int k0 = (ti * 8 + warp_id) * 32;
    unclip_mask[ti] = 0u;
    if (k0 < L) {
      #pragma unroll
      for (int idx = lane; idx < 32 * 4; idx += 32) {
        const int r = idx >> 2;
        const int c8 = idx & 3;
        const int kj = k0 + r;
        const bool l_ok = (kj < L) && seq_ok(kj, seq_mask) && msa_ok(s, kj, L, msa_mask);
        cp_async_16b_z(smem_u32(&sK[warp_id][swz<4>(r, c8)]),
                       K + (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8, l_ok);
        if constexpr (TPW == 1) {
          cp_async_16b_z(smem_u32(&sV[warp_id][swz<4>(r, c8)]),
                         V + (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8, l_ok);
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
        const int kg0 = k0 + j * 8 + 2 * t;
        const int kg1 = kg0 + 1;
        const bool p0 = (kg0 < L) && seq_ok(kg0, seq_mask);
        const bool p1 = (kg1 < L) && seq_ok(kg1, seq_mask);
        const float mb0 = (p0 && msa_ok(s, kg0, L, msa_mask)) ? 0.0f : kMaskBias;
        const float mb1 = (p1 && msa_ok(s, kg1, L, msa_mask)) ? 0.0f : kMaskBias;
        float r0 = sc[ti][j][0] * kAttnScale + (lo_ok && p0 ? bf16_to_f32(__ldg(pb_lo + kg0)) : 0.0f) + mb0;
        float r1 = sc[ti][j][1] * kAttnScale + (lo_ok && p1 ? bf16_to_f32(__ldg(pb_lo + kg1)) : 0.0f) + mb1;
        float r2 = sc[ti][j][2] * kAttnScale + (hi_ok && p0 ? bf16_to_f32(__ldg(pb_hi + kg0)) : 0.0f) + mb0;
        float r3 = sc[ti][j][3] * kAttnScale + (hi_ok && p1 ? bf16_to_f32(__ldg(pb_hi + kg1)) : 0.0f) + mb1;
        if (p0 && r0 >= -kLogitClip && r0 <= kLogitClip) unclip_mask[ti] |= (1u << (j * 4 + 0));
        if (p1 && r1 >= -kLogitClip && r1 <= kLogitClip) unclip_mask[ti] |= (1u << (j * 4 + 1));
        if (p0 && r2 >= -kLogitClip && r2 <= kLogitClip) unclip_mask[ti] |= (1u << (j * 4 + 2));
        if (p1 && r3 >= -kLogitClip && r3 <= kLogitClip) unclip_mask[ti] |= (1u << (j * 4 + 3));
        sc[ti][j][0] = p0 ? fminf(fmaxf(r0, -kLogitClip), kLogitClip) : -INFINITY;
        sc[ti][j][1] = p1 ? fminf(fmaxf(r1, -kLogitClip), kLogitClip) : -INFINITY;
        sc[ti][j][2] = p0 ? fminf(fmaxf(r2, -kLogitClip), kLogitClip) : -INFINITY;
        sc[ti][j][3] = p1 ? fminf(fmaxf(r3, -kLogitClip), kLogitClip) : -INFINITY;
        mw_lo = fmaxf(mw_lo, fmaxf(sc[ti][j][0], sc[ti][j][1]));
        mw_hi = fmaxf(mw_hi, fmaxf(sc[ti][j][2], sc[ti][j][3]));
      }
      __syncwarp();
    } else {
      #pragma unroll
      for (int q = 0; q < 4; ++q) sc[ti][q][0] = sc[ti][q][1] = sc[ti][q][2] = sc[ti][q][3] = -INFINITY;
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

  // Step 2: EXACT round_bf16(expf(sc - m_tot)) ONCE -> save p_frag + accumulate O = P @ V!
  uint32_t p_frag[TPW][2][4];
  float l_lo = 0.0f, l_hi = 0.0f;
  float acc_o[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

  #pragma unroll
  for (int ti = 0; ti < TPW; ++ti) {
    const int k0 = (ti * 8 + warp_id) * 32;
    if (k0 < L) {
      if constexpr (TPW > 1) {
        #pragma unroll
        for (int idx = lane; idx < 32 * 4; idx += 32) {
          const int r = idx >> 2;
          const int c8 = idx & 3;
          const int kj = k0 + r;
          const bool l_ok = (kj < L) && seq_ok(kj, seq_mask) && msa_ok(s, kj, L, msa_mask);
          cp_async_16b_z(smem_u32(&sV[warp_id][swz<4>(r, c8)]),
                         V + (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8, l_ok);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncwarp();
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kg0 = k0 + j * 8 + 2 * t;
        const int kg1 = kg0 + 1;
        const bool p0_ok = (kg0 < L) && seq_ok(kg0, seq_mask);
        const bool p1_ok = (kg1 < L) && seq_ok(kg1, seq_mask);
        const float pl0 = (lo_ok && p0_ok && m_lo > -INFINITY) ? round_bf16(expf(sc[ti][j][0] - m_lo)) : 0.0f;
        const float pl1 = (lo_ok && p1_ok && m_lo > -INFINITY) ? round_bf16(expf(sc[ti][j][1] - m_lo)) : 0.0f;
        const float ph0 = (hi_ok && p0_ok && m_hi > -INFINITY) ? round_bf16(expf(sc[ti][j][2] - m_hi)) : 0.0f;
        const float ph1 = (hi_ok && p1_ok && m_hi > -INFINITY) ? round_bf16(expf(sc[ti][j][3] - m_hi)) : 0.0f;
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
  l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 1);
  l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 2);
  l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 1);
  l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 2);
  if (t == 0) { sLsum[warp_id][g] = l_lo; sLsum[warp_id][g + 8] = l_hi; }

  // Half-D reduction of acc_o across 8 warps inside 8 KiB sRed!
  float l_tot_lo = 0.0f, l_tot_hi = 0.0f;
  float o_lo[4][2], o_hi[4][2];
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    #pragma unroll
    for (int qh = 0; qh < 2; ++qh) {
      const int q = half * 2 + qh;
      const int d_loc = qh * 8 + 2 * t;
      sRed[warp_id][g][d_loc] = acc_o[q][0];     sRed[warp_id][g][d_loc + 1] = acc_o[q][1];
      sRed[warp_id][g + 8][d_loc] = acc_o[q][2]; sRed[warp_id][g + 8][d_loc + 1] = acc_o[q][3];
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
          s0 += sRed[w][g][d_loc];     s1 += sRed[w][g][d_loc + 1];
          s2 += sRed[w][g + 8][d_loc]; s3 += sRed[w][g + 8][d_loc + 1];
        }
        o_lo[q][0] = s0 * il_lo; o_lo[q][1] = s1 * il_lo;
        o_hi[q][0] = s2 * il_hi; o_hi[q][1] = s3 * il_hi;
      }
    }
    __syncthreads();
  }

  // Step 3: Warp 0 computes dG, sDWA[16, 32], and exact delta = sum_d (dWA * O)!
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
        uint32_t dgo = 0u;
        if (lo_ok) {
          uint32_t dog = *reinterpret_cast<const uint32_t*>(d_ogated + off);
          uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
          if (!lo_msa) { dog = sanitize_bf16x2(dog); gv = sanitize_bf16x2(gv); }
          float gs0 = sigmoidf_fast(bf16_lo(gv) + gb0), gs1 = sigmoidf_fast(bf16_hi(gv) + gb1);
          w0 = round_bf16(bf16_lo(dog) * gs0); w1 = round_bf16(bf16_hi(dog) * gs1);
          d_lo += w0 * o_lo[q][0] + w1 * o_lo[q][1];
          dgo = pack_bf16x2(bf16_lo(dog) * round_bf16(o_lo[q][0] * gs0) * (1.0f - gs0),
                            bf16_hi(dog) * round_bf16(o_lo[q][1] * gs1) * (1.0f - gs1));
        }
        *reinterpret_cast<uint32_t*>(dG + off) = dgo;
      }
      if (r_hi < L) {
        const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
        uint32_t dgo = 0u;
        if (hi_ok) {
          uint32_t dog = *reinterpret_cast<const uint32_t*>(d_ogated + off);
          uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
          if (!hi_msa) { dog = sanitize_bf16x2(dog); gv = sanitize_bf16x2(gv); }
          float gs0 = sigmoidf_fast(bf16_lo(gv) + gb0), gs1 = sigmoidf_fast(bf16_hi(gv) + gb1);
          w2 = round_bf16(bf16_lo(dog) * gs0); w3 = round_bf16(bf16_hi(dog) * gs1);
          d_hi += w2 * o_hi[q][0] + w3 * o_hi[q][1];
          dgo = pack_bf16x2(bf16_lo(dog) * round_bf16(o_hi[q][0] * gs0) * (1.0f - gs0),
                            bf16_hi(dog) * round_bf16(o_hi[q][1] * gs1) * (1.0f - gs1));
        }
        *reinterpret_cast<uint32_t*>(dG + off) = dgo;
      }
      const int c8 = d0 >> 3;
      sDWA_u32[(swz<4>(g, c8) << 2) + t] = pack_bf16x2(w0, w1);
      sDWA_u32[(swz<4>(g + 8, c8) << 2) + t] = pack_bf16x2(w2, w3);
    }
    d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 1);
    d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 2);
    d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 1);
    d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 2);
    if (t == 0) { sDelta[g] = d_lo; sDelta[g + 8] = d_hi; }
  }
  __syncthreads();

  const float inv_l_lo = (lo_ok && l_tot_lo > 0.0f) ? (1.0f / l_tot_lo) : 0.0f;
  const float inv_l_hi = (hi_ok && l_tot_hi > 0.0f) ? (1.0f / l_tot_hi) : 0.0f;
  const float delta_lo = sDelta[g];
  const float delta_hi = sDelta[g + 8];
  uint32_t dwa_frag[2][4];
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    ldmatrix_x4(dwa_frag[kk], smem_u32(&sDWA[swz<4>(lm_r, kk * 2 + lm_c8)]));
  }

  // Step 4: dP = dWA @ V^T -> exact dS = (p_exact * inv_l) * (dP - delta) -> dB, dQ, dK, dV!
  float acc_dq[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  __nv_bfloat16* sDSt = reinterpret_cast<__nv_bfloat16*>(sK[warp_id]);  // [32][24] <= 2048 B
  __nv_bfloat16* sPt  = reinterpret_cast<__nv_bfloat16*>(sV[warp_id]);  // [32][24] <= 2048 B

  #pragma unroll
  for (int ti = 0; ti < TPW; ++ti) {
    const int k0 = (ti * 8 + warp_id) * 32;
    if (k0 < L) {
      if constexpr (TPW > 1) {
        #pragma unroll
        for (int idx = lane; idx < 32 * 4; idx += 32) {
          const int r = idx >> 2;
          const int c8 = idx & 3;
          const int kj = k0 + r;
          const bool l_ok = (kj < L) && seq_ok(kj, seq_mask) && msa_ok(s, kj, L, msa_mask);
          cp_async_16b_z(smem_u32(&sK[warp_id][swz<4>(r, c8)]),
                         K + (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8, l_ok);
          if (!singleton_live) {
            cp_async_16b_z(smem_u32(&sV[warp_id][swz<4>(r, c8)]),
                           V + (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8, l_ok);
          }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncwarp();
      }

      float acc_dp[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
      if (!singleton_live) {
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
      }

      uint32_t ds_frag[2][4];
      float p_norm_saved[4][4];
      float ds_saved[4][4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kt = j >> 1;
        const uint32_t u_lo = ((j & 1) == 0) ? p_frag[ti][kt][0] : p_frag[ti][kt][2];
        const uint32_t u_hi = ((j & 1) == 0) ? p_frag[ti][kt][1] : p_frag[ti][kt][3];
        const float pl0 = bf16_lo(u_lo) * inv_l_lo;
        const float pl1 = bf16_hi(u_lo) * inv_l_lo;
        const float ph0 = bf16_lo(u_hi) * inv_l_hi;
        const float ph1 = bf16_hi(u_hi) * inv_l_hi;
        p_norm_saved[j][0] = pl0; p_norm_saved[j][1] = pl1;
        p_norm_saved[j][2] = ph0; p_norm_saved[j][3] = ph1;

        const bool uc0 = ((unclip_mask[ti] >> (j * 4 + 0)) & 1u) != 0u;
        const bool uc1 = ((unclip_mask[ti] >> (j * 4 + 1)) & 1u) != 0u;
        const bool uc2 = ((unclip_mask[ti] >> (j * 4 + 2)) & 1u) != 0u;
        const bool uc3 = ((unclip_mask[ti] >> (j * 4 + 3)) & 1u) != 0u;
        const float ds0 = (!singleton_live && lo_ok && uc0) ? (pl0 * (acc_dp[j][0] - delta_lo)) : 0.0f;
        const float ds1 = (!singleton_live && lo_ok && uc1) ? (pl1 * (acc_dp[j][1] - delta_lo)) : 0.0f;
        const float ds2 = (!singleton_live && hi_ok && uc2) ? (ph0 * (acc_dp[j][2] - delta_hi)) : 0.0f;
        const float ds3 = (!singleton_live && hi_ok && uc3) ? (ph1 * (acc_dp[j][3] - delta_hi)) : 0.0f;
        ds_saved[j][0] = ds0; ds_saved[j][1] = ds1;
        ds_saved[j][2] = ds2; ds_saved[j][3] = ds3;

        const int kg0 = k0 + j * 8 + 2 * t;
        const int kg1 = kg0 + 1;
        if (!singleton_live) {
          if (lo_ok && kg0 < L) {
            if (ds0 != 0.0f) atomicAdd(dB_f32 + static_cast<int64_t>(h) * T + static_cast<int64_t>(r_lo) * L + kg0, ds0);
            if (kg1 < L && ds1 != 0.0f) atomicAdd(dB_f32 + static_cast<int64_t>(h) * T + static_cast<int64_t>(r_lo) * L + kg1, ds1);
          }
          if (hi_ok && kg0 < L) {
            if (ds2 != 0.0f) atomicAdd(dB_f32 + static_cast<int64_t>(h) * T + static_cast<int64_t>(r_hi) * L + kg0, ds2);
            if (kg1 < L && ds3 != 0.0f) atomicAdd(dB_f32 + static_cast<int64_t>(h) * T + static_cast<int64_t>(r_hi) * L + kg1, ds3);
          }
          if ((j & 1) == 0) {
            ds_frag[kt][0] = pack_bf16x2(ds0, ds1);
            ds_frag[kt][1] = pack_bf16x2(ds2, ds3);
          } else {
            ds_frag[kt][2] = pack_bf16x2(ds0, ds1);
            ds_frag[kt][3] = pack_bf16x2(ds2, ds3);
          }
        }
      }

      if (!singleton_live) {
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
      }
      __syncwarp();

      // Step 5: Reuse dead sK[w]/sV[w] as sDSt[32][24]/sPt[32][24] -> dK = scale*dS^T@Q, dV = P^T@dWA!
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kl0 = j * 8 + 2 * t;
        const int kl1 = kl0 + 1;
        sDSt[kl0 * 24 + g]     = f32_to_bf16(ds_saved[j][0]);
        sDSt[kl1 * 24 + g]     = f32_to_bf16(ds_saved[j][1]);
        sDSt[kl0 * 24 + g + 8] = f32_to_bf16(ds_saved[j][2]);
        sDSt[kl1 * 24 + g + 8] = f32_to_bf16(ds_saved[j][3]);
        sPt[kl0 * 24 + g]      = f32_to_bf16(p_norm_saved[j][0]);
        sPt[kl1 * 24 + g]      = f32_to_bf16(p_norm_saved[j][1]);
        sPt[kl0 * 24 + g + 8]  = f32_to_bf16(p_norm_saved[j][2]);
        sPt[kl1 * 24 + g + 8]  = f32_to_bf16(p_norm_saved[j][3]);
      }
      __syncwarp();

      #pragma unroll
      for (int m16 = 0; m16 < 2; ++m16) {
        const int r0_k = m16 * 16 + g;
        const int r1_k = r0_k + 8;
        const int c0 = 2 * t;
        uint32_t af_ds[4] = {
            pack_bf16x2(bf16_to_f32(sDSt[r0_k * 24 + c0]),     bf16_to_f32(sDSt[r0_k * 24 + c0 + 1])),
            pack_bf16x2(bf16_to_f32(sDSt[r1_k * 24 + c0]),     bf16_to_f32(sDSt[r1_k * 24 + c0 + 1])),
            pack_bf16x2(bf16_to_f32(sDSt[r0_k * 24 + c0 + 8]), bf16_to_f32(sDSt[r0_k * 24 + c0 + 9])),
            pack_bf16x2(bf16_to_f32(sDSt[r1_k * 24 + c0 + 8]), bf16_to_f32(sDSt[r1_k * 24 + c0 + 9]))};
        uint32_t af_p[4] = {
            pack_bf16x2(bf16_to_f32(sPt[r0_k * 24 + c0]),     bf16_to_f32(sPt[r0_k * 24 + c0 + 1])),
            pack_bf16x2(bf16_to_f32(sPt[r1_k * 24 + c0]),     bf16_to_f32(sPt[r1_k * 24 + c0 + 1])),
            pack_bf16x2(bf16_to_f32(sPt[r0_k * 24 + c0 + 8]), bf16_to_f32(sPt[r0_k * 24 + c0 + 9])),
            pack_bf16x2(bf16_to_f32(sPt[r1_k * 24 + c0 + 8]), bf16_to_f32(sPt[r1_k * 24 + c0 + 9]))};
        float adk[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        float adv[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bq[4], bd[4];
          ldmatrix_x4_trans(bq, smem_u32(&sQ[swz<4>(lm_r, np * 2 + lm_c8)]));
          ldmatrix_x4_trans(bd, smem_u32(&sDWA[swz<4>(lm_r, np * 2 + lm_c8)]));
          uint32_t bq0[2] = {bq[0], bq[1]}, bq1[2] = {bq[2], bq[3]};
          uint32_t bd0[2] = {bd[0], bd[1]}, bd1[2] = {bd[2], bd[3]};
          if (!singleton_live) {
            mma_m16n8k16_bf16(adk[np * 2 + 0], af_ds, bq0, adk[np * 2 + 0]);
            mma_m16n8k16_bf16(adk[np * 2 + 1], af_ds, bq1, adk[np * 2 + 1]);
          }
          mma_m16n8k16_bf16(adv[np * 2 + 0], af_p, bd0, adv[np * 2 + 0]);
          mma_m16n8k16_bf16(adv[np * 2 + 1], af_p, bd1, adv[np * 2 + 1]);
        }
        const int kj0 = k0 + r0_k;
        const int kj1 = k0 + r1_k;
        const bool k0_ok = (kj0 < L) && seq_ok(kj0, seq_mask);
        const bool k1_ok = (kj1 < L) && seq_ok(kj1, seq_mask);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int d0 = q * 8 + 2 * t;
          if (k0_ok) {
            const int64_t off = (s_row_base + kj0) * kCm + hd_off + d0;
            if (!singleton_live) {
              atomicAdd(dK_f32 + off, adk[q][0] * kAttnScale);
              atomicAdd(dK_f32 + off + 1, adk[q][1] * kAttnScale);
            }
            atomicAdd(dV_f32 + off, adv[q][0]);
            atomicAdd(dV_f32 + off + 1, adv[q][1]);
          }
          if (k1_ok) {
            const int64_t off = (s_row_base + kj1) * kCm + hd_off + d0;
            if (!singleton_live) {
              atomicAdd(dK_f32 + off, adk[q][2] * kAttnScale);
              atomicAdd(dK_f32 + off + 1, adk[q][3] * kAttnScale);
            }
            atomicAdd(dV_f32 + off, adv[q][2]);
            atomicAdd(dV_f32 + off + 1, adv[q][3]);
          }
        }
      }
      __syncwarp();
    }
  }

  // Step 6: Reduce dQ across 8 warps via sRed (8 KiB half-D) -> BF16 dQ!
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
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    #pragma unroll
    for (int qh = 0; qh < 2; ++qh) {
      const int q = half * 2 + qh;
      const int d_loc = qh * 8 + 2 * t;
      sRed[warp_id][g][d_loc] = acc_dq[q][0];     sRed[warp_id][g][d_loc + 1] = acc_dq[q][1];
      sRed[warp_id][g + 8][d_loc] = acc_dq[q][2]; sRed[warp_id][g + 8][d_loc + 1] = acc_dq[q][3];
    }
    __syncthreads();
    if (warp_id == 0) {
      #pragma unroll
      for (int qh = 0; qh < 2; ++qh) {
        const int q = half * 2 + qh;
        const int d0 = q * 8 + 2 * t;
        const int d_loc = qh * 8 + 2 * t;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          s0 += sRed[w][g][d_loc];     s1 += sRed[w][g][d_loc + 1];
          s2 += sRed[w][g + 8][d_loc]; s3 += sRed[w][g + 8][d_loc + 1];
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
    __syncthreads();
  }
}

__global__ void cast_dkv_f32_to_bf16_kernel(
    const float* __restrict__ dK_f32,
    const float* __restrict__ dV_f32,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int64_t total_elems) {
  const int64_t i4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i4 * 4 >= total_elems) return;
  const float4 k4 = *reinterpret_cast<const float4*>(dK_f32 + i4 * 4);
  const float4 v4 = *reinterpret_cast<const float4*>(dV_f32 + i4 * 4);
  *reinterpret_cast<uint2*>(dK + i4 * 4) = make_uint2(pack_bf16x2(k4.x, k4.y), pack_bf16x2(k4.z, k4.w));
  *reinterpret_cast<uint2*>(dV + i4 * 4) = make_uint2(pack_bf16x2(v4.x, v4.y), pack_bf16x2(v4.z, v4.w));
}

// ============================================================================
// 6. Fused MSAColumnAttention S==2 (BM_i=8 -> 200 CTAs @ L=200, 0 cuBLAS!)
// ============================================================================

__global__ void __launch_bounds__(128, 3) mc2_ln_qkvg_attn_fwd_kernel(
    const __nv_bfloat16* __restrict__ m_in,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w_q,  // [4, 256, 256] contiguous!
    const float* __restrict__ gating_b,
    __nv_bfloat16* __restrict__ O_out,      // [2, L, 256]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L, float eps) {
  __shared__ uint4 sXn[16 * 32];        // [16, 256] bf16 = 8 KiB (s=0: 0..7, s=1: 8..15)
  __shared__ uint4 sW[2][4][32 * 4];    // 2-stage cp.async pipeline: 16 KiB
  __shared__ __nv_bfloat16 sQKVG[4][16][32];  // 4 KiB (28 KiB total)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // 0..3 -> Q, K, V, G!
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;

  const int i0 = blockIdx.x * 8;
  const int h = blockIdx.y;  // 0..7
  const int hd_off = h * kDh;

  // 1. Exact GUARD_NONFINITE_MASKED LayerNorm on [2, 8, 256] -> sXn[16, 256]!
  for (int r_loc = warp_id; r_loc < 16; r_loc += 4) {
    const int s = r_loc >> 3;
    const int il = r_loc & 7;
    const int ig = i0 + il;
    const bool p_ok = (ig < L) && seq_ok(ig, seq_mask);
    const bool m_ok = p_ok && msa_ok(s, ig, L, msa_mask);
    float vals[8];
    float sum = 0.0f;
    if (!p_ok) {
      #pragma unroll
      for (int e = 0; e < 8; ++e) vals[e] = 0.0f;
    } else {
      const uint4 xv = *reinterpret_cast<const uint4*>(
          m_in + (static_cast<int64_t>(s) * L + ig) * kCm + lane * 8);
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        float v = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
        vals[e] = (m_ok || isfinite(v)) ? v : 0.0f;
        sum += vals[e];
      }
    }
    const float mean = warp_sum(sum) * (1.0f / 256.0f);
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
    const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
    uint32_t out[4] = {0u, 0u, 0u, 0u};
    if (p_ok) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c = lane * 8 + q * 2;
        out[q] = pack_bf16x2(
            vals[q * 2 + 0] * rstd * __ldg(ln_scale + c) + __ldg(ln_offset + c),
            vals[q * 2 + 1] * rstd * __ldg(ln_scale + c + 1) + __ldg(ln_offset + c + 1));
      }
    }
    sXn[swz<8>(r_loc, lane & 7) + (lane >> 3) * (16 * 8)] = make_uint4(out[0], out[1], out[2], out[3]);
  }
  __syncthreads();

  // 2. Single m16n8k16 tile per warp (2x fewer regs/MMAs than BM_i=16, 2-stage cp.async!).
  const __nv_bfloat16* w_my = w_q + static_cast<int64_t>(warp_id) * kCm * kCm + hd_off;
  float acc[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  constexpr int kSteps = kCm / 32;  // 8
  auto issue_w = [&](int buf, int k0) {
    #pragma unroll
    for (int idx = lane; idx < 32 * 4; idx += 32) {
      const int kr = idx >> 2;
      const int c8 = idx & 3;
      cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<4>(kr, c8)]),
                     w_my + static_cast<int64_t>(k0 + kr) * kCm + c8 * 8, true);
    }
    cp_async_commit();
  };
  issue_w(0, 0);
  for (int st = 0; st < kSteps; ++st) {
    const int cur = st & 1;
    if (st + 1 < kSteps) {
      issue_w(cur ^ 1, (st + 1) * 32);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncwarp();
    const int k0 = st * 32;
    const int panel = k0 >> 6;
    const int kc_base = (k0 & 32) >> 3;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sXn[panel * (16 * 8) + swz<8>(lm_r, kc_base + kk * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sW[cur][warp_id][swz<4>(kk * 16 + lm_r, np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc[np * 2 + 0], af, b0, acc[np * 2 + 0]);
        mma_m16n8k16_bf16(acc[np * 2 + 1], af, b1, acc[np * 2 + 1]);
      }
    }
    __syncwarp();
  }
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = q * 8 + 2 * t;
    *reinterpret_cast<uint32_t*>(&sQKVG[warp_id][g][c]) = pack_bf16x2(acc[q][0], acc[q][1]);
    *reinterpret_cast<uint32_t*>(&sQKVG[warp_id][g + 8][c]) = pack_bf16x2(acc[q][2], acc[q][3]);
  }
  __syncthreads();

  // 3. Exact closed-form 2x2 column attention + gate (incl. 0.5 all-masked!).
  const float gb = round_bf16(__ldg(gating_b + hd_off + lane));
  for (int il = warp_id; il < 8; il += 4) {
    const int ig = i0 + il;
    if (ig >= L) continue;
    const int64_t o0 = static_cast<int64_t>(ig) * kCm + hd_off + lane;
    const int64_t o1 = static_cast<int64_t>(L + ig) * kCm + hd_off + lane;
    if (!seq_ok(ig, seq_mask)) {
      O_out[o0] = f32_to_bf16(0.0f);
      O_out[o1] = f32_to_bf16(0.0f);
      continue;
    }
    const bool m0 = msa_ok(0, ig, L, msa_mask);
    const bool m1 = msa_ok(1, ig, L, msa_mask);
    const bool both = m0 && m1;
    const bool xor_m = m0 ^ m1;
    const float kdiff = bf16_to_f32(sQKVG[1][il][lane]) - bf16_to_f32(sQKVG[1][8 + il][lane]);
    const float v0 = bf16_to_f32(sQKVG[2][il][lane]);
    const float v1 = bf16_to_f32(sQKVG[2][8 + il][lane]);
    const float sing = m0 ? v0 : v1;
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
      const float qs = bf16_to_f32(sQKVG[0][s * 8 + il][lane]) * kAttnScale;
      const float logit = fminf(fmaxf(warp_sum(qs * kdiff), -kLogitClip), kLogitClip);
      const float p0 = both ? sigmoidf_fast(logit) : 0.5f;
      const float blend = round_bf16(p0 * v0 + (1.0f - p0) * v1);
      const float wa = xor_m ? sing : blend;
      const float gv = sigmoidf_fast(bf16_to_f32(sQKVG[3][s * 8 + il][lane]) + gb);
      O_out[(s == 0) ? o0 : o1] = f32_to_bf16(wa * gv);
    }
  }
}

// Fused MC2 Phase 2: BN=32 -> grid (ceil(M/16), 8) = 200 CTAs @ S=2, L=200!
// 2-stage cp.async pipeline (12 KiB SMEM, 4 warps x 8 cols, 0 atomics).
template <bool GUARD_NONFINITE_MASKED>
__global__ void __launch_bounds__(128, 4) msa_proj256_bias_res_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, 256]
    const __nv_bfloat16* __restrict__ W,     // [256, 256]
    const float* __restrict__ bias,          // [256]
    const __nv_bfloat16* __restrict__ m_in,  // [M, 256]
    __nv_bfloat16* __restrict__ m_out,       // [M, 256]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L, int M, bool add_res) {
  __shared__ uint4 sX[2][16 * 8];  // 2 x 2 KiB = 4 KiB
  __shared__ uint4 sW[2][64 * 4];  // 2 x 4 KiB = 8 KiB (12 KiB total)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // 0..3 -> 8 cols each (32 cols/CTA)
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int wn = lane & 7;
  const int wk8 = (lane >> 3) & 1;

  const int r0 = blockIdx.x * 16;
  const int n0 = blockIdx.y * 32;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  constexpr int kSteps = kCm / 64;  // 4

  auto issue_stage = [&](int buf, int k0) {
    #pragma unroll
    for (int idx = tid; idx < 16 * 8; idx += 128) {
      const int rr = idx >> 3;
      const int c8 = idx & 7;
      const int rg = r0 + rr;
      const bool ok = (rg < M) && seq_ok(rg % L, seq_mask);
      cp_async_16b_z(smem_u32(&sX[buf][swz<8>(rr, c8)]),
                     X + static_cast<int64_t>(ok ? rg : 0) * kCm + k0 + c8 * 8, ok);
    }
    #pragma unroll
    for (int idx = tid; idx < 64 * 4; idx += 128) {
      const int kr = idx >> 2;
      const int c8 = idx & 3;
      cp_async_16b_z(smem_u32(&sW[buf][swz<4>(kr, c8)]),
                     W + static_cast<int64_t>(k0 + kr) * kCm + n0 + c8 * 8, true);
    }
    cp_async_commit();
  };

  issue_stage(0, 0);
  for (int st = 0; st < kSteps; ++st) {
    const int cur = st & 1;
    if (st + 1 < kSteps) {
      issue_stage(cur ^ 1, (st + 1) * 64);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sX[cur][swz<8>(lm_r, kk * 2 + lm_c8)]));
      uint32_t bf[2];
      // W is [64 k, 32 n]; transpose 8x16 load via ldmatrix.m8n8.x2.trans for m16n8k16 B-operand!
      uint32_t b_addr = smem_u32(&sW[cur][swz<4>(kk * 16 + (lane & 15), warp_id)]);
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                   : "=r"(bf[0]), "=r"(bf[1]) : "r"(b_addr));
      mma_m16n8k16_bf16(acc, af, bf, acc);
    }
    __syncthreads();
  }
  (void)wn; (void)wk8;

  const int c = n0 + warp_id * 8 + 2 * t;
  const float bv0 = round_bf16(__ldg(bias + c));
  const float bv1 = round_bf16(__ldg(bias + c + 1));
  #pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int rg = r0 + g + rh * 8;
    if (rg >= M) continue;
    const int s = rg / L;
    const int i = rg - s * L;
    const int64_t off = static_cast<int64_t>(rg) * kCm + c;
    if (!seq_ok(i, seq_mask)) {
      *reinterpret_cast<uint32_t*>(m_out + off) = 0u;
    } else {
      float y0 = round_bf16(round_bf16(acc[rh * 2 + 0]) + bv0);
      float y1 = round_bf16(round_bf16(acc[rh * 2 + 1]) + bv1);
      if (add_res) {
        const uint32_t rv = *reinterpret_cast<const uint32_t*>(m_in + off);
        float r0v = bf16_lo(rv), r1v = bf16_hi(rv);
        if constexpr (GUARD_NONFINITE_MASKED) {
          if (!msa_ok(s, i, L, msa_mask)) {
            if (!isfinite(r0v)) r0v = 0.0f;
            if (!isfinite(r1v)) r1v = 0.0f;
          }
        }
        y0 = r0v + y0; y1 = r1v + y1;
      }
      *reinterpret_cast<uint32_t*>(m_out + off) = pack_bf16x2(y0, y1);
    }
  }
}

// Fused MC2 Backward Phase 1: BM_i=8 -> 200 CTAs @ L=200, 2-stage cp.async, NaN-safe dm_out!
__global__ void __launch_bounds__(128, 3) mc2_bwd_fused_kernel(
    const __nv_bfloat16* __restrict__ m_in,
    const __nv_bfloat16* __restrict__ dm_out,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w_q,  // [4, 256, 256]
    const __nv_bfloat16* __restrict__ w_o,  // [256, 256]
    const float* __restrict__ gating_b,
    float* __restrict__ dmn_f32,            // [2, L, 256] pre-zeroed (or [8, 2, L, 256] when part_stride > 0)
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L, float eps, int64_t part_stride) {
  __shared__ uint4 sXn[16 * 32];        // 8 KiB
  __shared__ uint4 sW[2][4][32 * 4];    // 16 KiB (2-stage cp.async)
  __shared__ __nv_bfloat16 sQKVG[4][16][32];  // 4 KiB
  __shared__ __nv_bfloat16 sDO[16][32];       // 1 KiB (29 KiB total)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int i0 = blockIdx.x * 8;
  const int h = blockIdx.y;
  const int hd_off = h * kDh;

  // 1. Exact GUARD_NONFINITE_MASKED LayerNorm -> sXn[16, 256]!
  for (int r_loc = warp_id; r_loc < 16; r_loc += 4) {
    const int s = r_loc >> 3;
    const int il = r_loc & 7;
    const int ig = i0 + il;
    const bool p_ok = (ig < L) && seq_ok(ig, seq_mask);
    const bool m_ok = p_ok && msa_ok(s, ig, L, msa_mask);
    float vals[8];
    float sum = 0.0f;
    if (!p_ok) {
      #pragma unroll
      for (int e = 0; e < 8; ++e) vals[e] = 0.0f;
    } else {
      const uint4 xv = *reinterpret_cast<const uint4*>(
          m_in + (static_cast<int64_t>(s) * L + ig) * kCm + lane * 8);
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        float v = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
        vals[e] = (m_ok || isfinite(v)) ? v : 0.0f;
        sum += vals[e];
      }
    }
    const float mean = warp_sum(sum) * (1.0f / 256.0f);
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
    const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
    uint32_t out[4] = {0u, 0u, 0u, 0u};
    if (p_ok) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c = lane * 8 + q * 2;
        out[q] = pack_bf16x2(
            vals[q * 2 + 0] * rstd * __ldg(ln_scale + c) + __ldg(ln_offset + c),
            vals[q * 2 + 1] * rstd * __ldg(ln_scale + c + 1) + __ldg(ln_offset + c + 1));
      }
    }
    sXn[swz<8>(r_loc, lane & 7) + (lane >> 3) * (16 * 8)] = make_uint4(out[0], out[1], out[2], out[3]);
  }
  __syncthreads();

  // 2. Compute Q_h, K_h, V_h, G_h (warp 0..3, 2-stage cp.async!).
  const __nv_bfloat16* w_my = w_q + static_cast<int64_t>(warp_id) * kCm * kCm + hd_off;
  float acc[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  constexpr int kSteps = kCm / 32;  // 8
  auto issue_w = [&](int buf, int k0) {
    #pragma unroll
    for (int idx = lane; idx < 32 * 4; idx += 32) {
      const int kr = idx >> 2;
      const int c8 = idx & 3;
      cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<4>(kr, c8)]),
                     w_my + static_cast<int64_t>(k0 + kr) * kCm + c8 * 8, true);
    }
    cp_async_commit();
  };
  issue_w(0, 0);
  for (int st = 0; st < kSteps; ++st) {
    const int cur = st & 1;
    if (st + 1 < kSteps) {
      issue_w(cur ^ 1, (st + 1) * 32);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncwarp();
    const int k0 = st * 32;
    const int panel = k0 >> 6;
    const int kc_base = (k0 & 32) >> 3;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sXn[panel * (16 * 8) + swz<8>(lm_r, kc_base + kk * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sW[cur][warp_id][swz<4>(kk * 16 + lm_r, np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc[np * 2 + 0], af, b0, acc[np * 2 + 0]);
        mma_m16n8k16_bf16(acc[np * 2 + 1], af, b1, acc[np * 2 + 1]);
      }
    }
    __syncwarp();
  }
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = q * 8 + 2 * t;
    *reinterpret_cast<uint32_t*>(&sQKVG[warp_id][g][c]) = pack_bf16x2(acc[q][0], acc[q][1]);
    *reinterpret_cast<uint32_t*>(&sQKVG[warp_id][g + 8][c]) = pack_bf16x2(acc[q][2], acc[q][3]);
  }
  __syncthreads();

  // 3. Reuse sXn to load dm_out[2, 8, 256] (NaN-safe on !msa_ok!) -> dO_h = dm_out @ W_o^T.
  for (int idx = tid; idx < 16 * 32; idx += 128) {
    const int r_loc = idx >> 5;
    const int c8_all = idx & 31;
    const int s = r_loc >> 3;
    const int il = r_loc & 7;
    const int ig = i0 + il;
    const bool p_ok = (ig < L) && seq_ok(ig, seq_mask);
    uint4 dv = make_uint4(0u, 0u, 0u, 0u);
    if (p_ok) {
      dv = *reinterpret_cast<const uint4*>(
          dm_out + (static_cast<int64_t>(s) * L + ig) * kCm + c8_all * 8);
      if (!msa_ok(s, ig, L, msa_mask)) {
        dv = sanitize_u4_bf16(dv);
      }
    }
    sXn[(c8_all >> 3) * (16 * 8) + swz<8>(r_loc, c8_all & 7)] = dv;
  }
  __syncthreads();

  float d_o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  auto issue_wo = [&](int buf, int k0) {
    #pragma unroll
    for (int idx = lane; idx < 8 * 4; idx += 32) {
      const int nr = idx >> 2;
      const int k8 = idx & 3;
      cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<4>(nr, k8)]),
                     w_o + static_cast<int64_t>(hd_off + warp_id * 8 + nr) * kCm + k0 + k8 * 8, true);
    }
    cp_async_commit();
  };
  issue_wo(0, 0);
  for (int st = 0; st < kSteps; ++st) {
    const int cur = st & 1;
    if (st + 1 < kSteps) {
      issue_wo(cur ^ 1, (st + 1) * 32);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncwarp();
    const int k0 = st * 32;
    const int panel = k0 >> 6;
    const int kc_base = (k0 & 32) >> 3;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4], bf[2];
      ldmatrix_x4(af, smem_u32(&sXn[panel * (16 * 8) + swz<8>(lm_r, kc_base + kk * 2 + lm_c8)]));
      const int nr = lane & 7;
      const int k8 = (lane >> 3) & 1;
      uint32_t b_addr = smem_u32(&sW[cur][warp_id][swz<4>(nr, kk * 2 + k8)]);
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                   : "=r"(bf[0]), "=r"(bf[1]) : "r"(b_addr));
      mma_m16n8k16_bf16(d_o_acc, af, bf, d_o_acc);
    }
    __syncwarp();
  }
  {
    const int c = warp_id * 8 + 2 * t;
    *reinterpret_cast<uint32_t*>(&sDO[g][c]) = pack_bf16x2(d_o_acc[0], d_o_acc[1]);
    *reinterpret_cast<uint32_t*>(&sDO[g + 8][c]) = pack_bf16x2(d_o_acc[2], d_o_acc[3]);
  }
  __syncthreads();

  // 4. Exact closed-form 2x2 attention + gate backward IN-PLACE in sQKVG!
  const float gb = round_bf16(__ldg(gating_b + hd_off + lane));
  for (int il = warp_id; il < 8; il += 4) {
    const int ig = i0 + il;
    if (ig >= L || !seq_ok(ig, seq_mask)) {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        sQKVG[p][il][lane] = f32_to_bf16(0.0f);
        sQKVG[p][8 + il][lane] = f32_to_bf16(0.0f);
      }
      continue;
    }
    const bool m0 = msa_ok(0, ig, L, msa_mask);
    const bool m1 = msa_ok(1, ig, L, msa_mask);
    const bool both = m0 && m1;
    const bool xor_m = m0 ^ m1;
    const float q0 = bf16_to_f32(sQKVG[0][il][lane]);
    const float q1 = bf16_to_f32(sQKVG[0][8 + il][lane]);
    const float kdiff = bf16_to_f32(sQKVG[1][il][lane]) - bf16_to_f32(sQKVG[1][8 + il][lane]);
    const float v0 = bf16_to_f32(sQKVG[2][il][lane]);
    const float v1 = bf16_to_f32(sQKVG[2][8 + il][lane]);
    const float g0 = bf16_to_f32(sQKVG[3][il][lane]);
    const float g1 = bf16_to_f32(sQKVG[3][8 + il][lane]);
    const float sing = m0 ? v0 : v1;
    float dk0 = 0.0f, dv0 = 0.0f, dv1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
      const float qs = ((s == 0) ? q0 : q1) * kAttnScale;
      const float d_raw = warp_sum(qs * kdiff);
      const bool unclip = (d_raw >= -kLogitClip && d_raw <= kLogitClip);
      const float logit = fminf(fmaxf(d_raw, -kLogitClip), kLogitClip);
      const float p0 = both ? sigmoidf_fast(logit) : 0.5f;
      const float blend = round_bf16(p0 * v0 + (1.0f - p0) * v1);
      const float wa = xor_m ? sing : blend;
      const float gv = sigmoidf_fast(((s == 0) ? g0 : g1) + gb);
      const float d_o = bf16_to_f32(sDO[s * 8 + il][lane]);
      const float d_wa = d_o * gv;
      sQKVG[3][s * 8 + il][lane] = f32_to_bf16(d_o * wa * gv * (1.0f - gv));
      if (xor_m) {
        if (m0) dv0 += d_wa; else dv1 += d_wa;
        sQKVG[0][s * 8 + il][lane] = f32_to_bf16(0.0f);
      } else {
        dv0 += p0 * d_wa;
        dv1 += (1.0f - p0) * d_wa;
        if (both && unclip) {
          const float dp0 = warp_sum(d_wa * (v0 - v1));
          const float dlog = dp0 * p0 * (1.0f - p0);
          sQKVG[0][s * 8 + il][lane] = f32_to_bf16(dlog * kAttnScale * kdiff);
          dk0 += dlog * qs;
        } else {
          sQKVG[0][s * 8 + il][lane] = f32_to_bf16(0.0f);
        }
      }
    }
    sQKVG[1][il][lane] = f32_to_bf16(dk0);
    sQKVG[1][8 + il][lane] = f32_to_bf16(-dk0);
    sQKVG[2][il][lane] = f32_to_bf16(dv0);
    sQKVG[2][8 + il][lane] = f32_to_bf16(dv1);
  }
  __syncthreads();

  // 5. dmn_f32 += sum_{p=0..3} dProj_p @ W_p[:, h*32:h*32+32]^T (each warp owns 64 C cols!).
  // Loop cb outer so Q/K/V/G accumulate in 8 registers and write ONCE (0 atomics when part_stride > 0!).
  const int64_t part_base = (part_stride > 0) ? (static_cast<int64_t>(h) * part_stride) : 0;
  const int rl0 = g;
  const int rl1 = g + 8;
  const int s0 = rl0 >> 3, ig0 = i0 + (rl0 & 7);
  const int s1 = rl1 >> 3, ig1 = i0 + (rl1 & 7);
  const bool ok0 = (ig0 < L) && seq_ok(ig0, seq_mask);
  const bool ok1 = (ig1 < L) && seq_ok(ig1, seq_mask);
  #pragma unroll
  for (int cb = 0; cb < 4; ++cb) {
    const int c0 = warp_id * 64 + cb * 16;
    float ao[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    auto issue_wp = [&](int buf, int p) {
      const __nv_bfloat16* wp = w_q + static_cast<int64_t>(p) * kCm * kCm + hd_off;
      #pragma unroll
      for (int idx = lane; idx < 16 * 4; idx += 32) {
        const int cr = idx >> 2;
        const int k8 = idx & 3;
        cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<4>(cr, k8)]),
                       wp + static_cast<int64_t>(c0 + cr) * kCm + k8 * 8, true);
      }
      cp_async_commit();
    };
    issue_wp(0, 0);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int cur = p & 1;
      if (p + 1 < 4) {
        issue_wp(cur ^ 1, p + 1);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp();
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4];
        ldmatrix_x4(af, smem_u32(reinterpret_cast<uint4*>(&sQKVG[p][lm_r][kk * 16 + lm_c8 * 8])));
        uint32_t bf[4];
        ldmatrix_x4(bf, smem_u32(&sW[cur][warp_id][swz<4>(bt_n, kk * 2 + bt_k8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(ao[0], af, b0, ao[0]);
        mma_m16n8k16_bf16(ao[1], af, b1, ao[1]);
      }
      __syncwarp();
    }
    #pragma unroll
    for (int np = 0; np < 2; ++np) {
      const int c = c0 + np * 8 + 2 * t;
      if (part_stride > 0) {
        if (ig0 < L) {
          *reinterpret_cast<float2*>(dmn_f32 + part_base + (static_cast<int64_t>(s0) * L + ig0) * kCm + c) =
              ok0 ? make_float2(ao[np][0], ao[np][1]) : make_float2(0.0f, 0.0f);
        }
        if (ig1 < L) {
          *reinterpret_cast<float2*>(dmn_f32 + part_base + (static_cast<int64_t>(s1) * L + ig1) * kCm + c) =
              ok1 ? make_float2(ao[np][2], ao[np][3]) : make_float2(0.0f, 0.0f);
        }
      } else {
        if (ok0) {
          float* dst = dmn_f32 + (static_cast<int64_t>(s0) * L + ig0) * kCm + c;
          atomicAdd(dst, ao[np][0]); atomicAdd(dst + 1, ao[np][1]);
        }
        if (ok1) {
          float* dst = dmn_f32 + (static_cast<int64_t>(s1) * L + ig1) * kCm + c;
          atomicAdd(dst, ao[np][2]); atomicAdd(dst + 1, ao[np][3]);
        }
      }
    }
  }
}

// ============================================================================
// 7. Fused MSATransition (256 -> 1024 -> 256) with H_split=8 (0 cuBLAS!)
//    Grid: (ceil(M/16), 8), BH=128 (4 mask words/row, zero HBM h_buf!).
// ============================================================================

template <bool SAVE_MASK>
__global__ void __launch_bounds__(128, 2) mt_fused_fwd_split_kernel(
    const __nv_bfloat16* __restrict__ m_in,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w1,  // [256, 1024]
    const float* __restrict__ b1,          // [1024]
    const __nv_bfloat16* __restrict__ w2,  // [1024, 256]
    float* __restrict__ y_f32,             // [M, 256] pre-zeroed (or [8, M, 256] when part_stride > 0)
    uint32_t* __restrict__ relu_mask_u32,  // [M, 32] or nullptr
    const uint8_t* __restrict__ seq_mask,
    int L, int M, float eps, int64_t part_stride) {
  __shared__ uint4 sXn[16 * 32];     // [16, 256] bf16 = 8 KiB
  __shared__ uint4 sW[2][4][32 * 4]; // 16 KiB (2-stage cp.async pipeline!)
  __shared__ uint4 sH[16 * 16];      // [16, 128] bf16 = 4 KiB (28 KiB total)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // 0..3 -> 32 H-cols each in GEMM1, 64 C-cols each in GEMM2
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;

  const int r0 = blockIdx.x * 16;
  const int h0 = blockIdx.y * 128;

  // 1. Exact LayerNorm on [16, 256] -> sXn!
  for (int rl = warp_id; rl < 16; rl += 4) {
    const int rg = r0 + rl;
    const bool ok = (rg < M) && seq_ok(rg % L, seq_mask);
    float vals[8];
    float sum = 0.0f;
    if (!ok) {
      #pragma unroll
      for (int e = 0; e < 8; ++e) vals[e] = 0.0f;
    } else {
      const uint4 xv = *reinterpret_cast<const uint4*>(m_in + static_cast<int64_t>(rg) * kCm + lane * 8);
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        vals[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
        sum += vals[e];
      }
    }
    const float mean = warp_sum(sum) * (1.0f / 256.0f);
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
    const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
    uint32_t out[4] = {0u, 0u, 0u, 0u};
    if (ok) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c = lane * 8 + q * 2;
        out[q] = pack_bf16x2(
            vals[q * 2 + 0] * rstd * __ldg(ln_scale + c) + __ldg(ln_offset + c),
            vals[q * 2 + 1] * rstd * __ldg(ln_scale + c + 1) + __ldg(ln_offset + c + 1));
      }
    }
    sXn[(lane >> 3) * (16 * 8) + swz<8>(rl, lane & 7)] = make_uint4(out[0], out[1], out[2], out[3]);
  }
  __syncthreads();

  // 2. GEMM1: H[16, 32] per warp = sXn[16, 256] @ W1[256, h0+w*32:+32] (2-stage cp.async)
  float acc_h[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  const int hw0 = h0 + warp_id * 32;
  constexpr int kSteps1 = kCm / 32;  // 8
  auto issue_w1 = [&](int buf, int k0) {
    #pragma unroll
    for (int idx = lane; idx < 32 * 4; idx += 32) {
      const int kr = idx >> 2;
      const int c8 = idx & 3;
      cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<4>(kr, c8)]),
                     w1 + static_cast<int64_t>(k0 + kr) * kMsaH + hw0 + c8 * 8, true);
    }
    cp_async_commit();
  };
  issue_w1(0, 0);
  for (int st = 0; st < kSteps1; ++st) {
    const int cur = st & 1;
    if (st + 1 < kSteps1) {
      issue_w1(cur ^ 1, (st + 1) * 32);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncwarp();
    const int k0 = st * 32;
    const int panel = k0 >> 6;
    const int kc_base = (k0 & 32) >> 3;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sXn[panel * (16 * 8) + swz<8>(lm_r, kc_base + kk * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sW[cur][warp_id][swz<4>(kk * 16 + lm_r, np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_h[np * 2 + 0], af, b0, acc_h[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_h[np * 2 + 1], af, b1, acc_h[np * 2 + 1]);
      }
    }
    __syncwarp();
  }

  // BF16 dot1 + b1 -> ReLU -> exact 1-bit mask + store sH[16, 128]
  uint32_t m_lo = 0u, m_hi = 0u;
  uint32_t* sH_u32 = reinterpret_cast<uint32_t*>(sH);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int h_loc = warp_id * 32 + j * 8 + 2 * t;
    const int h_glob = h0 + h_loc;
    const float bv0 = round_bf16(__ldg(b1 + h_glob));
    const float bv1 = round_bf16(__ldg(b1 + h_glob + 1));
    const float p0 = round_bf16(round_bf16(acc_h[j][0]) + bv0);
    const float p1 = round_bf16(round_bf16(acc_h[j][1]) + bv1);
    const float p2 = round_bf16(round_bf16(acc_h[j][2]) + bv0);
    const float p3 = round_bf16(round_bf16(acc_h[j][3]) + bv1);
    const uint32_t a0 = (p0 > 0.0f) ? 1u : 0u;
    const uint32_t a1 = (p1 > 0.0f) ? 1u : 0u;
    const uint32_t a2 = (p2 > 0.0f) ? 1u : 0u;
    const uint32_t a3 = (p3 > 0.0f) ? 1u : 0u;
    if constexpr (SAVE_MASK) {
      const int sh = j * 8 + 2 * t;
      m_lo |= (a0 << sh) | (a1 << (sh + 1));
      m_hi |= (a2 << sh) | (a3 << (sh + 1));
    }
    const int c8 = h_loc >> 3;
    sH_u32[(swz<16>(g, c8) << 2) + t] = pack_bf16x2(a0 ? p0 : 0.0f, a1 ? p1 : 0.0f);
    sH_u32[(swz<16>(g + 8, c8) << 2) + t] = pack_bf16x2(a2 ? p2 : 0.0f, a3 ? p3 : 0.0f);
  }
  if constexpr (SAVE_MASK) {
    m_lo |= __shfl_xor_sync(0xffffffffu, m_lo, 1);
    m_lo |= __shfl_xor_sync(0xffffffffu, m_lo, 2);
    m_hi |= __shfl_xor_sync(0xffffffffu, m_hi, 1);
    m_hi |= __shfl_xor_sync(0xffffffffu, m_hi, 2);
    if (t == 0) {
      const int w_col = hw0 >> 5;
      const int rg0 = r0 + g, rg1 = rg0 + 8;
      if (rg0 < M) relu_mask_u32[static_cast<int64_t>(rg0) * kMsaMaskWords + w_col] = seq_ok(rg0 % L, seq_mask) ? m_lo : 0u;
      if (rg1 < M) relu_mask_u32[static_cast<int64_t>(rg1) * kMsaMaskWords + w_col] = seq_ok(rg1 % L, seq_mask) ? m_hi : 0u;
    }
  }
  __syncthreads();

  // 3. GEMM2: Y_part[16, 64] per warp = sH[16, 128] @ W2[h0:h0+128, w*64:(w+1)*64] -> atomicAdd FP32!
  const int c_warp = warp_id * 64;
  constexpr int kSteps2 = 128 / 32;  // 4
  #pragma unroll
  for (int np_blk = 0; np_blk < 2; ++np_blk) {
    const int c0 = c_warp + np_blk * 32;
    float acc_y[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    auto issue_w2 = [&](int buf, int h_loc) {
      #pragma unroll
      for (int idx = lane; idx < 32 * 4; idx += 32) {
        const int hr = idx >> 2;
        const int c8 = idx & 3;
        cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<4>(hr, c8)]),
                       w2 + static_cast<int64_t>(h0 + h_loc + hr) * kCm + c0 + c8 * 8, true);
      }
      cp_async_commit();
    };
    issue_w2(0, 0);
    for (int st = 0; st < kSteps2; ++st) {
      const int cur = st & 1;
      if (st + 1 < kSteps2) {
        issue_w2(cur ^ 1, (st + 1) * 32);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp();
      const int h_loc = st * 32;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t ah[4];
        ldmatrix_x4(ah, smem_u32(&sH[swz<16>(lm_r, (h_loc >> 3) + kk * 2 + lm_c8)]));
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4_trans(bf, smem_u32(&sW[cur][warp_id][swz<4>(kk * 16 + lm_r, np * 2 + lm_c8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_y[np * 2 + 0], ah, b0, acc_y[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_y[np * 2 + 1], ah, b1, acc_y[np * 2 + 1]);
        }
      }
      __syncwarp();
    }
    const int rg0 = r0 + g, rg1 = rg0 + 8;
    const bool ok0 = (rg0 < M) && seq_ok(rg0 % L, seq_mask);
    const bool ok1 = (rg1 < M) && seq_ok(rg1 % L, seq_mask);
    const int64_t part_base = (part_stride > 0) ? (static_cast<int64_t>(blockIdx.y) * part_stride) : 0;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c = c0 + q * 8 + 2 * t;
      if (part_stride > 0) {
        if (rg0 < M) {
          *reinterpret_cast<float2*>(y_f32 + part_base + static_cast<int64_t>(rg0) * kCm + c) =
              ok0 ? make_float2(acc_y[q][0], acc_y[q][1]) : make_float2(0.0f, 0.0f);
        }
        if (rg1 < M) {
          *reinterpret_cast<float2*>(y_f32 + part_base + static_cast<int64_t>(rg1) * kCm + c) =
              ok1 ? make_float2(acc_y[q][2], acc_y[q][3]) : make_float2(0.0f, 0.0f);
        }
      } else {
        if (ok0) {
          float* d0 = y_f32 + static_cast<int64_t>(rg0) * kCm + c;
          atomicAdd(d0, acc_y[q][0]); atomicAdd(d0 + 1, acc_y[q][1]);
        }
        if (ok1) {
          float* d1 = y_f32 + static_cast<int64_t>(rg1) * kCm + c;
          atomicAdd(d1, acc_y[q][2]); atomicAdd(d1 + 1, acc_y[q][3]);
        }
      }
    }
  }
}

__global__ void mt_add_bias_res_f32_kernel(
    const __nv_bfloat16* __restrict__ m_in,
    const float* __restrict__ y_f32,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ m_out,
    const uint8_t* __restrict__ seq_mask,
    int L, int M, bool add_res, int64_t part_stride) {
  const int64_t i4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(M) * kCm;
  if (i4 * 4 >= total) return;
  const int row = static_cast<int>((i4 * 4) >> 8);
  const int c = static_cast<int>((i4 * 4) & 255);
  if (!seq_ok(row % L, seq_mask)) {
    *reinterpret_cast<uint2*>(m_out + i4 * 4) = make_uint2(0u, 0u);
    return;
  }
  float4 y4 = *reinterpret_cast<const float4*>(y_f32 + i4 * 4);
  if (part_stride > 0) {
    #pragma unroll
    for (int s = 1; s < 8; ++s) {
      const float4 p = *reinterpret_cast<const float4*>(y_f32 + static_cast<int64_t>(s) * part_stride + i4 * 4);
      y4.x += p.x; y4.y += p.y; y4.z += p.z; y4.w += p.w;
    }
  }
  const float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + c));
  float v0 = round_bf16(round_bf16(y4.x) + round_bf16(b4.x));
  float v1 = round_bf16(round_bf16(y4.y) + round_bf16(b4.y));
  float v2 = round_bf16(round_bf16(y4.z) + round_bf16(b4.z));
  float v3 = round_bf16(round_bf16(y4.w) + round_bf16(b4.w));
  if (add_res) {
    const uint2 r2 = *reinterpret_cast<const uint2*>(m_in + i4 * 4);
    v0 = bf16_lo(r2.x) + v0; v1 = bf16_hi(r2.x) + v1;
    v2 = bf16_lo(r2.y) + v2; v3 = bf16_hi(r2.y) + v3;
  }
  *reinterpret_cast<uint2*>(m_out + i4 * 4) = make_uint2(pack_bf16x2(v0, v1), pack_bf16x2(v2, v3));
}

__global__ void __launch_bounds__(128, 2) mt_fused_bwd_split_kernel(
    const __nv_bfloat16* __restrict__ dm_out,
    const __nv_bfloat16* __restrict__ w1,  // [256, 1024]
    const __nv_bfloat16* __restrict__ w2,  // [1024, 256]
    const uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ dmn_f32,           // [M, 256] pre-zeroed (or [8, M, 256] when part_stride > 0)
    const uint8_t* __restrict__ seq_mask,
    int L, int M, int64_t part_stride) {
  __shared__ uint4 sDY[16 * 32];      // [16, 256] bf16 = 8 KiB
  __shared__ uint4 sW[2][4][32 * 4];  // 16 KiB (2-stage cp.async pipeline!)
  __shared__ uint4 sDH[16 * 16];      // [16, 128] bf16 = 4 KiB (28 KiB total)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int r0 = blockIdx.x * 16;
  const int h0 = blockIdx.y * 128;

  // 1. Load dm_out[16, 256] -> sDY (4 panels of [16, 64]).
  for (int idx = tid; idx < 16 * 32; idx += 128) {
    const int rr = idx >> 5;
    const int c8_all = idx & 31;
    const int rg = r0 + rr;
    const bool ok = (rg < M) && seq_ok(rg % L, seq_mask);
    cp_async_16b_z(smem_u32(&sDY[(c8_all >> 3) * (16 * 8) + swz<8>(rr, c8_all & 7)]),
                   dm_out + static_cast<int64_t>(ok ? rg : 0) * kCm + c8_all * 8, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  // 2. GEMM2_T: dH[16, 32] per warp = sDY[16, 256] @ W2[h0+w*32:+32, 0:256]^T (2-stage cp.async)
  const int hw0 = h0 + warp_id * 32;
  float acc_dh[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  constexpr int kSteps1 = kCm / 32;  // 8
  auto issue_w2 = [&](int buf, int k0) {
    #pragma unroll
    for (int idx = lane; idx < 32 * 4; idx += 32) {
      const int hr = idx >> 2;
      const int k8 = idx & 3;
      cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<4>(hr, k8)]),
                     w2 + static_cast<int64_t>(hw0 + hr) * kCm + k0 + k8 * 8, true);
    }
    cp_async_commit();
  };
  issue_w2(0, 0);
  for (int st = 0; st < kSteps1; ++st) {
    const int cur = st & 1;
    if (st + 1 < kSteps1) {
      issue_w2(cur ^ 1, (st + 1) * 32);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncwarp();
    const int k0 = st * 32;
    const int panel = k0 >> 6;
    const int kc_base = (k0 & 32) >> 3;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sDY[panel * (16 * 8) + swz<8>(lm_r, kc_base + kk * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4(bf, smem_u32(&sW[cur][warp_id][swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_dh[np * 2 + 0], af, b0, acc_dh[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_dh[np * 2 + 1], af, b1, acc_dh[np * 2 + 1]);
      }
    }
    __syncwarp();
  }

  // Apply 1-bit ReLU mask -> sDH[16, 128]
  const int w_col = hw0 >> 5;
  const int rg0 = r0 + g, rg1 = rg0 + 8;
  const uint32_t ml = (rg0 < M && seq_ok(rg0 % L, seq_mask))
      ? __ldg(relu_mask_u32 + static_cast<int64_t>(rg0) * kMsaMaskWords + w_col) : 0u;
  const uint32_t mh = (rg1 < M && seq_ok(rg1 % L, seq_mask))
      ? __ldg(relu_mask_u32 + static_cast<int64_t>(rg1) * kMsaMaskWords + w_col) : 0u;
  uint32_t* sDH_u32 = reinterpret_cast<uint32_t*>(sDH);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int sh = j * 8 + 2 * t;
    const int h_loc = warp_id * 32 + sh;
    const int c8 = h_loc >> 3;
    sDH_u32[(swz<16>(g, c8) << 2) + t] = pack_bf16x2(
        ((ml >> sh) & 1u) ? round_bf16(acc_dh[j][0]) : 0.0f,
        ((ml >> (sh + 1)) & 1u) ? round_bf16(acc_dh[j][1]) : 0.0f);
    sDH_u32[(swz<16>(g + 8, c8) << 2) + t] = pack_bf16x2(
        ((mh >> sh) & 1u) ? round_bf16(acc_dh[j][2]) : 0.0f,
        ((mh >> (sh + 1)) & 1u) ? round_bf16(acc_dh[j][3]) : 0.0f);
  }
  __syncthreads();

  // 3. GEMM1_T: dmn_part[16, 64] per warp = sDH[16, 128] @ W1[w*64:+64, h0:h0+128]^T -> atomicAdd FP32!
  const int c_warp = warp_id * 64;
  constexpr int kSteps2 = 128 / 32;  // 4
  #pragma unroll
  for (int np_blk = 0; np_blk < 2; ++np_blk) {
    const int c0 = c_warp + np_blk * 32;
    float acc_dx[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    auto issue_w1 = [&](int buf, int h_loc) {
      #pragma unroll
      for (int idx = lane; idx < 32 * 4; idx += 32) {
        const int cr = idx >> 2;
        const int h8 = idx & 3;
        cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<4>(cr, h8)]),
                       w1 + static_cast<int64_t>(c0 + cr) * kMsaH + h0 + h_loc + h8 * 8, true);
      }
      cp_async_commit();
    };
    issue_w1(0, 0);
    for (int st = 0; st < kSteps2; ++st) {
      const int cur = st & 1;
      if (st + 1 < kSteps2) {
        issue_w1(cur ^ 1, (st + 1) * 32);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp();
      const int h_loc = st * 32;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t ah[4];
        ldmatrix_x4(ah, smem_u32(&sDH[swz<16>(lm_r, (h_loc >> 3) + kk * 2 + lm_c8)]));
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4(bf, smem_u32(&sW[cur][warp_id][swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_dx[np * 2 + 0], ah, b0, acc_dx[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_dx[np * 2 + 1], ah, b1, acc_dx[np * 2 + 1]);
        }
      }
      __syncwarp();
    }
    const bool ok0 = (rg0 < M) && seq_ok(rg0 % L, seq_mask);
    const bool ok1 = (rg1 < M) && seq_ok(rg1 % L, seq_mask);
    const int64_t part_base = (part_stride > 0) ? (static_cast<int64_t>(blockIdx.y) * part_stride) : 0;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c = c0 + q * 8 + 2 * t;
      if (part_stride > 0) {
        if (rg0 < M) {
          *reinterpret_cast<float2*>(dmn_f32 + part_base + static_cast<int64_t>(rg0) * kCm + c) =
              ok0 ? make_float2(acc_dx[q][0], acc_dx[q][1]) : make_float2(0.0f, 0.0f);
        }
        if (rg1 < M) {
          *reinterpret_cast<float2*>(dmn_f32 + part_base + static_cast<int64_t>(rg1) * kCm + c) =
              ok1 ? make_float2(acc_dx[q][2], acc_dx[q][3]) : make_float2(0.0f, 0.0f);
        }
      } else {
        if (ok0) {
          float* d0 = dmn_f32 + static_cast<int64_t>(rg0) * kCm + c;
          atomicAdd(d0, acc_dx[q][0]); atomicAdd(d0 + 1, acc_dx[q][1]);
        }
        if (ok1) {
          float* d1 = dmn_f32 + static_cast<int64_t>(rg1) * kCm + c;
          atomicAdd(d1, acc_dx[q][2]); atomicAdd(d1 + 1, acc_dx[q][3]);
        }
      }
    }
  }
}

// Shared LayerNorm backward consuming FP32 dmn_f32 (or deterministic [8, M, 256] when part_stride > 0).
template <bool ADD_RES, bool GUARD_MSA_MASK, bool GUARD_NONFINITE_MASKED>
__global__ void layernorm_bwd_f32in_256_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ dmn_f32,
    const __nv_bfloat16* __restrict__ dy_res,
    __nv_bfloat16* dx_out,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L, int num_rows, float eps, int64_t part_stride) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= num_rows) return;
  const int lane = threadIdx.x & 31;
  const int s = row / L;
  const int i = row - s * L;
  const bool p_valid = seq_ok(i, seq_mask);
  const bool m_valid = (!GUARD_MSA_MASK) || msa_ok(s, i, L, msa_mask);
  const bool live = p_valid && ((!GUARD_MSA_MASK) || GUARD_NONFINITE_MASKED || m_valid);
  const int64_t row_off = static_cast<int64_t>(row) * kCm + lane * 8;

  if (!p_valid) {
    *reinterpret_cast<uint4*>(dx_out + row_off) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }

  const uint4 xv = *reinterpret_cast<const uint4*>(x + row_off);
  const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
  float4 d0 = live ? *reinterpret_cast<const float4*>(dmn_f32 + row_off) : make_float4(0, 0, 0, 0);
  float4 d1 = live ? *reinterpret_cast<const float4*>(dmn_f32 + row_off + 4) : make_float4(0, 0, 0, 0);
  if (live && part_stride > 0) {
    #pragma unroll
    for (int ps = 1; ps < 8; ++ps) {
      const float* base = dmn_f32 + static_cast<int64_t>(ps) * part_stride + row_off;
      const float4 p0 = *reinterpret_cast<const float4*>(base);
      const float4 p1 = *reinterpret_cast<const float4*>(base + 4);
      d0.x += p0.x; d0.y += p0.y; d0.z += p0.z; d0.w += p0.w;
      d1.x += p1.x; d1.y += p1.y; d1.z += p1.z; d1.w += p1.w;
    }
  }
  const float dv[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
  float raw_x[8], vals[8], g_s[8];
  float sum = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float rv = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
    raw_x[e] = rv;
    float v = rv;
    if constexpr (GUARD_NONFINITE_MASKED) {
      if (!m_valid && !isfinite(v)) v = 0.0f;
    } else if (!live) {
      v = 0.0f;
    }
    vals[e] = v;
    sum += v;
    float dval = dv[e];
    if constexpr (GUARD_NONFINITE_MASKED) {
      if (!isfinite(dval)) dval = 0.0f;
    }
    g_s[e] = round_bf16(dval) * __ldg(scale + lane * 8 + e);
  }
  const float mean = warp_sum(sum) * (1.0f / 256.0f);
  float var = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
  const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
  float c1 = 0.0f, c2 = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    float xh = vals[e] * rstd;
    vals[e] = xh;
    c1 += g_s[e];
    c2 += g_s[e] * xh;
  }
  c1 = warp_sum(c1) * (1.0f / 256.0f);
  c2 = warp_sum(c2) * (1.0f / 256.0f);

  float out[8];
  const uint4 rv = ADD_RES ? *reinterpret_cast<const uint4*>(dy_res + row_off) : make_uint4(0u, 0u, 0u, 0u);
  const uint32_t rp[4] = {rv.x, rv.y, rv.z, rv.w};
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    float dx = live ? round_bf16(rstd * (g_s[e] - c1 - vals[e] * c2)) : 0.0f;
    if constexpr (ADD_RES) {
      float dr = ((e & 1) == 0) ? bf16_lo(rp[e >> 1]) : bf16_hi(rp[e >> 1]);
      if constexpr (GUARD_NONFINITE_MASKED) {
        if (!m_valid && !isfinite(dr)) dr = 0.0f;
      }
      dx = round_bf16(dr + dx);
    }
    if constexpr (GUARD_NONFINITE_MASKED) {
      if (!m_valid && !isfinite(raw_x[e])) dx = 0.0f;
    }
    out[e] = dx;
  }
  *reinterpret_cast<uint4*>(dx_out + row_off) = make_uint4(
      pack_bf16x2(out[0], out[1]), pack_bf16x2(out[2], out[3]),
      pack_bf16x2(out[4], out[5]), pack_bf16x2(out[6], out[7]));
}

// ============================================================================
// 8. W5-MXFP8 Target B: Fused Blackwell sm_120a MXFP8 OPM (kind::mxf8f6f4)
//    - Supports C_m in {64, 128, 192, 256}, C_opm = 32, C_z in {64, 128, 256, 384, 448, 512}.
//    - Quantizes masked a, b per-32 UE8M0 E4M3 (1e-12 floor, zero NaN on zero blocks).
//    - Runs native sm_120a kind::mxf8f6f4 (25 KiB SMEM <= 48 KiB, 512-byte base align,
//      0 B spills, pure FP32 O & Z accumulation) with clean non-sm_120a FP32 fallback.
//    - Performance guard: opmFusedH16K stays OFF on sm_120a (MXFP8 OPM only).
//    - 100% capture-safe (zero getenv / cudaMalloc / cudaFree / sync / cudaFuncSetAttribute).
// ============================================================================

// Shared OPM MXFP8 constants, SMEM assertions, and scratch sizer live in msa_opm_mxfp8.hpp.

[[maybe_unused]] inline uint8_t opm_mx_amax_to_ue8m0_host(float amax, float& inv_s) noexcept {
  if (!(amax > kOpmMxUe8m0Floor) || !std::isfinite(amax)) {
    inv_s = 0.0f;
    return 127u;
  }
  const float need = amax * kOpmMxInv448;
  uint32_t need_bits = 0u;
  memcpy(&need_bits, &need, sizeof(need_bits));
  uint32_t exp = (need_bits + 0x007FFFFFu) >> 23;
  if (exp < 1u) exp = 1u;
  if (exp > 254u) exp = 254u;
  const uint32_t inv_bits = (exp == 254u) ? 0x00400000u : ((254u - exp) << 23);
  memcpy(&inv_s, &inv_bits, sizeof(inv_s));
  return static_cast<uint8_t>(exp);
}

[[maybe_unused]] inline float opm_mx_ue8m0_to_f32_host(uint8_t e) noexcept {
  if (e == 255u) return 0.0f;
  const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
  float r = 0.0f;
  memcpy(&r, &bits, sizeof(r));
  return r;
}

#if defined(__CUDACC__)

__device__ __forceinline__ float opm_mx_warp_max(float v) {
  #pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  }
  return v;
}
__device__ __forceinline__ float opm_mx_quad_max(float v) {
  const unsigned mask = 0xfu << (threadIdx.x & 28u);
  v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
  v = fmaxf(v, __shfl_xor_sync(mask, v, 2));
  return v;
}
__device__ __forceinline__ uint8_t opm_mx_amax_to_ue8m0(float amax, float& inv_s) {
  if (!(amax > kOpmMxUe8m0Floor) || !isfinite(amax)) {
    inv_s = 0.0f;
    return 127u;
  }
  const float need = amax * kOpmMxInv448;
  uint32_t exp = (__float_as_uint(need) + 0x007FFFFFu) >> 23;
  exp = max(1u, min(exp, 254u));
  inv_s = (exp == 254u) ? __uint_as_float(0x00400000u) : __uint_as_float((254u - exp) << 23);
  return static_cast<uint8_t>(exp);
}
__device__ __forceinline__ float opm_mx_ue8m0_to_f32(uint8_t e) {
  if (e == 255u) return 0.0f;
  if (e == 0u) return __uint_as_float(0x00400000u);
  return __uint_as_float(static_cast<uint32_t>(e) << 23);
}
__device__ __forceinline__ uint8_t opm_mx_f32_to_e4m3fn(float x) {
#if defined(__CUDA_ARCH__)
  if (!isfinite(x)) return 0u;
#else
  if (!__builtin_isfinite(x)) return 0u;
#endif
  const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
  const float ax = fabsf(x);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ax < (1.0f / 1024.0f)) return sign;
  if (ax < (1.0f / 64.0f)) {
#if defined(__CUDA_ARCH__)
    const uint32_t iq = static_cast<uint32_t>(rintf(ax * 512.0f));
#else
    const uint32_t iq = static_cast<uint32_t>(__builtin_rintf(ax * 512.0f));
#endif
    if (iq >= 8u) return static_cast<uint8_t>(sign | (1u << 3));
    return static_cast<uint8_t>(sign | iq);
  }
  uint32_t bits = 0u;
#if defined(__CUDA_ARCH__)
  bits = __float_as_uint(ax);
#else
  __builtin_memcpy(&bits, &ax, sizeof(bits));
#endif
  uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;
  const uint32_t lsb = (mant >> 20) & 1u;
  uint32_t man3 = mant >> 20;
  if ((mant & 0x80000u) && ((mant & 0x7FFFFu) != 0u || lsb != 0u)) {
    man3 += 1u;
    if (man3 == 8u) {
      man3 = 0u;
      exp += 1u;
    }
  }
  const int e4 = static_cast<int>(exp) - 120;
  if (e4 > 15 || (e4 == 15 && man3 >= 6u)) return static_cast<uint8_t>(sign | 0x7Eu);
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | man3);
}
__device__ __forceinline__ uint32_t opm_mx_pack_e4m3x2(float a0, float a1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t h = 0u;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(h) : "f"(a0), "f"(a1));
  return static_cast<uint32_t>(h);
#else
  return static_cast<uint32_t>(opm_mx_f32_to_e4m3fn(a0)) |
         (static_cast<uint32_t>(opm_mx_f32_to_e4m3fn(a1)) << 8);
#endif
}
__device__ __forceinline__ float opm_mx_decode_e4m3_f32(uint8_t q) {
  const uint32_t sgn = (static_cast<uint32_t>(q) >> 7) & 1u;
  const uint32_t e = (static_cast<uint32_t>(q) >> 3) & 0xfu;
  const uint32_t m = static_cast<uint32_t>(q) & 0x7u;
  float v = 0.0f;
  if (e == 0u) {
    v = static_cast<float>(m) * (1.0f / 512.0f);
  } else if (e == 15u && m == 7u) {
    v = 0.0f;
  } else {
    const uint32_t f_exp = e + (127u - 7u);
    v = __uint_as_float((f_exp << 23) | (m << 20));
  }
  return sgn ? -v : v;
}
__device__ __forceinline__ uint32_t opm_mx_pack_sfa_1x(uint8_t lo, uint8_t hi, int t) {
  const uint8_t b0 = (t & 1) ? hi : lo;
  return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(hi) << 8);
}
__device__ __forceinline__ uint32_t opm_mx_pack_sfb_1x(uint8_t c) {
  return static_cast<uint32_t>(c) | (static_cast<uint32_t>(c) << 8);
}
__device__ __forceinline__ void opm_mx_ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
template <int ROW_CHUNKS>
__device__ __forceinline__ int opm_mx_swz(int row, int ck) {
  constexpr int kMask = ((ROW_CHUNKS & 7) == 0) ? 7
                      : (((ROW_CHUNKS & 3) == 0) ? 3
                      : (((ROW_CHUNKS & 1) == 0) ? 1 : 0));
  return row * ROW_CHUNKS + (ck ^ (row & kMask));
}
__device__ __forceinline__ void opm_mx_cp_async16_nb(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void opm_mx_mma16832_ue8m0(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb, uint16_t bid_a = 0, uint16_t tid_a = 0,
    uint16_t bid_b = 0, uint16_t tid_b = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
      "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "r"(sfa), "h"(bid_a), "h"(tid_a),
        "r"(sfb), "h"(bid_b), "h"(tid_b));
#else
  (void)d; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
  (void)bid_a; (void)tid_a; (void)bid_b; (void)tid_b;
#endif
}

// Kernel 1: Fused Norm(m_in) + left/right projection + seq/msa masking + per-32 UE8M0 E4M3 quant along S.
// Supports C_m in {64, 128, 192, 256}, C_opm = 32. Zero NaN on all-masked blocks!
__global__ void __launch_bounds__(256, 1)
opm_mxfp8_proj_quant_kernel(
    const __nv_bfloat16* __restrict__ m_in,   // [S, L, C_m]
    const float* __restrict__ ln_s,           // [C_m] (nullable)
    const float* __restrict__ ln_b,           // [C_m] (nullable)
    const __nv_bfloat16* __restrict__ w_l,    // [32, C_m]
    const __nv_bfloat16* __restrict__ w_r,    // [32, C_m]
    const float* __restrict__ b_l,            // [32] (nullable)
    const float* __restrict__ b_r,            // [32] (nullable)
    const uint8_t* __restrict__ seq_mask,     // [L] (nullable)
    const uint8_t* __restrict__ msa_mask,     // [S, L] (nullable)
    uint8_t* __restrict__ a_q,                // [L, 32, S_pad32] E4M3
    uint8_t* __restrict__ b_q,                // [L, 32, S_pad32] E4M3
    uint8_t* __restrict__ a_s,                // [L, 32, S_pad32/32] UE8M0
    uint8_t* __restrict__ b_s,                // [L, 32, S_pad32/32] UE8M0
    uint32_t S, uint32_t S_pad32, uint32_t L, uint32_t c_m,
    uint8_t norm_kind, uint8_t norm_has_scale, uint8_t norm_has_offset, float eps) {
  extern __shared__ __align__(512) uint8_t smem_raw[];
  const uint32_t sm_ld = c_m + 1u;  // +1 pad eliminates 32-way bank conflicts!
  float* sM = reinterpret_cast<float*>(smem_raw);
  uint8_t* sLive = reinterpret_cast<uint8_t*>(sM + 32u * sm_ld);

  const uint32_t i = blockIdx.x;
  const uint32_t s_blk = blockIdx.y;
  const uint32_t s0 = s_blk * 32u;
  const uint32_t n_s32 = S_pad32 >> 5;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const bool i_ok = seq_ok(static_cast<int>(i), seq_mask);
  const float inv_cm = 1.0f / static_cast<float>(c_m);

  if (threadIdx.x < 32u) {
    const uint32_t s = s0 + threadIdx.x;
    const bool lv = i_ok && (s < S) && msa_ok(static_cast<int>(s), static_cast<int>(i), static_cast<int>(L), msa_mask);
    sLive[threadIdx.x] = lv ? 1u : 0u;
  }
  __syncthreads();

  // 1) Normalize 32 MSA rows for token i into sM (bank-conflict-free FP32).
  for (int rr = 0; rr < 4; ++rr) {
    const uint32_t s_loc = static_cast<uint32_t>(warp * 4 + rr);
    const uint32_t s = s0 + s_loc;
    const bool lv = (sLive[s_loc] != 0u);
    float* dst = sM + s_loc * sm_ld;
    if (!lv) {
      for (uint32_t c = static_cast<uint32_t>(lane); c < c_m; c += 32u) dst[c] = 0.0f;
      continue;
    }
    const __nv_bfloat16* row_p = m_in + (static_cast<uint64_t>(s) * L + i) * c_m;
    float sum = 0.0f, sum_sq = 0.0f;
    if (norm_kind != 2u) {
      for (uint32_t c = static_cast<uint32_t>(lane); c < c_m; c += 32u) {
        const float v = __bfloat162float(__ldg(row_p + c));
        sum += v;
        sum_sq = fmaf(v, v, sum_sq);
      }
    }
    const float mu = (norm_kind == 0u) ? (warp_sum(sum) * inv_cm) : 0.0f;
    float rs = 1.0f;
    if (norm_kind == 0u) {
      float var = 0.0f;
      for (uint32_t c = static_cast<uint32_t>(lane); c < c_m; c += 32u) {
        const float d = __bfloat162float(__ldg(row_p + c)) - mu;
        var = fmaf(d, d, var);
      }
      rs = rsqrtf(warp_sum(var) * inv_cm + eps);
    } else if (norm_kind == 1u) {
      rs = rsqrtf(warp_sum(sum_sq) * inv_cm + eps);
    }
    for (uint32_t c = static_cast<uint32_t>(lane); c < c_m; c += 32u) {
      const float gv = (norm_has_scale && ln_s && norm_kind != 2u) ? __ldg(ln_s + c) : 1.0f;
      const float bv = (norm_has_offset && ln_b && norm_kind == 0u) ? __ldg(ln_b + c) : 0.0f;
      const float v = __bfloat162float(__ldg(row_p + c));
      dst[c] = (norm_kind == 2u) ? v : ((v - mu) * rs * gv + bv);
    }
  }
  __syncthreads();

  // 2) Project w_l, w_r and quantize per-32 UE8M0 E4M3 across the 32 MSA rows.
  const uint32_t s_loc = static_cast<uint32_t>(lane);
  const bool lv = (sLive[s_loc] != 0u);
  for (int cc = 0; cc < 4; ++cc) {
    const uint32_t ch = static_cast<uint32_t>(warp * 4 + cc);
    float acc_l = (lv && b_l) ? __ldg(b_l + ch) : 0.0f;
    float acc_r = (lv && b_r) ? __ldg(b_r + ch) : 0.0f;
    if (lv) {
      const float* mr = sM + s_loc * sm_ld;
      const __nv_bfloat16* wlr = w_l + static_cast<uint64_t>(ch) * c_m;
      const __nv_bfloat16* wrr = w_r + static_cast<uint64_t>(ch) * c_m;
      for (uint32_t k = 0u; k < c_m; ++k) {
        const float mv = mr[k];
        acc_l = fmaf(mv, __bfloat162float(__ldg(wlr + k)), acc_l);
        acc_r = fmaf(mv, __bfloat162float(__ldg(wrr + k)), acc_r);
      }
    }
    const float am_l = opm_mx_warp_max(fabsf(acc_l));
    const float am_r = opm_mx_warp_max(fabsf(acc_r));
    float inv_l = 0.0f, inv_r = 0.0f;
    const uint8_t sc_l = opm_mx_amax_to_ue8m0(am_l, inv_l);
    const uint8_t sc_r = opm_mx_amax_to_ue8m0(am_r, inv_r);
    const uint64_t sc_off = (static_cast<uint64_t>(i) * kOpmMxC + ch) * n_s32 + s_blk;
    const uint64_t q_off = (static_cast<uint64_t>(i) * kOpmMxC + ch) * S_pad32 + s0 + s_loc;
    if (lane == 0) {
      a_s[sc_off] = sc_l;
      b_s[sc_off] = sc_r;
    }
    a_q[q_off] = static_cast<uint8_t>(opm_mx_pack_e4m3x2(acc_l * inv_l, 0.0f) & 0xffu);
    b_q[q_off] = static_cast<uint8_t>(opm_mx_pack_e4m3x2(acc_r * inv_r, 0.0f) & 0xffu);
  }
}

// Kernel 2 (optional, only if caller passes BF16 w_out): quantize w_out -> [C_z, 1024] E4M3 + [C_z, 32] UE8M0.
__global__ void __launch_bounds__(256)
opm_mxfp8_quant_wout_kernel(
    const __nv_bfloat16* __restrict__ w_out_bf16,
    uint8_t* __restrict__ w_out_q,
    uint8_t* __restrict__ sw_out,
    uint32_t c_z, uint8_t w_out_is_clcrf) {
  const uint32_t c = blockIdx.x;
  if (c >= c_z) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  for (uint32_t blk32 = static_cast<uint32_t>(warp); blk32 < 32u; blk32 += 8u) {
    const uint32_t k = blk32 * 32u + static_cast<uint32_t>(lane);
    const uint64_t src_off = w_out_is_clcrf
        ? (static_cast<uint64_t>(k) * c_z + c)
        : (static_cast<uint64_t>(c) * 1024ULL + k);
    const float v = __bfloat162float(__ldg(w_out_bf16 + src_off));
    const float am = opm_mx_warp_max(fabsf(v));
    float inv_s = 0.0f;
    const uint8_t sc = opm_mx_amax_to_ue8m0(am, inv_s);
    if (lane == 0) sw_out[static_cast<uint64_t>(c) * 32ULL + blk32] = sc;
    w_out_q[static_cast<uint64_t>(c) * 1024ULL + k] =
        static_cast<uint8_t>(opm_mx_pack_e4m3x2(v * inv_s, 0.0f) & 0xffu);
  }
}

// Kernel 3: Native sm_120a Fused MXFP8 OPM Forward (kind::mxf8f6f4, pure FP32 O & Z!).
//   BM=16 i-tokens x 1 j-token per CTA; 8 warps. SMEM = 25 KiB <= 48 KiB, 512-byte base align.
template <int C_Z>
__global__ void __launch_bounds__(256, 2)
opm_mxfp8_fused_fwd_sm120a_kernel(
    const uint8_t* __restrict__ a_q,       // [L, 32, S_pad32] E4M3
    const uint8_t* __restrict__ b_q,       // [L, 32, S_pad32] E4M3
    const uint8_t* __restrict__ a_s,       // [L, 32, S_pad32/32] UE8M0
    const uint8_t* __restrict__ b_s,       // [L, 32, S_pad32/32] UE8M0
    const uint8_t* __restrict__ w_out_q,   // [C_Z, 1024] E4M3
    const uint8_t* __restrict__ sw_out,    // [C_Z, 32] UE8M0
    const float* __restrict__ b_out,       // [C_Z] (nullable)
    const float* __restrict__ opm_inv_norm,// [L, L] (nullable)
    const uint8_t* __restrict__ seq_mask,  // [L] (nullable)
    const uint8_t* __restrict__ msa_mask,  // [S, L] (nullable)
    const uint8_t* __restrict__ pair_mask_2d,  // [L, L] (nullable; matches BF16 OPM masking)
    const __nv_bfloat16* __restrict__ z_in,// [L, L, C_Z] (nullable if !add_res)
    __nv_bfloat16* __restrict__ z_out,     // [L, L, C_Z]
    uint32_t S, uint32_t S_pad32, uint32_t L,
    uint8_t bias_after_mean, uint8_t add_res) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(opm_mx_is_valid_cz(C_Z), "Unsupported C_Z for MXFP8 OPM");
  constexpr int BM = 16;
  constexpr int kOCk = 64;  // 1024 / 16 uint4 chunks/row
  constexpr int kNStrips = C_Z / 64;

  extern __shared__ __align__(512) uint8_t smem_raw[];
  uint4* sO = reinterpret_cast<uint4*>(smem_raw);                    // 16 * 1024 = 16 KiB
  uint8_t* sSo = reinterpret_cast<uint8_t*>(sO + BM * kOCk);         // 16 * 32 = 512 B
  uint4* sW_union = reinterpret_cast<uint4*>(sSo + 512);             // 8 KiB (reused Phase 1 & 2!)
  // Phase 1 view inside sW_union (5,280 B <= 8,192 B):
  uint4* sA = sW_union;                                              // 8 warps * [16, 32] = 4 KiB
  uint4* sB = sA + 8 * 16 * 2;                                       // [32, 32] = 1 KiB
  uint8_t* sSa = reinterpret_cast<uint8_t*>(sB + 32 * 2);            // 8 * 16 = 128 B
  uint8_t* sSb = sSa + 128;                                          // 32 B
  // Phase 2 view inside sW_union (8,192 B):
  uint4* sWo = sW_union;                                             // 2 * [64, 64] = 8 KiB
  float* sInv = reinterpret_cast<float*>(sW_union + 2 * 64 * 4);     // 16 * 4 = 64 B
  uint8_t* sLive = reinterpret_cast<uint8_t*>(sInv + 16);            // 16 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c = lane >> 4;
  const int r_lo = g;
  const int r_hi = g + 8;

  const uint32_t i0 = blockIdx.x * BM;
  const uint32_t j = blockIdx.y;
  const uint32_t n_s32 = S_pad32 >> 5;
  const bool j_ok = (j < L) && seq_ok(static_cast<int>(j), seq_mask);

  // Precompute pair liveness & inv_norm for the 16 (i, j) pairs (O(1) when msa_mask == nullptr!).
  for (int rr = warp; rr < BM; rr += 8) {
    const uint32_t ig = i0 + static_cast<uint32_t>(rr);
    const bool lv = j_ok && (ig < L) && seq_ok(static_cast<int>(ig), seq_mask) &&
                    (!pair_mask_2d || pair_mask_2d[static_cast<uint64_t>(ig) * L + j] != 0u);
    float inv_v = 0.0f;
    if (lv) {
      if (opm_inv_norm) {
        if (lane == 0) inv_v = __ldg(opm_inv_norm + static_cast<uint64_t>(ig) * L + j);
      } else if (!msa_mask) {
        if (lane == 0) inv_v = 1.0f / (kOpmEps + static_cast<float>(S));
      } else {
        float cnt = 0.0f;
        for (uint32_t s = static_cast<uint32_t>(lane); s < S; s += 32u) {
          if (msa_ok(static_cast<int>(s), static_cast<int>(ig), static_cast<int>(L), msa_mask) &&
              msa_ok(static_cast<int>(s), static_cast<int>(j), static_cast<int>(L), msa_mask)) {
            cnt += 1.0f;
          }
        }
        cnt = warp_sum(cnt);
        if (lane == 0) inv_v = 1.0f / (kOpmEps + cnt);
      }
    }
    if (lane == 0) {
      sLive[rr] = lv ? 1u : 0u;
      sInv[rr] = inv_v;
    }
  }
  __syncthreads();

  bool any_live = false;
  if (j_ok) {
    for (int rr = 0; rr < BM; ++rr) any_live = any_live || (sLive[rr] != 0u);
  }
  if (!any_live) {
    if (j < L) {
      for (int rr = warp; rr < BM; rr += 8) {
        const uint32_t ig = i0 + static_cast<uint32_t>(rr);
        if (ig >= L) continue;
        uint4* dst = reinterpret_cast<uint4*>(z_out + (static_cast<uint64_t>(ig) * L + j) * C_Z);
        for (int ck = lane; ck < C_Z / 8; ck += 32) dst[ck] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  // Phase 1: sO[16, 1024] = inv_norm * (a_q @ b_q^T) in native kind::mxf8f6f4 (pure FP32 accum!).
  const float inv_lo = sInv[r_lo];
  const float inv_hi = sInv[r_hi];
  const bool lv_lo = (sLive[r_lo] != 0u);
  const bool lv_hi = (sLive[r_hi] != 0u);
  uint4* sA_w = sA + warp * 16 * 2;
  uint8_t* sSa_w = sSa + warp * 16;

  for (int c_sub = 0; c_sub < 4; ++c_sub) {
    const uint32_t cl = static_cast<uint32_t>(warp * 4 + c_sub);
    float acc_o[4][4] = {};
    for (uint32_t s_blk = 0u; s_blk < n_s32; ++s_blk) {
      const uint32_t s0 = s_blk * 32u;
      // Load shared sB[32 cr, 32 s] + sSb[32] for token j.
      if (tid < 64) {
        const int br = tid >> 1;
        const int ck = tid & 1;
        sB[opm_mx_swz<2>(br, ck)] = __ldg(reinterpret_cast<const uint4*>(
            b_q + (static_cast<uint64_t>(j) * kOpmMxC + br) * S_pad32 + s0) + ck);
      }
      if (tid < 32) {
        sSb[tid] = __ldg(b_s + (static_cast<uint64_t>(j) * kOpmMxC + tid) * n_s32 + s_blk);
      }
      // Load per-warp sA_w[16 i, 32 s] + sSa_w[16] for (i0..i0+15, cl).
      {
        const int ar = lane >> 1;
        const int ck = lane & 1;
        const uint32_t ig = i0 + static_cast<uint32_t>(ar);
        sA_w[opm_mx_swz<2>(ar, ck)] = (ig < L)
            ? __ldg(reinterpret_cast<const uint4*>(
                  a_q + (static_cast<uint64_t>(ig) * kOpmMxC + cl) * S_pad32 + s0) + ck)
            : make_uint4(0u, 0u, 0u, 0u);
        if (lane < 16) {
          const uint32_t ig_s = i0 + static_cast<uint32_t>(lane);
          sSa_w[lane] = (ig_s < L)
              ? __ldg(a_s + (static_cast<uint64_t>(ig_s) * kOpmMxC + cl) * n_s32 + s_blk)
              : 127u;
        }
      }
      __syncthreads();

      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sA_w[opm_mx_swz<2>(lm_r, lm_c)]));
      const uint32_t sfa = opm_mx_pack_sfa_1x(sSa_w[r_lo], sSa_w[r_hi], t);
      #pragma unroll
      for (int cr_t = 0; cr_t < 4; ++cr_t) {
        uint32_t bf[2];
        opm_mx_ldsm_x2(bf, smem_u32(&sB[opm_mx_swz<2>(cr_t * 8 + (lane & 7), (lane >> 3) & 1)]));
        const uint32_t sfb = opm_mx_pack_sfb_1x(sSb[cr_t * 8 + g]);
        opm_mx_mma16832_ue8m0(acc_o[cr_t], af, bf[0], bf[1], sfa, sfb);
      }
      __syncthreads();
    }

    // Scale by inv_norm in FP32 and quantize exact 32-elem cr row into sO + sSo!
    float y_lo[8], y_hi[8];
    float am_lo = 0.0f, am_hi = 0.0f;
    #pragma unroll
    for (int cr_t = 0; cr_t < 4; ++cr_t) {
      y_lo[cr_t * 2 + 0] = lv_lo ? (acc_o[cr_t][0] * inv_lo) : 0.0f;
      y_lo[cr_t * 2 + 1] = lv_lo ? (acc_o[cr_t][1] * inv_lo) : 0.0f;
      y_hi[cr_t * 2 + 0] = lv_hi ? (acc_o[cr_t][2] * inv_hi) : 0.0f;
      y_hi[cr_t * 2 + 1] = lv_hi ? (acc_o[cr_t][3] * inv_hi) : 0.0f;
      am_lo = fmaxf(am_lo, fmaxf(fabsf(y_lo[cr_t * 2 + 0]), fabsf(y_lo[cr_t * 2 + 1])));
      am_hi = fmaxf(am_hi, fmaxf(fabsf(y_hi[cr_t * 2 + 0]), fabsf(y_hi[cr_t * 2 + 1])));
    }
    am_lo = opm_mx_quad_max(am_lo);
    am_hi = opm_mx_quad_max(am_hi);
    float inv_ol = 0.0f, inv_oh = 0.0f;
    const uint8_t sc_ol = opm_mx_amax_to_ue8m0(am_lo, inv_ol);
    const uint8_t sc_oh = opm_mx_amax_to_ue8m0(am_hi, inv_oh);
    if (t == 0) {
      sSo[r_lo * 32 + cl] = sc_ol;
      sSo[r_hi * 32 + cl] = sc_oh;
    }
    #pragma unroll
    for (int cr_t = 0; cr_t < 4; ++cr_t) {
      const int k_col = static_cast<int>(cl) * 32 + cr_t * 8 + 2 * t;
      const uint16_t ql = static_cast<uint16_t>(
          opm_mx_pack_e4m3x2(y_lo[cr_t * 2 + 0] * inv_ol, y_lo[cr_t * 2 + 1] * inv_ol));
      const uint16_t qh = static_cast<uint16_t>(
          opm_mx_pack_e4m3x2(y_hi[cr_t * 2 + 0] * inv_oh, y_hi[cr_t * 2 + 1] * inv_oh));
      reinterpret_cast<uint16_t*>(&sO[opm_mx_swz<kOCk>(r_lo, k_col >> 4)])[(k_col & 15) >> 1] = ql;
      reinterpret_cast<uint16_t*>(&sO[opm_mx_swz<kOCk>(r_hi, k_col >> 4)])[(k_col & 15) >> 1] = qh;
    }
  }
  __syncthreads();

  // Phase 2: acc_z[C_Z/64][4] = sO[16, 1024] @ W_out_q[C_Z, 1024]^T (pure FP32!).
  float acc_z[kNStrips][4];
  #pragma unroll
  for (int ns = 0; ns < kNStrips; ++ns) {
    acc_z[ns][0] = acc_z[ns][1] = acc_z[ns][2] = acc_z[ns][3] = 0.0f;
  }

  for (int kb = 0; kb < 16; ++kb) {  // 16 * 64 = 1024
    const int k_off = kb * 64;
    const int k_blk0 = kb * 2;
    for (int n0 = 0; n0 < C_Z; n0 += 64) {
      const int n_grp = n0 >> 6;
      const int slot = n_grp & 1;
      uint4* swo = sWo + slot * 64 * 4;
      for (int idx = tid; idx < 64 * 4; idx += 256) {
        const int nr = idx >> 2;
        const int cc = idx & 3;
        opm_mx_cp_async16_nb(smem_u32(&swo[opm_mx_swz<4>(nr, cc)]),
                             reinterpret_cast<const uint4*>(
                                 w_out_q + static_cast<uint64_t>(n0 + nr) * 1024ULL + k_off) + cc);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();

      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k32 = k_blk0 + ks;
        uint32_t af[4];
        ldmatrix_x4(af, smem_u32(&sO[opm_mx_swz<kOCk>(lm_r, k32 * 2 + lm_c)]));
        const uint32_t sfa = opm_mx_pack_sfa_1x(sSo[r_lo * 32 + k32], sSo[r_hi * 32 + k32], t);
        uint32_t bo[2];
        opm_mx_ldsm_x2(bo, smem_u32(&swo[opm_mx_swz<4>(warp * 8 + (lane & 7), ks * 2 + ((lane >> 3) & 1))]));
        const uint32_t sfb = opm_mx_pack_sfb_1x(
            __ldg(sw_out + static_cast<uint64_t>(n0 + warp * 8 + g) * 32ULL + k32));
        opm_mx_mma16832_ue8m0(acc_z[n_grp], af, bo[0], bo[1], sfa, sfb);
      }
      __syncthreads();
    }
  }

  // Epilogue: FP32 bias + residual add, rounded to BF16 ONCE! Dead pairs strictly 0!
  const uint32_t ig_lo = i0 + static_cast<uint32_t>(r_lo);
  const uint32_t ig_hi = i0 + static_cast<uint32_t>(r_hi);
  for (int n_grp = 0; n_grp < kNStrips; ++n_grp) {
    const int col = n_grp * 64 + warp * 8 + 2 * t;
    const float bv0 = b_out ? __ldg(b_out + col) : 0.0f;
    const float bv1 = b_out ? __ldg(b_out + col + 1) : 0.0f;
    auto emit_pair = [&](uint32_t ig, bool lv, float inv_r, float v0, float v1) {
      if (ig >= L) return;
      const uint64_t off = (static_cast<uint64_t>(ig) * L + j) * C_Z + static_cast<uint64_t>(col);
      if (!lv) {
        *reinterpret_cast<uint32_t*>(z_out + off) = 0u;
        return;
      }
      const float bs = bias_after_mean ? 1.0f : inv_r;
      v0 += bv0 * bs;
      v1 += bv1 * bs;
      if (add_res && z_in) {
        const uint32_t zr = *reinterpret_cast<const uint32_t*>(z_in + off);
        v0 += bf16_lo(zr);
        v1 += bf16_hi(zr);
      }
      *reinterpret_cast<uint32_t*>(z_out + off) = pack_bf16x2(v0, v1);
    };
    emit_pair(ig_lo, lv_lo, inv_lo, acc_z[n_grp][0], acc_z[n_grp][1]);
    emit_pair(ig_hi, lv_hi, inv_hi, acc_z[n_grp][2], acc_z[n_grp][3]);
  }
#else
  (void)a_q; (void)b_q; (void)a_s; (void)b_s; (void)w_out_q; (void)sw_out;
  (void)b_out; (void)opm_inv_norm; (void)seq_mask; (void)msa_mask; (void)pair_mask_2d;
  (void)z_in; (void)z_out;
  (void)S; (void)S_pad32; (void)L; (void)bias_after_mean; (void)add_res;
#endif
}

// Clean non-sm_120a fallback: exact pure-FP32 decode + accumulation on any CUDA arch (sm_80+).
__global__ void __launch_bounds__(256)
opm_mxfp8_fallback_fwd_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ b_q,
    const uint8_t* __restrict__ a_s,
    const uint8_t* __restrict__ b_s,
    const uint8_t* __restrict__ w_out_q,
    const uint8_t* __restrict__ sw_out,
    const float* __restrict__ b_out,
    const float* __restrict__ opm_inv_norm,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    uint32_t S, uint32_t S_pad32, uint32_t L, uint32_t c_z,
    uint8_t bias_after_mean, uint8_t add_res) {
  const uint32_t i = blockIdx.x;
  const uint32_t j = blockIdx.y;
  if (i >= L || j >= L) return;
  const bool live = seq_ok(static_cast<int>(i), seq_mask) &&
                    seq_ok(static_cast<int>(j), seq_mask) &&
                    (!pair_mask_2d || pair_mask_2d[static_cast<uint64_t>(i) * L + j] != 0u);
  const uint64_t row_off = (static_cast<uint64_t>(i) * L + j) * c_z;
  if (!live) {
    for (uint32_t c = threadIdx.x; c < c_z; c += 256u) z_out[row_off + c] = f32_to_bf16(0.0f);
    return;
  }
  __shared__ float sO[1024];
  __shared__ float sInv;
  if (threadIdx.x == 0) {
    if (opm_inv_norm) {
      sInv = __ldg(opm_inv_norm + static_cast<uint64_t>(i) * L + j);
    } else if (!msa_mask) {
      sInv = 1.0f / (kOpmEps + static_cast<float>(S));
    } else {
      float norm = 0.0f;
      for (uint32_t s = 0u; s < S; ++s) {
        if (msa_ok(static_cast<int>(s), static_cast<int>(i), static_cast<int>(L), msa_mask) &&
            msa_ok(static_cast<int>(s), static_cast<int>(j), static_cast<int>(L), msa_mask)) {
          norm += 1.0f;
        }
      }
      sInv = 1.0f / (kOpmEps + norm);
    }
  }
  __syncthreads();
  const uint32_t n_s32 = S_pad32 >> 5;
  const float inv = sInv;
  for (uint32_t k = threadIdx.x; k < 1024u; k += 256u) {
    const uint32_t cl = k >> 5;
    const uint32_t cr = k & 31u;
    float sum = 0.0f;
    for (uint32_t s_blk = 0u; s_blk < n_s32; ++s_blk) {
      const float sa = opm_mx_ue8m0_to_f32(
          __ldg(a_s + (static_cast<uint64_t>(i) * kOpmMxC + cl) * n_s32 + s_blk));
      const float sb = opm_mx_ue8m0_to_f32(
          __ldg(b_s + (static_cast<uint64_t>(j) * kOpmMxC + cr) * n_s32 + s_blk));
      const float sab = sa * sb;
      const uint32_t s0 = s_blk * 32u;
      for (uint32_t ss = 0u; ss < 32u; ++ss) {
        const float va = opm_mx_decode_e4m3_f32(
            __ldg(a_q + (static_cast<uint64_t>(i) * kOpmMxC + cl) * S_pad32 + s0 + ss));
        const float vb = opm_mx_decode_e4m3_f32(
            __ldg(b_q + (static_cast<uint64_t>(j) * kOpmMxC + cr) * S_pad32 + s0 + ss));
        sum = fmaf(va * vb, sab, sum);
      }
    }
    sO[k] = sum * inv;
  }
  __syncthreads();
  for (uint32_t c = threadIdx.x; c < c_z; c += 256u) {
    float acc = 0.0f;
    for (uint32_t blk32 = 0u; blk32 < 32u; ++blk32) {
      const float sw = opm_mx_ue8m0_to_f32(__ldg(sw_out + static_cast<uint64_t>(c) * 32ULL + blk32));
      const uint32_t k0 = blk32 * 32u;
      for (uint32_t kk = 0u; kk < 32u; ++kk) {
        const float wv = opm_mx_decode_e4m3_f32(
            __ldg(w_out_q + static_cast<uint64_t>(c) * 1024ULL + k0 + kk)) * sw;
        acc = fmaf(sO[k0 + kk], wv, acc);
      }
    }
    if (b_out) acc += __ldg(b_out + c) * (bias_after_mean ? 1.0f : inv);
    if (add_res && z_in) acc += __bfloat162float(z_in[row_off + c]);
    z_out[row_off + c] = f32_to_bf16(acc);
  }
}

#endif  // __CUDACC__
