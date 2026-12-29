// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
// Contiguous 256B-aligned JAX-owned Tc2WeightSlab packer for all 9 Evoformer sublayers.
// Zero vendor header includes -> zero duplicate symbols & compiles cleanly on sm_80..sm_120a.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#include "../../core/tc2_trunk_internal.hpp"
#include "../../core/tc2_weight_layout.hpp"

namespace tc2::trunk {
namespace {

using bf = __nv_bfloat16;

__device__ __forceinline__ float wp_bf16lo(uint32_t u) {
  return __bfloat162float(*reinterpret_cast<const bf*>(&u));
}

__device__ __forceinline__ float wp_bf16hi(uint32_t u) {
  const uint16_t hi = static_cast<uint16_t>(u >> 16);
  return __bfloat162float(*reinterpret_cast<const bf*>(&hi));
}

__device__ __forceinline__ uint32_t wp_pack_bf16(float lo, float hi) {
  const bf b0 = __float2bfloat16_rn(lo);
  const bf b1 = __float2bfloat16_rn(hi);
  uint16_t u0 = 0, u1 = 0;
  std::memcpy(&u0, &b0, sizeof(u0));
  std::memcpy(&u1, &b1, sizeof(u1));
  return static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
}

__device__ __forceinline__ float wp_round_bf16f(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float wp_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

__device__ __forceinline__ int wp_f1_channel(int s) {
  return (s & ~63) + 32 * ((s >> 5) & 1) + 8 * ((s >> 1) & 3) + 2 * ((s >> 3) & 3) + (s & 1);
}

// ---------------------------------------------------------------------------
// SM80/86/89/120A TriMul pack (matches foldjet_trimul_ffi.cu exactly + incoming half-swap)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) pack_trimul_sm80_kernel(
    const bf* __restrict__ wp, const bf* __restrict__ bp,
    const bf* __restrict__ wg_in, const bf* __restrict__ bg_in,
    const bf* __restrict__ wo, const bf* __restrict__ bo,
    const bf* __restrict__ wgo, const bf* __restrict__ bgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    bf* __restrict__ w1, float* __restrict__ vs, float* __restrict__ vb,
    bf* __restrict__ wo3, float* __restrict__ so, float* __restrict__ eo,
    bf* __restrict__ wg3, float* __restrict__ sg, float* __restrict__ eg,
    bf* __restrict__ wdx, bf* __restrict__ wo_t, float* __restrict__ spx,
    float* __restrict__ eo2, float* __restrict__ ln_out,
    int swap_halves) {
  constexpr int D = 128, Hs = 128, Hc = 128;
  const int item = static_cast<int>(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = threadIdx.x & 31;
  if (item < 4 * Hs) {
    const int r = item;
    const int j = r >> 4;
    const int i = r & 15;
    const int pc = 8 * j + (i & 7);
    const int src_pc = swap_halves ? (pc ^ Hs) : pc;
    const bool is_gate = (i < 8);
    const bf* src = is_gate ? (wg_in + static_cast<size_t>(src_pc) * D)
                            : (wp + static_cast<size_t>(src_pc) * D);
    const float bias_add = __bfloat162float(is_gate ? bg_in[src_pc] : bp[src_pc]);
    float s = 0.f, b = 0.f;
    for (int k = lane; k < D; k += 32) {
      const float w = __bfloat162float(src[k]);
      const float h = wp_round_bf16f(0.5f * w * gi[k]);
      w1[static_cast<size_t>(r) * D + k] = __float2bfloat16_rn(h);
      wdx[static_cast<size_t>(r) * D + k] = __float2bfloat16_rn(w);
      s += h;
      b = fmaf(w, bi[k], b);
    }
    s = wp_warp_sum(s);
    b = wp_warp_sum(b);
    if (lane == 0) {
      vs[r] = s;
      vb[r] = 0.5f * (b + bias_add);
    }
  } else if (item < 4 * Hs + D) {
    const int n = item - 4 * Hs;
    const float bias_add = __bfloat162float(bo[n]);
    float s = 0.f, b = 0.f, sx = 0.f;
    for (int k = lane; k < Hc; k += 32) {
      const float w = __bfloat162float(wo[static_cast<size_t>(n) * Hc + k]);
      const float h = wp_round_bf16f(0.5f * w * go[k]);
      wo3[static_cast<size_t>(n) * Hc + k] = __float2bfloat16_rn(h);
      wo_t[static_cast<size_t>(k) * D + n] = __float2bfloat16_rn(w);
      s += h;
      b = fmaf(w, bo_ln[k], b);
      sx = fmaf(w, go[k], sx);
    }
    s = wp_warp_sum(s);
    b = wp_warp_sum(b);
    sx = wp_warp_sum(sx);
    if (lane == 0) {
      const float eov = 0.5f * (b + bias_add);
      so[n] = s;
      eo[n] = eov;
      eo2[n] = 2.0f * eov;
      spx[n] = sx;
    }
  } else if (item < 4 * Hs + 2 * D) {
    const int n = item - 4 * Hs - D;
    const float bias_add = __bfloat162float(bgo[n]);
    float s = 0.f, b = 0.f;
    for (int k = lane; k < D; k += 32) {
      const float w = __bfloat162float(wgo[static_cast<size_t>(n) * D + k]);
      const float h = wp_round_bf16f(0.5f * w * gi[k]);
      wg3[static_cast<size_t>(n) * D + k] = __float2bfloat16_rn(h);
      wdx[static_cast<size_t>(4 * Hs + n) * D + k] = __float2bfloat16_rn(w);
      s += h;
      b = fmaf(w, bi[k], b);
    }
    s = wp_warp_sum(s);
    b = wp_warp_sum(b);
    if (lane == 0) {
      sg[n] = s;
      eg[n] = 0.5f * (b + bias_add);
    }
    if (n == 0) {
      for (int k = lane; k < D; k += 32) {
        ln_out[k] = gi[k];
        ln_out[D + k] = bi[k];
        ln_out[2 * D + k] = go[k];
        ln_out[3 * D + k] = bo_ln[k];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// SM80/86/89/120A TriAttn pack (matches foldjet_triattn_ffi.cu + f1 + b1 exactly)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) pack_triattn_sm80_kernel(
    const bf* __restrict__ wq, const bf* __restrict__ wk,
    const bf* __restrict__ wv, const bf* __restrict__ wg,
    const bf* __restrict__ wb, const bf* __restrict__ gb,
    const bf* __restrict__ wo, const bf* __restrict__ bo,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    bf* __restrict__ wp_fold, bf* __restrict__ w_plain,
    bf* __restrict__ wp_bare, bf* __restrict__ wb_bare, bf* __restrict__ b_bare,
    bf* __restrict__ wp_f1, float* __restrict__ bvec_f1,
    bf* __restrict__ wb_dst, bf* __restrict__ wo_dst,
    float* __restrict__ bo_f32, bf* __restrict__ bo_bf16, bf* __restrict__ gb_bf16,
    float* __restrict__ gamma_dst, float* __restrict__ beta_dst) {
  constexpr int D = 128, H = 4, hd = 32, DHp = 128, Hpad = 8, NR = 4 * DHp + Hpad;
  const int row = static_cast<int>(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = threadIdx.x & 31;
  if (row >= NR) return;

  // 1) wp_fold, w_plain, wp_bare, wb_bare, b_bare (identical to pack_af2_triattn_kernel).
  {
    const bf* src = nullptr;
    float extra_bias = 0.f;
    if (row < 4 * DHp) {
      const int pj = row / DHp;
      const int r = row - pj * DHp;
      const int h = r >> 5;
      const int c = r & 31;
      if (h < H && c < hd) {
        const bf* base = (pj == 0) ? wq : (pj == 1) ? wk : (pj == 2) ? wv : wg;
        src = base + static_cast<size_t>(h * hd + c) * D;
        if (pj == 3 && gb != nullptr) extra_bias = __bfloat162float(gb[h * hd + c]);
      }
    } else {
      const int h = row - 4 * DHp;
      if (h < H) src = wb + static_cast<size_t>(h) * D;
    }

    float dotb = 0.f;
    for (int c2 = lane; c2 < D / 2; c2 += 32) {
      uint32_t uf = 0u, up = 0u;
      if (src != nullptr) {
        const uint32_t raw = reinterpret_cast<const uint32_t*>(src)[c2];
        const float w0 = wp_bf16lo(raw), w1 = wp_bf16hi(raw);
        const float2 g = reinterpret_cast<const float2*>(gamma)[c2];
        const float2 b = reinterpret_cast<const float2*>(beta)[c2];
        up = raw;
        uf = wp_pack_bf16(w0 * g.x, w1 * g.y);
        dotb = fmaf(w1, b.y, fmaf(w0, b.x, dotb));
      }
      reinterpret_cast<uint32_t*>(wp_fold + static_cast<size_t>(row) * (D + 8))[c2] = uf;
      if (row < 4 * DHp) {
        reinterpret_cast<uint32_t*>(w_plain + static_cast<size_t>(row) * D)[c2] = up;
        reinterpret_cast<uint32_t*>(wp_bare + static_cast<size_t>(row) * D)[c2] = uf;
      } else {
        reinterpret_cast<uint32_t*>(wb_bare + static_cast<size_t>(row - 4 * DHp) * D)[c2] = uf;
      }
    }
    dotb = wp_warp_sum(dotb) + extra_bias;
    if (lane < 8) {
      const bf hi = __float2bfloat16_rn(dotb);
      const bf lo = __float2bfloat16_rn(dotb - __bfloat162float(hi));
      wp_fold[static_cast<size_t>(row) * (D + 8) + D + lane] =
          (lane == 0) ? hi : (lane == 1 ? lo : __float2bfloat16_rn(0.f));
      if (lane == 0) b_bare[row] = hi;
    }
  }

  // 2) wp_f1 & bvec_f1 (identical to pack_af2_f1_kernel).
  {
    const int s = row;
    const int c = (s < 512) ? wp_f1_channel(s) : ((s < 516) ? s : -1);
    const bf* src = nullptr;
    float extra = 0.f;
    if (c >= 0) {
      if (c < 512) {
        const int pj = c >> 7;
        const int o = c & 127;
        src = ((pj == 0) ? wq : (pj == 1) ? wk : (pj == 2) ? wv : wg) + static_cast<size_t>(o) * D;
        if (pj == 3 && gb != nullptr) extra = __bfloat162float(gb[o]);
      } else {
        src = wb + static_cast<size_t>(c - 512) * D;
      }
    }
    const uint2 raw = (src != nullptr)
        ? *reinterpret_cast<const uint2*>(src + lane * 4)
        : make_uint2(0u, 0u);
    const float w0 = wp_bf16lo(raw.x), w1 = wp_bf16hi(raw.x);
    const float w2 = wp_bf16lo(raw.y), w3 = wp_bf16hi(raw.y);
    const float4 g = *reinterpret_cast<const float4*>(gamma + lane * 4);
    const float4 b = *reinterpret_cast<const float4*>(beta + lane * 4);
    const uint2 packed = make_uint2(
        wp_pack_bf16(w0 * g.x, w1 * g.y),
        wp_pack_bf16(w2 * g.z, w3 * g.w));
    *reinterpret_cast<uint2*>(wp_f1 + static_cast<size_t>(s) * D + lane * 4) = packed;
    const float dotb = wp_warp_sum(fmaf(w3, b.w, fmaf(w2, b.z, fmaf(w1, b.y, w0 * b.x)))) + extra;
    if (lane == 0) bvec_f1[(c >= 0) ? c : s] = dotb;
  }

  // 3) Copy wb, wo, bo (f32 + bf16), gb (bf16), gamma, beta.
  if (row < 4) {
    for (int k = lane; k < D; k += 32) {
      wb_dst[static_cast<size_t>(row) * D + k] = wb[static_cast<size_t>(row) * D + k];
    }
  } else if (row >= 4 && row < 4 + D) {
    const int r = row - 4;
    for (int k = lane; k < D; k += 32) {
      wo_dst[static_cast<size_t>(r) * D + k] = wo[static_cast<size_t>(r) * D + k];
    }
    if (r == 0) {
      for (int k = lane; k < D; k += 32) {
        const bf b_val = bo[k];
        bo_bf16[k] = b_val;
        bo_f32[k] = __bfloat162float(b_val);
        gb_bf16[k] = gb[k];
        gamma_dst[k] = gamma[k];
        beta_dst[k] = beta[k];
      }
    }
  }
}

__global__ void __launch_bounds__(256) pack_triattn_b1_sm80_kernel(
    const bf* __restrict__ w_plain, bf* __restrict__ wp_b1) {
  const int row_lin = static_cast<int>(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = threadIdx.x & 31;
  if (row_lin >= 8 * 128) return;
  const int blk = row_lin >> 7;
  const int s = row_lin & 127;
  const int d = wp_f1_channel(s);
  for (int kl = lane; kl < 64; kl += 32) {
    wp_b1[static_cast<size_t>(row_lin) * 64 + kl] =
        w_plain[static_cast<size_t>(blk * 64 + kl) * 128 + d];
  }
}

// ---------------------------------------------------------------------------
// SM90A TriMul & TriAttn pack (matches foldjet_{trimul,triattn}_sm90_ffi.cu exactly)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) pack_trimul_sm90_kernel(
    const bf* __restrict__ wp, const bf* __restrict__ bp,
    const bf* __restrict__ wg, const bf* __restrict__ bg,
    const bf* __restrict__ wo, const bf* __restrict__ bo,
    const bf* __restrict__ wgo, const bf* __restrict__ bgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    bf* __restrict__ w1, bf* __restrict__ wt5,
    bf* __restrict__ wo_dst, bf* __restrict__ wgo_dst,
    float* __restrict__ bg_bias, float* __restrict__ bp_bias,
    float* __restrict__ bo_bias, float* __restrict__ bgo_bias,
    float* __restrict__ ln_dst,
    int swap_halves) {
  constexpr long n_w1 = 512L * 128L;
  constexpr long n_wt = 5L * 128L * 128L;
  constexpr long n_wo = 128L * 128L;
  constexpr long total = n_w1 + n_wt + 2L * n_wo + 256L + 256L + 128L + 128L + 512L;
  for (long i = static_cast<long>(blockIdx.x) * 256 + threadIdx.x;
       i < total; i += static_cast<long>(gridDim.x) * 256) {
    if (i < n_w1) {
      const int row = static_cast<int>(i >> 7);
      const int col = static_cast<int>(i & 127);
      const int blk = row >> 6;
      const int in_blk = row & 63;
      const bool is_gate = (in_blk < 32);
      const int ch = blk * 32 + (in_blk & 31);
      const int src_ch = swap_halves ? (ch ^ 128) : ch;
      const bf* src = is_gate ? wg : wp;
      w1[i] = src[static_cast<long>(src_ch) * 128L + col];
    } else if (i < n_w1 + n_wt) {
      const long j = i - n_w1;
      const int t = static_cast<int>(j / (128L * 128L));
      const long e = j - static_cast<long>(t) * 128L * 128L;
      const int r = static_cast<int>(e >> 7);
      const int c = static_cast<int>(e & 127);
      if (t == 4) {
        wt5[j] = wgo[static_cast<long>(c) * 128L + r];
      } else {
        const bool is_gate = (t == 1 || t == 3);
        const int half_ch = (t >= 2) ? 128 : 0;
        const int src_ch = swap_halves ? ((half_ch + c) ^ 128) : (half_ch + c);
        const bf* src = is_gate ? wg : wp;
        wt5[j] = src[static_cast<long>(src_ch) * 128L + r];
      }
    } else if (i < n_w1 + n_wt + n_wo) {
      const long j = i - n_w1 - n_wt;
      wo_dst[j] = wo[j];
    } else if (i < n_w1 + n_wt + 2L * n_wo) {
      const long j = i - n_w1 - n_wt - n_wo;
      wgo_dst[j] = wgo[j];
    } else if (i < n_w1 + n_wt + 2L * n_wo + 256L) {
      const long j = i - n_w1 - n_wt - 2L * n_wo;
      const int src_j = swap_halves ? (static_cast<int>(j) ^ 128) : static_cast<int>(j);
      bg_bias[j] = __bfloat162float(bg[src_j]);
    } else if (i < n_w1 + n_wt + 2L * n_wo + 512L) {
      const long j = i - n_w1 - n_wt - 2L * n_wo - 256L;
      const int src_j = swap_halves ? (static_cast<int>(j) ^ 128) : static_cast<int>(j);
      bp_bias[j] = __bfloat162float(bp[src_j]);
    } else if (i < n_w1 + n_wt + 2L * n_wo + 640L) {
      const long j = i - n_w1 - n_wt - 2L * n_wo - 512L;
      bo_bias[j] = __bfloat162float(bo[j]);
    } else if (i < n_w1 + n_wt + 2L * n_wo + 768L) {
      const long j = i - n_w1 - n_wt - 2L * n_wo - 640L;
      bgo_bias[j] = __bfloat162float(bgo[j]);
    } else {
      const long j = i - n_w1 - n_wt - 2L * n_wo - 768L;
      const int which = static_cast<int>(j >> 7);
      const int c = static_cast<int>(j & 127);
      const float* src = (which == 0) ? gi : (which == 1) ? bi : (which == 2) ? go : bo_ln;
      ln_dst[j] = src[c];
    }
  }
}

__global__ void __launch_bounds__(256) pack_triattn_sm90_kernel(
    const bf* __restrict__ wq, const bf* __restrict__ wk,
    const bf* __restrict__ wv, const bf* __restrict__ wg,
    const bf* __restrict__ wb, const bf* __restrict__ gb,
    const bf* __restrict__ wo, const bf* __restrict__ bo,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    bf* __restrict__ w4, bf* __restrict__ wb16,
    float* __restrict__ wb_f32, float* __restrict__ gb_f32,
    float* __restrict__ bo_f32, bf* __restrict__ wo_dst,
    float* __restrict__ gamma_dst, float* __restrict__ beta_dst) {
  constexpr long n4 = 4L * 128L * 128L;
  constexpr long nb = 16L * 128L;
  constexpr long nwbf = 4L * 128L;
  constexpr long nwo = 128L * 128L;
  constexpr long total = n4 + nb + nwbf + 128L + 128L + nwo + 256L;
  for (long i = static_cast<long>(blockIdx.x) * 256 + threadIdx.x;
       i < total; i += static_cast<long>(gridDim.x) * 256) {
    if (i < n4) {
      const int t = static_cast<int>(i / (128L * 128L));
      const long e = i - static_cast<long>(t) * 128L * 128L;
      const bf* src = (t == 0) ? wq : (t == 1) ? wk : (t == 2) ? wv : wg;
      w4[i] = src[e];
    } else if (i < n4 + nb) {
      const long j = i - n4;
      wb16[j] = (j < nwbf) ? wb[j] : __float2bfloat16_rn(0.f);
    } else if (i < n4 + nb + nwbf) {
      const long j = i - n4 - nb;
      wb_f32[j] = __bfloat162float(wb[j]);
    } else if (i < n4 + nb + nwbf + 128L) {
      const long j = i - n4 - nb - nwbf;
      gb_f32[j] = __bfloat162float(gb[j]);
    } else if (i < n4 + nb + nwbf + 256L) {
      const long j = i - n4 - nb - nwbf - 128L;
      bo_f32[j] = __bfloat162float(bo[j]);
    } else if (i < n4 + nb + nwbf + 256L + nwo) {
      const long j = i - n4 - nb - nwbf - 256L;
      wo_dst[j] = wo[j];
    } else {
      const long j = i - n4 - nb - nwbf - 256L - nwo;
      if (j < 128L) gamma_dst[j] = gamma[j];
      else beta_dst[j - 128L] = beta[j - 128L];
    }
  }
}

__global__ void write_header_kernel(Tc2WeightSlabHeader* dst, Tc2WeightSlabHeader hdr) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *dst = hdr;
  }
}

__global__ void write_block_offsets_kernel(
    Tc2BlockWeightOffsets* dst, Tc2BlockWeightOffsets off) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *dst = off;
  }
}

// Two-pass-free float2 (l2_norm, max_abs) summary kernel for Shadow Oracle diagnostics.
__global__ void __launch_bounds__(256) pair_summary_reduce_kernel(
    const bf* __restrict__ data, uint64_t n, float* __restrict__ out_2) {
  __shared__ double s_sum[256];
  __shared__ float s_max[256];
  double acc = 0.0;
  float mx = 0.f;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const float v = __bfloat162float(data[i]);
    const float av = fabsf(v);
    acc += static_cast<double>(v) * static_cast<double>(v);
    if (av > mx) mx = av;
  }
  s_sum[threadIdx.x] = acc;
  s_max[threadIdx.x] = mx;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
      if (s_max[threadIdx.x + stride] > s_max[threadIdx.x]) {
        s_max[threadIdx.x] = s_max[threadIdx.x + stride];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out_2[0] = static_cast<float>(sqrt(s_sum[0]));
    out_2[1] = s_max[0];
  }
}

inline cudaError_t copy_if_present(
    void* dst, const void* src, uint64_t bytes, cudaStream_t stream) {
  if (src != nullptr && bytes > 0) {
    return cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice, stream);
  }
  if (bytes > 0) {
    return cudaMemsetAsync(dst, 0, static_cast<size_t>(bytes), stream);
  }
  return cudaSuccess;
}

inline Tc2Status pack_aux_sublayers(
    uint8_t* slab, const Tc2BlockWeightOffsets& o, const RawEvoBlockViews& rv, cudaStream_t stream) {
  // Enforce all-or-nothing aux sublayer packing (never silently zero-fill missing weights).
  const void* aux_ptrs[] = {
      rv.opm.ln_scale, rv.opm.ln_offset, rv.opm.left_w, rv.opm.right_w,
      rv.opm.left_b, rv.opm.right_b, rv.opm.out_w, rv.opm.out_b,
      rv.msa_row.ln_m_scale, rv.msa_row.ln_m_offset, rv.msa_row.ln_z_scale, rv.msa_row.ln_z_offset,
      rv.msa_row.qkvg, rv.msa_row.feat_2d, rv.msa_row.gb, rv.msa_row.wo, rv.msa_row.bo,
      rv.msa_col.ln_m_scale, rv.msa_col.ln_m_offset, rv.msa_col.qkvg,
      rv.msa_col.gb, rv.msa_col.wo, rv.msa_col.bo,
      rv.msa_trans.ln_scale, rv.msa_trans.ln_offset, rv.msa_trans.w1,
      rv.msa_trans.b1, rv.msa_trans.w2, rv.msa_trans.b2,
      rv.pair_trans.ln_scale, rv.pair_trans.ln_offset, rv.pair_trans.w1,
      rv.pair_trans.b1, rv.pair_trans.w2, rv.pair_trans.b2,
  };
  constexpr int kNumAux = static_cast<int>(sizeof(aux_ptrs) / sizeof(aux_ptrs[0]));
  int present = 0;
  for (int i = 0; i < kNumAux; ++i) {
    if (aux_ptrs[i] != nullptr) ++present;
  }
  if (present != 0 && present != kNumAux) {
    return TC2_ERR_INVALID_ARG;
  }
  if (present == 0) {
    cudaError_t err = cudaMemsetAsync(slab + o.opm.offset, 0, static_cast<size_t>(o.opm.bytes), stream);
    if (err == cudaSuccess) err = cudaMemsetAsync(slab + o.msa_row.offset, 0, static_cast<size_t>(o.msa_row.bytes), stream);
    if (err == cudaSuccess) err = cudaMemsetAsync(slab + o.msa_col.offset, 0, static_cast<size_t>(o.msa_col.bytes), stream);
    if (err == cudaSuccess) err = cudaMemsetAsync(slab + o.msa_trans.offset, 0, static_cast<size_t>(o.msa_trans.bytes), stream);
    if (err == cudaSuccess) err = cudaMemsetAsync(slab + o.pair_trans.offset, 0, static_cast<size_t>(o.pair_trans.bytes), stream);
    return (err == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }
  cudaError_t err = cudaSuccess;
  // OPM
  {
    uint8_t* p = slab + o.opm.offset;
    err = copy_if_present(p + OpmSublayerLayout::kLn, rv.opm.ln_scale, 256ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + OpmSublayerLayout::kLn + 256ULL * 4ULL, rv.opm.ln_offset, 256ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + OpmSublayerLayout::kLeftW, rv.opm.left_w, 256ULL * 32ULL * 2ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + OpmSublayerLayout::kRightW, rv.opm.right_w, 256ULL * 32ULL * 2ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + OpmSublayerLayout::kLeftRightB, rv.opm.left_b, 32ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + OpmSublayerLayout::kLeftRightB + 32ULL * 4ULL, rv.opm.right_b, 32ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + OpmSublayerLayout::kOutW, rv.opm.out_w, 32ULL * 32ULL * 128ULL * 2ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + OpmSublayerLayout::kOutB, rv.opm.out_b, 128ULL * 4ULL, stream);
    if (err != cudaSuccess) return TC2_ERR_CUDA;
  }
  // MSA row
  {
    uint8_t* p = slab + o.msa_row.offset;
    err = copy_if_present(p + MsaRowSublayerLayout::kLnM, rv.msa_row.ln_m_scale, 256ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaRowSublayerLayout::kLnM + 256ULL * 4ULL, rv.msa_row.ln_m_offset, 256ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaRowSublayerLayout::kLnZ, rv.msa_row.ln_z_scale, 128ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaRowSublayerLayout::kLnZ + 128ULL * 4ULL, rv.msa_row.ln_z_offset, 128ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaRowSublayerLayout::kQkvg, rv.msa_row.qkvg, 4ULL * 256ULL * 256ULL * 2ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaRowSublayerLayout::kFeat2d, rv.msa_row.feat_2d, 128ULL * 8ULL * 2ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaRowSublayerLayout::kGb, rv.msa_row.gb, 256ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaRowSublayerLayout::kWo, rv.msa_row.wo, 256ULL * 256ULL * 2ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaRowSublayerLayout::kBo, rv.msa_row.bo, 256ULL * 4ULL, stream);
    if (err != cudaSuccess) return TC2_ERR_CUDA;
  }
  // MSA col
  {
    uint8_t* p = slab + o.msa_col.offset;
    err = copy_if_present(p + MsaColSublayerLayout::kLnM, rv.msa_col.ln_m_scale, 256ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaColSublayerLayout::kLnM + 256ULL * 4ULL, rv.msa_col.ln_m_offset, 256ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaColSublayerLayout::kQkvg, rv.msa_col.qkvg, 4ULL * 256ULL * 256ULL * 2ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaColSublayerLayout::kGb, rv.msa_col.gb, 256ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaColSublayerLayout::kWo, rv.msa_col.wo, 256ULL * 256ULL * 2ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaColSublayerLayout::kBo, rv.msa_col.bo, 256ULL * 4ULL, stream);
    if (err != cudaSuccess) return TC2_ERR_CUDA;
  }
  // MSA trans
  {
    uint8_t* p = slab + o.msa_trans.offset;
    err = copy_if_present(p + MsaTransSublayerLayout::kLnM, rv.msa_trans.ln_scale, 256ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaTransSublayerLayout::kLnM + 256ULL * 4ULL, rv.msa_trans.ln_offset, 256ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaTransSublayerLayout::kW1, rv.msa_trans.w1, 256ULL * 1024ULL * 2ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaTransSublayerLayout::kB1, rv.msa_trans.b1, 1024ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaTransSublayerLayout::kW2, rv.msa_trans.w2, 1024ULL * 256ULL * 2ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + MsaTransSublayerLayout::kB2, rv.msa_trans.b2, 256ULL * 4ULL, stream);
    if (err != cudaSuccess) return TC2_ERR_CUDA;
  }
  // Pair trans
  {
    uint8_t* p = slab + o.pair_trans.offset;
    err = copy_if_present(p + PairTransSublayerLayout::kLnZ, rv.pair_trans.ln_scale, 128ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + PairTransSublayerLayout::kLnZ + 128ULL * 4ULL, rv.pair_trans.ln_offset, 128ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + PairTransSublayerLayout::kW1, rv.pair_trans.w1, 128ULL * 512ULL * 2ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + PairTransSublayerLayout::kB1, rv.pair_trans.b1, 512ULL * 4ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + PairTransSublayerLayout::kW2, rv.pair_trans.w2, 512ULL * 128ULL * 2ULL, stream);
    if (err == cudaSuccess) err = copy_if_present(p + PairTransSublayerLayout::kB2, rv.pair_trans.b2, 128ULL * 4ULL, stream);
    if (err != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

}  // namespace

Tc2Status tc2_trunk_pack_block_sm120(const Tc2PackBlockArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->raw_params_ptr || !args->out_slab_base) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->raw_params_bytes != sizeof(RawEvoBlockViews) ||
      args->dims->C_z != 128u || args->dims->N_blocks == 0u ||
      args->block_index >= args->dims->N_blocks) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t arch_id = args->ctx->arch_id;
  const uint32_t num_blocks = args->dims->N_blocks;
  const uint64_t required = wl_total_slab_bytes(arch_id, num_blocks);
  if (args->out_slab_bytes < required) {
    return TC2_ERR_OOM;
  }
  auto* slab = static_cast<uint8_t*>(args->out_slab_base);
  if ((reinterpret_cast<uintptr_t>(slab) % TC2_WEIGHT_SLAB_ALIGN) != 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const auto& rv = *static_cast<const RawEvoBlockViews*>(args->raw_params_ptr);
  const Tc2BlockWeightOffsets o = wl_compute_block_offsets(arch_id, num_blocks, args->block_index);

  // Pack TriMul out (swap=0) and in (swap=1).
  for (int d = 0; d < 2; ++d) {
    const RawTriMulViews& tv = (d == 0) ? rv.tm_out : rv.tm_in;
    if (!tv.wp || !tv.bp || !tv.wg || !tv.bg || !tv.wo || !tv.bo ||
        !tv.wgo || !tv.bgo || !tv.gi || !tv.bi || !tv.go || !tv.bo_ln) {
      return TC2_ERR_INVALID_ARG;
    }
    uint8_t* p = slab + (d == 0 ? o.trimul_out.offset : o.trimul_in.offset);
    constexpr int items = 4 * 128 + 2 * 128;
    pack_trimul_sm80_kernel<<<(items + 7) / 8, 256, 0, stream>>>(
        static_cast<const bf*>(tv.wp), static_cast<const bf*>(tv.bp),
        static_cast<const bf*>(tv.wg), static_cast<const bf*>(tv.bg),
        static_cast<const bf*>(tv.wo), static_cast<const bf*>(tv.bo),
        static_cast<const bf*>(tv.wgo), static_cast<const bf*>(tv.bgo),
        tv.gi, tv.bi, tv.go, tv.bo_ln,
        reinterpret_cast<bf*>(p + TriMulSm80Layout::kW1),
        reinterpret_cast<float*>(p + TriMulSm80Layout::kVs),
        reinterpret_cast<float*>(p + TriMulSm80Layout::kVb),
        reinterpret_cast<bf*>(p + TriMulSm80Layout::kWo3),
        reinterpret_cast<float*>(p + TriMulSm80Layout::kSo),
        reinterpret_cast<float*>(p + TriMulSm80Layout::kEo),
        reinterpret_cast<bf*>(p + TriMulSm80Layout::kWg3),
        reinterpret_cast<float*>(p + TriMulSm80Layout::kSg),
        reinterpret_cast<float*>(p + TriMulSm80Layout::kEg),
        reinterpret_cast<bf*>(p + TriMulSm80Layout::kWdx),
        reinterpret_cast<bf*>(p + TriMulSm80Layout::kWoT),
        reinterpret_cast<float*>(p + TriMulSm80Layout::kSpx),
        reinterpret_cast<float*>(p + TriMulSm80Layout::kEo2),
        reinterpret_cast<float*>(p + TriMulSm80Layout::kGi),
        d);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  // Pack TriAttn start (0) and end (1).
  for (int d = 0; d < 2; ++d) {
    const RawTriAttnViews& av = (d == 0) ? rv.ta_start : rv.ta_end;
    if (!av.wq || !av.wk || !av.wv || !av.wg || !av.wb || !av.gb ||
        !av.wo || !av.bo || !av.gamma || !av.beta) {
      return TC2_ERR_INVALID_ARG;
    }
    uint8_t* p = slab + (d == 0 ? o.triattn_start.offset : o.triattn_end.offset);
    constexpr int NR = 4 * 128 + 8;
    pack_triattn_sm80_kernel<<<(NR + 7) / 8, 256, 0, stream>>>(
        static_cast<const bf*>(av.wq), static_cast<const bf*>(av.wk),
        static_cast<const bf*>(av.wv), static_cast<const bf*>(av.wg),
        static_cast<const bf*>(av.wb), static_cast<const bf*>(av.gb),
        static_cast<const bf*>(av.wo), static_cast<const bf*>(av.bo),
        av.gamma, av.beta,
        reinterpret_cast<bf*>(p + TriAttnSm80Layout::kWpFold),
        reinterpret_cast<bf*>(p + TriAttnSm80Layout::kWPlain),
        reinterpret_cast<bf*>(p + TriAttnSm80Layout::kWpBare),
        reinterpret_cast<bf*>(p + TriAttnSm80Layout::kWbBare),
        reinterpret_cast<bf*>(p + TriAttnSm80Layout::kBBare),
        reinterpret_cast<bf*>(p + TriAttnSm80Layout::kWpF1),
        reinterpret_cast<float*>(p + TriAttnSm80Layout::kBvecF1),
        reinterpret_cast<bf*>(p + TriAttnSm80Layout::kWb),
        reinterpret_cast<bf*>(p + TriAttnSm80Layout::kWo),
        reinterpret_cast<float*>(p + TriAttnSm80Layout::kBoF32),
        reinterpret_cast<bf*>(p + TriAttnSm80Layout::kBoBf16),
        reinterpret_cast<bf*>(p + TriAttnSm80Layout::kGbBf16),
        reinterpret_cast<float*>(p + TriAttnSm80Layout::kGamma),
        reinterpret_cast<float*>(p + TriAttnSm80Layout::kBeta));
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    pack_triattn_b1_sm80_kernel<<<(8 * 128 + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const bf*>(p + TriAttnSm80Layout::kWPlain),
        reinterpret_cast<bf*>(p + TriAttnSm80Layout::kWpB1));
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  const Tc2Status aux_st = pack_aux_sublayers(slab, o, rv, stream);
  if (aux_st != TC2_OK) return aux_st;

  // Write block descriptor directly into slab table on stream (async, capture-safe).
  auto* tbl = reinterpret_cast<Tc2BlockWeightOffsets*>(slab + wl_table_offset());
  write_block_offsets_kernel<<<1, 1, 0, stream>>>(tbl + args->block_index, o);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  if (args->out_offsets) {
    *args->out_offsets = o;
  }
  return TC2_OK;
}

Tc2Status tc2_trunk_pack_block_sm90(const Tc2PackBlockArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->raw_params_ptr || !args->out_slab_base) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->raw_params_bytes != sizeof(RawEvoBlockViews) ||
      args->dims->C_z != 128u || args->dims->N_blocks == 0u ||
      args->block_index >= args->dims->N_blocks) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t arch_id = args->ctx->arch_id;
  const uint32_t num_blocks = args->dims->N_blocks;
  const uint64_t required = wl_total_slab_bytes(arch_id, num_blocks);
  if (args->out_slab_bytes < required) {
    return TC2_ERR_OOM;
  }
  auto* slab = static_cast<uint8_t*>(args->out_slab_base);
  if ((reinterpret_cast<uintptr_t>(slab) % TC2_WEIGHT_SLAB_ALIGN) != 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const auto& rv = *static_cast<const RawEvoBlockViews*>(args->raw_params_ptr);
  const Tc2BlockWeightOffsets o = wl_compute_block_offsets(arch_id, num_blocks, args->block_index);

  for (int d = 0; d < 2; ++d) {
    const RawTriMulViews& tv = (d == 0) ? rv.tm_out : rv.tm_in;
    if (!tv.wp || !tv.bp || !tv.wg || !tv.bg || !tv.wo || !tv.bo ||
        !tv.wgo || !tv.bgo || !tv.gi || !tv.bi || !tv.go || !tv.bo_ln) {
      return TC2_ERR_INVALID_ARG;
    }
    uint8_t* p = slab + (d == 0 ? o.trimul_out.offset : o.trimul_in.offset);
    pack_trimul_sm90_kernel<<<580, 256, 0, stream>>>(
        static_cast<const bf*>(tv.wp), static_cast<const bf*>(tv.bp),
        static_cast<const bf*>(tv.wg), static_cast<const bf*>(tv.bg),
        static_cast<const bf*>(tv.wo), static_cast<const bf*>(tv.bo),
        static_cast<const bf*>(tv.wgo), static_cast<const bf*>(tv.bgo),
        tv.gi, tv.bi, tv.go, tv.bo_ln,
        reinterpret_cast<bf*>(p + TriMulSm90Layout::kW1),
        reinterpret_cast<bf*>(p + TriMulSm90Layout::kWt5),
        reinterpret_cast<bf*>(p + TriMulSm90Layout::kWo),
        reinterpret_cast<bf*>(p + TriMulSm90Layout::kWgo),
        reinterpret_cast<float*>(p + TriMulSm90Layout::kBgBias),
        reinterpret_cast<float*>(p + TriMulSm90Layout::kBpBias),
        reinterpret_cast<float*>(p + TriMulSm90Layout::kBoBias),
        reinterpret_cast<float*>(p + TriMulSm90Layout::kBgoBias),
        reinterpret_cast<float*>(p + TriMulSm90Layout::kGi),
        d);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  for (int d = 0; d < 2; ++d) {
    const RawTriAttnViews& av = (d == 0) ? rv.ta_start : rv.ta_end;
    if (!av.wq || !av.wk || !av.wv || !av.wg || !av.wb || !av.gb ||
        !av.wo || !av.bo || !av.gamma || !av.beta) {
      return TC2_ERR_INVALID_ARG;
    }
    uint8_t* p = slab + (d == 0 ? o.triattn_start.offset : o.triattn_end.offset);
    pack_triattn_sm90_kernel<<<320, 256, 0, stream>>>(
        static_cast<const bf*>(av.wq), static_cast<const bf*>(av.wk),
        static_cast<const bf*>(av.wv), static_cast<const bf*>(av.wg),
        static_cast<const bf*>(av.wb), static_cast<const bf*>(av.gb),
        static_cast<const bf*>(av.wo), static_cast<const bf*>(av.bo),
        av.gamma, av.beta,
        reinterpret_cast<bf*>(p + TriAttnSm90Layout::kW4),
        reinterpret_cast<bf*>(p + TriAttnSm90Layout::kWb16),
        reinterpret_cast<float*>(p + TriAttnSm90Layout::kWbF32),
        reinterpret_cast<float*>(p + TriAttnSm90Layout::kGbF32),
        reinterpret_cast<float*>(p + TriAttnSm90Layout::kBoF32),
        reinterpret_cast<bf*>(p + TriAttnSm90Layout::kWo),
        reinterpret_cast<float*>(p + TriAttnSm90Layout::kGamma),
        reinterpret_cast<float*>(p + TriAttnSm90Layout::kBeta));
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  const Tc2Status aux_st = pack_aux_sublayers(slab, o, rv, stream);
  if (aux_st != TC2_OK) return aux_st;

  auto* tbl = reinterpret_cast<Tc2BlockWeightOffsets*>(slab + wl_table_offset());
  write_block_offsets_kernel<<<1, 1, 0, stream>>>(tbl + args->block_index, o);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  if (args->out_offsets) {
    *args->out_offsets = o;
  }
  return TC2_OK;
}

Tc2Status tc2_trunk_write_slab_header_async(
    void* slab_base,
    const Tc2WeightSlabHeader& header,
    const Tc2BlockWeightOffsets* block_offsets,
    uint32_t num_blocks,
    Tc2StreamHandle stream) {
  if (!slab_base) return TC2_ERR_INVALID_ARG;
  auto s = static_cast<cudaStream_t>(stream);
  write_header_kernel<<<1, 1, 0, s>>>(
      static_cast<Tc2WeightSlabHeader*>(slab_base), header);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  if (block_offsets != nullptr) {
    auto* tbl = reinterpret_cast<Tc2BlockWeightOffsets*>(
        static_cast<uint8_t*>(slab_base) + wl_table_offset());
    for (uint32_t b = 0; b < num_blocks; ++b) {
      write_block_offsets_kernel<<<1, 1, 0, s>>>(tbl + b, block_offsets[b]);
      if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    }
  }
  return TC2_OK;
}

Tc2Status tc2_trunk_copy_async(
    void* dst, const void* src, uint64_t bytes, Tc2StreamHandle stream) {
  if (bytes == 0) return TC2_OK;
  if (!dst || !src) return TC2_ERR_INVALID_ARG;
  cudaError_t err = cudaMemcpyAsync(
      dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice,
      static_cast<cudaStream_t>(stream));
  return err == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
}

// In-place-safe BF16 elementwise add (dst may alias a or b; no __restrict__).
__global__ void __launch_bounds__(256) add_bf16_kernel(
    bf* dst, const bf* a, const bf* b, uint64_t n) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    dst[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
  }
}

Tc2Status tc2_trunk_add_bf16_async(
    void* dst, const void* a, const void* b, uint64_t num_elems, Tc2StreamHandle stream) {
  if (num_elems == 0) return TC2_OK;
  if (!dst || !a || !b) return TC2_ERR_INVALID_ARG;
  const uint64_t blocks = (num_elems + 255ULL) / 256ULL;
  const unsigned grid = static_cast<unsigned>(blocks > 65535ULL ? 65535ULL : blocks);
  add_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<bf*>(dst), static_cast<const bf*>(a), static_cast<const bf*>(b), num_elems);
  return cudaGetLastError() == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status tc2_trunk_pair_summary_async(
    const void* pair_bf16, uint64_t num_elems, float* out_l2_maxabs_2, Tc2StreamHandle stream) {
  if (!pair_bf16 || !out_l2_maxabs_2) return TC2_ERR_INVALID_ARG;
  // Single-CTA deterministic reduction (zero atomics, zero extra scratch, tiny diagnostic cost).
  pair_summary_reduce_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const bf*>(pair_bf16), num_elems, out_l2_maxabs_2);
  return cudaGetLastError() == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
}

}  // namespace tc2::trunk
