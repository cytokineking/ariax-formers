// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
// Bit-exact fused JAX ThreeFry-2x32 (partitionable=True) dropout mask generator.
// Derives the entire SafeKey split tree on-device from root uint32[2] key(s) with
// zero H2D key copies, zero scratch, zero dynamic allocations, and 0 B spills.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "../../abi/tc2_trunk_abi.h"

namespace {

__device__ __forceinline__ uint32_t tf_rotl32(uint32_t x, uint32_t d) {
  return (x << d) | (x >> (32u - d));
}

__device__ __forceinline__ void tf_round(uint32_t& x0, uint32_t& x1, uint32_t r) {
  x0 += x1;
  x1 = tf_rotl32(x1, r) ^ x0;
}

__device__ __forceinline__ void tf_threefry2x32(
    uint32_t k0, uint32_t k1, uint32_t c0, uint32_t c1,
    uint32_t& o0, uint32_t& o1) {
  const uint32_t k2 = k0 ^ k1 ^ 0x1BD11BDAu;
  uint32_t x0 = c0 + k0;
  uint32_t x1 = c1 + k1;
  tf_round(x0, x1, 13u);
  tf_round(x0, x1, 15u);
  tf_round(x0, x1, 26u);
  tf_round(x0, x1, 6u);
  x0 += k1;
  x1 += k2 + 1u;
  tf_round(x0, x1, 17u);
  tf_round(x0, x1, 29u);
  tf_round(x0, x1, 16u);
  tf_round(x0, x1, 24u);
  x0 += k2;
  x1 += k0 + 2u;
  tf_round(x0, x1, 13u);
  tf_round(x0, x1, 15u);
  tf_round(x0, x1, 26u);
  tf_round(x0, x1, 6u);
  x0 += k0;
  x1 += k1 + 3u;
  tf_round(x0, x1, 17u);
  tf_round(x0, x1, 29u);
  tf_round(x0, x1, 16u);
  tf_round(x0, x1, 24u);
  x0 += k1;
  x1 += k2 + 4u;
  tf_round(x0, x1, 13u);
  tf_round(x0, x1, 15u);
  tf_round(x0, x1, 26u);
  tf_round(x0, x1, 6u);
  x0 += k2;
  x1 += k0 + 5u;
  o0 = x0;
  o1 = x1;
}

__device__ __forceinline__ void tf_split_at(
    uint32_t k0, uint32_t k1, uint32_t idx, uint32_t& o0, uint32_t& o1) {
  tf_threefry2x32(k0, k1, 0u, idx, o0, o1);
}

// Exact match to jax._src.random.core._uniform(float32, 0, 1) + _bernoulli(mode='low').
__device__ __forceinline__ uint32_t tf_bernoulli_u8(
    uint32_t k0, uint32_t k1, uint64_t flat_idx, float keep_p) {
  uint32_t b0, b1;
  tf_threefry2x32(
      k0, k1,
      static_cast<uint32_t>(flat_idx >> 32u),
      static_cast<uint32_t>(flat_idx),
      b0, b1);
  const uint32_t u32 = b0 ^ b1;
  const uint32_t fbits = (u32 >> 9u) | 0x3F800000u;
  const float u = __uint_as_float(fbits) - 1.0f;
  return (u < keep_p) ? 1u : 0u;
}

__device__ __forceinline__ uint32_t tf_bernoulli_u8_u32(
    uint32_t k0, uint32_t k1, uint32_t flat_idx, float keep_p) {
  uint32_t b0, b1;
  tf_threefry2x32(k0, k1, 0u, flat_idx, b0, b1);
  const uint32_t u32 = b0 ^ b1;
  const uint32_t fbits = (u32 >> 9u) | 0x3F800000u;
  const float u = __uint_as_float(fbits) - 1.0f;
  return (u < keep_p) ? 1u : 0u;
}

__device__ __forceinline__ uint32_t tf_bernoulli4_u32(
    uint32_t k0, uint32_t k1, uint32_t base, float keep_p) {
  const uint32_t x0 = tf_bernoulli_u8_u32(k0, k1, base + 0u, keep_p);
  const uint32_t x1 = tf_bernoulli_u8_u32(k0, k1, base + 1u, keep_p);
  const uint32_t x2 = tf_bernoulli_u8_u32(k0, k1, base + 2u, keep_p);
  const uint32_t x3 = tf_bernoulli_u8_u32(k0, k1, base + 3u, keep_p);
  return x0 | (x1 << 8u) | (x2 << 16u) | (x3 << 24u);
}

__device__ __forceinline__ void tf_fill_site_from(
    uint8_t* __restrict__ dst,
    uint32_t k0, uint32_t k1, float keep_p,
    uint32_t n_elems, uint32_t start_vec16, uint32_t tid, uint32_t stride) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
  if (((addr & 15u) == 0u) && ((n_elems & 15u) == 0u)) {
    const uint32_t n_vec16 = n_elems >> 4u;
    uint4* __restrict__ dst16 = reinterpret_cast<uint4*>(dst);
    for (uint32_t v = start_vec16 + tid; v < n_vec16; v += stride) {
      const uint32_t base = v << 4u;
      uint4 out;
      out.x = tf_bernoulli4_u32(k0, k1, base + 0u, keep_p);
      out.y = tf_bernoulli4_u32(k0, k1, base + 4u, keep_p);
      out.z = tf_bernoulli4_u32(k0, k1, base + 8u, keep_p);
      out.w = tf_bernoulli4_u32(k0, k1, base + 12u, keep_p);
      dst16[v] = out;
    }
  } else if (start_vec16 == 0u && ((addr & 3u) == 0u) && ((n_elems & 3u) == 0u)) {
    const uint32_t n_vec = n_elems >> 2u;
    uint32_t* __restrict__ dst4 = reinterpret_cast<uint32_t*>(dst);
    for (uint32_t v = tid; v < n_vec; v += stride) {
      dst4[v] = tf_bernoulli4_u32(k0, k1, v << 2u, keep_p);
    }
  } else {
    const uint32_t start_i = start_vec16 << 4u;
    for (uint32_t i = start_i + tid; i < n_elems; i += stride) {
      dst[i] = static_cast<uint8_t>(tf_bernoulli_u8(k0, k1, static_cast<uint64_t>(i), keep_p));
    }
  }
}

__device__ __forceinline__ void tf_fill_site(
    uint8_t* __restrict__ dst,
    uint32_t k0, uint32_t k1, float keep_p,
    uint32_t n_elems, uint32_t tid, uint32_t stride) {
  tf_fill_site_from(dst, k0, k1, keep_p, n_elems, 0u, tid, stride);
}

// Derive (iter_key, next_carry) for block `blk` of _pack_evo_stack_keys.
__device__ __forceinline__ void tf_evo_advance(
    uint32_t root0, uint32_t root1, uint32_t steps,
    uint32_t& carry0, uint32_t& carry1,
    uint32_t& last_iter0, uint32_t& last_iter1) {
  uint32_t c0 = root0;
  uint32_t c1 = root1;
  uint32_t i0 = root0;
  uint32_t i1 = root1;
  for (uint32_t s = 0u; s < steps; ++s) {
    uint32_t nc0, nc1;
    tf_split_at(c0, c1, 0u, nc0, nc1);
    tf_split_at(c0, c1, 1u, i0, i1);
    c0 = nc0;
    c1 = nc1;
  }
  carry0 = c0;
  carry1 = c1;
  last_iter0 = i0;
  last_iter1 = i1;
}

__device__ __forceinline__ void tf_tmpl_multimer_key(
    uint32_t tmpl0, uint32_t tmpl1, uint32_t t, uint32_t b, uint32_t s,
    uint32_t& o0, uint32_t& o1) {
  uint32_t u0, u1, tk0, tk1, sr0, sr1, c0, c1, it0, it1;
  tf_split_at(tmpl0, tmpl1, 1u, u0, u1);
  tf_split_at(u0, u1, t, tk0, tk1);
  tf_split_at(tk0, tk1, 1u, sr0, sr1);
  tf_evo_advance(sr0, sr1, b + 1u, c0, c1, it0, it1);
  tf_split_at(it0, it1, 1u + s, o0, o1);
}

__device__ __forceinline__ void tf_tmpl_monomer_key(
    const uint32_t* __restrict__ mono_keys, uint32_t t, uint32_t b, uint32_t s,
    uint32_t& o0, uint32_t& o1) {
  uint32_t c0 = mono_keys[2u * t + 0u];
  uint32_t c1 = mono_keys[2u * t + 1u];
  for (uint32_t step = 0u; step < b; ++step) {
    uint32_t nc0, nc1;
    tf_split_at(c0, c1, 0u, nc0, nc1);
    c0 = nc0;
    c1 = nc1;
  }
  tf_split_at(c0, c1, 1u + s, o0, o1);
}

__device__ __forceinline__ void tf_sm_key(
    uint32_t sm0, uint32_t sm1, uint32_t l, uint32_t s,
    uint32_t& o0, uint32_t& o1) {
  uint32_t lk0, lk1;
  tf_split_at(sm0, sm1, l, lk0, lk1);
  tf_split_at(lk0, lk1, 1u + s, o0, o1);
}

__global__ __launch_bounds__(256) void tc2_threefry_evo_masks_kernel(
    const uint32_t* __restrict__ root_key,
    const float* __restrict__ msa_p_ptr,
    const float* __restrict__ pair_p_ptr,
    uint32_t L, uint32_t num_blocks, uint32_t c_m, uint32_t c_z,
    int opm_first, int write_msa, int write_pair,
    uint32_t* __restrict__ carry_out,
    uint8_t* __restrict__ keep_msa_u8,
    uint8_t* __restrict__ keep_pair_u8) {
  __shared__ uint32_t s_k[2];
  const uint32_t b = blockIdx.y;
  const uint32_t z = blockIdx.z;
  const bool is_msa = (write_msa != 0) && (z == 0u);
  const uint32_t p = (write_msa != 0) ? (z - 1u) : z;
  if (!is_msa && (write_pair == 0 || p >= 4u)) return;

  if (threadIdx.x == 0u) {
    uint32_t carry0, carry1, it0, it1, k0, k1;
    tf_evo_advance(root_key[0], root_key[1], b + 1u, carry0, carry1, it0, it1);
    if (carry_out != nullptr && b + 1u == num_blocks && blockIdx.x == 0u && z == 0u) {
      carry_out[0] = carry0;
      carry_out[1] = carry1;
    }
    const uint32_t split_idx = is_msa ? ((opm_first != 0) ? 2u : 1u) : (5u + p);
    tf_split_at(it0, it1, split_idx, k0, k1);
    s_k[0] = k0;
    s_k[1] = k1;
  }
  __syncthreads();

  const uint32_t k0 = s_k[0];
  const uint32_t k1 = s_k[1];
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  if (is_msa) {
    const uint32_t n_elems = L * c_m;
    tf_fill_site(keep_msa_u8 + static_cast<size_t>(b) * n_elems, k0, k1, *msa_p_ptr, n_elems, tid, stride);
  } else {
    const uint32_t n_elems = L * c_z;
    tf_fill_site(keep_pair_u8 + (static_cast<size_t>(b) * 4u + p) * n_elems, k0, k1, *pair_p_ptr, n_elems, tid, stride);
  }
}

__global__ __launch_bounds__(256) void tc2_threefry_tmpl_masks_kernel(
    const uint32_t* __restrict__ tmpl_key,
    const uint32_t* __restrict__ mono_tmpl_keys,
    const float* __restrict__ pair_p_ptr,
    uint32_t L, uint32_t num_templates, uint32_t num_tmpl_blocks, uint32_t c_t,
    int multimer_mode,
    uint8_t* __restrict__ keep_tmpl_u8) {
  __shared__ uint32_t s_k[2];
  const uint32_t tb = blockIdx.y;
  const uint32_t s = blockIdx.z;
  const uint32_t t = tb / num_tmpl_blocks;
  const uint32_t b = tb % num_tmpl_blocks;
  if (t >= num_templates || s >= 4u) return;

  if (threadIdx.x == 0u) {
    uint32_t k0, k1;
    if (multimer_mode != 0) {
      tf_tmpl_multimer_key(tmpl_key[0], tmpl_key[1], t, b, s, k0, k1);
    } else {
      tf_tmpl_monomer_key(mono_tmpl_keys, t, b, s, k0, k1);
    }
    s_k[0] = k0;
    s_k[1] = k1;
  }
  __syncthreads();
  const uint32_t k0 = s_k[0];
  const uint32_t k1 = s_k[1];
  const uint32_t n_elems = L * c_t;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  uint8_t* dst = keep_tmpl_u8 + (static_cast<size_t>(tb) * 4u + s) * n_elems;
  tf_fill_site(dst, k0, k1, *pair_p_ptr, n_elems, tid, stride);
}

__global__ __launch_bounds__(256) void tc2_threefry_sm_masks_kernel(
    const uint32_t* __restrict__ sm_key,
    const float* __restrict__ sm_p_ptr,
    uint32_t L, uint32_t num_sm_layers, uint32_t c_s,
    uint8_t* __restrict__ keep_sm_u8) {
  __shared__ uint32_t s_k[2];
  const uint32_t l = blockIdx.y;
  const uint32_t s = blockIdx.z;
  if (l >= num_sm_layers || s >= 2u) return;

  if (threadIdx.x == 0u) {
    uint32_t k0, k1;
    tf_sm_key(sm_key[0], sm_key[1], l, s, k0, k1);
    s_k[0] = k0;
    s_k[1] = k1;
  }
  __syncthreads();
  const uint32_t k0 = s_k[0];
  const uint32_t k1 = s_k[1];
  const uint32_t n_elems = L * c_s;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  uint8_t* dst = keep_sm_u8 + (static_cast<size_t>(l) * 2u + s) * n_elems;
  tf_fill_site(dst, k0, k1, *sm_p_ptr, n_elems, tid, stride);
}

// Single monolithic fused kernel producing ALL 280 sites for one recycle pass in one launch.
__global__ __launch_bounds__(256) void tc2_gen_all_masks_threefry_kernel(
    const uint32_t* __restrict__ evo_root,
    const uint32_t* __restrict__ sm_root,
    const uint32_t* __restrict__ mono_tmpl_keys,
    const float* __restrict__ msa_p_ptr,
    const float* __restrict__ pair_p_ptr,
    const float* __restrict__ sm_p_ptr,
    uint32_t L,
    uint32_t num_main_blocks, uint32_t num_extra_blocks,
    uint32_t num_templates, uint32_t num_tmpl_blocks, uint32_t num_sm_layers,
    uint32_t c_m, uint32_t c_z, uint32_t c_e, uint32_t c_t, uint32_t c_s,
    int opm_first, int multimer_mode, int include_af_split, int template_enabled,
    int has_extra_msa, int has_tmpl, int has_sm,
    uint8_t* __restrict__ keep_main_msa_u8,
    uint8_t* __restrict__ keep_main_pair_u8,
    uint8_t* __restrict__ keep_extra_pair_u8,
    uint8_t* __restrict__ keep_extra_msa_u8,
    uint8_t* __restrict__ keep_tmpl_u8,
    uint8_t* __restrict__ keep_sm_u8) {
  __shared__ uint32_t s_k[2];
  const uint32_t site_id = blockIdx.y;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;

  const uint32_t n_main_msa = num_main_blocks;
  const uint32_t n_main_pair = num_main_blocks * 4u;
  const uint32_t n_extra_pair = num_extra_blocks * 4u;
  const uint32_t n_extra_msa = (has_extra_msa != 0) ? num_extra_blocks : 0u;
  const uint32_t n_tmpl = (has_tmpl != 0) ? (num_templates * num_tmpl_blocks * 4u) : 0u;
  const uint32_t n_sm = (has_sm != 0) ? (num_sm_layers * 2u) : 0u;

  if (threadIdx.x == 0u) {
    // Root key tree matching prng_pack.py:667-750 (derived once per CTA instead of per thread).
    uint32_t cur0 = evo_root[0];
    uint32_t cur1 = evo_root[1];
    if (multimer_mode != 0 && include_af_split != 0) {
      uint32_t n0, n1;
      tf_split_at(cur0, cur1, 1u, n0, n1);
      cur0 = n0;
      cur1 = n1;
    }
    uint32_t tmpl0 = 0u, tmpl1 = 0u;
    if (multimer_mode != 0 && template_enabled != 0) {
      uint32_t nc0, nc1;
      tf_split_at(cur0, cur1, 0u, nc0, nc1);
      tf_split_at(cur0, cur1, 1u, tmpl0, tmpl1);
      cur0 = nc0;
      cur1 = nc1;
    }
    uint32_t extra_root0, extra_root1;
    if (multimer_mode != 0) {
      uint32_t nc0, nc1;
      tf_split_at(cur0, cur1, 0u, nc0, nc1);
      tf_split_at(cur0, cur1, 1u, extra_root0, extra_root1);
    } else {
      extra_root0 = cur0;
      extra_root1 = cur1;
    }

    uint32_t off = 0u;
    uint32_t k0 = 0u, k1 = 0u;
    if (site_id < off + n_main_msa + n_main_pair) {
      uint32_t ec0, ec1, eit0, eit1;
      tf_evo_advance(extra_root0, extra_root1, num_extra_blocks, ec0, ec1, eit0, eit1);
      uint32_t main_root0, main_root1;
      if (multimer_mode != 0) {
        tf_split_at(ec0, ec1, 1u, main_root0, main_root1);
      } else {
        main_root0 = ec0;
        main_root1 = ec1;
      }
      const uint32_t local = site_id - off;
      if (local < n_main_msa) {
        uint32_t c0, c1, it0, it1;
        tf_evo_advance(main_root0, main_root1, local + 1u, c0, c1, it0, it1);
        tf_split_at(it0, it1, (opm_first != 0) ? 2u : 1u, k0, k1);
      } else {
        const uint32_t lp = local - n_main_msa;
        const uint32_t b = lp >> 2u;
        const uint32_t p = lp & 3u;
        uint32_t c0, c1, it0, it1;
        tf_evo_advance(main_root0, main_root1, b + 1u, c0, c1, it0, it1);
        tf_split_at(it0, it1, 5u + p, k0, k1);
      }
    } else if (site_id < (off += n_main_msa + n_main_pair) + n_extra_pair + n_extra_msa) {
      const uint32_t local = site_id - off;
      if (local < n_extra_pair) {
        const uint32_t b = local >> 2u;
        const uint32_t p = local & 3u;
        uint32_t c0, c1, it0, it1;
        tf_evo_advance(extra_root0, extra_root1, b + 1u, c0, c1, it0, it1);
        tf_split_at(it0, it1, 5u + p, k0, k1);
      } else {
        const uint32_t b = local - n_extra_pair;
        uint32_t c0, c1, it0, it1;
        tf_evo_advance(extra_root0, extra_root1, b + 1u, c0, c1, it0, it1);
        tf_split_at(it0, it1, (opm_first != 0) ? 2u : 1u, k0, k1);
      }
    } else if (site_id < (off += n_extra_pair + n_extra_msa) + n_tmpl) {
      const uint32_t local = site_id - off;
      const uint32_t tb = local >> 2u;
      const uint32_t s = local & 3u;
      const uint32_t t = tb / num_tmpl_blocks;
      const uint32_t b = tb % num_tmpl_blocks;
      if (multimer_mode != 0) {
        tf_tmpl_multimer_key(tmpl0, tmpl1, t, b, s, k0, k1);
      } else {
        tf_tmpl_monomer_key(mono_tmpl_keys, t, b, s, k0, k1);
      }
    } else if (site_id < (off += n_tmpl) + n_sm) {
      const uint32_t local = site_id - off;
      tf_sm_key(sm_root[0], sm_root[1], local >> 1u, local & 1u, k0, k1);
    }
    s_k[0] = k0;
    s_k[1] = k1;
  }
  __syncthreads();

  const uint32_t k0 = s_k[0];
  const uint32_t k1 = s_k[1];
  uint32_t off = 0u;
  if (site_id < off + n_main_msa + n_main_pair) {
    const uint32_t local = site_id - off;
    if (local < n_main_msa) {
      const uint32_t n_elems = L * c_m;
      tf_fill_site(keep_main_msa_u8 + static_cast<size_t>(local) * n_elems, k0, k1, *msa_p_ptr, n_elems, tid, stride);
    } else {
      const uint32_t lp = local - n_main_msa;
      const uint32_t n_elems = L * c_z;
      tf_fill_site(keep_main_pair_u8 + static_cast<size_t>(lp) * n_elems, k0, k1, *pair_p_ptr, n_elems, tid, stride);
    }
    return;
  }
  off += n_main_msa + n_main_pair;
  if (site_id < off + n_extra_pair + n_extra_msa) {
    const uint32_t local = site_id - off;
    if (local < n_extra_pair) {
      const uint32_t n_elems = L * c_z;
      tf_fill_site(keep_extra_pair_u8 + static_cast<size_t>(local) * n_elems, k0, k1, *pair_p_ptr, n_elems, tid, stride);
    } else {
      const uint32_t b = local - n_extra_pair;
      const uint32_t n_elems = L * c_e;
      tf_fill_site(keep_extra_msa_u8 + static_cast<size_t>(b) * n_elems, k0, k1, *msa_p_ptr, n_elems, tid, stride);
    }
    return;
  }
  off += n_extra_pair + n_extra_msa;
  if (site_id < off + n_tmpl) {
    const uint32_t local = site_id - off;
    const uint32_t n_elems = L * c_t;
    tf_fill_site(keep_tmpl_u8 + static_cast<size_t>(local) * n_elems, k0, k1, *pair_p_ptr, n_elems, tid, stride);
    return;
  }
  off += n_tmpl;
  if (site_id < off + n_sm) {
    const uint32_t local = site_id - off;
    const uint32_t n_elems = L * c_s;
    tf_fill_site(keep_sm_u8 + static_cast<size_t>(local) * n_elems, k0, k1, *sm_p_ptr, n_elems, tid, stride);
  }
}

// 3-kernel zero-scratch derived-key-table path (<= 512 B staged in keep_main_msa_u8[0..511]):
//   1. tc2_derive_pass_iter_keys_kernel (1 warp): computes extra_iter[], main_iter[], and tmpl root ONCE.
//   2. tc2_expand_pass_masks_kernel (full grid): O(1) L2 key load + 1 split per site; skips [0..512) of main_msa[0].
//   3. tc2_finish_pass_head_kernel (1 warp): reads main_iter[0], syncs warp, writes keep_main_msa_u8[0..511].
// Strictly same-stream, zero global mutable state, zero ABI change, 100% CUDA-graph / CMDBUF=1 compatible.
constexpr uint32_t kTfPassTableBytes = 512u;
constexpr uint32_t kTfPassTableVec16 = kTfPassTableBytes >> 4u;  // 32 uint4s
constexpr uint32_t kTfPassTableMaxSlots = kTfPassTableBytes >> 3u;  // 64 uint32[2] key pairs

__global__ __launch_bounds__(32) void tc2_derive_pass_iter_keys_kernel(
    const uint32_t* __restrict__ evo_root,
    uint32_t num_main_blocks, uint32_t num_extra_blocks,
    int multimer_mode, int include_af_split, int template_enabled, int has_tmpl,
    uint32_t* __restrict__ key_table_u32) {
  if (threadIdx.x != 0u) return;
  uint32_t cur0 = evo_root[0];
  uint32_t cur1 = evo_root[1];
  if (multimer_mode != 0 && include_af_split != 0) {
    uint32_t n0, n1;
    tf_split_at(cur0, cur1, 1u, n0, n1);
    cur0 = n0;
    cur1 = n1;
  }
  uint32_t tmpl0 = 0u, tmpl1 = 0u;
  if (multimer_mode != 0 && template_enabled != 0) {
    uint32_t nc0, nc1;
    tf_split_at(cur0, cur1, 0u, nc0, nc1);
    tf_split_at(cur0, cur1, 1u, tmpl0, tmpl1);
    cur0 = nc0;
    cur1 = nc1;
  }
  uint32_t c0, c1;
  if (multimer_mode != 0) {
    uint32_t nc0, nc1;
    tf_split_at(cur0, cur1, 0u, nc0, nc1);
    tf_split_at(cur0, cur1, 1u, c0, c1);
  } else {
    c0 = cur0;
    c1 = cur1;
  }
  for (uint32_t b = 0u; b < num_extra_blocks; ++b) {
    uint32_t nc0, nc1, it0, it1;
    tf_split_at(c0, c1, 0u, nc0, nc1);
    tf_split_at(c0, c1, 1u, it0, it1);
    key_table_u32[2u * b + 0u] = it0;
    key_table_u32[2u * b + 1u] = it1;
    c0 = nc0;
    c1 = nc1;
  }
  if (multimer_mode != 0) {
    uint32_t mr0, mr1;
    tf_split_at(c0, c1, 1u, mr0, mr1);
    c0 = mr0;
    c1 = mr1;
  }
  const uint32_t main_off = num_extra_blocks;
  for (uint32_t b = 0u; b < num_main_blocks; ++b) {
    uint32_t nc0, nc1, it0, it1;
    tf_split_at(c0, c1, 0u, nc0, nc1);
    tf_split_at(c0, c1, 1u, it0, it1);
    key_table_u32[2u * (main_off + b) + 0u] = it0;
    key_table_u32[2u * (main_off + b) + 1u] = it1;
    c0 = nc0;
    c1 = nc1;
  }
  if (multimer_mode != 0 && template_enabled != 0 && has_tmpl != 0) {
    const uint32_t tmpl_off = num_extra_blocks + num_main_blocks;
    key_table_u32[2u * tmpl_off + 0u] = tmpl0;
    key_table_u32[2u * tmpl_off + 1u] = tmpl1;
  }
}

__global__ __launch_bounds__(256) void tc2_expand_pass_masks_kernel(
    const uint32_t* __restrict__ sm_root,
    const uint32_t* __restrict__ mono_tmpl_keys,
    const float* __restrict__ msa_p_ptr,
    const float* __restrict__ pair_p_ptr,
    const float* __restrict__ sm_p_ptr,
    uint32_t L,
    uint32_t num_main_blocks, uint32_t num_extra_blocks,
    uint32_t num_templates, uint32_t num_tmpl_blocks, uint32_t num_sm_layers,
    uint32_t c_m, uint32_t c_z, uint32_t c_e, uint32_t c_t, uint32_t c_s,
    int opm_first, int multimer_mode, int template_enabled,
    int has_extra_msa, int has_tmpl, int has_sm,
    uint8_t* __restrict__ keep_main_msa_u8,
    uint8_t* __restrict__ keep_main_pair_u8,
    uint8_t* __restrict__ keep_extra_pair_u8,
    uint8_t* __restrict__ keep_extra_msa_u8,
    uint8_t* __restrict__ keep_tmpl_u8,
    uint8_t* __restrict__ keep_sm_u8) {
  __shared__ uint32_t s_kt[2];
  const uint32_t site_id = blockIdx.y;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;

  const uint32_t n_main_msa = num_main_blocks;
  const uint32_t n_main_pair = num_main_blocks * 4u;
  const uint32_t n_extra_pair = num_extra_blocks * 4u;
  const uint32_t n_extra_msa = (has_extra_msa != 0) ? num_extra_blocks : 0u;
  const uint32_t n_tmpl = (has_tmpl != 0) ? (num_templates * num_tmpl_blocks * 4u) : 0u;
  const uint32_t n_sm = (has_sm != 0) ? (num_sm_layers * 2u) : 0u;

  if (threadIdx.x == 0u) {
    const uint32_t* key_table_u32 = reinterpret_cast<const uint32_t*>(keep_main_msa_u8);
    uint32_t off = 0u;
    uint32_t k0 = 0u, k1 = 0u;
    if (site_id < off + n_main_msa + n_main_pair) {
      const uint32_t local = site_id - off;
      if (local < n_main_msa) {
        const uint32_t slot = num_extra_blocks + local;
        tf_split_at(key_table_u32[2u * slot + 0u], key_table_u32[2u * slot + 1u],
                    (opm_first != 0) ? 2u : 1u, k0, k1);
      } else {
        const uint32_t lp = local - n_main_msa;
        const uint32_t slot = num_extra_blocks + (lp >> 2u);
        tf_split_at(key_table_u32[2u * slot + 0u], key_table_u32[2u * slot + 1u],
                    5u + (lp & 3u), k0, k1);
      }
    } else if (site_id < (off += n_main_msa + n_main_pair) + n_extra_pair + n_extra_msa) {
      const uint32_t local = site_id - off;
      if (local < n_extra_pair) {
        const uint32_t slot = local >> 2u;
        tf_split_at(key_table_u32[2u * slot + 0u], key_table_u32[2u * slot + 1u],
                    5u + (local & 3u), k0, k1);
      } else {
        const uint32_t slot = local - n_extra_pair;
        tf_split_at(key_table_u32[2u * slot + 0u], key_table_u32[2u * slot + 1u],
                    (opm_first != 0) ? 2u : 1u, k0, k1);
      }
    } else if (site_id < (off += n_extra_pair + n_extra_msa) + n_tmpl) {
      const uint32_t local = site_id - off;
      const uint32_t tb = local >> 2u;
      const uint32_t s = local & 3u;
      const uint32_t t = tb / num_tmpl_blocks;
      const uint32_t b = tb % num_tmpl_blocks;
      if (multimer_mode != 0) {
        const uint32_t tmpl_off = num_extra_blocks + num_main_blocks;
        tf_tmpl_multimer_key(
            (template_enabled != 0) ? key_table_u32[2u * tmpl_off + 0u] : 0u,
            (template_enabled != 0) ? key_table_u32[2u * tmpl_off + 1u] : 0u,
            t, b, s, k0, k1);
      } else {
        tf_tmpl_monomer_key(mono_tmpl_keys, t, b, s, k0, k1);
      }
    } else if (site_id < (off += n_tmpl) + n_sm) {
      const uint32_t local = site_id - off;
      tf_sm_key(sm_root[0], sm_root[1], local >> 1u, local & 1u, k0, k1);
    }
    s_kt[0] = k0;
    s_kt[1] = k1;
  }
  __syncthreads();

  const uint32_t k0 = s_kt[0];
  const uint32_t k1 = s_kt[1];
  uint32_t off = 0u;
  if (site_id < off + n_main_msa + n_main_pair) {
    const uint32_t local = site_id - off;
    if (local < n_main_msa) {
      const uint32_t n_elems = L * c_m;
      const uint32_t start_v = (local == 0u) ? kTfPassTableVec16 : 0u;
      tf_fill_site_from(
          keep_main_msa_u8 + static_cast<size_t>(local) * n_elems,
          k0, k1, *msa_p_ptr, n_elems, start_v, tid, stride);
    } else {
      const uint32_t lp = local - n_main_msa;
      const uint32_t n_elems = L * c_z;
      tf_fill_site(keep_main_pair_u8 + static_cast<size_t>(lp) * n_elems, k0, k1, *pair_p_ptr, n_elems, tid, stride);
    }
    return;
  }
  off += n_main_msa + n_main_pair;
  if (site_id < off + n_extra_pair + n_extra_msa) {
    const uint32_t local = site_id - off;
    if (local < n_extra_pair) {
      const uint32_t n_elems = L * c_z;
      tf_fill_site(keep_extra_pair_u8 + static_cast<size_t>(local) * n_elems, k0, k1, *pair_p_ptr, n_elems, tid, stride);
    } else {
      const uint32_t b = local - n_extra_pair;
      const uint32_t n_elems = L * c_e;
      tf_fill_site(keep_extra_msa_u8 + static_cast<size_t>(b) * n_elems, k0, k1, *msa_p_ptr, n_elems, tid, stride);
    }
    return;
  }
  off += n_extra_pair + n_extra_msa;
  if (site_id < off + n_tmpl) {
    const uint32_t local = site_id - off;
    const uint32_t n_elems = L * c_t;
    tf_fill_site(keep_tmpl_u8 + static_cast<size_t>(local) * n_elems, k0, k1, *pair_p_ptr, n_elems, tid, stride);
    return;
  }
  off += n_tmpl;
  if (site_id < off + n_sm) {
    const uint32_t local = site_id - off;
    const uint32_t n_elems = L * c_s;
    tf_fill_site(keep_sm_u8 + static_cast<size_t>(local) * n_elems, k0, k1, *sm_p_ptr, n_elems, tid, stride);
  }
}

__global__ __launch_bounds__(32) void tc2_finish_pass_head_kernel(
    uint32_t num_extra_blocks, int opm_first,
    const float* __restrict__ msa_p_ptr,
    uint8_t* __restrict__ buf) {
  const uint32_t lane = threadIdx.x;
  uint32_t k0 = 0u, k1 = 0u;
  if (lane == 0u) {
    const uint32_t* key_table_u32 = reinterpret_cast<const uint32_t*>(buf);
    tf_split_at(
        key_table_u32[2u * num_extra_blocks + 0u],
        key_table_u32[2u * num_extra_blocks + 1u],
        (opm_first != 0) ? 2u : 1u, k0, k1);
  }
  __syncwarp();
  k0 = __shfl_sync(0xFFFFFFFFu, k0, 0);
  k1 = __shfl_sync(0xFFFFFFFFu, k1, 0);
  const float keep_p = *msa_p_ptr;
  const uint32_t base = lane << 4u;
  uint4 out;
  out.x = tf_bernoulli4_u32(k0, k1, base + 0u, keep_p);
  out.y = tf_bernoulli4_u32(k0, k1, base + 4u, keep_p);
  out.z = tf_bernoulli4_u32(k0, k1, base + 8u, keep_p);
  out.w = tf_bernoulli4_u32(k0, k1, base + 12u, keep_p);
  reinterpret_cast<uint4*>(buf)[lane] = out;
}

// Returns: 0 = forced off (1-kernel), 1 = forced on (3-kernel table),
// -1 = auto (3-kernel table for L >= 256, 1-kernel for L < 256).
// Verified crossover on both RTX 5090 (sm_120a) and 700W H100 (sm_90a):
//   L <= 244: 1-kernel wins (-1.0..-6.8 us/pass, avoiding 2 extra launches)
//   L >= 457: 3-kernel table wins (-3.5..-9.5 us/pass, removing serial evo_advance).
inline int tf_key_table_mode() noexcept {
  const char* raw = std::getenv("BC2_CUDA_THREEFRY_KEY_TABLE");
  if (!raw || raw[0] == '\0') return -1;
  if (raw[0] == '0' && raw[1] == '\0') return 0;
  if (raw[0] == '1' && raw[1] == '\0') return 1;
  return -1;
}

inline uint32_t tf_grid_x(uint64_t site_elems) noexcept {
  const uint64_t elems_per_block = 256ULL * 16ULL;
  uint64_t gx = (site_elems + elems_per_block - 1ULL) / elems_per_block;
  if (gx < 1ULL) gx = 1ULL;
  if (gx > 32ULL) gx = 32ULL;
  return static_cast<uint32_t>(gx);
}

inline Tc2Status tf_check_cuda(cudaError_t err) noexcept {
  return (err == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

}  // namespace

extern "C" Tc2Status tc2_threefry_evo_masks_launch(
    cudaStream_t stream,
    const uint32_t* root_key,
    const float* msa_p,
    const float* pair_p,
    uint32_t L, uint32_t num_blocks, uint32_t c_m, uint32_t c_z,
    int opm_first, int write_msa, int write_pair,
    uint32_t* carry_out,
    uint8_t* keep_msa_u8,
    uint8_t* keep_pair_u8) {
  if (!root_key || !msa_p || !pair_p || L == 0u || num_blocks == 0u) return TC2_ERR_INVALID_ARG;
  if (write_msa && (!keep_msa_u8 || c_m == 0u)) return TC2_ERR_INVALID_ARG;
  if (write_pair && (!keep_pair_u8 || c_z == 0u)) return TC2_ERR_INVALID_ARG;
  if (!write_msa && !write_pair) return TC2_ERR_INVALID_ARG;
  const uint32_t num_sites = (write_msa ? 1u : 0u) + (write_pair ? 4u : 0u);
  const uint64_t ref_elems = write_pair ? (static_cast<uint64_t>(L) * c_z)
                                        : (static_cast<uint64_t>(L) * c_m);
  const dim3 grid(tf_grid_x(ref_elems), num_blocks, num_sites);
  const dim3 block(256u);
  tc2_threefry_evo_masks_kernel<<<grid, block, 0, stream>>>(
      root_key, msa_p, pair_p, L, num_blocks, c_m, c_z,
      opm_first, write_msa, write_pair, carry_out, keep_msa_u8, keep_pair_u8);
  return tf_check_cuda(cudaGetLastError());
}

extern "C" Tc2Status tc2_threefry_tmpl_masks_launch(
    cudaStream_t stream,
    const uint32_t* tmpl_key,
    const uint32_t* mono_tmpl_keys,
    const float* pair_p,
    uint32_t L, uint32_t num_templates, uint32_t num_tmpl_blocks, uint32_t c_t,
    int multimer_mode,
    uint8_t* keep_tmpl_u8) {
  if (!pair_p || !keep_tmpl_u8 || L == 0u || num_templates == 0u ||
      num_tmpl_blocks == 0u || c_t == 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  if (multimer_mode && !tmpl_key) return TC2_ERR_INVALID_ARG;
  if (!multimer_mode && !mono_tmpl_keys) return TC2_ERR_INVALID_ARG;
  const uint32_t tb = num_templates * num_tmpl_blocks;
  if (tb > 65535u) return TC2_ERR_INVALID_ARG;
  const dim3 grid(tf_grid_x(static_cast<uint64_t>(L) * c_t), tb, 4u);
  const dim3 block(256u);
  tc2_threefry_tmpl_masks_kernel<<<grid, block, 0, stream>>>(
      tmpl_key, mono_tmpl_keys, pair_p, L, num_templates, num_tmpl_blocks, c_t,
      multimer_mode, keep_tmpl_u8);
  return tf_check_cuda(cudaGetLastError());
}

extern "C" Tc2Status tc2_threefry_sm_masks_launch(
    cudaStream_t stream,
    const uint32_t* sm_key,
    const float* sm_p,
    uint32_t L, uint32_t num_sm_layers, uint32_t c_s,
    uint8_t* keep_sm_u8) {
  if (!sm_key || !sm_p || !keep_sm_u8 || L == 0u || num_sm_layers == 0u || c_s == 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  const dim3 grid(tf_grid_x(static_cast<uint64_t>(L) * c_s), num_sm_layers, 2u);
  const dim3 block(256u);
  tc2_threefry_sm_masks_kernel<<<grid, block, 0, stream>>>(
      sm_key, sm_p, L, num_sm_layers, c_s, keep_sm_u8);
  return tf_check_cuda(cudaGetLastError());
}

extern "C" Tc2Status tc2_trunk_gen_all_masks_threefry_launch(
    cudaStream_t stream,
    const uint32_t* evo_root,
    const uint32_t* sm_root,
    const uint32_t* mono_tmpl_keys,
    const float* msa_p,
    const float* pair_p,
    const float* sm_p,
    uint32_t L,
    uint32_t num_main_blocks, uint32_t num_extra_blocks,
    uint32_t num_templates, uint32_t num_tmpl_blocks, uint32_t num_sm_layers,
    uint32_t c_m, uint32_t c_z, uint32_t c_e, uint32_t c_t, uint32_t c_s,
    int opm_first, int multimer_mode, int include_af_split, int template_enabled,
    int has_extra_msa, int has_tmpl, int has_sm,
    uint8_t* keep_main_msa_u8,
    uint8_t* keep_main_pair_u8,
    uint8_t* keep_extra_pair_u8,
    uint8_t* keep_extra_msa_u8,
    uint8_t* keep_tmpl_u8,
    uint8_t* keep_sm_u8) {
  if (!evo_root || !sm_root || !msa_p || !pair_p || !sm_p || L == 0u ||
      c_m == 0u || c_z == 0u ||
      !keep_main_msa_u8 || !keep_main_pair_u8 || !keep_extra_pair_u8) {
    return TC2_ERR_INVALID_ARG;
  }
  if (has_extra_msa && (!keep_extra_msa_u8 || c_e == 0u)) return TC2_ERR_INVALID_ARG;
  if (has_tmpl && (!keep_tmpl_u8 || num_templates == 0u || num_tmpl_blocks == 0u || c_t == 0u)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (has_tmpl && !multimer_mode && !mono_tmpl_keys) return TC2_ERR_INVALID_ARG;
  if (has_sm && (!keep_sm_u8 || num_sm_layers == 0u || c_s == 0u)) return TC2_ERR_INVALID_ARG;

  const uint64_t total_sites =
      static_cast<uint64_t>(num_main_blocks) * 5ULL +
      static_cast<uint64_t>(num_extra_blocks) * (has_extra_msa ? 5ULL : 4ULL) +
      (has_tmpl ? static_cast<uint64_t>(num_templates) * num_tmpl_blocks * 4ULL : 0ULL) +
      (has_sm ? static_cast<uint64_t>(num_sm_layers) * 2ULL : 0ULL);
  if (total_sites == 0ULL || total_sites > 65535ULL) return TC2_ERR_INVALID_ARG;

  const uint64_t ref_elems = static_cast<uint64_t>(L) * c_z;
  const dim3 grid(tf_grid_x(ref_elems), static_cast<uint32_t>(total_sites), 1u);
  const dim3 block(256u);
  const uint64_t main_site_elems = static_cast<uint64_t>(L) * c_m;
  const uint64_t needed_slots =
      static_cast<uint64_t>(num_extra_blocks) +
      static_cast<uint64_t>(num_main_blocks) +
      ((multimer_mode != 0 && template_enabled != 0 && has_tmpl != 0) ? 1ULL : 0ULL);
  const int kt_mode = tf_key_table_mode();
  const bool want_key_table = (kt_mode == 1) || (kt_mode < 0 && L >= 256u);
  const bool use_key_table =
      want_key_table &&
      num_main_blocks > 0u &&
      main_site_elems >= kTfPassTableBytes &&
      ((main_site_elems & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(keep_main_msa_u8) & 15u) == 0u) &&
      needed_slots <= kTfPassTableMaxSlots;
  if (use_key_table) {
    tc2_derive_pass_iter_keys_kernel<<<1u, 32u, 0, stream>>>(
        evo_root, num_main_blocks, num_extra_blocks,
        multimer_mode, include_af_split, template_enabled, has_tmpl,
        reinterpret_cast<uint32_t*>(keep_main_msa_u8));
    Tc2Status st = tf_check_cuda(cudaGetLastError());
    if (st != TC2_OK) return st;
    tc2_expand_pass_masks_kernel<<<grid, block, 0, stream>>>(
        sm_root, mono_tmpl_keys, msa_p, pair_p, sm_p, L,
        num_main_blocks, num_extra_blocks, num_templates, num_tmpl_blocks, num_sm_layers,
        c_m, c_z, c_e, c_t, c_s,
        opm_first, multimer_mode, template_enabled,
        has_extra_msa, has_tmpl, has_sm,
        keep_main_msa_u8, keep_main_pair_u8, keep_extra_pair_u8,
        keep_extra_msa_u8, keep_tmpl_u8, keep_sm_u8);
    st = tf_check_cuda(cudaGetLastError());
    if (st != TC2_OK) return st;
    tc2_finish_pass_head_kernel<<<1u, 32u, 0, stream>>>(
        num_extra_blocks, opm_first, msa_p, keep_main_msa_u8);
    return tf_check_cuda(cudaGetLastError());
  }
  tc2_gen_all_masks_threefry_kernel<<<grid, block, 0, stream>>>(
      evo_root, sm_root, mono_tmpl_keys, msa_p, pair_p, sm_p, L,
      num_main_blocks, num_extra_blocks, num_templates, num_tmpl_blocks, num_sm_layers,
      c_m, c_z, c_e, c_t, c_s,
      opm_first, multimer_mode, include_af_split, template_enabled,
      has_extra_msa, has_tmpl, has_sm,
      keep_main_msa_u8, keep_main_pair_u8, keep_extra_pair_u8,
      keep_extra_msa_u8, keep_tmpl_u8, keep_sm_u8);
  return tf_check_cuda(cudaGetLastError());
}
