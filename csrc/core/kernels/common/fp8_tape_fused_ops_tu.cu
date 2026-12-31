// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Universal All-5-Arch (sm_80/86/89/90a/120a) Fused MXFP8 UE8M0 Activation Tape TU.
// Auto-discovered by bindcraft/cuda_trunk/build.py (kernels/common/*_tu.cu).
//
// Design:
// - Strict HybB+ precision laws: ONLY T2Z+ Z0/Z_bounds/TA_O/TM_tri/TM_planes use
//   132 B/row MXFP8 UE8M0 split-plane SoA. NEVER invoked for T1 Z0 or TA Q/K!
// - Exported via tc2_trunk_mxfp8_* (passes tc2_trunk.ver version script).
// - Zero cudaMalloc/cudaFree/ScratchPool/host-sync; 100% CUDA Graph capture-safe.
// - 0 B stack, 0 B spills across sm_80/86/89/90a/120a (hardware E4M3 PTX >= sm_890,
//   bit-exact branchless IEEE RN-even satfinite SW E4M3FN on sm_80/86).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../../abi/tc2_tape_abi.h"
#include "../../abi/tc2_trunk_abi.h"
#include "fp8_tape_codec.cuh"

namespace {

using tc2::fp8_tape::bf;
using tc2::fp8_tape::amax_to_ue8m0;
using tc2::fp8_tape::bf16x2_to_f2;
using tc2::fp8_tape::f2_to_bf16x2;
using tc2::fp8_tape::mxfp8_slice_cptrs;
using tc2::fp8_tape::mxfp8_slice_ptrs;
using tc2::fp8_tape::quad_pack_e4m3x8_ue8m0;
using tc2::fp8_tape::tc2_mxfp8_load_row_soa;
using tc2::fp8_tape::tc2_mxfp8_store_row_soa;
using tc2::fp8_tape::unpack_e4m3x8_bf16x8_scaled;

__device__ __forceinline__ void load_bf16_row_o16(
    const bf* __restrict__ src, int64_t row, int t8, float (&v)[16]) noexcept {
  const uint4* p4 = reinterpret_cast<const uint4*>(src + (row << 7)) + (t8 << 1);
  const uint4 w0 = __ldg(p4 + 0);
  const uint4 w1 = __ldg(p4 + 1);
  const float2 f0 = bf16x2_to_f2(w0.x);
  const float2 f1 = bf16x2_to_f2(w0.y);
  const float2 f2 = bf16x2_to_f2(w0.z);
  const float2 f3 = bf16x2_to_f2(w0.w);
  const float2 f4 = bf16x2_to_f2(w1.x);
  const float2 f5 = bf16x2_to_f2(w1.y);
  const float2 f6 = bf16x2_to_f2(w1.z);
  const float2 f7 = bf16x2_to_f2(w1.w);
  v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
  v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
  v[8] = f4.x; v[9] = f4.y; v[10] = f5.x; v[11] = f5.y;
  v[12] = f6.x; v[13] = f6.y; v[14] = f7.x; v[15] = f7.y;
}

__device__ __forceinline__ void store_bf16_row_o16(
    bf* __restrict__ dst, int64_t row, int t8, const float (&v)[16]) noexcept {
  uint4* p4 = reinterpret_cast<uint4*>(dst + (row << 7)) + (t8 << 1);
  p4[0] = make_uint4(
      f2_to_bf16x2(v[0], v[1]),
      f2_to_bf16x2(v[2], v[3]),
      f2_to_bf16x2(v[4], v[5]),
      f2_to_bf16x2(v[6], v[7]));
  p4[1] = make_uint4(
      f2_to_bf16x2(v[8], v[9]),
      f2_to_bf16x2(v[10], v[11]),
      f2_to_bf16x2(v[12], v[13]),
      f2_to_bf16x2(v[14], v[15]));
}

// Fused residual-add (optional) + BF16 live spine output + MXFP8 UE8M0 132 B/row tape save.
// Geometry: tpr=8 (o16, 32 rows/CTA, 256 thr/CTA), full-warp safe on arbitrary n_rows.
template <bool HAS_RES, bool WRITE_LIVE_BF16>
__global__ void __launch_bounds__(256)
tc2_mxfp8_save_z_o16_kernel(
    const bf* __restrict__ z_a,
    const bf* __restrict__ z_b,
    bf* __restrict__ z_live_out,
    uint8_t* __restrict__ dst_q,
    uint32_t* __restrict__ dst_s4,
    int64_t n_rows) {
  const int sub_r = static_cast<int>(threadIdx.x >> 3);
  const int t8 = static_cast<int>(threadIdx.x & 7u);
  const int64_t row = (static_cast<int64_t>(blockIdx.x) << 5) + sub_r;
  const bool valid = (row < n_rows);

  float v[16];
  if (valid) {
    load_bf16_row_o16(z_a, row, t8, v);
    if constexpr (HAS_RES) {
      float b[16];
      load_bf16_row_o16(z_b, row, t8, b);
      #pragma unroll
      for (int i = 0; i < 16; ++i) v[i] += b[i];
    }
    if constexpr (WRITE_LIVE_BF16) {
      store_bf16_row_o16(z_live_out, row, t8, v);
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = 0.0f;
  }
  // Full-warp safe: every lane enters __shfl_sync inside tc2_mxfp8_store_row_soa.
  tc2_mxfp8_store_row_soa(dst_q, dst_s4, row, t8, v, valid);
}

// Consumer MXFP8 UE8M0 132 B/row SoA unpack to BF16 (o16, 32 rows/CTA, 256 thr/CTA).
__global__ void __launch_bounds__(256)
tc2_mxfp8_load_z_o16_kernel(
    const uint8_t* __restrict__ src_q,
    const uint32_t* __restrict__ src_s4,
    bf* __restrict__ dst_bf16,
    int64_t n_rows) {
  const int sub_r = static_cast<int>(threadIdx.x >> 3);
  const int t8 = static_cast<int>(threadIdx.x & 7u);
  const int64_t row = (static_cast<int64_t>(blockIdx.x) << 5) + sub_r;
  if (row >= n_rows) return;
  float v[16];
  tc2_mxfp8_load_row_soa(src_q, src_s4, row, t8, v);
  store_bf16_row_o16(dst_bf16, row, t8, v);
}

// Contiguous 32-element block MXFP8 UE8M0 pack (works for head-major TA_O [4, T, 32]
// and channel-major TM_planes [2, 128, tm_T], provided n_elems % 32 == 0).
// Geometry: 4 consecutive lanes (q4 = lane & 3) pack 1 K32 block (8 elems/lane, 1x uint2 E4M3).
__global__ void __launch_bounds__(256)
tc2_mxfp8_pack_k32_kernel(
    const bf* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_s,
    int64_t n_blocks32) {
  const int q4 = static_cast<int>(threadIdx.x & 3u);
  const int64_t blk = (static_cast<int64_t>(blockIdx.x) << 6) + static_cast<int64_t>(threadIdx.x >> 2);
  const bool valid = (blk < n_blocks32);

  float v[8];
  if (valid) {
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(src_bf16) + (blk << 2) + q4);
    const float2 f0 = bf16x2_to_f2(w.x);
    const float2 f1 = bf16x2_to_f2(w.y);
    const float2 f2 = bf16x2_to_f2(w.z);
    const float2 f3 = bf16x2_to_f2(w.w);
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = 0.0f;
  }
  uint8_t exp_u8 = 127u;
  // All 4 lanes of a q4 quad share the exact same `blk` and `valid` predicate.
  const uint2 qv = quad_pack_e4m3x8_ue8m0(v, exp_u8);
  if (valid) {
    reinterpret_cast<uint2*>(dst_q)[(blk << 2) + q4] = qv;
    if (q4 == 0) {
      dst_s[blk] = exp_u8;
    }
  }
}

__global__ void __launch_bounds__(256)
tc2_mxfp8_unpack_k32_kernel(
    const uint8_t* __restrict__ src_q,
    const uint8_t* __restrict__ src_s,
    bf* __restrict__ dst_bf16,
    int64_t n_blocks32) {
  const int q4 = static_cast<int>(threadIdx.x & 3u);
  const int64_t blk = (static_cast<int64_t>(blockIdx.x) << 6) + static_cast<int64_t>(threadIdx.x >> 2);
  if (blk >= n_blocks32) return;
  const uint8_t exp_u8 = __ldg(src_s + blk);
  const uint2 qv = __ldg(reinterpret_cast<const uint2*>(src_q) + (blk << 2) + q4);
  reinterpret_cast<uint4*>(dst_bf16)[(blk << 2) + q4] = unpack_e4m3x8_bf16x8_scaled(qv, exp_u8);
}

static inline bool is_aligned_16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

static inline bool is_aligned_256(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 255u) == 0u;
}

static inline Tc2Status map_cuda_err(cudaError_t e) noexcept {
  if (e == cudaSuccess) return TC2_OK;
  if (e == cudaErrorInvalidValue) return TC2_ERR_INVALID_ARG;
  if (e == cudaErrorMemoryAllocation) return TC2_ERR_OOM;
  return TC2_ERR_CUDA;
}

static inline bool slice_fits_mxfp8(
    const void* tape_base, uint64_t tape_bytes, const Tc2TapeSlice& s, uint64_t n_elems) noexcept {
  if (!tape_base || !is_aligned_256(tape_base)) return false;
  if ((s.offset & 255ULL) != 0ULL) return false;
  const uint64_t need = tc2_mxfp8_elems_total_bytes(n_elems);
  if (s.bytes < need) return false;
  if (s.offset > tape_bytes || s.bytes > tape_bytes - s.offset) return false;
  return true;
}

}  // namespace

extern "C" {

// Fused residual-add (optional z_b != nullptr) + optional live BF16 spine write + MXFP8 UE8M0
// 132 B/row SoA tape write for [n_rows, 128] pair tensors (Z0, Z_bounds[1..4], TM_tri).
TC2_EXPORT Tc2Status tc2_trunk_mxfp8_save_z_fused(
    const void* z_a,
    const void* z_b_opt,
    void* z_live_out_opt,
    void* tape_slice_base,
    uint64_t n_rows,
    void* stream_v) {
  if (!z_a || !tape_slice_base || n_rows == 0ULL) return TC2_ERR_INVALID_ARG;
  if (!is_aligned_16(z_a) || !is_aligned_256(tape_slice_base)) return TC2_ERR_INVALID_ARG;
  if (z_b_opt && !is_aligned_16(z_b_opt)) return TC2_ERR_INVALID_ARG;
  if (z_live_out_opt && !is_aligned_16(z_live_out_opt)) return TC2_ERR_INVALID_ARG;
  const uint64_t grid_u64 = (n_rows + 31ULL) >> 5;
  if (grid_u64 > 0x7fffffffULL) return TC2_ERR_OVERFLOW;

  uint8_t* dst_q = nullptr;
  uint32_t* dst_s4 = nullptr;
  mxfp8_slice_ptrs(tape_slice_base, n_rows * 128ULL, &dst_q, &dst_s4);
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  const unsigned grid = static_cast<unsigned>(grid_u64);
  const int64_t nr = static_cast<int64_t>(n_rows);
  const bf* pa = static_cast<const bf*>(z_a);
  const bf* pb = static_cast<const bf*>(z_b_opt);
  bf* pl = static_cast<bf*>(z_live_out_opt);

  if (pb && pl) {
    tc2_mxfp8_save_z_o16_kernel<true, true><<<grid, 256, 0, stream>>>(pa, pb, pl, dst_q, dst_s4, nr);
  } else if (pb && !pl) {
    tc2_mxfp8_save_z_o16_kernel<true, false><<<grid, 256, 0, stream>>>(pa, pb, nullptr, dst_q, dst_s4, nr);
  } else if (!pb && pl) {
    tc2_mxfp8_save_z_o16_kernel<false, true><<<grid, 256, 0, stream>>>(pa, nullptr, pl, dst_q, dst_s4, nr);
  } else {
    tc2_mxfp8_save_z_o16_kernel<false, false><<<grid, 256, 0, stream>>>(pa, nullptr, nullptr, dst_q, dst_s4, nr);
  }
  return map_cuda_err(cudaGetLastError());
}

TC2_EXPORT Tc2Status tc2_trunk_mxfp8_save_z_slice(
    const void* z_a,
    const void* z_b_opt,
    void* z_live_out_opt,
    void* tape_base,
    uint64_t tape_bytes,
    Tc2TapeSlice slice,
    uint64_t n_rows,
    void* stream_v) {
  if (!slice_fits_mxfp8(tape_base, tape_bytes, slice, n_rows * 128ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  return tc2_trunk_mxfp8_save_z_fused(
      z_a, z_b_opt, z_live_out_opt,
      static_cast<uint8_t*>(tape_base) + slice.offset, n_rows, stream_v);
}

// Unpack [n_rows, 128] MXFP8 UE8M0 SoA split-plane back to BF16 (o16 consumer helper).
TC2_EXPORT Tc2Status tc2_trunk_mxfp8_load_z_bf16(
    const void* tape_slice_base,
    void* dst_bf16,
    uint64_t n_rows,
    void* stream_v) {
  if (!tape_slice_base || !dst_bf16 || n_rows == 0ULL) return TC2_ERR_INVALID_ARG;
  if (!is_aligned_256(tape_slice_base) || !is_aligned_16(dst_bf16)) return TC2_ERR_INVALID_ARG;
  const uint64_t grid_u64 = (n_rows + 31ULL) >> 5;
  if (grid_u64 > 0x7fffffffULL) return TC2_ERR_OVERFLOW;

  const uint8_t* src_q = nullptr;
  const uint32_t* src_s4 = nullptr;
  mxfp8_slice_cptrs(tape_slice_base, n_rows * 128ULL, &src_q, &src_s4);
  tc2_mxfp8_load_z_o16_kernel<<<static_cast<unsigned>(grid_u64), 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      src_q, src_s4, static_cast<bf*>(dst_bf16), static_cast<int64_t>(n_rows));
  return map_cuda_err(cudaGetLastError());
}

TC2_EXPORT Tc2Status tc2_trunk_mxfp8_load_z_slice_bf16(
    const void* tape_base,
    uint64_t tape_bytes,
    Tc2TapeSlice slice,
    void* dst_bf16,
    uint64_t n_rows,
    void* stream_v) {
  if (!slice_fits_mxfp8(tape_base, tape_bytes, slice, n_rows * 128ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  return tc2_trunk_mxfp8_load_z_bf16(
      static_cast<const uint8_t*>(tape_base) + slice.offset, dst_bf16, n_rows, stream_v);
}

// Generic contiguous 32-element block MXFP8 UE8M0 pack/unpack (n_elems % 32 == 0).
// Handles head-major TA_O [4, T, 32] and channel-major TM_planes [2, 128, tm_T] identically.
TC2_EXPORT Tc2Status tc2_trunk_mxfp8_pack_k32_soa(
    const void* src_bf16,
    void* tape_slice_base,
    uint64_t n_elems,
    void* stream_v) {
  if (!src_bf16 || !tape_slice_base || n_elems == 0ULL || (n_elems & 31ULL) != 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_aligned_16(src_bf16) || !is_aligned_256(tape_slice_base)) return TC2_ERR_INVALID_ARG;
  const uint64_t n_blocks32 = n_elems >> 5;
  const uint64_t grid_u64 = (n_blocks32 + 63ULL) >> 6;
  if (grid_u64 > 0x7fffffffULL) return TC2_ERR_OVERFLOW;

  uint8_t* dst_q = static_cast<uint8_t*>(tape_slice_base);
  uint8_t* dst_s = dst_q + tc2_mxfp8_elems_scale_offset(n_elems);
  tc2_mxfp8_pack_k32_kernel<<<static_cast<unsigned>(grid_u64), 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(src_bf16), dst_q, dst_s, static_cast<int64_t>(n_blocks32));
  return map_cuda_err(cudaGetLastError());
}

TC2_EXPORT Tc2Status tc2_trunk_mxfp8_unpack_k32_soa(
    const void* tape_slice_base,
    void* dst_bf16,
    uint64_t n_elems,
    void* stream_v) {
  if (!tape_slice_base || !dst_bf16 || n_elems == 0ULL || (n_elems & 31ULL) != 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_aligned_256(tape_slice_base) || !is_aligned_16(dst_bf16)) return TC2_ERR_INVALID_ARG;
  const uint64_t n_blocks32 = n_elems >> 5;
  const uint64_t grid_u64 = (n_blocks32 + 63ULL) >> 6;
  if (grid_u64 > 0x7fffffffULL) return TC2_ERR_OVERFLOW;

  const uint8_t* src_q = static_cast<const uint8_t*>(tape_slice_base);
  const uint8_t* src_s = src_q + tc2_mxfp8_elems_scale_offset(n_elems);
  tc2_mxfp8_unpack_k32_kernel<<<static_cast<unsigned>(grid_u64), 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      src_q, src_s, static_cast<bf*>(dst_bf16), static_cast<int64_t>(n_blocks32));
  return map_cuda_err(cudaGetLastError());
}

TC2_EXPORT Tc2Status tc2_trunk_mxfp8_tape_warmup(int dev) {
  int orig_dev = 0;
  bool switched = false;
  if (dev >= 0 && cudaGetDevice(&orig_dev) == cudaSuccess && orig_dev != dev) {
    if (cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
    switched = true;
  }
  cudaFuncAttributes fa{};
  const void* kfns[] = {
      reinterpret_cast<const void*>(tc2_mxfp8_save_z_o16_kernel<false, false>),
      reinterpret_cast<const void*>(tc2_mxfp8_save_z_o16_kernel<false, true>),
      reinterpret_cast<const void*>(tc2_mxfp8_save_z_o16_kernel<true, false>),
      reinterpret_cast<const void*>(tc2_mxfp8_save_z_o16_kernel<true, true>),
      reinterpret_cast<const void*>(tc2_mxfp8_load_z_o16_kernel),
      reinterpret_cast<const void*>(tc2_mxfp8_pack_k32_kernel),
      reinterpret_cast<const void*>(tc2_mxfp8_unpack_k32_kernel),
  };
  cudaError_t e = cudaSuccess;
  for (const void* fn : kfns) {
    e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) break;
  }
  const cudaError_t rest = switched ? cudaSetDevice(orig_dev) : cudaSuccess;
  if (e != cudaSuccess) return map_cuda_err(e);
  return map_cuda_err(rest);
}

}  // extern "C"
