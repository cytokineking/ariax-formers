// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
// Wave 4-2 Blackwell sm_120a (and sm_80/86/89) 44 KiB 2-CTA/SM Panel-Resident TriMul TU.
// Exports:
//   - tc2_sm120a_trimul_panres_fwd(const Tc2TriMulFwdArgs* args)
//   - tc2_sm120a_trimul_panres_bwd(const Tc2TriMulBwdArgs* args)
//   - tc2_sm120a_trimul_panres_warmup(void* stream)
//   - tc2_sm120a_trimul_panres_warmup_blas(...)
//   - Standalone C-ABI bench/parity entrypoints (tc2_w4_2_bw_*).
#include "afm_env.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "../../abi/tc2_arch_ops.h"
#define TC2_PANRES_DEFINES_BW_TMA_GETTER 1
#include "trimul_sm120a_panres.cuh"

namespace {

using namespace tc2_tm_panres;

static inline bool align256_checked_u64(uint64_t x, uint64_t* out) noexcept {
  if (x > UINT64_MAX - 255ULL) return false;
  *out = (x + 255ULL) & ~255ULL;
  return true;
}
static inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (a > UINT64_MAX - b) return false;
  *out = a + b;
  return true;
}
static inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (a != 0 && b > UINT64_MAX / a) return false;
  *out = a * b;
  return true;
}
static inline bool checked_mul3_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t* out) noexcept {
  uint64_t ab = 0;
  return checked_mul_u64(a, b, &ab) && checked_mul_u64(ab, c, out);
}
static inline bool checked_add_aligned(uint64_t* total, uint64_t bytes) noexcept {
  uint64_t aligned = 0;
  return align256_checked_u64(bytes, &aligned) && checked_add_u64(*total, aligned, total);
}

static inline bool compute_fwd_scratch_bytes_checked(
    int L, int Lp, bool has_planes, bool has_tri, bool has_st_in,
    bool has_keep, bool has_prev_st, uint64_t* out) noexcept {
  if (!out || L <= 0 || L > 16384 || Lp < L || Lp > 16384 || (Lp % 16) != 0) return false;
  uint64_t Tp = 0;
  if (!checked_mul_u64(static_cast<uint64_t>(Lp), static_cast<uint64_t>(Lp), &Tp)) return false;
  if ((Tp % 256ULL) != 0ULL) return false;
  uint64_t n = 0;
  if (Lp != L) {
    uint64_t pair_b = 0, pair_aligned = 0, k_b = 0, st_b = 0;
    if (!checked_mul3_u64(Tp, static_cast<uint64_t>(kD), sizeof(bf), &pair_b) ||
        !align256_checked_u64(pair_b, &pair_aligned) ||
        !checked_add_u64(n, pair_aligned, &n) ||
        !checked_add_u64(n, pair_aligned, &n) ||
        !checked_add_aligned(&n, static_cast<uint64_t>(Lp))) return false;
    if (has_keep) {
      if (!checked_mul_u64(static_cast<uint64_t>(Lp), static_cast<uint64_t>(kD), &k_b) ||
          !checked_add_aligned(&n, k_b)) return false;
    }
    if (has_prev_st) {
      if (!checked_mul_u64(Tp, sizeof(float2), &st_b) || !checked_add_aligned(&n, st_b)) return false;
    }
  }
  if (!has_planes) {
    uint64_t pl_b = 0;
    if (!checked_mul3_u64(Tp, static_cast<uint64_t>(2 * kHs), sizeof(bf), &pl_b) ||
        !checked_add_aligned(&n, pl_b)) return false;
  }
  if (!has_tri) {
    uint64_t tri_b = 0;
    if (!checked_mul3_u64(Tp, static_cast<uint64_t>(kHs), sizeof(bf), &tri_b) ||
        !checked_add_aligned(&n, tri_b)) return false;
  }
  if (!has_st_in && !has_prev_st) {
    uint64_t st_b = 0;
    if (!checked_mul_u64(Tp, sizeof(float2), &st_b) || !checked_add_aligned(&n, st_b)) return false;
  }
  *out = n;
  return true;
}

static inline bool compute_bwd_scratch_bytes_checked(int L, int Lp, bool has_keep, uint64_t* out) noexcept {
  if (!out || L <= 0 || L > 16384 || Lp < L || Lp > 16384 || (Lp % 16) != 0) return false;
  uint64_t Tp = 0;
  if (!checked_mul_u64(static_cast<uint64_t>(Lp), static_cast<uint64_t>(Lp), &Tp)) return false;
  if ((Tp % 256ULL) != 0ULL) return false;
  uint64_t n = 0;
  if (Lp != L) {
    uint64_t pair_b = 0, pair_aligned = 0, k_b = 0;
    if (!checked_mul3_u64(Tp, static_cast<uint64_t>(kD), sizeof(bf), &pair_b) ||
        !align256_checked_u64(pair_b, &pair_aligned) ||
        !checked_add_u64(n, pair_aligned, &n) ||
        !checked_add_u64(n, pair_aligned, &n) ||
        !checked_add_u64(n, pair_aligned, &n) ||
        !checked_add_aligned(&n, static_cast<uint64_t>(Lp))) return false;
    if (has_keep) {
      if (!checked_mul_u64(static_cast<uint64_t>(Lp), static_cast<uint64_t>(kD), &k_b) ||
          !checked_add_aligned(&n, k_b)) return false;
    }
  }
  uint64_t dt_b = 0, dxng_b = 0, dpl_b = 0;
  if (!checked_mul3_u64(Tp, static_cast<uint64_t>(kHs), sizeof(bf), &dt_b) ||
      !checked_mul3_u64(Tp, static_cast<uint64_t>(kD), sizeof(bf), &dxng_b) ||
      !checked_mul3_u64(Tp, static_cast<uint64_t>(2 * kHs), sizeof(bf), &dpl_b) ||
      !checked_add_aligned(&n, dt_b) || !checked_add_aligned(&n, dxng_b) || !checked_add_aligned(&n, dpl_b)) {
    return false;
  }
  *out = n;
  return true;
}

static inline bool ranges_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return pa < pb + b_bytes && pb < pa + a_bytes;
}
struct LiveRange { const void* ptr; uint64_t bytes; bool writable; };
static inline bool any_rw_overlap(const LiveRange* ranges, int count) noexcept {
  for (int i = 0; i < count; ++i) {
    if (!ranges[i].ptr || ranges[i].bytes == 0) continue;
    for (int j = i + 1; j < count; ++j) {
      if (!ranges[j].ptr || ranges[j].bytes == 0) continue;
      if (!ranges[i].writable && !ranges[j].writable) continue;
      if (ranges_overlap(ranges[i].ptr, ranges[i].bytes, ranges[j].ptr, ranges[j].bytes)) return true;
    }
  }
  return false;
}
static inline bool slice_valid(
    const void* base, uint64_t total_bytes, const Tc2TapeSlice& s,
    uint64_t min_bytes, uint64_t align, bool required) noexcept {
  if (s.bytes == 0) return !required;
  if (!base) return false;
  const uintptr_t ba = reinterpret_cast<uintptr_t>(base);
  if ((ba % align) != 0u || (s.offset % align) != 0u) return false;
  if (s.offset > total_bytes || min_bytes > s.bytes || s.bytes > total_bytes - s.offset) return false;
  if (ba > UINTPTR_MAX - s.offset || (ba + s.offset) > UINTPTR_MAX - s.bytes) return false;
  return true;
}
template <typename T>
static inline T* slice_ptr(void* base, const Tc2TapeSlice& s) noexcept {
  if (s.bytes == 0 || !base) return nullptr;
  const uintptr_t ba = reinterpret_cast<uintptr_t>(base);
  if (ba > UINTPTR_MAX - s.offset || (ba + s.offset) > UINTPTR_MAX - s.bytes) return nullptr;
  return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + s.offset);
}
static inline bool valid_pair_view(const Tc2ConstTensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && (reinterpret_cast<uintptr_t>(v.ptr) % 16u) == 0u &&
         v.dtype == TC2_DTYPE_BF16 && v.rows >= T && v.cols == kD && v.ld == kD;
}
static inline bool valid_pair_view_mut(const Tc2TensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && (reinterpret_cast<uintptr_t>(v.ptr) % 16u) == 0u &&
         v.dtype == TC2_DTYPE_BF16 && v.rows >= T && v.cols == kD && v.ld == kD;
}
struct ScratchBump {
  uint8_t* base = nullptr; uint64_t cap = 0; uint64_t off = 0;
  template <typename T>
  T* take(uint64_t count, bool* ok) noexcept {
    if (count == 0) return nullptr;
    if (!base) { *ok = false; return nullptr; }
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
    if ((base_addr % TC2_CACHE_ALIGN) != 0u) { *ok = false; return nullptr; }
    uint64_t bytes = 0, start = 0;
    if (!checked_mul_u64(count, sizeof(T), &bytes) || !align256_checked_u64(off, &start) ||
        start > cap || bytes > cap - start || base_addr > UINTPTR_MAX - start ||
        (base_addr + start) > UINTPTR_MAX - bytes) { *ok = false; return nullptr; }
    T* ptr = reinterpret_cast<T*>(base + start);
    off = start + bytes;
    return ptr;
  }
};
static inline int get_dev(const Tc2ExecContext* ctx) noexcept {
  if (ctx) return static_cast<int>(ctx->device_ordinal);
  int dev = 0; cudaGetDevice(&dev); return dev;
}
static inline cudaError_t contract_planes(
    int mode, const bf* a, const bf* b, bf* out, int ch, int L,
    cudaStream_t stream, int dev, void* cublas_ws, size_t cublas_ws_bytes, int force_cfg = -1) {
  // force_cfg: -1=auto, -2=force cuBLAS, >=0=force specific cfg (error if L % 16 != 0).
  if (force_cfg >= 0) {
    if ((L % 16) != 0) return cudaErrorInvalidValue;
    return contract::run_cfg(a, b, out, L, ch, mode, force_cfg, stream);
  }
  if (force_cfg != -2 && (L % 16) == 0) {
    const int tile_cfg = contract::sm120_tile_for(mode, ch, L);
    if (tile_cfg >= 0) return contract::run_cfg(a, b, out, L, ch, mode, tile_cfg, stream);
  }
  ScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  cublasHandle_t handle = blas.get();
  if (!handle) return cudaErrorInitializationError;
  const cublasOperation_t opB = (mode == 0 || mode == 3) ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t opA = (mode == 1 || mode == 3) ? CUBLAS_OP_T : CUBLAS_OP_N;
  const float alpha = 1.0f, beta = 0.0f;
  const long long stride = static_cast<long long>(L) * L;
  const cublasStatus_t st = cublasGemmStridedBatchedEx(
      handle, opB, opA, L, L, L, &alpha, b, CUDA_R_16BF, L, stride,
      a, CUDA_R_16BF, L, stride, &beta, out, CUDA_R_16BF, L, stride,
      ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
}
static inline Tc2Status map_cuda_err(cudaError_t e) noexcept {
  if (e == cudaSuccess) return TC2_OK;
  if (e == cudaErrorInvalidValue) return TC2_ERR_INVALID_ARG;
  if (e == cudaErrorMemoryAllocation) return TC2_ERR_OOM;
  if (e == cudaErrorStreamCaptureUnsupported) return TC2_ERR_CAPTURE_UNSAFE;
  return TC2_ERR_CUDA;
}

static inline bool pr_asym_l2_enabled() noexcept {
  static const bool en = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM120_ASYM_L2", "TC2_TRUNK_SM120_ASYM_L2");
    if (v && v[0]) return !(v[0] == '0' && v[1] == '\0');
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
    return true;
#else
    return false;
#endif
  }();
  return en;
}
static inline int pr_use_ef_writes(int L, int dev) noexcept {
  if (!pr_asym_l2_enabled()) return 0;
  static std::atomic<int> s_l2[16]{};
  int l2_bytes = 0;
  if (dev >= 0 && dev < 16) {
    l2_bytes = s_l2[dev].load(std::memory_order_acquire);
    if (l2_bytes == 0) {
      int q = 0;
      if (cudaDeviceGetAttribute(&q, cudaDevAttrL2CacheSize, dev) == cudaSuccess && q > 0) {
        l2_bytes = q;
        s_l2[dev].store(q, std::memory_order_release);
      } else {
        s_l2[dev].store(-1, std::memory_order_release);
        l2_bytes = -1;
      }
    }
  }
  if (l2_bytes <= 0) return 0;
  const uint64_t pair_bytes = static_cast<uint64_t>(L) * static_cast<uint64_t>(L) * 256ULL;
  return (16ULL * pair_bytes > 3ULL * static_cast<uint64_t>(l2_bytes)) ? 1 : 0;
}

static cudaError_t launch_trimul_panres_fwd_impl(
    const bf* z_in, bf* z_out, const uint8_t* seq_mask,
    const Sm120TriMulWeightPtrs& w,
    bf* planes, bf* x_tri, float* st_in, float* st_out, bf* ps, bf* gs,
    const float* prev_ln_stats, float* ln_stats_out,
    const BiasOutOpt* bias_opt,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int Lp, bool outgoing, bool add_res, float eps_in, float eps_out,
    uint8_t* scratch_ptr, uint64_t scratch_bytes,
    int dev, void* cublas_ws, size_t cublas_ws_bytes,
    cudaStream_t stream, int contract_force_cfg = -1, bool use_k1w64 = false) {
  const int Tp = Lp * Lp;
  ScratchBump sc{scratch_ptr, scratch_bytes, 0};
  bool ok = true;
  const bf* z_src = z_in; bf* z_dst = z_out;
  const uint8_t* mask_ptr = seq_mask; const uint8_t* keep_ptr = keep_u8;
  const float2* prev_st_ptr = reinterpret_cast<const float2*>(prev_ln_stats);
  const bool need_pad = (Lp != L);

  if (need_pad) {
    bf* z_pad = sc.take<bf>(static_cast<uint64_t>(Tp) * kD, &ok);
    bf* out_pad = sc.take<bf>(static_cast<uint64_t>(Tp) * kD, &ok);
    uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp), &ok);
    uint8_t* k_pad = keep_ptr ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * kD, &ok) : nullptr;
    float2* ps_pad = prev_st_ptr ? sc.take<float2>(static_cast<uint64_t>(Tp), &ok) : nullptr;
    if (!ok) return cudaErrorMemoryAllocation;
    tc2_tm_panres_pad_pair_kernel<<<(Tp + 255) / 256, 256, 0, stream>>>(z_src, z_pad, L, Lp);
    tc2_tm_panres_pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(mask_ptr, m_pad, keep_ptr, k_pad, L, Lp);
    if (prev_st_ptr) {
      tc2_tm_panres_pad_stats_kernel<<<(Tp + 255) / 256, 256, 0, stream>>>(prev_st_ptr, ps_pad, L, Lp, 1.0f / std::sqrt(eps_in));
      prev_st_ptr = ps_pad;
    }
    cudaError_t pe = cudaGetLastError();
    if (pe != cudaSuccess) return pe;
    z_src = z_pad; z_dst = out_pad; mask_ptr = m_pad; keep_ptr = k_pad;
  }

  if (!planes) planes = sc.take<bf>(static_cast<uint64_t>(2 * kHs) * Tp, &ok);
  if (!x_tri) x_tri = sc.take<bf>(static_cast<uint64_t>(kHs) * Tp, &ok);
  if (!st_in && !prev_st_ptr) st_in = sc.take<float>(static_cast<uint64_t>(Tp) * 2ULL, &ok);
  if (!ok) return cudaErrorMemoryAllocation;

  const bool has_prev_st = (prev_st_ptr != nullptr);
  const bool emit_ln_stats = (ln_stats_out != nullptr);
  const bool emit_bias = (bias_opt != nullptr && bias_opt->bias_out != nullptr);

  // 1) K1w (default 128x128; optional 64x128 2-CTA/SM variant for L<=208 benchmarking)
  K1wOptParams kp{};
  kp.z = z_src; kp.w1 = w.w1; kp.vs = w.vs; kp.vb = w.vb;
  kp.prev_st = prev_st_ptr; kp.stw = reinterpret_cast<float2*>(st_in);
  kp.eps = eps_in; kp.mask = mask_ptr; kp.planes = planes;
  kp.T = Tp; kp.L = Lp; kp.D = kD; kp.ncol = kNcol;
  const int ef_writes = pr_use_ef_writes(Lp, dev);
  kp.ef_writes = ef_writes;
  cudaError_t e = cudaSuccess;
  if (use_k1w64 && (Tp % 64) == 0) {
    const int k1_smem = has_prev_st ? kK1w64PrevStSmem : kK1w64StatsSmem;
    e = has_prev_st ? RuntimeCache::set_smem(tc2_tm_panres_k1w64_kernel<true>, k1_smem, stream)
                    : RuntimeCache::set_smem(tc2_tm_panres_k1w64_kernel<false>, k1_smem, stream);
    if (e != cudaSuccess) return e;
    const int k1_grid = (Tp / 64) * (kNcol / 128);
    if (has_prev_st) tc2_tm_panres_k1w64_kernel<true><<<k1_grid, 128, k1_smem, stream>>>(kp);
    else tc2_tm_panres_k1w64_kernel<false><<<k1_grid, 128, k1_smem, stream>>>(kp);
  } else {
    const int k1_smem = has_prev_st ? kK1wPrevStSmem : kK1wStatsSmem;
    e = has_prev_st ? RuntimeCache::set_smem(tc2_tm_panres_k1w_kernel<true>, k1_smem, stream)
                    : RuntimeCache::set_smem(tc2_tm_panres_k1w_kernel<false>, k1_smem, stream);
    if (e != cudaSuccess) return e;
    const int k1_grid = (Tp / 128) * (kNcol / 128);
    if (has_prev_st) tc2_tm_panres_k1w_kernel<true><<<k1_grid, 128, k1_smem, stream>>>(kp);
    else tc2_tm_panres_k1w_kernel<false><<<k1_grid, 128, k1_smem, stream>>>(kp);
  }
  if ((e = cudaGetLastError()) != cudaSuccess) return e;

  // 2) Contraction (44 KiB 2-CTA/SM panres for L<=208; W3B-2 BK=32 / cuBLAS for larger L!)
  const int mode = outgoing ? 0 : 1;
  e = contract_planes(mode, planes, planes + static_cast<size_t>(kHs) * Tp, x_tri,
                      kHs, Lp, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
  if (e != cudaSuccess) return e;

  // 3) K3w (optional 8B LN-stats seam AND optional TM_in -> TA_start pair-bias emission!)
  const bool use_k3_bn64 = (!emit_ln_stats && !emit_bias && ps == nullptr);
  const int k3_smem = use_k3_bn64 ? K3wCfg<64, 4, true>::SMEM_X : K3wCfg<128, 4, false>::SMEM_X;
  K3wOptParams k3p{};
  k3p.mask = mask_ptr; k3p.x = x_tri; k3p.z = z_src;
  k3p.wo = w.wo3; k3p.wg = w.wg3;
  k3p.so = w.so; k3p.eo = w.eo; k3p.sg = w.sg; k3p.eg = w.eg;
  k3p.stw = reinterpret_cast<float2*>(st_out);
  k3p.eps_out = eps_out; k3p.eps_in_next = eps_in; k3p.no_res = add_res ? 0 : 1;
  k3p.sti = has_prev_st ? prev_st_ptr : reinterpret_cast<const float2*>(st_in);
  k3p.keep_u8 = keep_ptr; k3p.kr_ptr = kr_ptr;
  k3p.out = z_dst; k3p.ps = ps; k3p.gs = (ps != nullptr) ? gs : nullptr;
  k3p.ln_stats_out = reinterpret_cast<float2*>(ln_stats_out);
  if (emit_bias) k3p.bopt = *bias_opt;
  k3p.T = Tp; k3p.L_orig = L; k3p.L = Lp; k3p.D = kD; k3p.Hc = kHs;
  k3p.ef_writes = ef_writes;

  if (use_k3_bn64) {
    if ((e = RuntimeCache::set_smem(tc2_tm_panres_k3w_kernel<64, true, false, false>, k3_smem, stream)) != cudaSuccess) return e;
    tc2_tm_panres_k3w_kernel<64, true, false, false><<<(Tp / 128) * 2, 256, k3_smem, stream>>>(k3p);
  } else if (emit_ln_stats && emit_bias) {
    if ((e = RuntimeCache::set_smem(tc2_tm_panres_k3w_kernel<128, false, true, true>, k3_smem, stream)) != cudaSuccess) return e;
    tc2_tm_panres_k3w_kernel<128, false, true, true><<<Tp / 128, 256, k3_smem, stream>>>(k3p);
  } else if (emit_ln_stats) {
    if ((e = RuntimeCache::set_smem(tc2_tm_panres_k3w_kernel<128, false, true, false>, k3_smem, stream)) != cudaSuccess) return e;
    tc2_tm_panres_k3w_kernel<128, false, true, false><<<Tp / 128, 256, k3_smem, stream>>>(k3p);
  } else if (emit_bias) {
    if ((e = RuntimeCache::set_smem(tc2_tm_panres_k3w_kernel<128, false, false, true>, k3_smem, stream)) != cudaSuccess) return e;
    tc2_tm_panres_k3w_kernel<128, false, false, true><<<Tp / 128, 256, k3_smem, stream>>>(k3p);
  } else {
    if ((e = RuntimeCache::set_smem(tc2_tm_panres_k3w_kernel<128, false, false, false>, k3_smem, stream)) != cudaSuccess) return e;
    tc2_tm_panres_k3w_kernel<128, false, false, false><<<Tp / 128, 256, k3_smem, stream>>>(k3p);
  }
  if ((e = cudaGetLastError()) != cudaSuccess) return e;

  if (need_pad) {
    tc2_tm_panres_unpad_pair_kernel<false><<<(L * L + 255) / 256, 256, 0, stream>>>(z_dst, z_out, seq_mask, L, Lp);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
  }
  return cudaSuccess;
}

static cudaError_t launch_trimul_panres_bwd_impl(
    const bf* z_in, const bf* dy_in, bf* dz_in, const uint8_t* seq_mask,
    const Sm120TriMulWeightPtrs& w,
    const bf* planes, const bf* x_tri, const float* st_in, const float* st_out,
    const bf* ps, const bf* gs_in,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int Lp, bool outgoing, bool add_res, bool add_dz, bool preserve_fp32_res,
    uint8_t* scratch_ptr, uint64_t scratch_bytes,
    int dev, void* cublas_ws, size_t cublas_ws_bytes,
    cudaStream_t stream, int contract_force_cfg = -1) {
  const int Tp = Lp * Lp;
  ScratchBump sc{scratch_ptr, scratch_bytes, 0};
  bool ok = true;
  const bf* z_src = z_in; const bf* dy_src = dy_in; bf* dx_dst = dz_in;
  const uint8_t* mask_ptr = seq_mask; const uint8_t* keep_ptr = keep_u8;
  const bool need_pad = (Lp != L);

  if (need_pad) {
    bf* z_pad = sc.take<bf>(static_cast<uint64_t>(Tp) * kD, &ok);
    bf* dy_pad = sc.take<bf>(static_cast<uint64_t>(Tp) * kD, &ok);
    bf* dx_pad = sc.take<bf>(static_cast<uint64_t>(Tp) * kD, &ok);
    uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp), &ok);
    uint8_t* k_pad = keep_ptr ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * kD, &ok) : nullptr;
    if (!ok) return cudaErrorMemoryAllocation;
    tc2_tm_panres_pad_pair_kernel<<<(Tp + 255) / 256, 256, 0, stream>>>(z_src, z_pad, L, Lp);
    tc2_tm_panres_pad_pair_kernel<<<(Tp + 255) / 256, 256, 0, stream>>>(dy_src, dy_pad, L, Lp);
    tc2_tm_panres_pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(mask_ptr, m_pad, keep_ptr, k_pad, L, Lp);
    cudaError_t pe = cudaGetLastError();
    if (pe != cudaSuccess) return pe;
    z_src = z_pad; dy_src = dy_pad; dx_dst = dx_pad; mask_ptr = m_pad; keep_ptr = k_pad;
  }

  bf* dt = sc.take<bf>(static_cast<uint64_t>(kHs) * Tp, &ok);
  bf* dxn_g = sc.take<bf>(static_cast<uint64_t>(Tp) * kD, &ok);
  bf* dplanes = sc.take<bf>(static_cast<uint64_t>(2 * kHs) * Tp, &ok);
  if (!ok) return cudaErrorMemoryAllocation;

  const bool has_gs = (gs_in != nullptr);
  const int ka_smem = has_gs ? kKaSmemHasGs : kKaSmemRecompGs;
  cudaError_t e = has_gs
                      ? RuntimeCache::set_smem(tc2_tm_panres_gate_dor_lnout_bwd_kernel<true>, ka_smem, stream)
                      : RuntimeCache::set_smem(tc2_tm_panres_gate_dor_lnout_bwd_kernel<false>, ka_smem, stream);
  if (e != cudaSuccess) return e;

  const bool kb_add_dz = (!need_pad && add_dz);
  if (kb_add_dz && preserve_fp32_res) e = RuntimeCache::set_smem(tc2_tm_panres_k1wb_dxn_lnin_bwd_kernel<true, true>, kKbSmemBytes, stream);
  else if (kb_add_dz && !preserve_fp32_res) e = RuntimeCache::set_smem(tc2_tm_panres_k1wb_dxn_lnin_bwd_kernel<true, false>, kKbSmemBytes, stream);
  else if (!kb_add_dz && preserve_fp32_res) e = RuntimeCache::set_smem(tc2_tm_panres_k1wb_dxn_lnin_bwd_kernel<false, true>, kKbSmemBytes, stream);
  else e = RuntimeCache::set_smem(tc2_tm_panres_k1wb_dxn_lnin_bwd_kernel<false, false>, kKbSmemBytes, stream);
  if (e != cudaSuccess) return e;

  BwdAParams ap{};
  ap.dy = dy_src; ap.ps = ps; ap.gs = gs_in;
  ap.z = z_src; ap.wg3 = w.wg3; ap.sg = w.sg; ap.eg = w.eg;
  ap.st_in = reinterpret_cast<const float2*>(st_in);
  ap.spx = w.spx; ap.eo2 = w.eo2; ap.st_out = reinterpret_cast<const float2*>(st_out);
  ap.wo_t = w.wo_t; ap.wgo_raw = w.wgo_raw; ap.go = w.go; ap.x = x_tri;
  ap.mask = mask_ptr; ap.keep_u8 = keep_ptr; ap.kr_ptr = kr_ptr;
  ap.dt = dt; ap.dxn_g = dxn_g; ap.T = Tp; ap.L = Lp;
  const int ef_writes = pr_use_ef_writes(Lp, dev);
  ap.ef_writes = ef_writes;
  const int grid_ab = Tp / 64;
  if (has_gs) tc2_tm_panres_gate_dor_lnout_bwd_kernel<true><<<grid_ab, 256, ka_smem, stream>>>(ap);
  else tc2_tm_panres_gate_dor_lnout_bwd_kernel<false><<<grid_ab, 256, ka_smem, stream>>>(ap);
  if ((e = cudaGetLastError()) != cudaSuccess) return e;

  const bf* a_pl = planes; const bf* b_pl = planes + static_cast<size_t>(kHs) * Tp;
  bf* da_pl = dplanes; bf* db_pl = dplanes + static_cast<size_t>(kHs) * Tp;
  bool b2_done = false;
  if (contract_force_cfg == -1) {
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
    if (contract::joint_b2_tma_supported(Lp, kHs, dev)) {
      e = contract::run_joint_b2_tma(dt, a_pl, b_pl, da_pl, db_pl, Lp, kHs, outgoing, stream, dev);
      b2_done = true;
    }
#elif defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 120)
    if (contract::joint_b2_st4_supported(Lp, kHs)) {
      e = contract::run_joint_b2_st4(dt, a_pl, b_pl, da_pl, db_pl, Lp, kHs, outgoing, stream);
      b2_done = true;
    }
#endif
  }
  if (!b2_done) {
    if (outgoing) {
      e = contract_planes(2, dt, b_pl, da_pl, kHs, Lp, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
      if (e == cudaSuccess) e = contract_planes(1, dt, a_pl, db_pl, kHs, Lp, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
    } else {
      e = contract_planes(0, b_pl, dt, da_pl, kHs, Lp, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
      if (e == cudaSuccess) e = contract_planes(2, a_pl, dt, db_pl, kHs, Lp, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
    }
  }
  if (e != cudaSuccess) return e;

  BwdBParams bp{};
  bp.z = z_src; bp.dplanes = dplanes; bp.dxn_g = dxn_g; bp.w1 = w.w1;
  bp.vs = w.vs; bp.vb = w.vb; bp.wdx = w.wdx;
  bp.st_in = reinterpret_cast<const float2*>(st_in); bp.gi = w.gi; bp.dy = dy_src;
  bp.mask = mask_ptr; bp.dz_in = dx_dst; bp.T = Tp; bp.L = Lp; bp.add_res = add_res ? 1 : 0;
  bp.ef_writes = ef_writes;
  if (kb_add_dz && preserve_fp32_res) tc2_tm_panres_k1wb_dxn_lnin_bwd_kernel<true, true><<<grid_ab, 256, kKbSmemBytes, stream>>>(bp);
  else if (kb_add_dz && !preserve_fp32_res) tc2_tm_panres_k1wb_dxn_lnin_bwd_kernel<true, false><<<grid_ab, 256, kKbSmemBytes, stream>>>(bp);
  else if (!kb_add_dz && preserve_fp32_res) tc2_tm_panres_k1wb_dxn_lnin_bwd_kernel<false, true><<<grid_ab, 256, kKbSmemBytes, stream>>>(bp);
  else tc2_tm_panres_k1wb_dxn_lnin_bwd_kernel<false, false><<<grid_ab, 256, kKbSmemBytes, stream>>>(bp);
  if ((e = cudaGetLastError()) != cudaSuccess) return e;

  if (need_pad) {
    if (add_dz) tc2_tm_panres_unpad_pair_kernel<true><<<(L * L + 255) / 256, 256, 0, stream>>>(dx_dst, dz_in, seq_mask, L, Lp);
    else tc2_tm_panres_unpad_pair_kernel<false><<<(L * L + 255) / 256, 256, 0, stream>>>(dx_dst, dz_in, seq_mask, L, Lp);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
  }
  return cudaSuccess;
}

}  // namespace

extern "C" {

TC2_EXPORT int tc2_sm120a_trimul_panres_warmup(void* stream_v) {
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  cudaError_t e = RuntimeCache::load_kernels(
      tc2_tm_panres_pad_pair_kernel, tc2_tm_panres_unpad_pair_kernel<false>,
      tc2_tm_panres_unpad_pair_kernel<true>, tc2_tm_panres_pad_mask_keep_kernel, tc2_tm_panres_pad_stats_kernel);
  if (e != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_k1w_kernel<false>, kK1wStatsSmem, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_k1w_kernel<true>, kK1wPrevStSmem, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_k1w64_kernel<false>, kK1w64StatsSmem, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_k1w64_kernel<true>, kK1w64PrevStSmem, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_k3w_kernel<64, true, false, false>, K3wCfg<64, 4, true>::SMEM_X, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_k3w_kernel<128, false, false, false>, K3wCfg<128, 4, false>::SMEM_X, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_k3w_kernel<128, false, true, false>, K3wCfg<128, 4, false>::SMEM_X, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_k3w_kernel<128, false, false, true>, K3wCfg<128, 4, false>::SMEM_X, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_k3w_kernel<128, false, true, true>, K3wCfg<128, 4, false>::SMEM_X, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_gate_dor_lnout_bwd_kernel<true>, kKaSmemHasGs, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_gate_dor_lnout_bwd_kernel<false>, kKaSmemRecompGs, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_k1wb_dxn_lnin_bwd_kernel<false, true>, kKbSmemBytes, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_k1wb_dxn_lnin_bwd_kernel<false, false>, kKbSmemBytes, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_k1wb_dxn_lnin_bwd_kernel<true, true>, kKbSmemBytes, s)) != cudaSuccess) return static_cast<int>(e);
  if ((e = RuntimeCache::set_smem(tc2_tm_panres_k1wb_dxn_lnin_bwd_kernel<true, false>, kKbSmemBytes, s)) != cudaSuccess) return static_cast<int>(e);
  return static_cast<int>(contract::preconfigure_all(s));
}

TC2_EXPORT int tc2_sm120a_trimul_panres_warmup_blas(void* cublas_ws, size_t cublas_ws_bytes, void* stream_v) {
  int dev = 0; cudaGetDevice(&dev);
  return static_cast<int>(ScopedCublas::warmup(dev, static_cast<cudaStream_t>(stream_v), cublas_ws, cublas_ws_bytes));
}

static Tc2Status validate_and_launch_panres_fwd(
    const Tc2TriMulFwdArgs* args, const BiasOutOpt* bias_opt, int force_cfg, bool use_k1w64) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != static_cast<uint32_t>(kD) || args->dims->L == 0u || args->dims->L > 16384u) return TC2_ERR_INVALID_ARG;
  if (args->dims->N_blocks == 0u || args->dims->N_blocks > TC2_MAX_EVOFORMER_BLOCKS) return TC2_ERR_INVALID_ARG;
  if (tc2::trunk::wl_is_sm90_family(args->ctx->arch_id)) return TC2_ERR_UNSUPPORTED_ARCH;
  if (!args->masks->seq_mask_u8 || args->masks->L != args->dims->L) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_u8 != nullptr && ((reinterpret_cast<uintptr_t>(args->keep_u8) % 8u) != 0u || (reinterpret_cast<uintptr_t>(args->keep_rate_ptr) % 4u) != 0u)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->eps_in <= 0.f || args->eps_out <= 0.f) return TC2_ERR_INVALID_ARG;

  const int L = static_cast<int>(args->dims->L);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (!valid_pair_view(args->z_in, T) || !valid_pair_view_mut(args->z_out, T)) return TC2_ERR_INVALID_ARG;
  uint64_t pair_bytes = 0, keep_bytes = 0, ln_stats_bytes = 0;
  if (!checked_mul3_u64(T, kD, sizeof(bf), &pair_bytes) ||
      !checked_mul_u64(static_cast<uint64_t>(L), kD, &keep_bytes) ||
      !checked_mul3_u64(T, 2ULL, sizeof(float), &ln_stats_bytes)) return TC2_ERR_OVERFLOW;

  uint64_t bias_out_bytes = 0;
  if (bias_opt != nullptr) {
    if (!bias_opt->wb_ta || !bias_opt->gamma_ta || !bias_opt->beta_ta || !bias_opt->bias_out) return TC2_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(bias_opt->wb_ta) % 16u) != 0u ||
        (reinterpret_cast<uintptr_t>(bias_opt->gamma_ta) % 4u) != 0u ||
        (reinterpret_cast<uintptr_t>(bias_opt->beta_ta) % 4u) != 0u ||
        (reinterpret_cast<uintptr_t>(bias_opt->bias_out) % 16u) != 0u) return TC2_ERR_INVALID_ARG;
    if (!(bias_opt->eps_ta > 0.f) || !std::isfinite(bias_opt->eps_ta) ||
        !std::isfinite(bias_opt->bias_scale) || !std::isfinite(bias_opt->bias_masked_val)) return TC2_ERR_INVALID_ARG;
    if (!checked_mul3_u64(4ULL, T, sizeof(bf), &bias_out_bytes)) return TC2_ERR_OVERFLOW;
  }

  float* ln_stats_out_ptr = nullptr;
  if (args->ln_stats_out.valid != 0) {
    if (!args->ln_stats_out.ptr || (reinterpret_cast<uintptr_t>(args->ln_stats_out.ptr) % 8u) != 0u ||
        args->ln_stats_out.num_rows < T || args->ln_stats_out.cols != 2ULL || args->ln_stats_out.byte_stride != 8ULL) {
      return TC2_ERR_INVALID_ARG;
    }
    ln_stats_out_ptr = args->ln_stats_out.ptr;
  }
  if (args->prev_ln_stats && (reinterpret_cast<uintptr_t>(args->prev_ln_stats) % 8u) != 0u) return TC2_ERR_INVALID_ARG;

  Sm120TriMulWeightPtrs w{};
  if (!unpack_sm120_tm_weights(args->ctx->weight_slab_base, args->weights, args->ctx->arch_id, args->dims->N_blocks, args->outgoing != 0, &w)) {
    return TC2_ERR_INVALID_ARG;
  }
  int Lp = (L + 15) & ~15;
  if (args->tape != nullptr && args->tape->tm_l_pad != 0u) {
    if (args->tape->tm_l_pad < static_cast<uint32_t>(L) || (args->tape->tm_l_pad % 16u) != 0u || args->tape->tm_l_pad > 16384u) {
      return TC2_ERR_INVALID_ARG;
    }
    Lp = static_cast<int>(args->tape->tm_l_pad);
  }
  const uint64_t Tp = static_cast<uint64_t>(Lp) * static_cast<uint64_t>(Lp);
  if ((Tp % 256ULL) != 0ULL) return TC2_ERR_INVALID_ARG;

  bf *planes = nullptr, *x_tri = nullptr, *ps = nullptr, *gs = nullptr;
  float *st_in = nullptr, *st_out = nullptr;
  uint64_t tri_b = 0, pl_b = 0, st_b = 0;
  if (!checked_mul3_u64(Tp, kD, sizeof(bf), &tri_b) || !checked_mul3_u64(Tp, 2 * kHs, sizeof(bf), &pl_b) ||
      !checked_mul3_u64(Tp, 2ULL, sizeof(float), &st_b)) return TC2_ERR_OVERFLOW;

  if (args->save_for_bwd != 0 && args->tape != nullptr) {
    const int dir_idx = args->outgoing ? 0 : 1;
    const uint32_t smask = args->tape->save_mask;
    void* tb = args->ctx->tape_base; const uint64_t tbytes = args->ctx->tape_bytes;
    if (!slice_valid(tb, tbytes, args->tape->tm_tri[dir_idx], tri_b, TC2_CACHE_ALIGN, (smask & TC2_SAVE_TRIMUL_TRI) != 0u) ||
        !slice_valid(tb, tbytes, args->tape->tm_st_in[dir_idx], st_b, TC2_CACHE_ALIGN, (smask & TC2_SAVE_TRIMUL_TRI) != 0u) ||
        !slice_valid(tb, tbytes, args->tape->tm_st_out[dir_idx], st_b, TC2_CACHE_ALIGN, (smask & TC2_SAVE_TRIMUL_TRI) != 0u) ||
        !slice_valid(tb, tbytes, args->tape->tm_planes[dir_idx], pl_b, TC2_CACHE_ALIGN, (smask & TC2_SAVE_TM_PLANES) != 0u) ||
        !slice_valid(tb, tbytes, args->tape->tm_ps[dir_idx], tri_b, TC2_CACHE_ALIGN, (smask & TC2_SAVE_TM_PROJ_GATE) != 0u) ||
        !slice_valid(tb, tbytes, args->tape->tm_gs[dir_idx], tri_b, TC2_CACHE_ALIGN, false)) return TC2_ERR_INVALID_ARG;
    x_tri = slice_ptr<bf>(tb, args->tape->tm_tri[dir_idx]);
    st_in = slice_ptr<float>(tb, args->tape->tm_st_in[dir_idx]);
    st_out = slice_ptr<float>(tb, args->tape->tm_st_out[dir_idx]);
    planes = slice_ptr<bf>(tb, args->tape->tm_planes[dir_idx]);
    ps = slice_ptr<bf>(tb, args->tape->tm_ps[dir_idx]);
    gs = slice_ptr<bf>(tb, args->tape->tm_gs[dir_idx]);
  }
  uint64_t req_scratch = 0;
  if (!compute_fwd_scratch_bytes_checked(L, Lp, planes != nullptr, x_tri != nullptr, st_in != nullptr, args->keep_u8 != nullptr, args->prev_ln_stats != nullptr, &req_scratch)) {
    return TC2_ERR_OVERFLOW;
  }
  if (req_scratch > 0) {
    if (!args->ctx->scratch_ptr || args->ctx->scratch_bytes < req_scratch) return TC2_ERR_OOM;
    if ((reinterpret_cast<uintptr_t>(args->ctx->scratch_ptr) % TC2_CACHE_ALIGN) != 0u) return TC2_ERR_INVALID_ARG;
  }
  const bool raw_blk = (args->weights->flags & TC2_WFLAG_RAW_BLOCK_PAYLOAD) != 0u;
  const uint64_t total_slab_bytes = raw_blk
      ? tc2::trunk::wl_block_bytes(args->ctx->arch_id)
      : tc2::trunk::wl_total_slab_bytes(args->ctx->arch_id, args->dims->N_blocks);
  LiveRange ranges[24]; int nr = 0;
  ranges[nr++] = {args->z_in.ptr, pair_bytes, false};
  ranges[nr++] = {args->z_out.ptr, pair_bytes, true};
  ranges[nr++] = {args->masks->seq_mask_u8, static_cast<uint64_t>(L), false};
  ranges[nr++] = {args->ctx->weight_slab_base, total_slab_bytes, false};
  if (ln_stats_out_ptr) ranges[nr++] = {ln_stats_out_ptr, ln_stats_bytes, true};
  if (args->prev_ln_stats) ranges[nr++] = {args->prev_ln_stats, ln_stats_bytes, false};
  if (args->keep_u8) { ranges[nr++] = {args->keep_u8, keep_bytes, false}; ranges[nr++] = {args->keep_rate_ptr, sizeof(float), false}; }
  if (bias_opt) {
    ranges[nr++] = {bias_opt->wb_ta, 4ULL * static_cast<uint64_t>(kD) * sizeof(bf), false};
    ranges[nr++] = {bias_opt->gamma_ta, static_cast<uint64_t>(kD) * sizeof(float), false};
    ranges[nr++] = {bias_opt->beta_ta, static_cast<uint64_t>(kD) * sizeof(float), false};
    ranges[nr++] = {bias_opt->bias_out, bias_out_bytes, true};
  }
  if (x_tri) ranges[nr++] = {x_tri, tri_b, true};
  if (st_in) ranges[nr++] = {st_in, st_b, true};
  if (st_out) ranges[nr++] = {st_out, st_b, true};
  if (planes) ranges[nr++] = {planes, pl_b, true};
  if (ps) ranges[nr++] = {ps, tri_b, true};
  if (gs) ranges[nr++] = {gs, tri_b, true};
  if (req_scratch > 0) ranges[nr++] = {args->ctx->scratch_ptr, req_scratch, true};
  if (args->ctx->cublas_ws_ptr && args->ctx->cublas_ws_bytes > 0) ranges[nr++] = {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes, true};
  if (any_rw_overlap(ranges, nr)) return TC2_ERR_INVALID_ARG;

  return map_cuda_err(launch_trimul_panres_fwd_impl(
      static_cast<const bf*>(args->z_in.ptr), static_cast<bf*>(args->z_out.ptr),
      args->masks->seq_mask_u8, w, planes, x_tri, st_in, st_out, ps, gs,
      args->prev_ln_stats, ln_stats_out_ptr, bias_opt, args->keep_u8, args->keep_rate_ptr,
      L, Lp, args->outgoing != 0, args->add_residual != 0, args->eps_in, args->eps_out,
      static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes,
      get_dev(args->ctx), args->ctx->cublas_ws_ptr, static_cast<size_t>(args->ctx->cublas_ws_bytes),
      static_cast<cudaStream_t>(args->ctx->stream), force_cfg, use_k1w64));
}

TC2_EXPORT Tc2Status tc2_sm120a_trimul_panres_fwd(const Tc2TriMulFwdArgs* args) {
  return validate_and_launch_panres_fwd(args, nullptr, -1, false);
}

TC2_EXPORT Tc2Status tc2_sm120a_trimul_panres_bwd(const Tc2TriMulBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != static_cast<uint32_t>(kD) || args->dims->L == 0u || args->dims->L > 16384u) return TC2_ERR_INVALID_ARG;
  if (args->dims->N_blocks == 0u || args->dims->N_blocks > TC2_MAX_EVOFORMER_BLOCKS) return TC2_ERR_INVALID_ARG;
  if (tc2::trunk::wl_is_sm90_family(args->ctx->arch_id)) return TC2_ERR_UNSUPPORTED_ARCH;
  if (!args->masks->seq_mask_u8 || args->masks->L != args->dims->L) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_u8 != nullptr && ((reinterpret_cast<uintptr_t>(args->keep_u8) % 8u) != 0u || (reinterpret_cast<uintptr_t>(args->keep_rate_ptr) % 4u) != 0u)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->cotangent.preserve_fp32_res_round > 1u || args->cotangent.add_dz > 1u) return TC2_ERR_INVALID_ARG;

  const int L = static_cast<int>(args->dims->L);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (!valid_pair_view(args->z_in, T) || !valid_pair_view(args->dz_out, T) || !valid_pair_view_mut(args->dz_in, T)) return TC2_ERR_INVALID_ARG;
  uint64_t pair_bytes = 0, keep_bytes = 0;
  if (!checked_mul3_u64(T, kD, sizeof(bf), &pair_bytes) || !checked_mul_u64(static_cast<uint64_t>(L), kD, &keep_bytes)) return TC2_ERR_OVERFLOW;

  Sm120TriMulWeightPtrs w{};
  if (!unpack_sm120_tm_weights(args->ctx->weight_slab_base, args->weights, args->ctx->arch_id, args->dims->N_blocks, args->outgoing != 0, &w)) {
    return TC2_ERR_INVALID_ARG;
  }
  int Lp = (L + 15) & ~15;
  if (args->tape->tm_l_pad != 0u) {
    if (args->tape->tm_l_pad < static_cast<uint32_t>(L) || (args->tape->tm_l_pad % 16u) != 0u || args->tape->tm_l_pad > 16384u) return TC2_ERR_INVALID_ARG;
    Lp = static_cast<int>(args->tape->tm_l_pad);
  }
  const uint64_t Tp = static_cast<uint64_t>(Lp) * static_cast<uint64_t>(Lp);
  if ((Tp % 256ULL) != 0ULL) return TC2_ERR_INVALID_ARG;

  const int dir_idx = args->outgoing ? 0 : 1;
  void* tb = args->ctx->tape_base; const uint64_t tbytes = args->ctx->tape_bytes;
  uint64_t tri_b = 0, pl_b = 0, st_b = 0;
  if (!checked_mul3_u64(Tp, kD, sizeof(bf), &tri_b) || !checked_mul3_u64(Tp, 2 * kHs, sizeof(bf), &pl_b) ||
      !checked_mul3_u64(Tp, 2ULL, sizeof(float), &st_b)) return TC2_ERR_OVERFLOW;
  if (!tb || !slice_valid(tb, tbytes, args->tape->tm_planes[dir_idx], pl_b, TC2_CACHE_ALIGN, true) ||
      !slice_valid(tb, tbytes, args->tape->tm_tri[dir_idx], tri_b, TC2_CACHE_ALIGN, true) ||
      !slice_valid(tb, tbytes, args->tape->tm_st_in[dir_idx], st_b, TC2_CACHE_ALIGN, true) ||
      !slice_valid(tb, tbytes, args->tape->tm_st_out[dir_idx], st_b, TC2_CACHE_ALIGN, true) ||
      !slice_valid(tb, tbytes, args->tape->tm_ps[dir_idx], tri_b, TC2_CACHE_ALIGN, true) ||
      !slice_valid(tb, tbytes, args->tape->tm_gs[dir_idx], tri_b, TC2_CACHE_ALIGN, false)) return TC2_ERR_INVALID_ARG;

  uint64_t req_scratch = 0;
  if (!compute_bwd_scratch_bytes_checked(L, Lp, args->keep_u8 != nullptr, &req_scratch)) return TC2_ERR_OVERFLOW;
  if (!args->ctx->scratch_ptr || args->ctx->scratch_bytes < req_scratch) return TC2_ERR_OOM;
  if ((reinterpret_cast<uintptr_t>(args->ctx->scratch_ptr) % TC2_CACHE_ALIGN) != 0u) return TC2_ERR_INVALID_ARG;

  const bf* pl_ptr = slice_ptr<const bf>(tb, args->tape->tm_planes[dir_idx]);
  const bf* tri_ptr = slice_ptr<const bf>(tb, args->tape->tm_tri[dir_idx]);
  const float* sti_ptr = slice_ptr<const float>(tb, args->tape->tm_st_in[dir_idx]);
  const float* sto_ptr = slice_ptr<const float>(tb, args->tape->tm_st_out[dir_idx]);
  const bf* ps_ptr = slice_ptr<const bf>(tb, args->tape->tm_ps[dir_idx]);
  const bf* gs_ptr = slice_ptr<const bf>(tb, args->tape->tm_gs[dir_idx]);
  const bool raw_blk = (args->weights->flags & TC2_WFLAG_RAW_BLOCK_PAYLOAD) != 0u;
  const uint64_t total_slab_bytes = raw_blk
      ? tc2::trunk::wl_block_bytes(args->ctx->arch_id)
      : tc2::trunk::wl_total_slab_bytes(args->ctx->arch_id, args->dims->N_blocks);

  LiveRange tape_ranges[6]; int nt = 0;
  tape_ranges[nt++] = {pl_ptr, pl_b, true}; tape_ranges[nt++] = {tri_ptr, tri_b, true};
  tape_ranges[nt++] = {sti_ptr, st_b, true}; tape_ranges[nt++] = {sto_ptr, st_b, true};
  tape_ranges[nt++] = {ps_ptr, tri_b, true};
  if (gs_ptr) tape_ranges[nt++] = {gs_ptr, tri_b, true};
  if (any_rw_overlap(tape_ranges, nt)) return TC2_ERR_INVALID_ARG;

  LiveRange ranges[20]; int nr = 0;
  ranges[nr++] = {args->z_in.ptr, pair_bytes, false};
  ranges[nr++] = {args->dz_out.ptr, pair_bytes, false};
  ranges[nr++] = {args->dz_in.ptr, pair_bytes, true};
  ranges[nr++] = {args->masks->seq_mask_u8, static_cast<uint64_t>(L), false};
  ranges[nr++] = {args->ctx->weight_slab_base, total_slab_bytes, false};
  if (args->keep_u8) { ranges[nr++] = {args->keep_u8, keep_bytes, false}; ranges[nr++] = {args->keep_rate_ptr, sizeof(float), false}; }
  ranges[nr++] = {pl_ptr, pl_b, false}; ranges[nr++] = {tri_ptr, tri_b, false};
  ranges[nr++] = {sti_ptr, st_b, false}; ranges[nr++] = {sto_ptr, st_b, false};
  ranges[nr++] = {ps_ptr, tri_b, false};
  if (gs_ptr) ranges[nr++] = {gs_ptr, tri_b, false};
  ranges[nr++] = {args->ctx->scratch_ptr, req_scratch, true};
  if (args->ctx->cublas_ws_ptr && args->ctx->cublas_ws_bytes > 0) ranges[nr++] = {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes, true};
  if (any_rw_overlap(ranges, nr)) return TC2_ERR_INVALID_ARG;

  return map_cuda_err(launch_trimul_panres_bwd_impl(
      static_cast<const bf*>(args->z_in.ptr), static_cast<const bf*>(args->dz_out.ptr),
      static_cast<bf*>(args->dz_in.ptr), args->masks->seq_mask_u8, w,
      pl_ptr, tri_ptr, sti_ptr, sto_ptr, ps_ptr, gs_ptr,
      args->keep_u8, args->keep_rate_ptr, L, Lp, args->outgoing != 0, args->add_residual != 0,
      args->cotangent.add_dz != 0, args->cotangent.preserve_fp32_res_round != 0,
      static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes,
      get_dev(args->ctx), args->ctx->cublas_ws_ptr, static_cast<size_t>(args->ctx->cublas_ws_bytes),
      static_cast<cudaStream_t>(args->ctx->stream)));
}

// Standalone C-ABI bench & parity helpers (excluded from sealed tc2_trunk_*.so by tc2_trunk.ver)
TC2_EXPORT size_t tc2_w4_2_bw_fwd_scratch_bytes(int L, int save_for_bwd, int has_keep, int has_prev_st) {
  if (L <= 0 || L > 16384) return 0;
  uint64_t n = 0;
  return compute_fwd_scratch_bytes_checked(L, (L + 15) & ~15, save_for_bwd != 0, save_for_bwd != 0, save_for_bwd != 0, has_keep != 0, has_prev_st != 0, &n)
             ? static_cast<size_t>(n) : 0;
}
TC2_EXPORT size_t tc2_w4_2_bw_bwd_scratch_bytes(int L, int has_keep) {
  if (L <= 0 || L > 16384) return 0;
  uint64_t n = 0;
  return compute_bwd_scratch_bytes_checked(L, (L + 15) & ~15, has_keep != 0, &n) ? static_cast<size_t>(n) : 0;
}
TC2_EXPORT int tc2_w4_2_bw_contract_cabi(
    int mode, const void* a, const void* b, void* out, int ch, int L,
    int cfg, int use_cublas, void* cublas_ws, size_t cublas_ws_bytes, void* stream_v) {
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  int dev = 0; cudaGetDevice(&dev);
  return static_cast<int>(contract_planes(
      mode, static_cast<const bf*>(a), static_cast<const bf*>(b), static_cast<bf*>(out),
      ch, L, stream, dev, cublas_ws, cublas_ws_bytes, use_cublas ? -2 : cfg));
}
TC2_EXPORT int tc2_w4_2_bw_fwd_bias_cabi(
    const Tc2TriMulFwdArgs* args,
    const void* wb_ta, const float* gamma_ta, const float* beta_ta,
    float eps_ta, float bias_scale, float bias_masked_val, void* bias_out,
    int force_cfg, int use_k1w64) {
  BiasOutOpt bopt{static_cast<const bf*>(wb_ta), gamma_ta, beta_ta, eps_ta, bias_scale, bias_masked_val, static_cast<bf*>(bias_out)};
  return static_cast<int>(validate_and_launch_panres_fwd(
      args, bias_out ? &bopt : nullptr, force_cfg, use_k1w64 != 0));
}
TC2_EXPORT int tc2_w4_2_bw_abi_test_fwd(const Tc2TriMulFwdArgs* args) {
  return static_cast<int>(tc2_sm120a_trimul_panres_fwd(args));
}
TC2_EXPORT int tc2_w4_2_bw_abi_test_bwd(const Tc2TriMulBwdArgs* args) {
  return static_cast<int>(tc2_sm120a_trimul_panres_bwd(args));
}

// Single shared frozen BC2_CUDA_BW_TMA snapshot across all TUs linked into the DSO.
// Hidden (local) in sealed libtc2_trunk_*.so by abi/tc2_trunk.ver.
int tc2_sm120a_bw_tma_enabled() noexcept {
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  static const int en = []() -> int {
    const char* v = std::getenv("BC2_CUDA_BW_TMA");
    return (!v || !v[0]) ? 1 : ((v[0] != '0') ? 1 : 0);
  }();
  return en;
#else
  return 0;
#endif
}

}  // extern "C"
