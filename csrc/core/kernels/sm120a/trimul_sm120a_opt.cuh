// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
// Wave 3B-2 Blackwell sm_120a (and sm_80/86/89) optimized TriangleMultiplication kernels.
// Derived from Wave 2 FoldJet Engine kernels (MIT, Copyright (c) 2026 Sanggeun Park).
//
// 4 High-ROI Upgrades over bindcraft/cuda_foldjet/foldjet_trimul_ffi.cu:
//   1. Fused Backward Eliminating dcat[T, 640] (52.9 GB @ 464!), dxn, dpr, dor, s12:
//        - Kernel A (tc2_tm_opt_gate_dor_lnout_bwd_kernel):
//            [dy, ps, gs (or recomputed from z+wg3!), st_out, x, wo_t, wgo_raw]
//              -> dt[128, T] + dxn_g[T, 128]
//            Eliminates dpr[T,128], dor[128,T], s12[T,2], dgo->dcat[:,512:640],
//            and ln_apply/gs_buf when gs is omitted from tape (TIER_2/TIER_3)!
//        - Kernel B (tc2_tm_opt_k1wb_dxn_lnin_bwd_kernel):
//            [z, dplanes[256,T], dxn_g[T,128], st_in, w1, vs, vb, wdx, gi, dy]
//              -> dz_in[T, 128] (with optional ADD_DZ + preserve_fp32_res_round!)
//            Eliminates dcat[T,640], dxn[T,128], and second read of z!
//   2. Zero dead dW/db partial reductions (TC2_FROZEN_WEIGHTS=1):
//        - Strips part_gb, part_o, part_i writes, reductions, and scratch completely.
//   3. L % 16 == 0 Tuned Contraction (unlocks 208, 464, 624 as well as 192, 256, ...):
//        - BK=32 with peeled/zero-masked K_TAIL=16 last tile across modes 0 (NT), 1 (TN),
//          2 (NN), 3 (TT), NaN-safe zero-fill cp.async16(..., 0u), routed per (mode, L)
//          against cuBLAS strided-batched GEMM.
//   4. 8-Byte FP32 (mean, rstd) Output LN-Stats Seam (Tc2LnStatsOut -> prev_ln_stats):
//        - Forward K3 epilogue optionally emits exact FP32 (mean, rstd) of the final
//          masked, BF16-rounded Z_out = select(m, bf16(Z_in + drop(O)), 0) while hot.
//        - Forward K1 prologue optionally consumes prev_ln_stats directly, skipping
//          Pass-1 LayerNorm variance reduction & K1StatHook over Z completely.
//
// Zero symbol collisions with cuda_foldjet (namespace tc2_tm_opt, unique kernel names).
// Zero cudaMalloc / zero ScratchPool. <= 99 KiB dynamic SMEM (sm_80/86/89/120a).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <vector>

#include "../../abi/tc2_arch_ops.h"
#include "../../core/tc2_weight_layout.hpp"

namespace tc2_tm_opt {

using bf = __nv_bfloat16;

#define TC2_TM_DEVI __device__ __forceinline__

static constexpr int kD = 128;
static constexpr int kHs = 128;
static constexpr int kNcol = 4 * kHs;  // 512
static constexpr int kMaxDynSmem99K = 99 * 1024;  // 101,376 B

#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID == 80)
static constexpr int kK1wSt = 4;
#else
static constexpr int kK1wSt = 3;
#endif

// -----------------------------------------------------------------------------
// PTX helpers (sm_80 / sm_86 / sm_89 / sm_90a / sm_120a compatible)
// -----------------------------------------------------------------------------
TC2_TM_DEVI uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

TC2_TM_DEVI void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes = 16u) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}

TC2_TM_DEVI void cp_async16_nb(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               ::"r"(dst), "l"(src) : "memory");
}

TC2_TM_DEVI void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
TC2_TM_DEVI void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

TC2_TM_DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

TC2_TM_DEVI void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

TC2_TM_DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

TC2_TM_DEVI uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}

TC2_TM_DEVI void sts64(uint32_t a, uint2 v) {
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(a), "r"(v.x), "r"(v.y) : "memory");
}

TC2_TM_DEVI uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}

TC2_TM_DEVI void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

TC2_TM_DEVI uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a));
  return v;
}

TC2_TM_DEVI void sts32(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v) : "memory");
}

TC2_TM_DEVI void stg128(void* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

TC2_TM_DEVI void stg32(void* p, uint32_t v) {
  asm volatile("st.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

TC2_TM_DEVI uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

TC2_TM_DEVI float round_bf16f(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

TC2_TM_DEVI float bf16lo(uint32_t v) { return __uint_as_float(v << 16); }
TC2_TM_DEVI float bf16hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

TC2_TM_DEVI uint32_t add_bf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(0x3f803f80u), "r"(b));
  return r;
}

TC2_TM_DEVI float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

// Partial-warp reductions with exact lane-group masks (never 0xffffffff in masked branches).
TC2_TM_DEVI float quad_sum(float v) {
  const unsigned m = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(m, v, 1);
  v += __shfl_xor_sync(m, v, 2);
  return v;
}

TC2_TM_DEVI float half_warp_sum(float v) {
  const unsigned m = 0xffffu << (threadIdx.x & 16u);
  v += __shfl_xor_sync(m, v, 1);
  v += __shfl_xor_sync(m, v, 2);
  v += __shfl_xor_sync(m, v, 4);
  v += __shfl_xor_sync(m, v, 8);
  return v;
}

// Swizzle helpers (identical bank-conflict-free bijections).
TC2_TM_DEVI uint32_t wkmaj(uint32_t row, uint32_t c) {
  return (row >> 1) * 128u + ((((row & 1u) * 4u + c) ^ ((row >> 1) & 7u)) << 4);
}

template <int BM>
TC2_TM_DEVI uint32_t wmmaj(uint32_t row, uint32_t c) {
  return row * (BM * 2u) + ((c ^ (row & 7u)) << 4);
}

// [64, 64] BF16 (128 B/row, 8 granules) XOR swizzle.
TC2_TM_DEVI uint32_t swz64(uint32_t row, uint32_t g) {
  return row * 128u + ((g ^ (row & 7u)) << 4);
}

// [64, 128] BF16 (256 B/row, 16 granules) XOR swizzle.
TC2_TM_DEVI uint32_t swz128(uint32_t row, uint32_t g) {
  return row * 256u + ((g ^ (row & 7u)) << 4);
}

TC2_TM_DEVI void stage_word(uint32_t stg, int row, int col2, int cols, uint32_t w) {
  sts32(stg + static_cast<uint32_t>(row) * static_cast<uint32_t>(cols * 2 + 16) +
            static_cast<uint32_t>(col2) * 4u,
        w);
}

template <int ROWS, int COLS, int NTHR>
TC2_TM_DEVI void tile_store16(uint32_t stg, bf* dst, size_t ld) {
  constexpr int GR = COLS / 8;
#pragma unroll
  for (int e = 0; e < ROWS * GR / NTHR; ++e) {
    const int idx = static_cast<int>(threadIdx.x) + NTHR * e;
    const int r = idx / GR;
    const int gk = idx - r * GR;
    stg128(dst + static_cast<size_t>(r) * ld + 8 * gk,
           lds128(stg + static_cast<uint32_t>(r) * static_cast<uint32_t>(COLS * 2 + 16) +
                  static_cast<uint32_t>(gk) * 16u));
  }
}

TC2_TM_DEVI uint32_t apply_keep_u8_bf16x2(uint32_t w, uint32_t k0, uint32_t k1, float inv_kr) {
  const float lo = k0 ? (bf16lo(w) * inv_kr) : 0.f;
  const float hi = k1 ? (bf16hi(w) * inv_kr) : 0.f;
  return pack_bf16(lo, hi);
}

// -----------------------------------------------------------------------------
// Thread-safe host runtime cache (std::atomic fast paths, zero cudaMalloc!)
// -----------------------------------------------------------------------------
struct RuntimeCache {
  static constexpr int kMaxDevs = 64;

  static std::atomic<int>& sm_slot(int dev) noexcept {
    static std::array<std::atomic<int>, kMaxDevs> slots{};
    return slots[static_cast<size_t>(dev)];
  }

  static int sm_count(int dev) noexcept {
    if (dev >= 0 && dev < kMaxDevs) {
      const int cached = sm_slot(dev).load(std::memory_order_acquire);
      if (cached > 0) return cached;
    }
    int n = 0;
    if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
      return 1;
    }
    if (dev >= 0 && dev < kMaxDevs) {
      sm_slot(dev).store(n, std::memory_order_release);
    }
    return n;
  }

  template <typename Kernel>
  static cudaError_t set_smem(Kernel kernel, int bytes, cudaStream_t stream = nullptr) {
    if (bytes <= 48 * 1024) return cudaSuccess;
    int dev = 0;
    cudaError_t st = cudaGetDevice(&dev);
    if (st != cudaSuccess) return st;
    static std::mutex mu;
    static std::set<std::tuple<int, const void*, int>> done;
    const auto key = std::make_tuple(dev, reinterpret_cast<const void*>(kernel), bytes);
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

// Zero-cudaMalloc scoped cuBLAS handle manager (XLA-owned 32 MiB workspace on capture!).
class ScopedCublas {
  static constexpr size_t kCublasWsBytes = 32ULL << 20;
  static constexpr int kMaxDevs = 64;

  struct Slot {
    std::mutex mu;
    std::atomic<bool> ready{false};
    cublasHandle_t handle = nullptr;
  };

  static Slot& slot(int dev, uintptr_t idx) {
    static std::mutex mu;
    static std::map<int, std::array<Slot, 2>> slots;
    std::lock_guard<std::mutex> lk(mu);
    return slots[dev][idx & 1u];
  }

  static std::mutex& eager_mu() {
    static std::mutex mu;
    return mu;
  }

  static std::map<std::pair<int, uintptr_t>, std::vector<cublasHandle_t>>& eager_pool() {
    static std::map<std::pair<int, uintptr_t>, std::vector<cublasHandle_t>> pool;
    return pool;
  }

  static bool bind(cublasHandle_t h, cudaStream_t stream, void* ws, size_t ws_bytes) {
    if (cublasSetStream(h, stream) != CUBLAS_STATUS_SUCCESS) return false;
    if (ws != nullptr && ws_bytes >= kCublasWsBytes) {
      if (cublasSetWorkspace(h, ws, ws_bytes) != CUBLAS_STATUS_SUCCESS) return false;
    }
    return true;
  }

 public:
  static cudaError_t warmup(
      int dev, cudaStream_t stream, void* ws, size_t ws_bytes,
      const bf* op_a = nullptr, const bf* op_b = nullptr, bf* op_c = nullptr,
      int op_L = 16, int op_batch = 2) {
    if (dev < 0 || dev >= kMaxDevs) return cudaErrorInvalidDevice;
    if (ws != nullptr && ws_bytes < kCublasWsBytes) return cudaErrorInvalidValue;
    for (int i = 0; i < 2; ++i) {
      Slot& s = slot(dev, static_cast<uintptr_t>(i));
      std::lock_guard<std::mutex> lk(s.mu);
      if (s.ready.load(std::memory_order_acquire)) continue;
      if (s.handle == nullptr) {
        if (cublasCreate(&s.handle) != CUBLAS_STATUS_SUCCESS) return cudaErrorInitializationError;
      }
      if (ws == nullptr || stream == nullptr) {
        return cudaErrorInvalidValue;
      }
      constexpr size_t kOpBytes = 2ULL * 16ULL * 16ULL * sizeof(bf);  // 1024 B per operand
      constexpr size_t kOpReserve = 4096ULL;  // 256B-aligned disjoint tail >= 3 * kOpBytes
      const bf* a = op_a;
      const bf* b = op_b;
      bf* c = op_c;
      int L = op_L;
      int batch = op_batch;
      size_t reg_ws_bytes = ws_bytes;
      const uintptr_t ws_addr = reinterpret_cast<uintptr_t>(ws);
      if (a != nullptr && b != nullptr && c != nullptr) {
        // Require caller operands strictly disjoint from the registered cuBLAS workspace.
        const uint64_t op_sz = static_cast<uint64_t>(batch) * static_cast<uint64_t>(L) *
                               static_cast<uint64_t>(L) * sizeof(bf);
        auto ov = [&](const void* p) {
          const uintptr_t pa = reinterpret_cast<uintptr_t>(p);
          return pa < ws_addr + reg_ws_bytes && ws_addr < pa + op_sz;
        };
        if (ov(a) || ov(b) || ov(c)) return cudaErrorInvalidValue;
      } else {
        // Carve disjoint A/B/C strictly OUTSIDE the registered cublasSetWorkspace sub-slice!
        reg_ws_bytes = ws_bytes - kOpReserve;
        if (reg_ws_bytes < (16ULL << 20)) return cudaErrorInvalidValue;
        uint8_t* tail = static_cast<uint8_t*>(ws) + reg_ws_bytes;
        if (cudaMemsetAsync(tail, 0, 3ULL * kOpBytes, stream) != cudaSuccess) {
          return cudaErrorLaunchFailure;
        }
        a = reinterpret_cast<const bf*>(tail);
        b = reinterpret_cast<const bf*>(tail + kOpBytes);
        c = reinterpret_cast<bf*>(tail + 2ULL * kOpBytes);
        L = 16;
        batch = 2;
      }
      if (cublasSetStream(s.handle, stream) != CUBLAS_STATUS_SUCCESS ||
          cublasSetWorkspace(s.handle, ws, reg_ws_bytes) != CUBLAS_STATUS_SUCCESS) {
        return cudaErrorInitializationError;
      }
      const float alpha = 1.f, beta = 0.f;
      const long long stride = static_cast<long long>(L) * L;
      const cublasStatus_t cst = cublasGemmStridedBatchedEx(
          s.handle, CUBLAS_OP_N, CUBLAS_OP_N, L, L, L,
          &alpha, b, CUDA_R_16BF, L, stride,
          a, CUDA_R_16BF, L, stride,
          &beta, c, CUDA_R_16BF, L, stride,
          batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      const bool unbind_ok = bind(s.handle, nullptr, nullptr, 0);
      if (cst != CUBLAS_STATUS_SUCCESS || !unbind_ok) {
        return cudaErrorInitializationError;
      }
      s.ready.store(true, std::memory_order_release);
    }
    return cudaSuccess;
  }

  ScopedCublas(int dev, cudaStream_t stream, void* ws, size_t ws_bytes)
      : key_(dev, reinterpret_cast<uintptr_t>(stream)) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = stream &&
        (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone);
    if (ws != nullptr && ws_bytes >= kCublasWsBytes) {
      Slot& s = slot(dev, key_.second >> 4);
      lease_ = std::unique_lock<std::mutex>(s.mu);
      if (!s.ready.load(std::memory_order_acquire)) {
        if (capturing) return;  // Reject unwarmed graph capture!
        if (s.handle == nullptr && cublasCreate(&s.handle) != CUBLAS_STATUS_SUCCESS) return;
      }
      handle_ = s.handle;
    } else {
      if (capturing) return;
      {
        std::lock_guard<std::mutex> lk(eager_mu());
        auto& vec = eager_pool()[key_];
        if (!vec.empty()) {
          handle_ = vec.back();
          vec.pop_back();
        }
      }
      if (!handle_ && cublasCreate(&handle_) != CUBLAS_STATUS_SUCCESS) return;
    }
    ok_ = handle_ && bind(handle_, stream, ws, ws_bytes);
  }

  ~ScopedCublas() {
    if (handle_ && !lease_.owns_lock()) {
      std::lock_guard<std::mutex> lk(eager_mu());
      eager_pool()[key_].push_back(handle_);
    }
  }

  ScopedCublas(const ScopedCublas&) = delete;
  ScopedCublas& operator=(const ScopedCublas&) = delete;
  cublasHandle_t get() const noexcept { return ok_ ? handle_ : nullptr; }

 private:
  std::pair<int, uintptr_t> key_;
  std::unique_lock<std::mutex> lease_;
  cublasHandle_t handle_ = nullptr;
  bool ok_ = false;
};

// -----------------------------------------------------------------------------
// Exact TriMulSm80Layout unpacker backed directly by tc2_weight_layout.hpp
// -----------------------------------------------------------------------------
struct Sm120TriMulWeightPtrs {
  const bf* w1;
  const float* vs;
  const float* vb;
  const bf* wo3;
  const float* so;
  const float* eo;
  const bf* wg3;
  const float* sg;
  const float* eg;
  const bf* wdx;
  const bf* wgo_raw;
  const bf* wo_t;
  const float* spx;
  const float* eo2;
  const float* gi;
  const float* bi;
  const float* go;
  const float* bo_ln;
};

inline bool unpack_sm120_tm_weights(
    const void* slab_base, const Tc2SublayerWeightDesc* desc,
    uint32_t arch_id, uint32_t num_blocks, bool outgoing,
    Sm120TriMulWeightPtrs* out) noexcept {
  using L = tc2::trunk::TriMulSm80Layout;
  if (!slab_base || !desc || !out) return false;
  if (tc2::trunk::wl_is_sm90_family(arch_id)) return false;
  if (num_blocks == 0u || num_blocks > TC2_MAX_EVOFORMER_BLOCKS) return false;
  if (desc->layout_kind != TC2_WLAYOUT_SM80_TRIMUL_BF16) return false;
  if (desc->bytes != L::kTotalBytes) return false;
  constexpr uint32_t kReqFlags =
      TC2_WFLAG_BF16_GEMMS | TC2_WFLAG_FP32_LN_BIAS |
      TC2_WFLAG_ZERO_FP32_GEMM_DUP | TC2_WFLAG_PRETRANSPOSED_BWD;
  if ((desc->flags & kReqFlags) != kReqFlags) return false;
  const bool has_swap = (desc->flags & TC2_WFLAG_HALF_SWAPPED_INCOMING) != 0u;
  if (outgoing ? has_swap : !has_swap) return false;

  const bool raw_blk = (desc->flags & TC2_WFLAG_RAW_BLOCK_PAYLOAD) != 0u;
  if (raw_blk && num_blocks != 1u) return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(slab_base);
  if ((base % TC2_WEIGHT_SLAB_ALIGN) != 0u) return false;
  if ((desc->offset % TC2_WEIGHT_SLAB_ALIGN) != 0u) return false;
  const uint64_t data_off = raw_blk ? 0ULL : tc2::trunk::wl_data_offset(num_blocks);
  const uint64_t blk_bytes = tc2::trunk::wl_block_bytes(arch_id);
  const uint64_t total_slab = raw_blk ? blk_bytes : tc2::trunk::wl_total_slab_bytes(arch_id, num_blocks);
  if (blk_bytes == 0u || desc->offset < data_off) return false;
  if (desc->offset > total_slab || desc->bytes > total_slab - desc->offset) return false;
  if (base > UINTPTR_MAX - desc->offset || (base + desc->offset) > UINTPTR_MAX - desc->bytes) {
    return false;
  }
  const uint64_t rel = desc->offset - data_off;
  const uint64_t blk_idx = raw_blk ? 0ULL : (rel / blk_bytes);
  if (blk_idx >= static_cast<uint64_t>(num_blocks)) return false;
  const Tc2BlockWeightOffsets expected = raw_blk
      ? tc2::trunk::wl_compute_raw_block_offsets(arch_id)
      : tc2::trunk::wl_compute_block_offsets(arch_id, num_blocks, static_cast<uint32_t>(blk_idx));
  const Tc2SublayerWeightDesc& exp_sub = outgoing ? expected.trimul_out : expected.trimul_in;
  if (desc->offset != exp_sub.offset || desc->flags != exp_sub.flags) return false;

  const uint8_t* p = static_cast<const uint8_t*>(slab_base) + desc->offset;
  out->w1 = reinterpret_cast<const bf*>(p + L::kW1);
  out->vs = reinterpret_cast<const float*>(p + L::kVs);
  out->vb = reinterpret_cast<const float*>(p + L::kVb);
  out->wo3 = reinterpret_cast<const bf*>(p + L::kWo3);
  out->so = reinterpret_cast<const float*>(p + L::kSo);
  out->eo = reinterpret_cast<const float*>(p + L::kEo);
  out->wg3 = reinterpret_cast<const bf*>(p + L::kWg3);
  out->sg = reinterpret_cast<const float*>(p + L::kSg);
  out->eg = reinterpret_cast<const float*>(p + L::kEg);
  out->wdx = reinterpret_cast<const bf*>(p + L::kWdx);
  out->wgo_raw = out->wdx + static_cast<size_t>(kNcol) * kD;
  out->wo_t = reinterpret_cast<const bf*>(p + L::kWoT);
  out->spx = reinterpret_cast<const float*>(p + L::kSpx);
  out->eo2 = reinterpret_cast<const float*>(p + L::kEo2);
  out->gi = reinterpret_cast<const float*>(p + L::kGi);
  out->bi = reinterpret_cast<const float*>(p + L::kBi);
  out->go = reinterpret_cast<const float*>(p + L::kGo);
  out->bo_ln = reinterpret_cast<const float*>(p + L::kBoLn);
  return true;
}

// -----------------------------------------------------------------------------
// Shared WTile GEMM helper (cleanly namespaced in tc2_tm_opt)
// -----------------------------------------------------------------------------
struct GemmOps {
  const bf* A;
  size_t lda;
  int i0, Mlim;
  const bf* B;
  size_t ldb;
  int j0, Nlim;
};

struct NoHook {
  TC2_TM_DEVI void load(uint32_t, int) const {}
  TC2_TM_DEVI void transform(uint32_t) const {}
};

template <int BM_, int BN_, int WM_, int WN_, int ST_, bool AM_, bool RP_ = false>
struct WTile {
  static constexpr int BM = BM_, BN = BN_, BK = 32, ST = ST_, WM = WM_, WN = WN_;
  static constexpr int NTHR = 32 * WM * WN;
  static constexpr int WTM = BM / WM, WTN = BN / WN;
  static constexpr int MT = WTM / 16, NP = WTN / 16;
  static constexpr int TILE_A = BM * BK * 2, TILE_B = BN * BK * 2, STAGE = TILE_A + TILE_B;
  static constexpr int SMEM = ST * STAGE;
  static constexpr bool AM = AM_, RP = RP_;
  static_assert(WTM % 16 == 0 && WTN % 16 == 0 && ST >= 3, "WTile config");
  static_assert((4 * BM) % NTHR == 0 && (4 * BN) % NTHR == 0, "WTile granules");

  float acc[MT][2 * NP][4];

  TC2_TM_DEVI void zero() {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 2 * NP; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.f;
  }

  template <class Hook = NoHook>
  TC2_TM_DEVI void run_fast(uint32_t s0, int nk, const GemmOps& o, const Hook& hook = Hook()) {
    constexpr int GA = 4 * BM / NTHR, GB = 4 * BN / NTHR, KK = BK / 16;
    constexpr int GPR = BM / 8, RPE = NTHR / GPR;
    constexpr uint32_t DSB = NTHR * 16, DSA = AM ? RPE * BM * 2 : NTHR * 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WN, wn = warp % WN;
    zero();
    const int rb = tid >> 2, cb = tid & 3;
    const uint32_t dB0 = TILE_A + wkmaj(rb, cb);
    const char* pB = reinterpret_cast<const char*>(o.B) + (static_cast<size_t>(o.j0 + rb) * o.ldb + 8 * cb) * 2;
    const size_t eB = static_cast<size_t>(NTHR / 4) * o.ldb * 2;
    uint32_t dA0;
    const char* pA;
    size_t eA, kA;
    if constexpr (!AM) {
      dA0 = wkmaj(rb, cb);
      pA = reinterpret_cast<const char*>(o.A) + (static_cast<size_t>(o.i0 + rb) * o.lda + 8 * cb) * 2;
      eA = static_cast<size_t>(NTHR / 4) * o.lda * 2;
      kA = 64;
    } else {
      const int ra = tid / GPR, ca = tid % GPR;
      dA0 = wmmaj<BM>(ra, ca);
      pA = reinterpret_cast<const char*>(o.A) + (static_cast<size_t>(ra) * o.lda + o.i0 + 8 * ca) * 2;
      eA = static_cast<size_t>(RPE) * o.lda * 2;
      kA = static_cast<size_t>(BK) * o.lda * 2;
    }
    auto issue = [&](uint32_t sa) {
#pragma unroll
      for (int e = 0; e < GA; ++e) cp_async16_nb(sa + dA0 + e * DSA, pA + static_cast<size_t>(e) * eA);
#pragma unroll
      for (int e = 0; e < GB; ++e) cp_async16_nb(sa + dB0 + e * DSB, pB + static_cast<size_t>(e) * eB);
      pA += kA;
      pB += 64;
    };
    const int mi = lane >> 3, r8 = lane & 7;
    uint32_t afk[KK], afm[MT], bo[KK];
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      afk[kk] = AM ? 0u : wkmaj(WTM * wm + (RP ? 2 * r8 + (mi & 1) : r8 + (mi & 1) * 8), 2 * kk + (mi >> 1));
      bo[kk] = TILE_A + wkmaj(WTN * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      afm[t] = AM ? wmmaj<BM>((mi >> 1) * 8 + r8, (WTM / 8) * wm + 2 * t + (mi & 1)) : 0u;
    }
    uint32_t af[2][MT][4], bf[2][NP][4];
    auto load_frags = [&](int buf, uint32_t sa, int kk) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        if constexpr (!AM) ldsm_x4(af[buf][mt], sa + afk[kk] + mt * 1024);
        else ldsm_x4_t(af[buf][mt], sa + afm[mt] + kk * (16 * BM * 2));
      }
#pragma unroll
      for (int np = 0; np < NP; ++np) ldsm_x4(bf[buf][np], sa + bo[kk] + np * 1024);
    };
    auto mma_all = [&](int buf) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int np = 0; np < NP; ++np) {
          mma16816(acc[mt][2 * np], af[buf][mt], bf[buf][np][0], bf[buf][np][1]);
          mma16816(acc[mt][2 * np + 1], af[buf][mt], bf[buf][np][2], bf[buf][np][3]);
        }
    };
    const uint32_t send = s0 + ST * STAGE;
    uint32_t rd = s0, wr = s0 + (ST - 1) * STAGE;
#pragma unroll
    for (int st = 0; st < ST - 1; ++st) {
      if (st < nk) { issue(s0 + st * STAGE); hook.load(s0 + st * STAGE, st); }
      cp_async_commit();
    }
    cp_async_wait<ST - 2>();
    hook.transform(s0);
    __syncthreads();
    load_frags(0, rd, 0);
#pragma unroll 1
    for (int kt = 0; kt < nk; ++kt) {
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        if (kk == KK - 1) {
          cp_async_wait<ST - 3>();
          const uint32_t nxt = rd + STAGE == send ? s0 : rd + STAGE;
          if (kt + 1 < nk) hook.transform(nxt);
          __syncthreads();
          if (kt + ST - 1 < nk) { issue(wr); hook.load(wr, kt + ST - 1); }
          cp_async_commit();
          wr = wr + STAGE == send ? s0 : wr + STAGE;
          rd = rd + STAGE == send ? s0 : rd + STAGE;
          if (kt + 1 < nk) load_frags((kk + 1) & 1, rd, 0);
        } else {
          load_frags((kk + 1) & 1, rd, kk + 1);
        }
        mma_all(kk & 1);
      }
    }
    cp_async_wait<0>();
    __syncthreads();
  }
};

// -----------------------------------------------------------------------------
// Forward K1w with optional prev_ln_stats seam (skips Pass-1 LN variance!)
// -----------------------------------------------------------------------------
struct K1wOptParams {
  const bf* z;
  const bf* w1;
  const float* vs;
  const float* vb;
  const float2* prev_st;  // Non-null when consuming 8B (mean, rstd) from prior sublayer
  float2* stw;            // Saved tm_st_in (may be nullptr when !save_for_bwd and prev_st != nullptr)
  float eps;
  const uint8_t* mask;
  bf* planes;
  int T, L, D, ncol;
};

using K1wTile = WTile<128, 128, 2, 2, kK1wSt, false, true>;
static constexpr int kK1wStg = 272;
static constexpr int kK1wStatsSmem = K1wTile::SMEM + 128 * 8;
static constexpr int kK1wPrevStSmem = K1wTile::SMEM;

struct K1StatHook {
  uint32_t off;
  mutable float s1[4], s2[4], piv[4];
  mutable bool first;
  TC2_TM_DEVI K1StatHook() : off(wkmaj(threadIdx.x >> 2, threadIdx.x & 3)), first(true) {
#pragma unroll
    for (int e = 0; e < 4; ++e) { s1[e] = 0.f; s2[e] = 0.f; piv[e] = 0.f; }
  }
  TC2_TM_DEVI void load(uint32_t, int) const {}
  TC2_TM_DEVI void transform(uint32_t stage) const {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const uint4 v = lds128(stage + off + e * 2048);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      if (first) piv[e] = bf16lo(w[0]);
      float a = 0.f, b = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float d0 = bf16lo(w[i]) - piv[e], d1 = bf16hi(w[i]) - piv[e];
        a += d0 + d1;
        b = fmaf(d0, d0, fmaf(d1, d1, b));
      }
      s1[e] += a;
      s2[e] += b;
    }
    first = false;
  }
};

template <bool HAS_PREV_ST>
__global__ void __launch_bounds__(128, 2)
tc2_tm_opt_k1w_kernel(const K1wOptParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const int ntn = p.ncol >> 7;
  const int mtile = static_cast<int>(blockIdx.x) / ntn;
  const int ntile = static_cast<int>(blockIdx.x) - mtile * ntn;
  const int t0 = mtile * 128, j0 = ntile * 128;

  K1wTile tl;
  const int tid0 = threadIdx.x;
  GemmOps gop{p.z, static_cast<size_t>(p.D), t0, p.T, p.w1, static_cast<size_t>(p.D), j0, p.ncol};
  if constexpr (!HAS_PREV_ST) {
    K1StatHook hook;
    tl.run_fast(s0, p.D >> 5, gop, hook);
    const float n = p.D * 0.25f, inv = 1.f / p.D;
    const float dead_rstd = rsqrtf(p.eps);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float tot = quad_sum(hook.s1[e] + n * hook.piv[e]);
      const float mean = tot * inv, dm = mean - hook.piv[e];
      const float ss = quad_sum(fmaf(n * dm, dm, fmaf(-2.f * dm, hook.s1[e], hook.s2[e])));
      const float rstd = rsqrtf(fmaxf(ss * inv, 0.f) + p.eps);
      const int row = (tid0 >> 2) + 32 * e;
      if ((tid0 & 3) == 0) {
        sts64(s0 + K1wTile::SMEM + row * 8, make_uint2(__float_as_uint(mean), __float_as_uint(rstd)));
        if (ntile == 0 && p.stw != nullptr) {
          const int tok = t0 + row;
          bool live = true;
          if (p.mask != nullptr) {
            const int i = tok / p.L, j = tok - i * p.L;
            live = (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0);
          }
          p.stw[tok] = live ? make_float2(mean, rstd) : make_float2(0.f, dead_rstd);
        }
      }
    }
    __syncthreads();
  } else {
    tl.run_fast(s0, p.D >> 5, gop);
  }

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  constexpr int MT = K1wTile::MT, NP = K1wTile::NP;
  const float dead_rstd_prev = rsqrtf(p.eps);
  float rs[MT][2], mr[MT][2], mk[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int tok = t0 + 64 * wm + 16 * mt + 2 * g8 + rh;
      float m = 1.f;
      if (p.mask != nullptr) {
        const int i = tok / p.L, j = tok - i * p.L;
        m = (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1.f : 0.f;
      }
      mk[mt][rh] = m;
      float2 s;
      if constexpr (HAS_PREV_ST) {
        s = (m != 0.f) ? __ldg(p.prev_st + tok) : make_float2(0.f, dead_rstd_prev);
        if (ntile == 0 && wn == 0 && p.stw != nullptr && p.stw != p.prev_st && q == 0) {
          p.stw[tok] = s;
        }
      } else {
        const uint2 u = lds64(s0 + K1wTile::SMEM + (64 * wm + 16 * mt + 2 * g8 + rh) * 8);
        s = make_float2(__uint_as_float(u.x), __uint_as_float(u.y));
      }
      rs[mt][rh] = s.y;
      mr[mt][rh] = s.x * s.y;
    }
#pragma unroll
  for (int np = 0; np < NP; ++np) {
    const int R = j0 + 64 * wn + 16 * np + 2 * q;
    const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs + R));
    const float2 sp = __ldg(reinterpret_cast<const float2*>(p.vs + R + 8));
    const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb + R));
    const float2 bp = __ldg(reinterpret_cast<const float2*>(p.vb + R + 8));
    const int ch = 32 * wn + 8 * np + 2 * q;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      float u[2][2];
#pragma unroll
      for (int rh = 0; rh < 2; ++rh)
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          if (mk[mt][rh] != 0.f) {
            const float ag = tl.acc[mt][2 * np][2 * rh + cc];
            const float ap = tl.acc[mt][2 * np + 1][2 * rh + cc];
            const float g = fmaf(rs[mt][rh], ag, fmaf(-mr[mt][rh], cc ? sg.y : sg.x, cc ? bg.y : bg.x));
            const float pp = fmaf(rs[mt][rh], ap, fmaf(-mr[mt][rh], cc ? sp.y : sp.x, cc ? bp.y : bp.x));
            u[rh][cc] = round_bf16f(fmaf(pp, tanh_approx(g), pp));
          } else {
            u[rh][cc] = 0.f;
          }
        }
      const int tw = 32 * wm + 8 * mt + g8;
      sts32(s0 + ch * kK1wStg + tw * 4, pack_bf16(u[0][0], u[1][0]));
      sts32(s0 + (ch + 1) * kK1wStg + tw * 4, pack_bf16(u[0][1], u[1][1]));
    }
  }
  __syncthreads();
  bf* out = p.planes + static_cast<size_t>(ntile * 64) * p.T + t0;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int idx = tid + 128 * e, r = idx >> 4, gk = idx & 15;
    stg128(out + static_cast<size_t>(r) * p.T + 8 * gk, lds128(s0 + r * kK1wStg + gk * 16));
  }
}

// -----------------------------------------------------------------------------
// L % 16 == 0 Tuned Contraction Core (BK=32 + K_TAIL=16 peeled zero-fill tile!)
// -----------------------------------------------------------------------------
namespace contract {

template <int BM_, int BN_, int BK_, int ST_, int THREADS_ = 128>
struct Cfg {
  static constexpr int BM = BM_, BN = BN_, BK = BK_, ST = ST_;
  static constexpr int NT = BN / 16, MT = BM / (THREADS_ / 4);
  static constexpr int THREADS = THREADS_;
  static constexpr int AS = BM * BK * 2, BS = BN * BK * 2, STAGE = AS + BS;
  static constexpr int SMEM = ST * STAGE;
  static constexpr int MINB = (THREADS == 256 || SMEM > 83000) ? 1 : 2;
  static_assert(SMEM <= kMaxDynSmem99K, "contract SMEM exceeds 99 KiB");
};

template <int CPR>
TC2_TM_DEVI uint32_t offset(int row, int chunk) {
  return static_cast<uint32_t>(row) * (CPR * 16u) +
         (static_cast<uint32_t>(chunk ^ (CPR == 4 ? ((row >> 1) & 3) : (row & 7))) << 4);
}

struct Params {
  const bf* a;
  const bf* b;
  bf* out;
  int n, ch, mode;
};

template <class C, bool AM, bool BMN, bool EDGE, bool K_TAIL>
TC2_TM_DEVI void tile(const Params& p, int channel, int ti, int tj, uint8_t* storage) {
  constexpr int CA = AM ? C::BM / 8 : C::BK / 8;
  constexpr int CB = BMN ? C::BN / 8 : C::BK / 8;
  constexpr int NA = C::BM * C::BK / 8 / C::THREADS;
  constexpr int NB = C::BN * C::BK / 8 / C::THREADS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp >> 1, wn = warp & 1;
  const int i0 = ti * C::BM, j0 = tj * C::BN, n = p.n;
  const int steps = K_TAIL ? ((n + C::BK - 1) / C::BK) : (n / C::BK);
  const int rem_k = K_TAIL ? (n - (steps - 1) * C::BK) : C::BK;
  const size_t plane = static_cast<size_t>(channel) * n * n;
  const uint32_t s0 = smem_u32(storage);

  const bf* pa[NA];
  const bf* pb[NB];
  uint32_t sa[NA], sb[NB], za[NA], zb[NB];
  uint8_t ak_tail[NA], bk_tail[NB];
#pragma unroll
  for (int q = 0; q < NA; ++q) {
    const int idx = tid + q * C::THREADS, r = idx / CA, c = idx % CA;
    const bool in = !EDGE || (AM ? i0 + c * 8 : i0 + r) < n;
    za[q] = in ? 16u : 0u;
    ak_tail[q] = static_cast<uint8_t>(AM ? (r < rem_k) : (c * 8 < rem_k));
    pa[q] = p.a + plane + (AM ? static_cast<size_t>(r) * n + (in ? i0 + c * 8 : 0)
                              : static_cast<size_t>(in ? i0 + r : 0) * n + c * 8);
    sa[q] = offset<CA>(r, c);
  }
#pragma unroll
  for (int q = 0; q < NB; ++q) {
    const int idx = tid + q * C::THREADS, r = idx / CB, c = idx % CB;
    const bool in = !EDGE || (BMN ? j0 + c * 8 : j0 + r) < n;
    zb[q] = in ? 16u : 0u;
    bk_tail[q] = static_cast<uint8_t>(BMN ? (r < rem_k) : (c * 8 < rem_k));
    pb[q] = p.b + plane + (BMN ? static_cast<size_t>(r) * n + (in ? j0 + c * 8 : 0)
                               : static_cast<size_t>(in ? j0 + r : 0) * n + c * 8);
    sb[q] = C::AS + offset<CB>(r, c);
  }

  auto issue = [&](int kt, int slot) {
    const uint32_t base = s0 + static_cast<uint32_t>(slot) * C::STAGE;
    const size_t ka = static_cast<size_t>(kt) * C::BK * (AM ? n : 1);
    const size_t kb = static_cast<size_t>(kt) * C::BK * (BMN ? n : 1);
    const bool is_tail = K_TAIL && (kt == steps - 1);
#pragma unroll
    for (int q = 0; q < NA; ++q) {
      if constexpr (K_TAIL) {
        const uint32_t bytes = is_tail ? (ak_tail[q] ? za[q] : 0u) : (EDGE ? za[q] : 16u);
        cp_async16(base + sa[q], (bytes != 0u) ? (pa[q] + ka) : pa[q], bytes);
      } else {
        cp_async16(base + sa[q], pa[q] + ka, EDGE ? za[q] : 16u);
      }
    }
#pragma unroll
    for (int q = 0; q < NB; ++q) {
      if constexpr (K_TAIL) {
        const uint32_t bytes = is_tail ? (bk_tail[q] ? zb[q] : 0u) : (EDGE ? zb[q] : 16u);
        cp_async16(base + sb[q], (bytes != 0u) ? (pb[q] + kb) : pb[q], bytes);
      } else {
        cp_async16(base + sb[q], pb[q] + kb, EDGE ? zb[q] : 16u);
      }
    }
  };

  float acc[C::MT][C::NT][4];
#pragma unroll
  for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < C::NT; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.f;

  constexpr int KS = C::BK / 16;
  uint32_t af[2][C::MT][4], bf_[2][C::NT / 2][4];
  uint32_t ao[C::MT][KS], bo[C::NT / 2][KS];
#pragma unroll
  for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      ao[mt][ks] = AM ? offset<CA>(ks * 16 + (lane & 7) + 8 * (lane >> 4),
                                   2 * (wm * C::MT + mt) + ((lane >> 3) & 1))
                      : offset<CA>(wm * C::MT * 16 + mt * 16 + (lane & 15),
                                   ks * 2 + (lane >> 4));
    }
#pragma unroll
  for (int np = 0; np < C::NT / 2; ++np)
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      bo[np][ks] = C::AS + (BMN ? offset<CB>(ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1),
                                              wn * C::NT + np * 2 + (lane >> 4))
                                : offset<CB>(wn * C::NT * 8 + np * 16 + (lane & 7) + 8 * (lane >> 4),
                                             ks * 2 + ((lane >> 3) & 1)));
    }

  auto fragments = [&](int buf, int slot, int ks) {
    const uint32_t base = s0 + static_cast<uint32_t>(slot) * C::STAGE;
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt) {
      if constexpr (AM) ldsm_x4_t(af[buf][mt], base + ao[mt][ks]);
      else ldsm_x4(af[buf][mt], base + ao[mt][ks]);
    }
#pragma unroll
    for (int np = 0; np < C::NT / 2; ++np) {
      if constexpr (BMN) ldsm_x4_t(bf_[buf][np], base + bo[np][ks]);
      else ldsm_x4(bf_[buf][np], base + bo[np][ks]);
    }
  };

#pragma unroll
  for (int slot = 0; slot < C::ST - 1; ++slot) {
    if (slot < steps) issue(slot, slot);
    cp_async_commit();
  }
  cp_async_wait<C::ST - 2>();
  __syncthreads();
  fragments(0, 0, 0);
  int rd = 0, wr = C::ST - 1;
#pragma unroll 1
  for (int kt = 0; kt < steps; ++kt) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      if (ks + 1 < KS) {
        fragments((ks & 1) ^ 1, rd, ks + 1);
      } else {
        cp_async_wait<C::ST - 3>();
        __syncthreads();
        if (kt + C::ST - 1 < steps) issue(kt + C::ST - 1, wr);
        cp_async_commit();
        rd = (rd + 1 == C::ST) ? 0 : (rd + 1);
        wr = (wr + 1 == C::ST) ? 0 : (wr + 1);
        if (kt + 1 < steps) fragments((ks & 1) ^ 1, rd, 0);
      }
#pragma unroll
      for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
        for (int np = 0; np < C::NT / 2; ++np) {
          mma16816(acc[mt][np * 2], af[ks & 1][mt], bf_[ks & 1][np][0], bf_[ks & 1][np][1]);
          mma16816(acc[mt][np * 2 + 1], af[ks & 1][mt], bf_[ks & 1][np][2], bf_[ks & 1][np][3]);
        }
    }
  }
  cp_async_wait<0>();
  __syncthreads();
  constexpr int CO = C::BN / 8;
#pragma unroll
  for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < C::NT; ++nt)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int r = wm * C::MT * 16 + 16 * mt + 8 * hh + (lane >> 2);
        const int c = wn * C::NT + nt;
        sts32(s0 + offset<CO>(r, c) + 4u * (lane & 3u),
              pack_bf16(acc[mt][nt][2 * hh], acc[mt][nt][2 * hh + 1]));
      }
  __syncthreads();
#pragma unroll
  for (int q = 0; q < C::BM * CO / C::THREADS; ++q) {
    const int idx = tid + q * C::THREADS, r = idx / CO, c = idx % CO;
    if (!EDGE || (i0 + r < n && j0 + c * 8 < n)) {
      stg128(p.out + plane + static_cast<size_t>(i0 + r) * n + j0 + c * 8,
             lds128(s0 + offset<CO>(r, c)));
    }
  }
  __syncthreads();
}

template <class C, int MODE, bool EDGE, bool K_TAIL>
__global__ void __launch_bounds__(C::THREADS, C::MINB)
tc2_tm_opt_contract_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t storage[];
  const int cols = (p.n + C::BN - 1) / C::BN;
  const int tpc = ((p.n + C::BM - 1) / C::BM) * cols;
  for (int idx = static_cast<int>(blockIdx.x); idx < tpc * p.ch; idx += static_cast<int>(gridDim.x)) {
    const int c = idx / tpc, rc = idx - c * tpc, ti = rc / cols, tj = rc - ti * cols;
    if constexpr (MODE == 0) tile<C, false, false, EDGE, K_TAIL>(p, c, ti, tj, storage);
    else if constexpr (MODE == 1) tile<C, true, true, EDGE, K_TAIL>(p, c, ti, tj, storage);
    else if constexpr (MODE == 2) tile<C, false, true, EDGE, K_TAIL>(p, c, ti, tj, storage);
    else tile<C, true, false, EDGE, K_TAIL>(p, c, ti, tj, storage);
  }
}

template <class C, int MODE, bool EDGE, bool K_TAIL>
inline cudaError_t launch_ek(const Params& p, cudaStream_t stream) {
  auto st = RuntimeCache::set_smem(tc2_tm_opt_contract_kernel<C, MODE, EDGE, K_TAIL>, C::SMEM, stream);
  if (st != cudaSuccess) return st;
  const int blocks = ((p.n + C::BM - 1) / C::BM) * ((p.n + C::BN - 1) / C::BN) * p.ch;
  tc2_tm_opt_contract_kernel<C, MODE, EDGE, K_TAIL><<<blocks, C::THREADS, C::SMEM, stream>>>(p);
  return cudaGetLastError();
}

template <class C, int MODE>
inline cudaError_t launch_m(const Params& p, cudaStream_t stream) {
  if ((p.n % 16) != 0) return cudaErrorInvalidValue;
  const bool ktail = (p.n % C::BK) != 0;
  const bool edge = (p.n % C::BM) != 0 || (p.n % C::BN) != 0;
  if (!edge && !ktail) return launch_ek<C, MODE, false, false>(p, stream);
  if (edge && !ktail) return launch_ek<C, MODE, true, false>(p, stream);
  return launch_ek<C, MODE, true, true>(p, stream);
}

template <class C>
inline cudaError_t launch_c(const Params& p, cudaStream_t stream) {
  switch (p.mode) {
    case 0: return launch_m<C, 0>(p, stream);
    case 1: return launch_m<C, 1>(p, stream);
    case 2: return launch_m<C, 2>(p, stream);
    case 3: return launch_m<C, 3>(p, stream);
    default: return cudaErrorInvalidValue;
  }
}

inline cudaError_t run_cfg(const bf* a, const bf* b, bf* out, int n, int ch, int mode, int cfg,
                           cudaStream_t stream) {
  Params p{a, b, out, n, ch, mode};
#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID != 120)
  using Cfg128St4 = Cfg<128, 128, 32, 4, 256>;
  using Cfg128St3 = Cfg<128, 128, 32, 3, 256>;
#else
  using Cfg128St4 = Cfg<128, 128, 32, 4>;
  using Cfg128St3 = Cfg<128, 128, 32, 3>;
#endif
  switch (cfg) {
    case 0: return launch_c<Cfg128St4>(p, stream);
    case 1: return launch_c<Cfg128St3>(p, stream);
    case 2: return launch_c<Cfg<64, 128, 32, 4>>(p, stream);
    case 3: return launch_c<Cfg<128, 64, 32, 4>>(p, stream);
    case 4: return launch_c<Cfg<64, 64, 32, 4>>(p, stream);
    case 5: return launch_c<Cfg<64, 64, 32, 3>>(p, stream);
    case 6: return launch_c<Cfg<128, 128, 32, 4, 256>>(p, stream);
    case 7: return launch_c<Cfg<64, 128, 32, 4, 256>>(p, stream);
    case 8: return launch_c<Cfg<128, 64, 32, 4, 256>>(p, stream);
    default: return cudaErrorInvalidValue;
  }
}

// Empirical SM120A tile selector (tuned live on 600W RTX PRO 6000 Blackwell; -1 routes to cuBLAS).
// Unlocks L % 16 == 0 (208, 464) using K_TAIL=16 peeled tiles; routes 464 m=1,2 and 624 to cuBLAS.
inline int sm120_tile_for(int mode, int ch, int n) noexcept {
  if (ch != 128) return -1;
  switch (n) {
    case 128: return (mode == 2) ? 0 : 4;
    case 192: return (mode == 0) ? 2 : 3;   // 14.0-15.8 us vs 23.2 us cuBLAS (1.47-1.66x!)
    case 208: return 1;                     // 18.0 us vs 23.2-25.1 us cuBLAS (1.28-1.40x!)
    case 256: return 1;                     // 22.1 us vs 27.3 us cuBLAS (1.23x!)
    case 320: return (mode == 2) ? 2 : 4;
    case 384: return (mode == 0) ? 1 : 2;
    case 448: return (mode == 2) ? 2 : 4;
    case 464: return (mode == 0) ? 2 : -1;  // m=0: 135.8 vs 141.4 us (1.04x); m=1,2 -> cuBLAS
    case 480: return (mode == 2) ? 2 : 4;
    case 512: return (mode == 2) ? 8 : 2;
    case 576: return (mode == 2) ? -1 : 4;
    case 624: return -1;                    // cuBLAS 237.8 us wins over BK=32 K_TAIL 254 us
    case 640: return 1;
    case 768: return (mode == 0) ? 1 : (mode == 1 ? 3 : 2);
    default:
      if (n >= 128 && (n % 32) == 0 && n <= 512) {
        return (mode == 2) ? 2 : 4;
      }
      if (n >= 128 && (n % 16) == 0 && n <= 256) {
        return 1;
      }
      return -1;
  }
}

template <class C, int MODE>
inline cudaError_t preconf_mode(int n, cudaStream_t s) {
  if ((n % 16) != 0) return cudaSuccess;
  const bool ktail = (n % C::BK) != 0;
  const bool edge = (n % C::BM) != 0 || (n % C::BN) != 0;
  if (!edge && !ktail) return RuntimeCache::set_smem(tc2_tm_opt_contract_kernel<C, MODE, false, false>, C::SMEM, s);
  if (edge && !ktail) return RuntimeCache::set_smem(tc2_tm_opt_contract_kernel<C, MODE, true, false>, C::SMEM, s);
  return RuntimeCache::set_smem(tc2_tm_opt_contract_kernel<C, MODE, true, true>, C::SMEM, s);
}

template <class C>
inline cudaError_t preconf_cfg_mode(int mode, int n, cudaStream_t s) {
  if (mode == 0) return preconf_mode<C, 0>(n, s);
  if (mode == 1) return preconf_mode<C, 1>(n, s);
  return preconf_mode<C, 2>(n, s);
}

inline cudaError_t preconfigure_all(cudaStream_t s = nullptr) {
  const int lengths[] = {128, 192, 208, 256, 320, 384, 448, 464, 480, 512, 576, 624, 640, 768};
  for (int n : lengths) {
    for (int mode = 0; mode < 3; ++mode) {
      const int cfg = sm120_tile_for(mode, 128, n);
      if (cfg < 0) continue;
      cudaError_t e = cudaSuccess;
      switch (cfg) {
#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID != 120)
        case 0: e = preconf_cfg_mode<Cfg<128, 128, 32, 4, 256>>(mode, n, s); break;
        case 1: e = preconf_cfg_mode<Cfg<128, 128, 32, 3, 256>>(mode, n, s); break;
#else
        case 0: e = preconf_cfg_mode<Cfg<128, 128, 32, 4>>(mode, n, s); break;
        case 1: e = preconf_cfg_mode<Cfg<128, 128, 32, 3>>(mode, n, s); break;
#endif
        case 2: e = preconf_cfg_mode<Cfg<64, 128, 32, 4>>(mode, n, s); break;
        case 3: e = preconf_cfg_mode<Cfg<128, 64, 32, 4>>(mode, n, s); break;
        case 4: e = preconf_cfg_mode<Cfg<64, 64, 32, 4>>(mode, n, s); break;
        case 5: e = preconf_cfg_mode<Cfg<64, 64, 32, 3>>(mode, n, s); break;
        case 6: e = preconf_cfg_mode<Cfg<128, 128, 32, 4, 256>>(mode, n, s); break;
        case 7: e = preconf_cfg_mode<Cfg<64, 128, 32, 4, 256>>(mode, n, s); break;
        case 8: e = preconf_cfg_mode<Cfg<128, 64, 32, 4, 256>>(mode, n, s); break;
        default: return cudaErrorInvalidConfiguration;
      }
      if (e != cudaSuccess) return e;
    }
  }
  return cudaSuccess;
}

}  // namespace contract

// -----------------------------------------------------------------------------
// Forward K3w with optional 8-byte FP32 (mean, rstd) LN-stats seam epilogue!
// -----------------------------------------------------------------------------
struct K3wOptParams {
  const uint8_t* mask;
  const bf* x;
  const bf* z;
  const bf* wo;
  const bf* wg;
  const float *so, *eo, *sg, *eg;
  float2* stw;                // Optional output LN_out stats [T, 2]
  float eps_out;
  float eps_in_next;          // Used for ln_stats_out [L*L, 2] of final masked BF16 Z_out
  int no_res;
  const float2* sti;          // Input LN stats [T, 2] (may point directly to prev_ln_stats)
  const uint8_t* keep_u8;
  const float* kr_ptr;
  bf* out;
  bf* ps;
  bf* gs;
  float2* ln_stats_out;       // Optional 8B FP32 (mean, rstd) of final masked BF16 Z_out [L*L]
  int T, L_orig, L, D, Hc;
};

constexpr int k3w_xstats_bytes(bool cmp) { return cmp ? 1024 : 3072; }
constexpr int k3w_sq_off(bool cmp) { return cmp ? 0 : 1024; }

template <int BN, int ST = 4, bool CMP = false>
struct K3wCfg {
  using TP = WTile<128, BN, 4, 2, ST, true, false>;
  using TG = WTile<128, BN, 4, 2, ST, false, false>;
  static constexpr int NTHR = TP::NTHR;
  static constexpr int SMEM_X = TP::SMEM + k3w_xstats_bytes(CMP);
  static_assert(TP::SMEM == TG::SMEM, "one ring for both phases");
  static_assert(SMEM_X <= kMaxDynSmem99K, "K3w SMEM exceeds 99 KiB");
};

template <int BN, int NTHR, bool EMIT_LN_STATS>
TC2_TM_DEVI void k3_residual_pass_opt(
    uint32_t s0, const bf* z, bf* out, int t0, int n0, int D, const uint8_t* mask,
    int L, int L_orig, int tid, int add_res, const uint8_t* keep_u8, float inv_kr,
    float2* ln_stats_out, float eps_next) {
  if constexpr (EMIT_LN_STATS) {
    // BN == 128 == D, NTHR == 256 -> 16 threads per row (1 granule = 8 BF16 each),
    // 16 rows per pass x 8 passes = 128 rows. Exact FP32 (mean, rstd) of final masked
    // BF16-rounded Z_out emitted while hot in registers (zero extra Z_out traffic!).
    static_assert(BN == 128 && NTHR == 256, "EMIT_LN_STATS requires full-row BN=128");
    const int row_in_pass = tid >> 4;
    const int gk = tid & 15;
    const float inv_d = 1.f / 128.f;
    const float dead_rstd = rsqrtf(eps_next);
#pragma unroll
    for (int p_it = 0; p_it < 8; ++p_it) {
      const int r = p_it * 16 + row_in_pass;
      const int tok = t0 + r;
      const int i = tok / L;
      const int j = tok - i * L;
      const bool live = (__ldg(mask + i) != 0) && (__ldg(mask + j) != 0);
      const size_t off = static_cast<size_t>(tok) * D + 8 * gk;
      const uint4 ov = lds128(s0 + static_cast<uint32_t>(r) * (BN * 2 + 16) + static_cast<uint32_t>(gk) * 16u);
      const uint4 zv = (add_res && live) ? __ldg(reinterpret_cast<const uint4*>(z + off))
                                         : make_uint4(0u, 0u, 0u, 0u);
      const uint2 kv = (keep_u8 != nullptr && live)
                           ? __ldg(reinterpret_cast<const uint2*>(keep_u8 + static_cast<size_t>(j) * D + 8 * gk))
                           : make_uint2(0u, 0u);
      const uint32_t ow[4] = {ov.x, ov.y, ov.z, ov.w};
      const uint32_t zw[4] = {zv.x, zv.y, zv.z, zv.w};
      uint32_t yw[4];
      float vals[8];
      float sum = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        if (live) {
          uint32_t o = ow[e];
          if (keep_u8 != nullptr) {
            const uint32_t kw = ((e < 2) ? kv.x : kv.y) >> ((e & 1) ? 16u : 0u);
            o = apply_keep_u8_bf16x2(ow[e], kw & 0xffu, kw & 0xff00u, inv_kr);
          }
          yw[e] = add_res ? add_bf16x2(zw[e], o) : o;
          vals[2 * e] = bf16lo(yw[e]);
          vals[2 * e + 1] = bf16hi(yw[e]);
          sum += vals[2 * e] + vals[2 * e + 1];
        } else {
          yw[e] = 0u;
          vals[2 * e] = 0.f;
          vals[2 * e + 1] = 0.f;
        }
      }
      stg128(out + off, make_uint4(yw[0], yw[1], yw[2], yw[3]));
      const float mean = half_warp_sum(sum) * inv_d;
      float q = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float d = vals[e] - mean;
        q = fmaf(d, d, q);
      }
      const float rstd = live ? rsqrtf(half_warp_sum(q) * inv_d + eps_next) : dead_rstd;
      if (gk == 0 && i < L_orig && j < L_orig) {
        ln_stats_out[static_cast<size_t>(i) * L_orig + j] = make_float2(live ? mean : 0.f, rstd);
      }
    }
  } else {
    constexpr int GR = BN / 8, PER = 128 * GR / NTHR;
    static_assert(PER % 4 == 0, "batches of four granules");
#pragma unroll
    for (int b = 0; b < PER / 4; ++b) {
      uint4 zv[4];
      uint2 kv[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int idx = tid + NTHR * (4 * b + e), r = idx / GR, gk = idx % GR;
        const size_t off = static_cast<size_t>(t0 + r) * D + n0 + 8 * gk;
        const size_t doff = static_cast<size_t>((t0 + r) % L) * D + n0 + 8 * gk;
        zv[e] = add_res ? __ldg(reinterpret_cast<const uint4*>(z + off)) : make_uint4(0u, 0u, 0u, 0u);
        kv[e] = (keep_u8 != nullptr) ? __ldg(reinterpret_cast<const uint2*>(keep_u8 + doff)) : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int idx = tid + NTHR * (4 * b + e), r = idx / GR, gk = idx % GR;
        const uint4 ov = lds128(s0 + static_cast<uint32_t>(r) * (BN * 2 + 16) + static_cast<uint32_t>(gk) * 16u);
        const uint32_t ow[4] = {ov.x, ov.y, ov.z, ov.w};
        const uint32_t zw[4] = {zv[e].x, zv[e].y, zv[e].z, zv[e].w};
        const bool live = (__ldg(mask + (t0 + r) / L) != 0) && (__ldg(mask + (t0 + r) % L) != 0);
        uint32_t yw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint32_t o = ow[i];
          if (keep_u8 != nullptr) {
            const uint32_t kw = ((i < 2) ? kv[e].x : kv[e].y) >> ((i & 1) ? 16u : 0u);
            o = apply_keep_u8_bf16x2(ow[i], kw & 0xffu, kw & 0xff00u, inv_kr);
          }
          yw[i] = add_res ? add_bf16x2(zw[i], o) : o;
        }
        stg128(out + static_cast<size_t>(t0 + r) * D + n0 + 8 * gk,
               live ? make_uint4(yw[0], yw[1], yw[2], yw[3]) : make_uint4(0u, 0u, 0u, 0u));
      }
    }
  }
}

template <int BN, bool CMP, bool EMIT_LN_STATS>
__global__ void __launch_bounds__(256, BN == 64 ? 2 : 1)
tc2_tm_opt_k3w_kernel(const K3wOptParams p) {
  using Cfg = K3wCfg<BN, 4, CMP>;
  using TP = typename Cfg::TP;
  using TG = typename Cfg::TG;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const int ntn = p.D / BN;
  const int mtile = static_cast<int>(blockIdx.x) / ntn;
  const int ntile = static_cast<int>(blockIdx.x) - mtile * ntn;
  const int t0 = mtile * 128, n0 = ntile * BN;

  TP tp;
  TG tg;
  tp.run_fast(s0, p.Hc >> 5, GemmOps{p.x, static_cast<size_t>(p.T), t0, p.T, p.wo, static_cast<size_t>(p.Hc), n0, p.D});
  {
    const uint32_t xs = s0 + TP::SMEM;
    const int nk1 = p.Hc >> 5, tk = threadIdx.x & 127, hf = threadIdx.x >> 7;
    auto elem = [&](int kt, int k) {
      unsigned short b;
      asm volatile("ld.shared.u16 %0, [%1];\n"
                   : "=h"(b)
                   : "r"(s0 + static_cast<uint32_t>(kt) * TP::STAGE + wmmaj<TP::BM>(k, tk >> 3) + (tk & 7) * 2));
      return __uint_as_float(static_cast<uint32_t>(b) << 16);
    };
    float sum = 0.f;
#pragma unroll 1
    for (int kt = 0; kt < nk1; ++kt)
#pragma unroll
      for (int kr = 0; kr < 16; ++kr) sum += elem(kt, 16 * hf + kr);
    sts32(xs + (hf * 128 + tk) * 4, __float_as_uint(sum));
    __syncthreads();
    const float mean = (__uint_as_float(lds32(xs + tk * 4)) + __uint_as_float(lds32(xs + (128 + tk) * 4))) * (1.f / p.Hc);
    float q2 = 0.f;
#pragma unroll 1
    for (int kt = 0; kt < nk1; ++kt)
#pragma unroll
      for (int kr = 0; kr < 16; ++kr) {
        const float a = elem(kt, 16 * hf + kr) - mean;
        q2 = fmaf(a, a, q2);
      }
    if constexpr (CMP) __syncthreads();
    sts32(xs + k3w_sq_off(CMP) + (hf * 128 + tk) * 4, __float_as_uint(q2));
    __syncthreads();
    if (hf == 0) {
      const float rstd = rsqrtf(
          (__uint_as_float(lds32(xs + k3w_sq_off(CMP) + tk * 4)) +
           __uint_as_float(lds32(xs + k3w_sq_off(CMP) + (128 + tk) * 4))) *
              (1.f / p.Hc) +
          p.eps_out);
      if constexpr (CMP) {
        sts32(xs + tk * 4, __float_as_uint(mean));
        sts32(xs + (128 + tk) * 4, __float_as_uint(rstd));
      } else {
        sts64(xs + 2048 + tk * 8, make_uint2(__float_as_uint(mean), __float_as_uint(rstd)));
      }
      if (ntile == 0 && p.stw != nullptr) {
        const int tok = t0 + tk;
        const int i = tok / p.L, j = tok - i * p.L;
        const bool live = (__ldg(p.mask + i) != 0) && (__ldg(p.mask + j) != 0);
        p.stw[tok] = live ? make_float2(mean, rstd) : make_float2(0.f, rsqrtf(p.eps_out));
      }
    }
    __syncthreads();
  }
  tg.run_fast(s0, p.D >> 5, GemmOps{p.z, static_cast<size_t>(p.D), t0, p.T, p.wg, static_cast<size_t>(p.D), n0, p.D});

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  constexpr int MT = TP::MT, NT = 2 * TP::NP, WTN = TP::WTN;
  float ro[MT][2], mro[MT][2], ri[MT][2], mri[MT][2];
  uint32_t live_mask[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int lr = 32 * wm + 16 * mt + g8 + 8 * rh;
      const int tok = t0 + lr;
      const int ri_idx = tok / p.L, rj_idx = tok - ri_idx * p.L;
      const bool live = (__ldg(p.mask + ri_idx) != 0) && (__ldg(p.mask + rj_idx) != 0);
      live_mask[mt][rh] = live ? ~0u : 0u;
      float2 a;
      if constexpr (CMP) {
        a = make_float2(__uint_as_float(lds32(s0 + TP::SMEM + lr * 4)),
                        __uint_as_float(lds32(s0 + TP::SMEM + (128 + lr) * 4)));
      } else {
        const uint2 u = lds64(s0 + TP::SMEM + 2048 + lr * 8);
        a = make_float2(__uint_as_float(u.x), __uint_as_float(u.y));
      }
      const float2 b = live ? __ldg(p.sti + tok) : make_float2(0.f, 0.f);
      ro[mt][rh] = a.y;
      mro[mt][rh] = a.x * a.y;
      ri[mt][rh] = b.y;
      mri[mt][rh] = b.x * b.y;
    }

  uint32_t wp[MT][NT][2], wg[MT][NT][2];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int col = n0 + WTN * wn + 8 * nt + 2 * q;
    const float2 vso = __ldg(reinterpret_cast<const float2*>(p.so + col));
    const float2 veo = __ldg(reinterpret_cast<const float2*>(p.eo + col));
    const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg + col));
    const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg + col));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const uint32_t mm = live_mask[mt][rh];
        const float p0 = round_bf16f(fmaf(ro[mt][rh], tp.acc[mt][nt][2 * rh], fmaf(-mro[mt][rh], vso.x, veo.x)));
        const float p1 = round_bf16f(fmaf(ro[mt][rh], tp.acc[mt][nt][2 * rh + 1], fmaf(-mro[mt][rh], vso.y, veo.y)));
        const float g0 = fmaf(ri[mt][rh], tg.acc[mt][nt][2 * rh], fmaf(-mri[mt][rh], vsg.x, veg.x));
        const float g1 = fmaf(ri[mt][rh], tg.acc[mt][nt][2 * rh + 1], fmaf(-mri[mt][rh], vsg.y, veg.y));
        if (p.ps != nullptr) {
          wp[mt][nt][rh] = pack_bf16(p0, p1) & mm;
          wg[mt][nt][rh] = pack_bf16(g0, g1) & mm;
        }
        stage_word(s0, 32 * wm + 16 * mt + g8 + 8 * rh, (WTN / 2) * wn + 4 * nt + q, BN,
                   pack_bf16(fmaf(p0, tanh_approx(g0), p0), fmaf(p1, tanh_approx(g1), p1)) & mm);
      }
  }
  __syncthreads();
  const float inv_kr = (p.keep_u8 != nullptr && p.kr_ptr != nullptr) ? (1.0f / __ldg(p.kr_ptr)) : 1.0f;
  k3_residual_pass_opt<BN, 256, EMIT_LN_STATS>(
      s0, p.z, p.out, t0, n0, p.D, p.mask, p.L, p.L_orig, tid, p.no_res ? 0 : 1,
      p.keep_u8, inv_kr, p.ln_stats_out, p.eps_in_next);
  auto emit = [&](const uint32_t (&w)[MT][NT][2], bf* dst) {
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          stage_word(s0, 32 * wm + 16 * mt + g8 + 8 * rh, (WTN / 2) * wn + 4 * nt + q, BN, w[mt][nt][rh]);
        }
    __syncthreads();
    tile_store16<128, BN, 256>(s0, dst + static_cast<size_t>(t0) * p.D + n0, p.D);
  };
  if (p.ps != nullptr) {
    emit(wp, p.ps);
    if (p.gs != nullptr) emit(wg, p.gs);
  }
}

// -----------------------------------------------------------------------------
// Fused Backward Kernel A: gate_bwd + dor GEMM + lnout_bwd + dxn_g GEMM!
//   Eliminates dpr[T,128], dor[128,T], s12[T,2], dgo->dcat[:,512:640],
//   dead part_gb/part_o dW partials, AND ln_apply/gs_buf when HAS_GS==false!
//   Tile: BM=64 tokens x all 128 channels, 8 warps (WM=4, WN=2, 256 threads),
//   2 CTAs/SM within 99 KiB (SMEM = 49,664 B for HAS_GS=true; 50,176 B for false).
// -----------------------------------------------------------------------------
struct BwdAParams {
  const bf* dy;
  const bf* ps;
  const bf* gs;       // nullptr when HAS_GS == false
  const bf* z;        // used only when HAS_GS == false
  const bf* wg3;      // used only when HAS_GS == false
  const float* sg;    // used only when HAS_GS == false
  const float* eg;    // used only when HAS_GS == false
  const float2* st_in;// used only when HAS_GS == false
  const float* spx;
  const float* eo2;
  const float2* st_out;
  const bf* wo_t;     // [128, 128] K-major (wo_t[k, n] = wo[n, k])
  const bf* wgo_raw;  // [128, 128] M-major (wgo_raw[n, d])
  const float* go;
  const bf* x;        // [128, T] channel-major
  const uint8_t* mask;
  const uint8_t* keep_u8;
  const float* kr_ptr;
  bf* dt;             // [128, T] channel-major out
  bf* dxn_g;          // [T, 128] token-major out
  int T, L;
};

static constexpr uint32_t kKaSmema = 0u;
static constexpr uint32_t kKaSmemDgo = 16384u;
static constexpr uint32_t kKaSmemW = 32768u;
static constexpr uint32_t kKaSmemS12 = 49152u;
static constexpr int kKaSmemHasGs = 49664;    // 48.5 KiB (2 CTAs/SM in 99 KiB!)
static constexpr int kKaSmemRecompGs = 50176; // 49.0 KiB (2 CTAs/SM in 99 KiB!)

// Helper: compute acc[1][8][4] = A[64, 128] @ B[128, 128]^T (B_MM=false: K-major B; true: M-major B).
template <bool B_MM>
TC2_TM_DEVI void gemm_64x128x128_in_smem(
    uint32_t s_a, uint32_t s_w, const bf* B_ptr,
    int tid, int wm, int wn, int lane, float (&acc)[8][4]) {
  constexpr uint32_t kStage = 8192u;  // [128, 32] or [32, 128] BF16
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

  auto issue_w = [&](int kt, int slot) {
    if (kt < 4) {
      const uint32_t dst = s_w + static_cast<uint32_t>(slot) * kStage;
      if constexpr (!B_MM) {
        // B[n, k], n=0..127, k=kt*32..kt*32+31 (512 granules = 2/thr)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int g = tid + 256 * e, r = g >> 2, c = g & 3;
          cp_async16_nb(dst + wkmaj(r, c), B_ptr + static_cast<size_t>(r) * 128 + kt * 32 + c * 8);
        }
      } else {
        // B[k, n], k=kt*32..kt*32+31, n=0..127 (512 granules = 2/thr)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int g = tid + 256 * e, r = g >> 4, c = g & 15;
          cp_async16_nb(dst + wmmaj<128>(r, c), B_ptr + static_cast<size_t>(kt * 32 + r) * 128 + c * 8);
        }
      }
    }
    cp_async_commit();
  };

  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t aoff[2], boff[4][2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    aoff[kk] = wkmaj(16 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      if constexpr (!B_MM) {
        boff[np][kk] = wkmaj(64 * wn + 16 * np + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
      } else {
        boff[np][kk] = wmmaj<128>(kk * 16 + r8 + (mi & 1) * 8, 8 * wn + 2 * np + (mi >> 1));
      }
    }
  }

  issue_w(0, 0);
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    cp_async_wait<0>();
    __syncthreads();
    issue_w(kt + 1, (kt + 1) & 1);
    const uint32_t sa = s_a + static_cast<uint32_t>(kt) * 4096u;
    const uint32_t sw = s_w + static_cast<uint32_t>(kt & 1) * kStage;
    uint32_t af[2][4];
    ldsm_x4(af[0], sa + aoff[0]);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      if (kk == 0) ldsm_x4(af[1], sa + aoff[1]);
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bfrag[4];
        if constexpr (!B_MM) ldsm_x4(bfrag, sw + boff[np][kk]);
        else ldsm_x4_t(bfrag, sw + boff[np][kk]);
        mma16816(acc[2 * np], af[kk], bfrag[0], bfrag[1]);
        mma16816(acc[2 * np + 1], af[kk], bfrag[2], bfrag[3]);
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();
}

template <bool HAS_GS>
__global__ void __launch_bounds__(256, 2)
tc2_tm_opt_gate_dor_lnout_bwd_kernel(const BwdAParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const uint32_t s_a = s0 + kKaSmema;
  const uint32_t s_dgo = s0 + kKaSmemDgo;
  const uint32_t s_w = s0 + kKaSmemW;
  const uint32_t s_s12 = s0 + kKaSmemS12;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int t0 = static_cast<int>(blockIdx.x) * 64;
  const float inv_kr = (p.keep_u8 != nullptr && p.kr_ptr != nullptr) ? (1.0f / __ldg(p.kr_ptr)) : 1.0f;

  // Step 1: Compute dpr -> s_a, dgo -> s_dgo, and s12 -> s_s12 (zero dead dW partials!).
  if constexpr (HAS_GS) {
    // 16 threads/row (1 uint4 = 8 BF16 each), 16 rows/pass x 4 passes = 64 rows.
    const int r_in = tid >> 4;
    const int g = tid & 15;
    const int kt = g >> 2, c = g & 3;
    float sp[8], ep[8];
    {
      const float4 s0v = __ldg(reinterpret_cast<const float4*>(p.spx + g * 8));
      const float4 s1v = __ldg(reinterpret_cast<const float4*>(p.spx + g * 8 + 4));
      const float4 e0v = __ldg(reinterpret_cast<const float4*>(p.eo2 + g * 8));
      const float4 e1v = __ldg(reinterpret_cast<const float4*>(p.eo2 + g * 8 + 4));
      sp[0] = s0v.x; sp[1] = s0v.y; sp[2] = s0v.z; sp[3] = s0v.w;
      sp[4] = s1v.x; sp[5] = s1v.y; sp[6] = s1v.z; sp[7] = s1v.w;
      ep[0] = e0v.x; ep[1] = e0v.y; ep[2] = e0v.z; ep[3] = e0v.w;
      ep[4] = e1v.x; ep[5] = e1v.y; ep[6] = e1v.z; ep[7] = e1v.w;
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 16 + r_in;
      const int row = t0 + r;
      const int ri = row / p.L, rj = row - ri * p.L;
      const bool active = (__ldg(p.mask + ri) != 0) && (__ldg(p.mask + rj) != 0);
      uint32_t dpr_w[4] = {0u, 0u, 0u, 0u};
      uint32_t dgo_w[4] = {0u, 0u, 0u, 0u};
      float s1 = 0.f, s2 = 0.f;
      if (active) {
        const size_t e = static_cast<size_t>(row) * 16 + g;
        const uint4 vy = __ldg(reinterpret_cast<const uint4*>(p.dy) + e);
        const uint4 vp = __ldg(reinterpret_cast<const uint4*>(p.ps) + e);
        const uint4 vg = __ldg(reinterpret_cast<const uint4*>(p.gs) + e);
        const uint2 kv = (p.keep_u8 != nullptr)
                             ? __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(rj) * 128 + g * 8))
                             : make_uint2(0x01010101u, 0x01010101u);
        const float2 so = __ldg(p.st_out + row);
        const uint32_t yw[4] = {vy.x, vy.y, vy.z, vy.w};
        const uint32_t pw[4] = {vp.x, vp.y, vp.z, vp.w};
        const uint32_t gw[4] = {vg.x, vg.y, vg.z, vg.w};
        const uint32_t kw[2] = {kv.x, kv.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float fy0 = bf16lo(yw[j]), fy1 = bf16hi(yw[j]);
          const float fp0 = bf16lo(pw[j]), fp1 = bf16hi(pw[j]);
          const float fg0 = bf16lo(gw[j]), fg1 = bf16hi(gw[j]);
          const uint32_t kbyte0 = (kw[j >> 1] >> (8 * ((j & 1) * 2))) & 0xffu;
          const uint32_t kbyte1 = (kw[j >> 1] >> (8 * ((j & 1) * 2 + 1))) & 0xffu;
          const float fd0 = (p.keep_u8 != nullptr) ? (kbyte0 ? inv_kr : 0.f) : 1.f;
          const float fd1 = (p.keep_u8 != nullptr) ? (kbyte1 ? inv_kr : 0.f) : 1.f;
          const float fyd0 = (fd0 != 0.f) ? round_bf16f(fy0 * fd0) : 0.f;
          const float fyd1 = (fd1 != 0.f) ? round_bf16f(fy1 * fd1) : 0.f;
          const float sv0 = fmaf(0.5f, tanh_approx(fg0), 0.5f);
          const float sv1 = fmaf(0.5f, tanh_approx(fg1), 0.5f);
          const float pv0 = 2.f * fp0, pv1 = 2.f * fp1;
          const float dp0 = fyd0 * sv0, dp1 = fyd1 * sv1;
          dpr_w[j] = pack_bf16(dp0 * so.y, dp1 * so.y);
          dgo_w[j] = pack_bf16(fyd0 * pv0 * sv0 * (1.f - sv0), fyd1 * pv1 * sv1 * (1.f - sv1));
          s1 = fmaf(dp0, sp[2 * j], fmaf(dp1, sp[2 * j + 1], s1));
          s2 = fmaf(dp0, pv0 - ep[2 * j], fmaf(dp1, pv1 - ep[2 * j + 1], s2));
        }
      }
      const uint32_t dst_off = static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c);
      sts128(s_a + dst_off, make_uint4(dpr_w[0], dpr_w[1], dpr_w[2], dpr_w[3]));
      sts128(s_dgo + dst_off, make_uint4(dgo_w[0], dgo_w[1], dgo_w[2], dgo_w[3]));
      s1 = half_warp_sum(s1);
      s2 = half_warp_sum(s2);
      if (g == 0) sts64(s_s12 + static_cast<uint32_t>(r) * 8u, make_uint2(__float_as_uint(s1), __float_as_uint(s2)));
    }
    __syncthreads();
  } else {
    // Recompute gs = r_i * (z @ wg3^T) - r_i * mu_i * sg + eg in registers (zero gs_buf / ln_apply!).
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15;
      const int kt = g >> 2, c = g & 3;
      const int row = t0 + r;
      const int ri = row / p.L, rj = row - ri * p.L;
      const bool live = (__ldg(p.mask + ri) != 0) && (__ldg(p.mask + rj) != 0);
      const bf* src = p.z + static_cast<size_t>(row) * 128 + g * 8;
      cp_async16(s_a + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c), src, live ? 16u : 0u);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    float gacc[8][4];
    gemm_64x128x128_in_smem<false>(s_a, s_w, p.wg3, tid, wm, wn, lane, gacc);

    // Every warp has finished reading z from s_a; overwrite s_a with dpr, s_dgo with dgo, s_s12 with partial sums.
    float rs_i[2], mr_i[2], ro[2];
    bool act[2];
    int trow_v[2], rj_v[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      trow_v[rh] = 16 * wm + g8 + 8 * rh;
      const int row = t0 + trow_v[rh];
      const int ri = row / p.L;
      rj_v[rh] = row - ri * p.L;
      act[rh] = (__ldg(p.mask + ri) != 0) && (__ldg(p.mask + rj_v[rh]) != 0);
      const float2 si = act[rh] ? __ldg(p.st_in + row) : make_float2(0.f, 0.f);
      const float2 so = act[rh] ? __ldg(p.st_out + row) : make_float2(0.f, 0.f);
      rs_i[rh] = si.y;
      mr_i[rh] = si.x * si.y;
      ro[rh] = so.y;
    }
    float s1_acc[2] = {0.f, 0.f}, s2_acc[2] = {0.f, 0.f};
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q;
      const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg + col));
      const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg + col));
      const float2 vspx = __ldg(reinterpret_cast<const float2*>(p.spx + col));
      const float2 veo2 = __ldg(reinterpret_cast<const float2*>(p.eo2 + col));
      const int kt = col >> 5, c = (col >> 3) & 3;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int row = t0 + trow_v[rh];
        uint32_t dpr_p = 0u, dgo_p = 0u;
        if (act[rh]) {
          const uint32_t yw = __ldg(reinterpret_cast<const uint32_t*>(p.dy + static_cast<size_t>(row) * 128 + col));
          const uint32_t pw = __ldg(reinterpret_cast<const uint32_t*>(p.ps + static_cast<size_t>(row) * 128 + col));
          uint32_t k0 = 1u, k1 = 1u;
          if (p.keep_u8 != nullptr) {
            const uint16_t k2 = __ldg(reinterpret_cast<const uint16_t*>(p.keep_u8 + static_cast<size_t>(rj_v[rh]) * 128 + col));
            k0 = k2 & 0xffu;
            k1 = (k2 >> 8) & 0xffu;
          }
          const float fd0 = (p.keep_u8 != nullptr) ? (k0 ? inv_kr : 0.f) : 1.f;
          const float fd1 = (p.keep_u8 != nullptr) ? (k1 ? inv_kr : 0.f) : 1.f;
          const float fyd0 = (fd0 != 0.f) ? round_bf16f(bf16lo(yw) * fd0) : 0.f;
          const float fyd1 = (fd1 != 0.f) ? round_bf16f(bf16hi(yw) * fd1) : 0.f;
          const float fg0 = round_bf16f(fmaf(rs_i[rh], gacc[nt][2 * rh], fmaf(-mr_i[rh], vsg.x, veg.x)));
          const float fg1 = round_bf16f(fmaf(rs_i[rh], gacc[nt][2 * rh + 1], fmaf(-mr_i[rh], vsg.y, veg.y)));
          const float sv0 = fmaf(0.5f, tanh_approx(fg0), 0.5f);
          const float sv1 = fmaf(0.5f, tanh_approx(fg1), 0.5f);
          const float pv0 = 2.f * bf16lo(pw), pv1 = 2.f * bf16hi(pw);
          const float dp0 = fyd0 * sv0, dp1 = fyd1 * sv1;
          dpr_p = pack_bf16(dp0 * ro[rh], dp1 * ro[rh]);
          dgo_p = pack_bf16(fyd0 * pv0 * sv0 * (1.f - sv0), fyd1 * pv1 * sv1 * (1.f - sv1));
          s1_acc[rh] = fmaf(dp0, vspx.x, fmaf(dp1, vspx.y, s1_acc[rh]));
          s2_acc[rh] = fmaf(dp0, pv0 - veo2.x, fmaf(dp1, pv1 - veo2.y, s2_acc[rh]));
        }
        const uint32_t off = static_cast<uint32_t>(kt) * 4096u + wkmaj(trow_v[rh], c) + static_cast<uint32_t>(q) * 4u;
        sts32(s_a + off, dpr_p);
        sts32(s_dgo + off, dgo_p);
      }
    }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const float q1 = quad_sum(s1_acc[rh]);
      const float q2 = quad_sum(s2_acc[rh]);
      if (q == 0) {
        sts64(s_s12 + static_cast<uint32_t>(trow_v[rh] * 2 + wn) * 8u,
              make_uint2(__float_as_uint(q1), __float_as_uint(q2)));
      }
    }
    __syncthreads();
  }

  // Step 2: dor[64, 128] = dpr[64, 128] @ wo_t[128, 128]^T (wo_t is K-major [k, n]!).
  float acc[8][4];
  gemm_64x128x128_in_smem<false>(s_a, s_w, p.wo_t, tid, wm, wn, lane, acc);

  // Stage dor transposed into s_a as channel-major [128_ch, 64_tok] via swz64 (16 KiB!).
  // s_a is dead after gemm_64x128x128_in_smem.
  {
    const uint32_t sw_base = s_a;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = 64 * wn + 8 * nt + 2 * q;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int r = 16 * wm + g8 + 8 * rh;
        const int g = r >> 3, in_g = r & 7;
        const uint32_t pk = pack_bf16(acc[nt][2 * rh], acc[nt][2 * rh + 1]);
        const uint16_t lo = static_cast<uint16_t>(pk & 0xffffu);
        const uint16_t hi = static_cast<uint16_t>(pk >> 16);
        asm volatile("st.shared.u16 [%0], %1;\n"
                     ::"r"(sw_base + swz64(c0, g) + in_g * 2), "h"(lo) : "memory");
        asm volatile("st.shared.u16 [%0], %1;\n"
                     ::"r"(sw_base + swz64(c0 + 1, g) + in_g * 2), "h"(hi) : "memory");
      }
    }
    __syncthreads();
  }

  // Step 3: lnout_bwd -> dt[128, T] channel-major (8 thr/row x 16B = 128B contiguous cacheline!).
  {
    const int r_in = tid >> 3;   // 0..31 channels per pass
    const int g = tid & 7;       // 0..7 -> 8 tokens each = 64 tokens = 128 B
    float mu[8], a1[8], a2r[8];
    uint8_t live_tok[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = g * 8 + e;
      const int tok = t0 + r;
      const bool live = (__ldg(p.mask + tok / p.L) != 0) && (__ldg(p.mask + tok % p.L) != 0);
      live_tok[e] = live ? 1u : 0u;
      if (live) {
        const float2 so = __ldg(p.st_out + tok);
        float s1, s2;
        if constexpr (HAS_GS) {
          const uint2 u = lds64(s_s12 + static_cast<uint32_t>(r) * 8u);
          s1 = __uint_as_float(u.x);
          s2 = __uint_as_float(u.y);
        } else {
          const uint2 u0 = lds64(s_s12 + static_cast<uint32_t>(r * 2) * 8u);
          const uint2 u1 = lds64(s_s12 + static_cast<uint32_t>(r * 2 + 1) * 8u);
          s1 = __uint_as_float(u0.x) + __uint_as_float(u1.x);
          s2 = __uint_as_float(u0.y) + __uint_as_float(u1.y);
        }
        mu[e] = so.x;
        a1[e] = so.y * s1 * (1.f / 128.f);
        a2r[e] = so.y * so.y * s2 * (1.f / 128.f);
      } else {
        mu[e] = 0.f;
        a1[e] = 0.f;
        a2r[e] = 0.f;
      }
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int ch = it * 32 + r_in;
      const float gc = __ldg(p.go + ch);
      const size_t goff = static_cast<size_t>(ch) * p.T + t0 + g * 8;
      const uint4 dv_u = lds128(s_a + swz64(ch, g));
      const uint4 xv_u = __ldg(reinterpret_cast<const uint4*>(p.x + goff));
      const uint32_t dw[4] = {dv_u.x, dv_u.y, dv_u.z, dv_u.w};
      const uint32_t xw[4] = {xv_u.x, xv_u.y, xv_u.z, xv_u.w};
      uint32_t ow[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float o0 = live_tok[2 * e]
                             ? (gc * bf16lo(dw[e]) - a1[2 * e] - (bf16lo(xw[e]) - mu[2 * e]) * a2r[2 * e])
                             : 0.f;
        const float o1 = live_tok[2 * e + 1]
                             ? (gc * bf16hi(dw[e]) - a1[2 * e + 1] - (bf16hi(xw[e]) - mu[2 * e + 1]) * a2r[2 * e + 1])
                             : 0.f;
        ow[e] = pack_bf16(o0, o1);
      }
      stg128(p.dt + goff, make_uint4(ow[0], ow[1], ow[2], ow[3]));
    }
    __syncthreads();
  }

  // Step 4: dxn_g[64, 128] = dgo[64, 128] @ wgo_raw[128, 128] (wgo_raw is M-major [n, d]!).
  gemm_64x128x128_in_smem<true>(s_dgo, s_w, p.wgo_raw, tid, wm, wn, lane, acc);

  // Stage dxn_g into s_a (swz128) and write coalesced stg128 (zeroing dead rows!).
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c2 = (64 * wn + 8 * nt + 2 * q) >> 1;  // 0..63 bf16x2 pair col
    const int g = c2 >> 2, w_in_g = c2 & 3;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int r = 16 * wm + g8 + 8 * rh;
      sts32(s_a + swz128(r, g) + static_cast<uint32_t>(w_in_g) * 4u,
            pack_bf16(acc[nt][2 * rh], acc[nt][2 * rh + 1]));
    }
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15;
    const int row = t0 + r;
    const bool live = (__ldg(p.mask + row / p.L) != 0) && (__ldg(p.mask + row % p.L) != 0);
    stg128(p.dxn_g + static_cast<size_t>(row) * 128 + g * 8,
           live ? lds128(s_a + swz128(r, g)) : make_uint4(0u, 0u, 0u, 0u));
  }
}

// -----------------------------------------------------------------------------
// Fused Backward Kernel B: k1wb + dxn GEMM (eliminates dcat[T,640] & dxn!)
//   + lnin_bwd + residual + optional ADD_DZ (strict dead-zeroing!)
//   Tile: BM=64 tokens x all 128 channels, 8 warps (WM=4, WN=2, 256 threads),
//   SMEM = 49,152 B (48.0 KiB -> 2 CTAs/SM on sm_86/89/120a, 3 on sm_80!).
// -----------------------------------------------------------------------------
struct BwdBParams {
  const bf* z;
  const bf* dplanes;   // [256, T] channel-major
  const bf* dxn_g;     // [T, 128] token-major
  const bf* w1;        // [512, 128] folded K-major
  const float* vs;     // [512]
  const float* vb;     // [512]
  const bf* wdx;       // [512, 128] unscaled M-major ([r, d])
  const float2* st_in; // [T]
  const float* gi;     // [128]
  const bf* dy;        // [T, 128] (may be ignored when add_res==0)
  const uint8_t* mask; // [L]
  bf* dz_in;           // [T, 128] out (read-modify-write when ADD_DZ==true)
  int T, L, add_res;
};

static constexpr uint32_t kKbSmemZ = 0u;        // 16 KiB
static constexpr uint32_t kKbSmemDpre = 16384u; // 16 KiB (also hosts da[64, 64] = 8 KiB)
static constexpr uint32_t kKbSmemW = 32768u;    // 16 KiB (2-stage 8 KiB ring; dead -> ab_part 1 KiB!)
static constexpr int kKbSmemBytes = 49152;      // 48.0 KiB (2 CTAs/SM in 99 KiB!)

template <bool ADD_DZ, bool PRESERVE_FP32_RES>
#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID != 120)
__global__ void __launch_bounds__(256, 1)
#else
__global__ void __launch_bounds__(256, 2)
#endif
tc2_tm_opt_k1wb_dxn_lnin_bwd_kernel(const BwdBParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const uint32_t s_z = s0 + kKbSmemZ;
  const uint32_t s_dpre = s0 + kKbSmemDpre;
  const uint32_t s_w = s0 + kKbSmemW;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int t0 = static_cast<int>(blockIdx.x) * 64;

  auto issue_w1_blk = [&](int b, int kt, int slot) {
    if (kt < 4) {
      const bf* w1_blk = p.w1 + static_cast<size_t>(b * 128) * 128;
      const uint32_t dst = s_w + static_cast<uint32_t>(slot) * 8192u;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;
        cp_async16_nb(dst + wkmaj(r, c), w1_blk + static_cast<size_t>(r) * 128 + kt * 32 + c * 8);
      }
    }
    cp_async_commit();
  };

  auto issue_wdx_blk = [&](int b, int kt, int slot) {
    if (kt < 4) {
      const bf* wdx_blk = p.wdx + static_cast<size_t>(b * 128) * 128;
      const uint32_t dst = s_w + static_cast<uint32_t>(slot) * 8192u;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int idx = tid + 256 * e, r = idx >> 4, c = idx & 15;
        cp_async16_nb(dst + wmmaj<128>(r, c), wdx_blk + static_cast<size_t>(kt * 32 + r) * 128 + c * 8);
      }
    }
    cp_async_commit();
  };

  // 1) Overlap z[64,128] -> s_z, dxn_g[64,128] -> s_dpre, and w1_blk0(0) -> s_w[0]
  //    all at kernel start (zero-filled on dead rows for NaN safety!).
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15;
    const int kt = g >> 2, c = g & 3;
    const int row = t0 + r;
    const bool live = (__ldg(p.mask + row / p.L) != 0) && (__ldg(p.mask + row % p.L) != 0);
    const size_t goff = static_cast<size_t>(row) * 128 + g * 8;
    cp_async16(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c), p.z + goff, live ? 16u : 0u);
    cp_async16(s_dpre + swz128(r, g), p.dxn_g + goff, live ? 16u : 0u);
  }
  issue_w1_blk(0, 0, 0);

  // Preload token LN stats & masks while z, dxn_g, w1(0) stream in!
  float rs[2], mr[2], mu_i[2];
  uint8_t mk[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int trow = 16 * wm + g8 + 8 * rh;
    const int tok = t0 + trow;
    const bool live = (__ldg(p.mask + tok / p.L) != 0) && (__ldg(p.mask + tok % p.L) != 0);
    mk[rh] = live ? 1u : 0u;
    const float2 s = live ? __ldg(p.st_in + tok) : make_float2(0.f, 0.f);
    mu_i[rh] = s.x;
    rs[rh] = s.y;
    mr[rh] = s.x * s.y;
  }

  cp_async_wait<0>();
  __syncthreads();

  // Initialize persistent FP32 dxn_acc[8][4] directly from dxn_g in s_dpre!
  // Eliminates dxn_g reads from Step 3 completely with zero extra regs/SMEM.
  float dxn_acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int col = 64 * wn + 8 * nt + 2 * q;
    const int c2 = col >> 1;
    const int g = c2 >> 2, wg_i = c2 & 3;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int trow = 16 * wm + g8 + 8 * rh;
      const uint32_t gw = lds32(s_dpre + swz128(trow, g) + static_cast<uint32_t>(wg_i) * 4u);
      dxn_acc[nt][2 * rh] = bf16lo(gw);
      dxn_acc[nt][2 * rh + 1] = bf16hi(gw);
    }
  }
  __syncthreads();  // all warps done reading dxn_g from s_dpre before da(0)

  // Compact fragment offsets (saves live regs).
  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t aoff[2], boff_w1[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    aoff[kk] = wkmaj(16 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
    boff_w1[kk] = wkmaj(64 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
  }

  // 2) Loop over 4 chunks of 64 plane channels (= 128 packed rows of w1 & wdx).
  //    Deep cross-phase prefetching:
  //      - w1(blk=0, kt=0) already ready in s_w[0]; for blk>0 prefetched during prev wdx kt=3!
  //      - da(blk) streams into s_dpre during w1 kt=0 (retired by kt=1 wait<0>() + sync!).
  //      - wdx(blk, kt=0) prefetched into s_w[0] during w1 kt=3, overlapping 2b tanh/sigmoid!
#pragma unroll 1
  for (int blk = 0; blk < 4; ++blk) {
    float gp[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) gp[nt][0] = gp[nt][1] = gp[nt][2] = gp[nt][3] = 0.f;

    const bf* da_base = p.dplanes + static_cast<size_t>(blk * 64) * p.T + t0;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, ch = idx >> 3, g = idx & 7;
      cp_async16_nb(s_dpre + swz64(ch, g), da_base + static_cast<size_t>(ch) * p.T + g * 8);
    }
    cp_async_commit();

#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      if (kt == 0) cp_async_wait<1>();  // retires prev w1(0) if blk>0; keeps da(blk) in flight
      else cp_async_wait<0>();          // kt=1 retires da(blk) + w1(1); kt=2,3 retire w1(kt)
      __syncthreads();
      if (kt < 3) issue_w1_blk(blk, kt + 1, (kt + 1) & 1);
      else issue_wdx_blk(blk, 0, 0);    // prefetch wdx(0) into dead s_w[0] while 2b runs!
      const uint32_t sa = s_z + static_cast<uint32_t>(kt) * 4096u;
      const uint32_t sw = s_w + static_cast<uint32_t>(kt & 1) * 8192u;
      uint32_t af[2][4];
      ldsm_x4(af[0], sa + aoff[0]);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 0) ldsm_x4(af[1], sa + aoff[1]);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bfrag[4];
          ldsm_x4(bfrag, sw + boff_w1[kk] + static_cast<uint32_t>(np) * 1024u);
          mma16816(gp[2 * np], af[kk], bfrag[0], bfrag[1]);
          mma16816(gp[2 * np + 1], af[kk], bfrag[2], bfrag[3]);
        }
      }
    }
    // da(blk) is already retired & synced by kt==1 wait<0>() + __syncthreads().

    // 2b) Compute dg, dp from gp & s_dpre(da) while wdx(blk, 0) lands in s_w[0].
    uint32_t wdg[4][2], wdp[4][2];
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int R = blk * 128 + 64 * wn + 16 * np + 2 * q;
      const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs + R));
      const float2 sp = __ldg(reinterpret_cast<const float2*>(p.vs + R + 8));
      const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb + R));
      const float2 bp = __ldg(reinterpret_cast<const float2*>(p.vb + R + 8));
      const int ch = 32 * wn + 8 * np + 2 * q;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int trow = 16 * wm + g8 + 8 * rh;
        float dg[2] = {0.f, 0.f}, dp[2] = {0.f, 0.f};
        if (mk[rh] != 0u) {
          const int da_g = trow >> 3, da_in = trow & 7;
#pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            const float ag = gp[2 * np][2 * rh + cc];
            const float ap = gp[2 * np + 1][2 * rh + cc];
            const float g_val = fmaf(rs[rh], ag, fmaf(-mr[rh], cc ? sg.y : sg.x, cc ? bg.y : bg.x));
            const float p_val = fmaf(rs[rh], ap, fmaf(-mr[rh], cc ? sp.y : sp.x, cc ? bp.y : bp.x));
            const float s = fmaf(0.5f, tanh_approx(g_val), 0.5f);
            unsigned short bits;
            asm volatile("ld.shared.u16 %0, [%1];\n"
                         : "=h"(bits)
                         : "r"(s_dpre + swz64(ch + cc, da_g) + static_cast<uint32_t>(da_in) * 2u));
            const float dav = __uint_as_float(static_cast<uint32_t>(bits) << 16);
            dp[cc] = dav * s;
            dg[cc] = dav * (2.f * p_val) * s * (1.f - s);
          }
        }
        wdg[np][rh] = pack_bf16(dg[0], dg[1]);
        wdp[np][rh] = pack_bf16(dp[0], dp[1]);
      }
    }
    __syncthreads();  // all warps finished reading s_dpre(da)

    // Write dpre_blk [64, 128] into s_dpre in K-major wkmaj (4 k-tiles of 4 KiB).
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int kt = 2 * wn + (np >> 1);
      const int c_g = (np & 1) * 2;
      const uint32_t kbase = s_dpre + static_cast<uint32_t>(kt) * 4096u;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int trow = 16 * wm + g8 + 8 * rh;
        sts32(kbase + wkmaj(trow, c_g) + static_cast<uint32_t>(q) * 4u, wdg[np][rh]);
        sts32(kbase + wkmaj(trow, c_g + 1) + static_cast<uint32_t>(q) * 4u, wdp[np][rh]);
      }
    }

    // 2c) Accumulate dxn_acc += dpre_blk[64, 128] @ wdx_blk[128, 128] (M-major B!).
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      cp_async_wait<0>();
      __syncthreads();  // kt=0 syncs both wdx(0) and s_dpre(dpre_blk)
      if (kt < 3) issue_wdx_blk(blk, kt + 1, (kt + 1) & 1);
      else if (blk < 3) issue_w1_blk(blk + 1, 0, 0);  // prefetch next blk w1(0) into dead s_w[0]!
      const uint32_t sa = s_dpre + static_cast<uint32_t>(kt) * 4096u;
      const uint32_t sw = s_w + static_cast<uint32_t>(kt & 1) * 8192u;
      uint32_t af[2][4];
      ldsm_x4(af[0], sa + aoff[0]);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 0) ldsm_x4(af[1], sa + aoff[1]);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bfrag[4];
          const uint32_t bo_t = wmmaj<128>(kk * 16 + r8 + (mi & 1) * 8, 8 * wn + 2 * np + (mi >> 1));
          ldsm_x4_t(bfrag, sw + bo_t);
          mma16816(dxn_acc[2 * np], af[kk], bfrag[0], bfrag[1]);
          mma16816(dxn_acc[2 * np + 1], af[kk], bfrag[2], bfrag[3]);
        }
      }
    }
    __syncthreads();  // all warps finished reading s_dpre(dpre_blk)
  }

  // 3) Overlap coalesced dy[64, 128] cp.async -> s_dpre with Pass 1 (ab_part reduction)!
  //    dxn_g is already folded into dxn_acc. Zero extra SMEM, zero uncoalesced uint32_t loads!
  if (p.add_res) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15;
      const int row = t0 + r;
      const bool live = (__ldg(p.mask + row / p.L) != 0) && (__ldg(p.mask + row % p.L) != 0);
      cp_async16(s_dpre + swz128(r, g), p.dy + static_cast<size_t>(row) * 128 + g * 8, live ? 16u : 0u);
    }
    cp_async_commit();
  }

  // Reuse dead s_w[0..1024) for ab_part[64][2] float2 partial sums across wn=0,1.
  float2* ab_part = reinterpret_cast<float2*>(smem + kKbSmemW);
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int trow = 16 * wm + g8 + 8 * rh;
    float a_sum = 0.f, b_sum = 0.f;
    if (mk[rh] != 0u) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = 64 * wn + 8 * nt + 2 * q;
        const int kt = col >> 5, c = (col >> 3) & 3;
        const uint32_t zw = lds32(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(trow, c) + static_cast<uint32_t>(q) * 4u);
        const float2 giv = __ldg(reinterpret_cast<const float2*>(p.gi + col));
        const float xh0 = (bf16lo(zw) - mu_i[rh]) * rs[rh];
        const float xh1 = (bf16hi(zw) - mu_i[rh]) * rs[rh];
        const float gd0 = giv.x * dxn_acc[nt][2 * rh];
        const float gd1 = giv.y * dxn_acc[nt][2 * rh + 1];
        a_sum += gd0 + gd1;
        b_sum = fmaf(gd0, xh0, fmaf(gd1, xh1, b_sum));
      }
    }
    const float qa = quad_sum(a_sum);
    const float qb = quad_sum(b_sum);
    if (q == 0) ab_part[trow * 2 + wn] = make_float2(qa, qb);
  }
  if (p.add_res) cp_async_wait<0>();
  __syncthreads();  // both ab_part and dy (in s_dpre) are visible!

  // Pass 2: compute final dx, read dy from s_dpre and overwrite out_w in-place (disjoint per thread!).
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int trow = 16 * wm + g8 + 8 * rh;
    const int tok = t0 + trow;
    float a = 0.f, b = 0.f;
    if (mk[rh] != 0u) {
      const float2 p0 = ab_part[trow * 2];
      const float2 p1 = ab_part[trow * 2 + 1];
      a = (p0.x + p1.x) * (1.f / 128.f);
      b = (p0.y + p1.y) * (1.f / 128.f);
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q;
      const int c2 = col >> 1;
      const uint32_t dpre_addr = s_dpre + swz128(trow, c2 >> 2) + static_cast<uint32_t>(c2 & 3) * 4u;
      uint32_t out_w = 0u;
      if (mk[rh] != 0u) {
        const int kt = col >> 5, c = (col >> 3) & 3;
        const uint32_t zw = lds32(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(trow, c) + static_cast<uint32_t>(q) * 4u);
        const float2 giv = __ldg(reinterpret_cast<const float2*>(p.gi + col));
        const float xh0 = (bf16lo(zw) - mu_i[rh]) * rs[rh];
        const float xh1 = (bf16hi(zw) - mu_i[rh]) * rs[rh];
        const float dxln0 = rs[rh] * (giv.x * dxn_acc[nt][2 * rh] - a - xh0 * b);
        const float dxln1 = rs[rh] * (giv.y * dxn_acc[nt][2 * rh + 1] - a - xh1 * b);
        if constexpr (PRESERVE_FP32_RES) {
          float f0 = dxln0, f1 = dxln1;
          if (p.add_res) {
            const uint32_t yw = lds32(dpre_addr);
            f0 += bf16lo(yw);
            f1 += bf16hi(yw);
          }
          out_w = pack_bf16(f0, f1);
          if constexpr (ADD_DZ) {
            const uint32_t pv = __ldg(reinterpret_cast<const uint32_t*>(p.dz_in + static_cast<size_t>(tok) * 128 + col));
            out_w = add_bf16x2(pv, out_w);
          }
        } else {
          out_w = pack_bf16(dxln0, dxln1);
          if (p.add_res) {
            const uint32_t yw = lds32(dpre_addr);
            out_w = add_bf16x2(yw, out_w);
          }
          if constexpr (ADD_DZ) {
            const uint32_t pv = __ldg(reinterpret_cast<const uint32_t*>(p.dz_in + static_cast<size_t>(tok) * 128 + col));
            out_w = add_bf16x2(pv, out_w);
          }
        }
      }
      sts32(dpre_addr, out_w);
    }
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15;
    const int row = t0 + r;
    const bool live = (__ldg(p.mask + row / p.L) != 0) && (__ldg(p.mask + row % p.L) != 0);
    stg128(p.dz_in + static_cast<size_t>(row) * 128 + g * 8,
           live ? lds128(s_dpre + swz128(r, g)) : make_uint4(0u, 0u, 0u, 0u));
  }
}

// -----------------------------------------------------------------------------
// Padding/unpadding utilities (used only when L % 16 != 0, e.g., L=200 -> Lp=208)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
tc2_tm_opt_pad_pair_kernel(const bf* __restrict__ src, bf* __restrict__ dst, int L, int Lp) {
  const size_t total = static_cast<size_t>(Lp) * Lp;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * 256) {
    const int i = static_cast<int>(idx / Lp);
    const int j = static_cast<int>(idx - static_cast<size_t>(i) * Lp);
    uint4* dp = reinterpret_cast<uint4*>(dst + idx * 128);
    if (i < L && j < L) {
      const uint4* sp = reinterpret_cast<const uint4*>(src + (static_cast<size_t>(i) * L + j) * 128);
#pragma unroll
      for (int c = 0; c < 16; ++c) dp[c] = sp[c];
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int c = 0; c < 16; ++c) dp[c] = z;
    }
  }
}

template <bool ADD_DZ>
__global__ void __launch_bounds__(256)
tc2_tm_opt_unpad_pair_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, const uint8_t* __restrict__ mask,
    int L, int Lp) {
  const size_t total = static_cast<size_t>(L) * L;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * 256) {
    const int i = static_cast<int>(idx / L);
    const int j = static_cast<int>(idx - static_cast<size_t>(i) * L);
    uint4* dp = reinterpret_cast<uint4*>(dst + idx * 128);
    const bool live = !mask || (__ldg(mask + i) != 0 && __ldg(mask + j) != 0);
    if (!live) {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int c = 0; c < 16; ++c) dp[c] = z;
    } else {
      const uint4* sp = reinterpret_cast<const uint4*>(src + (static_cast<size_t>(i) * Lp + j) * 128);
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        if constexpr (ADD_DZ) {
          const uint4 a = dp[c];
          const uint4 b = sp[c];
          dp[c] = make_uint4(add_bf16x2(a.x, b.x), add_bf16x2(a.y, b.y),
                             add_bf16x2(a.z, b.z), add_bf16x2(a.w, b.w));
        } else {
          dp[c] = sp[c];
        }
      }
    }
  }
}

__global__ void tc2_tm_opt_pad_mask_keep_kernel(
    const uint8_t* __restrict__ mask_in, uint8_t* __restrict__ mask_out,
    const uint8_t* __restrict__ keep_in, uint8_t* __restrict__ keep_out,
    int L, int Lp) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < Lp) {
    mask_out[i] = (i < L && mask_in) ? mask_in[i] : 0u;
    if (keep_out) {
      for (int c = 0; c < 128; ++c) {
        keep_out[static_cast<size_t>(i) * 128 + c] =
            (i < L && keep_in) ? keep_in[static_cast<size_t>(i) * 128 + c] : 0u;
      }
    }
  }
}

__global__ void __launch_bounds__(256)
tc2_tm_opt_pad_stats_kernel(
    const float2* __restrict__ src, float2* __restrict__ dst, int L, int Lp, float dead_rstd) {
  const size_t total = static_cast<size_t>(Lp) * Lp;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * 256) {
    const int i = static_cast<int>(idx / Lp);
    const int j = static_cast<int>(idx - static_cast<size_t>(i) * Lp);
    dst[idx] = (i < L && j < L) ? src[static_cast<size_t>(i) * L + j] : make_float2(0.f, dead_rstd);
  }
}

}  // namespace tc2_tm_opt
