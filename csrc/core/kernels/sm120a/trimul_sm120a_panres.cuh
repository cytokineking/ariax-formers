// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
// Wave 4-2 Blackwell sm_120a (and sm_80/86/89) 44 KiB 2-CTA/SM Panel-Resident TriMul.
//
// Key upgrades over the prior baseline TriMul design:
//   1. 44 KiB 2-CTA/SM Panel-Resident Contraction (L <= 208, 512 CTAs @ L=208!):
//        - sA retains ONE full 64 x L_tile A-panel (64x208 = 26 KiB) in SMEM,
//        - sB double-buffers 2 x [BK=32, BN=64] (8 KiB) streaming continuously across ALL N tiles,
//        - sEpi stages 64x64 swz64 epilogue (8 KiB), ctrl <= 2 KiB -> 44 KiB/CTA!
//        - 256 thr, <=128 regs/thr, 2 CTAs/SM within Blackwell's 100 KiB SMEM/SM, 0 B spills.
//        - Dedicated BM=16 M-tail panel (128 thr) & N-tail narrowing eliminate M/N-tail waste at L=208!
//        - Also provides K_CHUNK=128 register-resident-C panres variant (33 KiB) for L in {192,208,256}
//          plus W3B-2 BK=32 K_TAIL=16 tuned tiles for L=256, 464, 624 with empirical per-(mode,L) routing.
//   2. Optional TM_in K3 fused pair-bias emission (bias_out_opt for TA_start) using TA_start's
//      distinct (gamma_ta, beta_ta, eps_ta, wb_ta) and exact BF16 rounding while Z_out is hot.
//   3. Preserves all W3B-2 wins: fused BwdA/BwdB (zero dcat/dpr/dor/dxn/s12), stripped dead dW,
//      8B FP32 (mean, rstd) LN-stats seam, exact keep_u8 dropout rounding, NaN-safe dead zeroing.
//
// Isolated namespace tc2_tm_panres (zero symbol collisions with other TriMul TUs).
// Zero cudaMalloc / zero ScratchPool. <= 99 KiB dynamic SMEM.
#pragma once

#include "../../core/afm_env.hpp"
#include "../../core/tc2_l2_pdl.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
#include <cuda.h>
#include <cudaTypedefs.h>
#if defined(TC2_PANRES_DEFINES_BW_TMA_GETTER)
extern "C" int tc2_sm120a_bw_tma_enabled() noexcept;
#else
extern "C" __attribute__((weak)) int tc2_sm120a_bw_tma_enabled() noexcept;
#endif
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <type_traits>
#include <vector>

#include "../../abi/tc2_arch_ops.h"
#include "../../core/tc2_weight_layout.hpp"

namespace tc2_tm_panres {

using bf = __nv_bfloat16;

#define TC2_PR_DEVI __device__ __forceinline__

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
TC2_PR_DEVI uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
TC2_PR_DEVI void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes = 16u) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
TC2_PR_DEVI void cp_async16_nb(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               ::"r"(dst), "l"(src) : "memory");
}
TC2_PR_DEVI void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
TC2_PR_DEVI void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
TC2_PR_DEVI void ldsm_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}
TC2_PR_DEVI void ldsm_x2_t(uint32_t& r0, uint32_t& r1, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}
TC2_PR_DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
TC2_PR_DEVI void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
TC2_PR_DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
TC2_PR_DEVI uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
TC2_PR_DEVI void sts64(uint32_t a, uint2 v) {
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(a), "r"(v.x), "r"(v.y) : "memory");
}
TC2_PR_DEVI uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
TC2_PR_DEVI void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
TC2_PR_DEVI uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
TC2_PR_DEVI void sts32(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v) : "memory");
}
TC2_PR_DEVI void stg128(void* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
TC2_PR_DEVI void pr_st_u4_ef(void* p, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, pol;\n}\n"
      ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
}
TC2_PR_DEVI void pr_st_u4_pol(void* p, uint4 v, int ef) {
  if (ef) pr_st_u4_ef(p, v);
  else stg128(p, v);
}
TC2_PR_DEVI void stg32(void* p, uint32_t v) {
  asm volatile("st.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
TC2_PR_DEVI uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
TC2_PR_DEVI float round_bf16f(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
TC2_PR_DEVI float bf16lo(uint32_t v) { return __uint_as_float(v << 16); }
TC2_PR_DEVI float bf16hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
TC2_PR_DEVI uint32_t add_bf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(0x3f803f80u), "r"(b));
  return r;
}
TC2_PR_DEVI float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
TC2_PR_DEVI float quad_sum(float v) {
  const unsigned m = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(m, v, 1);
  v += __shfl_xor_sync(m, v, 2);
  return v;
}
TC2_PR_DEVI float half_warp_sum(float v) {
  const unsigned m = 0xffffu << (threadIdx.x & 16u);
  v += __shfl_xor_sync(m, v, 1);
  v += __shfl_xor_sync(m, v, 2);
  v += __shfl_xor_sync(m, v, 4);
  v += __shfl_xor_sync(m, v, 8);
  return v;
}
TC2_PR_DEVI uint32_t wkmaj(uint32_t row, uint32_t c) {
  return (row >> 1) * 128u + ((((row & 1u) * 4u + c) ^ ((row >> 1) & 7u)) << 4);
}
template <int BM>
TC2_PR_DEVI uint32_t wmmaj(uint32_t row, uint32_t c) {
  return row * (BM * 2u) + ((c ^ (row & 7u)) << 4);
}
TC2_PR_DEVI uint32_t swz64(uint32_t row, uint32_t g) {
  return row * 128u + ((g ^ (row & 7u)) << 4);
}
TC2_PR_DEVI uint32_t swz128(uint32_t row, uint32_t g) {
  return row * 256u + ((g ^ (row & 7u)) << 4);
}
TC2_PR_DEVI uint32_t swz32_k(uint32_t row, uint32_t c) {
  // [row, 32 BF16] -> 4 granules/row (64 B/row)
  return row * 64u + ((c ^ ((row >> 1) & 3u)) << 4);
}
TC2_PR_DEVI uint32_t swz16_k(uint32_t row, uint32_t c) {
  // [row, 16 BF16] -> 2 granules/row (32 B/row)
  return row * 32u + ((c ^ ((row >> 2) & 1u)) << 4);
}
TC2_PR_DEVI void stage_word(uint32_t stg, int row, int col2, int cols, uint32_t w) {
  sts32(stg + static_cast<uint32_t>(row) * static_cast<uint32_t>(cols * 2 + 16) +
            static_cast<uint32_t>(col2) * 4u,
        w);
}
template <int ROWS, int COLS, int NTHR>
TC2_PR_DEVI void tile_store16(uint32_t stg, bf* dst, size_t ld, int ef = 0) {
  constexpr int GR = COLS / 8;
#pragma unroll
  for (int e = 0; e < ROWS * GR / NTHR; ++e) {
    const int idx = static_cast<int>(threadIdx.x) + NTHR * e;
    const int r = idx / GR;
    const int gk = idx - r * GR;
    pr_st_u4_pol(dst + static_cast<size_t>(r) * ld + 8 * gk,
                 lds128(stg + static_cast<uint32_t>(r) * static_cast<uint32_t>(COLS * 2 + 16) +
                        static_cast<uint32_t>(gk) * 16u), ef);
  }
}
TC2_PR_DEVI uint32_t apply_keep_u8_bf16x2(uint32_t w, uint32_t k0, uint32_t k1, float inv_kr) {
  const float lo = k0 ? (bf16lo(w) * inv_kr) : 0.f;
  const float hi = k1 ? (bf16hi(w) * inv_kr) : 0.f;
  return pack_bf16(lo, hi);
}

// -----------------------------------------------------------------------------
// Thread-safe host runtime cache (std::atomic, zero cudaMalloc)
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
    if (dev >= 0 && dev < kMaxDevs) sm_slot(dev).store(n, std::memory_order_release);
    return n;
  }
  static cudaError_t set_smem_erased(const void* kernel, int bytes, cudaStream_t stream = nullptr) {
    if (bytes <= 48 * 1024) return cudaSuccess;
    int dev = 0;
    cudaError_t st = cudaGetDevice(&dev);
    if (st != cudaSuccess) return st;
    static std::mutex mu;
    static std::set<std::tuple<int, const void*, int>> done;
    const auto key = std::make_tuple(dev, kernel, bytes);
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
  template <typename Kernel>
  static cudaError_t set_smem(Kernel kernel, int bytes, cudaStream_t stream = nullptr) {
    return set_smem_erased(reinterpret_cast<const void*>(kernel), bytes, stream);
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
  static std::mutex& eager_mu() { static std::mutex mu; return mu; }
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
      if (ws == nullptr) return cudaErrorInvalidValue;
      constexpr size_t kOpBytes = 2ULL * 16ULL * 16ULL * sizeof(bf);
      constexpr size_t kOpReserve = 4096ULL;
      const bf* a = op_a; const bf* b = op_b; bf* c = op_c;
      int L = op_L; int batch = op_batch; size_t reg_ws_bytes = ws_bytes;
      const uintptr_t ws_addr = reinterpret_cast<uintptr_t>(ws);
      if (a != nullptr && b != nullptr && c != nullptr) {
        const uint64_t op_sz = static_cast<uint64_t>(batch) * static_cast<uint64_t>(L) *
                               static_cast<uint64_t>(L) * sizeof(bf);
        auto ov = [&](const void* p) {
          const uintptr_t pa = reinterpret_cast<uintptr_t>(p);
          return pa < ws_addr + reg_ws_bytes && ws_addr < pa + op_sz;
        };
        if (ov(a) || ov(b) || ov(c)) return cudaErrorInvalidValue;
      } else {
        reg_ws_bytes = ws_bytes - kOpReserve;
        if (reg_ws_bytes < (16ULL << 20)) return cudaErrorInvalidValue;
        uint8_t* tail = static_cast<uint8_t*>(ws) + reg_ws_bytes;
        if (cudaMemsetAsync(tail, 0, 3ULL * kOpBytes, stream) != cudaSuccess) return cudaErrorLaunchFailure;
        a = reinterpret_cast<const bf*>(tail);
        b = reinterpret_cast<const bf*>(tail + kOpBytes);
        c = reinterpret_cast<bf*>(tail + 2ULL * kOpBytes);
        L = 16; batch = 2;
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
      if (cst != CUBLAS_STATUS_SUCCESS || !unbind_ok) return cudaErrorInitializationError;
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
        if (capturing) return;
        if (s.handle == nullptr && cublasCreate(&s.handle) != CUBLAS_STATUS_SUCCESS) return;
      }
      handle_ = s.handle;
    } else {
      if (capturing) return;
      {
        std::lock_guard<std::mutex> lk(eager_mu());
        auto& vec = eager_pool()[key_];
        if (!vec.empty()) { handle_ = vec.back(); vec.pop_back(); }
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
// Exact TriMulSm80Layout unpacker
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
  if (base > UINTPTR_MAX - desc->offset || (base + desc->offset) > UINTPTR_MAX - desc->bytes) return false;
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
// Shared WTile GEMM helper (for K1w / K3w)
// -----------------------------------------------------------------------------
struct GemmOps {
  const bf* A; size_t lda; int i0, Mlim;
  const bf* B; size_t ldb; int j0, Nlim;
};
struct NoHook {
  TC2_PR_DEVI void load(uint32_t, int) const {}
  TC2_PR_DEVI void transform(uint32_t) const {}
};

template <int BM_, int BN_, int WM_, int WN_, int ST_, bool AM_, bool RP_ = false>
struct WTile {
  static constexpr int BM = BM_;
  static constexpr int BN = BN_;
  static constexpr int BK = 32;
  static constexpr int ST = ST_;
  static constexpr int WM = WM_;
  static constexpr int WN = WN_;
  static constexpr int NTHR = WM * WN * 32;
  static constexpr int WTM = BM / WM;
  static constexpr int WTN = BN / WN;
  static constexpr int MT = WTM / 16;
  static constexpr int NP = WTN / 16;
  static constexpr int TILE_A = BM * BK * 2;
  static constexpr int TILE_B = BN * BK * 2;
  static constexpr int STAGE = TILE_A + TILE_B;
  static constexpr int SMEM = ST * STAGE;
  static constexpr bool AM = AM_;
  static constexpr bool RP = RP_;
  static_assert((WTM % 16) == 0 && (WTN % 16) == 0 && ST >= 3, "Invalid WTile warp geometry");
  static_assert(((4 * BM) % NTHR) == 0 && ((4 * BN) % NTHR) == 0, "Invalid WTile load granularity");

  float acc[MT][2 * NP][4];

  TC2_PR_DEVI void zero() {
#pragma unroll
    for (int m_idx = 0; m_idx < MT; ++m_idx) {
#pragma unroll
      for (int n_idx = 0; n_idx < 2 * NP; ++n_idx) {
        acc[m_idx][n_idx][0] = 0.0f;
        acc[m_idx][n_idx][1] = 0.0f;
        acc[m_idx][n_idx][2] = 0.0f;
        acc[m_idx][n_idx][3] = 0.0f;
      }
    }
  }

  struct RingCursor {
    uint32_t base;
    uint32_t limit;
    uint32_t read_ptr;
    uint32_t write_ptr;

    TC2_PR_DEVI uint32_t step(uint32_t ptr) const {
      const uint32_t adv = ptr + static_cast<uint32_t>(STAGE);
      return (adv == limit) ? base : adv;
    }
  };

  TC2_PR_DEVI static void prefetch_stage(
      uint32_t stage_addr, uint32_t dst_a0, uint32_t dst_b0,
      const char*& ptr_a, const char*& ptr_b,
      size_t step_a_bytes, size_t step_b_bytes, size_t advance_k_a) {
    static constexpr int kLoadsA = (4 * BM) / NTHR;
    static constexpr int kLoadsB = (4 * BN) / NTHR;
    static constexpr int kGroupsPerRow = BM / 8;
    static constexpr int kRowsPerIter = NTHR / kGroupsPerRow;
    static constexpr uint32_t kStrideB = static_cast<uint32_t>(NTHR) * 16u;
    static constexpr uint32_t kStrideA = AM ? static_cast<uint32_t>(kRowsPerIter * BM * 2) : kStrideB;
#pragma unroll
    for (int it = 0; it < kLoadsA; ++it) {
      cp_async16_nb(stage_addr + dst_a0 + static_cast<uint32_t>(it) * kStrideA,
                    ptr_a + static_cast<size_t>(it) * step_a_bytes);
    }
#pragma unroll
    for (int it = 0; it < kLoadsB; ++it) {
      cp_async16_nb(stage_addr + dst_b0 + static_cast<uint32_t>(it) * kStrideB,
                    ptr_b + static_cast<size_t>(it) * step_b_bytes);
    }
    ptr_a += advance_k_a;
    ptr_b += 64u;
  }

  TC2_PR_DEVI static void fetch_mma_operands(
      uint32_t (&a_frag)[2][MT][4], uint32_t (&b_frag)[2][NP][4],
      int slot, uint32_t stage_addr, int ks,
      const uint32_t (&a_koff)[BK / 16], const uint32_t (&b_koff)[BK / 16],
      const uint32_t (&a_moff)[MT]) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      if constexpr (AM) {
        ldsm_x4_t(a_frag[slot][mt], stage_addr + a_moff[mt] + static_cast<uint32_t>(ks * (16 * BM * 2)));
      } else {
        ldsm_x4(a_frag[slot][mt], stage_addr + a_koff[ks] + static_cast<uint32_t>(mt * 1024));
      }
    }
#pragma unroll
    for (int np = 0; np < NP; ++np) {
      ldsm_x4(b_frag[slot][np], stage_addr + b_koff[ks] + static_cast<uint32_t>(np * 1024));
    }
  }

  TC2_PR_DEVI void accumulate_tile(
      const uint32_t (&a_frag)[2][MT][4], const uint32_t (&b_frag)[2][NP][4], int slot) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int np = 0; np < NP; ++np) {
        const uint32_t* bv = b_frag[slot][np];
        mma16816(acc[mt][2 * np + 0], a_frag[slot][mt], bv[0], bv[1]);
        mma16816(acc[mt][2 * np + 1], a_frag[slot][mt], bv[2], bv[3]);
      }
    }
  }

  template <class Hook = NoHook>
  TC2_PR_DEVI void run_fast(uint32_t s0, int nk, const GemmOps& o, const Hook& hook = Hook()) {
    static constexpr int kKSub = BK / 16;
    static constexpr int kGroupsPerRow = BM / 8;
    static constexpr int kRowsPerIter = NTHR / kGroupsPerRow;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp / WN;
    const int wn = warp % WN;
    zero();

    const int row_b = tid >> 2;
    const int col_b = tid & 3;
    const uint32_t dst_b0 = static_cast<uint32_t>(TILE_A) + wkmaj(row_b, col_b);
    const char* ptr_b = reinterpret_cast<const char*>(o.B) +
                        (static_cast<size_t>(o.j0 + row_b) * o.ldb + static_cast<size_t>(8 * col_b)) * 2u;
    const size_t step_b_bytes = static_cast<size_t>(NTHR / 4) * o.ldb * 2u;

    uint32_t dst_a0 = 0u;
    const char* ptr_a = nullptr;
    size_t step_a_bytes = 0u;
    size_t advance_k_a = 0u;
    if constexpr (AM) {
      const int row_a = tid / kGroupsPerRow;
      const int col_a = tid % kGroupsPerRow;
      dst_a0 = wmmaj<BM>(row_a, col_a);
      ptr_a = reinterpret_cast<const char*>(o.A) +
              (static_cast<size_t>(row_a) * o.lda + static_cast<size_t>(o.i0 + 8 * col_a)) * 2u;
      step_a_bytes = static_cast<size_t>(kRowsPerIter) * o.lda * 2u;
      advance_k_a = static_cast<size_t>(BK) * o.lda * 2u;
    } else {
      dst_a0 = wkmaj(row_b, col_b);
      ptr_a = reinterpret_cast<const char*>(o.A) +
              (static_cast<size_t>(o.i0 + row_b) * o.lda + static_cast<size_t>(8 * col_b)) * 2u;
      step_a_bytes = static_cast<size_t>(NTHR / 4) * o.lda * 2u;
      advance_k_a = 64u;
    }

    const int grp_idx = lane >> 3;
    const int row_in_grp = lane & 7;
    uint32_t a_koff[kKSub];
    uint32_t b_koff[kKSub];
#pragma unroll
    for (int ks = 0; ks < kKSub; ++ks) {
      if constexpr (AM) {
        a_koff[ks] = 0u;
      } else {
        const int row_sel = RP ? (2 * row_in_grp + (grp_idx & 1))
                               : (row_in_grp + (grp_idx & 1) * 8);
        a_koff[ks] = wkmaj(WTM * wm + row_sel, 2 * ks + (grp_idx >> 1));
      }
      b_koff[ks] = static_cast<uint32_t>(TILE_A) +
                   wkmaj(WTN * wn + row_in_grp + (grp_idx >> 1) * 8, 2 * ks + (grp_idx & 1));
    }
    uint32_t a_moff[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      if constexpr (AM) {
        a_moff[mt] = wmmaj<BM>((grp_idx >> 1) * 8 + row_in_grp,
                               (WTM / 8) * wm + 2 * mt + (grp_idx & 1));
      } else {
        a_moff[mt] = 0u;
      }
    }

    uint32_t a_frag[2][MT][4];
    uint32_t b_frag[2][NP][4];

    RingCursor ring{
        s0,
        s0 + static_cast<uint32_t>(ST * STAGE),
        s0,
        s0 + static_cast<uint32_t>((ST - 1) * STAGE)};
#pragma unroll
    for (int pre = 0; pre < ST - 1; ++pre) {
      if (pre < nk) {
        const uint32_t st_addr = s0 + static_cast<uint32_t>(pre * STAGE);
        prefetch_stage(st_addr, dst_a0, dst_b0, ptr_a, ptr_b, step_a_bytes, step_b_bytes, advance_k_a);
        hook.load(st_addr, pre);
      }
      cp_async_commit();
    }
    cp_async_wait<ST - 2>();
    hook.transform(s0);
    __syncthreads();
    fetch_mma_operands(a_frag, b_frag, 0, ring.read_ptr, 0, a_koff, b_koff, a_moff);

#pragma unroll 1
    for (int k_tile = 0; k_tile < nk; ++k_tile) {
#pragma unroll
      for (int ks = 0; ks < kKSub; ++ks) {
        const int next_slot = (ks + 1) & 1;
        if (ks == kKSub - 1) {
          cp_async_wait<ST - 3>();
          const uint32_t next_read = ring.step(ring.read_ptr);
          if (k_tile + 1 < nk) hook.transform(next_read);
          __syncthreads();
          const int fetch_k = k_tile + (ST - 1);
          if (fetch_k < nk) {
            prefetch_stage(ring.write_ptr, dst_a0, dst_b0, ptr_a, ptr_b, step_a_bytes, step_b_bytes, advance_k_a);
            hook.load(ring.write_ptr, fetch_k);
          }
          cp_async_commit();
          ring.write_ptr = ring.step(ring.write_ptr);
          ring.read_ptr = ring.step(ring.read_ptr);
          if (k_tile + 1 < nk) fetch_mma_operands(a_frag, b_frag, next_slot, ring.read_ptr, 0, a_koff, b_koff, a_moff);
        } else {
          fetch_mma_operands(a_frag, b_frag, next_slot, ring.read_ptr, ks + 1, a_koff, b_koff, a_moff);
        }
        accumulate_tile(a_frag, b_frag, ks & 1);
      }
    }
    cp_async_wait<0>();
    __syncthreads();
  }
};

// -----------------------------------------------------------------------------
// Forward K1w (W3B-2 baseline 128x128 + fast 2-CTA/SM 64x128 variant!)
// -----------------------------------------------------------------------------
struct K1wOptParams {
  const bf* z; const bf* w1; const float* vs; const float* vb;
  const float2* prev_st; float2* stw; float eps;
  const uint8_t* mask; bf* planes;
  int T, L, D, ncol;
  int ef_writes = 0;
};

using K1wTile = WTile<128, 128, 2, 2, kK1wSt, false, true>;
static constexpr int kK1wStg = 272;
static constexpr int kK1wStatsSmem = K1wTile::SMEM + 128 * 8;
static constexpr int kK1wPrevStSmem = K1wTile::SMEM;

template <int E_ROWS>
struct K1MomentTracker {
  uint32_t off;
  mutable float s1[E_ROWS];
  mutable float s2[E_ROWS];
  mutable float piv[E_ROWS];
  mutable bool is_init;

  TC2_PR_DEVI K1MomentTracker()
      : off(wkmaj(threadIdx.x >> 2, threadIdx.x & 3)), is_init(true) {
#pragma unroll
    for (int row = 0; row < E_ROWS; ++row) {
      s1[row] = 0.0f;
      s2[row] = 0.0f;
      piv[row] = 0.0f;
    }
  }
  TC2_PR_DEVI void load(uint32_t, int) const {}
  TC2_PR_DEVI void transform(uint32_t stage_addr) const {
#pragma unroll
    for (int row = 0; row < E_ROWS; ++row) {
      const uint4 raw_vec = lds128(stage_addr + off + static_cast<uint32_t>(row * 2048));
      const uint32_t words[4] = {raw_vec.x, raw_vec.y, raw_vec.z, raw_vec.w};
      const float anchor = is_init ? bf16lo(words[0]) : piv[row];
      piv[row] = anchor;
      float delta_sum = 0.0f;
      float delta_sq = 0.0f;
#pragma unroll
      for (int idx = 0; idx < 4; ++idx) {
        const float d_lo = bf16lo(words[idx]) - anchor;
        const float d_hi = bf16hi(words[idx]) - anchor;
        delta_sum += d_lo + d_hi;
        delta_sq = fmaf(d_lo, d_lo, fmaf(d_hi, d_hi, delta_sq));
      }
      s1[row] += delta_sum;
      s2[row] += delta_sq;
    }
    is_init = false;
  }
};

using K1StatHook = K1MomentTracker<4>;
using K1StatHook64 = K1MomentTracker<2>;

TC2_PR_DEVI bool k1w_token_live(const uint8_t* mask, int tok, int L) {
  if (mask == nullptr) return true;
  const int row = tok / L;
  const int col = tok - row * L;
  return (__ldg(mask + row) != 0) && (__ldg(mask + col) != 0);
}

template <class TileT, bool HAS_PREV_ST, int STG_STRIDE>
TC2_PR_DEVI void run_k1w_body(const K1wOptParams& p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t smem_base = smem_u32(smem);
  const int num_n_tiles = p.ncol >> 7;
  const int tile_m = static_cast<int>(blockIdx.x) / num_n_tiles;
  const int tile_n = static_cast<int>(blockIdx.x) - tile_m * num_n_tiles;
  const int t0 = tile_m * TileT::BM;
  const int j0 = tile_n * 128;

  TileT gemm_tile;
  const int tid = static_cast<int>(threadIdx.x);
  const GemmOps ops{p.z, static_cast<size_t>(p.D), t0, p.T, p.w1, static_cast<size_t>(p.D), j0, p.ncol};
  constexpr int kRowsPerThr = TileT::BM / 32;
  if constexpr (!HAS_PREV_ST) {
    K1MomentTracker<kRowsPerThr> tracker;
    gemm_tile.run_fast(smem_base, p.D >> 5, ops, tracker);
    const float q_count = static_cast<float>(p.D) * 0.25f;
    const float inv_d = 1.0f / static_cast<float>(p.D);
    const float dead_rstd = rsqrtf(p.eps);
#pragma unroll
    for (int e = 0; e < kRowsPerThr; ++e) {
      const float row_sum = quad_sum(tracker.s1[e] + q_count * tracker.piv[e]);
      const float mean = row_sum * inv_d;
      const float shift = mean - tracker.piv[e];
      const float centered_ss =
          quad_sum(fmaf(q_count * shift, shift, fmaf(-2.0f * shift, tracker.s1[e], tracker.s2[e])));
      const float inv_std = rsqrtf(fmaxf(centered_ss * inv_d, 0.0f) + p.eps);
      if ((tid & 3) == 0) {
        const int local_row = (tid >> 2) + 32 * e;
        const uint2 packed_st = make_uint2(__float_as_uint(mean), __float_as_uint(inv_std));
        sts64(smem_base + static_cast<uint32_t>(TileT::SMEM + local_row * 8), packed_st);
        if (tile_n == 0 && p.stw != nullptr) {
          const int tok = t0 + local_row;
          p.stw[tok] = k1w_token_live(p.mask, tok, p.L)
                           ? make_float2(mean, inv_std)
                           : make_float2(0.0f, dead_rstd);
        }
      }
    }
    __syncthreads();
  } else {
    gemm_tile.run_fast(smem_base, p.D >> 5, ops);
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int g8 = lane >> 2;
  const int q = lane & 3;
  constexpr int MT = TileT::MT;
  constexpr int NP = TileT::NP;
  constexpr int WTM = TileT::WTM;
  const float dead_rstd_prev = rsqrtf(p.eps);
  struct K1RowNorm {
    float rstd;
    float mean_rstd;
    bool live;
  };
  K1RowNorm norms[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int local_row = WTM * wm + 16 * mt + 2 * g8 + rh;
      const int tok = t0 + local_row;
      const bool live = k1w_token_live(p.mask, tok, p.L);
      float2 st;
      if constexpr (HAS_PREV_ST) {
        st = live ? __ldg(p.prev_st + tok) : make_float2(0.0f, dead_rstd_prev);
        if (tile_n == 0 && wn == 0 && p.stw != nullptr && p.stw != p.prev_st && q == 0) {
          p.stw[tok] = st;
        }
      } else {
        const uint2 raw_st = lds64(smem_base + static_cast<uint32_t>(TileT::SMEM + local_row * 8));
        st = make_float2(__uint_as_float(raw_st.x), __uint_as_float(raw_st.y));
      }
      norms[mt][rh] = K1RowNorm{st.y, st.x * st.y, live};
    }
  }

#pragma unroll
  for (int np = 0; np < NP; ++np) {
    const int col_base = j0 + 64 * wn + 16 * np + 2 * q;
    const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs + col_base));
    const float2 sp = __ldg(reinterpret_cast<const float2*>(p.vs + col_base + 8));
    const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb + col_base));
    const float2 bp = __ldg(reinterpret_cast<const float2*>(p.vb + col_base + 8));
    const int out_ch = 32 * wn + 8 * np + 2 * q;
    const float sg_arr[2] = {sg.x, sg.y};
    const float sp_arr[2] = {sp.x, sp.y};
    const float bg_arr[2] = {bg.x, bg.y};
    const float bp_arr[2] = {bp.x, bp.y};
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      float gated[2][2];
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const K1RowNorm rn = norms[mt][rh];
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          if (rn.live) {
            const float g_acc = gemm_tile.acc[mt][2 * np + 0][2 * rh + cc];
            const float p_acc = gemm_tile.acc[mt][2 * np + 1][2 * rh + cc];
            const float g_val = fmaf(rn.rstd, g_acc, fmaf(-rn.mean_rstd, sg_arr[cc], bg_arr[cc]));
            const float p_val = fmaf(rn.rstd, p_acc, fmaf(-rn.mean_rstd, sp_arr[cc], bp_arr[cc]));
            gated[rh][cc] = round_bf16f(fmaf(p_val, tanh_approx(g_val), p_val));
          } else {
            gated[rh][cc] = 0.0f;
          }
        }
      }
      const int tok_word = (WTM / 2) * wm + 8 * mt + g8;
      sts32(smem_base + static_cast<uint32_t>(out_ch * STG_STRIDE + tok_word * 4),
            pack_bf16(gated[0][0], gated[1][0]));
      sts32(smem_base + static_cast<uint32_t>((out_ch + 1) * STG_STRIDE + tok_word * 4),
            pack_bf16(gated[0][1], gated[1][1]));
    }
  }
  __syncthreads();
  bf* plane_dst = p.planes + static_cast<size_t>(tile_n * 64) * p.T + t0;
  constexpr int kGranPerRow = TileT::BM / 8;
  constexpr int kStoreIters = (64 * kGranPerRow) / 128;
#pragma unroll
  for (int it = 0; it < kStoreIters; ++it) {
    const int flat = tid + 128 * it;
    const int row = flat / kGranPerRow;
    const int col_g = flat - row * kGranPerRow;
    pr_st_u4_pol(
        plane_dst + static_cast<size_t>(row) * p.T + 8 * col_g,
        lds128(smem_base + static_cast<uint32_t>(row * STG_STRIDE + col_g * 16)),
        p.ef_writes);
  }
}

template <bool HAS_PREV_ST>
__global__ void __launch_bounds__(128, 2)
tc2_tm_panres_k1w_kernel(const K1wOptParams p) {
  run_k1w_body<K1wTile, HAS_PREV_ST, kK1wStg>(p);
}

// Fast 64x128 K1w (36.5 KiB SMEM -> 2 CTAs/SM on PRO 6000, 2x more CTAs for L=192..208!)
using K1w64Tile = WTile<64, 128, 2, 2, 3, false, true>;
static constexpr int kK1w64Stg = 144;  // 64*2 + 16
static constexpr int kK1w64StatsSmem = K1w64Tile::SMEM + 64 * 8;
static constexpr int kK1w64PrevStSmem = K1w64Tile::SMEM;
static_assert(kK1w64StatsSmem * 2 <= kMaxDynSmem99K, "2 CTAs/SM K1w64");

template <bool HAS_PREV_ST>
__global__ void __launch_bounds__(128, 2)
tc2_tm_panres_k1w64_kernel(const K1wOptParams p) {
  run_k1w_body<K1w64Tile, HAS_PREV_ST, kK1w64Stg>(p);
}

// -----------------------------------------------------------------------------
// 44 KiB 2-CTA/SM Panel-Resident Contraction (L <= 208, L % 16 == 0)
//   - sA: full [BM=64, L_tile] A-panel (24 KiB @ 192, 26 KiB @ 208)
//   - sB: double-buffered 2 x [BK=32, BN=64] (8 KiB) streaming across ALL N tiles
//   - sEpi: [64, 64] swz64 epilogue (8 KiB)
//   - Total: 42 KiB @ 208 (40 KiB @ 192) <= 44 KiB -> 2 CTAs/SM in 100 KiB!
//   - Separate BM=16 M-tail kernel (128 thr) eliminates 75% tail FLOPs @ L=208!
// -----------------------------------------------------------------------------
namespace panres {

struct Params {
  const bf* a;
  const bf* b;
  bf* out;
  int n, ch, mode;
};

// Swizzled offset inside chunked K_CHUNK=32 blocks (4096 B each; tail 16 block = 2048 B).
// AM=false (K-major [64, L]): chunk s holds cols [32*s..32*s+31] across 64 rows -> swz32_k(r, c).
// AM=true  (MN-major [L, 64]): chunk s holds rows [32*s..32*s+31] across 64 cols -> swz64(r, c).
template <int BM_T>
TC2_PR_DEVI uint32_t sa_chunk_off(int kt) {
  return static_cast<uint32_t>(kt) * (BM_T * 64u);
}

// 256 threads (WM=4, WN=2): each warp computes 16 x 32 (acc[1][4][4] = 16 regs!).
// L_MAX == 192 -> 6 full chunks (24 KiB); L_MAX == 208 -> 6 full + 1 half chunk (26 KiB).
template <int L_MAX, bool AM, bool BMN, bool K_TAIL>
__global__ void __launch_bounds__(256, 2)
tc2_tm_panres_row64_kernel(Params p) {
  // 4-stage B ring (4x4 KiB = 16 KiB) + resident sA (24 KiB @ 192 / 26 KiB @ 208) = 40/42 KiB <= 44 KiB!
  // sEpi aliases sB[0..1] (8 KiB) between nt tiles -> ZERO extra SMEM, cp_async_wait<2>() pipelining, 2 CTAs/SM!
  constexpr int BM = 64, BN = 64, BK = 32, B_ST = 4;
  constexpr int SA_BYTES = BM * L_MAX * 2;          // 24 KiB (192) or 26 KiB (208)
  constexpr int SB_SLOT = BK * BN * 2;              // 4 KiB
  constexpr int SMEM_SB = B_ST * SB_SLOT;           // 16 KiB
  constexpr int SMEM_EPI = 0;                       // aliases sB[0..1]
  static_assert(SA_BYTES + SMEM_SB + SMEM_EPI <= 44 * 1024, "panres <= 44 KiB/CTA!");

  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sA = smem_u32(smem);
  const uint32_t sB = sA + SA_BYTES;
  const uint32_t sEpi = sB;

  const int n = p.n;
  const int mt_full = n / BM;  // 3 for 192 and 208
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int r8 = lane & 7;
  const int ch = static_cast<int>(blockIdx.x) / mt_full;
  const int ti = static_cast<int>(blockIdx.x) - ch * mt_full;
  const int m0 = ti * BM;
  const size_t plane = static_cast<size_t>(ch) * n * n;
  const int k_full = n / BK;
  const int k_steps = K_TAIL ? ((n + BK - 1) / BK) : k_full;
  const int nt_all = (n + BN - 1) / BN;

  // 1) Load FULL A-panel [64, n] ONCE into sA (256 uint4/chunk = 1/thr).
  {
    const bf* pa_base = p.a + plane;
    for (int kt = 0; kt < k_steps; ++kt) {
      const bool is_half = K_TAIL && (kt == k_steps - 1);
      const uint32_t dst_c = sA + sa_chunk_off<BM>(kt);
      if constexpr (!AM) {
        const int lim = is_half ? 128 : 256;
        const int cpr = is_half ? 2 : 4;
        if (tid < lim) {
          const int r = tid / cpr, c = tid - r * cpr;
          const uint32_t off = is_half ? swz16_k(r, c) : swz32_k(r, c);
          cp_async16_nb(dst_c + off, pa_base + static_cast<size_t>(m0 + r) * n + kt * BK + c * 8);
        }
      } else {
        const int lim = is_half ? 128 : 256;
        if (tid < lim) {
          const int r = tid >> 3, c = tid & 7;
          cp_async16_nb(dst_c + swz64(r, c), pa_base + static_cast<size_t>(kt * BK + r) * n + m0 + c * 8);
        }
      }
    }
    cp_async_commit();
  }

  auto issue_b = [&](int j0, int kt, int slot) {
    const uint32_t dst = sB + static_cast<uint32_t>(slot) * SB_SLOT;
    const bool is_k_half = K_TAIL && (kt == k_steps - 1);
    const int k_rows = is_k_half ? 16 : 32;
    const bf* pb_base = p.b + plane;
    if constexpr (!BMN) {
      const int r = tid >> 2, c = tid & 3;
      const bool ok = (j0 + r < n) && (!is_k_half || (c * 8 < 16));
      cp_async16(dst + swz32_k(r, c), pb_base + static_cast<size_t>(ok ? (j0 + r) : 0) * n + (ok ? (kt * BK + c * 8) : 0), ok ? 16u : 0u);
    } else {
      const int r = tid >> 3, c = tid & 7;
      const bool ok = (j0 + c * 8 < n) && (r < k_rows);
      cp_async16(dst + swz64(r, c), pb_base + static_cast<size_t>(ok ? (kt * BK + r) : 0) * n + (ok ? (j0 + c * 8) : 0), ok ? 16u : 0u);
    }
  };

  uint32_t ao_f[2], ao_h, bo_k[2][2];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    ao_f[ks] = AM ? swz64(ks * 16 + r8 + (lane >> 4) * 8, 2 * wm + ((lane >> 3) & 1))
                  : swz32_k(16 * wm + (lane & 15), ks * 2 + (lane >> 4));
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      bo_k[ks][np] = BMN ? swz64(ks * 16 + r8 + ((lane >> 3) & 1) * 8, 4 * wn + 2 * np + (lane >> 4))
                         : swz32_k(32 * wn + 16 * np + r8 + (lane >> 4) * 8, ks * 2 + ((lane >> 3) & 1));
    }
  }
  ao_h = AM ? swz64(r8 + (lane >> 4) * 8, 2 * wm + ((lane >> 3) & 1))
            : swz16_k(16 * wm + (lane & 15), lane >> 4);

  // Wait for resident sA once, then pipeline 4-stage sB continuously per nt!
  cp_async_wait<0>();
  __syncthreads();

  for (int nt = 0; nt < nt_all; ++nt) {
    const int j0 = nt * BN;
    const int n_valid = min(BN, n - j0);
    const bool is_n16 = (n_valid <= 16);
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

#pragma unroll
    for (int s = 0; s < B_ST - 1; ++s) {
      if (s < k_steps) issue_b(j0, s, s);
      cp_async_commit();
    }
    cp_async_wait<B_ST - 2>();
    __syncthreads();

    int rd = 0, wr = B_ST - 1;
    for (int kt = 0; kt < k_steps; ++kt) {
      const bool is_k_half = K_TAIL && (kt == k_steps - 1);
      if (kt + B_ST - 1 < k_steps) issue_b(j0, kt + B_ST - 1, wr);
      cp_async_commit();
      const uint32_t a_base = sA + sa_chunk_off<BM>(kt);
      const uint32_t b_base = sB + static_cast<uint32_t>(rd) * SB_SLOT;
      const int ks_lim = is_k_half ? 1 : 2;
      for (int ks = 0; ks < ks_lim; ++ks) {
        uint32_t af[4];
        if constexpr (AM) ldsm_x4_t(af, a_base + (is_k_half ? ao_h : ao_f[ks]));
        else ldsm_x4(af, a_base + (is_k_half ? ao_h : ao_f[ks]));
        if (!is_n16) {
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t bfrag[4];
            const uint32_t bo = b_base + bo_k[ks][np];
            if constexpr (BMN) ldsm_x4_t(bfrag, bo);
            else ldsm_x4(bfrag, bo);
            mma16816(acc[2 * np], af, bfrag[0], bfrag[1]);
            mma16816(acc[2 * np + 1], af, bfrag[2], bfrag[3]);
          }
        } else if (wn == 0) {
          uint32_t bfrag[4];
          const uint32_t bo = b_base + bo_k[ks][0];
          if constexpr (BMN) ldsm_x4_t(bfrag, bo);
          else ldsm_x4(bfrag, bo);
          mma16816(acc[0], af, bfrag[0], bfrag[1]);
          mma16816(acc[1], af, bfrag[2], bfrag[3]);
        }
      }
      cp_async_wait<B_ST - 3>();
      __syncthreads();
      rd = (rd + 1 == B_ST) ? 0 : (rd + 1);
      wr = (wr + 1 == B_ST) ? 0 : (wr + 1);
    }
    cp_async_wait<0>();
    __syncthreads();

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (!is_n16 || (wn == 0 && j < 2)) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int r = 16 * wm + 8 * hh + (lane >> 2);
          const int c = 4 * wn + j;
          sts32(sEpi + swz64(r, c) + 4u * (lane & 3u),
                pack_bf16(acc[j][2 * hh], acc[j][2 * hh + 1]));
        }
      }
    }
    __syncthreads();
    const int gr_lim = (n_valid + 7) >> 3;
    for (int idx = tid; idx < BM * gr_lim; idx += 256) {
      const int r = idx / gr_lim;
      const int g = idx - r * gr_lim;
      stg128(p.out + plane + static_cast<size_t>(m0 + r) * n + j0 + g * 8,
             lds128(sEpi + swz64(r, g)));
    }
    __syncthreads();
  }
}

// Dedicated skinny BM=16 M-tail panel kernel (128 thr = 4 warps, 1 warp per 16-col N slice!)
// Eliminates 75% of M-tail FLOPs at L=208 (m0=192, only 16 valid rows!).
template <int L_MAX, bool AM, bool BMN, bool K_TAIL>
__global__ void __launch_bounds__(128, 2)
tc2_tm_panres_mtail16_kernel(Params p) {
  constexpr int BM = 16, BN = 64, BK = 32;
  constexpr int SA_BYTES = BM * L_MAX * 2;  // 6.5 KiB @ 208
  constexpr int SB_SLOT = BK * BN * 2;      // 4 KiB
  constexpr int SMEM_SB = 2 * SB_SLOT;      // 8 KiB
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sA = smem_u32(smem);
  const uint32_t sB = sA + SA_BYTES;
  const uint32_t sEpi = sB + SMEM_SB;

  const int n = p.n;
  const int m0 = (n / 64) * 64;
  const int m_rem = n - m0;  // strictly in [1, 16]
  if (m_rem <= 0 || m_rem > 16) return;
  const int ch = static_cast<int>(blockIdx.x);
  const size_t plane = static_cast<size_t>(ch) * n * n;
  const int k_steps = K_TAIL ? ((n + BK - 1) / BK) : (n / BK);
  const int nt_all = (n + BN - 1) / BN;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  // Load A_tail [m_rem, n] once into sA.
  {
    const bf* pa_base = p.a + plane;
    for (int kt = 0; kt < k_steps; ++kt) {
      const bool is_half = K_TAIL && (kt == k_steps - 1);
      const uint32_t dst_c = sA + sa_chunk_off<BM>(kt);
      if constexpr (!AM) {
        const int lim = is_half ? 32 : 64;
        const int cpr = is_half ? 2 : 4;
        if (tid < lim) {
          const int r = tid / cpr, c = tid - r * cpr;
          const bool ok = (r < m_rem);
          const uint32_t off = is_half ? swz16_k(r, c) : swz32_k(r, c);
          cp_async16(dst_c + off, pa_base + static_cast<size_t>(ok ? (m0 + r) : 0) * n + kt * BK + c * 8, ok ? 16u : 0u);
        }
      } else {
        // [32, 16] (64 uint4) or [16, 16] (32 uint4)
        const int lim = is_half ? 32 : 64;
        if (tid < lim) {
          const int r = tid >> 1, c = tid & 1;
          const bool ok = (m0 + c * 8 < n);
          cp_async16(dst_c + swz16_k(r, c), pa_base + static_cast<size_t>(kt * BK + r) * n + (ok ? (m0 + c * 8) : 0), ok ? 16u : 0u);
        }
      }
    }
    cp_async_commit();
  }

  auto issue_b = [&](int j0, int kt, int slot) {
    const uint32_t dst = sB + static_cast<uint32_t>(slot) * SB_SLOT;
    const bool is_k_half = K_TAIL && (kt == k_steps - 1);
    const int k_rows = is_k_half ? 16 : 32;
    const bf* pb_base = p.b + plane;
    if constexpr (!BMN) {
      // [BN=64, BK=32] = 256 uint4 = 2/thr (128 threads)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int idx = tid + 128 * e, r = idx >> 2, c = idx & 3;
        const bool ok = (j0 + r < n) && (!is_k_half || (c * 8 < 16));
        cp_async16(dst + swz32_k(r, c), pb_base + static_cast<size_t>(ok ? (j0 + r) : 0) * n + (ok ? (kt * BK + c * 8) : 0), ok ? 16u : 0u);
      }
    } else {
      // [BK=32, BN=64] = 256 uint4 = 2/thr (128 threads)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int idx = tid + 128 * e, r = idx >> 3, c = idx & 7;
        const bool ok = (j0 + c * 8 < n) && (r < k_rows);
        cp_async16(dst + swz64(r, c), pb_base + static_cast<size_t>(ok ? (kt * BK + r) : 0) * n + (ok ? (j0 + c * 8) : 0), ok ? 16u : 0u);
      }
    }
    cp_async_commit();
  };

  uint32_t ao_f[2], ao_h, bo_k[2];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    ao_f[ks] = AM ? swz16_k(ks * 16 + (lane & 7) + (lane >> 4) * 8, (lane >> 3) & 1)
                  : swz32_k(lane & 15, ks * 2 + (lane >> 4));
    bo_k[ks] = BMN ? swz64(ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, 2 * warp + ((lane >> 4) & 1))
                   : swz32_k(16 * warp + (lane & 7) + (lane >> 4) * 8, ks * 2 + ((lane >> 3) & 1));
  }
  ao_h = AM ? swz16_k((lane & 7) + (lane >> 4) * 8, (lane >> 3) & 1)
            : swz16_k(lane & 15, lane >> 4);

  issue_b(0, 0, 0);
  cp_async_wait<0>();
  __syncthreads();

  int slot = 0;
  for (int nt = 0; nt < nt_all; ++nt) {
    const int j0 = nt * BN;
    const int n_valid = min(BN, n - j0);
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int kt = 0; kt < k_steps; ++kt) {
      const bool is_k_half = K_TAIL && (kt == k_steps - 1);
      if (kt + 1 < k_steps) issue_b(j0, kt + 1, slot ^ 1);
      else if (nt + 1 < nt_all) issue_b((nt + 1) * BN, 0, slot ^ 1);
      else cp_async_commit();
      const uint32_t a_base = sA + sa_chunk_off<BM>(kt);
      const uint32_t b_base = sB + static_cast<uint32_t>(slot) * SB_SLOT;
      const int ks_lim = is_k_half ? 1 : 2;
      for (int ks = 0; ks < ks_lim; ++ks) {
        if (warp * 16 < n_valid) {
          uint32_t af[4], bfrag[4];
          if constexpr (AM) ldsm_x4_t(af, a_base + (is_k_half ? ao_h : ao_f[ks]));
          else ldsm_x4(af, a_base + (is_k_half ? ao_h : ao_f[ks]));
          if constexpr (BMN) ldsm_x4_t(bfrag, b_base + bo_k[ks]);
          else ldsm_x4(bfrag, b_base + bo_k[ks]);
          mma16816(acc[0], af, bfrag[0], bfrag[1]);
          mma16816(acc[1], af, bfrag[2], bfrag[3]);
        }
      }
      cp_async_wait<0>();
      __syncthreads();
      slot ^= 1;
    }
    if (warp * 16 < n_valid) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int r = 8 * hh + (lane >> 2);
          const int c = 2 * warp + j;
          sts32(sEpi + swz64(r, c) + 4u * (lane & 3u),
                pack_bf16(acc[j][2 * hh], acc[j][2 * hh + 1]));
        }
      }
    }
    __syncthreads();
    const int gr_lim = (n_valid + 7) >> 3;
    for (int idx = tid; idx < m_rem * gr_lim; idx += 128) {
      const int r = idx / gr_lim;
      const int g = idx - r * gr_lim;
      stg128(p.out + plane + static_cast<size_t>(m0 + r) * n + j0 + g * 8,
             lds128(sEpi + swz64(r, g)));
    }
    __syncthreads();
  }
}

}  // namespace panres

// -----------------------------------------------------------------------------
// Tuned BK=32 K_TAIL=16 Contraction Core (W3B-2 heritage, for L=256, 464, 624!)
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
TC2_PR_DEVI uint32_t offset(int row, int chunk) {
  return static_cast<uint32_t>(row) * (CPR * 16u) +
         (static_cast<uint32_t>(chunk ^ (CPR == 4 ? ((row >> 1) & 3) : (row & 7))) << 4);
}

struct Params { const bf* a; const bf* b; bf* out; int n, ch, mode; };

template <class C, bool AM, bool BMN, bool EDGE, bool K_TAIL>
TC2_PR_DEVI void tile(const Params& p, int channel, int ti, int tj, uint8_t* storage) {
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

  const bf* pa[NA]; const bf* pb[NB];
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
    const int ks_lim = (K_TAIL && C::BK == 32 && kt == steps - 1 && rem_k <= 16) ? 1 : KS;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      if (ks >= ks_lim) break;
      if constexpr (C::ST == 2) {
        if (ks == 0) {
          if (kt + 1 < steps) issue(kt + 1, wr);
          cp_async_commit();
        }
      }
      if (ks + 1 < ks_lim) {
        fragments((ks & 1) ^ 1, rd, ks + 1);
      } else if (ks + 1 == KS) {
        if constexpr (C::ST >= 3) {
          cp_async_wait<C::ST - 3>();
          __syncthreads();
          if (kt + C::ST - 1 < steps) issue(kt + C::ST - 1, wr);
          cp_async_commit();
        } else {
          cp_async_wait<0>();
          __syncthreads();
        }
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
tc2_tm_panres_contract_kernel(Params p) {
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

// -----------------------------------------------------------------------------
// W7-A3 Exact 128 + FR (FR = 64 or 80) Single-Kernel Fringe Contraction
//   - BK=32, ST=3, THREADS=128, SMEM=49,152 B (exact 2 CTAs/SM on sm_120a!)
//   - cfg 16: aligned (n % 8 == 0), cp.async16 fast path + K_TAIL=16 ks skip
//   - cfg 17: arbitrary n >= 1 (incl. odd L=179, 195, 244, 457), zero OOB/misalign
// -----------------------------------------------------------------------------
static constexpr int kFringeSmem = 49152;
static_assert(kFringeSmem * 2 <= 102400, "fringe 2 CTAs/SM");

TC2_PR_DEVI uint32_t fringe_mn80_off(int row_k, int c8) {
  return (c8 < 8) ? offset<8>(row_k, c8)
                  : (4096u + static_cast<uint32_t>(row_k) * 32u + (static_cast<uint32_t>(c8 - 8) << 4));
}

template <int ROWS>
TC2_PR_DEVI uint32_t fringe_epi80_off(int row, int c8) {
  return (c8 < 8) ? offset<8>(row, c8)
                  : (static_cast<uint32_t>(ROWS) * 128u + static_cast<uint32_t>(row) * 32u +
                     (static_cast<uint32_t>(c8 - 8) << 4));
}

TC2_PR_DEVI uint4 load_bf16x8_exact(const bf* base, int row, int c0, int n) {
  if (row >= n || c0 >= n) return make_uint4(0u, 0u, 0u, 0u);
  const bf* rp = base + static_cast<size_t>(row) * n + c0;
  if (c0 + 8 <= n && (reinterpret_cast<uintptr_t>(rp) & 15ULL) == 0ULL) {
    return __ldg(reinterpret_cast<const uint4*>(rp));
  }
  uint32_t w[4] = {0u, 0u, 0u, 0u};
  const int lim = min(8, n - c0);
  const uint16_t* up = reinterpret_cast<const uint16_t*>(rp);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    if (e < lim) {
      const uint32_t v = static_cast<uint32_t>(__ldg(up + e));
      w[e >> 1] |= ((e & 1) ? (v << 16) : v);
    }
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

TC2_PR_DEVI void store_bf16x8_exact(bf* dst, int row, int c0, int n, uint4 v) {
  if (row >= n || c0 >= n) return;
  bf* rp = dst + static_cast<size_t>(row) * n + c0;
  if (c0 + 8 <= n && (reinterpret_cast<uintptr_t>(rp) & 15ULL) == 0ULL) {
    stg128(rp, v);
    return;
  }
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  const int lim = min(8, n - c0);
  uint16_t* up = reinterpret_cast<uint16_t*>(rp);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    if (e < lim) {
      up[e] = static_cast<uint16_t>((e & 1) ? (w[e >> 1] >> 16) : (w[e >> 1] & 0xffffu));
    }
  }
}

template <int BM, int BN, bool AM, bool BMN, bool UNALIGNED_N>
TC2_PR_DEVI void fringe_load_panel(
    const bf* src, uint32_t dst_base, int base_mn, int k0, int n, int tid) {
  constexpr int K_B = 32;
  constexpr int C8 = BN;  // unused if called with DIM
  (void)C8;
  constexpr bool IS_MN = AM;
  constexpr int TOTAL_U4 = (BM * K_B) / 8;
  constexpr int CA = IS_MN ? (BM / 8) : (K_B / 8);
  (void)BMN;
#pragma unroll 1
  for (int idx = tid; idx < TOTAL_U4; idx += 128) {
    const int r = idx / CA;
    const int c = idx - r * CA;
    uint32_t soff;
    if constexpr (IS_MN) {
      soff = (BM == 80) ? fringe_mn80_off(r, c) : offset<CA>(r, c);
    } else {
      soff = offset<4>(r, c);
    }
    const int gr = IS_MN ? (k0 + r) : (base_mn + r);
    const int gc = IS_MN ? (base_mn + c * 8) : (k0 + c * 8);
    if constexpr (UNALIGNED_N) {
      sts128(dst_base + soff, load_bf16x8_exact(src, gr, gc, n));
    } else {
      const bool ok = (gr < n) && (gc < n);
      const bf* ptr = ok ? (src + static_cast<size_t>(gr) * n + gc) : src;
      cp_async16(dst_base + soff, ptr, ok ? 16u : 0u);
    }
  }
}

template <int BM, int BN, bool AM, bool BMN, bool K_TAIL, bool UNALIGNED_N>
TC2_PR_DEVI void fringe_tile_128x80(
    const Params& p, int channel, int i0, int j0, uint8_t* storage) {
  static_assert((BM == 128 && BN == 80) || (BM == 80 && BN == 128) || (BM == 80 && BN == 80) ||
                (BM == 128 && BN == 128) || (BM == 128 && BN == 64) ||
                (BM == 64 && BN == 128) || (BM == 64 && BN == 64), "invalid fringe tile");
  constexpr int BK = 32;
  constexpr int ST = UNALIGNED_N ? 2 : 3;
  constexpr int AS = BM * BK * 2;
  constexpr int BS = BN * BK * 2;
  constexpr int STAGE = AS + BS;
  static_assert(ST * STAGE <= kFringeSmem, "fringe tile SMEM overflow");

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = p.n;
  const int steps = K_TAIL ? ((n + BK - 1) / BK) : (n / BK);
  const int rem_k = K_TAIL ? (n - (steps - 1) * BK) : BK;
  const size_t plane = static_cast<size_t>(channel) * n * n;
  const bf* pa = p.a + plane;
  const bf* pb = p.b + plane;
  const uint32_t s0 = smem_u32(storage);

  auto load_stage = [&](int kt, int slot) {
    const uint32_t base = s0 + static_cast<uint32_t>(slot) * STAGE;
    fringe_load_panel<BM, BN, AM, BMN, UNALIGNED_N>(pa, base, i0, kt * BK, n, tid);
    fringe_load_panel<BN, BM, BMN, AM, UNALIGNED_N>(pb, base + AS, j0, kt * BK, n, tid);
  };

  auto ao_for = [&](int m16, int ks) -> uint32_t {
    if constexpr (AM) {
      const int rk = ks * 16 + (lane & 7) + 8 * (lane >> 4);
      const int c8 = 2 * m16 + ((lane >> 3) & 1);
      return (BM == 80) ? fringe_mn80_off(rk, c8) : offset<BM / 8>(rk, c8);
    } else {
      return offset<4>(m16 * 16 + (lane & 15), ks * 2 + (lane >> 4));
    }
  };
  auto bo_for = [&](int np, int ks) -> uint32_t {
    if constexpr (BMN) {
      const int rk = ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
      const int c8 = np * 2 + (lane >> 4);
      return AS + ((BN == 80) ? fringe_mn80_off(rk, c8) : offset<BN / 8>(rk, c8));
    } else {
      return AS + offset<4>(np * 16 + (lane & 7) + 8 * (lane >> 4), ks * 2 + ((lane >> 3) & 1));
    }
  };
  auto load_a_frag = [&](uint32_t (&af)[4], uint32_t base, int m16, int ks) {
    if constexpr (AM) ldsm_x4_t(af, base + ao_for(m16, ks));
    else ldsm_x4(af, base + ao_for(m16, ks));
  };
  auto load_b_frag = [&](uint32_t (&bf_)[4], uint32_t base, int np, int ks) {
    if constexpr (BMN) ldsm_x4_t(bf_, base + bo_for(np, ks));
    else ldsm_x4(bf_, base + bo_for(np, ks));
  };

  auto epi_off = [&](int r, int c8) -> uint32_t {
    if constexpr (BN == 80) return fringe_epi80_off<BM>(r, c8);
    else return offset<BN / 8>(r, c8);
  };

  if constexpr (BM == 128 && BN == 80) {
    // WM=4, WN=1 -> each warp owns 32x80 (MT=2, NT=10 = 80 acc regs, 100% warp-balanced!)
    float acc[2][10][4] = {};
    if constexpr (!UNALIGNED_N) {
#pragma unroll 1
      for (int s = 0; s < ST - 1; ++s) {
        if (s < steps) load_stage(s, s);
        cp_async_commit();
      }
      cp_async_wait<ST - 2>();
      __syncthreads();
    }
    int rd = 0, wr = ST - 1;
#pragma unroll 1
    for (int kt = 0; kt < steps; ++kt) {
      if constexpr (UNALIGNED_N) {
        load_stage(kt, kt & 1);
        __syncthreads();
        rd = kt & 1;
      }
      const uint32_t base = s0 + static_cast<uint32_t>(rd) * STAGE;
      const int ks_lim = (K_TAIL && kt == steps - 1 && rem_k <= 16) ? 1 : 2;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        if (ks >= ks_lim) break;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          uint32_t af[4];
          load_a_frag(af, base, warp * 2 + mt, ks);
#pragma unroll
          for (int np = 0; np < 5; ++np) {
            uint32_t bf_[4];
            load_b_frag(bf_, base, np, ks);
            mma16816(acc[mt][np * 2 + 0], af, bf_[0], bf_[1]);
            mma16816(acc[mt][np * 2 + 1], af, bf_[2], bf_[3]);
          }
        }
      }
      if constexpr (!UNALIGNED_N) {
        cp_async_wait<ST - 3>();
        __syncthreads();
        if (kt + ST - 1 < steps) load_stage(kt + ST - 1, wr);
        cp_async_commit();
        rd = (rd + 1 == ST) ? 0 : (rd + 1);
        wr = (wr + 1 == ST) ? 0 : (wr + 1);
      } else {
        __syncthreads();
      }
    }
    if constexpr (!UNALIGNED_N) { cp_async_wait<0>(); __syncthreads(); }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 10; ++nt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int r = warp * 32 + mt * 16 + hh * 8 + (lane >> 2);
          sts32(s0 + epi_off(r, nt) + 4u * (lane & 3u),
                pack_bf16(acc[mt][nt][2 * hh], acc[mt][nt][2 * hh + 1]));
        }
    __syncthreads();
#pragma unroll 1
    for (int idx = tid; idx < 128 * 10; idx += 128) {
      const int r = idx / 10, c = idx - r * 10;
      if constexpr (UNALIGNED_N) {
        store_bf16x8_exact(p.out + plane, i0 + r, j0 + c * 8, n, lds128(s0 + epi_off(r, c)));
      } else if (i0 + r < n && j0 + c * 8 < n) {
        stg128(p.out + plane + static_cast<size_t>(i0 + r) * n + j0 + c * 8,
               lds128(s0 + epi_off(r, c)));
      }
    }
    __syncthreads();
  } else if constexpr (BM == 80 && BN == 128) {
    // WM=1, WN=4 -> each warp owns 80x32 (MT=5, NT=4 = 80 acc regs, 100% warp-balanced!)
    float acc[5][4][4] = {};
    if constexpr (!UNALIGNED_N) {
#pragma unroll 1
      for (int s = 0; s < ST - 1; ++s) {
        if (s < steps) load_stage(s, s);
        cp_async_commit();
      }
      cp_async_wait<ST - 2>();
      __syncthreads();
    }
    int rd = 0, wr = ST - 1;
#pragma unroll 1
    for (int kt = 0; kt < steps; ++kt) {
      if constexpr (UNALIGNED_N) {
        load_stage(kt, kt & 1);
        __syncthreads();
        rd = kt & 1;
      }
      const uint32_t base = s0 + static_cast<uint32_t>(rd) * STAGE;
      const int ks_lim = (K_TAIL && kt == steps - 1 && rem_k <= 16) ? 1 : 2;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        if (ks >= ks_lim) break;
        uint32_t bf_[2][4];
        load_b_frag(bf_[0], base, warp * 2 + 0, ks);
        load_b_frag(bf_[1], base, warp * 2 + 1, ks);
#pragma unroll
        for (int mt = 0; mt < 5; ++mt) {
          uint32_t af[4];
          load_a_frag(af, base, mt, ks);
          mma16816(acc[mt][0], af, bf_[0][0], bf_[0][1]);
          mma16816(acc[mt][1], af, bf_[0][2], bf_[0][3]);
          mma16816(acc[mt][2], af, bf_[1][0], bf_[1][1]);
          mma16816(acc[mt][3], af, bf_[1][2], bf_[1][3]);
        }
      }
      if constexpr (!UNALIGNED_N) {
        cp_async_wait<ST - 3>();
        __syncthreads();
        if (kt + ST - 1 < steps) load_stage(kt + ST - 1, wr);
        cp_async_commit();
        rd = (rd + 1 == ST) ? 0 : (rd + 1);
        wr = (wr + 1 == ST) ? 0 : (wr + 1);
      } else {
        __syncthreads();
      }
    }
    if constexpr (!UNALIGNED_N) { cp_async_wait<0>(); __syncthreads(); }
#pragma unroll
    for (int mt = 0; mt < 5; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int r = mt * 16 + hh * 8 + (lane >> 2);
          const int c = warp * 4 + nt;
          sts32(s0 + offset<16>(r, c) + 4u * (lane & 3u),
                pack_bf16(acc[mt][nt][2 * hh], acc[mt][nt][2 * hh + 1]));
        }
    __syncthreads();
#pragma unroll 1
    for (int idx = tid; idx < 80 * 16; idx += 128) {
      const int r = idx >> 4, c = idx & 15;
      if constexpr (UNALIGNED_N) {
        store_bf16x8_exact(p.out + plane, i0 + r, j0 + c * 8, n, lds128(s0 + offset<16>(r, c)));
      } else if (i0 + r < n && j0 + c * 8 < n) {
        stg128(p.out + plane + static_cast<size_t>(i0 + r) * n + j0 + c * 8,
               lds128(s0 + offset<16>(r, c)));
      }
    }
    __syncthreads();
  } else if constexpr (BM == 80 && BN == 80) {
    // 64x64 (wm,wn -> 32x32/warp) + right 64x16 (16x16/warp) + bottom 16x64 (16x16/warp) + corner 16x16 (warp 0)
    const int wm = warp >> 1, wn = warp & 1;
    float acc_m[2][4][4] = {};
    float acc_r[2][4] = {};
    float acc_b[2][4] = {};
    float acc_c[2][4] = {};
    if constexpr (!UNALIGNED_N) {
#pragma unroll 1
      for (int s = 0; s < ST - 1; ++s) {
        if (s < steps) load_stage(s, s);
        cp_async_commit();
      }
      cp_async_wait<ST - 2>();
      __syncthreads();
    }
    int rd = 0, wr = ST - 1;
#pragma unroll 1
    for (int kt = 0; kt < steps; ++kt) {
      if constexpr (UNALIGNED_N) {
        load_stage(kt, kt & 1);
        __syncthreads();
        rd = kt & 1;
      }
      const uint32_t base = s0 + static_cast<uint32_t>(rd) * STAGE;
      const int ks_lim = (K_TAIL && kt == steps - 1 && rem_k <= 16) ? 1 : 2;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        if (ks >= ks_lim) break;
        uint32_t af[2][4], bf_[2][4];
        load_a_frag(af[0], base, wm * 2 + 0, ks);
        load_a_frag(af[1], base, wm * 2 + 1, ks);
        load_b_frag(bf_[0], base, wn * 2 + 0, ks);
        load_b_frag(bf_[1], base, wn * 2 + 1, ks);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            mma16816(acc_m[mt][np * 2 + 0], af[mt], bf_[np][0], bf_[np][1]);
            mma16816(acc_m[mt][np * 2 + 1], af[mt], bf_[np][2], bf_[np][3]);
          }
        // Right 64x16 strip + bottom 16x64 strip + corner 16x16 (reuse af/bf_ registers)
        load_a_frag(af[0], base, warp, ks);
        load_b_frag(bf_[0], base, 4, ks);
        mma16816(acc_r[0], af[0], bf_[0][0], bf_[0][1]);
        mma16816(acc_r[1], af[0], bf_[0][2], bf_[0][3]);
        load_a_frag(af[1], base, 4, ks);
        load_b_frag(bf_[1], base, warp, ks);
        mma16816(acc_b[0], af[1], bf_[1][0], bf_[1][1]);
        mma16816(acc_b[1], af[1], bf_[1][2], bf_[1][3]);
        if (warp == 0) {
          mma16816(acc_c[0], af[1], bf_[0][0], bf_[0][1]);
          mma16816(acc_c[1], af[1], bf_[0][2], bf_[0][3]);
        }
      }
      if constexpr (!UNALIGNED_N) {
        cp_async_wait<ST - 3>();
        __syncthreads();
        if (kt + ST - 1 < steps) load_stage(kt + ST - 1, wr);
        cp_async_commit();
        rd = (rd + 1 == ST) ? 0 : (rd + 1);
        wr = (wr + 1 == ST) ? 0 : (wr + 1);
      } else {
        __syncthreads();
      }
    }
    if constexpr (!UNALIGNED_N) { cp_async_wait<0>(); __syncthreads(); }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int r = wm * 32 + mt * 16 + hh * 8 + (lane >> 2);
          const int c = wn * 4 + nt;
          sts32(s0 + epi_off(r, c) + 4u * (lane & 3u),
                pack_bf16(acc_m[mt][nt][2 * hh], acc_m[mt][nt][2 * hh + 1]));
        }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int rr = warp * 16 + hh * 8 + (lane >> 2);
        sts32(s0 + epi_off(rr, 8 + nt) + 4u * (lane & 3u),
              pack_bf16(acc_r[nt][2 * hh], acc_r[nt][2 * hh + 1]));
        const int rb = 64 + hh * 8 + (lane >> 2);
        sts32(s0 + epi_off(rb, warp * 2 + nt) + 4u * (lane & 3u),
              pack_bf16(acc_b[nt][2 * hh], acc_b[nt][2 * hh + 1]));
        if (warp == 0) {
          sts32(s0 + epi_off(rb, 8 + nt) + 4u * (lane & 3u),
                pack_bf16(acc_c[nt][2 * hh], acc_c[nt][2 * hh + 1]));
        }
      }
    __syncthreads();
#pragma unroll 1
    for (int idx = tid; idx < 80 * 10; idx += 128) {
      const int r = idx / 10, c = idx - r * 10;
      if constexpr (UNALIGNED_N) {
        store_bf16x8_exact(p.out + plane, i0 + r, j0 + c * 8, n, lds128(s0 + epi_off(r, c)));
      } else if (i0 + r < n && j0 + c * 8 < n) {
        stg128(p.out + plane + static_cast<size_t>(i0 + r) * n + j0 + c * 8,
               lds128(s0 + epi_off(r, c)));
      }
    }
    __syncthreads();
  } else {
    // Lean single-buffered fragment path for 128x128, 128x64, 64x128, 64x64 (0 B spills at 2 CTAs/SM!)
    constexpr int WM = (BM == 64 && BN == 128) ? 1 : 2;
    constexpr int WN = (BM == 64 && BN == 128) ? 4 : 2;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 8);
    const int wm = warp / WN, wn = warp - wm * WN;
    float acc[MT][NT][4] = {};
    if constexpr (!UNALIGNED_N) {
#pragma unroll 1
      for (int s = 0; s < ST - 1; ++s) {
        if (s < steps) load_stage(s, s);
        cp_async_commit();
      }
      cp_async_wait<ST - 2>();
      __syncthreads();
    }
    int rd = 0, wr = ST - 1;
#pragma unroll 1
    for (int kt = 0; kt < steps; ++kt) {
      if constexpr (UNALIGNED_N) {
        load_stage(kt, kt & 1);
        __syncthreads();
        rd = kt & 1;
      }
      const uint32_t base = s0 + static_cast<uint32_t>(rd) * STAGE;
      const int ks_lim = (K_TAIL && kt == steps - 1 && rem_k <= 16) ? 1 : 2;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        if (ks >= ks_lim) break;
#pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
          uint32_t bf_[4];
          load_b_frag(bf_, base, wn * (NT / 2) + np, ks);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            uint32_t af[4];
            load_a_frag(af, base, wm * MT + mt, ks);
            mma16816(acc[mt][np * 2 + 0], af, bf_[0], bf_[1]);
            mma16816(acc[mt][np * 2 + 1], af, bf_[2], bf_[3]);
          }
        }
      }
      if constexpr (!UNALIGNED_N) {
        cp_async_wait<ST - 3>();
        __syncthreads();
        if (kt + ST - 1 < steps) load_stage(kt + ST - 1, wr);
        cp_async_commit();
        rd = (rd + 1 == ST) ? 0 : (rd + 1);
        wr = (wr + 1 == ST) ? 0 : (wr + 1);
      } else {
        __syncthreads();
      }
    }
    if constexpr (!UNALIGNED_N) { cp_async_wait<0>(); __syncthreads(); }
    constexpr int CO = BN / 8;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int r = (wm * MT + mt) * 16 + hh * 8 + (lane >> 2);
          const int c = wn * NT + nt;
          sts32(s0 + offset<CO>(r, c) + 4u * (lane & 3u),
                pack_bf16(acc[mt][nt][2 * hh], acc[mt][nt][2 * hh + 1]));
        }
    __syncthreads();
#pragma unroll 1
    for (int idx = tid; idx < BM * CO; idx += 128) {
      const int r = idx / CO, c = idx - r * CO;
      if constexpr (UNALIGNED_N) {
        store_bf16x8_exact(p.out + plane, i0 + r, j0 + c * 8, n, lds128(s0 + offset<CO>(r, c)));
      } else if (i0 + r < n && j0 + c * 8 < n) {
        stg128(p.out + plane + static_cast<size_t>(i0 + r) * n + j0 + c * 8,
               lds128(s0 + offset<CO>(r, c)));
      }
    }
    __syncthreads();
  }
}

template <int FR, int MODE, bool K_TAIL, bool UNALIGNED_N>
__global__ void __launch_bounds__(128, 2)
tc2_tm_panres_fringe_kernel(Params p) {
  static_assert(FR == 64 || FR == 80, "FR must be 64 or 80");
  constexpr bool AM = (MODE == 1 || MODE == 3);
  constexpr bool BMN = (MODE == 1 || MODE == 2);
  extern __shared__ __align__(128) uint8_t storage[];
  const int n = p.n;
  const int mt_full = n / 128;
  const int nt_side = mt_full + 1;
  const int tpc = nt_side * nt_side;
  const int total = tpc * p.ch;
  const bool type_first = (mt_full == 1);  // L <= 256: LPT (128x128 -> fringes -> corner)
  for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x)) {
    int c, ti, tj;
    if (type_first) {
      const int slot = idx / p.ch;
      c = idx - slot * p.ch;
      ti = slot >> 1;
      tj = slot & 1;
    } else {
      c = idx / tpc;
      const int rc = idx - c * tpc;
      ti = rc / nt_side;
      tj = rc - ti * nt_side;
    }
    const bool r_full = (ti < mt_full);
    const bool c_full = (tj < mt_full);
    const int i0 = ti * 128;
    const int j0 = tj * 128;
    if (r_full && c_full) {
      fringe_tile_128x80<128, 128, AM, BMN, K_TAIL, UNALIGNED_N>(p, c, i0, j0, storage);
    } else if (r_full) {
      fringe_tile_128x80<128, FR, AM, BMN, K_TAIL, UNALIGNED_N>(p, c, i0, j0, storage);
    } else if (c_full) {
      fringe_tile_128x80<FR, 128, AM, BMN, K_TAIL, UNALIGNED_N>(p, c, i0, j0, storage);
    } else {
      fringe_tile_128x80<FR, FR, AM, BMN, K_TAIL, UNALIGNED_N>(p, c, i0, j0, storage);
    }
  }
}

template <int FR, int MODE, bool K_TAIL, bool UNALIGNED_N>
inline cudaError_t launch_fringe_m(const Params& p, cudaStream_t stream) {
  auto fn = tc2_tm_panres_fringe_kernel<FR, MODE, K_TAIL, UNALIGNED_N>;
  cudaError_t st = RuntimeCache::set_smem(fn, kFringeSmem, stream);
  if (st != cudaSuccess) return st;
  const int nt_side = (p.n / 128) + 1;
  const int blocks = nt_side * nt_side * p.ch;
  fn<<<blocks, 128, kFringeSmem, stream>>>(p);
  return cudaGetLastError();
}

template <int MODE, bool K_TAIL>
__global__ void __launch_bounds__(128, 2)
tc2_tm_panres_unaligned128_kernel(Params p) {
  constexpr bool AM = (MODE == 1 || MODE == 3);
  constexpr bool BMN = (MODE == 1 || MODE == 2);
  extern __shared__ __align__(128) uint8_t storage[];
  const int n = p.n;
  const int nt_side = (n + 127) / 128;
  const int tpc = nt_side * nt_side;
  const int total = tpc * p.ch;
  for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x)) {
    const int c = idx / tpc;
    const int rc = idx - c * tpc;
    const int ti = rc / nt_side;
    const int tj = rc - ti * nt_side;
    fringe_tile_128x80<128, 128, AM, BMN, K_TAIL, true>(p, c, ti * 128, tj * 128, storage);
  }
}

template <bool UNALIGNED_N>
inline cudaError_t launch_fringe(const Params& p, cudaStream_t stream) {
  if (p.n <= 0) return cudaErrorInvalidValue;
  if (!UNALIGNED_N && (p.n % 8) != 0) return cudaErrorInvalidValue;
  const int rem = p.n % 128;
  const bool ktail = (p.n % 32) != 0;
  if (p.n <= 128 || rem == 0 || rem > 80) {
    if (!UNALIGNED_N) return cudaErrorInvalidValue;
    auto go_u = [&](auto tag_m) -> cudaError_t {
      constexpr int M_V = decltype(tag_m)::value;
      auto fn = ktail ? tc2_tm_panres_unaligned128_kernel<M_V, true>
                      : tc2_tm_panres_unaligned128_kernel<M_V, false>;
      cudaError_t st = RuntimeCache::set_smem(fn, kFringeSmem, stream);
      if (st != cudaSuccess) return st;
      const int nt_side = (p.n + 127) / 128;
      fn<<<nt_side * nt_side * p.ch, 128, kFringeSmem, stream>>>(p);
      return cudaGetLastError();
    };
    switch (p.mode) {
      case 0: return go_u(std::integral_constant<int, 0>{});
      case 1: return go_u(std::integral_constant<int, 1>{});
      case 2: return go_u(std::integral_constant<int, 2>{});
      case 3: return go_u(std::integral_constant<int, 3>{});
      default: return cudaErrorInvalidValue;
    }
  }
  const bool fr64 = (rem <= 64);
  auto go_kt = [&](auto tag_fr, auto tag_mode) -> cudaError_t {
    constexpr int FR_V = decltype(tag_fr)::value;
    constexpr int M_V = decltype(tag_mode)::value;
    return ktail ? launch_fringe_m<FR_V, M_V, true, UNALIGNED_N>(p, stream)
                 : launch_fringe_m<FR_V, M_V, false, UNALIGNED_N>(p, stream);
  };
  auto go_mode = [&](auto tag_fr) -> cudaError_t {
    switch (p.mode) {
      case 0: return go_kt(tag_fr, std::integral_constant<int, 0>{});
      case 1: return go_kt(tag_fr, std::integral_constant<int, 1>{});
      case 2: return go_kt(tag_fr, std::integral_constant<int, 2>{});
      case 3: return go_kt(tag_fr, std::integral_constant<int, 3>{});
      default: return cudaErrorInvalidValue;
    }
  };
  return fr64 ? go_mode(std::integral_constant<int, 64>{})
              : go_mode(std::integral_constant<int, 80>{});
}

// Joint TriMul dA/dB backward fringe contraction grid.
// Groups 16 channels per dT L2 slice, orders tiles heavy-first (LPT) inside each group,
// and interleaves dA/dB innermost (g16_lpt_m1). Preserves exact per-tile K reduction order
// (0 bit differences vs separate launch_fringe<false> calls; 0 B spills on sm_80/86/89/120a).
struct JointParams {
  Params pa;
  Params pb;
};

TC2_PR_DEVI void lpt_slot_to_titj(int slot, int mt_full, int& ti, int& tj) {
  if (mt_full == 1) {
    ti = slot >> 1;
    tj = slot & 1;
    return;
  }
  const int n_full = mt_full * mt_full;
  if (slot < n_full) {
    ti = slot / mt_full;
    tj = slot - ti * mt_full;
  } else if (slot < n_full + mt_full) {
    ti = slot - n_full;
    tj = mt_full;
  } else if (slot < n_full + 2 * mt_full) {
    ti = mt_full;
    tj = slot - n_full - mt_full;
  } else {
    ti = mt_full;
    tj = mt_full;
  }
}

template <int FR, bool OUTGOING, bool K_TAIL>
__global__ void __launch_bounds__(128, 2)
tc2_tm_panres_joint_fringe_g16_lpt_kernel(JointParams jp) {
  static_assert(FR == 64 || FR == 80, "FR must be 64 or 80");
  constexpr int G = 16;
  constexpr int MA = OUTGOING ? 2 : 0;
  constexpr int MB = OUTGOING ? 1 : 2;
  constexpr bool AM_A = (MA == 1 || MA == 3);
  constexpr bool BM_A = (MA == 1 || MA == 2);
  constexpr bool AM_B = (MB == 1 || MB == 3);
  constexpr bool BM_B = (MB == 1 || MB == 2);
  extern __shared__ __align__(128) uint8_t storage[];
  const int n = jp.pa.n;
  const int ch = jp.pa.ch;
  const int mt_full = n / 128;
  const int nt_side = mt_full + 1;
  const int tpc = nt_side * nt_side;
  const int ng = (ch + G - 1) / G;
  const int total = ng * G * tpc * 2;
  const int g_one = G * tpc;
  for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x)) {
    const int base = idx >> 1;
    const int is_db = idx & 1;
    const int g = base / g_one;
    const int rem = base - g * g_one;
    const int slot = rem / G;
    const int cin = rem - slot * G;
    const int c = g * G + cin;
    if (c >= ch) continue;
    int ti = 0, tj = 0;
    lpt_slot_to_titj(slot, mt_full, ti, tj);
    const bool r_full = (ti < mt_full);
    const bool c_full = (tj < mt_full);
    const int i0 = ti * 128;
    const int j0 = tj * 128;
    if (!is_db) {
      if (r_full && c_full) fringe_tile_128x80<128, 128, AM_A, BM_A, K_TAIL, false>(jp.pa, c, i0, j0, storage);
      else if (r_full)      fringe_tile_128x80<128, FR,  AM_A, BM_A, K_TAIL, false>(jp.pa, c, i0, j0, storage);
      else if (c_full)      fringe_tile_128x80<FR,  128, AM_A, BM_A, K_TAIL, false>(jp.pa, c, i0, j0, storage);
      else                  fringe_tile_128x80<FR,  FR,  AM_A, BM_A, K_TAIL, false>(jp.pa, c, i0, j0, storage);
    } else {
      if (r_full && c_full) fringe_tile_128x80<128, 128, AM_B, BM_B, K_TAIL, false>(jp.pb, c, i0, j0, storage);
      else if (r_full)      fringe_tile_128x80<128, FR,  AM_B, BM_B, K_TAIL, false>(jp.pb, c, i0, j0, storage);
      else if (c_full)      fringe_tile_128x80<FR,  128, AM_B, BM_B, K_TAIL, false>(jp.pb, c, i0, j0, storage);
      else                  fringe_tile_128x80<FR,  FR,  AM_B, BM_B, K_TAIL, false>(jp.pb, c, i0, j0, storage);
    }
  }
}

inline bool joint_bwd_fringe_supported(int n, int ch) noexcept {
  if (ch <= 0 || n <= 128 || (n % 8) != 0) return false;
  const int rem = n % 128;
  return (rem != 0 && rem <= 80);
}

inline cudaError_t run_joint_bwd_fringe(
    const bf* dt, const bf* a_pl, const bf* b_pl, bf* da_pl, bf* db_pl,
    int n, int ch, bool outgoing, cudaStream_t stream) {
  if (!joint_bwd_fringe_supported(n, ch)) return cudaErrorInvalidValue;
  const bool fr64 = ((n % 128) <= 64);
  const bool ktail = ((n % 32) != 0);
  JointParams jp{};
  if (outgoing) {
    jp.pa = {dt, b_pl, da_pl, n, ch, 2};
    jp.pb = {dt, a_pl, db_pl, n, ch, 1};
  } else {
    jp.pa = {b_pl, dt, da_pl, n, ch, 0};
    jp.pb = {a_pl, dt, db_pl, n, ch, 2};
  }
  constexpr int G = 16;
  const int nt_side = (n / 128) + 1;
  const int ng = (ch + G - 1) / G;
  const int blocks = ng * G * nt_side * nt_side * 2;
  auto go = [&](auto fn) -> cudaError_t {
    cudaError_t st = RuntimeCache::set_smem(fn, kFringeSmem, stream);
    if (st != cudaSuccess) return st;
    fn<<<blocks, 128, kFringeSmem, stream>>>(jp);
    return cudaGetLastError();
  };
  if (outgoing) {
    if (fr64) return ktail ? go(tc2_tm_panres_joint_fringe_g16_lpt_kernel<64, true, true>)
                           : go(tc2_tm_panres_joint_fringe_g16_lpt_kernel<64, true, false>);
    return ktail ? go(tc2_tm_panres_joint_fringe_g16_lpt_kernel<80, true, true>)
                 : go(tc2_tm_panres_joint_fringe_g16_lpt_kernel<80, true, false>);
  }
  if (fr64) return ktail ? go(tc2_tm_panres_joint_fringe_g16_lpt_kernel<64, false, true>)
                         : go(tc2_tm_panres_joint_fringe_g16_lpt_kernel<64, false, false>);
  return ktail ? go(tc2_tm_panres_joint_fringe_g16_lpt_kernel<80, false, true>)
               : go(tc2_tm_panres_joint_fringe_g16_lpt_kernel<80, false, false>);
}

template <int L_MAX, bool AM, bool BMN, bool K_TAIL>
inline cudaError_t launch_panres_row_m(const Params& p, cudaStream_t stream) {
  if ((p.n % 64) > 16) return cudaErrorInvalidValue;
  constexpr int SMEM64 = 64 * L_MAX * 2 + 4 * 32 * 64 * 2;
  constexpr int SMEM16 = 16 * L_MAX * 2 + 2 * 32 * 64 * 2 + 16 * 64 * 2;
  cudaError_t st = RuntimeCache::set_smem(panres::tc2_tm_panres_row64_kernel<L_MAX, AM, BMN, K_TAIL>, SMEM64, stream);
  if (st != cudaSuccess) return st;
  const int mt_full = p.n / 64;
  panres::Params pp{p.a, p.b, p.out, p.n, p.ch, p.mode};
  panres::tc2_tm_panres_row64_kernel<L_MAX, AM, BMN, K_TAIL><<<mt_full * p.ch, 256, SMEM64, stream>>>(pp);
  if ((st = cudaGetLastError()) != cudaSuccess) return st;
  if ((p.n % 64) != 0) {
    panres::tc2_tm_panres_mtail16_kernel<L_MAX, AM, BMN, K_TAIL><<<p.ch, 128, SMEM16, stream>>>(pp);
    st = cudaGetLastError();
  }
  return st;
}

inline bool tm_fringe_enabled() noexcept {
  static const bool en = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM120_TM_FRINGE", "TC2_TRUNK_SM120_TM_FRINGE");
    return (!v || !v[0]) ? true : !(v[0] == '0' && v[1] == '\0');
  }();
  return en;
}
inline bool tm_b2_joint_enabled() noexcept {
  static const bool en = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM120_TM_B2_JOINT", "TC2_TRUNK_SM120_TM_B2_JOINT");
    return (!v || !v[0]) ? true : !(v[0] == '0' && v[1] == '\0');
  }();
  return en;
}

// W16-5 Sub-Win A/B (Ada/Ampere sm_80/86/89): ST=4 256t Fringe FR=64 & Joint 1x-dT B2 (G=1, 0 B spills, 0 forbidden PTX).
static constexpr int kSt4Smem = 65536;
static_assert(kSt4Smem <= kMaxDynSmem99K, "ST=4 SMEM exceeds 99 KiB");

template <int MODE, bool K_TAIL>
__global__ void __launch_bounds__(256, 1)
tc2_tm_panres_fr64_st4_k2_kernel(Params p) {
  constexpr bool AM = (MODE == 1 || MODE == 3);
  constexpr bool BMN = (MODE == 1 || MODE == 2);
  using C11 = Cfg<128, 128, 32, 4, 256>;
  using C10 = Cfg<128,  64, 32, 4, 256>;
  using C01 = Cfg< 64, 128, 32, 4, 256>;
  using C00 = Cfg< 64,  64, 32, 4, 256>;
  extern __shared__ __align__(128) uint8_t storage[];
  const int mt_full = p.n / 128;
  const int nt_side = mt_full + 1;
  const int tpc = nt_side * nt_side;
  const int total = tpc * p.ch;
  for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x)) {
    const int c = idx / tpc, rc = idx - c * tpc;
    int ti = 0, tj = 0;
    lpt_slot_to_titj(rc, mt_full, ti, tj);
    const bool rf = (ti < mt_full), cf = (tj < mt_full);
    if (rf && cf)      tile<C11, AM, BMN, false, K_TAIL>(p, c, ti, tj, storage);
    else if (rf)       tile<C10, AM, BMN, true,  K_TAIL>(p, c, ti, tj * 2, storage);
    else if (cf)       tile<C01, AM, BMN, true,  K_TAIL>(p, c, ti * 2, tj, storage);
    else               tile<C00, AM, BMN, true,  K_TAIL>(p, c, ti * 2, tj * 2, storage);
  }
}

template <bool OUTGOING, bool EDGE, bool K_TAIL>
__global__ void __launch_bounds__(256, 1)
tc2_tm_panres_c4_joint_b2_kernel(JointParams jp) {
  constexpr int MA = OUTGOING ? 2 : 0;
  constexpr int MB = OUTGOING ? 1 : 2;
  constexpr bool AM_A = (MA == 1 || MA == 3), BM_A = (MA == 1 || MA == 2);
  constexpr bool AM_B = (MB == 1 || MB == 3), BM_B = (MB == 1 || MB == 2);
  using C = Cfg<128, 128, 32, 4, 256>;
  extern __shared__ __align__(128) uint8_t storage[];
  const int n = jp.pa.n, ch = jp.pa.ch;
  const int nt = (n + 127) >> 7;
  const int tpc = nt * nt;
  const int total = ch * tpc * 2;
  for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x)) {
    const int base = idx >> 1, is_db = idx & 1;
    const int slot = base % tpc, c = base / tpc;
    const int ti = slot / nt, tjr = slot - ti * nt;
    const int tj = (ti & 1) ? (nt - 1 - tjr) : tjr;
    if (!is_db) tile<C, AM_A, BM_A, EDGE, K_TAIL>(jp.pa, c, ti, tj, storage);
    else        tile<C, AM_B, BM_B, EDGE, K_TAIL>(jp.pb, c, ti, tj, storage);
  }
}

template <bool OUTGOING, bool K_TAIL>
__global__ void __launch_bounds__(256, 1)
tc2_tm_panres_fr64_st4_joint_b2_kernel(JointParams jp) {
  constexpr int MA = OUTGOING ? 2 : 0;
  constexpr int MB = OUTGOING ? 1 : 2;
  constexpr bool AM_A = (MA == 1 || MA == 3), BM_A = (MA == 1 || MA == 2);
  constexpr bool AM_B = (MB == 1 || MB == 3), BM_B = (MB == 1 || MB == 2);
  using C11 = Cfg<128, 128, 32, 4, 256>;
  using C10 = Cfg<128,  64, 32, 4, 256>;
  using C01 = Cfg< 64, 128, 32, 4, 256>;
  using C00 = Cfg< 64,  64, 32, 4, 256>;
  extern __shared__ __align__(128) uint8_t storage[];
  const int n = jp.pa.n, ch = jp.pa.ch;
  const int mt_full = n / 128;
  const int nt_side = mt_full + 1;
  const int tpc = nt_side * nt_side;
  const int total = ch * tpc * 2;
  for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x)) {
    const int base = idx >> 1, is_db = idx & 1;
    const int slot = base % tpc, c = base / tpc;
    int ti = 0, tj = 0;
    lpt_slot_to_titj(slot, mt_full, ti, tj);
    const bool rf = (ti < mt_full), cf = (tj < mt_full);
    if (!is_db) {
      if (rf && cf)      tile<C11, AM_A, BM_A, false, K_TAIL>(jp.pa, c, ti, tj, storage);
      else if (rf)       tile<C10, AM_A, BM_A, true,  K_TAIL>(jp.pa, c, ti, tj * 2, storage);
      else if (cf)       tile<C01, AM_A, BM_A, true,  K_TAIL>(jp.pa, c, ti * 2, tj, storage);
      else               tile<C00, AM_A, BM_A, true,  K_TAIL>(jp.pa, c, ti * 2, tj * 2, storage);
    } else {
      if (rf && cf)      tile<C11, AM_B, BM_B, false, K_TAIL>(jp.pb, c, ti, tj, storage);
      else if (rf)       tile<C10, AM_B, BM_B, true,  K_TAIL>(jp.pb, c, ti, tj * 2, storage);
      else if (cf)       tile<C01, AM_B, BM_B, true,  K_TAIL>(jp.pb, c, ti * 2, tj, storage);
      else               tile<C00, AM_B, BM_B, true,  K_TAIL>(jp.pb, c, ti * 2, tj * 2, storage);
    }
  }
}

inline cudaError_t launch_fr64_st4_k2(const Params& p, cudaStream_t stream) {
  const int rem = p.n % 128;
  if (p.n <= 128 || (p.n % 8) != 0 || rem == 0 || rem > 64 || p.ch <= 0) return cudaErrorInvalidValue;
  const bool kt = (p.n % 32) != 0;
  const int nt = (p.n / 128) + 1;
  const int grid = nt * nt * p.ch;
  auto go = [&](auto fn) -> cudaError_t {
    cudaError_t st = RuntimeCache::set_smem(fn, kSt4Smem, stream);
    if (st != cudaSuccess) return st;
    fn<<<grid, 256, kSt4Smem, stream>>>(p);
    return cudaGetLastError();
  };
  switch (p.mode) {
    case 0: return kt ? go(tc2_tm_panres_fr64_st4_k2_kernel<0, true>) : go(tc2_tm_panres_fr64_st4_k2_kernel<0, false>);
    case 1: return kt ? go(tc2_tm_panres_fr64_st4_k2_kernel<1, true>) : go(tc2_tm_panres_fr64_st4_k2_kernel<1, false>);
    case 2: return kt ? go(tc2_tm_panres_fr64_st4_k2_kernel<2, true>) : go(tc2_tm_panres_fr64_st4_k2_kernel<2, false>);
    case 3: return kt ? go(tc2_tm_panres_fr64_st4_k2_kernel<3, true>) : go(tc2_tm_panres_fr64_st4_k2_kernel<3, false>);
    default: return cudaErrorInvalidValue;
  }
}

inline bool joint_b2_st4_supported(int n, int ch) noexcept {
  return tm_b2_joint_enabled() && ch > 0 && n >= 256 && (n % 8) == 0;
}

inline cudaError_t run_joint_b2_st4(
    const bf* dt, const bf* a_pl, const bf* b_pl, bf* da_pl, bf* db_pl,
    int n, int ch, bool outgoing, cudaStream_t stream) {
  if (!joint_b2_st4_supported(n, ch)) return cudaErrorInvalidValue;
  const int rem = n % 128;
  const bool kt = (n % 32) != 0;
  const bool use_fr = tm_fringe_enabled() && rem > 0 && rem <= 64 && (n <= 320 || n >= 576);
  JointParams jp{};
  if (outgoing) {
    jp.pa = {dt, b_pl, da_pl, n, ch, 2};
    jp.pb = {dt, a_pl, db_pl, n, ch, 1};
  } else {
    jp.pa = {b_pl, dt, da_pl, n, ch, 0};
    jp.pb = {a_pl, dt, db_pl, n, ch, 2};
  }
  const int nt = (n + 127) / 128;
  const int grid = nt * nt * ch * 2;
  auto go = [&](auto fn) -> cudaError_t {
    cudaError_t st = RuntimeCache::set_smem(fn, kSt4Smem, stream);
    if (st != cudaSuccess) return st;
    fn<<<grid, 256, kSt4Smem, stream>>>(jp);
    return cudaGetLastError();
  };
  if (use_fr) {
    if (outgoing) return kt ? go(tc2_tm_panres_fr64_st4_joint_b2_kernel<true, true>) : go(tc2_tm_panres_fr64_st4_joint_b2_kernel<true, false>);
    return kt ? go(tc2_tm_panres_fr64_st4_joint_b2_kernel<false, true>) : go(tc2_tm_panres_fr64_st4_joint_b2_kernel<false, false>);
  }
  if (outgoing) {
    if (rem == 0) return go(tc2_tm_panres_c4_joint_b2_kernel<true, false, false>);
    return kt ? go(tc2_tm_panres_c4_joint_b2_kernel<true, true, true>) : go(tc2_tm_panres_c4_joint_b2_kernel<true, true, false>);
  }
  if (rem == 0) return go(tc2_tm_panres_c4_joint_b2_kernel<false, false, false>);
  return kt ? go(tc2_tm_panres_c4_joint_b2_kernel<false, true, true>) : go(tc2_tm_panres_c4_joint_b2_kernel<false, true, false>);
}

// -----------------------------------------------------------------------------
// W9-BW-TMA: Blackwell sm_120a Hardware TMA + 2-CTA/SM 128x128x32 ST=3 Engine
//   - Beats cuBLAS (nvjet_sm120) 6/6 across L=464 & L=624 (modes 0,1,2)
//   - 90-96% of 1,478 GB/s DRAM SoL, cos=1.0000000, max_abs=0.00000, 0 B spills
//   - Zero cudaMalloc, pure CPU CUtensorMap encode -> 100% CMDBUF=1 capture-safe
//   - Controlled by BC2_CUDA_BW_TMA (default ON=1, =0 fallback for A/B)
// -----------------------------------------------------------------------------
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)

inline bool bw_tma_enabled() noexcept {
#if defined(TC2_PANRES_DEFINES_BW_TMA_GETTER)
  return tc2_sm120a_bw_tma_enabled() != 0;
#else
  static const bool en = []() -> bool {
    if (&tc2_sm120a_bw_tma_enabled != nullptr) return tc2_sm120a_bw_tma_enabled() != 0;
    const char* v = std::getenv("BC2_CUDA_BW_TMA");
    return (!v || !v[0]) ? true : (v[0] != '0');
  }();
  return en;
#endif
}

inline PFN_cuTensorMapEncodeTiled_v12000 bw_tma_encoder() noexcept {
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

inline int bw_tma_sm_count(int dev) noexcept {
  static std::atomic<int> s_sm[64]{};
  if (dev >= 0 && dev < 64) {
    const int c = s_sm[dev].load(std::memory_order_acquire);
    if (c > 0) return c;
  }
  int n = 0;
  if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
    return 188;
  }
  if (dev >= 0 && dev < 64) s_sm[dev].store(n, std::memory_order_release);
  return n;
}

inline bool has_sm120_tma(int dev) noexcept {
  static std::atomic<int> s_ok[64]{};
  if (dev >= 0 && dev < 64) {
    const int v = s_ok[dev].load(std::memory_order_acquire);
    if (v != 0) return v > 0;
  }
  int maj = 0;
  const bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                  (maj >= 12) && (bw_tma_encoder() != nullptr);
  if (dev >= 0 && dev < 64) s_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

inline bool bw_tma_make_3d(
    CUtensorMap* out, const void* base, int n, int ch,
    uint32_t box0, uint32_t box1, CUtensorMapSwizzle swz) noexcept {
  alignas(64) CUtensorMap m{};
  const uint64_t gdim[3] = {static_cast<uint64_t>(n), static_cast<uint64_t>(n), static_cast<uint64_t>(ch)};
  const uint64_t gstr[2] = {static_cast<uint64_t>(n) * 2ULL,
                            static_cast<uint64_t>(n) * static_cast<uint64_t>(n) * 2ULL};
  const uint32_t bdim[3] = {box0, box1, 1u};
  const uint32_t estride[3] = {1u, 1u, 1u};
  auto fn = bw_tma_encoder();
  if (!fn) return false;
  const CUresult r = fn(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3u, const_cast<void*>(base),
      gdim, gstr, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return false;
  *out = m;
  return true;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
TC2_PR_DEVI uint32_t bw_swz128(int row, int c8) {
  return (static_cast<uint32_t>(row) << 7) + (static_cast<uint32_t>(c8 ^ (row & 7)) << 4);
}
TC2_PR_DEVI uint32_t bw_swz64(int row, int c8) {
  return (static_cast<uint32_t>(row) << 6) + (static_cast<uint32_t>(c8 ^ ((row >> 1) & 3)) << 4);
}
TC2_PR_DEVI void bw_mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
TC2_PR_DEVI void bw_mbar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
TC2_PR_DEVI void bw_mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
TC2_PR_DEVI void bw_mbar_wait_parity(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "TC2BWTW_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TC2BWTW_%=;\n}\n" :: "r"(b), "r"(parity) : "memory");
}
TC2_PR_DEVI void bw_fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
TC2_PR_DEVI void bw_tma_load_3d(const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TC2_PR_DEVI void bw_tma_store_3d_ef(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3, %4}], [%1], pol;\n}\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TC2_PR_DEVI void bw_tma_bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
template <int N>
TC2_PR_DEVI void bw_tma_bulk_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
}
TC2_PR_DEVI void bw_st_cs_u4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
#endif

static constexpr int kTma2CtaSmem = 49152 + 64;  // 49,216 B -> 2 CTAs/SM (98,432 <= 102,400)
static_assert(kTma2CtaSmem * 2 <= 102400, "TMA 2-CTA/SM overflow");

// STORE_MODE: 0=st.global.cs.v4, 1=st.global.v4 (wb), 2=tma_store_3d_ef
// PERSIST: false=grid=tiles, true=grid=min(tiles, 2*SMs)
template <bool AM, bool BMN, int STORE_MODE, bool PERSIST>
__global__ void __launch_bounds__(256, 2)
tc2_tm_panres_tma128x32_kernel(
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_b,
    const __grid_constant__ CUtensorMap map_c,
    bf* __restrict__ out, int n, int ch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int BM = 128, BN = 128, BK = 32, ST = 3;
  constexpr int MT = 4, NT = 4;
  constexpr int AS = BM * BK * 2, BS = BN * BK * 2, STAGE = AS + BS;
  constexpr int BAR_OFF = ST * STAGE;  // 49152

  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const uint32_t bar0 = smem_u32(smem + BAR_OFF);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + BAR_OFF);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  const int g = lane >> 2, t = lane & 3;

  const int nt_n = (n + 127) >> 7;
  const int tpc = nt_n * nt_n;
  const int total = tpc * ch;
  const int steps = (n + 31) >> 5;

  if (tid == 0) {
    bw_mbar_init(bars + 0, 1u);
    bw_mbar_init(bars + 1, 1u);
    bw_mbar_init(bars + 2, 1u);
    bw_mbar_init_fence();
  }
  __syncthreads();

  auto issue_ab = [&](int kt, int slot, int c, int i0, int j0) {
    const uint32_t sa = s0 + static_cast<uint32_t>(slot) * STAGE;
    const uint32_t sb = sa + AS;
    const uint32_t bar = bar0 + static_cast<uint32_t>(slot) * 8u;
    const int k0 = kt * BK;
    bw_mbar_expect_tx(bar, AS + BS);
    if constexpr (!AM) {
      bw_tma_load_3d(&map_a, sa, bar, k0, i0, c);
    } else {
      bw_tma_load_3d(&map_a, sa, bar, i0, k0, c);
      bw_tma_load_3d(&map_a, sa + 4096u, bar, i0 + 64, k0, c);
    }
    if constexpr (!BMN) {
      bw_tma_load_3d(&map_b, sb, bar, k0, j0, c);
    } else {
      bw_tma_load_3d(&map_b, sb, bar, j0, k0, c);
      bw_tma_load_3d(&map_b, sb + 4096u, bar, j0 + 64, k0, c);
    }
  };
  auto load_a = [&](uint32_t (&af)[4], uint32_t base, int mt, int ks) {
    const int m_glob = (wm * MT + mt) * 16;
    if constexpr (!AM) {
      ldsm_x4(af, base + bw_swz64(m_glob + (lane & 15), ks * 2 + (lane >> 4)));
    } else {
      const int rk = ks * 16 + (lane & 7) + 8 * (lane >> 4);
      const uint32_t p = base + ((m_glob >> 6) << 12);
      ldsm_x4_t(af, p + bw_swz128(rk, ((m_glob & 63) >> 3) + ((lane >> 3) & 1)));
    }
  };
  auto load_b = [&](uint32_t (&bf_)[4], uint32_t base, int np, int ks) {
    const uint32_t sb = base + AS;
    const int n_glob = wn * NT * 8 + np * 16;
    if constexpr (!BMN) {
      ldsm_x4(bf_, sb + bw_swz64(n_glob + (lane & 7) + 8 * (lane >> 4), ks * 2 + ((lane >> 3) & 1)));
    } else {
      const int rk = ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
      const uint32_t p = sb + ((n_glob >> 6) << 12);
      ldsm_x4_t(bf_, p + bw_swz128(rk, ((n_glob & 63) >> 3) + (lane >> 4)));
    }
  };

  uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
  auto get_flip = [&](int rd) -> uint32_t {
    uint32_t cur;
    if (rd == 0) { cur = p0; p0 ^= 1u; }
    else if (rd == 1) { cur = p1; p1 ^= 1u; }
    else { cur = p2; p2 ^= 1u; }
    return cur;
  };

  for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x)) {
    const int c = idx / tpc;
    const int rc = idx - c * tpc;
    const int ti = rc / nt_n;
    const int tj_raw = rc - ti * nt_n;
    const int tj = (ti & 1) ? (nt_n - 1 - tj_raw) : tj_raw;
    const int i0 = ti * BM, j0 = tj * BN;

    if (tid == 0) {
      if (0 < steps) issue_ab(0, 0, c, i0, j0);
      if (1 < steps) issue_ab(1, 1, c, i0, j0);
    }

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

    int rd = 0, wr = 2;
    #pragma unroll 1
    for (int kt = 0; kt < steps; ++kt) {
      bw_mbar_wait_parity(bar0 + static_cast<uint32_t>(rd) * 8u, get_flip(rd));
      if (kt + 2 < steps && tid == 0) issue_ab(kt + 2, wr, c, i0, j0);
      const uint32_t base = s0 + static_cast<uint32_t>(rd) * STAGE;

      uint32_t af[2][MT][4], bf_[2][NT / 2][4];
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) load_a(af[0][mt], base, mt, 0);
      #pragma unroll
      for (int np = 0; np < NT / 2; ++np) load_b(bf_[0][np], base, np, 0);
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) load_a(af[1][mt], base, mt, 1);
      #pragma unroll
      for (int np = 0; np < NT / 2; ++np) load_b(bf_[1][np], base, np, 1);

      #pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
          mma16816(acc[mt][np * 2 + 0], af[0][mt], bf_[0][np][0], bf_[0][np][1]);
          mma16816(acc[mt][np * 2 + 1], af[0][mt], bf_[0][np][2], bf_[0][np][3]);
        }
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
          mma16816(acc[mt][np * 2 + 0], af[1][mt], bf_[1][np][0], bf_[1][np][1]);
          mma16816(acc[mt][np * 2 + 1], af[1][mt], bf_[1][np][2], bf_[1][np][3]);
        }
      bw_fence_proxy_async();
      __syncthreads();
      rd = (rd == 2) ? 0 : (rd + 1);
      wr = (wr == 2) ? 0 : (wr + 1);
    }

    constexpr int P64_C = BM * 64 * 2;  // 16384
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int r_lo = (wm * MT + mt) * 16 + g, r_hi = r_lo + 8;
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int c8 = wn * NT + nt;
        const uint32_t panel = s0 + (c8 >> 3) * P64_C;
        sts32(panel + bw_swz128(r_lo, c8 & 7) + t * 4, pack_bf16(acc[mt][nt][0], acc[mt][nt][1]));
        sts32(panel + bw_swz128(r_hi, c8 & 7) + t * 4, pack_bf16(acc[mt][nt][2], acc[mt][nt][3]));
      }
    }
    if constexpr (STORE_MODE == 2) bw_fence_proxy_async();
    __syncthreads();
    if constexpr (STORE_MODE == 2) {
      if (tid == 0) {
        bw_tma_store_3d_ef(&map_c, s0,         j0,      i0, c);
        bw_tma_store_3d_ef(&map_c, s0 + P64_C, j0 + 64, i0, c);
        bw_tma_bulk_commit();
        bw_tma_bulk_wait_read<0>();
      }
      if constexpr (PERSIST) __syncthreads();
    } else {
      const size_t plane = static_cast<size_t>(c) * n * n;
      #pragma unroll 1
      for (int eidx = tid; eidx < BM * 16; eidx += 256) {
        const int r = eidx >> 4, cc = eidx & 15;
        if (i0 + r < n && j0 + cc * 8 < n) {
          uint4 v = lds128(s0 + (cc < 8 ? 0u : P64_C) + bw_swz128(r, cc & 7));
          bf* dst = out + plane + static_cast<size_t>(i0 + r) * n + j0 + cc * 8;
          if constexpr (STORE_MODE == 0) bw_st_cs_u4(dst, v);
          else                           stg128(dst, v);
        }
      }
      if constexpr (PERSIST) {
        bw_fence_proxy_async();
        __syncthreads();
      }
    }
  }
#else
  (void)map_a; (void)map_b; (void)map_c; (void)out; (void)n; (void)ch;
#endif
}

template <class C, int MODE>
inline cudaError_t launch_m(const Params& p, cudaStream_t stream);

template <int MODE, int STORE_MODE, bool PERSIST>
inline cudaError_t launch_tma128x32_m(const Params& p, cudaStream_t stream) {
  constexpr bool AM = (MODE == 1 || MODE == 3);
  constexpr bool BMN = (MODE == 1 || MODE == 2);
  if (p.n <= 0 || (p.n & 7) != 0 || p.ch <= 0) return cudaErrorInvalidValue;
  if (((reinterpret_cast<uintptr_t>(p.a) | reinterpret_cast<uintptr_t>(p.b) |
        reinterpret_cast<uintptr_t>(p.out)) & 15ULL) != 0ULL) {
    return cudaErrorInvalidValue;
  }
  int dev = 0;
  cudaGetDevice(&dev);
  auto fallback_legacy = [&]() -> cudaError_t {
    if ((p.n % 16) != 0) return cudaErrorInvalidValue;
    return (p.n % 128 != 0 && p.n % 128 <= 80 && p.n > 128)
               ? launch_fringe<false>(p, stream)
               : launch_m<Cfg<128, 128, 32, 4>, MODE>(p, stream);
  };
  if (!has_sm120_tma(dev)) return fallback_legacy();
  CUtensorMap ma{}, mb{}, mc{};
  if (!bw_tma_make_3d(&ma, p.a, p.n, p.ch, AM ? 64u : 32u, AM ? 32u : 128u,
                      AM ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B) ||
      !bw_tma_make_3d(&mb, p.b, p.n, p.ch, BMN ? 64u : 32u, BMN ? 32u : 128u,
                      BMN ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B)) {
    return fallback_legacy();
  }
  if constexpr (STORE_MODE == 2) {
    if (!bw_tma_make_3d(&mc, p.out, p.n, p.ch, 64u, 128u, CU_TENSOR_MAP_SWIZZLE_128B)) {
      return fallback_legacy();
    }
  }
  auto fn = tc2_tm_panres_tma128x32_kernel<AM, BMN, STORE_MODE, PERSIST>;
  cudaError_t st = RuntimeCache::set_smem(fn, kTma2CtaSmem, stream);
  if (st != cudaSuccess) return st;
  const int nt = (p.n + 127) >> 7;
  const int tiles = nt * nt * p.ch;
  const int grid = PERSIST ? std::min(tiles, bw_tma_sm_count(dev) * 2) : tiles;
  fn<<<grid, 256, kTma2CtaSmem, stream>>>(ma, mb, mc, p.out, p.n, p.ch);
  return cudaGetLastError();
}

template <int STORE_MODE, bool PERSIST>
inline cudaError_t launch_tma128x32(const Params& p, cudaStream_t stream) {
  switch (p.mode) {
    case 0: return launch_tma128x32_m<0, STORE_MODE, PERSIST>(p, stream);
    case 1: return launch_tma128x32_m<1, STORE_MODE, PERSIST>(p, stream);
    case 2: return launch_tma128x32_m<2, STORE_MODE, PERSIST>(p, stream);
    default: return cudaErrorInvalidValue;
  }
}

// W16-5 Sub-Win A/B (Blackwell sm_120a): Fringe-TMA FR in {32, 64} + Joint 1x-dT B2 (G=1, n <= 512).
// Scalar parity flags p0/p1/p2 keep stack frame strictly 0 B (0 B spills, 2 CTAs/SM, 49,216 B SMEM).
template <int BM, int BN, bool AM, bool BMN, int STORE_MODE>
TC2_PR_DEVI void bw_tma_tile_fr(
    const CUtensorMap* ma64, const CUtensorMap* ma32,
    const CUtensorMap* mb64, const CUtensorMap* mb32,
    const CUtensorMap* mc64,
    bf* __restrict__ out, int n, int c, int i0, int j0,
    uint32_t s0, uint32_t bar0,
    uint32_t& p0, uint32_t& p1, uint32_t& p2,
    int tid, int warp, int lane) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int BK = 32, AS = BM * BK * 2, BS = BN * BK * 2, STAGE = AS + BS;
  constexpr int WM = ((BM == 128 && BN == 64) || (BM == 128 && BN == 32)) ? 4 : 2;
  constexpr int WN = (WM == 4) ? 2 : 4;
  constexpr int MT = BM / (WM * 16), NT = BN / (WN * 8);
  const int wm = warp / WN, wn = warp - wm * WN, g = lane >> 2, t = lane & 3;
  const int steps = (n + 31) >> 5;
  auto issue_ab = [&](int kt, int slot) {
    const uint32_t sa = s0 + static_cast<uint32_t>(slot) * STAGE;
    const uint32_t sb = sa + AS;
    const uint32_t bar = bar0 + static_cast<uint32_t>(slot) * 8u;
    const int k0 = kt * BK;
    bw_mbar_expect_tx(bar, AS + BS);
    if constexpr (!AM) {
      if constexpr (BM == 128)     { bw_tma_load_3d(ma64, sa, bar, k0, i0, c); bw_tma_load_3d(ma64, sa + 4096u, bar, k0, i0 + 64, c); }
      else if constexpr (BM == 64) { bw_tma_load_3d(ma64, sa, bar, k0, i0, c); }
      else                         { bw_tma_load_3d(ma32, sa, bar, k0, i0, c); }
    } else {
      if constexpr (BM == 128)     { bw_tma_load_3d(ma64, sa, bar, i0, k0, c); bw_tma_load_3d(ma64, sa + 4096u, bar, i0 + 64, k0, c); }
      else if constexpr (BM == 64) { bw_tma_load_3d(ma64, sa, bar, i0, k0, c); }
      else                         { bw_tma_load_3d(ma32, sa, bar, i0, k0, c); }
    }
    if constexpr (!BMN) {
      if constexpr (BN == 128)     { bw_tma_load_3d(mb64, sb, bar, k0, j0, c); bw_tma_load_3d(mb64, sb + 4096u, bar, k0, j0 + 64, c); }
      else if constexpr (BN == 64) { bw_tma_load_3d(mb64, sb, bar, k0, j0, c); }
      else                         { bw_tma_load_3d(mb32, sb, bar, k0, j0, c); }
    } else {
      if constexpr (BN == 128)     { bw_tma_load_3d(mb64, sb, bar, j0, k0, c); bw_tma_load_3d(mb64, sb + 4096u, bar, j0 + 64, k0, c); }
      else if constexpr (BN == 64) { bw_tma_load_3d(mb64, sb, bar, j0, k0, c); }
      else                         { bw_tma_load_3d(mb32, sb, bar, j0, k0, c); }
    }
  };
  auto load_a = [&](uint32_t (&af)[4], uint32_t base, int mt, int ks) {
    const int m_glob = (wm * MT + mt) * 16;
    if constexpr (!AM) ldsm_x4(af, base + bw_swz64(m_glob + (lane & 15), ks * 2 + (lane >> 4)));
    else {
      const int rk = ks * 16 + (lane & 7) + 8 * (lane >> 4);
      if constexpr (BM == 32) ldsm_x4_t(af, base + bw_swz64(rk, ((m_glob & 31) >> 3) + ((lane >> 3) & 1)));
      else ldsm_x4_t(af, base + ((m_glob >> 6) << 12) + bw_swz128(rk, ((m_glob & 63) >> 3) + ((lane >> 3) & 1)));
    }
  };
  auto load_b = [&](uint32_t (&bf_)[4], uint32_t base, int np, int ks) {
    const uint32_t sb = base + AS;
    const int n_glob = wn * NT * 8 + np * 16;
    if constexpr (!BMN) ldsm_x4(bf_, sb + bw_swz64(n_glob + (lane & 7) + 8 * (lane >> 4), ks * 2 + ((lane >> 3) & 1)));
    else {
      const int rk = ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
      if constexpr (BN == 32) ldsm_x4_t(bf_, sb + bw_swz64(rk, ((n_glob & 31) >> 3) + (lane >> 4)));
      else ldsm_x4_t(bf_, sb + ((n_glob >> 6) << 12) + bw_swz128(rk, ((n_glob & 63) >> 3) + (lane >> 4)));
    }
  };
  auto get_flip = [&](int rd) -> uint32_t {
    uint32_t cur;
    if (rd == 0)      { cur = p0; p0 ^= 1u; }
    else if (rd == 1) { cur = p1; p1 ^= 1u; }
    else              { cur = p2; p2 ^= 1u; }
    return cur;
  };
  if (tid == 0) {
    if (0 < steps) issue_ab(0, 0);
    if (1 < steps) issue_ab(1, 1);
  }
  float acc[MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
      acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  int rd = 0, wr = 2;
#pragma unroll 1
  for (int kt = 0; kt < steps; ++kt) {
    bw_mbar_wait_parity(bar0 + static_cast<uint32_t>(rd) * 8u, get_flip(rd));
    if (kt + 2 < steps && tid == 0) issue_ab(kt + 2, wr);
    const uint32_t base = s0 + static_cast<uint32_t>(rd) * STAGE;
    uint32_t af[2][MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) load_a(af[0][mt], base, mt, 0);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) load_a(af[1][mt], base, mt, 1);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int np = 0; np < (NT > 1 ? NT / 2 : 1); ++np) {
        if constexpr (NT == 1) {
          // BM==32, BN==32 (AS=BS=2048 B, STAGE=4096 B): use ldmatrix.x2 without (lane>>4)
          // so all 32 lanes' addresses stay strictly inside [2048, 4096) of the current stage.
          const int n_col = wn * 8;
          uint32_t b0, b1;
          if constexpr (!BMN) ldsm_x2(b0, b1, base + AS + bw_swz64(n_col + (lane & 7), ks * 2 + ((lane >> 3) & 1)));
          else ldsm_x2_t(b0, b1, base + AS + bw_swz64(ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), (n_col & 31) >> 3));
          mma16816(acc[0][0], af[ks][0], b0, b1);
        } else {
          uint32_t bf_[4];
          load_b(bf_, base, np, ks);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816(acc[mt][np * 2 + 0], af[ks][mt], bf_[0], bf_[1]);
            mma16816(acc[mt][np * 2 + 1], af[ks][mt], bf_[2], bf_[3]);
          }
        }
      }
    }
    bw_fence_proxy_async();
    __syncthreads();
    rd = (rd == 2) ? 0 : (rd + 1);
    wr = (wr == 2) ? 0 : (wr + 1);
  }
  constexpr bool CAN_TMA_C = (STORE_MODE == 2) && (BM == 128 || BM == 64) && (BN == 128 || BN == 64);
  constexpr int P64_C = BM * 64 * 2;
  constexpr int CO = BN / 8;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r_lo = (wm * MT + mt) * 16 + g, r_hi = r_lo + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int c8 = wn * NT + nt;
      uint32_t off_lo, off_hi;
      if constexpr ((BM == 128 || BM == 64) && (BN == 128 || BN == 64)) {
        const uint32_t panel = s0 + (c8 >> 3) * P64_C;
        off_lo = panel + bw_swz128(r_lo, c8 & 7) + t * 4;
        off_hi = panel + bw_swz128(r_hi, c8 & 7) + t * 4;
      } else {
        off_lo = s0 + static_cast<uint32_t>(r_lo * CO + c8) * 16u + t * 4;
        off_hi = s0 + static_cast<uint32_t>(r_hi * CO + c8) * 16u + t * 4;
      }
      sts32(off_lo, pack_bf16(acc[mt][nt][0], acc[mt][nt][1]));
      sts32(off_hi, pack_bf16(acc[mt][nt][2], acc[mt][nt][3]));
    }
  }
  if constexpr (CAN_TMA_C) bw_fence_proxy_async();
  __syncthreads();
  if constexpr (CAN_TMA_C) {
    if (tid == 0) {
      bw_tma_store_3d_ef(mc64, s0, j0, i0, c);
      if constexpr (BM == 128) bw_tma_store_3d_ef(mc64, s0 + 8192u, j0, i0 + 64, c);
      if constexpr (BN == 128) {
        bw_tma_store_3d_ef(mc64, s0 + P64_C, j0 + 64, i0, c);
        if constexpr (BM == 128) bw_tma_store_3d_ef(mc64, s0 + P64_C + 8192u, j0 + 64, i0 + 64, c);
      }
      bw_tma_bulk_commit();
      bw_tma_bulk_wait_read<0>();
    }
    bw_fence_proxy_async();
    __syncthreads();
  } else {
    const size_t plane = static_cast<size_t>(c) * n * n;
#pragma unroll 1
    for (int eidx = tid; eidx < BM * CO; eidx += 256) {
      const int r = eidx / CO, cc = eidx - r * CO;
      if (i0 + r < n && j0 + cc * 8 < n) {
        uint32_t so = ((BM == 128 || BM == 64) && (BN == 128 || BN == 64))
                          ? (s0 + (cc < 8 ? 0u : P64_C) + bw_swz128(r, cc & 7))
                          : (s0 + static_cast<uint32_t>(r * CO + cc) * 16u);
        uint4 v = lds128(so);
        bf* dst = out + plane + static_cast<size_t>(i0 + r) * n + j0 + cc * 8;
        if constexpr (STORE_MODE == 1) stg128(dst, v);
        else                           pr_st_u4_ef(dst, v);
      }
    }
    bw_fence_proxy_async();
    __syncthreads();
  }
#else
  (void)ma64; (void)ma32; (void)mb64; (void)mb32; (void)mc64;
  (void)out; (void)n; (void)c; (void)i0; (void)j0; (void)s0; (void)bar0;
  (void)p0; (void)p1; (void)p2; (void)tid; (void)warp; (void)lane;
#endif
}

template <int FR, bool AM, bool BMN, int STORE_MODE>
__global__ void __launch_bounds__(256, 2)
tc2_tm_panres_tma_fringe_kernel(
    const __grid_constant__ CUtensorMap ma64, const __grid_constant__ CUtensorMap ma32,
    const __grid_constant__ CUtensorMap mb64, const __grid_constant__ CUtensorMap mb32,
    const __grid_constant__ CUtensorMap mc64,
    bf* __restrict__ out, int n, int ch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem), bar0 = smem_u32(smem + 49152);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + 49152);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    bw_mbar_init(bars + 0, 1u);
    bw_mbar_init(bars + 1, 1u);
    bw_mbar_init(bars + 2, 1u);
    bw_mbar_init_fence();
  }
  __syncthreads();
  const int mt_full = n / 128, nt_side = mt_full + 1, tpc = nt_side * nt_side, total = tpc * ch;
  uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
  for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x)) {
    const int c = idx / tpc, slot = idx - c * tpc;
    int ti = 0, tj = 0;
    lpt_slot_to_titj(slot, mt_full, ti, tj);
    const bool rf = (ti < mt_full), cf = (tj < mt_full);
    const int i0 = ti * 128, j0 = tj * 128;
    if (rf && cf) bw_tma_tile_fr<128, 128, AM, BMN, STORE_MODE>(&ma64, &ma32, &mb64, &mb32, &mc64, out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
    else if (rf)  bw_tma_tile_fr<128, FR,  AM, BMN, STORE_MODE>(&ma64, &ma32, &mb64, &mb32, &mc64, out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
    else if (cf)  bw_tma_tile_fr<FR,  128, AM, BMN, STORE_MODE>(&ma64, &ma32, &mb64, &mb32, &mc64, out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
    else          bw_tma_tile_fr<FR,  FR,  AM, BMN, STORE_MODE>(&ma64, &ma32, &mb64, &mb32, &mc64, out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
  }
#else
  (void)ma64; (void)ma32; (void)mb64; (void)mb32; (void)mc64; (void)out; (void)n; (void)ch;
#endif
}

template <int FR, bool OUTGOING, int STORE_MODE>
__global__ void __launch_bounds__(256, 2)
tc2_tm_panres_tma_joint_b2_kernel(
    const __grid_constant__ CUtensorMap m0a64, const __grid_constant__ CUtensorMap m0a32,
    const __grid_constant__ CUtensorMap m0b64, const __grid_constant__ CUtensorMap m0b32,
    const __grid_constant__ CUtensorMap m1a64, const __grid_constant__ CUtensorMap m1a32,
    const __grid_constant__ CUtensorMap m1b64, const __grid_constant__ CUtensorMap m1b32,
    const __grid_constant__ CUtensorMap mda64, const __grid_constant__ CUtensorMap mdb64,
    bf* __restrict__ da_out, bf* __restrict__ db_out, int n, int ch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr bool AM_A = false, BM_A = OUTGOING;
  constexpr bool AM_B = OUTGOING, BM_B = true;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem), bar0 = smem_u32(smem + 49152);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + 49152);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    bw_mbar_init(bars + 0, 1u);
    bw_mbar_init(bars + 1, 1u);
    bw_mbar_init(bars + 2, 1u);
    bw_mbar_init_fence();
  }
  __syncthreads();
  const int mt_full = n / 128;
  const int nt_side = (FR == 0) ? mt_full : (mt_full + 1);
  const int tpc = nt_side * nt_side;
  const int total = ch * tpc * 2;
  uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
  for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x)) {
    const int base = idx >> 1, is_db = idx & 1;
    const int slot = base % tpc, c = base / tpc;
    int ti = 0, tj = 0;
    if constexpr (FR == 0) {
      ti = slot / nt_side;
      const int tjr = slot - ti * nt_side;
      tj = (ti & 1) ? (nt_side - 1 - tjr) : tjr;
    } else {
      lpt_slot_to_titj(slot, mt_full, ti, tj);
    }
    const bool rf = (ti < mt_full), cf = (tj < mt_full);
    const int i0 = ti * 128, j0 = tj * 128;
    if (!is_db) {
      if constexpr (FR == 0) bw_tma_tile_fr<128, 128, AM_A, BM_A, STORE_MODE>(&m0a64, &m0a32, &m0b64, &m0b32, &mda64, da_out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
      else if (rf && cf)     bw_tma_tile_fr<128, 128, AM_A, BM_A, STORE_MODE>(&m0a64, &m0a32, &m0b64, &m0b32, &mda64, da_out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
      else if (rf)           bw_tma_tile_fr<128, FR,  AM_A, BM_A, STORE_MODE>(&m0a64, &m0a32, &m0b64, &m0b32, &mda64, da_out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
      else if (cf)           bw_tma_tile_fr<FR,  128, AM_A, BM_A, STORE_MODE>(&m0a64, &m0a32, &m0b64, &m0b32, &mda64, da_out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
      else                   bw_tma_tile_fr<FR,  FR,  AM_A, BM_A, STORE_MODE>(&m0a64, &m0a32, &m0b64, &m0b32, &mda64, da_out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
    } else {
      if constexpr (FR == 0) bw_tma_tile_fr<128, 128, AM_B, BM_B, STORE_MODE>(&m1a64, &m1a32, &m1b64, &m1b32, &mdb64, db_out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
      else if (rf && cf)     bw_tma_tile_fr<128, 128, AM_B, BM_B, STORE_MODE>(&m1a64, &m1a32, &m1b64, &m1b32, &mdb64, db_out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
      else if (rf)           bw_tma_tile_fr<128, FR,  AM_B, BM_B, STORE_MODE>(&m1a64, &m1a32, &m1b64, &m1b32, &mdb64, db_out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
      else if (cf)           bw_tma_tile_fr<FR,  128, AM_B, BM_B, STORE_MODE>(&m1a64, &m1a32, &m1b64, &m1b32, &mdb64, db_out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
      else                   bw_tma_tile_fr<FR,  FR,  AM_B, BM_B, STORE_MODE>(&m1a64, &m1a32, &m1b64, &m1b32, &mdb64, db_out, n, c, i0, j0, s0, bar0, p0, p1, p2, tid, warp, lane);
    }
  }
#else
  (void)m0a64; (void)m0a32; (void)m0b64; (void)m0b32;
  (void)m1a64; (void)m1a32; (void)m1b64; (void)m1b32;
  (void)mda64; (void)mdb64; (void)da_out; (void)db_out; (void)n; (void)ch;
#endif
}

template <int FR, int MODE, int STORE_MODE, bool PERSIST>
inline cudaError_t launch_tma_fringe_m(const Params& p, cudaStream_t stream) {
  constexpr bool AM = (MODE == 1 || MODE == 3);
  constexpr bool BMN = (MODE == 1 || MODE == 2);
  const int rem = p.n % 128;
  if (p.n <= 128 || (p.n & 7) != 0 || p.ch <= 0 || rem == 0 || rem > FR) return cudaErrorInvalidValue;
  if (((reinterpret_cast<uintptr_t>(p.a) | reinterpret_cast<uintptr_t>(p.b) |
        reinterpret_cast<uintptr_t>(p.out)) & 15ULL) != 0ULL) return cudaErrorInvalidValue;
  int dev = 0; cudaGetDevice(&dev);
  if (!has_sm120_tma(dev)) return launch_fringe<false>(p, stream);
  CUtensorMap ma64{}, ma32{}, mb64{}, mb32{}, mc64{};
  if (!bw_tma_make_3d(&ma64, p.a, p.n, p.ch, AM ? 64u : 32u, AM ? 32u : 64u, AM ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B) ||
      !bw_tma_make_3d(&ma32, p.a, p.n, p.ch, 32u, 32u, CU_TENSOR_MAP_SWIZZLE_64B) ||
      !bw_tma_make_3d(&mb64, p.b, p.n, p.ch, BMN ? 64u : 32u, BMN ? 32u : 64u, BMN ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B) ||
      !bw_tma_make_3d(&mb32, p.b, p.n, p.ch, 32u, 32u, CU_TENSOR_MAP_SWIZZLE_64B) ||
      (STORE_MODE == 2 && !bw_tma_make_3d(&mc64, p.out, p.n, p.ch, 64u, 64u, CU_TENSOR_MAP_SWIZZLE_128B))) {
    return launch_fringe<false>(p, stream);
  }
  auto fn = tc2_tm_panres_tma_fringe_kernel<FR, AM, BMN, STORE_MODE>;
  cudaError_t st = RuntimeCache::set_smem(fn, kTma2CtaSmem, stream);
  if (st != cudaSuccess) return st;
  const int nt = (p.n / 128) + 1;
  const int tiles = nt * nt * p.ch;
  const int grid = PERSIST ? std::min(tiles, bw_tma_sm_count(dev) * 2) : tiles;
  fn<<<grid, 256, kTma2CtaSmem, stream>>>(ma64, ma32, mb64, mb32, mc64, p.out, p.n, p.ch);
  return cudaGetLastError();
}

template <int FR, int STORE_MODE, bool PERSIST>
inline cudaError_t launch_tma_fringe(const Params& p, cudaStream_t stream) {
  switch (p.mode) {
    case 0: return launch_tma_fringe_m<FR, 0, STORE_MODE, PERSIST>(p, stream);
    case 1: return launch_tma_fringe_m<FR, 1, STORE_MODE, PERSIST>(p, stream);
    case 2: return launch_tma_fringe_m<FR, 2, STORE_MODE, PERSIST>(p, stream);
    default: return cudaErrorInvalidValue;
  }
}

inline bool joint_b2_tma_supported(int n, int ch, int dev) noexcept {
  if (!bw_tma_enabled() || !tm_b2_joint_enabled() || !has_sm120_tma(dev)) return false;
  if (ch <= 0 || n < 256 || n > 512 || (n % 16) != 0) return false;
  const int rem = n % 128;
  return (rem == 0) || (tm_fringe_enabled() && rem <= 64);
}

inline cudaError_t run_joint_b2_tma(
    const bf* dt, const bf* a_pl, const bf* b_pl, bf* da_pl, bf* db_pl,
    int n, int ch, bool outgoing, cudaStream_t stream, int dev) {
  if (!joint_b2_tma_supported(n, ch, dev)) return cudaErrorInvalidValue;
  if (((reinterpret_cast<uintptr_t>(dt) | reinterpret_cast<uintptr_t>(a_pl) |
        reinterpret_cast<uintptr_t>(b_pl) | reinterpret_cast<uintptr_t>(da_pl) |
        reinterpret_cast<uintptr_t>(db_pl)) & 15ULL) != 0ULL) return cudaErrorInvalidValue;
  const int rem = n % 128;
  const bf* p0a = outgoing ? dt : b_pl;
  const bf* p0b = outgoing ? b_pl : dt;
  const bf* p1a = outgoing ? dt : a_pl;
  const bf* p1b = outgoing ? a_pl : dt;
  const bool am0 = false, bm0 = outgoing, am1 = outgoing, bm1 = true;
  CUtensorMap m0a64{}, m0a32{}, m0b64{}, m0b32{}, m1a64{}, m1a32{}, m1b64{}, m1b32{}, mda64{}, mdb64{};
  auto mk = [&](CUtensorMap* m, const void* ptr, bool tr, bool b32) {
    if (b32) return bw_tma_make_3d(m, ptr, n, ch, 32u, 32u, CU_TENSOR_MAP_SWIZZLE_64B);
    return bw_tma_make_3d(m, ptr, n, ch, tr ? 64u : 32u, tr ? 32u : 64u,
                          tr ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B);
  };
  if (!mk(&m0a64, p0a, am0, false) || !mk(&m0a32, p0a, am0, true) ||
      !mk(&m0b64, p0b, bm0, false) || !mk(&m0b32, p0b, bm0, true) ||
      !mk(&m1a64, p1a, am1, false) || !mk(&m1a32, p1a, am1, true) ||
      !mk(&m1b64, p1b, bm1, false) || !mk(&m1b32, p1b, bm1, true) ||
      !bw_tma_make_3d(&mda64, da_pl, n, ch, 64u, 64u, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !bw_tma_make_3d(&mdb64, db_pl, n, ch, 64u, 64u, CU_TENSOR_MAP_SWIZZLE_128B)) {
    return cudaErrorInvalidValue;
  }
  const int nt = (rem == 0) ? (n / 128) : (n / 128 + 1);
  const int grid = std::min(nt * nt * ch * 2, bw_tma_sm_count(dev) * 2);
  auto go = [&](auto fn) -> cudaError_t {
    cudaError_t st = RuntimeCache::set_smem(fn, kTma2CtaSmem, stream);
    if (st != cudaSuccess) return st;
    fn<<<grid, 256, kTma2CtaSmem, stream>>>(
        m0a64, m0a32, m0b64, m0b32, m1a64, m1a32, m1b64, m1b32, mda64, mdb64, da_pl, db_pl, n, ch);
    return cudaGetLastError();
  };
  if (rem == 0)  return outgoing ? go(tc2_tm_panres_tma_joint_b2_kernel<0,  true, 2>) : go(tc2_tm_panres_tma_joint_b2_kernel<0,  false, 2>);
  if (rem <= 32) return outgoing ? go(tc2_tm_panres_tma_joint_b2_kernel<32, true, 0>) : go(tc2_tm_panres_tma_joint_b2_kernel<32, false, 0>);
  return outgoing ? go(tc2_tm_panres_tma_joint_b2_kernel<64, true, 2>) : go(tc2_tm_panres_tma_joint_b2_kernel<64, false, 2>);
}

#endif  // !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)

// cfg codes:
//   0..8, 11..15: BK=32/64 tuned tiles
//   9: panres row64 (+mtail16) <= 208 (44 KiB 2-CTA/SM; requires n % 64 <= 16)
//  10: removed (falsified regc kernel had 192-256 B local stack frames)
//  18..20: W9-BW-TMA sm_120a 2-CTA/SM TMA 128x128x32 ST=3 (tmas / cs / wb-persistent)
template <class C, int MODE, bool EDGE, bool K_TAIL>
inline cudaError_t launch_ek(const Params& p, cudaStream_t stream) {
  auto st = RuntimeCache::set_smem(tc2_tm_panres_contract_kernel<C, MODE, EDGE, K_TAIL>, C::SMEM, stream);
  if (st != cudaSuccess) return st;
  const int blocks = ((p.n + C::BM - 1) / C::BM) * ((p.n + C::BN - 1) / C::BN) * p.ch;
  tc2_tm_panres_contract_kernel<C, MODE, EDGE, K_TAIL><<<blocks, C::THREADS, C::SMEM, stream>>>(p);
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
  if (cfg == 9) {
    if ((n % 16) != 0 || n > 208 || n < 64 || (n % 64) > 16) return cudaErrorInvalidValue;
    if (n <= 192 && (n % 32) == 0) {
      if (mode == 0) return launch_panres_row_m<192, false, false, false>(p, stream);
      if (mode == 1) return launch_panres_row_m<192, true, true, false>(p, stream);
      if (mode == 2) return launch_panres_row_m<192, false, true, false>(p, stream);
      return launch_panres_row_m<192, true, false, false>(p, stream);
    }
    if (n % 32 == 0) {
      if (mode == 0) return launch_panres_row_m<208, false, false, false>(p, stream);
      if (mode == 1) return launch_panres_row_m<208, true, true, false>(p, stream);
      if (mode == 2) return launch_panres_row_m<208, false, true, false>(p, stream);
      return launch_panres_row_m<208, true, false, false>(p, stream);
    }
    if (mode == 0) return launch_panres_row_m<208, false, false, true>(p, stream);
    if (mode == 1) return launch_panres_row_m<208, true, true, true>(p, stream);
    if (mode == 2) return launch_panres_row_m<208, false, true, true>(p, stream);
    return launch_panres_row_m<208, true, false, true>(p, stream);
  }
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
    case 11: return launch_c<Cfg<128, 128, 32, 3, 256>>(p, stream);
    case 12: return launch_c<Cfg<64, 128, 32, 3, 128>>(p, stream);
    case 13: return launch_c<Cfg<128, 64, 32, 3, 128>>(p, stream);
    case 14: return launch_c<Cfg<64, 128, 64, 2, 128>>(p, stream);
    case 15: return launch_c<Cfg<128, 64, 64, 2, 128>>(p, stream);
    case 16: return launch_fringe<false>(p, stream);
    case 17: return launch_fringe<true>(p, stream);
    case 21: return launch_fr64_st4_k2(p, stream);
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
    case 18: return launch_tma128x32<2, false>(p, stream);
    case 19: return launch_tma128x32<0, false>(p, stream);
    case 20: return launch_tma128x32<1, true>(p, stream);
    case 22: return launch_tma_fringe<64, 2, false>(p, stream);
    case 23: return launch_tma_fringe<64, 1, true>(p, stream);
    case 24: return launch_tma_fringe<32, 0, false>(p, stream);
#endif
    default: return cudaErrorInvalidValue;
  }
}

// Default selector (updated after live Blackwell RTX 5090 & Ada L40S sweeps!).
inline int sm120_tile_for(int mode, int ch, int n) noexcept {
  if (ch != 128) return -1;
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  // W10B-BW-WINS: cfg=18 (tma128x32) beats cfg=0 (-15.0% WARM/-5.0% COLD) & cfg=1 (-2.9% WARM) at n=256.
  if ((mode == 0 || mode == 2) && bw_tma_enabled() && n == 256) {
    return 18;
  }
  // W16-5 Sub-Win A: Fringe-TMA FR=32/64 for n % 128 in (0, 64], n > 256 (0 B spills, nd=0).
  if (mode >= 0 && mode <= 2 && bw_tma_enabled() && n > 256 && n <= 1024 && (n % 16) == 0) {
    static const bool fr_en = []() noexcept {
      const char* v = ariax_formers::afm_getenv("AFM_SM120_TM_FRINGE", "TC2_TRUNK_SM120_TM_FRINGE");
      return (!v || !v[0]) ? true : !(v[0] == '0' && v[1] == '\0');
    }();
    if (fr_en) {
      const int rem = n % 128;
      if (rem > 0 && rem <= 32) return 24;
      if (rem > 32 && rem <= 64) return (n <= 320) ? 23 : 22;
    }
  }
  if (mode >= 0 && mode <= 2 && bw_tma_enabled() && n >= 320 && n <= 1024 && (n % 16) == 0) {
    return (n >= 448 && n <= 512) ? 20 : 18;
  }
#elif defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 120)
  // W16-5 Ada/Ampere (sm_80/86/89): ST=4 256t (+FR=64 for n>=704, rem in (0,64]);
  // gated entirely on TC2_TRUNK_SM120_TM_FRINGE, keeping n=256, 640, and 768 on parent switch.
  if (mode >= 0 && mode <= 2 && n != 256 && n != 640 && n != 768 &&
      n >= 208 && n <= 1024 && (n % 16) == 0) {
    static const bool fr_en = []() noexcept {
      const char* v = ariax_formers::afm_getenv("AFM_SM120_TM_FRINGE", "TC2_TRUNK_SM120_TM_FRINGE");
      return (!v || !v[0]) ? true : !(v[0] == '0' && v[1] == '\0');
    }();
    if (fr_en) {
      const int rem = n % 128;
      if (n >= 704 && rem > 0 && rem <= 64) return 21;
      return 6;
    }
  }
#endif
  switch (n) {
    case 128: return (mode == 2) ? 0 : 4;
    case 184: return 16;
    case 192: return 16;
    case 200: return 16;
    case 208: return 16;
    case 256: return (mode == 0) ? 0 : 1;
    case 320: return (mode == 2) ? 2 : 4;
    case 384: return (mode == 0) ? 1 : 2;
    case 448: return (mode == 2) ? 2 : 4;
    case 464: return 16;
    case 480: return (mode == 2) ? 2 : 4;
    case 512: return (mode == 2) ? 8 : 2;
    case 576: return (mode == 2) ? -1 : 4;
    case 624: return 1;  // W9-BW-JS: cfg=1 beats cuBLAS (32 MiB ws) 2.2x-3.15x on sm_120a (bd=0, cos=1.0)
    case 640: return 1;
    case 768: return (mode == 0) ? 1 : (mode == 1 ? 3 : 2);
    default:
      if (n > 128 && (n % 16) == 0 && n <= 208) return 16;
      if (n >= 128 && (n % 32) == 0 && n <= 512) return (mode == 2) ? 2 : 4;
      return -1;
  }
}

template <class C, int MODE>
inline cudaError_t preconf_mode(int n, cudaStream_t s) {
  if ((n % 16) != 0) return cudaSuccess;
  const bool ktail = (n % C::BK) != 0;
  const bool edge = (n % C::BM) != 0 || (n % C::BN) != 0;
  if (!edge && !ktail) return RuntimeCache::set_smem(tc2_tm_panres_contract_kernel<C, MODE, false, false>, C::SMEM, s);
  if (edge && !ktail) return RuntimeCache::set_smem(tc2_tm_panres_contract_kernel<C, MODE, true, false>, C::SMEM, s);
  return RuntimeCache::set_smem(tc2_tm_panres_contract_kernel<C, MODE, true, true>, C::SMEM, s);
}
template <class C>
inline cudaError_t preconf_cfg_mode(int mode, int n, cudaStream_t s) {
  if (mode == 0) return preconf_mode<C, 0>(n, s);
  if (mode == 1) return preconf_mode<C, 1>(n, s);
  return preconf_mode<C, 2>(n, s);
}
inline cudaError_t preconf_fringe_mode(int mode, int n, cudaStream_t s) {
  return RuntimeCache::set_smem(
      (mode == 0) ? ((n % 128 <= 64) ? ((n % 32) ? tc2_tm_panres_fringe_kernel<64, 0, true, false> : tc2_tm_panres_fringe_kernel<64, 0, false, false>)
                                     : ((n % 32) ? tc2_tm_panres_fringe_kernel<80, 0, true, false> : tc2_tm_panres_fringe_kernel<80, 0, false, false>))
    : (mode == 1) ? ((n % 128 <= 64) ? ((n % 32) ? tc2_tm_panres_fringe_kernel<64, 1, true, false> : tc2_tm_panres_fringe_kernel<64, 1, false, false>)
                                     : ((n % 32) ? tc2_tm_panres_fringe_kernel<80, 1, true, false> : tc2_tm_panres_fringe_kernel<80, 1, false, false>))
                  : ((n % 128 <= 64) ? ((n % 32) ? tc2_tm_panres_fringe_kernel<64, 2, true, false> : tc2_tm_panres_fringe_kernel<64, 2, false, false>)
                                     : ((n % 32) ? tc2_tm_panres_fringe_kernel<80, 2, true, false> : tc2_tm_panres_fringe_kernel<80, 2, false, false>)),
      kFringeSmem, s);
}
inline cudaError_t preconfigure_all(cudaStream_t s = nullptr) {
  constexpr int kSupportedLengths[] = {128, 192, 208, 256, 320, 384, 448, 464, 480, 512, 576, 624, 640, 768};
  auto preconf_entry = [&](int seq_len, int op_mode) -> cudaError_t {
    const int tile_id = sm120_tile_for(op_mode, 128, seq_len);
    if (tile_id < 0) return cudaSuccess;
    cudaError_t err = cudaSuccess;
    if (tile_id == 9) {
      if (seq_len <= 192) {
        constexpr int kBytes192 = 64 * 192 * 2 + 16384;
        err = (op_mode == 0) ? RuntimeCache::set_smem(panres::tc2_tm_panres_row64_kernel<192, false, false, false>, kBytes192, s)
            : (op_mode == 1) ? RuntimeCache::set_smem(panres::tc2_tm_panres_row64_kernel<192, true, true, false>, kBytes192, s)
                             : RuntimeCache::set_smem(panres::tc2_tm_panres_row64_kernel<192, false, true, false>, kBytes192, s);
      } else {
        constexpr int kBytes208 = 64 * 208 * 2 + 16384;
        err = (op_mode == 0) ? RuntimeCache::set_smem(panres::tc2_tm_panres_row64_kernel<208, false, false, true>, kBytes208, s)
            : (op_mode == 1) ? RuntimeCache::set_smem(panres::tc2_tm_panres_row64_kernel<208, true, true, true>, kBytes208, s)
                             : RuntimeCache::set_smem(panres::tc2_tm_panres_row64_kernel<208, false, true, true>, kBytes208, s);
      }
      return err;
    }
    return [&]() -> cudaError_t {
      const int n = seq_len;
      const int mode = op_mode;
      const int cfg = tile_id;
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
        case 16: e = preconf_fringe_mode(mode, n, s); break;
        case 21:
          e = RuntimeCache::set_smem(
                  (mode == 0) ? ((n % 32) ? tc2_tm_panres_fr64_st4_k2_kernel<0, true> : tc2_tm_panres_fr64_st4_k2_kernel<0, false>)
                : (mode == 1) ? ((n % 32) ? tc2_tm_panres_fr64_st4_k2_kernel<1, true> : tc2_tm_panres_fr64_st4_k2_kernel<1, false>)
                              : ((n % 32) ? tc2_tm_panres_fr64_st4_k2_kernel<2, true> : tc2_tm_panres_fr64_st4_k2_kernel<2, false>),
                  kSt4Smem, s);
          break;
        case 18:
        case 19:
        case 20:
        case 22:
        case 23:
        case 24:
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
          // Preload reachable fallback_legacy() kernels (plus cfg=1 64 KiB) for CMDBUF=1 capture.
          if ((n % 128 != 0) && (n % 128 <= 80) && n > 128) {
            e = preconf_fringe_mode(mode, n, s);
          } else {
            e = preconf_cfg_mode<Cfg<128, 128, 32, 4>>(mode, n, s);
            if (e == cudaSuccess) e = preconf_cfg_mode<Cfg<128, 128, 32, 3>>(mode, n, s);
          }
#endif
          break;
        default: return cudaErrorInvalidConfiguration;
      }
      return e;
    }();
  };
  for (int seq_len : kSupportedLengths) {
    for (int op_mode = 0; op_mode < 3; ++op_mode) {
      const cudaError_t err = preconf_entry(seq_len, op_mode);
      if (err != cudaSuccess) return err;
    }
  }
  // Preconfigure W9-BW-JS joint bwd fringe kernels for cold CMDBUF=1 CUDA-Graph capture safety.
  cudaError_t je = RuntimeCache::load_kernels(
      tc2_tm_panres_joint_fringe_g16_lpt_kernel<64, false, false>,
      tc2_tm_panres_joint_fringe_g16_lpt_kernel<64, false, true>,
      tc2_tm_panres_joint_fringe_g16_lpt_kernel<64, true, false>,
      tc2_tm_panres_joint_fringe_g16_lpt_kernel<64, true, true>,
      tc2_tm_panres_joint_fringe_g16_lpt_kernel<80, false, false>,
      tc2_tm_panres_joint_fringe_g16_lpt_kernel<80, false, true>,
      tc2_tm_panres_joint_fringe_g16_lpt_kernel<80, true, false>,
      tc2_tm_panres_joint_fringe_g16_lpt_kernel<80, true, true>);
  if (je != cudaSuccess) return je;
  const void* jf_fns[8] = {
      (const void*)tc2_tm_panres_joint_fringe_g16_lpt_kernel<64, false, false>,
      (const void*)tc2_tm_panres_joint_fringe_g16_lpt_kernel<64, false, true>,
      (const void*)tc2_tm_panres_joint_fringe_g16_lpt_kernel<64, true, false>,
      (const void*)tc2_tm_panres_joint_fringe_g16_lpt_kernel<64, true, true>,
      (const void*)tc2_tm_panres_joint_fringe_g16_lpt_kernel<80, false, false>,
      (const void*)tc2_tm_panres_joint_fringe_g16_lpt_kernel<80, false, true>,
      (const void*)tc2_tm_panres_joint_fringe_g16_lpt_kernel<80, true, false>,
      (const void*)tc2_tm_panres_joint_fringe_g16_lpt_kernel<80, true, true>,
  };
  for (const void* fn : jf_fns) {
    cudaError_t e = RuntimeCache::set_smem(fn, kFringeSmem, s);
    if (e != cudaSuccess) return e;
  }
  // Preconfigure W16-5 ST=4 Joint B2 + FR=64 kernels for cold CMDBUF=1 capture safety.
  {
    const void* st4_fns[14] = {
        (const void*)tc2_tm_panres_fr64_st4_k2_kernel<0, false>,
        (const void*)tc2_tm_panres_fr64_st4_k2_kernel<0, true>,
        (const void*)tc2_tm_panres_fr64_st4_k2_kernel<1, false>,
        (const void*)tc2_tm_panres_fr64_st4_k2_kernel<1, true>,
        (const void*)tc2_tm_panres_fr64_st4_k2_kernel<2, false>,
        (const void*)tc2_tm_panres_fr64_st4_k2_kernel<2, true>,
        (const void*)tc2_tm_panres_c4_joint_b2_kernel<true, false, false>,
        (const void*)tc2_tm_panres_c4_joint_b2_kernel<true, true,  false>,
        (const void*)tc2_tm_panres_c4_joint_b2_kernel<true, true,  true>,
        (const void*)tc2_tm_panres_c4_joint_b2_kernel<false, false, false>,
        (const void*)tc2_tm_panres_c4_joint_b2_kernel<false, true,  false>,
        (const void*)tc2_tm_panres_c4_joint_b2_kernel<false, true,  true>,
        (const void*)tc2_tm_panres_fr64_st4_joint_b2_kernel<true, true>,
        (const void*)tc2_tm_panres_fr64_st4_joint_b2_kernel<false, true>,
    };
    for (const void* fn : st4_fns) {
      cudaError_t e = RuntimeCache::set_smem(fn, kSt4Smem, s);
      if (e != cudaSuccess) return e;
    }
    cudaError_t e2 = RuntimeCache::set_smem(tc2_tm_panres_fr64_st4_joint_b2_kernel<true, false>, kSt4Smem, s);
    if (e2 != cudaSuccess) return e2;
    e2 = RuntimeCache::set_smem(tc2_tm_panres_fr64_st4_joint_b2_kernel<false, false>, kSt4Smem, s);
    if (e2 != cudaSuccess) return e2;
  }
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  {
    (void)bw_tma_enabled();
    (void)tm_fringe_enabled();
    (void)tm_b2_joint_enabled();
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && has_sm120_tma(dev)) {
      cudaError_t e = RuntimeCache::load_kernels(
          tc2_tm_panres_tma128x32_kernel<false, false, 2, false>,
          tc2_tm_panres_tma128x32_kernel<true,  true,  2, false>,
          tc2_tm_panres_tma128x32_kernel<false, true,  2, false>,
          tc2_tm_panres_tma128x32_kernel<false, false, 0, false>,
          tc2_tm_panres_tma128x32_kernel<true,  true,  0, false>,
          tc2_tm_panres_tma128x32_kernel<false, true,  0, false>,
          tc2_tm_panres_tma128x32_kernel<false, false, 1, true>,
          tc2_tm_panres_tma128x32_kernel<true,  true,  1, true>,
          tc2_tm_panres_tma128x32_kernel<false, true,  1, true>,
          tc2_tm_panres_tma_fringe_kernel<64, false, false, 2>,
          tc2_tm_panres_tma_fringe_kernel<64, true,  true,  2>,
          tc2_tm_panres_tma_fringe_kernel<64, false, true,  2>,
          tc2_tm_panres_tma_fringe_kernel<64, false, false, 1>,
          tc2_tm_panres_tma_fringe_kernel<64, true,  true,  1>,
          tc2_tm_panres_tma_fringe_kernel<64, false, true,  1>,
          tc2_tm_panres_tma_fringe_kernel<32, false, false, 0>,
          tc2_tm_panres_tma_fringe_kernel<32, true,  true,  0>,
          tc2_tm_panres_tma_fringe_kernel<32, false, true,  0>,
          tc2_tm_panres_tma_joint_b2_kernel<0,  true,  2>,
          tc2_tm_panres_tma_joint_b2_kernel<0,  false, 2>,
          tc2_tm_panres_tma_joint_b2_kernel<32, true,  0>,
          tc2_tm_panres_tma_joint_b2_kernel<32, false, 0>,
          tc2_tm_panres_tma_joint_b2_kernel<64, true,  2>,
          tc2_tm_panres_tma_joint_b2_kernel<64, false, 2>);
      if (e != cudaSuccess) return e;
      const void* tma_fns[24] = {
          (const void*)tc2_tm_panres_tma128x32_kernel<false, false, 2, false>,
          (const void*)tc2_tm_panres_tma128x32_kernel<true,  true,  2, false>,
          (const void*)tc2_tm_panres_tma128x32_kernel<false, true,  2, false>,
          (const void*)tc2_tm_panres_tma128x32_kernel<false, false, 0, false>,
          (const void*)tc2_tm_panres_tma128x32_kernel<true,  true,  0, false>,
          (const void*)tc2_tm_panres_tma128x32_kernel<false, true,  0, false>,
          (const void*)tc2_tm_panres_tma128x32_kernel<false, false, 1, true>,
          (const void*)tc2_tm_panres_tma128x32_kernel<true,  true,  1, true>,
          (const void*)tc2_tm_panres_tma128x32_kernel<false, true,  1, true>,
          (const void*)tc2_tm_panres_tma_fringe_kernel<64, false, false, 2>,
          (const void*)tc2_tm_panres_tma_fringe_kernel<64, true,  true,  2>,
          (const void*)tc2_tm_panres_tma_fringe_kernel<64, false, true,  2>,
          (const void*)tc2_tm_panres_tma_fringe_kernel<64, false, false, 1>,
          (const void*)tc2_tm_panres_tma_fringe_kernel<64, true,  true,  1>,
          (const void*)tc2_tm_panres_tma_fringe_kernel<64, false, true,  1>,
          (const void*)tc2_tm_panres_tma_fringe_kernel<32, false, false, 0>,
          (const void*)tc2_tm_panres_tma_fringe_kernel<32, true,  true,  0>,
          (const void*)tc2_tm_panres_tma_fringe_kernel<32, false, true,  0>,
          (const void*)tc2_tm_panres_tma_joint_b2_kernel<0,  true,  2>,
          (const void*)tc2_tm_panres_tma_joint_b2_kernel<0,  false, 2>,
          (const void*)tc2_tm_panres_tma_joint_b2_kernel<32, true,  0>,
          (const void*)tc2_tm_panres_tma_joint_b2_kernel<32, false, 0>,
          (const void*)tc2_tm_panres_tma_joint_b2_kernel<64, true,  2>,
          (const void*)tc2_tm_panres_tma_joint_b2_kernel<64, false, 2>,
      };
      for (const void* fn : tma_fns) {
        if ((e = RuntimeCache::set_smem(fn, kTma2CtaSmem, s)) != cudaSuccess) return e;
      }
    }
  }
#endif
  return cudaSuccess;
}

}  // namespace contract

// -----------------------------------------------------------------------------
// Forward K3w with optional 8B LN-stats seam AND optional TM_in -> TA_start bias!
// -----------------------------------------------------------------------------
struct BiasOutOpt {
  const bf* wb_ta;        // [4, 128] BF16
  const float* gamma_ta;  // [128] FP32
  const float* beta_ta;   // [128] FP32
  float eps_ta;
  float bias_scale;       // 1.0f for sm120a triattn_sm120a_opt (or sqrt(32) if desired)
  float bias_masked_val;  // e.g. -1e9f / kBf16Min for sm120a
  bf* bias_out;           // [4, L, L] BF16
};

struct K3wOptParams {
  const uint8_t* mask;
  const bf* x;
  const bf* z;
  const bf* wo;
  const bf* wg;
  const float *so, *eo, *sg, *eg;
  float2* stw;
  float eps_out;
  float eps_in_next;
  int no_res;
  const float2* sti;
  const uint8_t* keep_u8;
  const float* kr_ptr;
  bf* out;
  bf* ps;
  bf* gs;
  float2* ln_stats_out;
  BiasOutOpt bopt;
  int all_live_flag;  // 1 if at least one mask[i] != 0
  int T, L_orig, L, D, Hc;
  int ef_writes = 0;
};

__host__ __device__ constexpr int k3w_xstats_bytes(bool cmp) { return cmp ? 1024 : 3072; }
__host__ __device__ constexpr int k3w_sq_off(bool cmp) { return cmp ? 0 : 1024; }

template <int BN, int ST = 4, bool CMP = false>
struct K3wCfg {
  using TP = WTile<128, BN, 4, 2, ST, true, false>;
  using TG = WTile<128, BN, 4, 2, ST, false, false>;
  static constexpr int NTHR = TP::NTHR;
  static constexpr int SMEM_X = TP::SMEM + k3w_xstats_bytes(CMP);
  static_assert(TP::SMEM == TG::SMEM, "one ring for both phases");
  static_assert(SMEM_X <= kMaxDynSmem99K, "K3w SMEM exceeds 99 KiB");
};

template <int BN, int NTHR, bool EMIT_LN_STATS, bool EMIT_BIAS>
TC2_PR_DEVI void k3_residual_pass_opt(
    uint32_t s0, const bf* z, bf* out, int t0, int n0, int D, const uint8_t* mask,
    int L, int L_orig, int tid, int add_res, const uint8_t* keep_u8, float inv_kr,
    float2* ln_stats_out, float eps_next, const BiasOutOpt& bopt, int any_live, int ef_writes = 0) {
  if constexpr (EMIT_LN_STATS || EMIT_BIAS) {
    static_assert(BN == 128 && NTHR == 256, "EMIT_LN_STATS/EMIT_BIAS requires BN=128");
    const int row_in_pass = tid >> 4;
    const int gk = tid & 15;
    const float inv_d = 1.f / 128.f;
    const float dead_rstd = rsqrtf(eps_next);
    const bf neg_b = __float2bfloat16_rn(bopt.bias_masked_val);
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
          vals[2 * e] = 0.f; vals[2 * e + 1] = 0.f;
        }
      }
      pr_st_u4_pol(out + off, make_uint4(yw[0], yw[1], yw[2], yw[3]), ef_writes);
      const float mean = half_warp_sum(sum) * inv_d;
      float q = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float d = vals[e] - mean;
        q = fmaf(d, d, q);
      }
      const float var = half_warp_sum(q) * inv_d;
      if constexpr (EMIT_LN_STATS) {
        const float rstd = live ? rsqrtf(var + eps_next) : dead_rstd;
        if (gk == 0 && i < L_orig && j < L_orig) {
          ln_stats_out[static_cast<size_t>(i) * L_orig + j] = make_float2(live ? mean : 0.f, rstd);
        }
      }
      if constexpr (EMIT_BIAS) {
        // Matches TA_start exact rounding (triattn_sm120a_opt.cuh:2480-2487,2547-2572 + weight_pack_tu.cu:231-247):
        //   xn_ta[k] = bf16_rn((vals[k] - mean) * rstd_ta)  (no gamma/beta)
        //   wg[h,k]  = bf16_rn(wb_ta[h,k] * gamma_ta[k])
        //   bv[h]    = sum_k fp32(wb_ta[h,k]) * beta_ta[k]
        //   acc[h]   = bv[h] + sum_k xn_ta[k] * wg[h,k]
        const float rstd_ta = live ? rsqrtf(var + bopt.eps_ta) : 0.f;
        float xn_ta[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          xn_ta[e] = live ? round_bf16f((vals[e] - mean) * rstd_ta) : 0.f;
        }
        float bh[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const uint4 wv = __ldg(reinterpret_cast<const uint4*>(bopt.wb_ta + h * 128 + 8 * gk));
          const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
          float dot_g = 0.f;
          float dot_b = 0.f;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float w0 = bf16lo(ww[e]), w1 = bf16hi(ww[e]);
            const float g0 = __ldg(bopt.gamma_ta + 8 * gk + 2 * e);
            const float g1 = __ldg(bopt.gamma_ta + 8 * gk + 2 * e + 1);
            const float b0 = __ldg(bopt.beta_ta + 8 * gk + 2 * e);
            const float b1 = __ldg(bopt.beta_ta + 8 * gk + 2 * e + 1);
            const float wg0 = round_bf16f(w0 * g0);
            const float wg1 = round_bf16f(w1 * g1);
            dot_b = fmaf(w1, b1, fmaf(w0, b0, dot_b));
            dot_g = fmaf(xn_ta[2 * e], wg0, fmaf(xn_ta[2 * e + 1], wg1, dot_g));
          }
          bh[h] = half_warp_sum(dot_b) + half_warp_sum(dot_g);
        }
        if (gk == 0 && i < L_orig && j < L_orig) {
          const bool keep_b = (__ldg(mask + j) != 0) || (j == 0 && any_live == 0);
          const size_t LL = static_cast<size_t>(L_orig) * static_cast<size_t>(L_orig);
          const size_t rem = static_cast<size_t>(i) * L_orig + j;
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            bopt.bias_out[static_cast<size_t>(h) * LL + rem] =
                keep_b ? __float2bfloat16_rn(bh[h] * bopt.bias_scale) : neg_b;
          }
        }
      }
    }
  } else {
    constexpr int GR = BN / 8, PER = 128 * GR / NTHR;
    static_assert(PER % 4 == 0, "batches of four granules");
#pragma unroll
    for (int batch = 0; batch < PER / 4; ++batch) {
      struct PrefetchedPair {
        uint4 res_vec;
        uint2 drop_vec;
      };
      PrefetchedPair pf[4];
#pragma unroll
      for (int lane_it = 0; lane_it < 4; ++lane_it) {
        const int flat = tid + NTHR * (4 * batch + lane_it);
        const int row = flat / GR;
        const int col_g = flat - row * GR;
        const size_t tok_off = static_cast<size_t>(t0 + row) * D + n0 + 8 * col_g;
        const size_t drop_off = static_cast<size_t>((t0 + row) % L) * D + n0 + 8 * col_g;
        pf[lane_it].res_vec = add_res
                                  ? __ldg(reinterpret_cast<const uint4*>(z + tok_off))
                                  : make_uint4(0u, 0u, 0u, 0u);
        pf[lane_it].drop_vec = (keep_u8 != nullptr)
                                   ? __ldg(reinterpret_cast<const uint2*>(keep_u8 + drop_off))
                                   : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int lane_it = 0; lane_it < 4; ++lane_it) {
        const int flat = tid + NTHR * (4 * batch + lane_it);
        const int row = flat / GR;
        const int col_g = flat - row * GR;
        const uint4 out_vec = lds128(
            s0 + static_cast<uint32_t>(row) * (BN * 2 + 16) + static_cast<uint32_t>(col_g) * 16u);
        const uint32_t out_w[4] = {out_vec.x, out_vec.y, out_vec.z, out_vec.w};
        const uint32_t res_w[4] = {
            pf[lane_it].res_vec.x, pf[lane_it].res_vec.y,
            pf[lane_it].res_vec.z, pf[lane_it].res_vec.w};
        const int tok = t0 + row;
        const bool is_live = (__ldg(mask + tok / L) != 0) && (__ldg(mask + tok % L) != 0);
        uint32_t final_w[4];
#pragma unroll
        for (int pair_i = 0; pair_i < 4; ++pair_i) {
          uint32_t val = out_w[pair_i];
          if (keep_u8 != nullptr) {
            const uint32_t word_k = (pair_i < 2) ? pf[lane_it].drop_vec.x : pf[lane_it].drop_vec.y;
            const uint32_t shifted_k = word_k >> ((pair_i & 1) ? 16u : 0u);
            val = apply_keep_u8_bf16x2(val, shifted_k & 0xffu, shifted_k & 0xff00u, inv_kr);
          }
          final_w[pair_i] = add_res ? add_bf16x2(res_w[pair_i], val) : val;
        }
        pr_st_u4_pol(
            out + static_cast<size_t>(tok) * D + n0 + 8 * col_g,
            is_live ? make_uint4(final_w[0], final_w[1], final_w[2], final_w[3])
                    : make_uint4(0u, 0u, 0u, 0u),
            ef_writes);
      }
    }
  }
}

template <class TP>
TC2_PR_DEVI float k3w_load_smem_bf16(uint32_t s0, int tok_lane, int k_tile, int k_row) {
  unsigned short raw_bf16 = 0u;
  const uint32_t addr = s0 + static_cast<uint32_t>(k_tile) * static_cast<uint32_t>(TP::STAGE) +
                        wmmaj<TP::BM>(k_row, tok_lane >> 3) + static_cast<uint32_t>((tok_lane & 7) * 2);
  asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(raw_bf16) : "r"(addr) : "memory");
  return __uint_as_float(static_cast<uint32_t>(raw_bf16) << 16);
}

template <class TP, bool CMP>
TC2_PR_DEVI void finalize_k3w_in_stats(uint32_t s0, const K3wOptParams& p, int t0, int tile_n) {
  const uint32_t xs_base = s0 + static_cast<uint32_t>(TP::SMEM);
  const int k_tiles = p.Hc >> 5;
  const int tok_lane = static_cast<int>(threadIdx.x) & 127;
  const int half_k = static_cast<int>(threadIdx.x) >> 7;
  float partial_sum = 0.0f;
#pragma unroll 1
  for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
#pragma unroll
    for (int sub = 0; sub < 16; ++sub) {
      partial_sum += k3w_load_smem_bf16<TP>(s0, tok_lane, k_tile, 16 * half_k + sub);
    }
  }
  sts32(xs_base + static_cast<uint32_t>((half_k * 128 + tok_lane) * 4), __float_as_uint(partial_sum));
  __syncthreads();
  const float inv_hc = 1.0f / static_cast<float>(p.Hc);
  const float sum_lo = __uint_as_float(lds32(xs_base + static_cast<uint32_t>(tok_lane * 4)));
  const float sum_hi = __uint_as_float(lds32(xs_base + static_cast<uint32_t>((128 + tok_lane) * 4)));
  const float row_mean = (sum_lo + sum_hi) * inv_hc;
  float partial_sq = 0.0f;
#pragma unroll 1
  for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
#pragma unroll
    for (int sub = 0; sub < 16; ++sub) {
      const float diff = k3w_load_smem_bf16<TP>(s0, tok_lane, k_tile, 16 * half_k + sub) - row_mean;
      partial_sq = fmaf(diff, diff, partial_sq);
    }
  }
  if constexpr (CMP) __syncthreads();
  const uint32_t sq_base = xs_base + static_cast<uint32_t>(k3w_sq_off(CMP));
  sts32(sq_base + static_cast<uint32_t>((half_k * 128 + tok_lane) * 4), __float_as_uint(partial_sq));
  __syncthreads();
  if (half_k == 0) {
    const float var_lo = __uint_as_float(lds32(sq_base + static_cast<uint32_t>(tok_lane * 4)));
    const float var_hi = __uint_as_float(lds32(sq_base + static_cast<uint32_t>((128 + tok_lane) * 4)));
    const float row_rstd = rsqrtf((var_lo + var_hi) * inv_hc + p.eps_out);
    if constexpr (CMP) {
      sts32(xs_base + static_cast<uint32_t>(tok_lane * 4), __float_as_uint(row_mean));
      sts32(xs_base + static_cast<uint32_t>((128 + tok_lane) * 4), __float_as_uint(row_rstd));
    } else {
      const uint2 packed = make_uint2(__float_as_uint(row_mean), __float_as_uint(row_rstd));
      sts64(xs_base + 2048u + static_cast<uint32_t>(tok_lane * 8), packed);
    }
    if (tile_n == 0 && p.stw != nullptr) {
      const int tok = t0 + tok_lane;
      p.stw[tok] = k1w_token_live(p.mask, tok, p.L)
                       ? make_float2(row_mean, row_rstd)
                       : make_float2(0.0f, rsqrtf(p.eps_out));
    }
  }
  __syncthreads();
}

template <int BN, bool CMP, bool EMIT_LN_STATS, bool EMIT_BIAS>
__global__ void __launch_bounds__(256, BN == 64 ? 2 : 1)
tc2_tm_panres_k3w_kernel(const K3wOptParams p) {
  tc2::trunk::l2_pdl::pdl_wait();
  using Cfg = K3wCfg<BN, 4, CMP>;
  using TP = typename Cfg::TP;
  using TG = typename Cfg::TG;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const int num_n_tiles = p.D / BN;
  const int mtile = static_cast<int>(blockIdx.x) / num_n_tiles;
  const int ntile = static_cast<int>(blockIdx.x) - mtile * num_n_tiles;
  const int t0 = mtile * 128;
  const int n0 = ntile * BN;

  int any_live = 1;
  if constexpr (EMIT_BIAS) {
    int found = 0;
    for (int i = static_cast<int>(threadIdx.x); i < p.L_orig; i += 256) {
      if (__ldg(p.mask + i) != 0) found = 1;
    }
    any_live = __syncthreads_or(found);
  }

  TP tp;
  TG tg;
  tp.run_fast(s0, p.Hc >> 5, GemmOps{p.x, static_cast<size_t>(p.T), t0, p.T, p.wo, static_cast<size_t>(p.Hc), n0, p.D});
  finalize_k3w_in_stats<TP, CMP>(s0, p, t0, ntile);
  tg.run_fast(s0, p.D >> 5, GemmOps{p.z, static_cast<size_t>(p.D), t0, p.T, p.wg, static_cast<size_t>(p.D), n0, p.D});

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int g8 = lane >> 2;
  const int q = lane & 3;
  constexpr int MT = TP::MT;
  constexpr int NT = 2 * TP::NP;
  constexpr int WTN = TP::WTN;
  struct K3RowAffines {
    float rstd_out;
    float mr_out;
    float rstd_in;
    float mr_in;
    uint32_t live_word;
  };
  K3RowAffines aff[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int local_row = 32 * wm + 16 * mt + g8 + 8 * rh;
      const int tok = t0 + local_row;
      const bool live = k1w_token_live(p.mask, tok, p.L);
      float2 st_out;
      if constexpr (CMP) {
        st_out = make_float2(
            __uint_as_float(lds32(s0 + static_cast<uint32_t>(TP::SMEM + local_row * 4))),
            __uint_as_float(lds32(s0 + static_cast<uint32_t>(TP::SMEM + (128 + local_row) * 4))));
      } else {
        const uint2 raw_st = lds64(s0 + static_cast<uint32_t>(TP::SMEM + 2048 + local_row * 8));
        st_out = make_float2(__uint_as_float(raw_st.x), __uint_as_float(raw_st.y));
      }
      const float2 st_in = live ? __ldg(p.sti + tok) : make_float2(0.0f, 0.0f);
      aff[mt][rh] = K3RowAffines{
          st_out.y, st_out.x * st_out.y,
          st_in.y, st_in.x * st_in.y,
          live ? ~0u : 0u};
    }
  }

  uint32_t wp[MT][NT][2];
  uint32_t wg[MT][NT][2];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int col = n0 + WTN * wn + 8 * nt + 2 * q;
    const float2 vso = __ldg(reinterpret_cast<const float2*>(p.so + col));
    const float2 veo = __ldg(reinterpret_cast<const float2*>(p.eo + col));
    const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg + col));
    const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg + col));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const K3RowAffines row_a = aff[mt][rh];
        const float p_lo = round_bf16f(fmaf(row_a.rstd_out, tp.acc[mt][nt][2 * rh + 0], fmaf(-row_a.mr_out, vso.x, veo.x)));
        const float p_hi = round_bf16f(fmaf(row_a.rstd_out, tp.acc[mt][nt][2 * rh + 1], fmaf(-row_a.mr_out, vso.y, veo.y)));
        const float g_lo = fmaf(row_a.rstd_in, tg.acc[mt][nt][2 * rh + 0], fmaf(-row_a.mr_in, vsg.x, veg.x));
        const float g_hi = fmaf(row_a.rstd_in, tg.acc[mt][nt][2 * rh + 1], fmaf(-row_a.mr_in, vsg.y, veg.y));
        if (p.ps != nullptr) {
          wp[mt][nt][rh] = pack_bf16(p_lo, p_hi) & row_a.live_word;
          wg[mt][nt][rh] = pack_bf16(g_lo, g_hi) & row_a.live_word;
        }
        const float y_lo = fmaf(p_lo, tanh_approx(g_lo), p_lo);
        const float y_hi = fmaf(p_hi, tanh_approx(g_hi), p_hi);
        stage_word(s0, 32 * wm + 16 * mt + g8 + 8 * rh, (WTN / 2) * wn + 4 * nt + q, BN,
                   pack_bf16(y_lo, y_hi) & row_a.live_word);
      }
    }
  }
  __syncthreads();
  const float inv_kr = (p.keep_u8 != nullptr && p.kr_ptr != nullptr) ? (1.0f / __ldg(p.kr_ptr)) : 1.0f;
  k3_residual_pass_opt<BN, 256, EMIT_LN_STATS, EMIT_BIAS>(
      s0, p.z, p.out, t0, n0, p.D, p.mask, p.L, p.L_orig, tid, p.no_res ? 0 : 1,
      p.keep_u8, inv_kr, p.ln_stats_out, p.eps_in_next, p.bopt, any_live, p.ef_writes);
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
    tile_store16<128, BN, 256>(s0, dst + static_cast<size_t>(t0) * p.D + n0, p.D, p.ef_writes);
  };
  if (p.ps != nullptr) {
    emit(wp, p.ps);
    if (p.gs != nullptr) emit(wg, p.gs);
  }
}

// -----------------------------------------------------------------------------
// Fused Backward Kernels A & B (stripped dead dW, zero dcat/dpr/dor/dxn/s12)
// -----------------------------------------------------------------------------
struct BwdAParams {
  const bf* dy; const bf* ps; const bf* gs;
  const bf* z; const bf* wg3; const float* sg; const float* eg; const float2* st_in;
  const float* spx; const float* eo2; const float2* st_out;
  const bf* wo_t; const bf* wgo_raw; const float* go; const bf* x;
  const uint8_t* mask; const uint8_t* keep_u8; const float* kr_ptr;
  bf* dt; bf* dxn_g; int T, L;
  int ef_writes = 0;
};

static constexpr uint32_t kKaSmema = 0u;
static constexpr uint32_t kKaSmemDgo = 16384u;
static constexpr uint32_t kKaSmemW = 32768u;
static constexpr uint32_t kKaSmemS12 = 49152u;
static constexpr int kKaSmemHasGs = 49664;
static constexpr int kKaSmemRecompGs = 50176;

template <bool B_MM>
TC2_PR_DEVI void gemm_64x128x128_in_smem(
    uint32_t s_a, uint32_t s_w, const bf* B_ptr,
    int tid, int wm, int wn, int lane, float (&acc)[8][4]) {
  constexpr uint32_t kStage = 8192u;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
  auto issue_w = [&](int kt, int slot) {
    if (kt < 4) {
      const uint32_t dst = s_w + static_cast<uint32_t>(slot) * kStage;
      if constexpr (!B_MM) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int g = tid + 256 * e, r = g >> 2, c = g & 3;
          cp_async16_nb(dst + wkmaj(r, c), B_ptr + static_cast<size_t>(r) * 128 + kt * 32 + c * 8);
        }
      } else {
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
      if constexpr (!B_MM) boff[np][kk] = wkmaj(64 * wn + 16 * np + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
      else boff[np][kk] = wmmaj<128>(kk * 16 + r8 + (mi & 1) * 8, 8 * wn + 2 * np + (mi >> 1));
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
tc2_tm_panres_gate_dor_lnout_bwd_kernel(const BwdAParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const uint32_t s_a = s0 + kKaSmema, s_dgo = s0 + kKaSmemDgo, s_w = s0 + kKaSmemW, s_s12 = s0 + kKaSmemS12;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int t0 = static_cast<int>(blockIdx.x) * 64;
  const float inv_kr = (p.keep_u8 != nullptr && p.kr_ptr != nullptr) ? (1.0f / __ldg(p.kr_ptr)) : 1.0f;

  if constexpr (HAS_GS) {
    const int r_in = tid >> 4, g = tid & 15, kt = g >> 2, c = g & 3;
    float sp[8], ep[8];
    const float4 s0v = __ldg(reinterpret_cast<const float4*>(p.spx + g * 8));
    const float4 s1v = __ldg(reinterpret_cast<const float4*>(p.spx + g * 8 + 4));
    const float4 e0v = __ldg(reinterpret_cast<const float4*>(p.eo2 + g * 8));
    const float4 e1v = __ldg(reinterpret_cast<const float4*>(p.eo2 + g * 8 + 4));
    sp[0] = s0v.x; sp[1] = s0v.y; sp[2] = s0v.z; sp[3] = s0v.w;
    sp[4] = s1v.x; sp[5] = s1v.y; sp[6] = s1v.z; sp[7] = s1v.w;
    ep[0] = e0v.x; ep[1] = e0v.y; ep[2] = e0v.z; ep[3] = e0v.w;
    ep[4] = e1v.x; ep[5] = e1v.y; ep[6] = e1v.z; ep[7] = e1v.w;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 16 + r_in, row = t0 + r, ri = row / p.L, rj = row - ri * p.L;
      const bool active = (__ldg(p.mask + ri) != 0) && (__ldg(p.mask + rj) != 0);
      uint32_t dpr_w[4] = {0u, 0u, 0u, 0u}, dgo_w[4] = {0u, 0u, 0u, 0u};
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
          const uint32_t kb0 = (kw[j >> 1] >> (8 * ((j & 1) * 2))) & 0xffu;
          const uint32_t kb1 = (kw[j >> 1] >> (8 * ((j & 1) * 2 + 1))) & 0xffu;
          const float fd0 = (p.keep_u8 != nullptr) ? (kb0 ? inv_kr : 0.f) : 1.f;
          const float fd1 = (p.keep_u8 != nullptr) ? (kb1 ? inv_kr : 0.f) : 1.f;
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
      s1 = half_warp_sum(s1); s2 = half_warp_sum(s2);
      if (g == 0) sts64(s_s12 + static_cast<uint32_t>(r) * 8u, make_uint2(__float_as_uint(s1), __float_as_uint(s2)));
    }
    __syncthreads();
  } else {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, kt = g >> 2, c = g & 3;
      const int row = t0 + r;
      const bool live = (__ldg(p.mask + row / p.L) != 0) && (__ldg(p.mask + row % p.L) != 0);
      cp_async16(s_a + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c), p.z + static_cast<size_t>(row) * 128 + g * 8, live ? 16u : 0u);
    }
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();
    float gacc[8][4];
    gemm_64x128x128_in_smem<false>(s_a, s_w, p.wg3, tid, wm, wn, lane, gacc);
    float rs_i[2], mr_i[2], ro[2]; bool act[2]; int trow_v[2], rj_v[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      trow_v[rh] = 16 * wm + g8 + 8 * rh;
      const int row = t0 + trow_v[rh], ri = row / p.L;
      rj_v[rh] = row - ri * p.L;
      act[rh] = (__ldg(p.mask + ri) != 0) && (__ldg(p.mask + rj_v[rh]) != 0);
      const float2 si = act[rh] ? __ldg(p.st_in + row) : make_float2(0.f, 0.f);
      const float2 so = act[rh] ? __ldg(p.st_out + row) : make_float2(0.f, 0.f);
      rs_i[rh] = si.y; mr_i[rh] = si.x * si.y; ro[rh] = so.y;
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
            const uint8_t* kp = p.keep_u8 + static_cast<size_t>(rj_v[rh]) * 128 + col;
            k0 = __ldg(kp); k1 = __ldg(kp + 1);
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
        sts32(s_a + off, dpr_p); sts32(s_dgo + off, dgo_p);
      }
    }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const float q1 = quad_sum(s1_acc[rh]), q2 = quad_sum(s2_acc[rh]);
      if (q == 0) sts64(s_s12 + static_cast<uint32_t>(trow_v[rh] * 2 + wn) * 8u, make_uint2(__float_as_uint(q1), __float_as_uint(q2)));
    }
    __syncthreads();
  }

  float acc[8][4];
  gemm_64x128x128_in_smem<false>(s_a, s_w, p.wo_t, tid, wm, wn, lane, acc);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c0 = 64 * wn + 8 * nt + 2 * q;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int r = 16 * wm + g8 + 8 * rh, g = r >> 3, in_g = r & 7;
      const uint32_t pk = pack_bf16(acc[nt][2 * rh], acc[nt][2 * rh + 1]);
      asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(s_a + swz64(c0, g) + in_g * 2), "h"(static_cast<uint16_t>(pk & 0xffffu)) : "memory");
      asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(s_a + swz64(c0 + 1, g) + in_g * 2), "h"(static_cast<uint16_t>(pk >> 16)) : "memory");
    }
  }
  __syncthreads();
  {
    const int r_in = tid >> 3, g = tid & 7;
    float mu[8], a1[8], a2r[8]; uint8_t live_tok[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = g * 8 + e, tok = t0 + r;
      const bool live = (__ldg(p.mask + tok / p.L) != 0) && (__ldg(p.mask + tok % p.L) != 0);
      live_tok[e] = live ? 1u : 0u;
      if (live) {
        const float2 so = __ldg(p.st_out + tok);
        float s1, s2;
        if constexpr (HAS_GS) {
          const uint2 u = lds64(s_s12 + static_cast<uint32_t>(r) * 8u);
          s1 = __uint_as_float(u.x); s2 = __uint_as_float(u.y);
        } else {
          const uint2 u0 = lds64(s_s12 + static_cast<uint32_t>(r * 2) * 8u);
          const uint2 u1 = lds64(s_s12 + static_cast<uint32_t>(r * 2 + 1) * 8u);
          s1 = __uint_as_float(u0.x) + __uint_as_float(u1.x);
          s2 = __uint_as_float(u0.y) + __uint_as_float(u1.y);
        }
        mu[e] = so.x; a1[e] = so.y * s1 * (1.f / 128.f); a2r[e] = so.y * so.y * s2 * (1.f / 128.f);
      } else { mu[e] = a1[e] = a2r[e] = 0.f; }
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
        const float o0 = live_tok[2 * e] ? (gc * bf16lo(dw[e]) - a1[2 * e] - (bf16lo(xw[e]) - mu[2 * e]) * a2r[2 * e]) : 0.f;
        const float o1 = live_tok[2 * e + 1] ? (gc * bf16hi(dw[e]) - a1[2 * e + 1] - (bf16hi(xw[e]) - mu[2 * e + 1]) * a2r[2 * e + 1]) : 0.f;
        ow[e] = pack_bf16(o0, o1);
      }
      pr_st_u4_pol(p.dt + goff, make_uint4(ow[0], ow[1], ow[2], ow[3]), p.ef_writes);
    }
    __syncthreads();
  }

  gemm_64x128x128_in_smem<true>(s_dgo, s_w, p.wgo_raw, tid, wm, wn, lane, acc);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c2 = (64 * wn + 8 * nt + 2 * q) >> 1, g = c2 >> 2, w_in_g = c2 & 3;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      sts32(s_a + swz128(16 * wm + g8 + 8 * rh, g) + static_cast<uint32_t>(w_in_g) * 4u,
            pack_bf16(acc[nt][2 * rh], acc[nt][2 * rh + 1]));
    }
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, row = t0 + r;
    const bool live = (__ldg(p.mask + row / p.L) != 0) && (__ldg(p.mask + row % p.L) != 0);
    pr_st_u4_pol(p.dxn_g + static_cast<size_t>(row) * 128 + g * 8,
                 live ? lds128(s_a + swz128(r, g)) : make_uint4(0u, 0u, 0u, 0u), p.ef_writes);
  }
}

struct BwdBParams {
  const bf* z; const bf* dplanes; const bf* dxn_g; const bf* w1;
  const float* vs; const float* vb; const bf* wdx;
  const float2* st_in; const float* gi; const bf* dy; const uint8_t* mask;
  bf* dz_in; int T, L, add_res;
  int ef_writes = 0;
};

static constexpr uint32_t kKbSmemZ = 0u, kKbSmemDpre = 16384u, kKbSmemW = 32768u;
static constexpr int kKbSmemBytes = 49152;

template <bool ADD_DZ, bool PRESERVE_FP32_RES>
#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID != 120)
__global__ void __launch_bounds__(256, 1)
#else
__global__ void __launch_bounds__(256, 2)
#endif
tc2_tm_panres_k1wb_dxn_lnin_bwd_kernel(const BwdBParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const uint32_t s_z = s0 + kKbSmemZ, s_dpre = s0 + kKbSmemDpre, s_w = s0 + kKbSmemW;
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

#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, kt = g >> 2, c = g & 3;
    const int row = t0 + r;
    const bool live = (__ldg(p.mask + row / p.L) != 0) && (__ldg(p.mask + row % p.L) != 0);
    const size_t goff = static_cast<size_t>(row) * 128 + g * 8;
    cp_async16(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c), p.z + goff, live ? 16u : 0u);
    cp_async16(s_dpre + swz128(r, g), p.dxn_g + goff, live ? 16u : 0u);
  }
  issue_w1_blk(0, 0, 0);

  float rs[2], mr[2], mu_i[2]; uint8_t mk[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int trow = 16 * wm + g8 + 8 * rh, tok = t0 + trow;
    const bool live = (__ldg(p.mask + tok / p.L) != 0) && (__ldg(p.mask + tok % p.L) != 0);
    mk[rh] = live ? 1u : 0u;
    const float2 s = live ? __ldg(p.st_in + tok) : make_float2(0.f, 0.f);
    mu_i[rh] = s.x; rs[rh] = s.y; mr[rh] = s.x * s.y;
  }
  cp_async_wait<0>(); __syncthreads();

  float dxn_acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int col = 64 * wn + 8 * nt + 2 * q, c2 = col >> 1, g = c2 >> 2, wg_i = c2 & 3;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const uint32_t gw = lds32(s_dpre + swz128(16 * wm + g8 + 8 * rh, g) + static_cast<uint32_t>(wg_i) * 4u);
      dxn_acc[nt][2 * rh] = bf16lo(gw); dxn_acc[nt][2 * rh + 1] = bf16hi(gw);
    }
  }
  __syncthreads();

  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t aoff[2], boff_w1[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    aoff[kk] = wkmaj(16 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
    boff_w1[kk] = wkmaj(64 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
  }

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
      if (kt == 0) cp_async_wait<1>(); else cp_async_wait<0>();
      __syncthreads();
      if (kt < 3) issue_w1_blk(blk, kt + 1, (kt + 1) & 1);
      else issue_wdx_blk(blk, 0, 0);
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
            const float ag = gp[2 * np][2 * rh + cc], ap = gp[2 * np + 1][2 * rh + cc];
            const float g_val = fmaf(rs[rh], ag, fmaf(-mr[rh], cc ? sg.y : sg.x, cc ? bg.y : bg.x));
            const float p_val = fmaf(rs[rh], ap, fmaf(-mr[rh], cc ? sp.y : sp.x, cc ? bp.y : bp.x));
            const float s = fmaf(0.5f, tanh_approx(g_val), 0.5f);
            unsigned short bits;
            asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(bits)
                         : "r"(s_dpre + swz64(ch + cc, da_g) + static_cast<uint32_t>(da_in) * 2u) : "memory");
            const float dav = __uint_as_float(static_cast<uint32_t>(bits) << 16);
            dp[cc] = dav * s; dg[cc] = dav * (2.f * p_val) * s * (1.f - s);
          }
        }
        wdg[np][rh] = pack_bf16(dg[0], dg[1]); wdp[np][rh] = pack_bf16(dp[0], dp[1]);
      }
    }
    __syncthreads();
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int kt = 2 * wn + (np >> 1), c_g = (np & 1) * 2;
      const uint32_t kbase = s_dpre + static_cast<uint32_t>(kt) * 4096u;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int trow = 16 * wm + g8 + 8 * rh;
        sts32(kbase + wkmaj(trow, c_g) + static_cast<uint32_t>(q) * 4u, wdg[np][rh]);
        sts32(kbase + wkmaj(trow, c_g + 1) + static_cast<uint32_t>(q) * 4u, wdp[np][rh]);
      }
    }
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      cp_async_wait<0>(); __syncthreads();
      if (kt < 3) issue_wdx_blk(blk, kt + 1, (kt + 1) & 1);
      else if (blk < 3) issue_w1_blk(blk + 1, 0, 0);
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
          ldsm_x4_t(bfrag, sw + wmmaj<128>(kk * 16 + r8 + (mi & 1) * 8, 8 * wn + 2 * np + (mi >> 1)));
          mma16816(dxn_acc[2 * np], af[kk], bfrag[0], bfrag[1]);
          mma16816(dxn_acc[2 * np + 1], af[kk], bfrag[2], bfrag[3]);
        }
      }
    }
    __syncthreads();
  }

  if (p.add_res) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, row = t0 + r;
      const bool live = (__ldg(p.mask + row / p.L) != 0) && (__ldg(p.mask + row % p.L) != 0);
      cp_async16(s_dpre + swz128(r, g), p.dy + static_cast<size_t>(row) * 128 + g * 8, live ? 16u : 0u);
    }
    cp_async_commit();
  }
  float2* ab_part = reinterpret_cast<float2*>(smem + kKbSmemW);
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int trow = 16 * wm + g8 + 8 * rh;
    float a_sum = 0.f, b_sum = 0.f;
    if (mk[rh] != 0u) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = 64 * wn + 8 * nt + 2 * q, kt = col >> 5, c = (col >> 3) & 3;
        const uint32_t zw = lds32(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(trow, c) + static_cast<uint32_t>(q) * 4u);
        const float2 giv = __ldg(reinterpret_cast<const float2*>(p.gi + col));
        const float xh0 = (bf16lo(zw) - mu_i[rh]) * rs[rh], xh1 = (bf16hi(zw) - mu_i[rh]) * rs[rh];
        const float gd0 = giv.x * dxn_acc[nt][2 * rh], gd1 = giv.y * dxn_acc[nt][2 * rh + 1];
        a_sum += gd0 + gd1; b_sum = fmaf(gd0, xh0, fmaf(gd1, xh1, b_sum));
      }
    }
    const float qa = quad_sum(a_sum), qb = quad_sum(b_sum);
    if (q == 0) ab_part[trow * 2 + wn] = make_float2(qa, qb);
  }
  if (p.add_res) cp_async_wait<0>();
  __syncthreads();
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int trow = 16 * wm + g8 + 8 * rh, tok = t0 + trow;
    float a = 0.f, b = 0.f;
    if (mk[rh] != 0u) {
      const float2 p0 = ab_part[trow * 2], p1 = ab_part[trow * 2 + 1];
      a = (p0.x + p1.x) * (1.f / 128.f); b = (p0.y + p1.y) * (1.f / 128.f);
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q, c2 = col >> 1;
      const uint32_t dpre_addr = s_dpre + swz128(trow, c2 >> 2) + static_cast<uint32_t>(c2 & 3) * 4u;
      uint32_t out_w = 0u;
      if (mk[rh] != 0u) {
        const int kt = col >> 5, c = (col >> 3) & 3;
        const uint32_t zw = lds32(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(trow, c) + static_cast<uint32_t>(q) * 4u);
        const float2 giv = __ldg(reinterpret_cast<const float2*>(p.gi + col));
        const float xh0 = (bf16lo(zw) - mu_i[rh]) * rs[rh], xh1 = (bf16hi(zw) - mu_i[rh]) * rs[rh];
        const float dxln0 = rs[rh] * (giv.x * dxn_acc[nt][2 * rh] - a - xh0 * b);
        const float dxln1 = rs[rh] * (giv.y * dxn_acc[nt][2 * rh + 1] - a - xh1 * b);
        if constexpr (PRESERVE_FP32_RES) {
          float f0 = dxln0, f1 = dxln1;
          if (p.add_res) { const uint32_t yw = lds32(dpre_addr); f0 += bf16lo(yw); f1 += bf16hi(yw); }
          out_w = pack_bf16(f0, f1);
          if constexpr (ADD_DZ) {
            const uint32_t pv = __ldg(reinterpret_cast<const uint32_t*>(p.dz_in + static_cast<size_t>(tok) * 128 + col));
            out_w = add_bf16x2(pv, out_w);
          }
        } else {
          out_w = pack_bf16(dxln0, dxln1);
          if (p.add_res) { const uint32_t yw = lds32(dpre_addr); out_w = add_bf16x2(yw, out_w); }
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
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, row = t0 + r;
    const bool live = (__ldg(p.mask + row / p.L) != 0) && (__ldg(p.mask + row % p.L) != 0);
    pr_st_u4_pol(p.dz_in + static_cast<size_t>(row) * 128 + g * 8,
                 live ? lds128(s_dpre + swz128(r, g)) : make_uint4(0u, 0u, 0u, 0u), p.ef_writes);
  }
}

// Padding/unpadding utilities (for L % 16 != 0, e.g., L=200 -> Lp=208)
__global__ void __launch_bounds__(256)
tc2_tm_panres_pad_pair_kernel(const bf* __restrict__ src, bf* __restrict__ dst, int L, int Lp) {
  const size_t total = static_cast<size_t>(Lp) * Lp;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; idx < total; idx += static_cast<size_t>(gridDim.x) * 256) {
    const int i = static_cast<int>(idx / Lp), j = static_cast<int>(idx - static_cast<size_t>(i) * Lp);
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
tc2_tm_panres_unpad_pair_kernel(const bf* __restrict__ src, bf* __restrict__ dst, const uint8_t* __restrict__ mask, int L, int Lp) {
  const size_t total = static_cast<size_t>(L) * L;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; idx < total; idx += static_cast<size_t>(gridDim.x) * 256) {
    const int i = static_cast<int>(idx / L), j = static_cast<int>(idx - static_cast<size_t>(i) * L);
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
          const uint4 a = dp[c], b = sp[c];
          dp[c] = make_uint4(add_bf16x2(a.x, b.x), add_bf16x2(a.y, b.y), add_bf16x2(a.z, b.z), add_bf16x2(a.w, b.w));
        } else { dp[c] = sp[c]; }
      }
    }
  }
}
__global__ void tc2_tm_panres_pad_mask_keep_kernel(
    const uint8_t* __restrict__ mask_in, uint8_t* __restrict__ mask_out,
    const uint8_t* __restrict__ keep_in, uint8_t* __restrict__ keep_out, int L, int Lp) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < Lp) {
    mask_out[i] = (i < L && mask_in) ? mask_in[i] : 0u;
    if (keep_out) {
      for (int c = 0; c < 128; ++c)
        keep_out[static_cast<size_t>(i) * 128 + c] = (i < L && keep_in) ? keep_in[static_cast<size_t>(i) * 128 + c] : 0u;
    }
  }
}
__global__ void __launch_bounds__(256)
tc2_tm_panres_pad_stats_kernel(const float2* __restrict__ src, float2* __restrict__ dst, int L, int Lp, float dead_rstd) {
  const size_t total = static_cast<size_t>(Lp) * Lp;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; idx < total; idx += static_cast<size_t>(gridDim.x) * 256) {
    const int i = static_cast<int>(idx / Lp), j = static_cast<int>(idx - static_cast<size_t>(i) * Lp);
    dst[idx] = (i < L && j < L) ? src[static_cast<size_t>(i) * L + j] : make_float2(0.f, dead_rstd);
  }
}

}  // namespace tc2_tm_panres
