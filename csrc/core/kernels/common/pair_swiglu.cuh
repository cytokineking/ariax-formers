// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Standalone SwiGLU / ReLU Transition, per-site LayerNorm/RMSNorm/Identity,
// AF3 Alg. 26 AdaLN, adaLN-Zero output gating, PT_SWIGLU_V1 BH=32 streaming
// kernel (C=128, H=512), and shared capture-safe cuBLAS handle helper.
#pragma once

#include <cstdint>

#include "../../abi/afm_pairformer_v2_api.h"

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)
#include <atomic>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <map>
#include <mutex>
#include <utility>
#endif

namespace ariax_formers::pf {

struct PfTransParams {
  uint64_t num_tokens = 0;
  uint32_t C = 0;
  uint32_t H = 0;
  uint8_t is_swiglu = 1;
  uint8_t has_adaln = 0;
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t has_scale = 1;
  uint8_t has_offset = 0;
  uint8_t _pad[3] = {};
  float eps = 1e-5f;
  const float* ln_s = nullptr;
  const float* ln_b = nullptr;
  const void* w_ab = nullptr;   // SwiGLU: [2*H, C] BF16 (a then b); ReLU: [H, C] BF16.
  const void* w_out = nullptr;  // [C, H] BF16.
  const float* b_1 = nullptr;   // [H] FP32 (ReLU only).
  const float* b_2 = nullptr;   // [C] FP32 (ReLU only).
  const float* adaln_s_ln_s = nullptr;
  const void* adaln_g_w = nullptr;
  const float* adaln_g_b = nullptr;
  const void* adaln_b_w = nullptr;
  const void* og_w = nullptr;
  const float* og_b = nullptr;
};

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)

// Capture-safe stream-keyed cuBLAS handle guard (one handle + mutex per (device, stream))
// with a pre-created per-device fallback handle for unwarmed CUDA-Graph capture streams.
// Eliminates cross-stream races on cublasSetStream/cublasSetWorkspace; zero allocations
// and zero cublasCreate calls during captured execution; caller supplies 256B-aligned >=32 MiB ws.
struct PfCublasSlot {
  std::mutex mu;
  cublasHandle_t handle = nullptr;
  cudaStream_t bound_stream = nullptr;
  bool stream_bound = false;
  void* ws = nullptr;
  uint64_t ws_bytes = 0;
};

class PfScopedCublas {
 public:
  PfScopedCublas(int dev, cudaStream_t stream, void* ws, uint64_t ws_bytes) noexcept {
    static constexpr int kMaxDevs = 32;
    if (dev < 0 || dev >= kMaxDevs || !ws || ws_bytes < AFM_PF_CUBLAS_WS_BYTES) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) return;
    const bool capturing = (cap != cudaStreamCaptureStatusNone);

    static PfCublasSlot dev_fallbacks[kMaxDevs];
    static std::atomic<bool> dev_fb_ready[kMaxDevs]{};

    // Ensure the per-device fallback handle is created on any non-capturing call
    // (before acquiring map_mu or any stream slot mutex to avoid lock nesting).
    if (!capturing && !dev_fb_ready[dev].load(std::memory_order_acquire)) {
      PfCublasSlot& fb = dev_fallbacks[dev];
      std::lock_guard<std::mutex> fb_lock(fb.mu);
      if (!fb.handle) {
        if (cublasCreate(&fb.handle) == CUBLAS_STATUS_SUCCESS) {
          fb.bound_stream = nullptr;
          fb.stream_bound = false;
          if (cublasSetWorkspace(fb.handle, ws, static_cast<size_t>(ws_bytes)) ==
              CUBLAS_STATUS_SUCCESS) {
            fb.ws = ws;
            fb.ws_bytes = ws_bytes;
          } else {
            fb.ws = nullptr;
            fb.ws_bytes = 0;
          }
          dev_fb_ready[dev].store(true, std::memory_order_release);
        } else {
          fb.handle = nullptr;
        }
      }
    }

    PfCublasSlot* slot = nullptr;
    try {
      static std::mutex map_mu;
      static std::map<std::pair<int, uintptr_t>, PfCublasSlot> slots;
      const auto key = std::make_pair(dev, reinterpret_cast<uintptr_t>(stream));
      std::lock_guard<std::mutex> lock(map_mu);
      const auto it = slots.find(key);
      if (it != slots.end()) {
        slot = &it->second;
      } else if (!capturing) {
        slot = &slots[key];
      }
    } catch (...) {
      return;
    }

    if (slot != nullptr) {
      slot_lock_ = std::unique_lock<std::mutex>(slot->mu);
      if (!slot->handle) {
        if (capturing) {
          slot_lock_.unlock();
          slot = nullptr;  // Fall back to pre-created per-device handle below.
        } else {
          if (cublasCreate(&slot->handle) != CUBLAS_STATUS_SUCCESS) {
            slot->handle = nullptr;
            slot_lock_.unlock();
            return;
          }
          slot->bound_stream = nullptr;
          slot->stream_bound = false;
          slot->ws = nullptr;
          slot->ws_bytes = 0;
        }
      }
    }

    if (slot == nullptr) {
      // Unwarmed stream during CUDA Graph capture: borrow pre-created per-device handle.
      // Zero heap allocations and zero cublasCreate calls on this path.
      slot = &dev_fallbacks[dev];
      slot_lock_ = std::unique_lock<std::mutex>(slot->mu);
      if (!slot->handle) {
        slot_lock_.unlock();
        return;  // No handle was ever initialized on dev prior to capture.
      }
    }

    if (!slot->stream_bound || slot->bound_stream != stream) {
      if (cublasSetStream(slot->handle, stream) != CUBLAS_STATUS_SUCCESS) {
        slot->stream_bound = false;
        slot->bound_stream = nullptr;
        slot_lock_.unlock();
        return;
      }
      slot->bound_stream = stream;
      slot->stream_bound = true;
      // cublasSetStream() resets the handle's workspace to the default pool;
      // invalidate cached workspace metadata so cublasSetWorkspace() re-binds it.
      slot->ws = nullptr;
      slot->ws_bytes = 0;
    }
    if (slot->ws != ws || slot->ws_bytes != ws_bytes) {
      if (cublasSetWorkspace(slot->handle, ws, static_cast<size_t>(ws_bytes)) !=
          CUBLAS_STATUS_SUCCESS) {
        slot->ws = nullptr;
        slot->ws_bytes = 0;
        slot_lock_.unlock();
        return;
      }
      slot->ws = ws;
      slot->ws_bytes = ws_bytes;
    }
    handle_ = slot->handle;
  }

  cublasHandle_t get() const noexcept { return handle_; }
  explicit operator bool() const noexcept { return handle_ != nullptr; }

  PfScopedCublas(const PfScopedCublas&) = delete;
  PfScopedCublas& operator=(const PfScopedCublas&) = delete;

 private:
  std::unique_lock<std::mutex> slot_lock_;
  cublasHandle_t handle_ = nullptr;
};

// Row-major BF16 GEMM: C[M, N] = A[M, K] @ B[N, K]^T (PyTorch weight layout).
inline int32_t pf_rm_gemm_nt_bf16(
    cublasHandle_t h, int M, int N, int K,
    const void* A, int lda, const void* B, int ldb, void* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f) noexcept {
  if (!h) return AFM_PF_ERR_CAPTURE_UNSAFE;
  const cublasStatus_t st = cublasGemmEx(
      h, CUBLAS_OP_T, CUBLAS_OP_N,
      N, M, K,
      &alpha,
      B, CUDA_R_16BF, ldb,
      A, CUDA_R_16BF, lda,
      &beta,
      C, CUDA_R_16BF, ldc,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return (st == CUBLAS_STATUS_SUCCESS) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

// Row-major BF16 GEMM: C[M, N] = A[M, K] @ B[K, N].
inline int32_t pf_rm_gemm_nn_bf16(
    cublasHandle_t h, int M, int N, int K,
    const void* A, int lda, const void* B, int ldb, void* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f) noexcept {
  if (!h) return AFM_PF_ERR_CAPTURE_UNSAFE;
  const cublasStatus_t st = cublasGemmEx(
      h, CUBLAS_OP_N, CUBLAS_OP_N,
      N, M, K,
      &alpha,
      B, CUDA_R_16BF, ldb,
      A, CUDA_R_16BF, lda,
      &beta,
      C, CUDA_R_16BF, ldc,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return (st == CUBLAS_STATUS_SUCCESS) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

// Row-major BF16 GEMM: C[M, N] = A[K, M]^T @ B[K, N].
inline int32_t pf_rm_gemm_tn_bf16(
    cublasHandle_t h, int M, int N, int K,
    const void* A, int lda, const void* B, int ldb, void* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f) noexcept {
  if (!h) return AFM_PF_ERR_CAPTURE_UNSAFE;
  const cublasStatus_t st = cublasGemmEx(
      h, CUBLAS_OP_N, CUBLAS_OP_T,
      N, M, K,
      &alpha,
      B, CUDA_R_16BF, ldb,
      A, CUDA_R_16BF, lda,
      &beta,
      C, CUDA_R_16BF, ldc,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return (st == CUBLAS_STATUS_SUCCESS) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

inline uint64_t pf_align256(uint64_t n) noexcept {
  return (n + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
}

// Shared norm & AdaLN launchers implemented in pair_swiglu_tu.cu.
int32_t pf_norm_rows_launch(
    const void* x_in, void* x_out, float* ln_stats_out,
    uint64_t num_rows, uint32_t C,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    const float* gamma, const float* beta, float eps,
    cudaStream_t stream) noexcept;

int32_t pf_adaln_launch(
    const void* a_in, const void* s_cond, void* a_out, void* s_hat_ws,
    const float* s_ln_scale, const void* g_w, const float* g_b, const void* b_w,
    uint64_t num_tokens, uint32_t C, float eps,
    void* tmp_g_ws, void* tmp_b_ws,
    cublasHandle_t h, cudaStream_t stream) noexcept;

int32_t pf_gated_residual_launch(
    const void* res_in, const void* delta_in, const float* bias_f32,
    const void* og_logits, const float* og_bias_f32, void* out,
    uint64_t num_tokens, uint32_t C, cudaStream_t stream) noexcept;

int32_t pf_write_slab_header_async(
    void* dst_slab, const void* hdr_host, uint64_t bytes, cudaStream_t stream) noexcept;

int32_t pf_trans_fwd_launch(
    const PfTransParams& p,
    const void* x_in,
    const void* s_cond,
    void* x_out,
    float* ln_stats_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

int32_t pf_trans_bwd_launch(
    const PfTransParams& p,
    const void* x_in,
    const float* ln_stats_in,
    const void* dx_out,
    void* dx_in,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// ---------------------------------------------------------------------------
// W5-DIFF: Windowed Diffusion Conditioning (AF3_PRE_G_WIN) +
//          Fused C_s=768 AdaLN-SwiGLU & Length-Gated Epilogue Residual
// ---------------------------------------------------------------------------

enum PfDiffCondMode : uint32_t {
  AFM_DIFF_COND_3PROJ = 3u,  // Single site: [g_w; b_w; og_w] = 3 * C_s rows.
  AFM_DIFF_COND_6PROJ = 6u,  // Both sites:  [apb_g; apb_b; apb_og; trans_g; trans_b; trans_og] = 6 * C_s rows.
};

struct PfDiffCondWindowParams {
  uint32_t W_win = 4u;       // Window size in denoising steps (valid: 1..16; standard: {4, 8, 16}).
  uint32_t B = 1u;           // Diffusion samples.
  uint32_t L = 0u;           // Sequence tokens.
  uint32_t C_s = 768u;       // Conditioning channel width.
  uint32_t mode = AFM_DIFF_COND_6PROJ;  // 3 or 6 projections.
  float eps = 1e-5f;
};

struct PfDiffAdalnSwigluParams {
  uint64_t num_tokens = 0u;
  uint32_t C = 768u;
  uint32_t H = 1536u;
  uint32_t arch_id = 120u;        // Used for length-gated epilogue fusion.
  uint32_t seq_len = 0u;          // L (for length-gated auto policy: L>=200 sm_120, L>=800 sm_90).
  uint8_t fuse_res_mode = 0u;     // 0: auto (arch/L gated), 1: force fuse, 2: force unfused.
  uint8_t has_og_gate = 1u;       // 1: apply sigmoid(og_logits + og_b) when og_logits != nullptr.
  uint8_t norm_s_kind = AFM_PF_NORM_LN;  // 0: LN (default), 1: RMSNorm.
  uint8_t _pad = 0u;
  float eps = 1e-5f;
};

// Pure host helper: length-gated epilogue residual fusion policy.
//   sm_90a: L >= 800; sm_120a (and other archs): L >= 200.
inline constexpr bool pf_should_fuse_diff_epilogue_res(
    uint32_t arch_id, uint32_t L) noexcept {
  return (arch_id == 90u) ? (L >= 800u) : (L >= 200u);
}

// Pure host helper: exact VRAM bytes for a conditioning table of W_win steps.
inline constexpr uint64_t pf_diff_cond_window_bytes(
    uint32_t W_win, uint32_t num_blocks, uint32_t B, uint32_t L,
    uint32_t C_s, uint32_t n_proj) noexcept {
  return static_cast<uint64_t>(W_win) * num_blocks * B * L * n_proj * C_s * 2ULL;
}

// Batched windowed AdaLN conditioning projection for W_win steps (1..16):
//   - g_logits, b_proj  use LN_no_offset(s_cond_win) per AF3 Alg. 26.
//   - og_logits         uses RAW s_cond_win (NEVER LN(s_cond)) per AF3 Alg. 26!
// If mode == 6PROJ and s_ln_scale_2 == nullptr (or == s_ln_scale), executes a single
// batched [W_win*B*L, C_s] @ [4*C_s, C_s]^T + [W_win*B*L, C_s] @ [2*C_s, C_s]^T.
// When s_ln_scale_2 != nullptr && s_ln_scale_2 != s_ln_scale, normalizes site 2 separately
// while still using RAW s_cond_win for both og_w projections.
int32_t pf_diff_adaln_cond_window_launch(
    const PfDiffCondWindowParams& p,
    const void* s_cond_win,        // [W_win*B*L, C_s] BF16 (RAW s_cond)
    const float* s_ln_scale,       // [C_s] FP32 (site 1; nullable)
    const float* s_ln_scale_2,     // [C_s] FP32 (optional site 2 for 6PROJ; nullable)
    const void* w_gb_stacked,      // [2*C_s, C_s] (3PROJ) or [4*C_s, C_s] (6PROJ) BF16
    const void* w_og_stacked,      // [C_s, C_s] (3PROJ) or [2*C_s, C_s] (6PROJ) BF16
    void* s_hat_ws,                // [W_win*B*L, C_s] BF16 workspace
    void* out_gb,                  // [W_win*B*L, 2*C_s or 4*C_s] BF16
    void* out_og,                  // [W_win*B*L, C_s or 2*C_s] BF16
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Fused C_s=768 AdaLN-SwiGLU (H % 32 == 0, including H=1536) with <= 45 KiB static SMEM,
// 0 B spills, exact FP32 SiLU, and length-gated epilogue gated residual:
//   a_out = a_in + sigmoid(og_logits + og_b) * (SwiGLU(AdaLN(a_in, g, b)) @ W_out^T)
// NOTE: og_logits MUST be computed from RAW s_cond (not LN(s_cond)) per AF3 Alg. 26!
// May alias a_out == a_in. When epilogue fusion is disabled (fuse_res_mode=2 or auto below
// threshold), writes unfused delta to a_out (or runs pf_gated_residual_launch if requested).
int32_t pf_diff_adaln_swiglu_fused_launch(
    const PfDiffAdalnSwigluParams& p,
    const void* a_in,              // [T, C] BF16
    const void* g_logits,          // [T, C] BF16 (from LN_no_offset(s_cond) @ g_w^T)
    const float* g_b,              // [C] FP32 (nullable)
    const void* b_proj,            // [T, C] BF16 (from LN_no_offset(s_cond) @ b_w^T)
    const void* w_ab,              // [2*H, C] BF16 (w_a [H, C] then w_b [H, C])
    const void* w_out,             // [C, H] BF16
    const void* og_logits,         // [T, C] BF16 (from RAW s_cond @ og_w^T; nullable)
    const float* og_b,             // [C] FP32 (nullable)
    void* a_out,                   // [T, C] BF16 (may alias a_in)
    void* delta_ws,                // optional [T, C] BF16 scratch for unfused path (nullable)
    cudaStream_t stream) noexcept;

// High-occupancy cuBLAS GEMM + fused AdaLN-input + vectorized SwiGLU + fused gated-residual
// launcher for Diffusion C_s=768 (or any C % 8 == 0, H % 8 == 0). Avoids the 24-CTA
// full-weight-restreaming bottleneck at BL=384..12288! Supports interleaved out_gb via
// gb_stride = 2*C (eliminating cudaMemcpy2DAsync deinterleave). Alias-safe for a_out == a_in.
int32_t pf_diff_adaln_swiglu_cublas_launch(
    const PfDiffAdalnSwigluParams& p,
    const void* a_in,              // [T, C] BF16
    const void* g_logits,          // [T, gb_stride] BF16
    const float* g_b,              // [C] FP32 (nullable)
    const void* b_proj,            // [T, gb_stride] BF16 (may be g_logits + C when gb_stride=2*C)
    uint64_t gb_stride,            // Row stride in BF16 elements (C or 2*C)
    const void* w_ab,              // [2*H, C] BF16 (w_a [H, C] then w_b [H, C])
    const void* w_out,             // [C, H] BF16
    const void* og_logits,         // [T, C] BF16 (from RAW s_cond @ og_w^T; nullable)
    const float* og_b,             // [C] FP32 (nullable)
    void* a_out,                   // [T, C] BF16 (may alias a_in)
    void* a_n_ws,                  // [T, C] BF16 (may reuse dead s_hat)
    void* delta_ws,                // [T, C] BF16 (may alias a_n_ws)
    void* ab_h_ws,                 // scratch >= align256(T_c*2*H*2) BF16 (in-place SwiGLU / fused TC)
    uint64_t ab_h_ws_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// ---------------------------------------------------------------------------
// W6-DIFF-FUSION: Zero-Copy Direct Conditioning + Single-Read AdaLN +
//                 Fused OutProj+OG+Residual (eliminates 9,600 D2D memcpys,
//                 2-chunk FFW weight restreaming, and intermediate HBM round-trips!)
// ---------------------------------------------------------------------------

// Direct single-step (W=1) AdaLN conditioning projection directly from slab pointers
// g_w, b_w, og_w with ZERO cudaMemcpyAsync stacking:
//   - s_hat = LN_no_offset(s_cond) * s_ln_scale
//   - [g_logits, b_proj] = s_hat @ [g_w; b_w]^T via 1 cublasGemmStridedBatchedEx (batch=2)
//     when b_w > g_w and pointer delta is 2-byte aligned (else 2 GEMMs)
//   - og_logits = RAW s_cond @ og_w^T (NEVER LN(s_cond) per AF3 Alg. 26!)
int32_t pf_diff_adaln_cond_direct_launch(
    uint64_t num_tokens,
    uint32_t C_s,
    float eps,
    const void* s_cond,            // [T, C_s] BF16 (RAW s_cond)
    const float* s_ln_scale,       // [C_s] FP32 (nullable)
    const void* g_w,               // [C_s, C_s] BF16
    const void* b_w,               // [C_s, C_s] BF16
    const void* og_w,              // [C_s, C_s] BF16
    void* s_hat_ws,                // [T, C_s] BF16
    void* g_logits_out,            // [T, C_s] BF16
    void* b_proj_out,              // [T, C_s] BF16 (contiguous after g_logits_out enables batch=2)
    void* og_logits_out,           // [T, C_s] BF16
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Single-read vectorized AdaLN modulation:
//   a_out = sigmoid(g_logits + g_b) * LN_no_affine(a_in) + b_proj
// Zero __syncthreads() and 1 global read of a_in for C in {64,128,256,384,512,768,1024}.
// Alias-safe for a_out == a_in.
int32_t pf_diff_adaln_norm_modulate_launch(
    const void* a_in,              // [T, C] BF16
    const void* g_logits,          // [T, gb_stride] BF16
    const float* g_b,              // [C] FP32 (nullable)
    const void* b_proj,            // [T, gb_stride] BF16
    uint64_t gb_stride,            // Row stride in BF16 elements (>= C, C % 8 == 0)
    void* a_out,                   // [T, C] BF16 (may alias a_in)
    uint64_t num_tokens,
    uint32_t C,
    float eps,
    cudaStream_t stream) noexcept;

// Fused OutProj + adaLN-Zero gated residual:
//   a_out = a_in + sigmoid(og_logits + og_b) * (x_in @ w_out^T)
// Uses 2-stage cp.async Tensor-Core kernel (<= 24 KiB SMEM, 0 B spills, alias-safe a_out == a_in)
// when fuse_res is true and C/K are 32-aligned; otherwise calls cuBLAS + pf_gated_residual_launch.
int32_t pf_diff_outproj_gated_res_launch(
    uint64_t num_tokens,
    uint32_t K,
    uint32_t C,
    uint8_t fuse_res,
    const void* x_in,              // [T, K] BF16
    const void* w_out,             // [C, K] BF16
    const void* a_in,              // [T, C] BF16 (may alias a_out)
    const void* og_logits,         // [T, C] BF16 (nullable)
    const float* og_b,             // [C] FP32 (nullable)
    void* a_out,                   // [T, C] BF16 (may alias a_in)
    void* delta_ws,                // [T, C] BF16 (used when !fuse_res or alignment fallback)
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Pure constexpr SMEM & tile geometry helper for W6 fused GEMM+epilogue TC kernels.
inline constexpr uint32_t pf_diff_tc_smem_bytes(uint32_t bm, uint32_t bn) noexcept {
  // sH[2][bm][32] BF16 + sW[2][bn][32] BF16 (BK=32, double-buffered).
  return 2u * (bm + bn) * 32u * 2u;
}

// ---------------------------------------------------------------------------
// W7-E: Broadcast s_cond Across B (cond_L) + Grouped 2-Site Direct Conditioning
//   (All existing launcher signatures above remain 100% source & ABI unchanged!)
// ---------------------------------------------------------------------------

// Shared capture-safe per-device SM count cache (implemented in pair_swiglu_tu.cu).
uint32_t pf_cached_sm_count(int dev, cudaStream_t stream) noexcept;

// Gated residual with optional broadcast og_logits: when cond_L > 0 && cond_L < num_tokens,
// og_logits is indexed by (row % cond_L) with ZERO extra HBM allocation or traffic.
int32_t pf_gated_residual_v2_launch(
    const void* res_in,
    const void* delta_in,
    const float* bias_f32,
    const void* og_logits,         // [cond_L or num_tokens, C] BF16 (nullable)
    const float* og_bias_f32,
    void* out,
    uint64_t num_tokens,
    uint32_t C,
    uint64_t cond_L,               // 0 => per-token [num_tokens, C]; >0 => broadcast [cond_L, C]
    cudaStream_t stream) noexcept;

// Grouped 2-site direct conditioning projection (e.g. Attn + FFW sites in one Diffusion block)
// from a shared RAW s_cond [num_tokens, C_s] (set num_tokens = L when scond_broadcast_b == true!):
//   - NEVER assumes s_ln_scale_0 == s_ln_scale_1 (re-normalizes site 1 unless both pointer AND eps match).
//   - Batches (g_w_i, b_w_i) via cublasGemmStridedBatchedEx(batch=2) when contiguous.
//   - Projects BOTH og_out_0 and og_out_1 strictly from RAW s_cond (AF3 Alg. 26!),
//     batching them in 1 cublasGemmStridedBatchedEx(batch=2) when og_w_1 > og_w_0 and
//     og_out_1 == og_out_0 + num_tokens * C_s.
int32_t pf_diff_adaln_cond_direct_2site_launch(
    uint64_t num_tokens,
    uint32_t C_s,
    float eps_0,
    float eps_1,
    const void* s_cond,            // [T, C_s] BF16 (RAW s_cond; T=L when broadcast across B)
    const float* s_ln_scale_0,     // [C_s] FP32 (site 0; nullable)
    const void* g_w_0,
    const void* b_w_0,
    const void* og_w_0,
    const float* s_ln_scale_1,     // [C_s] FP32 (site 1; nullable)
    const void* g_w_1,
    const void* b_w_1,
    const void* og_w_1,
    void* s_hat_ws,                // [T, C_s] BF16 workspace
    void* g_out_0,                 // [T, C_s] BF16
    void* b_out_0,                 // [T, C_s] BF16
    void* og_out_0,                // [T, C_s] BF16
    void* g_out_1,                 // [T, C_s] BF16
    void* b_out_1,                 // [T, C_s] BF16
    void* og_out_1,                // [T, C_s] BF16
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Single-read vectorized AdaLN modulation supporting broadcast conditioning (cond_L > 0):
//   ctok = (cond_L > 0 && cond_L < num_tokens) ? (tok % cond_L) : tok
//   a_out[tok] = sigmoid(g_logits[ctok] + g_b) * LN_no_affine(a_in[tok]) + b_proj[ctok]
int32_t pf_diff_adaln_norm_modulate_v2_launch(
    const void* a_in,              // [T, C] BF16
    const void* g_logits,          // [cond_L or T, gb_stride] BF16
    const float* g_b,              // [C] FP32 (nullable)
    const void* b_proj,            // [cond_L or T, gb_stride] BF16
    uint64_t gb_stride,            // Row stride in BF16 elements (>= C, C % 8 == 0)
    void* a_out,                   // [T, C] BF16 (may alias a_in)
    uint64_t num_tokens,
    uint32_t C,
    float eps,
    uint64_t cond_L,               // 0 => per-token [T, gb_stride]; >0 => row % cond_L broadcast
    cudaStream_t stream) noexcept;

// Fused OutProj + adaLN-Zero gated residual supporting broadcast og_logits (cond_L > 0):
//   ctok = (cond_L > 0 && cond_L < num_tokens) ? (tok % cond_L) : tok
//   a_out[tok] = a_in[tok] + sigmoid(og_logits[ctok] + og_b) * (x_in[tok] @ w_out^T)
int32_t pf_diff_outproj_gated_res_v2_launch(
    uint64_t num_tokens,
    uint32_t K,
    uint32_t C,
    uint8_t fuse_res,
    const void* x_in,              // [T, K] BF16
    const void* w_out,             // [C, K] BF16
    const void* a_in,              // [T, C] BF16 (may alias a_out)
    const void* og_logits,         // [cond_L or T, C] BF16 (nullable)
    const float* og_b,             // [C] FP32 (nullable)
    void* a_out,                   // [T, C] BF16 (may alias a_in)
    void* delta_ws,                // [T, C] BF16 (used when !fuse_res or alignment fallback)
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    uint64_t cond_L,               // 0 => per-token [T, C]; >0 => row % cond_L broadcast
    cudaStream_t stream) noexcept;

// High-occupancy cuBLAS AdaLN-SwiGLU launcher supporting broadcast conditioning (cond_L > 0).
int32_t pf_diff_adaln_swiglu_cublas_v2_launch(
    const PfDiffAdalnSwigluParams& p,
    const void* a_in,              // [T, C] BF16
    const void* g_logits,          // [cond_L or T, gb_stride] BF16
    const float* g_b,              // [C] FP32 (nullable)
    const void* b_proj,            // [cond_L or T, gb_stride] BF16
    uint64_t gb_stride,            // Row stride in BF16 elements (C or 2*C)
    const void* w_ab,              // [2*H, C] BF16 (w_a [H, C] then w_b [H, C])
    const void* w_out,             // [C, H] BF16
    const void* og_logits,         // [cond_L or T, C] BF16 (from RAW s_cond; nullable)
    const float* og_b,             // [C] FP32 (nullable)
    void* a_out,                   // [T, C] BF16 (may alias a_in)
    void* a_n_ws,                  // [T, C] BF16
    void* delta_ws,                // [T, C] BF16 (may alias a_n_ws)
    void* ab_h_ws,                 // scratch >= align256(T_c*2*H*2) BF16
    uint64_t ab_h_ws_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    uint64_t cond_L,               // 0 => per-token; >0 => (t0 + tok) % cond_L broadcast
    cudaStream_t stream) noexcept;

// ---------------------------------------------------------------------------
// Wave 11: Asymmetric AdaLN (C_s_cond != C_s), Double-Gate + Post-LN,
//          RMSNorm AdaLN, Q-Bias Pre-QKNorm, & Blackwell cuBLASLt Tile 20/24
// ---------------------------------------------------------------------------

// Configure cuBLASLt tile override (init-only, !capturing; 0 = auto 20/24, -1 = disable, >0 = force).
void pf_diff_set_cublaslt_tile(int tile) noexcept;

// Pure constexpr small-M TokenDiT / SingleAPB cuBLASLt & split-K policy helpers.
inline constexpr bool pf_diff_is_small_m(int M) noexcept {
  return M > 0 && M <= 512;
}

inline constexpr bool pf_diff_lt_shape_eligible(
    int M, int N, int K, int cc_maj, int tile_req) noexcept {
  if (tile_req > 0) return M > 0 && N > 0 && K > 0;
  if (cc_maj >= 8 && M > 0 && M <= 512 && N >= 256 && K >= 256) return true;
  return cc_maj >= 12 && M >= 192 && K >= 384 && N >= 768;
}

inline constexpr bool pf_diff_should_prefer_splitk(
    int M, int N, int K, uint32_t sm_count) noexcept {
  if (M <= 0 || M > 512 || N <= 0 || K < 512) return false;
  const uint32_t sm = (sm_count > 0u) ? sm_count : 128u;
  const uint32_t est_ctas =
      static_cast<uint32_t>((M + 63) / 64) * static_cast<uint32_t>((N + 127) / 128);
  return est_ctas * 2u < sm;
}

inline constexpr uint32_t pf_diff_small_q_bq(
    uint32_t B, uint32_t L, uint32_t H_s, uint32_t sm_count) noexcept {
  const uint64_t sm = static_cast<uint64_t>((sm_count > 0u) ? sm_count : 128u);
  const uint64_t bh = static_cast<uint64_t>(B) * static_cast<uint64_t>(H_s);
  if (bh * static_cast<uint64_t>((L + 63u) / 64u) >= sm) return 64u;
  if (bh * static_cast<uint64_t>((L + 31u) / 32u) >= sm) return 32u;
  return 16u;
}

// Capture-safe row-major BF16 GEMM C[M,N] = A[M,K] @ B[N,K]^T preferring
// Blackwell sm_120a cuBLASLt tiles 20/24 and small-M (M <= 512) tile/split-K
// plans across sm_80..sm_120a (dynamically loaded libcublasLt with zero
// DT_NEEDED & zero allocs/heuristics in capture).
int32_t pf_diff_gemm_nt_bf16_lt(
    cublasHandle_t h, int dev, cudaStream_t stream,
    void* cublas_ws, uint64_t cublas_ws_bytes,
    int M, int N, int K,
    const void* A, int lda, const void* B, int ldb, void* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f) noexcept;

// In-place FP32 Q-bias addition on packed [num_tokens, 4*HD] QKVG BF16 (before QK-Norm).
int32_t pf_diff_add_q_bias_inplace_launch(
    void* qkvg_inplace, const float* q_b,
    uint64_t num_tokens, uint32_t HD,
    cudaStream_t stream) noexcept;

// Rectangular AdaLN: a_in [T, C_a], s_cond [T, C_cond] -> a_out [T, C_a].
int32_t pf_adaln_asym_launch(
    const void* a_in, const void* s_cond, void* a_out, void* s_hat_ws,
    const float* s_ln_scale, const void* g_w, const float* g_b, const void* b_w,
    uint64_t num_tokens, uint32_t C_a, uint32_t C_cond,
    uint8_t norm_s_kind, float eps,
    void* tmp_g_ws, void* tmp_b_ws,
    cublasHandle_t h, cudaStream_t stream) noexcept;

// Rectangular windowed conditioning projection (C_cond may differ from p.C_s = C_a).
int32_t pf_diff_adaln_cond_window_asym_launch(
    const PfDiffCondWindowParams& p,
    uint32_t C_cond,
    uint8_t norm_s_kind,
    const void* s_cond_win,
    const float* s_ln_scale,
    const float* s_ln_scale_2,
    const void* w_gb_stacked,
    const void* w_og_stacked,
    void* s_hat_ws,
    void* out_gb,
    void* out_og,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Rectangular direct W=1 conditioning (C_cond != C_a, optional RMSNorm on s_cond).
// s_hat_ws must hold >= [num_tokens, C_cond] BF16.
int32_t pf_diff_adaln_cond_direct_asym_launch(
    uint64_t num_tokens,
    uint32_t C_a,
    uint32_t C_cond,
    float eps,
    uint8_t norm_s_kind,
    const void* s_cond,
    const float* s_ln_scale,
    const void* g_w,
    const void* b_w,
    const void* og_w,
    void* s_hat_ws,
    void* g_logits_out,
    void* b_proj_out,
    void* og_logits_out,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Rectangular grouped 2-site direct conditioning (dedupes s_cond [L, C_cond] across B!).
// s_hat_ws must hold >= [num_tokens, C_cond] BF16.
int32_t pf_diff_adaln_cond_direct_2site_asym_launch(
    uint64_t num_tokens,
    uint32_t C_a,
    uint32_t C_cond,
    float eps_0,
    float eps_1,
    uint8_t norm_s_kind,
    const void* s_cond,
    const float* s_ln_scale_0,
    const void* g_w_0,
    const void* b_w_0,
    const void* og_w_0,
    const float* s_ln_scale_1,
    const void* g_w_1,
    const void* b_w_1,
    const void* og_w_1,
    void* s_hat_ws,
    void* g_out_0,
    void* b_out_0,
    void* og_out_0,
    void* g_out_1,
    void* b_out_1,
    void* og_out_1,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Single-read AdaLN modulation supporting broadcast cond_L and norm_kind (LN or RMS).
int32_t pf_diff_adaln_norm_modulate_v3_launch(
    const void* a_in,
    const void* g_logits,
    const float* g_b,
    const void* b_proj,
    uint64_t gb_stride,
    void* a_out,
    uint64_t num_tokens,
    uint32_t C,
    uint8_t norm_kind,
    float eps,
    uint64_t cond_L,
    cudaStream_t stream) noexcept;

// Boltz-2 / BoltzGen double-gated ConditionedTransitionBlock with broadcast cond_L,
// rectangular pre-projected (g_logits, b_proj, og_logits), cuBLASLt tile 20/24 GEMMs,
// and optional post-transition LayerNorm.
//   w_ugv layout: [3*H, C] BF16 = [w_u (linear); w_g (SiLU-gated); w_v (a_to_b)].
//   ab_h_ws_bytes >= align256(T_c * 3 * H * 2).
int32_t pf_diff_adaln_double_gate_cublas_v2_launch(
    const PfDiffAdalnSwigluParams& p,
    const void* a_in,
    const void* g_logits,
    const float* g_b,
    const void* b_proj,
    uint64_t gb_stride,
    const void* w_ugv,
    const void* w_out,
    const void* og_logits,
    const float* og_b,
    const float* post_ln_s,
    const float* post_ln_b,
    uint8_t has_post_ln,
    void* a_out,
    void* a_n_ws,
    void* delta_ws,
    void* ab_h_ws,
    uint64_t ab_h_ws_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    uint64_t cond_L,
    cudaStream_t stream) noexcept;

#endif  // TC2_HAS_CUDA || __CUDACC__

}  // namespace ariax_formers::pf
