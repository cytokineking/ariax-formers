// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Wave 10C: Minimal standalone O+LSE F1-only replay TU for sm_80/86/89/120a TriAttn v6.
//
// Instantiates ONLY v6_kvb_chunk_kernel<true, true/false, false>,
// v6_bias_stats_kernel<true, false>, and v6_bias_stats_tiled_kernel<true, false, false, {0,1}>
// inside an isolated namespace so replay bias matches forward accumulation order bit-for-bit
// (zero duplicate f2/f3/dq/dkv, zero TMA).
// LSE Contract (verified against triattn_sm120a_v6.cuh & pairformer_bwd_tu.cu:2478,2512):
//   ta_o[idx]   = ungated BF16 attention output [H, L, L, 32]
//   ta_lse[idx] = BASE-2 FP32 log-sum-exp: m + log2f(l) (sentinel 1e38f for all-masked rows),
//                 matching ALL v6 fwd/bwd kernels AND pairformer_bwd_tu.cu's lse_log2
//                 (pass already_log2=1 if ever consumed by convert_lse_to_log2_kernel!).
// Supports starting (ending=0), ending (ending=1), end_bias_no_transpose (reserved bit 0x10
// with 0x01 explicit flag), MASK_ALL_VALID (seq_mask_u8==nullptr), and MASK_SEPARABLE_PADDED.
// Reuses existing exported tc2_trunk_sm120a_ta_v6_{fwd,bwd}_cabi from triattn_sm120a_v6_tu.cu
// (plus hidden tc2_trunk_sm120a_ta_v6_bwd_cabi_ebnt for end_bias_no_transpose bwd)
// so edits remain 100% disjoint from other subsystems and preserve C-ABI compatibility.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "../../abi/tc2_arch_ops.h"

#define tc2_ta_v6_sm120 tc2_ta_v6_olse_sm120
#include "triattn_sm120a_v6.cuh"
#undef tc2_ta_v6_sm120

extern "C" {
int tc2_trunk_sm120a_ta_v6_fwd_cabi(
    const void* x, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1, const void* wo, const void* bo_bf16,
    const void* bias_in_opt, void* out, float* stats,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    void* bias_buf, void* bias_t_buf, void* o_buf, float* lse_buf,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* scratch_ptr, size_t scratch_bytes,
    int L, int transposed, float eps, int save_for_bwd, int add_res,
    int dev, void* stream);

int tc2_trunk_sm120a_ta_v6_bwd_cabi(
    const void* x, const void* dout, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1,
    const void* wp_b1, const void* wb, const void* wo, const float* gamma,
    const void* q_tape, const void* k_tape, const void* v_tape, const void* g_tape,
    const void* bias, const void* bias_t_in, const void* o_tape,
    const float* lse, const float* stats,
    void* dpair, void* scratch_ptr, size_t scratch_bytes,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int transposed, int add_res, int add_dz,
    int tape_mode, void* stream);

__attribute__((visibility("hidden"))) int tc2_trunk_sm120a_ta_v6_bwd_cabi_ebnt(
    const void* x, const void* dout, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1,
    const void* wp_b1, const void* wb, const void* wo, const float* gamma,
    const void* q_tape, const void* k_tape, const void* v_tape, const void* g_tape,
    const void* bias, const void* bias_t_in, const void* o_tape,
    const float* lse, const float* stats,
    void* dpair, void* scratch_ptr, size_t scratch_bytes,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int transposed, int add_res, int add_dz,
    int tape_mode, int end_bias_no_transpose, float eps, void* stream);
}  // extern "C"

namespace {

using tc2_ta_v6_olse_sm120::BiasStatsParams;
using tc2_ta_v6_olse_sm120::FastDiv;
using tc2_ta_v6_olse_sm120::KvbParams;
using tc2_ta_v6_olse_sm120::RuntimeCache;
using tc2_ta_v6_olse_sm120::Sm120TriAttnWeights;
using tc2_ta_v6_olse_sm120::bf;
using tc2_ta_v6_olse_sm120::kD;
using tc2_ta_v6_olse_sm120::kH;
using tc2_ta_v6_olse_sm120::kKvbSmem;
using tc2_ta_v6_olse_sm120::resolve_end_bias_no_transpose;
using tc2_ta_v6_olse_sm120::unpack_sm120_ta_weights;
using tc2_ta_v6_olse_sm120::v6_bias_stats_kernel;
using tc2_ta_v6_olse_sm120::v6_bias_stats_tiled_kernel;
using tc2_ta_v6_olse_sm120::v6_kvb_chunk_kernel;

static constexpr uint32_t kOlseMinL = 320u;
static constexpr uint32_t kOlseMaxL = 1920u;

static inline uint64_t align256_u64(uint64_t x) noexcept {
  return (x + 255ULL) & ~255ULL;
}

static inline bool is_aligned_ptr(const void* p, uintptr_t align) noexcept {
  return (p == nullptr) || ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

static inline bool ranges_overlap(
    const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0ULL || b_bytes == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return pa < pb + b_bytes && pb < pa + a_bytes;
}

static inline bool slice_valid(
    const void* base, uint64_t total_bytes, const Tc2TapeSlice& s, uint64_t min_bytes) noexcept {
  if (!base || s.bytes < min_bytes || (s.offset & 15ULL) != 0ULL) return false;
  if (s.offset > total_bytes || s.bytes > total_bytes - s.offset) return false;
  return true;
}

static inline bool olse_l_ok(uint32_t L) noexcept {
  // W15-HF2: Match Turn 106 odd-L ta_v6 unlock; v6 pads bias internally to round_up_8(L).
  return L >= kOlseMinL && L <= kOlseMaxL;
}

static inline Tc2Status map_cuda_err(cudaError_t e) noexcept {
  if (e == cudaSuccess) return TC2_OK;
  if (e == cudaErrorInvalidValue) return TC2_ERR_INVALID_ARG;
  if (e == cudaErrorMemoryAllocation) return TC2_ERR_OOM;
  return TC2_ERR_CUDA;
}

}  // namespace

extern "C" {

int tc2_w10c_sm120a_ta_v6_olse_warmup(int dev) {
  int prev = 0;
  bool switched = false;
  if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
    if (cudaSetDevice(dev) != cudaSuccess) return static_cast<int>(TC2_ERR_CUDA);
    switched = true;
  }
  cudaError_t e = RuntimeCache::set_smem(
      (const void*)v6_kvb_chunk_kernel<true, true, false>, kKvbSmem, nullptr);
  if (e == cudaSuccess) {
    e = RuntimeCache::set_smem(
        (const void*)v6_kvb_chunk_kernel<true, false, false>, kKvbSmem, nullptr);
  }
  if (e == cudaSuccess) {
    cudaFuncAttributes fa{};
    e = cudaFuncGetAttributes(&fa, (const void*)v6_kvb_chunk_kernel<true, true, false>);
    if (e == cudaSuccess) {
      e = cudaFuncGetAttributes(&fa, (const void*)v6_kvb_chunk_kernel<true, false, false>);
    }
    if (e == cudaSuccess) {
      e = cudaFuncGetAttributes(&fa, (const void*)v6_bias_stats_kernel<true, false>);
    }
    if (e == cudaSuccess) {
      e = cudaFuncGetAttributes(&fa, (const void*)v6_bias_stats_tiled_kernel<true, false, false, false>);
    }
    if (e == cudaSuccess) {
      e = cudaFuncGetAttributes(&fa, (const void*)v6_bias_stats_tiled_kernel<true, false, false, true>);
    }
  }
  (void)RuntimeCache::sm_count(dev);
  if (switched) (void)cudaSetDevice(prev);
  return static_cast<int>(map_cuda_err(e));
}

// Forward pass for O+LSE partial attention tape on sm_80/86/89/120a.
// Carves ephemeral K/V/bias from the front of ctx.scratch_ptr (strictly disjoint from the
// remaining v6 scratch tail) and writes ONLY ta_o, ta_lse, ta_st_in onto tape.
Tc2Status tc2_w10c_sm120a_ta_v6_fwd_olse(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->C_z != kD || !olse_l_ok(args->dims->L)) return TC2_ERR_INVALID_ARG;
  if (args->z_in.dtype != TC2_DTYPE_BF16 || args->z_out.dtype != TC2_DTYPE_BF16 ||
      args->z_in.cols != kD || args->z_out.cols != kD ||
      args->z_in.ld != kD || args->z_out.ld != kD ||
      !args->z_in.ptr || !args->z_out.ptr || args->ln_stats_out.valid != 0) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!args->ctx->tape_base || args->ctx->tape_bytes == 0ULL ||
      !args->ctx->scratch_ptr || args->ctx->scratch_bytes == 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_aligned_ptr(args->z_in.ptr, 16) || !is_aligned_ptr(args->z_out.ptr, 16) ||
      !is_aligned_ptr(args->ctx->tape_base, 16) || !is_aligned_ptr(args->ctx->scratch_ptr, 16)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int L = static_cast<int>(args->dims->L);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (args->z_in.rows < T || args->z_out.rows < T) return TC2_ERR_INVALID_ARG;

  Sm120TriAttnWeights w{};
  if (!unpack_sm120_ta_weights(args->ctx->weight_slab_base, args->weights, &w)) {
    return TC2_ERR_INVALID_ARG;
  }

  const int idx = args->ending ? 1 : 0;
  const uint64_t pair_b = T * static_cast<uint64_t>(kD) * sizeof(bf);
  const uint64_t b_bytes = static_cast<uint64_t>(kH) * T * sizeof(bf);
  const uint64_t lse_b = static_cast<uint64_t>(kH) * T * sizeof(float);
  const uint64_t st_b = 2ULL * T * sizeof(float);
  const auto& so = args->tape->ta_o[idx];
  const auto& sl = args->tape->ta_lse[idx];
  const auto& ss = args->tape->ta_st_in[idx];
  if (!slice_valid(args->ctx->tape_base, args->ctx->tape_bytes, so, pair_b) ||
      !slice_valid(args->ctx->tape_base, args->ctx->tape_bytes, sl, lse_b) ||
      !slice_valid(args->ctx->tape_base, args->ctx->tape_bytes, ss, st_b)) {
    return TC2_ERR_INVALID_ARG;
  }
  uint8_t* tb = static_cast<uint8_t*>(args->ctx->tape_base);
  const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint64_t keep_b = static_cast<uint64_t>(L) * static_cast<uint64_t>(kD);
  if (ranges_overlap(args->z_in.ptr, pair_b, args->z_out.ptr, pair_b)) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2TapeSlice s_arr[3] = {so, sl, ss};
  for (int i = 0; i < 3; ++i) {
    for (int j = i + 1; j < 3; ++j) {
      if (ranges_overlap(tb + s_arr[i].offset, s_arr[i].bytes,
                         tb + s_arr[j].offset, s_arr[j].bytes)) {
        return TC2_ERR_INVALID_ARG;
      }
    }
    if (ranges_overlap(args->z_in.ptr, pair_b, tb + s_arr[i].offset, s_arr[i].bytes) ||
        ranges_overlap(args->z_out.ptr, pair_b, tb + s_arr[i].offset, s_arr[i].bytes) ||
        ranges_overlap(args->ctx->scratch_ptr, args->ctx->scratch_bytes,
                       tb + s_arr[i].offset, s_arr[i].bytes) ||
        ranges_overlap(seq_mask, static_cast<uint64_t>(L), tb + s_arr[i].offset, s_arr[i].bytes) ||
        ranges_overlap(args->keep_u8, keep_b, tb + s_arr[i].offset, s_arr[i].bytes) ||
        ranges_overlap(args->keep_rate_ptr, sizeof(float), tb + s_arr[i].offset, s_arr[i].bytes)) {
      return TC2_ERR_INVALID_ARG;
    }
  }

  const uint64_t p_step = align256_u64(pair_b);
  const uint64_t b_step = align256_u64(b_bytes);
  const uint64_t tmp_need = 2ULL * p_step + b_step;
  if (args->ctx->scratch_bytes <= tmp_need) return TC2_ERR_OOM;

  uint8_t* sc = static_cast<uint8_t*>(args->ctx->scratch_ptr);
  void* k_tmp = sc;
  void* v_tmp = sc + p_step;
  void* b_tmp = sc + 2ULL * p_step;
  void* tail_sc = sc + tmp_need;
  const size_t tail_bytes = static_cast<size_t>(args->ctx->scratch_bytes - tmp_need);

  const bool ebnt = (args->ending != 0) && resolve_end_bias_no_transpose(args->reserved);
  const void* bias_in_opt = nullptr;
  if (ebnt) {
    // ending==1 && end_bias_no_transpose: precompute bias from untransposed x[q, k] while
    // fwd_cabi runs Q/K/V/G/stats from transposed x[k, q] with zero extra bias pass.
    BiasStatsParams bp{};
    bp.x = static_cast<const bf*>(args->z_in.ptr);
    bp.mask = seq_mask;
    bp.wp_f1 = w.wp_f1;
    bp.bvec_f1 = w.bvec_f1;
    bp.bias = static_cast<bf*>(b_tmp);
    bp.bias_t = nullptr;
    bp.stats = nullptr;
    bp.eps = args->eps;
    bp.L = L;
    bp.transposed = 0;
    const dim3 bs_grid(static_cast<unsigned>((L + 31) / 32), static_cast<unsigned>((L + 31) / 32));
    v6_bias_stats_tiled_kernel<true, false, false, false><<<
        bs_grid, 256, 0, static_cast<cudaStream_t>(args->ctx->stream)>>>(bp);
    const cudaError_t be = cudaGetLastError();
    if (be != cudaSuccess) return map_cuda_err(be);
    bias_in_opt = b_tmp;
  }

  const int rc = tc2_trunk_sm120a_ta_v6_fwd_cabi(
      args->z_in.ptr, seq_mask,
      w.wp_f1, w.bvec_f1, w.wo, w.bo_bf16, bias_in_opt,
      args->z_out.ptr, reinterpret_cast<float*>(tb + ss.offset),
      nullptr, k_tmp, v_tmp, nullptr,
      b_tmp, nullptr, tb + so.offset, reinterpret_cast<float*>(tb + sl.offset),
      args->keep_u8, args->keep_rate_ptr,
      tail_sc, tail_bytes,
      L, args->ending ? 1 : 0, args->eps, /*save_for_bwd=*/1, args->add_residual != 0 ? 1 : 0,
      static_cast<int>(args->ctx->device_ordinal), args->ctx->stream);
  return map_cuda_err(static_cast<cudaError_t>(rc));
}

// Single-launch F1-only replay for O+LSE partial attention tape: reads saved ta_st_in from
// olse_ctx/olse_bt and materializes [K, V, Q, G] + bias into args->ctx/args->tape (persistent
// replay region). Skips F2 and F3 completely!
Tc2Status tc2_w10c_sm120a_ta_v6_f1_replay(
    const Tc2TriAttnFwdArgs* args,
    const Tc2ExecContext* olse_ctx,
    const Tc2BlockTapeDesc* olse_bt) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape ||
      !olse_ctx || !olse_bt) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->C_z != kD || !olse_l_ok(args->dims->L)) return TC2_ERR_INVALID_ARG;
  if (args->z_in.dtype != TC2_DTYPE_BF16 || args->z_in.cols != kD ||
      args->z_in.ld != kD || !args->z_in.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!args->ctx->tape_base || args->ctx->tape_bytes == 0ULL ||
      !olse_ctx->tape_base || olse_ctx->tape_bytes == 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_aligned_ptr(args->z_in.ptr, 16) ||
      !is_aligned_ptr(args->ctx->tape_base, 16) ||
      !is_aligned_ptr(olse_ctx->tape_base, 16)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int L = static_cast<int>(args->dims->L);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (args->z_in.rows < T) return TC2_ERR_INVALID_ARG;

  Sm120TriAttnWeights w{};
  if (!unpack_sm120_ta_weights(args->ctx->weight_slab_base, args->weights, &w)) {
    return TC2_ERR_INVALID_ARG;
  }

  const int idx = args->ending ? 1 : 0;
  const uint64_t pair_b = T * static_cast<uint64_t>(kD) * sizeof(bf);
  const uint64_t p_step = align256_u64(pair_b);
  const uint64_t b_bytes = static_cast<uint64_t>(kH) * T * sizeof(bf);
  const uint64_t st_b = 2ULL * T * sizeof(float);
  const auto& sq = args->tape->ta_qkvg[idx];
  const auto& sb = args->tape->ta_bias[idx];
  const auto& ss = olse_bt->ta_st_in[idx];
  if (!slice_valid(args->ctx->tape_base, args->ctx->tape_bytes, sq, 4ULL * p_step) ||
      !slice_valid(args->ctx->tape_base, args->ctx->tape_bytes, sb, b_bytes) ||
      !slice_valid(olse_ctx->tape_base, olse_ctx->tape_bytes, ss, st_b)) {
    return TC2_ERR_INVALID_ARG;
  }
  uint8_t* rtb = static_cast<uint8_t*>(args->ctx->tape_base);
  const uint8_t* otb = static_cast<const uint8_t*>(olse_ctx->tape_base);
  void* qkvg_ptr = rtb + sq.offset;
  void* bias_ptr = rtb + sb.offset;
  const void* st_ptr = otb + ss.offset;
  const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
  if (ranges_overlap(qkvg_ptr, 4ULL * p_step, bias_ptr, b_bytes) ||
      ranges_overlap(qkvg_ptr, 4ULL * p_step, args->z_in.ptr, pair_b) ||
      ranges_overlap(bias_ptr, b_bytes, args->z_in.ptr, pair_b) ||
      ranges_overlap(qkvg_ptr, 4ULL * p_step, st_ptr, st_b) ||
      ranges_overlap(bias_ptr, b_bytes, st_ptr, st_b) ||
      ranges_overlap(qkvg_ptr, 4ULL * p_step, seq_mask, static_cast<uint64_t>(L)) ||
      ranges_overlap(bias_ptr, b_bytes, seq_mask, static_cast<uint64_t>(L))) {
    return TC2_ERR_INVALID_ARG;
  }

  const bool ebnt = (args->ending != 0) && resolve_end_bias_no_transpose(args->reserved);
  const bool fwd_chunked = (L > 320);  // choose_fwd_chunk_rows caps c <= 320 for L > 256.
  const bool sep_bias = fwd_chunked || ebnt;
  KvbParams kp{};
  kp.x = static_cast<const bf*>(args->z_in.ptr);
  kp.mask = seq_mask;
  kp.wp_f1 = w.wp_f1;
  kp.bvec_f1 = w.bvec_f1;
  kp.stats_in = static_cast<const float*>(st_ptr);
  kp.k_out = static_cast<bf*>(qkvg_ptr);
  kp.v_out = reinterpret_cast<bf*>(rtb + sq.offset + p_step);
  kp.q_out = reinterpret_cast<bf*>(rtb + sq.offset + 2ULL * p_step);
  kp.g_out = reinterpret_cast<bf*>(rtb + sq.offset + 3ULL * p_step);
  kp.bias_out = sep_bias ? nullptr : static_cast<bf*>(bias_ptr);
  kp.bias_t_out = nullptr;
  kp.stats_out = nullptr;
  kp.q_head_stride = static_cast<uint32_t>(T);
  kp.q_off = 0u;
  kp.g_off = 0u;
  kp.kv_head_stride = static_cast<uint32_t>(T);
  kp.kv_off = 0u;
  kp.eps = args->eps;
  kp.L = L;
  kp.row_off = 0;
  kp.row_cnt = L;
  kp.transposed = args->ending ? 1 : 0;

  const FastDiv fd_L(static_cast<uint32_t>(L));
  const unsigned g_kvb = static_cast<unsigned>((T + 127ULL) / 128ULL);
  if (sep_bias) {
    // Match forward bias accumulation (per-lane FP32 FMA + qsum) bit-for-bit using
    // coalesced 32x32 SMEM-tiled bias kernel (with bp.transposed=0 for end_bias_no_transpose).
    v6_kvb_chunk_kernel<true, false, false><<<
        g_kvb, 256, kKvbSmem, static_cast<cudaStream_t>(args->ctx->stream)>>>(kp, fd_L);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return map_cuda_err(e);
    BiasStatsParams bp{};
    bp.x = kp.x;
    bp.mask = kp.mask;
    bp.wp_f1 = w.wp_f1;
    bp.bvec_f1 = w.bvec_f1;
    bp.bias = static_cast<bf*>(bias_ptr);
    bp.bias_t = nullptr;
    bp.stats = nullptr;
    bp.eps = args->eps;
    bp.L = L;
    bp.transposed = ebnt ? 0 : kp.transposed;
    const dim3 bs_grid(static_cast<unsigned>((L + 31) / 32), static_cast<unsigned>((L + 31) / 32));
    if (bp.transposed) {
      v6_bias_stats_tiled_kernel<true, false, false, true><<<
          bs_grid, 256, 0, static_cast<cudaStream_t>(args->ctx->stream)>>>(bp);
    } else {
      v6_bias_stats_tiled_kernel<true, false, false, false><<<
          bs_grid, 256, 0, static_cast<cudaStream_t>(args->ctx->stream)>>>(bp);
    }
    return map_cuda_err(cudaGetLastError());
  }
  v6_kvb_chunk_kernel<true, true, false><<<
      g_kvb, 256, kKvbSmem, static_cast<cudaStream_t>(args->ctx->stream)>>>(kp, fd_L);
  return map_cuda_err(cudaGetLastError());
}

// Backward pass for O+LSE partial attention tape: reads [K, V, Q, G] + bias from
// args->ctx/args->tape (persistent replay region) and ta_o, ta_lse, ta_st_in from
// olse_ctx/olse_bt (tape). Always runs tape_mode=1 (zero Q/G recompute) and bias_t_in=nullptr.
Tc2Status tc2_w10c_sm120a_ta_v6_bwd_olse(
    const Tc2TriAttnBwdArgs* args,
    const Tc2ExecContext* olse_ctx,
    const Tc2BlockTapeDesc* olse_bt) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape ||
      !olse_ctx || !olse_bt) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->C_z != kD || !olse_l_ok(args->dims->L)) return TC2_ERR_INVALID_ARG;
  if (args->z_in.dtype != TC2_DTYPE_BF16 || args->dz_out.dtype != TC2_DTYPE_BF16 ||
      args->dz_in.dtype != TC2_DTYPE_BF16 ||
      args->z_in.cols != kD || args->dz_out.cols != kD || args->dz_in.cols != kD ||
      args->z_in.ld != kD || args->dz_out.ld != kD || args->dz_in.ld != kD ||
      !args->z_in.ptr || !args->dz_out.ptr || !args->dz_in.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!args->ctx->scratch_ptr || args->ctx->scratch_bytes == 0ULL ||
      !args->ctx->tape_base || args->ctx->tape_bytes == 0ULL ||
      !olse_ctx->tape_base || olse_ctx->tape_bytes == 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_aligned_ptr(args->z_in.ptr, 16) || !is_aligned_ptr(args->dz_out.ptr, 16) ||
      !is_aligned_ptr(args->dz_in.ptr, 16) || !is_aligned_ptr(args->ctx->scratch_ptr, 16) ||
      !is_aligned_ptr(args->ctx->tape_base, 16) || !is_aligned_ptr(olse_ctx->tape_base, 16)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int L = static_cast<int>(args->dims->L);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (args->z_in.rows < T || args->dz_out.rows < T || args->dz_in.rows < T) {
    return TC2_ERR_INVALID_ARG;
  }

  Sm120TriAttnWeights w{};
  if (!unpack_sm120_ta_weights(args->ctx->weight_slab_base, args->weights, &w)) {
    return TC2_ERR_INVALID_ARG;
  }

  const int idx = args->ending ? 1 : 0;
  const uint64_t pair_b = T * static_cast<uint64_t>(kD) * sizeof(bf);
  const uint64_t p_step = align256_u64(pair_b);
  const uint64_t b_bytes = static_cast<uint64_t>(kH) * T * sizeof(bf);
  const uint64_t lse_b = static_cast<uint64_t>(kH) * T * sizeof(float);
  const uint64_t st_b = 2ULL * T * sizeof(float);
  const auto& sq = args->tape->ta_qkvg[idx];
  const auto& sb = args->tape->ta_bias[idx];
  const auto& so = olse_bt->ta_o[idx];
  const auto& sl = olse_bt->ta_lse[idx];
  const auto& ss = olse_bt->ta_st_in[idx];
  if (!slice_valid(args->ctx->tape_base, args->ctx->tape_bytes, sq, 4ULL * p_step) ||
      !slice_valid(args->ctx->tape_base, args->ctx->tape_bytes, sb, b_bytes) ||
      !slice_valid(olse_ctx->tape_base, olse_ctx->tape_bytes, so, pair_b) ||
      !slice_valid(olse_ctx->tape_base, olse_ctx->tape_bytes, sl, lse_b) ||
      !slice_valid(olse_ctx->tape_base, olse_ctx->tape_bytes, ss, st_b)) {
    return TC2_ERR_INVALID_ARG;
  }

  const uint8_t* rtb = static_cast<const uint8_t*>(args->ctx->tape_base);
  const uint8_t* otb = static_cast<const uint8_t*>(olse_ctx->tape_base);
  if (ranges_overlap(args->dz_in.ptr, pair_b, otb + so.offset, so.bytes) ||
      ranges_overlap(args->dz_in.ptr, pair_b, otb + sl.offset, sl.bytes) ||
      ranges_overlap(args->dz_in.ptr, pair_b, otb + ss.offset, ss.bytes) ||
      ranges_overlap(args->dz_in.ptr, pair_b, rtb + sq.offset, sq.bytes) ||
      ranges_overlap(args->dz_in.ptr, pair_b, rtb + sb.offset, sb.bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const bool ebnt = (args->ending != 0) && resolve_end_bias_no_transpose(args->reserved[0]);
  const int rc = ebnt
      ? tc2_trunk_sm120a_ta_v6_bwd_cabi_ebnt(
            args->z_in.ptr, args->dz_out.ptr, seq_mask,
            w.wp_f1, w.bvec_f1, w.wp_b1, w.wb, w.wo, w.gamma,
            rtb + sq.offset + 2ULL * p_step,  // q_tape
            rtb + sq.offset,                  // k_tape
            rtb + sq.offset + p_step,         // v_tape
            rtb + sq.offset + 3ULL * p_step,  // g_tape
            rtb + sb.offset,                  // bias
            nullptr,                          // bias_t_in
            otb + so.offset,                  // o_tape
            reinterpret_cast<const float*>(otb + sl.offset),
            reinterpret_cast<const float*>(otb + ss.offset),
            args->dz_in.ptr,
            args->ctx->scratch_ptr, static_cast<size_t>(args->ctx->scratch_bytes),
            args->keep_u8, args->keep_rate_ptr,
            L, 1,
            args->add_residual != 0 ? 1 : 0,
            args->cotangent.add_dz != 0 ? 1 : 0,
            /*tape_mode=*/1, /*end_bias_no_transpose=*/1, args->eps, args->ctx->stream)
      : tc2_trunk_sm120a_ta_v6_bwd_cabi(
            args->z_in.ptr, args->dz_out.ptr, seq_mask,
            w.wp_f1, w.bvec_f1, w.wp_b1, w.wb, w.wo, w.gamma,
            rtb + sq.offset + 2ULL * p_step,  // q_tape
            rtb + sq.offset,                  // k_tape
            rtb + sq.offset + p_step,         // v_tape
            rtb + sq.offset + 3ULL * p_step,  // g_tape
            rtb + sb.offset,                  // bias
            nullptr,                          // bias_t_in
            otb + so.offset,                  // o_tape
            reinterpret_cast<const float*>(otb + sl.offset),
            reinterpret_cast<const float*>(otb + ss.offset),
            args->dz_in.ptr,
            args->ctx->scratch_ptr, static_cast<size_t>(args->ctx->scratch_bytes),
            args->keep_u8, args->keep_rate_ptr,
            L, args->ending ? 1 : 0,
            args->add_residual != 0 ? 1 : 0,
            args->cotangent.add_dz != 0 ? 1 : 0,
            /*tape_mode=*/1, args->ctx->stream);
  return map_cuda_err(static_cast<cudaError_t>(rc));
}

}  // extern "C"
