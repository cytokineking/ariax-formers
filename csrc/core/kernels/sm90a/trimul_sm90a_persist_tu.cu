// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
// Standalone isolated device TU for W10B-TM-PERSIST + W14-8 V2 + W16-4 V3
// (Hopper sm_90a Persistent Weight-Pinned TMA+WGMMA TriMul K1/K3/B1/B7_alg +
//  Independent A/B Pitch-64 + Device-Cached CUtensorMap Pool + Standalone
//  tc2_sm90a_trimul_persist_{fwd,bwd} fallback covering L in [1, 16384]).
#include "afm_env.hpp"
#include "trimul_sm90a_persist.cuh"
#include "../../core/tc2_l2_pdl.cuh"
#include "../../core/tc2_raii.hpp"
#include "../../core/tc2_trunk_internal.hpp"
#include "../../core/tc2_weight_layout.hpp"
#include "../../core/afm_cuda_runtime.cuh"

#include <cublas_v2.h>

#include <climits>
#include <cmath>
#include <cstdlib>

extern "C" {
__attribute__((weak)) int tc2_sm90_tm_k2_tma_enabled(void);
__attribute__((weak)) int tc2_sm90_tm_k2_tma_fwd(
    int L, int Ls, int outgoing,
    const void* A_base, const void* B_base, const void* mask_u8,
    void* out_base, float out_scale, void* stream);
__attribute__((weak)) int tc2_sm90_tm_b2_tma_joint_dadb(
    int L, int Ls, int outgoing,
    const void* dT_base, const void* A_base, const void* B_base, const void* mask_u8,
    void* dA_out, void* dB_out, float out_scale, void* stream);
}  // extern "C"

namespace tc2_tm_persist_sm90 {
namespace {

inline int round_up_8(int x) noexcept { return (x + 7) & ~7; }

inline bool valid_shape(int L, int Ls) noexcept {
  if (L < 64 || L > 16384 || Ls < round_up_8(L) || Ls < 64 || Ls > 16384 || (Ls % 8) != 0) return false;
  const uint64_t ts = static_cast<uint64_t>(L) * static_cast<uint64_t>(Ls);
  return ts <= static_cast<uint64_t>(INT_MAX - 127);
}

inline bool valid_ab_shape(int L, int Ls_tri, int Ls_ab) noexcept {
  return valid_shape(L, Ls_tri) && valid_shape(L, Ls_ab) && ((Ls_ab & 63) == 0 || Ls_ab == Ls_tri);
}

inline bool encode_w1_n128_map(CUtensorMap* out, const bf* w1) {
  return global_tma_pool().get_or_encode(
      out, w1, 128ULL, 512ULL, 128ULL * 2ULL, 64u, 64u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, "w1_64x64");
}

inline bool encode_w1_b7_map(CUtensorMap* out, const bf* w1) {
  return global_tma_pool().get_or_encode(
      out, w1, 128ULL, 512ULL, 128ULL * 2ULL, 64u, 32u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, "w1_64x32");
}

inline bool encode_w128_map(CUtensorMap* out, const bf* w, const char* tag) {
  return global_tma_pool().get_or_encode(
      out, w, 128ULL, 128ULL, 128ULL * 2ULL, 64u, 64u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, tag);
}

inline bool encode_planes_32x64_map(CUtensorMap* out, const void* planes, uint64_t ts64, const char* tag) {
  return global_tma_pool().get_or_encode(
      out, planes, ts64, 256ULL, ts64 * 2ULL, 64u, 32u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, tag);
}

inline bool encode_planes_64x64_map(CUtensorMap* out, const void* planes, uint64_t ts64, const char* tag) {
  return global_tma_pool().get_or_encode(
      out, planes, ts64, 256ULL, ts64 * 2ULL, 64u, 64u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, tag);
}

inline bool ptr_aligned_16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

inline bool v2_enabled() noexcept {
  static const bool en = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_TM_PERSIST_V2", "TC2_TRUNK_SM90_TM_PERSIST_V2");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return en;
}

inline bool v3_persist_enabled() noexcept {
  static const bool en = []() noexcept {
    if (!v2_enabled()) return false;
    const char* v = ariax_formers::afm_getenv("AFM_SM90_TM_V3_PERSIST", "TC2_TRUNK_SM90_TM_V3_PERSIST");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return en;
}

inline bool encode_tri_64x64_map(CUtensorMap* out, const void* tri, uint64_t ts64, const char* tag) {
  return global_tma_pool().get_or_encode(
      out, tri, ts64, 128ULL, ts64 * 2ULL, 64u, 64u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, tag);
}

inline bool encode_c128_32x64_map(CUtensorMap* out, const void* p, uint64_t ts64, const char* tag) {
  return global_tma_pool().get_or_encode(
      out, p, ts64, 128ULL, ts64 * 2ULL, 64u, 32u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, tag);
}

// Stage-1 verified H100 winners (opt-out via TC2_TRUNK_SM90_TM_V3_PERSIST=0):
//   - kEnableB1rPinDb = true  (-0.5%..-2.5% across L=195..800, 0 B stack, 0 B spills, relL2=0.0)
//   - kEnableB7Dbw    = true  (-0.7%..-5.6% vs b7_3cta_noef across 9/10 lengths, 396 CTAs, relL2=0.0)
// (Killed in Stage-1: b7_w1pin 1-CTA, k1_2cta_boust, k3_2cta_pin_db.)
static constexpr bool kEnableB1rPinDb = true;
static constexpr bool kEnableB7Dbw = true;

constexpr uint64_t persist_align256(uint64_t n) noexcept {
  return (n + 255ULL) & ~255ULL;
}

inline bool ptr_aligned_to(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

inline bool range_valid(const void* p, uint64_t bytes) noexcept {
  if (!p) return bytes == 0ULL;
  return bytes <= UINT64_MAX - static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}

inline bool ranges_overlap(const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0ULL || bb == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  return (pa <= pb) ? (static_cast<uint64_t>(pb - pa) < ab)
                    : (static_cast<uint64_t>(pa - pb) < bb);
}

struct LiveRange {
  const void* ptr;
  uint64_t bytes;
  bool writable;
};

inline bool validate_live_ranges(const LiveRange* rs, int n) noexcept {
  for (int i = 0; i < n; ++i) {
    if (!range_valid(rs[i].ptr, rs[i].bytes)) return false;
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if ((rs[i].writable || rs[j].writable) &&
          ranges_overlap(rs[i].ptr, rs[i].bytes, rs[j].ptr, rs[j].bytes)) {
        return false;
      }
    }
  }
  return true;
}

struct PersistScratchBump {
  uint8_t* base = nullptr;
  uint64_t cap = 0;
  uint64_t cur = 0;
  template <typename T>
  T* take(uint64_t count) noexcept {
    if (count > UINT64_MAX / sizeof(T)) return nullptr;
    const uint64_t bytes = count * sizeof(T);
    const uint64_t start = persist_align256(cur);
    if (start < cur || bytes > UINT64_MAX - start) return nullptr;
    const uint64_t end = start + bytes;
    if (!base || end > cap) return nullptr;
    cur = end;
    return reinterpret_cast<T*>(base + start);
  }
};

struct PersistWeights {
  const bf* w1;
  const bf* wo;
  const bf* wgo;
  const float* bg_bias;
  const float* bp_bias;
  const float* bo_bias;
  const float* bgo_bias;
  const float* gi;
  const float* bi;
  const float* go;
  const float* bo_ln;
};

inline bool unpack_persist_weights(
    const Tc2ExecContext* ctx, const Tc2Dims* dims, const Tc2SublayerWeightDesc* wdesc,
    int outgoing, PersistWeights* out,
    uint64_t* out_slab_bytes = nullptr, uint32_t* out_blk_idx = nullptr,
    bool* out_raw_blk = nullptr) noexcept {
  if (!ctx || !ctx->weight_slab_base || !dims || !wdesc || !out) return false;
  if (ctx->arch_id != TC2_ARCH_SM90A) return false;
  if (dims->N_blocks == 0u || dims->N_blocks > TC2_MAX_EVOFORMER_BLOCKS) return false;
  if (!ptr_aligned_to(ctx->weight_slab_base, TC2_WEIGHT_SLAB_ALIGN)) return false;
  const bool raw_blk = (wdesc->flags & TC2_WFLAG_RAW_BLOCK_PAYLOAD) != 0u;
  if (raw_blk && dims->N_blocks != 1u) return false;
  const uint64_t data_off = raw_blk ? 0ULL : tc2::trunk::wl_data_offset(dims->N_blocks);
  const uint64_t blk_bytes = tc2::trunk::wl_block_bytes(TC2_ARCH_SM90A);
  const uint64_t total_slab = raw_blk ? blk_bytes : tc2::trunk::wl_total_slab_bytes(TC2_ARCH_SM90A, dims->N_blocks);
  if (!range_valid(ctx->weight_slab_base, total_slab)) return false;
  if ((wdesc->offset % TC2_WEIGHT_SLAB_ALIGN) != 0ULL) return false;
  if (wdesc->offset < data_off || wdesc->offset > total_slab || wdesc->bytes > total_slab - wdesc->offset) return false;
  const uint64_t blk_idx = raw_blk ? 0ULL : ((wdesc->offset - data_off) / blk_bytes);
  if (blk_idx >= dims->N_blocks) return false;
  const Tc2BlockWeightOffsets expected_blk = raw_blk
      ? tc2::trunk::wl_compute_raw_block_offsets(TC2_ARCH_SM90A)
      : tc2::trunk::wl_compute_block_offsets(TC2_ARCH_SM90A, dims->N_blocks, static_cast<uint32_t>(blk_idx));
  const Tc2SublayerWeightDesc& exp = outgoing ? expected_blk.trimul_out : expected_blk.trimul_in;
  if (wdesc->offset != exp.offset || wdesc->bytes != exp.bytes ||
      wdesc->layout_kind != exp.layout_kind || wdesc->flags != exp.flags ||
      exp.layout_kind != TC2_WLAYOUT_SM90_TRIMUL_BF16 ||
      exp.bytes != tc2::trunk::TriMulSm90Layout::kTotalBytes) {
    return false;
  }
  if (out_slab_bytes) *out_slab_bytes = total_slab;
  if (out_blk_idx) *out_blk_idx = static_cast<uint32_t>(blk_idx);
  if (out_raw_blk) *out_raw_blk = raw_blk;
  const uint8_t* base = static_cast<const uint8_t*>(ctx->weight_slab_base) + wdesc->offset;
  using Lay = tc2::trunk::TriMulSm90Layout;
  out->w1 = reinterpret_cast<const bf*>(base + Lay::kW1);
  out->wo = reinterpret_cast<const bf*>(base + Lay::kWo);
  out->wgo = reinterpret_cast<const bf*>(base + Lay::kWgo);
  out->bg_bias = reinterpret_cast<const float*>(base + Lay::kBgBias);
  out->bp_bias = reinterpret_cast<const float*>(base + Lay::kBpBias);
  out->bo_bias = reinterpret_cast<const float*>(base + Lay::kBoBias);
  out->bgo_bias = reinterpret_cast<const float*>(base + Lay::kBgoBias);
  out->gi = reinterpret_cast<const float*>(base + Lay::kGi);
  out->bi = reinterpret_cast<const float*>(base + Lay::kBi);
  out->go = reinterpret_cast<const float*>(base + Lay::kGo);
  out->bo_ln = reinterpret_cast<const float*>(base + Lay::kBoLn);
  return true;
}

inline bool slice_in_bounds(
    const Tc2ExecContext* ctx, const Tc2TapeSlice& sl, uint64_t need) noexcept {
  if (!ctx || !ctx->tape_base || !ptr_aligned_to(ctx->tape_base, 16ULL)) return false;
  if (!range_valid(ctx->tape_base, ctx->tape_bytes)) return false;
  if ((sl.offset & 15ULL) != 0ULL) return false;
  return sl.offset <= ctx->tape_bytes && need <= sl.bytes &&
         sl.bytes <= ctx->tape_bytes - sl.offset;
}

inline bool validate_block_tape(
    const Tc2ExecContext* ctx, const Tc2Dims* dims, const Tc2BlockTapeDesc* tape,
    uint32_t expected_blk_idx) noexcept {
  if (!ctx || !dims || !tape) return false;
  if (!ctx->tape_base || !ptr_aligned_to(ctx->tape_base, TC2_CACHE_ALIGN)) return false;
  if (!range_valid(ctx->tape_base, ctx->tape_bytes)) return false;
  if (tape->block_index >= dims->N_blocks || tape->block_index != expected_blk_idx) return false;
  if ((tape->block_offset % TC2_CACHE_ALIGN) != 0ULL ||
      tape->block_offset > ctx->tape_bytes ||
      tape->block_bytes > ctx->tape_bytes - tape->block_offset) {
    return false;
  }
  struct Span { uint64_t off, len; };
  Span spans[42];
  int n = 0;
  auto add = [&](const Tc2TapeSlice& sl) -> bool {
    if (sl.bytes == 0ULL) return true;
    if ((sl.offset % TC2_CACHE_ALIGN) != 0ULL || sl.offset < tape->block_offset) return false;
    const uint64_t rel = sl.offset - tape->block_offset;
    if (rel > tape->block_bytes || sl.bytes > tape->block_bytes - rel || n >= 42) return false;
    spans[n++] = {sl.offset, sl.bytes};
    return true;
  };
  const bool alias_pair_in = (tape->opm_first != 0u) &&
                             ((tape->save_mask & TC2_SAVE_Z_BOUNDS) != 0u) &&
                             tape->pair_in.offset == tape->z_bounds[0].offset &&
                             tape->pair_in.bytes == tape->z_bounds[0].bytes;
  const bool alias_msa_in = ((tape->save_mask & TC2_SAVE_M_TRACK) != 0u) &&
                            tape->msa_in.offset == tape->msa_row_in.offset &&
                            tape->msa_in.bytes == tape->msa_row_in.bytes;
  if ((!alias_pair_in && !add(tape->pair_in)) || (!alias_msa_in && !add(tape->msa_in))) {
    return false;
  }
  for (int i = 0; i < 5; ++i) {
    if (!add(tape->z_bounds[i])) return false;
  }
  if (!add(tape->msa_row_in) || !add(tape->msa_col_in) || !add(tape->msa_trans_in) ||
      !add(tape->msa_trans_relu_1bit) || !add(tape->opm_in) || !add(tape->opm_left_proj) ||
      !add(tape->opm_right_proj) || !add(tape->pt_relu_1bit)) {
    return false;
  }
  for (int d = 0; d < 2; ++d) {
    if (!add(tape->tm_tri[d]) || !add(tape->tm_st_in[d]) || !add(tape->tm_st_out[d]) ||
        !add(tape->tm_ps[d]) || !add(tape->tm_gs[d]) || !add(tape->tm_planes[d]) ||
        !add(tape->ta_o[d]) || !add(tape->ta_lse[d]) || !add(tape->ta_st_in[d]) ||
        !add(tape->ta_qkvg[d]) || !add(tape->ta_bias[d])) {
      return false;
    }
  }
  for (int i = 0; i < 5; ++i) {
    if (!add(tape->ln_stats[i])) return false;
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if ((spans[i].off <= spans[j].off) ? (spans[j].off - spans[i].off) < spans[i].len
                                         : (spans[i].off - spans[j].off) < spans[j].len) {
        return false;
      }
    }
  }
  return true;
}

inline bool extract_seq_mask(
    const Tc2MaskViews* masks, uint32_t L, const uint8_t** out_mask) noexcept {
  *out_mask = nullptr;
  if (!masks) return true;
  if (masks->L != L) return false;
  if ((masks->mask_flags & TC2_MASK_PHYSICAL_PAD) != 0u && masks->seq_mask_u8 == nullptr) return false;
  *out_mask = masks->seq_mask_u8;
  return true;
}

inline bool pair_view_ok(const Tc2TensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && ptr_aligned_to(v.ptr, 16ULL) && v.dtype == TC2_DTYPE_BF16 &&
         v.rows >= T && v.cols == 128ULL && v.ld == 128ULL &&
         range_valid(v.ptr, T * 128ULL * sizeof(bf));
}

inline bool pair_view_ok(const Tc2ConstTensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && ptr_aligned_to(v.ptr, 16ULL) && v.dtype == TC2_DTYPE_BF16 &&
         v.rows >= T && v.cols == 128ULL && v.ld == 128ULL &&
         range_valid(v.ptr, T * 128ULL * sizeof(bf));
}

inline bool valid_eps(float x) noexcept {
  return std::isfinite(x) && x > 0.0f;
}

__global__ void __launch_bounds__(256) persist_pad_pair_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, int L, int Lp) {
  constexpr int D = 128;
  const size_t total = static_cast<size_t>(Lp) * Lp;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * 256) {
    const int i = static_cast<int>(idx / Lp);
    const int j = static_cast<int>(idx - static_cast<size_t>(i) * Lp);
    uint4* dp = reinterpret_cast<uint4*>(dst + idx * D);
    if (i < L && j < L) {
      const uint4* sp = reinterpret_cast<const uint4*>(
          src + (static_cast<size_t>(i) * L + j) * D);
#pragma unroll
      for (int c = 0; c < D / 8; ++c) dp[c] = sp[c];
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int c = 0; c < D / 8; ++c) dp[c] = z;
    }
  }
}

__global__ void __launch_bounds__(256) persist_unpad_pair_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, int L, int Lp) {
  constexpr int D = 128;
  const size_t total = static_cast<size_t>(L) * L;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * 256) {
    const int i = static_cast<int>(idx / L);
    const int j = static_cast<int>(idx - static_cast<size_t>(i) * L);
    const uint4* sp = reinterpret_cast<const uint4*>(
        src + (static_cast<size_t>(i) * Lp + j) * D);
    uint4* dp = reinterpret_cast<uint4*>(dst + idx * D);
#pragma unroll
    for (int c = 0; c < D / 8; ++c) dp[c] = sp[c];
  }
}

__global__ void __launch_bounds__(64) persist_pad_mask_keep_kernel(
    const uint8_t* __restrict__ m_in, uint8_t* __restrict__ m_out,
    const uint8_t* __restrict__ k_in, uint8_t* __restrict__ k_out,
    int L, int Lp) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < Lp) {
    m_out[i] = (i < L) ? (m_in ? m_in[i] : 1u) : 0u;
    if (k_out) {
      for (int c = 0; c < 128; ++c) {
        k_out[static_cast<size_t>(i) * 128 + c] =
            (i < L && k_in) ? k_in[static_cast<size_t>(i) * 128 + c] : 0u;
      }
    }
  }
}

__global__ void __launch_bounds__(256) persist_zero_tri_tail_kernel(
    bf* __restrict__ tri, int L, int Ls) {
  const int tail = Ls - L;
  if (tail <= 0) return;
  const size_t total = static_cast<size_t>(128) * static_cast<size_t>(L) *
                       static_cast<size_t>(tail);
  const bf z = __float2bfloat16_rn(0.0f);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * 256) {
    const size_t row = idx / static_cast<size_t>(tail);
    const int j = L + static_cast<int>(idx - row * static_cast<size_t>(tail));
    tri[row * static_cast<size_t>(Ls) + static_cast<size_t>(j)] = z;
  }
}

inline cudaError_t bmm_bf16_ld(
    cublasHandle_t h, cublasOperation_t opA, cublasOperation_t opB,
    const bf* A, const bf* B, bf* C, int L, int Ls, int batch) {
  const float alpha = 1.0f, beta = 0.0f;
  const long long stride = static_cast<long long>(L) * static_cast<long long>(Ls);
  const cublasStatus_t st = cublasGemmStridedBatchedEx(
      h, opA, opB, L, L, L,
      &alpha, A, CUDA_R_16BF, Ls, stride,
      B, CUDA_R_16BF, Ls, stride,
      &beta, C, CUDA_R_16BF, Ls, stride,
      batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

inline bool k2_tma_available() noexcept {
  return tc2_sm90_tm_k2_tma_enabled != nullptr &&
         tc2_sm90_tm_k2_tma_enabled() != 0;
}

cudaError_t warmup_persist_impl(int dev) {
  if (dev >= 0) {
    cudaError_t e = cudaSetDevice(dev);
    if (e != cudaSuccess) return e;
  }
  cudaError_t e = cudaSuccess;
  cudaFuncAttributes attr{};
  for (const void* kp : {
           reinterpret_cast<const void*>(persist_pad_pair_kernel),
           reinterpret_cast<const void*>(persist_unpad_pair_kernel),
           reinterpret_cast<const void*>(persist_pad_mask_keep_kernel),
           reinterpret_cast<const void*>(persist_zero_tri_tail_kernel)}) {
    if ((e = cudaFuncGetAttributes(&attr, kp)) != cudaSuccess) return e;
  }
  if ((e = ensure_smem(tm_persist_k1, k1_p::SMEM)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_persist_k3<true,  false, false>, k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<true,  true,  false>, k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<true,  false, true>,  k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<true,  true,  true>,  k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<false, false, false>, k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<false, true,  false>, k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<false, false, true>,  k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<false, true,  true>,  k3_p::SMEM)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_persist_b1<false>, b1_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b1<true>,  b1_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b1_recomp<false>, b1r_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b1_recomp<true>,  b1r_p::SMEM)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_persist_b7<true,  false, false>, b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<true,  true,  false>, b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<true,  false, true>,  b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<true,  true,  true>,  b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<false, false, false>, b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<false, true,  false>, b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<false, false, true>,  b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<false, true,  true>,  b7_p::SMEM)) != cudaSuccess) return e;

  if (v2_enabled()) {
    if ((e = ensure_smem(tm_persist_k1_v2<false, false, false>, k1_v2::SMEM)) != cudaSuccess) return e;
    if ((e = ensure_smem(tm_persist_k1_v2<false, false, true>,  k1_v2::SMEM)) != cudaSuccess) return e;

    if ((e = ensure_smem(tm_persist_k3_2cta_pin<true,  false, false>, k3_2cta_pin::SMEM)) != cudaSuccess) return e;
    if ((e = ensure_smem(tm_persist_k3_2cta_pin<true,  true,  false>, k3_2cta_pin::SMEM)) != cudaSuccess) return e;
    if ((e = ensure_smem(tm_persist_k3_2cta_pin<false, false, false>, k3_2cta_pin::SMEM)) != cudaSuccess) return e;
    if ((e = ensure_smem(tm_persist_k3_2cta_pin<false, true,  false>, k3_2cta_pin::SMEM)) != cudaSuccess) return e;

    if ((e = ensure_smem(tm_persist_b1_recomp_2cta_pin<false>, b1r_2cta_pin::SMEM)) != cudaSuccess) return e;
    if ((e = ensure_smem(tm_persist_b1_recomp_2cta_pin<true>,  b1r_2cta_pin::SMEM)) != cudaSuccess) return e;

#define W_B7_NOEF(AR, AD, PF, SA) \
    if ((e = ensure_smem(tm_persist_b7_3cta_noef<AR, AD, PF, SA>, b7_p::SMEM)) != cudaSuccess) return e
    W_B7_NOEF(true,  false, false, false); W_B7_NOEF(true,  true,  false, false);
    W_B7_NOEF(true,  false, true,  false); W_B7_NOEF(true,  true,  true,  false);
    W_B7_NOEF(false, false, false, false); W_B7_NOEF(false, true,  false, false);
    W_B7_NOEF(false, false, true,  false); W_B7_NOEF(false, true,  true,  false);
    W_B7_NOEF(true,  false, false, true);  W_B7_NOEF(true,  true,  false, true);
    W_B7_NOEF(true,  false, true,  true);  W_B7_NOEF(true,  true,  true,  true);
    W_B7_NOEF(false, false, false, true);  W_B7_NOEF(false, true,  false, true);
    W_B7_NOEF(false, false, true,  true);  W_B7_NOEF(false, true,  true,  true);
#undef W_B7_NOEF
  }
  if (v3_persist_enabled()) {
    if (kEnableB1rPinDb) {
      if ((e = ensure_smem(tm_persist_b1_recomp_2cta_pin_db<false>, b1r_2cta_pin::SMEM)) != cudaSuccess) return e;
      if ((e = ensure_smem(tm_persist_b1_recomp_2cta_pin_db<true>,  b1r_2cta_pin::SMEM)) != cudaSuccess) return e;
    }
    if (kEnableB7Dbw) {
#define W_B7_DBW(AR, AD, PF, SA) \
      if ((e = ensure_smem(tm_persist_b7_3cta_dbw<AR, AD, PF, SA>, b7_3cta_dbw::SMEM)) != cudaSuccess) return e
      W_B7_DBW(true,  false, false, false); W_B7_DBW(true,  true,  false, false);
      W_B7_DBW(true,  false, true,  false); W_B7_DBW(true,  true,  true,  false);
      W_B7_DBW(false, false, false, false); W_B7_DBW(false, true,  false, false);
      W_B7_DBW(false, false, true,  false); W_B7_DBW(false, true,  true,  false);
      W_B7_DBW(true,  false, false, true);  W_B7_DBW(true,  true,  false, true);
      W_B7_DBW(true,  false, true,  true);  W_B7_DBW(true,  true,  true,  true);
      W_B7_DBW(false, false, false, true);  W_B7_DBW(false, true,  false, true);
      W_B7_DBW(false, false, true,  true);  W_B7_DBW(false, true,  true,  true);
#undef W_B7_DBW
    }
  }
  int eff_dev = dev;
  if (eff_dev < 0) {
    if ((e = cudaGetDevice(&eff_dev)) != cudaSuccess) return e;
  }
  if ((e = afm::cuda::ScopedCublasHandle::warmup(eff_dev)) != cudaSuccess) return e;
  return cudaSuccess;
}

int launch_k1_v2_ab(
    int L, int Ls_tri, int Ls_ab, float eps_in,
    const bf* z_in, const uint8_t* mask_u8,
    const bf* w1, const float* gi, const float* bi,
    const float* bg_bias, const float* bp_bias,
    bf* planes_buf, cudaStream_t stream) {
  if (!valid_ab_shape(L, Ls_tri, Ls_ab) || !z_in || !w1 || !gi || !bi || !planes_buf) return 1;
  if (!ptr_aligned_16(planes_buf)) return 1;
  const bool split_ab = (Ls_ab != Ls_tri);
  const int Ts_tri = L * Ls_tri;
  const int Ts_ab = L * Ls_ab;
  const int nt_ab = Ls_ab >> 6;
  const int nchunks = split_ab ? (L * nt_ab) : ((Ts_tri + 63) / 64);
  CUtensorMap map_w1{}, map_planes64{};
  if (!encode_w1_n128_map(&map_w1, w1) ||
      !encode_planes_64x64_map(&map_planes64, planes_buf, static_cast<uint64_t>(split_ab ? Ts_ab : Ts_tri),
                               split_ab ? "planes64_ab" : "planes64_out")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls_tri);
  const FastDiv fdNtAb = FastDiv::make(split_ab ? nt_ab : 1);
  const int grid = std::max(1, std::min(sm_count(dev), nchunks));
  auto fn = split_ab ? tm_persist_k1_v2<false, false, true> : tm_persist_k1_v2<false, false, false>;
  if (ensure_smem(fn, k1_v2::SMEM) != cudaSuccess) return 6;
  return (tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3(grid), dim3(k1_v2::NTHR), k1_v2::SMEM, stream, pdl, fn,
              L, Ls_tri, Ts_tri, nchunks, eps_in, fdLs,
              map_w1, map_planes64, z_in, mask_u8, gi, bi, bg_bias, bp_bias,
              Ls_ab, fdNtAb) == cudaSuccess) ? 0 : 6;
}

int launch_b7_variant(
    int variant, int L, int Ls_tri, int Ls_ab, float eps_in,
    bool add_res, bool add_dz, bool preserve_fp32_res,
    const bf* z_in, const bf* dxg, const bf* planes_buf, const bf* dl, const bf* dr, const bf* dy,
    const uint8_t* mask_u8, const bf* w1,
    const float* gi, const float* bi, const float* bg_bias,
    bf* dx_out, cudaStream_t stream) {
  // variant: 0=3cta_noef, 3=3cta_dbw (W1 double-buffered, 396 CTAs)
  if (!valid_ab_shape(L, Ls_tri, Ls_ab) || !z_in || !planes_buf || !dl || !dr || !w1 || !gi || !bi || !dx_out) return 1;
  if (add_res && !dy) return 1;
  if (!ptr_aligned_16(dx_out) || !ptr_aligned_16(planes_buf)) return 1;
  const bool split_ab = (Ls_ab != Ls_tri);
  const int Ts_tri = L * Ls_tri;
  const int Ts_ab = L * Ls_ab;
  const int nchunks_64 = (Ts_tri + 63) / 64;
  CUtensorMap map_w1{}, map_planes{}, map_dl{}, map_dr{};
  if (!encode_w1_b7_map(&map_w1, w1) ||
      !encode_planes_32x64_map(&map_planes, planes_buf, static_cast<uint64_t>(split_ab ? Ts_ab : Ts_tri),
                               split_ab ? "b7p_pl_ab" : "b7p_planes") ||
      !encode_c128_32x64_map(&map_dl, dl, static_cast<uint64_t>(Ts_tri), "b7p_dl") ||
      !encode_c128_32x64_map(&map_dr, dr, static_cast<uint64_t>(Ts_tri), "b7p_dr")) {
    return 2;
  }
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls_tri);
  auto go_k = [&](auto fn, int grid, int nthr, int smem_b) -> cudaError_t {
    cudaError_t es = ensure_smem(fn, smem_b);
    if (es != cudaSuccess) return es;
    return tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(nthr), smem_b, stream, pdl, fn,
        L, Ls_tri, Ts_tri, nchunks_64, eps_in, fdLs,
        map_w1, map_planes, map_dl, map_dr,
        z_in, dxg, dy, mask_u8, gi, bi, bg_bias, dx_out,
        planes_buf, Ls_ab, Ts_ab);
  };
  cudaError_t e = cudaSuccess;
#define DISPATCH_B7(KFN, GRID, NTHR, SMEM) \
  do { \
    if (!split_ab) { \
      e = add_res \
          ? (preserve_fp32_res \
              ? (add_dz ? go_k(KFN<true,  true,  true,  false>, GRID, NTHR, SMEM) : go_k(KFN<true,  false, true,  false>, GRID, NTHR, SMEM)) \
              : (add_dz ? go_k(KFN<true,  true,  false, false>, GRID, NTHR, SMEM) : go_k(KFN<true,  false, false, false>, GRID, NTHR, SMEM))) \
          : (preserve_fp32_res \
              ? (add_dz ? go_k(KFN<false, true,  true,  false>, GRID, NTHR, SMEM) : go_k(KFN<false, false, true,  false>, GRID, NTHR, SMEM)) \
              : (add_dz ? go_k(KFN<false, true,  false, false>, GRID, NTHR, SMEM) : go_k(KFN<false, false, false, false>, GRID, NTHR, SMEM))); \
    } else { \
      e = add_res \
          ? (preserve_fp32_res \
              ? (add_dz ? go_k(KFN<true,  true,  true,  true>, GRID, NTHR, SMEM) : go_k(KFN<true,  false, true,  true>, GRID, NTHR, SMEM)) \
              : (add_dz ? go_k(KFN<true,  true,  false, true>, GRID, NTHR, SMEM) : go_k(KFN<true,  false, false, true>, GRID, NTHR, SMEM))) \
          : (preserve_fp32_res \
              ? (add_dz ? go_k(KFN<false, true,  true,  true>, GRID, NTHR, SMEM) : go_k(KFN<false, false, true,  true>, GRID, NTHR, SMEM)) \
              : (add_dz ? go_k(KFN<false, true,  false, true>, GRID, NTHR, SMEM) : go_k(KFN<false, false, false, true>, GRID, NTHR, SMEM))); \
    } \
  } while (0)
  if (variant == 3) DISPATCH_B7(tm_persist_b7_3cta_dbw,  nchunks_64, b7_3cta_dbw::NTHR, b7_3cta_dbw::SMEM);
  else              DISPATCH_B7(tm_persist_b7_3cta_noef, nchunks_64, b7_p::NTHR,        b7_p::SMEM);
#undef DISPATCH_B7
  return (e == cudaSuccess) ? 0 : 6;
}

int launch_k3_2cta_pin_impl(
    int L, int Ls, float eps_in, float eps_out, bool add_res, bool save_gp,
    const bf* tri, const bf* z_in, const uint8_t* mask_u8,
    const bf* wo, const bf* wgo,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    bf* g_out_cache, bf* y_proj_cache, bf* z_out, cudaStream_t stream) {
  if (!valid_shape(L, Ls) || !tri || !z_in || !wo || !wgo || !gi || !bi || !go || !bo_ln || !z_out) return 1;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;
  if (save_gp && (!g_out_cache || !y_proj_cache)) return 1;
  const bool has_drop = (keep_u8 != nullptr);
  const int Ts_i = L * Ls, nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_wo{}, map_wgo{}, map_tri{};
  if (!encode_w128_map(&map_wo, wo, "k3p_wo") ||
      !encode_w128_map(&map_wgo, wgo, "k3p_wgo") ||
      !encode_tri_64x64_map(&map_tri, tri, static_cast<uint64_t>(Ts_i), "k3p_tri")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = std::max(1, std::min(sm_count(dev) * 2, nchunks_64));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls);
  auto go_p = [&](auto fn) -> cudaError_t {
    cudaError_t es = ensure_smem(fn, k3_2cta_pin::SMEM);
    if (es != cudaSuccess) return es;
    return tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(k3_2cta_pin::NTHR), k3_2cta_pin::SMEM, stream, pdl, fn,
        L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs, map_wo, map_wgo, map_tri,
        z_in, mask_u8, gi, bi, go, bo_ln, bo_bias, bgo_bias,
        keep_u8, keep_rate_ptr, g_out_cache, y_proj_cache, z_out);
  };
  cudaError_t e = add_res
      ? (save_gp ? (has_drop ? go_p(tm_persist_k3_2cta_pin<true,  true,  true>)  : go_p(tm_persist_k3_2cta_pin<true,  false, true>))
                 : (has_drop ? go_p(tm_persist_k3_2cta_pin<true,  true,  false>) : go_p(tm_persist_k3_2cta_pin<true,  false, false>)))
      : (save_gp ? (has_drop ? go_p(tm_persist_k3_2cta_pin<false, true,  true>)  : go_p(tm_persist_k3_2cta_pin<false, false, true>))
                 : (has_drop ? go_p(tm_persist_k3_2cta_pin<false, true,  false>) : go_p(tm_persist_k3_2cta_pin<false, false, false>)));
  return (e == cudaSuccess) ? 0 : 6;
}

int launch_b1r_2cta_pin_impl(
    bool use_db, int L, int Ls, float eps_in, float eps_out,
    const bf* tri, const bf* z_in, const bf* dy,
    const uint8_t* mask_u8, const bf* wo, const bf* wgo,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    bf* dt_out, bf* dxg_out, cudaStream_t stream) {
  if (!valid_shape(L, Ls) || !tri || !z_in || !dy ||
      !wo || !wgo || !gi || !bi || !go || !bo_ln || !dt_out || !dxg_out) return 1;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;
  const bool has_drop = (keep_u8 != nullptr);
  const int Ts_i = L * Ls, nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_wo{}, map_wgo{}, map_tri{};
  if (!encode_w128_map(&map_wo, wo, "b1rp_wo") ||
      !encode_w128_map(&map_wgo, wgo, "b1rp_wgo") ||
      !encode_tri_64x64_map(&map_tri, tri, static_cast<uint64_t>(Ts_i), "b1rp_tri")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = std::max(1, std::min(sm_count(dev) * 2, nchunks_64));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  if (use_db) {
    auto fn = has_drop ? tm_persist_b1_recomp_2cta_pin_db<true> : tm_persist_b1_recomp_2cta_pin_db<false>;
    if (ensure_smem(fn, b1r_2cta_pin::SMEM) != cudaSuccess) return 6;
    return (tc2::trunk::l2_pdl::launch_kernel_pdl(
                dim3(grid), dim3(b1r_2cta_pin::NTHR), b1r_2cta_pin::SMEM, stream, pdl, fn,
                L, Ls, Ts_i, nchunks_64, eps_in, eps_out, FastDiv::make(Ls),
                map_wo, map_wgo, map_tri,
                z_in, dy, mask_u8, gi, bi, go, bo_ln, bo_bias, bgo_bias,
                keep_u8, keep_rate_ptr, dt_out, dxg_out) == cudaSuccess) ? 0 : 6;
  }
  auto fn = has_drop ? tm_persist_b1_recomp_2cta_pin<true> : tm_persist_b1_recomp_2cta_pin<false>;
  if (ensure_smem(fn, b1r_2cta_pin::SMEM) != cudaSuccess) return 6;
  return (tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3(grid), dim3(b1r_2cta_pin::NTHR), b1r_2cta_pin::SMEM, stream, pdl, fn,
              L, Ls, Ts_i, nchunks_64, eps_in, eps_out, FastDiv::make(Ls),
              map_wo, map_wgo, map_tri,
              z_in, dy, mask_u8, gi, bi, go, bo_ln, bo_bias, bgo_bias,
              keep_u8, keep_rate_ptr, dt_out, dxg_out) == cudaSuccess) ? 0 : 6;
}

}  // namespace

int launch_k1_persist(
    int L, int Ls, float eps_in,
    const bf* z_in, const uint8_t* mask_u8,
    const bf* w1, const float* gi, const float* bi,
    const float* bg_bias, const float* bp_bias,
    bf* planes_buf, cudaStream_t stream, bool allow_v2 = true) {
  if (!valid_shape(L, Ls) || !z_in || !w1 || !gi || !bi || !planes_buf) return 1;
  if (allow_v2 && v2_enabled() && ptr_aligned_16(planes_buf)) {
    return launch_k1_v2_ab(L, Ls, Ls, eps_in, z_in, mask_u8, w1, gi, bi, bg_bias, bp_bias, planes_buf, stream);
  }
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_w1{}, map_planes{};
  if (!encode_w1_n128_map(&map_w1, w1) ||
      !encode_planes_32x64_map(&map_planes, planes_buf, static_cast<uint64_t>(Ts_i), "planes_out")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = std::max(1, std::min(sm_count(dev), nchunks_64));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  if (ensure_smem(tm_persist_k1, k1_p::SMEM) != cudaSuccess) return 6;
  if (tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(grid), dim3(k1_p::NTHR), k1_p::SMEM, stream, pdl,
          tm_persist_k1,
          L, Ls, Ts_i, nchunks_64, eps_in, FastDiv::make(Ls),
          map_w1, map_planes, z_in, mask_u8, gi, bi, bg_bias, bp_bias) != cudaSuccess) {
    return 6;
  }
  return 0;
}

int launch_k3_persist(
    int L, int Ls, float eps_in, float eps_out, bool add_res, bool save_gp,
    const bf* tri, const bf* z_in, const uint8_t* mask_u8,
    const bf* wo, const bf* wgo,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    bf* g_out_cache, bf* y_proj_cache, bf* z_out, cudaStream_t stream, bool allow_v2 = true) {
  if (!valid_shape(L, Ls) || !tri || !z_in || !wo || !wgo || !gi || !bi || !go || !bo_ln || !z_out) return 1;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;
  if (save_gp && (!g_out_cache || !y_proj_cache)) return 1;
  if (allow_v2 && v2_enabled() && !save_gp && ptr_aligned_16(z_out)) {
    return launch_k3_2cta_pin_impl(
        L, Ls, eps_in, eps_out, add_res, false,
        tri, z_in, mask_u8, wo, wgo, gi, bi, go, bo_ln, bo_bias, bgo_bias,
        keep_u8, keep_rate_ptr, g_out_cache, y_proj_cache, z_out, stream);
  }
  const bool has_drop = (keep_u8 != nullptr);
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_wo{}, map_wgo{}, map_tri{};
  if (!encode_w128_map(&map_wo, wo, "wo_64x64") ||
      !encode_w128_map(&map_wgo, wgo, "wgo_64x64") ||
      !encode_tri_64x64_map(&map_tri, tri, static_cast<uint64_t>(Ts_i), "tri_in")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = std::max(1, std::min(sm_count(dev) * 2, nchunks_64));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls);
  auto go_fn = [&](auto fn) -> cudaError_t {
    cudaError_t es = ensure_smem(fn, k3_p::SMEM);
    if (es != cudaSuccess) return es;
    return tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(k3_p::NTHR), k3_p::SMEM, stream, pdl, fn,
        L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs,
        map_wo, map_wgo, map_tri, z_in, mask_u8, gi, bi, go, bo_ln,
        bo_bias, bgo_bias, keep_u8, keep_rate_ptr, g_out_cache, y_proj_cache, z_out);
  };
  cudaError_t e = add_res
      ? (save_gp ? (has_drop ? go_fn(tm_persist_k3<true,  true,  true>)  : go_fn(tm_persist_k3<true,  false, true>))
                 : (has_drop ? go_fn(tm_persist_k3<true,  true,  false>) : go_fn(tm_persist_k3<true,  false, false>)))
      : (save_gp ? (has_drop ? go_fn(tm_persist_k3<false, true,  true>)  : go_fn(tm_persist_k3<false, false, true>))
                 : (has_drop ? go_fn(tm_persist_k3<false, true,  false>) : go_fn(tm_persist_k3<false, false, false>)));
  return (e == cudaSuccess) ? 0 : 6;
}

int launch_b1_persist(
    int L, int Ls, float eps_out,
    const bf* tri, const bf* g_out_cache, const bf* y_proj_cache, const bf* dy,
    const uint8_t* mask_u8, const bf* wo, const bf* wgo, const float* go,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    bf* dt_out, bf* dxg_out, cudaStream_t stream) {
  if (!valid_shape(L, Ls) || !tri || !g_out_cache || !y_proj_cache || !dy ||
      !wo || !wgo || !go || !dt_out || !dxg_out) return 1;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;
  const bool has_drop = (keep_u8 != nullptr);
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_wo{}, map_wgo{}, map_tri{}, map_dt{};
  if (!encode_w128_map(&map_wo, wo, "b1_wo") ||
      !encode_w128_map(&map_wgo, wgo, "b1_wgo") ||
      !encode_tri_64x64_map(&map_tri, tri, static_cast<uint64_t>(Ts_i), "b1_tri") ||
      !encode_c128_32x64_map(&map_dt, dt_out, static_cast<uint64_t>(Ts_i), "b1_dt")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = std::max(1, std::min(sm_count(dev), nchunks_64));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls);
  auto fn = has_drop ? tm_persist_b1<true> : tm_persist_b1<false>;
  if (ensure_smem(fn, b1_p::SMEM) != cudaSuccess) return 6;
  if (tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(grid), dim3(b1_p::NTHR), b1_p::SMEM, stream, pdl, fn,
          L, Ls, Ts_i, nchunks_64, eps_out, fdLs,
          map_wo, map_wgo, map_tri, map_dt,
          g_out_cache, y_proj_cache, dy, mask_u8, go, keep_u8, keep_rate_ptr, dxg_out) != cudaSuccess) {
    return 6;
  }
  return 0;
}

int launch_b1_recomp_persist(
    int L, int Ls, float eps_in, float eps_out,
    const bf* tri, const bf* z_in, const bf* dy,
    const uint8_t* mask_u8, const bf* wo, const bf* wgo,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    bf* dt_out, bf* dxg_out, cudaStream_t stream, bool allow_v2 = true) {
  if (!valid_shape(L, Ls) || !tri || !z_in || !dy ||
      !wo || !wgo || !gi || !bi || !go || !bo_ln || !dt_out || !dxg_out) return 1;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;
  if (allow_v2 && v2_enabled() && ptr_aligned_16(dxg_out) && ptr_aligned_16(dt_out)) {
    return launch_b1r_2cta_pin_impl(
        kEnableB1rPinDb && v3_persist_enabled(),
        L, Ls, eps_in, eps_out, tri, z_in, dy, mask_u8, wo, wgo,
        gi, bi, go, bo_ln, bo_bias, bgo_bias, keep_u8, keep_rate_ptr, dt_out, dxg_out, stream);
  }
  const bool has_drop = (keep_u8 != nullptr);
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_wo{}, map_wgo{}, map_tri{}, map_dt{};
  if (!encode_w128_map(&map_wo, wo, "b1r_wo") ||
      !encode_w128_map(&map_wgo, wgo, "b1r_wgo") ||
      !encode_tri_64x64_map(&map_tri, tri, static_cast<uint64_t>(Ts_i), "b1r_tri") ||
      !encode_c128_32x64_map(&map_dt, dt_out, static_cast<uint64_t>(Ts_i), "b1r_dt")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = std::max(1, std::min(sm_count(dev), nchunks_64));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls);
  auto fn = has_drop ? tm_persist_b1_recomp<true> : tm_persist_b1_recomp<false>;
  if (ensure_smem(fn, b1r_p::SMEM) != cudaSuccess) return 6;
  if (tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(grid), dim3(b1r_p::NTHR), b1r_p::SMEM, stream, pdl, fn,
          L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs,
          map_wo, map_wgo, map_tri, map_dt,
          z_in, dy, mask_u8, gi, bi, go, bo_ln, bo_bias, bgo_bias,
          keep_u8, keep_rate_ptr, dxg_out) != cudaSuccess) {
    return 6;
  }
  return 0;
}

int launch_b7_persist(
    int L, int Ls, float eps_in, bool add_res, bool add_dz, bool preserve_fp32_res,
    const bf* z_in, const bf* dxg, const bf* planes_buf, const bf* dl, const bf* dr, const bf* dy,
    const uint8_t* mask_u8, const bf* w1,
    const float* gi, const float* bi, const float* bg_bias,
    bf* dx_out, cudaStream_t stream, bool allow_v2 = true) {
  if (!valid_shape(L, Ls) || !z_in || !planes_buf || !dl || !dr || !w1 || !gi || !bi || !dx_out) return 1;
  if (add_res && !dy) return 1;
  if (allow_v2 && v2_enabled() && ptr_aligned_16(dx_out)) {
    const int var = (kEnableB7Dbw && v3_persist_enabled()) ? 3 : 0;
    return launch_b7_variant(
        var, L, Ls, Ls, eps_in, add_res, add_dz, preserve_fp32_res,
        z_in, dxg, planes_buf, dl, dr, dy, mask_u8, w1, gi, bi, bg_bias, dx_out, stream);
  }
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_w1{}, map_planes{}, map_dl{}, map_dr{};
  if (!encode_w1_b7_map(&map_w1, w1) ||
      !encode_planes_32x64_map(&map_planes, planes_buf, static_cast<uint64_t>(Ts_i), "b7_planes") ||
      !encode_c128_32x64_map(&map_dl, dl, static_cast<uint64_t>(Ts_i), "b7_dl") ||
      !encode_c128_32x64_map(&map_dr, dr, static_cast<uint64_t>(Ts_i), "b7_dr")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = nchunks_64;
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls);
  auto go_fn = [&](auto fn) -> cudaError_t {
    cudaError_t es = ensure_smem(fn, b7_p::SMEM);
    if (es != cudaSuccess) return es;
    return tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(b7_p::NTHR), b7_p::SMEM, stream, pdl, fn,
        L, Ls, Ts_i, nchunks_64, eps_in, fdLs,
        map_w1, map_planes, map_dl, map_dr,
        z_in, dxg, dy, mask_u8, gi, bi, bg_bias, dx_out);
  };
  cudaError_t e = add_res
      ? (preserve_fp32_res
          ? (add_dz ? go_fn(tm_persist_b7<true,  true,  true>)  : go_fn(tm_persist_b7<true,  false, true>))
          : (add_dz ? go_fn(tm_persist_b7<true,  true,  false>) : go_fn(tm_persist_b7<true,  false, false>)))
      : (preserve_fp32_res
          ? (add_dz ? go_fn(tm_persist_b7<false, true,  true>)  : go_fn(tm_persist_b7<false, false, true>))
          : (add_dz ? go_fn(tm_persist_b7<false, true,  false>) : go_fn(tm_persist_b7<false, false, false>)));
  return (e == cudaSuccess) ? 0 : 6;
}

}  // namespace tc2_tm_persist_sm90

// Internal hidden cross-TU hooks (clipped to local:* by tc2_trunk.ver).
extern "C" {

int tc2_sm90_tm_persist_enabled(void) {
  static const bool enabled = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_TM_PERSIST", "TC2_TRUNK_SM90_TM_PERSIST");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return enabled ? 1 : 0;
}

int tc2_sm90_tm_persist_warmup(int dev) {
  return (tc2_tm_persist_sm90::warmup_persist_impl(dev) == cudaSuccess) ? 0 : 6;
}

int tc2_sm90_tm_persist_k1(
    int L, int Ls, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k1_persist(
      L, Ls, eps_in,
      static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<const float*>(bp_bias),
      static_cast<bf*>(planes_buf), static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_persist_k1_ab(
    int L, int Ls_tri, int Ls_ab, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream) {
  using namespace tc2_tm_persist_sm90;
  if (Ls_ab == Ls_tri) {
    return launch_k1_persist(
        L, Ls_tri, eps_in,
        static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
        static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
        static_cast<const float*>(bg_bias), static_cast<const float*>(bp_bias),
        static_cast<bf*>(planes_buf), static_cast<cudaStream_t>(stream));
  }
  return launch_k1_v2_ab(
      L, Ls_tri, Ls_ab, eps_in,
      static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<const float*>(bp_bias),
      static_cast<bf*>(planes_buf), static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_persist_k3(
    int L, int Ls, float eps_in, float eps_out, int add_res, int save_gp,
    const void* tri, const void* z_in, const void* mask_u8,
    const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* g_out_cache, void* y_proj_cache, void* z_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k3_persist(
      L, Ls, eps_in, eps_out, add_res != 0, save_gp != 0,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(g_out_cache), static_cast<bf*>(y_proj_cache),
      static_cast<bf*>(z_out), static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_persist_b1(
    int L, int Ls, float eps_out,
    const void* tri, const void* g_out_cache, const void* y_proj_cache, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo, const void* go,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b1_persist(
      L, Ls, eps_out,
      static_cast<const bf*>(tri), static_cast<const bf*>(g_out_cache),
      static_cast<const bf*>(y_proj_cache), static_cast<const bf*>(dy),
      static_cast<const uint8_t*>(mask_u8), static_cast<const bf*>(wo),
      static_cast<const bf*>(wgo), static_cast<const float*>(go),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out), static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_persist_b1_recomp(
    int L, int Ls, float eps_in, float eps_out,
    const void* tri, const void* z_in, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b1_recomp_persist(
      L, Ls, eps_in, eps_out,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const bf*>(dy),
      static_cast<const uint8_t*>(mask_u8), static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out), static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_persist_b7(
    int L, int Ls, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b7_persist(
      L, Ls, eps_in, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
      static_cast<const bf*>(z_in), static_cast<const bf*>(dxg),
      static_cast<const bf*>(planes_buf), static_cast<const bf*>(dl), static_cast<const bf*>(dr),
      static_cast<const bf*>(dy), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<bf*>(dx_out), static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_persist_b7_ab(
    int L, int Ls_tri, int Ls_ab, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  if (Ls_ab == Ls_tri) {
    return launch_b7_persist(
        L, Ls_tri, eps_in, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
        static_cast<const bf*>(z_in), static_cast<const bf*>(dxg),
        static_cast<const bf*>(planes_buf), static_cast<const bf*>(dl), static_cast<const bf*>(dr),
        static_cast<const bf*>(dy), static_cast<const uint8_t*>(mask_u8),
        static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
        static_cast<const float*>(bg_bias), static_cast<bf*>(dx_out), static_cast<cudaStream_t>(stream));
  }
  const int var = (kEnableB7Dbw && v3_persist_enabled()) ? 3 : 0;
  return launch_b7_variant(
      var, L, Ls_tri, Ls_ab, eps_in, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
      static_cast<const bf*>(z_in), static_cast<const bf*>(dxg),
      static_cast<const bf*>(planes_buf), static_cast<const bf*>(dl), static_cast<const bf*>(dr),
      static_cast<const bf*>(dy), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<bf*>(dx_out), static_cast<cudaStream_t>(stream));
}

}  // extern "C"

namespace tc2::trunk {

Tc2Status tc2_sm90a_trimul_persist_fwd(const Tc2TriMulFwdArgs* args) {
  using namespace tc2_tm_persist_sm90;
  if (!args || !args->ctx || !args->dims || !args->weights) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->keep_rate_ptr && !ptr_aligned_to(args->keep_rate_ptr, 4ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!valid_eps(args->eps_in) || !valid_eps(args->eps_out)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->C_z != 128u || args->dims->L == 0u || args->dims->L > 16384u) {
    return TC2_ERR_INVALID_ARG;
  }
  const int L = static_cast<int>(args->dims->L);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (!pair_view_ok(args->z_in, T) || !pair_view_ok(args->z_out, T)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* m_in = nullptr;
  if (!extract_seq_mask(args->masks, args->dims->L, &m_in)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (m_in && !range_valid(m_in, static_cast<uint64_t>(L))) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->keep_u8 && !range_valid(args->keep_u8, static_cast<uint64_t>(L) * 128ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int outgoing = args->outgoing ? 1 : 0;
  const int dir_idx = outgoing ? 0 : 1;
  PersistWeights w{};
  uint64_t total_slab_bytes = 0ULL;
  uint32_t w_blk_idx = 0u;
  bool raw_blk = false;
  if (!unpack_persist_weights(
          args->ctx, args->dims, args->weights, outgoing, &w,
          &total_slab_bytes, &w_blk_idx, &raw_blk)) {
    return TC2_ERR_INVALID_ARG;
  }

  const bool need_pad = (L < 64);
  const bool need_scratch = (args->save_for_bwd == 0u) || need_pad;
  const int L_eff = need_pad ? 64 : L;
  const int Ls = round_up_8(L_eff);
  if (!valid_shape(L_eff, Ls)) return TC2_ERR_INVALID_ARG;
  const uint64_t z_bytes = T * 128ULL * sizeof(bf);
  const uint64_t T_s = static_cast<uint64_t>(L_eff) * static_cast<uint64_t>(Ls);
  const uint64_t planes_bytes = T_s * 256ULL * sizeof(bf);
  const uint64_t tri_bytes = T_s * 128ULL * sizeof(bf);
  uint64_t pl_span = planes_bytes;
  uint64_t tri_span = tri_bytes;

  if (need_scratch) {
    if (!args->ctx->scratch_ptr) return TC2_ERR_OOM;
    if (!ptr_aligned_to(args->ctx->scratch_ptr, TC2_CACHE_ALIGN)) return TC2_ERR_INVALID_ARG;
    if (!range_valid(args->ctx->scratch_ptr, args->ctx->scratch_bytes)) return TC2_ERR_INVALID_ARG;
  }
  PersistScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0ULL};
  bf* planes = nullptr;
  bf* tri = nullptr;
  if (args->save_for_bwd != 0u) {
    if (!args->tape) return TC2_ERR_INVALID_ARG;
    if (!raw_blk) {
      if (!validate_block_tape(args->ctx, args->dims, args->tape, w_blk_idx)) {
        return TC2_ERR_INVALID_ARG;
      }
    } else if (args->tape->block_index != w_blk_idx) {
      return TC2_ERR_INVALID_ARG;
    }
    const Tc2TapeSlice& pl_sl = args->tape->tm_planes[dir_idx];
    const Tc2TapeSlice& tr_sl = args->tape->tm_tri[dir_idx];
    if (!slice_in_bounds(args->ctx, pl_sl, planes_bytes) ||
        !slice_in_bounds(args->ctx, tr_sl, tri_bytes)) {
      return TC2_ERR_OOM;
    }
    auto* tape_u8 = static_cast<uint8_t*>(args->ctx->tape_base);
    planes = reinterpret_cast<bf*>(tape_u8 + pl_sl.offset);
    tri = reinterpret_cast<bf*>(tape_u8 + tr_sl.offset);
    pl_span = pl_sl.bytes;
    tri_span = tr_sl.bytes;
  } else {
    planes = sc.take<bf>(T_s * 256ULL);
    tri = sc.take<bf>(T_s * 128ULL);
    if (!planes || !tri) return TC2_ERR_OOM;
  }

  constexpr uint64_t Tp = 64ULL * 64ULL;
  constexpr uint64_t pad_pair_bytes = Tp * 128ULL * sizeof(bf);
  const bool has_drop = (args->keep_u8 != nullptr);
  bf* z_pad = nullptr;
  bf* o_pad = nullptr;
  uint8_t* m_pad = nullptr;
  uint8_t* k_pad = nullptr;
  if (need_pad) {
    z_pad = sc.take<bf>(Tp * 128ULL);
    // When !save_for_bwd, planes (2 MiB) is dead before K3 writes o_pad (1 MiB).
    o_pad = (args->save_for_bwd != 0u) ? sc.take<bf>(Tp * 128ULL) : planes;
    m_pad = sc.take<uint8_t>(64ULL);
    k_pad = has_drop ? sc.take<uint8_t>(64ULL * 128ULL) : nullptr;
    if (!z_pad || !o_pad || !m_pad || (has_drop && !k_pad)) return TC2_ERR_OOM;
  }
  const LiveRange ranges[] = {
      {args->z_in.ptr, z_bytes, false},
      {args->z_out.ptr, z_bytes, true},
      {planes, pl_span, true},
      {tri, tri_span, true},
      {z_pad, need_pad ? pad_pair_bytes : 0ULL, true},
      // Skip separate o_pad entry when it intentionally aliases planes (!save_for_bwd && need_pad).
      {o_pad, (need_pad && args->save_for_bwd != 0u) ? pad_pair_bytes : 0ULL, true},
      {m_pad, need_pad ? 64ULL : 0ULL, true},
      {k_pad, (need_pad && has_drop) ? (64ULL * 128ULL) : 0ULL, true},
      {args->ctx->weight_slab_base, total_slab_bytes, false},
      {m_in, m_in ? static_cast<uint64_t>(L) : 0ULL, false},
      {args->keep_u8, args->keep_u8 ? (static_cast<uint64_t>(L) * 128ULL) : 0ULL, false},
      {args->keep_rate_ptr, args->keep_rate_ptr ? static_cast<uint64_t>(sizeof(float)) : 0ULL, false},
  };
  if (!validate_live_ranges(ranges, static_cast<int>(sizeof(ranges) / sizeof(ranges[0])))) {
    return TC2_ERR_INVALID_ARG;
  }

  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const bf* z_eff = static_cast<const bf*>(args->z_in.ptr);
  bf* o_eff = static_cast<bf*>(args->z_out.ptr);
  const uint8_t* m_eff = m_in;
  const uint8_t* k_eff = args->keep_u8;
  if (need_pad) {
    persist_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255ULL) / 256ULL), 256, 0, stream>>>(
        z_eff, z_pad, L, 64);
    persist_pad_mask_keep_kernel<<<1, 64, 0, stream>>>(
        m_in, m_pad, args->keep_u8, k_pad, L, 64);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    z_eff = z_pad;
    o_eff = o_pad;
    m_eff = m_pad;
    k_eff = k_pad;
  }

  if (launch_k1_persist(
          L_eff, Ls, args->eps_in, z_eff, m_eff,
          w.w1, w.gi, w.bi, w.bg_bias, w.bp_bias, planes, stream) != 0) {
    return TC2_ERR_CUDA;
  }

  const bf* A = planes;
  const bf* B = planes + 128ULL * T_s;
  if (L_eff <= 2048 && k2_tma_available() && tc2_sm90_tm_k2_tma_fwd != nullptr) {
    if (tc2_sm90_tm_k2_tma_fwd(
            L_eff, Ls, outgoing, A, B, m_eff, tri, 1.0f, stream) != 0) {
      return TC2_ERR_CUDA;
    }
  } else {
    if (args->ctx->cublas_ws_ptr &&
        args->ctx->cublas_ws_bytes < afm::cuda::kCublasWsBytes) {
      return TC2_ERR_INVALID_ARG;
    }
    afm::cuda::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
    if (!ch.get()) return TC2_ERR_CUDA;
    const cudaError_t err = outgoing
        ? bmm_bf16_ld(ch.get(), CUBLAS_OP_T, CUBLAS_OP_N, B, A, tri, L_eff, Ls, 128)
        : bmm_bf16_ld(ch.get(), CUBLAS_OP_N, CUBLAS_OP_T, B, A, tri, L_eff, Ls, 128);
    if (err != cudaSuccess) return TC2_ERR_CUDA;
  }

  if (args->save_for_bwd != 0u && Ls > L_eff) {
    const size_t tail = static_cast<size_t>(Ls - L_eff);
    const size_t total = static_cast<size_t>(128) * static_cast<size_t>(L_eff) * tail;
    const unsigned blocks = static_cast<unsigned>(
        std::min<size_t>((total + 255ULL) / 256ULL, 65535ULL));
    persist_zero_tri_tail_kernel<<<blocks, 256, 0, stream>>>(tri, L_eff, Ls);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  if (launch_k3_persist(
          L_eff, Ls, args->eps_in, args->eps_out, args->add_residual != 0u, /*save_gp=*/false,
          tri, z_eff, m_eff, w.wo, w.wgo, w.gi, w.bi, w.go, w.bo_ln,
          w.bo_bias, w.bgo_bias, k_eff, args->keep_rate_ptr,
          nullptr, nullptr, o_eff, stream) != 0) {
    return TC2_ERR_CUDA;
  }

  if (need_pad) {
    persist_unpad_pair_kernel<<<static_cast<unsigned>((T + 255ULL) / 256ULL), 256, 0, stream>>>(
        o_eff, static_cast<bf*>(args->z_out.ptr), L, 64);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

Tc2Status tc2_sm90a_trimul_persist_bwd(const Tc2TriMulBwdArgs* args) {
  using namespace tc2_tm_persist_sm90;
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->keep_rate_ptr && !ptr_aligned_to(args->keep_rate_ptr, 4ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!valid_eps(args->eps_in) || !valid_eps(args->eps_out)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->C_z != 128u || args->dims->L == 0u || args->dims->L > 16384u) {
    return TC2_ERR_INVALID_ARG;
  }
  const int L = static_cast<int>(args->dims->L);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (!pair_view_ok(args->z_in, T) || !pair_view_ok(args->dz_out, T) ||
      !pair_view_ok(args->dz_in, T)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t z_bytes = T * 128ULL * sizeof(bf);
  const uint8_t* m_in = nullptr;
  if (!extract_seq_mask(args->masks, args->dims->L, &m_in)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (m_in && !range_valid(m_in, static_cast<uint64_t>(L))) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->keep_u8 && !range_valid(args->keep_u8, static_cast<uint64_t>(L) * 128ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int outgoing = args->outgoing ? 1 : 0;
  const int dir_idx = outgoing ? 0 : 1;
  PersistWeights w{};
  uint64_t total_slab_bytes = 0ULL;
  uint32_t w_blk_idx = 0u;
  bool raw_blk = false;
  if (!unpack_persist_weights(
          args->ctx, args->dims, args->weights, outgoing, &w,
          &total_slab_bytes, &w_blk_idx, &raw_blk)) {
    return TC2_ERR_INVALID_ARG;
  }

  const bool need_pad = (L < 64);
  const int L_eff = need_pad ? 64 : L;
  const int Ls = round_up_8(L_eff);
  if (!valid_shape(L_eff, Ls)) return TC2_ERR_INVALID_ARG;
  const uint64_t T_eff = static_cast<uint64_t>(L_eff) * static_cast<uint64_t>(L_eff);
  const uint64_t T_s = static_cast<uint64_t>(L_eff) * static_cast<uint64_t>(Ls);
  const uint64_t planes_bytes = T_s * 256ULL * sizeof(bf);
  const uint64_t tri_bytes = T_s * 128ULL * sizeof(bf);
  const uint64_t ws_s_bytes = T_s * 128ULL * sizeof(bf);
  const uint64_t dxg_bytes = T_eff * 128ULL * sizeof(bf);

  if (!raw_blk) {
    if (!validate_block_tape(args->ctx, args->dims, args->tape, w_blk_idx)) {
      return TC2_ERR_INVALID_ARG;
    }
  } else if (args->tape->block_index != w_blk_idx) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2TapeSlice& pl_sl = args->tape->tm_planes[dir_idx];
  const Tc2TapeSlice& tr_sl = args->tape->tm_tri[dir_idx];
  if (!slice_in_bounds(args->ctx, pl_sl, planes_bytes) ||
      !slice_in_bounds(args->ctx, tr_sl, tri_bytes)) {
    return TC2_ERR_OOM;
  }
  const auto* tape_u8 = static_cast<const uint8_t*>(args->ctx->tape_base);
  const bf* planes = reinterpret_cast<const bf*>(tape_u8 + pl_sl.offset);
  const bf* tri = reinterpret_cast<const bf*>(tape_u8 + tr_sl.offset);

  if (!args->ctx->scratch_ptr) return TC2_ERR_OOM;
  if (!ptr_aligned_to(args->ctx->scratch_ptr, TC2_CACHE_ALIGN)) return TC2_ERR_INVALID_ARG;
  if (!range_valid(args->ctx->scratch_ptr, args->ctx->scratch_bytes)) return TC2_ERR_INVALID_ARG;
  PersistScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0ULL};
  bf* dt_ws = sc.take<bf>(T_s * 128ULL);
  bf* dxg_ws = sc.take<bf>(T_eff * 128ULL);
  bf* dl_ws = sc.take<bf>(T_s * 128ULL);
  bf* dr_ws = sc.take<bf>(T_s * 128ULL);
  if (!dt_ws || !dxg_ws || !dl_ws || !dr_ws) return TC2_ERR_OOM;

  constexpr uint64_t Tp = 64ULL * 64ULL;
  constexpr uint64_t pad_pair_bytes = Tp * 128ULL * sizeof(bf);
  const bool has_drop = (args->keep_u8 != nullptr);
  bf* z_pad = nullptr;
  bf* dy_pad = nullptr;
  bf* dx_pad = nullptr;
  uint8_t* m_pad = nullptr;
  uint8_t* k_pad = nullptr;
  if (need_pad) {
    z_pad = sc.take<bf>(Tp * 128ULL);
    dy_pad = sc.take<bf>(Tp * 128ULL);
    dx_pad = sc.take<bf>(Tp * 128ULL);
    m_pad = sc.take<uint8_t>(64ULL);
    k_pad = has_drop ? sc.take<uint8_t>(64ULL * 128ULL) : nullptr;
    if (!z_pad || !dy_pad || !dx_pad || !m_pad || (has_drop && !k_pad)) return TC2_ERR_OOM;
  }

  const LiveRange ranges[] = {
      {args->z_in.ptr, z_bytes, false},
      {args->dz_out.ptr, z_bytes, false},
      {args->dz_in.ptr, z_bytes, true},
      {planes, pl_sl.bytes, false},
      {tri, tr_sl.bytes, false},
      {dt_ws, ws_s_bytes, true},
      {dxg_ws, dxg_bytes, true},
      {dl_ws, ws_s_bytes, true},
      {dr_ws, ws_s_bytes, true},
      {z_pad, need_pad ? pad_pair_bytes : 0ULL, true},
      {dy_pad, need_pad ? pad_pair_bytes : 0ULL, true},
      {dx_pad, need_pad ? pad_pair_bytes : 0ULL, true},
      {m_pad, need_pad ? 64ULL : 0ULL, true},
      {k_pad, (need_pad && has_drop) ? (64ULL * 128ULL) : 0ULL, true},
      {args->ctx->weight_slab_base, total_slab_bytes, false},
      {m_in, m_in ? static_cast<uint64_t>(L) : 0ULL, false},
      {args->keep_u8, args->keep_u8 ? (static_cast<uint64_t>(L) * 128ULL) : 0ULL, false},
      {args->keep_rate_ptr, args->keep_rate_ptr ? static_cast<uint64_t>(sizeof(float)) : 0ULL, false},
  };
  if (!validate_live_ranges(ranges, static_cast<int>(sizeof(ranges) / sizeof(ranges[0])))) {
    return TC2_ERR_INVALID_ARG;
  }

  const bool add_dz = (args->cotangent.add_dz != 0u);
  const bool preserve_fp32_res = (args->cotangent.preserve_fp32_res_round != 0u);
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const bf* z_eff = static_cast<const bf*>(args->z_in.ptr);
  const bf* dy_eff = static_cast<const bf*>(args->dz_out.ptr);
  bf* dx_eff = static_cast<bf*>(args->dz_in.ptr);
  const uint8_t* m_eff = m_in;
  const uint8_t* k_eff = args->keep_u8;
  if (need_pad) {
    persist_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255ULL) / 256ULL), 256, 0, stream>>>(
        z_eff, z_pad, L, 64);
    persist_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255ULL) / 256ULL), 256, 0, stream>>>(
        dy_eff, dy_pad, L, 64);
    if (add_dz) {
      persist_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255ULL) / 256ULL), 256, 0, stream>>>(
          dx_eff, dx_pad, L, 64);
    }
    persist_pad_mask_keep_kernel<<<1, 64, 0, stream>>>(
        m_in, m_pad, args->keep_u8, k_pad, L, 64);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    z_eff = z_pad;
    dy_eff = dy_pad;
    dx_eff = dx_pad;
    m_eff = m_pad;
    k_eff = k_pad;
  }

  // Always recompute g_out/y_proj so bwd matches fwd (which runs save_gp=false).
  if (launch_b1_recomp_persist(
          L_eff, Ls, args->eps_in, args->eps_out, tri, z_eff, dy_eff, m_eff,
          w.wo, w.wgo, w.gi, w.bi, w.go, w.bo_ln, w.bo_bias, w.bgo_bias,
          k_eff, args->keep_rate_ptr, dt_ws, dxg_ws, stream) != 0) {
    return TC2_ERR_CUDA;
  }

  const bf* A = planes;
  const bf* B = planes + 128ULL * T_s;
  if (L_eff <= 2048 && k2_tma_available() && tc2_sm90_tm_b2_tma_joint_dadb != nullptr) {
    if (tc2_sm90_tm_b2_tma_joint_dadb(
            L_eff, Ls, outgoing, dt_ws, A, B, m_eff, dl_ws, dr_ws, 1.0f, stream) != 0) {
      return TC2_ERR_CUDA;
    }
  } else {
    if (args->ctx->cublas_ws_ptr &&
        args->ctx->cublas_ws_bytes < afm::cuda::kCublasWsBytes) {
      return TC2_ERR_INVALID_ARG;
    }
    afm::cuda::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
    if (!ch.get()) return TC2_ERR_CUDA;
    cudaError_t err = cudaSuccess;
    if (outgoing) {
      err = bmm_bf16_ld(ch.get(), CUBLAS_OP_N, CUBLAS_OP_N, B, dt_ws, dl_ws, L_eff, Ls, 128);
      if (err == cudaSuccess) {
        err = bmm_bf16_ld(ch.get(), CUBLAS_OP_N, CUBLAS_OP_T, A, dt_ws, dr_ws, L_eff, Ls, 128);
      }
    } else {
      err = bmm_bf16_ld(ch.get(), CUBLAS_OP_T, CUBLAS_OP_N, dt_ws, B, dl_ws, L_eff, Ls, 128);
      if (err == cudaSuccess) {
        err = bmm_bf16_ld(ch.get(), CUBLAS_OP_N, CUBLAS_OP_N, dt_ws, A, dr_ws, L_eff, Ls, 128);
      }
    }
    if (err != cudaSuccess) return TC2_ERR_CUDA;
  }

  if (launch_b7_persist(
          L_eff, Ls, args->eps_in, args->add_residual != 0u, add_dz,
          preserve_fp32_res, z_eff, dxg_ws, planes, dl_ws, dr_ws, dy_eff,
          m_eff, w.w1, w.gi, w.bi, w.bg_bias, dx_eff, stream) != 0) {
    return TC2_ERR_CUDA;
  }

  if (need_pad) {
    persist_unpad_pair_kernel<<<static_cast<unsigned>((T + 255ULL) / 256ULL), 256, 0, stream>>>(
        dx_eff, static_cast<bf*>(args->dz_in.ptr), L, 64);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

}  // namespace tc2::trunk

#ifdef TC2_SM90A_TM_PERSIST_TEST_API
#define TMP_EXPORT __attribute__((visibility("default")))
extern "C" {

TMP_EXPORT int tc2_tmp_test_warmup() {
  return (tc2_tm_persist_sm90::warmup_persist_impl(-1) == cudaSuccess) ? 0 : 1;
}

TMP_EXPORT int tc2_tmp_test_max_blocks(int which) {
  using namespace tc2_tm_persist_sm90;
  switch (which) {
    case 0: return max_active_blocks(tm_persist_k1, k1_p::NTHR, k1_p::SMEM);
    case 1: return max_active_blocks(tm_persist_k3<true, true, false>, k3_p::NTHR, k3_p::SMEM);
    case 2: return max_active_blocks(tm_persist_k3<true, true, true>,  k3_p::NTHR, k3_p::SMEM);
    case 3: return max_active_blocks(tm_persist_b1<true>, b1_p::NTHR, b1_p::SMEM);
    case 4: return max_active_blocks(tm_persist_b7<true, false, false>, b7_p::NTHR, b7_p::SMEM);
    case 5: return max_active_blocks(tm_persist_b1_recomp<true>, b1r_p::NTHR, b1r_p::SMEM);
    case 10: return max_active_blocks(tm_persist_k1_v2<false, false, false>, k1_v2::NTHR, k1_v2::SMEM);
    case 20: return max_active_blocks(tm_persist_k3_2cta_pin<true, true, false>, k3_2cta_pin::NTHR, k3_2cta_pin::SMEM);
    case 22: return max_active_blocks(tm_persist_b1_recomp_2cta_pin<true>, b1r_2cta_pin::NTHR, b1r_2cta_pin::SMEM);
    case 24: return max_active_blocks(tm_persist_b7_3cta_noef<true, false, false, false>, b7_p::NTHR, b7_p::SMEM);
    // W16-4 occupancy probes (shipped winners only)
    case 32: return max_active_blocks(tm_persist_b7_3cta_dbw<true, false, false, false>, b7_3cta_dbw::NTHR, b7_3cta_dbw::SMEM);
    case 36: return max_active_blocks(tm_persist_b1_recomp_2cta_pin_db<true>, b1r_2cta_pin::NTHR, b1r_2cta_pin::SMEM);
    default: return -1;
  }
}

TMP_EXPORT void tc2_tmp_test_reset_tma_cache() {
  tc2_tm_persist_sm90::global_tma_pool().reset();
}

TMP_EXPORT void tc2_tmp_test_tma_cache_stats(uint64_t* hits, uint64_t* misses, uint64_t* encodes) {
  tc2_tm_persist_sm90::global_tma_pool().stats(hits, misses, encodes);
}

TMP_EXPORT int tc2_tmp_test_k1(
    int L, int Ls, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k1_persist(
      L, Ls, eps_in,
      static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<const float*>(bp_bias),
      static_cast<bf*>(planes_buf), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_k1_ab(
    int L, int Ls_tri, int Ls_ab, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream) {
  return tc2_sm90_tm_persist_k1_ab(
      L, Ls_tri, Ls_ab, eps_in, z_in, mask_u8, w1, gi, bi, bg_bias, bp_bias, planes_buf, stream);
}

TMP_EXPORT int tc2_tmp_test_k3(
    int L, int Ls, float eps_in, float eps_out, int add_res, int save_gp,
    const void* tri, const void* z_in, const void* mask_u8,
    const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* g_out_cache, void* y_proj_cache, void* z_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k3_persist(
      L, Ls, eps_in, eps_out, add_res != 0, save_gp != 0,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(g_out_cache), static_cast<bf*>(y_proj_cache),
      static_cast<bf*>(z_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_k3_variant(
    int /*unused_db*/, int L, int Ls, float eps_in, float eps_out, int add_res, int save_gp,
    const void* tri, const void* z_in, const void* mask_u8,
    const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* g_out_cache, void* y_proj_cache, void* z_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k3_2cta_pin_impl(
      L, Ls, eps_in, eps_out, add_res != 0, save_gp != 0,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(g_out_cache), static_cast<bf*>(y_proj_cache),
      static_cast<bf*>(z_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_b1(
    int L, int Ls, float eps_out,
    const void* tri, const void* g_out_cache, const void* y_proj_cache, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo, const void* go,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b1_persist(
      L, Ls, eps_out,
      static_cast<const bf*>(tri), static_cast<const bf*>(g_out_cache),
      static_cast<const bf*>(y_proj_cache), static_cast<const bf*>(dy),
      static_cast<const uint8_t*>(mask_u8), static_cast<const bf*>(wo),
      static_cast<const bf*>(wgo), static_cast<const float*>(go),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_b1_recomp(
    int L, int Ls, float eps_in, float eps_out,
    const void* tri, const void* z_in, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b1_recomp_persist(
      L, Ls, eps_in, eps_out,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const bf*>(dy),
      static_cast<const uint8_t*>(mask_u8), static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_b1_recomp_variant(
    int use_db, int L, int Ls, float eps_in, float eps_out,
    const void* tri, const void* z_in, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b1r_2cta_pin_impl(
      use_db != 0, L, Ls, eps_in, eps_out,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const bf*>(dy),
      static_cast<const uint8_t*>(mask_u8), static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_b7(
    int L, int Ls, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b7_persist(
      L, Ls, eps_in, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
      static_cast<const bf*>(z_in), static_cast<const bf*>(dxg),
      static_cast<const bf*>(planes_buf), static_cast<const bf*>(dl), static_cast<const bf*>(dr),
      static_cast<const bf*>(dy), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<bf*>(dx_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_b7_variant(
    int variant, int L, int Ls_tri, int Ls_ab, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b7_variant(
      variant, L, Ls_tri, Ls_ab, eps_in, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
      static_cast<const bf*>(z_in), static_cast<const bf*>(dxg),
      static_cast<const bf*>(planes_buf), static_cast<const bf*>(dl), static_cast<const bf*>(dr),
      static_cast<const bf*>(dy), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<bf*>(dx_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_b7_ab(
    int L, int Ls_tri, int Ls_ab, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream) {
  return tc2_sm90_tm_persist_b7_ab(
      L, Ls_tri, Ls_ab, eps_in, add_res, add_dz, preserve_fp32_res,
      z_in, dxg, planes_buf, dl, dr, dy, mask_u8, w1, gi, bi, bg_bias, dx_out, stream);
}

TMP_EXPORT int tc2_tmp_test_k1_v1(
    int L, int Ls, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k1_persist(
      L, Ls, eps_in,
      static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<const float*>(bp_bias),
      static_cast<bf*>(planes_buf), static_cast<cudaStream_t>(stream), false);
}

TMP_EXPORT int tc2_tmp_test_k3_v1(
    int L, int Ls, float eps_in, float eps_out, int add_res, int save_gp,
    const void* tri, const void* z_in, const void* mask_u8,
    const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* g_out_cache, void* y_proj_cache, void* z_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k3_persist(
      L, Ls, eps_in, eps_out, add_res != 0, save_gp != 0,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(g_out_cache), static_cast<bf*>(y_proj_cache),
      static_cast<bf*>(z_out), static_cast<cudaStream_t>(stream), false);
}

TMP_EXPORT int tc2_tmp_test_b1_recomp_v1(
    int L, int Ls, float eps_in, float eps_out,
    const void* tri, const void* z_in, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b1_recomp_persist(
      L, Ls, eps_in, eps_out,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const bf*>(dy),
      static_cast<const uint8_t*>(mask_u8), static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out), static_cast<cudaStream_t>(stream), false);
}

TMP_EXPORT int tc2_tmp_test_b7_v1(
    int L, int Ls, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b7_persist(
      L, Ls, eps_in, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
      static_cast<const bf*>(z_in), static_cast<const bf*>(dxg),
      static_cast<const bf*>(planes_buf), static_cast<const bf*>(dl), static_cast<const bf*>(dr),
      static_cast<const bf*>(dy), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<bf*>(dx_out), static_cast<cudaStream_t>(stream), false);
}

}  // extern "C"
#endif  // TC2_SM90A_TM_PERSIST_TEST_API
