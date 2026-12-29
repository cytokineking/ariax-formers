// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0
// Isolated device TU for Wave 5 Hopper sm_90a Exact-BF16 TriMul v6.
// Exports:
//   tc2_trunk_sm90a_tm_v6_warmup(int dev)
//   tc2_trunk_sm90a_tm_v6_fwd(const Tc2TriMulFwdArgs* args)
//   tc2_trunk_sm90a_tm_v6_bwd(const Tc2TriMulBwdArgs* args)
// Conforms to frozen Tc2TriMulFwdArgs / Tc2TriMulBwdArgs ABI (zero cudaMalloc, CMDBUF=1 safe).
#include "trimul_sm90a_v6.cuh"

#include <cstdlib>

#include "tc2_arch_ops.h"
#include "tc2_raii.hpp"
#include "tc2_tape_abi.h"
#include "tc2_trunk_abi.h"
#include "tc2_weight_layout.hpp"
#include "tc2_weights_abi.h"

namespace tc2_tm_v6_sm90 {
namespace {

inline bool is_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}
inline uint64_t align_up_256(uint64_t x) noexcept {
  uint64_t out = 0;
  return tc2::trunk::CheckedOffset::checked_align_up(x, TC2_CACHE_ALIGN, &out) ? out : UINT64_MAX;
}
inline int round_up_16(int x) noexcept { return ((x + 15) / 16) * 16; }
inline int round_up_64(int x) noexcept { return ((x + 63) / 64) * 64; }
inline bool range_valid(const void* p, uint64_t bytes) noexcept {
  if (!p) return bytes == 0;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  return bytes <= (UINT64_MAX - static_cast<uint64_t>(addr));
}
inline bool ranges_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa <= pb) return static_cast<uint64_t>(pb - pa) < a_bytes;
  return static_cast<uint64_t>(pa - pb) < b_bytes;
}
struct LiveRange { const void* ptr; uint64_t bytes; bool writable; };
inline bool validate_live_ranges(const LiveRange* rs, int n) noexcept {
  for (int i = 0; i < n; ++i) if (!range_valid(rs[i].ptr, rs[i].bytes)) return false;
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if ((rs[i].writable || rs[j].writable) && ranges_overlap(rs[i].ptr, rs[i].bytes, rs[j].ptr, rs[j].bytes)) return false;
    }
  }
  return true;
}

struct TmV6Weights {
  const bf* w1; const bf* wt5; const bf* wo; const bf* wgo;
  const float* bg_bias; const float* bp_bias; const float* bo_bias; const float* bgo_bias;
  const float* gi; const float* bi; const float* go; const float* bo_ln;
};

inline bool unpack_weights(
    const Tc2ExecContext* ctx, const Tc2Dims* dims, const Tc2SublayerWeightDesc* wdesc,
    int outgoing, TmV6Weights* out, uint64_t* out_slab_bytes = nullptr, uint32_t* out_blk_idx = nullptr) {
  if (!ctx || !ctx->weight_slab_base || !dims || !wdesc || !out) return false;
  if (ctx->arch_id != TC2_ARCH_SM90A) return false;
  if (dims->N_blocks == 0u || dims->N_blocks > TC2_MAX_EVOFORMER_BLOCKS) return false;
  if (!is_aligned(ctx->weight_slab_base, TC2_WEIGHT_SLAB_ALIGN)) return false;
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
      exp.bytes != tc2::trunk::TriMulSm90Layout::kTotalBytes) return false;
  if (out_slab_bytes) *out_slab_bytes = total_slab;
  if (out_blk_idx) *out_blk_idx = static_cast<uint32_t>(blk_idx);
  const uint8_t* base = static_cast<const uint8_t*>(ctx->weight_slab_base) + wdesc->offset;
  using L = tc2::trunk::TriMulSm90Layout;
  out->w1 = reinterpret_cast<const bf*>(base + L::kW1);
  out->wt5 = reinterpret_cast<const bf*>(base + L::kWt5);
  out->wo = reinterpret_cast<const bf*>(base + L::kWo);
  out->wgo = reinterpret_cast<const bf*>(base + L::kWgo);
  out->bg_bias = reinterpret_cast<const float*>(base + L::kBgBias);
  out->bp_bias = reinterpret_cast<const float*>(base + L::kBpBias);
  out->bo_bias = reinterpret_cast<const float*>(base + L::kBoBias);
  out->bgo_bias = reinterpret_cast<const float*>(base + L::kBgoBias);
  out->gi = reinterpret_cast<const float*>(base + L::kGi);
  out->bi = reinterpret_cast<const float*>(base + L::kBi);
  out->go = reinterpret_cast<const float*>(base + L::kGo);
  out->bo_ln = reinterpret_cast<const float*>(base + L::kBoLn);
  return true;
}

inline bool slice_in_bounds(const Tc2ExecContext* ctx, const Tc2TapeSlice& sl, uint64_t need) noexcept {
  if (!ctx || !ctx->tape_base || !is_aligned(ctx->tape_base, TC2_CACHE_ALIGN)) return false;
  if (!range_valid(ctx->tape_base, ctx->tape_bytes)) return false;
  return (sl.offset % TC2_CACHE_ALIGN == 0ULL) &&
         sl.offset <= ctx->tape_bytes && need <= sl.bytes && sl.bytes <= ctx->tape_bytes - sl.offset;
}

inline bool validate_block_tape(
    const Tc2ExecContext* ctx, const Tc2Dims* dims, const Tc2BlockTapeDesc* tape,
    uint32_t expected_blk_idx) noexcept {
  if (!ctx || !dims || !tape) return false;
  if (!ctx->tape_base || !is_aligned(ctx->tape_base, TC2_CACHE_ALIGN)) return false;
  if (!range_valid(ctx->tape_base, ctx->tape_bytes)) return false;
  if (tape->block_index >= dims->N_blocks || tape->block_index != expected_blk_idx) return false;
  if ((tape->block_offset % TC2_CACHE_ALIGN) != 0ULL ||
      tape->block_offset > ctx->tape_bytes ||
      tape->block_bytes > ctx->tape_bytes - tape->block_offset) return false;
  struct Span { uint64_t off, len; };
  Span spans[42]; int n = 0;
  auto add = [&](const Tc2TapeSlice& sl) -> bool {
    if (sl.bytes == 0ULL) return true;
    if ((sl.offset % TC2_CACHE_ALIGN) != 0ULL || sl.offset < tape->block_offset) return false;
    const uint64_t rel = sl.offset - tape->block_offset;
    if (rel > tape->block_bytes || sl.bytes > tape->block_bytes - rel || n >= 42) return false;
    spans[n++] = {sl.offset, sl.bytes}; return true;
  };
  const bool alias_pair_in = (tape->opm_first != 0u) && ((tape->save_mask & TC2_SAVE_Z_BOUNDS) != 0u) &&
                             tape->pair_in.offset == tape->z_bounds[0].offset &&
                             tape->pair_in.bytes == tape->z_bounds[0].bytes;
  const bool alias_msa_in = ((tape->save_mask & TC2_SAVE_M_TRACK) != 0u) &&
                            tape->msa_in.offset == tape->msa_row_in.offset &&
                            tape->msa_in.bytes == tape->msa_row_in.bytes;
  if ((!alias_pair_in && !add(tape->pair_in)) || (!alias_msa_in && !add(tape->msa_in))) return false;
  for (int i = 0; i < 5; ++i) if (!add(tape->z_bounds[i])) return false;
  if (!add(tape->msa_row_in) || !add(tape->msa_col_in) || !add(tape->msa_trans_in) ||
      !add(tape->msa_trans_relu_1bit) || !add(tape->opm_in) || !add(tape->opm_left_proj) ||
      !add(tape->opm_right_proj) || !add(tape->pt_relu_1bit)) return false;
  for (int d = 0; d < 2; ++d) {
    if (!add(tape->tm_tri[d]) || !add(tape->tm_st_in[d]) || !add(tape->tm_st_out[d]) ||
        !add(tape->tm_ps[d]) || !add(tape->tm_gs[d]) || !add(tape->tm_planes[d]) ||
        !add(tape->ta_o[d]) || !add(tape->ta_lse[d]) || !add(tape->ta_st_in[d]) ||
        !add(tape->ta_qkvg[d]) || !add(tape->ta_bias[d])) return false;
  }
  for (int i = 0; i < 5; ++i) if (!add(tape->ln_stats[i])) return false;
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j)
      if ((spans[i].off <= spans[j].off) ? (spans[j].off - spans[i].off) < spans[i].len
                                         : (spans[i].off - spans[j].off) < spans[j].len) return false;
  return true;
}

inline bool extract_seq_mask(const Tc2MaskViews* masks, uint32_t L, const uint8_t** out_mask) noexcept {
  *out_mask = nullptr;
  if (!masks) return true;
  if (masks->L != L) return false;
  if ((masks->mask_flags & TC2_MASK_PHYSICAL_PAD) != 0u && masks->seq_mask_u8 == nullptr) return false;
  *out_mask = masks->seq_mask_u8;
  return true;
}
inline bool pair_view_ok(const Tc2TensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && is_aligned(v.ptr, 16ULL) && v.dtype == TC2_DTYPE_BF16 &&
         v.rows >= T && v.cols == 128ULL && v.ld == 128ULL;
}
inline bool pair_view_ok(const Tc2ConstTensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && is_aligned(v.ptr, 16ULL) && v.dtype == TC2_DTYPE_BF16 &&
         v.rows >= T && v.cols == 128ULL && v.ld == 128ULL;
}
struct Bump {
  uint8_t* ptr; uint64_t off; uint64_t cap;
  void* alloc(uint64_t bytes) {
    uint64_t a = 0;
    if (!tc2::trunk::CheckedOffset::checked_align_up(bytes, TC2_CACHE_ALIGN, &a)) return nullptr;
    if (off > cap || a > cap - off) return nullptr;
    void* p = ptr + off; off += a; return p;
  }
};

inline bool make_plane_maps_208(
    PlaneMaps208* out, const void* base, uint64_t l64, uint64_t ls64, uint64_t ts64, const char* tag) {
  return make_map<3>(&out->m64, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, tag, CU_TENSOR_MAP_SWIZZLE_128B) &&
         make_map<3>(&out->mr16, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 16, 1}, tag, CU_TENSOR_MAP_SWIZZLE_128B) &&
         make_map<3>(&out->mc16, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {16, 64, 1}, tag, CU_TENSOR_MAP_SWIZZLE_32B) &&
         make_map<3>(&out->mcor, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {16, 16, 1}, tag, CU_TENSOR_MAP_SWIZZLE_32B);
}

// Bitfield variant selector:
//   bit 0 + bit 4: k1_mode (0=wres, 1=2cta, 2=wres_pp, 3=2cta_pp)
//   bit 1: k3_mode (0=wres 2-WG 2-CTA, 1=4wg dbl-buf)
//   bit 2: b1_mode (0=2cta BM=64, 1=4wg BM=128)
//   bit 3: b7_mode (0=wres 4-WG 1-CTA, 1=2cta BM=64)
//   bit 5: k1_2cta_pp w_split (0=nchunks_128, 1=2*nchunks_128 half-W split)
inline bool env_tm_b7_alg_enabled() noexcept {
  static const bool enabled = [] {
    const char* v = std::getenv("BC2_CUDA_TM_B7_ALG");
    if (!v || !v[0]) return true;
    return !(v[0] == '0' && v[1] == '\0');
  }();
  return enabled;
}

template <typename Fn>
inline int max_active_blocks_v6(Fn kernel, int block_threads, int smem_bytes) {
  static std::mutex mtx;
  static const void* done_fn[128] = {};
  static int done_dev[128] = {};
  static int done_val[128] = {};
  static int done_n = 0;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 132;
  const void* kptr = reinterpret_cast<const void*>(kernel);
  {
    std::lock_guard<std::mutex> lock(mtx);
    for (int i = 0; i < done_n; ++i) {
      if (done_fn[i] == kptr && done_dev[i] == dev) return done_val[i];
    }
  }
  if (ensure_smem(kernel, smem_bytes) != cudaSuccess) return sm_count(dev);
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, block_threads, smem_bytes) != cudaSuccess || nb <= 0) {
    nb = 1;
  }
  const int nc = nb * sm_count(dev);
  std::lock_guard<std::mutex> lock(mtx);
  if (done_n < 128) { done_fn[done_n] = kptr; done_dev[done_n] = dev; done_val[done_n] = nc; ++done_n; }
  return nc;
}

constexpr int kDefaultVariant = 1;

cudaError_t warmup_v6_impl(int dev) {
  if (dev >= 0) {
    cudaError_t e = cudaSetDevice(dev);
    if (e != cudaSuccess) return e;
  }
  cudaStream_t st = nullptr;
  cudaError_t e = cudaSuccess;
  if ((e = ensure_smem(tm_v6_k1_wres, k1_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k1_2cta, k1_2c::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k1_wres_pp, k1_wres_pp::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k1_2cta_pp<false>, k1_2c::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k1_2cta_pp<true>, k1_2c::SMEM, st)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_v6_k3_wres<false, false, false>, k3_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_wres<false, true,  false>, k3_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_wres<true,  false, false>, k3_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_wres<true,  true,  false>, k3_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_wres<false, false, true>,  k3_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_wres<false, true,  true>,  k3_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_wres<true,  false, true>,  k3_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_wres<true,  true,  true>,  k3_wres::SMEM, st)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_v6_k3_4wg<false, false, false>, k3_4wg::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_4wg<false, true,  false>, k3_4wg::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_4wg<true,  false, false>, k3_4wg::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_4wg<true,  true,  false>, k3_4wg::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_4wg<false, false, true>,  k3_4wg::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_4wg<false, true,  true>,  k3_4wg::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_4wg<true,  false, true>,  k3_4wg::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_k3_4wg<true,  true,  true>,  k3_4wg::SMEM, st)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_v6_b1_2cta<false>, b1_2c::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b1_2cta<true>,  b1_2c::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b1_4wg<false>,  b1_4wg::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b1_4wg<true>,   b1_4wg::SMEM, st)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_v6_b7_wres<false, false, false>, b7_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_wres<true,  false, false>, b7_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_wres<false, true,  false>, b7_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_wres<true,  true,  false>, b7_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_wres<false, false, true>,  b7_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_wres<true,  false, true>,  b7_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_wres<false, true,  true>,  b7_wres::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_wres<true,  true,  true>,  b7_wres::SMEM, st)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_v6_b7_2cta<false, false, false>, b7_2c::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_2cta<true,  false, false>, b7_2c::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_2cta<false, true,  false>, b7_2c::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_2cta<true,  true,  false>, b7_2c::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_2cta<false, false, true>,  b7_2c::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_2cta<true,  false, true>,  b7_2c::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_2cta<false, true,  true>,  b7_2c::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7_2cta<true,  true,  true>,  b7_2c::SMEM, st)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_v6_b7alg_bm64_1wg<true,  false, false>, b7alg_v6::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7alg_bm64_1wg<true,  false, true>,  b7alg_v6::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7alg_bm64_1wg<true,  true,  false>, b7alg_v6::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7alg_bm64_1wg<true,  true,  true>,  b7alg_v6::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7alg_bm64_1wg<false, false, false>, b7alg_v6::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_b7alg_bm64_1wg<false, true,  false>, b7alg_v6::SMEM, st)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_v6_ctr192<0,0,false,true,0,0,true>,  cr192v6::SMEM_FWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr192<0,0,false,true,0,0,false>, cr192v6::SMEM_FWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr192<1,1,false,true,1,1,true>,  cr192v6::SMEM_FWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr192<1,1,false,true,1,1,false>, cr192v6::SMEM_FWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr192<0,1,true,true,1,1,true>,   cr192v6::SMEM_BWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr192<0,1,true,true,1,1,false>,  cr192v6::SMEM_BWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr192<0,0,true,false,0,1,true>,  cr192v6::SMEM_BWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr192<0,0,true,false,0,1,false>, cr192v6::SMEM_BWD, st)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_v6_ctr208<0,0,false,true,0,0,true>,  cr208v6::SMEM_FWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr208<0,0,false,true,0,0,false>, cr208v6::SMEM_FWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr208<1,1,false,true,1,1,true>,  cr208v6::SMEM_FWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr208<1,1,false,true,1,1,false>, cr208v6::SMEM_FWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr208<0,1,true,true,1,1,true>,   cr208v6::SMEM_BWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr208<0,1,true,true,1,1,false>,  cr208v6::SMEM_BWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr208<0,0,true,false,0,1,true>,  cr208v6::SMEM_BWD, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_ctr208<0,0,true,false,0,1,false>, cr208v6::SMEM_BWD, st)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_v6_contract128<0,0,false,true>,  ct128::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_contract128<0,0,false,false>, ct128::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_contract128<1,1,false,true>,  ct128::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_contract128<1,1,false,false>, ct128::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_contract128<0,1,true,true>,   ct128::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_contract128<0,1,true,false>,  ct128::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_contract128<1,1,true,true>,   ct128::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_contract128<1,1,true,false>,  ct128::SMEM, st)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v6_contract128<0,0,true,true>,   ct128::SMEM, st)) != cudaSuccess) return e;
  return ensure_smem(tm_v6_contract128<0,0,true,false>, ct128::SMEM, st);
}

Tc2Status launch_fwd_raw(
    int L, int Ls, float eps_in, float eps_out, int outgoing, bool add_res, bool save_for_bwd,
    const bf* z, const uint8_t* mask_u8, const TmV6Weights& w,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    bf* planes_buf, bf* tri_buf, bf* out,
    int stage_mask, int variant, cudaStream_t stream) {
  if (L < 128 || L > 512 || (L % 8) != 0 || Ls < L || (Ls % 8) != 0) return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!z || !out || !planes_buf || !tri_buf) return TC2_ERR_INVALID_ARG;
  if (!w.w1 || !w.wo || !w.wgo || !w.gi || !w.bi || !w.go || !w.bo_ln) return TC2_ERR_INVALID_ARG;
  if (!is_aligned(z, 16) || !is_aligned(out, 16) || !is_aligned(planes_buf, 16) || !is_aligned(tri_buf, 16) ||
      !is_aligned(w.w1, 16) || !is_aligned(w.wo, 16) || !is_aligned(w.wgo, 16) ||
      !is_aligned(w.bg_bias, 8) || !is_aligned(w.bp_bias, 8) ||
      !is_aligned(w.bo_bias, 8) || !is_aligned(w.bgo_bias, 8) ||
      !is_aligned(w.gi, 16) || !is_aligned(w.bi, 16) || !is_aligned(w.go, 8) || !is_aligned(w.bo_ln, 8) ||
      (keep_rate_ptr && !is_aligned(keep_rate_ptr, alignof(float)))) return TC2_ERR_INVALID_ARG;

  const bool has_drop = (keep_u8 != nullptr);
  const int T = L * L;
  const long Ts = static_cast<long>(L) * static_cast<long>(Ls);
  const uint64_t l64 = static_cast<uint64_t>(L), ls64 = static_cast<uint64_t>(Ls), ts64 = static_cast<uint64_t>(Ts);
  const bool aligned_128 = (L == Ls) && ((L & 127) == 0);
  const bool aligned_192 = (L == 192);
  const bool use_cr192 = (L <= 192);
  const bool use_cr208 = (L > 192 && L <= 208);

  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const int sms = sm_count(dev);
  const int nchunks_64 = (T + 63) / 64;
  const int nchunks_128 = (T + 127) / 128;
  const int grid_1c_64 = std::min(nchunks_64, sms);
  const int grid_1c_128 = std::min(nchunks_128, sms);
  const int grid_2c_64 = std::min(nchunks_64, sms * 2);
  const int grid_2c_128 = nchunks_128;
  const FastDiv fdL = FastDiv::make(L);

  const int k1_mode = (variant & 1) | ((variant >> 3) & 2);
  const int k1_ws = (variant >> 5) & 1;
  const int k3_mode = (variant >> 1) & 1;

  // 1. K1 v6/v7 (skips xn write in BOTH rec0 and rec1!)
  if (stage_mask & 1) {
    if (k1_mode == 0) {
      if (ensure_smem(tm_v6_k1_wres, k1_wres::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
      tm_v6_k1_wres<<<grid_1c_64, k1_wres::NTHR, k1_wres::SMEM, stream>>>(
          L, Ls, T, Ts, nchunks_64, eps_in, fdL, z, w.w1, mask_u8, w.gi, w.bi, w.bg_bias, w.bp_bias, planes_buf);
    } else if (k1_mode == 1) {
      if (L == 128 && variant == kDefaultVariant) {
        if (ensure_smem(tm_v6_k1_2cta_pp<true>, k1_2c::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
        tm_v6_k1_2cta_pp<true><<<nchunks_128 * 2, k1_2c::NTHR, k1_2c::SMEM, stream>>>(
            L, Ls, T, Ts, nchunks_128, eps_in, fdL, z, w.w1, mask_u8, w.gi, w.bi, w.bg_bias, w.bp_bias, planes_buf);
      } else {
        if (ensure_smem(tm_v6_k1_2cta, k1_2c::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
        tm_v6_k1_2cta<<<grid_2c_128, k1_2c::NTHR, k1_2c::SMEM, stream>>>(
            L, Ls, T, Ts, nchunks_128, eps_in, fdL, z, w.w1, mask_u8, w.gi, w.bi, w.bg_bias, w.bp_bias, planes_buf);
      }
    } else if (k1_mode == 2) {
      const int grid_k1pp = std::min((nchunks_64 + 3) / 4, sms);
      if (ensure_smem(tm_v6_k1_wres_pp, k1_wres_pp::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
      tm_v6_k1_wres_pp<<<grid_k1pp, k1_wres_pp::NTHR, k1_wres_pp::SMEM, stream>>>(
          L, Ls, T, Ts, nchunks_64, eps_in, fdL, z, w.w1, mask_u8, w.gi, w.bi, w.bg_bias, w.bp_bias, planes_buf);
    } else if (k1_ws == 0) {
      if (ensure_smem(tm_v6_k1_2cta_pp<false>, k1_2c::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
      tm_v6_k1_2cta_pp<false><<<nchunks_128, k1_2c::NTHR, k1_2c::SMEM, stream>>>(
          L, Ls, T, Ts, nchunks_128, eps_in, fdL, z, w.w1, mask_u8, w.gi, w.bi, w.bg_bias, w.bp_bias, planes_buf);
    } else {
      if (ensure_smem(tm_v6_k1_2cta_pp<true>, k1_2c::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
      tm_v6_k1_2cta_pp<true><<<nchunks_128 * 2, k1_2c::NTHR, k1_2c::SMEM, stream>>>(
          L, Ls, T, Ts, nchunks_128, eps_in, fdL, z, w.w1, mask_u8, w.gi, w.bi, w.bg_bias, w.bp_bias, planes_buf);
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 2. K2 v6 contraction
  if (stage_mask & 2) {
    const bf* A = planes_buf;
    const bf* B = planes_buf + 128ULL * ts64;
    if (use_cr192) {
      CUtensorMap ma{}, mb{}, mo{};
      if (!make_map<3>(&ma, A, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v6_192_a") ||
          !make_map<3>(&mb, B, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v6_192_b") ||
          !make_map<3>(&mo, tri_buf, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v6_192_o"))
        return TC2_ERR_INVALID_ARG;
      if (outgoing) {
        if (aligned_192) { if (ensure_smem(tm_v6_ctr192<0,0,false,true,0,0,true>, cr192v6::SMEM_FWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr192<0,0,false,true,0,0,true><<<128, cr192v6::NTHR, cr192v6::SMEM_FWD, stream>>>(L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, tri_buf, nullptr); }
        else             { if (ensure_smem(tm_v6_ctr192<0,0,false,true,0,0,false>, cr192v6::SMEM_FWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr192<0,0,false,true,0,0,false><<<128, cr192v6::NTHR, cr192v6::SMEM_FWD, stream>>>(L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, tri_buf, nullptr); }
      } else {
        if (aligned_192) { if (ensure_smem(tm_v6_ctr192<1,1,false,true,1,1,true>, cr192v6::SMEM_FWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr192<1,1,false,true,1,1,true><<<128, cr192v6::NTHR, cr192v6::SMEM_FWD, stream>>>(L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, tri_buf, nullptr); }
        else             { if (ensure_smem(tm_v6_ctr192<1,1,false,true,1,1,false>, cr192v6::SMEM_FWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr192<1,1,false,true,1,1,false><<<128, cr192v6::NTHR, cr192v6::SMEM_FWD, stream>>>(L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, tri_buf, nullptr); }
      }
    } else if (use_cr208) {
      PlaneMaps208 mp0{}, mp1{}, mp_d{};
      CUtensorMap mo{};
      if (!make_plane_maps_208(&mp0, A, l64, ls64, ts64, "v6_208_a") ||
          !make_plane_maps_208(&mp1, B, l64, ls64, ts64, "v6_208_b") ||
          !make_map<3>(&mo, tri_buf, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v6_208_o"))
        return TC2_ERR_INVALID_ARG;
      const bool n8 = (L <= 200);
      if (outgoing) {
        if (n8) { if (ensure_smem(tm_v6_ctr208<0,0,false,true,0,0,true>, cr208v6::SMEM_FWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr208<0,0,false,true,0,0,true><<<128, cr208v6::NTHR, cr208v6::SMEM_FWD, stream>>>(L, Ls, Ts, mp0, mp1, mp_d, mo, mo, nullptr, tri_buf, nullptr); }
        else    { if (ensure_smem(tm_v6_ctr208<0,0,false,true,0,0,false>, cr208v6::SMEM_FWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr208<0,0,false,true,0,0,false><<<128, cr208v6::NTHR, cr208v6::SMEM_FWD, stream>>>(L, Ls, Ts, mp0, mp1, mp_d, mo, mo, nullptr, tri_buf, nullptr); }
      } else {
        if (n8) { if (ensure_smem(tm_v6_ctr208<1,1,false,true,1,1,true>, cr208v6::SMEM_FWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr208<1,1,false,true,1,1,true><<<128, cr208v6::NTHR, cr208v6::SMEM_FWD, stream>>>(L, Ls, Ts, mp0, mp1, mp_d, mo, mo, nullptr, tri_buf, nullptr); }
        else    { if (ensure_smem(tm_v6_ctr208<1,1,false,true,1,1,false>, cr208v6::SMEM_FWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr208<1,1,false,true,1,1,false><<<128, cr208v6::NTHR, cr208v6::SMEM_FWD, stream>>>(L, Ls, Ts, mp0, mp1, mp_d, mo, mo, nullptr, tri_buf, nullptr); }
      }
    } else {
      const int mt = (L + ct128::BM - 1) / ct128::BM;
      const int nt = (L + ct128::BN - 1) / ct128::BN;
      const int ntiles = 128 * mt * nt;
      const int grid_ct = std::min(ntiles, sms * 2);
      if (outgoing) {
        if (aligned_128) { if (ensure_smem(tm_v6_contract128<0,0,false,true>, ct128::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_contract128<0,0,false,true><<<grid_ct, ct128::NTHR, ct128::SMEM, stream>>>(L, Ls, Ts, mt, nt, ntiles, A, B, nullptr, tri_buf); }
        else             { if (ensure_smem(tm_v6_contract128<0,0,false,false>, ct128::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_contract128<0,0,false,false><<<grid_ct, ct128::NTHR, ct128::SMEM, stream>>>(L, Ls, Ts, mt, nt, ntiles, A, B, nullptr, tri_buf); }
      } else {
        if (aligned_128) { if (ensure_smem(tm_v6_contract128<1,1,false,true>, ct128::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_contract128<1,1,false,true><<<grid_ct, ct128::NTHR, ct128::SMEM, stream>>>(L, Ls, Ts, mt, nt, ntiles, A, B, nullptr, tri_buf); }
        else             { if (ensure_smem(tm_v6_contract128<1,1,false,false>, ct128::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_contract128<1,1,false,false><<<grid_ct, ct128::NTHR, ct128::SMEM, stream>>>(L, Ls, Ts, mt, nt, ntiles, A, B, nullptr, tri_buf); }
      }
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 3. K3 v6
  if (stage_mask & 4) {
    auto launch_k3 = [&](auto kfn, int smem, int grid, int nthr) -> cudaError_t {
      cudaError_t se = ensure_smem(kfn, smem, stream);
      if (se != cudaSuccess) return se;
      const int nc = (nthr == k3_4wg::NTHR) ? nchunks_128 : nchunks_64;
      kfn<<<grid, nthr, smem, stream>>>(
          L, Ls, T, Ts, nc, eps_in, eps_out, fdL, tri_buf, z, w.wo, w.wgo,
          mask_u8, w.gi, w.bi, w.go, w.bo_ln, w.bo_bias, w.bgo_bias, keep_u8, keep_rate_ptr, out);
      return cudaGetLastError();
    };
    cudaError_t e = cudaSuccess;
    const bool ev = !save_for_bwd;
    if (k3_mode == 0) {
      if (ev) e = add_res ? (has_drop ? launch_k3(tm_v6_k3_wres<true, true, true>, k3_wres::SMEM, grid_2c_64, k3_wres::NTHR) : launch_k3(tm_v6_k3_wres<true, false, true>, k3_wres::SMEM, grid_2c_64, k3_wres::NTHR))
                          : (has_drop ? launch_k3(tm_v6_k3_wres<false, true, true>, k3_wres::SMEM, grid_2c_64, k3_wres::NTHR) : launch_k3(tm_v6_k3_wres<false, false, true>, k3_wres::SMEM, grid_2c_64, k3_wres::NTHR));
      else    e = add_res ? (has_drop ? launch_k3(tm_v6_k3_wres<true, true, false>, k3_wres::SMEM, grid_2c_64, k3_wres::NTHR) : launch_k3(tm_v6_k3_wres<true, false, false>, k3_wres::SMEM, grid_2c_64, k3_wres::NTHR))
                          : (has_drop ? launch_k3(tm_v6_k3_wres<false, true, false>, k3_wres::SMEM, grid_2c_64, k3_wres::NTHR) : launch_k3(tm_v6_k3_wres<false, false, false>, k3_wres::SMEM, grid_2c_64, k3_wres::NTHR));
    } else {
      if (ev) e = add_res ? (has_drop ? launch_k3(tm_v6_k3_4wg<true, true, true>, k3_4wg::SMEM, grid_1c_128, k3_4wg::NTHR) : launch_k3(tm_v6_k3_4wg<true, false, true>, k3_4wg::SMEM, grid_1c_128, k3_4wg::NTHR))
                          : (has_drop ? launch_k3(tm_v6_k3_4wg<false, true, true>, k3_4wg::SMEM, grid_1c_128, k3_4wg::NTHR) : launch_k3(tm_v6_k3_4wg<false, false, true>, k3_4wg::SMEM, grid_1c_128, k3_4wg::NTHR));
      else    e = add_res ? (has_drop ? launch_k3(tm_v6_k3_4wg<true, true, false>, k3_4wg::SMEM, grid_1c_128, k3_4wg::NTHR) : launch_k3(tm_v6_k3_4wg<true, false, false>, k3_4wg::SMEM, grid_1c_128, k3_4wg::NTHR))
                          : (has_drop ? launch_k3(tm_v6_k3_4wg<false, true, false>, k3_4wg::SMEM, grid_1c_128, k3_4wg::NTHR) : launch_k3(tm_v6_k3_4wg<false, false, false>, k3_4wg::SMEM, grid_1c_128, k3_4wg::NTHR));
    }
    if (e != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

Tc2Status launch_bwd_raw(
    int L, int Ls, float eps_in, float eps_out, int outgoing, bool add_res, bool add_dz, bool preserve_fp32_res,
    const bf* z_in, const bf* dy, const uint8_t* mask_u8, const TmV6Weights& w,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const bf* planes_buf, const bf* tri_buf,
    bf* dxg_ws, bf* dt_ws, bf* dl_ws, bf* dr_ws,
    bf* dx_out, int stage_mask, int variant, cudaStream_t stream) {
  if (L < 128 || L > 512 || (L % 8) != 0 || Ls < L || (Ls % 8) != 0) return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!z_in || !dy || !dx_out || !planes_buf || !tri_buf || !dxg_ws || !dt_ws || !dl_ws || !dr_ws) return TC2_ERR_INVALID_ARG;
  if (!w.w1 || !w.wo || !w.wgo || !w.gi || !w.bi || !w.go || !w.bo_ln) return TC2_ERR_INVALID_ARG;
  if (!is_aligned(z_in, 16) || !is_aligned(dy, 16) || !is_aligned(dx_out, 16) ||
      !is_aligned(planes_buf, 16) || !is_aligned(tri_buf, 16) ||
      !is_aligned(dxg_ws, 16) || !is_aligned(dt_ws, 16) || !is_aligned(dl_ws, 16) || !is_aligned(dr_ws, 16) ||
      !is_aligned(w.w1, 16) || !is_aligned(w.wo, 16) || !is_aligned(w.wgo, 16) ||
      !is_aligned(w.bg_bias, 8) || !is_aligned(w.bp_bias, 8) ||
      !is_aligned(w.bo_bias, 8) || !is_aligned(w.bgo_bias, 8) ||
      !is_aligned(w.gi, 16) || !is_aligned(w.bi, 16) || !is_aligned(w.go, 8) || !is_aligned(w.bo_ln, 8) ||
      (keep_rate_ptr && !is_aligned(keep_rate_ptr, alignof(float)))) return TC2_ERR_INVALID_ARG;

  const bool has_drop = (keep_u8 != nullptr);
  const int T = L * L;
  const long Ts = static_cast<long>(L) * static_cast<long>(Ls);
  const uint64_t l64 = static_cast<uint64_t>(L), ls64 = static_cast<uint64_t>(Ls), ts64 = static_cast<uint64_t>(Ts);
  const bool aligned_128 = (L == Ls) && ((L & 127) == 0);
  const bool aligned_192 = (L == 192);
  const bool use_cr192 = (L <= 192);
  const bool use_cr208 = (L > 192 && L <= 208);

  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const int sms = sm_count(dev);
  const int nchunks_64 = (T + 63) / 64;
  const int nchunks_128 = (T + 127) / 128;
  const int grid_1c_128 = std::min(nchunks_128, sms);
  const int grid_2c_64 = std::min(nchunks_64, sms * 2);
  const FastDiv fdL = FastDiv::make(L);

  const int b1_mode = (variant >> 2) & 1;
  const int b7_mode = (variant >> 3) & 1;

  // 1. B1 v6 (fuses dXg = dG @ Wgo into dg_ws, reads z_in directly!)
  if (stage_mask & 1) {
    if (b1_mode == 0) {
      if (has_drop) { if (ensure_smem(tm_v6_b1_2cta<true>, b1_2c::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_b1_2cta<true><<<grid_2c_64, b1_2c::NTHR, b1_2c::SMEM, stream>>>(L, Ls, T, Ts, nchunks_64, eps_in, eps_out, fdL, tri_buf, z_in, dy, w.wo, w.wgo, w.gi, w.bi, w.go, w.bo_ln, w.bo_bias, w.bgo_bias, mask_u8, keep_u8, keep_rate_ptr, dt_ws, dxg_ws); }
      else          { if (ensure_smem(tm_v6_b1_2cta<false>, b1_2c::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_b1_2cta<false><<<grid_2c_64, b1_2c::NTHR, b1_2c::SMEM, stream>>>(L, Ls, T, Ts, nchunks_64, eps_in, eps_out, fdL, tri_buf, z_in, dy, w.wo, w.wgo, w.gi, w.bi, w.go, w.bo_ln, w.bo_bias, w.bgo_bias, mask_u8, nullptr, nullptr, dt_ws, dxg_ws); }
    } else {
      if (has_drop) { if (ensure_smem(tm_v6_b1_4wg<true>, b1_4wg::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_b1_4wg<true><<<grid_1c_128, b1_4wg::NTHR, b1_4wg::SMEM, stream>>>(L, Ls, T, Ts, nchunks_128, eps_in, eps_out, fdL, tri_buf, z_in, dy, w.wo, w.wgo, w.gi, w.bi, w.go, w.bo_ln, w.bo_bias, w.bgo_bias, mask_u8, keep_u8, keep_rate_ptr, dt_ws, dxg_ws); }
      else          { if (ensure_smem(tm_v6_b1_4wg<false>, b1_4wg::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_b1_4wg<false><<<grid_1c_128, b1_4wg::NTHR, b1_4wg::SMEM, stream>>>(L, Ls, T, Ts, nchunks_128, eps_in, eps_out, fdL, tri_buf, z_in, dy, w.wo, w.wgo, w.gi, w.bi, w.go, w.bo_ln, w.bo_bias, w.bgo_bias, mask_u8, nullptr, nullptr, dt_ws, dxg_ws); }
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 2. B2 v6 contraction
  if (stage_mask & 2) {
    const bf* A = planes_buf;
    const bf* B = planes_buf + 128ULL * ts64;
    if (use_cr192) {
      CUtensorMap mdt{}, ma{}, mb{}, mdl{}, mdr{};
      if (!make_map<3>(&mdt, dt_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v6b_192_dt") ||
          !make_map<3>(&ma, A, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v6b_192_a") ||
          !make_map<3>(&mb, B, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v6b_192_b") ||
          !make_map<3>(&mdl, dl_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v6b_192_dl") ||
          !make_map<3>(&mdr, dr_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v6b_192_dr"))
        return TC2_ERR_INVALID_ARG;
      if (outgoing) {
        if (aligned_192) { if (ensure_smem(tm_v6_ctr192<0,1,true,true,1,1,true>, cr192v6::SMEM_BWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr192<0,1,true,true,1,1,true><<<128, cr192v6::NTHR, cr192v6::SMEM_BWD, stream>>>(L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dl_ws, dr_ws); }
        else             { if (ensure_smem(tm_v6_ctr192<0,1,true,true,1,1,false>, cr192v6::SMEM_BWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr192<0,1,true,true,1,1,false><<<128, cr192v6::NTHR, cr192v6::SMEM_BWD, stream>>>(L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dl_ws, dr_ws); }
      } else {
        if (aligned_192) { if (ensure_smem(tm_v6_ctr192<0,0,true,false,0,1,true>, cr192v6::SMEM_BWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr192<0,0,true,false,0,1,true><<<128, cr192v6::NTHR, cr192v6::SMEM_BWD, stream>>>(L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dl_ws, dr_ws); }
        else             { if (ensure_smem(tm_v6_ctr192<0,0,true,false,0,1,false>, cr192v6::SMEM_BWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr192<0,0,true,false,0,1,false><<<128, cr192v6::NTHR, cr192v6::SMEM_BWD, stream>>>(L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dl_ws, dr_ws); }
      }
    } else if (use_cr208) {
      PlaneMaps208 mp0{}, mp1{}, mp2{};
      CUtensorMap mdl{}, mdr{};
      if (!make_plane_maps_208(&mp0, dt_ws, l64, ls64, ts64, "v6b_208_dt") ||
          !make_plane_maps_208(&mp1, B, l64, ls64, ts64, "v6b_208_b") ||
          !make_plane_maps_208(&mp2, A, l64, ls64, ts64, "v6b_208_a") ||
          !make_map<3>(&mdl, dl_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v6b_208_dl") ||
          !make_map<3>(&mdr, dr_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v6b_208_dr"))
        return TC2_ERR_INVALID_ARG;
      const bool n8 = (L <= 200);
      if (outgoing) {
        if (n8) { if (ensure_smem(tm_v6_ctr208<0,1,true,true,1,1,true>, cr208v6::SMEM_BWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr208<0,1,true,true,1,1,true><<<128, cr208v6::NTHR, cr208v6::SMEM_BWD, stream>>>(L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws); }
        else    { if (ensure_smem(tm_v6_ctr208<0,1,true,true,1,1,false>, cr208v6::SMEM_BWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr208<0,1,true,true,1,1,false><<<128, cr208v6::NTHR, cr208v6::SMEM_BWD, stream>>>(L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws); }
      } else {
        if (n8) { if (ensure_smem(tm_v6_ctr208<0,0,true,false,0,1,true>, cr208v6::SMEM_BWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr208<0,0,true,false,0,1,true><<<128, cr208v6::NTHR, cr208v6::SMEM_BWD, stream>>>(L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws); }
        else    { if (ensure_smem(tm_v6_ctr208<0,0,true,false,0,1,false>, cr208v6::SMEM_BWD, stream) != cudaSuccess) return TC2_ERR_CUDA; tm_v6_ctr208<0,0,true,false,0,1,false><<<128, cr208v6::NTHR, cr208v6::SMEM_BWD, stream>>>(L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws); }
      }
    } else {
      const int mt = (L + ct128::BM - 1) / ct128::BM;
      const int nt = (L + ct128::BN - 1) / ct128::BN;
      const int ntiles = 128 * mt * nt;
      const int grid_ct = std::min(ntiles, sms * 2);
      if (outgoing) {
        if (aligned_128) {
          if (ensure_smem(tm_v6_contract128<0,1,true,true>, ct128::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
          if (ensure_smem(tm_v6_contract128<1,1,true,true>, ct128::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
          tm_v6_contract128<0,1,true,true><<<grid_ct, ct128::NTHR, ct128::SMEM, stream>>>(L, Ls, Ts, mt, nt, ntiles, dt_ws, B, mask_u8, dl_ws);
          if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
          tm_v6_contract128<1,1,true,true><<<grid_ct, ct128::NTHR, ct128::SMEM, stream>>>(L, Ls, Ts, mt, nt, ntiles, dt_ws, A, mask_u8, dr_ws);
        } else {
          if (ensure_smem(tm_v6_contract128<0,1,true,false>, ct128::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
          if (ensure_smem(tm_v6_contract128<1,1,true,false>, ct128::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
          tm_v6_contract128<0,1,true,false><<<grid_ct, ct128::NTHR, ct128::SMEM, stream>>>(L, Ls, Ts, mt, nt, ntiles, dt_ws, B, mask_u8, dl_ws);
          if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
          tm_v6_contract128<1,1,true,false><<<grid_ct, ct128::NTHR, ct128::SMEM, stream>>>(L, Ls, Ts, mt, nt, ntiles, dt_ws, A, mask_u8, dr_ws);
        }
      } else {
        if (aligned_128) {
          if (ensure_smem(tm_v6_contract128<0,0,true,true>, ct128::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
          if (ensure_smem(tm_v6_contract128<0,1,true,true>, ct128::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
          tm_v6_contract128<0,0,true,true><<<grid_ct, ct128::NTHR, ct128::SMEM, stream>>>(L, Ls, Ts, mt, nt, ntiles, B, dt_ws, mask_u8, dl_ws);
          if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
          tm_v6_contract128<0,1,true,true><<<grid_ct, ct128::NTHR, ct128::SMEM, stream>>>(L, Ls, Ts, mt, nt, ntiles, A, dt_ws, mask_u8, dr_ws);
        } else {
          if (ensure_smem(tm_v6_contract128<0,0,true,false>, ct128::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
          if (ensure_smem(tm_v6_contract128<0,1,true,false>, ct128::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
          tm_v6_contract128<0,0,true,false><<<grid_ct, ct128::NTHR, ct128::SMEM, stream>>>(L, Ls, Ts, mt, nt, ntiles, B, dt_ws, mask_u8, dl_ws);
          if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
          tm_v6_contract128<0,1,true,false><<<grid_ct, ct128::NTHR, ct128::SMEM, stream>>>(L, Ls, Ts, mt, nt, ntiles, A, dt_ws, mask_u8, dr_ws);
        }
      }
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 3. B7 (algebraic B7_alg 4-CTA/SM default ON; clean BC2_CUDA_TM_B7_ALG=0 fallback)
  if (stage_mask & 4) {
    cudaError_t e = cudaSuccess;
    if (env_tm_b7_alg_enabled()) {
      const int Ts_i = static_cast<int>(Ts);
      const int nc64 = (Ts_i + 63) / 64;
      const FastDiv fdLs = FastDiv::make(Ls);
      auto launch_b7a = [&](auto kfn) -> cudaError_t {
        const int ncta = std::max(1, std::min(max_active_blocks_v6(kfn, b7alg_v6::NTHR, b7alg_v6::SMEM), nc64));
        cudaError_t se = ensure_smem(kfn, b7alg_v6::SMEM, stream);
        if (se != cudaSuccess) return se;
        kfn<<<ncta, b7alg_v6::NTHR, b7alg_v6::SMEM, stream>>>(
            L, Ls, Ts_i, nc64, eps_in, fdLs, z_in, dxg_ws, planes_buf, dl_ws, dr_ws, dy,
            mask_u8, w.w1, w.gi, w.bi, w.bg_bias, dx_out);
        return cudaGetLastError();
      };
      e = add_res
          ? (preserve_fp32_res
              ? (add_dz ? launch_b7a(tm_v6_b7alg_bm64_1wg<true,  true,  true>)  : launch_b7a(tm_v6_b7alg_bm64_1wg<true,  false, true>))
              : (add_dz ? launch_b7a(tm_v6_b7alg_bm64_1wg<true,  true,  false>) : launch_b7a(tm_v6_b7alg_bm64_1wg<true,  false, false>)))
          : (add_dz ? launch_b7a(tm_v6_b7alg_bm64_1wg<false, true,  false>) : launch_b7a(tm_v6_b7alg_bm64_1wg<false, false, false>));
    } else {
      auto launch_b7 = [&](auto kfn, int smem, int grid, int nthr) -> cudaError_t {
        cudaError_t se = ensure_smem(kfn, smem, stream);
        if (se != cudaSuccess) return se;
        kfn<<<grid, nthr, smem, stream>>>(
            L, Ls, T, Ts, nchunks_64, eps_in, fdL, w.w1, z_in, dxg_ws, dl_ws, dr_ws, dy,
            mask_u8, w.gi, w.bi, w.bg_bias, w.bp_bias, dx_out);
        return cudaGetLastError();
      };
      if (b7_mode == 0) {
        if (preserve_fp32_res)
          e = add_res ? (add_dz ? launch_b7(tm_v6_b7_wres<true, true, true>, b7_wres::SMEM, grid_1c_128, b7_wres::NTHR) : launch_b7(tm_v6_b7_wres<true, false, true>, b7_wres::SMEM, grid_1c_128, b7_wres::NTHR))
                      : (add_dz ? launch_b7(tm_v6_b7_wres<false, true, true>, b7_wres::SMEM, grid_1c_128, b7_wres::NTHR) : launch_b7(tm_v6_b7_wres<false, false, true>, b7_wres::SMEM, grid_1c_128, b7_wres::NTHR));
        else
          e = add_res ? (add_dz ? launch_b7(tm_v6_b7_wres<true, true, false>, b7_wres::SMEM, grid_1c_128, b7_wres::NTHR) : launch_b7(tm_v6_b7_wres<true, false, false>, b7_wres::SMEM, grid_1c_128, b7_wres::NTHR))
                      : (add_dz ? launch_b7(tm_v6_b7_wres<false, true, false>, b7_wres::SMEM, grid_1c_128, b7_wres::NTHR) : launch_b7(tm_v6_b7_wres<false, false, false>, b7_wres::SMEM, grid_1c_128, b7_wres::NTHR));
      } else {
        if (preserve_fp32_res)
          e = add_res ? (add_dz ? launch_b7(tm_v6_b7_2cta<true, true, true>, b7_2c::SMEM, grid_2c_64, b7_2c::NTHR) : launch_b7(tm_v6_b7_2cta<true, false, true>, b7_2c::SMEM, grid_2c_64, b7_2c::NTHR))
                      : (add_dz ? launch_b7(tm_v6_b7_2cta<false, true, true>, b7_2c::SMEM, grid_2c_64, b7_2c::NTHR) : launch_b7(tm_v6_b7_2cta<false, false, true>, b7_2c::SMEM, grid_2c_64, b7_2c::NTHR));
        else
          e = add_res ? (add_dz ? launch_b7(tm_v6_b7_2cta<true, true, false>, b7_2c::SMEM, grid_2c_64, b7_2c::NTHR) : launch_b7(tm_v6_b7_2cta<true, false, false>, b7_2c::SMEM, grid_2c_64, b7_2c::NTHR))
                      : (add_dz ? launch_b7(tm_v6_b7_2cta<false, true, false>, b7_2c::SMEM, grid_2c_64, b7_2c::NTHR) : launch_b7(tm_v6_b7_2cta<false, false, false>, b7_2c::SMEM, grid_2c_64, b7_2c::NTHR));
      }
    }
    if (e != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

}  // namespace
}  // namespace tc2_tm_v6_sm90

extern "C" TC2_EXPORT Tc2Status tc2_trunk_sm90a_tm_v6_warmup(int dev) {
  return (tc2_tm_v6_sm90::warmup_v6_impl(dev) == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

extern "C" TC2_EXPORT Tc2Status tc2_trunk_sm90a_tm_v6_fwd(const Tc2TriMulFwdArgs* args) {
  using namespace tc2_tm_v6_sm90;
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->ctx->arch_id != TC2_ARCH_SM90A) return TC2_ERR_UNSUPPORTED_ARCH;
  if (args->ln_stats_out.valid != 0 || args->dims->C_z != C) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L < 128 || L > 512 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  const uint64_t l64 = static_cast<uint64_t>(L), T = l64 * l64;
  if (!pair_view_ok(args->z_in, T) || !pair_view_ok(args->z_out, T)) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr && !is_aligned(args->keep_rate_ptr, alignof(float))) return TC2_ERR_INVALID_ARG;
  const uint8_t* mask_u8 = nullptr;
  if (!extract_seq_mask(args->masks, static_cast<uint32_t>(L), &mask_u8)) return TC2_ERR_INVALID_ARG;
  const int outgoing = args->outgoing ? 1 : 0, dir = outgoing ? 0 : 1;
  TmV6Weights w{}; uint64_t total_slab_bytes = 0; uint32_t w_blk_idx = 0;
  if (!unpack_weights(args->ctx, args->dims, args->weights, outgoing, &w, &total_slab_bytes, &w_blk_idx)) return TC2_ERR_INVALID_ARG;

  const int Ls_pad64 = round_up_64(L), Ls_pad16 = round_up_16(L);
  const uint64_t tri_bytes_min = T * C * 2ULL, pl_bytes_min = 2ULL * tri_bytes_min;
  const uint64_t tri_bytes_pad16 = l64 * Ls_pad16 * C * 2ULL, pl_bytes_pad16 = 2ULL * tri_bytes_pad16;
  const uint64_t tri_bytes_pad64 = l64 * Ls_pad64 * C * 2ULL, pl_bytes_pad64 = 2ULL * tri_bytes_pad64;
  bool effective_save = (args->save_for_bwd != 0);
  int Ls = L; uint64_t pl_span = pl_bytes_min, tri_span = tri_bytes_min, xn_span = 0ULL;
  bf *planes = nullptr, *tri = nullptr; const bf* xn_ro = nullptr;
  if (effective_save) {
    if (!args->tape) return TC2_ERR_INVALID_ARG;
    const Tc2TapeSlice &s_pl = args->tape->tm_planes[dir], &s_tri = args->tape->tm_tri[dir], &s_ps = args->tape->tm_ps[dir];
    if (args->tape->save_mask == TC2_SAVE_MASK_TIER_1_ENTRY) {
      if (s_pl.bytes != 0 || s_tri.bytes != 0 || s_ps.bytes != 0) return TC2_ERR_INVALID_ARG;
      effective_save = false;
    } else {
      const uint32_t req = TC2_SAVE_TRIMUL_TRI | TC2_SAVE_TM_PROJ_GATE | TC2_SAVE_TM_PLANES;
      if ((args->tape->save_mask & req) != req) return TC2_ERR_INVALID_ARG;
      if (args->tape->tm_gs[dir].bytes != 0ULL || args->tape->tm_st_in[dir].bytes != 0ULL || args->tape->tm_st_out[dir].bytes != 0ULL) return TC2_ERR_INVALID_ARG;
      const uint32_t tm_l_pad = args->tape->tm_l_pad;
      if (tm_l_pad != static_cast<uint32_t>(L) && tm_l_pad != static_cast<uint32_t>(Ls_pad16) && tm_l_pad != static_cast<uint32_t>(Ls_pad64)) return TC2_ERR_INVALID_ARG;
      if (!validate_block_tape(args->ctx, args->dims, args->tape, w_blk_idx)) return TC2_ERR_INVALID_ARG;
      const uint64_t tm_T_abi = static_cast<uint64_t>(tm_l_pad) * tm_l_pad;
      const uint64_t need_tri_abi = tm_T_abi * C * 2ULL, need_pl_abi = 2ULL * need_tri_abi;
      if (!slice_in_bounds(args->ctx, s_pl, need_pl_abi) || !slice_in_bounds(args->ctx, s_tri, need_tri_abi) || !slice_in_bounds(args->ctx, s_ps, need_tri_abi)) return TC2_ERR_INVALID_ARG;
      uint8_t* tb = static_cast<uint8_t*>(args->ctx->tape_base);
      Ls = static_cast<int>(tm_l_pad);
      planes = reinterpret_cast<bf*>(tb + s_pl.offset); tri = reinterpret_cast<bf*>(tb + s_tri.offset);
      xn_ro = reinterpret_cast<const bf*>(tb + s_ps.offset);
      pl_span = s_pl.bytes; tri_span = s_tri.bytes; xn_span = s_ps.bytes;
    }
  }
  if (!effective_save) {
    if (!args->ctx->scratch_ptr) return TC2_ERR_OOM;
    if (!is_aligned(args->ctx->scratch_ptr, TC2_CACHE_ALIGN)) return TC2_ERR_INVALID_ARG;
    Bump scratch{static_cast<uint8_t*>(args->ctx->scratch_ptr), 0, args->ctx->scratch_bytes};
    if (L <= 208 && Ls_pad16 > L && scratch.cap >= align_up_256(pl_bytes_pad16) + align_up_256(tri_bytes_pad16)) {
      Ls = Ls_pad16; pl_span = pl_bytes_pad16; tri_span = tri_bytes_pad16;
    } else if (Ls_pad64 > L && scratch.cap >= align_up_256(pl_bytes_pad64) + align_up_256(tri_bytes_pad64)) {
      Ls = Ls_pad64; pl_span = pl_bytes_pad64; tri_span = tri_bytes_pad64;
    } else { Ls = L; pl_span = pl_bytes_min; tri_span = tri_bytes_min; }
    planes = static_cast<bf*>(scratch.alloc(pl_span)); tri = static_cast<bf*>(scratch.alloc(tri_span));
  }
  if (!planes || !tri) return TC2_ERR_OOM;
  const LiveRange ranges[] = {
      {args->z_in.ptr, tri_bytes_min, false}, {args->z_out.ptr, tri_bytes_min, true},
      {planes, pl_span, true}, {tri, tri_span, true}, {xn_ro, xn_span, false},
      {args->ctx->weight_slab_base, total_slab_bytes, false},
      {mask_u8, mask_u8 ? l64 : 0ULL, false},
      {args->keep_u8, args->keep_u8 ? (l64 * C) : 0ULL, false},
      {args->keep_rate_ptr, args->keep_rate_ptr ? sizeof(float) : 0ULL, false},
  };
  if (!validate_live_ranges(ranges, static_cast<int>(sizeof(ranges) / sizeof(ranges[0])))) return TC2_ERR_INVALID_ARG;
  return launch_fwd_raw(
      L, Ls, args->eps_in, args->eps_out, outgoing, args->add_residual != 0, effective_save,
      static_cast<const bf*>(args->z_in.ptr), mask_u8, w, args->keep_u8, args->keep_rate_ptr,
      planes, tri, static_cast<bf*>(args->z_out.ptr), 7, kDefaultVariant, static_cast<cudaStream_t>(args->ctx->stream));
}

extern "C" TC2_EXPORT Tc2Status tc2_trunk_sm90a_tm_v6_bwd(const Tc2TriMulBwdArgs* args) {
  using namespace tc2_tm_v6_sm90;
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape) return TC2_ERR_INVALID_ARG;
  if (args->ctx->arch_id != TC2_ARCH_SM90A || args->dims->C_z != C) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L < 128 || L > 512 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  const uint64_t l64 = static_cast<uint64_t>(L), T = l64 * l64;
  if (!pair_view_ok(args->z_in, T) || !pair_view_ok(args->dz_out, T) || !pair_view_ok(args->dz_in, T)) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr && !is_aligned(args->keep_rate_ptr, alignof(float))) return TC2_ERR_INVALID_ARG;
  const uint8_t* mask_u8 = nullptr;
  if (!extract_seq_mask(args->masks, static_cast<uint32_t>(L), &mask_u8)) return TC2_ERR_INVALID_ARG;
  const int outgoing = args->outgoing ? 1 : 0, dir = outgoing ? 0 : 1;
  TmV6Weights w{}; uint64_t total_slab_bytes = 0; uint32_t w_blk_idx = 0;
  if (!unpack_weights(args->ctx, args->dims, args->weights, outgoing, &w, &total_slab_bytes, &w_blk_idx)) return TC2_ERR_INVALID_ARG;
  const uint32_t req = TC2_SAVE_TRIMUL_TRI | TC2_SAVE_TM_PROJ_GATE | TC2_SAVE_TM_PLANES;
  if ((args->tape->save_mask & req) != req) return TC2_ERR_INVALID_ARG;
  if (args->tape->tm_gs[dir].bytes != 0ULL || args->tape->tm_st_in[dir].bytes != 0ULL || args->tape->tm_st_out[dir].bytes != 0ULL) return TC2_ERR_INVALID_ARG;
  const int Ls_pad16 = round_up_16(L), Ls_pad64 = round_up_64(L);
  const uint32_t tm_l_pad = args->tape->tm_l_pad;
  if (tm_l_pad != static_cast<uint32_t>(L) && tm_l_pad != static_cast<uint32_t>(Ls_pad16) && tm_l_pad != static_cast<uint32_t>(Ls_pad64)) return TC2_ERR_INVALID_ARG;
  if (!validate_block_tape(args->ctx, args->dims, args->tape, w_blk_idx)) return TC2_ERR_INVALID_ARG;
  const int Ls = static_cast<int>(tm_l_pad);
  const uint64_t tri_bytes_min = T * C * 2ULL, tri_bytes_pad = l64 * static_cast<uint64_t>(Ls) * C * 2ULL;
  const uint64_t tm_T_abi = static_cast<uint64_t>(tm_l_pad) * tm_l_pad;
  const uint64_t need_tri_abi = tm_T_abi * C * 2ULL, need_pl_abi = 2ULL * need_tri_abi;
  const Tc2TapeSlice &s_pl = args->tape->tm_planes[dir], &s_tri = args->tape->tm_tri[dir], &s_ps = args->tape->tm_ps[dir];
  if (!slice_in_bounds(args->ctx, s_pl, need_pl_abi) || !slice_in_bounds(args->ctx, s_tri, need_tri_abi) || !slice_in_bounds(args->ctx, s_ps, need_tri_abi)) return TC2_ERR_INVALID_ARG;
  uint8_t* tb = static_cast<uint8_t*>(args->ctx->tape_base);
  const uint64_t ws_pad = (Ls > L) ? tri_bytes_pad : tri_bytes_min;
  if (!args->ctx->scratch_ptr) return TC2_ERR_OOM;
  if (!is_aligned(args->ctx->scratch_ptr, TC2_CACHE_ALIGN)) return TC2_ERR_INVALID_ARG;
  if (args->ctx->scratch_bytes < (align_up_256(tri_bytes_min) + 3ULL * align_up_256(ws_pad))) return TC2_ERR_OOM;
  const bf* planes = reinterpret_cast<const bf*>(tb + s_pl.offset);
  const bf* tri = reinterpret_cast<const bf*>(tb + s_tri.offset);
  const bf* xn = reinterpret_cast<const bf*>(tb + s_ps.offset);
  Bump scratch{static_cast<uint8_t*>(args->ctx->scratch_ptr), 0, args->ctx->scratch_bytes};
  bf* dxg_ws = static_cast<bf*>(scratch.alloc(tri_bytes_min));
  bf* dt_ws = static_cast<bf*>(scratch.alloc(ws_pad));
  bf* dl_ws = static_cast<bf*>(scratch.alloc(ws_pad));
  bf* dr_ws = static_cast<bf*>(scratch.alloc(ws_pad));
  if (!dxg_ws || !dt_ws || !dl_ws || !dr_ws) return TC2_ERR_OOM;
  const LiveRange ranges[] = {
      {args->z_in.ptr, tri_bytes_min, false}, {args->dz_out.ptr, tri_bytes_min, false}, {args->dz_in.ptr, tri_bytes_min, true},
      {planes, s_pl.bytes, false}, {tri, s_tri.bytes, false}, {xn, s_ps.bytes, false},
      {dxg_ws, tri_bytes_min, true}, {dt_ws, ws_pad, true}, {dl_ws, ws_pad, true}, {dr_ws, ws_pad, true},
      {args->ctx->weight_slab_base, total_slab_bytes, false},
      {mask_u8, mask_u8 ? l64 : 0ULL, false},
      {args->keep_u8, args->keep_u8 ? (l64 * C) : 0ULL, false},
      {args->keep_rate_ptr, args->keep_rate_ptr ? sizeof(float) : 0ULL, false},
  };
  if (!validate_live_ranges(ranges, static_cast<int>(sizeof(ranges) / sizeof(ranges[0])))) return TC2_ERR_INVALID_ARG;
  return launch_bwd_raw(
      L, Ls, args->eps_in, args->eps_out, outgoing, args->add_residual != 0,
      args->cotangent.add_dz != 0, args->cotangent.preserve_fp32_res_round != 0,
      static_cast<const bf*>(args->z_in.ptr), static_cast<const bf*>(args->dz_out.ptr), mask_u8, w,
      args->keep_u8, args->keep_rate_ptr, planes, tri, dxg_ws, dt_ws, dl_ws, dr_ws,
      static_cast<bf*>(args->dz_in.ptr), 7, kDefaultVariant, static_cast<cudaStream_t>(args->ctx->stream));
}

#ifdef TC2_SM90A_TM_V6_TEST_API
#define TC2_V6_TEST_EXPORT __attribute__((visibility("default")))
extern "C" TC2_V6_TEST_EXPORT int tc2_v6_test_warmup() {
  return static_cast<int>(tc2_tm_v6_sm90::warmup_v6_impl(-1));
}
extern "C" TC2_V6_TEST_EXPORT int tc2_v6_test_tm_fwd(
    int L, int Ls, float eps_in, float eps_out, int outgoing, int add_res, int save_for_bwd,
    const void* z, const uint8_t* mask_u8,
    const void* w1, const void* wt5, const void* wo, const void* wgo,
    const float* bg_bias, const float* bp_bias, const float* bo_bias, const float* bgo_bias,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    void* planes_buf, void* tri_buf, void* out,
    int stage_mask, int variant, void* stream) {
  tc2_tm_v6_sm90::TmV6Weights w{
      static_cast<const tc2_tm_v6_sm90::bf*>(w1), static_cast<const tc2_tm_v6_sm90::bf*>(wt5),
      static_cast<const tc2_tm_v6_sm90::bf*>(wo), static_cast<const tc2_tm_v6_sm90::bf*>(wgo),
      bg_bias, bp_bias, bo_bias, bgo_bias, gi, bi, go, bo_ln};
  return static_cast<int>(tc2_tm_v6_sm90::launch_fwd_raw(
      L, Ls, eps_in, eps_out, outgoing, add_res != 0, save_for_bwd != 0,
      static_cast<const tc2_tm_v6_sm90::bf*>(z), mask_u8, w, keep_u8, keep_rate_ptr,
      static_cast<tc2_tm_v6_sm90::bf*>(planes_buf), static_cast<tc2_tm_v6_sm90::bf*>(tri_buf),
      static_cast<tc2_tm_v6_sm90::bf*>(out), stage_mask, variant, static_cast<cudaStream_t>(stream)));
}
extern "C" TC2_V6_TEST_EXPORT int tc2_v6_test_tm_bwd(
    int L, int Ls, float eps_in, float eps_out, int outgoing, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dy, const uint8_t* mask_u8,
    const void* w1, const void* wt5, const void* wo, const void* wgo,
    const float* bg_bias, const float* bp_bias, const float* bo_bias, const float* bgo_bias,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const void* planes_buf, const void* tri_buf,
    void* dxg_ws, void* dt_ws, void* dl_ws, void* dr_ws,
    void* dx_out, int stage_mask, int variant, void* stream) {
  tc2_tm_v6_sm90::TmV6Weights w{
      static_cast<const tc2_tm_v6_sm90::bf*>(w1), static_cast<const tc2_tm_v6_sm90::bf*>(wt5),
      static_cast<const tc2_tm_v6_sm90::bf*>(wo), static_cast<const tc2_tm_v6_sm90::bf*>(wgo),
      bg_bias, bp_bias, bo_bias, bgo_bias, gi, bi, go, bo_ln};
  return static_cast<int>(tc2_tm_v6_sm90::launch_bwd_raw(
      L, Ls, eps_in, eps_out, outgoing, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
      static_cast<const tc2_tm_v6_sm90::bf*>(z_in), static_cast<const tc2_tm_v6_sm90::bf*>(dy),
      mask_u8, w, keep_u8, keep_rate_ptr,
      static_cast<const tc2_tm_v6_sm90::bf*>(planes_buf), static_cast<const tc2_tm_v6_sm90::bf*>(tri_buf),
      static_cast<tc2_tm_v6_sm90::bf*>(dxg_ws), static_cast<tc2_tm_v6_sm90::bf*>(dt_ws),
      static_cast<tc2_tm_v6_sm90::bf*>(dl_ws), static_cast<tc2_tm_v6_sm90::bf*>(dr_ws),
      static_cast<tc2_tm_v6_sm90::bf*>(dx_out), stage_mask, variant, static_cast<cudaStream_t>(stream)));
}
#endif
