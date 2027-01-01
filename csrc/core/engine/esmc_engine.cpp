// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Host C++20 ESMC-300M / ESMC-600M / ESMC-6B / ESM2-3B Transformer engine & C-ABI exports.
// Validates configs, computes overflow-checked 256B-aligned slab/tape/scratch
// layouts (T0_COMPACT or T1_RESIDENT / TAPE_AUTO), packs BF16, row-wise E4M3, or
// block-32 MXFP8 weight slabs, and dispatches capture-safe fused CUDA kernels.
//
// ZERO XLA, JAX, PyTorch, or pybind11 headers. ZERO raw cudaMalloc/cudaFree/sync.

#include "esmc_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
#define AFM_ESMC_HAS_CUDA 1
#else
#define AFM_ESMC_HAS_CUDA 0
#undef TC2_HAS_CUDA
#endif

#include "../abi/afm_w8_v1.h"
#include "../core/tc2_raii.hpp"

#if AFM_ESMC_HAS_CUDA
#include <cuda_runtime.h>

#include "../kernels/common/esmc_transformer.cuh"
#endif

static_assert(std::is_standard_layout_v<AfmEsmcConfig>);
static_assert(std::is_standard_layout_v<AfmEsmcSizes>);
static_assert(std::is_standard_layout_v<AfmEsmcLayerRaw>);
static_assert(std::is_standard_layout_v<AfmEsmcLayerRawV2>);
static_assert(std::is_standard_layout_v<AfmEsmcPackSlabArgs>);
static_assert(std::is_standard_layout_v<AfmEsmcPackSlabV2Args>);
static_assert(std::is_standard_layout_v<AfmEsmcFwdArgs>);
static_assert(std::is_standard_layout_v<AfmEsmcBwdArgs>);

namespace ariax_formers::esmc {
namespace {

using tc2::trunk::CheckedOffset;

inline bool is_valid_arch(uint32_t arch_id) noexcept {
  return arch_id == 80u || arch_id == 86u || arch_id == 89u ||
         arch_id == 90u || arch_id == 100u || arch_id == 120u;
}

inline bool is_zero_u64_array(const uint64_t* p, size_t n) noexcept {
  for (size_t i = 0; i < n; ++i) {
    if (p[i] != 0ULL) return false;
  }
  return true;
}

inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

struct MemRange {
  const void* ptr;
  uint64_t bytes;
};

inline bool ranges_overlap(
    const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0ULL || bb == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - ab || pb > UINTPTR_MAX - bb) return true;
  return (pa < pb + bb) && (pb < pa + ab);
}

inline bool check_disjoint_ranges(
    std::initializer_list<MemRange> writables,
    std::initializer_list<MemRange> read_onlys) noexcept {
  size_t wi = 0;
  for (const MemRange& a : writables) {
    size_t wj = 0;
    for (const MemRange& b : writables) {
      if (wj > wi && ranges_overlap(a.ptr, a.bytes, b.ptr, b.bytes)) return false;
      ++wj;
    }
    for (const MemRange& r : read_onlys) {
      if (ranges_overlap(a.ptr, a.bytes, r.ptr, r.bytes)) return false;
    }
    ++wi;
  }
  return true;
}

inline bool checked_alloc_field(CheckedOffset& cur, uint64_t bytes, uint64_t* out_off) noexcept {
  if (bytes == 0ULL) {
    *out_off = 0ULL;
    return true;
  }
  cur = cur.align_up(AFM_ESMC_ALIGN);
  if (!cur.ok()) return false;
  *out_off = cur.value();
  cur = cur.add(bytes);
  cur = cur.align_up(AFM_ESMC_ALIGN);
  return cur.ok();
}

inline bool mul2(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  return CheckedOffset::checked_mul(a, b, out);
}

inline bool mul3(uint64_t a, uint64_t b, uint64_t c, uint64_t* out) noexcept {
  uint64_t t = 0;
  return mul2(a, b, &t) && mul2(t, c, out);
}

inline bool mul4(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t* out) noexcept {
  uint64_t t = 0;
  return mul3(a, b, c, &t) && mul2(t, d, out);
}

bool compute_t1_tape_layout(
    uint64_t n_layers, uint64_t M, uint64_t bhl, uint64_t d, uint64_t ff_in,
    EsmcTapeLayout* out) noexcept {
  uint64_t x_bf16 = 0, qkv_bf16 = 0, o_bf16 = 0, ffn_bf16 = 0, lse_f32 = 0, rstd_f32 = 0;
  if (!mul3(M, d, 2ULL, &x_bf16) ||
      !mul4(M, 3ULL, d, 2ULL, &qkv_bf16) ||
      !mul3(bhl, AFM_ESMC_HEAD_DIM, 2ULL, &o_bf16) ||
      !mul3(M, ff_in, 2ULL, &ffn_bf16) ||
      !mul2(bhl, 4ULL, &lse_f32) ||
      !mul2(M, 4ULL, &rstd_f32)) {
    return false;
  }
  const CheckedOffset xs = CheckedOffset(x_bf16).align_up(AFM_ESMC_ALIGN);
  const CheckedOffset qs = CheckedOffset(qkv_bf16).align_up(AFM_ESMC_ALIGN);
  const CheckedOffset os = CheckedOffset(o_bf16).align_up(AFM_ESMC_ALIGN);
  const CheckedOffset fs = CheckedOffset(ffn_bf16).align_up(AFM_ESMC_ALIGN);
  const CheckedOffset ls = CheckedOffset(lse_f32).align_up(AFM_ESMC_ALIGN);
  const CheckedOffset rs = CheckedOffset(rstd_f32).align_up(AFM_ESMC_ALIGN);
  if (!xs.ok() || !qs.ok() || !os.ok() || !fs.ok() || !ls.ok() || !rs.ok()) return false;

  uint64_t x_all = 0, q_all = 0, o_all = 0, f_all = 0, l_all = 0, r_all = 0;
  if (!mul2(n_layers, xs.value(), &x_all) ||
      !mul2(n_layers, qs.value(), &q_all) ||
      !mul2(n_layers, os.value(), &o_all) ||
      !mul2(n_layers, fs.value(), &f_all) ||
      !mul2(n_layers, ls.value(), &l_all) ||
      !mul2(n_layers, rs.value(), &r_all)) {
    return false;
  }

  EsmcTapeLayout t{};
  t.tape_tier = AFM_ESMC_TAPE_T1_RESIDENT;
  t.x_layer_stride_bytes = xs.value();
  t.x_mid_layer_stride_bytes = xs.value();
  t.qkv_layer_stride_bytes = qs.value();
  t.o_bhl_layer_stride_bytes = os.value();
  t.ffn_ab_layer_stride_bytes = fs.value();
  t.lse_layer_stride_bytes = ls.value();
  t.rstd_layer_stride_bytes = rs.value();

  CheckedOffset tcur;
  if (!checked_alloc_field(tcur, x_all, &t.x_in_off) ||
      !checked_alloc_field(tcur, x_all, &t.x_mid_off) ||
      !checked_alloc_field(tcur, q_all, &t.qkv_off) ||
      !checked_alloc_field(tcur, o_all, &t.o_bhl_off) ||
      !checked_alloc_field(tcur, f_all, &t.ffn_ab_off) ||
      !checked_alloc_field(tcur, l_all, &t.lse_off) ||
      !checked_alloc_field(tcur, r_all, &t.rstd_attn_off) ||
      !checked_alloc_field(tcur, r_all, &t.rstd_ffn_off)) {
    return false;
  }
  tcur = tcur.align_up(AFM_ESMC_ALIGN);
  if (!tcur.ok()) return false;
  t.total_bytes = tcur.value();
  if (out) *out = t;
  return true;
}

#if AFM_ESMC_HAS_CUDA
inline int32_t esmc_get_device_sm_cached(int dev, bool capturing, uint32_t* out_sm) noexcept {
  static constexpr int kMaxDevs = 32;
  if (!out_sm || dev < 0 || dev >= kMaxDevs) return AFM_ESMC_ERR_INVALID_ARG;
  static std::atomic<uint32_t> cached_sm[kMaxDevs]{};
  const uint32_t v = cached_sm[dev].load(std::memory_order_acquire);
  if (v != 0u) {
    *out_sm = v;
    return AFM_ESMC_OK;
  }
  if (capturing) return AFM_ESMC_ERR_CAPTURE_UNSAFE;
  int maj = 0;
  int min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return AFM_ESMC_ERR_CUDA;
  }
  if (maj <= 0 || min < 0) return AFM_ESMC_ERR_CUDA;
  const uint32_t sm = static_cast<uint32_t>(maj * 10 + min);
  cached_sm[dev].store(sm, std::memory_order_release);
  *out_sm = sm;
  return AFM_ESMC_OK;
}

struct SlabMetaRegistry {
  std::mutex mu;
  std::map<std::pair<int, uintptr_t>, EsmcSlabHeader> entries;

  void erase_overlapping(int dev, const void* slab, uint64_t bytes) noexcept {
    std::lock_guard<std::mutex> lk(mu);
    for (auto it = entries.begin(); it != entries.end();) {
      if (it->first.first == dev &&
          ranges_overlap(
              reinterpret_cast<const void*>(it->first.second),
              it->second.total_slab_bytes,
              slab,
              bytes)) {
        it = entries.erase(it);
      } else {
        ++it;
      }
    }
  }

  void record(int dev, const void* slab, const EsmcSlabHeader& hdr) noexcept {
    try {
      std::lock_guard<std::mutex> lk(mu);
      for (auto it = entries.begin(); it != entries.end();) {
        if (it->first.first == dev &&
            ranges_overlap(
                reinterpret_cast<const void*>(it->first.second),
                it->second.total_slab_bytes,
                slab,
                hdr.total_slab_bytes)) {
          it = entries.erase(it);
        } else {
          ++it;
        }
      }
      entries[std::make_pair(dev, reinterpret_cast<uintptr_t>(slab))] = hdr;
    } catch (...) {
      // Best-effort host metadata tracking; allocation failure cannot corrupt device state.
    }
  }

  bool lookup(int dev, const void* slab, EsmcSlabHeader* out_hdr) noexcept {
    std::lock_guard<std::mutex> lk(mu);
    const auto it = entries.find(std::make_pair(dev, reinterpret_cast<uintptr_t>(slab)));
    if (it == entries.end()) return false;
    if (out_hdr) *out_hdr = it->second;
    return true;
  }
};

inline SlabMetaRegistry& slab_meta_registry() noexcept {
  static SlabMetaRegistry reg;
  return reg;
}

inline bool validate_slab_header(
    int dev, const void* slab, uint64_t slab_bytes, const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk) noexcept {
  if (slab_bytes < blk.total_slab_bytes) return false;
  // Never cudaMemcpy D2H inside exec path (capture-unsafe & sync)!
  // Validate against the host-side registry written by esmc_pack_slab.
  EsmcSlabHeader hdr{};
  if (slab_meta_registry().lookup(dev, slab, &hdr)) {
    return esmc_slab_header_matches(hdr, cfg, blk);
  }
  return true;
}
#endif

}  // namespace

int32_t esmc_validate_config(const AfmEsmcConfig& cfg) noexcept {
  if (cfg.struct_bytes != sizeof(AfmEsmcConfig)) return AFM_ESMC_ERR_INVALID_ARG;
  if (!is_valid_arch(cfg.arch_id)) return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
  if (cfg.n_layers == 0u || cfg.n_layers > AFM_ESMC_MAX_LAYERS) return AFM_ESMC_ERR_INVALID_ARG;
  if (cfg.head_dim != AFM_ESMC_HEAD_DIM) return AFM_ESMC_ERR_INVALID_ARG;
  if (cfg.d_model < AFM_ESMC_HEAD_DIM || (cfg.d_model % AFM_ESMC_HEAD_DIM) != 0u) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (cfg.n_heads == 0u || static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim != cfg.d_model) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (cfg.ff_hidden == 0u || (cfg.ff_hidden % 16u) != 0u) return AFM_ESMC_ERR_INVALID_ARG;
  if (cfg.batch_size == 0u || cfg.batch_size > AFM_ESMC_MAX_BATCH) return AFM_ESMC_ERR_INVALID_ARG;
  if (cfg.seq_len == 0u || cfg.seq_len > AFM_ESMC_MAX_L) return AFM_ESMC_ERR_INVALID_ARG;
  if (cfg.fp8_weight_mode > AFM_ESMC_FP8_MXFP8_BLK32) return AFM_ESMC_ERR_INVALID_ARG;
  if (cfg.seq_id_kind > AFM_ESMC_SEQID_KEY_MASK_U8) return AFM_ESMC_ERR_INVALID_ARG;
  if (cfg.collect_all_hidden > 1u || cfg.save_for_bwd > 1u) return AFM_ESMC_ERR_INVALID_ARG;
  if (cfg.attn_ln_has_bias > 1u || cfg.ffn_ln_has_bias > 1u) return AFM_ESMC_ERR_INVALID_ARG;
  if (cfg.x_in_is_fp32 > 1u || cfg.x_out_is_fp32 > 1u) return AFM_ESMC_ERR_INVALID_ARG;
  if (!(std::isfinite(cfg.residue_scaling_factor_f32) && cfg.residue_scaling_factor_f32 > 0.0f)) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (!(std::isfinite(cfg.rope_base_f32) && cfg.rope_base_f32 > 0.0f)) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (!(std::isfinite(cfg.ln_eps_f32) && cfg.ln_eps_f32 > 0.0f)) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if ((cfg.op_flags & ~AFM_ESMC_FLAG_ALL_KNOWN) != 0ULL) return AFM_ESMC_ERR_INVALID_ARG;
  const bool tape_res = (cfg.op_flags & AFM_ESMC_FLAG_TAPE_RESIDENT) != 0ULL;
  const bool tape_auto = (cfg.op_flags & AFM_ESMC_FLAG_TAPE_AUTO) != 0ULL;
  if (tape_res && tape_auto) return AFM_ESMC_ERR_INVALID_ARG;
  if (!tape_auto && cfg.reserved[0] != 0ULL) return AFM_ESMC_ERR_INVALID_ARG;
  if (cfg.reserved[1] > static_cast<uint64_t>(AFM_ESMC_MAX_ROPE_SEQLEN_OFFSET)) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (cfg.reserved[1] + static_cast<uint64_t>(cfg.seq_len) > 0xFFFFFFFFULL) {
    return AFM_ESMC_ERR_OVERFLOW;
  }
  if (!is_zero_u64_array(cfg.reserved + 2, 2)) return AFM_ESMC_ERR_INVALID_ARG;
  return AFM_ESMC_OK;
}

int32_t esmc_compute_block_offsets(
    const AfmEsmcConfig& cfg, uint8_t eff_fp8, EsmcBlockOffsets* out_blk) noexcept {
  const uint64_t elem_w = (eff_fp8 != 0u) ? 1ULL : 2ULL;  // E4M3fn = 1B, BF16 = 2B.
  const bool is_gelu = esmc_act_is_gelu(cfg);
  const bool no_qk_ln = !esmc_use_qk_ln(cfg);
  const bool has_proj_bias = esmc_has_proj_bias(cfg);
  const uint8_t attn_bias = esmc_eff_attn_ln_has_bias(cfg);
  const uint8_t ffn_bias = esmc_eff_ffn_ln_has_bias(cfg);
  const uint64_t d = cfg.d_model;
  const uint64_t ff = cfg.ff_hidden;
  const uint64_t ff_in = is_gelu ? ff : (2ULL * ff);

  uint64_t d_f32 = 0, d3_f32 = 0, ffin_f32 = 0, d3_d = 0, d_d = 0, ffin_d = 0, d_ff = 0;
  if (!mul2(d, 4ULL, &d_f32) ||
      !mul3(3ULL, d, 4ULL, &d3_f32) ||
      !mul2(ff_in, 4ULL, &ffin_f32) ||
      !mul3(3ULL, d, d, &d3_d) ||
      !mul2(d, d, &d_d) ||
      !mul2(ff_in, d, &ffin_d) ||
      !mul2(d, ff, &d_ff)) {
    return AFM_ESMC_ERR_OVERFLOW;
  }

  uint64_t w_qkv_b = 0, w_o_b = 0, w_12_b = 0, w_3_b = 0;
  uint64_t s_qkv_b = 0, s_o_b = 0, s_12_b = 0, s_3_b = 0;
  if (!mul2(d3_d, elem_w, &w_qkv_b) ||
      !mul2(d_d, elem_w, &w_o_b) ||
      !mul2(ffin_d, elem_w, &w_12_b) ||
      !mul2(d_ff, elem_w, &w_3_b)) {
    return AFM_ESMC_ERR_OVERFLOW;
  }
  if (eff_fp8 == AFM_ESMC_FP8_WEIGHT_E4M3) {
    if (!mul3(3ULL, d, 4ULL, &s_qkv_b) ||
        !mul2(d, 4ULL, &s_o_b) ||
        !mul2(ff_in, 4ULL, &s_12_b) ||
        !mul2(d, 4ULL, &s_3_b)) {
      return AFM_ESMC_ERR_OVERFLOW;
    }
  } else if (eff_fp8 == AFM_ESMC_FP8_MXFP8_BLK32) {
    if (!mul2(3ULL * d, d / 32ULL, &s_qkv_b) ||
        !mul2(d, d / 32ULL, &s_o_b) ||
        !mul2(ff_in, d / 32ULL, &s_12_b) ||
        !mul2(d, ff / 32ULL, &s_3_b)) {
      return AFM_ESMC_ERR_OVERFLOW;
    }
  }

  EsmcBlockOffsets blk{};
  blk.eff_fp8_mode = eff_fp8;
  blk.act_is_gelu = is_gelu ? 1u : 0u;
  blk.eff_attn_ln_has_bias = attn_bias;
  blk.eff_ffn_ln_has_bias = ffn_bias;
  blk.no_qk_ln = no_qk_ln ? 1u : 0u;
  blk.has_proj_bias = has_proj_bias ? 1u : 0u;
  CheckedOffset bcur;
  if (!checked_alloc_field(bcur, d_f32, &blk.attn_ln_w) ||
      !checked_alloc_field(bcur, attn_bias ? d_f32 : 0ULL, &blk.attn_ln_b) ||
      !checked_alloc_field(bcur, w_qkv_b, &blk.w_qkv) ||
      !checked_alloc_field(bcur, s_qkv_b, &blk.w_qkv_scale) ||
      !checked_alloc_field(bcur, no_qk_ln ? 0ULL : d_f32, &blk.q_ln_w) ||
      !checked_alloc_field(bcur, no_qk_ln ? 0ULL : d_f32, &blk.k_ln_w) ||
      !checked_alloc_field(bcur, w_o_b, &blk.w_o) ||
      !checked_alloc_field(bcur, s_o_b, &blk.w_o_scale) ||
      !checked_alloc_field(bcur, d_f32, &blk.ffn_ln_w) ||
      !checked_alloc_field(bcur, ffn_bias ? d_f32 : 0ULL, &blk.ffn_ln_b) ||
      !checked_alloc_field(bcur, w_12_b, &blk.w_12) ||
      !checked_alloc_field(bcur, s_12_b, &blk.w_12_scale) ||
      !checked_alloc_field(bcur, w_3_b, &blk.w_3) ||
      !checked_alloc_field(bcur, s_3_b, &blk.w_3_scale) ||
      !checked_alloc_field(bcur, has_proj_bias ? d3_f32 : 0ULL, &blk.b_qkv) ||
      !checked_alloc_field(bcur, has_proj_bias ? d_f32 : 0ULL, &blk.b_o) ||
      !checked_alloc_field(bcur, has_proj_bias ? ffin_f32 : 0ULL, &blk.b_up) ||
      !checked_alloc_field(bcur, has_proj_bias ? d_f32 : 0ULL, &blk.b_down)) {
    return AFM_ESMC_ERR_OVERFLOW;
  }
  bcur = bcur.align_up(AFM_ESMC_ALIGN);
  if (!bcur.ok()) return AFM_ESMC_ERR_OVERFLOW;
  blk.block_stride_bytes = bcur.value();
  blk.data_offset = sizeof(EsmcSlabHeader);
  if (out_blk) *out_blk = blk;
  return AFM_ESMC_OK;
}

int32_t esmc_compute_layout(
    const AfmEsmcConfig& cfg,
    EsmcBlockOffsets* out_blk,
    EsmcTapeLayout* out_tape,
    EsmcScratchLayout* out_scratch,
    AfmEsmcSizes* out_sizes) noexcept {
  const int32_t v = esmc_validate_config(cfg);
  if (v != AFM_ESMC_OK) {
    if (out_sizes) {
      std::memset(out_sizes, 0, sizeof(*out_sizes));
      out_sizes->struct_bytes = sizeof(AfmEsmcSizes);
      out_sizes->status = v;
    }
    return v;
  }

  const uint8_t eff_fp8 = esmc_effective_fp8_mode(cfg);
  const bool fp8_endpoints =
      (eff_fp8 != 0u) && ((cfg.op_flags & AFM_ESMC_FLAG_FP8_BF16_ENDPOINTS) != 0ULL);
  const bool is_gelu = esmc_act_is_gelu(cfg);
  const uint64_t d = cfg.d_model;
  const uint64_t H = cfg.n_heads;
  const uint64_t ff = cfg.ff_hidden;
  const uint64_t ff_in = is_gelu ? ff : (2ULL * ff);
  const uint64_t B = cfg.batch_size;
  const uint64_t L = cfg.seq_len;
  const uint64_t n_layers = cfg.n_layers;

  EsmcBlockOffsets blk{};
  int32_t rc = esmc_compute_block_offsets(cfg, eff_fp8, &blk);
  if (rc != AFM_ESMC_OK) return rc;
  blk.fp8_bf16_endpoints = fp8_endpoints ? 1u : 0u;

  if (fp8_endpoints) {
    EsmcBlockOffsets blk_bf16{};
    rc = esmc_compute_block_offsets(cfg, AFM_ESMC_FP8_OFF, &blk_bf16);
    if (rc != AFM_ESMC_OK) return rc;
    blk.bf16_block_stride_bytes = blk_bf16.block_stride_bytes;
    const uint64_t n_ep = (n_layers >= 2u) ? 2ULL : 1ULL;
    const uint64_t n_int = (n_layers > 2u) ? (n_layers - 2ULL) : 0ULL;
    uint64_t ep_bytes = 0, int_bytes = 0;
    if (!mul2(n_ep, blk.bf16_block_stride_bytes, &ep_bytes) ||
        !mul2(n_int, blk.block_stride_bytes, &int_bytes)) {
      return AFM_ESMC_ERR_OVERFLOW;
    }
    CheckedOffset scur(blk.data_offset);
    scur = scur.add(ep_bytes).add(int_bytes).align_up(AFM_ESMC_ALIGN);
    if (!scur.ok()) return AFM_ESMC_ERR_OVERFLOW;
    blk.total_slab_bytes = scur.value();
  } else {
    blk.bf16_block_stride_bytes = blk.block_stride_bytes;
    uint64_t all_blocks_b = 0;
    if (!mul2(n_layers, blk.block_stride_bytes, &all_blocks_b)) return AFM_ESMC_ERR_OVERFLOW;
    CheckedOffset scur(blk.data_offset);
    scur = scur.add(all_blocks_b).align_up(AFM_ESMC_ALIGN);
    if (!scur.ok()) return AFM_ESMC_ERR_OVERFLOW;
    blk.total_slab_bytes = scur.value();
  }

  // Backward tape: T0_COMPACT or T1_RESIDENT (explicit or TAPE_AUTO).
  EsmcTapeLayout tape{};
  uint64_t M = 0, bhl = 0, x_layer_raw = 0, lse_layer_raw = 0;
  if (!mul2(B, L, &M) ||
      !mul2(M, H, &bhl) ||
      !mul3(M, d, 4ULL, &x_layer_raw) ||
      !mul2(bhl, 4ULL, &lse_layer_raw)) {
    return AFM_ESMC_ERR_OVERFLOW;
  }
  if (cfg.save_for_bwd) {
    bool use_t1 = (cfg.op_flags & AFM_ESMC_FLAG_TAPE_RESIDENT) != 0ULL;
    EsmcTapeLayout t1{};
    bool t1_ok = false;
    if (use_t1 || (cfg.op_flags & AFM_ESMC_FLAG_TAPE_AUTO) != 0ULL) {
      t1_ok = compute_t1_tape_layout(n_layers, M, bhl, d, ff_in, &t1);
      if (use_t1 && !t1_ok) return AFM_ESMC_ERR_OVERFLOW;
      if (!use_t1 && t1_ok) {
        const uint64_t budget =
            (cfg.reserved[0] != 0ULL) ? cfg.reserved[0] : AFM_ESMC_DEFAULT_TAPE_BUDGET_BYTES;
        use_t1 = (t1.total_bytes <= budget);
      }
    }
    if (use_t1) {
      tape = t1;
    } else {
      tape.tape_tier = AFM_ESMC_TAPE_T0_COMPACT;
      CheckedOffset tcur;
      tape.x_layer_stride_bytes = CheckedOffset(x_layer_raw).align_up(AFM_ESMC_ALIGN).value();
      tape.lse_layer_stride_bytes = CheckedOffset(lse_layer_raw).align_up(AFM_ESMC_ALIGN).value();
      uint64_t x_all_b = 0, lse_all_b = 0;
      if (!mul2(n_layers, tape.x_layer_stride_bytes, &x_all_b) ||
          !mul2(n_layers, tape.lse_layer_stride_bytes, &lse_all_b)) {
        return AFM_ESMC_ERR_OVERFLOW;
      }
      if (!checked_alloc_field(tcur, x_all_b, &tape.x_in_off) ||
          !checked_alloc_field(tcur, lse_all_b, &tape.lse_off)) {
        return AFM_ESMC_ERR_OVERFLOW;
      }
      tcur = tcur.align_up(AFM_ESMC_ALIGN);
      if (!tcur.ok()) return AFM_ESMC_ERR_OVERFLOW;
      tape.total_bytes = tcur.value();
    }
  }

  // Forward & backward scratch layouts (ZERO BF16 weight dequant buffer!).
  const CheckedOffset m_pad_co = CheckedOffset(M).align_up(32ULL);
  if (!m_pad_co.ok() || m_pad_co.value() > UINT32_MAX) return AFM_ESMC_ERR_OVERFLOW;
  const uint64_t m_pad = m_pad_co.value();

  uint64_t d3_d = 0, ffin_d = 0;
  if (!mul3(3ULL, d, d, &d3_d) || !mul2(ff_in, d, &ffin_d)) return AFM_ESMC_ERR_OVERFLOW;

  uint64_t m_d_f32 = 0, m_d_bf16 = 0, m_3d_bf16 = 0, bhl_64_bf16 = 0;
  uint64_t m_ffin_bf16 = 0, m_ff_bf16 = 0, rope_bytes = 0;
  if (!mul3(M, d, 4ULL, &m_d_f32) ||
      !mul3(M, d, 2ULL, &m_d_bf16) ||
      !mul4(M, 3ULL, d, 2ULL, &m_3d_bf16) ||
      !mul3(bhl, AFM_ESMC_HEAD_DIM, 2ULL, &bhl_64_bf16) ||
      !mul3(M, ff_in, 2ULL, &m_ffin_bf16) ||
      !mul3(M, ff, 2ULL, &m_ff_bf16) ||
      !mul3(L, AFM_ESMC_HEAD_DIM, 4ULL, &rope_bytes)) {
    return AFM_ESMC_ERR_OVERFLOW;
  }

  uint64_t max_dim = 0;
  uint64_t act_e4m3_b = 0, act_scale_b = 0, act_ue8m0_b = 0, gemm_tmp_b = 0;
  uint64_t w_t_e4m3_b = 0, w_t_ue8m0_b = 0;
  if (eff_fp8 != 0u) {
    uint64_t d3 = 0;
    if (!mul2(3ULL, d, &d3)) return AFM_ESMC_ERR_OVERFLOW;
    max_dim = std::max(d3, ff_in);
    if (!mul2(m_pad, max_dim, &act_e4m3_b)) return AFM_ESMC_ERR_OVERFLOW;
    if (eff_fp8 == AFM_ESMC_FP8_WEIGHT_E4M3) {
      if (!mul2(m_pad, 4ULL, &act_scale_b) ||
          !mul3(m_pad, max_dim, 2ULL, &gemm_tmp_b)) {
        return AFM_ESMC_ERR_OVERFLOW;
      }
    } else {
      if (!mul2(m_pad, max_dim / 32ULL, &act_ue8m0_b)) return AFM_ESMC_ERR_OVERFLOW;
    }
    const uint64_t max_w_elems = std::max(d3_d, ffin_d);
    w_t_e4m3_b = max_w_elems;
    if (eff_fp8 == AFM_ESMC_FP8_MXFP8_BLK32) {
      w_t_ue8m0_b = max_w_elems / 32ULL;
    }
  }

  EsmcScratchLayout scratch{};
  scratch.m_pad = static_cast<uint32_t>(m_pad);
  {
    CheckedOffset fcur;
    if (!checked_alloc_field(fcur, m_d_f32, &scratch.x_res_fp32) ||
        !checked_alloc_field(fcur, m_d_bf16, &scratch.x_norm) ||
        !checked_alloc_field(fcur, m_3d_bf16, &scratch.qkv) ||
        !checked_alloc_field(fcur, bhl_64_bf16, &scratch.q_bhl) ||
        !checked_alloc_field(fcur, bhl_64_bf16, &scratch.k_bhl) ||
        !checked_alloc_field(fcur, bhl_64_bf16, &scratch.v_bhl) ||
        !checked_alloc_field(fcur, bhl_64_bf16, &scratch.o_bhl) ||
        !checked_alloc_field(fcur, m_ffin_bf16, &scratch.ffn_ab) ||
        !checked_alloc_field(fcur, m_ff_bf16, &scratch.ffn_h) ||
        !checked_alloc_field(fcur, m_d_bf16, &scratch.delta) ||
        !checked_alloc_field(fcur, rope_bytes, &scratch.rope_cos_sin) ||
        !checked_alloc_field(fcur, act_e4m3_b, &scratch.act_e4m3) ||
        !checked_alloc_field(fcur, act_scale_b, &scratch.act_scale) ||
        !checked_alloc_field(fcur, act_ue8m0_b, &scratch.act_ue8m0) ||
        !checked_alloc_field(fcur, gemm_tmp_b, &scratch.gemm_out_tmp)) {
      return AFM_ESMC_ERR_OVERFLOW;
    }
    fcur = fcur.align_up(AFM_ESMC_ALIGN);
    if (!fcur.ok()) return AFM_ESMC_ERR_OVERFLOW;
    scratch.fwd_bytes = fcur.value();
  }
  {
    const bool t1 = (tape.tape_tier == AFM_ESMC_TAPE_T1_RESIDENT);
    CheckedOffset dcur;
    if (!checked_alloc_field(dcur, m_d_f32, &scratch.bwd_dx_res_fp32) ||
        !checked_alloc_field(dcur, t1 ? 0ULL : m_d_f32, &scratch.bwd_x_mid_fp32) ||
        !checked_alloc_field(dcur, m_d_bf16, &scratch.bwd_x_norm) ||
        !checked_alloc_field(dcur, t1 ? 0ULL : m_3d_bf16, &scratch.bwd_qkv) ||
        !checked_alloc_field(dcur, bhl_64_bf16, &scratch.bwd_q_bhl) ||
        !checked_alloc_field(dcur, bhl_64_bf16, &scratch.bwd_k_bhl) ||
        !checked_alloc_field(dcur, bhl_64_bf16, &scratch.bwd_v_bhl) ||
        !checked_alloc_field(dcur, t1 ? 0ULL : bhl_64_bf16, &scratch.bwd_o_bhl) ||
        !checked_alloc_field(dcur, 0ULL, &scratch.bwd_do_bhl) ||
        !checked_alloc_field(dcur, bhl_64_bf16, &scratch.bwd_dq_bhl) ||
        !checked_alloc_field(dcur, bhl_64_bf16, &scratch.bwd_dk_bhl) ||
        !checked_alloc_field(dcur, bhl_64_bf16, &scratch.bwd_dv_bhl) ||
        !checked_alloc_field(dcur, lse_layer_raw, &scratch.bwd_delta_i) ||
        !checked_alloc_field(dcur, m_3d_bf16, &scratch.bwd_dqkv) ||
        !checked_alloc_field(dcur, t1 ? 0ULL : m_ffin_bf16, &scratch.bwd_ffn_ab) ||
        !checked_alloc_field(dcur, m_ffin_bf16, &scratch.bwd_ffn_dab) ||
        !checked_alloc_field(dcur, m_ff_bf16, &scratch.bwd_ffn_h) ||
        !checked_alloc_field(dcur, m_d_bf16, &scratch.bwd_delta) ||
        !checked_alloc_field(dcur, rope_bytes, &scratch.bwd_rope_cos_sin) ||
        !checked_alloc_field(dcur, act_e4m3_b, &scratch.bwd_act_e4m3) ||
        !checked_alloc_field(dcur, act_scale_b, &scratch.bwd_act_scale) ||
        !checked_alloc_field(dcur, act_ue8m0_b, &scratch.bwd_act_ue8m0) ||
        !checked_alloc_field(dcur, gemm_tmp_b, &scratch.bwd_gemm_out_tmp) ||
        !checked_alloc_field(dcur, w_t_e4m3_b, &scratch.bwd_w_t_e4m3) ||
        !checked_alloc_field(dcur, w_t_ue8m0_b, &scratch.bwd_w_t_ue8m0)) {
      return AFM_ESMC_ERR_OVERFLOW;
    }
    dcur = dcur.align_up(AFM_ESMC_ALIGN);
    if (!dcur.ok()) return AFM_ESMC_ERR_OVERFLOW;
    scratch.bwd_bytes = dcur.value();
  }

  uint64_t all_hidden_bytes = 0;
  if (cfg.collect_all_hidden) {
    const uint64_t out_elem = cfg.x_out_is_fp32 ? 4ULL : 2ULL;
    if (!mul4(n_layers + 1ULL, M, d, out_elem, &all_hidden_bytes)) {
      return AFM_ESMC_ERR_OVERFLOW;
    }
  }

  if (out_blk) *out_blk = blk;
  if (out_tape) *out_tape = tape;
  if (out_scratch) *out_scratch = scratch;
  if (out_sizes) {
    std::memset(out_sizes, 0, sizeof(*out_sizes));
    out_sizes->struct_bytes = sizeof(AfmEsmcSizes);
    out_sizes->status = AFM_ESMC_OK;
    out_sizes->slab_bytes = blk.total_slab_bytes;
    out_sizes->block_stride_bytes = blk.block_stride_bytes;
    out_sizes->fwd_scratch_bytes = scratch.fwd_bytes;
    out_sizes->bwd_tape_bytes = tape.total_bytes;
    out_sizes->bwd_scratch_bytes = scratch.bwd_bytes;
    out_sizes->cublas_ws_bytes = AFM_ESMC_CUBLAS_WS_BYTES;
    out_sizes->all_hidden_bytes = all_hidden_bytes;
    out_sizes->reserved[0] = static_cast<uint64_t>(tape.tape_tier);
  }
  return AFM_ESMC_OK;
}

int32_t esmc_pack_slab_v2(const AfmEsmcPackSlabV2Args* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmEsmcPackSlabV2Args) || args->_pad0 != 0u) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (!is_zero_u64_array(args->reserved, 4)) return AFM_ESMC_ERR_INVALID_ARG;
  if (!args->layers || args->layer_count == 0u) return AFM_ESMC_ERR_INVALID_ARG;
  if (static_cast<uint64_t>(args->layer_start) + args->layer_count > args->cfg.n_layers) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }

  EsmcBlockOffsets blk{};
  const int32_t rc = esmc_compute_layout(args->cfg, &blk, nullptr, nullptr, nullptr);
  if (rc != AFM_ESMC_OK) return rc;
  if (!ptr_aligned(args->out_slab, AFM_ESMC_ALIGN) ||
      args->out_slab_bytes < blk.total_slab_bytes) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }

  const uint8_t attn_bias = esmc_eff_attn_ln_has_bias(args->cfg);
  const uint8_t ffn_bias = esmc_eff_ffn_ln_has_bias(args->cfg);
  const bool use_qk_ln = esmc_use_qk_ln(args->cfg);
  const bool has_proj_bias = esmc_has_proj_bias(args->cfg);
  for (uint32_t k = 0; k < args->layer_count; ++k) {
    const AfmEsmcLayerRawV2& lr = args->layers[k];
    if (!lr.attn_ln_w || !lr.w_qkv || !lr.w_o || !lr.ffn_ln_w || !lr.w_12 || !lr.w_3) {
      return AFM_ESMC_ERR_INVALID_ARG;
    }
    if (use_qk_ln && (!lr.q_ln_w || !lr.k_ln_w)) return AFM_ESMC_ERR_INVALID_ARG;
    if (attn_bias && !lr.attn_ln_b) return AFM_ESMC_ERR_INVALID_ARG;
    if (ffn_bias && !lr.ffn_ln_b) return AFM_ESMC_ERR_INVALID_ARG;
    if (!has_proj_bias && (lr.b_qkv || lr.b_o || lr.b_up || lr.b_down)) {
      return AFM_ESMC_ERR_INVALID_ARG;
    }
  }

#if !AFM_ESMC_HAS_CUDA
  (void)stream;
  return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
#else
  cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap) != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  if (cap != cudaStreamCaptureStatusNone) return AFM_ESMC_ERR_CAPTURE_UNSAFE;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  uint32_t dev_sm = 0u;
  const int32_t sm_rc = esmc_get_device_sm_cached(dev, /*capturing=*/false, &dev_sm);
  if (sm_rc != AFM_ESMC_OK) return sm_rc;
  const int32_t arch_rc = esmc_validate_device_arch(args->cfg, blk, dev_sm);
  if (arch_rc != AFM_ESMC_OK) return arch_rc;

  EsmcSlabHeader hdr{};
  hdr.magic = kEsmcSlabMagic;
  hdr.api_version = AFM_ESMC_API_VERSION;
  hdr.arch_id = args->cfg.arch_id;
  hdr.n_layers = args->cfg.n_layers;
  hdr.d_model = args->cfg.d_model;
  hdr.n_heads = args->cfg.n_heads;
  hdr.head_dim = args->cfg.head_dim;
  hdr.ff_hidden = args->cfg.ff_hidden;
  hdr.eff_fp8_mode = blk.eff_fp8_mode;
  hdr.attn_ln_has_bias = attn_bias;
  hdr.ffn_ln_has_bias = ffn_bias;
  hdr.act_is_gelu = blk.act_is_gelu;
  hdr.fp8_bf16_endpoints = blk.fp8_bf16_endpoints;
  hdr.no_qk_ln = blk.no_qk_ln;
  hdr.has_proj_bias = blk.has_proj_bias;
  hdr.data_offset = blk.data_offset;
  hdr.block_stride_bytes = blk.block_stride_bytes;
  hdr.total_slab_bytes = blk.total_slab_bytes;

  if (args->layer_start > 0u) {
    EsmcSlabHeader prev_hdr{};
    if (slab_meta_registry().lookup(dev, args->out_slab, &prev_hdr) &&
        !esmc_slab_header_matches(prev_hdr, args->cfg, blk)) {
      return AFM_ESMC_ERR_INVALID_ARG;
    }
  } else {
    slab_meta_registry().erase_overlapping(dev, args->out_slab, blk.total_slab_bytes);
    const cudaError_t e = cudaMemcpyAsync(
        args->out_slab, &hdr, sizeof(hdr), cudaMemcpyHostToDevice, cu_stream);
    if (e != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  }

  EsmcBlockOffsets blk_bf16 = blk;
  if (blk.fp8_bf16_endpoints) {
    const int32_t brc = esmc_compute_block_offsets(args->cfg, AFM_ESMC_FP8_OFF, &blk_bf16);
    if (brc != AFM_ESMC_OK) return brc;
  }

  const int32_t pack_rc = esmc_pack_layers_v2_cuda(
      args->cfg, blk, blk_bf16, args->layers, args->layer_start, args->layer_count,
      static_cast<uint8_t*>(args->out_slab), dev, cu_stream);
  if (pack_rc == AFM_ESMC_OK && args->layer_start == 0u) {
    slab_meta_registry().record(dev, args->out_slab, hdr);
  }
  return pack_rc;
#endif
}

int32_t esmc_pack_slab(const AfmEsmcPackSlabArgs* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmEsmcPackSlabArgs) || args->_pad0 != 0u) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (!is_zero_u64_array(args->reserved, 4)) return AFM_ESMC_ERR_INVALID_ARG;
  if (!args->layers || args->layer_count == 0u || args->layer_count > AFM_ESMC_MAX_LAYERS) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (esmc_has_proj_bias(args->cfg)) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  AfmEsmcLayerRawV2 v2_layers[AFM_ESMC_MAX_LAYERS]{};
  for (uint32_t k = 0; k < args->layer_count; ++k) {
    std::memcpy(&v2_layers[k], &args->layers[k], sizeof(AfmEsmcLayerRaw));
  }
  AfmEsmcPackSlabV2Args v2_args{};
  v2_args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEsmcPackSlabV2Args));
  v2_args._pad0 = 0u;
  v2_args.cfg = args->cfg;
  v2_args.layers = v2_layers;
  v2_args.layer_start = args->layer_start;
  v2_args.layer_count = args->layer_count;
  v2_args.out_slab = args->out_slab;
  v2_args.out_slab_bytes = args->out_slab_bytes;
  return esmc_pack_slab_v2(&v2_args, stream);
}

int32_t esmc_fwd_with_combine(
    const AfmEsmcFwdArgs* args,
    const EsmcCombineArgs* combine,
    void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmEsmcFwdArgs) ||
      args->_pad0 != 0u || args->_pad1 != 0u || args->flags != 0u) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  const bool do_combine =
      (combine != nullptr) &&
      (combine->combine_weights != nullptr || combine->combine_out != nullptr);
  if (do_combine) {
    if (!combine->combine_weights || !combine->combine_out ||
        combine->combine_out_is_fp32 > 1u) {
      return AFM_ESMC_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < sizeof(combine->_pad); ++i) {
      if (combine->_pad[i] != 0u) return AFM_ESMC_ERR_INVALID_ARG;
    }
    if (!ptr_aligned(combine->combine_weights, 4ULL)) return AFM_ESMC_ERR_INVALID_ARG;
    const uint64_t co_align = combine->combine_out_is_fp32 ? 16ULL : 8ULL;
    if (!ptr_aligned(combine->combine_out, co_align)) return AFM_ESMC_ERR_INVALID_ARG;
  }
  EsmcBlockOffsets blk{};
  EsmcTapeLayout tape{};
  EsmcScratchLayout scratch{};
  AfmEsmcSizes sizes{};
  const int32_t rc = esmc_compute_layout(args->cfg, &blk, &tape, &scratch, &sizes);
  if (rc != AFM_ESMC_OK) return rc;

  if (!args->x_in || !args->x_out) return AFM_ESMC_ERR_INVALID_ARG;
  if (args->cfg.seq_id_kind != AFM_ESMC_SEQID_NONE) {
    const uint64_t seq_align =
        (args->cfg.seq_id_kind == AFM_ESMC_SEQID_I64) ? 8ULL :
        (args->cfg.seq_id_kind == AFM_ESMC_SEQID_I32) ? 4ULL : 1ULL;
    if (!ptr_aligned(args->sequence_id, seq_align)) return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (args->cfg.collect_all_hidden && !args->all_hidden_out) return AFM_ESMC_ERR_INVALID_ARG;
  if (!ptr_aligned(args->slab, AFM_ESMC_ALIGN) || args->slab_bytes < sizes.slab_bytes) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(args->scratch, AFM_ESMC_ALIGN) ||
      args->scratch_bytes < sizes.fwd_scratch_bytes) {
    return AFM_ESMC_ERR_OOM;
  }
  if (!ptr_aligned(args->cublas_ws, AFM_ESMC_ALIGN) ||
      args->cublas_ws_bytes < AFM_ESMC_CUBLAS_WS_BYTES) {
    return AFM_ESMC_ERR_OOM;
  }
  if (args->cfg.save_for_bwd) {
    if (!ptr_aligned(args->tape_out, AFM_ESMC_ALIGN) || args->tape_bytes < sizes.bwd_tape_bytes) {
      return AFM_ESMC_ERR_OOM;
    }
  }

  const uint64_t M = static_cast<uint64_t>(args->cfg.batch_size) * args->cfg.seq_len;
  const uint64_t in_bytes = M * args->cfg.d_model * (args->cfg.x_in_is_fp32 ? 4ULL : 2ULL);
  const uint64_t out_bytes = M * args->cfg.d_model * (args->cfg.x_out_is_fp32 ? 4ULL : 2ULL);
  const uint64_t seq_bytes =
      (args->cfg.seq_id_kind == AFM_ESMC_SEQID_I64) ? (M * 8ULL) :
      (args->cfg.seq_id_kind == AFM_ESMC_SEQID_I32) ? (M * 4ULL) :
      (args->cfg.seq_id_kind == AFM_ESMC_SEQID_KEY_MASK_U8) ? M : 0ULL;
  const uint64_t combine_w_bytes = do_combine
      ? (static_cast<uint64_t>(args->cfg.n_layers) + 1ULL) * 4ULL
      : 0ULL;
  const uint64_t combine_out_bytes = do_combine
      ? (M * args->cfg.d_model * (combine->combine_out_is_fp32 ? 4ULL : 2ULL))
      : 0ULL;
  if (!check_disjoint_ranges(
          {
              {args->scratch, sizes.fwd_scratch_bytes},
              {args->cublas_ws, args->cublas_ws_bytes},
              {args->cfg.save_for_bwd ? args->tape_out : nullptr,
               args->cfg.save_for_bwd ? sizes.bwd_tape_bytes : 0ULL},
              {args->cfg.collect_all_hidden ? args->all_hidden_out : nullptr,
               sizes.all_hidden_bytes},
              {do_combine ? combine->combine_out : nullptr, combine_out_bytes},
              {args->x_out, out_bytes},
          },
          {
              {args->slab, sizes.slab_bytes},
              {args->sequence_id, seq_bytes},
              {do_combine ? combine->combine_weights : nullptr, combine_w_bytes},
          })) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  // Forbid scratch, cublas_ws, tape_out, combine_out, and all_hidden_out overlapping x_in.
  if (ranges_overlap(args->scratch, sizes.fwd_scratch_bytes, args->x_in, in_bytes) ||
      ranges_overlap(args->cublas_ws, args->cublas_ws_bytes, args->x_in, in_bytes) ||
      (args->cfg.save_for_bwd &&
       ranges_overlap(args->tape_out, sizes.bwd_tape_bytes, args->x_in, in_bytes)) ||
      (args->cfg.collect_all_hidden &&
       ranges_overlap(args->all_hidden_out, sizes.all_hidden_bytes, args->x_in, in_bytes)) ||
      (do_combine &&
       ranges_overlap(combine->combine_out, combine_out_bytes, args->x_in, in_bytes))) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  // Allow x_out to alias x_in ONLY for exact pointer match with matching dtypes.
  if (ranges_overlap(args->x_out, out_bytes, args->x_in, in_bytes) &&
      (args->x_out != args->x_in || args->cfg.x_in_is_fp32 != args->cfg.x_out_is_fp32)) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }

#if !AFM_ESMC_HAS_CUDA
  (void)stream;
  return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
#else
  cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap) != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  const bool capturing = (cap != cudaStreamCaptureStatusNone);
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  uint32_t dev_sm = 0u;
  const int32_t sm_rc = esmc_get_device_sm_cached(dev, capturing, &dev_sm);
  if (sm_rc != AFM_ESMC_OK) return sm_rc;
  const int32_t arch_rc = esmc_validate_device_arch(args->cfg, blk, dev_sm);
  if (arch_rc != AFM_ESMC_OK) return arch_rc;
  if (!validate_slab_header(dev, args->slab, args->slab_bytes, args->cfg, blk)) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  EsmcBlockOffsets blk_bf16 = blk;
  if (blk.fp8_bf16_endpoints) {
    const int32_t brc = esmc_compute_block_offsets(args->cfg, AFM_ESMC_FP8_OFF, &blk_bf16);
    if (brc != AFM_ESMC_OK) return brc;
  }
  return esmc_fwd_combine_cuda(
      args->cfg, blk, blk_bf16, tape, scratch,
      args->x_in, args->sequence_id, args->x_out, args->all_hidden_out,
      do_combine ? combine->combine_weights : nullptr,
      do_combine ? combine->combine_out : nullptr,
      do_combine ? combine->combine_out_is_fp32 : 1u,
      static_cast<const uint8_t*>(args->slab),
      static_cast<uint8_t*>(args->tape_out),
      static_cast<uint8_t*>(args->scratch),
      args->cublas_ws, args->cublas_ws_bytes,
      dev, cu_stream);
#endif
}

int32_t esmc_fwd(const AfmEsmcFwdArgs* args, void* stream) noexcept {
  return esmc_fwd_with_combine(args, nullptr, stream);
}

int32_t esmc_bwd(const AfmEsmcBwdArgs* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmEsmcBwdArgs) ||
      args->_pad0 != 0u || args->_pad1 != 0u || args->flags != 0u) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (!args->cfg.save_for_bwd) return AFM_ESMC_ERR_INVALID_ARG;
  EsmcBlockOffsets blk{};
  EsmcTapeLayout tape{};
  EsmcScratchLayout scratch{};
  AfmEsmcSizes sizes{};
  const int32_t rc = esmc_compute_layout(args->cfg, &blk, &tape, &scratch, &sizes);
  if (rc != AFM_ESMC_OK) return rc;

  if (!args->dx_out || !args->dx_in) return AFM_ESMC_ERR_INVALID_ARG;
  if (args->cfg.seq_id_kind != AFM_ESMC_SEQID_NONE) {
    const uint64_t seq_align =
        (args->cfg.seq_id_kind == AFM_ESMC_SEQID_I64) ? 8ULL :
        (args->cfg.seq_id_kind == AFM_ESMC_SEQID_I32) ? 4ULL : 1ULL;
    if (!ptr_aligned(args->sequence_id, seq_align)) return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(args->slab, AFM_ESMC_ALIGN) || args->slab_bytes < sizes.slab_bytes) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(args->tape_in, AFM_ESMC_ALIGN) || args->tape_bytes < sizes.bwd_tape_bytes) {
    return AFM_ESMC_ERR_OOM;
  }
  if (!ptr_aligned(args->scratch, AFM_ESMC_ALIGN) ||
      args->scratch_bytes < sizes.bwd_scratch_bytes) {
    return AFM_ESMC_ERR_OOM;
  }
  if (!ptr_aligned(args->cublas_ws, AFM_ESMC_ALIGN) ||
      args->cublas_ws_bytes < AFM_ESMC_CUBLAS_WS_BYTES) {
    return AFM_ESMC_ERR_OOM;
  }

  const uint64_t M = static_cast<uint64_t>(args->cfg.batch_size) * args->cfg.seq_len;
  const uint64_t in_bytes = M * args->cfg.d_model * (args->cfg.x_in_is_fp32 ? 4ULL : 2ULL);
  const uint64_t out_bytes = M * args->cfg.d_model * (args->cfg.x_out_is_fp32 ? 4ULL : 2ULL);
  const uint64_t seq_bytes =
      (args->cfg.seq_id_kind == AFM_ESMC_SEQID_I64) ? (M * 8ULL) :
      (args->cfg.seq_id_kind == AFM_ESMC_SEQID_I32) ? (M * 4ULL) :
      (args->cfg.seq_id_kind == AFM_ESMC_SEQID_KEY_MASK_U8) ? M : 0ULL;
  if (!check_disjoint_ranges(
          {
              {args->scratch, sizes.bwd_scratch_bytes},
              {args->cublas_ws, args->cublas_ws_bytes},
              {args->dx_in, in_bytes},
          },
          {
              {args->slab, sizes.slab_bytes},
              {args->tape_in, sizes.bwd_tape_bytes},
              {args->sequence_id, seq_bytes},
          })) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (ranges_overlap(args->scratch, sizes.bwd_scratch_bytes, args->dx_out, out_bytes)) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }

#if !AFM_ESMC_HAS_CUDA
  (void)stream;
  return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
#else
  cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap) != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  const bool capturing = (cap != cudaStreamCaptureStatusNone);
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  uint32_t dev_sm = 0u;
  const int32_t sm_rc = esmc_get_device_sm_cached(dev, capturing, &dev_sm);
  if (sm_rc != AFM_ESMC_OK) return sm_rc;
  const int32_t arch_rc = esmc_validate_device_arch(args->cfg, blk, dev_sm);
  if (arch_rc != AFM_ESMC_OK) return arch_rc;
  if (!validate_slab_header(dev, args->slab, args->slab_bytes, args->cfg, blk)) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  EsmcBlockOffsets blk_bf16 = blk;
  if (blk.fp8_bf16_endpoints) {
    const int32_t brc = esmc_compute_block_offsets(args->cfg, AFM_ESMC_FP8_OFF, &blk_bf16);
    if (brc != AFM_ESMC_OK) return brc;
  }
  return esmc_bwd_cuda(
      args->cfg, blk, blk_bf16, tape, scratch,
      args->dx_out, args->sequence_id, args->dx_in,
      static_cast<const uint8_t*>(args->slab),
      static_cast<const uint8_t*>(args->tape_in),
      static_cast<uint8_t*>(args->scratch),
      args->cublas_ws, args->cublas_ws_bytes,
      dev, cu_stream);
#endif
}

}  // namespace ariax_formers::esmc

extern "C" {

AFM_ESMC_EXPORT uint32_t afm_esmc_api_version(void) {
  return AFM_ESMC_API_VERSION;
}

AFM_ESMC_EXPORT uint64_t afm_esmc_capabilities_v2(void) {
  uint64_t caps = AFM_ESMC_CAP_KEY_MASK_U8 | AFM_ESMC_CAP_ROPE_SEQLEN_OFFSET;
#if AFM_ESMC_HAS_CUDA
  caps |= AFM_W8_CAP_BIT_INT8_G128 | AFM_W8_CAP_BIT_E4M3_G32;
#endif
  return caps;
}

AFM_ESMC_EXPORT int32_t afm_esmc_query_sizes(const AfmEsmcConfig* cfg, AfmEsmcSizes* out_sizes) {
  if (!cfg || !out_sizes) return AFM_ESMC_ERR_INVALID_ARG;
  return ariax_formers::esmc::esmc_compute_layout(*cfg, nullptr, nullptr, nullptr, out_sizes);
}

AFM_ESMC_EXPORT int32_t afm_esmc_pack_slab(const AfmEsmcPackSlabArgs* args, void* stream) {
  return ariax_formers::esmc::esmc_pack_slab(args, stream);
}

AFM_ESMC_EXPORT int32_t afm_esmc_pack_slab_v2(const AfmEsmcPackSlabV2Args* args, void* stream) {
  return ariax_formers::esmc::esmc_pack_slab_v2(args, stream);
}

AFM_ESMC_EXPORT int32_t afm_esmc_fwd(const AfmEsmcFwdArgs* args, void* stream) {
  return ariax_formers::esmc::esmc_fwd(args, stream);
}

AFM_ESMC_EXPORT int32_t afm_esmc_fwd_combine(
    const AfmEsmcFwdArgs* args,
    const float* combine_weights,
    void* combine_out,
    uint8_t combine_out_is_fp32,
    void* stream) {
  if (!combine_weights && !combine_out) {
    return ariax_formers::esmc::esmc_fwd_with_combine(args, nullptr, stream);
  }
  ariax_formers::esmc::EsmcCombineArgs combine{};
  combine.combine_weights = combine_weights;
  combine.combine_out = combine_out;
  combine.combine_out_is_fp32 = combine_out_is_fp32;
  return ariax_formers::esmc::esmc_fwd_with_combine(args, &combine, stream);
}

AFM_ESMC_EXPORT int32_t afm_esmc_bwd(const AfmEsmcBwdArgs* args, void* stream) {
  return ariax_formers::esmc::esmc_bwd(args, stream);
}

}  // extern "C"
