// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Framework-agnostic C-ABI implementation for libariax_formers_core_*.so.
// Houses ALL non-FFI core orchestration extracted from trunk_ffi_upstream.cpp.ref:
//   - PlanCache & ExtraPlanCache (incl. W13-3 H100 long-L tm_gs descriptor)
//   - Device/SM queries, warmup orchestration & AFM_FP8-first env handling
//   - FfiStageTimer profiling (gated on TC2_TRUNK_PROFILE=1, capture-safe)
//   - Capture-safe slab provenance checks (cudaStreamIsCapturing)
//   - Weight slab packing loops (incl. PackTmpl64Slab memset + 48x memcpyAsync)
//   - Evo/Tmpl64/ExtraMSA (incl. 4B D2D dev_err_flag copy)/SM execution wrappers
//   - GPU ThreeFry-2x32 dropout mask launcher wrappers
//   - Transitional ctypes tc2_trunk_* exports
//
// ZERO XLA, JAX, PyTorch, or pybind11 headers permitted in this TU.

#include "../abi/afm_core_api.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <tuple>
#include <type_traits>
#include <utility>

#ifndef TC2_ARCH_ID
#define TC2_ARCH_ID 0
#endif

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
#define AFM_CORE_HAS_CUDA 1
#else
#define AFM_CORE_HAS_CUDA 0
/* Core headers use #ifdef TC2_HAS_CUDA; normalize explicit -DTC2_HAS_CUDA=0 to undefined. */
#undef TC2_HAS_CUDA
#endif

#include "afm_env.hpp"
#include "tc2_external_tape_pool.hpp"
#include "tc2_tape_planner.hpp"
#include "tc2_trunk_internal.hpp"
#include "tc2_weight_layout.hpp"
#include "../engine/aux_evo_engine.hpp"
#include "../engine/structure_module.hpp"

#if AFM_CORE_HAS_CUDA
#include <cuda_runtime.h>
#include "tc2_raii.hpp"
#endif

static_assert(std::is_standard_layout_v<AfmTmRawViews>);
static_assert(std::is_standard_layout_v<AfmTaRawViews>);
static_assert(std::is_standard_layout_v<AfmEvoSlabPackArgs>);
static_assert(std::is_standard_layout_v<AfmEvoFwdArgs>);
static_assert(std::is_standard_layout_v<AfmEvoBwdArgs>);
static_assert(std::is_standard_layout_v<AfmTmpl64TmRawViews>);
static_assert(std::is_standard_layout_v<AfmTmpl64TaRawViews>);
static_assert(std::is_standard_layout_v<AfmTmpl64SlabPackArgs>);
static_assert(std::is_standard_layout_v<AfmTmpl64FwdArgs>);
static_assert(std::is_standard_layout_v<AfmTmpl64BwdArgs>);
static_assert(std::is_standard_layout_v<AfmExtraMsaFwdArgs>);
static_assert(std::is_standard_layout_v<AfmExtraMsaBwdArgs>);
static_assert(std::is_standard_layout_v<AfmSmSlabPackArgs>);
static_assert(std::is_standard_layout_v<AfmSmFwdArgs>);
static_assert(std::is_standard_layout_v<AfmSmBwdArgs>);
static_assert(std::is_standard_layout_v<AfmThreefryAllArgs>);
static_assert(AFM_EXT_TAPE_MAX_SLOTS == tc2::trunk::kExternalTapeMaxSlots,
              "AFM_EXT_TAPE_MAX_SLOTS mismatch");

#if AFM_CORE_HAS_CUDA
namespace tc2::trunk {
Tc2Status tc2_w6_warmup_fp8_device(int dev) noexcept;
}  // namespace tc2::trunk

extern "C" {
// W5-SM mega-fused FP32 StructureModule entrypoints (structure_ipa_megafused_tu.cu).
Tc2Status tc2_trunk_sm_mf_warmup(int dev);
Tc2Status tc2_trunk_sm_mf_forward(const Tc2SmFwdArgs* args);
Tc2Status tc2_trunk_sm_mf_backward(const Tc2SmBwdArgs* args);
// W5-JAX-KILL fused ThreeFry-2x32 mask generators (prng_threefry_gpu_tu.cu).
Tc2Status tc2_threefry_evo_masks_launch(
    cudaStream_t stream, const uint32_t* root_key, const float* msa_p, const float* pair_p,
    uint32_t L, uint32_t num_blocks, uint32_t c_m, uint32_t c_z,
    int opm_first, int write_msa, int write_pair,
    uint32_t* carry_out, uint8_t* keep_msa_u8, uint8_t* keep_pair_u8);
Tc2Status tc2_threefry_tmpl_masks_launch(
    cudaStream_t stream, const uint32_t* tmpl_key, const uint32_t* mono_tmpl_keys, const float* pair_p,
    uint32_t L, uint32_t num_templates, uint32_t num_tmpl_blocks, uint32_t c_t,
    int multimer_mode, uint8_t* keep_tmpl_u8);
Tc2Status tc2_threefry_sm_masks_launch(
    cudaStream_t stream, const uint32_t* sm_key, const float* sm_p,
    uint32_t L, uint32_t num_sm_layers, uint32_t c_s, uint8_t* keep_sm_u8);
Tc2Status tc2_trunk_gen_all_masks_threefry_launch(
    cudaStream_t stream, const uint32_t* evo_root, const uint32_t* sm_root,
    const uint32_t* mono_tmpl_keys, const float* msa_p, const float* pair_p, const float* sm_p,
    uint32_t L, uint32_t num_main_blocks, uint32_t num_extra_blocks,
    uint32_t num_templates, uint32_t num_tmpl_blocks, uint32_t num_sm_layers,
    uint32_t c_m, uint32_t c_z, uint32_t c_e, uint32_t c_t, uint32_t c_s,
    int opm_first, int multimer_mode, int include_af_split, int template_enabled,
    int has_extra_msa, int has_tmpl, int has_sm,
    uint8_t* keep_main_msa_u8, uint8_t* keep_main_pair_u8, uint8_t* keep_extra_pair_u8,
    uint8_t* keep_extra_msa_u8, uint8_t* keep_tmpl_u8, uint8_t* keep_sm_u8);
}
#endif  // AFM_CORE_HAS_CUDA

namespace tc2::trunk {
namespace {

inline bool fp8_env_enabled() noexcept {
  const char* v = ariax_formers::afm_getenv("AFM_FP8", "BC2_CUDA_FP8");
  return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Keep exact key set in sync with ariax_formers.jax.batch_runner.FROZEN_PLANNER_ENV_KEYS.
inline uint16_t sm90_tm_c4_plan_key() noexcept {
  static const uint16_t k = []() -> uint16_t {
    auto eq1 = [](const char* n) {
      const char* v = std::getenv(n);
      return v != nullptr && v[0] == '1' && v[1] == '\0';
    };
    auto eq0 = [](const char* n) {
      const char* v = std::getenv(n);
      return v != nullptr && v[0] == '0' && v[1] == '\0';
    };
    const uint16_t leg = eq1("TC2_TRUNK_SM90_TM_LEGACY") ? 1u : 0u;
    const uint16_t c4 = eq0("TC2_TRUNK_SM90_TM_C4") ? 0u : 2u;
    const uint16_t ll = eq1("TC2_TRUNK_SM90_TM_C4_LONGL") ? 4u : 0u;
    // Bit 3 belongs to Extra-MSA tm_gs. Pin the remaining layout flags
    // with the same exact 0/1 comparisons as tc2_tape_planner.cpp.
    const uint16_t compact8 = eq0("TC2_TRUNK_SM90_TM_COMPACT8") ? 0u : 16u;
    const uint16_t mr_cache = eq0("TC2_TRUNK_MR_CACHE") ? 0u : 32u;
    const uint16_t mr_legacy = eq1("TC2_TRUNK_MR_LEGACY") ? 64u : 0u;
    const uint16_t s1 = eq0("TC2_TRUNK_SM90_S1") ? 0u : 128u;
    const uint16_t s1_bwd = eq0("TC2_TRUNK_SM90_S1_BWD") ? 0u : 256u;
    const uint16_t s1_nops = eq0("TC2_TRUNK_SM90_TM_S1_NOPS") ? 0u : 512u;
    const uint16_t ta_w8 = eq0("TC2_TRUNK_SM90_TA_W8") ? 0u : 1024u;
    const uint16_t ta_olse = eq0("TC2_TRUNK_SM90_TA_OLSE") ? 0u : 2048u;
    return static_cast<uint16_t>(leg | c4 | ll | compact8 | mr_cache | mr_legacy |
                                 s1 | s1_bwd | s1_nops | ta_w8 | ta_olse);
  }();
  return k;
}

inline uint8_t resolve_t2z_mode_core(int dev) noexcept {
  const uint32_t raw = tc2_t2z_mode_env_raw();
  if (raw <= 2u) return static_cast<uint8_t>(raw);
#if AFM_CORE_HAS_CUDA
  static std::mutex t2z_mu;
  static std::map<int, uint8_t> t2z_cache;
  int eff_dev = dev;
  if (eff_dev < 0) {
    if (cudaGetDevice(&eff_dev) != cudaSuccess || eff_dev < 0) return 1u;
  }
  {
    std::lock_guard<std::mutex> lk(t2z_mu);
    auto it = t2z_cache.find(eff_dev);
    if (it != t2z_cache.end()) return it->second;
  }
  int orig_dev = -1;
  bool switched = false;
  if (cudaGetDevice(&orig_dev) == cudaSuccess && orig_dev != eff_dev) {
    if (cudaSetDevice(eff_dev) != cudaSuccess) return 1u;
    switched = true;
  }
  size_t free_b = 0, total_b = 0;
  const cudaError_t me = cudaMemGetInfo(&free_b, &total_b);
  if (switched) (void)cudaSetDevice(orig_dev);
  if (me != cudaSuccess || total_b == 0) return 1u;
  const uint8_t mode = static_cast<uint8_t>(tc2_resolve_t2z_mode_for_vram(static_cast<uint64_t>(total_b)));
  std::lock_guard<std::mutex> lk(t2z_mu);
  t2z_cache[eff_dev] = mode;
  return mode;
#else
  (void)dev;
  return 1u;
#endif
}

[[maybe_unused]] inline uint8_t fp8_tape_mode_from_params(const Tc2TrunkRunParams& rp) noexcept {
  return ((rp.run_flags & TC2_RUNFLAG_EXPLICIT) != 0u &&
          (rp.run_flags & TC2_RUNFLAG_FP8_TAPE) != 0u)
             ? static_cast<uint8_t>(TC2_FP8_TAPE_MODE_HYBB_PLUS_MXFP8)
             : static_cast<uint8_t>(TC2_FP8_TAPE_MODE_BF16);
}

inline bool fp8_f16_acc_env_enabled_core() noexcept {
  return ariax_formers::afm_env_eq_1("AFM_FP8_F16_ACC", "TC2_FP8_F16_ACC");
}

using PlanCacheKey = std::tuple<
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t,
    uint8_t, uint8_t, uint8_t, uint8_t, uint16_t>;

const Tc2TapePlan* get_cached_plan(
    uint32_t arch_id, uint32_t L, uint32_t N_msa, uint32_t num_blocks,
    uint32_t preset, uint32_t custom_save_mask,
    uint32_t graded_full_blocks, uint32_t graded_high_preset, uint32_t high_save_mask,
    uint8_t opm_first, uint8_t ta_layout_mode, uint8_t ta_db_atomic_mode,
    Tc2Status* err_status, uint8_t fp8_tape_mode = TC2_FP8_TAPE_MODE_BF16) {
  static std::mutex mu;
  static std::map<std::pair<uint8_t, uint8_t>, std::map<PlanCacheKey, Tc2TapePlan>> cache_by_t2z;
  const uint8_t fp8_key = fp8_env_enabled() ? 1u : 0u;
  const uint8_t t2z_key = resolve_t2z_mode_core(-1);
  const uint16_t c4_key = sm90_tm_c4_plan_key();
  const PlanCacheKey key{
      arch_id, L, N_msa, num_blocks, preset, custom_save_mask,
      graded_full_blocks, graded_high_preset, high_save_mask,
      opm_first, ta_layout_mode, ta_db_atomic_mode, fp8_key, c4_key};
  std::lock_guard<std::mutex> lock(mu);
  auto& cache = cache_by_t2z[std::pair<uint8_t, uint8_t>{t2z_key, fp8_tape_mode}];
  auto it = cache.find(key);
  if (it != cache.end()) {
    *err_status = TC2_OK;
    return &it->second;
  }
  Tc2TapePlanRequest req{};
  req.arch_id = arch_id;
  req.L = L;
  req.N_msa = N_msa;
  req.num_blocks = num_blocks;
  req.preset = preset;
  req.custom_save_mask = custom_save_mask;
  req.graded_full_blocks = graded_full_blocks;
  req.graded_high_preset = graded_high_preset;
  // Pass generous virtual budget so plan computes exact layout for the requested preset/grading.
  req.total_vram_bytes = 1024ULL << 30;
  req.free_vram_bytes = 1024ULL << 30;
  req.workers_per_gpu = 1;
  req.num_resident_models = 5;
  req.multi_state_count = 1;
  req.opm_first = opm_first;
  req.ta_layout_mode = ta_layout_mode;
  req.ta_db_atomic_mode = ta_db_atomic_mode;
  req.fp8_tape_mode = fp8_tape_mode;

  Tc2TapePlan plan{};
  const Tc2Status st = plan_trunk_tape_graded_t2z_cpp(req, high_save_mask, t2z_key, &plan);
  *err_status = st;
  if (st != TC2_OK) return nullptr;
  auto [ins, ok] = cache.emplace(key, plan);
  (void)ok;
  return &ins->second;
}

// Canonical Extra-MSA plan builder matching aux_evo_engine.cpp across ALL arches,
// including Hopper sm_90a Lp <= 256 where ta_s_pad is compact Lp = max(64, round_up(L, 8)).
inline uint32_t extra_l_eff_core(uint32_t L) noexcept {
  const uint32_t r = (L + 7u) & ~7u;
  return (r < 64u) ? 64u : r;
}

inline bool extra_tm_gs_enabled() noexcept {
  static const bool en = []() -> bool {
    const char* v = std::getenv("TC2_TRUNK_EXTRAMSA_TM_GS");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return en;
}

inline bool sm90_extra_tm_gs_active(uint32_t arch_id, uint32_t Lp) noexcept {
  if (!wl_is_sm90_family(arch_id) || !extra_tm_gs_enabled()) return false;
  const uint16_t k = sm90_tm_c4_plan_key();
  const bool legacy = (k & 1u) != 0u;
  const bool c4_on = (k & 2u) != 0u;
  const bool longl = (k & 4u) != 0u;
  if (legacy || !c4_on) return false;
  const uint32_t max_l = longl ? 512u : 256u;
  return Lp >= 128u && Lp <= max_l;
}

const Tc2TapePlan* get_cached_extra_plan(
    uint32_t arch_id, uint32_t L, uint32_t n_extra, uint32_t preset,
    Tc2Status* err_status, uint8_t opm_first = 1u) {
  if (opm_first > 1u) {
    *err_status = TC2_ERR_INVALID_ARG;
    return nullptr;
  }
  const uint32_t Lp = extra_l_eff_core(L);
  const bool sm90 = wl_is_sm90_family(arch_id);
  const bool want_tm_gs = sm90_extra_tm_gs_active(arch_id, Lp);
  const uint16_t c4_key = static_cast<uint16_t>(sm90_tm_c4_plan_key() | (extra_tm_gs_enabled() ? 8u : 0u));

  const Tc2TapePlan* base_plan = nullptr;
  if (!(sm90 && Lp <= 256u)) {
    base_plan = get_cached_plan(arch_id, Lp, 1u, n_extra, preset, 0u, 0u, 0u, 0u, opm_first, 0u, 0u, err_status);
    if (!base_plan || *err_status != TC2_OK) {
      return base_plan;
    }
    if (!want_tm_gs || base_plan->preset_effective != TC2_TAPE_TIER_4_FULL_SAVE) {
      return base_plan;
    }
  }
  using ExtraKey = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint16_t, uint8_t>;
  static std::mutex mu;
  static std::map<ExtraKey, Tc2TapePlan> cache;
  const ExtraKey key{arch_id, Lp, n_extra, preset, c4_key, opm_first};
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) {
    *err_status = TC2_OK;
    return &it->second;
  }
  if (n_extra == 0u || n_extra > TC2_MAX_EXTRA_MSA_BLOCKS ||
      (preset != TC2_TAPE_TIER_0_NONE && preset != TC2_TAPE_TIER_1_CKPT_ONLY &&
       preset != TC2_TAPE_TIER_4_FULL_SAVE && preset != TC2_TAPE_TIER_AUTO)) {
    *err_status = TC2_ERR_INVALID_ARG;
    return nullptr;
  }
  // For 256 < Lp <= 512 with TC2_TRUNK_SM90_TM_C4_LONGL=1 and effective T4 full-save, build a
  // clean Extra-MSA plan descriptor (zero stale MSA/OPM/LN-stat slices) with symmetric tm_gs[0..1]
  // slices so Extra-MSA hits C4/tm_persist cleanly (tc2_tape_planner.cpp untouched; L > 512 = 0 B).
  if (base_plan != nullptr) {
    Tc2TapePlan plan{};
    plan.abi_version = base_plan->abi_version;
    plan.arch_id = base_plan->arch_id;
    plan.L = base_plan->L;
    plan.N_msa = base_plan->N_msa;
    plan.num_blocks = base_plan->num_blocks;
    plan.preset_requested = base_plan->preset_requested;
    plan.preset_effective = base_plan->preset_effective;
    plan.full_tier_blocks = base_plan->full_tier_blocks;
    plan.peak_scratch_bytes = base_plan->peak_scratch_bytes;
    plan.cublas_ws_bytes = base_plan->cublas_ws_bytes;
    plan.weight_slab_bytes = base_plan->weight_slab_bytes;
    plan.rec0_carry_bytes = base_plan->rec0_carry_bytes;
    plan.safety_headroom_bytes = base_plan->safety_headroom_bytes;
    plan.fits_budget = base_plan->fits_budget;
    uint64_t cur = 0;
    auto alloc_s = [&](uint64_t bytes, Tc2TapeSlice* s) {
      if (bytes == 0) {
        *s = {0ULL, 0ULL};
        return;
      }
      cur = wl_align256(cur);
      *s = {cur, bytes};
      cur += wl_align256(bytes);
    };
    for (uint32_t b = 0; b < n_extra && b < base_plan->num_blocks; ++b) {
      const Tc2BlockTapeDesc& src = base_plan->blocks[b];
      if (src.save_mask != TC2_SAVE_MASK_TIER_4_FULL_SAVE) {
        *err_status = TC2_OK;
        return base_plan;
      }
      const uint64_t tm_tri_b =
          wl_align256(static_cast<uint64_t>(src.tm_l_pad) * src.tm_l_pad * 128ULL * 2ULL);
      if (src.tm_l_pad < 128u ||
          src.tm_gs[0].bytes != 0ULL || src.tm_gs[1].bytes != 0ULL ||
          src.tm_tri[0].bytes != tm_tri_b || src.tm_tri[1].bytes != tm_tri_b ||
          src.tm_ps[0].bytes != tm_tri_b || src.tm_ps[1].bytes != tm_tri_b) {
        *err_status = TC2_OK;
        return base_plan;
      }
      Tc2BlockTapeDesc nbt{};
      nbt.block_offset = cur;
      nbt.block_index = src.block_index;
      nbt.save_mask = src.save_mask;
      nbt.tm_l_pad = src.tm_l_pad;
      nbt.ta_s_pad = src.ta_s_pad;
      nbt.tier_effective = src.tier_effective;
      nbt.ta_y_cols = src.ta_y_cols;
      nbt.opm_first = src.opm_first;
      nbt.db_atomic = src.db_atomic;
      const uint64_t pair_b = src.z_bounds[0].bytes;
      const uint64_t tm_pl_b = src.tm_planes[0].bytes;
      const uint64_t tm_ps_b = src.tm_ps[0].bytes;
      const uint64_t ta_o_b = src.ta_o[0].bytes;
      const uint64_t ta_lse_b = src.ta_lse[0].bytes;
      const uint64_t ta_y_b = src.ta_qkvg[0].bytes;
      const uint64_t ta_b_b = src.ta_bias[0].bytes;
      const uint64_t pt_m_b = src.pt_relu_1bit.bytes;
      const uint64_t st2_b = src.ln_stats[4].bytes;
      for (int i = 0; i < 5; ++i) alloc_s(pair_b, &nbt.z_bounds[i]);
      if (nbt.opm_first != 0u) {
        nbt.pair_in = nbt.z_bounds[0];
      } else {
        alloc_s(pair_b, &nbt.pair_in);
      }
      for (int d = 0; d < 2; ++d) {
        alloc_s(src.tm_tri[d].bytes, &nbt.tm_tri[d]);
        alloc_s(tm_pl_b, &nbt.tm_planes[d]);
        alloc_s(tm_ps_b, &nbt.tm_ps[d]);
        alloc_s(tm_tri_b, &nbt.tm_gs[d]);
        alloc_s(ta_o_b, &nbt.ta_o[d]);
        alloc_s(ta_lse_b, &nbt.ta_lse[d]);
        alloc_s(ta_y_b, &nbt.ta_qkvg[d]);
        alloc_s(ta_b_b, &nbt.ta_bias[d]);
      }
      alloc_s(pt_m_b, &nbt.pt_relu_1bit);
      alloc_s(st2_b, &nbt.ln_stats[4]);
      nbt.block_bytes = cur - nbt.block_offset;
      plan.blocks[b] = nbt;
    }
    plan.total_tape_bytes = cur;
    if (base_plan->estimated_total_vram_bytes >= base_plan->total_tape_bytes) {
      const uint64_t base_non_tape =
          base_plan->estimated_total_vram_bytes - base_plan->total_tape_bytes;
      plan.estimated_total_vram_bytes =
          (cur <= std::numeric_limits<uint64_t>::max() - base_non_tape)
              ? (base_non_tape + cur)
              : std::numeric_limits<uint64_t>::max();
    } else {
      plan.estimated_total_vram_bytes = cur;
    }
    // Mix Extra-MSA tm_gs clone identity into plan_hash_u64 (FNV-1a step).
    uint64_t h = base_plan->plan_hash_u64 ^ 0x57313135544d4753ULL;
    h = (h ^ static_cast<uint64_t>(c4_key)) * 1099511628211ULL;
    h = (h ^ cur) * 1099511628211ULL;
    plan.plan_hash_u64 = h;
    *err_status = TC2_OK;
    auto [ins, ok] = cache.emplace(key, plan);
    (void)ok;
    return &ins->second;
  }
  // Match tc2_tape_planner.cpp compact Hopper geometry for W4-2/W4-2B.
  // Resolve explicit AUTO (5) to concrete T4 (matches 1 TiB virtual budget in get_cached_plan).
  const uint32_t eff_preset =
      (preset == TC2_TAPE_TIER_AUTO) ? static_cast<uint32_t>(TC2_TAPE_TIER_4_FULL_SAVE) : preset;
  const uint32_t tm_pad = (Lp >= 128u && Lp <= 208u && (Lp & 7u) == 0u)
                              ? ((Lp + 15u) & ~15u)
                              : ((Lp + 63u) & ~63u);
  const uint32_t ta_pad = Lp;
  const uint64_t T = static_cast<uint64_t>(Lp) * Lp;
  const uint64_t tm_T = static_cast<uint64_t>(tm_pad) * tm_pad;
  const uint64_t ta_T = static_cast<uint64_t>(Lp) * ta_pad;
  const uint64_t pair_b = wl_align256(T * 128ULL * 2ULL);
  const uint64_t tm_tri_b = wl_align256(tm_T * 128ULL * 2ULL);
  const uint64_t tm_pl_b = wl_align256(tm_T * 256ULL * 2ULL);
  const uint64_t ta_o_b = wl_align256(ta_T * 128ULL * 2ULL);
  const uint64_t ta_lse_b = wl_align256(ta_T * 4ULL * 4ULL);
  const uint64_t ta_y_b = wl_align256(ta_T * 512ULL * 2ULL);
  const uint64_t ta_b_b = wl_align256(ta_T * 4ULL * 2ULL);
  const uint64_t pt_m_b = wl_align256(T * 16ULL * 4ULL);
  const uint64_t st2_b = wl_align256(T * 2ULL * 4ULL);

  Tc2TapePlan plan{};
  plan.abi_version = TC2_TRUNK_ABI_VERSION;
  plan.arch_id = arch_id;
  plan.L = Lp;
  plan.N_msa = 1u;
  plan.num_blocks = n_extra;
  plan.preset_requested = preset;
  plan.preset_effective = eff_preset;
  plan.full_tier_blocks = (eff_preset == TC2_TAPE_TIER_4_FULL_SAVE) ? n_extra : 0u;
  plan.cublas_ws_bytes = TC2_CUBLAS_WS_BYTES;
  plan.weight_slab_bytes = wl_total_slab_bytes(arch_id, n_extra);
  plan.fits_budget = 1u;

  uint64_t cur = 0;
  auto alloc_s = [&](uint64_t bytes, Tc2TapeSlice* s) {
    if (bytes == 0) {
      *s = {0ULL, 0ULL};
      return;
    }
    cur = wl_align256(cur);
    *s = {cur, bytes};
    cur += wl_align256(bytes);
  };
  for (uint32_t b = 0; b < n_extra; ++b) {
    Tc2BlockTapeDesc& bt = plan.blocks[b];
    bt.block_offset = cur;
    bt.block_index = b;
    bt.tm_l_pad = tm_pad;
    bt.ta_s_pad = ta_pad;
    bt.tier_effective = eff_preset;
    bt.ta_y_cols = 512u;
    bt.opm_first = opm_first;
    bt.db_atomic = 1u;
    if (eff_preset == TC2_TAPE_TIER_4_FULL_SAVE) {
      bt.save_mask = TC2_SAVE_MASK_TIER_4_FULL_SAVE;
      for (int i = 0; i < 5; ++i) alloc_s(pair_b, &bt.z_bounds[i]);
      if (bt.opm_first != 0u) {
        bt.pair_in = bt.z_bounds[0];
      } else {
        alloc_s(pair_b, &bt.pair_in);
      }
      for (int d = 0; d < 2; ++d) {
        alloc_s(tm_tri_b, &bt.tm_tri[d]);
        alloc_s(tm_pl_b, &bt.tm_planes[d]);
        alloc_s(tm_tri_b, &bt.tm_ps[d]);
        alloc_s(want_tm_gs ? tm_tri_b : 0ULL, &bt.tm_gs[d]);
        alloc_s(ta_o_b, &bt.ta_o[d]);
        alloc_s(ta_lse_b, &bt.ta_lse[d]);
        alloc_s(ta_y_b, &bt.ta_qkvg[d]);
        alloc_s(ta_b_b, &bt.ta_bias[d]);
      }
      alloc_s(pt_m_b, &bt.pt_relu_1bit);
      alloc_s(st2_b, &bt.ln_stats[4]);
    } else if (eff_preset == TC2_TAPE_TIER_1_CKPT_ONLY) {
      bt.save_mask = TC2_SAVE_MASK_TIER_1_ENTRY;
      alloc_s(pair_b, &bt.pair_in);
    }
    bt.block_bytes = cur - bt.block_offset;
  }
  plan.total_tape_bytes = cur;
  plan.peak_scratch_bytes = pair_b * 2ULL;
  *err_status = TC2_OK;
  auto [ins, ok] = cache.emplace(key, plan);
  (void)ok;
  return &ins->second;
}

// Canonical C=64 TemplatePairStack byte offsets (mirrors template_stack_c64.cuh).
constexpr uint64_t kTm64Bytes = 51712ULL;
constexpr uint64_t kTa64Bytes = 42496ULL;
constexpr uint64_t kPt64Bytes = 34048ULL;
constexpr uint64_t kTmpl64BlkBytes = AFM_TMPL64_BLK_BYTES;
constexpr uint64_t kTmpl64TailBytes = AFM_TMPL64_TAIL_BYTES;
static_assert(2ULL * kTm64Bytes + 2ULL * kTa64Bytes + kPt64Bytes == kTmpl64BlkBytes, "tmpl64 blk");

inline bool current_device_ordinal_checked(int* out_dev) noexcept {
#if AFM_CORE_HAS_CUDA
  if (!out_dev) return false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  *out_dev = dev;
  return true;
#else
  if (!out_dev) return false;
  *out_dev = 0;
  return true;
#endif
}

inline int current_device_ordinal() noexcept {
  int dev = 0;
  return current_device_ordinal_checked(&dev) ? dev : 0;
}

#if AFM_CORE_HAS_CUDA
struct CoreMemRange {
  const void* ptr;
  uint64_t bytes;
};

inline bool core_ranges_overlap(
    const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0ULL || b_bytes == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return (pa < pb + b_bytes) && (pb < pa + a_bytes);
}

inline bool core_check_disjoint_ranges(
    std::initializer_list<CoreMemRange> writables,
    std::initializer_list<CoreMemRange> read_onlys) noexcept {
  size_t wi = 0;
  for (const CoreMemRange& a : writables) {
    size_t wj = 0;
    for (const CoreMemRange& b : writables) {
      if (wj > wi && core_ranges_overlap(a.ptr, a.bytes, b.ptr, b.bytes)) return false;
      ++wj;
    }
    for (const CoreMemRange& r : read_onlys) {
      if (core_ranges_overlap(a.ptr, a.bytes, r.ptr, r.bytes)) return false;
    }
    ++wi;
  }
  return true;
}
#endif

inline int query_sm_count(int dev) noexcept {
#if AFM_CORE_HAS_CUDA
  int n = 0;
  if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0) {
    return n;
  }
#else
  (void)dev;
#endif
  return 1;
}

inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

#if AFM_CORE_HAS_CUDA
inline const void* block_slice_ptr(
    const void* base, int32_t b, int64_t elems_per_block, size_t elem_bytes) noexcept {
  return static_cast<const uint8_t*>(base) +
         static_cast<size_t>(b) * static_cast<size_t>(elems_per_block) * elem_bytes;
}

inline void fill_extra_host_weights(
    uint32_t aid, uint32_t nb, Tc2WeightSlabHeader* hdr, Tc2BlockWeightOffsets* blks) noexcept {
  *hdr = Tc2WeightSlabHeader{};
  hdr->magic = TC2_WEIGHT_SLAB_MAGIC;
  hdr->abi_version = TC2_TRUNK_ABI_VERSION;
  hdr->arch_id = aid;
  hdr->num_blocks = nb;
  hdr->alignment = TC2_WEIGHT_SLAB_ALIGN;
  hdr->total_bytes = wl_total_slab_bytes(aid, nb);
  hdr->blocks_table_offset = wl_table_offset();
  hdr->data_offset = wl_data_offset(nb);
  hdr->flags = TC2_WFLAG_HALF_SWAPPED_INCOMING | TC2_WFLAG_PRETRANSPOSED_BWD |
               TC2_WFLAG_BF16_GEMMS | TC2_WFLAG_FP32_LN_BIAS | TC2_WFLAG_ZERO_FP32_GEMM_DUP;
  for (uint32_t b = 0; b < nb; ++b) {
    blks[b] = wl_compute_block_offsets(aid, nb, b);
  }
}

inline bool sm_legacy_enabled() noexcept {
  static const bool en = []() {
    const char* v = std::getenv("TC2_TRUNK_SM_LEGACY");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  return en;
}

inline bool ffi_profile_enabled() noexcept {
  static const bool en = []() {
    const char* v = std::getenv("TC2_TRUNK_PROFILE");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  return en;
}

// Per-FFI GPU wall timer gated on TC2_TRUNK_PROFILE=1 and suppressed during CUDA graph capture.
class FfiStageTimer {
 public:
  FfiStageTimer(cudaStream_t stream, const char* stage, uint32_t L, uint32_t extra = 0u) noexcept
      : stream_(stream), stage_(stage), L_(L), extra_(extra) {
    if (!ffi_profile_enabled()) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream_, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
      return;
    }
    if (UniqueCudaEvent::create(&ev_start_, 0u) != cudaSuccess ||
        UniqueCudaEvent::create(&ev_end_, 0u) != cudaSuccess) {
      ev_start_.reset();
      ev_end_.reset();
      return;
    }
    if (cudaEventRecord(ev_start_.get(), stream_) != cudaSuccess) {
      ev_start_.reset();
      ev_end_.reset();
      return;
    }
    active_ = true;
  }

  Tc2Status finish(bool ok) noexcept {
    if (!active_) return TC2_OK;
    active_ = false;
    if (!ok) return TC2_OK;
    if (cudaEventRecord(ev_end_.get(), stream_) != cudaSuccess) return TC2_ERR_CUDA;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return TC2_ERR_CUDA;
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, ev_start_.get(), ev_end_.get()) != cudaSuccess) return TC2_ERR_CUDA;
    std::fprintf(
        stderr, "[TC2_FFI_PROF] stage=%s L=%u extra=%u wall=%.3fms\n",
        stage_, L_, extra_, static_cast<double>(ms));
    std::fflush(stderr);
    return TC2_OK;
  }

  ~FfiStageTimer() { active_ = false; }

 private:
  cudaStream_t stream_ = nullptr;
  const char* stage_ = "";
  uint32_t L_ = 0u;
  uint32_t extra_ = 0u;
  UniqueCudaEvent ev_start_;
  UniqueCudaEvent ev_end_;
  bool active_ = false;
};

inline RawTriMulViews to_raw_tm(const AfmTmRawViews& src, int32_t b) noexcept {
  return {
      block_slice_ptr(src.wp, b, 256 * 128, 2),
      block_slice_ptr(src.bp, b, 256, 2),
      block_slice_ptr(src.wg, b, 256 * 128, 2),
      block_slice_ptr(src.bg, b, 256, 2),
      block_slice_ptr(src.wo, b, 128 * 128, 2),
      block_slice_ptr(src.bo, b, 128, 2),
      block_slice_ptr(src.wgo, b, 128 * 128, 2),
      block_slice_ptr(src.bgo, b, 128, 2),
      static_cast<const float*>(block_slice_ptr(src.gi, b, 128, 4)),
      static_cast<const float*>(block_slice_ptr(src.bi, b, 128, 4)),
      static_cast<const float*>(block_slice_ptr(src.go, b, 128, 4)),
      static_cast<const float*>(block_slice_ptr(src.bo_ln, b, 128, 4)),
  };
}

inline RawTriAttnViews to_raw_ta(const AfmTaRawViews& src, int32_t b) noexcept {
  return {
      block_slice_ptr(src.wq, b, 128 * 128, 2),
      block_slice_ptr(src.wk, b, 128 * 128, 2),
      block_slice_ptr(src.wv, b, 128 * 128, 2),
      block_slice_ptr(src.wg, b, 128 * 128, 2),
      block_slice_ptr(src.wb, b, 4 * 128, 2),
      block_slice_ptr(src.gb, b, 128, 2),
      block_slice_ptr(src.wo, b, 128 * 128, 2),
      block_slice_ptr(src.bo, b, 128, 2),
      static_cast<const float*>(block_slice_ptr(src.gamma, b, 128, 4)),
      static_cast<const float*>(block_slice_ptr(src.beta, b, 128, 4)),
  };
}

#if TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
extern "C" {
uint64_t tc2_trunk_w7_mxfp8_sm120a_pt_packed_bytes();
uint64_t tc2_trunk_w7_mxfp8_sm120a_tm_packed_bytes();
Tc2Status tc2_trunk_w7_mxfp8_sm120a_warmup(int dev);
Tc2Status tc2_trunk_w17_mxfp8_sm120a_pt_quant_weights_batch(
    const void* const* bf16_sublayers, void* const* mxfp8_packed_outs,
    int n_layers, void* stream_v);
Tc2Status tc2_trunk_w17_mxfp8_sm120a_tm_quant_weights_batch(
    const void* const* bf16_sublayers, void* const* mxfp8_packed_outs,
    int n_layers, void* stream_v);
}

inline uint64_t mxfp8_align256(uint64_t x) noexcept { return (x + 255ULL) & ~255ULL; }

inline bool mxfp8_core_dev_cc120(int dev) noexcept {
  if (dev < 0) return false;
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return false;
  }
  return (maj * 10 + minr) >= 120;
}

using MxFp8CacheKey = std::tuple<int, uintptr_t, uint32_t, uint64_t>;

struct MxFp8CacheEntry {
  int dev = -1;
  uintptr_t bf16_slab_addr = 0;
  uint32_t num_blocks = 0;
  uint64_t slab_bytes = 0;
  uint64_t slab_epoch = 0;
  uint8_t* dev_buf = nullptr;
  uint64_t pt_stride = 0;
  uint64_t tm_stride = 0;
  uint64_t tm_offset = 0;
  uint64_t total_bytes = 0;
  uint64_t last_use = 0;
};

struct MxFp8CacheState {
  static constexpr size_t kMaxEntries = 64u;
  std::shared_mutex dispatch_mu;
  std::mutex mu;
  std::map<MxFp8CacheKey, MxFp8CacheEntry> entries;
  uint64_t use_clock = 0;
  std::atomic<uint64_t> quant_calls{0};
  std::atomic<uint64_t> total_bytes{0};
  std::atomic<uint64_t> entry_count{0};
  std::atomic<bool> warmed_dev[16]{};
};

inline MxFp8CacheState& mxfp8_cache_state() noexcept {
  static MxFp8CacheState s;
  return s;
}

inline bool mxfp8_cache_lookup_impl(
    int dev, const void* bf16_slab_base, uint32_t num_blocks, uint64_t slab_epoch,
    const void** out_pt_base, uint64_t* out_pt_stride,
    const void** out_tm_base, uint64_t* out_tm_stride) noexcept {
  if (!bf16_slab_base || num_blocks == 0u || slab_epoch == 0ULL) return false;
  auto& s = mxfp8_cache_state();
  std::lock_guard<std::mutex> lk(s.mu);
  auto it = s.entries.find(
      std::make_tuple(dev, reinterpret_cast<uintptr_t>(bf16_slab_base), num_blocks, slab_epoch));
  if (it == s.entries.end() || !it->second.dev_buf) return false;
  it->second.last_use = ++s.use_clock;
  if (out_pt_base) *out_pt_base = it->second.dev_buf;
  if (out_pt_stride) *out_pt_stride = it->second.pt_stride;
  if (out_tm_base) *out_tm_base = it->second.dev_buf + it->second.tm_offset;
  if (out_tm_stride) *out_tm_stride = it->second.tm_stride;
  return true;
}

inline void mxfp8_cache_sync_and_free_entry(MxFp8CacheEntry& e) noexcept {
  if (!e.dev_buf) return;
  int orig_dev = 0;
  const bool have_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);
  if (have_orig && e.dev >= 0 && e.dev != orig_dev) (void)cudaSetDevice(e.dev);
  (void)cudaDeviceSynchronize();
  (void)cudaFree(e.dev_buf);
  if (have_orig && e.dev >= 0 && e.dev != orig_dev) (void)cudaSetDevice(orig_dev);
  e.dev_buf = nullptr;
}

inline bool mxfp8_stream_capturing(cudaStream_t stream) noexcept {
  if (!stream) return false;
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) return true;
  return st != cudaStreamCaptureStatusNone;
}

inline Tc2Status mxfp8_cache_prepare_impl(
    int dev, uint64_t bf16_slab_addr, uint64_t slab_bytes,
    uint32_t arch_id, uint32_t num_blocks, uint64_t slab_epoch,
    cudaStream_t stream, bool explicit_f32_checked = false) noexcept {
  if (!fp8_env_enabled() && !fp8_run_auth_active()) return TC2_ERR_UNSUPPORTED_ARCH;
  if (!explicit_f32_checked && fp8_f16_acc_env_enabled_core()) return TC2_ERR_INVALID_ARG;
  if (dev < 0) dev = current_device_ordinal();
  if (arch_id != TC2_ARCH_SM120A || !mxfp8_core_dev_cc120(dev)) return TC2_OK;
  if (bf16_slab_addr == 0ULL || num_blocks == 0u ||
      num_blocks > TC2_MAX_EVOFORMER_BLOCKS || slab_epoch == 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t min_slab = wl_total_slab_bytes(arch_id, num_blocks);
  if (slab_bytes < min_slab) return TC2_ERR_INVALID_ARG;
  if (mxfp8_stream_capturing(stream)) return TC2_ERR_CAPTURE_UNSAFE;

  const uint64_t pt_stride = mxfp8_align256(tc2_trunk_w7_mxfp8_sm120a_pt_packed_bytes());
  const uint64_t tm_stride = mxfp8_align256(tc2_trunk_w7_mxfp8_sm120a_tm_packed_bytes());
  if (pt_stride == 0ULL || tm_stride == 0ULL) return TC2_ERR_CUDA;
  const uint64_t tm_offset = mxfp8_align256(static_cast<uint64_t>(num_blocks) * pt_stride);
  const uint64_t total_b = tm_offset + static_cast<uint64_t>(num_blocks) * 2ULL * tm_stride;

  auto& s = mxfp8_cache_state();
  const MxFp8CacheKey key = std::make_tuple(
      dev, static_cast<uintptr_t>(bf16_slab_addr), num_blocks, slab_epoch);
  std::lock_guard<std::mutex> lk(s.mu);
  auto it = s.entries.find(key);
  if (it != s.entries.end()) {
    if (it->second.dev_buf != nullptr && it->second.slab_bytes == slab_bytes) {
      it->second.last_use = ++s.use_clock;
      return TC2_OK;
    }
    return TC2_ERR_INVALID_ARG;
  }
  if (s.entries.size() >= MxFp8CacheState::kMaxEntries) return TC2_ERR_OOM;

  int orig_dev = 0;
  if (cudaGetDevice(&orig_dev) != cudaSuccess) return TC2_ERR_CUDA;
  if (dev != orig_dev && cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
  auto restore = [&]() noexcept -> bool {
    return (dev == orig_dev) || (cudaSetDevice(orig_dev) == cudaSuccess);
  };

  ScopedFp8RunAuth auth(true);
  if (dev >= 16 || !s.warmed_dev[dev].load(std::memory_order_acquire)) {
    const Tc2Status wst = tc2_trunk_w7_mxfp8_sm120a_warmup(dev);
    if (wst != TC2_OK) {
      (void)restore();
      return wst;
    }
    if (dev < 16) s.warmed_dev[dev].store(true, std::memory_order_release);
  }

  void* raw = nullptr;
  if (cudaMalloc(&raw, static_cast<size_t>(total_b)) != cudaSuccess || !raw) {
    (void)restore();
    return TC2_ERR_OOM;
  }
  uint8_t* dev_buf = static_cast<uint8_t*>(raw);

  const auto* slab_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(bf16_slab_addr));
  const void* pt_src[TC2_MAX_EVOFORMER_BLOCKS]{};
  void* pt_dst[TC2_MAX_EVOFORMER_BLOCKS]{};
  const void* tm_src[2u * TC2_MAX_EVOFORMER_BLOCKS]{};
  void* tm_dst[2u * TC2_MAX_EVOFORMER_BLOCKS]{};
  for (uint32_t b = 0; b < num_blocks; ++b) {
    const Tc2BlockWeightOffsets o = wl_compute_block_offsets(arch_id, num_blocks, b);
    pt_src[b] = slab_base + o.pair_trans.offset;
    pt_dst[b] = dev_buf + static_cast<uint64_t>(b) * pt_stride;
    tm_src[b * 2u + 0u] = slab_base + o.trimul_out.offset;
    tm_dst[b * 2u + 0u] = dev_buf + tm_offset + static_cast<uint64_t>(b * 2u + 0u) * tm_stride;
    tm_src[b * 2u + 1u] = slab_base + o.trimul_in.offset;
    tm_dst[b * 2u + 1u] = dev_buf + tm_offset + static_cast<uint64_t>(b * 2u + 1u) * tm_stride;
  }

  Tc2Status qst = tc2_trunk_w17_mxfp8_sm120a_pt_quant_weights_batch(
      pt_src, pt_dst, static_cast<int>(num_blocks), stream);
  if (qst == TC2_OK) {
    qst = tc2_trunk_w17_mxfp8_sm120a_tm_quant_weights_batch(
        tm_src, tm_dst, static_cast<int>(num_blocks * 2u), stream);
  }
  if (qst == TC2_OK && cudaStreamSynchronize(stream) != cudaSuccess) {
    qst = TC2_ERR_CUDA;
  }
  if (qst != TC2_OK) {
    (void)cudaFree(dev_buf);
    (void)restore();
    return qst;
  }
  if (!restore()) {
    (void)cudaFree(dev_buf);
    return TC2_ERR_CUDA;
  }

  MxFp8CacheEntry entry{};
  entry.dev = dev;
  entry.bf16_slab_addr = static_cast<uintptr_t>(bf16_slab_addr);
  entry.num_blocks = num_blocks;
  entry.slab_bytes = slab_bytes;
  entry.slab_epoch = slab_epoch;
  entry.dev_buf = dev_buf;
  entry.pt_stride = pt_stride;
  entry.tm_stride = tm_stride;
  entry.tm_offset = tm_offset;
  entry.total_bytes = total_b;
  entry.last_use = ++s.use_clock;
  s.total_bytes.fetch_add(total_b, std::memory_order_relaxed);
  s.entries.emplace(key, entry);
  s.entry_count.store(static_cast<uint64_t>(s.entries.size()), std::memory_order_release);
  s.quant_calls.fetch_add(1ULL, std::memory_order_relaxed);
  return TC2_OK;
}

inline bool mxfp8_f16_acc_forbidden(int dev, uint32_t arch_id, uint32_t run_flags) noexcept {
  const bool explicit_rf = (run_flags & TC2_RUNFLAG_EXPLICIT) != 0u;
  const bool want_fp8 = explicit_rf ? ((run_flags & TC2_RUNFLAG_FP8) != 0u) : fp8_env_enabled();
  if (!want_fp8 || arch_id != TC2_ARCH_SM120A || !mxfp8_core_dev_cc120(dev)) return false;
  return explicit_rf
             ? ((run_flags & TC2_RUNFLAG_FP8_F16_ACC) != 0u)
             : fp8_f16_acc_env_enabled_core();
}

struct ScopedMxFp8DispatchLock {
  std::shared_lock<std::shared_mutex> lk;
  ScopedMxFp8DispatchLock() noexcept : lk(mxfp8_cache_state().dispatch_mu) {}
};

inline Tc2Status mxfp8_cache_maybe_ensure_eager(
    int dev, uint32_t arch_id, const void* slab_p, uint64_t slab_b,
    uint32_t num_blocks, cudaStream_t stream, const Tc2TrunkRunParams& rp) noexcept {
  const bool explicit_rf = (rp.run_flags & TC2_RUNFLAG_EXPLICIT) != 0u;
  const bool want_fp8 = explicit_rf ? ((rp.run_flags & TC2_RUNFLAG_FP8) != 0u) : fp8_env_enabled();
  if (!want_fp8 || arch_id != TC2_ARCH_SM120A || !mxfp8_core_dev_cc120(dev)) return TC2_OK;
  if (mxfp8_f16_acc_forbidden(dev, arch_id, rp.run_flags)) return TC2_ERR_INVALID_ARG;
  if (rp.mxfp8_slab_epoch == 0ULL) return TC2_ERR_INVALID_ARG;
  const void* dummy_pt = nullptr;
  if (mxfp8_cache_lookup_impl(
          dev, slab_p, num_blocks, rp.mxfp8_slab_epoch, &dummy_pt, nullptr, nullptr, nullptr)) {
    return TC2_OK;
  }
  if (mxfp8_stream_capturing(stream)) return TC2_ERR_CAPTURE_UNSAFE;
  ScopedFp8RunAuth auth(explicit_rf && ((rp.run_flags & TC2_RUNFLAG_FP8) != 0u));
  return mxfp8_cache_prepare_impl(
      dev, reinterpret_cast<uintptr_t>(slab_p), slab_b, arch_id, num_blocks,
      rp.mxfp8_slab_epoch, stream, /*explicit_f32_checked=*/explicit_rf);
}

static const bool g_mxfp8_lookup_registered =
    (tc2_register_mxfp8_weight_cache_lookup(&mxfp8_cache_lookup_impl), true);
#else
[[maybe_unused]] inline Tc2Status mxfp8_cache_maybe_ensure_eager(
    int, uint32_t, const void*, uint64_t, uint32_t, cudaStream_t, const Tc2TrunkRunParams&) noexcept {
  return TC2_OK;
}
struct ScopedMxFp8DispatchLock {};
#endif
#endif  // AFM_CORE_HAS_CUDA

}  // namespace
}  // namespace tc2::trunk

// ---------------------------------------------------------------------------
// Exported afm_core_* C-ABI entrypoints (matching afm_core.ver)
// ---------------------------------------------------------------------------
extern "C" {

AFM_EXPORT uint32_t afm_core_api_version(void) {
  return AFM_CORE_API_VERSION;
}

AFM_EXPORT uint32_t afm_core_compiled_arch_id(void) {
  return static_cast<uint32_t>(TC2_ARCH_ID);
}

AFM_EXPORT const char* afm_core_status_str(Tc2Status status) {
  return tc2_trunk_status_str(status);
}

AFM_EXPORT uint64_t afm_core_weight_slab_bytes(uint32_t arch_id, uint32_t num_blocks) {
  return tc2::trunk::wl_total_slab_bytes(arch_id, num_blocks);
}

AFM_EXPORT uint64_t afm_core_block_weight_bytes(uint32_t arch_id) {
  return tc2::trunk::wl_block_bytes(arch_id);
}

AFM_EXPORT uint64_t afm_core_weight_data_offset(uint32_t num_blocks) {
  return tc2::trunk::wl_data_offset(num_blocks);
}

AFM_EXPORT Tc2Status afm_core_sm_weight_slab_bytes(uint64_t* out_bytes) {
  if (!out_bytes) return TC2_ERR_INVALID_ARG;
  Tc2SmDims qd{};
  qd.L = 64u;
  qd.num_layers = 8u;
  qd.c_s = TC2_SM_C_S;
  qd.c_z = TC2_SM_C_Z;
  qd.num_head = TC2_SM_H;
  qd.eps = 1e-5f;
  qd.position_scale = 20.0f;
  Tc2SmSizes qsz{};
  const Tc2Status st = tc2_trunk_sm_query_sizes(&qd, &qsz);
  if (st != TC2_OK) return st;
  *out_bytes = qsz.weight_slab_bytes;
  return TC2_OK;
}

AFM_EXPORT uint64_t afm_core_extra_scratch_bytes(uint32_t L, uint32_t N_msa, uint32_t mode) {
  uint64_t out = 0;
  if (!tc2::trunk::compute_harness_extra_scratch_bytes_checked(
          static_cast<uint32_t>(TC2_ARCH_ID), L, N_msa ? N_msa : 1u, mode, &out)) {
    return 0;
  }
  return out;
}

AFM_EXPORT Tc2Status afm_core_meta(
    uint32_t arch_id,
    uint32_t num_blocks,
    uint32_t* out_abi_ver,
    uint32_t* out_arch_id,
    uint64_t* out_caps,
    uint64_t* out_slab_bytes,
    int32_t* out_num_sms) {
  const Tc2ArchOps* ops = nullptr;
  const Tc2Status st = tc2_trunk_get_arch_ops(arch_id, &ops);
  if (st != TC2_OK || !ops) return st;
  if (out_abi_ver) *out_abi_ver = TC2_TRUNK_ABI_VERSION;
  if (out_arch_id) *out_arch_id = ops->arch_id;
  if (out_caps) *out_caps = ops->fusion_caps;
  if (out_slab_bytes) {
    *out_slab_bytes = tc2::trunk::wl_total_slab_bytes(arch_id, num_blocks);
  }
  if (out_num_sms) {
    *out_num_sms = tc2::trunk::query_sm_count(tc2::trunk::current_device_ordinal());
  }
  return TC2_OK;
}

AFM_EXPORT Tc2Status afm_core_extra_msa_plan_sizes(
    uint32_t arch_id,
    uint32_t L,
    uint32_t n_extra,
    uint32_t preset,
    uint64_t* out_tape_bytes,
    uint64_t* out_scratch_bytes) {
  return afm_core_extra_msa_plan_sizes_v2(
      arch_id, L, n_extra, preset, 1u, out_tape_bytes, out_scratch_bytes);
}

AFM_EXPORT Tc2Status afm_core_extra_msa_plan_sizes_v2(
    uint32_t arch_id,
    uint32_t L,
    uint32_t n_extra,
    uint32_t preset,
    uint8_t opm_first,
    uint64_t* out_tape_bytes,
    uint64_t* out_scratch_bytes) {
  if (!out_tape_bytes || !out_scratch_bytes || opm_first > 1u) return TC2_ERR_INVALID_ARG;
  Tc2Status st = TC2_OK;
  const Tc2TapePlan* plan =
      tc2::trunk::get_cached_extra_plan(arch_id, L, n_extra, preset, &st, opm_first);
  if (!plan || st != TC2_OK) return (st != TC2_OK) ? st : TC2_ERR_INVALID_ARG;
  uint64_t sc = 0;
  st = tc2_trunk_extra_msa_scratch_bytes(L, n_extra, plan, &sc);
  if (st != TC2_OK) return st;
  *out_tape_bytes = (preset == TC2_TAPE_TIER_0_NONE) ? 0ULL : plan->total_tape_bytes;
  *out_scratch_bytes = sc;
  return TC2_OK;
}

AFM_EXPORT Tc2Status afm_core_check_full_evo_slab(
    Tc2StreamHandle stream,
    const void* slab_ptr,
    uint64_t slab_bytes,
    uint64_t need_bytes,
    int32_t slab_is_full_evo) {
  if (slab_bytes != need_bytes) return TC2_ERR_INVALID_ARG;
  if (!tc2::trunk::ptr_aligned(slab_ptr, TC2_WEIGHT_SLAB_ALIGN)) return TC2_ERR_INVALID_ARG;
  if (slab_is_full_evo != 1) return TC2_ERR_INVALID_ARG;
#if AFM_CORE_HAS_CUDA
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &cap) != cudaSuccess) {
    return TC2_ERR_CUDA;
  }
#else
  (void)stream;
#endif
  return TC2_OK;
}

AFM_EXPORT Tc2Status afm_core_warmup_dev(int dev) {
#if AFM_CORE_HAS_CUDA
  if (dev < 0) dev = tc2::trunk::current_device_ordinal();
  int orig_dev = 0;
  if (cudaGetDevice(&orig_dev) != cudaSuccess) return TC2_ERR_CUDA;
  if (dev != orig_dev && cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
  Tc2Status st = TC2_OK;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  st = tc2::trunk::tc2_sm90a_warmup_all(dev);
  if (st == TC2_OK) st = tc2::trunk::tc2_w5_warmup_arch_device(dev, nullptr);
#else
  st = tc2::trunk::tc2_sm120a_triattn_warmup(dev);
  if (st == TC2_OK) st = tc2::trunk::tc2_w5_warmup_arch_device(dev, nullptr);
#endif
  if (st == TC2_OK && tc2::trunk::fp8_env_enabled()) {
    st = tc2::trunk::tc2_w6_warmup_fp8_device(dev);
  }
  const cudaError_t rest = (dev != orig_dev) ? cudaSetDevice(orig_dev) : cudaSuccess;
  if (st != TC2_OK) return st;
  return (rest == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
#else
  (void)dev;
  return TC2_OK;
#endif
}

AFM_EXPORT Tc2Status afm_core_warmup_blas(
    Tc2StreamHandle stream, void* cublas_ws, uint64_t cublas_ws_bytes) {
  if (!cublas_ws || cublas_ws_bytes < TC2_CUBLAS_WS_BYTES) return TC2_ERR_INVALID_ARG;
#if AFM_CORE_HAS_CUDA
  if (tc2::trunk::fp8_env_enabled()) {
    const Tc2Status fp8_st = tc2::trunk::tc2_w6_warmup_fp8_device(tc2::trunk::current_device_ordinal());
    if (fp8_st != TC2_OK) return fp8_st;
  }
#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  if (!stream) return TC2_ERR_INVALID_ARG;
  return tc2::trunk::tc2_w5_warmup_blas_device(cublas_ws, cublas_ws_bytes, stream);
#else
  (void)stream;
  return tc2_trunk_msa_opm_warmup(tc2::trunk::current_device_ordinal());
#endif
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_warmup_aux(
    Tc2StreamHandle stream, void* cublas_ws, uint64_t cublas_ws_bytes) {
  if (!cublas_ws || cublas_ws_bytes < TC2_CUBLAS_WS_BYTES) return TC2_ERR_INVALID_ARG;
#if AFM_CORE_HAS_CUDA
  const int dev = tc2::trunk::current_device_ordinal();
  Tc2Status st = tc2_trunk_tmpl64_warmup(dev, cublas_ws, cublas_ws_bytes, stream);
  if (st != TC2_OK) return st;
  const bool use_legacy_sm = tc2::trunk::sm_legacy_enabled();
  st = use_legacy_sm ? tc2_trunk_sm_warmup(dev) : tc2_trunk_sm_mf_warmup(dev);
  if (st != TC2_OK) return st;
  if (!use_legacy_sm) {
    // Also warm legacy SM so runtime use_tf32_gemm=1 delegation stays capture-safe.
    st = tc2_trunk_sm_warmup(dev);
  }
  if (st == TC2_OK && tc2::trunk::fp8_env_enabled()) {
    st = tc2::trunk::tc2_w6_warmup_fp8_device(dev);
  }
  return st;
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_pack_evo_slab(
    Tc2StreamHandle stream, const AfmEvoSlabPackArgs* args, uint8_t is_full_evo) {
  if (!args || !args->out_slab) return TC2_ERR_INVALID_ARG;
  if (args->num_blocks == 0u || args->num_blocks > TC2_MAX_EVOFORMER_BLOCKS) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  const uint32_t aid = args->arch_id;
  const uint32_t nb = args->num_blocks;
  const uint64_t need = tc2::trunk::wl_total_slab_bytes(aid, nb);
  if (args->out_slab_bytes != need) return TC2_ERR_INVALID_ARG;

  const Tc2ArchOps* ops = nullptr;
  Tc2Status st = tc2_trunk_get_arch_ops(aid, &ops);
  if (st != TC2_OK || !ops || !ops->pack_evo_block) {
    return (st != TC2_OK) ? st : TC2_ERR_UNSUPPORTED_ARCH;
  }

  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.device_ordinal = static_cast<uint32_t>(tc2::trunk::current_device_ordinal());
  ctx.arch_id = aid;

  Tc2Dims dims{};
  dims.C_z = 128u;
  dims.C_m = 256u;
  dims.N_blocks = nb;

  for (int32_t b = 0; b < static_cast<int32_t>(nb); ++b) {
    tc2::trunk::RawEvoBlockViews rv{};
    rv.tm_out = tc2::trunk::to_raw_tm(args->tm_out, b);
    rv.tm_in = tc2::trunk::to_raw_tm(args->tm_in, b);
    rv.ta_start = tc2::trunk::to_raw_ta(args->ta_start, b);
    rv.ta_end = tc2::trunk::to_raw_ta(args->ta_end, b);
    if (is_full_evo != 0u) {
      rv.opm = {
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->opm_ln_s, b, 256, 4)),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->opm_ln_o, b, 256, 4)),
          tc2::trunk::block_slice_ptr(args->opm_lw, b, 256 * 32, 2),
          tc2::trunk::block_slice_ptr(args->opm_rw, b, 256 * 32, 2),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->opm_lb, b, 32, 4)),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->opm_rb, b, 32, 4)),
          tc2::trunk::block_slice_ptr(args->opm_ow, b, 32 * 32 * 128, 2),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->opm_ob, b, 128, 4)),
      };
      rv.msa_row = {
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mr_ln_ms, b, 256, 4)),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mr_ln_mo, b, 256, 4)),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mr_ln_zs, b, 128, 4)),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mr_ln_zo, b, 128, 4)),
          tc2::trunk::block_slice_ptr(args->mr_qkvg, b, 4 * 256 * 256, 2),
          tc2::trunk::block_slice_ptr(args->mr_feat2d, b, 128 * 8, 2),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mr_gb, b, 256, 4)),
          tc2::trunk::block_slice_ptr(args->mr_wo, b, 256 * 256, 2),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mr_bo, b, 256, 4)),
      };
      rv.msa_col = {
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mc_ln_ms, b, 256, 4)),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mc_ln_mo, b, 256, 4)),
          nullptr, nullptr,
          tc2::trunk::block_slice_ptr(args->mc_qkvg, b, 4 * 256 * 256, 2),
          nullptr,
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mc_gb, b, 256, 4)),
          tc2::trunk::block_slice_ptr(args->mc_wo, b, 256 * 256, 2),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mc_bo, b, 256, 4)),
      };
      rv.msa_trans = {
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mt_ln_s, b, 256, 4)),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mt_ln_o, b, 256, 4)),
          tc2::trunk::block_slice_ptr(args->mt_w1, b, 256 * 1024, 2),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mt_b1, b, 1024, 4)),
          tc2::trunk::block_slice_ptr(args->mt_w2, b, 1024 * 256, 2),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->mt_b2, b, 256, 4)),
      };
      rv.pair_trans = {
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->pt_ln_s, b, 128, 4)),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->pt_ln_o, b, 128, 4)),
          tc2::trunk::block_slice_ptr(args->pt_w1, b, 128 * 512, 2),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->pt_b1, b, 512, 4)),
          tc2::trunk::block_slice_ptr(args->pt_w2, b, 512 * 128, 2),
          static_cast<const float*>(tc2::trunk::block_slice_ptr(args->pt_b2, b, 128, 4)),
      };
    }

    Tc2PackBlockArgs pargs{};
    pargs.ctx = &ctx;
    pargs.dims = &dims;
    pargs.raw_params_ptr = &rv;
    pargs.raw_params_bytes = sizeof(rv);
    pargs.out_slab_base = args->out_slab;
    pargs.out_slab_bytes = args->out_slab_bytes;
    pargs.block_index = static_cast<uint32_t>(b);
    st = ops->pack_evo_block(&pargs);
    if (st != TC2_OK) return st;
  }

  Tc2WeightSlabHeader hdr{};
  hdr.magic = TC2_WEIGHT_SLAB_MAGIC;
  hdr.abi_version = TC2_TRUNK_ABI_VERSION;
  hdr.arch_id = aid;
  hdr.num_blocks = nb;
  hdr.alignment = TC2_WEIGHT_SLAB_ALIGN;
  hdr.total_bytes = need;
  hdr.weight_fingerprint_u64 =
      (static_cast<uint64_t>(args->fp_hi) << 32) | static_cast<uint64_t>(args->fp_lo);
  hdr.blocks_table_offset = tc2::trunk::wl_table_offset();
  hdr.data_offset = tc2::trunk::wl_data_offset(nb);
  hdr.flags = TC2_WFLAG_HALF_SWAPPED_INCOMING | TC2_WFLAG_PRETRANSPOSED_BWD |
              TC2_WFLAG_BF16_GEMMS | TC2_WFLAG_FP32_LN_BIAS | TC2_WFLAG_ZERO_FP32_GEMM_DUP |
              ((is_full_evo != 0u) ? static_cast<uint32_t>(TC2_WFLAG_FULL_EVO) : 0u);
  return tc2::trunk::tc2_trunk_write_slab_header_async(args->out_slab, hdr, nullptr, 0, stream);
#else
  (void)stream;
  (void)is_full_evo;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_pack_extra_msa_slab(
    Tc2StreamHandle stream, const AfmEvoSlabPackArgs* args) {
  if (!args || !args->out_slab || !args->opm_ob || !args->dummy_bf16 || !args->dummy_f32) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->num_blocks == 0u || args->num_blocks > TC2_MAX_EXTRA_MSA_BLOCKS) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  const uint32_t aid = args->arch_id;
  const uint32_t nb = args->num_blocks;
  const uint64_t need = tc2::trunk::wl_total_slab_bytes(aid, nb);
  if (args->out_slab_bytes != need) return TC2_ERR_INVALID_ARG;

  const Tc2ArchOps* ops = nullptr;
  Tc2Status st = tc2_trunk_get_arch_ops(aid, &ops);
  if (st != TC2_OK || !ops || !ops->pack_evo_block) {
    return (st != TC2_OK) ? st : TC2_ERR_UNSUPPORTED_ARCH;
  }

  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.device_ordinal = static_cast<uint32_t>(tc2::trunk::current_device_ordinal());
  ctx.arch_id = aid;
  Tc2Dims dims{};
  dims.C_z = 128u;
  dims.C_m = 256u;
  dims.N_blocks = nb;
  const void* zbf = args->dummy_bf16;
  const float* zf = args->dummy_f32;

  for (int32_t b = 0; b < static_cast<int32_t>(nb); ++b) {
    tc2::trunk::RawEvoBlockViews rv{};
    rv.tm_out = tc2::trunk::to_raw_tm(args->tm_out, b);
    rv.tm_in = tc2::trunk::to_raw_tm(args->tm_in, b);
    rv.ta_start = tc2::trunk::to_raw_ta(args->ta_start, b);
    rv.ta_end = tc2::trunk::to_raw_ta(args->ta_end, b);
    rv.opm = {
        zf, zf, zbf, zbf, zf, zf, zbf,
        static_cast<const float*>(tc2::trunk::block_slice_ptr(args->opm_ob, b, 128, 4)),
    };
    rv.msa_row = {zf, zf, zf, zf, zbf, zbf, zf, zbf, zf};
    rv.msa_col = {zf, zf, nullptr, nullptr, zbf, nullptr, zf, zbf, zf};
    rv.msa_trans = {zf, zf, zbf, zf, zbf, zf};
    rv.pair_trans = {
        static_cast<const float*>(tc2::trunk::block_slice_ptr(args->pt_ln_s, b, 128, 4)),
        static_cast<const float*>(tc2::trunk::block_slice_ptr(args->pt_ln_o, b, 128, 4)),
        tc2::trunk::block_slice_ptr(args->pt_w1, b, 128 * 512, 2),
        static_cast<const float*>(tc2::trunk::block_slice_ptr(args->pt_b1, b, 512, 4)),
        tc2::trunk::block_slice_ptr(args->pt_w2, b, 512 * 128, 2),
        static_cast<const float*>(tc2::trunk::block_slice_ptr(args->pt_b2, b, 128, 4)),
    };
    Tc2PackBlockArgs pargs{};
    pargs.ctx = &ctx;
    pargs.dims = &dims;
    pargs.raw_params_ptr = &rv;
    pargs.raw_params_bytes = sizeof(rv);
    pargs.out_slab_base = args->out_slab;
    pargs.out_slab_bytes = need;
    pargs.block_index = static_cast<uint32_t>(b);
    st = ops->pack_evo_block(&pargs);
    if (st != TC2_OK) return st;
  }

  // Matches aux_evo_engine.cpp kAllowedHdrFlags (no TC2_WFLAG_FULL_EVO).
  Tc2WeightSlabHeader hdr{};
  hdr.magic = TC2_WEIGHT_SLAB_MAGIC;
  hdr.abi_version = TC2_TRUNK_ABI_VERSION;
  hdr.arch_id = aid;
  hdr.num_blocks = nb;
  hdr.alignment = TC2_WEIGHT_SLAB_ALIGN;
  hdr.total_bytes = need;
  hdr.blocks_table_offset = tc2::trunk::wl_table_offset();
  hdr.data_offset = tc2::trunk::wl_data_offset(nb);
  hdr.flags = TC2_WFLAG_HALF_SWAPPED_INCOMING | TC2_WFLAG_PRETRANSPOSED_BWD |
              TC2_WFLAG_BF16_GEMMS | TC2_WFLAG_FP32_LN_BIAS | TC2_WFLAG_ZERO_FP32_GEMM_DUP;
  return tc2::trunk::tc2_trunk_write_slab_header_async(args->out_slab, hdr, nullptr, 0, stream);
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_pack_tmpl64_slab(
    Tc2StreamHandle stream, const AfmTmpl64SlabPackArgs* args) {
  if (!args || !args->out_slab) return TC2_ERR_INVALID_ARG;
  if (args->num_blocks == 0u || args->num_blocks > TC2_MAX_TEMPLATE_BLOCKS) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t need =
      static_cast<uint64_t>(args->num_blocks) * tc2::trunk::kTmpl64BlkBytes +
      tc2::trunk::kTmpl64TailBytes;
  if (args->out_slab_bytes != need) return TC2_ERR_INVALID_ARG;
#if AFM_CORE_HAS_CUDA
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  uint8_t* dst = static_cast<uint8_t*>(args->out_slab);
  if (cudaMemsetAsync(dst, 0, static_cast<size_t>(need), cu_stream) != cudaSuccess) {
    return TC2_ERR_CUDA;
  }
  auto cp = [&](uint64_t off, const void* src, size_t nbytes) -> bool {
    return cudaMemcpyAsync(dst + off, src, nbytes, cudaMemcpyDeviceToDevice, cu_stream) == cudaSuccess;
  };
  for (int32_t b = 0; b < static_cast<int32_t>(args->num_blocks); ++b) {
    const uint64_t blk = static_cast<uint64_t>(b) * tc2::trunk::kTmpl64BlkBytes;
    const auto pack_tm = [&](uint64_t base, const AfmTmpl64TmRawViews& tm) {
      constexpr uint64_t c_off = 512ULL + 16384ULL + 512ULL + 16384ULL + 512ULL;
      return cp(base + 0ULL, tc2::trunk::block_slice_ptr(tm.ln_is, b, 64, 4), 256) &&
             cp(base + 256ULL, tc2::trunk::block_slice_ptr(tm.ln_io, b, 64, 4), 256) &&
             cp(base + 512ULL, tc2::trunk::block_slice_ptr(tm.wp, b, 64 * 128, 2), 16384) &&
             cp(base + 512ULL + 16384ULL, tc2::trunk::block_slice_ptr(tm.bp, b, 128, 4), 512) &&
             cp(base + 512ULL + 16384ULL + 512ULL, tc2::trunk::block_slice_ptr(tm.wg, b, 64 * 128, 2), 16384) &&
             cp(base + 512ULL + 16384ULL + 512ULL + 16384ULL, tc2::trunk::block_slice_ptr(tm.bg, b, 128, 4), 512) &&
             cp(base + c_off, tc2::trunk::block_slice_ptr(tm.ln_cs, b, 64, 4), 256) &&
             cp(base + c_off + 256ULL, tc2::trunk::block_slice_ptr(tm.ln_co, b, 64, 4), 256) &&
             cp(base + c_off + 512ULL, tc2::trunk::block_slice_ptr(tm.wo, b, 64 * 64, 2), 8192) &&
             cp(base + c_off + 512ULL + 8192ULL, tc2::trunk::block_slice_ptr(tm.bo, b, 64, 4), 256) &&
             cp(base + c_off + 512ULL + 8192ULL + 256ULL, tc2::trunk::block_slice_ptr(tm.wgo, b, 64 * 64, 2), 8192) &&
             cp(base + c_off + 512ULL + 8192ULL + 256ULL + 8192ULL, tc2::trunk::block_slice_ptr(tm.bgo, b, 64, 4), 256);
    };
    const auto pack_ta = [&](uint64_t base, const AfmTmpl64TaRawViews& ta) {
      return cp(base + 0ULL, tc2::trunk::block_slice_ptr(ta.ln_s, b, 64, 4), 256) &&
             cp(base + 256ULL, tc2::trunk::block_slice_ptr(ta.ln_o, b, 64, 4), 256) &&
             cp(base + 512ULL, tc2::trunk::block_slice_ptr(ta.wqkvg, b, 64 * 256, 2), 32768) &&
             cp(base + 512ULL + 32768ULL, tc2::trunk::block_slice_ptr(ta.wb, b, 64 * 4, 2), 512) &&
             cp(base + 512ULL + 32768ULL + 512ULL, tc2::trunk::block_slice_ptr(ta.bg, b, 64, 4), 256) &&
             cp(base + 512ULL + 32768ULL + 512ULL + 256ULL, tc2::trunk::block_slice_ptr(ta.wo, b, 64 * 64, 2), 8192) &&
             cp(base + 512ULL + 32768ULL + 512ULL + 256ULL + 8192ULL, tc2::trunk::block_slice_ptr(ta.bo, b, 64, 4), 256);
    };
    const uint64_t pt_base = blk + 2ULL * tc2::trunk::kTm64Bytes + 2ULL * tc2::trunk::kTa64Bytes;
    const bool ok =
        pack_tm(blk, args->tm_out) &&
        pack_tm(blk + tc2::trunk::kTm64Bytes, args->tm_in) &&
        pack_ta(blk + 2ULL * tc2::trunk::kTm64Bytes, args->ta_start) &&
        pack_ta(blk + 2ULL * tc2::trunk::kTm64Bytes + tc2::trunk::kTa64Bytes, args->ta_end) &&
        cp(pt_base + 0ULL, tc2::trunk::block_slice_ptr(args->pt_ln_s, b, 64, 4), 256) &&
        cp(pt_base + 256ULL, tc2::trunk::block_slice_ptr(args->pt_ln_o, b, 64, 4), 256) &&
        cp(pt_base + 512ULL, tc2::trunk::block_slice_ptr(args->pt_w1, b, 64 * 128, 2), 16384) &&
        cp(pt_base + 512ULL + 16384ULL, tc2::trunk::block_slice_ptr(args->pt_b1, b, 128, 4), 512) &&
        cp(pt_base + 512ULL + 16384ULL + 512ULL, tc2::trunk::block_slice_ptr(args->pt_w2, b, 128 * 64, 2), 16384) &&
        cp(pt_base + 512ULL + 16384ULL + 512ULL + 16384ULL, tc2::trunk::block_slice_ptr(args->pt_b2, b, 64, 4), 256);
    if (!ok) return TC2_ERR_CUDA;
  }
  const uint64_t t_base = static_cast<uint64_t>(args->num_blocks) * tc2::trunk::kTmpl64BlkBytes;
  if (!cp(t_base + 0ULL, args->out_ln_s, 256) ||
      !cp(t_base + 256ULL, args->out_ln_o, 256) ||
      !cp(t_base + 512ULL, args->out_w, 16384) ||
      !cp(t_base + 512ULL + 16384ULL, args->out_b, 512)) {
    return TC2_ERR_CUDA;
  }
  return TC2_OK;
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_pack_sm_slab(
    Tc2StreamHandle stream, const AfmSmSlabPackArgs* args) {
  if (!args || !args->out_slab) return TC2_ERR_INVALID_ARG;
#if AFM_CORE_HAS_CUDA
  Tc2SmRawParams raw{};
  raw.single_ln_scale = args->single_ln_scale;
  raw.single_ln_offset = args->single_ln_offset;
  raw.init_proj_w = args->init_proj_w;
  raw.init_proj_b = args->init_proj_b;
  raw.pair_ln_scale = args->pair_ln_scale;
  raw.pair_ln_offset = args->pair_ln_offset;
  raw.attn2d_w = args->attn2d_w;
  raw.attn2d_b = args->attn2d_b;
  raw.raw_point_weights = args->raw_point_weights;
  raw.q_scalar_w = args->q_scalar_w;
  raw.k_scalar_w = args->k_scalar_w;
  raw.v_scalar_w = args->v_scalar_w;
  raw.q_point_w = args->q_point_w;
  raw.q_point_b = args->q_point_b;
  raw.k_point_w = args->k_point_w;
  raw.k_point_b = args->k_point_b;
  raw.v_point_w = args->v_point_w;
  raw.v_point_b = args->v_point_b;
  raw.out_proj_w = args->out_proj_w;
  raw.out_proj_b = args->out_proj_b;
  raw.attn_ln_scale = args->attn_ln_scale;
  raw.attn_ln_offset = args->attn_ln_offset;
  for (int i = 0; i < 3; ++i) {
    raw.trans_w[i] = args->trans_w[i];
    raw.trans_b[i] = args->trans_b[i];
  }
  raw.trans_ln_scale = args->trans_ln_scale;
  raw.trans_ln_offset = args->trans_ln_offset;
  raw.quat_w = args->quat_w;
  raw.quat_b = args->quat_b;
  raw.sc_in0_w = args->sc_in0_w;
  raw.sc_in0_b = args->sc_in0_b;
  raw.sc_in1_w = args->sc_in1_w;
  raw.sc_in1_b = args->sc_in1_b;
  raw.sc_r1a_w = args->sc_r1a_w;
  raw.sc_r1a_b = args->sc_r1a_b;
  raw.sc_r1b_w = args->sc_r1b_w;
  raw.sc_r1b_b = args->sc_r1b_b;
  raw.sc_r2a_w = args->sc_r2a_w;
  raw.sc_r2a_b = args->sc_r2a_b;
  raw.sc_r2b_w = args->sc_r2b_w;
  raw.sc_r2b_b = args->sc_r2b_b;
  raw.sc_ang_w = args->sc_ang_w;
  raw.sc_ang_b = args->sc_ang_b;

  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.device_ordinal = static_cast<uint32_t>(tc2::trunk::current_device_ordinal());
  ctx.arch_id = static_cast<uint32_t>(TC2_ARCH_ID);
  const Tc2Status st = tc2_trunk_sm_pack_weights(&ctx, &raw, args->out_slab, args->out_slab_bytes);
  if (st != TC2_OK) return st;
  if (args->q_scalar_b || args->k_scalar_b || args->v_scalar_b) {
    if (!args->q_scalar_b || !args->k_scalar_b || !args->v_scalar_b ||
        !tc2::trunk::ptr_aligned(args->q_scalar_b, 4ULL) ||
        !tc2::trunk::ptr_aligned(args->k_scalar_b, 4ULL) ||
        !tc2::trunk::ptr_aligned(args->v_scalar_b, 4ULL)) {
      return TC2_ERR_INVALID_ARG;
    }
    Tc2SmWeightOffsets wo{};
    if (!tc2::trunk::sm_build_weight_offsets(&wo)) return TC2_ERR_OVERFLOW;
    uint8_t* dst = static_cast<uint8_t*>(args->out_slab) + wo.qkv_all_b;
    constexpr size_t kSegBytes = static_cast<size_t>(TC2_SM_S_DIM) * sizeof(float);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (cudaMemcpyAsync(dst + 0 * kSegBytes, args->q_scalar_b, kSegBytes,
                        cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess ||
        cudaMemcpyAsync(dst + 1 * kSegBytes, args->k_scalar_b, kSegBytes,
                        cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess ||
        cudaMemcpyAsync(dst + 2 * kSegBytes, args->v_scalar_b, kSegBytes,
                        cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
      return TC2_ERR_CUDA;
    }
  }
  return TC2_OK;
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_evo_fwd(Tc2StreamHandle stream, const AfmEvoFwdArgs* args) {
  if (!args || !args->z_in || !args->z_out || !args->seq_mask_u8 || !args->slab ||
      !args->scratch_ws || !args->cublas_ws) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  const bool full = (args->is_full_evo != 0u);
  const bool raw_blk = (args->raw_block_payload != 0u);
  const bool inc_pt = (args->include_pair_trans != 0u);
  if (args->raw_block_payload > 1u || args->include_pair_trans > 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((raw_blk || inc_pt) && full) return TC2_ERR_INVALID_ARG;
  const bool save = (args->save_for_bwd != 0u);
  const bool use_drop = (args->use_dropout != 0u);
  const uint32_t L = args->L;
  const uint32_t S = full ? args->N_msa : 1u;
  const uint32_t aid = args->arch_id;
  const uint32_t nb = args->num_blocks;
  if (nb == 0u || nb > TC2_MAX_EVOFORMER_BLOCKS) return TC2_ERR_INVALID_ARG;
  if (raw_blk && nb != 1u) return TC2_ERR_INVALID_ARG;
  if ((reinterpret_cast<uintptr_t>(args->slab) % TC2_WEIGHT_SLAB_ALIGN) != 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t expected_slab =
      raw_blk ? tc2::trunk::wl_block_bytes(aid) : afm_core_weight_slab_bytes(aid, nb);
  if (expected_slab == 0ULL || args->slab_bytes != expected_slab) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t eff_preset = save ? args->preset : static_cast<uint32_t>(TC2_TAPE_TIER_0_NONE);
  if (full && S > 8u) {
    if (save || S > 512u || L == 0u || L > 2048u ||
        eff_preset != static_cast<uint32_t>(TC2_TAPE_TIER_0_NONE) || use_drop ||
        !args->m_in || !args->m_out || !args->msa_mask_u8) {
      return TC2_ERR_INVALID_ARG;
    }
  }
  const uint32_t eff_mask = save ? args->custom_save_mask : 0u;
  const uint32_t eff_gf = (full && save) ? args->graded_full_blocks : 0u;
  const uint32_t eff_ghp = (full && save) ? args->graded_high_preset : 0u;
  const uint32_t eff_hmask = (full && save) ? args->high_save_mask : 0u;

  tc2::trunk::Tc2TrunkRunParams rp{};
  rp.mode = full ? tc2::trunk::TC2_MODE_FULL_EVO : tc2::trunk::TC2_MODE_PAIR_ONLY;
  rp.preset = eff_preset;
  rp.custom_save_mask = eff_mask;
  rp.use_dropout = use_drop ? 1u : 0u;
  rp.save_for_bwd = save ? 1u : 0u;
  rp.opm_first = args->opm_first ? 1u : 0u;
  rp.ta_layout_mode = args->ta_layout_mode;
  rp.ta_db_atomic_mode = args->ta_db_atomic_mode;
  rp.eps_tm_in = args->eps_tm_in;
  rp.eps_tm_out = args->eps_tm_out;
  rp.eps_ta = args->eps_ta;
  rp.eps_pt = (inc_pt && !(args->eps_pt > 0.0f)) ? args->eps_ta : args->eps_pt;
  rp.eps_msa = args->eps_msa;
  rp.block_tap_idx = args->block_tap_idx;
  rp.run_flags = (args->run_flags & ~tc2::trunk::kRunFlagExternalTape) |
                 (raw_blk ? (1u << 24) : 0u) |
                 (inc_pt ? (1u << 25) : 0u);
  rp.mxfp8_slab_epoch = args->mxfp8_slab_epoch;

  const uint8_t fp8_tm = (!full || save)
                             ? tc2::trunk::fp8_tape_mode_from_params(rp)
                             : static_cast<uint8_t>(TC2_FP8_TAPE_MODE_BF16);
  Tc2Status st = TC2_OK;
  const Tc2TapePlan* plan = tc2::trunk::get_cached_plan(
      aid, L, S, nb, eff_preset, eff_mask, eff_gf, eff_ghp, eff_hmask,
      args->opm_first ? 1u : 0u, args->ta_layout_mode, args->ta_db_atomic_mode, &st, fp8_tm);
  if (!plan || st != TC2_OK) return st;

  const Tc2ArchOps* ops = nullptr;
  st = tc2_trunk_get_arch_ops(aid, &ops);
  if (st != TC2_OK || !ops) return (st != TC2_OK) ? st : TC2_ERR_UNSUPPORTED_ARCH;

  const int dev_ord = tc2::trunk::current_device_ordinal();
  if (full) {
    st = tc2::trunk::mxfp8_cache_maybe_ensure_eager(
        dev_ord, aid, args->slab, args->slab_bytes, nb, static_cast<cudaStream_t>(stream), rp);
    if (st != TC2_OK) return st;
  }
  [[maybe_unused]] tc2::trunk::ScopedMxFp8DispatchLock mxfp8_dispatch_lk;

  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.scratch_ptr = args->scratch_ws;
  ctx.scratch_bytes = args->scratch_bytes;
  ctx.cublas_ws_ptr = args->cublas_ws;
  ctx.cublas_ws_bytes = args->cublas_ws_bytes;
  ctx.weight_slab_base = args->slab;
  ctx.tape_base = save ? args->tape_out : nullptr;
  ctx.tape_bytes = save ? args->tape_bytes : 0ULL;
  ctx.device_ordinal = static_cast<uint32_t>(dev_ord);
  ctx.arch_id = aid;

  Tc2Dims dims{};
  dims.L = L;
  dims.N_msa = S;
  dims.C_z = 128u;
  dims.C_m = 256u;
  dims.N_blocks = nb;
  dims.opm_first = args->opm_first ? 1u : 0u;

  Tc2MaskViews masks{};
  masks.seq_mask_u8 = args->seq_mask_u8;
  masks.msa_mask_u8 = full ? args->msa_mask_u8 : nullptr;
  masks.mask_flags = static_cast<uint32_t>(TC2_MASK_PHYSICAL_PAD) |
                     (full ? static_cast<uint32_t>(TC2_MASK_LOGICAL_MSA) : 0u) |
                     (use_drop ? static_cast<uint32_t>(TC2_MASK_DROPPED_VALID) : 0u);
  masks.L = L;
  masks.N_msa = S;

  Tc2ConstTensorView m_v{};
  Tc2TensorView mo_v{};
  if (full) {
    m_v = {args->m_in, static_cast<uint64_t>(S) * L, 256u, 256u, TC2_DTYPE_BF16, 0};
    mo_v = {args->m_out, static_cast<uint64_t>(S) * L, 256u, 256u, TC2_DTYPE_BF16, 0};
  }
  Tc2ConstTensorView z_v{args->z_in, static_cast<uint64_t>(L) * L, 128u, 128u, TC2_DTYPE_BF16, 0};
  Tc2TensorView zo_v{args->z_out, static_cast<uint64_t>(L) * L, 128u, 128u, TC2_DTYPE_BF16, 0};

  if (full) {
    tc2::trunk::FfiStageTimer prof(static_cast<cudaStream_t>(stream), "evo_fwd", L, save ? 1u : 0u);
    st = tc2::trunk::run_evoformer_fwd(
        ops, ctx, dims, masks, *plan, rp, m_v, z_v,
        use_drop ? args->keep_msa_u8 : nullptr,
        use_drop ? args->keep_pair_u8 : nullptr,
        use_drop ? args->msa_kr_f32 : nullptr,
        use_drop ? args->pair_kr_f32 : nullptr,
        mo_v, zo_v, nullptr, nullptr);
    const Tc2Status prof_st = prof.finish(st == TC2_OK);
    return (st != TC2_OK) ? st : prof_st;
  }
  return tc2::trunk::run_evoformer_fwd(
      ops, ctx, dims, masks, *plan, rp, m_v, z_v, nullptr,
      use_drop ? args->keep_pair_u8 : nullptr, nullptr,
      use_drop ? args->pair_kr_f32 : nullptr, mo_v, zo_v,
      args->tap_out, args->block_summary);
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_evo_fwd_ext(
    Tc2StreamHandle stream,
    const AfmEvoFwdArgs* args,
    int32_t ext_slot,
    uint64_t ext_epoch,
    uint64_t* ext_token_out) {
  if (!args || !args->z_in || !args->z_out || !args->seq_mask_u8 || !args->slab ||
      !args->scratch_ws || !args->cublas_ws || !ext_token_out || args->tape_out != nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (ext_slot < 0 || static_cast<uint32_t>(ext_slot) >= tc2::trunk::kExternalTapeMaxSlots) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  if (args->save_for_bwd == 0u || args->is_full_evo == 0u) return TC2_ERR_INVALID_ARG;
  if (args->raw_block_payload != 0u || args->include_pair_trans != 0u) return TC2_ERR_INVALID_ARG;
  if (!args->m_in || !args->m_out || !args->msa_mask_u8) return TC2_ERR_INVALID_ARG;
  const bool use_drop = (args->use_dropout != 0u);
  const uint32_t L = args->L;
  const uint32_t S = args->N_msa;
  const uint32_t aid = args->arch_id;
  const uint32_t nb = args->num_blocks;
  if (L == 0u || L > 2048u || S == 0u || S > 8u || nb == 0u || nb > TC2_MAX_EVOFORMER_BLOCKS) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((reinterpret_cast<uintptr_t>(args->slab) % TC2_WEIGHT_SLAB_ALIGN) != 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t expected_slab = afm_core_weight_slab_bytes(aid, nb);
  if (expected_slab == 0ULL || args->slab_bytes != expected_slab) {
    return TC2_ERR_INVALID_ARG;
  }
  tc2::trunk::Tc2TrunkRunParams rp{};
  rp.mode = tc2::trunk::TC2_MODE_FULL_EVO;
  rp.preset = args->preset;
  rp.custom_save_mask = args->custom_save_mask;
  rp.use_dropout = use_drop ? 1u : 0u;
  rp.save_for_bwd = 1u;
  rp.opm_first = args->opm_first ? 1u : 0u;
  rp.ta_layout_mode = args->ta_layout_mode;
  rp.ta_db_atomic_mode = args->ta_db_atomic_mode;
  rp.eps_tm_in = args->eps_tm_in;
  rp.eps_tm_out = args->eps_tm_out;
  rp.eps_ta = args->eps_ta;
  rp.eps_pt = args->eps_pt;
  rp.eps_msa = args->eps_msa;
  rp.block_tap_idx = args->block_tap_idx;
  rp.run_flags = args->run_flags & ~tc2::trunk::kRunFlagExternalTape;
  rp.mxfp8_slab_epoch = args->mxfp8_slab_epoch;

  Tc2Status st = TC2_OK;
  const Tc2TapePlan* plan = tc2::trunk::get_cached_plan(
      aid, L, S, nb, args->preset, args->custom_save_mask,
      args->graded_full_blocks, args->graded_high_preset, args->high_save_mask,
      args->opm_first ? 1u : 0u, args->ta_layout_mode, args->ta_db_atomic_mode, &st,
      tc2::trunk::fp8_tape_mode_from_params(rp));
  if (!plan || st != TC2_OK) return st;
  if (plan->total_tape_bytes == 0ULL) return TC2_ERR_INVALID_ARG;

  int dev_ord = -1;
  if (!tc2::trunk::current_device_ordinal_checked(&dev_ord)) return TC2_ERR_CUDA;
  void* tape_p = nullptr;
  const void* ext_tok_dev_p = nullptr;
  uint64_t mapped_b = 0ULL;
  st = tc2::trunk::ext_tape_lookup(
      dev_ord, static_cast<uint32_t>(ext_slot), plan->total_tape_bytes,
      ext_epoch, &tape_p, &ext_tok_dev_p, &mapped_b);
  if (st != TC2_OK) return st;

  const uint64_t z_bytes = static_cast<uint64_t>(L) * L * 128ULL * 2ULL;
  const uint64_t m_bytes = static_cast<uint64_t>(S) * L * 256ULL * 2ULL;
  const uint64_t keep_m_b = use_drop ? static_cast<uint64_t>(nb) * L * 256ULL : 0ULL;
  const uint64_t keep_p_b = use_drop ? static_cast<uint64_t>(nb) * 4ULL * L * 128ULL : 0ULL;
  if (!tc2::trunk::core_check_disjoint_ranges(
          {
              {args->m_out, m_bytes},
              {args->z_out, z_bytes},
              {tape_p, mapped_b},
              {ext_token_out, sizeof(uint64_t)},
              {args->scratch_ws, args->scratch_bytes},
              {args->cublas_ws, args->cublas_ws_bytes},
          },
          {
              {args->m_in, m_bytes},
              {args->z_in, z_bytes},
              {args->seq_mask_u8, static_cast<uint64_t>(L)},
              {args->msa_mask_u8, static_cast<uint64_t>(S) * L},
              {args->slab, args->slab_bytes},
              {ext_tok_dev_p, sizeof(uint64_t)},
              {use_drop ? args->keep_msa_u8 : nullptr, keep_m_b},
              {use_drop ? args->keep_pair_u8 : nullptr, keep_p_b},
              {use_drop ? args->msa_kr_f32 : nullptr, use_drop ? sizeof(float) : 0ULL},
              {use_drop ? args->pair_kr_f32 : nullptr, use_drop ? sizeof(float) : 0ULL},
          })) {
    return TC2_ERR_INVALID_ARG;
  }

  const Tc2ArchOps* ops = nullptr;
  st = tc2_trunk_get_arch_ops(aid, &ops);
  if (st != TC2_OK || !ops) return (st != TC2_OK) ? st : TC2_ERR_UNSUPPORTED_ARCH;

  st = tc2::trunk::mxfp8_cache_maybe_ensure_eager(
      dev_ord, aid, args->slab, args->slab_bytes, nb, static_cast<cudaStream_t>(stream), rp);
  if (st != TC2_OK) return st;
  [[maybe_unused]] tc2::trunk::ScopedMxFp8DispatchLock mxfp8_dispatch_lk;

  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.scratch_ptr = args->scratch_ws;
  ctx.scratch_bytes = args->scratch_bytes;
  ctx.cublas_ws_ptr = args->cublas_ws;
  ctx.cublas_ws_bytes = args->cublas_ws_bytes;
  ctx.weight_slab_base = args->slab;
  ctx.tape_base = tape_p;
  ctx.tape_bytes = plan->total_tape_bytes;
  ctx.device_ordinal = static_cast<uint32_t>(dev_ord);
  ctx.arch_id = aid;

  Tc2Dims dims{};
  dims.L = L;
  dims.N_msa = S;
  dims.C_z = 128u;
  dims.C_m = 256u;
  dims.N_blocks = nb;
  dims.opm_first = args->opm_first ? 1u : 0u;

  Tc2MaskViews masks{};
  masks.seq_mask_u8 = args->seq_mask_u8;
  masks.msa_mask_u8 = args->msa_mask_u8;
  masks.mask_flags = static_cast<uint32_t>(TC2_MASK_PHYSICAL_PAD) |
                     static_cast<uint32_t>(TC2_MASK_LOGICAL_MSA) |
                     (use_drop ? static_cast<uint32_t>(TC2_MASK_DROPPED_VALID) : 0u);
  masks.L = L;
  masks.N_msa = S;

  Tc2ConstTensorView m_v{args->m_in, static_cast<uint64_t>(S) * L, 256u, 256u, TC2_DTYPE_BF16, 0};
  Tc2ConstTensorView z_v{args->z_in, static_cast<uint64_t>(L) * L, 128u, 128u, TC2_DTYPE_BF16, 0};
  Tc2TensorView mo_v{args->m_out, static_cast<uint64_t>(S) * L, 256u, 256u, TC2_DTYPE_BF16, 0};
  Tc2TensorView zo_v{args->z_out, static_cast<uint64_t>(L) * L, 128u, 128u, TC2_DTYPE_BF16, 0};

  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  tc2::trunk::FfiStageTimer prof(cu_stream, "evo_fwd_ext", L, 1u);
  st = tc2::trunk::run_evoformer_fwd(
      ops, ctx, dims, masks, *plan, rp, m_v, z_v,
      use_drop ? args->keep_msa_u8 : nullptr,
      use_drop ? args->keep_pair_u8 : nullptr,
      use_drop ? args->msa_kr_f32 : nullptr,
      use_drop ? args->pair_kr_f32 : nullptr,
      mo_v, zo_v, nullptr, nullptr);
  if (st == TC2_OK &&
      cudaMemcpyAsync(ext_token_out, ext_tok_dev_p, sizeof(uint64_t),
                      cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
    st = TC2_ERR_CUDA;
  }
  const Tc2Status prof_st = prof.finish(st == TC2_OK);
  return (st != TC2_OK) ? st : prof_st;
#else
  (void)stream; (void)ext_epoch;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_evo_bwd(Tc2StreamHandle stream, const AfmEvoBwdArgs* args) {
  if (!args || !args->dz_out || !args->dz_in || !args->seq_mask_u8 || !args->slab ||
      !args->tape_in || !args->scratch_ws || !args->cublas_ws) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  const bool full = (args->is_full_evo != 0u);
  const bool raw_blk = (args->raw_block_payload != 0u);
  const bool inc_pt = (args->include_pair_trans != 0u);
  if (args->raw_block_payload > 1u || args->include_pair_trans > 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((raw_blk || inc_pt) && full) return TC2_ERR_INVALID_ARG;
  const bool use_drop = (args->use_dropout != 0u);
  const uint32_t L = args->L;
  const uint32_t S = full ? args->N_msa : 1u;
  const uint32_t aid = args->arch_id;
  const uint32_t nb = args->num_blocks;
  if (nb == 0u || nb > TC2_MAX_EVOFORMER_BLOCKS) return TC2_ERR_INVALID_ARG;
  if (raw_blk && nb != 1u) return TC2_ERR_INVALID_ARG;
  if ((reinterpret_cast<uintptr_t>(args->slab) % TC2_WEIGHT_SLAB_ALIGN) != 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t expected_slab =
      raw_blk ? tc2::trunk::wl_block_bytes(aid) : afm_core_weight_slab_bytes(aid, nb);
  if (expected_slab == 0ULL || args->slab_bytes != expected_slab) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t eff_gf = full ? args->graded_full_blocks : 0u;
  const uint32_t eff_ghp = full ? args->graded_high_preset : 0u;
  const uint32_t eff_hmask = full ? args->high_save_mask : 0u;

  tc2::trunk::Tc2TrunkRunParams rp{};
  rp.mode = full ? tc2::trunk::TC2_MODE_FULL_EVO : tc2::trunk::TC2_MODE_PAIR_ONLY;
  rp.preset = args->preset;
  rp.custom_save_mask = args->custom_save_mask;
  rp.use_dropout = use_drop ? 1u : 0u;
  rp.save_for_bwd = 1u;
  rp.opm_first = args->opm_first ? 1u : 0u;
  rp.ta_layout_mode = args->ta_layout_mode;
  rp.ta_db_atomic_mode = args->ta_db_atomic_mode;
  rp.eps_tm_in = args->eps_tm_in;
  rp.eps_tm_out = args->eps_tm_out;
  rp.eps_ta = args->eps_ta;
  rp.eps_pt = (inc_pt && !(args->eps_pt > 0.0f)) ? args->eps_ta : args->eps_pt;
  rp.eps_msa = args->eps_msa;
  rp.block_tap_idx = args->block_tap_idx;
  rp.run_flags = (args->run_flags & ~tc2::trunk::kRunFlagExternalTape) |
                 (raw_blk ? (1u << 24) : 0u) |
                 (inc_pt ? (1u << 25) : 0u);
  rp.mxfp8_slab_epoch = args->mxfp8_slab_epoch;

  Tc2Status st = TC2_OK;
  const Tc2TapePlan* plan = tc2::trunk::get_cached_plan(
      aid, L, S, nb, args->preset, args->custom_save_mask, eff_gf, eff_ghp, eff_hmask,
      args->opm_first ? 1u : 0u, args->ta_layout_mode, args->ta_db_atomic_mode, &st,
      tc2::trunk::fp8_tape_mode_from_params(rp));
  if (!plan || st != TC2_OK) return st;

  const Tc2ArchOps* ops = nullptr;
  st = tc2_trunk_get_arch_ops(aid, &ops);
  if (st != TC2_OK || !ops) return (st != TC2_OK) ? st : TC2_ERR_UNSUPPORTED_ARCH;

  const int dev_ord = tc2::trunk::current_device_ordinal();
  if (full) {
    st = tc2::trunk::mxfp8_cache_maybe_ensure_eager(
        dev_ord, aid, args->slab, args->slab_bytes, nb, static_cast<cudaStream_t>(stream), rp);
    if (st != TC2_OK) return st;
  }
  [[maybe_unused]] tc2::trunk::ScopedMxFp8DispatchLock mxfp8_dispatch_lk;

  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.scratch_ptr = args->scratch_ws;
  ctx.scratch_bytes = args->scratch_bytes;
  ctx.cublas_ws_ptr = args->cublas_ws;
  ctx.cublas_ws_bytes = args->cublas_ws_bytes;
  ctx.weight_slab_base = args->slab;
  ctx.tape_base = const_cast<void*>(args->tape_in);
  ctx.tape_bytes = args->tape_bytes;
  ctx.device_ordinal = static_cast<uint32_t>(dev_ord);
  ctx.arch_id = aid;

  Tc2Dims dims{};
  dims.L = L;
  dims.N_msa = S;
  dims.C_z = 128u;
  dims.C_m = 256u;
  dims.N_blocks = nb;
  dims.opm_first = args->opm_first ? 1u : 0u;

  Tc2MaskViews masks{};
  masks.seq_mask_u8 = args->seq_mask_u8;
  masks.msa_mask_u8 = full ? args->msa_mask_u8 : nullptr;
  masks.mask_flags = static_cast<uint32_t>(TC2_MASK_PHYSICAL_PAD) |
                     (full ? static_cast<uint32_t>(TC2_MASK_LOGICAL_MSA) : 0u) |
                     (use_drop ? static_cast<uint32_t>(TC2_MASK_DROPPED_VALID) : 0u);
  masks.L = L;
  masks.N_msa = S;

  Tc2BackwardGradInputs grads{};
  Tc2TensorView dmi_v{};
  if (full) {
    grads.dM = {args->dm_out, static_cast<uint64_t>(S) * L, 256u, 256u, TC2_DTYPE_BF16, 0};
    grads.spec.has_dm = 1u;
    dmi_v = {args->dm_in, static_cast<uint64_t>(S) * L, 256u, 256u, TC2_DTYPE_BF16, 0};
  }
  grads.dZ = {args->dz_out, static_cast<uint64_t>(L) * L, 128u, 128u, TC2_DTYPE_BF16, 0};
  grads.spec.has_dz = 1u;
  Tc2TensorView dzi_v{args->dz_in, static_cast<uint64_t>(L) * L, 128u, 128u, TC2_DTYPE_BF16, 0};

  if (full) {
    tc2::trunk::FfiStageTimer prof(static_cast<cudaStream_t>(stream), "evo_bwd", L, nb);
    st = tc2::trunk::run_evoformer_bwd(
        ops, ctx, dims, masks, *plan, rp, grads,
        use_drop ? args->keep_msa_u8 : nullptr,
        use_drop ? args->keep_pair_u8 : nullptr,
        use_drop ? args->msa_kr_f32 : nullptr,
        use_drop ? args->pair_kr_f32 : nullptr,
        dmi_v, dzi_v);
    const Tc2Status prof_st = prof.finish(st == TC2_OK);
    return (st != TC2_OK) ? st : prof_st;
  }
  return tc2::trunk::run_evoformer_bwd(
      ops, ctx, dims, masks, *plan, rp, grads, nullptr,
      use_drop ? args->keep_pair_u8 : nullptr, nullptr,
      use_drop ? args->pair_kr_f32 : nullptr, dmi_v, dzi_v);
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_evo_bwd_ext(
    Tc2StreamHandle stream,
    const AfmEvoBwdArgs* args,
    int32_t ext_slot,
    uint64_t ext_epoch,
    const uint64_t* ext_token_in) {
  if (!args || !args->dz_out || !args->dz_in || !args->seq_mask_u8 || !args->slab ||
      !args->scratch_ws || !args->cublas_ws || !ext_token_in || args->tape_in != nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (ext_slot < 0 || static_cast<uint32_t>(ext_slot) >= tc2::trunk::kExternalTapeMaxSlots) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  if (args->is_full_evo == 0u) return TC2_ERR_INVALID_ARG;
  if (args->raw_block_payload != 0u || args->include_pair_trans != 0u) return TC2_ERR_INVALID_ARG;
  if (!args->dm_out || !args->dm_in || !args->msa_mask_u8) return TC2_ERR_INVALID_ARG;
  const bool use_drop = (args->use_dropout != 0u);
  const uint32_t L = args->L;
  const uint32_t S = args->N_msa;
  const uint32_t aid = args->arch_id;
  const uint32_t nb = args->num_blocks;
  if (L == 0u || L > 2048u || S == 0u || S > 8u || nb == 0u || nb > TC2_MAX_EVOFORMER_BLOCKS) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((reinterpret_cast<uintptr_t>(args->slab) % TC2_WEIGHT_SLAB_ALIGN) != 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t expected_slab = afm_core_weight_slab_bytes(aid, nb);
  if (expected_slab == 0ULL || args->slab_bytes != expected_slab) {
    return TC2_ERR_INVALID_ARG;
  }
  tc2::trunk::Tc2TrunkRunParams rp{};
  rp.mode = tc2::trunk::TC2_MODE_FULL_EVO;
  rp.preset = args->preset;
  rp.custom_save_mask = args->custom_save_mask;
  rp.use_dropout = use_drop ? 1u : 0u;
  rp.save_for_bwd = 1u;
  rp.opm_first = args->opm_first ? 1u : 0u;
  rp.ta_layout_mode = args->ta_layout_mode;
  rp.ta_db_atomic_mode = args->ta_db_atomic_mode;
  rp.eps_tm_in = args->eps_tm_in;
  rp.eps_tm_out = args->eps_tm_out;
  rp.eps_ta = args->eps_ta;
  rp.eps_pt = args->eps_pt;
  rp.eps_msa = args->eps_msa;
  rp.block_tap_idx = args->block_tap_idx;
  rp.run_flags = args->run_flags & ~tc2::trunk::kRunFlagExternalTape;
  rp.mxfp8_slab_epoch = args->mxfp8_slab_epoch;

  Tc2Status st = TC2_OK;
  const Tc2TapePlan* plan = tc2::trunk::get_cached_plan(
      aid, L, S, nb, args->preset, args->custom_save_mask,
      args->graded_full_blocks, args->graded_high_preset, args->high_save_mask,
      args->opm_first ? 1u : 0u, args->ta_layout_mode, args->ta_db_atomic_mode, &st,
      tc2::trunk::fp8_tape_mode_from_params(rp));
  if (!plan || st != TC2_OK) return st;
  if (plan->total_tape_bytes == 0ULL) return TC2_ERR_INVALID_ARG;

  int dev_ord = -1;
  if (!tc2::trunk::current_device_ordinal_checked(&dev_ord)) return TC2_ERR_CUDA;
  void* tape_p = nullptr;
  uint64_t mapped_b = 0ULL;
  st = tc2::trunk::ext_tape_lookup(
      dev_ord, static_cast<uint32_t>(ext_slot), plan->total_tape_bytes,
      ext_epoch, &tape_p, nullptr, &mapped_b);
  if (st != TC2_OK) return st;

  const uint64_t z_bytes = static_cast<uint64_t>(L) * L * 128ULL * 2ULL;
  const uint64_t m_bytes = static_cast<uint64_t>(S) * L * 256ULL * 2ULL;
  const uint64_t keep_m_b = use_drop ? static_cast<uint64_t>(nb) * L * 256ULL : 0ULL;
  const uint64_t keep_p_b = use_drop ? static_cast<uint64_t>(nb) * 4ULL * L * 128ULL : 0ULL;
  if (!tc2::trunk::core_check_disjoint_ranges(
          {
              {args->dm_in, m_bytes},
              {args->dz_in, z_bytes},
              {args->scratch_ws, args->scratch_bytes},
              {args->cublas_ws, args->cublas_ws_bytes},
          },
          {
              {args->dm_out, m_bytes},
              {args->dz_out, z_bytes},
              {args->seq_mask_u8, static_cast<uint64_t>(L)},
              {args->msa_mask_u8, static_cast<uint64_t>(S) * L},
              {args->slab, args->slab_bytes},
              {tape_p, mapped_b},
              {ext_token_in, sizeof(uint64_t)},
              {use_drop ? args->keep_msa_u8 : nullptr, keep_m_b},
              {use_drop ? args->keep_pair_u8 : nullptr, keep_p_b},
              {use_drop ? args->msa_kr_f32 : nullptr, use_drop ? sizeof(float) : 0ULL},
              {use_drop ? args->pair_kr_f32 : nullptr, use_drop ? sizeof(float) : 0ULL},
          })) {
    return TC2_ERR_INVALID_ARG;
  }

  const Tc2ArchOps* ops = nullptr;
  st = tc2_trunk_get_arch_ops(aid, &ops);
  if (st != TC2_OK || !ops) return (st != TC2_OK) ? st : TC2_ERR_UNSUPPORTED_ARCH;

  st = tc2::trunk::mxfp8_cache_maybe_ensure_eager(
      dev_ord, aid, args->slab, args->slab_bytes, nb, static_cast<cudaStream_t>(stream), rp);
  if (st != TC2_OK) return st;
  [[maybe_unused]] tc2::trunk::ScopedMxFp8DispatchLock mxfp8_dispatch_lk;

  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.scratch_ptr = args->scratch_ws;
  ctx.scratch_bytes = args->scratch_bytes;
  ctx.cublas_ws_ptr = args->cublas_ws;
  ctx.cublas_ws_bytes = args->cublas_ws_bytes;
  ctx.weight_slab_base = args->slab;
  ctx.tape_base = tape_p;
  ctx.tape_bytes = plan->total_tape_bytes;
  ctx.device_ordinal = static_cast<uint32_t>(dev_ord);
  ctx.arch_id = aid;

  Tc2Dims dims{};
  dims.L = L;
  dims.N_msa = S;
  dims.C_z = 128u;
  dims.C_m = 256u;
  dims.N_blocks = nb;
  dims.opm_first = args->opm_first ? 1u : 0u;

  Tc2MaskViews masks{};
  masks.seq_mask_u8 = args->seq_mask_u8;
  masks.msa_mask_u8 = args->msa_mask_u8;
  masks.mask_flags = static_cast<uint32_t>(TC2_MASK_PHYSICAL_PAD) |
                     static_cast<uint32_t>(TC2_MASK_LOGICAL_MSA) |
                     (use_drop ? static_cast<uint32_t>(TC2_MASK_DROPPED_VALID) : 0u);
  masks.L = L;
  masks.N_msa = S;

  Tc2BackwardGradInputs grads{};
  grads.dM = {args->dm_out, static_cast<uint64_t>(S) * L, 256u, 256u, TC2_DTYPE_BF16, 0};
  grads.dZ = {args->dz_out, static_cast<uint64_t>(L) * L, 128u, 128u, TC2_DTYPE_BF16, 0};
  grads.spec.has_dm = 1u;
  grads.spec.has_dz = 1u;
  Tc2TensorView dmi_v{args->dm_in, static_cast<uint64_t>(S) * L, 256u, 256u, TC2_DTYPE_BF16, 0};
  Tc2TensorView dzi_v{args->dz_in, static_cast<uint64_t>(L) * L, 128u, 128u, TC2_DTYPE_BF16, 0};

  tc2::trunk::FfiStageTimer prof(static_cast<cudaStream_t>(stream), "evo_bwd_ext", L, nb);
  st = tc2::trunk::run_evoformer_bwd(
      ops, ctx, dims, masks, *plan, rp, grads,
      use_drop ? args->keep_msa_u8 : nullptr,
      use_drop ? args->keep_pair_u8 : nullptr,
      use_drop ? args->msa_kr_f32 : nullptr,
      use_drop ? args->pair_kr_f32 : nullptr,
      dmi_v, dzi_v);
  const Tc2Status prof_st = prof.finish(st == TC2_OK);
  return (st != TC2_OK) ? st : prof_st;
#else
  (void)stream; (void)ext_epoch;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_tmpl64_fwd(Tc2StreamHandle stream, const AfmTmpl64FwdArgs* args) {
  if (!args || !args->tmpl_in || !args->tmpl_out || !args->seq_mask_u8 || !args->slab ||
      !args->scratch_ws || !args->cublas_ws) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  const bool save = (args->save_for_bwd != 0u);
  const bool use_drop = (args->use_dropout != 0u);
  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.scratch_ptr = args->scratch_ws;
  ctx.scratch_bytes = args->scratch_bytes;
  ctx.cublas_ws_ptr = args->cublas_ws;
  ctx.cublas_ws_bytes = args->cublas_ws_bytes;
  ctx.weight_slab_base = args->slab;
  ctx.tape_base = save ? args->tape_out : nullptr;
  ctx.tape_bytes = save ? args->tape_bytes : 0ULL;
  ctx.device_ordinal = static_cast<uint32_t>(tc2::trunk::current_device_ordinal());
  ctx.arch_id = static_cast<uint32_t>(TC2_ARCH_ID);

  Tc2Dims dims{};
  dims.L = args->L;
  dims.C_t = 64u;
  dims.C_z = 128u;
  dims.N_tmpl = args->num_templates;
  dims.N_tmpl_blocks = args->num_blocks;

  Tc2Tmpl64RunArgs targs{};
  targs.ctx = &ctx;
  targs.dims = &dims;
  targs.seq_mask_u8 = args->seq_mask_u8;
  targs.pair_mask_2d_u8 = (args->has_pair_mask_2d != 0u) ? args->pair_mask_2d_u8 : nullptr;
  targs.tmpl_in_bf16 = args->tmpl_in;
  targs.keep_tmpl_u8 = use_drop ? args->keep_tmpl_u8 : nullptr;
  targs.pair_kr_f32 = use_drop ? args->pair_kr_f32 : nullptr;
  targs.tmpl_out_bf16 = args->tmpl_out;
  targs.eps_tm_in = args->eps_tm_in;
  targs.eps_tm_out = args->eps_tm_out;
  targs.eps_ta = args->eps_ta;
  targs.eps_pt = args->eps_pt;
  targs.eps_out_ln = args->eps_out_ln;
  targs.use_dropout = use_drop ? 1u : 0u;
  targs.save_for_bwd = save ? 1u : 0u;
  targs.full_save = args->full_save ? 1u : 0u;
  if (args->no_tail > 1u || args->ta_first > 1u) return TC2_ERR_INVALID_ARG;
  targs.no_tail = args->no_tail ? 1u : 0u;
  targs.ta_first = args->ta_first ? 1u : 0u;
  targs.weight_slab_bytes = args->slab_bytes;
  targs.tmpl_weight_flags = 0u;

  tc2::trunk::FfiStageTimer prof(static_cast<cudaStream_t>(stream), "tmpl_fwd", args->L, save ? 1u : 0u);
  const Tc2Status t_st = tc2_trunk_tmpl64_fwd(&targs);
  const Tc2Status prof_st = prof.finish(t_st == TC2_OK);
  return (t_st != TC2_OK) ? t_st : prof_st;
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_tmpl64_bwd(Tc2StreamHandle stream, const AfmTmpl64BwdArgs* args) {
  if (!args || !args->dout || !args->din || !args->seq_mask_u8 || !args->slab ||
      !args->tape_in || !args->scratch_ws || !args->cublas_ws) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  const bool use_drop = (args->use_dropout != 0u);
  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.scratch_ptr = args->scratch_ws;
  ctx.scratch_bytes = args->scratch_bytes;
  ctx.cublas_ws_ptr = args->cublas_ws;
  ctx.cublas_ws_bytes = args->cublas_ws_bytes;
  ctx.weight_slab_base = args->slab;
  ctx.tape_base = const_cast<void*>(args->tape_in);
  ctx.tape_bytes = args->tape_bytes;
  ctx.device_ordinal = static_cast<uint32_t>(tc2::trunk::current_device_ordinal());
  ctx.arch_id = static_cast<uint32_t>(TC2_ARCH_ID);

  Tc2Dims dims{};
  dims.L = args->L;
  dims.C_t = 64u;
  dims.C_z = 128u;
  dims.N_tmpl = args->num_templates;
  dims.N_tmpl_blocks = args->num_blocks;

  Tc2Tmpl64RunArgs targs{};
  targs.ctx = &ctx;
  targs.dims = &dims;
  targs.seq_mask_u8 = args->seq_mask_u8;
  targs.pair_mask_2d_u8 = (args->has_pair_mask_2d != 0u) ? args->pair_mask_2d_u8 : nullptr;
  targs.keep_tmpl_u8 = use_drop ? args->keep_tmpl_u8 : nullptr;
  targs.pair_kr_f32 = use_drop ? args->pair_kr_f32 : nullptr;
  targs.dout_bf16 = args->dout;
  targs.din_bf16 = args->din;
  targs.eps_tm_in = args->eps_tm_in;
  targs.eps_tm_out = args->eps_tm_out;
  targs.eps_ta = args->eps_ta;
  targs.eps_pt = args->eps_pt;
  targs.eps_out_ln = args->eps_out_ln;
  targs.use_dropout = use_drop ? 1u : 0u;
  targs.save_for_bwd = 1u;
  targs.full_save = args->full_save ? 1u : 0u;
  if (args->no_tail > 1u || args->ta_first > 1u) return TC2_ERR_INVALID_ARG;
  targs.no_tail = args->no_tail ? 1u : 0u;
  targs.ta_first = args->ta_first ? 1u : 0u;
  targs.weight_slab_bytes = args->slab_bytes;
  targs.tmpl_weight_flags = 0u;

  tc2::trunk::FfiStageTimer prof(
      static_cast<cudaStream_t>(stream), "tmpl_bwd", args->L, args->num_templates);
  const Tc2Status t_st = tc2_trunk_tmpl64_bwd(&targs);
  const Tc2Status prof_st = prof.finish(t_st == TC2_OK);
  return (t_st != TC2_OK) ? t_st : prof_st;
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_extra_msa_fwd(
    Tc2StreamHandle stream, const AfmExtraMsaFwdArgs* args) {
  if (!args || !args->z_in || !args->z_out || !args->seq_mask_u8 || !args->extra_msa_mask_u8 ||
      !args->slab || !args->dev_err_flag_out || !args->scratch_ws || !args->cublas_ws) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  const bool save = (args->save_for_bwd != 0u);
  const bool use_drop = (args->use_dropout != 0u);
  const uint32_t aid = args->arch_id;
  const uint32_t nb = args->num_blocks;
  if (nb == 0u || nb > TC2_MAX_EVOFORMER_BLOCKS) return TC2_ERR_INVALID_ARG;
  if ((reinterpret_cast<uintptr_t>(args->slab) % TC2_WEIGHT_SLAB_ALIGN) != 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t expected_slab = afm_core_weight_slab_bytes(aid, nb);
  if (expected_slab == 0ULL || args->slab_bytes != expected_slab) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->opm_not_first > 1u) return TC2_ERR_INVALID_ARG;
  const uint8_t opm_first = args->opm_not_first ? 0u : 1u;
  const uint32_t eff_preset = save ? args->preset : static_cast<uint32_t>(TC2_TAPE_TIER_0_NONE);
  Tc2Status st = TC2_OK;
  const Tc2TapePlan* plan =
      tc2::trunk::get_cached_extra_plan(aid, args->L, nb, eff_preset, &st, opm_first);
  if (!plan || st != TC2_OK) return st;
  uint64_t need_sc = 0ULL;
  st = tc2_trunk_extra_msa_scratch_bytes(args->L, nb, plan, &need_sc);
  if (st != TC2_OK) return st;
  if (args->scratch_bytes < need_sc ||
      (save && args->tape_bytes < plan->total_tape_bytes) ||
      args->slab_bytes < tc2::trunk::wl_total_slab_bytes(aid, nb)) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2ArchOps* ops = nullptr;
  st = tc2_trunk_get_arch_ops(aid, &ops);
  if (st != TC2_OK || !ops) return (st != TC2_OK) ? st : TC2_ERR_UNSUPPORTED_ARCH;

  Tc2WeightSlabHeader hdr{};
  Tc2BlockWeightOffsets blks[TC2_MAX_EXTRA_MSA_BLOCKS]{};
  tc2::trunk::fill_extra_host_weights(aid, nb, &hdr, blks);

  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.scratch_ptr = args->scratch_ws;
  ctx.scratch_bytes = args->scratch_bytes;
  ctx.cublas_ws_ptr = args->cublas_ws;
  ctx.cublas_ws_bytes = args->cublas_ws_bytes;
  ctx.weight_slab_base = args->slab;
  ctx.tape_base = save ? args->tape_out : nullptr;
  ctx.tape_bytes = save ? args->tape_bytes : 0ULL;
  ctx.device_ordinal = static_cast<uint32_t>(tc2::trunk::current_device_ordinal());
  ctx.arch_id = aid;

  Tc2Dims dims{};
  dims.L = args->L;
  dims.N_msa = args->N_extra_msa;
  dims.C_z = 128u;
  dims.N_extra = nb;
  dims.opm_first = opm_first;
  dims.empty_extra_msa = 1u;

  Tc2MaskViews masks{};
  masks.seq_mask_u8 = args->seq_mask_u8;
  masks.msa_mask_u8 = args->extra_msa_mask_u8;
  masks.mask_flags = static_cast<uint32_t>(TC2_MASK_PHYSICAL_PAD) |
                     static_cast<uint32_t>(TC2_MASK_LOGICAL_MSA) |
                     (use_drop ? static_cast<uint32_t>(TC2_MASK_DROPPED_VALID) : 0u);
  masks.L = args->L;
  masks.N_msa = args->N_extra_msa;

  Tc2ExtraMsaRunArgs eargs{};
  eargs.ctx = &ctx;
  eargs.dims = &dims;
  eargs.masks = &masks;
  eargs.plan = plan;
  eargs.z_in_bf16 = args->z_in;
  eargs.keep_extra_pair_u8 = use_drop ? args->keep_extra_pair_u8 : nullptr;
  eargs.pair_kr_f32 = use_drop ? args->pair_kr_f32 : nullptr;
  eargs.z_out_bf16 = args->z_out;
  eargs.dev_err_flag_u32 = args->dev_err_flag_out;
  eargs.eps_tm_in = args->eps_tm_in;
  eargs.eps_tm_out = args->eps_tm_out;
  eargs.eps_ta = args->eps_ta;
  eargs.eps_pt = args->eps_pt;
  eargs.use_dropout = use_drop ? 1u : 0u;
  eargs.save_for_bwd = save ? 1u : 0u;
  eargs.use_bf16_opm_denom = args->use_bf16_opm_denom ? 1u : 0u;
  eargs.weight_slab_bytes = args->slab_bytes;
  eargs.host_weight_header = &hdr;
  eargs.host_block_weights = blks;

  tc2::trunk::FfiStageTimer prof(
      static_cast<cudaStream_t>(stream), "extra_fwd", args->L, save ? 1u : 0u);
  const Tc2Status e_st = tc2_trunk_extra_msa_fwd(ops, &eargs);
  const Tc2Status prof_st = prof.finish(e_st == TC2_OK);
  return (e_st != TC2_OK) ? e_st : prof_st;
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_extra_msa_fwd_ext(
    Tc2StreamHandle stream,
    const AfmExtraMsaFwdArgs* args,
    int32_t ext_slot,
    uint64_t ext_epoch,
    uint64_t* ext_token_out) {
  if (!args || !args->z_in || !args->z_out || !args->seq_mask_u8 || !args->extra_msa_mask_u8 ||
      !args->slab || !args->dev_err_flag_out || !args->scratch_ws || !args->cublas_ws ||
      !ext_token_out || args->tape_out != nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (ext_slot < 0 || static_cast<uint32_t>(ext_slot) >= tc2::trunk::kExternalTapeMaxSlots) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  if (args->save_for_bwd == 0u || args->opm_not_first > 1u) return TC2_ERR_INVALID_ARG;
  const bool use_drop = (args->use_dropout != 0u);
  const uint32_t aid = args->arch_id;
  const uint32_t nb = args->num_blocks;
  const uint32_t L = args->L;
  const uint32_t Ne = args->N_extra_msa;
  if (L == 0u || L > 2048u || Ne == 0u || nb == 0u || nb > TC2_MAX_EXTRA_MSA_BLOCKS) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((reinterpret_cast<uintptr_t>(args->slab) % TC2_WEIGHT_SLAB_ALIGN) != 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t expected_slab = afm_core_weight_slab_bytes(aid, nb);
  if (expected_slab == 0ULL || args->slab_bytes != expected_slab) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t opm_first = args->opm_not_first ? 0u : 1u;
  Tc2Status st = TC2_OK;
  const Tc2TapePlan* plan =
      tc2::trunk::get_cached_extra_plan(aid, L, nb, args->preset, &st, opm_first);
  if (!plan || st != TC2_OK) return st;
  if (plan->total_tape_bytes == 0ULL) return TC2_ERR_INVALID_ARG;
  uint64_t need_sc = 0ULL;
  st = tc2_trunk_extra_msa_scratch_bytes(L, nb, plan, &need_sc);
  if (st != TC2_OK) return st;
  if (args->scratch_bytes < need_sc || args->slab_bytes < tc2::trunk::wl_total_slab_bytes(aid, nb)) {
    return TC2_ERR_INVALID_ARG;
  }

  int dev_ord = -1;
  if (!tc2::trunk::current_device_ordinal_checked(&dev_ord)) return TC2_ERR_CUDA;
  void* tape_p = nullptr;
  const void* ext_tok_dev_p = nullptr;
  uint64_t mapped_b = 0ULL;
  st = tc2::trunk::ext_tape_lookup(
      dev_ord, static_cast<uint32_t>(ext_slot), plan->total_tape_bytes,
      ext_epoch, &tape_p, &ext_tok_dev_p, &mapped_b);
  if (st != TC2_OK) return st;

  const uint64_t z_bytes = static_cast<uint64_t>(L) * L * 128ULL * 2ULL;
  const uint64_t keep_p_b = use_drop ? static_cast<uint64_t>(nb) * 4ULL * L * 128ULL : 0ULL;
  if (!tc2::trunk::core_check_disjoint_ranges(
          {
              {args->z_out, z_bytes},
              {args->dev_err_flag_out, sizeof(uint32_t)},
              {tape_p, mapped_b},
              {ext_token_out, sizeof(uint64_t)},
              {args->scratch_ws, args->scratch_bytes},
              {args->cublas_ws, args->cublas_ws_bytes},
          },
          {
              {args->z_in, z_bytes},
              {args->seq_mask_u8, static_cast<uint64_t>(L)},
              {args->extra_msa_mask_u8, static_cast<uint64_t>(Ne) * L},
              {args->slab, args->slab_bytes},
              {ext_tok_dev_p, sizeof(uint64_t)},
              {use_drop ? args->keep_extra_pair_u8 : nullptr, keep_p_b},
              {use_drop ? args->pair_kr_f32 : nullptr, use_drop ? sizeof(float) : 0ULL},
          })) {
    return TC2_ERR_INVALID_ARG;
  }

  const Tc2ArchOps* ops = nullptr;
  st = tc2_trunk_get_arch_ops(aid, &ops);
  if (st != TC2_OK || !ops) return (st != TC2_OK) ? st : TC2_ERR_UNSUPPORTED_ARCH;

  Tc2WeightSlabHeader hdr{};
  Tc2BlockWeightOffsets blks[TC2_MAX_EXTRA_MSA_BLOCKS]{};
  tc2::trunk::fill_extra_host_weights(aid, nb, &hdr, blks);

  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.scratch_ptr = args->scratch_ws;
  ctx.scratch_bytes = args->scratch_bytes;
  ctx.cublas_ws_ptr = args->cublas_ws;
  ctx.cublas_ws_bytes = args->cublas_ws_bytes;
  ctx.weight_slab_base = args->slab;
  ctx.tape_base = tape_p;
  ctx.tape_bytes = plan->total_tape_bytes;
  ctx.device_ordinal = static_cast<uint32_t>(dev_ord);
  ctx.arch_id = aid;

  Tc2Dims dims{};
  dims.L = L;
  dims.N_msa = Ne;
  dims.C_z = 128u;
  dims.N_extra = nb;
  dims.opm_first = opm_first;
  dims.empty_extra_msa = 1u;

  Tc2MaskViews masks{};
  masks.seq_mask_u8 = args->seq_mask_u8;
  masks.msa_mask_u8 = args->extra_msa_mask_u8;
  masks.mask_flags = static_cast<uint32_t>(TC2_MASK_PHYSICAL_PAD) |
                     static_cast<uint32_t>(TC2_MASK_LOGICAL_MSA) |
                     (use_drop ? static_cast<uint32_t>(TC2_MASK_DROPPED_VALID) : 0u);
  masks.L = L;
  masks.N_msa = Ne;

  Tc2ExtraMsaRunArgs eargs{};
  eargs.ctx = &ctx;
  eargs.dims = &dims;
  eargs.masks = &masks;
  eargs.plan = plan;
  eargs.z_in_bf16 = args->z_in;
  eargs.keep_extra_pair_u8 = use_drop ? args->keep_extra_pair_u8 : nullptr;
  eargs.pair_kr_f32 = use_drop ? args->pair_kr_f32 : nullptr;
  eargs.z_out_bf16 = args->z_out;
  eargs.dev_err_flag_u32 = args->dev_err_flag_out;
  eargs.eps_tm_in = args->eps_tm_in;
  eargs.eps_tm_out = args->eps_tm_out;
  eargs.eps_ta = args->eps_ta;
  eargs.eps_pt = args->eps_pt;
  eargs.use_dropout = use_drop ? 1u : 0u;
  eargs.save_for_bwd = 1u;
  eargs.use_bf16_opm_denom = args->use_bf16_opm_denom ? 1u : 0u;
  eargs.weight_slab_bytes = args->slab_bytes;
  eargs.host_weight_header = &hdr;
  eargs.host_block_weights = blks;

  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  tc2::trunk::FfiStageTimer prof(cu_stream, "extra_fwd_ext", L, 1u);
  Tc2Status e_st = tc2_trunk_extra_msa_fwd(ops, &eargs);
  if (e_st == TC2_OK &&
      cudaMemcpyAsync(ext_token_out, ext_tok_dev_p, sizeof(uint64_t),
                      cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
    e_st = TC2_ERR_CUDA;
  }
  const Tc2Status prof_st = prof.finish(e_st == TC2_OK);
  return (e_st != TC2_OK) ? e_st : prof_st;
#else
  (void)stream; (void)ext_epoch;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_extra_msa_bwd(
    Tc2StreamHandle stream, const AfmExtraMsaBwdArgs* args) {
  if (!args || !args->dz_out || !args->dz_in || !args->seq_mask_u8 || !args->extra_msa_mask_u8 ||
      !args->slab || !args->tape_in || !args->dev_err_flag_in || !args->dev_err_flag_out ||
      !args->scratch_ws || !args->cublas_ws) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  const bool use_drop = (args->use_dropout != 0u);
  if (args->opm_not_first > 1u) return TC2_ERR_INVALID_ARG;
  const uint8_t opm_first = args->opm_not_first ? 0u : 1u;
  const uint32_t aid = args->arch_id;
  const uint32_t nb = args->num_blocks;
  Tc2Status st = TC2_OK;
  const Tc2TapePlan* plan =
      tc2::trunk::get_cached_extra_plan(aid, args->L, nb, args->preset, &st, opm_first);
  if (!plan || st != TC2_OK) return st;
  uint64_t need_sc = 0ULL;
  st = tc2_trunk_extra_msa_scratch_bytes(args->L, nb, plan, &need_sc);
  if (st != TC2_OK) return st;
  if (args->scratch_bytes < need_sc ||
      args->tape_bytes < plan->total_tape_bytes ||
      args->slab_bytes < tc2::trunk::wl_total_slab_bytes(aid, nb)) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2ArchOps* ops = nullptr;
  st = tc2_trunk_get_arch_ops(aid, &ops);
  if (st != TC2_OK || !ops) return (st != TC2_OK) ? st : TC2_ERR_UNSUPPORTED_ARCH;

  // Validate everything BEFORE copying dev_err_flag into the writable output buffer.
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  if (cudaMemcpyAsync(
          args->dev_err_flag_out, args->dev_err_flag_in,
          sizeof(uint32_t), cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
    return TC2_ERR_CUDA;
  }

  Tc2WeightSlabHeader hdr{};
  Tc2BlockWeightOffsets blks[TC2_MAX_EXTRA_MSA_BLOCKS]{};
  tc2::trunk::fill_extra_host_weights(aid, nb, &hdr, blks);

  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.scratch_ptr = args->scratch_ws;
  ctx.scratch_bytes = args->scratch_bytes;
  ctx.cublas_ws_ptr = args->cublas_ws;
  ctx.cublas_ws_bytes = args->cublas_ws_bytes;
  ctx.weight_slab_base = args->slab;
  ctx.tape_base = const_cast<void*>(args->tape_in);
  ctx.tape_bytes = args->tape_bytes;
  ctx.device_ordinal = static_cast<uint32_t>(tc2::trunk::current_device_ordinal());
  ctx.arch_id = aid;

  Tc2Dims dims{};
  dims.L = args->L;
  dims.N_msa = args->N_extra_msa;
  dims.C_z = 128u;
  dims.N_extra = nb;
  dims.opm_first = opm_first;
  dims.empty_extra_msa = 1u;

  Tc2MaskViews masks{};
  masks.seq_mask_u8 = args->seq_mask_u8;
  masks.msa_mask_u8 = args->extra_msa_mask_u8;
  masks.mask_flags = static_cast<uint32_t>(TC2_MASK_PHYSICAL_PAD) |
                     static_cast<uint32_t>(TC2_MASK_LOGICAL_MSA) |
                     (use_drop ? static_cast<uint32_t>(TC2_MASK_DROPPED_VALID) : 0u);
  masks.L = args->L;
  masks.N_msa = args->N_extra_msa;

  Tc2ExtraMsaRunArgs eargs{};
  eargs.ctx = &ctx;
  eargs.dims = &dims;
  eargs.masks = &masks;
  eargs.plan = plan;
  eargs.keep_extra_pair_u8 = use_drop ? args->keep_extra_pair_u8 : nullptr;
  eargs.pair_kr_f32 = use_drop ? args->pair_kr_f32 : nullptr;
  eargs.dz_out_bf16 = args->dz_out;
  eargs.dz_in_bf16 = args->dz_in;
  eargs.dev_err_flag_u32 = args->dev_err_flag_out;
  eargs.eps_tm_in = args->eps_tm_in;
  eargs.eps_tm_out = args->eps_tm_out;
  eargs.eps_ta = args->eps_ta;
  eargs.eps_pt = args->eps_pt;
  eargs.use_dropout = use_drop ? 1u : 0u;
  eargs.save_for_bwd = 1u;
  eargs.use_bf16_opm_denom = args->use_bf16_opm_denom ? 1u : 0u;
  eargs.add_dz = 0u;
  eargs.weight_slab_bytes = args->slab_bytes;
  eargs.host_weight_header = &hdr;
  eargs.host_block_weights = blks;

  tc2::trunk::FfiStageTimer prof(cu_stream, "extra_bwd", args->L, nb);
  const Tc2Status e_st = tc2_trunk_extra_msa_bwd(ops, &eargs);
  const Tc2Status prof_st = prof.finish(e_st == TC2_OK);
  return (e_st != TC2_OK) ? e_st : prof_st;
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_extra_msa_bwd_ext(
    Tc2StreamHandle stream,
    const AfmExtraMsaBwdArgs* args,
    int32_t ext_slot,
    uint64_t ext_epoch,
    const uint64_t* ext_token_in) {
  if (!args || !args->dz_out || !args->dz_in || !args->seq_mask_u8 || !args->extra_msa_mask_u8 ||
      !args->slab || !args->dev_err_flag_in || !args->dev_err_flag_out ||
      !args->scratch_ws || !args->cublas_ws || !ext_token_in || args->tape_in != nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (ext_slot < 0 || static_cast<uint32_t>(ext_slot) >= tc2::trunk::kExternalTapeMaxSlots) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  if (args->opm_not_first > 1u) return TC2_ERR_INVALID_ARG;
  const bool use_drop = (args->use_dropout != 0u);
  const uint8_t opm_first = args->opm_not_first ? 0u : 1u;
  const uint32_t aid = args->arch_id;
  const uint32_t nb = args->num_blocks;
  const uint32_t L = args->L;
  const uint32_t Ne = args->N_extra_msa;
  if (L == 0u || L > 2048u || Ne == 0u || nb == 0u || nb > TC2_MAX_EXTRA_MSA_BLOCKS) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((reinterpret_cast<uintptr_t>(args->slab) % TC2_WEIGHT_SLAB_ALIGN) != 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t expected_slab = afm_core_weight_slab_bytes(aid, nb);
  if (expected_slab == 0ULL || args->slab_bytes != expected_slab) {
    return TC2_ERR_INVALID_ARG;
  }
  Tc2Status st = TC2_OK;
  const Tc2TapePlan* plan =
      tc2::trunk::get_cached_extra_plan(aid, L, nb, args->preset, &st, opm_first);
  if (!plan || st != TC2_OK) return st;
  if (plan->total_tape_bytes == 0ULL) return TC2_ERR_INVALID_ARG;
  uint64_t need_sc = 0ULL;
  st = tc2_trunk_extra_msa_scratch_bytes(L, nb, plan, &need_sc);
  if (st != TC2_OK) return st;
  if (args->scratch_bytes < need_sc || args->slab_bytes < tc2::trunk::wl_total_slab_bytes(aid, nb)) {
    return TC2_ERR_INVALID_ARG;
  }

  int dev_ord = -1;
  if (!tc2::trunk::current_device_ordinal_checked(&dev_ord)) return TC2_ERR_CUDA;
  void* tape_p = nullptr;
  uint64_t mapped_b = 0ULL;
  st = tc2::trunk::ext_tape_lookup(
      dev_ord, static_cast<uint32_t>(ext_slot), plan->total_tape_bytes,
      ext_epoch, &tape_p, nullptr, &mapped_b);
  if (st != TC2_OK) return st;

  const uint64_t z_bytes = static_cast<uint64_t>(L) * L * 128ULL * 2ULL;
  const uint64_t keep_p_b = use_drop ? static_cast<uint64_t>(nb) * 4ULL * L * 128ULL : 0ULL;
  if (!tc2::trunk::core_check_disjoint_ranges(
          {
              {args->dz_in, z_bytes},
              {args->dev_err_flag_out, sizeof(uint32_t)},
              {args->scratch_ws, args->scratch_bytes},
              {args->cublas_ws, args->cublas_ws_bytes},
          },
          {
              {args->dz_out, z_bytes},
              {args->seq_mask_u8, static_cast<uint64_t>(L)},
              {args->extra_msa_mask_u8, static_cast<uint64_t>(Ne) * L},
              {args->slab, args->slab_bytes},
              {tape_p, mapped_b},
              {ext_token_in, sizeof(uint64_t)},
              {args->dev_err_flag_in, sizeof(uint32_t)},
              {use_drop ? args->keep_extra_pair_u8 : nullptr, keep_p_b},
              {use_drop ? args->pair_kr_f32 : nullptr, use_drop ? sizeof(float) : 0ULL},
          })) {
    return TC2_ERR_INVALID_ARG;
  }

  const Tc2ArchOps* ops = nullptr;
  st = tc2_trunk_get_arch_ops(aid, &ops);
  if (st != TC2_OK || !ops) return (st != TC2_OK) ? st : TC2_ERR_UNSUPPORTED_ARCH;

  // Validate everything BEFORE copying dev_err_flag into the writable output buffer.
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  if (cudaMemcpyAsync(
          args->dev_err_flag_out, args->dev_err_flag_in,
          sizeof(uint32_t), cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
    return TC2_ERR_CUDA;
  }

  Tc2WeightSlabHeader hdr{};
  Tc2BlockWeightOffsets blks[TC2_MAX_EXTRA_MSA_BLOCKS]{};
  tc2::trunk::fill_extra_host_weights(aid, nb, &hdr, blks);

  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.scratch_ptr = args->scratch_ws;
  ctx.scratch_bytes = args->scratch_bytes;
  ctx.cublas_ws_ptr = args->cublas_ws;
  ctx.cublas_ws_bytes = args->cublas_ws_bytes;
  ctx.weight_slab_base = args->slab;
  ctx.tape_base = tape_p;
  ctx.tape_bytes = plan->total_tape_bytes;
  ctx.device_ordinal = static_cast<uint32_t>(dev_ord);
  ctx.arch_id = aid;

  Tc2Dims dims{};
  dims.L = L;
  dims.N_msa = Ne;
  dims.C_z = 128u;
  dims.N_extra = nb;
  dims.opm_first = opm_first;
  dims.empty_extra_msa = 1u;

  Tc2MaskViews masks{};
  masks.seq_mask_u8 = args->seq_mask_u8;
  masks.msa_mask_u8 = args->extra_msa_mask_u8;
  masks.mask_flags = static_cast<uint32_t>(TC2_MASK_PHYSICAL_PAD) |
                     static_cast<uint32_t>(TC2_MASK_LOGICAL_MSA) |
                     (use_drop ? static_cast<uint32_t>(TC2_MASK_DROPPED_VALID) : 0u);
  masks.L = L;
  masks.N_msa = Ne;

  Tc2ExtraMsaRunArgs eargs{};
  eargs.ctx = &ctx;
  eargs.dims = &dims;
  eargs.masks = &masks;
  eargs.plan = plan;
  eargs.keep_extra_pair_u8 = use_drop ? args->keep_extra_pair_u8 : nullptr;
  eargs.pair_kr_f32 = use_drop ? args->pair_kr_f32 : nullptr;
  eargs.dz_out_bf16 = args->dz_out;
  eargs.dz_in_bf16 = args->dz_in;
  eargs.dev_err_flag_u32 = args->dev_err_flag_out;
  eargs.eps_tm_in = args->eps_tm_in;
  eargs.eps_tm_out = args->eps_tm_out;
  eargs.eps_ta = args->eps_ta;
  eargs.eps_pt = args->eps_pt;
  eargs.use_dropout = use_drop ? 1u : 0u;
  eargs.save_for_bwd = 1u;
  eargs.use_bf16_opm_denom = args->use_bf16_opm_denom ? 1u : 0u;
  eargs.add_dz = 0u;
  eargs.weight_slab_bytes = args->slab_bytes;
  eargs.host_weight_header = &hdr;
  eargs.host_block_weights = blks;

  tc2::trunk::FfiStageTimer prof(cu_stream, "extra_bwd_ext", L, nb);
  const Tc2Status e_st = tc2_trunk_extra_msa_bwd(ops, &eargs);
  const Tc2Status prof_st = prof.finish(e_st == TC2_OK);
  return (e_st != TC2_OK) ? e_st : prof_st;
#else
  (void)stream; (void)ext_epoch;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_sm_fwd(Tc2StreamHandle stream, const AfmSmFwdArgs* args) {
  if (!args || !args->single_in || !args->pair_in || !args->aatype_i32 || !args->seq_mask_u8 ||
      !args->slab || !args->traj_out || !args->atom14_out || !args->atom37_out ||
      !args->angles_out || !args->act_out || !args->scratch_ws || !args->cublas_ws) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  const bool save = (args->save_for_bwd != 0u);
  const bool use_drop = (args->use_dropout != 0u);
  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.scratch_ptr = args->scratch_ws;
  ctx.scratch_bytes = args->scratch_bytes;
  ctx.cublas_ws_ptr = args->cublas_ws;
  ctx.cublas_ws_bytes = args->cublas_ws_bytes;
  ctx.weight_slab_base = args->slab;
  ctx.tape_base = save ? args->tape_out : nullptr;
  ctx.tape_bytes = save ? args->tape_bytes : 0ULL;
  ctx.device_ordinal = static_cast<uint32_t>(tc2::trunk::current_device_ordinal());
  ctx.arch_id = static_cast<uint32_t>(TC2_ARCH_ID);

  Tc2SmDims dims{};
  dims.L = args->L;
  dims.num_layers = args->num_layers;
  dims.c_s = TC2_SM_C_S;
  dims.c_z = TC2_SM_C_Z;
  dims.num_head = TC2_SM_H;
  dims.use_dropout = use_drop ? 1u : 0u;
  dims.stop_rot_gradient = args->stop_rot_gradient ? 1u : 0u;
  dims.rec0_bb_only = args->rec0_bb_only ? 1u : 0u;
  dims.save_for_bwd = save ? 1u : 0u;
  dims.use_bf16_pair_cache = 0u;
  dims.use_tf32_gemm = args->use_tf32_gemm ? 1u : 0u;
  dims.has_scalar_bias = args->has_scalar_bias ? 1u : 0u;
  dims.eps = args->eps;
  dims.position_scale = args->position_scale;

  Tc2MaskViews masks{};
  masks.seq_mask_u8 = args->seq_mask_u8;
  masks.mask_flags = static_cast<uint32_t>(TC2_MASK_PHYSICAL_PAD) |
                     (use_drop ? static_cast<uint32_t>(TC2_MASK_DROPPED_VALID) : 0u);
  masks.L = args->L;

  Tc2SmWeightSlabDesc wdesc{};
  wdesc.slab_bytes = args->slab_bytes;
  wdesc.expected_magic = TC2_SM_WEIGHT_SLAB_VERSION;
  wdesc.flags = TC2_SM_WFLAG_FP32_PACKED | TC2_SM_WFLAG_QKV_PACKED | TC2_SM_WFLAG_HAIKU_IN_OUT;

  Tc2SmFwdArgs sargs{};
  sargs.ctx = &ctx;
  sargs.dims = &dims;
  sargs.masks = &masks;
  sargs.weight_desc = &wdesc;
  sargs.aatype_i32 = args->aatype_i32;
  sargs.single_in = args->single_in;
  sargs.pair_in = args->pair_in;
  sargs.init_rigid_in = (args->has_init_rigid != 0u) ? args->init_rigid_in : nullptr;
  sargs.keep_sm_u8 = use_drop ? args->keep_sm_u8 : nullptr;
  sargs.sm_kr_f32 = use_drop ? args->sm_kr_f32 : nullptr;
  sargs.traj_out = args->traj_out;
  sargs.final_atom14_out = args->atom14_out;
  sargs.final_atom37_out = args->atom37_out;
  sargs.angles_out = args->angles_out;
  sargs.act_out = args->act_out;

  const bool use_legacy_sm = tc2::trunk::sm_legacy_enabled() || (args->use_tf32_gemm != 0u);
  tc2::trunk::FfiStageTimer prof(
      static_cast<cudaStream_t>(stream),
      use_legacy_sm ? "sm_fwd_legacy" : "sm_fwd",
      args->L,
      save ? 1u : 0u);
  const Tc2Status s_st = use_legacy_sm ? tc2_trunk_sm_forward(&sargs) : tc2_trunk_sm_mf_forward(&sargs);
  const Tc2Status prof_st = prof.finish(s_st == TC2_OK);
  return (s_st != TC2_OK) ? s_st : prof_st;
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_sm_bwd(Tc2StreamHandle stream, const AfmSmBwdArgs* args) {
  if (!args || !args->single_in || !args->pair_in || !args->aatype_i32 || !args->seq_mask_u8 ||
      !args->slab || !args->tape_in || !args->d_traj_in || !args->d_atom14_in ||
      !args->d_atom37_in || !args->d_angles_in || !args->d_act_in ||
      !args->d_single_out || !args->d_pair_out || !args->scratch_ws || !args->cublas_ws) {
    return TC2_ERR_INVALID_ARG;
  }
#if AFM_CORE_HAS_CUDA
  const bool use_drop = (args->use_dropout != 0u);
  Tc2ExecContext ctx{};
  ctx.stream = stream;
  ctx.scratch_ptr = args->scratch_ws;
  ctx.scratch_bytes = args->scratch_bytes;
  ctx.cublas_ws_ptr = args->cublas_ws;
  ctx.cublas_ws_bytes = args->cublas_ws_bytes;
  ctx.weight_slab_base = args->slab;
  ctx.tape_base = const_cast<void*>(args->tape_in);
  ctx.tape_bytes = args->tape_bytes;
  ctx.device_ordinal = static_cast<uint32_t>(tc2::trunk::current_device_ordinal());
  ctx.arch_id = static_cast<uint32_t>(TC2_ARCH_ID);

  Tc2SmDims dims{};
  dims.L = args->L;
  dims.num_layers = args->num_layers;
  dims.c_s = TC2_SM_C_S;
  dims.c_z = TC2_SM_C_Z;
  dims.num_head = TC2_SM_H;
  dims.use_dropout = use_drop ? 1u : 0u;
  dims.stop_rot_gradient = args->stop_rot_gradient ? 1u : 0u;
  dims.rec0_bb_only = args->rec0_bb_only ? 1u : 0u;
  dims.save_for_bwd = 1u;
  dims.use_bf16_pair_cache = 0u;
  dims.use_tf32_gemm = args->use_tf32_gemm ? 1u : 0u;
  dims.has_scalar_bias = args->has_scalar_bias ? 1u : 0u;
  dims.eps = args->eps;
  dims.position_scale = args->position_scale;

  Tc2MaskViews masks{};
  masks.seq_mask_u8 = args->seq_mask_u8;
  masks.mask_flags = static_cast<uint32_t>(TC2_MASK_PHYSICAL_PAD) |
                     (use_drop ? static_cast<uint32_t>(TC2_MASK_DROPPED_VALID) : 0u);
  masks.L = args->L;

  Tc2SmWeightSlabDesc wdesc{};
  wdesc.slab_bytes = args->slab_bytes;
  wdesc.expected_magic = TC2_SM_WEIGHT_SLAB_VERSION;
  wdesc.flags = TC2_SM_WFLAG_FP32_PACKED | TC2_SM_WFLAG_QKV_PACKED | TC2_SM_WFLAG_HAIKU_IN_OUT;

  Tc2SmBwdArgs sargs{};
  sargs.ctx = &ctx;
  sargs.dims = &dims;
  sargs.masks = &masks;
  sargs.weight_desc = &wdesc;
  sargs.aatype_i32 = args->aatype_i32;
  sargs.single_in = args->single_in;
  sargs.pair_in = args->pair_in;
  sargs.init_rigid_in = (args->has_init_rigid != 0u) ? args->init_rigid_in : nullptr;
  sargs.keep_sm_u8 = use_drop ? args->keep_sm_u8 : nullptr;
  sargs.sm_kr_f32 = use_drop ? args->sm_kr_f32 : nullptr;
  sargs.d_traj_in = args->d_traj_in;
  sargs.d_final_atom14_in = args->d_atom14_in;
  sargs.d_final_atom37_in = args->d_atom37_in;
  sargs.d_angles_in = args->d_angles_in;
  sargs.d_act_in = args->d_act_in;
  sargs.d_single_out = args->d_single_out;
  sargs.d_pair_out = args->d_pair_out;
  sargs.d_init_act_out = nullptr;

  const bool use_legacy_sm = tc2::trunk::sm_legacy_enabled() || (args->use_tf32_gemm != 0u);
  tc2::trunk::FfiStageTimer prof(
      static_cast<cudaStream_t>(stream),
      use_legacy_sm ? "sm_bwd_legacy" : "sm_bwd",
      args->L,
      args->num_layers);
  const Tc2Status s_st = use_legacy_sm ? tc2_trunk_sm_backward(&sargs) : tc2_trunk_sm_mf_backward(&sargs);
  const Tc2Status prof_st = prof.finish(s_st == TC2_OK);
  return (s_st != TC2_OK) ? s_st : prof_st;
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_threefry_evo_masks(
    Tc2StreamHandle stream,
    const uint32_t* root_key,
    const float* msa_p,
    const float* pair_p,
    uint32_t L,
    uint32_t num_blocks,
    uint32_t c_m,
    uint32_t c_z,
    int32_t opm_first,
    int32_t write_msa,
    int32_t write_pair,
    uint32_t* carry_out,
    uint8_t* keep_msa_u8,
    uint8_t* keep_pair_u8) {
#if AFM_CORE_HAS_CUDA
  return tc2_threefry_evo_masks_launch(
      static_cast<cudaStream_t>(stream),
      root_key, msa_p, pair_p, L, num_blocks, c_m, c_z,
      opm_first, write_msa, write_pair, carry_out, keep_msa_u8, keep_pair_u8);
#else
  (void)stream; (void)root_key; (void)msa_p; (void)pair_p;
  (void)L; (void)num_blocks; (void)c_m; (void)c_z;
  (void)opm_first; (void)write_msa; (void)write_pair;
  (void)carry_out; (void)keep_msa_u8; (void)keep_pair_u8;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_threefry_tmpl_masks(
    Tc2StreamHandle stream,
    const uint32_t* tmpl_key,
    const uint32_t* mono_tmpl_keys,
    const float* pair_p,
    uint32_t L,
    uint32_t num_templates,
    uint32_t num_tmpl_blocks,
    uint32_t c_t,
    int32_t multimer_mode,
    uint8_t* keep_tmpl_u8) {
#if AFM_CORE_HAS_CUDA
  return tc2_threefry_tmpl_masks_launch(
      static_cast<cudaStream_t>(stream),
      tmpl_key, mono_tmpl_keys, pair_p, L, num_templates, num_tmpl_blocks, c_t,
      multimer_mode, keep_tmpl_u8);
#else
  (void)stream; (void)tmpl_key; (void)mono_tmpl_keys; (void)pair_p;
  (void)L; (void)num_templates; (void)num_tmpl_blocks; (void)c_t;
  (void)multimer_mode; (void)keep_tmpl_u8;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_threefry_sm_masks(
    Tc2StreamHandle stream,
    const uint32_t* sm_key,
    const float* sm_p,
    uint32_t L,
    uint32_t num_sm_layers,
    uint32_t c_s,
    uint8_t* keep_sm_u8) {
#if AFM_CORE_HAS_CUDA
  return tc2_threefry_sm_masks_launch(
      static_cast<cudaStream_t>(stream),
      sm_key, sm_p, L, num_sm_layers, c_s, keep_sm_u8);
#else
  (void)stream; (void)sm_key; (void)sm_p;
  (void)L; (void)num_sm_layers; (void)c_s; (void)keep_sm_u8;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_threefry_all_masks(
    Tc2StreamHandle stream, const AfmThreefryAllArgs* args) {
  if (!args) return TC2_ERR_INVALID_ARG;
#if AFM_CORE_HAS_CUDA
  return tc2_trunk_gen_all_masks_threefry_launch(
      static_cast<cudaStream_t>(stream),
      args->evo_root, args->sm_root, args->mono_tmpl_keys,
      args->msa_p, args->pair_p, args->sm_p,
      args->L, args->num_main_blocks, args->num_extra_blocks,
      args->num_templates, args->num_tmpl_blocks, args->num_sm_layers,
      args->c_m, args->c_z, args->c_e, args->c_t, args->c_s,
      args->opm_first, args->multimer_mode, args->include_af_split, args->template_enabled,
      args->has_extra_msa, args->has_tmpl, args->has_sm,
      args->keep_main_msa_u8, args->keep_main_pair_u8, args->keep_extra_pair_u8,
      args->keep_extra_msa_u8, args->keep_tmpl_u8, args->keep_sm_u8);
#else
  (void)stream;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

AFM_EXPORT Tc2Status afm_core_ext_tape_reserve(
    int dev,
    uint32_t slot,
    uint64_t bytes,
    uint64_t plan_hash_u64,
    uint64_t reserve_va_hint_bytes,
    uint64_t* out_base_addr,
    uint64_t* out_mapped_bytes,
    uint64_t* out_epoch,
    uint8_t* out_used_vmm) {
  tc2::trunk::Tc2ExternalTapeSlotInfo info{};
  const Tc2Status st = tc2::trunk::ext_tape_reserve(
      dev, slot, bytes, plan_hash_u64, reserve_va_hint_bytes, &info);
  if (st != TC2_OK) return st;
  if (out_base_addr) *out_base_addr = info.base_addr;
  if (out_mapped_bytes) *out_mapped_bytes = info.mapped_bytes;
  if (out_epoch) *out_epoch = info.epoch;
  if (out_used_vmm) *out_used_vmm = info.used_vmm;
  return TC2_OK;
}

AFM_EXPORT Tc2Status afm_core_ext_tape_query(
    int dev,
    uint32_t slot,
    uint64_t* out_base_addr,
    uint64_t* out_mapped_bytes,
    uint64_t* out_active_bytes,
    uint64_t* out_epoch,
    uint8_t* out_used_vmm) {
  tc2::trunk::Tc2ExternalTapeSlotInfo info{};
  const Tc2Status st = tc2::trunk::ext_tape_query(dev, slot, &info);
  if (st != TC2_OK) return st;
  if (out_base_addr) *out_base_addr = info.base_addr;
  if (out_mapped_bytes) *out_mapped_bytes = info.mapped_bytes;
  if (out_active_bytes) *out_active_bytes = info.active_bytes;
  if (out_epoch) *out_epoch = info.epoch;
  if (out_used_vmm) *out_used_vmm = info.used_vmm;
  return TC2_OK;
}

AFM_EXPORT Tc2Status afm_core_ext_tape_release(int dev, uint32_t slot) {
  return tc2::trunk::ext_tape_release(dev, slot);
}

AFM_EXPORT Tc2Status afm_core_ext_tape_release_all(void) {
  return tc2::trunk::ext_tape_release_all();
}

AFM_EXPORT Tc2Status afm_core_mxfp8_cache_prepare(
    int dev,
    uint64_t bf16_slab_addr,
    uint64_t slab_bytes,
    uint32_t arch_id,
    uint32_t num_blocks,
    uint64_t slab_epoch,
    Tc2StreamHandle stream) {
#if AFM_CORE_HAS_CUDA && (TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89)
  (void)tc2::trunk::g_mxfp8_lookup_registered;
  return tc2::trunk::mxfp8_cache_prepare_impl(
      dev, bf16_slab_addr, slab_bytes, arch_id, num_blocks, slab_epoch,
      static_cast<cudaStream_t>(stream));
#else
  (void)dev; (void)bf16_slab_addr; (void)slab_bytes; (void)arch_id;
  (void)num_blocks; (void)stream;
  if (!tc2::trunk::fp8_env_enabled() && !tc2::trunk::fp8_run_auth_active()) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  if (tc2::trunk::fp8_f16_acc_env_enabled_core()) return TC2_ERR_INVALID_ARG;
  if (slab_epoch == 0ULL) return TC2_ERR_INVALID_ARG;
  return TC2_OK;
#endif
}

AFM_EXPORT Tc2Status afm_core_mxfp8_cache_release(
    int dev, uint64_t bf16_slab_addr, uint32_t num_blocks, uint64_t slab_epoch) {
#if AFM_CORE_HAS_CUDA && (TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89)
  if (slab_epoch == 0ULL) return TC2_ERR_INVALID_ARG;
  tc2::trunk::MxFp8CacheEntry extracted{};
  bool found = false;
  auto& s = tc2::trunk::mxfp8_cache_state();
  std::unique_lock<std::shared_mutex> dispatch_wlk(s.dispatch_mu);
  {
    std::lock_guard<std::mutex> lk(s.mu);
    auto it = s.entries.find(std::make_tuple(
        dev, static_cast<uintptr_t>(bf16_slab_addr), num_blocks, slab_epoch));
    if (it != s.entries.end()) {
      s.total_bytes.fetch_sub(it->second.total_bytes, std::memory_order_relaxed);
      extracted = it->second;
      s.entries.erase(it);
      s.entry_count.store(static_cast<uint64_t>(s.entries.size()), std::memory_order_release);
      found = true;
    }
  }
  if (found) tc2::trunk::mxfp8_cache_sync_and_free_entry(extracted);
  return TC2_OK;
#else
  (void)dev; (void)bf16_slab_addr; (void)num_blocks;
  if (slab_epoch == 0ULL) return TC2_ERR_INVALID_ARG;
  return TC2_OK;
#endif
}

AFM_EXPORT Tc2Status afm_core_mxfp8_cache_release_all(void) {
#if AFM_CORE_HAS_CUDA && (TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89)
  std::map<tc2::trunk::MxFp8CacheKey, tc2::trunk::MxFp8CacheEntry> drained;
  auto& s = tc2::trunk::mxfp8_cache_state();
  std::unique_lock<std::shared_mutex> dispatch_wlk(s.dispatch_mu);
  {
    std::lock_guard<std::mutex> lk(s.mu);
    drained.swap(s.entries);
    s.total_bytes.store(0ULL, std::memory_order_release);
    s.entry_count.store(0ULL, std::memory_order_release);
  }
  std::map<int, bool> synced_dev;
  int orig_dev = 0;
  const bool have_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);
  int cur_dev = orig_dev;
  for (auto& kv : drained) {
    auto& e = kv.second;
    if (!e.dev_buf) continue;
    if (have_orig && e.dev >= 0 && e.dev != cur_dev) {
      (void)cudaSetDevice(e.dev);
      cur_dev = e.dev;
    }
    if (!synced_dev[e.dev]) {
      (void)cudaDeviceSynchronize();
      synced_dev[e.dev] = true;
    }
    (void)cudaFree(e.dev_buf);
    e.dev_buf = nullptr;
  }
  if (have_orig && cur_dev != orig_dev) (void)cudaSetDevice(orig_dev);
  return TC2_OK;
#else
  return TC2_OK;
#endif
}

AFM_EXPORT uint64_t afm_core_mxfp8_quant_call_count(void) {
#if AFM_CORE_HAS_CUDA && (TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89)
  return tc2::trunk::mxfp8_cache_state().quant_calls.load(std::memory_order_acquire);
#else
  return 0ULL;
#endif
}

AFM_EXPORT uint64_t afm_core_mxfp8_cache_entry_count(void) {
#if AFM_CORE_HAS_CUDA && (TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89)
  return tc2::trunk::mxfp8_cache_state().entry_count.load(std::memory_order_acquire);
#else
  return 0ULL;
#endif
}

AFM_EXPORT uint64_t afm_core_mxfp8_cache_bytes(void) {
#if AFM_CORE_HAS_CUDA && (TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89)
  return tc2::trunk::mxfp8_cache_state().total_bytes.load(std::memory_order_acquire);
#else
  return 0ULL;
#endif
}

// ---------------------------------------------------------------------------
// Transitional ctypes tc2_trunk_* exports delegating cleanly to afm_core_*
// ---------------------------------------------------------------------------

TC2_EXPORT int tc2_trunk_warmup_dev(int dev) {
  return static_cast<int>(afm_core_warmup_dev(dev));
}

TC2_EXPORT int tc2_trunk_warmup() {
  return static_cast<int>(afm_core_warmup_dev(tc2::trunk::current_device_ordinal()));
}

TC2_EXPORT int tc2_trunk_meta(
    uint32_t arch_id,
    uint32_t num_blocks,
    uint32_t* out_abi_ver,
    uint32_t* out_arch_id,
    uint64_t* out_caps,
    uint64_t* out_slab_bytes,
    int32_t* out_num_sms) {
  return static_cast<int>(afm_core_meta(
      arch_id, num_blocks, out_abi_ver, out_arch_id, out_caps, out_slab_bytes, out_num_sms));
}

TC2_EXPORT uint64_t tc2_trunk_extra_scratch_bytes(
    uint32_t L, uint32_t N_msa, uint32_t mode) {
  return afm_core_extra_scratch_bytes(L, N_msa, mode);
}

TC2_EXPORT uint64_t tc2_trunk_weight_slab_bytes(uint32_t arch_id, uint32_t num_blocks) {
  return afm_core_weight_slab_bytes(arch_id, num_blocks);
}

TC2_EXPORT int tc2_trunk_extra_msa_plan_sizes(
    uint32_t arch_id,
    uint32_t L,
    uint32_t n_extra,
    uint32_t preset,
    uint64_t* out_tape_bytes,
    uint64_t* out_scratch_bytes) {
  return static_cast<int>(afm_core_extra_msa_plan_sizes(
      arch_id, L, n_extra, preset, out_tape_bytes, out_scratch_bytes));
}

TC2_EXPORT int tc2_trunk_ext_tape_reserve(
    int dev,
    uint32_t slot,
    uint64_t bytes,
    uint64_t plan_hash_u64,
    uint64_t reserve_va_hint_bytes,
    uint64_t* out_base_addr,
    uint64_t* out_mapped_bytes,
    uint64_t* out_epoch,
    uint8_t* out_used_vmm) {
  return static_cast<int>(afm_core_ext_tape_reserve(
      dev, slot, bytes, plan_hash_u64, reserve_va_hint_bytes,
      out_base_addr, out_mapped_bytes, out_epoch, out_used_vmm));
}

TC2_EXPORT int tc2_trunk_ext_tape_query(
    int dev,
    uint32_t slot,
    uint64_t* out_base_addr,
    uint64_t* out_mapped_bytes,
    uint64_t* out_active_bytes,
    uint64_t* out_epoch,
    uint8_t* out_used_vmm) {
  return static_cast<int>(afm_core_ext_tape_query(
      dev, slot, out_base_addr, out_mapped_bytes, out_active_bytes, out_epoch, out_used_vmm));
}

TC2_EXPORT int tc2_trunk_ext_tape_release(int dev, uint32_t slot) {
  return static_cast<int>(afm_core_ext_tape_release(dev, slot));
}

TC2_EXPORT int tc2_trunk_ext_tape_release_all(void) {
  return static_cast<int>(afm_core_ext_tape_release_all());
}

TC2_EXPORT int tc2_trunk_mxfp8_cache_prepare(
    int dev,
    uint64_t bf16_slab_addr,
    uint64_t slab_bytes,
    uint32_t arch_id,
    uint32_t num_blocks,
    uint64_t slab_epoch,
    void* stream_v) {
  return static_cast<int>(afm_core_mxfp8_cache_prepare(
      dev, bf16_slab_addr, slab_bytes, arch_id, num_blocks, slab_epoch,
      static_cast<Tc2StreamHandle>(stream_v)));
}

TC2_EXPORT int tc2_trunk_mxfp8_cache_release(
    int dev, uint64_t bf16_slab_addr, uint32_t num_blocks, uint64_t slab_epoch) {
  return static_cast<int>(afm_core_mxfp8_cache_release(
      dev, bf16_slab_addr, num_blocks, slab_epoch));
}

TC2_EXPORT int tc2_trunk_mxfp8_cache_release_all(void) {
  return static_cast<int>(afm_core_mxfp8_cache_release_all());
}

TC2_EXPORT uint64_t tc2_trunk_mxfp8_quant_call_count(void) {
  return afm_core_mxfp8_quant_call_count();
}

TC2_EXPORT uint64_t tc2_trunk_mxfp8_cache_entry_count(void) {
  return afm_core_mxfp8_cache_entry_count();
}

TC2_EXPORT uint64_t tc2_trunk_mxfp8_cache_bytes(void) {
  return afm_core_mxfp8_cache_bytes();
}

}  // extern "C"
