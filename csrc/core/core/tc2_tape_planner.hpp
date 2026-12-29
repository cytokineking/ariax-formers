// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../abi/tc2_tape_abi.h"
#include "../abi/tc2_trunk_abi.h"
#include "../abi/tc2_weights_abi.h"
#include "tc2_raii.hpp"

namespace tc2::trunk {

// Verifies that all registered half-open byte intervals [start, end) are aligned,
// overflow-free, contained within [min_offset, capacity_bytes], and pairwise non-overlapping.
class IntervalLivenessVerifier {
 public:
  struct Interval {
    uint64_t start = 0;
    uint64_t end = 0;
    const char* label = "";
  };

  explicit IntervalLivenessVerifier(uint64_t alignment = TC2_CACHE_ALIGN) noexcept
      : alignment_(alignment) {}

  void clear() noexcept { intervals_.clear(); }
  void reserve(size_t n) { intervals_.reserve(n); }

  bool add(uint64_t offset, uint64_t bytes, const char* label = "") {
    if (bytes == 0) {
      return true;  // Absent / empty slice occupies no bytes.
    }
    uint64_t end = 0;
    if (!CheckedOffset::checked_add(offset, bytes, &end)) {
      return false;
    }
    intervals_.push_back(Interval{offset, end, label ? label : ""});
    return true;
  }

  bool add_slice(const Tc2TapeSlice& s, const char* label = "") {
    return add(s.offset, s.bytes, label);
  }

  // Returns TC2_OK iff all intervals are aligned, within [min_offset, capacity_bytes], and disjoint.
  [[nodiscard]] Tc2Status verify(
      uint64_t capacity_bytes, std::string* err_out = nullptr, uint64_t min_offset = 0) const;

  [[nodiscard]] size_t count() const noexcept { return intervals_.size(); }

 private:
  uint64_t alignment_ = TC2_CACHE_ALIGN;
  std::vector<Interval> intervals_;
};

// Composable zero-wasted-replay save masks (zero ABI change to tc2_tape_abi.h).
inline constexpr uint32_t kSaveMaskT2Lite =
    TC2_SAVE_Z_BOUNDS | TC2_SAVE_M_TRACK | TC2_SAVE_PT_1BIT | TC2_SAVE_LN_STATS;
inline constexpr uint32_t kSaveMaskT3Tm =
    kSaveMaskT2Lite | TC2_SAVE_TRIMUL_TRI | TC2_SAVE_TM_PLANES | TC2_SAVE_TM_PROJ_GATE;
inline constexpr uint32_t kSaveMaskT3Ta =
    kSaveMaskT2Lite | TC2_SAVE_TRIATTN_O_LSE | TC2_SAVE_TA_QKVG;
// W10A-2: Partial attention O+LSE masks (Hopper sm_90a F1-only replay skips F2F3!).
inline constexpr uint32_t kSaveMaskT2LiteOlse =
    kSaveMaskT2Lite | TC2_SAVE_TRIATTN_O_LSE;
inline constexpr uint32_t kSaveMaskT3TmOlse =
    kSaveMaskT3Tm | TC2_SAVE_TRIATTN_O_LSE;

// Pure-CPU compile-time planner producing exact 256B-aligned per-block tape descriptors
// and budget feasibility checks prior to XLA/JAX compilation.
Tc2Status plan_trunk_tape_cpp(const Tc2TapePlanRequest& req, Tc2TapePlan* out_plan);

// Graded planner overload supporting an explicit save_mask for the k high-tier blocks
// while preserving sizeof(Tc2TapePlanRequest) == 72 and the frozen C ABI.
Tc2Status plan_trunk_tape_graded_cpp(
    const Tc2TapePlanRequest& req, uint32_t high_save_mask, Tc2TapePlan* out_plan);

// Pure-CPU overload allowing a caller (e.g. trunk_ffi.cpp) to pass an explicitly resolved
// T2Z mode (0/1/2), or kT2zModeAuto (3) to resolve from TC2_TRUNK_T2Z + total_vram_bytes.
Tc2Status plan_trunk_tape_graded_t2z_cpp(
    const Tc2TapePlanRequest& req, uint32_t high_save_mask, uint32_t t2z_mode_override,
    Tc2TapePlan* out_plan);

// Shared pure-CPU TC2_TRUNK_T2Z env reader (returns 0/1/2 or 3 for auto) and VRAM resolver.
uint32_t tc2_t2z_mode_env_raw() noexcept;
uint32_t tc2_resolve_t2z_mode_for_vram(uint64_t total_vram_bytes) noexcept;

// Independently checks every block and slice interval in a materialized Tc2TapePlan.
Tc2Status verify_tape_plan_cpp(const Tc2TapePlan& plan, std::string* err_out = nullptr);

// Helper returning the nominal packed BF16 Evoformer weight slab size per model.
uint64_t estimate_model_weight_slab_bytes(uint32_t arch_id, uint32_t num_blocks) noexcept;

// Helper mapping preset enum to its canonical Tc2SaveGroupMask.
uint32_t preset_save_mask(uint32_t preset) noexcept;

// Helper computing per-block TC2_TAPE_FMT_* mask for (fp8_tape_mode, tier, save_mask).
// Always returns 0 when fp8_tape_mode == 0 or tier <= TC2_TAPE_TIER_1_CKPT_ONLY (HybB+ Law).
uint8_t compute_tape_fmt_mask(uint32_t fp8_tape_mode, uint32_t tier, uint32_t save_mask) noexcept;

// Shared exact TriAttn compact/padded element count and harness extra scratch sizing.
bool compute_ta_s_pad_u32(uint32_t arch_id, uint32_t L, uint32_t* out_ta_s_pad) noexcept;
bool compute_ta_elems_u64(
    uint32_t arch_id, uint32_t L, uint32_t ta_s_pad, uint64_t* out_elems) noexcept;
bool compute_harness_extra_scratch_bytes_checked(
    uint32_t arch_id, uint32_t L, uint32_t N_msa, uint32_t mode, uint64_t* out_bytes) noexcept;
// Shared Hopper S1 no-tm_ps predicate so persistent replay sizing matches planner geometry identically.
// 3-arg form is strictly for main 48-block Evoformer; 5-arg form includes Extra-MSA provenance.
bool sm90_s1_nops_active_for_plan(uint32_t arch_id, uint32_t num_blocks, uint32_t L) noexcept;
bool sm90_s1_nops_active_for_plan_ex(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa, uint8_t opm_first) noexcept;
// W16-3 shared pure-CPU predicates across planner, evoformer_48, and aux_evo_engine.
bool extra_graded_enabled_for_plan() noexcept;
bool sm120_tm_nops_active_for_plan(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa,
    uint8_t opm_first = 1u) noexcept;
bool sm90_tm_ab_pitch64_active_for_plan(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa,
    uint8_t opm_first) noexcept;
uint32_t sm90_tm_ab_pitch64_pad(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa,
    uint8_t opm_first, uint32_t tm_l_pad) noexcept;
bool extra_ta_kv_only_active_for_plan(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa,
    uint8_t opm_first, uint32_t ta_y_cols, bool db_atomic) noexcept;
bool sm90_extra_tm_gs_active_for_plan(uint32_t arch_id, uint32_t L) noexcept;
uint32_t extra_msa_preset_save_mask(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa,
    uint8_t opm_first, uint32_t ta_y_cols, bool db_atomic, uint32_t preset) noexcept;

}  // namespace tc2::trunk
