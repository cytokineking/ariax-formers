// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>

#include "../abi/tc2_arch_ops.h"
#include "../abi/tc2_tape_abi.h"
#include "../abi/tc2_trunk_abi.h"
#include "../abi/tc2_weights_abi.h"
#include "tc2_raii.hpp"
#include "tc2_tape_planner.hpp"

// Compile-time standard-layout guarantees across every frozen ABI struct.
static_assert(std::is_standard_layout_v<Tc2Dims>);
static_assert(std::is_standard_layout_v<Tc2TensorView>);
static_assert(std::is_standard_layout_v<Tc2ConstTensorView>);
static_assert(std::is_standard_layout_v<Tc2LnStatsOut>);
static_assert(std::is_standard_layout_v<Tc2CotangentSpec>);
static_assert(std::is_standard_layout_v<Tc2BackwardGradInputs>);
static_assert(std::is_standard_layout_v<Tc2MaskViews>);
static_assert(std::is_standard_layout_v<Tc2SublayerWeightDesc>);
static_assert(std::is_standard_layout_v<Tc2BlockWeightOffsets>);
static_assert(std::is_standard_layout_v<Tc2WeightSlabHeader>);
static_assert(std::is_standard_layout_v<Tc2TapeSlice>);
static_assert(std::is_standard_layout_v<Tc2BlockTapeDesc>);
static_assert(std::is_standard_layout_v<Tc2TapePlan>);
static_assert(std::is_standard_layout_v<Tc2TapePlanRequest>);
static_assert(std::is_standard_layout_v<Tc2ExecContext>);
static_assert(std::is_standard_layout_v<Tc2PackBlockArgs>);
static_assert(std::is_standard_layout_v<Tc2TriMulFwdArgs>);
static_assert(std::is_standard_layout_v<Tc2TriMulBwdArgs>);
static_assert(std::is_standard_layout_v<Tc2TriAttnFwdArgs>);
static_assert(std::is_standard_layout_v<Tc2TriAttnBwdArgs>);
static_assert(std::is_standard_layout_v<Tc2PairTransFwdArgs>);
static_assert(std::is_standard_layout_v<Tc2PairTransBwdArgs>);
static_assert(std::is_standard_layout_v<Tc2OpmFwdArgs>);
static_assert(std::is_standard_layout_v<Tc2OpmBwdArgs>);
static_assert(std::is_standard_layout_v<Tc2MsaRowFwdArgs>);
static_assert(std::is_standard_layout_v<Tc2MsaRowBwdArgs>);
static_assert(std::is_standard_layout_v<Tc2MsaColFwdArgs>);
static_assert(std::is_standard_layout_v<Tc2MsaColBwdArgs>);
static_assert(std::is_standard_layout_v<Tc2MsaTransFwdArgs>);
static_assert(std::is_standard_layout_v<Tc2MsaTransBwdArgs>);
static_assert(std::is_standard_layout_v<Tc2ArchOps>);

static_assert(TC2_WEIGHT_SLAB_MAGIC == 0x54433257534C4142ULL);
static_assert(TC2_CUBLAS_WS_BYTES == (32ULL << 20));
static_assert(TC2_SAVE_Z_BOUNDS == (1u << 0));
static_assert(TC2_SAVE_M_TRACK == (1u << 1));
static_assert(TC2_SAVE_TRIMUL_TRI == (1u << 2));
static_assert(TC2_SAVE_TRIATTN_O_LSE == (1u << 3));
static_assert(TC2_SAVE_PT_1BIT == (1u << 4));
static_assert(TC2_SAVE_LN_STATS == (1u << 5));
static_assert(TC2_SAVE_TM_PROJ_GATE == (1u << 6));
static_assert(TC2_SAVE_TM_PLANES == (1u << 7));
static_assert(TC2_SAVE_TA_QKVG == (1u << 8));

namespace {

constexpr uint64_t kGiB = 1ULL << 30;

void fail_if(bool cond, const char* msg) {
  if (cond) {
    std::fprintf(stderr, "SELFTEST FAILURE: %s\n", msg);
    std::abort();
  }
}

void test_raii_and_checked_offset() {
  using tc2::trunk::CheckedOffset;
  using tc2::trunk::TypedSpan;
  using tc2::trunk::UniqueCudaEvent;
  using tc2::trunk::UniqueCudaStream;
  using tc2::trunk::UniqueDeviceMem;

  int dummy = 42;
  UniqueDeviceMem m1(&dummy, sizeof(dummy));
  fail_if(!m1 || m1.bytes() != sizeof(dummy), "UniqueDeviceMem initial state");
  UniqueDeviceMem m2(std::move(m1));
  fail_if(static_cast<bool>(m1) || m1.bytes() != 0 || m2.get() != &dummy, "UniqueDeviceMem move");
  fail_if(m2.release() != &dummy || m2.get() != nullptr, "UniqueDeviceMem release");

  UniqueCudaEvent e1(&dummy);
  UniqueCudaEvent e2(std::move(e1));
  fail_if(static_cast<bool>(e1) || e2.get() != &dummy, "UniqueCudaEvent move");
  (void)e2.release();

  UniqueCudaStream s1(&dummy);
  UniqueCudaStream s2(std::move(s1));
  fail_if(static_cast<bool>(s1) || s2.get() != &dummy, "UniqueCudaStream move");
  (void)s2.release();

  std::array<uint32_t, 4> arr = {1, 2, 3, 4};
  TypedSpan<uint32_t> sp(arr.data(), arr.size());
  fail_if(sp.subspan(2, 2)[1] != 4 || !sp.subspan(5, 1).empty(), "TypedSpan subspan");

  CheckedOffset off(1);
  fail_if(!off.align_up(256).ok() || off.align_up(256).value() != 256, "align_up 256");
  fail_if(CheckedOffset(std::numeric_limits<uint64_t>::max()).add(1).ok(), "add overflow");
  fail_if(CheckedOffset(std::numeric_limits<uint64_t>::max() - 3).align_up(256).ok(),
          "align overflow");
  uint64_t tmp = 0;
  fail_if(CheckedOffset::checked_mul(UINT64_MAX, 2, &tmp), "mul overflow");
  fail_if(!CheckedOffset::checked_mul(0, UINT64_MAX, &tmp) || tmp != 0, "mul zero");
}

void test_interval_verifier() {
  tc2::trunk::IntervalLivenessVerifier v(256);
  fail_if(!v.add(0, 256, "a") || !v.add(256, 512, "b"), "add disjoint");
  fail_if(v.verify(768) != TC2_OK, "disjoint verify ok");
  fail_if(v.verify(512) != TC2_ERR_OOM, "capacity exceeded caught");
  fail_if(!v.add(512, 256, "overlap_b"), "add overlap");
  fail_if(v.verify(1024) != TC2_ERR_OVERFLOW, "overlap caught");

  tc2::trunk::IntervalLivenessVerifier unaligned(256);
  fail_if(!unaligned.add(128, 256, "bad_align"), "add unaligned");
  fail_if(unaligned.verify(1024) != TC2_ERR_INVALID_ARG, "unaligned caught");
}

void test_length_and_arch_matrix() {
  constexpr std::array<uint32_t, 5> kArches = {
      TC2_ARCH_SM80, TC2_ARCH_SM86, TC2_ARCH_SM89, TC2_ARCH_SM90A, TC2_ARCH_SM120A};
  constexpr std::array<uint32_t, 12> kLengths = {
      64, 128, 192, 200, 208, 256, 464, 624, 1024, 1408, 1920, 2048};
  constexpr std::array<uint64_t, 4> kVrams = {24ULL * kGiB, 32ULL * kGiB, 80ULL * kGiB, 96ULL * kGiB};
  constexpr std::array<uint32_t, 3> kWorkers = {1u, 2u, 4u};

  int checks = 0;
  for (uint32_t arch : kArches) {
    for (uint32_t L : kLengths) {
      for (uint64_t vram : kVrams) {
        for (uint32_t w : kWorkers) {
          Tc2TapePlanRequest req{};
          req.arch_id = arch;
          req.L = L;
          req.N_msa = 1u;
          req.num_blocks = 48u;
          req.preset = TC2_TAPE_TIER_AUTO;
          req.total_vram_bytes = vram;
          req.free_vram_bytes = vram;
          req.workers_per_gpu = w;
          req.num_resident_models = 5u;
          req.multi_state_count = 1u;
          req.reserved_jax_bytes = 0u;
          req.opm_first = 1u;

          Tc2TapePlan plan{};
          const Tc2Status st = tc2_trunk_plan_tape(&req, &plan);
          fail_if(st != TC2_OK && st != TC2_ERR_OOM, "unexpected planner status");
          fail_if(tc2_trunk_verify_tape_plan(&plan) != TC2_OK, "plan interval verify failed");
          fail_if(plan.cublas_ws_bytes != TC2_CUBLAS_WS_BYTES, "cublas ws mismatch");
          fail_if(plan.plan_hash_u64 == 0, "empty plan hash");
          fail_if((st == TC2_OK) != (plan.fits_budget == 1u), "status/fits_budget mismatch");

          // Verify determinism of plan_hash_u64.
          Tc2TapePlan plan2{};
          fail_if(tc2_trunk_plan_tape(&req, &plan2) != st, "non-deterministic status");
          fail_if(plan.plan_hash_u64 != plan2.plan_hash_u64, "non-deterministic hash");
          ++checks;
        }
      }
    }
  }
  std::printf("matrix checks passed: %d\n", checks);
}

void test_pro6000_tier_anchors_and_mixed_grading() {
  // L=200 SM120A preset footprint checks (~4.4 GiB T2, ~6.2 GiB T3, ~11.7 GiB T4).
  auto run_preset = [](uint32_t arch, uint32_t L, uint32_t preset, uint64_t vram,
                       uint32_t graded_k = 0, uint32_t graded_high = 0) {
    Tc2TapePlanRequest req{};
    req.arch_id = arch;
    req.L = L;
    req.N_msa = 1u;
    req.num_blocks = 48u;
    req.preset = preset;
    req.graded_full_blocks = graded_k;
    req.graded_high_preset = graded_high;
    req.total_vram_bytes = vram;
    req.free_vram_bytes = vram;
    req.workers_per_gpu = 1u;
    req.num_resident_models = 5u;
    req.multi_state_count = 1u;
    req.opm_first = 1u;
    Tc2TapePlan plan{};
    Tc2Status st = tc2_trunk_plan_tape(&req, &plan);
    fail_if(tc2_trunk_verify_tape_plan(&plan) != TC2_OK, "anchor verify failed");
    return std::pair<Tc2Status, Tc2TapePlan>(st, plan);
  };

  const auto [s2, p2] = run_preset(TC2_ARCH_SM120A, 200u, TC2_TAPE_TIER_2_COMPACT, 96ULL * kGiB);
  fail_if(s2 != TC2_OK || !p2.fits_budget, "L=200 T2 must fit 96G");
  const double t2_gib = static_cast<double>(p2.total_tape_bytes) / static_cast<double>(kGiB);
  fail_if(t2_gib < 4.2 || t2_gib > 4.6, "L=200 T2 footprint out of range (~4.4 GiB)");

  const auto [s3, p3] = run_preset(TC2_ARCH_SM120A, 200u, TC2_TAPE_TIER_3_BALANCED, 96ULL * kGiB);
  fail_if(s3 != TC2_OK || !p3.fits_budget, "L=200 T3 must fit 96G");
  const double t3_gib = static_cast<double>(p3.total_tape_bytes) / static_cast<double>(kGiB);
  // tm_l_pad=208 + separate st_in/st_out/ta_st_in stats on SM120A.
  fail_if(t3_gib < 6.0 || t3_gib > 6.8, "L=200 T3 footprint out of range (~6.2-6.6 GiB)");

  const auto [s4, p4] = run_preset(TC2_ARCH_SM120A, 200u, TC2_TAPE_TIER_4_FULL_SAVE, 96ULL * kGiB);
  fail_if(s4 != TC2_OK || !p4.fits_budget, "L=200 T4 must fit 96G");
  const double t4_gib = static_cast<double>(p4.total_tape_bytes) / static_cast<double>(kGiB);
  fail_if(t4_gib < 11.4 || t4_gib > 12.6, "L=200 T4 footprint out of range (~11.7-12.3 GiB)");

  // Verify truthful L=1920 and L=2048 TIER_1 accounting (including FP32 prev_pair [L,L,128]).
  const auto [s1920, p1920] = run_preset(TC2_ARCH_SM120A, 1920u, TC2_TAPE_TIER_1_CKPT_ONLY, 96ULL * kGiB);
  const double est1920 = static_cast<double>(p1920.estimated_total_vram_bytes) / static_cast<double>(kGiB);
  fail_if(s1920 != TC2_OK || p1920.fits_budget != 1u || est1920 >= 90.0,
          "L=1920 TIER_1 must fit <90 GiB on 96 GiB");

  const auto [s2048, p2048] = run_preset(TC2_ARCH_SM120A, 2048u, TC2_TAPE_TIER_1_CKPT_ONLY, 96ULL * kGiB);
  fail_if(s2048 != TC2_ERR_OOM || p2048.fits_budget != 0u,
          "L=2048 TIER_1 must cleanly refuse (>96 GiB)");

  // Mixed k/48 grading: 24 blocks TIER_2 + 24 blocks TIER_1.
  const auto [smix, pmix] = run_preset(
      TC2_ARCH_SM120A, 200u, TC2_TAPE_TIER_1_CKPT_ONLY, 96ULL * kGiB, 24u, TC2_TAPE_TIER_2_COMPACT);
  fail_if(smix != TC2_OK || pmix.full_tier_blocks != 24u, "mixed grading failed");
  fail_if(pmix.blocks[0].tier_effective != TC2_TAPE_TIER_1_CKPT_ONLY ||
              pmix.blocks[24].tier_effective != TC2_TAPE_TIER_2_COMPACT,
          "mixed grading block assignment wrong");
  fail_if(pmix.plan_hash_u64 == p2.plan_hash_u64, "mixed grading hash must differ");

  // At L=200, Hopper C4 saves one projected pair per direction. Legacy and v6 leave tm_gs empty.
  const auto [s90, p90] = run_preset(TC2_ARCH_SM90A, 200u, TC2_TAPE_TIER_4_FULL_SAVE, 80ULL * kGiB);
  fail_if(s90 != TC2_OK, "SM90A L=200 T4 must fit 80G");
  const char* legacy = std::getenv("TC2_TRUNK_SM90_TM_LEGACY");
  const char* c4 = std::getenv("TC2_TRUNK_SM90_TM_C4");
  const bool use_c4 = (!legacy || std::strcmp(legacy, "1") != 0) && (!c4 || std::strcmp(c4, "0") != 0);
  const auto& b90 = p90.blocks[0];
  fail_if(b90.ta_s_pad != 200u || b90.tm_l_pad != 208u, "SM90A L=200 padding mismatch");
  const uint64_t projection_bytes = use_c4 ? 208ULL * 208 * 128 * sizeof(uint16_t) : 0ULL;
  for (const auto& gs : b90.tm_gs) {
    fail_if(gs.bytes != projection_bytes, "SM90A tm_gs projection size mismatch");
  }
  fail_if(p4.blocks[0].tm_gs[0].bytes == 0 || p4.blocks[0].ta_s_pad != 200u,
          "SM120A schema mismatch");

  // Overflow and invalid input guards.
  Tc2TapePlanRequest bad{};
  bad.arch_id = TC2_ARCH_SM120A;
  bad.L = 2000000000u;
  bad.N_msa = 1u;
  bad.num_blocks = 48u;
  bad.preset = TC2_TAPE_TIER_1_CKPT_ONLY;
  bad.total_vram_bytes = 96ULL * kGiB;
  Tc2TapePlan out{};
  fail_if(tc2_trunk_plan_tape(&bad, &out) != TC2_ERR_OVERFLOW, "L overflow not caught");

  bad.L = 200u;
  bad.reserved_jax_bytes = std::numeric_limits<uint64_t>::max() - 16ULL;
  fail_if(tc2_trunk_plan_tape(&bad, &out) != TC2_ERR_OVERFLOW, "reserved overflow not caught");

  bad.reserved_jax_bytes = 0;
  bad.arch_id = 999u;
  fail_if(tc2_trunk_plan_tape(&bad, &out) != TC2_ERR_UNSUPPORTED_ARCH, "bad arch not caught");
  fail_if(tc2_trunk_plan_tape(nullptr, &out) != TC2_ERR_INVALID_ARG, "null req not caught");
  fail_if(tc2_trunk_verify_tape_plan(nullptr) != TC2_ERR_INVALID_ARG, "null plan not caught");

  std::printf("L=200 tapes: T2=%.3f GiB T3=%.3f GiB T4=%.3f GiB | L=1920 T1=%.2f GiB | L=2048 T1=%.2f GiB\n",
              t2_gib, t3_gib, t4_gib, est1920,
              static_cast<double>(p2048.estimated_total_vram_bytes) / static_cast<double>(kGiB));
}

}  // namespace

int main() {
  test_raii_and_checked_offset();
  test_interval_verifier();
  test_length_and_arch_matrix();
  test_pro6000_tier_anchors_and_mixed_grading();
  std::puts("tc2_host_selftest: ALL PASSED");
  return 0;
}
