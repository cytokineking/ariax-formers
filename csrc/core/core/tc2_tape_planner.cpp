// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1

#include "tc2_tape_planner.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include "afm_env.hpp"
#include "../engine/deep_msa_fwd.hpp"
#include "tc2_raii.hpp"

namespace tc2::trunk {
namespace {

constexpr uint64_t kGiB = 1ULL << 30;
constexpr uint64_t kMiB = 1ULL << 20;
constexpr uint64_t kMinSafetyHeadroomBytes = 2ULL * kGiB;
constexpr uint64_t kNonTrunkResidentJaxBytes = 512ULL * kMiB;

// AF2-Multimer constants (C_z=128, C_m=256, C_opm=32, 4 pair heads, 8 MSA heads, D_head=32).
constexpr uint64_t kPairCh = 128ULL;
constexpr uint64_t kMsaCh = 256ULL;
constexpr uint64_t kOpmCh = 32ULL;
constexpr uint64_t kTriAttnHeads = 4ULL;
constexpr uint64_t kMsaAttnHeads = 8ULL;
constexpr uint64_t kBf16Bytes = 2ULL;
constexpr uint64_t kF32Bytes = 4ULL;

constexpr bool is_supported_arch(uint32_t arch_id) noexcept {
  switch (arch_id) {
    case TC2_ARCH_SM80:
    case TC2_ARCH_SM86:
    case TC2_ARCH_SM89:
    case TC2_ARCH_SM90A:
    case TC2_ARCH_SM100A:
    case TC2_ARCH_SM120A:
      return true;
    default:
      return false;
  }
}

constexpr bool is_sm90_family(uint32_t arch_id) noexcept {
  return arch_id == TC2_ARCH_SM90A || arch_id == TC2_ARCH_SM100A;
}

// Conservative shipping SM-count upper bounds per arch for grid-stride partial sizing.
constexpr uint64_t arch_max_sm_count(uint32_t arch_id) noexcept {
  switch (arch_id) {
    case TC2_ARCH_SM120A:
      return 188ULL;  // RTX PRO 6000 Blackwell
    case TC2_ARCH_SM89:
      return 142ULL;  // L40S
    case TC2_ARCH_SM80:
      return 108ULL;  // A100
    case TC2_ARCH_SM86:
      return 84ULL;   // A6000 / RTX 3090
    case TC2_ARCH_SM90A:
      return 132ULL;  // H100 SXM5
    case TC2_ARCH_SM100A:
      return 160ULL;  // B200 conservative hook
    default:
      return 132ULL;
  }
}

bool checked_round_up_dim(uint32_t n, uint32_t align, uint32_t* out) noexcept {
  if (out == nullptr || align == 0) return false;
  const uint64_t rem = static_cast<uint64_t>(n) % align;
  const uint64_t res = rem == 0 ? static_cast<uint64_t>(n)
                                : static_cast<uint64_t>(n) + (align - rem);
  if (res > UINT32_MAX) return false;
  *out = static_cast<uint32_t>(res);
  return true;
}

bool checked_div_ceil(uint64_t n, uint64_t d, uint64_t* out) noexcept {
  if (out == nullptr || d == 0) return false;
  *out = (n == 0) ? 0ULL : (1ULL + (n - 1ULL) / d);
  return true;
}

bool checked_mul3(uint64_t a, uint64_t b, uint64_t c, uint64_t* out) noexcept {
  uint64_t ab = 0;
  return CheckedOffset::checked_mul(a, b, &ab) && CheckedOffset::checked_mul(ab, c, out);
}

bool checked_mul4(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t* out) noexcept {
  uint64_t abc = 0;
  return checked_mul3(a, b, c, &abc) && CheckedOffset::checked_mul(abc, d, out);
}

bool checked_add_aligned_bytes(uint64_t* acc, uint64_t raw_bytes) noexcept {
  uint64_t aligned = 0;
  return CheckedOffset::checked_align_up(raw_bytes, TC2_WEIGHT_SLAB_ALIGN, &aligned) &&
         CheckedOffset::checked_add(*acc, aligned, acc);
}

bool checked_mxfp8_elems_bytes(uint64_t n_elems, uint64_t* out_bytes) noexcept {
  if (out_bytes == nullptr) return false;
  uint64_t soff = 0;
  uint64_t sb = 0;
  uint64_t sum = 0;
  if (!CheckedOffset::checked_align_up(n_elems, TC2_CACHE_ALIGN, &soff) ||
      !checked_div_ceil(n_elems, static_cast<uint64_t>(TC2_MXFP8_GROUP_ELEMS), &sb) ||
      !CheckedOffset::checked_add(soff, sb, &sum) ||
      !CheckedOffset::checked_align_up(sum, TC2_CACHE_ALIGN, out_bytes)) {
    return false;
  }
  return true;
}

uint32_t resolve_ta_y_cols(uint32_t arch_id, uint8_t ta_layout_mode) noexcept {
  if (is_sm90_family(arch_id)) {
    return 512u;
  }
  if (ta_layout_mode == 1u) return 512u;
  if (ta_layout_mode == 2u) return 520u;
  // Auto default: 512-col TriAttn layout on all architectures (520 cols via explicit mode=2).
  return 512u;
}

bool resolve_ta_db_atomic(uint32_t arch_id, uint8_t ta_db_atomic_mode) noexcept {
  if (is_sm90_family(arch_id)) {
    return false;
  }
  if (ta_db_atomic_mode == 1u) return true;
  if (ta_db_atomic_mode == 2u) return false;
  // Auto default: atomic FP32 db_f32 on SM80/86/89/120A (non-atomic dbp+db via explicit mode=2).
  return true;
}

// Packer-derived aligned byte size for one Evoformer block (all 9 sublayers, BF16 GEMMs + FP32 LN/bias).
bool compute_block_weight_slab_bytes(uint32_t arch_id, uint64_t* out_bytes) noexcept {
  if (out_bytes == nullptr) return false;
  uint64_t total = 0;
  const bool sm90 = is_sm90_family(arch_id);

  // 1. OPM: LN(2*C_m*F32) + L/R proj(2*C_m*C_opm*BF16) + L/R biases(2*C_opm*F32) + output_w(C_opm^2*C_z*BF16) + output_b(C_z*F32).
  if (!checked_add_aligned_bytes(&total, 2ULL * kMsaCh * kF32Bytes) ||
      !checked_add_aligned_bytes(&total, kMsaCh * kOpmCh * kBf16Bytes) ||
      !checked_add_aligned_bytes(&total, kMsaCh * kOpmCh * kBf16Bytes) ||
      !checked_add_aligned_bytes(&total, 2ULL * kOpmCh * kF32Bytes) ||
      !checked_add_aligned_bytes(&total, kOpmCh * kOpmCh * kPairCh * kBf16Bytes) ||
      !checked_add_aligned_bytes(&total, kPairCh * kF32Bytes)) {
    return false;
  }
  // 2. MSARowAttentionWithPairBias: LN_m + LN_z + QKVG + feat_2d(C_z*H_m) + gb + wo + bo.
  if (!checked_add_aligned_bytes(&total, 2ULL * kMsaCh * kF32Bytes) ||
      !checked_add_aligned_bytes(&total, 2ULL * kPairCh * kF32Bytes) ||
      !checked_add_aligned_bytes(&total, 4ULL * kMsaCh * kMsaCh * kBf16Bytes) ||
      !checked_add_aligned_bytes(&total, kPairCh * kMsaAttnHeads * kBf16Bytes) ||
      !checked_add_aligned_bytes(&total, kMsaCh * kF32Bytes) ||
      !checked_add_aligned_bytes(&total, kMsaCh * kMsaCh * kBf16Bytes) ||
      !checked_add_aligned_bytes(&total, kMsaCh * kF32Bytes)) {
    return false;
  }
  // 3. MSAColumnAttention: LN_m + QKVG + gb + wo + bo.
  if (!checked_add_aligned_bytes(&total, 2ULL * kMsaCh * kF32Bytes) ||
      !checked_add_aligned_bytes(&total, 4ULL * kMsaCh * kMsaCh * kBf16Bytes) ||
      !checked_add_aligned_bytes(&total, kMsaCh * kF32Bytes) ||
      !checked_add_aligned_bytes(&total, kMsaCh * kMsaCh * kBf16Bytes) ||
      !checked_add_aligned_bytes(&total, kMsaCh * kF32Bytes)) {
    return false;
  }
  // 4. MSATransition: LN_m + w1(C_m*4C_m) + b1(4C_m) + w2(4C_m*C_m) + b2(C_m).
  if (!checked_add_aligned_bytes(&total, 2ULL * kMsaCh * kF32Bytes) ||
      !checked_add_aligned_bytes(&total, kMsaCh * (4ULL * kMsaCh) * kBf16Bytes) ||
      !checked_add_aligned_bytes(&total, (4ULL * kMsaCh) * kF32Bytes) ||
      !checked_add_aligned_bytes(&total, (4ULL * kMsaCh) * kMsaCh * kBf16Bytes) ||
      !checked_add_aligned_bytes(&total, kMsaCh * kF32Bytes)) {
    return false;
  }
  // 5-6. TriMul out + in (matches pack_af2_trimul_sm90_kernel vs pack_af2_trimul_kernel).
  for (int d = 0; d < 2; ++d) {
    if (sm90) {
      if (!checked_add_aligned_bytes(&total, 512ULL * 128ULL * kBf16Bytes) ||  // w1
          !checked_add_aligned_bytes(&total, 5ULL * 128ULL * 128ULL * kBf16Bytes) ||  // wt5
          !checked_add_aligned_bytes(&total, 128ULL * 128ULL * kBf16Bytes) ||  // wo
          !checked_add_aligned_bytes(&total, 128ULL * 128ULL * kBf16Bytes) ||  // wgo
          !checked_add_aligned_bytes(&total, 256ULL * kF32Bytes) ||            // bg_bias
          !checked_add_aligned_bytes(&total, 256ULL * kF32Bytes) ||            // bp_bias
          !checked_add_aligned_bytes(&total, 128ULL * kF32Bytes) ||            // bo_bias
          !checked_add_aligned_bytes(&total, 128ULL * kF32Bytes) ||            // bgo_bias
          !checked_add_aligned_bytes(&total, 4ULL * 128ULL * kF32Bytes)) {     // gi, bi, go, bo_ln
        return false;
      }
    } else {
      if (!checked_add_aligned_bytes(&total, 512ULL * 128ULL * kBf16Bytes) ||  // w1
          !checked_add_aligned_bytes(&total, 512ULL * kF32Bytes) ||            // vs
          !checked_add_aligned_bytes(&total, 512ULL * kF32Bytes) ||            // vb
          !checked_add_aligned_bytes(&total, 128ULL * 128ULL * kBf16Bytes) ||  // wo3
          !checked_add_aligned_bytes(&total, 128ULL * kF32Bytes) ||            // so
          !checked_add_aligned_bytes(&total, 128ULL * kF32Bytes) ||            // eo
          !checked_add_aligned_bytes(&total, 128ULL * 128ULL * kBf16Bytes) ||  // wg3
          !checked_add_aligned_bytes(&total, 128ULL * kF32Bytes) ||            // sg
          !checked_add_aligned_bytes(&total, 128ULL * kF32Bytes) ||            // eg
          !checked_add_aligned_bytes(&total, 640ULL * 128ULL * kBf16Bytes) ||  // wdx
          !checked_add_aligned_bytes(&total, 128ULL * 128ULL * kBf16Bytes) ||  // wo_t
          !checked_add_aligned_bytes(&total, 128ULL * kF32Bytes) ||            // spx
          !checked_add_aligned_bytes(&total, 128ULL * kF32Bytes) ||            // eo2
          !checked_add_aligned_bytes(&total, 4ULL * 128ULL * kF32Bytes)) {     // gi, bi, go, bo_ln
        return false;
      }
    }
  }
  // 7-8. TriAttn start + end (matches pack_af2_triattn_sm90_kernel vs pack_af2_triattn_kernel).
  for (int d = 0; d < 2; ++d) {
    if (sm90) {
      if (!checked_add_aligned_bytes(&total, 512ULL * 128ULL * kBf16Bytes) ||  // w4
          !checked_add_aligned_bytes(&total, 16ULL * 128ULL * kBf16Bytes) ||   // wb16
          !checked_add_aligned_bytes(&total, 4ULL * 128ULL * kF32Bytes) ||     // wb_f32
          !checked_add_aligned_bytes(&total, 128ULL * kF32Bytes) ||            // gb_f32
          !checked_add_aligned_bytes(&total, 128ULL * kF32Bytes) ||            // bo_f32
          !checked_add_aligned_bytes(&total, 128ULL * 128ULL * kBf16Bytes) ||  // wo
          !checked_add_aligned_bytes(&total, 2ULL * 128ULL * kF32Bytes)) {     // gamma, beta
        return false;
      }
    } else {
      if (!checked_add_aligned_bytes(&total, 520ULL * 136ULL * kBf16Bytes) ||  // wp_fold
          !checked_add_aligned_bytes(&total, 512ULL * 128ULL * kBf16Bytes) ||  // w_plain
          !checked_add_aligned_bytes(&total, 512ULL * 128ULL * kBf16Bytes) ||  // wp_bare
          !checked_add_aligned_bytes(&total, 8ULL * 128ULL * kBf16Bytes) ||    // wb_bare
          !checked_add_aligned_bytes(&total, 520ULL * kBf16Bytes) ||           // b_bare
          !checked_add_aligned_bytes(&total, 520ULL * 128ULL * kBf16Bytes) ||  // wp_f1
          !checked_add_aligned_bytes(&total, 520ULL * kF32Bytes) ||            // bvec_f1
          !checked_add_aligned_bytes(&total, 1024ULL * 64ULL * kBf16Bytes) ||  // wp_b1
          !checked_add_aligned_bytes(&total, 4ULL * 128ULL * kBf16Bytes) ||    // wb
          !checked_add_aligned_bytes(&total, 128ULL * 128ULL * kBf16Bytes) ||  // wo
          !checked_add_aligned_bytes(&total, 128ULL * kF32Bytes) ||            // bo
          !checked_add_aligned_bytes(&total, 128ULL * kF32Bytes) ||            // gb
          !checked_add_aligned_bytes(&total, 2ULL * 128ULL * kF32Bytes)) {     // gamma, beta
        return false;
      }
    }
  }
  // 9. PairTransition: LN_z + w1(C_z*4C_z) + b1(4C_z) + w2(4C_z*C_z) + b2(C_z).
  if (!checked_add_aligned_bytes(&total, 2ULL * kPairCh * kF32Bytes) ||
      !checked_add_aligned_bytes(&total, kPairCh * (4ULL * kPairCh) * kBf16Bytes) ||
      !checked_add_aligned_bytes(&total, (4ULL * kPairCh) * kF32Bytes) ||
      !checked_add_aligned_bytes(&total, (4ULL * kPairCh) * kPairCh * kBf16Bytes) ||
      !checked_add_aligned_bytes(&total, kPairCh * kF32Bytes)) {
    return false;
  }

  *out_bytes = total;
  return true;
}

// Bump allocator backed by CheckedOffset with strict 256-byte alignment.
class AlignedBump {
 public:
  explicit AlignedBump(uint64_t base = 0) noexcept : cursor_(base, true) {}

  bool alloc(uint64_t bytes, Tc2TapeSlice* out, IntervalLivenessVerifier* verifier = nullptr,
             const char* label = "") {
    if (out == nullptr) return false;
    if (bytes == 0) {
      out->offset = 0;
      out->bytes = 0;
      return true;
    }
    const CheckedOffset start = cursor_.align_up(TC2_CACHE_ALIGN);
    const CheckedOffset end = start.add(bytes).align_up(TC2_CACHE_ALIGN);
    if (!start.ok() || !end.ok()) {
      return false;
    }
    out->offset = start.value();
    out->bytes = bytes;
    cursor_ = end;
    if (verifier != nullptr && !verifier->add(start.value(), bytes, label)) {
      return false;
    }
    return true;
  }

  [[nodiscard]] bool ok() const noexcept { return cursor_.ok(); }
  [[nodiscard]] uint64_t bytes_used(uint64_t base = 0) const noexcept {
    return cursor_.ok() && cursor_.value() >= base ? cursor_.value() - base : 0;
  }

 private:
  CheckedOffset cursor_;
};

// Deterministic FNV-1a 64-bit hash with SplitMix64 finalizer.
class PlanHasher {
 public:
  void mix_u64(uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
      h_ ^= (v & 0xFFULL);
      h_ *= 1099511628211ULL;
      v >>= 8;
    }
  }
  void mix_u32(uint32_t v) noexcept { mix_u64(static_cast<uint64_t>(v)); }

  [[nodiscard]] uint64_t finish() const noexcept {
    uint64_t z = h_ + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

 private:
  uint64_t h_ = 14695981039346656037ULL;
};

constexpr uint32_t kSaveMaskT2TriOlse = kSaveMaskT2LiteOlse | TC2_SAVE_TRIMUL_TRI;  // 0x3f

struct T2zFlags {
  bool drop_z2 = false;     // omit z_bounds[1] (rebuilt via K3_out / S1)
  bool drop_z3 = false;     // omit z_bounds[2] (rebuilt via K3_in / S1)
  bool strip_ln03 = false;  // omit unused ln_stats[0..3] (keep ln_stats[4] for PT)
  bool unpad_ta = false;    // sm_90a L>256: ta_o[L*L], ta_lse[L*round_up_4(L)]
  bool keep_tm_tri = false; // 0x3f: keep tm_tri[0..1] on tape (zero O(L^3) K2 replay!)

  [[nodiscard]] bool any() const noexcept {
    return drop_z2 || drop_z3 || strip_ln03 || unpad_ta || keep_tm_tri;
  }
  [[nodiscard]] uint32_t tag() const noexcept {
    return (drop_z2 ? 1u : 0u) | (drop_z3 ? 2u : 0u) | (strip_ln03 ? 4u : 0u) |
           (unpad_ta ? 8u : 0u) | (keep_tm_tri ? 16u : 0u);
  }
};

struct ArchGeometry {
  uint64_t L = 0;
  uint64_t N_msa = 0;
  uint64_t T = 0;          // L * L
  uint64_t tm_l_pad = 0;   // SM90A: round_up(L, 16) for 128<=L<=208 && L%8==0 else round_up(L, 64); SM80/120: round_up(L, 16)
  uint64_t tm_ab_pad = 0;  // W16-3: SM90A independent A/B plane pitch (round_up_64(L) when active, else tm_l_pad)
  uint64_t tm_T = 0;       // tm_l_pad * tm_l_pad
  uint64_t ta_s_pad = 0;   // SM90A: round_up(L, 64), SM80/120: max(64, round_up(L, 8))
  uint64_t ta_T_y = 0;     // SM90A: L * ta_s_pad, SM80/120: ta_s_pad * ta_s_pad
  uint64_t ta_T_bias = 0;  // SM90A: L * ta_s_pad, SM80/120: ta_s_pad * ta_s_pad
  uint32_t ta_y_cols = 512u;
  uint8_t opm_first = 1u;
  bool db_atomic = false;
  bool sm90 = false;

  uint64_t pair_bytes = 0;
  uint64_t pair_mxfp8_bytes = 0;
  uint64_t msa_bytes = 0;
  uint64_t msa_trans_1bit_bytes = 0;
  uint64_t opm_proj_bytes = 0;
  uint64_t tm_tri_bytes = 0;
  uint64_t tm_tri_mxfp8_bytes = 0;
  uint64_t tm_st_bytes = 0;     // 8 * tm_T on SM80-family, 0 on SM90A
  uint64_t tm_ps_bytes = 0;
  uint64_t tm_gs_bytes = 0;
  uint64_t tm_planes_bytes = 0;
  uint64_t tm_planes_mxfp8_bytes = 0;
  uint64_t ta_o_bytes = 0;
  uint64_t ta_o_mxfp8_bytes = 0;
  uint64_t ta_lse_bytes = 0;
  uint64_t ta_o_unpad_bytes = 0;    // T2Z sm_90a: L * L * 128 * 2
  uint64_t ta_o_unpad_mxfp8_bytes = 0;
  uint64_t ta_lse_unpad_bytes = 0;  // T2Z sm_90a: L * round_up(L, 4) * 4 * 4
  uint64_t ta_st_bytes = 0;     // 8 * ta_T_y on SM80-family, 0 on SM90A
  uint64_t ta_qkvg_bytes = 0;       // ta_T_y * ta_y_cols * 2 (512 or 520 BF16 cols; replay/fwd arena)
  uint64_t ta_qkvg_tape_bytes = 0;  // sm_120a L>512 ta_v6 stores K,V only (256 BF16 cols = 2*pair)
  uint64_t ta_bias_bytes = 0;
  uint64_t pt_1bit_bytes = 0;
  uint64_t ln_stat_bytes = 0;   // 8 * T (pair LN stats epilogue)
  uint64_t mr_pb_cache_bytes = 0;    // W11-6 / W15-1: saved MR pair_bias [8, L, L] BF16 (aligned 256 B)
  uint64_t mr_qkvg_cache_bytes = 0;  // W11-6 / W15-1: saved MR QKVG [4, S*L, 256] BF16 (aligned 256 B)
};

// Freeze Hopper env flags once per process to stay consistent with evoformer_48.cpp and PlanCacheKey.
inline bool sm90_tm_legacy_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM90_TM_LEGACY");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return v;
}
inline bool sm90_tm_c4_off_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM90_TM_C4");
    return e != nullptr && e[0] == '0' && e[1] == '\0';
  }();
  return v;
}
inline uint32_t sm90_tm_c4_max_l_env() noexcept {
  static const uint32_t v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM90_TM_C4_LONGL");
    // Guard: keep C4 capped at 512 until L=617 48-block parity passes.
    return (e != nullptr && e[0] == '1' && e[1] == '\0') ? 512u : 256u;
  }();
  return v;
}
inline bool sm90_s1_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e1 = std::getenv("TC2_TRUNK_SM90_S1");
    const char* e2 = std::getenv("TC2_TRUNK_SM90_S1_BWD");
    const bool s1 = !(e1 != nullptr && e1[0] == '0' && e1[1] == '\0');
    const bool s1b = !(e2 != nullptr && e2[0] == '0' && e2[1] == '\0');
    return s1 && s1b;
  }();
  return v;
}
inline bool sm90_s1_nops_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM90_TM_S1_NOPS");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool sm120_seam1_bwd_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM120_SEAM1_BWD");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool sm120_tm_nops_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM120_TM_NOPS");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool bc2_tm_b7_alg_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("BC2_CUDA_TM_B7_ALG");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool fp8_tm_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_FP8_TM");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return v;
}
inline bool extra_graded_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = ariax_formers::afm_getenv("AFM_EXTRA_GRADED", "TC2_TRUNK_EXTRA_GRADED");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool sm90_extra_fast_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = ariax_formers::afm_getenv("AFM_SM90_EXTRA_FAST", "TC2_TRUNK_SM90_EXTRA_FAST");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool sm90_extra_tm_gs_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = ariax_formers::afm_getenv("AFM_EXTRAMSA_TM_GS", "TC2_TRUNK_EXTRAMSA_TM_GS");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool sm90_tm_persist_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = ariax_formers::afm_getenv("AFM_SM90_TM_PERSIST", "TC2_TRUNK_SM90_TM_PERSIST");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool sm90_tm_k2_tma_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = ariax_formers::afm_getenv("AFM_SM90_TM_K2_TMA", "TC2_TRUNK_SM90_TM_K2_TMA");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool sm90_s1_bypass_v3_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = ariax_formers::afm_getenv("AFM_SM90_S1_BYPASS_V3", "TC2_TRUNK_SM90_S1_BYPASS_V3");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool sm90_tm_ab_pitch64_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = ariax_formers::afm_getenv("AFM_SM90_TM_AB_PITCH64", "TC2_TRUNK_SM90_TM_AB_PITCH64");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool is_extra_msa_nb(uint32_t num_blocks, uint32_t N_msa, uint8_t opm_first) noexcept {
  return opm_first != 0u && N_msa == 1u &&
         num_blocks >= 1u && num_blocks <= TC2_MAX_EXTRA_MSA_BLOCKS;
}
inline bool sm90_extra_tm_gs_active_planner(uint32_t arch_id, uint32_t L) noexcept {
  return is_sm90_family(arch_id) && sm90_extra_tm_gs_on_env() && !sm90_tm_legacy_env() &&
         !sm90_tm_c4_off_env() && L >= 128u && L <= sm90_tm_c4_max_l_env();
}
inline bool sm120_tm_nops_active(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa,
    uint8_t opm_first = 1u) noexcept {
  // Strictly gated to Blackwell sm_120a main 48-block FULL_EVO (N_msa>=2 excludes PAIR_ONLY)
  // or W16-3 Extra-MSA (opm_first==1, N_msa==1, 1..4 blocks, TC2_TRUNK_EXTRA_GRADED!=0), where
  // Seam1-Bwd (mode=0), b1_nops, and B7_alg run without spilling (never sm_80/86/89, PAIR_ONLY,
  // short main stack, FP8 TM, or L%16!=0).
  const bool blk_ok =
      (N_msa >= 2u && num_blocks == TC2_MAX_EVOFORMER_BLOCKS) ||
      (is_extra_msa_nb(num_blocks, N_msa, opm_first) && extra_graded_on_env());
  return arch_id == TC2_ARCH_SM120A && sm120_seam1_bwd_on_env() && sm120_tm_nops_on_env() &&
         bc2_tm_b7_alg_on_env() && !fp8_tm_on_env() && blk_ok &&
         L >= 320u && L <= 8192u && (L % 16u) == 0u;
}
inline bool sm90_ta_w8_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM90_TA_W8");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool sm90_ta_olse_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM90_TA_OLSE");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool bw_ta_legacy_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_BW_TA_LEGACY");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return v;
}
inline bool sm8x_ta_olse_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM8X_TA_OLSE");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool sm8x_ta_kv_only_320_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_TA_KV_ONLY_320");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool sm90_prefer_t3_ta_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM90_PREFER_T3_TA");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return v;
}
inline bool sm90_tm_compact8_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM90_TM_COMPACT8");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool mr_cache_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_MR_CACHE");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return v;
}
inline bool mr_legacy_on_env() noexcept {
  static const bool v = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_MR_LEGACY");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return v;
}
inline uint32_t parse_strict_u32_clamped(const char* e, uint32_t def_val, uint32_t max_val) noexcept {
  if (e == nullptr || e[0] == '\0') return def_val;
  uint64_t val = 0;
  constexpr uint64_t kMaxU32 = 0xffffffffULL;
  for (const char* p = e; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') return def_val;
    const uint64_t d = static_cast<uint64_t>(*p - '0');
    if (val > (kMaxU32 - d) / 10ULL) return def_val;
    val = val * 10ULL + d;
  }
  return static_cast<uint32_t>(std::min<uint64_t>(val, max_val));
}
inline uint32_t mr_cache_max_l_env() noexcept {
  static const uint32_t v =
      parse_strict_u32_clamped(
          ariax_formers::afm_getenv("AFM_MR_BIAS_CACHE_MAX_L", "TC2_TRUNK_MR_BIAS_CACHE_MAX_L"),
          800u, 1920u);
  return v;
}
inline uint32_t sm90_s1_fwd_min_l_env() noexcept {
  static const uint32_t v =
      parse_strict_u32_clamped(
          ariax_formers::afm_getenv("AFM_SM90_S1_FWD_MIN_L", "TC2_TRUNK_SM90_S1_FWD_MIN_L"),
          257u, 16384u);
  return v == 0u ? 257u : v;
}
inline uint32_t sm90_s1_bwd_min_l_env() noexcept {
  static const uint32_t v =
      parse_strict_u32_clamped(
          ariax_formers::afm_getenv("AFM_SM90_S1_BWD_MIN_L", "TC2_TRUNK_SM90_S1_BWD_MIN_L"),
          192u, 16384u);
  return v == 0u ? 192u : v;
}
inline bool mr_cache_active_for(uint32_t num_blocks, uint32_t L, uint32_t N_msa) noexcept {
  const uint32_t max_l = mr_cache_max_l_env();
  return mr_cache_on_env() && !mr_legacy_on_env() &&
         num_blocks == TC2_MAX_EVOFORMER_BLOCKS &&
         max_l >= 16u && L >= 16u && L <= max_l && N_msa >= 2u && N_msa <= 8u;
}
constexpr uint32_t kT2zModeAuto = 3u;
constexpr uint64_t kT2zAutoMode2MaxVramBytes = 50ULL * kGiB;

inline uint32_t t2z_mode_env_raw() noexcept {
  static const uint32_t v = []() noexcept {
    const char* e = ariax_formers::afm_getenv("AFM_T2Z", "TC2_TRUNK_T2Z");
    if (e == nullptr || e[0] == '\0') return kT2zModeAuto;
    if (e[0] == '0' && e[1] == '\0') return 0u;
    if (e[0] == '1' && e[1] == '\0') return 1u;
    if (e[0] == '2' && e[1] == '\0') return 2u;
    return kT2zModeAuto;
  }();
  return v;
}

inline uint32_t resolve_t2z_mode(uint64_t total_vram_bytes, uint32_t mode_override = kT2zModeAuto) noexcept {
  if (mode_override <= 2u) return mode_override;
  const uint32_t raw = t2z_mode_env_raw();
  if (raw != kT2zModeAuto) return raw;
  // W15-HF2: Pure-CPU auto-enable of T2Z=2 on <=48 GiB-class GPUs (<=50 GiB covers 32 GB 5090 & 48 GB L40S).
  if (total_vram_bytes > 0ULL && total_vram_bytes <= kT2zAutoMode2MaxVramBytes) {
    return 2u;
  }
  return 1u;
}
inline bool sm90_c4_tm_gp_active(uint32_t arch_id, uint32_t num_blocks, uint32_t L) noexcept;
inline bool sm90_s1_nops_active(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L,
    uint32_t N_msa = 2u, uint8_t opm_first = 1u) noexcept;
inline T2zFlags t2z_flags_for(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa, uint8_t opm_first,
    uint32_t ta_y_cols, bool db_atomic, uint32_t save_mask, uint32_t mode) noexcept {
  T2zFlags f{};
  const bool is_main = (num_blocks == TC2_MAX_EVOFORMER_BLOCKS && N_msa >= 2u);
  const bool is_extra = (is_extra_msa_nb(num_blocks, N_msa, opm_first) && extra_graded_on_env());
  if (mode == 0u || (!is_main && !is_extra) || arch_id == TC2_ARCH_SM100A) {
    return f;
  }
  const bool sm90 = (arch_id == TC2_ARCH_SM90A);
  if (save_mask == kSaveMaskT2TriOlse) {
    if (!is_main) return f;
    const bool persist_on = sm90_tm_persist_on_env();
    if (sm90 && persist_on && sm90_s1_nops_active(arch_id, num_blocks, L, N_msa, opm_first) &&
        sm90_ta_w8_on_env()) {
      f.drop_z2 = true;
      f.drop_z3 = true;
      f.strip_ln03 = true;
      f.unpad_ta = true;
      f.keep_tm_tri = true;
    }
    return f;
  }
  if (is_extra && save_mask == kSaveMaskT3TmOlse) {
    const bool sm90_ok = sm90 && L > 256u && L <= 2048u && !sm90_tm_legacy_env() &&
                         sm90_s1_on_env() && !sm90_extra_tm_gs_active_planner(arch_id, L) &&
                         sm90_ta_w8_on_env() && sm90_extra_fast_on_env() && (L & 7u) == 0u;
    const bool sm8x_ok = !sm90 && ta_y_cols == 512u && db_atomic &&
                         L >= 320u && L <= 1920u && !bw_ta_legacy_env();
    if (sm90_ok || sm8x_ok) {
      f.strip_ln03 = true;
      f.unpad_ta = sm90_ok;
    }
    return f;
  }
  if (save_mask != kSaveMaskT2LiteOlse) {
    return f;
  }
  if (sm90) {
    const bool no_c4 = is_main ? !sm90_c4_tm_gp_active(arch_id, num_blocks, L)
                               : (!sm90_extra_tm_gs_active_planner(arch_id, L) &&
                                  sm90_extra_fast_on_env() && (L & 7u) == 0u);
    if (L > 256u && L <= 2048u && !sm90_tm_legacy_env() && sm90_s1_on_env() &&
        no_c4 && sm90_ta_w8_on_env()) {
      f.drop_z2 = true;
      f.drop_z3 = (mode >= 2u);
      f.strip_ln03 = true;
      f.unpad_ta = true;
    }
  } else if (ta_y_cols == 512u && db_atomic && L >= 320u && L <= 1920u &&
             !bw_ta_legacy_env()) {
    f.drop_z2 = true;
    f.drop_z3 = (mode >= 2u);
    f.strip_ln03 = true;
  }
  return f;
}
inline bool sm90_c4_tm_gp_active(uint32_t arch_id, uint32_t num_blocks, uint32_t L) noexcept {
  // Guard: keep Extra-MSA (<=4 blocks) off C4 tm_gs cache until
  // ffi/trunk_ffi.cpp & aux_evo_engine.cpp wire tm_gs replay/overlap verification.
  return is_sm90_family(arch_id) && !sm90_tm_legacy_env() && !sm90_tm_c4_off_env() &&
         num_blocks > TC2_MAX_EXTRA_MSA_BLOCKS && L >= 128u && L <= sm90_tm_c4_max_l_env();
}
inline bool sm90_s1_nops_active(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L,
    uint32_t N_msa, uint8_t opm_first) noexcept {
  // Strictly guarded by Hopper S1 route provenance: active on main 48-block Evoformer or
  // W16-3 Extra-MSA (opm_first==1, N_msa==1, 1..4 blocks, L%8==0, !extra_tm_gs, EXTRA_FAST!=0,
  // EXTRA_GRADED!=0). Never short main stack, never PAIR_ONLY, never C4, never v6/legacy.
  const bool main_ok = (num_blocks == TC2_MAX_EVOFORMER_BLOCKS);
  const bool extra_ok = is_extra_msa_nb(num_blocks, N_msa, opm_first) && extra_graded_on_env() &&
                        sm90_extra_fast_on_env() &&
                        !sm90_extra_tm_gs_active_planner(arch_id, L) && (L & 7u) == 0u;
  return is_sm90_family(arch_id) && !sm90_tm_legacy_env() && sm90_s1_on_env() &&
         sm90_s1_nops_on_env() && !sm90_c4_tm_gp_active(arch_id, num_blocks, L) &&
         (main_ok || extra_ok) && L > 256u && L <= 2048u;
}
inline bool sm90_ab_pitch64_l_window(uint32_t L) noexcept {
  return (L >= 480u && L <= 504u) || (L >= 577u && L <= 608u) || (L >= 769u && L <= 800u);
}
inline bool sm90_tm_ab_pitch64_active(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L,
    uint32_t N_msa, uint8_t opm_first) noexcept {
  if (!is_sm90_family(arch_id) || !sm90_tm_ab_pitch64_on_env() ||
      !sm90_tm_persist_on_env() || !sm90_tm_k2_tma_on_env() ||
      !sm90_s1_bypass_v3_on_env() || !sm90_s1_nops_active(arch_id, num_blocks, L, N_msa, opm_first)) {
    return false;
  }
  const uint32_t min_l = std::max({257u, sm90_s1_fwd_min_l_env(), sm90_s1_bwd_min_l_env()});
  if (L < min_l || L > 2048u || !sm90_ab_pitch64_l_window(L)) return false;
  return ((L + 63u) & ~63u) != ((L + 7u) & ~7u);
}

bool compute_arch_geometry(
    uint32_t arch_id, uint32_t L, uint32_t N_msa, uint32_t num_blocks, uint8_t opm_first,
    uint8_t ta_layout_mode, uint8_t ta_db_atomic_mode, ArchGeometry* g) noexcept {
  if (g == nullptr || L == 0 || N_msa == 0) return false;
  g->sm90 = is_sm90_family(arch_id);
  g->L = L;
  g->N_msa = N_msa;
  g->opm_first = opm_first ? 1u : 0u;
  g->ta_y_cols = resolve_ta_y_cols(arch_id, ta_layout_mode);
  g->db_atomic = resolve_ta_db_atomic(arch_id, ta_db_atomic_mode);

  const bool c4_tm_gp = sm90_c4_tm_gp_active(arch_id, num_blocks, L);
  const bool s1_nops = sm90_s1_nops_active(arch_id, num_blocks, L, N_msa, g->opm_first);

  uint32_t tm_pad32 = 0;
  uint32_t ta_pad32 = 0;
  if (g->sm90) {
    // Compact Ls=round_up(L, 8) for Hopper odd-%8 C4 shapes (128<=L<=256, e.g. 195->200 saves ~2.92 GiB)
    // and guaranteed S1_NOPS routes (256<L<=2048 && L%8!=0, e.g. 300->304, 500->504, 700->704).
    const bool compact_pad8 =
        (sm90_tm_compact8_on_env() && c4_tm_gp && num_blocks > TC2_MAX_EXTRA_MSA_BLOCKS &&
         L >= 128u && L <= 256u && (L % 8u) != 0u) ||
        (s1_nops && (L % 8u) != 0u);
    // Compact Ls=round_up(L, 16) for Hopper 128<=L<=208 && L%8==0 (W4-2/W4-2B/C4), and on
    // guaranteed S1/C4 long-L routes (256<L<=2048 && L%8==0, e.g. 800->800 instead of 832).
    // Legacy/v6/non-S1 L>640 keep round_up(L, 64) for foldjet_adapters_sm90_tu.cu safety.
    const bool compact_pad16 =
        (L >= 128u && L <= 208u && (L % 8u) == 0u) ||
        (s1_nops && (L % 8u) == 0u) ||
        (c4_tm_gp && num_blocks > TC2_MAX_EXTRA_MSA_BLOCKS && L <= 640u && (L % 8u) == 0u);
    if (compact_pad8) {
      if (!checked_round_up_dim(L, 8u, &tm_pad32)) return false;
    } else if (compact_pad16) {
      if (!checked_round_up_dim(L, 16u, &tm_pad32)) return false;
    } else {
      if (!checked_round_up_dim(L, 64u, &tm_pad32)) return false;
    }
  } else {
    if (!checked_round_up_dim(L, 16u, &tm_pad32)) return false;
  }
  if (!compute_ta_s_pad_u32(arch_id, L, &ta_pad32)) return false;
  g->tm_l_pad = tm_pad32;
  g->tm_ab_pad = sm90_tm_ab_pitch64_active(arch_id, num_blocks, L, N_msa, g->opm_first)
                     ? static_cast<uint64_t>((L + 63u) & ~63u)
                     : g->tm_l_pad;
  g->ta_s_pad = ta_pad32;

  if (!CheckedOffset::checked_mul(g->L, g->L, &g->T)) return false;
  if (!CheckedOffset::checked_mul(g->tm_l_pad, g->tm_l_pad, &g->tm_T)) return false;
  if (!compute_ta_elems_u64(arch_id, g->L, g->ta_s_pad, &g->ta_T_y)) return false;
  g->ta_T_bias = g->ta_T_y;

  // Core pair & MSA tensor byte sizes.
  if (!checked_mul3(g->T, kPairCh, kBf16Bytes, &g->pair_bytes) ||
      !checked_mxfp8_elems_bytes(g->pair_bytes / kBf16Bytes, &g->pair_mxfp8_bytes)) {
    return false;
  }
  if (!checked_mul4(g->N_msa, g->L, kMsaCh, kBf16Bytes, &g->msa_bytes)) return false;
  if (!checked_mul3(g->N_msa, g->L, (kMsaCh * 4ULL) / 8ULL, &g->msa_trans_1bit_bytes)) return false;
  if (!checked_mul4(g->N_msa, g->L, kOpmCh, kBf16Bytes, &g->opm_proj_bytes)) return false;

  // TriMul saved slices (padded tm_T geometry; A/B planes use independent Ls_ab pitch when enabled).
  if (!checked_mul3(g->tm_T, kPairCh, kBf16Bytes, &g->tm_tri_bytes) ||
      !checked_mxfp8_elems_bytes(g->tm_tri_bytes / kBf16Bytes, &g->tm_tri_mxfp8_bytes)) {
    return false;
  }
  if (g->tm_ab_pad != g->tm_l_pad) {
    uint64_t tm_ab_T = 0;
    if (!CheckedOffset::checked_mul(g->L, g->tm_ab_pad, &tm_ab_T) ||
        !checked_mul3(tm_ab_T, 2ULL * kPairCh, kBf16Bytes, &g->tm_planes_bytes)) {
      return false;
    }
  } else {
    if (!checked_mul3(g->tm_T, 2ULL * kPairCh, kBf16Bytes, &g->tm_planes_bytes)) return false;
  }
  if (!checked_mxfp8_elems_bytes(g->tm_planes_bytes / kBf16Bytes, &g->tm_planes_mxfp8_bytes)) {
    return false;
  }
  if (g->sm90) {
    g->tm_st_bytes = 0;
    // Hopper S1 (when tm_gs is absent) never reads/writes tm_ps — reclaim 6.00 GiB @ 464, 9.38 GiB @ 624!
    g->tm_ps_bytes = s1_nops ? 0ULL : g->tm_tri_bytes;  // g_out (C4) or xn (legacy/v6)
    g->tm_gs_bytes = c4_tm_gp ? g->tm_tri_bytes : 0ULL;  // y_proj cache for W7-TM-C4 B1_cached
  } else {
    if (!checked_mul3(g->tm_T, 2ULL, kF32Bytes, &g->tm_st_bytes)) return false;
    const bool bw_tm_nops = sm120_tm_nops_active(arch_id, num_blocks, L, N_msa, g->opm_first);
    g->tm_ps_bytes = bw_tm_nops ? 0ULL : g->tm_tri_bytes;
    g->tm_gs_bytes = bw_tm_nops ? 0ULL : g->tm_tri_bytes;
  }

  // TriAttn saved slices (padded ta_T_y geometry, 512 vs 520 BF16 cols).
  if (!checked_mul3(g->ta_T_y, kPairCh, kBf16Bytes, &g->ta_o_bytes) ||
      !checked_mxfp8_elems_bytes(g->ta_o_bytes / kBf16Bytes, &g->ta_o_mxfp8_bytes)) {
    return false;
  }
  if (!checked_mul3(g->ta_T_y, kTriAttnHeads, kF32Bytes, &g->ta_lse_bytes)) return false;
  uint32_t lse_ld32 = 0u;
  if (!checked_round_up_dim(L, 4u, &lse_ld32)) return false;
  g->ta_o_unpad_bytes = g->pair_bytes;
  g->ta_o_unpad_mxfp8_bytes = g->pair_mxfp8_bytes;
  if (!checked_mul4(g->L, lse_ld32, kTriAttnHeads, kF32Bytes, &g->ta_lse_unpad_bytes)) return false;
  if (!checked_mul3(g->ta_T_y, static_cast<uint64_t>(g->ta_y_cols), kBf16Bytes, &g->ta_qkvg_bytes))
    return false;
  // W8-BW-2 R2 / W10C: compact ta_qkvg (256 BF16 cols = K,V only) whenever ta_v6 dispatch is
  // guaranteed (!sm90, ta_y_cols==512, main Evoformer num_blocks > TC2_MAX_EXTRA_MSA_BLOCKS,
  // padded L in [320, 1920] & %16==0, db_atomic enabled, TC2_TRUNK_BW_TA_LEGACY!=1; opt out of
  // 320..512 via TC2_TRUNK_TA_KV_ONLY_320=0). Extra-MSA (<=4 blocks), ta_s_pad=520, L=2048,
  // ta_db_atomic_mode=2, and legacy mode keep full 4x width.
  // Keep g->ta_qkvg_bytes at ta_y_cols so replay_base / fwd arena match evoformer_48.cpp & L=1408 T1.
  const bool legacy_ta = bw_ta_legacy_env();
  const bool compact_ta_v6_kv_only =
      (!g->sm90 &&
       g->ta_y_cols == 512u &&
       (num_blocks > TC2_MAX_EXTRA_MSA_BLOCKS ||
        (is_extra_msa_nb(num_blocks, N_msa, g->opm_first) && extra_graded_on_env())) &&
       L >= 320u &&
       L <= 1920u &&
       (L % 16u) == 0u &&
       g->db_atomic &&
       !legacy_ta &&
       (L > 512u || sm8x_ta_kv_only_320_on_env()));
  const uint64_t ta_qkvg_tape_cols =
      compact_ta_v6_kv_only ? 256ULL : static_cast<uint64_t>(g->ta_y_cols);
  if (!checked_mul3(g->ta_T_y, ta_qkvg_tape_cols, kBf16Bytes, &g->ta_qkvg_tape_bytes))
    return false;
  if (!checked_mul3(g->ta_T_bias, kTriAttnHeads, kBf16Bytes, &g->ta_bias_bytes)) return false;
  if (g->sm90) {
    g->ta_st_bytes = 0;
  } else {
    if (!checked_mul3(g->ta_T_y, 2ULL, kF32Bytes, &g->ta_st_bytes)) return false;
  }

  // PairTransition 1-bit LSB uint32 packed ReLU mask (64 B/pair) and 8B pair LN stats epilogue.
  if (!CheckedOffset::checked_mul(g->T, (kPairCh * 4ULL) / 8ULL, &g->pt_1bit_bytes)) return false;
  if (!checked_mul3(g->T, 2ULL, kF32Bytes, &g->ln_stat_bytes)) return false;
  if (mr_cache_active_for(num_blocks, L, N_msa)) {
    uint64_t pb_raw = 0, qkvg_raw = 0;
    if (!checked_mul3(kMsaAttnHeads, g->T, kBf16Bytes, &pb_raw) ||
        !checked_mul4(4ULL, g->N_msa * g->L, kMsaCh, kBf16Bytes, &qkvg_raw) ||
        !CheckedOffset::checked_align_up(pb_raw, TC2_CACHE_ALIGN, &g->mr_pb_cache_bytes) ||
        !CheckedOffset::checked_align_up(qkvg_raw, TC2_CACHE_ALIGN, &g->mr_qkvg_cache_bytes)) {
      return false;
    }
  } else {
    g->mr_pb_cache_bytes = 0ULL;
    g->mr_qkvg_cache_bytes = 0ULL;
  }
  return true;
}

bool layout_single_block(
    uint32_t arch_id, uint32_t num_blocks,
    uint32_t block_idx, uint32_t tier, uint32_t save_mask, uint32_t t2z_mode,
    uint32_t fp8_tape_mode, const ArchGeometry& g,
    uint64_t block_base, Tc2BlockTapeDesc* desc, uint64_t* out_block_bytes,
    IntervalLivenessVerifier* verifier) {
  std::memset(desc, 0, sizeof(*desc));
  desc->block_index = block_idx;
  desc->block_offset = block_base;
  desc->save_mask = save_mask;
  desc->tm_l_pad = static_cast<uint32_t>(g.tm_l_pad);
  desc->ta_s_pad = static_cast<uint32_t>(g.ta_s_pad);
  desc->tier_effective = tier;
  desc->ta_y_cols = g.ta_y_cols;
  desc->opm_first = g.opm_first;
  desc->db_atomic = g.db_atomic ? 1u : 0u;
  const uint8_t fmt_mask = compute_tape_fmt_mask(fp8_tape_mode, tier, save_mask);
  desc->tape_fmt_mask = fmt_mask;

  if (tier == TC2_TAPE_TIER_0_NONE) {
    *out_block_bytes = 0;
    return true;
  }

  const uint64_t z0_bytes =
      ((fmt_mask & TC2_TAPE_FMT_Z0) != 0u) ? g.pair_mxfp8_bytes : g.pair_bytes;
  const uint64_t zb_slot_bytes =
      ((fmt_mask & TC2_TAPE_FMT_Z_BOUNDS) != 0u) ? g.pair_mxfp8_bytes : g.pair_bytes;
  const uint64_t tm_tri_slice_bytes =
      ((fmt_mask & TC2_TAPE_FMT_TM_TRI) != 0u) ? g.tm_tri_mxfp8_bytes : g.tm_tri_bytes;
  const uint64_t tm_planes_slice_bytes =
      ((fmt_mask & TC2_TAPE_FMT_TM_PLANES) != 0u) ? g.tm_planes_mxfp8_bytes : g.tm_planes_bytes;

  const T2zFlags t2z = t2z_flags_for(
      arch_id, num_blocks, static_cast<uint32_t>(g.L), static_cast<uint32_t>(g.N_msa),
      g.opm_first, g.ta_y_cols, g.db_atomic, save_mask, t2z_mode);
  AlignedBump bump(block_base);

  // Pair entry & boundaries:
  // - When opm_first == 1 (multimer), z_bounds[0] IS pre_tm_out == block entry -> alias pair_in.
  // - When opm_first == 0 (monomer), OPM runs AFTER MSA before z_bounds[0] -> distinct pre-OPM pair_in!
  if ((save_mask & TC2_SAVE_Z_BOUNDS) != 0u) {
    if (g.opm_first == 0u) {
      if (!bump.alloc(z0_bytes, &desc->pair_in, verifier, "pair_in_pre_opm")) return false;
    }
    for (int i = 0; i < 5; ++i) {
      const uint64_t slot_b = (i == 0) ? z0_bytes : zb_slot_bytes;
      const uint64_t zb_b = ((i == 1 && t2z.drop_z2) || (i == 2 && t2z.drop_z3)) ? 0ULL : slot_b;
      if (!bump.alloc(zb_b, &desc->z_bounds[i], verifier, "z_bound")) return false;
    }
    if (g.opm_first != 0u) {
      desc->pair_in = desc->z_bounds[0];
    }
  } else {
    if (!bump.alloc(z0_bytes, &desc->pair_in, verifier, "pair_in")) return false;
  }

  // MSA entry & explicit M track (msa_row_in aliases msa_in when M_TRACK is enabled).
  if ((save_mask & TC2_SAVE_M_TRACK) != 0u) {
    if (!bump.alloc(g.msa_bytes, &desc->msa_row_in, verifier, "msa_row_in")) return false;
    desc->msa_in = desc->msa_row_in;
    if (!bump.alloc(g.msa_bytes, &desc->msa_col_in, verifier, "msa_col_in")) return false;
    if (!bump.alloc(g.msa_bytes, &desc->msa_trans_in, verifier, "msa_trans_in")) return false;
    if (!bump.alloc(g.msa_trans_1bit_bytes, &desc->msa_trans_relu_1bit, verifier, "msa_trans_1bit"))
      return false;
    if (!bump.alloc(g.msa_bytes, &desc->opm_in, verifier, "opm_in")) return false;
    if (!bump.alloc(g.opm_proj_bytes, &desc->opm_left_proj, verifier, "opm_l")) return false;
    if (!bump.alloc(g.opm_proj_bytes, &desc->opm_right_proj, verifier, "opm_r")) return false;
  } else {
    if (!bump.alloc(g.msa_bytes, &desc->msa_in, verifier, "msa_in")) return false;
  }

  // TriMul saved groups (separate st_in / st_out per direction on SM80-family, sized on tm_T).
  if ((save_mask & TC2_SAVE_TRIMUL_TRI) != 0u) {
    if (!bump.alloc(tm_tri_slice_bytes, &desc->tm_tri[0], verifier, "tm_out_tri")) return false;
    if (!bump.alloc(tm_tri_slice_bytes, &desc->tm_tri[1], verifier, "tm_in_tri")) return false;
    if (!bump.alloc(g.tm_st_bytes, &desc->tm_st_in[0], verifier, "tm_out_st_in")) return false;
    if (!bump.alloc(g.tm_st_bytes, &desc->tm_st_in[1], verifier, "tm_in_st_in")) return false;
    if (!bump.alloc(g.tm_st_bytes, &desc->tm_st_out[0], verifier, "tm_out_st_out")) return false;
    if (!bump.alloc(g.tm_st_bytes, &desc->tm_st_out[1], verifier, "tm_in_st_out")) return false;
  }
  if ((save_mask & TC2_SAVE_TM_PROJ_GATE) != 0u) {
    if (!bump.alloc(g.tm_ps_bytes, &desc->tm_ps[0], verifier, "tm_out_ps")) return false;
    if (!bump.alloc(g.tm_ps_bytes, &desc->tm_ps[1], verifier, "tm_in_ps")) return false;
    if (!bump.alloc(g.tm_gs_bytes, &desc->tm_gs[0], verifier, "tm_out_gs")) return false;
    if (!bump.alloc(g.tm_gs_bytes, &desc->tm_gs[1], verifier, "tm_in_gs")) return false;
  }
  if ((save_mask & TC2_SAVE_TM_PLANES) != 0u) {
    if (!bump.alloc(tm_planes_slice_bytes, &desc->tm_planes[0], verifier, "tm_out_planes")) return false;
    if (!bump.alloc(tm_planes_slice_bytes, &desc->tm_planes[1], verifier, "tm_in_planes")) return false;
  }

  // TriAttn saved groups (ta_st_in sized on ta_T_y on SM80-family; ta_qkvg ALWAYS BF16 per HybB+ law).
  if ((save_mask & TC2_SAVE_TRIATTN_O_LSE) != 0u) {
    const bool ta_o_mxfp8 = (fmt_mask & TC2_TAPE_FMT_TA_O) != 0u;
    const uint64_t ta_o_b =
        t2z.unpad_ta ? (ta_o_mxfp8 ? g.ta_o_unpad_mxfp8_bytes : g.ta_o_unpad_bytes)
                     : (ta_o_mxfp8 ? g.ta_o_mxfp8_bytes : g.ta_o_bytes);
    const uint64_t ta_lse_b = t2z.unpad_ta ? g.ta_lse_unpad_bytes : g.ta_lse_bytes;
    if (!bump.alloc(ta_o_b, &desc->ta_o[0], verifier, "ta_s_o")) return false;
    if (!bump.alloc(ta_o_b, &desc->ta_o[1], verifier, "ta_e_o")) return false;
    if (!bump.alloc(ta_lse_b, &desc->ta_lse[0], verifier, "ta_s_lse")) return false;
    if (!bump.alloc(ta_lse_b, &desc->ta_lse[1], verifier, "ta_e_lse")) return false;
    if (!bump.alloc(g.ta_st_bytes, &desc->ta_st_in[0], verifier, "ta_s_st_in")) return false;
    if (!bump.alloc(g.ta_st_bytes, &desc->ta_st_in[1], verifier, "ta_e_st_in")) return false;
  }
  if ((save_mask & TC2_SAVE_TA_QKVG) != 0u) {
    if (!bump.alloc(g.ta_qkvg_tape_bytes, &desc->ta_qkvg[0], verifier, "ta_s_qkvg")) return false;
    if (!bump.alloc(g.ta_qkvg_tape_bytes, &desc->ta_qkvg[1], verifier, "ta_e_qkvg")) return false;
    if (!bump.alloc(g.ta_bias_bytes, &desc->ta_bias[0], verifier, "ta_s_bias")) return false;
    if (!bump.alloc(g.ta_bias_bytes, &desc->ta_bias[1], verifier, "ta_e_bias")) return false;
  }

  // PairTransition 1-bit ReLU mask.
  if ((save_mask & TC2_SAVE_PT_1BIT) != 0u) {
    if (!bump.alloc(g.pt_1bit_bytes, &desc->pt_relu_1bit, verifier, "pt_1bit")) return false;
  }

  // 5 x 8-byte FP32 (mean, rstd) pair LayerNorm stats (T2Z strips unused slots 0..3).
  if ((save_mask & TC2_SAVE_LN_STATS) != 0u) {
    for (int i = 0; i < 5; ++i) {
      const uint64_t ln_b = (i < 4 && t2z.strip_ln03) ? 0ULL : g.ln_stat_bytes;
      if (!bump.alloc(ln_b, &desc->ln_stats[i], verifier, "ln_stat")) return false;
    }
  }

  // W11-6: Optional ABI-neutral tail cache for MR v2 saved_pb + saved_qkvg (L <= 256, T2/T3/T4).
  if ((save_mask & TC2_SAVE_Z_BOUNDS) != 0u && (save_mask & TC2_SAVE_M_TRACK) != 0u &&
      g.mr_pb_cache_bytes > 0ULL && g.mr_qkvg_cache_bytes > 0ULL) {
    Tc2TapeSlice mr_pb_s{}, mr_qkvg_s{};
    if (!bump.alloc(g.mr_pb_cache_bytes, &mr_pb_s, verifier, "mr_pb_cache") ||
        !bump.alloc(g.mr_qkvg_cache_bytes, &mr_qkvg_s, verifier, "mr_qkvg_cache")) {
      return false;
    }
  }

  if (!bump.ok()) return false;
  desc->block_bytes = bump.bytes_used(block_base);
  *out_block_bytes = desc->block_bytes;
  return true;
}

inline bool ta_raw_cabi_supported_planner(
    uint32_t arch_id, uint64_t L, uint32_t ta_y_cols, bool db_atomic) noexcept {
  if (is_sm90_family(arch_id)) {
    return (sm90_ta_w8_on_env() && L >= 128ULL && L <= 2048ULL) ||
           (L >= 64ULL && L <= 256ULL && (L & 7ULL) == 0ULL);
  }
  if (ta_y_cols != 512u || L < 64ULL) return false;
  if (L <= 256ULL) return true;
  return db_atomic && !bw_ta_legacy_env() && L <= 1920ULL;
}

bool compute_block_peak_scratch_bytes(
    uint32_t arch_id, uint32_t num_blocks, uint32_t tier, uint32_t save_mask, uint32_t t2z_mode,
    uint32_t fp8_tape_mode, const ArchGeometry& g, uint64_t* out_scratch_bytes,
    uint64_t* out_replay_base = nullptr) {
  if (out_scratch_bytes == nullptr) return false;
  if (out_replay_base != nullptr) *out_replay_base = 0ULL;

  if (tier == TC2_TAPE_TIER_0_NONE) {
    // Forward-only temporary arena alongside simultaneously live forward intermediates.
    Tc2TapeSlice s{};
    AlignedBump tm_ws(0);
    IntervalLivenessVerifier ver_tm;
    if (g.sm90) {
      // foldjet_ops.py:624-627: out + planes + tri (all sized on padded tm_T).
      if (!tm_ws.alloc(g.tm_tri_bytes, &s, &ver_tm, "sm90_fwd_tm_out") ||
          !tm_ws.alloc(g.tm_planes_bytes, &s, &ver_tm, "sm90_fwd_tm_planes") ||
          !tm_ws.alloc(g.tm_tri_bytes, &s, &ver_tm, "sm90_fwd_tm_tri")) {
        return false;
      }
    } else {
      // foldjet_ops.py:487-491: out + planes + x + st_in + st_out (all sized on padded tm_T).
      if (!tm_ws.alloc(g.tm_tri_bytes, &s, &ver_tm, "sm80_fwd_tm_out") ||
          !tm_ws.alloc(g.tm_planes_bytes, &s, &ver_tm, "sm80_fwd_tm_planes") ||
          !tm_ws.alloc(g.tm_tri_bytes, &s, &ver_tm, "sm80_fwd_tm_tri") ||
          !tm_ws.alloc(g.tm_st_bytes, &s, &ver_tm, "sm80_fwd_tm_stin") ||
          !tm_ws.alloc(g.tm_st_bytes, &s, &ver_tm, "sm80_fwd_tm_stout")) {
        return false;
      }
    }
    const uint64_t tm_fwd = tm_ws.bytes_used();
    if (ver_tm.verify(tm_fwd) != TC2_OK) return false;

    AlignedBump ta_ws(0);
    IntervalLivenessVerifier ver_ta;
    if (g.sm90) {
      // foldjet_ops.py:931-944: out + qkvg + sbias + o + lse + flags/sched/fix/any_live.
      uint64_t half_l = 0;
      uint64_t ntasks = 0;
      uint64_t fix_bytes = 0;
      if (!checked_div_ceil(g.L, 2ULL, &half_l) ||
          !checked_mul3(4ULL, half_l, g.ta_s_pad / 64ULL, &ntasks) ||
          !CheckedOffset::checked_add(ntasks, 1ULL, &ntasks) ||
          !CheckedOffset::checked_mul(ntasks, sizeof(int32_t), &fix_bytes)) {
        return false;
      }
      if (!ta_ws.alloc(g.pair_bytes, &s, &ver_ta, "sm90_fwd_ta_out") ||
          !ta_ws.alloc(g.ta_qkvg_bytes, &s, &ver_ta, "sm90_fwd_ta_qkvg") ||
          !ta_ws.alloc(g.ta_bias_bytes, &s, &ver_ta, "sm90_fwd_ta_bias") ||
          !ta_ws.alloc(g.ta_o_bytes, &s, &ver_ta, "sm90_fwd_ta_o") ||
          !ta_ws.alloc(g.ta_lse_bytes, &s, &ver_ta, "sm90_fwd_ta_lse") ||
          !ta_ws.alloc(2ULL * sizeof(int32_t), &s, &ver_ta, "sm90_fwd_ta_flags") ||
          !ta_ws.alloc(sizeof(int32_t), &s, &ver_ta, "sm90_fwd_ta_sched") ||
          !ta_ws.alloc(fix_bytes, &s, &ver_ta, "sm90_fwd_ta_fix") ||
          !ta_ws.alloc(sizeof(int32_t), &s, &ver_ta, "sm90_fwd_ta_any_live")) {
        return false;
      }
    } else {
      // foldjet_ops.py:797-802 + worst-case foldjet_triattn_ffi.cu:97-116 forward arena
      // (covers unfused !F1/!F3 and split modes: max(xh[136], ayo[128]) + yo[128] + split[8] + any_live).
      uint64_t xh_bytes = 0;
      uint64_t split_bytes = 0;
      if (!checked_mul3(g.ta_T_y, 136ULL, kBf16Bytes, &xh_bytes) ||
          !checked_mul3(g.ta_T_y, 8ULL, kBf16Bytes, &split_bytes)) {
        return false;
      }
      if (!ta_ws.alloc(g.ta_o_bytes, &s, &ver_ta, "sm80_fwd_ta_out") ||
          !ta_ws.alloc(g.ta_st_bytes, &s, &ver_ta, "sm80_fwd_ta_stats") ||
          !ta_ws.alloc(g.ta_qkvg_bytes, &s, &ver_ta, "sm80_fwd_ta_y") ||
          !ta_ws.alloc(g.ta_bias_bytes, &s, &ver_ta, "sm80_fwd_ta_bias") ||
          !ta_ws.alloc(g.ta_o_bytes, &s, &ver_ta, "sm80_fwd_ta_o") ||
          !ta_ws.alloc(g.ta_lse_bytes, &s, &ver_ta, "sm80_fwd_ta_lse") ||
          !ta_ws.alloc(xh_bytes, &s, &ver_ta, "sm80_fwd_ta_xh") ||
          !ta_ws.alloc(g.ta_o_bytes, &s, &ver_ta, "sm80_fwd_ta_yo") ||
          !ta_ws.alloc(split_bytes, &s, &ver_ta, "sm80_fwd_ta_split") ||
          !ta_ws.alloc(sizeof(int32_t), &s, &ver_ta, "sm80_fwd_ta_any_live")) {
        return false;
      }
    }
    const uint64_t ta_fwd = ta_ws.bytes_used();
    if (ver_ta.verify(ta_fwd) != TC2_OK) return false;

    const uint64_t pair_peak = std::max(tm_fwd, ta_fwd);
    if (g.N_msa >= kDeepMsaMinS) {
      if (!is_deep_msa_t0_shape(static_cast<uint32_t>(g.L), static_cast<uint32_t>(g.N_msa))) {
        return false;
      }
      uint64_t pair_extra = 0ULL;
      DeepMsaT0Layout deep_lay{};
      if (!compute_deep_msa_pair_extra_bytes(arch_id, static_cast<uint32_t>(g.L), &pair_extra) ||
          !compute_deep_msa_t0_layout(
              arch_id, static_cast<uint32_t>(g.L), static_cast<uint32_t>(g.N_msa),
              pair_peak, pair_extra, &deep_lay)) {
        return false;
      }
      *out_scratch_bytes = deep_lay.total_scratch_bytes;
      return true;
    }

    *out_scratch_bytes = pair_peak;
    return true;
  }

  // Persistent region during backward of one block: intermediates absent from tape.
  AlignedBump persistent(0);
  IntervalLivenessVerifier persistent_ver;
  Tc2TapeSlice tmp{};

  const bool has_zb = (save_mask & TC2_SAVE_Z_BOUNDS) != 0u;
  const bool has_mt = (save_mask & TC2_SAVE_M_TRACK) != 0u;
  constexpr uint32_t kTmBwdMask = TC2_SAVE_TRIMUL_TRI | TC2_SAVE_TM_PLANES | TC2_SAVE_TM_PROJ_GATE;
  constexpr uint32_t kTaBwdMask = TC2_SAVE_TRIATTN_O_LSE | TC2_SAVE_TA_QKVG;
  constexpr uint32_t kPtBwdMask = TC2_SAVE_PT_1BIT | TC2_SAVE_LN_STATS;
  const bool has_tm_bwd = (save_mask & kTmBwdMask) == kTmBwdMask;
  const bool has_ta_bwd = (save_mask & kTaBwdMask) == kTaBwdMask;
  const bool has_pt_bwd = (save_mask & kPtBwdMask) == kPtBwdMask;

  const T2zFlags t2z = t2z_flags_for(
      arch_id, num_blocks, static_cast<uint32_t>(g.L), static_cast<uint32_t>(g.N_msa),
      g.opm_first, g.ta_y_cols, g.db_atomic, save_mask, t2z_mode);
  const uint8_t fmt_mask = compute_tape_fmt_mask(fp8_tape_mode, tier, save_mask);
  const bool mx_z0 = (fmt_mask & TC2_TAPE_FMT_Z0) != 0u;
  const bool mx_zb = (fmt_mask & TC2_TAPE_FMT_Z_BOUNDS) != 0u;
  const bool mx_ta_o = (fmt_mask & TC2_TAPE_FMT_TA_O) != 0u;
  const bool mx_tm_tri = (fmt_mask & TC2_TAPE_FMT_TM_TRI) != 0u;
  const bool mx_tm_pl = (fmt_mask & TC2_TAPE_FMT_TM_PLANES) != 0u;

  // Allocate complete replay scratch groups whenever a sublayer cannot run backward purely from tape.
  // When fp8_tape_mode == 0 (fmt_mask == 0), this block is 100% byte-identical to baseline BF16.
  if (!has_zb) {
    for (int i = 0; i < 5; ++i) {
      if (!persistent.alloc(g.pair_bytes, &tmp, &persistent_ver, "re_z_bound")) return false;
    }
  } else {
    if (mx_z0 && !persistent.alloc(g.pair_bytes, &tmp, &persistent_ver, "re_mx_z0")) return false;
    if ((t2z.drop_z2 || mx_zb) &&
        !persistent.alloc(g.pair_bytes, &tmp, &persistent_ver, "re_z1")) {
      return false;
    }
    if ((t2z.drop_z3 || mx_zb) &&
        !persistent.alloc(g.pair_bytes, &tmp, &persistent_ver, "re_z2")) {
      return false;
    }
    if (mx_zb) {
      if (!persistent.alloc(g.pair_bytes, &tmp, &persistent_ver, "re_mx_z3") ||
          !persistent.alloc(g.pair_bytes, &tmp, &persistent_ver, "re_mx_z4")) {
        return false;
      }
    }
    if (mx_z0 && (g.opm_first == 0u || g.N_msa == 1u)) {
      if (!persistent.alloc(g.pair_bytes, &tmp, &persistent_ver, "re_mx_pair_in")) return false;
    }
  }
  if (!(has_zb && has_mt)) {
    for (int i = 0; i < 4; ++i) {
      if (!persistent.alloc(g.msa_bytes, &tmp, &persistent_ver, "re_m_track")) return false;
    }
    if (!persistent.alloc(g.msa_trans_1bit_bytes, &tmp, &persistent_ver, "re_m_1bit") ||
        !persistent.alloc(g.opm_proj_bytes, &tmp, &persistent_ver, "re_opm_l") ||
        !persistent.alloc(g.opm_proj_bytes, &tmp, &persistent_ver, "re_opm_r")) {
      return false;
    }
  }
  if (!(has_zb && has_tm_bwd)) {
    for (int i = 0; i < 2; ++i) {
      if ((!t2z.keep_tm_tri || mx_tm_tri) &&
          !persistent.alloc(g.tm_tri_bytes, &tmp, &persistent_ver, "re_tm_tri")) {
        return false;
      }
      if (!persistent.alloc(g.tm_st_bytes, &tmp, &persistent_ver, "re_tm_stin") ||
          !persistent.alloc(g.tm_st_bytes, &tmp, &persistent_ver, "re_tm_stout") ||
          !persistent.alloc(g.tm_planes_bytes, &tmp, &persistent_ver, "re_tm_planes") ||
          !persistent.alloc(g.tm_ps_bytes, &tmp, &persistent_ver, "re_tm_ps") ||
          !persistent.alloc(g.tm_gs_bytes, &tmp, &persistent_ver, "re_tm_gs")) {
        return false;
      }
    }
  } else if (mx_tm_tri || mx_tm_pl) {
    for (int i = 0; i < 2; ++i) {
      if (mx_tm_tri && !persistent.alloc(g.tm_tri_bytes, &tmp, &persistent_ver, "re_mx_tm_tri")) {
        return false;
      }
      if (!persistent.alloc(g.tm_st_bytes, &tmp, &persistent_ver, "re_mx_tm_stin") ||
          !persistent.alloc(g.tm_st_bytes, &tmp, &persistent_ver, "re_mx_tm_stout")) {
        return false;
      }
      if (mx_tm_pl &&
          !persistent.alloc(g.tm_planes_bytes, &tmp, &persistent_ver, "re_mx_tm_planes")) {
        return false;
      }
      if (!persistent.alloc(g.tm_ps_bytes, &tmp, &persistent_ver, "re_mx_tm_ps") ||
          !persistent.alloc(g.tm_gs_bytes, &tmp, &persistent_ver, "re_mx_tm_gs")) {
        return false;
      }
    }
  }
  const bool has_ta_olse = (save_mask & TC2_SAVE_TRIATTN_O_LSE) != 0u;
  const bool has_ta_qkvg = (save_mask & TC2_SAVE_TA_QKVG) != 0u;
  const bool sm90_olse_ok = g.sm90 && g.L >= 128u && g.L <= 2048u && sm90_ta_w8_on_env();
  const bool sm8x_olse_ok =
      !g.sm90 && g.ta_y_cols == 512u && g.db_atomic &&
      g.L >= 320u && g.L <= 1920u && !bw_ta_legacy_env();
  const bool is_olse_mask =
      (sm90_olse_ok || sm8x_olse_ok) &&
      (save_mask == kSaveMaskT2LiteOlse || save_mask == kSaveMaskT3TmOlse ||
       (save_mask == kSaveMaskT2TriOlse && t2z.keep_tm_tri));
  if (is_olse_mask && has_zb && has_ta_olse && !has_ta_qkvg) {
    // Partial O+LSE attention tape: F1-only replay only needs persistent qkvg + bias (ta_o/ta_lse live on tape!).
    for (int i = 0; i < 2; ++i) {
      if (!persistent.alloc(g.ta_qkvg_bytes, &tmp, &persistent_ver, "re_ta_qkvg") ||
          !persistent.alloc(g.ta_bias_bytes, &tmp, &persistent_ver, "re_ta_bias")) {
        return false;
      }
    }
    if (mx_ta_o &&
        !persistent.alloc(t2z.unpad_ta ? g.pair_bytes : g.ta_o_bytes,
                          &tmp, &persistent_ver, "re_mx_ta_o")) {
      return false;
    }
  } else if (!(has_zb && has_ta_bwd)) {
    for (int i = 0; i < 2; ++i) {
      if (!persistent.alloc(g.ta_o_bytes, &tmp, &persistent_ver, "re_ta_o") ||
          !persistent.alloc(g.ta_lse_bytes, &tmp, &persistent_ver, "re_ta_lse") ||
          !persistent.alloc(g.ta_st_bytes, &tmp, &persistent_ver, "re_ta_stin") ||
          !persistent.alloc(g.ta_qkvg_bytes, &tmp, &persistent_ver, "re_ta_qkvg") ||
          !persistent.alloc(g.ta_bias_bytes, &tmp, &persistent_ver, "re_ta_bias")) {
        return false;
      }
    }
  } else if (mx_ta_o) {
    if (ta_raw_cabi_supported_planner(arch_id, g.L, g.ta_y_cols, g.db_atomic)) {
      if (!persistent.alloc(t2z.unpad_ta ? g.pair_bytes : g.ta_o_bytes,
                            &tmp, &persistent_ver, "re_mx_ta_o")) {
        return false;
      }
    } else {
      // Single-direction fallback staging for tiny L<64 or legacy non-raw-CABI TriAttn paths.
      if (!persistent.alloc(g.ta_o_bytes, &tmp, &persistent_ver, "re_mx_ta_fb_o") ||
          !persistent.alloc(g.ta_lse_bytes, &tmp, &persistent_ver, "re_mx_ta_fb_lse") ||
          !persistent.alloc(g.ta_st_bytes, &tmp, &persistent_ver, "re_mx_ta_fb_st") ||
          !persistent.alloc(g.ta_qkvg_tape_bytes, &tmp, &persistent_ver, "re_mx_ta_fb_qkvg") ||
          !persistent.alloc(g.ta_bias_bytes, &tmp, &persistent_ver, "re_mx_ta_fb_bias")) {
        return false;
      }
    }
  }
  if (!(has_zb && has_pt_bwd)) {
    if (!persistent.alloc(g.pt_1bit_bytes, &tmp, &persistent_ver, "re_pt_1bit")) return false;
    for (int i = 0; i < 5; ++i) {
      if (!persistent.alloc(g.ln_stat_bytes, &tmp, &persistent_ver, "re_ln_stat")) return false;
    }
  }

  const uint64_t replay_base = persistent.bytes_used();
  if (persistent_ver.verify(replay_base) != TC2_OK) return false;

  // Phase A: TriMul backward workspace (exact FoldJet buffers incl. checked partials).
  uint64_t tm_ws_bytes = 0;
  {
    AlignedBump b(replay_base);
    IntervalLivenessVerifier v;
    if (g.sm90) {
      uint64_t five_pair = 0;
      if (!CheckedOffset::checked_mul(g.tm_tri_bytes, 5ULL, &five_pair)) return false;
      if (!b.alloc(five_pair, &tmp, &v, "sm90_tm_bwd") ||
          !b.alloc(10ULL * kMiB, &tmp, &v, "sm90_tm_ring")) {
        return false;
      }
    } else {
      // W3B-2 fused Blackwell/Ampere TriMul bwd: dt(128) + dxn_g(128) + dplanes(256) = 512 BF16 ch
      // (3.0x smaller than Wave 2 1536 ch; zero dpr/dcat/dor/dxn/s12/part_o/part_gb/part_i!).
      (void)arch_max_sm_count;
      uint64_t dt_b = 0;
      uint64_t dxng_b = 0;
      uint64_t dplanes_b = 0;
      if (!checked_mul3(g.tm_T, kPairCh, kBf16Bytes, &dt_b) ||
          !checked_mul3(g.tm_T, kPairCh, kBf16Bytes, &dxng_b) ||
          !checked_mul3(g.tm_T, 2ULL * kPairCh, kBf16Bytes, &dplanes_b)) {
        return false;
      }
      if (!b.alloc(dt_b, &tmp, &v, "sm80_tm_opt_dt") ||
          !b.alloc(dxng_b, &tmp, &v, "sm80_tm_opt_dxng") ||
          !b.alloc(dplanes_b, &tmp, &v, "sm80_tm_opt_dplanes")) {
        return false;
      }
    }
    tm_ws_bytes = b.bytes_used(replay_base);
    if (v.verify(b.bytes_used(), nullptr, replay_base) != TC2_OK) return false;
  }

  // Phase B: TriAttn backward workspace (exact foldjet_triattn_ffi.cu:118-147).
  uint64_t ta_ws_bytes = 0;
  {
    AlignedBump b(replay_base);
    IntervalLivenessVerifier v;
    if (g.sm90) {
      uint64_t five_o = 0;
      uint64_t dbias_b = 0;
      uint64_t s_sq = 0;
      if (!CheckedOffset::checked_mul(g.ta_o_bytes, 5ULL, &five_o) ||
          !CheckedOffset::checked_mul(g.ta_s_pad, g.ta_s_pad, &s_sq) ||
          !checked_mul3(s_sq, kTriAttnHeads, kF32Bytes, &dbias_b)) {
        return false;
      }
      if (!b.alloc(five_o, &tmp, &v, "sm90_ta_bwd") ||
          !b.alloc(g.ta_lse_bytes, &tmp, &v, "sm90_ta_delta") ||
          !b.alloc(dbias_b, &tmp, &v, "sm90_ta_dbias") ||
          !b.alloc(dbias_b, &tmp, &v, "sm90_ta_slab")) {
        return false;
      }
    } else {
      uint64_t dqkvg_b = 0;
      uint64_t delta_b = 0;
      if (!checked_mul3(g.ta_T_y, 512ULL, kBf16Bytes, &dqkvg_b) ||
          !checked_mul3(g.ta_T_y, kTriAttnHeads, kF32Bytes, &delta_b)) {
        return false;
      }
      if (!b.alloc(dqkvg_b, &tmp, &v, "sm80_ta_dqkvg") ||
          !b.alloc(g.ta_o_bytes, &tmp, &v, "sm80_ta_dov") ||
          !b.alloc(delta_b, &tmp, &v, "sm80_ta_delta") ||
          !b.alloc(g.ta_bias_bytes, &tmp, &v, "sm80_ta_biast")) {
        return false;
      }
      // Always reserve worst-case dy_ws + da/dxn so disabling B1/B3 never under-allocates.
      if (!b.alloc(g.ta_o_bytes, &tmp, &v, "sm80_ta_dyws") ||
          !b.alloc(g.ta_o_bytes, &tmp, &v, "sm80_ta_da")) {
        return false;
      }
      if (g.db_atomic) {
        uint64_t db_f32_b = 0;
        if (!checked_mul3(g.ta_T_y, kTriAttnHeads, kF32Bytes, &db_f32_b)) return false;
        if (!b.alloc(db_f32_b, &tmp, &v, "sm80_ta_dbf32")) return false;
      } else {
        // Non-atomic dbp[ceil(S_pad/4), 4, ta_T_y] BF16 + db[4, ta_T_y] BF16.
        uint64_t groups = 0;
        uint64_t dbp_b = 0;
        if (!checked_div_ceil(g.ta_s_pad, 4ULL, &groups) ||
            !checked_mul4(groups, kTriAttnHeads, g.ta_T_y, kBf16Bytes, &dbp_b)) {
          return false;
        }
        if (!b.alloc(dbp_b, &tmp, &v, "sm80_ta_dbp") ||
            !b.alloc(g.ta_bias_bytes, &tmp, &v, "sm80_ta_db")) {
          return false;
        }
      }
    }
    ta_ws_bytes = b.bytes_used(replay_base);
    if (v.verify(b.bytes_used(), nullptr, replay_base) != TC2_OK) return false;
  }

  // Phase C: PairTransition backward workspace.
  uint64_t pt_ws_bytes = 0;
  {
    AlignedBump b(replay_base);
    IntervalLivenessVerifier v;
    uint64_t hid_bytes = 0;
    if (!checked_mul3(g.T, 4ULL * kPairCh, kBf16Bytes, &hid_bytes)) return false;
    if (!b.alloc(hid_bytes, &tmp, &v, "pt_hidden") ||
        !b.alloc(g.pair_bytes, &tmp, &v, "pt_dz")) {
      return false;
    }
    pt_ws_bytes = b.bytes_used(replay_base);
    if (v.verify(b.bytes_used(), nullptr, replay_base) != TC2_OK) return false;
  }

  const uint64_t max_sublayer_ws = std::max({tm_ws_bytes, ta_ws_bytes, pt_ws_bytes});
  if (out_replay_base != nullptr) *out_replay_base = replay_base;
  return CheckedOffset::checked_add(replay_base, max_sublayer_ws, out_scratch_bytes);
}

struct BuiltCandidate {
  Tc2TapePlan plan{};
  bool ok = false;
  bool overflow = false;
};

BuiltCandidate build_candidate(
    const Tc2TapePlanRequest& req, const ArchGeometry& g,
    uint32_t effective_preset, uint32_t base_mask, uint32_t high_mask,
    uint32_t high_tier, uint32_t low_tier, uint32_t high_blocks,
    uint64_t per_worker_budget, uint64_t weight_slab_bytes, uint64_t rec0_carry_bytes,
    uint64_t safety_headroom_bytes, uint32_t multi_state_count,
    uint32_t t2z_mode_override = kT2zModeAuto) {
  BuiltCandidate cand;
  Tc2TapePlan& p = cand.plan;
  std::memset(&p, 0, sizeof(p));

  p.abi_version = TC2_TRUNK_ABI_VERSION;
  p.arch_id = req.arch_id;
  p.L = req.L;
  p.N_msa = req.N_msa;
  p.num_blocks = req.num_blocks;
  p.preset_requested = req.preset;
  p.preset_effective = effective_preset;
  p.full_tier_blocks = high_blocks;
  p.cublas_ws_bytes = TC2_CUBLAS_WS_BYTES;
  p.weight_slab_bytes = weight_slab_bytes;
  p.rec0_carry_bytes = rec0_carry_bytes;
  p.safety_headroom_bytes = safety_headroom_bytes;
  p.fp8_tape_mode = req.fp8_tape_mode;

  const uint32_t t2z_mode = resolve_t2z_mode(req.total_vram_bytes, t2z_mode_override);
  const uint32_t low_count = req.num_blocks - high_blocks;
  uint64_t cursor = 0;
  uint64_t peak_scratch = 0;

  for (uint32_t i = 0; i < req.num_blocks; ++i) {
    const bool is_high = (i >= low_count);
    const uint32_t blk_tier = is_high ? high_tier : low_tier;
    const uint32_t blk_mask = is_high ? high_mask : base_mask;
    uint64_t blk_bytes = 0;
    IntervalLivenessVerifier blk_ver;
    if (!layout_single_block(req.arch_id, req.num_blocks, i, blk_tier, blk_mask, t2z_mode,
                             req.fp8_tape_mode, g, cursor,
                             &p.blocks[i], &blk_bytes, &blk_ver)) {
      cand.overflow = true;
      return cand;
    }
    uint64_t next_cursor = 0;
    if (!CheckedOffset::checked_add(cursor, blk_bytes, &next_cursor)) {
      cand.overflow = true;
      return cand;
    }
    if (blk_ver.verify(next_cursor, nullptr, cursor) != TC2_OK) {
      cand.overflow = true;
      return cand;
    }
    cursor = next_cursor;

    uint64_t blk_scratch = 0;
    if (!compute_block_peak_scratch_bytes(req.arch_id, req.num_blocks, blk_tier, blk_mask, t2z_mode,
                                          req.fp8_tape_mode, g, &blk_scratch)) {
      cand.overflow = true;
      return cand;
    }
    peak_scratch = std::max(peak_scratch, blk_scratch);
  }

  p.total_tape_bytes = cursor;
  p.peak_scratch_bytes = peak_scratch;

  uint64_t all_tapes = 0;
  if (!CheckedOffset::checked_mul(p.total_tape_bytes, multi_state_count, &all_tapes)) {
    cand.overflow = true;
    return cand;
  }
  // Include exact runtime harness extra scratch (ping-pong, 8B LN seam, dropout wrapper, pad tail).
  uint64_t harness_extra = 0;
  if (!compute_harness_extra_scratch_bytes_checked(
          req.arch_id, req.L, req.N_msa, /*TC2_MODE_FULL_EVO=*/1u, &harness_extra)) {
    cand.overflow = true;
    return cand;
  }
  uint64_t est = 0;
  const std::array<uint64_t, 8> terms = {
      weight_slab_bytes,
      kNonTrunkResidentJaxBytes,
      rec0_carry_bytes,
      all_tapes,
      peak_scratch,
      harness_extra,
      TC2_CUBLAS_WS_BYTES,
      req.reserved_jax_bytes,
  };
  for (uint64_t t : terms) {
    if (!CheckedOffset::checked_add(est, t, &est)) {
      cand.overflow = true;
      return cand;
    }
  }
  if (!CheckedOffset::checked_add(est, safety_headroom_bytes, &est)) {
    cand.overflow = true;
    return cand;
  }
  p.estimated_total_vram_bytes = est;
  p.fits_budget = (per_worker_budget > 0 && est <= per_worker_budget) ? 1u : 0u;

  PlanHasher hasher;
  hasher.mix_u32(p.abi_version);
  hasher.mix_u32(p.arch_id);
  hasher.mix_u32(p.L);
  hasher.mix_u32(p.N_msa);
  hasher.mix_u32(p.num_blocks);
  hasher.mix_u32(p.preset_requested);
  hasher.mix_u32(p.preset_effective);
  hasher.mix_u32(p.full_tier_blocks);
  hasher.mix_u32(multi_state_count);
  hasher.mix_u32(req.workers_per_gpu == 0 ? 1u : req.workers_per_gpu);
  hasher.mix_u32(g.ta_y_cols);
  if (g.ta_qkvg_tape_bytes != g.ta_qkvg_bytes) hasher.mix_u64(g.ta_qkvg_tape_bytes);
  if (g.tm_ab_pad != g.tm_l_pad) hasher.mix_u64(g.tm_planes_bytes);
  if (g.sm90 || g.tm_ps_bytes != g.tm_tri_bytes || g.tm_gs_bytes != g.tm_tri_bytes) {
    hasher.mix_u64(g.tm_ps_bytes);
    hasher.mix_u64(g.tm_gs_bytes);
  }
  if (g.mr_pb_cache_bytes > 0ULL || g.mr_qkvg_cache_bytes > 0ULL) {
    hasher.mix_u64(g.mr_pb_cache_bytes);
    hasher.mix_u64(g.mr_qkvg_cache_bytes);
  }
  hasher.mix_u32(g.opm_first);
  hasher.mix_u32(g.db_atomic ? 1u : 0u);
  if (p.fp8_tape_mode != TC2_FP8_TAPE_MODE_BF16) {
    hasher.mix_u32(p.fp8_tape_mode);
  }
  hasher.mix_u64(p.total_tape_bytes);
  hasher.mix_u64(p.peak_scratch_bytes);
  hasher.mix_u64(p.cublas_ws_bytes);
  for (uint32_t i = 0; i < p.num_blocks; ++i) {
    const Tc2BlockTapeDesc& b = p.blocks[i];
    hasher.mix_u32(b.block_index);
    hasher.mix_u32(b.save_mask);
    hasher.mix_u32(b.tm_l_pad);
    hasher.mix_u32(b.ta_s_pad);
    hasher.mix_u32(b.tier_effective);
    hasher.mix_u32(b.ta_y_cols);
    hasher.mix_u32(b.opm_first);
    hasher.mix_u32(b.db_atomic);
    hasher.mix_u64(b.block_offset);
    hasher.mix_u64(b.block_bytes);
    const T2zFlags bt_t2z = t2z_flags_for(
        p.arch_id, p.num_blocks, static_cast<uint32_t>(g.L), static_cast<uint32_t>(g.N_msa),
        g.opm_first, b.ta_y_cols, b.db_atomic != 0u, b.save_mask, t2z_mode);
    if (bt_t2z.any()) {
      hasher.mix_u32(bt_t2z.tag());
    }
    if (b.tape_fmt_mask != 0u) {
      hasher.mix_u32(b.tape_fmt_mask);
    }
  }
  p.plan_hash_u64 = hasher.finish();
  cand.ok = true;
  return cand;
}

bool check_slice_exact(const Tc2TapeSlice& s, uint64_t expected_bytes, const char* name,
                       std::string* err_out) {
  if (s.bytes != expected_bytes) {
    if (err_out) {
      std::ostringstream oss;
      oss << "slice " << name << " bytes " << s.bytes << " != expected " << expected_bytes;
      *err_out = oss.str();
    }
    return false;
  }
  if (expected_bytes == 0) {
    if (s.offset != 0) {
      if (err_out) {
        std::ostringstream oss;
        oss << "absent slice " << name << " has non-zero offset " << s.offset;
        *err_out = oss.str();
      }
      return false;
    }
  } else if ((s.offset % TC2_CACHE_ALIGN) != 0) {
    if (err_out) {
      std::ostringstream oss;
      oss << "slice " << name << " offset " << s.offset << " unaligned";
      *err_out = oss.str();
    }
    return false;
  }
  return true;
}

}  // namespace

Tc2Status IntervalLivenessVerifier::verify(
    uint64_t capacity_bytes, std::string* err_out, uint64_t min_offset) const {
  if (intervals_.empty()) {
    return TC2_OK;
  }
  std::vector<Interval> sorted = intervals_;
  std::sort(sorted.begin(), sorted.end(), [](const Interval& a, const Interval& b) {
    if (a.start != b.start) return a.start < b.start;
    return a.end < b.end;
  });

  uint64_t prev_end = 0;
  const char* prev_label = "";
  for (size_t i = 0; i < sorted.size(); ++i) {
    const Interval& iv = sorted[i];
    if (iv.end < iv.start) {
      if (err_out) *err_out = "inverted interval";
      return TC2_ERR_OVERFLOW;
    }
    if (iv.start < min_offset) {
      if (err_out) {
        std::ostringstream oss;
        oss << "interval " << iv.label << " start " << iv.start
            << " precedes min_offset " << min_offset;
        *err_out = oss.str();
      }
      return TC2_ERR_INVALID_ARG;
    }
    if (iv.end > capacity_bytes) {
      if (err_out) {
        std::ostringstream oss;
        oss << "interval " << iv.label << " [" << iv.start << ", " << iv.end
            << ") exceeds capacity " << capacity_bytes;
        *err_out = oss.str();
      }
      return TC2_ERR_OOM;
    }
    if (alignment_ > 0 && (iv.start % alignment_) != 0) {
      if (err_out) {
        std::ostringstream oss;
        oss << "interval " << iv.label << " start " << iv.start
            << " is not aligned to " << alignment_;
        *err_out = oss.str();
      }
      return TC2_ERR_INVALID_ARG;
    }
    if (i > 0 && iv.start < prev_end) {
      if (err_out) {
        std::ostringstream oss;
        oss << "overlap between " << prev_label << " (end=" << prev_end << ") and "
            << iv.label << " (start=" << iv.start << ")";
        *err_out = oss.str();
      }
      return TC2_ERR_OVERFLOW;
    }
    prev_end = iv.end;
    prev_label = iv.label;
  }
  return TC2_OK;
}

uint32_t preset_save_mask(uint32_t preset) noexcept {
  switch (preset) {
    case TC2_TAPE_TIER_0_NONE:
      return TC2_SAVE_NONE;
    case TC2_TAPE_TIER_1_CKPT_ONLY:
      return TC2_SAVE_MASK_TIER_1_ENTRY;
    case TC2_TAPE_TIER_2_COMPACT:
      return TC2_SAVE_MASK_TIER_2_COMPACT;
    case TC2_TAPE_TIER_3_BALANCED:
      return TC2_SAVE_MASK_TIER_3_BALANCED;
    case TC2_TAPE_TIER_4_FULL_SAVE:
      return TC2_SAVE_MASK_TIER_4_FULL_SAVE;
    default:
      return TC2_SAVE_MASK_TIER_1_ENTRY;
  }
}

uint8_t compute_tape_fmt_mask(
    uint32_t fp8_tape_mode, uint32_t tier, uint32_t save_mask) noexcept {
  // Immutable Default & HybB+ Precision Law:
  //   - fp8_tape_mode == 0 -> exact lossless BF16 (mask 0).
  //   - T0 / T1 blocks ALWAYS keep Z0 (pair_in) at 256 B/row BF16 (mask 0).
  //   - TA Q/K (ta_qkvg) NEVER have a format bit and always stay 256 B/row BF16.
  if (fp8_tape_mode == TC2_FP8_TAPE_MODE_BF16 || tier <= TC2_TAPE_TIER_1_CKPT_ONLY) {
    return 0u;
  }
  uint8_t mask = TC2_TAPE_FMT_Z0;
  if ((save_mask & TC2_SAVE_Z_BOUNDS) != 0u) mask |= TC2_TAPE_FMT_Z_BOUNDS;
  if ((save_mask & TC2_SAVE_TRIATTN_O_LSE) != 0u) mask |= TC2_TAPE_FMT_TA_O;
  if ((save_mask & TC2_SAVE_TRIMUL_TRI) != 0u) mask |= TC2_TAPE_FMT_TM_TRI;
  if ((save_mask & TC2_SAVE_TM_PLANES) != 0u) mask |= TC2_TAPE_FMT_TM_PLANES;
  return mask;
}

uint64_t estimate_model_weight_slab_bytes(uint32_t arch_id, uint32_t num_blocks) noexcept {
  uint64_t per_blk = 0;
  if (!compute_block_weight_slab_bytes(arch_id, &per_blk)) {
    return 0;
  }
  uint64_t hdr = 0;
  uint64_t tbl_raw = 0;
  uint64_t tbl = 0;
  uint64_t blocks_total = 0;
  uint64_t sum = 0;
  if (!CheckedOffset::checked_align_up(sizeof(Tc2WeightSlabHeader), TC2_WEIGHT_SLAB_ALIGN, &hdr) ||
      !CheckedOffset::checked_mul(sizeof(Tc2BlockWeightOffsets), num_blocks, &tbl_raw) ||
      !CheckedOffset::checked_align_up(tbl_raw, TC2_WEIGHT_SLAB_ALIGN, &tbl) ||
      !CheckedOffset::checked_mul(per_blk, num_blocks, &blocks_total) ||
      !CheckedOffset::checked_add(hdr, tbl, &sum) ||
      !CheckedOffset::checked_add(sum, blocks_total, &sum)) {
    return 0;
  }
  return sum;
}

uint32_t extra_msa_preset_save_mask(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa,
    uint8_t opm_first, uint32_t ta_y_cols, bool db_atomic, uint32_t preset) noexcept {
  if (!is_extra_msa_nb(num_blocks, N_msa, opm_first) || !extra_graded_on_env() ||
      (is_sm90_family(arch_id) && L <= 256u)) {
    return preset_save_mask(preset);
  }
  const bool sm90 = is_sm90_family(arch_id);
  const bool sm90_olse_ok = sm90 && L > 256u && L <= 2048u && !sm90_tm_legacy_env() &&
                            sm90_s1_on_env() && !sm90_extra_tm_gs_active_planner(arch_id, L) &&
                            sm90_ta_w8_on_env() && sm90_extra_fast_on_env() && (L & 7u) == 0u;
  const bool sm8x_olse_ok = !sm90 && ta_y_cols == 512u && db_atomic &&
                            L >= 320u && L <= 1920u && !bw_ta_legacy_env();
  if (preset == TC2_TAPE_TIER_2_COMPACT) {
    return (sm90_olse_ok || sm8x_olse_ok) ? kSaveMaskT2LiteOlse : preset_save_mask(preset);
  }
  if (preset == TC2_TAPE_TIER_3_BALANCED) {
    if ((sm90_olse_ok && sm90_s1_nops_active(arch_id, num_blocks, L, N_msa, opm_first)) ||
        sm8x_olse_ok) {
      return kSaveMaskT3TmOlse;
    }
  }
  return preset_save_mask(preset);
}

bool extra_graded_enabled_for_plan() noexcept {
  return extra_graded_on_env();
}

bool sm120_tm_nops_active_for_plan(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa,
    uint8_t opm_first) noexcept {
  return sm120_tm_nops_active(arch_id, num_blocks, L, N_msa, opm_first);
}

bool sm90_tm_ab_pitch64_active_for_plan(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa,
    uint8_t opm_first) noexcept {
  return sm90_tm_ab_pitch64_active(arch_id, num_blocks, L, N_msa, opm_first);
}

uint32_t sm90_tm_ab_pitch64_pad(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa,
    uint8_t opm_first, uint32_t tm_l_pad) noexcept {
  return sm90_tm_ab_pitch64_active(arch_id, num_blocks, L, N_msa, opm_first)
             ? ((L + 63u) & ~63u)
             : tm_l_pad;
}

bool extra_ta_kv_only_active_for_plan(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa,
    uint8_t opm_first, uint32_t ta_y_cols, bool db_atomic) noexcept {
  return !is_sm90_family(arch_id) && ta_y_cols == 512u &&
         is_extra_msa_nb(num_blocks, N_msa, opm_first) &&
         extra_graded_on_env() && L >= 320u && L <= 1920u && (L % 16u) == 0u &&
         db_atomic && !bw_ta_legacy_env() && (L > 512u || sm8x_ta_kv_only_320_on_env());
}

bool sm90_extra_tm_gs_active_for_plan(uint32_t arch_id, uint32_t L) noexcept {
  return sm90_extra_tm_gs_active_planner(arch_id, L);
}

uint32_t tc2_t2z_mode_env_raw() noexcept {
  return t2z_mode_env_raw();
}

uint32_t tc2_resolve_t2z_mode_for_vram(uint64_t total_vram_bytes) noexcept {
  return resolve_t2z_mode(total_vram_bytes, kT2zModeAuto);
}

Tc2Status plan_trunk_tape_cpp(const Tc2TapePlanRequest& req, Tc2TapePlan* out_plan) {
  return plan_trunk_tape_graded_cpp(req, 0u, out_plan);
}

Tc2Status plan_trunk_tape_graded_cpp(
    const Tc2TapePlanRequest& req, uint32_t high_save_mask, Tc2TapePlan* out_plan) {
  return plan_trunk_tape_graded_t2z_cpp(req, high_save_mask, kT2zModeAuto, out_plan);
}

Tc2Status plan_trunk_tape_graded_t2z_cpp(
    const Tc2TapePlanRequest& req, uint32_t high_save_mask, uint32_t t2z_mode_override,
    Tc2TapePlan* out_plan) {
  if (out_plan == nullptr || (t2z_mode_override > 2u && t2z_mode_override != kT2zModeAuto)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t resolved_t2z = resolve_t2z_mode(req.total_vram_bytes, t2z_mode_override);
  auto build_cand = [&](uint32_t effective_preset, uint32_t base_mask, uint32_t high_mask,
                        uint32_t high_tier, uint32_t low_tier, uint32_t high_blocks,
                        uint64_t per_worker_budget, uint64_t weight_slab_bytes,
                        uint64_t rec0_carry_bytes, uint64_t safety_headroom_bytes,
                        uint32_t multi_state_count, const ArchGeometry& g_in) -> BuiltCandidate {
    return build_candidate(
        req, g_in, effective_preset, base_mask, high_mask, high_tier, low_tier, high_blocks,
        per_worker_budget, weight_slab_bytes, rec0_carry_bytes, safety_headroom_bytes,
        multi_state_count, resolved_t2z);
  };
  std::memset(out_plan, 0, sizeof(*out_plan));

  if (!is_supported_arch(req.arch_id)) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  if (req.L == 0 || req.N_msa == 0 || req.N_msa > kDeepMsaMaxS || req.num_blocks == 0 ||
      req.num_blocks > TC2_MAX_EVOFORMER_BLOCKS || req.preset > TC2_TAPE_TIER_AUTO ||
      req.graded_full_blocks > req.num_blocks || req.opm_first > 1u ||
      req.ta_layout_mode > 2u || req.ta_db_atomic_mode > 2u ||
      req.fp8_tape_mode > TC2_FP8_TAPE_MODE_HYBB_PLUS_MXFP8) {
    return TC2_ERR_INVALID_ARG;
  }
  // Phase 2A deep-MSA (9 <= N_msa <= 512) is strictly T0 forward-only (zero backward tape).
  if (req.N_msa >= kDeepMsaMinS &&
      (req.L > kDeepMsaMaxL || req.preset != TC2_TAPE_TIER_0_NONE ||
       req.custom_save_mask != 0u || req.graded_full_blocks != 0u ||
       req.graded_high_preset != 0u)) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((req.custom_save_mask & ~TC2_SAVE_MASK_ALL) != 0u ||
      (high_save_mask & ~TC2_SAVE_MASK_ALL) != 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  if (req.graded_full_blocks > 0u) {
    if (req.graded_high_preset == TC2_TAPE_TIER_AUTO ||
        req.graded_high_preset > TC2_TAPE_TIER_AUTO) {
      return TC2_ERR_INVALID_ARG;
    }
    const uint32_t low_tier =
        (req.preset == TC2_TAPE_TIER_AUTO)
            ? static_cast<uint32_t>(TC2_TAPE_TIER_1_CKPT_ONLY)
            : req.preset;
    const uint32_t high_tier =
        (req.graded_high_preset == 0u)
            ? std::min<uint32_t>(low_tier + 1u, static_cast<uint32_t>(TC2_TAPE_TIER_4_FULL_SAVE))
            : req.graded_high_preset;
    if (low_tier == TC2_TAPE_TIER_0_NONE || high_tier < low_tier) {
      return TC2_ERR_INVALID_ARG;
    }
  } else if (req.graded_high_preset != 0u) {
    if (req.graded_high_preset >= TC2_TAPE_TIER_AUTO) {
      return TC2_ERR_INVALID_ARG;
    }
  }

  ArchGeometry g{};
  if (!compute_arch_geometry(req.arch_id, req.L, req.N_msa, req.num_blocks, req.opm_first,
                             req.ta_layout_mode, req.ta_db_atomic_mode, &g)) {
    return TC2_ERR_OVERFLOW;
  }

  const uint32_t workers = req.workers_per_gpu == 0 ? 1u : req.workers_per_gpu;
  const uint32_t resident_models = req.num_resident_models == 0 ? 1u : req.num_resident_models;
  const uint32_t multi_states = req.multi_state_count == 0 ? 1u : req.multi_state_count;

  const uint64_t total_vram = req.total_vram_bytes;
  const uint64_t free_vram = req.free_vram_bytes == 0 ? total_vram : req.free_vram_bytes;
  const uint64_t raw_cap = std::min(total_vram, free_vram);
  const uint64_t per_worker_budget = raw_cap / workers;

  const uint64_t free_per_worker = free_vram / workers;
  const uint64_t ten_pct = free_per_worker / 10ULL;
  const uint64_t safety_headroom = std::max(kMinSafetyHeadroomBytes, ten_pct);

  const uint64_t slab_per_model = estimate_model_weight_slab_bytes(req.arch_id, req.num_blocks);
  if (slab_per_model == 0) return TC2_ERR_OVERFLOW;
  uint64_t weight_slab_bytes = 0;
  if (!CheckedOffset::checked_mul(slab_per_model, resident_models, &weight_slab_bytes)) {
    return TC2_ERR_OVERFLOW;
  }

  // Recycled state carry: prev_pair [L, L, 128] FP32 + prev_msa_first_row [L, 256] FP32 +
  // prev_pos [L, 37, 3] FP32 + live IO Z/M BF16.
  uint64_t prev_pair_f32 = 0;
  uint64_t prev_msa_row_f32 = 0;
  uint64_t prev_pos_f32 = 0;
  if (!checked_mul3(g.T, kPairCh, kF32Bytes, &prev_pair_f32) ||
      !checked_mul3(g.L, kMsaCh, kF32Bytes, &prev_msa_row_f32) ||
      !checked_mul3(g.L, 37ULL * 3ULL, kF32Bytes, &prev_pos_f32)) {
    return TC2_ERR_OVERFLOW;
  }
  uint64_t rec0_carry = 0;
  const std::array<uint64_t, 5> carry_terms = {
      prev_pair_f32, prev_msa_row_f32, prev_pos_f32, g.pair_bytes, g.msa_bytes};
  for (uint64_t term : carry_terms) {
    uint64_t aligned = 0;
    if (!CheckedOffset::checked_align_up(term, TC2_CACHE_ALIGN, &aligned) ||
        !CheckedOffset::checked_add(rec0_carry, aligned, &rec0_carry)) {
      return TC2_ERR_OVERFLOW;
    }
  }

  auto is_olse_mask_val = [](uint32_t m) noexcept {
    return m == kSaveMaskT2LiteOlse || m == kSaveMaskT3TmOlse;
  };
  if (is_sm90_family(req.arch_id) && !sm90_ta_w8_on_env() &&
      (is_olse_mask_val(req.custom_save_mask) || is_olse_mask_val(high_save_mask))) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }

  // Honor explicit mixed k/N grading BEFORE AUTO fallback.
  if (req.graded_full_blocks > 0u) {
    uint32_t low_tier =
        (req.preset == TC2_TAPE_TIER_AUTO)
            ? static_cast<uint32_t>(TC2_TAPE_TIER_1_CKPT_ONLY)
            : req.preset;
    uint32_t high_tier =
        (req.graded_high_preset == 0u)
            ? std::min<uint32_t>(low_tier + 1u, static_cast<uint32_t>(TC2_TAPE_TIER_4_FULL_SAVE))
            : req.graded_high_preset;
    uint32_t low_mask =
        (req.custom_save_mask != 0u)
            ? req.custom_save_mask
            : extra_msa_preset_save_mask(
                  req.arch_id, req.num_blocks, req.L, static_cast<uint32_t>(g.N_msa),
                  g.opm_first, g.ta_y_cols, g.db_atomic, low_tier);
    uint32_t high_mask =
        (high_save_mask != 0u)
            ? high_save_mask
            : extra_msa_preset_save_mask(
                  req.arch_id, req.num_blocks, req.L, static_cast<uint32_t>(g.N_msa),
                  g.opm_first, g.ta_y_cols, g.db_atomic, high_tier);
    if (is_extra_msa_nb(req.num_blocks, static_cast<uint32_t>(g.N_msa), g.opm_first)) {
      auto extra_mask_ok = [](uint32_t m) noexcept {
        return m == TC2_SAVE_MASK_TIER_1_ENTRY || m == kSaveMaskT2LiteOlse ||
               m == kSaveMaskT3TmOlse || m == TC2_SAVE_MASK_TIER_4_FULL_SAVE;
      };
      if (req.custom_save_mask == 0u && !extra_mask_ok(low_mask)) {
        low_mask = TC2_SAVE_MASK_TIER_1_ENTRY;
        low_tier = TC2_TAPE_TIER_1_CKPT_ONLY;
      }
      if (high_save_mask == 0u && !extra_mask_ok(high_mask)) {
        high_mask = TC2_SAVE_MASK_TIER_4_FULL_SAVE;
        high_tier = TC2_TAPE_TIER_4_FULL_SAVE;
      }
    }
    BuiltCandidate cand = build_cand(
        low_tier, low_mask, high_mask, high_tier, low_tier,
        req.graded_full_blocks, per_worker_budget, weight_slab_bytes, rec0_carry,
        safety_headroom, multi_states, g);
    if (!cand.ok) return TC2_ERR_OVERFLOW;
    *out_plan = cand.plan;
    return cand.plan.fits_budget ? TC2_OK : TC2_ERR_OOM;
  }

  // Honor explicit custom_save_mask even when preset == TC2_TAPE_TIER_AUTO.
  if (req.custom_save_mask != 0u) {
    if (req.preset == TC2_TAPE_TIER_0_NONE) {
      return TC2_ERR_INVALID_ARG;
    }
    const uint32_t eff_tier =
        (req.preset == TC2_TAPE_TIER_AUTO)
            ? static_cast<uint32_t>(TC2_TAPE_TIER_2_COMPACT)
            : req.preset;
    BuiltCandidate cand = build_cand(
        eff_tier, req.custom_save_mask, req.custom_save_mask, eff_tier, eff_tier,
        0u, per_worker_budget, weight_slab_bytes, rec0_carry,
        safety_headroom, multi_states, g);
    if (!cand.ok) return TC2_ERR_OVERFLOW;
    *out_plan = cand.plan;
    return cand.plan.fits_budget ? TC2_OK : TC2_ERR_OOM;
  }

  // Explicit uniform preset.
  if (req.preset != TC2_TAPE_TIER_AUTO) {
    const uint32_t mask = extra_msa_preset_save_mask(
        req.arch_id, req.num_blocks, req.L, static_cast<uint32_t>(g.N_msa),
        g.opm_first, g.ta_y_cols, g.db_atomic, req.preset);
    BuiltCandidate cand = build_cand(
        req.preset, mask, mask, req.preset, req.preset,
        0u, per_worker_budget, weight_slab_bytes, rec0_carry,
        safety_headroom, multi_states, g);
    if (!cand.ok) return TC2_ERR_OVERFLOW;
    *out_plan = cand.plan;
    return cand.plan.fits_budget ? TC2_OK : TC2_ERR_OOM;
  }

  // TC2_TAPE_TIER_AUTO: empirically tuned ladder across PRO 6000 (sm_120a) & 700W H100 (sm_90a).
  // Preserve explicit legacy graded_high_preset overrides (e.g. W3-00 regression tests).
  const bool is_extra_auto =
      is_extra_msa_nb(req.num_blocks, static_cast<uint32_t>(g.N_msa), g.opm_first);
  if (req.graded_high_preset != 0u && req.graded_high_preset != TC2_TAPE_TIER_AUTO) {
    constexpr std::array<uint32_t, 3> kLegacyAutoOrder = {
        TC2_TAPE_TIER_4_FULL_SAVE,
        TC2_TAPE_TIER_3_BALANCED,
        TC2_TAPE_TIER_2_COMPACT,
    };
    for (uint32_t tier : kLegacyAutoOrder) {
      const uint32_t mask =
          is_extra_auto
              ? extra_msa_preset_save_mask(
                    req.arch_id, req.num_blocks, req.L, static_cast<uint32_t>(g.N_msa),
                    g.opm_first, g.ta_y_cols, g.db_atomic, tier)
              : preset_save_mask(tier);
      if (is_extra_auto &&
          mask != TC2_SAVE_MASK_TIER_4_FULL_SAVE &&
          mask != kSaveMaskT3TmOlse &&
          mask != kSaveMaskT2LiteOlse) {
        continue;
      }
      BuiltCandidate cand = build_cand(
          tier, mask, mask, tier, tier,
          0u, per_worker_budget, weight_slab_bytes, rec0_carry,
          safety_headroom, multi_states, g);
      if (!cand.ok) return TC2_ERR_OVERFLOW;
      if (cand.plan.fits_budget) {
        *out_plan = cand.plan;
        return TC2_OK;
      }
    }
    const uint32_t mixed_high_tier = req.graded_high_preset;
    const uint32_t raw_mixed_high_mask =
        is_extra_auto
            ? extra_msa_preset_save_mask(
                  req.arch_id, req.num_blocks, req.L, static_cast<uint32_t>(g.N_msa),
                  g.opm_first, g.ta_y_cols, g.db_atomic, mixed_high_tier)
            : preset_save_mask(mixed_high_tier);
    const bool mixed_mask_ok =
        !is_extra_auto ||
        raw_mixed_high_mask == TC2_SAVE_MASK_TIER_4_FULL_SAVE ||
        raw_mixed_high_mask == kSaveMaskT3TmOlse ||
        raw_mixed_high_mask == kSaveMaskT2LiteOlse ||
        raw_mixed_high_mask == TC2_SAVE_MASK_TIER_1_ENTRY;
    const uint32_t mixed_high_mask =
        mixed_mask_ok ? raw_mixed_high_mask : static_cast<uint32_t>(TC2_SAVE_MASK_TIER_4_FULL_SAVE);
    const uint32_t eff_mixed_high_tier =
        mixed_mask_ok ? mixed_high_tier : static_cast<uint32_t>(TC2_TAPE_TIER_4_FULL_SAVE);
    uint32_t lo = 1u;
    uint32_t hi = req.num_blocks > 1u ? req.num_blocks - 1u : 0u;
    bool found_mixed = false;
    BuiltCandidate best_mixed;
    while (lo <= hi) {
      const uint32_t mid = lo + (hi - lo) / 2u;
      BuiltCandidate cand = build_cand(
          TC2_TAPE_TIER_1_CKPT_ONLY,
          preset_save_mask(TC2_TAPE_TIER_1_CKPT_ONLY),
          mixed_high_mask,
          eff_mixed_high_tier, TC2_TAPE_TIER_1_CKPT_ONLY,
          mid, per_worker_budget, weight_slab_bytes, rec0_carry,
          safety_headroom, multi_states, g);
      if (!cand.ok) return TC2_ERR_OVERFLOW;
      if (cand.plan.fits_budget) {
        found_mixed = true;
        best_mixed = cand;
        if (mid == req.num_blocks - 1u) break;
        lo = mid + 1u;
      } else {
        if (mid == 1u) break;
        hi = mid - 1u;
      }
    }
    if (found_mixed) {
      *out_plan = best_mixed.plan;
      return TC2_OK;
    }
  } else {
    // Preferred zero-wasted-replay T3 variant per (arch, L):
    // - sm_90a: T3_TA beats T3_TM at L=200..208 (ta_s_pad=L < tm_l_pad=256: smaller & faster);
    //   T3_TM (upgraded to T3_TM+OLSE when W8 F1-only replay is active!) wins elsewhere unless
    //   TC2_TRUNK_SM90_PREFER_T3_TA=1 overrides for empirical comparison.
    // - sm_120a / sm_80+: W3B-2 makes TM fast, so T3_TA wins decisively at L>=320
    //   (-19.0ms @ 464, -42.9ms @ 624); T3_TM edges T3_TA by ~1ms at L<=256.
    const bool use_t3_ta =
        is_sm90_family(req.arch_id)
            ? (sm90_prefer_t3_ta_env() || (g.L >= 193u && g.L <= 224u))
            : (g.L >= 320u);
    const bool sm90_olse_active =
        is_sm90_family(req.arch_id) &&
        req.num_blocks == TC2_MAX_EVOFORMER_BLOCKS &&
        g.L > 256u && g.L <= 2048u &&
        sm90_ta_w8_on_env() && sm90_ta_olse_on_env();
    const bool sm8x_olse_active =
        !is_sm90_family(req.arch_id) &&
        req.num_blocks == TC2_MAX_EVOFORMER_BLOCKS &&
        g.ta_y_cols == 512u && g.db_atomic &&
        g.L >= 320u && g.L <= 1920u &&
        !bw_ta_legacy_env() && sm8x_ta_olse_on_env();
    const bool hybb_plus = (req.fp8_tape_mode == TC2_FP8_TAPE_MODE_HYBB_PLUS_MXFP8);
    const bool sm90_t2to_ok =
        hybb_plus && !is_extra_auto && is_sm90_family(req.arch_id) &&
        req.num_blocks == TC2_MAX_EVOFORMER_BLOCKS &&
        sm90_s1_nops_active(req.arch_id, req.num_blocks, static_cast<uint32_t>(g.L),
                            static_cast<uint32_t>(g.N_msa), g.opm_first) &&
        sm90_tm_persist_on_env() && resolved_t2z > 0u &&
        sm90_ta_w8_on_env() && sm90_ta_olse_on_env();
    // Under HybB+ on non-SM90A, ta_qkvg stays BF16 while tm_tri & tm_planes compress to 132 B/row,
    // so T3_TM (0xF7) beats T3_TA (0x13B) on uniform/T4-mixed capacity (PRO 6000 P=800: 46xT3_TM+2xT4).
    // When mixing above T2Z (0x3B), T3_TMO (0xFF) keeps TA O+LSE for zero wasted F2/F3 replay.
    const uint32_t best_t3_mask =
        is_extra_auto
            ? extra_msa_preset_save_mask(
                  req.arch_id, req.num_blocks, req.L, static_cast<uint32_t>(g.N_msa),
                  g.opm_first, g.ta_y_cols, g.db_atomic, TC2_TAPE_TIER_3_BALANCED)
            : ((hybb_plus && !is_sm90_family(req.arch_id))
                   ? kSaveMaskT3Tm
                   : (use_t3_ta ? kSaveMaskT3Ta
                                : (sm90_olse_active ? kSaveMaskT3TmOlse : kSaveMaskT3Tm)));
    const uint32_t t3_over_t2_mask =
        (hybb_plus && !is_extra_auto && !is_sm90_family(req.arch_id) && sm8x_olse_active)
            ? kSaveMaskT3TmOlse
            : best_t3_mask;
    const uint32_t best_t2_mask =
        is_extra_auto
            ? extra_msa_preset_save_mask(
                  req.arch_id, req.num_blocks, req.L, static_cast<uint32_t>(g.N_msa),
                  g.opm_first, g.ta_y_cols, g.db_atomic, TC2_TAPE_TIER_2_COMPACT)
            : ((sm90_olse_active || sm8x_olse_active) ? kSaveMaskT2LiteOlse : kSaveMaskT2Lite);
    const bool allow_t3 = !is_extra_auto || (best_t3_mask == kSaveMaskT3TmOlse);
    const bool allow_t2 = !is_extra_auto || (best_t2_mask == kSaveMaskT2LiteOlse);
    const uint32_t t4_mask = preset_save_mask(TC2_TAPE_TIER_4_FULL_SAVE);
    const uint32_t t1_mask = preset_save_mask(TC2_TAPE_TIER_1_CKPT_ONLY);

    // Empirical JAX BFC 0.75 * total_vram pool wall across Hopper / Blackwell / Ada / Ampere:
    // AF2/XLA non-tape, non-scratch working set scales with pair_bytes (~12.95 GiB at L=624 vs
    // ~10.06 GiB flat estimate), and exceeding JAX's default 0.75 * total_vram pool triggers
    // +44..+105 ms BFC allocator / D2D stalls or narrowing-subbatch retries (H100 L=464: 73.3 GiB
    // disp=85 ms -> 46.4 GiB disp=11.6 ms, -61.3 ms med / -95.5 ms fr / -245 ms p95; PRO 6000
    // L=624: 93.6 GiB disp=69.6 ms -> 59.6 GiB disp=5.9 ms, -9.9 ms & -34.0 GiB). Keep L=464 full
    // T4 on >88 GiB cards (PRO 6000 96 GiB: actual peak 71.73 GiB ~= 0.75x, disp=4.9 ms, 499.5 ms
    // vs 591.9 ms T3), while capping AUTO on <=88 GiB cards at L>=384 and >88..104 GiB at L>512.
    uint64_t auto_budget = per_worker_budget;
    uint64_t auto_headroom = safety_headroom;
    // W15-HF2: Also cap <=40 GiB cards (RTX 5090 32 GB) at L>=288 so L=300 (b=1) stays inside
    // JAX's 0.75x BFC pool instead of triggering subbatch narrowing & rejecting external tape.
    const bool apply_jax_pool_cap =
        (total_vram <= 40ULL * kGiB && g.L >= 288u) ||
        (total_vram <= 88ULL * kGiB && g.L >= 384u) ||
        (total_vram > 88ULL * kGiB && total_vram <= 104ULL * kGiB && g.L > 512u);
    if (apply_jax_pool_cap) {
      uint64_t xla_ws = 0;
      if (!CheckedOffset::checked_mul(112ULL, g.pair_bytes, &xla_ws)) {
        return TC2_ERR_OVERFLOW;
      }
      const uint64_t capped_ws = std::min<uint64_t>(free_per_worker / 4ULL, xla_ws);
      auto_headroom = std::max(auto_headroom, capped_ws);
      const uint64_t pool_cap = ((total_vram / 4ULL) * 3ULL) / workers;
      auto_budget = std::min(auto_budget, pool_cap);
    }

    auto run_auto_ladder = [&](uint64_t budget, uint64_t headroom) -> int {
      auto try_mixed = [&](uint32_t low_tier, uint32_t low_mask,
                           uint32_t high_tier, uint32_t high_mask,
                           BuiltCandidate* out_best, bool* out_ok) -> bool {
        *out_ok = false;
        if (req.num_blocks <= 1u) return true;
        uint32_t lo = 1u;
        uint32_t hi = req.num_blocks - 1u;
        while (lo <= hi) {
          const uint32_t mid = lo + (hi - lo) / 2u;
          BuiltCandidate cand = build_cand(
              low_tier, low_mask, high_mask,
              high_tier, low_tier, mid,
              budget, weight_slab_bytes, rec0_carry,
              headroom, multi_states, g);
          if (!cand.ok) return false;
          if (cand.plan.fits_budget) {
            *out_ok = true;
            *out_best = cand;
            if (mid == req.num_blocks - 1u) break;
            lo = mid + 1u;
          } else {
            if (mid == 1u) break;
            hi = mid - 1u;
          }
        }
        return true;
      };

      // 1) Uniform T4 (zero replay; budget-independent minimum scratch for FFI 1 TiB parity).
      {
        BuiltCandidate c = build_cand(
            TC2_TAPE_TIER_4_FULL_SAVE, t4_mask, t4_mask,
            TC2_TAPE_TIER_4_FULL_SAVE, TC2_TAPE_TIER_4_FULL_SAVE,
            0u, budget, weight_slab_bytes, rec0_carry,
            headroom, multi_states, g);
        if (!c.ok) return -1;
        if (c.plan.fits_budget) { *out_plan = c.plan; return 1; }
      }
      if (is_extra_auto) {
        // Extra-MSA AUTO strictly emits only masks accepted by aux_evo_engine.cpp:
        // {T4 (0x1ff), T3_TM_OLSE (0x0ff), T2Z (0x03b), T1 (0x0)}.
        if (allow_t3) {
          BuiltCandidate best; bool found = false;
          if (!try_mixed(TC2_TAPE_TIER_3_BALANCED, best_t3_mask,
                         TC2_TAPE_TIER_4_FULL_SAVE, t4_mask, &best, &found)) {
            return -1;
          }
          if (found) { *out_plan = best.plan; return 1; }
          BuiltCandidate c = build_cand(
              TC2_TAPE_TIER_3_BALANCED, best_t3_mask, best_t3_mask,
              TC2_TAPE_TIER_3_BALANCED, TC2_TAPE_TIER_3_BALANCED,
              0u, budget, weight_slab_bytes, rec0_carry,
              headroom, multi_states, g);
          if (!c.ok) return -1;
          if (c.plan.fits_budget) { *out_plan = c.plan; return 1; }
          if (allow_t2) {
            if (!try_mixed(TC2_TAPE_TIER_2_COMPACT, best_t2_mask,
                           TC2_TAPE_TIER_3_BALANCED, best_t3_mask, &best, &found)) {
              return -1;
            }
            if (found) { *out_plan = best.plan; return 1; }
          } else {
            if (!try_mixed(TC2_TAPE_TIER_1_CKPT_ONLY, t1_mask,
                           TC2_TAPE_TIER_3_BALANCED, best_t3_mask, &best, &found)) {
              return -1;
            }
            if (found) { *out_plan = best.plan; return 1; }
          }
        } else if (allow_t2) {
          BuiltCandidate best; bool found = false;
          if (!try_mixed(TC2_TAPE_TIER_2_COMPACT, best_t2_mask,
                         TC2_TAPE_TIER_4_FULL_SAVE, t4_mask, &best, &found)) {
            return -1;
          }
          if (found) { *out_plan = best.plan; return 1; }
        } else {
          BuiltCandidate best; bool found = false;
          if (!try_mixed(TC2_TAPE_TIER_1_CKPT_ONLY, t1_mask,
                         TC2_TAPE_TIER_4_FULL_SAVE, t4_mask, &best, &found)) {
            return -1;
          }
          if (found) { *out_plan = best.plan; return 1; }
        }
        if (allow_t2) {
          BuiltCandidate c = build_cand(
              TC2_TAPE_TIER_2_COMPACT, best_t2_mask, best_t2_mask,
              TC2_TAPE_TIER_2_COMPACT, TC2_TAPE_TIER_2_COMPACT,
              0u, budget, weight_slab_bytes, rec0_carry,
              headroom, multi_states, g);
          if (!c.ok) return -1;
          if (c.plan.fits_budget) { *out_plan = c.plan; return 1; }
          BuiltCandidate best; bool found = false;
          if (!try_mixed(TC2_TAPE_TIER_1_CKPT_ONLY, t1_mask,
                         TC2_TAPE_TIER_2_COMPACT, best_t2_mask, &best, &found)) {
            return -1;
          }
          if (found) { *out_plan = best.plan; return 1; }
        }
        return 0;
      }
      // 2) Mixed T4 over best T3 (beats T4-over-T2_LITE by +20.6ms at L=624 on PRO 6000).
      {
        BuiltCandidate best; bool found = false;
        if (!try_mixed(TC2_TAPE_TIER_3_BALANCED, best_t3_mask,
                       TC2_TAPE_TIER_4_FULL_SAVE, t4_mask, &best, &found)) {
          return -1;
        }
        if (found) { *out_plan = best.plan; return 1; }
      }
      // 3) Uniform best T3.
      {
        BuiltCandidate c = build_cand(
            TC2_TAPE_TIER_3_BALANCED, best_t3_mask, best_t3_mask,
            TC2_TAPE_TIER_3_BALANCED, TC2_TAPE_TIER_3_BALANCED,
            0u, budget, weight_slab_bytes, rec0_carry,
            headroom, multi_states, g);
        if (!c.ok) return -1;
        if (c.plan.fits_budget) { *out_plan = c.plan; return 1; }
      }
      // 4) On HybB+ Hopper S1_NOPS, insert T2TO (0x3F: keeps tm_tri, skips O(L^3) K2 replay!)
      //    strictly between T2Z (0x3B) and T3_TMO (0xFF).
      if (sm90_t2to_ok) {
        {
          BuiltCandidate best; bool found = false;
          if (!try_mixed(TC2_TAPE_TIER_2_COMPACT, kSaveMaskT2TriOlse,
                         TC2_TAPE_TIER_3_BALANCED, best_t3_mask, &best, &found)) {
            return -1;
          }
          if (found) { *out_plan = best.plan; return 1; }
        }
        {
          BuiltCandidate c = build_cand(
              TC2_TAPE_TIER_2_COMPACT, kSaveMaskT2TriOlse, kSaveMaskT2TriOlse,
              TC2_TAPE_TIER_2_COMPACT, TC2_TAPE_TIER_2_COMPACT,
              0u, budget, weight_slab_bytes, rec0_carry,
              headroom, multi_states, g);
          if (!c.ok) return -1;
          if (c.plan.fits_budget) { *out_plan = c.plan; return 1; }
        }
        {
          BuiltCandidate best; bool found = false;
          if (!try_mixed(TC2_TAPE_TIER_2_COMPACT, best_t2_mask,
                         TC2_TAPE_TIER_2_COMPACT, kSaveMaskT2TriOlse, &best, &found)) {
            return -1;
          }
          if (found) { *out_plan = best.plan; return 1; }
        }
      }
      // 4b) Mixed best T3 over best T2 (T2L+OLSE on Hopper W8 eliminates F2F3 replays!).
      {
        BuiltCandidate best; bool found = false;
        if (!try_mixed(TC2_TAPE_TIER_2_COMPACT, best_t2_mask,
                       TC2_TAPE_TIER_3_BALANCED, t3_over_t2_mask, &best, &found)) {
          return -1;
        }
        if (found) { *out_plan = best.plan; return 1; }
      }
      // 5) Uniform best T2.
      {
        BuiltCandidate c = build_cand(
            TC2_TAPE_TIER_2_COMPACT, best_t2_mask, best_t2_mask,
            TC2_TAPE_TIER_2_COMPACT, TC2_TAPE_TIER_2_COMPACT,
            0u, budget, weight_slab_bytes, rec0_carry,
            headroom, multi_states, g);
        if (!c.ok) return -1;
        if (c.plan.fits_budget) { *out_plan = c.plan; return 1; }
      }
      // 5b) Mixed best T2 (OLSE) over T2L (skips F2+F3 on all blocks that fit, e.g. RTX 5090 32 GiB).
      if (best_t2_mask != kSaveMaskT2Lite) {
        BuiltCandidate best; bool found = false;
        if (!try_mixed(TC2_TAPE_TIER_2_COMPACT, kSaveMaskT2Lite,
                       TC2_TAPE_TIER_2_COMPACT, best_t2_mask, &best, &found)) {
          return -1;
        }
        if (found) { *out_plan = best.plan; return 1; }
      }
      // 6) Mixed best T2 over T1 (plus T2L fallback if OLSE didn't fit!).
      {
        BuiltCandidate best; bool found = false;
        if (!try_mixed(TC2_TAPE_TIER_1_CKPT_ONLY, t1_mask,
                       TC2_TAPE_TIER_2_COMPACT, best_t2_mask, &best, &found)) {
          return -1;
        }
        if (found) { *out_plan = best.plan; return 1; }
      }
      if (best_t2_mask != kSaveMaskT2Lite) {
        BuiltCandidate c = build_cand(
            TC2_TAPE_TIER_2_COMPACT, kSaveMaskT2Lite, kSaveMaskT2Lite,
            TC2_TAPE_TIER_2_COMPACT, TC2_TAPE_TIER_2_COMPACT,
            0u, budget, weight_slab_bytes, rec0_carry,
            headroom, multi_states, g);
        if (!c.ok) return -1;
        if (c.plan.fits_budget) { *out_plan = c.plan; return 1; }
        BuiltCandidate best; bool found = false;
        if (!try_mixed(TC2_TAPE_TIER_1_CKPT_ONLY, t1_mask,
                       TC2_TAPE_TIER_2_COMPACT, kSaveMaskT2Lite, &best, &found)) {
          return -1;
        }
        if (found) { *out_plan = best.plan; return 1; }
      }
      return 0;
    };

    const int capped_res = run_auto_ladder(auto_budget, auto_headroom);
    if (capped_res < 0) return TC2_ERR_OVERFLOW;
    if (capped_res > 0) return TC2_OK;

    // Pure TIER_1_CKPT_ONLY fallback before retrying uncapped tiers: if T1 replay scratch
    // exceeds higher-tier savings (e.g. num_blocks=1 at large L), retry uncapped ladder
    // rather than declaring a spurious OOM.
    BuiltCandidate t1 = build_cand(
        TC2_TAPE_TIER_1_CKPT_ONLY, t1_mask, t1_mask,
        TC2_TAPE_TIER_1_CKPT_ONLY, TC2_TAPE_TIER_1_CKPT_ONLY,
        0u, per_worker_budget, weight_slab_bytes, rec0_carry,
        safety_headroom, multi_states, g);
    if (!t1.ok) return TC2_ERR_OVERFLOW;
    if (t1.plan.fits_budget) {
      *out_plan = t1.plan;
      return TC2_OK;
    }
    if (apply_jax_pool_cap &&
        (auto_budget < per_worker_budget || auto_headroom > safety_headroom)) {
      const int uncapped_res = run_auto_ladder(per_worker_budget, safety_headroom);
      if (uncapped_res < 0) return TC2_ERR_OVERFLOW;
      if (uncapped_res > 0) return TC2_OK;
    }
    *out_plan = t1.plan;
    return TC2_ERR_OOM;
  }

  // Pure TIER_1_CKPT_ONLY fallback.
  BuiltCandidate t1 = build_cand(
      TC2_TAPE_TIER_1_CKPT_ONLY,
      preset_save_mask(TC2_TAPE_TIER_1_CKPT_ONLY),
      preset_save_mask(TC2_TAPE_TIER_1_CKPT_ONLY),
      TC2_TAPE_TIER_1_CKPT_ONLY, TC2_TAPE_TIER_1_CKPT_ONLY,
      0u, per_worker_budget, weight_slab_bytes, rec0_carry,
      safety_headroom, multi_states, g);
  if (!t1.ok) return TC2_ERR_OVERFLOW;
  *out_plan = t1.plan;
  return t1.plan.fits_budget ? TC2_OK : TC2_ERR_OOM;
}

bool compute_ta_s_pad_u32(uint32_t arch_id, uint32_t L, uint32_t* out_ta_s_pad) noexcept {
  if (!out_ta_s_pad || L == 0u) return false;
  uint32_t ta_pad32 = 0u;
  if (is_sm90_family(arch_id)) {
    if (L <= 256u) {
      if (!checked_round_up_dim(L, 8u, &ta_pad32)) return false;
      if (ta_pad32 < 64u) ta_pad32 = 64u;
    } else {
      if (!checked_round_up_dim(L, 64u, &ta_pad32)) return false;
    }
  } else {
    if (!checked_round_up_dim(L, 8u, &ta_pad32)) return false;
    if (ta_pad32 < 64u) ta_pad32 = 64u;
  }
  *out_ta_s_pad = ta_pad32;
  return true;
}

bool compute_ta_elems_u64(
    uint32_t arch_id, uint32_t L, uint32_t ta_s_pad, uint64_t* out_elems) noexcept {
  if (!out_elems || L == 0u || ta_s_pad == 0u) return false;
  if (is_sm90_family(arch_id) && L > 256u) {
    return CheckedOffset::checked_mul(L, ta_s_pad, out_elems);
  }
  return CheckedOffset::checked_mul(ta_s_pad, ta_s_pad, out_elems);
}

bool sm90_s1_nops_active_for_plan(uint32_t arch_id, uint32_t num_blocks, uint32_t L) noexcept {
  return num_blocks == TC2_MAX_EVOFORMER_BLOCKS &&
         sm90_s1_nops_active(arch_id, num_blocks, L, 2u, 1u);
}

bool sm90_s1_nops_active_for_plan_ex(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa, uint8_t opm_first) noexcept {
  return sm90_s1_nops_active(arch_id, num_blocks, L, N_msa, opm_first);
}

bool compute_harness_extra_scratch_bytes_checked(
    uint32_t arch_id, uint32_t L, uint32_t N_msa, uint32_t mode, uint64_t* out_bytes) noexcept {
  if (!out_bytes || L == 0u) return false;
  // Phase 2A deep-MSA T0 plans (9 <= N_msa <= 512) already embed M + 2Z + F + D + pair_extra
  // directly inside DeepMsaT0Layout::total_scratch_bytes (zero M ping-pong double-counting).
  if (mode == 1u && N_msa >= kDeepMsaMinS) {
    if (!is_deep_msa_t0_shape(L, N_msa)) return false;
    *out_bytes = 0ULL;
    return true;
  }
  const bool sm90 = is_sm90_family(arch_id);
  const uint64_t n_msa_eff = (N_msa == 0u) ? 1ULL : static_cast<uint64_t>(N_msa);
  uint64_t t_elems = 0, pair_raw = 0, pair_b = 0, seam_raw = 0, seam_b = 0, extra = 0;
  if (!CheckedOffset::checked_mul(L, L, &t_elems) ||
      !CheckedOffset::checked_mul(t_elems, kPairCh * kBf16Bytes, &pair_raw) ||
      !CheckedOffset::checked_align_up(pair_raw, TC2_CACHE_ALIGN, &pair_b) ||
      !CheckedOffset::checked_mul(t_elems, 8ULL, &seam_raw) ||
      !CheckedOffset::checked_align_up(seam_raw, TC2_CACHE_ALIGN, &seam_b) ||
      !CheckedOffset::checked_mul(pair_b, 2ULL, &extra) ||
      !CheckedOffset::checked_add(extra, seam_b, &extra)) {
    return false;
  }
  // mode == 1 == TC2_MODE_FULL_EVO.
  if (mode == 1u) {
    uint64_t m_rows = 0, msa_raw = 0, msa_b = 0, msa2 = 0;
    if (!CheckedOffset::checked_mul(n_msa_eff, L, &m_rows) ||
        !CheckedOffset::checked_mul(m_rows, kMsaCh * kBf16Bytes, &msa_raw) ||
        !CheckedOffset::checked_align_up(msa_raw, TC2_CACHE_ALIGN, &msa_b) ||
        !CheckedOffset::checked_mul(msa_b, 2ULL, &msa2) ||
        !CheckedOffset::checked_add(extra, msa2, &extra)) {
      return false;
    }
    // Small-L large-S safety margin so shallow-MSA/OPM never exceed TIER_0 fwd scratch.
    if (L <= 256u && !CheckedOffset::checked_add(extra, 32ULL << 20, &extra)) {
      return false;
    }
  }
  // Extra pair buffer for SM90A FoldJet dropout wrapper (L < 128 or L > 256)
  // and FULL_EVO wrapper paths (L > 256), applying to BOTH PAIR_ONLY & FULL_EVO.
  if ((sm90 && (L < 128u || L > 256u)) || (mode == 1u && L > 256u)) {
    if (!CheckedOffset::checked_add(extra, pair_b, &extra)) {
      return false;
    }
  }
  // Reserve exact worst-case padding scratch inside adapter (Hopper L < 128 pads up to 128).
  uint32_t lp32 = 0u;
  const uint32_t pad_align = (sm90 && L <= 256u) ? 8u : 64u;
  if (!checked_round_up_dim(L, pad_align, &lp32)) return false;
  const uint64_t min_pad = (sm90 && L < 128u) ? 128ULL : 64ULL;
  const uint64_t lp = std::max<uint64_t>(min_pad, lp32);
  if (lp != static_cast<uint64_t>(L)) {
    uint64_t lp_t = 0, pad_pair_raw = 0, pad_pair_b = 0, pad3 = 0, pad_k_raw = 0, pad_k = 0, pad_m = 0;
    if (!CheckedOffset::checked_mul(lp, lp, &lp_t) ||
        !CheckedOffset::checked_mul(lp_t, kPairCh * kBf16Bytes, &pad_pair_raw) ||
        !CheckedOffset::checked_align_up(pad_pair_raw, TC2_CACHE_ALIGN, &pad_pair_b) ||
        !CheckedOffset::checked_mul(pad_pair_b, 3ULL, &pad3) ||
        !CheckedOffset::checked_mul(lp, kPairCh, &pad_k_raw) ||
        !CheckedOffset::checked_align_up(pad_k_raw, TC2_CACHE_ALIGN, &pad_k) ||
        !CheckedOffset::checked_align_up(lp, TC2_CACHE_ALIGN, &pad_m) ||
        !CheckedOffset::checked_add(extra, pad3, &extra) ||
        !CheckedOffset::checked_add(extra, pad_k, &extra) ||
        !CheckedOffset::checked_add(extra, pad_m, &extra)) {
      return false;
    }
  }
  *out_bytes = extra;
  return true;
}

Tc2Status verify_tape_plan_cpp(const Tc2TapePlan& plan, std::string* err_out) {
  if (plan.abi_version != TC2_TRUNK_ABI_VERSION) {
    if (err_out) *err_out = "abi_version mismatch";
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_supported_arch(plan.arch_id)) {
    if (err_out) *err_out = "unsupported arch_id";
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  if (plan.L == 0 || plan.N_msa == 0 || plan.N_msa > kDeepMsaMaxS || plan.num_blocks == 0 ||
      plan.num_blocks > TC2_MAX_EVOFORMER_BLOCKS ||
      plan.fp8_tape_mode > TC2_FP8_TAPE_MODE_HYBB_PLUS_MXFP8) {
    if (err_out) *err_out = "invalid plan dimensions or fp8_tape_mode";
    return TC2_ERR_INVALID_ARG;
  }
  if (plan.N_msa >= kDeepMsaMinS &&
      (plan.L > kDeepMsaMaxL || plan.preset_effective != TC2_TAPE_TIER_0_NONE)) {
    if (err_out) *err_out = "deep MSA plans require T0 forward-only and L <= 2048";
    return TC2_ERR_INVALID_ARG;
  }

  IntervalLivenessVerifier blocks_ver(TC2_CACHE_ALIGN);
  blocks_ver.reserve(plan.num_blocks);
  uint64_t required_peak_scratch = 0;

  // W15-HF2: Under auto TC2_TRUNK_T2Z, infer ONE consistent t2z_mode across ALL blocks so a
  // corrupted graded plan mixing mode 1 (z2 kept) and mode 2 (z2 dropped) is rejected cleanly.
  const uint32_t raw_t2z_mode = t2z_mode_env_raw();
  uint32_t eff_t2z_mode = (raw_t2z_mode == kT2zModeAuto) ? 1u : raw_t2z_mode;
  if (raw_t2z_mode == kT2zModeAuto) {
    bool saw_m1 = false;
    bool saw_m2 = false;
    for (uint32_t i = 0; i < plan.num_blocks; ++i) {
      const Tc2BlockTapeDesc& bi = plan.blocks[i];
      if (bi.tier_effective == TC2_TAPE_TIER_0_NONE || bi.save_mask != kSaveMaskT2LiteOlse) {
        continue;
      }
      const T2zFlags f2 = t2z_flags_for(
          plan.arch_id, plan.num_blocks, plan.L, plan.N_msa, bi.opm_first,
          bi.ta_y_cols, bi.db_atomic != 0u, bi.save_mask, 2u);
      if (!f2.drop_z3) continue;
      if (bi.z_bounds[2].bytes == 0ULL) {
        saw_m2 = true;
      } else {
        saw_m1 = true;
      }
    }
    if (saw_m1 && saw_m2) {
      if (err_out) *err_out = "inconsistent auto t2z_mode across blocks";
      return TC2_ERR_INVALID_ARG;
    }
    eff_t2z_mode = saw_m2 ? 2u : 1u;
  }

  for (uint32_t i = 0; i < plan.num_blocks; ++i) {
    const Tc2BlockTapeDesc& b = plan.blocks[i];
    if (b.block_index != i) {
      if (err_out) *err_out = "block_index out of order";
      return TC2_ERR_INVALID_ARG;
    }
    if ((b.save_mask & ~TC2_SAVE_MASK_ALL) != 0u ||
        b.tier_effective > TC2_TAPE_TIER_4_FULL_SAVE ||
        b.opm_first > 1u || b.db_atomic > 1u) {
      if (err_out) *err_out = "invalid block flags or save_mask";
      return TC2_ERR_INVALID_ARG;
    }

    const uint8_t ta_layout_mode = (b.ta_y_cols == 512u) ? 1u : ((b.ta_y_cols == 520u) ? 2u : 99u);
    if (ta_layout_mode == 99u) {
      if (err_out) *err_out = "invalid ta_y_cols";
      return TC2_ERR_INVALID_ARG;
    }
    if (is_sm90_family(plan.arch_id) && b.ta_y_cols != 512u) {
      if (err_out) *err_out = "SM90A requires ta_y_cols == 512";
      return TC2_ERR_INVALID_ARG;
    }
    const uint8_t db_mode = b.db_atomic ? 1u : 2u;

    ArchGeometry g{};
    if (!compute_arch_geometry(plan.arch_id, plan.L, plan.N_msa, plan.num_blocks, b.opm_first,
                               ta_layout_mode, db_mode, &g)) {
      if (err_out) *err_out = "geometry overflow";
      return TC2_ERR_OVERFLOW;
    }
    if (b.tm_l_pad != g.tm_l_pad || b.ta_s_pad != g.ta_s_pad) {
      if (err_out) *err_out = "padded dimension mismatch";
      return TC2_ERR_INVALID_ARG;
    }

    const bool active = (b.tier_effective != TC2_TAPE_TIER_0_NONE);
    if (plan.N_msa >= kDeepMsaMinS && active) {
      if (err_out) *err_out = "deep MSA block must be TIER_0_NONE";
      return TC2_ERR_INVALID_ARG;
    }
    if (!active && b.save_mask != TC2_SAVE_NONE) {
      if (err_out) *err_out = "TIER_0 block must have TC2_SAVE_NONE";
      return TC2_ERR_INVALID_ARG;
    }
    const bool has_zb = active && ((b.save_mask & TC2_SAVE_Z_BOUNDS) != 0u);
    const bool has_mt = active && ((b.save_mask & TC2_SAVE_M_TRACK) != 0u);
    const bool has_tri = active && ((b.save_mask & TC2_SAVE_TRIMUL_TRI) != 0u);
    const bool has_tpg = active && ((b.save_mask & TC2_SAVE_TM_PROJ_GATE) != 0u);
    const bool has_tpl = active && ((b.save_mask & TC2_SAVE_TM_PLANES) != 0u);
    const bool has_olse = active && ((b.save_mask & TC2_SAVE_TRIATTN_O_LSE) != 0u);
    const bool has_qkvg = active && ((b.save_mask & TC2_SAVE_TA_QKVG) != 0u);
    const bool has_pt = active && ((b.save_mask & TC2_SAVE_PT_1BIT) != 0u);
    const bool has_ln = active && ((b.save_mask & TC2_SAVE_LN_STATS) != 0u);

    const uint8_t exp_fmt_mask =
        compute_tape_fmt_mask(plan.fp8_tape_mode, b.tier_effective, b.save_mask);
    if (b.tape_fmt_mask != exp_fmt_mask) {
      if (err_out) *err_out = "tape_fmt_mask mismatch (violates HybB+ or BF16 law)";
      return TC2_ERR_INVALID_ARG;
    }

    const uint64_t z0_exp =
        ((b.tape_fmt_mask & TC2_TAPE_FMT_Z0) != 0u) ? g.pair_mxfp8_bytes : g.pair_bytes;
    const uint64_t zb_slot_exp =
        ((b.tape_fmt_mask & TC2_TAPE_FMT_Z_BOUNDS) != 0u) ? g.pair_mxfp8_bytes : g.pair_bytes;
    const uint64_t tm_tri_exp =
        ((b.tape_fmt_mask & TC2_TAPE_FMT_TM_TRI) != 0u) ? g.tm_tri_mxfp8_bytes : g.tm_tri_bytes;
    const uint64_t tm_planes_exp =
        ((b.tape_fmt_mask & TC2_TAPE_FMT_TM_PLANES) != 0u) ? g.tm_planes_mxfp8_bytes : g.tm_planes_bytes;
    const bool ta_o_mxfp8 = (b.tape_fmt_mask & TC2_TAPE_FMT_TA_O) != 0u;

    const T2zFlags t2z = active
        ? t2z_flags_for(plan.arch_id, plan.num_blocks, plan.L, plan.N_msa, b.opm_first,
                        b.ta_y_cols, b.db_atomic != 0u, b.save_mask, eff_t2z_mode)
        : T2zFlags{};
    // Enforce exact required sizes and alignments BEFORE interval overlap verification.
    if (!check_slice_exact(b.pair_in, active ? z0_exp : 0ULL, "pair_in", err_out) ||
        !check_slice_exact(b.msa_in, active ? g.msa_bytes : 0ULL, "msa_in", err_out)) {
      return TC2_ERR_INVALID_ARG;
    }
    for (int j = 0; j < 5; ++j) {
      const uint64_t slot_exp = (j == 0) ? z0_exp : zb_slot_exp;
      const uint64_t zb_exp =
          (has_zb && !((j == 1 && t2z.drop_z2) || (j == 2 && t2z.drop_z3))) ? slot_exp : 0ULL;
      const uint64_t ln_exp =
          (has_ln && !(j < 4 && t2z.strip_ln03)) ? g.ln_stat_bytes : 0ULL;
      if (!check_slice_exact(b.z_bounds[j], zb_exp, "z_bound", err_out) ||
          !check_slice_exact(b.ln_stats[j], ln_exp, "ln_stat", err_out)) {
        return TC2_ERR_INVALID_ARG;
      }
    }
    if (!check_slice_exact(b.msa_row_in, has_mt ? g.msa_bytes : 0ULL, "msa_row_in", err_out) ||
        !check_slice_exact(b.msa_col_in, has_mt ? g.msa_bytes : 0ULL, "msa_col_in", err_out) ||
        !check_slice_exact(b.msa_trans_in, has_mt ? g.msa_bytes : 0ULL, "msa_trans_in", err_out) ||
        !check_slice_exact(b.msa_trans_relu_1bit, has_mt ? g.msa_trans_1bit_bytes : 0ULL, "msa_trans_1bit", err_out) ||
        !check_slice_exact(b.opm_in, has_mt ? g.msa_bytes : 0ULL, "opm_in", err_out) ||
        !check_slice_exact(b.opm_left_proj, has_mt ? g.opm_proj_bytes : 0ULL, "opm_l", err_out) ||
        !check_slice_exact(b.opm_right_proj, has_mt ? g.opm_proj_bytes : 0ULL, "opm_r", err_out)) {
      return TC2_ERR_INVALID_ARG;
    }
    const uint64_t ta_o_exp =
        has_olse ? (t2z.unpad_ta ? (ta_o_mxfp8 ? g.ta_o_unpad_mxfp8_bytes : g.ta_o_unpad_bytes)
                                 : (ta_o_mxfp8 ? g.ta_o_mxfp8_bytes : g.ta_o_bytes))
                 : 0ULL;
    const uint64_t ta_lse_exp =
        has_olse ? (t2z.unpad_ta ? g.ta_lse_unpad_bytes : g.ta_lse_bytes) : 0ULL;
    for (int d = 0; d < 2; ++d) {
      if (!check_slice_exact(b.tm_tri[d], has_tri ? tm_tri_exp : 0ULL, "tm_tri", err_out) ||
          !check_slice_exact(b.tm_st_in[d], has_tri ? g.tm_st_bytes : 0ULL, "tm_st_in", err_out) ||
          !check_slice_exact(b.tm_st_out[d], has_tri ? g.tm_st_bytes : 0ULL, "tm_st_out", err_out) ||
          !check_slice_exact(b.tm_ps[d], has_tpg ? g.tm_ps_bytes : 0ULL, "tm_ps", err_out) ||
          !check_slice_exact(b.tm_gs[d], has_tpg ? g.tm_gs_bytes : 0ULL, "tm_gs", err_out) ||
          !check_slice_exact(b.tm_planes[d], has_tpl ? tm_planes_exp : 0ULL, "tm_planes", err_out) ||
          !check_slice_exact(b.ta_o[d], ta_o_exp, "ta_o", err_out) ||
          !check_slice_exact(b.ta_lse[d], ta_lse_exp, "ta_lse", err_out) ||
          !check_slice_exact(b.ta_st_in[d], has_olse ? g.ta_st_bytes : 0ULL, "ta_st_in", err_out) ||
          !check_slice_exact(b.ta_qkvg[d], has_qkvg ? g.ta_qkvg_tape_bytes : 0ULL, "ta_qkvg", err_out) ||
          !check_slice_exact(b.ta_bias[d], has_qkvg ? g.ta_bias_bytes : 0ULL, "ta_bias", err_out)) {
        return TC2_ERR_INVALID_ARG;
      }
    }
    if (!check_slice_exact(b.pt_relu_1bit, has_pt ? g.pt_1bit_bytes : 0ULL, "pt_1bit", err_out)) {
      return TC2_ERR_INVALID_ARG;
    }

    // Check alias vs distinct pre-OPM invariants.
    if (has_zb && b.opm_first != 0u) {
      if (b.pair_in.offset != b.z_bounds[0].offset || b.pair_in.bytes != b.z_bounds[0].bytes) {
        if (err_out) *err_out = "multimer pair_in must alias z_bounds[0]";
        return TC2_ERR_INVALID_ARG;
      }
    } else if (has_zb && b.opm_first == 0u) {
      if (b.pair_in.offset == b.z_bounds[0].offset) {
        if (err_out) *err_out = "monomer pair_in must be distinct from post-OPM z_bounds[0]";
        return TC2_ERR_INVALID_ARG;
      }
    }
    if (has_mt && (b.msa_in.offset != b.msa_row_in.offset || b.msa_in.bytes != b.msa_row_in.bytes)) {
      if (err_out) *err_out = "msa_in alias mismatch";
      return TC2_ERR_INVALID_ARG;
    }

    if (!blocks_ver.add(b.block_offset, b.block_bytes, "block")) {
      if (err_out) *err_out = "block offset overflow";
      return TC2_ERR_OVERFLOW;
    }
    uint64_t blk_end = 0;
    if (!CheckedOffset::checked_add(b.block_offset, b.block_bytes, &blk_end)) {
      return TC2_ERR_OVERFLOW;
    }

    IntervalLivenessVerifier iv(TC2_CACHE_ALIGN);
    const bool pair_aliased = (has_zb && b.opm_first != 0u);
    const bool ok =
        (pair_aliased ? true : iv.add_slice(b.pair_in, "pair_in")) &&
        (has_zb ? (iv.add_slice(b.z_bounds[0], "z0") && iv.add_slice(b.z_bounds[1], "z1") &&
                   iv.add_slice(b.z_bounds[2], "z2") && iv.add_slice(b.z_bounds[3], "z3") &&
                   iv.add_slice(b.z_bounds[4], "z4"))
                : true) &&
        (has_mt ? (iv.add_slice(b.msa_row_in, "msa_row") && iv.add_slice(b.msa_col_in, "msa_col") &&
                   iv.add_slice(b.msa_trans_in, "msa_trans") &&
                   iv.add_slice(b.msa_trans_relu_1bit, "msa_trans_1bit") &&
                   iv.add_slice(b.opm_in, "opm_in") && iv.add_slice(b.opm_left_proj, "opm_l") &&
                   iv.add_slice(b.opm_right_proj, "opm_r"))
                : iv.add_slice(b.msa_in, "msa_in")) &&
        iv.add_slice(b.tm_tri[0], "tm_tri0") && iv.add_slice(b.tm_tri[1], "tm_tri1") &&
        iv.add_slice(b.tm_st_in[0], "tm_stin0") && iv.add_slice(b.tm_st_in[1], "tm_stin1") &&
        iv.add_slice(b.tm_st_out[0], "tm_stout0") && iv.add_slice(b.tm_st_out[1], "tm_stout1") &&
        iv.add_slice(b.tm_ps[0], "tm_ps0") && iv.add_slice(b.tm_ps[1], "tm_ps1") &&
        iv.add_slice(b.tm_gs[0], "tm_gs0") && iv.add_slice(b.tm_gs[1], "tm_gs1") &&
        iv.add_slice(b.tm_planes[0], "tm_pl0") && iv.add_slice(b.tm_planes[1], "tm_pl1") &&
        iv.add_slice(b.ta_o[0], "ta_o0") && iv.add_slice(b.ta_o[1], "ta_o1") &&
        iv.add_slice(b.ta_lse[0], "ta_lse0") && iv.add_slice(b.ta_lse[1], "ta_lse1") &&
        iv.add_slice(b.ta_st_in[0], "ta_stin0") && iv.add_slice(b.ta_st_in[1], "ta_stin1") &&
        iv.add_slice(b.ta_qkvg[0], "ta_qkvg0") && iv.add_slice(b.ta_qkvg[1], "ta_qkvg1") &&
        iv.add_slice(b.ta_bias[0], "ta_bias0") && iv.add_slice(b.ta_bias[1], "ta_bias1") &&
        iv.add_slice(b.pt_relu_1bit, "pt_1bit") &&
        iv.add_slice(b.ln_stats[0], "ln0") && iv.add_slice(b.ln_stats[1], "ln1") &&
        iv.add_slice(b.ln_stats[2], "ln2") && iv.add_slice(b.ln_stats[3], "ln3") &&
        iv.add_slice(b.ln_stats[4], "ln4");
    if (!ok) {
      if (err_out) *err_out = "slice offset overflow";
      return TC2_ERR_OVERFLOW;
    }
    if (has_zb && has_mt && g.mr_pb_cache_bytes > 0ULL && g.mr_qkvg_cache_bytes > 0ULL) {
      uint64_t tail_end = b.block_offset;
      auto upd_max_end = [&](const Tc2TapeSlice& s) noexcept -> bool {
        if (s.bytes == 0ULL) return true;
        uint64_t e = 0ULL;
        if (!CheckedOffset::checked_add(s.offset, s.bytes, &e)) return false;
        if (e > tail_end) tail_end = e;
        return true;
      };
      bool tail_ok = upd_max_end(b.pair_in) && upd_max_end(b.msa_in);
      for (int i = 0; tail_ok && i < 5; ++i) tail_ok = upd_max_end(b.z_bounds[i]);
      tail_ok = tail_ok && upd_max_end(b.msa_row_in) && upd_max_end(b.msa_col_in) &&
                upd_max_end(b.msa_trans_in) && upd_max_end(b.msa_trans_relu_1bit) &&
                upd_max_end(b.opm_in) && upd_max_end(b.opm_left_proj) &&
                upd_max_end(b.opm_right_proj);
      for (int d = 0; tail_ok && d < 2; ++d) {
        tail_ok = upd_max_end(b.tm_tri[d]) && upd_max_end(b.tm_st_in[d]) &&
                  upd_max_end(b.tm_st_out[d]) && upd_max_end(b.tm_ps[d]) &&
                  upd_max_end(b.tm_gs[d]) && upd_max_end(b.tm_planes[d]) &&
                  upd_max_end(b.ta_o[d]) && upd_max_end(b.ta_lse[d]) &&
                  upd_max_end(b.ta_st_in[d]) && upd_max_end(b.ta_qkvg[d]) &&
                  upd_max_end(b.ta_bias[d]);
      }
      tail_ok = tail_ok && upd_max_end(b.pt_relu_1bit);
      for (int i = 0; tail_ok && i < 5; ++i) tail_ok = upd_max_end(b.ln_stats[i]);
      if (!tail_ok) {
        if (err_out) *err_out = "mr_cache tail offset overflow";
        return TC2_ERR_OVERFLOW;
      }
      uint64_t pb_off = 0, qkvg_off = 0, mr_end = 0;
      if (!CheckedOffset::checked_align_up(tail_end, TC2_CACHE_ALIGN, &pb_off) ||
          !CheckedOffset::checked_add(pb_off, g.mr_pb_cache_bytes, &qkvg_off) ||
          !CheckedOffset::checked_align_up(qkvg_off, TC2_CACHE_ALIGN, &qkvg_off) ||
          !CheckedOffset::checked_add(qkvg_off, g.mr_qkvg_cache_bytes, &mr_end) ||
          !iv.add(pb_off, g.mr_pb_cache_bytes, "mr_pb_cache") ||
          !iv.add(qkvg_off, g.mr_qkvg_cache_bytes, "mr_qkvg_cache")) {
        if (err_out) *err_out = "mr_cache offset overflow";
        return TC2_ERR_OVERFLOW;
      }
      if (mr_end != blk_end) {
        if (err_out) *err_out = "mr_cache tail does not match block end";
        return TC2_ERR_INVALID_ARG;
      }
    }
    const Tc2Status st = iv.verify(blk_end, err_out, b.block_offset);
    if (st != TC2_OK) {
      return st;
    }

    uint64_t blk_scratch = 0;
    if (!compute_block_peak_scratch_bytes(plan.arch_id, plan.num_blocks, b.tier_effective,
                                          b.save_mask, eff_t2z_mode, plan.fp8_tape_mode, g,
                                          &blk_scratch)) {
      return TC2_ERR_OVERFLOW;
    }
    required_peak_scratch = std::max(required_peak_scratch, blk_scratch);
  }

  if (plan.peak_scratch_bytes < required_peak_scratch) {
    if (err_out) *err_out = "peak_scratch_bytes below required capacity";
    return TC2_ERR_INVALID_ARG;
  }

  return blocks_ver.verify(plan.total_tape_bytes, err_out);
}

}  // namespace tc2::trunk

extern "C" {

TC2_EXPORT const char* tc2_trunk_status_str(Tc2Status status) {
  switch (status) {
    case TC2_OK:
      return "TC2_OK";
    case TC2_ERR_INVALID_ARG:
      return "TC2_ERR_INVALID_ARG";
    case TC2_ERR_UNSUPPORTED_ARCH:
      return "TC2_ERR_UNSUPPORTED_ARCH";
    case TC2_ERR_OOM:
      return "TC2_ERR_OOM";
    case TC2_ERR_OVERFLOW:
      return "TC2_ERR_OVERFLOW";
    case TC2_ERR_CAPTURE_UNSAFE:
      return "TC2_ERR_CAPTURE_UNSAFE";
    case TC2_ERR_CUDA:
      return "TC2_ERR_CUDA";
    default:
      return "TC2_ERR_UNKNOWN";
  }
}

TC2_EXPORT Tc2Status tc2_trunk_plan_tape(
    const Tc2TapePlanRequest* req,
    Tc2TapePlan* out_plan) {
  if (req == nullptr || out_plan == nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  return tc2::trunk::plan_trunk_tape_cpp(*req, out_plan);
}

TC2_EXPORT Tc2Status tc2_trunk_plan_tape_graded(
    const Tc2TapePlanRequest* req,
    uint32_t high_save_mask,
    Tc2TapePlan* out_plan) {
  if (req == nullptr || out_plan == nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  return tc2::trunk::plan_trunk_tape_graded_cpp(*req, high_save_mask, out_plan);
}

TC2_EXPORT Tc2Status tc2_trunk_verify_tape_plan(const Tc2TapePlan* plan) {
  if (plan == nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  return tc2::trunk::verify_tape_plan_cpp(*plan, nullptr);
}

}  // extern "C"
