/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 */
#ifndef TC2_TAPE_ABI_H_
#define TC2_TAPE_ABI_H_

#include <stdint.h>

#include "tc2_trunk_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Composable per-block saved-state bitmask (bytes/pair quoted for C_z=128). */
typedef enum Tc2SaveGroupMask {
  TC2_SAVE_NONE = 0u,
  TC2_SAVE_Z_BOUNDS = (1u << 0),       /* 5 boundary Z BF16 = 1280 B/pair. */
  TC2_SAVE_M_TRACK = (1u << 1),        /* Explicit MSA sublayer inputs + 1-bit trans mask + OPM L/R. */
  TC2_SAVE_TRIMUL_TRI = (1u << 2),     /* 2 * tri [L,L,128] BF16 = 512 B/pair. */
  TC2_SAVE_TRIATTN_O_LSE = (1u << 3),  /* 2 * (O BF16 + LSE F32) = 544 B/pair. */
  TC2_SAVE_PT_1BIT = (1u << 4),        /* 1-bit LSB uint32 packed ReLU mask = 64 B/pair. */
  TC2_SAVE_LN_STATS = (1u << 5),       /* 5 * FP32 (mean, rstd) pair LN stats = 40 B/pair. */
  TC2_SAVE_TM_PROJ_GATE = (1u << 6),   /* SM8x/120A ps, gs. SM90A family size depends on the TriMul path. */
  TC2_SAVE_TM_PLANES = (1u << 7),      /* 2 * planes[2,128,L,L] BF16 = 1024 B/pair. */
  TC2_SAVE_TA_QKVG = (1u << 8)         /* 2 * y[Q,K,V,G] + bias = 2064 B/pair (padded on SM90A). */
} Tc2SaveGroupMask;

#define TC2_SAVE_MASK_ALL \
  (TC2_SAVE_Z_BOUNDS | TC2_SAVE_M_TRACK | TC2_SAVE_TRIMUL_TRI | \
   TC2_SAVE_TRIATTN_O_LSE | TC2_SAVE_PT_1BIT | TC2_SAVE_LN_STATS | \
   TC2_SAVE_TM_PROJ_GATE | TC2_SAVE_TM_PLANES | TC2_SAVE_TA_QKVG)

#define TC2_SAVE_MASK_TIER_1_ENTRY 0u
#define TC2_SAVE_MASK_TIER_2_COMPACT \
  (TC2_SAVE_Z_BOUNDS | TC2_SAVE_M_TRACK | TC2_SAVE_TRIMUL_TRI | \
   TC2_SAVE_TRIATTN_O_LSE | TC2_SAVE_PT_1BIT | TC2_SAVE_LN_STATS)
#define TC2_SAVE_MASK_TIER_3_BALANCED \
  (TC2_SAVE_MASK_TIER_2_COMPACT | TC2_SAVE_TM_PLANES)
#define TC2_SAVE_MASK_TIER_4_FULL_SAVE \
  (TC2_SAVE_MASK_TIER_3_BALANCED | TC2_SAVE_TM_PROJ_GATE | TC2_SAVE_TA_QKVG)

typedef enum Tc2TapePreset {
  TC2_TAPE_TIER_0_NONE = 0,       /* Forward-only (rec0 / Mutate): zero backward tape. */
  TC2_TAPE_TIER_1_CKPT_ONLY = 1,  /* Block entry (Z_in, M_in) checkpoint only (up to L=1920). */
  TC2_TAPE_TIER_2_COMPACT = 2,    /* Always-first compact group (no TM_PROJ_GATE/PLANES/QKVG). */
  TC2_TAPE_TIER_3_BALANCED = 3,   /* Compact + TM_PLANES (~6.2 GiB @ L=200, ~33.3 GiB @ L=464). */
  TC2_TAPE_TIER_4_FULL_SAVE = 4,  /* Full save including TM_PROJ_GATE + TA_QKVG. */
  TC2_TAPE_TIER_AUTO = 5          /* Select highest fitting preset (or mixed k/48 grading). */
} Tc2TapePreset;

/* Opt-in compressed activation tape modes (immutable default 0 = exact lossless BF16). */
#define TC2_FP8_TAPE_MODE_BF16 0u
#define TC2_FP8_TAPE_MODE_HYBB_PLUS_MXFP8 1u

/* Per-block tape format bitflags (Tc2BlockTapeDesc::tape_fmt_mask).
 * Set bits indicate 256 B-aligned SoA split-plane MXFP8 UE8M0 storage:
 *   1 B/elem E4M3FN payload + 1 B per 32 elems UE8M0 scale
 *   (= 128 B data + 4 B scale = 132 B/row for C_z=128).
 * Strict HybB+ precision laws:
 *   - T1 (TIER_1_CKPT_ONLY) blocks ALWAYS keep tape_fmt_mask == 0 (Z0 stays 256 B BF16).
 *   - TA Q and TA K ALWAYS stay 256 B BF16 (ta_qkvg is never compressed). */
#define TC2_TAPE_FMT_Z0 (1u << 0)         /* pair_in (and z_bounds[0] when present). */
#define TC2_TAPE_FMT_Z_BOUNDS (1u << 1)   /* z_bounds[1..4] (present slots). */
#define TC2_TAPE_FMT_TA_O (1u << 2)       /* ta_o[0..1]. */
#define TC2_TAPE_FMT_TM_TRI (1u << 3)     /* tm_tri[0..1]. */
#define TC2_TAPE_FMT_TM_PLANES (1u << 4)  /* tm_planes[0..1]. */
#define TC2_TAPE_FMT_MASK_ALL \
  (TC2_TAPE_FMT_Z0 | TC2_TAPE_FMT_Z_BOUNDS | TC2_TAPE_FMT_TA_O | \
   TC2_TAPE_FMT_TM_TRI | TC2_TAPE_FMT_TM_PLANES)

/* MXFP8 UE8M0 SoA split-plane geometry constants for C_z=128 rows. */
#define TC2_MXFP8_GROUP_ELEMS 32u
#define TC2_MXFP8_ROW_DATA_BYTES 128u
#define TC2_MXFP8_ROW_SCALE_BYTES 4u
#define TC2_MXFP8_ROW_TOTAL_BYTES 132u

static inline uint64_t tc2_tape_align_up_256(uint64_t n) {
  return (n + (uint64_t)(TC2_CACHE_ALIGN - 1u)) & ~((uint64_t)(TC2_CACHE_ALIGN - 1u));
}

static inline uint64_t tc2_mxfp8_plane_data_bytes(uint64_t n_rows) {
  return n_rows * (uint64_t)TC2_MXFP8_ROW_DATA_BYTES;
}

static inline uint64_t tc2_mxfp8_plane_scale_offset(uint64_t n_rows) {
  return tc2_tape_align_up_256(tc2_mxfp8_plane_data_bytes(n_rows));
}

static inline uint64_t tc2_mxfp8_plane_scale_bytes(uint64_t n_rows) {
  return n_rows * (uint64_t)TC2_MXFP8_ROW_SCALE_BYTES;
}

static inline uint64_t tc2_mxfp8_plane_total_bytes(uint64_t n_rows) {
  const uint64_t soff = tc2_mxfp8_plane_scale_offset(n_rows);
  return tc2_tape_align_up_256(soff + tc2_mxfp8_plane_scale_bytes(n_rows));
}

static inline uint64_t tc2_mxfp8_elems_scale_offset(uint64_t n_elems) {
  return tc2_tape_align_up_256(n_elems);
}

static inline uint64_t tc2_mxfp8_elems_scale_bytes(uint64_t n_elems) {
  return (n_elems == 0u) ? 0u : (1u + (n_elems - 1u) / (uint64_t)TC2_MXFP8_GROUP_ELEMS);
}

static inline uint64_t tc2_mxfp8_elems_total_bytes(uint64_t n_elems) {
  const uint64_t soff = tc2_mxfp8_elems_scale_offset(n_elems);
  return tc2_tape_align_up_256(soff + tc2_mxfp8_elems_scale_bytes(n_elems));
}

typedef struct Tc2TapeSlice {
  uint64_t offset;  /* 256-byte aligned byte offset from tape base pointer. */
  uint64_t bytes;   /* Zero when tensor is not saved in this block. */
} Tc2TapeSlice;

/* Exact per-block tape layout for both pair and MSA intermediates.
 * Arch-specific sizing: SM80/86/89/120A uses tm_ps/tm_gs and L%8 TriAttn;
 * SM90A uses xn for legacy/v6, g_out and y_proj for C4, or neither for compact S1.
 * Its TriAttn S_pad is max(64, round_up(L, 8))
 * for L<=256 (compact Lp^2 layout) or round_up(L, 64) for L>256 (L*S_pad layout).
 */
typedef struct Tc2BlockTapeDesc {
  uint64_t block_offset;
  uint64_t block_bytes;
  uint32_t block_index;
  uint32_t save_mask;       /* Tc2SaveGroupMask saved for this block. */
  uint32_t tm_l_pad;        /* Padded length used for TriMul tensors. */
  uint32_t ta_s_pad;        /* Padded sequence dim used for TriAttn tensors (SM90A: %8<=256, %64>256). */
  uint32_t tier_effective;  /* Tc2TapePreset assigned to this block. */
  uint32_t ta_y_cols;       /* 512 by default, 520 for explicit unfused SM80/86/89/120A. */
  uint8_t opm_first;        /* 1 = multimer (pair_in aliases z_bounds[0]), 0 = monomer (distinct). */
  uint8_t db_atomic;        /* SM80/86/89/120A default to atomic db_f32 (1). SM90A family always uses 0. */
  uint8_t tape_fmt_mask;    /* TC2_TAPE_FMT_* bitflags (0 = exact BF16). */
  uint8_t reserved[5];

  /* Entry checkpoint (present for TIER_1 and above; aliases z_bounds[0] iff opm_first==1). */
  Tc2TapeSlice pair_in;
  Tc2TapeSlice msa_in;

  /* TC2_SAVE_Z_BOUNDS: [pre_tm_out, post_tm_out, post_tm_in, post_ta_start, post_ta_end]. */
  Tc2TapeSlice z_bounds[5];

  /* TC2_SAVE_M_TRACK: explicitly enumerated MSA sublayer inputs + 1-bit trans mask + OPM L/R. */
  Tc2TapeSlice msa_row_in;
  Tc2TapeSlice msa_col_in;
  Tc2TapeSlice msa_trans_in;
  Tc2TapeSlice msa_trans_relu_1bit;
  Tc2TapeSlice opm_in;
  Tc2TapeSlice opm_left_proj;
  Tc2TapeSlice opm_right_proj;

  /* TriMul saved tensors: index 0 = outgoing, index 1 = incoming (sized on tm_l_pad^2). */
  Tc2TapeSlice tm_tri[2];       /* TC2_SAVE_TRIMUL_TRI */
  Tc2TapeSlice tm_st_in[2];     /* TC2_SAVE_TRIMUL_TRI (SM80-family F32 (mean,rstd), 0 on SM90A) */
  Tc2TapeSlice tm_st_out[2];    /* TC2_SAVE_TRIMUL_TRI (SM80-family F32 (mean,rstd), 0 on SM90A) */
  Tc2TapeSlice tm_ps[2];        /* TC2_SAVE_TM_PROJ_GATE (SM8x/120A ps, SM90A xn or C4 g_out, empty for compact S1) */
  Tc2TapeSlice tm_gs[2];        /* TC2_SAVE_TM_PROJ_GATE (SM8x/120A gs, SM90A C4 y_proj only) */
  Tc2TapeSlice tm_planes[2];    /* TC2_SAVE_TM_PLANES */

  /* TriAttn saved tensors: index 0 = starting, index 1 = ending (sized on ta_T_y). */
  Tc2TapeSlice ta_o[2];         /* TC2_SAVE_TRIATTN_O_LSE */
  Tc2TapeSlice ta_lse[2];       /* TC2_SAVE_TRIATTN_O_LSE */
  Tc2TapeSlice ta_st_in[2];     /* TC2_SAVE_TRIATTN_O_LSE (SM80-family F32 stats, 0 on SM90A) */
  Tc2TapeSlice ta_qkvg[2];      /* TC2_SAVE_TA_QKVG (512 or 520 BF16 cols per ta_y_cols) */
  Tc2TapeSlice ta_bias[2];      /* TC2_SAVE_TA_QKVG */

  /* TC2_SAVE_PT_1BIT: 1-bit LSB uint32 packed ReLU mask (64 B/pair for C_z=128). */
  Tc2TapeSlice pt_relu_1bit;

  /* TC2_SAVE_LN_STATS: [tm_out_in, tm_in_in, ta_start_in, ta_end_in, pt_in], 8 B/pair each. */
  Tc2TapeSlice ln_stats[5];
} Tc2BlockTapeDesc;

typedef struct Tc2TapePlan {
  uint32_t abi_version;
  uint32_t arch_id;
  uint32_t L;
  uint32_t N_msa;
  uint32_t num_blocks;
  uint32_t preset_requested;
  uint32_t preset_effective;
  uint32_t full_tier_blocks;       /* For mixed k/48 grading: blocks at higher tier. */
  uint64_t total_tape_bytes;
  uint64_t peak_scratch_bytes;     /* Max single-block transient backward scratch. */
  uint64_t cublas_ws_bytes;        /* TC2_CUBLAS_WS_BYTES (32 MiB) capture workspace. */
  uint64_t weight_slab_bytes;      /* Resident packed slab bytes per model * num_resident_models. */
  uint64_t rec0_carry_bytes;       /* Recycled state buffers kept live during rec1. */
  uint64_t safety_headroom_bytes;  /* max(2 GiB, 10% of free VRAM). */
  uint64_t estimated_total_vram_bytes;
  uint64_t plan_hash_u64;          /* Deterministic XLA compile-cache identity hash. */
  uint8_t fits_budget;             /* 1 if estimated_total_vram_bytes <= budget, else 0. */
  uint8_t fp8_tape_mode;           /* TC2_FP8_TAPE_MODE_* (0 = exact BF16). */
  uint8_t reserved[6];
  Tc2BlockTapeDesc blocks[TC2_MAX_EVOFORMER_BLOCKS];
} Tc2TapePlan;

/* Compile-time planner inputs passed from Python/C++ before JIT compilation. */
typedef struct Tc2TapePlanRequest {
  uint32_t arch_id;
  uint32_t L;
  uint32_t N_msa;
  uint32_t num_blocks;
  uint32_t preset;               /* Tc2TapePreset */
  uint32_t custom_save_mask;     /* Optional explicit Tc2SaveGroupMask; 0 uses preset mask. */
  uint32_t graded_full_blocks;   /* Optional k in k/48 mixed grading (0 = automatic). */
  uint32_t graded_high_preset;   /* Preset for the k high-tier blocks (0 = auto). */
  uint64_t total_vram_bytes;
  uint64_t free_vram_bytes;
  uint32_t workers_per_gpu;
  uint32_t num_resident_models;
  uint32_t multi_state_count;
  uint8_t opm_first;             /* 1 = multimer (OPM first), 0 = monomer (OPM after MSA). */
  uint8_t ta_layout_mode;        /* 0 = default 512, 1 = 512, 2 = 520. SM90A family always uses 512. */
  uint8_t ta_db_atomic_mode;     /* 0 = default atomic, 1 = atomic, 2 = dbp. SM90A family ignores this mode. */
  uint8_t fp8_tape_mode;         /* 0 = BF16 exact default, 1 = HybB+ MXFP8 UE8M0 (132 B/row). */
  uint64_t reserved_jax_bytes;
} Tc2TapePlanRequest;

TC2_EXPORT Tc2Status tc2_trunk_plan_tape(
    const Tc2TapePlanRequest* req,
    Tc2TapePlan* out_plan);

/* Verify zero overlapping live slices in a computed plan (CPU self-check helper). */
TC2_EXPORT Tc2Status tc2_trunk_verify_tape_plan(const Tc2TapePlan* plan);

#ifdef __cplusplus
static_assert(sizeof(Tc2TapeSlice) == 16, "Tc2TapeSlice ABI size mismatch");
static_assert(sizeof(Tc2TapePlanRequest) == 72, "Tc2TapePlanRequest ABI size mismatch");
#else
_Static_assert(sizeof(Tc2TapeSlice) == 16, "Tc2TapeSlice ABI size mismatch");
_Static_assert(sizeof(Tc2TapePlanRequest) == 72, "Tc2TapePlanRequest ABI size mismatch");
#endif

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* TC2_TAPE_ABI_H_ */
