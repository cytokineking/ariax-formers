/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 */
#ifndef TC2_STRUCTURE_MODULE_HPP_
#define TC2_STRUCTURE_MODULE_HPP_

#include <stdint.h>

#include "../abi/tc2_arch_ops.h"
#include "../abi/tc2_trunk_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* AF2-Multimer StructureModule architectural constants. */
#define TC2_SM_C_S 384u
#define TC2_SM_C_Z 128u
#define TC2_SM_H 12u
#define TC2_SM_N_C 16u
#define TC2_SM_N_Q_PTS 4u
#define TC2_SM_N_V_PTS 8u
#define TC2_SM_MAX_LAYERS 8u
#define TC2_SM_N_TRANS 3u
#define TC2_SM_SC_C 128u
#define TC2_SM_SC_RESBLOCKS 2u
#define TC2_SM_SC_ANGLES 14u /* [7, 2] */

/* Packed IPA projection & readout widths. */
#define TC2_SM_S_DIM (TC2_SM_H * TC2_SM_N_C)            /* 192 */
#define TC2_SM_PQK_DIM (TC2_SM_H * 3u * TC2_SM_N_Q_PTS) /* 144 */
#define TC2_SM_PV_DIM (TC2_SM_H * 3u * TC2_SM_N_V_PTS)  /* 288 */
#define TC2_SM_N_QKV_ALL (3u * TC2_SM_S_DIM + 2u * TC2_SM_PQK_DIM + TC2_SM_PV_DIM) /* 1152 */
#define TC2_SM_C_OUT_IPA (TC2_SM_S_DIM + 4u * TC2_SM_H * TC2_SM_N_V_PTS + TC2_SM_H * TC2_SM_C_Z) /* 2112 */

#define TC2_SM_WEIGHT_SLAB_MAGIC 0x544332534D57534CULL /* "TC2SMWSL" */
#define TC2_SM_WEIGHT_SLAB_VERSION 1u
#define TC2_SM_SLAB_ALIGN 256u

typedef enum Tc2SmWeightFlags {
  TC2_SM_WFLAG_FP32_PACKED = (1u << 0),
  TC2_SM_WFLAG_QKV_PACKED = (1u << 1),
  TC2_SM_WFLAG_HAIKU_IN_OUT = (1u << 2)
} Tc2SmWeightFlags;

/* Immutable 256B-aligned weight slab header placed at offset 0. */
typedef struct Tc2SmWeightSlabHeader {
  uint64_t magic;
  uint32_t version;
  uint32_t flags;
  uint64_t total_bytes;
  uint32_t c_s;
  uint32_t c_z;
  uint32_t num_head;
  uint32_t reserved;
} Tc2SmWeightSlabHeader;

/* Deterministic 256B-aligned byte offsets inside the FP32 SM weight slab. */
typedef struct Tc2SmWeightOffsets {
  uint64_t single_ln_scale;      /* [384] f32 */
  uint64_t single_ln_offset;     /* [384] f32 */
  uint64_t init_proj_w;          /* [384, 384] f32 */
  uint64_t init_proj_b;          /* [384] f32 */
  uint64_t pair_ln_scale;        /* [128] f32 */
  uint64_t pair_ln_offset;       /* [128] f32 */
  uint64_t attn2d_w;             /* [128, 12] f32 */
  uint64_t attn2d_b;             /* [12] f32 */
  uint64_t raw_point_weights;    /* [12] f32 */
  uint64_t qkv_all_w;            /* [384, 1152] f32: [qs(192), ks(192), vs(192), qp(144), kp(144), vp(288)] */
  uint64_t qkv_all_b;            /* [1152] f32 (0 for scalar cols 0..575) */
  uint64_t out_proj_w;           /* [2112, 384] f32 */
  uint64_t out_proj_b;           /* [384] f32 */
  uint64_t attn_ln_scale;        /* [384] f32 */
  uint64_t attn_ln_offset;       /* [384] f32 */
  uint64_t trans_w[3];           /* [384, 384] f32 each */
  uint64_t trans_b[3];           /* [384] f32 each */
  uint64_t trans_ln_scale;       /* [384] f32 */
  uint64_t trans_ln_offset;      /* [384] f32 */
  uint64_t quat_w;               /* [384, 6] f32 */
  uint64_t quat_b;               /* [6] f32 */
  uint64_t sc_in0_w;             /* [384, 128] f32 */
  uint64_t sc_in0_b;             /* [128] f32 */
  uint64_t sc_in1_w;             /* [384, 128] f32 */
  uint64_t sc_in1_b;             /* [128] f32 */
  uint64_t sc_r1a_w;             /* [128, 128] f32 */
  uint64_t sc_r1a_b;             /* [128] f32 */
  uint64_t sc_r1b_w;             /* [128, 128] f32 */
  uint64_t sc_r1b_b;             /* [128] f32 */
  uint64_t sc_r2a_w;             /* [128, 128] f32 */
  uint64_t sc_r2a_b;             /* [128] f32 */
  uint64_t sc_r2b_w;             /* [128, 128] f32 */
  uint64_t sc_r2b_b;             /* [128] f32 */
  uint64_t sc_ang_w;             /* [128, 14] f32 */
  uint64_t sc_ang_b;             /* [14] f32 */
  uint64_t total_bytes;
} Tc2SmWeightOffsets;

/* Device pointers to raw Haiku FP32 parameter arrays (exact [in, out] order). */
typedef struct Tc2SmRawParams {
  const float* single_ln_scale;
  const float* single_ln_offset;
  const float* init_proj_w;
  const float* init_proj_b;
  const float* pair_ln_scale;
  const float* pair_ln_offset;
  const float* attn2d_w;
  const float* attn2d_b;
  const float* raw_point_weights;
  const float* q_scalar_w;       /* [384, 12, 16] */
  const float* k_scalar_w;       /* [384, 12, 16] */
  const float* v_scalar_w;       /* [384, 12, 16] */
  const float* q_point_w;        /* [384, 12, 12] */
  const float* q_point_b;        /* [12, 12] */
  const float* k_point_w;        /* [384, 12, 12] */
  const float* k_point_b;        /* [12, 12] */
  const float* v_point_w;        /* [384, 12, 24] */
  const float* v_point_b;        /* [12, 24] */
  const float* out_proj_w;       /* [2112, 384] */
  const float* out_proj_b;       /* [384] */
  const float* attn_ln_scale;
  const float* attn_ln_offset;
  const float* trans_w[3];
  const float* trans_b[3];
  const float* trans_ln_scale;
  const float* trans_ln_offset;
  const float* quat_w;           /* [384, 6] */
  const float* quat_b;           /* [6] */
  const float* sc_in0_w;         /* [384, 128] */
  const float* sc_in0_b;         /* [128] */
  const float* sc_in1_w;         /* [384, 128] */
  const float* sc_in1_b;         /* [128] */
  const float* sc_r1a_w;         /* [128, 128] */
  const float* sc_r1a_b;         /* [128] */
  const float* sc_r1b_w;         /* [128, 128] */
  const float* sc_r1b_b;         /* [128] */
  const float* sc_r2a_w;         /* [128, 128] */
  const float* sc_r2a_b;         /* [128] */
  const float* sc_r2b_w;         /* [128, 128] */
  const float* sc_r2b_b;         /* [128] */
  const float* sc_ang_w;         /* [128, 14] */
  const float* sc_ang_b;         /* [14] */
} Tc2SmRawParams;

/* Caller-supplied SM run configuration. */
typedef struct Tc2SmDims {
  uint32_t L;
  uint32_t num_layers;           /* 1..TC2_SM_MAX_LAYERS (8 for AF2-Multimer). */
  uint32_t c_s;                  /* Must be 384. */
  uint32_t c_z;                  /* Must be 128. */
  uint32_t num_head;             /* Must be 12. */
  uint8_t use_dropout;           /* 1 = consume keep_sm_u8[num_layers, 2, L, 384] & sm_kr_f32. */
  uint8_t stop_rot_gradient;     /* 0 = match folding_multimer.py:695; 1 = stop rot grad across iters. */
  uint8_t rec0_bb_only;          /* 1 = exact rigid-group-0 N/CA/C/CB output (skip sidechain MLP). */
  uint8_t save_for_bwd;          /* 1 = populate ctx->tape_base for subsequent backward pass. */
  uint8_t use_bf16_pair_cache;   /* 1 = BF16 act_2d cache for res_2d only (all geometry stays FP32!). */
  uint8_t use_tf32_gemm;         /* 0 = exact IEEE FP32 cuBLAS GEMMs; 1 = TF32 Tensor Cores for projections. */
  uint8_t has_scalar_bias;       /* 1 = monomer scalar Q/K/V biases packed in qkv_all_b[0..575]. */
  uint8_t reserved;
  float eps;                     /* LayerNorm epsilon (1e-5f). */
  float position_scale;          /* 20.0f for AF2-Multimer. */
} Tc2SmDims;

typedef struct Tc2SmSizes {
  uint64_t weight_slab_bytes;
  uint64_t tape_bytes;
  uint64_t scratch_bytes;
  uint64_t cublas_ws_bytes;
} Tc2SmSizes;

typedef struct Tc2SmWeightSlabDesc {
  uint64_t slab_bytes;
  uint32_t expected_magic;       /* Set to 0 or TC2_SM_WEIGHT_SLAB_VERSION to check host-supplied flags. */
  uint32_t flags;                /* Must include FP32_PACKED | QKV_PACKED | HAIKU_IN_OUT. */
} Tc2SmWeightSlabDesc;

typedef struct Tc2SmFwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2SmDims* dims;
  const Tc2MaskViews* masks;     /* masks->seq_mask_u8 required; masks->L MUST equal dims->L. */
  const Tc2SmWeightSlabDesc* weight_desc;
  const int32_t* aatype_i32;     /* [L] int32 residue types (0..20). */
  const float* single_in;        /* [L, 384] f32. */
  const float* pair_in;          /* [L, L, 128] f32. */
  const float* init_rigid_in;    /* Optional [L, 3, 4] f32 (nullptr -> identity rigid). */
  const uint8_t* keep_sm_u8;     /* [num_layers, 2, L, 384] u8 (required iff use_dropout==1). */
  const float* sm_kr_f32;        /* Device scalar keep rate (0.9f; required iff use_dropout==1). */
  float* traj_out;               /* [num_layers, L, 3, 4] f32 (optional if nullptr). */
  float* final_atom14_out;       /* [L, 14, 3] f32 (required). */
  float* final_atom37_out;       /* [L, 37, 3] f32 (required). */
  float* angles_out;             /* [L, 7, 2] f32 (optional if nullptr; zeroed if rec0_bb_only). */
  float* act_out;                /* [L, 384] f32 (required). */
} Tc2SmFwdArgs;

typedef struct Tc2SmBwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2SmDims* dims;
  const Tc2MaskViews* masks;     /* masks->seq_mask_u8 required; masks->L MUST equal dims->L. */
  const Tc2SmWeightSlabDesc* weight_desc;
  const int32_t* aatype_i32;     /* [L] int32. */
  const float* single_in;        /* [L, 384] f32. */
  const float* pair_in;          /* [L, L, 128] f32. */
  const float* init_rigid_in;    /* Optional [L, 3, 4] f32. */
  const uint8_t* keep_sm_u8;     /* [num_layers, 2, L, 384] u8 (required iff use_dropout==1). */
  const float* sm_kr_f32;        /* Device scalar keep rate (required iff use_dropout==1). */
  const float* d_traj_in;        /* Optional [num_layers, L, 3, 4] f32 (nullptr -> zero). */
  const float* d_final_atom14_in;/* Optional [L, 14, 3] f32 (nullptr -> zero). */
  const float* d_final_atom37_in;/* Optional [L, 37, 3] f32 (nullptr -> zero). */
  const float* d_angles_in;      /* Optional [L, 7, 2] f32 (nullptr -> zero). */
  const float* d_act_in;         /* Optional [L, 384] f32 (nullptr -> zero). */
  float* d_single_out;           /* [L, 384] f32 (required). */
  float* d_pair_out;             /* [L, L, 128] f32 (required). */
  float* d_init_act_out;         /* Optional [L, 384] f32 (grad w.r.t. act entering iter 0). */
} Tc2SmBwdArgs;

/* Standalone 1-layer IPA args (for direct unit testing & profiling vs JAX IPA). */
typedef struct Tc2SmIpaFwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2SmDims* dims;
  const Tc2MaskViews* masks;
  const Tc2SmWeightSlabDesc* weight_desc;
  const float* act_in;           /* [L, 384] f32 */
  const float* pair_act_in;      /* [L, L, 128] f32 (already pair_layer_norm'd) */
  const float* bias_2d_in;       /* [L, L, 12] f32 */
  const float* rot_in;           /* [L, 9] f32 row-major 3x3 */
  const float* trans_in;         /* [L, 3] f32 */
  float* out;                    /* [L, 384] f32 */
} Tc2SmIpaFwdArgs;

typedef struct Tc2SmIpaBwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2SmDims* dims;
  const Tc2MaskViews* masks;
  const Tc2SmWeightSlabDesc* weight_desc;
  const float* act_in;           /* [L, 384] f32 */
  const float* pair_act_in;      /* [L, L, 128] f32 */
  const float* bias_2d_in;       /* [L, L, 12] f32 */
  const float* rot_in;           /* [L, 9] f32 */
  const float* trans_in;         /* [L, 3] f32 */
  const float* d_out_in;         /* [L, 384] f32 */
  float* d_act_out;              /* [L, 384] f32 */
  float* d_pair_act_out;         /* [L, L, 128] f32 */
  float* d_bias_2d_out;          /* [L, L, 12] f32 */
  float* d_rot_out;              /* [L, 9] f32 */
  float* d_trans_out;            /* [L, 3] f32 */
  float* d_raw_point_weights_out;/* Optional [12] f32 (nullptr -> skip). */
} Tc2SmIpaBwdArgs;

TC2_EXPORT Tc2Status tc2_trunk_sm_get_weight_offsets(Tc2SmWeightOffsets* out);
TC2_EXPORT Tc2Status tc2_trunk_sm_query_sizes(const Tc2SmDims* dims, Tc2SmSizes* out_sizes);
TC2_EXPORT Tc2Status tc2_trunk_sm_validate_fwd_args(const Tc2SmFwdArgs* args);
TC2_EXPORT Tc2Status tc2_trunk_sm_validate_bwd_args(const Tc2SmBwdArgs* args);
TC2_EXPORT Tc2Status tc2_trunk_sm_warmup(int dev);
TC2_EXPORT Tc2Status tc2_trunk_sm_pack_weights(
    const Tc2ExecContext* ctx,
    const Tc2SmRawParams* raw,
    void* out_slab,
    uint64_t out_slab_bytes);
TC2_EXPORT Tc2Status tc2_trunk_sm_forward(const Tc2SmFwdArgs* args);
TC2_EXPORT Tc2Status tc2_trunk_sm_backward(const Tc2SmBwdArgs* args);
TC2_EXPORT Tc2Status tc2_trunk_sm_ipa_forward(const Tc2SmIpaFwdArgs* args);
TC2_EXPORT Tc2Status tc2_trunk_sm_ipa_backward(const Tc2SmIpaBwdArgs* args);

#ifdef __cplusplus
} /* extern "C" */

#include <limits>

namespace tc2::trunk {

inline bool sm_checked_add(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (!out || b > std::numeric_limits<uint64_t>::max() - a) return false;
  *out = a + b;
  return true;
}

inline bool sm_checked_mul(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (!out) return false;
  if (a == 0 || b == 0) {
    *out = 0;
    return true;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) return false;
  *out = a * b;
  return true;
}

inline bool sm_checked_align256(uint64_t v, uint64_t* out) noexcept {
  constexpr uint64_t kMask = uint64_t(TC2_SM_SLAB_ALIGN) - 1ULL;
  if (!out) return false;
  const uint64_t rem = v & kMask;
  if (rem == 0) {
    *out = v;
    return true;
  }
  return sm_checked_add(v, uint64_t(TC2_SM_SLAB_ALIGN) - rem, out);
}

struct SmBump {
  uint64_t cur = 0;
  bool ok = true;
  uint64_t alloc_bytes(uint64_t bytes) noexcept {
    if (!ok) return 0;
    uint64_t start = 0;
    uint64_t next = 0;
    if (!sm_checked_align256(cur, &start) || !sm_checked_add(start, bytes, &next) ||
        !sm_checked_align256(next, &cur)) {
      ok = false;
      return 0;
    }
    return start;
  }
  uint64_t alloc_f32(uint64_t n) noexcept {
    uint64_t bytes = 0;
    if (!sm_checked_mul(n, 4ULL, &bytes)) {
      ok = false;
      return 0;
    }
    return alloc_bytes(bytes);
  }
  uint64_t alloc_bf16(uint64_t n) noexcept {
    uint64_t bytes = 0;
    if (!sm_checked_mul(n, 2ULL, &bytes)) {
      ok = false;
      return 0;
    }
    return alloc_bytes(bytes);
  }
};

struct SmTapeLayout {
  uint64_t init_act = 0;
  uint64_t act_2d = 0;
  uint64_t act_2d_bf16 = 0;
  uint64_t bias_2d = 0;
  uint64_t act_in = 0;
  uint64_t rigid_prev_R = 0;
  uint64_t rigid_prev_T = 0;
  uint64_t rigid_out_R = 0;
  uint64_t rigid_out_T = 0;
  uint64_t quat_u = 0;
  uint64_t quat_inv_n = 0;
  uint64_t trans_u = 0;
  uint64_t qkv_glob = 0;
  uint64_t qkv_loc_pts = 0;
  uint64_t attn_unnorm = 0;
  uint64_t attn_inv_l = 0;
  uint64_t ipa_final_act = 0;
  uint64_t attn_ln_x = 0;
  uint64_t post_attn_ln = 0;
  uint64_t trans_h1 = 0;
  uint64_t trans_h2 = 0;
  uint64_t trans_ln_x = 0;
  uint64_t post_trans_ln = 0;
  uint64_t sc_h0 = 0;
  uint64_t sc_r1a = 0;
  uint64_t sc_h1 = 0;
  uint64_t sc_r2a = 0;
  uint64_t sc_h2 = 0;
  uint64_t sc_unnorm_ang = 0;
  uint64_t sc_angles = 0;
  uint64_t sc_frames_R = 0;
  uint64_t sc_frames_T = 0;
  uint64_t sc_local_R = 0;
  uint64_t sc_local_T = 0;
  uint64_t total_bytes = 0;
  bool has_bf16_pair = false;
  bool valid = false;
};

struct SmScratchLayout {
  uint64_t act_ping = 0;
  uint64_t act_pong = 0;
  uint64_t init_act_tmp = 0;
  uint64_t act_2d_tmp = 0;
  uint64_t act_2d_bf16_tmp = 0;
  uint64_t bias_2d_tmp = 0;
  uint64_t rigid_ping_R = 0;
  uint64_t rigid_ping_T = 0;
  uint64_t rigid_pong_R = 0;
  uint64_t rigid_pong_T = 0;
  uint64_t qkv_raw = 0;
  uint64_t qkv_glob_tmp = 0;
  uint64_t final_act_tmp = 0;
  uint64_t ipa_out_tmp = 0;
  uint64_t h_384_a = 0;
  uint64_t h_384_b = 0;
  uint64_t quat_raw = 0;
  uint64_t sc_a = 0;
  uint64_t sc_b = 0;
  uint64_t sc_c = 0;
  uint64_t sc_ang = 0;
  /* Backward transient workspace (reused safely outside fwd-only buffers). */
  uint64_t d_res2d_all = 0;
  uint64_t d_bias_sum = 0;
  uint64_t ds_tmp = 0;
  uint64_t d_qkv_glob = 0;
  uint64_t d_res_pt_glob = 0;
  uint64_t d_final_act = 0;
  uint64_t d_act_cur = 0;
  uint64_t d_act_tmp = 0;
  uint64_t d_R_carry = 0;
  uint64_t d_T_carry = 0;
  uint64_t d_R_prev = 0;
  uint64_t d_T_prev = 0;
  uint64_t d_R_sc = 0;
  uint64_t d_T_sc = 0;
  uint64_t d_quat_raw = 0;
  uint64_t d_h_384_a = 0;
  uint64_t d_h_384_b = 0;
  uint64_t d_sc_a = 0;
  uint64_t d_sc_b = 0;
  uint64_t d_sc_ang = 0;
  uint64_t d_init_act_sc = 0;
  uint64_t total_bytes = 0;
  bool valid = false;
};

inline bool sm_build_weight_offsets(Tc2SmWeightOffsets* o) noexcept {
  if (!o) return false;
  *o = Tc2SmWeightOffsets{};
  SmBump b;
  b.alloc_bytes(sizeof(Tc2SmWeightSlabHeader));
  o->single_ln_scale = b.alloc_f32(TC2_SM_C_S);
  o->single_ln_offset = b.alloc_f32(TC2_SM_C_S);
  o->init_proj_w = b.alloc_f32(uint64_t(TC2_SM_C_S) * TC2_SM_C_S);
  o->init_proj_b = b.alloc_f32(TC2_SM_C_S);
  o->pair_ln_scale = b.alloc_f32(TC2_SM_C_Z);
  o->pair_ln_offset = b.alloc_f32(TC2_SM_C_Z);
  o->attn2d_w = b.alloc_f32(uint64_t(TC2_SM_C_Z) * TC2_SM_H);
  o->attn2d_b = b.alloc_f32(TC2_SM_H);
  o->raw_point_weights = b.alloc_f32(TC2_SM_H);
  o->qkv_all_w = b.alloc_f32(uint64_t(TC2_SM_C_S) * TC2_SM_N_QKV_ALL);
  o->qkv_all_b = b.alloc_f32(TC2_SM_N_QKV_ALL);
  o->out_proj_w = b.alloc_f32(uint64_t(TC2_SM_C_OUT_IPA) * TC2_SM_C_S);
  o->out_proj_b = b.alloc_f32(TC2_SM_C_S);
  o->attn_ln_scale = b.alloc_f32(TC2_SM_C_S);
  o->attn_ln_offset = b.alloc_f32(TC2_SM_C_S);
  for (uint32_t i = 0; i < TC2_SM_N_TRANS; ++i) {
    o->trans_w[i] = b.alloc_f32(uint64_t(TC2_SM_C_S) * TC2_SM_C_S);
    o->trans_b[i] = b.alloc_f32(TC2_SM_C_S);
  }
  o->trans_ln_scale = b.alloc_f32(TC2_SM_C_S);
  o->trans_ln_offset = b.alloc_f32(TC2_SM_C_S);
  o->quat_w = b.alloc_f32(uint64_t(TC2_SM_C_S) * 6ULL);
  o->quat_b = b.alloc_f32(6ULL);
  o->sc_in0_w = b.alloc_f32(uint64_t(TC2_SM_C_S) * TC2_SM_SC_C);
  o->sc_in0_b = b.alloc_f32(TC2_SM_SC_C);
  o->sc_in1_w = b.alloc_f32(uint64_t(TC2_SM_C_S) * TC2_SM_SC_C);
  o->sc_in1_b = b.alloc_f32(TC2_SM_SC_C);
  o->sc_r1a_w = b.alloc_f32(uint64_t(TC2_SM_SC_C) * TC2_SM_SC_C);
  o->sc_r1a_b = b.alloc_f32(TC2_SM_SC_C);
  o->sc_r1b_w = b.alloc_f32(uint64_t(TC2_SM_SC_C) * TC2_SM_SC_C);
  o->sc_r1b_b = b.alloc_f32(TC2_SM_SC_C);
  o->sc_r2a_w = b.alloc_f32(uint64_t(TC2_SM_SC_C) * TC2_SM_SC_C);
  o->sc_r2a_b = b.alloc_f32(TC2_SM_SC_C);
  o->sc_r2b_w = b.alloc_f32(uint64_t(TC2_SM_SC_C) * TC2_SM_SC_C);
  o->sc_r2b_b = b.alloc_f32(TC2_SM_SC_C);
  o->sc_ang_w = b.alloc_f32(uint64_t(TC2_SM_SC_C) * TC2_SM_SC_ANGLES);
  o->sc_ang_b = b.alloc_f32(TC2_SM_SC_ANGLES);
  o->total_bytes = b.cur;
  return b.ok;
}

inline SmTapeLayout sm_build_tape_layout(const Tc2SmDims& d) noexcept {
  SmTapeLayout t{};
  if (d.L == 0 || d.num_layers == 0 || d.num_layers > TC2_SM_MAX_LAYERS) return t;
  if (d.save_for_bwd == 0) {
    t.valid = true;
    return t;
  }
  uint64_t L = d.L;
  uint64_t NL = d.num_layers;
  uint64_t L2 = 0;
  uint64_t NLL = 0;
  uint64_t NL_L2 = 0;
  if (!sm_checked_mul(L, L, &L2) || !sm_checked_mul(NL, L, &NLL) ||
      !sm_checked_mul(NL, L2, &NL_L2)) {
    return t;
  }
  uint64_t q1 = 0, q2 = 0, q3 = 0, q4 = 0, q5 = 0, q6 = 0, q7 = 0, q8 = 0, q9 = 0;
  if (!sm_checked_mul(L, TC2_SM_C_S, &q1) ||
      !sm_checked_mul(L2, TC2_SM_C_Z, &q2) ||
      !sm_checked_mul(L2, TC2_SM_H, &q3) ||
      !sm_checked_mul(NLL, TC2_SM_C_S, &q4) ||
      !sm_checked_mul(NLL, TC2_SM_N_QKV_ALL, &q5) ||
      !sm_checked_mul(NLL, 576ULL, &q6) ||
      !sm_checked_mul(NL_L2, TC2_SM_H, &q7) ||
      !sm_checked_mul(NLL, TC2_SM_C_OUT_IPA, &q8) ||
      !sm_checked_mul(NLL, 9ULL, &q9)) {
    return t;
  }
  SmBump b;
  t.init_act = b.alloc_f32(q1);
  t.act_2d = b.alloc_f32(q2);
  if (d.use_bf16_pair_cache) {
    t.act_2d_bf16 = b.alloc_bf16(q2);
    t.has_bf16_pair = true;
  }
  t.bias_2d = b.alloc_f32(q3);
  t.act_in = b.alloc_f32(q4);
  t.rigid_prev_R = b.alloc_f32(q9);
  t.rigid_prev_T = b.alloc_f32(NLL * 3ULL);
  t.rigid_out_R = b.alloc_f32(q9);
  t.rigid_out_T = b.alloc_f32(NLL * 3ULL);
  t.quat_u = b.alloc_f32(NLL * 4ULL);
  t.quat_inv_n = b.alloc_f32(NLL);
  t.trans_u = b.alloc_f32(NLL * 3ULL);
  t.qkv_glob = b.alloc_f32(q5);
  t.qkv_loc_pts = b.alloc_f32(q6);
  t.attn_unnorm = b.alloc_f32(q7);
  t.attn_inv_l = b.alloc_f32(NLL * TC2_SM_H);
  t.ipa_final_act = b.alloc_f32(q8);
  t.attn_ln_x = b.alloc_f32(q4);
  t.post_attn_ln = b.alloc_f32(q4);
  t.trans_h1 = b.alloc_f32(q4);
  t.trans_h2 = b.alloc_f32(q4);
  t.trans_ln_x = b.alloc_f32(q4);
  t.post_trans_ln = b.alloc_f32(q4);
  uint64_t lsc = 0;
  if (!sm_checked_mul(L, TC2_SM_SC_C, &lsc)) return t;
  t.sc_h0 = b.alloc_f32(lsc);
  t.sc_r1a = b.alloc_f32(lsc);
  t.sc_h1 = b.alloc_f32(lsc);
  t.sc_r2a = b.alloc_f32(lsc);
  t.sc_h2 = b.alloc_f32(lsc);
  t.sc_unnorm_ang = b.alloc_f32(L * TC2_SM_SC_ANGLES);
  t.sc_angles = b.alloc_f32(L * TC2_SM_SC_ANGLES);
  t.sc_frames_R = b.alloc_f32(L * 8ULL * 9ULL);
  t.sc_frames_T = b.alloc_f32(L * 8ULL * 3ULL);
  t.sc_local_R = b.alloc_f32(L * 8ULL * 9ULL);
  t.sc_local_T = b.alloc_f32(L * 8ULL * 3ULL);
  t.total_bytes = b.cur;
  t.valid = b.ok;
  return t;
}

inline SmScratchLayout sm_build_scratch_layout(const Tc2SmDims& d) noexcept {
  SmScratchLayout s{};
  if (d.L == 0 || d.num_layers == 0 || d.num_layers > TC2_SM_MAX_LAYERS) return s;
  uint64_t L = d.L;
  uint64_t NL = d.num_layers;
  uint64_t L2 = 0;
  uint64_t NLL = 0;
  if (!sm_checked_mul(L, L, &L2) || !sm_checked_mul(NL, L, &NLL)) return s;
  uint64_t lcs = 0, lcz2 = 0, lh2 = 0, lqkv = 0, lout = 0, lsc = 0, lr2d = 0, lhl = 0;
  if (!sm_checked_mul(L, TC2_SM_C_S, &lcs) ||
      !sm_checked_mul(L2, TC2_SM_C_Z, &lcz2) ||
      !sm_checked_mul(L2, TC2_SM_H, &lh2) ||
      !sm_checked_mul(L, TC2_SM_N_QKV_ALL, &lqkv) ||
      !sm_checked_mul(L, TC2_SM_C_OUT_IPA, &lout) ||
      !sm_checked_mul(L, TC2_SM_SC_C, &lsc) ||
      !sm_checked_mul(NLL, uint64_t(TC2_SM_H) * TC2_SM_C_Z, &lr2d) ||
      !sm_checked_mul(L2, TC2_SM_H, &lhl)) {
    return s;
  }
  SmBump b;
  s.act_ping = b.alloc_f32(lcs);
  s.act_pong = b.alloc_f32(lcs);
  s.init_act_tmp = b.alloc_f32(lcs);
  s.act_2d_tmp = b.alloc_f32(lcz2);
  if (d.use_bf16_pair_cache) {
    s.act_2d_bf16_tmp = b.alloc_bf16(lcz2);
  }
  s.bias_2d_tmp = b.alloc_f32(lh2);
  s.rigid_ping_R = b.alloc_f32(L * 9ULL);
  s.rigid_ping_T = b.alloc_f32(L * 3ULL);
  s.rigid_pong_R = b.alloc_f32(L * 9ULL);
  s.rigid_pong_T = b.alloc_f32(L * 3ULL);
  s.qkv_raw = b.alloc_f32(lqkv);
  s.qkv_glob_tmp = b.alloc_f32(lqkv);
  s.final_act_tmp = b.alloc_f32(lout);
  s.ipa_out_tmp = b.alloc_f32(lcs);
  s.h_384_a = b.alloc_f32(lcs);
  s.h_384_b = b.alloc_f32(lcs);
  s.quat_raw = b.alloc_f32(L * 6ULL);
  s.sc_a = b.alloc_f32(lsc);
  s.sc_b = b.alloc_f32(lsc);
  s.sc_c = b.alloc_f32(lsc);
  s.sc_ang = b.alloc_f32(L * TC2_SM_SC_ANGLES);
  /* Backward transient workspace (disjoint from forward-only temps). */
  s.d_res2d_all = b.alloc_f32(lr2d);
  s.d_bias_sum = b.alloc_f32(lh2);
  s.ds_tmp = b.alloc_f32(lhl);
  s.d_qkv_glob = b.alloc_f32(lqkv);
  s.d_res_pt_glob = b.alloc_f32(L * uint64_t(TC2_SM_H) * TC2_SM_N_V_PTS * 3ULL);
  s.d_final_act = b.alloc_f32(lout);
  s.d_act_cur = b.alloc_f32(lcs);
  s.d_act_tmp = b.alloc_f32(lcs);
  s.d_R_carry = b.alloc_f32(L * 9ULL);
  s.d_T_carry = b.alloc_f32(L * 3ULL);
  s.d_R_prev = b.alloc_f32(L * 9ULL);
  s.d_T_prev = b.alloc_f32(L * 3ULL);
  s.d_R_sc = b.alloc_f32(L * 9ULL);
  s.d_T_sc = b.alloc_f32(L * 3ULL);
  s.d_quat_raw = b.alloc_f32(L * 6ULL);
  s.d_h_384_a = b.alloc_f32(lcs);
  s.d_h_384_b = b.alloc_f32(lcs);
  s.d_sc_a = b.alloc_f32(lsc);
  s.d_sc_b = b.alloc_f32(lsc);
  s.d_sc_ang = b.alloc_f32(L * TC2_SM_SC_ANGLES);
  s.d_init_act_sc = b.alloc_f32(lcs);
  s.total_bytes = b.cur;
  s.valid = b.ok;
  return s;
}

/* Shared dynamic-SMEM float count for standalone sm_ipa_bwd_q_kernel. */
constexpr uint64_t kTc2SmIpaBwdQHdrFloats =
    128ULL + 16ULL + 24ULL + 12ULL + 4ULL + 64ULL + 48ULL;  /* 296 floats */
constexpr uint64_t sm_ipa_bwd_q_smem_floats(int L, bool use_smem_l) noexcept {
  return kTc2SmIpaBwdQHdrFloats + (use_smem_l ? 2ULL * static_cast<uint64_t>(L) : 0ULL);
}

#ifdef TC2_HAS_CUDA
Tc2Status sm_cuda_warmup(int dev);
Tc2Status sm_cuda_pack_weights(
    const Tc2ExecContext* ctx, const Tc2SmRawParams* raw,
    void* out_slab, uint64_t out_slab_bytes);
Tc2Status sm_cuda_forward(const Tc2SmFwdArgs* args, const Tc2SmWeightOffsets& wo,
                          const SmTapeLayout& tl, const SmScratchLayout& sl);
Tc2Status sm_cuda_backward(const Tc2SmBwdArgs* args, const Tc2SmWeightOffsets& wo,
                           const SmTapeLayout& tl, const SmScratchLayout& sl);
Tc2Status sm_cuda_ipa_forward(const Tc2SmIpaFwdArgs* args, const Tc2SmWeightOffsets& wo,
                              const SmScratchLayout& sl);
Tc2Status sm_cuda_ipa_backward(const Tc2SmIpaBwdArgs* args, const Tc2SmWeightOffsets& wo,
                               const SmScratchLayout& sl);
#endif

} /* namespace tc2::trunk */
#endif

#endif /* TC2_STRUCTURE_MODULE_HPP_ */
