/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Framework-agnostic C99 ABI for the native Apple Silicon Metal Wave 4B
 * strict IEEE-FP32 Flash-IPA forward + deterministic backward engine and
 * single-encoder N-iteration AlphaFold2/OpenFold StructureModule forward loop.
 *
 * Architectural invariants:
 *   - Pure C99 / C++20 standalone header: includes only "afm_metal_v1.h"
 *     (ZERO Metal/Foundation/ObjC/PyTorch/JAX/MLX/CUDA headers).
 *   - All geometry (rot, trans, q/k/v_pts, out_pts_*, head_weights, mask, lse)
 *     and ALL internal dot products, distances, softplus, softmax, reductions,
 *     LayerNorms, and quaternion updates execute strictly in IEEE-FP32
 *     (MTLMathModeSafe, zero reduced-precision matrix ops).
 *   - When AFM_METAL_IPA_V2_FLAG_BF16_IO (alias AFM_METAL_IPA_FLAG_BF16_IO) is
 *     set, ONLY scalar/pair I/O tensors (q/k/v_scalar, pair_bias, z,
 *     out_scalar, out_pair, and their gradients) are stored as IEEE bfloat16;
 *     every internal calculation remains strict IEEE-FP32.
 *   - Zero floating-point atomics: backward is bitwise deterministic.
 *   - Dispatch entry points encode onto caller-borrowed opaque
 *     id<MTLComputeCommandEncoder> and NEVER commit, endEncoding, or wait.
 */
#ifndef AFM_METAL_IPA_SM_V1_H_
#define AFM_METAL_IPA_SM_V1_H_

#include "afm_metal_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
#define AFM_METAL_IPA_SM_SA(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_METAL_IPA_SM_SA(cond, msg) _Static_assert((cond), msg)
#else
#define AFM_METAL_IPA_SM_CAT_IMPL(a, b) a##b
#define AFM_METAL_IPA_SM_CAT(a, b) AFM_METAL_IPA_SM_CAT_IMPL(a, b)
#define AFM_METAL_IPA_SM_SA(cond, msg) \
  typedef char AFM_METAL_IPA_SM_CAT(afm_metal_ipa_sm_sa_, __LINE__)[(cond) ? 1 : -1]
#endif

/* ------------------------------------------------------------------------- */
/* 1. Strict IEEE-FP32 Flash-IPA v2 (1-for-1 match with afm_ipa_api.h)       */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_IPA_V2_ALIGN   256u
#define AFM_METAL_IPA_V2_MAX_N   4096u
#define AFM_METAL_IPA_V2_MAX_H   32u
#define AFM_METAL_IPA_V2_MAX_CH  64u
#define AFM_METAL_IPA_V2_MAX_NQP 16u
#define AFM_METAL_IPA_V2_MAX_NVP 16u
#define AFM_METAL_IPA_V2_MAX_CZ  256u

/*
 * Orthogonal behavior flags matching csrc/core/abi/afm_ipa_api.h bits 0..5.
 * NOTE: Always pass AFM_METAL_IPA_V2_FLAG_* to afm_metal_ipa_*_v2 (do not mix
 * with v1 AFM_METAL_IPA_FLAG_NO_PAIR_TERM_SCALE which occupied bit 4 in v1).
 */
#define AFM_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS      (1u << 0) /* pair_bias [B, N, N, H] present */
#define AFM_METAL_IPA_V2_FLAG_HAS_PAIR_VAL       (1u << 1) /* z [B, N, N, C_z] present (C_z > 0) */
#define AFM_METAL_IPA_V2_FLAG_HAS_MASK           (1u << 2) /* mask [B, N] FP32 (> 0 active) */
#define AFM_METAL_IPA_V2_FLAG_RAW_HEAD_W         (1u << 3) /* apply IEEE softplus to head_weights */
#define AFM_METAL_IPA_V2_FLAG_BF16_IO            (1u << 4) /* BF16 scalar/pair I/O; geom/math FP32 */
#define AFM_METAL_IPA_V2_FLAG_NO_PAIR_TERM_SCALE (1u << 5) /* w_L = 1.0 when scales all 0 */
#define AFM_METAL_IPA_V2_FLAG_VALID_MASK         0x3Fu

#ifndef AFM_METAL_IPA_FLAG_BF16_IO
#define AFM_METAL_IPA_FLAG_BF16_IO AFM_METAL_IPA_V2_FLAG_BF16_IO
#endif

/* Immutable geometry, precision, and scale configuration (64 bytes, align 4). */
typedef struct AfmMetalIpaConfigV2 {
  uint32_t struct_bytes;      /* +0  Must equal sizeof(AfmMetalIpaConfigV2) (64) */
  uint32_t version;           /* +4  Must equal AFM_METAL_VERSION (1) */
  uint32_t B;                 /* +8  Batch size [1..65535] */
  uint32_t N;                 /* +12 Sequence length [1..4096] */
  uint32_t H;                 /* +16 Number of heads [1..32] */
  uint32_t C_h;               /* +20 Scalar head width [1..64] */
  uint32_t N_qp;              /* +24 Query/key 3D points per head [0..16] */
  uint32_t N_vp;              /* +28 Value/output 3D points per head [0..16] */
  uint32_t C_z;               /* +32 Pair value width [0..256] (0 iff !HAS_PAIR_VAL) */
  uint32_t flags;             /* +36 Bitwise OR of AFM_METAL_IPA_V2_FLAG_* */
  float logit_scale_scalar;   /* +40 Finite >= 0 (all 3 zero => AF2 defaults) */
  float logit_scale_point;    /* +44 Finite >= 0 */
  float logit_scale_pair;     /* +48 Finite >= 0 */
  float eps;                  /* +52 Finite >= 0 inside sqrt(||p||^2 + eps) */
  uint32_t reserved[2];       /* +56 Must be zero */
} AfmMetalIpaConfigV2;

AFM_METAL_IPA_SM_SA(sizeof(AfmMetalIpaConfigV2) == 64u,
                    "AfmMetalIpaConfigV2 must be exactly 64 bytes");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalIpaConfigV2, logit_scale_scalar) == 40u,
                    "AfmMetalIpaConfigV2.logit_scale_scalar offset mismatch");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalIpaConfigV2, reserved) == 56u,
                    "AfmMetalIpaConfigV2.reserved offset mismatch");

/* Deterministic 256B-aligned O(N) workspace sizing result (40 bytes, align 8). */
typedef struct AfmMetalIpaSizesV2 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmMetalIpaSizesV2) (40) */
  uint32_t reserved0;    /* +4  Zero */
  uint64_t fwd_ws_bytes; /* +8  0 when N_qp == 0 && N_vp == 0 */
  uint64_t bwd_ws_bytes; /* +16 256B-aligned deterministic backward workspace */
  uint64_t reserved[2];  /* +24 Zero */
} AfmMetalIpaSizesV2;

AFM_METAL_IPA_SM_SA(sizeof(AfmMetalIpaSizesV2) == 40u,
                    "AfmMetalIpaSizesV2 must be exactly 40 bytes");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalIpaSizesV2, fwd_ws_bytes) == 8u,
                    "AfmMetalIpaSizesV2.fwd_ws_bytes offset mismatch");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalIpaSizesV2, bwd_ws_bytes) == 16u,
                    "AfmMetalIpaSizesV2.bwd_ws_bytes offset mismatch");

/*
 * Row-major contiguous layouts for afm_metal_ipa_fwd_v2 (504 bytes, align 8):
 *   q/k/v_scalar, out_scalar : [B, N, H, C_h]       (BF16 if BF16_IO else FP32)
 *   q/k_pts                  : [B, N, H, N_qp, 3]   (FP32; nullable iff N_qp == 0)
 *   v_pts, out_pts_local     : [B, N, H, N_vp, 3]   (FP32; out nullable on fwd)
 *   out_pts_norm             : [B, N, H, N_vp]      (FP32; nullable on fwd)
 *   rot                      : [B, N, 3, 3]         (FP32; nullable iff N_qp==0 && N_vp==0)
 *   trans                    : [B, N, 3]            (FP32; nullable iff N_qp==0 && N_vp==0)
 *   head_weights             : [H]                  (FP32; nullable iff N_qp == 0)
 *   pair_bias                : [B, N, N, H]         (BF16/FP32; req iff HAS_PAIR_BIAS)
 *   z                        : [B, N, N, C_z]       (BF16/FP32; req iff HAS_PAIR_VAL)
 *   out_pair                 : [B, N, H, C_z]       (BF16/FP32; req iff HAS_PAIR_VAL)
 *   mask                     : [B, N]               (FP32: >0 active; req iff HAS_MASK)
 *   lse                      : [B, H, N]            (FP32; nullable on fwd, req on bwd)
 *   ws                       : >= fwd_ws_bytes      (nullable iff fwd_ws_bytes == 0)
 */
typedef struct AfmMetalIpaFwdDescV2 {
  uint32_t struct_bytes;        /* +0   sizeof(AfmMetalIpaFwdDescV2) (504) */
  uint32_t reserved0;           /* +4   Zero */
  AfmMetalIpaConfigV2 cfg;      /* +8   64 bytes */
  AfmMetalSpanV1 q_scalar;      /* +72 */
  AfmMetalSpanV1 k_scalar;      /* +96 */
  AfmMetalSpanV1 v_scalar;      /* +120 */
  AfmMetalSpanV1 q_pts;         /* +144 */
  AfmMetalSpanV1 k_pts;         /* +168 */
  AfmMetalSpanV1 v_pts;         /* +192 */
  AfmMetalSpanV1 rot;           /* +216 */
  AfmMetalSpanV1 trans;         /* +240 */
  AfmMetalSpanV1 head_weights;  /* +264 */
  AfmMetalSpanV1 pair_bias;     /* +288 */
  AfmMetalSpanV1 z;             /* +312 */
  AfmMetalSpanV1 mask;          /* +336 */
  AfmMetalSpanV1 out_scalar;    /* +360 */
  AfmMetalSpanV1 out_pts_local; /* +384 */
  AfmMetalSpanV1 out_pts_norm;  /* +408 */
  AfmMetalSpanV1 out_pair;      /* +432 */
  AfmMetalSpanV1 lse;           /* +456 */
  AfmMetalSpanV1 ws;            /* +480 */
} AfmMetalIpaFwdDescV2;

AFM_METAL_IPA_SM_SA(sizeof(AfmMetalIpaFwdDescV2) == 504u,
                    "AfmMetalIpaFwdDescV2 must be exactly 504 bytes");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalIpaFwdDescV2, q_scalar) == 72u,
                    "AfmMetalIpaFwdDescV2.q_scalar offset mismatch");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalIpaFwdDescV2, out_scalar) == 360u,
                    "AfmMetalIpaFwdDescV2.out_scalar offset mismatch");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalIpaFwdDescV2, ws) == 480u,
                    "AfmMetalIpaFwdDescV2.ws offset mismatch");

/*
 * Deterministic backward descriptor for afm_metal_ipa_bwd_v2 (864 bytes, align 8).
 *   lse ([B, H, N] FP32) is required.
 *   out_pts_local is required iff N_vp > 0 && d_out_pts_norm != NULL.
 *   out_pts_norm is optional (recomputed from out_pts_local and eps if NULL).
 *   Any upstream cotangent (d_out_*) or output gradient (d_*) span may be NULL.
 *   All gradients are computed with zero floating-point atomics.
 */
typedef struct AfmMetalIpaBwdDescV2 {
  uint32_t struct_bytes;          /* +0   sizeof(AfmMetalIpaBwdDescV2) (864) */
  uint32_t reserved0;             /* +4   Zero */
  AfmMetalIpaConfigV2 cfg;        /* +8   64 bytes */
  AfmMetalSpanV1 q_scalar;        /* +72 */
  AfmMetalSpanV1 k_scalar;        /* +96 */
  AfmMetalSpanV1 v_scalar;        /* +120 */
  AfmMetalSpanV1 q_pts;           /* +144 */
  AfmMetalSpanV1 k_pts;           /* +168 */
  AfmMetalSpanV1 v_pts;           /* +192 */
  AfmMetalSpanV1 rot;             /* +216 */
  AfmMetalSpanV1 trans;           /* +240 */
  AfmMetalSpanV1 head_weights;    /* +264 */
  AfmMetalSpanV1 pair_bias;       /* +288 */
  AfmMetalSpanV1 z;               /* +312 */
  AfmMetalSpanV1 mask;            /* +336 */
  AfmMetalSpanV1 out_scalar;      /* +360 */
  AfmMetalSpanV1 out_pts_local;   /* +384 */
  AfmMetalSpanV1 out_pts_norm;    /* +408 */
  AfmMetalSpanV1 out_pair;        /* +432 */
  AfmMetalSpanV1 lse;             /* +456 */
  AfmMetalSpanV1 d_out_scalar;    /* +480 */
  AfmMetalSpanV1 d_out_pts_local; /* +504 */
  AfmMetalSpanV1 d_out_pts_norm;  /* +528 */
  AfmMetalSpanV1 d_out_pair;      /* +552 */
  AfmMetalSpanV1 d_q_scalar;      /* +576 */
  AfmMetalSpanV1 d_k_scalar;      /* +600 */
  AfmMetalSpanV1 d_v_scalar;      /* +624 */
  AfmMetalSpanV1 d_q_pts;         /* +648 */
  AfmMetalSpanV1 d_k_pts;         /* +672 */
  AfmMetalSpanV1 d_v_pts;         /* +696 */
  AfmMetalSpanV1 d_rot;           /* +720 */
  AfmMetalSpanV1 d_trans;         /* +744 */
  AfmMetalSpanV1 d_head_weights;  /* +768 */
  AfmMetalSpanV1 d_pair_bias;     /* +792 */
  AfmMetalSpanV1 d_z;             /* +816 */
  AfmMetalSpanV1 ws;              /* +840 */
} AfmMetalIpaBwdDescV2;

AFM_METAL_IPA_SM_SA(sizeof(AfmMetalIpaBwdDescV2) == 864u,
                    "AfmMetalIpaBwdDescV2 must be exactly 864 bytes");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalIpaBwdDescV2, q_scalar) == 72u,
                    "AfmMetalIpaBwdDescV2.q_scalar offset mismatch");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalIpaBwdDescV2, d_out_scalar) == 480u,
                    "AfmMetalIpaBwdDescV2.d_out_scalar offset mismatch");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalIpaBwdDescV2, d_q_scalar) == 576u,
                    "AfmMetalIpaBwdDescV2.d_q_scalar offset mismatch");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalIpaBwdDescV2, ws) == 840u,
                    "AfmMetalIpaBwdDescV2.ws offset mismatch");

/* ------------------------------------------------------------------------- */
/* 2. Single-Encoder N-Iteration StructureModule Forward (strict IEEE-FP32)  */
/*    Per iteration:                                                         */
/*      1. IPA projections (q/k/v_s, q/k/v_pts, optional pair_bias)          */
/*      2. Flash-IPA v2 forward (HAS_PAIR_VAL always enabled, C_z >= 1)      */
/*      3. Concat [out_scalar, out_pts_local, out_pts_norm, out_pair]        */
/*         per residue -> [B*N, H*(C_h + 4*N_vp + C_z)]                      */
/*      4. s = LN(s + ipa_cat @ w_o^T + b_o?, ipa_ln_g, ipa_ln_b?)           */
/*      5. h1 = relu(s @ trans_w1^T + trans_b1?)                             */
/*         h2 = relu(h1 @ trans_w2^T + trans_b2?)                            */
/*         s  = LN(s + h2 @ trans_w3^T + trans_b3?, trans_ln_g, trans_ln_b?) */
/*      6. bb = s @ w_bb^T + b_bb?  [B*N, 6] = (b, c, d, tx, ty, tz)         */
/*         q  = normalize(1, b, c, d) -> R_delta (3x3)                       */
/*         R_new = R @ R_delta,  t_new = R @ (tx, ty, tz) + t                */
/*         (masked residues keep (R, t) unchanged)                           */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_SM_MAX_ITERS 32u

#define AFM_METAL_SM_FLAG_HAS_MASK       (1u << 0) /* mask [B, N] FP32 (> 0 active) */
#define AFM_METAL_SM_FLAG_RAW_HEAD_W     (1u << 1) /* softplus(head_weights) inside IPA */
#define AFM_METAL_SM_FLAG_SHARED_WEIGHTS (1u << 2) /* 1 layer reused for all n_iters */
#define AFM_METAL_SM_FLAG_WRITE_TRAJ     (1u << 3) /* emit traj_rot & traj_trans */
#define AFM_METAL_SM_FLAG_HAS_INIT_FRAME (1u << 4) /* rot_in/trans_in provided (else I, 0) */
#define AFM_METAL_SM_FLAG_VALID_MASK     0x1Fu

/* Per-layer FP32 weights ([out_features, in_features] row-major, 696 bytes). */
typedef struct AfmMetalStructureModuleLayerWeightsV1 {
  AfmMetalSpanV1 w_q_s;        /* +0   [H*C_h, C_s] */
  AfmMetalSpanV1 b_q_s;        /* +24  [H*C_h] (optional) */
  AfmMetalSpanV1 w_k_s;        /* +48  [H*C_h, C_s] */
  AfmMetalSpanV1 b_k_s;        /* +72  [H*C_h] (optional) */
  AfmMetalSpanV1 w_v_s;        /* +96  [H*C_h, C_s] */
  AfmMetalSpanV1 b_v_s;        /* +120 [H*C_h] (optional) */
  AfmMetalSpanV1 w_q_pts;      /* +144 [H*N_qp*3, C_s] (nullable iff N_qp == 0) */
  AfmMetalSpanV1 b_q_pts;      /* +168 [H*N_qp*3] (optional) */
  AfmMetalSpanV1 w_k_pts;      /* +192 [H*N_qp*3, C_s] (nullable iff N_qp == 0) */
  AfmMetalSpanV1 b_k_pts;      /* +216 [H*N_qp*3] (optional) */
  AfmMetalSpanV1 w_v_pts;      /* +240 [H*N_vp*3, C_s] (nullable iff N_vp == 0) */
  AfmMetalSpanV1 b_v_pts;      /* +264 [H*N_vp*3] (optional) */
  AfmMetalSpanV1 w_pb;         /* +288 [H, C_z] (optional; enables pair_bias) */
  AfmMetalSpanV1 b_pb;         /* +312 [H] (optional; requires w_pb) */
  AfmMetalSpanV1 head_weights; /* +336 [H] (nullable iff N_qp == 0) */
  AfmMetalSpanV1 w_o;          /* +360 [C_s, H*(C_h + 4*N_vp + C_z)] */
  AfmMetalSpanV1 b_o;          /* +384 [C_s] (optional) */
  AfmMetalSpanV1 ipa_ln_g;     /* +408 [C_s] */
  AfmMetalSpanV1 ipa_ln_b;     /* +432 [C_s] (optional) */
  AfmMetalSpanV1 trans_w1;     /* +456 [C_t, C_s] */
  AfmMetalSpanV1 trans_b1;     /* +480 [C_t] (optional) */
  AfmMetalSpanV1 trans_w2;     /* +504 [C_t, C_t] */
  AfmMetalSpanV1 trans_b2;     /* +528 [C_t] (optional) */
  AfmMetalSpanV1 trans_w3;     /* +552 [C_s, C_t] */
  AfmMetalSpanV1 trans_b3;     /* +576 [C_s] (optional) */
  AfmMetalSpanV1 trans_ln_g;   /* +600 [C_s] */
  AfmMetalSpanV1 trans_ln_b;   /* +624 [C_s] (optional) */
  AfmMetalSpanV1 w_bb;         /* +648 [6, C_s] */
  AfmMetalSpanV1 b_bb;         /* +672 [6] (optional) */
} AfmMetalStructureModuleLayerWeightsV1;

AFM_METAL_IPA_SM_SA(sizeof(AfmMetalStructureModuleLayerWeightsV1) == 696u,
                    "AfmMetalStructureModuleLayerWeightsV1 must be 696 bytes");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalStructureModuleLayerWeightsV1, w_o) == 360u,
                    "AfmMetalStructureModuleLayerWeightsV1.w_o offset mismatch");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalStructureModuleLayerWeightsV1, w_bb) == 648u,
                    "AfmMetalStructureModuleLayerWeightsV1.w_bb offset mismatch");

/* StructureModule forward descriptor (360 bytes, align 8). */
typedef struct AfmMetalStructureModuleDescV1 {
  uint32_t struct_bytes;       /* +0   sizeof(AfmMetalStructureModuleDescV1) (360) */
  uint32_t version;            /* +4   AFM_METAL_VERSION (1) */
  uint32_t dtype;              /* +8   Must be AFM_METAL_DTYPE_FP32 */
  uint32_t flags;              /* +12  AFM_METAL_SM_FLAG_* */
  uint32_t B;                  /* +16  Batch size [1..65535] */
  uint32_t N;                  /* +20  Sequence length [1..4096] */
  uint32_t C_s;                /* +24  Single width [1..4096] */
  uint32_t C_z;                /* +28  Pair width [1..256] */
  uint32_t C_t;                /* +32  Transition hidden width (0 => C_s; [1..4096]) */
  uint32_t H;                  /* +36  Heads [1..32] */
  uint32_t C_h;                /* +40  Scalar head width [1..64] */
  uint32_t N_qp;               /* +44  Query/key 3D points [0..16] */
  uint32_t N_vp;               /* +48  Value/output 3D points [0..16] */
  uint32_t n_iters;            /* +52  Iterations [1..32] (default AF2: 8) */
  uint32_t n_weight_layers;    /* +56  1 iff SHARED_WEIGHTS, else n_iters */
  uint32_t reserved0;          /* +60  Zero */
  float ln_eps;                /* +64  LayerNorm eps (<= 0 => 1e-5f; finite) */
  float ipa_eps;               /* +68  IPA point norm eps (finite >= 0) */
  float logit_scale_scalar;    /* +72  Finite >= 0 (all 3 zero => AF2 defaults) */
  float logit_scale_point;     /* +76  Finite >= 0 */
  float logit_scale_pair;      /* +80  Finite >= 0 */
  uint32_t reserved1;          /* +84  Zero */
  const AfmMetalStructureModuleLayerWeightsV1 *layers; /* +88 array[n_weight_layers] */
  AfmMetalSpanV1 s_in;         /* +96  [B, N, C_s] FP32 */
  AfmMetalSpanV1 z;            /* +120 [B, N, N, C_z] FP32 */
  AfmMetalSpanV1 rot_in;       /* +144 [B, N, 3, 3] FP32 (optional if !HAS_INIT_FRAME) */
  AfmMetalSpanV1 trans_in;     /* +168 [B, N, 3] FP32 (optional if !HAS_INIT_FRAME) */
  AfmMetalSpanV1 mask;         /* +192 [B, N] FP32 (optional if !HAS_MASK) */
  AfmMetalSpanV1 s_out;        /* +216 [B, N, C_s] FP32 */
  AfmMetalSpanV1 rot_out;      /* +240 [B, N, 3, 3] FP32 */
  AfmMetalSpanV1 trans_out;    /* +264 [B, N, 3] FP32 */
  AfmMetalSpanV1 traj_rot;     /* +288 [n_iters, B, N, 3, 3] FP32 (req iff WRITE_TRAJ) */
  AfmMetalSpanV1 traj_trans;   /* +312 [n_iters, B, N, 3] FP32 (req iff WRITE_TRAJ) */
  AfmMetalSpanV1 workspace;    /* +336 Caller 256B-aligned scratch */
} AfmMetalStructureModuleDescV1;

AFM_METAL_IPA_SM_SA(sizeof(AfmMetalStructureModuleDescV1) == 360u,
                    "AfmMetalStructureModuleDescV1 must be exactly 360 bytes");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalStructureModuleDescV1, layers) == 88u,
                    "AfmMetalStructureModuleDescV1.layers offset mismatch");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalStructureModuleDescV1, s_in) == 96u,
                    "AfmMetalStructureModuleDescV1.s_in offset mismatch");
AFM_METAL_IPA_SM_SA(offsetof(AfmMetalStructureModuleDescV1, workspace) == 336u,
                    "AfmMetalStructureModuleDescV1.workspace offset mismatch");

/* ------------------------------------------------------------------------- */
/* Exported C-ABI Entry Points                                               */
/* ------------------------------------------------------------------------- */
AFM_METAL_EXPORT const char *afm_metal_ipa_sm_last_error_v1(void);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_ipa_sizes_v2(
    const AfmMetalIpaConfigV2 *cfg,
    AfmMetalIpaSizesV2 *out_sizes);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_ipa_fwd_v2(
    void *encoder_obj,
    const AfmMetalIpaFwdDescV2 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_ipa_bwd_v2(
    void *encoder_obj,
    const AfmMetalIpaBwdDescV2 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_structure_module_scratch_bytes_v1(
    const AfmMetalStructureModuleDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_structure_module_fwd_v1(
    void *encoder_obj,
    const AfmMetalStructureModuleDescV1 *desc);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_METAL_IPA_SM_V1_H_ */
