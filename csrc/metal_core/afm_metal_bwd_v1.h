/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Framework-agnostic C99 ABI for the native deterministic Apple Silicon Metal 4
 * (with portable MSL 3.1 simdgroup_float8x8 fallback) backward engine:
 *   1. Triangle Attention Backward (`afm_metal_triattn_bwd_v1`)
 *   2. Single-Track AttentionPairBias Backward (`afm_metal_single_apb_bwd_v1`)
 *   3. Fused LN + SwiGLU PairTransition Backward (`afm_metal_pair_swiglu_bwd_v1`)
 *   4. Full Quarter-Blocked Triangle Multiplication Backward (`afm_metal_trimul_bwd_v1`)
 *
 * Architectural invariants:
 *   - Pure C99 / C++20 standalone header: includes only "afm_metal_v1.h".
 *     ZERO Metal/Foundation/ObjC/PyTorch/JAX/CUDA headers may be included here.
 *   - Bitwise deterministic: ZERO floating-point atomics in any kernel.
 *     Every reduction (dK, dV, dPairBias, dW, dLN_gamma, dLN_beta, db_down)
 *     uses fixed deterministic ascending reduction order.
 *   - Dispatch entry points encode onto the caller-borrowed opaque
 *     id<MTLComputeCommandEncoder> and NEVER commit, endEncoding, or wait.
 *   - All linear weights / weight gradients are [out_features, in_features]
 *     row-major in `dtype` (matching PyTorch nn.Linear.weight).
 *   - All LayerNorm parameters/gradients, b_down gradients, masks, and LSE
 *     tensors are FP32.
 *   - All attention backward ops use the exact zero-division sigmoid gate
 *     identity when HAS_GATE is set:
 *       out = A * sigmoid(gate)
 *       D   = sum_d(d_out * out)
 *       d_A = d_out * sigmoid(gate)
 *       d_gate = d_out * out * (1 - sigmoid(gate))
 *     where `out` is the post-gate forward output and `lse` is natural-unit
 *     log-sum-exp (-INFINITY for all-masked query rows).
 */
#ifndef AFM_METAL_BWD_V1_H_
#define AFM_METAL_BWD_V1_H_

#include "afm_metal_v1.h"

#if defined(__cplusplus)
#define AFM_METAL_BWD_SA(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_METAL_BWD_SA(cond, msg) _Static_assert((cond), msg)
#else
#define AFM_METAL_BWD_CAT_IMPL(a, b) a##b
#define AFM_METAL_BWD_CAT(a, b) AFM_METAL_BWD_CAT_IMPL(a, b)
#define AFM_METAL_BWD_SA(cond, msg) \
  typedef char AFM_METAL_BWD_CAT(afm_metal_bwd_sa_, __LINE__)[(cond) ? 1 : -1]
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* 1. Flash Triangle Attention Backward (`afm_metal_triattn_bwd_v1`)         */
/* ------------------------------------------------------------------------- */
typedef struct AfmMetalTriAttnBwdDescV1 {
  uint32_t struct_bytes; /* +0  sizeof(AfmMetalTriAttnBwdDescV1) */
  uint32_t version;      /* +4  AFM_METAL_VERSION */
  uint32_t dtype;        /* +8  FP32, FP16, or BF16 (mask/lse always FP32) */
  uint32_t flags;        /* +12 AFM_METAL_TRIATTN_FLAG_* */
  uint32_t B;            /* +16 Batch size */
  uint32_t L;            /* +20 Sequence length */
  uint32_t H;            /* +24 Heads (1..32) */
  uint32_t D;            /* +28 Head dim (1..64) */
  float    scale;        /* +32 0.0f => 1.0f / sqrt(D) */
  uint32_t reserved;     /* +36 */
  AfmMetalSpanV1 q;           /* +40  [B, L, L, H, D] dtype */
  AfmMetalSpanV1 k;           /* +64  [B, L, L, H, D] dtype */
  AfmMetalSpanV1 v;           /* +88  [B, L, L, H, D] dtype */
  AfmMetalSpanV1 pair_bias;   /* +112 [B, L, L, H] or [B, H, L, L] dtype (opt) */
  AfmMetalSpanV1 mask;        /* +136 [B, L, L] FP32 (opt; 0=masked, !=0=valid) */
  AfmMetalSpanV1 gate;        /* +160 [B, L, L, H, D] dtype (opt) */
  AfmMetalSpanV1 out;         /* +184 [B, L, L, H, D] dtype (post-gate output) */
  AfmMetalSpanV1 lse;         /* +208 [B, L, L, H] FP32 (natural-unit LSE) */
  AfmMetalSpanV1 d_out;       /* +232 [B, L, L, H, D] dtype */
  AfmMetalSpanV1 d_q;         /* +256 [B, L, L, H, D] dtype (opt if NULL) */
  AfmMetalSpanV1 d_k;         /* +280 [B, L, L, H, D] dtype (opt if NULL) */
  AfmMetalSpanV1 d_v;         /* +304 [B, L, L, H, D] dtype (opt if NULL) */
  AfmMetalSpanV1 d_pair_bias; /* +328 Same shape/layout as pair_bias, dtype (opt) */
  AfmMetalSpanV1 d_gate;      /* +352 [B, L, L, H, D] dtype (opt) */
  AfmMetalSpanV1 scratch;     /* +376 Caller-owned workspace (>= scratch_bytes) */
} AfmMetalTriAttnBwdDescV1;

AFM_METAL_BWD_SA(sizeof(AfmMetalTriAttnBwdDescV1) == 400u,
                 "AfmMetalTriAttnBwdDescV1 must be 400 bytes");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriAttnBwdDescV1, q) == 40u,
                 "AfmMetalTriAttnBwdDescV1.q offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriAttnBwdDescV1, out) == 184u,
                 "AfmMetalTriAttnBwdDescV1.out offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriAttnBwdDescV1, lse) == 208u,
                 "AfmMetalTriAttnBwdDescV1.lse offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriAttnBwdDescV1, d_out) == 232u,
                 "AfmMetalTriAttnBwdDescV1.d_out offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriAttnBwdDescV1, d_q) == 256u,
                 "AfmMetalTriAttnBwdDescV1.d_q offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriAttnBwdDescV1, d_pair_bias) == 328u,
                 "AfmMetalTriAttnBwdDescV1.d_pair_bias offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriAttnBwdDescV1, d_gate) == 352u,
                 "AfmMetalTriAttnBwdDescV1.d_gate offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriAttnBwdDescV1, scratch) == 376u,
                 "AfmMetalTriAttnBwdDescV1.scratch offset mismatch");

/* ------------------------------------------------------------------------- */
/* 2. Single-Track AttentionPairBias Backward (`afm_metal_single_apb_bwd_v1`)*/
/* ------------------------------------------------------------------------- */
typedef struct AfmMetalSingleApbBwdDescV1 {
  uint32_t struct_bytes; /* +0  sizeof(AfmMetalSingleApbBwdDescV1) */
  uint32_t version;      /* +4  AFM_METAL_VERSION */
  uint32_t dtype;        /* +8  FP32, FP16, or BF16 (seq_mask/lse always FP32) */
  uint32_t flags;        /* +12 AFM_METAL_SAPB_FLAG_* */
  uint32_t B;            /* +16 Batch size */
  uint32_t L;            /* +20 Sequence length */
  uint32_t H;            /* +24 Heads (1..32) */
  uint32_t D;            /* +28 Head dim (1..128) */
  float    scale;        /* +32 0.0f => 1.0f / sqrt(D) */
  uint32_t reserved;     /* +36 */
  AfmMetalSpanV1 q;           /* +40  [B, L, H, D] dtype */
  AfmMetalSpanV1 k;           /* +64  [B, L, H, D] dtype */
  AfmMetalSpanV1 v;           /* +88  [B, L, H, D] dtype */
  AfmMetalSpanV1 pair_bias;   /* +112 [B, H, L, L] if BIAS_BHLH else [B, L, L, H] (opt) */
  AfmMetalSpanV1 seq_mask;    /* +136 [B, L] FP32 (opt; > 0 valid) */
  AfmMetalSpanV1 gate;        /* +160 [B, L, H, D] dtype (opt) */
  AfmMetalSpanV1 out;         /* +184 [B, L, H, D] dtype (post-gate output) */
  AfmMetalSpanV1 lse;         /* +208 [B, L, H] FP32 (natural-unit LSE) */
  AfmMetalSpanV1 d_out;       /* +232 [B, L, H, D] dtype */
  AfmMetalSpanV1 d_q;         /* +256 [B, L, H, D] dtype (opt if NULL) */
  AfmMetalSpanV1 d_k;         /* +280 [B, L, H, D] dtype (opt if NULL) */
  AfmMetalSpanV1 d_v;         /* +304 [B, L, H, D] dtype (opt if NULL) */
  AfmMetalSpanV1 d_pair_bias; /* +328 Same shape/layout as pair_bias, dtype (opt) */
  AfmMetalSpanV1 d_gate;      /* +352 [B, L, H, D] dtype (opt) */
  AfmMetalSpanV1 scratch;     /* +376 Caller-owned workspace (>= scratch_bytes) */
} AfmMetalSingleApbBwdDescV1;

AFM_METAL_BWD_SA(sizeof(AfmMetalSingleApbBwdDescV1) == 400u,
                 "AfmMetalSingleApbBwdDescV1 must be 400 bytes");
AFM_METAL_BWD_SA(offsetof(AfmMetalSingleApbBwdDescV1, q) == 40u,
                 "AfmMetalSingleApbBwdDescV1.q offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalSingleApbBwdDescV1, d_out) == 232u,
                 "AfmMetalSingleApbBwdDescV1.d_out offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalSingleApbBwdDescV1, d_pair_bias) == 328u,
                 "AfmMetalSingleApbBwdDescV1.d_pair_bias offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalSingleApbBwdDescV1, scratch) == 376u,
                 "AfmMetalSingleApbBwdDescV1.scratch offset mismatch");

/* ------------------------------------------------------------------------- */
/* 3. Fused LN + SwiGLU PairTransition Backward                              */
/*    (`afm_metal_pair_swiglu_bwd_v1`)                                       */
/*                                                                           */
/*    Computes gradients for:                                                */
/*      xn = HAS_LN ? LN(x, ln_g, HAS_LN_BIAS ? ln_b : 0, eps) : x           */
/*      y  = (silu(xn @ W_gate^T) * (xn @ W_val^T)) @ W_down^T + b_down      */
/*    Note: `d_x` is the gradient through the SwiGLU+LN branch only and      */
/*    excludes any external residual skip path (caller adds `d_out` to `d_x` */
/*    when `residual == x`).                                                 */
/* ------------------------------------------------------------------------- */
typedef struct AfmMetalPairSwigluBwdDescV1 {
  uint32_t struct_bytes; /* +0  sizeof(AfmMetalPairSwigluBwdDescV1) */
  uint32_t version;      /* +4  AFM_METAL_VERSION */
  uint32_t dtype;        /* +8  FP32, FP16, or BF16 (ln/b_down grads FP32) */
  uint32_t flags;        /* +12 AFM_METAL_PSWIGLU_FLAG_* */
  uint32_t M;            /* +16 Total rows */
  uint32_t C;            /* +20 Model width (1..AFM_METAL_PSWIGLU_MAX_C) */
  uint32_t H;            /* +24 Hidden width (1..AFM_METAL_PSWIGLU_MAX_H) */
  uint32_t chunk_m;      /* +28 0 => auto bounded row chunk */
  float    eps;          /* +32 LayerNorm eps (<= 0 => 1e-5f) */
  uint32_t reserved;     /* +36 */
  AfmMetalSpanV1 x;        /* +40  [M, C] dtype */
  AfmMetalSpanV1 ln_g;     /* +64  [C] FP32 (required if HAS_LN) */
  AfmMetalSpanV1 ln_b;     /* +88  [C] FP32 (opt; unused by backward math) */
  AfmMetalSpanV1 w_gate;   /* +112 [H, C] dtype */
  AfmMetalSpanV1 w_val;    /* +136 [H, C] dtype */
  AfmMetalSpanV1 w_down;   /* +160 [C, H] dtype */
  AfmMetalSpanV1 d_out;    /* +184 [M, C] dtype */
  AfmMetalSpanV1 d_x;      /* +208 [M, C] dtype (opt; excludes residual skip) */
  AfmMetalSpanV1 d_w_gate; /* +232 [H, C] dtype (opt) */
  AfmMetalSpanV1 d_w_val;  /* +256 [H, C] dtype (opt) */
  AfmMetalSpanV1 d_w_down; /* +280 [C, H] dtype (opt) */
  AfmMetalSpanV1 d_b_down; /* +304 [C] FP32 (opt; requires HAS_BIAS_DOWN) */
  AfmMetalSpanV1 d_ln_g;   /* +328 [C] FP32 (opt; requires HAS_LN) */
  AfmMetalSpanV1 d_ln_b;   /* +352 [C] FP32 (opt; requires HAS_LN_BIAS) */
  AfmMetalSpanV1 scratch;  /* +376 Caller-owned workspace (>= scratch_bytes) */
} AfmMetalPairSwigluBwdDescV1;

AFM_METAL_BWD_SA(sizeof(AfmMetalPairSwigluBwdDescV1) == 400u,
                 "AfmMetalPairSwigluBwdDescV1 must be 400 bytes");
AFM_METAL_BWD_SA(offsetof(AfmMetalPairSwigluBwdDescV1, x) == 40u,
                 "AfmMetalPairSwigluBwdDescV1.x offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalPairSwigluBwdDescV1, d_out) == 184u,
                 "AfmMetalPairSwigluBwdDescV1.d_out offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalPairSwigluBwdDescV1, d_x) == 208u,
                 "AfmMetalPairSwigluBwdDescV1.d_x offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalPairSwigluBwdDescV1, d_ln_g) == 328u,
                 "AfmMetalPairSwigluBwdDescV1.d_ln_g offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalPairSwigluBwdDescV1, scratch) == 376u,
                 "AfmMetalPairSwigluBwdDescV1.scratch offset mismatch");

/* ------------------------------------------------------------------------- */
/* 4. Full Quarter-Blocked Triangle Multiplication Backward                  */
/*    (`afm_metal_trimul_bwd_v1`)                                            */
/*                                                                           */
/*    Exact backward for `afm_metal_trimul_full_v1` (Outgoing or Incoming).  */
/*    When AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL is set, `d_z_in` includes */
/*    the direct residual skip gradient (`d_z_in = d_z_branch + d_out`).     */
/* ------------------------------------------------------------------------- */
typedef struct AfmMetalTriMulBwdDescV1 {
  uint32_t struct_bytes; /* +0  sizeof(AfmMetalTriMulBwdDescV1) */
  uint32_t version;      /* +4  AFM_METAL_VERSION */
  uint32_t dtype;        /* +8  FP32, FP16, or BF16 (LN/mask/d_ln always FP32) */
  uint32_t flags;        /* +12 AFM_METAL_TRIMUL_FULL_FLAG_* */
  uint32_t B;            /* +16 Batch size */
  uint32_t L;            /* +20 Sequence length */
  uint32_t C;            /* +24 Pair channel width */
  uint32_t Cm;           /* +28 Contraction channel width */
  uint32_t c_chunk;      /* +32 0 => auto (quarter-blocked for L>=256 && Cm>=64) */
  uint32_t reserved;     /* +36 */
  float    eps_in;       /* +40 <= 0 => 1e-5f */
  float    eps_out;      /* +44 <= 0 => 1e-5f */
  AfmMetalSpanV1 z_in;       /* +48  [B, L, L, C] dtype */
  AfmMetalSpanV1 mask;       /* +72  [B, L, L] FP32 (opt; 0=masked, !=0=valid) */
  AfmMetalSpanV1 ln_in_g;    /* +96  [C] FP32 (required if HAS_IN_LN) */
  AfmMetalSpanV1 ln_in_b;    /* +120 [C] FP32 (required if HAS_IN_LN_BIAS) */
  AfmMetalSpanV1 w_a;        /* +144 [Cm, C] dtype */
  AfmMetalSpanV1 w_ga;       /* +168 [Cm, C] dtype */
  AfmMetalSpanV1 w_b;        /* +192 [Cm, C] dtype */
  AfmMetalSpanV1 w_gb;       /* +216 [Cm, C] dtype */
  AfmMetalSpanV1 ln_out_g;   /* +240 [Cm] FP32 (required if HAS_OUT_LN) */
  AfmMetalSpanV1 ln_out_b;   /* +264 [Cm] FP32 (required if HAS_OUT_LN_BIAS) */
  AfmMetalSpanV1 w_out;      /* +288 [C, Cm] dtype */
  AfmMetalSpanV1 w_g;        /* +312 [C, C] dtype */
  AfmMetalSpanV1 d_out;      /* +336 [B, L, L, C] dtype */
  AfmMetalSpanV1 d_z_in;     /* +360 [B, L, L, C] dtype (opt; +d_out if HAS_RESIDUAL) */
  AfmMetalSpanV1 d_w_a;      /* +384 [Cm, C] dtype (opt) */
  AfmMetalSpanV1 d_w_ga;     /* +408 [Cm, C] dtype (opt) */
  AfmMetalSpanV1 d_w_b;      /* +432 [Cm, C] dtype (opt) */
  AfmMetalSpanV1 d_w_gb;     /* +456 [Cm, C] dtype (opt) */
  AfmMetalSpanV1 d_w_out;    /* +480 [C, Cm] dtype (opt) */
  AfmMetalSpanV1 d_w_g;      /* +504 [C, C] dtype (opt) */
  AfmMetalSpanV1 d_ln_in_g;  /* +528 [C] FP32 (opt; requires HAS_IN_LN) */
  AfmMetalSpanV1 d_ln_in_b;  /* +552 [C] FP32 (opt; requires HAS_IN_LN_BIAS) */
  AfmMetalSpanV1 d_ln_out_g; /* +576 [Cm] FP32 (opt; requires HAS_OUT_LN) */
  AfmMetalSpanV1 d_ln_out_b; /* +600 [Cm] FP32 (opt; requires HAS_OUT_LN_BIAS) */
  AfmMetalSpanV1 scratch;    /* +624 Caller-owned workspace (>= scratch_bytes) */
} AfmMetalTriMulBwdDescV1;

AFM_METAL_BWD_SA(sizeof(AfmMetalTriMulBwdDescV1) == 648u,
                 "AfmMetalTriMulBwdDescV1 must be 648 bytes");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriMulBwdDescV1, z_in) == 48u,
                 "AfmMetalTriMulBwdDescV1.z_in offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriMulBwdDescV1, d_out) == 336u,
                 "AfmMetalTriMulBwdDescV1.d_out offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriMulBwdDescV1, d_z_in) == 360u,
                 "AfmMetalTriMulBwdDescV1.d_z_in offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriMulBwdDescV1, d_w_a) == 384u,
                 "AfmMetalTriMulBwdDescV1.d_w_a offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriMulBwdDescV1, d_ln_in_g) == 528u,
                 "AfmMetalTriMulBwdDescV1.d_ln_in_g offset mismatch");
AFM_METAL_BWD_SA(offsetof(AfmMetalTriMulBwdDescV1, scratch) == 624u,
                 "AfmMetalTriMulBwdDescV1.scratch offset mismatch");

/* ------------------------------------------------------------------------- */
/* Exported C-ABI Entry Points (9 symbols)                                   */
/* ------------------------------------------------------------------------- */
AFM_METAL_EXPORT const char *afm_metal_bwd_last_error_v1(void);

AFM_METAL_EXPORT uint64_t afm_metal_triattn_bwd_scratch_bytes_v1(
    const AfmMetalTriAttnBwdDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_triattn_bwd_v1(
    void *encoder_obj,
    const AfmMetalTriAttnBwdDescV1 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_single_apb_bwd_scratch_bytes_v1(
    const AfmMetalSingleApbBwdDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_single_apb_bwd_v1(
    void *encoder_obj,
    const AfmMetalSingleApbBwdDescV1 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_pair_swiglu_bwd_scratch_bytes_v1(
    const AfmMetalPairSwigluBwdDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_pair_swiglu_bwd_v1(
    void *encoder_obj,
    const AfmMetalPairSwigluBwdDescV1 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_trimul_bwd_scratch_bytes_v1(
    const AfmMetalTriMulBwdDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_trimul_bwd_v1(
    void *encoder_obj,
    const AfmMetalTriMulBwdDescV1 *desc);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_METAL_BWD_V1_H_ */
