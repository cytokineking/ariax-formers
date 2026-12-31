/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Framework-agnostic C99 ABI for the native Apple Silicon Metal Wave 3B
 * diffusion, windowed atom attention, Horn Jacobi alignment, and EDM sampling
 * engine (`afm_metal_diffusion.mm`).
 *
 * Architectural invariants:
 *   - Pure C99 / C++20 standalone header: includes only "afm_metal_v1.h"
 *     (ZERO Metal/Foundation/PyTorch/JAX/MLX/PJRT/CUDA headers).
 *   - All weight spans are [out_features, in_features] row-major in `dtype`
 *     (matching PyTorch nn.Linear.weight).
 *   - LayerNorm gamma/beta spans are FP32; masks, LSE, Horn coordinates /
 *     rotations / translations, and EDM buffers are strictly IEEE-FP32.
 *   - Dispatch entry points encode onto the caller-borrowed opaque
 *     id<MTLComputeCommandEncoder> and NEVER commit, endEncoding, or wait.
 */
#ifndef AFM_METAL_DIFFUSION_V1_H_
#define AFM_METAL_DIFFUSION_V1_H_

#include "afm_metal_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
#define AFM_METAL_DIFF_SA(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_METAL_DIFF_SA(cond, msg) _Static_assert((cond), msg)
#else
#define AFM_METAL_DIFF_CAT_IMPL(a, b) a##b
#define AFM_METAL_DIFF_CAT(a, b) AFM_METAL_DIFF_CAT_IMPL(a, b)
#define AFM_METAL_DIFF_SA(cond, msg) \
  typedef char AFM_METAL_DIFF_CAT(afm_metal_diff_sa_, __LINE__)[(cond) ? 1 : -1]
#endif

/* ------------------------------------------------------------------------- */
/* 1. Fused Adaptive LayerNorm (`afm_metal_adaln_v1`)                        */
/*    x_norm = LN_no_affine(x)                                               */
/*    Fused mode:                                                            */
/*      s_norm = HAS_S_LN ? LN(s_cond, s_ln_g, s_ln_b?) : s_cond             */
/*      scale  = sigmoid(s_norm @ w_s^T + b_s?)                              */
/*      shift  = s_norm @ w_b^T + b_b?                                       */
/*    Preprojected mode (`AFM_METAL_ADALN_FLAG_PREPROJECTED`):               */
/*      scale  = SCALE_SIGMOID ? sigmoid(desc->scale) : desc->scale          */
/*      shift  = desc->shift                                                 */
/*    out = scale * x_norm + shift                                           */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_ADALN_FLAG_PREPROJECTED  (1u << 0)
#define AFM_METAL_ADALN_FLAG_HAS_S_LN      (1u << 1)
#define AFM_METAL_ADALN_FLAG_HAS_S_LN_BIAS (1u << 2)
#define AFM_METAL_ADALN_FLAG_HAS_B_S       (1u << 3)
#define AFM_METAL_ADALN_FLAG_HAS_B_B       (1u << 4)
#define AFM_METAL_ADALN_FLAG_SCALE_SIGMOID (1u << 5)
#define AFM_METAL_ADALN_FLAG_VALID_MASK    0x3Fu

typedef struct AfmMetalAdaLnDescV1 {
  uint32_t struct_bytes;   /* +0   sizeof(AfmMetalAdaLnDescV1) */
  uint32_t version;        /* +4   AFM_METAL_VERSION */
  uint32_t dtype;          /* +8   FP32, FP16, or BF16 (s_ln_g/b always FP32) */
  uint32_t flags;          /* +12  AFM_METAL_ADALN_FLAG_* */
  uint32_t M;              /* +16  Total rows (e.g. B * L) */
  uint32_t C;              /* +20  Width of x / scale / shift / out */
  uint32_t C_s;            /* +24  Width of s_cond (0 allowed in PREPROJECTED mode) */
  float    eps_x;          /* +28  LN(x) eps (<= 0 => 1e-5f) */
  float    eps_s;          /* +32  LN(s_cond) eps (<= 0 => 1e-5f) */
  uint32_t reserved;       /* +36 */
  AfmMetalSpanV1 x;        /* +40  [M, C] dtype */
  AfmMetalSpanV1 s_cond;   /* +64  [M, C_s] dtype (fused mode) */
  AfmMetalSpanV1 s_ln_g;   /* +88  [C_s] FP32 (optional if !HAS_S_LN) */
  AfmMetalSpanV1 s_ln_b;   /* +112 [C_s] FP32 (optional if !HAS_S_LN_BIAS) */
  AfmMetalSpanV1 w_s;      /* +136 [C, C_s] dtype (fused mode) */
  AfmMetalSpanV1 b_s;      /* +160 [C] dtype (optional) */
  AfmMetalSpanV1 w_b;      /* +184 [C, C_s] dtype (fused mode) */
  AfmMetalSpanV1 b_b;      /* +208 [C] dtype (optional) */
  AfmMetalSpanV1 scale;    /* +232 [M, C] dtype (PREPROJECTED mode) */
  AfmMetalSpanV1 shift;    /* +256 [M, C] dtype (PREPROJECTED mode) */
  AfmMetalSpanV1 out;      /* +280 [M, C] dtype (may exact-alias x) */
  AfmMetalSpanV1 scratch;  /* +304 Caller 256B-aligned workspace (0 in PREPROJECTED mode) */
} AfmMetalAdaLnDescV1;

AFM_METAL_DIFF_SA(sizeof(AfmMetalAdaLnDescV1) == 328u,
                  "AfmMetalAdaLnDescV1 must be exactly 328 bytes");
AFM_METAL_DIFF_SA(offsetof(AfmMetalAdaLnDescV1, x) == 40u,
                  "AfmMetalAdaLnDescV1.x offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalAdaLnDescV1, scale) == 232u,
                  "AfmMetalAdaLnDescV1.scale offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalAdaLnDescV1, out) == 280u,
                  "AfmMetalAdaLnDescV1.out offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalAdaLnDescV1, scratch) == 304u,
                  "AfmMetalAdaLnDescV1.scratch offset");

/* ------------------------------------------------------------------------- */
/* 2. ConditionedTransitionBlock (`afm_metal_cond_trans_v1`)                 */
/*    a_adaln  = AdaLN(a, s_cond)                                            */
/*    h        = silu(a_adaln @ w_gate^T) * (a_adaln @ w_val^T)              */
/*    out_proj = h @ w_down^T + b_down?                                      */
/*    gate     = sigmoid(s_cond @ w_out_gate^T + b_out_gate?) (raw s_cond!)  */
/*    out      = (ADD_RESIDUAL ? a : 0) + gate * out_proj                    */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_CTRANS_FLAG_ADD_RESIDUAL   (1u << 0)
#define AFM_METAL_CTRANS_FLAG_HAS_S_LN       (1u << 1)
#define AFM_METAL_CTRANS_FLAG_HAS_S_LN_BIAS  (1u << 2)
#define AFM_METAL_CTRANS_FLAG_HAS_B_S        (1u << 3)
#define AFM_METAL_CTRANS_FLAG_HAS_B_B        (1u << 4)
#define AFM_METAL_CTRANS_FLAG_HAS_B_OUT_GATE (1u << 5)
#define AFM_METAL_CTRANS_FLAG_HAS_B_DOWN     (1u << 6)
#define AFM_METAL_CTRANS_FLAG_VALID_MASK     0x7Fu

typedef struct AfmMetalCondTransDescV1 {
  uint32_t struct_bytes;       /* +0   sizeof(AfmMetalCondTransDescV1) */
  uint32_t version;            /* +4   AFM_METAL_VERSION */
  uint32_t dtype;              /* +8   FP32, FP16, or BF16 (s_ln_g/b always FP32) */
  uint32_t flags;              /* +12  AFM_METAL_CTRANS_FLAG_* */
  uint32_t M;                  /* +16  Total rows (B * L) */
  uint32_t C;                  /* +20  Activation width */
  uint32_t C_s;                /* +24  Conditioning width */
  uint32_t H;                  /* +28  SwiGLU hidden width */
  float    eps_a;              /* +32  LN(a) eps (<= 0 => 1e-5f) */
  float    eps_s;              /* +36  LN(s_cond) eps (<= 0 => 1e-5f) */
  AfmMetalSpanV1 a;            /* +40  [M, C] dtype */
  AfmMetalSpanV1 s_cond;       /* +64  [M, C_s] dtype */
  AfmMetalSpanV1 s_ln_g;       /* +88  [C_s] FP32 (optional) */
  AfmMetalSpanV1 s_ln_b;       /* +112 [C_s] FP32 (optional) */
  AfmMetalSpanV1 w_s;          /* +136 [C, C_s] dtype */
  AfmMetalSpanV1 b_s;          /* +160 [C] dtype (optional) */
  AfmMetalSpanV1 w_b;          /* +184 [C, C_s] dtype */
  AfmMetalSpanV1 b_b;          /* +208 [C] dtype (optional) */
  AfmMetalSpanV1 w_gate;       /* +232 [H, C] dtype */
  AfmMetalSpanV1 w_val;        /* +256 [H, C] dtype */
  AfmMetalSpanV1 w_down;       /* +280 [C, H] dtype */
  AfmMetalSpanV1 b_down;       /* +304 [C] dtype (optional) */
  AfmMetalSpanV1 w_out_gate;   /* +328 [C, C_s] dtype */
  AfmMetalSpanV1 b_out_gate;   /* +352 [C] dtype (optional) */
  AfmMetalSpanV1 out;          /* +376 [M, C] dtype (may exact-alias a) */
  AfmMetalSpanV1 scratch;      /* +400 256B-aligned workspace (>= scratch_bytes) */
} AfmMetalCondTransDescV1;

AFM_METAL_DIFF_SA(sizeof(AfmMetalCondTransDescV1) == 424u,
                  "AfmMetalCondTransDescV1 must be exactly 424 bytes");
AFM_METAL_DIFF_SA(offsetof(AfmMetalCondTransDescV1, a) == 40u,
                  "AfmMetalCondTransDescV1.a offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalCondTransDescV1, w_gate) == 232u,
                  "AfmMetalCondTransDescV1.w_gate offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalCondTransDescV1, out) == 376u,
                  "AfmMetalCondTransDescV1.out offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalCondTransDescV1, scratch) == 400u,
                  "AfmMetalCondTransDescV1.scratch offset");

/* ------------------------------------------------------------------------- */
/* 3. Windowed Atom & Sliding-Window Attention (`afm_metal_atom_window_attn_v1`) */
/*    Mode A (default, SLIDING_WINDOW unset):                                */
/*      Block-local W_q x W_k (W_q in 1..64, W_k in 1..256):                 */
/*      q/gate/out: [B, N_win, W_q, H, D]                                    */
/*      k/v:        [B, N_win, W_k, H, D]                                    */
/*      pair_bias:  [B, N_win, W_q, W_k, H] (or [B, N_win, H, W_q, W_k] BHQK) */
/*      mask:       [B, N_win, W_k] FP32 (> 0 valid)                         */
/*      lse:        [B, N_win, W_q, H] FP32 (natural log, -INF all-masked)   */
/*    Mode B (SLIDING_WINDOW set, e.g. BioEmu2 +/-64):                       */
/*      q/k/v/gate/out: [B, L, H, D], attends j in [i-R, i+R] clamped [0, L) */
/*      pair_bias:      [B, L, L, H] (or [B, H, L, L] when BIAS_BHQK set)    */
/*      mask:           [B, L] FP32 (> 0 valid)                              */
/*      lse:            [B, L, H] FP32                                       */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_AWATTN_FLAG_SLIDING_WINDOW (1u << 0)
#define AFM_METAL_AWATTN_FLAG_HAS_BIAS       (1u << 1)
#define AFM_METAL_AWATTN_FLAG_BIAS_BHQK      (1u << 2)
#define AFM_METAL_AWATTN_FLAG_HAS_MASK       (1u << 3)
#define AFM_METAL_AWATTN_FLAG_HAS_GATE       (1u << 4)
#define AFM_METAL_AWATTN_FLAG_WRITE_LSE      (1u << 5)
#define AFM_METAL_AWATTN_FLAG_VALID_MASK     0x3Fu

typedef struct AfmMetalAtomWindowAttnDescV1 {
  uint32_t struct_bytes;     /* +0   sizeof(AfmMetalAtomWindowAttnDescV1) */
  uint32_t version;          /* +4   AFM_METAL_VERSION */
  uint32_t dtype;            /* +8   FP32, FP16, or BF16 (mask/lse always FP32) */
  uint32_t flags;            /* +12  AFM_METAL_AWATTN_FLAG_* */
  uint32_t B;                /* +16  Batch size */
  uint32_t N_win;            /* +20  Block-local window count (ignored in SWA) */
  uint32_t W_q;              /* +24  Block-local query window (1..64) */
  uint32_t W_k;              /* +28  Block-local key window (1..256) */
  uint32_t L;                /* +32  SWA sequence length (ignored in block-local) */
  uint32_t window_radius;    /* +36  SWA radius R (attends [i-R, i+R]) */
  uint32_t H;                /* +40  Heads (1..32) */
  uint32_t D;                /* +44  Head dim (1..128) */
  float    scale;            /* +48  0.0f => 1.0f / sqrt(D) */
  uint32_t reserved;         /* +52 */
  AfmMetalSpanV1 q;          /* +56 */
  AfmMetalSpanV1 k;          /* +80 */
  AfmMetalSpanV1 v;          /* +104 */
  AfmMetalSpanV1 pair_bias;  /* +128 optional */
  AfmMetalSpanV1 mask;       /* +152 optional FP32 */
  AfmMetalSpanV1 gate;       /* +176 optional sigmoid gate */
  AfmMetalSpanV1 out;        /* +200 */
  AfmMetalSpanV1 lse;        /* +224 optional FP32 */
} AfmMetalAtomWindowAttnDescV1;

AFM_METAL_DIFF_SA(sizeof(AfmMetalAtomWindowAttnDescV1) == 248u,
                  "AfmMetalAtomWindowAttnDescV1 must be exactly 248 bytes");
AFM_METAL_DIFF_SA(offsetof(AfmMetalAtomWindowAttnDescV1, q) == 56u,
                  "AfmMetalAtomWindowAttnDescV1.q offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalAtomWindowAttnDescV1, out) == 200u,
                  "AfmMetalAtomWindowAttnDescV1.out offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalAtomWindowAttnDescV1, lse) == 224u,
                  "AfmMetalAtomWindowAttnDescV1.lse offset");

/* ------------------------------------------------------------------------- */
/* 4. Single-Encoder N-Block DiffusionTransformer                            */
/*    (`afm_metal_diff_transformer_v1`)                                      */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_DTRANS_FLAG_HAS_Z            (1u << 0) /* project bias from z[B,L,L,C_z] per block */
#define AFM_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS (1u << 1) /* read hoisted bias[B,n_blocks,...] */
#define AFM_METAL_DTRANS_FLAG_BIAS_BHLL        (1u << 2) /* hoisted bias is [B,n_blocks,H,L,L] else [B,n_blocks,L,L,H] */
#define AFM_METAL_DTRANS_FLAG_HAS_SEQ_MASK     (1u << 3) /* seq_mask[B,L] FP32 (> 0 valid) */
#define AFM_METAL_DTRANS_FLAG_VALID_MASK       0x0Fu

typedef struct AfmMetalDiffTransformerBlockV1 {
  /* Attention AdaLN */
  AfmMetalSpanV1 attn_s_ln_g;   /* +0   [C_s] FP32 (optional) */
  AfmMetalSpanV1 attn_s_ln_b;   /* +24  [C_s] FP32 (optional) */
  AfmMetalSpanV1 attn_w_s;      /* +48  [C_a, C_s] dtype */
  AfmMetalSpanV1 attn_b_s;      /* +72  [C_a] dtype (optional) */
  AfmMetalSpanV1 attn_w_b;      /* +96  [C_a, C_s] dtype */
  AfmMetalSpanV1 attn_b_b;      /* +120 [C_a] dtype (optional) */
  /* Pair bias projection (used iff HAS_Z) */
  AfmMetalSpanV1 z_ln_g;        /* +144 [C_z] FP32 (optional) */
  AfmMetalSpanV1 z_ln_b;        /* +168 [C_z] FP32 (optional) */
  AfmMetalSpanV1 w_pb;          /* +192 [H, C_z] dtype (required iff HAS_Z) */
  /* Single APB projections + output gate */
  AfmMetalSpanV1 w_q;           /* +216 [H*D, C_a] dtype */
  AfmMetalSpanV1 b_q;           /* +240 [H*D] dtype (optional) */
  AfmMetalSpanV1 w_k;           /* +264 [H*D, C_a] dtype */
  AfmMetalSpanV1 w_v;           /* +288 [H*D, C_a] dtype */
  AfmMetalSpanV1 w_g;           /* +312 [H*D, C_a] dtype (optional attention gate) */
  AfmMetalSpanV1 w_o;           /* +336 [C_a, H*D] dtype */
  AfmMetalSpanV1 b_o;           /* +360 [C_a] dtype (optional) */
  AfmMetalSpanV1 w_ag;          /* +384 [C_a, C_s] dtype (attn residual sigmoid gate on raw s) */
  AfmMetalSpanV1 b_ag;          /* +408 [C_a] dtype (optional) */
  /* ConditionedTransitionBlock */
  AfmMetalSpanV1 ffn_s_ln_g;    /* +432 [C_s] FP32 (optional) */
  AfmMetalSpanV1 ffn_s_ln_b;    /* +456 [C_s] FP32 (optional) */
  AfmMetalSpanV1 ffn_w_s;       /* +480 [C_a, C_s] dtype */
  AfmMetalSpanV1 ffn_b_s;       /* +504 [C_a] dtype (optional) */
  AfmMetalSpanV1 ffn_w_b;       /* +528 [C_a, C_s] dtype */
  AfmMetalSpanV1 ffn_b_b;       /* +552 [C_a] dtype (optional) */
  AfmMetalSpanV1 ffn_w_gate;    /* +576 [H_ff, C_a] dtype */
  AfmMetalSpanV1 ffn_w_val;     /* +600 [H_ff, C_a] dtype */
  AfmMetalSpanV1 ffn_w_down;    /* +624 [C_a, H_ff] dtype */
  AfmMetalSpanV1 ffn_b_down;    /* +648 [C_a] dtype (optional) */
  AfmMetalSpanV1 ffn_w_tg;      /* +672 [C_a, C_s] dtype (FFN residual sigmoid gate on raw s) */
  AfmMetalSpanV1 ffn_b_tg;      /* +696 [C_a] dtype (optional) */
} AfmMetalDiffTransformerBlockV1;

AFM_METAL_DIFF_SA(sizeof(AfmMetalDiffTransformerBlockV1) == 720u,
                  "AfmMetalDiffTransformerBlockV1 must be exactly 720 bytes");
AFM_METAL_DIFF_SA(offsetof(AfmMetalDiffTransformerBlockV1, z_ln_g) == 144u,
                  "AfmMetalDiffTransformerBlockV1.z_ln_g offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalDiffTransformerBlockV1, w_q) == 216u,
                  "AfmMetalDiffTransformerBlockV1.w_q offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalDiffTransformerBlockV1, ffn_s_ln_g) == 432u,
                  "AfmMetalDiffTransformerBlockV1.ffn_s_ln_g offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalDiffTransformerBlockV1, ffn_b_tg) == 696u,
                  "AfmMetalDiffTransformerBlockV1.ffn_b_tg offset");

typedef struct AfmMetalDiffTransformerDescV1 {
  uint32_t struct_bytes;  /* +0   sizeof(AfmMetalDiffTransformerDescV1) */
  uint32_t version;       /* +4   AFM_METAL_VERSION */
  uint32_t dtype;         /* +8   FP32, FP16, or BF16 (LN params/mask always FP32) */
  uint32_t flags;         /* +12  AFM_METAL_DTRANS_FLAG_* */
  uint32_t B;             /* +16 */
  uint32_t L;             /* +20 */
  uint32_t C_a;           /* +24  Token activation width */
  uint32_t C_s;           /* +28  Conditioning width */
  uint32_t C_z;           /* +32  Pair width (used iff HAS_Z) */
  uint32_t H;             /* +36  Heads (1..32) */
  uint32_t D;             /* +40  Head dim (1..128) */
  uint32_t H_ff;          /* +44  CondTrans SwiGLU hidden dim */
  uint32_t n_blocks;      /* +48 */
  uint32_t reserved0;     /* +52 */
  float    eps_a;         /* +56  LN(a) eps (<= 0 => 1e-5f) */
  float    eps_s;         /* +60  LN(s) / LN(z) eps (<= 0 => 1e-5f) */
  float    scale;         /* +64  Attention scale (0.0f => 1.0f / sqrt(D)) */
  uint32_t reserved1;     /* +68 */
  const AfmMetalDiffTransformerBlockV1 *blocks; /* +72 array[n_blocks] */
  AfmMetalSpanV1 a_inout;   /* +80  [B, L, C_a] updated in-place */
  AfmMetalSpanV1 s_cond;    /* +104 [B, L, C_s] */
  AfmMetalSpanV1 z_or_bias; /* +128 z[B,L,L,C_z] (HAS_Z) or hoisted bias[B,n_blocks,...] */
  AfmMetalSpanV1 seq_mask;  /* +152 [B, L] FP32 (optional) */
  AfmMetalSpanV1 workspace; /* +176 256B-aligned stage-aliased scratch */
} AfmMetalDiffTransformerDescV1;

AFM_METAL_DIFF_SA(sizeof(AfmMetalDiffTransformerDescV1) == 200u,
                  "AfmMetalDiffTransformerDescV1 must be exactly 200 bytes");
AFM_METAL_DIFF_SA(offsetof(AfmMetalDiffTransformerDescV1, blocks) == 72u,
                  "AfmMetalDiffTransformerDescV1.blocks offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalDiffTransformerDescV1, a_inout) == 80u,
                  "AfmMetalDiffTransformerDescV1.a_inout offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalDiffTransformerDescV1, workspace) == 176u,
                  "AfmMetalDiffTransformerDescV1.workspace offset");

/* ------------------------------------------------------------------------- */
/* 5. Strict IEEE-FP32 Horn 4x4 Quaternion Jacobi Rigid Alignment            */
/*    (`afm_metal_horn_align_v1`)                                            */
/*    Column-vector convention:                                              */
/*      x_aligned[b, i] = R[b] @ (x_src[b, i] - mu_src[b]) + mu_dst[b]       */
/*                      = R[b] @ x_src[b, i] + trans[b],  det(R[b]) == +1    */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_HORN_FLAG_HAS_WEIGHTS (1u << 0)
#define AFM_METAL_HORN_FLAG_WRITE_ROT   (1u << 1)
#define AFM_METAL_HORN_FLAG_WRITE_TRANS (1u << 2)
#define AFM_METAL_HORN_FLAG_VALID_MASK  0x07u

typedef struct AfmMetalHornAlignDescV1 {
  uint32_t struct_bytes;    /* +0   sizeof(AfmMetalHornAlignDescV1) */
  uint32_t version;         /* +4   AFM_METAL_VERSION */
  uint32_t dtype;           /* +8   Must be AFM_METAL_DTYPE_FP32 */
  uint32_t flags;           /* +12  AFM_METAL_HORN_FLAG_* */
  uint32_t B;               /* +16  Batch size */
  uint32_t N;               /* +20  Points per cloud */
  uint32_t reserved0;       /* +24 */
  uint32_t reserved1;       /* +28 */
  AfmMetalSpanV1 x_src;     /* +32  [B, N, 3] FP32 */
  AfmMetalSpanV1 x_dst;     /* +56  [B, N, 3] FP32 */
  AfmMetalSpanV1 weights;   /* +80  [B, N] FP32 (optional, >= 0) */
  AfmMetalSpanV1 x_aligned; /* +104 [B, N, 3] FP32 (may exact-alias x_src) */
  AfmMetalSpanV1 rot_out;   /* +128 [B, 3, 3] FP32 (optional, row-major R) */
  AfmMetalSpanV1 trans_out; /* +152 [B, 3] FP32 (optional) */
} AfmMetalHornAlignDescV1;

AFM_METAL_DIFF_SA(sizeof(AfmMetalHornAlignDescV1) == 176u,
                  "AfmMetalHornAlignDescV1 must be exactly 176 bytes");
AFM_METAL_DIFF_SA(offsetof(AfmMetalHornAlignDescV1, x_src) == 32u,
                  "AfmMetalHornAlignDescV1.x_src offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalHornAlignDescV1, x_aligned) == 104u,
                  "AfmMetalHornAlignDescV1.x_aligned offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalHornAlignDescV1, trans_out) == 152u,
                  "AfmMetalHornAlignDescV1.trans_out offset");

/* ------------------------------------------------------------------------- */
/* 6. Strict IEEE-FP32 ThreeFry4x32-10 + Box-Muller + EDM Sampling Step      */
/*    (`afm_metal_edm_step_v1`)                                              */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_EDM_FLAG_HAS_SCHED_BUF (1u << 0) /* read t, t_next from sigma_sched[step_idx_buf] */
#define AFM_METAL_EDM_FLAG_USE_THREEFRY  (1u << 1) /* GPU ThreeFry4x32-10 + Box-Muller N(0,1) RNG */
#define AFM_METAL_EDM_FLAG_DO_PRE_SCALE  (1u << 2) /* output c_in * x_hat when !DO_EULER_STEP */
#define AFM_METAL_EDM_FLAG_DO_POST_SCALE (1u << 3) /* x_den = c_skip * x_hat + c_out * x_denoised */
#define AFM_METAL_EDM_FLAG_DO_EULER_STEP (1u << 4) /* x_out = x_hat + step_scale*(t_next-t_hat)*(x_hat-x_den)/t_hat */
#define AFM_METAL_EDM_FLAG_HEUN_CORRECT  (1u << 5) /* 2nd-order Heun update (requires DO_EULER_STEP) */
#define AFM_METAL_EDM_FLAG_GAMMA_ON_NEXT (1u << 6) /* apply gamma_min threshold on t_next instead of t */
#define AFM_METAL_EDM_FLAG_WRITE_T_HAT   (1u << 7) /* write scalar t_hat to t_hat_out[0] */
#define AFM_METAL_EDM_FLAG_VALID_MASK    0xFFu

typedef struct AfmMetalEdmStepDescV1 {
  uint32_t struct_bytes;          /* +0   sizeof(AfmMetalEdmStepDescV1) */
  uint32_t version;               /* +4   AFM_METAL_VERSION */
  uint32_t dtype;                 /* +8   Must be AFM_METAL_DTYPE_FP32 */
  uint32_t flags;                 /* +12  AFM_METAL_EDM_FLAG_* */
  uint32_t n_elems;               /* +16  Total scalar FP32 elements (e.g. B*N*3) */
  uint32_t step_idx;              /* +20  Step index when !HAS_SCHED_BUF */
  uint32_t seed_k0;               /* +24  ThreeFry4x32-10 key[0] */
  uint32_t seed_k1;               /* +28  ThreeFry4x32-10 key[1] */
  uint32_t rng_stream;            /* +32  ThreeFry4x32-10 counter[1] stream tag */
  uint32_t reserved0;             /* +36 */
  float    t;                     /* +40  Current noise level when !HAS_SCHED_BUF */
  float    t_next;                /* +44  Next noise level when !HAS_SCHED_BUF */
  float    gamma0;                /* +48  Stochastic churn gamma0 */
  float    gamma_min;             /* +52  Churn threshold gamma_min */
  float    noise_scale;           /* +56  Noise scale multiplier */
  float    step_scale;            /* +60  Euler/Heun step scale multiplier */
  float    sigma_data;            /* +64  EDM sigma_data (<= 0 disables c_in/c_skip/c_out) */
  uint32_t reserved1;             /* +68 */
  AfmMetalSpanV1 x;               /* +72  [n_elems] FP32 input state (or x_hat in post step) */
  AfmMetalSpanV1 x_denoised;      /* +96  [n_elems] FP32 (optional unless POST_SCALE/EULER) */
  AfmMetalSpanV1 x_euler;         /* +120 [n_elems] FP32 (optional unless HEUN_CORRECT) */
  AfmMetalSpanV1 x_denoised_next; /* +144 [n_elems] FP32 (optional unless HEUN_CORRECT) */
  AfmMetalSpanV1 noise;           /* +168 [n_elems] FP32 (optional external eps if !USE_THREEFRY) */
  AfmMetalSpanV1 sigma_sched;     /* +192 [>= step_idx + 2] FP32 (required if HAS_SCHED_BUF) */
  AfmMetalSpanV1 step_idx_buf;    /* +216 [1] I32 (required if HAS_SCHED_BUF) */
  AfmMetalSpanV1 x_hat_out;       /* +240 [n_elems] FP32 (optional; writes augmented x_hat) */
  AfmMetalSpanV1 x_out;           /* +264 [n_elems] FP32 (may exact-alias x) */
  AfmMetalSpanV1 t_hat_out;       /* +288 [1] FP32 (required if WRITE_T_HAT) */
} AfmMetalEdmStepDescV1;

AFM_METAL_DIFF_SA(sizeof(AfmMetalEdmStepDescV1) == 312u,
                  "AfmMetalEdmStepDescV1 must be exactly 312 bytes");
AFM_METAL_DIFF_SA(offsetof(AfmMetalEdmStepDescV1, x) == 72u,
                  "AfmMetalEdmStepDescV1.x offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalEdmStepDescV1, x_out) == 264u,
                  "AfmMetalEdmStepDescV1.x_out offset");
AFM_METAL_DIFF_SA(offsetof(AfmMetalEdmStepDescV1, t_hat_out) == 288u,
                  "AfmMetalEdmStepDescV1.t_hat_out offset");

/* ------------------------------------------------------------------------- */
/* Exported C-ABI Entry Points                                               */
/* ------------------------------------------------------------------------- */
AFM_METAL_EXPORT const char *afm_metal_diffusion_last_error_v1(void);

AFM_METAL_EXPORT uint64_t afm_metal_adaln_scratch_bytes_v1(
    const AfmMetalAdaLnDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_adaln_v1(
    void *encoder_obj,
    const AfmMetalAdaLnDescV1 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_cond_trans_scratch_bytes_v1(
    const AfmMetalCondTransDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_cond_trans_v1(
    void *encoder_obj,
    const AfmMetalCondTransDescV1 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_atom_window_attn_scratch_bytes_v1(
    const AfmMetalAtomWindowAttnDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_atom_window_attn_v1(
    void *encoder_obj,
    const AfmMetalAtomWindowAttnDescV1 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_diff_transformer_scratch_bytes_v1(
    const AfmMetalDiffTransformerDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_diff_transformer_v1(
    void *encoder_obj,
    const AfmMetalDiffTransformerDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_horn_align_v1(
    void *encoder_obj,
    const AfmMetalHornAlignDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_edm_step_v1(
    void *encoder_obj,
    const AfmMetalEdmStepDescV1 *desc);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_METAL_DIFFUSION_V1_H_ */
