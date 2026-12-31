/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Framework-agnostic C99 ABI for native Apple Silicon Metal Wave 3A
 * MSA Module & Template Pair Stack engines:
 *   1. OuterProductMean (`afm_metal_opm_v1`)
 *   2. AF3 Pair-Weighted Averaging with Head-Gating (`afm_metal_msa_pwa_v1`)
 *   3. AF2 MSA Row Attention w/ Pair Bias & Strided Col Attention
 *      (`afm_metal_msa_attn_v1`)
 *   4. Single-encoder N-block AF3 MsaModule Stack (`afm_metal_msa_stack_v1`)
 *   5. Single-encoder C_t TemplatePairStack (`afm_metal_template_stack_v1`)
 *
 * Architectural invariants:
 *   - Pure C99 / C++20 standalone header: includes only
 *     "afm_metal_pairformer_v1.h" (transitively "afm_metal_v1.h").
 *     ZERO Metal/Foundation/ObjC/PyTorch/JAX/CUDA headers.
 *   - All linear weight spans are [out_features, in_features] row-major in
 *     `dtype` (matching PyTorch nn.Linear.weight).
 *   - All LayerNorm gamma/beta and mask spans are FP32.
 *   - All optional linear biases are `dtype` [out_features] (except SwiGLU
 *     transition `b_down_or_2`, which is FP32 per afm_metal_v1.h).
 *   - Dispatch entry points encode onto the caller-borrowed opaque
 *     id<MTLComputeCommandEncoder> and NEVER commit, endEncoding, or wait.
 */
#ifndef AFM_METAL_MSA_V1_H_
#define AFM_METAL_MSA_V1_H_

#include "afm_metal_pairformer_v1.h"

#if defined(__cplusplus)
#define AFM_METAL_MSA_SA(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_METAL_MSA_SA(cond, msg) _Static_assert((cond), msg)
#else
#define AFM_METAL_MSA_CAT_IMPL(a, b) a##b
#define AFM_METAL_MSA_CAT(a, b) AFM_METAL_MSA_CAT_IMPL(a, b)
#define AFM_METAL_MSA_SA(cond, msg) \
  typedef char AFM_METAL_MSA_CAT(afm_metal_msa_sa_, __LINE__)[(cond) ? 1 : -1]
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* 1. OuterProductMean (`afm_metal_opm_v1`)                                  */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_OPM_FLAG_HAS_MSA_MASK    (1u << 0) /* msa_mask[B, S, L] FP32 */
#define AFM_METAL_OPM_FLAG_HAS_PAIR_MASK   (1u << 1) /* pair_mask[B, L, L] FP32 */
#define AFM_METAL_OPM_FLAG_HAS_LN          (1u << 2) /* ln_g[C_m] FP32 */
#define AFM_METAL_OPM_FLAG_HAS_LN_BIAS     (1u << 3) /* ln_b[C_m] FP32 (requires HAS_LN) */
#define AFM_METAL_OPM_FLAG_HAS_BA          (1u << 4) /* b_a[C_o] dtype */
#define AFM_METAL_OPM_FLAG_HAS_BB          (1u << 5) /* b_b[C_o] dtype */
#define AFM_METAL_OPM_FLAG_HAS_BOUT        (1u << 6) /* b_out[C_z] dtype */
#define AFM_METAL_OPM_FLAG_BIAS_AFTER_MEAN (1u << 7) /* 1: (O/n)@W^T+b (AF3); 0: (O@W^T+b)/n (AF2) */
#define AFM_METAL_OPM_FLAG_ADD_RESIDUAL    (1u << 8) /* z_out += opm (in-place safe) */
#define AFM_METAL_OPM_FLAG_VALID_MASK      0x1FFu

typedef struct AfmMetalOpmWeightsV1 {
  AfmMetalSpanV1 ln_g;  /* [C_m] FP32 (optional) */
  AfmMetalSpanV1 ln_b;  /* [C_m] FP32 (optional) */
  AfmMetalSpanV1 w_a;   /* [C_o, C_m] dtype */
  AfmMetalSpanV1 b_a;   /* [C_o] dtype (optional) */
  AfmMetalSpanV1 w_b;   /* [C_o, C_m] dtype */
  AfmMetalSpanV1 b_b;   /* [C_o] dtype (optional) */
  AfmMetalSpanV1 w_out; /* [C_z, C_o * C_o] dtype */
  AfmMetalSpanV1 b_out; /* [C_z] dtype (optional) */
} AfmMetalOpmWeightsV1;

typedef struct AfmMetalOpmDescV1 {
  uint32_t struct_bytes; /* +0  sizeof(AfmMetalOpmDescV1) */
  uint32_t version;      /* +4  AFM_METAL_VERSION */
  uint32_t dtype;        /* +8  FP32, FP16, or BF16 */
  uint32_t flags;        /* +12 AFM_METAL_OPM_FLAG_* */
  uint32_t B;            /* +16 Batch size */
  uint32_t S;            /* +20 MSA depth */
  uint32_t L;            /* +24 Sequence length */
  uint32_t C_m;          /* +28 MSA channel width */
  uint32_t C_o;          /* +32 Outer product channel width (typically 32) */
  uint32_t C_z;          /* +36 Pair channel width */
  uint32_t chunk_s;      /* +40 0 => min(S, 64) for bounded scratch */
  uint32_t reserved;     /* +44 */
  float    eps;          /* +48 LayerNorm eps (<= 0 => 1e-5f) */
  float    opm_eps;      /* +52 Denominator eps (<= 0 => 1e-3f) */
  AfmMetalSpanV1 m;         /* +56  [B, S, L, C_m] dtype */
  AfmMetalSpanV1 msa_mask;  /* +80  [B, S, L] FP32 (optional) */
  AfmMetalSpanV1 pair_mask; /* +104 [B, L, L] FP32 (optional) */
  AfmMetalSpanV1 ln_g;      /* +128 [C_m] FP32 (optional) */
  AfmMetalSpanV1 ln_b;      /* +152 [C_m] FP32 (optional) */
  AfmMetalSpanV1 w_a;       /* +176 [C_o, C_m] dtype */
  AfmMetalSpanV1 b_a;       /* +200 [C_o] dtype (optional) */
  AfmMetalSpanV1 w_b;       /* +224 [C_o, C_m] dtype */
  AfmMetalSpanV1 b_b;       /* +248 [C_o] dtype (optional) */
  AfmMetalSpanV1 w_out;     /* +272 [C_z, C_o * C_o] dtype */
  AfmMetalSpanV1 b_out;     /* +296 [C_z] dtype (optional) */
  AfmMetalSpanV1 z_out;     /* +320 [B, L, L, C_z] dtype (read-modify-write if ADD_RESIDUAL) */
  AfmMetalSpanV1 scratch;   /* +344 Caller-owned workspace (>= opm_scratch_bytes) */
} AfmMetalOpmDescV1;

AFM_METAL_MSA_SA(sizeof(AfmMetalOpmWeightsV1) == 192u,
                 "AfmMetalOpmWeightsV1 must be 192 bytes");
AFM_METAL_MSA_SA(sizeof(AfmMetalOpmDescV1) == 368u,
                 "AfmMetalOpmDescV1 must be 368 bytes");
AFM_METAL_MSA_SA(offsetof(AfmMetalOpmDescV1, m) == 56u,
                 "AfmMetalOpmDescV1.m offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalOpmDescV1, z_out) == 320u,
                 "AfmMetalOpmDescV1.z_out offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalOpmDescV1, scratch) == 344u,
                 "AfmMetalOpmDescV1.scratch offset mismatch");

/* ------------------------------------------------------------------------- */
/* 2. AF3 Pair-Weighted Averaging with Head-Gating (`afm_metal_msa_pwa_v1`)  */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_PWA_FLAG_HAS_SEQ_MASK  (1u << 0) /* seq_mask[B, L] FP32 (> 0 valid) */
#define AFM_METAL_PWA_FLAG_HAS_PAIR_MASK (1u << 1) /* pair_mask[B, L, L] FP32 (> 0 valid) */
#define AFM_METAL_PWA_FLAG_HAS_Z_LN      (1u << 2) /* z_ln_g[C_z] FP32 */
#define AFM_METAL_PWA_FLAG_HAS_Z_LN_BIAS (1u << 3) /* z_ln_b[C_z] FP32 (requires HAS_Z_LN) */
#define AFM_METAL_PWA_FLAG_HAS_M_LN      (1u << 4) /* m_ln_g[C_m] FP32 */
#define AFM_METAL_PWA_FLAG_HAS_M_LN_BIAS (1u << 5) /* m_ln_b[C_m] FP32 (requires HAS_M_LN) */
#define AFM_METAL_PWA_FLAG_HAS_BO        (1u << 6) /* b_o[C_m] dtype */
#define AFM_METAL_PWA_FLAG_ADD_RESIDUAL  (1u << 7) /* m_out += pwa (in-place safe if m_out == m) */
#define AFM_METAL_PWA_FLAG_VALID_MASK    0xFFu

typedef struct AfmMetalMsaPwaWeightsV1 {
  AfmMetalSpanV1 z_ln_g; /* [C_z] FP32 (optional) */
  AfmMetalSpanV1 z_ln_b; /* [C_z] FP32 (optional) */
  AfmMetalSpanV1 w_b;    /* [H, C_z] dtype */
  AfmMetalSpanV1 m_ln_g; /* [C_m] FP32 (optional) */
  AfmMetalSpanV1 m_ln_b; /* [C_m] FP32 (optional) */
  AfmMetalSpanV1 w_v;    /* [H * D, C_m] dtype */
  AfmMetalSpanV1 w_g;    /* [H * D, C_m] dtype */
  AfmMetalSpanV1 w_o;    /* [C_m, H * D] dtype */
  AfmMetalSpanV1 b_o;    /* [C_m] dtype (optional) */
} AfmMetalMsaPwaWeightsV1;

typedef struct AfmMetalMsaPwaDescV1 {
  uint32_t struct_bytes; /* +0  sizeof(AfmMetalMsaPwaDescV1) */
  uint32_t version;      /* +4  AFM_METAL_VERSION */
  uint32_t dtype;        /* +8  FP32, FP16, or BF16 */
  uint32_t flags;        /* +12 AFM_METAL_PWA_FLAG_* */
  uint32_t B;            /* +16 */
  uint32_t S;            /* +20 */
  uint32_t L;            /* +24 */
  uint32_t C_m;          /* +28 */
  uint32_t C_z;          /* +32 */
  uint32_t H;            /* +36 Heads */
  uint32_t D;            /* +40 Head dim */
  uint32_t chunk_s;      /* +44 0 => min(S, 64) row chunk over S */
  float    eps;          /* +48 LayerNorm eps (<= 0 => 1e-5f) */
  uint32_t reserved;     /* +52 */
  AfmMetalSpanV1 m;         /* +56  [B, S, L, C_m] dtype */
  AfmMetalSpanV1 z;         /* +80  [B, L, L, C_z] dtype */
  AfmMetalSpanV1 seq_mask;  /* +104 [B, L] FP32 (optional) */
  AfmMetalSpanV1 pair_mask; /* +128 [B, L, L] FP32 (optional) */
  AfmMetalSpanV1 z_ln_g;    /* +152 [C_z] FP32 (optional) */
  AfmMetalSpanV1 z_ln_b;    /* +176 [C_z] FP32 (optional) */
  AfmMetalSpanV1 w_b;       /* +200 [H, C_z] dtype */
  AfmMetalSpanV1 m_ln_g;    /* +224 [C_m] FP32 (optional) */
  AfmMetalSpanV1 m_ln_b;    /* +248 [C_m] FP32 (optional) */
  AfmMetalSpanV1 w_v;       /* +272 [H * D, C_m] dtype */
  AfmMetalSpanV1 w_g;       /* +296 [H * D, C_m] dtype */
  AfmMetalSpanV1 w_o;       /* +320 [C_m, H * D] dtype */
  AfmMetalSpanV1 b_o;       /* +344 [C_m] dtype (optional) */
  AfmMetalSpanV1 m_out;     /* +368 [B, S, L, C_m] dtype (may equal m) */
  AfmMetalSpanV1 scratch;   /* +392 Caller-owned workspace (>= msa_pwa_scratch_bytes) */
} AfmMetalMsaPwaDescV1;

AFM_METAL_MSA_SA(sizeof(AfmMetalMsaPwaWeightsV1) == 216u,
                 "AfmMetalMsaPwaWeightsV1 must be 216 bytes");
AFM_METAL_MSA_SA(sizeof(AfmMetalMsaPwaDescV1) == 416u,
                 "AfmMetalMsaPwaDescV1 must be 416 bytes");
AFM_METAL_MSA_SA(offsetof(AfmMetalMsaPwaDescV1, m) == 56u,
                 "AfmMetalMsaPwaDescV1.m offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalMsaPwaDescV1, m_out) == 368u,
                 "AfmMetalMsaPwaDescV1.m_out offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalMsaPwaDescV1, scratch) == 392u,
                 "AfmMetalMsaPwaDescV1.scratch offset mismatch");

/* ------------------------------------------------------------------------- */
/* 3. AF2 MSA Row Attn w/ Pair Bias & Strided Col Attn                       */
/*    (`afm_metal_msa_attn_v1`)                                              */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_MSA_ATTN_FLAG_COL        (1u << 0) /* 1: strided col attn over S (no transpose) */
#define AFM_METAL_MSA_ATTN_FLAG_HAS_BIAS   (1u << 1) /* pair_bias[B, L, L, H] (row attn only) */
#define AFM_METAL_MSA_ATTN_FLAG_BIAS_BHLH  (1u << 2) /* pair_bias[B, H, L, L] */
#define AFM_METAL_MSA_ATTN_FLAG_HAS_MASK   (1u << 3) /* msa_mask[B, S, L] FP32 (> 0 valid) */
#define AFM_METAL_MSA_ATTN_FLAG_HAS_GATE   (1u << 4) /* gate[B, S, L, H, D] sigmoid gate */
#define AFM_METAL_MSA_ATTN_FLAG_WRITE_LSE  (1u << 5) /* lse[B, S, L, H] FP32 */
#define AFM_METAL_MSA_ATTN_FLAG_VALID_MASK 0x3Fu

typedef struct AfmMetalMsaAttnDescV1 {
  uint32_t struct_bytes; /* +0  sizeof(AfmMetalMsaAttnDescV1) */
  uint32_t version;      /* +4  AFM_METAL_VERSION */
  uint32_t dtype;        /* +8  FP32, FP16, or BF16 (msa_mask/lse always FP32) */
  uint32_t flags;        /* +12 AFM_METAL_MSA_ATTN_FLAG_* */
  uint32_t B;            /* +16 */
  uint32_t S;            /* +20 MSA depth */
  uint32_t L;            /* +24 Sequence length */
  uint32_t H;            /* +28 Heads (1..32) */
  uint32_t D;            /* +32 Head dim (1..128) */
  uint32_t chunk_s;      /* +36 Reserved (0 => auto; Flash kernel uses zero DRAM scratch) */
  float    scale;        /* +40 0.0f => 1.0f / sqrt(D) */
  uint32_t reserved;     /* +44 */
  AfmMetalSpanV1 q;         /* +48  [B, S, L, H, D] dtype */
  AfmMetalSpanV1 k;         /* +72  [B, S, L, H, D] dtype */
  AfmMetalSpanV1 v;         /* +96  [B, S, L, H, D] dtype */
  AfmMetalSpanV1 pair_bias; /* +120 [B, L, L, H] or [B, H, L, L] dtype (optional) */
  AfmMetalSpanV1 msa_mask;  /* +144 [B, S, L] FP32 (optional; > 0 valid) */
  AfmMetalSpanV1 gate;      /* +168 [B, S, L, H, D] dtype (optional sigmoid gate) */
  AfmMetalSpanV1 out;       /* +192 [B, S, L, H, D] dtype */
  AfmMetalSpanV1 lse;       /* +216 [B, S, L, H] FP32 (optional) */
} AfmMetalMsaAttnDescV1;

AFM_METAL_MSA_SA(sizeof(AfmMetalMsaAttnDescV1) == 240u,
                 "AfmMetalMsaAttnDescV1 must be 240 bytes");
AFM_METAL_MSA_SA(offsetof(AfmMetalMsaAttnDescV1, q) == 48u,
                 "AfmMetalMsaAttnDescV1.q offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalMsaAttnDescV1, out) == 192u,
                 "AfmMetalMsaAttnDescV1.out offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalMsaAttnDescV1, lse) == 216u,
                 "AfmMetalMsaAttnDescV1.lse offset mismatch");

/* ------------------------------------------------------------------------- */
/* 4. Single-Encoder N-Block AF3 MsaModule Stack (`afm_metal_msa_stack_v1`)  */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_MSA_STACK_FLAG_HAS_MSA_MASK        (1u << 0)
#define AFM_METAL_MSA_STACK_FLAG_HAS_PAIR_MASK       (1u << 1)
#define AFM_METAL_MSA_STACK_FLAG_HAS_SEQ_MASK        (1u << 2)
#define AFM_METAL_MSA_STACK_FLAG_OPM_AFTER_PWA       (1u << 3) /* 0: OPM->PWA->MT->Pair; 1: PWA->MT->OPM->Pair */
#define AFM_METAL_MSA_STACK_FLAG_SKIP_LAST_MSA       (1u << 4) /* Last block skips PWA + MSA_Trans */
#define AFM_METAL_MSA_STACK_FLAG_OPM_BIAS_AFTER_MEAN (1u << 5)
#define AFM_METAL_MSA_STACK_FLAG_PAIR_TRANS_RELU     (1u << 6)
#define AFM_METAL_MSA_STACK_FLAG_MSA_TRANS_RELU              (1u << 7)
#define AFM_METAL_MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE (1u << 8) /* ending TriAttn keeps pair bias untransposed */
#define AFM_METAL_MSA_STACK_FLAG_VALID_MASK                  0x1FFu

typedef struct AfmMetalMsaBlockV1 {
  AfmMetalOpmWeightsV1        opm;        /* +0    (192 B) */
  AfmMetalMsaPwaWeightsV1     pwa;        /* +192  (216 B) */
  AfmMetalTransitionWeightsV1 msa_trans;  /* +408  (168 B) */
  AfmMetalTriMulWeightsV1     tm_out;     /* +576  (240 B) */
  AfmMetalTriMulWeightsV1     tm_in;      /* +816  (240 B) */
  AfmMetalTriAttnWeightsV1    ta_start;   /* +1056 (216 B) */
  AfmMetalTriAttnWeightsV1    ta_end;     /* +1272 (216 B) */
  AfmMetalTransitionWeightsV1 pair_trans; /* +1488 (168 B) */
} AfmMetalMsaBlockV1;

AFM_METAL_MSA_SA(sizeof(AfmMetalMsaBlockV1) == 1656u,
                 "AfmMetalMsaBlockV1 must be 1656 bytes");
AFM_METAL_MSA_SA(offsetof(AfmMetalMsaBlockV1, pwa) == 192u,
                 "AfmMetalMsaBlockV1.pwa offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalMsaBlockV1, msa_trans) == 408u,
                 "AfmMetalMsaBlockV1.msa_trans offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalMsaBlockV1, tm_out) == 576u,
                 "AfmMetalMsaBlockV1.tm_out offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalMsaBlockV1, pair_trans) == 1488u,
                 "AfmMetalMsaBlockV1.pair_trans offset mismatch");

typedef struct AfmMetalMsaStackDescV1 {
  uint32_t abi_version; /* +0  AFM_METAL_ABI_VERSION */
  uint32_t struct_size; /* +4  sizeof(AfmMetalMsaStackDescV1) */
  uint32_t B;           /* +8  */
  uint32_t S;           /* +12 */
  uint32_t L;           /* +16 */
  uint32_t C_m;         /* +20 */
  uint32_t C_z;         /* +24 */
  uint32_t C_o;         /* +28 OPM dim (typically 32) */
  uint32_t H_pwa;       /* +32 PWA heads */
  uint32_t D_pwa;       /* +36 PWA head dim */
  uint32_t H_m_ff;      /* +40 MSA transition hidden dim */
  uint32_t C_tm;        /* +44 TriMul contraction dim */
  uint32_t H_ta;        /* +48 TriAttn heads (0 with D_ta == 0 skips TriAttn) */
  uint32_t D_ta;        /* +52 TriAttn head dim */
  uint32_t H_z_ff;      /* +56 Pair transition hidden dim */
  uint32_t chunk_s;     /* +60 0 => min(S, 64) */
  uint32_t n_blocks;    /* +64 */
  uint32_t dtype;       /* +68 FP32, FP16, or BF16 */
  uint32_t flags;       /* +72 AFM_METAL_MSA_STACK_FLAG_* */
  uint32_t reserved;    /* +76 */
  float    eps;         /* +80 LayerNorm eps (<= 0 => 1e-5f) */
  float    opm_eps;     /* +84 OPM denom eps (<= 0 => 1e-3f) */
  const AfmMetalMsaBlockV1 *blocks; /* +88 host array[n_blocks] */
  AfmMetalSpanV1 m_inout;   /* +96  [B, S, L, C_m] dtype */
  AfmMetalSpanV1 z_inout;   /* +120 [B, L, L, C_z] dtype */
  AfmMetalSpanV1 msa_mask;  /* +144 [B, S, L] FP32 (optional) */
  AfmMetalSpanV1 pair_mask; /* +168 [B, L, L] FP32 (optional) */
  AfmMetalSpanV1 seq_mask;  /* +192 [B, L] FP32 (optional) */
  AfmMetalSpanV1 workspace; /* +216 Caller-owned stage-aliased arena */
} AfmMetalMsaStackDescV1;

AFM_METAL_MSA_SA(sizeof(AfmMetalMsaStackDescV1) == 240u,
                 "AfmMetalMsaStackDescV1 must be 240 bytes");
AFM_METAL_MSA_SA(offsetof(AfmMetalMsaStackDescV1, blocks) == 88u,
                 "AfmMetalMsaStackDescV1.blocks offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalMsaStackDescV1, m_inout) == 96u,
                 "AfmMetalMsaStackDescV1.m_inout offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalMsaStackDescV1, workspace) == 216u,
                 "AfmMetalMsaStackDescV1.workspace offset mismatch");

/* ------------------------------------------------------------------------- */
/* 5. Single-Encoder C_t TemplatePairStack (`afm_metal_template_stack_v1`)   */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_TMPL_FLAG_HAS_PAIR_MASK   (1u << 0) /* pair_mask[B, L, L] FP32 */
#define AFM_METAL_TMPL_FLAG_TA_FIRST        (1u << 1) /* 1: TA->TM->PT (monomer); 0: TM->TA->PT */
#define AFM_METAL_TMPL_FLAG_SWIGLU          (1u << 2) /* 1: SwiGLU PT; 0: ReLU PT */
#define AFM_METAL_TMPL_FLAG_NO_TAIL         (1u << 3) /* 1: [B, N_tmpl, L, L, C_t]; 0: [B, L, L, C_z] */
#define AFM_METAL_TMPL_FLAG_HAS_OUT_LN      (1u << 4) /* Per-template out_ln before mean */
#define AFM_METAL_TMPL_FLAG_HAS_OUT_LN_BIAS (1u << 5) /* Requires HAS_OUT_LN */
#define AFM_METAL_TMPL_FLAG_HAS_TMPL_MASK   (1u << 6) /* tmpl_mask[B, N_tmpl] FP32 */
#define AFM_METAL_TMPL_FLAG_HAS_OUT_BIAS    (1u << 7) /* b_out[C_z] dtype in tail linear */
#define AFM_METAL_TMPL_FLAG_VALID_MASK      0xFFu

typedef struct AfmMetalTemplateBlockV1 {
  AfmMetalTriMulWeightsV1     tm_out;     /* +0   (240 B) */
  AfmMetalTriMulWeightsV1     tm_in;      /* +240 (240 B) */
  AfmMetalTriAttnWeightsV1    ta_start;   /* +480 (216 B) */
  AfmMetalTriAttnWeightsV1    ta_end;     /* +696 (216 B) */
  AfmMetalTransitionWeightsV1 pair_trans; /* +912 (168 B) */
} AfmMetalTemplateBlockV1;

AFM_METAL_MSA_SA(sizeof(AfmMetalTemplateBlockV1) == 1080u,
                 "AfmMetalTemplateBlockV1 must be 1080 bytes");
AFM_METAL_MSA_SA(offsetof(AfmMetalTemplateBlockV1, ta_start) == 480u,
                 "AfmMetalTemplateBlockV1.ta_start offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalTemplateBlockV1, pair_trans) == 912u,
                 "AfmMetalTemplateBlockV1.pair_trans offset mismatch");

typedef struct AfmMetalTemplateStackDescV1 {
  uint32_t abi_version; /* +0  AFM_METAL_ABI_VERSION */
  uint32_t struct_size; /* +4  sizeof(AfmMetalTemplateStackDescV1) */
  uint32_t B;           /* +8  */
  uint32_t N_tmpl;      /* +12 Number of templates */
  uint32_t L;           /* +16 */
  uint32_t C_t;         /* +20 Template channel width (default 64) */
  uint32_t C_z;         /* +24 Tail output width (required iff !NO_TAIL) */
  uint32_t C_m;         /* +28 TriMul contraction dim */
  uint32_t H_ta;        /* +32 TriAttn heads (0 with D_ta == 0 skips TriAttn) */
  uint32_t D_ta;        /* +36 TriAttn head dim */
  uint32_t H_ff;        /* +40 Pair transition hidden dim */
  uint32_t n_blocks;    /* +44 */
  uint32_t dtype;       /* +48 FP32, FP16, or BF16 */
  uint32_t flags;       /* +52 AFM_METAL_TMPL_FLAG_* */
  float    eps;         /* +56 LayerNorm eps (<= 0 => 1e-5f) */
  uint32_t reserved;    /* +60 */
  const AfmMetalTemplateBlockV1 *blocks; /* +64 host array[n_blocks] */
  AfmMetalSpanV1 out_ln_g;  /* +72  [C_t] FP32 (optional) */
  AfmMetalSpanV1 out_ln_b;  /* +96  [C_t] FP32 (optional) */
  AfmMetalSpanV1 w_out;     /* +120 [C_z, C_t] dtype (required iff !NO_TAIL) */
  AfmMetalSpanV1 b_out;     /* +144 [C_z] dtype (optional when !NO_TAIL) */
  AfmMetalSpanV1 tmpl_in;   /* +168 [B, N_tmpl, L, L, C_t] dtype */
  AfmMetalSpanV1 pair_mask; /* +192 [B, L, L] FP32 (optional) */
  AfmMetalSpanV1 tmpl_mask; /* +216 [B, N_tmpl] FP32 (optional) */
  AfmMetalSpanV1 out;       /* +240 [B, L, L, C_z] or [B, N_tmpl, L, L, C_t] */
  AfmMetalSpanV1 workspace; /* +264 Caller-owned stage-aliased arena */
} AfmMetalTemplateStackDescV1;

AFM_METAL_MSA_SA(sizeof(AfmMetalTemplateStackDescV1) == 288u,
                 "AfmMetalTemplateStackDescV1 must be 288 bytes");
AFM_METAL_MSA_SA(offsetof(AfmMetalTemplateStackDescV1, blocks) == 64u,
                 "AfmMetalTemplateStackDescV1.blocks offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalTemplateStackDescV1, tmpl_in) == 168u,
                 "AfmMetalTemplateStackDescV1.tmpl_in offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalTemplateStackDescV1, out) == 240u,
                 "AfmMetalTemplateStackDescV1.out offset mismatch");
AFM_METAL_MSA_SA(offsetof(AfmMetalTemplateStackDescV1, workspace) == 264u,
                 "AfmMetalTemplateStackDescV1.workspace offset mismatch");

/* ------------------------------------------------------------------------- */
/* Exported C-ABI Entry Points                                               */
/* ------------------------------------------------------------------------- */
AFM_METAL_EXPORT const char *afm_metal_msa_last_error_v1(void);

AFM_METAL_EXPORT uint64_t afm_metal_opm_scratch_bytes_v1(
    const AfmMetalOpmDescV1 *desc);
AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_opm_v1(
    void *mtl_device,
    void *mtl_encoder,
    const AfmMetalOpmDescV1 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_msa_pwa_scratch_bytes_v1(
    const AfmMetalMsaPwaDescV1 *desc);
AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_msa_pwa_v1(
    void *mtl_device,
    void *mtl_encoder,
    const AfmMetalMsaPwaDescV1 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_msa_attn_scratch_bytes_v1(
    const AfmMetalMsaAttnDescV1 *desc);
AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_msa_attn_v1(
    void *mtl_device,
    void *mtl_encoder,
    const AfmMetalMsaAttnDescV1 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_msa_stack_scratch_bytes_v1(
    const AfmMetalMsaStackDescV1 *desc);
AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_msa_stack_v1(
    void *mtl_device,
    void *mtl_encoder,
    const AfmMetalMsaStackDescV1 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_template_stack_scratch_bytes_v1(
    const AfmMetalTemplateStackDescV1 *desc);
AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_template_stack_v1(
    void *mtl_device,
    void *mtl_encoder,
    const AfmMetalTemplateStackDescV1 *desc);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_METAL_MSA_V1_H_ */
