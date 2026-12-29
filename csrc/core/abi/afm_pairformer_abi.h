/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 */
/*
 * Framework-agnostic C-ABI v2 for Pairformer, FoldingTrunk, MSAModule,
 * TemplateV2, and DiffusionTransformer trunks (ZERO XLA / JAX / Torch headers).
 */
#ifndef AFM_PAIRFORMER_ABI_H_
#define AFM_PAIRFORMER_ABI_H_

#include <stddef.h>
#include <stdint.h>

#ifdef AFM_WITH_V1_ABI
#include "tc2_arch_ops.h"
#include "tc2_tape_abi.h"
#include "tc2_trunk_abi.h"
#include "tc2_weights_abi.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_TRUNK_ABI_VERSION 2u
#define AFM_TRUNK_ABI_V2_MINOR 1u /* ABI v2.1: adds standalone execution header afm_pairformer_v2_api.h. */
#define AFM_MAX_TRUNK_BLOCKS 64u /* Supports Boltz-2 (64 blocks) & AF3/AF2/ESMFold (48). */

/* Explicit ABI v2.1 mathematical contract descriptors (complements afm_pairformer_v2_api.h). */
typedef enum AfmBranchOrder {
  AFM_ORDER_AB = 0,
  AFM_ORDER_BA = 1
} AfmBranchOrder;

typedef enum AfmTriMulContraction {
  AFM_TRIMUL_OUTGOING = 0, /* sum_k a_ikc * b_jkc */
  AFM_TRIMUL_INCOMING = 1  /* sum_k a_kic * b_kjc */
} AfmTriMulContraction;

typedef enum AfmTriAttnBiasPerm {
  AFM_TA_BIAS_JK = 0,           /* Starting-node attention bias b[h, j, k]. */
  AFM_TA_BIAS_KI = 1,           /* Canonical AF3 ending-node bias b[h, k, i]. */
  AFM_TA_BIAS_NO_TRANSPOSE = 2  /* OpenFold3 v0.4.5 preview-2 ending bias b[h, i, k]. */
} AfmTriAttnBiasPerm;

typedef enum AfmOpmNormOrder {
  AFM_OPM_NORM_AFTER_PROJ = 0, /* (W*P + b) / (eps + n) */
  AFM_OPM_BIAS_AFTER_MEAN = 1  /* AF3 Alg. 9: W*(P / (eps + n)) + b */
} AfmOpmNormOrder;

typedef struct AfmTriMulContract {
  uint8_t contraction_kind;        /* AfmTriMulContraction */
  uint8_t raw_branch_order;        /* AfmBranchOrder in raw checkpoint */
  uint8_t kernel_operand_order;    /* AfmBranchOrder expected by kernel */
  uint8_t packed_projection_order; /* 0=separate (left, right), 1=fused [2*C_mid, C_z] */
  uint32_t bias_bitmap;            /* bit0=left_p, bit1=left_g, bit2=right_p, bit3=right_g, bit4=out_p, bit5=out_g */
} AfmTriMulContract;

typedef struct AfmTriAttnContract {
  uint8_t axis;          /* 0=starting (row), 1=ending (column) */
  uint8_t bias_perm;     /* AfmTriAttnBiasPerm */
  uint8_t has_g_bias;    /* 0 or 1 */
  uint8_t has_o_bias;    /* 0 or 1 */
  uint32_t reserved;
} AfmTriAttnContract;

typedef enum AfmModelFamily {
  AFM_MODEL_CUSTOM = 0,
  AFM_MODEL_AF2_MONOMER = 1,
  AFM_MODEL_AF2_MULTIMER = 2,
  AFM_MODEL_AF3 = 3,
  AFM_MODEL_BOLTZ1 = 4,
  AFM_MODEL_BOLTZ2 = 5,
  AFM_MODEL_PROTENIX = 6,
  AFM_MODEL_OPENFOLD3 = 7,
  AFM_MODEL_CHAI1 = 8,
  AFM_MODEL_ESMFOLD = 9,
  AFM_MODEL_DIFFUSION_TRANSFORMER = 10
} AfmModelFamily;

/* Orthogonal mathematical & layout flags controlling packing and execution. */
typedef enum AfmOpFlagsBits {
  AFM_OP_NORM_NO_BIAS           = (1ULL << 0),  /* LayerNorm create_offset=False (beta=0; still subtracts mean). */
  AFM_OP_NORM_RMS               = (1ULL << 1),  /* RMSNorm (no mean subtraction; future models). */
  AFM_OP_TRIMUL_NO_BIAS         = (1ULL << 2),  /* TriMul p_in/g_in/p_out/g_out bias=False. */
  AFM_OP_TRIMUL_IN_SWAP_HALVES  = (1ULL << 3),  /* Raw incoming TriMul uses AF2 'kjc,kic->ijc' order (packer swaps halves). */
  AFM_OP_TRIATTN_NO_BIAS        = (1ULL << 4),  /* TriAttn linear_g & linear_o bias=False. */
  AFM_OP_TRANS_SWIGLU           = (1ULL << 5),  /* SwiGLU transitions (silu(W_a x)*(W_b x)->W_out, bias=False) vs ReLU. */
  AFM_OP_TRANS_SWIGLU_SWAP      = (1ULL << 6),  /* Raw fused SwiGLU is [val, gate] instead of canonical [gate, val]. */
  AFM_OP_SINGLE_ATTN_PAIR_BIAS  = (1ULL << 7),  /* Enable 1D AttentionPairBias + SingleTransition track (C_s > 0). */
  AFM_OP_SINGLE_Q_BIAS          = (1ULL << 8),  /* AttentionPairBias Q projection has bias (AF3/Boltz/Protenix/OF3). */
  AFM_OP_SINGLE_GO_BIAS         = (1ULL << 9),  /* AttentionPairBias G & O projections have bias (ESMFold). */
  AFM_OP_SINGLE_ADALN           = (1ULL << 10), /* AF3 Alg.26 AdaLN + Alg.25 ConditionedTransition + adaLN-Zero gates. */
  AFM_OP_SINGLE_FIRST_SEQ2PAIR  = (1ULL << 11), /* ESMFold order: Single track + SequenceToPair BEFORE Pair stack. */
  AFM_OP_DROP_TRIMUL_IN_COL     = (1ULL << 12), /* Columnwise dropout on TriMulIn (ESMFold) vs rowwise. */
  AFM_OP_MSA_PAIR_WEIGHTED_AVG  = (1ULL << 13), /* AF3 Alg.10 MSAPairWeightedAveraging (no Q/K) vs AF2 MR+MC. */
  AFM_OP_OPM_LR_NO_BIAS         = (1ULL << 14), /* OPM left/right projections omit bias (AF3/Boltz/Protenix/OF3). */
  AFM_OP_OPM_OUT_NO_BIAS        = (1ULL << 15), /* OPM output projection omits bias (stock AF3 Alg. 9 uses bias-after-mean!). */
  AFM_OP_TMPL_OUTER_RESIDUAL    = (1ULL << 16), /* Template stack outer skip v = v + stack(v) (AF3 Alg.16/Boltz-2). */
  AFM_OP_TMPL_TRIATTN_FIRST     = (1ULL << 17), /* Template runs TriAttn before TriMul (AF2-Monomer). */
  AFM_OP_MSA_SKIP_LAST_M_UPDATE = (1ULL << 18)  /* Final MSA block skips MSAPairWeightedAvg + MSATransition. */
} AfmOpFlagsBits;

/* Canonical preset flag masks. */
#define AFM_FLAGS_AF2_MULTIMER \
  ((uint64_t)(AFM_OP_TRIMUL_IN_SWAP_HALVES))

#define AFM_FLAGS_AF2_MONOMER \
  ((uint64_t)(AFM_OP_TRIMUL_IN_SWAP_HALVES | AFM_OP_TMPL_TRIATTN_FIRST))

#define AFM_FLAGS_AF3_PAIRFORMER \
  ((uint64_t)(AFM_OP_NORM_NO_BIAS | AFM_OP_TRIMUL_NO_BIAS | AFM_OP_TRIATTN_NO_BIAS | \
              AFM_OP_TRANS_SWIGLU | AFM_OP_SINGLE_ATTN_PAIR_BIAS | AFM_OP_SINGLE_Q_BIAS))

#define AFM_FLAGS_BOLTZ_PAIRFORMER \
  ((uint64_t)(AFM_OP_TRIMUL_NO_BIAS | AFM_OP_TRIATTN_NO_BIAS | AFM_OP_TRANS_SWIGLU | \
              AFM_OP_SINGLE_ATTN_PAIR_BIAS | AFM_OP_SINGLE_Q_BIAS))

#define AFM_FLAGS_ESMFOLD_TRUNK \
  ((uint64_t)(AFM_OP_SINGLE_ATTN_PAIR_BIAS | AFM_OP_SINGLE_GO_BIAS | \
              AFM_OP_SINGLE_FIRST_SEQ2PAIR | AFM_OP_DROP_TRIMUL_IN_COL))

/* Additive v2 packed weight-layout kinds (continues after TC2_WLAYOUT_MSA_TRANS_BF16 = 9). */
typedef enum AfmWeightLayoutKindV2 {
  AFM_WLAYOUT_SWIGLU_TRANS_BF16 = 10,
  AFM_WLAYOUT_SINGLE_APB_BF16 = 11,
  AFM_WLAYOUT_MSA_PWA_BF16 = 12,
  AFM_WLAYOUT_SEQ2PAIR_BF16 = 13,
  AFM_WLAYOUT_ADALN_APB_BF16 = 14,
  AFM_WLAYOUT_ADALN_SWIGLU_BF16 = 15
} AfmWeightLayoutKindV2;

/* Hardware / engine v2 capability bits. */
typedef enum AfmV2Caps {
  AFM_V2_CAP_SWIGLU          = (1u << 0),
  AFM_V2_CAP_SINGLE_APB      = (1u << 1),
  AFM_V2_CAP_MSA_PWA         = (1u << 2),
  AFM_V2_CAP_SEQ2PAIR        = (1u << 3),
  AFM_V2_CAP_ADALN           = (1u << 4),
  AFM_V2_CAP_PAIRFORMER_FORK = (1u << 5)
} AfmV2Caps;

/* Fixed-layout 128-byte trunk configuration descriptor shared across JAX & PyTorch adapters. */
typedef struct AfmPairformerBlockConfig {
  uint32_t abi_version;         /* +0   = AFM_TRUNK_ABI_VERSION (2u) */
  uint32_t model_family;        /* +4   AfmModelFamily */
  uint64_t op_flags;            /* +8   Bitwise OR of AfmOpFlagsBits */
  uint32_t L;                   /* +16  Sequence / token length */
  uint32_t N_blocks;            /* +20  48 (AF3/Boltz1/Protenix/OF3/ESM), 64 (Boltz2), 16/8, 4 (MSA), 2 (Tmpl) */
  uint32_t C_z;                 /* +24  Pair channels: 128 (main/MSA), 64 (template) */
  uint32_t C_z_mid;             /* +28  TriMul hidden channels: 128 (main), 64 (template) */
  uint32_t C_s;                 /* +32  Single channels: 384 (AF3-class), 1024 (ESM), 768 (Diff), 0 (NoSeq) */
  uint32_t C_m;                 /* +36  MSA channels: 64 (AF3-class), 256 (AF2), 0 (Pairformer/ESM) */
  uint32_t C_cond;              /* +40  AdaLN conditioning dim (768/384 for DiffusionTransformer, 0 otherwise) */
  uint32_t C_opm;               /* +44  OPM outer dim (32) or ESMFold Seq2Pair inner_dim (64) */
  uint32_t H_tri;               /* +48  TriAttn heads (4) */
  uint32_t D_tri;               /* +52  TriAttn head dim (32 for C_z=128, 16 for C_t=64) */
  uint32_t H_s;                 /* +56  Single AttentionPairBias heads (16 AF3-class, 32 ESMFold, 0 NoSeq) */
  uint32_t D_s;                 /* +60  Single AttentionPairBias head dim (24 AF3-class, 32 ESMFold, 48 Diff) */
  uint32_t H_msa;               /* +64  MSA PWA / Row heads (8) */
  uint32_t D_msa;               /* +68  MSA PWA head dim (8 or 32; 32 for AF2 MR) */
  uint32_t pair_trans_hidden;   /* +72  512 (C_z=128 4x), 256 (C_t=64 4x SwiGLU), 128 (AF2 C_t=64 2x ReLU) */
  uint32_t single_trans_hidden; /* +76  1536 (384 4x or 768 2x), 4096 (ESMFold 1024 4x), 0 (NoSeq) */
  uint32_t msa_trans_hidden;    /* +80  256 (C_m=64 4x), 1024 (AF2 C_m=256 4x), 0 (none) */
  uint32_t N_msa;               /* +84  Active MSA depth (0 for Pairformer/ESM/Tmpl) */
  float eps_norm;               /* +88  1e-5f default (1e-6f opt-in) */
  float attn_mask_bias;         /* +92  -1e9f default (-1e6f for Boltz AttentionPairBias) */
  float opm_eps;                /* +96  1e-3f default */
  float dropout_pair;           /* +100 0.25f training, 0.0f inference */
  float dropout_single;         /* +104 0.0f AF3 Pairformer, 0.15f MSA/ESMFold training */
  uint32_t reserved[5];         /* +108 Zero-initialized padding to 128 bytes */
} AfmPairformerBlockConfig;

#ifdef AFM_WITH_V1_ABI
typedef struct AfmSwiGluTransFwdArgs {
  const Tc2ExecContext* ctx;
  const AfmPairformerBlockConfig* cfg;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView x_in;
  Tc2ConstTensorView cond_in;
  Tc2TensorView x_out;
  Tc2LnStatsOut ln_stats_out;
  const float* prev_ln_stats;
  uint32_t dim_c;
  uint32_t dim_hidden;
  uint8_t is_pair_2d;
  uint8_t add_residual;
  uint8_t save_for_bwd;
  uint8_t reserved;
} AfmSwiGluTransFwdArgs;

typedef struct AfmSwiGluTransBwdArgs {
  const Tc2ExecContext* ctx;
  const AfmPairformerBlockConfig* cfg;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView x_in;
  Tc2ConstTensorView cond_in;
  Tc2ConstTensorView dx_out;
  Tc2TensorView dx_in;
  Tc2TensorView dcond_in;
  Tc2CotangentSpec cotangent;
  const float* ln_stats_in;
  uint32_t dim_c;
  uint32_t dim_hidden;
  uint8_t is_pair_2d;
  uint8_t add_residual;
  uint8_t reserved[2];
} AfmSwiGluTransBwdArgs;

typedef struct AfmSingleAttnPairBiasFwdArgs {
  const Tc2ExecContext* ctx;
  const AfmPairformerBlockConfig* cfg;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView s_in;
  Tc2ConstTensorView z_in;
  Tc2ConstTensorView cond_in;
  Tc2TensorView s_out;
  const uint8_t* keep_u8;
  const float* keep_rate_ptr;
  uint8_t add_residual;
  uint8_t save_for_bwd;
  uint8_t reserved[2];
} AfmSingleAttnPairBiasFwdArgs;

typedef struct AfmSingleAttnPairBiasBwdArgs {
  const Tc2ExecContext* ctx;
  const AfmPairformerBlockConfig* cfg;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView s_in;
  Tc2ConstTensorView z_in;
  Tc2ConstTensorView cond_in;
  Tc2ConstTensorView ds_out;
  Tc2TensorView ds_in;
  Tc2TensorView dz_in;
  Tc2TensorView dcond_in;
  Tc2CotangentSpec cotangent;
  const uint8_t* keep_u8;
  const float* keep_rate_ptr;
  uint8_t add_residual;
  uint8_t reserved[3];
} AfmSingleAttnPairBiasBwdArgs;

typedef struct AfmMsaPwaFwdArgs {
  const Tc2ExecContext* ctx;
  const AfmPairformerBlockConfig* cfg;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView m_in;
  Tc2ConstTensorView z_in;
  Tc2TensorView m_out;
  const uint8_t* keep_u8;
  const float* keep_rate_ptr;
  uint8_t add_residual;
  uint8_t save_for_bwd;
  uint8_t reserved[2];
} AfmMsaPwaFwdArgs;

typedef struct AfmMsaPwaBwdArgs {
  const Tc2ExecContext* ctx;
  const AfmPairformerBlockConfig* cfg;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView m_in;
  Tc2ConstTensorView z_in;
  Tc2ConstTensorView dm_out;
  Tc2TensorView dm_in;
  Tc2TensorView dz_in;
  Tc2CotangentSpec cotangent;
  const uint8_t* keep_u8;
  const float* keep_rate_ptr;
  uint8_t add_residual;
  uint8_t reserved[3];
} AfmMsaPwaBwdArgs;

typedef struct AfmSeqToPairFwdArgs {
  const Tc2ExecContext* ctx;
  const AfmPairformerBlockConfig* cfg;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  Tc2ConstTensorView s_in;
  Tc2ConstTensorView z_in;
  Tc2TensorView z_out;
  uint8_t add_residual;
  uint8_t save_for_bwd;
  uint8_t reserved[2];
} AfmSeqToPairFwdArgs;

typedef struct AfmSeqToPairBwdArgs {
  const Tc2ExecContext* ctx;
  const AfmPairformerBlockConfig* cfg;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  Tc2ConstTensorView s_in;
  Tc2ConstTensorView dz_out;
  Tc2TensorView ds_in;
  Tc2TensorView dz_in;
  Tc2CotangentSpec cotangent;
  uint8_t add_residual;
  uint8_t reserved[7];
} AfmSeqToPairBwdArgs;

typedef struct AfmArchOpsV2 {
  Tc2ArchOps v1; /* ABI v1 vtable embedded at offset 0 for zero-cost v1 dispatch. */
  uint32_t abi_v2_version;
  uint32_t v2_caps;
  Tc2Status (*pack_pairformer_block)(
      const Tc2PackBlockArgs* args, const AfmPairformerBlockConfig* cfg);
  Tc2Status (*swiglu_trans_fwd)(const AfmSwiGluTransFwdArgs* args);
  Tc2Status (*swiglu_trans_bwd)(const AfmSwiGluTransBwdArgs* args);
  Tc2Status (*single_apb_fwd)(const AfmSingleAttnPairBiasFwdArgs* args);
  Tc2Status (*single_apb_bwd)(const AfmSingleAttnPairBiasBwdArgs* args);
  Tc2Status (*msa_pwa_fwd)(const AfmMsaPwaFwdArgs* args);
  Tc2Status (*msa_pwa_bwd)(const AfmMsaPwaBwdArgs* args);
  Tc2Status (*seq2pair_fwd)(const AfmSeqToPairFwdArgs* args);
  Tc2Status (*seq2pair_bwd)(const AfmSeqToPairBwdArgs* args);
} AfmArchOpsV2;
#endif /* AFM_WITH_V1_ABI */

#ifdef __cplusplus
#define AFM_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#define AFM_ALIGNOF(T) alignof(T)
#else
#define AFM_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#define AFM_ALIGNOF(T) _Alignof(T)
#endif

AFM_STATIC_ASSERT(sizeof(AfmPairformerBlockConfig) == 128, "AfmPairformerBlockConfig size mismatch");
AFM_STATIC_ASSERT(AFM_ALIGNOF(AfmPairformerBlockConfig) == 8, "AfmPairformerBlockConfig align mismatch");
AFM_STATIC_ASSERT(offsetof(AfmPairformerBlockConfig, op_flags) == 8, "op_flags offset mismatch");
AFM_STATIC_ASSERT(offsetof(AfmPairformerBlockConfig, L) == 16, "L offset mismatch");
AFM_STATIC_ASSERT(offsetof(AfmPairformerBlockConfig, eps_norm) == 88, "eps_norm offset mismatch");
AFM_STATIC_ASSERT(offsetof(AfmPairformerBlockConfig, reserved) == 108, "reserved offset mismatch");
AFM_STATIC_ASSERT(sizeof(AfmTriMulContract) == 8, "AfmTriMulContract size mismatch");
AFM_STATIC_ASSERT(sizeof(AfmTriAttnContract) == 8, "AfmTriAttnContract size mismatch");

#ifdef AFM_WITH_V1_ABI
AFM_STATIC_ASSERT(sizeof(Tc2Status) == 4, "Tc2Status must be 4-byte enum (do not use -fshort-enums)");
AFM_STATIC_ASSERT(offsetof(AfmArchOpsV2, v1) == 0, "AfmArchOpsV2.v1 must be at offset 0");
AFM_STATIC_ASSERT(AFM_ALIGNOF(AfmSwiGluTransFwdArgs) == 8, "AfmSwiGluTransFwdArgs align mismatch");
AFM_STATIC_ASSERT(AFM_ALIGNOF(AfmSwiGluTransBwdArgs) == 8, "AfmSwiGluTransBwdArgs align mismatch");
AFM_STATIC_ASSERT(AFM_ALIGNOF(AfmSingleAttnPairBiasFwdArgs) == 8, "AfmSingleAttnPairBiasFwdArgs align mismatch");
AFM_STATIC_ASSERT(AFM_ALIGNOF(AfmSingleAttnPairBiasBwdArgs) == 8, "AfmSingleAttnPairBiasBwdArgs align mismatch");
AFM_STATIC_ASSERT(AFM_ALIGNOF(AfmMsaPwaFwdArgs) == 8, "AfmMsaPwaFwdArgs align mismatch");
AFM_STATIC_ASSERT(AFM_ALIGNOF(AfmMsaPwaBwdArgs) == 8, "AfmMsaPwaBwdArgs align mismatch");
AFM_STATIC_ASSERT(AFM_ALIGNOF(AfmSeqToPairFwdArgs) == 8, "AfmSeqToPairFwdArgs align mismatch");
AFM_STATIC_ASSERT(AFM_ALIGNOF(AfmSeqToPairBwdArgs) == 8, "AfmSeqToPairBwdArgs align mismatch");
AFM_STATIC_ASSERT(sizeof(AfmSwiGluTransFwdArgs) == 224, "AfmSwiGluTransFwdArgs size mismatch");
AFM_STATIC_ASSERT(sizeof(AfmSwiGluTransBwdArgs) == 272, "AfmSwiGluTransBwdArgs size mismatch");
AFM_STATIC_ASSERT(sizeof(AfmSingleAttnPairBiasFwdArgs) == 224, "AfmSingleAttnPairBiasFwdArgs size mismatch");
AFM_STATIC_ASSERT(sizeof(AfmSingleAttnPairBiasBwdArgs) == 352, "AfmSingleAttnPairBiasBwdArgs size mismatch");
AFM_STATIC_ASSERT(sizeof(AfmMsaPwaFwdArgs) == 184, "AfmMsaPwaFwdArgs size mismatch");
AFM_STATIC_ASSERT(sizeof(AfmMsaPwaBwdArgs) == 272, "AfmMsaPwaBwdArgs size mismatch");
AFM_STATIC_ASSERT(sizeof(AfmSeqToPairFwdArgs) == 160, "AfmSeqToPairFwdArgs size mismatch");
AFM_STATIC_ASSERT(sizeof(AfmSeqToPairBwdArgs) == 208, "AfmSeqToPairBwdArgs size mismatch");
#endif /* AFM_WITH_V1_ABI */

#undef AFM_STATIC_ASSERT
#undef AFM_ALIGNOF

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_PAIRFORMER_ABI_H_ */
