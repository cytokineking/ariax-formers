/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Framework-agnostic C99 ABI for the native Apple Silicon Metal N-block
 * Pairformer / Pair-Only / ESMFold2 whole-stack engine.
 *
 * Architectural invariants:
 *   - Pure C99 / C++20 standalone header: includes only "afm_metal_v1.h"
 *     (ZERO Metal/Foundation/PyTorch/JAX/MLX/PJRT headers).
 *   - All weight spans are [out_features, in_features] row-major in `dtype`
 *     (matching PyTorch nn.Linear.weight).
 *   - All LayerNorm gamma/beta spans are FP32 [C] (beta may have buffer == NULL
 *     for bias-free LayerNorm).
 *   - All optional linear biases are `dtype` [out_features] (or FP32 for SwiGLU
 *     b_down_or_2); buffer == NULL means no bias.
 *   - All sublayers across all blocks and recycle passes execute inside ONE
 *     caller-borrowed id<MTLComputeCommandEncoder> with zero commit/wait/sync.
 */
#ifndef AFM_METAL_PAIRFORMER_V1_H_
#define AFM_METAL_PAIRFORMER_V1_H_

#include "afm_metal_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_METAL_PF_FLAG_HAS_SINGLE       (1u << 0) /* Pairformer (s + z); else Pair-Only / ESMFold2 (z only) */
#define AFM_METAL_PF_FLAG_HAS_PAIR_MASK    (1u << 1)
#define AFM_METAL_PF_FLAG_HAS_SEQ_MASK     (1u << 2)
#define AFM_METAL_PF_FLAG_TRANS_IS_RELU    (1u << 3) /* pair transition is ReLU (else SwiGLU) */
#define AFM_METAL_PF_FLAG_SINGLE_IS_RELU   (1u << 4) /* single transition is ReLU (else SwiGLU) */
#define AFM_METAL_PF_FLAG_HAS_TA_BIAS_BHLH (1u << 5) /* ignored internally (engine owns bias layout) */
#define AFM_METAL_PF_FLAG_PAIR_LN_HAS_BIAS          (1u << 6) /* optional per-span presence also checked via buffer != NULL */
#define AFM_METAL_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE (1u << 7) /* ending TriAttn keeps pair bias untransposed */
#define AFM_METAL_PF_FLAG_VALID_MASK                0xFFu

typedef struct AfmMetalTriMulWeightsV1 {
  AfmMetalSpanV1 ln_in_g, ln_in_b;        /* [C_z] FP32 */
  AfmMetalSpanV1 w_a, w_ga, w_b, w_gb;    /* [Cm, C_z] dtype */
  AfmMetalSpanV1 ln_out_g, ln_out_b;      /* [Cm] FP32 */
  AfmMetalSpanV1 w_out;                   /* [C_z, Cm] dtype */
  AfmMetalSpanV1 w_g;                     /* [C_z, C_z] dtype */
} AfmMetalTriMulWeightsV1;

typedef struct AfmMetalTriAttnWeightsV1 {
  AfmMetalSpanV1 ln_g, ln_b;              /* [C_z] FP32 */
  AfmMetalSpanV1 w_q, w_k, w_v, w_g;      /* [H_ta * D_ta, C_z] dtype */
  AfmMetalSpanV1 w_b;                     /* [H_ta, C_z] dtype (pair bias proj) */
  AfmMetalSpanV1 w_o;                     /* [C_z, H_ta * D_ta] dtype */
  AfmMetalSpanV1 b_o;                     /* [C_z] optional output bias (dtype) */
} AfmMetalTriAttnWeightsV1;

typedef struct AfmMetalTransitionWeightsV1 {
  AfmMetalSpanV1 ln_g, ln_b;              /* [C] FP32 */
  AfmMetalSpanV1 w_gate_or_1;             /* [H_ff, C] (SwiGLU w_gate OR ReLU w1) */
  AfmMetalSpanV1 w_val;                   /* [H_ff, C] (SwiGLU w_val; NULL for ReLU) */
  AfmMetalSpanV1 b_1;                     /* [H_ff] optional (ReLU b1, dtype) */
  AfmMetalSpanV1 w_down_or_2;             /* [C, H_ff] */
  AfmMetalSpanV1 b_down_or_2;             /* [C] optional (FP32 for SwiGLU, dtype for ReLU) */
} AfmMetalTransitionWeightsV1;

typedef struct AfmMetalSingleApbWeightsV1 {
  AfmMetalSpanV1 s_ln_g, s_ln_b;          /* [C_s] FP32 */
  AfmMetalSpanV1 z_ln_g, z_ln_b;          /* [C_z] FP32 (optional if NULL) */
  AfmMetalSpanV1 w_q, w_k, w_v, w_g;      /* [H_s * D_s, C_s] dtype */
  AfmMetalSpanV1 b_q;                     /* [H_s * D_s] optional Q bias (dtype) */
  AfmMetalSpanV1 w_b;                     /* [H_s, C_z] dtype (pair bias proj) */
  AfmMetalSpanV1 w_o;                     /* [C_s, H_s * D_s] dtype */
  AfmMetalSpanV1 b_o;                     /* [C_s] optional output bias (dtype) */
} AfmMetalSingleApbWeightsV1;

typedef struct AfmMetalPairformerBlockV1 {
  AfmMetalTriMulWeightsV1     tm_out;
  AfmMetalTriMulWeightsV1     tm_in;
  AfmMetalTriAttnWeightsV1    ta_start;
  AfmMetalTriAttnWeightsV1    ta_end;
  AfmMetalTransitionWeightsV1 pair_trans;
  AfmMetalSingleApbWeightsV1  single_apb;   /* used iff HAS_SINGLE */
  AfmMetalTransitionWeightsV1 single_trans; /* used iff HAS_SINGLE */
} AfmMetalPairformerBlockV1;

typedef struct AfmMetalPairformerStackDescV1 {
  uint32_t abi_version;   /* AFM_METAL_ABI_VERSION */
  uint32_t struct_size;   /* sizeof(AfmMetalPairformerStackDescV1) */
  uint32_t B;
  uint32_t L;
  uint32_t C_z;
  uint32_t C_m;           /* TriMul contraction dim */
  uint32_t H_ta;          /* TriAttn heads (1..32), or 0 with D_ta == 0 to skip both directions */
  uint32_t D_ta;          /* TriAttn head dim (1..64), or 0 with H_ta == 0 */
  uint32_t H_z_ff;        /* Pair transition hidden dim */
  uint32_t C_s;           /* Single dim (0 when !HAS_SINGLE) */
  uint32_t H_s;           /* Single APB heads (1..32 when HAS_SINGLE) */
  uint32_t D_s;           /* Single APB head dim (1..128 when HAS_SINGLE) */
  uint32_t H_s_ff;        /* Single transition hidden dim */
  uint32_t n_blocks;
  uint32_t n_passes;      /* >= 1 (ESMFold2 recycles) */
  uint32_t dtype;         /* AfmMetalDtypeV1 (FP32 / FP16 / BF16) */
  uint32_t flags;         /* AFM_METAL_PF_FLAG_* */
  float    eps;           /* LayerNorm eps (<= 0 => 1e-5f) */
  const AfmMetalPairformerBlockV1 *blocks; /* host pointer to array[n_blocks] */
  AfmMetalSpanV1 z_inout;   /* [B, L, L, C_z] updated in-place across blocks & passes */
  AfmMetalSpanV1 s_inout;   /* [B, L, C_s] updated in-place when HAS_SINGLE */
  AfmMetalSpanV1 pair_mask; /* [B, L, L] FP32 (optional) */
  AfmMetalSpanV1 seq_mask;  /* [B, L] FP32 (optional) */
  AfmMetalSpanV1 workspace; /* single offset-aliased scratch buffer (>= workspace_bytes) */
} AfmMetalPairformerStackDescV1;

AFM_METAL_API uint64_t afm_metal_pairformer_workspace_bytes_v1(
    const AfmMetalPairformerStackDescV1 *desc);

AFM_METAL_API AfmMetalStatusV1 afm_metal_pairformer_stack_v1(
    void *mtl_command_encoder,
    const AfmMetalPairformerStackDescV1 *desc);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_METAL_PAIRFORMER_V1_H_ */
