/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Framework-agnostic C99 ABI for the native Apple Silicon Metal backend
 * (`libariax_formers_core_metal.dylib`).
 *
 * Architectural invariants:
 *   - Pure C99 / C++20 standalone header: ZERO Metal/Foundation/PyTorch/JAX/
 *     CUDA/private-plugin headers may be included here.
 *   - Every buffer argument is passed as an AfmMetalSpanV1 (exact 24 bytes)
 *     carrying a borrowed opaque id<MTLBuffer> handle plus exact byte offset
 *     (`storage_offset * element_size`) and accessible byte span.
 *   - Dispatch entry points encode onto the caller-supplied opaque
 *     id<MTLComputeCommandEncoder> and NEVER commit, endEncoding, or call
 *     waitUntilCompleted.
 */
#ifndef AFM_METAL_V1_H_
#define AFM_METAL_V1_H_

#include <stddef.h>
#include <stdint.h>

#ifndef AFM_METAL_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define AFM_METAL_EXPORT __attribute__((visibility("default")))
#else
#define AFM_METAL_EXPORT
#endif
#endif

#if defined(__cplusplus)
#define AFM_METAL_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_METAL_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#else
#define AFM_METAL_CAT_IMPL(a, b) a##b
#define AFM_METAL_CAT(a, b) AFM_METAL_CAT_IMPL(a, b)
#define AFM_METAL_STATIC_ASSERT(cond, msg) \
  typedef char AFM_METAL_CAT(afm_metal_sa_, __LINE__)[(cond) ? 1 : -1]
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_METAL_VERSION 1u
#ifndef AFM_METAL_ABI_VERSION
#define AFM_METAL_ABI_VERSION AFM_METAL_VERSION
#endif
#ifndef AFM_METAL_API
#define AFM_METAL_API AFM_METAL_EXPORT
#endif

typedef enum AfmMetalStatusV1 {
  AFM_METAL_OK = 0,
  AFM_METAL_ERR_INVALID_ARG = 1,
  AFM_METAL_ERR_UNSUPPORTED = 2,
  AFM_METAL_ERR_NO_DEVICE = 3,
  AFM_METAL_ERR_COMPILE = 4,
  AFM_METAL_ERR_OOM_PREFLIGHT = 5,
  AFM_METAL_ERR_ALIGNMENT = 6,
  AFM_METAL_ERR_RUNTIME = 7
} AfmMetalStatusV1;

typedef enum AfmMetalDtypeV1 {
  AFM_METAL_DTYPE_FP32 = 0,
  AFM_METAL_DTYPE_FP16 = 1,
  AFM_METAL_DTYPE_BF16 = 2,
  AFM_METAL_DTYPE_I32 = 3,
  AFM_METAL_DTYPE_U8 = 4
} AfmMetalDtypeV1;

/* Borrowed Metal buffer span (exact 24 bytes, align 8). */
typedef struct AfmMetalSpanV1 {
  void *buffer;     /* +0  Borrowed opaque id<MTLBuffer> (NULL if absent). */
  uint64_t offset;  /* +8  Byte offset into buffer. */
  uint64_t bytes;   /* +16 Accessible byte length from offset. */
} AfmMetalSpanV1;

AFM_METAL_STATIC_ASSERT(sizeof(AfmMetalSpanV1) == 24u,
                        "AfmMetalSpanV1 must be exactly 24 bytes");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalSpanV1, offset) == 8u,
                        "AfmMetalSpanV1.offset must be at byte 8");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalSpanV1, bytes) == 16u,
                        "AfmMetalSpanV1.bytes must be at byte 16");

/* Unified-memory device snapshot for preflight fit governor (48 bytes). */
typedef struct AfmMetalMemoryInfoV1 {
  uint32_t struct_bytes;
  uint32_t has_unified_memory;
  uint64_t recommended_max_working_set_bytes;
  uint64_t current_allocated_bytes;
  uint64_t max_buffer_length_bytes;
  uint64_t max_threadgroup_memory_bytes;
  uint32_t max_threads_per_threadgroup;
  uint32_t reserved;
} AfmMetalMemoryInfoV1;

AFM_METAL_STATIC_ASSERT(sizeof(AfmMetalMemoryInfoV1) == 48u,
                        "AfmMetalMemoryInfoV1 must be exactly 48 bytes");

/* ------------------------------------------------------------------------- */
/* 1. Fused LayerNorm + SwiGLU PairTransition (`afm_metal_pair_swiglu_v1`)   */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_PSWIGLU_FLAG_HAS_LN        (1u << 0)
#define AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN (1u << 1)
#define AFM_METAL_PSWIGLU_FLAG_HAS_RESIDUAL  (1u << 2)
#define AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS   (1u << 3)
#define AFM_METAL_PSWIGLU_FLAG_VALID_MASK    0x0Fu
#define AFM_METAL_PSWIGLU_MAX_C              4096u
#define AFM_METAL_PSWIGLU_MAX_H              16384u

typedef struct AfmMetalPairSwigluDescV1 {
  uint32_t struct_bytes;
  uint32_t version;
  uint32_t dtype; /* FP32, FP16, or BF16 (ln_gamma/ln_beta always FP32). */
  uint32_t flags;
  uint32_t M;     /* Total rows (e.g. B * L * L). */
  uint32_t C;     /* Model width. */
  uint32_t H;     /* Hidden SwiGLU width. */
  float eps;
  AfmMetalSpanV1 x;        /* [M, C] */
  AfmMetalSpanV1 ln_gamma; /* [C] FP32 (optional) */
  AfmMetalSpanV1 ln_beta;  /* [C] FP32 (optional; used with HAS_LN_BIAS or non-NULL with HAS_LN) */
  AfmMetalSpanV1 w_gate;   /* [H, C] */
  AfmMetalSpanV1 w_value;  /* [H, C] */
  AfmMetalSpanV1 w_down;   /* [C, H] */
  AfmMetalSpanV1 b_down;   /* [C] FP32 (optional) */
  AfmMetalSpanV1 residual; /* [M, C] (optional) */
  AfmMetalSpanV1 out;      /* [M, C] */
  AfmMetalSpanV1 scratch;  /* Optional caller workspace (x_norm for M4; x_norm + hidden + bias_cast for SG). */
} AfmMetalPairSwigluDescV1;

/* ------------------------------------------------------------------------- */
/* 2. Online-Softmax Flash Triangle Attention (`afm_metal_triattn_fwd_v1`)   */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_TRIATTN_FLAG_ENDING         (1u << 0)
#define AFM_METAL_TRIATTN_FLAG_HAS_BIAS       (1u << 1)
#define AFM_METAL_TRIATTN_FLAG_BIAS_BHLH      (1u << 2)
#define AFM_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE (1u << 3)
#define AFM_METAL_TRIATTN_FLAG_HAS_MASK       (1u << 4)
#define AFM_METAL_TRIATTN_FLAG_HAS_GATE       (1u << 5)
#define AFM_METAL_TRIATTN_FLAG_WRITE_LSE      (1u << 6)
#define AFM_METAL_TRIATTN_FLAG_VALID_MASK     0x7Fu

typedef struct AfmMetalTriAttnDescV1 {
  uint32_t struct_bytes;
  uint32_t version;
  uint32_t dtype; /* FP32, FP16, or BF16 (mask/lse always FP32). */
  uint32_t flags;
  uint32_t B;
  uint32_t L;
  uint32_t H;     /* Supported: 1..32 (tuned for 4..16). */
  uint32_t D;     /* Supported: 1..64 (tuned for 16..64). */
  float scale;    /* 0.0f => 1.0f / sqrt(D). */
  uint32_t reserved;
  AfmMetalSpanV1 q;         /* [B, L, L, H, D] */
  AfmMetalSpanV1 k;         /* [B, L, L, H, D] */
  AfmMetalSpanV1 v;         /* [B, L, L, H, D] */
  AfmMetalSpanV1 pair_bias; /* [B, L, L, H] or [B, H, L, L] (optional) */
  AfmMetalSpanV1 mask;      /* [B, L, L] FP32 (0=masked, !=0=valid) */
  AfmMetalSpanV1 gate;      /* [B, L, L, H, D] (optional sigmoid gate) */
  AfmMetalSpanV1 out;       /* [B, L, L, H, D] */
  AfmMetalSpanV1 lse;       /* [B, L, L, H] FP32 (optional) */
} AfmMetalTriAttnDescV1;

/* ------------------------------------------------------------------------- */
/* 3. Fused Triangle Multiplication Gate + LN (`afm_metal_trimul_gate_v1`)   */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_TRIMUL_MODE_IN_GATE  0u
#define AFM_METAL_TRIMUL_MODE_OUT_GATE 1u

#define AFM_METAL_TRIMUL_FLAG_PREPROJECTED (1u << 0)
#define AFM_METAL_TRIMUL_FLAG_HAS_MASK     (1u << 1)
#define AFM_METAL_TRIMUL_FLAG_HAS_BIAS     (1u << 2)
#define AFM_METAL_TRIMUL_FLAG_HAS_RESIDUAL (1u << 3)
#define AFM_METAL_TRIMUL_FLAG_WRITE_XNORM  (1u << 4)
#define AFM_METAL_TRIMUL_FLAG_VALID_MASK   0x1Fu

typedef struct AfmMetalTriMulGateDescV1 {
  uint32_t struct_bytes;
  uint32_t version;
  uint32_t dtype; /* FP32, FP16, or BF16 (ln_gamma/ln_beta/mask/biases FP32). */
  uint32_t flags;
  uint32_t mode;  /* AFM_METAL_TRIMUL_MODE_IN_GATE or OUT_GATE. */
  uint32_t M;     /* Total rows (e.g. B * L * L). */
  uint32_t C;     /* Pair channel width. */
  uint32_t Cm;    /* Gated hidden channel width. */
  float eps;
  uint32_t reserved;
  /* Inputs: */
  AfmMetalSpanV1 z;        /* IN_GATE fused: [M, C]; OUT_GATE: [M, Cm]. */
  AfmMetalSpanV1 mask;     /* [M] FP32 (optional, IN_GATE). */
  AfmMetalSpanV1 ln_gamma; /* [C] (IN_GATE) or [Cm] (OUT_GATE) FP32. */
  AfmMetalSpanV1 ln_beta;  /* [C] (IN_GATE) or [Cm] (OUT_GATE) FP32. */
  /* Fused IN_GATE projection weights (ignored when PREPROJECTED): */
  AfmMetalSpanV1 w_a;      /* [Cm, C] */
  AfmMetalSpanV1 b_a;      /* [Cm] FP32 (optional) */
  AfmMetalSpanV1 w_ga;     /* [Cm, C] */
  AfmMetalSpanV1 b_ga;     /* [Cm] FP32 (optional) */
  AfmMetalSpanV1 w_b;      /* [Cm, C] */
  AfmMetalSpanV1 b_b;      /* [Cm] FP32 (optional) */
  AfmMetalSpanV1 w_gb;     /* [Cm, C] */
  AfmMetalSpanV1 b_gb;     /* [Cm] FP32 (optional) */
  /* Preprojected IN_GATE inputs (used when PREPROJECTED): */
  AfmMetalSpanV1 a_proj;   /* [M, Cm] */
  AfmMetalSpanV1 ga_proj;  /* [M, Cm] */
  AfmMetalSpanV1 b_proj;   /* [M, Cm] */
  AfmMetalSpanV1 gb_proj;  /* [M, Cm] */
  /* OUT_GATE inputs: */
  AfmMetalSpanV1 w_out;    /* [C, Cm] (ignored when PREPROJECTED) */
  AfmMetalSpanV1 b_out;    /* [C] FP32 (optional) */
  AfmMetalSpanV1 g_out;    /* [M, C] (or [M, Cm] when PREPROJECTED) */
  AfmMetalSpanV1 residual; /* [M, C] (or [M, Cm] when PREPROJECTED) */
  /* Outputs: */
  AfmMetalSpanV1 out_a;     /* IN_GATE: [M, Cm]; OUT_GATE: [M, C] (or [M, Cm]). */
  AfmMetalSpanV1 out_b;     /* IN_GATE: [M, Cm]. */
  AfmMetalSpanV1 out_xnorm; /* Optional normalized z [M, C] (IN_GATE). */
} AfmMetalTriMulGateDescV1;

/* ------------------------------------------------------------------------- */
/* 4. Flash Self-Attention + RoPE + QK-Norm (`afm_metal_esmc_attn_v1`)       */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_ESMC_NORM_NONE        0u
#define AFM_METAL_ESMC_NORM_HEAD_RMS    1u
#define AFM_METAL_ESMC_NORM_FULL_DIM_LN 2u
#define AFM_METAL_ESMC_NORM_HEAD_LN     3u

#define AFM_METAL_ESMC_FLAG_ROPE             (1u << 0)
#define AFM_METAL_ESMC_FLAG_ROPE_INTERLEAVED (1u << 1)
#define AFM_METAL_ESMC_FLAG_CAUSAL           (1u << 2)
#define AFM_METAL_ESMC_FLAG_HAS_KEY_MASK_U8  (1u << 3)
#define AFM_METAL_ESMC_FLAG_HAS_SEQ_ID_I32   (1u << 4)
#define AFM_METAL_ESMC_FLAG_WRITE_LSE        (1u << 5)
#define AFM_METAL_ESMC_FLAG_VALID_MASK       0x3Fu

typedef struct AfmMetalEsmcAttnDescV1 {
  uint32_t struct_bytes;
  uint32_t version;
  uint32_t dtype;     /* FP32, FP16, or BF16 (norms/stats/lse always FP32). */
  uint32_t flags;
  uint32_t B;
  uint32_t L;
  uint32_t H;
  uint32_t D;         /* Supported: even for RoPE, 1..128. */
  uint32_t norm_kind; /* AFM_METAL_ESMC_NORM_*. */
  float scale;        /* 0.0f => 1.0f / sqrt(D). */
  float rope_base;    /* 0.0f => 10000.0f. */
  float eps;
  AfmMetalSpanV1 q;             /* [B, L, H, D] */
  AfmMetalSpanV1 k;             /* [B, L, H, D] */
  AfmMetalSpanV1 v;             /* [B, L, H, D] */
  AfmMetalSpanV1 q_norm_gamma;  /* [D] (HEAD_*) or [H*D] (FULL_DIM_LN) FP32 */
  AfmMetalSpanV1 k_norm_gamma;  /* [D] (HEAD_*) or [H*D] (FULL_DIM_LN) FP32 */
  AfmMetalSpanV1 q_norm_beta;   /* Optional [D] (HEAD_LN) or [H*D] (FULL_DIM_LN) FP32 */
  AfmMetalSpanV1 k_norm_beta;   /* Optional [D] (HEAD_LN) or [H*D] (FULL_DIM_LN) FP32 */
  AfmMetalSpanV1 mask_or_seqid; /* U8 [B, L] or I32 [B, L] */
  AfmMetalSpanV1 q_stats;       /* Optional [B, L, 2] FP32 scratch (FULL_DIM_LN) */
  AfmMetalSpanV1 k_stats;       /* Optional [B, L, 2] FP32 scratch (FULL_DIM_LN) */
  AfmMetalSpanV1 out;           /* [B, L, H, D] */
  AfmMetalSpanV1 lse;           /* [B, L, H] FP32 (optional) */
} AfmMetalEsmcAttnDescV1;

/* ------------------------------------------------------------------------- */
/* 5. Autoregressive ProteinMPNN Decode Loop (`afm_metal_mpnn_step_v1`)      */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_MPNN_ACT_GELU_TANH  0u
#define AFM_METAL_MPNN_ACT_RELU       1u
#define AFM_METAL_MPNN_ACT_GELU_EXACT 2u

#define AFM_METAL_MPNN_FLAG_HAS_EMBED    (1u << 0)
#define AFM_METAL_MPNN_FLAG_HAS_BIAS     (1u << 1)
#define AFM_METAL_MPNN_FLAG_HAS_GUMBEL   (1u << 2)
#define AFM_METAL_MPNN_FLAG_HAS_OMIT     (1u << 3)
#define AFM_METAL_MPNN_FLAG_WRITE_LOGITS (1u << 4)
#define AFM_METAL_MPNN_FLAG_VALID_MASK   0x1Fu

typedef struct AfmMetalMpnnStepDescV1 {
  uint32_t struct_bytes;
  uint32_t version;
  uint32_t dtype;        /* FP32, FP16, or BF16 (internal math/logits FP32). */
  uint32_t flags;
  uint32_t B;
  uint32_t L;
  uint32_t K;            /* Effective neighbors [1..64]. */
  uint32_t C;            /* Hidden width [1..128]. */
  uint32_t FF;           /* FFN width [1..512]. */
  uint32_t vocab;        /* Output vocab [1..32] (typically 21). */
  uint32_t sample_vocab; /* Argmax range [1..vocab] (typically 20). */
  uint32_t step_start;   /* Starting decode index [0..L-1]. */
  uint32_t num_steps;    /* Steps executed in ONE command buffer dispatch. */
  uint32_t act_kind;     /* AFM_METAL_MPNN_ACT_*. */
  float msg_scale;       /* 0.0f => 1.0f / 30.0f. */
  float temp;            /* Sampling temperature (> 0). */
  float eps;             /* LayerNorm epsilon. */
  uint32_t reserved;
  AfmMetalSpanV1 h_V;        /* In/Out [B, L, C] FP32 */
  AfmMetalSpanV1 h_E;        /* [B, L, K, C] dtype */
  AfmMetalSpanV1 E_idx;      /* [B, L, K] I32 */
  AfmMetalSpanV1 h_S;        /* In/Out [B, L, C] FP32 */
  AfmMetalSpanV1 decided;    /* In/Out [B, L] U8 */
  AfmMetalSpanV1 order;      /* [B, L] I32 */
  AfmMetalSpanV1 w1;         /* [C, 4*C] dtype */
  AfmMetalSpanV1 b1;         /* [C] FP32 */
  AfmMetalSpanV1 w2;         /* [C, C] dtype */
  AfmMetalSpanV1 b2;         /* [C] FP32 */
  AfmMetalSpanV1 w3;         /* [C, C] dtype */
  AfmMetalSpanV1 b3;         /* [C] FP32 */
  AfmMetalSpanV1 ln1_g;      /* [C] FP32 */
  AfmMetalSpanV1 ln1_b;      /* [C] FP32 */
  AfmMetalSpanV1 w_ff1;      /* [FF, C] dtype */
  AfmMetalSpanV1 b_ff1;      /* [FF] FP32 */
  AfmMetalSpanV1 w_ff2;      /* [C, FF] dtype */
  AfmMetalSpanV1 b_ff2;      /* [C] FP32 */
  AfmMetalSpanV1 ln2_g;      /* [C] FP32 */
  AfmMetalSpanV1 ln2_b;      /* [C] FP32 */
  AfmMetalSpanV1 w_out;      /* [vocab, C] dtype */
  AfmMetalSpanV1 b_out;      /* [vocab] FP32 */
  AfmMetalSpanV1 w_s;        /* [vocab, C] dtype (optional) */
  AfmMetalSpanV1 bias;       /* [B, L, vocab] FP32 (optional) */
  AfmMetalSpanV1 gumbel;     /* [B, L, vocab] FP32 (optional) */
  AfmMetalSpanV1 omit_mask;  /* [vocab] U8 (optional) */
  AfmMetalSpanV1 logits_out; /* [B, L, vocab] FP32 (optional) */
  AfmMetalSpanV1 tokens_out; /* [B, L] I32 */
} AfmMetalMpnnStepDescV1;

/* ------------------------------------------------------------------------- */
/* 6. Strict IEEE-FP32 Flash-IPA Forward (`afm_metal_flash_ipa_fwd_v1`)      */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_IPA_FLAG_HAS_PAIR_BIAS      (1u << 0)
#define AFM_METAL_IPA_FLAG_HAS_PAIR_VAL       (1u << 1)
#define AFM_METAL_IPA_FLAG_HAS_MASK           (1u << 2)
#define AFM_METAL_IPA_FLAG_RAW_HEAD_W         (1u << 3)
#define AFM_METAL_IPA_FLAG_NO_PAIR_TERM_SCALE (1u << 4)
#define AFM_METAL_IPA_FLAG_WRITE_PTS_NORM     (1u << 5)
#define AFM_METAL_IPA_FLAG_WRITE_LSE          (1u << 6)
#define AFM_METAL_IPA_FLAG_VALID_MASK         0x7Fu

typedef struct AfmMetalFlashIpaDescV1 {
  uint32_t struct_bytes;
  uint32_t version;
  uint32_t dtype; /* Must be AFM_METAL_DTYPE_FP32. */
  uint32_t flags;
  uint32_t B;
  uint32_t N;
  uint32_t H;    /* Supported: 1..32. */
  uint32_t C_h;  /* Supported: 1..64. */
  uint32_t N_qp; /* Supported: 0..16. */
  uint32_t N_vp; /* Supported: 1..16. */
  uint32_t C_z;  /* Supported: 0..256. */
  uint32_t reserved;
  float logit_scale_scalar; /* All 3 zero => AF2 defaults. */
  float logit_scale_point;
  float logit_scale_pair;
  float norm_eps;
  AfmMetalSpanV1 q_scalar;      /* [B, N, H, C_h] FP32 */
  AfmMetalSpanV1 k_scalar;      /* [B, N, H, C_h] FP32 */
  AfmMetalSpanV1 v_scalar;      /* [B, N, H, C_h] FP32 */
  AfmMetalSpanV1 q_pts;         /* [B, N, H, N_qp, 3] FP32 */
  AfmMetalSpanV1 k_pts;         /* [B, N, H, N_qp, 3] FP32 */
  AfmMetalSpanV1 v_pts;         /* [B, N, H, N_vp, 3] FP32 */
  AfmMetalSpanV1 rot;           /* [B, N, 3, 3] FP32 */
  AfmMetalSpanV1 trans;         /* [B, N, 3] FP32 */
  AfmMetalSpanV1 head_weights;  /* [H] FP32 */
  AfmMetalSpanV1 pair_bias;     /* [B, N, N, H] FP32 (optional) */
  AfmMetalSpanV1 z;             /* [B, N, N, C_z] FP32 (optional) */
  AfmMetalSpanV1 mask;          /* [B, N] FP32 (optional; 1=active, 0=masked) */
  AfmMetalSpanV1 out_scalar;    /* [B, N, H, C_h] FP32 */
  AfmMetalSpanV1 out_pts_local; /* [B, N, H, N_vp, 3] FP32 */
  AfmMetalSpanV1 out_pts_norm;  /* [B, N, H, N_vp] FP32 (optional) */
  AfmMetalSpanV1 out_pair;      /* [B, N, H, C_z] FP32 (optional) */
  AfmMetalSpanV1 lse;           /* [B, N, H] FP32 (optional) */
} AfmMetalFlashIpaDescV1;

/* ------------------------------------------------------------------------- */
/* 7. General Fused GEMM (+ Optional LN/Bias/Act/Gate/Residual)              */
/*    (`afm_metal_gemm_v1`)                                                  */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_GEMM_FLAG_HAS_BIAS     (1u << 0)
#define AFM_METAL_GEMM_FLAG_HAS_RESIDUAL (1u << 1)
#define AFM_METAL_GEMM_FLAG_HAS_GATE     (1u << 2)
#define AFM_METAL_GEMM_FLAG_GATE_SILU    (1u << 3)
#define AFM_METAL_GEMM_FLAG_ACT_RELU     (1u << 4)
#define AFM_METAL_GEMM_FLAG_ACT_SILU     (1u << 5)
#define AFM_METAL_GEMM_FLAG_HAS_LN       (1u << 6)
#define AFM_METAL_GEMM_FLAG_HAS_LN_BIAS  (1u << 7)
#define AFM_METAL_GEMM_FLAG_VALID_MASK   0xFFu

typedef struct AfmMetalGemmDescV1 {
  uint32_t struct_bytes;
  uint32_t version;
  uint32_t dtype;    /* FP32, FP16, or BF16 (ln_gamma/ln_beta always FP32; bias matches dtype). */
  uint32_t flags;    /* AFM_METAL_GEMM_FLAG_* */
  uint32_t M;        /* Rows of X / Out. */
  uint32_t N;        /* Cols of Out (rows of W). */
  uint32_t K;        /* Inner dim (cols of X and W). */
  float eps;         /* LayerNorm eps (when HAS_LN); 0 => 1e-5f. */
  float alpha;       /* Residual/output scale; 0 => 1.0f. */
  uint32_t reserved;
  AfmMetalSpanV1 x;        /* [M, K] dtype */
  AfmMetalSpanV1 w;        /* [N, K] dtype */
  AfmMetalSpanV1 bias;     /* [N] dtype (optional) */
  AfmMetalSpanV1 residual; /* [M, N] dtype (optional; may alias out) */
  AfmMetalSpanV1 gate;     /* [M, N] dtype (optional) */
  AfmMetalSpanV1 ln_gamma; /* [K] FP32 (optional; required if HAS_LN) */
  AfmMetalSpanV1 ln_beta;  /* [K] FP32 (optional; required if HAS_LN_BIAS) */
  AfmMetalSpanV1 out;      /* [M, N] dtype */
  AfmMetalSpanV1 scratch;  /* Optional caller workspace ([M, K] dtype when HAS_LN). */
} AfmMetalGemmDescV1;

/* ------------------------------------------------------------------------- */
/* 8. Fused LN + ReLU Pair/Single Transition (`afm_metal_pair_relu_v1`)      */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_PRELU_FLAG_HAS_LN       (1u << 0)
#define AFM_METAL_PRELU_FLAG_HAS_LN_BIAS  (1u << 1)
#define AFM_METAL_PRELU_FLAG_HAS_B1       (1u << 2)
#define AFM_METAL_PRELU_FLAG_HAS_B2       (1u << 3)
#define AFM_METAL_PRELU_FLAG_HAS_RESIDUAL (1u << 4)
#define AFM_METAL_PRELU_FLAG_VALID_MASK   0x1Fu

typedef struct AfmMetalPairReluDescV1 {
  uint32_t struct_bytes;
  uint32_t version;
  uint32_t dtype;    /* FP32, FP16, or BF16 (ln_gamma/ln_beta always FP32; b1/b2 match dtype). */
  uint32_t flags;    /* AFM_METAL_PRELU_FLAG_* */
  uint32_t M;        /* Total rows (e.g. B * L * L). */
  uint32_t C;        /* Model width. */
  uint32_t H;        /* Hidden ReLU width. */
  float eps;         /* LayerNorm eps (when HAS_LN); 0 => 1e-5f. */
  AfmMetalSpanV1 x;        /* [M, C] dtype */
  AfmMetalSpanV1 ln_gamma; /* [C] FP32 (optional) */
  AfmMetalSpanV1 ln_beta;  /* [C] FP32 (optional) */
  AfmMetalSpanV1 w1;       /* [H, C] dtype */
  AfmMetalSpanV1 b1;       /* [H] dtype (optional) */
  AfmMetalSpanV1 w2;       /* [C, H] dtype */
  AfmMetalSpanV1 b2;       /* [C] dtype (optional) */
  AfmMetalSpanV1 residual; /* [M, C] dtype (optional; may alias out) */
  AfmMetalSpanV1 out;      /* [M, C] dtype */
  AfmMetalSpanV1 scratch;  /* Optional caller workspace ([M, C]*has_ln + [M, H] aligned). */
} AfmMetalPairReluDescV1;

/* ------------------------------------------------------------------------- */
/* 9. Flash Single-Track AttentionPairBias (`afm_metal_single_apb_fwd_v1`)   */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_SAPB_FLAG_HAS_BIAS     (1u << 0)
#define AFM_METAL_SAPB_FLAG_HAS_SEQ_MASK (1u << 1)
#define AFM_METAL_SAPB_FLAG_HAS_GATE     (1u << 2)
#define AFM_METAL_SAPB_FLAG_BIAS_BHLH    (1u << 3)
#define AFM_METAL_SAPB_FLAG_WRITE_LSE    (1u << 4)
#define AFM_METAL_SAPB_FLAG_VALID_MASK   0x1Fu

typedef struct AfmMetalSingleApbDescV1 {
  uint32_t struct_bytes;
  uint32_t version;
  uint32_t dtype;    /* FP32, FP16, or BF16 (seq_mask/lse always FP32). */
  uint32_t flags;    /* AFM_METAL_SAPB_FLAG_* */
  uint32_t B;
  uint32_t L;
  uint32_t H;        /* Supported: 1..32. */
  uint32_t D;        /* Supported: 1..128. */
  float scale;       /* 0.0f => 1.0f / sqrt(D). */
  uint32_t reserved;
  AfmMetalSpanV1 q;         /* [B, L, H, D] dtype */
  AfmMetalSpanV1 k;         /* [B, L, H, D] dtype */
  AfmMetalSpanV1 v;         /* [B, L, H, D] dtype */
  AfmMetalSpanV1 pair_bias; /* [B, H, L, L] if BIAS_BHLH else [B, L, L, H] dtype (optional) */
  AfmMetalSpanV1 seq_mask;  /* [B, L] FP32 (optional; > 0 valid) */
  AfmMetalSpanV1 gate;      /* [B, L, H, D] dtype (optional sigmoid gate) */
  AfmMetalSpanV1 out;       /* [B, L, H, D] dtype */
  AfmMetalSpanV1 lse;       /* [B, L, H] FP32 (optional) */
} AfmMetalSingleApbDescV1;

/* ------------------------------------------------------------------------- */
/* 10. Full 3-Stage Quarter-Blocked TriMul (`afm_metal_trimul_full_v1`)      */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_TRIMUL_FULL_FLAG_INCOMING        (1u << 0)
#define AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK        (1u << 1)
#define AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN       (1u << 2)
#define AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN_BIAS  (1u << 3)
#define AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN      (1u << 4)
#define AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN_BIAS (1u << 5)
#define AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL    (1u << 6)
#define AFM_METAL_TRIMUL_FULL_FLAG_VALID_MASK      0x7Fu

typedef struct AfmMetalTriMulFullDescV1 {
  uint32_t struct_bytes;
  uint32_t version;
  uint32_t dtype;    /* FP32, FP16, or BF16 (LayerNorm and mask always FP32). */
  uint32_t flags;    /* AFM_METAL_TRIMUL_FULL_FLAG_* */
  uint32_t B;
  uint32_t L;
  uint32_t C;        /* Input/output pair channels. */
  uint32_t Cm;       /* Contraction channels. */
  uint32_t c_chunk;  /* 0 => auto (quarter-blocked when L >= 256 && Cm >= 64, else Cm). */
  float eps_in;      /* 0 => 1e-5f. */
  float eps_out;     /* 0 => 1e-5f. */
  uint32_t reserved;
  AfmMetalSpanV1 z;        /* [B, L, L, C] dtype */
  AfmMetalSpanV1 mask;     /* [B, L, L] FP32 (optional) */
  AfmMetalSpanV1 ln_in_g;  /* [C] FP32 (optional if !HAS_IN_LN) */
  AfmMetalSpanV1 ln_in_b;  /* [C] FP32 (optional if !HAS_IN_LN_BIAS) */
  AfmMetalSpanV1 w_a;      /* [Cm, C] dtype */
  AfmMetalSpanV1 w_ga;     /* [Cm, C] dtype */
  AfmMetalSpanV1 w_b;      /* [Cm, C] dtype */
  AfmMetalSpanV1 w_gb;     /* [Cm, C] dtype */
  AfmMetalSpanV1 ln_out_g; /* [Cm] FP32 (optional if !HAS_OUT_LN) */
  AfmMetalSpanV1 ln_out_b; /* [Cm] FP32 (optional if !HAS_OUT_LN_BIAS) */
  AfmMetalSpanV1 w_out;    /* [C, Cm] dtype */
  AfmMetalSpanV1 w_g;      /* [C, C] dtype */
  AfmMetalSpanV1 residual; /* [B, L, L, C] dtype (optional; may alias z or out) */
  AfmMetalSpanV1 out;      /* [B, L, L, C] dtype */
  AfmMetalSpanV1 scratch;  /* Optional caller workspace for x_norm, A/B planes, Y, Y_ln. */
} AfmMetalTriMulFullDescV1;

/* ------------------------------------------------------------------------- */
/* 11. Exact Two-Pass LayerNorm (`afm_metal_layernorm_v1`)                   */
/* ------------------------------------------------------------------------- */
#define AFM_METAL_LN_FLAG_HAS_BIAS (1u << 0)

typedef struct AfmMetalLayerNormDescV1 {
    uint32_t abi_version;   /* AFM_METAL_ABI_VERSION */
    uint32_t struct_size;   /* sizeof(AfmMetalLayerNormDescV1) */
    uint32_t M;             /* number of rows */
    uint32_t C;             /* row width */
    uint32_t dtype;         /* AfmMetalDtypeV1 (FP32 / FP16 / BF16) */
    uint32_t flags;         /* AFM_METAL_LN_FLAG_HAS_BIAS */
    float    eps;
    uint32_t reserved;
    AfmMetalSpanV1 x;       /* [M, C] dtype */
    AfmMetalSpanV1 gamma;   /* [C] FP32 */
    AfmMetalSpanV1 beta;    /* [C] FP32 (optional when HAS_BIAS unset) */
    AfmMetalSpanV1 out;     /* [M, C] dtype (may alias x) */
} AfmMetalLayerNormDescV1;

AFM_METAL_STATIC_ASSERT(sizeof(AfmMetalLayerNormDescV1) == 128u,
                        "AfmMetalLayerNormDescV1 must be exactly 128 bytes");

/* ------------------------------------------------------------------------- */
/* Exported C-ABI Entry Points                                               */
/* ------------------------------------------------------------------------- */
AFM_METAL_EXPORT uint32_t afm_metal_api_version(void);
AFM_METAL_EXPORT const char *afm_metal_last_error_v1(void);
AFM_METAL_EXPORT const char *afm_metal_shader_mode_v1(void);
AFM_METAL_EXPORT uint32_t afm_metal_query_modular_status_v1(void);

#define AFM_METAL_MOD_STATUS_GEMM_SG   (1u << 0)
#define AFM_METAL_MOD_STATUS_ATTN_SG   (1u << 1)
#define AFM_METAL_MOD_STATUS_TRIMUL_SG (1u << 2)
#define AFM_METAL_MOD_STATUS_GEMM_M4   (1u << 3)
#define AFM_METAL_MOD_STATUS_ATTN_M4   (1u << 4)
#define AFM_METAL_MOD_STATUS_TRIMUL_M4 (1u << 5)

AFM_METAL_EXPORT uint64_t afm_metal_pair_swiglu_scratch_bytes_v1(
    const AfmMetalPairSwigluDescV1 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_pair_relu_scratch_bytes_v1(
    const AfmMetalPairReluDescV1 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_trimul_full_scratch_bytes_v1(
    const AfmMetalTriMulFullDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_init_v1(
    void *device_obj,
    const char *metallib_path,
    const char *metal_source_path);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_init_source_v1(
    void *device_obj,
    const char *msl_source,
    size_t msl_source_len);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_query_memory_v1(
    AfmMetalMemoryInfoV1 *out);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_check_memory_fit_v1(
    uint64_t requested_bytes,
    uint64_t headroom_bytes,
    uint32_t *fits_out,
    uint32_t *recommend_chunked_out);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_pair_swiglu_v1(
    void *encoder_obj,
    const AfmMetalPairSwigluDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_triattn_fwd_v1(
    void *encoder_obj,
    const AfmMetalTriAttnDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_trimul_gate_v1(
    void *encoder_obj,
    const AfmMetalTriMulGateDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_esmc_attn_v1(
    void *encoder_obj,
    const AfmMetalEsmcAttnDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_mpnn_step_v1(
    void *encoder_obj,
    const AfmMetalMpnnStepDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_flash_ipa_fwd_v1(
    void *encoder_obj,
    const AfmMetalFlashIpaDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_gemm_v1(
    void *encoder_obj,
    const AfmMetalGemmDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_pair_relu_v1(
    void *encoder_obj,
    const AfmMetalPairReluDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_single_apb_fwd_v1(
    void *encoder_obj,
    const AfmMetalSingleApbDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_trimul_full_v1(
    void *encoder_obj,
    const AfmMetalTriMulFullDescV1 *desc);

AFM_METAL_API AfmMetalStatusV1 afm_metal_layernorm_v1(
    void* mtl_command_encoder,
    const AfmMetalLayerNormDescV1* desc);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_METAL_V1_H_ */
