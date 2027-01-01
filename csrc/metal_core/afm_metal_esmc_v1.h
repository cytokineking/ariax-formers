/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Framework-agnostic C99 ABI for the native Apple Silicon Metal N-layer
 * ESM-C / ESM2 / ESM3 Transformer stack engine (`afm_metal_esmc_stack_v1`).
 *
 * Architectural invariants:
 *   - Pure C99 / C++20 standalone header: includes only "afm_metal_v1.h"
 *     (ZERO Metal/Foundation/PyTorch/MLX/PJRT/CUDA headers).
 *   - Matches Wave 2 frozen contract Section 3 byte-for-byte.
 *   - Encodes all layers onto the caller-supplied borrowed
 *     id<MTLComputeCommandEncoder> and NEVER commits, endsEncoding, or waits.
 */
#ifndef AFM_METAL_ESMC_V1_H_
#define AFM_METAL_ESMC_V1_H_

#include "afm_metal_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_METAL_ESMC_STACK_FLAG_HAS_KEY_MASK  (1u << 0)
#define AFM_METAL_ESMC_STACK_FLAG_HAS_SEQ_ID    (1u << 1)
#define AFM_METAL_ESMC_STACK_FLAG_CAUSAL        (1u << 2)
#define AFM_METAL_ESMC_STACK_FLAG_ROPE_INTERL   (1u << 3) /* interleaved vs split-half RoPE */
#define AFM_METAL_ESMC_STACK_FLAG_FFN_GELU      (1u << 4) /* GELU FFN (ESM2) else SwiGLU (ESM-C) */
#define AFM_METAL_ESMC_STACK_FLAG_HAS_FINAL_LN  (1u << 5)
#define AFM_METAL_ESMC_STACK_FLAG_HAS_S_COMBINE (1u << 6) /* streaming weighted layer sum [B, L, C] */
#define AFM_METAL_ESMC_STACK_FLAG_VALID_MASK    0x7Fu

typedef struct AfmMetalEsmcBlockV1 {
  AfmMetalSpanV1 attn_ln_g, attn_ln_b;   /* [C] FP32 */
  AfmMetalSpanV1 w_qkv;                  /* [3 * H * D, C] fused QKV (matching ESM-C layernorm_qkv) */
  AfmMetalSpanV1 b_qkv;                  /* [3 * H * D] optional (dtype) */
  AfmMetalSpanV1 q_norm_g, q_norm_b;     /* [H*D] or [D] FP32 optional */
  AfmMetalSpanV1 k_norm_g, k_norm_b;     /* [H*D] or [D] FP32 optional */
  AfmMetalSpanV1 w_o;                    /* [C, H * D] */
  AfmMetalSpanV1 b_o;                    /* [C] optional (dtype) */
  AfmMetalSpanV1 ffn_ln_g, ffn_ln_b;     /* [C] FP32 */
  AfmMetalSpanV1 w_gate_or_1;            /* [H_ff, C] (SwiGLU w_gate OR GELU w1) */
  AfmMetalSpanV1 w_val;                  /* [H_ff, C] (SwiGLU w_val; NULL for GELU) */
  AfmMetalSpanV1 b_1;                    /* [H_ff] optional (GELU b1, dtype) */
  AfmMetalSpanV1 w_down_or_2;            /* [C, H_ff] */
  AfmMetalSpanV1 b_down_or_2;            /* [C] optional (FP32 for SwiGLU, dtype for GELU) */
  float          attn_res_scale;         /* default 1.0f (0.0f treated as 1.0f) */
  float          ffn_res_scale;          /* default 1.0f (0.0f treated as 1.0f) */
  float          s_combine_weight;       /* scalar weight when HAS_S_COMBINE */
  uint32_t       reserved;
} AfmMetalEsmcBlockV1;

typedef struct AfmMetalEsmcStackDescV1 {
  uint32_t abi_version;   /* AFM_METAL_ABI_VERSION */
  uint32_t struct_size;   /* sizeof(AfmMetalEsmcStackDescV1) */
  uint32_t B;
  uint32_t L;
  uint32_t C;             /* model dim (e.g. 960, 1152, 1280, 1536, 2560) */
  uint32_t H;             /* heads */
  uint32_t D;             /* head dim (64 or 128) */
  uint32_t H_ff;          /* FFN hidden dim */
  uint32_t n_blocks;
  uint32_t dtype;         /* AfmMetalDtypeV1 */
  uint32_t norm_kind;     /* AfmMetalEsmcNormKindV1 (NONE/HEAD_RMS/FULL_DIM_LN/HEAD_LN) */
  uint32_t flags;         /* AFM_METAL_ESMC_STACK_FLAG_* */
  float    eps;           /* LN/RMSNorm eps */
  float    scale;         /* attn scale (0 => 1/sqrt(D)) */
  const AfmMetalEsmcBlockV1* blocks; /* host pointer to array[n_blocks] */
  AfmMetalSpanV1 x_inout;        /* [B, L, C] updated in-place */
  AfmMetalSpanV1 cos_buf;        /* [L, D/2] FP32 */
  AfmMetalSpanV1 sin_buf;        /* [L, D/2] FP32 */
  AfmMetalSpanV1 mask_or_seqid;  /* [B, L] u8 or i32 (optional; mutually exclusive) */
  AfmMetalSpanV1 final_ln_g, final_ln_b; /* [C] FP32 (optional) */
  AfmMetalSpanV1 s_combine_out;  /* [B, L, C] FP32 (optional when HAS_S_COMBINE; initialized by engine with w0 * x_in if s_combine_w0 != 0) */
  float          s_combine_w0;   /* embedding layer weight for s_combine */
  uint32_t       reserved;
  AfmMetalSpanV1 workspace;      /* single offset-aliased scratch buffer */
} AfmMetalEsmcStackDescV1;

#if defined(__cplusplus)
#define AFM_METAL_ESMC_SA(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_METAL_ESMC_SA(cond, msg) _Static_assert((cond), msg)
#else
#define AFM_METAL_ESMC_CAT_IMPL(a, b) a##b
#define AFM_METAL_ESMC_CAT(a, b) AFM_METAL_ESMC_CAT_IMPL(a, b)
#define AFM_METAL_ESMC_SA(cond, msg) \
  typedef char AFM_METAL_ESMC_CAT(afm_metal_esmc_sa_, __LINE__)[(cond) ? 1 : -1]
#endif

AFM_METAL_ESMC_SA(sizeof(AfmMetalEsmcBlockV1) == 424u,
                  "AfmMetalEsmcBlockV1 must be exactly 424 bytes");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcBlockV1, attn_res_scale) == 408u,
                  "AfmMetalEsmcBlockV1.attn_res_scale must be at byte 408");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcBlockV1, ffn_res_scale) == 412u,
                  "AfmMetalEsmcBlockV1.ffn_res_scale must be at byte 412");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcBlockV1, s_combine_weight) == 416u,
                  "AfmMetalEsmcBlockV1.s_combine_weight must be at byte 416");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcBlockV1, reserved) == 420u,
                  "AfmMetalEsmcBlockV1.reserved must be at byte 420");

AFM_METAL_ESMC_SA(sizeof(AfmMetalEsmcStackDescV1) == 264u,
                  "AfmMetalEsmcStackDescV1 must be exactly 264 bytes");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcStackDescV1, blocks) == 56u,
                  "AfmMetalEsmcStackDescV1.blocks must be at byte 56");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcStackDescV1, x_inout) == 64u,
                  "AfmMetalEsmcStackDescV1.x_inout must be at byte 64");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcStackDescV1, cos_buf) == 88u,
                  "AfmMetalEsmcStackDescV1.cos_buf must be at byte 88");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcStackDescV1, sin_buf) == 112u,
                  "AfmMetalEsmcStackDescV1.sin_buf must be at byte 112");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcStackDescV1, mask_or_seqid) == 136u,
                  "AfmMetalEsmcStackDescV1.mask_or_seqid must be at byte 136");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcStackDescV1, final_ln_g) == 160u,
                  "AfmMetalEsmcStackDescV1.final_ln_g must be at byte 160");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcStackDescV1, final_ln_b) == 184u,
                  "AfmMetalEsmcStackDescV1.final_ln_b must be at byte 184");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcStackDescV1, s_combine_out) == 208u,
                  "AfmMetalEsmcStackDescV1.s_combine_out must be at byte 208");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcStackDescV1, s_combine_w0) == 232u,
                  "AfmMetalEsmcStackDescV1.s_combine_w0 must be at byte 232");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcStackDescV1, workspace) == 240u,
                  "AfmMetalEsmcStackDescV1.workspace must be at byte 240");

typedef struct AfmMetalEsmcCombineLnOptV1 {
  uint32_t struct_size;    /* sizeof(AfmMetalEsmcCombineLnOptV1) == 64 */
  uint32_t post_final_ln;  /* 1 => accumulate final layer (n_blocks-1) AFTER final_ln */
  float    ln_eps;         /* <= 0 => desc->eps */
  uint32_t reserved;
  AfmMetalSpanV1 ln_g;     /* [C] FP32 optional; if buffer != NULL apply LN before combine */
  AfmMetalSpanV1 ln_b;     /* [C] FP32 optional; requires ln_g.buffer != NULL */
} AfmMetalEsmcCombineLnOptV1;

AFM_METAL_ESMC_SA(sizeof(AfmMetalEsmcCombineLnOptV1) == 64u,
                  "AfmMetalEsmcCombineLnOptV1 must be 64 bytes");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcCombineLnOptV1, ln_g) == 16u,
                  "AfmMetalEsmcCombineLnOptV1.ln_g must be at byte 16");
AFM_METAL_ESMC_SA(offsetof(AfmMetalEsmcCombineLnOptV1, ln_b) == 40u,
                  "AfmMetalEsmcCombineLnOptV1.ln_b must be at byte 40");

AFM_METAL_API uint64_t afm_metal_esmc_workspace_bytes_v1(
    const AfmMetalEsmcStackDescV1* desc);

AFM_METAL_API AfmMetalStatusV1 afm_metal_esmc_stack_v1(
    void* mtl_command_encoder,
    const AfmMetalEsmcStackDescV1* desc);

AFM_METAL_API AfmMetalStatusV1 afm_metal_esmc_stack_combine_ln_v1(
    void* mtl_command_encoder,
    const AfmMetalEsmcStackDescV1* desc,
    const AfmMetalEsmcCombineLnOptV1* combine_ln_opt);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_METAL_ESMC_V1_H_ */
