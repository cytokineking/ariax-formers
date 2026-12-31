/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Framework-agnostic pure C99 ABI for integrating Ariax Formers' native
 * Apple Silicon Metal backend (`libariax_formers_core_metal.dylib`) with
 * external JAX-Metal backends (`metaljax` and `dfm/jax-graft`).
 *
 * Architectural invariants:
 *   - Pure C99 / C++20 standalone header: ZERO Metal/Foundation/ObjC/PyTorch/
 *     JAX/MLX/PJRT/XLA headers are included here.
 *   - Zero host copies & zero GPU completion waits on dispatch entry points:
 *       * `metaljax` mode: pass a borrowed `MTLComputeCommandEncoder*`
 *         (`enc.get_command_encoder()`) in `ctx->mtl_command_encoder` with
 *         `ctx->mtl_command_buffer == NULL`. Encodes directly onto the open
 *         encoder and NEVER calls `endEncoding`, `commit`, or
 *         `waitUntilCompleted`.
 *       * `jax-graft` mode: pass a borrowed `MTLCommandBuffer*` (from
 *         `rt::Stream::EncodeExternal`) in `ctx->mtl_command_buffer` with
 *         `ctx->mtl_command_encoder == NULL`. Opens a local
 *         `MTLComputeCommandEncoder`, encodes, and calls `endEncoding`
 *         (including on error paths); NEVER calls `commit` or
 *         `waitUntilCompleted`.
 *   - Every buffer view carries a borrowed opaque `id<MTLBuffer>` /
 *     `MTL::Buffer*`, exact `byte_offset`, accessible `byte_length`, element
 *     dtype, and contiguous row-major shape (`dims[0..rank-1]`).
 */
#ifndef AFM_JAX_METAL_FFI_H_
#define AFM_JAX_METAL_FFI_H_

#include <stddef.h>
#include <stdint.h>

#ifndef AFM_JAX_METAL_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define AFM_JAX_METAL_EXPORT __attribute__((visibility("default")))
#else
#define AFM_JAX_METAL_EXPORT
#endif
#endif

#if defined(__cplusplus)
#define AFM_JAX_METAL_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_JAX_METAL_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#else
#define AFM_JAX_METAL_CAT_IMPL(a, b) a##b
#define AFM_JAX_METAL_CAT(a, b) AFM_JAX_METAL_CAT_IMPL(a, b)
#define AFM_JAX_METAL_STATIC_ASSERT(cond, msg) \
  typedef char AFM_JAX_METAL_CAT(afm_jax_metal_sa_, __LINE__)[(cond) ? 1 : -1]
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_JAX_METAL_FFI_ABI_VERSION 1u
#define AFM_JAX_METAL_FFI_MAX_RANK    6u

/* Status codes (match AfmMetalStatusV1 1-for-1). */
typedef enum AfmJaxMetalStatusV1 {
  AFM_JAX_METAL_OK = 0,
  AFM_JAX_METAL_ERR_INVALID_ARG = 1,
  AFM_JAX_METAL_ERR_UNSUPPORTED = 2,
  AFM_JAX_METAL_ERR_NO_DEVICE = 3,
  AFM_JAX_METAL_ERR_COMPILE = 4,
  AFM_JAX_METAL_ERR_OOM_PREFLIGHT = 5,
  AFM_JAX_METAL_ERR_ALIGNMENT = 6,
  AFM_JAX_METAL_ERR_RUNTIME = 7
} AfmJaxMetalStatusV1;

/* Element dtype codes (match AfmMetalDtypeV1 1-for-1). */
typedef enum AfmJaxMetalDtypeV1 {
  AFM_JAX_METAL_DTYPE_FP32 = 0,
  AFM_JAX_METAL_DTYPE_FP16 = 1,
  AFM_JAX_METAL_DTYPE_BF16 = 2,
  AFM_JAX_METAL_DTYPE_I32 = 3,
  AFM_JAX_METAL_DTYPE_U8 = 4
} AfmJaxMetalDtypeV1;

/*
 * Borrowed Metal execution context (exact 24 bytes, align 8).
 *
 * Callers must supply EXACTLY ONE of:
 *   - `mtl_command_encoder` (borrowed `id<MTLComputeCommandEncoder>`, e.g.
 *     `metaljax`'s `mlx::core::metal::CommandEncoder::get_command_encoder()`),
 *   - `mtl_command_buffer` (borrowed `id<MTLCommandBuffer>`, e.g. `jax-graft`'s
 *     `rt::Stream::EncodeExternal` callback argument).
 *
 * `mtl_device` is optional; when non-NULL it is validated to match the device
 * owning the supplied encoder or command buffer.
 */
typedef struct AfmJaxMetalContextV1 {
  void *mtl_device;          /* +0  Optional borrowed id<MTLDevice> / MTL::Device* */
  void *mtl_command_encoder; /* +8  Borrowed id<MTLComputeCommandEncoder> (metaljax mode) */
  void *mtl_command_buffer;  /* +16 Borrowed id<MTLCommandBuffer> (jax-graft mode) */
} AfmJaxMetalContextV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalContextV1) == 24u,
                            "AfmJaxMetalContextV1 must be exactly 24 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalContextV1, mtl_command_encoder) == 8u,
                            "AfmJaxMetalContextV1.mtl_command_encoder must be at byte 8");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalContextV1, mtl_command_buffer) == 16u,
                            "AfmJaxMetalContextV1.mtl_command_buffer must be at byte 16");

/*
 * Borrowed contiguous row-major Metal buffer view (exact 56 bytes, align 8).
 *
 * For absent optional slots, set `mtl_buffer = NULL`, `byte_offset = 0`,
 * `byte_length = 0`, `rank = 0`, and zero `dims`. Trailing entries
 * `dims[rank..5]` must be 0.
 */
typedef struct AfmJaxMetalBufferViewV1 {
  void *mtl_buffer;     /* +0  Borrowed opaque id<MTLBuffer> / MTL::Buffer* */
  uint64_t byte_offset; /* +8  Exact byte offset into mtl_buffer */
  uint64_t byte_length; /* +16 Accessible byte length from byte_offset */
  uint32_t dtype;       /* +24 AfmJaxMetalDtypeV1 */
  uint32_t rank;        /* +28 Number of active dims (0..6) */
  uint32_t dims[AFM_JAX_METAL_FFI_MAX_RANK]; /* +32 Row-major shape */
} AfmJaxMetalBufferViewV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalBufferViewV1) == 56u,
                            "AfmJaxMetalBufferViewV1 must be exactly 56 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalBufferViewV1, byte_offset) == 8u,
                            "AfmJaxMetalBufferViewV1.byte_offset must be at byte 8");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalBufferViewV1, byte_length) == 16u,
                            "AfmJaxMetalBufferViewV1.byte_length must be at byte 16");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalBufferViewV1, dtype) == 24u,
                            "AfmJaxMetalBufferViewV1.dtype must be at byte 24");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalBufferViewV1, rank) == 28u,
                            "AfmJaxMetalBufferViewV1.rank must be at byte 28");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalBufferViewV1, dims) == 32u,
                            "AfmJaxMetalBufferViewV1.dims must be at byte 32");

/* ------------------------------------------------------------------------- */
/* 1. Flash Triangle Attention Forward (`afm_jax_metal_ffi_triattn_fwd_v1`)  */
/* ------------------------------------------------------------------------- */
/* Flags match AFM_METAL_TRIATTN_FLAG_* bit-for-bit. */
#define AFM_JAX_METAL_TRIATTN_FLAG_ENDING         (1u << 0)
#define AFM_JAX_METAL_TRIATTN_FLAG_HAS_BIAS       (1u << 1)
#define AFM_JAX_METAL_TRIATTN_FLAG_BIAS_BHLH      (1u << 2)
#define AFM_JAX_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE (1u << 3)
#define AFM_JAX_METAL_TRIATTN_FLAG_HAS_MASK       (1u << 4)
#define AFM_JAX_METAL_TRIATTN_FLAG_HAS_GATE       (1u << 5)
#define AFM_JAX_METAL_TRIATTN_FLAG_WRITE_LSE      (1u << 6)
#define AFM_JAX_METAL_TRIATTN_FLAG_VALID_MASK     0x7Fu

/*
 * Attributes for `afm_jax_metal_ffi_triattn_fwd_v1` (exact 24 bytes, align 4).
 *
 * Canonical slot mapping:
 *   inputs[0]: q         [B, L, L, H, D]       (FP32/FP16/BF16, required)
 *   inputs[1]: k         [B, L, L, H, D]       (same dtype as q, required)
 *   inputs[2]: v         [B, L, L, H, D]       (same dtype as q, required)
 *   inputs[3]: pair_bias [B, L, L, H] or [B, H, L, L] if BIAS_BHLH (optional)
 *   inputs[4]: mask      [B, L, L] FP32        (0=masked, !=0=valid, optional)
 *   inputs[5]: gate      [B, L, L, H, D]       (same dtype as q, optional)
 *   outputs[0]: out      [B, L, L, H, D]       (same dtype as q, required)
 *   outputs[1]: lse      [B, L, L, H] FP32     (optional; required if WRITE_LSE)
 */
typedef struct AfmJaxMetalTriAttnAttrV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmJaxMetalTriAttnAttrV1) */
  uint32_t version;      /* +4  Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;        /* +8  AFM_JAX_METAL_TRIATTN_FLAG_* */
  float scale;           /* +12 0.0f => 1.0f / sqrt(D) */
  uint32_t reserved0;    /* +16 Must be 0 */
  uint32_t reserved1;    /* +20 Must be 0 */
} AfmJaxMetalTriAttnAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalTriAttnAttrV1) == 24u,
                            "AfmJaxMetalTriAttnAttrV1 must be exactly 24 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalTriAttnAttrV1, scale) == 12u,
                            "AfmJaxMetalTriAttnAttrV1.scale must be at byte 12");

/* ------------------------------------------------------------------------- */
/* 2. General Fused GEMM (`afm_jax_metal_ffi_gemm_v1`)                       */
/* ------------------------------------------------------------------------- */
/* Flags match AFM_METAL_GEMM_FLAG_* bit-for-bit. */
#define AFM_JAX_METAL_GEMM_FLAG_HAS_BIAS     (1u << 0)
#define AFM_JAX_METAL_GEMM_FLAG_HAS_RESIDUAL (1u << 1)
#define AFM_JAX_METAL_GEMM_FLAG_HAS_GATE     (1u << 2)
#define AFM_JAX_METAL_GEMM_FLAG_GATE_SILU    (1u << 3)
#define AFM_JAX_METAL_GEMM_FLAG_ACT_RELU     (1u << 4)
#define AFM_JAX_METAL_GEMM_FLAG_ACT_SILU     (1u << 5)
#define AFM_JAX_METAL_GEMM_FLAG_HAS_LN       (1u << 6)
#define AFM_JAX_METAL_GEMM_FLAG_HAS_LN_BIAS  (1u << 7)
#define AFM_JAX_METAL_GEMM_FLAG_VALID_MASK   0xFFu

/*
 * Attributes for `afm_jax_metal_ffi_gemm_v1` (exact 24 bytes, align 4).
 *
 * Computes `out = alpha * act(norm(x) @ w^T + bias) * gate_fn(gate) + residual`
 * with row-major weights `w[N, K]`.
 *
 * Canonical slot mapping:
 *   inputs[0]: x        [M, K] (FP32/FP16/BF16, required)
 *   inputs[1]: w        [N, K] (same dtype as x, required)
 *   inputs[2]: bias     [N]    (same dtype as x, optional: HAS_BIAS)
 *   inputs[3]: residual [M, N] (same dtype as x, optional: HAS_RESIDUAL; may alias out)
 *   inputs[4]: gate     [M, N] (same dtype as x, optional: HAS_GATE)
 *   inputs[5]: ln_gamma [K]    (FP32, optional: HAS_LN)
 *   inputs[6]: ln_beta  [K]    (FP32, optional: HAS_LN_BIAS; requires HAS_LN)
 *   inputs[7]: scratch  [M, K] dtype or [>= M*K*eb] U8 (optional workspace when HAS_LN)
 *   outputs[0]: out     [M, N] (same dtype as x, required)
 */
typedef struct AfmJaxMetalGemmAttrV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmJaxMetalGemmAttrV1) */
  uint32_t version;      /* +4  Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;        /* +8  AFM_JAX_METAL_GEMM_FLAG_* */
  float eps;             /* +12 LayerNorm eps when HAS_LN (0.0f => 1e-5f) */
  float alpha;           /* +16 Output/residual scale (0.0f => 1.0f) */
  uint32_t reserved;     /* +20 Must be 0 */
} AfmJaxMetalGemmAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalGemmAttrV1) == 24u,
                            "AfmJaxMetalGemmAttrV1 must be exactly 24 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalGemmAttrV1, eps) == 12u,
                            "AfmJaxMetalGemmAttrV1.eps must be at byte 12");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalGemmAttrV1, alpha) == 16u,
                            "AfmJaxMetalGemmAttrV1.alpha must be at byte 16");

/* ------------------------------------------------------------------------- */
/* 3. Flash Single-Track AttentionPairBias (`afm_metal_ffi.single_apb_fwd_v1`) */
/* ------------------------------------------------------------------------- */
#define AFM_JAX_METAL_SAPB_FLAG_HAS_BIAS     (1u << 0)
#define AFM_JAX_METAL_SAPB_FLAG_HAS_SEQ_MASK (1u << 1)
#define AFM_JAX_METAL_SAPB_FLAG_HAS_GATE     (1u << 2)
#define AFM_JAX_METAL_SAPB_FLAG_BIAS_BHLH    (1u << 3)
#define AFM_JAX_METAL_SAPB_FLAG_WRITE_LSE    (1u << 4)
#define AFM_JAX_METAL_SAPB_FLAG_VALID_MASK   0x1Fu

typedef struct AfmJaxMetalSingleApbAttrV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmJaxMetalSingleApbAttrV1) */
  uint32_t version;      /* +4  Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;        /* +8  AFM_JAX_METAL_SAPB_FLAG_* */
  float scale;           /* +12 0.0f => 1.0f / sqrt(D) */
  uint32_t reserved0;    /* +16 Must be 0 */
  uint32_t reserved1;    /* +20 Must be 0 */
} AfmJaxMetalSingleApbAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalSingleApbAttrV1) == 24u,
                            "AfmJaxMetalSingleApbAttrV1 must be exactly 24 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalSingleApbAttrV1, scale) == 12u,
                            "AfmJaxMetalSingleApbAttrV1.scale must be at byte 12");

/* ------------------------------------------------------------------------- */
/* 4. Full 3-Stage Quarter-Blocked TriMul (`afm_metal_ffi.trimul_full_v1`)   */
/* ------------------------------------------------------------------------- */
#define AFM_JAX_METAL_TRIMUL_FLAG_INCOMING        (1u << 0)
#define AFM_JAX_METAL_TRIMUL_FLAG_HAS_MASK        (1u << 1)
#define AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN       (1u << 2)
#define AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN_BIAS  (1u << 3)
#define AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN      (1u << 4)
#define AFM_JAX_METAL_TRIMUL_FLAG_HAS_OUT_LN_BIAS (1u << 5)
#define AFM_JAX_METAL_TRIMUL_FLAG_HAS_RESIDUAL    (1u << 6)
#define AFM_JAX_METAL_TRIMUL_FLAG_VALID_MASK      0x7Fu

typedef struct AfmJaxMetalTriMulAttrV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmJaxMetalTriMulAttrV1) */
  uint32_t version;      /* +4  Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;        /* +8  AFM_JAX_METAL_TRIMUL_FLAG_* */
  uint32_t c_chunk;      /* +12 0 => auto */
  float eps_in;          /* +16 0.0f => 1e-5f */
  float eps_out;         /* +20 0.0f => 1e-5f */
  uint32_t reserved0;    /* +24 Must be 0 */
  uint32_t reserved1;    /* +28 Must be 0 */
} AfmJaxMetalTriMulAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalTriMulAttrV1) == 32u,
                            "AfmJaxMetalTriMulAttrV1 must be exactly 32 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalTriMulAttrV1, eps_in) == 16u,
                            "AfmJaxMetalTriMulAttrV1.eps_in must be at byte 16");

/* ------------------------------------------------------------------------- */
/* 5. Fused LN + SwiGLU Transition (`afm_metal_ffi.pair_swiglu_v1`)          */
/* ------------------------------------------------------------------------- */
#define AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN        (1u << 0)
#define AFM_JAX_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN (1u << 1)
#define AFM_JAX_METAL_PSWIGLU_FLAG_HAS_RESIDUAL  (1u << 2)
#define AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN_BIAS   (1u << 3)
#define AFM_JAX_METAL_PSWIGLU_FLAG_VALID_MASK    0x0Fu

typedef struct AfmJaxMetalSwiGluAttrV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmJaxMetalSwiGluAttrV1) */
  uint32_t version;      /* +4  Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;        /* +8  AFM_JAX_METAL_PSWIGLU_FLAG_* */
  float eps;             /* +12 0.0f => 1e-5f */
  uint32_t reserved0;    /* +16 Must be 0 */
  uint32_t reserved1;    /* +20 Must be 0 */
} AfmJaxMetalSwiGluAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalSwiGluAttrV1) == 24u,
                            "AfmJaxMetalSwiGluAttrV1 must be exactly 24 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalSwiGluAttrV1, eps) == 12u,
                            "AfmJaxMetalSwiGluAttrV1.eps must be at byte 12");

/* ------------------------------------------------------------------------- */
/* 6. Windowed Atom / SWA Attention (`afm_metal_ffi.atom_window_attn_v1`)    */
/* ------------------------------------------------------------------------- */
#define AFM_JAX_METAL_AWATTN_FLAG_SLIDING_WINDOW (1u << 0)
#define AFM_JAX_METAL_AWATTN_FLAG_HAS_BIAS       (1u << 1)
#define AFM_JAX_METAL_AWATTN_FLAG_BIAS_BHQK      (1u << 2)
#define AFM_JAX_METAL_AWATTN_FLAG_HAS_MASK       (1u << 3)
#define AFM_JAX_METAL_AWATTN_FLAG_HAS_GATE       (1u << 4)
#define AFM_JAX_METAL_AWATTN_FLAG_WRITE_LSE      (1u << 5)
#define AFM_JAX_METAL_AWATTN_FLAG_VALID_MASK     0x3Fu

typedef struct AfmJaxMetalAtomWindowAttrV1 {
  uint32_t struct_bytes;  /* +0  Must equal sizeof(AfmJaxMetalAtomWindowAttrV1) */
  uint32_t version;       /* +4  Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;         /* +8  AFM_JAX_METAL_AWATTN_FLAG_* */
  uint32_t window_radius; /* +12 SWA radius R (0 in block-local mode) */
  float scale;            /* +16 0.0f => 1.0f / sqrt(D) */
  uint32_t reserved0;     /* +20 Must be 0 */
  uint32_t reserved1;     /* +24 Must be 0 */
  uint32_t reserved2;     /* +28 Must be 0 */
} AfmJaxMetalAtomWindowAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalAtomWindowAttrV1) == 32u,
                            "AfmJaxMetalAtomWindowAttrV1 must be exactly 32 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalAtomWindowAttrV1, scale) == 16u,
                            "AfmJaxMetalAtomWindowAttrV1.scale must be at byte 16");

/* ------------------------------------------------------------------------- */
/* 7. Strict IEEE-FP32 Horn Alignment (`afm_metal_ffi.horn_align_v1`)        */
/* ------------------------------------------------------------------------- */
#define AFM_JAX_METAL_HORN_FLAG_HAS_WEIGHTS (1u << 0)
#define AFM_JAX_METAL_HORN_FLAG_WRITE_ROT   (1u << 1)
#define AFM_JAX_METAL_HORN_FLAG_WRITE_TRANS (1u << 2)
#define AFM_JAX_METAL_HORN_FLAG_VALID_MASK  0x07u

typedef struct AfmJaxMetalHornAlignAttrV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmJaxMetalHornAlignAttrV1) */
  uint32_t version;      /* +4  Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;        /* +8  AFM_JAX_METAL_HORN_FLAG_* */
  uint32_t reserved0;    /* +12 Must be 0 */
} AfmJaxMetalHornAlignAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalHornAlignAttrV1) == 16u,
                            "AfmJaxMetalHornAlignAttrV1 must be exactly 16 bytes");

/* ------------------------------------------------------------------------- */
/* 8. Whole-Stack AF3 Engines (`pairformer_stack`, `msa_stack`, `dtrans`)    */
/* ------------------------------------------------------------------------- */
#define AFM_JAX_METAL_SLOT_ABSENT           0xFFFFu
#define AFM_JAX_METAL_PF_HEADER_SLOTS       4u
#define AFM_JAX_METAL_PF_BLOCK_STRIDE       64u
#define AFM_JAX_METAL_MSA_HEADER_SLOTS      5u
#define AFM_JAX_METAL_MSA_BLOCK_STRIDE      69u
#define AFM_JAX_METAL_DTRANS_HEADER_SLOTS   4u
#define AFM_JAX_METAL_DTRANS_BLOCK_STRIDE   30u

#define AFM_JAX_METAL_PF_FLAG_HAS_SINGLE       (1u << 0)
#define AFM_JAX_METAL_PF_FLAG_HAS_PAIR_MASK    (1u << 1)
#define AFM_JAX_METAL_PF_FLAG_HAS_SEQ_MASK     (1u << 2)
#define AFM_JAX_METAL_PF_FLAG_TRANS_IS_RELU    (1u << 3)
#define AFM_JAX_METAL_PF_FLAG_SINGLE_IS_RELU   (1u << 4)
#define AFM_JAX_METAL_PF_FLAG_HAS_TA_BIAS_BHLH (1u << 5)
#define AFM_JAX_METAL_PF_FLAG_PAIR_LN_HAS_BIAS              (1u << 6)
#define AFM_JAX_METAL_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE (1u << 7)
#define AFM_JAX_METAL_PF_FLAG_VALID_MASK                    0xFFu

/*
 * Header for `afm_metal_ffi.pairformer_stack_fwd_v1` (exact 80 bytes).
 * If `slot_table_len == 0`: flat layout with `4 + n_blocks * 64` input views.
 * If `slot_table_len != 0`: must equal `4 + n_blocks * 64` and be followed by
 * `slot_table_len` little-endian `uint16_t` operand indices (`0xFFFF` = absent).
 */
typedef struct AfmJaxMetalPairformerStackAttrV1 {
  uint32_t struct_bytes;   /* +0  80 */
  uint32_t version;        /* +4  AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;          /* +8  AFM_JAX_METAL_PF_FLAG_* */
  uint32_t dtype;          /* +12 FP32/FP16/BF16 */
  uint32_t B;              /* +16 */
  uint32_t L;              /* +20 */
  uint32_t C_z;            /* +24 */
  uint32_t C_m;            /* +28 */
  uint32_t H_ta;           /* +32 */
  uint32_t D_ta;           /* +36 */
  uint32_t H_z_ff;         /* +40 */
  uint32_t C_s;            /* +44 */
  uint32_t H_s;            /* +48 */
  uint32_t D_s;            /* +52 */
  uint32_t H_s_ff;         /* +56 */
  uint32_t n_blocks;       /* +60 */
  uint32_t n_passes;       /* +64 */
  float eps;               /* +68 0.0f => 1e-5f */
  uint32_t header_inputs;  /* +72 Must equal AFM_JAX_METAL_PF_HEADER_SLOTS (4) */
  uint32_t slot_table_len; /* +76 0 or 4 + n_blocks * 64 */
} AfmJaxMetalPairformerStackAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalPairformerStackAttrV1) == 80u,
                            "AfmJaxMetalPairformerStackAttrV1 must be exactly 80 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalPairformerStackAttrV1, eps) == 68u,
                            "AfmJaxMetalPairformerStackAttrV1.eps must be at byte 68");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalPairformerStackAttrV1, slot_table_len) == 76u,
                            "AfmJaxMetalPairformerStackAttrV1.slot_table_len must be at byte 76");

#define AFM_JAX_METAL_MSA_STACK_FLAG_HAS_MSA_MASK        (1u << 0)
#define AFM_JAX_METAL_MSA_STACK_FLAG_HAS_PAIR_MASK       (1u << 1)
#define AFM_JAX_METAL_MSA_STACK_FLAG_HAS_SEQ_MASK        (1u << 2)
#define AFM_JAX_METAL_MSA_STACK_FLAG_OPM_AFTER_PWA       (1u << 3)
#define AFM_JAX_METAL_MSA_STACK_FLAG_SKIP_LAST_MSA       (1u << 4)
#define AFM_JAX_METAL_MSA_STACK_FLAG_OPM_BIAS_AFTER_MEAN (1u << 5)
#define AFM_JAX_METAL_MSA_STACK_FLAG_PAIR_TRANS_RELU     (1u << 6)
#define AFM_JAX_METAL_MSA_STACK_FLAG_MSA_TRANS_RELU              (1u << 7)
#define AFM_JAX_METAL_MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE (1u << 8)
#define AFM_JAX_METAL_MSA_STACK_FLAG_VALID_MASK                  0x1FFu

/*
 * Header for `afm_metal_ffi.msa_stack_fwd_v1` (exact 88 bytes).
 * If `slot_table_len == 0`: flat layout with `5 + n_blocks * 69` input views.
 * If `slot_table_len != 0`: must equal `5 + n_blocks * 69` and be followed by
 * `slot_table_len` little-endian `uint16_t` operand indices (`0xFFFF` = absent).
 */
typedef struct AfmJaxMetalMsaStackAttrV1 {
  uint32_t struct_bytes;   /* +0  88 */
  uint32_t version;        /* +4  AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;          /* +8  AFM_JAX_METAL_MSA_STACK_FLAG_* */
  uint32_t dtype;          /* +12 FP32/FP16/BF16 */
  uint32_t B;              /* +16 */
  uint32_t S;              /* +20 */
  uint32_t L;              /* +24 */
  uint32_t C_m;            /* +28 */
  uint32_t C_z;            /* +32 */
  uint32_t C_o;            /* +36 */
  uint32_t H_pwa;          /* +40 */
  uint32_t D_pwa;          /* +44 */
  uint32_t H_m_ff;         /* +48 */
  uint32_t C_tm;           /* +52 */
  uint32_t H_ta;           /* +56 */
  uint32_t D_ta;           /* +60 */
  uint32_t H_z_ff;         /* +64 */
  uint32_t chunk_s;        /* +68 */
  uint32_t n_blocks;       /* +72 */
  float eps;               /* +76 0.0f => 1e-5f */
  float opm_eps;           /* +80 0.0f => 1e-3f */
  uint32_t slot_table_len; /* +84 0 or 5 + n_blocks * 69 */
} AfmJaxMetalMsaStackAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalMsaStackAttrV1) == 88u,
                            "AfmJaxMetalMsaStackAttrV1 must be exactly 88 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalMsaStackAttrV1, eps) == 76u,
                            "AfmJaxMetalMsaStackAttrV1.eps must be at byte 76");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalMsaStackAttrV1, slot_table_len) == 84u,
                            "AfmJaxMetalMsaStackAttrV1.slot_table_len must be at byte 84");

#define AFM_JAX_METAL_DTRANS_FLAG_HAS_Z            (1u << 0)
#define AFM_JAX_METAL_DTRANS_FLAG_HAS_HOISTED_BIAS (1u << 1)
#define AFM_JAX_METAL_DTRANS_FLAG_BIAS_BHLL        (1u << 2)
#define AFM_JAX_METAL_DTRANS_FLAG_HAS_SEQ_MASK     (1u << 3)
#define AFM_JAX_METAL_DTRANS_FLAG_VALID_MASK       0x0Fu

/*
 * Header for `afm_metal_ffi.diff_transformer_fwd_v1` (exact 72 bytes).
 * If `slot_table_len == 0`: flat layout with `4 + n_blocks * 30` input views.
 * If `slot_table_len != 0`: must equal `4 + n_blocks * 30` and be followed by
 * `slot_table_len` little-endian `uint16_t` operand indices (`0xFFFF` = absent).
 */
typedef struct AfmJaxMetalDiffTransformerAttrV1 {
  uint32_t struct_bytes;   /* +0  72 */
  uint32_t version;        /* +4  AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;          /* +8  AFM_JAX_METAL_DTRANS_FLAG_* */
  uint32_t dtype;          /* +12 FP32/FP16/BF16 */
  uint32_t B;              /* +16 */
  uint32_t L;              /* +20 */
  uint32_t C_a;            /* +24 */
  uint32_t C_s;            /* +28 */
  uint32_t C_z;            /* +32 */
  uint32_t H;              /* +36 */
  uint32_t D;              /* +40 */
  uint32_t H_ff;           /* +44 */
  uint32_t n_blocks;       /* +48 */
  float eps_a;             /* +52 0.0f => 1e-5f */
  float eps_s;             /* +56 0.0f => 1e-5f */
  float scale;             /* +60 0.0f => 1.0f / sqrt(D) */
  uint32_t slot_table_len; /* +64 0 or 4 + n_blocks * 30 */
  uint32_t reserved0;      /* +68 Must be 0 */
} AfmJaxMetalDiffTransformerAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalDiffTransformerAttrV1) == 72u,
                            "AfmJaxMetalDiffTransformerAttrV1 must be exactly 72 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalDiffTransformerAttrV1, eps_a) == 52u,
                            "AfmJaxMetalDiffTransformerAttrV1.eps_a must be at byte 52");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalDiffTransformerAttrV1, slot_table_len) == 64u,
                            "AfmJaxMetalDiffTransformerAttrV1.slot_table_len must be at byte 64");

/* ------------------------------------------------------------------------- */
/* 9. Wave 4J Backward / VJP, Flash-IPA v2 & StructureModule Targets         */
/* ------------------------------------------------------------------------- */
#define AFM_JAX_METAL_ATTN_BWD_GRAD_DQ         (1u << 0)
#define AFM_JAX_METAL_ATTN_BWD_GRAD_DK         (1u << 1)
#define AFM_JAX_METAL_ATTN_BWD_GRAD_DV         (1u << 2)
#define AFM_JAX_METAL_ATTN_BWD_GRAD_DBIAS      (1u << 3)
#define AFM_JAX_METAL_ATTN_BWD_GRAD_DGATE      (1u << 4)
#define AFM_JAX_METAL_ATTN_BWD_GRAD_VALID_MASK 0x1Fu

/*
 * Attributes for `afm_metal_ffi.triattn_bwd_v1` (exact 24 bytes, align 4).
 *
 * Canonical slot mapping:
 *   inputs[0]: q         [B, L, L, H, D]       (FP32/FP16/BF16, required)
 *   inputs[1]: k         [B, L, L, H, D]       (same dtype as q, required)
 *   inputs[2]: v         [B, L, L, H, D]       (same dtype as q, required)
 *   inputs[3]: pair_bias [B, L, L, H] or [B, H, L, L] if BIAS_BHLH (optional)
 *   inputs[4]: mask      [B, L, L] FP32        (optional)
 *   inputs[5]: gate      [B, L, L, H, D]       (same dtype as q, optional)
 *   inputs[6]: out       [B, L, L, H, D]       (same dtype as q, required)
 *   inputs[7]: lse       [B, L, L, H] FP32     (required)
 *   inputs[8]: d_out     [B, L, L, H, D]       (same dtype as q, required)
 *   outputs[0]: d_q         [B, L, L, H, D]    (iff GRAD_DQ)
 *   outputs[1]: d_k         [B, L, L, H, D]    (iff GRAD_DK)
 *   outputs[2]: d_v         [B, L, L, H, D]    (iff GRAD_DV)
 *   outputs[3]: d_pair_bias [B, L, L, H] or [B, H, L, L] (iff GRAD_DBIAS)
 *   outputs[4]: d_gate      [B, L, L, H, D]    (iff GRAD_DGATE)
 *   outputs[5]: scratch     [>= scratch_bytes] U8 (iff grad_mask != 0)
 */
typedef struct AfmJaxMetalTriAttnBwdAttrV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmJaxMetalTriAttnBwdAttrV1) (24) */
  uint32_t version;      /* +4  Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;        /* +8  AFM_JAX_METAL_TRIATTN_FLAG_* */
  float scale;           /* +12 0.0f => 1.0f / sqrt(D) */
  uint32_t grad_mask;    /* +16 AFM_JAX_METAL_ATTN_BWD_GRAD_* */
  uint32_t reserved0;    /* +20 Must be 0 */
} AfmJaxMetalTriAttnBwdAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalTriAttnBwdAttrV1) == 24u,
                            "AfmJaxMetalTriAttnBwdAttrV1 must be exactly 24 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalTriAttnBwdAttrV1, scale) == 12u,
                            "AfmJaxMetalTriAttnBwdAttrV1.scale must be at byte 12");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalTriAttnBwdAttrV1, grad_mask) == 16u,
                            "AfmJaxMetalTriAttnBwdAttrV1.grad_mask must be at byte 16");

/*
 * Attributes for `afm_metal_ffi.single_apb_bwd_v1` (exact 24 bytes, align 4).
 *
 * Canonical slot mapping:
 *   inputs[0]: q         [B, L, H, D]          (FP32/FP16/BF16, required)
 *   inputs[1]: k         [B, L, H, D]          (same dtype as q, required)
 *   inputs[2]: v         [B, L, H, D]          (same dtype as q, required)
 *   inputs[3]: pair_bias [B, H, L, L] if BIAS_BHLH else [B, L, L, H] (optional)
 *   inputs[4]: seq_mask  [B, L] FP32           (optional)
 *   inputs[5]: gate      [B, L, H, D]          (same dtype as q, optional)
 *   inputs[6]: out       [B, L, H, D]          (same dtype as q, required)
 *   inputs[7]: lse       [B, L, H] FP32        (required)
 *   inputs[8]: d_out     [B, L, H, D]          (same dtype as q, required)
 *   outputs[0..4]: d_q, d_k, d_v, d_pair_bias, d_gate (iff grad_mask bit)
 *   outputs[5]: scratch  [>= scratch_bytes] U8 (iff grad_mask != 0)
 */
typedef struct AfmJaxMetalSingleApbBwdAttrV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmJaxMetalSingleApbBwdAttrV1) (24) */
  uint32_t version;      /* +4  Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;        /* +8  AFM_JAX_METAL_SAPB_FLAG_* */
  float scale;           /* +12 0.0f => 1.0f / sqrt(D) */
  uint32_t grad_mask;    /* +16 AFM_JAX_METAL_ATTN_BWD_GRAD_* */
  uint32_t reserved0;    /* +20 Must be 0 */
} AfmJaxMetalSingleApbBwdAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalSingleApbBwdAttrV1) == 24u,
                            "AfmJaxMetalSingleApbBwdAttrV1 must be exactly 24 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalSingleApbBwdAttrV1, scale) == 12u,
                            "AfmJaxMetalSingleApbBwdAttrV1.scale must be at byte 12");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalSingleApbBwdAttrV1, grad_mask) == 16u,
                            "AfmJaxMetalSingleApbBwdAttrV1.grad_mask must be at byte 16");

#define AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DX         (1u << 0)
#define AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DW_GATE    (1u << 1)
#define AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DW_VAL     (1u << 2)
#define AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DW_DOWN    (1u << 3)
#define AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DB_DOWN    (1u << 4)
#define AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DLN_G      (1u << 5)
#define AFM_JAX_METAL_PSWIGLU_BWD_GRAD_DLN_B      (1u << 6)
#define AFM_JAX_METAL_PSWIGLU_BWD_GRAD_VALID_MASK 0x7Fu

/*
 * Attributes for `afm_metal_ffi.pair_swiglu_bwd_v1` (exact 32 bytes, align 4).
 *
 * Canonical slot mapping:
 *   inputs[0]: x      [M, C] (FP32/FP16/BF16, required)
 *   inputs[1]: ln_g   [C] FP32 (required iff HAS_LN)
 *   inputs[2]: ln_b   [C] FP32 (optional)
 *   inputs[3]: w_gate [H, C] (same dtype as x, required)
 *   inputs[4]: w_val  [H, C] (same dtype as x, required)
 *   inputs[5]: w_down [C, H] (same dtype as x, required)
 *   inputs[6]: d_out  [M, C] (same dtype as x, required)
 *   outputs[0..6]: d_x, d_w_gate, d_w_val, d_w_down, d_b_down, d_ln_g, d_ln_b
 *   outputs[7]: scratch [>= scratch_bytes] U8 (iff grad_mask != 0)
 */
typedef struct AfmJaxMetalSwiGluBwdAttrV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmJaxMetalSwiGluBwdAttrV1) (32) */
  uint32_t version;      /* +4  Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;        /* +8  AFM_JAX_METAL_PSWIGLU_FLAG_* */
  uint32_t chunk_m;      /* +12 0 => auto bounded row chunk */
  float eps;             /* +16 <= 0 => 1e-5f */
  uint32_t grad_mask;    /* +20 AFM_JAX_METAL_PSWIGLU_BWD_GRAD_* */
  uint32_t reserved0;    /* +24 Must be 0 */
  uint32_t reserved1;    /* +28 Must be 0 */
} AfmJaxMetalSwiGluBwdAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalSwiGluBwdAttrV1) == 32u,
                            "AfmJaxMetalSwiGluBwdAttrV1 must be exactly 32 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalSwiGluBwdAttrV1, eps) == 16u,
                            "AfmJaxMetalSwiGluBwdAttrV1.eps must be at byte 16");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalSwiGluBwdAttrV1, grad_mask) == 20u,
                            "AfmJaxMetalSwiGluBwdAttrV1.grad_mask must be at byte 20");

#define AFM_JAX_METAL_TRIMUL_BWD_GRAD_DZ_IN      (1u << 0)
#define AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_A       (1u << 1)
#define AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_GA      (1u << 2)
#define AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_B       (1u << 3)
#define AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_GB      (1u << 4)
#define AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_OUT     (1u << 5)
#define AFM_JAX_METAL_TRIMUL_BWD_GRAD_DW_G       (1u << 6)
#define AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_IN_G   (1u << 7)
#define AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_IN_B   (1u << 8)
#define AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_OUT_G  (1u << 9)
#define AFM_JAX_METAL_TRIMUL_BWD_GRAD_DLN_OUT_B  (1u << 10)
#define AFM_JAX_METAL_TRIMUL_BWD_GRAD_VALID_MASK 0x7FFu

/*
 * Attributes for `afm_metal_ffi.trimul_bwd_v1` (exact 40 bytes, align 4).
 *
 * Canonical slot mapping:
 *   inputs[0]: z_in     [B, L, L, C] (FP32/FP16/BF16, required)
 *   inputs[1]: mask     [B, L, L] FP32 (required iff HAS_MASK)
 *   inputs[2]: ln_in_g  [C] FP32 (required iff HAS_IN_LN)
 *   inputs[3]: ln_in_b  [C] FP32 (required iff HAS_IN_LN_BIAS)
 *   inputs[4..7]: w_a, w_ga, w_b, w_gb [Cm, C] (same dtype as z_in, required)
 *   inputs[8]: ln_out_g [Cm] FP32 (required iff HAS_OUT_LN)
 *   inputs[9]: ln_out_b [Cm] FP32 (required iff HAS_OUT_LN_BIAS)
 *   inputs[10]: w_out   [C, Cm] (same dtype as z_in, required)
 *   inputs[11]: w_g     [C, C]  (same dtype as z_in, required)
 *   inputs[12]: d_out   [B, L, L, C] (same dtype as z_in, required)
 *   outputs[0..10]: d_z_in, d_w_a, d_w_ga, d_w_b, d_w_gb, d_w_out, d_w_g,
 *                   d_ln_in_g, d_ln_in_b, d_ln_out_g, d_ln_out_b
 *   outputs[11]: scratch [>= scratch_bytes] U8 (iff grad_mask != 0)
 */
typedef struct AfmJaxMetalTriMulBwdAttrV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmJaxMetalTriMulBwdAttrV1) (40) */
  uint32_t version;      /* +4  Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;        /* +8  AFM_JAX_METAL_TRIMUL_FLAG_* */
  uint32_t c_chunk;      /* +12 0 => auto */
  float eps_in;          /* +16 <= 0 => 1e-5f */
  float eps_out;         /* +20 <= 0 => 1e-5f */
  uint32_t grad_mask;    /* +24 AFM_JAX_METAL_TRIMUL_BWD_GRAD_* */
  uint32_t reserved0;    /* +28 Must be 0 */
  uint32_t reserved1;    /* +32 Must be 0 */
  uint32_t reserved2;    /* +36 Must be 0 */
} AfmJaxMetalTriMulBwdAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalTriMulBwdAttrV1) == 40u,
                            "AfmJaxMetalTriMulBwdAttrV1 must be exactly 40 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalTriMulBwdAttrV1, eps_in) == 16u,
                            "AfmJaxMetalTriMulBwdAttrV1.eps_in must be at byte 16");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalTriMulBwdAttrV1, grad_mask) == 24u,
                            "AfmJaxMetalTriMulBwdAttrV1.grad_mask must be at byte 24");

/* Flash-IPA v2 flags (match AFM_METAL_IPA_V2_FLAG_* bit-for-bit). */
#define AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_BIAS      (1u << 0)
#define AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_VAL       (1u << 1)
#define AFM_JAX_METAL_IPA_V2_FLAG_HAS_MASK           (1u << 2)
#define AFM_JAX_METAL_IPA_V2_FLAG_RAW_HEAD_W         (1u << 3)
#define AFM_JAX_METAL_IPA_V2_FLAG_BF16_IO            (1u << 4)
#define AFM_JAX_METAL_IPA_V2_FLAG_NO_PAIR_TERM_SCALE (1u << 5)
#define AFM_JAX_METAL_IPA_V2_FLAG_VALID_MASK         0x3Fu

#define AFM_JAX_METAL_IPA_V2_OUT_SCALAR     (1u << 0)
#define AFM_JAX_METAL_IPA_V2_OUT_PTS_LOC    (1u << 1)
#define AFM_JAX_METAL_IPA_V2_OUT_PTS_NORM   (1u << 2)
#define AFM_JAX_METAL_IPA_V2_OUT_PAIR       (1u << 3)
#define AFM_JAX_METAL_IPA_V2_OUT_LSE        (1u << 4)
#define AFM_JAX_METAL_IPA_V2_OUT_VALID_MASK 0x1Fu

/*
 * Attributes for `afm_metal_ffi.ipa_fwd_v2` (exact 64 bytes, align 4).
 *
 * Canonical slot mapping:
 *   inputs[0..2]: q_scalar, k_scalar, v_scalar [B, N, H, C_h] (BF16/FP32)
 *   inputs[3..4]: q_pts, k_pts [B, N, H, N_qp, 3] FP32 (iff N_qp > 0)
 *   inputs[5]:    v_pts [B, N, H, N_vp, 3] FP32 (iff N_vp > 0)
 *   inputs[6]:    rot [B, N, 3, 3] FP32 (iff N_qp > 0 || N_vp > 0)
 *   inputs[7]:    trans [B, N, 3] FP32 (iff N_qp > 0 || N_vp > 0)
 *   inputs[8]:    head_weights [H] FP32 (iff N_qp > 0)
 *   inputs[9]:    pair_bias [B, N, N, H] (BF16/FP32, iff HAS_PAIR_BIAS)
 *   inputs[10]:   z [B, N, N, C_z] (BF16/FP32, iff HAS_PAIR_VAL)
 *   inputs[11]:   mask [B, N] FP32 (iff HAS_MASK)
 *   outputs[0]: out_scalar    [B, N, H, C_h] (BF16/FP32, iff OUT_SCALAR)
 *   outputs[1]: out_pts_local [B, N, H, N_vp, 3] FP32 (iff OUT_PTS_LOC)
 *   outputs[2]: out_pts_norm  [B, N, H, N_vp] FP32 (iff OUT_PTS_NORM)
 *   outputs[3]: out_pair      [B, N, H, C_z] (BF16/FP32, iff HAS_PAIR_VAL)
 *   outputs[4]: lse           [B, H, N] FP32 (iff OUT_LSE)
 *   outputs[5]: ws            [>= fwd_ws_bytes] U8 (iff fwd_ws_bytes > 0)
 */
typedef struct AfmJaxMetalIpaFwdAttrV2 {
  uint32_t struct_bytes;    /* +0  Must equal sizeof(AfmJaxMetalIpaFwdAttrV2) (64) */
  uint32_t version;         /* +4  Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t B;               /* +8  */
  uint32_t N;               /* +12 */
  uint32_t H;               /* +16 */
  uint32_t C_h;             /* +20 */
  uint32_t N_qp;            /* +24 */
  uint32_t N_vp;            /* +28 */
  uint32_t C_z;             /* +32 */
  uint32_t flags;           /* +36 AFM_JAX_METAL_IPA_V2_FLAG_* */
  float logit_scale_scalar; /* +40 */
  float logit_scale_point;  /* +44 */
  float logit_scale_pair;   /* +48 */
  float eps;                /* +52 */
  uint32_t out_mask;        /* +56 AFM_JAX_METAL_IPA_V2_OUT_* */
  uint32_t reserved0;       /* +60 Must be 0 */
} AfmJaxMetalIpaFwdAttrV2;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalIpaFwdAttrV2) == 64u,
                            "AfmJaxMetalIpaFwdAttrV2 must be exactly 64 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalIpaFwdAttrV2, logit_scale_scalar) == 40u,
                            "AfmJaxMetalIpaFwdAttrV2.logit_scale_scalar must be at byte 40");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalIpaFwdAttrV2, out_mask) == 56u,
                            "AfmJaxMetalIpaFwdAttrV2.out_mask must be at byte 56");

#define AFM_JAX_METAL_IPA_V2_GRAD_Q_SCALAR   (1u << 0)
#define AFM_JAX_METAL_IPA_V2_GRAD_K_SCALAR   (1u << 1)
#define AFM_JAX_METAL_IPA_V2_GRAD_V_SCALAR   (1u << 2)
#define AFM_JAX_METAL_IPA_V2_GRAD_Q_PTS      (1u << 3)
#define AFM_JAX_METAL_IPA_V2_GRAD_K_PTS      (1u << 4)
#define AFM_JAX_METAL_IPA_V2_GRAD_V_PTS      (1u << 5)
#define AFM_JAX_METAL_IPA_V2_GRAD_ROT        (1u << 6)
#define AFM_JAX_METAL_IPA_V2_GRAD_TRANS      (1u << 7)
#define AFM_JAX_METAL_IPA_V2_GRAD_HEAD_W     (1u << 8)
#define AFM_JAX_METAL_IPA_V2_GRAD_PB         (1u << 9)
#define AFM_JAX_METAL_IPA_V2_GRAD_Z          (1u << 10)
#define AFM_JAX_METAL_IPA_V2_GRAD_VALID_MASK 0x7FFu

/*
 * Attributes for `afm_metal_ffi.ipa_bwd_v2` (exact 64 bytes, align 4).
 *
 * Canonical slot mapping:
 *   inputs[0..11]:  same as ipa_fwd_v2
 *   inputs[12]:     out_scalar      [B, N, H, C_h] (optional)
 *   inputs[13]:     out_pts_local   [B, N, H, N_vp, 3] FP32 (req iff N_vp>0 && d_out_pts_norm)
 *   inputs[14]:     out_pts_norm    [B, N, H, N_vp] FP32 (optional)
 *   inputs[15]:     out_pair        [B, N, H, C_z] (optional)
 *   inputs[16]:     lse             [B, H, N] FP32 (required)
 *   inputs[17]:     d_out_scalar    [B, N, H, C_h] (optional)
 *   inputs[18]:     d_out_pts_local [B, N, H, N_vp, 3] FP32 (optional)
 *   inputs[19]:     d_out_pts_norm  [B, N, H, N_vp] FP32 (optional)
 *   inputs[20]:     d_out_pair      [B, N, H, C_z] (optional)
 *   outputs[0..10]: d_q_scalar, d_k_scalar, d_v_scalar, d_q_pts, d_k_pts,
 *                   d_v_pts, d_rot, d_trans, d_head_weights, d_pair_bias, d_z
 *   outputs[11]:    ws [>= bwd_ws_bytes] U8 (iff grad_mask != 0 && bwd_ws_bytes > 0)
 */
typedef struct AfmJaxMetalIpaBwdAttrV2 {
  uint32_t struct_bytes;    /* +0  Must equal sizeof(AfmJaxMetalIpaBwdAttrV2) (64) */
  uint32_t version;         /* +4  Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t B;               /* +8  */
  uint32_t N;               /* +12 */
  uint32_t H;               /* +16 */
  uint32_t C_h;             /* +20 */
  uint32_t N_qp;            /* +24 */
  uint32_t N_vp;            /* +28 */
  uint32_t C_z;             /* +32 */
  uint32_t flags;           /* +36 AFM_JAX_METAL_IPA_V2_FLAG_* */
  float logit_scale_scalar; /* +40 */
  float logit_scale_point;  /* +44 */
  float logit_scale_pair;   /* +48 */
  float eps;                /* +52 */
  uint32_t grad_mask;       /* +56 AFM_JAX_METAL_IPA_V2_GRAD_* */
  uint32_t reserved0;       /* +60 Must be 0 */
} AfmJaxMetalIpaBwdAttrV2;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalIpaBwdAttrV2) == 64u,
                            "AfmJaxMetalIpaBwdAttrV2 must be exactly 64 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalIpaBwdAttrV2, logit_scale_scalar) == 40u,
                            "AfmJaxMetalIpaBwdAttrV2.logit_scale_scalar must be at byte 40");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalIpaBwdAttrV2, grad_mask) == 56u,
                            "AfmJaxMetalIpaBwdAttrV2.grad_mask must be at byte 56");

/* StructureModule forward flags (match AFM_METAL_SM_FLAG_* bit-for-bit). */
#define AFM_JAX_METAL_SM_HEADER_SLOTS        5u
#define AFM_JAX_METAL_SM_LAYER_STRIDE        29u

#define AFM_JAX_METAL_SM_FLAG_HAS_MASK       (1u << 0)
#define AFM_JAX_METAL_SM_FLAG_RAW_HEAD_W     (1u << 1)
#define AFM_JAX_METAL_SM_FLAG_SHARED_WEIGHTS (1u << 2)
#define AFM_JAX_METAL_SM_FLAG_WRITE_TRAJ     (1u << 3)
#define AFM_JAX_METAL_SM_FLAG_HAS_INIT_FRAME (1u << 4)
#define AFM_JAX_METAL_SM_FLAG_VALID_MASK     0x1Fu

/*
 * Header for `afm_metal_ffi.structure_module_fwd_v1` (exact 80 bytes, align 4).
 * If `slot_table_len == 0`: flat layout with `5 + n_weight_layers * 29` inputs.
 * If `slot_table_len != 0`: must equal `5 + n_weight_layers * 29` and be followed
 * by `slot_table_len` little-endian `uint16_t` operand indices (`0xFFFF` = absent).
 */
typedef struct AfmJaxMetalStructureModuleAttrV1 {
  uint32_t struct_bytes;    /* +0  80 */
  uint32_t version;         /* +4  AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t flags;           /* +8  AFM_JAX_METAL_SM_FLAG_* */
  uint32_t B;               /* +12 */
  uint32_t N;               /* +16 */
  uint32_t C_s;             /* +20 */
  uint32_t C_z;             /* +24 */
  uint32_t C_t;             /* +28 (0 => C_s) */
  uint32_t H;               /* +32 */
  uint32_t C_h;             /* +36 */
  uint32_t N_qp;            /* +40 */
  uint32_t N_vp;            /* +44 */
  uint32_t n_iters;         /* +48 [1..32] */
  uint32_t n_weight_layers; /* +52 1 iff SHARED_WEIGHTS else n_iters */
  float ln_eps;             /* +56 */
  float ipa_eps;            /* +60 */
  float logit_scale_scalar; /* +64 */
  float logit_scale_point;  /* +68 */
  float logit_scale_pair;   /* +72 */
  uint32_t slot_table_len;  /* +76 0 or 5 + n_weight_layers * 29 */
} AfmJaxMetalStructureModuleAttrV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalStructureModuleAttrV1) == 80u,
                            "AfmJaxMetalStructureModuleAttrV1 must be exactly 80 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalStructureModuleAttrV1, ln_eps) == 56u,
                            "AfmJaxMetalStructureModuleAttrV1.ln_eps must be at byte 56");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalStructureModuleAttrV1, slot_table_len) == 76u,
                            "AfmJaxMetalStructureModuleAttrV1.slot_table_len must be at byte 76");

/* ------------------------------------------------------------------------- */
/* 10. Standalone GPU Self-Test Helper (callable via ctypes without JAX/PT)  */
/* ------------------------------------------------------------------------- */
#define AFM_JAX_METAL_SELFTEST_MODE_ENCODER 0u /* metaljax borrowed encoder */
#define AFM_JAX_METAL_SELFTEST_MODE_CMDBUF  1u /* jax-graft borrowed cmdbuf */

/*
 * Descriptor for `afm_jax_metal_ffi_run_selftest_triattn_v1` (exact 128 bytes).
 *
 * Allocates raw `MTLBuffer`s on a standalone `MTLCommandQueue` with `0xA5`
 * sentinel guard regions before `byte_offset` and after payload bytes,
 * invokes `afm_jax_metal_ffi_triattn_fwd_v1` in the selected handoff mode,
 * checks guard-byte integrity, and optionally returns GPU output/LSE plus max
 * absolute error vs an internal FP32 CPU reference.
 *
 * If `q_f32`/`k_f32`/`v_f32` are all NULL, deterministic synthetic inputs are
 * generated internally. Note: this helper waits for completion on its own
 * standalone command buffer; normal FFI dispatch entry points NEVER wait.
 */
typedef struct AfmJaxMetalTriAttnSelftestDescV1 {
  uint32_t struct_bytes;        /* +0   Must equal sizeof(AfmJaxMetalTriAttnSelftestDescV1) */
  uint32_t version;             /* +4   Must equal AFM_JAX_METAL_FFI_ABI_VERSION */
  uint32_t mode;                /* +8   AFM_JAX_METAL_SELFTEST_MODE_* */
  uint32_t dtype;               /* +12  FP32, FP16, or BF16 */
  uint32_t flags;               /* +16  AFM_JAX_METAL_TRIATTN_FLAG_* */
  uint32_t B;                   /* +20 */
  uint32_t L;                   /* +24 */
  uint32_t H;                   /* +28 */
  uint32_t D;                   /* +32 */
  float scale;                  /* +36  0.0f => 1.0f / sqrt(D) */
  uint64_t byte_offset;         /* +40  Non-zero offset tested on every buffer */
  const float *q_f32;           /* +48  Optional [B,L,L,H,D] host FP32 input */
  const float *k_f32;           /* +56  Optional [B,L,L,H,D] host FP32 input */
  const float *v_f32;           /* +64  Optional [B,L,L,H,D] host FP32 input */
  const float *pair_bias_f32;   /* +72  Optional [B,L,L,H] or [B,H,L,L] */
  const float *mask_f32;        /* +80  Optional [B,L,L] FP32 */
  const float *gate_f32;        /* +88  Optional [B,L,L,H,D] */
  float *out_f32;               /* +96  Optional [B,L,L,H,D] GPU output (cast to FP32) */
  float *lse_f32;               /* +104 Optional [B,L,L,H] GPU LSE output */
  float *out_max_abs_err;       /* +112 Optional max |gpu - cpu_ref| for out */
  float *lse_max_abs_err;       /* +120 Optional max |gpu - cpu_ref| for lse */
} AfmJaxMetalTriAttnSelftestDescV1;

AFM_JAX_METAL_STATIC_ASSERT(sizeof(AfmJaxMetalTriAttnSelftestDescV1) == 128u,
                            "AfmJaxMetalTriAttnSelftestDescV1 must be exactly 128 bytes");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalTriAttnSelftestDescV1, byte_offset) == 40u,
                            "AfmJaxMetalTriAttnSelftestDescV1.byte_offset must be at byte 40");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalTriAttnSelftestDescV1, q_f32) == 48u,
                            "AfmJaxMetalTriAttnSelftestDescV1.q_f32 must be at byte 48");
AFM_JAX_METAL_STATIC_ASSERT(offsetof(AfmJaxMetalTriAttnSelftestDescV1, lse_max_abs_err) == 120u,
                            "AfmJaxMetalTriAttnSelftestDescV1.lse_max_abs_err must be at byte 120");

/* ------------------------------------------------------------------------- */
/* Exported C99 Entry Points                                                 */
/* ------------------------------------------------------------------------- */
AFM_JAX_METAL_EXPORT uint32_t afm_jax_metal_ffi_api_version(void);
AFM_JAX_METAL_EXPORT const char *afm_jax_metal_ffi_last_error_v1(void);

AFM_JAX_METAL_EXPORT AfmJaxMetalStatusV1 afm_jax_metal_ffi_init_v1(
    void *mtl_device_or_null);

AFM_JAX_METAL_EXPORT AfmJaxMetalStatusV1 afm_jax_metal_ffi_triattn_fwd_v1(
    const AfmJaxMetalContextV1 *ctx,
    const AfmJaxMetalTriAttnAttrV1 *attr,
    const AfmJaxMetalBufferViewV1 *inputs,
    uint32_t n_inputs,
    const AfmJaxMetalBufferViewV1 *outputs,
    uint32_t n_outputs);

AFM_JAX_METAL_EXPORT AfmJaxMetalStatusV1 afm_jax_metal_ffi_gemm_v1(
    const AfmJaxMetalContextV1 *ctx,
    const AfmJaxMetalGemmAttrV1 *attr,
    const AfmJaxMetalBufferViewV1 *inputs,
    uint32_t n_inputs,
    const AfmJaxMetalBufferViewV1 *outputs,
    uint32_t n_outputs);

AFM_JAX_METAL_EXPORT AfmJaxMetalStatusV1 afm_jax_metal_ffi_run_selftest_triattn_v1(
    const AfmJaxMetalTriAttnSelftestDescV1 *desc);

/* Matches MetalJaxExternalFfiCallbackV1 verbatim. */
AFM_JAX_METAL_EXPORT int afm_jax_metal_ffi_dispatch_v1(
    const char *target_name,
    void *mtl_device,
    void *mtl_command_encoder,
    uint32_t num_inputs,
    const AfmJaxMetalBufferViewV1 *inputs,
    uint32_t num_outputs,
    const AfmJaxMetalBufferViewV1 *outputs,
    const uint8_t *backend_config,
    uint64_t backend_config_len,
    char *err_buf,
    uint64_t err_buf_cap);

AFM_JAX_METAL_EXPORT AfmJaxMetalStatusV1 afm_jax_metal_ffi_register_with_metaljax_v1(
    void *metaljax_dl_handle);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_JAX_METAL_FFI_H_ */
