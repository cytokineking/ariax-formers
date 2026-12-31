/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Pure-C standalone additive C-ABI header for opt-in Apple Silicon Metal W8A16
 * weight-only quantization and fused dequant GEMMs (INT8 group-128 & FP8 E4M3FN
 * group-32).
 *
 * Architectural & precision invariants:
 *   - Pure C99 / C11 / C++20 standalone header: includes only "afm_metal_v1.h"
 *     (ZERO Metal / Foundation / PyTorch / JAX / CUDA headers).
 *   - Default AFM_PRECISION=exact stays untouched BF16 x BF16 -> FP32.
 *   - W8A16 requires BOTH AFM_METAL_W8_FLAG_FAST_MODE AND
 *     AFM_METAL_W8_FLAG_OPT_IN, and MUST be refused whenever
 *     AFM_METAL_W8_FLAG_REQUIRES_GRAD is set (strict precision firewall).
 *   - Sub-8-bit formats (E4M0/E4M2/INT4) are intentionally NOT defined.
 *   - All slab base offsets and section offsets are 256-byte aligned; columns
 *     [in_features, padded_in) are zero-padded.
 *   - Dispatch entry points encode onto the caller-borrowed opaque
 *     id<MTLComputeCommandEncoder> and NEVER commit, endEncoding, or wait.
 */
#ifndef AFM_METAL_W8_V1_H_
#define AFM_METAL_W8_V1_H_

#include "afm_metal_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_METAL_W8_VERSION 1u
#define AFM_METAL_W8_ALIGN 256u
#define AFM_METAL_W8_GROUP_INT8 128u
#define AFM_METAL_W8_GROUP_E4M3 32u

/* Capability bits reserved for W8A16 in central capability masks. */
#define AFM_METAL_W8_CAP_BIT_INT8_G128 (1ULL << 11)
#define AFM_METAL_W8_CAP_BIT_E4M3_G32  (1ULL << 12)

/* Quantized weight storage formats (8-bit ONLY; no sub-8-bit formats). */
typedef enum AfmMetalW8Format {
  AFM_METAL_W8_FMT_NONE = 0,
  AFM_METAL_W8_FMT_INT8_G128 = 1, /* int8_t[out, padded_in] + BF16 scales[out, ceil(in/128)]. */
  AFM_METAL_W8_FMT_E4M3_G32 = 2   /* uint8_t E4M3FN[out, padded_in] + UE8M0 or BF16 scales[out, ceil(in/32)]. */
} AfmMetalW8Format;

/* Group scale element encoding. */
typedef enum AfmMetalW8ScaleDtype {
  AFM_METAL_W8_SCALE_BF16 = 0, /* 2 B/group (supported for INT8_G128 and E4M3_G32). */
  AFM_METAL_W8_SCALE_UE8M0 = 1 /* 1 B/group (supported for E4M3_G32 -> 1.03125 B/weight). */
} AfmMetalW8ScaleDtype;

/* Linear layer role tag for cache namespacing and policy gating (matches AfmW8Role). */
typedef enum AfmMetalW8Role {
  AFM_METAL_W8_ROLE_NONE = 0,
  AFM_METAL_W8_ROLE_ESMC_QKV = 1,
  AFM_METAL_W8_ROLE_ESMC_O = 2,
  AFM_METAL_W8_ROLE_ESMC_FFN_UP = 3,
  AFM_METAL_W8_ROLE_ESMC_FFN_DOWN = 4,
  AFM_METAL_W8_ROLE_DIFF_QKV = 5,
  AFM_METAL_W8_ROLE_DIFF_O = 6,
  AFM_METAL_W8_ROLE_DIFF_FFN_UP = 7,
  AFM_METAL_W8_ROLE_DIFF_FFN_DOWN = 8,
  AFM_METAL_W8_ROLE_DIFF_COND = 9,
  AFM_METAL_W8_ROLE_GENERIC = 10
} AfmMetalW8Role;

/* Return codes. */
typedef enum AfmMetalW8Status {
  AFM_METAL_W8_OK = 0,
  AFM_METAL_W8_ERR_INVALID_ARG = 1,
  AFM_METAL_W8_ERR_UNSUPPORTED_ARCH = 2,
  AFM_METAL_W8_ERR_OOM = 3,
  AFM_METAL_W8_ERR_OVERFLOW = 4,
  AFM_METAL_W8_ERR_COMPILE = 5,
  AFM_METAL_W8_ERR_RUNTIME = 6,
  AFM_METAL_W8_ERR_NONFINITE_SCALE = 7,
  AFM_METAL_W8_ERR_PRECISION_FIREWALL = 8
} AfmMetalW8Status;

/* Behavior and precision-firewall flags for AfmMetalW8PlanV1.flags.
 * Default activation / source-weight / output dtype is BF16 when neither
 * the corresponding FP32 nor FP16 flag is set. Setting both FP32 and FP16
 * for the same operand is invalid (AFM_METAL_W8_ERR_INVALID_ARG).
 */
#define AFM_METAL_W8_FLAG_FAST_MODE      (1u << 0) /* Caller verified AFM_PRECISION=fast. */
#define AFM_METAL_W8_FLAG_OPT_IN         (1u << 1) /* Caller verified explicit AFM_W8=esmc|diff|all. */
#define AFM_METAL_W8_FLAG_REQUIRES_GRAD  (1u << 2) /* Training/grad call: MUST be refused. */
#define AFM_METAL_W8_FLAG_SWIGLU         (1u << 3) /* Fused SwiGLU silu(gate)*up; out_features=2*H (split halves). */
#define AFM_METAL_W8_FLAG_HAS_BIAS       (1u << 4) /* Apply/pack optional FP32 bias[out_features]. */
#define AFM_METAL_W8_FLAG_OUT_FP32       (1u << 5) /* Write FP32 output in fwd (default BF16). */
#define AFM_METAL_W8_FLAG_X_IN_FP32      (1u << 6) /* Read FP32 input activations / pack src weights (default BF16). */
#define AFM_METAL_W8_FLAG_OUT_FP16       (1u << 7) /* Write FP16 output in fwd (default BF16). */
#define AFM_METAL_W8_FLAG_X_IN_FP16      (1u << 8) /* Read FP16 input activations / pack src weights (default BF16). */
#define AFM_METAL_W8_FLAG_ALL_KNOWN      0x1FFu

/* Per-matrix W8A16 slab row descriptor (exact 64 bytes, align 8; matches AfmW8RowV1). */
typedef struct AfmMetalW8RowV1 {
  uint32_t out_features; /* +0  Logical output rows N (for SwiGLU, must equal 2 * H). */
  uint32_t in_features;  /* +4  Logical input columns K (unpadded). */
  uint32_t padded_in;    /* +8  ceil(K / group_size) * group_size (populated by query). */
  uint32_t n_groups;     /* +12 ceil(K / group_size) (populated by query). */
  uint64_t weight_off;   /* +16 256B-aligned offset of int8/e4m3fn weights in slab. */
  uint64_t scale_off;    /* +24 256B-aligned offset of group scales in slab. */
  uint64_t bias_off;     /* +32 256B-aligned offset of FP32 bias[N] (0 if !has_bias). */
  uint64_t weight_bytes; /* +40 N * padded_in bytes (1 B/weight). */
  uint64_t scale_bytes;  /* +48 N * n_groups * (1 for UE8M0, 2 for BF16). */
  uint32_t role;         /* +56 AfmMetalW8Role. */
  uint8_t scale_dtype;   /* +60 AfmMetalW8ScaleDtype (0=BF16, 1=UE8M0). */
  uint8_t has_bias;      /* +61 0 or 1 (must agree with AFM_METAL_W8_FLAG_HAS_BIAS). */
  uint8_t _pad[2];       /* +62 Must be 0. */
} AfmMetalW8RowV1;

/* Execution and packing plan for a Metal W8A16 linear / fused-SwiGLU op (112 bytes, align 8).
 *
 * Span semantics:
 *   - afm_metal_w8_query_v1(plan): fills plan->row_desc layout fields & plan->slab_bytes.
 *     Spans may be zero-initialized. Strictly enforces precision firewall flags.
 *   - afm_metal_w8_pack_v1(plan, mtl_device, mtl_encoder):
 *       x_or_src_w  = Metal raw weights [out_features, in_features] (BF16/FP16/FP32)
 *       out_or_bias = optional Metal FP32 bias[out_features] iff HAS_BIAS, else NULL buffer
 *       slab        = 256B-aligned writable Metal slab (>= slab_bytes)
 *   - afm_metal_w8_fwd_v1(plan, mtl_device, mtl_encoder):
 *       x_or_src_w  = Metal input activations [m_tokens, in_features] (BF16/FP16/FP32)
 *       out_or_bias = Metal output [m_tokens, out_eff] (out_eff = out_features/2 if SWIGLU else out_features)
 *       slab        = 256B-aligned readable Metal slab (>= slab_bytes)
 */
typedef struct AfmMetalW8PlanV1 {
  uint32_t struct_bytes;      /* +0   Must equal sizeof(AfmMetalW8PlanV1) (112). */
  uint32_t api_version;       /* +4   Must equal AFM_METAL_W8_VERSION (1). */
  uint32_t format;            /* +8   AfmMetalW8Format (1=INT8_G128, 2=E4M3_G32). */
  uint32_t flags;             /* +12  AFM_METAL_W8_FLAG_* bitmask. */
  uint32_t m_tokens;          /* +16  M = B * L (may be 0 in query/pack; >= 1 in fwd). */
  uint32_t reserved;          /* +20  Must be 0. */
  uint64_t slab_bytes;        /* +24  256B-aligned total slab bytes (output of query). */
  AfmMetalSpanV1 x_or_src_w;  /* +32  pack: src_w; fwd: x_in. */
  AfmMetalSpanV1 out_or_bias; /* +56  pack: optional FP32 src_bias; fwd: output tensor. */
  AfmMetalSpanV1 slab;        /* +80  256B-aligned Metal W8 slab buffer span. */
  AfmMetalW8RowV1* row_desc;  /* +104 Pointer to 64B AfmMetalW8RowV1 descriptor. */
} AfmMetalW8PlanV1;

/* Exported C-ABI entrypoints. */
AFM_METAL_API const char* afm_metal_w8_last_error_v1(void);
AFM_METAL_API uint64_t afm_metal_w8_capabilities_v1(void* mtl_device);
AFM_METAL_API int32_t afm_metal_w8_query_v1(AfmMetalW8PlanV1* plan);
AFM_METAL_API int32_t afm_metal_w8_pack_v1(
    const AfmMetalW8PlanV1* plan,
    void* mtl_device,
    void* mtl_encoder);
AFM_METAL_API int32_t afm_metal_w8_fwd_v1(
    const AfmMetalW8PlanV1* plan,
    void* mtl_device,
    void* mtl_encoder);

/* LP64 layout assertions (compatible with C99 / C11 / C++20). */
#if defined(__LP64__) || defined(_LP64)
#if defined(__cplusplus)
#define AFM_METAL_W8_ALIGNOF(T) alignof(T)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_METAL_W8_ALIGNOF(T) _Alignof(T)
#else
#define AFM_METAL_W8_ALIGNOF(T) __alignof__(T)
#endif

AFM_METAL_STATIC_ASSERT(sizeof(AfmMetalW8RowV1) == 64u,
                        "AfmMetalW8RowV1 must be 64 bytes");
AFM_METAL_STATIC_ASSERT(AFM_METAL_W8_ALIGNOF(AfmMetalW8RowV1) == 8u,
                        "AfmMetalW8RowV1 must be 8-byte aligned");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalW8RowV1, weight_off) == 16u,
                        "AfmMetalW8RowV1.weight_off offset mismatch");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalW8RowV1, scale_off) == 24u,
                        "AfmMetalW8RowV1.scale_off offset mismatch");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalW8RowV1, bias_off) == 32u,
                        "AfmMetalW8RowV1.bias_off offset mismatch");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalW8RowV1, weight_bytes) == 40u,
                        "AfmMetalW8RowV1.weight_bytes offset mismatch");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalW8RowV1, scale_bytes) == 48u,
                        "AfmMetalW8RowV1.scale_bytes offset mismatch");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalW8RowV1, role) == 56u,
                        "AfmMetalW8RowV1.role offset mismatch");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalW8RowV1, scale_dtype) == 60u,
                        "AfmMetalW8RowV1.scale_dtype offset mismatch");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalW8RowV1, has_bias) == 61u,
                        "AfmMetalW8RowV1.has_bias offset mismatch");

AFM_METAL_STATIC_ASSERT(sizeof(AfmMetalW8PlanV1) == 112u,
                        "AfmMetalW8PlanV1 must be 112 bytes");
AFM_METAL_STATIC_ASSERT(AFM_METAL_W8_ALIGNOF(AfmMetalW8PlanV1) == 8u,
                        "AfmMetalW8PlanV1 must be 8-byte aligned");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalW8PlanV1, slab_bytes) == 24u,
                        "AfmMetalW8PlanV1.slab_bytes offset mismatch");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalW8PlanV1, x_or_src_w) == 32u,
                        "AfmMetalW8PlanV1.x_or_src_w offset mismatch");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalW8PlanV1, out_or_bias) == 56u,
                        "AfmMetalW8PlanV1.out_or_bias offset mismatch");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalW8PlanV1, slab) == 80u,
                        "AfmMetalW8PlanV1.slab offset mismatch");
AFM_METAL_STATIC_ASSERT(offsetof(AfmMetalW8PlanV1, row_desc) == 104u,
                        "AfmMetalW8PlanV1.row_desc offset mismatch");

#undef AFM_METAL_W8_ALIGNOF
#endif /* __LP64__ */

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_METAL_W8_V1_H_ */
