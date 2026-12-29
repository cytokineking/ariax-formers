/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 */
/*
 * Pure-C standalone additive C-ABI header for opt-in W8A16 weight-only
 * quantization and fused in-register decode GEMMs (INT8 group-128 & FP8 E4M3FN
 * group-32).
 *
 * Architectural & precision invariants:
 *   - Pure C99 / C11 / C++20 standalone header (ZERO XLA/JAX/Torch/CUDA includes).
 *   - Default AFM_PRECISION=exact stays untouched BF16 x BF16 -> FP32.
 *   - W8A16 requires BOTH AFM_W8_FLAG_FAST_MODE (AFM_PRECISION=fast) AND
 *     AFM_W8_FLAG_OPT_IN (explicit AFM_W8=esmc|diff|all), and MUST be refused
 *     whenever AFM_W8_FLAG_REQUIRES_GRAD is set (training firewall).
 *   - Sub-8-bit formats (E4M0/E4M2/INT4) are intentionally NOT defined or supported.
 *   - All slab base offsets and section offsets are 256-byte aligned; columns
 *     [in_features, padded_in) are zero-padded.
 */
#ifndef AFM_W8_V1_H_
#define AFM_W8_V1_H_

#include <stddef.h>
#include <stdint.h>

#ifndef AFM_W8_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define AFM_W8_EXPORT __attribute__((visibility("default")))
#else
#define AFM_W8_EXPORT
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_W8_VERSION 1u
#define AFM_W8_ALIGN 256u
#define AFM_W8_GROUP_INT8 128u
#define AFM_W8_GROUP_E4M3 32u

/* Capability bits reserved for W8A16 in central capability masks (Track W16-I). */
#define AFM_W8_CAP_BIT_INT8_G128 (1ULL << 11)
#define AFM_W8_CAP_BIT_E4M3_G32  (1ULL << 12)

/* Quantized weight storage formats (8-bit ONLY; no sub-8-bit formats). */
typedef enum AfmW8Format {
  AFM_W8_FMT_NONE = 0,
  AFM_W8_FMT_INT8_G128 = 1, /* int8_t[out, padded_in] + BF16 scales[out, ceil(in/128)]. */
  AFM_W8_FMT_E4M3_G32 = 2   /* uint8_t E4M3FN[out, padded_in] + UE8M0 or BF16 scales[out, ceil(in/32)]. */
} AfmW8Format;

/* Group scale element encoding. */
typedef enum AfmW8ScaleDtype {
  AFM_W8_SCALE_BF16 = 0, /* 2 B/group (supported for INT8_G128 and E4M3_G32). */
  AFM_W8_SCALE_UE8M0 = 1 /* 1 B/group (supported for E4M3_G32 -> 1.03125 B/weight). */
} AfmW8ScaleDtype;

/* Linear layer role tag for cache namespacing and policy gating. */
typedef enum AfmW8Role {
  AFM_W8_ROLE_NONE = 0,
  AFM_W8_ROLE_ESMC_QKV = 1,
  AFM_W8_ROLE_ESMC_O = 2,
  AFM_W8_ROLE_ESMC_FFN_UP = 3,
  AFM_W8_ROLE_ESMC_FFN_DOWN = 4,
  AFM_W8_ROLE_DIFF_QKV = 5,
  AFM_W8_ROLE_DIFF_O = 6,
  AFM_W8_ROLE_DIFF_FFN_UP = 7,
  AFM_W8_ROLE_DIFF_FFN_DOWN = 8,
  AFM_W8_ROLE_DIFF_COND = 9,
  AFM_W8_ROLE_GENERIC = 10
} AfmW8Role;

/* Return codes. */
typedef enum AfmW8Status {
  AFM_W8_OK = 0,
  AFM_W8_ERR_INVALID_ARG = 1,
  AFM_W8_ERR_UNSUPPORTED_ARCH = 2,
  AFM_W8_ERR_OOM = 3,
  AFM_W8_ERR_OVERFLOW = 4,
  AFM_W8_ERR_CAPTURE_UNSAFE = 5,
  AFM_W8_ERR_CUDA = 6,
  AFM_W8_ERR_NONFINITE_SCALE = 7,
  AFM_W8_ERR_PRECISION_FIREWALL = 8
} AfmW8Status;

/* Behavior and precision-firewall flags for AfmW8PlanV1.flags. */
#define AFM_W8_FLAG_FAST_MODE      (1u << 0) /* Caller verified AFM_PRECISION=fast. */
#define AFM_W8_FLAG_OPT_IN         (1u << 1) /* Caller verified explicit AFM_W8=esmc|diff|all. */
#define AFM_W8_FLAG_REQUIRES_GRAD  (1u << 2) /* Training/grad call: MUST be refused. */
#define AFM_W8_FLAG_SWIGLU         (1u << 3) /* Fused SwiGLU epilogue silu(gate)*up; out_features=2*H. */
#define AFM_W8_FLAG_HAS_BIAS       (1u << 4) /* Apply/pack optional FP32 bias[out_features]. */
#define AFM_W8_FLAG_OUT_FP32       (1u << 5) /* Write FP32 output in fwd (default BF16). */
#define AFM_W8_FLAG_X_IN_FP32      (1u << 6) /* Read FP32 input activations / pack src weights (default BF16). */
#define AFM_W8_FLAG_ALL_KNOWN                                           \
  (AFM_W8_FLAG_FAST_MODE | AFM_W8_FLAG_OPT_IN |                         \
   AFM_W8_FLAG_REQUIRES_GRAD | AFM_W8_FLAG_SWIGLU |                     \
   AFM_W8_FLAG_HAS_BIAS | AFM_W8_FLAG_OUT_FP32 |                        \
   AFM_W8_FLAG_X_IN_FP32)

/* Per-matrix W8A16 slab row descriptor (64 bytes, align 8). */
typedef struct AfmW8RowV1 {
  uint32_t out_features; /* +0  Logical output rows N (for SwiGLU, must equal 2 * H). */
  uint32_t in_features;  /* +4  Logical input columns K (unpadded). */
  uint32_t padded_in;    /* +8  ceil(K / group_size) * group_size (populated by query). */
  uint32_t n_groups;     /* +12 ceil(K / group_size) (populated by query). */
  uint64_t weight_off;   /* +16 256B-aligned offset of int8/e4m3fn weights in slab. */
  uint64_t scale_off;    /* +24 256B-aligned offset of group scales in slab. */
  uint64_t bias_off;     /* +32 256B-aligned offset of FP32 bias[N] (0 if !has_bias). */
  uint64_t weight_bytes; /* +40 N * padded_in bytes (1 B/weight). */
  uint64_t scale_bytes;  /* +48 N * n_groups * (1 for UE8M0, 2 for BF16). */
  uint32_t role;         /* +56 AfmW8Role. */
  uint8_t scale_dtype;   /* +60 AfmW8ScaleDtype (0=BF16, 1=UE8M0). */
  uint8_t has_bias;      /* +61 0 or 1 (must agree with AFM_W8_FLAG_HAS_BIAS). */
  uint8_t _pad[2];       /* +62 Must be 0. */
} AfmW8RowV1;

/* Execution and packing plan for a W8A16 linear / fused-SwiGLU op (64 bytes, align 8).
 *
 * Pointer semantics:
 *   - afm_core_w8_query_v1(plan): fills plan->row_desc layout fields & plan->slab_bytes.
 *     x_or_src_w, out_ptr, and slab_ptr may be NULL.
 *   - afm_core_w8_pack_v1(plan, stream):
 *       x_or_src_w = device raw weights [out_features, in_features] (BF16 or FP32 per X_IN_FP32)
 *       out_ptr    = optional device FP32 bias[out_features] iff HAS_BIAS, else NULL
 *       slab_ptr   = 256B-aligned writable device slab (>= slab_bytes)
 *   - afm_core_w8_fwd_v1(plan, stream):
 *       x_or_src_w = device input activations [m_tokens, in_features] (BF16 or FP32 per X_IN_FP32)
 *       out_ptr    = device output [m_tokens, out_eff] (out_eff = out_features/2 if SWIGLU else out_features)
 *       slab_ptr   = 256B-aligned readable device slab (>= slab_bytes)
 */
typedef struct AfmW8PlanV1 {
  uint32_t struct_bytes;  /* +0  Must equal sizeof(AfmW8PlanV1) (64). */
  uint32_t api_version;   /* +4  Must equal AFM_W8_VERSION (1). */
  uint32_t format;        /* +8  AfmW8Format (1=INT8_G128, 2=E4M3_G32). */
  uint32_t flags;         /* +12 AFM_W8_FLAG_* bitmask. */
  uint32_t m_tokens;      /* +16 M = B * L (may be 0 in query/pack; >= 1 in fwd). */
  uint32_t arch_id;       /* +20 One of {80, 86, 89, 90, 100, 120}. */
  uint64_t slab_bytes;    /* +24 256B-aligned total slab bytes (output of query). */
  const void* x_or_src_w; /* +32 pack: src_w; fwd: x_in. */
  void* out_ptr;          /* +40 pack: optional FP32 src_bias; fwd: output tensor. */
  void* slab_ptr;         /* +48 256B-aligned device W8 slab buffer. */
  AfmW8RowV1* row_desc;   /* +56 Pointer to 64B AfmW8RowV1 descriptor. */
} AfmW8PlanV1;

/* Exported C-ABI entrypoints (matched by afm_core_*; in afm_core.ver). */
AFM_W8_EXPORT int32_t afm_core_w8_query_v1(AfmW8PlanV1* plan);
AFM_W8_EXPORT int32_t afm_core_w8_pack_v1(const AfmW8PlanV1* plan, void* stream);
AFM_W8_EXPORT int32_t afm_core_w8_fwd_v1(const AfmW8PlanV1* plan, void* stream);

/* LP64 layout assertions (compatible with C99 / C11 / C++20). */
#if defined(__LP64__) || defined(_LP64)
#ifdef __cplusplus
#define AFM_W8_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#define AFM_W8_ALIGNOF(T) alignof(T)
#else
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_W8_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#define AFM_W8_ALIGNOF(T) _Alignof(T)
#else
#define AFM_W8_CAT_IMPL(a, b) a##b
#define AFM_W8_CAT(a, b) AFM_W8_CAT_IMPL(a, b)
#define AFM_W8_STATIC_ASSERT(cond, msg) \
  typedef char AFM_W8_CAT(afm_w8_static_assert_, __LINE__)[(cond) ? 1 : -1]
#define AFM_W8_ALIGNOF(T) __alignof__(T)
#endif
#endif

AFM_W8_STATIC_ASSERT(sizeof(AfmW8RowV1) == 64, "AfmW8RowV1 must be 64 bytes");
AFM_W8_STATIC_ASSERT(AFM_W8_ALIGNOF(AfmW8RowV1) == 8, "AfmW8RowV1 must be 8-byte aligned");
AFM_W8_STATIC_ASSERT(offsetof(AfmW8RowV1, weight_off) == 16, "AfmW8RowV1.weight_off offset mismatch");
AFM_W8_STATIC_ASSERT(offsetof(AfmW8RowV1, scale_off) == 24, "AfmW8RowV1.scale_off offset mismatch");
AFM_W8_STATIC_ASSERT(offsetof(AfmW8RowV1, bias_off) == 32, "AfmW8RowV1.bias_off offset mismatch");
AFM_W8_STATIC_ASSERT(offsetof(AfmW8RowV1, role) == 56, "AfmW8RowV1.role offset mismatch");
AFM_W8_STATIC_ASSERT(offsetof(AfmW8RowV1, scale_dtype) == 60, "AfmW8RowV1.scale_dtype offset mismatch");

AFM_W8_STATIC_ASSERT(sizeof(AfmW8PlanV1) == 64, "AfmW8PlanV1 must be 64 bytes");
AFM_W8_STATIC_ASSERT(AFM_W8_ALIGNOF(AfmW8PlanV1) == 8, "AfmW8PlanV1 must be 8-byte aligned");
AFM_W8_STATIC_ASSERT(offsetof(AfmW8PlanV1, slab_bytes) == 24, "AfmW8PlanV1.slab_bytes offset mismatch");
AFM_W8_STATIC_ASSERT(offsetof(AfmW8PlanV1, x_or_src_w) == 32, "AfmW8PlanV1.x_or_src_w offset mismatch");
AFM_W8_STATIC_ASSERT(offsetof(AfmW8PlanV1, out_ptr) == 40, "AfmW8PlanV1.out_ptr offset mismatch");
AFM_W8_STATIC_ASSERT(offsetof(AfmW8PlanV1, slab_ptr) == 48, "AfmW8PlanV1.slab_ptr offset mismatch");
AFM_W8_STATIC_ASSERT(offsetof(AfmW8PlanV1, row_desc) == 56, "AfmW8PlanV1.row_desc offset mismatch");

#undef AFM_W8_CAT_IMPL
#undef AFM_W8_CAT
#undef AFM_W8_STATIC_ASSERT
#undef AFM_W8_ALIGNOF
#endif /* __LP64__ */

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_W8_V1_H_ */
