/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 */
#ifndef TC2_TRUNK_ABI_H_
#define TC2_TRUNK_ABI_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TC2_TRUNK_ABI_VERSION 1u
#define TC2_CACHE_ALIGN 256u
#define TC2_MAX_EVOFORMER_BLOCKS 48u
#define TC2_MAX_EXTRA_MSA_BLOCKS 4u
#define TC2_MAX_TEMPLATE_BLOCKS 2u
#define TC2_CUBLAS_WS_BYTES (32ULL << 20)

#if defined(__GNUC__) || defined(__clang__)
#define TC2_EXPORT __attribute__((visibility("default")))
#else
#define TC2_EXPORT
#endif

typedef enum Tc2Status {
  TC2_OK = 0,
  TC2_ERR_INVALID_ARG = 1,
  TC2_ERR_UNSUPPORTED_ARCH = 2,
  TC2_ERR_OOM = 3,
  TC2_ERR_OVERFLOW = 4,
  TC2_ERR_CAPTURE_UNSAFE = 5,
  TC2_ERR_CUDA = 6
} Tc2Status;

typedef enum Tc2ArchId {
  TC2_ARCH_UNKNOWN = 0,
  TC2_ARCH_SM80 = 80,
  TC2_ARCH_SM86 = 86,
  TC2_ARCH_SM89 = 89,
  TC2_ARCH_SM90A = 90,
  TC2_ARCH_SM100A = 100,
  TC2_ARCH_SM120A = 120
} Tc2ArchId;

typedef enum Tc2DType {
  TC2_DTYPE_BF16 = 0,
  TC2_DTYPE_F32 = 1,
  TC2_DTYPE_F16 = 2,
  TC2_DTYPE_U8 = 3,
  TC2_DTYPE_U32 = 4,
  TC2_DTYPE_I32 = 5,
  TC2_DTYPE_FP8_E4M3 = 6
} Tc2DType;

/* Explicit masking categories (never conflated in kernels or tests). */
typedef enum Tc2MaskFlags {
  TC2_MASK_PHYSICAL_PAD = (1u << 0),  /* Zero-select pad slots; NaN-poison safe. */
  TC2_MASK_LOGICAL_MSA = (1u << 1),   /* Logical masked MSA rows; keeps 0.5 all-masked rule. */
  TC2_MASK_DROPPED_VALID = (1u << 2)  /* Valid residues zeroed by Bernoulli dropout. */
} Tc2MaskFlags;

/* Hardware / backend fusion capability bitmask advertised by Tc2ArchOps. */
typedef enum Tc2FusionCaps {
  TC2_CAP_TRIMUL_BF16 = (1u << 0),
  TC2_CAP_TRIATTN_BF16 = (1u << 1),
  TC2_CAP_PAIR_TRANS_1BIT = (1u << 2),
  TC2_CAP_MSA_OPM_NATIVE = (1u << 3),
  TC2_CAP_FUSED_DROP_BF16 = (1u << 4),
  TC2_CAP_LN_STATS_EPILOGUE = (1u << 5),
  TC2_CAP_TMA = (1u << 6),
  TC2_CAP_WGMMA = (1u << 7),
  TC2_CAP_MXFP8_OPTIN = (1u << 8),
  TC2_CAP_FP8_OPTIN = (1u << 9),
  TC2_CAP_TCGEN05_HOOK = (1u << 10)
} Tc2FusionCaps;

/* Trunk problem geometry. Default AF2-Multimer values:
 * C_z=128, C_m=256, C_e=64, C_t=64, N_blocks=48, N_extra=4, N_tmpl_blocks=2, N_tmpl=1.
 */
typedef struct Tc2Dims {
  uint32_t L;
  uint32_t N_msa;
  uint32_t C_z;
  uint32_t C_m;
  uint32_t C_e;
  uint32_t C_t;
  uint32_t N_blocks;
  uint32_t N_extra;
  uint32_t N_tmpl_blocks;
  uint32_t N_tmpl;
  uint8_t opm_first;        /* 1 = multimer (OPM before MSA), 0 = monomer (OPM after MSA). */
  uint8_t empty_extra_msa;  /* 1 = specialized zero-mask extra-MSA path. */
  uint8_t reserved[2];
} Tc2Dims;

typedef struct Tc2TensorView {
  void* ptr;
  uint64_t rows;
  uint64_t cols;
  uint64_t ld;
  uint32_t dtype;
  uint32_t reserved;
} Tc2TensorView;

typedef struct Tc2ConstTensorView {
  const void* ptr;
  uint64_t rows;
  uint64_t cols;
  uint64_t ld;
  uint32_t dtype;
  uint32_t reserved;
} Tc2ConstTensorView;

/* 8-byte FP32 (mean, rstd) LayerNorm stats epilogue [L*L, 2].
 * Replaces materialized next_xn [L, L, 128] so folded projections skip Pass-1 reduction
 * without doubling pair-tensor memory traffic.
 */
typedef struct Tc2LnStatsOut {
  float* ptr;
  uint64_t num_rows;     /* Typically L * L. */
  uint64_t cols;         /* Always 2 (mean, rstd) when valid != 0. */
  uint64_t byte_stride;  /* Always 8 bytes per row when contiguous. */
  uint8_t valid;
  uint8_t reserved[7];
} Tc2LnStatsOut;

/* Backward cotangent accumulation and aliasing ownership contract. */
typedef struct Tc2CotangentSpec {
  uint8_t add_dz;                  /* 1 = accumulate into dZ_out; 0 = overwrite. */
  uint8_t alias_proven_safe;       /* Must be 1 before any in-place ADD_DZ on __restrict__ args. */
  uint8_t preserve_fp32_res_round; /* 1 = keep TriMul FP32 residual rounding vs TriAttn BF16. */
  uint8_t has_dm;                  /* 1 = arbitrary caller-supplied dM cotangent is present. */
  uint8_t has_dz;                  /* 1 = arbitrary caller-supplied dZ cotangent is present. */
  uint8_t reserved[3];
} Tc2CotangentSpec;

/* Dual independent backward cotangents passed directly from JAX VJP. */
typedef struct Tc2BackwardGradInputs {
  Tc2ConstTensorView dM;
  Tc2ConstTensorView dZ;
  Tc2CotangentSpec spec;
} Tc2BackwardGradInputs;

typedef struct Tc2MaskViews {
  const uint8_t* seq_mask_u8;          /* [L] physical valid sequence positions. */
  const uint8_t* msa_mask_u8;          /* [N_msa, L] logical MSA mask. */
  const uint8_t* msa_all_masked_col_u8;/* Optional [L] hint for MSACol 0.5 behavior. */
  uint32_t mask_flags;                 /* Combination of Tc2MaskFlags. */
  uint32_t L;
  uint32_t N_msa;
  uint32_t reserved;
} Tc2MaskViews;

/* Optional helper returning human-readable status text (implemented in host core). */
TC2_EXPORT const char* tc2_trunk_status_str(Tc2Status status);

#ifdef __cplusplus
static_assert(sizeof(Tc2Dims) == 44, "Tc2Dims ABI size mismatch");
static_assert(sizeof(Tc2TensorView) == 40, "Tc2TensorView ABI size mismatch");
static_assert(sizeof(Tc2ConstTensorView) == 40, "Tc2ConstTensorView ABI size mismatch");
static_assert(sizeof(Tc2LnStatsOut) == 40, "Tc2LnStatsOut ABI size mismatch");
static_assert(sizeof(Tc2CotangentSpec) == 8, "Tc2CotangentSpec ABI size mismatch");
static_assert(sizeof(Tc2BackwardGradInputs) == 88, "Tc2BackwardGradInputs ABI size mismatch");
static_assert(sizeof(Tc2MaskViews) == 40, "Tc2MaskViews ABI size mismatch");
#else
_Static_assert(sizeof(Tc2Dims) == 44, "Tc2Dims ABI size mismatch");
_Static_assert(sizeof(Tc2TensorView) == 40, "Tc2TensorView ABI size mismatch");
_Static_assert(sizeof(Tc2ConstTensorView) == 40, "Tc2ConstTensorView ABI size mismatch");
_Static_assert(sizeof(Tc2LnStatsOut) == 40, "Tc2LnStatsOut ABI size mismatch");
_Static_assert(sizeof(Tc2CotangentSpec) == 8, "Tc2CotangentSpec ABI size mismatch");
_Static_assert(sizeof(Tc2BackwardGradInputs) == 88, "Tc2BackwardGradInputs ABI size mismatch");
_Static_assert(sizeof(Tc2MaskViews) == 40, "Tc2MaskViews ABI size mismatch");
#endif

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* TC2_TRUNK_ABI_H_ */
