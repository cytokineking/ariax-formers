/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 */
#ifndef TC2_WEIGHTS_ABI_H_
#define TC2_WEIGHTS_ABI_H_

#include <stdint.h>

#include "tc2_trunk_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TC2_WEIGHT_SLAB_MAGIC 0x54433257534C4142ULL /* "TC2WSLAB" */
#define TC2_WEIGHT_SLAB_ALIGN 256u
#define TC2_EVO_SUBLAYER_COUNT 9u

typedef enum Tc2WeightLayoutKind {
  TC2_WLAYOUT_UNKNOWN = 0,
  TC2_WLAYOUT_SM80_TRIMUL_BF16 = 1,
  TC2_WLAYOUT_SM90_TRIMUL_BF16 = 2,
  TC2_WLAYOUT_SM80_TRIATTN_BF16 = 3,
  TC2_WLAYOUT_SM90_TRIATTN_BF16 = 4,
  TC2_WLAYOUT_PAIR_TRANS_BF16 = 5,
  TC2_WLAYOUT_OPM_BF16 = 6,
  TC2_WLAYOUT_MSA_ROW_BF16 = 7,
  TC2_WLAYOUT_MSA_COL_BF16 = 8,
  TC2_WLAYOUT_MSA_TRANS_BF16 = 9
} Tc2WeightLayoutKind;

typedef enum Tc2WeightFlags {
  TC2_WFLAG_HALF_SWAPPED_INCOMING = (1u << 0), /* Incoming TriMul halves pre-swapped. */
  TC2_WFLAG_PRETRANSPOSED_BWD = (1u << 1),     /* Backward transposed matrices baked in. */
  TC2_WFLAG_BF16_GEMMS = (1u << 2),            /* All GEMM matrices stored once in BF16. */
  TC2_WFLAG_FP32_LN_BIAS = (1u << 3),          /* LayerNorm scales/offsets/biases in FP32. */
  TC2_WFLAG_ZERO_FP32_GEMM_DUP = (1u << 4),    /* No duplicate FP32 GEMM weight slab. */
  TC2_WFLAG_FULL_EVO = (1u << 5),              /* All 9 Evoformer sublayer weights packed. */
  TC2_WFLAG_RAW_BLOCK_PAYLOAD = (1u << 6)      /* Unwrapped 1-block payload (data_off=0, blk_idx=0). */
} Tc2WeightFlags;

/* Byte offset and span of one packed sublayer inside the immutable weight slab. */
typedef struct Tc2SublayerWeightDesc {
  uint64_t offset;       /* 256-byte aligned byte offset from slab base pointer. */
  uint64_t bytes;        /* Packed byte size for this sublayer. */
  uint32_t layout_kind;  /* Tc2WeightLayoutKind. */
  uint32_t flags;        /* Bitwise OR of Tc2WeightFlags. */
} Tc2SublayerWeightDesc;

/* 64-bit byte offsets from slab base for all 9 Evoformer sublayers.
 * Supports arch-specific packed layouts (SM80/86/89/120 vs SM90A).
 * Incoming TriMul half-swap and pre-transposed backward matrices are baked in;
 * GEMM weights are BF16 only (zero duplicate FP32 slab), while LN scales/offsets/biases are FP32.
 */
typedef struct Tc2BlockWeightOffsets {
  uint64_t block_base_offset;
  uint64_t block_total_bytes;
  uint32_t block_index;
  uint32_t arch_layout_id;  /* Tc2ArchId matching packed layout. */
  Tc2SublayerWeightDesc opm;
  Tc2SublayerWeightDesc msa_row;
  Tc2SublayerWeightDesc msa_col;
  Tc2SublayerWeightDesc msa_trans;
  Tc2SublayerWeightDesc trimul_out;
  Tc2SublayerWeightDesc trimul_in;
  Tc2SublayerWeightDesc triattn_start;
  Tc2SublayerWeightDesc triattn_end;
  Tc2SublayerWeightDesc pair_trans;
} Tc2BlockWeightOffsets;

/* Immutable JAX-owned weight slab header placed at byte offset 0. */
typedef struct Tc2WeightSlabHeader {
  uint64_t magic;                  /* TC2_WEIGHT_SLAB_MAGIC */
  uint32_t abi_version;            /* TC2_TRUNK_ABI_VERSION */
  uint32_t arch_id;                /* Tc2ArchId */
  uint32_t num_blocks;             /* 1..TC2_MAX_EVOFORMER_BLOCKS (48 for AF2 trunk) */
  uint32_t alignment;              /* TC2_WEIGHT_SLAB_ALIGN (256) */
  uint64_t total_bytes;            /* Full slab allocation size (multiple of 256). */
  uint64_t weight_fingerprint_u64; /* Content hash identifying model & packed layout. */
  uint64_t blocks_table_offset;    /* Offset of Tc2BlockWeightOffsets[num_blocks]. */
  uint64_t data_offset;            /* 256-byte aligned start of packed tensor payload. */
  uint32_t flags;                  /* Bitwise OR of Tc2WeightFlags. */
  uint32_t reserved;
} Tc2WeightSlabHeader;

#ifdef __cplusplus
static_assert(sizeof(Tc2SublayerWeightDesc) == 24, "Tc2SublayerWeightDesc ABI size mismatch");
static_assert(sizeof(Tc2BlockWeightOffsets) == 240, "Tc2BlockWeightOffsets ABI size mismatch");
static_assert(sizeof(Tc2WeightSlabHeader) == 64, "Tc2WeightSlabHeader ABI size mismatch");
#else
_Static_assert(sizeof(Tc2SublayerWeightDesc) == 24, "Tc2SublayerWeightDesc ABI size mismatch");
_Static_assert(sizeof(Tc2BlockWeightOffsets) == 240, "Tc2BlockWeightOffsets ABI size mismatch");
_Static_assert(sizeof(Tc2WeightSlabHeader) == 64, "Tc2WeightSlabHeader ABI size mismatch");
#endif

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* TC2_WEIGHTS_ABI_H_ */
