/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Framework-agnostic C99 ABI for the native Apple Silicon Metal Wave 4C engine:
 *   1. Full 3-Encoder / 3-Decoder ProteinMPNN / SolubleMPNN / MembraneMPNN /
 *      LigandMPNN engine (96x W1-factorized decoder, L_s[22, 128] LUT,
 *      PRECISE_FP32 and FAST_BF16, SHARED_GRAPH, CSR TIE_GROUPS,
 *      SIMULTANEOUS_GROUPS, EXTERNAL_NOISE, Philox4x32-10, LIGAND/PROTEIN/
 *      JAX_GUMBEL sampling modes).
 *   2. Generalized Sparse kNN / Edge-Attention / Message-Reduce engine
 *      (1-for-1 match with csrc/core/abi/afm_sparse_edge_api.h: strict FP32
 *      geometry/softmax/reductions, bounds-checked nbr_idx, bitwise-deterministic
 *      zero-float-atomic inverted-CSR backward).
 *
 * Architectural invariants:
 *   - Pure C99 / C++20 standalone header: includes only "afm_metal_v1.h"
 *     (ZERO Metal/Foundation/ObjC/PyTorch/JAX/CUDA headers).
 *   - All structs begin with uint32_t struct_bytes and enforce explicit LP64
 *     size/offset static assertions with zero implicit padding.
 *   - Dispatch entry points encode onto the caller-borrowed opaque
 *     id<MTLComputeCommandEncoder> and NEVER commit, endEncoding, or wait.
 *   - If mtl_device is NULL, the engine uses the encoder's device.
 */
#ifndef AFM_METAL_MPNN_SPARSE_V1_H_
#define AFM_METAL_MPNN_SPARSE_V1_H_

#include "afm_metal_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
#define AFM_METAL_MS_SA(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_METAL_MS_SA(cond, msg) _Static_assert((cond), msg)
#else
#define AFM_METAL_MS_CAT_IMPL(a, b) a##b
#define AFM_METAL_MS_CAT(a, b) AFM_METAL_MS_CAT_IMPL(a, b)
#define AFM_METAL_MS_SA(cond, msg) \
  typedef char AFM_METAL_MS_CAT(afm_metal_ms_sa_, __LINE__)[(cond) ? 1 : -1]
#endif

/* ========================================================================= */
/* 1. Full 3-Enc / 3-Dec ProteinMPNN / LigandMPNN (`afm_metal_mpnn_*`)       */
/* ========================================================================= */

#define AFM_METAL_MPNN_ALIGN       256u
#define AFM_METAL_MPNN_MAX_BATCH   64u
#define AFM_METAL_MPNN_MAX_L       2048u
#define AFM_METAL_MPNN_MAX_K       64u
#define AFM_METAL_MPNN_C           128u
#define AFM_METAL_MPNN_FF          512u
#define AFM_METAL_MPNN_NUM_ENC     3u
#define AFM_METAL_MPNN_NUM_DEC     3u
#define AFM_METAL_MPNN_NUM_RBF     16u
#define AFM_METAL_MPNN_POS_BINS    66u
#define AFM_METAL_MPNN_EDGE_IN     416u
#define AFM_METAL_MPNN_VOCAB       21u
#define AFM_METAL_MPNN_SENTINEL_AA 21u
#define AFM_METAL_MPNN_LS_ROWS     22u

#define AFM_METAL_MPNN_SLAB_MAGIC0 0x504D4641u /* "AFMP" little-endian */
#define AFM_METAL_MPNN_SLAB_MAGIC1 0x3130304Eu /* "N001" little-endian */

typedef enum AfmMetalMpnnSampleModeV1 {
  AFM_METAL_MPNN_SAMPLE_LIGAND     = 0u,
  AFM_METAL_MPNN_SAMPLE_PROTEIN    = 1u,
  AFM_METAL_MPNN_SAMPLE_JAX_GUMBEL = 2u
} AfmMetalMpnnSampleModeV1;

/* Behavior flags (low 8 bits match csrc/core/abi/afm_mpnn_api.h 1-for-1). */
#define AFM_METAL_MPNN_FLAG_PRECISE_FP32        0u
#define AFM_METAL_MPNN_FLAG_SHARED_GRAPH        (1u << 0) /* G=1 encoder broadcast across B samples. */
#define AFM_METAL_MPNN_FLAG_TIE_GROUPS          (1u << 1) /* CSR tied groups (offsets/nodes/weights). */
#define AFM_METAL_MPNN_FLAG_SIMULTANEOUS_GROUPS (1u << 2) /* rank[node]=group_id (no intra-group attn). */
#define AFM_METAL_MPNN_FLAG_EXTERNAL_NOISE      (1u << 3) /* Use u_or_gumbel[B,L,21] instead of Philox. */
#define AFM_METAL_MPNN_FLAG_LIGAND_MODE         (1u << 4) /* Metadata marker for ligand/membrane decode. */
#define AFM_METAL_MPNN_FLAG_RETURN_LOG_PROBS    (1u << 5) /* Write log_probs_out[B,L,21] (required non-NULL). */
#define AFM_METAL_MPNN_FLAG_RETURN_PROBS        (1u << 6) /* Write probs_out[B,L,21] (required non-NULL). */
#define AFM_METAL_MPNN_FLAG_FAST_BF16           (1u << 7) /* BF16 slab mats/acts; FP32 norms/biases/GELU/logits. */
#define AFM_METAL_MPNN_FLAG_RETURN_LOGITS       (1u << 8) /* Write raw FP32 logits_out[B,L,21] (required non-NULL). */
#define AFM_METAL_MPNN_FULL_FLAG_VALID_MASK     0x1FFu

/*
 * Descriptor for afm_metal_mpnn_{scratch_bytes,encode,decode_sample,full}_v1.
 * Exact size: 632 bytes, align 8, zero implicit padding.
 *
 * Slab layout matches csrc/core/abi/afm_mpnn_api.h (AFMPN001 magic, 256B header,
 * 256B-aligned blocks; PRECISE_FP32 stores [in, out] FP32 matrices, FAST_BF16
 * stores [out, in] BF16 matrices; L_s[22, 128] is always row-major).
 *
 * G = (flags & SHARED_GRAPH) ? 1 : B.
 *   - encode_v1 with X_backbone != NULL runs Stage 1 ProteinFeatures (virtual Cb,
 *     deterministic Ca kNN, 25-pair RBFs, pos_lut, edge_embed, norm_edges, W_e)
 *     followed by Stage 2 (3x EncLayer), writing h_V_enc, h_E_enc, E_idx.
 *   - encode_v1 with X_backbone == NULL runs Stage 2 (3x EncLayer) in-place on
 *     caller-supplied h_V_enc, h_E_enc, E_idx (for LigandMPNN / custom graphs).
 *   - decode_sample_v1 runs Stage 3 (3x W1-factorized autoregressive DecLayer).
 *   - full_v1 runs encode_v1 followed by decode_sample_v1 in a single encoder.
 */
typedef struct AfmMetalMpnnDescV1 {
  uint32_t struct_bytes;  /* +0   Must equal sizeof(AfmMetalMpnnDescV1) (632). */
  uint32_t version;       /* +4   Must equal AFM_METAL_VERSION (1). */
  uint32_t flags;         /* +8   Bitwise OR of AFM_METAL_MPNN_FLAG_*. */
  uint32_t B;             /* +12  Decoder batch size [1..64]. */
  uint32_t L;             /* +16  Sequence length [1..2048]. */
  uint32_t K;             /* +20  Effective k_neighbors [1..64], <= L. */
  uint32_t C;             /* +24  Hidden width (must equal 128). */
  uint32_t num_enc;       /* +28  Encoder layers (must equal 3). */
  uint32_t num_dec;       /* +32  Decoder layers (must equal 3). */
  uint32_t num_rbf;       /* +36  RBF bins (must equal 16). */
  uint32_t vocab;         /* +40  Output alphabet size (must equal 21). */
  uint32_t sample_mode;   /* +44  AfmMetalMpnnSampleModeV1 (0, 1, or 2). */
  uint32_t num_groups;    /* +48  Used iff TIE_GROUPS; must satisfy 1 <= num_groups <= L. */
  uint32_t reserved0;     /* +52  Must be 0. */
  float    scale;         /* +56  Message divisor (<= 0 => 30.0f; must be finite). */
  float    eps;           /* +60  LayerNorm eps (<= 0 => 1e-5f; must be finite). */
  uint64_t seed;          /* +64  Philox4x32-10 64-bit key. */
  uint64_t rng_offset;    /* +72  Philox4x32-10 64-bit offset. */

  AfmMetalSpanV1 slab;           /* +80  Packed AFMPN001 weight slab (256B aligned). */
  AfmMetalSpanV1 X_backbone;     /* +104 Optional [G, L, 4, 3] FP32 (N, CA, C, O). */
  AfmMetalSpanV1 mask;           /* +128 [G, L] FP32 (required). */
  AfmMetalSpanV1 residue_idx;    /* +152 [G, L] I32 (required iff X_backbone != NULL). */
  AfmMetalSpanV1 chain_labels;   /* +176 [G, L] I32 (required iff X_backbone != NULL). */
  AfmMetalSpanV1 h_V_enc;        /* +200 [G, L, 128] FP32 or BF16 (matching FAST_BF16). */
  AfmMetalSpanV1 h_E_enc;        /* +224 [G, L, K, 128] FP32 or BF16 (matching FAST_BF16). */
  AfmMetalSpanV1 E_idx;          /* +248 [G, L, K] I32. */
  AfmMetalSpanV1 chain_mask;     /* +272 [B, L] FP32 (0=fixed, 1=design; decode/full). */
  AfmMetalSpanV1 S_in;           /* +296 [B, L] I32 (initial/fixed AA; decode/full). */
  AfmMetalSpanV1 decoding_order; /* +320 [B, L] I32 (required iff decode/full && !TIE_GROUPS). */
  AfmMetalSpanV1 bias;           /* +344 Optional [B, L, 21] FP32. */
  AfmMetalSpanV1 temperature;    /* +368 Optional [B, L] FP32. */
  AfmMetalSpanV1 omit_aa_mask;   /* +392 Optional [B, L, 21] U8. */
  AfmMetalSpanV1 group_offsets;  /* +416 Optional [num_groups + 1] I32 (required iff TIE_GROUPS). */
  AfmMetalSpanV1 group_nodes;    /* +440 Optional [L] I32 (required iff TIE_GROUPS). */
  AfmMetalSpanV1 group_weights;  /* +464 Optional [L] FP32. */
  AfmMetalSpanV1 u_or_gumbel;    /* +488 Optional [B, L, 21] FP32 (required iff EXTERNAL_NOISE). */
  AfmMetalSpanV1 S_out;          /* +512 [B, L] I32 (required for decode/full). */
  AfmMetalSpanV1 logits_out;     /* +536 Optional [B, L, 21] FP32 (written iff RETURN_LOGITS). */
  AfmMetalSpanV1 probs_out;      /* +560 Optional [B, L, 21] FP32 (written iff RETURN_PROBS). */
  AfmMetalSpanV1 log_probs_out;  /* +584 Optional [B, L, 21] FP32 (written iff RETURN_LOG_PROBS). */
  AfmMetalSpanV1 scratch;        /* +608 256B-aligned workspace. */
} AfmMetalMpnnDescV1;

AFM_METAL_MS_SA(sizeof(AfmMetalMpnnDescV1) == 632u,
                "AfmMetalMpnnDescV1 must be exactly 632 bytes");
AFM_METAL_MS_SA(offsetof(AfmMetalMpnnDescV1, seed) == 64u,
                "AfmMetalMpnnDescV1.seed offset");
AFM_METAL_MS_SA(offsetof(AfmMetalMpnnDescV1, slab) == 80u,
                "AfmMetalMpnnDescV1.slab offset");
AFM_METAL_MS_SA(offsetof(AfmMetalMpnnDescV1, h_V_enc) == 200u,
                "AfmMetalMpnnDescV1.h_V_enc offset");
AFM_METAL_MS_SA(offsetof(AfmMetalMpnnDescV1, S_out) == 512u,
                "AfmMetalMpnnDescV1.S_out offset");
AFM_METAL_MS_SA(offsetof(AfmMetalMpnnDescV1, scratch) == 608u,
                "AfmMetalMpnnDescV1.scratch offset");

/* ========================================================================= */
/* 2. Sparse kNN & Edge Engine (`afm_metal_edge_*`)                          */
/*    1-for-1 mirror of csrc/core/abi/afm_sparse_edge_api.h                  */
/* ========================================================================= */

#define AFM_METAL_EDGE_MAX_K   64u
#define AFM_METAL_EDGE_MAX_H   32u
#define AFM_METAL_EDGE_MAX_D   64u
#define AFM_METAL_EDGE_MAX_C   512u
#define AFM_METAL_EDGE_MAX_RBF 64u

typedef enum AfmMetalEdgeReduceOpV1 {
  AFM_METAL_EDGE_REDUCE_SUM  = 0u,
  AFM_METAL_EDGE_REDUCE_MEAN = 1u,
  AFM_METAL_EDGE_REDUCE_MAX  = 2u
} AfmMetalEdgeReduceOpV1;

typedef enum AfmMetalEdgeOpKindV1 {
  AFM_METAL_EDGE_OP_KNN        = 0u,
  AFM_METAL_EDGE_OP_ATTN_FWD   = 1u,
  AFM_METAL_EDGE_OP_ATTN_BWD   = 2u,
  AFM_METAL_EDGE_OP_REDUCE_FWD = 3u,
  AFM_METAL_EDGE_OP_REDUCE_BWD = 4u
} AfmMetalEdgeOpKindV1;

/* Flags for AfmMetalEdgeKnnDescV1.flags. */
#define AFM_METAL_EDGE_KNN_EXCLUDE_SELF (1u << 0) /* Exclude j == i when N_q == N_k. */
#define AFM_METAL_EDGE_KNN_COMPUTE_RBF  (1u << 1) /* Emit Gaussian RBF [B, N_q, K, num_rbf]. */
#define AFM_METAL_EDGE_KNN_COMPUTE_UNIT (1u << 2) /* Emit (x_k - x_q) / dist [B, N_q, K, 3]. */
#define AFM_METAL_EDGE_KNN_VALID_MASK   0x7u

/* Flags for attention and message-reduce ops. */
#define AFM_METAL_EDGE_FLAG_BF16_IO       (1u << 0) /* Data tensors are BF16; math/softmax/masks/LSE FP32. */
#define AFM_METAL_EDGE_FLAG_HAS_EDGE_BIAS (1u << 1) /* Use edge_bias [B, N_q, K, H] on attn ops. */
#define AFM_METAL_EDGE_FLAG_HAS_MASK      (1u << 2) /* Use FP32 nbr_mask [B, N_q, K]. */
#define AFM_METAL_EDGE_FLAG_HAS_EDGE_FEAT (1u << 3) /* Add edge_feat [B, N_q, K, C] on reduce ops. */
#define AFM_METAL_EDGE_FLAG_HAS_GATE      (1u << 4) /* Multiply edge message by gate [B, N_q, K, C]. */
#define AFM_METAL_EDGE_FLAG_GATE_SIGMOID  (1u << 5) /* Apply sigmoid(gate); requires HAS_GATE. */

#define AFM_METAL_EDGE_ATTN_VALID_MASK \
  (AFM_METAL_EDGE_FLAG_BF16_IO | AFM_METAL_EDGE_FLAG_HAS_EDGE_BIAS | \
   AFM_METAL_EDGE_FLAG_HAS_MASK)

#define AFM_METAL_EDGE_REDUCE_VALID_MASK \
  (AFM_METAL_EDGE_FLAG_BF16_IO | AFM_METAL_EDGE_FLAG_HAS_MASK | \
   AFM_METAL_EDGE_FLAG_HAS_EDGE_FEAT | AFM_METAL_EDGE_FLAG_HAS_GATE | \
   AFM_METAL_EDGE_FLAG_GATE_SIGMOID)

/* Query arguments for afm_metal_edge_scratch_bytes_v1 (40 bytes, align 4). */
typedef struct AfmMetalEdgeQueryV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmMetalEdgeQueryV1) (40). */
  uint32_t op_kind;      /* +4  AfmMetalEdgeOpKindV1. */
  uint32_t B;            /* +8  Batch size (>= 1). */
  uint32_t N_q;          /* +12 Query count (>= 1). */
  uint32_t N_k;          /* +16 Key / source count (>= 1). */
  uint32_t K;            /* +20 Neighbors per query [1..64]. */
  uint32_t H;            /* +24 Attn heads [1..32] (ignored for KNN / REDUCE). */
  uint32_t D_or_C;       /* +28 Attn D [1..64] or Reduce C [1..512]. */
  uint32_t flags;        /* +32 Op flags. */
  uint32_t reserved0;    /* +36 Must be 0. */
} AfmMetalEdgeQueryV1;

AFM_METAL_MS_SA(sizeof(AfmMetalEdgeQueryV1) == 40u,
                "AfmMetalEdgeQueryV1 must be exactly 40 bytes");

/* Arguments for afm_metal_edge_knn_build_v1 (264 bytes, align 8). */
typedef struct AfmMetalEdgeKnnDescV1 {
  uint32_t struct_bytes; /* +0   Must equal sizeof(AfmMetalEdgeKnnDescV1) (264). */
  uint32_t flags;        /* +4   Bitwise OR of AFM_METAL_EDGE_KNN_*. */
  uint32_t B;            /* +8   Batch size (>= 1). */
  uint32_t N_q;          /* +12  Query count [1..INT32_MAX-1]. */
  uint32_t N_k;          /* +16  Key count [1..INT32_MAX-1]. */
  uint32_t K;            /* +20  Neighbors per query [1..64]. */
  uint32_t num_rbf;      /* +24  RBF bin count [0..64]. */
  float    rbf_min;      /* +28  Finite RBF lower bound. */
  float    rbf_max;      /* +32  Finite RBF upper bound. */
  float    rbf_sigma;    /* +36  RBF width (<= 0 => auto (rbf_max - rbf_min) / num_rbf). */
  float    eps;          /* +40  Finite >= 0 distance epsilon. */
  uint32_t reserved0;    /* +44  Must be 0. */
  AfmMetalSpanV1 coords_q;     /* +48  [B, N_q, 3] FP32 (required). */
  AfmMetalSpanV1 coords_k;     /* +72  [B, N_k, 3] FP32 (required). */
  AfmMetalSpanV1 mask_q;       /* +96  [B, N_q] FP32 (optional). */
  AfmMetalSpanV1 mask_k;       /* +120 [B, N_k] FP32 (optional). */
  AfmMetalSpanV1 nbr_idx;      /* +144 [B, N_q, K] I32 (required). */
  AfmMetalSpanV1 nbr_dist;     /* +168 [B, N_q, K] FP32 (required). */
  AfmMetalSpanV1 nbr_mask;     /* +192 [B, N_q, K] FP32 0.0f / 1.0f (required). */
  AfmMetalSpanV1 rbf_out;      /* +216 [B, N_q, K, num_rbf] FP32 (req iff COMPUTE_RBF && num_rbf > 0). */
  AfmMetalSpanV1 unit_vec_out; /* +240 [B, N_q, K, 3] FP32 (req iff COMPUTE_UNIT). */
} AfmMetalEdgeKnnDescV1;

AFM_METAL_MS_SA(sizeof(AfmMetalEdgeKnnDescV1) == 264u,
                "AfmMetalEdgeKnnDescV1 must be exactly 264 bytes");
AFM_METAL_MS_SA(offsetof(AfmMetalEdgeKnnDescV1, coords_q) == 48u,
                "AfmMetalEdgeKnnDescV1.coords_q offset");
AFM_METAL_MS_SA(offsetof(AfmMetalEdgeKnnDescV1, unit_vec_out) == 240u,
                "AfmMetalEdgeKnnDescV1.unit_vec_out offset");

/* Arguments for afm_metal_edge_attn_fwd_v1 (232 bytes, align 8). */
typedef struct AfmMetalEdgeAttnFwdDescV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmMetalEdgeAttnFwdDescV1) (232). */
  uint32_t flags;        /* +4  Bitwise OR of AFM_METAL_EDGE_ATTN_VALID_MASK. */
  uint32_t B;            /* +8  Batch size (>= 1). */
  uint32_t N_q;          /* +12 Query count (>= 1). */
  uint32_t N_k;          /* +16 Key/value count [1..INT32_MAX-1]. */
  uint32_t K;            /* +20 Neighbors per query [1..64]. */
  uint32_t H;            /* +24 Attention heads [1..32]. */
  uint32_t D;            /* +28 Head dimension [1..64]. */
  float    scale;        /* +32 Logit scale (<= 0 => 1 / sqrt(D)). */
  uint32_t reserved0;    /* +36 Must be 0. */
  AfmMetalSpanV1 q;         /* +40  [B, N_q, H, D] FP32 or BF16 (required). */
  AfmMetalSpanV1 k;         /* +64  [B, N_k, H, D] FP32 or BF16 (required). */
  AfmMetalSpanV1 v;         /* +88  [B, N_k, H, D] FP32 or BF16 (required). */
  AfmMetalSpanV1 nbr_idx;   /* +112 [B, N_q, K] I32 (required, bounds-checked). */
  AfmMetalSpanV1 edge_bias; /* +136 [B, N_q, K, H] FP32 or BF16 (req iff HAS_EDGE_BIAS). */
  AfmMetalSpanV1 nbr_mask;  /* +160 [B, N_q, K] FP32 (req iff HAS_MASK). */
  AfmMetalSpanV1 out;       /* +184 [B, N_q, H, D] FP32 or BF16 (required). */
  AfmMetalSpanV1 lse;       /* +208 [B, N_q, H] FP32 (optional). */
} AfmMetalEdgeAttnFwdDescV1;

AFM_METAL_MS_SA(sizeof(AfmMetalEdgeAttnFwdDescV1) == 232u,
                "AfmMetalEdgeAttnFwdDescV1 must be exactly 232 bytes");
AFM_METAL_MS_SA(offsetof(AfmMetalEdgeAttnFwdDescV1, q) == 40u,
                "AfmMetalEdgeAttnFwdDescV1.q offset");
AFM_METAL_MS_SA(offsetof(AfmMetalEdgeAttnFwdDescV1, lse) == 208u,
                "AfmMetalEdgeAttnFwdDescV1.lse offset");

/* Arguments for afm_metal_edge_attn_bwd_v1 (352 bytes, align 8). */
typedef struct AfmMetalEdgeAttnBwdDescV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmMetalEdgeAttnBwdDescV1) (352). */
  uint32_t flags;        /* +4  Bitwise OR of AFM_METAL_EDGE_ATTN_VALID_MASK. */
  uint32_t B;            /* +8  Batch size (>= 1). */
  uint32_t N_q;          /* +12 Query count (>= 1). */
  uint32_t N_k;          /* +16 Key/value count [1..INT32_MAX-1]. */
  uint32_t K;            /* +20 Neighbors per query [1..64]. */
  uint32_t H;            /* +24 Attention heads [1..32]. */
  uint32_t D;            /* +28 Head dimension [1..64]. */
  float    scale;        /* +32 Logit scale (<= 0 => 1 / sqrt(D)). */
  uint32_t reserved0;    /* +36 Must be 0. */
  AfmMetalSpanV1 d_out;       /* +40  [B, N_q, H, D] FP32 or BF16 (required). */
  AfmMetalSpanV1 q;           /* +64  [B, N_q, H, D] FP32 or BF16 (required). */
  AfmMetalSpanV1 k;           /* +88  [B, N_k, H, D] FP32 or BF16 (required). */
  AfmMetalSpanV1 v;           /* +112 [B, N_k, H, D] FP32 or BF16 (required). */
  AfmMetalSpanV1 nbr_idx;     /* +136 [B, N_q, K] I32 (required, bounds-checked). */
  AfmMetalSpanV1 edge_bias;   /* +160 [B, N_q, K, H] FP32 or BF16 (req iff HAS_EDGE_BIAS). */
  AfmMetalSpanV1 nbr_mask;    /* +184 [B, N_q, K] FP32 (req iff HAS_MASK). */
  AfmMetalSpanV1 lse;         /* +208 [B, N_q, H] FP32 (optional; NULL to recompute). */
  AfmMetalSpanV1 d_q;         /* +232 [B, N_q, H, D] FP32 or BF16 (optional). */
  AfmMetalSpanV1 d_k;         /* +256 [B, N_k, H, D] FP32 or BF16 (optional). */
  AfmMetalSpanV1 d_v;         /* +280 [B, N_k, H, D] FP32 or BF16 (optional). */
  AfmMetalSpanV1 d_edge_bias; /* +304 [B, N_q, K, H] FP32 or BF16 (optional). */
  AfmMetalSpanV1 scratch;     /* +328 256B-aligned workspace (req iff d_k || d_v). */
} AfmMetalEdgeAttnBwdDescV1;

AFM_METAL_MS_SA(sizeof(AfmMetalEdgeAttnBwdDescV1) == 352u,
                "AfmMetalEdgeAttnBwdDescV1 must be exactly 352 bytes");
AFM_METAL_MS_SA(offsetof(AfmMetalEdgeAttnBwdDescV1, d_out) == 40u,
                "AfmMetalEdgeAttnBwdDescV1.d_out offset");
AFM_METAL_MS_SA(offsetof(AfmMetalEdgeAttnBwdDescV1, scratch) == 328u,
                "AfmMetalEdgeAttnBwdDescV1.scratch offset");

/* Arguments for afm_metal_edge_reduce_fwd_v1 (200 bytes, align 8). */
typedef struct AfmMetalEdgeReduceFwdDescV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmMetalEdgeReduceFwdDescV1) (200). */
  uint32_t flags;        /* +4  Bitwise OR of AFM_METAL_EDGE_REDUCE_VALID_MASK. */
  uint32_t reduce_op;    /* +8  AfmMetalEdgeReduceOpV1 (SUM=0, MEAN=1, MAX=2). */
  uint32_t B;            /* +12 Batch size (>= 1). */
  uint32_t N_q;          /* +16 Query count (>= 1). */
  uint32_t N_k;          /* +20 Source node count [1..INT32_MAX-1]. */
  uint32_t K;            /* +24 Neighbors per query [1..64]. */
  uint32_t C;            /* +28 Channel width [1..512]. */
  AfmMetalSpanV1 src_nodes;  /* +32  [B, N_k, C] FP32 or BF16 (required). */
  AfmMetalSpanV1 nbr_idx;    /* +56  [B, N_q, K] I32 (required, bounds-checked). */
  AfmMetalSpanV1 edge_feat;  /* +80  [B, N_q, K, C] FP32 or BF16 (req iff HAS_EDGE_FEAT). */
  AfmMetalSpanV1 gate;       /* +104 [B, N_q, K, C] FP32 or BF16 (req iff HAS_GATE). */
  AfmMetalSpanV1 nbr_mask;   /* +128 [B, N_q, K] FP32 (req iff HAS_MASK). */
  AfmMetalSpanV1 out;        /* +152 [B, N_q, C] FP32 or BF16 (required). */
  AfmMetalSpanV1 argmax_idx; /* +176 [B, N_q, C] I32 (optional; MAX only). */
} AfmMetalEdgeReduceFwdDescV1;

AFM_METAL_MS_SA(sizeof(AfmMetalEdgeReduceFwdDescV1) == 200u,
                "AfmMetalEdgeReduceFwdDescV1 must be exactly 200 bytes");
AFM_METAL_MS_SA(offsetof(AfmMetalEdgeReduceFwdDescV1, src_nodes) == 32u,
                "AfmMetalEdgeReduceFwdDescV1.src_nodes offset");
AFM_METAL_MS_SA(offsetof(AfmMetalEdgeReduceFwdDescV1, argmax_idx) == 176u,
                "AfmMetalEdgeReduceFwdDescV1.argmax_idx offset");

/* Arguments for afm_metal_edge_reduce_bwd_v1 (296 bytes, align 8). */
typedef struct AfmMetalEdgeReduceBwdDescV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmMetalEdgeReduceBwdDescV1) (296). */
  uint32_t flags;        /* +4  Bitwise OR of AFM_METAL_EDGE_REDUCE_VALID_MASK. */
  uint32_t reduce_op;    /* +8  AfmMetalEdgeReduceOpV1 (SUM=0, MEAN=1, MAX=2). */
  uint32_t B;            /* +12 Batch size (>= 1). */
  uint32_t N_q;          /* +16 Query count (>= 1). */
  uint32_t N_k;          /* +20 Source node count [1..INT32_MAX-1]. */
  uint32_t K;            /* +24 Neighbors per query [1..64]. */
  uint32_t C;            /* +28 Channel width [1..512]. */
  AfmMetalSpanV1 d_out;       /* +32  [B, N_q, C] FP32 or BF16 (required). */
  AfmMetalSpanV1 src_nodes;   /* +56  [B, N_k, C] (req if d_gate || (MAX && !argmax_idx)). */
  AfmMetalSpanV1 nbr_idx;     /* +80  [B, N_q, K] I32 (required, bounds-checked). */
  AfmMetalSpanV1 edge_feat;   /* +104 [B, N_q, K, C] (req if HAS_EDGE_FEAT && (d_gate || (MAX && !argmax_idx))). */
  AfmMetalSpanV1 gate;        /* +128 [B, N_q, K, C] (req iff HAS_GATE). */
  AfmMetalSpanV1 nbr_mask;    /* +152 [B, N_q, K] FP32 (req iff HAS_MASK). */
  AfmMetalSpanV1 argmax_idx;  /* +176 [B, N_q, C] I32 (optional; MAX only). */
  AfmMetalSpanV1 d_src_nodes; /* +200 [B, N_k, C] FP32 or BF16 (optional). */
  AfmMetalSpanV1 d_edge_feat; /* +224 [B, N_q, K, C] FP32 or BF16 (optional). */
  AfmMetalSpanV1 d_gate;      /* +248 [B, N_q, K, C] FP32 or BF16 (optional). */
  AfmMetalSpanV1 scratch;     /* +272 256B-aligned workspace (req iff d_src_nodes). */
} AfmMetalEdgeReduceBwdDescV1;

AFM_METAL_MS_SA(sizeof(AfmMetalEdgeReduceBwdDescV1) == 296u,
                "AfmMetalEdgeReduceBwdDescV1 must be exactly 296 bytes");
AFM_METAL_MS_SA(offsetof(AfmMetalEdgeReduceBwdDescV1, d_out) == 32u,
                "AfmMetalEdgeReduceBwdDescV1.d_out offset");
AFM_METAL_MS_SA(offsetof(AfmMetalEdgeReduceBwdDescV1, scratch) == 272u,
                "AfmMetalEdgeReduceBwdDescV1.scratch offset");

/* ========================================================================= */
/* Exported C-ABI Entry Points                                               */
/* ========================================================================= */

AFM_METAL_EXPORT const char *afm_metal_mpnn_sparse_last_error_v1(void);

AFM_METAL_EXPORT uint64_t afm_metal_mpnn_scratch_bytes_v1(
    const AfmMetalMpnnDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_mpnn_encode_v1(
    void *mtl_device,
    void *mtl_encoder,
    const AfmMetalMpnnDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_mpnn_decode_sample_v1(
    void *mtl_device,
    void *mtl_encoder,
    const AfmMetalMpnnDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_mpnn_full_v1(
    void *mtl_device,
    void *mtl_encoder,
    const AfmMetalMpnnDescV1 *desc);

AFM_METAL_EXPORT uint64_t afm_metal_edge_scratch_bytes_v1(
    const AfmMetalEdgeQueryV1 *q);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_edge_knn_build_v1(
    void *mtl_device,
    void *mtl_encoder,
    const AfmMetalEdgeKnnDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_edge_attn_fwd_v1(
    void *mtl_device,
    void *mtl_encoder,
    const AfmMetalEdgeAttnFwdDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_edge_attn_bwd_v1(
    void *mtl_device,
    void *mtl_encoder,
    const AfmMetalEdgeAttnBwdDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_edge_reduce_fwd_v1(
    void *mtl_device,
    void *mtl_encoder,
    const AfmMetalEdgeReduceFwdDescV1 *desc);

AFM_METAL_EXPORT AfmMetalStatusV1 afm_metal_edge_reduce_bwd_v1(
    void *mtl_device,
    void *mtl_encoder,
    const AfmMetalEdgeReduceBwdDescV1 *desc);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_METAL_MPNN_SPARSE_V1_H_ */
