/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Pure-C11 standalone C-ABI header for the generalized Sparse Neighborhood /
 * Edge-Attention / Segmented-Reduction engine (`afm_edge_*`).
 *
 * Designed to power sparse graph / geometric attention / message-passing stages
 * across LigandMPNN, RF3 / RFD3 / RFD3NA, ProMera-2, RFD4-Proteina / Antibody,
 * AntiFold GVP, FAMPNN, Caliby, and Frame2Seq.
 *
 * Architectural invariants:
 *   - Pure C11 / C++20 standalone header (ZERO Torch/JAX/CUDA includes).
 *   - Every exported function uses extern "C" and AFM_EDGE_EXPORT visibility.
 *   - Every struct begins with explicit uint32_t struct_bytes and satisfies LP64
 *     size/offset static assertions with zero implicit padding.
 *   - Capture-safe: zero cudaMalloc/cudaFree/sync calls inside exec paths.
 *   - Distances, Gaussian RBFs, unit vectors, softmax, reductions, and scattered
 *     atomic gradient accumulations are ALWAYS computed in strict FP32, even
 *     when AFM_EDGE_FLAG_BF16_IO is set.
 *   - Every neighbor index `nbr_idx` is bounds-checked [0, N_k - 1] before any
 *     gather or scatter; out-of-range indices are treated as masked out with
 *     zero OOB reads or writes.
 */
#ifndef AFM_SPARSE_EDGE_API_H_
#define AFM_SPARSE_EDGE_API_H_

#include <stddef.h>
#include <stdint.h>

#ifndef AFM_EDGE_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define AFM_EDGE_EXPORT __attribute__((visibility("default")))
#else
#define AFM_EDGE_EXPORT
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_EDGE_API_VERSION 1u
#define AFM_EDGE_ALIGN 256u
#define AFM_EDGE_MAX_K 64u
#define AFM_EDGE_MAX_H 32u
#define AFM_EDGE_MAX_D 64u
#define AFM_EDGE_MAX_C 512u
#define AFM_EDGE_MAX_RBF 64u

typedef enum AfmEdgeStatus {
  AFM_EDGE_OK = 0,
  AFM_EDGE_ERR_INVALID_ARG = 1,
  AFM_EDGE_ERR_UNSUPPORTED = 2,
  AFM_EDGE_ERR_CUDA = 3,
  AFM_EDGE_ERR_OOM = 4
} AfmEdgeStatus;

typedef enum AfmEdgeReduceOp {
  AFM_EDGE_REDUCE_SUM = 0,
  AFM_EDGE_REDUCE_MEAN = 1,
  AFM_EDGE_REDUCE_MAX = 2
} AfmEdgeReduceOp;

typedef enum AfmEdgeOpKind {
  AFM_EDGE_OP_KNN = 0,
  AFM_EDGE_OP_ATTN_FWD = 1,
  AFM_EDGE_OP_ATTN_BWD = 2,
  AFM_EDGE_OP_REDUCE_FWD = 3,
  AFM_EDGE_OP_REDUCE_BWD = 4
} AfmEdgeOpKind;

/* Flags for AfmEdgeKnnArgsV1.flags. */
#define AFM_EDGE_KNN_EXCLUDE_SELF (1u << 0) /* Exclude j == i when N_q == N_k. */
#define AFM_EDGE_KNN_COMPUTE_RBF  (1u << 1) /* Emit Gaussian RBF [B, N_q, K, num_rbf]. */
#define AFM_EDGE_KNN_COMPUTE_UNIT (1u << 2) /* Emit (x_k - x_q) / dist [B, N_q, K, 3]. */
#define AFM_EDGE_KNN_VALID_MASK   0x7u

/* Flags for attention and message-reduce ops. */
#define AFM_EDGE_FLAG_BF16_IO       (1u << 0) /* Data tensors are BF16; math/softmax/masks/LSE stay FP32. */
#define AFM_EDGE_FLAG_HAS_EDGE_BIAS (1u << 1) /* Use edge_bias [B, N_q, K, H] on attn ops. */
#define AFM_EDGE_FLAG_HAS_MASK      (1u << 2) /* Use FP32 nbr_mask [B, N_q, K]. */
#define AFM_EDGE_FLAG_HAS_EDGE_FEAT (1u << 3) /* Add residual edge_feat [B, N_q, K, C] on reduce ops. */
#define AFM_EDGE_FLAG_HAS_GATE      (1u << 4) /* Multiply edge message by gate [B, N_q, K, C]. */
#define AFM_EDGE_FLAG_GATE_SIGMOID  (1u << 5) /* Apply sigmoid(gate); requires AFM_EDGE_FLAG_HAS_GATE. */

#define AFM_EDGE_ATTN_VALID_MASK \
  (AFM_EDGE_FLAG_BF16_IO | AFM_EDGE_FLAG_HAS_EDGE_BIAS | AFM_EDGE_FLAG_HAS_MASK)

#define AFM_EDGE_REDUCE_VALID_MASK                                  \
  (AFM_EDGE_FLAG_BF16_IO | AFM_EDGE_FLAG_HAS_MASK |                 \
   AFM_EDGE_FLAG_HAS_EDGE_FEAT | AFM_EDGE_FLAG_HAS_GATE |           \
   AFM_EDGE_FLAG_GATE_SIGMOID)

/* Query arguments for afm_edge_query_sizes (40 bytes, align 4). */
typedef struct AfmEdgeQueryArgsV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmEdgeQueryArgsV1) (40). */
  uint32_t op_kind;      /* +4  AfmEdgeOpKind. */
  uint32_t B;            /* +8  Batch size (>= 1). */
  uint32_t N_q;          /* +12 Query count (>= 1). */
  uint32_t N_k;          /* +16 Key / source count (>= 1). */
  uint32_t K;            /* +20 Neighbors per query [1..64]. */
  uint32_t H;            /* +24 Attn heads [1..32] (ignored for KNN / REDUCE). */
  uint32_t D_or_C;       /* +28 Attn D [1..64] or Reduce C [1..512] (ignored for KNN). */
  uint32_t flags;        /* +32 Op flags (e.g. AFM_EDGE_FLAG_BF16_IO). */
  uint32_t _pad0;        /* +36 Must be 0. */
} AfmEdgeQueryArgsV1;

/* Scratch sizing result returned by afm_edge_query_sizes (16 bytes, align 8). */
typedef struct AfmEdgeSizesV1 {
  uint32_t struct_bytes;  /* +0 Must equal sizeof(AfmEdgeSizesV1) (16). */
  uint32_t _pad0;         /* +4 Always 0. */
  uint64_t scratch_bytes; /* +8 Required FP32 scratch bytes (256B aligned; 0 if none). */
} AfmEdgeSizesV1;

/*
 * Arguments for afm_edge_knn_build (120 bytes, align 8).
 *
 * Supports both self-kNN (coords_q == coords_k or N_q == N_k with EXCLUDE_SELF)
 * and cross-kNN (N_q != N_k; EXCLUDE_SELF is ignored when N_q != N_k).
 *
 * Non-finite coordinates (!isfinite) and zero/non-finite mask entries are
 * filtered cleanly. Ties break deterministically by lowest candidate index j.
 * Exhausted neighbor slots (fewer than K valid keys) or invalid query rows emit
 * nbr_idx = 0, nbr_dist = 0.0f, nbr_mask = 0.0f, rbf_out = 0.0f, unit_vec = 0.0f.
 *
 * Distance formula:
 *   d2   = (kx - qx)^2 + (ky - qy)^2 + (kz - qz)^2  (candidates with !isfinite(d2) skipped)
 *   dist = sqrt(d2 + eps)                           (eps >= 0, finite)
 *
 * RBF formula (when COMPUTE_RBF && num_rbf > 0):
 *   sigma = (rbf_sigma > 0) ? rbf_sigma : (rbf_max - rbf_min) / num_rbf
 *   mu_r  = (num_rbf == 1) ? rbf_min : rbf_min + (rbf_max - rbf_min) * r / (num_rbf - 1)
 *   rbf[r] = exp(-((dist - mu_r) / sigma)^2) * nbr_mask
 *
 * Unit vector formula (when COMPUTE_UNIT):
 *   unit = (dist > 0) ? (x_k - x_q) / dist : {0, 0, 0}  (multiplied by nbr_mask)
 */
typedef struct AfmEdgeKnnArgsV1 {
  uint32_t struct_bytes; /* +0   Must equal sizeof(AfmEdgeKnnArgsV1) (120). */
  uint32_t flags;        /* +4   Bitwise OR of AFM_EDGE_KNN_*. */
  uint32_t B;            /* +8   Batch size (>= 1). */
  uint32_t N_q;          /* +12  Query count [1..INT32_MAX-1]. */
  uint32_t N_k;          /* +16  Key count [1..INT32_MAX-1]. */
  uint32_t K;            /* +20  Neighbors per query [1..64]. */
  uint32_t num_rbf;      /* +24  RBF bin count [0..64]. */
  float rbf_min;         /* +28  Finite RBF lower bound (e.g. 2.0f). */
  float rbf_max;         /* +32  Finite RBF upper bound (e.g. 22.0f). */
  float rbf_sigma;       /* +36  RBF width (<= 0 => auto (rbf_max - rbf_min) / num_rbf). */
  float eps;             /* +40  Finite >= 0 distance epsilon (e.g. 1e-6f). */
  uint32_t _pad0;        /* +44  Must be 0. */
  const float* coords_q; /* +48  [B, N_q, 3] FP32 (required). */
  const float* coords_k; /* +56  [B, N_k, 3] FP32 (required). */
  const float* mask_q;   /* +64  [B, N_q] FP32 (optional; NULL => all 1s). */
  const float* mask_k;   /* +72  [B, N_k] FP32 (optional; NULL => all 1s). */
  int32_t* nbr_idx;      /* +80  [B, N_q, K] int32 in [0, N_k - 1] (required). */
  float* nbr_dist;       /* +88  [B, N_q, K] FP32 (required). */
  float* nbr_mask;       /* +96  [B, N_q, K] FP32 0.0f / 1.0f (required). */
  float* rbf_out;        /* +104 [B, N_q, K, num_rbf] FP32 (required iff COMPUTE_RBF && num_rbf > 0). */
  float* unit_vec_out;   /* +112 [B, N_q, K, 3] FP32 (required iff COMPUTE_UNIT). */
} AfmEdgeKnnArgsV1;

/*
 * Arguments for afm_edge_attn_fwd (104 bytes, align 8).
 *
 * When AFM_EDGE_FLAG_BF16_IO is set, q/k/v/edge_bias/out are IEEE bfloat16;
 * otherwise they are FP32. nbr_mask and lse are ALWAYS FP32.
 *
 * Softmax is strictly FP32. For each (b, i, h):
 *   logits[m] = scale * dot(q[b,i,h], k[b, nbr_idx[b,i,m], h])
 *             + (has_edge_bias ? edge_bias[b,i,m,h] : 0)
 * Masked neighbors (out-of-range nbr_idx, nbr_mask == 0 / non-finite, or
 * non-finite logit) are excluded; all-masked rows emit out = 0, lse = 0.
 */
typedef struct AfmEdgeAttnFwdArgsV1 {
  uint32_t struct_bytes;   /* +0  Must equal sizeof(AfmEdgeAttnFwdArgsV1) (104). */
  uint32_t flags;          /* +4  Bitwise OR of AFM_EDGE_FLAG_* (attn mask). */
  uint32_t B;              /* +8  Batch size (>= 1). */
  uint32_t N_q;            /* +12 Query count (>= 1). */
  uint32_t N_k;            /* +16 Key/value count [1..INT32_MAX-1]. */
  uint32_t K;              /* +20 Neighbors per query [1..64]. */
  uint32_t H;              /* +24 Attention heads [1..32]. */
  uint32_t D;              /* +28 Head dimension [1..64]. */
  float scale;             /* +32 Logit scale (<= 0 => 1 / sqrt(D)). */
  uint32_t _pad0;          /* +36 Must be 0. */
  const void* q;           /* +40 [B, N_q, H, D] FP32 or BF16 (required). */
  const void* k;           /* +48 [B, N_k, H, D] FP32 or BF16 (required). */
  const void* v;           /* +56 [B, N_k, H, D] FP32 or BF16 (required). */
  const int32_t* nbr_idx;  /* +64 [B, N_q, K] int32 (required). */
  const void* edge_bias;   /* +72 [B, N_q, K, H] FP32 or BF16 (required iff HAS_EDGE_BIAS). */
  const float* nbr_mask;   /* +80 [B, N_q, K] FP32 (required iff HAS_MASK). */
  void* out;               /* +88 [B, N_q, H, D] FP32 or BF16 (required). */
  float* lse;              /* +96 [B, N_q, H] FP32 (optional; NULL to skip). */
} AfmEdgeAttnFwdArgsV1;

/*
 * Arguments for afm_edge_attn_bwd (152 bytes, align 8).
 *
 * Computes exact d_q, d_k, d_v, d_edge_bias (any subset may be NULL).
 * When lse is NULL, row log-sum-exp is recomputed in FP32 inside the kernel.
 * When BF16_IO is set and d_k != NULL or d_v != NULL, scratch must provide
 * 256B-aligned FP32 accumulation space from afm_edge_query_sizes
 * (align256(B * N_k * H * D * 4) per non-NULL tensor among d_k, d_v).
 * All-masked rows emit d_q = 0, d_edge_bias = 0, zero scatter to d_k/d_v.
 */
typedef struct AfmEdgeAttnBwdArgsV1 {
  uint32_t struct_bytes;   /* +0   Must equal sizeof(AfmEdgeAttnBwdArgsV1) (152). */
  uint32_t flags;          /* +4   Bitwise OR of AFM_EDGE_FLAG_* (attn mask). */
  uint32_t B;              /* +8   Batch size (>= 1). */
  uint32_t N_q;            /* +12  Query count (>= 1). */
  uint32_t N_k;            /* +16  Key/value count [1..INT32_MAX-1]. */
  uint32_t K;              /* +20  Neighbors per query [1..64]. */
  uint32_t H;              /* +24  Attention heads [1..32]. */
  uint32_t D;              /* +28  Head dimension [1..64]. */
  float scale;             /* +32  Logit scale (<= 0 => 1 / sqrt(D)). */
  uint32_t _pad0;          /* +36  Must be 0. */
  const void* d_out;       /* +40  [B, N_q, H, D] FP32 or BF16 (required). */
  const void* q;           /* +48  [B, N_q, H, D] FP32 or BF16 (required). */
  const void* k;           /* +56  [B, N_k, H, D] FP32 or BF16 (required). */
  const void* v;           /* +64  [B, N_k, H, D] FP32 or BF16 (required). */
  const int32_t* nbr_idx;  /* +72  [B, N_q, K] int32 (required). */
  const void* edge_bias;   /* +80  [B, N_q, K, H] FP32 or BF16 (required iff HAS_EDGE_BIAS). */
  const float* nbr_mask;   /* +88  [B, N_q, K] FP32 (required iff HAS_MASK). */
  const float* lse;        /* +96  [B, N_q, H] FP32 (optional; NULL to recompute). */
  void* d_q;               /* +104 [B, N_q, H, D] FP32 or BF16 (optional). */
  void* d_k;               /* +112 [B, N_k, H, D] FP32 or BF16 (optional). */
  void* d_v;               /* +120 [B, N_k, H, D] FP32 or BF16 (optional). */
  void* d_edge_bias;       /* +128 [B, N_q, K, H] FP32 or BF16 (optional; NULL if !HAS_EDGE_BIAS). */
  void* scratch;           /* +136 FP32 workspace (required iff BF16_IO && (d_k || d_v)). */
  uint64_t scratch_bytes;  /* +144 Bytes available in scratch. */
} AfmEdgeAttnBwdArgsV1;

/*
 * Arguments for afm_edge_message_reduce_fwd (88 bytes, align 8).
 *
 * For each (b, i, m, c) with valid neighbor m:
 *   base = src_nodes[b, nbr_idx[b,i,m], c]
 *        + (has_edge_feat ? edge_feat[b,i,m,c] : 0)
 *   g    = has_gate ? (gate_sigmoid ? sigmoid(gate[b,i,m,c]) : gate[b,i,m,c]) : 1
 *   msg  = base * g
 *
 * Reduction over valid m (all in strict FP32):
 *   SUM  : sum_m msg (0 when all masked)
 *   MEAN : sum_m msg / max(sum_m weight_m, 1.0) when valid_count > 0, else 0
 *          (weight_m = has_mask ? nbr_mask[b,i,m] : 1.0)
 *   MAX  : max_m msg (0 when all masked); ties break by lowest slot m.
 *          When argmax_idx != NULL, writes winning neighbor slot m in [0, K-1]
 *          or -1 when all masked.
 */
typedef struct AfmEdgeReduceFwdArgsV1 {
  uint32_t struct_bytes;  /* +0  Must equal sizeof(AfmEdgeReduceFwdArgsV1) (88). */
  uint32_t flags;         /* +4  Bitwise OR of AFM_EDGE_FLAG_* (reduce mask). */
  uint32_t reduce_op;     /* +8  AfmEdgeReduceOp (SUM=0, MEAN=1, MAX=2). */
  uint32_t B;             /* +12 Batch size (>= 1). */
  uint32_t N_q;           /* +16 Query count (>= 1). */
  uint32_t N_k;           /* +20 Source node count [1..INT32_MAX-1]. */
  uint32_t K;             /* +24 Neighbors per query [1..64]. */
  uint32_t C;             /* +28 Channel width [1..512]. */
  const void* src_nodes;  /* +32 [B, N_k, C] FP32 or BF16 (required). */
  const int32_t* nbr_idx; /* +40 [B, N_q, K] int32 (required). */
  const void* edge_feat;  /* +48 [B, N_q, K, C] FP32 or BF16 (required iff HAS_EDGE_FEAT). */
  const void* gate;       /* +56 [B, N_q, K, C] FP32 or BF16 (required iff HAS_GATE). */
  const float* nbr_mask;  /* +64 [B, N_q, K] FP32 (required iff HAS_MASK). */
  void* out;              /* +72 [B, N_q, C] FP32 or BF16 (required). */
  int32_t* argmax_idx;    /* +80 [B, N_q, C] int32 (optional; MAX only, else NULL). */
} AfmEdgeReduceFwdArgsV1;

/*
 * Arguments for afm_edge_message_reduce_bwd (128 bytes, align 8).
 *
 * Computes exact d_src_nodes, d_edge_feat, d_gate (any subset may be NULL).
 * For REDUCE_MAX, if argmax_idx is non-NULL it specifies the winning neighbor
 * slot m in [0, K-1] (or -1 if all masked); if NULL it is recomputed in FP32.
 * When BF16_IO is set and d_src_nodes != NULL, scratch must provide at least
 * align256(B * N_k * C * 4) bytes for FP32 atomic accumulation.
 */
typedef struct AfmEdgeReduceBwdArgsV1 {
  uint32_t struct_bytes;    /* +0   Must equal sizeof(AfmEdgeReduceBwdArgsV1) (128). */
  uint32_t flags;           /* +4   Bitwise OR of AFM_EDGE_FLAG_* (reduce mask). */
  uint32_t reduce_op;       /* +8   AfmEdgeReduceOp (SUM=0, MEAN=1, MAX=2). */
  uint32_t B;               /* +12  Batch size (>= 1). */
  uint32_t N_q;             /* +16  Query count (>= 1). */
  uint32_t N_k;             /* +20  Source node count [1..INT32_MAX-1]. */
  uint32_t K;               /* +24  Neighbors per query [1..64]. */
  uint32_t C;               /* +28  Channel width [1..512]. */
  const void* d_out;        /* +32  [B, N_q, C] FP32 or BF16 (required). */
  const void* src_nodes;    /* +40  [B, N_k, C] (required if d_gate || (MAX && !argmax_idx)). */
  const int32_t* nbr_idx;   /* +48  [B, N_q, K] int32 (required). */
  const void* edge_feat;    /* +56  [B, N_q, K, C] (required if HAS_EDGE_FEAT && (d_gate || (MAX && !argmax_idx))). */
  const void* gate;         /* +64  [B, N_q, K, C] (required iff HAS_GATE). */
  const float* nbr_mask;    /* +72  [B, N_q, K] FP32 (required iff HAS_MASK). */
  const int32_t* argmax_idx;/* +80  [B, N_q, C] int32 (optional; MAX only, else NULL). */
  void* d_src_nodes;        /* +88  [B, N_k, C] FP32 or BF16 (optional). */
  void* d_edge_feat;        /* +96  [B, N_q, K, C] FP32 or BF16 (optional; NULL if !HAS_EDGE_FEAT). */
  void* d_gate;             /* +104 [B, N_q, K, C] FP32 or BF16 (optional; NULL if !HAS_GATE). */
  void* scratch;            /* +112 FP32 workspace (required iff BF16_IO && d_src_nodes). */
  uint64_t scratch_bytes;   /* +120 Bytes available in scratch. */
} AfmEdgeReduceBwdArgsV1;

#if defined(__cplusplus)
#define AFM_EDGE_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define AFM_EDGE_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define AFM_EDGE_STATIC_ASSERT(cond, msg)
#endif

AFM_EDGE_STATIC_ASSERT(sizeof(AfmEdgeQueryArgsV1) == 40, "AfmEdgeQueryArgsV1 size");
AFM_EDGE_STATIC_ASSERT(sizeof(AfmEdgeSizesV1) == 16, "AfmEdgeSizesV1 size");
AFM_EDGE_STATIC_ASSERT(offsetof(AfmEdgeSizesV1, scratch_bytes) == 8, "AfmEdgeSizesV1.scratch_bytes offset");
AFM_EDGE_STATIC_ASSERT(sizeof(AfmEdgeKnnArgsV1) == 120, "AfmEdgeKnnArgsV1 size");
AFM_EDGE_STATIC_ASSERT(offsetof(AfmEdgeKnnArgsV1, coords_q) == 48, "AfmEdgeKnnArgsV1.coords_q offset");
AFM_EDGE_STATIC_ASSERT(offsetof(AfmEdgeKnnArgsV1, unit_vec_out) == 112, "AfmEdgeKnnArgsV1.unit_vec_out offset");
AFM_EDGE_STATIC_ASSERT(sizeof(AfmEdgeAttnFwdArgsV1) == 104, "AfmEdgeAttnFwdArgsV1 size");
AFM_EDGE_STATIC_ASSERT(offsetof(AfmEdgeAttnFwdArgsV1, q) == 40, "AfmEdgeAttnFwdArgsV1.q offset");
AFM_EDGE_STATIC_ASSERT(offsetof(AfmEdgeAttnFwdArgsV1, lse) == 96, "AfmEdgeAttnFwdArgsV1.lse offset");
AFM_EDGE_STATIC_ASSERT(sizeof(AfmEdgeAttnBwdArgsV1) == 152, "AfmEdgeAttnBwdArgsV1 size");
AFM_EDGE_STATIC_ASSERT(offsetof(AfmEdgeAttnBwdArgsV1, d_out) == 40, "AfmEdgeAttnBwdArgsV1.d_out offset");
AFM_EDGE_STATIC_ASSERT(offsetof(AfmEdgeAttnBwdArgsV1, scratch_bytes) == 144, "AfmEdgeAttnBwdArgsV1.scratch_bytes offset");
AFM_EDGE_STATIC_ASSERT(sizeof(AfmEdgeReduceFwdArgsV1) == 88, "AfmEdgeReduceFwdArgsV1 size");
AFM_EDGE_STATIC_ASSERT(offsetof(AfmEdgeReduceFwdArgsV1, src_nodes) == 32, "AfmEdgeReduceFwdArgsV1.src_nodes offset");
AFM_EDGE_STATIC_ASSERT(offsetof(AfmEdgeReduceFwdArgsV1, argmax_idx) == 80, "AfmEdgeReduceFwdArgsV1.argmax_idx offset");
AFM_EDGE_STATIC_ASSERT(sizeof(AfmEdgeReduceBwdArgsV1) == 128, "AfmEdgeReduceBwdArgsV1 size");
AFM_EDGE_STATIC_ASSERT(offsetof(AfmEdgeReduceBwdArgsV1, d_out) == 32, "AfmEdgeReduceBwdArgsV1.d_out offset");
AFM_EDGE_STATIC_ASSERT(offsetof(AfmEdgeReduceBwdArgsV1, scratch_bytes) == 120, "AfmEdgeReduceBwdArgsV1.scratch_bytes offset");

/* Returns AFM_EDGE_API_VERSION. */
AFM_EDGE_EXPORT uint32_t afm_edge_api_version(void);

/* Queries required 256B-aligned FP32 scratch bytes (0 if no scratch needed). */
AFM_EDGE_EXPORT int32_t afm_edge_query_sizes(
    const AfmEdgeQueryArgsV1* args,
    AfmEdgeSizesV1* sizes_out);

/* Primitive 1: Deterministic self/cross kNN + optional RBF and unit vectors. */
AFM_EDGE_EXPORT int32_t afm_edge_knn_build(
    const AfmEdgeKnnArgsV1* args,
    void* stream);

/* Primitive 2a: Fused sparse K-neighbor multi-head attention forward. */
AFM_EDGE_EXPORT int32_t afm_edge_attn_fwd(
    const AfmEdgeAttnFwdArgsV1* args,
    void* stream);

/* Primitive 2b: Fused sparse K-neighbor multi-head attention backward. */
AFM_EDGE_EXPORT int32_t afm_edge_attn_bwd(
    const AfmEdgeAttnBwdArgsV1* args,
    void* stream);

/* Primitive 3a: Fused neighbor gather + optional edge_feat + gate + reduce forward. */
AFM_EDGE_EXPORT int32_t afm_edge_message_reduce_fwd(
    const AfmEdgeReduceFwdArgsV1* args,
    void* stream);

/* Primitive 3b: Fused neighbor gather + optional edge_feat + gate + reduce backward. */
AFM_EDGE_EXPORT int32_t afm_edge_message_reduce_bwd(
    const AfmEdgeReduceBwdArgsV1* args,
    void* stream);

#ifdef __cplusplus
}
#endif

#endif /* AFM_SPARSE_EDGE_API_H_ */
