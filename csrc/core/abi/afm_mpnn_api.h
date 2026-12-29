/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 */
/*
 * Pure-C standalone C-ABI execution header for the native CUDA ProteinMPNN /
 * SolubleMPNN / MembraneMPNN / LigandMPNN engine (`afm_mpnn_*`).
 *
 * Architectural invariants:
 *   - Pure C11 / C++20 standalone header (ZERO Torch/JAX/CUDA includes).
 *   - Every exported function uses extern "C" and AFM_MPNN_EXPORT visibility.
 *   - Every slab tensor and workspace sub-allocation is 256-byte aligned.
 *   - Capture-safe: zero cudaMalloc/cudaFree/sync calls inside exec paths.
 *   - Supports both PRECISE_FP32 (default, exact FP32 math, transposed [in, out]
 *     linear blocks for coalesced SIMT loads) and FAST_BF16 (BF16 [out, in]
 *     linear blocks for mma.sync.m16n8k16 Tensor Core execution, FP32 norms /
 *     biases / activations / logits).
 *   - Exact 96x W1-factorized decoder layout: DecLayer.W1 is split into
 *     [W1_vi | W1_e | W1_s | W1_vj] and W1_s @ W_s is precomputed into
 *     L_s[22, 128] (row 21 == 0 sentinel for undecided tied-group members).
 */
#ifndef AFM_MPNN_API_H_
#define AFM_MPNN_API_H_

#include <stddef.h>
#include <stdint.h>

#ifndef AFM_MPNN_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define AFM_MPNN_EXPORT __attribute__((visibility("default")))
#else
#define AFM_MPNN_EXPORT
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_MPNN_API_VERSION 1u
#define AFM_MPNN_ALIGN 256u
#define AFM_MPNN_MAX_BATCH 64u
#define AFM_MPNN_MAX_L 2048u
#define AFM_MPNN_MAX_K 64u
#define AFM_MPNN_C 128u
#define AFM_MPNN_FF 512u
#define AFM_MPNN_NUM_ENC 3u
#define AFM_MPNN_NUM_DEC 3u
#define AFM_MPNN_NUM_RBF 16u
#define AFM_MPNN_POS_BINS 66u
#define AFM_MPNN_EDGE_IN 416u
#define AFM_MPNN_VOCAB 21u
#define AFM_MPNN_SENTINEL_AA 21u
#define AFM_MPNN_LS_ROWS 22u

/* Header magic bytes stored at offset 0 of every packed MPNN weight slab. */
#define AFM_MPNN_SLAB_MAGIC0 0x504D4641u /* "AFMP" little-endian */
#define AFM_MPNN_SLAB_MAGIC1 0x3130304Eu /* "N001" little-endian */

typedef enum AfmMpnnStatus {
  AFM_MPNN_OK = 0,
  AFM_MPNN_ERR_INVALID_ARG = 1,
  AFM_MPNN_ERR_UNSUPPORTED_ARCH = 2,
  AFM_MPNN_ERR_OOM = 3,
  AFM_MPNN_ERR_OVERFLOW = 4,
  AFM_MPNN_ERR_CAPTURE_UNSAFE = 5,
  AFM_MPNN_ERR_CUDA = 6,
  AFM_MPNN_ERR_UNSUPPORTED = 7
} AfmMpnnStatus;

typedef enum AfmMpnnSampleMode {
  /* dauparas/LigandMPNN: log_probs = log_softmax(logits); p21 = softmax((tot + bias_last)/temp_first); renorm [:20]. */
  AFM_MPNN_SAMPLE_MODE_LIGAND = 0,
  /* dauparas/ProteinMPNN: log_probs = log_softmax(logits); p21 = softmax(sum(w_t*logits_t/temp_t) + bias_last/temp_last - 1e8*omit). */
  AFM_MPNN_SAMPLE_MODE_PROTEIN = 1,
  /* BindCraft2/ColabDesign JAX: argmax_{c<20}(sum(w_t*(logits_t + bias_t))/temp_first + Gumbel(0,1)). */
  AFM_MPNN_SAMPLE_MODE_JAX_GUMBEL = 2
} AfmMpnnSampleMode;

/* Behavior flags for AfmMpnnConfig.flags. */
#define AFM_MPNN_FLAG_PRECISE_FP32         0ULL
#define AFM_MPNN_FLAG_SHARED_GRAPH         (1ULL << 0) /* G=1 backbone/encode broadcast across B decode samples. */
#define AFM_MPNN_FLAG_TIE_GROUPS           (1ULL << 1) /* Use CSR tied groups (group_offsets/nodes/weights). */
#define AFM_MPNN_FLAG_SIMULTANEOUS_GROUPS  (1ULL << 2) /* JAX ar_mask: rank[node]=group_id (no intra-group attention). */
#define AFM_MPNN_FLAG_EXTERNAL_NOISE       (1ULL << 3) /* Use caller external_u_or_gumbel[B,L,21] instead of Philox. */
#define AFM_MPNN_FLAG_LIGAND_MODE          (1ULL << 4) /* Metadata marker for decode-only ligand_mpnn/membrane_mpnn calls. */
#define AFM_MPNN_FLAG_RETURN_LOG_PROBS     (1ULL << 5) /* Write log_probs_out[B,L,21] when non-NULL. */
#define AFM_MPNN_FLAG_RETURN_PROBS         (1ULL << 6) /* Write probs_out[B,L,21] when non-NULL. */
#define AFM_MPNN_FLAG_FAST_BF16            (1ULL << 7) /* BF16 slab matrices & activations (TC path); default is FP32. */
#define AFM_MPNN_FLAG_VALID_MASK           0xFFULL

/* Immutable geometry & precision configuration (64 bytes, align 8). */
typedef struct AfmMpnnConfig {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmMpnnConfig) (64). */
  uint32_t version;      /* +4  Must equal AFM_MPNN_API_VERSION (1). */
  uint32_t arch_id;      /* +8  0 (host/auto) or one of {80, 86, 89, 90, 100, 120}. */
  uint32_t B;            /* +12 Decoder batch size [1..64]. */
  uint32_t L;            /* +16 Sequence length [1..2048]. */
  uint32_t K;            /* +20 Effective k_neighbors = min(k_neighbors, L) [1..64]. */
  uint32_t C;            /* +24 Node/edge/hidden width (must equal 128). */
  uint32_t num_enc;      /* +28 Encoder layers (must equal 3). */
  uint32_t num_dec;      /* +32 Decoder layers (must equal 3). */
  uint32_t num_rbf;      /* +36 RBF bins (must equal 16). */
  uint32_t vocab;        /* +40 Output alphabet size (must equal 21). */
  uint32_t sample_mode;  /* +44 AfmMpnnSampleMode (0, 1, or 2). */
  float scale;           /* +48 Message sum divisor (30.0f, finite > 0). */
  float eps;             /* +52 LayerNorm epsilon (1e-5f, finite > 0). */
  uint64_t flags;        /* +56 Bitwise OR of AFM_MPNN_FLAG_*. */
} AfmMpnnConfig;

/* 256-byte header at byte offset 0 of every packed weight slab. */
typedef struct AfmMpnnSlabHeader {
  uint32_t magic[2];   /* AFM_MPNN_SLAB_MAGIC0, AFM_MPNN_SLAB_MAGIC1 */
  uint32_t api_version;
  uint32_t is_bf16;    /* 0 = PRECISE_FP32 ([in, out] mats), 1 = FAST_BF16 ([out, in] mats). */
  uint32_t C;
  uint32_t num_enc;
  uint32_t num_dec;
  uint32_t num_rbf;
  uint32_t vocab;
  uint32_t _pad0;
  uint64_t slab_bytes;
  uint64_t _reserved[26];
} AfmMpnnSlabHeader;

/* Byte offsets for one Encoder layer inside the packed weight slab.
 * Matrix layout:
 *   - PRECISE_FP32 (is_bf16 == 0): FP32 row-major [in, out] (pre-transposed).
 *   - FAST_BF16    (is_bf16 == 1): BF16 row-major [out, in] (PyTorch native).
 * Biases and LayerNorm affine vectors are always FP32.
 */
typedef struct AfmMpnnEncLayerOffsets {
  uint64_t w1_self_w;   /* [128, 128] mat */
  uint64_t w1_edge_w;   /* [128, 128] mat */
  uint64_t w1_nbr_w;    /* [128, 128] mat */
  uint64_t b1;          /* [128] f32 */
  uint64_t w2_w;        /* [128, 128] mat */
  uint64_t b2;          /* [128] f32 */
  uint64_t w3_w;        /* [128, 128] mat */
  uint64_t b3;          /* [128] f32 */
  uint64_t norm1_w;     /* [128] f32 */
  uint64_t norm1_b;     /* [128] f32 */
  uint64_t dense_in_w;  /* [128, 512] FP32 or [512, 128] BF16 */
  uint64_t dense_in_b;  /* [512] f32 */
  uint64_t dense_out_w; /* [512, 128] FP32 or [128, 512] BF16 */
  uint64_t dense_out_b; /* [128] f32 */
  uint64_t norm2_w;     /* [128] f32 */
  uint64_t norm2_b;     /* [128] f32 */
  uint64_t w11_self_w;  /* [128, 128] mat */
  uint64_t w11_edge_w;  /* [128, 128] mat */
  uint64_t w11_nbr_w;   /* [128, 128] mat */
  uint64_t b11;         /* [128] f32 */
  uint64_t w12_w;       /* [128, 128] mat */
  uint64_t b12;         /* [128] f32 */
  uint64_t w13_w;       /* [128, 128] mat */
  uint64_t b13;         /* [128] f32 */
  uint64_t norm3_w;     /* [128] f32 */
  uint64_t norm3_b;     /* [128] f32 */
} AfmMpnnEncLayerOffsets;

/* Byte offsets for one W1-factorized Decoder layer inside the packed weight slab.
 * Note: W1_s is folded into L_s[22, 128] = [W1_s @ W_s[0..20]; zeros(128)].
 * L_s is always stored row-major [22, 128] (FP32 in PRECISE_FP32, BF16 in FAST_BF16).
 */
typedef struct AfmMpnnDecLayerOffsets {
  uint64_t w1_vi_w;     /* [128, 128] mat */
  uint64_t w1_e_w;      /* [128, 128] mat */
  uint64_t w1_vj_w;     /* [128, 128] mat */
  uint64_t b1;          /* [128] f32 */
  uint64_t l_s;         /* [22, 128] mat-dtype LUT (row 21 == 0 sentinel) */
  uint64_t w2_w;        /* [128, 128] mat */
  uint64_t b2;          /* [128] f32 */
  uint64_t w3_w;        /* [128, 128] mat */
  uint64_t b3;          /* [128] f32 */
  uint64_t norm1_w;     /* [128] f32 */
  uint64_t norm1_b;     /* [128] f32 */
  uint64_t dense_in_w;  /* [128, 512] FP32 or [512, 128] BF16 */
  uint64_t dense_in_b;  /* [512] f32 */
  uint64_t dense_out_w; /* [512, 128] FP32 or [128, 512] BF16 */
  uint64_t dense_out_b; /* [128] f32 */
  uint64_t norm2_w;     /* [128] f32 */
  uint64_t norm2_b;     /* [128] f32 */
} AfmMpnnDecLayerOffsets;

/* Complete 256B-aligned slab offset table returned by afm_mpnn_slab_offsets(). */
typedef struct AfmMpnnSlabOffsets {
  uint32_t struct_bytes; /* Must equal sizeof(AfmMpnnSlabOffsets). */
  uint32_t is_bf16;
  uint64_t slab_bytes;
  uint64_t pos_lut;        /* [66, 16] f32: W_pos[:, bin] + b_pos */
  uint64_t edge_embed_w;   /* [416, 128] FP32 or [128, 416] BF16 */
  uint64_t norm_edges_w;   /* [128] f32 */
  uint64_t norm_edges_b;   /* [128] f32 */
  uint64_t w_e_w;          /* [128, 128] mat */
  uint64_t w_e_b;          /* [128] f32 */
  uint64_t w_s;            /* [21, 128] f32 (always FP32) */
  AfmMpnnEncLayerOffsets enc[AFM_MPNN_NUM_ENC];
  AfmMpnnDecLayerOffsets dec[AFM_MPNN_NUM_DEC];
  uint64_t w_out_w;        /* [128, 21] FP32 or [21, 128] BF16 */
  uint64_t w_out_b;        /* [21] f32 */
} AfmMpnnSlabOffsets;

#if defined(__cplusplus)
static_assert(sizeof(AfmMpnnConfig) == 64, "AfmMpnnConfig must be 64 bytes");
static_assert(offsetof(AfmMpnnConfig, B) == 12, "AfmMpnnConfig.B offset");
static_assert(offsetof(AfmMpnnConfig, flags) == 56, "AfmMpnnConfig.flags offset");
static_assert(sizeof(AfmMpnnSlabHeader) == 256, "AfmMpnnSlabHeader must be 256 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(AfmMpnnConfig) == 64, "AfmMpnnConfig must be 64 bytes");
_Static_assert(offsetof(AfmMpnnConfig, B) == 12, "AfmMpnnConfig.B offset");
_Static_assert(offsetof(AfmMpnnConfig, flags) == 56, "AfmMpnnConfig.flags offset");
_Static_assert(sizeof(AfmMpnnSlabHeader) == 256, "AfmMpnnSlabHeader must be 256 bytes");
#endif

/* Returns AFM_MPNN_API_VERSION. */
AFM_MPNN_EXPORT uint32_t afm_mpnn_api_version(void);

/* Validates config geometry, bounds, and flags; returns AFM_MPNN_OK or error. */
AFM_MPNN_EXPORT int32_t afm_mpnn_validate_config(const AfmMpnnConfig* cfg);

/* Computes exact 256B-aligned slab offset table for host/device packers. */
AFM_MPNN_EXPORT int32_t afm_mpnn_slab_offsets(
    const AfmMpnnConfig* cfg,
    AfmMpnnSlabOffsets* offsets_out);

/* Queries required 256B-aligned weight-slab bytes and workspace bytes. */
AFM_MPNN_EXPORT int32_t afm_mpnn_query_sizes(
    const AfmMpnnConfig* cfg,
    uint64_t* slab_bytes_out,
    uint64_t* ws_bytes_out);

/*
 * Stage 1+2: On-device ProteinFeatures (virtual Cb, deterministic Ca kNN,
 * O(LK) 25-pair RBFs, direct pos_lut[66,16] gather, edge_embedding + norm + W_e)
 * followed by 3x EncLayer with split W1/W11 factorization.
 *
 * Tensor shapes (G = 1 if AFM_MPNN_FLAG_SHARED_GRAPH else B):
 *   X_backbone   : [G, L, 4, 3] float32 (N=0, CA=1, C=2, O=3)
 *   mask         : [G, L] float32 (0.0 or 1.0)
 *   residue_idx  : [G, L] int32
 *   chain_labels : [G, L] int32
 *   h_V_out      : [G, L, C] float32 (PRECISE_FP32) or bfloat16 (FAST_BF16)
 *   h_E_out      : [G, L, K, C] float32 (PRECISE_FP32) or bfloat16 (FAST_BF16)
 *   E_idx_out    : [G, L, K] int32
 *   ws           : >= ws_bytes from afm_mpnn_query_sizes (256B aligned)
 */
AFM_MPNN_EXPORT int32_t afm_mpnn_encode_fwd(
    void* stream,
    const AfmMpnnConfig* cfg,
    const void* slab,
    const float* X_backbone,
    const float* mask,
    const int32_t* residue_idx,
    const int32_t* chain_labels,
    void* h_V_out,
    void* h_E_out,
    int32_t* E_idx_out,
    void* ws);

/*
 * Stage 3: 96x W1-factorized persistent 3x DecLayer autoregressive sampler.
 * Works directly on encoder outputs from afm_mpnn_encode_fwd OR upstream
 * LigandMPNN / MembraneMPNN encode().
 *
 * Tensor shapes (G = 1 if AFM_MPNN_FLAG_SHARED_GRAPH else B):
 *   h_V_enc             : [G, L, C] f32/bf16 matching slab precision
 *   h_E_enc             : [G, L, K, C] f32/bf16 matching slab precision
 *   E_idx               : [G, L, K] int32
 *   mask                : [G, L] float32
 *   chain_mask          : [B, L] float32 (0.0=fixed, 1.0=design)
 *   S_true              : [B, L] int32
 *   decoding_order      : [B, L] int32 (nullable iff TIE_GROUPS is set)
 *   bias_per_res        : [B, L, 21] float32 (nullable => zeros)
 *   temperature_per_res : [B, L] float32 (nullable => 1.0f)
 *   omit_mask           : [B, L, 21] uint8 (nullable => none; 1=omit, 0=allow)
 *   num_groups          : ignored unless TIE_GROUPS is set; must satisfy 1 <= num_groups <= L
 *   group_offsets       : [num_groups + 1] int32 CSR (nullable unless TIE_GROUPS)
 *   group_nodes         : [L] int32 flattened decoding order (nullable unless TIE_GROUPS)
 *   group_weights       : [L] float32 aligned to group_nodes (nullable => 1.0f)
 *   external_u_or_gumbel: [B, L, 21] float32 (required iff EXTERNAL_NOISE is set)
 *   seed, rng_offset    : Philox4x32-10 key/offset (used when EXTERNAL_NOISE is clear)
 *   S_out               : [B, L] int32 (required)
 *   probs_out           : [B, L, 21] float32 (nullable; written iff RETURN_PROBS)
 *   log_probs_out       : [B, L, 21] float32 (nullable; written iff RETURN_LOG_PROBS)
 *   ws                  : >= ws_bytes from afm_mpnn_query_sizes (256B aligned)
 */
AFM_MPNN_EXPORT int32_t afm_mpnn_decode_sample_fwd(
    void* stream,
    const AfmMpnnConfig* cfg,
    const void* slab,
    const void* h_V_enc,
    const void* h_E_enc,
    const int32_t* E_idx,
    const float* mask,
    const float* chain_mask,
    const int32_t* S_true,
    const int32_t* decoding_order,
    const float* bias_per_res,
    const float* temperature_per_res,
    const uint8_t* omit_mask,
    uint32_t num_groups,
    const int32_t* group_offsets,
    const int32_t* group_nodes,
    const float* group_weights,
    const float* external_u_or_gumbel,
    uint64_t seed,
    uint64_t rng_offset,
    int32_t* S_out,
    float* probs_out,
    float* log_probs_out,
    void* ws);

/* Single-call fused encode + decode sampler (zero intermediate PyTorch overhead). */
AFM_MPNN_EXPORT int32_t afm_mpnn_sample_fwd(
    void* stream,
    const AfmMpnnConfig* cfg,
    const void* slab,
    const float* X_backbone,
    const float* mask,
    const int32_t* residue_idx,
    const int32_t* chain_labels,
    const float* chain_mask,
    const int32_t* S_true,
    const int32_t* decoding_order,
    const float* bias_per_res,
    const float* temperature_per_res,
    const uint8_t* omit_mask,
    uint32_t num_groups,
    const int32_t* group_offsets,
    const int32_t* group_nodes,
    const float* group_weights,
    const float* external_u_or_gumbel,
    uint64_t seed,
    uint64_t rng_offset,
    int32_t* S_out,
    float* probs_out,
    float* log_probs_out,
    void* ws);

#ifdef __cplusplus
}
#endif

#endif /* AFM_MPNN_API_H_ */
