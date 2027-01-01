/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Pure-C standalone C-ABI execution header for ESMC-300M / ESMC-600M / ESMC-6B
 * (and arbitrary d_model % 64 == 0, head_dim == 64) fused Transformer engines.
 *
 * Architectural invariants:
 *   - Pure C99 / C11 / C++20 standalone header (ZERO XLA/JAX/Torch/CUDA includes).
 *   - All raw linear weights use PyTorch [out_features, in_features] row-major layout.
 *   - Every struct begins with explicit uint32_t struct_bytes and satisfies LP64
 *     size/alignment/offset static assertions.
 *   - Capture-safe (CMDBUF=1): zero cudaMalloc/cudaFree/sync/env reads in exec paths.
 *   - Exact ESMC math contract:
 *       * residue_scaling_factor_f32 = sqrt(n_layers / 36.0)
 *       * GPT-NeoX non-interleaved RoPE computed in FP32 (rope_base_f32 = 10000.0)
 *       * Full-dim (d_model-wide) bias-free QK-LayerNorm with gamma[d_model]
 *       * Multi-chain sequence_id[B, L] equality mask (id >= 0; -1 is PAD)
 *       * FP32 residual stream, LayerNorm, QK-LN, RoPE, and online softmax
 *       * Frozen-weight input cotangent backward (dx_in only; zero dW GEMMs)
 */
#ifndef AFM_ESMC_API_H_
#define AFM_ESMC_API_H_

#include <stddef.h>
#include <stdint.h>

#ifndef AFM_ESMC_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define AFM_ESMC_EXPORT __attribute__((visibility("default")))
#else
#define AFM_ESMC_EXPORT
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_ESMC_API_VERSION 1u
#define AFM_ESMC_ALIGN 256u
#define AFM_ESMC_HEAD_DIM 64u
#define AFM_ESMC_MAX_LAYERS 128u
#define AFM_ESMC_MAX_BATCH 256u
#define AFM_ESMC_MAX_L 8192u
#define AFM_ESMC_MAX_ROPE_SEQLEN_OFFSET (1u << 23)
#define AFM_ESMC_CUBLAS_WS_BYTES (32ULL << 20)

/* Canonical ESMC & ESM2 model presets (d_model, n_heads, head_dim=64, n_layers, ff_hidden). */
#define AFM_ESMC_300M_D_MODEL 960u
#define AFM_ESMC_300M_N_HEADS 15u
#define AFM_ESMC_300M_N_LAYERS 30u
#define AFM_ESMC_300M_FF_HIDDEN 2560u

#define AFM_ESMC_600M_D_MODEL 1152u
#define AFM_ESMC_600M_N_HEADS 18u
#define AFM_ESMC_600M_N_LAYERS 36u
#define AFM_ESMC_600M_FF_HIDDEN 3072u

#define AFM_ESMC_6B_D_MODEL 2560u
#define AFM_ESMC_6B_N_HEADS 40u
#define AFM_ESMC_6B_N_LAYERS 80u
#define AFM_ESMC_6B_FF_HIDDEN 6912u

#define AFM_ESM2_650M_D_MODEL 1280u
#define AFM_ESM2_650M_N_HEADS 20u
#define AFM_ESM2_650M_N_LAYERS 33u
#define AFM_ESM2_650M_FF_HIDDEN 5120u

#define AFM_ESM2_3B_D_MODEL 2560u
#define AFM_ESM2_3B_N_HEADS 40u
#define AFM_ESM2_3B_N_LAYERS 36u
#define AFM_ESM2_3B_FF_HIDDEN 10240u

/* Default auto-resident tape VRAM budget when AFM_ESMC_FLAG_TAPE_AUTO is set
 * and cfg.reserved[0] (vram_budget_bytes) == 0 (3 GiB). */
#define AFM_ESMC_DEFAULT_TAPE_BUDGET_BYTES (3ULL << 30)

/* Return codes (numerically identical to Tc2Status / AfmPfStatus). */
typedef enum AfmEsmcStatus {
  AFM_ESMC_OK = 0,
  AFM_ESMC_ERR_INVALID_ARG = 1,
  AFM_ESMC_ERR_UNSUPPORTED_ARCH = 2,
  AFM_ESMC_ERR_OOM = 3,
  AFM_ESMC_ERR_OVERFLOW = 4,
  AFM_ESMC_ERR_CAPTURE_UNSAFE = 5,
  AFM_ESMC_ERR_CUDA = 6
} AfmEsmcStatus;

/* Multi-chain sequence_id[B, L] or key-only padding mask element type.
 * I32/I64: symmetric packed-chain equality mask (tokens attend iff id[i]==id[j] && id[i]>=0).
 * KEY_MASK_U8: key-only byte mask (0=masked key, !=0=valid key; all queries stay active). */
typedef enum AfmEsmcSeqIdKind {
  AFM_ESMC_SEQID_NONE = 0,       /* sequence_id == NULL: full unmasked self-attention. */
  AFM_ESMC_SEQID_I32 = 1,        /* int32_t[B, L]; -1 is PAD. */
  AFM_ESMC_SEQID_I64 = 2,        /* int64_t[B, L]; -1 is PAD. */
  AFM_ESMC_SEQID_KEY_MASK_U8 = 3 /* uint8_t[B, L]; 0=masked key, !=0=valid key (query unmasked). */
} AfmEsmcSeqIdKind;

/* Capability bitmask returned by afm_esmc_capabilities_v2(). */
#define AFM_ESMC_CAP_KEY_MASK_U8 (1ULL << 0)
#define AFM_ESMC_CAP_ROPE_SEQLEN_OFFSET (1ULL << 1)

/* Weight storage / GEMM precision policy. */
typedef enum AfmEsmcFp8Mode {
  AFM_ESMC_FP8_OFF = 0,         /* Exact BF16 weights + FP32 residual/LN/QK-LN/RoPE/softmax. */
  AFM_ESMC_FP8_WEIGHT_E4M3 = 1, /* Native row-wise E4M3 weights + dynamic per-row E4M3 acts via cublasLt (sm_89/90a/100a/120a); BF16 fallback on sm_80/86. */
  AFM_ESMC_FP8_MXFP8_BLK32 = 2  /* Opt-in block-32 E4M3+UE8M0 MXFP8 on sm_120a (row-wise E4M3 fallback on sm_89/90a/100a or ff%32!=0; BF16 on sm_80/86). */
} AfmEsmcFp8Mode;

/* Backward tape tier policy (resolved tier reported in AfmEsmcSizes.reserved[0]). */
typedef enum AfmEsmcTapeTier {
  AFM_ESMC_TAPE_T0_COMPACT = 0,  /* x_in FP32 + lse FP32 (recomputes attn & FFN in bwd; ~403 MiB on ESMC-6B B=4 L=127). */
  AFM_ESMC_TAPE_T1_RESIDENT = 1  /* BF16 (x_in, x_mid, qkv, o_bhl, ffn_ab) + FP32 LSE (skips all 4 fwd recompute ops in bwd). */
} AfmEsmcTapeTier;

/* Orthogonal behavior flags for AfmEsmcConfig.op_flags (0 preserves exact legacy defaults). */
#define AFM_ESMC_FLAG_TAPE_RESIDENT      (1ULL << 2) /* Force T1_RESIDENT throughput tape (zero fwd recompute GEMMs/attn in bwd). */
#define AFM_ESMC_FLAG_TAPE_AUTO          (1ULL << 3) /* Select T1_RESIDENT iff it fits cfg.reserved[0] (default 3 GiB), else T0_COMPACT. */
#define AFM_ESMC_FLAG_ACT_GELU           (1ULL << 4) /* FFN uses exact FP32 GELU on single [ff_hidden, d_model] w_12 (e.g. ESM2-3B) instead of SwiGLU. */
#define AFM_ESMC_FLAG_LN_BIAS            (1ULL << 5) /* Enable attn_ln_b & ffn_ln_b even if attn_ln_has_bias/ffn_ln_has_bias bytes are 0. */
#define AFM_ESMC_FLAG_FP8_BF16_ENDPOINTS (1ULL << 6) /* Optional FP8 guard: keep layer 0 and layer n_layers-1 weights/GEMMs in BF16. */
#define AFM_ESMC_FLAG_NO_QK_LN           (1ULL << 7) /* Skip full-dim QK-LayerNorm; Q/K go straight to RoPE (e.g. ESM2-3B / ESM2-650M). */
#define AFM_ESMC_FLAG_PROJ_BIAS          (1ULL << 8) /* Allocate/apply optional FP32 linear biases (b_qkv, b_o, b_up, b_down) via afm_esmc_pack_slab_v2. */
#define AFM_ESMC_FLAG_GELU_EXACT         AFM_ESMC_FLAG_ACT_GELU /* Explicit alias: exact FP32 erf GELU matching HF EsmIntermediate. */
#define AFM_ESMC_FLAG_ALL_KNOWN                                           \
  (AFM_ESMC_FLAG_TAPE_RESIDENT | AFM_ESMC_FLAG_TAPE_AUTO |                \
   AFM_ESMC_FLAG_ACT_GELU | AFM_ESMC_FLAG_LN_BIAS |                       \
   AFM_ESMC_FLAG_FP8_BF16_ENDPOINTS | AFM_ESMC_FLAG_NO_QK_LN |            \
   AFM_ESMC_FLAG_PROJ_BIAS)

/* Immutable ESMC stack geometry & mathematical contract configuration (96 bytes, align 8). */
typedef struct AfmEsmcConfig {
  uint32_t struct_bytes;             /* +0  Must equal sizeof(AfmEsmcConfig) (96). */
  uint32_t arch_id;                  /* +4  One of {80, 86, 89, 90, 100, 120}. */
  uint32_t n_layers;                 /* +8  [1..128] (30, 36, 80 for 300M/600M/6B). */
  uint32_t d_model;                  /* +12 >= 64, d_model % 64 == 0 (960, 1152, 2560). */
  uint32_t n_heads;                  /* +16 n_heads * head_dim == d_model (15, 18, 40). */
  uint32_t head_dim;                 /* +20 Must equal AFM_ESMC_HEAD_DIM (64). */
  uint32_t ff_hidden;                /* +24 > 0, ff_hidden % 16 == 0 (2560, 3072, 6912). */
  uint32_t batch_size;               /* +28 [1..256]. */
  uint32_t seq_len;                  /* +32 [1..8192]. */
  uint8_t fp8_weight_mode;           /* +36 AfmEsmcFp8Mode (0, 1, or 2). */
  uint8_t seq_id_kind;               /* +37 AfmEsmcSeqIdKind (0, 1, 2, or 3). */
  uint8_t collect_all_hidden;        /* +38 1 writes [n_layers+1, B, L, d_model]. */
  uint8_t save_for_bwd;              /* +39 1 populates compact/resident tape for afm_esmc_bwd. */
  float residue_scaling_factor_f32;  /* +40 sqrtf(n_layers / 36.0f), finite > 0. */
  float rope_base_f32;               /* +44 10000.0f, finite > 0. */
  float ln_eps_f32;                  /* +48 1e-5f, finite > 0. */
  uint8_t attn_ln_has_bias;          /* +52 1 if layernorm_qkv[0] has beta[d_model]. */
  uint8_t ffn_ln_has_bias;           /* +53 1 if ffn[0] has beta[d_model]. */
  uint8_t x_in_is_fp32;              /* +54 0=BF16, 1=FP32 input residual stream. */
  uint8_t x_out_is_fp32;             /* +55 0=BF16, 1=FP32 output/all_hidden stream. */
  uint64_t op_flags;                 /* +56 Orthogonal AFM_ESMC_FLAG_* bits (default 0). */
  uint64_t reserved[4];              /* +64 reserved[0]=vram_budget_bytes (only if TAPE_AUTO), [1]=optional uint32_t rope_seqlen_offset (0 default; <= AFM_ESMC_MAX_ROPE_SEQLEN_OFFSET), [2..3] must be 0. */
} AfmEsmcConfig;

/* Deterministic 256B-aligned allocation sizing result (88 bytes, align 8). */
typedef struct AfmEsmcSizes {
  uint32_t struct_bytes;       /* +0  Must equal sizeof(AfmEsmcSizes) (88). */
  int32_t status;              /* +4  AfmEsmcStatus. */
  uint64_t slab_bytes;         /* +8  Total packed weight slab bytes (256B aligned). */
  uint64_t block_stride_bytes; /* +16 Stride per interior layer inside slab (256B aligned). */
  uint64_t fwd_scratch_bytes;  /* +24 Forward transient scratch bytes (256B aligned). */
  uint64_t bwd_tape_bytes;     /* +32 Backward tape bytes (T0 compact or T1 resident). */
  uint64_t bwd_scratch_bytes;  /* +40 Backward transient scratch bytes (256B aligned). */
  uint64_t cublas_ws_bytes;    /* +48 Required cuBLAS/cuBLASLt workspace bytes (32 MiB). */
  uint64_t all_hidden_bytes;   /* +56 Bytes for all_hidden_out iff collect_all_hidden==1. */
  uint64_t reserved[3];        /* +64 reserved[0]=resolved AfmEsmcTapeTier; [1..2]=0. */
} AfmEsmcSizes;

/* Raw device pointers for one ESMC Transformer layer (BF16 matrices [out, in], FP32 norms). */
typedef struct AfmEsmcLayerRaw {
  const float* attn_ln_w; /* +0  [d_model] FP32 (required). */
  const float* attn_ln_b; /* +8  [d_model] FP32 (nullable iff !attn_ln_has_bias). */
  const void* w_qkv;      /* +16 [3*d_model, d_model] BF16 (required). */
  const float* q_ln_w;    /* +24 [d_model] FP32 full-dim bias-free Q-LN gamma (required). */
  const float* k_ln_w;    /* +32 [d_model] FP32 full-dim bias-free K-LN gamma (required). */
  const void* w_o;        /* +40 [d_model, d_model] BF16 (required). */
  const float* ffn_ln_w;  /* +48 [d_model] FP32 (required). */
  const float* ffn_ln_b;  /* +56 [d_model] FP32 (nullable iff !ffn_ln_has_bias). */
  const void* w_12;       /* +64 [2*ff_hidden, d_model] BF16 (SwiGLU [a;b]) or [ff_hidden, d_model] (AFM_ESMC_FLAG_ACT_GELU). */
  const void* w_3;        /* +72 [d_model, ff_hidden] BF16 (required). */
} AfmEsmcLayerRaw;

/* Arguments for afm_esmc_pack_slab (packs [layer_start, layer_start + layer_count)). */
typedef struct AfmEsmcPackSlabArgs {
  uint32_t struct_bytes;         /* +0   Must equal sizeof(AfmEsmcPackSlabArgs) (168). */
  uint32_t _pad0;                /* +4   Must be 0. */
  AfmEsmcConfig cfg;             /* +8   (96B). */
  const AfmEsmcLayerRaw* layers; /* +104 Host array of layer_count descriptors. */
  uint32_t layer_start;          /* +112 First layer index [0..n_layers-1]. */
  uint32_t layer_count;          /* +116 Number of layers to pack (>=1). */
  void* out_slab;                /* +120 256B-aligned device slab buffer. */
  uint64_t out_slab_bytes;       /* +128 >= AfmEsmcSizes.slab_bytes. */
  uint64_t reserved[4];          /* +136 Must be zero. */
} AfmEsmcPackSlabArgs;

/* Extended per-layer device pointers supporting real ESM2 (NO_QK_LN + linear biases).
 * First 80 bytes are layout-identical to AfmEsmcLayerRaw.
 * When AFM_ESMC_FLAG_NO_QK_LN is set, q_ln_w and k_ln_w may be NULL.
 * When AFM_ESMC_FLAG_PROJ_BIAS is set, each optional FP32 bias pointer is nullable
 * individually (NULL packs an exact zero bias for that projection).
 */
typedef struct AfmEsmcLayerRawV2 {
  const float* attn_ln_w; /* +0   [d_model] FP32 (required). */
  const float* attn_ln_b; /* +8   [d_model] FP32 (nullable iff !eff_attn_ln_has_bias). */
  const void* w_qkv;      /* +16  [3*d_model, d_model] BF16 (required). */
  const float* q_ln_w;    /* +24  [d_model] FP32 (nullable iff AFM_ESMC_FLAG_NO_QK_LN). */
  const float* k_ln_w;    /* +32  [d_model] FP32 (nullable iff AFM_ESMC_FLAG_NO_QK_LN). */
  const void* w_o;        /* +40  [d_model, d_model] BF16 (required). */
  const float* ffn_ln_w;  /* +48  [d_model] FP32 (required). */
  const float* ffn_ln_b;  /* +56  [d_model] FP32 (nullable iff !eff_ffn_ln_has_bias). */
  const void* w_12;       /* +64  [ff_in, d_model] BF16 (ff_in = ff_hidden for GELU, 2*ff_hidden for SwiGLU). */
  const void* w_3;        /* +72  [d_model, ff_hidden] BF16 (required). */
  const float* b_qkv;     /* +80  [3*d_model] FP32 [q_b, k_b, v_b] (optional; requires PROJ_BIAS). */
  const float* b_o;       /* +88  [d_model] FP32 (optional; requires PROJ_BIAS). */
  const float* b_up;      /* +96  [ff_in] FP32 (optional; requires PROJ_BIAS). */
  const float* b_down;    /* +104 [d_model] FP32 (optional; requires PROJ_BIAS). */
} AfmEsmcLayerRawV2;

/* Arguments for afm_esmc_pack_slab_v2 (packs [layer_start, layer_start + layer_count)). */
typedef struct AfmEsmcPackSlabV2Args {
  uint32_t struct_bytes;           /* +0   Must equal sizeof(AfmEsmcPackSlabV2Args) (168). */
  uint32_t _pad0;                  /* +4   Must be 0. */
  AfmEsmcConfig cfg;               /* +8   (96B). */
  const AfmEsmcLayerRawV2* layers; /* +104 Host array of layer_count descriptors. */
  uint32_t layer_start;            /* +112 First layer index [0..n_layers-1]. */
  uint32_t layer_count;            /* +116 Number of layers to pack (>=1). */
  void* out_slab;                  /* +120 256B-aligned device slab buffer. */
  uint64_t out_slab_bytes;         /* +128 >= AfmEsmcSizes.slab_bytes. */
  uint64_t reserved[4];            /* +136 Must be zero. */
} AfmEsmcPackSlabV2Args;

/* Arguments for afm_esmc_fwd (208 bytes, align 8). */
typedef struct AfmEsmcFwdArgs {
  uint32_t struct_bytes;   /* +0   Must equal sizeof(AfmEsmcFwdArgs) (208). */
  uint32_t _pad0;          /* +4   Must be 0. */
  AfmEsmcConfig cfg;       /* +8   (96B). */
  const void* x_in;        /* +104 [B, L, d_model] BF16 or FP32 per cfg.x_in_is_fp32. */
  const void* sequence_id; /* +112 [B, L] int32/int64/uint8 key mask (NULL iff SEQID_NONE). */
  void* x_out;             /* +120 [B, L, d_model] BF16 or FP32 per cfg.x_out_is_fp32. */
  void* all_hidden_out;    /* +128 [n_layers+1, B, L, d_model] (NULL iff !collect_all_hidden). */
  const void* slab;        /* +136 256B-aligned packed weight slab. */
  uint64_t slab_bytes;     /* +144 >= AfmEsmcSizes.slab_bytes. */
  void* tape_out;          /* +152 256B-aligned tape buffer (NULL iff !save_for_bwd). */
  uint64_t tape_bytes;     /* +160 >= AfmEsmcSizes.bwd_tape_bytes when save_for_bwd==1. */
  void* scratch;           /* +168 256B-aligned transient scratch buffer. */
  uint64_t scratch_bytes;  /* +176 >= AfmEsmcSizes.fwd_scratch_bytes. */
  void* cublas_ws;         /* +184 256B-aligned cuBLAS workspace. */
  uint64_t cublas_ws_bytes;/* +192 >= AFM_ESMC_CUBLAS_WS_BYTES. */
  uint32_t flags;          /* +200 Reserved (must be 0). */
  uint32_t _pad1;          /* +204 Must be 0. */
} AfmEsmcFwdArgs;

/* Arguments for afm_esmc_bwd: frozen-weight input cotangent dx_in ONLY (200 bytes, align 8). */
typedef struct AfmEsmcBwdArgs {
  uint32_t struct_bytes;   /* +0   Must equal sizeof(AfmEsmcBwdArgs) (200). */
  uint32_t _pad0;          /* +4   Must be 0. */
  AfmEsmcConfig cfg;       /* +8   (96B). */
  const void* dx_out;      /* +104 [B, L, d_model] BF16 or FP32 per cfg.x_out_is_fp32. */
  const void* sequence_id; /* +112 [B, L] int32/int64/uint8 key mask (NULL iff SEQID_NONE). */
  void* dx_in;             /* +120 [B, L, d_model] BF16 or FP32 per cfg.x_in_is_fp32. */
  const void* slab;        /* +128 256B-aligned packed weight slab. */
  uint64_t slab_bytes;     /* +136 >= AfmEsmcSizes.slab_bytes. */
  const void* tape_in;     /* +144 256B-aligned saved forward boundary tape. */
  uint64_t tape_bytes;     /* +152 >= AfmEsmcSizes.bwd_tape_bytes. */
  void* scratch;           /* +160 256B-aligned transient scratch buffer. */
  uint64_t scratch_bytes;  /* +168 >= AfmEsmcSizes.bwd_scratch_bytes. */
  void* cublas_ws;         /* +176 256B-aligned cuBLAS workspace. */
  uint64_t cublas_ws_bytes;/* +184 >= AFM_ESMC_CUBLAS_WS_BYTES. */
  uint32_t flags;          /* +192 Reserved (must be 0). */
  uint32_t _pad1;          /* +196 Must be 0. */
} AfmEsmcBwdArgs;

/* These helpers have no callers when the header is checked as a standalone C file. */
#if defined(__GNUC__) || defined(__clang__)
#define AFM_ESMC_INLINE static inline __attribute__((__unused__))
#else
#define AFM_ESMC_INLINE static inline
#endif

/* Inline helpers for optional TAPE_AUTO VRAM budget (stored in cfg.reserved[0]). */
AFM_ESMC_INLINE void afm_esmc_set_vram_budget_bytes(AfmEsmcConfig* cfg, uint64_t budget_bytes) {
  if (cfg) {
    cfg->reserved[0] = budget_bytes;
  }
}

AFM_ESMC_INLINE uint64_t afm_esmc_get_vram_budget_bytes(const AfmEsmcConfig* cfg) {
  return cfg ? cfg->reserved[0] : 0ULL;
}

/* Inline helpers for optional RoPE position offset (stored in cfg.reserved[1]). */
AFM_ESMC_INLINE void afm_esmc_set_rope_seqlen_offset(AfmEsmcConfig* cfg, uint32_t offset) {
  if (cfg) {
    cfg->reserved[1] = (uint64_t)offset;
  }
}

AFM_ESMC_INLINE uint32_t afm_esmc_get_rope_seqlen_offset(const AfmEsmcConfig* cfg) {
  return cfg ? (uint32_t)cfg->reserved[1] : 0u;
}

#undef AFM_ESMC_INLINE

/* Exported C-ABI entrypoints. */
AFM_ESMC_EXPORT uint32_t afm_esmc_api_version(void);
AFM_ESMC_EXPORT uint64_t afm_esmc_capabilities_v2(void);
AFM_ESMC_EXPORT int32_t afm_esmc_query_sizes(const AfmEsmcConfig* cfg, AfmEsmcSizes* out_sizes);
AFM_ESMC_EXPORT int32_t afm_esmc_pack_slab(const AfmEsmcPackSlabArgs* args, void* stream);
AFM_ESMC_EXPORT int32_t afm_esmc_pack_slab_v2(const AfmEsmcPackSlabV2Args* args, void* stream);
AFM_ESMC_EXPORT int32_t afm_esmc_fwd(const AfmEsmcFwdArgs* args, void* stream);
AFM_ESMC_EXPORT int32_t afm_esmc_fwd_combine(
    const AfmEsmcFwdArgs* args,
    const float* combine_weights,
    void* combine_out,
    uint8_t combine_out_is_fp32,
    void* stream);
AFM_ESMC_EXPORT int32_t afm_esmc_bwd(const AfmEsmcBwdArgs* args, void* stream);

/* LP64 layout invariants (compatible with C99 / C11 / C++20). */
#if defined(__LP64__) || defined(_LP64)
#ifdef __cplusplus
#define AFM_ESMC_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#define AFM_ESMC_ALIGNOF(T) alignof(T)
#else
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_ESMC_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#define AFM_ESMC_ALIGNOF(T) _Alignof(T)
#else
#define AFM_ESMC_CAT_IMPL(a, b) a##b
#define AFM_ESMC_CAT(a, b) AFM_ESMC_CAT_IMPL(a, b)
#define AFM_ESMC_STATIC_ASSERT(cond, msg) \
  typedef char AFM_ESMC_CAT(afm_esmc_static_assert_, __LINE__)[(cond) ? 1 : -1]
#define AFM_ESMC_ALIGNOF(T) __alignof__(T)
#endif
#endif

AFM_ESMC_STATIC_ASSERT(sizeof(AfmEsmcConfig) == 96, "AfmEsmcConfig size mismatch");
AFM_ESMC_STATIC_ASSERT(AFM_ESMC_ALIGNOF(AfmEsmcConfig) == 8, "AfmEsmcConfig align mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcConfig, residue_scaling_factor_f32) == 40,
                       "AfmEsmcConfig.residue_scaling_factor_f32 offset mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcConfig, op_flags) == 56,
                       "AfmEsmcConfig.op_flags offset mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcConfig, reserved) == 64,
                       "AfmEsmcConfig.reserved offset mismatch");

AFM_ESMC_STATIC_ASSERT(sizeof(AfmEsmcSizes) == 88, "AfmEsmcSizes size mismatch");
AFM_ESMC_STATIC_ASSERT(AFM_ESMC_ALIGNOF(AfmEsmcSizes) == 8, "AfmEsmcSizes align mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcSizes, slab_bytes) == 8,
                       "AfmEsmcSizes.slab_bytes offset mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcSizes, all_hidden_bytes) == 56,
                       "AfmEsmcSizes.all_hidden_bytes offset mismatch");

AFM_ESMC_STATIC_ASSERT(sizeof(AfmEsmcLayerRaw) == 80, "AfmEsmcLayerRaw size mismatch");
AFM_ESMC_STATIC_ASSERT(AFM_ESMC_ALIGNOF(AfmEsmcLayerRaw) == 8, "AfmEsmcLayerRaw align mismatch");

AFM_ESMC_STATIC_ASSERT(sizeof(AfmEsmcLayerRawV2) == 112, "AfmEsmcLayerRawV2 size mismatch");
AFM_ESMC_STATIC_ASSERT(AFM_ESMC_ALIGNOF(AfmEsmcLayerRawV2) == 8, "AfmEsmcLayerRawV2 align mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcLayerRawV2, b_qkv) == 80,
                       "AfmEsmcLayerRawV2.b_qkv offset mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcLayerRawV2, b_down) == 104,
                       "AfmEsmcLayerRawV2.b_down offset mismatch");

AFM_ESMC_STATIC_ASSERT(sizeof(AfmEsmcPackSlabArgs) == 168, "AfmEsmcPackSlabArgs size mismatch");
AFM_ESMC_STATIC_ASSERT(AFM_ESMC_ALIGNOF(AfmEsmcPackSlabArgs) == 8,
                       "AfmEsmcPackSlabArgs align mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcPackSlabArgs, layers) == 104,
                       "AfmEsmcPackSlabArgs.layers offset mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcPackSlabArgs, out_slab) == 120,
                       "AfmEsmcPackSlabArgs.out_slab offset mismatch");

AFM_ESMC_STATIC_ASSERT(sizeof(AfmEsmcPackSlabV2Args) == 168, "AfmEsmcPackSlabV2Args size mismatch");
AFM_ESMC_STATIC_ASSERT(AFM_ESMC_ALIGNOF(AfmEsmcPackSlabV2Args) == 8,
                       "AfmEsmcPackSlabV2Args align mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcPackSlabV2Args, layers) == 104,
                       "AfmEsmcPackSlabV2Args.layers offset mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcPackSlabV2Args, out_slab) == 120,
                       "AfmEsmcPackSlabV2Args.out_slab offset mismatch");

AFM_ESMC_STATIC_ASSERT(sizeof(AfmEsmcFwdArgs) == 208, "AfmEsmcFwdArgs size mismatch");
AFM_ESMC_STATIC_ASSERT(AFM_ESMC_ALIGNOF(AfmEsmcFwdArgs) == 8, "AfmEsmcFwdArgs align mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcFwdArgs, slab) == 136,
                       "AfmEsmcFwdArgs.slab offset mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcFwdArgs, cublas_ws) == 184,
                       "AfmEsmcFwdArgs.cublas_ws offset mismatch");

AFM_ESMC_STATIC_ASSERT(sizeof(AfmEsmcBwdArgs) == 200, "AfmEsmcBwdArgs size mismatch");
AFM_ESMC_STATIC_ASSERT(AFM_ESMC_ALIGNOF(AfmEsmcBwdArgs) == 8, "AfmEsmcBwdArgs align mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcBwdArgs, tape_in) == 144,
                       "AfmEsmcBwdArgs.tape_in offset mismatch");
AFM_ESMC_STATIC_ASSERT(offsetof(AfmEsmcBwdArgs, cublas_ws) == 176,
                       "AfmEsmcBwdArgs.cublas_ws offset mismatch");

#undef AFM_ESMC_CAT_IMPL
#undef AFM_ESMC_CAT
#undef AFM_ESMC_STATIC_ASSERT
#undef AFM_ESMC_ALIGNOF
#endif /* __LP64__ */

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_ESMC_API_H_ */
