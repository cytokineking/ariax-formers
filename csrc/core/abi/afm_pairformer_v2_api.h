/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Authoritative C-ABI v2.1 execution header for Pairformer, MSAModule,
 * ESMFold2, Protenix v2, OpenFold3, Boltz-2, BoltzGen, Chai-1, and
 * DiffusionTransformer trunks.
 *
 * Invariants:
 *   - Pure C99 / C11 / C++20 standalone header (zero XLA/JAX/Torch/CUDA includes).
 *   - All raw linear weights use PyTorch [out_features, in_features] row-major layout.
 *   - Every struct begins with explicit uint32_t struct_bytes and satisfies LP64
 *     size/alignment static assertions.
 *   - Capture-safe (CMDBUF=1): zero cudaMalloc/cudaFree/sync/env reads in exec paths.
 */
#ifndef AFM_PAIRFORMER_V2_API_H_
#define AFM_PAIRFORMER_V2_API_H_

#include <stddef.h>
#include <stdint.h>

#ifndef AFM_PF_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define AFM_PF_EXPORT __attribute__((visibility("default")))
#else
#define AFM_PF_EXPORT
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_PF_API_VERSION 1u
#define AFM_PF_MAX_BLOCKS 64u
#define AFM_PF_MAX_L 2048u
#define AFM_PF_MAX_MSA 5120u
#define AFM_PF_MAX_BATCH 64u
#define AFM_PF_ALIGN 256u
#define AFM_PF_CUBLAS_WS_BYTES (32ULL << 20)

/* Return codes (numerically identical to Tc2Status). */
typedef enum AfmPfStatus {
  AFM_PF_OK = 0,
  AFM_PF_ERR_INVALID_ARG = 1,
  AFM_PF_ERR_UNSUPPORTED_ARCH = 2,
  AFM_PF_ERR_OOM = 3,
  AFM_PF_ERR_OVERFLOW = 4,
  AFM_PF_ERR_CAPTURE_UNSAFE = 5,
  AFM_PF_ERR_CUDA = 6,
  AFM_PF_ERR_UNSUPPORTED = 7
} AfmPfStatus;

/* Model / execution profile identifiers. */
typedef enum AfmPfModelKind {
  AFM_PF_MODEL_AF3 = 1,
  AFM_PF_MODEL_BOLTZ2 = 2,
  AFM_PF_MODEL_PROTENIX_V1 = 3,
  AFM_PF_MODEL_PROTENIX_V2 = 4,
  AFM_PF_MODEL_OPENFOLD3 = 5,
  AFM_PF_MODEL_ESMFOLD2 = 6,
  AFM_PF_MODEL_BOLTZGEN = 7,
  AFM_PF_MODEL_CHAI1 = 8,
  AFM_PF_MODEL_MSA_PAIRFORMER = 9,
  AFM_PF_MODEL_DIFFUSION = 10
} AfmPfModelKind;

/* Per-site normalization algorithm. */
typedef enum AfmPfNormKind {
  AFM_PF_NORM_LN = 0,
  AFM_PF_NORM_RMS = 1,
  AFM_PF_NORM_IDENTITY = 2
} AfmPfNormKind;

/* Per-site normalization descriptor (8 bytes, align 4). */
typedef struct AfmPfNormDesc {
  uint8_t kind;       /* AfmPfNormKind: 0=LN, 1=RMSNorm, 2=Identity. */
  uint8_t has_scale;  /* 1 if affine gamma is applied, 0 otherwise. */
  uint8_t has_offset; /* 1 if affine beta is applied (must be 0 for RMS/Identity). */
  uint8_t is_adaln;   /* 1 if AF3 Alg. 26 AdaLN modulation applies at this site. */
  float eps_f32;      /* Site epsilon (>0, finite); 0.0f falls back to cfg.ln_eps_f32. */
} AfmPfNormDesc;

/* Orthogonal execution & mathematical contract flags (uint64_t op_flags). */
#define AFM_PF_OP_SKIP_TRIATTN                  (1ULL << 0) /* ESMFold2 / MSA Pairformer / Miniformer. */
#define AFM_PF_OP_SKIP_TRIMUL                   (1ULL << 1) /* Skip TriMulOut + TriMulIn. */
#define AFM_PF_OP_TRANS_SWIGLU                  (1ULL << 2) /* 1 = SwiGLU, 0 = ReLU. */
#define AFM_PF_OP_SINGLE_APB                    (1ULL << 3) /* Run AttentionPairBias + SingleTransition. */
#define AFM_PF_OP_SINGLE_ADALN                  (1ULL << 4) /* AF3 Alg. 26 AdaLN + adaLN-Zero output gate. */
#define AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS       (1ULL << 5) /* Static pair_bias_in[H_s, L, L] supplied. */
#define AFM_PF_OP_TRIMUL_IN_SWAP_AB             (1ULL << 6) /* Swap raw incoming (left, right) -> kernel (A, B). */
#define AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE (1ULL << 7) /* OpenFold3 v0.4.5 preview-2 ending bias quirk. */
#define AFM_PF_OP_OPM_BIAS_AFTER_MEAN           (1ULL << 8) /* AF3 Alg. 9 W(P/n)+b vs (WP+b)/n. */
#define AFM_PF_OP_SINGLE_Q_BIAS                 (1ULL << 9) /* AF3 Q projection bias (K/V/G/O bias-free unless bit 10). */
#define AFM_PF_OP_SINGLE_GO_BIAS                (1ULL << 10) /* G & O projection biases (e.g., ESMFold v1). */
#define AFM_PF_OP_TRIMUL_HAS_BIAS               (1ULL << 11) /* TriMul linear biases enabled. */
#define AFM_PF_OP_TRIATTN_HAS_BIAS              (1ULL << 12) /* TriAttn linear_g / linear_o biases enabled. */
#define AFM_PF_OP_OPM_HAS_LR_BIAS               (1ULL << 13) /* OPM left/right projection biases enabled. */
#define AFM_PF_OP_OPM_HAS_OUT_BIAS              (1ULL << 14) /* OPM output projection bias enabled. */
#define AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE        (1ULL << 15) /* Skip PWA + MSATrans on final MSA block. */
#define AFM_PF_OP_SINGLE_PER_BLOCK_BIAS         (1ULL << 16) /* pair_bias_in is [num_blocks, H_s, L, L]. */
#define AFM_PF_OP_MASK_ALL_VALID                (1ULL << 17) /* Caller statically proves all L tokens and LxL pairs are valid. */
#define AFM_PF_OP_MASK_SEPARABLE_PADDED         (1ULL << 18) /* Caller statically proves pair_mask_2d[i,j] == seq_mask[i]*seq_mask[j]. */
#define AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL (1ULL << 19) /* Caller requires invalid padded positions to preserve input residuals. */
#define AFM_PF_OP_MSA_OPM_AFTER_PWA             (1ULL << 20) /* Boltz-2/BoltzGen PWA -> MSATrans -> OPM -> PairStack. */
#define AFM_PF_OP_FAST_MXFP8                    (1ULL << 21) /* Opt-in sm_120a block-32 UE8M0 MXFP8->FP32 mode="fast". */
#define AFM_PF_OP_FAST_FP8_F16                  (1ULL << 22) /* Opt-in sm_89+/120a overflow-proof qmax=22, BK=64 FP8->FP16. */
#define AFM_PF_OP_COMP_HBM_STORAGE              (1ULL << 23) /* Opt-in 1.03125 B/elem E4M3+UE8M0 compressed HBM storage w/ BF16 math. */
#define AFM_PF_OP_BWD_DET_ZERO_ATOMIC           (1ULL << 24) /* Zero-atomic bitwise-deterministic backward. */
#define AFM_PF_OP_SINGLE_TRANS_FP32             (1ULL << 25) /* Mandatory FP32 single transition (e.g. Mol-1 3e5 overflow). */
#define AFM_PF_OP_DIFF_WINDOWED_COND            (1ULL << 26) /* Windowed diffusion conditioning (AF3_PRE_G_WIN). */
#define AFM_PF_OP_BOLTZGEN_DOUBLE_GATE          (1ULL << 27) /* BoltzGen 3-way double-gated ConditionedTransitionBlock. */
#define AFM_PF_OP_BOLTZGEN_MINIFORMER           (1ULL << 28) /* BoltzGen Miniformer / MiniTriangularUpdate. */
#define AFM_PF_OP_TRIMUL_MXFP8                  (1ULL << 29) /* Opt-in sm_120a MXFP8 TriMul (paired with FAST_MXFP8). */
#define AFM_PF_OP_DIFF_SCOND_BROADCAST_B        (1ULL << 30) /* Diffusion: s_cond is [L, C_s_cond] broadcast across B_samples. */
#define AFM_PF_OP_DIFF_PRECOMP_E4M3_BIAS        (1ULL << 31) /* Diffusion: precomputed E4M3 pair bias + per-head scales. */
#define AFM_PF_OP_DIFF_QK_NORM                  (1ULL << 32) /* Diffusion: per-head Q/K LayerNorm(D_s) on packed QKVG. */
#define AFM_PF_OP_DIFF_POST_LNORM               (1ULL << 33) /* Diffusion: post-transition LayerNorm(C_s). */
#define AFM_PF_OP_ATOM_KV_CHAINED               (1ULL << 34) /* AtomTransformer: Protenix/OpenDDE kv = AdaLN_kv(AdaLN_a(a,s),s). */
#define AFM_PF_OP_ATOM_KV_PARALLEL              (1ULL << 35) /* AtomTransformer: OpenFold-3 q = AdaLN_q(a,s), k = AdaLN_k(a,s). */
#define AFM_PF_OP_ATOM_SWA_ROPE                 (1ULL << 36) /* Atom SWA: +/-64 sliding window + 3D RoPE + 6-way DiT modulation. */
#define AFM_PF_OP_DIFF_SWIGLU_SWAP_AB           (1ULL << 37) /* Diffusion: ProMera-2 swapped (value, gate) SwiGLU weight order. */
#define AFM_PF_OP_SINGLE_SEQ_FP32               (1ULL << 38) /* Pairformer fwd (non-diff, SINGLE_APB, inference-only): BF16 z, FP32 s_in/s_out/ping-pong & FP32 single-track weights/GEMMs/LN/APB/Trans. */

#define AFM_PF_OP_VALID_MASK ((1ULL << 39) - 1ULL)

/* Wave 12 additive extension version & capability bits (afm_pf_capabilities_v2). */
#define AFM_PF_EXT_V2 2u
#define AFM_PF_CAP_BIAS_PROJ_V2      (1ULL << 0)
#define AFM_PF_CAP_ATOM_V2           (1ULL << 1)
#define AFM_PF_CAP_ATOM_SWA_V2       (1ULL << 2)
#define AFM_PF_CAP_COND_TRANS_F32    (1ULL << 3)
#define AFM_PF_CAP_DOUBLE_GATE_MX    (1ULL << 4)
#define AFM_PF_CAP_EXTRA_SINGLE_BIAS (1ULL << 5)

/* Explicit RoPE metadata encoding (stored in AfmPfAtomSwaFwdArgs._pad1[0..1]). */
#define AFM_PF_ROPE_DTYPE_FP32           0u
#define AFM_PF_ROPE_DTYPE_BF16           1u
#define AFM_PF_ROPE_LAYOUT_HALF_ROT_HALF 0u
#define AFM_PF_ROPE_LAYOUT_FULL_ROT_HALF 1u
#define AFM_PF_ROPE_LAYOUT_INTERLEAVED   2u

/* Explicit extended flags for AfmPfAtomSwaFwdArgs.reserved[0] (0 => legacy defaults). */
#define AFM_PF_SWA_EXT_ACTIVE         (1ULL << 0)
#define AFM_PF_SWA_EXT_ROPE_BCAST     (1ULL << 1)
#define AFM_PF_SWA_EXT_HAS_GATE       (1ULL << 2)
#define AFM_PF_SWA_EXT_MOD_SILU       (1ULL << 3)
#define AFM_PF_SWA_EXT_QK_NORM        (1ULL << 4)
#define AFM_PF_SWA_EXT_MASK_BATCH     (1ULL << 5)
#define AFM_PF_SWA_EXT_ZERO_INVALID_Q (1ULL << 6)
#define AFM_PF_SWA_EXT_HAS_QK_WEIGHTS          (1ULL << 7)
#define AFM_PF_SWA_EXT_ZERO_INVALID_ATTN_ONLY  (1ULL << 8)
#define AFM_PF_SWA_EXT_VALID_MASK              ((1ULL << 9) - 1ULL)

/* Explicit extended flags for AfmPfAtomTransformerFwdArgs.reserved[0] (0 => legacy defaults). */
#define AFM_PF_ATOM_EXT_ACTIVE         (1ULL << 0)
#define AFM_PF_ATOM_EXT_BIAS_SHARED    (1ULL << 1)
#define AFM_PF_ATOM_EXT_MASK_BATCH     (1ULL << 2)
#define AFM_PF_ATOM_EXT_ZERO_INVALID_Q (1ULL << 3)
#define AFM_PF_ATOM_EXT_VALID_MASK     ((1ULL << 4) - 1ULL)

/* Pack V2 flags for AfmPfPackBlockArgsV2.v2_flags. */
#define AFM_PF_PACK_V2_HAS_KV_ADALN  (1ULL << 0)
#define AFM_PF_PACK_V2_HAS_SWA_MOD_W (1ULL << 1)
#define AFM_PF_PACK_V2_HAS_SWA_MOD_B (1ULL << 2)
#define AFM_PF_PACK_V2_VALID_MASK    ((1ULL << 3) - 1ULL)

/* Immutable raw-Z bias projection slab V2 flags & magic ("AZP2"). */
#define AFM_PF_ZP_MAGIC      0x32505A41u
#define AFM_PF_ZP_SCALE      (1u << 0)
#define AFM_PF_ZP_OFFSET     (1u << 1)
#define AFM_PF_ZP_PROJ_BIAS  (1u << 2)
#define AFM_PF_ZP_VALID_MASK 7u

/* EDM gamma schedule selection policy (AfmPfDiffEdmStepArgsV2.gamma_policy). */
typedef enum AfmEdmGammaPolicy {
  AFM_EDM_GAMMA_CURRENT = 0,
  AFM_EDM_GAMMA_NEXT = 1
} AfmEdmGammaPolicy;

/* Flags for split EDM V2 PRE/POST capture-safe entrypoints. */
#define AFM_EDM_PRE_CENTER      (1u << 0) /* Weighted/uniform centroid subtraction before aug/noise. */
#define AFM_EDM_PRE_SCALE_C_IN  (1u << 1) /* Scale x_noisy_in_out = x_aug / sqrt(t_hat^2 + sigma_data^2). */
#define AFM_EDM_PRE_VALID_MASK  3u
#define AFM_EDM_POST_KABSCH     (1u << 0) /* Kabsch-align x_denoised -> x_aug before Euler update. */
#define AFM_EDM_POST_VALID_MASK 1u

/* Route kind reported by afm_pf_get_last_route_stats (pure host telemetry). */
typedef enum AfmPfRouteKind {
  AFM_PF_ROUTE_NONE = 0,
  AFM_PF_ROUTE_V1_SM120A = 1,
  AFM_PF_ROUTE_V1_SM90A = 2,
  AFM_PF_ROUTE_V1_SM80 = 3,
  AFM_PF_ROUTE_GENERIC_C128 = 4,
  AFM_PF_ROUTE_GENERIC_C256 = 5,
  AFM_PF_ROUTE_DIFFUSION = 6,
  AFM_PF_ROUTE_MSA_MODULE = 7
} AfmPfRouteKind;

/* Bitmask explaining why a call did not take the specialized v1 pair fast path. */
#define AFM_PF_FALLBACK_NONE                      0u
#define AFM_PF_FALLBACK_HAS_PAIR_MASK_2D          (1u << 0)
#define AFM_PF_FALLBACK_UNSUPPORTED_NORM          (1u << 1)
#define AFM_PF_FALLBACK_END_BIAS_NO_T             (1u << 2)
#define AFM_PF_FALLBACK_GEOM_OR_ARCH              (1u << 3)
#define AFM_PF_FALLBACK_NO_V1_SLAB                (1u << 4)
#define AFM_PF_FALLBACK_PRESERVE_INVALID_RESIDUAL (1u << 5)
#define AFM_PF_FALLBACK_C_Z_NOT_128               (1u << 6)

/* Thread-local host-side route telemetry snapshot (56 bytes, align 8). */
typedef struct AfmPfRouteStats {
  uint32_t struct_bytes;        /* +0  Set to sizeof(AfmPfRouteStats) (56). */
  uint32_t route_kind;          /* +4  AfmPfRouteKind (0..7). */
  uint32_t v1_pair_blocks;      /* +8  Blocks dispatched to specialized v1 pair kernels. */
  uint32_t generic_pair_blocks; /* +12 Blocks dispatched to generic pair kernels. */
  uint32_t fallback_reason;     /* +16 Bitmask of AFM_PF_FALLBACK_*. */
  uint32_t model_kind;          /* +20 AfmPfModelKind of the call. */
  uint32_t L;                   /* +24 Sequence length. */
  uint32_t C_z;                 /* +28 Pair channels. */
  uint32_t num_blocks;          /* +32 Number of blocks in the call. */
  uint32_t is_capturing;        /* +36 1 if CUDA stream was capturing at launch, else 0. */
  uint64_t op_flags;            /* +40 Effective op_flags passed to the call. */
  uint64_t reserved;            /* +48 Packed granular route telemetry (see afm_pf_pack_route_telemetry). */
} AfmPfRouteStats;

/* Lossless packing of granular block-dispatch telemetry into AfmPfRouteStats.reserved (preserving 56B ABI). */
#define AFM_PF_ROUTE_TELEMETRY_V2_BIT 0x80u

static inline uint64_t afm_pf_pack_route_telemetry(
    uint32_t v1_trimul_blocks,
    uint32_t v1_triattn_blocks,
    uint32_t seam1_blocks,
    uint32_t seam25_blocks,
    uint32_t pairtrans_bf16_blocks,
    uint32_t pairtrans_mxfp8_blocks,
    uint32_t tape_tier,
    uint32_t trimul_mxfp8_blocks) {
  const uint64_t b0 = (uint64_t)(v1_trimul_blocks & 0xFFu);
  const uint64_t b1 = (uint64_t)(v1_triattn_blocks & 0xFFu) << 8;
  const uint64_t b2 = (uint64_t)(seam1_blocks & 0xFFu) << 16;
  const uint64_t b3 = (uint64_t)(seam25_blocks & 0xFFu) << 24;
  const uint64_t b4 = (uint64_t)(pairtrans_bf16_blocks & 0xFFu) << 32;
  const uint64_t b5 = (uint64_t)(pairtrans_mxfp8_blocks & 0xFFu) << 40;
  const uint64_t b6 = (uint64_t)((tape_tier & 0x7Fu) | AFM_PF_ROUTE_TELEMETRY_V2_BIT) << 48;
  const uint64_t b7 = (uint64_t)(trimul_mxfp8_blocks & 0xFFu) << 56;
  return b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7;
}

static inline int afm_pf_unpack_route_telemetry(
    uint64_t packed,
    uint32_t* v1_trimul_blocks,
    uint32_t* v1_triattn_blocks,
    uint32_t* seam1_blocks,
    uint32_t* seam25_blocks,
    uint32_t* pairtrans_bf16_blocks,
    uint32_t* pairtrans_mxfp8_blocks,
    uint32_t* tape_tier,
    uint32_t* trimul_mxfp8_blocks) {
  const uint32_t tier_byte = (uint32_t)((packed >> 48) & 0xFFu);
  if ((tier_byte & AFM_PF_ROUTE_TELEMETRY_V2_BIT) == 0u) return 0;
  if (v1_trimul_blocks) *v1_trimul_blocks = (uint32_t)(packed & 0xFFu);
  if (v1_triattn_blocks) *v1_triattn_blocks = (uint32_t)((packed >> 8) & 0xFFu);
  if (seam1_blocks) *seam1_blocks = (uint32_t)((packed >> 16) & 0xFFu);
  if (seam25_blocks) *seam25_blocks = (uint32_t)((packed >> 24) & 0xFFu);
  if (pairtrans_bf16_blocks) *pairtrans_bf16_blocks = (uint32_t)((packed >> 32) & 0xFFu);
  if (pairtrans_mxfp8_blocks) *pairtrans_mxfp8_blocks = (uint32_t)((packed >> 40) & 0xFFu);
  if (tape_tier) *tape_tier = tier_byte & 0x7Fu;
  if (trimul_mxfp8_blocks) *trimul_mxfp8_blocks = (uint32_t)((packed >> 56) & 0xFFu);
  return 1;
}

/* Immutable trunk / module geometry & contract configuration (144 bytes, align 8). */
typedef struct AfmPfConfig {
  uint32_t struct_bytes;     /* +0   Must equal sizeof(AfmPfConfig) (144). */
  uint32_t arch_id;          /* +4   One of {80, 86, 89, 90, 100, 120}. */
  uint32_t model_kind;       /* +8   AfmPfModelKind (1..10). */
  uint32_t num_blocks;       /* +12  [1..64]. */
  uint32_t L;                /* +16  Sequence / token length [1..2048]. */
  uint32_t B_samples;        /* +20  Batch/sample count [1..64] (>=1 for Diffusion). */
  uint32_t N_msa;            /* +24  MSA depth [0..5120]. */
  uint32_t C_z;              /* +28  Pair channels {64,128,192,256,320,384,448,512} (0 allowed only for Diffusion precomputed bias). */
  uint32_t C_z_mid;          /* +32  TriMul hidden channels (multiple of 64 in [64,512]; 0 iff SKIP_TRIMUL or C_z==0). */
  uint32_t C_s;              /* +36  Single/token channels {0, 128, 256, 384, 512, 768, 1024}. */
  uint32_t C_m;              /* +40  MSA channels {0, 64, 128, 192, 256, 464}. */
  uint32_t H_tri;            /* +44  TriAttn heads [1..16] (0 iff SKIP_TRIATTN or C_z==0). */
  uint32_t D_tri;            /* +48  TriAttn head dim {16, 32, 64} (0 iff SKIP_TRIATTN or C_z==0). */
  uint32_t H_s;              /* +52  Single APB heads {0, 4, 8, 16, 32}. */
  uint32_t D_s;              /* +56  Single APB head dim {0, 16, 24, 32, 48, 64}. */
  uint32_t H_m;              /* +60  MSAPWA heads {0, 8}. */
  uint32_t D_m;              /* +64  MSAPWA head dim {0, 8, 32}. */
  uint32_t trans_factor;     /* +68  Transition expansion factor {2, 4}. */
  uint64_t op_flags;         /* +72  Bitwise OR of AFM_PF_OP_*. */
  float ln_eps_f32;          /* +80  Global default norm epsilon (>0, finite). */
  uint32_t _pad0;            /* +84  Explicit alignment pad (must be 0). */
  AfmPfNormDesc norm_pair;   /* +88  Pair normalization descriptor. */
  AfmPfNormDesc norm_single; /* +96  Single/token normalization descriptor. */
  AfmPfNormDesc norm_msa;    /* +104 MSA normalization descriptor. */
  uint32_t reserved[8];      /* +112 [0..1]=vram_budget_bytes (u64 LE); [2]=C_s_cond (0u => C_s); [3]=single_trans_factor (0u => trans_factor); [4..7] must be 0. */
} AfmPfConfig;

/* Backward tape VRAM budget helpers (stored in AfmPfConfig.reserved[0..1], preserving LP64 layout). */
static inline void afm_pf_set_vram_budget_bytes(AfmPfConfig* cfg, uint64_t bytes) {
  if (!cfg) return;
  cfg->reserved[0] = (uint32_t)(bytes & 0xFFFFFFFFULL);
  cfg->reserved[1] = (uint32_t)(bytes >> 32);
}

static inline uint64_t afm_pf_get_vram_budget_bytes(const AfmPfConfig* cfg) {
  if (!cfg) return 0ULL;
  return (uint64_t)cfg->reserved[0] | ((uint64_t)cfg->reserved[1] << 32);
}

/* Asymmetric Diffusion AdaLN conditioning width helpers (stored in AfmPfConfig.reserved[2]). */
static inline void afm_pf_set_c_s_cond(AfmPfConfig* cfg, uint32_t c_s_cond) {
  if (!cfg) return;
  cfg->reserved[2] = c_s_cond;
}

static inline uint32_t afm_pf_get_c_s_cond(const AfmPfConfig* cfg) {
  if (!cfg) return 0u;
  return (cfg->reserved[2] != 0u) ? cfg->reserved[2] : cfg->C_s;
}

/* Asymmetric Single/Diffusion transition expansion factor helpers (stored in AfmPfConfig.reserved[3]). */
static inline void afm_pf_set_single_trans_factor(AfmPfConfig* cfg, uint32_t factor) {
  if (!cfg) return;
  cfg->reserved[3] = factor;
}

static inline uint32_t afm_pf_get_single_trans_factor(const AfmPfConfig* cfg) {
  if (!cfg) return 0u;
  return (cfg->reserved[3] != 0u) ? cfg->reserved[3] : cfg->trans_factor;
}

/* Deterministic allocation sizing result (88 bytes, align 8). */
typedef struct AfmPfSizes {
  uint32_t struct_bytes;       /* +0  Must equal sizeof(AfmPfSizes) (88). */
  int32_t status;              /* +4  AfmPfStatus. */
  uint64_t slab_bytes;         /* +8  Total packed weight slab bytes (256B aligned). */
  uint64_t block_stride_bytes; /* +16 Stride per block inside slab (256B aligned). */
  uint64_t fwd_scratch_bytes;  /* +24 Forward transient scratch bytes (256B aligned). */
  uint64_t bwd_tape_bytes;     /* +32 Backward tape bytes (0 when bwd unsupported). */
  uint64_t bwd_scratch_bytes;  /* +40 Backward transient scratch bytes (256B aligned). */
  uint64_t cublas_ws_bytes;    /* +48 Required cuBLAS workspace bytes (32 MiB). */
  uint64_t reserved[4];        /* +56 [0]=bwd tier_mask, [1]=k_full_blocks, [2]=num_t1_blocks, [3]=0. */
} AfmPfSizes;

/* Raw device pointers for one TriMul sublayer (BF16 matrices [out, in], FP32 norms/biases). */
typedef struct AfmPfTriMulRaw {
  const float* ln_in_scale;   /* [C_z] */
  const float* ln_in_offset;  /* [C_z] (nullable when offset disabled) */
  const float* ln_out_scale;  /* [C_z_mid] */
  const float* ln_out_offset; /* [C_z_mid] (nullable when offset disabled) */
  /* Separate left/right [C_z_mid, C_z] BF16 (used when fused_* == NULL). */
  const void* left_p_w;
  const void* left_g_w;
  const void* right_p_w;
  const void* right_g_w;
  /* OR fused [2*C_z_mid, C_z] BF16 (takes precedence when non-NULL). */
  const void* fused_p_w;
  const void* fused_g_w;
  /* Optional FP32 biases (nullable when AFM_PF_OP_TRIMUL_HAS_BIAS == 0). */
  const float* left_p_b;      /* [C_z_mid] */
  const float* left_g_b;      /* [C_z_mid] */
  const float* right_p_b;     /* [C_z_mid] */
  const float* right_g_b;     /* [C_z_mid] */
  const float* out_p_b;       /* [C_z] */
  const float* out_g_b;       /* [C_z] */
  /* Output projections: BF16 [C_z, C_z_mid] and [C_z, C_z]. */
  const void* out_p_w;
  const void* out_g_w;
} AfmPfTriMulRaw;

/* Raw device pointers for one TriAttn sublayer (BF16 matrices [out, in], FP32 norms/biases). */
typedef struct AfmPfTriAttnRaw {
  const float* ln_scale;  /* [C_z] */
  const float* ln_offset; /* [C_z] (nullable when offset disabled) */
  const void* q_w;        /* [H_tri*D_tri, C_z] BF16 */
  const void* k_w;        /* [H_tri*D_tri, C_z] BF16 */
  const void* v_w;        /* [H_tri*D_tri, C_z] BF16 */
  const void* g_w;        /* [H_tri*D_tri, C_z] BF16 */
  const void* b_w;        /* [H_tri, C_z] BF16 */
  const void* o_w;        /* [C_z, H_tri*D_tri] BF16 */
  const float* g_b;       /* [H_tri*D_tri] FP32 (nullable when bias-free) */
  const float* o_b;       /* [C_z] FP32 (nullable when bias-free) */
} AfmPfTriAttnRaw;

/* Raw device pointers for one Transition sublayer (SwiGLU or ReLU, optional AdaLN). */
typedef struct AfmPfTransRaw {
  const float* ln_scale;         /* [C] FP32 (nullable for AdaLN / Identity; when has_adaln && DIFF_POST_LNORM, carries post_ln_s [C]). */
  const float* ln_offset;        /* [C] FP32 (nullable; when has_adaln && DIFF_POST_LNORM, carries post_ln_b [C]). */
  /* SwiGLU weights (AFM_PF_OP_TRANS_SWIGLU = 1; swapped at pack time iff DIFF_SWIGLU_SWAP_AB). */
  const void* w_a;               /* [H, C] BF16 (SiLU-gated branch g; or raw chunk 0 value u if DIFF_SWIGLU_SWAP_AB) */
  const void* w_b;               /* [H, C] BF16 (linear value branch u; or raw chunk 1 gate g if DIFF_SWIGLU_SWAP_AB) */
  const void* w_out;             /* [C, H] BF16 */
  /* ReLU weights (AFM_PF_OP_TRANS_SWIGLU = 0; when is_swiglu && BOLTZGEN_DOUBLE_GATE, w_1 carries a_to_b [H, C]). */
  const void* w_1;               /* [H, C] BF16 */
  const float* b_1;              /* [H] FP32 (nullable) */
  const void* w_2;               /* [C, H] BF16 */
  const float* b_2;              /* [C] FP32 (nullable) */
  /* AF3 Alg. 26 AdaLN + adaLN-Zero conditioning weights (AFM_PF_OP_SINGLE_ADALN = 1). */
  const float* adaln_s_ln_scale; /* [C_s_cond] FP32 (C_s_cond = afm_pf_get_c_s_cond(&cfg)) */
  const void* adaln_gamma_w;     /* [C, C_s_cond] BF16 */
  const float* adaln_gamma_b;    /* [C] FP32 */
  const void* adaln_beta_w;      /* [C, C_s_cond] BF16 */
  const void* og_w;              /* [C, C_s_cond] BF16 (output gate projection) */
  const float* og_b;             /* [C] FP32 (checkpoint value, e.g. init -2.0) */
} AfmPfTransRaw;

/* Raw device pointers for 1D AttentionPairBias (with optional AdaLN). */
typedef struct AfmPfSingleApbRaw {
  const float* ln_s_scale;       /* [C_s] FP32 (when has_adaln && DIFF_QK_NORM: optional [2*D_s] = [q_norm_s, k_norm_s]). */
  const float* ln_s_offset;      /* [C_s] FP32 (when has_adaln && DIFF_QK_NORM: optional [2*D_s] = [q_norm_b, k_norm_b]). */
  const float* ln_z_scale;       /* [C_z] FP32 (nullable when precomputed_bias) */
  const float* ln_z_offset;      /* [C_z] FP32 (nullable when precomputed_bias) */
  const void* z_proj_w;          /* [H_s, C_z] BF16 (nullable when precomputed_bias) */
  const void* q_w;               /* [H_s*D_s, C_s] BF16 */
  const float* q_b;              /* [H_s*D_s] FP32 (used iff AFM_PF_OP_SINGLE_Q_BIAS) */
  const void* k_w;               /* [H_s*D_s, C_s] BF16 */
  const void* v_w;               /* [H_s*D_s, C_s] BF16 */
  const void* g_w;               /* [H_s*D_s, C_s] BF16 */
  const float* g_b;              /* [H_s*D_s] FP32 (used iff AFM_PF_OP_SINGLE_GO_BIAS) */
  const void* o_w;               /* [C_s, H_s*D_s] BF16 */
  const float* o_b;              /* [C_s] FP32 (used iff AFM_PF_OP_SINGLE_GO_BIAS) */
  /* AF3 Alg. 26 AdaLN + adaLN-Zero conditioning weights (AFM_PF_OP_SINGLE_ADALN = 1). */
  const float* adaln_s_ln_scale; /* [C_s_cond] FP32 */
  const void* adaln_gamma_w;     /* [C_s, C_s_cond] BF16 */
  const float* adaln_gamma_b;    /* [C_s] FP32 */
  const void* adaln_beta_w;      /* [C_s, C_s_cond] BF16 */
  const void* og_w;              /* [C_s, C_s_cond] BF16 */
  const float* og_b;             /* [C_s] FP32 */
} AfmPfSingleApbRaw;

/* Raw device pointers for AF3 Alg. 9 OuterProductMean (C_opm = 32). */
typedef struct AfmPfMsaOpmRaw {
  const float* ln_scale;  /* [C_m] FP32 */
  const float* ln_offset; /* [C_m] FP32 (nullable) */
  const void* left_w;     /* [32, C_m] BF16 */
  const void* right_w;    /* [32, C_m] BF16 */
  const float* left_b;    /* [32] FP32 (nullable) */
  const float* right_b;   /* [32] FP32 (nullable) */
  const void* out_w;      /* [C_z, 32*32] BF16 */
  const float* out_b;     /* [C_z] FP32 (nullable; applied after mean iff bit 8 set) */
} AfmPfMsaOpmRaw;

/* Raw device pointers for AF3 Alg. 10 MSAPairWeightedAveraging. */
typedef struct AfmPfMsaPwaRaw {
  const float* ln_m_scale;  /* [C_m] FP32 */
  const float* ln_m_offset; /* [C_m] FP32 (nullable) */
  const float* ln_z_scale;  /* [C_z] FP32 */
  const float* ln_z_offset; /* [C_z] FP32 (nullable) */
  const void* z_proj_w;     /* [H_m, C_z] BF16 */
  const void* v_w;          /* [H_m*D_m, C_m] BF16 */
  const void* g_w;          /* [H_m*D_m, C_m] BF16 */
  const void* o_w;          /* [C_m, H_m*D_m] BF16 */
  const float* o_b;         /* [C_m] FP32 (nullable) */
} AfmPfMsaPwaRaw;

/* Arguments for afm_pf_pack_block_weights (packs one block into out_slab). */
typedef struct AfmPfPackBlockArgs {
  uint32_t struct_bytes;        /* +0 */
  uint32_t _pad0;               /* +4 (must be 0) */
  AfmPfConfig cfg;              /* +8 (144B) */
  uint32_t blk_idx;             /* +152 [0..cfg.num_blocks-1] */
  uint32_t _pad1;               /* +156 (must be 0) */
  void* out_slab;               /* +160 256B-aligned device buffer */
  uint64_t out_slab_bytes;      /* +168 >= AfmPfSizes.slab_bytes */
  AfmPfTriMulRaw tm_out;        /* +176 (144B) */
  AfmPfTriMulRaw tm_in;         /* +320 (144B) */
  AfmPfTriAttnRaw ta_start;     /* +464 (80B) */
  AfmPfTriAttnRaw ta_end;       /* +544 (80B) */
  AfmPfTransRaw pair_trans;     /* +624 (120B) */
  AfmPfSingleApbRaw single_apb; /* +744 (152B) */
  AfmPfTransRaw single_trans;   /* +896 (120B) */
  AfmPfMsaOpmRaw msa_opm;       /* +1016 (64B) */
  AfmPfMsaPwaRaw msa_pwa;       /* +1080 (72B) */
  AfmPfTransRaw msa_trans;      /* +1152 (120B) */
  uint64_t reserved[4];         /* +1272 (32B, must be 0) */
} AfmPfPackBlockArgs;

/* Arguments for afm_pf_pairformer_fwd (Pairformer & ESMFold2 pair stacks). */
typedef struct AfmPfPairformerFwdArgs {
  uint32_t struct_bytes;         /* +0 */
  uint32_t _pad0;                /* +4 (must be 0) */
  AfmPfConfig cfg;               /* +8 (144B) */
  const void* s_in;              /* +152 [L, C_s] BF16 (NULL when C_s==0 / !SINGLE_APB) */
  void* s_out;                   /* +160 [L, C_s] BF16 */
  const void* z_in;              /* +168 [L, L, C_z] BF16 */
  void* z_out;                   /* +176 [L, L, C_z] BF16 */
  const uint8_t* seq_mask_u8;    /* +184 [L] U8 (nullable) */
  const uint8_t* pair_mask_2d_u8;/* +192 [L, L] U8 (nullable) */
  const void* slab;              /* +200 256B-aligned packed slab */
  uint64_t slab_bytes;           /* +208 */
  void* scratch;                 /* +216 256B-aligned transient scratch */
  uint64_t scratch_bytes;        /* +224 */
  void* cublas_ws;               /* +232 256B-aligned cuBLAS workspace */
  uint64_t cublas_ws_bytes;      /* +240 >= AFM_PF_CUBLAS_WS_BYTES */
  void* tape_out;                /* +248 256B-aligned tape (nullable when save_for_bwd==0) */
  uint64_t tape_bytes;           /* +256 */
  uint32_t save_for_bwd;         /* +264 0 or 1 */
  uint32_t flags;                /* +268 Reserved (must be 0) */
} AfmPfPairformerFwdArgs;

/* Additive PackBlock v2 args (1368 bytes, strictly extends AfmPfPackBlockArgs).
 * Supplies optional dual-AdaLN KV weights (ATOM_KV_CHAINED / ATOM_KV_PARALLEL)
 * and optional raw 6-way DiT modulation weights (ATOM_SWA_ROPE, mod_is_precomputed==0). */
typedef struct AfmPfPackBlockArgsV2 {
  AfmPfPackBlockArgs base;      /* +0    base.struct_bytes == sizeof(AfmPfPackBlockArgsV2) (1368). */
  const float* kv_adaln_s_ln_s; /* +1304 [C_s_cond] FP32 (required iff HAS_KV_ADALN). */
  const void* kv_adaln_g_w;     /* +1312 [C_s, C_s_cond] BF16 (required iff HAS_KV_ADALN). */
  const float* kv_adaln_g_b;    /* +1320 [C_s] FP32 (nullable => zero). */
  const void* kv_adaln_b_w;     /* +1328 [C_s, C_s_cond] BF16 (required iff HAS_KV_ADALN). */
  const void* swa_mod_w;        /* +1336 [6*C_s, C_s_cond] BF16 (required iff HAS_SWA_MOD_W). */
  const float* swa_mod_b;       /* +1344 [6*C_s] FP32 (nullable when HAS_SWA_MOD_B==0). */
  uint64_t v2_flags;            /* +1352 Bitwise OR of AFM_PF_PACK_V2_*. */
  uint64_t reserved_v2;         /* +1360 Must be 0. */
} AfmPfPackBlockArgsV2;

/* Additive Pairformer v2 args (288 bytes, strictly extends AfmPfPairformerFwdArgs).
 * Supplies optional [L, L] extra_single_attn_bias broadcast across all H_s heads
 * (e.g., OpenDDE-v2 structural_token_refiner). */
typedef struct AfmPfPairformerFwdArgsV2 {
  AfmPfPairformerFwdArgs base;        /* +0   base.struct_bytes == sizeof(AfmPfPairformerFwdArgsV2) (288). */
  const void* extra_single_attn_bias; /* +272 Optional [L, L] BF16 or FP32 broadcast over H_s heads. */
  uint8_t extra_single_bias_is_bf16;  /* +280 0=FP32, 1=BF16. */
  uint8_t _pad_v2[7];                 /* +281 Must be 0. */
} AfmPfPairformerFwdArgsV2;

/* Arguments for afm_pf_msa_module_fwd (AF3 MSAModule / MSA Pairformer). */
typedef struct AfmPfMsaModuleFwdArgs {
  uint32_t struct_bytes;         /* +0 */
  uint32_t _pad0;                /* +4 (must be 0) */
  AfmPfConfig cfg;               /* +8 (144B) */
  const void* m_in;              /* +152 [N_msa, L, C_m] BF16 */
  void* m_out;                   /* +160 [N_msa, L, C_m] BF16 (nullable if final m unused) */
  const void* z_in;              /* +168 [L, L, C_z] BF16 */
  void* z_out;                   /* +176 [L, L, C_z] BF16 */
  const uint8_t* seq_mask_u8;    /* +184 [L] U8 (nullable) */
  const uint8_t* msa_mask_u8;    /* +192 [N_msa, L] U8 (nullable) */
  const uint8_t* pair_mask_2d_u8;/* +200 [L, L] U8 (nullable) */
  const float* seq_weights_f32;  /* +208 [N_msa] F32 (nullable; MSA Pairformer weighting) */
  const void* slab;              /* +216 256B-aligned packed slab */
  uint64_t slab_bytes;           /* +224 */
  void* scratch;                 /* +232 256B-aligned transient scratch */
  uint64_t scratch_bytes;        /* +240 */
  void* cublas_ws;               /* +248 256B-aligned cuBLAS workspace */
  uint64_t cublas_ws_bytes;      /* +256 >= AFM_PF_CUBLAS_WS_BYTES */
  uint32_t flags;                /* +264 Reserved (must be 0) */
  uint32_t _pad1;                /* +268 (must be 0) */
} AfmPfMsaModuleFwdArgs;

/* Arguments for afm_pf_diff_transformer_fwd (DiffusionTransformer w/ AdaLN + B_samples). */
typedef struct AfmPfDiffFwdArgs {
  uint32_t struct_bytes;         /* +0 */
  uint32_t _pad0;                /* +4 (must be 0) */
  AfmPfConfig cfg;               /* +8 (144B) */
  const void* a_in;              /* +152 [B_samples, L, C_s] BF16 */
  void* a_out;                   /* +160 [B_samples, L, C_s] BF16 */
  const void* s_cond;            /* +168 [B_samples, L, C_s] BF16 (conditioning signal) */
  const void* z_in;              /* +176 [L, L, C_z] BF16 (nullable iff precomputed_bias) */
  const void* pair_bias_in;      /* +184 [H_s, L, L] BF16 (or [num_blocks, H_s, L, L]) */
  const uint8_t* seq_mask_u8;    /* +192 [L] U8 (nullable) */
  const uint8_t* pair_mask_2d_u8;/* +200 [L, L] U8 (nullable) */
  const void* slab;              /* +208 256B-aligned packed slab */
  uint64_t slab_bytes;           /* +216 */
  void* scratch;                 /* +224 256B-aligned transient scratch */
  uint64_t scratch_bytes;        /* +232 */
  void* cublas_ws;               /* +240 256B-aligned cuBLAS workspace */
  uint64_t cublas_ws_bytes;      /* +248 >= AFM_PF_CUBLAS_WS_BYTES */
  uint32_t flags;                /* +256 Reserved (must be 0) */
  uint32_t _pad1;                /* +260 (must be 0) */
} AfmPfDiffFwdArgs;

/* Additive Diffusion v2 args (272 bytes, strictly extends AfmPfDiffFwdArgs without breaking 264B callers). */
typedef struct AfmPfDiffFwdArgsV2 {
  AfmPfDiffFwdArgs base;            /* +0   base.struct_bytes == sizeof(AfmPfDiffFwdArgsV2) (272). */
  const float* pair_bias_scales_in; /* +264 Per-head scales [H_s] or [num_blocks, H_s] for DIFF_PRECOMP_E4M3_BIAS. */
} AfmPfDiffFwdArgsV2;

/* Arguments for afm_pf_pairformer_bwd (frozen-weight Pairformer input cotangents). */
typedef struct AfmPfPairformerBwdArgs {
  uint32_t struct_bytes;         /* +0 */
  uint32_t _pad0;                /* +4 (must be 0) */
  AfmPfConfig cfg;               /* +8 (144B) */
  const void* ds_out;            /* +152 [L, C_s] BF16 (nullable if C_s==0) */
  const void* dz_out;            /* +160 [L, L, C_z] BF16 */
  void* ds_in;                   /* +168 [L, C_s] BF16 (nullable if C_s==0) */
  void* dz_in;                   /* +176 [L, L, C_z] BF16 */
  const uint8_t* seq_mask_u8;    /* +184 [L] U8 (nullable) */
  const uint8_t* pair_mask_2d_u8;/* +192 [L, L] U8 (nullable) */
  const void* slab;              /* +200 256B-aligned packed slab */
  uint64_t slab_bytes;           /* +208 */
  const void* tape_in;           /* +216 256B-aligned saved forward tape */
  uint64_t tape_bytes;           /* +224 */
  void* scratch;                 /* +232 256B-aligned transient scratch */
  uint64_t scratch_bytes;        /* +240 */
  void* cublas_ws;               /* +248 256B-aligned cuBLAS workspace */
  uint64_t cublas_ws_bytes;      /* +256 >= AFM_PF_CUBLAS_WS_BYTES */
  uint32_t flags;                /* +264 Reserved (must be 0) */
  uint32_t _pad1;                /* +268 (must be 0) */
} AfmPfPairformerBwdArgs;

/* ============================================================================
 * C-ABI v2.2: BoltzGen primitives (MiniTriangularUpdate, Miniformer,
 * double-gated ConditionedTransitionBlock) & AtomWindowAttention V2.
 * ============================================================================ */

/* Allocation sizing result for BoltzGen ops (40 bytes, align 8). */
typedef struct AfmPfBoltzGenSizes {
  uint32_t struct_bytes;    /* +0  Must equal sizeof(AfmPfBoltzGenSizes) (40). */
  int32_t status;           /* +4  AfmPfStatus. */
  uint64_t scratch_bytes;   /* +8  256B-aligned transient scratch bytes. */
  uint64_t cublas_ws_bytes; /* +16 Required cuBLAS workspace bytes (32 MiB). */
  uint64_t reserved[2];     /* +24 Zero-initialized reserved space. */
} AfmPfBoltzGenSizes;

/* MiniTriangularUpdate configuration (64 bytes, align 8). */
typedef struct AfmPfBoltzGenMiniTriMulConfig {
  uint32_t struct_bytes;  /* +0  Must equal sizeof(AfmPfBoltzGenMiniTriMulConfig) (64). */
  uint32_t arch_id;       /* +4  One of {80, 86, 89, 90, 100, 120}. */
  uint32_t B;             /* +8  Batch count (>= 1). */
  uint32_t L;             /* +12 Sequence length [1..AFM_PF_MAX_L]. */
  uint32_t C_z;           /* +16 Pair channels (even, >= 4; fast path 64/128/256). */
  uint32_t C_mid;         /* +20 Concatenated dim (0 => C_z / 2; even >= 2). */
  uint8_t norm_kind;      /* +24 AfmPfNormKind. */
  uint8_t has_scale;      /* +25 */
  uint8_t has_offset;     /* +26 */
  uint8_t add_residual;   /* +27 */
  uint8_t has_post_ln;    /* +28 */
  uint8_t batched_masks;  /* +29 */
  uint8_t _pad[2];        /* +30 Must be 0. */
  float eps_in;           /* +32 */
  float eps_out;          /* +36 */
  float eps_post;         /* +40 */
  uint32_t _pad1;         /* +44 Must be 0. */
  uint64_t reserved[2];   /* +48 Must be 0. */
} AfmPfBoltzGenMiniTriMulConfig;

/* Arguments for afm_pf_boltzgen_mini_trimul_fwd (280 bytes, align 8). */
typedef struct AfmPfBoltzGenMiniTriMulArgs {
  uint32_t struct_bytes;              /* +0 */
  uint32_t _pad0;                     /* +4 */
  AfmPfBoltzGenMiniTriMulConfig cfg;  /* +8 (64B) */
  const float* ln_in_s;               /* +72 */
  const float* ln_in_b;               /* +80 */
  const void* w_pg_in;                /* +88 */
  const void* w_p_in;                 /* +96 */
  const void* w_g_in;                 /* +104 */
  const float* b_p_in;                /* +112 */
  const float* b_g_in;                /* +120 */
  const float* ln_out_s;              /* +128 */
  const float* ln_out_b;              /* +136 */
  const void* w_pg_out;               /* +144 */
  const void* w_p_out;                /* +152 */
  const void* w_g_out;                /* +160 */
  const float* b_p_out;               /* +168 */
  const float* b_g_out;               /* +176 */
  const float* ln_post_s;             /* +184 */
  const float* ln_post_b;             /* +192 */
  const void* z_in;                   /* +200 [B, L, L, C_z] BF16 */
  void* z_out;                        /* +208 [B, L, L, C_z] BF16 (may alias z_in) */
  const uint8_t* seq_mask_u8;         /* +216 */
  const uint8_t* pair_mask_2d;        /* +224 */
  void* scratch;                      /* +232 */
  void* cublas_ws;                    /* +240 */
  uint64_t scratch_bytes;             /* +248 */
  uint64_t cublas_ws_bytes;           /* +256 */
  uint64_t reserved[2];               /* +264 */
} AfmPfBoltzGenMiniTriMulArgs;

/* MiniformerModule / MiniformerNoSeqModule configuration (80 bytes, align 8). */
typedef struct AfmPfBoltzGenMiniformerConfig {
  uint32_t struct_bytes;   /* +0  Must equal sizeof(AfmPfBoltzGenMiniformerConfig) (80). */
  uint32_t arch_id;        /* +4 */
  uint32_t num_blocks;     /* +8  [1..AFM_PF_MAX_BLOCKS]. */
  uint32_t B;              /* +12 */
  uint32_t L;              /* +16 */
  uint32_t C_z;            /* +20 */
  uint32_t C_mid;          /* +24 0 => C_z / 2. */
  uint32_t C_s;            /* +28 0 when has_single == 0. */
  uint32_t H_s;            /* +32 */
  uint32_t D_s;            /* +36 */
  uint32_t H_z_trans;      /* +40 */
  uint32_t H_s_trans;      /* +44 */
  uint8_t has_single;      /* +48 1=MiniformerLayer, 0=MiniformerNoSeqLayer. */
  uint8_t has_s_to_z;      /* +49 */
  uint8_t has_s_post_norm; /* +50 */
  uint8_t has_z_post_norm; /* +51 */
  uint8_t batched_masks;   /* +52 */
  uint8_t norm_kind;       /* +53 */
  uint8_t has_scale;       /* +54 */
  uint8_t has_offset;      /* +55 */
  uint8_t is_swiglu;       /* +56 */
  uint8_t has_q_bias;      /* +57 */
  uint8_t has_go_bias;     /* +58 */
  uint8_t _pad[1];         /* +59 */
  float eps;               /* +60 */
  uint64_t reserved[2];    /* +64 */
} AfmPfBoltzGenMiniformerConfig;

/* Raw device pointers for one Miniformer / MiniformerNoSeq layer (384 bytes, align 8). */
typedef struct AfmPfBoltzGenMiniformerLayerRaw {
  uint32_t struct_bytes;     /* +0  Must equal sizeof(AfmPfBoltzGenMiniformerLayerRaw) (384). */
  uint32_t _pad0;            /* +4 */
  const void* s2z_w12;       /* +8 */
  const void* s2z_w1;        /* +16 */
  const void* s2z_w2;        /* +24 */
  const float* s2z_b1;       /* +32 */
  const float* s2z_b2;       /* +40 */
  const float* tm_ln_in_s;   /* +48 */
  const float* tm_ln_in_b;   /* +56 */
  const void* tm_w_pg_in;    /* +64 */
  const void* tm_w_p_in;     /* +72 */
  const void* tm_w_g_in;     /* +80 */
  const float* tm_b_p_in;    /* +88 */
  const float* tm_b_g_in;    /* +96 */
  const float* tm_ln_out_s;  /* +104 */
  const float* tm_ln_out_b;  /* +112 */
  const void* tm_w_pg_out;   /* +120 */
  const void* tm_w_p_out;    /* +128 */
  const void* tm_w_g_out;    /* +136 */
  const float* tm_b_p_out;   /* +144 */
  const float* tm_b_g_out;   /* +152 */
  const float* tz_ln_s;      /* +160 */
  const float* tz_ln_b;      /* +168 */
  const void* tz_w_ab;       /* +176 */
  const void* tz_w_out;      /* +184 */
  const float* tz_b1;        /* +192 */
  const float* tz_b2;        /* +200 */
  const float* apb_ln_s_s;   /* +208 */
  const float* apb_ln_s_b;   /* +216 */
  const float* apb_ln_z_s;   /* +224 */
  const float* apb_ln_z_b;   /* +232 */
  const void* apb_z_proj_w;  /* +240 */
  const void* apb_w_qkvg;    /* +248 */
  const float* apb_q_b;      /* +256 */
  const float* apb_g_b;      /* +264 */
  const void* apb_o_w;       /* +272 */
  const float* apb_o_b;      /* +280 */
  const float* ts_ln_s;      /* +288 */
  const float* ts_ln_b;      /* +296 */
  const void* ts_w_ab;       /* +304 */
  const void* ts_w_out;      /* +312 */
  const float* ts_b1;        /* +320 */
  const float* ts_b2;        /* +328 */
  const float* s_post_ln_s;  /* +336 */
  const float* s_post_ln_b;  /* +344 */
  const float* z_post_ln_s;  /* +352 */
  const float* z_post_ln_b;  /* +360 */
  uint64_t reserved[2];      /* +368 */
} AfmPfBoltzGenMiniformerLayerRaw;

/* Arguments for afm_pf_boltzgen_miniformer_fwd (192 bytes, align 8). */
typedef struct AfmPfBoltzGenMiniformerArgs {
  uint32_t struct_bytes;                         /* +0 */
  uint32_t _pad0;                                /* +4 */
  AfmPfBoltzGenMiniformerConfig cfg;             /* +8 (80B) */
  const AfmPfBoltzGenMiniformerLayerRaw* layers; /* +88 host array [cfg.num_blocks] */
  const void* s_in;                              /* +96 */
  const void* z_in;                              /* +104 */
  void* s_out;                                   /* +112 */
  void* z_out;                                   /* +120 */
  const uint8_t* seq_mask_u8;                    /* +128 */
  const uint8_t* pair_mask_2d;                   /* +136 */
  void* scratch;                                 /* +144 */
  void* cublas_ws;                               /* +152 */
  uint64_t scratch_bytes;                        /* +160 */
  uint64_t cublas_ws_bytes;                      /* +168 */
  uint64_t reserved[2];                          /* +176 */
} AfmPfBoltzGenMiniformerArgs;

/* Double-gated ConditionedTransitionBlock configuration (64 bytes, align 8). */
typedef struct AfmPfBoltzGenCondTransConfig {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmPfBoltzGenCondTransConfig) (64). */
  uint32_t arch_id;      /* +4 */
  uint64_t num_tokens;   /* +8 */
  uint32_t C_a;          /* +16 */
  uint32_t C_cond;       /* +20 0 => C_a. */
  uint32_t H;            /* +24 */
  uint8_t has_post_ln;   /* +28 */
  uint8_t _pad[3];       /* +29 */
  float eps_a;           /* +32 */
  float eps_s;           /* +36 */
  float eps_post;        /* +40 */
  uint32_t _pad1;        /* +44 */
  uint64_t reserved[2];  /* +48 */
} AfmPfBoltzGenCondTransConfig;

/* Arguments for afm_pf_boltzgen_cond_trans_fwd (256 bytes, align 8). */
typedef struct AfmPfBoltzGenCondTransArgs {
  uint32_t struct_bytes;             /* +0 */
  uint32_t _pad0;                    /* +4 */
  AfmPfBoltzGenCondTransConfig cfg;  /* +8 (64B) */
  const float* adaln_s_ln_s;         /* +72 */
  const void* w_adaln_sb;            /* +80 */
  const void* adaln_scale_w;         /* +88 */
  const float* adaln_scale_b;        /* +96 */
  const void* adaln_bias_w;          /* +104 */
  const void* w_ugv;                 /* +112 */
  const void* w_swish;               /* +120 */
  const void* w_ab;                  /* +128 */
  const void* w_ba;                  /* +136 */
  const void* og_w;                  /* +144 */
  const float* og_b;                 /* +152 */
  const float* post_ln_s;            /* +160 */
  const float* post_ln_b;            /* +168 */
  const void* a_in;                  /* +176 [num_tokens, C_a] BF16 */
  const void* s_cond;                /* +184 [num_tokens, C_cond] BF16 (RAW!) */
  const void* res_in;                /* +192 nullable */
  void* a_out;                       /* +200 [num_tokens, C_a] BF16 */
  void* scratch;                     /* +208 */
  void* cublas_ws;                   /* +216 */
  uint64_t scratch_bytes;            /* +224 */
  uint64_t cublas_ws_bytes;          /* +232 */
  uint64_t reserved[2];              /* +240 */
} AfmPfBoltzGenCondTransArgs;

/* Arguments for afm_pf_atom_window_attn_fwd (256 bytes, align 8). */
typedef struct AfmPfAtomWindowAttnArgs {
  uint32_t struct_bytes;          /* +0 */
  uint32_t arch_id;               /* +4 */
  uint32_t B;                     /* +8 */
  uint32_t N_atoms;               /* +12 */
  uint32_t W;                     /* +16 0 => ceil(N_atoms / 32). */
  uint32_t H;                     /* +20 */
  uint32_t D;                     /* +24 */
  uint32_t C_atompair;            /* +28 */
  uint32_t C_atom;                /* +32 */
  uint8_t norm_z_kind;            /* +36 */
  uint8_t norm_z_scale;           /* +37 */
  uint8_t norm_z_offset;          /* +38 */
  uint8_t clamp_k_window;         /* +39 */
  uint8_t has_gate;               /* +40 */
  uint8_t packed_qkvg;            /* +41 */
  uint8_t share_4win;             /* +42 0=auto, 1=force 4-win K/V share, 2=single-win. */
  uint8_t _pad[1];                /* +43 */
  float eps_z;                    /* +44 */
  float scale_override;           /* +48 */
  float mask_bias;                /* +52 */
  uint64_t op_flags;              /* +56 AFM_PF_OP_COMP_HBM_STORAGE enables packed 512B/atom E4M3. */
  const float* ln_z_s;            /* +64 */
  const float* ln_z_b;            /* +72 */
  const void* z_proj_w;           /* +80 */
  const float* z_proj_b;          /* +88 */
  const void* w_qkvg;             /* +96 */
  const float* q_b;               /* +104 */
  const float* g_b;               /* +112 */
  const void* o_w;                /* +120 */
  const float* o_b;               /* +128 */
  const void* a_in;               /* +136 */
  const void* z_atom_in;          /* +144 */
  const void* atom_pair_bias_in;  /* +152 */
  const int32_t* q_window_start;  /* +160 */
  const int32_t* k_window_start;  /* +168 */
  const uint8_t* atom_mask_u8;    /* +176 */
  void* a_out;                    /* +184 */
  void* save_bias_out;            /* +192 */
  float* save_lse_out;            /* +200 */
  void* scratch;                  /* +208 */
  void* cublas_ws;                /* +216 */
  uint64_t scratch_bytes;         /* +224 */
  uint64_t cublas_ws_bytes;       /* +232 */
  uint64_t reserved[2];           /* +240 */
} AfmPfAtomWindowAttnArgs;

/* ============================================================================
 * Wave 11 C-ABI v2.2 Diffusion & Atom-Stack Extensions
 * ============================================================================ */

/* Arguments for afm_pf_diff_precompute_biases (160 bytes, align 8).
 *   src_layout_mode:
 *     0 = project z_in [L, L, C_z] BF16 via per-block norm + z_proj_w[num_blocks]
 *     1 = unpack channels-last packed_bias_in [L, L, num_blocks*H_s] BF16 -> [num_blocks, H_s, L, L]
 *     2 = copy/fold/quantize already-laid-out packed_bias_in [num_blocks, H_s, L, L] BF16
 *   Optional extra_attn_bias [L, L] (BF16 or FP32) is broadcast across all blocks & heads.
 *   Optional seq_mask_u8 [L] / pair_mask_2d_u8 [L, L] are folded via mask_bias (0.0f => -1e9f). */
typedef struct AfmPfDiffPrecomputeBiasArgs {
  uint32_t struct_bytes;            /* +0  Must equal sizeof(AfmPfDiffPrecomputeBiasArgs) (160). */
  uint32_t arch_id;                 /* +4  One of {80, 86, 89, 90, 100, 120}. */
  uint32_t num_blocks;              /* +8  [1..AFM_PF_MAX_BLOCKS]. */
  uint32_t L;                       /* +12 [1..AFM_PF_MAX_L]. */
  uint32_t C_z;                     /* +16 Pair channels (0 permitted iff src_layout_mode != 0). */
  uint32_t H_s;                     /* +20 Attention heads [1..64]. */
  uint8_t norm_z_kind;              /* +24 AfmPfNormKind. */
  uint8_t norm_z_scale;             /* +25 0 or 1. */
  uint8_t norm_z_offset;            /* +26 0 or 1. */
  uint8_t out_is_e4m3;              /* +27 0=BF16 [num_blocks, H_s, L, L], 1=E4M3FN + scales_out. */
  uint8_t src_layout_mode;          /* +28 0=project z_in, 1=unpack [L,L,num_blocks*H_s], 2=copy [B,H,L,L]. */
  uint8_t extra_bias_is_bf16;       /* +29 0=FP32, 1=BF16. */
  uint8_t _pad[2];                  /* +30 Must be 0. */
  float eps_z;                      /* +32 Norm epsilon (>0, finite). */
  float mask_bias;                  /* +36 Mask fill value (0.0f => -1e9f). */
  const void* z_in;                 /* +40 [L, L, C_z] BF16 (required iff src_layout_mode == 0). */
  const void* packed_bias_in;       /* +48 BF16 bias tensor (required iff src_layout_mode != 0). */
  const float* const* ln_z_s_ptrs;  /* +56 Host array [num_blocks] (nullable). */
  const float* const* ln_z_b_ptrs;  /* +64 Host array [num_blocks] (nullable). */
  const void* const* z_proj_w_ptrs; /* +72 Host array [num_blocks] BF16 [H_s, C_z] (req iff mode==0). */
  const float* const* z_proj_b_ptrs;/* +80 Host array [num_blocks] FP32 (nullable). */
  const void* extra_attn_bias;      /* +88 Optional [L, L] BF16/FP32 broadcast across blocks & heads. */
  const uint8_t* seq_mask_u8;       /* +96 Optional [L] U8 key mask. */
  const uint8_t* pair_mask_2d_u8;   /* +104 Optional [L, L] U8 pair mask. */
  void* all_pair_bias_out;          /* +112 [num_blocks, H_s, L, L] BF16 or E4M3FN uint8. */
  float* scales_out;                /* +120 [num_blocks, H_s] FP32 (required iff out_is_e4m3 != 0). */
  void* bf16_scratch;               /* +128 Optional [H_s, L, L] BF16 scratch (zero-alloc). */
  uint64_t bf16_scratch_bytes;      /* +136 Bytes available in bf16_scratch. */
  uint64_t reserved[2];             /* +144 Must be 0. */
} AfmPfDiffPrecomputeBiasArgs;

/* Arguments for afm_pf_kabsch_align_fwd (72 bytes, align 8).
 * Sync-free 1-CTA FP64-register 3x3 Jacobi Kabsch SVD rigid alignment:
 *   x_aligned[b, i] = R_b * (x_src[b, i] - p_bar_b) + q_bar_b,  det(R_b) = +1.
 * Alias-safe for x_aligned == x_src or x_aligned == x_tgt; 100% CUDA-Graph capture safe. */
typedef struct AfmPfKabschAlignArgs {
  uint32_t struct_bytes;  /* +0  Must equal sizeof(AfmPfKabschAlignArgs) (72). */
  uint32_t arch_id;       /* +4  One of {80, 86, 89, 90, 100, 120}. */
  uint32_t B;             /* +8  Batch size [1..AFM_PF_MAX_BATCH]. */
  uint32_t N;             /* +12 Point count per sample (>= 1). */
  uint32_t flags;         /* +16 Reserved (must be 0). */
  uint32_t _pad0;         /* +20 Must be 0. */
  const float* x_src;     /* +24 [B, N, 3] FP32 source coordinates. */
  const float* x_tgt;     /* +32 [B, N, 3] FP32 target coordinates. */
  const float* weights;   /* +40 Optional [B, N] FP32 weights (nullable => uniform 1.0f). */
  float* x_aligned;       /* +48 [B, N, 3] FP32 aligned output (may alias x_src or x_tgt). */
  uint64_t reserved[2];   /* +56 Must be 0. */
} AfmPfKabschAlignArgs;

/* Arguments for afm_pf_diff_edm_step_update (136 bytes, align 8).
 * Wraps device-side Threefry-2x32 Box-Muller EDM step update (+ optional step_idx advance). */
typedef struct AfmPfDiffEdmStepArgs {
  uint32_t struct_bytes;        /* +0   Must equal sizeof(AfmPfDiffEdmStepArgs) (136). */
  uint32_t arch_id;             /* +4   One of {80, 86, 89, 90, 100, 120}. */
  uint64_t num_elems;           /* +8   Total FP32 elements (e.g. B * N_atoms * 3). */
  uint32_t num_steps;           /* +16  Total denoising steps. */
  uint32_t phase;               /* +20  0=PRE_NOISE, 1=POST_EULER, 2=INIT_NOISE. */
  uint32_t step_idx_imm;        /* +24  Used iff step_idx_ptr == NULL. */
  uint32_t advance_step_idx;    /* +28  1 to advance *step_idx_ptr mod num_steps after update. */
  uint32_t seed_k0;             /* +32  Threefry-2x32 key word 0. */
  uint32_t seed_k1;             /* +36  Threefry-2x32 key word 1. */
  float step_scale;             /* +40  Euler step scale (used iff step_scale_ptr == NULL). */
  float noise_scale;            /* +44  Noise scale (used iff noise_scale_ptr == NULL). */
  const float* step_scale_ptr;  /* +48  Optional device scalar override. */
  const float* noise_scale_ptr; /* +56  Optional device scalar override. */
  uint32_t* step_idx_ptr;       /* +64  Optional device step counter [0..num_steps-1]. */
  const float* sigmas;          /* +72  [num_steps + 1] FP32 device schedule. */
  const float* gammas;          /* +80  Optional [num_steps] FP32 device schedule. */
  const float* x_a;             /* +88  x_in (PRE_NOISE) or x_hat (POST_EULER). */
  const float* x_b;             /* +96  x_denoised (POST_EULER). */
  float* x_out;                 /* +104 Output coords (may alias x_a). */
  float* t_hat_out;             /* +112 Optional device scalar t_hat output. */
  uint64_t reserved[2];         /* +120 Must be 0. */
} AfmPfDiffEdmStepArgs;

/* Additive EDM step update v2 args (168 bytes, strictly extends AfmPfDiffEdmStepArgs).
 * Supports caller-supplied noise[num_elems], gamma0/gamma_min churn, and gamma_policy. */
typedef struct AfmPfDiffEdmStepArgsV2 {
  AfmPfDiffEdmStepArgs base;  /* +0   base.struct_bytes == sizeof(AfmPfDiffEdmStepArgsV2) (168). */
  const float* noise;         /* +136 Optional [num_elems] FP32 Gaussian noise override. */
  float gamma0;               /* +144 Churn gamma when gammas==NULL and sigma > gamma_min. */
  float gamma_min;            /* +148 Minimum sigma threshold for gamma0 churn. */
  uint32_t gamma_policy;      /* +152 AfmEdmGammaPolicy (0=CURRENT, 1=NEXT). */
  uint32_t _pad_v2;           /* +156 Must be 0. */
  uint64_t reserved_v2;       /* +160 Must be 0. */
} AfmPfDiffEdmStepArgsV2;

/* Wave 13 split EDM V2 PRE args (168 bytes, align 8).
 * Capture-safe SE(3) centering/augmentation + EDM noise injection + optional c_in scaling.
 * When center==0 and aug_rot==NULL and aug_trans==NULL, x_aug_out matches
 * afm_pf_diff_edm_step_update (V2 PRE_NOISE) bitwise. */
typedef struct AfmPfDiffEdmPreV2Args {
  uint32_t struct_bytes;        /* +0   Must equal sizeof(AfmPfDiffEdmPreV2Args) (168). */
  uint32_t arch_id;             /* +4   One of {80, 86, 89, 90, 100, 120}. */
  uint64_t num_elems;           /* +8   Total FP32 elements (B * N_atoms * 3 when SE(3) active). */
  uint32_t num_steps;           /* +16  Total denoising steps (>= 1). */
  uint32_t step_idx_imm;        /* +20  Used iff step_idx_ptr == NULL. */
  uint32_t seed_k0;             /* +24  Threefry-2x32 key word 0. */
  uint32_t seed_k1;             /* +28  Threefry-2x32 key word 1. */
  float noise_scale;            /* +32  Noise scale (0.0f disables noise injection). */
  float gamma0;                 /* +36  Churn gamma when gammas==NULL and sigma > gamma_min. */
  float gamma_min;              /* +40  Minimum sigma threshold for gamma0 churn. */
  uint32_t gamma_policy;        /* +44  AfmEdmGammaPolicy (0=CURRENT, 1=NEXT). */
  uint32_t B;                   /* +48  Batch size (required when center/aug_rot/aug_trans active). */
  uint32_t N_atoms;             /* +52  Atoms per sample (required when center/aug_rot/aug_trans active). */
  uint32_t flags;               /* +56  Bitwise OR of AFM_EDM_PRE_*. */
  float sigma_data;             /* +60  Data std for c_in = rsqrt(t_hat^2 + sigma_data^2) (>= 0). */
  const uint32_t* step_idx_ptr; /* +64  Optional device step counter [0..num_steps-1]. */
  const float* sigmas;          /* +72  [num_steps + 1] FP32 device schedule. */
  const float* gammas;          /* +80  Optional [num_steps] FP32 device schedule. */
  const float* x_in;            /* +88  [num_elems] FP32 input coords. */
  const float* noise;           /* +96  Optional [num_elems] FP32 Gaussian noise override. */
  const float* aug_rot;         /* +104 Optional [B, 3, 3] FP32 SE(3) rotation (applied as x @ R^T). */
  const float* aug_trans;       /* +112 Optional [B, 3] FP32 SE(3) translation. */
  const float* atom_weights;    /* +120 Optional [B, N_atoms] FP32 weights for centroid. */
  float* x_aug_out;             /* +128 [num_elems] FP32 augmented+noised coords (x_hat). */
  float* x_noisy_in_out;        /* +136 Optional [num_elems] FP32 (c_in * x_hat if SCALE_C_IN else x_hat). */
  float* t_hat_out;             /* +144 Optional [1] FP32 device scalar t_hat. */
  uint64_t reserved[2];         /* +152 Must be 0. */
} AfmPfDiffEdmPreV2Args;

/* Wave 13 split EDM V2 POST args (144 bytes, align 8).
 * Capture-safe optional Kabsch alignment (x_denoised -> x_aug) + Euler update
 * (strictly matching afm_pf_diff_edm_step_update V2 POST_EULER math) + optional step_idx advance. */
typedef struct AfmPfDiffEdmPostV2Args {
  uint32_t struct_bytes;        /* +0   Must equal sizeof(AfmPfDiffEdmPostV2Args) (144). */
  uint32_t arch_id;             /* +4   One of {80, 86, 89, 90, 100, 120}. */
  uint64_t num_elems;           /* +8   Total FP32 elements (B * N_atoms * 3 when Kabsch active). */
  uint32_t num_steps;           /* +16  Total denoising steps (>= 1). */
  uint32_t step_idx_imm;        /* +20  Used iff step_idx_ptr == NULL. */
  uint32_t advance_step_idx;    /* +24  1 to advance *step_idx_ptr mod num_steps after update. */
  uint32_t gamma_policy;        /* +28  AfmEdmGammaPolicy (0=CURRENT, 1=NEXT). */
  float step_scale;             /* +32  Euler step scale. */
  float gamma0;                 /* +36  Churn gamma when gammas==NULL and sigma > gamma_min. */
  float gamma_min;              /* +40  Minimum sigma threshold for gamma0 churn. */
  uint32_t B;                   /* +44  Batch size (required iff AFM_EDM_POST_KABSCH set). */
  uint32_t N_atoms;             /* +48  Atoms per sample (required iff AFM_EDM_POST_KABSCH set). */
  uint32_t flags;               /* +52  Bitwise OR of AFM_EDM_POST_*. */
  uint32_t* step_idx_ptr;       /* +56  Optional device step counter [0..num_steps-1]. */
  const float* sigmas;          /* +64  [num_steps + 1] FP32 device schedule. */
  const float* gammas;          /* +72  Optional [num_steps] FP32 device schedule. */
  const float* x_aug;           /* +80  [num_elems] FP32 augmented+noised coords (x_hat). */
  const float* x_denoised;      /* +88  [num_elems] FP32 denoiser prediction. */
  const float* align_weights;   /* +96  Optional [B, N_atoms] FP32 weights for Kabsch. */
  float* x_aligned_ws;          /* +104 [num_elems] FP32 scratch (required iff AFM_EDM_POST_KABSCH set). */
  float* x_out;                 /* +112 [num_elems] FP32 updated coords (may alias x_aug). */
  float* t_hat_out;             /* +120 Optional [1] FP32 device scalar t_hat. */
  uint64_t reserved[2];         /* +128 Must be 0. */
} AfmPfDiffEdmPostV2Args;

/* Immutable raw-Z bias projection descriptor v2 (96 bytes, align 8).
 * Decouples raw pair-bias projection weights from the C_z==0 precomputed runtime slab. */
typedef struct AfmPfBiasProjectionV2 {
  uint32_t struct_bytes;     /* +0  = 96 */
  uint32_t version;          /* +4  = 2 */
  uint32_t arch_id;          /* +8  One of {80, 86, 89, 90, 100, 120}. */
  uint32_t num_blocks;       /* +12 [1..AFM_PF_MAX_BLOCKS]. */
  uint32_t C_z;              /* +16 Pair channels (> 0). */
  uint32_t H_s;              /* +20 Attention heads [1..64]. */
  uint32_t flags;            /* +24 Bitwise OR of AFM_PF_ZP_*. */
  uint32_t norm_kind;        /* +28 AfmPfNormKind. */
  float eps_z;               /* +32 Norm epsilon (>0, finite). */
  uint32_t reserved0;        /* +36 Must be 0. */
  const void* projection;    /* +40 256B-aligned packed immutable projection slab. */
  uint64_t projection_bytes; /* +48 Bytes allocated for projection slab. */
  uint64_t block_stride;     /* +56 Per-block stride inside projection slab (256B aligned). */
  uint64_t generation;       /* +64 Caller-tracked immutable weight generation id. */
  uint64_t reserved[3];      /* +72 Must be 0. */
} AfmPfBiasProjectionV2;

/* Arguments for afm_pf_bias_projection_pack_v2 (72 bytes, align 8). */
typedef struct AfmPfBiasProjPackArgsV2 {
  uint32_t struct_bytes;             /* +0  = 72 */
  uint32_t blk_idx;                  /* +4  [0..desc->num_blocks-1]. */
  const AfmPfBiasProjectionV2* desc; /* +8  Descriptor (projection/bytes/stride optional if out_slab given). */
  const float* ln_z_s;               /* +16 Optional [C_z] FP32 (required iff AFM_PF_ZP_SCALE). */
  const float* ln_z_b;               /* +24 Optional [C_z] FP32 (required iff AFM_PF_ZP_OFFSET). */
  const void* z_proj_w;              /* +32 [H_s, C_z] BF16 (required). */
  const float* z_proj_b;             /* +40 Optional [H_s] FP32 (required iff AFM_PF_ZP_PROJ_BIAS). */
  void* out_slab;                    /* +48 256B-aligned output projection slab. */
  uint64_t out_slab_bytes;           /* +56 >= projection_bytes. */
  uint64_t reserved;                 /* +64 Must be 0. */
} AfmPfBiasProjPackArgsV2;

/* Arguments for afm_pf_atom_transformer_fwd (216 bytes, align 8).
 * Multi-block AF3 32x128 AtomTransformer stack (Boltz-2, BoltzGen, Protenix, OpenDDE, OF3, ProMera-2).
 * Supports AFM_PF_OP_ATOM_KV_CHAINED (Protenix/OpenDDE), AFM_PF_OP_ATOM_KV_PARALLEL (OF3),
 * AFM_PF_OP_BOLTZGEN_DOUBLE_GATE, AFM_PF_OP_DIFF_QK_NORM, AFM_PF_OP_DIFF_POST_LNORM,
 * AFM_PF_OP_DIFF_SWIGLU_SWAP_AB, and optional 3D RoPE cos/sin. */
typedef struct AfmPfAtomTransformerFwdArgs {
  uint32_t struct_bytes;          /* +0   Must equal sizeof(AfmPfAtomTransformerFwdArgs) (216). */
  uint32_t arch_id;               /* +4   One of {80, 86, 89, 90, 100, 120}. */
  uint32_t num_blocks;            /* +8   [1..AFM_PF_MAX_BLOCKS]. */
  uint32_t B;                     /* +12  Diffusion samples [1..AFM_PF_MAX_BATCH]. */
  uint32_t N_atoms;               /* +16  Total atom count (>= 1). */
  uint32_t W;                     /* +20  Window count (0 => ceil(N_atoms / 32)). */
  uint32_t H;                     /* +24  Attention heads (>= 1). */
  uint32_t D;                     /* +28  Head dim (<= 64; TC fast path 32, padded 36->48/64). */
  uint32_t C_atom;                /* +32  Atom activation width (== H * D). */
  uint32_t C_cond;                /* +36  Atom conditioning width (0 => C_atom). */
  uint32_t C_atompair;            /* +40  Atom-pair channel width (0 when bias precomputed). */
  uint32_t F_atom;                /* +44  FFN hidden width (e.g. 2 * C_atom). */
  uint64_t op_flags;              /* +48  Bitwise OR of AFM_PF_OP_*. */
  uint8_t norm_kind;              /* +56  AfmPfNormKind. */
  uint8_t clamp_k_window;         /* +57  0=centered masked, 1=clamped. */
  uint8_t share_4win;             /* +58  0=auto, 1=force 4-win K/V share, 2=single-win. */
  uint8_t cond_broadcast_b;       /* +59  1 if s_cond is [N_atoms, C_cond] broadcast over B. */
  float eps_a;                    /* +60  Activation norm epsilon (>0). */
  float eps_s;                    /* +64  Conditioning norm epsilon (>0). */
  float eps_post;                 /* +68  Optional post-LN epsilon (>0). */
  float scale_override;           /* +72  0.0f => 1/sqrt(D). */
  float mask_bias;                /* +76  0.0f => -1e9f. */
  const void* a_in;               /* +80  [B, N_atoms, C_atom] BF16. */
  const void* s_cond;             /* +88  [B or 1, N_atoms, C_cond] BF16. */
  const void* atom_pair_bias_in;  /* +96  [num_blocks, W, H, 32, 128] BF16. */
  const int32_t* q_window_start;  /* +104 Optional [W] I32. */
  const int32_t* k_window_start;  /* +112 Optional [W] I32. */
  const uint8_t* atom_mask_u8;    /* +120 Optional [N_atoms] U8. */
  const void* rope_cos;           /* +128 Optional [B or 1, N_atoms, D/2] or [N_atoms, D]. */
  const void* rope_sin;           /* +136 Optional [B or 1, N_atoms, D/2] or [N_atoms, D]. */
  const void* slab;               /* +144 256B-aligned packed atom-stack weight slab. */
  uint64_t slab_bytes;            /* +152 */
  void* a_out;                    /* +160 [B, N_atoms, C_atom] BF16 (may alias a_in). */
  void* scratch;                  /* +168 256B-aligned transient scratch. */
  uint64_t scratch_bytes;         /* +176 */
  void* cublas_ws;                /* +184 256B-aligned cuBLAS workspace. */
  uint64_t cublas_ws_bytes;       /* +192 >= AFM_PF_CUBLAS_WS_BYTES. */
  uint64_t reserved[2];           /* +200 Must be 0. */
} AfmPfAtomTransformerFwdArgs;

/* Arguments for afm_pf_atom_swa_transformer_fwd (184 bytes, align 8).
 * Biohub/HF ESMFold2 +/-64 sliding-window attention + 3D RoPE + QK-RMSNorm + 6-way DiT modulation. */
typedef struct AfmPfAtomSwaFwdArgs {
  uint32_t struct_bytes;        /* +0   Must equal sizeof(AfmPfAtomSwaFwdArgs) (184). */
  uint32_t arch_id;             /* +4   One of {80, 86, 89, 90, 100, 120}. */
  uint32_t num_blocks;          /* +8   [1..AFM_PF_MAX_BLOCKS]. */
  uint32_t B;                   /* +12  Diffusion samples [1..AFM_PF_MAX_BATCH]. */
  uint32_t N_atoms;             /* +16  Total atom count (>= 1). */
  uint32_t H;                   /* +20  Attention heads (>= 1). */
  uint32_t D;                   /* +24  Head dim (<= 64; optimized for 32). */
  uint32_t half_window;         /* +28  Sliding-window radius (0 => 64u for +/-64 SWA). */
  uint32_t C_atom;              /* +32  Atom activation width (== H * D). */
  uint32_t C_cond;              /* +36  Raw conditioning width (0 => C_atom). */
  uint32_t F_atom;              /* +40  SwiGLU hidden width (e.g. 2 * C_atom). */
  uint32_t _pad0;               /* +44  Must be 0. */
  uint64_t op_flags;            /* +48  Bitwise OR of AFM_PF_OP_*. */
  float eps_a;                  /* +56  RMSNorm epsilon (>0). */
  float eps_qk;                 /* +60  QK-RMSNorm epsilon (>0). */
  float scale_override;         /* +64  0.0f => 1/sqrt(D). */
  uint8_t mod_is_precomputed;   /* +68  1 if c_cond_or_mod holds [num_blocks, B or 1, N_atoms, 6*C_atom]. */
  uint8_t cond_broadcast_b;     /* +69  1 if conditioning/mod is broadcast across B samples. */
  uint8_t _pad1[2];             /* +70  Must be 0. */
  const void* a_in;             /* +72  [B, N_atoms, C_atom] BF16. */
  const void* c_cond_or_mod;    /* +80  Raw c_l or precomputed 6-way DiT modulation BF16. */
  const void* rope_cos;         /* +88  [B or 1, N_atoms, D/2] or [N_atoms, D] FP32/BF16. */
  const void* rope_sin;         /* +96  [B or 1, N_atoms, D/2] or [N_atoms, D] FP32/BF16. */
  const uint8_t* atom_mask_u8;  /* +104 Optional [N_atoms] U8. */
  const void* slab;             /* +112 256B-aligned packed SWA atom-stack weight slab. */
  uint64_t slab_bytes;          /* +120 */
  void* a_out;                  /* +128 [B, N_atoms, C_atom] BF16 (may alias a_in). */
  void* scratch;                /* +136 256B-aligned transient scratch. */
  uint64_t scratch_bytes;       /* +144 */
  void* cublas_ws;              /* +152 256B-aligned cuBLAS workspace. */
  uint64_t cublas_ws_bytes;     /* +160 >= AFM_PF_CUBLAS_WS_BYTES. */
  uint64_t reserved[2];         /* +168 [0]=optional AFM_PF_SWA_EXT_* bitmask; [1] must be 0. */
} AfmPfAtomSwaFwdArgs;

/* Inline helpers for AfmPfAtomSwaFwdArgs & AfmPfAtomTransformerFwdArgs (zero ABI size change). */
static inline void afm_pf_swa_set_ext(
    AfmPfAtomSwaFwdArgs* args,
    uint8_t rope_dtype,
    uint8_t rope_layout,
    uint8_t rope_broadcast_b,
    uint8_t has_gate,
    uint8_t mod_silu,
    uint8_t qk_norm,
    uint8_t mask_batch,
    uint8_t zero_invalid_q) {
  if (!args) return;
  args->_pad1[0] = rope_dtype;
  args->_pad1[1] = rope_layout;
  args->reserved[0] = AFM_PF_SWA_EXT_ACTIVE |
                      (rope_broadcast_b ? AFM_PF_SWA_EXT_ROPE_BCAST : 0ULL) |
                      (has_gate ? AFM_PF_SWA_EXT_HAS_GATE : 0ULL) |
                      (mod_silu ? AFM_PF_SWA_EXT_MOD_SILU : 0ULL) |
                      (qk_norm ? AFM_PF_SWA_EXT_QK_NORM : 0ULL) |
                      (mask_batch ? AFM_PF_SWA_EXT_MASK_BATCH : 0ULL) |
                      (zero_invalid_q ? AFM_PF_SWA_EXT_ZERO_INVALID_Q : 0ULL);
}

static inline uint8_t afm_pf_swa_get_rope_dtype(const AfmPfAtomSwaFwdArgs* args) {
  return args ? args->_pad1[0] : 0u;
}

static inline uint8_t afm_pf_swa_get_rope_layout(const AfmPfAtomSwaFwdArgs* args) {
  return args ? args->_pad1[1] : 0u;
}

static inline uint8_t afm_pf_swa_get_rope_broadcast_b(const AfmPfAtomSwaFwdArgs* args) {
  if (!args) return 0u;
  if ((args->reserved[0] & AFM_PF_SWA_EXT_ACTIVE) != 0ULL) {
    return (args->reserved[0] & AFM_PF_SWA_EXT_ROPE_BCAST) != 0ULL ? 1u : 0u;
  }
  return args->cond_broadcast_b;
}

static inline uint8_t afm_pf_swa_get_has_gate(const AfmPfAtomSwaFwdArgs* args) {
  if (!args || (args->reserved[0] & AFM_PF_SWA_EXT_ACTIVE) == 0ULL) return 0u;
  return (args->reserved[0] & AFM_PF_SWA_EXT_HAS_GATE) != 0ULL ? 1u : 0u;
}

static inline uint8_t afm_pf_swa_get_mod_silu(const AfmPfAtomSwaFwdArgs* args) {
  if (!args || (args->reserved[0] & AFM_PF_SWA_EXT_ACTIVE) == 0ULL) return 0u;
  return (args->reserved[0] & AFM_PF_SWA_EXT_MOD_SILU) != 0ULL ? 1u : 0u;
}

static inline uint8_t afm_pf_swa_get_qk_norm(const AfmPfAtomSwaFwdArgs* args) {
  if (!args) return 0u;
  if ((args->reserved[0] & AFM_PF_SWA_EXT_ACTIVE) != 0ULL) {
    return (args->reserved[0] & AFM_PF_SWA_EXT_QK_NORM) != 0ULL ? 1u : 0u;
  }
  return ((args->op_flags & AFM_PF_OP_DIFF_QK_NORM) != 0ULL) ? 1u : 0u;
}

static inline uint8_t afm_pf_swa_get_mask_batch(const AfmPfAtomSwaFwdArgs* args) {
  if (!args || (args->reserved[0] & AFM_PF_SWA_EXT_ACTIVE) == 0ULL) return 0u;
  return (args->reserved[0] & AFM_PF_SWA_EXT_MASK_BATCH) != 0ULL ? 1u : 0u;
}

static inline uint8_t afm_pf_swa_get_zero_invalid_q(const AfmPfAtomSwaFwdArgs* args) {
  if (!args || (args->reserved[0] & AFM_PF_SWA_EXT_ACTIVE) == 0ULL) return 0u;
  return (args->reserved[0] & AFM_PF_SWA_EXT_ZERO_INVALID_Q) != 0ULL ? 1u : 0u;
}

static inline void afm_pf_swa_set_zero_invalid_attn_only(
    AfmPfAtomSwaFwdArgs* args, uint8_t v) {
  if (!args) return;
  if (v) {
    if ((args->reserved[0] & AFM_PF_SWA_EXT_ACTIVE) == 0ULL) {
      if (args->cond_broadcast_b) {
        args->reserved[0] |= AFM_PF_SWA_EXT_ROPE_BCAST;
      }
      if ((args->op_flags & AFM_PF_OP_DIFF_QK_NORM) != 0ULL) {
        args->reserved[0] |= AFM_PF_SWA_EXT_QK_NORM;
      }
    }
    args->reserved[0] |= AFM_PF_SWA_EXT_ACTIVE | AFM_PF_SWA_EXT_ZERO_INVALID_ATTN_ONLY;
  } else {
    args->reserved[0] &= ~AFM_PF_SWA_EXT_ZERO_INVALID_ATTN_ONLY;
  }
}

static inline uint8_t afm_pf_swa_get_zero_invalid_attn_only(const AfmPfAtomSwaFwdArgs* args) {
  if (!args || (args->reserved[0] & AFM_PF_SWA_EXT_ACTIVE) == 0ULL) return 0u;
  return (args->reserved[0] & AFM_PF_SWA_EXT_ZERO_INVALID_ATTN_ONLY) != 0ULL ? 1u : 0u;
}

static inline void afm_pf_atom_set_ext(
    AfmPfAtomTransformerFwdArgs* args,
    uint8_t bias_shared,
    uint8_t mask_batch,
    uint8_t zero_invalid_q) {
  if (!args) return;
  args->reserved[0] = AFM_PF_ATOM_EXT_ACTIVE |
                      (bias_shared ? AFM_PF_ATOM_EXT_BIAS_SHARED : 0ULL) |
                      (mask_batch ? AFM_PF_ATOM_EXT_MASK_BATCH : 0ULL) |
                      (zero_invalid_q ? AFM_PF_ATOM_EXT_ZERO_INVALID_Q : 0ULL);
}

static inline uint8_t afm_pf_atom_get_bias_shared(const AfmPfAtomTransformerFwdArgs* args) {
  if (!args || (args->reserved[0] & AFM_PF_ATOM_EXT_ACTIVE) == 0ULL) return 0u;
  return (args->reserved[0] & AFM_PF_ATOM_EXT_BIAS_SHARED) != 0ULL ? 1u : 0u;
}

static inline uint8_t afm_pf_atom_get_mask_batch(const AfmPfAtomTransformerFwdArgs* args) {
  if (!args || (args->reserved[0] & AFM_PF_ATOM_EXT_ACTIVE) == 0ULL) return 0u;
  return (args->reserved[0] & AFM_PF_ATOM_EXT_MASK_BATCH) != 0ULL ? 1u : 0u;
}

static inline uint8_t afm_pf_atom_get_zero_invalid_q(const AfmPfAtomTransformerFwdArgs* args) {
  if (!args || (args->reserved[0] & AFM_PF_ATOM_EXT_ACTIVE) == 0ULL) return 0u;
  return (args->reserved[0] & AFM_PF_ATOM_EXT_ZERO_INVALID_Q) != 0ULL ? 1u : 0u;
}

/* Wave 12 Atom V2 standalone descriptor/layout/call ABI (exact 256B header magic "ATM2"). */
#define AFM_PF_ATOM_V2_MAGIC 0x324D5441u
#define AFM_PF_ATOM_WINDOW   1u
#define AFM_PF_ATOM_SWA      2u

#define AFM_ATOM_IO_COND_BCAST       (1u << 0)
#define AFM_ATOM_IO_MASK_BATCH       (1u << 1)
#define AFM_ATOM_IO_BIAS_SHARED      (1u << 2)
#define AFM_ATOM_IO_ROPE_BCAST       (1u << 3)
#define AFM_ATOM_IO_ROPE_BF16        (1u << 4)
#define AFM_ATOM_IO_MOD_PRECOMP      (1u << 5)
#define AFM_ATOM_IO_HAS_GATE         (1u << 6)
#define AFM_ATOM_IO_HAS_K_BIAS       (1u << 7)
#define AFM_ATOM_IO_HAS_V_BIAS       (1u << 8)
#define AFM_ATOM_IO_MOD_SILU         (1u << 9)
#define AFM_ATOM_IO_ZERO_QUERY       (1u << 10)
#define AFM_ATOM_IO_CLAMP_K          (1u << 11)
#define AFM_ATOM_IO_HAS_MOD_BIAS     (1u << 12)
#define AFM_ATOM_IO_FFN_DOWN_BIAS    (1u << 13)
#define AFM_ATOM_IO_ROPE_INTERLEAVED (1u << 14)
#define AFM_ATOM_IO_ZERO_ATTN_ONLY   (1u << 15)
#define AFM_ATOM_IO_VALID_MASK       0xFFFFu

typedef struct AfmPfAtomSpecV2 {
  uint32_t struct_bytes; /* +0  = 64 */
  uint32_t version;      /* +4  = 2 */
  uint32_t kind;         /* +8  AFM_PF_ATOM_WINDOW or AFM_PF_ATOM_SWA */
  uint32_t arch_id;      /* +12 */
  uint32_t B, N, T, H;   /* +16 */
  uint32_t D, C, S, F;   /* +32 */
  uint64_t op_flags;     /* +48 */
  uint32_t io_flags;     /* +56 */
  uint32_t rope_width;   /* +60 0, D/2, or D */
} AfmPfAtomSpecV2;

typedef struct AfmPfAtomLayoutV2 {
  uint32_t struct_bytes;  /* +0  = 352 */
  uint32_t version;       /* +4  = 2 */
  uint64_t block_stride;  /* +8 */
  uint64_t slab_bytes;    /* +16 */
  uint64_t scratch_bytes; /* +24 */
  uint64_t off[40];       /* +32 */
} AfmPfAtomLayoutV2;

typedef struct AfmPfAtomCallV2 {
  uint32_t struct_bytes;   /* +0  = 288 */
  uint32_t version;        /* +4  = 2 */
  AfmPfAtomSpecV2 spec;    /* +8  (64B) */
  float eps_a, eps_s;      /* +72 */
  float eps_qk, eps_post;  /* +80 */
  float scale, mask_bias;  /* +88 */
  const void* x;           /* +96 */
  const void* cond;        /* +104 */
  const void* bias;        /* +112 */
  const void* rope_cos;    /* +120 */
  const void* rope_sin;    /* +128 */
  const void* slab;        /* +136 */
  const uint8_t* mask;     /* +144 */
  const int32_t* q_start;  /* +152 */
  const int32_t* k_start;  /* +160 */
  void* out;               /* +168 */
  void* scratch;           /* +176 */
  void* cublas_ws;         /* +184 */
  uint64_t nbytes[12];     /* +192 */
} AfmPfAtomCallV2;

/* Exported C-ABI v2.1 / v2.2 entrypoints (also listed in afm_core.ver via afm_pf_*). */
AFM_PF_EXPORT uint32_t afm_pf_api_version(void);
AFM_PF_EXPORT int32_t afm_pf_query_sizes(const AfmPfConfig* cfg, AfmPfSizes* out_sizes);
AFM_PF_EXPORT int32_t afm_pf_pack_block_weights(const AfmPfPackBlockArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_pairformer_fwd(const AfmPfPairformerFwdArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_msa_module_fwd(const AfmPfMsaModuleFwdArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_diff_transformer_fwd(const AfmPfDiffFwdArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_pairformer_bwd(const AfmPfPairformerBwdArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_get_last_route_stats(AfmPfRouteStats* out_stats);
AFM_PF_EXPORT int32_t afm_pf_boltzgen_mini_trimul_query_sizes(
    const AfmPfBoltzGenMiniTriMulConfig* cfg, AfmPfBoltzGenSizes* out_sizes);
AFM_PF_EXPORT int32_t afm_pf_boltzgen_mini_trimul_fwd(
    const AfmPfBoltzGenMiniTriMulArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_boltzgen_miniformer_query_sizes(
    const AfmPfBoltzGenMiniformerConfig* cfg, AfmPfBoltzGenSizes* out_sizes);
AFM_PF_EXPORT int32_t afm_pf_boltzgen_miniformer_fwd(
    const AfmPfBoltzGenMiniformerArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_boltzgen_cond_trans_query_sizes(
    const AfmPfBoltzGenCondTransConfig* cfg, AfmPfBoltzGenSizes* out_sizes);
AFM_PF_EXPORT int32_t afm_pf_boltzgen_cond_trans_fwd(
    const AfmPfBoltzGenCondTransArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_atom_window_attn_fwd(
    const AfmPfAtomWindowAttnArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_diff_precompute_biases(
    const AfmPfDiffPrecomputeBiasArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_kabsch_align_fwd(
    const AfmPfKabschAlignArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_diff_edm_step_update(
    const AfmPfDiffEdmStepArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_atom_transformer_fwd(
    const AfmPfAtomTransformerFwdArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_atom_swa_transformer_fwd(
    const AfmPfAtomSwaFwdArgs* args, void* stream);
/* Wave 12 C-ABI v2.3 additive exports. */
AFM_PF_EXPORT uint64_t afm_pf_capabilities_v2(void);
AFM_PF_EXPORT int32_t afm_pf_bias_projection_bytes_v2(
    const AfmPfBiasProjectionV2* desc, uint64_t* block_stride, uint64_t* projection_bytes);
AFM_PF_EXPORT int32_t afm_pf_bias_projection_pack_v2(
    const AfmPfBiasProjPackArgsV2* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_diff_precompute_biases_v2(
    const AfmPfBiasProjectionV2* desc, const AfmPfDiffPrecomputeBiasArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_boltzgen_cond_trans_f32_query_sizes(
    const AfmPfBoltzGenCondTransConfig* cfg, AfmPfBoltzGenSizes* out_sizes);
AFM_PF_EXPORT int32_t afm_pf_boltzgen_cond_trans_f32_fwd(
    const AfmPfBoltzGenCondTransArgs* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_atom_query_v2(
    const AfmPfAtomSpecV2* spec, AfmPfAtomLayoutV2* out_layout);
AFM_PF_EXPORT int32_t afm_pf_atom_fwd_v2(
    const AfmPfAtomCallV2* call, void* stream);
/* Wave 13 additive split EDM V2 PRE / POST exports. */
AFM_PF_EXPORT int32_t afm_pf_diff_edm_pre_v2(
    const AfmPfDiffEdmPreV2Args* args, void* stream);
AFM_PF_EXPORT int32_t afm_pf_diff_edm_post_v2(
    const AfmPfDiffEdmPostV2Args* args, void* stream);

/* LP64 layout invariants (compatible with C99/C11/C++20). */
#if defined(__LP64__) || defined(_LP64)
#ifdef __cplusplus
#define AFM_PF_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#define AFM_PF_ALIGNOF(T) alignof(T)
#else
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_PF_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#define AFM_PF_ALIGNOF(T) _Alignof(T)
#else
#define AFM_PF_CAT_IMPL(a, b) a##b
#define AFM_PF_CAT(a, b) AFM_PF_CAT_IMPL(a, b)
#define AFM_PF_STATIC_ASSERT(cond, msg) \
  typedef char AFM_PF_CAT(afm_pf_static_assert_, __LINE__)[(cond) ? 1 : -1]
#define AFM_PF_ALIGNOF(T) __alignof__(T)
#endif
#endif

AFM_PF_STATIC_ASSERT(sizeof(AfmPfNormDesc) == 8, "AfmPfNormDesc size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfNormDesc) == 4, "AfmPfNormDesc align mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfConfig) == 144, "AfmPfConfig size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfConfig) == 8, "AfmPfConfig align mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfConfig, op_flags) == 72, "AfmPfConfig.op_flags offset mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfConfig, norm_pair) == 88, "AfmPfConfig.norm_pair offset mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfConfig, reserved) == 112, "AfmPfConfig.reserved offset mismatch");

AFM_PF_STATIC_ASSERT(sizeof(AfmPfSizes) == 88, "AfmPfSizes size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfSizes) == 8, "AfmPfSizes align mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfSizes, slab_bytes) == 8, "AfmPfSizes.slab_bytes offset mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfSizes, cublas_ws_bytes) == 48, "AfmPfSizes.cublas_ws_bytes offset mismatch");

AFM_PF_STATIC_ASSERT(sizeof(AfmPfRouteStats) == 56, "AfmPfRouteStats size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfRouteStats) == 8, "AfmPfRouteStats align mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfRouteStats, op_flags) == 40, "AfmPfRouteStats.op_flags offset mismatch");

AFM_PF_STATIC_ASSERT(sizeof(AfmPfTriMulRaw) == 144, "AfmPfTriMulRaw size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfTriAttnRaw) == 80, "AfmPfTriAttnRaw size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfTransRaw) == 120, "AfmPfTransRaw size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfSingleApbRaw) == 152, "AfmPfSingleApbRaw size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfMsaOpmRaw) == 64, "AfmPfMsaOpmRaw size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfMsaPwaRaw) == 72, "AfmPfMsaPwaRaw size mismatch");

AFM_PF_STATIC_ASSERT(sizeof(AfmPfPackBlockArgs) == 1304, "AfmPfPackBlockArgs size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfPackBlockArgs) == 8, "AfmPfPackBlockArgs align mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfPackBlockArgs, cfg) == 8, "AfmPfPackBlockArgs.cfg offset mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfPackBlockArgs, blk_idx) == 152, "AfmPfPackBlockArgs.blk_idx offset mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfPackBlockArgs, out_slab) == 160, "AfmPfPackBlockArgs.out_slab offset mismatch");

AFM_PF_STATIC_ASSERT(sizeof(AfmPfPairformerFwdArgs) == 272, "AfmPfPairformerFwdArgs size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfPairformerFwdArgs) == 8, "AfmPfPairformerFwdArgs align mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfMsaModuleFwdArgs) == 272, "AfmPfMsaModuleFwdArgs size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfMsaModuleFwdArgs) == 8, "AfmPfMsaModuleFwdArgs align mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfDiffFwdArgs) == 264, "AfmPfDiffFwdArgs size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfDiffFwdArgs) == 8, "AfmPfDiffFwdArgs align mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfDiffFwdArgsV2) == 272, "AfmPfDiffFwdArgsV2 size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfDiffFwdArgsV2) == 8, "AfmPfDiffFwdArgsV2 align mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfDiffFwdArgsV2, pair_bias_scales_in) == 264, "AfmPfDiffFwdArgsV2.pair_bias_scales_in offset mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfPairformerBwdArgs) == 272, "AfmPfPairformerBwdArgs size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfPairformerBwdArgs) == 8, "AfmPfPairformerBwdArgs align mismatch");

AFM_PF_STATIC_ASSERT(sizeof(AfmPfBoltzGenSizes) == 40, "AfmPfBoltzGenSizes size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfBoltzGenSizes) == 8, "AfmPfBoltzGenSizes align mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfBoltzGenMiniTriMulConfig) == 64, "AfmPfBoltzGenMiniTriMulConfig size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfBoltzGenMiniTriMulArgs) == 280, "AfmPfBoltzGenMiniTriMulArgs size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfBoltzGenMiniformerConfig) == 80, "AfmPfBoltzGenMiniformerConfig size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfBoltzGenMiniformerLayerRaw) == 384, "AfmPfBoltzGenMiniformerLayerRaw size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfBoltzGenMiniformerArgs) == 192, "AfmPfBoltzGenMiniformerArgs size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfBoltzGenCondTransConfig) == 64, "AfmPfBoltzGenCondTransConfig size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfBoltzGenCondTransArgs) == 256, "AfmPfBoltzGenCondTransArgs size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfAtomWindowAttnArgs) == 256, "AfmPfAtomWindowAttnArgs size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfDiffPrecomputeBiasArgs) == 160, "AfmPfDiffPrecomputeBiasArgs size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfDiffPrecomputeBiasArgs) == 8, "AfmPfDiffPrecomputeBiasArgs align mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfKabschAlignArgs) == 72, "AfmPfKabschAlignArgs size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfKabschAlignArgs) == 8, "AfmPfKabschAlignArgs align mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfDiffEdmStepArgs) == 136, "AfmPfDiffEdmStepArgs size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfDiffEdmStepArgs) == 8, "AfmPfDiffEdmStepArgs align mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfAtomTransformerFwdArgs) == 216, "AfmPfAtomTransformerFwdArgs size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfAtomTransformerFwdArgs) == 8, "AfmPfAtomTransformerFwdArgs align mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfAtomSwaFwdArgs) == 184, "AfmPfAtomSwaFwdArgs size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfAtomSwaFwdArgs) == 8, "AfmPfAtomSwaFwdArgs align mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfPackBlockArgsV2) == 1368, "AfmPfPackBlockArgsV2 size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfPackBlockArgsV2) == 8, "AfmPfPackBlockArgsV2 align mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfPackBlockArgsV2, kv_adaln_s_ln_s) == 1304, "AfmPfPackBlockArgsV2.kv_adaln_s_ln_s offset mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfPairformerFwdArgsV2) == 288, "AfmPfPairformerFwdArgsV2 size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfPairformerFwdArgsV2) == 8, "AfmPfPairformerFwdArgsV2 align mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfPairformerFwdArgsV2, extra_single_attn_bias) == 272, "AfmPfPairformerFwdArgsV2.extra_single_attn_bias offset mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfDiffEdmStepArgsV2) == 168, "AfmPfDiffEdmStepArgsV2 size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfDiffEdmStepArgsV2) == 8, "AfmPfDiffEdmStepArgsV2 align mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfDiffEdmStepArgsV2, noise) == 136, "AfmPfDiffEdmStepArgsV2.noise offset mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfBiasProjectionV2) == 96, "AfmPfBiasProjectionV2 size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfBiasProjectionV2) == 8, "AfmPfBiasProjectionV2 align mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfBiasProjectionV2, projection) == 40, "AfmPfBiasProjectionV2.projection offset mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfBiasProjectionV2, generation) == 64, "AfmPfBiasProjectionV2.generation offset mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfBiasProjPackArgsV2) == 72, "AfmPfBiasProjPackArgsV2 size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfBiasProjPackArgsV2) == 8, "AfmPfBiasProjPackArgsV2 align mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfAtomSpecV2) == 64, "AfmPfAtomSpecV2 size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfAtomLayoutV2) == 352, "AfmPfAtomLayoutV2 size mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfAtomCallV2) == 288, "AfmPfAtomCallV2 size mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfAtomCallV2, nbytes) == 192, "AfmPfAtomCallV2.nbytes offset mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfDiffEdmPreV2Args) == 168, "AfmPfDiffEdmPreV2Args size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfDiffEdmPreV2Args) == 8, "AfmPfDiffEdmPreV2Args align mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfDiffEdmPreV2Args, x_aug_out) == 128, "AfmPfDiffEdmPreV2Args.x_aug_out offset mismatch");
AFM_PF_STATIC_ASSERT(sizeof(AfmPfDiffEdmPostV2Args) == 144, "AfmPfDiffEdmPostV2Args size mismatch");
AFM_PF_STATIC_ASSERT(AFM_PF_ALIGNOF(AfmPfDiffEdmPostV2Args) == 8, "AfmPfDiffEdmPostV2Args align mismatch");
AFM_PF_STATIC_ASSERT(offsetof(AfmPfDiffEdmPostV2Args, x_out) == 112, "AfmPfDiffEdmPostV2Args.x_out offset mismatch");

#undef AFM_PF_CAT_IMPL
#undef AFM_PF_CAT
#undef AFM_PF_STATIC_ASSERT
#undef AFM_PF_ALIGNOF
#endif /* __LP64__ */

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_PAIRFORMER_V2_API_H_ */
