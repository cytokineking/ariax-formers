// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Standalone C/C++20 ABI and header for Wave 16-E ecosystem kernels:
//   1. afm_eco_axial_rope3d_fwd / afm_eco_axial_rope3d_bwd
//      - 3D Axial RoPE for ProMera-2 & all-atom DiTs (D=36 with optional
//        pad-to-48 MMA alignment, and D=48; exact FP32 trig, BF16/FP32 I/O).
//   2. afm_eco_rfd4_rms_adaln_fwd
//      - RFD4-Proteina asymmetric RMS-AdaLN (direct sigmoid(scale), NO +1/SiLU),
//        full-width C=768 QK-RMSNorm, swapped SwiGLU silu(b)*a, and dual-layer
//        shared pair-bias projection reading z once for 2 alternating blocks.
//   3. afm_eco_chai1_parallel_pair_merge
//      - Chai-1 parallel pair residual merge:
//        z_out = z_in + g_mul * mask * tri_mul + g_attn * mask * tri_attn.
//   4. afm_eco_esm3_geom_attn_fwd
//      - ESM3 Block-0 GeometricAttention (exact FP32 SO(3) rigid-frame distance
//        + direction attention bias, online softmax, zero O(L^2) expansion).
//
// Architectural invariants:
//   - ZERO Torch, JAX, pybind11, or unconditional CUDA headers.
//   - LP64 standard-layout structs with explicit struct_bytes and zero padding.
//   - Capture-safe: zero cudaMalloc/cudaFree/sync inside exec paths.
//   - Strict FP32 math for trig, norms, sigmoids, 3D geometry, and softmax.
#ifndef AFM_ECOSYSTEM_EXT_CUH_
#define AFM_ECOSYSTEM_EXT_CUH_

#include <stddef.h>
#include <stdint.h>

#ifndef AFM_ECO_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define AFM_ECO_EXPORT __attribute__((visibility("default")))
#else
#define AFM_ECO_EXPORT
#endif
#endif

#if !defined(AFM_ECO_HAS_CUDA)
#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
#define AFM_ECO_HAS_CUDA 1
#else
#define AFM_ECO_HAS_CUDA 0
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_ECO_API_VERSION 1u
#define AFM_ECO_MAX_ESM3_H 32u
#define AFM_ECO_MAX_ESM3_D 64u
#define AFM_ECO_MAX_ESM3_PTS 8u
#define AFM_ECO_MAX_ESM3_DIRS 8u

typedef enum AfmEcoStatus {
  AFM_ECO_OK = 0,
  AFM_ECO_ERR_INVALID_ARG = 1,
  AFM_ECO_ERR_UNSUPPORTED = 2,
  AFM_ECO_ERR_CUDA = 3,
  AFM_ECO_ERR_OOM = 4
} AfmEcoStatus;

/* Shared data-type flag. */
#define AFM_ECO_FLAG_BF16_IO (1u << 0)

/* Axial RoPE3D flags. */
#define AFM_ECO_ROPE_INTERLEAVED (1u << 1) /* 0: split-half per axis; 1: interleaved pairs. */
#define AFM_ECO_ROPE_VALID_MASK  (AFM_ECO_FLAG_BF16_IO | AFM_ECO_ROPE_INTERLEAVED)

/* RFD4 RMS-AdaLN flags. */
#define AFM_ECO_RFD4_QK_PER_HEAD (1u << 1) /* 0: full-width C QK-RMSNorm; 1: per-head D. */
#define AFM_ECO_RFD4_VALID_MASK  (AFM_ECO_FLAG_BF16_IO | AFM_ECO_RFD4_QK_PER_HEAD)

/* Chai-1 parallel pair merge flags. */
#define AFM_ECO_CHAI1_HAS_MASK     (1u << 1)
#define AFM_ECO_CHAI1_GATE_SCALAR  (1u << 2) /* 1: gate_mul/attn are single FP32 scalars; 0: [C_z] vectors. */
#define AFM_ECO_CHAI1_VALID_MASK \
  (AFM_ECO_FLAG_BF16_IO | AFM_ECO_CHAI1_HAS_MASK | AFM_ECO_CHAI1_GATE_SCALAR)

/* ESM3 GeometricAttention flags. */
#define AFM_ECO_ESM3_HAS_MASK_1D  (1u << 1) /* FP32 mask [B, L]. */
#define AFM_ECO_ESM3_HAS_MASK_2D  (1u << 2) /* FP32 mask [B, L, L]. */
#define AFM_ECO_ESM3_RAW_WEIGHTS  (1u << 3) /* Apply softplus to dist_w/dir_w. */
#define AFM_ECO_ESM3_ORIGIN_DIST  (1u << 4) /* Use ||t_i - t_j||^2 when num_dist_pts == 0. */
#define AFM_ECO_ESM3_VALID_MASK                                     \
  (AFM_ECO_FLAG_BF16_IO | AFM_ECO_ESM3_HAS_MASK_1D |                \
   AFM_ECO_ESM3_HAS_MASK_2D | AFM_ECO_ESM3_RAW_WEIGHTS |            \
   AFM_ECO_ESM3_ORIGIN_DIST)

/* 1. 3D Axial RoPE args (80 bytes, align 8). */
typedef struct AfmEcoRope3dArgsV1 {
  uint32_t struct_bytes;  /* +0  Must equal sizeof(AfmEcoRope3dArgsV1) (80). */
  uint32_t flags;         /* +4  Bitwise OR of AFM_ECO_ROPE_*. */
  uint32_t B;             /* +8  Batch size (>= 1). */
  uint32_t N;             /* +12 Sequence/atom count (>= 1). */
  uint32_t H;             /* +16 Attention heads (>= 1). */
  uint32_t D_in;          /* +20 Input head dim: 36 or 48. */
  uint32_t D_out;         /* +24 Output head dim: D_in or (D_in==36 ? 48 : 48). */
  float rope_base;        /* +28 Base frequency (<= 0 => 10000.0f; ignored if inv_freq != NULL). */
  const void* x;          /* +32 [B, N, H, D_in] BF16/FP32 (fwd input; bwd optional for d_coords). */
  const float* coords;    /* +40 [B, N, 3] FP32 (required). */
  const float* inv_freq;  /* +48 [D_in / 6] FP32 (optional; NULL => analytic base). */
  void* out;              /* +56 [B, N, H, D_out] BF16/FP32 (fwd output; bwd d_out input). */
  void* d_x;              /* +64 [B, N, H, D_in] BF16/FP32 (bwd optional output; NULL in fwd). */
  float* d_coords;        /* +72 [B, N, 3] FP32 (bwd optional output; NULL in fwd). */
} AfmEcoRope3dArgsV1;

/* 2. RFD4-Proteina asymmetric RMS-AdaLN + full-width QK-RMSNorm + swapped SwiGLU
 *    + dual-layer shared pair-bias projection args (184 bytes, align 8). */
typedef struct AfmEcoRfd4RmsAdaLnArgsV1 {
  uint32_t struct_bytes;     /* +0   Must equal sizeof(AfmEcoRfd4RmsAdaLnArgsV1) (184). */
  uint32_t flags;            /* +4   Bitwise OR of AFM_ECO_RFD4_*. */
  uint32_t B;                /* +8   Batch size (>= 1). */
  uint32_t L;                /* +12  Token count (>= 1). */
  uint32_t C;                /* +16  AdaLN / QK width (e.g. 768; >= 1). */
  uint32_t H;                /* +20  Attention heads (for per-head QK-norm / pair bias). */
  uint32_t C_ff;             /* +24  SwiGLU output width (0 to skip). */
  uint32_t C_z;              /* +28  Pair channel width (0 to skip dual-layer bias read). */
  float eps;                 /* +32  RMSNorm epsilon (<= 0 => 1e-5f). */
  uint32_t _pad0;            /* +36  Must be 0. */
  /* Stage A: out_a = rms_norm(a, gamma_a, eps) * sigmoid(scale_raw) + (shift ? shift : 0). */
  const void* a;             /* +40  [B*L, C] BF16/FP32 (optional). */
  const float* gamma_a;      /* +48  [C] FP32 (optional; NULL => unit scale). */
  const void* scale_raw;     /* +56  [B*L, C] BF16/FP32 (required iff a != NULL). */
  const void* shift;         /* +64  [B*L, C] BF16/FP32 (optional). */
  void* out_a;               /* +72  [B*L, C] BF16/FP32 (required iff a != NULL). */
  /* Stage B: Full-width C QK-RMSNorm (or per-head HxD when AFM_ECO_RFD4_QK_PER_HEAD). */
  const void* q_in;          /* +80  [B*L, C] BF16/FP32 (optional). */
  const void* k_in;          /* +88  [B*L, C] BF16/FP32 (optional). */
  const float* gamma_q;      /* +96  [C] or [C/H] FP32 (optional). */
  const float* gamma_k;      /* +104 [C] or [C/H] FP32 (optional). */
  void* q_out;               /* +112 [B*L, C] BF16/FP32 (required iff q_in != NULL). */
  void* k_out;               /* +120 [B*L, C] BF16/FP32 (required iff k_in != NULL). */
  /* Stage C: Swapped SwiGLU: out_ff[m, c] = silu(ab[m, C_ff + c]) * ab[m, c]. */
  const void* swiglu_ab;     /* +128 [B*L, 2*C_ff] BF16/FP32 (optional). */
  void* swiglu_out;          /* +136 [B*L, C_ff] BF16/FP32 (required iff swiglu_ab != NULL). */
  /* Stage D: Dual-layer shared pair-bias read (z read once -> 2 block biases). */
  const void* z;             /* +144 [B*L*L, C_z] BF16/FP32 (optional). */
  const float* gamma_z;      /* +152 [C_z] FP32 (optional; NULL => skip norm). */
  const void* w_pair_2h;     /* +160 [2*H, C_z] BF16/FP32 (required iff z != NULL). */
  void* bias_0;              /* +168 [B*L*L, H] BF16/FP32 (required iff z != NULL). */
  void* bias_1;              /* +176 [B*L*L, H] BF16/FP32 (required iff z != NULL). */
} AfmEcoRfd4RmsAdaLnArgsV1;

/* 3. Chai-1 parallel pair residual merge args (80 bytes, align 8).
 *    z_out = z_in + mask * (g_mul * tri_mul_out + g_attn * tri_attn_out).
 *    Alias-safe when z_out == z_in. */
typedef struct AfmEcoChai1PairMergeArgsV1 {
  uint32_t struct_bytes;     /* +0  Must equal sizeof(AfmEcoChai1PairMergeArgsV1) (80). */
  uint32_t flags;            /* +4  Bitwise OR of AFM_ECO_CHAI1_*. */
  uint32_t B;                /* +8  Batch size (>= 1). */
  uint32_t L;                /* +12 Sequence length (>= 1). */
  uint32_t C_z;              /* +16 Pair width (>= 1). */
  uint32_t _pad0;            /* +20 Must be 0. */
  const void* z_in;          /* +24 [B, L, L, C_z] BF16/FP32 (required). */
  const void* tri_mul_out;   /* +32 [B, L, L, C_z] BF16/FP32 (required). */
  const void* tri_attn_out;  /* +40 [B, L, L, C_z] BF16/FP32 (required). */
  const float* gate_mul;     /* +48 NULL (1.0f), [1] scalar, or [C_z] FP32. */
  const float* gate_attn;    /* +56 NULL (1.0f), [1] scalar, or [C_z] FP32. */
  const float* pair_mask;    /* +64 [B, L, L] FP32 (required iff HAS_MASK). */
  void* z_out;               /* +72 [B, L, L, C_z] BF16/FP32 (required; may alias z_in). */
} AfmEcoChai1PairMergeArgsV1;

/* 4. ESM3 Block-0 GeometricAttention forward args (176 bytes, align 8). */
typedef struct AfmEcoEsm3GeomAttnArgsV1 {
  uint32_t struct_bytes;     /* +0   Must equal sizeof(AfmEcoEsm3GeomAttnArgsV1) (176). */
  uint32_t flags;            /* +4   Bitwise OR of AFM_ECO_ESM3_*. */
  uint32_t B;                /* +8   Batch size (>= 1). */
  uint32_t L;                /* +12  Sequence length (>= 1). */
  uint32_t H;                /* +16  Heads [1..32]. */
  uint32_t D;                /* +20  Head dim [1..64]. */
  uint32_t num_dist_pts;     /* +24  Distance Q/K points per head [0..8]. */
  uint32_t num_dir_vecs;     /* +28  Direction Q/K vectors per head [0..8]. */
  uint32_t num_v_pts;        /* +32  Value points per head [0..8]. */
  float scale_scalar;        /* +36  Scalar logit scale (<= 0 => 1 / sqrt(D)). */
  float scale_dist;          /* +40  Distance bias scale (<= 0 => 1.0f). */
  float scale_dir;           /* +44  Direction bias scale (<= 0 => 1.0f). */
  const void* q;             /* +48  [B, L, H, D] BF16/FP32 (required). */
  const void* k;             /* +56  [B, L, H, D] BF16/FP32 (required). */
  const void* v;             /* +64  [B, L, H, D] BF16/FP32 (required). */
  const float* rot;          /* +72  [B, L, 3, 3] FP32 SO(3) local->global (required). */
  const float* trans;        /* +80  [B, L, 3] FP32 global origin (required). */
  const float* q_dist_pts;   /* +88  [B, L, H, num_dist_pts, 3] FP32 (req iff num_dist_pts > 0). */
  const float* k_dist_pts;   /* +96  [B, L, H, num_dist_pts, 3] FP32 (req iff num_dist_pts > 0). */
  const float* q_dir_vecs;   /* +104 [B, L, H, num_dir_vecs, 3] FP32 (req iff num_dir_vecs > 0). */
  const float* k_dir_vecs;   /* +112 [B, L, H, num_dir_vecs, 3] FP32 (req iff num_dir_vecs > 0). */
  const float* v_pts;        /* +120 [B, L, H, num_v_pts, 3] FP32 (req iff num_v_pts > 0). */
  const float* dist_w;       /* +128 [H] FP32 per-head distance weight (optional). */
  const float* dir_w;        /* +136 [H] FP32 per-head direction weight (optional). */
  const float* mask;         /* +144 [B, L] or [B, L, L] FP32 (optional). */
  void* out_s;               /* +152 [B, L, H, D] BF16/FP32 (required). */
  float* out_v_pts;          /* +160 [B, L, H, num_v_pts, 3] FP32 local frame (req iff num_v_pts > 0). */
  float* lse;                /* +168 [B, L, H] FP32 (optional). */
} AfmEcoEsm3GeomAttnArgsV1;

#if defined(__cplusplus)
#define AFM_ECO_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define AFM_ECO_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define AFM_ECO_STATIC_ASSERT(cond, msg)
#endif

AFM_ECO_STATIC_ASSERT(sizeof(AfmEcoRope3dArgsV1) == 80, "AfmEcoRope3dArgsV1 size");
AFM_ECO_STATIC_ASSERT(offsetof(AfmEcoRope3dArgsV1, d_coords) == 72, "AfmEcoRope3dArgsV1.d_coords offset");
AFM_ECO_STATIC_ASSERT(sizeof(AfmEcoRfd4RmsAdaLnArgsV1) == 184, "AfmEcoRfd4RmsAdaLnArgsV1 size");
AFM_ECO_STATIC_ASSERT(offsetof(AfmEcoRfd4RmsAdaLnArgsV1, bias_1) == 176, "AfmEcoRfd4RmsAdaLnArgsV1.bias_1 offset");
AFM_ECO_STATIC_ASSERT(sizeof(AfmEcoChai1PairMergeArgsV1) == 80, "AfmEcoChai1PairMergeArgsV1 size");
AFM_ECO_STATIC_ASSERT(offsetof(AfmEcoChai1PairMergeArgsV1, z_out) == 72, "AfmEcoChai1PairMergeArgsV1.z_out offset");
AFM_ECO_STATIC_ASSERT(sizeof(AfmEcoEsm3GeomAttnArgsV1) == 176, "AfmEcoEsm3GeomAttnArgsV1 size");
AFM_ECO_STATIC_ASSERT(offsetof(AfmEcoEsm3GeomAttnArgsV1, lse) == 168, "AfmEcoEsm3GeomAttnArgsV1.lse offset");

AFM_ECO_EXPORT uint32_t afm_eco_api_version(void);

AFM_ECO_EXPORT int32_t afm_eco_axial_rope3d_fwd(
    const AfmEcoRope3dArgsV1* args,
    void* stream);

AFM_ECO_EXPORT int32_t afm_eco_axial_rope3d_bwd(
    const AfmEcoRope3dArgsV1* args,
    void* stream);

AFM_ECO_EXPORT int32_t afm_eco_rfd4_rms_adaln_fwd(
    const AfmEcoRfd4RmsAdaLnArgsV1* args,
    void* stream);

AFM_ECO_EXPORT int32_t afm_eco_chai1_parallel_pair_merge(
    const AfmEcoChai1PairMergeArgsV1* args,
    void* stream);

AFM_ECO_EXPORT int32_t afm_eco_esm3_geom_attn_fwd(
    const AfmEcoEsm3GeomAttnArgsV1* args,
    void* stream);

#ifdef __cplusplus
}
#endif

#endif /* AFM_ECOSYSTEM_EXT_CUH_ */
