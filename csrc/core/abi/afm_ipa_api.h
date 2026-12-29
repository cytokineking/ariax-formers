/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 */
/*
 * Pure-C standalone C-ABI execution header for the generalized, strict-IEEE-FP32
 * geometry, fused Flash-IPA (O(N) HBM, zero N*N*H attention matrix allocation)
 * forward + deterministic backward engine (`afm_ipa_*`).
 *
 * Accelerates multiple IPA / frame-attention architectures (OpenFold/AF2,
 * RFDiffusion / RFDiffusion-AA, RFAntibody, Genie-3, BioEmu SAAttention,
 * ImmuneBuilder / ABodyBuilder3, IgFold, Frame2Seq) through a single
 * parameterized mathematical primitive:
 *
 *   q_g[b,i,h,p] = R[b,i] @ q_pts[b,i,h,p] + t[b,i]          (0 <= p < N_qp)
 *   k_g[b,j,h,p] = R[b,j] @ k_pts[b,j,h,p] + t[b,j]          (0 <= p < N_qp)
 *   v_g[b,j,h,p] = R[b,j] @ v_pts[b,j,h,p] + t[b,j]          (0 <= p < N_vp)
 *
 *   a[b,i,h,j]   = s_sc * dot(q_s[b,i,h], k_s[b,j,h])
 *                + s_pr * pair_bias[b,i,j,h]                 (if HAS_PAIR_BIAS)
 *                - s_pt * 0.5 * gamma[h] * sum_p ||q_g[i,p] - k_g[j,p]||^2
 *
 *   P[b,i,h,j]   = softmax_j(a[b,i,h,j])                     (masked -> 0)
 *   O_s[b,i,h,:] = sum_j P[b,i,h,j] * v_s[b,j,h,:]
 *   O_g[b,i,h,p] = sum_j P[b,i,h,j] * v_g[b,j,h,p]
 *   O_z[b,i,h,:] = sum_j P[b,i,h,j] * z[b,i,j,:]             (if HAS_PAIR_VAL)
 *   O_l[b,i,h,p] = R[b,i]^T @ (O_g[b,i,h,p] - t[b,i])        (0 if all-masked)
 *   O_n[b,i,h,p] = sqrt(||O_l[b,i,h,p]||^2 + eps)            (0 if all-masked)
 *
 * Scale resolution:
 *   - If any of {logit_scale_scalar, logit_scale_point, logit_scale_pair} is
 *     nonzero, all three are used verbatim as (s_sc, s_pt, s_pr).
 *   - If all three are 0.0f, standard AF2 defaults are computed using:
 *       w_L = 1.0f           if AFM_IPA_FLAG_NO_PAIR_TERM_SCALE is set
 *       w_L = sqrt(1.0/3.0)  else if AFM_IPA_FLAG_HAS_PAIR_BIAS is set
 *       w_L = sqrt(1.0/2.0)  otherwise
 *     with:
 *       s_sc = w_L / sqrt(C_h)
 *       s_pt = (N_qp > 0) ? w_L * sqrt(2.0 / (9.0 * N_qp)) : 0.0f
 *       s_pr = (HAS_PAIR_BIAS) ? w_L : 0.0f
 *
 * Precision invariants:
 *   - Pure C11 / C++20 standalone header (ZERO Torch/JAX/CUDA/math.h includes).
 *   - Every exported function uses extern "C" and AFM_IPA_EXPORT visibility.
 *   - When AFM_IPA_FLAG_BF16_IO is set, scalar/pair I/O tensors (q/k/v_scalar,
 *     pair_bias, z, out_scalar, out_pair, and their gradients) are stored as
 *     IEEE bfloat16 (uint16_t); 3D geometry (rot, trans, q/k/v_pts, out_pts_*,
 *     head_weights, mask, lse, and their gradients) and ALL internal math,
 *     reductions, and online softmax ALWAYS execute in strict IEEE-FP32.
 *   - Capture-safe: zero cudaMalloc/cudaFree/sync calls inside exec paths.
 */
#ifndef AFM_IPA_API_H_
#define AFM_IPA_API_H_

#include <stddef.h>
#include <stdint.h>

#ifndef AFM_IPA_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define AFM_IPA_EXPORT __attribute__((visibility("default")))
#else
#define AFM_IPA_EXPORT
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_IPA_API_VERSION 1u
#define AFM_IPA_ALIGN 256u
#define AFM_IPA_MAX_N 4096u
#define AFM_IPA_MAX_H 32u
#define AFM_IPA_MAX_CH 64u
#define AFM_IPA_MAX_NQP 16u
#define AFM_IPA_MAX_NVP 16u
#define AFM_IPA_MAX_CZ 256u

typedef enum AfmIpaStatus {
  AFM_IPA_OK = 0,
  AFM_IPA_ERR_INVALID_ARG = 1,
  AFM_IPA_ERR_UNSUPPORTED = 2,
  AFM_IPA_ERR_CUDA = 3,
  AFM_IPA_ERR_OOM = 4
} AfmIpaStatus;

/* Orthogonal behavior flags for AfmIpaConfigV1.flags. */
#define AFM_IPA_FLAG_HAS_PAIR_BIAS      (1u << 0) /* pair_bias [B, N, N, H] present. */
#define AFM_IPA_FLAG_HAS_PAIR_VAL       (1u << 1) /* z [B, N, N, C_z] present (requires C_z > 0). */
#define AFM_IPA_FLAG_HAS_MASK           (1u << 2) /* mask [B, N] FP32 present (1.0 active, 0.0 masked). */
#define AFM_IPA_FLAG_RAW_HEAD_W         (1u << 3) /* Apply softplus to head_weights inside kernel. */
#define AFM_IPA_FLAG_BF16_IO            (1u << 4) /* BF16 scalar/pair I/O; geometry & math stay FP32. */
#define AFM_IPA_FLAG_NO_PAIR_TERM_SCALE (1u << 5) /* Omit sqrt(1/3)/sqrt(1/2) w_L in default scales. */
#define AFM_IPA_FLAG_VALID_MASK         0x3Fu

/* Immutable geometry, precision, and dialect configuration (72 bytes, align 4). */
typedef struct AfmIpaConfigV1 {
  uint32_t struct_bytes;      /* +0  Must equal sizeof(AfmIpaConfigV1) (72). */
  uint32_t arch_id;           /* +4  0 (host/auto) or one of {80, 86, 89, 90, 100, 120}. */
  uint32_t B;                 /* +8  Batch size (>= 1). */
  uint32_t N;                 /* +12 Sequence length [1..4096]. */
  uint32_t H;                 /* +16 Number of heads [1..32]. */
  uint32_t C_h;               /* +20 Scalar head width [1..64]. */
  uint32_t N_qp;              /* +24 Query/key 3D points per head [0..16]. */
  uint32_t N_vp;              /* +28 Value/output 3D points per head [0..16]. */
  uint32_t C_z;               /* +32 Pair value channel width [0..256] (0 iff !HAS_PAIR_VAL). */
  uint32_t flags;             /* +36 Bitwise OR of AFM_IPA_FLAG_*. */
  float logit_scale_scalar;   /* +40 Explicit scalar dot-product scale (finite >= 0). */
  float logit_scale_point;    /* +44 Explicit point distance scale (finite >= 0). */
  float logit_scale_pair;     /* +48 Explicit pair bias scale (finite >= 0). */
  float eps;                  /* +52 Epsilon inside sqrt(||p||^2 + eps) (finite >= 0). */
  uint32_t reserved[4];       /* +56 Must be zero. */
} AfmIpaConfigV1;

/* Deterministic 256B-aligned O(N) workspace sizing result (40 bytes, align 8). */
typedef struct AfmIpaSizesV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmIpaSizesV1) (40). */
  uint64_t fwd_ws_bytes; /* +8  Forward workspace bytes (0 when N_qp == 0 && N_vp == 0). */
  uint64_t bwd_ws_bytes; /* +16 Backward workspace bytes (256B aligned). */
  uint64_t reserved[2];  /* +24 Zero. */
} AfmIpaSizesV1;

/*
 * Row-major contiguous tensor layouts for afm_ipa_fwd:
 *   q/k/v_scalar, out_scalar : [B, N, H, C_h]         (BF16 if BF16_IO else FP32)
 *   q/k_pts                  : [B, N, H, N_qp, 3]     (FP32; nullable iff N_qp == 0)
 *   v_pts, out_pts_local     : [B, N, H, N_vp, 3]     (FP32; out nullable on fwd)
 *   out_pts_norm             : [B, N, H, N_vp]        (FP32; nullable on fwd)
 *   rot                      : [B, N, 3, 3]           (FP32; nullable iff N_qp==0 && N_vp==0)
 *   trans                    : [B, N, 3]              (FP32; nullable iff N_qp==0 && N_vp==0)
 *   head_weights             : [H]                    (FP32; nullable iff N_qp == 0)
 *   pair_bias                : [B, N, N, H]           (BF16/FP32; required iff HAS_PAIR_BIAS)
 *   z                        : [B, N, N, C_z]         (BF16/FP32; required iff HAS_PAIR_VAL)
 *   out_pair                 : [B, N, H, C_z]         (BF16/FP32; required iff HAS_PAIR_VAL)
 *   mask                     : [B, N]                 (FP32: >0 active, 0 masked; req iff HAS_MASK)
 *   lse                      : [B, H, N]              (FP32; nullable on fwd, required for bwd)
 *   ws                       : >= fwd_ws_bytes        (256B aligned on CUDA; nullable if 0 bytes)
 */
typedef struct AfmIpaFwdArgsV1 {
  uint32_t struct_bytes;  /* Must equal sizeof(AfmIpaFwdArgsV1). */
  AfmIpaConfigV1 cfg;
  const void* q_scalar;
  const void* k_scalar;
  const void* v_scalar;
  const float* q_pts;
  const float* k_pts;
  const float* v_pts;
  const float* rot;
  const float* trans;
  const float* head_weights;
  const void* pair_bias;
  const void* z;
  const float* mask;
  void* out_scalar;
  float* out_pts_local;
  float* out_pts_norm;
  void* out_pair;
  float* lse;
  void* ws;
  uint64_t ws_bytes;
  uint64_t reserved[2];   /* Must be zero. */
} AfmIpaFwdArgsV1;

/*
 * Row-major contiguous tensor layouts for afm_ipa_bwd:
 *   Inputs and saved forward outputs match AfmIpaFwdArgsV1.
 *   lse is required ([B, H, N] FP32).
 *   out_scalar is required iff d_out_scalar != NULL.
 *   out_pair is required iff HAS_PAIR_VAL && d_out_pair != NULL.
 *   out_pts_local is required iff N_vp > 0 && (d_out_pts_local != NULL || d_out_pts_norm != NULL).
 *   out_pts_norm is optional (recomputed from out_pts_local and eps when NULL).
 *   Any upstream cotangent (d_out_*) or output gradient (d_*) pointer may be NULL.
 *   ws must satisfy ws_bytes >= bwd_ws_bytes (256B aligned on CUDA).
 */
typedef struct AfmIpaBwdArgsV1 {
  uint32_t struct_bytes;  /* Must equal sizeof(AfmIpaBwdArgsV1). */
  AfmIpaConfigV1 cfg;
  const void* q_scalar;
  const void* k_scalar;
  const void* v_scalar;
  const float* q_pts;
  const float* k_pts;
  const float* v_pts;
  const float* rot;
  const float* trans;
  const float* head_weights;
  const void* pair_bias;
  const void* z;
  const float* mask;
  const void* out_scalar;
  const float* out_pts_local;
  const float* out_pts_norm;
  const void* out_pair;
  const float* lse;
  const void* d_out_scalar;
  const float* d_out_pts_local;
  const float* d_out_pts_norm;
  const void* d_out_pair;
  void* d_q_scalar;
  void* d_k_scalar;
  void* d_v_scalar;
  float* d_q_pts;
  float* d_k_pts;
  float* d_v_pts;
  float* d_rot;
  float* d_trans;
  float* d_head_weights;
  void* d_pair_bias;
  void* d_z;
  void* ws;
  uint64_t ws_bytes;
  uint64_t reserved[2];   /* Must be zero. */
} AfmIpaBwdArgsV1;

/* Exported C-ABI entrypoints. */
AFM_IPA_EXPORT uint32_t afm_ipa_api_version(void);
AFM_IPA_EXPORT int32_t afm_ipa_query_sizes(
    const AfmIpaConfigV1* cfg,
    AfmIpaSizesV1* out_sizes);
AFM_IPA_EXPORT int32_t afm_ipa_fwd(const AfmIpaFwdArgsV1* args, void* stream);
AFM_IPA_EXPORT int32_t afm_ipa_bwd(const AfmIpaBwdArgsV1* args, void* stream);

/* LP64 layout invariants (compatible with C11 / C++20). */
#if defined(__LP64__) || defined(_LP64)
#ifdef __cplusplus
#define AFM_IPA_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#define AFM_IPA_ALIGNOF(T) alignof(T)
#else
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AFM_IPA_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#define AFM_IPA_ALIGNOF(T) _Alignof(T)
#else
#define AFM_IPA_STATIC_ASSERT(cond, msg)
#define AFM_IPA_ALIGNOF(T) __alignof__(T)
#endif
#endif

AFM_IPA_STATIC_ASSERT(sizeof(AfmIpaConfigV1) == 72, "AfmIpaConfigV1 size mismatch");
AFM_IPA_STATIC_ASSERT(AFM_IPA_ALIGNOF(AfmIpaConfigV1) == 4, "AfmIpaConfigV1 align mismatch");
AFM_IPA_STATIC_ASSERT(offsetof(AfmIpaConfigV1, logit_scale_scalar) == 40,
                      "AfmIpaConfigV1.logit_scale_scalar offset mismatch");
AFM_IPA_STATIC_ASSERT(offsetof(AfmIpaConfigV1, reserved) == 56,
                      "AfmIpaConfigV1.reserved offset mismatch");

AFM_IPA_STATIC_ASSERT(sizeof(AfmIpaSizesV1) == 40, "AfmIpaSizesV1 size mismatch");
AFM_IPA_STATIC_ASSERT(AFM_IPA_ALIGNOF(AfmIpaSizesV1) == 8, "AfmIpaSizesV1 align mismatch");
AFM_IPA_STATIC_ASSERT(offsetof(AfmIpaSizesV1, fwd_ws_bytes) == 8,
                      "AfmIpaSizesV1.fwd_ws_bytes offset mismatch");
AFM_IPA_STATIC_ASSERT(offsetof(AfmIpaSizesV1, reserved) == 24,
                      "AfmIpaSizesV1.reserved offset mismatch");

AFM_IPA_STATIC_ASSERT(sizeof(AfmIpaFwdArgsV1) == 248, "AfmIpaFwdArgsV1 size mismatch");
AFM_IPA_STATIC_ASSERT(AFM_IPA_ALIGNOF(AfmIpaFwdArgsV1) == 8, "AfmIpaFwdArgsV1 align mismatch");
AFM_IPA_STATIC_ASSERT(offsetof(AfmIpaFwdArgsV1, q_scalar) == 80,
                      "AfmIpaFwdArgsV1.q_scalar offset mismatch");
AFM_IPA_STATIC_ASSERT(offsetof(AfmIpaFwdArgsV1, ws) == 216,
                      "AfmIpaFwdArgsV1.ws offset mismatch");

AFM_IPA_STATIC_ASSERT(sizeof(AfmIpaBwdArgsV1) == 368, "AfmIpaBwdArgsV1 size mismatch");
AFM_IPA_STATIC_ASSERT(AFM_IPA_ALIGNOF(AfmIpaBwdArgsV1) == 8, "AfmIpaBwdArgsV1 align mismatch");
AFM_IPA_STATIC_ASSERT(offsetof(AfmIpaBwdArgsV1, q_scalar) == 80,
                      "AfmIpaBwdArgsV1.q_scalar offset mismatch");
AFM_IPA_STATIC_ASSERT(offsetof(AfmIpaBwdArgsV1, d_out_scalar) == 216,
                      "AfmIpaBwdArgsV1.d_out_scalar offset mismatch");
AFM_IPA_STATIC_ASSERT(offsetof(AfmIpaBwdArgsV1, d_q_scalar) == 248,
                      "AfmIpaBwdArgsV1.d_q_scalar offset mismatch");
AFM_IPA_STATIC_ASSERT(offsetof(AfmIpaBwdArgsV1, ws) == 336,
                      "AfmIpaBwdArgsV1.ws offset mismatch");

#undef AFM_IPA_STATIC_ASSERT
#undef AFM_IPA_ALIGNOF
#endif /* __LP64__ */

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_IPA_API_H_ */
