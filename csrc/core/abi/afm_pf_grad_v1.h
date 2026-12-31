/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Additive frozen-weight all-atom backward C-ABI v1 header (`afm_pf_grad_*`).
 *
 * Supports:
 *   - Kind 1: Pairformer (with segmented k-block checkpoint replay)
 *   - Kind 2: MSAModule (AF3 & Boltz-2/OF3 orderings, OPM 32x256, PWA, Trans, Pair)
 *   - Kind 3: DiffusionTransformer (C_s vs C_s_cond, B broadcast, shared/per-block/proj Z)
 *   - Kind 4: AtomWindowAttn (32x128 local window, dual-AdaLN KV, double-gate/SwiGLU)
 *   - Kind 5: AtomSWA (+/-half_window SWA, inverse 3D RoPE, QK-RMSNorm, 6-way mod)
 *
 * Invariants:
 *   - Pure C99 / C11 / C++20 standalone header (zero XLA/JAX/Torch/CUDA includes).
 *   - Strictly additive: never modifies AFM_CORE_API_VERSION=3, AFM_PF_API_VERSION=1,
 *     or AFM_PF_EXT_V2=2 structs.
 *   - LP64 explicit sizes verified by static_assert in C++ translation units.
 *   - Capture-safe (zero cudaMalloc/cudaFree/sync/env lookups in exec paths).
 *   - Zero floating-point atomics; bitwise-deterministic reduction order.
 */
#ifndef AFM_PF_GRAD_V1_H_
#define AFM_PF_GRAD_V1_H_

#include <stddef.h>
#include <stdint.h>

#include "afm_pairformer_v2_api.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AFM_PF_GRAD_VERSION 1u

/* Execution kinds for AfmPfGradSpecV1.kind. */
#define AFM_PF_GRAD_KIND_PAIRFORMER  1u
#define AFM_PF_GRAD_KIND_MSA         2u
#define AFM_PF_GRAD_KIND_DIFF        3u
#define AFM_PF_GRAD_KIND_ATOM_WINDOW 4u
#define AFM_PF_GRAD_KIND_ATOM_SWA    5u

/* Additive capability bits for afm_pf_capabilities_v2() (wired in W16-I). */
#define AFM_PF_CAP_GRAD_PAIRFORMER_SEG_V1 (1ULL << 6)
#define AFM_PF_CAP_GRAD_MSA_V1            (1ULL << 7)
#define AFM_PF_CAP_GRAD_DIFF_V1           (1ULL << 8)
#define AFM_PF_CAP_GRAD_ATOM_WINDOW_V1    (1ULL << 9)
#define AFM_PF_CAP_GRAD_ATOM_SWA_V1       (1ULL << 10)

/* Behavior flags for AfmPfGradSpecV1.flags. */
#define AFM_PF_GRAD_FLAG_SAVE_O_RES          (1u << 0)
#define AFM_PF_GRAD_FLAG_BROADCAST_SCOND     (1u << 1)
#define AFM_PF_GRAD_FLAG_OPM_AFTER_PWA       (1u << 2)
#define AFM_PF_GRAD_FLAG_OPM_BIAS_AFTER_MEAN (1u << 3)
#define AFM_PF_GRAD_FLAG_MSA_SKIP_LAST_M     (1u << 4)
#define AFM_PF_GRAD_FLAG_PER_BLOCK_BIAS      (1u << 5)
#define AFM_PF_GRAD_FLAG_PRECOMP_BIAS        (1u << 6)
#define AFM_PF_GRAD_FLAG_ACCUM_DX            (1u << 7)
#define AFM_PF_GRAD_FLAG_SKIP_FWD_REPLAY     (1u << 8)
#define AFM_PF_GRAD_FLAG_USE_MOD_PRECOMP     (1u << 9)
#define AFM_PF_GRAD_FLAG_MOD_SILU            (1u << 10)
#define AFM_PF_GRAD_FLAG_MOD_BCAST_B         (1u << 11)
#define AFM_PF_GRAD_FLAG_ROPE_BCAST_B        (1u << 12)
#define AFM_PF_GRAD_FLAG_ZERO_INVALID_Q      (1u << 13)
#define AFM_PF_GRAD_FLAG_MASK_BATCH          (1u << 14)
#define AFM_PF_GRAD_FLAG_VALID_MASK          ((1u << 15) - 1u)

/* Route capability report bits in AfmPfGradSizesV1.route_caps. */
#define AFM_PF_GRAD_RCAP_SEGMENTED_REPLAY (1u << 0)
#define AFM_PF_GRAD_RCAP_WIDE_TC_TRIATTN  (1u << 1)
#define AFM_PF_GRAD_RCAP_O_RES_COMP       (1u << 2)
#define AFM_PF_GRAD_RCAP_ZERO_ATOMIC      (1u << 3)
#define AFM_PF_GRAD_RCAP_LORA_HOOK        (1u << 4)

/* TriAttn backward fallback reason bitmask (AfmPfGradRouteStatsV1.last_route_reason). */
#define AFM_PF_GRAD_TA_FB_NONE          0u
#define AFM_PF_GRAD_TA_FB_UNSUPPORTED_D (1u << 0)
#define AFM_PF_GRAD_TA_FB_UNALIGNED_DIM (1u << 1)
#define AFM_PF_GRAD_TA_FB_HEAD_RANGE    (1u << 2)
#define AFM_PF_GRAD_TA_FB_L_RANGE       (1u << 3)
#define AFM_PF_GRAD_TA_FB_UNALIGNED_PTR (1u << 4)
#define AFM_PF_GRAD_TA_FB_DB_SCRATCH    (1u << 5)

/* Optional LoRA adapter descriptor flags (AfmPfLoraAdapterDescV1.flags). */
#define AFM_PF_LORA_FLAG_ACCUM      (1u << 0) /* Accumulate into da_out / db_out (beta=1). */
#define AFM_PF_LORA_FLAG_DA_KR      (1u << 1) /* Emit da_out as [K, r] instead of default [r, K]. */
#define AFM_PF_LORA_FLAG_VALID_MASK 3u

/* Generic sized device buffer descriptor (16 bytes, align 8). */
typedef struct AfmBufV1 {
  void* ptr;      /* +0  Device pointer (256B-aligned when required by role). */
  uint64_t bytes; /* +8  Buffer capacity in bytes. */
} AfmBufV1;

/* Immutable gradient execution specification (56 bytes, align 8). */
typedef struct AfmPfGradSpecV1 {
  uint32_t struct_bytes;   /* +0  Must equal sizeof(AfmPfGradSpecV1) (56). */
  uint32_t kind;           /* +4  AFM_PF_GRAD_KIND_* (1..5). */
  uint32_t flags;          /* +8  Bitwise OR of AFM_PF_GRAD_FLAG_*. */
  uint32_t segment_blocks; /* +12 0 => full T0/default; k>=1 => ceil(N/k)+k segmented replay. */
  uint32_t n_atoms;        /* +16 Atom count for kinds 4/5 (0 for kinds 1/2/3). */
  uint32_t half_window;    /* +20 AtomSWA inclusive radius (0 => default 64). */
  uint32_t kv_mode;        /* +24 AtomWindowAttn KV mode (0=NONE, 1=CHAINED, 2=PARALLEL). */
  uint32_t ffn_mode;       /* +28 FFN mode (0=SWIGLU, 1=DOUBLE_GATE, 2=SWIGLU_UG). */
  uint32_t c_s_cond;       /* +32 Explicit conditioning width (0 => cfg.reserved[2] or C_s). */
  uint32_t rope_width;     /* +36 AtomSWA RoPE width (0 => auto from D_s & rope_layout). */
  uint8_t rope_layout;     /* +40 0=half_rot_half, 1=full_rot_half, 2=interleaved. */
  uint8_t rope_is_bf16;    /* +41 0=FP32 cos/sin, 1=BF16 cos/sin. */
  uint8_t clamp_k_window;  /* +42 AtomWindowAttn clamp k start to [0, N_atoms-128]. */
  uint8_t save_o_res;      /* +43 1 => allocate/emit BF16 O_res = bf16(O_fp32 - O_bf16). */
  uint8_t has_qk_norm;     /* +44 1 => per-head Q/K norm enabled (Diff/AtomWin/AtomSWA). */
  uint8_t has_post_ln;     /* +45 1 => post-transition LayerNorm enabled. */
  uint8_t has_gate;        /* +46 1 => attention output sigmoid gate enabled. */
  uint8_t reserved_u8;     /* +47 Must be 0. */
  uint64_t reserved;       /* +48 Must be 0. */
} AfmPfGradSpecV1;

/* Deterministic 256B-aligned tape and scratch sizing result (96 bytes, align 8). */
typedef struct AfmPfGradSizesV1 {
  uint32_t struct_bytes;       /* +0  Must equal sizeof(AfmPfGradSizesV1) (96). */
  int32_t status;              /* +4  AfmPfStatus. */
  uint64_t tape_bytes;         /* +8  Total 256B-aligned tape bytes for save/bwd. */
  uint64_t fwd_scratch_bytes;  /* +16 Forward transient scratch bytes (256B-aligned). */
  uint64_t bwd_scratch_bytes;  /* +24 Backward transient scratch bytes (256B-aligned). */
  uint64_t cublas_ws_bytes;    /* +32 Required cuBLAS workspace bytes (32 MiB). */
  uint32_t num_segments;       /* +40 ceil(num_blocks / segment_blocks). */
  uint32_t boundary_slots;     /* +44 Boundary checkpoint slots stored across save->bwd. */
  uint32_t intra_slots;        /* +48 Intra-segment replay slots reused during bwd. */
  uint32_t route_caps;         /* +52 Bitmask of AFM_PF_GRAD_RCAP_*. */
  uint64_t full_t0_tape_bytes; /* +56 Unsegmented N-slot baseline tape bytes. */
  uint64_t plan_hash_u64;      /* +64 Deterministic FNV-1a 64-bit plan hash. */
  uint64_t o_res_bytes;        /* +72 Bytes reserved in tape for O_res (0 if disabled). */
  uint64_t reserved[2];        /* +80 Zero-initialized. */
} AfmPfGradSizesV1;

/* Optional low-rank LoRA backward hook (80 bytes, align 8).
 * Computes:
 *   dA = scale * (dY @ B)^T @ X  -> [r, K] BF16 (or [K, r] iff AFM_PF_LORA_FLAG_DA_KR)
 *   dB = scale * dY^T @ (X @ A)  -> [N, r] BF16
 * Zero overhead when AfmPfGradCallV1.lora == NULL. */
typedef struct AfmPfLoraAdapterDescV1 {
  uint32_t struct_bytes; /* +0  Must equal sizeof(AfmPfLoraAdapterDescV1) (80). */
  uint32_t site_id;      /* +4  Logical block/sublayer selector (0 = apply on bwd epilogue). */
  uint32_t M;            /* +8  Token rows. */
  uint32_t K;            /* +12 Input feature width. */
  uint32_t N;            /* +16 Output feature width. */
  uint32_t r;            /* +20 Low-rank bottleneck width (>= 1). */
  float scale;           /* +24 Scaling multiplier (e.g. alpha / r). */
  uint32_t flags;        /* +28 Bitwise OR of AFM_PF_LORA_FLAG_*. */
  const void* x_in;      /* +32 [M, K] BF16 activation input. */
  const void* dy_in;     /* +40 [M, N] BF16 upstream output cotangent. */
  const void* a_w;       /* +48 [K, r] BF16 LoRA A matrix. */
  const void* b_w;       /* +56 [N, r] BF16 LoRA B matrix. */
  void* da_out;          /* +64 [r, K] BF16 (or [K, r] iff AFM_PF_LORA_FLAG_DA_KR). */
  void* db_out;          /* +72 [N, r] BF16. */
} AfmPfLoraAdapterDescV1;

/* Unified call packet for afm_pf_grad_save_v1 and afm_pf_grad_bwd_v1 (208 bytes, align 8).
 * Role mapping per kind:
 *   PAIRFORMER (1): primary=Z, aux=S, cond=NULL, bias=NULL.
 *   MSA        (2): primary=M, aux=Z, cond=NULL, bias=NULL; msa_mask_u8, seq_weights_f32.
 *   DIFF       (3): primary=A, aux=Z (nullable iff precomp), cond=s_cond, bias=pair_bias_in.
 *   ATOM_WIN   (4): primary=A, aux=z_atom (or NULL), cond=s_cond, bias=atom_pair_bias;
 *                   seq_mask_u8=atom_mask_u8, msa_mask_u8=q_win_start, seq_weights_f32=k_win_start.
 *   ATOM_SWA   (5): primary=A, aux=mod_6way (if USE_MOD_PRECOMP) else c_cond,
 *                   cond=rope_cos, bias=rope_sin; seq_mask_u8=atom_mask_u8. */
typedef struct AfmPfGradCallV1 {
  uint32_t struct_bytes;              /* +0   Must equal sizeof(AfmPfGradCallV1) (208). */
  uint32_t num_lora;                  /* +4   Number of entries in lora array (0 when NULL). */
  const AfmPfGradSpecV1* spec;        /* +8   Immutable spec (required). */
  const AfmPfConfig* cfg;             /* +16  Immutable base config (required). */
  const void* slab;                   /* +24  256B-aligned packed weight slab (required). */
  uint64_t slab_bytes;                /* +32  Slab capacity in bytes. */
  AfmBufV1 tape;                      /* +40  256B-aligned checkpoint tape (>= tape_bytes). */
  AfmBufV1 scratch;                   /* +56  256B-aligned transient scratch. */
  AfmBufV1 cublas_ws;                 /* +72  256B-aligned cuBLAS workspace (>= 32 MiB). */
  const void* seq_mask_u8;            /* +88  [L] or [N_atoms] (or [B, N_atoms]) U8 mask. */
  const void* pair_mask_2d_u8;        /* +96  [L, L] U8 pair mask (nullable). */
  const void* msa_mask_u8;            /* +104 [N_msa, L] U8 mask or [W] I32 q_window_start. */
  const void* seq_weights_f32;        /* +112 [N_msa] F32 weights or [W] I32 k_window_start. */
  const AfmPfLoraAdapterDescV1* lora; /* +120 Optional LoRA array (NULL => zero overhead). */
  const void* x_primary;              /* +128 Primary forward input (BF16). */
  const void* x_aux;                  /* +136 Auxiliary forward input (BF16, nullable). */
  const void* x_cond;                 /* +144 Conditioning / rope_cos input. */
  const void* x_bias;                 /* +152 Pair bias / rope_sin input. */
  void* y_or_dy_primary;              /* +160 save: primary out; bwd: d_primary_out. */
  void* y_or_dy_aux;                  /* +168 save: aux out; bwd: d_aux_out. */
  void* dx_primary;                   /* +176 bwd: d_primary_in. */
  void* dx_aux;                       /* +184 bwd: d_aux_in (nullable). */
  void* dx_cond;                      /* +192 bwd: d_cond_in (nullable). */
  void* dx_bias;                      /* +200 bwd: d_bias_in (nullable). */
} AfmPfGradCallV1;

/* Diagnostic route counters (64 bytes, align 8). */
typedef struct AfmPfGradRouteStatsV1 {
  uint32_t struct_bytes;         /* +0  Must equal sizeof(AfmPfGradRouteStatsV1) (64). */
  uint32_t last_kind;            /* +4  Last AFM_PF_GRAD_KIND_* dispatched. */
  uint32_t last_route_reason;    /* +8  0=TC fast path, else AFM_PF_GRAD_TA_FB_*. */
  uint32_t reserved_u32;         /* +12 Zero. */
  uint64_t tc_path_hits;         /* +16 Planar TC TriAttn bwd hits. */
  uint64_t scalar_fallback_hits; /* +24 Scalar TriAttn bwd fallback hits. */
  uint64_t fast_f1_hits;         /* +32 c128/h4/d32 folded-LN F1 hits. */
  uint64_t wide_f1_hits;         /* +40 Wide TC folded-LN F1 hits. */
  uint64_t scalar_f1_hits;       /* +48 Scalar folded-LN F1 hits. */
  uint64_t fused_dbwb_hits;      /* +56 Fused db_llh @ w_b epilogue hits. */
} AfmPfGradRouteStatsV1;

AFM_PF_EXPORT uint32_t afm_pf_grad_version_v1(void);
AFM_PF_EXPORT int32_t afm_pf_grad_query_v1(
    const AfmPfGradSpecV1* spec,
    const AfmPfConfig* cfg,
    AfmPfGradSizesV1* out_sizes);
AFM_PF_EXPORT int32_t afm_pf_grad_save_v1(const AfmPfGradCallV1* call, void* stream);
AFM_PF_EXPORT int32_t afm_pf_grad_bwd_v1(const AfmPfGradCallV1* call, void* stream);
AFM_PF_EXPORT int32_t afm_pf_grad_route_stats_v1(
    AfmPfGradRouteStatsV1* out_stats, uint32_t reset);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* AFM_PF_GRAD_V1_H_ */
