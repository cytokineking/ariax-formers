/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
#ifndef TC2_ARCH_OPS_H_
#define TC2_ARCH_OPS_H_

#include <stdint.h>

#include "tc2_tape_abi.h"
#include "tc2_trunk_abi.h"
#include "tc2_weights_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque CUDA stream handle (compatible with cudaStream_t without requiring CUDA headers). */
typedef void* Tc2StreamHandle;

/* Common XLA-owned workspace/execution context passed by value into every op.
 * ZERO indirect Tc2LaunchHeader pointer redirection is permitted for cuBLAS/TMA safety.
 */
typedef struct Tc2ExecContext {
  Tc2StreamHandle stream;
  void* scratch_ptr;
  uint64_t scratch_bytes;
  void* cublas_ws_ptr;
  uint64_t cublas_ws_bytes;  /* TC2_CUBLAS_WS_BYTES (32 MiB) when cuBLAS is used. */
  const void* weight_slab_base;
  void* tape_base;
  uint64_t tape_bytes;
  uint32_t device_ordinal;
  uint32_t arch_id;
} Tc2ExecContext;

typedef struct Tc2PackBlockArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const void* raw_params_ptr;
  uint64_t raw_params_bytes;
  void* out_slab_base;
  uint64_t out_slab_bytes;
  Tc2BlockWeightOffsets* out_offsets;
  uint32_t block_index;
  uint32_t reserved;
} Tc2PackBlockArgs;

typedef struct Tc2TriMulFwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView z_in;
  Tc2TensorView z_out;
  Tc2LnStatsOut ln_stats_out;
  const float* prev_ln_stats;  /* Optional 8-byte FP32 (mean, rstd) from prior sublayer. */
  const uint8_t* keep_u8;      /* Optional [L, C_z] dropout mask (NULL when skipped). */
  const float* keep_rate_ptr;  /* Device scalar keep_rate (BF16-matched divisor). */
  float eps_in;
  float eps_out;
  uint8_t outgoing;            /* 1 = outgoing, 0 = incoming (weights pre-swapped). */
  uint8_t add_residual;
  uint8_t save_for_bwd;
  uint8_t reserved;
} Tc2TriMulFwdArgs;

typedef struct Tc2TriMulBwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView z_in;
  Tc2ConstTensorView dz_out;
  Tc2TensorView dz_in;
  Tc2CotangentSpec cotangent;
  const uint8_t* keep_u8;
  const float* keep_rate_ptr;
  float eps_in;
  float eps_out;
  uint8_t outgoing;
  uint8_t add_residual;
  uint8_t reserved[2];
} Tc2TriMulBwdArgs;

typedef struct Tc2TriAttnFwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView z_in;
  Tc2TensorView z_out;
  Tc2LnStatsOut ln_stats_out;
  const float* prev_ln_stats;
  const uint8_t* keep_u8;
  const float* keep_rate_ptr;
  float eps;
  uint8_t ending;              /* 0 = starting (per_row), 1 = ending (per_column). */
  uint8_t add_residual;
  uint8_t save_for_bwd;
  uint8_t reserved;
} Tc2TriAttnFwdArgs;

typedef struct Tc2TriAttnBwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView z_in;
  Tc2ConstTensorView dz_out;
  Tc2TensorView dz_in;
  Tc2CotangentSpec cotangent;
  const uint8_t* keep_u8;
  const float* keep_rate_ptr;
  float eps;
  uint8_t ending;
  uint8_t add_residual;
  uint8_t reserved[2];
} Tc2TriAttnBwdArgs;

typedef struct Tc2PairTransFwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView z_in;
  Tc2TensorView z_out;
  Tc2LnStatsOut ln_stats_out;
  const float* prev_ln_stats;
  float eps;
  uint8_t add_residual;
  uint8_t save_for_bwd;
  uint8_t reserved[2];  /* reserved[0]: 1 = skip_out (mask+stats only; z_out.ptr must be NULL). */
} Tc2PairTransFwdArgs;

typedef struct Tc2PairTransBwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView z_in;
  Tc2ConstTensorView dz_out;
  Tc2TensorView dz_in;
  Tc2CotangentSpec cotangent;
  float eps;
  uint8_t add_residual;
  uint8_t reserved[3];
} Tc2PairTransBwdArgs;

typedef struct Tc2OpmFwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView m_in;
  Tc2ConstTensorView z_in;
  Tc2TensorView z_out;
  Tc2ConstTensorView opm_inv_norm;  /* Optional cached 1 / (1e-3 + sum_s m_si m_sj). */
  Tc2LnStatsOut ln_stats_out;
  float eps;
  uint8_t add_residual;
  uint8_t save_for_bwd;
  uint8_t reserved[2];
} Tc2OpmFwdArgs;

typedef struct Tc2OpmBwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView m_in;
  Tc2ConstTensorView dz_out;
  Tc2TensorView dm_in;
  Tc2TensorView dz_in;
  Tc2ConstTensorView opm_inv_norm;
  Tc2CotangentSpec cotangent;
  float eps;
  uint8_t add_residual;
  uint8_t reserved[3];
} Tc2OpmBwdArgs;

typedef struct Tc2MsaRowFwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView m_in;
  Tc2ConstTensorView z_in;
  Tc2TensorView m_out;
  const uint8_t* keep_u8;      /* Optional [L, C_m] dropout mask (rate 0.15). */
  const float* keep_rate_ptr;
  float eps;
  uint8_t add_residual;
  uint8_t save_for_bwd;
  uint8_t reserved[2];
} Tc2MsaRowFwdArgs;

typedef struct Tc2MsaRowBwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView m_in;
  Tc2ConstTensorView z_in;
  Tc2ConstTensorView dm_out;
  Tc2TensorView dm_in;
  Tc2TensorView dz_in;
  Tc2CotangentSpec cotangent;
  const uint8_t* keep_u8;
  const float* keep_rate_ptr;
  float eps;
  uint8_t add_residual;
  uint8_t reserved[3];
} Tc2MsaRowBwdArgs;

typedef struct Tc2MsaColFwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView m_in;
  Tc2TensorView m_out;
  float eps;
  uint8_t add_residual;
  uint8_t save_for_bwd;
  uint8_t is_global;           /* 1 = Extra-MSA MSAColumnGlobalAttention. */
  uint8_t reserved;
} Tc2MsaColFwdArgs;

typedef struct Tc2MsaColBwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView m_in;
  Tc2ConstTensorView dm_out;
  Tc2TensorView dm_in;
  Tc2CotangentSpec cotangent;
  float eps;
  uint8_t add_residual;
  uint8_t is_global;
  uint8_t reserved[2];
} Tc2MsaColBwdArgs;

typedef struct Tc2MsaTransFwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView m_in;
  Tc2TensorView m_out;
  float eps;
  uint8_t add_residual;
  uint8_t save_for_bwd;
  uint8_t reserved[2];
} Tc2MsaTransFwdArgs;

typedef struct Tc2MsaTransBwdArgs {
  const Tc2ExecContext* ctx;
  const Tc2Dims* dims;
  const Tc2MaskViews* masks;
  const Tc2SublayerWeightDesc* weights;
  const Tc2BlockTapeDesc* tape;
  Tc2ConstTensorView m_in;
  Tc2ConstTensorView dm_out;
  Tc2TensorView dm_in;
  Tc2CotangentSpec cotangent;
  float eps;
  uint8_t add_residual;
  uint8_t reserved[3];
} Tc2MsaTransBwdArgs;

/* Per-architecture C-ABI dispatch vtable (sm_120a, sm_90a, sm_80/86/89, sm_100a hook). */
typedef struct Tc2ArchOps {
  uint32_t abi_version;
  uint32_t arch_id;
  uint64_t fusion_caps;

  Tc2Status (*pack_evo_block)(const Tc2PackBlockArgs* args);

  Tc2Status (*trimul_fwd)(const Tc2TriMulFwdArgs* args);
  Tc2Status (*trimul_bwd)(const Tc2TriMulBwdArgs* args);

  Tc2Status (*triattn_fwd)(const Tc2TriAttnFwdArgs* args);
  Tc2Status (*triattn_bwd)(const Tc2TriAttnBwdArgs* args);

  Tc2Status (*pair_trans_fwd)(const Tc2PairTransFwdArgs* args);
  Tc2Status (*pair_trans_bwd)(const Tc2PairTransBwdArgs* args);

  Tc2Status (*opm_fwd)(const Tc2OpmFwdArgs* args);
  Tc2Status (*opm_bwd)(const Tc2OpmBwdArgs* args);

  Tc2Status (*msa_row_fwd)(const Tc2MsaRowFwdArgs* args);
  Tc2Status (*msa_row_bwd)(const Tc2MsaRowBwdArgs* args);

  Tc2Status (*msa_col_fwd)(const Tc2MsaColFwdArgs* args);
  Tc2Status (*msa_col_bwd)(const Tc2MsaColBwdArgs* args);

  Tc2Status (*msa_trans_fwd)(const Tc2MsaTransFwdArgs* args);
  Tc2Status (*msa_trans_bwd)(const Tc2MsaTransBwdArgs* args);
} Tc2ArchOps;

TC2_EXPORT Tc2Status tc2_trunk_get_arch_ops(uint32_t arch_id, const Tc2ArchOps** out_ops);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* TC2_ARCH_OPS_H_ */
