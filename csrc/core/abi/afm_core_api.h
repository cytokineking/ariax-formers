/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 */
/*
 * Framework-agnostic C-ABI boundary exported by libariax_formers_core_*.so.
 *
 * Architectural invariant: ZERO XLA, JAX, PyTorch, pybind11, or CUDA headers
 * may be included here. Framework adapters (csrc/jax_ffi/, csrc/torch_ext/)
 * link against this singleton core DSO via $ORIGIN and delegate all CUDA
 * runtime, cuBLAS, PlanCache, packing, profiling, and kernel launch work here.
 */
#ifndef AFM_CORE_API_H_
#define AFM_CORE_API_H_

#include <stddef.h>
#include <stdint.h>

#include "tc2_arch_ops.h"
#include "tc2_tape_abi.h"
#include "tc2_trunk_abi.h"
#include "tc2_weights_abi.h"

#ifndef AFM_EXPORT
#define AFM_EXPORT TC2_EXPORT
#endif

#define AFM_CORE_API_VERSION 3u

/* Architectural constants mirrored from internal headers for header-only adapters. */
#define AFM_TMPL64_BLK_BYTES 222464ULL
#define AFM_TMPL64_TAIL_BYTES 17408ULL
#define AFM_SM_C_S 384u
#define AFM_SM_C_Z 128u
#define AFM_SM_H 12u
#define AFM_SM_MAX_LAYERS 8u
#define AFM_EXT_TAPE_MAX_SLOTS 4u

#ifdef __cplusplus
extern "C" {
#endif

/* Raw stacked TriMul weight views (device pointers, leading dim = num_blocks). */
typedef struct AfmTmRawViews {
  const void* wp;
  const void* bp;
  const void* wg;
  const void* bg;
  const void* wo;
  const void* bo;
  const void* wgo;
  const void* bgo;
  const float* gi;
  const float* bi;
  const float* go;
  const float* bo_ln;
} AfmTmRawViews;

/* Raw stacked TriAttn weight views (device pointers, leading dim = num_blocks). */
typedef struct AfmTaRawViews {
  const void* wq;
  const void* wk;
  const void* wv;
  const void* wg;
  const void* wb;
  const void* gb;
  const void* wo;
  const void* bo;
  const float* gamma;
  const float* beta;
} AfmTaRawViews;

/* Arguments for afm_core_pack_evo_slab (pair-only / full 9-sublayer) and afm_core_pack_extra_msa_slab. */
typedef struct AfmEvoSlabPackArgs {
  AfmTmRawViews tm_out;
  AfmTmRawViews tm_in;
  AfmTaRawViews ta_start;
  AfmTaRawViews ta_end;
  /* OPM (full-evo uses all 8; extra-msa uses opm_ob + dummy buffers). */
  const float* opm_ln_s;
  const float* opm_ln_o;
  const void* opm_lw;
  const void* opm_rw;
  const float* opm_lb;
  const float* opm_rb;
  const void* opm_ow;
  const float* opm_ob;
  /* MSA row attention (9, full-evo only). */
  const float* mr_ln_ms;
  const float* mr_ln_mo;
  const float* mr_ln_zs;
  const float* mr_ln_zo;
  const void* mr_qkvg;
  const void* mr_feat2d;
  const float* mr_gb;
  const void* mr_wo;
  const float* mr_bo;
  /* MSA column attention (6, full-evo only). */
  const float* mc_ln_ms;
  const float* mc_ln_mo;
  const void* mc_qkvg;
  const float* mc_gb;
  const void* mc_wo;
  const float* mc_bo;
  /* MSA transition (6, full-evo only). */
  const float* mt_ln_s;
  const float* mt_ln_o;
  const void* mt_w1;
  const float* mt_b1;
  const void* mt_w2;
  const float* mt_b2;
  /* Pair transition (6, full-evo and extra-msa). */
  const float* pt_ln_s;
  const float* pt_ln_o;
  const void* pt_w1;
  const float* pt_b1;
  const void* pt_w2;
  const float* pt_b2;
  /* Caller-owned zero dummy buffers (extra-msa only). */
  const void* dummy_bf16;
  const float* dummy_f32;
  /* Target metadata and output buffer. */
  void* out_slab;
  uint64_t out_slab_bytes;
  uint32_t arch_id;
  uint32_t num_blocks;
  uint32_t fp_lo;
  uint32_t fp_hi;
} AfmEvoSlabPackArgs;

/* Arguments for afm_core_evo_fwd (covers pair-only and full 9-sublayer Evoformer;
 * Phase 2A T0 forward-only supports N_msa in [1..512] when save_for_bwd=0,
 * preset=TC2_TAPE_TIER_0_NONE, and use_dropout=0). */
typedef struct AfmEvoFwdArgs {
  const void* m_in;
  const void* z_in;
  const uint8_t* seq_mask_u8;
  const uint8_t* msa_mask_u8;
  const void* slab;
  uint64_t slab_bytes;
  const uint8_t* keep_msa_u8;
  const uint8_t* keep_pair_u8;
  const float* msa_kr_f32;
  const float* pair_kr_f32;
  void* m_out;
  void* z_out;
  void* tape_out;
  uint64_t tape_bytes;
  void* scratch_ws;
  uint64_t scratch_bytes;
  void* cublas_ws;
  uint64_t cublas_ws_bytes;
  void* tap_out;
  float* block_summary;
  uint32_t arch_id;
  uint32_t L;
  uint32_t N_msa;
  uint32_t num_blocks;
  uint32_t preset;
  uint32_t custom_save_mask;
  uint32_t graded_full_blocks;
  uint32_t graded_high_preset;
  uint32_t high_save_mask;
  uint32_t run_flags;
  int32_t block_tap_idx;
  float eps_tm_in;
  float eps_tm_out;
  float eps_ta;
  float eps_pt;
  float eps_msa;
  uint8_t is_full_evo;
  uint8_t save_for_bwd;
  uint8_t use_dropout;
  uint8_t opm_first;
  uint8_t ta_layout_mode;
  uint8_t ta_db_atomic_mode;
  uint8_t raw_block_payload;
  uint8_t include_pair_trans;
  uint64_t mxfp8_slab_epoch;
} AfmEvoFwdArgs;

/* Arguments for afm_core_evo_bwd (covers pair-only and full 9-sublayer Evoformer). */
typedef struct AfmEvoBwdArgs {
  const void* dm_out;
  const void* dz_out;
  const uint8_t* seq_mask_u8;
  const uint8_t* msa_mask_u8;
  const void* slab;
  uint64_t slab_bytes;
  const void* tape_in;
  uint64_t tape_bytes;
  const uint8_t* keep_msa_u8;
  const uint8_t* keep_pair_u8;
  const float* msa_kr_f32;
  const float* pair_kr_f32;
  void* dm_in;
  void* dz_in;
  void* scratch_ws;
  uint64_t scratch_bytes;
  void* cublas_ws;
  uint64_t cublas_ws_bytes;
  uint32_t arch_id;
  uint32_t L;
  uint32_t N_msa;
  uint32_t num_blocks;
  uint32_t preset;
  uint32_t custom_save_mask;
  uint32_t graded_full_blocks;
  uint32_t graded_high_preset;
  uint32_t high_save_mask;
  uint32_t run_flags;
  int32_t block_tap_idx;
  float eps_tm_in;
  float eps_tm_out;
  float eps_ta;
  float eps_pt;
  float eps_msa;
  uint8_t is_full_evo;
  uint8_t use_dropout;
  uint8_t opm_first;
  uint8_t ta_layout_mode;
  uint8_t ta_db_atomic_mode;
  uint8_t raw_block_payload;
  uint8_t include_pair_trans;
  uint8_t reserved;
  uint64_t mxfp8_slab_epoch;
} AfmEvoBwdArgs;

typedef struct AfmTmpl64TmRawViews {
  const float* ln_is;
  const float* ln_io;
  const void* wp;
  const float* bp;
  const void* wg;
  const float* bg;
  const float* ln_cs;
  const float* ln_co;
  const void* wo;
  const float* bo;
  const void* wgo;
  const float* bgo;
} AfmTmpl64TmRawViews;

typedef struct AfmTmpl64TaRawViews {
  const float* ln_s;
  const float* ln_o;
  const void* wqkvg;
  const void* wb;
  const float* bg;
  const void* wo;
  const float* bo;
} AfmTmpl64TaRawViews;

/* Arguments for afm_core_pack_tmpl64_slab (48 raw device inputs + tail). */
typedef struct AfmTmpl64SlabPackArgs {
  AfmTmpl64TmRawViews tm_out;
  AfmTmpl64TmRawViews tm_in;
  AfmTmpl64TaRawViews ta_start;
  AfmTmpl64TaRawViews ta_end;
  const float* pt_ln_s;
  const float* pt_ln_o;
  const void* pt_w1;
  const float* pt_b1;
  const void* pt_w2;
  const float* pt_b2;
  const float* out_ln_s;
  const float* out_ln_o;
  const void* out_w;
  const float* out_b;
  void* out_slab;
  uint64_t out_slab_bytes;
  uint32_t num_blocks;
  uint32_t reserved;
} AfmTmpl64SlabPackArgs;

typedef struct AfmTmpl64FwdArgs {
  const void* tmpl_in;
  const uint8_t* seq_mask_u8;
  const uint8_t* pair_mask_2d_u8;
  const void* slab;
  uint64_t slab_bytes;
  const uint8_t* keep_tmpl_u8;
  const float* pair_kr_f32;
  void* tmpl_out;
  void* tape_out;
  uint64_t tape_bytes;
  void* scratch_ws;
  uint64_t scratch_bytes;
  void* cublas_ws;
  uint64_t cublas_ws_bytes;
  uint32_t L;
  uint32_t num_templates;
  uint32_t num_blocks;
  float eps_tm_in;
  float eps_tm_out;
  float eps_ta;
  float eps_pt;
  float eps_out_ln;
  uint8_t use_dropout;
  uint8_t save_for_bwd;
  uint8_t full_save;
  uint8_t has_pair_mask_2d;
  uint8_t ta_first;
  uint8_t no_tail;  /* 0 = default multimer tail [L,L,128]; 1 = monomer no-tail [NT,L,L,64]. */
  uint8_t reserved[2];
} AfmTmpl64FwdArgs;

typedef struct AfmTmpl64BwdArgs {
  const void* dout;
  const uint8_t* seq_mask_u8;
  const uint8_t* pair_mask_2d_u8;
  const void* slab;
  uint64_t slab_bytes;
  const void* tape_in;
  uint64_t tape_bytes;
  const uint8_t* keep_tmpl_u8;
  const float* pair_kr_f32;
  void* din;
  void* scratch_ws;
  uint64_t scratch_bytes;
  void* cublas_ws;
  uint64_t cublas_ws_bytes;
  uint32_t L;
  uint32_t num_templates;
  uint32_t num_blocks;
  float eps_tm_in;
  float eps_tm_out;
  float eps_ta;
  float eps_pt;
  float eps_out_ln;
  uint8_t use_dropout;
  uint8_t full_save;
  uint8_t has_pair_mask_2d;
  uint8_t ta_first;
  uint8_t no_tail;  /* 0 = default multimer tail [L,L,128]; 1 = monomer no-tail [NT,L,L,64]. */
  uint8_t reserved[3];
} AfmTmpl64BwdArgs;

typedef struct AfmExtraMsaFwdArgs {
  const void* z_in;
  const uint8_t* seq_mask_u8;
  const uint8_t* extra_msa_mask_u8;
  const void* slab;
  uint64_t slab_bytes;
  const uint8_t* keep_extra_pair_u8;
  const float* pair_kr_f32;
  void* z_out;
  uint32_t* dev_err_flag_out;
  void* tape_out;
  uint64_t tape_bytes;
  void* scratch_ws;
  uint64_t scratch_bytes;
  void* cublas_ws;
  uint64_t cublas_ws_bytes;
  uint32_t arch_id;
  uint32_t L;
  uint32_t N_extra_msa;
  uint32_t num_blocks;
  uint32_t preset;
  float eps_tm_in;
  float eps_tm_out;
  float eps_ta;
  float eps_pt;
  uint8_t use_dropout;
  uint8_t save_for_bwd;
  uint8_t use_bf16_opm_denom;
  uint8_t opm_not_first;  /* 0 = default opm_first=1 (multimer); 1 = opm_first=0 (monomer). */
} AfmExtraMsaFwdArgs;

typedef struct AfmExtraMsaBwdArgs {
  const void* dz_out;
  const uint8_t* seq_mask_u8;
  const uint8_t* extra_msa_mask_u8;
  const void* slab;
  uint64_t slab_bytes;
  const void* tape_in;
  uint64_t tape_bytes;
  const uint32_t* dev_err_flag_in;
  const uint8_t* keep_extra_pair_u8;
  const float* pair_kr_f32;
  void* dz_in;
  uint32_t* dev_err_flag_out;
  void* scratch_ws;
  uint64_t scratch_bytes;
  void* cublas_ws;
  uint64_t cublas_ws_bytes;
  uint32_t arch_id;
  uint32_t L;
  uint32_t N_extra_msa;
  uint32_t num_blocks;
  uint32_t preset;
  float eps_tm_in;
  float eps_tm_out;
  float eps_ta;
  float eps_pt;
  uint8_t use_dropout;
  uint8_t use_bf16_opm_denom;
  uint8_t opm_not_first;  /* 0 = default opm_first=1 (multimer); 1 = opm_first=0 (monomer). */
  uint8_t reserved;
} AfmExtraMsaBwdArgs;

/* 46 raw FP32 StructureModule device parameter pointers (matches Tc2SmRawParams). */
typedef struct AfmSmSlabPackArgs {
  const float* single_ln_scale;
  const float* single_ln_offset;
  const float* init_proj_w;
  const float* init_proj_b;
  const float* pair_ln_scale;
  const float* pair_ln_offset;
  const float* attn2d_w;
  const float* attn2d_b;
  const float* raw_point_weights;
  const float* q_scalar_w;
  const float* k_scalar_w;
  const float* v_scalar_w;
  const float* q_scalar_b;
  const float* k_scalar_b;
  const float* v_scalar_b;
  const float* q_point_w;
  const float* q_point_b;
  const float* k_point_w;
  const float* k_point_b;
  const float* v_point_w;
  const float* v_point_b;
  const float* out_proj_w;
  const float* out_proj_b;
  const float* attn_ln_scale;
  const float* attn_ln_offset;
  const float* trans_w[3];
  const float* trans_b[3];
  const float* trans_ln_scale;
  const float* trans_ln_offset;
  const float* quat_w;
  const float* quat_b;
  const float* sc_in0_w;
  const float* sc_in0_b;
  const float* sc_in1_w;
  const float* sc_in1_b;
  const float* sc_r1a_w;
  const float* sc_r1a_b;
  const float* sc_r1b_w;
  const float* sc_r1b_b;
  const float* sc_r2a_w;
  const float* sc_r2a_b;
  const float* sc_r2b_w;
  const float* sc_r2b_b;
  const float* sc_ang_w;
  const float* sc_ang_b;
  void* out_slab;
  uint64_t out_slab_bytes;
} AfmSmSlabPackArgs;

typedef struct AfmSmFwdArgs {
  const float* single_in;
  const float* pair_in;
  const int32_t* aatype_i32;
  const uint8_t* seq_mask_u8;
  const float* init_rigid_in;
  const void* slab;
  uint64_t slab_bytes;
  const uint8_t* keep_sm_u8;
  const float* sm_kr_f32;
  float* traj_out;
  float* atom14_out;
  float* atom37_out;
  float* angles_out;
  float* act_out;
  void* tape_out;
  uint64_t tape_bytes;
  void* scratch_ws;
  uint64_t scratch_bytes;
  void* cublas_ws;
  uint64_t cublas_ws_bytes;
  uint32_t L;
  uint32_t num_layers;
  float eps;
  float position_scale;
  uint8_t use_dropout;
  uint8_t stop_rot_gradient;
  uint8_t rec0_bb_only;
  uint8_t has_init_rigid;
  uint8_t save_for_bwd;
  uint8_t use_tf32_gemm;
  uint8_t has_scalar_bias;
  uint8_t reserved;
} AfmSmFwdArgs;

typedef struct AfmSmBwdArgs {
  const float* single_in;
  const float* pair_in;
  const int32_t* aatype_i32;
  const uint8_t* seq_mask_u8;
  const float* init_rigid_in;
  const void* slab;
  uint64_t slab_bytes;
  const void* tape_in;
  uint64_t tape_bytes;
  const uint8_t* keep_sm_u8;
  const float* sm_kr_f32;
  const float* d_traj_in;
  const float* d_atom14_in;
  const float* d_atom37_in;
  const float* d_angles_in;
  const float* d_act_in;
  float* d_single_out;
  float* d_pair_out;
  void* scratch_ws;
  uint64_t scratch_bytes;
  void* cublas_ws;
  uint64_t cublas_ws_bytes;
  uint32_t L;
  uint32_t num_layers;
  float eps;
  float position_scale;
  uint8_t use_dropout;
  uint8_t stop_rot_gradient;
  uint8_t rec0_bb_only;
  uint8_t has_init_rigid;
  uint8_t use_tf32_gemm;
  uint8_t has_scalar_bias;
  uint8_t reserved[2];
} AfmSmBwdArgs;

typedef struct AfmThreefryAllArgs {
  const uint32_t* evo_root;
  const uint32_t* sm_root;
  const uint32_t* mono_tmpl_keys;
  const float* msa_p;
  const float* pair_p;
  const float* sm_p;
  uint32_t L;
  uint32_t num_main_blocks;
  uint32_t num_extra_blocks;
  uint32_t num_templates;
  uint32_t num_tmpl_blocks;
  uint32_t num_sm_layers;
  uint32_t c_m;
  uint32_t c_z;
  uint32_t c_e;
  uint32_t c_t;
  uint32_t c_s;
  int32_t opm_first;
  int32_t multimer_mode;
  int32_t include_af_split;
  int32_t template_enabled;
  int32_t has_extra_msa;
  int32_t has_tmpl;
  int32_t has_sm;
  uint8_t* keep_main_msa_u8;
  uint8_t* keep_main_pair_u8;
  uint8_t* keep_extra_pair_u8;
  uint8_t* keep_extra_msa_u8;
  uint8_t* keep_tmpl_u8;
  uint8_t* keep_sm_u8;
} AfmThreefryAllArgs;

/* --- Metadata, sizing & capture-safe validation --- */
AFM_EXPORT uint32_t afm_core_api_version(void);
AFM_EXPORT uint32_t afm_core_compiled_arch_id(void);
AFM_EXPORT const char* afm_core_status_str(Tc2Status status);
AFM_EXPORT uint64_t afm_core_weight_slab_bytes(uint32_t arch_id, uint32_t num_blocks);
AFM_EXPORT uint64_t afm_core_block_weight_bytes(uint32_t arch_id);
AFM_EXPORT uint64_t afm_core_weight_data_offset(uint32_t num_blocks);
AFM_EXPORT Tc2Status afm_core_sm_weight_slab_bytes(uint64_t* out_bytes);
AFM_EXPORT uint64_t afm_core_extra_scratch_bytes(uint32_t L, uint32_t N_msa, uint32_t mode);
AFM_EXPORT Tc2Status afm_core_meta(
    uint32_t arch_id,
    uint32_t num_blocks,
    uint32_t* out_abi_ver,
    uint32_t* out_arch_id,
    uint64_t* out_caps,
    uint64_t* out_slab_bytes,
    int32_t* out_num_sms);
AFM_EXPORT Tc2Status afm_core_extra_msa_plan_sizes(
    uint32_t arch_id,
    uint32_t L,
    uint32_t n_extra,
    uint32_t preset,
    uint64_t* out_tape_bytes,
    uint64_t* out_scratch_bytes);
AFM_EXPORT Tc2Status afm_core_extra_msa_plan_sizes_v2(
    uint32_t arch_id,
    uint32_t L,
    uint32_t n_extra,
    uint32_t preset,
    uint8_t opm_first,
    uint64_t* out_tape_bytes,
    uint64_t* out_scratch_bytes);
AFM_EXPORT Tc2Status afm_core_check_full_evo_slab(
    Tc2StreamHandle stream,
    const void* slab_ptr,
    uint64_t slab_bytes,
    uint64_t need_bytes,
    int32_t slab_is_full_evo);

/* --- Device / cuBLAS warmup --- */
AFM_EXPORT Tc2Status afm_core_warmup_dev(int dev);
AFM_EXPORT Tc2Status afm_core_warmup_blas(
    Tc2StreamHandle stream, void* cublas_ws, uint64_t cublas_ws_bytes);
AFM_EXPORT Tc2Status afm_core_warmup_aux(
    Tc2StreamHandle stream, void* cublas_ws, uint64_t cublas_ws_bytes);

/* --- Weight slab packing --- */
AFM_EXPORT Tc2Status afm_core_pack_evo_slab(
    Tc2StreamHandle stream, const AfmEvoSlabPackArgs* args, uint8_t is_full_evo);
AFM_EXPORT Tc2Status afm_core_pack_extra_msa_slab(
    Tc2StreamHandle stream, const AfmEvoSlabPackArgs* args);
AFM_EXPORT Tc2Status afm_core_pack_tmpl64_slab(
    Tc2StreamHandle stream, const AfmTmpl64SlabPackArgs* args);
AFM_EXPORT Tc2Status afm_core_pack_sm_slab(
    Tc2StreamHandle stream, const AfmSmSlabPackArgs* args);

/* --- Trunk / auxiliary / StructureModule execution --- */
AFM_EXPORT Tc2Status afm_core_evo_fwd(Tc2StreamHandle stream, const AfmEvoFwdArgs* args);
AFM_EXPORT Tc2Status afm_core_evo_fwd_ext(
    Tc2StreamHandle stream,
    const AfmEvoFwdArgs* args,
    int32_t ext_slot,
    uint64_t ext_epoch,
    uint64_t* ext_token_out);
AFM_EXPORT Tc2Status afm_core_evo_bwd(Tc2StreamHandle stream, const AfmEvoBwdArgs* args);
AFM_EXPORT Tc2Status afm_core_evo_bwd_ext(
    Tc2StreamHandle stream,
    const AfmEvoBwdArgs* args,
    int32_t ext_slot,
    uint64_t ext_epoch,
    const uint64_t* ext_token_in);
AFM_EXPORT Tc2Status afm_core_tmpl64_fwd(Tc2StreamHandle stream, const AfmTmpl64FwdArgs* args);
AFM_EXPORT Tc2Status afm_core_tmpl64_bwd(Tc2StreamHandle stream, const AfmTmpl64BwdArgs* args);
AFM_EXPORT Tc2Status afm_core_extra_msa_fwd(Tc2StreamHandle stream, const AfmExtraMsaFwdArgs* args);
AFM_EXPORT Tc2Status afm_core_extra_msa_fwd_ext(
    Tc2StreamHandle stream,
    const AfmExtraMsaFwdArgs* args,
    int32_t ext_slot,
    uint64_t ext_epoch,
    uint64_t* ext_token_out);
AFM_EXPORT Tc2Status afm_core_extra_msa_bwd(Tc2StreamHandle stream, const AfmExtraMsaBwdArgs* args);
AFM_EXPORT Tc2Status afm_core_extra_msa_bwd_ext(
    Tc2StreamHandle stream,
    const AfmExtraMsaBwdArgs* args,
    int32_t ext_slot,
    uint64_t ext_epoch,
    const uint64_t* ext_token_in);
AFM_EXPORT Tc2Status afm_core_sm_fwd(Tc2StreamHandle stream, const AfmSmFwdArgs* args);
AFM_EXPORT Tc2Status afm_core_sm_bwd(Tc2StreamHandle stream, const AfmSmBwdArgs* args);

/* --- W14-4 external fixed-base CUDA tape pool --- */
AFM_EXPORT Tc2Status afm_core_ext_tape_reserve(
    int dev,
    uint32_t slot,
    uint64_t bytes,
    uint64_t plan_hash_u64,
    uint64_t reserve_va_hint_bytes,
    uint64_t* out_base_addr,
    uint64_t* out_mapped_bytes,
    uint64_t* out_epoch,
    uint8_t* out_used_vmm);
AFM_EXPORT Tc2Status afm_core_ext_tape_query(
    int dev,
    uint32_t slot,
    uint64_t* out_base_addr,
    uint64_t* out_mapped_bytes,
    uint64_t* out_active_bytes,
    uint64_t* out_epoch,
    uint8_t* out_used_vmm);
AFM_EXPORT Tc2Status afm_core_ext_tape_release(int dev, uint32_t slot);
AFM_EXPORT Tc2Status afm_core_ext_tape_release_all(void);

/* --- W18-2 immutable pre-packed sm_120a MXFP8 weight cache --- */
AFM_EXPORT Tc2Status afm_core_mxfp8_cache_prepare(
    int dev,
    uint64_t bf16_slab_addr,
    uint64_t slab_bytes,
    uint32_t arch_id,
    uint32_t num_blocks,
    uint64_t slab_epoch,
    Tc2StreamHandle stream);
AFM_EXPORT Tc2Status afm_core_mxfp8_cache_release(
    int dev, uint64_t bf16_slab_addr, uint32_t num_blocks, uint64_t slab_epoch);
AFM_EXPORT Tc2Status afm_core_mxfp8_cache_release_all(void);
AFM_EXPORT uint64_t afm_core_mxfp8_quant_call_count(void);
AFM_EXPORT uint64_t afm_core_mxfp8_cache_entry_count(void);
AFM_EXPORT uint64_t afm_core_mxfp8_cache_bytes(void);

/* --- GPU ThreeFry-2x32 dropout mask launchers --- */
AFM_EXPORT Tc2Status afm_core_threefry_evo_masks(
    Tc2StreamHandle stream,
    const uint32_t* root_key,
    const float* msa_p,
    const float* pair_p,
    uint32_t L,
    uint32_t num_blocks,
    uint32_t c_m,
    uint32_t c_z,
    int32_t opm_first,
    int32_t write_msa,
    int32_t write_pair,
    uint32_t* carry_out,
    uint8_t* keep_msa_u8,
    uint8_t* keep_pair_u8);
AFM_EXPORT Tc2Status afm_core_threefry_tmpl_masks(
    Tc2StreamHandle stream,
    const uint32_t* tmpl_key,
    const uint32_t* mono_tmpl_keys,
    const float* pair_p,
    uint32_t L,
    uint32_t num_templates,
    uint32_t num_tmpl_blocks,
    uint32_t c_t,
    int32_t multimer_mode,
    uint8_t* keep_tmpl_u8);
AFM_EXPORT Tc2Status afm_core_threefry_sm_masks(
    Tc2StreamHandle stream,
    const uint32_t* sm_key,
    const float* sm_p,
    uint32_t L,
    uint32_t num_sm_layers,
    uint32_t c_s,
    uint8_t* keep_sm_u8);
AFM_EXPORT Tc2Status afm_core_threefry_all_masks(
    Tc2StreamHandle stream, const AfmThreefryAllArgs* args);

#if defined(__LP64__) || defined(_LP64)
#ifdef __cplusplus
static_assert(sizeof(AfmSmSlabPackArgs) == 408, "AfmSmSlabPackArgs LP64 ABI size mismatch");
static_assert(sizeof(AfmTmpl64FwdArgs) == 152, "AfmTmpl64FwdArgs LP64 ABI size mismatch");
static_assert(sizeof(AfmTmpl64BwdArgs) == 152, "AfmTmpl64BwdArgs LP64 ABI size mismatch");
static_assert(sizeof(AfmExtraMsaFwdArgs) == 160, "AfmExtraMsaFwdArgs LP64 ABI size mismatch");
static_assert(sizeof(AfmExtraMsaBwdArgs) == 168, "AfmExtraMsaBwdArgs LP64 ABI size mismatch");
#else
_Static_assert(sizeof(AfmSmSlabPackArgs) == 408, "AfmSmSlabPackArgs LP64 ABI size mismatch");
_Static_assert(sizeof(AfmTmpl64FwdArgs) == 152, "AfmTmpl64FwdArgs LP64 ABI size mismatch");
_Static_assert(sizeof(AfmTmpl64BwdArgs) == 152, "AfmTmpl64BwdArgs LP64 ABI size mismatch");
_Static_assert(sizeof(AfmExtraMsaFwdArgs) == 160, "AfmExtraMsaFwdArgs LP64 ABI size mismatch");
_Static_assert(sizeof(AfmExtraMsaBwdArgs) == 168, "AfmExtraMsaBwdArgs LP64 ABI size mismatch");
#endif
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AFM_CORE_API_H_ */
