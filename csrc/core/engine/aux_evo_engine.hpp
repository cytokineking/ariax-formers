// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// C++20 RAII orchestration engine for ariax-formers Wave 3C-1:
//   (A) C=64 TemplatePairStack (N_tmpl >= 1, 2 blocks/template, H=4, D_h=16, expand=2)
//       + optional SingleTemplateEmbedding output_layer_norm & TemplateEmbedding
//         (mean -> relu -> Linear 64->128) tail.
//   (B) 4-block C_z=128 Extra-MSA Stack (empty_extra_msa=1 exact output_b/bf16(1e-3)
//       bias injection + strict runtime guard rejecting non-empty extra_msa_mask!).
//
// Zero raw CUDA allocations; all buffers come from caller/XLA-owned operands.
// 100% CMDBUF=1 CUDA Graph capture safe after warmup().
#pragma once

#include <cstdint>

#include "../abi/tc2_arch_ops.h"
#include "../abi/tc2_tape_abi.h"
#include "../abi/tc2_trunk_abi.h"
#include "../abi/tc2_weights_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

// ===========================================================================
// Per-block byte-layout descriptor for C=64 TemplatePairStack tape & scratch.
// Matches template_stack_c64.cuh canonical sizes.
// ===========================================================================
typedef struct Tc2Tmpl64TapeLayout {
  uint64_t block_bytes;        // Bytes per (template, block) when full_save=1
  uint64_t tmpl_bytes;         // N_tmpl_blocks * block_bytes (or entry-only when full_save=0)
  uint64_t total_tape_bytes;   // N_tmpl * tmpl_bytes + optional tail bytes
  uint64_t peak_scratch_bytes; // Peak transient scratch (both fwd and bwd)
  uint64_t weight_block_bytes; // 222,464 B per block
  uint64_t weight_tail_bytes;  // 17,408 B for output_ln + output_linear(64->128)
  uint64_t total_weight_bytes; // N_tmpl_blocks * 222,464 + (has_tail ? 17,408 : 0)
  uint32_t L;
  uint32_t N_tmpl;
  uint32_t N_tmpl_blocks;
  uint8_t full_save;
  uint8_t has_tail;
  uint8_t reserved[2];
} Tc2Tmpl64TapeLayout;

typedef struct Tc2Tmpl64RunArgs {
  const Tc2ExecContext* ctx;     // stream, scratch, cublas_ws (>=32 MiB), weight_slab_base, tape_base
  const Tc2Dims* dims;           // L, C_t=64, N_tmpl>=1, N_tmpl_blocks (default 2)
  const uint8_t* seq_mask_u8;    // Optional [L] physical padding mask (NaN-poison safe)
  const uint8_t* pair_mask_2d_u8;// Optional [L, L] logical 2D mask (supports asymmetric/multichain)
  const void* tmpl_in_bf16;      // Fwd: [N_tmpl, L, L, 64] BF16
  const uint8_t* keep_tmpl_u8;   // Optional [N_tmpl, N_tmpl_blocks, 4, L, 64] U8 (exact prng_pack.py)
  const float* pair_kr_f32;      // Device scalar keep_rate (0.75f for rate=0.25)
  void* tmpl_out_bf16;           // Fwd output: [L, L, 128] BF16 (no_tail=0) OR [N_tmpl, L, L, 64] BF16 (no_tail=1)
  const void* dout_bf16;         // Bwd upstream cotangent (shape matches tmpl_out_bf16)
  void* din_bf16;                // Bwd output: [N_tmpl, L, L, 64] BF16
  float eps_tm_in;
  float eps_tm_out;
  float eps_ta;
  float eps_pt;
  float eps_out_ln;
  uint8_t use_dropout;
  uint8_t save_for_bwd;          // 0 = rec0 no-save (0 B tape), 1 = save for bwd
  uint8_t full_save;             // 1 = Tier 4 (0 replay), 0 = Tier 1 entry ckpt (1x replay)
  uint8_t no_tail;               // 0 = default multimer tail [L,L,128]; 1 = monomer no-tail [NT,L,L,64]
  uint8_t ta_first;              // 1 = monomer order (TA_start -> TA_end -> TM_out -> TM_in -> PT)
  uint8_t reserved[3];
  uint64_t weight_slab_bytes;    // Required host-verified extent of ctx->weight_slab_base
  uint32_t tmpl_weight_flags;    // Host metadata flags; MUST NOT set TC2_WFLAG_HALF_SWAPPED_INCOMING
  uint32_t reserved2;
} Tc2Tmpl64RunArgs;

#if defined(__LP64__) || defined(_LP64)
static_assert(sizeof(Tc2Tmpl64RunArgs) == 128, "Tc2Tmpl64RunArgs LP64 ABI size mismatch");
#endif

// ===========================================================================
// 4-block C_z=128 Extra-MSA Stack args (reuses W3B-2 TriMul, W3A-2 TriAttn,
// W3A-3 PairTransition through Tc2ArchOps + exact output_b / bf16(1e-3) OPM).
// ===========================================================================
typedef struct Tc2ExtraMsaRunArgs {
  const Tc2ExecContext* ctx;     // stream, scratch, cublas_ws (>=32 MiB), weight_slab_base, tape_base
  const Tc2Dims* dims;           // L, C_z=128, N_extra (default 4), empty_extra_msa MUST be 1
  const Tc2MaskViews* masks;     // seq_mask_u8[L] (required); msa_mask_u8 requires dev_err_flag_u32!
  const Tc2TapePlan* plan;       // Validated tape plan (L_eff = round_up(L,8)>=64)
  const void* z_in_bf16;         // Fwd input: [L, L, 128] BF16
  const uint8_t* keep_extra_pair_u8; // Optional [N_extra, 4, L, 128] U8 (exact prng_pack.py)
  const float* pair_kr_f32;      // Device scalar keep_rate (0.75f for rate=0.25)
  void* z_out_bf16;              // Fwd output: [L, L, 128] BF16
  const void* dz_out_bf16;       // Bwd upstream: [L, L, 128] BF16
  void* dz_in_bf16;              // Bwd output: [L, L, 128] BF16
  uint32_t* dev_err_flag_u32;    // Optional 4B device flag set to 1 if any msa_mask_u8 != 0
  float eps_tm_in;
  float eps_tm_out;
  float eps_ta;
  float eps_pt;
  uint8_t use_dropout;
  uint8_t save_for_bwd;          // 0 = rec0 no-save (0 B tape), 1 = save for bwd
  uint8_t use_bf16_opm_denom;    // 1 = bf16(1e-3) (matches AF2 bf16 extra_msa_mask), 0 = f32(1e-3)
  uint8_t add_dz;                // 1 = accumulate into dz_in_bf16
  uint8_t reserved[4];
  uint64_t weight_slab_bytes;                        // Required host-verified extent of ctx->weight_slab_base
  const Tc2WeightSlabHeader* host_weight_header;     // Required host-readable slab header (never deref device ptr!)
  const Tc2BlockWeightOffsets* host_block_weights;   // Required host-readable array (>= N_extra entries)
} Tc2ExtraMsaRunArgs;

// Pure host sizing helpers (overflow-checked, returns TC2_OK / TC2_ERR_OVERFLOW / TC2_ERR_INVALID_ARG).
TC2_EXPORT Tc2Status tc2_trunk_tmpl64_layout(
    uint32_t L, uint32_t N_tmpl, uint32_t N_tmpl_blocks,
    uint8_t full_save, uint8_t has_tail, Tc2Tmpl64TapeLayout* out);

TC2_EXPORT Tc2Status tc2_trunk_extra_msa_scratch_bytes(
    uint32_t L, uint32_t N_extra, const Tc2TapePlan* plan, uint64_t* out_bytes);

// Warmup (call once per device outside CUDA Graph capture).
TC2_EXPORT Tc2Status tc2_trunk_tmpl64_warmup(int dev, void* cublas_ws, uint64_t cublas_ws_bytes, void* stream);

// C=64 TemplatePairStack (N_tmpl x N_tmpl_blocks) fwd + bwd.
TC2_EXPORT Tc2Status tc2_trunk_tmpl64_fwd(const Tc2Tmpl64RunArgs* args);
TC2_EXPORT Tc2Status tc2_trunk_tmpl64_bwd(const Tc2Tmpl64RunArgs* args);

// 4-block C_z=128 Extra-MSA Stack fwd + bwd (dispatched through caller-provided Tc2ArchOps).
TC2_EXPORT Tc2Status tc2_trunk_extra_msa_fwd(const Tc2ArchOps* ops, const Tc2ExtraMsaRunArgs* args);
TC2_EXPORT Tc2Status tc2_trunk_extra_msa_bwd(const Tc2ArchOps* ops, const Tc2ExtraMsaRunArgs* args);

// Host-side strict empty-mask validator (for pre-capture checks outside graphs).
TC2_EXPORT Tc2Status tc2_trunk_check_empty_extra_mask_host(
    const uint8_t* mask_u8, uint64_t n_elems);

// Low-level C-ABI launchers implemented in kernels/common/template_stack_c64_tu.cu
// (internal linkage via tc2_trunk.ver, callable from aux_evo_engine.cpp & tests).
Tc2Status tc2_t64_launch_tm_fwd(
    void* stream, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    const void* w_block_ptr, uint8_t outgoing, uint8_t add_res, uint8_t save,
    const void* z_in, void* z_out,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* planes, void* tri, void* st_in, void* st_out, void* ps, void* gs,
    int L, float eps_in, float eps_out);

Tc2Status tc2_t64_launch_tm_bwd(
    void* stream, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    const void* w_block_ptr, uint8_t outgoing, uint8_t add_res, uint8_t add_dz,
    const void* z_in, const void* dy_in, void* dz_in,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_u8, const float* kr_ptr,
    const void* planes, const void* tri, const void* st_in, const void* st_out,
    const void* ps, const void* gs,
    void* d_tri, void* d_lnx_g, void* d_planes, void* planes_san,
    int L, float eps_in, float eps_out);

Tc2Status tc2_t64_launch_ta_fwd(
    void* stream, const void* w_block_ptr, uint8_t ending, uint8_t add_res, uint8_t save,
    const void* z_in, void* z_out,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* qkvg, void* bias, void* o_buf, void* lse, void* st_in,
    int L, float eps);

Tc2Status tc2_t64_launch_ta_bwd(
    void* stream, const void* w_block_ptr, uint8_t ending, uint8_t add_res, uint8_t add_dz,
    const void* z_in, const void* dy_in, void* dz_in,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_u8, const float* kr_ptr,
    const void* qkvg, const void* bias, const void* o_buf, const void* lse, const void* st_in,
    void* dqkvg, void* do_buf, void* delta, void* dbias_f32,
    int L, float eps);

Tc2Status tc2_t64_launch_pt_fwd(
    void* stream, const void* w_block_ptr, uint8_t add_res, uint8_t save,
    const void* z_in, void* z_out, const uint8_t* seq_mask,
    void* relu_1bit, void* st_in, int L, float eps);

Tc2Status tc2_t64_launch_pt_bwd(
    void* stream, const void* w_block_ptr, uint8_t add_res, uint8_t add_dz,
    const void* z_in, const void* dy_in, void* dz_in, const uint8_t* seq_mask,
    const void* relu_1bit, const void* st_in, int L, float eps);

Tc2Status tc2_t64_launch_ln_fwd(
    void* stream, const void* gamma_f32, const void* beta_f32,
    const void* x_in, void* y_out, void* st_out,
    const uint8_t* seq_mask, int L, float eps);

Tc2Status tc2_t64_launch_ln_bwd(
    void* stream, const void* gamma_f32,
    const void* x_in, const void* dy_in, const void* st_in, void* dx_out,
    const uint8_t* seq_mask, int L);

Tc2Status tc2_t64_launch_tail_fwd(
    void* stream, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    const void* w_tail_ptr, const void* summed_in, void* avg_relu_buf,
    void* gemm_tmp, void* out_128, const uint8_t* seq_mask, int L, int N_tmpl);

Tc2Status tc2_t64_launch_tail_bwd(
    void* stream, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    const void* w_tail_ptr, const void* summed_in, const void* dout_128,
    void* d_relu_buf, void* d_tmpl_out, const uint8_t* seq_mask, int L, int N_tmpl);

Tc2Status tc2_t64_launch_add_bf16(
    void* stream, const void* a, const void* b, void* out,
    const uint8_t* seq_mask, int L);

Tc2Status tc2_t64_launch_opm_bias_add(
    void* stream, const void* z_in, const float* opm_out_b_f32,
    const uint8_t* seq_mask, const uint8_t* extra_msa_mask, uint32_t* dev_err_flag,
    void* z_out, int L, int N_extra, uint8_t use_bf16_denom);

Tc2Status tc2_t64_launch_check_empty_mask(
    void* stream, const uint8_t* extra_msa_mask, uint32_t* dev_err_flag,
    uint64_t total_bytes, uint8_t reset_flag);

Tc2Status tc2_t64_launch_cond_accum_bf16(
    void* stream, void* dst, const void* src, const uint32_t* dev_err_flag, uint64_t total_elems);

Tc2Status tc2_t64_launch_gate_on_flag(
    void* stream, void* buf, uint64_t bytes, const uint32_t* dev_err_flag);

Tc2Status tc2_t64_launch_masked_copy_bf16(
    void* stream, void* dst, const void* src, const uint8_t* seq_mask, int L);

Tc2Status tc2_t64_launch_c128_pad_pair(
    void* stream, const void* src, void* dst, const uint8_t* seq_mask, int L, int Lp);

Tc2Status tc2_t64_launch_c128_unpad_pair(
    void* stream, const void* src, void* dst, const uint8_t* seq_mask, int L, int Lp);

Tc2Status tc2_t64_launch_c128_pad_mask_keep(
    void* stream, const uint8_t* mask_in, uint8_t* mask_out,
    const uint8_t* keep_in, uint8_t* keep_out, int L, int Lp);

Tc2Status tc2_t64_launch_copy_async(
    void* stream, void* dst, const void* src, uint64_t bytes);

Tc2Status tc2_t64_launch_zero_async(
    void* stream, void* dst, uint64_t bytes);

// W4-4 Batched v2 C=64 TemplatePairStack launchers (N_tmpl >= 1, strided bases).
Tc2Status tc2_t64_launch_tm_fwd_batch(
    void* stream, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    void* gemm_ptrs_ws, uint64_t gemm_ptrs_bytes,
    const void* w_block_ptr, uint8_t outgoing, uint8_t add_res, uint8_t save,
    const void* z_in, int64_t z_in_t_stride_bf,
    void* z_out, int64_t z_out_t_stride_bf,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_base, int64_t keep_t_stride_u8, const float* kr_ptr,
    void* planes, int64_t planes_b_stride_bf, int64_t planes_t_stride_bf,
    void* tri, int64_t tri_t_stride_bf,
    void* st_in, int64_t st_in_t_stride_f32,
    void* st_out, int64_t st_out_t_stride_f32,
    void* ps, int64_t ps_t_stride_bf,
    void* gs, int64_t gs_t_stride_bf,
    int L, int N_tmpl, float eps_in, float eps_out);

Tc2Status tc2_t64_launch_tm_bwd_batch(
    void* stream, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    const void* w_block_ptr, uint8_t outgoing, uint8_t add_res, uint8_t add_dz,
    const void* z_in, int64_t z_in_t_stride_bf,
    const void* dy_in, int64_t dy_t_stride_bf,
    void* dz_in, int64_t dz_t_stride_bf,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_base, int64_t keep_t_stride_u8, const float* kr_ptr,
    const void* planes, int64_t planes_b_stride_bf, int64_t planes_t_stride_bf,
    const void* tri, int64_t tri_t_stride_bf,
    const void* st_in, int64_t st_in_t_stride_f32,
    const void* st_out, int64_t st_out_t_stride_f32,
    const void* ps, int64_t ps_t_stride_bf,
    const void* gs, int64_t gs_t_stride_bf,
    void* d_tri, void* d_lnx_g, void* d_planes, void* planes_san,
    int L, int N_tmpl, float eps_in, float eps_out, uint8_t skip_sanitize);

Tc2Status tc2_t64_launch_ta_fwd_batch(
    void* stream, const void* w_block_ptr, uint8_t ending, uint8_t add_res, uint8_t save,
    const void* z_in, int64_t z_in_t_stride_bf,
    void* z_out, int64_t z_out_t_stride_bf,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_base, int64_t keep_t_stride_u8, const float* kr_ptr,
    void* qkvg, int64_t qkvg_t_stride_bf,
    void* bias, int64_t bias_t_stride_bf,
    void* o_buf, int64_t o_t_stride_bf,
    void* lse, int64_t lse_t_stride_f32,
    void* st_in, int64_t st_in_t_stride_f32,
    int L, int N_tmpl, float eps);

Tc2Status tc2_t64_launch_ta_bwd_batch(
    void* stream, const void* w_block_ptr, uint8_t ending, uint8_t add_res, uint8_t add_dz,
    const void* z_in, int64_t z_in_t_stride_bf,
    const void* dy_in, int64_t dy_t_stride_bf,
    void* dz_in, int64_t dz_t_stride_bf,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_base, int64_t keep_t_stride_u8, const float* kr_ptr,
    const void* qkvg, int64_t qkvg_t_stride_bf,
    const void* bias, int64_t bias_t_stride_bf,
    const void* o_buf, int64_t o_t_stride_bf,
    const void* lse, int64_t lse_t_stride_f32,
    const void* st_in, int64_t st_in_t_stride_f32,
    void* dqkvg, void* do_buf, void* delta, void* dbias_f32,
    int L, int N_tmpl, float eps, void* dq_f32);

Tc2Status tc2_t64_launch_pt_fwd_batch(
    void* stream, const void* w_block_ptr, uint8_t add_res, uint8_t save,
    const void* z_in, int64_t z_in_t_stride_bf,
    void* z_out, int64_t z_out_t_stride_bf,
    const uint8_t* seq_mask,
    void* relu_1bit, int64_t relu_t_stride_u32,
    void* st_in, int64_t st_t_stride_f32,
    int L, int N_tmpl, float eps);

Tc2Status tc2_t64_launch_pt_bwd_batch(
    void* stream, const void* w_block_ptr, uint8_t add_res, uint8_t add_dz,
    const void* z_in, int64_t z_in_t_stride_bf,
    const void* dy_in, int64_t dy_t_stride_bf,
    void* dz_in, int64_t dz_t_stride_bf,
    const uint8_t* seq_mask,
    const void* relu_1bit, int64_t relu_t_stride_u32,
    const void* st_in, int64_t st_t_stride_f32,
    int L, int N_tmpl, float eps);

Tc2Status tc2_t64_launch_masked_copy_batch(
    void* stream, void* dst, int64_t dst_t_stride_bf,
    const void* src, int64_t src_t_stride_bf,
    const uint8_t* seq_mask, int L, int N_tmpl);

Tc2Status tc2_t64_launch_tail_fwd_batch(
    void* stream, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    const void* w_tail_ptr,
    const void* z_final_base, int64_t z_t_stride_bf,
    void* t_pre_base, int64_t pre_t_stride_bf,
    void* t_st_base, int64_t st_t_stride_f32,
    void* sum_tape_out, void* avg_relu_buf,
    void* gemm_tmp, void* out_128,
    const uint8_t* seq_mask, int L, int N_tmpl, float eps_out_ln);

Tc2Status tc2_t64_launch_ln_bwd_batch(
    void* stream, const void* gamma_f32,
    const void* x_base, int64_t x_t_stride_bf,
    const void* dy_in,
    const void* st_base, int64_t st_t_stride_f32,
    void* dx_base, int64_t dx_t_stride_bf,
    const uint8_t* seq_mask, int L, int N_tmpl);

Tc2Status tc2_t64_launch_c128_pad_keep_batch(
    void* stream, const uint8_t* keep_in, uint8_t* keep_out,
    int L, int Lp, int n_slices);

// W15-HF1 capture-safe TMPL64_PAD8 kernels (no cudaMemcpy2DAsync/cudaMemset2DAsync/cudaMemsetAsync).
Tc2Status tc2_t64_launch_pad_c64_batch(
    void* stream, const void* src, void* dst,
    uint32_t L, uint32_t Lp, uint32_t nt);

Tc2Status tc2_t64_launch_unpad_c64_batch(
    void* stream, const void* src, void* dst,
    uint32_t L, uint32_t Lp, uint32_t nt);

Tc2Status tc2_t64_launch_pad_pm2d(
    void* stream, const uint8_t* src, uint8_t* dst,
    uint32_t L, uint32_t Lp);

Tc2Status tc2_t64_launch_pad_keep(
    void* stream, const uint8_t* src, uint8_t* dst,
    uint32_t L, uint32_t Lp, uint32_t n_slices);

Tc2Status tc2_t64_launch_pad_mask(
    void* stream, const uint8_t* seq_mask_u8, uint8_t* m_pad,
    uint32_t L, uint32_t Lp);

#ifdef __cplusplus
}  /* extern "C" */
#endif
