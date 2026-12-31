// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
// Strict RAII C++20 1-block & 48-block Evoformer trunk driver.
// Zero raw CUDA allocations; all buffers come from XLA-owned FFI operands.

// Core headers use #ifdef TC2_HAS_CUDA, so normalize an explicit host-only build first.
#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA == 0)
#undef TC2_HAS_CUDA
#endif

#include "../core/tc2_tape_planner.hpp"
#include "afm_env.hpp"
#include "deep_msa_fwd.hpp"
#include "../core/tc2_trunk_internal.hpp"
#include "../core/tc2_weight_layout.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

#include "../core/tc2_raii.hpp"

#if defined(TC2_HAS_CUDA)
// V7-EXACT Wave 5 champions (common W5-MR, sm_90a W5-H100-TM & W5-FUSE, sm_120a W5-BW-TA & W5-FUSE).
extern "C" {
Tc2Status tc2_trunk_mr_v2_warmup(int dev);
Tc2Status tc2_trunk_mr_v2_fwd(const Tc2MsaRowFwdArgs* args);
Tc2Status tc2_trunk_mr_v2_bwd(const Tc2MsaRowBwdArgs* args);
Tc2Status tc2_trunk_mxfp8_tape_warmup(int dev);
Tc2Status tc2_trunk_mxfp8_save_z_slice(
    const void* z_a, const void* z_b_opt, void* z_live_out_opt,
    void* tape_base, uint64_t tape_bytes, Tc2TapeSlice slice,
    uint64_t n_rows, void* stream_v);
Tc2Status tc2_trunk_mxfp8_load_z_slice_bf16(
    const void* tape_base, uint64_t tape_bytes, Tc2TapeSlice slice,
    void* dst_bf16, uint64_t n_rows, void* stream_v);
Tc2Status tc2_trunk_mxfp8_pack_k32_soa(
    const void* src_bf16, void* tape_slice_base, uint64_t n_elems, void* stream_v);
Tc2Status tc2_trunk_mxfp8_unpack_k32_soa(
    const void* tape_slice_base, void* dst_bf16, uint64_t n_elems, void* stream_v);
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
__attribute__((weak)) int tc2_sm120a_bw_tma_enabled() noexcept;
#endif
}  // extern "C"
// W4-2B / W4-1B (sm_120a) and W4-2B / W4-1A (sm_90a) entrypoints.
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
namespace tc2_tm_c4_sm90 {
Tc2Status warmup_v5(int dev);
Tc2Status trimul_c4_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status trimul_c4_bwd(const Tc2TriMulBwdArgs* args);
}  // namespace tc2_tm_c4_sm90
namespace tc2::sm90a_k1k3b {
Tc2Status tc2_sm90a_trimul_k1k3b_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_sm90a_trimul_k1k3b_bwd(const Tc2TriMulBwdArgs* args);
}  // namespace tc2::sm90a_k1k3b
namespace tc2::sm90a_onchip {
Tc2Status tc2_sm90a_triattn_onchip_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_sm90a_triattn_onchip_bwd(const Tc2TriAttnBwdArgs* args);
}  // namespace tc2::sm90a_onchip
extern "C" {
Tc2Status tc2_trunk_sm90a_tm_v6_warmup(int dev);
Tc2Status tc2_trunk_sm90a_tm_v6_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_trunk_sm90a_tm_v6_bwd(const Tc2TriMulBwdArgs* args);
int tc2_w5_fuse_sm90_warmup(void* stream_v);
int tc2_sm90_tm_persist_warmup(int dev);
int tc2_sm90_tm_persist_k1(
    int L, int Ls, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream);
__attribute__((weak)) int tc2_sm90_tm_persist_k1_ab(
    int L, int Ls_tri, int Ls_ab, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream);
int tc2_sm90_tm_persist_k3(
    int L, int Ls, float eps_in, float eps_out, int add_res, int save_gp,
    const void* tri, const void* z_in, const void* mask_u8,
    const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* g_out_cache, void* y_proj_cache, void* z_out, void* stream);
__attribute__((weak)) int tc2_sm90_tm_k2_tma_warmup(int dev);
int tc2_w10_sm90_ta_f1_warmup(void* stream_v);
int tc2_w10_sm90_ta_f1_only(
    int L, float eps, int ending,
    const void* x, const uint8_t* mask_u8,
    const void* w4, const void* wb16,
    const float* gamma, const float* beta,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf, void* sbias_buf,
    int* any_live_ws, void* stream_p);
int tc2_w5_fuse_sm90_tm_pair_s1_fwd(
    const void* mask, const void* z1, void* z2_write, const void* z2_read, void* z3,
    const void* w1_o, const void* wo_o, const void* wgo_o,
    const void* bg_o, const void* bp_o, const void* bo_o, const void* bgo_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* w1_i, const void* wo_i, const void* wgo_i,
    const void* bg_i, const void* bp_i, const void* bo_i, const void* bgo_i,
    const void* gi_i, const void* bi_i, const void* go_i, const void* bo_ln_i,
    const void* keep0, const void* keep1, const void* kr_ptr,
    void* planes_o, void* tri_o, void* g_out_c0, void* y_proj_c0,
    void* planes_i, void* tri_i, void* g_out_c1, void* y_proj_c1,
    int L, int Ls, float eps_in, float eps_out, void* stream_v);
int tc2_w5_fuse_sm90_tm_pair_s1_fwd_ab(
    const void* mask, const void* z1, void* z2_write, const void* z2_read, void* z3,
    const void* w1_o, const void* wo_o, const void* wgo_o,
    const void* bg_o, const void* bp_o, const void* bo_o, const void* bgo_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* w1_i, const void* wo_i, const void* wgo_i,
    const void* bg_i, const void* bp_i, const void* bo_i, const void* bgo_i,
    const void* gi_i, const void* bi_i, const void* go_i, const void* bo_ln_i,
    const void* keep0, const void* keep1, const void* kr_ptr,
    void* planes_o, void* tri_o, void* g_out_c0, void* y_proj_c0,
    void* planes_i, void* tri_i, void* g_out_c1, void* y_proj_c1,
    int L, int Ls, int Ls_ab, float eps_in, float eps_out, void* stream_v);
int tc2_w5_fuse_sm90_tm_pair_s1_bwd(
    const void* mask, const void* z1, const void* z2, const void* dy_in, void* dz_mid_ws, void* dz1_out,
    const void* w1_o, const void* wo_o, const void* wgo_o,
    const void* bg_o, const void* bo_o, const void* bgo_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* w1_i, const void* wo_i, const void* wgo_i,
    const void* bg_i, const void* bo_i, const void* bgo_i,
    const void* gi_i, const void* bi_i, const void* go_i, const void* bo_ln_i,
    const void* keep0, const void* keep1, const void* kr_ptr,
    const void* planes_o, const void* tri_o, const void* g_out_c0, const void* y_proj_c0,
    const void* planes_i, const void* tri_i, const void* g_out_c1, const void* y_proj_c1,
    void* dxg_ws, void* dt_ws, void* dl_ws, void* dr_ws,
    int L, int Ls, float eps_in, float eps_out, int preserve_fp32_res, void* stream_v);
int tc2_w5_fuse_sm90_tm_pair_s1_bwd_ab(
    const void* mask, const void* z1, const void* z2, const void* dy_in, void* dz_mid_ws, void* dz1_out,
    const void* w1_o, const void* wo_o, const void* wgo_o,
    const void* bg_o, const void* bo_o, const void* bgo_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* w1_i, const void* wo_i, const void* wgo_i,
    const void* bg_i, const void* bo_i, const void* bgo_i,
    const void* gi_i, const void* bi_i, const void* go_i, const void* bo_ln_i,
    const void* keep0, const void* keep1, const void* kr_ptr,
    const void* planes_o, const void* tri_o, const void* g_out_c0, const void* y_proj_c0,
    const void* planes_i, const void* tri_i, const void* g_out_c1, const void* y_proj_c1,
    void* dxg_ws, void* dt_ws, void* dl_ws, void* dr_ws,
    int L, int Ls, int Ls_ab, float eps_in, float eps_out, int preserve_fp32_res, void* stream_v);
uint64_t tc2_trunk_fp8_v2_sm90a_pt_packed_bytes();
int tc2_trunk_fp8_v2_sm90a_pt_enabled();
Tc2Status tc2_trunk_fp8_v2_sm90a_pt_warmup(int dev);
Tc2Status tc2_trunk_fp8_v2_sm90a_pt_quant_weights(
    const void* bf16_slab_sublayer, void* fp8_packed_out, void* stream_v);
Tc2Status tc2_trunk_fp8_v2_sm90a_pt_fwd_q(
    const Tc2PairTransFwdArgs* args, const void* fp8_packed_weights);
Tc2Status tc2_trunk_fp8_v2_sm90a_pt_bwd_q(
    const Tc2PairTransBwdArgs* args, const void* fp8_packed_weights);
int tc2_w4_2b_h100_warmup();
int tc2_w4_2b_h100_tm_fwd(
    int L, int Ls, float eps_in, float eps_out, int outgoing, int add_res, int save_for_bwd,
    const void* z, const uint8_t* mask_u8,
    const void* w1, const void* wt5, const void* wo, const void* wgo,
    const float* bg_bias, const float* bp_bias, const float* bo_bias, const float* bgo_bias,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    void* planes_buf, void* tri_buf, void* xn_buf, void* out,
    const void* wb_ta, const float* gamma_ta, const float* beta_ta, float eps_ta,
    float bias_scale, float bias_masked_val, void* bias_out,
    int force_fallback, int stage_mask, void* stream);
int tc2_w41a_ta_warmup();
int tc2_w41a_ta_fwd(
    int L, float eps, int ending, int add_res, int save_mode, int fwd_mode,
    const void* x, const uint8_t* mask_u8,
    const void* w4, const void* wb16, const float* wb_f32, const float* gb_f32, const float* bo_f32,
    const void* wo, const float* gamma, const float* beta,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const void* bias_in_opt,
    void* bias_out_opt, const float* gamma_next, const float* beta_next, const void* wb16_next,
    float eps_next, int bias_out_tr,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    void* sbias_buf, void* o_buf, float* lse_buf,
    int* flags_ws, int* any_live_ws,
    void* out, void* stream);
int tc2_w41a_ta_bwd(
    int L, float eps, int ending, int add_res, int add_dz, int bwd_mode,
    const void* x, const void* dy, const uint8_t* mask_u8,
    const void* w4, const void* wb16, const float* wb_f32, const float* gb_f32, const float* bo_f32,
    const void* wo, const float* gamma, const float* beta,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    const void* sbias_buf, const void* o_buf, const float* lse_buf,
    void* dO_ws, void* dG_ws, void* dq_ws, void* dk_ws, void* dv_ws,
    float* delta_ws, float* dbias_ws,
    void* dx_out, void* stream);
int tc2_w8_ta_warmup();
int tc2_w8_ta_register_qtail_stream(void* main_stream_p, void* side_stream_p);
int tc2_w8_ta_fwd(
    int L, float eps, int ending, int add_res, int save_mode,
    const void* x, const uint8_t* mask_u8,
    const void* w4, const void* wb16, const float* gb_f32, const float* bo_f32,
    const void* wo, const float* gamma, const float* beta,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const void* bias_in_opt, int bias_in_ld,
    void* bias_out_opt, const float* gamma_next, const float* beta_next, const void* wb16_next,
    float eps_next, int bias_out_tr,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    void* sbias_buf, void* o_buf, float* lse_buf,
    int* any_live_ws,
    void* out, void* stream_p);
int tc2_w8_ta_bwd(
    int L, float eps, int ending, int add_res, int add_dz,
    const void* x, const void* dy, const uint8_t* mask_u8,
    const void* w4, const float* wb_f32, const float* gb_f32, const void* wo, const float* gamma,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const void* q_buf, const void* k_buf, const void* v_buf, const void* g_buf,
    const void* sbias_buf, int bias_in_ld, const void* o_buf, const float* lse_buf,
    void* dO_ws, void* dG_ws, void* dq_ws, void* dk_ws, void* dv_ws,
    float* delta_ws, float* dbias_ws,
    void* dx_out, void* stream_p);
}  // extern "C"
#else
extern "C" {
Tc2Status tc2_trunk_sm120a_ta_v6_warmup(int dev);
Tc2Status tc2_trunk_sm120a_ta_v6_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_trunk_sm120a_ta_v6_bwd(const Tc2TriAttnBwdArgs* args);
int tc2_trunk_sm120a_ta_v6_fwd_cabi(
    const void* x, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1, const void* wo, const void* bo_bf16,
    const void* bias_in_opt, void* out, float* stats,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    void* bias_buf, void* bias_t_buf, void* o_buf, float* lse_buf,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* scratch_ptr, size_t scratch_bytes,
    int L, int transposed, float eps, int save_for_bwd, int add_res,
    int dev, void* stream);
int tc2_trunk_sm120a_ta_v6_bwd_cabi(
    const void* x, const void* dout, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1,
    const void* wp_b1, const void* wb, const void* wo, const float* gamma,
    const void* q_tape, const void* k_tape, const void* v_tape, const void* g_tape,
    const void* bias, const void* bias_t_in, const void* o_tape,
    const float* lse, const float* stats,
    void* dpair, void* scratch_ptr, size_t scratch_bytes,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int transposed, int add_res, int add_dz,
    int tape_mode, void* stream);
int tc2_w10c_sm120a_ta_v6_olse_warmup(int dev);
Tc2Status tc2_w10c_sm120a_ta_v6_fwd_olse(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_w10c_sm120a_ta_v6_f1_replay(
    const Tc2TriAttnFwdArgs* args, const Tc2ExecContext* olse_ctx, const Tc2BlockTapeDesc* olse_bt);
Tc2Status tc2_w10c_sm120a_ta_v6_bwd_olse(
    const Tc2TriAttnBwdArgs* args, const Tc2ExecContext* olse_ctx, const Tc2BlockTapeDesc* olse_bt);
int tc2_w5_fuse_sm120_warmup(void* stream_v);
int tc2_w5_fuse_sm120_seam1_bwd_enabled(void);
int tc2_w5_fuse_sm120_seam1_bwd_warmup(void* stream_v);
int tc2_w5_fuse_sm120_seam1_bwd_b7alg_b1(
    const void* mask,
    const void* z2_in, const void* dxn_g_in,
    const void* planes_in, const void* dplanes_in, const void* dy_in,
    const void* w1_in, const void* vs_in, const void* vb_in, const void* wdx_in,
    const void* st_in_i, const void* gi_in,
    const void* z1_in, const void* tri_out,
    const void* ps_out_cache, const void* gs_out_cache,
    const void* wo3_o, const void* so_o, const void* eo_o,
    const void* wg3_o, const void* sg_o, const void* eg_o,
    const void* st_in_o, const void* st_out_o,
    const void* spx_o, const void* eo2_o,
    const void* wo_t_o, const void* wgo_raw_o, const void* go_o,
    const void* keep0_u8, const void* kr_ptr,
    void* dz_mid_out, void* dt_out, void* dxg_out,
    int L, int Ls, int add_res, int preserve_fp32_res, int rs64, void* stream_v);
int tc2_w4_2b_bw_bwd_stage_dxg_cabi(
    const Tc2TriMulBwdArgs* args, int force_cfg, int stage_mask, void* dxg_override);
uint64_t tc2_trunk_fp8_v2_sm120a_pt_packed_bytes();
int tc2_trunk_fp8_v2_sm120a_pt_enabled();
Tc2Status tc2_trunk_fp8_v2_sm120a_pt_warmup(int dev);
Tc2Status tc2_trunk_fp8_v2_sm120a_pt_quant_weights(
    const void* bf16_slab_sublayer, void* fp8_packed_out, int use_f16_acc, void* stream_v);
Tc2Status tc2_trunk_fp8_v2_sm120a_pt_fwd_q(
    const Tc2PairTransFwdArgs* args, const void* fp8_packed_weights, int use_f16_acc);
Tc2Status tc2_trunk_fp8_v2_sm120a_pt_bwd_q(
    const Tc2PairTransBwdArgs* args, const void* fp8_packed_weights, int use_f16_acc);
uint64_t tc2_trunk_fp8_v2_sm120a_tm_packed_bytes();
int tc2_trunk_fp8_v2_sm120a_tm_enabled();
Tc2Status tc2_trunk_fp8_v2_sm120a_tm_warmup(int dev);
uint64_t tc2_trunk_fp8_v2_sm120a_tm_fwd_ws_bytes(int L);
uint64_t tc2_trunk_fp8_v2_sm120a_tm_bwd_ws_bytes(int L);
Tc2Status tc2_trunk_fp8_v2_sm120a_tm_quant_weights(
    const void* bf16_sublayer, void* fp8_packed_out, int use_f16_acc, void* stream_v);
Tc2Status tc2_trunk_fp8_v2_sm120a_tm_fwd_q(
    const void* z_in_v, void* z_out_v,
    const void* bf16_sublayer, const void* fp8_packed_w,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    void* a_q_v, void* b_q_v, float* s_a_st, float* s_b_st, float* s_a, float* s_b,
    void* tri_q_v, float* s_tri_v, float* st_in_v, float* st_out_v, void* ps_v, void* gs_v,
    int L, int outgoing, int add_res, float eps_in, float eps_out,
    int use_f16_acc, int use_1ch_ctr, int stage_mask, void* stream_v);
Tc2Status tc2_trunk_fp8_v2_sm120a_tm_bwd_q(
    const void* z_in_v, const void* dy_v, void* dz_in_v,
    const void* bf16_sublayer, const void* fp8_packed_w,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    const void* a_q_v, const void* b_q_v, const float* s_a_st, const float* s_b_st,
    const float* s_a, const float* s_b,
    const void* tri_q_v, const float* s_tri_v, const float* st_in_v, const float* st_out_v,
    const void* ps_v, const void* gs_v,
    void* ws_v, uint64_t ws_bytes,
    int L, int outgoing, int add_res, int add_dz,
    int use_f16_acc, int stage_mask, void* stream_v);
uint64_t tc2_trunk_w7_mxfp8_sm120a_pt_packed_bytes();
uint64_t tc2_trunk_w7_mxfp8_sm120a_tm_packed_bytes();
uint64_t tc2_trunk_w17_mxfp8_sm120a_tm_fwd_ws_bytes(int L);
uint64_t tc2_trunk_w17_mxfp8_sm120a_tm_bwd_ws_bytes(int L);
uint64_t tc2_trunk_w17_mxfp8_sm120a_tm_bwd_v2_ws_bytes(int L);
Tc2Status tc2_trunk_w7_mxfp8_sm120a_warmup(int dev);
Tc2Status tc2_trunk_w17_mxfp8_sm120a_pt_fwd_cfg(
    const void* z_in_v, void* z_out_v, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, uint32_t* relu_mask_u32, float* ln_stats_out,
    int L, int add_res, int save_mask, int write_stats, float eps,
    int cfg, void* sat_stats_v, void* stream_v);
Tc2Status tc2_trunk_w18_mxfp8_sm120a_pt_fwd_skip_out(
    const void* z_in_v, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, uint32_t* relu_mask_u32, float* ln_stats_out,
    int L, int write_stats, float eps, void* stream_v);
Tc2Status tc2_trunk_w17_mxfp8_sm120a_pt_bwd_cfg(
    const void* z_in_v, const void* dy_v, void* dz_in_v, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, const uint32_t* relu_mask_u32, const float* ln_stats,
    int L, int add_res, int add_dz, void* sat_stats_v, void* stream_v);
Tc2Status tc2_trunk_w17_mxfp8_sm120a_tm_fwd_sat(
    const void* z_in_v, void* z_out_v, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    void* a_q_v, void* b_q_v, uint8_t* s_a_u8, uint8_t* s_b_u8,
    void* tri_q_v, uint8_t* s_tri_u8, float* st_in_v, float* st_out_v,
    int L, int outgoing, int add_res, float eps_in, float eps_out,
    int stage_mask, void* sat_stats_v, void* stream_v);
Tc2Status tc2_trunk_w17_mxfp8_sm120a_tm_bwd_v2(
    const void* dy_v, const void* z_in_v, void* dz_in_v, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    const void* a_q_v, const void* b_q_v, const uint8_t* s_a_u8, const uint8_t* s_b_u8,
    const void* tri_q_v, const uint8_t* s_tri_u8,
    const float* st_in_v, const float* st_out_v,
    void* dt_q_v, uint8_t* s_dt_u8, void* dxn_g_v,
    void* a_t_q_v, uint8_t* s_at_u8, void* b_t_q_v, uint8_t* s_bt_u8,
    void* dt_t_q_v, uint8_t* s_dt_t_u8,
    void* dA_q_v, uint8_t* s_dA_u8, void* dB_q_v, uint8_t* s_dB_u8,
    int L, int outgoing, int add_res, int add_dz, int stage_mask,
    void* sat_stats_v, void* stream_v);
int tc2_w5_fuse_sm120_seam1_k3_k1(
    const void* mask, const void* x_tri, const void* z_0,
    const void* wo_out, const void* wg_out,
    const void* so_out, const void* eo_out, const void* sg_out, const void* eg_out,
    const void* sti_out, float eps_out_prev,
    const void* keep_u8, const void* kr_ptr,
    void* z_mid_out, void* stw_out_prev,
    const void* w1_in, const void* vs_in, const void* vb_in, float eps_in_next,
    void* stw_in_next, void* planes_in,
    int L, int Ls, int add_res, int cfg, void* stream_v);
int tc2_w5_fuse_sm120_seam1_k3_k1_r1(
    const void* mask, const void* x_tri, const void* z_0,
    const void* wo_out, const void* wg_out,
    const void* so_out, const void* eo_out, const void* sg_out, const void* eg_out,
    const void* sti_out, float eps_out_prev,
    const void* keep_u8, const void* kr_ptr,
    void* z_mid_out, void* stw_out_prev, void* ps_out_prev, void* gs_out_prev,
    const void* w1_in, const void* vs_in, const void* vb_in, float eps_in_next,
    void* stw_in_next, void* planes_in,
    int L, int Ls, int add_res, int cfg, void* stream_v);
int tc2_w5_fuse_sm120_ta_pt_onchip_fwd(
    const void* z_in, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1, const void* wo, const void* bo_bf16,
    float* stats, void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    void* bias_buf, void* bias_t_buf, void* o_buf, float* lse_buf,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* z_ta_out,
    const void* ln_scale, const void* ln_offset,
    const void* pt_w1, const void* pt_b1, const void* pt_w2, const void* pt_b2,
    void* z_out, void* relu_mask_u32, void* tape_ln_stats_out,
    void* scratch_ptr, size_t scratch_bytes,
    int L, int ending, float eps_ta, float eps_pt, int save_ta, int cfg_s2, void* stream_v);
int tc2_w5_fuse_sm120_pt_ta_onchip_bwd(
    const void* z_ta, const void* dz_out, const void* relu_mask_u32,
    const void* pt_ln_scale, const void* pt_w1, const void* pt_w2, float pt_eps,
    void* dz_ta_buf,
    const void* x_ta, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1,
    const void* wp_b1, const void* wb, const void* wo, const float* gamma,
    const void* q_tape, const void* k_tape, const void* v_tape, const void* g_tape,
    const void* bias, const void* bias_t_in, const void* o_tape,
    const float* lse, const float* stats,
    void* dpair, void* scratch_ptr, size_t scratch_bytes,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int ending, int add_dz, int db_atomic, int tape_mode, void* stream_v);
int tc2_w5_fuse_sm120_ta_pt_v6_fwd(
    const void* z_in, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1, const void* wo, const void* bo_bf16,
    float* stats, void* k_buf, void* v_buf, void* bias_buf, void* o_buf, float* lse_buf,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* z_ta_out,
    const void* ln_scale, const void* ln_offset,
    const void* pt_w1, const void* pt_b1, const void* pt_w2, const void* pt_b2,
    void* z_out, void* relu_mask_u32, void* tape_ln_stats_out,
    void* scratch_ptr, size_t scratch_bytes,
    int L, int ending, float eps_ta, float eps_pt, int save_ta, int cfg_s2, void* stream_v);
int tc2_w5_fuse_sm120_pt_ta_v6_bwd(
    const void* z_ta, const void* dz_out, const void* relu_mask_u32,
    const void* pt_ln_scale, const void* pt_w1, const void* pt_w2, float pt_eps,
    void* dz_ta_buf,
    const void* x_ta, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1,
    const void* wp_b1, const void* wb, const void* wo, const float* gamma,
    const void* q_tape, const void* k_tape, const void* v_tape, const void* g_tape,
    const void* bias, const void* o_tape, const float* lse, const float* stats,
    void* dpair, void* scratch_ptr, size_t scratch_bytes,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int ending, int add_dz, int tape_mode, void* stream_v);
int tc2_sm120a_trimul_k1k3b_warmup(void* stream_v);
int tc2_sm120a_trimul_k1k3b_warmup_blas(void* cublas_ws, size_t cublas_ws_bytes, void* stream_v);
Tc2Status tc2_sm120a_trimul_k1k3b_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_sm120a_trimul_k1k3b_bwd(const Tc2TriMulBwdArgs* args);
int tc2_w4_2b_bw_fwd_bias_cabi(
    const Tc2TriMulFwdArgs* args,
    const void* wb_ta, const float* gamma_ta, const float* beta_ta,
    float eps_ta, float bias_scale, float bias_masked_val, void* bias_out,
    int force_cfg, int stage_mask);
int tc2_sm120a_triattn_onchip_warmup(void* stream_v);
Tc2Status tc2_sm120a_triattn_onchip_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_sm120a_triattn_onchip_bwd(const Tc2TriAttnBwdArgs* args);
int tc2_sm120a_triattn_onchip_fwd_cabi(
    const void* x, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1, const void* wo, const void* bo_bf16,
    const void* bias_in_opt,
    void* out, float* stats,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    void* bias_buf, void* bias_t_buf, void* o_buf, float* lse_buf,
    void* bias_out_opt, const float* ln_gamma_next, const float* ln_beta_next,
    const void* w_bias_next, float eps_next, int bias_out_transposed,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* scratch_ptr, size_t scratch_bytes,
    int L, int transposed, float eps, int save_for_bwd, int add_res,
    int fwd_mode, int tape_mode, void* stream);
int tc2_sm120a_triattn_onchip_bwd_cabi(
    const void* x, const void* dout, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1,
    const void* wp_b1, const void* wb, const void* wo, const float* gamma,
    const void* q_tape, const void* k_tape, const void* v_tape, const void* g_tape,
    const void* bias, const void* bias_t_in, const void* o_tape,
    const float* lse, const float* stats,
    void* dpair, void* scratch_ptr, size_t scratch_bytes,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int transposed, int add_res, int add_dz, int db_atomic,
    int tape_mode, int dq_mode, int dkv_mode, void* stream);
}  // extern "C"
#endif
#endif

namespace tc2::trunk {
#if defined(TC2_HAS_CUDA)
// Internal split OPM forward helpers defined in kernels/common/msa_opm_tu.cu.
Tc2Status opm_fwd_precompute_lr_t_native(
    const Tc2OpmFwdArgs* args,
    void* t_flat_out, uint64_t t_flat_bytes,
    void* l_out, void* r_out, uint64_t proj_bytes);
Tc2Status opm_fwd_consume_z_native(
    const Tc2OpmFwdArgs* args,
    const void* t_flat_in, uint64_t t_flat_bytes,
    const void* l_in, uint64_t proj_bytes);
Tc2Status opm_fwd_consume_z_mr_bias_native(
    const Tc2OpmFwdArgs* args,
    const void* t_flat_in, uint64_t t_flat_bytes,
    const void* l_in, uint64_t proj_bytes_in,
    const Tc2SublayerWeightDesc* mr_weights,
    void* mr_pb_out, uint64_t mr_pb_bytes, float mr_eps);
Tc2Status opm_fwd_mr_bias_native(
    const Tc2OpmFwdArgs* args,
    const Tc2SublayerWeightDesc* mr_weights,
    void* mr_pb_out, uint64_t mr_pb_bytes, float mr_eps);
Tc2Status tc2_trunk_mr_v2_fwd_ex(
    const Tc2MsaRowFwdArgs* args,
    const void* precomputed_pb, uint64_t precomputed_pb_bytes,
    void* save_pb_out, uint64_t save_pb_bytes,
    void* save_qkvg_out, uint64_t save_qkvg_bytes);
Tc2Status tc2_trunk_mr_v2_bwd_ex(
    const Tc2MsaRowBwdArgs* args,
    const void* saved_pb_in, uint64_t saved_pb_bytes,
    const void* saved_qkvg_in, uint64_t saved_qkvg_bytes);
#if defined(TC2_HAS_CUDA)
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
Tc2Status pair_trans_sm90a_fwd_add_u(
    const Tc2PairTransFwdArgs* args, const void* u_next, uint64_t u_bytes);
#else
Tc2Status pair_trans_sm120a_fwd_add_u(
    const Tc2PairTransFwdArgs* args, const void* u_next, uint64_t u_bytes);
#endif
#endif

// W5-WIRE dispatchers (defined below in namespace tc2::trunk; referenced by ops_tables/*.cpp).
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
Tc2Status tc2_w5_sm90a_trimul_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_w5_sm90a_trimul_bwd(const Tc2TriMulBwdArgs* args);
Tc2Status tc2_w5_sm90a_triattn_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_w5_sm90a_triattn_bwd(const Tc2TriAttnBwdArgs* args);
Tc2Status tc2_w8_sm90a_triattn_fwd_olse(const Tc2TriAttnFwdArgs* args, void* o_buf_override = nullptr);
Tc2Status tc2_w10_sm90a_triattn_f1_replay(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_w8_sm90a_triattn_bwd_olse(
    const Tc2TriAttnBwdArgs* args, const Tc2ExecContext* olse_ctx, const Tc2BlockTapeDesc* olse_bt,
    void* o_stage_override = nullptr);
Tc2Status tc2_w8_sm90a_triattn_fwd_mxfp8(const Tc2TriAttnFwdArgs* args, void* o_buf_stage);
Tc2Status tc2_w8_sm90a_triattn_bwd_mxfp8(const Tc2TriAttnBwdArgs* args, void* o_buf_stage);
#else
Tc2Status tc2_w5_sm120a_trimul_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_w5_sm120a_trimul_bwd(const Tc2TriMulBwdArgs* args);
Tc2Status tc2_w5_sm120a_triattn_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_w5_sm120a_triattn_bwd(const Tc2TriAttnBwdArgs* args);
Tc2Status tc2_v7_sm80_triattn_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_v7_sm80_triattn_bwd(const Tc2TriAttnBwdArgs* args);
#endif
Tc2Status tc2_v7_msa_row_fwd(const Tc2MsaRowFwdArgs* args);
Tc2Status tc2_v7_msa_row_bwd(const Tc2MsaRowBwdArgs* args);

namespace {
constexpr int kProfPhases = 4;
constexpr int kProfSubs = 9;
constexpr int kProfMaxBlocks = TC2_MAX_EVOFORMER_BLOCKS;

bool env_flag_default_on(const char* name) noexcept {
  const char* v = std::getenv(name);
  return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

bool env_flag_eq_1(const char* name) noexcept {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] == '1' && v[1] == '\0';
}

bool aux_low_prio_enabled() noexcept {
  // W11-6: Default ON so sB yields SMs to critical-path sA (measured -1.75 ms @ L=195, -3.57 ms @ L=244; opt out via =0).
  return env_flag_default_on("TC2_TRUNK_AUX_LOW_PRIO");
}

bool sa_first_enabled() noexcept {
  // W11-6 Stage 1 pruned default-ON (sB-first beat sA-first by 1.51 ms @ L=195, 0.58 ms @ L=244).
  return env_flag_eq_1("TC2_TRUNK_SA_FIRST");
}

bool opm_u_lookahead_enabled() noexcept {
  return env_flag_default_on("TC2_TRUNK_OPM_U_LOOKAHEAD");
}

bool mr_cache_enabled() noexcept {
  static const bool en = env_flag_default_on("TC2_TRUNK_MR_CACHE");
  return en;
}

uint32_t mr_cache_max_l_env() noexcept {
  static const uint32_t v = []() noexcept {
    const char* e = ariax_formers::afm_getenv("AFM_MR_BIAS_CACHE_MAX_L", "TC2_TRUNK_MR_BIAS_CACHE_MAX_L");
    if (e == nullptr || e[0] == '\0') return 800u;
    uint64_t val = 0;
    constexpr uint64_t kMaxU32 = 0xffffffffULL;
    for (const char* p = e; *p != '\0'; ++p) {
      if (*p < '0' || *p > '9') return 800u;
      const uint64_t d = static_cast<uint64_t>(*p - '0');
      if (val > (kMaxU32 - d) / 10ULL) return 800u;
      val = val * 10ULL + d;
    }
    return static_cast<uint32_t>(std::min<uint64_t>(val, 1920ULL));
  }();
  return v;
}

[[maybe_unused]] bool sm89_fuse_enabled() noexcept {
  static const bool en = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM89_FUSE", "TC2_TRUNK_SM89_FUSE");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return en;
}

[[maybe_unused]] bool is_sm8x_or_120_fuse_arch(uint32_t arch_id) noexcept {
  return arch_id == TC2_ARCH_SM120A ||
         (sm89_fuse_enabled() &&
          (arch_id == TC2_ARCH_SM89 || arch_id == TC2_ARCH_SM80 || arch_id == TC2_ARCH_SM86));
}

bool v7_mr_legacy_enabled() noexcept {
  static const bool en = env_flag_eq_1("TC2_TRUNK_MR_LEGACY");
  return en;
}

bool mr_cache_ops_eligible(const Tc2ArchOps* ops) noexcept {
  return mr_cache_enabled() && !v7_mr_legacy_enabled() && ops != nullptr &&
         ops->msa_row_fwd == &tc2_v7_msa_row_fwd &&
         ops->msa_row_bwd == &tc2_v7_msa_row_bwd;
}

bool fp8_optin_enabled() noexcept {
  return ariax_formers::afm_env_eq_1("AFM_FP8", "BC2_CUDA_FP8");
}

#if TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
bool fp8_tm_optin_enabled() noexcept {
  // Experimental: default OFF (0) because trimul_fp8_v2_sm120a f16_acc reverses gradients
  // and trails BF16 k1k3b; require explicit TC2_TRUNK_FP8_TM=1 for diagnostics.
  return env_flag_eq_1("TC2_TRUNK_FP8_TM");
}

int fp8_f16_acc_optin() noexcept {
  // Default OFF (0): strict .f32 accumulation unless explicitly opted in via TC2_FP8_F16_ACC=1.
  return ariax_formers::afm_env_eq_1("AFM_FP8_F16_ACC", "TC2_FP8_F16_ACC") ? 1 : 0;
}
#endif

#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
int sm120_ta_tape_mode_env() noexcept {
  // Default 1 (TAPE_QKVG for L<=256 with pre-allocated 4x-pair ta_qkvg; opt out via =0).
  const char* v = std::getenv("TC2_TRUNK_SM120_TA_TAPE_MODE");
  if (!v || v[1] != '\0') return 1;
  if (v[0] == '0') return 0;
  if (v[0] == '1') return 1;
  if (v[0] == '2') return 2;
  return 1;
}

bool sm120_ta_inline_bt_env() noexcept {
  return env_flag_default_on("TC2_TRUNK_SM120_TA_INLINE_BT");
}
#endif

bool opm_dual_enabled() noexcept {
  static const bool en = env_flag_default_on("TC2_TRUNK_OPM_DUAL");
  return en;
}

bool opm_mrbias_fuse_enabled() noexcept {
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  // W11-6: 16-lane LN parity is now FIXED in msa_opm_sm90a.cuh (EVO48 L=457/617 dL=0.000000,
  // gcos=0.999784/0.999786), but moving pair_ln_proj off overlapped sB into single-buffered
  // sZout[1] on sA was +0.15 ms @ 457 / +1.16 ms @ 617 (bj=8); keep opt-in via =1 on sm_90a/100a.
  static const bool en = env_flag_eq_1("TC2_TRUNK_OPM_MRBIAS_FUSE");
#else
  static const bool en = env_flag_default_on("TC2_TRUNK_OPM_MRBIAS_FUSE");
#endif
  return en;
}

bool mr_cache_ptrs_for_block(
    const Tc2BlockTapeDesc& bt,
    const Tc2Dims& dims,
    uint8_t* tape_u8,
    uint64_t tape_bytes,
    bool has_zb,
    bool has_mt,
    void** out_pb,
    void** out_qkvg,
    uint64_t* out_pb_bytes,
    uint64_t* out_qkvg_bytes) noexcept {
  *out_pb = nullptr;
  *out_qkvg = nullptr;
  *out_pb_bytes = 0ULL;
  *out_qkvg_bytes = 0ULL;
  if (!mr_cache_enabled() || v7_mr_legacy_enabled() || !tape_u8 || !has_zb || !has_mt) {
    return false;
  }
  const uint32_t mr_max_l = mr_cache_max_l_env();
  if (mr_max_l < 16u || dims.L < 16u || dims.L > mr_max_l || dims.N_msa < 2u || dims.N_msa > 8u) {
    return false;
  }
  if (bt.block_offset > tape_bytes || bt.block_bytes > tape_bytes - bt.block_offset) {
    return false;
  }
  const uint64_t T = static_cast<uint64_t>(dims.L) * dims.L;
  const uint64_t pb_raw = 8ULL * T * 2ULL;
  const uint64_t qkvg_raw = 4ULL * static_cast<uint64_t>(dims.N_msa) * dims.L * 256ULL * 2ULL;
  const uint64_t pb_al = (pb_raw + 255ULL) & ~255ULL;
  const uint64_t qkvg_al = (qkvg_raw + 255ULL) & ~255ULL;
  uint64_t max_end = bt.block_offset;
  bool slice_overflow = false;
  auto upd = [&](const Tc2TapeSlice& s) noexcept {
    if (s.bytes > 0ULL) {
      if (s.bytes > UINT64_MAX - s.offset) {
        slice_overflow = true;
        return;
      }
      const uint64_t e = s.offset + s.bytes;
      if (e > max_end) max_end = e;
    }
  };
  upd(bt.pair_in); upd(bt.msa_in);
  for (int i = 0; i < 5; ++i) upd(bt.z_bounds[i]);
  upd(bt.msa_row_in); upd(bt.msa_col_in); upd(bt.msa_trans_in);
  upd(bt.msa_trans_relu_1bit); upd(bt.opm_in); upd(bt.opm_left_proj); upd(bt.opm_right_proj);
  for (int d = 0; d < 2; ++d) {
    upd(bt.tm_tri[d]); upd(bt.tm_st_in[d]); upd(bt.tm_st_out[d]);
    upd(bt.tm_ps[d]); upd(bt.tm_gs[d]); upd(bt.tm_planes[d]);
    upd(bt.ta_o[d]); upd(bt.ta_lse[d]); upd(bt.ta_st_in[d]);
    upd(bt.ta_qkvg[d]); upd(bt.ta_bias[d]);
  }
  upd(bt.pt_relu_1bit);
  for (int i = 0; i < 5; ++i) upd(bt.ln_stats[i]);
  if (slice_overflow) return false;
#if defined(TC2_HAS_CUDA)
  const uint64_t pb_off = (max_end + 255ULL) & ~255ULL;
  const uint64_t qkvg_off = pb_off + pb_al;
  const uint64_t blk_end = bt.block_offset + bt.block_bytes;
  if (pb_off < max_end || qkvg_off < pb_off || qkvg_off + qkvg_al != blk_end) {
    return false;
  }
  *out_pb = tape_u8 + pb_off;
  *out_qkvg = tape_u8 + qkvg_off;
  *out_pb_bytes = pb_raw;
  *out_qkvg_bytes = qkvg_raw;
  return true;
#else
  (void)max_end; (void)pb_al; (void)qkvg_al; (void)pb_raw; (void)qkvg_raw;
  return false;
#endif
}

bool sm120_seam1_bwd_env_on() noexcept {
  static const bool en = env_flag_default_on("TC2_TRUNK_SM120_SEAM1_BWD");
  return en;
}

bool sm120_tm_nops_env_on() noexcept {
  static const bool en = env_flag_default_on("TC2_TRUNK_SM120_TM_NOPS");
  return en;
}

bool sm120_tm_nops_active_for(uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa) noexcept {
  static const bool b7_alg_on = env_flag_default_on("BC2_CUDA_TM_B7_ALG");
  static const bool fp8_tm_on = env_flag_eq_1("TC2_TRUNK_FP8_TM");
  return arch_id == TC2_ARCH_SM120A && sm120_seam1_bwd_env_on() && sm120_tm_nops_env_on() &&
         b7_alg_on && !fp8_tm_on && N_msa >= 2u &&
         num_blocks == TC2_MAX_EVOFORMER_BLOCKS && L >= 320u && L <= 8192u && (L % 16u) == 0u;
}

#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
bool sm120_dev_is_120_plus(int dev) noexcept {
  static std::atomic<int> s_cc120[64]{};
  if (dev >= 0 && dev < 64) {
    const int v = s_cc120[dev].load(std::memory_order_acquire);
    if (v != 0) return v > 0;
  }
  int maj = 0;
  const bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                  (maj >= 12);
  if (dev >= 0 && dev < 64) s_cc120[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

bool sm8x_or_120_dev_ok(int dev) noexcept {
  if (sm120_dev_is_120_plus(dev)) return true;
  if (!sm89_fuse_enabled()) return false;
  static std::atomic<int> s_cc80[64]{};
  if (dev >= 0 && dev < 64) {
    const int v = s_cc80[dev].load(std::memory_order_acquire);
    if (v != 0) return v > 0;
  }
  int maj = 0;
  const bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                  (maj >= 8);
  if (dev >= 0 && dev < 64) s_cc80[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}
#endif

#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
bool v7_sm90_tm_legacy_enabled() noexcept {
  static const bool en = env_flag_eq_1("TC2_TRUNK_SM90_TM_LEGACY");
  return en;
}

bool sm90_tm_c4_enabled() noexcept {
  static const bool en = env_flag_default_on("TC2_TRUNK_SM90_TM_C4");
  return en;
}

bool sm90_tm_c4_longl_enabled() noexcept {
  static const bool en = env_flag_eq_1("TC2_TRUNK_SM90_TM_C4_LONGL");
  return en;
}

bool sm90_tm_c4_tape_enabled(uint32_t num_blocks, uint32_t L) noexcept {
  // Guard: cap C4 at 512 and exclude Extra-MSA (<=4 blocks).
  const uint32_t max_l = sm90_tm_c4_longl_enabled() ? 512u : 256u;
  return !v7_sm90_tm_legacy_enabled() && sm90_tm_c4_enabled() &&
         num_blocks > TC2_MAX_EXTRA_MSA_BLOCKS && L >= 128u && L <= max_l;
}

bool sm90_ta_w8_enabled() noexcept {
  static const bool en = env_flag_default_on("TC2_TRUNK_SM90_TA_W8");
  return en;
}

bool sm90_ta_w8_208_enabled() noexcept {
  static const bool en = env_flag_eq_1("TC2_TRUNK_SM90_TA_W8_208");
  return en;
}

bool sm90_full_fork_enabled() noexcept {
  static const bool en = env_flag_default_on("TC2_TRUNK_SM90_FULL_FORK");
  return en;
}

// Exclusive per-(dev, main_stream) side stream for W8-H100-TA-R4 qtail wave-3 overlap.
// Intentionally leaked map/streams avoid CUDA driver teardown ordering hazards at exit.
inline void ensure_w8_qtail_stream_registered(int dev, Tc2StreamHandle main_stream) noexcept {
  if (!sm90_ta_w8_enabled() || dev < 0 || dev >= 64) return;
  if (cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
      cudaStreamIsCapturing(static_cast<cudaStream_t>(main_stream), &cs) != cudaSuccess ||
      cs != cudaStreamCaptureStatusNone) {
    return;
  }
  static auto* mu = new std::mutex();
  static auto* reg = new std::map<std::pair<int, uintptr_t>, cudaStream_t>();
  const std::pair<int, uintptr_t> key{dev, reinterpret_cast<uintptr_t>(main_stream)};
  std::lock_guard<std::mutex> lk(*mu);
  if (reg->find(key) != reg->end()) return;
  cudaStream_t side = nullptr;
  if (cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking) != cudaSuccess) return;
  if (tc2_w8_ta_register_qtail_stream(main_stream, side) == 0) {
    (*reg)[key] = side;
  } else {
    (void)cudaStreamDestroy(side);
  }
}
#else
bool sm120_full_fork_enabled() noexcept {
  static const bool en = env_flag_default_on("TC2_TRUNK_SM120_FULL_FORK");
  return en;
}

// 0 = legacy (fork after TM_in), 1 = fork after TM_out, 2 = fork immediately after OPM.
// Empirically tuned on PRO 6000 sm_120a ([TC2_PROF]):
//   - L <= 208: mode 0 wins (-1.73 ms vs mode 2 @ L=208; TA+PT already hides 100% of sB).
//   - L > 208:  mode 2 wins (-1.25 ms @ L=256, -2.78 ms @ L=464; moves MR off TA_s onto TM).
int sm120_fwd_fork_mode(uint32_t L) noexcept {
  static const int env_m = []() {
    if (!sm120_full_fork_enabled()) return 0;
    const char* v = std::getenv("TC2_TRUNK_SM120_FORK_MODE");
    if (!v || !v[0] || v[1] != '\0') return -1;
    if (v[0] == '0') return 0;
    if (v[0] == '1') return 1;
    if (v[0] == '2') return 2;
    return -1;
  }();
  if (env_m >= 0) return env_m;
  return (L > 208u) ? 2 : 0;
}

// 0 = legacy (join before TM_in), 1 = join between TM_in and TM_out, 2 = join after TM_out.
// Auto: mode 2 for L > 208 (when sm120_tm_bwd_nocublas holds), mode 0 for L <= 208.
int sm120_bwd_fork_mode(uint32_t L) noexcept {
  static const int env_m = []() {
    if (!sm120_full_fork_enabled()) return 0;
    const char* v = std::getenv("TC2_TRUNK_SM120_BWD_FORK_MODE");
    if (!v || !v[0] || v[1] != '\0') return -1;
    if (v[0] == '0') return 0;
    if (v[0] == '1') return 1;
    if (v[0] == '2') return 2;
    return -1;
  }();
  if (env_m >= 0) return env_m;
  return (L > 208u) ? 2 : 0;
}

// Mirrors kernels/sm120a/trimul_sm120a_panres.cuh (ch == 128).
// Returns >= 0 iff contraction uses zero-cuBLAS native kernel (no cublas_ws_ptr access).
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
inline bool bw_tma_enabled_ev() noexcept {
  static const bool en = []() -> bool {
    if (&tc2_sm120a_bw_tma_enabled != nullptr) return tc2_sm120a_bw_tma_enabled() != 0;
    const char* v = std::getenv("BC2_CUDA_BW_TMA");
    return (!v || !v[0]) ? true : (v[0] != '0');
  }();
  return en;
}
#endif

inline int sm120_tm_tile_for(int mode, int n) noexcept {
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  if ((mode == 0 || mode == 2) && bw_tma_enabled_ev() && n == 256) {
    return 18;
  }
  if (mode >= 0 && mode <= 2 && bw_tma_enabled_ev() && n > 256 && n <= 1024 && (n % 16) == 0) {
    static const bool fr_en = []() noexcept {
      const char* v = ariax_formers::afm_getenv("AFM_SM120_TM_FRINGE", "TC2_TRUNK_SM120_TM_FRINGE");
      return (!v || !v[0]) ? true : !(v[0] == '0' && v[1] == '\0');
    }();
    if (fr_en) {
      const int rem = n % 128;
      if (rem > 0 && rem <= 32) return 24;
      if (rem > 32 && rem <= 64) return (n <= 320) ? 23 : 22;
    }
  }
  if (mode >= 0 && mode <= 2 && bw_tma_enabled_ev() && n >= 320 && n <= 1024 && (n % 16) == 0) {
    return (n >= 448 && n <= 512) ? 20 : 18;
  }
#elif defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 120)
  if (mode >= 0 && mode <= 2 && n != 256 && n != 640 && n != 768 &&
      n >= 208 && n <= 1024 && (n % 16) == 0) {
    static const bool fr_en = []() noexcept {
      const char* v = ariax_formers::afm_getenv("AFM_SM120_TM_FRINGE", "TC2_TRUNK_SM120_TM_FRINGE");
      return (!v || !v[0]) ? true : !(v[0] == '0' && v[1] == '\0');
    }();
    if (fr_en) {
      const int rem = n % 128;
      if (n >= 704 && rem > 0 && rem <= 64) return 21;
      return 6;
    }
  }
#endif
  switch (n) {
    case 128: return (mode == 2) ? 0 : 4;
    case 184: return 16;
    case 192: return 16;
    case 200: return 16;
    case 208: return 16;
    case 256: return (mode == 0) ? 0 : 1;
    case 320: return (mode == 2) ? 2 : 4;
    case 384: return (mode == 0) ? 1 : 2;
    case 448: return (mode == 2) ? 2 : 4;
    case 464: return 16;
    case 480: return (mode == 2) ? 2 : 4;
    case 512: return (mode == 2) ? 8 : 2;
    case 576: return (mode == 2) ? -1 : 4;
    case 624: return 1;
    case 640: return 1;
    case 768: return (mode == 0) ? 1 : (mode == 1 ? 3 : 2);
    default:
      if (n > 128 && (n % 16) == 0 && n <= 208) return 16;
      if (n >= 128 && (n % 32) == 0 && n <= 512) return (mode == 2) ? 2 : 4;
      return -1;
  }
}

inline bool sm120_tm_fwd_nocublas(uint32_t L) noexcept {
  if (L == 0u || L > 16384u) return false;
  const int Lp = static_cast<int>((L + 15u) & ~15u);
  return Lp >= 128 && sm120_tm_tile_for(0, Lp) >= 0 && sm120_tm_tile_for(1, Lp) >= 0;
}

inline bool sm120_tm_bwd_nocublas(uint32_t L) noexcept {
  if (L == 0u || L > 16384u) return false;
  const int Lp = static_cast<int>((L + 15u) & ~15u);
  return Lp >= 128 && sm120_tm_tile_for(0, Lp) >= 0 &&
         sm120_tm_tile_for(1, Lp) >= 0 && sm120_tm_tile_for(2, Lp) >= 0;
}

bool v7_bw_ta_legacy_enabled() noexcept {
  static const bool en = env_flag_eq_1("TC2_TRUNK_BW_TA_LEGACY");
  return en;
}

bool v7_bw_ta_v6_small_enabled() noexcept {
  static const bool en = env_flag_eq_1("TC2_TRUNK_BW_TA_V6_SMALL");
  return en;
}

// -1 = auto (default: BM64 for ALL L >= 64, L % 16 == 0 — W8-BW-3 verified bit-exact & wins 192..624),
//  0 = disabled, 1 = BM64, 2 = BM128.
int v7_w5_fuse_s1_cfg() noexcept {
  static const int cfg = []() {
    const char* v = std::getenv("TC2_TRUNK_W5_FUSE");
    if (!v || !v[0]) return -1;
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] == '1' && v[1] == '\0') return 1;
    if (v[0] == '2' && v[1] == '\0') return 2;
    return 0;
  }();
  return cfg;
}

// W8-BW-3 independent seam gates (-1 = auto, 0 = off, >0 = explicit cfg).
int w8_env_cfg(const char* name, int max_cfg) noexcept {
  const char* v = std::getenv(name);
  if (!v || !v[0] || v[1] != '\0') return -1;
  const int c = v[0] - '0';
  return (c >= 0 && c <= max_cfg) ? c : 0;
}
int v8_fuse_s1r1_cfg() noexcept {
  static const int cfg = w8_env_cfg("TC2_TRUNK_W8_S1R1", 2);
  return cfg;
}
int v8_fuse_s2_cfg() noexcept {
  static const int cfg = w8_env_cfg("TC2_TRUNK_W8_S2", 4);
  return cfg;
}
int v8_fuse_s3_cfg() noexcept {
  static const int cfg = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_W8_S3");
    if (!v || !v[0]) return 0;  // Default OFF (0): proven -0.6..1.2 ms win on Blackwell L=195/457.
    return (v[1] == '\0' && v[0] == '1') ? 1 : 0;
  }();
  return cfg;
}
bool v8_extra_fuse_enabled() noexcept {
  // Opt-in only (TC2_TRUNK_W8_EXTRA_FUSE=1): Extra-MSA S1 showed ex_z=0.999981 / ex_dz=0.998634
  // (bm64==bm128 vs base trimul_fwd) with <=0.07 ms delta on 4 blocks.
  static const bool on = env_flag_eq_1("TC2_TRUNK_W8_EXTRA_FUSE");
  return on;
}
#endif

struct ForkDagSlot {
  std::mutex mu;
  UniqueCudaStream aux_stream;
  UniqueCudaEvent ev_fork;
  UniqueCudaEvent ev_join;
  std::atomic<bool> ready{false};
  bool in_use{false};
};

namespace fork_pool {
inline constexpr size_t kMinStandby = 16;
inline std::mutex& map_mu() noexcept {
  static std::mutex m;
  return m;
}
inline std::map<std::pair<int, uint8_t>, std::vector<std::unique_ptr<ForkDagSlot>>>& pool_map() noexcept {
  static std::map<std::pair<int, uint8_t>, std::vector<std::unique_ptr<ForkDagSlot>>> m;
  return m;
}
inline std::map<std::pair<int, uint8_t>, size_t>& cursor_map() noexcept {
  static std::map<std::pair<int, uint8_t>, size_t> m;
  return m;
}

inline bool create_slot_resources(ForkDagSlot* slot, bool low_prio) noexcept {
  UniqueCudaStream s;
  UniqueCudaEvent ef, ej;
  cudaError_t se = cudaSuccess;
  if (low_prio) {
    int least_prio = 0;
    int greatest_prio = 0;
    if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess &&
        least_prio != greatest_prio) {
      cudaStream_t raw_s = nullptr;
      se = cudaStreamCreateWithPriority(&raw_s, cudaStreamNonBlocking, least_prio);
      if (se == cudaSuccess) {
        s.reset(raw_s);
      } else {
        se = UniqueCudaStream::create(&s, cudaStreamNonBlocking);
      }
    } else {
      se = UniqueCudaStream::create(&s, cudaStreamNonBlocking);
    }
  } else {
    se = UniqueCudaStream::create(&s, cudaStreamNonBlocking);
  }
  if (se != cudaSuccess ||
      UniqueCudaEvent::create(&ef, cudaEventDisableTiming) != cudaSuccess ||
      UniqueCudaEvent::create(&ej, cudaEventDisableTiming) != cudaSuccess) {
    return false;
  }
  slot->aux_stream = std::move(s);
  slot->ev_fork = std::move(ef);
  slot->ev_join = std::move(ej);
  slot->ready.store(true, std::memory_order_release);
  return true;
}

inline bool prewarm(int dev, size_t min_slots = kMinStandby) noexcept {
  const uint8_t lp = aux_low_prio_enabled() ? 1u : 0u;
  const std::pair<int, uint8_t> key{dev, lp};
  size_t need = 0;
  {
    std::lock_guard<std::mutex> lock(map_mu());
    const size_t have = pool_map()[key].size();
    if (have >= min_slots) return true;
    need = min_slots - have;
  }
  std::vector<std::unique_ptr<ForkDagSlot>> created;
  created.reserve(need);
  for (size_t i = 0; i < need; ++i) {
    auto pre = std::make_unique<ForkDagSlot>();
    if (!create_slot_resources(pre.get(), lp != 0u)) {
      return false;
    }
    created.push_back(std::move(pre));
  }
  std::lock_guard<std::mutex> lock(map_mu());
  auto& pool = pool_map()[key];
  for (auto& pre : created) {
    if (pool.size() >= min_slots) break;
    pre->in_use = false;
    pool.push_back(std::move(pre));
  }
  return true;
}
}  // namespace fork_pool

// RAII borrow-and-return handle for a ForkDagSlot owned by fork_pool::pool_map().
// Returns the slot to the (dev, lp) pool on scope exit after caller joins sB back into sA.
class ScopedForkDagSlot {
 public:
  ScopedForkDagSlot() noexcept = default;
  explicit ScopedForkDagSlot(ForkDagSlot* slot) noexcept : slot_(slot) {}
  ~ScopedForkDagSlot() noexcept { reset(); }
  ScopedForkDagSlot(const ScopedForkDagSlot&) = delete;
  ScopedForkDagSlot& operator=(const ScopedForkDagSlot&) = delete;
  ScopedForkDagSlot(ScopedForkDagSlot&& other) noexcept : slot_(other.slot_) {
    other.slot_ = nullptr;
  }
  ScopedForkDagSlot& operator=(ScopedForkDagSlot&& other) noexcept {
    if (this != &other) {
      reset();
      slot_ = other.slot_;
      other.slot_ = nullptr;
    }
    return *this;
  }
  void reset() noexcept {
    if (slot_ != nullptr) {
      std::lock_guard<std::mutex> lock(fork_pool::map_mu());
      slot_->in_use = false;
      slot_ = nullptr;
    }
  }
  ForkDagSlot* get() const noexcept { return slot_; }
  ForkDagSlot* operator->() const noexcept { return slot_; }
  explicit operator bool() const noexcept { return slot_ != nullptr; }

 private:
  ForkDagSlot* slot_ = nullptr;
};

// Borrow a pre-warmed auxiliary stream + reusable non-timing events from the (device, low_prio)
// pool (never permanently pinned per caller_stream, so XLA StreamPool rotation never exhausts it).
// NEVER creates streams/events while caller_stream is capturing (safe for CMDBUF=1 replay!).
// Lock ordering is strictly fork_pool::map_mu() -> slot->mu.
ScopedForkDagSlot acquire_fork_dag_slot(
    int dev, Tc2StreamHandle caller_stream, bool capturing) noexcept {
  (void)caller_stream;
  const uint8_t lp = aux_low_prio_enabled() ? 1u : 0u;
  const std::pair<int, uint8_t> key{dev, lp};
  {
    std::lock_guard<std::mutex> lock(fork_pool::map_mu());
    auto& pool = fork_pool::pool_map()[key];
    const size_t n = pool.size();
    if (n > 0) {
      size_t& cur = fork_pool::cursor_map()[key];
      const size_t start = cur % n;
      for (size_t off = 0; off < n; ++off) {
        const size_t idx = (start + off) % n;
        ForkDagSlot* cand = pool[idx].get();
        if (cand && !cand->in_use && cand->ready.load(std::memory_order_acquire)) {
          cand->in_use = true;
          cur = (idx + 1) % n;
          return ScopedForkDagSlot(cand);
        }
      }
    }
  }
  if (capturing) return ScopedForkDagSlot{};
  auto fresh = std::make_unique<ForkDagSlot>();
  if (!fork_pool::create_slot_resources(fresh.get(), lp != 0u)) return ScopedForkDagSlot{};
  ForkDagSlot* slot_ptr = fresh.get();
  {
    std::lock_guard<std::mutex> lock(fork_pool::map_mu());
    slot_ptr->in_use = true;
    fork_pool::pool_map()[key].push_back(std::move(fresh));
  }
  return ScopedForkDagSlot(slot_ptr);
}

bool profile_env_enabled() noexcept {
  static const bool en = []() {
    const char* v = std::getenv("TC2_TRUNK_PROFILE");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  return en;
}

bool stream_capturing(Tc2StreamHandle stream) noexcept {
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &cs) != cudaSuccess) {
    return true;
  }
  return cs != cudaStreamCaptureStatusNone;
}

namespace w5_warmup {
inline constexpr int kMaxDevs = 64;
inline std::mutex& mu() noexcept {
  static std::mutex m;
  return m;
}
inline std::mutex& mr_mu() noexcept {
  static std::mutex m;
  return m;
}
inline std::mutex& fp8_mu() noexcept {
  static std::mutex m;
  return m;
}
inline std::atomic<bool>& flag(int dev) noexcept {
  static std::array<std::atomic<bool>, kMaxDevs> f{};
  return f[static_cast<size_t>(dev)];
}
inline std::atomic<bool>& mr_flag(int dev) noexcept {
  static std::array<std::atomic<bool>, kMaxDevs> f{};
  return f[static_cast<size_t>(dev)];
}
inline std::atomic<bool>& fp8_flag(int dev) noexcept {
  static std::array<std::atomic<bool>, kMaxDevs> f{};
  return f[static_cast<size_t>(dev)];
}
inline bool& in_mr_warmup() noexcept {
  thread_local bool active = false;
  return active;
}
#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
inline std::atomic<bool>& blas_flag(int dev) noexcept {
  static std::array<std::atomic<bool>, kMaxDevs> f{};
  return f[static_cast<size_t>(dev)];
}
#endif
}  // namespace w5_warmup

#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
inline Tc2Status map_w4_cuda_err(int rc) noexcept {
  if (rc == 0) return TC2_OK;
  if (rc == static_cast<int>(cudaErrorInvalidValue)) return TC2_ERR_INVALID_ARG;
  if (rc == static_cast<int>(cudaErrorMemoryAllocation)) return TC2_ERR_OOM;
  if (rc == static_cast<int>(cudaErrorStreamCaptureUnsupported) ||
      rc == static_cast<int>(cudaErrorStreamCaptureInvalidated)) {
    return TC2_ERR_CAPTURE_UNSAFE;
  }
  return TC2_ERR_CUDA;
}
#endif

// Re-entrancy-safe W5-MR warmup: tc2_trunk_mr_v2_warmup calls tc2_trunk_msa_opm_warmup,
// which calls tc2_trunk_fork_dag_prealloc -> ensure_w4_warmed_once on the SAME thread.
// Keeping mr_flag/mr_mu separate from flag/mu and tracking in_mr_warmup() prevents deadlock
// while still serializing concurrent threads until warmup completes.
Tc2Status ensure_mr_warmed_once(int dev, Tc2StreamHandle stream) noexcept {
  if (dev < 0 || dev >= w5_warmup::kMaxDevs) return TC2_ERR_INVALID_ARG;
  if (w5_warmup::mr_flag(dev).load(std::memory_order_acquire)) return TC2_OK;
  if (w5_warmup::in_mr_warmup()) return TC2_OK;
  if (stream != nullptr && stream_capturing(stream)) return TC2_ERR_CAPTURE_UNSAFE;
  std::lock_guard<std::mutex> lock(w5_warmup::mr_mu());
  if (w5_warmup::mr_flag(dev).load(std::memory_order_acquire)) return TC2_OK;
  struct Guard {
    bool& f;
    explicit Guard(bool& ref) noexcept : f(ref) { f = true; }
    ~Guard() noexcept { f = false; }
  } guard(w5_warmup::in_mr_warmup());
  int orig_dev = 0;
  if (cudaGetDevice(&orig_dev) != cudaSuccess) return TC2_ERR_CUDA;
  if (dev != orig_dev && cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status mr_st = tc2_trunk_mr_v2_warmup(dev);
  const cudaError_t rest = (dev != orig_dev) ? cudaSetDevice(orig_dev) : cudaSuccess;
  if (mr_st != TC2_OK || rest != cudaSuccess) return (mr_st != TC2_OK) ? mr_st : TC2_ERR_CUDA;
  w5_warmup::mr_flag(dev).store(true, std::memory_order_release);
  return TC2_OK;
}

Tc2Status ensure_w4_warmed_once(int dev, Tc2StreamHandle stream) noexcept {
  if (dev < 0 || dev >= w5_warmup::kMaxDevs) return TC2_ERR_INVALID_ARG;
  if (!w5_warmup::flag(dev).load(std::memory_order_acquire)) {
    if (stream != nullptr && stream_capturing(stream)) return TC2_ERR_CAPTURE_UNSAFE;
    std::lock_guard<std::mutex> lock(w5_warmup::mu());
    if (!w5_warmup::flag(dev).load(std::memory_order_acquire)) {
      int orig_dev = 0;
      if (cudaGetDevice(&orig_dev) != cudaSuccess) return TC2_ERR_CUDA;
      if (dev != orig_dev && cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
      const int rc1 = tc2_w4_2b_h100_warmup();
      const int rc2 = (rc1 == 0) ? tc2_w41a_ta_warmup() : rc1;
      const int rc3 = (rc2 == 0) ? static_cast<int>(tc2_trunk_sm90a_tm_v6_warmup(dev)) : rc2;
      const int rc4 = (rc3 == 0) ? tc2_w5_fuse_sm90_warmup(stream) : rc3;
      const int rc5 = (rc4 == 0) ? static_cast<int>(tc2_tm_c4_sm90::warmup_v5(dev)) : rc4;
      const int rc5b = (rc5 == 0) ? tc2_sm90_tm_persist_warmup(dev) : rc5;
      // Pass dev=-1: caller already set/restores device, avoiding CUDA 13 cuCtxGetCurrent (cr=801) in k2_tma warmup.
      const int rc5c = (rc5b == 0 && tc2_sm90_tm_k2_tma_warmup != nullptr)
                           ? tc2_sm90_tm_k2_tma_warmup(-1)
                           : rc5b;
      const int rc6 = (rc5c == 0) ? tc2_w8_ta_warmup() : rc5c;
      const int rc7 = (rc6 == 0) ? tc2_w10_sm90_ta_f1_warmup(stream) : rc6;
      const int rc8 = (rc7 == 0) ? static_cast<int>(tc2_trunk_mxfp8_tape_warmup(dev)) : rc7;
      const int rc_all = rc8;
#else
      const int rc1 = tc2_sm120a_trimul_k1k3b_warmup(stream);
      const int rc2 = (rc1 == 0) ? tc2_sm120a_triattn_onchip_warmup(stream) : rc1;
      const int rc3 = (rc2 == 0) ? static_cast<int>(tc2_trunk_sm120a_ta_v6_warmup(dev)) : rc2;
      const int rc3b = (rc3 == 0) ? tc2_w10c_sm120a_ta_v6_olse_warmup(dev) : rc3;
      const int rc4 = (rc3b == 0) ? tc2_w5_fuse_sm120_warmup(stream) : rc3b;
      const int rc4b = (rc4 == 0 && sm8x_or_120_dev_ok(dev) &&
                        tc2_w5_fuse_sm120_seam1_bwd_enabled() != 0)
                           ? tc2_w5_fuse_sm120_seam1_bwd_warmup(stream)
                           : rc4;
      const int rc5 = (rc4b == 0) ? static_cast<int>(tc2_trunk_mxfp8_tape_warmup(dev)) : rc4b;
      const int rc6 = (rc5 == 0) ? tc2_sm120a_triattn_opt_warmup(stream) : rc5;
      const int rc_all = rc6;
#endif
      const cudaError_t rest = (dev != orig_dev) ? cudaSetDevice(orig_dev) : cudaSuccess;
      if (rc_all != 0 || rest != cudaSuccess) return TC2_ERR_CUDA;
      w5_warmup::flag(dev).store(true, std::memory_order_release);
    }
  }
  return ensure_mr_warmed_once(dev, stream);
}

Tc2Status ensure_fp8_warmed_once(int dev, Tc2StreamHandle stream) noexcept {
  if (!fp8_optin_enabled() && !fp8_run_auth_active()) return TC2_OK;
  if (dev < 0 || dev >= w5_warmup::kMaxDevs) return TC2_ERR_INVALID_ARG;
  if (w5_warmup::fp8_flag(dev).load(std::memory_order_acquire)) return TC2_OK;
  if (stream != nullptr && stream_capturing(stream)) return TC2_ERR_CAPTURE_UNSAFE;
  std::lock_guard<std::mutex> lock(w5_warmup::fp8_mu());
  if (w5_warmup::fp8_flag(dev).load(std::memory_order_acquire)) return TC2_OK;
  int orig_dev = 0;
  if (cudaGetDevice(&orig_dev) != cudaSuccess) return TC2_ERR_CUDA;
  if (dev != orig_dev && cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
  Tc2Status st = TC2_OK;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  if (tc2_trunk_fp8_v2_sm90a_pt_enabled() != 0) {
    st = tc2_trunk_fp8_v2_sm90a_pt_warmup(dev);
  }
#elif TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
  int mx_maj = 0, mx_min = 0;
  const bool is_mx = (cudaDeviceGetAttribute(&mx_maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                      cudaDeviceGetAttribute(&mx_min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                      (mx_maj * 10 + mx_min) >= 120);
  if (is_mx) {
    st = tc2_trunk_w7_mxfp8_sm120a_warmup(dev);
  } else {
    if (tc2_trunk_fp8_v2_sm120a_pt_enabled() != 0) {
      st = tc2_trunk_fp8_v2_sm120a_pt_warmup(dev);
    }
    if (st == TC2_OK && tc2_trunk_fp8_v2_sm120a_tm_enabled() != 0) {
      st = tc2_trunk_fp8_v2_sm120a_tm_warmup(dev);
    }
  }
#else
  (void)dev;
#endif
  const cudaError_t rest = (dev != orig_dev) ? cudaSetDevice(orig_dev) : cudaSuccess;
  if (st != TC2_OK || rest != cudaSuccess) return (st != TC2_OK) ? st : TC2_ERR_CUDA;
  w5_warmup::fp8_flag(dev).store(true, std::memory_order_release);
  return TC2_OK;
}

inline bool fp8_device_supported(int dev) noexcept {
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return false;
  }
  return (maj * 10 + minr) == 90;
#elif TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return false;
  }
  return (maj * 10 + minr) >= 89;
#else
  (void)dev;
  return false;
#endif
}

#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
Tc2Status ensure_w4_blas_warmed_once(
    int dev, void* cublas_ws, uint64_t cublas_ws_bytes, Tc2StreamHandle stream) noexcept {
  if (dev < 0 || dev >= w5_warmup::kMaxDevs) return TC2_ERR_INVALID_ARG;
  if (w5_warmup::blas_flag(dev).load(std::memory_order_acquire)) return TC2_OK;
  if (!cublas_ws || cublas_ws_bytes < TC2_CUBLAS_WS_BYTES) return TC2_ERR_INVALID_ARG;
  if (stream != nullptr && stream_capturing(stream)) return TC2_ERR_CAPTURE_UNSAFE;
  std::lock_guard<std::mutex> lock(w5_warmup::mu());
  if (w5_warmup::blas_flag(dev).load(std::memory_order_acquire)) return TC2_OK;
  int orig_dev = 0;
  if (cudaGetDevice(&orig_dev) != cudaSuccess) return TC2_ERR_CUDA;
  if (dev != orig_dev && cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
  const int rc = tc2_sm120a_trimul_k1k3b_warmup_blas(
      cublas_ws, static_cast<size_t>(cublas_ws_bytes), stream);
  const cudaError_t rest = (dev != orig_dev) ? cudaSetDevice(orig_dev) : cudaSuccess;
  if (rc != 0 || rest != cudaSuccess) return TC2_ERR_CUDA;
  w5_warmup::blas_flag(dev).store(true, std::memory_order_release);
  return TC2_OK;
}
#endif

struct W5Bump {
  uint8_t* base = nullptr;
  uint64_t cap = 0;
  uint64_t cur = 0;
  template <typename T>
  T* take(uint64_t count) noexcept {
    const uint64_t bytes = count * sizeof(T);
    const uint64_t start = (cur + 255ULL) & ~255ULL;
    const uint64_t end = start + bytes;
    if (!base || end < start || end > cap) return nullptr;
    cur = end;
    return reinterpret_cast<T*>(base + start);
  }
};

// Per-invocation, per-device RAII profiler (zero shared global event/state across streams or devices;
// fully suppressed during CUDA graph capture or when TC2_TRUNK_PROFILE != "1").
class ProfSession {
 public:
  ProfSession(Tc2StreamHandle stream, int num_phases, int base_phase, uint32_t nb) noexcept
      : base_phase_(base_phase), num_phases_(num_phases), nb_(static_cast<int>(nb)) {
    if (!profile_env_enabled() || num_phases_ <= 0 || base_phase_ < 0 ||
        base_phase_ + num_phases_ > kProfPhases || nb_ <= 0 || nb_ > kProfMaxBlocks) {
      return;
    }
    if (stream_capturing(stream)) return;
    const int per_phase = nb_ * kProfSubs * 2;
    const int total_ev = num_phases_ * per_phase + 2;
    evs_.reserve(static_cast<size_t>(total_ev));
    for (int i = 0; i < total_ev; ++i) {
      UniqueCudaEvent ev;
      if (UniqueCudaEvent::create(&ev, 0u) != cudaSuccess) {
        evs_.clear();
        return;
      }
      evs_.push_back(std::move(ev));
    }
    used_.assign(static_cast<size_t>(num_phases_ * nb_ * kProfSubs), 0u);
    active_ = true;
    (void)cudaEventRecord(evs_[static_cast<size_t>(num_phases_ * per_phase)].get(),
                          static_cast<cudaStream_t>(stream));
  }

  bool active() const noexcept { return active_; }

  void rec(Tc2StreamHandle stream, int phase, int sublayer, int blk, int is_end) noexcept {
    if (!active_) return;
    const int lp = phase - base_phase_;
    if (lp < 0 || lp >= num_phases_ || sublayer < 0 || sublayer >= kProfSubs ||
        blk < 0 || blk >= nb_) {
      return;
    }
    const int per_phase = nb_ * kProfSubs * 2;
    const int idx = lp * per_phase + (blk * kProfSubs + sublayer) * 2 + (is_end ? 1 : 0);
    if (is_end) used_[static_cast<size_t>((lp * nb_ + blk) * kProfSubs + sublayer)] = 1u;
    (void)cudaEventRecord(evs_[static_cast<size_t>(idx)].get(), static_cast<cudaStream_t>(stream));
  }

  void finish(Tc2StreamHandle stream, uint32_t L, uint32_t S) noexcept {
    if (!active_) return;
    active_ = false;
    auto s = static_cast<cudaStream_t>(stream);
    const int per_phase = nb_ * kProfSubs * 2;
    const int pass_base = num_phases_ * per_phase;
    (void)cudaEventRecord(evs_[static_cast<size_t>(pass_base + 1)].get(), s);
    if (cudaStreamSynchronize(s) != cudaSuccess) return;
    float wall_ms = 0.0f;
    (void)cudaEventElapsedTime(&wall_ms, evs_[static_cast<size_t>(pass_base)].get(),
                               evs_[static_cast<size_t>(pass_base + 1)].get());
    static const char* kPhaseNames[kProfPhases] = {"rec0_fwd", "rec1_fwd", "rec1_replay", "rec1_bwd"};
    for (int lp = 0; lp < num_phases_; ++lp) {
      const int p = base_phase_ + lp;
      double sums[kProfSubs]{};
      double tot = 0.0;
      int any = 0;
      for (int sub = 0; sub < kProfSubs; ++sub) {
        for (int b = 0; b < nb_; ++b) {
          if (!used_[static_cast<size_t>((lp * nb_ + b) * kProfSubs + sub)]) continue;
          any = 1;
          const int idx = lp * per_phase + (b * kProfSubs + sub) * 2;
          float ms = 0.0f;
          if (cudaEventElapsedTime(&ms, evs_[static_cast<size_t>(idx)].get(),
                                   evs_[static_cast<size_t>(idx + 1)].get()) == cudaSuccess) {
            sums[sub] += static_cast<double>(ms);
            tot += static_cast<double>(ms);
          }
        }
      }
      if (any) {
        const bool is_wall = (lp + 1 == num_phases_);
        std::fprintf(
            stderr,
            "[TC2_PROF] phase=%s L=%u S=%u nb=%d wall=%.3fms sum=%.3fms "
            "OPM=%.3f MR=%.3f MC=%.3f MT=%.3f TM_o=%.3f TM_i=%.3f TA_s=%.3f TA_e=%.3f PT=%.3f\n",
            kPhaseNames[p], L, S, nb_, (is_wall ? static_cast<double>(wall_ms) : tot), tot,
            sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], sums[6], sums[7], sums[8]);
        std::fflush(stderr);
      }
    }
  }

 private:
  int base_phase_ = 0;
  int num_phases_ = 0;
  int nb_ = 0;
  bool active_ = false;
  std::vector<UniqueCudaEvent> evs_;
  std::vector<uint8_t> used_;
};
}  // namespace
#else
namespace {
class ProfSession {
 public:
  ProfSession(Tc2StreamHandle, int, int, uint32_t) noexcept {}
  bool active() const noexcept { return false; }
  void rec(Tc2StreamHandle, int, int, int, int) noexcept {}
  void finish(Tc2StreamHandle, uint32_t, uint32_t) noexcept {}
};
}  // namespace
#endif

namespace {

constexpr uint64_t align256(uint64_t n) noexcept {
  return (n + (TC2_CACHE_ALIGN - 1ULL)) & ~(uint64_t(TC2_CACHE_ALIGN) - 1ULL);
}

constexpr bool is_sm90_family(uint32_t arch_id) noexcept {
  return arch_id == TC2_ARCH_SM90A || arch_id == TC2_ARCH_SM100A;
}

constexpr uint32_t kSaveMaskT2TriOlse = kSaveMaskT2LiteOlse | TC2_SAVE_TRIMUL_TRI;  // 0x3f

struct T2zFlags {
  bool drop_z2 = false;
  bool drop_z3 = false;
  bool strip_ln03 = false;
  bool unpad_ta = false;
  bool keep_tm_tri = false;
};

inline bool host_env_default_on(const char* afm_name, const char* legacy_name) noexcept {
  const char* v = ariax_formers::afm_getenv(afm_name, legacy_name);
  return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

inline bool host_env_eq_1(const char* afm_name, const char* legacy_name) noexcept {
  return ariax_formers::afm_env_eq_1(afm_name, legacy_name);
}

constexpr uint32_t kT2zModeAuto = 3u;

inline uint32_t t2z_mode_env_raw() noexcept {
  static const uint32_t v = []() noexcept {
    const char* e = ariax_formers::afm_getenv("AFM_T2Z", "TC2_TRUNK_T2Z");
    if (e == nullptr || e[0] == '\0') return kT2zModeAuto;
    if (e[0] == '0' && e[1] == '\0') return 0u;
    if (e[0] == '1' && e[1] == '\0') return 1u;
    if (e[0] == '2' && e[1] == '\0') return 2u;
    return kT2zModeAuto;
  }();
  return v;
}

inline uint32_t resolve_t2z_mode_from_desc(const Tc2BlockTapeDesc* bt) noexcept {
  const uint32_t raw = t2z_mode_env_raw();
  if (raw != kT2zModeAuto) return raw;
  // W15-HF2: Derive auto T2Z mode directly from the validated block descriptor (zero CUDA calls,
  // zero multi-GPU cache aliasing).
  if (bt != nullptr && bt->save_mask == kSaveMaskT2LiteOlse && bt->z_bounds[2].bytes == 0ULL) {
    return 2u;
  }
  return 1u;
}

inline T2zFlags t2z_flags_for(
    uint32_t arch_id, uint32_t num_blocks, uint32_t L, uint32_t N_msa,
    uint32_t ta_y_cols, bool db_atomic, uint32_t save_mask,
    const Tc2BlockTapeDesc* bt = nullptr) noexcept {
  T2zFlags f{};
  const uint32_t mode = resolve_t2z_mode_from_desc(bt);
  if (mode == 0u || num_blocks != TC2_MAX_EVOFORMER_BLOCKS || N_msa < 2u ||
      arch_id == TC2_ARCH_SM100A) {
    return f;
  }
  const bool sm90 = (arch_id == TC2_ARCH_SM90A);
  if (save_mask == kSaveMaskT2TriOlse) {
    const bool persist_on = host_env_default_on("AFM_SM90_TM_PERSIST", "TC2_TRUNK_SM90_TM_PERSIST");
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
    const bool s1_ok = persist_on && sm90_s1_nops_active_for_plan(arch_id, num_blocks, L) && sm90_ta_w8_enabled();
#else
    const bool s1_ok = sm90 && persist_on && sm90_s1_nops_active_for_plan(arch_id, num_blocks, L) &&
                       host_env_default_on("AFM_SM90_TA_W8", "TC2_TRUNK_SM90_TA_W8");
#endif
    if (sm90 && s1_ok) {
      f.drop_z2 = true;
      f.drop_z3 = true;
      f.strip_ln03 = true;
      f.unpad_ta = true;
      f.keep_tm_tri = true;
    }
    return f;
  }
  if (save_mask != kSaveMaskT2LiteOlse) {
    return f;
  }
  if (sm90) {
    const bool legacy = host_env_eq_1("AFM_SM90_TM_LEGACY", "TC2_TRUNK_SM90_TM_LEGACY");
    const uint32_t c4_max_l = host_env_eq_1("AFM_SM90_TM_C4_LONGL", "TC2_TRUNK_SM90_TM_C4_LONGL") ? 512u : 256u;
    const bool c4_active = !legacy && host_env_default_on("AFM_SM90_TM_C4", "TC2_TRUNK_SM90_TM_C4") &&
                           num_blocks > TC2_MAX_EXTRA_MSA_BLOCKS && L >= 128u && L <= c4_max_l;
    const bool s1_on = host_env_default_on("AFM_SM90_S1", "TC2_TRUNK_SM90_S1") &&
                       host_env_default_on("AFM_SM90_S1_BWD", "TC2_TRUNK_SM90_S1_BWD");
    const bool w8_on = host_env_default_on("AFM_SM90_TA_W8", "TC2_TRUNK_SM90_TA_W8");
    if (L > 256u && L <= 2048u && !legacy && !c4_active && s1_on && w8_on) {
      f.drop_z2 = true;
      f.drop_z3 = (mode >= 2u);
      f.strip_ln03 = true;
      f.unpad_ta = true;
    }
  } else {
    const bool bw_legacy = host_env_eq_1("AFM_BW_TA_LEGACY", "TC2_TRUNK_BW_TA_LEGACY");
    if (ta_y_cols == 512u && db_atomic && L >= 320u && L <= 1920u &&
        !bw_legacy) {
      f.drop_z2 = true;
      f.drop_z3 = (mode >= 2u);
      f.strip_ln03 = true;
    }
  }
  return f;
}

inline bool block_zb_valid(
    const Tc2BlockTapeDesc& bt, const T2zFlags& t2z, bool require_z0) noexcept {
  if ((bt.save_mask & TC2_SAVE_Z_BOUNDS) == 0u) return false;
  if (require_z0 && bt.z_bounds[0].bytes == 0ULL) return false;
  if (bt.z_bounds[3].bytes == 0ULL || bt.z_bounds[4].bytes == 0ULL) return false;
  const bool z1_ok = t2z.drop_z2 ? (bt.z_bounds[1].bytes == 0ULL) : (bt.z_bounds[1].bytes > 0ULL);
  const bool z2_ok = t2z.drop_z3 ? (bt.z_bounds[2].bytes == 0ULL) : (bt.z_bounds[2].bytes > 0ULL);
  return z1_ok && z2_ok;
}

#if defined(TC2_HAS_CUDA)
inline uint64_t compute_adapter_reserve_bytes(
    uint32_t arch_id, uint32_t L, uint32_t mode) noexcept {
  const bool sm90 = is_sm90_family(arch_id);
  uint64_t res = 0;
  uint64_t t_elems = static_cast<uint64_t>(L) * L;
  uint64_t pair_b = align256(t_elems * 128ULL * 2ULL);
  if ((sm90 && (L < 128u || L > 256u)) || (mode == 1u && L > 256u)) {
    res = align256(res + pair_b);
  }
  const uint32_t pad_align = (sm90 && L <= 256u) ? 8u : 64u;
  const uint32_t lp32 = (L + pad_align - 1u) & ~(pad_align - 1u);
  const uint64_t min_pad = (sm90 && L < 128u) ? 128ULL : 64ULL;
  const uint64_t lp = std::max<uint64_t>(min_pad, lp32);
  if (lp != static_cast<uint64_t>(L)) {
    const uint64_t lp_t = lp * lp;
    const uint64_t pad_pair_b = align256(lp_t * 128ULL * 2ULL);
    res += 3ULL * pad_pair_b + align256(lp * 128ULL) + align256(lp);
  }
  return res;
}

inline uint64_t compute_sb_fwd_scratch_bytes(uint32_t L, uint32_t S) noexcept {
  const uint64_t M = static_cast<uint64_t>(S) * L;
  const uint64_t me = M * 256ULL;
  const uint64_t pe = 8ULL * static_cast<uint64_t>(L) * L;
  const uint64_t mr_need = align256(me * 2ULL) + align256(4ULL * me * 2ULL) +
                           align256(pe * 2ULL) + 2ULL * align256(me * 2ULL);
  const uint64_t mc_cub = align256(me * 2ULL) + align256(4ULL * me * 2ULL) + 2ULL * align256(me * 2ULL);
  const uint64_t mt_cub = align256(me * 2ULL) + align256(M * 1024ULL * 2ULL) + align256(me * 2ULL);
  return std::max({mr_need, mc_cub, mt_cub, align256(8ULL * me * 4ULL)});
}

inline uint64_t compute_sb_bwd_scratch_bytes(uint32_t L, uint32_t S) noexcept {
  const uint64_t M = static_cast<uint64_t>(S) * L;
  const uint64_t me = M * 256ULL;
  const uint64_t pe = 8ULL * static_cast<uint64_t>(L) * L;
  const uint64_t mr_base = align256(me * 2ULL) + 3ULL * align256(4ULL * me * 2ULL) +
                           align256(pe * 2ULL) + 2ULL * align256(me * 2ULL);
  // msa_row_bwd_native uses fused FP32 dK/dV/dB for L <= 768 and legacy BF16 P_s/dS_s for L > 768.
  const uint64_t mr_need = (L <= 768u)
                               ? (mr_base + 2ULL * align256(me * 4ULL) + align256(pe * 4ULL))
                               : (mr_base + 2ULL * align256(static_cast<uint64_t>(S) * pe * 2ULL));
  const uint64_t mc_need = align256(me * 2ULL) + 3ULL * align256(4ULL * me * 2ULL) + align256(me * 2ULL);
  const uint64_t mt_need = align256(M * 1024ULL * 2ULL) + align256(me * 2ULL);
  return std::max({mr_need, mc_need, mt_need, align256(me * 4ULL)});
}

// True iff all Stream-B ops (MR v2 + MC2 + MT fused + factored OPM lookahead) are 100% cuBLAS-free.
inline bool msa_sb_nocublas_fwd(const Tc2ArchOps* ops, uint32_t L, uint32_t S) noexcept {
  return (!v7_mr_legacy_enabled()) && (L >= 16u) && (L <= 1920u) && (S == 2u) &&
         env_flag_default_on("TC2_MSA_USE_FUSED") &&
         env_flag_default_on("TC2_OPM_USE_FACTORED") &&
         ops->msa_row_fwd == &tc2_v7_msa_row_fwd &&
         ops->msa_col_fwd == &msa_col_fwd_native &&
         ops->msa_trans_fwd == &msa_trans_fwd_native;
}

inline bool msa_sb_nocublas_bwd(const Tc2ArchOps* ops, uint32_t L, uint32_t S) noexcept {
  return (!v7_mr_legacy_enabled()) && (L >= 16u) && (L <= 1920u) && (S == 2u) &&
         env_flag_default_on("TC2_MSA_USE_FUSED") &&
         env_flag_default_on("TC2_OPM_USE_FACTORED") &&
         ops->msa_row_bwd == &tc2_v7_msa_row_bwd &&
         ops->msa_col_bwd == &msa_col_bwd_native &&
         ops->msa_trans_bwd == &msa_trans_bwd_native;
}

// Exact sA pair-stack FWD scratch required (mirrors kernel bump allocators; zero extra padding!).
inline uint64_t compute_sa_fwd_pair_scratch_bytes(
    uint32_t arch_id, uint32_t L, uint32_t ta_s_pad, uint32_t tm_l_pad,
    bool save_tm, bool save_ta, bool has_drop, bool include_tm) noexcept {
  const bool sm90 = is_sm90_family(arch_id);
  const uint64_t pair_b = align256(static_cast<uint64_t>(L) * L * 128ULL * 2ULL);
  if (!sm90) {
    uint64_t tm_need = 0;
    if (include_tm && !save_tm) {
      // Mirrors kernels/sm120a/trimul_sm120a_k1k3b_fast_tu.cu:66-121.
      const uint64_t Lp = static_cast<uint64_t>(
          (tm_l_pad >= L && (tm_l_pad & 15u) == 0u) ? tm_l_pad : ((L + 15u) & ~15u));
      const uint64_t Tp = Lp * Lp;
      const bool do_pad = (Lp != static_cast<uint64_t>(L)) && ((L & 7u) != 0u);
      if (do_pad) {
        const uint64_t pad_pair = align256(Tp * 128ULL * 2ULL);
        tm_need += 2ULL * pad_pair + align256(Lp) +
                   (has_drop ? align256(Lp * 128ULL) : 0ULL) +
                   align256(Tp * 8ULL) +  // worst-case prev_st / ln_stats_pad
                   (env_flag_eq_1("TC2_W5_BIAS_SEAM") ? align256(Tp * 8ULL) : 0ULL);
      }
      tm_need += align256(Tp * 256ULL * 2ULL) + align256(Tp * 128ULL * 2ULL) +
                 align256((do_pad ? Tp : static_cast<uint64_t>(L) * L) * 8ULL);
    }
    const bool aligned8 = (L >= 64u) && ((L & 7u) == 0u);
    uint64_t ta_need = 0;
    // W8-BW-1 / W4-1B onchip_fwd (L in [64, 256], arbitrary L) defaults to fm=3
    // (K+V+Q+G+O = 5 pairs + bias [+ bias_pad when L%8!=0] = 51.52 MB @ L=200).
    if (L >= 64u && L <= 256u) {
      const uint64_t bias_b = align256(static_cast<uint64_t>(L) * L * 4ULL * 2ULL);
      const uint64_t L_pad = static_cast<uint64_t>((L + 7u) & ~7u);
      const uint64_t bias_pad_b = (L_pad != static_cast<uint64_t>(L))
                                      ? align256(4ULL * static_cast<uint64_t>(L) * L_pad * 2ULL)
                                      : 0ULL;
#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
      if (aligned8 && !v7_bw_ta_legacy_enabled() && v7_bw_ta_v6_small_enabled()) {
        const uint64_t n_pair = save_ta ? 2ULL : 5ULL;
        ta_need = n_pair * pair_b + bias_b;
      } else
#endif
      if (save_ta) {
        // Covers both tape_mode>=1 (2 pairs) and tape_mode==0 (temp Q,G,O = 3 pairs) + optional bias_pad.
        ta_need = 3ULL * pair_b + bias_pad_b;
      } else {
        ta_need = 5ULL * pair_b + bias_b + bias_pad_b;
      }
    } else {
      // W3A-2 opt_fwd / ta_v6 path (L>256 or non-%8).
      const uint64_t Lp = aligned8 ? static_cast<uint64_t>(L) : static_cast<uint64_t>(ta_s_pad);
      const uint64_t Tp = Lp * Lp;
      if (!aligned8) {
        const uint64_t pad_pair = align256(Tp * 128ULL * 2ULL);
        ta_need += 2ULL * pad_pair + align256(Lp) + (has_drop ? align256(Lp * 128ULL) : 0ULL);
      }
      if (!save_ta) {
        ta_need += align256(Tp * 512ULL * 2ULL) + align256(Tp * 4ULL * 2ULL) + align256(Tp * 128ULL * 2ULL);
      }
    }
    return std::max(tm_need, ta_need);
  }
  // sm_90a: W4-2B/tm_v6 (L<=512) & W4-1A (L<=256) or W8 TriAttn (L>256).
  uint64_t tm_need = 0;
  if (include_tm) {
    const uint64_t l_eff = (L < 64u) ? 64ULL : static_cast<uint64_t>(L);
    if (!save_tm) {
      const uint64_t def_pad = (L <= 208u) ? ((L + 15u) & ~15u) : ((L + 63u) & ~63u);
      const uint64_t ls_pad = static_cast<uint64_t>((tm_l_pad >= l_eff) ? tm_l_pad : def_pad);
      const uint64_t t_pad = l_eff * ls_pad;
      tm_need = align256(t_pad * 256ULL * 2ULL) + align256(t_pad * 128ULL * 2ULL);
    }
    if (L < 64u) {
      // Standalone persist fallback pads L < 64 to 64x64 (reuses dead planes as o_pad when !save_tm).
      const uint64_t pad_pair = align256(64ULL * 64ULL * 128ULL * 2ULL);
      tm_need += (save_tm ? 2ULL : 1ULL) * pad_pair + align256(64ULL) +
                 (has_drop ? align256(64ULL * 128ULL) : 0ULL);
    }
  }
  if (L > 256u) {
    // Mirrors SM90A TriAttn dispatch & W8 scratch sizing.
    const uint64_t s_pad = static_cast<uint64_t>((ta_s_pad >= L) ? ta_s_pad : ((L + 63u) & ~63u));
    const uint64_t t_dim = static_cast<uint64_t>(L) * s_pad;
    const uint64_t ntasks = 4ULL * static_cast<uint64_t>((L + 1u) / 2u) * (s_pad / 64ULL);
    uint64_t ta_need = align256(2ULL * sizeof(int32_t)) + align256(sizeof(int32_t)) +
                       align256((ntasks + 1ULL) * sizeof(int32_t)) + align256(sizeof(int32_t));
    if (!save_ta) {
      ta_need += align256(4ULL * t_dim * 128ULL * 2ULL) + align256(t_dim * 4ULL * 2ULL) +
                 align256(t_dim * 128ULL * 2ULL) + align256(t_dim * 4ULL * 4ULL);
    }
    if (has_drop) {
      ta_need += pair_b;
    }
    const uint64_t pad_res = ((L & 7u) != 0u) ? compute_adapter_reserve_bytes(arch_id, L, 1u) : 0ULL;
    return std::max(tm_need, ta_need) + pad_res;
  }
  const uint64_t t_elems = static_cast<uint64_t>(L) * L;
  const uint64_t bias_ld = static_cast<uint64_t>((L + 7u) & ~7u);
  uint64_t ta_need = 1024ULL;  // flags_ws + any_live_ws
  if (!save_ta) {
    ta_need += align256(4ULL * t_elems * 128ULL * 2ULL) +
               align256(static_cast<uint64_t>(L) * bias_ld * 4ULL * 2ULL) +
               align256(t_elems * 128ULL * 2ULL);
  }
  uint64_t pad_res = ((L & 7u) != 0u) ? compute_adapter_reserve_bytes(arch_id, L, 1u) : 0ULL;
  return std::max(tm_need, ta_need) + pad_res;
}

// Exact sA pair-stack BWD scratch required for TA (and optionally TM on sm_90a/sm_120a).
inline uint64_t compute_sa_bwd_ta_scratch_bytes(
    uint32_t arch_id, uint32_t L, uint32_t ta_s_pad, bool db_atomic, bool has_drop) noexcept {
  const bool sm90 = is_sm90_family(arch_id);
  if (!sm90) {
    const bool onchip_short = (L >= 64u) && (L <= 256u);
    const bool aligned8 = (L >= 64u) && ((L & 7u) == 0u);
    const uint64_t Lp = onchip_short
                            ? static_cast<uint64_t>((L + 7u) & ~7u)
                            : (aligned8 ? static_cast<uint64_t>(L) : static_cast<uint64_t>(ta_s_pad));
    const uint64_t Tp = onchip_short ? (static_cast<uint64_t>(L) * Lp) : (Lp * Lp);
    const uint64_t T_orig = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
    uint64_t need = 0;
    if (!onchip_short && !aligned8) {
      const uint64_t pad_pair = align256(Tp * 128ULL * 2ULL);
      need += 3ULL * pad_pair + align256(Lp) + (has_drop ? align256(Lp * 128ULL) : 0ULL);
    }
    // W8-BW-1 / W4-1B onchip_bwd (tape_mode=0, L<=256): Q + dov + dxg + dq + dk + dv = 6 pairs (+ pad aux if L%8!=0).
    // W3A-2 opt_bwd / ta_v6 allocates dqkvg(4) + dov(1) = 5 pairs.
    const uint64_t pair_slots = onchip_short ? 6ULL : 5ULL;
    const uint64_t pair_base = onchip_short ? T_orig : Tp;
    need += pair_slots * align256(pair_base * 128ULL * 2ULL) +
            align256(Tp * 4ULL * 4ULL) + align256(Tp * 4ULL * 2ULL);
    if (onchip_short && Lp != static_cast<uint64_t>(L)) {
      need += align256(Tp * 4ULL * 2ULL) + align256(Tp * 4ULL * 4ULL);  // bias_pad + lse_pad
    }
    if (db_atomic) {
      need += align256(Tp * 4ULL * 4ULL);
    } else {
      const uint64_t rows = onchip_short ? static_cast<uint64_t>(L) : Lp;
      const uint64_t groups = (rows + 3ULL) / 4ULL;
      const uint64_t db_T = onchip_short ? T_orig : Tp;
      need += align256(groups * Tp * 4ULL * 2ULL) + align256(db_T * 4ULL * 2ULL);
    }
    return need;
  }
  const uint64_t t_elems = static_cast<uint64_t>(L) * L;
  const uint64_t pair_a = align256(t_elems * 128ULL * 2ULL);
  const uint64_t pad_res = ((L & 7u) != 0u) ? compute_adapter_reserve_bytes(arch_id, L, 1u) : 0ULL;
  if (L > 256u) {
    // Mirrors SM90A TriAttn backward scratch sizing & dropout dsub_ws (pair_a).
    const uint64_t s_pad = static_cast<uint64_t>((ta_s_pad >= L) ? ta_s_pad : ((L + 63u) & ~63u));
    const uint64_t t_dim = static_cast<uint64_t>(L) * s_pad;
    const uint64_t s_sq4 = 4ULL * s_pad * s_pad;
    return 5ULL * align256(t_dim * 128ULL * 2ULL) + align256(t_dim * 4ULL * 4ULL) +
           2ULL * align256(s_sq4 * 4ULL) + (has_drop ? pair_a : 0ULL) + pad_res;
  }
  // sm_90a L<=256: W4-1A onchip_bwd (has_qkvg=true -> 5 pairs + delta + dbias; worst-case 3*lse covers short fallback).
  const uint64_t lse_a = align256(t_elems * 4ULL * 4ULL);
  return 5ULL * pair_a + 3ULL * lse_a + pad_res;
}

#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
inline uint64_t compute_sa_bwd_tm_sm90_scratch_bytes(uint32_t L, uint32_t tm_l_pad) noexcept {
  // W4-2B / tm_v6 (trimul_sm90a_v6_tu.cu:694) & standalone persist fallback:
  // dxg (L_eff^2) + dt/dl/dr (3 * L_eff * Ls), plus 64x64 pad buffers when L < 64.
  const uint64_t l_eff = (L < 64u) ? 64ULL : static_cast<uint64_t>(L);
  const bool use_pad = (tm_l_pad > l_eff);
  const uint64_t ls_pad = use_pad ? static_cast<uint64_t>(tm_l_pad) : l_eff;
  const uint64_t tri_min = align256(l_eff * l_eff * 128ULL * 2ULL);
  const uint64_t ws_pad = use_pad
                              ? align256(l_eff * ls_pad * 128ULL * 2ULL)
                              : tri_min;
  const uint64_t small_pad = (L < 64u)
                                 ? (3ULL * tri_min + align256(64ULL) + align256(64ULL * 128ULL))
                                 : 0ULL;
  return tri_min + 3ULL * ws_pad + small_pad;
}
#else
inline uint64_t compute_sa_bwd_tm_sm120_scratch_bytes(
    uint32_t L, uint32_t tm_l_pad, bool has_drop) noexcept {
  // Mirrors kernels/sm120a/trimul_sm120a_k1k3b_fast_tu.cu:123-155.
  const uint64_t Lp = static_cast<uint64_t>(
      (tm_l_pad >= L && (tm_l_pad & 15u) == 0u) ? tm_l_pad : ((L + 15u) & ~15u));
  const uint64_t Tp = Lp * Lp;
  const bool do_pad = (Lp != static_cast<uint64_t>(L)) && ((L & 7u) != 0u);
  uint64_t need = 0;
  if (do_pad) {
    need += 3ULL * align256(Tp * 128ULL * 2ULL) + align256(Lp) +
            (has_drop ? align256(Lp * 128ULL) : 0ULL);
  }
  need += align256(Tp * 128ULL * 2ULL) + align256(Tp * 128ULL * 2ULL) + align256(Tp * 256ULL * 2ULL);
  return need;
}
#endif

bool fork_debug_enabled() noexcept {
  static const bool en = []() {
    const char* v = std::getenv("TC2_TRUNK_FORK_DEBUG");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  return en;
}
#endif

struct PersistentBump {
  uint64_t cur = 0;
  Tc2TapeSlice alloc(uint64_t bytes) noexcept {
    if (bytes == 0) return {0, 0};
    const uint64_t start = align256(cur);
    cur = align256(start + bytes);
    return {start, bytes};
  }
};

// Mirrors tc2_tape_planner.cpp:592-659 exactly so TIER_1..TIER_3 persistent replay
// buffers never exceed plan.peak_scratch_bytes and never overlap sublayer workspaces.
struct PersistentLayout {
  Tc2TapeSlice z_bounds[5]{};
  Tc2TapeSlice pair_in_stage{};
  Tc2TapeSlice m_track[4]{};
  Tc2TapeSlice m_1bit{};
  Tc2TapeSlice opm_l{};
  Tc2TapeSlice opm_r{};
  Tc2TapeSlice tm_tri[2]{};
  Tc2TapeSlice tm_st_in[2]{};
  Tc2TapeSlice tm_st_out[2]{};
  Tc2TapeSlice tm_planes[2]{};
  Tc2TapeSlice tm_ps[2]{};
  Tc2TapeSlice tm_gs[2]{};
  Tc2TapeSlice ta_o[2]{};
  Tc2TapeSlice ta_lse[2]{};
  Tc2TapeSlice ta_st_in[2]{};
  Tc2TapeSlice ta_qkvg[2]{};
  Tc2TapeSlice ta_bias[2]{};
  Tc2TapeSlice ta_o_stage{};
  Tc2TapeSlice ta_fb_o{};
  Tc2TapeSlice ta_fb_lse{};
  Tc2TapeSlice ta_fb_st_in{};
  Tc2TapeSlice ta_fb_qkvg{};
  Tc2TapeSlice ta_fb_bias{};
  Tc2TapeSlice pt_1bit{};
  Tc2TapeSlice ln_stats[5]{};
  uint64_t replay_base = 0;
};

inline bool ta_raw_cabi_supported(
    uint32_t arch_id, uint32_t L, uint32_t ta_y_cols, bool db_atomic) noexcept {
  if (is_sm90_family(arch_id)) {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
    const bool w8_on = sm90_ta_w8_enabled();
#else
    const bool w8_on = host_env_default_on("AFM_SM90_TA_W8", "TC2_TRUNK_SM90_TA_W8");
#endif
    return (w8_on && L >= 128u && L <= 2048u) ||
           (L >= 64u && L <= 256u && (L & 7u) == 0u);
  }
  if (ta_y_cols != 512u || L < 64u) return false;
  if (L <= 256u) return true;
#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  const bool bw_legacy = v7_bw_ta_legacy_enabled();
#else
  const bool bw_legacy = host_env_eq_1("AFM_BW_TA_LEGACY", "TC2_TRUNK_BW_TA_LEGACY");
#endif
  return db_atomic && !bw_legacy && L <= 1920u;
}

PersistentLayout build_persistent_layout(
    const Tc2TapePlan& plan, const Tc2BlockTapeDesc& bt, const Tc2Dims& dims) noexcept {
  PersistentLayout pl{};
  const bool sm90 = is_sm90_family(plan.arch_id);
  const uint64_t L = dims.L;
  const uint64_t N_msa = dims.N_msa;
  const uint64_t T = L * L;
  const uint64_t tm_T = static_cast<uint64_t>(bt.tm_l_pad) * bt.tm_l_pad;
  uint64_t ta_T_y = 0;
  (void)compute_ta_elems_u64(plan.arch_id, dims.L, bt.ta_s_pad, &ta_T_y);

  const uint64_t pair_b = T * 128ULL * 2ULL;
  const uint64_t msa_b = N_msa * L * 256ULL * 2ULL;
  const uint64_t msa_1bit_b = N_msa * L * 128ULL;
  const uint64_t opm_proj_b = N_msa * L * 32ULL * 2ULL;
  const uint64_t tm_tri_b = tm_T * 128ULL * 2ULL;
  const uint64_t tm_st_b = sm90 ? 0ULL : (tm_T * 2ULL * 4ULL);
  // Invariant: share exact planner S1_NOPS predicate regardless of save_mask.
  const bool sm90_s1_nops_blk =
      sm90_s1_nops_active_for_plan(plan.arch_id, plan.num_blocks, dims.L);
#if defined(TC2_HAS_CUDA)
  const bool sm120_tm_nops_blk =
      sm120_tm_nops_active_for(plan.arch_id, plan.num_blocks, dims.L, dims.N_msa);
#else
  const char* s1b_e = std::getenv("TC2_TRUNK_SM120_SEAM1_BWD");
  const char* snops_e = std::getenv("TC2_TRUNK_SM120_TM_NOPS");
  const char* b7a_e = std::getenv("BC2_CUDA_TM_B7_ALG");
  const char* fp8tm_e = std::getenv("TC2_TRUNK_FP8_TM");
  const bool sm120_tm_nops_blk =
      plan.arch_id == TC2_ARCH_SM120A && plan.num_blocks == TC2_MAX_EVOFORMER_BLOCKS &&
      dims.N_msa >= 2u && dims.L >= 320u && dims.L <= 8192u && (dims.L % 16u) == 0u &&
      !(s1b_e && s1b_e[0] == '0' && s1b_e[1] == '\0') &&
      !(snops_e && snops_e[0] == '0' && snops_e[1] == '\0') &&
      !(b7a_e && b7a_e[0] == '0' && b7a_e[1] == '\0') &&
      !(fp8tm_e && fp8tm_e[0] == '1' && fp8tm_e[1] == '\0');
#endif
  const uint64_t tm_ps_b = (sm90_s1_nops_blk || sm120_tm_nops_blk) ? 0ULL : tm_tri_b;
  uint64_t tm_gs_b = sm120_tm_nops_blk ? 0ULL : tm_tri_b;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  if (sm90 && !sm90_tm_c4_tape_enabled(plan.num_blocks, dims.L)) tm_gs_b = 0ULL;
#else
  if (sm90) tm_gs_b = 0ULL;
#endif
  const uint64_t tm_ab_pad = static_cast<uint64_t>(
      sm90_tm_ab_pitch64_pad(plan.arch_id, plan.num_blocks, dims.L, dims.N_msa, dims.opm_first, bt.tm_l_pad));
  const uint64_t tm_planes_b =
      (tm_ab_pad != bt.tm_l_pad)
          ? (static_cast<uint64_t>(dims.L) * tm_ab_pad * 256ULL * 2ULL)
          : (tm_T * 256ULL * 2ULL);
  const uint64_t ta_o_b = ta_T_y * 128ULL * 2ULL;
  const uint64_t ta_lse_b = ta_T_y * 4ULL * 4ULL;
  const uint64_t ta_st_b = sm90 ? 0ULL : (ta_T_y * 2ULL * 4ULL);
  const uint64_t ta_qkvg_b = ta_T_y * static_cast<uint64_t>(bt.ta_y_cols) * 2ULL;
  const uint64_t ta_bias_b = ta_T_y * 4ULL * 2ULL;
  const uint64_t pt_1bit_b = T * 64ULL;
  const uint64_t ln_stat_b = T * 2ULL * 4ULL;

  PersistentBump b;
  const uint32_t m = bt.save_mask;
  const bool has_zb = (m & TC2_SAVE_Z_BOUNDS) != 0u;
  const bool has_mt = (m & TC2_SAVE_M_TRACK) != 0u;
  constexpr uint32_t kTmBwdMask = TC2_SAVE_TRIMUL_TRI | TC2_SAVE_TM_PLANES | TC2_SAVE_TM_PROJ_GATE;
  constexpr uint32_t kTaBwdMask = TC2_SAVE_TRIATTN_O_LSE | TC2_SAVE_TA_QKVG;
  constexpr uint32_t kPtBwdMask = TC2_SAVE_PT_1BIT | TC2_SAVE_LN_STATS;
  const bool has_tm_bwd = (m & kTmBwdMask) == kTmBwdMask;
  const bool has_ta_bwd = (m & kTaBwdMask) == kTaBwdMask;
  const bool has_pt_bwd = (m & kPtBwdMask) == kPtBwdMask;

  const T2zFlags t2z = t2z_flags_for(
      plan.arch_id, plan.num_blocks, dims.L, dims.N_msa, bt.ta_y_cols, bt.db_atomic != 0u, m, &bt);
  const uint8_t fmt_mask = bt.tape_fmt_mask;
  const bool mx_z0 = (fmt_mask & TC2_TAPE_FMT_Z0) != 0u;
  const bool mx_zb = (fmt_mask & TC2_TAPE_FMT_Z_BOUNDS) != 0u;
  const bool mx_ta_o = (fmt_mask & TC2_TAPE_FMT_TA_O) != 0u;
  const bool mx_tm_tri = (fmt_mask & TC2_TAPE_FMT_TM_TRI) != 0u;
  const bool mx_tm_pl = (fmt_mask & TC2_TAPE_FMT_TM_PLANES) != 0u;

  if (!has_zb) {
    for (int i = 0; i < 5; ++i) pl.z_bounds[i] = b.alloc(pair_b);
  } else {
    if (mx_z0) pl.z_bounds[0] = b.alloc(pair_b);
    if (t2z.drop_z2 || mx_zb) pl.z_bounds[1] = b.alloc(pair_b);
    if (t2z.drop_z3 || mx_zb) pl.z_bounds[2] = b.alloc(pair_b);
    if (mx_zb) {
      pl.z_bounds[3] = b.alloc(pair_b);
      pl.z_bounds[4] = b.alloc(pair_b);
    }
    if (mx_z0 && (dims.opm_first == 0u || dims.N_msa == 1u)) {
      pl.pair_in_stage = b.alloc(pair_b);
    }
  }
  if (!(has_zb && has_mt)) {
    for (int i = 0; i < 4; ++i) pl.m_track[i] = b.alloc(msa_b);
    pl.m_1bit = b.alloc(msa_1bit_b);
    pl.opm_l = b.alloc(opm_proj_b);
    pl.opm_r = b.alloc(opm_proj_b);
  }
  if (!(has_zb && has_tm_bwd)) {
    for (int i = 0; i < 2; ++i) {
      if (!t2z.keep_tm_tri || mx_tm_tri) pl.tm_tri[i] = b.alloc(tm_tri_b);
      pl.tm_st_in[i] = b.alloc(tm_st_b);
      pl.tm_st_out[i] = b.alloc(tm_st_b);
      pl.tm_planes[i] = b.alloc(tm_planes_b);
      pl.tm_ps[i] = b.alloc(tm_ps_b);
      pl.tm_gs[i] = b.alloc(tm_gs_b);
    }
  } else if (mx_tm_tri || mx_tm_pl) {
    for (int i = 0; i < 2; ++i) {
      if (mx_tm_tri) pl.tm_tri[i] = b.alloc(tm_tri_b);
      pl.tm_st_in[i] = b.alloc(bt.tm_st_in[i].bytes);
      pl.tm_st_out[i] = b.alloc(bt.tm_st_out[i].bytes);
      if (mx_tm_pl) pl.tm_planes[i] = b.alloc(tm_planes_b);
      pl.tm_ps[i] = b.alloc(bt.tm_ps[i].bytes);
      pl.tm_gs[i] = b.alloc(bt.tm_gs[i].bytes);
    }
  }
  const bool has_ta_olse = (m & TC2_SAVE_TRIATTN_O_LSE) != 0u;
  const bool has_ta_qkvg = (m & TC2_SAVE_TA_QKVG) != 0u;
#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  const bool sm8x_legacy = v7_bw_ta_legacy_enabled();
#else
  const bool sm8x_legacy = false;
#endif
  const bool is_olse_mask =
      (sm90 ? (dims.L >= 128u && dims.L <= 2048u)
            : (bt.ta_y_cols == 512u && bt.db_atomic != 0u &&
               dims.L >= 320u && dims.L <= 1920u && !sm8x_legacy)) &&
      (m == kSaveMaskT2LiteOlse || m == kSaveMaskT3TmOlse ||
       (m == kSaveMaskT2TriOlse && t2z.keep_tm_tri));
  if (is_olse_mask && has_zb && has_ta_olse && !has_ta_qkvg) {
    // Partial O+LSE attention tape: F1-only replay populates qkvg + bias; ta_o/ta_lse live on tape.
    for (int i = 0; i < 2; ++i) {
      pl.ta_qkvg[i] = b.alloc(ta_qkvg_b);
      pl.ta_bias[i] = b.alloc(ta_bias_b);
    }
    if (mx_ta_o) pl.ta_o_stage = b.alloc(t2z.unpad_ta ? pair_b : ta_o_b);
  } else if (!(has_zb && has_ta_bwd)) {
    for (int i = 0; i < 2; ++i) {
      pl.ta_o[i] = b.alloc(ta_o_b);
      pl.ta_lse[i] = b.alloc(ta_lse_b);
      pl.ta_st_in[i] = b.alloc(ta_st_b);
      pl.ta_qkvg[i] = b.alloc(ta_qkvg_b);
      pl.ta_bias[i] = b.alloc(ta_bias_b);
    }
  } else if (mx_ta_o) {
    if (ta_raw_cabi_supported(plan.arch_id, dims.L, bt.ta_y_cols, bt.db_atomic != 0u)) {
      pl.ta_o_stage = b.alloc(t2z.unpad_ta ? pair_b : ta_o_b);
    } else {
      pl.ta_fb_o = b.alloc(ta_o_b);
      pl.ta_fb_lse = b.alloc(ta_lse_b);
      pl.ta_fb_st_in = b.alloc(ta_st_b);
      pl.ta_fb_qkvg = b.alloc(bt.ta_qkvg[0].bytes > 0ULL ? bt.ta_qkvg[0].bytes : ta_qkvg_b);
      pl.ta_fb_bias = b.alloc(ta_bias_b);
    }
  }
  if (!(has_zb && has_pt_bwd)) {
    pl.pt_1bit = b.alloc(pt_1bit_b);
    for (int i = 0; i < 5; ++i) pl.ln_stats[i] = b.alloc(ln_stat_b);
  }
  pl.replay_base = b.cur;
  return pl;
}

// Tight forward-only MXFP8 staging arena (strict subset of PersistentLayout::replay_base;
// always 0 bytes when bt.tape_fmt_mask == 0 so BF16 forward is 100% untouched!).
struct FwdStageLayout {
  Tc2TapeSlice tm_tri[2]{};
  Tc2TapeSlice tm_st_in[2]{};
  Tc2TapeSlice tm_st_out[2]{};
  Tc2TapeSlice tm_planes[2]{};
  Tc2TapeSlice tm_ps[2]{};
  Tc2TapeSlice tm_gs[2]{};
  Tc2TapeSlice ta_o_stage{};
  Tc2TapeSlice ta_fb_o{};
  Tc2TapeSlice ta_fb_lse{};
  Tc2TapeSlice ta_fb_st_in{};
  Tc2TapeSlice ta_fb_qkvg{};
  Tc2TapeSlice ta_fb_bias{};
  uint64_t total_bytes = 0;
};

FwdStageLayout build_fwd_stage_layout(
    const Tc2TapePlan& plan, const Tc2BlockTapeDesc& bt, const Tc2Dims& dims,
    bool blk_fp8_tm) noexcept {
  FwdStageLayout fsl{};
  const uint8_t fmt = bt.tape_fmt_mask;
  if (fmt == 0u) return fsl;
  const bool sm90 = is_sm90_family(plan.arch_id);
  const uint64_t L = dims.L;
  const uint64_t T = L * L;
  const uint64_t tm_T = static_cast<uint64_t>(bt.tm_l_pad) * bt.tm_l_pad;
  uint64_t ta_T_y = 0;
  (void)compute_ta_elems_u64(plan.arch_id, dims.L, bt.ta_s_pad, &ta_T_y);
  const uint64_t pair_b = T * 128ULL * 2ULL;
  const uint64_t tm_tri_b = tm_T * 128ULL * 2ULL;
  const uint64_t tm_ab_pad = static_cast<uint64_t>(
      sm90_tm_ab_pitch64_pad(plan.arch_id, plan.num_blocks, dims.L, dims.N_msa, dims.opm_first, bt.tm_l_pad));
  const uint64_t tm_planes_b =
      (tm_ab_pad != bt.tm_l_pad)
          ? (static_cast<uint64_t>(dims.L) * tm_ab_pad * 256ULL * 2ULL)
          : (tm_T * 256ULL * 2ULL);
  const uint64_t ta_o_b = ta_T_y * 128ULL * 2ULL;
  const uint64_t ta_lse_b = ta_T_y * 4ULL * 4ULL;
  const uint64_t ta_st_b = sm90 ? 0ULL : (ta_T_y * 2ULL * 4ULL);
  const uint64_t ta_qkvg_b = ta_T_y * static_cast<uint64_t>(bt.ta_y_cols) * 2ULL;
  const uint64_t ta_bias_b = ta_T_y * 4ULL * 2ULL;
  const uint32_t m = bt.save_mask;
  const T2zFlags t2z = t2z_flags_for(
      plan.arch_id, plan.num_blocks, dims.L, dims.N_msa, bt.ta_y_cols, bt.db_atomic != 0u, m, &bt);
  const bool mx_tm_tri = (fmt & TC2_TAPE_FMT_TM_TRI) != 0u;
  const bool mx_tm_pl = (fmt & TC2_TAPE_FMT_TM_PLANES) != 0u;
  const bool mx_ta_o = (fmt & TC2_TAPE_FMT_TA_O) != 0u;
  constexpr uint32_t kTmBwdMask = TC2_SAVE_TRIMUL_TRI | TC2_SAVE_TM_PLANES | TC2_SAVE_TM_PROJ_GATE;
  const bool has_tm_bwd = (m & kTmBwdMask) == kTmBwdMask;
  const bool has_ta_olse = (m & TC2_SAVE_TRIATTN_O_LSE) != 0u;
  const bool has_ta_qkvg = (m & TC2_SAVE_TA_QKVG) != 0u;
  PersistentBump b;
  if (t2z.keep_tm_tri && !has_tm_bwd && mx_tm_tri) {
    for (int i = 0; i < 2; ++i) fsl.tm_tri[i] = b.alloc(tm_tri_b);
  } else if (has_tm_bwd && !blk_fp8_tm && (mx_tm_tri || mx_tm_pl)) {
    for (int i = 0; i < 2; ++i) {
      if (mx_tm_tri) fsl.tm_tri[i] = b.alloc(tm_tri_b);
      fsl.tm_st_in[i] = b.alloc(bt.tm_st_in[i].bytes);
      fsl.tm_st_out[i] = b.alloc(bt.tm_st_out[i].bytes);
      if (mx_tm_pl) fsl.tm_planes[i] = b.alloc(tm_planes_b);
      fsl.tm_ps[i] = b.alloc(bt.tm_ps[i].bytes);
      fsl.tm_gs[i] = b.alloc(bt.tm_gs[i].bytes);
    }
  }
  if (has_ta_olse && mx_ta_o) {
    if (!has_ta_qkvg || ta_raw_cabi_supported(plan.arch_id, dims.L, bt.ta_y_cols, bt.db_atomic != 0u)) {
      fsl.ta_o_stage = b.alloc(t2z.unpad_ta ? pair_b : ta_o_b);
    } else {
      fsl.ta_fb_o = b.alloc(ta_o_b);
      fsl.ta_fb_lse = b.alloc(ta_lse_b);
      fsl.ta_fb_st_in = b.alloc(ta_st_b);
      fsl.ta_fb_qkvg = b.alloc(bt.ta_qkvg[0].bytes > 0ULL ? bt.ta_qkvg[0].bytes : ta_qkvg_b);
      fsl.ta_fb_bias = b.alloc(ta_bias_b);
    }
  }
  fsl.total_bytes = b.cur;
  return fsl;
}

// NOTE: ctx.weight_slab_base is a device pointer (CUDA/XLA FFI) — never dereference it
// on the host! Offsets are computed deterministically via wl_compute_block_offsets(),
// matching the header table written asynchronously by weight_pack_tu.cu.
constexpr uint32_t kRunFlagRawBlockPayload = (1u << 24);
constexpr uint32_t kRunFlagIncludePairTrans = (1u << 25);

inline Tc2BlockWeightOffsets block_weights_desc(
    uint32_t arch_id, uint32_t num_blocks, uint32_t block_idx) noexcept {
  return wl_compute_block_offsets(arch_id, num_blocks, block_idx);
}

// Zero-copy raw block payload slice: ctx.weight_slab_base points directly at block data (base=0).
inline Tc2BlockWeightOffsets raw_block_weights_desc(uint32_t arch_id) noexcept {
  return wl_compute_raw_block_offsets(arch_id);
}

inline Tc2ConstTensorView make_const_pair_view(const void* ptr, uint32_t L, uint32_t C_z) noexcept {
  return Tc2ConstTensorView{ptr, static_cast<uint64_t>(L) * L, C_z, C_z, TC2_DTYPE_BF16, 0};
}

inline Tc2TensorView make_pair_view(void* ptr, uint32_t L, uint32_t C_z) noexcept {
  return Tc2TensorView{ptr, static_cast<uint64_t>(L) * L, C_z, C_z, TC2_DTYPE_BF16, 0};
}

inline const uint8_t* pair_keep_ptr(
    const uint8_t* base, uint32_t block_idx, int sub_idx, uint32_t L, uint32_t C_z) noexcept {
  if (!base) return nullptr;
  const uint64_t stride = static_cast<uint64_t>(L) * C_z;
  return base + (static_cast<uint64_t>(block_idx) * 4ULL + static_cast<uint64_t>(sub_idx)) * stride;
}

inline const uint8_t* msa_keep_ptr(
    const uint8_t* base, uint32_t block_idx, uint32_t L, uint32_t C_m) noexcept {
  if (!base) return nullptr;
  return base + static_cast<uint64_t>(block_idx) * static_cast<uint64_t>(L) * C_m;
}

inline Tc2ConstTensorView make_const_msa_view(
    const void* ptr, uint32_t N_msa, uint32_t L, uint32_t C_m) noexcept {
  return Tc2ConstTensorView{ptr, static_cast<uint64_t>(N_msa) * L, C_m, C_m, TC2_DTYPE_BF16, 0};
}

inline Tc2TensorView make_msa_view(
    void* ptr, uint32_t N_msa, uint32_t L, uint32_t C_m) noexcept {
  return Tc2TensorView{ptr, static_cast<uint64_t>(N_msa) * L, C_m, C_m, TC2_DTYPE_BF16, 0};
}

inline Tc2Status check_slab_base(const Tc2ExecContext& ctx) noexcept {
  return ctx.weight_slab_base ? TC2_OK : TC2_ERR_INVALID_ARG;
}

inline bool block_has_tm_any(const Tc2BlockTapeDesc& bt) noexcept {
  return bt.tm_tri[0].bytes > 0 || bt.tm_tri[1].bytes > 0 ||
         bt.tm_planes[0].bytes > 0 || bt.tm_planes[1].bytes > 0 ||
         bt.tm_ps[0].bytes > 0 || bt.tm_ps[1].bytes > 0 ||
         bt.tm_gs[0].bytes > 0 || bt.tm_gs[1].bytes > 0 ||
         bt.tm_st_in[0].bytes > 0 || bt.tm_st_in[1].bytes > 0 ||
         bt.tm_st_out[0].bytes > 0 || bt.tm_st_out[1].bytes > 0;
}

inline bool block_has_tm_all(const Tc2BlockTapeDesc& bt, bool sm90) noexcept {
  const bool nops_pg = bt.tm_ps[0].bytes == 0 && bt.tm_ps[1].bytes == 0 &&
                       bt.tm_gs[0].bytes == 0 && bt.tm_gs[1].bytes == 0 &&
                       (bt.save_mask & TC2_SAVE_TM_PROJ_GATE) != 0u;
  const bool ps_ok = (bt.tm_ps[0].bytes > 0 && bt.tm_ps[1].bytes > 0) || nops_pg;
  const bool gs_ok = (bt.tm_gs[0].bytes > 0 && bt.tm_gs[1].bytes > 0) || nops_pg;
  return bt.tm_tri[0].bytes > 0 && bt.tm_tri[1].bytes > 0 &&
         bt.tm_planes[0].bytes > 0 && bt.tm_planes[1].bytes > 0 &&
         ps_ok &&
         (sm90 || (gs_ok &&
                   bt.tm_st_in[0].bytes > 0 && bt.tm_st_in[1].bytes > 0 &&
                   bt.tm_st_out[0].bytes > 0 && bt.tm_st_out[1].bytes > 0));
}

inline bool block_has_ta_any(const Tc2BlockTapeDesc& bt) noexcept {
  return bt.ta_o[0].bytes > 0 || bt.ta_o[1].bytes > 0 ||
         bt.ta_lse[0].bytes > 0 || bt.ta_lse[1].bytes > 0 ||
         bt.ta_qkvg[0].bytes > 0 || bt.ta_qkvg[1].bytes > 0 ||
         bt.ta_bias[0].bytes > 0 || bt.ta_bias[1].bytes > 0 ||
         bt.ta_st_in[0].bytes > 0 || bt.ta_st_in[1].bytes > 0;
}

inline bool block_has_ta_all(const Tc2BlockTapeDesc& bt, bool sm90) noexcept {
  return bt.ta_o[0].bytes > 0 && bt.ta_o[1].bytes > 0 &&
         bt.ta_lse[0].bytes > 0 && bt.ta_lse[1].bytes > 0 &&
         bt.ta_qkvg[0].bytes > 0 && bt.ta_qkvg[1].bytes > 0 &&
         bt.ta_bias[0].bytes > 0 && bt.ta_bias[1].bytes > 0 &&
         (sm90 || (bt.ta_st_in[0].bytes > 0 && bt.ta_st_in[1].bytes > 0));
}

inline bool block_has_t2_tri_only(
    const Tc2BlockTapeDesc& bt, bool sm90, uint32_t L) noexcept {
  if (!sm90 || bt.save_mask != kSaveMaskT2TriOlse) return false;
  // Legacy Tier 2 also uses 0x3f. Only T2Z omits both Z2 and Z3.
  if (bt.z_bounds[1].bytes != 0ULL || bt.z_bounds[2].bytes != 0ULL) return false;
  const uint64_t Ls = (static_cast<uint64_t>(L) + 7ULL) & ~7ULL;
  const uint64_t tri_b = ((bt.tape_fmt_mask & TC2_TAPE_FMT_TM_TRI) != 0u)
                             ? tc2_mxfp8_elems_total_bytes(static_cast<uint64_t>(L) * Ls * 128ULL)
                             : (static_cast<uint64_t>(L) * Ls * 128ULL * 2ULL);
  return bt.tm_tri[0].bytes >= tri_b && bt.tm_tri[1].bytes >= tri_b &&
         bt.tm_planes[0].bytes == 0ULL && bt.tm_planes[1].bytes == 0ULL &&
         bt.tm_ps[0].bytes == 0ULL && bt.tm_ps[1].bytes == 0ULL &&
         bt.tm_gs[0].bytes == 0ULL && bt.tm_gs[1].bytes == 0ULL;
}

inline bool block_has_ta_olse_only(const Tc2BlockTapeDesc& bt, bool sm90, uint32_t L) noexcept {
  const bool is_olse_mask =
      (bt.save_mask == kSaveMaskT2LiteOlse || bt.save_mask == kSaveMaskT3TmOlse ||
       (sm90 && bt.save_mask == kSaveMaskT2TriOlse && block_has_t2_tri_only(bt, true, L)));
#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  const bool sm8x_legacy = v7_bw_ta_legacy_enabled();
#else
  const bool sm8x_legacy = false;
#endif
  const bool geom_ok = sm90
      ? (L >= 128u && L <= 2048u)
      : (bt.ta_y_cols == 512u && bt.db_atomic != 0u &&
         L >= 320u && L <= 1920u && !sm8x_legacy);
  const bool st_ok = sm90
      ? (bt.ta_st_in[0].bytes == 0 && bt.ta_st_in[1].bytes == 0)
      : (bt.ta_st_in[0].bytes > 0 && bt.ta_st_in[1].bytes > 0);
  return geom_ok && is_olse_mask &&
         bt.ta_o[0].bytes > 0 && bt.ta_o[1].bytes > 0 &&
         bt.ta_lse[0].bytes > 0 && bt.ta_lse[1].bytes > 0 &&
         bt.ta_qkvg[0].bytes == 0 && bt.ta_qkvg[1].bytes == 0 &&
         bt.ta_bias[0].bytes == 0 && bt.ta_bias[1].bytes == 0 &&
         st_ok;
}

inline bool sm90_ta_olse_route_ok(const Tc2ArchOps* ops, uint32_t L) noexcept {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  return ops != nullptr && L >= 128u && L <= 2048u &&
         sm90_ta_w8_enabled() && (L != 208u || sm90_ta_w8_208_enabled()) &&
         ops->triattn_fwd == &tc2_w5_sm90a_triattn_fwd &&
         ops->triattn_bwd == &tc2_w5_sm90a_triattn_bwd;
#else
  (void)ops;
  (void)L;
  return false;
#endif
}

inline bool sm8x_ta_olse_route_ok(
    const Tc2ArchOps* ops, const Tc2BlockTapeDesc& bt, uint32_t L) noexcept {
#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  return ops != nullptr && bt.ta_y_cols == 512u && bt.db_atomic != 0u &&
         L >= 320u && L <= 1920u &&
         !v7_bw_ta_legacy_enabled() &&
         ops->triattn_fwd == &tc2_w5_sm120a_triattn_fwd &&
         ops->triattn_bwd == &tc2_w5_sm120a_triattn_bwd;
#else
  (void)ops;
  (void)bt;
  (void)L;
  return false;
#endif
}

inline bool ta_olse_route_ok(
    const Tc2ArchOps* ops, const Tc2BlockTapeDesc& bt, bool sm90, uint32_t L) noexcept {
  return sm90 ? sm90_ta_olse_route_ok(ops, L) : sm8x_ta_olse_route_ok(ops, bt, L);
}

inline bool sm90_tm_nops_route_ok(
    const Tc2ArchOps* ops, const Tc2BlockTapeDesc& bt, uint32_t L) noexcept {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  return ops != nullptr &&
         bt.tm_ps[0].bytes == 0ULL && bt.tm_ps[1].bytes == 0ULL &&
         bt.tm_gs[0].bytes == 0ULL && bt.tm_gs[1].bytes == 0ULL &&
         L > 256u && L <= 2048u &&
         !v7_sm90_tm_legacy_enabled() &&
         ops->trimul_fwd == &tc2_w5_sm90a_trimul_fwd &&
         ops->trimul_bwd == &tc2_w5_sm90a_trimul_bwd;
#else
  (void)ops;
  (void)bt;
  (void)L;
  return false;
#endif
}

#if !defined(TC2_HAS_CUDA) || (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
inline bool sm120_tm_nops_route_ok(
    const Tc2ArchOps* ops, int dev, uint32_t arch_id, uint32_t num_blocks,
    const Tc2BlockTapeDesc& bt, uint32_t L, bool fp8_tm_req) noexcept {
  (void)ops; (void)dev; (void)arch_id; (void)num_blocks; (void)bt; (void)L; (void)fp8_tm_req;
  return false;
}
#endif

inline bool block_has_mt_all(const Tc2BlockTapeDesc& bt) noexcept {
  return ((bt.save_mask & TC2_SAVE_M_TRACK) != 0u) &&
         bt.msa_row_in.bytes > 0 && bt.msa_col_in.bytes > 0 &&
         bt.msa_trans_in.bytes > 0 && bt.msa_trans_relu_1bit.bytes > 0 &&
         bt.opm_in.bytes > 0 && bt.opm_left_proj.bytes > 0 &&
         bt.opm_right_proj.bytes > 0;
}

inline bool block_has_pt_any(const Tc2BlockTapeDesc& bt) noexcept {
  return bt.pt_relu_1bit.bytes > 0 || bt.ln_stats[4].bytes > 0;
}

inline bool block_has_pt_all(const Tc2BlockTapeDesc& bt) noexcept {
  return ((bt.save_mask & TC2_SAVE_PT_1BIT) != 0u) &&
         ((bt.save_mask & TC2_SAVE_LN_STATS) != 0u) &&
         bt.pt_relu_1bit.bytes > 0 && bt.ln_stats[4].bytes > 0;
}

inline Tc2Status check_full_evo_fwd_ops(const Tc2ArchOps* ops) noexcept {
  if (!ops || !ops->opm_fwd || !ops->msa_row_fwd || !ops->msa_col_fwd ||
      !ops->msa_trans_fwd || !ops->trimul_fwd || !ops->triattn_fwd ||
      !ops->pair_trans_fwd) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  return TC2_OK;
}

inline Tc2Status check_full_evo_bwd_ops(const Tc2ArchOps* ops) noexcept {
  if (check_full_evo_fwd_ops(ops) != TC2_OK) return TC2_ERR_UNSUPPORTED_ARCH;
  if (!ops->opm_bwd || !ops->msa_row_bwd || !ops->msa_col_bwd ||
      !ops->msa_trans_bwd || !ops->trimul_bwd || !ops->triattn_bwd ||
      !ops->pair_trans_bwd) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  return TC2_OK;
}

inline uint8_t ta_args_flags(int ta_tape_mode, bool ta_inline_bt) noexcept {
  return static_cast<uint8_t>(
      0x01u |
      ((static_cast<uint32_t>(ta_tape_mode) & 0x03u) << 1) |
      (ta_inline_bt ? 0x08u : 0x00u));
}

#if defined(TC2_HAS_CUDA)
#if TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
inline bool fp8_sm120_tm_plane_offsets(
    uint32_t L, uint64_t* off_b, uint64_t* off_sa_st, uint64_t* off_sb_st,
    uint64_t* off_sa, uint64_t* off_sb, uint64_t* off_s_tri, uint64_t* total_b) noexcept {
  if (L < 64u || L > 640u) return false;
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Lp32 = (Lu + 31ULL) & ~31ULL;
  const uint64_t n_st = static_cast<uint64_t>((L + 127) >> 7);
  const uint64_t n_n32 = static_cast<uint64_t>((L + 31) >> 5);
  const uint64_t ab_b = align256(128ULL * Lu * Lp32);
  const uint64_t sst_b = align256(128ULL * n_st * Lu * 4ULL);
  const uint64_t srow_b = align256(128ULL * Lu * 4ULL);
  const uint64_t stri_b = align256(Lu * n_n32 * 128ULL * 4ULL);
  uint64_t cur = 0ULL;
  cur += ab_b;
  if (off_b) *off_b = cur;
  cur += ab_b;
  if (off_sa_st) *off_sa_st = cur;
  cur += sst_b;
  if (off_sb_st) *off_sb_st = cur;
  cur += sst_b;
  if (off_sa) *off_sa = cur;
  cur += srow_b;
  if (off_sb) *off_sb = cur;
  cur += srow_b;
  if (off_s_tri) *off_s_tri = cur;
  cur += stri_b;
  if (total_b) *total_b = cur;
  return true;
}

inline bool mxfp8_dev_ok(int dev) noexcept {
  if (dev < 0) return false;
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return false;
  }
  return (maj * 10 + minr) >= 120;
}

struct MxFp8ActiveCache {
  const void* pt_base = nullptr;
  uint64_t pt_stride = 0;
  const void* tm_base = nullptr;
  uint64_t tm_stride = 0;
  uint32_t num_blocks = 0;
  uint32_t arch_id = 0;
  bool valid = false;
};

inline MxFp8ActiveCache& mxfp8_tls_cache() noexcept {
  thread_local MxFp8ActiveCache c{};
  return c;
}

struct ScopedMxFp8Cache {
  MxFp8ActiveCache prev{};
  bool pushed = false;
  ScopedMxFp8Cache(bool enable, int dev, const void* slab_base, uint32_t nb, uint64_t slab_epoch, uint32_t aid) noexcept {
    if (!enable) return;
    prev = mxfp8_tls_cache();
    pushed = true;
    MxFp8ActiveCache cur{};
    if (slab_base != nullptr && nb > 0u && slab_epoch != 0ULL &&
        tc2_lookup_mxfp8_weight_cache(
            dev, slab_base, nb, slab_epoch,
            &cur.pt_base, &cur.pt_stride, &cur.tm_base, &cur.tm_stride)) {
      cur.num_blocks = nb;
      cur.arch_id = aid;
      cur.valid = (cur.pt_base != nullptr && cur.tm_base != nullptr);
    }
    mxfp8_tls_cache() = cur;
  }
  ~ScopedMxFp8Cache() noexcept {
    if (pushed) mxfp8_tls_cache() = prev;
  }
  ScopedMxFp8Cache(const ScopedMxFp8Cache&) = delete;
  ScopedMxFp8Cache& operator=(const ScopedMxFp8Cache&) = delete;
};

inline const void* mxfp8_lookup_pt_w(uint64_t sublayer_off) noexcept {
  const auto& c = mxfp8_tls_cache();
  if (!c.valid || !c.pt_base || c.pt_stride == 0ULL) return nullptr;
  const uint64_t data_off = wl_data_offset(c.num_blocks);
  const uint64_t blk_sz = wl_block_bytes(c.arch_id);
  if (blk_sz == 0ULL || sublayer_off < data_off) return nullptr;
  const uint64_t bi = (sublayer_off - data_off) / blk_sz;
  if (bi >= c.num_blocks) return nullptr;
  return static_cast<const uint8_t*>(c.pt_base) + bi * c.pt_stride;
}

inline const void* mxfp8_lookup_tm_w(uint64_t sublayer_off, bool outgoing) noexcept {
  const auto& c = mxfp8_tls_cache();
  if (!c.valid || !c.tm_base || c.tm_stride == 0ULL) return nullptr;
  const uint64_t data_off = wl_data_offset(c.num_blocks);
  const uint64_t blk_sz = wl_block_bytes(c.arch_id);
  if (blk_sz == 0ULL || sublayer_off < data_off) return nullptr;
  const uint64_t bi = (sublayer_off - data_off) / blk_sz;
  if (bi >= c.num_blocks) return nullptr;
  const uint64_t slot = bi * 2ULL + (outgoing ? 0ULL : 1ULL);
  return static_cast<const uint8_t*>(c.tm_base) + slot * c.tm_stride;
}

inline bool mxfp8_tm_plane_offsets(
    uint32_t L, uint64_t* off_bq, uint64_t* off_sa, uint64_t* off_sb,
    uint64_t* off_stri, uint64_t* total_b) noexcept {
  if (L < 64u || L > 2048u) return false;
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Lp64 = (Lu + 63ULL) & ~63ULL;
  const uint64_t n_k32 = Lp64 >> 5;
  const uint64_t n_n32 = (Lu + 31ULL) >> 5;
  const uint64_t ab_b = align256(128ULL * Lu * Lp64);
  const uint64_t sab_b = align256(128ULL * Lu * n_k32);
  const uint64_t stri_b = align256(Lu * n_n32 * 128ULL);
  uint64_t cur = 0ULL;
  cur += ab_b;
  if (off_bq) *off_bq = cur;
  cur += ab_b;
  if (off_sa) *off_sa = cur;
  cur += sab_b;
  if (off_sb) *off_sb = cur;
  cur += sab_b;
  if (off_stri) *off_stri = cur;
  cur += stri_b;
  if (total_b) *total_b = cur;
  return true;
}

// Resolves direct W18-2 MXFP8 TriMul tape pointers for BOTH BF16-sized tape (Mode A)
// and W18-3 HybB+ MXFP8 tape (Mode B1: L%64==0 split s_tri into tm_tri; Mode B2: b_q in tm_ps).
struct MxFp8TmTapePtrs {
  uint8_t* a_q = nullptr;
  uint8_t* b_q = nullptr;
  uint8_t* s_a = nullptr;
  uint8_t* s_b = nullptr;
  uint8_t* tri_q = nullptr;
  uint8_t* s_tri = nullptr;
  float* st_in = nullptr;
  float* st_out = nullptr;
};

inline bool mxfp8_tm_resolve_tape_ptrs(
    uint32_t L, const Tc2BlockTapeDesc& bt, int d, uint8_t* tb, MxFp8TmTapePtrs* out) noexcept {
  if (L < 64u || L > 2048u || d < 0 || d > 1) return false;
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t T = Lu * Lu;
  const uint64_t Lp64 = (Lu + 63ULL) & ~63ULL;
  const uint64_t n_k32 = Lp64 >> 5;
  const uint64_t n_n32 = (Lu + 31ULL) >> 5;
  const uint64_t ab_b = align256(128ULL * Lu * Lp64);
  const uint64_t sab_b = align256(128ULL * Lu * n_k32);
  const uint64_t stri_b = align256(Lu * n_n32 * 128ULL);
  const uint64_t tri_b = 128ULL * T;
  const uint64_t tri_a = align256(tri_b);
  const uint64_t st_b = 8ULL * T;
  if (bt.tm_tri[d].bytes < tri_b || bt.tm_st_in[d].bytes < st_b || bt.tm_st_out[d].bytes < st_b) {
    return false;
  }
  const uint64_t pl_full = 2ULL * ab_b + 2ULL * sab_b + stri_b;
  const uint64_t pl_ab = 2ULL * ab_b + 2ULL * sab_b;
  const uint64_t pl_a_scales = ab_b + 2ULL * sab_b + stri_b;
  if (bt.tm_planes[d].bytes >= pl_full) {
    if (out && tb) {
      uint8_t* pl = tb + bt.tm_planes[d].offset;
      out->a_q = pl;
      out->b_q = pl + ab_b;
      out->s_a = pl + 2ULL * ab_b;
      out->s_b = pl + 2ULL * ab_b + sab_b;
      out->s_tri = pl + 2ULL * ab_b + 2ULL * sab_b;
      out->tri_q = tb + bt.tm_tri[d].offset;
      out->st_in = reinterpret_cast<float*>(tb + bt.tm_st_in[d].offset);
      out->st_out = reinterpret_cast<float*>(tb + bt.tm_st_out[d].offset);
    }
    return true;
  }
  if (bt.tm_planes[d].bytes >= pl_ab && bt.tm_tri[d].bytes >= tri_a + stri_b) {
    if (out && tb) {
      uint8_t* pl = tb + bt.tm_planes[d].offset;
      uint8_t* tr = tb + bt.tm_tri[d].offset;
      out->a_q = pl;
      out->b_q = pl + ab_b;
      out->s_a = pl + 2ULL * ab_b;
      out->s_b = pl + 2ULL * ab_b + sab_b;
      out->tri_q = tr;
      out->s_tri = tr + tri_a;
      out->st_in = reinterpret_cast<float*>(tb + bt.tm_st_in[d].offset);
      out->st_out = reinterpret_cast<float*>(tb + bt.tm_st_out[d].offset);
    }
    return true;
  }
  if (bt.tm_planes[d].bytes >= pl_a_scales && bt.tm_ps[d].bytes >= ab_b) {
    if (out && tb) {
      uint8_t* pl = tb + bt.tm_planes[d].offset;
      out->a_q = pl;
      out->s_a = pl + ab_b;
      out->s_b = pl + ab_b + sab_b;
      out->s_tri = pl + ab_b + 2ULL * sab_b;
      out->b_q = tb + bt.tm_ps[d].offset;
      out->tri_q = tb + bt.tm_tri[d].offset;
      out->st_in = reinterpret_cast<float*>(tb + bt.tm_st_in[d].offset);
      out->st_out = reinterpret_cast<float*>(tb + bt.tm_st_out[d].offset);
    }
    return true;
  }
  return false;
}

inline uint64_t mxfp8_tm_fwd_nosave_need(uint32_t L) noexcept {
  uint64_t pl_need = 0ULL;
  if (!mxfp8_tm_plane_offsets(L, nullptr, nullptr, nullptr, nullptr, &pl_need)) return 0ULL;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  return pl_need + align256(128ULL * T) + align256(8ULL * T);
}

inline bool fp8_sm120_tm_pair_plan_ok(
    const Tc2TapePlan& plan, const Tc2Dims& dims, uint64_t replay_base,
    bool fp8_active, bool tm_optin_req, bool db_atomic = true) noexcept {
  if (!fp8_active || !tm_optin_req) return false;
  const uint32_t L = dims.L;
  const bool use_mx = (plan.arch_id == TC2_ARCH_SM120A);
  if (use_mx ? (L < 64u || L > 2048u) : (L < 64u || L > 640u)) return false;
  if (is_sm90_family(plan.arch_id)) return false;
  const uint64_t packed_a = use_mx ? 0ULL : align256(tc2_trunk_fp8_v2_sm120a_tm_packed_bytes());
  const uint64_t bwd_ws = use_mx
      ? tc2_trunk_w17_mxfp8_sm120a_tm_bwd_v2_ws_bytes(static_cast<int>(L))
      : tc2_trunk_fp8_v2_sm120a_tm_bwd_ws_bytes(static_cast<int>(L));
  const uint64_t fwd_ws = use_mx
      ? tc2_trunk_w17_mxfp8_sm120a_tm_fwd_ws_bytes(static_cast<int>(L))
      : tc2_trunk_fp8_v2_sm120a_tm_fwd_ws_bytes(static_cast<int>(L));
  if (bwd_ws == 0ULL || fwd_ws == 0ULL || (!use_mx && packed_a == 0ULL)) return false;
  const uint64_t avail = (plan.peak_scratch_bytes > replay_base) ? (plan.peak_scratch_bytes - replay_base) : 0ULL;
  uint64_t pl_need = 0ULL;
  const bool pl_ok = use_mx
      ? mxfp8_tm_plane_offsets(L, nullptr, nullptr, nullptr, nullptr, &pl_need)
      : fp8_sm120_tm_plane_offsets(L, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &pl_need);
  if (!pl_ok) return false;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t fwd_nosave_need = pl_need + align256(128ULL * T) + align256(8ULL * T);
  const uint64_t tm_l = (dims.L + 15u) & ~15u;
  const uint64_t tm_T = static_cast<uint64_t>(tm_l) * tm_l;
  const uint64_t ta_l = (dims.L + 7u) & ~7u;
  const uint64_t ta_T = static_cast<uint64_t>(ta_l) * ta_l;
  const uint64_t t4_tm_ws = align256(tm_T * 256ULL) + align256(tm_T * 256ULL) + align256(tm_T * 512ULL);
  const uint64_t t4_ta_ws =
      align256(ta_T * 1024ULL) + 3ULL * align256(ta_T * 256ULL) +
      align256(ta_T * 16ULL) + align256(ta_T * 8ULL) +
      (db_atomic ? align256(ta_T * 16ULL)
                 : (align256(((ta_l + 3ULL) / 4ULL) * 4ULL * ta_T * 2ULL) + align256(ta_T * 8ULL)));
  const uint64_t canon_avail = std::min(avail, std::max(t4_tm_ws, t4_ta_ws));
  if (canon_avail < packed_a + std::max(bwd_ws, fwd_nosave_need)) return false;
  const uint64_t pl_cap = align256(tm_T * 512ULL);
  const uint64_t tri_cap = align256(tm_T * 256ULL);
  return pl_need <= pl_cap && align256(128ULL * T) <= tri_cap;
}
#endif

inline bool fp8_sm120_tm_block_ok(
    const Tc2TapePlan& plan, const Tc2BlockTapeDesc& bt, const Tc2Dims& dims,
    uint64_t replay_base, bool fp8_active, bool tm_optin_req) noexcept {
#if TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
  if (!fp8_sm120_tm_pair_plan_ok(plan, dims, replay_base, fp8_active, tm_optin_req, bt.db_atomic != 0u)) return false;
  const bool use_mx = (plan.arch_id == TC2_ARCH_SM120A);
  uint64_t pl_need = 0ULL;
  const bool pl_ok = use_mx
      ? mxfp8_tm_plane_offsets(dims.L, nullptr, nullptr, nullptr, nullptr, &pl_need)
      : fp8_sm120_tm_plane_offsets(dims.L, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &pl_need);
  if (!pl_ok) return false;
  const uint64_t T = static_cast<uint64_t>(dims.L) * static_cast<uint64_t>(dims.L);
  const uint64_t tri_need = 128ULL * T;
  const uint64_t st_need = 8ULL * T;
  if (block_has_tm_all(bt, false)) {
    for (int d = 0; d < 2; ++d) {
      if (use_mx) {
        if (!mxfp8_tm_resolve_tape_ptrs(dims.L, bt, d, nullptr, nullptr)) return false;
      } else if (bt.tm_planes[d].bytes < pl_need || bt.tm_tri[d].bytes < tri_need ||
                 bt.tm_st_in[d].bytes < st_need || bt.tm_st_out[d].bytes < st_need) {
        return false;
      }
    }
  }
  return true;
#else
  (void)plan; (void)bt; (void)dims; (void)replay_base; (void)fp8_active; (void)tm_optin_req;
  return false;
#endif
}

inline bool fp8_pt_ok(bool fp8_active, bool is_sm90, uint32_t arch_id) noexcept {
  if (!fp8_active) return false;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  (void)arch_id;
  return is_sm90;
#elif TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
  return !is_sm90 && (arch_id == TC2_ARCH_SM120A || arch_id == TC2_ARCH_SM89);
#else
  (void)is_sm90; (void)arch_id;
  return false;
#endif
}

inline Tc2Status fp8_run_pt_fwd(const Tc2PairTransFwdArgs* args, int f16_acc) noexcept {
  if (!args || !args->ctx || !args->weights || !args->ctx->weight_slab_base ||
      !args->dims || args->prev_ln_stats != nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  if (!fp8_device_supported(dev)) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status ws = ensure_fp8_warmed_once(dev, args->ctx->stream);
  if (ws != TC2_OK) return ws;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  (void)f16_acc;
  if (!args->ctx->scratch_ptr) return TC2_ERR_INVALID_ARG;
  const uint64_t packed_bytes = align256(tc2_trunk_fp8_v2_sm90a_pt_packed_bytes());
  if (packed_bytes == 0ULL || args->ctx->scratch_bytes < packed_bytes ||
      (reinterpret_cast<uintptr_t>(args->ctx->scratch_ptr) & 15ULL) != 0ULL) {
    return TC2_ERR_OOM;
  }
  void* fp8_w = args->ctx->scratch_ptr;
  const void* w_sub = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  Tc2Status st = tc2_trunk_fp8_v2_sm90a_pt_quant_weights(w_sub, fp8_w, args->ctx->stream);
  if (st != TC2_OK) return st;
  return tc2_trunk_fp8_v2_sm90a_pt_fwd_q(args, fp8_w);
#elif TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
  if (mxfp8_dev_ok(dev)) {
    if (f16_acc != 0) return TC2_ERR_INVALID_ARG;
    const void* pt_w = mxfp8_lookup_pt_w(args->weights->offset);
    if (!pt_w) {
      return stream_capturing(args->ctx->stream) ? TC2_ERR_CAPTURE_UNSAFE : TC2_ERR_INVALID_ARG;
    }
    const uint32_t L = args->dims->L;
    const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
    const bool save = (args->save_for_bwd != 0u) && (args->tape != nullptr);
    const bool skip_out = (args->reserved[0] == 1u) || (args->z_out.ptr == nullptr);
    uint32_t* relu_mask = nullptr;
    float* ln_stats = nullptr;
    if (save) {
      if (!args->ctx->tape_base || args->tape->pt_relu_1bit.bytes < T * 64ULL ||
          args->tape->ln_stats[4].bytes < T * 8ULL) {
        return TC2_ERR_INVALID_ARG;
      }
      auto* tb = static_cast<uint8_t*>(args->ctx->tape_base);
      relu_mask = reinterpret_cast<uint32_t*>(tb + args->tape->pt_relu_1bit.offset);
      ln_stats = reinterpret_cast<float*>(tb + args->tape->ln_stats[4].offset);
    }
    const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
    if (skip_out) {
      return tc2_trunk_w18_mxfp8_sm120a_pt_fwd_skip_out(
          args->z_in.ptr, pt_w, seq_mask, relu_mask, ln_stats,
          static_cast<int>(L), save ? 1 : 0, args->eps, args->ctx->stream);
    }
    return tc2_trunk_w17_mxfp8_sm120a_pt_fwd_cfg(
        args->z_in.ptr, args->z_out.ptr, pt_w, seq_mask, relu_mask, ln_stats,
        static_cast<int>(L), args->add_residual ? 1 : 0, save ? 1 : 0, save ? 1 : 0,
        args->eps, /*cfg=*/1, nullptr, args->ctx->stream);
  }
  if (!args->ctx->scratch_ptr) return TC2_ERR_INVALID_ARG;
  const uint64_t packed_bytes = align256(tc2_trunk_fp8_v2_sm120a_pt_packed_bytes());
  if (packed_bytes == 0ULL || args->ctx->scratch_bytes < packed_bytes ||
      (reinterpret_cast<uintptr_t>(args->ctx->scratch_ptr) & 15ULL) != 0ULL) {
    return TC2_ERR_OOM;
  }
  void* fp8_w = args->ctx->scratch_ptr;
  const void* w_sub = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  Tc2Status st = tc2_trunk_fp8_v2_sm120a_pt_quant_weights(w_sub, fp8_w, f16_acc, args->ctx->stream);
  if (st != TC2_OK) return st;
  return tc2_trunk_fp8_v2_sm120a_pt_fwd_q(args, fp8_w, f16_acc);
#else
  (void)f16_acc;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

inline Tc2Status fp8_run_pt_bwd(const Tc2PairTransBwdArgs* args, int f16_acc) noexcept {
  if (!args || !args->ctx || !args->weights || !args->ctx->weight_slab_base || !args->dims) {
    return TC2_ERR_INVALID_ARG;
  }
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  if (!fp8_device_supported(dev)) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status ws = ensure_fp8_warmed_once(dev, args->ctx->stream);
  if (ws != TC2_OK) return ws;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  (void)f16_acc;
  if (!args->ctx->scratch_ptr) return TC2_ERR_INVALID_ARG;
  const uint64_t packed_bytes = align256(tc2_trunk_fp8_v2_sm90a_pt_packed_bytes());
  if (packed_bytes == 0ULL || args->ctx->scratch_bytes < packed_bytes ||
      (reinterpret_cast<uintptr_t>(args->ctx->scratch_ptr) & 15ULL) != 0ULL) {
    return TC2_ERR_OOM;
  }
  void* fp8_w = args->ctx->scratch_ptr;
  const void* w_sub = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  Tc2Status st = tc2_trunk_fp8_v2_sm90a_pt_quant_weights(w_sub, fp8_w, args->ctx->stream);
  if (st != TC2_OK) return st;
  return tc2_trunk_fp8_v2_sm90a_pt_bwd_q(args, fp8_w);
#elif TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
  if (mxfp8_dev_ok(dev)) {
    if (f16_acc != 0) return TC2_ERR_INVALID_ARG;
    const void* pt_w = mxfp8_lookup_pt_w(args->weights->offset);
    if (!pt_w) {
      return stream_capturing(args->ctx->stream) ? TC2_ERR_CAPTURE_UNSAFE : TC2_ERR_INVALID_ARG;
    }
    const uint32_t L = args->dims->L;
    const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
    if (!args->tape || !args->ctx->tape_base ||
        args->tape->pt_relu_1bit.bytes < T * 64ULL || args->tape->ln_stats[4].bytes < T * 8ULL) {
      return TC2_ERR_INVALID_ARG;
    }
    const auto* tb = static_cast<const uint8_t*>(args->ctx->tape_base);
    const auto* relu_mask = reinterpret_cast<const uint32_t*>(tb + args->tape->pt_relu_1bit.offset);
    const auto* ln_stats = reinterpret_cast<const float*>(tb + args->tape->ln_stats[4].offset);
    const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
    return tc2_trunk_w17_mxfp8_sm120a_pt_bwd_cfg(
        args->z_in.ptr, args->dz_out.ptr, args->dz_in.ptr, pt_w,
        seq_mask, relu_mask, ln_stats, static_cast<int>(L),
        args->add_residual ? 1 : 0, args->cotangent.add_dz ? 1 : 0, nullptr, args->ctx->stream);
  }
  if (!args->ctx->scratch_ptr) return TC2_ERR_INVALID_ARG;
  const uint64_t packed_bytes = align256(tc2_trunk_fp8_v2_sm120a_pt_packed_bytes());
  if (packed_bytes == 0ULL || args->ctx->scratch_bytes < packed_bytes ||
      (reinterpret_cast<uintptr_t>(args->ctx->scratch_ptr) & 15ULL) != 0ULL) {
    return TC2_ERR_OOM;
  }
  void* fp8_w = args->ctx->scratch_ptr;
  const void* w_sub = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  Tc2Status st = tc2_trunk_fp8_v2_sm120a_pt_quant_weights(w_sub, fp8_w, f16_acc, args->ctx->stream);
  if (st != TC2_OK) return st;
  return tc2_trunk_fp8_v2_sm120a_pt_bwd_q(args, fp8_w, f16_acc);
#else
  (void)f16_acc;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

struct ResolvedW6Flags {
  bool fp8_active = false;
  bool use_fp8_pt = false;
  bool fp8_tm_req = false;
  bool fp8_tm_explicit_on = false;
  bool fp8_tm_bwd_off = false;
  int fp8_f16_acc = 1;
  int ta_tape_mode = 0;
  bool ta_inline_bt = false;
};

// W6B P0.4a: Gate FP8 PT/TM compute OFF for saved forward + backward unless explicitly overridden.
// Preserves AFM_FP8=1 on nosave forward (save_mode == false) and keeps HybB+ activation tape active.
inline bool fp8_bwd_unsafe_enabled() noexcept {
  return ariax_formers::afm_env_eq_1("AFM_FP8_BWD_UNSAFE", "TC2_TRUNK_FP8_BWD_UNSAFE");
}

inline void apply_fp8_bwd_guard(
    bool is_bwd_or_save, bool unsafe_override,
    bool* use_fp8_pt, bool* fp8_tm_req) noexcept {
  if (is_bwd_or_save && !unsafe_override) {
    if (use_fp8_pt != nullptr) *use_fp8_pt = false;
    if (fp8_tm_req != nullptr) *fp8_tm_req = false;
  }
}

inline ResolvedW6Flags resolve_w6_run_flags(
    uint32_t rf, int dev, bool is_sm90, uint32_t arch_id,
    uint32_t mode = TC2_MODE_FULL_EVO) noexcept {
  ResolvedW6Flags out{};
  const bool explicit_rf = ((rf & TC2_RUNFLAG_EXPLICIT) != 0u);
  const bool fp8_env_req = explicit_rf ? ((rf & TC2_RUNFLAG_FP8) != 0u) : fp8_optin_enabled();
  out.fp8_active = fp8_env_req && fp8_device_supported(dev);
  out.use_fp8_pt = fp8_pt_ok(out.fp8_active, is_sm90, arch_id);
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  const bool sm90_pt_req =
      explicit_rf ? ((rf & TC2_RUNFLAG_FP8_SM90_PT) != 0u) : ariax_formers::afm_env_eq_1("AFM_FP8_SM90_PT", "TC2_TRUNK_FP8_SM90_PT");
  out.use_fp8_pt = out.use_fp8_pt && sm90_pt_req;
#endif
#if TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
  if (out.fp8_active && mxfp8_dev_ok(dev)) {
    if (mode == TC2_MODE_FULL_EVO) {
      const bool tm_off =
          explicit_rf ? ((rf & TC2_RUNFLAG_FP8_TM_OFF) != 0u) : !env_flag_default_on("TC2_TRUNK_FP8_TM");
      out.fp8_tm_explicit_on = explicit_rf ? ((rf & TC2_RUNFLAG_FP8_TM) != 0u) : fp8_tm_optin_enabled();
      out.fp8_tm_bwd_off =
          explicit_rf ? ((rf & TC2_RUNFLAG_FP8_TM_BWD_OFF) != 0u) : !env_flag_default_on("TC2_TRUNK_FP8_TM_BWD");
      out.fp8_tm_req = !tm_off && !out.fp8_tm_bwd_off;
    } else {
      // Pair-only slabs do not prepare full-evo MXFP8 weight caches.
      out.use_fp8_pt = false;
      out.fp8_tm_req = false;
    }
  } else if (out.fp8_active) {
    // Non-MXFP8 sm_89 legacy E4M3 PT is slower than V16 BF16 PT (+5..43 ms tax) and lowers gcos;
    // require explicit opt-in via TC2_TRUNK_FP8_SM90_PT=1 (matching sm_90a) so BC2_CUDA_FP8=1
    // on sm_89 activates HybB+ tape cleanly with zero regression on BF16 lengths.
    const bool legacy_pt_req =
        explicit_rf ? ((rf & TC2_RUNFLAG_FP8_SM90_PT) != 0u) : ariax_formers::afm_env_eq_1("AFM_FP8_SM90_PT", "TC2_TRUNK_FP8_SM90_PT");
    out.use_fp8_pt = out.use_fp8_pt && legacy_pt_req;
    const bool tm_req = explicit_rf ? ((rf & TC2_RUNFLAG_FP8_TM) != 0u) : fp8_tm_optin_enabled();
    out.fp8_tm_req = tm_req;
  }
  out.fp8_f16_acc = explicit_rf ? (((rf & TC2_RUNFLAG_FP8_F16_ACC) != 0u) ? 1 : 0) : fp8_f16_acc_optin();
#else
  (void)mode;
#endif
#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  if (explicit_rf) {
    const uint32_t tm_bits = (rf & TC2_RUNFLAG_TA_TM_MASK) >> TC2_RUNFLAG_TA_TM_SHIFT;
    out.ta_tape_mode = (tm_bits <= 2u) ? static_cast<int>(tm_bits) : 1;
    out.ta_inline_bt = ((rf & TC2_RUNFLAG_TA_INLINE_BT) != 0u);
  } else {
    out.ta_tape_mode = sm120_ta_tape_mode_env();
    out.ta_inline_bt = sm120_ta_inline_bt_env();
  }
#endif
  return out;
}

inline Tc2Status fp8_run_pt_fwd_or_fallback(
    const Tc2ArchOps* ops, bool use_fp8_pt, const Tc2PairTransFwdArgs* args, int f16_acc) noexcept {
  return use_fp8_pt ? fp8_run_pt_fwd(args, f16_acc) : ops->pair_trans_fwd(args);
}

inline Tc2Status fp8_run_pt_bwd_or_fallback(
    const Tc2ArchOps* ops, bool use_fp8_pt, const Tc2PairTransBwdArgs* args, int f16_acc) noexcept {
  return use_fp8_pt ? fp8_run_pt_bwd(args, f16_acc) : ops->pair_trans_bwd(args);
}

inline Tc2Status fp8_run_sm120_tm_fwd(const Tc2TriMulFwdArgs* args, int f16_acc) noexcept {
#if TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
  if (!args || !args->ctx || !args->dims || !args->weights || !args->ctx->weight_slab_base) {
    return TC2_ERR_INVALID_ARG;
  }
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  if (!fp8_device_supported(dev)) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status ws = ensure_fp8_warmed_once(dev, args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = args->dims->L;
  const int d = args->outgoing ? 0 : 1;
  const bool save = (args->save_for_bwd != 0u);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t tri_b = 128ULL * T;
  const uint64_t st_b = 8ULL * T;
  if (mxfp8_dev_ok(dev)) {
    if (f16_acc != 0) return TC2_ERR_INVALID_ARG;
    const void* tm_w = mxfp8_lookup_tm_w(args->weights->offset, args->outgoing != 0);
    if (!tm_w) {
      return stream_capturing(args->ctx->stream) ? TC2_ERR_CAPTURE_UNSAFE : TC2_ERR_INVALID_ARG;
    }
    uint64_t off_bq = 0, off_sa = 0, off_sb = 0, off_stri = 0, pl_need = 0;
    if (!mxfp8_tm_plane_offsets(L, &off_bq, &off_sa, &off_sb, &off_stri, &pl_need)) {
      return TC2_ERR_INVALID_ARG;
    }
    uint8_t *a_q = nullptr, *b_q = nullptr, *s_a = nullptr, *s_b = nullptr, *tri_q = nullptr, *s_tri = nullptr;
    float *st_in = nullptr, *st_out = nullptr;
    if (save) {
      if (!args->tape || !args->ctx->tape_base) return TC2_ERR_INVALID_ARG;
      auto* tb = static_cast<uint8_t*>(args->ctx->tape_base);
      MxFp8TmTapePtrs tp{};
      if (!mxfp8_tm_resolve_tape_ptrs(L, *args->tape, d, tb, &tp)) return TC2_ERR_INVALID_ARG;
      a_q = tp.a_q;
      b_q = tp.b_q;
      s_a = tp.s_a;
      s_b = tp.s_b;
      s_tri = tp.s_tri;
      tri_q = tp.tri_q;
      st_in = tp.st_in;
      st_out = tp.st_out;
    } else {
      const uint64_t need = pl_need + align256(tri_b) + align256(st_b);
      if (!args->ctx->scratch_ptr || args->ctx->scratch_bytes < need) return TC2_ERR_OOM;
      uint8_t* sc = static_cast<uint8_t*>(args->ctx->scratch_ptr);
      a_q = sc;
      b_q = sc + off_bq;
      s_a = sc + off_sa;
      s_b = sc + off_sb;
      s_tri = sc + off_stri;
      tri_q = sc + pl_need;
      st_in = reinterpret_cast<float*>(sc + pl_need + align256(tri_b));
      st_out = nullptr;
    }
    const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
    return tc2_trunk_w17_mxfp8_sm120a_tm_fwd_sat(
        args->z_in.ptr, args->z_out.ptr, tm_w,
        seq_mask, args->keep_u8, args->keep_rate_ptr,
        a_q, b_q, s_a, s_b, tri_q, s_tri, st_in, st_out,
        static_cast<int>(L), args->outgoing ? 1 : 0, args->add_residual ? 1 : 0,
        args->eps_in, args->eps_out, /*stage_mask=*/7, nullptr, args->ctx->stream);
  }
  if (!args->ctx->scratch_ptr) return TC2_ERR_INVALID_ARG;
  const uint64_t packed_a = align256(tc2_trunk_fp8_v2_sm120a_tm_packed_bytes());
  if (packed_a == 0ULL || args->ctx->scratch_bytes < packed_a) return TC2_ERR_OOM;
  void* fp8_w = args->ctx->scratch_ptr;
  uint8_t* sc = static_cast<uint8_t*>(args->ctx->scratch_ptr) + packed_a;
  const uint64_t sc_cap = args->ctx->scratch_bytes - packed_a;

  uint64_t off_b = 0, off_sa_st = 0, off_sb_st = 0, off_sa = 0, off_sb = 0, off_s_tri = 0, pl_need = 0;
  if (!fp8_sm120_tm_plane_offsets(L, &off_b, &off_sa_st, &off_sb_st, &off_sa, &off_sb, &off_s_tri, &pl_need)) {
    return TC2_ERR_INVALID_ARG;
  }

  uint8_t* a_q = nullptr;
  uint8_t* b_q = nullptr;
  float *s_a_st = nullptr, *s_b_st = nullptr, *s_a = nullptr, *s_b = nullptr, *s_tri = nullptr;
  uint8_t* tri_q = nullptr;
  float *st_in = nullptr, *st_out = nullptr;
  if (save) {
    if (!args->tape || !args->ctx->tape_base) return TC2_ERR_INVALID_ARG;
    auto* tb = static_cast<uint8_t*>(args->ctx->tape_base);
    if (args->tape->tm_planes[d].bytes < pl_need || args->tape->tm_tri[d].bytes < tri_b ||
        args->tape->tm_st_in[d].bytes < st_b || args->tape->tm_st_out[d].bytes < st_b) {
      return TC2_ERR_INVALID_ARG;
    }
    uint8_t* pl_base = tb + args->tape->tm_planes[d].offset;
    a_q = pl_base;
    b_q = pl_base + off_b;
    s_a_st = reinterpret_cast<float*>(pl_base + off_sa_st);
    s_b_st = reinterpret_cast<float*>(pl_base + off_sb_st);
    s_a = reinterpret_cast<float*>(pl_base + off_sa);
    s_b = reinterpret_cast<float*>(pl_base + off_sb);
    s_tri = reinterpret_cast<float*>(pl_base + off_s_tri);
    tri_q = tb + args->tape->tm_tri[d].offset;
    st_in = reinterpret_cast<float*>(tb + args->tape->tm_st_in[d].offset);
    st_out = reinterpret_cast<float*>(tb + args->tape->tm_st_out[d].offset);
  } else {
    const uint64_t need = pl_need + align256(tri_b) + align256(st_b);
    if (sc_cap < need) return TC2_ERR_OOM;
    a_q = sc;
    b_q = sc + off_b;
    s_a_st = reinterpret_cast<float*>(sc + off_sa_st);
    s_b_st = reinterpret_cast<float*>(sc + off_sb_st);
    s_a = reinterpret_cast<float*>(sc + off_sa);
    s_b = reinterpret_cast<float*>(sc + off_sb);
    s_tri = reinterpret_cast<float*>(sc + off_s_tri);
    tri_q = sc + pl_need;
    st_in = reinterpret_cast<float*>(sc + pl_need + align256(tri_b));
    st_out = nullptr;
  }
  const void* w_sub = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  Tc2Status st = tc2_trunk_fp8_v2_sm120a_tm_quant_weights(w_sub, fp8_w, f16_acc, args->ctx->stream);
  if (st != TC2_OK) return st;
  const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
  return tc2_trunk_fp8_v2_sm120a_tm_fwd_q(
      args->z_in.ptr, args->z_out.ptr, w_sub, fp8_w,
      seq_mask, args->keep_u8, args->keep_rate_ptr,
      a_q, b_q, s_a_st, s_b_st, s_a, s_b,
      tri_q, s_tri, st_in, st_out, nullptr, nullptr,
      static_cast<int>(L), args->outgoing ? 1 : 0, args->add_residual ? 1 : 0,
      args->eps_in, args->eps_out, f16_acc, /*use_1ch_ctr=*/1, /*stage_mask=*/7, args->ctx->stream);
#else
  (void)args; (void)f16_acc;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

inline Tc2Status fp8_run_sm120_tm_bwd(const Tc2TriMulBwdArgs* args, int f16_acc) noexcept {
#if TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape ||
      !args->ctx->weight_slab_base || !args->ctx->tape_base || !args->ctx->scratch_ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  if (!fp8_device_supported(dev)) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status ws = ensure_fp8_warmed_once(dev, args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = args->dims->L;
  const int d = args->outgoing ? 0 : 1;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t tri_b = 128ULL * T;
  const uint64_t st_b = 8ULL * T;
  const auto* tb = static_cast<const uint8_t*>(args->ctx->tape_base);
  const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
  if (mxfp8_dev_ok(dev)) {
    if (f16_acc != 0) return TC2_ERR_INVALID_ARG;
    const void* tm_w = mxfp8_lookup_tm_w(args->weights->offset, args->outgoing != 0);
    if (!tm_w) {
      return stream_capturing(args->ctx->stream) ? TC2_ERR_CAPTURE_UNSAFE : TC2_ERR_INVALID_ARG;
    }
    MxFp8TmTapePtrs tp{};
    if (!mxfp8_tm_resolve_tape_ptrs(L, *args->tape, d, const_cast<uint8_t*>(tb), &tp)) {
      return TC2_ERR_INVALID_ARG;
    }
    const uint64_t bwd_v2_ws = tc2_trunk_w17_mxfp8_sm120a_tm_bwd_v2_ws_bytes(static_cast<int>(L));
    if (bwd_v2_ws == 0ULL || args->ctx->scratch_bytes < bwd_v2_ws) return TC2_ERR_OOM;
    const uint64_t Lu = static_cast<uint64_t>(L);
    const uint64_t Lp64 = (Lu + 63ULL) & ~63ULL;
    const uint64_t n_k32 = Lp64 >> 5;
    const uint64_t n_n32 = (Lu + 31ULL) >> 5;
    uint8_t* sc = static_cast<uint8_t*>(args->ctx->scratch_ptr);
    uint64_t cur = 0ULL;
    uint8_t* dt_q = sc + cur; cur += align256(128ULL * Lu * Lp64);
    uint8_t* s_dt = sc + cur; cur += align256(128ULL * Lu * n_k32);
    uint8_t* dxn_g = sc + cur; cur += align256(T * 128ULL * 2ULL);
    uint8_t* dA_q = sc + cur; cur += align256(128ULL * T);
    uint8_t* dB_q = sc + cur; cur += align256(128ULL * T);
    uint8_t* s_dA = sc + cur; cur += align256(Lu * n_n32 * 128ULL);
    uint8_t* s_dB = sc + cur; cur += align256(Lu * n_n32 * 128ULL);
    uint8_t* a_t_q = sc + cur; cur += align256(128ULL * Lp64 * Lp64);
    uint8_t* b_t_q = sc + cur; cur += align256(128ULL * Lp64 * Lp64);
    uint8_t* dt_t_q = sc + cur; cur += align256(128ULL * Lp64 * Lp64);
    uint8_t* s_at = sc + cur; cur += align256(128ULL * Lp64 * n_k32);
    uint8_t* s_bt = sc + cur; cur += align256(128ULL * Lp64 * n_k32);
    uint8_t* s_dt_t = sc + cur; cur += align256(128ULL * Lp64 * n_k32);
    if (cur > args->ctx->scratch_bytes) return TC2_ERR_OOM;
    return tc2_trunk_w17_mxfp8_sm120a_tm_bwd_v2(
        args->dz_out.ptr, args->z_in.ptr, args->dz_in.ptr, tm_w,
        seq_mask, args->keep_u8, args->keep_rate_ptr,
        tp.a_q, tp.b_q, tp.s_a, tp.s_b,
        tp.tri_q, tp.s_tri,
        tp.st_in, tp.st_out,
        dt_q, s_dt, dxn_g,
        a_t_q, s_at, b_t_q, s_bt, dt_t_q, s_dt_t,
        dA_q, s_dA, dB_q, s_dB,
        static_cast<int>(L), args->outgoing ? 1 : 0, args->add_residual ? 1 : 0,
        args->cotangent.add_dz ? 1 : 0, /*stage_mask=*/15, nullptr, args->ctx->stream);
  }
  const uint64_t packed_a = align256(tc2_trunk_fp8_v2_sm120a_tm_packed_bytes());
  const uint64_t bwd_ws = tc2_trunk_fp8_v2_sm120a_tm_bwd_ws_bytes(static_cast<int>(L));
  if (packed_a == 0ULL || bwd_ws == 0ULL || args->ctx->scratch_bytes < packed_a + bwd_ws) {
    return TC2_ERR_OOM;
  }
  void* fp8_w = args->ctx->scratch_ptr;
  void* ws_ptr = static_cast<uint8_t*>(args->ctx->scratch_ptr) + packed_a;

  uint64_t off_b = 0, off_sa_st = 0, off_sb_st = 0, off_sa = 0, off_sb = 0, off_s_tri = 0, pl_need = 0;
  if (!fp8_sm120_tm_plane_offsets(L, &off_b, &off_sa_st, &off_sb_st, &off_sa, &off_sb, &off_s_tri, &pl_need)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->tape->tm_planes[d].bytes < pl_need || args->tape->tm_tri[d].bytes < tri_b ||
      args->tape->tm_st_in[d].bytes < st_b || args->tape->tm_st_out[d].bytes < st_b) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* pl_base = tb + args->tape->tm_planes[d].offset;
  const void* w_sub = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  Tc2Status st = tc2_trunk_fp8_v2_sm120a_tm_quant_weights(w_sub, fp8_w, f16_acc, args->ctx->stream);
  if (st != TC2_OK) return st;
  return tc2_trunk_fp8_v2_sm120a_tm_bwd_q(
      args->z_in.ptr, args->dz_out.ptr, args->dz_in.ptr, w_sub, fp8_w,
      seq_mask, args->keep_u8, args->keep_rate_ptr,
      pl_base, pl_base + off_b,
      reinterpret_cast<const float*>(pl_base + off_sa_st),
      reinterpret_cast<const float*>(pl_base + off_sb_st),
      reinterpret_cast<const float*>(pl_base + off_sa),
      reinterpret_cast<const float*>(pl_base + off_sb),
      tb + args->tape->tm_tri[d].offset,
      reinterpret_cast<const float*>(pl_base + off_s_tri),
      reinterpret_cast<const float*>(tb + args->tape->tm_st_in[d].offset),
      reinterpret_cast<const float*>(tb + args->tape->tm_st_out[d].offset),
      nullptr, nullptr,
      ws_ptr, bwd_ws,
      static_cast<int>(L), args->outgoing ? 1 : 0, args->add_residual ? 1 : 0,
      args->cotangent.add_dz ? 1 : 0, f16_acc, /*stage_mask=*/7, args->ctx->stream);
#else
  (void)args; (void)f16_acc;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

inline bool w5_bias_seam_enabled() noexcept {
  // Default OFF: inside the 2-stream forked Evoformer DAG, producer BiasOutOpt
  // regressed end-to-end step time on both PRO 6000 sm_120a (+2.1..4.0 ms) and
  // H100 sm_90a (+5.7..6.1 ms) due to producer overhead + concurrent MR contention.
  // Opt in via TC2_W5_BIAS_SEAM=1 for future producer-kernel tuning.
  static const bool en = []() {
    const char* v = std::getenv("TC2_W5_BIAS_SEAM");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  return en;
}

struct W5BiasSeamPlan {
  bool active = false;
  void* b0 = nullptr;
  void* b1 = nullptr;
  Tc2ExecContext inner_ctx{};
};

inline bool w5_can_use_bias_seam(
    const Tc2ArchOps* ops, bool is_sm90, uint32_t L, const Tc2BlockTapeDesc& bt) noexcept {
  if (!w5_bias_seam_enabled()) return false;
  if (bt.tape_fmt_mask != 0u) return false;
  if (L < 128u || L > 256u || (L & 7u) != 0u) return false;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  if (!is_sm90 || (!v7_sm90_tm_legacy_enabled() && (sm90_tm_c4_enabled() || L >= 208u)) || L == 248u) return false;
  (void)bt;
  return ops->trimul_fwd == &tc2_w5_sm90a_trimul_fwd &&
         ops->triattn_fwd == &tc2_w5_sm90a_triattn_fwd;
#else
  if (is_sm90 || bt.ta_y_cols != 512u) return false;
  return ops->trimul_fwd == &tc2_w5_sm120a_trimul_fwd &&
         ops->triattn_fwd == &tc2_w5_sm120a_triattn_fwd;
#endif
}

inline W5BiasSeamPlan w5_prepare_bias_seam(
    const Tc2ArchOps* ops, const Tc2ExecContext& sa_ctx, const Tc2BlockTapeDesc& bt,
    bool is_sm90, uint32_t L, bool save_tm, bool save_ta, uint8_t* tape_u8) noexcept {
  W5BiasSeamPlan sp{};
  sp.inner_ctx = sa_ctx;
  if (!w5_can_use_bias_seam(ops, is_sm90, L, bt)) return sp;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t bias_aligned = align256(T * 4ULL * 2ULL);
  if (save_ta) {
    if (bt.ta_bias[0].bytes < T * 8ULL || bt.ta_bias[1].bytes < T * 8ULL || !tape_u8) return sp;
    sp.b0 = tape_u8 + bt.ta_bias[0].offset;
    sp.b1 = tape_u8 + bt.ta_bias[1].offset;
    sp.active = true;
    return sp;
  }
  const uint64_t pair_a = align256(T * 128ULL * 2ULL);
  uint64_t sub_min = 0;
  if (is_sm90) {
    const uint64_t def_pad = (L <= 208u) ? ((L + 15u) & ~15u) : ((L + 63u) & ~63u);
    const uint64_t ls_pad = static_cast<uint64_t>((save_tm && bt.tm_l_pad >= L) ? bt.tm_l_pad : def_pad);
    const uint64_t t_pad = static_cast<uint64_t>(L) * ls_pad;
    const uint64_t tm_min = save_tm ? 0ULL : (align256(t_pad * 256ULL * 2ULL) + align256(t_pad * 128ULL * 2ULL));
    const uint64_t ta_min = 5ULL * pair_a + 1024ULL;
    sub_min = std::max(tm_min, ta_min);
  } else {
    const uint64_t lp = static_cast<uint64_t>((bt.tm_l_pad >= L) ? bt.tm_l_pad : ((L + 15u) & ~15u));
    const uint64_t tp = lp * lp;
    const uint64_t tm_min = save_tm ? 0ULL : (align256(tp * 256ULL * 2ULL) + align256(tp * 128ULL * 2ULL) + align256(T * 8ULL));
    const uint64_t n_ta_pair = ((L % 64u) == 0u && L <= 192u) ? 5ULL : 4ULL;
    const uint64_t ta_min = n_ta_pair * pair_a;
    sub_min = std::max(tm_min, ta_min);
  }
  const uint64_t two_b = 2ULL * bias_aligned;
  if (sa_ctx.scratch_bytes < sub_min + two_b || !sa_ctx.scratch_ptr) return sp;
  const uint64_t base_end = (sa_ctx.scratch_bytes - two_b) & ~(uint64_t(TC2_CACHE_ALIGN) - 1ULL);
  if (base_end < sub_min) return sp;
  sp.b0 = static_cast<uint8_t*>(sa_ctx.scratch_ptr) + base_end;
  sp.b1 = static_cast<uint8_t*>(sa_ctx.scratch_ptr) + base_end + bias_aligned;
  sp.inner_ctx.scratch_bytes = base_end;
  sp.active = true;
  return sp;
}

inline Tc2Status w5_run_tm_in_bias(
    const W5BiasSeamPlan& sp, const Tc2Dims& dims, const Tc2MaskViews& masks,
    const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt, const Tc2TrunkRunParams& rp,
    const void* z2, void* z3, const float* tm_seam,
    const uint8_t* keep1, const float* pair_kr, bool save_tm) {
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  (void)tm_seam;
  const int L = static_cast<int>(dims.L);
  const int Ls = save_tm ? static_cast<int>(bt.tm_l_pad)
                         : ((L <= 208) ? ((L + 15) & ~15) : ((L + 63) & ~63));
  const auto* slab = static_cast<const uint8_t*>(sp.inner_ctx.weight_slab_base);
  const auto* wp = slab + bw.trimul_in.offset;
  const auto* ta0_wp = slab + bw.triattn_start.offset;
  const auto* tape_u8 = static_cast<const uint8_t*>(sp.inner_ctx.tape_base);
  void* planes = nullptr;
  void* tri = nullptr;
  void* xn = nullptr;
  if (save_tm) {
    planes = const_cast<uint8_t*>(tape_u8 + bt.tm_planes[1].offset);
    tri = const_cast<uint8_t*>(tape_u8 + bt.tm_tri[1].offset);
    xn = const_cast<uint8_t*>(tape_u8 + bt.tm_ps[1].offset);
  } else {
    W5Bump bump{static_cast<uint8_t*>(sp.inner_ctx.scratch_ptr), sp.inner_ctx.scratch_bytes, 0};
    const uint64_t t_pad = static_cast<uint64_t>(L) * static_cast<uint64_t>(Ls);
    planes = bump.take<uint16_t>(t_pad * 256ULL);
    tri = bump.take<uint16_t>(t_pad * 128ULL);
    if (!planes || !tri) return TC2_ERR_OOM;
  }
  const int rc = tc2_w4_2b_h100_tm_fwd(
      L, Ls, rp.eps_tm_in, rp.eps_tm_out, 0, 1, save_tm ? 1 : 0,
      z2, masks.seq_mask_u8,
      wp + TriMulSm90Layout::kW1, wp + TriMulSm90Layout::kWt5,
      wp + TriMulSm90Layout::kWo, wp + TriMulSm90Layout::kWgo,
      reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBgBias),
      reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBpBias),
      reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBoBias),
      reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBgoBias),
      reinterpret_cast<const float*>(wp + TriMulSm90Layout::kGi),
      reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBi),
      reinterpret_cast<const float*>(wp + TriMulSm90Layout::kGo),
      reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBoLn),
      keep1, pair_kr, planes, tri, xn, z3,
      ta0_wp + TriAttnSm90Layout::kWb16,
      reinterpret_cast<const float*>(ta0_wp + TriAttnSm90Layout::kGamma),
      reinterpret_cast<const float*>(ta0_wp + TriAttnSm90Layout::kBeta),
      rp.eps_ta, 5.656854249492381f, -INFINITY, sp.b0,
      /*force_fallback=*/0, /*stage_mask=*/7, sp.inner_ctx.stream);
  return static_cast<Tc2Status>(rc);
#else
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(sp.inner_ctx.device_ordinal), sp.inner_ctx.stream);
  if (ws != TC2_OK) return ws;
  const Tc2Status bs = ensure_w4_blas_warmed_once(
      static_cast<int>(sp.inner_ctx.device_ordinal), sp.inner_ctx.cublas_ws_ptr,
      sp.inner_ctx.cublas_ws_bytes, sp.inner_ctx.stream);
  if (bs != TC2_OK) return bs;
  Tc2TriMulFwdArgs a{};
  a.ctx = &sp.inner_ctx; a.dims = &dims; a.masks = &masks;
  a.weights = &bw.trimul_in; a.tape = &bt;
  a.z_in = make_const_pair_view(z2, dims.L, dims.C_z);
  a.z_out = make_pair_view(z3, dims.L, dims.C_z);
  a.prev_ln_stats = tm_seam;
  a.keep_u8 = keep1; a.keep_rate_ptr = pair_kr;
  a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
  a.outgoing = 0; a.add_residual = 1; a.save_for_bwd = save_tm ? 1 : 0;
  const auto* ta0_wp = static_cast<const uint8_t*>(sp.inner_ctx.weight_slab_base) + bw.triattn_start.offset;
  const int rc = tc2_w4_2b_bw_fwd_bias_cabi(
      &a,
      ta0_wp + TriAttnSm80Layout::kWb,
      reinterpret_cast<const float*>(ta0_wp + TriAttnSm80Layout::kGamma),
      reinterpret_cast<const float*>(ta0_wp + TriAttnSm80Layout::kBeta),
      rp.eps_ta, 1.0f, -1e9f, sp.b0, /*force_cfg=*/-1, /*stage_mask=*/7);
  return static_cast<Tc2Status>(rc);
#endif
}

inline Tc2Status w5_run_ta_bias(
    const W5BiasSeamPlan& sp, int ending, const Tc2Dims& dims, const Tc2MaskViews& masks,
    const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt, const Tc2TrunkRunParams& rp,
    const void* z_in, void* z_out, const uint8_t* keep, const float* pair_kr, bool save_ta,
    int req_ta_tape_mode = -1, int req_ta_inline_bt = -1) {
  const uint32_t L = dims.L;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const auto* slab = static_cast<const uint8_t*>(sp.inner_ctx.weight_slab_base);
  const auto* wp = slab + (ending ? bw.triattn_end.offset : bw.triattn_start.offset);
  const auto* next_wp = ending ? nullptr : (slab + bw.triattn_end.offset);
  auto* tb = static_cast<uint8_t*>(sp.inner_ctx.tape_base);
  const void* bias_in = ending ? sp.b1 : sp.b0;
  void* bias_out = ending ? nullptr : sp.b1;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  const int save_mode = save_ta ? 2 : 0;
  (void)req_ta_tape_mode; (void)req_ta_inline_bt;
  void *q = nullptr, *k = nullptr, *v = nullptr, *g = nullptr, *o = nullptr;
  float* lse = nullptr;
  W5Bump bump{static_cast<uint8_t*>(sp.inner_ctx.scratch_ptr), sp.inner_ctx.scratch_bytes, 0};
  if (save_ta) {
    auto* qkvg = tb + bt.ta_qkvg[ending].offset;
    const uint64_t p_b = T * 128ULL * 2ULL;
    q = qkvg; k = qkvg + p_b; v = qkvg + 2ULL * p_b; g = qkvg + 3ULL * p_b;
    o = tb + bt.ta_o[ending].offset;
    lse = reinterpret_cast<float*>(tb + bt.ta_lse[ending].offset);
  } else {
    q = bump.take<uint16_t>(T * 128ULL);
    k = bump.take<uint16_t>(T * 128ULL);
    v = bump.take<uint16_t>(T * 128ULL);
    g = bump.take<uint16_t>(T * 128ULL);
    o = bump.take<uint16_t>(T * 128ULL);
    if (!q || !k || !v || !g || !o) return TC2_ERR_OOM;
  }
  int* flags_ws = bump.take<int>(2ULL);
  int* any_live_ws = bump.take<int>(1ULL);
  if (!flags_ws || !any_live_ws) return TC2_ERR_OOM;
  if (sm90_ta_w8_enabled() && L >= 128u && L <= 256u && (L & 7u) == 0u &&
      (L != 208u || sm90_ta_w8_208_enabled())) {
    const int dev = static_cast<int>(sp.inner_ctx.device_ordinal);
    ensure_w8_qtail_stream_registered(dev, sp.inner_ctx.stream);
    const int rc = tc2_w8_ta_fwd(
        static_cast<int>(L), rp.eps_ta, ending, 1, save_ta ? 1 : 0,
        z_in, masks.seq_mask_u8,
        wp + TriAttnSm90Layout::kW4, wp + TriAttnSm90Layout::kWb16,
        reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kGbF32),
        reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kBoF32),
        wp + TriAttnSm90Layout::kWo,
        reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kGamma),
        reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kBeta),
        keep, pair_kr, bias_in, static_cast<int>(L), bias_out,
        next_wp ? reinterpret_cast<const float*>(next_wp + TriAttnSm90Layout::kGamma) : nullptr,
        next_wp ? reinterpret_cast<const float*>(next_wp + TriAttnSm90Layout::kBeta) : nullptr,
        next_wp ? (next_wp + TriAttnSm90Layout::kWb16) : nullptr,
        rp.eps_ta, ending ? 0 : 1,
        q, k, v, g, /*sbias_buf=*/nullptr, o, lse,
        any_live_ws, z_out, sp.inner_ctx.stream);
    if (rc == 0) return TC2_OK;
    return (rc == 1) ? TC2_ERR_INVALID_ARG : TC2_ERR_CUDA;
  }
  const int rc = tc2_w41a_ta_fwd(
      static_cast<int>(L), rp.eps_ta, ending, 1, save_mode, /*fwd_mode=*/2,
      z_in, masks.seq_mask_u8,
      wp + TriAttnSm90Layout::kW4, wp + TriAttnSm90Layout::kWb16,
      reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kWbF32),
      reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kGbF32),
      reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kBoF32),
      wp + TriAttnSm90Layout::kWo,
      reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kGamma),
      reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kBeta),
      keep, pair_kr, bias_in, bias_out,
      next_wp ? reinterpret_cast<const float*>(next_wp + TriAttnSm90Layout::kGamma) : nullptr,
      next_wp ? reinterpret_cast<const float*>(next_wp + TriAttnSm90Layout::kBeta) : nullptr,
      next_wp ? (next_wp + TriAttnSm90Layout::kWb16) : nullptr,
      rp.eps_ta, ending ? 0 : 1,
      q, k, v, g, /*sbias_buf=*/nullptr, o, lse,
      flags_ws, any_live_ws, z_out, sp.inner_ctx.stream);
  return static_cast<Tc2Status>(rc);
#else
  void *q = nullptr, *k = nullptr, *v = nullptr, *g = nullptr, *o = nullptr, *bias_t = nullptr;
  float *lse = nullptr, *stats = nullptr;
  int eff_tape_mode = 0;
  if (save_ta) {
    const uint64_t kv_step = align256(T * 128ULL * 2ULL);
    const uint64_t b_bytes = 4ULL * T * 2ULL;
    const int req_tm = (req_ta_tape_mode >= 0) ? req_ta_tape_mode : sm120_ta_tape_mode_env();
    if (L <= 256u && req_tm > 0 && bt.ta_qkvg[ending].bytes >= 4ULL * kv_step) {
      eff_tape_mode = req_tm;
    }
    k = tb + bt.ta_qkvg[ending].offset;
    v = tb + bt.ta_qkvg[ending].offset + kv_step;
    if (eff_tape_mode > 0) {
      q = tb + bt.ta_qkvg[ending].offset + 2ULL * kv_step;
      g = tb + bt.ta_qkvg[ending].offset + 3ULL * kv_step;
    }
    const bool req_bt = (req_ta_inline_bt >= 0) ? (req_ta_inline_bt != 0) : sm120_ta_inline_bt_env();
    if (L <= 256u && req_bt &&
        ((bt.save_mask & TC2_SAVE_LN_STATS) != 0u) &&
        bt.ln_stats[2 + ending].bytes >= b_bytes) {
      bias_t = tb + bt.ln_stats[2 + ending].offset;
    }
    o = tb + bt.ta_o[ending].offset;
    lse = reinterpret_cast<float*>(tb + bt.ta_lse[ending].offset);
    stats = reinterpret_cast<float*>(tb + bt.ta_st_in[ending].offset);
  }
  const int rc = tc2_sm120a_triattn_onchip_fwd_cabi(
      z_in, masks.seq_mask_u8,
      wp + TriAttnSm80Layout::kWpF1,
      reinterpret_cast<const float*>(wp + TriAttnSm80Layout::kBvecF1),
      wp + TriAttnSm80Layout::kWo,
      wp + TriAttnSm80Layout::kBoBf16,
      bias_in, z_out, stats,
      q, k, v, g, nullptr, bias_t, o, lse,
      bias_out,
      next_wp ? reinterpret_cast<const float*>(next_wp + TriAttnSm80Layout::kGamma) : nullptr,
      next_wp ? reinterpret_cast<const float*>(next_wp + TriAttnSm80Layout::kBeta) : nullptr,
      next_wp ? (next_wp + TriAttnSm80Layout::kWb) : nullptr,
      rp.eps_ta, ending ? 0 : 1,
      keep, pair_kr,
      sp.inner_ctx.scratch_ptr, static_cast<size_t>(sp.inner_ctx.scratch_bytes),
      static_cast<int>(L), ending, rp.eps_ta, save_ta ? 1 : 0, 1,
      /*fwd_mode=*/0, eff_tape_mode, sp.inner_ctx.stream);
  return map_w4_cuda_err(rc);
#endif
}

#if (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
// W9B-H4-SEAMS: Frozen env toggles (default ON, =0 clean A/B fallback).
inline bool sm90_s1_enabled() noexcept {
  static const bool on = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM90_S1");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}
inline bool sm90_s1_bwd_enabled() noexcept {
  static const bool on = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM90_S1_BWD");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}
inline bool w9b_sm90_tm_c4_env_on() noexcept {
  static const bool on = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM90_TM_C4");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}
inline bool w9b_sm90_tm_c4_longl_env_on() noexcept {
  static const bool on = []() noexcept {
    const char* e = std::getenv("TC2_TRUNK_SM90_TM_C4_LONGL");
    return (e && e[0] == '1' && e[1] == '\0');
  }();
  return on;
}
inline bool w9b_sm90_c4_active_for(uint32_t L) noexcept {
  if (v7_sm90_tm_legacy_enabled() || !w9b_sm90_tm_c4_env_on()) return false;
  // Guard: cap C4 at 512 until L=617 48-block parity passes.
  const uint32_t max_l = w9b_sm90_tm_c4_longl_env_on() ? 512u : 256u;
  return L >= 128u && L <= max_l;
}
inline uint32_t sm90_round_up_8(uint32_t x) noexcept { return (x + 7u) & ~7u; }

// Single shared producer/consumer provenance predicate for rec0, rec1, replay, and bwd.
inline bool w9b_sm90_s1_active(
    const Tc2ArchOps* ops, const Tc2ExecContext& ctx, const Tc2BlockTapeDesc& bt,
    bool save_tm, bool bias_seam_active, uint32_t L) noexcept {
  if (!sm90_s1_enabled() || !sm90_s1_bwd_enabled() || v7_sm90_tm_legacy_enabled()) return false;
  if (bias_seam_active || w5_can_use_bias_seam(ops, /*is_sm90=*/true, L, bt)) return false;
  if (L < 128u || L > 2048u) return false;
  // Turn 48 non-regression gate: defer to TM_C4 when active (L<=256, or L<=512 w/ LONGL=1).
  if (w9b_sm90_c4_active_for(L)) return false;
  if (ops->trimul_fwd != &tc2_w5_sm90a_trimul_fwd || ops->trimul_bwd != &tc2_w5_sm90a_trimul_bwd) return false;
  if (!ctx.weight_slab_base) return false;
  const uint64_t Ls = sm90_round_up_8(L);
  const uint64_t Ls_ab = static_cast<uint64_t>(
      sm90_tm_ab_pitch64_pad(ctx.arch_id, TC2_MAX_EVOFORMER_BLOCKS, L, 2u, 1u, static_cast<uint32_t>(Ls)));
  const uint64_t Ts = static_cast<uint64_t>(L) * Ls;
  const uint64_t pl_b = static_cast<uint64_t>(L) * Ls_ab * 256ULL * 2ULL;
  const uint64_t tri_b = Ts * 128ULL * 2ULL;
  if (save_tm) {
    if (!ctx.tape_base) return false;
    return bt.tm_planes[0].bytes >= pl_b && bt.tm_planes[1].bytes >= pl_b &&
           bt.tm_tri[0].bytes >= tri_b && bt.tm_tri[1].bytes >= tri_b;
  }
  if (!ctx.scratch_ptr || (reinterpret_cast<uintptr_t>(ctx.scratch_ptr) & 15ULL) != 0ULL) return false;
  return ctx.scratch_bytes >= align256(pl_b) + align256(tri_b);
}

inline bool sm90_can_use_s1(
    const Tc2ArchOps* ops, const Tc2ExecContext& ctx, const Tc2BlockTapeDesc& bt,
    bool save_tm, bool bias_seam_active, uint32_t L) noexcept {
  return w9b_sm90_s1_active(ops, ctx, bt, save_tm, bias_seam_active, L);
}

inline Tc2Status sm90_run_tm_pair_s1_fwd(
    const Tc2ExecContext& ctx, const Tc2Dims& dims, const Tc2MaskViews& masks,
    const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt, const Tc2TrunkRunParams& rp,
    const void* z1, void* z2_write, const void* z2_read, void* z3,
    const uint8_t* keep0, const uint8_t* keep1, const float* pair_kr, bool save_tm,
    void* tri_o_override = nullptr, void* tri_i_override = nullptr) {
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(ctx.device_ordinal), ctx.stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = dims.L;
  const uint32_t Ls = sm90_round_up_8(L);
  const uint32_t Ls_ab =
      sm90_tm_ab_pitch64_pad(ctx.arch_id, TC2_MAX_EVOFORMER_BLOCKS, L, 2u, 1u, Ls);
  const uint64_t Ts = static_cast<uint64_t>(L) * static_cast<uint64_t>(Ls);
  const uint64_t pl_b = static_cast<uint64_t>(L) * static_cast<uint64_t>(Ls_ab) * 256ULL * 2ULL;
  const uint64_t tri_b = Ts * 128ULL * 2ULL;
  void *planes_o = nullptr, *tri_o = nullptr, *planes_i = nullptr, *tri_i = nullptr;
  void *g_c0 = nullptr, *y_c0 = nullptr, *g_c1 = nullptr, *y_c1 = nullptr;
  if (save_tm) {
    auto* tb = static_cast<uint8_t*>(ctx.tape_base);
    planes_o = tb + bt.tm_planes[0].offset;
    tri_o    = tb + bt.tm_tri[0].offset;
    planes_i = tb + bt.tm_planes[1].offset;
    tri_i    = tb + bt.tm_tri[1].offset;
    if (bt.tm_ps[0].bytes >= tri_b && bt.tm_ps[1].bytes >= tri_b &&
        bt.tm_gs[0].bytes >= tri_b && bt.tm_gs[1].bytes >= tri_b) {
      g_c0 = tb + bt.tm_ps[0].offset; y_c0 = tb + bt.tm_gs[0].offset;
      g_c1 = tb + bt.tm_ps[1].offset; y_c1 = tb + bt.tm_gs[1].offset;
    }
  } else {
    auto* sc = static_cast<uint8_t*>(ctx.scratch_ptr);
    planes_o = sc;
    tri_o    = tri_o_override ? tri_o_override : (sc + align256(pl_b));
    planes_i = planes_o;
    tri_i    = tri_i_override ? tri_i_override : (sc + align256(pl_b));
  }
  const auto* slab = static_cast<const uint8_t*>(ctx.weight_slab_base);
  const auto* wo_p = slab + bw.trimul_out.offset;
  const auto* wi_p = slab + bw.trimul_in.offset;
  const float* kr_eff = (keep0 || keep1) ? pair_kr : nullptr;
  using Lay = TriMulSm90Layout;
  const int rc =
      (Ls_ab != Ls)
          ? tc2_w5_fuse_sm90_tm_pair_s1_fwd_ab(
                masks.seq_mask_u8, z1, z2_write, z2_read, z3,
                wo_p + Lay::kW1, wo_p + Lay::kWo, wo_p + Lay::kWgo,
                wo_p + Lay::kBgBias, wo_p + Lay::kBpBias, wo_p + Lay::kBoBias, wo_p + Lay::kBgoBias,
                wo_p + Lay::kGi, wo_p + Lay::kBi, wo_p + Lay::kGo, wo_p + Lay::kBoLn,
                wi_p + Lay::kW1, wi_p + Lay::kWo, wi_p + Lay::kWgo,
                wi_p + Lay::kBgBias, wi_p + Lay::kBpBias, wi_p + Lay::kBoBias, wi_p + Lay::kBgoBias,
                wi_p + Lay::kGi, wi_p + Lay::kBi, wi_p + Lay::kGo, wi_p + Lay::kBoLn,
                keep0, keep1, kr_eff,
                planes_o, tri_o, g_c0, y_c0, planes_i, tri_i, g_c1, y_c1,
                static_cast<int>(L), static_cast<int>(Ls), static_cast<int>(Ls_ab),
                rp.eps_tm_in, rp.eps_tm_out, ctx.stream)
          : tc2_w5_fuse_sm90_tm_pair_s1_fwd(
                masks.seq_mask_u8, z1, z2_write, z2_read, z3,
                wo_p + Lay::kW1, wo_p + Lay::kWo, wo_p + Lay::kWgo,
                wo_p + Lay::kBgBias, wo_p + Lay::kBpBias, wo_p + Lay::kBoBias, wo_p + Lay::kBgoBias,
                wo_p + Lay::kGi, wo_p + Lay::kBi, wo_p + Lay::kGo, wo_p + Lay::kBoLn,
                wi_p + Lay::kW1, wi_p + Lay::kWo, wi_p + Lay::kWgo,
                wi_p + Lay::kBgBias, wi_p + Lay::kBpBias, wi_p + Lay::kBoBias, wi_p + Lay::kBgoBias,
                wi_p + Lay::kGi, wi_p + Lay::kBi, wi_p + Lay::kGo, wi_p + Lay::kBoLn,
                keep0, keep1, kr_eff,
                planes_o, tri_o, g_c0, y_c0, planes_i, tri_i, g_c1, y_c1,
                static_cast<int>(L), static_cast<int>(Ls), rp.eps_tm_in, rp.eps_tm_out, ctx.stream);
  return (rc == 0) ? TC2_OK : TC2_ERR_CUDA;
}

inline Tc2Status sm90_run_tm_pair_k1k3_replay(
    const Tc2ExecContext& replay_ctx, const Tc2Dims& dims, const Tc2MaskViews& masks,
    const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& rbt, const Tc2TrunkRunParams& rp,
    const void* z1, const void* tri_o, void* z2_out, const void* tri_i, void* z3_out,
    const uint8_t* keep0, const uint8_t* keep1, const float* pair_kr) {
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(replay_ctx.device_ordinal), replay_ctx.stream);
  if (ws != TC2_OK) return ws;
  const int L = static_cast<int>(dims.L);
  const int Ls = static_cast<int>(sm90_round_up_8(dims.L));
  const int Ls_ab = static_cast<int>(
      sm90_tm_ab_pitch64_pad(replay_ctx.arch_id, TC2_MAX_EVOFORMER_BLOCKS, dims.L, 2u, 1u, static_cast<uint32_t>(Ls)));
  const uint64_t pl_b_ab =
      static_cast<uint64_t>(L) * static_cast<uint64_t>(Ls_ab) * 256ULL * 2ULL;
  const bool use_k1_ab = (Ls_ab != Ls) && (rbt.tm_planes[0].bytes >= pl_b_ab) &&
                         (rbt.tm_planes[1].bytes >= pl_b_ab);
  if (use_k1_ab && !tc2_sm90_tm_persist_k1_ab) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  auto* pb = static_cast<uint8_t*>(replay_ctx.tape_base);
  void* pl_o = pb + rbt.tm_planes[0].offset;
  void* pl_i = pb + rbt.tm_planes[1].offset;
  const auto* slab = static_cast<const uint8_t*>(replay_ctx.weight_slab_base);
  const auto* wo = slab + bw.trimul_out.offset;
  const auto* wi = slab + bw.trimul_in.offset;
  const float* kr0 = keep0 ? pair_kr : nullptr;
  const float* kr1 = keep1 ? pair_kr : nullptr;
  using Lay = TriMulSm90Layout;
  // Zero-O(L^3) T2_TRI (0x3f) reconstruction: K1_out -> K3_out -> K1_in -> K3_in (NO K2!).
  const int k1_o_rc =
      use_k1_ab
          ? tc2_sm90_tm_persist_k1_ab(
                L, Ls, Ls_ab, rp.eps_tm_in, z1, masks.seq_mask_u8,
                wo + Lay::kW1, wo + Lay::kGi, wo + Lay::kBi, wo + Lay::kBgBias, wo + Lay::kBpBias,
                pl_o, replay_ctx.stream)
          : tc2_sm90_tm_persist_k1(
                L, Ls, rp.eps_tm_in, z1, masks.seq_mask_u8,
                wo + Lay::kW1, wo + Lay::kGi, wo + Lay::kBi, wo + Lay::kBgBias, wo + Lay::kBpBias,
                pl_o, replay_ctx.stream);
  if (k1_o_rc != 0) {
    return TC2_ERR_CUDA;
  }
  if (tc2_sm90_tm_persist_k3(
          L, Ls, rp.eps_tm_in, rp.eps_tm_out, /*add_res=*/1, /*save_gp=*/0,
          tri_o, z1, masks.seq_mask_u8, wo + Lay::kWo, wo + Lay::kWgo,
          wo + Lay::kGi, wo + Lay::kBi, wo + Lay::kGo, wo + Lay::kBoLn,
          wo + Lay::kBoBias, wo + Lay::kBgoBias, keep0, kr0,
          nullptr, nullptr, z2_out, replay_ctx.stream) != 0) {
    return TC2_ERR_CUDA;
  }
  const int k1_i_rc =
      use_k1_ab
          ? tc2_sm90_tm_persist_k1_ab(
                L, Ls, Ls_ab, rp.eps_tm_in, z2_out, masks.seq_mask_u8,
                wi + Lay::kW1, wi + Lay::kGi, wi + Lay::kBi, wi + Lay::kBgBias, wi + Lay::kBpBias,
                pl_i, replay_ctx.stream)
          : tc2_sm90_tm_persist_k1(
                L, Ls, rp.eps_tm_in, z2_out, masks.seq_mask_u8,
                wi + Lay::kW1, wi + Lay::kGi, wi + Lay::kBi, wi + Lay::kBgBias, wi + Lay::kBpBias,
                pl_i, replay_ctx.stream);
  if (k1_i_rc != 0) {
    return TC2_ERR_CUDA;
  }
  if (tc2_sm90_tm_persist_k3(
          L, Ls, rp.eps_tm_in, rp.eps_tm_out, /*add_res=*/1, /*save_gp=*/0,
          tri_i, z2_out, masks.seq_mask_u8, wi + Lay::kWo, wi + Lay::kWgo,
          wi + Lay::kGi, wi + Lay::kBi, wi + Lay::kGo, wi + Lay::kBoLn,
          wi + Lay::kBoBias, wi + Lay::kBgoBias, keep1, kr1,
          nullptr, nullptr, z3_out, replay_ctx.stream) != 0) {
    return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

inline bool sm90_can_use_s1_bwd(
    const Tc2ArchOps* ops, const Tc2ExecContext& ctx, const Tc2BlockTapeDesc& bt,
    uint32_t L, bool has_tri_override = false) noexcept {
  if (!has_tri_override) {
    if (!w9b_sm90_s1_active(ops, ctx, bt, /*save_tm=*/true, /*bias_seam_active=*/false, L)) return false;
  } else {
    if (!ops || v7_sm90_tm_legacy_enabled() || !sm90_s1_enabled() || !sm90_s1_bwd_enabled()) return false;
    if (L < 128u || L > 2048u || ops->trimul_fwd != &tc2_w5_sm90a_trimul_fwd ||
        ops->trimul_bwd != &tc2_w5_sm90a_trimul_bwd || !ctx.tape_base || !ctx.weight_slab_base) {
      return false;
    }
    const uint64_t Ls = sm90_round_up_8(L);
    const uint64_t Ls_ab = static_cast<uint64_t>(
        sm90_tm_ab_pitch64_pad(ctx.arch_id, TC2_MAX_EVOFORMER_BLOCKS, L, 2u, 1u, static_cast<uint32_t>(Ls)));
    const uint64_t pl_b = static_cast<uint64_t>(L) * Ls_ab * 256ULL * 2ULL;
    if (bt.tm_planes[0].bytes < pl_b || bt.tm_planes[1].bytes < pl_b) return false;
  }
  if (!ctx.scratch_ptr || (reinterpret_cast<uintptr_t>(ctx.scratch_ptr) & 15ULL) != 0ULL) return false;
  const uint64_t Ls = sm90_round_up_8(L);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t Ts = static_cast<uint64_t>(L) * Ls;
  const uint64_t tri_b = Ts * 128ULL * 2ULL;
  const uint64_t dxg_a = align256(T * 128ULL * 2ULL);
  const uint64_t ws_a = align256(tri_b);
  return ctx.scratch_bytes >= dxg_a + 3ULL * ws_a;
}

inline Tc2Status sm90_run_tm_pair_s1_bwd(
    const Tc2ExecContext& ctx, const Tc2Dims& dims, const Tc2MaskViews& masks,
    const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt, const Tc2TrunkRunParams& rp,
    const void* z1, const void* z2, const void* dy_in, void* dz_mid_ws, void* dz1_out,
    const uint8_t* keep0, const uint8_t* keep1, const float* pair_kr,
    const void* tri_o_override = nullptr, const void* tri_i_override = nullptr) {
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(ctx.device_ordinal), ctx.stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = dims.L;
  const uint32_t Ls = sm90_round_up_8(L);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t Ts = static_cast<uint64_t>(L) * static_cast<uint64_t>(Ls);
  const uint64_t tri_b = Ts * 128ULL * 2ULL;
  const uint64_t dxg_a = align256(T * 128ULL * 2ULL);
  const uint64_t ws_a = align256(tri_b);
  auto* tb = static_cast<const uint8_t*>(ctx.tape_base);
  auto* sc = static_cast<uint8_t*>(ctx.scratch_ptr);
  const void *g_c0 = nullptr, *y_c0 = nullptr, *g_c1 = nullptr, *y_c1 = nullptr;
  if (bt.tm_ps[0].bytes >= tri_b && bt.tm_ps[1].bytes >= tri_b &&
      bt.tm_gs[0].bytes >= tri_b && bt.tm_gs[1].bytes >= tri_b) {
    g_c0 = tb + bt.tm_ps[0].offset; y_c0 = tb + bt.tm_gs[0].offset;
    g_c1 = tb + bt.tm_ps[1].offset; y_c1 = tb + bt.tm_gs[1].offset;
  }
  const auto* slab = static_cast<const uint8_t*>(ctx.weight_slab_base);
  const auto* wo_p = slab + bw.trimul_out.offset;
  const auto* wi_p = slab + bw.trimul_in.offset;
  const float* kr_eff = (keep0 || keep1) ? pair_kr : nullptr;
  using Lay = TriMulSm90Layout;
  const void* tri_o_ptr = tri_o_override ? tri_o_override : static_cast<const void*>(tb + bt.tm_tri[0].offset);
  const void* tri_i_ptr = tri_i_override ? tri_i_override : static_cast<const void*>(tb + bt.tm_tri[1].offset);
  const uint32_t Ls_ab =
      sm90_tm_ab_pitch64_pad(ctx.arch_id, TC2_MAX_EVOFORMER_BLOCKS, L, 2u, 1u, Ls);
  const int rc =
      (Ls_ab != Ls)
          ? tc2_w5_fuse_sm90_tm_pair_s1_bwd_ab(
                masks.seq_mask_u8, z1, z2, dy_in, dz_mid_ws, dz1_out,
                wo_p + Lay::kW1, wo_p + Lay::kWo, wo_p + Lay::kWgo,
                wo_p + Lay::kBgBias, wo_p + Lay::kBoBias, wo_p + Lay::kBgoBias,
                wo_p + Lay::kGi, wo_p + Lay::kBi, wo_p + Lay::kGo, wo_p + Lay::kBoLn,
                wi_p + Lay::kW1, wi_p + Lay::kWo, wi_p + Lay::kWgo,
                wi_p + Lay::kBgBias, wi_p + Lay::kBoBias, wi_p + Lay::kBgoBias,
                wi_p + Lay::kGi, wi_p + Lay::kBi, wi_p + Lay::kGo, wi_p + Lay::kBoLn,
                keep0, keep1, kr_eff,
                tb + bt.tm_planes[0].offset, tri_o_ptr, g_c0, y_c0,
                tb + bt.tm_planes[1].offset, tri_i_ptr, g_c1, y_c1,
                sc, sc + dxg_a, sc + dxg_a + ws_a, sc + dxg_a + 2ULL * ws_a,
                static_cast<int>(L), static_cast<int>(Ls), static_cast<int>(Ls_ab),
                rp.eps_tm_in, rp.eps_tm_out, /*preserve_fp32_res=*/1, ctx.stream)
          : tc2_w5_fuse_sm90_tm_pair_s1_bwd(
                masks.seq_mask_u8, z1, z2, dy_in, dz_mid_ws, dz1_out,
                wo_p + Lay::kW1, wo_p + Lay::kWo, wo_p + Lay::kWgo,
                wo_p + Lay::kBgBias, wo_p + Lay::kBoBias, wo_p + Lay::kBgoBias,
                wo_p + Lay::kGi, wo_p + Lay::kBi, wo_p + Lay::kGo, wo_p + Lay::kBoLn,
                wi_p + Lay::kW1, wi_p + Lay::kWo, wi_p + Lay::kWgo,
                wi_p + Lay::kBgBias, wi_p + Lay::kBoBias, wi_p + Lay::kBgoBias,
                wi_p + Lay::kGi, wi_p + Lay::kBi, wi_p + Lay::kGo, wi_p + Lay::kBoLn,
                keep0, keep1, kr_eff,
                tb + bt.tm_planes[0].offset, tri_o_ptr, g_c0, y_c0,
                tb + bt.tm_planes[1].offset, tri_i_ptr, g_c1, y_c1,
                sc, sc + dxg_a, sc + dxg_a + ws_a, sc + dxg_a + 2ULL * ws_a,
                static_cast<int>(L), static_cast<int>(Ls), rp.eps_tm_in, rp.eps_tm_out,
                /*preserve_fp32_res=*/1, ctx.stream);
  return (rc == 0) ? TC2_OK : TC2_ERR_CUDA;
}
#endif

#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
#if defined(TC2_ARCH_ID) && TC2_ARCH_ID == 120
// The sm_120a DSO always links the TriMul TU that owns these cached decisions.
extern "C" int tc2_w4_2b_bw_rs_layout_mode(int L);
extern "C" int tc2_sm120a_tm_b7_alg_enabled(void);
extern "C" int tc2_sm120a_tm_rowspan64_enabled(void);
inline bool w9_tm_rowspan64_enabled() noexcept { return tc2_sm120a_tm_rowspan64_enabled() != 0; }
inline bool w9_tm_b7_alg_enabled() noexcept { return tc2_sm120a_tm_b7_alg_enabled() != 0; }
#else
extern "C" int tc2_sm120a_tm_b7_alg_enabled(void) __attribute__((weak));
extern "C" int tc2_sm120a_tm_rowspan64_enabled(void) __attribute__((weak));
inline bool w9_env_default_on(const char* name) noexcept {
  const char* v = std::getenv(name);
  if (!v || !v[0]) return true;
  return !(v[0] == '0' && v[1] == '\0');
}
inline bool w9_tm_rowspan64_enabled() noexcept {
  if (tc2_sm120a_tm_rowspan64_enabled) return tc2_sm120a_tm_rowspan64_enabled() != 0;
  static const bool enabled = w9_env_default_on("BC2_CUDA_TM_ROWSPAN64");
  return enabled;
}
inline bool w9_tm_b7_alg_enabled() noexcept {
  if (tc2_sm120a_tm_b7_alg_enabled) return tc2_sm120a_tm_b7_alg_enabled() != 0;
  static const bool enabled = w9_env_default_on("BC2_CUDA_TM_B7_ALG");
  return enabled;
}
#endif
inline bool w9_rowspan64_ok(uint32_t L) noexcept {
  if (L <= 128u || L > 8192u || (L & 7u) == 0u || (L & 127u) > 80u) return false;
  if (!w9_tm_rowspan64_enabled() || !w9_tm_b7_alg_enabled()) return false;
#if defined(TC2_ARCH_ID) && TC2_ARCH_ID == 120
  // Both Seam-1 paths require rectangular L x round_up_8(L) planes. If TriMul
  // selected square planes, leave the entire pair to the unfused path.
  return tc2_w4_2b_bw_rs_layout_mode(static_cast<int>(L)) == 0;
#else
  return true;
#endif
}
// W5-FUSE Seam 1 (sm_120a rec0 only): TM_out(K1+K2) -> seam1_k3_k1 -> TM_in(K2+K3).
inline bool v7_can_use_sm120_fuse_s1_rec0(
    const Tc2ArchOps* ops, const Tc2ExecContext& sa_ctx, bool is_sm90,
    bool save_for_bwd, bool save_tm,
    bool use_tm_seam, bool bias_seam_active, uint32_t L) noexcept {
  const int fuse_cfg = v7_w5_fuse_s1_cfg();
  // Strictly rec0-only: selective replay (T3_TA rec1 with save_for_bwd && !save_tm)
  // re-runs unfused TM_out/TM_in LN stats and must never mix with fused rec0 z2.
  if (fuse_cfg == 0 || is_sm90 || save_for_bwd || save_tm || !use_tm_seam || bias_seam_active) return false;
  const bool rs64 = w9_rowspan64_ok(L);
  if (L < 64u || L > 8192u || (!rs64 && (L & 15u) != 0u)) return false;
  if (ops->trimul_fwd != &tc2_w5_sm120a_trimul_fwd) return false;
  if (!sa_ctx.scratch_ptr || (reinterpret_cast<uintptr_t>(sa_ctx.scratch_ptr) & 255ULL) != 0ULL) return false;
  const uint64_t Lp = rs64 ? static_cast<uint64_t>((L + 15u) & ~15u) : static_cast<uint64_t>(L);
  const uint64_t Tp = Lp * Lp;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t need = align256(Tp * 256ULL * 2ULL) + align256(Tp * 128ULL * 2ULL) + align256(T * 8ULL);
  return sa_ctx.scratch_bytes >= need;
}

inline Tc2Status v7_run_sm120_tm_pair_s1_rec0(
    const Tc2ExecContext& sa_ctx, const Tc2Dims& dims, const Tc2MaskViews& masks,
    const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt, const Tc2TrunkRunParams& rp,
    const void* z1, void* z2, void* z3, float* tm_seam,
    const uint8_t* keep0, const uint8_t* keep1, const float* pair_kr) {
  const int dev = static_cast<int>(sa_ctx.device_ordinal);
  const Tc2Status ws = ensure_w4_warmed_once(dev, sa_ctx.stream);
  if (ws != TC2_OK) return ws;
  const Tc2Status bs = ensure_w4_blas_warmed_once(
      dev, sa_ctx.cublas_ws_ptr, sa_ctx.cublas_ws_bytes, sa_ctx.stream);
  if (bs != TC2_OK) return bs;
  const uint32_t L = dims.L;
  const bool rs64 = w9_rowspan64_ok(L);
  const uint32_t Ls = rs64 ? ((L + 7u) & ~7u) : L;
  const uint64_t Lp = rs64 ? static_cast<uint64_t>((L + 15u) & ~15u) : static_cast<uint64_t>(L);
  const uint64_t Tp = Lp * Lp;
  const uint64_t pl_b = align256(Tp * 256ULL * 2ULL);
  const uint64_t tri_b = align256(Tp * 128ULL * 2ULL);
  auto* sc_u8 = static_cast<uint8_t*>(sa_ctx.scratch_ptr);
  void* planes_ptr = sc_u8;
  void* x_tri_ptr = sc_u8 + pl_b;
  void* st_in_ptr = sc_u8 + pl_b + tri_b;

  // 1) TM_out K1 + K2 (stage_mask=3): leaves planes@0, x_tri@pl_b, st_in@(pl_b+tri_b).
  {
    Tc2TriMulFwdArgs a{};
    a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks;
    a.weights = &bw.trimul_out; a.tape = &bt;
    a.z_in = make_const_pair_view(z1, L, dims.C_z);
    a.z_out = make_pair_view(z2, L, dims.C_z);
    a.keep_u8 = keep0; a.keep_rate_ptr = pair_kr;
    a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
    a.outgoing = 1; a.add_residual = 1; a.save_for_bwd = 0;
    const int rc = tc2_w4_2b_bw_fwd_bias_cabi(
        &a, nullptr, nullptr, nullptr, 0.f, 0.f, 0.f, nullptr, -1, /*stage_mask=*/3);
    if (rc != 0) return static_cast<Tc2Status>(rc);
  }
  // 2) Fused Seam 1: TM_out K3 -> TM_in K1 (writes z2, tm_seam, and planes_in over planes@0).
  {
    const auto* slab = static_cast<const uint8_t*>(sa_ctx.weight_slab_base);
    const auto* wo_p = slab + bw.trimul_out.offset;
    const auto* wi_p = slab + bw.trimul_in.offset;
    const int rc = tc2_w5_fuse_sm120_seam1_k3_k1(
        masks.seq_mask_u8, x_tri_ptr, z1,
        wo_p + TriMulSm80Layout::kWo3, wo_p + TriMulSm80Layout::kWg3,
        wo_p + TriMulSm80Layout::kSo, wo_p + TriMulSm80Layout::kEo,
        wo_p + TriMulSm80Layout::kSg, wo_p + TriMulSm80Layout::kEg,
        st_in_ptr, rp.eps_tm_out, keep0, pair_kr,
        z2, nullptr,
        wi_p + TriMulSm80Layout::kW1, wi_p + TriMulSm80Layout::kVs,
        wi_p + TriMulSm80Layout::kVb, rp.eps_tm_in,
        tm_seam, planes_ptr,
        static_cast<int>(L), static_cast<int>(Ls), /*add_res=*/1,
        rs64 ? 1 : (v7_w5_fuse_s1_cfg() > 0 ? v7_w5_fuse_s1_cfg() : 1), sa_ctx.stream);
    if (rc != 0) return TC2_ERR_CUDA;
  }
  // 3) TM_in K2 + K3 (stage_mask=6): reads planes@0, z2, prev_ln_stats=tm_seam -> writes z3.
  {
    Tc2TriMulFwdArgs a{};
    a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks;
    a.weights = &bw.trimul_in; a.tape = &bt;
    a.z_in = make_const_pair_view(z2, L, dims.C_z);
    a.z_out = make_pair_view(z3, L, dims.C_z);
    a.prev_ln_stats = tm_seam;
    a.keep_u8 = keep1; a.keep_rate_ptr = pair_kr;
    a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
    a.outgoing = 0; a.add_residual = 1; a.save_for_bwd = 0;
    const int rc = tc2_w4_2b_bw_fwd_bias_cabi(
        &a, nullptr, nullptr, nullptr, 0.f, 0.f, 0.f, nullptr, -1, /*stage_mask=*/6);
    return static_cast<Tc2Status>(rc);
  }
}

// W8-BW-3 Seam 1 rec1 (sm_120a): TM_out(K1+K2) -> seam1_k3_k1_r1(ps/gs) -> TM_in(K2+K3).
// Auto (-1) selects BM64 (cfg=1) — verified bit-exact fwd / atomicAdd-floor bwd & wins L<=256 r1.
inline bool v8_can_use_sm120_fuse_s1_rec1(
    const Tc2ArchOps* ops, const Tc2ExecContext& sa_ctx, const Tc2BlockTapeDesc& bt,
    bool is_sm90, bool save_tm, bool bias_seam_active, uint32_t L) noexcept {
  const int cfg = v8_fuse_s1r1_cfg();
  if (cfg == 0 || is_sm90 || !save_tm || bias_seam_active) return false;
  const bool rs64 = w9_rowspan64_ok(L);
  if (L < 64u || L > 8192u || (!rs64 && (L & 15u) != 0u)) return false;
  const uint32_t Lp = rs64 ? ((L + 15u) & ~15u) : L;
  if (bt.tm_l_pad != 0u && bt.tm_l_pad != Lp) return false;
  if (ops->trimul_fwd != &tc2_w5_sm120a_trimul_fwd) return false;
  if (!sa_ctx.tape_base) return false;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t Tp = static_cast<uint64_t>(Lp) * static_cast<uint64_t>(Lp);
  const uint64_t pl_b = Tp * 256ULL * 2ULL;
  const uint64_t tri_b = Tp * 128ULL * 2ULL;
  const uint64_t ps_b = T * 128ULL * 2ULL;
  const uint64_t st_b = T * 8ULL;
  return bt.tm_planes[0].bytes >= pl_b && bt.tm_planes[1].bytes >= pl_b &&
         bt.tm_tri[0].bytes >= tri_b && bt.tm_tri[1].bytes >= tri_b &&
         bt.tm_st_in[0].bytes >= st_b && bt.tm_st_in[1].bytes >= st_b &&
         bt.tm_st_out[0].bytes >= st_b && bt.tm_st_out[1].bytes >= st_b &&
         bt.tm_ps[0].bytes >= ps_b && bt.tm_ps[1].bytes >= ps_b;
}

inline Tc2Status v8_run_sm120_tm_pair_s1_rec1(
    const Tc2ExecContext& sa_ctx, const Tc2Dims& dims, const Tc2MaskViews& masks,
    const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt, const Tc2TrunkRunParams& rp,
    const void* z1, void* z2_write, const void* z2_read, void* z3,
    const uint8_t* keep0, const uint8_t* keep1, const float* pair_kr) {
  const int dev = static_cast<int>(sa_ctx.device_ordinal);
  const Tc2Status ws = ensure_w4_warmed_once(dev, sa_ctx.stream);
  if (ws != TC2_OK) return ws;
  const Tc2Status bs = ensure_w4_blas_warmed_once(
      dev, sa_ctx.cublas_ws_ptr, sa_ctx.cublas_ws_bytes, sa_ctx.stream);
  if (bs != TC2_OK) return bs;
  const uint32_t L = dims.L;
  const bool rs64 = w9_rowspan64_ok(L);
  const uint32_t Ls = rs64 ? ((L + 7u) & ~7u) : L;
  auto* tb = static_cast<uint8_t*>(sa_ctx.tape_base);
  const uint64_t tri_b = static_cast<uint64_t>(L) * static_cast<uint64_t>(L) * 128ULL * 2ULL;

  // 1) TM_out K1 + K2 (stage_mask=3, save_for_bwd=1): populates tm_planes[0], tm_tri[0], tm_st_in[0].
  {
    Tc2TriMulFwdArgs a{};
    a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks;
    a.weights = &bw.trimul_out; a.tape = &bt;
    a.z_in = make_const_pair_view(z1, L, dims.C_z);
    a.z_out = make_pair_view(z2_write ? z2_write : z3, L, dims.C_z);
    a.keep_u8 = keep0; a.keep_rate_ptr = pair_kr;
    a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
    a.outgoing = 1; a.add_residual = 1; a.save_for_bwd = 1;
    const int rc = tc2_w4_2b_bw_fwd_bias_cabi(
        &a, nullptr, nullptr, nullptr, 0.f, 0.f, 0.f, nullptr, -1, /*stage_mask=*/3);
    if (rc != 0) return static_cast<Tc2Status>(rc);
  }
  // 2) Fused Seam 1 rec1: TM_out K3 (emits ps/gs/st_out/optional z2) -> TM_in K1 (emits tm_st_in[1], tm_planes[1]).
  {
    const auto* slab = static_cast<const uint8_t*>(sa_ctx.weight_slab_base);
    const auto* wo_p = slab + bw.trimul_out.offset;
    const auto* wi_p = slab + bw.trimul_in.offset;
    void* gs0 = (bt.tm_gs[0].bytes >= tri_b) ? static_cast<void*>(tb + bt.tm_gs[0].offset) : nullptr;
    const int rc = tc2_w5_fuse_sm120_seam1_k3_k1_r1(
        masks.seq_mask_u8, tb + bt.tm_tri[0].offset, z1,
        wo_p + TriMulSm80Layout::kWo3, wo_p + TriMulSm80Layout::kWg3,
        wo_p + TriMulSm80Layout::kSo, wo_p + TriMulSm80Layout::kEo,
        wo_p + TriMulSm80Layout::kSg, wo_p + TriMulSm80Layout::kEg,
        tb + bt.tm_st_in[0].offset, rp.eps_tm_out, keep0, pair_kr,
        z2_write, tb + bt.tm_st_out[0].offset, tb + bt.tm_ps[0].offset, gs0,
        wi_p + TriMulSm80Layout::kW1, wi_p + TriMulSm80Layout::kVs,
        wi_p + TriMulSm80Layout::kVb, rp.eps_tm_in,
        tb + bt.tm_st_in[1].offset, tb + bt.tm_planes[1].offset,
        static_cast<int>(L), static_cast<int>(Ls), /*add_res=*/1,
        rs64 ? 1 : (v8_fuse_s1r1_cfg() > 0 ? v8_fuse_s1r1_cfg() : 1), sa_ctx.stream);
    if (rc != 0) return TC2_ERR_CUDA;
  }
  // 3) TM_in K2 + K3 (stage_mask=6, save_for_bwd=1, prev_ln_stats=nullptr -> reads tm_st_in[1] with zero overlap!).
  {
    Tc2TriMulFwdArgs a{};
    a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks;
    a.weights = &bw.trimul_in; a.tape = &bt;
    a.z_in = make_const_pair_view(z2_read, L, dims.C_z);
    a.z_out = make_pair_view(z3, L, dims.C_z);
    a.keep_u8 = keep1; a.keep_rate_ptr = pair_kr;
    a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
    a.outgoing = 0; a.add_residual = 1; a.save_for_bwd = 1;
    const int rc = tc2_w4_2b_bw_fwd_bias_cabi(
        &a, nullptr, nullptr, nullptr, 0.f, 0.f, 0.f, nullptr, -1, /*stage_mask=*/6);
    return static_cast<Tc2Status>(rc);
  }
}

// W10C: Blackwell sm_120a Seam 1 Backward (TM_in B7_alg -> TM_out B1), mode=2 (cached ps/gs) & mode=0 (nops).
#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
inline bool sm120_tm_nops_route_ok(
    const Tc2ArchOps* ops, int dev, uint32_t arch_id, uint32_t num_blocks,
    const Tc2BlockTapeDesc& bt, uint32_t L, bool fp8_tm_req) noexcept {
  return ops != nullptr && !fp8_tm_req &&
         arch_id == TC2_ARCH_SM120A &&
         num_blocks == TC2_MAX_EVOFORMER_BLOCKS &&
         bt.tm_ps[0].bytes == 0ULL && bt.tm_ps[1].bytes == 0ULL &&
         bt.tm_gs[0].bytes == 0ULL && bt.tm_gs[1].bytes == 0ULL &&
         L >= 320u && L <= 8192u && (L & 15u) == 0u &&
         sm120_dev_is_120_plus(dev) &&
         sm120_seam1_bwd_env_on() && sm120_tm_nops_env_on() &&
         tc2_w5_fuse_sm120_seam1_bwd_enabled() != 0 &&
         w9_tm_b7_alg_enabled() &&
         ops->trimul_fwd == &tc2_w5_sm120a_trimul_fwd &&
         ops->trimul_bwd == &tc2_w5_sm120a_trimul_bwd;
}
#endif

inline bool sm120_can_use_seam1_bwd(
    const Tc2ArchOps* ops, const Tc2ExecContext& sa_ctx, const Tc2BlockTapeDesc& bt,
    uint32_t L, const uint8_t* keep0, bool blk_fp8_tm) noexcept {
#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  if (!ops || blk_fp8_tm || ops->trimul_bwd != &tc2_w5_sm120a_trimul_bwd) return false;
  if (!sm120_seam1_bwd_env_on() || tc2_w5_fuse_sm120_seam1_bwd_enabled() == 0) return false;
  if (!w9_tm_b7_alg_enabled()) return false;
  if (!sm8x_or_120_dev_ok(static_cast<int>(sa_ctx.device_ordinal))) return false;
  if (!sa_ctx.tape_base || !sa_ctx.scratch_ptr ||
      (reinterpret_cast<uintptr_t>(sa_ctx.scratch_ptr) & 255ULL) != 0ULL) return false;
  if (keep0 != nullptr && (reinterpret_cast<uintptr_t>(keep0) & 7ULL) != 0ULL) return false;
  if (L < 64u || L > 8192u || (L & 15u) != 0u) return false;
  if (bt.tm_l_pad != 0u && bt.tm_l_pad != L) return false;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t pl_b = T * 256ULL * 2ULL;
  const uint64_t tri_b = T * 128ULL * 2ULL;
  const uint64_t st_b = T * 8ULL;
  if (bt.tm_planes[0].bytes < pl_b || bt.tm_planes[1].bytes < pl_b ||
      bt.tm_tri[0].bytes < tri_b || bt.tm_tri[1].bytes < tri_b ||
      bt.tm_st_in[0].bytes < st_b || bt.tm_st_in[1].bytes < st_b ||
      bt.tm_st_out[0].bytes < st_b || bt.tm_st_out[1].bytes < st_b) {
    return false;
  }
  const bool ps_absent = (bt.tm_ps[0].bytes == 0ULL && bt.tm_ps[0].offset == 0ULL);
  const bool gs_absent = (bt.tm_gs[0].bytes == 0ULL && bt.tm_gs[0].offset == 0ULL);
  if (ps_absent && gs_absent) {
    // tc2_kf_b1_nops_bm64_256t_kernel is sm_120+-only.
    if (!sm120_dev_is_120_plus(static_cast<int>(sa_ctx.device_ordinal)) ||
        L < 320u || !sm120_tm_nops_env_on()) return false;
  } else if (bt.tm_ps[0].bytes < tri_b || bt.tm_gs[0].bytes < tri_b) {
    return false;
  }
  const uint64_t need = 5ULL * align256(tri_b);
  return sa_ctx.scratch_bytes >= need;
#else
  (void)ops; (void)sa_ctx; (void)bt; (void)L; (void)keep0; (void)blk_fp8_tm;
  return false;
#endif
}

inline Tc2Status sm120_run_tm_pair_s1_bwd(
    const Tc2ExecContext& sa_ctx, const Tc2Dims& dims, const Tc2MaskViews& masks,
    const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt, const Tc2TrunkRunParams& rp,
    const void* z1, const void* z2, const void* dz_a_in, void* dz_b_mid, void* dz_a_out,
    const uint8_t* keep0, const uint8_t* keep1, const float* pair_kr,
    const Tc2CotangentSpec& cspec) {
#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  const int dev = static_cast<int>(sa_ctx.device_ordinal);
  const Tc2Status ws = ensure_w4_warmed_once(dev, sa_ctx.stream);
  if (ws != TC2_OK) return ws;
  const Tc2Status bs = ensure_w4_blas_warmed_once(
      dev, sa_ctx.cublas_ws_ptr, sa_ctx.cublas_ws_bytes, sa_ctx.stream);
  if (bs != TC2_OK) return bs;
  const uint32_t L = dims.L;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t tp_b = align256(T * 128ULL * 2ULL);
  auto* sc = static_cast<uint8_t*>(sa_ctx.scratch_ptr);
  void* dt_ws = sc;
  void* dxg1 = sc + tp_b;
  void* dplanes = sc + 2ULL * tp_b;
  void* dxg2 = sc + 4ULL * tp_b;  // disjoint from [0, 4*tp_b): zero copy!
  const bool nops = (bt.tm_ps[0].bytes == 0ULL && bt.tm_gs[0].bytes == 0ULL);

  // Step 1: TM_in B1 (stage_mask=1) -> dt@0, dxg1@tp_b.
  {
    Tc2TriMulBwdArgs a{};
    a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks;
    a.weights = &bw.trimul_in; a.tape = &bt;
    a.z_in = make_const_pair_view(z2, L, dims.C_z);
    a.dz_out = make_const_pair_view(dz_a_in, L, dims.C_z);
    a.dz_in = make_pair_view(dz_b_mid, L, dims.C_z);
    a.cotangent = cspec; a.cotangent.preserve_fp32_res_round = 1;
    a.keep_u8 = keep1; a.keep_rate_ptr = pair_kr;
    a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
    a.outgoing = 0; a.add_residual = 1;
    const int rc = tc2_w4_2b_bw_bwd_stage_dxg_cabi(&a, -1, /*stage_mask=*/1, nullptr);
    if (rc != 0) return static_cast<Tc2Status>(rc);
  }
  // Step 2: TM_in B2 (stage_mask=2) -> reads dt@0, writes dplanes@(2*tp_b).
  {
    Tc2TriMulBwdArgs a{};
    a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks;
    a.weights = &bw.trimul_in; a.tape = &bt;
    a.z_in = make_const_pair_view(z2, L, dims.C_z);
    a.dz_out = make_const_pair_view(dz_a_in, L, dims.C_z);
    a.dz_in = make_pair_view(dz_b_mid, L, dims.C_z);
    a.cotangent = cspec; a.cotangent.preserve_fp32_res_round = 1;
    a.keep_u8 = keep1; a.keep_rate_ptr = pair_kr;
    a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
    a.outgoing = 0; a.add_residual = 1;
    const int rc = tc2_w4_2b_bw_bwd_stage_dxg_cabi(&a, -1, /*stage_mask=*/2, nullptr);
    if (rc != 0) return static_cast<Tc2Status>(rc);
  }
  // Step 3: Fused Seam 1 Backward (TM_in B7_alg -> TM_out B1) -> writes dz_b_mid, dt@0, dxg2@(4*tp_b).
  {
    const auto* slab = static_cast<const uint8_t*>(sa_ctx.weight_slab_base);
    const auto* wi_p = slab + bw.trimul_in.offset;
    const auto* wo_p = slab + bw.trimul_out.offset;
    const auto* tb = static_cast<const uint8_t*>(sa_ctx.tape_base);
    const void* ps0 = nops ? nullptr : (tb + bt.tm_ps[0].offset);
    const void* gs0 = nops ? nullptr : (tb + bt.tm_gs[0].offset);
    const int rc = tc2_w5_fuse_sm120_seam1_bwd_b7alg_b1(
        masks.seq_mask_u8, z2, dxg1,
        tb + bt.tm_planes[1].offset, dplanes, dz_a_in,
        wi_p + TriMulSm80Layout::kW1, wi_p + TriMulSm80Layout::kVs,
        wi_p + TriMulSm80Layout::kVb, wi_p + TriMulSm80Layout::kWdx,
        tb + bt.tm_st_in[1].offset, wi_p + TriMulSm80Layout::kGi,
        z1, tb + bt.tm_tri[0].offset,
        ps0, gs0,
        wo_p + TriMulSm80Layout::kWo3, wo_p + TriMulSm80Layout::kSo, wo_p + TriMulSm80Layout::kEo,
        wo_p + TriMulSm80Layout::kWg3, wo_p + TriMulSm80Layout::kSg, wo_p + TriMulSm80Layout::kEg,
        tb + bt.tm_st_in[0].offset, tb + bt.tm_st_out[0].offset,
        wo_p + TriMulSm80Layout::kSpx, wo_p + TriMulSm80Layout::kEo2,
        wo_p + TriMulSm80Layout::kWoT, wo_p + TriMulSm80Layout::kWdx + 512ULL * 128ULL * 2ULL,
        wo_p + TriMulSm80Layout::kGo,
        keep0, pair_kr,
        dz_b_mid, dt_ws, dxg2,
        static_cast<int>(L), static_cast<int>(L),
        /*add_res=*/1, /*preserve_fp32_res=*/1, /*rs64=*/0, sa_ctx.stream);
    if (rc != 0) return TC2_ERR_CUDA;
  }
  // Step 4: TM_out B2 (stage_mask=2) -> reads dt@0, writes dplanes@(2*tp_b).
  {
    Tc2TriMulBwdArgs a{};
    a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks;
    a.weights = &bw.trimul_out; a.tape = &bt;
    a.z_in = make_const_pair_view(z1, L, dims.C_z);
    a.dz_out = make_const_pair_view(dz_b_mid, L, dims.C_z);
    a.dz_in = make_pair_view(dz_a_out, L, dims.C_z);
    a.cotangent = cspec; a.cotangent.preserve_fp32_res_round = 1;
    a.keep_u8 = keep0; a.keep_rate_ptr = pair_kr;
    a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
    a.outgoing = 1; a.add_residual = 1;
    const int rc = tc2_w4_2b_bw_bwd_stage_dxg_cabi(&a, -1, /*stage_mask=*/2, nullptr);
    if (rc != 0) return static_cast<Tc2Status>(rc);
  }
  // Step 5: TM_out B7_alg (stage_mask=4, dxg_override=dxg2) -> writes dz_a_out.
  {
    Tc2TriMulBwdArgs a{};
    a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks;
    a.weights = &bw.trimul_out; a.tape = &bt;
    a.z_in = make_const_pair_view(z1, L, dims.C_z);
    a.dz_out = make_const_pair_view(dz_b_mid, L, dims.C_z);
    a.dz_in = make_pair_view(dz_a_out, L, dims.C_z);
    a.cotangent = cspec; a.cotangent.preserve_fp32_res_round = 1;
    a.keep_u8 = keep0; a.keep_rate_ptr = pair_kr;
    a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
    a.outgoing = 1; a.add_residual = 1;
    const int rc = tc2_w4_2b_bw_bwd_stage_dxg_cabi(&a, -1, /*stage_mask=*/4, dxg2);
    return static_cast<Tc2Status>(rc);
  }
#else
  (void)sa_ctx; (void)dims; (void)masks; (void)bw; (void)bt; (void)rp;
  (void)z1; (void)z2; (void)dz_a_in; (void)dz_b_mid; (void)dz_a_out;
  (void)keep0; (void)keep1; (void)pair_kr; (void)cspec;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}
// does not mean it was populated. Extra-MSA leaves the per-call flags unset.
struct W8TaTape {
  bool qg;
  bool inline_bt;
};

inline W8TaTape v8_ta_tape(const Tc2BlockTapeDesc& bt, uint32_t L,
                           int ta_tape_mode, int ta_inline_bt) noexcept {
  const bool pinned = ta_tape_mode >= 0 && ta_inline_bt >= 0;
  const bool v6 = L > 256u;
  const int tm = pinned ? ta_tape_mode : (v6 ? 1 : sm120_ta_tape_mode_env());
  const bool emit_bt = pinned ? ta_inline_bt != 0 : (!v6 && sm120_ta_inline_bt_env());
  const uint64_t T = static_cast<uint64_t>(L) * L;
  return {tm > 0 && bt.ta_qkvg[1].bytes >= 4ULL * align256(T * 128ULL * 2ULL),
          emit_bt && (bt.save_mask & TC2_SAVE_LN_STATS) != 0u && bt.ln_stats[3].bytes >= T * 8ULL};
}

// W8-BW-3 Seam 2 (sm_120a): TA_end F3 -> PairTransition fused seam (rec0 + rec1).
// Auto (-1) stays OFF: mixed L<=256 deltas, regresses L>256 (+0.6..+3.6 ms), and 1-ULP PT LN order
// shifts 48-blk r0_z/r1_dm to 0.9997/0.9975. Opt in via TC2_TRUNK_W8_S2=1..4.
inline bool v8_can_use_sm120_fuse_s2(
    const Tc2ArchOps* ops, const Tc2ExecContext& sa_ctx, const Tc2BlockTapeDesc& bt,
    bool is_sm90, bool use_fp8_pt, bool bias_seam_active, bool pt_skip_out,
    bool save_ta, bool has_pt, uint32_t L, int ta_tape_mode, int ta_inline_bt) noexcept {
  const int cfg = v8_fuse_s2_cfg();
  if (cfg == 0 || is_sm90 || use_fp8_pt || bias_seam_active || pt_skip_out) return false;
  if ((bt.tape_fmt_mask & (TC2_TAPE_FMT_Z_BOUNDS | TC2_TAPE_FMT_TA_O)) != 0u) return false;
  if (cfg < 0) return false;
  if (v7_bw_ta_legacy_enabled()) return false;
  if (bt.ta_y_cols == 520u) return false;
  if (L < 64u || L > 1920u || (L & 7u) != 0u) return false;
  if (save_ta) {
    if (L <= 256u && v7_bw_ta_v6_small_enabled()) return false;
    if (L > 256u) {
      // The private v6 adapter writes K/V only. Leave Q/G and inline bias_t saves to v6.
      const auto tape = v8_ta_tape(bt, L, ta_tape_mode, ta_inline_bt);
      if (bt.db_atomic == 0u || tape.qg || tape.inline_bt) return false;
    }
  }
  if (ops->triattn_fwd != &tc2_w5_sm120a_triattn_fwd ||
      ops->pair_trans_fwd != &pair_trans_sm120a_fwd) return false;
  if (!sa_ctx.scratch_ptr || !sa_ctx.weight_slab_base) return false;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t pair_a = align256(T * 128ULL * 2ULL);
  const uint64_t b_a = align256(T * 4ULL * 2ULL);
  if (save_ta) {
    if (!sa_ctx.tape_base || bt.ta_qkvg[1].bytes < 2ULL * pair_a ||
        bt.ta_o[1].bytes < T * 128ULL * 2ULL || bt.ta_bias[1].bytes < T * 8ULL ||
        bt.ta_lse[1].bytes < T * 16ULL || bt.ta_st_in[1].bytes < T * 8ULL) return false;
  } else if (L <= 256u) {
    if (sa_ctx.scratch_bytes < 5ULL * pair_a + b_a) return false;
  }
  if (has_pt) {
    if (!sa_ctx.tape_base || bt.pt_relu_1bit.bytes < T * 64ULL) return false;
  }
  return true;
}

inline Tc2Status v8_run_sm120_ta_pt_s2(
    const Tc2ExecContext& sa_ctx, const Tc2Dims& dims, const Tc2MaskViews& masks,
    const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt, const Tc2TrunkRunParams& rp,
    const void* z4, void* z5, void* z6,
    const uint8_t* keep3, const float* pair_kr,
    bool save_ta, bool has_pt, int ta_tape_mode, int ta_inline_bt) {
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(sa_ctx.device_ordinal), sa_ctx.stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = dims.L;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t p_step = align256(T * 128ULL * 2ULL);
  const auto* slab = static_cast<const uint8_t*>(sa_ctx.weight_slab_base);
  const auto* ta_wp = slab + bw.triattn_end.offset;
  const auto* pt_wp = slab + bw.pair_trans.offset;
  auto* tb = static_cast<uint8_t*>(sa_ctx.tape_base);

  void *q_buf = nullptr, *k_buf = nullptr, *v_buf = nullptr, *g_buf = nullptr;
  void *bias_buf = nullptr, *bias_t_buf = nullptr, *o_buf = nullptr;
  float *lse_buf = nullptr, *stats = nullptr;
  if (save_ta) {
    const auto tape = v8_ta_tape(bt, L, ta_tape_mode, ta_inline_bt);
    k_buf = tb + bt.ta_qkvg[1].offset;
    v_buf = tb + bt.ta_qkvg[1].offset + p_step;
    if (L <= 256u && tape.qg) {
      q_buf = tb + bt.ta_qkvg[1].offset + 2ULL * p_step;
      g_buf = tb + bt.ta_qkvg[1].offset + 3ULL * p_step;
    }
    if (L <= 256u && tape.inline_bt) {
      bias_t_buf = tb + bt.ln_stats[3].offset;
    }
    bias_buf = tb + bt.ta_bias[1].offset;
    o_buf = tb + bt.ta_o[1].offset;
    lse_buf = reinterpret_cast<float*>(tb + bt.ta_lse[1].offset);
    stats = reinterpret_cast<float*>(tb + bt.ta_st_in[1].offset);
  }
  void* z_ta_out = (save_ta || has_pt) ? z5 : nullptr;
  void* relu_mask = has_pt ? (tb + bt.pt_relu_1bit.offset) : nullptr;
  void* pt_stats = (has_pt && ((bt.save_mask & TC2_SAVE_LN_STATS) != 0u) &&
                    bt.ln_stats[4].bytes >= T * 8ULL)
                       ? (tb + bt.ln_stats[4].offset)
                       : nullptr;
  const int req_cfg = v8_fuse_s2_cfg();
  int eff_cfg = (req_cfg > 0) ? req_cfg : 0;
  if (L > 256u) {
    if (z_ta_out != nullptr) eff_cfg = 3;
    else if (eff_cfg != 1 && eff_cfg != 2) eff_cfg = 1;
    const int rc = tc2_w5_fuse_sm120_ta_pt_v6_fwd(
        z4, masks.seq_mask_u8,
        ta_wp + TriAttnSm80Layout::kWpF1,
        reinterpret_cast<const float*>(ta_wp + TriAttnSm80Layout::kBvecF1),
        ta_wp + TriAttnSm80Layout::kWo,
        ta_wp + TriAttnSm80Layout::kBoBf16,
        stats, k_buf, v_buf, bias_buf, o_buf, lse_buf,
        keep3, pair_kr, z_ta_out,
        pt_wp + PairTransSublayerLayout::kLnZ,
        pt_wp + PairTransSublayerLayout::kLnZ + 128ULL * 4ULL,
        pt_wp + PairTransSublayerLayout::kW1,
        pt_wp + PairTransSublayerLayout::kB1,
        pt_wp + PairTransSublayerLayout::kW2,
        pt_wp + PairTransSublayerLayout::kB2,
        z6, relu_mask, pt_stats,
        sa_ctx.scratch_ptr, static_cast<size_t>(sa_ctx.scratch_bytes),
        static_cast<int>(L), /*ending=*/1, rp.eps_ta, rp.eps_pt,
        save_ta ? 1 : 0, eff_cfg, sa_ctx.stream);
    return (rc == 0) ? TC2_OK : TC2_ERR_CUDA;
  } else {
    if (z_ta_out != nullptr && eff_cfg == 4) eff_cfg = 3;
    const int rc = tc2_w5_fuse_sm120_ta_pt_onchip_fwd(
        z4, masks.seq_mask_u8,
        ta_wp + TriAttnSm80Layout::kWpF1,
        reinterpret_cast<const float*>(ta_wp + TriAttnSm80Layout::kBvecF1),
        ta_wp + TriAttnSm80Layout::kWo,
        ta_wp + TriAttnSm80Layout::kBoBf16,
        stats, q_buf, k_buf, v_buf, g_buf, bias_buf, bias_t_buf, o_buf, lse_buf,
        keep3, pair_kr, z_ta_out,
        pt_wp + PairTransSublayerLayout::kLnZ,
        pt_wp + PairTransSublayerLayout::kLnZ + 128ULL * 4ULL,
        pt_wp + PairTransSublayerLayout::kW1,
        pt_wp + PairTransSublayerLayout::kB1,
        pt_wp + PairTransSublayerLayout::kW2,
        pt_wp + PairTransSublayerLayout::kB2,
        z6, relu_mask, pt_stats,
        sa_ctx.scratch_ptr, static_cast<size_t>(sa_ctx.scratch_bytes),
        static_cast<int>(L), /*ending=*/1, rp.eps_ta, rp.eps_pt,
        save_ta ? 1 : 0, eff_cfg, sa_ctx.stream);
    return (rc == 0) ? TC2_OK : TC2_ERR_CUDA;
  }
}

// W8-BW-3 Seam 3 (sm_120a): PT_bwd -> TA_end B3 fused seam (tape_mode=0 & tape_mode=1).
// Auto (-1) strictly enables ONLY for tape_mode=1 (v2 BM128, Q/G on tape) — never tape_mode=0
// (v1 RECOMP_QG regresses +4.7..+21.9 ms). Explicit TC2_TRUNK_W8_S3=1 allows diagnostics on tm=0.
inline bool v8_can_use_sm120_fuse_s3(
    const Tc2ArchOps* ops, const Tc2ExecContext& ta_ctx, const Tc2BlockTapeDesc& pt_bt,
    const Tc2BlockTapeDesc& ta_bt, const void* pt_tape_base,
    bool is_sm90, bool use_fp8_pt, uint32_t L, const W8TaTape& tape) noexcept {
  const int cfg = v8_fuse_s3_cfg();
  if (cfg == 0 || is_sm90 || use_fp8_pt) return false;
  if ((ta_bt.tape_fmt_mask & TC2_TAPE_FMT_TA_O) != 0u) return false;
  if (v7_bw_ta_legacy_enabled()) return false;
  // Even an explicit override must match the on-chip forward producer for S3 v2.
  if (L <= 256u && v7_bw_ta_v6_small_enabled()) return false;
  if (ta_bt.ta_y_cols != 512u || (ta_bt.save_mask & TC2_SAVE_TA_QKVG) == 0u) return false;
  if (L < 64u || L > 640u || (L & 7u) != 0u) return false;
  if (L > 256u && ta_bt.db_atomic == 0u) return false;
  if (ops->pair_trans_bwd != &pair_trans_sm120a_bwd ||
      ops->triattn_fwd != &tc2_w5_sm120a_triattn_fwd ||
      ops->triattn_bwd != &tc2_w5_sm120a_triattn_bwd) return false;
  if (!pt_tape_base || !ta_ctx.tape_base || !ta_ctx.scratch_ptr || !ta_ctx.weight_slab_base) return false;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t p_step = align256(T * 128ULL * 2ULL);
  // Explicit v1 diagnostics may recompute Q/G. Auto only runs the on-chip saved-Q/G path.
  if (cfg < 0 && (L > 256u || !tape.qg)) return false;
  if (pt_bt.pt_relu_1bit.bytes < T * 64ULL) return false;
  if (ta_bt.ta_qkvg[1].bytes < 2ULL * p_step || ta_bt.ta_o[1].bytes < T * 128ULL * 2ULL ||
      ta_bt.ta_bias[1].bytes < T * 8ULL || ta_bt.ta_lse[1].bytes < T * 16ULL ||
      ta_bt.ta_st_in[1].bytes < T * 8ULL) return false;
  if (L > 256u) {
    // v6 single-chunk bwd scratch check (matches triattn_sm120a_v6_tu.cu:209).
    const uint64_t need = 6ULL * p_step + align256(T * 16ULL) + align256(T * 8ULL) + align256(T * 16ULL);
    if (ta_ctx.scratch_bytes < need) return false;
  }
  return true;
}

inline Tc2Status v8_run_sm120_pt_ta_s3(
    const Tc2ExecContext& pt_ctx, const Tc2ExecContext& ta_ctx,
    const Tc2Dims& dims, const Tc2MaskViews& masks,
    const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& pt_bt, const Tc2BlockTapeDesc& ta_bt,
    const Tc2TrunkRunParams& rp,
    const void* z4, const void* z5, const void* cur_dz, void* dz_a, void* dz_b,
    const uint8_t* keep3, const float* pair_kr,
    const W8TaTape& tape) {
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(ta_ctx.device_ordinal), ta_ctx.stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = dims.L;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t p_step = align256(T * 128ULL * 2ULL);
  const auto* slab = static_cast<const uint8_t*>(ta_ctx.weight_slab_base);
  const auto* pt_wp = slab + bw.pair_trans.offset;
  const auto* ta_wp = slab + bw.triattn_end.offset;
  const auto* pt_tb = static_cast<const uint8_t*>(pt_ctx.tape_base);
  const auto* ta_tb = static_cast<const uint8_t*>(ta_ctx.tape_base);
  const bool can_tm1 = L <= 256u && tape.qg;
  const int eff_tm = can_tm1 ? 1 : 0;
  const void* q_tape = can_tm1 ? (ta_tb + ta_bt.ta_qkvg[1].offset + 2ULL * p_step) : nullptr;
  const void* g_tape = can_tm1 ? (ta_tb + ta_bt.ta_qkvg[1].offset + 3ULL * p_step) : nullptr;
  const void* bias_t_in = (L <= 256u && tape.inline_bt) ? ta_tb + ta_bt.ln_stats[3].offset : nullptr;
  if (L > 256u) {
    const int rc = tc2_w5_fuse_sm120_pt_ta_v6_bwd(
        z5, cur_dz, pt_tb + pt_bt.pt_relu_1bit.offset,
        pt_wp + PairTransSublayerLayout::kLnZ,
        pt_wp + PairTransSublayerLayout::kW1,
        pt_wp + PairTransSublayerLayout::kW2, rp.eps_pt,
        dz_a, z4, masks.seq_mask_u8,
        ta_wp + TriAttnSm80Layout::kWpF1,
        reinterpret_cast<const float*>(ta_wp + TriAttnSm80Layout::kBvecF1),
        ta_wp + TriAttnSm80Layout::kWpB1,
        ta_wp + TriAttnSm80Layout::kWb,
        ta_wp + TriAttnSm80Layout::kWo,
        reinterpret_cast<const float*>(ta_wp + TriAttnSm80Layout::kGamma),
        q_tape, ta_tb + ta_bt.ta_qkvg[1].offset, ta_tb + ta_bt.ta_qkvg[1].offset + p_step, g_tape,
        ta_tb + ta_bt.ta_bias[1].offset, ta_tb + ta_bt.ta_o[1].offset,
        reinterpret_cast<const float*>(ta_tb + ta_bt.ta_lse[1].offset),
        reinterpret_cast<const float*>(ta_tb + ta_bt.ta_st_in[1].offset),
        dz_b, ta_ctx.scratch_ptr, static_cast<size_t>(ta_ctx.scratch_bytes),
        keep3, pair_kr, static_cast<int>(L), /*ending=*/1, /*add_dz=*/0, eff_tm, ta_ctx.stream);
    return (rc == 0) ? TC2_OK : TC2_ERR_CUDA;
  } else {
    const int rc = tc2_w5_fuse_sm120_pt_ta_onchip_bwd(
        z5, cur_dz, pt_tb + pt_bt.pt_relu_1bit.offset,
        pt_wp + PairTransSublayerLayout::kLnZ,
        pt_wp + PairTransSublayerLayout::kW1,
        pt_wp + PairTransSublayerLayout::kW2, rp.eps_pt,
        dz_a, z4, masks.seq_mask_u8,
        ta_wp + TriAttnSm80Layout::kWpF1,
        reinterpret_cast<const float*>(ta_wp + TriAttnSm80Layout::kBvecF1),
        ta_wp + TriAttnSm80Layout::kWpB1,
        ta_wp + TriAttnSm80Layout::kWb,
        ta_wp + TriAttnSm80Layout::kWo,
        reinterpret_cast<const float*>(ta_wp + TriAttnSm80Layout::kGamma),
        q_tape, ta_tb + ta_bt.ta_qkvg[1].offset, ta_tb + ta_bt.ta_qkvg[1].offset + p_step, g_tape,
        ta_tb + ta_bt.ta_bias[1].offset, bias_t_in, ta_tb + ta_bt.ta_o[1].offset,
        reinterpret_cast<const float*>(ta_tb + ta_bt.ta_lse[1].offset),
        reinterpret_cast<const float*>(ta_tb + ta_bt.ta_st_in[1].offset),
        dz_b, ta_ctx.scratch_ptr, static_cast<size_t>(ta_ctx.scratch_bytes),
        keep3, pair_kr, static_cast<int>(L), /*ending=*/1, /*add_dz=*/0,
        ta_bt.db_atomic != 0u ? 1 : 0, eff_tm, ta_ctx.stream);
    return (rc == 0) ? TC2_OK : TC2_ERR_CUDA;
  }
}
#endif
#endif

// W18-4 Universal All-5-Arch HybB+ MXFP8 UE8M0 Activation Tape validation & staging helpers.
// Strictly fail-closed on fp8_tape_mode > 1, unknown tape_fmt_mask bits, T1 compression,
// or TC2_FP8_F16_ACC=1. When plan.fp8_tape_mode == 0, ZERO tape codec code executes!
inline Tc2Status mxfp8_validate_plan_and_f16_acc(
    const Tc2TapePlan& plan, const Tc2Dims& dims, const Tc2TrunkRunParams& rp,
    bool check_blocks) noexcept {
  const bool explicit_rf = (rp.run_flags & TC2_RUNFLAG_EXPLICIT) != 0u;
  const bool fp8_or_tape_req =
      (plan.fp8_tape_mode != TC2_FP8_TAPE_MODE_BF16) ||
      (explicit_rf
           ? ((rp.run_flags & (TC2_RUNFLAG_FP8 | TC2_RUNFLAG_FP8_TAPE)) != 0u)
           : (host_env_eq_1("AFM_FP8", "BC2_CUDA_FP8") || host_env_eq_1("AFM_FP8_TAPE", "TC2_TRUNK_FP8_TAPE")));
  const bool f16_acc_req =
      explicit_rf
          ? ((rp.run_flags & TC2_RUNFLAG_FP8_F16_ACC) != 0u)
          : host_env_eq_1("AFM_FP8_F16_ACC", "TC2_FP8_F16_ACC");
  if (fp8_or_tape_req && f16_acc_req) return TC2_ERR_INVALID_ARG;
  if (plan.fp8_tape_mode == TC2_FP8_TAPE_MODE_BF16) {
    for (uint32_t b = 0u; b < dims.N_blocks; ++b) {
      if (plan.blocks[b].tape_fmt_mask != 0u) return TC2_ERR_INVALID_ARG;
    }
    return TC2_OK;
  }
  if (plan.fp8_tape_mode != TC2_FP8_TAPE_MODE_HYBB_PLUS_MXFP8) {
    return TC2_ERR_INVALID_ARG;
  }
  if (check_blocks) {
    for (uint32_t b = 0u; b < dims.N_blocks; ++b) {
      const Tc2BlockTapeDesc& bt = plan.blocks[b];
      if ((bt.tape_fmt_mask & ~TC2_TAPE_FMT_MASK_ALL) != 0u) return TC2_ERR_INVALID_ARG;
      if (bt.tier_effective <= TC2_TAPE_TIER_1_CKPT_ONLY && bt.tape_fmt_mask != 0u) {
        return TC2_ERR_INVALID_ARG;
      }
      if (bt.tape_fmt_mask != compute_tape_fmt_mask(plan.fp8_tape_mode, bt.tier_effective, bt.save_mask)) {
        return TC2_ERR_INVALID_ARG;
      }
    }
  }
#if !defined(TC2_HAS_CUDA)
  return TC2_ERR_UNSUPPORTED_ARCH;
#else
  return TC2_OK;
#endif
}

#if defined(TC2_HAS_CUDA)
inline Tc2Status mxfp8_save_z_if_fmt(
    bool active, const void* z_bf16, uint8_t* tape_u8, uint64_t tape_bytes,
    Tc2TapeSlice slice, uint64_t t_elems, Tc2StreamHandle stream) noexcept {
  if (!active || slice.bytes == 0ULL) return TC2_OK;
  return tc2_trunk_mxfp8_save_z_slice(z_bf16, nullptr, nullptr, tape_u8, tape_bytes, slice, t_elems, stream);
}

inline Tc2Status mxfp8_load_z_if_fmt(
    bool active, const uint8_t* tape_u8, uint64_t tape_bytes,
    Tc2TapeSlice slice, void* dst_bf16, uint64_t t_elems, Tc2StreamHandle stream) noexcept {
  if (!active || slice.bytes == 0ULL) return TC2_OK;
  return tc2_trunk_mxfp8_load_z_slice_bf16(tape_u8, tape_bytes, slice, dst_bf16, t_elems, stream);
}

inline Tc2BlockTapeDesc mxfp8_make_tm_stage_desc(
    const Tc2BlockTapeDesc& bt, uint64_t stage_bytes,
    const Tc2TapeSlice tm_tri[2], const Tc2TapeSlice tm_st_in[2],
    const Tc2TapeSlice tm_st_out[2], const Tc2TapeSlice tm_planes[2],
    const Tc2TapeSlice tm_ps[2], const Tc2TapeSlice tm_gs[2]) noexcept {
  Tc2BlockTapeDesc sbt{};
  sbt.block_index = bt.block_index;
  sbt.block_offset = 0ULL;
  sbt.block_bytes = stage_bytes;
  sbt.save_mask = bt.save_mask;
  sbt.tm_l_pad = bt.tm_l_pad;
  sbt.ta_s_pad = bt.ta_s_pad;
  sbt.tier_effective = bt.tier_effective;
  sbt.ta_y_cols = bt.ta_y_cols;
  sbt.opm_first = bt.opm_first;
  sbt.db_atomic = bt.db_atomic;
  sbt.tape_fmt_mask = 0u;
  for (int d = 0; d < 2; ++d) {
    sbt.tm_tri[d] = tm_tri[d];
    sbt.tm_st_in[d] = tm_st_in[d];
    sbt.tm_st_out[d] = tm_st_out[d];
    sbt.tm_planes[d] = tm_planes[d];
    sbt.tm_ps[d] = tm_ps[d];
    sbt.tm_gs[d] = tm_gs[d];
  }
  return sbt;
}

inline Tc2Status mxfp8_commit_tm_stage_to_tape(
    const Tc2BlockTapeDesc& bt, const Tc2BlockTapeDesc& sbt,
    const uint8_t* stage_base, uint8_t* tape_u8, uint64_t tape_bytes,
    Tc2StreamHandle stream) noexcept {
  if (!stage_base || !tape_u8) return TC2_ERR_INVALID_ARG;
  const bool mx_tri = (bt.tape_fmt_mask & TC2_TAPE_FMT_TM_TRI) != 0u;
  const bool mx_pl = (bt.tape_fmt_mask & TC2_TAPE_FMT_TM_PLANES) != 0u;
  auto check_dst = [&](const Tc2TapeSlice& s, uint64_t need) noexcept {
    return s.offset <= tape_bytes && need <= s.bytes && s.bytes <= tape_bytes - s.offset;
  };
  for (int d = 0; d < 2; ++d) {
    if (bt.tm_tri[d].bytes > 0ULL && sbt.tm_tri[d].bytes > 0ULL) {
      if (mx_tri) {
        const uint64_t ne = sbt.tm_tri[d].bytes / 2ULL;
        if (!check_dst(bt.tm_tri[d], tc2_mxfp8_elems_total_bytes(ne))) return TC2_ERR_INVALID_ARG;
        const Tc2Status st = tc2_trunk_mxfp8_pack_k32_soa(
            stage_base + sbt.tm_tri[d].offset, tape_u8 + bt.tm_tri[d].offset, ne, stream);
        if (st != TC2_OK) return st;
      } else {
        const Tc2Status st = tc2_trunk_copy_async(
            tape_u8 + bt.tm_tri[d].offset, stage_base + sbt.tm_tri[d].offset, bt.tm_tri[d].bytes, stream);
        if (st != TC2_OK) return st;
      }
    }
    if (bt.tm_planes[d].bytes > 0ULL && sbt.tm_planes[d].bytes > 0ULL) {
      if (mx_pl) {
        const uint64_t ne = sbt.tm_planes[d].bytes / 2ULL;
        if (!check_dst(bt.tm_planes[d], tc2_mxfp8_elems_total_bytes(ne))) return TC2_ERR_INVALID_ARG;
        const Tc2Status st = tc2_trunk_mxfp8_pack_k32_soa(
            stage_base + sbt.tm_planes[d].offset, tape_u8 + bt.tm_planes[d].offset, ne, stream);
        if (st != TC2_OK) return st;
      } else {
        const Tc2Status st = tc2_trunk_copy_async(
            tape_u8 + bt.tm_planes[d].offset, stage_base + sbt.tm_planes[d].offset, bt.tm_planes[d].bytes, stream);
        if (st != TC2_OK) return st;
      }
    }
    const Tc2TapeSlice dsts[4] = {bt.tm_st_in[d], bt.tm_st_out[d], bt.tm_ps[d], bt.tm_gs[d]};
    const Tc2TapeSlice srcs[4] = {sbt.tm_st_in[d], sbt.tm_st_out[d], sbt.tm_ps[d], sbt.tm_gs[d]};
    for (int k = 0; k < 4; ++k) {
      if (dsts[k].bytes > 0ULL) {
        if (srcs[k].bytes < dsts[k].bytes || !check_dst(dsts[k], dsts[k].bytes)) return TC2_ERR_INVALID_ARG;
        const Tc2Status st = tc2_trunk_copy_async(
            tape_u8 + dsts[k].offset, stage_base + srcs[k].offset, dsts[k].bytes, stream);
        if (st != TC2_OK) return st;
      }
    }
  }
  return TC2_OK;
}

inline Tc2Status mxfp8_load_tm_tape_to_stage(
    const Tc2BlockTapeDesc& bt, const Tc2BlockTapeDesc& sbt,
    const uint8_t* tape_u8, uint64_t tape_bytes, uint8_t* stage_base,
    Tc2StreamHandle stream) noexcept {
  if (!stage_base || !tape_u8) return TC2_ERR_INVALID_ARG;
  const bool mx_tri = (bt.tape_fmt_mask & TC2_TAPE_FMT_TM_TRI) != 0u;
  const bool mx_pl = (bt.tape_fmt_mask & TC2_TAPE_FMT_TM_PLANES) != 0u;
  auto check_src = [&](const Tc2TapeSlice& s, uint64_t need) noexcept {
    return s.offset <= tape_bytes && need <= s.bytes && s.bytes <= tape_bytes - s.offset;
  };
  for (int d = 0; d < 2; ++d) {
    if (bt.tm_tri[d].bytes > 0ULL && sbt.tm_tri[d].bytes > 0ULL) {
      if (mx_tri) {
        const uint64_t ne = sbt.tm_tri[d].bytes / 2ULL;
        if (!check_src(bt.tm_tri[d], tc2_mxfp8_elems_total_bytes(ne))) return TC2_ERR_INVALID_ARG;
        const Tc2Status st = tc2_trunk_mxfp8_unpack_k32_soa(
            tape_u8 + bt.tm_tri[d].offset, stage_base + sbt.tm_tri[d].offset, ne, stream);
        if (st != TC2_OK) return st;
      } else {
        const Tc2Status st = tc2_trunk_copy_async(
            stage_base + sbt.tm_tri[d].offset, tape_u8 + bt.tm_tri[d].offset, bt.tm_tri[d].bytes, stream);
        if (st != TC2_OK) return st;
      }
    }
    if (bt.tm_planes[d].bytes > 0ULL && sbt.tm_planes[d].bytes > 0ULL) {
      if (mx_pl) {
        const uint64_t ne = sbt.tm_planes[d].bytes / 2ULL;
        if (!check_src(bt.tm_planes[d], tc2_mxfp8_elems_total_bytes(ne))) return TC2_ERR_INVALID_ARG;
        const Tc2Status st = tc2_trunk_mxfp8_unpack_k32_soa(
            tape_u8 + bt.tm_planes[d].offset, stage_base + sbt.tm_planes[d].offset, ne, stream);
        if (st != TC2_OK) return st;
      } else {
        const Tc2Status st = tc2_trunk_copy_async(
            stage_base + sbt.tm_planes[d].offset, tape_u8 + bt.tm_planes[d].offset, bt.tm_planes[d].bytes, stream);
        if (st != TC2_OK) return st;
      }
    }
    const Tc2TapeSlice srcs[4] = {bt.tm_st_in[d], bt.tm_st_out[d], bt.tm_ps[d], bt.tm_gs[d]};
    const Tc2TapeSlice dsts[4] = {sbt.tm_st_in[d], sbt.tm_st_out[d], sbt.tm_ps[d], sbt.tm_gs[d]};
    for (int k = 0; k < 4; ++k) {
      if (srcs[k].bytes > 0ULL) {
        if (dsts[k].bytes < srcs[k].bytes || !check_src(srcs[k], srcs[k].bytes)) return TC2_ERR_INVALID_ARG;
        const Tc2Status st = tc2_trunk_copy_async(
            stage_base + dsts[k].offset, tape_u8 + srcs[k].offset, srcs[k].bytes, stream);
        if (st != TC2_OK) return st;
      }
    }
  }
  return TC2_OK;
}

inline Tc2Status mxfp8_run_ta_fwd(
    const Tc2ArchOps* ops, const Tc2TriAttnFwdArgs* args, bool olse_only,
    uint8_t* stage_base, uint64_t stage_bytes, const FwdStageLayout& fsl) noexcept {
  if (!ops || !args || !args->ctx || !args->dims || !args->weights || !args->tape ||
      !args->ctx->tape_base || !stage_base) {
    return TC2_ERR_INVALID_ARG;
  }
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const Tc2Status ws = ensure_w4_warmed_once(dev, args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = args->dims->L;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t o_elems = T * 128ULL;
  const uint64_t o_raw_b = o_elems * 2ULL;
  const uint64_t o_mx_b = tc2_mxfp8_elems_total_bytes(o_elems);
  const int idx = args->ending ? 1 : 0;
  const Tc2BlockTapeDesc& bt = *args->tape;
  auto* tb = static_cast<uint8_t*>(args->ctx->tape_base);
  if (bt.ta_o[idx].offset > args->ctx->tape_bytes || bt.ta_o[idx].bytes < o_mx_b ||
      bt.ta_o[idx].bytes > args->ctx->tape_bytes - bt.ta_o[idx].offset) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  if (fsl.ta_o_stage.bytes >= o_raw_b) {
    void* o_stage = stage_base + fsl.ta_o_stage.offset;
    if (olse_only) {
      return tc2_w8_sm90a_triattn_fwd_olse(args, o_stage);
    }
    const uint64_t bias_b = 4ULL * static_cast<uint64_t>(L) * ((L + 7u) & ~7u) * 2ULL;
    const uint64_t lse_b = 4ULL * static_cast<uint64_t>(L) * ((L + 3u) & ~3u) * 4ULL;
    if (L >= 128u && L <= 2048u && sm90_ta_w8_enabled() &&
        (L != 208u || sm90_ta_w8_208_enabled()) &&
        bt.ta_bias[idx].bytes >= bias_b && bt.ta_lse[idx].bytes >= lse_b) {
      return tc2_w8_sm90a_triattn_fwd_mxfp8(args, o_stage);
    }
    if (L >= 64u && L <= 256u && (L & 7u) == 0u) {
      if (bt.ta_qkvg[idx].bytes < 4ULL * o_raw_b || bt.ta_bias[idx].bytes < 4ULL * T * 2ULL ||
          bt.ta_lse[idx].bytes < 4ULL * T * 4ULL) {
        return TC2_ERR_INVALID_ARG;
      }
      W5Bump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0ULL};
      int* flags_ws = sc.take<int>(2ULL);
      int* any_live_ws = sc.take<int>(1ULL);
      if (!flags_ws || !any_live_ws) return TC2_ERR_OOM;
      const auto* wp = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
      using TW = TriAttnSm90Layout;
      uint8_t* qp = tb + bt.ta_qkvg[idx].offset;
      const int rc = tc2_w41a_ta_fwd(
          static_cast<int>(L), args->eps, idx, args->add_residual ? 1 : 0, /*save_mode=*/2, /*fwd_mode=*/2,
          args->z_in.ptr, seq_mask,
          wp + TW::kW4, wp + TW::kWb16,
          reinterpret_cast<const float*>(wp + TW::kWbF32),
          reinterpret_cast<const float*>(wp + TW::kGbF32),
          reinterpret_cast<const float*>(wp + TW::kBoF32),
          wp + TW::kWo,
          reinterpret_cast<const float*>(wp + TW::kGamma),
          reinterpret_cast<const float*>(wp + TW::kBeta),
          args->keep_u8, args->keep_rate_ptr,
          nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f, 0,
          qp, qp + o_raw_b, qp + 2ULL * o_raw_b, qp + 3ULL * o_raw_b,
          tb + bt.ta_bias[idx].offset, o_stage,
          reinterpret_cast<float*>(tb + bt.ta_lse[idx].offset),
          flags_ws, any_live_ws, args->z_out.ptr, args->ctx->stream);
      if (rc != 0) return static_cast<Tc2Status>(rc);
      return tc2_trunk_mxfp8_pack_k32_soa(o_stage, tb + bt.ta_o[idx].offset, o_elems, args->ctx->stream);
    }
  }
#else
  const bool cols_512 = (bt.ta_y_cols != 520u);
  const bool db_atomic_ok = (bt.db_atomic != 0u);
  if (fsl.ta_o_stage.bytes >= o_raw_b && cols_512 && L >= 64u && L <= 1920u) {
    void* o_stage = stage_base + fsl.ta_o_stage.offset;
    const auto* wp = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
    const uint64_t p_step = align256(o_raw_b);
    const uint64_t b_bytes = 4ULL * T * 2ULL;
    const uint64_t lse_b = 4ULL * T * 4ULL;
    const uint64_t st_b = 2ULL * T * 4ULL;
    if (bt.ta_lse[idx].bytes < lse_b || bt.ta_st_in[idx].bytes < st_b) return TC2_ERR_INVALID_ARG;
    float* lse_buf = reinterpret_cast<float*>(tb + bt.ta_lse[idx].offset);
    float* stats = reinterpret_cast<float*>(tb + bt.ta_st_in[idx].offset);
    if (olse_only) {
      const uint64_t tmp_need = 2ULL * p_step + align256(b_bytes);
      if (!args->ctx->scratch_ptr || args->ctx->scratch_bytes <= tmp_need) return TC2_ERR_OOM;
      auto* sc = static_cast<uint8_t*>(args->ctx->scratch_ptr);
      const int rc = tc2_trunk_sm120a_ta_v6_fwd_cabi(
          args->z_in.ptr, seq_mask,
          wp + TriAttnSm80Layout::kWpF1,
          reinterpret_cast<const float*>(wp + TriAttnSm80Layout::kBvecF1),
          wp + TriAttnSm80Layout::kWo, wp + TriAttnSm80Layout::kBoBf16, nullptr,
          args->z_out.ptr, stats,
          nullptr, sc, sc + p_step, nullptr, sc + 2ULL * p_step, nullptr,
          o_stage, lse_buf, args->keep_u8, args->keep_rate_ptr,
          sc + tmp_need, static_cast<size_t>(args->ctx->scratch_bytes - tmp_need),
          static_cast<int>(L), idx, args->eps, /*save_for_bwd=*/1, args->add_residual ? 1 : 0,
          dev, args->ctx->stream);
      if (rc != 0) return map_w4_cuda_err(rc);
      return tc2_trunk_mxfp8_pack_k32_soa(o_stage, tb + bt.ta_o[idx].offset, o_elems, args->ctx->stream);
    }
    const bool use_v6 = db_atomic_ok && !v7_bw_ta_legacy_enabled() &&
                        (L > 256u || v7_bw_ta_v6_small_enabled());
    if (use_v6 || L <= 256u) {
      const auto& sq = bt.ta_qkvg[idx];
      const auto& sb = bt.ta_bias[idx];
      const uint8_t rsv = args->reserved;
      int req_tm = 1;
      bool req_bt = false;
      if ((rsv & 0x01u) != 0u) {
        req_tm = static_cast<int>((rsv >> 1) & 0x03u);
        req_bt = (rsv & 0x08u) != 0u;
      } else if (!use_v6) {
        req_tm = sm120_ta_tape_mode_env();
        req_bt = sm120_ta_inline_bt_env();
      }
      const int eff_tm = use_v6
                             ? ((req_tm > 0 && sq.bytes >= 4ULL * p_step) ? 1 : 0)
                             : ((L <= 256u && req_tm > 0 && sq.bytes >= 4ULL * p_step) ? req_tm : 0);
      if (sq.bytes < (eff_tm > 0 ? 4ULL * p_step : 2ULL * p_step) || sb.bytes < b_bytes) {
        return TC2_ERR_INVALID_ARG;
      }
      void* k_buf = tb + sq.offset;
      void* v_buf = tb + sq.offset + p_step;
      void* q_buf = (eff_tm > 0) ? static_cast<void*>(tb + sq.offset + 2ULL * p_step) : nullptr;
      void* g_buf = (eff_tm > 0) ? static_cast<void*>(tb + sq.offset + 3ULL * p_step) : nullptr;
      void* bias_buf = tb + sb.offset;
      const auto& sbt = bt.ln_stats[2 + idx];
      const bool want_bt = (use_v6 || L <= 256u) && req_bt &&
                           ((bt.save_mask & TC2_SAVE_LN_STATS) != 0u) && sbt.bytes >= b_bytes;
      void* bias_t_buf = want_bt ? static_cast<void*>(tb + sbt.offset) : nullptr;
      const int rc = use_v6
                         ? tc2_trunk_sm120a_ta_v6_fwd_cabi(
                               args->z_in.ptr, seq_mask,
                               wp + TriAttnSm80Layout::kWpF1,
                               reinterpret_cast<const float*>(wp + TriAttnSm80Layout::kBvecF1),
                               wp + TriAttnSm80Layout::kWo, wp + TriAttnSm80Layout::kBoBf16, nullptr,
                               args->z_out.ptr, stats,
                               q_buf, k_buf, v_buf, g_buf, bias_buf, bias_t_buf, o_stage, lse_buf,
                               args->keep_u8, args->keep_rate_ptr,
                               args->ctx->scratch_ptr, static_cast<size_t>(args->ctx->scratch_bytes),
                               static_cast<int>(L), idx, args->eps, /*save_for_bwd=*/1,
                               args->add_residual ? 1 : 0, dev, args->ctx->stream)
                         : tc2_sm120a_triattn_onchip_fwd_cabi(
                               args->z_in.ptr, seq_mask,
                               wp + TriAttnSm80Layout::kWpF1,
                               reinterpret_cast<const float*>(wp + TriAttnSm80Layout::kBvecF1),
                               wp + TriAttnSm80Layout::kWo, wp + TriAttnSm80Layout::kBoBf16, nullptr,
                               args->z_out.ptr, stats,
                               q_buf, k_buf, v_buf, g_buf, bias_buf, bias_t_buf, o_stage, lse_buf,
                               nullptr, nullptr, nullptr, nullptr, args->eps, 0,
                               args->keep_u8, args->keep_rate_ptr,
                               args->ctx->scratch_ptr, static_cast<size_t>(args->ctx->scratch_bytes),
                               static_cast<int>(L), idx, args->eps, /*save_for_bwd=*/1,
                               args->add_residual ? 1 : 0, /*fwd_mode=*/0, eff_tm, args->ctx->stream);
      if (rc != 0) return map_w4_cuda_err(rc);
      return tc2_trunk_mxfp8_pack_k32_soa(o_stage, tb + bt.ta_o[idx].offset, o_elems, args->ctx->stream);
    }
  }
#endif
  // Fallback staging for tiny L<64 or non-raw-CABI TriAttn paths.
  if (olse_only || fsl.ta_fb_o.bytes < o_raw_b) return TC2_ERR_UNSUPPORTED_ARCH;
  Tc2ExecContext sctx = *args->ctx;
  sctx.tape_base = stage_base;
  sctx.tape_bytes = stage_bytes;
  Tc2BlockTapeDesc sbt{};
  sbt.block_index = bt.block_index;
  sbt.block_bytes = stage_bytes;
  sbt.save_mask = bt.save_mask;
  sbt.tm_l_pad = bt.tm_l_pad;
  sbt.ta_s_pad = bt.ta_s_pad;
  sbt.tier_effective = bt.tier_effective;
  sbt.ta_y_cols = bt.ta_y_cols;
  sbt.opm_first = bt.opm_first;
  sbt.db_atomic = bt.db_atomic;
  sbt.ta_o[idx] = fsl.ta_fb_o;
  sbt.ta_lse[idx] = fsl.ta_fb_lse;
  sbt.ta_st_in[idx] = fsl.ta_fb_st_in;
  sbt.ta_qkvg[idx] = fsl.ta_fb_qkvg;
  sbt.ta_bias[idx] = fsl.ta_fb_bias;
  Tc2TriAttnFwdArgs fa = *args;
  fa.ctx = &sctx;
  fa.tape = &sbt;
  const Tc2Status st = ops->triattn_fwd(&fa);
  if (st != TC2_OK) return st;
  const uint64_t fb_elems = fsl.ta_fb_o.bytes / 2ULL;
  if (bt.ta_o[idx].bytes < tc2_mxfp8_elems_total_bytes(fb_elems)) return TC2_ERR_INVALID_ARG;
  const Tc2Status pst = tc2_trunk_mxfp8_pack_k32_soa(
      stage_base + fsl.ta_fb_o.offset, tb + bt.ta_o[idx].offset, fb_elems, args->ctx->stream);
  if (pst != TC2_OK) return pst;
  const Tc2TapeSlice dsts[4] = {bt.ta_lse[idx], bt.ta_st_in[idx], bt.ta_qkvg[idx], bt.ta_bias[idx]};
  const Tc2TapeSlice srcs[4] = {fsl.ta_fb_lse, fsl.ta_fb_st_in, fsl.ta_fb_qkvg, fsl.ta_fb_bias};
  for (int k = 0; k < 4; ++k) {
    if (dsts[k].bytes > 0ULL) {
      const Tc2Status cp = tc2_trunk_copy_async(
          tb + dsts[k].offset, stage_base + srcs[k].offset, dsts[k].bytes, args->ctx->stream);
      if (cp != TC2_OK) return cp;
    }
  }
  return TC2_OK;
}

inline Tc2Status mxfp8_run_ta_bwd(
    const Tc2ArchOps* ops, const Tc2TriAttnBwdArgs* args, bool olse_only,
    const Tc2ExecContext* olse_ctx, const Tc2BlockTapeDesc* olse_bt,
    uint8_t* persistent_base, const PersistentLayout& pl) noexcept {
  if (!ops || !args || !args->ctx || !args->dims || !args->weights || !args->tape || !persistent_base) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2ExecContext* octx = olse_only ? olse_ctx : args->ctx;
  const Tc2BlockTapeDesc* obt = olse_only ? olse_bt : args->tape;
  if (!octx || !obt || !octx->tape_base) return TC2_ERR_INVALID_ARG;
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const Tc2Status ws = ensure_w4_warmed_once(dev, args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = args->dims->L;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t o_elems = T * 128ULL;
  const uint64_t o_raw_b = o_elems * 2ULL;
  const uint64_t o_mx_b = tc2_mxfp8_elems_total_bytes(o_elems);
  const int idx = args->ending ? 1 : 0;
  const auto* otb = static_cast<const uint8_t*>(octx->tape_base);
  if (obt->ta_o[idx].offset > octx->tape_bytes || obt->ta_o[idx].bytes < o_mx_b ||
      obt->ta_o[idx].bytes > octx->tape_bytes - obt->ta_o[idx].offset) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  if (pl.ta_o_stage.bytes >= o_raw_b) {
    void* o_stage = persistent_base + pl.ta_o_stage.offset;
    if (olse_only) {
      return tc2_w8_sm90a_triattn_bwd_olse(args, olse_ctx, olse_bt, o_stage);
    }
    const uint64_t bias_b = 4ULL * static_cast<uint64_t>(L) * ((L + 7u) & ~7u) * 2ULL;
    const uint64_t lse_b = 4ULL * static_cast<uint64_t>(L) * ((L + 3u) & ~3u) * 4ULL;
    if (L >= 128u && L <= 2048u && sm90_ta_w8_enabled() &&
        (L != 208u || sm90_ta_w8_208_enabled()) &&
        obt->ta_bias[idx].bytes >= bias_b && obt->ta_lse[idx].bytes >= lse_b) {
      return tc2_w8_sm90a_triattn_bwd_mxfp8(args, o_stage);
    }
    if (L >= 64u && L <= 256u && (L & 7u) == 0u) {
      if (obt->ta_qkvg[idx].bytes < 4ULL * o_raw_b || obt->ta_bias[idx].bytes < 4ULL * T * 2ULL ||
          obt->ta_lse[idx].bytes < 4ULL * T * 4ULL) {
        return TC2_ERR_INVALID_ARG;
      }
      const Tc2Status ust = tc2_trunk_mxfp8_unpack_k32_soa(
          otb + obt->ta_o[idx].offset, o_stage, o_elems, args->ctx->stream);
      if (ust != TC2_OK) return ust;
      W5Bump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0ULL};
      const uint64_t lse_elems = 4ULL * T;
      void* dO_ws = sc.take<uint16_t>(o_elems);
      float* dbias_ws = sc.take<float>(lse_elems);
      void* dG_ws = sc.take<uint16_t>(o_elems);
      void* dq_ws = sc.take<uint16_t>(o_elems);
      void* dk_ws = sc.take<uint16_t>(o_elems);
      void* dv_ws = sc.take<uint16_t>(o_elems);
      float* delta_ws = sc.take<float>(lse_elems);
      if (!dO_ws || !dbias_ws || !dG_ws || !dq_ws || !dk_ws || !dv_ws || !delta_ws) return TC2_ERR_OOM;
      const auto* wp = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
      using TW = TriAttnSm90Layout;
      auto* qp = const_cast<uint8_t*>(otb + obt->ta_qkvg[idx].offset);
      const int bwd_mode = (L == 200u) ? 8 : 6;
      const int rc = tc2_w41a_ta_bwd(
          static_cast<int>(L), args->eps, idx, args->add_residual ? 1 : 0,
          args->cotangent.add_dz ? 1 : 0, bwd_mode,
          args->z_in.ptr, args->dz_out.ptr, seq_mask,
          wp + TW::kW4, wp + TW::kWb16,
          reinterpret_cast<const float*>(wp + TW::kWbF32),
          reinterpret_cast<const float*>(wp + TW::kGbF32),
          reinterpret_cast<const float*>(wp + TW::kBoF32),
          wp + TW::kWo,
          reinterpret_cast<const float*>(wp + TW::kGamma),
          reinterpret_cast<const float*>(wp + TW::kBeta),
          args->keep_u8, args->keep_rate_ptr,
          qp, qp + o_raw_b, qp + 2ULL * o_raw_b, qp + 3ULL * o_raw_b,
          otb + obt->ta_bias[idx].offset, o_stage,
          reinterpret_cast<const float*>(otb + obt->ta_lse[idx].offset),
          dO_ws, dG_ws, dq_ws, dk_ws, dv_ws, delta_ws, dbias_ws,
          args->dz_in.ptr, args->ctx->stream);
      return static_cast<Tc2Status>(rc);
    }
  }
#else
  const bool cols_512 = (obt->ta_y_cols != 520u);
  const bool db_atomic_ok = (obt->db_atomic != 0u);
  if (pl.ta_o_stage.bytes >= o_raw_b && cols_512 && L >= 64u && L <= 1920u) {
    void* o_stage = persistent_base + pl.ta_o_stage.offset;
    const Tc2Status ust = tc2_trunk_mxfp8_unpack_k32_soa(
        otb + obt->ta_o[idx].offset, o_stage, o_elems, args->ctx->stream);
    if (ust != TC2_OK) return ust;
    const auto* wp = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
    const uint64_t p_step = align256(o_raw_b);
    const uint64_t b_bytes = 4ULL * T * 2ULL;
    const uint64_t lse_b = 4ULL * T * 4ULL;
    const uint64_t st_b = 2ULL * T * 4ULL;
    if (obt->ta_lse[idx].bytes < lse_b || obt->ta_st_in[idx].bytes < st_b) return TC2_ERR_INVALID_ARG;
    const auto* lse_ptr = reinterpret_cast<const float*>(otb + obt->ta_lse[idx].offset);
    const auto* st_ptr = reinterpret_cast<const float*>(otb + obt->ta_st_in[idx].offset);
    if (olse_only) {
      const auto* rtb = static_cast<const uint8_t*>(args->ctx->tape_base);
      const auto& sq = args->tape->ta_qkvg[idx];
      const auto& sb = args->tape->ta_bias[idx];
      if (!rtb || sq.bytes < 4ULL * p_step || sb.bytes < b_bytes) return TC2_ERR_INVALID_ARG;
      const int rc = tc2_trunk_sm120a_ta_v6_bwd_cabi(
          args->z_in.ptr, args->dz_out.ptr, seq_mask,
          wp + TriAttnSm80Layout::kWpF1,
          reinterpret_cast<const float*>(wp + TriAttnSm80Layout::kBvecF1),
          wp + TriAttnSm80Layout::kWpB1, wp + TriAttnSm80Layout::kWb,
          wp + TriAttnSm80Layout::kWo,
          reinterpret_cast<const float*>(wp + TriAttnSm80Layout::kGamma),
          rtb + sq.offset + 2ULL * p_step, rtb + sq.offset, rtb + sq.offset + p_step,
          rtb + sq.offset + 3ULL * p_step, rtb + sb.offset, nullptr, o_stage, lse_ptr, st_ptr,
          args->dz_in.ptr, args->ctx->scratch_ptr, static_cast<size_t>(args->ctx->scratch_bytes),
          args->keep_u8, args->keep_rate_ptr,
          static_cast<int>(L), idx, args->add_residual ? 1 : 0, args->cotangent.add_dz ? 1 : 0,
          /*tape_mode=*/1, args->ctx->stream);
      return map_w4_cuda_err(rc);
    }
    const bool use_v6 = db_atomic_ok && !v7_bw_ta_legacy_enabled() &&
                        (L > 256u || v7_bw_ta_v6_small_enabled());
    if (use_v6 || L <= 256u) {
      const auto& sq = obt->ta_qkvg[idx];
      const auto& sb = obt->ta_bias[idx];
      const uint8_t rsv = args->reserved[0];
      int req_tm = 1;
      bool req_bt = false;
      if ((rsv & 0x01u) != 0u) {
        req_tm = static_cast<int>((rsv >> 1) & 0x03u);
        req_bt = (rsv & 0x08u) != 0u;
      } else if (!use_v6) {
        req_tm = sm120_ta_tape_mode_env();
        req_bt = sm120_ta_inline_bt_env();
      }
      const int eff_tm = use_v6
                             ? ((req_tm > 0 && sq.bytes >= 4ULL * p_step) ? 1 : 0)
                             : ((L <= 256u && req_tm > 0 && sq.bytes >= 4ULL * p_step) ? req_tm : 0);
      if (sq.bytes < (eff_tm > 0 ? 4ULL * p_step : 2ULL * p_step) || sb.bytes < b_bytes) {
        return TC2_ERR_INVALID_ARG;
      }
      const void* k_tape = otb + sq.offset;
      const void* v_tape = otb + sq.offset + p_step;
      const void* q_tape = (eff_tm > 0) ? static_cast<const void*>(otb + sq.offset + 2ULL * p_step) : nullptr;
      const void* g_tape = (eff_tm > 0) ? static_cast<const void*>(otb + sq.offset + 3ULL * p_step) : nullptr;
      const void* bias_ptr = otb + sb.offset;
      const auto& sbt = obt->ln_stats[2 + idx];
      const bool want_bt = (use_v6 || L <= 256u) && req_bt &&
                           ((obt->save_mask & TC2_SAVE_LN_STATS) != 0u) && sbt.bytes >= b_bytes;
      const void* bias_t_in = want_bt ? static_cast<const void*>(otb + sbt.offset) : nullptr;
      const int rc = use_v6
                         ? tc2_trunk_sm120a_ta_v6_bwd_cabi(
                               args->z_in.ptr, args->dz_out.ptr, seq_mask,
                               wp + TriAttnSm80Layout::kWpF1,
                               reinterpret_cast<const float*>(wp + TriAttnSm80Layout::kBvecF1),
                               wp + TriAttnSm80Layout::kWpB1, wp + TriAttnSm80Layout::kWb,
                               wp + TriAttnSm80Layout::kWo,
                               reinterpret_cast<const float*>(wp + TriAttnSm80Layout::kGamma),
                               q_tape, k_tape, v_tape, g_tape, bias_ptr, bias_t_in, o_stage, lse_ptr, st_ptr,
                               args->dz_in.ptr, args->ctx->scratch_ptr, static_cast<size_t>(args->ctx->scratch_bytes),
                               args->keep_u8, args->keep_rate_ptr,
                               static_cast<int>(L), idx, args->add_residual ? 1 : 0, args->cotangent.add_dz ? 1 : 0,
                               eff_tm, args->ctx->stream)
                         : tc2_sm120a_triattn_onchip_bwd_cabi(
                               args->z_in.ptr, args->dz_out.ptr, seq_mask,
                               wp + TriAttnSm80Layout::kWpF1,
                               reinterpret_cast<const float*>(wp + TriAttnSm80Layout::kBvecF1),
                               wp + TriAttnSm80Layout::kWpB1, wp + TriAttnSm80Layout::kWb,
                               wp + TriAttnSm80Layout::kWo,
                               reinterpret_cast<const float*>(wp + TriAttnSm80Layout::kGamma),
                               q_tape, k_tape, v_tape, g_tape, bias_ptr, bias_t_in, o_stage, lse_ptr, st_ptr,
                               args->dz_in.ptr, args->ctx->scratch_ptr, static_cast<size_t>(args->ctx->scratch_bytes),
                               args->keep_u8, args->keep_rate_ptr,
                               static_cast<int>(L), idx, args->add_residual ? 1 : 0, args->cotangent.add_dz ? 1 : 0,
                               db_atomic_ok ? 1 : 0, eff_tm, /*dq_mode=*/0, /*dkv_mode=*/0, args->ctx->stream);
      return map_w4_cuda_err(rc);
    }
  }
#endif
  // Fallback staging for tiny L<64 or non-raw-CABI TriAttn paths.
  if (olse_only || pl.ta_fb_o.bytes < o_raw_b) return TC2_ERR_UNSUPPORTED_ARCH;
  const uint64_t fb_elems = pl.ta_fb_o.bytes / 2ULL;
  if (obt->ta_o[idx].bytes < tc2_mxfp8_elems_total_bytes(fb_elems)) return TC2_ERR_INVALID_ARG;
  const Tc2Status ust = tc2_trunk_mxfp8_unpack_k32_soa(
      otb + obt->ta_o[idx].offset, persistent_base + pl.ta_fb_o.offset, fb_elems, args->ctx->stream);
  if (ust != TC2_OK) return ust;
  const Tc2TapeSlice srcs[4] = {obt->ta_lse[idx], obt->ta_st_in[idx], obt->ta_qkvg[idx], obt->ta_bias[idx]};
  const Tc2TapeSlice dsts[4] = {pl.ta_fb_lse, pl.ta_fb_st_in, pl.ta_fb_qkvg, pl.ta_fb_bias};
  for (int k = 0; k < 4; ++k) {
    if (srcs[k].bytes > 0ULL) {
      const Tc2Status cp = tc2_trunk_copy_async(
          persistent_base + dsts[k].offset, otb + srcs[k].offset, srcs[k].bytes, args->ctx->stream);
      if (cp != TC2_OK) return cp;
    }
  }
  Tc2ExecContext sctx = *args->ctx;
  sctx.tape_base = persistent_base;
  sctx.tape_bytes = pl.replay_base;
  Tc2BlockTapeDesc sbt{};
  sbt.block_index = obt->block_index;
  sbt.block_bytes = pl.replay_base;
  sbt.save_mask = obt->save_mask;
  sbt.tm_l_pad = obt->tm_l_pad;
  sbt.ta_s_pad = obt->ta_s_pad;
  sbt.tier_effective = obt->tier_effective;
  sbt.ta_y_cols = obt->ta_y_cols;
  sbt.opm_first = obt->opm_first;
  sbt.db_atomic = obt->db_atomic;
  sbt.ta_o[idx] = pl.ta_fb_o;
  sbt.ta_lse[idx] = pl.ta_fb_lse;
  sbt.ta_st_in[idx] = pl.ta_fb_st_in;
  sbt.ta_qkvg[idx] = pl.ta_fb_qkvg;
  sbt.ta_bias[idx] = pl.ta_fb_bias;
  Tc2TriAttnBwdArgs ba = *args;
  ba.ctx = &sctx;
  ba.tape = &sbt;
  return ops->triattn_bwd(&ba);
}
#endif

Tc2Status run_full_evo_block_fwd(
    const Tc2ArchOps* ops,
    const Tc2ExecContext& sub_ctx,
    const Tc2Dims& dims,
    const Tc2MaskViews& masks,
    const Tc2BlockWeightOffsets& bw,
    const Tc2BlockTapeDesc& bt,
    const Tc2TrunkRunParams& rp,
    uint32_t b,
    bool use_drop,
    const uint8_t* keep_main_msa_u8,
    const uint8_t* keep_main_pair_u8,
    const float* msa_kr_f32,
    const float* pair_kr_f32,
    const void* m0, const void* z0,
    void* m1, void* m2, void* m3,
    void* z1, void* z2, void* z3, void* z4, void* z5, void*& z6,
    bool save_opm, bool save_mt_1bit, bool save_tm0, bool save_tm1,
    bool save_ta0, bool save_ta1, bool save_pt,
    int prof_phase = -1, bool pt_skip_out = false, ProfSession* prof_sess = nullptr,
    bool is_sm90 = false, float* tm_seam_ptr = nullptr,
    bool auth_z_tape = false, bool auth_m_tape = false,
    const Tc2BlockTapeDesc* mt_out_tape = nullptr,
    bool fp8_tm_ok = false, bool fp8_pt_ok = false, int fp8_f16_acc = 1,
    int ta_tape_mode = -1, int ta_inline_bt = -1,
    bool save_ta_olse_only = false,
    bool mr_cache_allow = false,
    void* tri_o_override = nullptr,
    void* tri_i_override = nullptr,
    uint8_t* fwd_stage_base = nullptr,
    uint64_t fwd_stage_bytes = 0ULL,
    const FwdStageLayout* fwd_fsl = nullptr) {
#if !(defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100))
  (void)tri_o_override; (void)tri_i_override;
#endif
#if !defined(TC2_HAS_CUDA)
  (void)fwd_stage_base; (void)fwd_stage_bytes; (void)fwd_fsl;
#endif
  const uint32_t L = dims.L;
  const uint32_t S = dims.N_msa;
  const uint32_t Cz = dims.C_z;
  const uint32_t Cm = dims.C_m;
  const uint8_t* msa_keep = use_drop ? msa_keep_ptr(keep_main_msa_u8, b, L, Cm) : nullptr;
  const float* msa_kr = use_drop ? msa_kr_f32 : nullptr;
  const float* pair_kr = use_drop ? pair_kr_f32 : nullptr;
  const bool prof = (prof_sess != nullptr) && prof_sess->active() && (prof_phase >= 0);
  const int bi = static_cast<int>(b);

  auto do_opm = [&](const void* m_src, const void* z_src, void* z_dst) -> Tc2Status {
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 0, bi, 0);
    Tc2OpmFwdArgs a{};
    a.ctx = &sub_ctx; a.dims = &dims; a.masks = &masks;
    a.weights = &bw.opm; a.tape = (save_opm || auth_z_tape) ? &bt : nullptr;
    a.m_in = make_const_msa_view(m_src, S, L, Cm);
    a.z_in = make_const_pair_view(z_src, L, Cz);
    a.z_out = make_pair_view(z_dst, L, Cz);
    a.eps = rp.eps_msa; a.add_residual = 1; a.save_for_bwd = save_opm ? 1 : 0;
    const Tc2Status st = ops->opm_fwd(&a);
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 0, bi, 1);
    return st;
  };
  auto do_msa_stack = [&](const void* z_bias, const void* m_src) -> Tc2Status {
    {
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 1, bi, 0);
      Tc2MsaRowFwdArgs a{};
      a.ctx = &sub_ctx; a.dims = &dims; a.masks = &masks;
      a.weights = &bw.msa_row; a.tape = auth_m_tape ? &bt : nullptr;
      a.m_in = make_const_msa_view(m_src, S, L, Cm);
      a.z_in = make_const_pair_view(z_bias, L, Cz);
      a.m_out = make_msa_view(m1, S, L, Cm);
      a.keep_u8 = msa_keep; a.keep_rate_ptr = msa_kr;
      a.eps = rp.eps_msa; a.add_residual = 1; a.save_for_bwd = 0;
#if defined(TC2_HAS_CUDA)
      void* mr_pb_c = nullptr; void* mr_q_c = nullptr;
      uint64_t mr_pb_cb = 0ULL, mr_q_cb = 0ULL;
      const bool use_mrc = mr_cache_allow && auth_z_tape && auth_m_tape &&
                           mr_cache_ops_eligible(ops) &&
                           mr_cache_ptrs_for_block(
                               bt, dims, static_cast<uint8_t*>(sub_ctx.tape_base),
                               sub_ctx.tape_bytes, auth_z_tape, auth_m_tape,
                               &mr_pb_c, &mr_q_c, &mr_pb_cb, &mr_q_cb);
      Tc2Status st = TC2_OK;
      if (use_mrc) {
        st = ensure_w4_warmed_once(static_cast<int>(sub_ctx.device_ordinal), sub_ctx.stream);
        if (st == TC2_OK) {
          st = tc2_trunk_mr_v2_fwd_ex(&a, nullptr, 0ULL, mr_pb_c, mr_pb_cb, mr_q_c, mr_q_cb);
        }
      } else {
        st = ops->msa_row_fwd(&a);
      }
#else
      (void)mr_cache_allow;
      const Tc2Status st = ops->msa_row_fwd(&a);
#endif
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 1, bi, 1);
      if (st != TC2_OK) return st;
    }
    {
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 2, bi, 0);
      Tc2MsaColFwdArgs a{};
      a.ctx = &sub_ctx; a.dims = &dims; a.masks = &masks;
      a.weights = &bw.msa_col; a.tape = auth_m_tape ? &bt : nullptr;
      a.m_in = make_const_msa_view(m1, S, L, Cm);
      a.m_out = make_msa_view(m2, S, L, Cm);
      a.eps = rp.eps_msa; a.add_residual = 1; a.save_for_bwd = 0; a.is_global = 0;
      const Tc2Status st = ops->msa_col_fwd(&a);
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 2, bi, 1);
      if (st != TC2_OK) return st;
    }
    {
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 3, bi, 0);
      Tc2MsaTransFwdArgs a{};
      a.ctx = &sub_ctx; a.dims = &dims; a.masks = &masks;
      a.weights = &bw.msa_trans;
      a.tape = mt_out_tape ? mt_out_tape : (save_mt_1bit ? &bt : nullptr);
      a.m_in = make_const_msa_view(m2, S, L, Cm);
      a.m_out = make_msa_view(m3, S, L, Cm);
      a.eps = rp.eps_msa; a.add_residual = 1; a.save_for_bwd = save_mt_1bit ? 1 : 0;
      const Tc2Status st = ops->msa_trans_fwd(&a);
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 3, bi, 1);
      return st;
    }
  };

  const uint64_t seam_rows = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
#if defined(TC2_HAS_CUDA)
  const bool mx_z0 = auth_z_tape && ((bt.tape_fmt_mask & TC2_TAPE_FMT_Z0) != 0u);
  const bool mx_zb = auth_z_tape && ((bt.tape_fmt_mask & TC2_TAPE_FMT_Z_BOUNDS) != 0u);
  const bool mx_ta_o = ((bt.tape_fmt_mask & TC2_TAPE_FMT_TA_O) != 0u);
  const bool mx_tm_tri = ((bt.tape_fmt_mask & TC2_TAPE_FMT_TM_TRI) != 0u);
  const bool mx_tm_stage = (!fp8_tm_ok) && (save_tm0 || save_tm1) &&
                           ((bt.tape_fmt_mask & (TC2_TAPE_FMT_TM_TRI | TC2_TAPE_FMT_TM_PLANES)) != 0u);
  auto* tb_u8 = static_cast<uint8_t*>(sub_ctx.tape_base);
#endif
  if (dims.opm_first != 0u) {
    Tc2Status st = do_opm(m0, z0, z1);
    if (st != TC2_OK) return st;
#if defined(TC2_HAS_CUDA)
    st = mxfp8_save_z_if_fmt(mx_z0, z1, tb_u8, sub_ctx.tape_bytes, bt.z_bounds[0], seam_rows, sub_ctx.stream);
    if (st != TC2_OK) return st;
#endif
    st = do_msa_stack(z1, m0);
    if (st != TC2_OK) return st;
  } else {
    Tc2Status st = do_msa_stack(z0, m0);
    if (st != TC2_OK) return st;
    st = do_opm(m3, z0, z1);
    if (st != TC2_OK) return st;
#if defined(TC2_HAS_CUDA)
    st = mxfp8_save_z_if_fmt(mx_z0, z1, tb_u8, sub_ctx.tape_bytes, bt.z_bounds[0], seam_rows, sub_ctx.stream);
    if (st != TC2_OK) return st;
#endif
  }

  // Pair stack: tm_out -> tm_in -> ta_start -> ta_end -> pair_trans.
  const bool use_tm_seam = (!is_sm90) && (!fp8_tm_ok) && (tm_seam_ptr != nullptr);
  const uint8_t* keep0 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr;
  const uint8_t* keep1 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, L, Cz) : nullptr;
  const uint8_t* keep2 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 2, L, Cz) : nullptr;
  const uint8_t* keep3 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 3, L, Cz) : nullptr;
#if defined(TC2_HAS_CUDA)
  Tc2ExecContext tm_stage_ctx = sub_ctx;
  Tc2BlockTapeDesc tm_stage_bt = bt;
  if (mx_tm_stage) {
    if (!fwd_stage_base || !fwd_fsl) return TC2_ERR_INVALID_ARG;
    tm_stage_ctx.tape_base = fwd_stage_base;
    tm_stage_ctx.tape_bytes = fwd_stage_bytes;
    tm_stage_bt = mxfp8_make_tm_stage_desc(
        bt, fwd_stage_bytes, fwd_fsl->tm_tri, fwd_fsl->tm_st_in, fwd_fsl->tm_st_out,
        fwd_fsl->tm_planes, fwd_fsl->tm_ps, fwd_fsl->tm_gs);
  }
  const Tc2ExecContext* tm_ctx_p = mx_tm_stage ? &tm_stage_ctx : &sub_ctx;
  const Tc2BlockTapeDesc* tm_bt_p = mx_tm_stage ? &tm_stage_bt : &bt;
  // Guard: fused bias seam does not implement partial O+LSE saving.
  const W5BiasSeamPlan w5_seam = (fp8_tm_ok || save_ta_olse_only)
      ? W5BiasSeamPlan{false, nullptr, nullptr, sub_ctx}
      : w5_prepare_bias_seam(
            ops, sub_ctx, bt, is_sm90, L, save_tm1, save_ta0 && save_ta1,
            static_cast<uint8_t*>(sub_ctx.tape_base));
#else
  const Tc2ExecContext* tm_ctx_p = &sub_ctx;
  const Tc2BlockTapeDesc* tm_bt_p = &bt;
#endif
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  const bool use_sm90_s1 = (!fp8_tm_ok) && (save_tm0 == save_tm1) &&
      sm90_can_use_s1(ops, *tm_ctx_p, *tm_bt_p, save_tm0, w5_seam.active, L);
  if (use_sm90_s1) {
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 4, bi, 0);
    const Tc2Status st = sm90_run_tm_pair_s1_fwd(
        *tm_ctx_p, dims, masks, bw, *tm_bt_p, rp, z1, z2, z2, z3, keep0, keep1, pair_kr, save_tm0,
        tri_o_override, tri_i_override);
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 4, bi, 1);
    if (st != TC2_OK) return st;
    if (tri_o_override && tri_i_override && mx_tm_tri) {
      const uint64_t tri_ne = static_cast<uint64_t>(L) * ((static_cast<uint64_t>(L) + 7ULL) & ~7ULL) * 128ULL;
      const Tc2Status p0 = tc2_trunk_mxfp8_pack_k32_soa(tri_o_override, tb_u8 + bt.tm_tri[0].offset, tri_ne, sub_ctx.stream);
      if (p0 != TC2_OK) return p0;
      const Tc2Status p1 = tc2_trunk_mxfp8_pack_k32_soa(tri_i_override, tb_u8 + bt.tm_tri[1].offset, tri_ne, sub_ctx.stream);
      if (p1 != TC2_OK) return p1;
    }
    if (mx_tm_stage) {
      const Tc2Status cst = mxfp8_commit_tm_stage_to_tape(bt, tm_stage_bt, fwd_stage_base, tb_u8, sub_ctx.tape_bytes, sub_ctx.stream);
      if (cst != TC2_OK) return cst;
    }
    const Tc2Status sz2 = mxfp8_save_z_if_fmt(mx_zb, z2, tb_u8, sub_ctx.tape_bytes, bt.z_bounds[1], seam_rows, sub_ctx.stream);
    if (sz2 != TC2_OK) return sz2;
    const Tc2Status sz3 = mxfp8_save_z_if_fmt(mx_zb, z3, tb_u8, sub_ctx.tape_bytes, bt.z_bounds[2], seam_rows, sub_ctx.stream);
    if (sz3 != TC2_OK) return sz3;
  } else if (tri_o_override != nullptr || tri_i_override != nullptr) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  } else
#endif
#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  (void)mx_tm_tri;
  const bool use_s1_rec0 = (!fp8_tm_ok) && v7_can_use_sm120_fuse_s1_rec0(
      ops, sub_ctx, is_sm90, rp.save_for_bwd != 0u, save_tm0 || save_tm1, use_tm_seam, w5_seam.active, L);
  const bool use_s1_rec1 = (!use_s1_rec0) && (!fp8_tm_ok) && (save_tm0 && save_tm1) &&
      v8_can_use_sm120_fuse_s1_rec1(ops, *tm_ctx_p, *tm_bt_p, is_sm90, true, w5_seam.active, L);
  if (use_s1_rec0) {
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 4, bi, 0);
    const Tc2Status st = v7_run_sm120_tm_pair_s1_rec0(
        sub_ctx, dims, masks, bw, bt, rp, z1, z2, z3, tm_seam_ptr, keep0, keep1, pair_kr);
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 4, bi, 1);
    if (st != TC2_OK) return st;
  } else if (use_s1_rec1) {
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 4, bi, 0);
    const Tc2Status st = v8_run_sm120_tm_pair_s1_rec1(
        *tm_ctx_p, dims, masks, bw, *tm_bt_p, rp, z1, z2, z2, z3, keep0, keep1, pair_kr);
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 4, bi, 1);
    if (st != TC2_OK) return st;
    if (mx_tm_stage) {
      const Tc2Status cst = mxfp8_commit_tm_stage_to_tape(bt, tm_stage_bt, fwd_stage_base, tb_u8, sub_ctx.tape_bytes, sub_ctx.stream);
      if (cst != TC2_OK) return cst;
    }
    const Tc2Status sz2 = mxfp8_save_z_if_fmt(mx_zb, z2, tb_u8, sub_ctx.tape_bytes, bt.z_bounds[1], seam_rows, sub_ctx.stream);
    if (sz2 != TC2_OK) return sz2;
    const Tc2Status sz3 = mxfp8_save_z_if_fmt(mx_zb, z3, tb_u8, sub_ctx.tape_bytes, bt.z_bounds[2], seam_rows, sub_ctx.stream);
    if (sz3 != TC2_OK) return sz3;
  } else
#endif
  {
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 4, bi, 0);
    Tc2TriMulFwdArgs a{};
    a.ctx = tm_ctx_p; a.dims = &dims; a.masks = &masks;
    a.weights = &bw.trimul_out; a.tape = tm_bt_p;
    a.z_in = make_const_pair_view(z1, L, Cz);
    a.z_out = make_pair_view(z2, L, Cz);
    if (use_tm_seam) {
      a.ln_stats_out = Tc2LnStatsOut{tm_seam_ptr, seam_rows, 2ULL, 8ULL, 1u, {0u}};
    }
    a.keep_u8 = keep0;
    a.keep_rate_ptr = pair_kr;
    a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
    a.outgoing = 1; a.add_residual = 1; a.save_for_bwd = save_tm0 ? 1 : 0;
#if defined(TC2_HAS_CUDA)
    const Tc2Status st = fp8_tm_ok ? fp8_run_sm120_tm_fwd(&a, fp8_f16_acc) : ops->trimul_fwd(&a);
#else
    (void)fp8_tm_ok; (void)fp8_f16_acc;
    const Tc2Status st = ops->trimul_fwd(&a);
#endif
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 4, bi, 1);
    if (st != TC2_OK) return st;
#if defined(TC2_HAS_CUDA)
    const Tc2Status sz2 = mxfp8_save_z_if_fmt(mx_zb, z2, tb_u8, sub_ctx.tape_bytes, bt.z_bounds[1], seam_rows, sub_ctx.stream);
    if (sz2 != TC2_OK) return sz2;
#endif
  }
#if defined(TC2_HAS_CUDA)
  if (w5_seam.active && save_ta0 == save_ta1) {
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 5, bi, 0);
    Tc2Status st = w5_run_tm_in_bias(
        w5_seam, dims, masks, bw, bt, rp, z2, z3, use_tm_seam ? tm_seam_ptr : nullptr,
        keep1, pair_kr, save_tm1);
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 5, bi, 1);
    if (st != TC2_OK) return st;

    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 6, bi, 0);
    st = w5_run_ta_bias(w5_seam, 0, dims, masks, bw, bt, rp, z3, z4, keep2, pair_kr, save_ta0, ta_tape_mode, ta_inline_bt);
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 6, bi, 1);
    if (st != TC2_OK) return st;

    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 7, bi, 0);
    st = w5_run_ta_bias(w5_seam, 1, dims, masks, bw, bt, rp, z4, z5, keep3, pair_kr, save_ta1, ta_tape_mode, ta_inline_bt);
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 7, bi, 1);
    if (st != TC2_OK) return st;
  } else
#endif
  {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
    if (!use_sm90_s1)
#elif defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
    if (!use_s1_rec0 && !use_s1_rec1)
#endif
    {
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 5, bi, 0);
      Tc2TriMulFwdArgs a{};
      a.ctx = tm_ctx_p; a.dims = &dims; a.masks = &masks;
      a.weights = &bw.trimul_in; a.tape = tm_bt_p;
      a.z_in = make_const_pair_view(z2, L, Cz);
      a.z_out = make_pair_view(z3, L, Cz);
      if (use_tm_seam) {
        a.prev_ln_stats = tm_seam_ptr;
      }
      a.keep_u8 = keep1;
      a.keep_rate_ptr = pair_kr;
      a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
      a.outgoing = 0; a.add_residual = 1; a.save_for_bwd = save_tm1 ? 1 : 0;
#if defined(TC2_HAS_CUDA)
      const Tc2Status st = fp8_tm_ok ? fp8_run_sm120_tm_fwd(&a, fp8_f16_acc) : ops->trimul_fwd(&a);
#else
      const Tc2Status st = ops->trimul_fwd(&a);
#endif
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 5, bi, 1);
      if (st != TC2_OK) return st;
#if defined(TC2_HAS_CUDA)
      if (mx_tm_stage) {
        const Tc2Status cst = mxfp8_commit_tm_stage_to_tape(bt, tm_stage_bt, fwd_stage_base, tb_u8, sub_ctx.tape_bytes, sub_ctx.stream);
        if (cst != TC2_OK) return cst;
      }
      const Tc2Status sz3 = mxfp8_save_z_if_fmt(mx_zb, z3, tb_u8, sub_ctx.tape_bytes, bt.z_bounds[2], seam_rows, sub_ctx.stream);
      if (sz3 != TC2_OK) return sz3;
#endif
    }
    {
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 6, bi, 0);
      Tc2TriAttnFwdArgs a{};
      a.ctx = &sub_ctx; a.dims = &dims; a.masks = &masks;
      a.weights = &bw.triattn_start; a.tape = &bt;
      a.z_in = make_const_pair_view(z3, L, Cz);
      a.z_out = make_pair_view(z4, L, Cz);
      a.keep_u8 = keep2;
      a.keep_rate_ptr = pair_kr;
      a.eps = rp.eps_ta; a.ending = 0; a.add_residual = 1; a.save_for_bwd = (save_ta0 || save_ta_olse_only) ? 1 : 0;
      a.reserved = (ta_tape_mode >= 0 && ta_inline_bt >= 0)
                       ? ta_args_flags(ta_tape_mode, ta_inline_bt != 0)
                       : 0u;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
      const Tc2Status st =
          ((save_ta0 || save_ta_olse_only) && mx_ta_o && fwd_stage_base && fwd_fsl)
              ? mxfp8_run_ta_fwd(ops, &a, save_ta_olse_only && !save_ta0, fwd_stage_base, fwd_stage_bytes, *fwd_fsl)
              : ((save_ta_olse_only && !save_ta0) ? tc2_w8_sm90a_triattn_fwd_olse(&a) : ops->triattn_fwd(&a));
#elif defined(TC2_HAS_CUDA)
      const Tc2Status st =
          ((save_ta0 || save_ta_olse_only) && mx_ta_o && fwd_stage_base && fwd_fsl)
              ? mxfp8_run_ta_fwd(ops, &a, save_ta_olse_only && !save_ta0, fwd_stage_base, fwd_stage_bytes, *fwd_fsl)
              : ((save_ta_olse_only && !save_ta0) ? tc2_w10c_sm120a_ta_v6_fwd_olse(&a) : ops->triattn_fwd(&a));
#else
      (void)save_ta_olse_only;
      const Tc2Status st = ops->triattn_fwd(&a);
#endif
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 6, bi, 1);
      if (st != TC2_OK) return st;
#if defined(TC2_HAS_CUDA)
      const Tc2Status sz4 = mxfp8_save_z_if_fmt(mx_zb, z4, tb_u8, sub_ctx.tape_bytes, bt.z_bounds[3], seam_rows, sub_ctx.stream);
      if (sz4 != TC2_OK) return sz4;
#endif
    }
#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
    // Only fused rec0 can write z5 directly. Keep the original PT output on every bypass.
    void* z6_safe = (!auth_z_tape && !save_ta1 && !save_pt && z6 == z4) ? z5 : z6;
    if (!save_ta_olse_only && z4 != z6_safe && v8_can_use_sm120_fuse_s2(
            ops, sub_ctx, bt, is_sm90, fp8_pt_ok, false, pt_skip_out, save_ta1, save_pt, L,
            ta_tape_mode, ta_inline_bt)) {
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 7, bi, 0);
      const Tc2Status st = v8_run_sm120_ta_pt_s2(
          sub_ctx, dims, masks, bw, bt, rp, z4, z5, z6_safe, keep3, pair_kr,
          save_ta1, save_pt, ta_tape_mode, ta_inline_bt);
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 7, bi, 1);
      if (st == TC2_OK) z6 = z6_safe;
      return st;
    }
#endif
    {
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 7, bi, 0);
      Tc2TriAttnFwdArgs a{};
      a.ctx = &sub_ctx; a.dims = &dims; a.masks = &masks;
      a.weights = &bw.triattn_end; a.tape = &bt;
      a.z_in = make_const_pair_view(z4, L, Cz);
      a.z_out = make_pair_view(z5, L, Cz);
      a.keep_u8 = keep3;
      a.keep_rate_ptr = pair_kr;
      a.eps = rp.eps_ta; a.ending = 1; a.add_residual = 1; a.save_for_bwd = (save_ta1 || save_ta_olse_only) ? 1 : 0;
      a.reserved = (ta_tape_mode >= 0 && ta_inline_bt >= 0)
                       ? ta_args_flags(ta_tape_mode, ta_inline_bt != 0)
                       : 0u;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
      const Tc2Status st =
          ((save_ta1 || save_ta_olse_only) && mx_ta_o && fwd_stage_base && fwd_fsl)
              ? mxfp8_run_ta_fwd(ops, &a, save_ta_olse_only && !save_ta1, fwd_stage_base, fwd_stage_bytes, *fwd_fsl)
              : ((save_ta_olse_only && !save_ta1) ? tc2_w8_sm90a_triattn_fwd_olse(&a) : ops->triattn_fwd(&a));
#elif defined(TC2_HAS_CUDA)
      const Tc2Status st =
          ((save_ta1 || save_ta_olse_only) && mx_ta_o && fwd_stage_base && fwd_fsl)
              ? mxfp8_run_ta_fwd(ops, &a, save_ta_olse_only && !save_ta1, fwd_stage_base, fwd_stage_bytes, *fwd_fsl)
              : ((save_ta_olse_only && !save_ta1) ? tc2_w10c_sm120a_ta_v6_fwd_olse(&a) : ops->triattn_fwd(&a));
#else
      const Tc2Status st = ops->triattn_fwd(&a);
#endif
      if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 7, bi, 1);
      if (st != TC2_OK) return st;
#if defined(TC2_HAS_CUDA)
      const Tc2Status sz5 = mxfp8_save_z_if_fmt(mx_zb, z5, tb_u8, sub_ctx.tape_bytes, bt.z_bounds[4], seam_rows, sub_ctx.stream);
      if (sz5 != TC2_OK) return sz5;
#endif
    }
  }
  {
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 8, bi, 0);
    Tc2PairTransFwdArgs a{};
    a.ctx = &sub_ctx; a.dims = &dims; a.masks = &masks;
    a.weights = &bw.pair_trans; a.tape = save_pt ? &bt : nullptr;
    a.z_in = make_const_pair_view(z5, L, Cz);
    a.z_out = make_pair_view(pt_skip_out ? nullptr : z6, L, Cz);
    a.eps = rp.eps_pt; a.add_residual = pt_skip_out ? 0 : 1; a.save_for_bwd = save_pt ? 1 : 0;
    a.reserved[0] = pt_skip_out ? 1u : 0u;
#if defined(TC2_HAS_CUDA)
    const Tc2Status st = fp8_run_pt_fwd_or_fallback(ops, fp8_pt_ok, &a, fp8_f16_acc);
#else
    (void)fp8_pt_ok;
    const Tc2Status st = ops->pair_trans_fwd(&a);
#endif
    if (__builtin_expect(prof, 0)) prof_sess->rec(sub_ctx.stream, prof_phase, 8, bi, 1);
    return st;
  }
}

}  // namespace

#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
// Shared Extra-MSA (aux_evo_engine.cpp) sm_120a W8-BW-3 fusion helpers.
// Returns TC2_ERR_UNSUPPORTED_ARCH when the seam is disabled or ineligible.
Tc2Status tc2_w8_sm120_extra_tm_pair_try(
    const Tc2ArchOps* ops, const Tc2ExecContext& sa_ctx, const Tc2Dims& dims,
    const Tc2MaskViews& masks, const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt,
    float eps_tm_in, float eps_tm_out, bool save_tm,
    const void* z0, void* z1, void* z2,
    const uint8_t* keep0, const uint8_t* keep1, const float* pair_kr) {
  if (!v8_extra_fuse_enabled() || !is_sm8x_or_120_fuse_arch(sa_ctx.arch_id)) return TC2_ERR_UNSUPPORTED_ARCH;
  tc2::trunk::Tc2TrunkRunParams rp{};
  rp.eps_tm_in = eps_tm_in;
  rp.eps_tm_out = eps_tm_out;
  rp.save_for_bwd = save_tm ? 1u : 0u;
  const uint32_t L = dims.L;
  if (save_tm) {
    if (!v8_can_use_sm120_fuse_s1_rec1(ops, sa_ctx, bt, false, true, false, L)) {
      return TC2_ERR_UNSUPPORTED_ARCH;
    }
    return v8_run_sm120_tm_pair_s1_rec1(sa_ctx, dims, masks, bw, bt, rp, z0, z1, z1, z2, keep0, keep1, pair_kr);
  }
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t need = align256(T * 256ULL * 2ULL) + align256(T * 128ULL * 2ULL) + 2ULL * align256(T * 8ULL);
  if (sa_ctx.scratch_bytes < need ||
      !v7_can_use_sm120_fuse_s1_rec0(ops, sa_ctx, false, false, false, true, false, L)) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  auto* tm_seam = reinterpret_cast<float*>(
      static_cast<uint8_t*>(sa_ctx.scratch_ptr) + (need - align256(T * 8ULL)));
  Tc2ExecContext tm_ctx = sa_ctx;
  tm_ctx.scratch_bytes = need - align256(T * 8ULL);
  return v7_run_sm120_tm_pair_s1_rec0(tm_ctx, dims, masks, bw, bt, rp, z0, z1, z2, tm_seam, keep0, keep1, pair_kr);
}

Tc2Status tc2_w8_sm120_extra_ta_pt_try(
    const Tc2ArchOps* ops, const Tc2ExecContext& sa_ctx, const Tc2Dims& dims,
    const Tc2MaskViews& masks, const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt,
    float eps_ta, float eps_pt, bool save_ta, bool has_pt,
    const void* z3, void* z4, void* z5,
    const uint8_t* keep3, const float* pair_kr) {
  if (!v8_extra_fuse_enabled() || !is_sm8x_or_120_fuse_arch(sa_ctx.arch_id)) return TC2_ERR_UNSUPPORTED_ARCH;
  if (!v8_can_use_sm120_fuse_s2(ops, sa_ctx, bt, false, false, false, false, save_ta, has_pt, dims.L, -1, -1)) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  tc2::trunk::Tc2TrunkRunParams rp{};
  rp.eps_ta = eps_ta;
  rp.eps_pt = eps_pt;
  return v8_run_sm120_ta_pt_s2(
      sa_ctx, dims, masks, bw, bt, rp, z3, z4, z5, keep3, pair_kr, save_ta, has_pt, -1, -1);
}

Tc2Status tc2_w8_sm120_extra_pt_ta_try(
    const Tc2ArchOps* ops, const Tc2ExecContext& bwd_ctx, const Tc2Dims& dims,
    const Tc2MaskViews& masks, const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt,
    float eps_ta, float eps_pt,
    const void* z3, const void* z4, const void* cur_dz, void* dz4, void* dz3,
    const uint8_t* keep3, const float* pair_kr) {
  if (!v8_extra_fuse_enabled() || !is_sm8x_or_120_fuse_arch(bwd_ctx.arch_id)) return TC2_ERR_UNSUPPORTED_ARCH;
  const auto ta_tape = v8_ta_tape(bt, dims.L, -1, -1);
  if (!v8_can_use_sm120_fuse_s3(ops, bwd_ctx, bt, bt, bwd_ctx.tape_base, false, false, dims.L, ta_tape)) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  tc2::trunk::Tc2TrunkRunParams rp{};
  rp.eps_ta = eps_ta;
  rp.eps_pt = eps_pt;
  return v8_run_sm120_pt_ta_s3(
      bwd_ctx, bwd_ctx, dims, masks, bw, bt, bt, rp, z3, z4, cur_dz, dz4, dz3, keep3, pair_kr, ta_tape);
}
#endif

uint64_t compute_harness_extra_scratch_bytes(
    const Tc2Dims& dims, uint32_t mode, uint32_t arch_id) noexcept {
  uint64_t extra = 0;
  if (!compute_harness_extra_scratch_bytes_checked(
          arch_id, dims.L, dims.N_msa, mode, &extra)) {
    return 0;
  }
  return extra;
}

bool tc2_fp8_f16_acc_env_enabled() noexcept {
  const char* v = ariax_formers::afm_getenv("AFM_FP8_F16_ACC", "TC2_FP8_F16_ACC");
  return v != nullptr && v[0] == '1' && v[1] == '\0';
}

Tc2Status run_evoformer_fwd(
    const Tc2ArchOps* ops,
    const Tc2ExecContext& ctx,
    const Tc2Dims& dims,
    const Tc2MaskViews& masks,
    const Tc2TapePlan& plan,
    const Tc2TrunkRunParams& rp,
    Tc2ConstTensorView m_in,
    Tc2ConstTensorView z_in,
    const uint8_t* keep_main_msa_u8,
    const uint8_t* keep_main_pair_u8,
    const float* msa_kr_f32,
    const float* pair_kr_f32,
    Tc2TensorView m_out,
    Tc2TensorView z_out,
    void* tap_out_ptr,
    float* block_summary_ptr) {
  (void)m_in;
  (void)keep_main_msa_u8;
  (void)msa_kr_f32;
  (void)m_out;
  if (!ops || !z_in.ptr || !z_out.ptr || !masks.seq_mask_u8) {
    return TC2_ERR_INVALID_ARG;
  }
  if (dims.N_blocks == 0u || dims.N_blocks > TC2_MAX_EVOFORMER_BLOCKS ||
      plan.num_blocks > TC2_MAX_EVOFORMER_BLOCKS || dims.N_blocks > plan.num_blocks ||
      dims.C_z != 128u || dims.L == 0u || dims.L > 2048u) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2Status mx_vst = mxfp8_validate_plan_and_f16_acc(plan, dims, rp, rp.save_for_bwd != 0u);
  if (mx_vst != TC2_OK) return mx_vst;
  const bool full_evo = (rp.mode == TC2_MODE_FULL_EVO);
  if (!full_evo && rp.mode != TC2_MODE_PAIR_ONLY) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool is_deep_t0 = full_evo && (dims.N_msa >= kDeepMsaMinS);
  if (full_evo) {
    if (is_deep_t0) {
      if (!is_deep_msa_t0_shape(dims.L, dims.N_msa) ||
          rp.save_for_bwd != 0u || plan.preset_effective != TC2_TAPE_TIER_0_NONE ||
          rp.use_dropout != 0u || dims.C_m != 256u ||
          !m_in.ptr || !m_out.ptr || !masks.msa_mask_u8) {
        return TC2_ERR_INVALID_ARG;
      }
      if (!ops->trimul_fwd || !ops->triattn_fwd || !ops->pair_trans_fwd) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      }
    } else {
      if (check_full_evo_fwd_ops(ops) != TC2_OK) return TC2_ERR_UNSUPPORTED_ARCH;
      if (!m_in.ptr || !m_out.ptr || !masks.msa_mask_u8 || dims.C_m != 256u ||
          dims.N_msa == 0u || dims.N_msa > 8u) {
        return TC2_ERR_INVALID_ARG;
      }
    }
  } else {
    if (!ops->trimul_fwd || !ops->triattn_fwd) return TC2_ERR_INVALID_ARG;
  }
  if (!ctx.cublas_ws_ptr || ctx.cublas_ws_bytes < TC2_CUBLAS_WS_BYTES) {
    return TC2_ERR_INVALID_ARG;
  }
  const int32_t effective_tap =
      (rp.block_tap_idx == -1) ? static_cast<int32_t>(dims.N_blocks - 1u) : rp.block_tap_idx;
  if (effective_tap < 0 || effective_tap >= static_cast<int32_t>(dims.N_blocks)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (rp.save_for_bwd != 0u && plan.preset_effective == TC2_TAPE_TIER_0_NONE) {
    return TC2_ERR_INVALID_ARG;
  }
  uint64_t extra_need = 0;
  if (!compute_harness_extra_scratch_bytes_checked(plan.arch_id, dims.L, dims.N_msa, rp.mode, &extra_need)) {
    return TC2_ERR_OVERFLOW;
  }
  uint64_t min_scratch = 0;
  if (!CheckedOffset::checked_add(plan.peak_scratch_bytes, extra_need, &min_scratch)) {
    return TC2_ERR_OVERFLOW;
  }
  if (!ctx.scratch_ptr || ctx.scratch_bytes < min_scratch) {
    return TC2_ERR_OOM;
  }
  const bool save_mode = (rp.save_for_bwd != 0u) && (plan.preset_effective != TC2_TAPE_TIER_0_NONE);
  if (save_mode && (!ctx.tape_base || ctx.tape_bytes < plan.total_tape_bytes)) {
    return TC2_ERR_OOM;
  }
  if (plan.abi_version != TC2_TRUNK_ABI_VERSION || plan.arch_id != ctx.arch_id ||
      plan.L != dims.L || (full_evo && plan.N_msa != dims.N_msa)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (save_mode) {
    const Tc2Status vst = verify_tape_plan_cpp(plan, nullptr);
    if (vst != TC2_OK) return vst;
    for (uint32_t b = 0; b < dims.N_blocks; ++b) {
      if (full_evo && plan.blocks[b].opm_first != (dims.opm_first ? 1u : 0u)) return TC2_ERR_INVALID_ARG;
    }
  }
  const Tc2Status sh = check_slab_base(ctx);
  if (sh != TC2_OK) return sh;

  if (is_deep_t0) {
    const bool sm90_d = is_sm90_family(plan.arch_id);
#if defined(TC2_HAS_CUDA)
    const ResolvedW6Flags rf_d = resolve_w6_run_flags(
        rp.run_flags, static_cast<int>(ctx.device_ordinal), sm90_d, plan.arch_id);
    const uint8_t ta_rsv_d = ta_args_flags(rf_d.ta_tape_mode, rf_d.ta_inline_bt);
#else
    const uint8_t ta_rsv_d = ta_args_flags(0, false);
#endif
    struct DeepPairCtx {
      const Tc2ArchOps* ops;
      const Tc2Dims* dims;
      const Tc2MaskViews* masks;
      const Tc2TrunkRunParams* rp;
      uint64_t t_elems;
      uint8_t ta_rsv;
      bool sm90;
    };
    DeepPairCtx dp_ctx{
        ops, &dims, &masks, &rp,
        static_cast<uint64_t>(dims.L) * dims.L, ta_rsv_d, sm90_d};
    const DeepMsaPairStepFn dp_fn = [](
        void* ud, uint32_t /*block_idx*/,
        const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt,
        Tc2ExecContext& pair_ctx, float* ln_stats_buf,
        const void* z_next_p, void* z_other_p, void* z_out_p) -> Tc2Status {
      auto* d = static_cast<DeepPairCtx*>(ud);
      const uint32_t L = d->dims->L;
      const uint32_t Cz = d->dims->C_z;
      // TriMulOut: z_next -> z_other
      {
        Tc2TriMulFwdArgs a{};
        a.ctx = &pair_ctx; a.dims = d->dims; a.masks = d->masks;
        a.weights = &bw.trimul_out; a.tape = &bt;
        a.z_in = make_const_pair_view(z_next_p, L, Cz);
        a.z_out = make_pair_view(z_other_p, L, Cz);
        if (!d->sm90) {
          a.ln_stats_out = Tc2LnStatsOut{ln_stats_buf, d->t_elems, 2ULL, 8ULL, 1u, {0u}};
        }
        a.eps_in = d->rp->eps_tm_in; a.eps_out = d->rp->eps_tm_out;
        a.outgoing = 1; a.add_residual = 1; a.save_for_bwd = 0;
        const Tc2Status st = d->ops->trimul_fwd(&a);
        if (st != TC2_OK) return st;
      }
      // TriMulIn: z_other -> z_next
      {
        Tc2TriMulFwdArgs a{};
        a.ctx = &pair_ctx; a.dims = d->dims; a.masks = d->masks;
        a.weights = &bw.trimul_in; a.tape = &bt;
        a.z_in = make_const_pair_view(z_other_p, L, Cz);
        a.z_out = make_pair_view(const_cast<void*>(z_next_p), L, Cz);
        if (!d->sm90) a.prev_ln_stats = ln_stats_buf;
        a.eps_in = d->rp->eps_tm_in; a.eps_out = d->rp->eps_tm_out;
        a.outgoing = 0; a.add_residual = 1; a.save_for_bwd = 0;
        const Tc2Status st = d->ops->trimul_fwd(&a);
        if (st != TC2_OK) return st;
      }
      // TriAttnStart: z_next -> z_other
      {
        Tc2TriAttnFwdArgs a{};
        a.ctx = &pair_ctx; a.dims = d->dims; a.masks = d->masks;
        a.weights = &bw.triattn_start; a.tape = &bt;
        a.z_in = make_const_pair_view(z_next_p, L, Cz);
        a.z_out = make_pair_view(z_other_p, L, Cz);
        a.eps = d->rp->eps_ta; a.ending = 0; a.add_residual = 1; a.save_for_bwd = 0;
        a.reserved = d->ta_rsv;
        const Tc2Status st = d->ops->triattn_fwd(&a);
        if (st != TC2_OK) return st;
      }
      // TriAttnEnd: z_other -> z_next
      {
        Tc2TriAttnFwdArgs a{};
        a.ctx = &pair_ctx; a.dims = d->dims; a.masks = d->masks;
        a.weights = &bw.triattn_end; a.tape = &bt;
        a.z_in = make_const_pair_view(z_other_p, L, Cz);
        a.z_out = make_pair_view(const_cast<void*>(z_next_p), L, Cz);
        a.eps = d->rp->eps_ta; a.ending = 1; a.add_residual = 1; a.save_for_bwd = 0;
        a.reserved = d->ta_rsv;
        const Tc2Status st = d->ops->triattn_fwd(&a);
        if (st != TC2_OK) return st;
      }
      // PairTransition: z_next -> z_out_p
      {
        Tc2PairTransFwdArgs a{};
        a.ctx = &pair_ctx; a.dims = d->dims; a.masks = d->masks;
        a.weights = &bw.pair_trans; a.tape = nullptr;
        a.z_in = make_const_pair_view(z_next_p, L, Cz);
        a.z_out = make_pair_view(z_out_p, L, Cz);
        a.eps = d->rp->eps_pt; a.add_residual = 1; a.save_for_bwd = 0;
        return d->ops->pair_trans_fwd(&a);
      }
    };
    DeepMsaFwdParams dp{};
    dp.eps_msa = rp.eps_msa;
    dp.block_tap_idx = rp.block_tap_idx;
    dp.opm_first = dims.opm_first ? 1u : 0u;
    dp.use_dropout = 0u;
    return run_deep_msa_t0_fwd(
        ctx, dims, masks, plan, dp, m_in, z_in, m_out, z_out,
        tap_out_ptr, block_summary_ptr, dp_fn, &dp_ctx);
  }

  uint64_t t_elems = 0, pair_b = 0, pair_aligned = 0, m_rows = 0, msa_b = 0, msa_aligned = 0, seam_aligned = 0, pp_bytes = 0;
  if (!CheckedOffset::checked_mul(dims.L, dims.L, &t_elems) ||
      !CheckedOffset::checked_mul(t_elems, static_cast<uint64_t>(dims.C_z) * 2ULL, &pair_b) ||
      !CheckedOffset::checked_align_up(pair_b, TC2_CACHE_ALIGN, &pair_aligned) ||
      !CheckedOffset::checked_align_up(t_elems * 8ULL, TC2_CACHE_ALIGN, &seam_aligned) ||
      !CheckedOffset::checked_mul(dims.N_msa, dims.L, &m_rows) ||
      !CheckedOffset::checked_mul(m_rows, static_cast<uint64_t>(dims.C_m) * 2ULL, &msa_b) ||
      (full_evo && !CheckedOffset::checked_align_up(msa_b, TC2_CACHE_ALIGN, &msa_aligned)) ||
      !CheckedOffset::checked_add(2ULL * pair_aligned + seam_aligned, 2ULL * msa_aligned, &pp_bytes) ||
      ctx.scratch_bytes < pp_bytes) {
    return TC2_ERR_OVERFLOW;
  }
  const uint64_t end_aligned = ctx.scratch_bytes & ~(uint64_t(TC2_CACHE_ALIGN) - 1ULL);
  if (end_aligned < pp_bytes || end_aligned - pp_bytes < plan.peak_scratch_bytes) {
    return TC2_ERR_OOM;
  }
  const uint64_t usable_fwd_scratch = end_aligned - pp_bytes;
  auto* extra_base = static_cast<uint8_t*>(ctx.scratch_ptr) + usable_fwd_scratch;
  auto* seam_buf = reinterpret_cast<float*>(extra_base);
  void* ping = extra_base + seam_aligned;
  void* pong = extra_base + seam_aligned + pair_aligned;
  void* m_ping = full_evo ? (extra_base + seam_aligned + 2ULL * pair_aligned) : nullptr;
  void* m_pong = full_evo ? (extra_base + seam_aligned + 2ULL * pair_aligned + msa_aligned) : nullptr;
  auto* tape_u8 = static_cast<uint8_t*>(ctx.tape_base);

  // Give adapters all aligned contiguous bytes before seam/ping/pong buffers (includes pad tail if L%64!=0).
  Tc2ExecContext sub_ctx = ctx;
  sub_ctx.scratch_bytes = usable_fwd_scratch;

  const bool sm90 = is_sm90_family(plan.arch_id);
#if defined(TC2_HAS_CUDA)
  const ResolvedW6Flags rf = resolve_w6_run_flags(
      rp.run_flags, static_cast<int>(ctx.device_ordinal), sm90, plan.arch_id, rp.mode);
  const bool fp8_unsafe_bwd = fp8_bwd_unsafe_enabled();
  const bool fp8_bwd_guarded = save_mode && !fp8_unsafe_bwd;
  const bool fp8_active = rf.fp8_active && !fp8_bwd_guarded;
  const ScopedFp8RunAuth fp8_auth(
      ((rp.run_flags & TC2_RUNFLAG_EXPLICIT) != 0u) &&
      ((rp.run_flags & TC2_RUNFLAG_FP8) != 0u) &&
      fp8_active);
#if TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
  const bool is_mx_dev =
      (rp.mode == TC2_MODE_FULL_EVO) && fp8_active && mxfp8_dev_ok(static_cast<int>(ctx.device_ordinal));
  if (is_mx_dev && rf.fp8_f16_acc != 0) return TC2_ERR_INVALID_ARG;
  const ScopedMxFp8Cache mx_cache(
      is_mx_dev, static_cast<int>(ctx.device_ordinal),
      ctx.weight_slab_base, dims.N_blocks, rp.mxfp8_slab_epoch, plan.arch_id);
#else
  const bool is_mx_dev = false;
  (void)is_mx_dev;
#endif
  if (fp8_active) {
    const Tc2Status fp8_ws = ensure_fp8_warmed_once(static_cast<int>(ctx.device_ordinal), ctx.stream);
    if (fp8_ws != TC2_OK) return fp8_ws;
  }
  if (save_mode && plan.fp8_tape_mode != 0u) {
    const Tc2Status mx_ws = ensure_w4_warmed_once(static_cast<int>(ctx.device_ordinal), ctx.stream);
    if (mx_ws != TC2_OK) return mx_ws;
  }
  bool use_fp8_pt = rf.use_fp8_pt;
#if TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
  bool fp8_tm_req = rf.fp8_tm_req && (!is_mx_dev || dims.L > 256u || rf.fp8_tm_explicit_on);
#else
  bool fp8_tm_req = rf.fp8_tm_req;
#endif
  apply_fp8_bwd_guard(save_mode, fp8_unsafe_bwd, &use_fp8_pt, &fp8_tm_req);
  const int fp8_f16_acc = rf.fp8_f16_acc;
  const int ta_tape_mode_pin = rf.ta_tape_mode;
  const bool ta_inline_bt_pin = rf.ta_inline_bt;
#else
  const bool is_mx_dev = false;
  (void)is_mx_dev;
  const bool fp8_active = false;
  const bool use_fp8_pt = false;
  const bool fp8_tm_req = false;
  const int fp8_f16_acc = 1;
  const int ta_tape_mode_pin = 0;
  const bool ta_inline_bt_pin = false;
  (void)fp8_active;
  (void)use_fp8_pt;
  (void)fp8_tm_req;
  (void)fp8_f16_acc;
#endif
  const uint8_t ta_rsv = ta_args_flags(ta_tape_mode_pin, ta_inline_bt_pin);
  const bool use_drop = (rp.use_dropout != 0u) && (keep_main_pair_u8 != nullptr) &&
                        (pair_kr_f32 != nullptr) &&
                        (!full_evo || (keep_main_msa_u8 != nullptr && msa_kr_f32 != nullptr));

  // Reserve disjoint front staging region ONLY when HybB+ MXFP8 tape is active (0 B when BF16).
  uint64_t max_fwd_stage = 0ULL;
  if (save_mode && plan.fp8_tape_mode != 0u) {
    for (uint32_t b = 0u; b < dims.N_blocks; ++b) {
      const Tc2BlockTapeDesc& bt = plan.blocks[b];
      if (bt.tape_fmt_mask == 0u) continue;
#if defined(TC2_HAS_CUDA)
      const bool b_fp8_tm = fp8_sm120_tm_block_ok(
          plan, bt, dims, build_persistent_layout(plan, bt, dims).replay_base, fp8_active, fp8_tm_req);
#else
      const bool b_fp8_tm = false;
#endif
      const uint64_t sb_bytes = build_fwd_stage_layout(plan, bt, dims, b_fp8_tm).total_bytes;
      if (sb_bytes > max_fwd_stage) max_fwd_stage = sb_bytes;
    }
    if (usable_fwd_scratch < max_fwd_stage) return TC2_ERR_OOM;
  }
  uint8_t* fwd_stage_base = (max_fwd_stage > 0ULL) ? static_cast<uint8_t*>(ctx.scratch_ptr) : nullptr;
  const uint64_t usable_sub_scratch = usable_fwd_scratch - max_fwd_stage;
  sub_ctx.scratch_ptr = static_cast<uint8_t*>(ctx.scratch_ptr) + max_fwd_stage;
  sub_ctx.scratch_bytes = usable_sub_scratch;
  (void)fwd_stage_base;

  if (full_evo) {
    if (save_mode) {
      for (uint32_t b = 0; b < dims.N_blocks; ++b) {
        const Tc2BlockTapeDesc& bt = plan.blocks[b];
        const bool has_zb_flag = ((bt.save_mask & TC2_SAVE_Z_BOUNDS) != 0u);
        const bool has_mt_flag = ((bt.save_mask & TC2_SAVE_M_TRACK) != 0u);
        const T2zFlags bt_t2z = t2z_flags_for(
            plan.arch_id, plan.num_blocks, dims.L, dims.N_msa, bt.ta_y_cols,
            bt.db_atomic != 0u, bt.save_mask, &bt);
        if (dims.opm_first != 0u && has_zb_flag && !has_mt_flag) {
          // Multimer pair_in aliases z_bounds[0] (post-OPM), so Z_BOUNDS requires M_TRACK to avoid OPM replay.
          return TC2_ERR_INVALID_ARG;
        }
        if (has_zb_flag && !block_zb_valid(bt, bt_t2z, /*require_z0=*/true)) {
          return TC2_ERR_INVALID_ARG;
        }
        const bool b_ta_olse = block_has_ta_olse_only(bt, sm90, dims.L);
        if (b_ta_olse && (!has_zb_flag || !ta_olse_route_ok(ops, bt, sm90, dims.L))) {
          return TC2_ERR_UNSUPPORTED_ARCH;
        }
        if (bt_t2z.keep_tm_tri &&
            (!sm90 || !block_has_t2_tri_only(bt, true, dims.L) ||
             !b_ta_olse || !sm90_ta_olse_route_ok(ops, dims.L) ||
             ![]() noexcept {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
               return sm90_s1_enabled() && sm90_s1_bwd_enabled();
#else
               return false;
#endif
             }())) {
          return TC2_ERR_UNSUPPORTED_ARCH;
        }
        if (sm90 && block_has_tm_all(bt, true) &&
            (bt.tm_ps[0].bytes == 0ULL || bt.tm_ps[1].bytes == 0ULL) &&
            (!sm90_tm_nops_route_ok(ops, bt, dims.L) ||
             ![]() noexcept {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
               return sm90_s1_enabled() && sm90_s1_bwd_enabled();
#else
               return false;
#endif
             }())) {
          return TC2_ERR_UNSUPPORTED_ARCH;
        }
        if (!sm90 && block_has_tm_all(bt, false) &&
            (bt.tm_ps[0].bytes == 0ULL || bt.tm_ps[1].bytes == 0ULL ||
             bt.tm_gs[0].bytes == 0ULL || bt.tm_gs[1].bytes == 0ULL)) {
#if defined(TC2_HAS_CUDA)
          const bool b_fp8_tm_chk = fp8_sm120_tm_block_ok(
              plan, bt, dims, build_persistent_layout(plan, bt, dims).replay_base,
              fp8_active, fp8_tm_req);
#else
          const bool b_fp8_tm_chk = false;
#endif
          if (!b_fp8_tm_chk &&
              !sm120_tm_nops_route_ok(ops, static_cast<int>(ctx.device_ordinal),
                                      plan.arch_id, plan.num_blocks, bt, dims.L, b_fp8_tm_chk)) {
            return TC2_ERR_UNSUPPORTED_ARCH;
          }
        }
      }
    }
    const int prof_phase = save_mode ? 1 : 0;
    ProfSession prof_sess(ctx.stream, /*num_phases=*/1, prof_phase, dims.N_blocks);
    const bool prof = prof_sess.active();
    const uint32_t L = dims.L, S = dims.N_msa, Cz = dims.C_z, Cm = dims.C_m;
    const uint64_t m_proj_bytes = static_cast<uint64_t>(S) * L * 32ULL * 2ULL;
    const uint64_t m_t_flat_bytes = static_cast<uint64_t>(S) * L * 32ULL * 128ULL * 2ULL;
    const uint64_t m_proj_aligned = align256(m_proj_bytes);
    const uint64_t m_t_flat_aligned = align256(m_t_flat_bytes);

    // Optional 2-stream CUDA-Graph DAG fork + next-block OPM lookahead (opm_first == 1).
    bool fork_en = false;
    bool lookahead_en = false;
    void* z_work = nullptr;
    void* sb_scratch_ptr = nullptr;
    uint64_t sb_scratch_bytes = 0;
    void* la_t_flat_ptr = nullptr;
    void* la_l_scratch = nullptr;
    void* la_r_scratch = nullptr;
    void* mr_pb_bufs[2] = {nullptr, nullptr};
    void* opm_u_buf = nullptr;
    bool opm_u_lookahead_en = false;
    const uint64_t mr_pb_bytes = static_cast<uint64_t>(8ULL) * L * L * 2ULL;
    const uint64_t mr_pb_aligned = align256(mr_pb_bytes);
    uint64_t sa_fwd_bytes = usable_sub_scratch;
#if defined(TC2_HAS_CUDA)
    const bool sa_first = sa_first_enabled();
    struct DbgBlkTiming {
      uint32_t blk = 0;
      UniqueCudaEvent ev_f, ev_ta, ev_j, ev_pt;
    };
    std::vector<DbgBlkTiming> dbg_timings;
    const bool dbg_timing_on = fork_debug_enabled() && !stream_capturing(ctx.stream);
    ScopedForkDagSlot fork_slot;
    std::unique_lock<std::mutex> fork_lock;
    const bool want_fork = host_env_default_on("AFM_FORK_DAG", "TC2_TRUNK_FORK_DAG") &&
                           (dims.opm_first != 0u) && (ctx.stream != nullptr);
    const bool sb_nocublas_fwd = msa_sb_nocublas_fwd(ops, L, S);
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
    const bool sm90_s1_ok = !v7_sm90_tm_legacy_enabled() && sm90_s1_enabled() && sm90_s1_bwd_enabled();
    const uint32_t sm90_tm_max = v7_sm90_tm_legacy_enabled()
                                       ? 256u
                                       : (sm90_s1_ok ? 2048u : 512u);
    const bool sm90_l_align_ok = ((L & 7u) == 0u) ||
                                 (L <= 256u && sm90_tm_c4_enabled() && sm90_ta_w8_enabled()) ||
                                 (L > 256u && sm90_s1_ok && sm90_ta_w8_enabled());
    const bool sm90_full_nocublas =
        sm90 && sm90_full_fork_enabled() && sb_nocublas_fwd &&
        (L >= 128u) && (L <= sm90_tm_max) && sm90_l_align_ok &&
        ops->trimul_fwd == &tc2_w5_sm90a_trimul_fwd &&
        ops->triattn_fwd == &tc2_w5_sm90a_triattn_fwd &&
        ops->pair_trans_fwd == &pair_trans_sm90a_fwd;
    const bool sm120_full_nocublas = false;
    const int fwd_fork_mode = sm90_full_nocublas ? 2 : 0;
    const bool can_arch_fork =
        sm90 && (sm90_full_nocublas ||
                 (L > 256u && ops->triattn_fwd == &tc2_w5_sm90a_triattn_fwd &&
                  ops->pair_trans_fwd == &pair_trans_sm90a_fwd));
#else
    const bool sm90_full_nocublas = false;
    const bool sm120_full_nocublas =
        (!sm90) && is_sm8x_or_120_fuse_arch(plan.arch_id) && (!fp8_tm_req || is_mx_dev) &&
        sb_nocublas_fwd && sm120_tm_fwd_nocublas(L) &&
        ops->trimul_fwd == &tc2_w5_sm120a_trimul_fwd &&
        ops->triattn_fwd == &tc2_w5_sm120a_triattn_fwd &&
        ops->pair_trans_fwd == &pair_trans_sm120a_fwd;
    const int fwd_fork_mode = sm120_full_nocublas ? sm120_fwd_fork_mode(L) : 0;
    const bool can_arch_fork = (!sm90);
#endif
    (void)sm90_full_nocublas;
    (void)sm120_full_nocublas;
    const bool include_tm_in_fork = (fwd_fork_mode > 0);
    if (want_fork && can_arch_fork) {
      fork_slot = acquire_fork_dag_slot(
          static_cast<int>(ctx.device_ordinal), ctx.stream, stream_capturing(ctx.stream));
      if (fork_slot && fork_slot->ready.load(std::memory_order_acquire)) {
        bool any_no_zb = false;
        uint64_t sa_need = 0;
        for (uint32_t b = 0; b < dims.N_blocks; ++b) {
          const Tc2BlockTapeDesc& bt = plan.blocks[b];
          const T2zFlags b_t2z = t2z_flags_for(
              plan.arch_id, plan.num_blocks, dims.L, dims.N_msa, bt.ta_y_cols,
              bt.db_atomic != 0u, bt.save_mask, &bt);
          const bool b_zb = save_mode && block_zb_valid(bt, b_t2z, /*require_z0=*/true) &&
                            ((bt.tape_fmt_mask & (TC2_TAPE_FMT_Z0 | TC2_TAPE_FMT_Z_BOUNDS)) == 0u);
          if (!b_zb) any_no_zb = true;
          const bool b_tm = save_mode && block_has_tm_all(bt, sm90);
          const bool b_ta = save_mode && block_has_ta_all(bt, sm90);
          const uint64_t blk_sa_base = compute_sa_fwd_pair_scratch_bytes(
              plan.arch_id, L, bt.ta_s_pad, bt.tm_l_pad, b_tm, b_ta, use_drop, include_tm_in_fork);
#if TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
          const uint64_t blk_sa = (is_mx_dev && fp8_tm_req && !b_tm && include_tm_in_fork)
                                      ? std::max(blk_sa_base, mxfp8_tm_fwd_nosave_need(L))
                                      : blk_sa_base;
#else
          const uint64_t blk_sa = blk_sa_base;
#endif
          sa_need = std::max(sa_need, blk_sa);
        }
        const uint64_t z_work_need = any_no_zb ? pair_aligned : 0ULL;
        const uint64_t sb_need = compute_sb_fwd_scratch_bytes(L, S);
        const uint64_t la_need = m_t_flat_aligned + 2ULL * m_proj_aligned;
        if (usable_sub_scratch >= sa_need &&
            usable_sub_scratch - sa_need >= z_work_need + sb_need) {
          fork_lock = std::unique_lock<std::mutex>(fork_slot->mu);
          fork_en = true;
          uint64_t tail_cur = usable_sub_scratch;
          auto* sub_sc_base = static_cast<uint8_t*>(sub_ctx.scratch_ptr);
          if (z_work_need > 0) {
            tail_cur -= z_work_need;
            z_work = sub_sc_base + tail_cur;
          }
          tail_cur -= sb_need;
          sb_scratch_ptr = sub_sc_base + tail_cur;
          sb_scratch_bytes = sb_need;
          if (env_flag_default_on("TC2_OPM_LOOKAHEAD") &&
              env_flag_default_on("TC2_OPM_USE_FACTORED") &&
              dims.empty_extra_msa == 0u &&
              ops->opm_fwd == &opm_fwd_native &&
              tail_cur >= sa_need + la_need) {
            tail_cur -= la_need;
            la_t_flat_ptr = sub_sc_base + tail_cur;
            la_l_scratch = static_cast<uint8_t*>(la_t_flat_ptr) + m_t_flat_aligned;
            la_r_scratch = static_cast<uint8_t*>(la_l_scratch) + m_proj_aligned;
            lookahead_en = true;
          }
          if (opm_mrbias_fuse_enabled() && !v7_mr_legacy_enabled() &&
              env_flag_default_on("TC2_OPM_USE_FACTORED") &&
              env_flag_default_on("TC2_W7_A4_FAST") &&
              S == 2u && dims.empty_extra_msa == 0u && L > 256u && L <= 1920u &&
              ops->opm_fwd == &opm_fwd_native &&
              ops->msa_row_fwd == &tc2_v7_msa_row_fwd &&
              tail_cur >= sa_need + 2ULL * mr_pb_aligned) {
            tail_cur -= 2ULL * mr_pb_aligned;
            mr_pb_bufs[0] = sub_sc_base + tail_cur;
            mr_pb_bufs[1] = static_cast<uint8_t*>(mr_pb_bufs[0]) + mr_pb_aligned;
          }
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
          const bool pt_u_ok = (ops->pair_trans_fwd == &pair_trans_sm90a_fwd);
#else
          const bool pt_u_ok = (ops->pair_trans_fwd == &pair_trans_sm120a_fwd);
#endif
          if (opm_u_lookahead_enabled() && lookahead_en && pt_u_ok &&
              !use_fp8_pt && mr_pb_bufs[0] == nullptr &&
              S == 2u && dims.empty_extra_msa == 0u && L <= 256u &&
              ops->opm_fwd == &opm_fwd_native &&
              tail_cur >= sa_need + pair_aligned) {
            tail_cur -= pair_aligned;
            opm_u_buf = sub_sc_base + tail_cur;
            opm_u_lookahead_en = true;
          }
          sa_fwd_bytes = tail_cur;
        } else {
          fork_slot.reset();
        }
        if (__builtin_expect(fork_debug_enabled(), 0)) {
          std::fprintf(stderr,
                       "[TC2_FORK] fwd arch=%u L=%u S=%u tier=%u mode=%d usable=%.1fM sa_need=%.1fM "
                       "zw=%.1fM sb=%.1fM la=%.1fM fork=%d lookahead=%d u_la=%d mr_pb=%d sa_first=%d\n",
                       plan.arch_id, L, S, plan.preset_effective, fwd_fork_mode,
                       usable_fwd_scratch / 1e6, sa_need / 1e6, z_work_need / 1e6,
                       sb_need / 1e6, la_need / 1e6, fork_en ? 1 : 0, lookahead_en ? 1 : 0,
                       opm_u_lookahead_en ? 1 : 0, mr_pb_bufs[0] != nullptr ? 1 : 0,
                       sa_first ? 1 : 0);
          std::fflush(stderr);
        }
      }
    }
    const bool use_direct_opm_split = (ops->opm_fwd == &opm_fwd_native);
#else
    (void)prof;
    (void)Cz;
    (void)Cm;
    (void)sa_fwd_bytes;
    (void)m_proj_aligned;
    (void)m_t_flat_aligned;
    (void)m_proj_bytes;
    (void)m_t_flat_bytes;
    (void)z_work;
    (void)sb_scratch_ptr;
    (void)sb_scratch_bytes;
    (void)la_t_flat_ptr;
    (void)la_l_scratch;
    (void)la_r_scratch;
    (void)mr_pb_bufs;
    (void)opm_u_buf;
    (void)opm_u_lookahead_en;
    (void)mr_pb_bytes;
    (void)mr_pb_aligned;
    (void)lookahead_en;
    const bool use_direct_opm_split = false;
#endif
    (void)use_direct_opm_split;

    bool has_precomputed_opm = false;
    bool has_precomputed_u = false;
    const void* precomp_l_ptr = nullptr;
#if !defined(TC2_HAS_CUDA)
    (void)has_precomputed_opm;
    (void)has_precomputed_u;
    (void)precomp_l_ptr;
#endif
    const void* cur_m = m_in.ptr;
    const void* cur_z = z_in.ptr;
    for (uint32_t b = 0; b < dims.N_blocks; ++b) {
      const Tc2BlockTapeDesc& bt = plan.blocks[b];
      const Tc2BlockWeightOffsets bw = block_weights_desc(ctx.arch_id, dims.N_blocks, b);
      const bool last_blk = (b + 1u == dims.N_blocks);
      const T2zFlags blk_t2z = t2z_flags_for(
          plan.arch_id, plan.num_blocks, dims.L, dims.N_msa, bt.ta_y_cols,
          bt.db_atomic != 0u, bt.save_mask, &bt);
      const bool has_zb = save_mode && block_zb_valid(bt, blk_t2z, /*require_z0=*/true);
      const bool has_mt = save_mode && block_has_mt_all(bt);
      const bool has_pt = save_mode && block_has_pt_all(bt);
      const bool save_tm = save_mode && block_has_tm_all(bt, sm90);
      const bool save_t2_tri = save_mode && has_zb && sm90 && block_has_t2_tri_only(bt, true, dims.L);
      const bool save_ta = save_mode && block_has_ta_all(bt, sm90);
      const bool save_ta_olse_only = save_mode && has_zb && block_has_ta_olse_only(bt, sm90, dims.L);
      const bool has_ln1 = save_mode && ((bt.save_mask & TC2_SAVE_LN_STATS) != 0u) && bt.ln_stats[1].bytes >= (t_elems * 8ULL);
#if defined(TC2_HAS_CUDA)
      const uint64_t blk_replay_base = save_mode ? build_persistent_layout(plan, bt, dims).replay_base : 0ULL;
      const bool blk_fp8_tm = fp8_sm120_tm_block_ok(plan, bt, dims, blk_replay_base, fp8_active, fp8_tm_req);
#else
      const bool blk_fp8_tm = false;
#endif
      float* tm_seam = (sm90 || blk_fp8_tm) ? nullptr : (has_ln1 ? reinterpret_cast<float*>(tape_u8 + bt.ln_stats[1].offset) : seam_buf);

      const bool mx_z0 = save_mode && ((bt.tape_fmt_mask & TC2_TAPE_FMT_Z0) != 0u);
      const bool mx_zb = save_mode && ((bt.tape_fmt_mask & TC2_TAPE_FMT_Z_BOUNDS) != 0u);
      const bool mx_ta_o = save_mode && ((bt.tape_fmt_mask & TC2_TAPE_FMT_TA_O) != 0u);
      const bool mx_tm_tri = save_mode && ((bt.tape_fmt_mask & TC2_TAPE_FMT_TM_TRI) != 0u);
      const bool mx_tm_stage = save_tm && !blk_fp8_tm &&
                               ((bt.tape_fmt_mask & (TC2_TAPE_FMT_TM_TRI | TC2_TAPE_FMT_TM_PLANES)) != 0u);
      const FwdStageLayout blk_fsl = (save_mode && bt.tape_fmt_mask != 0u)
                                         ? build_fwd_stage_layout(plan, bt, dims, blk_fp8_tm)
                                         : FwdStageLayout{};
      (void)mx_z0; (void)mx_zb; (void)mx_ta_o; (void)mx_tm_tri; (void)mx_tm_stage; (void)blk_fsl;

      // For multimer (opm_first=1) when Z_BOUNDS+M_TRACK are saved, pair_in aliases z_bounds[0] (post-OPM)
      // and z0 is never needed in backward — skip the dead D2D copy!
      const bool skip_pair_in_copy = (dims.opm_first != 0u) && has_zb && has_mt;
      if (save_mode && bt.pair_in.bytes > 0 && !skip_pair_in_copy) {
#if defined(TC2_HAS_CUDA)
        const Tc2Status cp = mx_z0
                                 ? mxfp8_save_z_if_fmt(true, cur_z, tape_u8, ctx.tape_bytes, bt.pair_in, t_elems, ctx.stream)
                                 : tc2_trunk_copy_async(tape_u8 + bt.pair_in.offset, cur_z, pair_b, ctx.stream);
#else
        const Tc2Status cp = tc2_trunk_copy_async(
            tape_u8 + bt.pair_in.offset, cur_z, pair_b, ctx.stream);
#endif
        if (cp != TC2_OK) return cp;
      }
      // Direct MT -> next_block.msa_in skips the redundant D2D copy on block b+1!
      const bool skip_msa_in_copy = save_mode && bt.msa_in.bytes > 0 &&
                                    (cur_m == (tape_u8 + bt.msa_in.offset));
      if (save_mode && bt.msa_in.bytes > 0 && !skip_msa_in_copy) {
        const Tc2Status cp = tc2_trunk_copy_async(
            tape_u8 + bt.msa_in.offset, cur_m, msa_b, ctx.stream);
        if (cp != TC2_OK) return cp;
      }

      // Strictly non-aliasing buffer routing.
      const bool m_is_pong = (cur_m == m_pong);
      void* ma = m_is_pong ? m_ping : m_pong;
      void* mb = m_is_pong ? m_pong : m_ping;
      void* m1 = has_mt ? (tape_u8 + bt.msa_col_in.offset) : ma;
      void* m2 = has_mt ? (tape_u8 + bt.msa_trans_in.offset) : mb;
      // Direct MT -> next_block.msa_in for multimer (opm_first==1 never reads bt.opm_in in bwd!).
      const bool direct_next_msa = (dims.opm_first != 0u) && !last_blk && save_mode &&
                                   (plan.blocks[b + 1].msa_in.bytes >= msa_b);
      const bool save_opm_m3 = last_blk && has_mt && (dims.opm_first == 0u);
      void* m3 = (last_blk && !save_opm_m3)
                     ? m_out.ptr
                     : (direct_next_msa ? (tape_u8 + plan.blocks[b + 1].msa_in.offset)
                                        : (has_mt ? (tape_u8 + bt.opm_in.offset) : ma));
      Tc2BlockTapeDesc mt_bt = bt;
      if (direct_next_msa) mt_bt.opm_in = plan.blocks[b + 1].msa_in;

      const bool z_is_pong = (cur_z == pong);
      const bool blk_fork = fork_en && (sm90 || bt.ta_y_cols == 512u);
      const bool next_has_zb = (!last_blk) && save_mode &&
                               block_zb_valid(plan.blocks[b + 1],
                                              t2z_flags_for(plan.arch_id, plan.num_blocks, dims.L, dims.N_msa,
                                                            plan.blocks[b + 1].ta_y_cols,
                                                            plan.blocks[b + 1].db_atomic != 0u,
                                                            plan.blocks[b + 1].save_mask,
                                                            &plan.blocks[b + 1]),
                                              /*require_z0=*/true);
      const bool next_has_mt = (!last_blk) && save_mode && block_has_mt_all(plan.blocks[b + 1]);
      const bool next_blk_fork = (!last_blk) && fork_en && (sm90 || plan.blocks[b + 1].ta_y_cols == 512u);
      const bool tap_at_b = (tap_out_ptr != nullptr && effective_tap == static_cast<int32_t>(b));
      const bool has_zb_bf16 = has_zb && !mx_z0 && !mx_zb;
      const bool next_has_zb_bf16 = next_has_zb &&
                                    ((plan.blocks[b + 1].tape_fmt_mask & (TC2_TAPE_FMT_Z0 | TC2_TAPE_FMT_Z_BOUNDS)) == 0u);
      const bool emit_u_this_blk =
          blk_fork && opm_u_lookahead_en && !last_blk && next_blk_fork &&
          !tap_at_b && (block_summary_ptr == nullptr) && !use_fp8_pt &&
          (mr_pb_bufs[0] == nullptr) && (!save_mode || (next_has_zb_bf16 && next_has_mt));
      (void)emit_u_this_blk;
      void* z1 = nullptr;
      void* z2 = nullptr;
      void* z3 = nullptr;
      void* z4 = nullptr;
      void* z5 = nullptr;
      void* z6 = nullptr;
      if (has_zb_bf16) {
        z1 = tape_u8 + bt.z_bounds[0].offset;
        z2 = (bt.z_bounds[1].bytes > 0ULL) ? (tape_u8 + bt.z_bounds[1].offset)
                                           : (z_is_pong ? ping : pong);
        z3 = (bt.z_bounds[2].bytes > 0ULL) ? (tape_u8 + bt.z_bounds[2].offset)
                                           : (z_is_pong ? pong : ping);
        z4 = tape_u8 + bt.z_bounds[3].offset;
        z5 = tape_u8 + bt.z_bounds[4].offset;
        z6 = (emit_u_this_blk && next_has_zb_bf16 && next_has_mt)
                 ? (tape_u8 + plan.blocks[b + 1].z_bounds[0].offset)
                 : (last_blk ? z_out.ptr : (z_is_pong ? pong : ping));
      } else if (blk_fork) {
        // Pin Z_opm (z1) strictly read-only for MR on sB without aliasing cur_z
        // (when has_precomputed_u is set, cur_z IS already Z_{b} = PT_{b-1} + U_b!).
        void* z_pin = has_precomputed_u
                          ? const_cast<void*>(cur_z)
                          : ((cur_z == ping) ? pong : ping);
        void* z_alt = (z_pin == ping) ? pong : ping;
        z1 = z_pin;
        z2 = z_alt;
        z3 = z_work;
        z4 = z_alt;
        z5 = z_work;
        z6 = (emit_u_this_blk && next_has_zb_bf16 && next_has_mt)
                 ? (tape_u8 + plan.blocks[b + 1].z_bounds[0].offset)
                 : (last_blk ? z_out.ptr : z_alt);
      } else {
        z1 = z_is_pong ? ping : pong;
        z2 = z_is_pong ? pong : ping;
        z3 = z_is_pong ? ping : pong;
        z4 = z_is_pong ? pong : ping;
        z5 = z_is_pong ? ping : pong;
        z6 = last_blk ? z_out.ptr : (z_is_pong ? pong : ping);
      }

#if defined(TC2_HAS_CUDA)
      if (blk_fork) {
        Tc2ExecContext sa_ctx = sub_ctx;
        sa_ctx.scratch_bytes = sa_fwd_bytes;
        Tc2ExecContext sb_ctx = sub_ctx;
        sb_ctx.stream = fork_slot->aux_stream.get();
        sb_ctx.scratch_ptr = sb_scratch_ptr;
        sb_ctx.scratch_bytes = sb_scratch_bytes;
        auto sA = static_cast<cudaStream_t>(sa_ctx.stream);
        auto sB = static_cast<cudaStream_t>(sb_ctx.stream);
        cudaEvent_t ev_fork = fork_slot->ev_fork.get();
        cudaEvent_t ev_join = fork_slot->ev_join.get();
        const uint8_t* msa_keep = use_drop ? msa_keep_ptr(keep_main_msa_u8, b, L, Cm) : nullptr;
        const float* msa_kr = use_drop ? msa_kr_f32 : nullptr;
        const float* pair_kr = use_drop ? pair_kr_f32 : nullptr;
        const int bi = static_cast<int>(b);
        const uint64_t seam_rows = static_cast<uint64_t>(L) * L;
        const bool use_tm_seam = (!sm90) && (!blk_fp8_tm) && (tm_seam != nullptr);

        // 1. OPM_b on sA (skipped completely when PT_{b-1} fused + BF16(U_b)!).
        // W10C Wire 3: double-buffered inline MR pair_bias epilogue (L > 256, S == 2, !empty_extra_msa).
        void* mr_pb_cur = mr_pb_bufs[b & 1u];
        if (!has_precomputed_u) {
          if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 0, bi, 0);
          Tc2OpmFwdArgs a{};
          a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.opm; a.tape = (has_mt || has_zb) ? &bt : nullptr;
          a.m_in = make_const_msa_view(cur_m, S, L, Cm);
          a.z_in = make_const_pair_view(cur_z, L, Cz);
          a.z_out = make_pair_view(z1, L, Cz);
          a.eps = rp.eps_msa; a.add_residual = 1; a.save_for_bwd = has_mt ? 1 : 0;
          Tc2Status st = TC2_OK;
          if (mr_pb_cur != nullptr) {
            st = ensure_w4_warmed_once(static_cast<int>(sa_ctx.device_ordinal), sa_ctx.stream);
          }
          if (st == TC2_OK) {
            if (has_precomputed_opm && use_direct_opm_split) {
              st = (mr_pb_cur != nullptr)
                       ? opm_fwd_consume_z_mr_bias_native(
                             &a, la_t_flat_ptr, m_t_flat_bytes, precomp_l_ptr, m_proj_bytes,
                             &bw.msa_row, mr_pb_cur, mr_pb_bytes, rp.eps_msa)
                       : opm_fwd_consume_z_native(
                             &a, la_t_flat_ptr, m_t_flat_bytes, precomp_l_ptr, m_proj_bytes);
            } else {
              st = (mr_pb_cur != nullptr)
                       ? opm_fwd_mr_bias_native(&a, &bw.msa_row, mr_pb_cur, mr_pb_bytes, rp.eps_msa)
                       : ops->opm_fwd(&a);
            }
          }
          if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 0, bi, 1);
          if (st != TC2_OK) return st;
          has_precomputed_opm = false;
        } else {
          has_precomputed_u = false;
          has_precomputed_opm = false;
        }
        if (has_zb && mx_z0) {
          const Tc2Status sz0 = mxfp8_save_z_if_fmt(
              true, z1, tape_u8, ctx.tape_bytes, bt.z_bounds[0], t_elems, sa_ctx.stream);
          if (sz0 != TC2_OK) return sz0;
        }

        Tc2ExecContext tm_stage_ctx = sa_ctx;
        Tc2BlockTapeDesc tm_stage_bt = bt;
        if (mx_tm_stage) {
          if (!fwd_stage_base) return TC2_ERR_INVALID_ARG;
          tm_stage_ctx.tape_base = fwd_stage_base;
          tm_stage_ctx.tape_bytes = max_fwd_stage;
          tm_stage_bt = mxfp8_make_tm_stage_desc(
              bt, max_fwd_stage, blk_fsl.tm_tri, blk_fsl.tm_st_in, blk_fsl.tm_st_out,
              blk_fsl.tm_planes, blk_fsl.tm_ps, blk_fsl.tm_gs);
        }
        const Tc2ExecContext* tm_sa_ctx = mx_tm_stage ? &tm_stage_ctx : &sa_ctx;
        const Tc2BlockTapeDesc* tm_sa_bt = mx_tm_stage ? &tm_stage_bt : &bt;

        // Guard: fused bias seam does not implement partial O+LSE saving.
        const W5BiasSeamPlan w5_seam = (blk_fp8_tm || save_ta_olse_only)
            ? W5BiasSeamPlan{false, nullptr, nullptr, sa_ctx}
            : w5_prepare_bias_seam(ops, sa_ctx, bt, sm90, L, save_tm, save_ta, tape_u8);
        const uint8_t* keep1 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, L, Cz) : nullptr;
        const uint8_t* keep2 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 2, L, Cz) : nullptr;
        const uint8_t* keep3 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 3, L, Cz) : nullptr;

        auto run_tm_out = [&]() -> Tc2Status {
          const uint8_t* keep0 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr;
          if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 4, bi, 0);
          Tc2TriMulFwdArgs a{};
          a.ctx = tm_sa_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.trimul_out; a.tape = tm_sa_bt;
          a.z_in = make_const_pair_view(z1, L, Cz);
          a.z_out = make_pair_view(z2, L, Cz);
          if (use_tm_seam) a.ln_stats_out = Tc2LnStatsOut{tm_seam, seam_rows, 2ULL, 8ULL, 1u, {0u}};
          a.keep_u8 = keep0;
          a.keep_rate_ptr = pair_kr;
          a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
          a.outgoing = 1; a.add_residual = 1; a.save_for_bwd = save_tm ? 1 : 0;
          const Tc2Status st = blk_fp8_tm ? fp8_run_sm120_tm_fwd(&a, fp8_f16_acc) : ops->trimul_fwd(&a);
          if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 4, bi, 1);
          if (st != TC2_OK) return st;
          return mxfp8_save_z_if_fmt(has_zb && mx_zb, z2, tape_u8, ctx.tape_bytes, bt.z_bounds[1], t_elems, sa_ctx.stream);
        };

        auto run_tm_in = [&]() -> Tc2Status {
          if (w5_seam.active) {
            if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 5, bi, 0);
            const Tc2Status st = w5_run_tm_in_bias(
                w5_seam, dims, masks, bw, bt, rp, z2, z3, use_tm_seam ? tm_seam : nullptr,
                keep1, pair_kr, save_tm);
            if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 5, bi, 1);
            return st;
          }
          if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 5, bi, 0);
          Tc2TriMulFwdArgs a{};
          a.ctx = tm_sa_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.trimul_in; a.tape = tm_sa_bt;
          a.z_in = make_const_pair_view(z2, L, Cz);
          a.z_out = make_pair_view(z3, L, Cz);
          if (use_tm_seam) a.prev_ln_stats = tm_seam;
          a.keep_u8 = keep1;
          a.keep_rate_ptr = pair_kr;
          a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
          a.outgoing = 0; a.add_residual = 1; a.save_for_bwd = save_tm ? 1 : 0;
          const Tc2Status st = blk_fp8_tm ? fp8_run_sm120_tm_fwd(&a, fp8_f16_acc) : ops->trimul_fwd(&a);
          if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 5, bi, 1);
          if (st != TC2_OK) return st;
          if (mx_tm_stage) {
            const Tc2Status cst = mxfp8_commit_tm_stage_to_tape(
                bt, tm_stage_bt, fwd_stage_base, tape_u8, ctx.tape_bytes, sa_ctx.stream);
            if (cst != TC2_OK) return cst;
          }
          return mxfp8_save_z_if_fmt(has_zb && mx_zb, z3, tape_u8, ctx.tape_bytes, bt.z_bounds[2], t_elems, sa_ctx.stream);
        };

        auto run_tm_pair = [&]() -> Tc2Status {
#if (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
          const uint8_t* keep0 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr;
          if (!blk_fp8_tm && sm90_can_use_s1(ops, *tm_sa_ctx, *tm_sa_bt, save_tm, w5_seam.active, L)) {
            if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 4, bi, 0);
            void* tri_o_ov = save_t2_tri
                                 ? (mx_tm_tri ? (fwd_stage_base + blk_fsl.tm_tri[0].offset)
                                              : (tape_u8 + bt.tm_tri[0].offset))
                                 : nullptr;
            void* tri_i_ov = save_t2_tri
                                 ? (mx_tm_tri ? (fwd_stage_base + blk_fsl.tm_tri[1].offset)
                                              : (tape_u8 + bt.tm_tri[1].offset))
                                 : nullptr;
            const Tc2Status st = sm90_run_tm_pair_s1_fwd(
                *tm_sa_ctx, dims, masks, bw, *tm_sa_bt, rp, z1, z2, z2, z3, keep0, keep1, pair_kr, save_tm,
                tri_o_ov, tri_i_ov);
            if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 4, bi, 1);
            if (st != TC2_OK) return st;
            if (save_t2_tri && mx_tm_tri) {
              const uint64_t tri_ne = static_cast<uint64_t>(L) * ((static_cast<uint64_t>(L) + 7ULL) & ~7ULL) * 128ULL;
              const Tc2Status p0 = tc2_trunk_mxfp8_pack_k32_soa(tri_o_ov, tape_u8 + bt.tm_tri[0].offset, tri_ne, sa_ctx.stream);
              if (p0 != TC2_OK) return p0;
              const Tc2Status p1 = tc2_trunk_mxfp8_pack_k32_soa(tri_i_ov, tape_u8 + bt.tm_tri[1].offset, tri_ne, sa_ctx.stream);
              if (p1 != TC2_OK) return p1;
            }
            if (mx_tm_stage) {
              const Tc2Status cst = mxfp8_commit_tm_stage_to_tape(
                  bt, tm_stage_bt, fwd_stage_base, tape_u8, ctx.tape_bytes, sa_ctx.stream);
              if (cst != TC2_OK) return cst;
            }
            const Tc2Status sz2 = mxfp8_save_z_if_fmt(has_zb && mx_zb, z2, tape_u8, ctx.tape_bytes, bt.z_bounds[1], t_elems, sa_ctx.stream);
            if (sz2 != TC2_OK) return sz2;
            return mxfp8_save_z_if_fmt(has_zb && mx_zb, z3, tape_u8, ctx.tape_bytes, bt.z_bounds[2], t_elems, sa_ctx.stream);
          }
          if (save_t2_tri) return TC2_ERR_UNSUPPORTED_ARCH;
#else
          (void)save_t2_tri;
          const uint8_t* keep0 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr;
          if (!blk_fp8_tm && v7_can_use_sm120_fuse_s1_rec0(
                  ops, sa_ctx, sm90, rp.save_for_bwd != 0u, save_tm, use_tm_seam, w5_seam.active, L)) {
            if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 4, bi, 0);
            const Tc2Status st = v7_run_sm120_tm_pair_s1_rec0(
                sa_ctx, dims, masks, bw, bt, rp, z1, z2, z3, tm_seam, keep0, keep1, pair_kr);
            if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 4, bi, 1);
            return st;
          }
          if (!blk_fp8_tm && save_tm && v8_can_use_sm120_fuse_s1_rec1(
                  ops, *tm_sa_ctx, *tm_sa_bt, sm90, save_tm, w5_seam.active, L)) {
            if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 4, bi, 0);
            const Tc2Status st = v8_run_sm120_tm_pair_s1_rec1(
                *tm_sa_ctx, dims, masks, bw, *tm_sa_bt, rp, z1, z2, z2, z3, keep0, keep1, pair_kr);
            if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 4, bi, 1);
            if (st != TC2_OK) return st;
            if (mx_tm_stage) {
              const Tc2Status cst = mxfp8_commit_tm_stage_to_tape(
                  bt, tm_stage_bt, fwd_stage_base, tape_u8, ctx.tape_bytes, sa_ctx.stream);
              if (cst != TC2_OK) return cst;
            }
            const Tc2Status sz2 = mxfp8_save_z_if_fmt(has_zb && mx_zb, z2, tape_u8, ctx.tape_bytes, bt.z_bounds[1], t_elems, sa_ctx.stream);
            if (sz2 != TC2_OK) return sz2;
            return mxfp8_save_z_if_fmt(has_zb && mx_zb, z3, tape_u8, ctx.tape_bytes, bt.z_bounds[2], t_elems, sa_ctx.stream);
          }
#endif
          const Tc2Status st = run_tm_out();
          if (st != TC2_OK) return st;
          return run_tm_in();
        };

        bool s2_ran_pt = false;
        auto run_ta = [&]() -> Tc2Status {
          if (w5_seam.active) {
            if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 6, bi, 0);
            Tc2Status st = w5_run_ta_bias(w5_seam, 0, dims, masks, bw, bt, rp, z3, z4, keep2, pair_kr, save_ta, ta_tape_mode_pin, ta_inline_bt_pin ? 1 : 0);
            if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 6, bi, 1);
            if (st != TC2_OK) return st;

            if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 7, bi, 0);
            st = w5_run_ta_bias(w5_seam, 1, dims, masks, bw, bt, rp, z4, z5, keep3, pair_kr, save_ta, ta_tape_mode_pin, ta_inline_bt_pin ? 1 : 0);
            if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 7, bi, 1);
            return st;
          } else {
            {
              if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 6, bi, 0);
              Tc2TriAttnFwdArgs a{};
              a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks;
              a.weights = &bw.triattn_start; a.tape = &bt;
              a.z_in = make_const_pair_view(z3, L, Cz);
              a.z_out = make_pair_view(z4, L, Cz);
              a.keep_u8 = keep2;
              a.keep_rate_ptr = pair_kr;
              a.eps = rp.eps_ta; a.ending = 0; a.add_residual = 1; a.save_for_bwd = (save_ta || save_ta_olse_only) ? 1 : 0;
              a.reserved = ta_rsv;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
              const Tc2Status st =
                  ((save_ta || save_ta_olse_only) && mx_ta_o)
                      ? mxfp8_run_ta_fwd(ops, &a, save_ta_olse_only && !save_ta, fwd_stage_base, max_fwd_stage, blk_fsl)
                      : ((save_ta_olse_only && !save_ta) ? tc2_w8_sm90a_triattn_fwd_olse(&a) : ops->triattn_fwd(&a));
#else
              const Tc2Status st =
                  ((save_ta || save_ta_olse_only) && mx_ta_o)
                      ? mxfp8_run_ta_fwd(ops, &a, save_ta_olse_only && !save_ta, fwd_stage_base, max_fwd_stage, blk_fsl)
                      : ((save_ta_olse_only && !save_ta) ? tc2_w10c_sm120a_ta_v6_fwd_olse(&a) : ops->triattn_fwd(&a));
#endif
              if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 6, bi, 1);
              if (st != TC2_OK) return st;
              const Tc2Status sz4 = mxfp8_save_z_if_fmt(has_zb && mx_zb, z4, tape_u8, ctx.tape_bytes, bt.z_bounds[3], t_elems, sa_ctx.stream);
              if (sz4 != TC2_OK) return sz4;
            }
#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
            if (!emit_u_this_blk) {
              // Avoid z4==z6 ping-pong aliasing when rec0 (!save_ta && !has_pt && !last_blk).
              void* z6_safe = (!save_ta && !has_pt && z6 == z4) ? z5 : z6;
              if (!save_ta_olse_only && z4 != z6_safe && v8_can_use_sm120_fuse_s2(
                      ops, sa_ctx, bt, sm90, use_fp8_pt, false, false, save_ta, has_pt, L,
                      ta_tape_mode_pin, ta_inline_bt_pin)) {
                if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 7, bi, 0);
                const Tc2Status st = v8_run_sm120_ta_pt_s2(
                    sa_ctx, dims, masks, bw, bt, rp, z4, z5, z6_safe, keep3, pair_kr,
                    save_ta, has_pt, ta_tape_mode_pin, ta_inline_bt_pin ? 1 : 0);
                if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 7, bi, 1);
                if (st == TC2_OK) { z6 = z6_safe; s2_ran_pt = true; }
                return st;
              }
            }
#endif
            {
              if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 7, bi, 0);
              Tc2TriAttnFwdArgs a{};
              a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks;
              a.weights = &bw.triattn_end; a.tape = &bt;
              a.z_in = make_const_pair_view(z4, L, Cz);
              a.z_out = make_pair_view(z5, L, Cz);
              a.keep_u8 = keep3;
              a.keep_rate_ptr = pair_kr;
              a.eps = rp.eps_ta; a.ending = 1; a.add_residual = 1; a.save_for_bwd = (save_ta || save_ta_olse_only) ? 1 : 0;
              a.reserved = ta_rsv;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
              const Tc2Status st =
                  ((save_ta || save_ta_olse_only) && mx_ta_o)
                      ? mxfp8_run_ta_fwd(ops, &a, save_ta_olse_only && !save_ta, fwd_stage_base, max_fwd_stage, blk_fsl)
                      : ((save_ta_olse_only && !save_ta) ? tc2_w8_sm90a_triattn_fwd_olse(&a) : ops->triattn_fwd(&a));
#else
              const Tc2Status st =
                  ((save_ta || save_ta_olse_only) && mx_ta_o)
                      ? mxfp8_run_ta_fwd(ops, &a, save_ta_olse_only && !save_ta, fwd_stage_base, max_fwd_stage, blk_fsl)
                      : ((save_ta_olse_only && !save_ta) ? tc2_w10c_sm120a_ta_v6_fwd_olse(&a) : ops->triattn_fwd(&a));
#endif
              if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 7, bi, 1);
              if (st != TC2_OK) return st;
              return mxfp8_save_z_if_fmt(has_zb && mx_zb, z5, tape_u8, ctx.tape_bytes, bt.z_bounds[4], t_elems, sa_ctx.stream);
            }
          }
        };

        auto run_pt = [&](bool with_u_next) -> Tc2Status {
          if (s2_ran_pt) return TC2_OK;
          if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 8, bi, 0);
          Tc2PairTransFwdArgs a{};
          a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.pair_trans; a.tape = has_pt ? &bt : nullptr;
          a.z_in = make_const_pair_view(z5, L, Cz);
          a.z_out = make_pair_view(z6, L, Cz);
          a.eps = rp.eps_pt; a.add_residual = 1; a.save_for_bwd = has_pt ? 1 : 0;
          a.reserved[0] = 0u;
          Tc2Status st = TC2_OK;
          if (with_u_next) {
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
            st = pair_trans_sm90a_fwd_add_u(&a, opm_u_buf, pair_aligned);
#else
            st = pair_trans_sm120a_fwd_add_u(&a, opm_u_buf, pair_aligned);
#endif
          } else {
            st = fp8_run_pt_fwd_or_fallback(ops, use_fp8_pt, &a, fp8_f16_acc);
          }
          if (__builtin_expect(prof, 0)) prof_sess.rec(sa_ctx.stream, prof_phase, 8, bi, 1);
          return st;
        };

        // Zero-cuBLAS full-block fork modes (fwd_fork_mode):
        //   0 = serialize TM_out->TM_in before fork (safe fallback when TM or sB uses cuBLAS)
        //   1 = serialize TM_out before fork, overlap TM_in+TA+PT with sB
        //   2 = fork immediately after OPM, overlap TM_out+TM_in+TA+PT with sB (100% cuBLAS-free!)
        if (fwd_fork_mode == 0) {
          const Tc2Status tm_st = run_tm_pair();
          if (tm_st != TC2_OK) return tm_st;
        } else if (fwd_fork_mode == 1) {
          const Tc2Status tm_st = run_tm_out();
          if (tm_st != TC2_OK) return tm_st;
        }

        if (cudaEventRecord(ev_fork, sA) != cudaSuccess ||
            cudaStreamWaitEvent(sB, ev_fork, 0) != cudaSuccess) {
          return TC2_ERR_CUDA;
        }

        DbgBlkTiming* dbg_t = nullptr;
        if (__builtin_expect(dbg_timing_on && emit_u_this_blk, 0)) {
          DbgBlkTiming dt{};
          dt.blk = b;
          if (UniqueCudaEvent::create(&dt.ev_f, 0u) == cudaSuccess &&
              UniqueCudaEvent::create(&dt.ev_ta, 0u) == cudaSuccess &&
              UniqueCudaEvent::create(&dt.ev_j, 0u) == cudaSuccess &&
              UniqueCudaEvent::create(&dt.ev_pt, 0u) == cudaSuccess) {
            dbg_timings.push_back(std::move(dt));
            dbg_t = &dbg_timings.back();
            (void)cudaEventRecord(dbg_t->ev_f.get(), sA);
          }
        }

        void* mr_pb_tape = nullptr;
        void* mr_qkvg_tape = nullptr;
        uint64_t mr_pb_tape_b = 0ULL, mr_qkvg_tape_b = 0ULL;
        const bool use_mr_cache =
            mr_cache_ops_eligible(ops) &&
            mr_cache_ptrs_for_block(bt, dims, tape_u8, ctx.tape_bytes, has_zb, has_mt,
                                    &mr_pb_tape, &mr_qkvg_tape, &mr_pb_tape_b, &mr_qkvg_tape_b);

        auto launch_sb = [&]() -> Tc2Status {
          Tc2Status st = TC2_OK;
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(sb_ctx.stream, prof_phase, 1, bi, 0);
            Tc2MsaRowFwdArgs a{};
            a.ctx = &sb_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.msa_row; a.tape = has_mt ? &bt : nullptr;
            a.m_in = make_const_msa_view(cur_m, S, L, Cm);
            a.z_in = make_const_pair_view(z1, L, Cz);
            a.m_out = make_msa_view(m1, S, L, Cm);
            a.keep_u8 = msa_keep; a.keep_rate_ptr = msa_kr;
            a.eps = rp.eps_msa; a.add_residual = 1; a.save_for_bwd = 0;
            if (mr_pb_cur != nullptr || use_mr_cache) {
              st = ensure_w4_warmed_once(static_cast<int>(sb_ctx.device_ordinal), sb_ctx.stream);
              if (st == TC2_OK) {
                st = tc2_trunk_mr_v2_fwd_ex(
                    &a, mr_pb_cur, mr_pb_cur ? mr_pb_bytes : 0ULL,
                    mr_pb_tape, mr_pb_tape_b, mr_qkvg_tape, mr_qkvg_tape_b);
              }
            } else {
              st = ops->msa_row_fwd(&a);
            }
            if (__builtin_expect(prof, 0)) prof_sess.rec(sb_ctx.stream, prof_phase, 1, bi, 1);
          }
          if (st == TC2_OK) {
            if (__builtin_expect(prof, 0)) prof_sess.rec(sb_ctx.stream, prof_phase, 2, bi, 0);
            Tc2MsaColFwdArgs a{};
            a.ctx = &sb_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.msa_col; a.tape = has_mt ? &bt : nullptr;
            a.m_in = make_const_msa_view(m1, S, L, Cm);
            a.m_out = make_msa_view(m2, S, L, Cm);
            a.eps = rp.eps_msa; a.add_residual = 1; a.save_for_bwd = 0; a.is_global = 0;
            st = ops->msa_col_fwd(&a);
            if (__builtin_expect(prof, 0)) prof_sess.rec(sb_ctx.stream, prof_phase, 2, bi, 1);
          }
          if (st == TC2_OK) {
            if (__builtin_expect(prof, 0)) prof_sess.rec(sb_ctx.stream, prof_phase, 3, bi, 0);
            Tc2MsaTransFwdArgs a{};
            a.ctx = &sb_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.msa_trans; a.tape = (has_mt || direct_next_msa) ? &mt_bt : nullptr;
            a.m_in = make_const_msa_view(m2, S, L, Cm);
            a.m_out = make_msa_view(m3, S, L, Cm);
            a.eps = rp.eps_msa; a.add_residual = 1; a.save_for_bwd = has_mt ? 1 : 0;
            st = ops->msa_trans_fwd(&a);
            if (__builtin_expect(prof, 0)) prof_sess.rec(sb_ctx.stream, prof_phase, 3, bi, 1);
          }
          // Next-block OPM lookahead: precompute (L, R, T_flat)_{b+1}, and if emit_u_this_blk,
          // also contract U_{b+1} = BF16(OPM_{b+1}(m3)) directly into opm_u_buf on sB!
          if (st == TC2_OK && lookahead_en && use_direct_opm_split && !last_blk) {
            const Tc2BlockTapeDesc& next_bt = plan.blocks[b + 1];
            const Tc2BlockWeightOffsets next_bw = block_weights_desc(ctx.arch_id, dims.N_blocks, b + 1u);
            void* next_l = next_has_mt ? static_cast<void*>(tape_u8 + next_bt.opm_left_proj.offset) : la_l_scratch;
            void* next_r = next_has_mt ? static_cast<void*>(tape_u8 + next_bt.opm_right_proj.offset) : la_r_scratch;
            Tc2OpmFwdArgs oa{};
            oa.ctx = &sb_ctx; oa.dims = &dims; oa.masks = &masks;
            oa.weights = &next_bw.opm; oa.tape = next_has_mt ? &next_bt : nullptr;
            oa.m_in = make_const_msa_view(m3, S, L, Cm);
            oa.eps = rp.eps_msa;
            st = opm_fwd_precompute_lr_t_native(
                &oa, la_t_flat_ptr, m_t_flat_bytes, next_l, next_r, m_proj_bytes);
            if (st == TC2_OK && emit_u_this_blk) {
              Tc2OpmFwdArgs ua{};
              ua.ctx = &sb_ctx; ua.dims = &dims; ua.masks = &masks;
              ua.weights = &next_bw.opm; ua.tape = nullptr;
              ua.m_in = make_const_msa_view(m3, S, L, Cm);
              ua.z_out = make_pair_view(opm_u_buf, L, Cz);
              ua.eps = rp.eps_msa; ua.add_residual = 0; ua.save_for_bwd = 0;
              st = opm_fwd_consume_z_native(&ua, la_t_flat_ptr, m_t_flat_bytes, next_l, m_proj_bytes);
              if (st == TC2_OK) {
                has_precomputed_u = true;
                has_precomputed_opm = false;
              }
            } else if (st == TC2_OK) {
              has_precomputed_opm = true;
              precomp_l_ptr = next_l;
            }
          }
          return st;
        };

        Tc2Status sb_st = TC2_OK;
        Tc2Status sa_st = TC2_OK;
        cudaError_t rec_err = cudaSuccess;
        cudaError_t wait_err = cudaSuccess;

        if (sa_first) {
          if (fwd_fork_mode == 2) sa_st = run_tm_pair();
          else if (fwd_fork_mode == 1) sa_st = run_tm_in();
          if (sa_st == TC2_OK) sa_st = run_ta();
          if (dbg_t) (void)cudaEventRecord(dbg_t->ev_ta.get(), sA);
          if (!emit_u_this_blk && sa_st == TC2_OK) sa_st = run_pt(false);

          sb_st = launch_sb();
          rec_err = cudaEventRecord(ev_join, sB);
          if (dbg_t) (void)cudaEventRecord(dbg_t->ev_j.get(), sB);
          wait_err = (rec_err == cudaSuccess) ? cudaStreamWaitEvent(sA, ev_join, 0) : rec_err;

          if (emit_u_this_blk && sb_st == TC2_OK && sa_st == TC2_OK && wait_err == cudaSuccess) {
            sa_st = run_pt(true);
            if (dbg_t) (void)cudaEventRecord(dbg_t->ev_pt.get(), sA);
          }
        } else {
          sb_st = launch_sb();
          rec_err = cudaEventRecord(ev_join, sB);
          if (dbg_t) (void)cudaEventRecord(dbg_t->ev_j.get(), sB);

          if (fwd_fork_mode == 2) sa_st = run_tm_pair();
          else if (fwd_fork_mode == 1) sa_st = run_tm_in();
          if (sa_st == TC2_OK) sa_st = run_ta();
          if (dbg_t) (void)cudaEventRecord(dbg_t->ev_ta.get(), sA);
          if (emit_u_this_blk) {
            wait_err = (rec_err == cudaSuccess) ? cudaStreamWaitEvent(sA, ev_join, 0) : rec_err;
            if (sb_st == TC2_OK && sa_st == TC2_OK && wait_err == cudaSuccess) {
              sa_st = run_pt(true);
              if (dbg_t) (void)cudaEventRecord(dbg_t->ev_pt.get(), sA);
            }
          } else {
            if (sa_st == TC2_OK) sa_st = run_pt(false);
            wait_err = (rec_err == cudaSuccess) ? cudaStreamWaitEvent(sA, ev_join, 0) : rec_err;
          }
        }
        if (sb_st != TC2_OK) return sb_st;
        if (sa_st != TC2_OK) return sa_st;
        if (wait_err != cudaSuccess) return TC2_ERR_CUDA;
      } else
#endif
      {
        has_precomputed_opm = false;
        has_precomputed_u = false;
        const Tc2Status st = run_full_evo_block_fwd(
            ops, sub_ctx, dims, masks, bw, bt, rp, b, use_drop,
            keep_main_msa_u8, keep_main_pair_u8, msa_kr_f32, pair_kr_f32,
            cur_m, cur_z, m1, m2, m3, z1, z2, z3, z4, z5, z6,
            has_mt, has_mt, save_tm, save_tm, save_ta, save_ta, has_pt,
            prof_phase, /*pt_skip_out=*/false, &prof_sess, sm90, tm_seam,
            /*auth_z_tape=*/has_zb, /*auth_m_tape=*/has_mt,
            direct_next_msa ? &mt_bt : nullptr, blk_fp8_tm, use_fp8_pt, fp8_f16_acc,
            ta_tape_mode_pin, ta_inline_bt_pin ? 1 : 0, save_ta_olse_only,
            /*mr_cache_allow=*/(has_zb && has_mt),
            /*tri_o_override=*/save_t2_tri
                ? (mx_tm_tri ? (fwd_stage_base + blk_fsl.tm_tri[0].offset) : (tape_u8 + bt.tm_tri[0].offset))
                : nullptr,
            /*tri_i_override=*/save_t2_tri
                ? (mx_tm_tri ? (fwd_stage_base + blk_fsl.tm_tri[1].offset) : (tape_u8 + bt.tm_tri[1].offset))
                : nullptr,
            fwd_stage_base, max_fwd_stage, (save_mode && bt.tape_fmt_mask != 0u) ? &blk_fsl : nullptr);
        if (st != TC2_OK) return st;
      }
      if (save_opm_m3) {
        const Tc2Status cp = tc2_trunk_copy_async(m_out.ptr, m3, msa_b, ctx.stream);
        if (cp != TC2_OK) return cp;
      }

      if (tap_out_ptr && effective_tap == static_cast<int32_t>(b)) {
        const Tc2Status cp = tc2_trunk_copy_async(tap_out_ptr, z6, pair_b, ctx.stream);
        if (cp != TC2_OK) return cp;
      }
      if (block_summary_ptr) {
        const Tc2Status sm = tc2_trunk_pair_summary_async(
            z6, static_cast<uint64_t>(dims.L) * dims.L * dims.C_z,
            block_summary_ptr + static_cast<size_t>(b) * 2, ctx.stream);
        if (sm != TC2_OK) return sm;
      }
      cur_m = m3;
      cur_z = z6;
    }
#if defined(TC2_HAS_CUDA)
    if (__builtin_expect(!dbg_timings.empty(), 0)) {
      if (cudaEventSynchronize(dbg_timings.back().ev_pt.get()) == cudaSuccess) {
        double sum_ta = 0.0, sum_sb = 0.0, sum_st = 0.0, sum_pt = 0.0, max_st = 0.0;
        int n_ok = 0;
        for (const auto& dt : dbg_timings) {
          float ta_ms = 0.0f, sb_ms = 0.0f, f_to_pt = 0.0f, ta_to_j = 0.0f;
          if (cudaEventElapsedTime(&ta_ms, dt.ev_f.get(), dt.ev_ta.get()) == cudaSuccess &&
              cudaEventElapsedTime(&sb_ms, dt.ev_f.get(), dt.ev_j.get()) == cudaSuccess &&
              cudaEventElapsedTime(&f_to_pt, dt.ev_f.get(), dt.ev_pt.get()) == cudaSuccess &&
              cudaEventElapsedTime(&ta_to_j, dt.ev_ta.get(), dt.ev_j.get()) == cudaSuccess) {
            const double stall = (ta_to_j > 0.0f) ? static_cast<double>(ta_to_j) : 0.0;
            const double pt_start = std::max(static_cast<double>(ta_ms), static_cast<double>(sb_ms));
            const double pt_dur = static_cast<double>(f_to_pt) - pt_start;
            sum_ta += ta_ms; sum_sb += sb_ms; sum_st += stall; sum_pt += pt_dur;
            if (stall > max_st) max_st = stall;
            ++n_ok;
          }
        }
        if (n_ok > 0) {
          std::fprintf(stderr,
                       "[TC2_U_LA_TIMING] L=%u S=%u n=%d mean_ta_us=%.1f mean_sb_us=%.1f "
                       "mean_stall_us=%.1f max_stall_us=%.1f mean_pt_us=%.1f total_stall_ms=%.3f\n",
                       L, S, n_ok, 1e3 * sum_ta / n_ok, 1e3 * sum_sb / n_ok,
                       1e3 * sum_st / n_ok, 1e3 * max_st, 1e3 * sum_pt / n_ok, sum_st);
          std::fflush(stderr);
        }
      }
    }
#endif
    prof_sess.finish(ctx.stream, dims.L, dims.N_msa);
    return TC2_OK;
  }

  // Pair-only forward loop across 1..48 blocks.
  // Invariant: validate S1_NOPS route provenance and route 48-block S1
  // geometry through paired sm90_run_tm_pair_s1_fwd so T4 (tm_ps==0) and T1 (tm_l_pad%64!=0) work.
  if (save_mode) {
    for (uint32_t b = 0; b < dims.N_blocks; ++b) {
      const Tc2BlockTapeDesc& bt = plan.blocks[b];
      if (block_has_tm_all(bt, sm90) &&
          (bt.tm_ps[0].bytes == 0ULL || bt.tm_ps[1].bytes == 0ULL ||
           (!sm90 && (bt.tm_gs[0].bytes == 0ULL || bt.tm_gs[1].bytes == 0ULL))) &&
          (!sm90 || !sm90_tm_nops_route_ok(ops, bt, dims.L) ||
           ![]() noexcept {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
             return sm90_s1_enabled() && sm90_s1_bwd_enabled();
#else
             return false;
#endif
           }())) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      }
    }
  }
  const bool raw_blk = (!full_evo) && ((rp.run_flags & kRunFlagRawBlockPayload) != 0u);
  const bool inc_pt = (!full_evo) && ((rp.run_flags & kRunFlagIncludePairTrans) != 0u);
  if (raw_blk && dims.N_blocks != 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  if (inc_pt && !ops->pair_trans_fwd) {
    return TC2_ERR_INVALID_ARG;
  }
  const void* cur_z = z_in.ptr;
  for (uint32_t b = 0; b < dims.N_blocks; ++b) {
    const Tc2BlockTapeDesc& bt = plan.blocks[b];
    const Tc2BlockWeightOffsets bw =
        raw_blk ? raw_block_weights_desc(ctx.arch_id)
                : block_weights_desc(ctx.arch_id, dims.N_blocks, b);
    const bool last_blk = (b + 1u == dims.N_blocks);
    const bool has_zb = save_mode && ((bt.save_mask & TC2_SAVE_Z_BOUNDS) != 0u) &&
                        bt.z_bounds[1].bytes > 0 && bt.z_bounds[2].bytes > 0 &&
                        bt.z_bounds[3].bytes > 0 && bt.z_bounds[4].bytes > 0;
    const bool po_save_tm = save_mode && block_has_tm_all(bt, sm90);
    const bool po_save_pt = inc_pt && save_mode && block_has_pt_all(bt);
    const bool po_tm_nops_blk =
        sm90 && po_save_tm && (bt.tm_ps[0].bytes == 0ULL || bt.tm_ps[1].bytes == 0ULL);
    const auto ta_dir_saved = [&](int d) noexcept {
      return save_mode && bt.ta_o[d].bytes > 0 && bt.ta_lse[d].bytes > 0 &&
             bt.ta_qkvg[d].bytes > 0 && bt.ta_bias[d].bytes > 0 &&
             (sm90 || bt.ta_st_in[d].bytes > 0);
    };

    const bool po_mx_z0 = save_mode && ((bt.tape_fmt_mask & TC2_TAPE_FMT_Z0) != 0u);
    const bool po_mx_zb = save_mode && ((bt.tape_fmt_mask & TC2_TAPE_FMT_Z_BOUNDS) != 0u);
    const bool po_mx_ta_o = save_mode && ((bt.tape_fmt_mask & TC2_TAPE_FMT_TA_O) != 0u);
    (void)po_mx_z0; (void)po_mx_zb; (void)po_mx_ta_o;

    // Save block entry checkpoint for TIER_1 and above.
    if (save_mode && bt.pair_in.bytes > 0) {
#if defined(TC2_HAS_CUDA)
      const Tc2Status cp = po_mx_z0
                               ? mxfp8_save_z_if_fmt(true, cur_z, tape_u8, ctx.tape_bytes, bt.pair_in, t_elems, ctx.stream)
                               : tc2_trunk_copy_async(tape_u8 + bt.pair_in.offset, cur_z, pair_b, ctx.stream);
#else
      const Tc2Status cp = tc2_trunk_copy_async(
          tape_u8 + bt.pair_in.offset, cur_z, pair_b, ctx.stream);
#endif
      if (cp != TC2_OK) return cp;
    }

    // Choose non-aliasing destination buffers for the 4 (or 5 with pair_trans) pair sublayers.
    const bool po_has_zb_bf16 = has_zb && !po_mx_zb;
    void* z1 = po_has_zb_bf16 ? (tape_u8 + bt.z_bounds[1].offset) : ((cur_z == ping) ? pong : ping);
    void* z2 = po_has_zb_bf16 ? (tape_u8 + bt.z_bounds[2].offset) : ((z1 == ping) ? pong : ping);
    void* z3 = po_has_zb_bf16 ? (tape_u8 + bt.z_bounds[3].offset) : ((z2 == ping) ? pong : ping);
    void* z4 = (!inc_pt && last_blk)
                   ? z_out.ptr
                   : (po_has_zb_bf16 ? (tape_u8 + bt.z_bounds[4].offset) : ((z3 == ping) ? pong : ping));
    void* z5 = last_blk ? z_out.ptr : (po_has_zb_bf16 ? ping : ((z4 == ping) ? pong : ping));

    // 1+2. TriMul outgoing & incoming (paired S1 on Hopper when active).
#if defined(TC2_HAS_CUDA)
    const uint64_t po_replay_base = save_mode ? build_persistent_layout(plan, bt, dims).replay_base : 0ULL;
    const bool po_fp8_tm = fp8_sm120_tm_block_ok(plan, bt, dims, po_replay_base, fp8_active, fp8_tm_req);
    const FwdStageLayout po_fsl = (save_mode && bt.tape_fmt_mask != 0u)
                                      ? build_fwd_stage_layout(plan, bt, dims, po_fp8_tm)
                                      : FwdStageLayout{};
    const bool po_mx_tm_stage = po_save_tm && !po_fp8_tm &&
                                ((bt.tape_fmt_mask & (TC2_TAPE_FMT_TM_TRI | TC2_TAPE_FMT_TM_PLANES)) != 0u);
    Tc2ExecContext po_tm_stage_ctx = sub_ctx;
    Tc2BlockTapeDesc po_tm_stage_bt = bt;
    if (po_mx_tm_stage) {
      if (!fwd_stage_base) return TC2_ERR_INVALID_ARG;
      po_tm_stage_ctx.tape_base = fwd_stage_base;
      po_tm_stage_ctx.tape_bytes = max_fwd_stage;
      po_tm_stage_bt = mxfp8_make_tm_stage_desc(
          bt, max_fwd_stage, po_fsl.tm_tri, po_fsl.tm_st_in, po_fsl.tm_st_out,
          po_fsl.tm_planes, po_fsl.tm_ps, po_fsl.tm_gs);
    }
    const Tc2ExecContext* po_tm_ctx = po_mx_tm_stage ? &po_tm_stage_ctx : &sub_ctx;
    const Tc2BlockTapeDesc* po_tm_bt = po_mx_tm_stage ? &po_tm_stage_bt : &bt;
#else
    const bool po_fp8_tm = false;
    const Tc2ExecContext* po_tm_ctx = &sub_ctx;
    const Tc2BlockTapeDesc* po_tm_bt = &bt;
#endif
    const uint8_t* po_keep0 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, dims.L, dims.C_z) : nullptr;
    const uint8_t* po_keep1 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, dims.L, dims.C_z) : nullptr;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
    const bool po_use_sm90_s1 = (!po_fp8_tm) &&
        sm90_can_use_s1(ops, *po_tm_ctx, *po_tm_bt, po_save_tm, /*bias_seam_active=*/false, dims.L);
    if (po_tm_nops_blk && !po_use_sm90_s1) {
      return TC2_ERR_UNSUPPORTED_ARCH;
    }
    if (po_use_sm90_s1) {
      const Tc2Status st = sm90_run_tm_pair_s1_fwd(
          *po_tm_ctx, dims, masks, bw, *po_tm_bt, rp, cur_z, z1, z1, z2,
          po_keep0, po_keep1, use_drop ? pair_kr_f32 : nullptr, po_save_tm);
      if (st != TC2_OK) return st;
      if (po_mx_tm_stage) {
        const Tc2Status cst = mxfp8_commit_tm_stage_to_tape(
            bt, po_tm_stage_bt, fwd_stage_base, tape_u8, ctx.tape_bytes, ctx.stream);
        if (cst != TC2_OK) return cst;
      }
      const Tc2Status sz1 = mxfp8_save_z_if_fmt(has_zb && po_mx_zb, z1, tape_u8, ctx.tape_bytes, bt.z_bounds[1], t_elems, ctx.stream);
      if (sz1 != TC2_OK) return sz1;
      const Tc2Status sz2 = mxfp8_save_z_if_fmt(has_zb && po_mx_zb, z2, tape_u8, ctx.tape_bytes, bt.z_bounds[2], t_elems, ctx.stream);
      if (sz2 != TC2_OK) return sz2;
    } else
#else
    if (po_tm_nops_blk) {
      return TC2_ERR_UNSUPPORTED_ARCH;
    }
#endif
    {
      {
        Tc2TriMulFwdArgs a{};
        a.ctx = po_tm_ctx; a.dims = &dims; a.masks = &masks;
        a.weights = &bw.trimul_out; a.tape = po_tm_bt;
        a.z_in = make_const_pair_view(cur_z, dims.L, dims.C_z);
        a.z_out = make_pair_view(z1, dims.L, dims.C_z);
        if (!sm90 && !po_fp8_tm) a.ln_stats_out = Tc2LnStatsOut{seam_buf, t_elems, 2ULL, 8ULL, 1u, {0u}};
        a.keep_u8 = po_keep0;
        a.keep_rate_ptr = use_drop ? pair_kr_f32 : nullptr;
        a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
        a.outgoing = 1; a.add_residual = 1; a.save_for_bwd = po_save_tm ? 1 : 0;
#if defined(TC2_HAS_CUDA)
        const Tc2Status st = po_fp8_tm ? fp8_run_sm120_tm_fwd(&a, fp8_f16_acc) : ops->trimul_fwd(&a);
#else
        (void)po_fp8_tm;
        const Tc2Status st = ops->trimul_fwd(&a);
#endif
        if (st != TC2_OK) return st;
#if defined(TC2_HAS_CUDA)
        const Tc2Status sz1 = mxfp8_save_z_if_fmt(has_zb && po_mx_zb, z1, tape_u8, ctx.tape_bytes, bt.z_bounds[1], t_elems, ctx.stream);
        if (sz1 != TC2_OK) return sz1;
#endif
      }
      {
        Tc2TriMulFwdArgs a{};
        a.ctx = po_tm_ctx; a.dims = &dims; a.masks = &masks;
        a.weights = &bw.trimul_in; a.tape = po_tm_bt;
        a.z_in = make_const_pair_view(z1, dims.L, dims.C_z);
        a.z_out = make_pair_view(z2, dims.L, dims.C_z);
        if (!sm90 && !po_fp8_tm) a.prev_ln_stats = seam_buf;
        a.keep_u8 = po_keep1;
        a.keep_rate_ptr = use_drop ? pair_kr_f32 : nullptr;
        a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
        a.outgoing = 0; a.add_residual = 1; a.save_for_bwd = po_save_tm ? 1 : 0;
#if defined(TC2_HAS_CUDA)
        const Tc2Status st = po_fp8_tm ? fp8_run_sm120_tm_fwd(&a, fp8_f16_acc) : ops->trimul_fwd(&a);
#else
        const Tc2Status st = ops->trimul_fwd(&a);
#endif
        if (st != TC2_OK) return st;
#if defined(TC2_HAS_CUDA)
        if (po_mx_tm_stage) {
          const Tc2Status cst = mxfp8_commit_tm_stage_to_tape(
              bt, po_tm_stage_bt, fwd_stage_base, tape_u8, ctx.tape_bytes, ctx.stream);
          if (cst != TC2_OK) return cst;
        }
        const Tc2Status sz2 = mxfp8_save_z_if_fmt(has_zb && po_mx_zb, z2, tape_u8, ctx.tape_bytes, bt.z_bounds[2], t_elems, ctx.stream);
        if (sz2 != TC2_OK) return sz2;
#endif
      }
    }

    // 3. TriAttn starting
    {
      Tc2TriAttnFwdArgs a{};
      a.ctx = &sub_ctx; a.dims = &dims; a.masks = &masks;
      a.weights = &bw.triattn_start; a.tape = &bt;
      a.z_in = make_const_pair_view(z2, dims.L, dims.C_z);
      a.z_out = make_pair_view(z3, dims.L, dims.C_z);
      a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 2, dims.L, dims.C_z) : nullptr;
      a.keep_rate_ptr = use_drop ? pair_kr_f32 : nullptr;
      a.eps = rp.eps_ta; a.ending = 0; a.add_residual = 1; a.save_for_bwd = ta_dir_saved(0) ? 1 : 0;
      a.reserved = ta_rsv;
#if defined(TC2_HAS_CUDA)
      const Tc2Status st = (ta_dir_saved(0) && po_mx_ta_o)
                               ? mxfp8_run_ta_fwd(ops, &a, false, fwd_stage_base, max_fwd_stage, po_fsl)
                               : ops->triattn_fwd(&a);
#else
      const Tc2Status st = ops->triattn_fwd(&a);
#endif
      if (st != TC2_OK) return st;
#if defined(TC2_HAS_CUDA)
      const Tc2Status sz3 = mxfp8_save_z_if_fmt(has_zb && po_mx_zb, z3, tape_u8, ctx.tape_bytes, bt.z_bounds[3], t_elems, ctx.stream);
      if (sz3 != TC2_OK) return sz3;
#endif
    }

    // 4. TriAttn ending
    {
      Tc2TriAttnFwdArgs a{};
      a.ctx = &sub_ctx; a.dims = &dims; a.masks = &masks;
      a.weights = &bw.triattn_end; a.tape = &bt;
      a.z_in = make_const_pair_view(z3, dims.L, dims.C_z);
      a.z_out = make_pair_view(z4, dims.L, dims.C_z);
      a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 3, dims.L, dims.C_z) : nullptr;
      a.keep_rate_ptr = use_drop ? pair_kr_f32 : nullptr;
      a.eps = rp.eps_ta; a.ending = 1; a.add_residual = 1; a.save_for_bwd = ta_dir_saved(1) ? 1 : 0;
      a.reserved = ta_rsv;
#if defined(TC2_HAS_CUDA)
      const Tc2Status st = (ta_dir_saved(1) && po_mx_ta_o)
                               ? mxfp8_run_ta_fwd(ops, &a, false, fwd_stage_base, max_fwd_stage, po_fsl)
                               : ops->triattn_fwd(&a);
#else
      const Tc2Status st = ops->triattn_fwd(&a);
#endif
      if (st != TC2_OK) return st;
#if defined(TC2_HAS_CUDA)
      const Tc2Status sz4 = mxfp8_save_z_if_fmt(has_zb && po_mx_zb, z4, tape_u8, ctx.tape_bytes, bt.z_bounds[4], t_elems, ctx.stream);
      if (sz4 != TC2_OK) return sz4;
#endif
    }

    // 5. Optional fused PairTransition (Stage-1.5 zero-copy 5-sublayer pair step)
    void* blk_out = z4;
    if (inc_pt) {
      Tc2PairTransFwdArgs a{};
      a.ctx = &sub_ctx; a.dims = &dims; a.masks = &masks;
      a.weights = &bw.pair_trans; a.tape = po_save_pt ? &bt : nullptr;
      a.z_in = make_const_pair_view(z4, dims.L, dims.C_z);
      a.z_out = make_pair_view(z5, dims.L, dims.C_z);
      a.eps = rp.eps_pt; a.add_residual = 1; a.save_for_bwd = po_save_pt ? 1 : 0;
#if defined(TC2_HAS_CUDA)
      const Tc2Status st = fp8_run_pt_fwd_or_fallback(ops, use_fp8_pt, &a, fp8_f16_acc);
#else
      const Tc2Status st = ops->pair_trans_fwd(&a);
#endif
      if (st != TC2_OK) return st;
      blk_out = z5;
    }

    if (tap_out_ptr && effective_tap == static_cast<int32_t>(b)) {
      const Tc2Status cp = tc2_trunk_copy_async(tap_out_ptr, blk_out, pair_b, ctx.stream);
      if (cp != TC2_OK) return cp;
    }
    if (block_summary_ptr) {
      const Tc2Status sm = tc2_trunk_pair_summary_async(
          blk_out, static_cast<uint64_t>(dims.L) * dims.L * dims.C_z,
          block_summary_ptr + static_cast<size_t>(b) * 2, ctx.stream);
      if (sm != TC2_OK) return sm;
    }

    cur_z = blk_out;
  }

  return TC2_OK;
}

Tc2Status run_evoformer_bwd(
    const Tc2ArchOps* ops,
    const Tc2ExecContext& ctx,
    const Tc2Dims& dims,
    const Tc2MaskViews& masks,
    const Tc2TapePlan& plan,
    const Tc2TrunkRunParams& rp,
    const Tc2BackwardGradInputs& grads,
    const uint8_t* keep_main_msa_u8,
    const uint8_t* keep_main_pair_u8,
    const float* msa_kr_f32,
    const float* pair_kr_f32,
    Tc2TensorView dm_out,
    Tc2TensorView dz_out) {
  (void)keep_main_msa_u8;
  (void)msa_kr_f32;
  (void)dm_out;
  if (!ops || !grads.dZ.ptr || !dz_out.ptr || !masks.seq_mask_u8) {
    return TC2_ERR_INVALID_ARG;
  }
  if (dims.N_blocks == 0u || dims.N_blocks > TC2_MAX_EVOFORMER_BLOCKS ||
      plan.num_blocks > TC2_MAX_EVOFORMER_BLOCKS || dims.N_blocks > plan.num_blocks ||
      dims.C_z != 128u || dims.L == 0u || dims.L > 2048u) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2Status mx_vst = mxfp8_validate_plan_and_f16_acc(plan, dims, rp, /*check_blocks=*/true);
  if (mx_vst != TC2_OK) return mx_vst;
  if (plan.preset_effective == TC2_TAPE_TIER_0_NONE) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool full_evo = (rp.mode == TC2_MODE_FULL_EVO);
  if (!full_evo && rp.mode != TC2_MODE_PAIR_ONLY) {
    return TC2_ERR_INVALID_ARG;
  }
  if (full_evo) {
    if (check_full_evo_bwd_ops(ops) != TC2_OK) return TC2_ERR_UNSUPPORTED_ARCH;
    if (!grads.dM.ptr || !dm_out.ptr || !masks.msa_mask_u8 || dims.C_m != 256u ||
        dims.N_msa == 0u || dims.N_msa > 8u) {
      return TC2_ERR_INVALID_ARG;
    }
  } else {
    if (!ops->trimul_fwd || !ops->triattn_fwd || !ops->trimul_bwd || !ops->triattn_bwd) {
      return TC2_ERR_INVALID_ARG;
    }
  }
  if (!ctx.cublas_ws_ptr || ctx.cublas_ws_bytes < TC2_CUBLAS_WS_BYTES) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!ctx.tape_base || ctx.tape_bytes < plan.total_tape_bytes) {
    return TC2_ERR_OOM;
  }
  uint64_t extra_need = 0;
  if (!compute_harness_extra_scratch_bytes_checked(plan.arch_id, dims.L, dims.N_msa, rp.mode, &extra_need)) {
    return TC2_ERR_OVERFLOW;
  }
  uint64_t min_scratch = 0;
  if (!CheckedOffset::checked_add(plan.peak_scratch_bytes, extra_need, &min_scratch)) {
    return TC2_ERR_OVERFLOW;
  }
  if (!ctx.scratch_ptr || ctx.scratch_bytes < min_scratch) {
    return TC2_ERR_OOM;
  }
  if (plan.abi_version != TC2_TRUNK_ABI_VERSION || plan.arch_id != ctx.arch_id ||
      plan.L != dims.L || (full_evo && plan.N_msa != dims.N_msa)) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool sm90 = is_sm90_family(plan.arch_id);
#if defined(TC2_HAS_CUDA)
  const ResolvedW6Flags rf = resolve_w6_run_flags(
      rp.run_flags, static_cast<int>(ctx.device_ordinal), sm90, plan.arch_id, rp.mode);
  const bool fp8_unsafe_bwd = fp8_bwd_unsafe_enabled();
  const bool fp8_bwd_guarded = !fp8_unsafe_bwd;
  const bool fp8_active = rf.fp8_active && !fp8_bwd_guarded;
  const ScopedFp8RunAuth fp8_auth(
      ((rp.run_flags & TC2_RUNFLAG_EXPLICIT) != 0u) &&
      ((rp.run_flags & TC2_RUNFLAG_FP8) != 0u) &&
      fp8_active);
#if TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
  const bool is_mx_dev =
      (rp.mode == TC2_MODE_FULL_EVO) && fp8_active && mxfp8_dev_ok(static_cast<int>(ctx.device_ordinal));
  if (is_mx_dev && rf.fp8_f16_acc != 0) return TC2_ERR_INVALID_ARG;
  const ScopedMxFp8Cache mx_cache(
      is_mx_dev, static_cast<int>(ctx.device_ordinal),
      ctx.weight_slab_base, dims.N_blocks, rp.mxfp8_slab_epoch, plan.arch_id);
#else
  const bool is_mx_dev = false;
  (void)is_mx_dev;
#endif
  if (fp8_active) {
    const Tc2Status fp8_ws = ensure_fp8_warmed_once(static_cast<int>(ctx.device_ordinal), ctx.stream);
    if (fp8_ws != TC2_OK) return fp8_ws;
  }
  if (plan.fp8_tape_mode != 0u) {
    const Tc2Status mx_ws = ensure_w4_warmed_once(static_cast<int>(ctx.device_ordinal), ctx.stream);
    if (mx_ws != TC2_OK) return mx_ws;
  }
  bool use_fp8_pt = rf.use_fp8_pt;
#if TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
  bool fp8_tm_req = rf.fp8_tm_req && (!is_mx_dev || dims.L > 256u || rf.fp8_tm_explicit_on);
#else
  bool fp8_tm_req = rf.fp8_tm_req;
#endif
  apply_fp8_bwd_guard(/*is_bwd_or_save=*/true, fp8_unsafe_bwd, &use_fp8_pt, &fp8_tm_req);
  const int fp8_f16_acc = rf.fp8_f16_acc;
  const int ta_tape_mode_pin = rf.ta_tape_mode;
  const bool ta_inline_bt_pin = rf.ta_inline_bt;
#else
  const bool is_mx_dev = false;
  (void)is_mx_dev;
  const bool fp8_active = false;
  const bool use_fp8_pt = false;
  const bool fp8_tm_req = false;
  const int fp8_f16_acc = 1;
  const int ta_tape_mode_pin = 0;
  const bool ta_inline_bt_pin = false;
  (void)fp8_active;
  (void)use_fp8_pt;
  (void)fp8_tm_req;
  (void)fp8_f16_acc;
#endif
  const uint8_t ta_rsv = ta_args_flags(ta_tape_mode_pin, ta_inline_bt_pin);
  const bool raw_blk_bwd = (!full_evo) && ((rp.run_flags & kRunFlagRawBlockPayload) != 0u);
  const bool inc_pt_bwd = (!full_evo) && ((rp.run_flags & kRunFlagIncludePairTrans) != 0u);
  if (raw_blk_bwd && dims.N_blocks != 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  if (inc_pt_bwd && (!ops->pair_trans_fwd || !ops->pair_trans_bwd)) {
    return TC2_ERR_INVALID_ARG;
  }
  // Reject unsupported partial PAIR_ONLY masks before generic plan verification.
  if (!full_evo) {
    for (uint32_t b = 0; b < dims.N_blocks; ++b) {
      const Tc2BlockTapeDesc& bt = plan.blocks[b];
      const bool has_zb_flag = ((bt.save_mask & TC2_SAVE_Z_BOUNDS) != 0u);
      const bool has_zb = has_zb_flag &&
                          bt.z_bounds[1].bytes > 0 && bt.z_bounds[2].bytes > 0 &&
                          bt.z_bounds[3].bytes > 0 && bt.z_bounds[4].bytes > 0;
      const bool has_tm_any = block_has_tm_any(bt);
      const bool has_tm_all = block_has_tm_all(bt, sm90);
      const bool has_ta_any = block_has_ta_any(bt);
      const bool has_ta_all = block_has_ta_all(bt, sm90);
      const bool has_pt_any = block_has_pt_any(bt);
      const bool has_pt_all = block_has_pt_all(bt);
      if (has_tm_any != has_tm_all || has_ta_any != has_ta_all ||
          !(has_zb == has_tm_all && has_zb == has_ta_all) ||
          (inc_pt_bwd && (has_pt_any != has_pt_all || has_zb != has_pt_all))) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      }
      if (has_tm_all &&
          (bt.tm_ps[0].bytes == 0ULL || bt.tm_ps[1].bytes == 0ULL ||
           (!sm90 && (bt.tm_gs[0].bytes == 0ULL || bt.tm_gs[1].bytes == 0ULL))) &&
          (!sm90 || !sm90_tm_nops_route_ok(ops, bt, dims.L) ||
           ![]() noexcept {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
             return sm90_s1_enabled() && sm90_s1_bwd_enabled();
#else
             return false;
#endif
           }())) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      }
    }
  }
  {
    const Tc2Status vst = verify_tape_plan_cpp(plan, nullptr);
    if (vst != TC2_OK) return vst;
    for (uint32_t b = 0; b < dims.N_blocks; ++b) {
      if (full_evo && plan.blocks[b].opm_first != (dims.opm_first ? 1u : 0u)) return TC2_ERR_INVALID_ARG;
    }
  }
  const Tc2Status sh = check_slab_base(ctx);
  if (sh != TC2_OK) return sh;
  uint64_t t_elems = 0, pair_b = 0, pair_aligned = 0, m_rows = 0, msa_b = 0, msa_aligned = 0, seam_aligned = 0, pp_bytes = 0;
  if (!CheckedOffset::checked_mul(dims.L, dims.L, &t_elems) ||
      !CheckedOffset::checked_mul(t_elems, static_cast<uint64_t>(dims.C_z) * 2ULL, &pair_b) ||
      !CheckedOffset::checked_align_up(pair_b, TC2_CACHE_ALIGN, &pair_aligned) ||
      !CheckedOffset::checked_align_up(t_elems * 8ULL, TC2_CACHE_ALIGN, &seam_aligned) ||
      !CheckedOffset::checked_mul(dims.N_msa, dims.L, &m_rows) ||
      !CheckedOffset::checked_mul(m_rows, static_cast<uint64_t>(dims.C_m) * 2ULL, &msa_b) ||
      (full_evo && !CheckedOffset::checked_align_up(msa_b, TC2_CACHE_ALIGN, &msa_aligned)) ||
      !CheckedOffset::checked_add(2ULL * pair_aligned + seam_aligned, 2ULL * msa_aligned, &pp_bytes) ||
      ctx.scratch_bytes < pp_bytes) {
    return TC2_ERR_OVERFLOW;
  }
  const uint64_t end_aligned = ctx.scratch_bytes & ~(uint64_t(TC2_CACHE_ALIGN) - 1ULL);
  if (end_aligned < pp_bytes || end_aligned - pp_bytes < plan.peak_scratch_bytes) {
    return TC2_ERR_OOM;
  }
  const uint64_t usable_scratch = end_aligned - pp_bytes;
  auto* extra_base = static_cast<uint8_t*>(ctx.scratch_ptr) + usable_scratch;
  auto* seam_buf = reinterpret_cast<float*>(extra_base);
  void* dz_ping = extra_base + seam_aligned;
  void* dz_pong = extra_base + seam_aligned + pair_aligned;
  void* dm_ping = full_evo ? (extra_base + seam_aligned + 2ULL * pair_aligned) : nullptr;
  void* dm_pong = full_evo ? (extra_base + seam_aligned + 2ULL * pair_aligned + msa_aligned) : nullptr;
  auto* tape_u8 = static_cast<uint8_t*>(ctx.tape_base);
  auto* persistent_base = static_cast<uint8_t*>(ctx.scratch_ptr);
  const bool use_drop = (rp.use_dropout != 0u) && (keep_main_pair_u8 != nullptr) &&
                        (pair_kr_f32 != nullptr) &&
                        (!full_evo || (keep_main_msa_u8 != nullptr && msa_kr_f32 != nullptr));

  // Upfront fail-fast check across ALL blocks so invalid masks/slices reject before launching kernels.
  for (uint32_t b = 0; b < dims.N_blocks; ++b) {
    const Tc2BlockTapeDesc& bt = plan.blocks[b];
    const bool has_zb_flag = ((bt.save_mask & TC2_SAVE_Z_BOUNDS) != 0u);
    const T2zFlags bt_t2z = t2z_flags_for(
        plan.arch_id, plan.num_blocks, dims.L, dims.N_msa, bt.ta_y_cols,
        bt.db_atomic != 0u, bt.save_mask, &bt);
    const bool has_zb = has_zb_flag && block_zb_valid(bt, bt_t2z, /*require_z0=*/full_evo);
    if (has_zb_flag && !has_zb) return TC2_ERR_INVALID_ARG;
    if (full_evo) {
      if (dims.opm_first != 0u && has_zb && !block_has_mt_all(bt)) {
        return TC2_ERR_INVALID_ARG;
      }
      if (bt.msa_in.bytes == 0) return TC2_ERR_INVALID_ARG;
      const bool b_ta_olse = block_has_ta_olse_only(bt, sm90, dims.L);
      if (b_ta_olse && (!has_zb || !ta_olse_route_ok(ops, bt, sm90, dims.L))) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      }
      if (bt_t2z.keep_tm_tri &&
          (!sm90 || !block_has_t2_tri_only(bt, true, dims.L) ||
           !b_ta_olse || !sm90_ta_olse_route_ok(ops, dims.L) ||
           ![]() noexcept {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
             return sm90_s1_enabled() && sm90_s1_bwd_enabled();
#else
             return false;
#endif
           }())) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      }
      if (sm90 && block_has_tm_all(bt, true) &&
          (bt.tm_ps[0].bytes == 0ULL || bt.tm_ps[1].bytes == 0ULL) &&
          (!sm90_tm_nops_route_ok(ops, bt, dims.L) ||
           ![]() noexcept {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
             return sm90_s1_enabled() && sm90_s1_bwd_enabled();
#else
             return false;
#endif
           }())) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      }
      if (!sm90 && block_has_tm_all(bt, false) &&
          (bt.tm_ps[0].bytes == 0ULL || bt.tm_ps[1].bytes == 0ULL ||
           bt.tm_gs[0].bytes == 0ULL || bt.tm_gs[1].bytes == 0ULL)) {
#if defined(TC2_HAS_CUDA)
        const bool b_fp8_tm_chk = fp8_sm120_tm_block_ok(
            plan, bt, dims, build_persistent_layout(plan, bt, dims).replay_base,
            fp8_active, fp8_tm_req);
#else
        const bool b_fp8_tm_chk = false;
#endif
        if (!b_fp8_tm_chk &&
            !sm120_tm_nops_route_ok(ops, static_cast<int>(ctx.device_ordinal),
                                    plan.arch_id, plan.num_blocks, bt, dims.L, b_fp8_tm_chk)) {
          return TC2_ERR_UNSUPPORTED_ARCH;
        }
      }
    } else {
      const bool has_tm_any = block_has_tm_any(bt);
      const bool has_tm_all = block_has_tm_all(bt, sm90);
      const bool has_ta_any = block_has_ta_any(bt);
      const bool has_ta_all = block_has_ta_all(bt, sm90);
      const bool has_pt_any = block_has_pt_any(bt);
      const bool has_pt_all = block_has_pt_all(bt);
      if (has_tm_any != has_tm_all || has_ta_any != has_ta_all ||
          !(has_zb == has_tm_all && has_zb == has_ta_all) ||
          (inc_pt_bwd && (has_pt_any != has_pt_all || has_zb != has_pt_all))) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      }
      if (has_tm_all &&
          (bt.tm_ps[0].bytes == 0ULL || bt.tm_ps[1].bytes == 0ULL ||
           (!sm90 && (bt.tm_gs[0].bytes == 0ULL || bt.tm_gs[1].bytes == 0ULL))) &&
          (!sm90 || !sm90_tm_nops_route_ok(ops, bt, dims.L) ||
           ![]() noexcept {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
             return sm90_s1_enabled() && sm90_s1_bwd_enabled();
#else
             return false;
#endif
           }())) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      }
    }
    if (bt.pair_in.bytes == 0) return TC2_ERR_INVALID_ARG;
  }

  if (full_evo) {
    ProfSession prof_sess(ctx.stream, /*num_phases=*/2, /*base_phase=*/2, dims.N_blocks);
    const bool prof = prof_sess.active();
    const void* cur_dm = grads.dM.ptr;
    const void* cur_dz = grads.dZ.ptr;
    const uint64_t m_elems = static_cast<uint64_t>(dims.N_msa) * dims.L * dims.C_m;
    const uint64_t z_elems = static_cast<uint64_t>(dims.L) * dims.L * dims.C_z;
    const uint32_t L = dims.L, S = dims.N_msa, Cz = dims.C_z, Cm = dims.C_m;
#if defined(TC2_HAS_CUDA)
    const bool want_bwd_fork = host_env_default_on("AFM_FORK_DAG", "TC2_TRUNK_FORK_DAG") &&
                               (dims.opm_first != 0u) && (ctx.stream != nullptr);
    const bool sb_nocublas_bwd = msa_sb_nocublas_bwd(ops, L, S);
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
    const bool sm90_bwd_s1_ok = !v7_sm90_tm_legacy_enabled() && sm90_s1_enabled() && sm90_s1_bwd_enabled();
    const uint32_t sm90_bwd_tm_max = v7_sm90_tm_legacy_enabled()
                                           ? 256u
                                           : (sm90_bwd_s1_ok ? 2048u : 512u);
    const bool sm90_bwd_l_align_ok = ((L & 7u) == 0u) ||
                                     (L <= 256u && sm90_tm_c4_enabled() && sm90_ta_w8_enabled()) ||
                                     (L > 256u && sm90_bwd_s1_ok && sm90_ta_w8_enabled());
    const bool sm90_bwd_full_nocublas =
        sm90 && sm90_full_fork_enabled() && sb_nocublas_bwd &&
        (L >= 128u) && (L <= sm90_bwd_tm_max) && sm90_bwd_l_align_ok &&
        ops->trimul_bwd == &tc2_w5_sm90a_trimul_bwd &&
        ops->triattn_bwd == &tc2_w5_sm90a_triattn_bwd &&
        ops->pair_trans_bwd == &pair_trans_sm90a_bwd;
    const bool sm120_bwd_full_nocublas = false;
    const int bwd_tm_mode = sm90_bwd_full_nocublas ? 2 : 0;
    const bool can_arch_bwd_fork =
        sm90 && (sm90_bwd_full_nocublas ||
                 (L > 256u && ops->triattn_bwd == &tc2_w5_sm90a_triattn_bwd &&
                  ops->pair_trans_bwd == &pair_trans_sm90a_bwd));
#else
    const bool sm90_bwd_full_nocublas = false;
    const bool sm120_bwd_full_nocublas =
        (!sm90) && is_sm8x_or_120_fuse_arch(plan.arch_id) && (!fp8_tm_req || is_mx_dev) &&
        sb_nocublas_bwd && sm120_tm_bwd_nocublas(L) &&
        ops->trimul_bwd == &tc2_w5_sm120a_trimul_bwd &&
        ops->triattn_bwd == &tc2_w5_sm120a_triattn_bwd &&
        ops->pair_trans_bwd == &pair_trans_sm120a_bwd;
    const int bwd_tm_mode = sm120_bwd_full_nocublas ? sm120_bwd_fork_mode(L) : 0;
    const bool can_arch_bwd_fork = (!sm90);
#endif
    (void)sm90_bwd_full_nocublas;
    (void)sm120_bwd_full_nocublas;
    ScopedForkDagSlot bwd_fork_slot;
    std::unique_lock<std::mutex> bwd_fork_lock;
    if (want_bwd_fork && can_arch_bwd_fork) {
      bwd_fork_slot = acquire_fork_dag_slot(
          static_cast<int>(ctx.device_ordinal), ctx.stream, stream_capturing(ctx.stream));
      if (bwd_fork_slot && bwd_fork_slot->ready.load(std::memory_order_acquire)) {
        bwd_fork_lock = std::unique_lock<std::mutex>(bwd_fork_slot->mu);
      } else {
        bwd_fork_slot.reset();
      }
    }
    const uint64_t sb_bwd_need = compute_sb_bwd_scratch_bytes(L, S);
    bool bwd_fork_logged = false;
#else
    (void)z_elems;
#endif

    for (int64_t bi = static_cast<int64_t>(dims.N_blocks) - 1; bi >= 0; --bi) {
      const uint32_t b = static_cast<uint32_t>(bi);
      const Tc2BlockTapeDesc& bt = plan.blocks[b];
      const Tc2BlockWeightOffsets bw = block_weights_desc(ctx.arch_id, dims.N_blocks, b);
      const PersistentLayout pl = build_persistent_layout(plan, bt, dims);
      const bool first_blk = (b == 0u);
      const T2zFlags blk_t2z = t2z_flags_for(
          plan.arch_id, plan.num_blocks, dims.L, dims.N_msa, bt.ta_y_cols,
          bt.db_atomic != 0u, bt.save_mask, &bt);
      const bool has_zb = block_zb_valid(bt, blk_t2z, /*require_z0=*/true);
      const bool z2_missing = has_zb && (bt.z_bounds[1].bytes == 0ULL);
      const bool z3_missing = has_zb && (bt.z_bounds[2].bytes == 0ULL);
      const bool has_t2_tri = has_zb && sm90 && block_has_t2_tri_only(bt, true, dims.L);
      const bool has_mt = block_has_mt_all(bt);
      const bool has_tm_bwd = block_has_tm_all(bt, sm90);
      const bool has_ta_bwd = block_has_ta_all(bt, sm90);
      const bool has_ta_olse_only = has_zb && block_has_ta_olse_only(bt, sm90, dims.L);
      const bool has_pt = block_has_pt_all(bt);

      const bool need_opm_msa_replay = !(has_zb && has_mt);
      const bool need_tm_replay = !(has_zb && has_tm_bwd);
      const bool need_ta_replay = !(has_zb && has_ta_bwd);
      const bool need_pt_replay = !(has_zb && has_pt);
#if defined(TC2_HAS_CUDA)
      const bool blk_fp8_tm = fp8_sm120_tm_block_ok(plan, bt, dims, pl.replay_base, fp8_active, fp8_tm_req);
#else
      const bool blk_fp8_tm = false;
#endif

      Tc2ExecContext tape_sub_ctx = ctx;
      tape_sub_ctx.scratch_ptr = persistent_base + pl.replay_base;
      tape_sub_ctx.scratch_bytes = (usable_scratch > pl.replay_base) ? (usable_scratch - pl.replay_base) : 0ULL;
      tape_sub_ctx.tape_base = tape_u8;
      tape_sub_ctx.tape_bytes = ctx.tape_bytes;

      Tc2ExecContext replay_ctx = tape_sub_ctx;
      replay_ctx.tape_base = persistent_base;
      replay_ctx.tape_bytes = pl.replay_base;

      // Build clean disjoint replay descriptor matching W3D-1B validate_block_tape strictly.
      Tc2BlockTapeDesc rbt{};
      rbt.block_index = b;
      rbt.block_offset = 0;
      rbt.block_bytes = pl.replay_base;
      rbt.tm_l_pad = bt.tm_l_pad;
      rbt.ta_s_pad = bt.ta_s_pad;
      rbt.tier_effective = TC2_TAPE_TIER_4_FULL_SAVE;
      rbt.ta_y_cols = bt.ta_y_cols;
      rbt.opm_first = bt.opm_first;
      rbt.db_atomic = bt.db_atomic;
      if (!has_zb) {
        rbt.save_mask |= TC2_SAVE_Z_BOUNDS;
        for (int i = 0; i < 5; ++i) rbt.z_bounds[i] = pl.z_bounds[i];
      } else {
        if (z2_missing) rbt.z_bounds[1] = pl.z_bounds[1];
        if (z3_missing) rbt.z_bounds[2] = pl.z_bounds[2];
      }
      if (need_opm_msa_replay) {
        rbt.save_mask |= TC2_SAVE_M_TRACK;
        rbt.msa_row_in = pl.m_track[0];
        rbt.msa_col_in = pl.m_track[1];
        rbt.msa_trans_in = pl.m_track[2];
        rbt.opm_in = pl.m_track[3];
        rbt.msa_trans_relu_1bit = pl.m_1bit;
        rbt.opm_left_proj = pl.opm_l;
        rbt.opm_right_proj = pl.opm_r;
      }
      if (need_tm_replay) {
        if (has_t2_tri) {
          rbt.save_mask |= TC2_SAVE_TM_PLANES;
          for (int d = 0; d < 2; ++d) {
            rbt.tm_planes[d] = pl.tm_planes[d];
          }
        } else {
          rbt.save_mask |= (TC2_SAVE_TRIMUL_TRI | TC2_SAVE_TM_PLANES | TC2_SAVE_TM_PROJ_GATE);
          for (int d = 0; d < 2; ++d) {
            rbt.tm_tri[d] = pl.tm_tri[d];
            rbt.tm_st_in[d] = pl.tm_st_in[d];
            rbt.tm_st_out[d] = pl.tm_st_out[d];
            rbt.tm_planes[d] = pl.tm_planes[d];
            rbt.tm_ps[d] = pl.tm_ps[d];
            rbt.tm_gs[d] = pl.tm_gs[d];
          }
        }
      }
      if (need_ta_replay) {
        if (has_ta_olse_only) {
          rbt.save_mask |= TC2_SAVE_TA_QKVG;
          for (int d = 0; d < 2; ++d) {
            rbt.ta_qkvg[d] = pl.ta_qkvg[d];
            rbt.ta_bias[d] = pl.ta_bias[d];
          }
        } else {
          rbt.save_mask |= (TC2_SAVE_TRIATTN_O_LSE | TC2_SAVE_TA_QKVG);
          for (int d = 0; d < 2; ++d) {
            rbt.ta_o[d] = pl.ta_o[d];
            rbt.ta_lse[d] = pl.ta_lse[d];
            rbt.ta_st_in[d] = pl.ta_st_in[d];
            rbt.ta_qkvg[d] = pl.ta_qkvg[d];
            rbt.ta_bias[d] = pl.ta_bias[d];
          }
        }
      }
      if (need_pt_replay) {
        rbt.save_mask |= (TC2_SAVE_PT_1BIT | TC2_SAVE_LN_STATS);
        rbt.pt_relu_1bit = pl.pt_1bit;
        for (int i = 0; i < 5; ++i) rbt.ln_stats[i] = pl.ln_stats[i];
      }

      const bool mx_z0 = (bt.tape_fmt_mask & TC2_TAPE_FMT_Z0) != 0u;
      const bool mx_zb = (bt.tape_fmt_mask & TC2_TAPE_FMT_Z_BOUNDS) != 0u;
      const bool mx_ta_o = (bt.tape_fmt_mask & TC2_TAPE_FMT_TA_O) != 0u;
      const bool mx_tm_tri = (bt.tape_fmt_mask & TC2_TAPE_FMT_TM_TRI) != 0u;
      const bool mx_tm_stage = !need_tm_replay && !blk_fp8_tm &&
                               ((bt.tape_fmt_mask & (TC2_TAPE_FMT_TM_TRI | TC2_TAPE_FMT_TM_PLANES)) != 0u);
      (void)mx_z0; (void)mx_zb; (void)mx_ta_o; (void)mx_tm_tri; (void)mx_tm_stage;

      const void* z0 = (has_zb && mx_z0 && pl.pair_in_stage.bytes > 0ULL)
                           ? static_cast<const void*>(persistent_base + pl.pair_in_stage.offset)
                           : static_cast<const void*>(tape_u8 + bt.pair_in.offset);
      const void* m0 = tape_u8 + bt.msa_in.offset;
      void* z1 = (has_zb && !mx_z0) ? (tape_u8 + bt.z_bounds[0].offset) : (persistent_base + pl.z_bounds[0].offset);
      void* z2 = (has_zb && !z2_missing && !mx_zb) ? (tape_u8 + bt.z_bounds[1].offset) : (persistent_base + pl.z_bounds[1].offset);
      void* z3 = (has_zb && !z3_missing && !mx_zb) ? (tape_u8 + bt.z_bounds[2].offset) : (persistent_base + pl.z_bounds[2].offset);
      void* z4 = (has_zb && !mx_zb) ? (tape_u8 + bt.z_bounds[3].offset) : (persistent_base + pl.z_bounds[3].offset);
      void* z5 = (has_zb && !mx_zb) ? (tape_u8 + bt.z_bounds[4].offset) : (persistent_base + pl.z_bounds[4].offset);
      void* m1 = need_opm_msa_replay ? (persistent_base + pl.m_track[1].offset) : (tape_u8 + bt.msa_col_in.offset);
      void* m2 = need_opm_msa_replay ? (persistent_base + pl.m_track[2].offset) : (tape_u8 + bt.msa_trans_in.offset);
      void* m3 = need_opm_msa_replay ? (persistent_base + pl.m_track[3].offset) : (tape_u8 + bt.opm_in.offset);
#if defined(TC2_HAS_CUDA)
      if (has_zb && (mx_z0 || mx_zb)) {
        if (mx_z0 && pl.pair_in_stage.bytes > 0ULL) {
          const Tc2Status lz = mxfp8_load_z_if_fmt(true, tape_u8, ctx.tape_bytes, bt.pair_in, persistent_base + pl.pair_in_stage.offset, t_elems, ctx.stream);
          if (lz != TC2_OK) return lz;
        }
        if (mx_z0) {
          const Tc2Status lz = mxfp8_load_z_if_fmt(true, tape_u8, ctx.tape_bytes, bt.z_bounds[0], z1, t_elems, ctx.stream);
          if (lz != TC2_OK) return lz;
        }
        if (mx_zb && !z2_missing) {
          const Tc2Status lz = mxfp8_load_z_if_fmt(true, tape_u8, ctx.tape_bytes, bt.z_bounds[1], z2, t_elems, ctx.stream);
          if (lz != TC2_OK) return lz;
        }
        if (mx_zb && !z3_missing) {
          const Tc2Status lz = mxfp8_load_z_if_fmt(true, tape_u8, ctx.tape_bytes, bt.z_bounds[2], z3, t_elems, ctx.stream);
          if (lz != TC2_OK) return lz;
        }
        if (mx_zb) {
          Tc2Status lz = mxfp8_load_z_if_fmt(true, tape_u8, ctx.tape_bytes, bt.z_bounds[3], z4, t_elems, ctx.stream);
          if (lz != TC2_OK) return lz;
          lz = mxfp8_load_z_if_fmt(true, tape_u8, ctx.tape_bytes, bt.z_bounds[4], z5, t_elems, ctx.stream);
          if (lz != TC2_OK) return lz;
        }
      }
      const void* t2_tri_o_ptr = has_t2_tri
                                     ? (mx_tm_tri ? static_cast<const void*>(persistent_base + pl.tm_tri[0].offset)
                                                  : static_cast<const void*>(tape_u8 + bt.tm_tri[0].offset))
                                     : nullptr;
      const void* t2_tri_i_ptr = has_t2_tri
                                     ? (mx_tm_tri ? static_cast<const void*>(persistent_base + pl.tm_tri[1].offset)
                                                  : static_cast<const void*>(tape_u8 + bt.tm_tri[1].offset))
                                     : nullptr;
      if (has_t2_tri && mx_tm_tri) {
        const uint64_t tri_ne = static_cast<uint64_t>(L) * ((static_cast<uint64_t>(L) + 7ULL) & ~7ULL) * 128ULL;
        Tc2Status u0 = tc2_trunk_mxfp8_unpack_k32_soa(tape_u8 + bt.tm_tri[0].offset, persistent_base + pl.tm_tri[0].offset, tri_ne, ctx.stream);
        if (u0 != TC2_OK) return u0;
        Tc2Status u1 = tc2_trunk_mxfp8_unpack_k32_soa(tape_u8 + bt.tm_tri[1].offset, persistent_base + pl.tm_tri[1].offset, tri_ne, ctx.stream);
        if (u1 != TC2_OK) return u1;
      }
      (void)t2_tri_o_ptr; (void)t2_tri_i_ptr;
#endif

      const uint8_t* msa_keep = use_drop ? msa_keep_ptr(keep_main_msa_u8, b, L, Cm) : nullptr;
      const float* msa_kr = use_drop ? msa_kr_f32 : nullptr;
      const float* pair_kr = use_drop ? pair_kr_f32 : nullptr;
      const int b_i = static_cast<int>(b);

      if (!has_zb) {
        // Full block replay into persistent_base (z6 unused; skip PT W2+GEMM2+epilogue!).
        void* unused_z6 = nullptr;
        const Tc2Status st = run_full_evo_block_fwd(
            ops, replay_ctx, dims, masks, bw, rbt, rp, b, use_drop,
            keep_main_msa_u8, keep_main_pair_u8, msa_kr_f32, pair_kr_f32,
            m0, z0, m1, m2, m3, z1, z2, z3, z4, z5, unused_z6,
            true, true, true, true, true, true, true,
            /*prof_phase=*/2, /*pt_skip_out=*/true, &prof_sess, sm90, seam_buf,
            /*auth_z_tape=*/true, /*auth_m_tape=*/true, nullptr, blk_fp8_tm, use_fp8_pt, fp8_f16_acc,
            ta_tape_mode_pin, ta_inline_bt_pin ? 1 : 0);
        if (st != TC2_OK) return st;
      } else {
        // Zero-wasted-replay selective reconstruction: dz_ping is unused before pair_trans_bwd,
        // so it serves as a strictly disjoint throwaway z_out sink (never writes immutable tape_u8!).
        void* z_sink = dz_ping;
        if (need_opm_msa_replay) {
          // Only opm_first == 0 reaches here (opm_first == 1 requires M_TRACK when Z_BOUNDS is set).
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 1, b_i, 0);
            Tc2MsaRowFwdArgs a{};
            a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.msa_row; a.tape = &rbt;
            a.m_in = make_const_msa_view(m0, S, L, Cm);
            a.z_in = make_const_pair_view(z0, L, Cz);
            a.m_out = make_msa_view(m1, S, L, Cm);
            a.keep_u8 = msa_keep; a.keep_rate_ptr = msa_kr;
            a.eps = rp.eps_msa; a.add_residual = 1; a.save_for_bwd = 0;
            const Tc2Status st = ops->msa_row_fwd(&a);
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 1, b_i, 1);
            if (st != TC2_OK) return st;
          }
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 2, b_i, 0);
            Tc2MsaColFwdArgs a{};
            a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.msa_col; a.tape = &rbt;
            a.m_in = make_const_msa_view(m1, S, L, Cm);
            a.m_out = make_msa_view(m2, S, L, Cm);
            a.eps = rp.eps_msa; a.add_residual = 1; a.save_for_bwd = 0; a.is_global = 0;
            const Tc2Status st = ops->msa_col_fwd(&a);
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 2, b_i, 1);
            if (st != TC2_OK) return st;
          }
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 3, b_i, 0);
            Tc2MsaTransFwdArgs a{};
            a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.msa_trans; a.tape = &rbt;
            a.m_in = make_const_msa_view(m2, S, L, Cm);
            a.m_out = make_msa_view(m3, S, L, Cm);
            a.eps = rp.eps_msa; a.add_residual = 1; a.save_for_bwd = 1;
            const Tc2Status st = ops->msa_trans_fwd(&a);
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 3, b_i, 1);
            if (st != TC2_OK) return st;
          }
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 0, b_i, 0);
            Tc2OpmFwdArgs a{};
            a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.opm; a.tape = &rbt;
            a.m_in = make_const_msa_view(m3, S, L, Cm);
            a.z_in = make_const_pair_view(z0, L, Cz);
            a.z_out = make_pair_view(z_sink, L, Cz);
            a.eps = rp.eps_msa; a.add_residual = 1; a.save_for_bwd = 1;
            const Tc2Status st = ops->opm_fwd(&a);
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 0, b_i, 1);
            if (st != TC2_OK) return st;
          }
        }
        if (need_tm_replay) {
          const bool fe_r_nops = sm90 && (rbt.tm_ps[0].bytes == 0ULL || rbt.tm_ps[1].bytes == 0ULL);
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
          if (has_t2_tri) {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 4, b_i, 0);
            const Tc2Status st = sm90_run_tm_pair_k1k3_replay(
                replay_ctx, dims, masks, bw, rbt, rp,
                z1, t2_tri_o_ptr, z2,
                t2_tri_i_ptr, z3,
                use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr,
                use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, L, Cz) : nullptr,
                pair_kr);
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 4, b_i, 1);
            if (st != TC2_OK) return st;
          } else if (!blk_fp8_tm && sm90_can_use_s1(ops, replay_ctx, rbt, true, false, L)) {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 4, b_i, 0);
            void* s1_z2_w = z2_missing ? z2 : nullptr;
            const void* s1_z2_r = z2_missing ? nullptr : z2;
            void* s1_z3 = (rbt.tm_gs[0].bytes > 0ULL && rbt.tm_gs[1].bytes > 0ULL) ? z_sink : nullptr;
            if (z3_missing) s1_z3 = z3;
            const Tc2Status st = sm90_run_tm_pair_s1_fwd(
                replay_ctx, dims, masks, bw, rbt, rp, z1, s1_z2_w, s1_z2_r, s1_z3,
                use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr,
                use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, L, Cz) : nullptr,
                pair_kr, /*save_tm=*/true);
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 4, b_i, 1);
            if (st != TC2_OK) return st;
          } else {
            if (fe_r_nops || z2_missing || z3_missing) return TC2_ERR_UNSUPPORTED_ARCH;
#else
          if (has_t2_tri || fe_r_nops) return TC2_ERR_UNSUPPORTED_ARCH;
#endif
#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
          if (!blk_fp8_tm && v8_can_use_sm120_fuse_s1_rec1(ops, replay_ctx, rbt, sm90, true, false, L)) {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 4, b_i, 0);
            void* s1_z2_w = z2_missing ? z2 : nullptr;
            void* s1_z3 = z3_missing ? z3 : z_sink;
            const Tc2Status st = v8_run_sm120_tm_pair_s1_rec1(
                replay_ctx, dims, masks, bw, rbt, rp, z1, s1_z2_w, z2, s1_z3,
                use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr,
                use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, L, Cz) : nullptr,
                pair_kr);
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 4, b_i, 1);
            if (st != TC2_OK) return st;
          } else
#endif
          {
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 4, b_i, 0);
            Tc2TriMulFwdArgs a{};
            a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.trimul_out; a.tape = &rbt;
            a.z_in = make_const_pair_view(z1, L, Cz);
            a.z_out = make_pair_view(z2_missing ? z2 : z_sink, L, Cz);
            if (!sm90 && !blk_fp8_tm) a.ln_stats_out = Tc2LnStatsOut{seam_buf, t_elems, 2ULL, 8ULL, 1u, {0u}};
            a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr;
            a.keep_rate_ptr = pair_kr;
            a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
            a.outgoing = 1; a.add_residual = 1; a.save_for_bwd = 1;
#if defined(TC2_HAS_CUDA)
            const Tc2Status st = blk_fp8_tm ? fp8_run_sm120_tm_fwd(&a, fp8_f16_acc) : ops->trimul_fwd(&a);
#else
            (void)blk_fp8_tm;
            const Tc2Status st = ops->trimul_fwd(&a);
#endif
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 4, b_i, 1);
            if (st != TC2_OK) return st;
          }
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 5, b_i, 0);
            Tc2TriMulFwdArgs a{};
            a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.trimul_in; a.tape = &rbt;
            a.z_in = make_const_pair_view(z2, L, Cz);
            a.z_out = make_pair_view(z3_missing ? z3 : z_sink, L, Cz);
            if (!sm90 && !blk_fp8_tm) a.prev_ln_stats = seam_buf;
            a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, L, Cz) : nullptr;
            a.keep_rate_ptr = pair_kr;
            a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
            a.outgoing = 0; a.add_residual = 1; a.save_for_bwd = 1;
#if defined(TC2_HAS_CUDA)
            const Tc2Status st = blk_fp8_tm ? fp8_run_sm120_tm_fwd(&a, fp8_f16_acc) : ops->trimul_fwd(&a);
#else
            const Tc2Status st = ops->trimul_fwd(&a);
#endif
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 5, b_i, 1);
            if (st != TC2_OK) return st;
          }
          }
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
          }
#endif
        }
        if (need_ta_replay) {
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 6, b_i, 0);
            Tc2TriAttnFwdArgs a{};
            a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.triattn_start; a.tape = &rbt;
            a.z_in = make_const_pair_view(z3, L, Cz);
            a.z_out = make_pair_view(z_sink, L, Cz);
            a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 2, L, Cz) : nullptr;
            a.keep_rate_ptr = pair_kr;
            a.eps = rp.eps_ta; a.ending = 0; a.add_residual = 1; a.save_for_bwd = 1;
            a.reserved = ta_rsv;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
            const Tc2Status st = has_ta_olse_only
                                     ? tc2_w10_sm90a_triattn_f1_replay(&a)
                                     : ops->triattn_fwd(&a);
#elif defined(TC2_HAS_CUDA)
            const Tc2Status st = has_ta_olse_only
                                     ? tc2_w10c_sm120a_ta_v6_f1_replay(&a, &tape_sub_ctx, &bt)
                                     : ops->triattn_fwd(&a);
#else
            const Tc2Status st = ops->triattn_fwd(&a);
#endif
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 6, b_i, 1);
            if (st != TC2_OK) return st;
          }
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 7, b_i, 0);
            Tc2TriAttnFwdArgs a{};
            a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.triattn_end; a.tape = &rbt;
            a.z_in = make_const_pair_view(z4, L, Cz);
            a.z_out = make_pair_view(z_sink, L, Cz);
            a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 3, L, Cz) : nullptr;
            a.keep_rate_ptr = pair_kr;
            a.eps = rp.eps_ta; a.ending = 1; a.add_residual = 1; a.save_for_bwd = 1;
            a.reserved = ta_rsv;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
            const Tc2Status st = has_ta_olse_only
                                     ? tc2_w10_sm90a_triattn_f1_replay(&a)
                                     : ops->triattn_fwd(&a);
#elif defined(TC2_HAS_CUDA)
            const Tc2Status st = has_ta_olse_only
                                     ? tc2_w10c_sm120a_ta_v6_f1_replay(&a, &tape_sub_ctx, &bt)
                                     : ops->triattn_fwd(&a);
#else
            const Tc2Status st = ops->triattn_fwd(&a);
#endif
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 7, b_i, 1);
            if (st != TC2_OK) return st;
          }
        }
        if (need_pt_replay) {
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 8, b_i, 0);
          Tc2PairTransFwdArgs a{};
          a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.pair_trans; a.tape = &rbt;
          a.z_in = make_const_pair_view(z5, L, Cz);
          a.z_out = make_pair_view(nullptr, L, Cz);
          a.eps = rp.eps_pt; a.add_residual = 0; a.save_for_bwd = 1;
          a.reserved[0] = 1u;
#if defined(TC2_HAS_CUDA)
          const Tc2Status st = fp8_run_pt_fwd_or_fallback(ops, use_fp8_pt, &a, fp8_f16_acc);
#else
          (void)use_fp8_pt;
          const Tc2Status st = ops->pair_trans_fwd(&a);
#endif
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 2, 8, b_i, 1);
          if (st != TC2_OK) return st;
        }
      }

      const Tc2ExecContext* pt_bwd_ctx = need_pt_replay ? &replay_ctx : &tape_sub_ctx;
      const Tc2BlockTapeDesc* pt_bwd_bt = need_pt_replay ? &rbt : &bt;
      const Tc2ExecContext* ta_bwd_ctx = need_ta_replay ? &replay_ctx : &tape_sub_ctx;
      const Tc2BlockTapeDesc* ta_bwd_bt = need_ta_replay ? &rbt : &bt;
#if defined(TC2_HAS_CUDA)
      Tc2ExecContext mx_tm_bwd_ctx = replay_ctx;
      Tc2BlockTapeDesc mx_tm_bwd_bt = bt;
      if (mx_tm_stage) {
        mx_tm_bwd_bt = mxfp8_make_tm_stage_desc(
            bt, pl.replay_base, pl.tm_tri, pl.tm_st_in, pl.tm_st_out,
            pl.tm_planes, pl.tm_ps, pl.tm_gs);
        const Tc2Status lst = mxfp8_load_tm_tape_to_stage(
            bt, mx_tm_bwd_bt, tape_u8, ctx.tape_bytes, persistent_base, ctx.stream);
        if (lst != TC2_OK) return lst;
      }
      const Tc2ExecContext* tm_bwd_ctx = need_tm_replay ? &replay_ctx : (mx_tm_stage ? &mx_tm_bwd_ctx : &tape_sub_ctx);
      const Tc2BlockTapeDesc* tm_bwd_bt = need_tm_replay ? &rbt : (mx_tm_stage ? &mx_tm_bwd_bt : &bt);
#else
      const Tc2ExecContext* tm_bwd_ctx = need_tm_replay ? &replay_ctx : &tape_sub_ctx;
      const Tc2BlockTapeDesc* tm_bwd_bt = need_tm_replay ? &rbt : &bt;
#endif
      const Tc2ExecContext* mt_bwd_ctx = need_opm_msa_replay ? &replay_ctx : &tape_sub_ctx;
      const Tc2BlockTapeDesc* mt_bwd_bt = need_opm_msa_replay ? &rbt : &bt;

      // Backward pair + MSA stack: mirrored 2-stream DAG fork when disjoint scratch fits!
      void* dz_a = dz_ping;
      void* dz_b = dz_pong;
      void* dm_a = dm_ping;
      void* dm_b = dm_pong;

      Tc2CotangentSpec cspec{};
      cspec.add_dz = 0; cspec.alias_proven_safe = 0; cspec.has_dz = 1;

#if defined(TC2_HAS_CUDA)
      bool blk_bwd_fork = false;
      bool bwd_fork_with_ta = false;
      int blk_bwd_tm_mode = bwd_tm_mode;
      void* dz_mr_ptr = nullptr;
      void* sb_bwd_ptr = nullptr;
      uint64_t sa_bwd_bytes = tape_sub_ctx.scratch_bytes;
      if (bwd_fork_slot && dims.opm_first != 0u &&
          (sm90 || bt.ta_y_cols == 512u)) {
        const uint64_t ta_bwd_need = compute_sa_bwd_ta_scratch_bytes(
            plan.arch_id, L, bt.ta_s_pad, bt.db_atomic != 0u, use_drop);
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
        const uint64_t tm_bwd_need = (bwd_tm_mode > 0)
                                         ? compute_sa_bwd_tm_sm90_scratch_bytes(L, bt.tm_l_pad)
                                         : 0ULL;
#else
        const bool tm_bwd_nops_blk =
            (!sm90) && (tm_bwd_bt->tm_ps[0].bytes == 0ULL || tm_bwd_bt->tm_ps[1].bytes == 0ULL ||
                        tm_bwd_bt->tm_gs[0].bytes == 0ULL || tm_bwd_bt->tm_gs[1].bytes == 0ULL);
        // NOPS requires paired Seam1-Bwd (modes 0 or 2); coerce mode 1 -> 2 before partitioning/fork so ev_join always waits.
        if (tm_bwd_nops_blk && blk_bwd_tm_mode == 1) blk_bwd_tm_mode = 2;
        const uint64_t tm_bwd_need_base = (blk_bwd_tm_mode > 0)
                                              ? compute_sa_bwd_tm_sm120_scratch_bytes(L, bt.tm_l_pad, use_drop)
                                              : 0ULL;
#if TC2_ARCH_ID == 120 || TC2_ARCH_ID == 89
        const uint64_t tm_bwd_need_mx = (blk_bwd_tm_mode > 0 && blk_fp8_tm && is_mx_dev)
                                            ? tc2_trunk_w17_mxfp8_sm120a_tm_bwd_v2_ws_bytes(static_cast<int>(L))
                                            : 0ULL;
#else
        const uint64_t tm_bwd_need_mx = 0ULL;
#endif
        const uint64_t tm_bwd_need =
            tm_bwd_nops_blk
                ? std::max(std::max(tm_bwd_need_base, tm_bwd_need_mx),
                           static_cast<uint64_t>(5ULL * align256(static_cast<uint64_t>(L) * L * 128ULL * 2ULL)))
                : std::max(tm_bwd_need_base, tm_bwd_need_mx);
#endif
        const uint64_t full_sa_need = std::max(ta_bwd_need, tm_bwd_need);
        if (tape_sub_ctx.scratch_bytes >= full_sa_need &&
            tape_sub_ctx.scratch_bytes - full_sa_need >= pair_aligned + sb_bwd_need) {
          uint64_t tail_cur = usable_scratch;
          tail_cur -= pair_aligned;
          dz_mr_ptr = persistent_base + tail_cur;
          tail_cur -= sb_bwd_need;
          sb_bwd_ptr = persistent_base + tail_cur;
          sa_bwd_bytes = tail_cur - pl.replay_base;
          blk_bwd_fork = true;
          bwd_fork_with_ta = true;
        } else if (blk_bwd_tm_mode > 0 && tape_sub_ctx.scratch_bytes >= tm_bwd_need &&
                   tape_sub_ctx.scratch_bytes - tm_bwd_need >= pair_aligned + sb_bwd_need) {
          // When TA bwd fills scratch more tightly than TM bwd (e.g. sm_90a L=200/464 T4),
          // run PT->TA_end->TA_start with full scratch first, then fork sB during TM_in(->TM_out)!
          uint64_t tail_cur = usable_scratch;
          tail_cur -= pair_aligned;
          dz_mr_ptr = persistent_base + tail_cur;
          tail_cur -= sb_bwd_need;
          sb_bwd_ptr = persistent_base + tail_cur;
          sa_bwd_bytes = tail_cur - pl.replay_base;
          blk_bwd_fork = true;
          bwd_fork_with_ta = false;
        }
        if (__builtin_expect(!bwd_fork_logged && fork_debug_enabled(), 0)) {
          bwd_fork_logged = true;
          std::fprintf(stderr,
                       "[TC2_FORK] bwd arch=%u L=%u S=%u tier=%u mode=%d avail=%.1fM ta_need=%.1fM "
                       "tm_need=%.1fM dzmr=%.1fM sb=%.1fM fork=%d with_ta=%d\n",
                       plan.arch_id, L, S, plan.preset_effective, bwd_tm_mode,
                       tape_sub_ctx.scratch_bytes / 1e6, ta_bwd_need / 1e6, tm_bwd_need / 1e6,
                       pair_aligned / 1e6, sb_bwd_need / 1e6, blk_bwd_fork ? 1 : 0,
                       bwd_fork_with_ta ? 1 : 0);
          std::fflush(stderr);
        }
      }

      if (blk_bwd_fork) {
        Tc2ExecContext sa_pt_ctx = *pt_bwd_ctx; sa_pt_ctx.scratch_bytes = bwd_fork_with_ta ? sa_bwd_bytes : pt_bwd_ctx->scratch_bytes;
        Tc2ExecContext sa_ta_ctx = *ta_bwd_ctx; sa_ta_ctx.scratch_bytes = bwd_fork_with_ta ? sa_bwd_bytes : ta_bwd_ctx->scratch_bytes;
        Tc2ExecContext sa_tm_ctx = *tm_bwd_ctx; sa_tm_ctx.scratch_bytes = sm90_bwd_full_nocublas ? sa_bwd_bytes : tm_bwd_ctx->scratch_bytes;
        Tc2ExecContext sa_tm_in_ctx = sa_tm_ctx;
        if (bwd_tm_mode >= 1) sa_tm_in_ctx.scratch_bytes = sa_bwd_bytes;
        Tc2ExecContext sa_tm_out_ctx = sa_tm_ctx;
        if (bwd_tm_mode == 2) sa_tm_out_ctx.scratch_bytes = sa_bwd_bytes;
        Tc2ExecContext sa_opm_ctx = *mt_bwd_ctx; sa_opm_ctx.scratch_bytes = sa_bwd_bytes;
        Tc2ExecContext sb_mt_ctx = *mt_bwd_ctx;
        sb_mt_ctx.stream = bwd_fork_slot->aux_stream.get();
        sb_mt_ctx.scratch_ptr = sb_bwd_ptr;
        sb_mt_ctx.scratch_bytes = sb_bwd_need;
        auto sA = static_cast<cudaStream_t>(ctx.stream);
        auto sB = static_cast<cudaStream_t>(sb_mt_ctx.stream);
        cudaEvent_t ev_fork = bwd_fork_slot->ev_fork.get();
        cudaEvent_t ev_join = bwd_fork_slot->ev_join.get();

        auto run_sa_pt_ta = [&]() -> Tc2Status {
#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
          const auto ta_tape = v8_ta_tape(*ta_bwd_bt, L, ta_tape_mode_pin, ta_inline_bt_pin);
          if (!has_ta_olse_only &&
              v8_can_use_sm120_fuse_s3(ops, sa_ta_ctx, *pt_bwd_bt, *ta_bwd_bt,
                                       pt_bwd_ctx->tape_base, sm90, use_fp8_pt, L, ta_tape)) {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 8, b_i, 0);
            const Tc2Status st = v8_run_sm120_pt_ta_s3(
                *pt_bwd_ctx, sa_ta_ctx, dims, masks, bw, *pt_bwd_bt, *ta_bwd_bt, rp,
                z4, z5, cur_dz, dz_a, dz_b,
                use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 3, L, Cz) : nullptr,
                pair_kr, ta_tape);
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 8, b_i, 1);
            if (st != TC2_OK) return st;
          } else
#endif
          {
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 8, b_i, 0);
            Tc2PairTransBwdArgs a{};
            a.ctx = &sa_pt_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.pair_trans; a.tape = pt_bwd_bt;
            a.z_in = make_const_pair_view(z5, L, Cz);
            a.dz_out = make_const_pair_view(cur_dz, L, Cz);
            a.dz_in = make_pair_view(dz_a, L, Cz);
            a.cotangent = cspec; a.eps = rp.eps_pt; a.add_residual = 1;
            const Tc2Status st = fp8_run_pt_bwd_or_fallback(ops, use_fp8_pt, &a, fp8_f16_acc);
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 8, b_i, 1);
            if (st != TC2_OK) return st;
          }
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 7, b_i, 0);
            Tc2TriAttnBwdArgs a{};
            a.ctx = &sa_ta_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.triattn_end; a.tape = ta_bwd_bt;
            a.z_in = make_const_pair_view(z4, L, Cz);
            a.dz_out = make_const_pair_view(dz_a, L, Cz);
            a.dz_in = make_pair_view(dz_b, L, Cz);
            a.cotangent = cspec;
            a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 3, L, Cz) : nullptr;
            a.keep_rate_ptr = pair_kr;
            a.eps = rp.eps_ta; a.ending = 1; a.add_residual = 1;
            a.reserved[0] = ta_rsv;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
            const Tc2Status st =
                ((has_ta_olse_only || !need_ta_replay) && mx_ta_o)
                    ? mxfp8_run_ta_bwd(ops, &a, has_ta_olse_only, &tape_sub_ctx, &bt, persistent_base, pl)
                    : (has_ta_olse_only ? tc2_w8_sm90a_triattn_bwd_olse(&a, &tape_sub_ctx, &bt) : ops->triattn_bwd(&a));
#else
            const Tc2Status st =
                ((has_ta_olse_only || !need_ta_replay) && mx_ta_o)
                    ? mxfp8_run_ta_bwd(ops, &a, has_ta_olse_only, &tape_sub_ctx, &bt, persistent_base, pl)
                    : (has_ta_olse_only ? tc2_w10c_sm120a_ta_v6_bwd_olse(&a, &tape_sub_ctx, &bt) : ops->triattn_bwd(&a));
#endif
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 7, b_i, 1);
            if (st != TC2_OK) return st;
          }
          }
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 6, b_i, 0);
            Tc2TriAttnBwdArgs a{};
            a.ctx = &sa_ta_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.triattn_start; a.tape = ta_bwd_bt;
            a.z_in = make_const_pair_view(z3, L, Cz);
            a.dz_out = make_const_pair_view(dz_b, L, Cz);
            a.dz_in = make_pair_view(dz_a, L, Cz);
            a.cotangent = cspec;
            a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 2, L, Cz) : nullptr;
            a.keep_rate_ptr = pair_kr;
            a.eps = rp.eps_ta; a.ending = 0; a.add_residual = 1;
            a.reserved[0] = ta_rsv;
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
            const Tc2Status st =
                ((has_ta_olse_only || !need_ta_replay) && mx_ta_o)
                    ? mxfp8_run_ta_bwd(ops, &a, has_ta_olse_only, &tape_sub_ctx, &bt, persistent_base, pl)
                    : (has_ta_olse_only ? tc2_w8_sm90a_triattn_bwd_olse(&a, &tape_sub_ctx, &bt) : ops->triattn_bwd(&a));
#else
            const Tc2Status st =
                ((has_ta_olse_only || !need_ta_replay) && mx_ta_o)
                    ? mxfp8_run_ta_bwd(ops, &a, has_ta_olse_only, &tape_sub_ctx, &bt, persistent_base, pl)
                    : (has_ta_olse_only ? tc2_w10c_sm120a_ta_v6_bwd_olse(&a, &tape_sub_ctx, &bt) : ops->triattn_bwd(&a));
#endif
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 6, b_i, 1);
            return st;
          }
        };

        Tc2Status sa_st = TC2_OK;
        if (!bwd_fork_with_ta) {
          sa_st = run_sa_pt_ta();
          if (sa_st != TC2_OK) return sa_st;
        }

        if (cudaEventRecord(ev_fork, sA) != cudaSuccess ||
            cudaStreamWaitEvent(sB, ev_fork, 0) != cudaSuccess) {
          return TC2_ERR_CUDA;
        }

        // Launch sB branch: bwd(MT -> MC -> MR) into dm_a and disjoint dz_mr_ptr.
        // W11-6: When sa_first_enabled(), enqueue sA (PT->TA) BEFORE sB so critical path wins SMs!
        void* mr_pb_tape = nullptr;
        void* mr_qkvg_tape = nullptr;
        uint64_t mr_pb_tape_b = 0ULL, mr_qkvg_tape_b = 0ULL;
        const bool use_mr_cache_bwd =
            !need_opm_msa_replay && mr_cache_ops_eligible(ops) &&
            mr_cache_ptrs_for_block(bt, dims, tape_u8, ctx.tape_bytes, has_zb, has_mt,
                                    &mr_pb_tape, &mr_qkvg_tape, &mr_pb_tape_b, &mr_qkvg_tape_b);
        const bool sa_first_bwd = sa_first_enabled();

        auto launch_sb_bwd = [&]() -> Tc2Status {
          Tc2Status st = TC2_OK;
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(sb_mt_ctx.stream, 3, 3, b_i, 0);
            Tc2MsaTransBwdArgs a{};
            a.ctx = &sb_mt_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.msa_trans; a.tape = mt_bwd_bt;
            a.m_in = make_const_msa_view(m2, S, L, Cm);
            a.dm_out = make_const_msa_view(cur_dm, S, L, Cm);
            a.dm_in = make_msa_view(dm_a, S, L, Cm);
            a.cotangent.has_dm = 1; a.eps = rp.eps_msa; a.add_residual = 1;
            st = ops->msa_trans_bwd(&a);
            if (__builtin_expect(prof, 0)) prof_sess.rec(sb_mt_ctx.stream, 3, 3, b_i, 1);
          }
          if (st == TC2_OK) {
            if (__builtin_expect(prof, 0)) prof_sess.rec(sb_mt_ctx.stream, 3, 2, b_i, 0);
            Tc2MsaColBwdArgs a{};
            a.ctx = &sb_mt_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.msa_col; a.tape = nullptr;
            a.m_in = make_const_msa_view(m1, S, L, Cm);
            a.dm_out = make_const_msa_view(dm_a, S, L, Cm);
            a.dm_in = make_msa_view(dm_b, S, L, Cm);
            a.cotangent.has_dm = 1; a.eps = rp.eps_msa; a.add_residual = 1; a.is_global = 0;
            st = ops->msa_col_bwd(&a);
            if (__builtin_expect(prof, 0)) prof_sess.rec(sb_mt_ctx.stream, 3, 2, b_i, 1);
          }
          if (st == TC2_OK) {
            if (__builtin_expect(prof, 0)) prof_sess.rec(sb_mt_ctx.stream, 3, 1, b_i, 0);
            Tc2MsaRowBwdArgs a{};
            a.ctx = &sb_mt_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.msa_row; a.tape = nullptr;
            a.m_in = make_const_msa_view(m0, S, L, Cm);
            a.z_in = make_const_pair_view(z1, L, Cz);
            a.dm_out = make_const_msa_view(dm_b, S, L, Cm);
            a.dm_in = make_msa_view(dm_a, S, L, Cm);
            a.dz_in = make_pair_view(dz_mr_ptr, L, Cz);
            a.cotangent.add_dz = 0; a.cotangent.has_dm = 1; a.cotangent.has_dz = 1;
            a.keep_u8 = msa_keep; a.keep_rate_ptr = msa_kr;
            a.eps = rp.eps_msa; a.add_residual = 1;
            if (use_mr_cache_bwd) {
              st = ensure_w4_warmed_once(static_cast<int>(sb_mt_ctx.device_ordinal), sb_mt_ctx.stream);
              if (st == TC2_OK) {
                st = tc2_trunk_mr_v2_bwd_ex(&a, mr_pb_tape, mr_pb_tape_b, mr_qkvg_tape, mr_qkvg_tape_b);
              }
            } else {
              st = ops->msa_row_bwd(&a);
            }
            if (__builtin_expect(prof, 0)) prof_sess.rec(sb_mt_ctx.stream, 3, 1, b_i, 1);
          }
          return st;
        };

        Tc2Status sb_st = TC2_OK;
        cudaError_t rec_err = cudaSuccess;
        if (sa_first_bwd && bwd_fork_with_ta) {
          sa_st = run_sa_pt_ta();
          sb_st = launch_sb_bwd();
          rec_err = cudaEventRecord(ev_join, sB);
        } else {
          sb_st = launch_sb_bwd();
          rec_err = cudaEventRecord(ev_join, sB);
          if (bwd_fork_with_ta) sa_st = run_sa_pt_ta();
        }
        // Join timing (bwd_tm_mode):
        //   0 = join before TM_in (safe fallback when TM or sB uses cuBLAS)
        //   1 = overlap TM_in with sB, join before TM_out
        //   2 = overlap both TM_in and TM_out with sB (100% cuBLAS-free!)
        cudaError_t wait_err = cudaSuccess;
        if (blk_bwd_tm_mode == 0) {
          wait_err = (rec_err == cudaSuccess) ? cudaStreamWaitEvent(sA, ev_join, 0) : rec_err;
          if (sb_st != TC2_OK) return sb_st;
          if (sa_st != TC2_OK) return sa_st;
          if (wait_err != cudaSuccess) return TC2_ERR_CUDA;
        }
#if (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
        const bool sm90_fork_s1b = (blk_bwd_tm_mode == 0 || blk_bwd_tm_mode == 2) &&
            sa_st == TC2_OK && !blk_fp8_tm &&
            sa_tm_in_ctx.stream == sa_tm_out_ctx.stream &&
            sa_tm_in_ctx.tape_base == sa_tm_out_ctx.tape_base &&
            sm90_can_use_s1_bwd(ops, sa_tm_in_ctx, *tm_bwd_bt, L, has_t2_tri);
        if (sm90_fork_s1b) {
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 5, b_i, 0);
          sa_st = sm90_run_tm_pair_s1_bwd(
              sa_tm_in_ctx, dims, masks, bw, *tm_bwd_bt, rp, z1, z2, dz_a, dz_b, dz_a,
              use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr,
              use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, L, Cz) : nullptr,
              pair_kr, t2_tri_o_ptr, t2_tri_i_ptr);
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 5, b_i, 1);
        } else if (has_t2_tri && sa_st == TC2_OK) {
          sa_st = TC2_ERR_UNSUPPORTED_ARCH;
        } else
#else
        const uint8_t* sm120_k0 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr;
        const uint8_t* sm120_k1 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, L, Cz) : nullptr;
        const bool sm120_blk_nops =
            (!sm90) && (tm_bwd_bt->tm_ps[0].bytes == 0ULL || tm_bwd_bt->tm_ps[1].bytes == 0ULL ||
                        tm_bwd_bt->tm_gs[0].bytes == 0ULL || tm_bwd_bt->tm_gs[1].bytes == 0ULL);
        const bool sm120_fork_s1b = (blk_bwd_tm_mode == 0 || blk_bwd_tm_mode == 2) &&
            sa_st == TC2_OK && !blk_fp8_tm &&
            sa_tm_in_ctx.stream == sa_tm_out_ctx.stream &&
            sa_tm_in_ctx.tape_base == sa_tm_out_ctx.tape_base &&
            sm120_can_use_seam1_bwd(ops, sa_tm_in_ctx, *tm_bwd_bt, L, sm120_k0, blk_fp8_tm);
        if (sm120_fork_s1b) {
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 5, b_i, 0);
          sa_st = sm120_run_tm_pair_s1_bwd(
              sa_tm_in_ctx, dims, masks, bw, *tm_bwd_bt, rp, z1, z2, dz_a, dz_b, dz_a,
              sm120_k0, sm120_k1, pair_kr, cspec);
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 5, b_i, 1);
        } else if (sm120_blk_nops && !blk_fp8_tm && sa_st == TC2_OK) {
          sa_st = TC2_ERR_UNSUPPORTED_ARCH;
        } else
#endif
        {
        if (sa_st == TC2_OK) {
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 5, b_i, 0);
          Tc2TriMulBwdArgs a{};
          a.ctx = &sa_tm_in_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.trimul_in; a.tape = tm_bwd_bt;
          a.z_in = make_const_pair_view(z2, L, Cz);
          a.dz_out = make_const_pair_view(dz_a, L, Cz);
          a.dz_in = make_pair_view(dz_b, L, Cz);
          a.cotangent = cspec; a.cotangent.preserve_fp32_res_round = 1;
          a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, L, Cz) : nullptr;
          a.keep_rate_ptr = pair_kr;
          a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
          a.outgoing = 0; a.add_residual = 1;
          sa_st = blk_fp8_tm ? fp8_run_sm120_tm_bwd(&a, fp8_f16_acc) : ops->trimul_bwd(&a);
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 5, b_i, 1);
        }
        if (blk_bwd_tm_mode == 1) {
          wait_err = (rec_err == cudaSuccess) ? cudaStreamWaitEvent(sA, ev_join, 0) : rec_err;
          if (sb_st != TC2_OK) return sb_st;
          if (sa_st != TC2_OK) return sa_st;
          if (wait_err != cudaSuccess) return TC2_ERR_CUDA;
        }
        if (sa_st == TC2_OK) {
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 4, b_i, 0);
          Tc2TriMulBwdArgs a{};
          a.ctx = &sa_tm_out_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.trimul_out; a.tape = tm_bwd_bt;
          a.z_in = make_const_pair_view(z1, L, Cz);
          a.dz_out = make_const_pair_view(dz_b, L, Cz);
          a.dz_in = make_pair_view(dz_a, L, Cz);
          a.cotangent = cspec; a.cotangent.preserve_fp32_res_round = 1;
          a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr;
          a.keep_rate_ptr = pair_kr;
          a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
          a.outgoing = 1; a.add_residual = 1;
          sa_st = blk_fp8_tm ? fp8_run_sm120_tm_bwd(&a, fp8_f16_acc) : ops->trimul_bwd(&a);
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 4, b_i, 1);
        }
        }
        if (blk_bwd_tm_mode == 2) {
          wait_err = (rec_err == cudaSuccess) ? cudaStreamWaitEvent(sA, ev_join, 0) : rec_err;
          if (sb_st != TC2_OK) return sb_st;
          if (sa_st != TC2_OK) return sa_st;
          if (wait_err != cudaSuccess) return TC2_ERR_CUDA;
        } else if (sa_st != TC2_OK) {
          if (blk_bwd_tm_mode == 1 && rec_err == cudaSuccess) {
            (void)cudaStreamWaitEvent(sA, ev_join, 0);
          }
          return sa_st;
        }

        // Deterministic gradient merge: W7-A4 dual-read OPM backward eliminates BOTH add_bf16 kernels!
        void* dz0_dst = first_blk ? dz_out.ptr : dz_b;
        void* dm0_dst = first_blk ? dm_out.ptr : dm_b;
        const bool use_dual_opm =
            opm_dual_enabled() && (ops->opm_bwd == &opm_bwd_native) &&
            (S == 2u) && (dims.empty_extra_msa == 0u);
        if (use_dual_opm) {
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 0, b_i, 0);
          Tc2OpmBwdArgs a{};
          a.ctx = &sa_opm_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.opm; a.tape = mt_bwd_bt;
          a.m_in = make_const_msa_view(m0, S, L, Cm);
          a.dz_out = make_const_pair_view(dz_a, L, Cz);
          a.dm_in = make_msa_view(dm0_dst, S, L, Cm);
          a.dz_in = make_pair_view(dz0_dst, L, Cz);
          a.cotangent.add_dz = 0; a.cotangent.has_dz = 1;
          a.eps = rp.eps_msa; a.add_residual = 1;
          const Tc2Status st = opm_bwd_dual_native(
              &a, dz_mr_ptr, z_elems * sizeof(uint16_t),
              dm_a, m_elems * sizeof(uint16_t));
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 0, b_i, 1);
          if (st != TC2_OK) return st;
        } else {
          const Tc2Status zadd_st = tc2_trunk_add_bf16_async(dz_a, dz_a, dz_mr_ptr, z_elems, ctx.stream);
          if (zadd_st != TC2_OK) return zadd_st;
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 0, b_i, 0);
            Tc2OpmBwdArgs a{};
            a.ctx = &sa_opm_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.opm; a.tape = mt_bwd_bt;
            a.m_in = make_const_msa_view(m0, S, L, Cm);
            a.dz_out = make_const_pair_view(dz_a, L, Cz);
            a.dm_in = make_msa_view(dm_b, S, L, Cm);
            a.dz_in = make_pair_view(dz0_dst, L, Cz);
            a.cotangent.add_dz = 0; a.cotangent.has_dz = 1;
            a.eps = rp.eps_msa; a.add_residual = 1;
            const Tc2Status st = ops->opm_bwd(&a);
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 0, b_i, 1);
            if (st != TC2_OK) return st;
          }
          const Tc2Status add_st = tc2_trunk_add_bf16_async(dm0_dst, dm_b, dm_a, m_elems, ctx.stream);
          if (add_st != TC2_OK) return add_st;
        }
        cur_dm = dm0_dst;
        cur_dz = dz0_dst;
        continue;
      }
#endif

#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
      const auto ta_tape = v8_ta_tape(*ta_bwd_bt, L, ta_tape_mode_pin, ta_inline_bt_pin);
      if (!has_ta_olse_only &&
          v8_can_use_sm120_fuse_s3(ops, *ta_bwd_ctx, *pt_bwd_bt, *ta_bwd_bt,
                                   pt_bwd_ctx->tape_base, sm90, use_fp8_pt, L, ta_tape)) {
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 8, b_i, 0);
        const Tc2Status st = v8_run_sm120_pt_ta_s3(
            *pt_bwd_ctx, *ta_bwd_ctx, dims, masks, bw, *pt_bwd_bt, *ta_bwd_bt, rp,
            z4, z5, cur_dz, dz_a, dz_b,
            use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 3, L, Cz) : nullptr,
            pair_kr, ta_tape);
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 8, b_i, 1);
        if (st != TC2_OK) return st;
      } else
#endif
      {
      {
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 8, b_i, 0);
        Tc2PairTransBwdArgs a{};
        a.ctx = pt_bwd_ctx; a.dims = &dims; a.masks = &masks;
        a.weights = &bw.pair_trans; a.tape = pt_bwd_bt;
        a.z_in = make_const_pair_view(z5, L, Cz);
        a.dz_out = make_const_pair_view(cur_dz, L, Cz);
        a.dz_in = make_pair_view(dz_a, L, Cz);
        a.cotangent = cspec; a.eps = rp.eps_pt; a.add_residual = 1;
#if defined(TC2_HAS_CUDA)
        const Tc2Status st = fp8_run_pt_bwd_or_fallback(ops, use_fp8_pt, &a, fp8_f16_acc);
#else
        const Tc2Status st = ops->pair_trans_bwd(&a);
#endif
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 8, b_i, 1);
        if (st != TC2_OK) return st;
      }
      {
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 7, b_i, 0);
        Tc2TriAttnBwdArgs a{};
        a.ctx = ta_bwd_ctx; a.dims = &dims; a.masks = &masks;
        a.weights = &bw.triattn_end; a.tape = ta_bwd_bt;
        a.z_in = make_const_pair_view(z4, L, Cz);
        a.dz_out = make_const_pair_view(dz_a, L, Cz);
        a.dz_in = make_pair_view(dz_b, L, Cz);
        a.cotangent = cspec;
        a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 3, L, Cz) : nullptr;
        a.keep_rate_ptr = pair_kr;
        a.eps = rp.eps_ta; a.ending = 1; a.add_residual = 1;
        a.reserved[0] = ta_rsv;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
        const Tc2Status st =
            ((has_ta_olse_only || !need_ta_replay) && mx_ta_o)
                ? mxfp8_run_ta_bwd(ops, &a, has_ta_olse_only, &tape_sub_ctx, &bt, persistent_base, pl)
                : (has_ta_olse_only ? tc2_w8_sm90a_triattn_bwd_olse(&a, &tape_sub_ctx, &bt) : ops->triattn_bwd(&a));
#elif defined(TC2_HAS_CUDA)
        const Tc2Status st =
            ((has_ta_olse_only || !need_ta_replay) && mx_ta_o)
                ? mxfp8_run_ta_bwd(ops, &a, has_ta_olse_only, &tape_sub_ctx, &bt, persistent_base, pl)
                : (has_ta_olse_only ? tc2_w10c_sm120a_ta_v6_bwd_olse(&a, &tape_sub_ctx, &bt) : ops->triattn_bwd(&a));
#else
        const Tc2Status st = ops->triattn_bwd(&a);
#endif
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 7, b_i, 1);
        if (st != TC2_OK) return st;
      }
      }
      {
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 6, b_i, 0);
        Tc2TriAttnBwdArgs a{};
        a.ctx = ta_bwd_ctx; a.dims = &dims; a.masks = &masks;
        a.weights = &bw.triattn_start; a.tape = ta_bwd_bt;
        a.z_in = make_const_pair_view(z3, L, Cz);
        a.dz_out = make_const_pair_view(dz_b, L, Cz);
        a.dz_in = make_pair_view(dz_a, L, Cz);
        a.cotangent = cspec;
        a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 2, L, Cz) : nullptr;
        a.keep_rate_ptr = pair_kr;
        a.eps = rp.eps_ta; a.ending = 0; a.add_residual = 1;
        a.reserved[0] = ta_rsv;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
        const Tc2Status st =
            ((has_ta_olse_only || !need_ta_replay) && mx_ta_o)
                ? mxfp8_run_ta_bwd(ops, &a, has_ta_olse_only, &tape_sub_ctx, &bt, persistent_base, pl)
                : (has_ta_olse_only ? tc2_w8_sm90a_triattn_bwd_olse(&a, &tape_sub_ctx, &bt) : ops->triattn_bwd(&a));
#elif defined(TC2_HAS_CUDA)
        const Tc2Status st =
            ((has_ta_olse_only || !need_ta_replay) && mx_ta_o)
                ? mxfp8_run_ta_bwd(ops, &a, has_ta_olse_only, &tape_sub_ctx, &bt, persistent_base, pl)
                : (has_ta_olse_only ? tc2_w10c_sm120a_ta_v6_bwd_olse(&a, &tape_sub_ctx, &bt) : ops->triattn_bwd(&a));
#else
        const Tc2Status st = ops->triattn_bwd(&a);
#endif
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 6, b_i, 1);
        if (st != TC2_OK) return st;
      }
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
      if (!blk_fp8_tm && sm90_can_use_s1_bwd(ops, *tm_bwd_ctx, *tm_bwd_bt, L, has_t2_tri)) {
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 5, b_i, 0);
        const Tc2Status st = sm90_run_tm_pair_s1_bwd(
            *tm_bwd_ctx, dims, masks, bw, *tm_bwd_bt, rp, z1, z2, dz_a, dz_b, dz_a,
            use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr,
            use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, L, Cz) : nullptr,
            pair_kr, t2_tri_o_ptr, t2_tri_i_ptr);
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 5, b_i, 1);
        if (st != TC2_OK) return st;
      } else if (has_t2_tri) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      } else
#elif defined(TC2_HAS_CUDA)
      const uint8_t* sm120_nk0 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr;
      const uint8_t* sm120_nk1 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, L, Cz) : nullptr;
      const bool sm120_n_blk_nops =
          (!sm90) && (tm_bwd_bt->tm_ps[0].bytes == 0ULL || tm_bwd_bt->tm_ps[1].bytes == 0ULL ||
                      tm_bwd_bt->tm_gs[0].bytes == 0ULL || tm_bwd_bt->tm_gs[1].bytes == 0ULL);
      if (!blk_fp8_tm && sm120_can_use_seam1_bwd(ops, *tm_bwd_ctx, *tm_bwd_bt, L, sm120_nk0, blk_fp8_tm)) {
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 5, b_i, 0);
        const Tc2Status st = sm120_run_tm_pair_s1_bwd(
            *tm_bwd_ctx, dims, masks, bw, *tm_bwd_bt, rp, z1, z2, dz_a, dz_b, dz_a,
            sm120_nk0, sm120_nk1, pair_kr, cspec);
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 5, b_i, 1);
        if (st != TC2_OK) return st;
      } else if (sm120_n_blk_nops && !blk_fp8_tm) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      } else
#endif
      {
      {
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 5, b_i, 0);
        Tc2TriMulBwdArgs a{};
        a.ctx = tm_bwd_ctx; a.dims = &dims; a.masks = &masks;
        a.weights = &bw.trimul_in; a.tape = tm_bwd_bt;
        a.z_in = make_const_pair_view(z2, L, Cz);
        a.dz_out = make_const_pair_view(dz_a, L, Cz);
        a.dz_in = make_pair_view(dz_b, L, Cz);
        a.cotangent = cspec; a.cotangent.preserve_fp32_res_round = 1;
        a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, L, Cz) : nullptr;
        a.keep_rate_ptr = pair_kr;
        a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
        a.outgoing = 0; a.add_residual = 1;
#if defined(TC2_HAS_CUDA)
        const Tc2Status st = blk_fp8_tm ? fp8_run_sm120_tm_bwd(&a, fp8_f16_acc) : ops->trimul_bwd(&a);
#else
        const Tc2Status st = ops->trimul_bwd(&a);
#endif
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 5, b_i, 1);
        if (st != TC2_OK) return st;
      }
      {
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 4, b_i, 0);
        Tc2TriMulBwdArgs a{};
        a.ctx = tm_bwd_ctx; a.dims = &dims; a.masks = &masks;
        a.weights = &bw.trimul_out; a.tape = tm_bwd_bt;
        a.z_in = make_const_pair_view(z1, L, Cz);
        a.dz_out = make_const_pair_view(dz_b, L, Cz);
        a.dz_in = make_pair_view(dz_a, L, Cz);
        a.cotangent = cspec; a.cotangent.preserve_fp32_res_round = 1;
        a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, L, Cz) : nullptr;
        a.keep_rate_ptr = pair_kr;
        a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
        a.outgoing = 1; a.add_residual = 1;
#if defined(TC2_HAS_CUDA)
        const Tc2Status st = blk_fp8_tm ? fp8_run_sm120_tm_bwd(&a, fp8_f16_acc) : ops->trimul_bwd(&a);
#else
        const Tc2Status st = ops->trimul_bwd(&a);
#endif
        if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 4, b_i, 1);
        if (st != TC2_OK) return st;
      }
      }

      // Now dz_a holds dL/dz1. Branch for opm_first == 1 (Multimer) vs 0 (Monomer).
      if (dims.opm_first != 0u) {
        {
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 3, b_i, 0);
          Tc2MsaTransBwdArgs a{};
          a.ctx = mt_bwd_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.msa_trans; a.tape = mt_bwd_bt;
          a.m_in = make_const_msa_view(m2, S, L, Cm);
          a.dm_out = make_const_msa_view(cur_dm, S, L, Cm);
          a.dm_in = make_msa_view(dm_a, S, L, Cm);
          a.cotangent.has_dm = 1; a.eps = rp.eps_msa; a.add_residual = 1;
          const Tc2Status st = ops->msa_trans_bwd(&a);
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 3, b_i, 1);
          if (st != TC2_OK) return st;
        }
        {
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 2, b_i, 0);
          Tc2MsaColBwdArgs a{};
          a.ctx = mt_bwd_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.msa_col; a.tape = nullptr;
          a.m_in = make_const_msa_view(m1, S, L, Cm);
          a.dm_out = make_const_msa_view(dm_a, S, L, Cm);
          a.dm_in = make_msa_view(dm_b, S, L, Cm);
          a.cotangent.has_dm = 1; a.eps = rp.eps_msa; a.add_residual = 1; a.is_global = 0;
          const Tc2Status st = ops->msa_col_bwd(&a);
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 2, b_i, 1);
          if (st != TC2_OK) return st;
        }
        {
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 1, b_i, 0);
          Tc2MsaRowBwdArgs a{};
          a.ctx = mt_bwd_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.msa_row; a.tape = nullptr;
          a.m_in = make_const_msa_view(m0, S, L, Cm);
          a.z_in = make_const_pair_view(z1, L, Cz);
          a.dm_out = make_const_msa_view(dm_b, S, L, Cm);
          a.dm_in = make_msa_view(dm_a, S, L, Cm);
          a.dz_in = make_pair_view(dz_a, L, Cz);
          a.cotangent.add_dz = 1; a.cotangent.has_dm = 1; a.cotangent.has_dz = 1;
          a.keep_u8 = msa_keep; a.keep_rate_ptr = msa_kr;
          a.eps = rp.eps_msa; a.add_residual = 1;
#if defined(TC2_HAS_CUDA)
          void* mr_pb_c = nullptr; void* mr_q_c = nullptr;
          uint64_t mr_pb_cb = 0ULL, mr_q_cb = 0ULL;
          const bool use_mrc = !need_opm_msa_replay && mr_cache_ops_eligible(ops) &&
                               mr_cache_ptrs_for_block(bt, dims, tape_u8, ctx.tape_bytes, has_zb, has_mt,
                                                       &mr_pb_c, &mr_q_c, &mr_pb_cb, &mr_q_cb);
          Tc2Status st = TC2_OK;
          if (use_mrc) {
            st = ensure_w4_warmed_once(static_cast<int>(mt_bwd_ctx->device_ordinal), mt_bwd_ctx->stream);
            if (st == TC2_OK) {
              st = tc2_trunk_mr_v2_bwd_ex(&a, mr_pb_c, mr_pb_cb, mr_q_c, mr_q_cb);
            }
          } else {
            st = ops->msa_row_bwd(&a);
          }
#else
          const Tc2Status st = ops->msa_row_bwd(&a);
#endif
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 1, b_i, 1);
          if (st != TC2_OK) return st;
        }
        void* dz0_dst = first_blk ? dz_out.ptr : dz_b;
        void* dm0_dst = first_blk ? dm_out.ptr : dm_b;
#if defined(TC2_HAS_CUDA)
        const bool use_dual_opm_nf =
            opm_dual_enabled() && (ops->opm_bwd == &opm_bwd_native) &&
            (S == 2u) && (dims.empty_extra_msa == 0u);
        if (use_dual_opm_nf) {
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 0, b_i, 0);
          Tc2OpmBwdArgs a{};
          a.ctx = mt_bwd_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.opm; a.tape = mt_bwd_bt;
          a.m_in = make_const_msa_view(m0, S, L, Cm);
          a.dz_out = make_const_pair_view(dz_a, L, Cz);
          a.dm_in = make_msa_view(dm0_dst, S, L, Cm);
          a.dz_in = make_pair_view(dz0_dst, L, Cz);
          a.cotangent.add_dz = 0; a.cotangent.has_dz = 1;
          a.eps = rp.eps_msa; a.add_residual = 1;
          const Tc2Status st = opm_bwd_dual_native(
              &a, nullptr, 0ULL, dm_a, m_elems * sizeof(uint16_t));
          if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 0, b_i, 1);
          if (st != TC2_OK) return st;
        } else
#endif
        {
          {
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 0, b_i, 0);
            Tc2OpmBwdArgs a{};
            a.ctx = mt_bwd_ctx; a.dims = &dims; a.masks = &masks;
            a.weights = &bw.opm; a.tape = mt_bwd_bt;
            a.m_in = make_const_msa_view(m0, S, L, Cm);
            a.dz_out = make_const_pair_view(dz_a, L, Cz);
            a.dm_in = make_msa_view(dm_b, S, L, Cm);
            a.dz_in = make_pair_view(dz0_dst, L, Cz);
            a.cotangent.add_dz = 0; a.cotangent.has_dz = 1;
            a.eps = rp.eps_msa; a.add_residual = 1;
            const Tc2Status st = ops->opm_bwd(&a);
            if (__builtin_expect(prof, 0)) prof_sess.rec(ctx.stream, 3, 0, b_i, 1);
            if (st != TC2_OK) return st;
          }
          const Tc2Status add_st = tc2_trunk_add_bf16_async(dm0_dst, dm_b, dm_a, m_elems, ctx.stream);
          if (add_st != TC2_OK) return add_st;
        }
        cur_dm = dm0_dst;
        cur_dz = dz0_dst;
      } else {
        // Monomer: opm_bwd -> (dm3_opm, dz0), add cur_dm -> msa_trans -> msa_col -> msa_row(+add_dz to dz0).
        void* dz0_dst = first_blk ? dz_out.ptr : dz_b;
        {
          Tc2OpmBwdArgs a{};
          a.ctx = mt_bwd_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.opm; a.tape = mt_bwd_bt;
          a.m_in = make_const_msa_view(m3, S, L, Cm);
          a.dz_out = make_const_pair_view(dz_a, L, Cz);
          a.dm_in = make_msa_view(dm_a, S, L, Cm);
          a.dz_in = make_pair_view(dz0_dst, L, Cz);
          a.cotangent.add_dz = 0; a.cotangent.has_dz = 1;
          a.eps = rp.eps_msa; a.add_residual = 1;
          const Tc2Status st = ops->opm_bwd(&a);
          if (st != TC2_OK) return st;
        }
        const Tc2Status add_st = tc2_trunk_add_bf16_async(dm_a, dm_a, cur_dm, m_elems, ctx.stream);
        if (add_st != TC2_OK) return add_st;
        {
          Tc2MsaTransBwdArgs a{};
          a.ctx = mt_bwd_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.msa_trans; a.tape = mt_bwd_bt;
          a.m_in = make_const_msa_view(m2, S, L, Cm);
          a.dm_out = make_const_msa_view(dm_a, S, L, Cm);
          a.dm_in = make_msa_view(dm_b, S, L, Cm);
          a.cotangent.has_dm = 1; a.eps = rp.eps_msa; a.add_residual = 1;
          const Tc2Status st = ops->msa_trans_bwd(&a);
          if (st != TC2_OK) return st;
        }
        {
          Tc2MsaColBwdArgs a{};
          a.ctx = mt_bwd_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.msa_col; a.tape = nullptr;
          a.m_in = make_const_msa_view(m1, S, L, Cm);
          a.dm_out = make_const_msa_view(dm_b, S, L, Cm);
          a.dm_in = make_msa_view(dm_a, S, L, Cm);
          a.cotangent.has_dm = 1; a.eps = rp.eps_msa; a.add_residual = 1; a.is_global = 0;
          const Tc2Status st = ops->msa_col_bwd(&a);
          if (st != TC2_OK) return st;
        }
        void* dm0_dst = first_blk ? dm_out.ptr : dm_b;
        {
          Tc2MsaRowBwdArgs a{};
          a.ctx = mt_bwd_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.msa_row; a.tape = nullptr;
          a.m_in = make_const_msa_view(m0, S, L, Cm);
          a.z_in = make_const_pair_view(z0, L, Cz);
          a.dm_out = make_const_msa_view(dm_a, S, L, Cm);
          a.dm_in = make_msa_view(dm0_dst, S, L, Cm);
          a.dz_in = make_pair_view(dz0_dst, L, Cz);
          a.cotangent.add_dz = 1; a.cotangent.has_dm = 1; a.cotangent.has_dz = 1;
          a.keep_u8 = msa_keep; a.keep_rate_ptr = msa_kr;
          a.eps = rp.eps_msa; a.add_residual = 1;
#if defined(TC2_HAS_CUDA)
          void* mr_pb_c = nullptr; void* mr_q_c = nullptr;
          uint64_t mr_pb_cb = 0ULL, mr_q_cb = 0ULL;
          const bool use_mrc = !need_opm_msa_replay && mr_cache_ops_eligible(ops) &&
                               mr_cache_ptrs_for_block(bt, dims, tape_u8, ctx.tape_bytes, has_zb, has_mt,
                                                       &mr_pb_c, &mr_q_c, &mr_pb_cb, &mr_q_cb);
          Tc2Status st = TC2_OK;
          if (use_mrc) {
            st = ensure_w4_warmed_once(static_cast<int>(mt_bwd_ctx->device_ordinal), mt_bwd_ctx->stream);
            if (st == TC2_OK) {
              st = tc2_trunk_mr_v2_bwd_ex(&a, mr_pb_c, mr_pb_cb, mr_q_c, mr_q_cb);
            }
          } else {
            st = ops->msa_row_bwd(&a);
          }
#else
          const Tc2Status st = ops->msa_row_bwd(&a);
#endif
          if (st != TC2_OK) return st;
        }
        cur_dm = dm0_dst;
        cur_dz = dz0_dst;
      }
    }
    prof_sess.finish(ctx.stream, L, S);
    return TC2_OK;
  }

  const void* cur_dz = grads.dZ.ptr;

  // Walk blocks strictly in reverse; TIER_1 replays each block forward EXACTLY 1x.
  for (int64_t bi = static_cast<int64_t>(dims.N_blocks) - 1; bi >= 0; --bi) {
    const uint32_t b = static_cast<uint32_t>(bi);
    const Tc2BlockTapeDesc& bt = plan.blocks[b];
    const Tc2BlockWeightOffsets bw =
        raw_blk_bwd ? raw_block_weights_desc(ctx.arch_id)
                    : block_weights_desc(ctx.arch_id, dims.N_blocks, b);
    const PersistentLayout pl = build_persistent_layout(plan, bt, dims);
    const bool first_blk = (b == 0u);
    const bool has_zb_flag = ((bt.save_mask & TC2_SAVE_Z_BOUNDS) != 0u);
    const bool has_zb = has_zb_flag &&
                        bt.z_bounds[1].bytes > 0 && bt.z_bounds[2].bytes > 0 &&
                        bt.z_bounds[3].bytes > 0 && bt.z_bounds[4].bytes > 0;
    if (has_zb_flag && !has_zb) return TC2_ERR_UNSUPPORTED_ARCH;

    const bool has_tm_any = block_has_tm_any(bt);
    const bool has_tm_all = block_has_tm_all(bt, sm90);
    const bool has_ta_any = block_has_ta_any(bt);
    const bool has_ta_all = block_has_ta_all(bt, sm90);
    const bool has_pt_any = block_has_pt_any(bt);
    const bool has_pt_all = block_has_pt_all(bt);
    // Reject unsupported partial save masks (e.g. boundary-only 0x1 writing into immutable XLA tape)
    // until W3B-1 adds dedicated reconstruction prologues.
    if (has_tm_any != has_tm_all || has_ta_any != has_ta_all ||
        !(has_zb == has_tm_all && has_zb == has_ta_all) ||
        (inc_pt_bwd && (has_pt_any != has_pt_all || has_zb != has_pt_all))) {
      return TC2_ERR_UNSUPPORTED_ARCH;
    }

    // Sublayer scratch always occupies [pl.replay_base .. usable_scratch) (includes pad tail).
    Tc2ExecContext tape_sub_ctx = ctx;
    tape_sub_ctx.scratch_ptr = persistent_base + pl.replay_base;
    tape_sub_ctx.scratch_bytes = (usable_scratch > pl.replay_base) ? (usable_scratch - pl.replay_base) : 0ULL;
    tape_sub_ctx.tape_base = tape_u8;
    tape_sub_ctx.tape_bytes = ctx.tape_bytes;

    Tc2ExecContext replay_ctx = tape_sub_ctx;
    replay_ctx.tape_base = persistent_base;
    replay_ctx.tape_bytes = pl.replay_base;

    // Build clean disjoint block descriptor with replay slices populated in persistent arena.
    Tc2BlockTapeDesc rbt{};
    rbt.block_index = b;
    rbt.block_offset = 0;
    rbt.block_bytes = pl.replay_base;
    rbt.tm_l_pad = bt.tm_l_pad;
    rbt.ta_s_pad = bt.ta_s_pad;
    rbt.tier_effective = TC2_TAPE_TIER_4_FULL_SAVE;
    rbt.ta_y_cols = bt.ta_y_cols;
    rbt.opm_first = bt.opm_first;
    rbt.db_atomic = bt.db_atomic;
    if (!has_zb || !has_tm_all || !has_ta_all || (inc_pt_bwd && !has_pt_all)) {
      rbt.save_mask = TC2_SAVE_MASK_TIER_4_FULL_SAVE;
    }
    if (!has_zb) {
      for (int i = 0; i < 5; ++i) rbt.z_bounds[i] = pl.z_bounds[i];
    }
    if (!has_tm_all) {
      // Partial tape fallback (TIER_2/3 before W3B-1 reconstruction prologues):
      // require TIER_1 or TIER_4 unless persistent holds all tm slices.
      const bool pl_ps_nops_ok =
#if defined(TC2_HAS_CUDA)
          (sm90 || (sm120_tm_nops_active_for(plan.arch_id, plan.num_blocks, dims.L, dims.N_msa) &&
                    !fp8_tm_req) || fp8_sm120_tm_block_ok(plan, bt, dims, pl.replay_base, fp8_active, fp8_tm_req)) &&
#else
          sm90 &&
#endif
          pl.tm_ps[0].bytes == 0ULL && pl.tm_ps[1].bytes == 0ULL &&
          pl.tm_gs[0].bytes == 0ULL && pl.tm_gs[1].bytes == 0ULL;
      if (pl.tm_tri[0].bytes == 0 || pl.tm_planes[0].bytes == 0 ||
          (!pl_ps_nops_ok && pl.tm_ps[0].bytes == 0) ||
          (!sm90 && (pl.tm_st_in[0].bytes == 0 || pl.tm_st_out[0].bytes == 0))) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      }
      for (int d = 0; d < 2; ++d) {
        rbt.tm_tri[d] = pl.tm_tri[d];
        rbt.tm_st_in[d] = pl.tm_st_in[d];
        rbt.tm_st_out[d] = pl.tm_st_out[d];
        rbt.tm_planes[d] = pl.tm_planes[d];
        rbt.tm_ps[d] = pl.tm_ps[d];
        rbt.tm_gs[d] = pl.tm_gs[d];
      }
      if (pl_ps_nops_ok &&
#if defined(TC2_HAS_CUDA)
          !fp8_sm120_tm_block_ok(plan, bt, dims, pl.replay_base, fp8_active, fp8_tm_req) &&
#endif
          (!sm90_tm_nops_route_ok(ops, rbt, dims.L) ||
           ![]() noexcept {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
             return sm90_s1_enabled() && sm90_s1_bwd_enabled();
#else
             return false;
#endif
           }())) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      }
    }
    if (!has_ta_all) {
      if (pl.ta_o[0].bytes == 0 || pl.ta_lse[0].bytes == 0 || pl.ta_qkvg[0].bytes == 0 ||
          pl.ta_bias[0].bytes == 0 || (!sm90 && pl.ta_st_in[0].bytes == 0)) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      }
      for (int d = 0; d < 2; ++d) {
        rbt.ta_o[d] = pl.ta_o[d];
        rbt.ta_lse[d] = pl.ta_lse[d];
        rbt.ta_st_in[d] = pl.ta_st_in[d];
        rbt.ta_qkvg[d] = pl.ta_qkvg[d];
        rbt.ta_bias[d] = pl.ta_bias[d];
      }
    }
    if (inc_pt_bwd && !has_pt_all) {
      if (pl.pt_1bit.bytes == 0 || pl.ln_stats[4].bytes == 0) {
        return TC2_ERR_UNSUPPORTED_ARCH;
      }
      rbt.pt_relu_1bit = pl.pt_1bit;
      rbt.ln_stats[4] = pl.ln_stats[4];
    }

    const bool po_mx_z0 = (bt.tape_fmt_mask & TC2_TAPE_FMT_Z0) != 0u;
    const bool po_mx_zb = (bt.tape_fmt_mask & TC2_TAPE_FMT_Z_BOUNDS) != 0u;
    const bool po_mx_ta_o = (bt.tape_fmt_mask & TC2_TAPE_FMT_TA_O) != 0u;
    (void)po_mx_z0; (void)po_mx_zb; (void)po_mx_ta_o;
    const uint64_t po_z0_off = (pl.pair_in_stage.bytes > 0ULL) ? pl.pair_in_stage.offset : pl.z_bounds[0].offset;
    const void* z0 = (bt.pair_in.bytes > 0)
                         ? (po_mx_z0 ? static_cast<const void*>(persistent_base + po_z0_off)
                                     : static_cast<const void*>(tape_u8 + bt.pair_in.offset))
                         : nullptr;
    if (!z0) return TC2_ERR_INVALID_ARG;
    void* z1 = (has_zb && !po_mx_zb) ? (tape_u8 + bt.z_bounds[1].offset) : (persistent_base + pl.z_bounds[1].offset);
    void* z2 = (has_zb && !po_mx_zb) ? (tape_u8 + bt.z_bounds[2].offset) : (persistent_base + pl.z_bounds[2].offset);
    void* z3 = (has_zb && !po_mx_zb) ? (tape_u8 + bt.z_bounds[3].offset) : (persistent_base + pl.z_bounds[3].offset);
    // z4 is not needed for backward of ta_end! For replay we can use persistent z_bounds[4].
    void* z4_tmp = (has_zb && !po_mx_zb) ? (tape_u8 + bt.z_bounds[4].offset) : (persistent_base + pl.z_bounds[4].offset);
#if defined(TC2_HAS_CUDA)
    if (po_mx_z0) {
      const Tc2Status lz = mxfp8_load_z_if_fmt(true, tape_u8, ctx.tape_bytes, bt.pair_in, persistent_base + po_z0_off, t_elems, ctx.stream);
      if (lz != TC2_OK) return lz;
    }
    if (has_zb && po_mx_zb) {
      Tc2Status lz = mxfp8_load_z_if_fmt(true, tape_u8, ctx.tape_bytes, bt.z_bounds[1], z1, t_elems, ctx.stream);
      if (lz != TC2_OK) return lz;
      lz = mxfp8_load_z_if_fmt(true, tape_u8, ctx.tape_bytes, bt.z_bounds[2], z2, t_elems, ctx.stream);
      if (lz != TC2_OK) return lz;
      lz = mxfp8_load_z_if_fmt(true, tape_u8, ctx.tape_bytes, bt.z_bounds[3], z3, t_elems, ctx.stream);
      if (lz != TC2_OK) return lz;
    }
#endif

    // Exactly 1x replay of any sublayer whose backward tensors are absent from tape.
#if defined(TC2_HAS_CUDA)
    const bool po_fp8_tm = fp8_sm120_tm_block_ok(plan, bt, dims, pl.replay_base, fp8_active, fp8_tm_req);
#else
    const bool po_fp8_tm = false;
    (void)po_fp8_tm;
#endif
    if (!has_tm_all) {
      const uint8_t* po_rk0 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, dims.L, dims.C_z) : nullptr;
      const uint8_t* po_rk1 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, dims.L, dims.C_z) : nullptr;
      const bool po_r_nops = sm90 && (rbt.tm_ps[0].bytes == 0ULL || rbt.tm_ps[1].bytes == 0ULL);
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
      const bool po_re_s1 = (!po_fp8_tm) &&
          sm90_can_use_s1(ops, replay_ctx, rbt, /*save_tm=*/true, /*bias_seam_active=*/false, dims.L);
      if (po_r_nops && !po_re_s1) return TC2_ERR_UNSUPPORTED_ARCH;
      if (po_re_s1) {
        // PAIR_ONLY T1 (!has_zb) still needs z2 for ta_start replay; only skip when z2 is on tape.
        void* po_s1_z3 = (has_zb && rbt.tm_gs[0].bytes == 0ULL && rbt.tm_gs[1].bytes == 0ULL) ? nullptr : z2;
        const Tc2Status st = sm90_run_tm_pair_s1_fwd(
            replay_ctx, dims, masks, bw, rbt, rp, z0, z1, z1, po_s1_z3,
            po_rk0, po_rk1, use_drop ? pair_kr_f32 : nullptr, /*save_tm=*/true);
        if (st != TC2_OK) return st;
      } else
#else
      if (po_r_nops) return TC2_ERR_UNSUPPORTED_ARCH;
#endif
      {
        // Replay tm_out -> z1
        {
          Tc2TriMulFwdArgs a{};
          a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.trimul_out; a.tape = &rbt;
          a.z_in = make_const_pair_view(z0, dims.L, dims.C_z);
          a.z_out = make_pair_view(z1, dims.L, dims.C_z);
          if (!sm90 && !po_fp8_tm) a.ln_stats_out = Tc2LnStatsOut{seam_buf, t_elems, 2ULL, 8ULL, 1u, {0u}};
          a.keep_u8 = po_rk0;
          a.keep_rate_ptr = use_drop ? pair_kr_f32 : nullptr;
          a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
          a.outgoing = 1; a.add_residual = 1; a.save_for_bwd = 1;
#if defined(TC2_HAS_CUDA)
          const Tc2Status st = po_fp8_tm ? fp8_run_sm120_tm_fwd(&a, fp8_f16_acc) : ops->trimul_fwd(&a);
#else
          const Tc2Status st = ops->trimul_fwd(&a);
#endif
          if (st != TC2_OK) return st;
        }
        // Replay tm_in -> z2
        {
          Tc2TriMulFwdArgs a{};
          a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.trimul_in; a.tape = &rbt;
          a.z_in = make_const_pair_view(z1, dims.L, dims.C_z);
          a.z_out = make_pair_view(z2, dims.L, dims.C_z);
          if (!sm90 && !po_fp8_tm) a.prev_ln_stats = seam_buf;
          a.keep_u8 = po_rk1;
          a.keep_rate_ptr = use_drop ? pair_kr_f32 : nullptr;
          a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
          a.outgoing = 0; a.add_residual = 1; a.save_for_bwd = 1;
#if defined(TC2_HAS_CUDA)
          const Tc2Status st = po_fp8_tm ? fp8_run_sm120_tm_fwd(&a, fp8_f16_acc) : ops->trimul_fwd(&a);
#else
          const Tc2Status st = ops->trimul_fwd(&a);
#endif
          if (st != TC2_OK) return st;
        }
      }
    }
    if (!has_ta_all) {
      // Replay ta_start -> z3
      {
        Tc2TriAttnFwdArgs a{};
        a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
        a.weights = &bw.triattn_start; a.tape = &rbt;
        a.z_in = make_const_pair_view(z2, dims.L, dims.C_z);
        a.z_out = make_pair_view(z3, dims.L, dims.C_z);
        a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 2, dims.L, dims.C_z) : nullptr;
        a.keep_rate_ptr = use_drop ? pair_kr_f32 : nullptr;
        a.eps = rp.eps_ta; a.ending = 0; a.add_residual = 1; a.save_for_bwd = 1;
        a.reserved = ta_rsv;
        const Tc2Status st = ops->triattn_fwd(&a);
        if (st != TC2_OK) return st;
      }
      // Replay ta_end (needed only to populate saved o/lse/qkvg/bias/stats; z4_tmp unused after).
      {
        Tc2TriAttnFwdArgs a{};
        a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
        a.weights = &bw.triattn_end; a.tape = &rbt;
        a.z_in = make_const_pair_view(z3, dims.L, dims.C_z);
        a.z_out = make_pair_view(z4_tmp, dims.L, dims.C_z);
        a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 3, dims.L, dims.C_z) : nullptr;
        a.keep_rate_ptr = use_drop ? pair_kr_f32 : nullptr;
        a.eps = rp.eps_ta; a.ending = 1; a.add_residual = 1; a.save_for_bwd = 1;
        a.reserved = ta_rsv;
        const Tc2Status st = ops->triattn_fwd(&a);
        if (st != TC2_OK) return st;
      }
    }

    if (inc_pt_bwd && !has_pt_all) {
      void* z5_tmp = (cur_dz == dz_ping) ? dz_pong : dz_ping;
      Tc2PairTransFwdArgs a{};
      a.ctx = &replay_ctx; a.dims = &dims; a.masks = &masks;
      a.weights = &bw.pair_trans; a.tape = &rbt;
      a.z_in = make_const_pair_view(z4_tmp, dims.L, dims.C_z);
      a.z_out = make_pair_view(z5_tmp, dims.L, dims.C_z);
      a.eps = rp.eps_pt; a.add_residual = 1; a.save_for_bwd = 1;
#if defined(TC2_HAS_CUDA)
      const Tc2Status st = fp8_run_pt_fwd_or_fallback(ops, use_fp8_pt, &a, fp8_f16_acc);
#else
      const Tc2Status st = ops->pair_trans_fwd(&a);
#endif
      if (st != TC2_OK) return st;
    }

    // Reverse execution with strictly non-aliasing ping/pong gradient buffers.
    void* dz4 = (cur_dz == dz_ping) ? dz_pong : dz_ping;
    void* dz3 = inc_pt_bwd ? ((dz4 == dz_ping) ? dz_pong : dz_ping) : dz_ping;
    void* dz2 = inc_pt_bwd ? ((dz3 == dz_ping) ? dz_pong : dz_ping) : dz_pong;
    void* dz1 = inc_pt_bwd ? ((dz2 == dz_ping) ? dz_pong : dz_ping) : dz_ping;
    void* dz0 = first_blk ? dz_out.ptr : (inc_pt_bwd ? ((dz1 == dz_ping) ? dz_pong : dz_ping) : dz_pong);

    const Tc2ExecContext* pt_bwd_ctx = has_pt_all ? &tape_sub_ctx : &replay_ctx;
    const Tc2BlockTapeDesc* pt_bwd_bt = has_pt_all ? &bt : &rbt;
    const Tc2ExecContext* ta_bwd_ctx = has_ta_all ? &tape_sub_ctx : &replay_ctx;
    const Tc2BlockTapeDesc* ta_bwd_bt = has_ta_all ? &bt : &rbt;
#if defined(TC2_HAS_CUDA)
    const bool po_mx_tm_stage = has_tm_all && !po_fp8_tm &&
                                ((bt.tape_fmt_mask & (TC2_TAPE_FMT_TM_TRI | TC2_TAPE_FMT_TM_PLANES)) != 0u);
    Tc2ExecContext po_mx_tm_ctx = replay_ctx;
    Tc2BlockTapeDesc po_mx_tm_bt = bt;
    if (po_mx_tm_stage) {
      po_mx_tm_bt = mxfp8_make_tm_stage_desc(
          bt, pl.replay_base, pl.tm_tri, pl.tm_st_in, pl.tm_st_out,
          pl.tm_planes, pl.tm_ps, pl.tm_gs);
      const Tc2Status lst = mxfp8_load_tm_tape_to_stage(
          bt, po_mx_tm_bt, tape_u8, ctx.tape_bytes, persistent_base, ctx.stream);
      if (lst != TC2_OK) return lst;
    }
    const Tc2ExecContext* tm_bwd_ctx = has_tm_all ? (po_mx_tm_stage ? &po_mx_tm_ctx : &tape_sub_ctx) : &replay_ctx;
    const Tc2BlockTapeDesc* tm_bwd_bt = has_tm_all ? (po_mx_tm_stage ? &po_mx_tm_bt : &bt) : &rbt;
#else
    const Tc2ExecContext* tm_bwd_ctx = has_tm_all ? &tape_sub_ctx : &replay_ctx;
    const Tc2BlockTapeDesc* tm_bwd_bt = has_tm_all ? &bt : &rbt;
#endif

    Tc2CotangentSpec cspec{};
    cspec.add_dz = 0;
    cspec.alias_proven_safe = 0;
    cspec.has_dz = 1;

    // 5. Optional fused PairTransition backward (Stage-1.5)
    if (inc_pt_bwd) {
      Tc2PairTransBwdArgs a{};
      a.ctx = pt_bwd_ctx; a.dims = &dims; a.masks = &masks;
      a.weights = &bw.pair_trans; a.tape = pt_bwd_bt;
      a.z_in = make_const_pair_view(z4_tmp, dims.L, dims.C_z);
      a.dz_out = make_const_pair_view(cur_dz, dims.L, dims.C_z);
      a.dz_in = make_pair_view(dz4, dims.L, dims.C_z);
      a.cotangent = cspec; a.eps = rp.eps_pt; a.add_residual = 1;
#if defined(TC2_HAS_CUDA)
      const Tc2Status st = fp8_run_pt_bwd_or_fallback(ops, use_fp8_pt, &a, fp8_f16_acc);
#else
      const Tc2Status st = ops->pair_trans_bwd(&a);
#endif
      if (st != TC2_OK) return st;
    }

    // 4. TriAttn ending backward
    {
      Tc2TriAttnBwdArgs a{};
      a.ctx = ta_bwd_ctx; a.dims = &dims; a.masks = &masks;
      a.weights = &bw.triattn_end; a.tape = ta_bwd_bt;
      a.z_in = make_const_pair_view(z3, dims.L, dims.C_z);
      a.dz_out = make_const_pair_view(inc_pt_bwd ? dz4 : cur_dz, dims.L, dims.C_z);
      a.dz_in = make_pair_view(dz3, dims.L, dims.C_z);
      a.cotangent = cspec;
      a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 3, dims.L, dims.C_z) : nullptr;
      a.keep_rate_ptr = use_drop ? pair_kr_f32 : nullptr;
      a.eps = rp.eps_ta; a.ending = 1; a.add_residual = 1;
      a.reserved[0] = ta_rsv;
#if defined(TC2_HAS_CUDA)
      const Tc2Status st = (has_ta_all && po_mx_ta_o)
                               ? mxfp8_run_ta_bwd(ops, &a, false, &tape_sub_ctx, &bt, persistent_base, pl)
                               : ops->triattn_bwd(&a);
#else
      const Tc2Status st = ops->triattn_bwd(&a);
#endif
      if (st != TC2_OK) return st;
    }

    // 3. TriAttn starting backward
    {
      Tc2TriAttnBwdArgs a{};
      a.ctx = ta_bwd_ctx; a.dims = &dims; a.masks = &masks;
      a.weights = &bw.triattn_start; a.tape = ta_bwd_bt;
      a.z_in = make_const_pair_view(z2, dims.L, dims.C_z);
      a.dz_out = make_const_pair_view(dz3, dims.L, dims.C_z);
      a.dz_in = make_pair_view(dz2, dims.L, dims.C_z);
      a.cotangent = cspec;
      a.keep_u8 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 2, dims.L, dims.C_z) : nullptr;
      a.keep_rate_ptr = use_drop ? pair_kr_f32 : nullptr;
      a.eps = rp.eps_ta; a.ending = 0; a.add_residual = 1;
      a.reserved[0] = ta_rsv;
#if defined(TC2_HAS_CUDA)
      const Tc2Status st = (has_ta_all && po_mx_ta_o)
                               ? mxfp8_run_ta_bwd(ops, &a, false, &tape_sub_ctx, &bt, persistent_base, pl)
                               : ops->triattn_bwd(&a);
#else
      const Tc2Status st = ops->triattn_bwd(&a);
#endif
      if (st != TC2_OK) return st;
    }

    // 2. TriMul incoming + outgoing backward (paired S1 on Hopper when active).
    {
      const uint8_t* po_bk0 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 0, dims.L, dims.C_z) : nullptr;
      const uint8_t* po_bk1 = use_drop ? pair_keep_ptr(keep_main_pair_u8, b, 1, dims.L, dims.C_z) : nullptr;
      const bool po_b_nops = sm90 && (tm_bwd_bt->tm_ps[0].bytes == 0ULL || tm_bwd_bt->tm_ps[1].bytes == 0ULL);
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
      const bool po_bwd_s1 = (!po_fp8_tm) &&
          sm90_can_use_s1_bwd(ops, *tm_bwd_ctx, *tm_bwd_bt, dims.L);
      if (po_b_nops && !po_bwd_s1) return TC2_ERR_UNSUPPORTED_ARCH;
      if (po_bwd_s1) {
        const Tc2Status st = sm90_run_tm_pair_s1_bwd(
            *tm_bwd_ctx, dims, masks, bw, *tm_bwd_bt, rp, z0, z1, dz2, dz1, dz0,
            po_bk0, po_bk1, use_drop ? pair_kr_f32 : nullptr);
        if (st != TC2_OK) return st;
      } else
#else
      if (po_b_nops) return TC2_ERR_UNSUPPORTED_ARCH;
#endif
      {
        {
          Tc2TriMulBwdArgs a{};
          a.ctx = tm_bwd_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.trimul_in; a.tape = tm_bwd_bt;
          a.z_in = make_const_pair_view(z1, dims.L, dims.C_z);
          a.dz_out = make_const_pair_view(dz2, dims.L, dims.C_z);
          a.dz_in = make_pair_view(dz1, dims.L, dims.C_z);
          a.cotangent = cspec; a.cotangent.preserve_fp32_res_round = 1;
          a.keep_u8 = po_bk1;
          a.keep_rate_ptr = use_drop ? pair_kr_f32 : nullptr;
          a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
          a.outgoing = 0; a.add_residual = 1;
#if defined(TC2_HAS_CUDA)
          const Tc2Status st = po_fp8_tm ? fp8_run_sm120_tm_bwd(&a, fp8_f16_acc) : ops->trimul_bwd(&a);
#else
          const Tc2Status st = ops->trimul_bwd(&a);
#endif
          if (st != TC2_OK) return st;
        }

        // 1. TriMul outgoing backward
        {
          Tc2TriMulBwdArgs a{};
          a.ctx = tm_bwd_ctx; a.dims = &dims; a.masks = &masks;
          a.weights = &bw.trimul_out; a.tape = tm_bwd_bt;
          a.z_in = make_const_pair_view(z0, dims.L, dims.C_z);
          a.dz_out = make_const_pair_view(dz1, dims.L, dims.C_z);
          a.dz_in = make_pair_view(dz0, dims.L, dims.C_z);
          a.cotangent = cspec; a.cotangent.preserve_fp32_res_round = 1;
          a.keep_u8 = po_bk0;
          a.keep_rate_ptr = use_drop ? pair_kr_f32 : nullptr;
          a.eps_in = rp.eps_tm_in; a.eps_out = rp.eps_tm_out;
          a.outgoing = 1; a.add_residual = 1;
#if defined(TC2_HAS_CUDA)
          const Tc2Status st = po_fp8_tm ? fp8_run_sm120_tm_bwd(&a, fp8_f16_acc) : ops->trimul_bwd(&a);
#else
          const Tc2Status st = ops->trimul_bwd(&a);
#endif
          if (st != TC2_OK) return st;
        }
      }
    }

    cur_dz = dz0;
  }

  return TC2_OK;
}

#if defined(TC2_HAS_CUDA)
Tc2Status tc2_v7_msa_row_fwd(const Tc2MsaRowFwdArgs* args) {
  if (!args || !args->ctx || !args->dims) return TC2_ERR_INVALID_ARG;
  if (v7_mr_legacy_enabled()) return msa_row_fwd_native(args);
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(args->ctx->device_ordinal), args->ctx->stream);
  if (ws != TC2_OK) return ws;
  return tc2_trunk_mr_v2_fwd(args);
}

Tc2Status tc2_v7_msa_row_bwd(const Tc2MsaRowBwdArgs* args) {
  if (!args || !args->ctx || !args->dims) return TC2_ERR_INVALID_ARG;
  if (v7_mr_legacy_enabled()) return msa_row_bwd_native(args);
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(args->ctx->device_ordinal), args->ctx->stream);
  if (ws != TC2_OK) return ws;
  return tc2_trunk_mr_v2_bwd(args);
}

#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
namespace {
inline bool w8_sm90_ta_slice_ok(
    const Tc2ExecContext* ctx, const Tc2TapeSlice& s, uint64_t need) noexcept {
  return ctx && ctx->tape_base &&
         (reinterpret_cast<uintptr_t>(ctx->tape_base) & (TC2_CACHE_ALIGN - 1ULL)) == 0ULL &&
         (s.offset % TC2_CACHE_ALIGN) == 0ULL && s.offset <= ctx->tape_bytes &&
         need <= s.bytes && s.bytes <= ctx->tape_bytes - s.offset;
}
inline Tc2Status w8_map_rc(int rc) noexcept {
  if (rc == 0) return TC2_OK;
  if (rc == 1) return TC2_ERR_INVALID_ARG;
  return TC2_ERR_CUDA;
}
inline bool w8_is_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}
inline bool w8_range_valid(const void* p, uint64_t bytes) noexcept {
  if (!p) return bytes == 0ULL;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  return bytes <= (UINT64_MAX - static_cast<uint64_t>(addr));
}
inline bool w8_ranges_overlap(const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0ULL || bb == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa <= pb) return static_cast<uint64_t>(pb - pa) < ab;
  return static_cast<uint64_t>(pa - pb) < bb;
}
struct W8LiveRange {
  const void* ptr;
  uint64_t bytes;
  bool writable;
};
inline bool w8_validate_live_ranges(const W8LiveRange* rs, int n) noexcept {
  for (int i = 0; i < n; ++i) {
    if (!w8_range_valid(rs[i].ptr, rs[i].bytes)) return false;
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if ((rs[i].writable || rs[j].writable) &&
          w8_ranges_overlap(rs[i].ptr, rs[i].bytes, rs[j].ptr, rs[j].bytes)) {
        return false;
      }
    }
  }
  return true;
}
inline bool w8_pair_view_ok(const Tc2TensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && w8_is_aligned(v.ptr, 16ULL) && v.dtype == TC2_DTYPE_BF16 &&
         v.rows >= T && v.cols == 128ULL && v.ld == 128ULL;
}
inline bool w8_pair_view_ok(const Tc2ConstTensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && w8_is_aligned(v.ptr, 16ULL) && v.dtype == TC2_DTYPE_BF16 &&
         v.rows >= T && v.cols == 128ULL && v.ld == 128ULL;
}
inline bool w8_extract_seq_mask(const Tc2MaskViews* masks, uint32_t L, const uint8_t** out_mask) noexcept {
  *out_mask = nullptr;
  if (!masks) return true;
  if (masks->L != L) return false;
  if ((masks->mask_flags & TC2_MASK_PHYSICAL_PAD) != 0u && masks->seq_mask_u8 == nullptr) return false;
  *out_mask = masks->seq_mask_u8;
  return true;
}
inline bool w8_unpack_ta_weights(
    const Tc2ExecContext* ctx, const Tc2Dims* dims, const Tc2SublayerWeightDesc* wdesc,
    int ending, const uint8_t** out_base, uint64_t* out_total_slab) noexcept {
  if (!ctx || !ctx->weight_slab_base || !dims || !wdesc || !out_base) return false;
  if (ctx->arch_id != TC2_ARCH_SM90A || dims->N_blocks == 0u || dims->N_blocks > TC2_MAX_EVOFORMER_BLOCKS) return false;
  if ((reinterpret_cast<uintptr_t>(ctx->weight_slab_base) & (TC2_WEIGHT_SLAB_ALIGN - 1ULL)) != 0ULL) return false;
  const bool raw_blk = (wdesc->flags & TC2_WFLAG_RAW_BLOCK_PAYLOAD) != 0u;
  if (raw_blk && dims->N_blocks != 1u) return false;
  const uint64_t data_off = raw_blk ? 0ULL : wl_data_offset(dims->N_blocks);
  const uint64_t blk_b = wl_block_bytes(TC2_ARCH_SM90A);
  const uint64_t total_slab = raw_blk ? blk_b : wl_total_slab_bytes(TC2_ARCH_SM90A, dims->N_blocks);
  if ((wdesc->offset % TC2_WEIGHT_SLAB_ALIGN) != 0ULL || wdesc->offset < data_off ||
      wdesc->offset > total_slab || wdesc->bytes > total_slab - wdesc->offset) return false;
  const uint64_t blk_idx = raw_blk ? 0ULL : ((wdesc->offset - data_off) / blk_b);
  if (blk_idx >= dims->N_blocks) return false;
  const Tc2BlockWeightOffsets eb = raw_blk
      ? wl_compute_raw_block_offsets(TC2_ARCH_SM90A)
      : wl_compute_block_offsets(TC2_ARCH_SM90A, dims->N_blocks, static_cast<uint32_t>(blk_idx));
  const Tc2SublayerWeightDesc& exp = ending ? eb.triattn_end : eb.triattn_start;
  if (wdesc->offset != exp.offset || wdesc->bytes != exp.bytes ||
      wdesc->layout_kind != exp.layout_kind || exp.layout_kind != TC2_WLAYOUT_SM90_TRIATTN_BF16 ||
      (raw_blk && wdesc->flags != exp.flags)) {
    return false;
  }
  *out_base = static_cast<const uint8_t*>(ctx->weight_slab_base) + wdesc->offset;
  if (out_total_slab) *out_total_slab = total_slab;
  return true;
}
inline Tc2Status tc2_w8_sm90a_triattn_fwd(
    const Tc2TriAttnFwdArgs* args, void* o_buf_override = nullptr) {
  if (!args || !args->ctx || !args->dims || !args->weights ||
      args->ctx->arch_id != TC2_ARCH_SM90A ||
      args->dims->C_z != 128u || args->ln_stats_out.valid != 0u ||
      (args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t L = args->dims->L;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t T = l64 * l64;
  if (!w8_pair_view_ok(args->z_in, T) || !w8_pair_view_ok(args->z_out, T)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = nullptr;
  if (!w8_extract_seq_mask(args->masks, L, &seq_m)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr &&
      (!w8_is_aligned(args->keep_rate_ptr, alignof(float)) || !w8_range_valid(args->keep_rate_ptr, sizeof(float)))) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t keep_bytes = l64 * 128ULL;
  if (args->keep_u8 && !w8_range_valid(args->keep_u8, keep_bytes)) return TC2_ERR_INVALID_ARG;
  if (args->ctx->scratch_bytes > 0ULL &&
      (!args->ctx->scratch_ptr || !w8_is_aligned(args->ctx->scratch_ptr, TC2_CACHE_ALIGN) ||
       !w8_range_valid(args->ctx->scratch_ptr, args->ctx->scratch_bytes))) {
    return TC2_ERR_INVALID_ARG;
  }
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  ensure_w8_qtail_stream_registered(dev, args->ctx->stream);
  const uint8_t* wb = nullptr;
  uint64_t total_slab = 0ULL;
  if (!w8_unpack_ta_weights(args->ctx, args->dims, args->weights, args->ending ? 1 : 0, &wb, &total_slab)) {
    return TC2_ERR_INVALID_ARG;
  }
  using TW = TriAttnSm90Layout;
  const uint64_t pair_raw_b = T * 128ULL * 2ULL;
  const uint64_t pair_b = align256(pair_raw_b);
  const uint64_t bias_ld = static_cast<uint64_t>((L + 7u) & ~7u);
  const uint64_t lse_ld = static_cast<uint64_t>((L + 3u) & ~3u);
  const uint64_t bias_b = 4ULL * l64 * bias_ld * 2ULL;
  const uint64_t lse_b = 4ULL * l64 * lse_ld * 4ULL;
  const bool save = (args->save_for_bwd != 0u);
  const int idx = args->ending ? 1 : 0;
  W5Bump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0ULL};
  void *q_buf = nullptr, *k_buf = nullptr, *v_buf = nullptr, *g_buf = nullptr;
  void *sbias_buf = nullptr, *o_buf = nullptr;
  float* lse_buf = nullptr;
  int* any_live_ws = sc.take<int>(256ULL);
  if (!any_live_ws) return TC2_ERR_OOM;
  const uint64_t o_slice_need = o_buf_override ? tc2_mxfp8_elems_total_bytes(T * 128ULL) : pair_raw_b;
  if (save) {
    if (!args->tape ||
        !w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_qkvg[idx], 4ULL * pair_b) ||
        !w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_bias[idx], bias_b) ||
        !w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_o[idx], o_slice_need) ||
        !w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_lse[idx], lse_b)) {
      return TC2_ERR_INVALID_ARG;
    }
    uint8_t* tb = static_cast<uint8_t*>(args->ctx->tape_base);
    uint8_t* qp = tb + args->tape->ta_qkvg[idx].offset;
    q_buf = qp;
    k_buf = qp + pair_b;
    v_buf = qp + 2ULL * pair_b;
    g_buf = qp + 3ULL * pair_b;
    sbias_buf = tb + args->tape->ta_bias[idx].offset;
    o_buf = o_buf_override ? o_buf_override : static_cast<void*>(tb + args->tape->ta_o[idx].offset);
    lse_buf = reinterpret_cast<float*>(tb + args->tape->ta_lse[idx].offset);
  } else {
    q_buf = sc.take<uint16_t>(pair_b / 2ULL);
    k_buf = sc.take<uint16_t>(pair_b / 2ULL);
    v_buf = sc.take<uint16_t>(pair_b / 2ULL);
    g_buf = sc.take<uint16_t>(pair_b / 2ULL);
    sbias_buf = sc.take<uint16_t>((bias_b + 1ULL) / 2ULL);
    o_buf = sc.take<uint16_t>(pair_b / 2ULL);
    if (!q_buf || !k_buf || !v_buf || !g_buf || !sbias_buf || !o_buf) return TC2_ERR_OOM;
  }
  const W8LiveRange lr[] = {
      {args->z_in.ptr, pair_raw_b, false},
      {args->z_out.ptr, pair_raw_b, true},
      {args->ctx->weight_slab_base, total_slab, false},
      {seq_m, seq_m ? l64 : 0ULL, false},
      {args->keep_u8, args->keep_u8 ? keep_bytes : 0ULL, false},
      {args->keep_rate_ptr, args->keep_rate_ptr ? sizeof(float) : 0ULL, false},
      {sbias_buf, bias_b, true},
      {q_buf, pair_b, true}, {k_buf, pair_b, true}, {v_buf, pair_b, true}, {g_buf, pair_b, true},
      {o_buf, pair_raw_b, true},
      {lse_buf, lse_buf ? lse_b : 0ULL, true},
      {any_live_ws, 256ULL * sizeof(int), true},
  };
  if (!w8_validate_live_ranges(lr, static_cast<int>(sizeof(lr) / sizeof(lr[0])))) {
    return TC2_ERR_INVALID_ARG;
  }
  const int rc = tc2_w8_ta_fwd(
      static_cast<int>(L), args->eps, args->ending ? 1 : 0, args->add_residual != 0u ? 1 : 0,
      save ? 1 : 0, args->z_in.ptr, seq_m,
      wb + TW::kW4, wb + TW::kWb16,
      reinterpret_cast<const float*>(wb + TW::kGbF32),
      reinterpret_cast<const float*>(wb + TW::kBoF32),
      wb + TW::kWo,
      reinterpret_cast<const float*>(wb + TW::kGamma),
      reinterpret_cast<const float*>(wb + TW::kBeta),
      args->keep_u8, args->keep_rate_ptr,
      /*bias_in_opt=*/nullptr, /*bias_in_ld=*/0,
      /*bias_out_opt=*/nullptr, nullptr, nullptr, nullptr, 0.0f, 0,
      q_buf, k_buf, v_buf, g_buf, sbias_buf, o_buf, lse_buf,
      any_live_ws, args->z_out.ptr, args->ctx->stream);
  if (rc != 0) return w8_map_rc(rc);
  if (save && o_buf_override) {
    uint8_t* tb = static_cast<uint8_t*>(args->ctx->tape_base);
    return tc2_trunk_mxfp8_pack_k32_soa(
        o_buf_override, tb + args->tape->ta_o[idx].offset, T * 128ULL, args->ctx->stream);
  }
  return TC2_OK;
}
inline Tc2Status tc2_w8_sm90a_triattn_bwd(
    const Tc2TriAttnBwdArgs* args, void* o_stage_override = nullptr) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape ||
      args->ctx->arch_id != TC2_ARCH_SM90A || args->dims->C_z != 128u ||
      (args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t L = args->dims->L;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t T = l64 * l64;
  if (!w8_pair_view_ok(args->z_in, T) || !w8_pair_view_ok(args->dz_out, T) ||
      !w8_pair_view_ok(args->dz_in, T)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = nullptr;
  if (!w8_extract_seq_mask(args->masks, L, &seq_m)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr &&
      (!w8_is_aligned(args->keep_rate_ptr, alignof(float)) || !w8_range_valid(args->keep_rate_ptr, sizeof(float)))) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t keep_bytes = l64 * 128ULL;
  if (args->keep_u8 && !w8_range_valid(args->keep_u8, keep_bytes)) return TC2_ERR_INVALID_ARG;
  if (args->ctx->scratch_bytes > 0ULL &&
      (!args->ctx->scratch_ptr || !w8_is_aligned(args->ctx->scratch_ptr, TC2_CACHE_ALIGN) ||
       !w8_range_valid(args->ctx->scratch_ptr, args->ctx->scratch_bytes))) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* wb = nullptr;
  uint64_t total_slab = 0ULL;
  if (!w8_unpack_ta_weights(args->ctx, args->dims, args->weights, args->ending ? 1 : 0, &wb, &total_slab)) {
    return TC2_ERR_INVALID_ARG;
  }
  using TW = TriAttnSm90Layout;
  const uint64_t pair_raw_b = T * 128ULL * 2ULL;
  const uint64_t pair_b = align256(pair_raw_b);
  const uint64_t bias_ld = static_cast<uint64_t>((L + 7u) & ~7u);
  const uint64_t lse_ld = static_cast<uint64_t>((L + 3u) & ~3u);
  const uint64_t bias_b = 4ULL * l64 * bias_ld * 2ULL;
  const uint64_t lse_b = 4ULL * l64 * lse_ld * 4ULL;
  const uint64_t dbias_b = 4ULL * l64 * bias_ld * 4ULL;
  const int idx = args->ending ? 1 : 0;
  const uint64_t o_slice_need = o_stage_override ? tc2_mxfp8_elems_total_bytes(T * 128ULL) : pair_raw_b;
  if (!w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_qkvg[idx], 4ULL * pair_b) ||
      !w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_bias[idx], bias_b) ||
      !w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_o[idx], o_slice_need) ||
      !w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_lse[idx], lse_b)) {
    return TC2_ERR_INVALID_ARG;
  }
  W5Bump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0ULL};
  void* dO_ws = sc.take<uint16_t>(pair_b / 2ULL);
  void* dG_ws = sc.take<uint16_t>(pair_b / 2ULL);
  void* dq_ws = sc.take<uint16_t>(pair_b / 2ULL);
  void* dk_ws = sc.take<uint16_t>(pair_b / 2ULL);
  void* dv_ws = sc.take<uint16_t>(pair_b / 2ULL);
  float* delta_ws = sc.take<float>(lse_b / 4ULL);
  float* dbias_ws = sc.take<float>(dbias_b / 4ULL);
  if (!dO_ws || !dG_ws || !dq_ws || !dk_ws || !dv_ws || !delta_ws || !dbias_ws) return TC2_ERR_OOM;
  const uint8_t* tb = static_cast<const uint8_t*>(args->ctx->tape_base);
  const uint8_t* qp = tb + args->tape->ta_qkvg[idx].offset;
  const void* sbias_ptr = tb + args->tape->ta_bias[idx].offset;
  const void* o_ptr = o_stage_override ? o_stage_override : static_cast<const void*>(tb + args->tape->ta_o[idx].offset);
  const float* lse_ptr = reinterpret_cast<const float*>(tb + args->tape->ta_lse[idx].offset);
  const W8LiveRange lr[] = {
      {args->z_in.ptr, pair_raw_b, false},
      {args->dz_out.ptr, pair_raw_b, false},
      {args->dz_in.ptr, pair_raw_b, true},
      {args->ctx->weight_slab_base, total_slab, false},
      {seq_m, seq_m ? l64 : 0ULL, false},
      {args->keep_u8, args->keep_u8 ? keep_bytes : 0ULL, false},
      {args->keep_rate_ptr, args->keep_rate_ptr ? sizeof(float) : 0ULL, false},
      {qp, 4ULL * pair_b, false},
      {sbias_ptr, bias_b, false},
      {o_ptr, pair_raw_b, false},
      {lse_ptr, lse_b, false},
      {dO_ws, pair_b, true}, {dG_ws, pair_b, true},
      {dq_ws, pair_b, true}, {dk_ws, pair_b, true}, {dv_ws, pair_b, true},
      {delta_ws, lse_b, true}, {dbias_ws, dbias_b, true},
  };
  if (!w8_validate_live_ranges(lr, static_cast<int>(sizeof(lr) / sizeof(lr[0])))) {
    return TC2_ERR_INVALID_ARG;
  }
  if (o_stage_override) {
    const Tc2Status ust = tc2_trunk_mxfp8_unpack_k32_soa(
        tb + args->tape->ta_o[idx].offset, o_stage_override, T * 128ULL, args->ctx->stream);
    if (ust != TC2_OK) return ust;
  }
  const int rc = tc2_w8_ta_bwd(
      static_cast<int>(L), args->eps, args->ending ? 1 : 0,
      args->add_residual != 0u ? 1 : 0, args->cotangent.add_dz != 0u ? 1 : 0,
      args->z_in.ptr, args->dz_out.ptr, seq_m,
      wb + TW::kW4,
      reinterpret_cast<const float*>(wb + TW::kWbF32),
      reinterpret_cast<const float*>(wb + TW::kGbF32),
      wb + TW::kWo,
      reinterpret_cast<const float*>(wb + TW::kGamma),
      args->keep_u8, args->keep_rate_ptr,
      qp, qp + pair_b, qp + 2ULL * pair_b, qp + 3ULL * pair_b,
      sbias_ptr, /*bias_in_ld=*/0,
      o_ptr, lse_ptr,
      dO_ws, dG_ws, dq_ws, dk_ws, dv_ws, delta_ws, dbias_ws,
      args->dz_in.ptr, args->ctx->stream);
  return w8_map_rc(rc);
}
}  // namespace

Tc2Status tc2_w8_sm90a_triattn_fwd_mxfp8(const Tc2TriAttnFwdArgs* args, void* o_buf_stage) {
  return tc2_w8_sm90a_triattn_fwd(args, o_buf_stage);
}

Tc2Status tc2_w8_sm90a_triattn_bwd_mxfp8(const Tc2TriAttnBwdArgs* args, void* o_buf_stage) {
  return tc2_w8_sm90a_triattn_bwd(args, o_buf_stage);
}

Tc2Status tc2_w8_sm90a_triattn_fwd_olse(const Tc2TriAttnFwdArgs* args, void* o_buf_override) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape ||
      args->save_for_bwd == 0u ||
      args->ctx->arch_id != TC2_ARCH_SM90A ||
      args->dims->C_z != 128u || args->ln_stats_out.valid != 0u ||
      (args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t L = args->dims->L;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t T = l64 * l64;
  if (!w8_pair_view_ok(args->z_in, T) || !w8_pair_view_ok(args->z_out, T)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = nullptr;
  if (!w8_extract_seq_mask(args->masks, L, &seq_m)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr &&
      (!w8_is_aligned(args->keep_rate_ptr, alignof(float)) || !w8_range_valid(args->keep_rate_ptr, sizeof(float)))) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t keep_bytes = l64 * 128ULL;
  if (args->keep_u8 && !w8_range_valid(args->keep_u8, keep_bytes)) return TC2_ERR_INVALID_ARG;
  if (args->ctx->scratch_bytes > 0ULL &&
      (!args->ctx->scratch_ptr || !w8_is_aligned(args->ctx->scratch_ptr, TC2_CACHE_ALIGN) ||
       !w8_range_valid(args->ctx->scratch_ptr, args->ctx->scratch_bytes))) {
    return TC2_ERR_INVALID_ARG;
  }
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  ensure_w8_qtail_stream_registered(dev, args->ctx->stream);
  const uint8_t* wb = nullptr;
  uint64_t total_slab = 0ULL;
  if (!w8_unpack_ta_weights(args->ctx, args->dims, args->weights, args->ending ? 1 : 0, &wb, &total_slab)) {
    return TC2_ERR_INVALID_ARG;
  }
  using TW = TriAttnSm90Layout;
  const uint64_t pair_raw_b = T * 128ULL * 2ULL;
  const uint64_t pair_b = align256(pair_raw_b);
  const uint64_t bias_ld = static_cast<uint64_t>((L + 7u) & ~7u);
  const uint64_t lse_ld = static_cast<uint64_t>((L + 3u) & ~3u);
  const uint64_t bias_b = 4ULL * l64 * bias_ld * 2ULL;
  const uint64_t lse_b = 4ULL * l64 * lse_ld * 4ULL;
  const int idx = args->ending ? 1 : 0;
  const uint64_t o_slice_need = o_buf_override ? tc2_mxfp8_elems_total_bytes(T * 128ULL) : pair_raw_b;
  if (!w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_o[idx], o_slice_need) ||
      !w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_lse[idx], lse_b)) {
    return TC2_ERR_INVALID_ARG;
  }
  W5Bump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0ULL};
  int* any_live_ws = sc.take<int>(256ULL);
  void* q_buf = sc.take<uint16_t>(pair_b / 2ULL);
  void* k_buf = sc.take<uint16_t>(pair_b / 2ULL);
  void* v_buf = sc.take<uint16_t>(pair_b / 2ULL);
  void* g_buf = sc.take<uint16_t>(pair_b / 2ULL);
  void* sbias_buf = sc.take<uint16_t>((bias_b + 1ULL) / 2ULL);
  if (!any_live_ws || !q_buf || !k_buf || !v_buf || !g_buf || !sbias_buf) return TC2_ERR_OOM;
  uint8_t* tb = static_cast<uint8_t*>(args->ctx->tape_base);
  void* o_buf = o_buf_override ? o_buf_override : static_cast<void*>(tb + args->tape->ta_o[idx].offset);
  float* lse_buf = reinterpret_cast<float*>(tb + args->tape->ta_lse[idx].offset);
  const W8LiveRange lr[] = {
      {args->z_in.ptr, pair_raw_b, false},
      {args->z_out.ptr, pair_raw_b, true},
      {args->ctx->weight_slab_base, total_slab, false},
      {seq_m, seq_m ? l64 : 0ULL, false},
      {args->keep_u8, args->keep_u8 ? keep_bytes : 0ULL, false},
      {args->keep_rate_ptr, args->keep_rate_ptr ? sizeof(float) : 0ULL, false},
      {sbias_buf, bias_b, true},
      {q_buf, pair_b, true}, {k_buf, pair_b, true}, {v_buf, pair_b, true}, {g_buf, pair_b, true},
      {o_buf, pair_raw_b, true},
      {lse_buf, lse_b, true},
      {any_live_ws, 256ULL * sizeof(int), true},
  };
  if (!w8_validate_live_ranges(lr, static_cast<int>(sizeof(lr) / sizeof(lr[0])))) {
    return TC2_ERR_INVALID_ARG;
  }
  const int rc = tc2_w8_ta_fwd(
      static_cast<int>(L), args->eps, args->ending ? 1 : 0, args->add_residual != 0u ? 1 : 0,
      /*save_mode=*/1, args->z_in.ptr, seq_m,
      wb + TW::kW4, wb + TW::kWb16,
      reinterpret_cast<const float*>(wb + TW::kGbF32),
      reinterpret_cast<const float*>(wb + TW::kBoF32),
      wb + TW::kWo,
      reinterpret_cast<const float*>(wb + TW::kGamma),
      reinterpret_cast<const float*>(wb + TW::kBeta),
      args->keep_u8, args->keep_rate_ptr,
      /*bias_in_opt=*/nullptr, /*bias_in_ld=*/0,
      /*bias_out_opt=*/nullptr, nullptr, nullptr, nullptr, 0.0f, 0,
      q_buf, k_buf, v_buf, g_buf, sbias_buf, o_buf, lse_buf,
      any_live_ws, args->z_out.ptr, args->ctx->stream);
  if (rc != 0) return w8_map_rc(rc);
  if (o_buf_override) {
    return tc2_trunk_mxfp8_pack_k32_soa(
        o_buf_override, tb + args->tape->ta_o[idx].offset, T * 128ULL, args->ctx->stream);
  }
  return TC2_OK;
}

Tc2Status tc2_w10_sm90a_triattn_f1_replay(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape ||
      args->ctx->arch_id != TC2_ARCH_SM90A || args->dims->C_z != 128u) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t L = args->dims->L;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t T = l64 * l64;
  if (!w8_pair_view_ok(args->z_in, T)) return TC2_ERR_INVALID_ARG;
  const uint8_t* seq_m = nullptr;
  if (!w8_extract_seq_mask(args->masks, L, &seq_m)) return TC2_ERR_INVALID_ARG;
  if (args->ctx->scratch_bytes > 0ULL &&
      (!args->ctx->scratch_ptr || !w8_is_aligned(args->ctx->scratch_ptr, TC2_CACHE_ALIGN) ||
       !w8_range_valid(args->ctx->scratch_ptr, args->ctx->scratch_bytes))) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* wb = nullptr;
  uint64_t total_slab = 0ULL;
  if (!w8_unpack_ta_weights(args->ctx, args->dims, args->weights, args->ending ? 1 : 0, &wb, &total_slab)) {
    return TC2_ERR_INVALID_ARG;
  }
  using TW = TriAttnSm90Layout;
  const uint64_t pair_raw_b = T * 128ULL * 2ULL;
  const uint64_t pair_b = align256(pair_raw_b);
  const uint64_t bias_ld = static_cast<uint64_t>((L + 7u) & ~7u);
  const uint64_t bias_b = 4ULL * l64 * bias_ld * 2ULL;
  const int idx = args->ending ? 1 : 0;
  if (!w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_qkvg[idx], 4ULL * pair_b) ||
      !w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_bias[idx], bias_b)) {
    return TC2_ERR_INVALID_ARG;
  }
  W5Bump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0ULL};
  int* any_live_ws = sc.take<int>(256ULL);
  if (!any_live_ws) return TC2_ERR_OOM;
  uint8_t* tb = static_cast<uint8_t*>(args->ctx->tape_base);
  uint8_t* qp = tb + args->tape->ta_qkvg[idx].offset;
  void* sbias_buf = tb + args->tape->ta_bias[idx].offset;
  const W8LiveRange lr[] = {
      {args->z_in.ptr, pair_raw_b, false},
      {args->ctx->weight_slab_base, total_slab, false},
      {seq_m, seq_m ? l64 : 0ULL, false},
      {qp, 4ULL * pair_b, true},
      {sbias_buf, bias_b, true},
      {any_live_ws, 256ULL * sizeof(int), true},
  };
  if (!w8_validate_live_ranges(lr, static_cast<int>(sizeof(lr) / sizeof(lr[0])))) {
    return TC2_ERR_INVALID_ARG;
  }
  const int rc = tc2_w10_sm90_ta_f1_only(
      static_cast<int>(L), args->eps, args->ending ? 1 : 0,
      args->z_in.ptr, seq_m, wb + TW::kW4, wb + TW::kWb16,
      reinterpret_cast<const float*>(wb + TW::kGamma),
      reinterpret_cast<const float*>(wb + TW::kBeta),
      qp, qp + pair_b, qp + 2ULL * pair_b, qp + 3ULL * pair_b, sbias_buf,
      any_live_ws, args->ctx->stream);
  return w8_map_rc(rc);
}

Tc2Status tc2_w8_sm90a_triattn_bwd_olse(
    const Tc2TriAttnBwdArgs* args, const Tc2ExecContext* olse_ctx, const Tc2BlockTapeDesc* olse_bt,
    void* o_stage_override) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape ||
      !olse_ctx || !olse_bt ||
      args->ctx->arch_id != TC2_ARCH_SM90A || args->dims->C_z != 128u ||
      (args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t L = args->dims->L;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t T = l64 * l64;
  if (!w8_pair_view_ok(args->z_in, T) || !w8_pair_view_ok(args->dz_out, T) ||
      !w8_pair_view_ok(args->dz_in, T)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = nullptr;
  if (!w8_extract_seq_mask(args->masks, L, &seq_m)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr &&
      (!w8_is_aligned(args->keep_rate_ptr, alignof(float)) || !w8_range_valid(args->keep_rate_ptr, sizeof(float)))) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t keep_bytes = l64 * 128ULL;
  if (args->keep_u8 && !w8_range_valid(args->keep_u8, keep_bytes)) return TC2_ERR_INVALID_ARG;
  if (args->ctx->scratch_bytes > 0ULL &&
      (!args->ctx->scratch_ptr || !w8_is_aligned(args->ctx->scratch_ptr, TC2_CACHE_ALIGN) ||
       !w8_range_valid(args->ctx->scratch_ptr, args->ctx->scratch_bytes))) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* wb = nullptr;
  uint64_t total_slab = 0ULL;
  if (!w8_unpack_ta_weights(args->ctx, args->dims, args->weights, args->ending ? 1 : 0, &wb, &total_slab)) {
    return TC2_ERR_INVALID_ARG;
  }
  using TW = TriAttnSm90Layout;
  const uint64_t pair_raw_b = T * 128ULL * 2ULL;
  const uint64_t pair_b = align256(pair_raw_b);
  const uint64_t bias_ld = static_cast<uint64_t>((L + 7u) & ~7u);
  const uint64_t lse_ld = static_cast<uint64_t>((L + 3u) & ~3u);
  const uint64_t bias_b = 4ULL * l64 * bias_ld * 2ULL;
  const uint64_t lse_b = 4ULL * l64 * lse_ld * 4ULL;
  const uint64_t dbias_b = 4ULL * l64 * bias_ld * 4ULL;
  const int idx = args->ending ? 1 : 0;
  const uint64_t o_slice_need = o_stage_override ? tc2_mxfp8_elems_total_bytes(T * 128ULL) : pair_raw_b;
  if (!w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_qkvg[idx], 4ULL * pair_b) ||
      !w8_sm90_ta_slice_ok(args->ctx, args->tape->ta_bias[idx], bias_b) ||
      !w8_sm90_ta_slice_ok(olse_ctx, olse_bt->ta_o[idx], o_slice_need) ||
      !w8_sm90_ta_slice_ok(olse_ctx, olse_bt->ta_lse[idx], lse_b)) {
    return TC2_ERR_INVALID_ARG;
  }
  W5Bump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0ULL};
  void* dO_ws = sc.take<uint16_t>(pair_b / 2ULL);
  void* dG_ws = sc.take<uint16_t>(pair_b / 2ULL);
  void* dq_ws = sc.take<uint16_t>(pair_b / 2ULL);
  void* dk_ws = sc.take<uint16_t>(pair_b / 2ULL);
  void* dv_ws = sc.take<uint16_t>(pair_b / 2ULL);
  float* delta_ws = sc.take<float>(lse_b / 4ULL);
  float* dbias_ws = sc.take<float>(dbias_b / 4ULL);
  if (!dO_ws || !dG_ws || !dq_ws || !dk_ws || !dv_ws || !delta_ws || !dbias_ws) return TC2_ERR_OOM;
  const uint8_t* tb = static_cast<const uint8_t*>(args->ctx->tape_base);
  const uint8_t* qp = tb + args->tape->ta_qkvg[idx].offset;
  const void* sbias_ptr = tb + args->tape->ta_bias[idx].offset;
  const uint8_t* otb = static_cast<const uint8_t*>(olse_ctx->tape_base);
  const void* o_ptr = o_stage_override ? o_stage_override : static_cast<const void*>(otb + olse_bt->ta_o[idx].offset);
  const float* lse_ptr = reinterpret_cast<const float*>(otb + olse_bt->ta_lse[idx].offset);
  const W8LiveRange lr[] = {
      {args->z_in.ptr, pair_raw_b, false},
      {args->dz_out.ptr, pair_raw_b, false},
      {args->dz_in.ptr, pair_raw_b, true},
      {args->ctx->weight_slab_base, total_slab, false},
      {seq_m, seq_m ? l64 : 0ULL, false},
      {args->keep_u8, args->keep_u8 ? keep_bytes : 0ULL, false},
      {args->keep_rate_ptr, args->keep_rate_ptr ? sizeof(float) : 0ULL, false},
      {qp, 4ULL * pair_b, false},
      {sbias_ptr, bias_b, false},
      {o_ptr, pair_raw_b, false},
      {lse_ptr, lse_b, false},
      {dO_ws, pair_b, true}, {dG_ws, pair_b, true},
      {dq_ws, pair_b, true}, {dk_ws, pair_b, true}, {dv_ws, pair_b, true},
      {delta_ws, lse_b, true}, {dbias_ws, dbias_b, true},
  };
  if (!w8_validate_live_ranges(lr, static_cast<int>(sizeof(lr) / sizeof(lr[0])))) {
    return TC2_ERR_INVALID_ARG;
  }
  if (o_stage_override) {
    const Tc2Status ust = tc2_trunk_mxfp8_unpack_k32_soa(
        otb + olse_bt->ta_o[idx].offset, o_stage_override, T * 128ULL, args->ctx->stream);
    if (ust != TC2_OK) return ust;
  }
  const int rc = tc2_w8_ta_bwd(
      static_cast<int>(L), args->eps, args->ending ? 1 : 0,
      args->add_residual != 0u ? 1 : 0, args->cotangent.add_dz != 0u ? 1 : 0,
      args->z_in.ptr, args->dz_out.ptr, seq_m,
      wb + TW::kW4,
      reinterpret_cast<const float*>(wb + TW::kWbF32),
      reinterpret_cast<const float*>(wb + TW::kGbF32),
      wb + TW::kWo,
      reinterpret_cast<const float*>(wb + TW::kGamma),
      args->keep_u8, args->keep_rate_ptr,
      qp, qp + pair_b, qp + 2ULL * pair_b, qp + 3ULL * pair_b,
      sbias_ptr, /*bias_in_ld=*/0,
      o_ptr, lse_ptr,
      dO_ws, dG_ws, dq_ws, dk_ws, dv_ws, delta_ws, dbias_ws,
      args->dz_in.ptr, args->ctx->stream);
  return w8_map_rc(rc);
}

Tc2Status tc2_w5_sm90a_trimul_fwd(const Tc2TriMulFwdArgs* args) {
  if (!args || !args->ctx || !args->dims) return TC2_ERR_INVALID_ARG;
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(args->ctx->device_ordinal), args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = args->dims->L;
  const int dir = args->outgoing ? 0 : 1;
  const uint64_t Ls = (static_cast<uint64_t>(L) + 7ULL) & ~7ULL;
  const uint64_t tri_b = static_cast<uint64_t>(L) * Ls * 128ULL * 2ULL;
  const bool c4_gp_ok =
      (args->save_for_bwd == 0u) ||
      (args->tape != nullptr && args->tape->tm_gs[dir].bytes >= tri_b &&
       args->tape->tm_ps[dir].bytes >= tri_b);
  if (w9b_sm90_c4_active_for(L) && c4_gp_ok) {
    return tc2_tm_c4_sm90::trimul_c4_fwd(args);
  }
  // W5-H100-TM v6 does NOT write xn to tm_ps: ALWAYS pair tm_v6_fwd with tm_v6_bwd!
  // Under cu13, tm_v6_b7_wres spills 56-80 B at 128 regs, so W4-2B wins for L <= 200
  // while tm_v6 wins cleanly for L >= 208 (208: 1.012x, 248: -4.3 ms, 256: 1.082x, 464: -215 ms).
  if (!v7_sm90_tm_legacy_enabled() && L >= 208u && L <= 512u && (L & 7u) == 0u) {
    return tc2_trunk_sm90a_tm_v6_fwd(args);
  }
  if (L >= 128u && L <= 256u && (L & 7u) == 0u) {
    return tc2::sm90a_k1k3b::tc2_sm90a_trimul_k1k3b_fwd(args);
  }
  return tc2_sm90a_trimul_persist_fwd(args);
}

Tc2Status tc2_w5_sm90a_trimul_bwd(const Tc2TriMulBwdArgs* args) {
  if (!args || !args->ctx || !args->dims) return TC2_ERR_INVALID_ARG;
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(args->ctx->device_ordinal), args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = args->dims->L;
  const int dir = args->outgoing ? 0 : 1;
  const uint64_t Ls = (static_cast<uint64_t>(L) + 7ULL) & ~7ULL;
  const uint64_t tri_b = static_cast<uint64_t>(L) * Ls * 128ULL * 2ULL;
  const bool c4_gp_ok =
      (args->tape != nullptr && args->tape->tm_gs[dir].bytes >= tri_b &&
       args->tape->tm_ps[dir].bytes >= tri_b);
  if (w9b_sm90_c4_active_for(L) && c4_gp_ok) {
    return tc2_tm_c4_sm90::trimul_c4_bwd(args);
  }
  if (!v7_sm90_tm_legacy_enabled() && L >= 208u && L <= 512u && (L & 7u) == 0u) {
    return tc2_trunk_sm90a_tm_v6_bwd(args);
  }
  if (L >= 128u && L <= 256u && (L & 7u) == 0u) {
    return tc2::sm90a_k1k3b::tc2_sm90a_trimul_k1k3b_bwd(args);
  }
  return tc2_sm90a_trimul_persist_bwd(args);
}

Tc2Status tc2_w5_sm90a_triattn_fwd(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims) return TC2_ERR_INVALID_ARG;
  if (args->tape && args->tape->ta_y_cols != 0u && args->tape->ta_y_cols != 512u) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(args->ctx->device_ordinal), args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = args->dims->L;
  if (L >= 128u && L <= 4096u && sm90_ta_w8_enabled() &&
      (L != 208u || sm90_ta_w8_208_enabled())) {
    const uint64_t bias_b = 4ULL * static_cast<uint64_t>(L) * ((L + 7u) & ~7u) * 2ULL;
    const uint64_t lse_b = 4ULL * static_cast<uint64_t>(L) * ((L + 3u) & ~3u) * 4ULL;
    const int idx = args->ending ? 1 : 0;
    const bool tape_ok = (args->save_for_bwd == 0u) ||
                         (args->tape != nullptr && args->tape->ta_bias[idx].bytes >= bias_b &&
                          args->tape->ta_lse[idx].bytes >= lse_b);
    if (tape_ok) return tc2_w8_sm90a_triattn_fwd(args);
  }
  if (L >= 64u && L <= 256u && (L & 7u) == 0u) {
    // Keep W3A-4 fwd at L=248 where W4-1A fwd regressed +0.43 ms.
    if (L == 248u) {
      return tc2::sm90a_short::tc2_sm90a_triattn_short_fwd(args);
    }
    return tc2::sm90a_onchip::tc2_sm90a_triattn_onchip_fwd(args);
  }
  return tc2_sm90a_triattn_dispatch_fwd(args);
}

Tc2Status tc2_w5_sm90a_triattn_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims) return TC2_ERR_INVALID_ARG;
  if (args->tape && args->tape->ta_y_cols != 0u && args->tape->ta_y_cols != 512u) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(args->ctx->device_ordinal), args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = args->dims->L;
  if (L >= 128u && L <= 4096u && sm90_ta_w8_enabled() &&
      (L != 208u || sm90_ta_w8_208_enabled())) {
    const uint64_t bias_b = 4ULL * static_cast<uint64_t>(L) * ((L + 7u) & ~7u) * 2ULL;
    const uint64_t lse_b = 4ULL * static_cast<uint64_t>(L) * ((L + 3u) & ~3u) * 4ULL;
    const int idx = args->ending ? 1 : 0;
    if (args->tape != nullptr && args->tape->ta_bias[idx].bytes >= bias_b &&
        args->tape->ta_lse[idx].bytes >= lse_b) {
      return tc2_w8_sm90a_triattn_bwd(args);
    }
  }
  if (L >= 64u && L <= 256u && (L & 7u) == 0u) {
    return tc2::sm90a_onchip::tc2_sm90a_triattn_onchip_bwd(args);
  }
  return tc2_sm90a_triattn_dispatch_bwd(args);
}
#else
Tc2Status tc2_w5_sm120a_trimul_fwd(const Tc2TriMulFwdArgs* args) {
  if (!args || !args->ctx || !args->dims) return TC2_ERR_INVALID_ARG;
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const Tc2Status ws = ensure_w4_warmed_once(dev, args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const Tc2Status bs = ensure_w4_blas_warmed_once(
      dev, args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes, args->ctx->stream);
  if (bs != TC2_OK) return bs;
  return tc2_sm120a_trimul_k1k3b_fwd(args);
}

Tc2Status tc2_w5_sm120a_trimul_bwd(const Tc2TriMulBwdArgs* args) {
  if (!args || !args->ctx || !args->dims) return TC2_ERR_INVALID_ARG;
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const Tc2Status ws = ensure_w4_warmed_once(dev, args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const Tc2Status bs = ensure_w4_blas_warmed_once(
      dev, args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes, args->ctx->stream);
  if (bs != TC2_OK) return bs;
  return tc2_sm120a_trimul_k1k3b_bwd(args);
}

inline bool ta_v6_ebnt_eligible(uint32_t L, bool cols_512, bool db_atomic_ok) noexcept {
  return cols_512 && L >= 64u && L <= 1920u && db_atomic_ok;
}

Tc2Status tc2_w5_sm120a_triattn_fwd(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims) return TC2_ERR_INVALID_ARG;
  if (args->tape && args->tape->ta_y_cols != 0u && args->tape->ta_y_cols != 512u) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(args->ctx->device_ordinal), args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = args->dims->L;
  constexpr bool cols_512 = true;
  // ta_v6 backward always uses FP32 atomic dB; gate both fwd and bwd on db_atomic != 0.
  const bool db_atomic_ok = (!args->tape || args->tape->db_atomic != 0u);
  // OpenFold3 end_bias_no_transpose (0x11) is ONLY implemented by ta_v6; bypass both
  // onchip (L <= 256) and opt_dispatch, and reject ineligible geometry/tape explicitly.
  const bool ebnt = (args->ending != 0u) && ((args->reserved & 0x11u) == 0x11u);
  if (ebnt) {
    const bool ebnt_db_ok = (!args->save_for_bwd || (args->tape != nullptr && args->tape->db_atomic != 0u));
    if (!ta_v6_ebnt_eligible(L, cols_512, ebnt_db_ok)) {
      return TC2_ERR_INVALID_ARG;
    }
    return tc2_trunk_sm120a_ta_v6_fwd(args);
  }
  if (cols_512 && L >= 64u && L <= 1920u) {
    if (db_atomic_ok && !v7_bw_ta_legacy_enabled() &&
        (L > 256u || v7_bw_ta_v6_small_enabled())) {
      return tc2_trunk_sm120a_ta_v6_fwd(args);
    }
    if (L <= 256u) {
      return tc2_sm120a_triattn_onchip_fwd(args);
    }
  }
  return tc2_sm120a_triattn_opt_dispatch_fwd(args);
}

Tc2Status tc2_w5_sm120a_triattn_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims) return TC2_ERR_INVALID_ARG;
  if (args->tape && args->tape->ta_y_cols != 0u && args->tape->ta_y_cols != 512u) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(args->ctx->device_ordinal), args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = args->dims->L;
  constexpr bool cols_512 = true;
  const bool db_atomic_ok = (args->tape != nullptr && args->tape->db_atomic != 0u);
  const bool ebnt = (args->ending != 0u) && ((args->reserved[0] & 0x11u) == 0x11u);
  if (ebnt) {
    if (!ta_v6_ebnt_eligible(L, cols_512, db_atomic_ok)) {
      return TC2_ERR_INVALID_ARG;
    }
    return tc2_trunk_sm120a_ta_v6_bwd(args);
  }
  if (cols_512 && L >= 64u && L <= 1920u) {
    if (db_atomic_ok && !v7_bw_ta_legacy_enabled() &&
        (L > 256u || v7_bw_ta_v6_small_enabled())) {
      return tc2_trunk_sm120a_ta_v6_bwd(args);
    }
    if (L <= 256u) {
      return tc2_sm120a_triattn_onchip_bwd(args);
    }
  }
  return tc2_sm120a_triattn_opt_dispatch_bwd(args);
}

Tc2Status tc2_v7_sm80_triattn_fwd(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims) return TC2_ERR_INVALID_ARG;
  if (args->tape && args->tape->ta_y_cols != 0u && args->tape->ta_y_cols != 512u) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(args->ctx->device_ordinal), args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = args->dims->L;
  constexpr bool cols_512 = true;
  const bool db_atomic_ok = (!args->tape || args->tape->db_atomic != 0u);
  if (db_atomic_ok && !v7_bw_ta_legacy_enabled() && cols_512 && L >= 64u && L <= 1920u &&
      (L > 256u || v7_bw_ta_v6_small_enabled())) {
    return tc2_trunk_sm120a_ta_v6_fwd(args);
  }
  if (cols_512 && L >= 64u && L <= 256u) {
    return tc2_sm120a_triattn_onchip_fwd(args);
  }
  return tc2_sm120a_triattn_opt_dispatch_fwd(args);
}

Tc2Status tc2_v7_sm80_triattn_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims) return TC2_ERR_INVALID_ARG;
  if (args->tape && args->tape->ta_y_cols != 0u && args->tape->ta_y_cols != 512u) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2Status ws = ensure_w4_warmed_once(static_cast<int>(args->ctx->device_ordinal), args->ctx->stream);
  if (ws != TC2_OK) return ws;
  const uint32_t L = args->dims->L;
  constexpr bool cols_512 = true;
  const bool db_atomic_ok = (args->tape != nullptr && args->tape->db_atomic != 0u);
  if (db_atomic_ok && !v7_bw_ta_legacy_enabled() && cols_512 && L >= 64u && L <= 1920u &&
      (L > 256u || v7_bw_ta_v6_small_enabled())) {
    return tc2_trunk_sm120a_ta_v6_bwd(args);
  }
  if (cols_512 && L >= 64u && L <= 256u) {
    return tc2_sm120a_triattn_onchip_bwd(args);
  }
  return tc2_sm120a_triattn_opt_dispatch_bwd(args);
}
#endif

Tc2Status tc2_w5_warmup_arch_device(int dev, Tc2StreamHandle stream) noexcept {
  return ensure_w4_warmed_once(dev, stream);
}

Tc2Status tc2_w6_warmup_fp8_device(int dev) noexcept {
  return ensure_fp8_warmed_once(dev, nullptr);
}

#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
Tc2Status tc2_w5_warmup_blas_device(
    void* cublas_ws, uint64_t bytes, Tc2StreamHandle stream) noexcept {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  return ensure_w4_blas_warmed_once(dev, cublas_ws, bytes, stream);
}
#endif
#endif

}  // namespace tc2::trunk

extern "C" {

TC2_EXPORT Tc2Status tc2_trunk_fork_dag_prealloc(int dev, Tc2StreamHandle stream) {
#if defined(TC2_HAS_CUDA)
  if (stream != nullptr && tc2::trunk::stream_capturing(stream)) {
    return TC2_ERR_CAPTURE_UNSAFE;
  }
  int orig_dev = 0;
  if (cudaGetDevice(&orig_dev) != cudaSuccess) return TC2_ERR_CUDA;
  if (dev != orig_dev && cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
  Tc2Status out_st = tc2::trunk::ensure_w4_warmed_once(dev, stream);
  if (out_st == TC2_OK) {
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
    if (stream != nullptr) {
      tc2::trunk::ensure_w8_qtail_stream_registered(dev, stream);
    }
#endif
    if (!tc2::trunk::fork_pool::prewarm(dev, tc2::trunk::fork_pool::kMinStandby)) {
      out_st = TC2_ERR_CUDA;
    }
  }
  const cudaError_t rest = (dev != orig_dev) ? cudaSetDevice(orig_dev) : cudaSuccess;
  if (out_st != TC2_OK) return out_st;
  return (rest == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
#else
  (void)dev;
  (void)stream;
  return TC2_OK;
#endif
}

TC2_EXPORT Tc2Status tc2_trunk_get_arch_ops(uint32_t arch_id, const Tc2ArchOps** out_ops) {
  if (!out_ops) return TC2_ERR_INVALID_ARG;
  switch (arch_id) {
    case TC2_ARCH_SM120A:
      *out_ops = tc2::trunk::tc2_get_arch_ops_sm120a();
      return TC2_OK;
    case TC2_ARCH_SM90A:
      *out_ops = tc2::trunk::tc2_get_arch_ops_sm90a();
      return TC2_OK;
    case TC2_ARCH_SM80:
    case TC2_ARCH_SM86:
    case TC2_ARCH_SM89:
      *out_ops = tc2::trunk::tc2_get_arch_ops_sm80(arch_id);
      return TC2_OK;
    default:
      *out_ops = nullptr;
      return TC2_ERR_UNSUPPORTED_ARCH;
  }
}

#if defined(TC2_HAS_CUDA)
// W16-3 internal C-ABI bridges for aux_evo_engine.cpp (clipped by tc2_trunk.ver local:*).
Tc2Status tc2_w16_extra_ta_fwd_olse(const Tc2TriAttnFwdArgs* args) {
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  return tc2::trunk::tc2_w8_sm90a_triattn_fwd_olse(args);
#else
  return tc2_w10c_sm120a_ta_v6_fwd_olse(args);
#endif
}

Tc2Status tc2_w16_extra_ta_f1_replay(
    const Tc2TriAttnFwdArgs* args, const Tc2ExecContext* olse_ctx, const Tc2BlockTapeDesc* olse_bt) {
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  (void)olse_ctx;
  (void)olse_bt;
  return tc2::trunk::tc2_w10_sm90a_triattn_f1_replay(args);
#else
  return tc2_w10c_sm120a_ta_v6_f1_replay(args, olse_ctx, olse_bt);
#endif
}

Tc2Status tc2_w16_extra_ta_bwd_olse(
    const Tc2TriAttnBwdArgs* args, const Tc2ExecContext* olse_ctx, const Tc2BlockTapeDesc* olse_bt) {
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
  return tc2::trunk::tc2_w8_sm90a_triattn_bwd_olse(args, olse_ctx, olse_bt);
#else
  return tc2_w10c_sm120a_ta_v6_bwd_olse(args, olse_ctx, olse_bt);
#endif
}

#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
Tc2Status tc2_w16_sm120_extra_tm_s1_bwd_try(
    const Tc2ArchOps* ops, const Tc2ExecContext* sa_ctx, const Tc2Dims* dims,
    const Tc2MaskViews* masks, const Tc2BlockWeightOffsets* bw, const Tc2BlockTapeDesc* bt,
    float eps_tm_in, float eps_tm_out,
    const void* z0, const void* z1, const void* dz2, void* dz1, void* dz0,
    const uint8_t* keep0, const uint8_t* keep1, const float* pair_kr) {
  if (!ops || !sa_ctx || !dims || !masks || !bw || !bt) return TC2_ERR_INVALID_ARG;
  if (!tc2::trunk::sm120_can_use_seam1_bwd(ops, *sa_ctx, *bt, dims->L, keep0, /*blk_fp8_tm=*/false)) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  tc2::trunk::Tc2TrunkRunParams rp{};
  rp.eps_tm_in = eps_tm_in;
  rp.eps_tm_out = eps_tm_out;
  Tc2CotangentSpec cspec{};
  cspec.add_dz = 0;
  cspec.alias_proven_safe = 0;
  cspec.preserve_fp32_res_round = 1;
  cspec.has_dz = 1;
  return tc2::trunk::sm120_run_tm_pair_s1_bwd(
      *sa_ctx, *dims, *masks, *bw, *bt, rp, z0, z1, dz2, dz1, dz0, keep0, keep1, pair_kr, cspec);
}
#endif
#endif  // TC2_HAS_CUDA

}  // extern "C"
