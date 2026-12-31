/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Native Apple Silicon Metal whole-stack N-block Pairformer / Pair-Only /
 * ESMFold2 engine (`afm_metal_pairformer_stack_v1`).
 *
 * - Stage-aliased persistent workspace planner computes exact 256-byte-aligned
 *   maximum scratch across mutually exclusive sublayer stages (Stages A..E)
 *   rather than summing them.
 * - Encodes every sublayer across all blocks and recycle passes directly onto
 *   the single caller-borrowed id<MTLComputeCommandEncoder> with zero commits,
 *   zero endEncoding, zero waitUntilCompleted, and zero Python/PyTorch hops.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../afm_metal_pairformer_v1.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace {

constexpr uint64_t kWorkspaceAlign = 256u;

static inline void maybe_concurrent_barrier(id<MTLComputeCommandEncoder> enc) {
  if (enc != nil && [enc dispatchType] == MTLDispatchTypeConcurrent) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
}

static inline void maybe_concurrent_barrier_void(void *enc) {
  maybe_concurrent_barrier((__bridge id<MTLComputeCommandEncoder>)enc);
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out) {
  if (a == 0u || b == 0u) {
    out = 0u;
    return true;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) {
    return false;
  }
  out = a * b;
  return true;
}

bool checked_mul3_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t &out) {
  uint64_t ab = 0u;
  return checked_mul_u64(a, b, ab) && checked_mul_u64(ab, c, out);
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t &out) {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    return false;
  }
  out = a + b;
  return true;
}

bool checked_align_up_256(uint64_t n, uint64_t &out) {
  const uint64_t rem = n & (kWorkspaceAlign - 1u);
  if (rem == 0u) {
    out = n;
    return true;
  }
  return checked_add_u64(n, kWorkspaceAlign - rem, out);
}

uint64_t pf_dtype_elem_bytes(uint32_t dtype) {
  switch (dtype) {
    case AFM_METAL_DTYPE_FP32: return 4u;
    case AFM_METAL_DTYPE_FP16: return 2u;
    case AFM_METAL_DTYPE_BF16: return 2u;
    default: return 0u;
  }
}

AfmMetalSpanV1 span_empty() {
  return AfmMetalSpanV1{nullptr, 0u, 0u};
}

AfmMetalSpanV1 span_slice(const AfmMetalSpanV1 &arena, uint64_t rel_off, uint64_t bytes) {
  return AfmMetalSpanV1{arena.buffer, arena.offset + rel_off, bytes};
}

bool span_covers(const AfmMetalSpanV1 &s, uint64_t need_bytes, uint64_t align_bytes) {
  if (s.buffer == nullptr) return false;
  if (align_bytes > 1u && (s.offset % align_bytes) != 0u) return false;
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)s.buffer;
  const uint64_t buf_len = static_cast<uint64_t>(buf.length);
  if (s.offset > buf_len || s.bytes > buf_len - s.offset) return false;
  return s.bytes >= need_bytes;
}

bool spans_overlap(const AfmMetalSpanV1 &a, const AfmMetalSpanV1 &b) {
  if (a.buffer == nullptr || b.buffer == nullptr || a.buffer != b.buffer ||
      a.bytes == 0u || b.bytes == 0u) {
    return false;
  }
  if (a.offset < b.offset) {
    return a.bytes > (b.offset - a.offset);
  }
  if (b.offset < a.offset) {
    return b.bytes > (a.offset - b.offset);
  }
  return true;
}

bool bump_alloc(uint64_t &cursor, uint64_t bytes, uint64_t &off_out, uint64_t &len_out) {
  uint64_t aln = 0u;
  uint64_t next = 0u;
  if (!checked_align_up_256(bytes, aln) || !checked_add_u64(cursor, aln, next)) {
    return false;
  }
  off_out = cursor;
  len_out = bytes;
  cursor = next;
  return true;
}

struct StageBLayout {
  uint64_t z_ln_off = 0u, z_ln_bytes = 0u;
  uint64_t q_off = 0u, q_bytes = 0u;
  uint64_t k_off = 0u, k_bytes = 0u;
  uint64_t v_off = 0u, v_bytes = 0u;
  uint64_t g_off = 0u, g_bytes = 0u;
  uint64_t bias_off = 0u, bias_bytes = 0u;
  uint64_t out_off = 0u, out_bytes = 0u;
  uint64_t total_bytes = 0u;
};

struct StageDLayout {
  uint64_t s_ln_off = 0u, s_ln_bytes = 0u;
  uint64_t z_ln_off = 0u, z_ln_bytes = 0u;
  uint64_t q_off = 0u, q_bytes = 0u;
  uint64_t k_off = 0u, k_bytes = 0u;
  uint64_t v_off = 0u, v_bytes = 0u;
  uint64_t g_off = 0u, g_bytes = 0u;
  uint64_t o_off = 0u, o_bytes = 0u;
  uint64_t bias_off = 0u, bias_bytes = 0u;
  uint64_t total_bytes = 0u;
};

struct PairformerPlan {
  uint64_t eb = 0u;
  uint32_t M_pair = 0u;
  uint32_t M_single = 0u;
  uint32_t HD_ta = 0u;
  uint32_t HD_s = 0u;
  bool has_single = false;
  bool has_pair_mask = false;
  bool has_seq_mask = false;
  bool pair_is_relu = false;
  bool single_is_relu = false;
  bool end_bias_no_transpose = false;
  bool single_needs_z_ln = false;
  uint64_t stage_a_bytes = 0u;
  StageBLayout stage_b{};
  uint64_t stage_c_bytes = 0u;
  StageDLayout stage_d{};
  uint64_t stage_e_bytes = 0u;
  uint64_t total_workspace_bytes = 0u;
};

bool plan_transition(const AfmMetalPairformerStackDescV1 &desc,
                     uint32_t rows, uint32_t channels, uint32_t hidden,
                     bool is_relu, uint32_t biased_blocks, uint64_t &bytes) {
  if (is_relu) {
    AfmMetalPairReluDescV1 pr{};
    pr.struct_bytes = sizeof(pr);
    pr.version = AFM_METAL_VERSION;
    pr.dtype = desc.dtype;
    pr.flags = AFM_METAL_PRELU_FLAG_HAS_LN | AFM_METAL_PRELU_FLAG_HAS_RESIDUAL;
    pr.M = rows;
    pr.C = channels;
    pr.H = hidden;
    const uint64_t b = afm_metal_pair_relu_scratch_bytes_v1(&pr);
    return b != 0u && checked_align_up_256(b, bytes);
  }

  // A valid legacy SwiGLU can use zero scratch. Validate the shape separately.
  if (channels > AFM_METAL_PSWIGLU_MAX_C || hidden > AFM_METAL_PSWIGLU_MAX_H) {
    return false;
  }
  AfmMetalPairSwigluDescV1 ps{};
  ps.struct_bytes = sizeof(ps);
  ps.version = AFM_METAL_VERSION;
  ps.dtype = desc.dtype;
  ps.flags = AFM_METAL_PSWIGLU_FLAG_HAS_LN | AFM_METAL_PSWIGLU_FLAG_HAS_RESIDUAL;
  ps.M = rows;
  ps.C = channels;
  ps.H = hidden;

  // A down bias can switch kernels in either direction. Size for both paths
  // if blocks differ or this is a shape-only query without weight spans.
  uint64_t peak = 0u;
  if (desc.blocks == nullptr || biased_blocks < desc.n_blocks) {
    peak = afm_metal_pair_swiglu_scratch_bytes_v1(&ps);
  }
  if (desc.blocks == nullptr || biased_blocks != 0u) {
    ps.flags |= AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN;
    peak = std::max(peak, afm_metal_pair_swiglu_scratch_bytes_v1(&ps));
  }
  return checked_align_up_256(peak, bytes);
}

bool build_plan(const AfmMetalPairformerStackDescV1 *desc, PairformerPlan &plan) {
  plan = PairformerPlan{};
  if (desc == nullptr ||
      desc->abi_version != AFM_METAL_ABI_VERSION ||
      desc->struct_size != sizeof(AfmMetalPairformerStackDescV1) ||
      (desc->flags & ~AFM_METAL_PF_FLAG_VALID_MASK) != 0u) {
    return false;
  }
  const uint64_t eb = pf_dtype_elem_bytes(desc->dtype);
  if (eb == 0u ||
      desc->B == 0u || desc->L == 0u || desc->C_z == 0u || desc->C_m == 0u ||
      (desc->H_ta == 0u) != (desc->D_ta == 0u) ||
      desc->H_ta > 32u || desc->D_ta > 64u ||
      desc->H_z_ff == 0u ||
      desc->n_blocks == 0u || desc->n_passes == 0u) {
    return false;
  }

  const bool has_single = (desc->flags & AFM_METAL_PF_FLAG_HAS_SINGLE) != 0u;
  const bool has_pair_mask = (desc->flags & AFM_METAL_PF_FLAG_HAS_PAIR_MASK) != 0u;
  const bool has_seq_mask = (desc->flags & AFM_METAL_PF_FLAG_HAS_SEQ_MASK) != 0u;
  const bool pair_is_relu = (desc->flags & AFM_METAL_PF_FLAG_TRANS_IS_RELU) != 0u;
  const bool single_is_relu = (desc->flags & AFM_METAL_PF_FLAG_SINGLE_IS_RELU) != 0u;
  const bool end_bias_no_transpose = (desc->flags & AFM_METAL_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE) != 0u;

  if (has_single) {
    if (desc->C_s == 0u ||
        desc->H_s == 0u || desc->H_s > 32u ||
        desc->D_s == 0u || desc->D_s > 128u ||
        desc->H_s_ff == 0u) {
      return false;
    }
  }

  const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  uint64_t ll = 0u, m_pair = 0u, m_single = 0u, hd_ta = 0u, hd_s = 0u;
  if (!checked_mul_u64(desc->L, desc->L, ll) ||
      !checked_mul_u64(desc->B, ll, m_pair) ||
      !checked_mul_u64(desc->B, desc->L, m_single) ||
      !checked_mul_u64(desc->H_ta, desc->D_ta, hd_ta) ||
      m_pair == 0u || m_pair > max_i32 || m_single == 0u || m_single > max_i32 ||
      desc->C_z > max_i32 || desc->C_m > max_i32 || desc->H_z_ff > max_i32 ||
      hd_ta > max_i32) {
    return false;
  }
  if (has_single) {
    if (!checked_mul_u64(desc->H_s, desc->D_s, hd_s) ||
        desc->C_s > max_i32 || desc->H_s_ff > max_i32 || hd_s > max_i32) {
      return false;
    }
  }

  plan.eb = eb;
  plan.M_pair = static_cast<uint32_t>(m_pair);
  plan.M_single = static_cast<uint32_t>(m_single);
  plan.HD_ta = static_cast<uint32_t>(hd_ta);
  plan.HD_s = static_cast<uint32_t>(hd_s);
  plan.has_single = has_single;
  plan.has_pair_mask = has_pair_mask;
  plan.has_seq_mask = has_seq_mask;
  plan.pair_is_relu = pair_is_relu;
  plan.single_is_relu = single_is_relu;
  plan.end_bias_no_transpose = end_bias_no_transpose;

  uint32_t pair_biased_blocks = 0u;
  uint32_t single_biased_blocks = 0u;
  bool any_single_z_ln = (desc->blocks == nullptr) && has_single;
  if (desc->blocks != nullptr) {
    for (uint32_t i = 0u; i < desc->n_blocks; ++i) {
      const AfmMetalPairformerBlockV1 &blk = desc->blocks[i];
      if (!pair_is_relu && blk.pair_trans.b_down_or_2.buffer != nullptr) {
        ++pair_biased_blocks;
      }
      if (has_single) {
        if (!single_is_relu && blk.single_trans.b_down_or_2.buffer != nullptr) {
          ++single_biased_blocks;
        }
        if (blk.single_apb.z_ln_g.buffer != nullptr) {
          any_single_z_ln = true;
        }
      }
    }
  }
  plan.single_needs_z_ln = any_single_z_ln;

  /* Stage A: TriMul Out / In (identical shapes & scratch). */
  {
    AfmMetalTriMulFullDescV1 tm{};
    tm.struct_bytes = sizeof(tm);
    tm.version = AFM_METAL_VERSION;
    tm.dtype = desc->dtype;
    tm.flags = AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN |
               AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN |
               AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL |
               (has_pair_mask ? AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK : 0u);
    tm.B = desc->B;
    tm.L = desc->L;
    tm.C = desc->C_z;
    tm.Cm = desc->C_m;
    tm.c_chunk = 0u;
    const uint64_t tm_bytes = afm_metal_trimul_full_scratch_bytes_v1(&tm);
    if (tm_bytes == 0u || !checked_align_up_256(tm_bytes, plan.stage_a_bytes)) {
      return false;
    }
  }

  /* Stage B: TriAttn Start / End (reused across both). */
  if (plan.HD_ta != 0u) {
    uint64_t z_ln_b = 0u, qkv_b = 0u, bias_b = 0u;
    if (!checked_mul3_u64(m_pair, desc->C_z, eb, z_ln_b) ||
        !checked_mul3_u64(m_pair, hd_ta, eb, qkv_b) ||
        !checked_mul3_u64(m_pair, desc->H_ta, eb, bias_b)) {
      return false;
    }
    uint64_t cur = 0u;
    if (!bump_alloc(cur, z_ln_b, plan.stage_b.z_ln_off, plan.stage_b.z_ln_bytes) ||
        !bump_alloc(cur, qkv_b, plan.stage_b.q_off, plan.stage_b.q_bytes) ||
        !bump_alloc(cur, qkv_b, plan.stage_b.k_off, plan.stage_b.k_bytes) ||
        !bump_alloc(cur, qkv_b, plan.stage_b.v_off, plan.stage_b.v_bytes) ||
        !bump_alloc(cur, qkv_b, plan.stage_b.g_off, plan.stage_b.g_bytes) ||
        !bump_alloc(cur, bias_b, plan.stage_b.bias_off, plan.stage_b.bias_bytes) ||
        !bump_alloc(cur, qkv_b, plan.stage_b.out_off, plan.stage_b.out_bytes)) {
      return false;
    }
    plan.stage_b.total_bytes = cur;
  }

  /* Stage C: Pair Transition (ReLU or SwiGLU). */
  if (!plan_transition(*desc, plan.M_pair, desc->C_z, desc->H_z_ff,
                       pair_is_relu, pair_biased_blocks, plan.stage_c_bytes)) {
    return false;
  }

  /* Stage D & Stage E: Single APB & Single Transition (only when HAS_SINGLE). */
  if (has_single) {
    uint64_t s_ln_b = 0u, z_ln_b = 0u, qkv_s_b = 0u, bias_s_b = 0u;
    if (!checked_mul3_u64(m_single, desc->C_s, eb, s_ln_b) ||
        !checked_mul3_u64(m_pair, desc->C_z, eb, z_ln_b) ||
        !checked_mul3_u64(m_single, hd_s, eb, qkv_s_b) ||
        !checked_mul3_u64(m_pair, desc->H_s, eb, bias_s_b)) {
      return false;
    }
    uint64_t cur = 0u;
    if (!bump_alloc(cur, s_ln_b, plan.stage_d.s_ln_off, plan.stage_d.s_ln_bytes)) {
      return false;
    }
    if (any_single_z_ln) {
      if (!bump_alloc(cur, z_ln_b, plan.stage_d.z_ln_off, plan.stage_d.z_ln_bytes)) {
        return false;
      }
    }
    if (!bump_alloc(cur, qkv_s_b, plan.stage_d.q_off, plan.stage_d.q_bytes) ||
        !bump_alloc(cur, qkv_s_b, plan.stage_d.k_off, plan.stage_d.k_bytes) ||
        !bump_alloc(cur, qkv_s_b, plan.stage_d.v_off, plan.stage_d.v_bytes) ||
        !bump_alloc(cur, qkv_s_b, plan.stage_d.g_off, plan.stage_d.g_bytes) ||
        !bump_alloc(cur, qkv_s_b, plan.stage_d.o_off, plan.stage_d.o_bytes) ||
        !bump_alloc(cur, bias_s_b, plan.stage_d.bias_off, plan.stage_d.bias_bytes)) {
      return false;
    }
    plan.stage_d.total_bytes = cur;

    if (!plan_transition(*desc, plan.M_single, desc->C_s, desc->H_s_ff,
                         single_is_relu, single_biased_blocks, plan.stage_e_bytes)) {
      return false;
    }
  }

  uint64_t peak = std::max(plan.stage_a_bytes, plan.stage_b.total_bytes);
  peak = std::max(peak, plan.stage_c_bytes);
  peak = std::max(peak, plan.stage_d.total_bytes);
  peak = std::max(peak, plan.stage_e_bytes);
  if (!checked_align_up_256(peak, plan.total_workspace_bytes)) {
    return false;
  }
  return true;
}

AfmMetalStatusV1 encode_ln(
    void *enc,
    uint32_t dtype,
    uint32_t M,
    uint32_t C,
    float eps,
    const AfmMetalSpanV1 &x,
    const AfmMetalSpanV1 &gamma,
    const AfmMetalSpanV1 &beta,
    const AfmMetalSpanV1 &out) {
  if (gamma.buffer == nullptr) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_beta = (beta.buffer != nullptr);
  AfmMetalLayerNormDescV1 d{};
  d.abi_version = AFM_METAL_ABI_VERSION;
  d.struct_size = sizeof(d);
  d.M = M;
  d.C = C;
  d.dtype = dtype;
  d.flags = has_beta ? AFM_METAL_LN_FLAG_HAS_BIAS : 0u;
  d.eps = eps;
  d.reserved = 0u;
  d.x = x;
  d.gamma = gamma;
  d.beta = has_beta ? beta : span_empty();
  d.out = out;
  const AfmMetalStatusV1 st = afm_metal_layernorm_v1(enc, &d);
  if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
  return st;
}

AfmMetalStatusV1 encode_gemm(
    void *enc,
    uint32_t dtype,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float eps,
    const AfmMetalSpanV1 &x,
    const AfmMetalSpanV1 &w,
    const AfmMetalSpanV1 &bias,
    const AfmMetalSpanV1 &residual,
    const AfmMetalSpanV1 &out) {
  const bool has_bias = (bias.buffer != nullptr);
  const bool has_res = (residual.buffer != nullptr);
  AfmMetalGemmDescV1 d{};
  d.struct_bytes = sizeof(d);
  d.version = AFM_METAL_VERSION;
  d.dtype = dtype;
  d.flags = (has_bias ? AFM_METAL_GEMM_FLAG_HAS_BIAS : 0u) |
            (has_res ? AFM_METAL_GEMM_FLAG_HAS_RESIDUAL : 0u);
  d.M = M;
  d.N = N;
  d.K = K;
  d.eps = eps;
  d.alpha = 1.0f;
  d.reserved = 0u;
  d.x = x;
  d.w = w;
  d.bias = has_bias ? bias : span_empty();
  d.residual = has_res ? residual : span_empty();
  d.gate = span_empty();
  d.ln_gamma = span_empty();
  d.ln_beta = span_empty();
  d.out = out;
  d.scratch = span_empty();
  const AfmMetalStatusV1 st = afm_metal_gemm_v1(enc, &d);
  if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
  return st;
}

AfmMetalStatusV1 encode_trimul(
    void *enc,
    const AfmMetalPairformerStackDescV1 *desc,
    const PairformerPlan &plan,
    const AfmMetalTriMulWeightsV1 &w,
    bool is_incoming,
    float eff_eps,
    const AfmMetalSpanV1 &arena) {
  /* HAS_IN_LN is required so afm_trimul_sanitize_ln stages x_norm into scratch,
   * making in-place residual update (out == residual == z_inout) race-free. */
  if (w.ln_in_g.buffer == nullptr) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (w.ln_out_b.buffer != nullptr && w.ln_out_g.buffer == nullptr) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_in_ln_b = (w.ln_in_b.buffer != nullptr);
  const bool has_out_ln = (w.ln_out_g.buffer != nullptr);
  const bool has_out_ln_b = has_out_ln && (w.ln_out_b.buffer != nullptr);

  AfmMetalTriMulFullDescV1 tm{};
  tm.struct_bytes = sizeof(tm);
  tm.version = AFM_METAL_VERSION;
  tm.dtype = desc->dtype;
  tm.flags = (is_incoming ? AFM_METAL_TRIMUL_FULL_FLAG_INCOMING : 0u) |
             (plan.has_pair_mask ? AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK : 0u) |
             AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN |
             (has_in_ln_b ? AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN_BIAS : 0u) |
             (has_out_ln ? AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN : 0u) |
             (has_out_ln_b ? AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN_BIAS : 0u) |
             AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL;
  tm.B = desc->B;
  tm.L = desc->L;
  tm.C = desc->C_z;
  tm.Cm = desc->C_m;
  tm.c_chunk = 0u;
  tm.eps_in = eff_eps;
  tm.eps_out = eff_eps;
  tm.reserved = 0u;
  tm.z = desc->z_inout;
  tm.mask = plan.has_pair_mask ? desc->pair_mask : span_empty();
  tm.ln_in_g = w.ln_in_g;
  tm.ln_in_b = has_in_ln_b ? w.ln_in_b : span_empty();
  tm.w_a = w.w_a;
  tm.w_ga = w.w_ga;
  tm.w_b = w.w_b;
  tm.w_gb = w.w_gb;
  tm.ln_out_g = has_out_ln ? w.ln_out_g : span_empty();
  tm.ln_out_b = has_out_ln_b ? w.ln_out_b : span_empty();
  tm.w_out = w.w_out;
  tm.w_g = w.w_g;
  tm.residual = desc->z_inout;
  tm.out = desc->z_inout;
  tm.scratch = span_slice(arena, 0u, plan.stage_a_bytes);
  const AfmMetalStatusV1 st = afm_metal_trimul_full_v1(enc, &tm);
  if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
  return st;
}

AfmMetalStatusV1 encode_triattn(
    void *enc,
    const AfmMetalPairformerStackDescV1 *desc,
    const PairformerPlan &plan,
    const AfmMetalTriAttnWeightsV1 &w,
    bool is_ending,
    float eff_eps,
    const AfmMetalSpanV1 &arena) {
  const StageBLayout &sb = plan.stage_b;
  const AfmMetalSpanV1 z_ln = span_slice(arena, sb.z_ln_off, sb.z_ln_bytes);
  const AfmMetalSpanV1 q = span_slice(arena, sb.q_off, sb.q_bytes);
  const AfmMetalSpanV1 k = span_slice(arena, sb.k_off, sb.k_bytes);
  const AfmMetalSpanV1 v = span_slice(arena, sb.v_off, sb.v_bytes);
  const AfmMetalSpanV1 g = span_slice(arena, sb.g_off, sb.g_bytes);
  const AfmMetalSpanV1 bias = span_slice(arena, sb.bias_off, sb.bias_bytes);
  const AfmMetalSpanV1 attn_out = span_slice(arena, sb.out_off, sb.out_bytes);

  AfmMetalStatusV1 st = encode_ln(
      enc, desc->dtype, plan.M_pair, desc->C_z, eff_eps,
      desc->z_inout, w.ln_g, w.ln_b, z_ln);
  if (st != AFM_METAL_OK) return st;

  st = encode_gemm(enc, desc->dtype, plan.M_pair, plan.HD_ta, desc->C_z, eff_eps,
                   z_ln, w.w_q, span_empty(), span_empty(), q);
  if (st != AFM_METAL_OK) return st;
  st = encode_gemm(enc, desc->dtype, plan.M_pair, plan.HD_ta, desc->C_z, eff_eps,
                   z_ln, w.w_k, span_empty(), span_empty(), k);
  if (st != AFM_METAL_OK) return st;
  st = encode_gemm(enc, desc->dtype, plan.M_pair, plan.HD_ta, desc->C_z, eff_eps,
                   z_ln, w.w_v, span_empty(), span_empty(), v);
  if (st != AFM_METAL_OK) return st;
  st = encode_gemm(enc, desc->dtype, plan.M_pair, plan.HD_ta, desc->C_z, eff_eps,
                   z_ln, w.w_g, span_empty(), span_empty(), g);
  if (st != AFM_METAL_OK) return st;
  /* pair_bias is [B, L, L, H_ta] (BIAS_BHLH unset). */
  st = encode_gemm(enc, desc->dtype, plan.M_pair, desc->H_ta, desc->C_z, eff_eps,
                   z_ln, w.w_b, span_empty(), span_empty(), bias);
  if (st != AFM_METAL_OK) return st;

  /* When end_bias_no_transpose is clear, ending triangle attention maps
   * untransposed ln(z) onto the transposed ending frame via BIAS_TRANSPOSE.
   * When set (AF3 / OF3 v0.5.0+), ending pair bias stays untransposed. */
  const bool bias_transpose = is_ending && !plan.end_bias_no_transpose;
  AfmMetalTriAttnDescV1 ta{};
  ta.struct_bytes = sizeof(ta);
  ta.version = AFM_METAL_VERSION;
  ta.dtype = desc->dtype;
  ta.flags = AFM_METAL_TRIATTN_FLAG_HAS_BIAS |
             AFM_METAL_TRIATTN_FLAG_HAS_GATE |
             (plan.has_pair_mask ? AFM_METAL_TRIATTN_FLAG_HAS_MASK : 0u) |
             (is_ending ? AFM_METAL_TRIATTN_FLAG_ENDING : 0u) |
             (bias_transpose ? AFM_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE : 0u);
  ta.B = desc->B;
  ta.L = desc->L;
  ta.H = desc->H_ta;
  ta.D = desc->D_ta;
  ta.scale = 0.0f;
  ta.reserved = 0u;
  ta.q = q;
  ta.k = k;
  ta.v = v;
  ta.pair_bias = bias;
  ta.mask = plan.has_pair_mask ? desc->pair_mask : span_empty();
  ta.gate = g;
  ta.out = attn_out;
  ta.lse = span_empty();
  st = afm_metal_triattn_fwd_v1(enc, &ta);
  if (st != AFM_METAL_OK) return st;
  maybe_concurrent_barrier_void(enc);

  return encode_gemm(enc, desc->dtype, plan.M_pair, desc->C_z, plan.HD_ta, eff_eps,
                     attn_out, w.w_o, w.b_o, desc->z_inout, desc->z_inout);
}

AfmMetalStatusV1 encode_transition(
    void *enc,
    uint32_t dtype,
    uint32_t M,
    uint32_t C,
    uint32_t H,
    bool is_relu,
    float eff_eps,
    const AfmMetalTransitionWeightsV1 &w,
    const AfmMetalSpanV1 &x_inout,
    const AfmMetalSpanV1 &scratch_slice) {
  /* HAS_LN stages x_norm in scratch so out == residual == x_inout is race-free. */
  if (w.ln_g.buffer == nullptr) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_ln_b = (w.ln_b.buffer != nullptr);
  if (is_relu) {
    const bool has_b1 = (w.b_1.buffer != nullptr);
    const bool has_b2 = (w.b_down_or_2.buffer != nullptr);
    AfmMetalPairReluDescV1 pr{};
    pr.struct_bytes = sizeof(pr);
    pr.version = AFM_METAL_VERSION;
    pr.dtype = dtype;
    pr.flags = AFM_METAL_PRELU_FLAG_HAS_LN |
               (has_ln_b ? AFM_METAL_PRELU_FLAG_HAS_LN_BIAS : 0u) |
               (has_b1 ? AFM_METAL_PRELU_FLAG_HAS_B1 : 0u) |
               (has_b2 ? AFM_METAL_PRELU_FLAG_HAS_B2 : 0u) |
               AFM_METAL_PRELU_FLAG_HAS_RESIDUAL;
    pr.M = M;
    pr.C = C;
    pr.H = H;
    pr.eps = eff_eps;
    pr.x = x_inout;
    pr.ln_gamma = w.ln_g;
    pr.ln_beta = has_ln_b ? w.ln_b : span_empty();
    pr.w1 = w.w_gate_or_1;
    pr.b1 = has_b1 ? w.b_1 : span_empty();
    pr.w2 = w.w_down_or_2;
    pr.b2 = has_b2 ? w.b_down_or_2 : span_empty();
    pr.residual = x_inout;
    pr.out = x_inout;
    pr.scratch = scratch_slice;
    const AfmMetalStatusV1 st = afm_metal_pair_relu_v1(enc, &pr);
    if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
    return st;
  }

  const bool has_b_down = (w.b_down_or_2.buffer != nullptr);
  AfmMetalPairSwigluDescV1 ps{};
  ps.struct_bytes = sizeof(ps);
  ps.version = AFM_METAL_VERSION;
  ps.dtype = dtype;
  ps.flags = AFM_METAL_PSWIGLU_FLAG_HAS_LN |
             (has_ln_b ? AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS : 0u) |
             (has_b_down ? AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN : 0u) |
             AFM_METAL_PSWIGLU_FLAG_HAS_RESIDUAL;
  ps.M = M;
  ps.C = C;
  ps.H = H;
  ps.eps = eff_eps;
  ps.x = x_inout;
  ps.ln_gamma = w.ln_g;
  ps.ln_beta = has_ln_b ? w.ln_b : span_empty();
  ps.w_gate = w.w_gate_or_1;
  ps.w_value = w.w_val;
  ps.w_down = w.w_down_or_2;
  ps.b_down = has_b_down ? w.b_down_or_2 : span_empty();
  ps.residual = x_inout;
  ps.out = x_inout;
  ps.scratch = scratch_slice;
  const AfmMetalStatusV1 st = afm_metal_pair_swiglu_v1(enc, &ps);
  if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(enc);
  return st;
}

AfmMetalStatusV1 encode_single_apb(
    void *enc,
    const AfmMetalPairformerStackDescV1 *desc,
    const PairformerPlan &plan,
    const AfmMetalSingleApbWeightsV1 &w,
    float eff_eps,
    const AfmMetalSpanV1 &arena) {
  if (w.z_ln_b.buffer != nullptr && w.z_ln_g.buffer == nullptr) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const StageDLayout &sd = plan.stage_d;
  const AfmMetalSpanV1 s_ln = span_slice(arena, sd.s_ln_off, sd.s_ln_bytes);
  const AfmMetalSpanV1 q_s = span_slice(arena, sd.q_off, sd.q_bytes);
  const AfmMetalSpanV1 k_s = span_slice(arena, sd.k_off, sd.k_bytes);
  const AfmMetalSpanV1 v_s = span_slice(arena, sd.v_off, sd.v_bytes);
  const AfmMetalSpanV1 g_s = span_slice(arena, sd.g_off, sd.g_bytes);
  const AfmMetalSpanV1 o_s = span_slice(arena, sd.o_off, sd.o_bytes);
  const AfmMetalSpanV1 bias_s = span_slice(arena, sd.bias_off, sd.bias_bytes);

  AfmMetalStatusV1 st = encode_ln(
      enc, desc->dtype, plan.M_single, desc->C_s, eff_eps,
      desc->s_inout, w.s_ln_g, w.s_ln_b, s_ln);
  if (st != AFM_METAL_OK) return st;

  AfmMetalSpanV1 z_for_bias = desc->z_inout;
  if (w.z_ln_g.buffer != nullptr) {
    if (!plan.single_needs_z_ln) {
      return AFM_METAL_ERR_INVALID_ARG;
    }
    const AfmMetalSpanV1 z_ln = span_slice(arena, sd.z_ln_off, sd.z_ln_bytes);
    st = encode_ln(enc, desc->dtype, plan.M_pair, desc->C_z, eff_eps,
                   desc->z_inout, w.z_ln_g, w.z_ln_b, z_ln);
    if (st != AFM_METAL_OK) return st;
    z_for_bias = z_ln;
  }

  st = encode_gemm(enc, desc->dtype, plan.M_single, plan.HD_s, desc->C_s, eff_eps,
                   s_ln, w.w_q, w.b_q, span_empty(), q_s);
  if (st != AFM_METAL_OK) return st;
  st = encode_gemm(enc, desc->dtype, plan.M_single, plan.HD_s, desc->C_s, eff_eps,
                   s_ln, w.w_k, span_empty(), span_empty(), k_s);
  if (st != AFM_METAL_OK) return st;
  st = encode_gemm(enc, desc->dtype, plan.M_single, plan.HD_s, desc->C_s, eff_eps,
                   s_ln, w.w_v, span_empty(), span_empty(), v_s);
  if (st != AFM_METAL_OK) return st;
  st = encode_gemm(enc, desc->dtype, plan.M_single, plan.HD_s, desc->C_s, eff_eps,
                   s_ln, w.w_g, span_empty(), span_empty(), g_s);
  if (st != AFM_METAL_OK) return st;
  /* bias_s is [B, L, L, H_s] (AFM_METAL_SAPB_FLAG_BIAS_BHLH unset). */
  st = encode_gemm(enc, desc->dtype, plan.M_pair, desc->H_s, desc->C_z, eff_eps,
                   z_for_bias, w.w_b, span_empty(), span_empty(), bias_s);
  if (st != AFM_METAL_OK) return st;

  AfmMetalSingleApbDescV1 sapb{};
  sapb.struct_bytes = sizeof(sapb);
  sapb.version = AFM_METAL_VERSION;
  sapb.dtype = desc->dtype;
  sapb.flags = AFM_METAL_SAPB_FLAG_HAS_BIAS |
               (plan.has_seq_mask ? AFM_METAL_SAPB_FLAG_HAS_SEQ_MASK : 0u) |
               AFM_METAL_SAPB_FLAG_HAS_GATE;
  sapb.B = desc->B;
  sapb.L = desc->L;
  sapb.H = desc->H_s;
  sapb.D = desc->D_s;
  sapb.scale = 0.0f;
  sapb.reserved = 0u;
  sapb.q = q_s;
  sapb.k = k_s;
  sapb.v = v_s;
  sapb.pair_bias = bias_s;
  sapb.seq_mask = plan.has_seq_mask ? desc->seq_mask : span_empty();
  sapb.gate = g_s;
  sapb.out = o_s;
  sapb.lse = span_empty();
  st = afm_metal_single_apb_fwd_v1(enc, &sapb);
  if (st != AFM_METAL_OK) return st;
  maybe_concurrent_barrier_void(enc);

  return encode_gemm(enc, desc->dtype, plan.M_single, desc->C_s, plan.HD_s, eff_eps,
                     o_s, w.w_o, w.b_o, desc->s_inout, desc->s_inout);
}

}  // namespace

extern "C" {

uint64_t afm_metal_pairformer_workspace_bytes_v1(
    const AfmMetalPairformerStackDescV1 *desc) {
  PairformerPlan plan{};
  if (!build_plan(desc, plan)) {
    return 0u;
  }
  return plan.total_workspace_bytes;
}

AfmMetalStatusV1 afm_metal_pairformer_stack_v1(
    void *mtl_command_encoder,
    const AfmMetalPairformerStackDescV1 *desc) {
  if (mtl_command_encoder == nullptr || desc == nullptr ||
      desc->abi_version != AFM_METAL_ABI_VERSION ||
      desc->struct_size != sizeof(AfmMetalPairformerStackDescV1) ||
      (desc->flags & ~AFM_METAL_PF_FLAG_VALID_MASK) != 0u ||
      desc->blocks == nullptr || desc->n_blocks == 0u || desc->n_passes == 0u) {
    return AFM_METAL_ERR_INVALID_ARG;
  }

  PairformerPlan plan{};
  if (!build_plan(desc, plan)) {
    return AFM_METAL_ERR_UNSUPPORTED;
  }

  uint64_t z_bytes = 0u, s_bytes = 0u, pm_bytes = 0u, sm_bytes = 0u;
  if (!checked_mul3_u64(plan.M_pair, desc->C_z, plan.eb, z_bytes) ||
      !span_covers(desc->z_inout, z_bytes, plan.eb)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (plan.has_single) {
    if (!checked_mul3_u64(plan.M_single, desc->C_s, plan.eb, s_bytes) ||
        !span_covers(desc->s_inout, s_bytes, plan.eb)) {
      return AFM_METAL_ERR_INVALID_ARG;
    }
  }
  if (plan.has_pair_mask) {
    if (!checked_mul_u64(plan.M_pair, 4u, pm_bytes) ||
        !span_covers(desc->pair_mask, pm_bytes, 4u)) {
      return AFM_METAL_ERR_INVALID_ARG;
    }
  }
  if (plan.has_single && plan.has_seq_mask) {
    if (!checked_mul_u64(plan.M_single, 4u, sm_bytes) ||
        !span_covers(desc->seq_mask, sm_bytes, 4u)) {
      return AFM_METAL_ERR_INVALID_ARG;
    }
  }

  if (desc->workspace.buffer == nullptr) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  uint64_t ws_aligned_off = 0u;
  if (!checked_align_up_256(desc->workspace.offset, ws_aligned_off)) {
    return AFM_METAL_ERR_ALIGNMENT;
  }
  {
    id<MTLBuffer> ws_buf = (__bridge id<MTLBuffer>)desc->workspace.buffer;
    const uint64_t ws_buf_len = static_cast<uint64_t>(ws_buf.length);
    if (desc->workspace.offset > ws_buf_len ||
        desc->workspace.bytes > ws_buf_len - desc->workspace.offset) {
      return AFM_METAL_ERR_ALIGNMENT;
    }
    const uint64_t pad = ws_aligned_off - desc->workspace.offset;
    if (pad > desc->workspace.bytes ||
        (desc->workspace.bytes - pad) < plan.total_workspace_bytes) {
      return AFM_METAL_ERR_ALIGNMENT;
    }
  }
  const AfmMetalSpanV1 arena{
      desc->workspace.buffer, ws_aligned_off, plan.total_workspace_bytes};

  if (spans_overlap(desc->workspace, desc->z_inout) ||
      (plan.has_single && spans_overlap(desc->workspace, desc->s_inout)) ||
      (plan.has_pair_mask && spans_overlap(desc->workspace, desc->pair_mask)) ||
      (plan.has_single && plan.has_seq_mask && spans_overlap(desc->workspace, desc->seq_mask)) ||
      (plan.has_single && spans_overlap(desc->z_inout, desc->s_inout))) {
    return AFM_METAL_ERR_INVALID_ARG;
  }

  const float eff_eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;

  for (uint32_t pass = 0u; pass < desc->n_passes; ++pass) {
    for (uint32_t blk_idx = 0u; blk_idx < desc->n_blocks; ++blk_idx) {
      const AfmMetalPairformerBlockV1 &blk = desc->blocks[blk_idx];

      AfmMetalStatusV1 st = encode_trimul(
          mtl_command_encoder, desc, plan, blk.tm_out, /*is_incoming=*/false, eff_eps, arena);
      if (st != AFM_METAL_OK) return st;

      st = encode_trimul(
          mtl_command_encoder, desc, plan, blk.tm_in, /*is_incoming=*/true, eff_eps, arena);
      if (st != AFM_METAL_OK) return st;

      if (plan.HD_ta != 0u) {
        st = encode_triattn(
            mtl_command_encoder, desc, plan, blk.ta_start, /*is_ending=*/false, eff_eps, arena);
        if (st != AFM_METAL_OK) return st;

        st = encode_triattn(
            mtl_command_encoder, desc, plan, blk.ta_end, /*is_ending=*/true, eff_eps, arena);
        if (st != AFM_METAL_OK) return st;
      }

      st = encode_transition(
          mtl_command_encoder, desc->dtype, plan.M_pair, desc->C_z, desc->H_z_ff,
          plan.pair_is_relu, eff_eps, blk.pair_trans, desc->z_inout,
          span_slice(arena, 0u, plan.stage_c_bytes));
      if (st != AFM_METAL_OK) return st;

      if (plan.has_single) {
        st = encode_single_apb(
            mtl_command_encoder, desc, plan, blk.single_apb, eff_eps, arena);
        if (st != AFM_METAL_OK) return st;

        st = encode_transition(
            mtl_command_encoder, desc->dtype, plan.M_single, desc->C_s, desc->H_s_ff,
            plan.single_is_relu, eff_eps, blk.single_trans, desc->s_inout,
            span_slice(arena, 0u, plan.stage_e_bytes));
        if (st != AFM_METAL_OK) return st;
      }
    }
  }

  return AFM_METAL_OK;
}

}  /* extern "C" */
