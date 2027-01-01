/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Native Apple Silicon Metal N-layer ESM-C / ESM2 / ESM3 Transformer stack
 * engine (`afm_metal_esmc_stack_v1`, `afm_metal_esmc_workspace_bytes_v1`).
 *
 * Key design invariants:
 *   - Executes all 0..n_blocks-1 blocks + optional final LayerNorm + optional
 *     streaming FP32 s_combine accumulation inside ONE borrowed
 *     id<MTLComputeCommandEncoder> (NEVER commits, endsEncoding, or waits).
 *   - Zero per-call or per-block GPU buffer allocations (single 256B-aligned
 *     stage-aliased caller workspace buffer; lazy 256B shared zero dummy buffer
 *     per device for MTL_DEBUG_LAYER=1 safety).
 *   - Portable MSL 3.1 embedded helper library handles split-QKV, optional
 *     QK-LN/RMSNorm + exact cos_buf/sin_buf RoPE (split-half or interleaved),
 *     exact ERF GELU (Abramowitz & Stegun 7.1.26, matching ESM2), scaled
 *     residual add, and FP32 s_combine init/accumulate across M1-M5 and when
 *     AFM_METAL_DISABLE_MSL4=1.
 *   - Automatically dispatches Apple10 Metal 4 `afm_esmc_attn_m4_{bf16,f16}`
 *     (D in {64, 128}) from `kernels/afm_esmc_m4.metal` when supported and not
 *     gated off, falling back cleanly to `afm_metal_esmc_attn_v1` with
 *     workspace-allocated q_stats/k_stats.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../afm_metal_caps.h"
#include "../afm_metal_esmc_v1.h"

#include <CommonCrypto/CommonDigest.h>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

/* ------------------------------------------------------------------------- */
/* GPU constant parameter structs (byte-exact with MSL shaders)              */
/* ------------------------------------------------------------------------- */
static inline void maybe_concurrent_barrier(id<MTLComputeCommandEncoder> enc) {
  if (enc != nil && [enc dispatchType] == MTLDispatchTypeConcurrent) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
}

static inline void maybe_concurrent_barrier_void(void* enc) {
  maybe_concurrent_barrier((__bridge id<MTLComputeCommandEncoder>)enc);
}
struct alignas(4) EsmcAttnParamsGpu {
  uint32_t B;
  uint32_t L;
  uint32_t H;
  uint32_t D;
  uint32_t norm_kind;
  uint32_t flags;
  float    scale;
  float    inv_log_base;
  float    eps;
  uint32_t extra_flags; /* bit 0: has_q_beta, bit 1: has_k_beta */
};
static_assert(sizeof(EsmcAttnParamsGpu) == 40u, "EsmcAttnParamsGpu must be 40 bytes");

struct alignas(8) EsmcSplitParamsGpu {
  uint64_t total_hd_elems; /* B * L * H * D */
  uint32_t M;              /* B * L */
  uint32_t B;
  uint32_t L;
  uint32_t H;
  uint32_t D;
  uint32_t norm_kind;
  uint32_t flags;          /* bit0: rope_interl, bit1: has_q_beta, bit2: has_k_beta, bit3: do_rope */
  float    eps;
};
static_assert(sizeof(EsmcSplitParamsGpu) == 40u, "EsmcSplitParamsGpu must be 40 bytes");

struct alignas(8) EsmcElemParamsGpu {
  uint64_t total;
  float    scalar;
  uint32_t pad0;
};
static_assert(sizeof(EsmcElemParamsGpu) == 16u, "EsmcElemParamsGpu must be 16 bytes");

/* ------------------------------------------------------------------------- */
/* Embedded portable MSL 3.1 helper kernels                                  */
/* ------------------------------------------------------------------------- */
NSString* const kAfmEsmcHelperSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "\n"
     "struct EsmcSplitParamsGpu {\n"
     "  ulong total_hd_elems;\n"
     "  uint  M;\n"
     "  uint  B;\n"
     "  uint  L;\n"
     "  uint  H;\n"
     "  uint  D;\n"
     "  uint  norm_kind;\n"
     "  uint  flags;\n"
     "  float eps;\n"
     "};\n"
     "static_assert(sizeof(EsmcSplitParamsGpu) == 40u, \"EsmcSplitParamsGpu size\");\n"
     "\n"
     "struct EsmcElemParamsGpu {\n"
     "  ulong total;\n"
     "  float scalar;\n"
     "  uint  pad0;\n"
     "};\n"
     "static_assert(sizeof(EsmcElemParamsGpu) == 16u, \"EsmcElemParamsGpu size\");\n"
     "\n"
     "inline float afm_esmc_erf_approx(float x) {\n"
     "  float s = x < 0.0f ? -1.0f : 1.0f;\n"
     "  float ax = fabs(x);\n"
     "  float t = 1.0f / (1.0f + 0.3275911f * ax);\n"
     "  float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t)\n"
     "                      + 1.421413741f) * t - 0.284496736f) * t\n"
     "                    + 0.254829592f) * t * exp(-ax * ax);\n"
     "  return s * y;\n"
     "}\n"
     "\n"
     "inline float afm_esmc_gelu_exact(float x) {\n"
     "  return 0.5f * x * (1.0f + afm_esmc_erf_approx(x * 0.7071067811865475f));\n"
     "}\n"
     "\n"
     "inline float afm_esmc_tg_sum(threadgroup float* red, float val, uint tid) {\n"
     "  float s = simd_sum(val);\n"
     "  uint sg = tid >> 5u;\n"
     "  uint lane = tid & 31u;\n"
     "  if (lane == 0u) red[sg] = s;\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  if (sg == 0u) {\n"
     "    float v = (lane < 4u) ? red[lane] : 0.0f;\n"
     "    v = simd_sum(v);\n"
     "    if (lane == 0u) red[0] = v;\n"
     "  }\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  float out = red[0];\n"
     "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  return out;\n"
     "}\n"
     "\n"
     "template <typename T>\n"
     "inline void split_qkv_impl(\n"
     "    device const T* qkv,\n"
     "    device T* q_out,\n"
     "    device T* k_out,\n"
     "    device T* v_out,\n"
     "    constant EsmcSplitParamsGpu& p,\n"
     "    uint gid,\n"
     "    uint grid_size) {\n"
     "  const ulong hd = ulong(p.H) * ulong(p.D);\n"
     "  const ulong qkv_stride = 3ul * hd;\n"
     "  const ulong total = p.total_hd_elems;\n"
     "  const ulong stride = ulong(grid_size);\n"
     "  for (ulong idx = ulong(gid); idx < total; idx += stride) {\n"
     "    const ulong row = idx / hd;\n"
     "    const ulong col = idx - row * hd;\n"
     "    const ulong src = row * qkv_stride + col;\n"
     "    q_out[idx] = qkv[src];\n"
     "    k_out[idx] = qkv[src + hd];\n"
     "    v_out[idx] = qkv[src + 2ul * hd];\n"
     "  }\n"
     "}\n"
     "\n"
     "template <typename T>\n"
     "inline void qkv_ln_stats_impl(\n"
     "    device const T* qkv,\n"
     "    device float* q_stats,\n"
     "    device float* k_stats,\n"
     "    constant EsmcSplitParamsGpu& p,\n"
     "    uint tid,\n"
     "    uint tgid,\n"
     "    uint n_groups,\n"
     "    threadgroup float* red) {\n"
     "  const ulong hd = ulong(p.H) * ulong(p.D);\n"
     "  const ulong qkv_stride = 3ul * hd;\n"
     "  const float inv_w = 1.0f / float(hd);\n"
     "  for (ulong bl = ulong(tgid); bl < ulong(p.M); bl += ulong(n_groups)) {\n"
     "    const ulong q_base = bl * qkv_stride;\n"
     "    const ulong k_base = q_base + hd;\n"
     "    float sq = 0.0f, sk = 0.0f;\n"
     "    for (ulong d = ulong(tid); d < hd; d += 128ul) {\n"
     "      sq += float(qkv[q_base + d]);\n"
     "      sk += float(qkv[k_base + d]);\n"
     "    }\n"
     "    const float mq = afm_esmc_tg_sum(red, sq, tid) * inv_w;\n"
     "    const float mk = afm_esmc_tg_sum(red, sk, tid) * inv_w;\n"
     "    float sq2 = 0.0f, sk2 = 0.0f;\n"
     "    for (ulong d = ulong(tid); d < hd; d += 128ul) {\n"
     "      const float dq = float(qkv[q_base + d]) - mq;\n"
     "      const float dk = float(qkv[k_base + d]) - mk;\n"
     "      sq2 += dq * dq;\n"
     "      sk2 += dk * dk;\n"
     "    }\n"
     "    const float tq2 = afm_esmc_tg_sum(red, sq2, tid);\n"
     "    const float tk2 = afm_esmc_tg_sum(red, sk2, tid);\n"
     "    if (tid == 0u) {\n"
     "      q_stats[bl * 2ul + 0ul] = mq;\n"
     "      q_stats[bl * 2ul + 1ul] = 1.0f / sqrt(tq2 * inv_w + p.eps);\n"
     "      k_stats[bl * 2ul + 0ul] = mk;\n"
     "      k_stats[bl * 2ul + 1ul] = 1.0f / sqrt(tk2 * inv_w + p.eps);\n"
     "    }\n"
     "  }\n"
     "}\n"
     "\n"
     "template <typename T>\n"
     "inline void split_qkv_norm_rope_impl(\n"
     "    device const T* qkv,\n"
     "    device const float* q_gamma,\n"
     "    device const float* k_gamma,\n"
     "    device const float* q_beta,\n"
     "    device const float* k_beta,\n"
     "    device const float* q_stats,\n"
     "    device const float* k_stats,\n"
     "    device const float* cos_buf,\n"
     "    device const float* sin_buf,\n"
     "    device T* q_out,\n"
     "    device T* k_out,\n"
     "    device T* v_out,\n"
     "    constant EsmcSplitParamsGpu& p,\n"
     "    uint tgid,\n"
     "    uint n_groups,\n"
     "    uint sg,\n"
     "    uint lane,\n"
     "    threadgroup float* q_tg,\n"
     "    threadgroup float* k_tg) {\n"
     "  const uint H = p.H;\n"
     "  const uint L = p.L;\n"
     "  const uint D = p.D;\n"
     "  const uint half_d = D >> 1u;\n"
     "  const float inv_d = 1.0f / float(D);\n"
     "  const ulong hd = ulong(H) * ulong(D);\n"
     "  const ulong qkv_stride = 3ul * hd;\n"
     "  const ulong total_blh = ulong(p.M) * ulong(H);\n"
     "  const ulong sg_stride = ulong(n_groups) * 4ul;\n"
     "  const ulong sg_start = ulong(tgid) * 4ul + ulong(sg);\n"
     "  const bool rope_inter = (p.flags & 1u) != 0u;\n"
     "  const bool has_q_beta = (p.flags & 2u) != 0u;\n"
     "  const bool has_k_beta = (p.flags & 4u) != 0u;\n"
     "  const bool do_rope    = (p.flags & 8u) != 0u;\n"
     "  threadgroup float* qr = q_tg + sg * 128u;\n"
     "  threadgroup float* kr = k_tg + sg * 128u;\n"
     "  for (ulong row = sg_start; row < total_blh; row += sg_stride) {\n"
     "    const ulong bl = row / ulong(H);\n"
     "    const uint h = uint(row - bl * ulong(H));\n"
     "    const uint l = uint(bl % ulong(L));\n"
     "    const ulong h_off = ulong(h) * ulong(D);\n"
     "    const ulong q_src = bl * qkv_stride + h_off;\n"
     "    const ulong k_src = q_src + hd;\n"
     "    const ulong v_src = k_src + hd;\n"
     "    const ulong dst = bl * hd + h_off;\n"
     "    if (p.norm_kind == 1u || p.norm_kind == 3u) {\n"
     "      float qm = 0.0f, km = 0.0f;\n"
     "      float qs2 = 0.0f, ks2 = 0.0f;\n"
     "      if (p.norm_kind == 3u) {\n"
     "        float qs = 0.0f, ks = 0.0f;\n"
     "        for (uint d = lane; d < D; d += 32u) {\n"
     "          float qv = float(qkv[q_src + d]);\n"
     "          float kv = float(qkv[k_src + d]);\n"
     "          qr[d] = qv; kr[d] = kv;\n"
     "          qs += qv; ks += kv;\n"
     "          v_out[dst + d] = qkv[v_src + d];\n"
     "        }\n"
     "        qm = simd_sum(qs) * inv_d;\n"
     "        km = simd_sum(ks) * inv_d;\n"
     "        for (uint d = lane; d < D; d += 32u) {\n"
     "          float dq = qr[d] - qm;\n"
     "          float dk = kr[d] - km;\n"
     "          qs2 += dq * dq;\n"
     "          ks2 += dk * dk;\n"
     "        }\n"
     "      } else {\n"
     "        for (uint d = lane; d < D; d += 32u) {\n"
     "          float qv = float(qkv[q_src + d]);\n"
     "          float kv = float(qkv[k_src + d]);\n"
     "          qr[d] = qv; kr[d] = kv;\n"
     "          qs2 += qv * qv;\n"
     "          ks2 += kv * kv;\n"
     "          v_out[dst + d] = qkv[v_src + d];\n"
     "        }\n"
     "      }\n"
     "      const float q_rstd = rsqrt(simd_sum(qs2) * inv_d + p.eps);\n"
     "      const float k_rstd = rsqrt(simd_sum(ks2) * inv_d + p.eps);\n"
     "      for (uint d = lane; d < D; d += 32u) {\n"
     "        float qv = (qr[d] - qm) * q_rstd * q_gamma[d];\n"
     "        float kv = (kr[d] - km) * k_rstd * k_gamma[d];\n"
     "        if (p.norm_kind == 3u && has_q_beta) qv += q_beta[d];\n"
     "        if (p.norm_kind == 3u && has_k_beta) kv += k_beta[d];\n"
     "        qr[d] = qv; kr[d] = kv;\n"
     "      }\n"
     "    } else if (p.norm_kind == 2u) {\n"
     "      const float qm = q_stats[bl * 2ul + 0ul];\n"
     "      const float qrstd = q_stats[bl * 2ul + 1ul];\n"
     "      const float km = k_stats[bl * 2ul + 0ul];\n"
     "      const float krstd = k_stats[bl * 2ul + 1ul];\n"
     "      for (uint d = lane; d < D; d += 32u) {\n"
     "        float qv = (float(qkv[q_src + d]) - qm) * qrstd * q_gamma[h_off + d];\n"
     "        float kv = (float(qkv[k_src + d]) - km) * krstd * k_gamma[h_off + d];\n"
     "        if (has_q_beta) qv += q_beta[h_off + d];\n"
     "        if (has_k_beta) kv += k_beta[h_off + d];\n"
     "        qr[d] = qv; kr[d] = kv;\n"
     "        v_out[dst + d] = qkv[v_src + d];\n"
     "      }\n"
     "    } else {\n"
     "      for (uint d = lane; d < D; d += 32u) {\n"
     "        qr[d] = float(qkv[q_src + d]);\n"
     "        kr[d] = float(qkv[k_src + d]);\n"
     "        v_out[dst + d] = qkv[v_src + d];\n"
     "      }\n"
     "    }\n"
     "    if (do_rope) {\n"
     "      simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     "      const ulong cs_base = ulong(l) * ulong(half_d);\n"
     "      for (uint pair = lane; pair < half_d; pair += 32u) {\n"
     "        const float cs = cos_buf[cs_base + pair];\n"
     "        const float sn = sin_buf[cs_base + pair];\n"
     "        const uint i0 = rope_inter ? (pair << 1u) : pair;\n"
     "        const uint i1 = rope_inter ? ((pair << 1u) + 1u) : (pair + half_d);\n"
     "        const float q0 = qr[i0], q1 = qr[i1];\n"
     "        qr[i0] = q0 * cs - q1 * sn;\n"
     "        qr[i1] = q0 * sn + q1 * cs;\n"
     "        const float k0 = kr[i0], k1 = kr[i1];\n"
     "        kr[i0] = k0 * cs - k1 * sn;\n"
     "        kr[i1] = k0 * sn + k1 * cs;\n"
     "      }\n"
     "      simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    }\n"
     "    for (uint d = lane; d < D; d += 32u) {\n"
     "      q_out[dst + d] = T(qr[d]);\n"
     "      k_out[dst + d] = T(kr[d]);\n"
     "    }\n"
     "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     "  }\n"
     "}\n"
     "\n"
     "#define DEFINE_ESMC_HELPERS(SFX, T)                                        \\\n"
     "kernel void afm_esmc_split_qkv_##SFX(                                      \\\n"
     "    device const T* qkv [[buffer(0)]],                                     \\\n"
     "    device T* q_out [[buffer(1)]],                                         \\\n"
     "    device T* k_out [[buffer(2)]],                                         \\\n"
     "    device T* v_out [[buffer(3)]],                                         \\\n"
     "    constant EsmcSplitParamsGpu& p [[buffer(4)]],                          \\\n"
     "    uint gid [[thread_position_in_grid]],                                  \\\n"
     "    uint grid_size [[threads_per_grid]]) {                                 \\\n"
     "  split_qkv_impl<T>(qkv, q_out, k_out, v_out, p, gid, grid_size);          \\\n"
     "}                                                                          \\\n"
     "kernel void afm_esmc_qkv_ln_stats_##SFX(                                   \\\n"
     "    device const T* qkv [[buffer(0)]],                                     \\\n"
     "    device float* q_stats [[buffer(1)]],                                   \\\n"
     "    device float* k_stats [[buffer(2)]],                                   \\\n"
     "    constant EsmcSplitParamsGpu& p [[buffer(3)]],                          \\\n"
     "    uint tid [[thread_index_in_threadgroup]],                              \\\n"
     "    uint tgid [[threadgroup_position_in_grid]],                            \\\n"
     "    uint n_groups [[threadgroups_per_grid]]) {                             \\\n"
     "  threadgroup float red[16u];                                              \\\n"
     "  qkv_ln_stats_impl<T>(qkv, q_stats, k_stats, p, tid, tgid, n_groups, red);\\\n"
     "}                                                                          \\\n"
     "kernel void afm_esmc_split_qkv_norm_rope_##SFX(                            \\\n"
     "    device const T* qkv [[buffer(0)]],                                     \\\n"
     "    device const float* q_gamma [[buffer(1)]],                             \\\n"
     "    device const float* k_gamma [[buffer(2)]],                             \\\n"
     "    device const float* q_beta [[buffer(3)]],                              \\\n"
     "    device const float* k_beta [[buffer(4)]],                              \\\n"
     "    device const float* q_stats [[buffer(5)]],                             \\\n"
     "    device const float* k_stats [[buffer(6)]],                             \\\n"
     "    device const float* cos_buf [[buffer(7)]],                             \\\n"
     "    device const float* sin_buf [[buffer(8)]],                             \\\n"
     "    device T* q_out [[buffer(9)]],                                         \\\n"
     "    device T* k_out [[buffer(10)]],                                        \\\n"
     "    device T* v_out [[buffer(11)]],                                        \\\n"
     "    constant EsmcSplitParamsGpu& p [[buffer(12)]],                         \\\n"
     "    uint tgid [[threadgroup_position_in_grid]],                            \\\n"
     "    uint n_groups [[threadgroups_per_grid]],                               \\\n"
     "    uint sg [[simdgroup_index_in_threadgroup]],                            \\\n"
     "    uint lane [[thread_index_in_simdgroup]]) {                             \\\n"
     "  threadgroup float q_tg[4u * 128u];                                       \\\n"
     "  threadgroup float k_tg[4u * 128u];                                       \\\n"
     "  split_qkv_norm_rope_impl<T>(                                             \\\n"
     "      qkv, q_gamma, k_gamma, q_beta, k_beta, q_stats, k_stats,             \\\n"
     "      cos_buf, sin_buf, q_out, k_out, v_out, p, tgid, n_groups, sg, lane,  \\\n"
     "      q_tg, k_tg);                                                         \\\n"
     "}                                                                          \\\n"
     "kernel void afm_esmc_gelu_##SFX(                                           \\\n"
     "    device T* x [[buffer(0)]],                                             \\\n"
     "    constant EsmcElemParamsGpu& p [[buffer(1)]],                           \\\n"
     "    uint gid [[thread_position_in_grid]],                                  \\\n"
     "    uint grid_size [[threads_per_grid]]) {                                 \\\n"
     "  for (ulong i = ulong(gid); i < p.total; i += ulong(grid_size)) {         \\\n"
     "    x[i] = T(afm_esmc_gelu_exact(float(x[i])));                            \\\n"
     "  }                                                                        \\\n"
     "}                                                                          \\\n"
     "kernel void afm_esmc_res_add_##SFX(                                        \\\n"
     "    device T* x_inout [[buffer(0)]],                                       \\\n"
     "    device const T* delta [[buffer(1)]],                                   \\\n"
     "    constant EsmcElemParamsGpu& p [[buffer(2)]],                           \\\n"
     "    uint gid [[thread_position_in_grid]],                                  \\\n"
     "    uint grid_size [[threads_per_grid]]) {                                 \\\n"
     "  const float s = p.scalar;                                                \\\n"
     "  for (ulong i = ulong(gid); i < p.total; i += ulong(grid_size)) {         \\\n"
     "    x_inout[i] = T(float(x_inout[i]) + s * float(delta[i]));               \\\n"
     "  }                                                                        \\\n"
     "}                                                                          \\\n"
     "kernel void afm_esmc_s_combine_init_##SFX(                                 \\\n"
     "    device const T* x [[buffer(0)]],                                       \\\n"
     "    device float* out [[buffer(1)]],                                       \\\n"
     "    constant EsmcElemParamsGpu& p [[buffer(2)]],                           \\\n"
     "    uint gid [[thread_position_in_grid]],                                  \\\n"
     "    uint grid_size [[threads_per_grid]]) {                                 \\\n"
     "  const float w0 = p.scalar;                                               \\\n"
     "  if (w0 == 0.0f) {                                                        \\\n"
     "    for (ulong i = ulong(gid); i < p.total; i += ulong(grid_size)) {       \\\n"
     "      out[i] = 0.0f;                                                       \\\n"
     "    }                                                                      \\\n"
     "  } else {                                                                 \\\n"
     "    for (ulong i = ulong(gid); i < p.total; i += ulong(grid_size)) {       \\\n"
     "      out[i] = w0 * float(x[i]);                                           \\\n"
     "    }                                                                      \\\n"
     "  }                                                                        \\\n"
     "}                                                                          \\\n"
     "kernel void afm_esmc_s_combine_acc_##SFX(                                  \\\n"
     "    device const T* x [[buffer(0)]],                                       \\\n"
     "    device float* out [[buffer(1)]],                                       \\\n"
     "    constant EsmcElemParamsGpu& p [[buffer(2)]],                           \\\n"
     "    uint gid [[thread_position_in_grid]],                                  \\\n"
     "    uint grid_size [[threads_per_grid]]) {                                 \\\n"
     "  const float w = p.scalar;                                                \\\n"
     "  for (ulong i = ulong(gid); i < p.total; i += ulong(grid_size)) {         \\\n"
     "    out[i] += w * float(x[i]);                                             \\\n"
     "  }                                                                        \\\n"
     "}\n"
     "\n"
     "DEFINE_ESMC_HELPERS(bf16, bfloat)\n"
     "DEFINE_ESMC_HELPERS(f16, half)\n"
     "DEFINE_ESMC_HELPERS(f32, float)\n";

/* ------------------------------------------------------------------------- */
/* Safe arithmetic & validation helpers                                      */
/* ------------------------------------------------------------------------- */
bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
  if (a == 0u || b == 0u) {
    out = 0u;
    return true;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) return false;
  out = a * b;
  return true;
}

bool checked_mul3_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t& out) {
  uint64_t t = 0u;
  return checked_mul_u64(a, b, t) && checked_mul_u64(t, c, out);
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
  if (a > std::numeric_limits<uint64_t>::max() - b) return false;
  out = a + b;
  return true;
}

bool checked_align_up_256(uint64_t n, uint64_t& out) {
  const uint64_t rem = n & 255u;
  if (rem == 0u) {
    out = n;
    return true;
  }
  return checked_add_u64(n, 256u - rem, out);
}

uint64_t dtype_elem_bytes(uint32_t dtype) {
  switch (dtype) {
    case AFM_METAL_DTYPE_FP32: return 4u;
    case AFM_METAL_DTYPE_FP16: return 2u;
    case AFM_METAL_DTYPE_BF16: return 2u;
    default: return 0u;
  }
}

const char* dtype_suffix(uint32_t dtype) {
  switch (dtype) {
    case AFM_METAL_DTYPE_FP32: return "f32";
    case AFM_METAL_DTYPE_FP16: return "f16";
    case AFM_METAL_DTYPE_BF16: return "bf16";
    default: return nullptr;
  }
}

bool env_msl4_disabled() {
  const char* raw = std::getenv("AFM_METAL_DISABLE_MSL4");
  if (raw == nullptr || raw[0] == '\0') return false;
  while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
  std::string val;
  while (*raw != '\0' && !std::isspace(static_cast<unsigned char>(*raw))) {
    val.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*raw))));
    ++raw;
  }
  return val == "1" || val == "true" || val == "yes" || val == "on";
}

NSString* sha256_nsstring_hex(NSString* s) {
  NSData* data = (s != nil) ? [s dataUsingEncoding:NSUTF8StringEncoding] : nil;
  if (data == nil) return @"0000000000000000";
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data.bytes, static_cast<CC_LONG>(data.length), digest);
  NSMutableString* hex = [NSMutableString stringWithCapacity:CC_SHA256_DIGEST_LENGTH * 2];
  for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
    [hex appendFormat:@"%02x", digest[i]];
  }
  return hex;
}

bool valid_span(const AfmMetalSpanV1& s, uint64_t need_bytes, uint64_t align_bytes) {
  if (s.buffer == nullptr) return false;
  if (align_bytes > 1u && (s.offset % align_bytes) != 0u) return false;
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)s.buffer;
  const uint64_t buf_len = static_cast<uint64_t>(buf.length);
  if (s.offset > buf_len || s.bytes > buf_len - s.offset) return false;
  return s.bytes >= need_bytes;
}

bool valid_opt_span(const AfmMetalSpanV1& s, bool required, uint64_t need_bytes, uint64_t align_bytes) {
  if (!required && s.buffer == nullptr) return true;
  return valid_span(s, need_bytes, align_bytes);
}

bool spans_overlap(const AfmMetalSpanV1& a, const AfmMetalSpanV1& b) {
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

AfmMetalSpanV1 slice_arena(const AfmMetalSpanV1& arena, uint64_t rel_off, uint64_t bytes) {
  return AfmMetalSpanV1{arena.buffer, arena.offset + rel_off, bytes};
}

void bind_span(id<MTLComputeCommandEncoder> enc, const AfmMetalSpanV1& s, NSUInteger idx) {
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)s.buffer;
  [enc setBuffer:buf offset:static_cast<NSUInteger>(s.offset) atIndex:idx];
}

/* ------------------------------------------------------------------------- */
/* Per-device cached libraries, pipelines, and zero dummy buffer             */
/* ------------------------------------------------------------------------- */
struct EsmcDeviceCache {
  id<MTLDevice> dev = nil;
  id<MTLBuffer> dummy_zero = nil;
  id<MTLLibrary> helper_lib = nil;
  NSString* helper_key = nil;
  bool helper_attempted = false;
  id<MTLLibrary> m4_lib = nil;
  NSString* m4_key = nil;
  std::string m4_kdir;
  bool m4_attempted = false;
  AfmMetalDeviceCapsV1 caps{};
  bool caps_queried = false;
  std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
};

struct EsmcRuntimeState {
  std::mutex mu;
  std::unordered_map<uint64_t, EsmcDeviceCache> devices;
};

EsmcRuntimeState& esmc_state() {
  static EsmcRuntimeState* s = new EsmcRuntimeState();
  return *s;
}

uint64_t device_key(id<MTLDevice> dev) {
  if ([dev respondsToSelector:@selector(registryID)]) {
    return static_cast<uint64_t>(dev.registryID);
  }
  return static_cast<uint64_t>(reinterpret_cast<uintptr_t>((__bridge const void*)dev));
}

std::string resolve_kernels_dir() {
  const char* env_dir = std::getenv("AFM_METAL_KERNELS_DIR");
  if (env_dir != nullptr && env_dir[0] != '\0') {
    return std::string(env_dir);
  }
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&afm_metal_esmc_stack_v1), &info) != 0 &&
      info.dli_fname != nullptr) {
    std::string p(info.dli_fname);
    const size_t slash = p.find_last_of('/');
    if (slash != std::string::npos) {
      return p.substr(0, slash) + "/kernels";
    }
  }
  return std::string();
}

EsmcDeviceCache& get_device_cache_locked(id<MTLDevice> dev) {
  const uint64_t key = device_key(dev);
  EsmcDeviceCache& c = esmc_state().devices[key];
  if (c.dev != dev) {
    c = EsmcDeviceCache{};
    c.dev = dev;
  }
  return c;
}

id<MTLBuffer> get_dummy_zero_buf(id<MTLDevice> dev) {
  std::lock_guard<std::mutex> lk(esmc_state().mu);
  EsmcDeviceCache& c = get_device_cache_locked(dev);
  if (c.dummy_zero == nil) {
    id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    if (buf != nil) {
      std::memset(buf.contents, 0, 256);
      c.dummy_zero = buf;
    }
  }
  return c.dummy_zero;
}

void bind_span_or_dummy(
    id<MTLComputeCommandEncoder> enc,
    id<MTLDevice> dev,
    const AfmMetalSpanV1& s,
    NSUInteger idx) {
  if (s.buffer != nullptr) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)s.buffer;
    [enc setBuffer:buf offset:static_cast<NSUInteger>(s.offset) atIndex:idx];
  } else {
    id<MTLBuffer> dummy = get_dummy_zero_buf(dev);
    [enc setBuffer:dummy offset:0 atIndex:idx];
  }
}

id<MTLComputePipelineState> get_helper_pso(id<MTLDevice> dev, const std::string& fn_name) {
  id<MTLLibrary> lib = nil;
  NSString* key = nil;
  const std::string map_key = "h:" + fn_name;
  {
    std::lock_guard<std::mutex> lk(esmc_state().mu);
    EsmcDeviceCache& c = get_device_cache_locked(dev);
    auto it = c.psos.find(map_key);
    if (it != c.psos.end()) return it->second;
    if (!c.helper_attempted) {
      c.helper_attempted = true;
      @autoreleasepool {
        NSString* err = nil;
        c.helper_lib = afm_metal_compile_library_v1(
            dev, kAfmEsmcHelperSource, 3u, 1u, /*safe_math=*/true, nil, &err);
        if (c.helper_lib != nil) {
          c.helper_key = sha256_nsstring_hex(kAfmEsmcHelperSource);
        }
      }
    }
    lib = c.helper_lib;
    key = c.helper_key;
  }
  if (lib == nil) return nil;
  NSString* ns_name = [NSString stringWithUTF8String:fn_name.c_str()];
  NSString* err = nil;
  id<MTLComputePipelineState> pso = afm_metal_new_pso_cached_v1(
      dev, lib, ns_name, (key != nil) ? key : @"", &err);
  if (pso == nil) return nil;
  std::lock_guard<std::mutex> lk(esmc_state().mu);
  EsmcDeviceCache& c = get_device_cache_locked(dev);
  auto [it, inserted] = c.psos.emplace(map_key, pso);
  return inserted ? pso : it->second;
}

id<MTLComputePipelineState> try_get_m4_attn_pso(id<MTLDevice> dev, uint32_t dtype, uint32_t D) {
  if ((D != 64u && D != 128u) ||
      (dtype != AFM_METAL_DTYPE_BF16 && dtype != AFM_METAL_DTYPE_FP16) ||
      env_msl4_disabled()) {
    return nil;
  }
  const char* sfx = dtype_suffix(dtype);
  if (sfx == nullptr) return nil;
  const std::string fn_name = std::string("afm_esmc_attn_m4_") + sfx;
  const std::string map_key = "m4:" + fn_name;
  const std::string kdir = resolve_kernels_dir();
  if (kdir.empty()) return nil;

  id<MTLLibrary> lib = nil;
  NSString* key = nil;
  bool need_caps = false;
  bool caps_ok = false;
  {
    std::lock_guard<std::mutex> lk(esmc_state().mu);
    EsmcDeviceCache& c = get_device_cache_locked(dev);
    auto it = c.psos.find(map_key);
    if (it != c.psos.end()) return it->second;
    need_caps = !c.caps_queried;
    if (!need_caps) {
      caps_ok = (dtype == AFM_METAL_DTYPE_BF16)
          ? (c.caps.supports_mpp_matmul2d_bf16 != 0u)
          : (c.caps.supports_mpp_matmul2d_f16 != 0u);
    }
  }
  if (need_caps) {
    AfmMetalDeviceCapsV1 caps{};
    caps.struct_size = sizeof(caps);
    const int rc = afm_metal_query_device_caps_v1((__bridge void*)dev, &caps);
    std::lock_guard<std::mutex> lk(esmc_state().mu);
    EsmcDeviceCache& c = get_device_cache_locked(dev);
    c.caps = caps;
    c.caps_queried = (rc == 0);
    caps_ok = c.caps_queried && ((dtype == AFM_METAL_DTYPE_BF16)
        ? (caps.supports_mpp_matmul2d_bf16 != 0u)
        : (caps.supports_mpp_matmul2d_f16 != 0u));
  }
  if (!caps_ok) return nil;

  {
    std::lock_guard<std::mutex> lk(esmc_state().mu);
    EsmcDeviceCache& c = get_device_cache_locked(dev);
    if (!c.m4_attempted || c.m4_kdir != kdir) {
      c.m4_attempted = true;
      c.m4_kdir = kdir;
      c.m4_lib = nil;
      c.m4_key = nil;
      @autoreleasepool {
        const std::string path = kdir + "/afm_esmc_m4.metal";
        NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
        if ([[NSFileManager defaultManager] fileExistsAtPath:ns_path]) {
          NSError* read_err = nil;
          NSString* src = [NSString stringWithContentsOfFile:ns_path
                                                    encoding:NSUTF8StringEncoding
                                                       error:&read_err];
          if (src != nil && src.length > 0) {
            NSString* comp_err = nil;
            c.m4_lib = afm_metal_compile_library_v1(
                dev, src, 4u, 0u, /*safe_math=*/true, nil, &comp_err);
            if (c.m4_lib != nil) {
              c.m4_key = sha256_nsstring_hex(src);
            }
          }
        }
      }
    }
    lib = c.m4_lib;
    key = c.m4_key;
  }
  if (lib == nil) return nil;
  NSString* ns_name = [NSString stringWithUTF8String:fn_name.c_str()];
  NSString* err = nil;
  id<MTLComputePipelineState> pso = afm_metal_new_pso_cached_v1(
      dev, lib, ns_name, (key != nil) ? key : @"", &err);
  if (pso == nil || pso.maxTotalThreadsPerThreadgroup < 128u) return nil;

  std::lock_guard<std::mutex> lk(esmc_state().mu);
  EsmcDeviceCache& c = get_device_cache_locked(dev);
  auto [it, inserted] = c.psos.emplace(map_key, pso);
  return inserted ? pso : it->second;
}

/* ------------------------------------------------------------------------- */
/* Stage-aliased persistent workspace planner (256B aligned, overflow-safe)  */
/* ------------------------------------------------------------------------- */
struct EsmcWorkspaceLayout {
  uint32_t M = 0u;
  uint32_t HD = 0u;
  uint64_t mc_bytes = 0u;
  uint64_t mhd_bytes = 0u;
  uint64_t m3hd_bytes = 0u;
  uint64_t mhff_bytes = 0u;
  uint64_t stats_bytes = 0u;

  /* Stage 1 (Attention) offsets */
  uint64_t s1_x_ln_off = 0u;
  uint64_t s1_qkv_off = 0u;
  uint64_t s1_q_off = 0u;
  uint64_t s1_k_off = 0u;
  uint64_t s1_v_off = 0u;
  uint64_t s1_attn_out_off = 0u;
  uint64_t s1_q_stats_off = 0u;
  uint64_t s1_k_stats_off = 0u;
  uint64_t s1_bytes = 0u;

  /* Stage 2 (FFN) offsets (aliased from offset 0) */
  uint64_t s2_x_ln_off = 0u;
  uint64_t s2_hidden_off = 0u;      /* GELU path */
  uint64_t s2_ffn_out_off = 0u;     /* SwiGLU path when !has_ln or res_scale != 1.0f */
  uint64_t s2_swiglu_sc_off = 0u;   /* SwiGLU path scratch passed to pair_swiglu_v1 */
  uint64_t s2_swiglu_sc_bytes = 0u;
  uint64_t s2_bytes = 0u;

  uint64_t total_bytes = 0u;
};

bool compute_esmc_workspace_layout(
    const AfmMetalEsmcStackDescV1* desc,
    EsmcWorkspaceLayout& out) {
  out = EsmcWorkspaceLayout{};
  if (desc == nullptr ||
      desc->abi_version != AFM_METAL_ABI_VERSION ||
      desc->struct_size != sizeof(AfmMetalEsmcStackDescV1) ||
      (desc->flags & ~AFM_METAL_ESMC_STACK_FLAG_VALID_MASK) != 0u ||
      desc->norm_kind > AFM_METAL_ESMC_NORM_HEAD_LN) {
    return false;
  }
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (eb == 0u || desc->B == 0u || desc->L == 0u || desc->C == 0u ||
      desc->H == 0u || desc->D == 0u || desc->D > 128u ||
      desc->H_ff == 0u || desc->n_blocks == 0u) {
    return false;
  }
  const uint64_t i32_max = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  uint64_t m_u64 = 0u, hd_u64 = 0u, hd3_u64 = 0u;
  if (!checked_mul_u64(uint64_t(desc->B), uint64_t(desc->L), m_u64) ||
      !checked_mul_u64(uint64_t(desc->H), uint64_t(desc->D), hd_u64) ||
      !checked_mul_u64(3u, hd_u64, hd3_u64) ||
      m_u64 > i32_max || hd_u64 > i32_max || hd3_u64 > i32_max ||
      uint64_t(desc->C) > i32_max || uint64_t(desc->H_ff) > i32_max) {
    return false;
  }
  const bool full_ln = (desc->norm_kind == AFM_METAL_ESMC_NORM_FULL_DIM_LN);
  const bool is_gelu = (desc->flags & AFM_METAL_ESMC_STACK_FLAG_FFN_GELU) != 0u;

  uint64_t c_bytes = 0u;
  if (!checked_mul3_u64(m_u64, uint64_t(desc->C), eb, out.mc_bytes) ||
      !checked_mul3_u64(m_u64, hd_u64, eb, out.mhd_bytes) ||
      !checked_mul3_u64(m_u64, hd3_u64, eb, out.m3hd_bytes) ||
      !checked_mul3_u64(m_u64, uint64_t(desc->H_ff), eb, out.mhff_bytes) ||
      !checked_mul_u64(uint64_t(desc->C), eb, c_bytes) ||
      !checked_mul_u64(m_u64, 8u, out.stats_bytes)) {
    return false;
  }

  uint64_t mc_aln = 0u, mhd_aln = 0u, m3hd_aln = 0u, mhff_aln = 0u, c_aln = 0u, stats_aln = 0u;
  if (!checked_align_up_256(out.mc_bytes, mc_aln) ||
      !checked_align_up_256(out.mhd_bytes, mhd_aln) ||
      !checked_align_up_256(out.m3hd_bytes, m3hd_aln) ||
      !checked_align_up_256(out.mhff_bytes, mhff_aln) ||
      !checked_align_up_256(c_bytes, c_aln) ||
      !checked_align_up_256(full_ln ? out.stats_bytes : 0u, stats_aln)) {
    return false;
  }

  /* Stage 1 (Attention): x_ln + qkv + q + k + v + attn_out + optional q_stats + k_stats */
  uint64_t cur = 0u;
  out.s1_x_ln_off = cur;
  if (!checked_add_u64(cur, mc_aln, cur)) return false;
  out.s1_qkv_off = cur;
  if (!checked_add_u64(cur, m3hd_aln, cur)) return false;
  out.s1_q_off = cur;
  if (!checked_add_u64(cur, mhd_aln, cur)) return false;
  out.s1_k_off = cur;
  if (!checked_add_u64(cur, mhd_aln, cur)) return false;
  out.s1_v_off = cur;
  if (!checked_add_u64(cur, mhd_aln, cur)) return false;
  out.s1_attn_out_off = cur;
  if (!checked_add_u64(cur, mhd_aln, cur)) return false;
  if (full_ln) {
    out.s1_q_stats_off = cur;
    if (!checked_add_u64(cur, stats_aln, cur)) return false;
    out.s1_k_stats_off = cur;
    if (!checked_add_u64(cur, stats_aln, cur)) return false;
  }
  out.s1_bytes = cur;

  /* Stage 2 (FFN): aliased from offset 0 */
  cur = 0u;
  if (is_gelu) {
    out.s2_x_ln_off = cur;
    if (!checked_add_u64(cur, mc_aln, cur)) return false;
    out.s2_hidden_off = cur;
    if (!checked_add_u64(cur, mhff_aln, cur)) return false;
  } else {
    /*
     * Reserve ffn_out[M, C] disjoint from swiglu_scratch so !has_ln and
     * ffn_res_scale != 1.0f paths are always race-free. Reserve the strict SG
     * upper bound (mc_aln + mhff_aln + c_aln) so workspace_bytes stays valid
     * regardless of M4/SG dispatch or query-before-init ordering.
     */
    uint64_t swiglu_max = 0u;
    if (!checked_add_u64(mc_aln, mhff_aln, swiglu_max) ||
        !checked_add_u64(swiglu_max, c_aln, swiglu_max)) {
      return false;
    }
    out.s2_ffn_out_off = cur;
    if (!checked_add_u64(cur, mc_aln, cur)) return false;
    out.s2_swiglu_sc_off = cur;
    out.s2_swiglu_sc_bytes = swiglu_max;
    if (!checked_add_u64(cur, swiglu_max, cur)) return false;
  }
  out.s2_bytes = cur;
  out.total_bytes = (out.s1_bytes > out.s2_bytes) ? out.s1_bytes : out.s2_bytes;
  out.M = static_cast<uint32_t>(m_u64);
  out.HD = static_cast<uint32_t>(hd_u64);
  return true;
}

/* ------------------------------------------------------------------------- */
/* Dispatch helpers                                                          */
/* ------------------------------------------------------------------------- */
void dispatch_1d_grid_stride(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    uint64_t total_elems) {
  if (total_elems == 0u) return;
  const uint64_t tpg = (pso.maxTotalThreadsPerThreadgroup >= 256u)
      ? 256u
      : static_cast<uint64_t>(pso.maxTotalThreadsPerThreadgroup);
  const uint64_t need = (total_elems + tpg - 1u) / tpg;
  const uint64_t groups = (need < 65535u) ? need : 65535u;
  [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(groups), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(tpg), 1, 1)];
  maybe_concurrent_barrier(enc);
}

void encode_elem_op(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    const AfmMetalSpanV1& a,
    const AfmMetalSpanV1& b_opt,
    bool has_b,
    uint64_t total,
    float scalar) {
  EsmcElemParamsGpu p{};
  p.total = total;
  p.scalar = scalar;
  [enc setComputePipelineState:pso];
  bind_span(enc, a, 0);
  if (has_b) {
    bind_span(enc, b_opt, 1);
    [enc setBytes:&p length:sizeof(p) atIndex:2];
  } else {
    [enc setBytes:&p length:sizeof(p) atIndex:1];
  }
  dispatch_1d_grid_stride(enc, pso, total);
}

AfmMetalStatusV1 encode_layernorm(
    void* encoder_obj,
    uint32_t M,
    uint32_t C,
    uint32_t dtype,
    float eps,
    const AfmMetalSpanV1& x,
    const AfmMetalSpanV1& gamma,
    const AfmMetalSpanV1& beta,
    const AfmMetalSpanV1& out) {
  AfmMetalLayerNormDescV1 d{};
  d.abi_version = AFM_METAL_ABI_VERSION;
  d.struct_size = sizeof(d);
  d.M = M;
  d.C = C;
  d.dtype = dtype;
  d.flags = (beta.buffer != nullptr) ? AFM_METAL_LN_FLAG_HAS_BIAS : 0u;
  d.eps = (eps > 0.0f) ? eps : 1e-5f;
  d.x = x;
  d.gamma = gamma;
  d.beta = beta;
  d.out = out;
  const AfmMetalStatusV1 st = afm_metal_layernorm_v1(encoder_obj, &d);
  if (st == AFM_METAL_OK) maybe_concurrent_barrier_void(encoder_obj);
  return st;
}

} /* namespace */

AfmMetalStatusV1 run_esmc_stack_impl(
    void* mtl_command_encoder,
    const AfmMetalEsmcStackDescV1* desc,
    const AfmMetalEsmcCombineLnOptV1* comb_opt) {
  if (mtl_command_encoder == nullptr || desc == nullptr) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  EsmcWorkspaceLayout layout{};
  if (!compute_esmc_workspace_layout(desc, layout)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (desc->blocks == nullptr) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const char* sfx = dtype_suffix(desc->dtype);
  const uint64_t eb = dtype_elem_bytes(desc->dtype);
  if (sfx == nullptr || eb == 0u) {
    return AFM_METAL_ERR_UNSUPPORTED;
  }

  const bool has_kmask    = (desc->flags & AFM_METAL_ESMC_STACK_FLAG_HAS_KEY_MASK) != 0u;
  const bool has_seqid    = (desc->flags & AFM_METAL_ESMC_STACK_FLAG_HAS_SEQ_ID) != 0u;
  const bool is_causal    = (desc->flags & AFM_METAL_ESMC_STACK_FLAG_CAUSAL) != 0u;
  const bool rope_inter   = (desc->flags & AFM_METAL_ESMC_STACK_FLAG_ROPE_INTERL) != 0u;
  const bool is_gelu      = (desc->flags & AFM_METAL_ESMC_STACK_FLAG_FFN_GELU) != 0u;
  const bool has_final_ln = (desc->flags & AFM_METAL_ESMC_STACK_FLAG_HAS_FINAL_LN) != 0u;
  const bool has_combine  = (desc->flags & AFM_METAL_ESMC_STACK_FLAG_HAS_S_COMBINE) != 0u;

  if (has_kmask && has_seqid) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool has_cos = (desc->cos_buf.buffer != nullptr);
  const bool has_sin = (desc->sin_buf.buffer != nullptr);
  if (has_cos != has_sin) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  const bool do_rope = has_cos && has_sin;
  if (do_rope && (desc->D % 2u) != 0u) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  if (!is_gelu && (desc->C > AFM_METAL_PSWIGLU_MAX_C || desc->H_ff > AFM_METAL_PSWIGLU_MAX_H)) {
    return AFM_METAL_ERR_UNSUPPORTED;
  }

  const uint64_t M = layout.M;
  const uint64_t HD = layout.HD;
  const uint64_t HD3 = 3u * HD;
  const uint64_t C = desc->C;
  const uint64_t H_ff = desc->H_ff;
  const bool has_norm = (desc->norm_kind != AFM_METAL_ESMC_NORM_NONE);
  const bool full_ln = (desc->norm_kind == AFM_METAL_ESMC_NORM_FULL_DIM_LN);
  const bool head_ln = (desc->norm_kind == AFM_METAL_ESMC_NORM_HEAD_LN);
  const bool allow_qk_beta = full_ln || head_ln;
  const uint64_t norm_bytes = (full_ln ? HD : uint64_t(desc->D)) * 4u;
  const uint64_t c_f32_bytes = C * 4u;
  const uint64_t c_bytes = C * eb;
  const uint64_t hd3_bytes = HD3 * eb;
  const uint64_t hff_bytes = H_ff * eb;
  const uint64_t w_qkv_bytes = HD3 * C * eb;
  const uint64_t w_o_bytes = C * HD * eb;
  const uint64_t w_ff_bytes = H_ff * C * eb;
  const uint64_t rope_bytes = uint64_t(desc->L) * uint64_t(desc->D / 2u) * 4u;
  const uint64_t mask_bytes = M * (has_seqid ? 4u : 1u);
  const uint64_t mask_align = has_seqid ? 4u : 1u;
  const uint64_t mc_f32_bytes = M * C * 4u;

  if (comb_opt != nullptr) {
    if (comb_opt->ln_b.buffer != nullptr && comb_opt->ln_g.buffer == nullptr) {
      return AFM_METAL_ERR_INVALID_ARG;
    }
    if (!valid_opt_span(comb_opt->ln_g, false, c_f32_bytes, 4u) ||
        !valid_opt_span(comb_opt->ln_b, false, c_f32_bytes, 4u)) {
      return AFM_METAL_ERR_ALIGNMENT;
    }
    if (!std::isfinite(comb_opt->ln_eps)) {
      return AFM_METAL_ERR_INVALID_ARG;
    }
  }
  const bool comb_has_ln = (comb_opt != nullptr) && (comb_opt->ln_g.buffer != nullptr);
  const bool comb_post_final_ln = (comb_opt != nullptr) && (comb_opt->post_final_ln != 0u);

  if (!valid_span(desc->x_inout, layout.mc_bytes, eb) ||
      !valid_opt_span(desc->cos_buf, do_rope, rope_bytes, 4u) ||
      !valid_opt_span(desc->sin_buf, do_rope, rope_bytes, 4u) ||
      !valid_opt_span(desc->mask_or_seqid, has_kmask || has_seqid, mask_bytes, mask_align) ||
      !valid_opt_span(desc->final_ln_g, has_final_ln, c_f32_bytes, 4u) ||
      !valid_opt_span(desc->final_ln_b, false, c_f32_bytes, 4u) ||
      !valid_opt_span(desc->s_combine_out, has_combine, mc_f32_bytes, 4u)) {
    return AFM_METAL_ERR_ALIGNMENT;
  }

  /* Validate 256B-aligned workspace arena before encoding any commands. */
  if (desc->workspace.buffer == nullptr) {
    return AFM_METAL_ERR_ALIGNMENT;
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
    const uint64_t ws_pad = ws_aligned_off - desc->workspace.offset;
    if (ws_pad > desc->workspace.bytes ||
        (desc->workspace.bytes - ws_pad) < layout.total_bytes) {
      return AFM_METAL_ERR_OOM_PREFLIGHT;
    }
  }
  const AfmMetalSpanV1 arena{desc->workspace.buffer, ws_aligned_off, layout.total_bytes};

  if (spans_overlap(desc->workspace, desc->x_inout) ||
      (do_rope && spans_overlap(desc->workspace, desc->cos_buf)) ||
      (do_rope && spans_overlap(desc->workspace, desc->sin_buf)) ||
      ((has_kmask || has_seqid) && spans_overlap(desc->workspace, desc->mask_or_seqid)) ||
      (has_combine && spans_overlap(desc->workspace, desc->s_combine_out)) ||
      (has_combine && spans_overlap(desc->x_inout, desc->s_combine_out)) ||
      (comb_has_ln && spans_overlap(desc->workspace, comb_opt->ln_g)) ||
      (comb_has_ln && spans_overlap(desc->workspace, comb_opt->ln_b)) ||
      (comb_has_ln && has_combine && spans_overlap(desc->s_combine_out, comb_opt->ln_g)) ||
      (comb_has_ln && has_combine && spans_overlap(desc->s_combine_out, comb_opt->ln_b))) {
    return AFM_METAL_ERR_INVALID_ARG;
  }

  /* Validate every block descriptor upfront so errors never leave partial writes. */
  bool any_need_res_add = false;
  for (uint32_t i = 0u; i < desc->n_blocks; ++i) {
    const AfmMetalEsmcBlockV1& blk = desc->blocks[i];
    if (!std::isfinite(blk.attn_res_scale) || !std::isfinite(blk.ffn_res_scale)) {
      return AFM_METAL_ERR_INVALID_ARG;
    }
    if (has_combine && !std::isfinite(blk.s_combine_weight)) {
      return AFM_METAL_ERR_INVALID_ARG;
    }
    if (!valid_opt_span(blk.attn_ln_g, false, c_f32_bytes, 4u) ||
        !valid_opt_span(blk.attn_ln_b, false, c_f32_bytes, 4u) ||
        !valid_span(blk.w_qkv, w_qkv_bytes, eb) ||
        !valid_opt_span(blk.b_qkv, false, hd3_bytes, eb) ||
        !valid_opt_span(blk.q_norm_g, has_norm, norm_bytes, 4u) ||
        !valid_opt_span(blk.k_norm_g, has_norm, norm_bytes, 4u) ||
        !valid_opt_span(blk.q_norm_b, false, allow_qk_beta ? norm_bytes : 0u, 4u) ||
        !valid_opt_span(blk.k_norm_b, false, allow_qk_beta ? norm_bytes : 0u, 4u) ||
        !valid_span(blk.w_o, w_o_bytes, eb) ||
        !valid_opt_span(blk.b_o, false, c_bytes, eb) ||
        !valid_opt_span(blk.ffn_ln_g, false, c_f32_bytes, 4u) ||
        !valid_opt_span(blk.ffn_ln_b, false, c_f32_bytes, 4u) ||
        !valid_span(blk.w_gate_or_1, w_ff_bytes, eb) ||
        !valid_span(blk.w_down_or_2, w_ff_bytes, eb)) {
      return AFM_METAL_ERR_ALIGNMENT;
    }
    if (is_gelu) {
      if (!valid_opt_span(blk.b_1, false, hff_bytes, eb) ||
          !valid_opt_span(blk.b_down_or_2, false, c_bytes, eb)) {
        return AFM_METAL_ERR_ALIGNMENT;
      }
    } else {
      if (!valid_span(blk.w_val, w_ff_bytes, eb) ||
          !valid_opt_span(blk.b_down_or_2, false, c_f32_bytes, 4u)) {
        return AFM_METAL_ERR_ALIGNMENT;
      }
      const float eff_ffn_scale = (blk.ffn_res_scale != 0.0f) ? blk.ffn_res_scale : 1.0f;
      if (blk.ffn_ln_g.buffer == nullptr || eff_ffn_scale != 1.0f) {
        any_need_res_add = true;
      }
    }
  }
  if (has_combine && !std::isfinite(desc->s_combine_w0)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }

  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_command_encoder;
  id<MTLDevice> dev = enc.device;
  if (dev == nil) {
    return AFM_METAL_ERR_NO_DEVICE;
  }

  /* Resolve required portable helper pipelines once per stack call. */
  id<MTLComputePipelineState> split_pso =
      get_helper_pso(dev, std::string(do_rope ? "afm_esmc_split_qkv_norm_rope_"
                                              : "afm_esmc_split_qkv_") + sfx);
  if (split_pso == nil) return AFM_METAL_ERR_COMPILE;

  id<MTLComputePipelineState> qkv_stats_pso = nil;
  id<MTLComputePipelineState> m4_attn_pso =
      try_get_m4_attn_pso(dev, desc->dtype, desc->D);
  if (full_ln && (do_rope || m4_attn_pso != nil)) {
    qkv_stats_pso = get_helper_pso(dev, std::string("afm_esmc_qkv_ln_stats_") + sfx);
    if (qkv_stats_pso == nil) return AFM_METAL_ERR_COMPILE;
  }

  id<MTLComputePipelineState> gelu_pso = nil;
  if (is_gelu) {
    gelu_pso = get_helper_pso(dev, std::string("afm_esmc_gelu_") + sfx);
    if (gelu_pso == nil) return AFM_METAL_ERR_COMPILE;
  }

  id<MTLComputePipelineState> res_add_pso = nil;
  if (any_need_res_add) {
    res_add_pso = get_helper_pso(dev, std::string("afm_esmc_res_add_") + sfx);
    if (res_add_pso == nil) return AFM_METAL_ERR_COMPILE;
  }

  id<MTLComputePipelineState> comb_init_pso = nil;
  id<MTLComputePipelineState> comb_acc_pso = nil;
  if (has_combine) {
    comb_init_pso = get_helper_pso(dev, std::string("afm_esmc_s_combine_init_") + sfx);
    comb_acc_pso = get_helper_pso(dev, std::string("afm_esmc_s_combine_acc_") + sfx);
    if (comb_init_pso == nil || comb_acc_pso == nil) return AFM_METAL_ERR_COMPILE;
  }

  const float eff_eps = (desc->eps > 0.0f) ? desc->eps : 1e-5f;
  const float comb_ln_eps = (comb_opt != nullptr && comb_opt->ln_eps > 0.0f)
      ? comb_opt->ln_eps
      : eff_eps;
  const float eff_scale = (desc->scale != 0.0f)
      ? desc->scale
      : (1.0f / std::sqrt(static_cast<float>(desc->D)));

  /* Pre-sliced stage-aliased spans inside caller workspace. */
  const AfmMetalSpanV1 s1_x_ln     = slice_arena(arena, layout.s1_x_ln_off,     layout.mc_bytes);
  const AfmMetalSpanV1 s1_qkv      = slice_arena(arena, layout.s1_qkv_off,      layout.m3hd_bytes);
  const AfmMetalSpanV1 s1_q        = slice_arena(arena, layout.s1_q_off,        layout.mhd_bytes);
  const AfmMetalSpanV1 s1_k        = slice_arena(arena, layout.s1_k_off,        layout.mhd_bytes);
  const AfmMetalSpanV1 s1_v        = slice_arena(arena, layout.s1_v_off,        layout.mhd_bytes);
  const AfmMetalSpanV1 s1_attn_out = slice_arena(arena, layout.s1_attn_out_off, layout.mhd_bytes);
  const AfmMetalSpanV1 s1_q_stats  = full_ln
      ? slice_arena(arena, layout.s1_q_stats_off, layout.stats_bytes)
      : AfmMetalSpanV1{};
  const AfmMetalSpanV1 s1_k_stats  = full_ln
      ? slice_arena(arena, layout.s1_k_stats_off, layout.stats_bytes)
      : AfmMetalSpanV1{};

  /* s2_x_ln sits at arena offset 0 (size mc_bytes) for both GELU and SwiGLU layouts. */
  const AfmMetalSpanV1 s2_x_ln     = slice_arena(arena, layout.s2_x_ln_off,     layout.mc_bytes);
  const AfmMetalSpanV1 s2_hidden   = slice_arena(arena, layout.s2_hidden_off,   layout.mhff_bytes);
  const AfmMetalSpanV1 s2_ffn_out  = slice_arena(arena, layout.s2_ffn_out_off,  layout.mc_bytes);
  const AfmMetalSpanV1 s2_swiglu_sc =
      slice_arena(arena, layout.s2_swiglu_sc_off, layout.s2_swiglu_sc_bytes);

  auto emit_combine = [&](bool is_init, float weight) -> AfmMetalStatusV1 {
    if (is_init) {
      if (comb_has_ln && weight != 0.0f) {
        const AfmMetalStatusV1 st = encode_layernorm(
            mtl_command_encoder, layout.M, desc->C, desc->dtype,
            comb_ln_eps, desc->x_inout, comb_opt->ln_g, comb_opt->ln_b, s2_x_ln);
        if (st != AFM_METAL_OK) return st;
        encode_elem_op(enc, comb_init_pso, s2_x_ln, desc->s_combine_out, true, M * C, weight);
      } else {
        encode_elem_op(enc, comb_init_pso, desc->x_inout, desc->s_combine_out, true, M * C, weight);
      }
      return AFM_METAL_OK;
    }
    if (weight == 0.0f) return AFM_METAL_OK;
    if (comb_has_ln) {
      const AfmMetalStatusV1 st = encode_layernorm(
          mtl_command_encoder, layout.M, desc->C, desc->dtype,
          comb_ln_eps, desc->x_inout, comb_opt->ln_g, comb_opt->ln_b, s2_x_ln);
      if (st != AFM_METAL_OK) return st;
      encode_elem_op(enc, comb_acc_pso, s2_x_ln, desc->s_combine_out, true, M * C, weight);
    } else {
      encode_elem_op(enc, comb_acc_pso, desc->x_inout, desc->s_combine_out, true, M * C, weight);
    }
    return AFM_METAL_OK;
  };

  /* Streaming s_combine initialization: s_combine_out = w0 * float([LN](x_in)). */
  if (has_combine) {
    const AfmMetalStatusV1 st = emit_combine(/*is_init=*/true, desc->s_combine_w0);
    if (st != AFM_METAL_OK) return st;
  }

  /* Translate stack attention flags to AfmMetalEsmcAttnDescV1 / EsmcAttnParamsGpu flags. */
  const uint32_t base_attn_flags =
      (is_causal ? AFM_METAL_ESMC_FLAG_CAUSAL : 0u) |
      (has_kmask ? AFM_METAL_ESMC_FLAG_HAS_KEY_MASK_U8 : 0u) |
      (has_seqid ? AFM_METAL_ESMC_FLAG_HAS_SEQ_ID_I32 : 0u);

  const uint64_t total_hd = M * HD;
  const uint64_t total_blh = M * uint64_t(desc->H);

  /* Main N-block loop executed entirely on the SAME borrowed command encoder. */
  for (uint32_t i = 0u; i < desc->n_blocks; ++i) {
    const AfmMetalEsmcBlockV1& blk = desc->blocks[i];
    AfmMetalStatusV1 st = AFM_METAL_OK;

    /* 1. Pre-attention LayerNorm (if attn_ln_g provided). */
    const bool has_attn_ln = (blk.attn_ln_g.buffer != nullptr);
    const AfmMetalSpanV1 qkv_in = has_attn_ln ? s1_x_ln : desc->x_inout;
    if (has_attn_ln) {
      st = encode_layernorm(mtl_command_encoder, layout.M, desc->C, desc->dtype,
                            eff_eps, desc->x_inout, blk.attn_ln_g, blk.attn_ln_b, s1_x_ln);
      if (st != AFM_METAL_OK) return st;
    }

    /* 2. Fused QKV GEMM: qkv = qkv_in @ w_qkv^T + b_qkv?. */
    {
      AfmMetalGemmDescV1 g{};
      g.struct_bytes = sizeof(g);
      g.version = AFM_METAL_VERSION;
      g.dtype = desc->dtype;
      g.flags = (blk.b_qkv.buffer != nullptr) ? AFM_METAL_GEMM_FLAG_HAS_BIAS : 0u;
      g.M = layout.M;
      g.N = static_cast<uint32_t>(HD3);
      g.K = desc->C;
      g.eps = eff_eps;
      g.alpha = 1.0f;
      g.x = qkv_in;
      g.w = blk.w_qkv;
      g.bias = blk.b_qkv;
      g.out = s1_qkv;
      st = afm_metal_gemm_v1(mtl_command_encoder, &g);
      if (st != AFM_METAL_OK) return st;
      maybe_concurrent_barrier(enc);
    }

    /* 3. Split QKV -> Q, K, V [B, L, H, D] (fusing QK-LN + cos/sin RoPE when supplied). */
    const bool has_q_beta = allow_qk_beta && (blk.q_norm_b.buffer != nullptr);
    const bool has_k_beta = allow_qk_beta && (blk.k_norm_b.buffer != nullptr);
    {
      EsmcSplitParamsGpu sp{};
      sp.total_hd_elems = total_hd;
      sp.M = layout.M;
      sp.B = desc->B;
      sp.L = desc->L;
      sp.H = desc->H;
      sp.D = desc->D;
      sp.norm_kind = desc->norm_kind;
      sp.flags = (rope_inter ? 1u : 0u) |
                 (has_q_beta ? 2u : 0u) |
                 (has_k_beta ? 4u : 0u) |
                 (do_rope ? 8u : 0u);
      sp.eps = eff_eps;

      if (full_ln && (do_rope || m4_attn_pso != nil)) {
        const NSUInteger groups = static_cast<NSUInteger>(M < 65535u ? M : 65535u);
        [enc setComputePipelineState:qkv_stats_pso];
        bind_span(enc, s1_qkv, 0);
        bind_span(enc, s1_q_stats, 1);
        bind_span(enc, s1_k_stats, 2);
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        maybe_concurrent_barrier(enc);
      }

      if (do_rope) {
        const uint64_t need_groups = (total_blh + 3u) / 4u;
        const NSUInteger groups = static_cast<NSUInteger>(need_groups < 65535u ? need_groups : 65535u);
        [enc setComputePipelineState:split_pso];
        bind_span(enc, s1_qkv, 0);
        bind_span_or_dummy(enc, dev, has_norm ? blk.q_norm_g : AfmMetalSpanV1{}, 1);
        bind_span_or_dummy(enc, dev, has_norm ? blk.k_norm_g : AfmMetalSpanV1{}, 2);
        bind_span_or_dummy(enc, dev, has_q_beta ? blk.q_norm_b : AfmMetalSpanV1{}, 3);
        bind_span_or_dummy(enc, dev, has_k_beta ? blk.k_norm_b : AfmMetalSpanV1{}, 4);
        bind_span_or_dummy(enc, dev, full_ln ? s1_q_stats : AfmMetalSpanV1{}, 5);
        bind_span_or_dummy(enc, dev, full_ln ? s1_k_stats : AfmMetalSpanV1{}, 6);
        bind_span(enc, desc->cos_buf, 7);
        bind_span(enc, desc->sin_buf, 8);
        bind_span(enc, s1_q, 9);
        bind_span(enc, s1_k, 10);
        bind_span(enc, s1_v, 11);
        [enc setBytes:&sp length:sizeof(sp) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        maybe_concurrent_barrier(enc);
      } else {
        [enc setComputePipelineState:split_pso];
        bind_span(enc, s1_qkv, 0);
        bind_span(enc, s1_q, 1);
        bind_span(enc, s1_k, 2);
        bind_span(enc, s1_v, 3);
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        dispatch_1d_grid_stride(enc, split_pso, total_hd);
      }
    }

    /* 4. Self-Attention: Metal 4 matmul2d (Apple10 BF16/FP16 D in {64,128}) or portable fallback. */
    const uint32_t attn_norm_kind = do_rope ? AFM_METAL_ESMC_NORM_NONE : desc->norm_kind;
    if (m4_attn_pso != nil) {
      EsmcAttnParamsGpu ap{};
      ap.B = desc->B;
      ap.L = desc->L;
      ap.H = desc->H;
      ap.D = desc->D;
      ap.norm_kind = attn_norm_kind;
      ap.flags = base_attn_flags;
      ap.scale = eff_scale;
      ap.inv_log_base = 0.0f;
      ap.eps = eff_eps;
      ap.extra_flags = (!do_rope && has_q_beta ? 1u : 0u) |
                       (!do_rope && has_k_beta ? 2u : 0u);

      const bool attn_has_norm = (attn_norm_kind != AFM_METAL_ESMC_NORM_NONE);
      [enc setComputePipelineState:m4_attn_pso];
      bind_span(enc, s1_q, 0);
      bind_span(enc, s1_k, 1);
      bind_span(enc, s1_v, 2);
      bind_span_or_dummy(enc, dev, attn_has_norm ? blk.q_norm_g : AfmMetalSpanV1{}, 3);
      bind_span_or_dummy(enc, dev, attn_has_norm ? blk.k_norm_g : AfmMetalSpanV1{}, 4);
      bind_span_or_dummy(enc, dev, (!do_rope && has_q_beta) ? blk.q_norm_b : AfmMetalSpanV1{}, 5);
      bind_span_or_dummy(enc, dev, (!do_rope && has_k_beta) ? blk.k_norm_b : AfmMetalSpanV1{}, 6);
      bind_span_or_dummy(enc, dev, has_kmask ? desc->mask_or_seqid : AfmMetalSpanV1{}, 7);
      bind_span_or_dummy(enc, dev, has_seqid ? desc->mask_or_seqid : AfmMetalSpanV1{}, 8);
      bind_span_or_dummy(enc, dev, (!do_rope && full_ln) ? s1_q_stats : AfmMetalSpanV1{}, 9);
      bind_span_or_dummy(enc, dev, (!do_rope && full_ln) ? s1_k_stats : AfmMetalSpanV1{}, 10);
      bind_span(enc, s1_attn_out, 11);
      bind_span_or_dummy(enc, dev, AfmMetalSpanV1{}, 12);
      [enc setBytes:&ap length:sizeof(ap) atIndex:13];
      const NSUInteger q_tiles = (NSUInteger(desc->L) + 31u) / 32u;
      const NSUInteger bh = NSUInteger(desc->B) * NSUInteger(desc->H);
      [enc dispatchThreadgroups:MTLSizeMake(q_tiles, bh, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      maybe_concurrent_barrier(enc);
    } else {
      AfmMetalEsmcAttnDescV1 ad{};
      ad.struct_bytes = sizeof(ad);
      ad.version = AFM_METAL_VERSION;
      ad.dtype = desc->dtype;
      ad.flags = base_attn_flags;
      ad.B = desc->B;
      ad.L = desc->L;
      ad.H = desc->H;
      ad.D = desc->D;
      ad.norm_kind = attn_norm_kind;
      ad.scale = eff_scale;
      ad.rope_base = 10000.0f;
      ad.eps = eff_eps;
      ad.q = s1_q;
      ad.k = s1_k;
      ad.v = s1_v;
      if (attn_norm_kind != AFM_METAL_ESMC_NORM_NONE) {
        ad.q_norm_gamma = blk.q_norm_g;
        ad.k_norm_gamma = blk.k_norm_g;
        ad.q_norm_beta = has_q_beta ? blk.q_norm_b : AfmMetalSpanV1{};
        ad.k_norm_beta = has_k_beta ? blk.k_norm_b : AfmMetalSpanV1{};
      }
      ad.mask_or_seqid = (has_kmask || has_seqid) ? desc->mask_or_seqid : AfmMetalSpanV1{};
      ad.q_stats = (!do_rope && full_ln) ? s1_q_stats : AfmMetalSpanV1{};
      ad.k_stats = (!do_rope && full_ln) ? s1_k_stats : AfmMetalSpanV1{};
      ad.out = s1_attn_out;
      st = afm_metal_esmc_attn_v1(mtl_command_encoder, &ad);
      if (st != AFM_METAL_OK) return st;
      maybe_concurrent_barrier(enc);
    }

    /* 5. Output projection + scaled residual: x_inout += attn_res_scale * (attn_out @ w_o^T + b_o?). */
    {
      const float eff_attn_scale = (blk.attn_res_scale != 0.0f) ? blk.attn_res_scale : 1.0f;
      AfmMetalGemmDescV1 g{};
      g.struct_bytes = sizeof(g);
      g.version = AFM_METAL_VERSION;
      g.dtype = desc->dtype;
      g.flags = AFM_METAL_GEMM_FLAG_HAS_RESIDUAL |
                ((blk.b_o.buffer != nullptr) ? AFM_METAL_GEMM_FLAG_HAS_BIAS : 0u);
      g.M = layout.M;
      g.N = desc->C;
      g.K = static_cast<uint32_t>(HD);
      g.eps = eff_eps;
      g.alpha = eff_attn_scale;
      g.x = s1_attn_out;
      g.w = blk.w_o;
      g.bias = blk.b_o;
      g.residual = desc->x_inout;
      g.out = desc->x_inout;
      st = afm_metal_gemm_v1(mtl_command_encoder, &g);
      if (st != AFM_METAL_OK) return st;
      maybe_concurrent_barrier(enc);
    }

    /* 6. FFN: SwiGLU (ESM-C/ESM3) or exact ERF GELU (ESM2). */
    const bool has_ffn_ln = (blk.ffn_ln_g.buffer != nullptr);
    const float eff_ffn_scale = (blk.ffn_res_scale != 0.0f) ? blk.ffn_res_scale : 1.0f;
    if (is_gelu) {
      const AfmMetalSpanV1 ffn_in = has_ffn_ln ? s2_x_ln : desc->x_inout;
      if (has_ffn_ln) {
        st = encode_layernorm(mtl_command_encoder, layout.M, desc->C, desc->dtype,
                              eff_eps, desc->x_inout, blk.ffn_ln_g, blk.ffn_ln_b, s2_x_ln);
        if (st != AFM_METAL_OK) return st;
      }
      {
        AfmMetalGemmDescV1 g1{};
        g1.struct_bytes = sizeof(g1);
        g1.version = AFM_METAL_VERSION;
        g1.dtype = desc->dtype;
        g1.flags = (blk.b_1.buffer != nullptr) ? AFM_METAL_GEMM_FLAG_HAS_BIAS : 0u;
        g1.M = layout.M;
        g1.N = desc->H_ff;
        g1.K = desc->C;
        g1.eps = eff_eps;
        g1.alpha = 1.0f;
        g1.x = ffn_in;
        g1.w = blk.w_gate_or_1;
        g1.bias = blk.b_1;
        g1.out = s2_hidden;
        st = afm_metal_gemm_v1(mtl_command_encoder, &g1);
        if (st != AFM_METAL_OK) return st;
        maybe_concurrent_barrier(enc);
      }
      encode_elem_op(enc, gelu_pso, s2_hidden, AfmMetalSpanV1{}, false, M * H_ff, 0.0f);
      {
        AfmMetalGemmDescV1 g2{};
        g2.struct_bytes = sizeof(g2);
        g2.version = AFM_METAL_VERSION;
        g2.dtype = desc->dtype;
        g2.flags = AFM_METAL_GEMM_FLAG_HAS_RESIDUAL |
                   ((blk.b_down_or_2.buffer != nullptr) ? AFM_METAL_GEMM_FLAG_HAS_BIAS : 0u);
        g2.M = layout.M;
        g2.N = desc->C;
        g2.K = desc->H_ff;
        g2.eps = eff_eps;
        g2.alpha = eff_ffn_scale;
        g2.x = s2_hidden;
        g2.w = blk.w_down_or_2;
        g2.bias = blk.b_down_or_2;
        g2.residual = desc->x_inout;
        g2.out = desc->x_inout;
        st = afm_metal_gemm_v1(mtl_command_encoder, &g2);
        if (st != AFM_METAL_OK) return st;
        maybe_concurrent_barrier(enc);
      }
    } else {
      const bool fused_res_ok = has_ffn_ln && (eff_ffn_scale == 1.0f);
      AfmMetalPairSwigluDescV1 sw{};
      sw.struct_bytes = sizeof(sw);
      sw.version = AFM_METAL_VERSION;
      sw.dtype = desc->dtype;
      sw.flags = (has_ffn_ln ? AFM_METAL_PSWIGLU_FLAG_HAS_LN : 0u) |
                 ((has_ffn_ln && blk.ffn_ln_b.buffer != nullptr)
                      ? AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS : 0u) |
                 ((blk.b_down_or_2.buffer != nullptr)
                      ? AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN : 0u) |
                 (fused_res_ok ? AFM_METAL_PSWIGLU_FLAG_HAS_RESIDUAL : 0u);
      sw.M = layout.M;
      sw.C = desc->C;
      sw.H = desc->H_ff;
      sw.eps = eff_eps;
      sw.x = desc->x_inout;
      sw.ln_gamma = has_ffn_ln ? blk.ffn_ln_g : AfmMetalSpanV1{};
      sw.ln_beta = (has_ffn_ln && blk.ffn_ln_b.buffer != nullptr) ? blk.ffn_ln_b : AfmMetalSpanV1{};
      sw.w_gate = blk.w_gate_or_1;
      sw.w_value = blk.w_val;
      sw.w_down = blk.w_down_or_2;
      sw.b_down = blk.b_down_or_2;
      sw.residual = fused_res_ok ? desc->x_inout : AfmMetalSpanV1{};
      sw.out = fused_res_ok ? desc->x_inout : s2_ffn_out;
      sw.scratch = s2_swiglu_sc;
      st = afm_metal_pair_swiglu_v1(mtl_command_encoder, &sw);
      if (st != AFM_METAL_OK) return st;
      maybe_concurrent_barrier(enc);

      if (!fused_res_ok) {
        encode_elem_op(enc, res_add_pso, desc->x_inout, s2_ffn_out, true,
                       M * C, eff_ffn_scale);
      }
    }

    /* 7. Streaming FP32 s_combine accumulation (optionally post-LN and/or deferred past final_ln). */
    if (has_combine && !(comb_post_final_ln && has_final_ln && (i + 1u == desc->n_blocks))) {
      st = emit_combine(/*is_init=*/false, blk.s_combine_weight);
      if (st != AFM_METAL_OK) return st;
    }
  }

  /* Optional final LayerNorm in-place on x_inout. */
  if (has_final_ln) {
    const AfmMetalStatusV1 st = encode_layernorm(
        mtl_command_encoder, layout.M, desc->C, desc->dtype,
        eff_eps, desc->x_inout, desc->final_ln_g, desc->final_ln_b,
        desc->x_inout);
    if (st != AFM_METAL_OK) return st;
  }
  /* Deferred final-layer combine after final_ln when post_final_ln is enabled. */
  if (has_combine && comb_post_final_ln && has_final_ln && desc->n_blocks > 0u) {
    return emit_combine(/*is_init=*/false, desc->blocks[desc->n_blocks - 1u].s_combine_weight);
  }
  return AFM_METAL_OK;
}

extern "C" {

uint64_t afm_metal_esmc_workspace_bytes_v1(const AfmMetalEsmcStackDescV1* desc) {
  EsmcWorkspaceLayout layout{};
  if (!compute_esmc_workspace_layout(desc, layout)) return 0u;
  return layout.total_bytes;
}

AfmMetalStatusV1 afm_metal_esmc_stack_v1(
    void* mtl_command_encoder,
    const AfmMetalEsmcStackDescV1* desc) {
  return run_esmc_stack_impl(mtl_command_encoder, desc, nullptr);
}

AfmMetalStatusV1 afm_metal_esmc_stack_combine_ln_v1(
    void* mtl_command_encoder,
    const AfmMetalEsmcStackDescV1* desc,
    const AfmMetalEsmcCombineLnOptV1* combine_ln_opt) {
  if (combine_ln_opt != nullptr &&
      (combine_ln_opt->struct_size != sizeof(AfmMetalEsmcCombineLnOptV1) ||
       combine_ln_opt->post_final_ln > 1u)) {
    return AFM_METAL_ERR_INVALID_ARG;
  }
  return run_esmc_stack_impl(mtl_command_encoder, desc, combine_ln_opt);
}

} /* extern "C" */
