// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Metal 4 (MSL 4.0 / Apple10) cooperative-tensor ESM-C / ESM2 / ESM3 FlashAttn
// kernels (100% self-contained MSL 4.0, no local #include directives):
//   - afm_esmc_attn_m4_bf16
//   - afm_esmc_attn_m4_f16
//
// Drop-in buffer layout (slots 0..13) and EsmcAttnParamsGpu (40 bytes) matching
// afm_metal_kernels.metal's afm_esmc_attn_fwd_* / afm_esmc_attn_sg64_*.
//
// Supported head dims: D in {64, 128} (BQ = 32, BK = 32, QS = 8, TG = (128, 1, 1)).
// Threadgroup memory (D=128, BF16/FP16):
//   q_tg[32*128]*2 + k_tg[32*128]*2 + v_tg[32*128]*2 + p_tg[32*32]*2
//   + c_tg[32]*4 + m_tg[32]*4 + l_tg[32]*4 + k_active_tg[32]*4
//   + inv_f_tg[64]*4 + q_sids_tg[32]*4 + k_sids_tg[32]*4
//   = 27,648 bytes (27.0 KiB <= 28 KiB).
//
// Safety invariants:
//   - ZERO `device const T*` inside metal::tensor<...> (all tensor views are
//     non-const threadgroup T / threadgroup float).
//   - Exact `0 * NaN` mask sanitization: masked/tail K and V rows are zeroed
//     before matmul2d, never reading masked K/V/stats.
//   - All-masked query rows emit finite 0.0f and -INFINITY LSE.
//   - Exact two-pass FP32 QK-LN (HEAD_LN / FULL_DIM_LN) and FP32 HEAD_RMS,
//     respecting optional q_beta/k_beta (extra_flags bits 0 and 1).
//   - Split-half AND interleaved RoPE via register-only simd_shuffle_xor(v, 1u).
//   - Race-free row-reduction transfer via cooperative_tensor::store into rank-1
//     threadgroup tensors (matches live-verified afm_attn_m4.metal).

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ---------------------------------------------------------------------------
// ABI parameter struct (exact 40 bytes, matches afm_metal_core.mm EsmcAttnParamsGpu)
// ---------------------------------------------------------------------------
struct EsmcAttnParamsGpu {
    uint32_t B;
    uint32_t L;
    uint32_t H;
    uint32_t D;
    uint32_t norm_kind;    // 0: NONE, 1: HEAD_RMS, 2: FULL_DIM_LN, 3: HEAD_LN
    uint32_t flags;        // bit0: ROPE, bit1: ROPE_INTERLEAVED, bit2: CAUSAL,
                           // bit3: HAS_KEY_MASK_U8, bit4: HAS_SEQ_ID_I32, bit5: WRITE_LSE
    float    scale;        // 0.0f => 1.0f / sqrt(D)
    float    inv_log_base; // -log(rope_base) * 2.0f / D
    float    eps;
    uint32_t extra_flags;  // bit0: has_q_beta, bit1: has_k_beta
};
static_assert(sizeof(EsmcAttnParamsGpu) == 40u, "EsmcAttnParamsGpu must be 40 bytes");

constant uint32_t kEsmcNormNone      = 0u;
constant uint32_t kEsmcNormHeadRms   = 1u;
constant uint32_t kEsmcNormFullDimLn = 2u;
constant uint32_t kEsmcNormHeadLn    = 3u;

constant uint32_t kEsmcFlagRope          = (1u << 0);
constant uint32_t kEsmcFlagRopeInterl    = (1u << 1);
constant uint32_t kEsmcFlagCausal        = (1u << 2);
constant uint32_t kEsmcFlagHasKeyMaskU8  = (1u << 3);
constant uint32_t kEsmcFlagHasSeqIdI32   = (1u << 4);
constant uint32_t kEsmcFlagWriteLse      = (1u << 5);

constant uint32_t kEsmcExtraHasQBeta     = (1u << 0);
constant uint32_t kEsmcExtraHasKBeta     = (1u << 1);

constant float kEsmcLog2e = 1.4426950408889634f;
constant float kEsmcLn2   = 0.6931471805599453f;

inline uint32_t afm_esmc_m4_udiv(uint32_t n, uint32_t d) {
    if (n < 16777216u && d < 16777216u && d > 0u) {
        uint32_t q = uint32_t(float(n) * (1.0f / float(d)));
        while (q * d > n) --q;
        while (n - q * d >= d) ++q;
        return q;
    }
    return n / d;
}

// Register-only interleaved RoPE pair rotation across lane ^ 1 (uniform row guard).
inline void afm_esmc_rope_interl_lane(
    thread float& v,
    uint32_t pos,
    uint32_t lane,
    uint32_t freq_offset,
    threadgroup const float* inv_f_tg)
{
    const float other = simd_shuffle_xor(v, 1u);
    const float freq = float(pos) * inv_f_tg[(lane >> 1u) + freq_offset];
    const float cs = cos(freq);
    const float sn = sin(freq);
    const bool is_odd = (lane & 1u) != 0u;
    v = is_odd ? (other * sn + v * cs) : (v * cs - other * sn);
}

// Stage one row of Q or K (D = 64: 2 elems/lane) with optional QK-LN/RMSNorm + RoPE.
// Caller guarantees all 32 lanes in this simdgroup share the same row_idx / uniformity.
template <typename T>
inline void afm_esmc_stage_qk_d64(
    device const T* src,
    device const float* gamma,
    device const float* beta,
    device const float* stats,
    threadgroup T* dst_row,
    threadgroup const float* inv_f_tg,
    ulong row_off,
    uint32_t b,
    uint32_t pos,
    uint32_t h,
    uint32_t L,
    uint32_t norm_kind,
    bool has_beta,
    bool do_rope,
    bool rope_inter,
    float eps,
    uint32_t lane)
{
    float v0 = float(src[row_off + lane]);
    float v1 = float(src[row_off + lane + 32u]);

    if (norm_kind == kEsmcNormHeadRms || norm_kind == kEsmcNormHeadLn) {
        float mean = 0.0f;
        float d0 = v0;
        float d1 = v1;
        if (norm_kind == kEsmcNormHeadLn) {
            mean = simd_sum(v0 + v1) * (1.0f / 64.0f);
            d0 = v0 - mean;
            d1 = v1 - mean;
        }
        const float rstd = rsqrt(simd_sum(d0 * d0 + d1 * d1) * (1.0f / 64.0f) + eps);
        v0 = d0 * rstd * gamma[lane];
        v1 = d1 * rstd * gamma[lane + 32u];
        if (norm_kind == kEsmcNormHeadLn && has_beta) {
            v0 += beta[lane];
            v1 += beta[lane + 32u];
        }
    } else if (norm_kind == kEsmcNormFullDimLn) {
        const ulong bl = ulong(b) * ulong(L) + ulong(pos);
        const float mean = stats[bl * 2u + 0u];
        const float rstd = stats[bl * 2u + 1u];
        const uint32_t hd0 = h * 64u + lane;
        v0 = (v0 - mean) * rstd * gamma[hd0];
        v1 = (v1 - mean) * rstd * gamma[hd0 + 32u];
        if (has_beta) {
            v0 += beta[hd0];
            v1 += beta[hd0 + 32u];
        }
    }

    if (do_rope) {
        if (!rope_inter) {
            const float freq = float(pos) * inv_f_tg[lane];
            const float cs = cos(freq);
            const float sn = sin(freq);
            const float r0 = v0 * cs - v1 * sn;
            const float r1 = v0 * sn + v1 * cs;
            v0 = r0;
            v1 = r1;
        } else {
            afm_esmc_rope_interl_lane(v0, pos, lane, 0u, inv_f_tg);
            afm_esmc_rope_interl_lane(v1, pos, lane, 16u, inv_f_tg);
        }
    }

    dst_row[lane] = T(v0);
    dst_row[lane + 32u] = T(v1);
}

// Stage one row of Q or K (D = 128: 4 elems/lane) with optional QK-LN/RMSNorm + RoPE.
template <typename T>
inline void afm_esmc_stage_qk_d128(
    device const T* src,
    device const float* gamma,
    device const float* beta,
    device const float* stats,
    threadgroup T* dst_row,
    threadgroup const float* inv_f_tg,
    ulong row_off,
    uint32_t b,
    uint32_t pos,
    uint32_t h,
    uint32_t L,
    uint32_t norm_kind,
    bool has_beta,
    bool do_rope,
    bool rope_inter,
    float eps,
    uint32_t lane)
{
    float v0 = float(src[row_off + lane]);
    float v1 = float(src[row_off + lane + 32u]);
    float v2 = float(src[row_off + lane + 64u]);
    float v3 = float(src[row_off + lane + 96u]);

    if (norm_kind == kEsmcNormHeadRms || norm_kind == kEsmcNormHeadLn) {
        float mean = 0.0f;
        float d0 = v0, d1 = v1, d2 = v2, d3 = v3;
        if (norm_kind == kEsmcNormHeadLn) {
            mean = simd_sum((v0 + v1) + (v2 + v3)) * (1.0f / 128.0f);
            d0 = v0 - mean;
            d1 = v1 - mean;
            d2 = v2 - mean;
            d3 = v3 - mean;
        }
        const float ss = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        const float rstd = rsqrt(simd_sum(ss) * (1.0f / 128.0f) + eps);
        v0 = d0 * rstd * gamma[lane];
        v1 = d1 * rstd * gamma[lane + 32u];
        v2 = d2 * rstd * gamma[lane + 64u];
        v3 = d3 * rstd * gamma[lane + 96u];
        if (norm_kind == kEsmcNormHeadLn && has_beta) {
            v0 += beta[lane];
            v1 += beta[lane + 32u];
            v2 += beta[lane + 64u];
            v3 += beta[lane + 96u];
        }
    } else if (norm_kind == kEsmcNormFullDimLn) {
        const ulong bl = ulong(b) * ulong(L) + ulong(pos);
        const float mean = stats[bl * 2u + 0u];
        const float rstd = stats[bl * 2u + 1u];
        const uint32_t hd0 = h * 128u + lane;
        v0 = (v0 - mean) * rstd * gamma[hd0];
        v1 = (v1 - mean) * rstd * gamma[hd0 + 32u];
        v2 = (v2 - mean) * rstd * gamma[hd0 + 64u];
        v3 = (v3 - mean) * rstd * gamma[hd0 + 96u];
        if (has_beta) {
            v0 += beta[hd0];
            v1 += beta[hd0 + 32u];
            v2 += beta[hd0 + 64u];
            v3 += beta[hd0 + 96u];
        }
    }

    if (do_rope) {
        if (!rope_inter) {
            const float f0 = float(pos) * inv_f_tg[lane];
            const float c0 = cos(f0);
            const float s0 = sin(f0);
            const float r0 = v0 * c0 - v2 * s0;
            const float r2 = v0 * s0 + v2 * c0;
            v0 = r0;
            v2 = r2;

            const float f1 = float(pos) * inv_f_tg[lane + 32u];
            const float c1 = cos(f1);
            const float s1 = sin(f1);
            const float r1 = v1 * c1 - v3 * s1;
            const float r3 = v1 * s1 + v3 * c1;
            v1 = r1;
            v3 = r3;
        } else {
            afm_esmc_rope_interl_lane(v0, pos, lane, 0u,  inv_f_tg);
            afm_esmc_rope_interl_lane(v1, pos, lane, 16u, inv_f_tg);
            afm_esmc_rope_interl_lane(v2, pos, lane, 32u, inv_f_tg);
            afm_esmc_rope_interl_lane(v3, pos, lane, 48u, inv_f_tg);
        }
    }

    dst_row[lane]       = T(v0);
    dst_row[lane + 32u] = T(v1);
    dst_row[lane + 64u] = T(v2);
    dst_row[lane + 96u] = T(v3);
}

// ---------------------------------------------------------------------------
// Core Metal 4 cooperative-tensor ESM-C FlashAttention (D_VAL in {64, 128})
//   Grid: ((L + 31) / 32, B * H, 1), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
template <typename T, int32_t D_VAL>
inline void afm_esmc_attn_m4_impl(
    device const T* q,
    device const T* k,
    device const T* v,
    device const float* q_gamma,
    device const float* k_gamma,
    device const float* q_beta,
    device const float* k_beta,
    device const uchar* key_mask_u8,
    device const int32_t* seq_id_i32,
    device const float* q_stats,
    device const float* k_stats,
    device T* out,
    device float* lse_out,
    constant EsmcAttnParamsGpu& p,
    uint32_t b,
    uint32_t h,
    uint32_t q_base,
    uint32_t tid,
    uint32_t sg_id,
    uint32_t lane,
    threadgroup T* q_tg,
    threadgroup T* k_tg,
    threadgroup T* v_tg,
    threadgroup T* p_tg,
    threadgroup float* c_tg,
    threadgroup float* m_tg,
    threadgroup float* l_tg,
    threadgroup uint32_t* k_active_tg,
    threadgroup float* inv_f_tg,
    threadgroup int32_t* q_sids_tg,
    threadgroup int32_t* k_sids_tg)
{
    constexpr int32_t BQ = 32;
    constexpr int32_t QS = 8;
    constexpr int32_t BK = 32;
    constexpr uint32_t uD = uint32_t(D_VAL);
    constexpr uint32_t half_d = uD >> 1u;

    const bool do_rope    = (p.flags & kEsmcFlagRope) != 0u;
    const bool rope_inter = (p.flags & kEsmcFlagRopeInterl) != 0u;
    const bool is_causal  = (p.flags & kEsmcFlagCausal) != 0u;
    const bool has_kmask  = (p.flags & kEsmcFlagHasKeyMaskU8) != 0u;
    const bool has_seqid  = (p.flags & kEsmcFlagHasSeqIdI32) != 0u;
    const bool write_lse  = (p.flags & kEsmcFlagWriteLse) != 0u;
    const bool has_q_beta = (p.extra_flags & kEsmcExtraHasQBeta) != 0u;
    const bool has_k_beta = (p.extra_flags & kEsmcExtraHasKBeta) != 0u;

    const uint32_t L = p.L;
    const uint32_t H = p.H;
    const ulong hd_stride = ulong(H) * ulong(uD);
    const ulong qkv_line_base = ulong(b) * ulong(L) * hd_stride + ulong(h) * ulong(uD);
    const ulong b_mask_base = ulong(b) * ulong(L);

    const float eff_scale = (p.scale != 0.0f) ? p.scale : rsqrt(float(uD));
    const float scale_log2e = eff_scale * kEsmcLog2e;
    const uint32_t qr_sg = sg_id * uint32_t(QS);
    const uint32_t q_sg = q_base + qr_sg;
    const bool sg_active = (q_sg < L);

    // 1. Precompute RoPE inverse frequencies and query sequence IDs once per threadgroup.
    if (do_rope && tid < half_d) {
        inv_f_tg[tid] = exp(float(tid) * p.inv_log_base);
    }
    if (has_seqid && tid < uint32_t(BQ)) {
        const uint32_t qi = q_base + tid;
        q_sids_tg[tid] = (qi < L) ? seq_id_i32[b_mask_base + ulong(qi)] : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Cooperatively stage Q tile [BQ, D] with fused QK-LN/RMSNorm + RoPE.
    for (uint32_t rr = 0u; rr < uint32_t(QS); ++rr) {
        const uint32_t ql = qr_sg + rr;
        const uint32_t qi = q_base + ql;
        threadgroup T* q_dst = q_tg + ql * uD;
        if (qi < L) {
            const ulong q_off = qkv_line_base + ulong(qi) * hd_stride;
            if constexpr (D_VAL == 64) {
                afm_esmc_stage_qk_d64<T>(
                    q, q_gamma, q_beta, q_stats, q_dst, inv_f_tg,
                    q_off, b, qi, h, L, p.norm_kind, has_q_beta,
                    do_rope, rope_inter, p.eps, lane);
            } else {
                afm_esmc_stage_qk_d128<T>(
                    q, q_gamma, q_beta, q_stats, q_dst, inv_f_tg,
                    q_off, b, qi, h, L, p.norm_kind, has_q_beta,
                    do_rope, rope_inter, p.eps, lane);
            }
        } else {
            if constexpr (D_VAL == 64) {
                q_dst[lane]       = T(0.0f);
                q_dst[lane + 32u] = T(0.0f);
            } else {
                q_dst[lane]       = T(0.0f);
                q_dst[lane + 32u] = T(0.0f);
                q_dst[lane + 64u] = T(0.0f);
                q_dst[lane + 96u] = T(0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Configure per-simdgroup MPP tensor descriptors (non-const threadgroup views).
    typedef dextents<int32_t, 2> E2;
    threadgroup T* q_sg_ptr = q_tg + sg_id * uint32_t(QS * D_VAL);
    threadgroup T* p_sg_ptr = p_tg + sg_id * uint32_t(QS * BK);
    threadgroup float* c_sg_ptr = c_tg + sg_id * uint32_t(QS);
    threadgroup float* m_sg_ptr = m_tg + sg_id * uint32_t(QS);
    threadgroup float* l_sg_ptr = l_tg + sg_id * uint32_t(QS);

    tensor<threadgroup T, E2, tensor_inline> tQ(q_sg_ptr, E2(D_VAL, QS), array<int32_t, 2>{1, D_VAL});
    tensor<threadgroup T, E2, tensor_inline> tK(k_tg,     E2(D_VAL, BK), array<int32_t, 2>{1, D_VAL});
    tensor<threadgroup T, E2, tensor_inline> tV(v_tg,     E2(D_VAL, BK), array<int32_t, 2>{1, D_VAL});
    tensor<threadgroup T, E2, tensor_inline> tP(p_sg_ptr, E2(BK,    QS), array<int32_t, 2>{1, BK});

    constexpr auto dS = matmul2d_descriptor(
        QS, BK, D_VAL, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(
        QS, D_VAL, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    auto S  = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto M  = opS.template get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto Lr = opS.template get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto C  = opS.template get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto R  = opS.template get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto O  = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();

    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < O.get_capacity(); ++e) {
        if (O.is_valid_element(e)) O[e] = 0.0f;
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < M.get_capacity(); ++e) {
        if (M.is_valid_element(e)) {
            M[e] = -INFINITY;
            Lr[e] = 0.0f;
        }
    }

    // 4. Online FlashAttention loop over K/V blocks of BK = 32.
    const uint32_t max_q_in_tile = min(L - 1u, q_base + uint32_t(BQ - 1));
    const uint32_t k_end = is_causal ? min(L, q_base + uint32_t(BQ)) : L;

    for (uint32_t k0 = 0u; k0 < k_end; k0 += uint32_t(BK)) {
        if (tid < uint32_t(BK)) {
            const uint32_t kj = k0 + tid;
            bool active = (kj < L);
            if (active && is_causal && kj > max_q_in_tile) active = false;
            if (active && has_kmask && key_mask_u8[b_mask_base + ulong(kj)] == 0u) active = false;
            int32_t ksid = -1;
            if (active && has_seqid) {
                ksid = seq_id_i32[b_mask_base + ulong(kj)];
                if (ksid < 0) active = false;
            }
            k_sids_tg[tid] = ksid;
            k_active_tg[tid] = active ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t any_active = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint32_t i = 0u; i < uint32_t(BK); ++i) {
            any_active |= k_active_tg[i];
        }

        if (any_active != 0u) {
            // Stage K and V tiles [BK, D], strictly zeroing masked/tail rows BEFORE
            // matmul2d so masked NaNs never produce 0 * NaN.
            for (uint32_t rr = 0u; rr < uint32_t(QS); ++rr) {
                const uint32_t kl = qr_sg + rr;
                const uint32_t kj = k0 + kl;
                threadgroup T* k_dst = k_tg + kl * uD;
                threadgroup T* v_dst = v_tg + kl * uD;
                if (k_active_tg[kl] != 0u) {
                    const ulong k_off = qkv_line_base + ulong(kj) * hd_stride;
                    if constexpr (D_VAL == 64) {
                        afm_esmc_stage_qk_d64<T>(
                            k, k_gamma, k_beta, k_stats, k_dst, inv_f_tg,
                            k_off, b, kj, h, L, p.norm_kind, has_k_beta,
                            do_rope, rope_inter, p.eps, lane);
                        v_dst[lane]       = v[k_off + lane];
                        v_dst[lane + 32u] = v[k_off + lane + 32u];
                    } else {
                        afm_esmc_stage_qk_d128<T>(
                            k, k_gamma, k_beta, k_stats, k_dst, inv_f_tg,
                            k_off, b, kj, h, L, p.norm_kind, has_k_beta,
                            do_rope, rope_inter, p.eps, lane);
                        v_dst[lane]       = v[k_off + lane];
                        v_dst[lane + 32u] = v[k_off + lane + 32u];
                        v_dst[lane + 64u] = v[k_off + lane + 64u];
                        v_dst[lane + 96u] = v[k_off + lane + 96u];
                    }
                } else {
                    if constexpr (D_VAL == 64) {
                        k_dst[lane]       = T(0.0f);
                        k_dst[lane + 32u] = T(0.0f);
                        v_dst[lane]       = T(0.0f);
                        v_dst[lane + 32u] = T(0.0f);
                    } else {
                        k_dst[lane]       = T(0.0f);
                        k_dst[lane + 32u] = T(0.0f);
                        k_dst[lane + 64u] = T(0.0f);
                        k_dst[lane + 96u] = T(0.0f);
                        v_dst[lane]       = T(0.0f);
                        v_dst[lane + 32u] = T(0.0f);
                        v_dst[lane + 64u] = T(0.0f);
                        v_dst[lane + 96u] = T(0.0f);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                // 4a. S[8, 32] = Q[8, D] @ K[32, D]^T (FP32 destination).
                opS.run(tQ, tK, S);

                // 4b. Apply scale_log2e on valid unmasked pairs, else exact -INFINITY.
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < S.get_capacity(); ++e) {
                    if (S.is_valid_element(e)) {
                        const auto ix = S.get_multidimensional_index(e);
                        const uint32_t kl = uint32_t(ix[0]);
                        const uint32_t ql = uint32_t(ix[1]);
                        const uint32_t q_idx = q_sg + ql;
                        const uint32_t k_idx = k0 + kl;
                        bool ok = (q_idx < L) && (k_active_tg[kl] != 0u);
                        if (ok && is_causal && k_idx > q_idx) ok = false;
                        if (ok && has_seqid) {
                            const int32_t qsid = q_sids_tg[qr_sg + ql];
                            const int32_t ksid = k_sids_tg[kl];
                            ok = (qsid >= 0 && ksid >= 0 && qsid == ksid);
                        }
                        S[e] = ok ? (S[e] * scale_log2e) : -INFINITY;
                    }
                }

                // 4c. Row max & online rescale factors (all-masked row stays -INF / alpha=1).
                reduce_rows(S, R, reduction_operation::max, -INFINITY);
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < M.get_capacity(); ++e) {
                    if (M.is_valid_element(e)) {
                        const float m_prev = M[e];
                        const float r_max  = R[e];
                        const float m_new  = max(m_prev, r_max);
                        float alpha;
                        if (r_max == -INFINITY) {
                            alpha = 1.0f;
                        } else if (m_prev == -INFINITY || m_new == -INFINITY) {
                            alpha = 0.0f;
                        } else {
                            alpha = exp2(m_prev - m_new);
                        }
                        C[e] = alpha;
                        M[e] = m_new;
                    }
                }

                // Store per-row rescale alpha race-free into rank-1 threadgroup tensor.
                tensor<threadgroup float, extents<int32_t, QS>, tensor_inline> tC_sg(
                    c_sg_ptr, extents<int32_t, QS>());
                C.store(tC_sg);

                // 4d. Exponentiate scores in FP32, keep S for row sum, stage P[8, 32] in T.
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < S.get_capacity(); ++e) {
                    if (S.is_valid_element(e)) {
                        const float mn = *M.map_iterator(S.get_iterator(e));
                        const float sv = S[e];
                        const float pv = (sv == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(sv - mn);
                        S[e] = pv;
                        const auto ix = S.get_multidimensional_index(e);
                        p_sg_ptr[uint32_t(ix[1]) * uint32_t(BK) + uint32_t(ix[0])] = T(pv);
                    }
                }

                reduce_rows(S, R, reduction_operation::sum, 0.0f);
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < Lr.get_capacity(); ++e) {
                    if (Lr.is_valid_element(e)) {
                        Lr[e] = Lr[e] * C[e] + R[e];
                    }
                }

                // Make c_sg_ptr and p_sg_ptr visible across all 32 lanes in this simdgroup.
                simdgroup_barrier(mem_flags::mem_threadgroup);

                // 4e. Rescale running O accumulator and accumulate O += P[8, 32] @ V[32, D].
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < O.get_capacity(); ++e) {
                    if (O.is_valid_element(e)) {
                        const uint32_t ql = uint32_t(O.get_multidimensional_index(e)[1]);
                        O[e] *= c_sg_ptr[ql];
                    }
                }
                opO.run(tP, tV, O);
            }
        }
        // Synchronize all 4 simdgroups before next tile overwrites k_active_tg/k_sids_tg/k_tg/v_tg.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Finalize O / l_i (all-masked row emits exact finite 0.0f) and optional natural-unit LSE.
    if (sg_active) {
        tensor<threadgroup float, extents<int32_t, QS>, tensor_inline> tM_sg(
            m_sg_ptr, extents<int32_t, QS>());
        tensor<threadgroup float, extents<int32_t, QS>, tensor_inline> tL_sg(
            l_sg_ptr, extents<int32_t, QS>());
        M.store(tM_sg);
        Lr.store(tL_sg);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < O.get_capacity(); ++e) {
            if (O.is_valid_element(e)) {
                const auto ix = O.get_multidimensional_index(e);
                const uint32_t d  = uint32_t(ix[0]);
                const uint32_t ql = uint32_t(ix[1]);
                const uint32_t q_idx = q_sg + ql;
                if (q_idx < L && d < uD) {
                    const float li = l_sg_ptr[ql];
                    const ulong off = qkv_line_base + ulong(q_idx) * hd_stride + ulong(d);
                    out[off] = (li > 0.0f) ? T(O[e] / li) : T(0.0f);
                }
            }
        }

        if (write_lse && lane < uint32_t(QS)) {
            const uint32_t q_idx = q_sg + lane;
            if (q_idx < L) {
                const float li = l_sg_ptr[lane];
                const float mi = m_sg_ptr[lane];
                const ulong lse_off = (ulong(b) * ulong(L) + ulong(q_idx)) * ulong(H) + ulong(h);
                lse_out[lse_off] = (li > 0.0f) ? (mi * kEsmcLn2 + log(li)) : -INFINITY;
            }
        }
    }
}

template <typename T>
inline void afm_esmc_attn_m4_entry(
    device const T* q,
    device const T* k,
    device const T* v,
    device const float* q_gamma,
    device const float* k_gamma,
    device const float* q_beta,
    device const float* k_beta,
    device const uchar* key_mask_u8,
    device const int32_t* seq_id_i32,
    device const float* q_stats,
    device const float* k_stats,
    device T* out,
    device float* lse_out,
    constant EsmcAttnParamsGpu& p,
    uint32_t tid,
    uint32_t sg_id,
    uint32_t lane,
    uint3 tgid,
    threadgroup T* q_tg,
    threadgroup T* k_tg,
    threadgroup T* v_tg,
    threadgroup T* p_tg,
    threadgroup float* c_tg,
    threadgroup float* m_tg,
    threadgroup float* l_tg,
    threadgroup uint32_t* k_active_tg,
    threadgroup float* inv_f_tg,
    threadgroup int32_t* q_sids_tg,
    threadgroup int32_t* k_sids_tg)
{
    if (p.B == 0u || p.L == 0u || p.H == 0u || (p.D != 64u && p.D != 128u)) return;

    const uint32_t q_base = tgid.x * 32u;
    const uint32_t bh = tgid.y;
    const uint32_t b = afm_esmc_m4_udiv(bh, p.H);
    const uint32_t h = bh - b * p.H;
    if (q_base >= p.L || b >= p.B) return;

    if (p.D == 64u) {
        afm_esmc_attn_m4_impl<T, 64>(
            q, k, v, q_gamma, k_gamma, q_beta, k_beta,
            key_mask_u8, seq_id_i32, q_stats, k_stats,
            out, lse_out, p, b, h, q_base, tid, sg_id, lane,
            q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg,
            k_active_tg, inv_f_tg, q_sids_tg, k_sids_tg);
    } else {
        afm_esmc_attn_m4_impl<T, 128>(
            q, k, v, q_gamma, k_gamma, q_beta, k_beta,
            key_mask_u8, seq_id_i32, q_stats, k_stats,
            out, lse_out, p, b, h, q_base, tid, sg_id, lane,
            q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg,
            k_active_tg, inv_f_tg, q_sids_tg, k_sids_tg);
    }
}

#define DEFINE_AFM_ESMC_ATTN_M4(SFX, T)                                     \
kernel void afm_esmc_attn_m4_##SFX(                                         \
    device const T* q [[buffer(0)]],                                        \
    device const T* k [[buffer(1)]],                                        \
    device const T* v [[buffer(2)]],                                        \
    device const float* q_gamma [[buffer(3)]],                              \
    device const float* k_gamma [[buffer(4)]],                              \
    device const float* q_beta [[buffer(5)]],                               \
    device const float* k_beta [[buffer(6)]],                               \
    device const uchar* key_mask_u8 [[buffer(7)]],                          \
    device const int32_t* seq_id_i32 [[buffer(8)]],                         \
    device const float* q_stats [[buffer(9)]],                              \
    device const float* k_stats [[buffer(10)]],                             \
    device T* out [[buffer(11)]],                                           \
    device float* lse_out [[buffer(12)]],                                   \
    constant EsmcAttnParamsGpu& p [[buffer(13)]],                           \
    uint32_t tid [[thread_index_in_threadgroup]],                           \
    uint32_t sg_id [[simdgroup_index_in_threadgroup]],                      \
    uint32_t lane [[thread_index_in_simdgroup]],                            \
    uint3 tgid [[threadgroup_position_in_grid]])                            \
{                                                                           \
    threadgroup T q_tg[32u * 128u];                                         \
    threadgroup T k_tg[32u * 128u];                                         \
    threadgroup T v_tg[32u * 128u];                                         \
    threadgroup T p_tg[32u * 32u];                                          \
    threadgroup float c_tg[4u * 8u];                                        \
    threadgroup float m_tg[4u * 8u];                                        \
    threadgroup float l_tg[4u * 8u];                                        \
    threadgroup uint32_t k_active_tg[32u];                                  \
    threadgroup float inv_f_tg[64u];                                        \
    threadgroup int32_t q_sids_tg[32u];                                     \
    threadgroup int32_t k_sids_tg[32u];                                     \
    afm_esmc_attn_m4_entry<T>(                                              \
        q, k, v, q_gamma, k_gamma, q_beta, k_beta,                          \
        key_mask_u8, seq_id_i32, q_stats, k_stats,                          \
        out, lse_out, p, tid, sg_id, lane, tgid,                            \
        q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg,                           \
        k_active_tg, inv_f_tg, q_sids_tg, k_sids_tg);                       \
}

DEFINE_AFM_ESMC_ATTN_M4(bf16, bfloat)
DEFINE_AFM_ESMC_ATTN_M4(f16, half)
