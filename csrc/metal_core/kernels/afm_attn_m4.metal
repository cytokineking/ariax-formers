// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Metal 4 cooperative-tensor FlashAttention v3 kernels (100% self-contained MSL 4.0):
//   - afm_triattn_fwd_m4_{bf16,f16}: Triangle Attention (starting & ending), D <= 64
//   - afm_single_apb_fwd_m4_{bf16,f16}: Single Attention with Pair Bias, D <= 128
//
// Key design & safety properties:
//   - Uses Apple10 MPP mpp::tensor_ops::matmul2d + reduce_rows (execution_simdgroup,
//     QS = 8 queries per simdgroup, 4 simdgroups -> BQ = 32, BK = 32, TG = (128, 1, 1)).
//   - Stages non-contiguous Q/K/V into compact row-major threadgroup tiles
//     (zero-padding tail L and odd D, zeroing masked K/V rows BEFORE matmul2d).
//   - Zero `device const T*` inside metal::tensor<...> (all tensor views are
//     non-const threadgroup T / threadgroup float).
//   - Exact `0 * NaN` mask sanitization: masked K/V are zeroed pre-MMA, masked
//     pair_bias entries are never read, all-masked tiles skip MMA/softmax, and
//     all-masked rows skip reading gate and emit finite 0.0 + -INFINITY LSE.
//   - Strict FP32 accumulation, online softmax, exp2/exp/log (no lossy FP16 scaling).
//   - Race-free row-reduction transfer via official MPP cooperative_tensor::store
//     into rank-1 threadgroup tensors (no layout assumptions across opS and opO,
//     no hardcoded lane-to-coord tables).

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ---------------------------------------------------------------------------
// ABI parameter structs (byte-for-byte identical to host C-ABI)
// ---------------------------------------------------------------------------
struct TriAttnParamsGpu {
    uint  B;
    uint  L;
    uint  H;
    uint  D;
    uint  flags; // bit0: ENDING, bit1: HAS_BIAS, bit2: BIAS_BHLH, bit3: BIAS_TRANSPOSE, bit4: HAS_MASK, bit5: HAS_GATE, bit6: WRITE_LSE
    float scale; // 0.0f => 1.0f / sqrt(D)
    uint  pad0;
    uint  pad1;
};
static_assert(sizeof(TriAttnParamsGpu) == 32u, "TriAttnParamsGpu must be 32 bytes");

struct AfmSingleApbParamsGpu {
    uint  B;
    uint  L;
    uint  H;
    uint  D;
    uint  flags; // bit0: HAS_PAIR_BIAS, bit1: HAS_SEQ_MASK, bit2: HAS_GATE, bit3: BIAS_BHLH, bit4: WRITE_LSE
    float scale; // 0.0f => 1.0f / sqrt(D)
    uint  pad0;
    uint  pad1;
};
static_assert(sizeof(AfmSingleApbParamsGpu) == 32u, "AfmSingleApbParamsGpu must be 32 bytes");

// TriAttnParamsGpu.flags (exact match with afm_metal_v1.h / afm_metal_core.mm)
constant uint kTriFlagEnding        = (1u << 0);
constant uint kTriFlagHasBias       = (1u << 1);
constant uint kTriFlagBiasBhlh      = (1u << 2);
constant uint kTriFlagBiasTranspose = (1u << 3);
constant uint kTriFlagHasMask       = (1u << 4);
constant uint kTriFlagHasGate       = (1u << 5);
constant uint kTriFlagWriteLse      = (1u << 6);

// AfmSingleApbParamsGpu.flags (exact match with Wave 1 contract)
constant uint kSapbFlagHasPairBias = (1u << 0);
constant uint kSapbFlagHasSeqMask  = (1u << 1);
constant uint kSapbFlagHasGate     = (1u << 2);
constant uint kSapbFlagBiasBhlh    = (1u << 3);
constant uint kSapbFlagWriteLse    = (1u << 4);

constant float kLog2e = 1.4426950408889634f;
constant float kLn2   = 0.6931471805599453f;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
inline float afm_m4_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = exp(x);
    return e / (1.0f + e);
}

inline uint afm_m4_udiv(uint n, uint d) {
    if (n < 16777216u && d < 16777216u && d > 0u) {
        uint q = uint(float(n) * (1.0f / float(d)));
        while (q * d > n) --q;
        while (n - q * d >= d) ++q;
        return q;
    }
    return n / d;
}

// ---------------------------------------------------------------------------
// Core Metal 4 cooperative-tensor FlashAttention implementation
//   BQ = 32 (4 simdgroups x QS = 8 rows), BK = 32 keys, D_PAD in {32, 64, 128}
//   Caller guarantees:
//     - q_tg, k_tg, v_tg have >= 32 * D_PAD elements of type T
//     - p_tg has >= 32 * 32 elements of type T
//     - c_tg, m_tg, l_tg have >= 4 * 8 elements of float
//     - k_active_tg has >= 32 elements of uint
//     - D >= 1 && D <= D_PAD && L >= 1
// ---------------------------------------------------------------------------
template <typename T, int32_t D_PAD>
inline void afm_flash_attn_m4_impl(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* pair_bias,
    device const float* mask_ptr,
    device const T* gate,
    device T* out,
    device float* lse_out,
    ulong qkv_line_base,
    ulong qkv_seq_stride,
    ulong mask_line_base,
    ulong mask_seq_stride,
    ulong bias_base,
    ulong bias_q_stride,
    ulong bias_k_stride,
    ulong lse_line_base,
    ulong lse_seq_stride,
    uint  L,
    uint  D,
    float scale,
    bool  has_bias,
    bool  has_mask,
    bool  mask_gt_zero, // false: != 0.0f (TriAttn), true: > 0.0f (SingleApb)
    bool  has_gate,
    bool  write_lse,
    uint  q_base,
    uint  tid,
    uint  sg_id,
    uint  lane,
    threadgroup T* q_tg,
    threadgroup T* k_tg,
    threadgroup T* v_tg,
    threadgroup T* p_tg,
    threadgroup float* c_tg,
    threadgroup float* m_tg,
    threadgroup float* l_tg,
    threadgroup uint* k_active_tg)
{
    constexpr int32_t BQ = 32;
    constexpr int32_t QS = 8;
    constexpr int32_t BK = 32;
    constexpr uint uD_PAD = uint(D_PAD);
    constexpr uint uD_MASK = uD_PAD - 1u;
    constexpr uint uQ_ELEMS = uint(BQ * D_PAD);
    constexpr uint uKV_ELEMS = uint(BK * D_PAD);

    const float eff_scale = (scale != 0.0f) ? scale : rsqrt(float(D));
    const float scale_log2e = eff_scale * kLog2e;
    const uint q_sg = q_base + sg_id * uint(QS);
    const bool sg_active = (q_sg < L);

    // 1. Cooperatively stage Q tile [BQ, D_PAD] (zero-padding tail rows & cols >= D).
    for (uint idx = tid; idx < uQ_ELEMS; idx += 128u) {
        uint ql = idx / uD_PAD;
        uint d  = idx & uD_MASK;
        uint q_idx = q_base + ql;
        if (q_idx < L && d < D) {
            q_tg[idx] = q[qkv_line_base + ulong(q_idx) * qkv_seq_stride + ulong(d)];
        } else {
            q_tg[idx] = T(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Configure per-simdgroup MPP tensor descriptors (non-const threadgroup views).
    typedef dextents<int32_t, 2> E2;
    threadgroup T* q_sg_ptr = q_tg + sg_id * uint(QS * D_PAD);
    threadgroup T* p_sg_ptr = p_tg + sg_id * uint(QS * BK);
    threadgroup float* c_sg_ptr = c_tg + sg_id * uint(QS);
    threadgroup float* m_sg_ptr = m_tg + sg_id * uint(QS);
    threadgroup float* l_sg_ptr = l_tg + sg_id * uint(QS);

    tensor<threadgroup T, E2, tensor_inline> tQ(q_sg_ptr, E2(D_PAD, QS), array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tK(k_tg,     E2(D_PAD, BK), array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tV(v_tg,     E2(D_PAD, BK), array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tP(p_sg_ptr, E2(BK,    QS), array<int32_t, 2>{1, BK});

    constexpr auto dS = matmul2d_descriptor(
        QS, BK, D_PAD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(
        QS, D_PAD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    auto S = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto M = opS.template get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto Lr = opS.template get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto C = opS.template get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto R = opS.template get_row_reduction_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto O = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();

    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0; e < O.get_capacity(); ++e) {
        if (O.is_valid_element(e)) O[e] = 0.0f;
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0; e < M.get_capacity(); ++e) {
        if (M.is_valid_element(e)) {
            M[e] = -INFINITY;
            Lr[e] = 0.0f;
        }
    }

    // 3. Online FlashAttention loop over K/V blocks of BK = 32.
    for (uint k0 = 0u; k0 < L; k0 += uint(BK)) {
        // Compute active mask flags for this 32-key tile once per threadgroup.
        if (tid < uint(BK)) {
            uint kj = k0 + tid;
            bool active = (kj < L);
            if (active && has_mask) {
                float mv = mask_ptr[mask_line_base + ulong(kj) * mask_seq_stride];
                active = mask_gt_zero ? (mv > 0.0f) : (mv != 0.0f);
            }
            k_active_tg[tid] = active ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_active = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < uint(BK); ++i) {
            any_active |= k_active_tg[i];
        }

        if (any_active != 0u) {
            // Stage K and V tiles [BK, D_PAD], zeroing masked/tail rows & cols >= D
            // BEFORE matrix multiply so masked NaNs never yield 0 * NaN.
            for (uint idx = tid; idx < uKV_ELEMS; idx += 128u) {
                uint kl = idx / uD_PAD;
                uint d  = idx & uD_MASK;
                if (k_active_tg[kl] != 0u && d < D) {
                    uint kj = k0 + kl;
                    ulong off = qkv_line_base + ulong(kj) * qkv_seq_stride + ulong(d);
                    k_tg[idx] = k[off];
                    v_tg[idx] = v[off];
                } else {
                    k_tg[idx] = T(0.0f);
                    v_tg[idx] = T(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                // 3a. S[8, 32] = Q[8, D_PAD] @ K[32, D_PAD]^T (FP32 destination).
                opS.run(tQ, tK, S);

                // 3b. Scale, add bias strictly on valid unmasked entries, else -INFINITY.
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0; e < S.get_capacity(); ++e) {
                    if (S.is_valid_element(e)) {
                        auto ix = S.get_multidimensional_index(e);
                        uint kl = uint(ix[0]);
                        uint ql = uint(ix[1]);
                        uint q_idx = q_sg + ql;
                        if (q_idx < L && k_active_tg[kl] != 0u) {
                            float score_l2 = S[e] * scale_log2e;
                            if (has_bias) {
                                uint kj = k0 + kl;
                                ulong boff = bias_base + ulong(q_idx) * bias_q_stride + ulong(kj) * bias_k_stride;
                                score_l2 += float(pair_bias[boff]) * kLog2e;
                            }
                            S[e] = score_l2;
                        } else {
                            S[e] = -INFINITY;
                        }
                    }
                }

                // 3c. Row max & online rescale factors (all-masked row stays -INF / alpha=1).
                reduce_rows(S, R, reduction_operation::max, -INFINITY);
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0; e < M.get_capacity(); ++e) {
                    if (M.is_valid_element(e)) {
                        float m_prev = M[e];
                        float r_max  = R[e];
                        float m_new  = max(m_prev, r_max);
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

                // 3d. Exponentiate scores in FP32, keep S for row sum, stage P[8, 32] in T.
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0; e < S.get_capacity(); ++e) {
                    if (S.is_valid_element(e)) {
                        float mn = *M.map_iterator(S.get_iterator(e));
                        float sv = S[e];
                        float pv = (sv == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(sv - mn);
                        S[e] = pv;
                        auto ix = S.get_multidimensional_index(e);
                        p_sg_ptr[uint(ix[1]) * uint(BK) + uint(ix[0])] = T(pv);
                    }
                }

                reduce_rows(S, R, reduction_operation::sum, 0.0f);
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0; e < Lr.get_capacity(); ++e) {
                    if (Lr.is_valid_element(e)) {
                        Lr[e] = Lr[e] * C[e] + R[e];
                    }
                }

                // Make c_sg_ptr and p_sg_ptr visible across all 32 lanes in this simdgroup.
                simdgroup_barrier(mem_flags::mem_threadgroup);

                // 3e. Rescale running O accumulator and accumulate O += P[8, 32] @ V[32, D_PAD].
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0; e < O.get_capacity(); ++e) {
                    if (O.is_valid_element(e)) {
                        uint ql = uint(O.get_multidimensional_index(e)[1]);
                        O[e] *= c_sg_ptr[ql];
                    }
                }
                opO.run(tP, tV, O);
            }
        }
        // Synchronize all 4 simdgroups before next tile overwrites k_active_tg/k_tg/v_tg.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Finalize O / l_i * sigmoid(gate)? and optional natural-unit LSE.
    if (sg_active) {
        tensor<threadgroup float, extents<int32_t, QS>, tensor_inline> tM_sg(
            m_sg_ptr, extents<int32_t, QS>());
        tensor<threadgroup float, extents<int32_t, QS>, tensor_inline> tL_sg(
            l_sg_ptr, extents<int32_t, QS>());
        M.store(tM_sg);
        Lr.store(tL_sg);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0; e < O.get_capacity(); ++e) {
            if (O.is_valid_element(e)) {
                auto ix = O.get_multidimensional_index(e);
                uint d  = uint(ix[0]);
                uint ql = uint(ix[1]);
                uint q_idx = q_sg + ql;
                if (q_idx < L && d < D) {
                    float li = l_sg_ptr[ql];
                    ulong off = qkv_line_base + ulong(q_idx) * qkv_seq_stride + ulong(d);
                    if (li > 0.0f) {
                        float val = O[e] / li;
                        if (has_gate) {
                            val *= afm_m4_sigmoid(float(gate[off]));
                        }
                        out[off] = T(val);
                    } else {
                        // All-masked row: NEVER read gate, emit exact finite 0.0.
                        out[off] = T(0.0f);
                    }
                }
            }
        }

        if (write_lse && lane < uint(QS)) {
            uint q_idx = q_sg + lane;
            if (q_idx < L) {
                float li = l_sg_ptr[lane];
                float mi = m_sg_ptr[lane];
                lse_out[lse_line_base + ulong(q_idx) * lse_seq_stride] =
                    (li > 0.0f) ? (mi * kLn2 + log(li)) : -INFINITY;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1B-1: Metal 4 Flash Triangle Attention (starting & ending, D <= 64)
//   Grid: ((L + 31) / 32, L, B * H), TG: (128, 1, 1)
//   TG mem: 3 * (32*64*2) + (32*32*2) + (3*32*4) + (32*4) = 14,848 B (14.5 KiB)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_triattn_fwd_m4_entry(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* pair_bias,
    device const float* mask,
    device const T* gate,
    device T* out,
    device float* lse_out,
    constant TriAttnParamsGpu& p,
    uint tid,
    uint sg_id,
    uint lane,
    uint3 tgid,
    threadgroup T* q_tg,
    threadgroup T* k_tg,
    threadgroup T* v_tg,
    threadgroup T* p_tg,
    threadgroup float* c_tg,
    threadgroup float* m_tg,
    threadgroup float* l_tg,
    threadgroup uint* k_active_tg)
{
    if (p.B == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 64u) return;

    const uint q_base = tgid.x * 32u;
    const uint fixed_rc = tgid.y;
    const uint bh = tgid.z;
    const uint b = afm_m4_udiv(bh, p.H);
    const uint h = bh - b * p.H;
    if (q_base >= p.L || fixed_rc >= p.L || b >= p.B) return;

    const bool is_ending = (p.flags & kTriFlagEnding) != 0u;
    const bool has_bias  = (p.flags & kTriFlagHasBias) != 0u;
    const bool bias_bhlh = (p.flags & kTriFlagBiasBhlh) != 0u;
    const bool bias_tr   = (p.flags & kTriFlagBiasTranspose) != 0u;
    const bool has_mask  = (p.flags & kTriFlagHasMask) != 0u;
    const bool has_gate  = (p.flags & kTriFlagHasGate) != 0u;
    const bool write_lse = (p.flags & kTriFlagWriteLse) != 0u;

    const ulong L = ulong(p.L);
    const ulong H = ulong(p.H);
    const ulong D = ulong(p.D);
    const ulong hd_stride  = H * D;
    const ulong row_stride = L * hd_stride;
    const ulong b_qkv_base = ulong(b) * L * row_stride;

    const ulong qkv_seq_stride = is_ending ? row_stride : hd_stride;
    const ulong qkv_line_base  = b_qkv_base +
        (is_ending ? (ulong(fixed_rc) * hd_stride) : (ulong(fixed_rc) * row_stride)) +
        ulong(h) * D;

    const ulong b_mask_base     = ulong(b) * L * L;
    const ulong mask_seq_stride = is_ending ? L : 1ul;
    const ulong mask_line_base  = b_mask_base +
        (is_ending ? ulong(fixed_rc) : (ulong(fixed_rc) * L));

    const ulong bias_base = bias_bhlh
        ? ((ulong(b) * H + ulong(h)) * L * L)
        : (ulong(b) * L * L * H + ulong(h));
    const ulong stride_i = bias_bhlh ? L : (L * H);
    const ulong stride_j = bias_bhlh ? 1ul : H;
    const ulong bias_q_stride = bias_tr ? stride_j : stride_i;
    const ulong bias_k_stride = bias_tr ? stride_i : stride_j;

    const ulong lse_line_base = is_ending
        ? ((ulong(b) * L * L + ulong(fixed_rc)) * H + ulong(h))
        : (((ulong(b) * L + ulong(fixed_rc)) * L) * H + ulong(h));
    const ulong lse_seq_stride = is_ending ? (L * H) : H;

    if (p.D <= 32u) {
        afm_flash_attn_m4_impl<T, 32>(
            q, k, v, pair_bias, mask, gate, out, lse_out,
            qkv_line_base, qkv_seq_stride,
            mask_line_base, mask_seq_stride,
            bias_base, bias_q_stride, bias_k_stride,
            lse_line_base, lse_seq_stride,
            p.L, p.D, p.scale,
            has_bias, has_mask, false, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);
    } else {
        afm_flash_attn_m4_impl<T, 64>(
            q, k, v, pair_bias, mask, gate, out, lse_out,
            qkv_line_base, qkv_seq_stride,
            mask_line_base, mask_seq_stride,
            bias_base, bias_q_stride, bias_k_stride,
            lse_line_base, lse_seq_stride,
            p.L, p.D, p.scale,
            has_bias, has_mask, false, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);
    }
}

#define DEFINE_AFM_TRIATTN_M4(SFX, T)                              \
kernel void afm_triattn_fwd_m4_##SFX(                              \
    device const T* q [[buffer(0)]],                               \
    device const T* k [[buffer(1)]],                               \
    device const T* v [[buffer(2)]],                               \
    device const T* pair_bias [[buffer(3)]],                       \
    device const float* mask [[buffer(4)]],                        \
    device const T* gate [[buffer(5)]],                            \
    device T* out [[buffer(6)]],                                   \
    device float* lse_out [[buffer(7)]],                           \
    constant TriAttnParamsGpu& p [[buffer(8)]],                    \
    uint tid [[thread_index_in_threadgroup]],                      \
    uint sg_id [[simdgroup_index_in_threadgroup]],                 \
    uint lane [[thread_index_in_simdgroup]],                       \
    uint3 tgid [[threadgroup_position_in_grid]])                   \
{                                                                  \
    threadgroup T q_tg[32u * 64u];                                 \
    threadgroup T k_tg[32u * 64u];                                 \
    threadgroup T v_tg[32u * 64u];                                 \
    threadgroup T p_tg[32u * 32u];                                 \
    threadgroup float c_tg[4u * 8u];                               \
    threadgroup float m_tg[4u * 8u];                               \
    threadgroup float l_tg[4u * 8u];                               \
    threadgroup uint k_active_tg[32u];                             \
    afm_triattn_fwd_m4_entry<T>(                                   \
        q, k, v, pair_bias, mask, gate, out, lse_out, p,           \
        tid, sg_id, lane, tgid,                                    \
        q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);    \
}

DEFINE_AFM_TRIATTN_M4(bf16, bfloat)
DEFINE_AFM_TRIATTN_M4(f16, half)

// ---------------------------------------------------------------------------
// Kernel 1B-2: Metal 4 Flash Single APB (D <= 128)
//   Grid: ((L + 31) / 32, H, B), TG: (128, 1, 1)
//   TG mem: 3 * (32*128*2) + (32*32*2) + (3*32*4) + (32*4) = 27,136 B (26.5 KiB)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_single_apb_fwd_m4_entry(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* pair_bias,
    device const float* seq_mask,
    device const T* gate,
    device T* out,
    device float* lse_out,
    constant AfmSingleApbParamsGpu& p,
    uint tid,
    uint sg_id,
    uint lane,
    uint3 tgid,
    threadgroup T* q_tg,
    threadgroup T* k_tg,
    threadgroup T* v_tg,
    threadgroup T* p_tg,
    threadgroup float* c_tg,
    threadgroup float* m_tg,
    threadgroup float* l_tg,
    threadgroup uint* k_active_tg)
{
    if (p.B == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 128u) return;

    const uint q_base = tgid.x * 32u;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (q_base >= p.L || h >= p.H || b >= p.B) return;

    const bool has_bias  = (p.flags & kSapbFlagHasPairBias) != 0u;
    const bool has_mask  = (p.flags & kSapbFlagHasSeqMask) != 0u;
    const bool has_gate  = (p.flags & kSapbFlagHasGate) != 0u;
    const bool bias_bhlh = (p.flags & kSapbFlagBiasBhlh) != 0u;
    const bool write_lse = (p.flags & kSapbFlagWriteLse) != 0u;

    const ulong L = ulong(p.L);
    const ulong H = ulong(p.H);
    const ulong D = ulong(p.D);
    const ulong hd_stride = H * D;
    const ulong qkv_line_base = ulong(b) * L * hd_stride + ulong(h) * D;

    const ulong mask_line_base = ulong(b) * L;
    const ulong bias_base = bias_bhlh
        ? ((ulong(b) * H + ulong(h)) * L * L)
        : (ulong(b) * L * L * H + ulong(h));
    const ulong bias_q_stride = bias_bhlh ? L : (L * H);
    const ulong bias_k_stride = bias_bhlh ? 1ul : H;

    const ulong lse_line_base = ulong(b) * L * H + ulong(h);
    const ulong lse_seq_stride = H;

    if (p.D <= 32u) {
        afm_flash_attn_m4_impl<T, 32>(
            q, k, v, pair_bias, seq_mask, gate, out, lse_out,
            qkv_line_base, hd_stride,
            mask_line_base, 1ul,
            bias_base, bias_q_stride, bias_k_stride,
            lse_line_base, lse_seq_stride,
            p.L, p.D, p.scale,
            has_bias, has_mask, true, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);
    } else if (p.D <= 64u) {
        afm_flash_attn_m4_impl<T, 64>(
            q, k, v, pair_bias, seq_mask, gate, out, lse_out,
            qkv_line_base, hd_stride,
            mask_line_base, 1ul,
            bias_base, bias_q_stride, bias_k_stride,
            lse_line_base, lse_seq_stride,
            p.L, p.D, p.scale,
            has_bias, has_mask, true, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);
    } else {
        afm_flash_attn_m4_impl<T, 128>(
            q, k, v, pair_bias, seq_mask, gate, out, lse_out,
            qkv_line_base, hd_stride,
            mask_line_base, 1ul,
            bias_base, bias_q_stride, bias_k_stride,
            lse_line_base, lse_seq_stride,
            p.L, p.D, p.scale,
            has_bias, has_mask, true, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);
    }
}

#define DEFINE_AFM_SINGLE_APB_M4(SFX, T)                           \
kernel void afm_single_apb_fwd_m4_##SFX(                           \
    device const T* q [[buffer(0)]],                               \
    device const T* k [[buffer(1)]],                               \
    device const T* v [[buffer(2)]],                               \
    device const T* pair_bias [[buffer(3)]],                       \
    device const float* seq_mask [[buffer(4)]],                    \
    device const T* gate [[buffer(5)]],                            \
    device T* out [[buffer(6)]],                                   \
    device float* lse_out [[buffer(7)]],                           \
    constant AfmSingleApbParamsGpu& p [[buffer(8)]],               \
    uint tid [[thread_index_in_threadgroup]],                      \
    uint sg_id [[simdgroup_index_in_threadgroup]],                 \
    uint lane [[thread_index_in_simdgroup]],                       \
    uint3 tgid [[threadgroup_position_in_grid]])                   \
{                                                                  \
    threadgroup T q_tg[32u * 128u];                                \
    threadgroup T k_tg[32u * 128u];                                \
    threadgroup T v_tg[32u * 128u];                                \
    threadgroup T p_tg[32u * 32u];                                 \
    threadgroup float c_tg[4u * 8u];                               \
    threadgroup float m_tg[4u * 8u];                               \
    threadgroup float l_tg[4u * 8u];                               \
    threadgroup uint k_active_tg[32u];                             \
    afm_single_apb_fwd_m4_entry<T>(                                \
        q, k, v, pair_bias, seq_mask, gate, out, lse_out, p,       \
        tid, sg_id, lane, tgid,                                    \
        q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);    \
}

DEFINE_AFM_SINGLE_APB_M4(bf16, bfloat)
DEFINE_AFM_SINGLE_APB_M4(f16, half)
