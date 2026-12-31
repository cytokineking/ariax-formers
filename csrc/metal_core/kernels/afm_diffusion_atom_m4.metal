// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 3B — Metal 4 (MSL 4.0 / Apple10) cooperative-tensor AtomWindowAttn &
// Sliding-Window Attention (SWA) kernels.
// 100% self-contained MSL 4.0 (zero local #include directives).
//
// Entry points:
//   - afm_atom_window_attn_m4_bf16
//   - afm_atom_window_attn_m4_f16
//
// Supported modes (selected via AfmAtomWindowAttnParamsGpu.flags):
//   - Block-local W_q x W_k (default; W_q in 1..64, W_k in 1..256, H in 1..32, D in 1..128)
//     Grid: (B * N_win, (W_q + 31) / 32, H), TG: (128, 1, 1)
//   - Sliding-window attention (SLIDING_WINDOW; L >= 1, window_radius R >= 0)
//     Grid: ((L + 31) / 32, H, B), TG: (128, 1, 1)
//
// Threadgroup memory (BF16/FP16, D_PAD=128):
//   q_tg[32*128]*2 + k_tg[32*128]*2 + v_tg[32*128]*2 + p_tg[32*32]*2
//   + c_tg[32]*4 + m_tg[32]*4 + l_tg[32]*4 + k_active_tg[32]*4
//   = 27,136 B (26.5 KiB <= 28 KiB).
//
// Safety invariants:
//   - ZERO `device const T*` inside metal::tensor<...> (all views are mutable threadgroup).
//   - cooperative_tensor::store only writes float CT to rank-1 threadgroup float tensors.
//   - Exact `0 * NaN` mask sanitization: masked/OOB K and V rows are zeroed pre-MMA,
//     masked/out-of-window pair_bias entries are never read, all-masked tiles skip MMA/softmax,
//     and all-masked query rows never read gate and emit finite 0.0f + -INFINITY LSE.
//   - Exact IEEE-FP32 accumulation, exp2/exp/log, zero fast:: math.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct alignas(16) AfmAtomWindowAttnParamsGpu {
    uint32_t B;
    uint32_t N_win;
    uint32_t W_q;
    uint32_t W_k;
    uint32_t window_radius;
    uint32_t H;
    uint32_t D;
    uint32_t flags;
    float    scale;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(AfmAtomWindowAttnParamsGpu) == 48u,
              "AfmAtomWindowAttnParamsGpu must be 48 bytes");

constant uint32_t kAwFlagSlidingWindow = (1u << 0);
constant uint32_t kAwFlagHasBias       = (1u << 1);
constant uint32_t kAwFlagBiasBhqk      = (1u << 2);
constant uint32_t kAwFlagHasMask       = (1u << 3);
constant uint32_t kAwFlagHasGate       = (1u << 4);
constant uint32_t kAwFlagWriteLse      = (1u << 5);

constant float kAwLog2e = 1.4426950408889634f;
constant float kAwLn2   = 0.6931471805599453f;

inline float afm_aw_m4_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

template <typename T, int32_t D_PAD>
inline void afm_aw_m4_impl(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* pair_bias,
    device const float* mask_ptr,
    device const T* gate,
    device T* out,
    device float* lse_out,
    ulong q_line_base,
    ulong kv_line_base,
    ulong qkv_seq_stride,
    ulong mask_line_base,
    ulong bias_base,
    ulong bias_q_stride,
    ulong bias_k_stride,
    ulong lse_line_base,
    ulong lse_seq_stride,
    uint  Q_len,
    uint  K_len,
    uint  D,
    float scale,
    bool  is_swa,
    uint  radius,
    bool  has_bias,
    bool  has_mask,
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

    const float eff_scale = (scale != 0.0f) ? scale : (1.0f / sqrt(float(D)));
    const float scale_log2e = eff_scale * kAwLog2e;
    const uint q_sg = q_base + sg_id * uint(QS);
    const bool sg_active = (q_sg < Q_len);

    // 1. Stage Q tile [BQ, D_PAD] into threadgroup memory (zero-padding tails & cols >= D).
    for (uint idx = tid; idx < uQ_ELEMS; idx += 128u) {
        const uint ql = idx / uD_PAD;
        const uint d  = idx & uD_MASK;
        const uint q_idx = q_base + ql;
        if (q_idx < Q_len && d < D) {
            q_tg[idx] = q[q_line_base + ulong(q_idx) * qkv_seq_stride + ulong(d)];
        } else {
            q_tg[idx] = T(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Per-simdgroup MPP tensor descriptors (strictly mutable threadgroup views).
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

    // 3. Exact active key tile span (clamped to [q_base - R, q_tile_end + R] in SWA mode).
    const uint q_tile_end = min(Q_len - 1u, q_base + uint(BQ - 1));
    uint k_lo = 0u;
    uint k_hi = K_len;
    if (is_swa) {
        k_lo = (q_base > radius) ? (q_base - radius) : 0u;
        const ulong hi64 = min(ulong(K_len), ulong(q_tile_end) + ulong(radius) + 1ul);
        k_hi = uint(hi64);
    }

    for (uint k0 = k_lo; k0 < k_hi; k0 += uint(BK)) {
        if (tid < uint(BK)) {
            const uint kj = k0 + tid;
            bool active = (kj < k_hi);
            if (active && has_mask) {
                active = (mask_ptr[mask_line_base + ulong(kj)] > 0.0f);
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
            for (uint idx = tid; idx < uKV_ELEMS; idx += 128u) {
                const uint kl = idx / uD_PAD;
                const uint d  = idx & uD_MASK;
                if (k_active_tg[kl] != 0u && d < D) {
                    const uint kj = k0 + kl;
                    const ulong off = kv_line_base + ulong(kj) * qkv_seq_stride + ulong(d);
                    k_tg[idx] = k[off];
                    v_tg[idx] = v[off];
                } else {
                    k_tg[idx] = T(0.0f);
                    v_tg[idx] = T(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                opS.run(tQ, tK, S);

                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < S.get_capacity(); ++e) {
                    if (S.is_valid_element(e)) {
                        const auto ix = S.get_multidimensional_index(e);
                        const uint kl = uint(ix[0]);
                        const uint ql = uint(ix[1]);
                        const uint q_idx = q_sg + ql;
                        const uint kj = k0 + kl;
                        bool ok = (q_idx < Q_len) && (k_active_tg[kl] != 0u);
                        if (ok && is_swa) {
                            const uint diff = (q_idx >= kj) ? (q_idx - kj) : (kj - q_idx);
                            ok = (diff <= radius);
                        }
                        if (ok) {
                            float score_l2 = S[e] * scale_log2e;
                            if (has_bias) {
                                const ulong boff = bias_base + ulong(q_idx) * bias_q_stride + ulong(kj) * bias_k_stride;
                                score_l2 += float(pair_bias[boff]) * kAwLog2e;
                            }
                            S[e] = score_l2;
                        } else {
                            S[e] = -INFINITY;
                        }
                    }
                }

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

                tensor<threadgroup float, extents<int32_t, QS>, tensor_inline> tC_sg(
                    c_sg_ptr, extents<int32_t, QS>());
                C.store(tC_sg);

                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < S.get_capacity(); ++e) {
                    if (S.is_valid_element(e)) {
                        const float mn = *M.map_iterator(S.get_iterator(e));
                        const float sv = S[e];
                        const float pv = (sv == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(sv - mn);
                        S[e] = pv;
                        const auto ix = S.get_multidimensional_index(e);
                        p_sg_ptr[uint(ix[1]) * uint(BK) + uint(ix[0])] = T(pv);
                    }
                }

                reduce_rows(S, R, reduction_operation::sum, 0.0f);
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < Lr.get_capacity(); ++e) {
                    if (Lr.is_valid_element(e)) {
                        Lr[e] = Lr[e] * C[e] + R[e];
                    }
                }

                simdgroup_barrier(mem_flags::mem_threadgroup);

                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < O.get_capacity(); ++e) {
                    if (O.is_valid_element(e)) {
                        const uint ql = uint(O.get_multidimensional_index(e)[1]);
                        O[e] *= c_sg_ptr[ql];
                    }
                }
                opO.run(tP, tV, O);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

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
                const uint d  = uint(ix[0]);
                const uint ql = uint(ix[1]);
                const uint q_idx = q_sg + ql;
                if (q_idx < Q_len && d < D) {
                    const float li = l_sg_ptr[ql];
                    const ulong off = q_line_base + ulong(q_idx) * qkv_seq_stride + ulong(d);
                    if (li > 0.0f) {
                        float val = O[e] / li;
                        if (has_gate) {
                            val *= afm_aw_m4_sigmoid(float(gate[off]));
                        }
                        out[off] = T(val);
                    } else {
                        out[off] = T(0.0f);
                    }
                }
            }
        }

        if (write_lse && lane < uint(QS)) {
            const uint q_idx = q_sg + lane;
            if (q_idx < Q_len) {
                const float li = l_sg_ptr[lane];
                const float mi = m_sg_ptr[lane];
                lse_out[lse_line_base + ulong(q_idx) * lse_seq_stride] =
                    (li > 0.0f) ? (mi * kAwLn2 + log(li)) : -INFINITY;
            }
        }
    }
}

template <typename T>
inline void afm_atom_window_attn_m4_entry(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* pair_bias,
    device const float* mask_ptr,
    device const T* gate,
    device T* out,
    device float* lse_out,
    constant AfmAtomWindowAttnParamsGpu& p,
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
    const bool is_swa    = (p.flags & kAwFlagSlidingWindow) != 0u;
    const bool has_bias  = (p.flags & kAwFlagHasBias) != 0u;
    const bool bias_bhqk = (p.flags & kAwFlagBiasBhqk) != 0u;
    const bool has_mask  = (p.flags & kAwFlagHasMask) != 0u;
    const bool has_gate  = (p.flags & kAwFlagHasGate) != 0u;
    const bool write_lse = (p.flags & kAwFlagWriteLse) != 0u;

    if (p.B == 0u || p.H == 0u || p.D == 0u || p.D > 128u || p.W_q == 0u || p.W_k == 0u) return;

    ulong q_line_base = 0ul;
    ulong kv_line_base = 0ul;
    ulong mask_line_base = 0ul;
    ulong bias_base = 0ul;
    ulong bias_q_stride = 0ul;
    ulong bias_k_stride = 0ul;
    ulong lse_line_base = 0ul;
    uint q_base = 0u;

    const ulong Q_len = ulong(p.W_q);
    const ulong K_len = ulong(p.W_k);
    const ulong H = ulong(p.H);
    const ulong D = ulong(p.D);
    const ulong hd_stride = H * D;

    if (is_swa) {
        q_base = tgid.x * 32u;
        const uint h = tgid.y;
        const uint b = tgid.z;
        if (q_base >= p.W_q || h >= p.H || b >= p.B) return;
        q_line_base  = ulong(b) * Q_len * hd_stride + ulong(h) * D;
        kv_line_base = q_line_base;
        mask_line_base = ulong(b) * K_len;
        bias_base = bias_bhqk
            ? ((ulong(b) * H + ulong(h)) * Q_len * K_len)
            : (ulong(b) * Q_len * K_len * H + ulong(h));
        bias_q_stride = bias_bhqk ? K_len : (K_len * H);
        bias_k_stride = bias_bhqk ? 1ul : H;
        lse_line_base = ulong(b) * Q_len * H + ulong(h);
    } else {
        const uint bw = tgid.x;
        q_base = tgid.y * 32u;
        const uint h = tgid.z;
        const ulong total_bw = ulong(p.B) * ulong(p.N_win);
        if (ulong(bw) >= total_bw || q_base >= p.W_q || h >= p.H) return;
        q_line_base  = ulong(bw) * Q_len * hd_stride + ulong(h) * D;
        kv_line_base = ulong(bw) * K_len * hd_stride + ulong(h) * D;
        mask_line_base = ulong(bw) * K_len;
        bias_base = bias_bhqk
            ? ((ulong(bw) * H + ulong(h)) * Q_len * K_len)
            : (ulong(bw) * Q_len * K_len * H + ulong(h));
        bias_q_stride = bias_bhqk ? K_len : (K_len * H);
        bias_k_stride = bias_bhqk ? 1ul : H;
        lse_line_base = ulong(bw) * Q_len * H + ulong(h);
    }

    if (p.D <= 32u) {
        afm_aw_m4_impl<T, 32>(
            q, k, v, pair_bias, mask_ptr, gate, out, lse_out,
            q_line_base, kv_line_base, hd_stride,
            mask_line_base, bias_base, bias_q_stride, bias_k_stride,
            lse_line_base, H, p.W_q, p.W_k, p.D, p.scale,
            is_swa, p.window_radius, has_bias, has_mask, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);
    } else if (p.D <= 64u) {
        afm_aw_m4_impl<T, 64>(
            q, k, v, pair_bias, mask_ptr, gate, out, lse_out,
            q_line_base, kv_line_base, hd_stride,
            mask_line_base, bias_base, bias_q_stride, bias_k_stride,
            lse_line_base, H, p.W_q, p.W_k, p.D, p.scale,
            is_swa, p.window_radius, has_bias, has_mask, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);
    } else {
        afm_aw_m4_impl<T, 128>(
            q, k, v, pair_bias, mask_ptr, gate, out, lse_out,
            q_line_base, kv_line_base, hd_stride,
            mask_line_base, bias_base, bias_q_stride, bias_k_stride,
            lse_line_base, H, p.W_q, p.W_k, p.D, p.scale,
            is_swa, p.window_radius, has_bias, has_mask, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);
    }
}

#define DEFINE_AFM_AW_M4(SFX, T)                                   \
kernel void afm_atom_window_attn_m4_##SFX(                         \
    device const T* q [[buffer(0)]],                               \
    device const T* k [[buffer(1)]],                               \
    device const T* v [[buffer(2)]],                               \
    device const T* pair_bias [[buffer(3)]],                       \
    device const float* mask_ptr [[buffer(4)]],                    \
    device const T* gate [[buffer(5)]],                            \
    device T* out [[buffer(6)]],                                   \
    device float* lse_out [[buffer(7)]],                           \
    constant AfmAtomWindowAttnParamsGpu& p [[buffer(8)]],          \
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
    afm_atom_window_attn_m4_entry<T>(                              \
        q, k, v, pair_bias, mask_ptr, gate, out, lse_out, p,       \
        tid, sg_id, lane, tgid,                                    \
        q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);    \
}

DEFINE_AFM_AW_M4(bf16, bfloat)
DEFINE_AFM_AW_M4(f16, half)
