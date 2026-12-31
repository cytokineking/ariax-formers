// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 3A — Metal 4 (MSL 4.0 / Apple10) cooperative-tensor kernels for
// MSA Module & Template Pair Stack:
//   - afm_opm_contract_m4_{bf16,f16}: FP32-accumulated OPM contraction
//     p_raw[Ma, Nb] += a_pack[Ma, R] @ b_pack[Nb, R]^T
//   - afm_pwa_contract_m4_{bf16,f16}: AF3 PWA contraction + sigmoid gate scatter
//     o_buf[r*L+i, h*D+d] = (weights_h[L, L] @ v_pack_h[L, R*D])[i, r*D+d] * sigmoid(g)
//   - afm_msa_attn_fwd_m4_{bf16,f16}: FlashAttention v3 for BOTH
//     MSA Row Attention w/ Pair Bias (is_col=0) and Strided No-Transpose
//     MSA Column Attention over S (is_col=1), D <= 128.
//
// Target: Apple10+ GPUs supporting Metal 4 (`-std=metal4.0`, MTLLanguageVersion(4<<16)).
// 100% self-contained: ZERO local #include directives.
//
// Critical MSL 4.0 rules (verified on Apple M5 Max / macOS 27.0.1):
//   1. Never pass `device const T*` to `metal::tensor<...>` (use mutable `device T*`
//      or `threadgroup T*`).
//   2. `cooperative_tensor::store` requires exact element-type match (`float` ->
//      `threadgroup float` only; elementwise writeback for `bfloat`/`half`).
//   3. Always brace-init `dextents<int32_t, 2>` to avoid C++ most-vexing-parse.
//   4. Keep static threadgroup memory strictly <= 28 KiB (max here: 27,136 B = 26.5 KiB).

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ---------------------------------------------------------------------------
// ABI parameter structs (byte-for-byte identical to afm_metal_msa.mm)
// ---------------------------------------------------------------------------
struct AfmOpmContractParamsGpu {
    uint32_t Ma;    // i_cur * C_o
    uint32_t Nb;    // j_cur * C_o
    uint32_t R;     // s chunk length (<= chunk_s)
    uint32_t accum; // 0: overwrite p_raw, 1: p_raw += A @ B^T
};
static_assert(sizeof(AfmOpmContractParamsGpu) == 16u, "AfmOpmContractParamsGpu must be 16 bytes");

struct AfmPwaContractParamsGpu {
    uint32_t L;
    uint32_t R;
    uint32_t H;
    uint32_t D;
    uint32_t N;      // R * D
    uint32_t HD;     // H * D
    float    inv_D;
    uint32_t pad0;
};
static_assert(sizeof(AfmPwaContractParamsGpu) == 32u, "AfmPwaContractParamsGpu must be 32 bytes");

struct AfmMsaAttnParamsGpu {
    uint32_t B;
    uint32_t S;
    uint32_t L;
    uint32_t H;
    uint32_t D;
    uint32_t flags; // bit0: COL, bit1: HAS_BIAS, bit2: BIAS_BHLH, bit3: HAS_MASK, bit4: HAS_GATE, bit5: WRITE_LSE
    float    scale; // 0.0f => 1.0f / sqrt(D)
    uint32_t pad0;
};
static_assert(sizeof(AfmMsaAttnParamsGpu) == 32u, "AfmMsaAttnParamsGpu must be 32 bytes");

constant uint32_t kMsaAttnFlagCol      = (1u << 0);
constant uint32_t kMsaAttnFlagHasBias  = (1u << 1);
constant uint32_t kMsaAttnFlagBiasBhlh = (1u << 2);
constant uint32_t kMsaAttnFlagHasMask  = (1u << 3);
constant uint32_t kMsaAttnFlagHasGate  = (1u << 4);
constant uint32_t kMsaAttnFlagWriteLse = (1u << 5);

constant float kMsaLog2e = 1.4426950408889634f;
constant float kMsaLn2   = 0.6931471805599453f;

inline float afm_msa_m4_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

inline uint afm_msa_m4_udiv_inv(uint n, uint d, float inv_d) {
    if (n < 16777216u && d < 16777216u && d > 0u) {
        uint q = uint(float(n) * inv_d);
        while (q * d > n) --q;
        while (n - q * d >= d) ++q;
        return q;
    }
    return (d > 0u) ? (n / d) : 0u;
}

inline uint afm_msa_m4_udiv(uint n, uint d) {
    return afm_msa_m4_udiv_inv(n, d, (d > 0u) ? (1.0f / float(d)) : 0.0f);
}

// ---------------------------------------------------------------------------
// Kernel 1: OuterProductMean FP32-accumulated contraction
//   p_raw[Ma, Nb] = (accum ? p_raw : 0) + a_pack[Ma, R] @ b_pack[Nb, R]^T
//   Grid: ((Nb + 63) / 64, (Ma + 63) / 64, 1), TG: (128, 1, 1), TG mem: 0 B
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_opm_contract_m4_impl(
    device T* a_pack,
    device T* b_pack,
    device float* p_raw,
    constant AfmOpmContractParamsGpu& p,
    uint2 gid)
{
    if (p.Ma == 0u || p.Nb == 0u) return;
    const uint row0 = gid.y * 64u;
    const uint col0 = gid.x * 64u;
    if (row0 >= p.Ma || col0 >= p.Nb) return;

    const uint tileM = min(64u, p.Ma - row0);
    const uint tileN = min(64u, p.Nb - col0);
    const bool full_tile = (tileM == 64u) && (tileN == 64u);
    const bool do_accum = (p.accum != 0u);
    const ulong nb64 = ulong(p.Nb);

    if (p.R == 0u) {
        if (!do_accum) {
            // Leave existing zero path handled safely even if R==0.
            for (uint r = 0u; r < tileM; ++r) {
                for (uint c = 0u; c < tileN; ++c) {
                    p_raw[ulong(row0 + r) * nb64 + ulong(col0 + c)] = 0.0f;
                }
            }
        }
        return;
    }

    constexpr auto desc = matmul2d_descriptor(
        64, 64, dynamic_length_v<int>,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> mm;

    using E2 = dextents<int32_t, 2>;
    const array<int32_t, 2> st_r{1, int32_t(p.R)};
    device T* A_tile = a_pack + ulong(row0) * ulong(p.R);
    device T* B_tile = b_pack + ulong(col0) * ulong(p.R);
    const E2 extA{int32_t(p.R), int32_t(tileM)};
    const E2 extB{int32_t(p.R), int32_t(tileN)};
    tensor<device T, E2, tensor_inline> tA(A_tile, extA, st_r);
    tensor<device T, E2, tensor_inline> tB(B_tile, extB, st_r);

    auto ct = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < ct.get_capacity(); ++e) {
        if (ct.is_valid_element(e)) ct[e] = 0.0f;
    }
    mm.run(tA, tB, ct);

    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < ct.get_capacity(); ++e) {
        if (!ct.is_valid_element(e)) continue;
        const auto ix = ct.get_multidimensional_index(e);
        const uint row = row0 + uint(ix[1]);
        const uint col = col0 + uint(ix[0]);
        if (full_tile || (row < p.Ma && col < p.Nb)) {
            const ulong idx = ulong(row) * nb64 + ulong(col);
            p_raw[idx] = do_accum ? (p_raw[idx] + ct[e]) : ct[e];
        }
    }
}

kernel void afm_opm_contract_m4_bf16(
    device bfloat* a_pack [[buffer(0)]],
    device bfloat* b_pack [[buffer(1)]],
    device float* p_raw [[buffer(2)]],
    constant AfmOpmContractParamsGpu& p [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]])
{
    afm_opm_contract_m4_impl<bfloat>(a_pack, b_pack, p_raw, p, gid);
}

kernel void afm_opm_contract_m4_f16(
    device half* a_pack [[buffer(0)]],
    device half* b_pack [[buffer(1)]],
    device float* p_raw [[buffer(2)]],
    constant AfmOpmContractParamsGpu& p [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]])
{
    afm_opm_contract_m4_impl<half>(a_pack, b_pack, p_raw, p, gid);
}

// ---------------------------------------------------------------------------
// Kernel 2: AF3 PWA batched contraction + sigmoid gate + direct scatter
//   o_buf[(r*L + i)*HD + h*D + d] = (weights_h[L, L] @ v_pack_h[L, N])[i, r*D + d] * sigmoid(g)
//   Grid: ((N + 63) / 64, (L + 63) / 64, H), TG: (128, 1, 1), TG mem: 0 B
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_pwa_contract_m4_impl(
    device T* weights,
    device T* v_pack,
    device const T* gate,
    device T* o_buf,
    constant AfmPwaContractParamsGpu& p,
    uint3 gid)
{
    const uint h = gid.z;
    if (p.L == 0u || p.R == 0u || p.D == 0u || h >= p.H) return;
    const uint row0 = gid.y * 64u;
    const uint col0 = gid.x * 64u;
    if (row0 >= p.L || col0 >= p.N) return;

    const uint tileM = min(64u, p.L - row0);
    const uint tileN = min(64u, p.N - col0);
    const bool full_tile = (tileM == 64u) && (tileN == 64u);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, dynamic_length_v<int>,
        /*transpose_left=*/false,
        /*transpose_right=*/false,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> mm;

    using E2 = dextents<int32_t, 2>;
    const ulong L64 = ulong(p.L);
    const ulong N64 = ulong(p.N);
    const ulong HD64 = ulong(p.HD);
    const ulong h_d_off = ulong(h) * ulong(p.D);

    device T* W_tile = weights + ulong(h) * L64 * L64 + ulong(row0) * L64;
    device T* V_tile = v_pack + ulong(h) * L64 * N64 + ulong(col0);
    const E2 extW{int32_t(p.L), int32_t(tileM)};
    const E2 extV{int32_t(tileN), int32_t(p.L)};
    const array<int32_t, 2> st_w{1, int32_t(p.L)};
    const array<int32_t, 2> st_v{1, int32_t(p.N)};
    tensor<device T, E2, tensor_inline> tW(W_tile, extW, st_w);
    tensor<device T, E2, tensor_inline> tV(V_tile, extV, st_v);

    auto ct = mm.template get_destination_cooperative_tensor<decltype(tW), decltype(tV), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < ct.get_capacity(); ++e) {
        if (ct.is_valid_element(e)) ct[e] = 0.0f;
    }
    mm.run(tW, tV, ct);

    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < ct.get_capacity(); ++e) {
        if (!ct.is_valid_element(e)) continue;
        const auto ix = ct.get_multidimensional_index(e);
        const uint i = row0 + uint(ix[1]);
        const uint rd = col0 + uint(ix[0]);
        if (full_tile || (i < p.L && rd < p.N)) {
            const uint r = afm_msa_m4_udiv_inv(rd, p.D, p.inv_D);
            const uint d = rd - r * p.D;
            const ulong o_idx = (ulong(r) * L64 + ulong(i)) * HD64 + h_d_off + ulong(d);
            const float val = ct[e];
            // Zero guard prevents 0 * NaN when an all-masked query row skips gate values.
            o_buf[o_idx] = (val == 0.0f) ? T(0.0f) : T(val * afm_msa_m4_sigmoid(float(gate[o_idx])));
        }
    }
}

kernel void afm_pwa_contract_m4_bf16(
    device bfloat* weights [[buffer(0)]],
    device bfloat* v_pack [[buffer(1)]],
    device const bfloat* gate [[buffer(2)]],
    device bfloat* o_buf [[buffer(3)]],
    constant AfmPwaContractParamsGpu& p [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    afm_pwa_contract_m4_impl<bfloat>(weights, v_pack, gate, o_buf, p, gid);
}

kernel void afm_pwa_contract_m4_f16(
    device half* weights [[buffer(0)]],
    device half* v_pack [[buffer(1)]],
    device const half* gate [[buffer(2)]],
    device half* o_buf [[buffer(3)]],
    constant AfmPwaContractParamsGpu& p [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    afm_pwa_contract_m4_impl<half>(weights, v_pack, gate, o_buf, p, gid);
}

// ---------------------------------------------------------------------------
// Kernel 3: Metal 4 FlashAttention for MSA Row Attn (+pair bias) and Strided
//           No-Transpose MSA Column Attn (D <= 128).
//   Row (is_col=0): Grid = ((L+31)/32, S, B*H), TG = (128, 1, 1)
//   Col (is_col=1): Grid = ((S+31)/32, L, B*H), TG = (128, 1, 1)
//   TG mem: 3*(32*128*2) + (32*32*2) + (3*32*4) + (32*4) = 27,136 B (26.5 KiB)
// ---------------------------------------------------------------------------
template <typename T, int32_t D_PAD>
inline void afm_msa_flash_m4_impl(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* pair_bias,
    device const float* msa_mask,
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
    uint  seq_len,
    uint  D,
    float scale,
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

    const float eff_scale = (scale != 0.0f) ? scale : rsqrt(float(D));
    const float scale_log2e = eff_scale * kMsaLog2e;
    const uint q_sg = q_base + sg_id * uint(QS);
    const bool sg_active = (q_sg < seq_len);

    for (uint idx = tid; idx < uQ_ELEMS; idx += 128u) {
        const uint ql = idx / uD_PAD;
        const uint d  = idx & uD_MASK;
        const uint q_idx = q_base + ql;
        if (q_idx < seq_len && d < D) {
            q_tg[idx] = q[qkv_line_base + ulong(q_idx) * qkv_seq_stride + ulong(d)];
        } else {
            q_tg[idx] = T(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using E2 = dextents<int32_t, 2>;
    threadgroup T* q_sg_ptr = q_tg + sg_id * uint(QS * D_PAD);
    threadgroup T* p_sg_ptr = p_tg + sg_id * uint(QS * BK);
    threadgroup float* c_sg_ptr = c_tg + sg_id * uint(QS);
    threadgroup float* m_sg_ptr = m_tg + sg_id * uint(QS);
    threadgroup float* l_sg_ptr = l_tg + sg_id * uint(QS);

    tensor<threadgroup T, E2, tensor_inline> tQ(q_sg_ptr, E2{D_PAD, QS}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tK(k_tg,     E2{D_PAD, BK}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tV(v_tg,     E2{D_PAD, BK}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tP(p_sg_ptr, E2{BK,    QS}, array<int32_t, 2>{1, BK});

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

    for (uint k0 = 0u; k0 < seq_len; k0 += uint(BK)) {
        if (tid < uint(BK)) {
            const uint kj = k0 + tid;
            bool active = (kj < seq_len);
            if (active && has_mask) {
                active = (msa_mask[mask_line_base + ulong(kj) * mask_seq_stride] > 0.0f);
            }
            k_active_tg[tid] = active ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_active = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < uint(BK); ++i) any_active |= k_active_tg[i];

        if (any_active != 0u) {
            for (uint idx = tid; idx < uKV_ELEMS; idx += 128u) {
                const uint kl = idx / uD_PAD;
                const uint d  = idx & uD_MASK;
                if (k_active_tg[kl] != 0u && d < D) {
                    const uint kj = k0 + kl;
                    const ulong off = qkv_line_base + ulong(kj) * qkv_seq_stride + ulong(d);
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
                        if (q_idx < seq_len && k_active_tg[kl] != 0u) {
                            float score_l2 = S[e] * scale_log2e;
                            if (has_bias) {
                                const uint kj = k0 + kl;
                                const ulong boff = bias_base + ulong(q_idx) * bias_q_stride + ulong(kj) * bias_k_stride;
                                score_l2 += float(pair_bias[boff]) * kMsaLog2e;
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
                    c_sg_ptr, extents<int32_t, QS>{});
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
            m_sg_ptr, extents<int32_t, QS>{});
        tensor<threadgroup float, extents<int32_t, QS>, tensor_inline> tL_sg(
            l_sg_ptr, extents<int32_t, QS>{});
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
                if (q_idx < seq_len && d < D) {
                    const float li = l_sg_ptr[ql];
                    const ulong off = qkv_line_base + ulong(q_idx) * qkv_seq_stride + ulong(d);
                    if (li > 0.0f) {
                        float val = O[e] / li;
                        if (has_gate) {
                            val *= afm_msa_m4_sigmoid(float(gate[off]));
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
            if (q_idx < seq_len) {
                const float li = l_sg_ptr[lane];
                const float mi = m_sg_ptr[lane];
                lse_out[lse_line_base + ulong(q_idx) * lse_seq_stride] =
                    (li > 0.0f) ? (mi * kMsaLn2 + log(li)) : -INFINITY;
            }
        }
    }
}

template <typename T>
inline void afm_msa_attn_fwd_m4_entry(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* pair_bias,
    device const float* msa_mask,
    device const T* gate,
    device T* out,
    device float* lse_out,
    constant AfmMsaAttnParamsGpu& p,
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
    if (p.B == 0u || p.S == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 128u) return;

    const bool is_col    = (p.flags & kMsaAttnFlagCol) != 0u;
    const bool has_bias  = !is_col && ((p.flags & kMsaAttnFlagHasBias) != 0u);
    const bool bias_bhlh = (p.flags & kMsaAttnFlagBiasBhlh) != 0u;
    const bool has_mask  = (p.flags & kMsaAttnFlagHasMask) != 0u;
    const bool has_gate  = (p.flags & kMsaAttnFlagHasGate) != 0u;
    const bool write_lse = (p.flags & kMsaAttnFlagWriteLse) != 0u;

    const uint q_base = tgid.x * 32u;
    const uint fixed_line = tgid.y;
    const uint bh = tgid.z;
    const uint b = afm_msa_m4_udiv(bh, p.H);
    const uint h = bh - b * p.H;
    const uint seq_len = is_col ? p.S : p.L;
    const uint num_lines = is_col ? p.L : p.S;
    if (q_base >= seq_len || fixed_line >= num_lines || b >= p.B) return;

    const ulong S = ulong(p.S);
    const ulong L = ulong(p.L);
    const ulong H = ulong(p.H);
    const ulong D = ulong(p.D);
    const ulong hd_stride = H * D;

    ulong qkv_line_base, qkv_seq_stride;
    ulong mask_line_base, mask_seq_stride;
    ulong lse_line_base, lse_seq_stride;
    if (is_col) {
        qkv_line_base = (ulong(b) * S * L + ulong(fixed_line)) * hd_stride + ulong(h) * D;
        qkv_seq_stride = L * hd_stride;
        mask_line_base = ulong(b) * S * L + ulong(fixed_line);
        mask_seq_stride = L;
        lse_line_base = (ulong(b) * S * L + ulong(fixed_line)) * H + ulong(h);
        lse_seq_stride = L * H;
    } else {
        qkv_line_base = ((ulong(b) * S + ulong(fixed_line)) * L) * hd_stride + ulong(h) * D;
        qkv_seq_stride = hd_stride;
        mask_line_base = (ulong(b) * S + ulong(fixed_line)) * L;
        mask_seq_stride = 1ul;
        lse_line_base = ((ulong(b) * S + ulong(fixed_line)) * L) * H + ulong(h);
        lse_seq_stride = H;
    }

    const ulong bias_base = bias_bhlh
        ? ((ulong(b) * H + ulong(h)) * L * L)
        : (ulong(b) * L * L * H + ulong(h));
    const ulong bias_q_stride = bias_bhlh ? L : (L * H);
    const ulong bias_k_stride = bias_bhlh ? 1ul : H;

    if (p.D <= 32u) {
        afm_msa_flash_m4_impl<T, 32>(
            q, k, v, pair_bias, msa_mask, gate, out, lse_out,
            qkv_line_base, qkv_seq_stride, mask_line_base, mask_seq_stride,
            bias_base, bias_q_stride, bias_k_stride, lse_line_base, lse_seq_stride,
            seq_len, p.D, p.scale, has_bias, has_mask, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);
    } else if (p.D <= 64u) {
        afm_msa_flash_m4_impl<T, 64>(
            q, k, v, pair_bias, msa_mask, gate, out, lse_out,
            qkv_line_base, qkv_seq_stride, mask_line_base, mask_seq_stride,
            bias_base, bias_q_stride, bias_k_stride, lse_line_base, lse_seq_stride,
            seq_len, p.D, p.scale, has_bias, has_mask, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);
    } else {
        afm_msa_flash_m4_impl<T, 128>(
            q, k, v, pair_bias, msa_mask, gate, out, lse_out,
            qkv_line_base, qkv_seq_stride, mask_line_base, mask_seq_stride,
            bias_base, bias_q_stride, bias_k_stride, lse_line_base, lse_seq_stride,
            seq_len, p.D, p.scale, has_bias, has_mask, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);
    }
}

#define DEFINE_AFM_MSA_ATTN_M4(SFX, T)                              \
kernel void afm_msa_attn_fwd_m4_##SFX(                              \
    device const T* q [[buffer(0)]],                                \
    device const T* k [[buffer(1)]],                                \
    device const T* v [[buffer(2)]],                                \
    device const T* pair_bias [[buffer(3)]],                        \
    device const float* msa_mask [[buffer(4)]],                     \
    device const T* gate [[buffer(5)]],                             \
    device T* out [[buffer(6)]],                                    \
    device float* lse_out [[buffer(7)]],                            \
    constant AfmMsaAttnParamsGpu& p [[buffer(8)]],                  \
    uint tid [[thread_index_in_threadgroup]],                       \
    uint sg_id [[simdgroup_index_in_threadgroup]],                  \
    uint lane [[thread_index_in_simdgroup]],                        \
    uint3 tgid [[threadgroup_position_in_grid]])                    \
{                                                                   \
    threadgroup T q_tg[32u * 128u];                                 \
    threadgroup T k_tg[32u * 128u];                                 \
    threadgroup T v_tg[32u * 128u];                                 \
    threadgroup T p_tg[32u * 32u];                                  \
    threadgroup float c_tg[4u * 8u];                                \
    threadgroup float m_tg[4u * 8u];                                \
    threadgroup float l_tg[4u * 8u];                                \
    threadgroup uint k_active_tg[32u];                              \
    afm_msa_attn_fwd_m4_entry<T>(                                   \
        q, k, v, pair_bias, msa_mask, gate, out, lse_out, p,        \
        tid, sg_id, lane, tgid,                                     \
        q_tg, k_tg, v_tg, p_tg, c_tg, m_tg, l_tg, k_active_tg);     \
}

DEFINE_AFM_MSA_ATTN_M4(bf16, bfloat)
DEFINE_AFM_MSA_ATTN_M4(f16, half)
