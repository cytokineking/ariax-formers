// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Complete fused quarter-blocked Triangle Multiplication kernels (Metal 4.0 / Apple10).
// Uses mpp::tensor_ops::matmul2d with exact FP32 accumulation (no FP16 1/1024 rescaling workaround).
//
// Self-contained MSL 4.0 compilation unit (-std=metal4.0, MTLLanguageVersion(4 << 16)):
//   - Stage 1: afm_trimul_proj_m4_{bf16,f16}
//       Fused projection + sigmoid gate + 0*NaN-safe mask + channel-major quarter scatter
//   - Stage 2: afm_trimul_contract_m4_{bf16,f16}
//       Batched outgoing (A @ B^T) / incoming (A^T @ B) contraction -> coalesced Y_plane[B,Cm,L,L]
//   - Stage 3: afm_trimul_out_m4_{bf16,f16}
//       Dual-accumulator (Y_ln @ W_out^T) * sigmoid(x_norm @ W_g^T) (+ optional residual)
//
// IMPORTANT: macOS 27 MPPTensorOpsMatMul2dImpl.h rejects `device const T*` in metal::tensor<...>;
// every tensor-backed buffer parameter below is intentionally declared `device T*`.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ---------------------------------------------------------------------------
// Frozen GPU parameter block (48 bytes; matches wave1_kernel_contract.md)
// ---------------------------------------------------------------------------
typedef struct AfmTriMulFullParamsGpu {
    uint32_t B;
    uint32_t L;
    uint32_t C;          // input/output pair channels (e.g. 64, 128, 256)
    uint32_t Cm;         // contraction channels (e.g. 64, 128)
    uint32_t c_start;    // quarter offset in [0, Cm) for channel-blocked contraction
    uint32_t c_chunk;    // channels in this quarter chunk (<= Cm - c_start, e.g. 32 or Cm)
    uint32_t flags;      // bit0: IS_INCOMING, bit1: HAS_MASK, bit2: HAS_IN_LN, bit3: HAS_IN_LN_BIAS,
                         // bit4: HAS_OUT_LN, bit5: HAS_OUT_LN_BIAS, bit6: HAS_RESIDUAL (out += z)
    float    eps_in;
    float    eps_out;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} AfmTriMulFullParamsGpu;

static_assert(sizeof(AfmTriMulFullParamsGpu) == 48u, "AfmTriMulFullParamsGpu must be 48 bytes");

// ---------------------------------------------------------------------------
// Numerical and indexing helpers
// ---------------------------------------------------------------------------
inline float afm_trimul_m4_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = precise::exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = precise::exp(x);
    return e / (1.0f + e);
}

inline uint afm_trimul_m4_udiv_inv(uint a, uint d, float inv_d) {
    if (a < 16777216u && d < 16777216u) {
        uint q = uint(float(a) * inv_d);
        while (q * d > a) --q;
        while (a - q * d >= d) ++q;
        return q;
    }
    return a / d;
}

// ---------------------------------------------------------------------------
// Stage 1: Fused Masked Projection + Gate + Channel-Major Quarter Scatter
//   a = (x_norm @ W_a^T) * sigmoid(x_norm @ W_ga^T) * mask  -> A_plane[B, c_chunk, L, L]
//   b = (x_norm @ W_b^T) * sigmoid(x_norm @ W_gb^T) * mask  -> B_plane[B, c_chunk, L, L]
//   Grid: ((c_chunk + 31) / 32, (B * L * L + 63) / 64, 1), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_trimul_proj_plane_m4(
    device T* x_norm,
    device T* W_val,
    device T* W_gate,
    device const float* mask,
    device T* out_plane,
    threadgroup T* tg_out,
    constant AfmTriMulFullParamsGpu& p,
    uint M,
    uint LL,
    ulong LL64,
    float inv_LL,
    uint c_eff,
    uint row0,
    uint col0,
    uint tid)
{
    constexpr int TM = 64;
    constexpr int TN = 32;
    constexpr uint TG_STRIDE = 65u;
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    using E2 = dextents<int32_t, 2>;
    const array<int32_t, 2> st_c = {1, int32_t(p.C)};
    tensor<device T, E2, tensor_inline> tX(x_norm, E2(int32_t(p.C), int32_t(M)), st_c);
    device T* Wv_q = W_val + ulong(p.c_start) * ulong(p.C);
    device T* Wg_q = W_gate + ulong(p.c_start) * ulong(p.C);
    tensor<device T, E2, tensor_inline> tWv(Wv_q, E2(int32_t(p.C), int32_t(c_eff)), st_c);
    tensor<device T, E2, tensor_inline> tWg(Wg_q, E2(int32_t(p.C), int32_t(c_eff)), st_c);

    auto mX = tX.slice(0, int32_t(row0));
    auto mWv = tWv.slice(0, int32_t(col0));
    auto mWg = tWg.slice(0, int32_t(col0));

    auto cv = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mWv), float>();
    auto cg = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mWg), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0; e < cv.get_capacity(); ++e) {
        if (cv.is_valid_element(e)) {
            cv[e] = 0.0f;
            cg[e] = 0.0f;
        }
    }
    op.run(mX, mWv, cv);
    op.run(mX, mWg, cg);

    const bool has_mask = (p.flags & 2u) != 0u;

    // Stage gated values into [32, 65] TG tile with exact 0 * NaN mask sanitization.
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0; e < cv.get_capacity(); ++e) {
        if (!cv.is_valid_element(e)) continue;
        const auto ix = cv.get_multidimensional_index(e);
        const uint c_loc = uint(ix[0]);
        const uint m_loc = uint(ix[1]);
        const uint c_local = col0 + c_loc;
        const uint m = row0 + m_loc;
        if (m >= M || c_local >= c_eff) continue;
        const float mval = has_mask ? mask[m] : 1.0f;
        if (mval == 0.0f) {
            tg_out[c_loc * TG_STRIDE + m_loc] = T(0.0f);
        } else {
            tg_out[c_loc * TG_STRIDE + m_loc] = T(cv[e] * afm_trimul_m4_sigmoid(cg[e]) * mval);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced channel-major scatter into [B, c_chunk, L, L].
    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
        const uint c_loc = idx >> 6u;  // 0..31
        const uint m_loc = idx & 63u;  // 0..63 (contiguous across simdgroup lanes)
        const uint c_local = col0 + c_loc;
        const uint m = row0 + m_loc;
        if (m >= M || c_local >= c_eff) continue;
        const uint b_idx = (p.B == 1u) ? 0u : afm_trimul_m4_udiv_inv(m, LL, inv_LL);
        const uint ij = m - b_idx * LL;
        const ulong dst_idx = (ulong(b_idx) * ulong(p.c_chunk) + ulong(c_local)) * LL64 + ulong(ij);
        out_plane[dst_idx] = tg_out[c_loc * TG_STRIDE + m_loc];
    }
}

template <typename T>
inline void afm_trimul_proj_m4_impl(
    device T* x_norm,
    device T* W_a,
    device T* W_ga,
    device T* W_b,
    device T* W_gb,
    device const float* mask,
    device T* A_plane,
    device T* B_plane,
    threadgroup T* tg_out,
    constant AfmTriMulFullParamsGpu& p,
    uint3 gid,
    uint tid)
{
    if (p.B == 0u || p.L == 0u || p.C == 0u || p.Cm == 0u ||
        p.c_chunk == 0u || p.c_start >= p.Cm) {
        return;
    }
    const ulong LL64 = ulong(p.L) * ulong(p.L);
    const ulong M64 = ulong(p.B) * LL64;
    if (LL64 == 0u || M64 == 0u || M64 > ulong(0x7fffffffu)) return;

    const uint LL = uint(LL64);
    const uint M = uint(M64);
    const uint c_eff = min(p.c_chunk, p.Cm - p.c_start);
    const uint col0 = gid.x * 32u;
    const uint row0 = gid.y * 64u;
    if (row0 >= M || col0 >= c_eff) return;

    const float inv_LL = 1.0f / float(LL);

    afm_trimul_proj_plane_m4<T>(
        x_norm, W_a, W_ga, mask, A_plane, tg_out, p,
        M, LL, LL64, inv_LL, c_eff, row0, col0, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    afm_trimul_proj_plane_m4<T>(
        x_norm, W_b, W_gb, mask, B_plane, tg_out, p,
        M, LL, LL64, inv_LL, c_eff, row0, col0, tid);
}

// ---------------------------------------------------------------------------
// Stage 2: Batched Metal 4 matmul2d Quarter Contraction -> Coalesced Y_plane[B,Cm,L,L]
//   Outgoing (!(flags & 1)): Y_plane[b,c_start+c,i,j] = sum_k A[b,c,i,k] * B[b,c,j,k]  (A @ B^T)
//   Incoming (flags & 1):    Y_plane[b,c_start+c,i,j] = sum_k A[b,c,k,i] * B[b,c,k,j]  (A^T @ B)
//   Grid: ((L + 63) / 64, (L + 63) / 64, B * c_chunk), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
template <typename T, bool IS_INCOMING>
inline void afm_trimul_contract_m4_run(
    device T* A_p,
    device T* B_p,
    device T* Y_plane,
    ulong y_plane_base,
    uint L,
    uint i0,
    uint j0)
{
    constexpr int TM = 64;
    constexpr int TN = 64;
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/IS_INCOMING,
        /*transpose_right=*/!IS_INCOMING,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    using E2 = dextents<int32_t, 2>;
    // Brace-init avoids C++ most-vexing-parse (Audit #1).
    const E2 ext{int32_t(L), int32_t(L)};
    const ulong L64 = ulong(L);
    const bool full_tile = (i0 + 64u <= L) && (j0 + 64u <= L);

    tensor<device T, E2, tensor_inline> tA(A_p, ext);
    tensor<device T, E2, tensor_inline> tB(B_p, ext);

    if (full_tile) {
        // Hardware-vectorized direct coalesced store into Y_plane[b, c_global, i0..+64, j0..+64].
        // Note: MPPTensorOpsMatMul2dImpl.h static-asserts elem_t == element_t in
        // cooperative_tensor::store, so float ct cannot store to half/bfloat tensor;
        // op.run(mA, mB, sY) dispatches directly to *_dv_{f16,b16}_dv_{f16,b16}_dv_{f16,b16}_v2
        // with relaxed_precision=false.
        device T* Y_tile = Y_plane + y_plane_base + ulong(i0) * L64;
        tensor<device T, E2, tensor_inline> tY(Y_tile, E2{int32_t(L), 64});
        auto sY = tY.template slice<64, 64>(int32_t(j0), 0);
        if constexpr (IS_INCOMING) {
            auto mA = tA.template slice<64, dynamic_extent>(int32_t(i0), 0);
            auto mB = tB.template slice<64, dynamic_extent>(int32_t(j0), 0);
            op.run(mA, mB, sY);
        } else {
            auto mA = tA.template slice<dynamic_extent, 64>(0, int32_t(i0));
            auto mB = tB.template slice<dynamic_extent, 64>(0, int32_t(j0));
            op.run(mA, mB, sY);
        }
        return;
    }

    auto mA = IS_INCOMING ? tA.slice(int32_t(i0), 0) : tA.slice(0, int32_t(i0));
    auto mB = IS_INCOMING ? tB.slice(int32_t(j0), 0) : tB.slice(0, int32_t(j0));

    auto ct = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
        if (ct.is_valid_element(e)) ct[e] = 0.0f;
    }
    op.run(mA, mB, ct);

    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
        if (!ct.is_valid_element(e)) continue;
        const auto ix = ct.get_multidimensional_index(e);
        const uint j = j0 + uint(ix[0]);
        const uint i = i0 + uint(ix[1]);
        if (i < L && j < L) {
            Y_plane[y_plane_base + ulong(i) * L64 + ulong(j)] = T(ct[e]);
        }
    }
}

template <typename T>
inline void afm_trimul_contract_m4_impl(
    device T* A_plane,
    device T* B_plane,
    device T* Y_plane,
    constant AfmTriMulFullParamsGpu& p,
    uint3 gid)
{
    if (p.B == 0u || p.L == 0u || p.Cm == 0u ||
        p.c_chunk == 0u || p.c_start >= p.Cm) {
        return;
    }
    const ulong LL64 = ulong(p.L) * ulong(p.L);
    if (LL64 == 0u || ulong(p.L) > ulong(0x7fffffffu)) return;

    const uint bc = gid.z;
    if (ulong(bc) >= ulong(p.B) * ulong(p.c_chunk)) return;

    const float inv_cc = 1.0f / float(p.c_chunk);
    const uint b_idx = (p.B == 1u) ? 0u : afm_trimul_m4_udiv_inv(bc, p.c_chunk, inv_cc);
    const uint c_local = bc - b_idx * p.c_chunk;
    const uint c_eff = min(p.c_chunk, p.Cm - p.c_start);
    const uint c_global = p.c_start + c_local;
    if (c_local >= c_eff || c_global >= p.Cm) return;

    const uint j0 = gid.x * 64u;
    const uint i0 = gid.y * 64u;
    if (i0 >= p.L || j0 >= p.L) return;

    const ulong plane_off = ulong(bc) * LL64;
    device T* A_p = A_plane + plane_off;
    device T* B_p = B_plane + plane_off;
    const ulong y_plane_base = (ulong(b_idx) * ulong(p.Cm) + ulong(c_global)) * LL64;

    if ((p.flags & 1u) != 0u) {
        afm_trimul_contract_m4_run<T, true>(A_p, B_p, Y_plane, y_plane_base, p.L, i0, j0);
    } else {
        afm_trimul_contract_m4_run<T, false>(A_p, B_p, Y_plane, y_plane_base, p.L, i0, j0);
    }
}

// ---------------------------------------------------------------------------
// Stage 3: Dual-Accumulator Output Projection * Sigmoid Output Gate (+ Optional Residual)
//   out[m, c] = (Y_ln @ W_out^T)[m, c] * sigmoid((x_norm @ W_g^T)[m, c])
//               + (HAS_RESIDUAL ? z_res[m, c] : 0)
//   Grid: ((C + 63) / 64, (B * L * L + 63) / 64, 1), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_trimul_out_m4_impl(
    device T* Y_ln,
    device T* x_norm,
    device T* W_out,
    device T* W_g,
    device const T* z_res,
    device T* out,
    constant AfmTriMulFullParamsGpu& p,
    uint3 gid)
{
    if (p.B == 0u || p.L == 0u || p.C == 0u || p.Cm == 0u) return;
    const ulong LL64 = ulong(p.L) * ulong(p.L);
    const ulong M64 = ulong(p.B) * LL64;
    if (LL64 == 0u || M64 == 0u || M64 > ulong(0x7fffffffu)) return;

    const uint M = uint(M64);
    const uint col0 = gid.x * 64u;
    const uint row0 = gid.y * 64u;
    if (row0 >= M || col0 >= p.C) return;

    constexpr int TM = 64;
    constexpr int TN = 64;
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    using E2 = dextents<int32_t, 2>;
    const array<int32_t, 2> st_cm = {1, int32_t(p.Cm)};
    const array<int32_t, 2> st_c  = {1, int32_t(p.C)};

    tensor<device T, E2, tensor_inline> tY(Y_ln, E2(int32_t(p.Cm), int32_t(M)), st_cm);
    tensor<device T, E2, tensor_inline> tWo(W_out, E2(int32_t(p.Cm), int32_t(p.C)), st_cm);
    tensor<device T, E2, tensor_inline> tX(x_norm, E2(int32_t(p.C), int32_t(M)), st_c);
    tensor<device T, E2, tensor_inline> tWg(W_g, E2(int32_t(p.C), int32_t(p.C)), st_c);

    auto mY  = tY.slice(0, int32_t(row0));
    auto mWo = tWo.slice(0, int32_t(col0));
    auto mX  = tX.slice(0, int32_t(row0));
    auto mWg = tWg.slice(0, int32_t(col0));

    auto cv = op.template get_destination_cooperative_tensor<decltype(mY), decltype(mWo), float>();
    auto cg = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mWg), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0; e < cv.get_capacity(); ++e) {
        if (cv.is_valid_element(e)) {
            cv[e] = 0.0f;
            cg[e] = 0.0f;
        }
    }
    op.run(mY, mWo, cv);
    op.run(mX, mWg, cg);

    const bool has_res = (p.flags & (1u << 6u)) != 0u;
    const ulong C64 = ulong(p.C);
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0; e < cv.get_capacity(); ++e) {
        if (!cv.is_valid_element(e)) continue;
        const auto ix = cv.get_multidimensional_index(e);
        const uint c = col0 + uint(ix[0]);
        const uint m = row0 + uint(ix[1]);
        if (m >= M || c >= p.C) continue;
        const ulong idx = ulong(m) * C64 + ulong(c);
        float val = cv[e] * afm_trimul_m4_sigmoid(cg[e]);
        if (has_res) val += float(z_res[idx]);
        out[idx] = T(val);
    }
}

// ---------------------------------------------------------------------------
// Kernel instantiations (BF16 / FP16)
// ---------------------------------------------------------------------------
#define DEFINE_AFM_TRIMUL_M4_KERNELS(SFX, T)                                        \
kernel void afm_trimul_proj_m4_##SFX(                                               \
    device T* x_norm [[buffer(0)]],                                                 \
    device T* W_a [[buffer(1)]],                                                    \
    device T* W_ga [[buffer(2)]],                                                   \
    device T* W_b [[buffer(3)]],                                                    \
    device T* W_gb [[buffer(4)]],                                                   \
    device const float* mask [[buffer(5)]],                                         \
    device T* A_plane [[buffer(6)]],                                                \
    device T* B_plane [[buffer(7)]],                                                \
    constant AfmTriMulFullParamsGpu& p [[buffer(8)]],                               \
    uint3 gid [[threadgroup_position_in_grid]],                                     \
    uint tid [[thread_index_in_threadgroup]])                                       \
{                                                                                   \
    threadgroup T tg_out[32u * 65u];                                                \
    afm_trimul_proj_m4_impl<T>(                                                     \
        x_norm, W_a, W_ga, W_b, W_gb, mask, A_plane, B_plane, tg_out, p, gid, tid); \
}                                                                                   \
kernel void afm_trimul_contract_m4_##SFX(                                           \
    device T* A_plane [[buffer(0)]],                                                \
    device T* B_plane [[buffer(1)]],                                                \
    device T* Y_plane [[buffer(2)]],                                                \
    constant AfmTriMulFullParamsGpu& p [[buffer(3)]],                               \
    uint3 gid [[threadgroup_position_in_grid]])                                     \
{                                                                                   \
    afm_trimul_contract_m4_impl<T>(A_plane, B_plane, Y_plane, p, gid);              \
}                                                                                   \
kernel void afm_trimul_out_m4_##SFX(                                                \
    device T* Y_ln [[buffer(0)]],                                                   \
    device T* x_norm [[buffer(1)]],                                                 \
    device T* W_out [[buffer(2)]],                                                  \
    device T* W_g [[buffer(3)]],                                                    \
    device const T* z_res [[buffer(4)]],                                            \
    device T* out [[buffer(5)]],                                                    \
    constant AfmTriMulFullParamsGpu& p [[buffer(6)]],                               \
    uint3 gid [[threadgroup_position_in_grid]])                                     \
{                                                                                   \
    afm_trimul_out_m4_impl<T>(Y_ln, x_norm, W_out, W_g, z_res, out, p, gid);        \
}

DEFINE_AFM_TRIMUL_M4_KERNELS(bf16, bfloat)
DEFINE_AFM_TRIMUL_M4_KERNELS(f16, half)
