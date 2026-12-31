// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Track 1A — Metal 4 (MSL 4.0) cooperative-tensor GEMM & fused SwiGLU kernels.
//   - afm_gemm_m4_{bf16,f16}: fused GEMM (direct hardware store fast path when
//     flags==0, unit alpha, interior 64x64 tile, K>0)
//   - afm_swiglu_up_m4_{bf16,f16}: fused SwiGLU up-gate (TG-coalesced writeback,
//     used by 2-stage M4 SwiGLU for C > 128)
//   - afm_pair_swiglu_fused_m4_{bf16,f16}: single-kernel TG-streamed zero-DRAM
//     SwiGLU for C <= 64 (8 KiB tg_h, 1x up-proj, strict FP32 accumulation)
//   - afm_pair_swiglu_fused_c128_m4_{bf16,f16}: single-kernel TG-streamed
//     zero-DRAM SwiGLU for 64 < C <= 128 (8 KiB tg_h, 1x up-proj, dual
//     down_acc0/down_acc1 register accumulators — 2x fewer FLOPs at C=128)
// Target: Apple10+ GPUs supporting Metal 4 (`-std=metal4.0`, MTLLanguageVersion(4<<16)).
// 100% self-contained: no local #include directives.
//
// Critical MSL 4.0 rule (verified on Apple M5 Max / macOS 27.0.1):
//   Never pass `device const T*` to `metal::tensor<...>`; macOS 27
//   MPPTensorOpsMatMul2dImpl.h static-asserts against `const T`. All buffer
//   inputs passed to `metal::tensor` are declared as `device T*`.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Shared GPU params struct (exact 8 fields = 32 bytes, matching wave1_kernel_contract.md).
struct alignas(16) AfmGemmParamsGpu {
    uint32_t M;      // rows of X / Out
    uint32_t N;      // cols of Out (or H_ff for SwiGLU up-projection)
    uint32_t K;      // inner dim (C or H_ff)
    uint32_t flags;  // bit0: HAS_BIAS, bit1: HAS_RESIDUAL, bit2: HAS_GATE,
                     // bit3: GATE_SILU (else sigmoid), bit4: ACT_RELU,
                     // bit5: ACT_SILU, bit6: HAS_LN, bit7: HAS_LN_BIAS
    float    eps;    // LayerNorm eps (when HAS_LN)
    float    alpha;  // output scale (0.0f treated as 1.0f)
    uint32_t pad0;
    uint32_t pad1;
};

static_assert(sizeof(AfmGemmParamsGpu) == 32u, "AfmGemmParamsGpu must be 32 bytes");

constant uint32_t AFM_GEMM_FLAG_HAS_BIAS     = (1u << 0);
constant uint32_t AFM_GEMM_FLAG_HAS_RESIDUAL = (1u << 1);
constant uint32_t AFM_GEMM_FLAG_HAS_GATE     = (1u << 2);
constant uint32_t AFM_GEMM_FLAG_GATE_SILU    = (1u << 3);
constant uint32_t AFM_GEMM_FLAG_ACT_RELU     = (1u << 4);
constant uint32_t AFM_GEMM_FLAG_ACT_SILU     = (1u << 5);

// Exact IEEE FP32 sigmoid & SiLU (no fast::exp).
inline float afm_m4_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

inline float afm_m4_silu(float x) {
    return x * afm_m4_sigmoid(x);
}

template <typename T, typename CT>
inline void afm_gemm_m4_epilogue(
    thread CT& ct,
    device const T* bias,
    device const T* residual,
    device const T* gate_or_aux,
    device T* out,
    constant AfmGemmParamsGpu& p,
    uint row0,
    uint col0,
    bool full_tile)
{
    const uint M = p.M;
    const uint N = p.N;
    const uint32_t flags = p.flags;
    const bool has_bias  = (flags & AFM_GEMM_FLAG_HAS_BIAS) != 0u;
    const bool has_res   = (flags & AFM_GEMM_FLAG_HAS_RESIDUAL) != 0u;
    const bool has_gate  = (flags & AFM_GEMM_FLAG_HAS_GATE) != 0u;
    const bool gate_silu = (flags & AFM_GEMM_FLAG_GATE_SILU) != 0u;
    const bool act_relu  = (flags & AFM_GEMM_FLAG_ACT_RELU) != 0u;
    const bool act_silu  = (flags & AFM_GEMM_FLAG_ACT_SILU) != 0u;
    const bool has_scale = (p.alpha != 0.0f && p.alpha != 1.0f);
    const float scale = has_scale ? p.alpha : 1.0f;

    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < ct.get_capacity(); ++e) {
        if (!ct.is_valid_element(e)) continue;
        const auto ix = ct.get_multidimensional_index(e);
        const uint row = row0 + uint(ix[1]);
        const uint col = col0 + uint(ix[0]);
        if (full_tile || (row < M && col < N)) {
            float v = ct[e];
            const ulong idx = ulong(row) * ulong(N) + ulong(col);
            if (has_bias)  v += float(bias[col]);
            if (act_relu)  v = max(v, 0.0f);
            if (act_silu)  v = afm_m4_silu(v);
            if (has_gate) {
                const float g = float(gate_or_aux[idx]);
                v *= gate_silu ? afm_m4_silu(g) : afm_m4_sigmoid(g);
            }
            if (has_scale) v *= scale;
            if (has_res)   v += float(residual[idx]);
            out[idx] = T(v);
        }
    }
}

// Exact bijective 2D L2 tile swizzle: groups GROUP_M rows of M per N-tile so
// wide-N GEMMs keep W L2-resident across M-tiles with zero extra registers or TG memory.
inline uint2 afm_m4_swizzle_tile(uint2 gid, uint2 grid_dims) {
    constexpr uint GROUP_M = 8u;
    const uint gx = grid_dims.x;
    const uint gy = grid_dims.y;
    if (gx == 0u || gy == 0u) return gid;
    const uint pid = gid.y * gx + gid.x;
    const uint num_pid_in_group = GROUP_M * gx;
    const uint group_id = pid / num_pid_in_group;
    const uint first_m = group_id * GROUP_M;
    const uint group_size_m = min(gy - first_m, GROUP_M);
    const uint pid_in_group = pid - group_id * num_pid_in_group;
    const uint tile_y = first_m + (pid_in_group % group_size_m);
    const uint tile_x = pid_in_group / group_size_m;
    return uint2(tile_x, tile_y);
}

template <typename T>
inline void afm_gemm_m4_impl(
    device T* X,
    device T* W,
    device const T* bias,
    device const T* residual,
    device const T* gate_or_aux,
    device T* out,
    constant AfmGemmParamsGpu& p,
    uint2 gid)
{
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    if (M == 0u || N == 0u) return;

    const uint row0 = gid.y * 64u;
    const uint col0 = gid.x * 64u;
    if (row0 >= M || col0 >= N) return;

    const uint tileM = min(64u, M - row0);
    const uint tileN = min(64u, N - col0);
    const bool full_tile = (tileM == 64u) && (tileN == 64u);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, dynamic_length_v<int>,
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> mm;

    // Offset row base pointers in 64-bit integer arithmetic to prevent M*K/N*K int32 overflow.
    device T* X_tile = X + ulong(row0) * ulong(K);
    device T* W_tile = W + ulong(col0) * ulong(K);

    if (full_tile) {
        auto tX = tensor<device T, dextents<int, 2>, tensor_inline>(
            X_tile, dextents<int, 2>(int(K), 64));
        auto tW = tensor<device T, dextents<int, 2>, tensor_inline>(
            W_tile, dextents<int, 2>(int(K), 64));
        auto sX = tX.template slice<dynamic_extent, 64>(0, 0);
        auto sW = tW.template slice<dynamic_extent, 64>(0, 0);
        // Hardware-vectorized direct store fast path for plain GEMM interior tiles.
        // Note: MPPTensorOpsMatMul2dImpl.h static-asserts elem_t == element_t in
        // cooperative_tensor::store, so float ct cannot store to half/bfloat tensor;
        // mm.run(sX, sW, sOut) dispatches directly to *_dv_{f16,b16}_dv_{f16,b16}_dv_{f16,b16}_v2
        // with relaxed_precision=false.
        if (p.flags == 0u && (p.alpha == 0.0f || p.alpha == 1.0f) && K > 0u) {
            device T* out_tile = out + ulong(row0) * ulong(N);
            auto tOut = tensor<device T, dextents<int, 2>, tensor_inline>(
                out_tile, dextents<int, 2>(int(N), 64));
            auto sOut = tOut.template slice<64, 64>(int(col0), 0);
            mm.run(sX, sW, sOut);
            return;
        }
        auto ct = mm.template get_destination_cooperative_tensor<decltype(sX), decltype(sW), float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < ct.get_capacity(); ++e) {
            if (ct.is_valid_element(e)) ct[e] = 0.0f;
        }
        if (K > 0u) {
            mm.run(sX, sW, ct);
        }
        afm_gemm_m4_epilogue<T>(ct, bias, residual, gate_or_aux, out, p, row0, col0, true);
    } else {
        auto tX = tensor<device T, dextents<int, 2>, tensor_inline>(
            X_tile, dextents<int, 2>(int(K), int(tileM)));
        auto tW = tensor<device T, dextents<int, 2>, tensor_inline>(
            W_tile, dextents<int, 2>(int(K), int(tileN)));
        auto ct = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < ct.get_capacity(); ++e) {
            if (ct.is_valid_element(e)) ct[e] = 0.0f;
        }
        if (K > 0u) {
            mm.run(tX, tW, ct);
        }
        afm_gemm_m4_epilogue<T>(ct, bias, residual, gate_or_aux, out, p, row0, col0, false);
    }
}

// Kernel 1A-1: General fused GEMM (grid = ((N+63)/64, (M+63)/64, 1), TG = (128,1,1))
kernel void afm_gemm_m4_bf16(
    device bfloat* X [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device const bfloat* residual [[buffer(3)]],
    device const bfloat* gate_or_aux [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant AfmGemmParamsGpu& p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 grid_dims [[threadgroups_per_grid]])
{
    const uint2 tile = afm_m4_swizzle_tile(gid, grid_dims);
    afm_gemm_m4_impl<bfloat>(X, W, bias, residual, gate_or_aux, out, p, tile);
}

kernel void afm_gemm_m4_f16(
    device half* X [[buffer(0)]],
    device half* W [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device const half* gate_or_aux [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant AfmGemmParamsGpu& p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 grid_dims [[threadgroups_per_grid]])
{
    const uint2 tile = afm_m4_swizzle_tile(gid, grid_dims);
    afm_gemm_m4_impl<half>(X, W, bias, residual, gate_or_aux, out, p, tile);
}

template <typename T, typename CT>
inline void afm_swiglu_up_m4_epilogue(
    thread CT& cg,
    thread CT& cv,
    device T* hidden_out,
    threadgroup T* tg_out,
    uint M,
    uint H,
    uint row0,
    uint col0,
    uint tileM,
    uint tileH,
    bool full_tile,
    uint tid)
{
    (void)M;
    if (full_tile) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < cg.get_capacity(); ++e) {
            if (!cg.is_valid_element(e)) continue;
            const auto ix = cg.get_multidimensional_index(e);
            tg_out[uint(ix[1]) * 64u + uint(ix[0])] = T(afm_m4_silu(cg[e]) * cv[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
            const uint r = idx >> 6u;
            const uint c = idx & 63u;
            hidden_out[ulong(row0 + r) * ulong(H) + ulong(col0 + c)] = tg_out[idx];
        }
        return;
    }

    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < cg.get_capacity(); ++e) {
        if (!cg.is_valid_element(e)) continue;
        const auto ix = cg.get_multidimensional_index(e);
        const uint r = uint(ix[1]);
        const uint c = uint(ix[0]);
        if (r < tileM && c < tileH) {
            tg_out[r * 64u + c] = T(afm_m4_silu(cg[e]) * cv[e]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total = tileM * 64u;
    for (uint idx = tid; idx < total; idx += 128u) {
        const uint r = idx >> 6u;
        const uint c = idx & 63u;
        if (c < tileH) {
            hidden_out[ulong(row0 + r) * ulong(H) + ulong(col0 + c)] = tg_out[idx];
        }
    }
}

template <typename T>
inline void afm_swiglu_up_m4_impl(
    device T* X,
    device T* W_gate,
    device T* W_val,
    device T* hidden_out,
    threadgroup T* tg_out,
    constant AfmGemmParamsGpu& p,
    uint2 gid,
    uint tid)
{
    const uint M = p.M;
    const uint H = p.N;
    const uint C = p.K;
    if (M == 0u || H == 0u) return;

    const uint row0 = gid.y * 64u;
    const uint col0 = gid.x * 64u;
    if (row0 >= M || col0 >= H) return;

    const uint tileM = min(64u, M - row0);
    const uint tileH = min(64u, H - col0);
    const bool full_tile = (tileM == 64u) && (tileH == 64u);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, dynamic_length_v<int>,
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> mm;

    device T* X_tile  = X      + ulong(row0) * ulong(C);
    device T* Wg_tile = W_gate + ulong(col0) * ulong(C);
    device T* Wv_tile = W_val  + ulong(col0) * ulong(C);

    if (full_tile) {
        auto tX  = tensor<device T, dextents<int, 2>, tensor_inline>(
            X_tile, dextents<int, 2>(int(C), 64));
        auto tWg = tensor<device T, dextents<int, 2>, tensor_inline>(
            Wg_tile, dextents<int, 2>(int(C), 64));
        auto tWv = tensor<device T, dextents<int, 2>, tensor_inline>(
            Wv_tile, dextents<int, 2>(int(C), 64));
        auto sX  = tX.template slice<dynamic_extent, 64>(0, 0);
        auto sWg = tWg.template slice<dynamic_extent, 64>(0, 0);
        auto sWv = tWv.template slice<dynamic_extent, 64>(0, 0);
        auto cg = mm.template get_destination_cooperative_tensor<decltype(sX), decltype(sWg), float>();
        auto cv = mm.template get_destination_cooperative_tensor<decltype(sX), decltype(sWv), float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < cg.get_capacity(); ++e) {
            if (cg.is_valid_element(e)) {
                cg[e] = 0.0f;
                cv[e] = 0.0f;
            }
        }
        if (C > 0u) {
            mm.run(sX, sWg, cg);
            mm.run(sX, sWv, cv);
        }
        afm_swiglu_up_m4_epilogue<T>(
            cg, cv, hidden_out, tg_out, M, H, row0, col0, tileM, tileH, true, tid);
    } else {
        auto tX  = tensor<device T, dextents<int, 2>, tensor_inline>(
            X_tile, dextents<int, 2>(int(C), int(tileM)));
        auto tWg = tensor<device T, dextents<int, 2>, tensor_inline>(
            Wg_tile, dextents<int, 2>(int(C), int(tileH)));
        auto tWv = tensor<device T, dextents<int, 2>, tensor_inline>(
            Wv_tile, dextents<int, 2>(int(C), int(tileH)));
        auto cg = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tWg), float>();
        auto cv = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tWv), float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < cg.get_capacity(); ++e) {
            if (cg.is_valid_element(e)) {
                cg[e] = 0.0f;
                cv[e] = 0.0f;
            }
        }
        if (C > 0u) {
            mm.run(tX, tWg, cg);
            mm.run(tX, tWv, cv);
        }
        afm_swiglu_up_m4_epilogue<T>(
            cg, cv, hidden_out, tg_out, M, H, row0, col0, tileM, tileH, false, tid);
    }
}

// Kernel 1A-3: Fused SwiGLU up-gate with TG-coalesced row-major writeback
// (grid = ((H+63)/64, (M+63)/64, 1), TG = (128,1,1), TG mem = 8 KiB)
kernel void afm_swiglu_up_m4_bf16(
    device bfloat* X [[buffer(0)]],
    device bfloat* W_gate [[buffer(1)]],
    device bfloat* W_val [[buffer(2)]],
    device bfloat* hidden_out [[buffer(3)]],
    constant AfmGemmParamsGpu& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 grid_dims [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat tg_out[64u * 64u];
    const uint2 tile = afm_m4_swizzle_tile(gid, grid_dims);
    afm_swiglu_up_m4_impl<bfloat>(X, W_gate, W_val, hidden_out, tg_out, p, tile, tid);
}

kernel void afm_swiglu_up_m4_f16(
    device half* X [[buffer(0)]],
    device half* W_gate [[buffer(1)]],
    device half* W_val [[buffer(2)]],
    device half* hidden_out [[buffer(3)]],
    constant AfmGemmParamsGpu& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 grid_dims [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half tg_out[64u * 64u];
    const uint2 tile = afm_m4_swizzle_tile(gid, grid_dims);
    afm_swiglu_up_m4_impl<half>(X, W_gate, W_val, hidden_out, tg_out, p, tile, tid);
}

// ---------------------------------------------------------------------------
// Kernel 1A-4: Single-kernel TG-streamed zero-DRAM fused SwiGLU
//   out = ((silu(X @ W_gate^T) * (X @ W_val^T)) @ W_down^T + b_down_f32) * alpha + residual
//   Grid: ((C + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
//   TG memory: tg_h[64 * 64] = 8,192 B (bf16/f16); zero [M, H] DRAM materialization.
//   Strict FP32 accumulation across all h0 chunks and FP32 b_down_f32 / residual epilogue.
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_pair_swiglu_fused_m4_impl(
    device T* X,
    device T* W_gate,
    device T* W_val,
    device T* W_down,
    device const float* b_down_f32,
    device const T* residual,
    device T* out,
    threadgroup T* tg_h,
    constant AfmGemmParamsGpu& p,
    uint2 gid,
    uint tid)
{
    const uint M = p.M;
    const uint H = p.N;
    const uint C = p.K;
    if (M == 0u || C == 0u) return;

    const uint row0 = gid.y * 64u;
    const uint col0 = gid.x * 64u;
    if (row0 >= M || col0 >= C) return;

    const uint tileM = min(64u, M - row0);
    const uint tileC = min(64u, C - col0);
    const bool full_out_tile = (tileM == 64u) && (tileC == 64u);

    constexpr auto desc_up = matmul2d_descriptor(
        64, 64, dynamic_length_v<int>,
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_up, execution_simdgroups<4>> mm_up;

    constexpr auto desc_down = matmul2d_descriptor(
        64, 64, dynamic_length_v<int>,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_down, execution_simdgroups<4>> mm_down;

    // Accumulate full [tileM, tileC] down-projection in strict FP32 across H chunks.
    auto down_acc = mm_down.template get_destination_cooperative_tensor<
        tensor<threadgroup T, dextents<int, 2>, tensor_inline>,
        tensor<device T, dextents<int, 2>, tensor_inline>,
        float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < down_acc.get_capacity(); ++e) {
        if (down_acc.is_valid_element(e)) down_acc[e] = 0.0f;
    }

    device T* X_tile = X + ulong(row0) * ulong(C);
    device T* Wd_row_base = W_down + ulong(col0) * ulong(H);

    for (uint h0 = 0u; h0 < H; h0 += 64u) {
        const uint cur_h = min(64u, H - h0);
        device T* Wg_tile = W_gate + ulong(h0) * ulong(C);
        device T* Wv_tile = W_val  + ulong(h0) * ulong(C);

        // Scope cg/cv so their registers are released before mm_down.run().
        {
            if (cur_h == 64u && tileM == 64u) {
                auto tX  = tensor<device T, dextents<int, 2>, tensor_inline>(
                    X_tile, dextents<int, 2>(int(C), 64));
                auto tWg = tensor<device T, dextents<int, 2>, tensor_inline>(
                    Wg_tile, dextents<int, 2>(int(C), 64));
                auto tWv = tensor<device T, dextents<int, 2>, tensor_inline>(
                    Wv_tile, dextents<int, 2>(int(C), 64));
                auto sX  = tX.template slice<dynamic_extent, 64>(0, 0);
                auto sWg = tWg.template slice<dynamic_extent, 64>(0, 0);
                auto sWv = tWv.template slice<dynamic_extent, 64>(0, 0);
                auto cg = mm_up.template get_destination_cooperative_tensor<decltype(sX), decltype(sWg), float>();
                auto cv = mm_up.template get_destination_cooperative_tensor<decltype(sX), decltype(sWv), float>();
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < cg.get_capacity(); ++e) {
                    if (cg.is_valid_element(e)) {
                        cg[e] = 0.0f;
                        cv[e] = 0.0f;
                    }
                }
                mm_up.run(sX, sWg, cg);
                mm_up.run(sX, sWv, cv);
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < cg.get_capacity(); ++e) {
                    if (!cg.is_valid_element(e)) continue;
                    const auto ix = cg.get_multidimensional_index(e);
                    tg_h[uint(ix[1]) * 64u + uint(ix[0])] = T(afm_m4_silu(cg[e]) * cv[e]);
                }
            } else {
                auto tX  = tensor<device T, dextents<int, 2>, tensor_inline>(
                    X_tile, dextents<int, 2>(int(C), int(tileM)));
                auto tWg = tensor<device T, dextents<int, 2>, tensor_inline>(
                    Wg_tile, dextents<int, 2>(int(C), int(cur_h)));
                auto tWv = tensor<device T, dextents<int, 2>, tensor_inline>(
                    Wv_tile, dextents<int, 2>(int(C), int(cur_h)));
                auto cg = mm_up.template get_destination_cooperative_tensor<decltype(tX), decltype(tWg), float>();
                auto cv = mm_up.template get_destination_cooperative_tensor<decltype(tX), decltype(tWv), float>();
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < cg.get_capacity(); ++e) {
                    if (cg.is_valid_element(e)) {
                        cg[e] = 0.0f;
                        cv[e] = 0.0f;
                    }
                }
                mm_up.run(tX, tWg, cg);
                mm_up.run(tX, tWv, cv);
                // Pack with exact stride cur_h so tH_tail matches W_down tail with zero padding.
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < cg.get_capacity(); ++e) {
                    if (!cg.is_valid_element(e)) continue;
                    const auto ix = cg.get_multidimensional_index(e);
                    const uint r = uint(ix[1]);
                    const uint c = uint(ix[0]);
                    if (r < tileM && c < cur_h) {
                        tg_h[r * cur_h + c] = T(afm_m4_silu(cg[e]) * cv[e]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cur_h == 64u && tileM == 64u && tileC == 64u) {
            auto tH_full = tensor<threadgroup T, dextents<int, 2>, tensor_inline>(
                tg_h, dextents<int, 2>(64, 64));
            auto sH = tH_full.template slice<64, 64>(0, 0);
            auto tWd_full = tensor<device T, dextents<int, 2>, tensor_inline>(
                Wd_row_base, dextents<int, 2>(int(H), 64));
            auto sWd = tWd_full.template slice<64, 64>(int(h0), 0);
            mm_down.run(sH, sWd, down_acc);
        } else {
            auto tH_tail = tensor<threadgroup T, dextents<int, 2>, tensor_inline>(
                tg_h, dextents<int, 2>(int(cur_h), int(tileM)));
            auto tWd_tail = tensor<device T, dextents<int, 2>, tensor_inline>(
                Wd_row_base + ulong(h0),
                dextents<int, 2>(int(cur_h), int(tileC)),
                array<int, 2>{1, int(H)});
            mm_down.run(tH_tail, tWd_tail, down_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t flags = p.flags;
    const bool has_bias  = (flags & AFM_GEMM_FLAG_HAS_BIAS) != 0u;
    const bool has_res   = (flags & AFM_GEMM_FLAG_HAS_RESIDUAL) != 0u;
    const bool has_scale = (p.alpha != 0.0f && p.alpha != 1.0f);
    const float scale = has_scale ? p.alpha : 1.0f;

    // Fast coalesced epilogue via tg_h (8 KiB, free after trailing loop barrier) for
    // plain interior tiles; avoids float->half/bfloat cooperative_tensor::store static_assert.
    if (flags == 0u && !has_scale && full_out_tile) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < down_acc.get_capacity(); ++e) {
            if (!down_acc.is_valid_element(e)) continue;
            const auto ix = down_acc.get_multidimensional_index(e);
            tg_h[uint(ix[1]) * 64u + uint(ix[0])] = T(down_acc[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
            const uint r = idx >> 6u;
            const uint c = idx & 63u;
            out[ulong(row0 + r) * ulong(C) + ulong(col0 + c)] = tg_h[idx];
        }
        return;
    }

    // Exact FP32 bias / scale / residual epilogue (also handles boundary tiles).
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < down_acc.get_capacity(); ++e) {
        if (!down_acc.is_valid_element(e)) continue;
        const auto ix = down_acc.get_multidimensional_index(e);
        const uint row = row0 + uint(ix[1]);
        const uint col = col0 + uint(ix[0]);
        if (full_out_tile || (row < M && col < C)) {
            float v = down_acc[e];
            if (has_bias)  v += b_down_f32[col];
            if (has_scale) v *= scale;
            const ulong idx = ulong(row) * ulong(C) + ulong(col);
            if (has_res)   v += float(residual[idx]);
            out[idx] = T(v);
        }
    }
}

template <typename T, typename CT>
inline void afm_pair_swiglu_m4_store_tile(
    thread CT& down_acc,
    device const float* b_down_f32,
    device const T* residual,
    device T* out,
    threadgroup T* tg_h,
    constant AfmGemmParamsGpu& p,
    uint row0,
    uint col0,
    uint tileM,
    uint tileC,
    uint tid,
    bool barrier_after_tg_reuse)
{
    const uint M = p.M;
    const uint C = p.K;
    const uint32_t flags = p.flags;
    const bool has_bias  = (flags & AFM_GEMM_FLAG_HAS_BIAS) != 0u;
    const bool has_res   = (flags & AFM_GEMM_FLAG_HAS_RESIDUAL) != 0u;
    const bool has_scale = (p.alpha != 0.0f && p.alpha != 1.0f);
    const float scale = has_scale ? p.alpha : 1.0f;
    const bool full_out_tile = (tileM == 64u) && (tileC == 64u);

    // Fast coalesced epilogue via tg_h (8 KiB, free after trailing loop barrier) for
    // plain interior tiles; avoids float->half/bfloat cooperative_tensor::store static_assert.
    if (flags == 0u && !has_scale && full_out_tile) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < down_acc.get_capacity(); ++e) {
            if (!down_acc.is_valid_element(e)) continue;
            const auto ix = down_acc.get_multidimensional_index(e);
            tg_h[uint(ix[1]) * 64u + uint(ix[0])] = T(down_acc[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
            const uint r = idx >> 6u;
            const uint c = idx & 63u;
            out[ulong(row0 + r) * ulong(C) + ulong(col0 + c)] = tg_h[idx];
        }
        if (barrier_after_tg_reuse) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Exact FP32 bias / scale / residual epilogue (also handles boundary tiles).
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < down_acc.get_capacity(); ++e) {
        if (!down_acc.is_valid_element(e)) continue;
        const auto ix = down_acc.get_multidimensional_index(e);
        const uint row = row0 + uint(ix[1]);
        const uint col = col0 + uint(ix[0]);
        if (full_out_tile || (row < M && col < C)) {
            float v = down_acc[e];
            if (has_bias)  v += b_down_f32[col];
            if (has_scale) v *= scale;
            const ulong idx = ulong(row) * ulong(C) + ulong(col);
            if (has_res)   v += float(residual[idx]);
            out[idx] = T(v);
        }
    }
}

kernel void afm_pair_swiglu_fused_m4_bf16(
    device bfloat* X [[buffer(0)]],
    device bfloat* W_gate [[buffer(1)]],
    device bfloat* W_val [[buffer(2)]],
    device bfloat* W_down [[buffer(3)]],
    device const float* b_down_f32 [[buffer(4)]],
    device const bfloat* residual [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant AfmGemmParamsGpu& p [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat tg_h[64u * 64u];
    afm_pair_swiglu_fused_m4_impl<bfloat>(
        X, W_gate, W_val, W_down, b_down_f32, residual, out, tg_h, p, gid, tid);
}

kernel void afm_pair_swiglu_fused_m4_f16(
    device half* X [[buffer(0)]],
    device half* W_gate [[buffer(1)]],
    device half* W_val [[buffer(2)]],
    device half* W_down [[buffer(3)]],
    device const float* b_down_f32 [[buffer(4)]],
    device const half* residual [[buffer(5)]],
    device half* out [[buffer(6)]],
    constant AfmGemmParamsGpu& p [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half tg_h[64u * 64u];
    afm_pair_swiglu_fused_m4_impl<half>(
        X, W_gate, W_val, W_down, b_down_f32, residual, out, tg_h, p, gid, tid);
}

// ---------------------------------------------------------------------------
// Kernel 1A-5: Single-kernel TG-streamed zero-DRAM fused SwiGLU for C <= 128
//   Grid: (1, (M + 63) / 64, 1), TG: (128, 1, 1)
//   TG memory: tg_h[64 * 64] = 8,192 B (bf16/f16); computes X @ W_gate^T and
//   X @ W_val^T EXACTLY ONCE per h0 chunk and accumulates BOTH down_acc0
//   (cols 0..63) and down_acc1 (cols 64..C-1) directly in FP32 registers.
//   Eliminates the 2x redundant up-projection recomputation of C=128.
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_pair_swiglu_fused_c128_m4_impl(
    device T* X,
    device T* W_gate,
    device T* W_val,
    device T* W_down,
    device const float* b_down_f32,
    device const T* residual,
    device T* out,
    threadgroup T* tg_h,
    constant AfmGemmParamsGpu& p,
    uint2 gid,
    uint tid)
{
    const uint M = p.M;
    const uint H = p.N;
    const uint C = p.K;
    if (M == 0u || C == 0u || C > 128u) return;

    const uint row0 = gid.y * 64u;
    if (gid.x != 0u || row0 >= M) return;

    const uint tileM = min(64u, M - row0);
    const uint tileC0 = min(64u, C);
    const bool has_col1 = (C > 64u);
    const uint tileC1 = has_col1 ? (C - 64u) : 0u;

    constexpr auto desc_up = matmul2d_descriptor(
        64, 64, dynamic_length_v<int>,
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_up, execution_simdgroups<4>> mm_up;

    constexpr auto desc_down = matmul2d_descriptor(
        64, 64, dynamic_length_v<int>,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_down, execution_simdgroups<4>> mm_down;

    auto down_acc0 = mm_down.template get_destination_cooperative_tensor<
        tensor<threadgroup T, dextents<int, 2>, tensor_inline>,
        tensor<device T, dextents<int, 2>, tensor_inline>,
        float>();
    auto down_acc1 = mm_down.template get_destination_cooperative_tensor<
        tensor<threadgroup T, dextents<int, 2>, tensor_inline>,
        tensor<device T, dextents<int, 2>, tensor_inline>,
        float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < down_acc0.get_capacity(); ++e) {
        if (down_acc0.is_valid_element(e)) {
            down_acc0[e] = 0.0f;
            down_acc1[e] = 0.0f;
        }
    }

    device T* X_tile = X + ulong(row0) * ulong(C);
    device T* Wd0_row_base = W_down;
    device T* Wd1_row_base = W_down + ulong(64u) * ulong(H);

    for (uint h0 = 0u; h0 < H; h0 += 64u) {
        const uint cur_h = min(64u, H - h0);
        device T* Wg_tile = W_gate + ulong(h0) * ulong(C);
        device T* Wv_tile = W_val  + ulong(h0) * ulong(C);

        // Compute X @ W_gate^T and X @ W_val^T ONCE into tg_h; scope cg/cv
        // so their registers are released before mm_down.run().
        {
            if (cur_h == 64u && tileM == 64u) {
                auto tX  = tensor<device T, dextents<int, 2>, tensor_inline>(
                    X_tile, dextents<int, 2>(int(C), 64));
                auto tWg = tensor<device T, dextents<int, 2>, tensor_inline>(
                    Wg_tile, dextents<int, 2>(int(C), 64));
                auto tWv = tensor<device T, dextents<int, 2>, tensor_inline>(
                    Wv_tile, dextents<int, 2>(int(C), 64));
                auto sX  = tX.template slice<dynamic_extent, 64>(0, 0);
                auto sWg = tWg.template slice<dynamic_extent, 64>(0, 0);
                auto sWv = tWv.template slice<dynamic_extent, 64>(0, 0);
                auto cg = mm_up.template get_destination_cooperative_tensor<decltype(sX), decltype(sWg), float>();
                auto cv = mm_up.template get_destination_cooperative_tensor<decltype(sX), decltype(sWv), float>();
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < cg.get_capacity(); ++e) {
                    if (cg.is_valid_element(e)) {
                        cg[e] = 0.0f;
                        cv[e] = 0.0f;
                    }
                }
                mm_up.run(sX, sWg, cg);
                mm_up.run(sX, sWv, cv);
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < cg.get_capacity(); ++e) {
                    if (!cg.is_valid_element(e)) continue;
                    const auto ix = cg.get_multidimensional_index(e);
                    tg_h[uint(ix[1]) * 64u + uint(ix[0])] = T(afm_m4_silu(cg[e]) * cv[e]);
                }
            } else {
                auto tX  = tensor<device T, dextents<int, 2>, tensor_inline>(
                    X_tile, dextents<int, 2>(int(C), int(tileM)));
                auto tWg = tensor<device T, dextents<int, 2>, tensor_inline>(
                    Wg_tile, dextents<int, 2>(int(C), int(cur_h)));
                auto tWv = tensor<device T, dextents<int, 2>, tensor_inline>(
                    Wv_tile, dextents<int, 2>(int(C), int(cur_h)));
                auto cg = mm_up.template get_destination_cooperative_tensor<decltype(tX), decltype(tWg), float>();
                auto cv = mm_up.template get_destination_cooperative_tensor<decltype(tX), decltype(tWv), float>();
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < cg.get_capacity(); ++e) {
                    if (cg.is_valid_element(e)) {
                        cg[e] = 0.0f;
                        cv[e] = 0.0f;
                    }
                }
                mm_up.run(tX, tWg, cg);
                mm_up.run(tX, tWv, cv);
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < cg.get_capacity(); ++e) {
                    if (!cg.is_valid_element(e)) continue;
                    const auto ix = cg.get_multidimensional_index(e);
                    const uint r = uint(ix[1]);
                    const uint c = uint(ix[0]);
                    if (r < tileM && c < cur_h) {
                        tg_h[r * cur_h + c] = T(afm_m4_silu(cg[e]) * cv[e]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Down-projection half 0: cols 0..tileC0-1
        if (cur_h == 64u && tileM == 64u && tileC0 == 64u) {
            auto tH_full = tensor<threadgroup T, dextents<int, 2>, tensor_inline>(
                tg_h, dextents<int, 2>(64, 64));
            auto sH = tH_full.template slice<64, 64>(0, 0);
            auto tWd0_full = tensor<device T, dextents<int, 2>, tensor_inline>(
                Wd0_row_base, dextents<int, 2>(int(H), 64));
            auto sWd0 = tWd0_full.template slice<64, 64>(int(h0), 0);
            mm_down.run(sH, sWd0, down_acc0);
        } else {
            auto tH_tail = tensor<threadgroup T, dextents<int, 2>, tensor_inline>(
                tg_h, dextents<int, 2>(int(cur_h), int(tileM)));
            auto tWd0_tail = tensor<device T, dextents<int, 2>, tensor_inline>(
                Wd0_row_base + ulong(h0),
                dextents<int, 2>(int(cur_h), int(tileC0)),
                array<int, 2>{1, int(H)});
            mm_down.run(tH_tail, tWd0_tail, down_acc0);
        }

        // Down-projection half 1: cols 64..C-1 (reuses tg_h read-only)
        if (has_col1) {
            if (cur_h == 64u && tileM == 64u && tileC1 == 64u) {
                auto tH_full = tensor<threadgroup T, dextents<int, 2>, tensor_inline>(
                    tg_h, dextents<int, 2>(64, 64));
                auto sH = tH_full.template slice<64, 64>(0, 0);
                auto tWd1_full = tensor<device T, dextents<int, 2>, tensor_inline>(
                    Wd1_row_base, dextents<int, 2>(int(H), 64));
                auto sWd1 = tWd1_full.template slice<64, 64>(int(h0), 0);
                mm_down.run(sH, sWd1, down_acc1);
            } else {
                auto tH_tail = tensor<threadgroup T, dextents<int, 2>, tensor_inline>(
                    tg_h, dextents<int, 2>(int(cur_h), int(tileM)));
                auto tWd1_tail = tensor<device T, dextents<int, 2>, tensor_inline>(
                    Wd1_row_base + ulong(h0),
                    dextents<int, 2>(int(cur_h), int(tileC1)),
                    array<int, 2>{1, int(H)});
                mm_down.run(tH_tail, tWd1_tail, down_acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    afm_pair_swiglu_m4_store_tile<T>(
        down_acc0, b_down_f32, residual, out, tg_h, p,
        row0, 0u, tileM, tileC0, tid, has_col1);
    if (has_col1) {
        afm_pair_swiglu_m4_store_tile<T>(
            down_acc1, b_down_f32, residual, out, tg_h, p,
            row0, 64u, tileM, tileC1, tid, false);
    }
}

kernel void afm_pair_swiglu_fused_c128_m4_bf16(
    device bfloat* X [[buffer(0)]],
    device bfloat* W_gate [[buffer(1)]],
    device bfloat* W_val [[buffer(2)]],
    device bfloat* W_down [[buffer(3)]],
    device const float* b_down_f32 [[buffer(4)]],
    device const bfloat* residual [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant AfmGemmParamsGpu& p [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat tg_h[64u * 64u];
    afm_pair_swiglu_fused_c128_m4_impl<bfloat>(
        X, W_gate, W_val, W_down, b_down_f32, residual, out, tg_h, p, gid, tid);
}

kernel void afm_pair_swiglu_fused_c128_m4_f16(
    device half* X [[buffer(0)]],
    device half* W_gate [[buffer(1)]],
    device half* W_val [[buffer(2)]],
    device half* W_down [[buffer(3)]],
    device const float* b_down_f32 [[buffer(4)]],
    device const half* residual [[buffer(5)]],
    device half* out [[buffer(6)]],
    constant AfmGemmParamsGpu& p [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half tg_h[64u * 64u];
    afm_pair_swiglu_fused_c128_m4_impl<half>(
        X, W_gate, W_val, W_down, b_down_f32, residual, out, tg_h, p, gid, tid);
}

// ---------------------------------------------------------------------------
// Kernel 1A-6: High-occupancy small-M wide-N Metal 4 GEMM (BM=32, BN=64, BK=32)
//   Designed for small-M wide-N projections (M <= 512 && N >= 1024 && M >= 32),
//   e.g. ESM-C L=256/512, C=1152, N=3456 (QKV) and N=3072 (FFN up/gate).
//   At M=256, N=3456 this launches 54 x 8 = 432 threadgroups (10.8 waves on
//   40 GPU cores vs 2.7 waves with BM=64, BN=128).
//   Grid: ((N + 63) / 64, (M + 31) / 32, 1), TG: (128, 1, 1), 0 B TG mem.
//   - Same buffer indices 0..6 and AfmGemmParamsGpu as afm_gemm_m4_{bf16,f16}.
//   - 2D L2 tile swizzle (GROUP_M = 8 via afm_m4_swizzle_tile).
//   - Plain interior fast path (flags==0, unit alpha, K>0): direct hardware
//     mm_mul.run(sX, sW, sOut) stores with 0 B static threadgroup memory.
//   - Epilogue / aligned-K path: static matmul2d_descriptor(32, 64, 32, ...)
//     BK=32 multiply_accumulate cooperative-tensor loop with FP32 epilogue.
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_gemm_m4_wide_impl(
    device T* X,
    device T* W,
    device const T* bias,
    device const T* residual,
    device const T* gate_or_aux,
    device T* out,
    constant AfmGemmParamsGpu& p,
    uint2 gid)
{
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    if (M == 0u || N == 0u) return;

    const uint row0 = gid.y * 32u;
    const uint col0 = gid.x * 64u;
    if (row0 >= M || col0 >= N) return;

    const uint tileM = min(32u, M - row0);
    const uint tileN = min(64u, N - col0);
    const bool full_tile = (tileM == 32u) && (tileN == 64u);
    const bool plain_epilogue = (p.flags == 0u) && (p.alpha == 0.0f || p.alpha == 1.0f);

    device T* X_tile = X + ulong(row0) * ulong(K);
    device T* W_tile = W + ulong(col0) * ulong(K);

    constexpr auto desc_dyn_mul = matmul2d_descriptor(
        32, 64, dynamic_length_v<int>,
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_dyn_mul, execution_simdgroups<4>> mm_mul;

    // Direct-store fast path (0 B static TG memory): interior 32x64 tile, no epilogue.
    if (plain_epilogue && K > 0u && full_tile) {
        auto tX = tensor<device T, dextents<int, 2>, tensor_inline>(
            X_tile, dextents<int, 2>(int(K), 32));
        auto tW = tensor<device T, dextents<int, 2>, tensor_inline>(
            W_tile, dextents<int, 2>(int(K), 64));
        auto sX = tX.template slice<dynamic_extent, 32>(0, 0);
        auto sW = tW.template slice<dynamic_extent, 64>(0, 0);
        device T* out_tile = out + ulong(row0) * ulong(N);
        auto tOut = tensor<device T, dextents<int, 2>, tensor_inline>(
            out_tile, dextents<int, 2>(int(N), 32));
        auto sOut = tOut.template slice<64, 32>(int(col0), 0);
        mm_mul.run(sX, sW, sOut);
        return;
    }

    // Aligned static BK=32 cooperative-tensor path for fused epilogue on full 32x64 tiles.
    if (full_tile && K > 0u && (K & 31u) == 0u) {
        constexpr auto desc_k32 = matmul2d_descriptor(
            32, 64, 32,
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_k32, execution_simdgroups<4>> mm_k32;

        auto tX_full = tensor<device T, dextents<int, 2>, tensor_inline>(
            X_tile, dextents<int, 2>(int(K), 32));
        auto tW_full = tensor<device T, dextents<int, 2>, tensor_inline>(
            W_tile, dextents<int, 2>(int(K), 64));
        auto sX_init = tX_full.template slice<32, 32>(0, 0);
        auto sW_init = tW_full.template slice<32, 64>(0, 0);

        auto ct = mm_k32.template get_destination_cooperative_tensor<decltype(sX_init), decltype(sW_init), float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < ct.get_capacity(); ++e) {
            if (ct.is_valid_element(e)) ct[e] = 0.0f;
        }
        for (uint k0 = 0u; k0 < K; k0 += 32u) {
            auto sX = tX_full.template slice<32, 32>(int(k0), 0);
            auto sW = tW_full.template slice<32, 64>(int(k0), 0);
            mm_k32.run(sX, sW, ct);
        }
        afm_gemm_m4_epilogue<T>(ct, bias, residual, gate_or_aux, out, p, row0, col0, true);
        return;
    }

    // General tail / unaligned-K epilogue path.
    auto tX = tensor<device T, dextents<int, 2>, tensor_inline>(
        X_tile, dextents<int, 2>(int(K), int(tileM)));
    auto tW = tensor<device T, dextents<int, 2>, tensor_inline>(
        W_tile, dextents<int, 2>(int(K), int(tileN)));
    auto ct = mm_mul.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < ct.get_capacity(); ++e) {
        if (ct.is_valid_element(e)) ct[e] = 0.0f;
    }
    if (K > 0u) {
        mm_mul.run(tX, tW, ct);
    }
    afm_gemm_m4_epilogue<T>(ct, bias, residual, gate_or_aux, out, p, row0, col0, full_tile);
}

kernel void afm_gemm_m4_wide_bf16(
    device bfloat* X [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device const bfloat* residual [[buffer(3)]],
    device const bfloat* gate_or_aux [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant AfmGemmParamsGpu& p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 grid_dims [[threadgroups_per_grid]])
{
    const uint2 tile = afm_m4_swizzle_tile(gid, grid_dims);
    afm_gemm_m4_wide_impl<bfloat>(X, W, bias, residual, gate_or_aux, out, p, tile);
}

kernel void afm_gemm_m4_wide_f16(
    device half* X [[buffer(0)]],
    device half* W [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device const half* gate_or_aux [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant AfmGemmParamsGpu& p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 grid_dims [[threadgroups_per_grid]])
{
    const uint2 tile = afm_m4_swizzle_tile(gid, grid_dims);
    afm_gemm_m4_wide_impl<half>(X, W, bias, residual, gate_or_aux, out, p, tile);
}
