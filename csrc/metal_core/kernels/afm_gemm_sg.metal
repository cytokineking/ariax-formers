// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Track 1A — Portable MSL 3.1 exact two-pass LayerNorm + simdgroup_float8x8
// tiled GEMM & fused SwiGLU kernels.
// Target: Apple7/8/9/10 GPUs (`-std=metal3.1`).
// 100% self-contained: no local #include directives.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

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
constant uint32_t AFM_GEMM_FLAG_HAS_LN_BIAS  = (1u << 7);

// Exact IEEE FP32 sigmoid & SiLU (no fast::exp).
inline float afm_sg_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

inline float afm_sg_silu(float x) {
    return x * afm_sg_sigmoid(x);
}

// ---------------------------------------------------------------------------
// Kernel 1A-2: Exact two-pass FP32 LayerNorm (usable by both MSL 3.1 & MSL 4.0)
// Grid: ((M + 3) / 4, 1, 1), TG: (128, 1, 1) — 4 rows/TG, 1 simdgroup/row.
// Handles arbitrary C >= 1 with zero E[x^2] - E[x]^2 cancellation.
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_ln_2pass_impl(
    device const T* x,
    device const float* ln_gamma,
    device const float* ln_beta,
    device T* x_out,
    constant AfmGemmParamsGpu& p,
    uint3 gid,
    uint sg,
    uint lane)
{
    const uint M = p.M;
    const uint C = p.K;
    const uint row = gid.x * 4u + sg;
    if (row >= M || C == 0u) return;

    const bool has_beta = (p.flags & AFM_GEMM_FLAG_HAS_LN_BIAS) != 0u;
    const float eps = p.eps;
    const ulong row_off = ulong(row) * ulong(C);
    device const T* x_row = x + row_off;
    device T* o_row = x_out + row_off;

    // Pass 1: exact FP32 mean.
    float sum = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        sum += float(x_row[c]);
    }
    const float mean = simd_sum(sum) / float(C);

    // Pass 2: exact FP32 variance.
    float var_sum = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        const float d = float(x_row[c]) - mean;
        var_sum += d * d;
    }
    const float inv_std = 1.0f / sqrt(simd_sum(var_sum) / float(C) + eps);

    // Pass 3: normalize + affine transform (safe in-place when x == x_out).
    for (uint c = lane; c < C; c += 32u) {
        float y = (float(x_row[c]) - mean) * inv_std * ln_gamma[c];
        if (has_beta) y += ln_beta[c];
        o_row[c] = T(y);
    }
}

kernel void afm_ln_2pass_bf16(
    device const bfloat* x [[buffer(0)]],
    device const float* ln_gamma [[buffer(1)]],
    device const float* ln_beta [[buffer(2)]],
    device bfloat* x_out [[buffer(3)]],
    constant AfmGemmParamsGpu& p [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    afm_ln_2pass_impl<bfloat>(x, ln_gamma, ln_beta, x_out, p, gid, sg, lane);
}

kernel void afm_ln_2pass_f16(
    device const half* x [[buffer(0)]],
    device const float* ln_gamma [[buffer(1)]],
    device const float* ln_beta [[buffer(2)]],
    device half* x_out [[buffer(3)]],
    constant AfmGemmParamsGpu& p [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    afm_ln_2pass_impl<half>(x, ln_gamma, ln_beta, x_out, p, gid, sg, lane);
}

kernel void afm_ln_2pass_f32(
    device const float* x [[buffer(0)]],
    device const float* ln_gamma [[buffer(1)]],
    device const float* ln_beta [[buffer(2)]],
    device float* x_out [[buffer(3)]],
    constant AfmGemmParamsGpu& p [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    afm_ln_2pass_impl<float>(x, ln_gamma, ln_beta, x_out, p, gid, sg, lane);
}

// ---------------------------------------------------------------------------
// Kernel 1A-1: Portable simdgroup_float8x8 tiled fused GEMM
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1) (4 simdgroups).
// TG memory: As[64*16] + Bs[64*16] floats = 8 KiB exact; reused for per-sg
// 8x8 ABI-independent epilogue staging.
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_gemm_sg_impl(
    device const T* X,
    device const T* W,
    device const T* bias,
    device const T* residual,
    device const T* gate_or_aux,
    device T* out,
    constant AfmGemmParamsGpu& p,
    uint2 gid,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float* As,
    threadgroup float* Bs)
{
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    if (M == 0u || N == 0u) return;

    const uint row0 = gid.y * 64u;
    const uint col0 = gid.x * 64u;
    if (row0 >= M || col0 >= N) return;

    const uint sg_r0 = (sg >> 1u) * 32u;  // 0 or 32
    const uint sg_c0 = (sg & 1u) * 32u;   // 0 or 32

    simdgroup_float8x8 acc[4][4];
    _Pragma("clang loop unroll(full)")
    for (uint a = 0u; a < 4u; ++a) {
        _Pragma("clang loop unroll(full)")
        for (uint b = 0u; b < 4u; ++b) {
            acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        // Cooperatively stage X[row0..+64, k0..+16] and W[col0..+64, k0..+16]
        // with coalesced global reads along K and bank-conflict-free TG writes.
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = tid + i * 128u;  // 0..1023
            const uint rc = idx >> 4u;        // 0..63
            const uint k = idx & 15u;         // 0..15
            const uint gk = k0 + k;

            const uint gr = row0 + rc;
            As[idx] = (gr < M && gk < K)
                ? float(X[ulong(gr) * ulong(K) + ulong(gk)])
                : 0.0f;

            const uint gc = col0 + rc;
            Bs[idx] = (gc < N && gk < K)
                ? float(W[ulong(gc) * ulong(K) + ulong(gk)])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 am[4];
            simdgroup_float8x8 bm[4];
            _Pragma("clang loop unroll(full)")
            for (uint a = 0u; a < 4u; ++a) {
                simdgroup_load(am[a], As + (sg_r0 + a * 8u) * 16u + kk, 16u);
            }
            _Pragma("clang loop unroll(full)")
            for (uint b = 0u; b < 4u; ++b) {
                simdgroup_load(bm[b], Bs + (sg_c0 + b * 8u) * 16u + kk, 16u, ulong2(0u, 0u), true);
            }
            _Pragma("clang loop unroll(full)")
            for (uint a = 0u; a < 4u; ++a) {
                _Pragma("clang loop unroll(full)")
                for (uint b = 0u; b < 4u; ++b) {
                    simdgroup_multiply_accumulate(acc[a][b], am[a], bm[b], acc[a][b]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t flags = p.flags;
    const bool has_bias  = (flags & AFM_GEMM_FLAG_HAS_BIAS) != 0u;
    const bool has_res   = (flags & AFM_GEMM_FLAG_HAS_RESIDUAL) != 0u;
    const bool has_gate  = (flags & AFM_GEMM_FLAG_HAS_GATE) != 0u;
    const bool gate_silu = (flags & AFM_GEMM_FLAG_GATE_SILU) != 0u;
    const bool act_relu  = (flags & AFM_GEMM_FLAG_ACT_RELU) != 0u;
    const bool act_silu  = (flags & AFM_GEMM_FLAG_ACT_SILU) != 0u;
    const bool has_scale = (p.alpha != 0.0f && p.alpha != 1.0f);
    const float scale = has_scale ? p.alpha : 1.0f;

    // Reuse As (4096 B) as per-simdgroup 8x8 output staging (4 * 256 B = 1024 B).
    threadgroup float* sg_out = As + sg * 64u;

    _Pragma("clang loop unroll(full)")
    for (uint a = 0u; a < 4u; ++a) {
        const uint r_base = row0 + sg_r0 + a * 8u;
        _Pragma("clang loop unroll(full)")
        for (uint b = 0u; b < 4u; ++b) {
            const uint c_base = col0 + sg_c0 + b * 8u;
            if (r_base < M && c_base < N) {
                simdgroup_store(acc[a][b], sg_out, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("clang loop unroll(full)")
                for (uint t = 0u; t < 2u; ++t) {
                    const uint idx8 = lane + t * 32u;
                    const uint row = r_base + (idx8 >> 3u);
                    const uint col = c_base + (idx8 & 7u);
                    if (row < M && col < N) {
                        float v = sg_out[idx8];
                        const ulong gidx = ulong(row) * ulong(N) + ulong(col);
                        if (has_bias)  v += float(bias[col]);
                        if (act_relu)  v = max(v, 0.0f);
                        if (act_silu)  v = afm_sg_silu(v);
                        if (has_gate) {
                            const float g = float(gate_or_aux[gidx]);
                            v *= gate_silu ? afm_sg_silu(g) : afm_sg_sigmoid(g);
                        }
                        if (has_scale) v *= scale;
                        if (has_res)   v += float(residual[gidx]);
                        out[gidx] = T(v);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void afm_gemm_sg_bf16(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device const bfloat* residual [[buffer(3)]],
    device const bfloat* gate_or_aux [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant AfmGemmParamsGpu& p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float As[64u * 16u];
    threadgroup float Bs[64u * 16u];
    afm_gemm_sg_impl<bfloat>(X, W, bias, residual, gate_or_aux, out, p, gid, tid, sg, lane, As, Bs);
}

kernel void afm_gemm_sg_f16(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device const half* gate_or_aux [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant AfmGemmParamsGpu& p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float As[64u * 16u];
    threadgroup float Bs[64u * 16u];
    afm_gemm_sg_impl<half>(X, W, bias, residual, gate_or_aux, out, p, gid, tid, sg, lane, As, Bs);
}

kernel void afm_gemm_sg_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device const float* gate_or_aux [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant AfmGemmParamsGpu& p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float As[64u * 16u];
    threadgroup float Bs[64u * 16u];
    afm_gemm_sg_impl<float>(X, W, bias, residual, gate_or_aux, out, p, gid, tid, sg, lane, As, Bs);
}

// ---------------------------------------------------------------------------
// Kernel 1A-3: Portable simdgroup_float8x8 tiled fused SwiGLU up-gate
// Grid: ((H + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1) (4 simdgroups).
// Processes 2x2 sub-tiles of 32x32 so accumulators fit in 8 float8x8/sg and
// TG memory is only As[32*16] + Bgs[32*16] + Bvs[32*16] floats = 6 KiB.
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_swiglu_up_sg_impl(
    device const T* X,
    device const T* W_gate,
    device const T* W_val,
    device T* hidden_out,
    constant AfmGemmParamsGpu& p,
    uint2 gid,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float* As,
    threadgroup float* Bgs,
    threadgroup float* Bvs)
{
    const uint M = p.M;
    const uint H = p.N;
    const uint C = p.K;
    if (M == 0u || H == 0u) return;

    const uint row0 = gid.y * 64u;
    const uint col0 = gid.x * 64u;
    if (row0 >= M || col0 >= H) return;

    const uint sg_r0 = (sg >> 1u) * 16u;  // 0 or 16
    const uint sg_c0 = (sg & 1u) * 16u;   // 0 or 16

    // Reuse As (2048 B) and Bgs (2048 B) as per-simdgroup 8x8 output staging (4 * 256 B = 1024 B each).
    threadgroup float* sg_g = As  + sg * 64u;
    threadgroup float* sg_v = Bgs + sg * 64u;

    _Pragma("clang loop unroll(full)")
    for (uint sub_r = 0u; sub_r < 64u; sub_r += 32u) {
        const uint r_tile0 = row0 + sub_r;
        if (r_tile0 >= M) continue;
        _Pragma("clang loop unroll(full)")
        for (uint sub_c = 0u; sub_c < 64u; sub_c += 32u) {
            const uint c_tile0 = col0 + sub_c;
            if (c_tile0 >= H) continue;

            simdgroup_float8x8 g_acc[2][2];
            simdgroup_float8x8 v_acc[2][2];
            _Pragma("clang loop unroll(full)")
            for (uint a = 0u; a < 2u; ++a) {
                _Pragma("clang loop unroll(full)")
                for (uint b = 0u; b < 2u; ++b) {
                    g_acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    v_acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
            }

            for (uint k0 = 0u; k0 < C; k0 += 16u) {
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 4u; ++i) {
                    const uint idx = tid + i * 128u;  // 0..511
                    const uint rc = idx >> 4u;        // 0..31
                    const uint k = idx & 15u;         // 0..15
                    const uint gk = k0 + k;

                    const uint gr = r_tile0 + rc;
                    As[idx] = (gr < M && gk < C)
                        ? float(X[ulong(gr) * ulong(C) + ulong(gk)])
                        : 0.0f;

                    const uint gc = c_tile0 + rc;
                    const bool w_ok = (gc < H && gk < C);
                    const ulong w_off = ulong(gc) * ulong(C) + ulong(gk);
                    Bgs[idx] = w_ok ? float(W_gate[w_off]) : 0.0f;
                    Bvs[idx] = w_ok ? float(W_val[w_off]) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                _Pragma("clang loop unroll(full)")
                for (uint kk = 0u; kk < 16u; kk += 8u) {
                    simdgroup_float8x8 am[2];
                    simdgroup_float8x8 bgm[2];
                    simdgroup_float8x8 bvm[2];
                    _Pragma("clang loop unroll(full)")
                    for (uint a = 0u; a < 2u; ++a) {
                        simdgroup_load(am[a], As + (sg_r0 + a * 8u) * 16u + kk, 16u);
                    }
                    _Pragma("clang loop unroll(full)")
                    for (uint b = 0u; b < 2u; ++b) {
                        const uint b_off = (sg_c0 + b * 8u) * 16u + kk;
                        simdgroup_load(bgm[b], Bgs + b_off, 16u, ulong2(0u, 0u), true);
                        simdgroup_load(bvm[b], Bvs + b_off, 16u, ulong2(0u, 0u), true);
                    }
                    _Pragma("clang loop unroll(full)")
                    for (uint a = 0u; a < 2u; ++a) {
                        _Pragma("clang loop unroll(full)")
                        for (uint b = 0u; b < 2u; ++b) {
                            simdgroup_multiply_accumulate(g_acc[a][b], am[a], bgm[b], g_acc[a][b]);
                            simdgroup_multiply_accumulate(v_acc[a][b], am[a], bvm[b], v_acc[a][b]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            _Pragma("clang loop unroll(full)")
            for (uint a = 0u; a < 2u; ++a) {
                const uint r_base = r_tile0 + sg_r0 + a * 8u;
                _Pragma("clang loop unroll(full)")
                for (uint b = 0u; b < 2u; ++b) {
                    const uint c_base = c_tile0 + sg_c0 + b * 8u;
                    if (r_base < M && c_base < H) {
                        simdgroup_store(g_acc[a][b], sg_g, 8u);
                        simdgroup_store(v_acc[a][b], sg_v, 8u);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        _Pragma("clang loop unroll(full)")
                        for (uint t = 0u; t < 2u; ++t) {
                            const uint idx8 = lane + t * 32u;
                            const uint row = r_base + (idx8 >> 3u);
                            const uint col = c_base + (idx8 & 7u);
                            if (row < M && col < H) {
                                hidden_out[ulong(row) * ulong(H) + ulong(col)] =
                                    T(afm_sg_silu(sg_g[idx8]) * sg_v[idx8]);
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void afm_swiglu_up_sg_bf16(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W_gate [[buffer(1)]],
    device const bfloat* W_val [[buffer(2)]],
    device bfloat* hidden_out [[buffer(3)]],
    constant AfmGemmParamsGpu& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float As[32u * 16u];
    threadgroup float Bgs[32u * 16u];
    threadgroup float Bvs[32u * 16u];
    afm_swiglu_up_sg_impl<bfloat>(X, W_gate, W_val, hidden_out, p, gid, tid, sg, lane, As, Bgs, Bvs);
}

kernel void afm_swiglu_up_sg_f16(
    device const half* X [[buffer(0)]],
    device const half* W_gate [[buffer(1)]],
    device const half* W_val [[buffer(2)]],
    device half* hidden_out [[buffer(3)]],
    constant AfmGemmParamsGpu& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float As[32u * 16u];
    threadgroup float Bgs[32u * 16u];
    threadgroup float Bvs[32u * 16u];
    afm_swiglu_up_sg_impl<half>(X, W_gate, W_val, hidden_out, p, gid, tid, sg, lane, As, Bgs, Bvs);
}

kernel void afm_swiglu_up_sg_f32(
    device const float* X [[buffer(0)]],
    device const float* W_gate [[buffer(1)]],
    device const float* W_val [[buffer(2)]],
    device float* hidden_out [[buffer(3)]],
    constant AfmGemmParamsGpu& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float As[32u * 16u];
    threadgroup float Bgs[32u * 16u];
    threadgroup float Bvs[32u * 16u];
    afm_swiglu_up_sg_impl<float>(X, W_gate, W_val, hidden_out, p, gid, tid, sg, lane, As, Bgs, Bvs);
}
