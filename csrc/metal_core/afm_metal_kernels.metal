// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Native Apple Silicon Metal 3/4 compute shaders for ariax-formers.
// Native Metal compute implementation: FP32 accumulation for BF16/FP16 ops, strict
// IEEE-FP32 math for Flash-IPA, simdgroup_matrix tiling for fused SwiGLU
// PairTransition, online softmax with zero O(L^3)/O(N^2) score DRAM
// materialization, and tail-safe bounds checks for odd L and non-zero
// storage offsets.

#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Shared numerical helpers (FP32 exact, no fast-math assumptions)
// ---------------------------------------------------------------------------
inline float afm_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = exp(x);
    return e / (1.0f + e);
}

inline float afm_silu(float x) {
    return x * afm_sigmoid(x);
}

inline float afm_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

inline float afm_gelu_tanh(float x) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const float kBeta = 0.7978845608028654f; // sqrt(2/pi)
    float u = kBeta * (x + 0.044715f * x * x * x);
    u = clamp(u, -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(u));
}

inline float afm_erf_approx(float x) {
    // Abramowitz & Stegun 7.1.26, max error < 1.5e-7
    float s = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t)
                        + 1.421413741f) * t - 0.284496736f) * t
                      + 0.254829592f) * t * exp(-ax * ax);
    return s * y;
}

inline float afm_gelu_exact(float x) {
    const float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + afm_erf_approx(x * kInvSqrt2));
}

inline float afm_act(float x, uint act_kind) {
    if (act_kind == 1u) return x > 0.0f ? x : 0.0f;
    if (act_kind == 2u) return afm_gelu_exact(x);
    return afm_gelu_tanh(x);
}

template <typename T>
inline float afm_ld(device const T* p, uint idx) {
    return float(p[idx]);
}

template <typename T>
inline void afm_st(device T* p, uint idx, float v) {
    p[idx] = T(v);
}

template <typename T>
inline float afm_tg_sum(threadgroup float* scratch, float val, uint tid, uint nthreads) {
    float s = simd_sum(val);
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint nsg = (nthreads + 31u) >> 5u;
    if (lane == 0u) scratch[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg == 0u) {
        total = lane < nsg ? scratch[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) scratch[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// Fast exact 32-bit unsigned division using FP32 reciprocal for n, d < 2^24
// (eliminates 64-bit integer divisions and inner-loop integer division).
inline uint lf_udiv_inv(uint n, uint d, float inv_d) {
    if (n < 16777216u && d < 16777216u) {
        uint q = uint(float(n) * inv_d);
        while (q * d > n) --q;
        while (n - q * d >= d) ++q;
        return q;
    }
    return n / d;
}

inline uint lf_udiv(uint n, uint d) {
    return lf_udiv_inv(n, d, 1.0f / float(d));
}

// Register-only interleaved RoPE for D=64 (zero threadgroup SRAM, zero barrier hazard).
inline void afm_rope_interleaved_d64_reg(
    thread float& v0,
    thread float& v1,
    uint pos,
    uint lane,
    threadgroup const float* inv_f_tg)
{
    float p0_other = simd_shuffle_xor(v0, 1u);
    float p1_other = simd_shuffle_xor(v1, 1u);
    float f0 = float(pos) * inv_f_tg[lane >> 1u];
    float c0 = cos(f0);
    float s0 = sin(f0);
    float f1 = float(pos) * inv_f_tg[(lane >> 1u) + 16u];
    float c1 = cos(f1);
    float s1 = sin(f1);
    bool is_odd = (lane & 1u) != 0u;
    v0 = is_odd ? (p0_other * s0 + v0 * c0) : (v0 * c0 - p0_other * s0);
    v1 = is_odd ? (p1_other * s1 + v1 * c1) : (v1 * c1 - p1_other * s1);
}

// ---------------------------------------------------------------------------
// Op 1: Fused LayerNorm + SwiGLU PairTransition (simdgroup_matrix fast path)
//   out[m, c] = (sum_h silu(x_norm[m] . wg[h]) * (x_norm[m] . wv[h]) * wd[c, h])
//               + b_down[c] + residual[m, c]
// Zero intermediate DRAM write for x_norm, gate, value, silu(gate)*value.
// ---------------------------------------------------------------------------
struct PairSwigluParams {
    uint M;
    uint C;
    uint H;
    uint flags;
    float eps;
    float inv_C;
    uint pad0;
    uint pad1;
};

template <typename T>
inline void pair_swiglu_simdgroup_impl(
    device const T* x,
    device const float* ln_gamma,
    device const float* ln_beta,
    device const T* w_gate,
    device const T* w_value,
    device const T* w_down,
    device const float* b_down,
    device const T* residual,
    device T* out,
    constant PairSwigluParams& p,
    uint tid,
    uint tgid,
    uint sg_id,
    threadgroup float* tg_x,     // [32 * 128] = 16 KB (when BM=32, C<=128)
    threadgroup float* tg_w,     // [32 * 32]  = 4 KB (shared tile for wg/wv/wd)
    threadgroup float* tg_h,     // [32 * 32]  = 4 KB (silu(g)*v tile)
    threadgroup float* tg_red)   // [64]       = 256 B
{
    (void)tg_red;
    constexpr uint BM = 32u;
    constexpr uint BK = 32u;
    constexpr uint BH = 32u;
    constexpr uint C_PAD = 128u;
    constexpr uint C_TILES = C_PAD / 8u; // 16 simdgroup 8x8 tiles per row-strip

    const uint m_base = tgid * BM;
    const uint c_blocks = (p.C + 7u) >> 3u;
    const uint k_blocks = (p.C + 7u) >> 3u;
    const bool has_ln = (p.flags & 1u) != 0u;
    const bool has_bias = (p.flags & 2u) != 0u;
    const bool has_res = (p.flags & 4u) != 0u;
    const bool has_ln_beta = (p.flags & 8u) != 0u;

    // Stage 1: Cooperative load + two-pass LayerNorm into tg_x[BM, C_PAD] (zero-padded).
    // 128 threads, 32 rows => 4 threads per row, each thread handles up to 32 cols.
    {
        uint row = tid >> 2u;     // 0..31
        uint lane4 = tid & 3u;    // 0..3
        uint m_idx = m_base + row;
        float vals[32];
        float sum = 0.0f;
        if (m_idx < p.M) {
            device const T* x_row = x + ulong(m_idx) * ulong(p.C);
            for (uint t = 0u; t < 32u; ++t) {
                uint c = lane4 + (t << 2u);
                float v = (c < p.C) ? float(x_row[c]) : 0.0f;
                vals[t] = v;
                if (c < p.C) sum += v;
            }
        } else {
            for (uint t = 0u; t < 32u; ++t) vals[t] = 0.0f;
        }
        // Pass 1: mean across 4 lanes using simd_shuffle_xor
        sum += simd_shuffle_xor(sum, 1u);
        sum += simd_shuffle_xor(sum, 2u);
        float mean = has_ln ? (sum * p.inv_C) : 0.0f;
        // Pass 2: centered variance across 4 lanes (eliminates catastrophic cancellation)
        float sum_sq = 0.0f;
        if (has_ln && m_idx < p.M) {
            for (uint t = 0u; t < 32u; ++t) {
                uint c = lane4 + (t << 2u);
                if (c < p.C) {
                    float dv = vals[t] - mean;
                    sum_sq += dv * dv;
                }
            }
        }
        sum_sq += simd_shuffle_xor(sum_sq, 1u);
        sum_sq += simd_shuffle_xor(sum_sq, 2u);
        float rstd = has_ln ? rsqrt(sum_sq * p.inv_C + p.eps) : 1.0f;

        threadgroup float* dst = tg_x + row * C_PAD;
        for (uint t = 0u; t < 32u; ++t) {
            uint c = lane4 + (t << 2u);
            if (c < p.C && m_idx < p.M) {
                float v = vals[t];
                if (has_ln) {
                    v = (v - mean) * rstd * ln_gamma[c] + (has_ln_beta ? ln_beta[c] : 0.0f);
                }
                dst[c] = v;
            } else {
                dst[c] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: Accumulate output tiles in registers (each simdgroup owns 8 rows x C_PAD cols).
    const uint r0 = sg_id * 8u;
    simdgroup_float8x8 out_acc[C_TILES];
    _Pragma("clang loop unroll(full)")
    for (uint cb = 0u; cb < C_TILES; ++cb) {
        out_acc[cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint h0 = 0u; h0 < p.H; h0 += BH) {
        simdgroup_float8x8 g_acc[4];
        simdgroup_float8x8 v_acc[4];
        _Pragma("clang loop unroll(full)")
        for (uint hb = 0u; hb < 4u; ++hb) {
            g_acc[hb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            v_acc[hb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        // Accumulate gate and value projections over k0 chunks of BK=32.
        for (uint k0 = 0u; k0 < p.C; k0 += BK) {
            // Load transposed w_gate[h0..h0+BH, k0..k0+BK] -> tg_w[BK, BH]
            for (uint idx = tid; idx < BK * BH; idx += 128u) {
                uint kk = idx >> 5u;
                uint hh = idx & 31u;
                uint gk = k0 + kk;
                uint gh = h0 + hh;
                tg_w[idx] = (gk < p.C && gh < p.H)
                    ? float(w_gate[ulong(gh) * ulong(p.C) + gk])
                    : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint kk_lim = min(4u, k_blocks - (k0 >> 3u));
            for (uint kk = 0u; kk < kk_lim; ++kk) {
                simdgroup_float8x8 a;
                simdgroup_load(a, tg_x + r0 * C_PAD + k0 + kk * 8u, C_PAD);
                _Pragma("clang loop unroll(full)")
                for (uint hb = 0u; hb < 4u; ++hb) {
                    simdgroup_float8x8 b;
                    simdgroup_load(b, tg_w + (kk * 8u) * BH + hb * 8u, BH);
                    simdgroup_multiply_accumulate(g_acc[hb], a, b, g_acc[hb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Load transposed w_value[h0..h0+BH, k0..k0+BK] -> tg_w[BK, BH]
            for (uint idx = tid; idx < BK * BH; idx += 128u) {
                uint kk = idx >> 5u;
                uint hh = idx & 31u;
                uint gk = k0 + kk;
                uint gh = h0 + hh;
                tg_w[idx] = (gk < p.C && gh < p.H)
                    ? float(w_value[ulong(gh) * ulong(p.C) + gk])
                    : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < kk_lim; ++kk) {
                simdgroup_float8x8 a;
                simdgroup_load(a, tg_x + r0 * C_PAD + k0 + kk * 8u, C_PAD);
                _Pragma("clang loop unroll(full)")
                for (uint hb = 0u; hb < 4u; ++hb) {
                    simdgroup_float8x8 b;
                    simdgroup_load(b, tg_w + (kk * 8u) * BH + hb * 8u, BH);
                    simdgroup_multiply_accumulate(v_acc[hb], a, b, v_acc[hb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Fused SwiGLU strictly in registers — zero DRAM traffic!
        _Pragma("clang loop unroll(full)")
        for (uint hb = 0u; hb < 4u; ++hb) {
            thread auto& ge = g_acc[hb].thread_elements();
            thread auto& ve = v_acc[hb].thread_elements();
            ge[0] = afm_silu(ge[0]) * ve[0];
            ge[1] = afm_silu(ge[1]) * ve[1];
            // Zero tail hidden columns beyond p.H
            simdgroup_store(g_acc[hb], tg_h + r0 * BH + hb * 8u, BH);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Zero any hidden columns past p.H (tail-safe for odd H).
        if (h0 + BH > p.H) {
            uint h_valid = p.H - h0;
            for (uint idx = tid; idx < BM * BH; idx += 128u) {
                uint hh = idx & 31u;
                if (hh >= h_valid) tg_h[idx] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Down projection: out_acc += tg_h[BM, BH] @ w_down[0..C, h0..h0+BH]^T
        // Load w_down transposed in chunks of BC=32 columns -> tg_w[BH, 32]
        for (uint c0 = 0u; c0 < p.C; c0 += 32u) {
            for (uint idx = tid; idx < BH * 32u; idx += 128u) {
                uint hh = idx >> 5u;
                uint cc = idx & 31u;
                uint gh = h0 + hh;
                uint gc = c0 + cc;
                tg_w[idx] = (gh < p.H && gc < p.C)
                    ? float(w_down[ulong(gc) * ulong(p.H) + gh])
                    : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint c_tiles_chunk = min(4u, c_blocks - (c0 >> 3u));
            uint h_tiles_chunk = min(4u, ((p.H - h0) + 7u) >> 3u);
            #define AFM_SG_DOWN_CHUNK(BASE_CB)                                            \
                do {                                                                      \
                    _Pragma("clang loop unroll(full)")                                    \
                    for (uint hb = 0u; hb < 4u; ++hb) {                                   \
                        if (hb < h_tiles_chunk) {                                         \
                            simdgroup_float8x8 a;                                         \
                            simdgroup_load(a, tg_h + r0 * BH + hb * 8u, BH);              \
                            _Pragma("clang loop unroll(full)")                            \
                            for (uint cb = 0u; cb < 4u; ++cb) {                           \
                                if (cb < c_tiles_chunk) {                                 \
                                    simdgroup_float8x8 b;                                 \
                                    simdgroup_load(b, tg_w + (hb * 8u) * 32u + cb * 8u, 32u); \
                                    simdgroup_multiply_accumulate(                        \
                                        out_acc[(BASE_CB) + cb], a, b, out_acc[(BASE_CB) + cb]); \
                                }                                                         \
                            }                                                             \
                        }                                                                 \
                    }                                                                     \
                } while (0)
            switch (c0 >> 5u) {
                case 0u: AFM_SG_DOWN_CHUNK(0u);  break;
                case 1u: AFM_SG_DOWN_CHUNK(4u);  break;
                case 2u: AFM_SG_DOWN_CHUNK(8u);  break;
                default: AFM_SG_DOWN_CHUNK(12u); break;
            }
            #undef AFM_SG_DOWN_CHUNK
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Stage 3: Store out_acc through tg_h buffer (reusing 32x32 slice) with bias + residual.
    for (uint c0 = 0u; c0 < p.C; c0 += 32u) {
        uint c_tiles_chunk = min(4u, c_blocks - (c0 >> 3u));
        #define AFM_SG_STORE_CHUNK(BASE_CB)                                               \
            do {                                                                          \
                _Pragma("clang loop unroll(full)")                                        \
                for (uint cb = 0u; cb < 4u; ++cb) {                                       \
                    if (cb < c_tiles_chunk) {                                             \
                        simdgroup_store(out_acc[(BASE_CB) + cb], tg_h + r0 * 32u + cb * 8u, 32u); \
                    }                                                                     \
                }                                                                         \
            } while (0)
        switch (c0 >> 5u) {
            case 0u: AFM_SG_STORE_CHUNK(0u);  break;
            case 1u: AFM_SG_STORE_CHUNK(4u);  break;
            case 2u: AFM_SG_STORE_CHUNK(8u);  break;
            default: AFM_SG_STORE_CHUNK(12u); break;
        }
        #undef AFM_SG_STORE_CHUNK
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < BM * 32u; idx += 128u) {
            uint rr = idx >> 5u;
            uint cc = idx & 31u;
            uint m_idx = m_base + rr;
            uint gc = c0 + cc;
            if (m_idx < p.M && gc < p.C) {
                float val = tg_h[idx];
                if (has_bias) val += b_down[gc];
                ulong oidx = ulong(m_idx) * ulong(p.C) + gc;
                if (has_res) val += float(residual[oidx]);
                out[oidx] = T(val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Generic fused PairTransition SwiGLU for arbitrary C > 128 (or small shapes).
template <typename T>
inline void pair_swiglu_generic_impl(
    device const T* x,
    device const float* ln_gamma,
    device const float* ln_beta,
    device const T* w_gate,
    device const T* w_value,
    device const T* w_down,
    device const float* b_down,
    device const T* residual,
    device T* out,
    constant PairSwigluParams& p,
    uint tid,
    uint tgid,
    threadgroup float* tg_row,  // up to 1024 floats (4 KB)
    threadgroup float* tg_red)  // 64 floats
{
    const uint m_idx = tgid;
    if (m_idx >= p.M) return;
    const uint nthreads = 128u;
    const bool has_ln = (p.flags & 1u) != 0u;
    const bool has_bias = (p.flags & 2u) != 0u;
    const bool has_res = (p.flags & 4u) != 0u;
    const bool has_ln_beta = (p.flags & 8u) != 0u;

    device const T* x_row = x + ulong(m_idx) * ulong(p.C);
    float sum = 0.0f;
    for (uint c = tid; c < p.C; c += nthreads) {
        float v = float(x_row[c]);
        tg_row[c] = v;
        sum += v;
    }
    if (has_ln) {
        float tot_sum = afm_tg_sum<float>(tg_red, sum, tid, nthreads);
        float mean = tot_sum * p.inv_C;
        float sum_sq = 0.0f;
        for (uint c = tid; c < p.C; c += nthreads) {
            float dv = tg_row[c] - mean;
            sum_sq += dv * dv;
        }
        float tot_sq = afm_tg_sum<float>(tg_red, sum_sq, tid, nthreads);
        float rstd = rsqrt(tot_sq * p.inv_C + p.eps);
        for (uint c = tid; c < p.C; c += nthreads) {
            tg_row[c] = (tg_row[c] - mean) * rstd * ln_gamma[c] + (has_ln_beta ? ln_beta[c] : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stream hidden channels in tiles of 128, keeping zero intermediate DRAM writes.
    // Max 8 output elements per thread for C <= 1024.
    float acc[8];
    for (uint t = 0u; t < 8u; ++t) acc[t] = 0.0f;

    for (uint h0 = 0u; h0 < p.H; h0 += nthreads) {
        uint hh = h0 + tid;
        float hval = 0.0f;
        if (hh < p.H) {
            float g = 0.0f;
            float v = 0.0f;
            device const T* wg_row = w_gate + ulong(hh) * ulong(p.C);
            device const T* wv_row = w_value + ulong(hh) * ulong(p.C);
            for (uint c = 0u; c < p.C; ++c) {
                float xn = tg_row[c];
                g += xn * float(wg_row[c]);
                v += xn * float(wv_row[c]);
            }
            hval = afm_silu(g) * v;
        }
        // Use tg_red[0..127] to hold h tile (tg_red passed as 128 floats)
        tg_red[tid] = hval;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_lim = min(nthreads, p.H - h0);
        for (uint t = 0u; t < 8u; ++t) {
            uint c = tid + t * nthreads;
            if (c < p.C) {
                device const T* wd_row = w_down + ulong(c) * ulong(p.H) + h0;
                float s = 0.0f;
                for (uint j = 0u; j < h_lim; ++j) {
                    s += tg_red[j] * float(wd_row[j]);
                }
                acc[t] += s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint t = 0u; t < 8u; ++t) {
        uint c = tid + t * nthreads;
        if (c < p.C) {
            float val = acc[t];
            if (has_bias) val += b_down[c];
            ulong oidx = ulong(m_idx) * ulong(p.C) + c;
            if (has_res) val += float(residual[oidx]);
            out[oidx] = T(val);
        }
    }
}

// ---------------------------------------------------------------------------
// Op 1 Fast Path: Direct native simdgroup_matrix<T, 8, 8> -> float MMA
// (zero tg_w/tg_h staging, zero barriers inside H loop, BM=64 for BF16/FP16)
// ---------------------------------------------------------------------------
template <typename T, uint BM, uint C_PAD>
inline void pair_swiglu_fast_impl(
    device const T* x,
    device const float* ln_gamma,
    device const float* ln_beta,
    device const T* w_gate,
    device const T* w_value,
    device const T* w_down,
    device const float* b_down,
    device const T* residual,
    device T* out,
    constant PairSwigluParams& p,
    uint tid,
    uint tgid,
    uint sg_id,
    threadgroup T* tg_x,         // [BM * C_PAD] (16 KB for BM=64 BF16/FP16 or BM=32 FP32)
    threadgroup T* tg_wg,        // [32 * 32] transposed SRAM weight tile (reused for w_down)
    threadgroup T* tg_wv,        // [32 * 32] transposed SRAM weight tile
    threadgroup float* tg_out)   // [NSG * 64] (small per-sg epilogue staging)
{
    constexpr uint NSG = BM / 8u;
    constexpr uint NTHREADS = NSG * 32u;
    constexpr uint C_TILES = C_PAD / 8u;
    constexpr uint TILE = 32u;

    const uint m_base = tgid * BM;
    const uint c_tiles_act = p.C >> 3u;
    const bool has_ln = (p.flags & 1u) != 0u;
    const bool has_bias = (p.flags & 2u) != 0u;
    const bool has_res = (p.flags & 4u) != 0u;
    const bool has_ln_beta = (p.flags & 8u) != 0u;

    // Stage 1: Load + optional two-pass FP32 LayerNorm into tg_x[BM, C] stored in native T.
    // 4 lanes per row (NTHREADS / BM == 4).
    {
        uint row = tid >> 2u;
        uint lane4 = tid & 3u;
        uint m_idx = m_base + row;
        float vals[32];
        float sum = 0.0f;
        if (m_idx < p.M) {
            device const T* x_row = x + ulong(m_idx) * ulong(p.C);
            for (uint d = lane4, t = 0u; d < p.C; d += 4u, ++t) {
                float v = float(x_row[d]);
                vals[t] = v;
                sum += v;
            }
        }
        sum += simd_shuffle_xor(sum, 1u);
        sum += simd_shuffle_xor(sum, 2u);
        float mean = has_ln ? (sum * p.inv_C) : 0.0f;
        float sum_sq = 0.0f;
        if (has_ln && m_idx < p.M) {
            for (uint d = lane4, t = 0u; d < p.C; d += 4u, ++t) {
                float dv = vals[t] - mean;
                sum_sq += dv * dv;
            }
        }
        sum_sq += simd_shuffle_xor(sum_sq, 1u);
        sum_sq += simd_shuffle_xor(sum_sq, 2u);
        float rstd = has_ln ? rsqrt(sum_sq * p.inv_C + p.eps) : 1.0f;
        threadgroup T* dst = tg_x + row * p.C;
        if (m_idx < p.M) {
            for (uint d = lane4, t = 0u; d < p.C; d += 4u, ++t) {
                float v = vals[t];
                if (has_ln) v = (v - mean) * rstd * ln_gamma[d] + (has_ln_beta ? ln_beta[d] : 0.0f);
                dst[d] = T(v);
            }
        } else {
            for (uint d = lane4; d < p.C; d += 4u) dst[d] = T(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: Cooperative SRAM staging of transposed weight tiles (8x fewer global reads
    // and transpose=false hardware simdgroup_load!).
    const uint r0 = sg_id * 8u;
    simdgroup_matrix<float, 8, 8> out_acc[C_TILES];
    _Pragma("clang loop unroll(full)")
    for (uint cb = 0u; cb < C_TILES; ++cb) {
        out_acc[cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint h0 = 0u; h0 < p.H; h0 += TILE) {
        simdgroup_matrix<float, 8, 8> g_acc[4];
        simdgroup_matrix<float, 8, 8> v_acc[4];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 4u; ++j) {
            g_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            v_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint k0 = 0u; k0 < p.C; k0 += TILE) {
            // Load w_gate[h0..+32, k0..+32] and w_value[h0..+32, k0..+32] transposed into SRAM.
            for (uint idx = tid; idx < TILE * TILE; idx += NTHREADS) {
                uint hh = idx >> 5u;
                uint kk = idx & 31u;
                ulong src = ulong(h0 + hh) * ulong(p.C) + (k0 + kk);
                uint dst = (kk << 5u) + hh;
                tg_wg[dst] = w_gate[src];
                tg_wv[dst] = w_value[src];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (uint kt = 0u; kt < 4u; ++kt) {
                simdgroup_matrix<T, 8, 8> a;
                simdgroup_load(a, tg_x + r0 * p.C + k0 + kt * 8u, p.C);
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<T, 8, 8> bg, bv;
                    simdgroup_load(bg, tg_wg + (kt * 8u) * TILE + j * 8u, TILE);
                    simdgroup_load(bv, tg_wv + (kt * 8u) * TILE + j * 8u, TILE);
                    simdgroup_multiply_accumulate(g_acc[j], a, bg, g_acc[j]);
                    simdgroup_multiply_accumulate(v_acc[j], a, bv, v_acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Fused SwiGLU in registers -> cast to native T matrix!
        simdgroup_matrix<T, 8, 8> h_mat[4];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 4u; ++j) {
            thread auto& ge = g_acc[j].thread_elements();
            thread auto& ve = v_acc[j].thread_elements();
            thread auto& he = h_mat[j].thread_elements();
            he[0] = T(afm_silu(ge[0]) * ve[0]);
            he[1] = T(afm_silu(ge[1]) * ve[1]);
        }

        // Cooperative w_down staging (transposed in SRAM, transpose=false MMA!)
        for (uint c0 = 0u; c0 < p.C; c0 += TILE) {
            for (uint idx = tid; idx < TILE * TILE; idx += NTHREADS) {
                uint cc = idx >> 5u;
                uint hh = idx & 31u;
                tg_wg[(hh << 5u) + cc] = w_down[ulong(c0 + cc) * ulong(p.H) + (h0 + hh)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #define AFM_FAST_DOWN_CHUNK(BASE_CB)                                          \
                do {                                                                      \
                    _Pragma("clang loop unroll(full)")                                    \
                    for (uint j = 0u; j < 4u; ++j) {                                      \
                        _Pragma("clang loop unroll(full)")                                \
                        for (uint ct = 0u; ct < 4u; ++ct) {                               \
                            simdgroup_matrix<T, 8, 8> wd_t;                               \
                            simdgroup_load(wd_t, tg_wg + (j * 8u) * TILE + ct * 8u, TILE); \
                            simdgroup_multiply_accumulate(                                \
                                out_acc[(BASE_CB) + ct], h_mat[j], wd_t, out_acc[(BASE_CB) + ct]); \
                        }                                                                 \
                    }                                                                     \
                } while (0)
            switch (c0 >> 5u) {
                case 0u: AFM_FAST_DOWN_CHUNK(0u);  break;
                case 1u: AFM_FAST_DOWN_CHUNK(4u);  break;
                case 2u: AFM_FAST_DOWN_CHUNK(8u);  break;
                default: AFM_FAST_DOWN_CHUNK(12u); break;
            }
            #undef AFM_FAST_DOWN_CHUNK
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Stage 3: Write outputs (per-simdgroup 8x8 staging in tg_out, zero cross-sg barrier!)
    threadgroup float* sg_buf = tg_out + sg_id * 64u;
    uint lane = tid & 31u;
    _Pragma("clang loop unroll(full)")
    for (uint cb = 0u; cb < C_TILES; ++cb) {
        if (cb < c_tiles_act) {
            simdgroup_store(out_acc[cb], sg_buf, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint rr = idx >> 3u;
                uint cc = idx & 7u;
                uint m_idx = m_base + r0 + rr;
                uint gc = cb * 8u + cc;
                if (m_idx < p.M) {
                    float val = sg_buf[idx];
                    if (has_bias) val += b_down[gc];
                    ulong oidx = ulong(m_idx) * ulong(p.C) + gc;
                    if (has_res) val += float(residual[oidx]);
                    out[oidx] = T(val);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define DEFINE_PAIR_SWIGLU_KERNELS(SFX, T, BM_FAST)                                \
kernel void afm_pair_swiglu_fast_##SFX(                                            \
    device const T* x [[buffer(0)]],                                               \
    device const float* ln_gamma [[buffer(1)]],                                    \
    device const float* ln_beta [[buffer(2)]],                                     \
    device const T* w_gate [[buffer(3)]],                                          \
    device const T* w_value [[buffer(4)]],                                         \
    device const T* w_down [[buffer(5)]],                                          \
    device const float* b_down [[buffer(6)]],                                      \
    device const T* residual [[buffer(7)]],                                        \
    device T* out [[buffer(8)]],                                                   \
    constant PairSwigluParams& p [[buffer(9)]],                                    \
    uint tid [[thread_index_in_threadgroup]],                                      \
    uint tgid [[threadgroup_position_in_grid]],                                    \
    uint sg_id [[simdgroup_index_in_threadgroup]])                                 \
{                                                                                  \
    threadgroup T tg_x[BM_FAST * 128u];                                            \
    threadgroup T tg_wg[32u * 32u];                                                \
    threadgroup T tg_wv[32u * 32u];                                                \
    threadgroup float tg_out[(BM_FAST / 8u) * 64u];                                \
    pair_swiglu_fast_impl<T, BM_FAST, 128u>(                                       \
        x, ln_gamma, ln_beta, w_gate, w_value, w_down, b_down, residual, out, p,   \
        tid, tgid, sg_id, tg_x, tg_wg, tg_wv, tg_out);                             \
}                                                                                  \
kernel void afm_pair_swiglu_sg_##SFX(                                              \
    device const T* x [[buffer(0)]],                                               \
    device const float* ln_gamma [[buffer(1)]],                                    \
    device const float* ln_beta [[buffer(2)]],                                     \
    device const T* w_gate [[buffer(3)]],                                          \
    device const T* w_value [[buffer(4)]],                                         \
    device const T* w_down [[buffer(5)]],                                          \
    device const float* b_down [[buffer(6)]],                                      \
    device const T* residual [[buffer(7)]],                                        \
    device T* out [[buffer(8)]],                                                   \
    constant PairSwigluParams& p [[buffer(9)]],                                    \
    uint tid [[thread_index_in_threadgroup]],                                      \
    uint tgid [[threadgroup_position_in_grid]],                                    \
    uint sg_id [[simdgroup_index_in_threadgroup]])                                 \
{                                                                                  \
    threadgroup float tg_x[32u * 128u];                                            \
    threadgroup float tg_w[32u * 32u];                                             \
    threadgroup float tg_h[32u * 32u];                                             \
    threadgroup float tg_red[64u];                                                 \
    pair_swiglu_simdgroup_impl<T>(                                                 \
        x, ln_gamma, ln_beta, w_gate, w_value, w_down, b_down, residual, out, p,   \
        tid, tgid, sg_id, tg_x, tg_w, tg_h, tg_red);                               \
}                                                                                  \
kernel void afm_pair_swiglu_gen_##SFX(                                             \
    device const T* x [[buffer(0)]],                                               \
    device const float* ln_gamma [[buffer(1)]],                                    \
    device const float* ln_beta [[buffer(2)]],                                     \
    device const T* w_gate [[buffer(3)]],                                          \
    device const T* w_value [[buffer(4)]],                                         \
    device const T* w_down [[buffer(5)]],                                          \
    device const float* b_down [[buffer(6)]],                                      \
    device const T* residual [[buffer(7)]],                                        \
    device T* out [[buffer(8)]],                                                   \
    constant PairSwigluParams& p [[buffer(9)]],                                    \
    uint tid [[thread_index_in_threadgroup]],                                      \
    uint tgid [[threadgroup_position_in_grid]])                                    \
{                                                                                  \
    threadgroup float tg_row[1024u];                                               \
    threadgroup float tg_red[128u];                                                \
    pair_swiglu_generic_impl<T>(                                                   \
        x, ln_gamma, ln_beta, w_gate, w_value, w_down, b_down, residual, out, p,   \
        tid, tgid, tg_row, tg_red);                                                \
}

DEFINE_PAIR_SWIGLU_KERNELS(f32, float, 32u)
DEFINE_PAIR_SWIGLU_KERNELS(f16, half, 64u)
DEFINE_PAIR_SWIGLU_KERNELS(bf16, bfloat, 64u)

// ---------------------------------------------------------------------------
// Op 2: Online-Softmax Flash Triangle Attention (`starting` & `ending`)
// Zero O(L^3) attention matrix materialization; FP32 online softmax & LSE.
// ---------------------------------------------------------------------------
struct TriAttnParams {
    uint B;
    uint L;
    uint H;
    uint D;
    uint flags;
    float scale;
    uint pad0;
    uint pad1;
};

template <typename T>
inline void triattn_fwd_impl(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* pair_bias,
    device const float* mask,
    device const T* gate,
    device T* out,
    device float* lse,
    constant TriAttnParams& p,
    uint tid,
    uint3 tgid,
    threadgroup float* k_tg, // [32 * 64] = 8 KB
    threadgroup float* v_tg, // [32 * 64] = 8 KB
    threadgroup float* q_tg, // [4 * 64]  = 1 KB
    threadgroup float* p_tg) // [4 * 32]  = 512 B
{
    // Flash-tile design: 8 simdgroups (256 threads) = 8 queries sharing K/V tile.
    // Padded ld = D + 1 eliminates 32-way threadgroup SRAM bank conflicts!
    // Within each simdgroup, all 32 lanes score 32 keys in parallel, doing
    // simd_max + exp2 + simd_sum + acc rescale ONCE per 32-key tile.
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr uint BQ = 8u;
    constexpr uint BK = 32u;

    const uint is_ending = (p.flags & 1u) != 0u;
    const uint has_bias  = (p.flags & 2u) != 0u;
    const uint bias_bhlh = (p.flags & 4u) != 0u;
    const uint bias_tr   = (p.flags & 8u) != 0u;
    const uint has_mask  = (p.flags & 16u) != 0u;
    const uint has_gate  = (p.flags & 32u) != 0u;
    const uint write_lse = (p.flags & 64u) != 0u;

    const uint q_base = tgid.x * BQ;
    const uint blh = tgid.y;
    const uint bl = lf_udiv(blh, p.H);
    const uint h = blh - bl * p.H;
    const uint b = lf_udiv(bl, p.L);
    const uint fixed_rc = bl - b * p.L;

    const uint sg_id = tid >> 5u; // 0..7
    const uint lane = tid & 31u;  // 0..31
    const uint q_idx = q_base + sg_id;
    const bool q_valid = q_idx < p.L;

    const uint D = p.D;
    const float inv_D = 1.0f / float(D);
    const uint ld = D + 1u; // bank-conflict-free stride!
    const uint L = p.L;
    const uint H = p.H;
    const float scale_log2e = p.scale * kLog2e;
    const ulong hd_stride = ulong(H) * ulong(D);
    const ulong row_stride = ulong(L) * hd_stride;
    const ulong b_qkv_base = ulong(b) * ulong(L) * row_stride;
    const ulong b_mask_base = ulong(b) * ulong(L) * ulong(L);

    threadgroup float* q_row = q_tg + sg_id * 65u;
    if (q_valid) {
        ulong off_base = is_ending
            ? (b_qkv_base + ulong(q_idx) * row_stride + ulong(fixed_rc) * hd_stride + ulong(h) * D)
            : (b_qkv_base + ulong(fixed_rc) * row_stride + ulong(q_idx) * hd_stride + ulong(h) * D);
        for (uint d = lane; d < D; d += 32u) {
            q_row[d] = float(q[off_base + d]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_i = -INFINITY;
    float l_i = 0.0f;
    threadgroup float* sg_p = p_tg + sg_id * 32u;

    for (uint k0 = 0u; k0 < L; k0 += BK) {
        uint k_lim = min(BK, L - k0);
        // Cooperatively load K and V tile [k_lim, D] into padded FP32 SRAM.
        // Zero masked key entries before arithmetic so masked NaNs never yield 0 * NaN.
        uint total_elems = k_lim * D;
        for (uint idx = tid; idx < total_elems; idx += 256u) {
            uint kl = lf_udiv_inv(idx, D, inv_D);
            uint d = idx - kl * D;
            uint kj = k0 + kl;
            bool k_active = true;
            if (has_mask) {
                ulong m_off = is_ending
                    ? (b_mask_base + ulong(kj) * ulong(L) + fixed_rc)
                    : (b_mask_base + ulong(fixed_rc) * ulong(L) + kj);
                k_active = mask[m_off] != 0.0f;
            }
            if (k_active) {
                ulong off = is_ending
                    ? (b_qkv_base + ulong(kj) * row_stride + ulong(fixed_rc) * hd_stride + ulong(h) * D + d)
                    : (b_qkv_base + ulong(fixed_rc) * row_stride + ulong(kj) * hd_stride + ulong(h) * D + d);
                k_tg[kl * ld + d] = float(k[off]);
                v_tg[kl * ld + d] = float(v[off]);
            } else {
                k_tg[kl * ld + d] = 0.0f;
                v_tg[kl * ld + d] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_valid) {
            uint kj = k0 + lane;
            float score_l2 = -INFINITY;
            if (lane < k_lim) {
                bool active = true;
                if (has_mask) {
                    ulong m_off = is_ending
                        ? (b_mask_base + ulong(kj) * ulong(L) + fixed_rc)
                        : (b_mask_base + ulong(fixed_rc) * ulong(L) + kj);
                    active = mask[m_off] != 0.0f;
                }
                if (active) {
                    threadgroup float* kp = k_tg + lane * ld;
                    float dot = 0.0f;
                    for (uint d = 0u; d < D; ++d) dot += q_row[d] * kp[d];
                    score_l2 = dot * scale_log2e;
                    if (has_bias) {
                        uint bi = bias_tr ? kj : q_idx;
                        uint bj = bias_tr ? q_idx : kj;
                        ulong b_off = bias_bhlh
                            ? (((ulong(b) * H + h) * L + bi) * L + bj)
                            : (((ulong(b) * L + bi) * L + bj) * H + h);
                        score_l2 += float(pair_bias[b_off]) * kLog2e;
                    }
                }
            }
            float m_tile = simd_max(score_l2);
            if (m_tile > -INFINITY) {
                float new_m = max(m_i, m_tile);
                float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - new_m);
                float pw = (score_l2 > -INFINITY) ? exp2(score_l2 - new_m) : 0.0f;
                float tile_sum = simd_sum(pw);
                sg_p[lane] = pw;
                simdgroup_barrier(mem_flags::mem_threadgroup);

                l_i = l_i * alpha + tile_sum;
                m_i = new_m;

                if (lane < D) {
                    float a0 = acc0 * alpha;
                    for (uint kl = 0u; kl < k_lim; ++kl) {
                        float w = sg_p[kl];
                        if (w != 0.0f) a0 += w * v_tg[kl * ld + lane];
                    }
                    acc0 = a0;
                }
                if (lane + 32u < D) {
                    float a1 = acc1 * alpha;
                    uint d1 = lane + 32u;
                    for (uint kl = 0u; kl < k_lim; ++kl) {
                        float w = sg_p[kl];
                        if (w != 0.0f) a1 += w * v_tg[kl * ld + d1];
                    }
                    acc1 = a1;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        ulong off_base = is_ending
            ? (b_qkv_base + ulong(q_idx) * row_stride + ulong(fixed_rc) * hd_stride + ulong(h) * D)
            : (b_qkv_base + ulong(fixed_rc) * row_stride + ulong(q_idx) * hd_stride + ulong(h) * D);
        if (lane < D) {
            float val = 0.0f;
            if (l_i > 0.0f) {
                val = acc0 * inv_l;
                if (has_gate) val *= afm_sigmoid(float(gate[off_base + lane]));
            }
            out[off_base + lane] = T(val);
        }
        if (lane + 32u < D) {
            uint d1 = lane + 32u;
            float val = 0.0f;
            if (l_i > 0.0f) {
                val = acc1 * inv_l;
                if (has_gate) val *= afm_sigmoid(float(gate[off_base + d1]));
            }
            out[off_base + d1] = T(val);
        }
        if (write_lse && lane == 0u) {
            ulong lse_off = is_ending
                ? (((ulong(b) * L + q_idx) * L + fixed_rc) * H + h)
                : (((ulong(b) * L + fixed_rc) * L + q_idx) * H + h);
            lse[lse_off] = (l_i > 0.0f) ? (m_i * 0.6931471805599453f + log(l_i)) : -INFINITY;
        }
    }
}

#define DEFINE_TRIATTN_KERNEL(SFX, T)                                     \
kernel void afm_triattn_fwd_##SFX(                                        \
    device const T* q [[buffer(0)]],                                      \
    device const T* k [[buffer(1)]],                                      \
    device const T* v [[buffer(2)]],                                      \
    device const T* pair_bias [[buffer(3)]],                              \
    device const float* mask [[buffer(4)]],                               \
    device const T* gate [[buffer(5)]],                                   \
    device T* out [[buffer(6)]],                                          \
    device float* lse [[buffer(7)]],                                      \
    constant TriAttnParams& p [[buffer(8)]],                              \
    uint tid [[thread_index_in_threadgroup]],                             \
    uint3 tgid [[threadgroup_position_in_grid]])                          \
{                                                                         \
    threadgroup float k_tg[32u * 65u];                                    \
    threadgroup float v_tg[32u * 65u];                                    \
    threadgroup float q_tg[8u * 65u];                                     \
    threadgroup float p_tg[8u * 32u];                                     \
    triattn_fwd_impl<T>(                                                  \
        q, k, v, pair_bias, mask, gate, out, lse, p, tid, tgid, k_tg, v_tg, q_tg, p_tg); \
}

DEFINE_TRIATTN_KERNEL(f32, float)
DEFINE_TRIATTN_KERNEL(f16, half)
DEFINE_TRIATTN_KERNEL(bf16, bfloat)

// ---------------------------------------------------------------------------
// Op 3: Fused Triangle Multiplication Input/Output Gating & LayerNorm
// ---------------------------------------------------------------------------
struct TriMulGateParams {
    uint M;
    uint C;
    uint Cm;
    uint flags;
    float eps;
    float inv_C;
    float inv_Cm;
    uint pad0;
};

template <typename T>
inline void trimul_in_preproj_impl(
    device const T* a_proj,
    device const T* ga_proj,
    device const T* b_proj,
    device const T* gb_proj,
    device const float* mask,
    device T* out_a,
    device T* out_b,
    constant TriMulGateParams& p,
    uint gid)
{
    ulong total = ulong(p.M) * ulong(p.Cm);
    if (ulong(gid) >= total) return;
    float mval = 1.0f;
    if ((p.flags & 2u) != 0u) {
        uint row = lf_udiv_inv(gid, p.Cm, p.inv_Cm);
        mval = mask[row];
        // Guard masked entries BEFORE reading/multiplying to avoid 0.0f * NaN.
        if (mval == 0.0f) {
            out_a[gid] = T(0.0f);
            out_b[gid] = T(0.0f);
            return;
        }
    }
    float av = float(a_proj[gid]) * afm_sigmoid(float(ga_proj[gid])) * mval;
    float bv = float(b_proj[gid]) * afm_sigmoid(float(gb_proj[gid])) * mval;
    out_a[gid] = T(av);
    out_b[gid] = T(bv);
}

template <typename T>
inline void trimul_in_fused_impl(
    device const T* z,
    device const float* mask,
    device const float* ln_gamma,
    device const float* ln_beta,
    device const T* w_a,
    device const float* b_a,
    device const T* w_ga,
    device const float* b_ga,
    device const T* w_b,
    device const float* b_b,
    device const T* w_gb,
    device const float* b_gb,
    device T* out_a,
    device T* out_b,
    device T* out_xnorm,
    constant TriMulGateParams& p,
    uint tid,
    uint tgid,
    threadgroup float* tg_xn,
    threadgroup float* tg_red)
{
    const uint m_idx = tgid;
    if (m_idx >= p.M) return;
    const uint nthreads = 128u;
    const bool has_mask = (p.flags & 2u) != 0u;
    const bool has_bias = (p.flags & 4u) != 0u;
    const bool write_xn = (p.flags & 16u) != 0u;

    const float mval = has_mask ? mask[m_idx] : 1.0f;
    // Fast masked exit: avoid reading z or multiplying masked values by 0.0f.
    if (mval == 0.0f && !write_xn) {
        ulong o_base = ulong(m_idx) * ulong(p.Cm);
        for (uint j = tid; j < p.Cm; j += nthreads) {
            out_a[o_base + j] = T(0.0f);
            out_b[o_base + j] = T(0.0f);
        }
        return;
    }

    device const T* z_row = z + ulong(m_idx) * ulong(p.C);
    float sum = 0.0f;
    for (uint c = tid; c < p.C; c += nthreads) {
        float v = float(z_row[c]);
        tg_xn[c] = v;
        sum += v;
    }
    float tot_sum = afm_tg_sum<float>(tg_red, sum, tid, nthreads);
    float mean = tot_sum * p.inv_C;
    float sum_sq = 0.0f;
    for (uint c = tid; c < p.C; c += nthreads) {
        float dv = tg_xn[c] - mean;
        sum_sq += dv * dv;
    }
    float tot_sq = afm_tg_sum<float>(tg_red, sum_sq, tid, nthreads);
    float rstd = rsqrt(tot_sq * p.inv_C + p.eps);
    for (uint c = tid; c < p.C; c += nthreads) {
        float xn = (tg_xn[c] - mean) * rstd * ln_gamma[c] + ln_beta[c];
        tg_xn[c] = xn;
        if (write_xn) out_xnorm[ulong(m_idx) * ulong(p.C) + c] = T(xn);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (mval == 0.0f) {
        ulong o_base = ulong(m_idx) * ulong(p.Cm);
        for (uint j = tid; j < p.Cm; j += nthreads) {
            out_a[o_base + j] = T(0.0f);
            out_b[o_base + j] = T(0.0f);
        }
        return;
    }
    for (uint j = tid; j < p.Cm; j += nthreads) {
        ulong w_off = ulong(j) * ulong(p.C);
        float sa = has_bias ? b_a[j] : 0.0f;
        float sga = has_bias ? b_ga[j] : 0.0f;
        float sb = has_bias ? b_b[j] : 0.0f;
        float sgb = has_bias ? b_gb[j] : 0.0f;
        for (uint c = 0u; c < p.C; ++c) {
            float xn = tg_xn[c];
            sa  += xn * float(w_a[w_off + c]);
            sga += xn * float(w_ga[w_off + c]);
            sb  += xn * float(w_b[w_off + c]);
            sgb += xn * float(w_gb[w_off + c]);
        }
        ulong oidx = ulong(m_idx) * ulong(p.Cm) + j;
        out_a[oidx] = T(sa * afm_sigmoid(sga) * mval);
        out_b[oidx] = T(sb * afm_sigmoid(sgb) * mval);
    }
}

template <typename T>
inline void trimul_out_preproj_impl(
    device const T* c_in,
    device const float* ln_gamma,
    device const float* ln_beta,
    device const T* g_out,
    device const T* residual,
    device T* out,
    constant TriMulGateParams& p,
    uint tid,
    uint tgid,
    threadgroup float* tg_red)
{
    const uint m_idx = tgid;
    if (m_idx >= p.M) return;
    const uint nthreads = 128u;
    const bool has_res = (p.flags & 8u) != 0u;
    device const T* row = c_in + ulong(m_idx) * ulong(p.Cm);
    float sum = 0.0f;
    for (uint j = tid; j < p.Cm; j += nthreads) {
        sum += float(row[j]);
    }
    float tot_sum = afm_tg_sum<float>(tg_red, sum, tid, nthreads);
    float mean = tot_sum * p.inv_Cm;
    float sum_sq = 0.0f;
    for (uint j = tid; j < p.Cm; j += nthreads) {
        float dv = float(row[j]) - mean;
        sum_sq += dv * dv;
    }
    float tot_sq = afm_tg_sum<float>(tg_red, sum_sq, tid, nthreads);
    float rstd = rsqrt(tot_sq * p.inv_Cm + p.eps);
    for (uint j = tid; j < p.Cm; j += nthreads) {
        ulong oidx = ulong(m_idx) * ulong(p.Cm) + j;
        float xn = (float(row[j]) - mean) * rstd * ln_gamma[j] + ln_beta[j];
        float val = xn * afm_sigmoid(float(g_out[oidx]));
        if (has_res) val += float(residual[oidx]);
        out[oidx] = T(val);
    }
}

template <typename T>
inline void trimul_out_fused_impl(
    device const T* c_in,
    device const float* ln_gamma,
    device const float* ln_beta,
    device const T* w_out,
    device const float* b_out,
    device const T* g_out,
    device const T* residual,
    device T* out,
    constant TriMulGateParams& p,
    uint tid,
    uint tgid,
    threadgroup float* tg_cn,
    threadgroup float* tg_red)
{
    const uint m_idx = tgid;
    if (m_idx >= p.M) return;
    const uint nthreads = 128u;
    const bool has_bias = (p.flags & 4u) != 0u;
    const bool has_res = (p.flags & 8u) != 0u;

    device const T* row = c_in + ulong(m_idx) * ulong(p.Cm);
    float sum = 0.0f;
    for (uint j = tid; j < p.Cm; j += nthreads) {
        float v = float(row[j]);
        tg_cn[j] = v;
        sum += v;
    }
    float tot_sum = afm_tg_sum<float>(tg_red, sum, tid, nthreads);
    float mean = tot_sum * p.inv_Cm;
    float sum_sq = 0.0f;
    for (uint j = tid; j < p.Cm; j += nthreads) {
        float dv = tg_cn[j] - mean;
        sum_sq += dv * dv;
    }
    float tot_sq = afm_tg_sum<float>(tg_red, sum_sq, tid, nthreads);
    float rstd = rsqrt(tot_sq * p.inv_Cm + p.eps);
    for (uint j = tid; j < p.Cm; j += nthreads) {
        tg_cn[j] = (tg_cn[j] - mean) * rstd * ln_gamma[j] + ln_beta[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = tid; c < p.C; c += nthreads) {
        device const T* wo_row = w_out + ulong(c) * ulong(p.Cm);
        float s = has_bias ? b_out[c] : 0.0f;
        for (uint j = 0u; j < p.Cm; ++j) {
            s += tg_cn[j] * float(wo_row[j]);
        }
        ulong oidx = ulong(m_idx) * ulong(p.C) + c;
        float val = s * afm_sigmoid(float(g_out[oidx]));
        if (has_res) val += float(residual[oidx]);
        out[oidx] = T(val);
    }
}

#define DEFINE_TRIMUL_KERNELS(SFX, T)                                               \
kernel void afm_trimul_in_pre_##SFX(                                                \
    device const T* a_proj [[buffer(0)]],                                           \
    device const T* ga_proj [[buffer(1)]],                                          \
    device const T* b_proj [[buffer(2)]],                                           \
    device const T* gb_proj [[buffer(3)]],                                          \
    device const float* mask [[buffer(4)]],                                         \
    device T* out_a [[buffer(5)]],                                                  \
    device T* out_b [[buffer(6)]],                                                  \
    constant TriMulGateParams& p [[buffer(7)]],                                     \
    uint gid [[thread_position_in_grid]])                                           \
{                                                                                   \
    trimul_in_preproj_impl<T>(a_proj, ga_proj, b_proj, gb_proj, mask, out_a, out_b, p, gid); \
}                                                                                   \
kernel void afm_trimul_in_fused_##SFX(                                              \
    device const T* z [[buffer(0)]],                                                \
    device const float* mask [[buffer(1)]],                                         \
    device const float* ln_gamma [[buffer(2)]],                                     \
    device const float* ln_beta [[buffer(3)]],                                      \
    device const T* w_a [[buffer(4)]],                                              \
    device const float* b_a [[buffer(5)]],                                          \
    device const T* w_ga [[buffer(6)]],                                             \
    device const float* b_ga [[buffer(7)]],                                         \
    device const T* w_b [[buffer(8)]],                                              \
    device const float* b_b [[buffer(9)]],                                          \
    device const T* w_gb [[buffer(10)]],                                            \
    device const float* b_gb [[buffer(11)]],                                        \
    device T* out_a [[buffer(12)]],                                                 \
    device T* out_b [[buffer(13)]],                                                 \
    device T* out_xnorm [[buffer(14)]],                                             \
    constant TriMulGateParams& p [[buffer(15)]],                                    \
    uint tid [[thread_index_in_threadgroup]],                                       \
    uint tgid [[threadgroup_position_in_grid]])                                     \
{                                                                                   \
    threadgroup float tg_xn[1024u];                                                 \
    threadgroup float tg_red[16u];                                                  \
    trimul_in_fused_impl<T>(                                                        \
        z, mask, ln_gamma, ln_beta, w_a, b_a, w_ga, b_ga, w_b, b_b, w_gb, b_gb,     \
        out_a, out_b, out_xnorm, p, tid, tgid, tg_xn, tg_red);                      \
}                                                                                   \
kernel void afm_trimul_out_pre_##SFX(                                               \
    device const T* c_in [[buffer(0)]],                                             \
    device const float* ln_gamma [[buffer(1)]],                                     \
    device const float* ln_beta [[buffer(2)]],                                      \
    device const T* g_out [[buffer(3)]],                                            \
    device const T* residual [[buffer(4)]],                                         \
    device T* out [[buffer(5)]],                                                    \
    constant TriMulGateParams& p [[buffer(6)]],                                     \
    uint tid [[thread_index_in_threadgroup]],                                       \
    uint tgid [[threadgroup_position_in_grid]])                                     \
{                                                                                   \
    threadgroup float tg_red[16u];                                                  \
    trimul_out_preproj_impl<T>(c_in, ln_gamma, ln_beta, g_out, residual, out, p, tid, tgid, tg_red); \
}                                                                                   \
kernel void afm_trimul_out_fused_##SFX(                                             \
    device const T* c_in [[buffer(0)]],                                             \
    device const float* ln_gamma [[buffer(1)]],                                     \
    device const float* ln_beta [[buffer(2)]],                                      \
    device const T* w_out [[buffer(3)]],                                            \
    device const float* b_out [[buffer(4)]],                                        \
    device const T* g_out [[buffer(5)]],                                            \
    device const T* residual [[buffer(6)]],                                         \
    device T* out [[buffer(7)]],                                                    \
    constant TriMulGateParams& p [[buffer(8)]],                                     \
    uint tid [[thread_index_in_threadgroup]],                                       \
    uint tgid [[threadgroup_position_in_grid]])                                     \
{                                                                                   \
    threadgroup float tg_cn[1024u];                                                 \
    threadgroup float tg_red[16u];                                                  \
    trimul_out_fused_impl<T>(                                                       \
        c_in, ln_gamma, ln_beta, w_out, b_out, g_out, residual, out, p,             \
        tid, tgid, tg_cn, tg_red);                                                  \
}

DEFINE_TRIMUL_KERNELS(f32, float)
DEFINE_TRIMUL_KERNELS(f16, half)
DEFINE_TRIMUL_KERNELS(bf16, bfloat)

// ---------------------------------------------------------------------------
// Op 4: Flash Self-Attention with Fused RoPE + QK-RMSNorm/LN + Key/SeqId Mask
// Supports ESMC-600M / 6B (FULL_DIM_LN, GPT-NeoX half-split RoPE, seq_id I32)
// and ESM2 (unmasked or key_mask U8, optional RoPE / HEAD_RMS / HEAD_LN).
// ---------------------------------------------------------------------------
struct EsmcAttnParams {
    uint B;
    uint L;
    uint H;
    uint D;
    uint norm_kind;
    uint flags;
    float scale;
    float inv_log_base; // -log(rope_base) * 2 / D
    float eps;
    uint extra_flags; // bit 0: has_q_beta, bit 1: has_k_beta
};

template <typename T>
inline void esmc_full_ln_stats_impl(
    device const T* q,
    device const T* k,
    device float* q_stats,
    device float* k_stats,
    constant EsmcAttnParams& p,
    uint tid,
    uint tgid,
    threadgroup float* tg_red)
{
    uint bl = tgid;
    if (bl >= p.B * p.L) return;
    uint width = p.H * p.D;
    float inv_w = 1.0f / float(width);
    ulong base = ulong(bl) * ulong(width);
    float sq = 0.0f, sk = 0.0f;
    for (uint idx = tid; idx < width; idx += 128u) {
        sq += float(q[base + idx]);
        sk += float(k[base + idx]);
    }
    float tq = afm_tg_sum<float>(tg_red, sq, tid, 128u);
    float tk = afm_tg_sum<float>(tg_red, sk, tid, 128u);
    float mq = tq * inv_w;
    float mk = tk * inv_w;
    float sq2 = 0.0f, sk2 = 0.0f;
    for (uint idx = tid; idx < width; idx += 128u) {
        float dq = float(q[base + idx]) - mq;
        float dk = float(k[base + idx]) - mk;
        sq2 += dq * dq;
        sk2 += dk * dk;
    }
    float tq2 = afm_tg_sum<float>(tg_red, sq2, tid, 128u);
    float tk2 = afm_tg_sum<float>(tg_red, sk2, tid, 128u);
    if (tid == 0u) {
        q_stats[ulong(bl) * 2u + 0u] = mq;
        q_stats[ulong(bl) * 2u + 1u] = rsqrt(tq2 * inv_w + p.eps);
        k_stats[ulong(bl) * 2u + 0u] = mk;
        k_stats[ulong(bl) * 2u + 1u] = rsqrt(tk2 * inv_w + p.eps);
    }
}

template <typename T>
inline void esmc_attn_fwd_impl(
    device const T* q,
    device const T* k,
    device const T* v,
    device const float* q_gamma,
    device const float* k_gamma,
    device const float* q_beta,
    device const float* k_beta,
    device const uchar* key_mask_u8,
    device const int* seq_id_i32,
    device const float* q_stats,
    device const float* k_stats,
    device T* out,
    device float* lse,
    constant EsmcAttnParams& p,
    uint tid,
    uint3 tgid,
    threadgroup float* k_tg,      // [2048] floats (BK=32 for D<=64, BK=16 for D>64)
    threadgroup float* v_tg,      // [2048] floats
    threadgroup float* q_tg,      // [4 * 128] = 2 KB
    threadgroup float* inv_f_tg,  // [64] = 256 B
    threadgroup float* p_tg)      // [4 * 32] = 512 B
{
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr uint BQ = 8u;

    const uint do_rope     = (p.flags & 1u) != 0u;
    const uint rope_inter  = (p.flags & 2u) != 0u;
    const uint is_causal   = (p.flags & 4u) != 0u;
    const uint has_kmask   = (p.flags & 8u) != 0u;
    const uint has_seqid   = (p.flags & 16u) != 0u;
    const uint write_lse   = (p.flags & 32u) != 0u;
    const bool has_q_beta  = (p.extra_flags & 1u) != 0u;
    const bool has_k_beta  = (p.extra_flags & 2u) != 0u;

    const uint D = p.D;
    const uint ld = D + 1u; // bank-conflict-free stride!
    const uint H = p.H;
    const uint L = p.L;
    const uint BK = (D <= 64u) ? 32u : 16u;
    const uint half_d = D >> 1u;
    const uint hd_stride = H * D;
    const uint q_base = tgid.x * BQ;
    const uint bh = tgid.y;
    const uint b = lf_udiv(bh, H);
    const uint h = bh - b * H;
    const float scale_log2e = p.scale * kLog2e;
    const ulong b_base = ulong(b) * ulong(L) * ulong(hd_stride);
    const ulong b_mask_base = ulong(b) * ulong(L);

    const uint sg_id = tid >> 5u; // 0..7
    const uint lane = tid & 31u;  // 0..31
    const uint qi = q_base + sg_id;
    const bool q_valid = qi < L;

    // Precompute RoPE inverse frequencies ONCE per threadgroup!
    if (do_rope && tid < half_d) {
        inv_f_tg[tid] = exp(float(tid) * p.inv_log_base);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int q_sid = 0;
    if (q_valid && has_seqid) q_sid = seq_id_i32[b_mask_base + qi];

    // Load Q, fuse QK-norm + RoPE into q_tg[sg_id * 128 ..]
    threadgroup float* q_row = q_tg + sg_id * 128u;
    if (q_valid) {
        ulong q_off = b_base + ulong(qi) * ulong(hd_stride) + ulong(h) * D;
        if (p.norm_kind == 1u || p.norm_kind == 3u) {
            float inv_d = 1.0f / float(D);
            float qm = 0.0f;
            float s2 = 0.0f;
            if (p.norm_kind == 3u) {
                float s = 0.0f;
                for (uint d = lane; d < D; d += 32u) {
                    float val = float(q[q_off + d]);
                    q_row[d] = val;
                    s += val;
                }
                qm = simd_sum(s) * inv_d;
                for (uint d = lane; d < D; d += 32u) {
                    float dv = q_row[d] - qm;
                    s2 += dv * dv;
                }
            } else {
                for (uint d = lane; d < D; d += 32u) {
                    float val = float(q[q_off + d]);
                    q_row[d] = val;
                    s2 += val * val;
                }
            }
            float qrstd = rsqrt(simd_sum(s2) * inv_d + p.eps);
            for (uint d = lane; d < D; d += 32u) {
                float nv = (q_row[d] - qm) * qrstd * q_gamma[d];
                if (p.norm_kind == 3u && has_q_beta) nv += q_beta[d];
                q_row[d] = nv;
            }
        } else if (p.norm_kind == 2u) {
            ulong bl = ulong(b) * ulong(L) + qi;
            float qm = q_stats[bl * 2u + 0u];
            float qrstd = q_stats[bl * 2u + 1u];
            uint hd0 = h * D;
            for (uint d = lane; d < D; d += 32u) {
                float nv = (float(q[q_off + d]) - qm) * qrstd * q_gamma[hd0 + d];
                if (has_q_beta) nv += q_beta[hd0 + d];
                q_row[d] = nv;
            }
        } else {
            for (uint d = lane; d < D; d += 32u) q_row[d] = float(q[q_off + d]);
        }
        if (do_rope) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pair = lane; pair < half_d; pair += 32u) {
                float freq = float(qi) * inv_f_tg[pair];
                float cs = cos(freq);
                float sn = sin(freq);
                uint i0 = rope_inter ? (pair << 1u) : pair;
                uint i1 = rope_inter ? ((pair << 1u) + 1u) : (pair + half_d);
                float x0 = q_row[i0];
                float x1 = q_row[i1];
                q_row[i0] = x0 * cs - x1 * sn;
                q_row[i1] = x0 * sn + x1 * cs;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // D <= 128 => max 4 elems/lane
    float m_i = -INFINITY;
    float l_i = 0.0f;
    threadgroup float* sg_p = p_tg + sg_id * 32u;
    const uint k_end = is_causal ? min(L, q_base + BQ) : L;

    for (uint k0 = 0u; k0 < k_end; k0 += BK) {
        uint k_lim = min(BK, L - k0);
        // Cooperatively load K/V tile [k_lim, D] across 8 simdgroups, bank-conflict-free!
        for (uint kr = sg_id; kr < k_lim; kr += 8u) {
            uint kj = k0 + kr;
            ulong k_off = b_base + ulong(kj) * ulong(hd_stride) + ulong(h) * D;
            threadgroup float* kp = k_tg + kr * ld;
            threadgroup float* vp = v_tg + kr * ld;
            bool k_val_ok = (!has_kmask || key_mask_u8[b_mask_base + kj] != 0u) &&
                            (!has_seqid || seq_id_i32[b_mask_base + kj] >= 0);
            if (!k_val_ok) {
                for (uint d = lane; d < D; d += 32u) {
                    kp[d] = 0.0f;
                    vp[d] = 0.0f;
                }
                continue;
            }
            if (p.norm_kind == 1u || p.norm_kind == 3u) {
                float inv_d = 1.0f / float(D);
                float km = 0.0f;
                float s2 = 0.0f;
                if (p.norm_kind == 3u) {
                    float s = 0.0f;
                    for (uint d = lane; d < D; d += 32u) {
                        float val = float(k[k_off + d]);
                        kp[d] = val;
                        s += val;
                        vp[d] = float(v[k_off + d]);
                    }
                    km = simd_sum(s) * inv_d;
                    for (uint d = lane; d < D; d += 32u) {
                        float dv = kp[d] - km;
                        s2 += dv * dv;
                    }
                } else {
                    for (uint d = lane; d < D; d += 32u) {
                        float val = float(k[k_off + d]);
                        kp[d] = val;
                        s2 += val * val;
                        vp[d] = float(v[k_off + d]);
                    }
                }
                float krstd = rsqrt(simd_sum(s2) * inv_d + p.eps);
                for (uint d = lane; d < D; d += 32u) {
                    float nv = (kp[d] - km) * krstd * k_gamma[d];
                    if (p.norm_kind == 3u && has_k_beta) nv += k_beta[d];
                    kp[d] = nv;
                }
            } else if (p.norm_kind == 2u) {
                ulong bl = ulong(b) * ulong(L) + kj;
                float km = k_stats[bl * 2u + 0u];
                float krstd = k_stats[bl * 2u + 1u];
                uint hd0 = h * D;
                for (uint d = lane; d < D; d += 32u) {
                    float nv = (float(k[k_off + d]) - km) * krstd * k_gamma[hd0 + d];
                    if (has_k_beta) nv += k_beta[hd0 + d];
                    kp[d] = nv;
                    vp[d] = float(v[k_off + d]);
                }
            } else {
                for (uint d = lane; d < D; d += 32u) {
                    kp[d] = float(k[k_off + d]);
                    vp[d] = float(v[k_off + d]);
                }
            }
            if (do_rope) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pair = lane; pair < half_d; pair += 32u) {
                    float freq = float(kj) * inv_f_tg[pair];
                    float cs = cos(freq);
                    float sn = sin(freq);
                    uint i0 = rope_inter ? (pair << 1u) : pair;
                    uint i1 = rope_inter ? ((pair << 1u) + 1u) : (pair + half_d);
                    float x0 = kp[i0];
                    float x1 = kp[i1];
                    kp[i0] = x0 * cs - x1 * sn;
                    kp[i1] = x0 * sn + x1 * cs;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_valid) {
            uint kj = k0 + lane;
            float score_l2 = -INFINITY;
            if (lane < k_lim) {
                bool active = true;
                if (is_causal && kj > qi) active = false;
                if (active && has_kmask && key_mask_u8[b_mask_base + kj] == 0u) active = false;
                if (active && has_seqid) {
                    int k_sid = seq_id_i32[b_mask_base + kj];
                    if (q_sid < 0 || k_sid < 0 || q_sid != k_sid) active = false;
                }
                if (active) {
                    threadgroup float* kp = k_tg + lane * ld;
                    float dot = 0.0f;
                    for (uint d = 0u; d < D; ++d) dot += q_row[d] * kp[d];
                    score_l2 = dot * scale_log2e;
                }
            }
            float m_tile = simd_max(score_l2);
            if (m_tile > -INFINITY) {
                float new_m = max(m_i, m_tile);
                float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - new_m);
                float pw = (score_l2 > -INFINITY) ? exp2(score_l2 - new_m) : 0.0f;
                float tile_sum = simd_sum(pw);
                sg_p[lane] = pw;
                simdgroup_barrier(mem_flags::mem_threadgroup);

                l_i = l_i * alpha + tile_sum;
                m_i = new_m;

                for (uint t = 0u; t < 4u; ++t) {
                    uint d = lane + (t << 5u);
                    if (d < D) {
                        float av = acc[t] * alpha;
                        for (uint kl = 0u; kl < k_lim; ++kl) {
                            float w = sg_p[kl];
                            if (w != 0.0f) av += w * v_tg[kl * ld + d];
                        }
                        acc[t] = av;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        ulong o_off = b_base + ulong(qi) * ulong(hd_stride) + ulong(h) * D;
        for (uint t = 0u; t < 4u; ++t) {
            uint d = lane + (t << 5u);
            if (d < D) out[o_off + d] = T(acc[t] * inv_l);
        }
        if (write_lse && lane == 0u) {
            ulong lse_off = (ulong(b) * ulong(L) + qi) * ulong(H) + h;
            lse[lse_off] = (l_i > 0.0f) ? (m_i * 0.6931471805599453f + log(l_i)) : -INFINITY;
        }
    }
}

#define DEFINE_ESMC_KERNELS(SFX, T)                                                   \
kernel void afm_esmc_ln_stats_##SFX(                                                  \
    device const T* q [[buffer(0)]],                                                  \
    device const T* k [[buffer(1)]],                                                  \
    device float* q_stats [[buffer(2)]],                                              \
    device float* k_stats [[buffer(3)]],                                              \
    constant EsmcAttnParams& p [[buffer(4)]],                                         \
    uint tid [[thread_index_in_threadgroup]],                                         \
    uint tgid [[threadgroup_position_in_grid]])                                       \
{                                                                                     \
    threadgroup float tg_red[16u];                                                    \
    esmc_full_ln_stats_impl<T>(q, k, q_stats, k_stats, p, tid, tgid, tg_red);         \
}                                                                                     \
kernel void afm_esmc_attn_fwd_##SFX(                                                  \
    device const T* q [[buffer(0)]],                                                  \
    device const T* k [[buffer(1)]],                                                  \
    device const T* v [[buffer(2)]],                                                  \
    device const float* q_gamma [[buffer(3)]],                                        \
    device const float* k_gamma [[buffer(4)]],                                        \
    device const float* q_beta [[buffer(5)]],                                         \
    device const float* k_beta [[buffer(6)]],                                         \
    device const uchar* key_mask_u8 [[buffer(7)]],                                    \
    device const int* seq_id_i32 [[buffer(8)]],                                       \
    device const float* q_stats [[buffer(9)]],                                        \
    device const float* k_stats [[buffer(10)]],                                       \
    device T* out [[buffer(11)]],                                                     \
    device float* lse [[buffer(12)]],                                                 \
    constant EsmcAttnParams& p [[buffer(13)]],                                        \
    uint tid [[thread_index_in_threadgroup]],                                         \
    uint3 tgid [[threadgroup_position_in_grid]])                                      \
{                                                                                     \
    threadgroup float k_tg[32u * 65u];                                                \
    threadgroup float v_tg[32u * 65u];                                                \
    threadgroup float q_tg[8u * 128u];                                                \
    threadgroup float inv_f_tg[64u];                                                  \
    threadgroup float p_tg[8u * 32u];                                                 \
    esmc_attn_fwd_impl<T>(                                                            \
        q, k, v, q_gamma, k_gamma, q_beta, k_beta, key_mask_u8, seq_id_i32,           \
        q_stats, k_stats, out, lse, p, tid, tgid, k_tg, v_tg, q_tg, inv_f_tg, p_tg);  \
}

// Fast simdgroup_matrix Flash Attention for canonical D=64 BF16/FP16 (ESMC/ESM2).
// 4 simdgroups (128 threads) => BQ=32 queries share BK=32 K/V tile in SRAM.
// Hardware MMA for both Q@K^T and P@V with FP32 online softmax & LSE!
template <typename T>
inline void esmc_attn_sg64_impl(
    device const T* q,
    device const T* k,
    device const T* v,
    device const float* q_gamma,
    device const float* k_gamma,
    device const float* q_beta,
    device const float* k_beta,
    device const uchar* key_mask_u8,
    device const int* seq_id_i32,
    device const float* q_stats,
    device const float* k_stats,
    device T* out,
    device float* lse,
    constant EsmcAttnParams& p,
    uint tid,
    uint3 tgid,
    threadgroup T* q_tg,          // [32 * 64] = 4 KB
    threadgroup T* k_tg,          // [32 * 64] = 4 KB
    threadgroup T* v_tg,          // [32 * 64] = 4 KB
    threadgroup float* s_tg,      // [4 * 8 * 32] = 4 KB
    threadgroup T* p_tg,          // [4 * 8 * 32] = 2 KB
    threadgroup float* inv_f_tg)  // [32] = 128 B
{
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D = 64u;
    constexpr uint half_d = 32u;

    const uint do_rope    = (p.flags & 1u) != 0u;
    const uint rope_inter = (p.flags & 2u) != 0u;
    const uint is_causal  = (p.flags & 4u) != 0u;
    const uint has_kmask  = (p.flags & 8u) != 0u;
    const uint has_seqid  = (p.flags & 16u) != 0u;
    const uint write_lse  = (p.flags & 32u) != 0u;
    const bool has_q_beta = (p.extra_flags & 1u) != 0u;
    const bool has_k_beta = (p.extra_flags & 2u) != 0u;

    const uint H = p.H;
    const uint L = p.L;
    const uint hd_stride = H * D;
    const uint q_base = tgid.x * BQ;
    const uint bh = tgid.y;
    const uint b = lf_udiv(bh, H);
    const uint h = bh - b * H;
    const float scale_log2e = p.scale * kLog2e;
    const ulong b_base = ulong(b) * ulong(L) * ulong(hd_stride);
    const ulong b_mask_base = ulong(b) * ulong(L);

    const uint sg_id = tid >> 5u; // 0..3
    const uint lane = tid & 31u;  // 0..31
    const uint qr_sg = sg_id * 8u;

    if (do_rope && tid < half_d) {
        inv_f_tg[tid] = exp(float(tid) * p.inv_log_base);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load Q[32, 64] cooperatively across 4 simdgroups (8 rows per sg, 32 lanes => 2 elems/lane)
    for (uint rr = 0u; rr < 8u; ++rr) {
        uint ql = qr_sg + rr;
        uint qi = q_base + ql;
        threadgroup T* q_dst = q_tg + ql * D;
        if (qi < L) {
            ulong q_off = b_base + ulong(qi) * ulong(hd_stride) + ulong(h) * D;
            float v0 = float(q[q_off + lane]);
            float v1 = float(q[q_off + lane + 32u]);
            if (p.norm_kind == 1u || p.norm_kind == 3u) {
                float qm = 0.0f;
                float d0 = v0;
                float d1 = v1;
                if (p.norm_kind == 3u) {
                    qm = simd_sum(v0 + v1) * (1.0f / 64.0f);
                    d0 = v0 - qm;
                    d1 = v1 - qm;
                }
                float qrstd = rsqrt(simd_sum(d0 * d0 + d1 * d1) * (1.0f / 64.0f) + p.eps);
                v0 = d0 * qrstd * q_gamma[lane];
                v1 = d1 * qrstd * q_gamma[lane + 32u];
                if (p.norm_kind == 3u && has_q_beta) {
                    v0 += q_beta[lane];
                    v1 += q_beta[lane + 32u];
                }
            } else if (p.norm_kind == 2u) {
                ulong bl = ulong(b) * ulong(L) + qi;
                float qm = q_stats[bl * 2u + 0u];
                float qrstd = q_stats[bl * 2u + 1u];
                uint hd0 = h * D + lane;
                v0 = (v0 - qm) * qrstd * q_gamma[hd0];
                v1 = (v1 - qm) * qrstd * q_gamma[hd0 + 32u];
                if (has_q_beta) {
                    v0 += q_beta[hd0];
                    v1 += q_beta[hd0 + 32u];
                }
            }
            if (do_rope) {
                if (!rope_inter) {
                    float freq = float(qi) * inv_f_tg[lane];
                    float cs = cos(freq);
                    float sn = sin(freq);
                    float r0 = v0 * cs - v1 * sn;
                    float r1 = v0 * sn + v1 * cs;
                    v0 = r0;
                    v1 = r1;
                } else {
                    afm_rope_interleaved_d64_reg(v0, v1, qi, lane, inv_f_tg);
                }
            }
            q_dst[lane] = T(v0);
            q_dst[lane + 32u] = T(v1);
        } else {
            q_dst[lane] = T(0.0f);
            q_dst[lane + 32u] = T(0.0f);
        }
    }

    threadgroup float* sg_s = s_tg + sg_id * 256u;
    threadgroup T* sg_p = p_tg + sg_id * 256u;

    float m_row[8];
    float l_row[8];
    int q_sids[8];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < 8u; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
        uint qi = q_base + qr_sg + r;
        q_sids[r] = (has_seqid && qi < L) ? seq_id_i32[b_mask_base + qi] : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Preload Q[8, 64] tiles into registers (8 simdgroup_matrix<T, 8, 8>).
    // Keep o_mat[8] register-resident across K-tiles (eliminates 8 KiB sg_o SRAM thrash!).
    simdgroup_matrix<T, 8, 8> q_mat[8];
    simdgroup_matrix<float, 8, 8> o_mat[8];
    _Pragma("clang loop unroll(full)")
    for (uint d8 = 0u; d8 < 8u; ++d8) {
        simdgroup_load(q_mat[d8], q_tg + qr_sg * D + d8 * 8u, D);
        o_mat[d8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint k_end = is_causal ? min(L, q_base + BQ) : L;
    for (uint k0 = 0u; k0 < k_end; k0 += BK) {
        uint k_lim = min(BK, L - k0);
        // Load K[32, 64] and V[32, 64] across 4 simdgroups (8 key rows each)
        for (uint rr = 0u; rr < 8u; ++rr) {
            uint kl = qr_sg + rr;
            uint kj = k0 + kl;
            threadgroup T* k_dst = k_tg + kl * D;
            threadgroup T* v_dst = v_tg + kl * D;
            bool k_val_ok = (kl < k_lim) &&
                            (!has_kmask || key_mask_u8[b_mask_base + kj] != 0u) &&
                            (!has_seqid || seq_id_i32[b_mask_base + kj] >= 0);
            if (k_val_ok) {
                ulong k_off = b_base + ulong(kj) * ulong(hd_stride) + ulong(h) * D;
                float v0 = float(k[k_off + lane]);
                float v1 = float(k[k_off + lane + 32u]);
                if (p.norm_kind == 1u || p.norm_kind == 3u) {
                    float km = 0.0f;
                    float d0 = v0;
                    float d1 = v1;
                    if (p.norm_kind == 3u) {
                        km = simd_sum(v0 + v1) * (1.0f / 64.0f);
                        d0 = v0 - km;
                        d1 = v1 - km;
                    }
                    float krstd = rsqrt(simd_sum(d0 * d0 + d1 * d1) * (1.0f / 64.0f) + p.eps);
                    v0 = d0 * krstd * k_gamma[lane];
                    v1 = d1 * krstd * k_gamma[lane + 32u];
                    if (p.norm_kind == 3u && has_k_beta) {
                        v0 += k_beta[lane];
                        v1 += k_beta[lane + 32u];
                    }
                } else if (p.norm_kind == 2u) {
                    ulong bl = ulong(b) * ulong(L) + kj;
                    float km = k_stats[bl * 2u + 0u];
                    float krstd = k_stats[bl * 2u + 1u];
                    uint hd0 = h * D + lane;
                    v0 = (v0 - km) * krstd * k_gamma[hd0];
                    v1 = (v1 - km) * krstd * k_gamma[hd0 + 32u];
                    if (has_k_beta) {
                        v0 += k_beta[hd0];
                        v1 += k_beta[hd0 + 32u];
                    }
                }
                if (do_rope) {
                    if (!rope_inter) {
                        float freq = float(kj) * inv_f_tg[lane];
                        float cs = cos(freq);
                        float sn = sin(freq);
                        float r0 = v0 * cs - v1 * sn;
                        float r1 = v0 * sn + v1 * cs;
                        v0 = r0;
                        v1 = r1;
                    } else {
                        afm_rope_interleaved_d64_reg(v0, v1, kj, lane, inv_f_tg);
                    }
                }
                k_dst[lane] = T(v0);
                k_dst[lane + 32u] = T(v1);
                v_dst[lane] = v[k_off + lane];
                v_dst[lane + 32u] = v[k_off + lane + 32u];
            } else {
                k_dst[lane] = T(0.0f);
                k_dst[lane + 32u] = T(0.0f);
                v_dst[lane] = T(0.0f);
                v_dst[lane + 32u] = T(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hardware MMA: S[8, 32] = Q[8, 64] @ K[32, 64]^T
        simdgroup_matrix<float, 8, 8> s_mat[4];
        _Pragma("clang loop unroll(full)")
        for (uint kt = 0u; kt < 4u; ++kt) {
            s_mat[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        _Pragma("clang loop unroll(full)")
        for (uint d8 = 0u; d8 < 8u; ++d8) {
            _Pragma("clang loop unroll(full)")
            for (uint kt = 0u; kt < 4u; ++kt) {
                simdgroup_matrix<T, 8, 8> km;
                simdgroup_load(km, k_tg + (kt * 8u) * D + d8 * 8u, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_mat[kt], q_mat[d8], km, s_mat[kt]);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint kt = 0u; kt < 4u; ++kt) {
            simdgroup_store(s_mat[kt], sg_s + kt * 8u, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax over 8 rows x 32 keys (all 32 lanes cooperate per row)
        uint kj = k0 + lane;
        bool k_ok_base = (lane < k_lim) && (!has_kmask || key_mask_u8[b_mask_base + kj] != 0u);
        int k_sid = (has_seqid && lane < k_lim) ? seq_id_i32[b_mask_base + kj] : -1;
        float alpha_arr[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        bool any_valid = false;
        bool any_rescale = false;
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 8u; ++r) {
            uint qi = q_base + qr_sg + r;
            float sc = -INFINITY;
            if (qi < L && k_ok_base && (!is_causal || kj <= qi)) {
                bool sid_ok = !has_seqid || (q_sids[r] >= 0 && k_sid >= 0 && q_sids[r] == k_sid);
                if (sid_ok) sc = sg_s[r * BK + lane] * scale_log2e;
            }
            float m_tile = simd_max(sc);
            float o_alpha = 1.0f;
            float pw = 0.0f;
            if (m_tile > -INFINITY) {
                any_valid = true;
                float prev_m = m_row[r];
                float new_m = max(prev_m, m_tile);
                float l_alpha = (prev_m == -INFINITY) ? 0.0f : exp2(prev_m - new_m);
                // o_mat rows initialized to 0.0f stay exact under 1.0f on first valid tile.
                o_alpha = (prev_m == -INFINITY) ? 1.0f : l_alpha;
                pw = (sc > -INFINITY) ? exp2(sc - new_m) : 0.0f;
                float tsum = simd_sum(pw);
                l_row[r] = l_row[r] * l_alpha + tsum;
                m_row[r] = new_m;
            }
            alpha_arr[r] = o_alpha;
            if (o_alpha != 1.0f) any_rescale = true;
            sg_p[r * BK + lane] = T(pw);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (any_valid) {
            if (any_rescale) {
                // Rescale register-resident o_mat via 8x8 diagonal matrix in sg_s[0..63]
                // (layout-independent across all Apple Silicon GPU generations).
                if (lane != 0u && lane != 9u && lane != 18u && lane != 27u) {
                    sg_s[lane] = 0.0f;
                }
                uint l2 = lane + 32u;
                if (l2 != 36u && l2 != 45u && l2 != 54u && l2 != 63u) {
                    sg_s[l2] = 0.0f;
                }
                if (lane == 0u) {
                    sg_s[0]  = alpha_arr[0];
                    sg_s[9]  = alpha_arr[1];
                    sg_s[18] = alpha_arr[2];
                    sg_s[27] = alpha_arr[3];
                    sg_s[36] = alpha_arr[4];
                    sg_s[45] = alpha_arr[5];
                    sg_s[54] = alpha_arr[6];
                    sg_s[63] = alpha_arr[7];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_matrix<float, 8, 8> dm;
                simdgroup_load(dm, sg_s, 8u);
                simdgroup_matrix<float, 8, 8> zero_mat = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                _Pragma("clang loop unroll(full)")
                for (uint d8 = 0u; d8 < 8u; ++d8) {
                    simdgroup_matrix<float, 8, 8> tmp;
                    simdgroup_multiply_accumulate(tmp, dm, o_mat[d8], zero_mat);
                    o_mat[d8] = tmp;
                }
            }
            // Hardware MMA: O[8, 64] += P[8, 32] @ V[32, 64] (register-resident across K-tiles!)
            _Pragma("clang loop unroll(full)")
            for (uint d8 = 0u; d8 < 8u; ++d8) {
                _Pragma("clang loop unroll(full)")
                for (uint kt = 0u; kt < 4u; ++kt) {
                    simdgroup_matrix<T, 8, 8> pm, vm;
                    simdgroup_load(pm, sg_p + kt * 8u, BK);
                    simdgroup_load(vm, v_tg + (kt * 8u) * D + d8 * 8u, D);
                    simdgroup_multiply_accumulate(o_mat[d8], pm, vm, o_mat[d8]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store normalized output in two coalesced [8, 32] halves via sg_s + optional LSE.
    _Pragma("clang loop unroll(full)")
    for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
        uint d_off = half_idx * 32u;
        if (half_idx == 0u) {
            simdgroup_store(o_mat[0], sg_s + 0u,  32u);
            simdgroup_store(o_mat[1], sg_s + 8u,  32u);
            simdgroup_store(o_mat[2], sg_s + 16u, 32u);
            simdgroup_store(o_mat[3], sg_s + 24u, 32u);
        } else {
            simdgroup_store(o_mat[4], sg_s + 0u,  32u);
            simdgroup_store(o_mat[5], sg_s + 8u,  32u);
            simdgroup_store(o_mat[6], sg_s + 16u, 32u);
            simdgroup_store(o_mat[7], sg_s + 24u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 8u; ++r) {
            uint qi = q_base + qr_sg + r;
            if (qi < L) {
                float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
                ulong o_off = b_base + ulong(qi) * ulong(hd_stride) + ulong(h) * D + d_off;
                out[o_off + lane] = T(sg_s[r * 32u + lane] * inv_l);
            }
        }
        if (half_idx == 0u) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (write_lse && lane == 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 8u; ++r) {
            uint qi = q_base + qr_sg + r;
            if (qi < L) {
                ulong lse_off = (ulong(b) * ulong(L) + qi) * ulong(H) + h;
                lse[lse_off] = (l_row[r] > 0.0f) ? (m_row[r] * 0.6931471805599453f + log(l_row[r])) : -INFINITY;
            }
        }
    }
}

#define DEFINE_ESMC_SG64_KERNEL(SFX, T)                                               \
kernel void afm_esmc_attn_sg64_##SFX(                                                 \
    device const T* q [[buffer(0)]],                                                  \
    device const T* k [[buffer(1)]],                                                  \
    device const T* v [[buffer(2)]],                                                  \
    device const float* q_gamma [[buffer(3)]],                                        \
    device const float* k_gamma [[buffer(4)]],                                        \
    device const float* q_beta [[buffer(5)]],                                         \
    device const float* k_beta [[buffer(6)]],                                         \
    device const uchar* key_mask_u8 [[buffer(7)]],                                    \
    device const int* seq_id_i32 [[buffer(8)]],                                       \
    device const float* q_stats [[buffer(9)]],                                        \
    device const float* k_stats [[buffer(10)]],                                       \
    device T* out [[buffer(11)]],                                                     \
    device float* lse [[buffer(12)]],                                                 \
    constant EsmcAttnParams& p [[buffer(13)]],                                        \
    uint tid [[thread_index_in_threadgroup]],                                         \
    uint3 tgid [[threadgroup_position_in_grid]])                                      \
{                                                                                     \
    threadgroup T q_tg[32u * 64u];                                                    \
    threadgroup T k_tg[32u * 64u];                                                    \
    threadgroup T v_tg[32u * 64u];                                                    \
    threadgroup float s_tg[4u * 8u * 32u];                                            \
    threadgroup T p_tg[4u * 8u * 32u];                                                \
    threadgroup float inv_f_tg[32u];                                                  \
    esmc_attn_sg64_impl<T>(                                                           \
        q, k, v, q_gamma, k_gamma, q_beta, k_beta, key_mask_u8, seq_id_i32,           \
        q_stats, k_stats, out, lse, p, tid, tgid,                                     \
        q_tg, k_tg, v_tg, s_tg, p_tg, inv_f_tg);                                      \
}

DEFINE_ESMC_SG64_KERNEL(f16, half)
DEFINE_ESMC_SG64_KERNEL(bf16, bfloat)

DEFINE_ESMC_KERNELS(f32, float)
DEFINE_ESMC_KERNELS(f16, half)
DEFINE_ESMC_KERNELS(bf16, bfloat)

// ---------------------------------------------------------------------------
// Op 5: Autoregressive ProteinMPNN Decode Loop (ONE dispatch for 1..L steps!)
// Zero per-step CPU sync. 1 threadgroup (128 threads) per batch element b.
// ---------------------------------------------------------------------------
struct MpnnStepParams {
    uint B;
    uint L;
    uint K;
    uint C;
    uint FF;
    uint vocab;
    uint sample_vocab;
    uint step_start;
    uint num_steps;
    uint act_kind;
    uint flags;
    float msg_scale;
    float temp;
    float eps;
    float inv_C;
    uint pad0;
};

template <typename T>
inline void mpnn_decode_loop_impl(
    device float* h_V,
    device const T* h_E,
    device const int* E_idx,
    device float* h_S,
    device uchar* decided,
    device const int* order,
    device const T* w1,
    device const float* b1,
    device const T* w2,
    device const float* b2,
    device const T* w3,
    device const float* b3,
    device const float* ln1_g,
    device const float* ln1_b,
    device const T* w_ff1,
    device const float* b_ff1,
    device const T* w_ff2,
    device const float* b_ff2,
    device const float* ln2_g,
    device const float* ln2_b,
    device const T* w_out,
    device const float* b_out,
    device const T* w_s,
    device const float* bias,
    device const float* gumbel,
    device const uchar* omit_mask,
    device float* logits_out,
    device int* tokens_out,
    constant MpnnStepParams& p,
    uint tid,
    uint tgid,
    threadgroup float* tg_inp,   // [4 * 128] = 512 floats
    threadgroup float* tg_h1,    // [128]
    threadgroup float* tg_h2,    // [128]
    threadgroup float* tg_vi,    // [128]
    threadgroup float* tg_ff,    // [512]
    threadgroup float* tg_log,   // [32]
    threadgroup float* tg_red)   // [16]
{
    const uint b = tgid;
    if (b >= p.B) return;
    const uint C = p.C;
    const uint C4 = C * 4u;
    const uint K = p.K;
    const uint L = p.L;
    const uint FF = p.FF;
    const uint vocab = p.vocab;
    const bool has_embed  = (p.flags & 1u) != 0u;
    const bool has_bias   = (p.flags & 2u) != 0u;
    const bool has_gumbel = (p.flags & 4u) != 0u;
    const bool has_omit   = (p.flags & 8u) != 0u;
    const bool write_log  = (p.flags & 16u) != 0u;
    const float inv_temp  = 1.0f / max(p.temp, 1e-6f);

    const ulong bL = ulong(b) * ulong(L);
    const ulong bLC = bL * ulong(C);
    const ulong bLKC = bL * ulong(K) * ulong(C);
    const ulong bLK = bL * ulong(K);

    for (uint s = 0u; s < p.num_steps; ++s) {
        uint step = p.step_start + s;
        if (step >= L) break;
        int node_raw = order[bL + step];
        if (node_raw < 0 || uint(node_raw) >= L) continue;
        uint node = uint(node_raw);

        // Load h_V[b, node, :] once
        if (tid < C) {
            tg_vi[tid] = h_V[bLC + ulong(node) * C + tid];
            tg_inp[tid] = tg_vi[tid];
        }
        float msg_acc = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Edge gather + 3-layer MLP message reduction across K neighbors
        for (uint k = 0u; k < K; ++k) {
            int j_raw = E_idx[bLK + ulong(node) * K + k];
            bool valid_nbr = (j_raw >= 0) && (uint(j_raw) < L);
            uint j = valid_nbr ? uint(j_raw) : 0u;
            bool j_dec = valid_nbr && (decided[bL + j] != 0u);
            if (tid < C) {
                tg_inp[C + tid] = valid_nbr
                    ? float(h_E[bLKC + (ulong(node) * K + k) * C + tid])
                    : 0.0f;
                tg_inp[2u * C + tid] = j_dec
                    ? h_S[bLC + ulong(j) * C + tid]
                    : 0.0f;
                tg_inp[3u * C + tid] = valid_nbr
                    ? h_V[bLC + ulong(j) * C + tid]
                    : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < C) {
                device const T* w1_row = w1 + ulong(tid) * ulong(C4);
                float z1 = b1[tid];
                for (uint d = 0u; d < C4; ++d) {
                    z1 += tg_inp[d] * float(w1_row[d]);
                }
                tg_h1[tid] = afm_act(z1, p.act_kind);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < C) {
                device const T* w2_row = w2 + ulong(tid) * ulong(C);
                float z2 = b2[tid];
                for (uint d = 0u; d < C; ++d) {
                    z2 += tg_h1[d] * float(w2_row[d]);
                }
                tg_h2[tid] = afm_act(z2, p.act_kind);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < C) {
                device const T* w3_row = w3 + ulong(tid) * ulong(C);
                float z3 = b3[tid];
                for (uint d = 0u; d < C; ++d) {
                    z3 += tg_h2[d] * float(w3_row[d]);
                }
                msg_acc += z3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Residual + two-pass LayerNorm 1
        float v1 = (tid < C) ? (tg_vi[tid] + p.msg_scale * msg_acc) : 0.0f;
        float mean1 = afm_tg_sum<float>(tg_red, v1, tid, 128u) * p.inv_C;
        float dv1 = (tid < C) ? (v1 - mean1) : 0.0f;
        float sq1 = afm_tg_sum<float>(tg_red, dv1 * dv1, tid, 128u);
        float rstd1 = rsqrt(sq1 * p.inv_C + p.eps);
        if (tid < C) {
            tg_vi[tid] = dv1 * rstd1 * ln1_g[tid] + ln1_b[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Position-wise FFN (FF <= 512)
        for (uint f = tid; f < FF; f += 128u) {
            device const T* wf1_row = w_ff1 + ulong(f) * ulong(C);
            float z = b_ff1[f];
            for (uint d = 0u; d < C; ++d) {
                z += tg_vi[d] * float(wf1_row[d]);
            }
            tg_ff[f] = afm_act(z, p.act_kind);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float v2 = 0.0f;
        if (tid < C) {
            device const T* wf2_row = w_ff2 + ulong(tid) * ulong(FF);
            float z = b_ff2[tid];
            for (uint f = 0u; f < FF; ++f) {
                z += tg_ff[f] * float(wf2_row[f]);
            }
            v2 = tg_vi[tid] + z;
        }
        // Two-pass LayerNorm 2
        float mean2 = afm_tg_sum<float>(tg_red, v2, tid, 128u) * p.inv_C;
        float dv2 = (tid < C) ? (v2 - mean2) : 0.0f;
        float sq2 = afm_tg_sum<float>(tg_red, dv2 * dv2, tid, 128u);
        float rstd2 = rsqrt(sq2 * p.inv_C + p.eps);
        if (tid < C) {
            float hn = dv2 * rstd2 * ln2_g[tid] + ln2_b[tid];
            tg_vi[tid] = hn;
            h_V[bLC + ulong(node) * C + tid] = hn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Output logits
        if (tid < vocab) {
            device const T* wo_row = w_out + ulong(tid) * ulong(C);
            float z = b_out[tid];
            for (uint d = 0u; d < C; ++d) {
                z += tg_vi[d] * float(wo_row[d]);
            }
            tg_log[tid] = z;
            if (write_log) {
                logits_out[(bL + node) * ulong(vocab) + tid] = z;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Gumbel-argmax token selection
        if (tid == 0u) {
            int best_v = 0;
            float best_score = -INFINITY;
            ulong lv_base = (bL + node) * ulong(vocab);
            for (uint v = 0u; v < p.sample_vocab; ++v) {
                if (has_omit && omit_mask[v] != 0u) continue;
                float sc = tg_log[v];
                if (has_bias) sc += bias[lv_base + v];
                sc *= inv_temp;
                if (has_gumbel) sc += gumbel[lv_base + v];
                if (sc > best_score) {
                    best_score = sc;
                    best_v = int(v);
                }
            }
            tokens_out[bL + node] = best_v;
            tg_red[15] = as_type<float>(best_v);
            decided[bL + node] = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_embed && tid < C) {
            uint tok = uint(as_type<int>(tg_red[15]));
            h_S[bLC + ulong(node) * C + tid] = float(w_s[ulong(tok) * C + tid]);
        }
        // Guarantee device-memory visibility of h_V, h_S, decided within threadgroup
        // before next autoregressive step starts!
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}

#define DEFINE_MPNN_KERNEL(SFX, T)                                                   \
kernel void afm_mpnn_decode_##SFX(                                                   \
    device float* h_V [[buffer(0)]],                                                 \
    device const T* h_E [[buffer(1)]],                                               \
    device const int* E_idx [[buffer(2)]],                                           \
    device float* h_S [[buffer(3)]],                                                 \
    device uchar* decided [[buffer(4)]],                                             \
    device const int* order [[buffer(5)]],                                           \
    device const T* w1 [[buffer(6)]],                                                \
    device const float* b1 [[buffer(7)]],                                            \
    device const T* w2 [[buffer(8)]],                                                \
    device const float* b2 [[buffer(9)]],                                            \
    device const T* w3 [[buffer(10)]],                                               \
    device const float* b3 [[buffer(11)]],                                           \
    device const float* ln1_g [[buffer(12)]],                                        \
    device const float* ln1_b [[buffer(13)]],                                        \
    device const T* w_ff1 [[buffer(14)]],                                            \
    device const float* b_ff1 [[buffer(15)]],                                        \
    device const T* w_ff2 [[buffer(16)]],                                            \
    device const float* b_ff2 [[buffer(17)]],                                        \
    device const float* ln2_g [[buffer(18)]],                                        \
    device const float* ln2_b [[buffer(19)]],                                        \
    device const T* w_out [[buffer(20)]],                                            \
    device const float* b_out [[buffer(21)]],                                        \
    device const T* w_s [[buffer(22)]],                                              \
    device const float* bias [[buffer(23)]],                                         \
    device const float* gumbel [[buffer(24)]],                                       \
    device const uchar* omit_mask [[buffer(25)]],                                    \
    device float* logits_out [[buffer(26)]],                                         \
    device int* tokens_out [[buffer(27)]],                                           \
    constant MpnnStepParams& p [[buffer(28)]],                                       \
    uint tid [[thread_index_in_threadgroup]],                                        \
    uint tgid [[threadgroup_position_in_grid]])                                      \
{                                                                                    \
    threadgroup float tg_inp[512u];                                                  \
    threadgroup float tg_h1[128u];                                                   \
    threadgroup float tg_h2[128u];                                                   \
    threadgroup float tg_vi[128u];                                                   \
    threadgroup float tg_ff[512u];                                                   \
    threadgroup float tg_log[32u];                                                   \
    threadgroup float tg_red[16u];                                                   \
    mpnn_decode_loop_impl<T>(                                                        \
        h_V, h_E, E_idx, h_S, decided, order,                                        \
        w1, b1, w2, b2, w3, b3, ln1_g, ln1_b,                                        \
        w_ff1, b_ff1, w_ff2, b_ff2, ln2_g, ln2_b,                                    \
        w_out, b_out, w_s, bias, gumbel, omit_mask, logits_out, tokens_out, p,       \
        tid, tgid, tg_inp, tg_h1, tg_h2, tg_vi, tg_ff, tg_log, tg_red);              \
}

DEFINE_MPNN_KERNEL(f32, float)
DEFINE_MPNN_KERNEL(f16, half)
DEFINE_MPNN_KERNEL(bf16, bfloat)

// ---------------------------------------------------------------------------
// Op 6: Strict IEEE-FP32 Flash Invariant Point Attention (`pair` & `pair-free`)
// Exact 3D rigid transforms R @ p + t and R^T @ (out_g - t).
// Direct Euclidean squared distance ||q_g - k_g||^2 (no cancellation).
// Zero O(N^2) point or attention score materialization.
// ---------------------------------------------------------------------------
struct FlashIpaParams {
    uint B;
    uint N;
    uint H;
    uint C_h;
    uint N_qp;
    uint N_vp;
    uint C_z;
    uint flags;
    float s_sc;
    float s_pt;
    float s_pr;
    float norm_eps;
};

kernel void afm_flash_ipa_fwd_f32(
    device const float* q_scalar [[buffer(0)]],
    device const float* k_scalar [[buffer(1)]],
    device const float* v_scalar [[buffer(2)]],
    device const float* q_pts [[buffer(3)]],
    device const float* k_pts [[buffer(4)]],
    device const float* v_pts [[buffer(5)]],
    device const float* rot [[buffer(6)]],
    device const float* trans [[buffer(7)]],
    device const float* head_weights [[buffer(8)]],
    device const float* pair_bias [[buffer(9)]],
    device const float* z [[buffer(10)]],
    device const float* mask [[buffer(11)]],
    device float* out_scalar [[buffer(12)]],
    device float* out_pts_local [[buffer(13)]],
    device float* out_pts_norm [[buffer(14)]],
    device float* out_pair [[buffer(15)]],
    device float* lse [[buffer(16)]],
    constant FlashIpaParams& p [[buffer(17)]],
    uint lane [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint i = tgid.x;
    const uint bh = tgid.y;
    const uint b = lf_udiv(bh, p.H);
    const uint h = bh - b * p.H;
    if (i >= p.N || b >= p.B) return;

    const bool has_bias    = (p.flags & 1u) != 0u;
    const bool has_z       = (p.flags & 2u) != 0u;
    const bool has_mask    = (p.flags & 4u) != 0u;
    const bool raw_hw      = (p.flags & 8u) != 0u;
    const bool write_pnorm = (p.flags & 32u) != 0u;
    const bool write_lse   = (p.flags & 64u) != 0u;

    const uint N = p.N;
    const uint H = p.H;
    const uint C_h = p.C_h;
    const uint N_qp = p.N_qp;
    const uint N_vp = p.N_vp;
    const uint C_z = p.C_z;

    threadgroup float q_s_tg[64u];
    threadgroup float q_pg_tg[48u]; // N_qp <= 16 * 3
    threadgroup float p_tg[32u];    // 32 key weights per tile
    threadgroup float ri_tg[9u];
    threadgroup float ti_tg[3u];

    const ulong bi = ulong(b) * ulong(N) + i;
    const ulong bih = bi * ulong(H) + h;
    const bool qi_active = !has_mask || (mask[bi] != 0.0f);

    if (!qi_active) {
        for (uint c = lane; c < C_h; c += 32u) out_scalar[bih * C_h + c] = 0.0f;
        for (uint pv = lane; pv < N_vp * 3u; pv += 32u) out_pts_local[bih * N_vp * 3u + pv] = 0.0f;
        if (write_pnorm) {
            for (uint pv = lane; pv < N_vp; pv += 32u) out_pts_norm[bih * N_vp + pv] = 0.0f;
        }
        if (has_z) {
            for (uint cz = lane; cz < C_z; cz += 32u) out_pair[bih * C_z + cz] = 0.0f;
        }
        if (write_lse && lane == 0u) lse[bih] = -INFINITY;
        return;
    }

    // Load R[b, i] and t[b, i], transform q_pts[b, i, h, :] -> global frame.
    if (lane < 9u) ri_tg[lane] = rot[bi * 9u + lane];
    if (lane < 3u) ti_tg[lane] = trans[bi * 3u + lane];
    for (uint c = lane; c < C_h; c += 32u) q_s_tg[c] = q_scalar[bih * C_h + c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pt = lane; pt < N_qp; pt += 32u) {
        ulong off = (bih * N_qp + pt) * 3u;
        float lx = q_pts[off + 0u];
        float ly = q_pts[off + 1u];
        float lz = q_pts[off + 2u];
        q_pg_tg[pt * 3u + 0u] = ri_tg[0] * lx + ri_tg[1] * ly + ri_tg[2] * lz + ti_tg[0];
        q_pg_tg[pt * 3u + 1u] = ri_tg[3] * lx + ri_tg[4] * ly + ri_tg[5] * lz + ti_tg[1];
        q_pg_tg[pt * 3u + 2u] = ri_tg[6] * lx + ri_tg[7] * ly + ri_tg[8] * lz + ti_tg[2];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gamma_h = raw_hw ? afm_softplus(head_weights[h]) : head_weights[h];
    const float pt_coeff = -0.5f * p.s_pt * gamma_h;

    // Register accumulators distributed cleanly across the 32 lanes (zero spilling).
    // C_h <= 64 => 2 elems/lane; N_vp*3 <= 48 => 2 elems/lane; C_z <= 256 => 8 elems/lane.
    float acc_s[2] = {0.0f, 0.0f};
    float acc_p[2] = {0.0f, 0.0f};
    float acc_z[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const ulong b_n_base = ulong(b) * ulong(N);
    const ulong bi_n_base = bi * ulong(N);

    for (uint j0 = 0u; j0 < N; j0 += 32u) {
        uint j = j0 + lane;
        float score = -INFINITY;
        if (j < N) {
            ulong bj = b_n_base + j;
            bool j_active = !has_mask || (mask[bj] != 0.0f);
            if (j_active) {
                ulong bjh = bj * ulong(H) + h;
                float s = 0.0f;
                if (p.s_sc != 0.0f) {
                    float dot = 0.0f;
                    ulong k_off = bjh * C_h;
                    for (uint c = 0u; c < C_h; ++c) {
                        dot += q_s_tg[c] * k_scalar[k_off + c];
                    }
                    s += p.s_sc * dot;
                }
                if (has_bias && p.s_pr != 0.0f) {
                    s += p.s_pr * pair_bias[(bi_n_base + j) * ulong(H) + h];
                }
                if (N_qp > 0u && pt_coeff != 0.0f) {
                    device const float* rj = rot + bj * 9u;
                    device const float* tj = trans + bj * 3u;
                    float dist2 = 0.0f;
                    ulong kp_base = bjh * N_qp * 3u;
                    for (uint pt = 0u; pt < N_qp; ++pt) {
                        float lx = k_pts[kp_base + pt * 3u + 0u];
                        float ly = k_pts[kp_base + pt * 3u + 1u];
                        float lz = k_pts[kp_base + pt * 3u + 2u];
                        float kx = rj[0] * lx + rj[1] * ly + rj[2] * lz + tj[0];
                        float ky = rj[3] * lx + rj[4] * ly + rj[5] * lz + tj[1];
                        float kz = rj[6] * lx + rj[7] * ly + rj[8] * lz + tj[2];
                        float dx = q_pg_tg[pt * 3u + 0u] - kx;
                        float dy = q_pg_tg[pt * 3u + 1u] - ky;
                        float dz = q_pg_tg[pt * 3u + 2u] - kz;
                        dist2 += dx * dx + dy * dy + dz * dz;
                    }
                    s += pt_coeff * dist2;
                }
                score = s;
            }
        }

        // Exact online softmax update across the 32-key tile.
        float m_tile = simd_max(score);
        if (m_tile > -INFINITY) {
            float new_m = max(m_i, m_tile);
            float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - new_m);
            float pw = (score > -INFINITY) ? exp(score - new_m) : 0.0f;
            float tile_sum = simd_sum(pw);
            p_tg[lane] = pw;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            l_i = l_i * alpha + tile_sum;
            m_i = new_m;

            uint k_lim = min(32u, N - j0);
            for (uint t = 0u; t < 2u; ++t) {
                uint c = lane + t * 32u;
                if (c < C_h) {
                    float a_val = acc_s[t] * alpha;
                    for (uint kl = 0u; kl < k_lim; ++kl) {
                        float w = p_tg[kl];
                        if (w != 0.0f) {
                            ulong bjh = (b_n_base + j0 + kl) * ulong(H) + h;
                            a_val += w * v_scalar[bjh * C_h + c];
                        }
                    }
                    acc_s[t] = a_val;
                }
            }
            uint vp3 = N_vp * 3u;
            for (uint t = 0u; t < 2u; ++t) {
                uint idx = lane + t * 32u;
                if (idx < vp3) {
                    uint pt = lf_udiv_inv(idx, 3u, 1.0f / 3.0f);
                    uint coord = idx - pt * 3u;
                    float a_val = acc_p[t] * alpha;
                    for (uint kl = 0u; kl < k_lim; ++kl) {
                        float w = p_tg[kl];
                        if (w != 0.0f) {
                            ulong bj = b_n_base + j0 + kl;
                            ulong bjh = bj * ulong(H) + h;
                            device const float* rj = rot + bj * 9u + coord * 3u;
                            float tj_c = trans[bj * 3u + coord];
                            ulong vp_off = (bjh * N_vp + pt) * 3u;
                            float vg = rj[0] * v_pts[vp_off + 0u]
                                     + rj[1] * v_pts[vp_off + 1u]
                                     + rj[2] * v_pts[vp_off + 2u]
                                     + tj_c;
                            a_val += w * vg;
                        }
                    }
                    acc_p[t] = a_val;
                }
            }
            if (has_z) {
                for (uint t = 0u; t < 8u; ++t) {
                    uint cz = lane + t * 32u;
                    if (cz < C_z) {
                        float a_val = acc_z[t] * alpha;
                        for (uint kl = 0u; kl < k_lim; ++kl) {
                            float w = p_tg[kl];
                            if (w != 0.0f) {
                                a_val += w * z[(bi_n_base + j0 + kl) * ulong(C_z) + cz];
                            }
                        }
                        acc_z[t] = a_val;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint t = 0u; t < 2u; ++t) {
        uint c = lane + t * 32u;
        if (c < C_h) out_scalar[bih * C_h + c] = acc_s[t] * inv_l;
    }
    // Store global weighted points temporarily in q_pg_tg for exact R^T @ (p_g - t)
    uint vp3 = N_vp * 3u;
    for (uint t = 0u; t < 2u; ++t) {
        uint idx = lane + t * 32u;
        if (idx < vp3) q_pg_tg[idx] = acc_p[t] * inv_l;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pt = lane; pt < N_vp; pt += 32u) {
        float lx = 0.0f, ly = 0.0f, lz = 0.0f;
        if (l_i > 0.0f) {
            float dx = q_pg_tg[pt * 3u + 0u] - ti_tg[0];
            float dy = q_pg_tg[pt * 3u + 1u] - ti_tg[1];
            float dz = q_pg_tg[pt * 3u + 2u] - ti_tg[2];
            // R^T @ d
            lx = ri_tg[0] * dx + ri_tg[3] * dy + ri_tg[6] * dz;
            ly = ri_tg[1] * dx + ri_tg[4] * dy + ri_tg[7] * dz;
            lz = ri_tg[2] * dx + ri_tg[5] * dy + ri_tg[8] * dz;
        }
        ulong o_off = (bih * N_vp + pt) * 3u;
        out_pts_local[o_off + 0u] = lx;
        out_pts_local[o_off + 1u] = ly;
        out_pts_local[o_off + 2u] = lz;
        if (write_pnorm) {
            out_pts_norm[bih * N_vp + pt] = (l_i > 0.0f)
                ? sqrt(lx * lx + ly * ly + lz * lz + p.norm_eps)
                : 0.0f;
        }
    }
    if (has_z) {
        for (uint t = 0u; t < 8u; ++t) {
            uint cz = lane + t * 32u;
            if (cz < C_z) out_pair[bih * C_z + cz] = acc_z[t] * inv_l;
        }
    }
    if (write_lse && lane == 0u) {
        lse[bih] = (l_i > 0.0f) ? (m_i + log(l_i)) : -INFINITY;
    }
}
