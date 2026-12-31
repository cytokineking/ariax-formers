// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 3B — Portable MSL 3.1 strict IEEE-FP32 (MTLMathModeSafe) kernels:
//   - Two-pass LayerNorm (affine or no-affine)
//   - AdaLN fused epilogue (LN_no_affine(x) * scale + shift, optional sigmoid)
//   - SwiGLU elementwise activation (silu(gate) * val)
//   - Sigmoid-gated residual add (out = (add_res ? res : 0) + sigmoid(gate) * proj)
//   - Portable AtomWindowAttn (W_q x W_k) & Sliding-Window Attention (SWA)
//   - Strict IEEE-FP32 Horn 4x4 quaternion Jacobi rigid alignment (16 sweeps, det(R)=+1)
//   - Strict IEEE-FP32 ThreeFry4x32-10 + Box-Muller + EDM stochastic/pre/post/Euler/Heun step
//
// 100% self-contained MSL 3.1:
//   - ZERO Metal 4 / MPP headers.
//   - ZERO fast:: math calls (compiled with safe_math=true / MTLMathModeSafe).
//   - ZERO 64-bit integer divisions in hot loops.
//   - All threadgroup allocations <= 17 KiB (strictly <= 28 KiB).

#include <metal_stdlib>

using namespace metal;

constant float kSgLog2e = 1.4426950408889634f;
constant float kSgLn2   = 0.6931471805599453f;
constant float kTwoPi   = 6.2831853071795865f;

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

inline float afm_sg_tg_sum4(threadgroup float* red, float val, uint tid) {
    const float s = simd_sum(val);
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (lane < 4u) ? red[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) red[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float out = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// ---------------------------------------------------------------------------
// 1. Exact two-pass FP32 AdaLN epilogue
//    out[r, c] = (SCALE_SIGMOID ? sigmoid(scale[r, c]) : scale[r, c]) * LN_no_affine(x[r, c]) + shift[r, c]
//    Grid: (min(M, 65535), 1, 1), TG: (128, 1, 1), TG mem: 16 B
// ---------------------------------------------------------------------------
struct alignas(16) AfmAdaLnEpParamsGpu {
    uint32_t M;
    uint32_t C;
    uint32_t flags; // bit0: SCALE_SIGMOID
    float    eps;
};
static_assert(sizeof(AfmAdaLnEpParamsGpu) == 16u, "AfmAdaLnEpParamsGpu must be 16 bytes");

template <typename T>
inline void afm_diff_adaln_epilogue_impl(
    device const T* x,
    device const T* scale,
    device const T* shift,
    device T* out,
    constant AfmAdaLnEpParamsGpu& p,
    uint tid,
    uint tgid,
    uint n_groups,
    threadgroup float* red)
{
    if (p.M == 0u || p.C == 0u) return;
    const bool use_sig = (p.flags & 1u) != 0u;
    const float inv_c = 1.0f / float(p.C);
    const ulong C = ulong(p.C);
    for (uint r = tgid; r < p.M; r += n_groups) {
        const ulong base = ulong(r) * C;
        float sum = 0.0f;
        for (uint c = tid; c < p.C; c += 128u) {
            sum += float(x[base + ulong(c)]);
        }
        const float mean = afm_sg_tg_sum4(red, sum, tid) * inv_c;

        float sq = 0.0f;
        for (uint c = tid; c < p.C; c += 128u) {
            const float d = float(x[base + ulong(c)]) - mean;
            sq += d * d;
        }
        const float var = afm_sg_tg_sum4(red, sq, tid) * inv_c;
        const float inv_std = 1.0f / sqrt(var + p.eps);

        for (uint c = tid; c < p.C; c += 128u) {
            const ulong idx = base + ulong(c);
            const float xn = (float(x[idx]) - mean) * inv_std;
            float sc = float(scale[idx]);
            if (use_sig) sc = afm_sg_sigmoid(sc);
            out[idx] = T(sc * xn + float(shift[idx]));
        }
    }
}

#define DEFINE_AFM_ADALN_EP(SFX, T)                                 \
kernel void afm_diff_adaln_epilogue_sg_##SFX(                       \
    device const T* x [[buffer(0)]],                                \
    device const T* scale [[buffer(1)]],                            \
    device const T* shift [[buffer(2)]],                            \
    device T* out [[buffer(3)]],                                    \
    constant AfmAdaLnEpParamsGpu& p [[buffer(4)]],                  \
    uint tid [[thread_index_in_threadgroup]],                       \
    uint tgid [[threadgroup_position_in_grid]],                     \
    uint n_groups [[threadgroups_per_grid]])                        \
{                                                                   \
    threadgroup float red[4];                                       \
    afm_diff_adaln_epilogue_impl<T>(                                \
        x, scale, shift, out, p, tid, tgid, n_groups, red);         \
}

DEFINE_AFM_ADALN_EP(f32, float)
DEFINE_AFM_ADALN_EP(f16, half)
DEFINE_AFM_ADALN_EP(bf16, bfloat)

// ---------------------------------------------------------------------------
// 2. Fused elementwise SwiGLU & sigmoid-gated residual
// ---------------------------------------------------------------------------
struct alignas(16) AfmDiffElemParamsGpu {
    uint64_t total;
    uint32_t flags; // gated_res: bit0 = ADD_RESIDUAL
    uint32_t pad0;
};
static_assert(sizeof(AfmDiffElemParamsGpu) == 16u, "AfmDiffElemParamsGpu must be 16 bytes");

template <typename T>
inline void afm_diff_swiglu_mul_impl(
    device T* gate_inout,
    device const T* val,
    constant AfmDiffElemParamsGpu& p,
    uint gid,
    uint grid_size)
{
    const ulong stride = ulong(grid_size);
    for (ulong i = ulong(gid); i < p.total; i += stride) {
        gate_inout[i] = T(afm_sg_silu(float(gate_inout[i])) * float(val[i]));
    }
}

template <typename T>
inline void afm_diff_gated_res_impl(
    device const T* res,
    device const T* gate,
    device const T* proj,
    device T* out,
    constant AfmDiffElemParamsGpu& p,
    uint gid,
    uint grid_size)
{
    const bool add_res = (p.flags & 1u) != 0u;
    const ulong stride = ulong(grid_size);
    for (ulong i = ulong(gid); i < p.total; i += stride) {
        const float base = add_res ? float(res[i]) : 0.0f;
        const float g = afm_sg_sigmoid(float(gate[i]));
        out[i] = T(base + g * float(proj[i]));
    }
}

#define DEFINE_AFM_DIFF_ELEM(SFX, T)                                \
kernel void afm_diff_swiglu_mul_sg_##SFX(                           \
    device T* gate_inout [[buffer(0)]],                             \
    device const T* val [[buffer(1)]],                              \
    constant AfmDiffElemParamsGpu& p [[buffer(2)]],                 \
    uint gid [[thread_position_in_grid]],                           \
    uint grid_size [[threads_per_grid]])                            \
{                                                                   \
    afm_diff_swiglu_mul_impl<T>(gate_inout, val, p, gid, grid_size);\
}                                                                   \
kernel void afm_diff_gated_res_sg_##SFX(                            \
    device const T* res [[buffer(0)]],                              \
    device const T* gate [[buffer(1)]],                             \
    device const T* proj [[buffer(2)]],                             \
    device T* out [[buffer(3)]],                                    \
    constant AfmDiffElemParamsGpu& p [[buffer(4)]],                 \
    uint gid [[thread_position_in_grid]],                           \
    uint grid_size [[threads_per_grid]])                            \
{                                                                   \
    afm_diff_gated_res_impl<T>(res, gate, proj, out, p, gid, grid_size); \
}

DEFINE_AFM_DIFF_ELEM(f32, float)
DEFINE_AFM_DIFF_ELEM(f16, half)
DEFINE_AFM_DIFF_ELEM(bf16, bfloat)

// ---------------------------------------------------------------------------
// 3. Portable strict IEEE-FP32 AtomWindowAttn & Sliding-Window Attention (SWA)
//    4 simdgroups (128 threads) = 4 queries per TG; 32 lanes split D <= 128.
//    TG mem: k_tg[16*128]*4 + v_tg[16*128]*4 + k_active_tg[16]*4 = 16,448 B (<= 28 KiB).
// ---------------------------------------------------------------------------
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

constant uint32_t kSgAwFlagSlidingWindow = (1u << 0);
constant uint32_t kSgAwFlagHasBias       = (1u << 1);
constant uint32_t kSgAwFlagBiasBhqk      = (1u << 2);
constant uint32_t kSgAwFlagHasMask       = (1u << 3);
constant uint32_t kSgAwFlagHasGate       = (1u << 4);
constant uint32_t kSgAwFlagWriteLse      = (1u << 5);

template <typename T>
inline void afm_atom_window_attn_sg_impl(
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
    threadgroup float* k_tg,
    threadgroup float* v_tg,
    threadgroup uint* k_active_tg)
{
    constexpr uint BK = 16u;
    const bool is_swa    = (p.flags & kSgAwFlagSlidingWindow) != 0u;
    const bool has_bias  = (p.flags & kSgAwFlagHasBias) != 0u;
    const bool bias_bhqk = (p.flags & kSgAwFlagBiasBhqk) != 0u;
    const bool has_mask  = (p.flags & kSgAwFlagHasMask) != 0u;
    const bool has_gate  = (p.flags & kSgAwFlagHasGate) != 0u;
    const bool write_lse = (p.flags & kSgAwFlagWriteLse) != 0u;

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
        q_base = tgid.x * 4u;
        const uint h = tgid.y;
        const uint b = tgid.z;
        if (q_base >= p.W_q || h >= p.H || b >= p.B) return;
        q_line_base    = ulong(b) * Q_len * hd_stride + ulong(h) * D;
        kv_line_base   = q_line_base;
        mask_line_base = ulong(b) * K_len;
        bias_base = bias_bhqk
            ? ((ulong(b) * H + ulong(h)) * Q_len * K_len)
            : (ulong(b) * Q_len * K_len * H + ulong(h));
        bias_q_stride = bias_bhqk ? K_len : (K_len * H);
        bias_k_stride = bias_bhqk ? 1ul : H;
        lse_line_base = ulong(b) * Q_len * H + ulong(h);
    } else {
        const uint bw = tgid.x;
        q_base = tgid.y * 4u;
        const uint h = tgid.z;
        const ulong total_bw = ulong(p.B) * ulong(p.N_win);
        if (ulong(bw) >= total_bw || q_base >= p.W_q || h >= p.H) return;
        q_line_base    = ulong(bw) * Q_len * hd_stride + ulong(h) * D;
        kv_line_base   = ulong(bw) * K_len * hd_stride + ulong(h) * D;
        mask_line_base = ulong(bw) * K_len;
        bias_base = bias_bhqk
            ? ((ulong(bw) * H + ulong(h)) * Q_len * K_len)
            : (ulong(bw) * Q_len * K_len * H + ulong(h));
        bias_q_stride = bias_bhqk ? K_len : (K_len * H);
        bias_k_stride = bias_bhqk ? 1ul : H;
        lse_line_base = ulong(bw) * Q_len * H + ulong(h);
    }

    const float eff_scale = (p.scale != 0.0f) ? p.scale : (1.0f / sqrt(float(p.D)));
    const float scale_log2e = eff_scale * kSgLog2e;
    const uint q_idx = q_base + sg_id;
    const bool q_valid = (q_idx < p.W_q);

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_valid) {
        const ulong q_row = q_line_base + ulong(q_idx) * hd_stride;
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < 4u; ++u) {
            const uint d = lane + u * 32u;
            if (d < p.D) {
                q_reg[u] = float(q[q_row + ulong(d)]) * scale_log2e;
            }
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const uint q_tile_end = min(p.W_q - 1u, q_base + 3u);
    uint k_lo = 0u;
    uint k_hi = p.W_k;
    if (is_swa) {
        k_lo = (q_base > p.window_radius) ? (q_base - p.window_radius) : 0u;
        const ulong hi64 = min(ulong(p.W_k), ulong(q_tile_end) + ulong(p.window_radius) + 1ul);
        k_hi = uint(hi64);
    }

    for (uint k0 = k_lo; k0 < k_hi; k0 += BK) {
        if (tid < BK) {
            const uint kj = k0 + tid;
            bool active = (kj < k_hi);
            if (active && has_mask) {
                active = (mask_ptr[mask_line_base + ulong(kj)] > 0.0f);
            }
            k_active_tg[tid] = active ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tile_elems = BK * 128u;
        for (uint idx = tid; idx < tile_elems; idx += 128u) {
            const uint kl = idx >> 7u;
            const uint d  = idx & 127u;
            if (k_active_tg[kl] != 0u && d < p.D) {
                const uint kj = k0 + kl;
                const ulong off = kv_line_base + ulong(kj) * hd_stride + ulong(d);
                k_tg[idx] = float(k[off]);
                v_tg[idx] = float(v[off]);
            } else {
                k_tg[idx] = 0.0f;
                v_tg[idx] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_valid) {
            for (uint kl = 0u; kl < BK; ++kl) {
                if (k_active_tg[kl] == 0u) continue;
                const uint kj = k0 + kl;
                if (is_swa) {
                    const uint diff = (q_idx >= kj) ? (q_idx - kj) : (kj - q_idx);
                    if (diff > p.window_radius) continue;
                }
                const uint kv_off = kl * 128u;
                float part = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < 4u; ++u) {
                    const uint d = lane + u * 32u;
                    if (d < p.D) {
                        part += q_reg[u] * k_tg[kv_off + d];
                    }
                }
                float score_l2 = simd_sum(part);
                if (has_bias) {
                    const ulong boff = bias_base + ulong(q_idx) * bias_q_stride + ulong(kj) * bias_k_stride;
                    score_l2 += float(pair_bias[boff]) * kSgLog2e;
                }
                const float m_new = max(m_i, score_l2);
                const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
                const float p_val = exp2(score_l2 - m_new);
                l_i = l_i * alpha + p_val;
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < 4u; ++u) {
                    const uint d = lane + u * 32u;
                    if (d < p.D) {
                        o_acc[u] = o_acc[u] * alpha + p_val * v_tg[kv_off + d];
                    }
                }
                m_i = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        const ulong q_row = q_line_base + ulong(q_idx) * hd_stride;
        if (l_i > 0.0f) {
            const float inv_l = 1.0f / l_i;
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < 4u; ++u) {
                const uint d = lane + u * 32u;
                if (d < p.D) {
                    float val = o_acc[u] * inv_l;
                    if (has_gate) {
                        val *= afm_sg_sigmoid(float(gate[q_row + ulong(d)]));
                    }
                    out[q_row + ulong(d)] = T(val);
                }
            }
        } else {
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < 4u; ++u) {
                const uint d = lane + u * 32u;
                if (d < p.D) {
                    out[q_row + ulong(d)] = T(0.0f);
                }
            }
        }
        if (write_lse && lane == 0u) {
            lse_out[lse_line_base + ulong(q_idx) * H] =
                (l_i > 0.0f) ? (m_i * kSgLn2 + log(l_i)) : -INFINITY;
        }
    }
}

#define DEFINE_AFM_AW_SG(SFX, T)                                   \
kernel void afm_atom_window_attn_sg_##SFX(                         \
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
    threadgroup float k_tg[16u * 128u];                            \
    threadgroup float v_tg[16u * 128u];                            \
    threadgroup uint k_active_tg[16u];                             \
    afm_atom_window_attn_sg_impl<T>(                               \
        q, k, v, pair_bias, mask_ptr, gate, out, lse_out, p,       \
        tid, sg_id, lane, tgid, k_tg, v_tg, k_active_tg);          \
}

DEFINE_AFM_AW_SG(f32, float)
DEFINE_AFM_AW_SG(f16, half)
DEFINE_AFM_AW_SG(bf16, bfloat)

// ---------------------------------------------------------------------------
// 4. Strict IEEE-FP32 Horn 4x4 Quaternion Jacobi Rigid Alignment
//    Column-vector convention: x_aligned = R @ (x_src - mu_src) + mu_dst, det(R) == +1
//    16 cyclic Jacobi sweeps with exact Givens rotations (MTLMathModeSafe).
//    Grid: (B, 1, 1), TG: (256, 1, 1), TG mem: 368 B.
// ---------------------------------------------------------------------------
struct alignas(16) AfmHornAlignParamsGpu {
    uint32_t B;
    uint32_t N;
    uint32_t flags; // bit0: HAS_WEIGHTS, bit1: WRITE_ROT, bit2: WRITE_TRANS
    uint32_t pad0;
};
static_assert(sizeof(AfmHornAlignParamsGpu) == 16u, "AfmHornAlignParamsGpu must be 16 bytes");

inline void afm_horn_rotation_from_s(thread const float* S, thread float* r) {
    // S[3*a + b] = sum_i w_i * (x_src_i[a] - mu_src[a]) * (x_dst_i[b] - mu_dst[b])
    float sc = 0.0f;
    for (int i = 0; i < 9; ++i) {
        const float av = fabs(S[i]);
        if (av > sc) sc = av;
    }
    if (sc <= 0.0f || !isfinite(sc)) {
        r[0] = 1.0f; r[1] = 0.0f; r[2] = 0.0f;
        r[3] = 0.0f; r[4] = 1.0f; r[5] = 0.0f;
        r[6] = 0.0f; r[7] = 0.0f; r[8] = 1.0f;
        return;
    }
    const float inv_sc = 1.0f / sc;
    const float Sxx = S[0] * inv_sc, Sxy = S[1] * inv_sc, Sxz = S[2] * inv_sc;
    const float Syx = S[3] * inv_sc, Syy = S[4] * inv_sc, Syz = S[5] * inv_sc;
    const float Szx = S[6] * inv_sc, Szy = S[7] * inv_sc, Szz = S[8] * inv_sc;

    // Horn Davenport symmetric 4x4 matrix N maximizing q^T N q = tr(R(q) S).
    float m[4][4] = {
        { Sxx + Syy + Szz,  Syz - Szy,        Szx - Sxz,        Sxy - Syx        },
        { Syz - Szy,        Sxx - Syy - Szz,  Sxy + Syx,        Szx + Sxz        },
        { Szx - Sxz,        Sxy + Syx,       -Sxx + Syy - Szz,  Syz + Szy        },
        { Sxy - Syx,        Szx + Sxz,        Syz + Szy,       -Sxx - Syy + Szz  }
    };
    float v[4][4] = {
        { 1.0f, 0.0f, 0.0f, 0.0f },
        { 0.0f, 1.0f, 0.0f, 0.0f },
        { 0.0f, 0.0f, 1.0f, 0.0f },
        { 0.0f, 0.0f, 0.0f, 1.0f }
    };

    // 16 cyclic Jacobi sweeps in strict IEEE-FP32.
    for (int sweep = 0; sweep < 16; ++sweep) {
        for (int p = 0; p < 3; ++p) {
            for (int q = p + 1; q < 4; ++q) {
                const float apq = m[p][q];
                if (fabs(apq) <= 1e-30f) continue;
                const float theta = (m[q][q] - m[p][p]) / (2.0f * apq);
                float t;
                if (fabs(theta) > 1e18f) {
                    t = 0.5f / theta;
                } else {
                    const float sgn = (theta >= 0.0f) ? 1.0f : -1.0f;
                    t = sgn / (fabs(theta) + sqrt(theta * theta + 1.0f));
                }
                const float c = 1.0f / sqrt(t * t + 1.0f);
                const float s = t * c;
                for (int k = 0; k < 4; ++k) {
                    const float akp = m[k][p];
                    const float akq = m[k][q];
                    m[k][p] = c * akp - s * akq;
                    m[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < 4; ++k) {
                    const float apk = m[p][k];
                    const float aqk = m[q][k];
                    m[p][k] = c * apk - s * aqk;
                    m[q][k] = s * apk + c * aqk;
                }
                m[p][q] = 0.0f;
                m[q][p] = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    const float vkp = v[k][p];
                    const float vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }

    int best = 0;
    for (int k = 1; k < 4; ++k) {
        if (m[k][k] > m[best][best]) best = k;
    }
    float q0 = v[0][best], qx = v[1][best], qy = v[2][best], qz = v[3][best];
    const float nq2 = q0 * q0 + qx * qx + qy * qy + qz * qz;
    if (nq2 <= 0.0f || !isfinite(nq2)) {
        r[0] = 1.0f; r[1] = 0.0f; r[2] = 0.0f;
        r[3] = 0.0f; r[4] = 1.0f; r[5] = 0.0f;
        r[6] = 0.0f; r[7] = 0.0f; r[8] = 1.0f;
        return;
    }
    const float inv_nq = 1.0f / sqrt(nq2);
    q0 *= inv_nq; qx *= inv_nq; qy *= inv_nq; qz *= inv_nq;

    r[0] = q0 * q0 + qx * qx - qy * qy - qz * qz;
    r[1] = 2.0f * (qx * qy - q0 * qz);
    r[2] = 2.0f * (qx * qz + q0 * qy);
    r[3] = 2.0f * (qy * qx + q0 * qz);
    r[4] = q0 * q0 - qx * qx + qy * qy - qz * qz;
    r[5] = 2.0f * (qy * qz - q0 * qx);
    r[6] = 2.0f * (qz * qx - q0 * qy);
    r[7] = 2.0f * (qz * qy + q0 * qx);
    r[8] = q0 * q0 - qx * qx - qy * qy + qz * qz;
}

kernel void afm_horn_align_sg_f32(
    device const float* x_src [[buffer(0)]],
    device const float* x_dst [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* x_aligned [[buffer(3)]],
    device float* rot_out [[buffer(4)]],
    device float* trans_out [[buffer(5)]],
    constant AfmHornAlignParamsGpu& p [[buffer(6)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (b >= p.B || p.N == 0u) return;

    const bool has_w       = (p.flags & 1u) != 0u;
    const bool write_rot   = (p.flags & 2u) != 0u;
    const bool write_trans = (p.flags & 4u) != 0u;

    threadgroup float part[9][8];
    threadgroup float cen[7];
    threadgroup float rot[9];
    threadgroup float trn[3];
    threadgroup uint  valid_tg;

    const ulong base3 = ulong(b) * ulong(p.N) * 3ul;
    const ulong basew = ulong(b) * ulong(p.N);
    device const float* src = x_src + base3;
    device const float* dst = x_dst + base3;
    device float* out       = x_aligned + base3;

    // Pass 1: weighted centroids (skipping w <= 0 prevents 0 * NaN on padded points).
    float s[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = tid; i < p.N; i += 256u) {
        const float w = has_w ? max(weights[basew + ulong(i)], 0.0f) : 1.0f;
        if (w <= 0.0f) continue;
        const ulong o = ulong(i) * 3ul;
        s[0] += w * src[o + 0ul]; s[1] += w * src[o + 1ul]; s[2] += w * src[o + 2ul];
        s[3] += w * dst[o + 0ul]; s[4] += w * dst[o + 1ul]; s[5] += w * dst[o + 2ul];
        s[6] += w;
    }
    for (int d = 0; d < 7; ++d) {
        const float v = simd_sum(s[d]);
        if (lane == 0u) part[d][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v[7];
        for (int d = 0; d < 7; ++d) {
            v[d] = simd_sum((lane < 8u) ? part[d][lane] : 0.0f);
        }
        if (lane == 0u) {
            const float w_sum = v[6];
            cen[6] = w_sum;
            if (w_sum > 1e-12f && isfinite(w_sum)) {
                const float inv_w = 1.0f / w_sum;
                cen[0] = v[0] * inv_w; cen[1] = v[1] * inv_w; cen[2] = v[2] * inv_w;
                cen[3] = v[3] * inv_w; cen[4] = v[4] * inv_w; cen[5] = v[5] * inv_w;
                valid_tg = 1u;
            } else {
                for (int k = 0; k < 6; ++k) cen[k] = 0.0f;
                valid_tg = 0u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_tg == 0u) {
        if (tid == 0u) {
            if (write_rot) {
                device float* rp = rot_out + ulong(b) * 9ul;
                rp[0] = 1.0f; rp[1] = 0.0f; rp[2] = 0.0f;
                rp[3] = 0.0f; rp[4] = 1.0f; rp[5] = 0.0f;
                rp[6] = 0.0f; rp[7] = 0.0f; rp[8] = 1.0f;
            }
            if (write_trans) {
                device float* tp = trans_out + ulong(b) * 3ul;
                tp[0] = 0.0f; tp[1] = 0.0f; tp[2] = 0.0f;
            }
        }
        for (uint i = tid; i < p.N; i += 256u) {
            const ulong o = ulong(i) * 3ul;
            out[o + 0ul] = src[o + 0ul];
            out[o + 1ul] = src[o + 1ul];
            out[o + 2ul] = src[o + 2ul];
        }
        return;
    }

    const float ms0 = cen[0], ms1 = cen[1], ms2 = cen[2];
    const float md0 = cen[3], md1 = cen[4], md2 = cen[5];

    // Pass 2: weighted 3x3 cross-covariance S[a, b] = sum w * p_a * q_b.
    for (int d = 0; d < 9; ++d) s[d] = 0.0f;
    for (uint i = tid; i < p.N; i += 256u) {
        const float w = has_w ? max(weights[basew + ulong(i)], 0.0f) : 1.0f;
        if (w <= 0.0f) continue;
        const ulong o = ulong(i) * 3ul;
        const float p0 = w * (src[o + 0ul] - ms0);
        const float p1 = w * (src[o + 1ul] - ms1);
        const float p2 = w * (src[o + 2ul] - ms2);
        const float q0 = dst[o + 0ul] - md0;
        const float q1 = dst[o + 1ul] - md1;
        const float q2 = dst[o + 2ul] - md2;
        s[0] += p0 * q0; s[1] += p0 * q1; s[2] += p0 * q2;
        s[3] += p1 * q0; s[4] += p1 * q1; s[5] += p1 * q2;
        s[6] += p2 * q0; s[7] += p2 * q1; s[8] += p2 * q2;
    }
    for (int d = 0; d < 9; ++d) {
        const float v = simd_sum(s[d]);
        if (lane == 0u) part[d][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float S[9];
        for (int d = 0; d < 9; ++d) {
            S[d] = simd_sum((lane < 8u) ? part[d][lane] : 0.0f);
        }
        if (lane == 0u) {
            float r[9];
            afm_horn_rotation_from_s(S, r);
            for (int d = 0; d < 9; ++d) rot[d] = r[d];
            trn[0] = md0 - (r[0] * ms0 + r[1] * ms1 + r[2] * ms2);
            trn[1] = md1 - (r[3] * ms0 + r[4] * ms1 + r[5] * ms2);
            trn[2] = md2 - (r[6] * ms0 + r[7] * ms1 + r[8] * ms2);
            if (write_rot) {
                device float* rp = rot_out + ulong(b) * 9ul;
                for (int d = 0; d < 9; ++d) rp[d] = r[d];
            }
            if (write_trans) {
                device float* tp = trans_out + ulong(b) * 3ul;
                tp[0] = trn[0]; tp[1] = trn[1]; tp[2] = trn[2];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float r[9];
    for (int d = 0; d < 9; ++d) r[d] = rot[d];

    // Pass 3: centered rigid transform x_aligned = R @ (x_src - mu_src) + mu_dst.
    for (uint i = tid; i < p.N; i += 256u) {
        const ulong o = ulong(i) * 3ul;
        const float d0 = src[o + 0ul] - ms0;
        const float d1 = src[o + 1ul] - ms1;
        const float d2 = src[o + 2ul] - ms2;
        out[o + 0ul] = r[0] * d0 + r[1] * d1 + r[2] * d2 + md0;
        out[o + 1ul] = r[3] * d0 + r[4] * d1 + r[5] * d2 + md1;
        out[o + 2ul] = r[6] * d0 + r[7] * d1 + r[8] * d2 + md2;
    }
}

// ---------------------------------------------------------------------------
// 5. Strict IEEE-FP32 ThreeFry4x32-10 + Box-Muller + EDM Sampling Step
//    Zero host sync across 200-step diffusion sampling.
// ---------------------------------------------------------------------------
struct alignas(16) AfmEdmStepParamsGpu {
    uint32_t n_elems;
    uint32_t flags;        // AFM_METAL_EDM_FLAG_*
    uint32_t extra_flags;  // bit0: HAS_NOISE_BUF, bit1: WRITE_X_HAT
    uint32_t step_idx;
    uint32_t seed_k0;
    uint32_t seed_k1;
    uint32_t rng_stream;
    uint32_t pad0;
    float    t;
    float    t_next;
    float    gamma0;
    float    gamma_min;
    float    noise_scale;
    float    step_scale;
    float    sigma_data;
    float    pad1;
};
static_assert(sizeof(AfmEdmStepParamsGpu) == 64u, "AfmEdmStepParamsGpu must be 64 bytes");

constant uint32_t kEdmFlagHasSchedBuf = (1u << 0);
constant uint32_t kEdmFlagUseThreefry = (1u << 1);
constant uint32_t kEdmFlagDoPreScale  = (1u << 2);
constant uint32_t kEdmFlagDoPostScale = (1u << 3);
constant uint32_t kEdmFlagDoEulerStep = (1u << 4);
constant uint32_t kEdmFlagHeunCorrect = (1u << 5);
constant uint32_t kEdmFlagGammaOnNext = (1u << 6);
constant uint32_t kEdmFlagWriteTHat   = (1u << 7);

constant uint32_t kEdmExtraHasNoiseBuf = (1u << 0);
constant uint32_t kEdmExtraWriteXHat   = (1u << 1);

inline uint32_t afm_rotl32(uint32_t x, uint32_t n) {
    return (x << n) | (x >> (32u - n));
}

inline void afm_tf_mix(thread uint32_t& a, thread uint32_t& b, uint32_t rot) {
    a += b;
    b = afm_rotl32(b, rot) ^ a;
}

// Exact ThreeFry4x32-10 (Salmon et al. SC'11 rotations, parity 0x1BD11BDAu).
// Key injections at s=0 (before r0), s=1 (after r3), s=2 (after r7), s=3 (after r9).
inline uint4 afm_threefry4x32_10(uint4 key, uint4 ctr) {
    const uint32_t ks[5] = {
        key.x, key.y, key.z, key.w,
        key.x ^ key.y ^ key.z ^ key.w ^ 0x1BD11BDAu
    };
    uint32_t x0 = ctr.x + ks[0];
    uint32_t x1 = ctr.y + ks[1];
    uint32_t x2 = ctr.z + ks[2];
    uint32_t x3 = ctr.w + ks[3];

    // r0..r3
    afm_tf_mix(x0, x1, 10u); afm_tf_mix(x2, x3, 26u);
    afm_tf_mix(x0, x3, 11u); afm_tf_mix(x2, x1, 21u);
    afm_tf_mix(x0, x1, 13u); afm_tf_mix(x2, x3, 27u);
    afm_tf_mix(x0, x3, 23u); afm_tf_mix(x2, x1,  5u);
    x0 += ks[1]; x1 += ks[2]; x2 += ks[3]; x3 += ks[4] + 1u;

    // r4..r7
    afm_tf_mix(x0, x1,  6u); afm_tf_mix(x2, x3, 20u);
    afm_tf_mix(x0, x3, 17u); afm_tf_mix(x2, x1, 11u);
    afm_tf_mix(x0, x1, 25u); afm_tf_mix(x2, x3, 10u);
    afm_tf_mix(x0, x3, 18u); afm_tf_mix(x2, x1, 20u);
    x0 += ks[2]; x1 += ks[3]; x2 += ks[4]; x3 += ks[0] + 2u;

    // r8..r9 + final whitening injection (s=3)
    afm_tf_mix(x0, x1, 10u); afm_tf_mix(x2, x3, 26u);
    afm_tf_mix(x0, x3, 11u); afm_tf_mix(x2, x1, 21u);
    x0 += ks[3]; x1 += ks[4]; x2 += ks[0]; x3 += ks[1] + 3u;

    return uint4(x0, x1, x2, x3);
}

inline float2 afm_box_muller_pair(uint32_t r0, uint32_t r1) {
    constexpr float kInv24 = 1.0f / 16777216.0f;
    const float u1 = (float(r0 >> 8u) + 0.5f) * kInv24;
    const float u2 = (float(r1 >> 8u) + 0.5f) * kInv24;
    const float rad = sqrt(-2.0f * log(u1));
    const float ang = kTwoPi * u2;
    return float2(rad * cos(ang), rad * sin(ang));
}

kernel void afm_edm_step_sg_f32(
    device const float* x [[buffer(0)]],
    device const float* x_denoised [[buffer(1)]],
    device const float* x_euler [[buffer(2)]],
    device const float* x_denoised_next [[buffer(3)]],
    device const float* noise [[buffer(4)]],
    device const float* sigma_sched [[buffer(5)]],
    device const int32_t* step_idx_buf [[buffer(6)]],
    device float* x_hat_out [[buffer(7)]],
    device float* x_out [[buffer(8)]],
    device float* t_hat_out [[buffer(9)]],
    constant AfmEdmStepParamsGpu& p [[buffer(10)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]])
{
    const uint32_t fl = p.flags;
    const bool has_sched   = (fl & kEdmFlagHasSchedBuf) != 0u;
    const bool use_tf      = (fl & kEdmFlagUseThreefry) != 0u;
    const bool do_pre      = (fl & kEdmFlagDoPreScale) != 0u;
    const bool do_post     = (fl & kEdmFlagDoPostScale) != 0u;
    const bool do_euler    = (fl & kEdmFlagDoEulerStep) != 0u;
    const bool do_heun     = (fl & kEdmFlagHeunCorrect) != 0u;
    const bool gamma_next  = (fl & kEdmFlagGammaOnNext) != 0u;
    const bool write_t_hat = (fl & kEdmFlagWriteTHat) != 0u;
    const bool has_noise   = (p.extra_flags & kEdmExtraHasNoiseBuf) != 0u;
    const bool write_x_hat = (p.extra_flags & kEdmExtraWriteXHat) != 0u;

    const uint32_t eff_step = has_sched ? uint32_t(step_idx_buf[0]) : p.step_idx;
    const float t      = has_sched ? sigma_sched[eff_step]      : p.t;
    const float t_next = has_sched ? sigma_sched[eff_step + 1u] : p.t_next;
    const float g_ref  = gamma_next ? t_next : t;
    const float gamma  = (g_ref > p.gamma_min) ? p.gamma0 : 0.0f;
    const float t_hat  = t * (1.0f + gamma);
    const float noise_std = sqrt(max(t_hat * t_hat - t * t, 0.0f));

    const bool has_sd  = (p.sigma_data > 0.0f);
    const float sd2    = p.sigma_data * p.sigma_data;
    const float denom2 = t_hat * t_hat + sd2;
    const float denom  = has_sd ? sqrt(denom2) : 1.0f;
    const float c_in   = has_sd ? (1.0f / denom) : 1.0f;
    const float c_skip = has_sd ? (sd2 / denom2) : 0.0f;
    const float c_out  = has_sd ? ((t_hat * p.sigma_data) / denom) : 1.0f;
    const float inv_t_hat  = (t_hat > 0.0f)  ? (1.0f / t_hat)  : 0.0f;
    const float inv_t_next = (t_next > 0.0f) ? (1.0f / t_next) : 0.0f;
    const float dt = t_next - t_hat;

    if (write_t_hat && gid == 0u) {
        t_hat_out[0] = t_hat;
    }

    const uint32_t n_pairs = (p.n_elems + 1u) >> 1u;
    const uint4 key = uint4(p.seed_k0, p.seed_k1, eff_step, p.rng_stream);
    const float eff_ns = (use_tf || has_noise) ? (p.noise_scale * noise_std) : 0.0f;

    for (uint32_t pair_idx = gid; pair_idx < n_pairs; pair_idx += grid_size) {
        const uint32_t i0 = pair_idx << 1u;
        const uint32_t i1 = i0 + 1u;

        float2 eps = float2(0.0f, 0.0f);
        if (use_tf) {
            const uint4 rv = afm_threefry4x32_10(key, uint4(pair_idx, eff_step, p.rng_stream, 0u));
            eps = afm_box_muller_pair(rv.x, rv.y);
        } else if (has_noise) {
            eps.x = noise[i0];
            if (i1 < p.n_elems) eps.y = noise[i1];
        }

        _Pragma("clang loop unroll(full)")
        for (uint32_t lane_i = 0u; lane_i < 2u; ++lane_i) {
            const uint32_t idx = (lane_i == 0u) ? i0 : i1;
            if (idx >= p.n_elems) continue;
            const float ev = (lane_i == 0u) ? eps.x : eps.y;
            const float x_hat = x[idx] + eff_ns * ev;
            if (write_x_hat) {
                x_hat_out[idx] = x_hat;
            }
            if (do_euler) {
                float xd = x_denoised[idx];
                if (do_post) {
                    xd = c_skip * x_hat + c_out * xd;
                }
                const float d_cur = (x_hat - xd) * inv_t_hat;
                if (do_heun) {
                    const float d_next = (t_next > 0.0f)
                        ? ((x_euler[idx] - x_denoised_next[idx]) * inv_t_next)
                        : d_cur;
                    x_out[idx] = x_hat + p.step_scale * dt * 0.5f * (d_cur + d_next);
                } else {
                    x_out[idx] = x_hat + p.step_scale * dt * d_cur;
                }
            } else if (do_post) {
                x_out[idx] = c_skip * x_hat + c_out * x_denoised[idx];
            } else if (do_pre) {
                x_out[idx] = c_in * x_hat;
            } else {
                x_out[idx] = x_hat;
            }
        }
    }
}
