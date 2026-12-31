// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 4B — Portable MSL 3.1 strict IEEE-FP32 (MTLMathModeSafe) kernels:
//   - Pre-transform q/k/v local 3D points into global frame coordinates
//   - Tiled online-softmax Flash-IPA v2 forward (FP32 and BF16_IO scalar/pair)
//   - Bitwise-deterministic Flash-IPA v2 backward (ZERO floating-point atomics):
//       * bwd_q_v2: per-(b, h, i) d_q_scalar, d_q_g, d_O_g, d_pair_bias,
//                   delta_row, dhw_row, d_rot_out_part
//       * bwd_kv_v2: per-(b, h, j) deterministic loop over i for d_k/v_scalar,
//                    d_k/v_g
//       * bwd_dz_v2: per-(b, i, j) deterministic loop over h for d_z
//       * bwd_frame_finalize: deterministic per-(b, i) d_rot, d_trans,
//                             d_q_pts, d_k_pts, d_v_pts
//       * bwd_reduce_dhw: deterministic per-h reduction over (b, i)
//   - StructureModule helpers: init identity frames, concat IPA output,
//                              strict IEEE-FP32 quaternion BackboneUpdate
//
// Strict invariants:
//   - Pure MSL 3.1 (#include <metal_stdlib> only).
//   - Zero approximate math intrinsics or reduced-precision matrix ops.
//   - Zero floating-point atomics.
//   - All threadgroup allocations <= 4,096 B (well under 28 KiB).
//   - Masked keys/queries are skipped BEFORE reading k/v/q/pb/z (zero 0*NaN).

#include <metal_stdlib>

using namespace metal;
#pragma clang fp contract(off)

using bf16 = bfloat;

// ---------------------------------------------------------------------------
// Shared GPU parameter structs (byte-exact with afm_metal_ipa_sm.mm)
// ---------------------------------------------------------------------------
struct alignas(16) AfmIpaV2ParamsGpu {
    uint32_t B;
    uint32_t N;
    uint32_t H;
    uint32_t C_h;
    uint32_t N_qp;
    uint32_t N_vp;
    uint32_t C_z;
    uint32_t flags;       // AFM_METAL_IPA_V2_FLAG_*
    uint32_t out_flags;   // kernel-specific read/write bitmask
    uint32_t in_flags;    // kernel-specific presence bitmask
    uint32_t pad0;
    uint32_t pad1;
    float    s_sc;
    float    s_pt;
    float    s_pr;
    float    eps;
};
static_assert(sizeof(AfmIpaV2ParamsGpu) == 64u, "AfmIpaV2ParamsGpu must be 64 bytes");

struct alignas(16) AfmSmHelperParamsGpu {
    uint32_t B;
    uint32_t N;
    uint32_t H;
    uint32_t C_h;
    uint32_t N_vp;
    uint32_t C_z;
    uint32_t flags;       // bit0: HAS_MASK, bit1: WRITE_TRAJ
    uint32_t pad0;
};
static_assert(sizeof(AfmSmHelperParamsGpu) == 32u, "AfmSmHelperParamsGpu must be 32 bytes");

struct alignas(16) AfmZeroParamsGpu {
    uint64_t count;
    uint64_t pad0;
};
static_assert(sizeof(AfmZeroParamsGpu) == 16u, "AfmZeroParamsGpu must be 16 bytes");

// cfg flags (bits match afm_metal_ipa_sm_v1.h)
constant uint32_t kIpaHasPairBias = (1u << 0);
constant uint32_t kIpaHasPairVal  = (1u << 1);
constant uint32_t kIpaHasMask     = (1u << 2);
constant uint32_t kIpaRawHeadW    = (1u << 3);

// fwd out_flags
constant uint32_t kFwdWriteOutS   = (1u << 0);
constant uint32_t kFwdWriteOutPL  = (1u << 1);
constant uint32_t kFwdWriteOutPN  = (1u << 2);
constant uint32_t kFwdWriteOutP   = (1u << 3);
constant uint32_t kFwdWriteLse    = (1u << 4);

// bwd in_flags
constant uint32_t kBwdHasDOS      = (1u << 0);
constant uint32_t kBwdHasDOPL     = (1u << 1);
constant uint32_t kBwdHasDOPN     = (1u << 2);
constant uint32_t kBwdHasDOP      = (1u << 3);
constant uint32_t kBwdHasOPN      = (1u << 4);

// bwd out_flags
constant uint32_t kBwdWriteDQS    = (1u << 0);
constant uint32_t kBwdWriteDQG    = (1u << 1);
constant uint32_t kBwdWriteDPB    = (1u << 2);
constant uint32_t kBwdWriteDHW    = (1u << 3);
constant uint32_t kBwdWriteDRotO  = (1u << 4);
constant uint32_t kBwdWriteDKS    = (1u << 5);
constant uint32_t kBwdWriteDVS    = (1u << 6);
constant uint32_t kBwdWriteDKG    = (1u << 7);
constant uint32_t kBwdWriteDVG    = (1u << 8);
constant uint32_t kBwdWriteDQPts  = (1u << 9);
constant uint32_t kBwdWriteDKPts  = (1u << 10);
constant uint32_t kBwdWriteDVPts  = (1u << 11);
constant uint32_t kBwdWriteDRot   = (1u << 12);
constant uint32_t kBwdWriteDTrans = (1u << 13);

// ---------------------------------------------------------------------------
// Strict IEEE-FP32 scalar helpers
// ---------------------------------------------------------------------------
inline float ipa_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

inline float ipa_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

inline float ipa_head_gamma(const device float* head_weights, uint h, uint flags) {
    const float raw = head_weights[h];
    return ((flags & kIpaRawHeadW) != 0u) ? ipa_softplus(raw) : raw;
}

template <typename ScalarT>
inline float ipa_ld(const device ScalarT* p, ulong idx) {
    return float(p[idx]);
}

template <typename ScalarT>
inline void ipa_st(device ScalarT* p, ulong idx, float v) {
    p[idx] = ScalarT(v);
}

inline bool ipa_res_active(const device float* mask, uint b, uint idx, uint N, uint flags) {
    if ((flags & kIpaHasMask) == 0u) return true;
    return mask[ulong(b) * ulong(N) + ulong(idx)] > 0.0f;
}

// ---------------------------------------------------------------------------
// Zero-fill helpers
// ---------------------------------------------------------------------------
kernel void afm_ipa_zero_f32(
    device float* dst [[buffer(0)]],
    constant AfmZeroParamsGpu& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]])
{
    const ulong stride = ulong(grid_size);
    for (ulong i = ulong(gid); i < p.count; i += stride) {
        dst[i] = 0.0f;
    }
}

kernel void afm_ipa_zero_bf16(
    device bf16* dst [[buffer(0)]],
    constant AfmZeroParamsGpu& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]])
{
    const ulong stride = ulong(grid_size);
    for (ulong i = ulong(gid); i < p.count; i += stride) {
        dst[i] = bf16(0.0f);
    }
}

// ---------------------------------------------------------------------------
// 1. Pre-transform local points into global coordinates (strict IEEE-FP32)
//    x_g[b, n, h, p] = R[b, n] @ x_pts[b, n, h, p] + t[b, n]
//    Masked residues write exact 0.0f without reading pts/rot/trans.
//    Grid: (N, H, B), TG: (32, 1, 1), TG mem: 0 B.
// ---------------------------------------------------------------------------
kernel void afm_ipa_pts_to_global_f32(
    const device float* q_pts [[buffer(0)]],
    const device float* k_pts [[buffer(1)]],
    const device float* v_pts [[buffer(2)]],
    const device float* rot [[buffer(3)]],
    const device float* trans [[buffer(4)]],
    const device float* mask [[buffer(5)]],
    device float* q_g [[buffer(6)]],
    device float* k_g [[buffer(7)]],
    device float* v_g [[buffer(8)]],
    constant AfmIpaV2ParamsGpu& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || n >= p.N || h >= p.H) return;

    const bool active = ipa_res_active(mask, b, n, p.N, p.flags);
    const ulong bn = ulong(b) * ulong(p.N) + ulong(n);
    const ulong bnh = bn * ulong(p.H) + ulong(h);

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    float r3 = 0.0f, r4 = 0.0f, r5 = 0.0f;
    float r6 = 0.0f, r7 = 0.0f, r8 = 0.0f;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
    if (active && (p.N_qp > 0u || p.N_vp > 0u)) {
        const ulong r_off = bn * 9ul;
        const ulong t_off = bn * 3ul;
        r0 = rot[r_off + 0ul]; r1 = rot[r_off + 1ul]; r2 = rot[r_off + 2ul];
        r3 = rot[r_off + 3ul]; r4 = rot[r_off + 4ul]; r5 = rot[r_off + 5ul];
        r6 = rot[r_off + 6ul]; r7 = rot[r_off + 7ul]; r8 = rot[r_off + 8ul];
        t0 = trans[t_off + 0ul]; t1 = trans[t_off + 1ul]; t2 = trans[t_off + 2ul];
    }

    if (p.N_qp > 0u) {
        const ulong base_qp = bnh * ulong(p.N_qp) * 3ul;
        for (uint pt = lane; pt < p.N_qp; pt += 32u) {
            const ulong o = base_qp + ulong(pt) * 3ul;
            if (active) {
                const float qx = q_pts[o + 0ul], qy = q_pts[o + 1ul], qz = q_pts[o + 2ul];
                q_g[o + 0ul] = (r0 * qx + r1 * qy + r2 * qz) + t0;
                q_g[o + 1ul] = (r3 * qx + r4 * qy + r5 * qz) + t1;
                q_g[o + 2ul] = (r6 * qx + r7 * qy + r8 * qz) + t2;

                const float kx = k_pts[o + 0ul], ky = k_pts[o + 1ul], kz = k_pts[o + 2ul];
                k_g[o + 0ul] = (r0 * kx + r1 * ky + r2 * kz) + t0;
                k_g[o + 1ul] = (r3 * kx + r4 * ky + r5 * kz) + t1;
                k_g[o + 2ul] = (r6 * kx + r7 * ky + r8 * kz) + t2;
            } else {
                q_g[o + 0ul] = 0.0f; q_g[o + 1ul] = 0.0f; q_g[o + 2ul] = 0.0f;
                k_g[o + 0ul] = 0.0f; k_g[o + 1ul] = 0.0f; k_g[o + 2ul] = 0.0f;
            }
        }
    }

    if (p.N_vp > 0u) {
        const ulong base_vp = bnh * ulong(p.N_vp) * 3ul;
        for (uint pt = lane; pt < p.N_vp; pt += 32u) {
            const ulong o = base_vp + ulong(pt) * 3ul;
            if (active) {
                const float vx = v_pts[o + 0ul], vy = v_pts[o + 1ul], vz = v_pts[o + 2ul];
                v_g[o + 0ul] = (r0 * vx + r1 * vy + r2 * vz) + t0;
                v_g[o + 1ul] = (r3 * vx + r4 * vy + r5 * vz) + t1;
                v_g[o + 2ul] = (r6 * vx + r7 * vy + r8 * vz) + t2;
            } else {
                v_g[o + 0ul] = 0.0f; v_g[o + 1ul] = 0.0f; v_g[o + 2ul] = 0.0f;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Strict IEEE-FP32 Tiled Online-Softmax Flash-IPA v2 Forward
//    Grid: (N, H, B), TG: (32, 1, 1) — 1 simdgroup per (b, h, i).
//    TG memory: 2,224 B (<= 28 KiB). Zero [B, H, N, N] HBM allocation.
// ---------------------------------------------------------------------------
template <typename ScalarT>
inline void afm_ipa_fwd_v2_impl(
    const device ScalarT* q_scalar,
    const device ScalarT* k_scalar,
    const device ScalarT* v_scalar,
    const device float* q_g,
    const device float* k_g,
    const device float* v_g,
    const device float* rot,
    const device float* trans,
    const device float* head_weights,
    const device ScalarT* pair_bias,
    const device ScalarT* z,
    const device float* mask,
    device ScalarT* out_scalar,
    device float* out_pts_local,
    device float* out_pts_norm,
    device ScalarT* out_pair,
    device float* lse,
    constant AfmIpaV2ParamsGpu& p,
    uint3 tgid,
    uint lane,
    threadgroup float* q_s_tg,
    threadgroup float* q_g_tg,
    threadgroup float* o_s_tg,
    threadgroup float* o_g_tg,
    threadgroup float* o_z_tg,
    threadgroup float* p_tg,
    threadgroup float* rot_tg,
    threadgroup float* tr_tg)
{
    const uint i = tgid.x;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || i >= p.N || h >= p.H) return;

    const uint N = p.N;
    const uint H = p.H;
    const uint C_h = p.C_h;
    const uint N_qp = p.N_qp;
    const uint N_vp = p.N_vp;
    const uint qp3 = N_qp * 3u;
    const uint vp3 = N_vp * 3u;
    const uint C_z = p.C_z;
    const bool has_pb = (p.flags & kIpaHasPairBias) != 0u;
    const bool has_z  = (p.flags & kIpaHasPairVal) != 0u;
    const bool w_os   = (p.out_flags & kFwdWriteOutS) != 0u;
    const bool w_opl  = (p.out_flags & kFwdWriteOutPL) != 0u;
    const bool w_opn  = (p.out_flags & kFwdWriteOutPN) != 0u;
    const bool w_op   = (p.out_flags & kFwdWriteOutP) != 0u;
    const bool w_lse  = (p.out_flags & kFwdWriteLse) != 0u;

    const ulong bn_i = ulong(b) * ulong(N) + ulong(i);
    const ulong bnh_i = bn_i * ulong(H) + ulong(h);
    const ulong s_stride = ulong(H) * ulong(C_h);
    const ulong qp_stride = ulong(H) * ulong(qp3);
    const ulong vp_stride = ulong(H) * ulong(vp3);
    const ulong qi_s = bnh_i * ulong(C_h);
    const ulong qi_qp = bnh_i * ulong(qp3);
    const ulong qi_vp = bnh_i * ulong(vp3);
    const ulong qi_pn = bnh_i * ulong(N_vp);
    const ulong qi_oz = bnh_i * ulong(C_z);
    const ulong lse_idx = (ulong(b) * ulong(H) + ulong(h)) * ulong(N) + ulong(i);

    const bool q_active = ipa_res_active(mask, b, i, N, p.flags);
    if (!q_active) {
        if (w_os) {
            for (uint c = lane; c < C_h; c += 32u) ipa_st(out_scalar, qi_s + ulong(c), 0.0f);
        }
        if (w_opl) {
            for (uint c = lane; c < vp3; c += 32u) out_pts_local[qi_vp + ulong(c)] = 0.0f;
        }
        if (w_opn) {
            for (uint pt = lane; pt < N_vp; pt += 32u) out_pts_norm[qi_pn + ulong(pt)] = 0.0f;
        }
        if (w_op && has_z) {
            for (uint c = lane; c < C_z; c += 32u) ipa_st(out_pair, qi_oz + ulong(c), 0.0f);
        }
        if (w_lse && lane == 0u) lse[lse_idx] = -INFINITY;
        return;
    }

    const float s_sc = p.s_sc;
    const float s_pt_g = (N_qp > 0u && p.s_pt != 0.0f)
        ? (-0.5f * p.s_pt * ipa_head_gamma(head_weights, h, p.flags))
        : 0.0f;
    const float s_pr = has_pb ? p.s_pr : 0.0f;
    const bool use_pts = (N_qp > 0u && s_pt_g != 0.0f);

    for (uint c = lane; c < C_h; c += 32u) {
        q_s_tg[c] = ipa_ld(q_scalar, qi_s + ulong(c));
        o_s_tg[c] = 0.0f;
    }
    for (uint c = lane; c < qp3; c += 32u) {
        q_g_tg[c] = q_g[qi_qp + ulong(c)];
    }
    for (uint c = lane; c < vp3; c += 32u) {
        o_g_tg[c] = 0.0f;
    }
    if (has_z && w_op) {
        for (uint c = lane; c < C_z; c += 32u) o_z_tg[c] = 0.0f;
    }
    if (N_vp > 0u) {
        if (lane < 9u) rot_tg[lane] = rot[bn_i * 9ul + ulong(lane)];
        if (lane < 3u) tr_tg[lane] = trans[bn_i * 3ul + ulong(lane)];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const ulong ks_b = ulong(b) * ulong(N) * s_stride + ulong(h) * ulong(C_h);
    const ulong kg_b = ulong(b) * ulong(N) * qp_stride + ulong(h) * ulong(qp3);
    const ulong vg_b = ulong(b) * ulong(N) * vp_stride + ulong(h) * ulong(vp3);
    const ulong row_ij = bn_i * ulong(N);

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint j0 = 0u; j0 < N; j0 += 32u) {
        const uint tile_len = min(32u, N - j0);
        const uint j = j0 + lane;
        float logit = -INFINITY;
        if (lane < tile_len && ipa_res_active(mask, b, j, N, p.flags)) {
            float ds = 0.0f;
            const ulong kj_s = ks_b + ulong(j) * s_stride;
            for (uint c = 0u; c < C_h; ++c) {
                ds += q_s_tg[c] * ipa_ld(k_scalar, kj_s + ulong(c));
            }
            float lv = s_sc * ds;
            if (has_pb && s_pr != 0.0f) {
                lv += s_pr * ipa_ld(pair_bias, (row_ij + ulong(j)) * ulong(H) + ulong(h));
            }
            if (use_pts) {
                float dist2 = 0.0f;
                const ulong kj_g = kg_b + ulong(j) * qp_stride;
                for (uint c = 0u; c < qp3; ++c) {
                    const float d = q_g_tg[c] - k_g[kj_g + ulong(c)];
                    dist2 += d * d;
                }
                lv += s_pt_g * dist2;
            }
            if (isfinite(lv)) logit = lv;
        }

        const float m_tile = simd_max(logit);
        if (m_tile == -INFINITY) continue;

        const float m_new = max(m_i, m_tile);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        const float e = (logit > -INFINITY) ? exp(logit - m_new) : 0.0f;
        l_i = l_i * alpha + simd_sum(e);
        m_i = m_new;
        p_tg[lane] = e;

        if (w_os) {
            for (uint c = lane; c < C_h; c += 32u) o_s_tg[c] *= alpha;
        }
        if (N_vp > 0u && (w_opl || w_opn)) {
            for (uint c = lane; c < vp3; c += 32u) o_g_tg[c] *= alpha;
        }
        if (has_z && w_op) {
            for (uint c = lane; c < C_z; c += 32u) o_z_tg[c] *= alpha;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < tile_len; ++k) {
            const float pk = p_tg[k];
            if (pk == 0.0f) continue;
            const uint jk = j0 + k;
            if (w_os) {
                const ulong vj_s = ks_b + ulong(jk) * s_stride;
                for (uint c = lane; c < C_h; c += 32u) {
                    o_s_tg[c] += pk * ipa_ld(v_scalar, vj_s + ulong(c));
                }
            }
            if (N_vp > 0u && (w_opl || w_opn)) {
                const ulong vj_g = vg_b + ulong(jk) * vp_stride;
                for (uint c = lane; c < vp3; c += 32u) {
                    o_g_tg[c] += pk * v_g[vj_g + ulong(c)];
                }
            }
            if (has_z && w_op) {
                const ulong z_off = (row_ij + ulong(jk)) * ulong(C_z);
                for (uint c = lane; c < C_z; c += 32u) {
                    o_z_tg[c] += pk * ipa_ld(z, z_off + ulong(c));
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!(l_i > 0.0f) || m_i == -INFINITY) {
        if (w_os) {
            for (uint c = lane; c < C_h; c += 32u) ipa_st(out_scalar, qi_s + ulong(c), 0.0f);
        }
        if (w_opl) {
            for (uint c = lane; c < vp3; c += 32u) out_pts_local[qi_vp + ulong(c)] = 0.0f;
        }
        if (w_opn) {
            for (uint pt = lane; pt < N_vp; pt += 32u) out_pts_norm[qi_pn + ulong(pt)] = 0.0f;
        }
        if (w_op && has_z) {
            for (uint c = lane; c < C_z; c += 32u) ipa_st(out_pair, qi_oz + ulong(c), 0.0f);
        }
        if (w_lse && lane == 0u) lse[lse_idx] = -INFINITY;
        return;
    }

    const float inv_l = 1.0f / l_i;
    if (w_lse && lane == 0u) lse[lse_idx] = m_i + log(l_i);
    if (w_os) {
        for (uint c = lane; c < C_h; c += 32u) {
            ipa_st(out_scalar, qi_s + ulong(c), o_s_tg[c] * inv_l);
        }
    }
    if (has_z && w_op) {
        for (uint c = lane; c < C_z; c += 32u) {
            ipa_st(out_pair, qi_oz + ulong(c), o_z_tg[c] * inv_l);
        }
    }
    if (N_vp > 0u && (w_opl || w_opn)) {
        for (uint pt = lane; pt < N_vp; pt += 32u) {
            const uint base = pt * 3u;
            const float dx = o_g_tg[base + 0u] * inv_l - tr_tg[0];
            const float dy = o_g_tg[base + 1u] * inv_l - tr_tg[1];
            const float dz = o_g_tg[base + 2u] * inv_l - tr_tg[2];
            const float lx = rot_tg[0] * dx + rot_tg[3] * dy + rot_tg[6] * dz;
            const float ly = rot_tg[1] * dx + rot_tg[4] * dy + rot_tg[7] * dz;
            const float lz = rot_tg[2] * dx + rot_tg[5] * dy + rot_tg[8] * dz;
            if (w_opl) {
                const ulong o = qi_vp + ulong(base);
                out_pts_local[o + 0ul] = lx;
                out_pts_local[o + 1ul] = ly;
                out_pts_local[o + 2ul] = lz;
            }
            if (w_opn) {
                out_pts_norm[qi_pn + ulong(pt)] = sqrt(lx * lx + ly * ly + lz * lz + p.eps);
            }
        }
    }
}

#define DEFINE_IPA_FWD_V2(SFX, SCALAR_T)                                 \
kernel void afm_ipa_fwd_v2_##SFX(                                        \
    const device SCALAR_T* q_scalar [[buffer(0)]],                       \
    const device SCALAR_T* k_scalar [[buffer(1)]],                       \
    const device SCALAR_T* v_scalar [[buffer(2)]],                       \
    const device float* q_g [[buffer(3)]],                               \
    const device float* k_g [[buffer(4)]],                               \
    const device float* v_g [[buffer(5)]],                               \
    const device float* rot [[buffer(6)]],                               \
    const device float* trans [[buffer(7)]],                             \
    const device float* head_weights [[buffer(8)]],                      \
    const device SCALAR_T* pair_bias [[buffer(9)]],                      \
    const device SCALAR_T* z [[buffer(10)]],                             \
    const device float* mask [[buffer(11)]],                             \
    device SCALAR_T* out_scalar [[buffer(12)]],                          \
    device float* out_pts_local [[buffer(13)]],                          \
    device float* out_pts_norm [[buffer(14)]],                           \
    device SCALAR_T* out_pair [[buffer(15)]],                            \
    device float* lse [[buffer(16)]],                                    \
    constant AfmIpaV2ParamsGpu& p [[buffer(17)]],                        \
    uint3 tgid [[threadgroup_position_in_grid]],                         \
    uint lane [[thread_index_in_simdgroup]])                             \
{                                                                        \
    threadgroup float q_s_tg[64];                                        \
    threadgroup float q_g_tg[48];                                        \
    threadgroup float o_s_tg[64];                                        \
    threadgroup float o_g_tg[48];                                        \
    threadgroup float o_z_tg[256];                                       \
    threadgroup float p_tg[32];                                          \
    threadgroup float rot_tg[9];                                         \
    threadgroup float tr_tg[3];                                          \
    afm_ipa_fwd_v2_impl<SCALAR_T>(                                       \
        q_scalar, k_scalar, v_scalar, q_g, k_g, v_g, rot, trans,         \
        head_weights, pair_bias, z, mask, out_scalar, out_pts_local,     \
        out_pts_norm, out_pair, lse, p, tgid, lane,                      \
        q_s_tg, q_g_tg, o_s_tg, o_g_tg, o_z_tg, p_tg, rot_tg, tr_tg);    \
}

DEFINE_IPA_FWD_V2(f32, float)
DEFINE_IPA_FWD_V2(bf16, bf16)

// ---------------------------------------------------------------------------
// 3. Deterministic Flash-IPA v2 Backward — Query Side (zero float atomics)
//    Grid: (N, H, B), TG: (32, 1, 1), TG mem: 3,104 B (<= 28 KiB).
//    Writes disjointly per (b, h, i):
//      delta_row[b, h, i], dhw_row[b, h, i], d_O_g[b, i, h, :],
//      d_rot_out_part[b, i, h, 9], d_q_scalar[b, i, h, :],
//      d_q_g[b, i, h, :], d_pair_bias[b, i, :, h].
// ---------------------------------------------------------------------------
template <typename ScalarT>
inline void afm_ipa_bwd_q_v2_impl(
    const device ScalarT* q_scalar,
    const device ScalarT* k_scalar,
    const device ScalarT* v_scalar,
    const device float* q_g,
    const device float* k_g,
    const device float* v_g,
    const device float* rot,
    const device float* trans,
    const device float* head_weights,
    const device ScalarT* pair_bias,
    const device ScalarT* z,
    const device float* mask,
    const device float* out_pts_local,
    const device float* out_pts_norm,
    const device float* lse,
    const device ScalarT* d_out_scalar,
    const device float* d_out_pts_local,
    const device float* d_out_pts_norm,
    const device ScalarT* d_out_pair,
    device ScalarT* d_q_scalar,
    device float* d_q_g,
    device float* d_O_g,
    device ScalarT* d_pair_bias,
    device float* delta_row,
    device float* dhw_row,
    device float* d_rot_out_part,
    constant AfmIpaV2ParamsGpu& p,
    uint3 tgid,
    uint lane,
    threadgroup float* q_s_tg,
    threadgroup float* q_g_tg,
    threadgroup float* d_os_tg,
    threadgroup float* d_og_tg,
    threadgroup float* d_ol_tg,
    threadgroup float* o_g_tg,
    threadgroup float* d_oz_tg,
    threadgroup float* d_qs_tg,
    threadgroup float* d_qg_tg,
    threadgroup float* p_tg,
    threadgroup float* dp_tg,
    threadgroup float* rot_tg,
    threadgroup float* tr_tg)
{
    const uint i = tgid.x;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || i >= p.N || h >= p.H) return;

    const uint N = p.N;
    const uint H = p.H;
    const uint C_h = p.C_h;
    const uint N_qp = p.N_qp;
    const uint N_vp = p.N_vp;
    const uint qp3 = N_qp * 3u;
    const uint vp3 = N_vp * 3u;
    const uint C_z = p.C_z;

    const bool has_pb   = (p.flags & kIpaHasPairBias) != 0u;
    const bool has_z    = (p.flags & kIpaHasPairVal) != 0u;
    const bool has_dos  = (p.in_flags & kBwdHasDOS) != 0u;
    const bool has_dopl = (p.in_flags & kBwdHasDOPL) != 0u;
    const bool has_dopn = (p.in_flags & kBwdHasDOPN) != 0u;
    const bool has_dop  = (p.in_flags & kBwdHasDOP) != 0u && has_z;
    const bool has_opn  = (p.in_flags & kBwdHasOPN) != 0u;
    const bool has_dpts = (N_vp > 0u) && (has_dopl || has_dopn);

    const bool w_dqs  = (p.out_flags & kBwdWriteDQS) != 0u;
    const bool w_dqg  = (p.out_flags & kBwdWriteDQG) != 0u && (N_qp > 0u);
    const bool w_dpb  = (p.out_flags & kBwdWriteDPB) != 0u && has_pb;
    const bool w_dhw  = (p.out_flags & kBwdWriteDHW) != 0u && (N_qp > 0u);
    const bool w_dro  = (p.out_flags & kBwdWriteDRotO) != 0u && (N_vp > 0u);

    const ulong bn_i = ulong(b) * ulong(N) + ulong(i);
    const ulong bnh_i = bn_i * ulong(H) + ulong(h);
    const ulong s_stride = ulong(H) * ulong(C_h);
    const ulong qp_stride = ulong(H) * ulong(qp3);
    const ulong vp_stride = ulong(H) * ulong(vp3);
    const ulong qi_s = bnh_i * ulong(C_h);
    const ulong qi_qp = bnh_i * ulong(qp3);
    const ulong qi_vp = bnh_i * ulong(vp3);
    const ulong qi_pn = bnh_i * ulong(N_vp);
    const ulong qi_oz = bnh_i * ulong(C_z);
    const ulong row_ij = bn_i * ulong(N);
    const ulong lse_idx = (ulong(b) * ulong(H) + ulong(h)) * ulong(N) + ulong(i);

    const float lse_i = lse[lse_idx];
    const bool q_active = ipa_res_active(mask, b, i, N, p.flags) && isfinite(lse_i);
    if (!q_active) {
        if (lane == 0u) delta_row[lse_idx] = 0.0f;
        if (w_dhw && lane == 0u) dhw_row[lse_idx] = 0.0f;
        if (w_dqs) {
            for (uint c = lane; c < C_h; c += 32u) ipa_st(d_q_scalar, qi_s + ulong(c), 0.0f);
        }
        if (w_dqg) {
            for (uint c = lane; c < qp3; c += 32u) d_q_g[qi_qp + ulong(c)] = 0.0f;
        }
        if (N_vp > 0u) {
            for (uint c = lane; c < vp3; c += 32u) d_O_g[qi_vp + ulong(c)] = 0.0f;
            if (w_dro && lane < 9u) d_rot_out_part[bnh_i * 9ul + ulong(lane)] = 0.0f;
        }
        if (w_dpb) {
            for (uint j = lane; j < N; j += 32u) {
                ipa_st(d_pair_bias, (row_ij + ulong(j)) * ulong(H) + ulong(h), 0.0f);
            }
        }
        return;
    }

    const float s_sc = p.s_sc;
    const float gamma_h = (N_qp > 0u) ? ipa_head_gamma(head_weights, h, p.flags) : 0.0f;
    const float s_pt_g = (N_qp > 0u && p.s_pt != 0.0f) ? (-0.5f * p.s_pt * gamma_h) : 0.0f;
    const float s_pr = has_pb ? p.s_pr : 0.0f;
    const bool use_pts = (N_qp > 0u && s_pt_g != 0.0f);

    for (uint c = lane; c < C_h; c += 32u) {
        q_s_tg[c] = ipa_ld(q_scalar, qi_s + ulong(c));
        d_os_tg[c] = has_dos ? ipa_ld(d_out_scalar, qi_s + ulong(c)) : 0.0f;
        d_qs_tg[c] = 0.0f;
    }
    for (uint c = lane; c < qp3; c += 32u) {
        q_g_tg[c] = q_g[qi_qp + ulong(c)];
        d_qg_tg[c] = 0.0f;
    }
    if (has_dop) {
        for (uint c = lane; c < C_z; c += 32u) {
            d_oz_tg[c] = ipa_ld(d_out_pair, qi_oz + ulong(c));
        }
    }
    if (N_vp > 0u) {
        if (lane < 9u) rot_tg[lane] = rot[bn_i * 9ul + ulong(lane)];
        if (lane < 3u) tr_tg[lane] = trans[bn_i * 3ul + ulong(lane)];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (N_vp > 0u) {
        for (uint pt = lane; pt < N_vp; pt += 32u) {
            const uint base = pt * 3u;
            const ulong o = qi_vp + ulong(base);
            float dlx = has_dopl ? d_out_pts_local[o + 0ul] : 0.0f;
            float dly = has_dopl ? d_out_pts_local[o + 1ul] : 0.0f;
            float dlz = has_dopl ? d_out_pts_local[o + 2ul] : 0.0f;
            if (has_dopn) {
                const float lx = out_pts_local[o + 0ul];
                const float ly = out_pts_local[o + 1ul];
                const float lz = out_pts_local[o + 2ul];
                const float on = has_opn
                    ? out_pts_norm[qi_pn + ulong(pt)]
                    : sqrt(lx * lx + ly * ly + lz * lz + p.eps);
                const float inv_on = (on > 0.0f) ? (1.0f / on) : 0.0f;
                const float sc = d_out_pts_norm[qi_pn + ulong(pt)] * inv_on;
                dlx += sc * lx;
                dly += sc * ly;
                dlz += sc * lz;
            }
            d_ol_tg[base + 0u] = dlx;
            d_ol_tg[base + 1u] = dly;
            d_ol_tg[base + 2u] = dlz;
            const float dgx = rot_tg[0] * dlx + rot_tg[1] * dly + rot_tg[2] * dlz;
            const float dgy = rot_tg[3] * dlx + rot_tg[4] * dly + rot_tg[5] * dlz;
            const float dgz = rot_tg[6] * dlx + rot_tg[7] * dly + rot_tg[8] * dlz;
            d_og_tg[base + 0u] = dgx;
            d_og_tg[base + 1u] = dgy;
            d_og_tg[base + 2u] = dgz;
            d_O_g[o + 0ul] = dgx;
            d_O_g[o + 1ul] = dgy;
            d_O_g[o + 2ul] = dgz;
            o_g_tg[base + 0u] = 0.0f;
            o_g_tg[base + 1u] = 0.0f;
            o_g_tg[base + 2u] = 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong ks_b = ulong(b) * ulong(N) * s_stride + ulong(h) * ulong(C_h);
    const ulong kg_b = ulong(b) * ulong(N) * qp_stride + ulong(h) * ulong(qp3);
    const ulong vg_b = ulong(b) * ulong(N) * vp_stride + ulong(h) * ulong(vp3);

    // Pass 1: delta_i = sum_j P_ij * dP_ij, plus O_g = sum_j P_ij * v_g[j] (for exact d_rot).
    float delta_acc = 0.0f;
    for (uint j0 = 0u; j0 < N; j0 += 32u) {
        const uint tile_len = min(32u, N - j0);
        const uint j = j0 + lane;
        float p_ij = 0.0f;
        float dp_ij = 0.0f;
        if (lane < tile_len && ipa_res_active(mask, b, j, N, p.flags)) {
            float ds = 0.0f;
            const ulong kj_s = ks_b + ulong(j) * s_stride;
            for (uint c = 0u; c < C_h; ++c) {
                ds += q_s_tg[c] * ipa_ld(k_scalar, kj_s + ulong(c));
            }
            float lv = s_sc * ds;
            if (has_pb && s_pr != 0.0f) {
                lv += s_pr * ipa_ld(pair_bias, (row_ij + ulong(j)) * ulong(H) + ulong(h));
            }
            if (use_pts) {
                float dist2 = 0.0f;
                const ulong kj_g = kg_b + ulong(j) * qp_stride;
                for (uint c = 0u; c < qp3; ++c) {
                    const float d = q_g_tg[c] - k_g[kj_g + ulong(c)];
                    dist2 += d * d;
                }
                lv += s_pt_g * dist2;
            }
            if (isfinite(lv)) {
                p_ij = exp(lv - lse_i);
                if (has_dos) {
                    for (uint c = 0u; c < C_h; ++c) {
                        dp_ij += d_os_tg[c] * ipa_ld(v_scalar, kj_s + ulong(c));
                    }
                }
                if (has_dpts) {
                    const ulong vj_g = vg_b + ulong(j) * vp_stride;
                    for (uint c = 0u; c < vp3; ++c) {
                        dp_ij += d_og_tg[c] * v_g[vj_g + ulong(c)];
                    }
                }
                if (has_dop) {
                    const ulong z_off = (row_ij + ulong(j)) * ulong(C_z);
                    for (uint c = 0u; c < C_z; ++c) {
                        dp_ij += d_oz_tg[c] * ipa_ld(z, z_off + ulong(c));
                    }
                }
                delta_acc += p_ij * dp_ij;
            }
        }
        if (w_dro && has_dpts) {
            p_tg[lane] = p_ij;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0u; k < tile_len; ++k) {
                const float pk = p_tg[k];
                if (pk == 0.0f) continue;
                const ulong vj_g = vg_b + ulong(j0 + k) * vp_stride;
                for (uint c = lane; c < vp3; c += 32u) {
                    o_g_tg[c] += pk * v_g[vj_g + ulong(c)];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float delta_i = simd_sum(delta_acc);
    if (lane == 0u) delta_row[lse_idx] = delta_i;

    if (w_dro) {
        if (lane < 9u) {
            float acc = 0.0f;
            if (has_dpts) {
                const uint d = lane / 3u;
                const uint e = lane % 3u;
                const float td = tr_tg[d];
                for (uint pt = 0u; pt < N_vp; ++pt) {
                    const uint base = pt * 3u;
                    acc += (o_g_tg[base + d] - td) * d_ol_tg[base + e];
                }
            }
            d_rot_out_part[bnh_i * 9ul + ulong(lane)] = acc;
        }
    }

    if (!(w_dqs || w_dqg || w_dpb || w_dhw)) return;

    // Pass 2: d_logit_ij = p_ij * (dp_ij - delta_i) -> d_pair_bias, d_hw, d_q_s, d_q_g.
    float dhw_acc = 0.0f;
    for (uint j0 = 0u; j0 < N; j0 += 32u) {
        const uint tile_len = min(32u, N - j0);
        const uint j = j0 + lane;
        float dl_ij = 0.0f;
        if (lane < tile_len && ipa_res_active(mask, b, j, N, p.flags)) {
            float ds = 0.0f;
            const ulong kj_s = ks_b + ulong(j) * s_stride;
            for (uint c = 0u; c < C_h; ++c) {
                ds += q_s_tg[c] * ipa_ld(k_scalar, kj_s + ulong(c));
            }
            float lv = s_sc * ds;
            if (has_pb && s_pr != 0.0f) {
                lv += s_pr * ipa_ld(pair_bias, (row_ij + ulong(j)) * ulong(H) + ulong(h));
            }
            float dist2 = 0.0f;
            if (N_qp > 0u && (use_pts || w_dhw)) {
                const ulong kj_g = kg_b + ulong(j) * qp_stride;
                for (uint c = 0u; c < qp3; ++c) {
                    const float d = q_g_tg[c] - k_g[kj_g + ulong(c)];
                    dist2 += d * d;
                }
                if (use_pts) lv += s_pt_g * dist2;
            }
            if (isfinite(lv)) {
                const float p_ij = exp(lv - lse_i);
                float dp_ij = 0.0f;
                if (has_dos) {
                    for (uint c = 0u; c < C_h; ++c) {
                        dp_ij += d_os_tg[c] * ipa_ld(v_scalar, kj_s + ulong(c));
                    }
                }
                if (has_dpts) {
                    const ulong vj_g = vg_b + ulong(j) * vp_stride;
                    for (uint c = 0u; c < vp3; ++c) {
                        dp_ij += d_og_tg[c] * v_g[vj_g + ulong(c)];
                    }
                }
                if (has_dop) {
                    const ulong z_off = (row_ij + ulong(j)) * ulong(C_z);
                    for (uint c = 0u; c < C_z; ++c) {
                        dp_ij += d_oz_tg[c] * ipa_ld(z, z_off + ulong(c));
                    }
                }
                dl_ij = p_ij * (dp_ij - delta_i);
                if (w_dhw && p.s_pt != 0.0f) {
                    dhw_acc += (-0.5f * p.s_pt) * (dl_ij * dist2);
                }
            }
        }
        if (w_dpb && lane < tile_len) {
            ipa_st(d_pair_bias, (row_ij + ulong(j)) * ulong(H) + ulong(h), s_pr * dl_ij);
        }
        if (w_dqs || (w_dqg && use_pts)) {
            dp_tg[lane] = dl_ij;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0u; k < tile_len; ++k) {
                const float dlk = dp_tg[k];
                if (dlk == 0.0f) continue;
                const uint jk = j0 + k;
                if (w_dqs && s_sc != 0.0f) {
                    const float c_sc = s_sc * dlk;
                    const ulong kj_s = ks_b + ulong(jk) * s_stride;
                    for (uint c = lane; c < C_h; c += 32u) {
                        d_qs_tg[c] += c_sc * ipa_ld(k_scalar, kj_s + ulong(c));
                    }
                }
                if (w_dqg && use_pts) {
                    const float c_pt = (-p.s_pt * gamma_h) * dlk;
                    const ulong kj_g = kg_b + ulong(jk) * qp_stride;
                    for (uint c = lane; c < qp3; c += 32u) {
                        d_qg_tg[c] += c_pt * (q_g_tg[c] - k_g[kj_g + ulong(c)]);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (w_dqs) {
        for (uint c = lane; c < C_h; c += 32u) ipa_st(d_q_scalar, qi_s + ulong(c), d_qs_tg[c]);
    }
    if (w_dqg) {
        for (uint c = lane; c < qp3; c += 32u) d_q_g[qi_qp + ulong(c)] = d_qg_tg[c];
    }
    if (w_dhw) {
        const float dhw_tot = simd_sum(dhw_acc);
        if (lane == 0u) dhw_row[lse_idx] = dhw_tot;
    }
}

#define DEFINE_IPA_BWD_Q_V2(SFX, SCALAR_T)                               \
kernel void afm_ipa_bwd_q_v2_##SFX(                                      \
    const device SCALAR_T* q_scalar [[buffer(0)]],                       \
    const device SCALAR_T* k_scalar [[buffer(1)]],                       \
    const device SCALAR_T* v_scalar [[buffer(2)]],                       \
    const device float* q_g [[buffer(3)]],                               \
    const device float* k_g [[buffer(4)]],                               \
    const device float* v_g [[buffer(5)]],                               \
    const device float* rot [[buffer(6)]],                               \
    const device float* trans [[buffer(7)]],                             \
    const device float* head_weights [[buffer(8)]],                      \
    const device SCALAR_T* pair_bias [[buffer(9)]],                      \
    const device SCALAR_T* z [[buffer(10)]],                             \
    const device float* mask [[buffer(11)]],                             \
    const device float* out_pts_local [[buffer(12)]],                    \
    const device float* out_pts_norm [[buffer(13)]],                     \
    const device float* lse [[buffer(14)]],                              \
    const device SCALAR_T* d_out_scalar [[buffer(15)]],                  \
    const device float* d_out_pts_local [[buffer(16)]],                  \
    const device float* d_out_pts_norm [[buffer(17)]],                   \
    const device SCALAR_T* d_out_pair [[buffer(18)]],                    \
    device SCALAR_T* d_q_scalar [[buffer(19)]],                          \
    device float* d_q_g [[buffer(20)]],                                  \
    device float* d_O_g [[buffer(21)]],                                  \
    device SCALAR_T* d_pair_bias [[buffer(22)]],                         \
    device float* delta_row [[buffer(23)]],                              \
    device float* dhw_row [[buffer(24)]],                                \
    device float* d_rot_out_part [[buffer(25)]],                         \
    constant AfmIpaV2ParamsGpu& p [[buffer(26)]],                        \
    uint3 tgid [[threadgroup_position_in_grid]],                         \
    uint lane [[thread_index_in_simdgroup]])                             \
{                                                                        \
    threadgroup float q_s_tg[64];                                        \
    threadgroup float q_g_tg[48];                                        \
    threadgroup float d_os_tg[64];                                       \
    threadgroup float d_og_tg[48];                                       \
    threadgroup float d_ol_tg[48];                                       \
    threadgroup float o_g_tg[48];                                        \
    threadgroup float d_oz_tg[256];                                      \
    threadgroup float d_qs_tg[64];                                       \
    threadgroup float d_qg_tg[48];                                       \
    threadgroup float p_tg[32];                                          \
    threadgroup float dp_tg[32];                                         \
    threadgroup float rot_tg[9];                                         \
    threadgroup float tr_tg[3];                                          \
    afm_ipa_bwd_q_v2_impl<SCALAR_T>(                                     \
        q_scalar, k_scalar, v_scalar, q_g, k_g, v_g, rot, trans,         \
        head_weights, pair_bias, z, mask, out_pts_local, out_pts_norm,   \
        lse, d_out_scalar, d_out_pts_local, d_out_pts_norm, d_out_pair,  \
        d_q_scalar, d_q_g, d_O_g, d_pair_bias, delta_row, dhw_row,       \
        d_rot_out_part, p, tgid, lane,                                   \
        q_s_tg, q_g_tg, d_os_tg, d_og_tg, d_ol_tg, o_g_tg, d_oz_tg,      \
        d_qs_tg, d_qg_tg, p_tg, dp_tg, rot_tg, tr_tg);                   \
}

DEFINE_IPA_BWD_Q_V2(f32, float)
DEFINE_IPA_BWD_Q_V2(bf16, bf16)

// ---------------------------------------------------------------------------
// 4. Deterministic Flash-IPA v2 Backward — Key/Value Side (zero float atomics)
//    Grid: (N, H, B), TG: (32, 1, 1), TG mem: 2,048 B (<= 28 KiB).
//    Each (b, h, j) loops deterministically over i = 0 .. N-1.
// ---------------------------------------------------------------------------
template <typename ScalarT>
inline void afm_ipa_bwd_kv_v2_impl(
    const device ScalarT* q_scalar,
    const device ScalarT* k_scalar,
    const device ScalarT* v_scalar,
    const device float* q_g,
    const device float* k_g,
    const device float* v_g,
    const device float* head_weights,
    const device ScalarT* pair_bias,
    const device ScalarT* z,
    const device float* mask,
    const device float* lse,
    const device float* delta_row,
    const device ScalarT* d_out_scalar,
    const device float* d_O_g,
    const device ScalarT* d_out_pair,
    device ScalarT* d_k_scalar,
    device ScalarT* d_v_scalar,
    device float* d_k_g,
    device float* d_v_g,
    constant AfmIpaV2ParamsGpu& p,
    uint3 tgid,
    uint lane,
    threadgroup float* k_s_tg,
    threadgroup float* v_s_tg,
    threadgroup float* k_g_tg,
    threadgroup float* v_g_tg,
    threadgroup float* d_ks_tg,
    threadgroup float* d_vs_tg,
    threadgroup float* d_kg_tg,
    threadgroup float* d_vg_tg,
    threadgroup float* p_tg,
    threadgroup float* dl_tg)
{
    const uint j = tgid.x;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || j >= p.N || h >= p.H) return;

    const uint N = p.N;
    const uint H = p.H;
    const uint C_h = p.C_h;
    const uint N_qp = p.N_qp;
    const uint N_vp = p.N_vp;
    const uint qp3 = N_qp * 3u;
    const uint vp3 = N_vp * 3u;
    const uint C_z = p.C_z;

    const bool has_pb   = (p.flags & kIpaHasPairBias) != 0u;
    const bool has_z    = (p.flags & kIpaHasPairVal) != 0u;
    const bool has_dos  = (p.in_flags & kBwdHasDOS) != 0u;
    const bool has_dop  = (p.in_flags & kBwdHasDOP) != 0u && has_z;
    const bool has_dpts = (N_vp > 0u) && (((p.in_flags & kBwdHasDOPL) != 0u) || ((p.in_flags & kBwdHasDOPN) != 0u));

    const bool w_dks = (p.out_flags & kBwdWriteDKS) != 0u;
    const bool w_dvs = (p.out_flags & kBwdWriteDVS) != 0u;
    const bool w_dkg = (p.out_flags & kBwdWriteDKG) != 0u && (N_qp > 0u);
    const bool w_dvg = (p.out_flags & kBwdWriteDVG) != 0u && (N_vp > 0u);

    const ulong bn_j = ulong(b) * ulong(N) + ulong(j);
    const ulong bnh_j = bn_j * ulong(H) + ulong(h);
    const ulong s_stride = ulong(H) * ulong(C_h);
    const ulong qp_stride = ulong(H) * ulong(qp3);
    const ulong vp_stride = ulong(H) * ulong(vp3);
    const ulong kj_s = bnh_j * ulong(C_h);
    const ulong kj_qp = bnh_j * ulong(qp3);
    const ulong kj_vp = bnh_j * ulong(vp3);

    if (!ipa_res_active(mask, b, j, N, p.flags)) {
        if (w_dks) {
            for (uint c = lane; c < C_h; c += 32u) ipa_st(d_k_scalar, kj_s + ulong(c), 0.0f);
        }
        if (w_dvs) {
            for (uint c = lane; c < C_h; c += 32u) ipa_st(d_v_scalar, kj_s + ulong(c), 0.0f);
        }
        if (w_dkg) {
            for (uint c = lane; c < qp3; c += 32u) d_k_g[kj_qp + ulong(c)] = 0.0f;
        }
        if (w_dvg) {
            for (uint c = lane; c < vp3; c += 32u) d_v_g[kj_vp + ulong(c)] = 0.0f;
        }
        return;
    }

    const float s_sc = p.s_sc;
    const float gamma_h = (N_qp > 0u) ? ipa_head_gamma(head_weights, h, p.flags) : 0.0f;
    const float s_pt_g = (N_qp > 0u && p.s_pt != 0.0f) ? (-0.5f * p.s_pt * gamma_h) : 0.0f;
    const float s_pr = has_pb ? p.s_pr : 0.0f;
    const bool use_pts = (N_qp > 0u && s_pt_g != 0.0f);

    for (uint c = lane; c < C_h; c += 32u) {
        k_s_tg[c] = ipa_ld(k_scalar, kj_s + ulong(c));
        v_s_tg[c] = has_dos ? ipa_ld(v_scalar, kj_s + ulong(c)) : 0.0f;
        d_ks_tg[c] = 0.0f;
        d_vs_tg[c] = 0.0f;
    }
    for (uint c = lane; c < qp3; c += 32u) {
        k_g_tg[c] = k_g[kj_qp + ulong(c)];
        d_kg_tg[c] = 0.0f;
    }
    for (uint c = lane; c < vp3; c += 32u) {
        v_g_tg[c] = has_dpts ? v_g[kj_vp + ulong(c)] : 0.0f;
        d_vg_tg[c] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const ulong qs_b = ulong(b) * ulong(N) * s_stride + ulong(h) * ulong(C_h);
    const ulong qg_b = ulong(b) * ulong(N) * qp_stride + ulong(h) * ulong(qp3);
    const ulong og_b = ulong(b) * ulong(N) * vp_stride + ulong(h) * ulong(vp3);
    const ulong oz_b = ulong(b) * ulong(N) * ulong(H) * ulong(C_z) + ulong(h) * ulong(C_z);
    const ulong oz_stride = ulong(H) * ulong(C_z);
    const ulong lse_b = (ulong(b) * ulong(H) + ulong(h)) * ulong(N);

    for (uint i0 = 0u; i0 < N; i0 += 32u) {
        const uint tile_len = min(32u, N - i0);
        const uint i = i0 + lane;
        float p_ij = 0.0f;
        float dl_ij = 0.0f;
        if (lane < tile_len && ipa_res_active(mask, b, i, N, p.flags)) {
            const float lse_i = lse[lse_b + ulong(i)];
            if (isfinite(lse_i)) {
                const ulong qi_s = qs_b + ulong(i) * s_stride;
                float ds = 0.0f;
                for (uint c = 0u; c < C_h; ++c) {
                    ds += ipa_ld(q_scalar, qi_s + ulong(c)) * k_s_tg[c];
                }
                float lv = s_sc * ds;
                const ulong pair_idx = (ulong(b) * ulong(N) + ulong(i)) * ulong(N) + ulong(j);
                if (has_pb && s_pr != 0.0f) {
                    lv += s_pr * ipa_ld(pair_bias, pair_idx * ulong(H) + ulong(h));
                }
                if (use_pts) {
                    float dist2 = 0.0f;
                    const ulong qi_g = qg_b + ulong(i) * qp_stride;
                    for (uint c = 0u; c < qp3; ++c) {
                        const float d = q_g[qi_g + ulong(c)] - k_g_tg[c];
                        dist2 += d * d;
                    }
                    lv += s_pt_g * dist2;
                }
                if (isfinite(lv)) {
                    p_ij = exp(lv - lse_i);
                    float dp_ij = 0.0f;
                    if (has_dos) {
                        for (uint c = 0u; c < C_h; ++c) {
                            dp_ij += ipa_ld(d_out_scalar, qi_s + ulong(c)) * v_s_tg[c];
                        }
                    }
                    if (has_dpts) {
                        const ulong oi_g = og_b + ulong(i) * vp_stride;
                        for (uint c = 0u; c < vp3; ++c) {
                            dp_ij += d_O_g[oi_g + ulong(c)] * v_g_tg[c];
                        }
                    }
                    if (has_dop) {
                        const ulong oz_off = oz_b + ulong(i) * oz_stride;
                        const ulong z_off = pair_idx * ulong(C_z);
                        for (uint c = 0u; c < C_z; ++c) {
                            dp_ij += ipa_ld(d_out_pair, oz_off + ulong(c)) * ipa_ld(z, z_off + ulong(c));
                        }
                    }
                    dl_ij = p_ij * (dp_ij - delta_row[lse_b + ulong(i)]);
                }
            }
        }
        p_tg[lane] = p_ij;
        dl_tg[lane] = dl_ij;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < tile_len; ++k) {
            const float pk = p_tg[k];
            const float dlk = dl_tg[k];
            if (pk == 0.0f && dlk == 0.0f) continue;
            const uint ik = i0 + k;
            const ulong qi_s = qs_b + ulong(ik) * s_stride;
            if (dlk != 0.0f) {
                if (w_dks && s_sc != 0.0f) {
                    const float c_sc = s_sc * dlk;
                    for (uint c = lane; c < C_h; c += 32u) {
                        d_ks_tg[c] += c_sc * ipa_ld(q_scalar, qi_s + ulong(c));
                    }
                }
                if (w_dkg && use_pts) {
                    const float c_pt = (p.s_pt * gamma_h) * dlk;
                    const ulong qi_g = qg_b + ulong(ik) * qp_stride;
                    for (uint c = lane; c < qp3; c += 32u) {
                        d_kg_tg[c] += c_pt * (q_g[qi_g + ulong(c)] - k_g_tg[c]);
                    }
                }
            }
            if (pk != 0.0f) {
                if (w_dvs && has_dos) {
                    for (uint c = lane; c < C_h; c += 32u) {
                        d_vs_tg[c] += pk * ipa_ld(d_out_scalar, qi_s + ulong(c));
                    }
                }
                if (w_dvg && has_dpts) {
                    const ulong oi_g = og_b + ulong(ik) * vp_stride;
                    for (uint c = lane; c < vp3; c += 32u) {
                        d_vg_tg[c] += pk * d_O_g[oi_g + ulong(c)];
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (w_dks) {
        for (uint c = lane; c < C_h; c += 32u) ipa_st(d_k_scalar, kj_s + ulong(c), d_ks_tg[c]);
    }
    if (w_dvs) {
        for (uint c = lane; c < C_h; c += 32u) ipa_st(d_v_scalar, kj_s + ulong(c), d_vs_tg[c]);
    }
    if (w_dkg) {
        for (uint c = lane; c < qp3; c += 32u) d_k_g[kj_qp + ulong(c)] = d_kg_tg[c];
    }
    if (w_dvg) {
        for (uint c = lane; c < vp3; c += 32u) d_v_g[kj_vp + ulong(c)] = d_vg_tg[c];
    }
}

#define DEFINE_IPA_BWD_KV_V2(SFX, SCALAR_T)                              \
kernel void afm_ipa_bwd_kv_v2_##SFX(                                     \
    const device SCALAR_T* q_scalar [[buffer(0)]],                       \
    const device SCALAR_T* k_scalar [[buffer(1)]],                       \
    const device SCALAR_T* v_scalar [[buffer(2)]],                       \
    const device float* q_g [[buffer(3)]],                               \
    const device float* k_g [[buffer(4)]],                               \
    const device float* v_g [[buffer(5)]],                               \
    const device float* head_weights [[buffer(6)]],                      \
    const device SCALAR_T* pair_bias [[buffer(7)]],                      \
    const device SCALAR_T* z [[buffer(8)]],                              \
    const device float* mask [[buffer(9)]],                              \
    const device float* lse [[buffer(10)]],                              \
    const device float* delta_row [[buffer(11)]],                        \
    const device SCALAR_T* d_out_scalar [[buffer(12)]],                  \
    const device float* d_O_g [[buffer(13)]],                            \
    const device SCALAR_T* d_out_pair [[buffer(14)]],                    \
    device SCALAR_T* d_k_scalar [[buffer(15)]],                          \
    device SCALAR_T* d_v_scalar [[buffer(16)]],                          \
    device float* d_k_g [[buffer(17)]],                                  \
    device float* d_v_g [[buffer(18)]],                                  \
    constant AfmIpaV2ParamsGpu& p [[buffer(19)]],                        \
    uint3 tgid [[threadgroup_position_in_grid]],                         \
    uint lane [[thread_index_in_simdgroup]])                             \
{                                                                        \
    threadgroup float k_s_tg[64];                                        \
    threadgroup float v_s_tg[64];                                        \
    threadgroup float k_g_tg[48];                                        \
    threadgroup float v_g_tg[48];                                        \
    threadgroup float d_ks_tg[64];                                       \
    threadgroup float d_vs_tg[64];                                       \
    threadgroup float d_kg_tg[48];                                       \
    threadgroup float d_vg_tg[48];                                       \
    threadgroup float p_tg[32];                                          \
    threadgroup float dl_tg[32];                                         \
    afm_ipa_bwd_kv_v2_impl<SCALAR_T>(                                    \
        q_scalar, k_scalar, v_scalar, q_g, k_g, v_g, head_weights,       \
        pair_bias, z, mask, lse, delta_row, d_out_scalar, d_O_g,         \
        d_out_pair, d_k_scalar, d_v_scalar, d_k_g, d_v_g, p, tgid, lane, \
        k_s_tg, v_s_tg, k_g_tg, v_g_tg, d_ks_tg, d_vs_tg,                \
        d_kg_tg, d_vg_tg, p_tg, dl_tg);                                  \
}

DEFINE_IPA_BWD_KV_V2(f32, float)
DEFINE_IPA_BWD_KV_V2(bf16, bf16)

// ---------------------------------------------------------------------------
// 5. Deterministic Flash-IPA v2 Backward — d_z (zero float atomics)
//    Grid: (N, B, 1), TG: (128, 1, 1) — 4 SGs split keys j; each SG loops
//    ascending over h = 0 .. H-1. TG mem: 4,096 B (<= 28 KiB).
// ---------------------------------------------------------------------------
template <typename ScalarT>
inline void afm_ipa_bwd_dz_v2_impl(
    const device ScalarT* q_scalar,
    const device ScalarT* k_scalar,
    const device float* q_g,
    const device float* k_g,
    const device float* head_weights,
    const device ScalarT* pair_bias,
    const device float* mask,
    const device float* lse,
    const device ScalarT* d_out_pair,
    device ScalarT* d_z,
    constant AfmIpaV2ParamsGpu& p,
    uint2 tgid,
    uint sg,
    uint lane,
    threadgroup float* dz_tg_flat)
{
    threadgroup float* dz_row = dz_tg_flat + sg * 256u;
    const uint i = tgid.x;
    const uint b = tgid.y;
    if (b >= p.B || i >= p.N) return;

    const uint N = p.N;
    const uint H = p.H;
    const uint C_h = p.C_h;
    const uint N_qp = p.N_qp;
    const uint qp3 = N_qp * 3u;
    const uint C_z = p.C_z;
    const bool has_pb  = (p.flags & kIpaHasPairBias) != 0u;
    const bool has_dop = (p.in_flags & kBwdHasDOP) != 0u;
    const bool q_active = ipa_res_active(mask, b, i, N, p.flags);

    const ulong s_stride = ulong(H) * ulong(C_h);
    const ulong qp_stride = ulong(H) * ulong(qp3);
    const ulong qi_base_s = (ulong(b) * ulong(N) + ulong(i)) * s_stride;
    const ulong qi_base_g = (ulong(b) * ulong(N) + ulong(i)) * qp_stride;
    const ulong oz_base = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_z);
    const ulong row_ij = (ulong(b) * ulong(N) + ulong(i)) * ulong(N);

    for (uint j = sg; j < N; j += 4u) {
        const ulong pair_idx = row_ij + ulong(j);
        const ulong dz_off = pair_idx * ulong(C_z);
        if (!q_active || !has_dop || !ipa_res_active(mask, b, j, N, p.flags)) {
            for (uint c = lane; c < C_z; c += 32u) ipa_st(d_z, dz_off + ulong(c), 0.0f);
            continue;
        }
        for (uint c = lane; c < C_z; c += 32u) dz_row[c] = 0.0f;
        const ulong kj_base_s = (ulong(b) * ulong(N) + ulong(j)) * s_stride;
        const ulong kj_base_g = (ulong(b) * ulong(N) + ulong(j)) * qp_stride;

        for (uint h = 0u; h < H; ++h) {
            const float lse_i = lse[(ulong(b) * ulong(H) + ulong(h)) * ulong(N) + ulong(i)];
            if (!isfinite(lse_i)) continue;
            const ulong h_s = ulong(h) * ulong(C_h);
            float ds_part = 0.0f;
            for (uint c = lane; c < C_h; c += 32u) {
                ds_part += ipa_ld(q_scalar, qi_base_s + h_s + ulong(c)) *
                           ipa_ld(k_scalar, kj_base_s + h_s + ulong(c));
            }
            float lv = p.s_sc * simd_sum(ds_part);
            if (has_pb && p.s_pr != 0.0f) {
                lv += p.s_pr * ipa_ld(pair_bias, pair_idx * ulong(H) + ulong(h));
            }
            if (N_qp > 0u && p.s_pt != 0.0f) {
                const ulong h_g = ulong(h) * ulong(qp3);
                float d2_part = 0.0f;
                for (uint c = lane; c < qp3; c += 32u) {
                    const float d = q_g[qi_base_g + h_g + ulong(c)] - k_g[kj_base_g + h_g + ulong(c)];
                    d2_part += d * d;
                }
                const float dist2 = simd_sum(d2_part);
                const float gamma_h = ipa_head_gamma(head_weights, h, p.flags);
                lv += (-0.5f * p.s_pt * gamma_h) * dist2;
            }
            if (!isfinite(lv)) continue;
            const float p_ijh = exp(lv - lse_i);
            if (p_ijh == 0.0f) continue;
            const ulong oz_h = oz_base + ulong(h) * ulong(C_z);
            for (uint c = lane; c < C_z; c += 32u) {
                dz_row[c] += p_ijh * ipa_ld(d_out_pair, oz_h + ulong(c));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = lane; c < C_z; c += 32u) {
            ipa_st(d_z, dz_off + ulong(c), dz_row[c]);
        }
    }
}

#define DEFINE_IPA_BWD_DZ_V2(SFX, SCALAR_T)                              \
kernel void afm_ipa_bwd_dz_v2_##SFX(                                     \
    const device SCALAR_T* q_scalar [[buffer(0)]],                       \
    const device SCALAR_T* k_scalar [[buffer(1)]],                       \
    const device float* q_g [[buffer(2)]],                               \
    const device float* k_g [[buffer(3)]],                               \
    const device float* head_weights [[buffer(4)]],                      \
    const device SCALAR_T* pair_bias [[buffer(5)]],                      \
    const device float* mask [[buffer(6)]],                              \
    const device float* lse [[buffer(7)]],                               \
    const device SCALAR_T* d_out_pair [[buffer(8)]],                     \
    device SCALAR_T* d_z [[buffer(9)]],                                  \
    constant AfmIpaV2ParamsGpu& p [[buffer(10)]],                        \
    uint2 tgid [[threadgroup_position_in_grid]],                         \
    uint sg [[simdgroup_index_in_threadgroup]],                          \
    uint lane [[thread_index_in_simdgroup]])                             \
{                                                                        \
    threadgroup float dz_tg_flat[4u * 256u];                             \
    afm_ipa_bwd_dz_v2_impl<SCALAR_T>(                                    \
        q_scalar, k_scalar, q_g, k_g, head_weights, pair_bias, mask,     \
        lse, d_out_pair, d_z, p, tgid, sg, lane, dz_tg_flat);            \
}

DEFINE_IPA_BWD_DZ_V2(f32, float)
DEFINE_IPA_BWD_DZ_V2(bf16, bf16)

// ---------------------------------------------------------------------------
// 6. Deterministic Frame & Point-Gradient Finalizer (zero float atomics)
//    Grid: (N, B, 1), TG: (32, 1, 1), TG mem: 36 B.
//    Writes d_q_pts, d_k_pts, d_v_pts (R^T @ d_*_g), plus deterministic
//    sum over (h, p) for d_rot[b, i] and d_trans[b, i].
// ---------------------------------------------------------------------------
kernel void afm_ipa_bwd_frame_finalize_f32(
    const device float* q_pts [[buffer(0)]],
    const device float* k_pts [[buffer(1)]],
    const device float* v_pts [[buffer(2)]],
    const device float* rot [[buffer(3)]],
    const device float* mask [[buffer(4)]],
    const device float* d_q_g [[buffer(5)]],
    const device float* d_k_g [[buffer(6)]],
    const device float* d_v_g [[buffer(7)]],
    const device float* d_O_g [[buffer(8)]],
    const device float* d_rot_out_part [[buffer(9)]],
    device float* d_q_pts [[buffer(10)]],
    device float* d_k_pts [[buffer(11)]],
    device float* d_v_pts [[buffer(12)]],
    device float* d_rot [[buffer(13)]],
    device float* d_trans [[buffer(14)]],
    constant AfmIpaV2ParamsGpu& p [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float rot_tg[9];
    const uint i = tgid.x;
    const uint b = tgid.y;
    if (b >= p.B || i >= p.N) return;

    const uint N = p.N;
    const uint H = p.H;
    const uint N_qp = p.N_qp;
    const uint N_vp = p.N_vp;
    const uint qp3 = N_qp * 3u;
    const uint vp3 = N_vp * 3u;
    const bool w_dqpts = (p.out_flags & kBwdWriteDQPts) != 0u && (N_qp > 0u);
    const bool w_dkpts = (p.out_flags & kBwdWriteDKPts) != 0u && (N_qp > 0u);
    const bool w_dvpts = (p.out_flags & kBwdWriteDVPts) != 0u && (N_vp > 0u);
    const bool w_drot  = (p.out_flags & kBwdWriteDRot) != 0u;
    const bool w_dtr   = (p.out_flags & kBwdWriteDTrans) != 0u;
    const bool has_dpts = (N_vp > 0u) && (((p.in_flags & kBwdHasDOPL) != 0u) || ((p.in_flags & kBwdHasDOPN) != 0u));

    const ulong bn_i = ulong(b) * ulong(N) + ulong(i);
    const bool active = ipa_res_active(mask, b, i, N, p.flags);

    if (!active || (N_qp == 0u && N_vp == 0u)) {
        if (w_drot && lane < 9u) d_rot[bn_i * 9ul + ulong(lane)] = 0.0f;
        if (w_dtr && lane < 3u) d_trans[bn_i * 3ul + ulong(lane)] = 0.0f;
        if (w_dqpts || w_dkpts) {
            const uint total_qp = H * N_qp * 3u;
            const ulong base_qp = bn_i * ulong(total_qp);
            for (uint c = lane; c < total_qp; c += 32u) {
                if (w_dqpts) d_q_pts[base_qp + ulong(c)] = 0.0f;
                if (w_dkpts) d_k_pts[base_qp + ulong(c)] = 0.0f;
            }
        }
        if (w_dvpts) {
            const uint total_vp = H * N_vp * 3u;
            const ulong base_vp = bn_i * ulong(total_vp);
            for (uint c = lane; c < total_vp; c += 32u) {
                d_v_pts[base_vp + ulong(c)] = 0.0f;
            }
        }
        return;
    }

    if (lane < 9u) rot_tg[lane] = rot[bn_i * 9ul + ulong(lane)];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (w_dqpts || w_dkpts) {
        const uint n_pts = H * N_qp;
        const ulong base_qp = bn_i * ulong(n_pts) * 3ul;
        for (uint idx = lane; idx < n_pts; idx += 32u) {
            const ulong o = base_qp + ulong(idx) * 3ul;
            if (w_dqpts) {
                const float gx = d_q_g[o + 0ul], gy = d_q_g[o + 1ul], gz = d_q_g[o + 2ul];
                d_q_pts[o + 0ul] = rot_tg[0] * gx + rot_tg[3] * gy + rot_tg[6] * gz;
                d_q_pts[o + 1ul] = rot_tg[1] * gx + rot_tg[4] * gy + rot_tg[7] * gz;
                d_q_pts[o + 2ul] = rot_tg[2] * gx + rot_tg[5] * gy + rot_tg[8] * gz;
            }
            if (w_dkpts) {
                const float gx = d_k_g[o + 0ul], gy = d_k_g[o + 1ul], gz = d_k_g[o + 2ul];
                d_k_pts[o + 0ul] = rot_tg[0] * gx + rot_tg[3] * gy + rot_tg[6] * gz;
                d_k_pts[o + 1ul] = rot_tg[1] * gx + rot_tg[4] * gy + rot_tg[7] * gz;
                d_k_pts[o + 2ul] = rot_tg[2] * gx + rot_tg[5] * gy + rot_tg[8] * gz;
            }
        }
    }

    if (w_dvpts) {
        const uint n_pts = H * N_vp;
        const ulong base_vp = bn_i * ulong(n_pts) * 3ul;
        for (uint idx = lane; idx < n_pts; idx += 32u) {
            const ulong o = base_vp + ulong(idx) * 3ul;
            const float gx = d_v_g[o + 0ul], gy = d_v_g[o + 1ul], gz = d_v_g[o + 2ul];
            d_v_pts[o + 0ul] = rot_tg[0] * gx + rot_tg[3] * gy + rot_tg[6] * gz;
            d_v_pts[o + 1ul] = rot_tg[1] * gx + rot_tg[4] * gy + rot_tg[7] * gz;
            d_v_pts[o + 2ul] = rot_tg[2] * gx + rot_tg[5] * gy + rot_tg[8] * gz;
        }
    }

    if (w_drot && lane < 9u) {
        const uint d = lane / 3u;
        const uint e = lane % 3u;
        float acc = 0.0f;
        const ulong base_qp = bn_i * ulong(H) * ulong(qp3);
        const ulong base_vp = bn_i * ulong(H) * ulong(vp3);
        const ulong base_ro = bn_i * ulong(H) * 9ul;
        for (uint h = 0u; h < H; ++h) {
            if (N_vp > 0u && has_dpts) {
                acc += d_rot_out_part[base_ro + ulong(h) * 9ul + ulong(lane)];
            }
            if (N_qp > 0u) {
                const ulong h_qp = base_qp + ulong(h) * ulong(qp3);
                for (uint pt = 0u; pt < N_qp; ++pt) {
                    const ulong o = h_qp + ulong(pt) * 3ul;
                    acc += d_q_g[o + ulong(d)] * q_pts[o + ulong(e)];
                    acc += d_k_g[o + ulong(d)] * k_pts[o + ulong(e)];
                }
            }
            if (N_vp > 0u) {
                const ulong h_vp = base_vp + ulong(h) * ulong(vp3);
                for (uint pt = 0u; pt < N_vp; ++pt) {
                    const ulong o = h_vp + ulong(pt) * 3ul;
                    acc += d_v_g[o + ulong(d)] * v_pts[o + ulong(e)];
                }
            }
        }
        d_rot[bn_i * 9ul + ulong(lane)] = acc;
    }

    if (w_dtr && lane < 3u) {
        float acc = 0.0f;
        const ulong base_qp = bn_i * ulong(H) * ulong(qp3);
        const ulong base_vp = bn_i * ulong(H) * ulong(vp3);
        for (uint h = 0u; h < H; ++h) {
            if (N_vp > 0u && has_dpts) {
                const ulong h_vp = base_vp + ulong(h) * ulong(vp3);
                for (uint pt = 0u; pt < N_vp; ++pt) {
                    acc -= d_O_g[h_vp + ulong(pt) * 3ul + ulong(lane)];
                }
            }
            if (N_qp > 0u) {
                const ulong h_qp = base_qp + ulong(h) * ulong(qp3);
                for (uint pt = 0u; pt < N_qp; ++pt) {
                    const ulong o = h_qp + ulong(pt) * 3ul + ulong(lane);
                    acc += d_q_g[o];
                    acc += d_k_g[o];
                }
            }
            if (N_vp > 0u) {
                const ulong h_vp = base_vp + ulong(h) * ulong(vp3);
                for (uint pt = 0u; pt < N_vp; ++pt) {
                    acc += d_v_g[h_vp + ulong(pt) * 3ul + ulong(lane)];
                }
            }
        }
        d_trans[bn_i * 3ul + ulong(lane)] = acc;
    }
}

// ---------------------------------------------------------------------------
// 7. Deterministic Head-Weight Gradient Reduction (zero float atomics)
//    Grid: (H, 1, 1), TG: (32, 1, 1), TG mem: 0 B.
// ---------------------------------------------------------------------------
kernel void afm_ipa_bwd_reduce_dhw_f32(
    const device float* dhw_row [[buffer(0)]],
    const device float* head_weights [[buffer(1)]],
    device float* d_head_weights [[buffer(2)]],
    constant AfmIpaV2ParamsGpu& p [[buffer(3)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (h >= p.H) return;
    if (p.N_qp == 0u || p.s_pt == 0.0f) {
        if (lane == 0u) d_head_weights[h] = 0.0f;
        return;
    }
    float acc = 0.0f;
    for (uint b = 0u; b < p.B; ++b) {
        const ulong base = (ulong(b) * ulong(p.H) + ulong(h)) * ulong(p.N);
        for (uint i0 = 0u; i0 < p.N; i0 += 32u) {
            const uint i = i0 + lane;
            const float v = (i < p.N) ? dhw_row[base + ulong(i)] : 0.0f;
            acc += simd_sum(v);
        }
    }
    if (lane == 0u) {
        if ((p.flags & kIpaRawHeadW) != 0u) {
            acc *= ipa_sigmoid(head_weights[h]);
        }
        d_head_weights[h] = acc;
    }
}

// ---------------------------------------------------------------------------
// 8. StructureModule Helpers (strict IEEE-FP32, zero TG mem)
// ---------------------------------------------------------------------------
kernel void afm_sm_init_frames_f32(
    device float* rot [[buffer(0)]],
    device float* trans [[buffer(1)]],
    constant AfmSmHelperParamsGpu& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]])
{
    const ulong total = ulong(p.B) * ulong(p.N);
    const ulong stride = ulong(grid_size);
    for (ulong idx = ulong(gid); idx < total; idx += stride) {
        const ulong r = idx * 9ul;
        rot[r + 0ul] = 1.0f; rot[r + 1ul] = 0.0f; rot[r + 2ul] = 0.0f;
        rot[r + 3ul] = 0.0f; rot[r + 4ul] = 1.0f; rot[r + 5ul] = 0.0f;
        rot[r + 6ul] = 0.0f; rot[r + 7ul] = 0.0f; rot[r + 8ul] = 1.0f;
        const ulong t = idx * 3ul;
        trans[t + 0ul] = 0.0f;
        trans[t + 1ul] = 0.0f;
        trans[t + 2ul] = 0.0f;
    }
}

// Concat [out_scalar (H*C_h), out_pts_local (H*N_vp*3), out_pts_norm (H*N_vp),
//         out_pair (H*C_z)] per residue row [B*N, C_out_ipa].
kernel void afm_sm_concat_ipa_out_f32(
    const device float* out_scalar [[buffer(0)]],
    const device float* out_pts_local [[buffer(1)]],
    const device float* out_pts_norm [[buffer(2)]],
    const device float* out_pair [[buffer(3)]],
    device float* dst [[buffer(4)]],
    constant AfmSmHelperParamsGpu& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong total_rows = ulong(p.B) * ulong(p.N);
    const uint d_sc = p.H * p.C_h;
    const uint d_pl = p.H * p.N_vp * 3u;
    const uint d_pn = p.H * p.N_vp;
    const uint d_pz = p.H * p.C_z;
    const ulong row_w = ulong(d_sc) + ulong(d_pl) + ulong(d_pn) + ulong(d_pz);

    for (ulong r = ulong(tgid); r < total_rows; r += ulong(n_groups)) {
        const ulong dst_base = r * row_w;
        const ulong sc_base = r * ulong(d_sc);
        for (uint c = tid; c < d_sc; c += 128u) {
            dst[dst_base + ulong(c)] = out_scalar[sc_base + ulong(c)];
        }
        ulong off = ulong(d_sc);
        if (d_pl > 0u) {
            const ulong pl_base = r * ulong(d_pl);
            for (uint c = tid; c < d_pl; c += 128u) {
                dst[dst_base + off + ulong(c)] = out_pts_local[pl_base + ulong(c)];
            }
            off += ulong(d_pl);
        }
        if (d_pn > 0u) {
            const ulong pn_base = r * ulong(d_pn);
            for (uint c = tid; c < d_pn; c += 128u) {
                dst[dst_base + off + ulong(c)] = out_pts_norm[pn_base + ulong(c)];
            }
            off += ulong(d_pn);
        }
        const ulong pz_base = r * ulong(d_pz);
        for (uint c = tid; c < d_pz; c += 128u) {
            dst[dst_base + off + ulong(c)] = out_pair[pz_base + ulong(c)];
        }
    }
}

// Strict IEEE-FP32 BackboneUpdate:
//   bb[r] = (b, c, d, tx, ty, tz)
//   q = normalize(1, b, c, d) -> R_delta (det == +1)
//   R_new = R @ R_delta,  t_new = R @ t_delta + t
// Masked residues preserve (R, t) unchanged without reading bb[r].
kernel void afm_sm_backbone_update_f32(
    const device float* bb [[buffer(0)]],
    const device float* rot_in [[buffer(1)]],
    const device float* trans_in [[buffer(2)]],
    const device float* mask [[buffer(3)]],
    device float* rot_out [[buffer(4)]],
    device float* trans_out [[buffer(5)]],
    device float* traj_rot [[buffer(6)]],
    device float* traj_trans [[buffer(7)]],
    constant AfmSmHelperParamsGpu& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]])
{
    const ulong total = ulong(p.B) * ulong(p.N);
    const ulong stride = ulong(grid_size);
    const bool has_mask = (p.flags & 1u) != 0u;
    const bool write_traj = (p.flags & 2u) != 0u;

    for (ulong idx = ulong(gid); idx < total; idx += stride) {
        const ulong r_off = idx * 9ul;
        const ulong t_off = idx * 3ul;
        const float r0 = rot_in[r_off + 0ul], r1 = rot_in[r_off + 1ul], r2 = rot_in[r_off + 2ul];
        const float r3 = rot_in[r_off + 3ul], r4 = rot_in[r_off + 4ul], r5 = rot_in[r_off + 5ul];
        const float r6 = rot_in[r_off + 6ul], r7 = rot_in[r_off + 7ul], r8 = rot_in[r_off + 8ul];
        const float t0 = trans_in[t_off + 0ul], t1 = trans_in[t_off + 1ul], t2 = trans_in[t_off + 2ul];

        float nr0 = r0, nr1 = r1, nr2 = r2;
        float nr3 = r3, nr4 = r4, nr5 = r5;
        float nr6 = r6, nr7 = r7, nr8 = r8;
        float nt0 = t0, nt1 = t1, nt2 = t2;

        if (!has_mask || mask[idx] > 0.0f) {
            const ulong b_off = idx * 6ul;
            const float qb = bb[b_off + 0ul];
            const float qc = bb[b_off + 1ul];
            const float qd = bb[b_off + 2ul];
            const float tx = bb[b_off + 3ul];
            const float ty = bb[b_off + 4ul];
            const float tz = bb[b_off + 5ul];

            const float norm2 = 1.0f + (qb * qb + qc * qc + qd * qd);
            const float inv_n = 1.0f / sqrt(norm2);
            const float q0 = inv_n;
            const float qx = qb * inv_n;
            const float qy = qc * inv_n;
            const float qz = qd * inv_n;

            const float d0 = q0 * q0 + qx * qx - qy * qy - qz * qz;
            const float d1 = 2.0f * (qx * qy - q0 * qz);
            const float d2 = 2.0f * (qx * qz + q0 * qy);
            const float d3 = 2.0f * (qx * qy + q0 * qz);
            const float d4 = q0 * q0 - qx * qx + qy * qy - qz * qz;
            const float d5 = 2.0f * (qy * qz - q0 * qx);
            const float d6 = 2.0f * (qx * qz - q0 * qy);
            const float d7 = 2.0f * (qy * qz + q0 * qx);
            const float d8 = q0 * q0 - qx * qx - qy * qy + qz * qz;

            nr0 = r0 * d0 + r1 * d3 + r2 * d6;
            nr1 = r0 * d1 + r1 * d4 + r2 * d7;
            nr2 = r0 * d2 + r1 * d5 + r2 * d8;
            nr3 = r3 * d0 + r4 * d3 + r5 * d6;
            nr4 = r3 * d1 + r4 * d4 + r5 * d7;
            nr5 = r3 * d2 + r4 * d5 + r5 * d8;
            nr6 = r6 * d0 + r7 * d3 + r8 * d6;
            nr7 = r6 * d1 + r7 * d4 + r8 * d7;
            nr8 = r6 * d2 + r7 * d5 + r8 * d8;

            nt0 = (r0 * tx + r1 * ty + r2 * tz) + t0;
            nt1 = (r3 * tx + r4 * ty + r5 * tz) + t1;
            nt2 = (r6 * tx + r7 * ty + r8 * tz) + t2;
        }

        rot_out[r_off + 0ul] = nr0; rot_out[r_off + 1ul] = nr1; rot_out[r_off + 2ul] = nr2;
        rot_out[r_off + 3ul] = nr3; rot_out[r_off + 4ul] = nr4; rot_out[r_off + 5ul] = nr5;
        rot_out[r_off + 6ul] = nr6; rot_out[r_off + 7ul] = nr7; rot_out[r_off + 8ul] = nr8;
        trans_out[t_off + 0ul] = nt0;
        trans_out[t_off + 1ul] = nt1;
        trans_out[t_off + 2ul] = nt2;

        if (write_traj) {
            traj_rot[r_off + 0ul] = nr0; traj_rot[r_off + 1ul] = nr1; traj_rot[r_off + 2ul] = nr2;
            traj_rot[r_off + 3ul] = nr3; traj_rot[r_off + 4ul] = nr4; traj_rot[r_off + 5ul] = nr5;
            traj_rot[r_off + 6ul] = nr6; traj_rot[r_off + 7ul] = nr7; traj_rot[r_off + 8ul] = nr8;
            traj_trans[t_off + 0ul] = nt0;
            traj_trans[t_off + 1ul] = nt1;
            traj_trans[t_off + 2ul] = nt2;
        }
    }
}
