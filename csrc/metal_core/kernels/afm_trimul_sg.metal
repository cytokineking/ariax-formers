// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Complete fused quarter-blocked Triangle Multiplication kernels (Portable MSL 3.1).
// Uses simdgroup_float8x8 matrix multiply-accumulate with exact FP32 accumulation
// (no FP16 1/1024 rescaling workaround) and full compile-time unrolling on inner loops.
//
// Self-contained MSL 3.1 compilation unit (-std=metal3.1):
//   - Pre-Stage 1: afm_trimul_sanitize_ln_{bf16,f16,f32}
//       0*NaN-safe mask sanitization + exact two-pass FP32 input LayerNorm (Audit #3)
//   - Stage 1: afm_trimul_proj_sg_{bf16,f16,f32}
//       Fused projection + sigmoid gate + 0*NaN-safe mask + channel-major quarter scatter
//   - Stage 2: afm_trimul_contract_sg_{bf16,f16,f32}
//       Batched outgoing (A @ B^T) / incoming (A^T @ B) contraction -> coalesced Y_plane[B,Cm,L,L]
//   - Post-Stage 2: afm_trimul_plane_ln_{bf16,f16,f32}
//       100% coalesced plane-to-channel exact two-pass FP32 LayerNorm + 32x33 TG transpose
//   - Stage 3: afm_trimul_out_sg_{bf16,f16,f32}
//       Dual-accumulator (Y_ln @ W_out^T) * sigmoid(x_norm @ W_g^T) (+ optional residual)

#include <metal_stdlib>

using namespace metal;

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
inline float afm_trimul_sg_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = precise::exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = precise::exp(x);
    return e / (1.0f + e);
}

inline uint afm_trimul_sg_udiv_inv(uint a, uint d, float inv_d) {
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
//   Tile: BM=64, BN=32, BK=32 over 4 simdgroups (each owns 16x32 = 2x4 8x8 tiles).
//   TG memory: tg_X[64*36] + tg_W0[32*36] + tg_W1[32*36] = 18,432 B (18 KB).
//   Grid: ((c_chunk + 31) / 32, (B * L * L + 63) / 64, 1), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_trimul_proj_plane_sg(
    device const T* x_norm,
    device const T* W_val,
    device const T* W_gate,
    device const float* mask,
    device T* out_plane,
    threadgroup float* tg_X,
    threadgroup float* tg_W0,
    threadgroup float* tg_W1,
    constant AfmTriMulFullParamsGpu& p,
    uint M,
    uint LL,
    ulong LL64,
    float inv_LL,
    uint c_eff,
    uint c_rem,
    uint row0,
    uint col0,
    uint tid,
    uint sg_id)
{
    constexpr uint X_STRIDE = 36u;
    constexpr uint W_STRIDE = 36u;
    const uint sg_row0 = sg_id * 16u;  // 0, 16, 32, 48
    const bool has_mask = (p.flags & 2u) != 0u;
    const ulong C64 = ulong(p.C);

    simdgroup_float8x8 v_acc[2][4];
    simdgroup_float8x8 g_acc[2][4];
    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 2u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            v_acc[rm][cn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            g_acc[rm][cn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < p.C; k0 += 32u) {
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint r = idx >> 5u;   // 0..63
            const uint kk = idx & 31u;  // 0..31
            const uint m = row0 + r;
            const uint k = k0 + kk;
            tg_X[r * X_STRIDE + kk] =
                (m < M && k < p.C) ? float(x_norm[ulong(m) * C64 + ulong(k)]) : 0.0f;
        }
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint cc = idx >> 5u;  // 0..31
            const uint kk = idx & 31u;  // 0..31
            const uint k = k0 + kk;
            if (cc < c_rem && k < p.C) {
                const ulong w_off = ulong(p.c_start + col0 + cc) * C64 + ulong(k);
                tg_W0[kk * W_STRIDE + cc] = float(W_val[w_off]);
                tg_W1[kk * W_STRIDE + cc] = float(W_gate[w_off]);
            } else {
                tg_W0[kk * W_STRIDE + cc] = 0.0f;
                tg_W1[kk * W_STRIDE + cc] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint kk8 = 0u; kk8 < 4u; ++kk8) {
            simdgroup_float8x8 a_frag[2];
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 2u; ++rm) {
                simdgroup_load(
                    a_frag[rm],
                    tg_X + (sg_row0 + rm * 8u) * X_STRIDE + kk8 * 8u,
                    X_STRIDE);
            }
            _Pragma("clang loop unroll(full)")
            for (uint cn = 0u; cn < 4u; ++cn) {
                simdgroup_float8x8 wv_frag;
                simdgroup_float8x8 wg_frag;
                simdgroup_load(wv_frag, tg_W0 + (kk8 * 8u) * W_STRIDE + cn * 8u, W_STRIDE);
                simdgroup_load(wg_frag, tg_W1 + (kk8 * 8u) * W_STRIDE + cn * 8u, W_STRIDE);
                _Pragma("clang loop unroll(full)")
                for (uint rm = 0u; rm < 2u; ++rm) {
                    simdgroup_multiply_accumulate(v_acc[rm][cn], a_frag[rm], wv_frag, v_acc[rm][cn]);
                    simdgroup_multiply_accumulate(g_acc[rm][cn], a_frag[rm], wg_frag, g_acc[rm][cn]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Apply val * sigmoid(gate) in registers and stage into tg_X (safe after trailing barrier).
    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 2u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            thread auto& ve = v_acc[rm][cn].thread_elements();
            thread auto& ge = g_acc[rm][cn].thread_elements();
            ve[0] = ve[0] * afm_trimul_sg_sigmoid(ge[0]);
            ve[1] = ve[1] * afm_trimul_sg_sigmoid(ge[1]);
            simdgroup_store(
                v_acc[rm][cn],
                tg_X + (sg_row0 + rm * 8u) * X_STRIDE + cn * 8u,
                X_STRIDE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced channel-major scatter into [B, c_chunk, L, L] with exact 0 * NaN mask sanitization.
    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
        const uint c_loc = idx >> 6u;  // 0..31
        const uint m_loc = idx & 63u;  // 0..63 (contiguous across simdgroup lanes)
        const uint c_local = col0 + c_loc;
        const uint m = row0 + m_loc;
        if (m >= M || c_local >= c_eff) continue;
        const uint b_idx = (p.B == 1u) ? 0u : afm_trimul_sg_udiv_inv(m, LL, inv_LL);
        const uint ij = m - b_idx * LL;
        const ulong dst_idx = (ulong(b_idx) * ulong(p.c_chunk) + ulong(c_local)) * LL64 + ulong(ij);
        const float mval = has_mask ? mask[m] : 1.0f;
        if (mval == 0.0f) {
            out_plane[dst_idx] = T(0.0f);
        } else {
            out_plane[dst_idx] = T(tg_X[m_loc * X_STRIDE + c_loc] * mval);
        }
    }
}

template <typename T>
inline void afm_trimul_proj_sg_impl(
    device const T* x_norm,
    device const T* W_a,
    device const T* W_ga,
    device const T* W_b,
    device const T* W_gb,
    device const float* mask,
    device T* A_plane,
    device T* B_plane,
    threadgroup float* tg_X,
    threadgroup float* tg_W0,
    threadgroup float* tg_W1,
    constant AfmTriMulFullParamsGpu& p,
    uint3 gid,
    uint tid,
    uint sg_id)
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

    const uint c_rem = min(32u, c_eff - col0);
    const float inv_LL = 1.0f / float(LL);

    afm_trimul_proj_plane_sg<T>(
        x_norm, W_a, W_ga, mask, A_plane, tg_X, tg_W0, tg_W1, p,
        M, LL, LL64, inv_LL, c_eff, c_rem, row0, col0, tid, sg_id);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    afm_trimul_proj_plane_sg<T>(
        x_norm, W_b, W_gb, mask, B_plane, tg_X, tg_W0, tg_W1, p,
        M, LL, LL64, inv_LL, c_eff, c_rem, row0, col0, tid, sg_id);
}

// ---------------------------------------------------------------------------
// Pre-Stage 1: 0*NaN-safe Mask Sanitization + Exact Two-Pass FP32 Input LN
//   Shared helper callable by both Metal 4 and SG TriMul paths (Audit #3).
//   For a masked row, normalize an implicit zero input without reading z[m, :].
//   Grid: ((B * L * L + 3) / 4, 1, 1), TG: (128, 1, 1) — 4 rows/TG, 1 simdgroup/row.
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_trimul_sanitize_ln_impl(
    device const T* z,
    device const float* mask,
    device const float* ln_in_g,
    device const float* ln_in_b,
    device T* x_norm,
    constant AfmTriMulFullParamsGpu& p,
    uint3 gid,
    uint sg_id,
    uint lane)
{
    if (p.B == 0u || p.L == 0u || p.C == 0u) return;
    const ulong LL64 = ulong(p.L) * ulong(p.L);
    const ulong M64 = ulong(p.B) * LL64;
    if (M64 == 0u || M64 > ulong(0x7fffffffu)) return;

    const uint M = uint(M64);
    const uint row = gid.x * 4u + sg_id;
    if (row >= M) return;

    const uint C = p.C;
    const ulong row_off = ulong(row) * ulong(C);
    device T* out_row = x_norm + row_off;

    const bool has_mask = (p.flags & (1u << 1)) != 0u;
    const bool has_ln = (p.flags & (1u << 2)) != 0u;
    const bool has_bias = has_ln && (p.flags & (1u << 3)) != 0u;
    if (has_mask && mask[row] == 0.0f) {
        // LN(0) is beta. Stage 1 still zeros both planes, but Stage 3 gates on x_norm.
        for (uint c = lane; c < C; c += 32u) {
            out_row[c] = has_bias ? T(ln_in_b[c]) : T(0.0f);
        }
        return;
    }

    device const T* z_row = z + row_off;
    if (!has_ln) {
        for (uint c = lane; c < C; c += 32u) {
            out_row[c] = z_row[c];
        }
        return;
    }

    const float eps = (p.eps_in > 0.0f) ? p.eps_in : 1e-5f;

    float sum = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        sum += float(z_row[c]);
    }
    const float mean = simd_sum(sum) / float(C);

    float var_sum = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        const float d = float(z_row[c]) - mean;
        var_sum += d * d;
    }
    const float inv_std = 1.0f / sqrt(simd_sum(var_sum) / float(C) + eps);

    for (uint c = lane; c < C; c += 32u) {
        float y = (float(z_row[c]) - mean) * inv_std * ln_in_g[c];
        if (has_bias) y += ln_in_b[c];
        out_row[c] = T(y);
    }
}

// ---------------------------------------------------------------------------
// Stage 2: Batched simdgroup_float8x8 Quarter Contraction -> Coalesced Y_plane[B,Cm,L,L]
//   Tile: BM=64, BN=64, BK=32 over 4 simdgroups (2x2 layout, each owns 32x32 = 4x4 8x8 tiles).
//   TG memory: tg_buf[4480] = 17,920 B (tg_A[64*36] + tg_B[32*68], reused as tg_C[64*64]).
//   Grid: ((L + 63) / 64, (L + 63) / 64, B * c_chunk), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_trimul_contract_sg_impl(
    device const T* A_plane,
    device const T* B_plane,
    device T* Y_plane,
    threadgroup float* tg_buf,
    constant AfmTriMulFullParamsGpu& p,
    uint3 gid,
    uint tid,
    uint sg_id)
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
    const uint b_idx = (p.B == 1u) ? 0u : afm_trimul_sg_udiv_inv(bc, p.c_chunk, inv_cc);
    const uint c_local = bc - b_idx * p.c_chunk;
    const uint c_eff = min(p.c_chunk, p.Cm - p.c_start);
    const uint c_global = p.c_start + c_local;
    if (c_local >= c_eff || c_global >= p.Cm) return;

    const uint j0 = gid.x * 64u;
    const uint i0 = gid.y * 64u;
    if (i0 >= p.L || j0 >= p.L) return;

    constexpr uint A_STRIDE = 36u;
    constexpr uint B_STRIDE = 68u;
    const uint sg_r = (sg_id >> 1u) * 32u;  // 0 or 32
    const uint sg_c = (sg_id & 1u) * 32u;   // 0 or 32
    const bool is_incoming = (p.flags & 1u) != 0u;
    const ulong L64 = ulong(p.L);
    const ulong Cm64 = ulong(p.Cm);
    const ulong plane_off = ulong(bc) * LL64;
    device const T* A_p = A_plane + plane_off;
    device const T* B_p = B_plane + plane_off;

    threadgroup float* tg_A = tg_buf;          // [64][36] = 2304 floats
    threadgroup float* tg_B = tg_buf + 2304u;  // [32][68] = 2176 floats

    simdgroup_float8x8 acc[4][4];
    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 4u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            acc[rm][cn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < p.L; k0 += 32u) {
        if (is_incoming) {
            // Incoming: A^T[i, k] * B[k, j] = A[k, i] * B[k, j]
            for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                const uint kk = idx >> 6u;  // 0..31
                const uint r = idx & 63u;   // 0..63 (coalesced along i and j)
                const uint k = k0 + kk;
                const uint i = i0 + r;
                const uint j = j0 + r;
                tg_A[r * A_STRIDE + kk] =
                    (k < p.L && i < p.L) ? float(A_p[ulong(k) * L64 + ulong(i)]) : 0.0f;
                tg_B[kk * B_STRIDE + r] =
                    (k < p.L && j < p.L) ? float(B_p[ulong(k) * L64 + ulong(j)]) : 0.0f;
            }
        } else {
            // Outgoing: A[i, k] * B^T[k, j] = A[i, k] * B[j, k]
            for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
                const uint r = idx >> 5u;   // 0..63
                const uint kk = idx & 31u;  // 0..31 (coalesced along k)
                const uint k = k0 + kk;
                const uint i = i0 + r;
                const uint j = j0 + r;
                tg_A[r * A_STRIDE + kk] =
                    (i < p.L && k < p.L) ? float(A_p[ulong(i) * L64 + ulong(k)]) : 0.0f;
                tg_B[kk * B_STRIDE + r] =
                    (j < p.L && k < p.L) ? float(B_p[ulong(j) * L64 + ulong(k)]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint kk8 = 0u; kk8 < 4u; ++kk8) {
            simdgroup_float8x8 a_frag[4];
            simdgroup_float8x8 b_frag[4];
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 4u; ++rm) {
                simdgroup_load(
                    a_frag[rm],
                    tg_A + (sg_r + rm * 8u) * A_STRIDE + kk8 * 8u,
                    A_STRIDE);
            }
            _Pragma("clang loop unroll(full)")
            for (uint cn = 0u; cn < 4u; ++cn) {
                simdgroup_load(
                    b_frag[cn],
                    tg_B + (kk8 * 8u) * B_STRIDE + (sg_c + cn * 8u),
                    B_STRIDE);
            }
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 4u; ++rm) {
                _Pragma("clang loop unroll(full)")
                for (uint cn = 0u; cn < 4u; ++cn) {
                    simdgroup_multiply_accumulate(acc[rm][cn], a_frag[rm], b_frag[cn], acc[rm][cn]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse tg_buf (4480 floats >= 4096) as row-major 64x64 staging tile for direct scatter.
    threadgroup float* tg_C = tg_buf;
    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 4u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            simdgroup_store(
                acc[rm][cn],
                tg_C + (sg_r + rm * 8u) * 64u + (sg_c + cn * 8u),
                64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong y_plane_base = (ulong(b_idx) * Cm64 + ulong(c_global)) * LL64;
    for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
        const uint r = idx >> 6u;  // 0..63
        const uint c = idx & 63u;  // 0..63 (coalesced along j)
        const uint i = i0 + r;
        const uint j = j0 + c;
        if (i < p.L && j < p.L) {
            Y_plane[y_plane_base + ulong(i) * L64 + ulong(j)] = T(tg_C[idx]);
        }
    }
}

// ---------------------------------------------------------------------------
// Post-Stage 2: Coalesced Tiled Plane-to-Channel Exact Two-Pass FP32 LN
//   Converts Y_plane[B, Cm, L, L] -> Y_ln[B*L*L, Cm] with 100% coalesced reads
//   along ij and 100% coalesced writes along c via padded tg_tr[32 * 33].
//   Shared helper callable by both Metal 4 and SG TriMul paths.
//   Grid: ((L * L + 31) / 32, B, 1), TG: (128, 1, 1)
//   TG memory: tg_stat[128] + row_mean[32] + row_inv[32] + tg_tr[32*33]
//              = 2,880 B (bf16/f16) or 4,992 B (f32). Arbitrary Cm >= 1.
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_trimul_plane_ln_impl(
    device const T* Y_plane,
    device const float* ln_out_g,
    device const float* ln_out_b,
    device T* Y_ln,
    threadgroup float* tg_stat,
    threadgroup float* row_mean,
    threadgroup float* row_inv,
    threadgroup T* tg_tr,
    constant AfmTriMulFullParamsGpu& p,
    uint3 gid,
    uint sg_id,
    uint lane)
{
    if (p.B == 0u || p.L == 0u || p.Cm == 0u) return;
    const ulong LL64 = ulong(p.L) * ulong(p.L);
    const uint b = gid.y;
    const uint ij_base = gid.x * 32u;
    if (LL64 == 0u || b >= p.B || ulong(ij_base) >= LL64) return;

    const uint Cm = p.Cm;
    const ulong Cm64 = ulong(Cm);
    const uint ij_count = uint(min(32ul, LL64 - ulong(ij_base)));
    const bool has_ln = (p.flags & (1u << 4)) != 0u;
    const bool has_bias = (p.flags & (1u << 5)) != 0u;
    const float eps = (p.eps_out > 0.0f) ? p.eps_out : 1e-5f;

    const ulong plane_batch_base = ulong(b) * Cm64 * LL64 + ulong(ij_base);
    const ulong out_batch_base = (ulong(b) * LL64 + ulong(ij_base)) * Cm64;

    float mean_val = 0.0f;
    float inv_val = 1.0f;
    if (has_ln) {
        // Pass 1: exact FP32 mean across Cm (coalesced along ij).
        float local_sum = 0.0f;
        if (lane < ij_count) {
            for (uint c = sg_id; c < Cm; c += 4u) {
                local_sum += float(Y_plane[plane_batch_base + ulong(c) * LL64 + ulong(lane)]);
            }
        }
        tg_stat[sg_id * 32u + lane] = local_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float total =
                tg_stat[lane] + tg_stat[32u + lane] + tg_stat[64u + lane] + tg_stat[96u + lane];
            row_mean[lane] = total / float(Cm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: exact FP32 centered variance across Cm (coalesced along ij, L1-hot for Cm<=256).
        mean_val = row_mean[lane];
        float local_var = 0.0f;
        if (lane < ij_count) {
            for (uint c = sg_id; c < Cm; c += 4u) {
                const float d =
                    float(Y_plane[plane_batch_base + ulong(c) * LL64 + ulong(lane)]) - mean_val;
                local_var += d * d;
            }
        }
        tg_stat[sg_id * 32u + lane] = local_var;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float total_var =
                tg_stat[lane] + tg_stat[32u + lane] + tg_stat[64u + lane] + tg_stat[96u + lane];
            row_inv[lane] = 1.0f / sqrt(total_var / float(Cm) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_val = row_inv[lane];
    }

    // Pass 3: tiled 32x32 transpose via bank-conflict-free tg_tr[32 * 33].
    for (uint c0 = 0u; c0 < Cm; c0 += 32u) {
        const uint c_count = min(32u, Cm - c0);
        for (uint c_loc = sg_id; c_loc < c_count; c_loc += 4u) {
            if (lane < ij_count) {
                const uint c = c0 + c_loc;
                const T raw = Y_plane[plane_batch_base + ulong(c) * LL64 + ulong(lane)];
                if (has_ln) {
                    float v = (float(raw) - mean_val) * inv_val * ln_out_g[c];
                    if (has_bias) v += ln_out_b[c];
                    tg_tr[lane * 33u + c_loc] = T(v);
                } else {
                    tg_tr[lane * 33u + c_loc] = raw;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ij_loc = sg_id; ij_loc < ij_count; ij_loc += 4u) {
            if (lane < c_count) {
                Y_ln[out_batch_base + ulong(ij_loc) * Cm64 + ulong(c0 + lane)] =
                    tg_tr[ij_loc * 33u + lane];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// Stage 3: Dual-Accumulator Output Projection * Sigmoid Output Gate (+ Optional Residual)
//   Tile: BM=64, BN=64, BK=32 over 4 simdgroups (2x2 layout, each owns 32x32 = 4x4 8x8 tiles).
//   TG memory: tg_buf[4480] = 17,920 B (tg_A[64*36] + tg_B[32*68], reused as tg_C[64*64]).
//   Grid: ((C + 63) / 64, (B * L * L + 63) / 64, 1), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_trimul_out_sg_impl(
    device const T* Y_ln,
    device const T* x_norm,
    device const T* W_out,
    device const T* W_g,
    device const T* z_res,
    device T* out,
    threadgroup float* tg_buf,
    constant AfmTriMulFullParamsGpu& p,
    uint3 gid,
    uint tid,
    uint sg_id)
{
    if (p.B == 0u || p.L == 0u || p.C == 0u || p.Cm == 0u) return;
    const ulong LL64 = ulong(p.L) * ulong(p.L);
    const ulong M64 = ulong(p.B) * LL64;
    if (LL64 == 0u || M64 == 0u || M64 > ulong(0x7fffffffu)) return;

    const uint M = uint(M64);
    const uint col0 = gid.x * 64u;
    const uint row0 = gid.y * 64u;
    if (row0 >= M || col0 >= p.C) return;

    constexpr uint A_STRIDE = 36u;
    constexpr uint B_STRIDE = 68u;
    const uint sg_r = (sg_id >> 1u) * 32u;  // 0 or 32
    const uint sg_c = (sg_id & 1u) * 32u;   // 0 or 32
    const bool has_res = (p.flags & (1u << 6u)) != 0u;
    const ulong C64 = ulong(p.C);
    const ulong Cm64 = ulong(p.Cm);

    threadgroup float* tg_A = tg_buf;          // [64][36] = 2304 floats
    threadgroup float* tg_B = tg_buf + 2304u;  // [32][68] = 2176 floats

    simdgroup_float8x8 v_acc[4][4];
    simdgroup_float8x8 g_acc[4][4];
    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 4u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            v_acc[rm][cn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            g_acc[rm][cn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // Pass 1: v = Y_ln[M, Cm] @ W_out[C, Cm]^T
    for (uint k0 = 0u; k0 < p.Cm; k0 += 32u) {
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint r = idx >> 5u;   // 0..63
            const uint kk = idx & 31u;  // 0..31 (coalesced along k)
            const uint m = row0 + r;
            const uint c = col0 + r;
            const uint k = k0 + kk;
            tg_A[r * A_STRIDE + kk] =
                (m < M && k < p.Cm) ? float(Y_ln[ulong(m) * Cm64 + ulong(k)]) : 0.0f;
            tg_B[kk * B_STRIDE + r] =
                (c < p.C && k < p.Cm) ? float(W_out[ulong(c) * Cm64 + ulong(k)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint kk8 = 0u; kk8 < 4u; ++kk8) {
            simdgroup_float8x8 a_frag[4];
            simdgroup_float8x8 b_frag[4];
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 4u; ++rm) {
                simdgroup_load(
                    a_frag[rm],
                    tg_A + (sg_r + rm * 8u) * A_STRIDE + kk8 * 8u,
                    A_STRIDE);
            }
            _Pragma("clang loop unroll(full)")
            for (uint cn = 0u; cn < 4u; ++cn) {
                simdgroup_load(
                    b_frag[cn],
                    tg_B + (kk8 * 8u) * B_STRIDE + (sg_c + cn * 8u),
                    B_STRIDE);
            }
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 4u; ++rm) {
                _Pragma("clang loop unroll(full)")
                for (uint cn = 0u; cn < 4u; ++cn) {
                    simdgroup_multiply_accumulate(v_acc[rm][cn], a_frag[rm], b_frag[cn], v_acc[rm][cn]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 2: g = x_norm[M, C] @ W_g[C, C]^T
    for (uint k0 = 0u; k0 < p.C; k0 += 32u) {
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint r = idx >> 5u;   // 0..63
            const uint kk = idx & 31u;  // 0..31 (coalesced along k)
            const uint m = row0 + r;
            const uint c = col0 + r;
            const uint k = k0 + kk;
            tg_A[r * A_STRIDE + kk] =
                (m < M && k < p.C) ? float(x_norm[ulong(m) * C64 + ulong(k)]) : 0.0f;
            tg_B[kk * B_STRIDE + r] =
                (c < p.C && k < p.C) ? float(W_g[ulong(c) * C64 + ulong(k)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint kk8 = 0u; kk8 < 4u; ++kk8) {
            simdgroup_float8x8 a_frag[4];
            simdgroup_float8x8 b_frag[4];
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 4u; ++rm) {
                simdgroup_load(
                    a_frag[rm],
                    tg_A + (sg_r + rm * 8u) * A_STRIDE + kk8 * 8u,
                    A_STRIDE);
            }
            _Pragma("clang loop unroll(full)")
            for (uint cn = 0u; cn < 4u; ++cn) {
                simdgroup_load(
                    b_frag[cn],
                    tg_B + (kk8 * 8u) * B_STRIDE + (sg_c + cn * 8u),
                    B_STRIDE);
            }
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 4u; ++rm) {
                _Pragma("clang loop unroll(full)")
                for (uint cn = 0u; cn < 4u; ++cn) {
                    simdgroup_multiply_accumulate(g_acc[rm][cn], a_frag[rm], b_frag[cn], g_acc[rm][cn]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fuse v * sigmoid(g) in registers and stage into tg_C (reusing tg_buf).
    threadgroup float* tg_C = tg_buf;
    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 4u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            thread auto& ve = v_acc[rm][cn].thread_elements();
            thread auto& ge = g_acc[rm][cn].thread_elements();
            ve[0] = ve[0] * afm_trimul_sg_sigmoid(ge[0]);
            ve[1] = ve[1] * afm_trimul_sg_sigmoid(ge[1]);
            simdgroup_store(
                v_acc[rm][cn],
                tg_C + (sg_r + rm * 8u) * 64u + (sg_c + cn * 8u),
                64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
        const uint r = idx >> 6u;  // 0..63
        const uint c_loc = idx & 63u;  // 0..63 (coalesced along C)
        const uint m = row0 + r;
        const uint c = col0 + c_loc;
        if (m < M && c < p.C) {
            const ulong oidx = ulong(m) * C64 + ulong(c);
            float val = tg_C[idx];
            if (has_res) val += float(z_res[oidx]);
            out[oidx] = T(val);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel instantiations (BF16 / FP16 / FP32)
// ---------------------------------------------------------------------------
#define DEFINE_AFM_TRIMUL_SG_KERNELS(SFX, T)                                        \
kernel void afm_trimul_sanitize_ln_##SFX(                                           \
    device const T* z [[buffer(0)]],                                                \
    device const float* mask [[buffer(1)]],                                         \
    device const float* ln_in_g [[buffer(2)]],                                      \
    device const float* ln_in_b [[buffer(3)]],                                      \
    device T* x_norm [[buffer(4)]],                                                 \
    constant AfmTriMulFullParamsGpu& p [[buffer(5)]],                               \
    uint3 gid [[threadgroup_position_in_grid]],                                     \
    uint sg_id [[simdgroup_index_in_threadgroup]],                                  \
    uint lane [[thread_index_in_simdgroup]])                                        \
{                                                                                   \
    afm_trimul_sanitize_ln_impl<T>(                                                 \
        z, mask, ln_in_g, ln_in_b, x_norm, p, gid, sg_id, lane);                    \
}                                                                                   \
kernel void afm_trimul_proj_sg_##SFX(                                               \
    device const T* x_norm [[buffer(0)]],                                           \
    device const T* W_a [[buffer(1)]],                                              \
    device const T* W_ga [[buffer(2)]],                                             \
    device const T* W_b [[buffer(3)]],                                              \
    device const T* W_gb [[buffer(4)]],                                             \
    device const float* mask [[buffer(5)]],                                         \
    device T* A_plane [[buffer(6)]],                                                \
    device T* B_plane [[buffer(7)]],                                                \
    constant AfmTriMulFullParamsGpu& p [[buffer(8)]],                               \
    uint3 gid [[threadgroup_position_in_grid]],                                     \
    uint tid [[thread_index_in_threadgroup]],                                       \
    uint sg_id [[simdgroup_index_in_threadgroup]])                                  \
{                                                                                   \
    threadgroup float tg_X[64u * 36u];                                              \
    threadgroup float tg_W0[32u * 36u];                                             \
    threadgroup float tg_W1[32u * 36u];                                             \
    afm_trimul_proj_sg_impl<T>(                                                     \
        x_norm, W_a, W_ga, W_b, W_gb, mask, A_plane, B_plane,                       \
        tg_X, tg_W0, tg_W1, p, gid, tid, sg_id);                                    \
}                                                                                   \
kernel void afm_trimul_contract_sg_##SFX(                                           \
    device const T* A_plane [[buffer(0)]],                                          \
    device const T* B_plane [[buffer(1)]],                                          \
    device T* Y_plane [[buffer(2)]],                                                \
    constant AfmTriMulFullParamsGpu& p [[buffer(3)]],                               \
    uint3 gid [[threadgroup_position_in_grid]],                                     \
    uint tid [[thread_index_in_threadgroup]],                                       \
    uint sg_id [[simdgroup_index_in_threadgroup]])                                  \
{                                                                                   \
    threadgroup float tg_buf[4480u];                                                \
    afm_trimul_contract_sg_impl<T>(                                                 \
        A_plane, B_plane, Y_plane, tg_buf, p, gid, tid, sg_id);                     \
}                                                                                   \
kernel void afm_trimul_plane_ln_##SFX(                                              \
    device const T* Y_plane [[buffer(0)]],                                          \
    device const float* ln_out_g [[buffer(1)]],                                     \
    device const float* ln_out_b [[buffer(2)]],                                     \
    device T* Y_ln [[buffer(3)]],                                                   \
    constant AfmTriMulFullParamsGpu& p [[buffer(4)]],                               \
    uint3 gid [[threadgroup_position_in_grid]],                                     \
    uint sg_id [[simdgroup_index_in_threadgroup]],                                  \
    uint lane [[thread_index_in_simdgroup]])                                        \
{                                                                                   \
    threadgroup float tg_stat[4u * 32u];                                            \
    threadgroup float row_mean[32u];                                                \
    threadgroup float row_inv[32u];                                                 \
    threadgroup T tg_tr[32u * 33u];                                                 \
    afm_trimul_plane_ln_impl<T>(                                                    \
        Y_plane, ln_out_g, ln_out_b, Y_ln,                                          \
        tg_stat, row_mean, row_inv, tg_tr, p, gid, sg_id, lane);                    \
}                                                                                   \
kernel void afm_trimul_out_sg_##SFX(                                                \
    device const T* Y_ln [[buffer(0)]],                                             \
    device const T* x_norm [[buffer(1)]],                                           \
    device const T* W_out [[buffer(2)]],                                            \
    device const T* W_g [[buffer(3)]],                                              \
    device const T* z_res [[buffer(4)]],                                            \
    device T* out [[buffer(5)]],                                                    \
    constant AfmTriMulFullParamsGpu& p [[buffer(6)]],                               \
    uint3 gid [[threadgroup_position_in_grid]],                                     \
    uint tid [[thread_index_in_threadgroup]],                                       \
    uint sg_id [[simdgroup_index_in_threadgroup]])                                  \
{                                                                                   \
    threadgroup float tg_buf[4480u];                                                \
    afm_trimul_out_sg_impl<T>(                                                      \
        Y_ln, x_norm, W_out, W_g, z_res, out, tg_buf, p, gid, tid, sg_id);          \
}

DEFINE_AFM_TRIMUL_SG_KERNELS(bf16, bfloat)
DEFINE_AFM_TRIMUL_SG_KERNELS(f16, half)
DEFINE_AFM_TRIMUL_SG_KERNELS(f32, float)
