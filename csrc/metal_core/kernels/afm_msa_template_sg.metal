// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 3A — Portable MSL 3.1 (Apple7+ M1-M5) kernels for MSA Module &
// Template Pair Stack. Supports BF16, FP16, and FP32 with exact FP32 math,
// two-pass FP32 LayerNorm, strict 0 * NaN mask sanitization, and static
// threadgroup memory strictly <= 13,440 B (<< 28 KiB).
//
// 100% self-contained MSL 3.1 (`-std=metal3.1`, zero Metal 4 / MPP headers).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ---------------------------------------------------------------------------
// ABI parameter structs (byte-for-byte identical to afm_metal_msa.mm)
// ---------------------------------------------------------------------------
struct AfmOpmContractParamsGpu {
    uint32_t Ma;
    uint32_t Nb;
    uint32_t R;
    uint32_t accum;
};
static_assert(sizeof(AfmOpmContractParamsGpu) == 16u, "AfmOpmContractParamsGpu must be 16 bytes");

struct AfmOpmGatherParamsGpu {
    uint32_t B;
    uint32_t S;
    uint32_t L;
    uint32_t C;
    uint32_t b;
    uint32_t s0;
    uint32_t R;
    uint32_t t0;
    uint32_t T_len;
    uint32_t flags; // bit0: HAS_LN, bit1: HAS_LN_BIAS, bit2: MASK_MSA, bit3: MASK_SEQ
    float    eps;
    uint32_t pad0;
};
static_assert(sizeof(AfmOpmGatherParamsGpu) == 48u, "AfmOpmGatherParamsGpu must be 48 bytes");

struct AfmOpmDenomParamsGpu {
    uint32_t S;
    uint32_t L;
    uint32_t b;
    uint32_t s0;
    uint32_t R;
    uint32_t i0;
    uint32_t i_cur;
    uint32_t j0;
    uint32_t j_cur;
    uint32_t accum;
    float    opm_eps;
    float    inv_jc;
};
static_assert(sizeof(AfmOpmDenomParamsGpu) == 48u, "AfmOpmDenomParamsGpu must be 48 bytes");

struct AfmOpmPostParamsGpu {
    uint32_t L;
    uint32_t C_o;
    uint32_t C_z;
    uint32_t b;
    uint32_t i0;
    uint32_t i_cur;
    uint32_t j0;
    uint32_t j_cur;
    uint32_t flags; // bit0: HAS_MSA_MASK, bit1: HAS_PAIR_MASK, bit2: HAS_BOUT, bit3: BIAS_AFTER_MEAN, bit4: ADD_RESIDUAL
    float    const_denom;
    float    inv_jc;
    float    inv_co;
    float    inv_co2;
    float    inv_cz;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(AfmOpmPostParamsGpu) == 64u, "AfmOpmPostParamsGpu must be 64 bytes");

struct AfmPwaContractParamsGpu {
    uint32_t L;
    uint32_t R;
    uint32_t H;
    uint32_t D;
    uint32_t N;
    uint32_t HD;
    float    inv_D;
    uint32_t pad0;
};
static_assert(sizeof(AfmPwaContractParamsGpu) == 32u, "AfmPwaContractParamsGpu must be 32 bytes");

struct AfmPwaPairParamsGpu {
    uint32_t L;
    uint32_t C_z;
    uint32_t H;
    uint32_t b;
    uint32_t i0;
    uint32_t i_cur;
    uint32_t flags; // bit0: HAS_LN, bit1: HAS_LN_BIAS, bit2: HAS_SEQ_MASK, bit3: HAS_PAIR_MASK
    float    eps;
};
static_assert(sizeof(AfmPwaPairParamsGpu) == 32u, "AfmPwaPairParamsGpu must be 32 bytes");

struct AfmPwaPackParamsGpu {
    uint32_t L;
    uint32_t R;
    uint32_t H;
    uint32_t D;
    uint32_t b;
    uint32_t has_seq_mask;
    float    inv_D;
    float    inv_H;
    float    inv_L;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(AfmPwaPackParamsGpu) == 48u, "AfmPwaPackParamsGpu must be 48 bytes");

struct AfmMsaAttnParamsGpu {
    uint32_t B;
    uint32_t S;
    uint32_t L;
    uint32_t H;
    uint32_t D;
    uint32_t flags; // bit0: COL, bit1: HAS_BIAS, bit2: BIAS_BHLH, bit3: HAS_MASK, bit4: HAS_GATE, bit5: WRITE_LSE
    float    scale;
    uint32_t pad0;
};
static_assert(sizeof(AfmMsaAttnParamsGpu) == 32u, "AfmMsaAttnParamsGpu must be 32 bytes");

struct AfmTmplTailParamsGpu {
    uint32_t L;
    uint32_t C_t;
    uint32_t b;
    uint32_t N_tmpl;
    uint32_t t_idx;
    uint32_t flags; // bit0: HAS_LN, bit1: HAS_LN_BIAS, bit2: HAS_PAIR_MASK, bit3: HAS_TMPL_MASK, bit4: ACCUM
    float    eps;
    float    inv_denom;
    float    inv_ct;
    uint32_t pad0;
};
static_assert(sizeof(AfmTmplTailParamsGpu) == 40u, "AfmTmplTailParamsGpu must be 40 bytes");

constant float kMsaLog2e = 1.4426950408889634f;
constant float kMsaLn2   = 0.6931471805599453f;

inline float afm_msa_sg_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

inline uint afm_msa_sg_udiv_inv(uint n, uint d, float inv_d) {
    if (n < 16777216u && d < 16777216u && d > 0u) {
        uint q = uint(float(n) * inv_d);
        while (q * d > n) --q;
        while (n - q * d >= d) ++q;
        return q;
    }
    return (d > 0u) ? (n / d) : 0u;
}

inline uint afm_msa_sg_udiv(uint n, uint d) {
    return afm_msa_sg_udiv_inv(n, d, (d > 0u) ? (1.0f / float(d)) : 0.0f);
}

// ---------------------------------------------------------------------------
// 1. OPM Gather + 0*NaN Mask Sanitize + Exact Two-Pass FP32 LayerNorm
//    Grid: ((R * T_len + 3) / 4, 1, 1), TG: (128, 1, 1) — 4 rows/TG, 1 sg/row
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_opm_gather_ln_impl(
    device const T* m_in,
    device const float* mask_ptr,
    device const float* ln_g,
    device const float* ln_b,
    device T* out_chunk,
    constant AfmOpmGatherParamsGpu& p,
    uint3 gid,
    uint sg,
    uint lane)
{
    const uint total_rows = p.R * p.T_len;
    const uint row = gid.x * 4u + sg;
    if (row >= total_rows || p.C == 0u || p.T_len == 0u) return;

    const uint r = afm_msa_sg_udiv(row, p.T_len);
    const uint tl = row - r * p.T_len;
    const uint s_abs = p.s0 + r;
    const uint t_abs = p.t0 + tl;

    const bool mask_msa = (p.flags & (1u << 2)) != 0u;
    const bool mask_seq = (p.flags & (1u << 3)) != 0u;
    bool active = true;
    if (mask_msa) {
        const ulong midx = (ulong(p.b) * ulong(p.S) + ulong(s_abs)) * ulong(p.L) + ulong(t_abs);
        active = (mask_ptr[midx] > 0.0f);
    } else if (mask_seq) {
        const ulong midx = ulong(p.b) * ulong(p.L) + ulong(t_abs);
        active = (mask_ptr[midx] > 0.0f);
    }

    device T* dst = out_chunk + ulong(row) * ulong(p.C);
    if (!active) {
        for (uint c = lane; c < p.C; c += 32u) dst[c] = T(0.0f);
        return;
    }

    const ulong srow = ((ulong(p.b) * ulong(p.S) + ulong(s_abs)) * ulong(p.L) + ulong(t_abs)) * ulong(p.C);
    device const T* src = m_in + srow;

    const bool has_ln = (p.flags & (1u << 0)) != 0u;
    if (!has_ln) {
        for (uint c = lane; c < p.C; c += 32u) dst[c] = src[c];
        return;
    }

    const bool has_bias = (p.flags & (1u << 1)) != 0u;
    float sum = 0.0f;
    for (uint c = lane; c < p.C; c += 32u) sum += float(src[c]);
    const float mean = simd_sum(sum) / float(p.C);

    float var_sum = 0.0f;
    for (uint c = lane; c < p.C; c += 32u) {
        const float d = float(src[c]) - mean;
        var_sum += d * d;
    }
    const float inv_std = rsqrt(simd_sum(var_sum) / float(p.C) + p.eps);

    for (uint c = lane; c < p.C; c += 32u) {
        float y = (float(src[c]) - mean) * inv_std * ln_g[c];
        if (has_bias) y += ln_b[c];
        dst[c] = T(y);
    }
}

// ---------------------------------------------------------------------------
// 2. OPM Mask + Transpose Pack: proj[R, T_len, C_o] -> pack[T_len * C_o, R]
//    Grid: ((R * T_len * C_o + 255) / 256, 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_opm_mask_pack_impl(
    device const T* proj,
    device const float* msa_mask,
    device T* pack_out,
    constant AfmOpmGatherParamsGpu& p,
    uint tid)
{
    const ulong total = ulong(p.R) * ulong(p.T_len) * ulong(p.C);
    if (ulong(tid) >= total || p.C == 0u || p.T_len == 0u) return;

    const uint tc = p.T_len * p.C;
    const uint r = afm_msa_sg_udiv(tid, tc);
    const uint rem = tid - r * tc;
    const uint tl = afm_msa_sg_udiv(rem, p.C);
    const uint c = rem - tl * p.C;

    const bool mask_msa = (p.flags & (1u << 2)) != 0u;
    const float mv = mask_msa
        ? msa_mask[(ulong(p.b) * ulong(p.S) + ulong(p.s0 + r)) * ulong(p.L) + ulong(p.t0 + tl)]
        : 1.0f;
    const ulong dst_idx = (ulong(tl) * ulong(p.C) + ulong(c)) * ulong(p.R) + ulong(r);
    pack_out[dst_idx] = (mv == 0.0f) ? T(0.0f) : T(float(proj[tid]) * mv);
}

// ---------------------------------------------------------------------------
// 3. OPM Denominator Accumulator (FP32)
//    denom[il * j_cur + jl] += sum_r mask[b, s0+r, i0+il] * mask[b, s0+r, j0+jl]
//    Grid: ((i_cur * j_cur + 127) / 128, 1, 1), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void afm_opm_denom_accum_f32(
    device const float* msa_mask [[buffer(0)]],
    device float* denom [[buffer(1)]],
    constant AfmOpmDenomParamsGpu& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    const uint total = p.i_cur * p.j_cur;
    if (tid >= total || p.j_cur == 0u) return;
    const uint il = afm_msa_sg_udiv_inv(tid, p.j_cur, p.inv_jc);
    const uint jl = tid - il * p.j_cur;
    const uint i_abs = p.i0 + il;
    const uint j_abs = p.j0 + jl;
    const ulong b_off = ulong(p.b) * ulong(p.S) * ulong(p.L);
    const ulong L64 = ulong(p.L);
    float acc = (p.accum != 0u) ? denom[tid] : p.opm_eps;
    for (uint r = 0u; r < p.R; ++r) {
        const ulong row_base = b_off + ulong(p.s0 + r) * L64;
        acc += msa_mask[row_base + ulong(i_abs)] * msa_mask[row_base + ulong(j_abs)];
    }
    denom[tid] = acc;
}

// ---------------------------------------------------------------------------
// 4. OPM Portable SG Contraction (BM=32, BN=32, BK=16, 4 sg, TG mem = 5 KiB)
//    p_raw[Ma, Nb] = (accum ? p_raw : 0) + a_pack[Ma, R] @ b_pack[Nb, R]^T
//    Grid: ((Nb + 31) / 32, (Ma + 31) / 32, 1), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_opm_contract_sg_impl(
    device const T* a_pack,
    device const T* b_pack,
    device float* p_raw,
    constant AfmOpmContractParamsGpu& p,
    uint2 gid,
    uint tid,
    uint sg_id,
    threadgroup float* tg_A,
    threadgroup float* tg_B)
{
    const uint row0 = gid.y * 32u;
    const uint col0 = gid.x * 32u;
    if (row0 >= p.Ma || col0 >= p.Nb) return;

    const uint sg_m = (sg_id >> 1u) * 16u;
    const uint sg_n = (sg_id & 1u) * 16u;
    constexpr uint STRIDE = 20u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const ulong R64 = ulong(p.R);
    for (uint k0 = 0u; k0 < p.R; k0 += 16u) {
        for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint m = idx >> 4u;
            const uint k = idx & 15u;
            const uint gr = row0 + m;
            const uint gc = col0 + m;
            const uint gk = k0 + k;
            tg_A[m * STRIDE + k] = (gr < p.Ma && gk < p.R) ? float(a_pack[ulong(gr) * R64 + ulong(gk)]) : 0.0f;
            tg_B[m * STRIDE + k] = (gc < p.Nb && gk < p.R) ? float(b_pack[ulong(gc) * R64 + ulong(gk)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint kt = 0u; kt < 2u; ++kt) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, tg_A + (sg_m + 0u) * STRIDE + kt * 8u, STRIDE);
            simdgroup_load(a1, tg_A + (sg_m + 8u) * STRIDE + kt * 8u, STRIDE);
            simdgroup_load(b0, tg_B + (sg_n + 0u) * STRIDE + kt * 8u, STRIDE, ulong2(0, 0), true);
            simdgroup_load(b1, tg_B + (sg_n + 8u) * STRIDE + kt * 8u, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write back through contiguous tg_A[0..1023] (caller passes single tg_buf[1280]).
    threadgroup float* tg_C = tg_A;
    simdgroup_store(c00, tg_C + (sg_m + 0u) * 32u + sg_n + 0u, 32u);
    simdgroup_store(c01, tg_C + (sg_m + 0u) * 32u + sg_n + 8u, 32u);
    simdgroup_store(c10, tg_C + (sg_m + 8u) * 32u + sg_n + 0u, 32u);
    simdgroup_store(c11, tg_C + (sg_m + 8u) * 32u + sg_n + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool do_accum = (p.accum != 0u);
    const ulong nb64 = ulong(p.Nb);
    for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint m = idx >> 5u;
        const uint n = idx & 31u;
        const uint gr = row0 + m;
        const uint gc = col0 + n;
        if (gr < p.Ma && gc < p.Nb) {
            const ulong oidx = ulong(gr) * nb64 + ulong(gc);
            p_raw[oidx] = do_accum ? (p_raw[oidx] + tg_C[idx]) : tg_C[idx];
        }
    }
}

// ---------------------------------------------------------------------------
// 5. OPM Reorder + Scale: p_raw[i_cur*C_o, j_cur*C_o] -> p_flat[i_cur*j_cur, C_o*C_o]
//    Divides by denom in FP32 before casting to T to prevent FP16 overflow for large S.
//    Grid: ((i_cur * j_cur * C_o * C_o + 255) / 256, 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_opm_reorder_scale_impl(
    device const float* p_raw,
    device const float* denom,
    device T* p_flat,
    constant AfmOpmPostParamsGpu& p,
    uint tid)
{
    const uint co2 = p.C_o * p.C_o;
    const ulong total = ulong(p.i_cur) * ulong(p.j_cur) * ulong(co2);
    if (ulong(tid) >= total || p.j_cur == 0u || p.C_o == 0u) return;

    const uint pair = afm_msa_sg_udiv_inv(tid, co2, p.inv_co2);
    const uint cc = tid - pair * co2;
    const uint il = afm_msa_sg_udiv_inv(pair, p.j_cur, p.inv_jc);
    const uint jl = pair - il * p.j_cur;
    const uint c1 = afm_msa_sg_udiv_inv(cc, p.C_o, p.inv_co);
    const uint c2 = cc - c1 * p.C_o;

    const bool has_msa_mask = (p.flags & (1u << 0)) != 0u;
    const float d = has_msa_mask ? denom[pair] : p.const_denom;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const ulong src_idx = (ulong(il) * ulong(p.C_o) + ulong(c1)) * (ulong(p.j_cur) * ulong(p.C_o)) +
                          (ulong(jl) * ulong(p.C_o) + ulong(c2));
    p_flat[tid] = T(p_raw[src_idx] * inv_d);
}

// ---------------------------------------------------------------------------
// 6. OPM Writeback: delta_z + optional b_out (AF2 vs AF3) + pair_mask + residual
//    Grid: ((i_cur * j_cur * C_z + 255) / 256, 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_opm_writeback_impl(
    device const T* delta_z,
    device const float* denom,
    device const T* b_out,
    device const float* pair_mask,
    device T* z_out,
    constant AfmOpmPostParamsGpu& p,
    uint tid)
{
    const ulong total = ulong(p.i_cur) * ulong(p.j_cur) * ulong(p.C_z);
    if (ulong(tid) >= total || p.j_cur == 0u || p.C_z == 0u) return;

    const uint pair = afm_msa_sg_udiv_inv(tid, p.C_z, p.inv_cz);
    const uint c = tid - pair * p.C_z;
    const uint il = afm_msa_sg_udiv_inv(pair, p.j_cur, p.inv_jc);
    const uint jl = pair - il * p.j_cur;
    const uint i_abs = p.i0 + il;
    const uint j_abs = p.j0 + jl;

    const bool has_msa_mask    = (p.flags & (1u << 0)) != 0u;
    const bool has_pair_mask   = (p.flags & (1u << 1)) != 0u;
    const bool has_bout        = (p.flags & (1u << 2)) != 0u;
    const bool bias_after_mean = (p.flags & (1u << 3)) != 0u;
    const bool add_res         = (p.flags & (1u << 4)) != 0u;

    const ulong L64 = ulong(p.L);
    const ulong ij_abs = (ulong(p.b) * L64 + ulong(i_abs)) * L64 + ulong(j_abs);
    const ulong z_idx = ij_abs * ulong(p.C_z) + ulong(c);

    if (has_pair_mask && !(pair_mask[ij_abs] > 0.0f)) {
        if (!add_res) z_out[z_idx] = T(0.0f);
        return;
    }

    const float d = has_msa_mask ? denom[pair] : p.const_denom;
    float upd = 0.0f;
    if (d > 0.0f) {
        upd = float(delta_z[tid]);
        if (has_bout) {
            const float bs = bias_after_mean ? 1.0f : (1.0f / d);
            upd += float(b_out[c]) * bs;
        }
    }
    if (add_res) upd += float(z_out[z_idx]);
    z_out[z_idx] = T(upd);
}

// ---------------------------------------------------------------------------
// 7. PWA Pair Sanitize + Two-Pass FP32 LayerNorm (chunked over i0..i0+i_cur)
//    Grid: ((i_cur * L + 3) / 4, 1, 1), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_pwa_pair_ln_impl(
    device const T* z,
    device const float* seq_mask,
    device const float* pair_mask,
    device const float* ln_g,
    device const float* ln_b,
    device T* z_ln_out,
    constant AfmPwaPairParamsGpu& p,
    uint3 gid,
    uint sg,
    uint lane)
{
    const uint total_rows = p.i_cur * p.L;
    const uint row = gid.x * 4u + sg;
    if (row >= total_rows || p.L == 0u || p.C_z == 0u) return;

    const uint il = afm_msa_sg_udiv(row, p.L);
    const uint j = row - il * p.L;
    const uint i_abs = p.i0 + il;
    const ulong L64 = ulong(p.L);
    const ulong ij_abs = (ulong(p.b) * L64 + ulong(i_abs)) * L64 + ulong(j);

    const bool has_seq_mask  = (p.flags & (1u << 2)) != 0u;
    const bool has_pair_mask = (p.flags & (1u << 3)) != 0u;
    bool active = true;
    if (has_seq_mask)  active = active && (seq_mask[ulong(p.b) * L64 + ulong(j)] > 0.0f);
    if (has_pair_mask) active = active && (pair_mask[ij_abs] > 0.0f);

    device T* dst = z_ln_out + ulong(row) * ulong(p.C_z);
    if (!active) {
        for (uint c = lane; c < p.C_z; c += 32u) dst[c] = T(0.0f);
        return;
    }

    device const T* src = z + ij_abs * ulong(p.C_z);
    const bool has_ln = (p.flags & (1u << 0)) != 0u;
    if (!has_ln) {
        for (uint c = lane; c < p.C_z; c += 32u) dst[c] = src[c];
        return;
    }

    const bool has_bias = (p.flags & (1u << 1)) != 0u;
    float sum = 0.0f;
    for (uint c = lane; c < p.C_z; c += 32u) sum += float(src[c]);
    const float mean = simd_sum(sum) / float(p.C_z);

    float var_sum = 0.0f;
    for (uint c = lane; c < p.C_z; c += 32u) {
        const float d = float(src[c]) - mean;
        var_sum += d * d;
    }
    const float inv_std = rsqrt(simd_sum(var_sum) / float(p.C_z) + p.eps);

    for (uint c = lane; c < p.C_z; c += 32u) {
        float y = (float(src[c]) - mean) * inv_std * ln_g[c];
        if (has_bias) y += ln_b[c];
        dst[c] = T(y);
    }
}

// ---------------------------------------------------------------------------
// 8. PWA Exact Two-Pass Softmax: bias[i_cur * L, H] -> weights[H, L, L]
//    Grid: (i_cur, H, 1), TG: (128, 1, 1) — TG mem: 16 B
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_pwa_softmax_impl(
    device const T* bias,
    device const float* seq_mask,
    device const float* pair_mask,
    device T* weights,
    constant AfmPwaPairParamsGpu& p,
    uint2 gid,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup float* red)
{
    const uint il = gid.x;
    const uint h = gid.y;
    if (il >= p.i_cur || h >= p.H || p.L == 0u) return;

    const uint i_abs = p.i0 + il;
    const ulong L64 = ulong(p.L);
    const ulong H64 = ulong(p.H);
    const bool has_seq_mask  = (p.flags & (1u << 2)) != 0u;
    const bool has_pair_mask = (p.flags & (1u << 3)) != 0u;
    const ulong seq_base = ulong(p.b) * L64;
    const ulong pm_row = (ulong(p.b) * L64 + ulong(i_abs)) * L64;
    const ulong bias_row = ulong(il) * L64 * H64 + ulong(h);
    device T* w_row = weights + (ulong(h) * L64 + ulong(i_abs)) * L64;

    float local_max = -INFINITY;
    for (uint j = tid; j < p.L; j += 128u) {
        bool ok = true;
        if (has_seq_mask)  ok = ok && (seq_mask[seq_base + ulong(j)] > 0.0f);
        if (has_pair_mask) ok = ok && (pair_mask[pm_row + ulong(j)] > 0.0f);
        if (ok) local_max = max(local_max, float(bias[bias_row + ulong(j) * H64]));
    }
    float smax = simd_max(local_max);
    if (lane == 0u) red[sg_id] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 4u) ? red[lane] : -INFINITY;
        v = simd_max(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_max == -INFINITY) {
        for (uint j = tid; j < p.L; j += 128u) w_row[j] = T(0.0f);
        return;
    }

    float local_sum = 0.0f;
    for (uint j = tid; j < p.L; j += 128u) {
        bool ok = true;
        if (has_seq_mask)  ok = ok && (seq_mask[seq_base + ulong(j)] > 0.0f);
        if (has_pair_mask) ok = ok && (pair_mask[pm_row + ulong(j)] > 0.0f);
        if (ok) {
            const float bv = float(bias[bias_row + ulong(j) * H64]);
            local_sum += exp(bv - row_max);
        }
    }
    float ssum = simd_sum(local_sum);
    if (lane == 0u) red[sg_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 4u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_sum = red[0];
    const float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

    for (uint j = tid; j < p.L; j += 128u) {
        bool ok = true;
        if (has_seq_mask)  ok = ok && (seq_mask[seq_base + ulong(j)] > 0.0f);
        if (has_pair_mask) ok = ok && (pair_mask[pm_row + ulong(j)] > 0.0f);
        if (ok && row_sum > 0.0f) {
            const float bv = float(bias[bias_row + ulong(j) * H64]);
            w_row[j] = T(exp(bv - row_max) * inv_sum);
        } else {
            w_row[j] = T(0.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// 9. PWA Pack V: v[R, L, H, D] -> v_pack[H, L, R * D] (0*NaN seq_mask safe)
//    Grid: ((R * L * H * D + 255) / 256, 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_pwa_pack_v_impl(
    device const T* v_in,
    device const float* seq_mask,
    device T* v_pack,
    constant AfmPwaPackParamsGpu& p,
    uint tid)
{
    const uint HD = p.H * p.D;
    const uint LHD = p.L * HD;
    const ulong total = ulong(p.R) * ulong(LHD);
    if (ulong(tid) >= total || p.D == 0u || p.H == 0u || p.L == 0u) return;

    const uint q0 = afm_msa_sg_udiv_inv(tid, p.D, p.inv_D);
    const uint d = tid - q0 * p.D;
    const uint q1 = afm_msa_sg_udiv_inv(q0, p.H, p.inv_H);
    const uint h = q0 - q1 * p.H;
    const uint r = afm_msa_sg_udiv_inv(q1, p.L, p.inv_L);
    const uint j = q1 - r * p.L;

    const ulong N64 = ulong(p.R) * ulong(p.D);
    const ulong dst_idx = (ulong(h) * ulong(p.L) + ulong(j)) * N64 + ulong(r) * ulong(p.D) + ulong(d);
    if (p.has_seq_mask != 0u && !(seq_mask[ulong(p.b) * ulong(p.L) + ulong(j)] > 0.0f)) {
        v_pack[dst_idx] = T(0.0f);
    } else {
        v_pack[dst_idx] = v_in[tid];
    }
}

// ---------------------------------------------------------------------------
// 10. PWA Portable SG Contraction + Sigmoid Gate Scatter (TG mem = 4.75 KiB)
//     Grid: ((N + 31) / 32, (L + 31) / 32, H), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_pwa_contract_sg_impl(
    device const T* weights,
    device const T* v_pack,
    device const T* gate,
    device T* o_buf,
    constant AfmPwaContractParamsGpu& p,
    uint3 gid,
    uint tid,
    uint sg_id,
    threadgroup float* tg_W,
    threadgroup float* tg_V)
{
    const uint h = gid.z;
    if (p.L == 0u || p.R == 0u || p.D == 0u || h >= p.H) return;
    const uint row0 = gid.y * 32u;
    const uint col0 = gid.x * 32u;
    if (row0 >= p.L || col0 >= p.N) return;

    const uint sg_m = (sg_id >> 1u) * 16u;
    const uint sg_n = (sg_id & 1u) * 16u;
    constexpr uint W_STRIDE = 20u;
    constexpr uint V_STRIDE = 36u;

    const ulong L64 = ulong(p.L);
    const ulong N64 = ulong(p.N);
    const ulong HD64 = ulong(p.HD);
    const ulong h_d_off = ulong(h) * ulong(p.D);
    device const T* W_h = weights + ulong(h) * L64 * L64;
    device const T* V_h = v_pack + ulong(h) * L64 * N64;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.L; k0 += 16u) {
        for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint m = idx >> 4u;
            const uint k = idx & 15u;
            const uint gi = row0 + m;
            const uint gj = k0 + k;
            tg_W[m * W_STRIDE + k] = (gi < p.L && gj < p.L) ? float(W_h[ulong(gi) * L64 + ulong(gj)]) : 0.0f;

            const uint vk = idx >> 5u;
            const uint vn = idx & 31u;
            const uint vj = k0 + vk;
            const uint vrd = col0 + vn;
            tg_V[vk * V_STRIDE + vn] = (vj < p.L && vrd < p.N) ? float(V_h[ulong(vj) * N64 + ulong(vrd)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint kt = 0u; kt < 2u; ++kt) {
            simdgroup_float8x8 w0, w1, v0, v1;
            simdgroup_load(w0, tg_W + (sg_m + 0u) * W_STRIDE + kt * 8u, W_STRIDE);
            simdgroup_load(w1, tg_W + (sg_m + 8u) * W_STRIDE + kt * 8u, W_STRIDE);
            simdgroup_load(v0, tg_V + (kt * 8u) * V_STRIDE + sg_n + 0u, V_STRIDE);
            simdgroup_load(v1, tg_V + (kt * 8u) * V_STRIDE + sg_n + 8u, V_STRIDE);
            simdgroup_multiply_accumulate(c00, w0, v0, c00);
            simdgroup_multiply_accumulate(c01, w0, v1, c01);
            simdgroup_multiply_accumulate(c10, w1, v0, c10);
            simdgroup_multiply_accumulate(c11, w1, v1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Caller passes single contiguous tg_buf[1216] so tg_C[0..1023] is always in bounds.
    threadgroup float* tg_C = tg_W;
    simdgroup_store(c00, tg_C + (sg_m + 0u) * 32u + sg_n + 0u, 32u);
    simdgroup_store(c01, tg_C + (sg_m + 0u) * 32u + sg_n + 8u, 32u);
    simdgroup_store(c10, tg_C + (sg_m + 8u) * 32u + sg_n + 0u, 32u);
    simdgroup_store(c11, tg_C + (sg_m + 8u) * 32u + sg_n + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint m = idx >> 5u;
        const uint n = idx & 31u;
        const uint i = row0 + m;
        const uint rd = col0 + n;
        if (i < p.L && rd < p.N) {
            const uint r = afm_msa_sg_udiv_inv(rd, p.D, p.inv_D);
            const uint d = rd - r * p.D;
            const ulong o_idx = (ulong(r) * L64 + ulong(i)) * HD64 + h_d_off + ulong(d);
            const float val = tg_C[idx];
            o_buf[o_idx] = (val == 0.0f) ? T(0.0f) : T(val * afm_msa_sg_sigmoid(float(gate[o_idx])));
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Portable SG FlashAttention for MSA Row Attn (+pair bias) & Strided Col Attn
//     TG mem: 13,440 B (13.125 KiB <= 28 KiB), supports D <= 128
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_msa_sg_stage_tile(
    device const T* src,
    threadgroup float* kv_tg,
    uint base_row,
    uint d_off,
    uint kv_ld,
    uint seq_len,
    uint D,
    ulong line_base,
    ulong seq_stride,
    threadgroup const uint* k_active_tg,
    uint tid)
{
    const uint total = 32u * kv_ld;
    const uint ld_mask = kv_ld - 1u;
    for (uint idx = tid; idx < total; idx += 128u) {
        const uint r = idx / kv_ld;
        const uint c = idx & ld_mask;
        const uint row = base_row + r;
        const uint d = d_off + c;
        const bool active = (k_active_tg != nullptr) ? (k_active_tg[r] != 0u) : (row < seq_len);
        if (active && d < D) {
            kv_tg[idx] = float(src[line_base + ulong(row) * seq_stride + ulong(d)]);
        } else {
            kv_tg[idx] = 0.0f;
        }
    }
}

template <typename T>
inline void afm_msa_sg_softmax_inplace(
    threadgroup float* p_sg,
    threadgroup float* diag_sg,
    thread float (&m_i)[8],
    thread float (&l_i)[8],
    thread bool& need_rescale,
    device const T* pair_bias,
    ulong bias_base,
    ulong bias_q_stride,
    ulong bias_k_stride,
    uint  q_sg,
    uint  k0,
    uint  seq_len,
    float scale_log2e,
    bool  has_bias,
    threadgroup const uint* k_active_tg,
    uint  lane)
{
    const uint kj = k0 + lane;
    const bool k_ok = (k_active_tg[lane] != 0u);
    need_rescale = false;

    _Pragma("clang loop unroll(full)")
    for (uint ql = 0u; ql < 8u; ++ql) {
        threadgroup float* p_row = p_sg + ql * 32u;
        const uint q_idx = q_sg + ql;
        float score = -INFINITY;
        if (q_idx < seq_len && k_ok) {
            score = p_row[lane] * scale_log2e;
            if (has_bias) {
                const ulong boff = bias_base + ulong(q_idx) * bias_q_stride + ulong(kj) * bias_k_stride;
                score += float(pair_bias[boff]) * kMsaLog2e;
            }
        }
        const float m_tile = simd_max(score);
        if (m_tile > -INFINITY) {
            const float m_prev = m_i[ql];
            const float m_new = max(m_prev, m_tile);
            const float alpha = (m_prev == -INFINITY) ? 0.0f : exp2(m_prev - m_new);
            const float pw = (score > -INFINITY) ? exp2(score - m_new) : 0.0f;
            const float tile_sum = simd_sum(pw);
            l_i[ql] = l_i[ql] * alpha + tile_sum;
            m_i[ql] = m_new;
            p_row[lane] = pw;
            if (lane == 0u) diag_sg[ql * 9u] = alpha;
            if (alpha != 1.0f) need_rescale = true;
        } else {
            p_row[lane] = 0.0f;
            if (lane == 0u) diag_sg[ql * 9u] = 1.0f;
        }
    }
}

template <typename T>
inline void afm_msa_sg_write_out_strip(
    thread simdgroup_float8x8& o0,
    thread simdgroup_float8x8& o1,
    thread simdgroup_float8x8& o2,
    thread simdgroup_float8x8& o3,
    threadgroup float* p_sg,
    thread const float (&l_i)[8],
    device const T* gate,
    device T* out,
    ulong line_base,
    ulong seq_stride,
    uint  q_sg,
    uint  d_strip,
    uint  seq_len,
    uint  D,
    bool  has_gate,
    uint  lane)
{
    simdgroup_store(o0, p_sg + 0u,  32u);
    simdgroup_store(o1, p_sg + 8u,  32u);
    simdgroup_store(o2, p_sg + 16u, 32u);
    simdgroup_store(o3, p_sg + 24u, 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint d = d_strip + lane;
    if (d < D) {
        _Pragma("clang loop unroll(full)")
        for (uint ql = 0u; ql < 8u; ++ql) {
            const uint q_idx = q_sg + ql;
            if (q_idx < seq_len) {
                const ulong off = line_base + ulong(q_idx) * seq_stride + ulong(d);
                const float li = l_i[ql];
                if (li > 0.0f) {
                    float val = p_sg[ql * 32u + lane] / li;
                    if (has_gate) val *= afm_msa_sg_sigmoid(float(gate[off]));
                    out[off] = T(val);
                } else {
                    out[off] = T(0.0f);
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

inline void afm_msa_sg_write_lse(
    device float* lse_out,
    ulong lse_line_base,
    ulong lse_seq_stride,
    uint  q_sg,
    uint  seq_len,
    thread const float (&m_i)[8],
    thread const float (&l_i)[8],
    uint  lane)
{
    _Pragma("clang loop unroll(full)")
    for (uint ql = 0u; ql < 8u; ++ql) {
        if (lane == ql) {
            const uint q_idx = q_sg + ql;
            if (q_idx < seq_len) {
                const float li = l_i[ql];
                const float mi = m_i[ql];
                lse_out[lse_line_base + ulong(q_idx) * lse_seq_stride] =
                    (li > 0.0f) ? (mi * kMsaLn2 + log(li)) : -INFINITY;
            }
        }
    }
}

template <typename T>
inline void afm_msa_attn_sg_le64(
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
    threadgroup float* kv_tg,
    threadgroup float* p_tg,
    threadgroup float* diag_tg,
    threadgroup uint* k_active_tg)
{
    constexpr uint KV_LD = 64u;
    constexpr uint D_TILES = 8u;

    const float eff_scale = (scale != 0.0f) ? scale : rsqrt(float(D));
    const float scale_log2e = eff_scale * kMsaLog2e;
    const uint q_sg = q_base + sg_id * 8u;
    const bool sg_active = (q_sg < seq_len);

    threadgroup float* p_sg = p_tg + sg_id * 256u;
    threadgroup float* diag_sg = diag_tg + sg_id * 64u;

    for (uint i = tid; i < 4u * 64u; i += 128u) diag_tg[i] = 0.0f;

    afm_msa_sg_stage_tile<T>(q, kv_tg, q_base, 0u, KV_LD, seq_len, D, qkv_line_base, qkv_seq_stride, nullptr, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 q_frag[D_TILES];
    simdgroup_float8x8 o_acc[D_TILES];
    if (sg_active) {
        threadgroup float* q_sg_ptr = kv_tg + (sg_id * 8u) * KV_LD;
        _Pragma("clang loop unroll(full)")
        for (uint dt = 0u; dt < D_TILES; ++dt) {
            simdgroup_load(q_frag[dt], q_sg_ptr + dt * 8u, KV_LD);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint dt = 0u; dt < D_TILES; ++dt) {
        o_acc[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_i[8];
    float l_i[8];
    _Pragma("clang loop unroll(full)")
    for (uint ql = 0u; ql < 8u; ++ql) {
        m_i[ql] = -INFINITY;
        l_i[ql] = 0.0f;
    }

    for (uint k0 = 0u; k0 < seq_len; k0 += 32u) {
        if (tid < 32u) {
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
        for (uint i = 0u; i < 32u; ++i) any_active |= k_active_tg[i];

        if (any_active != 0u) {
            afm_msa_sg_stage_tile<T>(k, kv_tg, k0, 0u, KV_LD, seq_len, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                simdgroup_float8x8 s_acc[4];
                _Pragma("clang loop unroll(full)")
                for (uint kt = 0u; kt < 4u; ++kt) {
                    s_acc[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < D_TILES; ++dt) {
                        simdgroup_float8x8 k_mat;
                        simdgroup_load(k_mat, kv_tg + (kt * 8u) * KV_LD + dt * 8u, KV_LD, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s_acc[kt], q_frag[dt], k_mat, s_acc[kt]);
                    }
                    simdgroup_store(s_acc[kt], p_sg + kt * 8u, 32u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                bool need_rescale = false;
                afm_msa_sg_softmax_inplace<T>(
                    p_sg, diag_sg, m_i, l_i, need_rescale,
                    pair_bias, bias_base, bias_q_stride, bias_k_stride,
                    q_sg, k0, seq_len, scale_log2e, has_bias, k_active_tg, lane);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (need_rescale) {
                    simdgroup_float8x8 diag_a;
                    simdgroup_load(diag_a, diag_sg, 8u);
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < D_TILES; ++dt) {
                        simdgroup_float8x8 tmp;
                        simdgroup_multiply(tmp, diag_a, o_acc[dt]);
                        o_acc[dt] = tmp;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            afm_msa_sg_stage_tile<T>(v, kv_tg, k0, 0u, KV_LD, seq_len, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint kt = 0u; kt < 4u; ++kt) {
                    simdgroup_float8x8 p_mat;
                    simdgroup_load(p_mat, p_sg + kt * 8u, 32u);
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < D_TILES; ++dt) {
                        simdgroup_float8x8 v_mat;
                        simdgroup_load(v_mat, kv_tg + (kt * 8u) * KV_LD + dt * 8u, KV_LD);
                        simdgroup_multiply_accumulate(o_acc[dt], p_mat, v_mat, o_acc[dt]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        afm_msa_sg_write_out_strip<T>(
            o_acc[0], o_acc[1], o_acc[2], o_acc[3], p_sg, l_i, gate, out,
            qkv_line_base, qkv_seq_stride, q_sg, 0u, seq_len, D, has_gate, lane);
        afm_msa_sg_write_out_strip<T>(
            o_acc[4], o_acc[5], o_acc[6], o_acc[7], p_sg, l_i, gate, out,
            qkv_line_base, qkv_seq_stride, q_sg, 32u, seq_len, D, has_gate, lane);
        if (write_lse) {
            afm_msa_sg_write_lse(lse_out, lse_line_base, lse_seq_stride, q_sg, seq_len, m_i, l_i, lane);
        }
    }
}

template <typename T>
inline void afm_msa_attn_sg_128(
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
    threadgroup float* kv_tg,
    threadgroup float* p_tg,
    threadgroup float* diag_tg,
    threadgroup uint* k_active_tg)
{
    constexpr uint KV_LD = 64u;
    constexpr uint D_TILES = 8u;

    const float eff_scale = (scale != 0.0f) ? scale : rsqrt(float(D));
    const float scale_log2e = eff_scale * kMsaLog2e;
    const uint q_sg = q_base + sg_id * 8u;
    const bool sg_active = (q_sg < seq_len);

    threadgroup float* p_sg = p_tg + sg_id * 256u;
    threadgroup float* diag_sg = diag_tg + sg_id * 64u;
    threadgroup float* q_sg_ptr = kv_tg + (sg_id * 8u) * KV_LD;

    for (uint i = tid; i < 4u * 64u; i += 128u) diag_tg[i] = 0.0f;

    simdgroup_float8x8 q0_frag[D_TILES];
    simdgroup_float8x8 q1_frag[D_TILES];
    simdgroup_float8x8 o0_acc[D_TILES];
    simdgroup_float8x8 o1_acc[D_TILES];

    afm_msa_sg_stage_tile<T>(q, kv_tg, q_base, 0u, KV_LD, seq_len, D, qkv_line_base, qkv_seq_stride, nullptr, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {
        _Pragma("clang loop unroll(full)")
        for (uint dt = 0u; dt < D_TILES; ++dt) simdgroup_load(q0_frag[dt], q_sg_ptr + dt * 8u, KV_LD);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    afm_msa_sg_stage_tile<T>(q, kv_tg, q_base, 64u, KV_LD, seq_len, D, qkv_line_base, qkv_seq_stride, nullptr, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {
        _Pragma("clang loop unroll(full)")
        for (uint dt = 0u; dt < D_TILES; ++dt) simdgroup_load(q1_frag[dt], q_sg_ptr + dt * 8u, KV_LD);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    _Pragma("clang loop unroll(full)")
    for (uint dt = 0u; dt < D_TILES; ++dt) {
        o0_acc[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o1_acc[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_i[8];
    float l_i[8];
    _Pragma("clang loop unroll(full)")
    for (uint ql = 0u; ql < 8u; ++ql) {
        m_i[ql] = -INFINITY;
        l_i[ql] = 0.0f;
    }

    for (uint k0 = 0u; k0 < seq_len; k0 += 32u) {
        if (tid < 32u) {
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
        for (uint i = 0u; i < 32u; ++i) any_active |= k_active_tg[i];

        if (any_active != 0u) {
            simdgroup_float8x8 s_acc[4];
            _Pragma("clang loop unroll(full)")
            for (uint kt = 0u; kt < 4u; ++kt) s_acc[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            afm_msa_sg_stage_tile<T>(k, kv_tg, k0, 0u, KV_LD, seq_len, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint kt = 0u; kt < 4u; ++kt) {
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < D_TILES; ++dt) {
                        simdgroup_float8x8 k_mat;
                        simdgroup_load(k_mat, kv_tg + (kt * 8u) * KV_LD + dt * 8u, KV_LD, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s_acc[kt], q0_frag[dt], k_mat, s_acc[kt]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            afm_msa_sg_stage_tile<T>(k, kv_tg, k0, 64u, KV_LD, seq_len, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint kt = 0u; kt < 4u; ++kt) {
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < D_TILES; ++dt) {
                        simdgroup_float8x8 k_mat;
                        simdgroup_load(k_mat, kv_tg + (kt * 8u) * KV_LD + dt * 8u, KV_LD, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s_acc[kt], q1_frag[dt], k_mat, s_acc[kt]);
                    }
                    simdgroup_store(s_acc[kt], p_sg + kt * 8u, 32u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                bool need_rescale = false;
                afm_msa_sg_softmax_inplace<T>(
                    p_sg, diag_sg, m_i, l_i, need_rescale,
                    pair_bias, bias_base, bias_q_stride, bias_k_stride,
                    q_sg, k0, seq_len, scale_log2e, has_bias, k_active_tg, lane);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (need_rescale) {
                    simdgroup_float8x8 diag_a;
                    simdgroup_load(diag_a, diag_sg, 8u);
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < D_TILES; ++dt) {
                        simdgroup_float8x8 t0, t1;
                        simdgroup_multiply(t0, diag_a, o0_acc[dt]);
                        o0_acc[dt] = t0;
                        simdgroup_multiply(t1, diag_a, o1_acc[dt]);
                        o1_acc[dt] = t1;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            afm_msa_sg_stage_tile<T>(v, kv_tg, k0, 0u, KV_LD, seq_len, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint kt = 0u; kt < 4u; ++kt) {
                    simdgroup_float8x8 p_mat;
                    simdgroup_load(p_mat, p_sg + kt * 8u, 32u);
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < D_TILES; ++dt) {
                        simdgroup_float8x8 v_mat;
                        simdgroup_load(v_mat, kv_tg + (kt * 8u) * KV_LD + dt * 8u, KV_LD);
                        simdgroup_multiply_accumulate(o0_acc[dt], p_mat, v_mat, o0_acc[dt]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            afm_msa_sg_stage_tile<T>(v, kv_tg, k0, 64u, KV_LD, seq_len, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint kt = 0u; kt < 4u; ++kt) {
                    simdgroup_float8x8 p_mat;
                    simdgroup_load(p_mat, p_sg + kt * 8u, 32u);
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < D_TILES; ++dt) {
                        simdgroup_float8x8 v_mat;
                        simdgroup_load(v_mat, kv_tg + (kt * 8u) * KV_LD + dt * 8u, KV_LD);
                        simdgroup_multiply_accumulate(o1_acc[dt], p_mat, v_mat, o1_acc[dt]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        afm_msa_sg_write_out_strip<T>(
            o0_acc[0], o0_acc[1], o0_acc[2], o0_acc[3], p_sg, l_i, gate, out,
            qkv_line_base, qkv_seq_stride, q_sg, 0u, seq_len, D, has_gate, lane);
        afm_msa_sg_write_out_strip<T>(
            o0_acc[4], o0_acc[5], o0_acc[6], o0_acc[7], p_sg, l_i, gate, out,
            qkv_line_base, qkv_seq_stride, q_sg, 32u, seq_len, D, has_gate, lane);
        afm_msa_sg_write_out_strip<T>(
            o1_acc[0], o1_acc[1], o1_acc[2], o1_acc[3], p_sg, l_i, gate, out,
            qkv_line_base, qkv_seq_stride, q_sg, 64u, seq_len, D, has_gate, lane);
        afm_msa_sg_write_out_strip<T>(
            o1_acc[4], o1_acc[5], o1_acc[6], o1_acc[7], p_sg, l_i, gate, out,
            qkv_line_base, qkv_seq_stride, q_sg, 96u, seq_len, D, has_gate, lane);
        if (write_lse) {
            afm_msa_sg_write_lse(lse_out, lse_line_base, lse_seq_stride, q_sg, seq_len, m_i, l_i, lane);
        }
    }
}

template <typename T>
inline void afm_msa_attn_fwd_sg_entry(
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
    threadgroup float* kv_tg,
    threadgroup float* p_tg,
    threadgroup float* diag_tg,
    threadgroup uint* k_active_tg)
{
    if (p.B == 0u || p.S == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 128u) return;

    const bool is_col    = (p.flags & (1u << 0)) != 0u;
    const bool has_bias  = !is_col && ((p.flags & (1u << 1)) != 0u);
    const bool bias_bhlh = (p.flags & (1u << 2)) != 0u;
    const bool has_mask  = (p.flags & (1u << 3)) != 0u;
    const bool has_gate  = (p.flags & (1u << 4)) != 0u;
    const bool write_lse = (p.flags & (1u << 5)) != 0u;

    const uint q_base = tgid.x * 32u;
    const uint fixed_line = tgid.y;
    const uint bh = tgid.z;
    const uint b = afm_msa_sg_udiv(bh, p.H);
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

    if (p.D <= 64u) {
        afm_msa_attn_sg_le64<T>(
            q, k, v, pair_bias, msa_mask, gate, out, lse_out,
            qkv_line_base, qkv_seq_stride, mask_line_base, mask_seq_stride,
            bias_base, bias_q_stride, bias_k_stride, lse_line_base, lse_seq_stride,
            seq_len, p.D, p.scale, has_bias, has_mask, has_gate, write_lse,
            q_base, tid, sg_id, lane, kv_tg, p_tg, diag_tg, k_active_tg);
    } else {
        afm_msa_attn_sg_128<T>(
            q, k, v, pair_bias, msa_mask, gate, out, lse_out,
            qkv_line_base, qkv_seq_stride, mask_line_base, mask_seq_stride,
            bias_base, bias_q_stride, bias_k_stride, lse_line_base, lse_seq_stride,
            seq_len, p.D, p.scale, has_bias, has_mask, has_gate, write_lse,
            q_base, tid, sg_id, lane, kv_tg, p_tg, diag_tg, k_active_tg);
    }
}

// ---------------------------------------------------------------------------
// 12. Template Pair Stack Copy / Tail Accum (+ Optional Two-Pass LN) / Tail ReLU
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_tmpl_copy_impl(
    device const T* src,
    device T* dst,
    constant uint64_t& total,
    uint tid,
    uint grid_size)
{
    for (ulong idx = ulong(tid); idx < total; idx += ulong(grid_size)) {
        dst[idx] = src[idx];
    }
}

template <typename T>
inline void afm_tmpl_accum_ln_f32_impl(
    device const T* t_in,
    device const float* ln_g,
    device const float* ln_b,
    device const float* pair_mask,
    device const float* tmpl_mask,
    device float* sum_out,
    constant AfmTmplTailParamsGpu& p,
    uint3 gid,
    uint sg,
    uint lane)
{
    const uint total_rows = p.L * p.L;
    const uint row = gid.x * 4u + sg;
    if (row >= total_rows || p.C_t == 0u) return;

    const bool has_ln        = (p.flags & (1u << 0)) != 0u;
    const bool has_ln_bias   = (p.flags & (1u << 1)) != 0u;
    const bool has_pair_mask = (p.flags & (1u << 2)) != 0u;
    const bool has_tmpl_mask = (p.flags & (1u << 3)) != 0u;
    const bool do_accum      = (p.flags & (1u << 4)) != 0u;

    const float t_w = has_tmpl_mask
        ? tmpl_mask[ulong(p.b) * ulong(p.N_tmpl) + ulong(p.t_idx)]
        : 1.0f;
    const bool pm_ok = !has_pair_mask || (pair_mask[ulong(p.b) * ulong(total_rows) + ulong(row)] > 0.0f);
    device float* dst = sum_out + ulong(row) * ulong(p.C_t);

    if (t_w == 0.0f || !pm_ok) {
        if (!do_accum) {
            for (uint c = lane; c < p.C_t; c += 32u) dst[c] = 0.0f;
        }
        return;
    }

    device const T* src = t_in + ulong(row) * ulong(p.C_t);
    if (!has_ln) {
        for (uint c = lane; c < p.C_t; c += 32u) {
            const float v = float(src[c]) * t_w;
            dst[c] = do_accum ? (dst[c] + v) : v;
        }
        return;
    }

    float sum = 0.0f;
    for (uint c = lane; c < p.C_t; c += 32u) sum += float(src[c]);
    const float mean = simd_sum(sum) / float(p.C_t);

    float var_sum = 0.0f;
    for (uint c = lane; c < p.C_t; c += 32u) {
        const float d = float(src[c]) - mean;
        var_sum += d * d;
    }
    const float inv_std = rsqrt(simd_sum(var_sum) / float(p.C_t) + p.eps);

    for (uint c = lane; c < p.C_t; c += 32u) {
        float y = (float(src[c]) - mean) * inv_std * ln_g[c];
        if (has_ln_bias) y += ln_b[c];
        const float v = y * t_w;
        dst[c] = do_accum ? (dst[c] + v) : v;
    }
}

template <typename T>
inline void afm_tmpl_tail_relu_impl(
    device const float* sum_in,
    device const float* pair_mask,
    device const float* tmpl_mask,
    device T* avg_relu_out,
    constant AfmTmplTailParamsGpu& p,
    uint tid)
{
    const uint total_rows = p.L * p.L;
    const ulong total = ulong(total_rows) * ulong(p.C_t);
    if (ulong(tid) >= total || p.C_t == 0u) return;

    const bool has_pair_mask = (p.flags & (1u << 2)) != 0u;
    const bool has_tmpl_mask = (p.flags & (1u << 3)) != 0u;
    const uint row = afm_msa_sg_udiv_inv(tid, p.C_t, p.inv_ct);
    if (has_pair_mask && !(pair_mask[ulong(p.b) * ulong(total_rows) + ulong(row)] > 0.0f)) {
        avg_relu_out[tid] = T(0.0f);
        return;
    }
    float inv_denom = p.inv_denom;
    if (has_tmpl_mask) {
        float denom = 0.0f;
        const ulong base = ulong(p.b) * ulong(p.N_tmpl);
        for (uint t = 0u; t < p.N_tmpl; ++t) {
            denom += tmpl_mask[base + ulong(t)];
        }
        inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    const float avg = sum_in[tid] * inv_denom;
    avg_relu_out[tid] = T(max(0.0f, avg));
}

// ---------------------------------------------------------------------------
// Kernel instantiations across BF16, FP16, and FP32
// ---------------------------------------------------------------------------
#define DEFINE_AFM_MSA_SG_KERNELS(SFX, T)                                     \
kernel void afm_opm_gather_ln_##SFX(                                          \
    device const T* m_in [[buffer(0)]],                                       \
    device const float* mask_ptr [[buffer(1)]],                               \
    device const float* ln_g [[buffer(2)]],                                   \
    device const float* ln_b [[buffer(3)]],                                   \
    device T* out_chunk [[buffer(4)]],                                        \
    constant AfmOpmGatherParamsGpu& p [[buffer(5)]],                          \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint sg [[simdgroup_index_in_threadgroup]],                               \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    afm_opm_gather_ln_impl<T>(m_in, mask_ptr, ln_g, ln_b, out_chunk, p, gid, sg, lane); \
}                                                                             \
kernel void afm_opm_mask_pack_##SFX(                                          \
    device const T* proj [[buffer(0)]],                                       \
    device const float* msa_mask [[buffer(1)]],                               \
    device T* pack_out [[buffer(2)]],                                         \
    constant AfmOpmGatherParamsGpu& p [[buffer(3)]],                          \
    uint tid [[thread_position_in_grid]])                                     \
{                                                                             \
    afm_opm_mask_pack_impl<T>(proj, msa_mask, pack_out, p, tid);              \
}                                                                             \
kernel void afm_opm_contract_sg_##SFX(                                        \
    device const T* a_pack [[buffer(0)]],                                     \
    device const T* b_pack [[buffer(1)]],                                     \
    device float* p_raw [[buffer(2)]],                                        \
    constant AfmOpmContractParamsGpu& p [[buffer(3)]],                        \
    uint2 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]])                            \
{                                                                             \
    threadgroup float tg_buf[1280u];                                          \
    afm_opm_contract_sg_impl<T>(                                              \
        a_pack, b_pack, p_raw, p, gid, tid, sg_id, tg_buf, tg_buf + 640u);    \
}                                                                             \
kernel void afm_opm_reorder_scale_##SFX(                                      \
    device const float* p_raw [[buffer(0)]],                                  \
    device const float* denom [[buffer(1)]],                                  \
    device T* p_flat [[buffer(2)]],                                           \
    constant AfmOpmPostParamsGpu& p [[buffer(3)]],                            \
    uint tid [[thread_position_in_grid]])                                     \
{                                                                             \
    afm_opm_reorder_scale_impl<T>(p_raw, denom, p_flat, p, tid);              \
}                                                                             \
kernel void afm_opm_writeback_##SFX(                                          \
    device const T* delta_z [[buffer(0)]],                                    \
    device const float* denom [[buffer(1)]],                                  \
    device const T* b_out [[buffer(2)]],                                      \
    device const float* pair_mask [[buffer(3)]],                              \
    device T* z_out [[buffer(4)]],                                            \
    constant AfmOpmPostParamsGpu& p [[buffer(5)]],                            \
    uint tid [[thread_position_in_grid]])                                     \
{                                                                             \
    afm_opm_writeback_impl<T>(delta_z, denom, b_out, pair_mask, z_out, p, tid); \
}                                                                             \
kernel void afm_pwa_pair_ln_##SFX(                                            \
    device const T* z [[buffer(0)]],                                          \
    device const float* seq_mask [[buffer(1)]],                               \
    device const float* pair_mask [[buffer(2)]],                              \
    device const float* ln_g [[buffer(3)]],                                   \
    device const float* ln_b [[buffer(4)]],                                   \
    device T* z_ln_out [[buffer(5)]],                                         \
    constant AfmPwaPairParamsGpu& p [[buffer(6)]],                            \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint sg [[simdgroup_index_in_threadgroup]],                               \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    afm_pwa_pair_ln_impl<T>(z, seq_mask, pair_mask, ln_g, ln_b, z_ln_out, p, gid, sg, lane); \
}                                                                             \
kernel void afm_pwa_softmax_##SFX(                                            \
    device const T* bias [[buffer(0)]],                                       \
    device const float* seq_mask [[buffer(1)]],                               \
    device const float* pair_mask [[buffer(2)]],                              \
    device T* weights [[buffer(3)]],                                          \
    constant AfmPwaPairParamsGpu& p [[buffer(4)]],                            \
    uint2 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    threadgroup float red[4u];                                                \
    afm_pwa_softmax_impl<T>(bias, seq_mask, pair_mask, weights, p, gid, tid, sg_id, lane, red); \
}                                                                             \
kernel void afm_pwa_pack_v_##SFX(                                             \
    device const T* v_in [[buffer(0)]],                                       \
    device const float* seq_mask [[buffer(1)]],                               \
    device T* v_pack [[buffer(2)]],                                           \
    constant AfmPwaPackParamsGpu& p [[buffer(3)]],                            \
    uint tid [[thread_position_in_grid]])                                     \
{                                                                             \
    afm_pwa_pack_v_impl<T>(v_in, seq_mask, v_pack, p, tid);                   \
}                                                                             \
kernel void afm_pwa_contract_sg_##SFX(                                        \
    device const T* weights [[buffer(0)]],                                    \
    device const T* v_pack [[buffer(1)]],                                     \
    device const T* gate [[buffer(2)]],                                       \
    device T* o_buf [[buffer(3)]],                                            \
    constant AfmPwaContractParamsGpu& p [[buffer(4)]],                        \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]])                            \
{                                                                             \
    threadgroup float tg_buf[1216u];                                          \
    afm_pwa_contract_sg_impl<T>(                                              \
        weights, v_pack, gate, o_buf, p, gid, tid, sg_id, tg_buf, tg_buf + 640u); \
}                                                                             \
kernel void afm_msa_attn_fwd_sg_##SFX(                                        \
    device const T* q [[buffer(0)]],                                          \
    device const T* k [[buffer(1)]],                                          \
    device const T* v [[buffer(2)]],                                          \
    device const T* pair_bias [[buffer(3)]],                                  \
    device const float* msa_mask [[buffer(4)]],                               \
    device const T* gate [[buffer(5)]],                                       \
    device T* out [[buffer(6)]],                                              \
    device float* lse_out [[buffer(7)]],                                      \
    constant AfmMsaAttnParamsGpu& p [[buffer(8)]],                            \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]],                                  \
    uint3 tgid [[threadgroup_position_in_grid]])                              \
{                                                                             \
    threadgroup float kv_tg[32u * 64u];                                       \
    threadgroup float p_tg[32u * 32u];                                        \
    threadgroup float diag_tg[4u * 64u];                                      \
    threadgroup uint k_active_tg[32u];                                        \
    afm_msa_attn_fwd_sg_entry<T>(                                             \
        q, k, v, pair_bias, msa_mask, gate, out, lse_out, p,                  \
        tid, sg_id, lane, tgid, kv_tg, p_tg, diag_tg, k_active_tg);           \
}                                                                             \
kernel void afm_tmpl_copy_##SFX(                                              \
    device const T* src [[buffer(0)]],                                        \
    device T* dst [[buffer(1)]],                                              \
    constant uint64_t& total [[buffer(2)]],                                   \
    uint tid [[thread_position_in_grid]],                                     \
    uint grid_size [[threads_per_grid]])                                      \
{                                                                             \
    afm_tmpl_copy_impl<T>(src, dst, total, tid, grid_size);                   \
}                                                                             \
kernel void afm_tmpl_accum_ln_f32_##SFX(                                      \
    device const T* t_in [[buffer(0)]],                                       \
    device const float* ln_g [[buffer(1)]],                                   \
    device const float* ln_b [[buffer(2)]],                                   \
    device const float* pair_mask [[buffer(3)]],                              \
    device const float* tmpl_mask [[buffer(4)]],                              \
    device float* sum_out [[buffer(5)]],                                      \
    constant AfmTmplTailParamsGpu& p [[buffer(6)]],                           \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint sg [[simdgroup_index_in_threadgroup]],                               \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    afm_tmpl_accum_ln_f32_impl<T>(t_in, ln_g, ln_b, pair_mask, tmpl_mask, sum_out, p, gid, sg, lane); \
}                                                                             \
kernel void afm_tmpl_tail_relu_##SFX(                                         \
    device const float* sum_in [[buffer(0)]],                                 \
    device const float* pair_mask [[buffer(1)]],                              \
    device const float* tmpl_mask [[buffer(2)]],                              \
    device T* avg_relu_out [[buffer(3)]],                                     \
    constant AfmTmplTailParamsGpu& p [[buffer(4)]],                           \
    uint tid [[thread_position_in_grid]])                                     \
{                                                                             \
    afm_tmpl_tail_relu_impl<T>(sum_in, pair_mask, tmpl_mask, avg_relu_out, p, tid); \
}

DEFINE_AFM_MSA_SG_KERNELS(bf16, bfloat)
DEFINE_AFM_MSA_SG_KERNELS(f16, half)
DEFINE_AFM_MSA_SG_KERNELS(f32, float)

// ---------------------------------------------------------------------------
// 13. PWA Per-Position msa_mask Helpers (Audit #4 — exact parity w/ JAX)
// ---------------------------------------------------------------------------
struct AfmPwaMaskParamsGpu {
    uint32_t S;
    uint32_t L;
    uint32_t C;
    uint32_t b;
    uint32_t s0;
    uint32_t R;
    uint32_t flags; // bit0: HAS_SEQ_MASK, bit1: ADD_RESIDUAL
    float    inv_C;
    float    inv_L;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(AfmPwaMaskParamsGpu) == 48u, "AfmPwaMaskParamsGpu must be 48 bytes");

kernel void afm_pwa_col_mask_f32(
    device const float* msa_mask [[buffer(0)]],
    device const float* seq_mask [[buffer(1)]],
    device float* col_mask [[buffer(2)]],
    constant AfmPwaMaskParamsGpu& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.L) return;
    const bool has_seq_mask = (p.flags & 1u) != 0u;
    if (has_seq_mask && !(seq_mask[ulong(p.b) * ulong(p.L) + ulong(tid)] > 0.0f)) {
        col_mask[tid] = 0.0f;
        return;
    }
    const ulong base = ulong(p.b) * ulong(p.S) * ulong(p.L) + ulong(tid);
    const ulong L64 = ulong(p.L);
    float ok = 0.0f;
    for (uint s = 0u; s < p.S; ++s) {
        if (msa_mask[base + ulong(s) * L64] > 0.0f) {
            ok = 1.0f;
            break;
        }
    }
    col_mask[tid] = ok;
}

template <typename T>
inline void afm_pwa_softmax_cm_impl(
    device const T* bias,
    device const float* pair_mask,
    device T* weights,
    constant AfmPwaPairParamsGpu& p,
    device const float* col_mask,
    device float* row_valid,
    uint2 gid,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup float* red)
{
    const uint il = gid.x;
    const uint h = gid.y;
    if (il >= p.i_cur || h >= p.H || p.L == 0u) return;

    const uint i_abs = p.i0 + il;
    const ulong L64 = ulong(p.L);
    const ulong H64 = ulong(p.H);
    const bool has_pair_mask = (p.flags & (1u << 3)) != 0u;
    const ulong pm_row = (ulong(p.b) * L64 + ulong(i_abs)) * L64;
    const ulong bias_row = ulong(il) * L64 * H64 + ulong(h);
    device T* w_row = weights + (ulong(h) * L64 + ulong(i_abs)) * L64;

    if (!(col_mask[i_abs] > 0.0f)) {
        if (h == 0u && tid == 0u) row_valid[i_abs] = 0.0f;
        for (uint j = tid; j < p.L; j += 128u) w_row[j] = T(0.0f);
        return;
    }

    float local_max = -INFINITY;
    for (uint j = tid; j < p.L; j += 128u) {
        bool ok = (col_mask[j] > 0.0f);
        if (has_pair_mask) ok = ok && (pair_mask[pm_row + ulong(j)] > 0.0f);
        if (ok) local_max = max(local_max, float(bias[bias_row + ulong(j) * H64]));
    }
    float smax = simd_max(local_max);
    if (lane == 0u) red[sg_id] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 4u) ? red[lane] : -INFINITY;
        v = simd_max(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (h == 0u && tid == 0u) {
        row_valid[i_abs] = (row_max == -INFINITY) ? 0.0f : 1.0f;
    }
    if (row_max == -INFINITY) {
        for (uint j = tid; j < p.L; j += 128u) w_row[j] = T(0.0f);
        return;
    }

    float local_sum = 0.0f;
    for (uint j = tid; j < p.L; j += 128u) {
        bool ok = (col_mask[j] > 0.0f);
        if (has_pair_mask) ok = ok && (pair_mask[pm_row + ulong(j)] > 0.0f);
        if (ok) {
            const float bv = float(bias[bias_row + ulong(j) * H64]);
            local_sum += exp(bv - row_max);
        }
    }
    float ssum = simd_sum(local_sum);
    if (lane == 0u) red[sg_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 4u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_sum = red[0];
    const float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

    for (uint j = tid; j < p.L; j += 128u) {
        bool ok = (col_mask[j] > 0.0f);
        if (has_pair_mask) ok = ok && (pair_mask[pm_row + ulong(j)] > 0.0f);
        if (ok && row_sum > 0.0f) {
            const float bv = float(bias[bias_row + ulong(j) * H64]);
            w_row[j] = T(exp(bv - row_max) * inv_sum);
        } else {
            w_row[j] = T(0.0f);
        }
    }
}

template <typename T>
inline void afm_pwa_mask_mn_impl(
    device const float* msa_mask,
    device const float* seq_mask,
    device T* mn,
    constant AfmPwaMaskParamsGpu& p,
    uint tid,
    uint grid_size)
{
    if (p.C == 0u || p.L == 0u || p.R == 0u) return;
    const ulong total = ulong(p.R) * ulong(p.L) * ulong(p.C);
    const bool has_seq_mask = (p.flags & 1u) != 0u;
    const ulong L64 = ulong(p.L);
    const ulong C64 = ulong(p.C);
    const ulong S64 = ulong(p.S);
    const ulong b_seq = ulong(p.b) * L64;
    const ulong b_msa = ulong(p.b) * S64 * L64;
    for (ulong idx = ulong(tid); idx < total; idx += ulong(grid_size)) {
        const ulong row = idx / C64;
        const ulong r = row / L64;
        const ulong j = row - r * L64;
        const ulong midx = b_msa + (ulong(p.s0) + r) * L64 + j;
        bool ok = (msa_mask[midx] > 0.0f);
        if (has_seq_mask) ok = ok && (seq_mask[b_seq + j] > 0.0f);
        if (!ok) mn[idx] = T(0.0f);
    }
}

template <typename T>
inline void afm_pwa_mask_rows_impl(
    device const float* msa_mask,
    device const float* seq_mask,
    device const float* row_valid,
    device T* vo_buf,
    constant AfmPwaMaskParamsGpu& p,
    uint tid,
    uint grid_size)
{
    if (p.C == 0u || p.L == 0u || p.R == 0u) return;
    const ulong total = ulong(p.R) * ulong(p.L) * ulong(p.C);
    const bool has_seq_mask = (p.flags & 1u) != 0u;
    const ulong L64 = ulong(p.L);
    const ulong C64 = ulong(p.C);
    const ulong S64 = ulong(p.S);
    const ulong b_seq = ulong(p.b) * L64;
    const ulong b_msa = ulong(p.b) * S64 * L64;
    for (ulong idx = ulong(tid); idx < total; idx += ulong(grid_size)) {
        const ulong row = idx / C64;
        const ulong r = row / L64;
        const ulong i = row - r * L64;
        const ulong midx = b_msa + (ulong(p.s0) + r) * L64 + i;
        bool ok = (msa_mask[midx] > 0.0f) && (row_valid[i] > 0.0f);
        if (has_seq_mask) ok = ok && (seq_mask[b_seq + i] > 0.0f);
        if (!ok) vo_buf[idx] = T(0.0f);
    }
}

template <typename T>
inline void afm_pwa_masked_add_impl(
    device const T* delta_m,
    device const T* m_in,
    device const float* msa_mask,
    device const float* seq_mask,
    device const float* row_valid,
    device T* m_out,
    constant AfmPwaMaskParamsGpu& p,
    uint tid,
    uint grid_size)
{
    if (p.C == 0u || p.L == 0u || p.R == 0u) return;
    const ulong total = ulong(p.R) * ulong(p.L) * ulong(p.C);
    const bool has_seq_mask = (p.flags & 1u) != 0u;
    const bool add_res = (p.flags & 2u) != 0u;
    const ulong L64 = ulong(p.L);
    const ulong C64 = ulong(p.C);
    const ulong S64 = ulong(p.S);
    const ulong b_seq = ulong(p.b) * L64;
    const ulong b_msa = ulong(p.b) * S64 * L64;
    for (ulong idx = ulong(tid); idx < total; idx += ulong(grid_size)) {
        const ulong row = idx / C64;
        const ulong r = row / L64;
        const ulong i = row - r * L64;
        const ulong midx = b_msa + (ulong(p.s0) + r) * L64 + i;
        bool ok = (msa_mask[midx] > 0.0f) && (row_valid[i] > 0.0f);
        if (has_seq_mask) ok = ok && (seq_mask[b_seq + i] > 0.0f);
        if (ok) {
            m_out[idx] = add_res ? T(float(m_in[idx]) + float(delta_m[idx])) : delta_m[idx];
        } else {
            m_out[idx] = add_res ? m_in[idx] : T(0.0f);
        }
    }
}

#define DEFINE_AFM_PWA_MASK_KERNELS(SFX, T)                                   \
kernel void afm_pwa_softmax_cm_##SFX(                                         \
    device const T* bias [[buffer(0)]],                                       \
    device const float* seq_mask [[buffer(1)]],                               \
    device const float* pair_mask [[buffer(2)]],                              \
    device T* weights [[buffer(3)]],                                          \
    constant AfmPwaPairParamsGpu& p [[buffer(4)]],                            \
    device const float* col_mask [[buffer(5)]],                               \
    device float* row_valid [[buffer(6)]],                                    \
    uint2 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    (void)seq_mask;                                                           \
    threadgroup float red[4u];                                                \
    afm_pwa_softmax_cm_impl<T>(                                               \
        bias, pair_mask, weights, p, col_mask, row_valid, gid, tid, sg_id, lane, red); \
}                                                                             \
kernel void afm_pwa_mask_mn_##SFX(                                            \
    device const float* msa_mask [[buffer(0)]],                               \
    device const float* seq_mask [[buffer(1)]],                               \
    device T* mn [[buffer(2)]],                                               \
    constant AfmPwaMaskParamsGpu& p [[buffer(3)]],                            \
    uint tid [[thread_position_in_grid]],                                     \
    uint grid_size [[threads_per_grid]])                                      \
{                                                                             \
    afm_pwa_mask_mn_impl<T>(msa_mask, seq_mask, mn, p, tid, grid_size);       \
}                                                                             \
kernel void afm_pwa_mask_rows_##SFX(                                          \
    device const float* msa_mask [[buffer(0)]],                               \
    device const float* seq_mask [[buffer(1)]],                               \
    device const float* row_valid [[buffer(2)]],                              \
    device T* vo_buf [[buffer(3)]],                                           \
    constant AfmPwaMaskParamsGpu& p [[buffer(4)]],                            \
    uint tid [[thread_position_in_grid]],                                     \
    uint grid_size [[threads_per_grid]])                                      \
{                                                                             \
    afm_pwa_mask_rows_impl<T>(msa_mask, seq_mask, row_valid, vo_buf, p, tid, grid_size); \
}                                                                             \
kernel void afm_pwa_masked_add_##SFX(                                         \
    device const T* delta_m [[buffer(0)]],                                    \
    device const T* m_in [[buffer(1)]],                                       \
    device const float* msa_mask [[buffer(2)]],                               \
    device const float* seq_mask [[buffer(3)]],                               \
    device const float* row_valid [[buffer(4)]],                              \
    device T* m_out [[buffer(5)]],                                            \
    constant AfmPwaMaskParamsGpu& p [[buffer(6)]],                            \
    uint tid [[thread_position_in_grid]],                                     \
    uint grid_size [[threads_per_grid]])                                      \
{                                                                             \
    afm_pwa_masked_add_impl<T>(delta_m, m_in, msa_mask, seq_mask, row_valid, m_out, p, tid, grid_size); \
}

DEFINE_AFM_PWA_MASK_KERNELS(bf16, bfloat)
DEFINE_AFM_PWA_MASK_KERNELS(f16, half)
DEFINE_AFM_PWA_MASK_KERNELS(f32, float)
