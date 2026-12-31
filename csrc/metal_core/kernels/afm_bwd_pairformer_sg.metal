// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 4A — Portable MSL 3.1 (Apple7+ M1-M5) Deterministic Backward Kernels
// and shared utility kernels (bf16, f16, f32):
//   Shared utilities (called by both M4 and SG paths):
//     - afm_bwd_triattn_prep_{bf16,f16,f32}
//     - afm_bwd_sapb_prep_{bf16,f16,f32}
//     - afm_bwd_triattn_db_reduce_{bf16,f16,f32}
//     - afm_bwd_ln_2pass_{bf16,f16,f32}
//     - afm_bwd_ln_dx_{bf16,f16,f32}
//     - afm_bwd_ln_dgb_partials_{bf16,f16,f32}
//     - afm_bwd_sum_rows_partials_{bf16,f16,f32}
//     - afm_bwd_reduce_partials_f32
//     - afm_bwd_swiglu_act_{bf16,f16,f32}
//     - afm_bwd_cast_f32_to_{bf16,f16,f32}
//     - afm_trimul_bwd_sanitize_ln_{bf16,f16,f32}
//     - afm_trimul_bwd_plane_ln_fwd_{bf16,f16,f32}
//     - afm_trimul_bwd_plane_ln_bwd_{bf16,f16,f32}
//     - afm_trimul_bwd_plane_ln_dgb_partials_{bf16,f16,f32}
//   SG fallback compute kernels (bf16, f16, f32):
//     - afm_triattn_dq_db_sg_{bf16,f16,f32}
//     - afm_triattn_dkv_sg_{bf16,f16,f32}
//     - afm_sapb_dq_db_sg_{bf16,f16,f32}
//     - afm_sapb_dkv_sg_{bf16,f16,f32}
//     - afm_bwd_gemm_{nn,nn_f32out,tn,nt}_sg_{bf16,f16,f32}
//     - afm_trimul_proj_fwd_sg_{bf16,f16,f32}
//     - afm_trimul_contract_fwd_sg_{bf16,f16,f32}
//     - afm_trimul_out_bwd_sg_{bf16,f16,f32}
//     - afm_trimul_contract_bwd_sg_{bf16,f16,f32}
//     - afm_trimul_proj_bwd_plane_sg_{bf16,f16,f32}
//
// Invariants:
//   - 100% self-contained MSL 3.1 (zero Metal 4 / MPP / local headers).
//   - Zero floating-point atomics; bitwise deterministic ascending reductions.
//   - Zero `fast::` math (compiled with safe_math=true).
//   - Static threadgroup memory <= 18,432 B (18 KiB <= 28 KiB) on every kernel.
//   - Exact zero-division sigmoid gate identity for TriAttn & SingleAPB:
//       D = sum_d(d_out * out), d_A = d_out * sig(g), d_g = d_out * out * (1 - sig(g))
//   - Exact 0 * NaN sanitization on masked K/V/bias/z_in and all-masked Q rows.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ---------------------------------------------------------------------------
// ABI parameter structs (byte-exact with afm_metal_bwd.mm & m4 shader)
// ---------------------------------------------------------------------------
struct TriAttnBwdParamsGpu {
    uint  B;
    uint  L;
    uint  H;
    uint  D;
    uint  flags;    // AFM_METAL_TRIATTN_FLAG_*
    uint  S;        // dBslab slab count (0 when !HAS_BIAS)
    uint  write_dq;
    uint  write_db;
    float scale;
    uint  write_dk;
    uint  write_dv;
    uint  pad0;
};
static_assert(sizeof(TriAttnBwdParamsGpu) == 48u, "TriAttnBwdParamsGpu must be 48 bytes");

struct SingleApbBwdParamsGpu {
    uint  B;
    uint  L;
    uint  H;
    uint  D;
    uint  flags;    // AFM_METAL_SAPB_FLAG_*
    uint  write_dq;
    uint  write_db;
    float scale;
    uint  write_dk;
    uint  write_dv;
    uint  pad0;
    uint  pad1;
};
static_assert(sizeof(SingleApbBwdParamsGpu) == 48u, "SingleApbBwdParamsGpu must be 48 bytes");

struct AfmBwdPrepParamsGpu {
    uint num_rows; // B*L*L*H (TriAttn) or B*L*H (SingleAPB)
    uint D;
    uint has_gate;
    uint write_dgate;
};
static_assert(sizeof(AfmBwdPrepParamsGpu) == 16u, "AfmBwdPrepParamsGpu must be 16 bytes");

struct AfmBwdGemmParamsGpu {
    uint M;
    uint N;
    uint K;
    uint ld_a;
    uint ld_b;
    uint ld_c;
    uint flags; // bit0: ACCUM (C += A @ B)
    uint pad0;
};
static_assert(sizeof(AfmBwdGemmParamsGpu) == 32u, "AfmBwdGemmParamsGpu must be 32 bytes");

struct AfmBwdLnParamsGpu {
    uint  M;
    uint  C;
    uint  num_parts;
    uint  flags; // bit0: HAS_LN, bit1: HAS_LN_BIAS, bit2: HAS_MASK, bit3: ADD_RESIDUAL,
                 // bit4: WRITE_DX, bit5: WRITE_STATS, bit6: ACCUM_PARTIALS, bit7: WRITE_DB
    float eps;
    uint  B;
    uint  L;
    uint  pad0;
};
static_assert(sizeof(AfmBwdLnParamsGpu) == 32u, "AfmBwdLnParamsGpu must be 32 bytes");

struct AfmTriMulBwdParamsGpu {
    uint  B;
    uint  L;
    uint  C;
    uint  Cm;
    uint  c_start;
    uint  c_chunk;
    uint  flags; // AFM_METAL_TRIMUL_FULL_FLAG_*
    float eps_in;
    float eps_out;
    uint  pad0;
    uint  pad1;
    uint  pad2;
};
static_assert(sizeof(AfmTriMulBwdParamsGpu) == 48u, "AfmTriMulBwdParamsGpu must be 48 bytes");

struct AfmBwdReduceParamsGpu {
    uint C;
    uint num_parts;
    uint pad0;
    uint pad1;
};
static_assert(sizeof(AfmBwdReduceParamsGpu) == 16u, "AfmBwdReduceParamsGpu must be 16 bytes");

constant uint kTriFlagEnding        = (1u << 0);
constant uint kTriFlagHasBias       = (1u << 1);
constant uint kTriFlagBiasBhlh      = (1u << 2);
constant uint kTriFlagBiasTranspose = (1u << 3);
constant uint kTriFlagHasMask       = (1u << 4);

constant uint kSapbFlagHasPairBias  = (1u << 0);
constant uint kSapbFlagHasSeqMask   = (1u << 1);
constant uint kSapbFlagBiasBhlh     = (1u << 3);

constant uint kBwdGemmFlagAccum     = (1u << 0);

constant uint kBwdLnFlagHasLn       = (1u << 0);
constant uint kBwdLnFlagHasLnBias   = (1u << 1);
constant uint kBwdLnFlagHasMask     = (1u << 2);
constant uint kBwdLnFlagAddResidual = (1u << 3);
constant uint kBwdLnFlagWriteDx     = (1u << 4);
constant uint kBwdLnFlagWriteStats  = (1u << 5);
constant uint kBwdLnFlagAccumParts  = (1u << 6);
constant uint kBwdLnFlagWriteDb     = (1u << 7);

constant float kLog2e = 1.4426950408889634f;

// ---------------------------------------------------------------------------
// Shared Helpers (strict IEEE FP32 math, zero fast:: intrinsics)
// ---------------------------------------------------------------------------
inline float afm_bwd_sg_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

inline float afm_bwd_sg_silu(float x) {
    return x * afm_bwd_sg_sigmoid(x);
}

inline uint afm_bwd_sg_udiv(uint n, uint d) {
    if (n < 16777216u && d < 16777216u && d > 0u) {
        uint q = uint(float(n) * (1.0f / float(d)));
        while (q * d > n) --q;
        while (n - q * d >= d) ++q;
        return q;
    }
    return n / d;
}

// ---------------------------------------------------------------------------
// 1. Attention Prep Kernel (zero-division sigmoid gate identity)
//    Grid: ((num_rows + 3) / 4, 1, 1), TG: (128, 1, 1) — 4 rows/TG, 1 SG/row
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_bwd_attn_prep_impl(
    device const T* out,
    device const T* d_out,
    device const float* lse,
    device const T* gate,
    device T* da_out,
    device T* d_gate,
    device float* drow_out,
    constant AfmBwdPrepParamsGpu& p,
    uint3 gid,
    uint sg_id,
    uint lane)
{
    const uint row = gid.x * 4u + sg_id;
    if (row >= p.num_rows) return;
    const float lv = lse[row];
    const bool valid = isfinite(lv);
    const ulong base = ulong(row) * ulong(p.D);
    if (!valid) {
        if (lane == 0u) drow_out[row] = 0.0f;
        if (p.has_gate != 0u) {
            for (uint d = lane; d < p.D; d += 32u) {
                da_out[base + ulong(d)] = T(0.0f);
                if (p.write_dgate != 0u) d_gate[base + ulong(d)] = T(0.0f);
            }
        }
        return;
    }

    float dsum = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) {
        const ulong idx = base + ulong(d);
        const float ov = float(out[idx]);
        const float dv = float(d_out[idx]);
        dsum += dv * ov;
        if (p.has_gate != 0u) {
            const float sg = afm_bwd_sg_sigmoid(float(gate[idx]));
            da_out[idx] = T(dv * sg);
            if (p.write_dgate != 0u) {
                d_gate[idx] = T(dv * ov * (1.0f - sg));
            }
        }
    }
    const float total = simd_sum(dsum);
    if (lane == 0u) drow_out[row] = total;
}

// ---------------------------------------------------------------------------
// 2. Deterministic Ascending dBslab Reduction for TriAttn
//    dBslab: [S, B, H, L, L] FP32 -> d_pair_bias (BIAS_BHLH / BIAS_TRANSPOSE)
//    Grid: ((L * L + 127) / 128, B * H, 1), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_bwd_triattn_db_reduce_impl(
    device const float* dBslab,
    device T* d_pair_bias,
    constant TriAttnBwdParamsGpu& p,
    uint3 gid,
    uint tid)
{
    const ulong L = ulong(p.L), H = ulong(p.H), LL = L * L;
    const uint bh = gid.y;
    const uint qk = gid.x * 128u + tid;
    if (bh >= p.B * p.H || ulong(qk) >= LL || p.S == 0u) return;

    const uint b = afm_bwd_sg_udiv(bh, p.H);
    const uint h = bh - b * p.H;
    const uint q_idx = afm_bwd_sg_udiv(qk, p.L);
    const uint k_idx = qk - q_idx * p.L;

    const ulong slab_stride = ulong(p.B) * H * LL;
    const ulong base_in = (ulong(b) * H + ulong(h)) * LL + ulong(qk);
    float acc = 0.0f;
    for (uint s = 0u; s < p.S; ++s) {
        acc += dBslab[ulong(s) * slab_stride + base_in];
    }

    const bool bias_bhlh = (p.flags & kTriFlagBiasBhlh) != 0u;
    const bool bias_tr   = (p.flags & kTriFlagBiasTranspose) != 0u;
    const ulong bias_base = bias_bhlh ? ((ulong(b) * H + ulong(h)) * LL)
                                      : (ulong(b) * LL * H + ulong(h));
    const ulong stride_i = bias_bhlh ? L : (L * H);
    const ulong stride_j = bias_bhlh ? 1ul : H;
    const ulong bias_q_stride = bias_tr ? stride_j : stride_i;
    const ulong bias_k_stride = bias_tr ? stride_i : stride_j;
    d_pair_bias[bias_base + ulong(q_idx) * bias_q_stride + ulong(k_idx) * bias_k_stride] = T(acc);
}

// ---------------------------------------------------------------------------
// 3. Exact Two-Pass LayerNorm Forward + 4-Pass Backward + Deterministic Partials
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_bwd_ln_2pass_impl(
    device const T* x,
    device const float* gamma,
    device const float* beta,
    device T* out,
    constant AfmBwdLnParamsGpu& p,
    uint3 gid,
    uint sg_id,
    uint lane)
{
    const uint row = gid.x * 4u + sg_id;
    if (row >= p.M || p.C == 0u) return;
    const bool has_bias = (p.flags & kBwdLnFlagHasLnBias) != 0u;
    const float eps = (p.eps > 0.0f) ? p.eps : 1e-5f;
    const ulong base = ulong(row) * ulong(p.C);

    float sum = 0.0f;
    for (uint c = lane; c < p.C; c += 32u) sum += float(x[base + ulong(c)]);
    const float mean = simd_sum(sum) / float(p.C);

    float var = 0.0f;
    for (uint c = lane; c < p.C; c += 32u) {
        const float d = float(x[base + ulong(c)]) - mean;
        var += d * d;
    }
    const float inv_std = 1.0f / sqrt(simd_sum(var) / float(p.C) + eps);

    for (uint c = lane; c < p.C; c += 32u) {
        float y = (float(x[base + ulong(c)]) - mean) * inv_std * gamma[c];
        if (has_bias) y += beta[c];
        out[base + ulong(c)] = T(y);
    }
}

template <typename T>
inline void afm_bwd_ln_dx_impl(
    device const T* x,
    device const float* dxn_f32,
    device const float* gamma,
    device const float* mask,
    device const T* d_out_res,
    device T* d_x,
    device float2* stats_out,
    constant AfmBwdLnParamsGpu& p,
    uint3 gid,
    uint sg_id,
    uint lane)
{
    const uint row = gid.x * 4u + sg_id;
    if (row >= p.M || p.C == 0u) return;

    const bool has_ln = (p.flags & kBwdLnFlagHasLn) != 0u;
    const bool has_mask = (p.flags & kBwdLnFlagHasMask) != 0u;
    const bool add_res = (p.flags & kBwdLnFlagAddResidual) != 0u;
    const bool write_dx = (p.flags & kBwdLnFlagWriteDx) != 0u;
    const bool write_stats = (p.flags & kBwdLnFlagWriteStats) != 0u;
    const ulong base = ulong(row) * ulong(p.C);

    if (has_mask && mask[row] == 0.0f) {
        // Masked row: NEVER read x[row] (0 * NaN safe). Branch grad is 0.
        if (write_stats && lane == 0u) stats_out[row] = float2(0.0f, 0.0f);
        if (write_dx) {
            for (uint c = lane; c < p.C; c += 32u) {
                d_x[base + ulong(c)] = add_res ? d_out_res[base + ulong(c)] : T(0.0f);
            }
        }
        return;
    }

    if (!has_ln) {
        if (write_stats && lane == 0u) stats_out[row] = float2(0.0f, 1.0f);
        if (write_dx) {
            for (uint c = lane; c < p.C; c += 32u) {
                const ulong idx = base + ulong(c);
                float v = dxn_f32[idx];
                if (add_res) v += float(d_out_res[idx]);
                d_x[idx] = T(v);
            }
        }
        return;
    }

    const float eps = (p.eps > 0.0f) ? p.eps : 1e-5f;
    float sum = 0.0f;
    for (uint c = lane; c < p.C; c += 32u) sum += float(x[base + ulong(c)]);
    const float mean = simd_sum(sum) / float(p.C);

    float var = 0.0f;
    for (uint c = lane; c < p.C; c += 32u) {
        const float d = float(x[base + ulong(c)]) - mean;
        var += d * d;
    }
    const float inv_std = 1.0f / sqrt(simd_sum(var) / float(p.C) + eps);
    if (write_stats && lane == 0u) stats_out[row] = float2(mean, inv_std);

    if (!write_dx) return;

    float s1 = 0.0f;
    float s2 = 0.0f;
    for (uint c = lane; c < p.C; c += 32u) {
        const ulong idx = base + ulong(c);
        const float xh = (float(x[idx]) - mean) * inv_std;
        const float gy = dxn_f32[idx] * gamma[c];
        s1 += gy;
        s2 += gy * xh;
    }
    const float c1 = simd_sum(s1) / float(p.C);
    const float c2 = simd_sum(s2) / float(p.C);

    for (uint c = lane; c < p.C; c += 32u) {
        const ulong idx = base + ulong(c);
        const float xh = (float(x[idx]) - mean) * inv_std;
        const float gy = dxn_f32[idx] * gamma[c];
        float dxv = inv_std * (gy - c1 - xh * c2);
        if (add_res) dxv += float(d_out_res[idx]);
        d_x[idx] = T(dxv);
    }
}

// Coalesced deterministic partial reduction for d_ln_g and d_ln_b.
// Grid: ((C + 31) / 32, num_parts, 1), TG: (32, 4, 1) -> TG mem = 1,024 B.
template <typename T>
inline void afm_bwd_ln_dgb_partials_impl(
    device const T* x,
    device const float* dxn_f32,
    device const float2* stats,
    device const float* mask,
    device float* part_dg,
    device float* part_db,
    threadgroup float* tg_dg,
    threadgroup float* tg_db,
    constant AfmBwdLnParamsGpu& p,
    uint3 gid,
    uint2 tid2)
{
    const uint tx = tid2.x; // 0..31 (channel lane)
    const uint ty = tid2.y; // 0..3  (row stride 4)
    const uint c = gid.x * 32u + tx;
    const uint part = gid.y;
    if (part >= p.num_parts) return;

    const bool has_mask = (p.flags & kBwdLnFlagHasMask) != 0u;
    const bool accum = (p.flags & kBwdLnFlagAccumParts) != 0u;
    const bool write_db = (p.flags & kBwdLnFlagWriteDb) != 0u;
    const uint r_begin = uint((ulong(part) * ulong(p.M)) / ulong(p.num_parts));
    const uint r_end = uint((ulong(part + 1u) * ulong(p.M)) / ulong(p.num_parts));

    float acc_g = 0.0f;
    float acc_b = 0.0f;
    if (c < p.C) {
        for (uint r = r_begin + ty; r < r_end; r += 4u) {
            const ulong idx = ulong(r) * ulong(p.C) + ulong(c);
            const float dy = dxn_f32[idx];
            if (has_mask && mask[r] == 0.0f) {
                // Masked row emitted beta (or 0): 0 grad to gamma, dy to beta.
                if (write_db) acc_b += dy;
            } else {
                const float2 st = stats[r];
                const float xh = (float(x[idx]) - st.x) * st.y;
                acc_g += dy * xh;
                if (write_db) acc_b += dy;
            }
        }
    }
    tg_dg[ty * 32u + tx] = acc_g;
    if (write_db) tg_db[ty * 32u + tx] = acc_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0u && c < p.C) {
        const ulong pidx = ulong(part) * ulong(p.C) + ulong(c);
        const float sg = (tg_dg[tx] + tg_dg[32u + tx]) + (tg_dg[64u + tx] + tg_dg[96u + tx]);
        part_dg[pidx] = accum ? (part_dg[pidx] + sg) : sg;
        if (write_db) {
            const float sb = (tg_db[tx] + tg_db[32u + tx]) + (tg_db[64u + tx] + tg_db[96u + tx]);
            part_db[pidx] = accum ? (part_db[pidx] + sb) : sb;
        }
    }
}

// Coalesced deterministic partial reduction for db_down = sum_m d_out[m, c].
// Grid: ((C + 31) / 32, num_parts, 1), TG: (32, 4, 1) -> TG mem = 512 B.
template <typename T>
inline void afm_bwd_sum_rows_partials_impl(
    device const T* src,
    device float* part_out,
    threadgroup float* tg_sum,
    constant AfmBwdLnParamsGpu& p,
    uint3 gid,
    uint2 tid2)
{
    const uint tx = tid2.x;
    const uint ty = tid2.y;
    const uint c = gid.x * 32u + tx;
    const uint part = gid.y;
    if (part >= p.num_parts) return;

    const bool accum = (p.flags & kBwdLnFlagAccumParts) != 0u;
    const uint r_begin = uint((ulong(part) * ulong(p.M)) / ulong(p.num_parts));
    const uint r_end = uint((ulong(part + 1u) * ulong(p.M)) / ulong(p.num_parts));

    float acc = 0.0f;
    if (c < p.C) {
        for (uint r = r_begin + ty; r < r_end; r += 4u) {
            acc += float(src[ulong(r) * ulong(p.C) + ulong(c)]);
        }
    }
    tg_sum[ty * 32u + tx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0u && c < p.C) {
        const ulong pidx = ulong(part) * ulong(p.C) + ulong(c);
        const float s = (tg_sum[tx] + tg_sum[32u + tx]) + (tg_sum[64u + tx] + tg_sum[96u + tx]);
        part_out[pidx] = accum ? (part_out[pidx] + s) : s;
    }
}

kernel void afm_bwd_reduce_partials_f32(
    device const float* partials [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant AfmBwdReduceParamsGpu& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.C) return;
    float acc = 0.0f;
    for (uint i = 0u; i < p.num_parts; ++i) {
        acc += partials[ulong(i) * ulong(p.C) + ulong(tid)];
    }
    out[tid] = acc;
}

// ---------------------------------------------------------------------------
// 4. TriMul Self-Contained Utility Kernels (sanitize LN, plane LN fwd & bwd)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_trimul_bwd_sanitize_ln_impl(
    device const T* z,
    device const float* mask,
    device const float* ln_in_g,
    device const float* ln_in_b,
    device T* x_norm,
    constant AfmTriMulBwdParamsGpu& p,
    uint3 gid,
    uint sg_id,
    uint lane)
{
    if (p.B == 0u || p.L == 0u || p.C == 0u) return;
    const ulong M64 = ulong(p.B) * ulong(p.L) * ulong(p.L);
    if (M64 == 0u || M64 > ulong(0x7fffffffu)) return;
    const uint M = uint(M64);
    const uint row = gid.x * 4u + sg_id;
    if (row >= M) return;

    const uint C = p.C;
    const ulong row_off = ulong(row) * ulong(C);
    const bool has_mask = (p.flags & (1u << 1)) != 0u;
    const bool has_ln = (p.flags & (1u << 2)) != 0u;
    const bool has_bias = has_ln && (p.flags & (1u << 3)) != 0u;

    if (has_mask && mask[row] == 0.0f) {
        for (uint c = lane; c < C; c += 32u) {
            x_norm[row_off + ulong(c)] = has_bias ? T(ln_in_b[c]) : T(0.0f);
        }
        return;
    }
    if (!has_ln) {
        for (uint c = lane; c < C; c += 32u) {
            x_norm[row_off + ulong(c)] = z[row_off + ulong(c)];
        }
        return;
    }
    const float eps = (p.eps_in > 0.0f) ? p.eps_in : 1e-5f;
    float sum = 0.0f;
    for (uint c = lane; c < C; c += 32u) sum += float(z[row_off + ulong(c)]);
    const float mean = simd_sum(sum) / float(C);
    float var = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        const float d = float(z[row_off + ulong(c)]) - mean;
        var += d * d;
    }
    const float inv_std = 1.0f / sqrt(simd_sum(var) / float(C) + eps);
    for (uint c = lane; c < C; c += 32u) {
        float y = (float(z[row_off + ulong(c)]) - mean) * inv_std * ln_in_g[c];
        if (has_bias) y += ln_in_b[c];
        x_norm[row_off + ulong(c)] = T(y);
    }
}

template <typename T>
inline void afm_trimul_bwd_plane_ln_fwd_impl(
    device const T* Y_plane,
    device const float* ln_out_g,
    device const float* ln_out_b,
    device T* Y_ln,
    threadgroup float* tg_stat,
    threadgroup float* row_mean,
    threadgroup float* row_inv,
    threadgroup T* tg_tr,
    constant AfmTriMulBwdParamsGpu& p,
    uint3 gid,
    uint sg_id,
    uint lane)
{
    if (p.B == 0u || p.L == 0u || p.Cm == 0u) return;
    const ulong LL64 = ulong(p.L) * ulong(p.L);
    const uint b = gid.y, ij_base = gid.x * 32u;
    if (LL64 == 0u || b >= p.B || ulong(ij_base) >= LL64) return;
    const uint Cm = p.Cm;
    const ulong Cm64 = ulong(Cm);
    const uint ij_count = uint(min(32ul, LL64 - ulong(ij_base)));
    const bool has_ln = (p.flags & (1u << 4)) != 0u;
    const bool has_bias = has_ln && (p.flags & (1u << 5)) != 0u;
    const float eps = (p.eps_out > 0.0f) ? p.eps_out : 1e-5f;
    const ulong plane_base = ulong(b) * Cm64 * LL64 + ulong(ij_base);
    const ulong out_base = (ulong(b) * LL64 + ulong(ij_base)) * Cm64;

    float mean_val = 0.0f, inv_val = 1.0f;
    if (has_ln) {
        float lsum = 0.0f;
        if (lane < ij_count) {
            for (uint c = sg_id; c < Cm; c += 4u) {
                lsum += float(Y_plane[plane_base + ulong(c) * LL64 + ulong(lane)]);
            }
        }
        tg_stat[sg_id * 32u + lane] = lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            row_mean[lane] = ((tg_stat[lane] + tg_stat[32u + lane]) +
                              (tg_stat[64u + lane] + tg_stat[96u + lane])) / float(Cm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mean_val = row_mean[lane];

        float lvar = 0.0f;
        if (lane < ij_count) {
            for (uint c = sg_id; c < Cm; c += 4u) {
                const float d = float(Y_plane[plane_base + ulong(c) * LL64 + ulong(lane)]) - mean_val;
                lvar += d * d;
            }
        }
        tg_stat[sg_id * 32u + lane] = lvar;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float tv = (tg_stat[lane] + tg_stat[32u + lane]) +
                             (tg_stat[64u + lane] + tg_stat[96u + lane]);
            row_inv[lane] = 1.0f / sqrt(tv / float(Cm) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_val = row_inv[lane];
    }

    for (uint c0 = 0u; c0 < Cm; c0 += 32u) {
        const uint c_count = min(32u, Cm - c0);
        for (uint c_loc = sg_id; c_loc < c_count; c_loc += 4u) {
            if (lane < ij_count) {
                const uint c = c0 + c_loc;
                const T raw = Y_plane[plane_base + ulong(c) * LL64 + ulong(lane)];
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
                Y_ln[out_base + ulong(ij_loc) * Cm64 + ulong(c0 + lane)] =
                    tg_tr[ij_loc * 33u + lane];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Plane-to-Channel LN Backward: Y_plane[B,Cm,L,L] + dY_ln[M,Cm] -> dY_plane[B,Cm,L,L] + stats[M]
// TG mem: 128*4 + 4*32*4 + 32*33*4 = 5,248 B (max for f32)
template <typename T>
inline void afm_trimul_bwd_plane_ln_bwd_impl(
    device const T* Y_plane,
    device const T* dY_ln,
    device const float* ln_out_g,
    device T* dY_plane,
    device float2* stats_out,
    threadgroup float* tg_stat,
    threadgroup float* row_mean,
    threadgroup float* row_inv,
    threadgroup float* row_c1,
    threadgroup float* row_c2,
    threadgroup T* tg_tr,
    constant AfmTriMulBwdParamsGpu& p,
    uint write_stats,
    uint3 gid,
    uint sg_id,
    uint lane)
{
    if (p.B == 0u || p.L == 0u || p.Cm == 0u) return;
    const ulong LL64 = ulong(p.L) * ulong(p.L);
    const uint b = gid.y, ij_base = gid.x * 32u;
    if (LL64 == 0u || b >= p.B || ulong(ij_base) >= LL64) return;
    const uint Cm = p.Cm;
    const ulong Cm64 = ulong(Cm);
    const uint ij_count = uint(min(32ul, LL64 - ulong(ij_base)));
    const bool has_ln = (p.flags & (1u << 4)) != 0u;
    const float eps = (p.eps_out > 0.0f) ? p.eps_out : 1e-5f;
    const ulong plane_base = ulong(b) * Cm64 * LL64 + ulong(ij_base);
    const ulong in_base = (ulong(b) * LL64 + ulong(ij_base)) * Cm64;

    float mean_val = 0.0f, inv_val = 1.0f, c1_val = 0.0f, c2_val = 0.0f;
    if (has_ln) {
        // Pass 1: mean
        float lsum = 0.0f;
        if (lane < ij_count) {
            for (uint c = sg_id; c < Cm; c += 4u) {
                lsum += float(Y_plane[plane_base + ulong(c) * LL64 + ulong(lane)]);
            }
        }
        tg_stat[sg_id * 32u + lane] = lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            row_mean[lane] = ((tg_stat[lane] + tg_stat[32u + lane]) +
                              (tg_stat[64u + lane] + tg_stat[96u + lane])) / float(Cm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mean_val = row_mean[lane];

        // Pass 2: centered variance
        float lvar = 0.0f;
        if (lane < ij_count) {
            for (uint c = sg_id; c < Cm; c += 4u) {
                const float d = float(Y_plane[plane_base + ulong(c) * LL64 + ulong(lane)]) - mean_val;
                lvar += d * d;
            }
        }
        tg_stat[sg_id * 32u + lane] = lvar;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float tv = (tg_stat[lane] + tg_stat[32u + lane]) +
                             (tg_stat[64u + lane] + tg_stat[96u + lane]);
            row_inv[lane] = 1.0f / sqrt(tv / float(Cm) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_val = row_inv[lane];

        if (write_stats != 0u && sg_id == 0u && lane < ij_count) {
            stats_out[ulong(b) * LL64 + ulong(ij_base + lane)] = float2(mean_val, inv_val);
        }

        // Pass 3: transpose dY_ln tiles into tg_tr to compute c1, c2 coalesced along ij!
        float lc1 = 0.0f;
        float lc2 = 0.0f;
        for (uint c0 = 0u; c0 < Cm; c0 += 32u) {
            const uint c_count = min(32u, Cm - c0);
            for (uint ij_loc = sg_id; ij_loc < ij_count; ij_loc += 4u) {
                if (lane < c_count) {
                    tg_tr[ij_loc * 33u + lane] =
                        dY_ln[in_base + ulong(ij_loc) * Cm64 + ulong(c0 + lane)];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < ij_count) {
                for (uint c_loc = sg_id; c_loc < c_count; c_loc += 4u) {
                    const uint c = c0 + c_loc;
                    const float dy = float(tg_tr[lane * 33u + c_loc]);
                    const float xh = (float(Y_plane[plane_base + ulong(c) * LL64 + ulong(lane)]) - mean_val) * inv_val;
                    const float gy = dy * ln_out_g[c];
                    lc1 += gy;
                    lc2 += gy * xh;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tg_stat[sg_id * 32u + lane] = lc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            row_c1[lane] = ((tg_stat[lane] + tg_stat[32u + lane]) +
                            (tg_stat[64u + lane] + tg_stat[96u + lane])) / float(Cm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_stat[sg_id * 32u + lane] = lc2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            row_c2[lane] = ((tg_stat[lane] + tg_stat[32u + lane]) +
                            (tg_stat[64u + lane] + tg_stat[96u + lane])) / float(Cm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c1_val = row_c1[lane];
        c2_val = row_c2[lane];
    }

    // Pass 4: transpose dY_ln -> tg_tr, apply LN backward, write dY_plane coalesced along ij.
    for (uint c0 = 0u; c0 < Cm; c0 += 32u) {
        const uint c_count = min(32u, Cm - c0);
        for (uint ij_loc = sg_id; ij_loc < ij_count; ij_loc += 4u) {
            if (lane < c_count) {
                tg_tr[ij_loc * 33u + lane] =
                    dY_ln[in_base + ulong(ij_loc) * Cm64 + ulong(c0 + lane)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < ij_count) {
            for (uint c_loc = sg_id; c_loc < c_count; c_loc += 4u) {
                const uint c = c0 + c_loc;
                const T raw_dy = tg_tr[lane * 33u + c_loc];
                const ulong po = plane_base + ulong(c) * LL64 + ulong(lane);
                if (has_ln) {
                    const float xh = (float(Y_plane[po]) - mean_val) * inv_val;
                    const float gy = float(raw_dy) * ln_out_g[c];
                    dY_plane[po] = T(inv_val * (gy - c1_val - xh * c2_val));
                } else {
                    dY_plane[po] = raw_dy;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Deterministic plane LN d_gamma / d_beta partials (coalesced along ij via simd_sum).
// Grid: ((Cm + 3) / 4, num_parts, 1), TG: (128, 1, 1) -> 4 channels/TG, 1 SG/channel.
template <typename T>
inline void afm_trimul_bwd_plane_ln_dgb_partials_impl(
    device const T* Y_plane,
    device const T* dY_ln,
    device const float2* stats,
    device float* part_dg,
    device float* part_db,
    constant AfmBwdLnParamsGpu& p,
    uint3 gid,
    uint sg_id,
    uint lane)
{
    const uint c = gid.x * 4u + sg_id;
    const uint part = gid.y;
    if (c >= p.C || part >= p.num_parts) return;

    const bool write_db = (p.flags & kBwdLnFlagWriteDb) != 0u;
    const ulong LL64 = ulong(p.L) * ulong(p.L);
    const ulong Cm64 = ulong(p.C);
    const uint LL = uint(LL64);
    const uint m_begin = uint((ulong(part) * ulong(p.M)) / ulong(p.num_parts));
    const uint m_end = uint((ulong(part + 1u) * ulong(p.M)) / ulong(p.num_parts));

    float acc_g = 0.0f;
    float acc_b = 0.0f;
    for (uint m = m_begin + lane; m < m_end; m += 32u) {
        const uint b = (p.B == 1u) ? 0u : afm_bwd_sg_udiv(m, LL);
        const uint ij = m - b * LL;
        const float dy = float(dY_ln[ulong(m) * Cm64 + ulong(c)]);
        const float2 st = stats[m];
        const float yv = float(Y_plane[(ulong(b) * Cm64 + ulong(c)) * LL64 + ulong(ij)]);
        acc_g += dy * ((yv - st.x) * st.y);
        if (write_db) acc_b += dy;
    }
    const float sg = simd_sum(acc_g);
    const float sb = write_db ? simd_sum(acc_b) : 0.0f;
    if (lane == 0u) {
        const ulong pidx = ulong(part) * Cm64 + ulong(c);
        part_dg[pidx] = sg;
        if (write_db) part_db[pidx] = sb;
    }
}

// ---------------------------------------------------------------------------
// 5. Portable simdgroup_float8x8 Attention Backward (D <= 128, TG = 16.5 KiB)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_bwd_sg_stage_tile(
    device const T* src,
    threadgroup float* dst,
    uint base_row,
    uint d_off,
    uint kv_ld,
    uint L,
    uint D,
    ulong line_base,
    ulong seq_stride,
    threadgroup const uint* row_valid_tg,
    uint tid)
{
    const uint total = 32u * kv_ld;
    const uint ld_mask = kv_ld - 1u;
    for (uint idx = tid; idx < total; idx += 128u) {
        const uint r = idx / kv_ld;
        const uint c = idx & ld_mask;
        const uint row = base_row + r;
        const uint d = d_off + c;
        if (row < L && d < D && row_valid_tg[r] != 0u) {
            dst[idx] = float(src[line_base + ulong(row) * seq_stride + ulong(d)]);
        } else {
            dst[idx] = 0.0f;
        }
    }
}

template <typename T>
inline void afm_bwd_sg_write_o_strip(
    thread simdgroup_float8x8& m0,
    thread simdgroup_float8x8& m1,
    thread simdgroup_float8x8& m2,
    thread simdgroup_float8x8& m3,
    threadgroup float* p_sg,
    threadgroup const uint* valid_tg,
    uint valid_off,
    device T* dst,
    ulong line_base,
    ulong seq_stride,
    uint base_sg,
    uint d_strip,
    uint L,
    uint D,
    float out_scale,
    uint lane)
{
    simdgroup_store(m0, p_sg + 0u, 32u);
    simdgroup_store(m1, p_sg + 8u, 32u);
    simdgroup_store(m2, p_sg + 16u, 32u);
    simdgroup_store(m3, p_sg + 24u, 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint d = d_strip + lane;
    if (d < D) {
        _Pragma("clang loop unroll(full)")
        for (uint rl = 0u; rl < 8u; ++rl) {
            const uint g_idx = base_sg + rl;
            if (g_idx < L) {
                const float val = (valid_tg[valid_off + rl] != 0u)
                    ? (p_sg[rl * 32u + lane] * out_scale)
                    : 0.0f;
                dst[line_base + ulong(g_idx) * seq_stride + ulong(d)] = T(val);
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename T>
inline void afm_flash_dq_db_sg_impl(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* da,
    device const T* pair_bias,
    device const float* mask_ptr,
    device const float* lse_ptr,
    device const float* drow_ptr,
    device T* d_q,
    device float* dBslab,
    device T* d_pair_bias,
    ulong qkv_line_base,
    ulong qkv_seq_stride,
    ulong mask_line_base,
    ulong mask_seq_stride,
    ulong bias_base,
    ulong bias_q_stride,
    ulong bias_k_stride,
    ulong lse_line_base,
    ulong lse_seq_stride,
    ulong dbslab_base,
    uint  L,
    uint  D,
    float scale,
    bool  has_bias,
    bool  has_mask,
    bool  mask_gt_zero,
    bool  write_dq,
    bool  write_db_slab,
    bool  is_first_rc,
    bool  write_db_direct,
    uint  q_base,
    uint  tid,
    uint  sg_id,
    uint  lane,
    threadgroup float* kv_tg,
    threadgroup float* s_tg,
    threadgroup float* dp_tg,
    threadgroup float* lse_tg,
    threadgroup float* drow_tg,
    threadgroup uint* k_active_tg,
    threadgroup uint* q_valid_tg)
{
    constexpr uint KV_LD = 64u;
    const uint d_slices = (D > 64u) ? 2u : 1u;
    const float eff_scale = (scale != 0.0f) ? scale : rsqrt(float(D));
    const float scale_log2e = eff_scale * kLog2e;
    const uint q_sg = q_base + sg_id * 8u;
    const bool sg_active = (q_sg < L);
    const uint ql_off = sg_id * 8u;
    threadgroup float* s_sg = s_tg + sg_id * 256u;
    threadgroup float* dp_sg = dp_tg + sg_id * 256u;

    if (tid < 32u) {
        const uint q_idx = q_base + tid;
        bool q_ok = (q_idx < L);
        float lv = -INFINITY, dv = 0.0f;
        if (q_ok) {
            const ulong loff = lse_line_base + ulong(q_idx) * lse_seq_stride;
            lv = lse_ptr[loff];
            if (isfinite(lv)) dv = drow_ptr[loff];
            else { q_ok = false; lv = -INFINITY; }
        }
        q_valid_tg[tid] = q_ok ? 1u : 0u;
        lse_tg[tid] = lv;
        drow_tg[tid] = dv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint any_q_valid = 0u;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 32u; ++i) any_q_valid |= q_valid_tg[i];

    // Keep Q and dA slices in registers for D <= 64 (or stream slices for D > 64).
    simdgroup_float8x8 dq_acc0[8];
    simdgroup_float8x8 dq_acc1[8];
    _Pragma("clang loop unroll(full)")
    for (uint dt = 0u; dt < 8u; ++dt) {
        dq_acc0[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        dq_acc1[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const ulong L64 = ulong(L);
    for (uint k0 = 0u; k0 < L; k0 += 32u) {
        if (tid < 32u) {
            const uint kj = k0 + tid;
            bool active = (kj < L);
            if (active && has_mask) {
                const float mv = mask_ptr[mask_line_base + ulong(kj) * mask_seq_stride];
                active = mask_gt_zero ? (mv > 0.0f) : (mv != 0.0f);
            }
            k_active_tg[tid] = active ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_k_active = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 32u; ++i) any_k_active |= k_active_tg[i];

        if (any_k_active == 0u || any_q_valid == 0u) {
            if (write_db_slab && is_first_rc) {
                for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
                    const uint q_idx = q_base + (idx >> 5u), k_idx = k0 + (idx & 31u);
                    if (q_idx < L && k_idx < L) dBslab[dbslab_base + ulong(q_idx) * L64 + ulong(k_idx)] = 0.0f;
                }
            } else if (write_db_direct) {
                for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
                    const uint q_idx = q_base + (idx >> 5u), k_idx = k0 + (idx & 31u);
                    if (q_idx < L && k_idx < L) {
                        d_pair_bias[bias_base + ulong(q_idx) * bias_q_stride + ulong(k_idx) * bias_k_stride] = T(0.0f);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        simdgroup_float8x8 s_mat[4];
        simdgroup_float8x8 dp_mat[4];
        _Pragma("clang loop unroll(full)")
        for (uint kt = 0u; kt < 4u; ++kt) {
            s_mat[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dp_mat[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint ds_idx = 0u; ds_idx < d_slices; ++ds_idx) {
            const uint d_off = ds_idx * 64u;
            const uint active_dt = (d_off + 64u <= D) ? 8u : ((D - d_off + 7u) >> 3u);
            // Q slice -> registers
            afm_bwd_sg_stage_tile<T>(q, kv_tg, q_base, d_off, KV_LD, L, D, qkv_line_base, qkv_seq_stride, q_valid_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 a_frag[8];
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint dt = 0u; dt < 8u; ++dt) {
                    if (dt < active_dt) simdgroup_load(a_frag[dt], kv_tg + ql_off * KV_LD + dt * 8u, KV_LD);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // K slice -> S += Q @ K^T
            afm_bwd_sg_stage_tile<T>(k, kv_tg, k0, d_off, KV_LD, L, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint kt = 0u; kt < 4u; ++kt) {
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < 8u; ++dt) {
                        if (dt < active_dt) {
                            simdgroup_float8x8 km;
                            simdgroup_load(km, kv_tg + (kt * 8u) * KV_LD + dt * 8u, KV_LD, ulong2(0, 0), true);
                            simdgroup_multiply_accumulate(s_mat[kt], a_frag[dt], km, s_mat[kt]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // dA slice -> registers
            afm_bwd_sg_stage_tile<T>(da, kv_tg, q_base, d_off, KV_LD, L, D, qkv_line_base, qkv_seq_stride, q_valid_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint dt = 0u; dt < 8u; ++dt) {
                    if (dt < active_dt) simdgroup_load(a_frag[dt], kv_tg + ql_off * KV_LD + dt * 8u, KV_LD);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // V slice -> dP += dA @ V^T
            afm_bwd_sg_stage_tile<T>(v, kv_tg, k0, d_off, KV_LD, L, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint kt = 0u; kt < 4u; ++kt) {
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < 8u; ++dt) {
                        if (dt < active_dt) {
                            simdgroup_float8x8 vm;
                            simdgroup_load(vm, kv_tg + (kt * 8u) * KV_LD + dt * 8u, KV_LD, ulong2(0, 0), true);
                            simdgroup_multiply_accumulate(dp_mat[kt], a_frag[dt], vm, dp_mat[kt]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_active) {
            _Pragma("clang loop unroll(full)")
            for (uint kt = 0u; kt < 4u; ++kt) {
                simdgroup_store(s_mat[kt], s_sg + kt * 8u, 32u);
                simdgroup_store(dp_mat[kt], dp_sg + kt * 8u, 32u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint k_idx = k0 + lane;
            const bool k_ok = (k_idx < L) && (k_active_tg[lane] != 0u);
            _Pragma("clang loop unroll(full)")
            for (uint ql = 0u; ql < 8u; ++ql) {
                const uint q_idx = q_sg + ql;
                float ds_val = 0.0f;
                if (q_idx < L && k_ok && q_valid_tg[ql_off + ql] != 0u) {
                    float score_l2 = s_sg[ql * 32u + lane] * scale_log2e;
                    if (has_bias) {
                        score_l2 += float(pair_bias[bias_base + ulong(q_idx) * bias_q_stride +
                                                    ulong(k_idx) * bias_k_stride]) * kLog2e;
                    }
                    const float pv = exp2(score_l2 - lse_tg[ql_off + ql] * kLog2e);
                    ds_val = pv * (dp_sg[ql * 32u + lane] - drow_tg[ql_off + ql]);
                }
                s_sg[ql * 32u + lane] = ds_val;
                if (q_idx < L && k_idx < L) {
                    if (write_db_slab) {
                        const ulong soff = dbslab_base + ulong(q_idx) * L64 + ulong(k_idx);
                        dBslab[soff] = is_first_rc ? ds_val : (dBslab[soff] + ds_val);
                    } else if (write_db_direct) {
                        d_pair_bias[bias_base + ulong(q_idx) * bias_q_stride +
                                    ulong(k_idx) * bias_k_stride] = T(ds_val);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (write_dq) {
            for (uint ds_idx = 0u; ds_idx < d_slices; ++ds_idx) {
                const uint d_off = ds_idx * 64u;
                const uint active_dt = (d_off + 64u <= D) ? 8u : ((D - d_off + 7u) >> 3u);
                afm_bwd_sg_stage_tile<T>(k, kv_tg, k0, d_off, KV_LD, L, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_active) {
                    _Pragma("clang loop unroll(full)")
                    for (uint kt = 0u; kt < 4u; ++kt) {
                        simdgroup_float8x8 dsm;
                        simdgroup_load(dsm, s_sg + kt * 8u, 32u);
                        _Pragma("clang loop unroll(full)")
                        for (uint dt = 0u; dt < 8u; ++dt) {
                            if (dt < active_dt) {
                                simdgroup_float8x8 km;
                                simdgroup_load(km, kv_tg + (kt * 8u) * KV_LD + dt * 8u, KV_LD);
                                if (ds_idx == 0u) {
                                    simdgroup_multiply_accumulate(dq_acc0[dt], dsm, km, dq_acc0[dt]);
                                } else {
                                    simdgroup_multiply_accumulate(dq_acc1[dt], dsm, km, dq_acc1[dt]);
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (write_dq && sg_active) {
        afm_bwd_sg_write_o_strip<T>(dq_acc0[0], dq_acc0[1], dq_acc0[2], dq_acc0[3],
                                    s_sg, q_valid_tg, ql_off, d_q, qkv_line_base, qkv_seq_stride,
                                    q_sg, 0u, L, D, eff_scale, lane);
        if (D > 32u) {
            afm_bwd_sg_write_o_strip<T>(dq_acc0[4], dq_acc0[5], dq_acc0[6], dq_acc0[7],
                                        s_sg, q_valid_tg, ql_off, d_q, qkv_line_base, qkv_seq_stride,
                                        q_sg, 32u, L, D, eff_scale, lane);
        }
        if (D > 64u) {
            afm_bwd_sg_write_o_strip<T>(dq_acc1[0], dq_acc1[1], dq_acc1[2], dq_acc1[3],
                                        s_sg, q_valid_tg, ql_off, d_q, qkv_line_base, qkv_seq_stride,
                                        q_sg, 64u, L, D, eff_scale, lane);
        }
        if (D > 96u) {
            afm_bwd_sg_write_o_strip<T>(dq_acc1[4], dq_acc1[5], dq_acc1[6], dq_acc1[7],
                                        s_sg, q_valid_tg, ql_off, d_q, qkv_line_base, qkv_seq_stride,
                                        q_sg, 96u, L, D, eff_scale, lane);
        }
    }
}

template <typename T>
inline void afm_flash_dkv_sg_impl(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* da,
    device const T* pair_bias,
    device const float* mask_ptr,
    device const float* lse_ptr,
    device const float* drow_ptr,
    device T* d_k,
    device T* d_v,
    ulong qkv_line_base,
    ulong qkv_seq_stride,
    ulong mask_line_base,
    ulong mask_seq_stride,
    ulong bias_base,
    ulong bias_q_stride,
    ulong bias_k_stride,
    ulong lse_line_base,
    ulong lse_seq_stride,
    uint  L,
    uint  D,
    float scale,
    bool  has_bias,
    bool  has_mask,
    bool  mask_gt_zero,
    bool  write_dk,
    bool  write_dv,
    uint  k_base,
    uint  tid,
    uint  sg_id,
    uint  lane,
    threadgroup float* kv_tg,
    threadgroup float* p_tg,
    threadgroup float* ds_tg,
    threadgroup float* lse_tg,
    threadgroup float* drow_tg,
    threadgroup uint* k_active_tg,
    threadgroup uint* q_valid_tg)
{
    constexpr uint KV_LD = 64u;
    const uint d_slices = (D > 64u) ? 2u : 1u;
    const float eff_scale = (scale != 0.0f) ? scale : rsqrt(float(D));
    const float scale_log2e = eff_scale * kLog2e;
    const uint k_sg = k_base + sg_id * 8u;
    const bool sg_active = (k_sg < L);
    const uint kl_off = sg_id * 8u;
    threadgroup float* p_sg = p_tg + sg_id * 256u;
    threadgroup float* ds_sg = ds_tg + sg_id * 256u;

    if (tid < 32u) {
        const uint kj = k_base + tid;
        bool active = (kj < L);
        if (active && has_mask) {
            const float mv = mask_ptr[mask_line_base + ulong(kj) * mask_seq_stride];
            active = mask_gt_zero ? (mv > 0.0f) : (mv != 0.0f);
        }
        k_active_tg[tid] = active ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint any_k_active = 0u;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 32u; ++i) any_k_active |= k_active_tg[i];

    if (any_k_active == 0u) {
        if (sg_active) {
            for (uint kl = 0u; kl < 8u; ++kl) {
                const uint kj = k_sg + kl;
                if (kj < L) {
                    const ulong base = qkv_line_base + ulong(kj) * qkv_seq_stride;
                    for (uint d = lane; d < D; d += 32u) {
                        if (write_dk) d_k[base + ulong(d)] = T(0.0f);
                        if (write_dv) d_v[base + ulong(d)] = T(0.0f);
                    }
                }
            }
        }
        return;
    }

    simdgroup_float8x8 dk_acc0[8], dk_acc1[8];
    simdgroup_float8x8 dv_acc0[8], dv_acc1[8];
    _Pragma("clang loop unroll(full)")
    for (uint dt = 0u; dt < 8u; ++dt) {
        dk_acc0[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        dk_acc1[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        dv_acc0[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        dv_acc1[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint q0 = 0u; q0 < L; q0 += 32u) {
        if (tid < 32u) {
            const uint qi = q0 + tid;
            bool q_ok = (qi < L);
            float lv = -INFINITY, dv = 0.0f;
            if (q_ok) {
                const ulong loff = lse_line_base + ulong(qi) * lse_seq_stride;
                lv = lse_ptr[loff];
                if (isfinite(lv)) dv = drow_ptr[loff];
                else { q_ok = false; lv = -INFINITY; }
            }
            q_valid_tg[tid] = q_ok ? 1u : 0u;
            lse_tg[tid] = lv;
            drow_tg[tid] = dv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_q_valid = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 32u; ++i) any_q_valid |= q_valid_tg[i];

        if (any_q_valid == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        simdgroup_float8x8 st_mat[4], dpt_mat[4];
        _Pragma("clang loop unroll(full)")
        for (uint qt = 0u; qt < 4u; ++qt) {
            st_mat[qt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dpt_mat[qt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint ds_idx = 0u; ds_idx < d_slices; ++ds_idx) {
            const uint d_off = ds_idx * 64u;
            const uint active_dt = (d_off + 64u <= D) ? 8u : ((D - d_off + 7u) >> 3u);
            afm_bwd_sg_stage_tile<T>(k, kv_tg, k_base, d_off, KV_LD, L, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 a_frag[8];
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint dt = 0u; dt < 8u; ++dt) {
                    if (dt < active_dt) simdgroup_load(a_frag[dt], kv_tg + kl_off * KV_LD + dt * 8u, KV_LD);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            afm_bwd_sg_stage_tile<T>(q, kv_tg, q0, d_off, KV_LD, L, D, qkv_line_base, qkv_seq_stride, q_valid_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint qt = 0u; qt < 4u; ++qt) {
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < 8u; ++dt) {
                        if (dt < active_dt) {
                            simdgroup_float8x8 qm;
                            simdgroup_load(qm, kv_tg + (qt * 8u) * KV_LD + dt * 8u, KV_LD, ulong2(0, 0), true);
                            simdgroup_multiply_accumulate(st_mat[qt], a_frag[dt], qm, st_mat[qt]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            afm_bwd_sg_stage_tile<T>(v, kv_tg, k_base, d_off, KV_LD, L, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint dt = 0u; dt < 8u; ++dt) {
                    if (dt < active_dt) simdgroup_load(a_frag[dt], kv_tg + kl_off * KV_LD + dt * 8u, KV_LD);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            afm_bwd_sg_stage_tile<T>(da, kv_tg, q0, d_off, KV_LD, L, D, qkv_line_base, qkv_seq_stride, q_valid_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint qt = 0u; qt < 4u; ++qt) {
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < 8u; ++dt) {
                        if (dt < active_dt) {
                            simdgroup_float8x8 dam;
                            simdgroup_load(dam, kv_tg + (qt * 8u) * KV_LD + dt * 8u, KV_LD, ulong2(0, 0), true);
                            simdgroup_multiply_accumulate(dpt_mat[qt], a_frag[dt], dam, dpt_mat[qt]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_active) {
            _Pragma("clang loop unroll(full)")
            for (uint qt = 0u; qt < 4u; ++qt) {
                simdgroup_store(st_mat[qt], p_sg + qt * 8u, 32u);
                simdgroup_store(dpt_mat[qt], ds_sg + qt * 8u, 32u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint q_idx = q0 + lane;
            const bool q_ok = (q_idx < L) && (q_valid_tg[lane] != 0u);
            _Pragma("clang loop unroll(full)")
            for (uint kl = 0u; kl < 8u; ++kl) {
                const uint k_idx = k_sg + kl;
                float pv = 0.0f, ds_val = 0.0f;
                if (q_ok && k_idx < L && k_active_tg[kl_off + kl] != 0u) {
                    float score_l2 = p_sg[kl * 32u + lane] * scale_log2e;
                    if (has_bias) {
                        score_l2 += float(pair_bias[bias_base + ulong(q_idx) * bias_q_stride +
                                                    ulong(k_idx) * bias_k_stride]) * kLog2e;
                    }
                    pv = exp2(score_l2 - lse_tg[lane] * kLog2e);
                    ds_val = pv * (ds_sg[kl * 32u + lane] - drow_tg[lane]);
                }
                p_sg[kl * 32u + lane] = pv;
                ds_sg[kl * 32u + lane] = ds_val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (write_dv) {
            for (uint ds_idx = 0u; ds_idx < d_slices; ++ds_idx) {
                const uint d_off = ds_idx * 64u;
                const uint active_dt = (d_off + 64u <= D) ? 8u : ((D - d_off + 7u) >> 3u);
                afm_bwd_sg_stage_tile<T>(da, kv_tg, q0, d_off, KV_LD, L, D, qkv_line_base, qkv_seq_stride, q_valid_tg, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_active) {
                    _Pragma("clang loop unroll(full)")
                    for (uint qt = 0u; qt < 4u; ++qt) {
                        simdgroup_float8x8 pm;
                        simdgroup_load(pm, p_sg + qt * 8u, 32u);
                        _Pragma("clang loop unroll(full)")
                        for (uint dt = 0u; dt < 8u; ++dt) {
                            if (dt < active_dt) {
                                simdgroup_float8x8 dam;
                                simdgroup_load(dam, kv_tg + (qt * 8u) * KV_LD + dt * 8u, KV_LD);
                                if (ds_idx == 0u) simdgroup_multiply_accumulate(dv_acc0[dt], pm, dam, dv_acc0[dt]);
                                else simdgroup_multiply_accumulate(dv_acc1[dt], pm, dam, dv_acc1[dt]);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (write_dk) {
            for (uint ds_idx = 0u; ds_idx < d_slices; ++ds_idx) {
                const uint d_off = ds_idx * 64u;
                const uint active_dt = (d_off + 64u <= D) ? 8u : ((D - d_off + 7u) >> 3u);
                afm_bwd_sg_stage_tile<T>(q, kv_tg, q0, d_off, KV_LD, L, D, qkv_line_base, qkv_seq_stride, q_valid_tg, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_active) {
                    _Pragma("clang loop unroll(full)")
                    for (uint qt = 0u; qt < 4u; ++qt) {
                        simdgroup_float8x8 dsm;
                        simdgroup_load(dsm, ds_sg + qt * 8u, 32u);
                        _Pragma("clang loop unroll(full)")
                        for (uint dt = 0u; dt < 8u; ++dt) {
                            if (dt < active_dt) {
                                simdgroup_float8x8 qm;
                                simdgroup_load(qm, kv_tg + (qt * 8u) * KV_LD + dt * 8u, KV_LD);
                                if (ds_idx == 0u) simdgroup_multiply_accumulate(dk_acc0[dt], dsm, qm, dk_acc0[dt]);
                                else simdgroup_multiply_accumulate(dk_acc1[dt], dsm, qm, dk_acc1[dt]);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        if (write_dk) {
            afm_bwd_sg_write_o_strip<T>(dk_acc0[0], dk_acc0[1], dk_acc0[2], dk_acc0[3],
                                        p_sg, k_active_tg, kl_off, d_k, qkv_line_base, qkv_seq_stride,
                                        k_sg, 0u, L, D, eff_scale, lane);
            if (D > 32u) afm_bwd_sg_write_o_strip<T>(dk_acc0[4], dk_acc0[5], dk_acc0[6], dk_acc0[7],
                                                     p_sg, k_active_tg, kl_off, d_k, qkv_line_base, qkv_seq_stride,
                                                     k_sg, 32u, L, D, eff_scale, lane);
            if (D > 64u) afm_bwd_sg_write_o_strip<T>(dk_acc1[0], dk_acc1[1], dk_acc1[2], dk_acc1[3],
                                                     p_sg, k_active_tg, kl_off, d_k, qkv_line_base, qkv_seq_stride,
                                                     k_sg, 64u, L, D, eff_scale, lane);
            if (D > 96u) afm_bwd_sg_write_o_strip<T>(dk_acc1[4], dk_acc1[5], dk_acc1[6], dk_acc1[7],
                                                     p_sg, k_active_tg, kl_off, d_k, qkv_line_base, qkv_seq_stride,
                                                     k_sg, 96u, L, D, eff_scale, lane);
        }
        if (write_dv) {
            afm_bwd_sg_write_o_strip<T>(dv_acc0[0], dv_acc0[1], dv_acc0[2], dv_acc0[3],
                                        p_sg, k_active_tg, kl_off, d_v, qkv_line_base, qkv_seq_stride,
                                        k_sg, 0u, L, D, 1.0f, lane);
            if (D > 32u) afm_bwd_sg_write_o_strip<T>(dv_acc0[4], dv_acc0[5], dv_acc0[6], dv_acc0[7],
                                                     p_sg, k_active_tg, kl_off, d_v, qkv_line_base, qkv_seq_stride,
                                                     k_sg, 32u, L, D, 1.0f, lane);
            if (D > 64u) afm_bwd_sg_write_o_strip<T>(dv_acc1[0], dv_acc1[1], dv_acc1[2], dv_acc1[3],
                                                     p_sg, k_active_tg, kl_off, d_v, qkv_line_base, qkv_seq_stride,
                                                     k_sg, 64u, L, D, 1.0f, lane);
            if (D > 96u) afm_bwd_sg_write_o_strip<T>(dv_acc1[4], dv_acc1[5], dv_acc1[6], dv_acc1[7],
                                                     p_sg, k_active_tg, kl_off, d_v, qkv_line_base, qkv_seq_stride,
                                                     k_sg, 96u, L, D, 1.0f, lane);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Portable simdgroup_float8x8 GEMMs: NN, NN->F32, TN, NT (TG = 8 KiB)
// ---------------------------------------------------------------------------
template <typename T, typename OutT, bool TRANS_A, bool TRANS_B>
inline void afm_bwd_gemm_sg_impl(
    device const T* A,
    device const T* B,
    device OutT* C,
    constant AfmBwdGemmParamsGpu& p,
    uint2 gid,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float* As,
    threadgroup float* Bs)
{
    const uint M = p.M, N = p.N, K = p.K;
    if (M == 0u || N == 0u) return;
    const uint row0 = gid.y * 64u;
    const uint col0 = gid.x * 64u;
    if (row0 >= M || col0 >= N) return;

    const uint sg_r0 = (sg >> 1u) * 32u;
    const uint sg_c0 = (sg & 1u) * 32u;
    const ulong lda = ulong(p.ld_a), ldb = ulong(p.ld_b), ldc = ulong(p.ld_c);
    const bool accum = (p.flags & kBwdGemmFlagAccum) != 0u;

    simdgroup_float8x8 acc[4][4];
    _Pragma("clang loop unroll(full)")
    for (uint a = 0u; a < 4u; ++a) {
        _Pragma("clang loop unroll(full)")
        for (uint b = 0u; b < 4u; ++b) {
            acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = tid + i * 128u; // 0..1023
            const uint rc = idx >> 4u;       // 0..63
            const uint kk = idx & 15u;       // 0..15
            const uint gk = k0 + kk;
            const uint gr = row0 + rc;
            const uint gc = col0 + rc;
            if (gr < M && gk < K) {
                const ulong aoff = TRANS_A ? (ulong(gk) * lda + ulong(gr))
                                           : (ulong(gr) * lda + ulong(gk));
                As[rc * 16u + kk] = float(A[aoff]);
            } else {
                As[rc * 16u + kk] = 0.0f;
            }
            if (gc < N && gk < K) {
                const ulong boff = TRANS_B ? (ulong(gc) * ldb + ulong(gk))
                                           : (ulong(gk) * ldb + ulong(gc));
                Bs[rc * 16u + kk] = float(B[boff]);
            } else {
                Bs[rc * 16u + kk] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 am[4], bm[4];
            _Pragma("clang loop unroll(full)")
            for (uint a = 0u; a < 4u; ++a) {
                simdgroup_load(am[a], As + (sg_r0 + a * 8u) * 16u + kk, 16u);
            }
            _Pragma("clang loop unroll(full)")
            for (uint b = 0u; b < 4u; ++b) {
                simdgroup_load(bm[b], Bs + (sg_c0 + b * 8u) * 16u + kk, 16u, ulong2(0, 0), true);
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
                    const uint r = r_base + (idx8 >> 3u);
                    const uint c = c_base + (idx8 & 7u);
                    if (r < M && c < N) {
                        const ulong gidx = ulong(r) * ldc + ulong(c);
                        const float val = accum ? (float(C[gidx]) + sg_out[idx8]) : sg_out[idx8];
                        C[gidx] = OutT(val);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Portable TriMul Recompute + Backward Kernels (TG <= 18 KiB)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_trimul_proj_fwd_plane_sg(
    device const T* x_norm,
    device const T* W_val,
    device const T* W_gate,
    device const float* mask,
    device T* out_plane,
    threadgroup float* tg_X,
    threadgroup float* tg_W0,
    threadgroup float* tg_W1,
    constant AfmTriMulBwdParamsGpu& p,
    uint M, uint LL, ulong LL64, uint c_eff, uint c_rem, uint row0, uint col0, uint tid, uint sg_id)
{
    constexpr uint X_STRIDE = 36u, W_STRIDE = 36u;
    const uint sg_row0 = sg_id * 16u;
    const bool has_mask = (p.flags & 2u) != 0u;
    const ulong C64 = ulong(p.C);

    simdgroup_float8x8 v_acc[2][4], g_acc[2][4];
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
            const uint r = idx >> 5u, kk = idx & 31u;
            const uint m = row0 + r, k = k0 + kk;
            tg_X[r * X_STRIDE + kk] = (m < M && k < p.C) ? float(x_norm[ulong(m) * C64 + ulong(k)]) : 0.0f;
        }
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint cc = idx >> 5u, kk = idx & 31u;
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
            simdgroup_float8x8 af[2];
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 2u; ++rm) {
                simdgroup_load(af[rm], tg_X + (sg_row0 + rm * 8u) * X_STRIDE + kk8 * 8u, X_STRIDE);
            }
            _Pragma("clang loop unroll(full)")
            for (uint cn = 0u; cn < 4u; ++cn) {
                simdgroup_float8x8 wv, wg;
                simdgroup_load(wv, tg_W0 + (kk8 * 8u) * W_STRIDE + cn * 8u, W_STRIDE);
                simdgroup_load(wg, tg_W1 + (kk8 * 8u) * W_STRIDE + cn * 8u, W_STRIDE);
                _Pragma("clang loop unroll(full)")
                for (uint rm = 0u; rm < 2u; ++rm) {
                    simdgroup_multiply_accumulate(v_acc[rm][cn], af[rm], wv, v_acc[rm][cn]);
                    simdgroup_multiply_accumulate(g_acc[rm][cn], af[rm], wg, g_acc[rm][cn]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 2u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            thread auto& ve = v_acc[rm][cn].thread_elements();
            thread auto& ge = g_acc[rm][cn].thread_elements();
            ve[0] = ve[0] * afm_bwd_sg_sigmoid(ge[0]);
            ve[1] = ve[1] * afm_bwd_sg_sigmoid(ge[1]);
            simdgroup_store(v_acc[rm][cn], tg_X + (sg_row0 + rm * 8u) * X_STRIDE + cn * 8u, X_STRIDE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
        const uint c_loc = idx >> 6u, m_loc = idx & 63u;
        const uint c_local = col0 + c_loc, m = row0 + m_loc;
        if (m >= M || c_local >= c_eff) continue;
        const uint b_idx = (p.B == 1u) ? 0u : afm_bwd_sg_udiv(m, LL);
        const uint ij = m - b_idx * LL;
        const ulong dst_idx = (ulong(b_idx) * ulong(p.c_chunk) + ulong(c_local)) * LL64 + ulong(ij);
        const float mval = has_mask ? mask[m] : 1.0f;
        out_plane[dst_idx] = (mval == 0.0f) ? T(0.0f) : T(tg_X[m_loc * X_STRIDE + c_loc] * mval);
    }
}

template <typename T, bool TRANS_A, bool TRANS_B>
inline void afm_trimul_mat_ll_sg(
    device const T* A_p,
    device const T* B_p,
    device T* C_p,
    threadgroup float* tg_buf,
    uint L, uint i0, uint j0, uint tid, uint sg_id)
{
    constexpr uint A_STRIDE = 36u, B_STRIDE = 68u;
    const uint sg_r = (sg_id >> 1u) * 32u;
    const uint sg_c = (sg_id & 1u) * 32u;
    const ulong L64 = ulong(L);
    threadgroup float* tg_A = tg_buf;
    threadgroup float* tg_B = tg_buf + 2304u;

    simdgroup_float8x8 acc[4][4];
    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 4u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            acc[rm][cn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < L; k0 += 32u) {
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint r = idx >> 5u, kk = idx & 31u;
            const uint i = i0 + r, j = j0 + r, k = k0 + kk;
            if (i < L && k < L) {
                const ulong aoff = TRANS_A ? (ulong(k) * L64 + ulong(i)) : (ulong(i) * L64 + ulong(k));
                tg_A[r * A_STRIDE + kk] = float(A_p[aoff]);
            } else {
                tg_A[r * A_STRIDE + kk] = 0.0f;
            }
            if (j < L && k < L) {
                const ulong boff = TRANS_B ? (ulong(j) * L64 + ulong(k)) : (ulong(k) * L64 + ulong(j));
                tg_B[kk * B_STRIDE + r] = float(B_p[boff]);
            } else {
                tg_B[kk * B_STRIDE + r] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint kk8 = 0u; kk8 < 4u; ++kk8) {
            simdgroup_float8x8 af[4], bf[4];
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 4u; ++rm) simdgroup_load(af[rm], tg_A + (sg_r + rm * 8u) * A_STRIDE + kk8 * 8u, A_STRIDE);
            _Pragma("clang loop unroll(full)")
            for (uint cn = 0u; cn < 4u; ++cn) simdgroup_load(bf[cn], tg_B + (kk8 * 8u) * B_STRIDE + (sg_c + cn * 8u), B_STRIDE);
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 4u; ++rm) {
                _Pragma("clang loop unroll(full)")
                for (uint cn = 0u; cn < 4u; ++cn) {
                    simdgroup_multiply_accumulate(acc[rm][cn], af[rm], bf[cn], acc[rm][cn]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* tg_C = tg_buf;
    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 4u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            simdgroup_store(acc[rm][cn], tg_C + (sg_r + rm * 8u) * 64u + (sg_c + cn * 8u), 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
        const uint r = idx >> 6u, c = idx & 63u;
        const uint i = i0 + r, j = j0 + c;
        if (i < L && j < L) C_p[ulong(i) * L64 + ulong(j)] = T(tg_C[idx]);
    }
}

template <typename T>
inline void afm_trimul_out_bwd_sg_impl(
    device const T* Y_ln,
    device const T* x_norm,
    device const T* W_out,
    device const T* W_g,
    device const T* d_out,
    device T* d_proj,
    device T* d_g,
    threadgroup float* tg_buf,
    constant AfmTriMulBwdParamsGpu& p,
    uint3 gid, uint tid, uint sg_id)
{
    if (p.B == 0u || p.L == 0u || p.C == 0u || p.Cm == 0u) return;
    const ulong M64 = ulong(p.B) * ulong(p.L) * ulong(p.L);
    if (M64 == 0u || M64 > ulong(0x7fffffffu)) return;
    const uint M = uint(M64), col0 = gid.x * 64u, row0 = gid.y * 64u;
    if (row0 >= M || col0 >= p.C) return;

    constexpr uint A_STRIDE = 36u, B_STRIDE = 68u;
    const uint sg_r = (sg_id >> 1u) * 32u, sg_c = (sg_id & 1u) * 32u;
    const ulong C64 = ulong(p.C), Cm64 = ulong(p.Cm);
    threadgroup float* tg_A = tg_buf;
    threadgroup float* tg_B = tg_buf + 2304u;

    simdgroup_float8x8 v_acc[4][4], g_acc[4][4];
    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 4u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            v_acc[rm][cn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            g_acc[rm][cn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < p.Cm; k0 += 32u) {
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint r = idx >> 5u, kk = idx & 31u;
            const uint m = row0 + r, c = col0 + r, k = k0 + kk;
            tg_A[r * A_STRIDE + kk] = (m < M && k < p.Cm) ? float(Y_ln[ulong(m) * Cm64 + ulong(k)]) : 0.0f;
            tg_B[kk * B_STRIDE + r] = (c < p.C && k < p.Cm) ? float(W_out[ulong(c) * Cm64 + ulong(k)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint kk8 = 0u; kk8 < 4u; ++kk8) {
            simdgroup_float8x8 af[4], bf[4];
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 4u; ++rm) simdgroup_load(af[rm], tg_A + (sg_r + rm * 8u) * A_STRIDE + kk8 * 8u, A_STRIDE);
            _Pragma("clang loop unroll(full)")
            for (uint cn = 0u; cn < 4u; ++cn) simdgroup_load(bf[cn], tg_B + (kk8 * 8u) * B_STRIDE + (sg_c + cn * 8u), B_STRIDE);
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 4u; ++rm) {
                _Pragma("clang loop unroll(full)")
                for (uint cn = 0u; cn < 4u; ++cn) simdgroup_multiply_accumulate(v_acc[rm][cn], af[rm], bf[cn], v_acc[rm][cn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k0 = 0u; k0 < p.C; k0 += 32u) {
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint r = idx >> 5u, kk = idx & 31u;
            const uint m = row0 + r, c = col0 + r, k = k0 + kk;
            tg_A[r * A_STRIDE + kk] = (m < M && k < p.C) ? float(x_norm[ulong(m) * C64 + ulong(k)]) : 0.0f;
            tg_B[kk * B_STRIDE + r] = (c < p.C && k < p.C) ? float(W_g[ulong(c) * C64 + ulong(k)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint kk8 = 0u; kk8 < 4u; ++kk8) {
            simdgroup_float8x8 af[4], bf[4];
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 4u; ++rm) simdgroup_load(af[rm], tg_A + (sg_r + rm * 8u) * A_STRIDE + kk8 * 8u, A_STRIDE);
            _Pragma("clang loop unroll(full)")
            for (uint cn = 0u; cn < 4u; ++cn) simdgroup_load(bf[cn], tg_B + (kk8 * 8u) * B_STRIDE + (sg_c + cn * 8u), B_STRIDE);
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 4u; ++rm) {
                _Pragma("clang loop unroll(full)")
                for (uint cn = 0u; cn < 4u; ++cn) simdgroup_multiply_accumulate(g_acc[rm][cn], af[rm], bf[cn], g_acc[rm][cn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* tg_V = tg_buf;
    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 4u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            simdgroup_store(v_acc[rm][cn], tg_V + (sg_r + rm * 8u) * 64u + (sg_c + cn * 8u), 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Write d_proj & d_g using per-element sigmoid stored via tg_V + second pass from g_acc.
    // Reuse g_acc[rm][cn] in registers via ABI-safe element staging into tg_V (one 32x32 strip per SG).
    for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
        const uint r = idx >> 6u, c_loc = idx & 63u;
        const uint m = row0 + r, c = col0 + c_loc;
        if (m < M && c < p.C) tg_V[idx] = tg_V[idx] * float(d_out[ulong(m) * C64 + ulong(c)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Store sig(g) directly via element transform on g_acc, and reuse tg_buf+0..4095 for d_proj/d_g.
    // Actually overwrite sg-owned slices safely via tg_buf (4480 floats >= 4096):
    // Keep v * d_out in tg_buf[0..4095], write d_g & d_proj in one 8x8 tile at a time using tg_buf+4096!
    threadgroup float* sg_g = tg_buf + 4096u + sg_id * 64u;
    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 4u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            simdgroup_store(g_acc[rm][cn], sg_g, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint r_base = sg_r + rm * 8u;
            const uint c_base = sg_c + cn * 8u;
            _Pragma("clang loop unroll(full)")
            for (uint t = 0u; t < 2u; ++t) {
                const uint lane_id = (tid & 31u) + t * 32u;
                const uint lr = r_base + (lane_id >> 3u);
                const uint lc = c_base + (lane_id & 7u);
                const uint m = row0 + lr;
                const uint c = col0 + lc;
                if (m < M && c < p.C) {
                    const ulong oidx = ulong(m) * C64 + ulong(c);
                    const float sg_val = afm_bwd_sg_sigmoid(sg_g[lane_id]);
                    const float dout = float(d_out[oidx]);
                    d_proj[oidx] = T(dout * sg_val);
                    d_g[oidx] = T(tg_V[lr * 64u + lc] * sg_val * (1.0f - sg_val));
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <typename T>
inline void afm_trimul_proj_bwd_plane_sg_impl(
    device const T* x_norm,
    device const T* W_val,
    device const T* W_gate,
    device const float* mask,
    device const T* d_plane,
    device T* dp_out,
    device T* dg_out,
    threadgroup float* tg_X,
    threadgroup float* tg_W0,
    threadgroup float* tg_W1,
    constant AfmTriMulBwdParamsGpu& p,
    uint3 gid, uint tid, uint sg_id)
{
    if (p.B == 0u || p.L == 0u || p.C == 0u || p.Cm == 0u ||
        p.c_chunk == 0u || p.c_start >= p.Cm) return;
    const ulong LL64 = ulong(p.L) * ulong(p.L);
    const ulong M64 = ulong(p.B) * LL64;
    if (LL64 == 0u || M64 == 0u || M64 > ulong(0x7fffffffu)) return;
    const uint LL = uint(LL64), M = uint(M64);
    const uint c_eff = min(p.c_chunk, p.Cm - p.c_start);
    const uint col0 = gid.x * 32u, row0 = gid.y * 64u;
    if (row0 >= M || col0 >= c_eff) return;

    constexpr uint X_STRIDE = 36u, W_STRIDE = 36u;
    const uint sg_row0 = sg_id * 16u;
    const uint c_rem = min(32u, c_eff - col0);
    const bool has_mask = (p.flags & 2u) != 0u;
    const ulong C64 = ulong(p.C), cc64 = ulong(p.c_chunk);

    simdgroup_float8x8 v_acc[2][4], g_acc[2][4];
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
            const uint r = idx >> 5u, kk = idx & 31u;
            const uint m = row0 + r, k = k0 + kk;
            tg_X[r * X_STRIDE + kk] = (m < M && k < p.C) ? float(x_norm[ulong(m) * C64 + ulong(k)]) : 0.0f;
        }
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint cc = idx >> 5u, kk = idx & 31u;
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
            simdgroup_float8x8 af[2];
            _Pragma("clang loop unroll(full)")
            for (uint rm = 0u; rm < 2u; ++rm) simdgroup_load(af[rm], tg_X + (sg_row0 + rm * 8u) * X_STRIDE + kk8 * 8u, X_STRIDE);
            _Pragma("clang loop unroll(full)")
            for (uint cn = 0u; cn < 4u; ++cn) {
                simdgroup_float8x8 wv, wg;
                simdgroup_load(wv, tg_W0 + (kk8 * 8u) * W_STRIDE + cn * 8u, W_STRIDE);
                simdgroup_load(wg, tg_W1 + (kk8 * 8u) * W_STRIDE + cn * 8u, W_STRIDE);
                _Pragma("clang loop unroll(full)")
                for (uint rm = 0u; rm < 2u; ++rm) {
                    simdgroup_multiply_accumulate(v_acc[rm][cn], af[rm], wv, v_acc[rm][cn]);
                    simdgroup_multiply_accumulate(g_acc[rm][cn], af[rm], wg, g_acc[rm][cn]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store p into tg_X[m_loc*36+c_loc] and gather d_plane into tg_W0[c_loc*36+m_loc%32]?
    // Simpler: store v_acc & g_acc using ABI-safe per-SG 8x8 tiles in tg_W0/tg_W1 (1024 floats each >= 4*64)!
    // First store v_acc into tg_X[64, 36] (2304 floats).
    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 2u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            simdgroup_store(v_acc[rm][cn], tg_X + (sg_row0 + rm * 8u) * X_STRIDE + cn * 8u, X_STRIDE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* sg_g = tg_W0 + sg_id * 64u;
    const uint lane = tid & 31u;
    _Pragma("clang loop unroll(full)")
    for (uint rm = 0u; rm < 2u; ++rm) {
        _Pragma("clang loop unroll(full)")
        for (uint cn = 0u; cn < 4u; ++cn) {
            simdgroup_store(g_acc[rm][cn], sg_g, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint m_base = sg_row0 + rm * 8u;
            const uint c_base = cn * 8u;
            _Pragma("clang loop unroll(full)")
            for (uint t = 0u; t < 2u; ++t) {
                const uint id8 = lane + t * 32u;
                const uint ml = m_base + (id8 >> 3u);
                const uint cl = c_base + (id8 & 7u);
                const uint m = row0 + ml, c_local = col0 + cl;
                if (m < M && c_local < c_eff) {
                    const ulong oidx = ulong(m) * cc64 + ulong(c_local);
                    const float mval = has_mask ? mask[m] : 1.0f;
                    if (mval == 0.0f) {
                        dp_out[oidx] = T(0.0f);
                        dg_out[oidx] = T(0.0f);
                    } else {
                        const uint b_idx = (p.B == 1u) ? 0u : afm_bwd_sg_udiv(m, LL);
                        const uint ij = m - b_idx * LL;
                        const float da = float(d_plane[(ulong(b_idx) * cc64 + ulong(c_local)) * LL64 + ulong(ij)]);
                        const float sg_val = afm_bwd_sg_sigmoid(sg_g[id8]);
                        const float dam = da * mval;
                        dp_out[oidx] = T(dam * sg_val);
                        dg_out[oidx] = T(dam * tg_X[ml * X_STRIDE + cl] * sg_val * (1.0f - sg_val));
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel Instantiations (BF16 / FP16 / FP32)
// ---------------------------------------------------------------------------
#define DEFINE_AFM_BWD_SG_KERNELS(SFX, T)                                     \
kernel void afm_bwd_triattn_prep_##SFX(                                       \
    device const T* out [[buffer(0)]],                                        \
    device const T* d_out [[buffer(1)]],                                      \
    device const float* lse [[buffer(2)]],                                    \
    device const T* gate [[buffer(3)]],                                       \
    device T* da_out [[buffer(4)]],                                           \
    device T* d_gate [[buffer(5)]],                                           \
    device float* drow_out [[buffer(6)]],                                     \
    constant AfmBwdPrepParamsGpu& p [[buffer(7)]],                            \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    afm_bwd_attn_prep_impl<T>(out, d_out, lse, gate, da_out, d_gate, drow_out, p, gid, sg_id, lane); \
}                                                                             \
kernel void afm_bwd_sapb_prep_##SFX(                                          \
    device const T* out [[buffer(0)]],                                        \
    device const T* d_out [[buffer(1)]],                                      \
    device const float* lse [[buffer(2)]],                                    \
    device const T* gate [[buffer(3)]],                                       \
    device T* da_out [[buffer(4)]],                                           \
    device T* d_gate [[buffer(5)]],                                           \
    device float* drow_out [[buffer(6)]],                                     \
    constant AfmBwdPrepParamsGpu& p [[buffer(7)]],                            \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    afm_bwd_attn_prep_impl<T>(out, d_out, lse, gate, da_out, d_gate, drow_out, p, gid, sg_id, lane); \
}                                                                             \
kernel void afm_bwd_triattn_db_reduce_##SFX(                                  \
    device const float* dBslab [[buffer(0)]],                                 \
    device T* d_pair_bias [[buffer(1)]],                                      \
    constant TriAttnBwdParamsGpu& p [[buffer(2)]],                            \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]])                                 \
{                                                                             \
    afm_bwd_triattn_db_reduce_impl<T>(dBslab, d_pair_bias, p, gid, tid);      \
}                                                                             \
kernel void afm_bwd_ln_2pass_##SFX(                                           \
    device const T* x [[buffer(0)]],                                          \
    device const float* gamma [[buffer(1)]],                                  \
    device const float* beta [[buffer(2)]],                                   \
    device T* out [[buffer(3)]],                                              \
    constant AfmBwdLnParamsGpu& p [[buffer(4)]],                              \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    afm_bwd_ln_2pass_impl<T>(x, gamma, beta, out, p, gid, sg_id, lane);       \
}                                                                             \
kernel void afm_bwd_ln_dx_##SFX(                                              \
    device const T* x [[buffer(0)]],                                          \
    device const float* dxn_f32 [[buffer(1)]],                                \
    device const float* gamma [[buffer(2)]],                                  \
    device const float* mask [[buffer(3)]],                                   \
    device const T* d_out_res [[buffer(4)]],                                  \
    device T* d_x [[buffer(5)]],                                              \
    device float2* stats_out [[buffer(6)]],                                   \
    constant AfmBwdLnParamsGpu& p [[buffer(7)]],                              \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    afm_bwd_ln_dx_impl<T>(x, dxn_f32, gamma, mask, d_out_res, d_x, stats_out, p, gid, sg_id, lane); \
}                                                                             \
kernel void afm_bwd_ln_dgb_partials_##SFX(                                    \
    device const T* x [[buffer(0)]],                                          \
    device const float* dxn_f32 [[buffer(1)]],                                \
    device const float2* stats [[buffer(2)]],                                 \
    device const float* mask [[buffer(3)]],                                   \
    device float* part_dg [[buffer(4)]],                                      \
    device float* part_db [[buffer(5)]],                                      \
    constant AfmBwdLnParamsGpu& p [[buffer(6)]],                              \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint3 tid3 [[thread_position_in_threadgroup]])                            \
{                                                                             \
    threadgroup float tg_dg[128u];                                            \
    threadgroup float tg_db[128u];                                            \
    afm_bwd_ln_dgb_partials_impl<T>(x, dxn_f32, stats, mask, part_dg, part_db, tg_dg, tg_db, p, gid, tid3.xy); \
}                                                                             \
kernel void afm_bwd_sum_rows_partials_##SFX(                                  \
    device const T* src [[buffer(0)]],                                        \
    device float* part_out [[buffer(1)]],                                     \
    constant AfmBwdLnParamsGpu& p [[buffer(2)]],                              \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint3 tid3 [[thread_position_in_threadgroup]])                            \
{                                                                             \
    threadgroup float tg_sum[128u];                                           \
    afm_bwd_sum_rows_partials_impl<T>(src, part_out, tg_sum, p, gid, tid3.xy);\
}                                                                             \
kernel void afm_bwd_swiglu_act_##SFX(                                         \
    device T* g_inout [[buffer(0)]],                                          \
    device T* v_inout [[buffer(1)]],                                          \
    device T* dh_to_h [[buffer(2)]],                                          \
    constant uint& n [[buffer(3)]],                                           \
    uint tid [[thread_position_in_grid]])                                     \
{                                                                             \
    if (tid >= n) return;                                                     \
    const float g = float(g_inout[tid]);                                      \
    const float v = float(v_inout[tid]);                                      \
    const float dh = float(dh_to_h[tid]);                                     \
    const float sg = afm_bwd_sg_sigmoid(g);                                   \
    const float silu_g = g * sg;                                              \
    const float d_silu = sg * (1.0f + g * (1.0f - sg));                       \
    dh_to_h[tid] = T(silu_g * v);                                             \
    g_inout[tid] = T(dh * v * d_silu);                                        \
    v_inout[tid] = T(dh * silu_g);                                            \
}                                                                             \
kernel void afm_bwd_cast_f32_to_##SFX(                                        \
    device const float* src [[buffer(0)]],                                    \
    device T* dst [[buffer(1)]],                                              \
    constant uint& n [[buffer(2)]],                                           \
    uint tid [[thread_position_in_grid]])                                     \
{                                                                             \
    if (tid < n) dst[tid] = T(src[tid]);                                      \
}                                                                             \
kernel void afm_trimul_bwd_sanitize_ln_##SFX(                                 \
    device const T* z [[buffer(0)]],                                          \
    device const float* mask [[buffer(1)]],                                   \
    device const float* ln_in_g [[buffer(2)]],                                \
    device const float* ln_in_b [[buffer(3)]],                                \
    device T* x_norm [[buffer(4)]],                                           \
    constant AfmTriMulBwdParamsGpu& p [[buffer(5)]],                          \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    afm_trimul_bwd_sanitize_ln_impl<T>(z, mask, ln_in_g, ln_in_b, x_norm, p, gid, sg_id, lane); \
}                                                                             \
kernel void afm_trimul_bwd_plane_ln_fwd_##SFX(                                \
    device const T* Y_plane [[buffer(0)]],                                    \
    device const float* ln_out_g [[buffer(1)]],                               \
    device const float* ln_out_b [[buffer(2)]],                               \
    device T* Y_ln [[buffer(3)]],                                             \
    constant AfmTriMulBwdParamsGpu& p [[buffer(4)]],                          \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    threadgroup float tg_stat[128u];                                          \
    threadgroup float row_mean[32u];                                          \
    threadgroup float row_inv[32u];                                           \
    threadgroup T tg_tr[32u * 33u];                                           \
    afm_trimul_bwd_plane_ln_fwd_impl<T>(Y_plane, ln_out_g, ln_out_b, Y_ln, tg_stat, row_mean, row_inv, tg_tr, p, gid, sg_id, lane); \
}                                                                             \
kernel void afm_trimul_bwd_plane_ln_bwd_##SFX(                                \
    device const T* Y_plane [[buffer(0)]],                                    \
    device const T* dY_ln [[buffer(1)]],                                      \
    device const float* ln_out_g [[buffer(2)]],                               \
    device T* dY_plane [[buffer(3)]],                                         \
    device float2* stats_out [[buffer(4)]],                                   \
    constant AfmTriMulBwdParamsGpu& p [[buffer(5)]],                          \
    constant uint& write_stats [[buffer(6)]],                                 \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    threadgroup float tg_stat[128u];                                          \
    threadgroup float row_mean[32u];                                          \
    threadgroup float row_inv[32u];                                           \
    threadgroup float row_c1[32u];                                            \
    threadgroup float row_c2[32u];                                            \
    threadgroup T tg_tr[32u * 33u];                                           \
    afm_trimul_bwd_plane_ln_bwd_impl<T>(Y_plane, dY_ln, ln_out_g, dY_plane, stats_out, \
        tg_stat, row_mean, row_inv, row_c1, row_c2, tg_tr, p, write_stats, gid, sg_id, lane); \
}                                                                             \
kernel void afm_trimul_bwd_plane_ln_dgb_partials_##SFX(                       \
    device const T* Y_plane [[buffer(0)]],                                    \
    device const T* dY_ln [[buffer(1)]],                                      \
    device const float2* stats [[buffer(2)]],                                 \
    device float* part_dg [[buffer(3)]],                                      \
    device float* part_db [[buffer(4)]],                                      \
    constant AfmBwdLnParamsGpu& p [[buffer(5)]],                              \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    afm_trimul_bwd_plane_ln_dgb_partials_impl<T>(Y_plane, dY_ln, stats, part_dg, part_db, p, gid, sg_id, lane); \
}                                                                             \
kernel void afm_triattn_dq_db_sg_##SFX(                                       \
    device const T* q [[buffer(0)]],                                          \
    device const T* k [[buffer(1)]],                                          \
    device const T* v [[buffer(2)]],                                          \
    device const T* da [[buffer(3)]],                                         \
    device const T* pair_bias [[buffer(4)]],                                  \
    device const float* mask [[buffer(5)]],                                   \
    device const float* lse [[buffer(6)]],                                    \
    device const float* drow [[buffer(7)]],                                   \
    device T* d_q [[buffer(8)]],                                              \
    device float* dBslab [[buffer(9)]],                                       \
    constant TriAttnBwdParamsGpu& p [[buffer(10)]],                           \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]],                                  \
    uint3 tgid [[threadgroup_position_in_grid]])                              \
{                                                                             \
    threadgroup float kv_tg[32u * 64u];                                       \
    threadgroup float s_tg[32u * 32u];                                        \
    threadgroup float dp_tg[32u * 32u];                                       \
    threadgroup float lse_tg[32u];                                            \
    threadgroup float drow_tg[32u];                                           \
    threadgroup uint k_active_tg[32u];                                        \
    threadgroup uint q_valid_tg[32u];                                         \
    if (p.B == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 64u) return;\
    const uint q_base = tgid.x * 32u, bh = tgid.z;                            \
    const uint b = afm_bwd_sg_udiv(bh, p.H), h = bh - b * p.H;                \
    if (q_base >= p.L || b >= p.B) return;                                    \
    const bool is_ending = (p.flags & kTriFlagEnding) != 0u;                  \
    const bool has_bias  = (p.flags & kTriFlagHasBias) != 0u;                 \
    const bool bias_bhlh = (p.flags & kTriFlagBiasBhlh) != 0u;                \
    const bool bias_tr   = (p.flags & kTriFlagBiasTranspose) != 0u;           \
    const bool has_mask  = (p.flags & kTriFlagHasMask) != 0u;                 \
    const bool write_dq  = (p.write_dq != 0u);                                \
    const bool write_db  = (p.write_db != 0u) && has_bias && (p.S > 0u);      \
    const ulong L = ulong(p.L), H = ulong(p.H), D = ulong(p.D);               \
    const ulong hd_stride = H * D, row_stride = L * hd_stride;                \
    const ulong qkv_seq_stride = is_ending ? row_stride : hd_stride;          \
    const ulong mask_seq_stride = is_ending ? L : 1ul;                        \
    const ulong bias_base = bias_bhlh ? ((ulong(b) * H + ulong(h)) * L * L)   \
                                      : (ulong(b) * L * L * H + ulong(h));    \
    const ulong stride_i = bias_bhlh ? L : (L * H), stride_j = bias_bhlh ? 1ul : H; \
    const ulong bias_q_stride = bias_tr ? stride_j : stride_i;                \
    const ulong bias_k_stride = bias_tr ? stride_i : stride_j;                \
    const ulong lse_seq_stride = is_ending ? (L * H) : H;                     \
    const uint n_slabs = write_db ? p.S : p.L;                                \
    const uint slab = tgid.y;                                                 \
    if (slab >= n_slabs) return;                                              \
    const uint rc_begin = write_db ? uint((ulong(slab) * L) / ulong(p.S)) : slab; \
    const uint rc_end = write_db ? uint((ulong(slab + 1u) * L) / ulong(p.S)) : (slab + 1u); \
    const ulong dbslab_base = write_db                                        \
        ? (((ulong(slab) * ulong(p.B) + ulong(b)) * H + ulong(h)) * L * L)    \
        : 0ul;                                                                \
    for (uint rc = rc_begin; rc < rc_end; ++rc) {                             \
        const bool is_first_rc = (rc == rc_begin);                            \
        const ulong qkv_line_base = ulong(b) * L * row_stride +               \
            (is_ending ? (ulong(rc) * hd_stride) : (ulong(rc) * row_stride)) + ulong(h) * D; \
        const ulong mask_line_base = ulong(b) * L * L + (is_ending ? ulong(rc) : (ulong(rc) * L)); \
        const ulong lse_line_base = is_ending                                 \
            ? ((ulong(b) * L * L + ulong(rc)) * H + ulong(h))                 \
            : (((ulong(b) * L + ulong(rc)) * L) * H + ulong(h));              \
        afm_flash_dq_db_sg_impl<T>(                                           \
            q, k, v, da, pair_bias, mask, lse, drow, d_q, dBslab, nullptr,    \
            qkv_line_base, qkv_seq_stride, mask_line_base, mask_seq_stride,   \
            bias_base, bias_q_stride, bias_k_stride, lse_line_base, lse_seq_stride, dbslab_base, \
            p.L, p.D, p.scale, has_bias, has_mask, false,                     \
            write_dq, write_db, is_first_rc, false,                           \
            q_base, tid, sg_id, lane, kv_tg, s_tg, dp_tg, lse_tg, drow_tg, k_active_tg, q_valid_tg); \
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); \
    }                                                                         \
}                                                                             \
kernel void afm_triattn_dkv_sg_##SFX(                                         \
    device const T* q [[buffer(0)]],                                          \
    device const T* k [[buffer(1)]],                                          \
    device const T* v [[buffer(2)]],                                          \
    device const T* da [[buffer(3)]],                                         \
    device const T* pair_bias [[buffer(4)]],                                  \
    device const float* mask [[buffer(5)]],                                   \
    device const float* lse [[buffer(6)]],                                    \
    device const float* drow [[buffer(7)]],                                   \
    device T* d_k [[buffer(8)]],                                              \
    device T* d_v [[buffer(9)]],                                              \
    constant TriAttnBwdParamsGpu& p [[buffer(10)]],                           \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]],                                  \
    uint3 tgid [[threadgroup_position_in_grid]])                              \
{                                                                             \
    threadgroup float kv_tg[32u * 64u];                                       \
    threadgroup float p_tg[32u * 32u];                                        \
    threadgroup float ds_tg[32u * 32u];                                       \
    threadgroup float lse_tg[32u];                                            \
    threadgroup float drow_tg[32u];                                           \
    threadgroup uint k_active_tg[32u];                                        \
    threadgroup uint q_valid_tg[32u];                                         \
    if (p.B == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 64u) return;\
    const uint k_base = tgid.x * 32u, rc = tgid.y, bh = tgid.z;               \
    const uint b = afm_bwd_sg_udiv(bh, p.H), h = bh - b * p.H;                \
    if (k_base >= p.L || rc >= p.L || b >= p.B) return;                       \
    const bool is_ending = (p.flags & kTriFlagEnding) != 0u;                  \
    const bool has_bias  = (p.flags & kTriFlagHasBias) != 0u;                 \
    const bool bias_bhlh = (p.flags & kTriFlagBiasBhlh) != 0u;                \
    const bool bias_tr   = (p.flags & kTriFlagBiasTranspose) != 0u;           \
    const bool has_mask  = (p.flags & kTriFlagHasMask) != 0u;                 \
    const ulong L = ulong(p.L), H = ulong(p.H), D = ulong(p.D);               \
    const ulong hd_stride = H * D, row_stride = L * hd_stride;                \
    const ulong qkv_seq_stride = is_ending ? row_stride : hd_stride;          \
    const ulong qkv_line_base = ulong(b) * L * row_stride +                   \
        (is_ending ? (ulong(rc) * hd_stride) : (ulong(rc) * row_stride)) + ulong(h) * D; \
    const ulong mask_seq_stride = is_ending ? L : 1ul;                        \
    const ulong mask_line_base = ulong(b) * L * L + (is_ending ? ulong(rc) : (ulong(rc) * L)); \
    const ulong bias_base = bias_bhlh ? ((ulong(b) * H + ulong(h)) * L * L)   \
                                      : (ulong(b) * L * L * H + ulong(h));    \
    const ulong stride_i = bias_bhlh ? L : (L * H), stride_j = bias_bhlh ? 1ul : H; \
    const ulong bias_q_stride = bias_tr ? stride_j : stride_i;                \
    const ulong bias_k_stride = bias_tr ? stride_i : stride_j;                \
    const ulong lse_line_base = is_ending                                     \
        ? ((ulong(b) * L * L + ulong(rc)) * H + ulong(h))                     \
        : (((ulong(b) * L + ulong(rc)) * L) * H + ulong(h));                  \
    const ulong lse_seq_stride = is_ending ? (L * H) : H;                     \
    afm_flash_dkv_sg_impl<T>(                                                 \
        q, k, v, da, pair_bias, mask, lse, drow, d_k, d_v,                    \
        qkv_line_base, qkv_seq_stride, mask_line_base, mask_seq_stride,       \
        bias_base, bias_q_stride, bias_k_stride, lse_line_base, lse_seq_stride,\
        p.L, p.D, p.scale, has_bias, has_mask, false,                         \
        p.write_dk != 0u, p.write_dv != 0u,                                   \
        k_base, tid, sg_id, lane, kv_tg, p_tg, ds_tg, lse_tg, drow_tg, k_active_tg, q_valid_tg); \
}                                                                             \
kernel void afm_sapb_dq_db_sg_##SFX(                                          \
    device const T* q [[buffer(0)]],                                          \
    device const T* k [[buffer(1)]],                                          \
    device const T* v [[buffer(2)]],                                          \
    device const T* da [[buffer(3)]],                                         \
    device const T* pair_bias [[buffer(4)]],                                  \
    device const float* seq_mask [[buffer(5)]],                               \
    device const float* lse [[buffer(6)]],                                    \
    device const float* drow [[buffer(7)]],                                   \
    device T* d_q [[buffer(8)]],                                              \
    device T* d_pair_bias [[buffer(9)]],                                      \
    constant SingleApbBwdParamsGpu& p [[buffer(10)]],                         \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]],                                  \
    uint3 tgid [[threadgroup_position_in_grid]])                              \
{                                                                             \
    threadgroup float kv_tg[32u * 64u];                                       \
    threadgroup float s_tg[32u * 32u];                                        \
    threadgroup float dp_tg[32u * 32u];                                       \
    threadgroup float lse_tg[32u];                                            \
    threadgroup float drow_tg[32u];                                           \
    threadgroup uint k_active_tg[32u];                                        \
    threadgroup uint q_valid_tg[32u];                                         \
    if (p.B == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 128u) return;\
    const uint q_base = tgid.x * 32u, h = tgid.y, b = tgid.z;                 \
    if (q_base >= p.L || h >= p.H || b >= p.B) return;                        \
    const bool has_bias = (p.flags & kSapbFlagHasPairBias) != 0u;             \
    const bool has_mask = (p.flags & kSapbFlagHasSeqMask) != 0u;              \
    const bool bias_bhlh = (p.flags & kSapbFlagBiasBhlh) != 0u;               \
    const ulong L = ulong(p.L), H = ulong(p.H), D = ulong(p.D);               \
    const ulong hd = H * D;                                                   \
    const ulong qkv_line_base = ulong(b) * L * hd + ulong(h) * D;             \
    const ulong mask_line_base = ulong(b) * L;                                \
    const ulong bias_base = bias_bhlh ? ((ulong(b) * H + ulong(h)) * L * L)   \
                                      : (ulong(b) * L * L * H + ulong(h));    \
    const ulong bias_q_stride = bias_bhlh ? L : (L * H);                      \
    const ulong bias_k_stride = bias_bhlh ? 1ul : H;                          \
    const ulong lse_line_base = ulong(b) * L * H + ulong(h);                  \
    afm_flash_dq_db_sg_impl<T>(                                               \
        q, k, v, da, pair_bias, seq_mask, lse, drow, d_q, nullptr, d_pair_bias,\
        qkv_line_base, hd, mask_line_base, 1ul,                               \
        bias_base, bias_q_stride, bias_k_stride, lse_line_base, H, 0ul,       \
        p.L, p.D, p.scale, has_bias, has_mask, true,                          \
        p.write_dq != 0u, false, false, (p.write_db != 0u) && has_bias,       \
        q_base, tid, sg_id, lane, kv_tg, s_tg, dp_tg, lse_tg, drow_tg, k_active_tg, q_valid_tg); \
}                                                                             \
kernel void afm_sapb_dkv_sg_##SFX(                                            \
    device const T* q [[buffer(0)]],                                          \
    device const T* k [[buffer(1)]],                                          \
    device const T* v [[buffer(2)]],                                          \
    device const T* da [[buffer(3)]],                                         \
    device const T* pair_bias [[buffer(4)]],                                  \
    device const float* seq_mask [[buffer(5)]],                               \
    device const float* lse [[buffer(6)]],                                    \
    device const float* drow [[buffer(7)]],                                   \
    device T* d_k [[buffer(8)]],                                              \
    device T* d_v [[buffer(9)]],                                              \
    constant SingleApbBwdParamsGpu& p [[buffer(10)]],                         \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]],                            \
    uint lane [[thread_index_in_simdgroup]],                                  \
    uint3 tgid [[threadgroup_position_in_grid]])                              \
{                                                                             \
    threadgroup float kv_tg[32u * 64u];                                       \
    threadgroup float p_tg[32u * 32u];                                        \
    threadgroup float ds_tg[32u * 32u];                                       \
    threadgroup float lse_tg[32u];                                            \
    threadgroup float drow_tg[32u];                                           \
    threadgroup uint k_active_tg[32u];                                        \
    threadgroup uint q_valid_tg[32u];                                         \
    if (p.B == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 128u) return;\
    const uint k_base = tgid.x * 32u, h = tgid.y, b = tgid.z;                 \
    if (k_base >= p.L || h >= p.H || b >= p.B) return;                        \
    const bool has_bias = (p.flags & kSapbFlagHasPairBias) != 0u;             \
    const bool has_mask = (p.flags & kSapbFlagHasSeqMask) != 0u;              \
    const bool bias_bhlh = (p.flags & kSapbFlagBiasBhlh) != 0u;               \
    const ulong L = ulong(p.L), H = ulong(p.H), D = ulong(p.D);               \
    const ulong hd = H * D;                                                   \
    const ulong qkv_line_base = ulong(b) * L * hd + ulong(h) * D;             \
    const ulong mask_line_base = ulong(b) * L;                                \
    const ulong bias_base = bias_bhlh ? ((ulong(b) * H + ulong(h)) * L * L)   \
                                      : (ulong(b) * L * L * H + ulong(h));    \
    const ulong bias_q_stride = bias_bhlh ? L : (L * H);                      \
    const ulong bias_k_stride = bias_bhlh ? 1ul : H;                          \
    const ulong lse_line_base = ulong(b) * L * H + ulong(h);                  \
    afm_flash_dkv_sg_impl<T>(                                                 \
        q, k, v, da, pair_bias, seq_mask, lse, drow, d_k, d_v,                \
        qkv_line_base, hd, mask_line_base, 1ul,                               \
        bias_base, bias_q_stride, bias_k_stride, lse_line_base, H,            \
        p.L, p.D, p.scale, has_bias, has_mask, true,                          \
        p.write_dk != 0u, p.write_dv != 0u,                                   \
        k_base, tid, sg_id, lane, kv_tg, p_tg, ds_tg, lse_tg, drow_tg, k_active_tg, q_valid_tg); \
}                                                                             \
kernel void afm_bwd_gemm_nn_sg_##SFX(                                         \
    device const T* A [[buffer(0)]],                                          \
    device const T* B [[buffer(1)]],                                          \
    device T* C [[buffer(2)]],                                                \
    constant AfmBwdGemmParamsGpu& p [[buffer(3)]],                            \
    uint2 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg [[simdgroup_index_in_threadgroup]],                               \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    threadgroup float As[64u * 16u];                                          \
    threadgroup float Bs[64u * 16u];                                          \
    afm_bwd_gemm_sg_impl<T, T, false, false>(A, B, C, p, gid, tid, sg, lane, As, Bs); \
}                                                                             \
kernel void afm_bwd_gemm_nn_f32out_sg_##SFX(                                  \
    device const T* A [[buffer(0)]],                                          \
    device const T* B [[buffer(1)]],                                          \
    device float* C [[buffer(2)]],                                            \
    constant AfmBwdGemmParamsGpu& p [[buffer(3)]],                            \
    uint2 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg [[simdgroup_index_in_threadgroup]],                               \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    threadgroup float As[64u * 16u];                                          \
    threadgroup float Bs[64u * 16u];                                          \
    afm_bwd_gemm_sg_impl<T, float, false, false>(A, B, C, p, gid, tid, sg, lane, As, Bs); \
}                                                                             \
kernel void afm_bwd_gemm_tn_sg_##SFX(                                         \
    device const T* A [[buffer(0)]],                                          \
    device const T* B [[buffer(1)]],                                          \
    device T* C [[buffer(2)]],                                                \
    constant AfmBwdGemmParamsGpu& p [[buffer(3)]],                            \
    uint2 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg [[simdgroup_index_in_threadgroup]],                               \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    threadgroup float As[64u * 16u];                                          \
    threadgroup float Bs[64u * 16u];                                          \
    afm_bwd_gemm_sg_impl<T, T, true, false>(A, B, C, p, gid, tid, sg, lane, As, Bs); \
}                                                                             \
kernel void afm_bwd_gemm_tn_f32out_sg_##SFX(                                  \
    device const T* A [[buffer(0)]],                                          \
    device const T* B [[buffer(1)]],                                          \
    device float* C [[buffer(2)]],                                            \
    constant AfmBwdGemmParamsGpu& p [[buffer(3)]],                            \
    uint2 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg [[simdgroup_index_in_threadgroup]],                               \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    threadgroup float As[64u * 16u];                                          \
    threadgroup float Bs[64u * 16u];                                          \
    afm_bwd_gemm_sg_impl<T, float, true, false>(A, B, C, p, gid, tid, sg, lane, As, Bs); \
}                                                                             \
kernel void afm_bwd_gemm_nt_sg_##SFX(                                         \
    device const T* A [[buffer(0)]],                                          \
    device const T* B [[buffer(1)]],                                          \
    device T* C [[buffer(2)]],                                                \
    constant AfmBwdGemmParamsGpu& p [[buffer(3)]],                            \
    uint2 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg [[simdgroup_index_in_threadgroup]],                               \
    uint lane [[thread_index_in_simdgroup]])                                  \
{                                                                             \
    threadgroup float As[64u * 16u];                                          \
    threadgroup float Bs[64u * 16u];                                          \
    afm_bwd_gemm_sg_impl<T, T, false, true>(A, B, C, p, gid, tid, sg, lane, As, Bs); \
}                                                                             \
kernel void afm_trimul_proj_fwd_sg_##SFX(                                     \
    device const T* x_norm [[buffer(0)]],                                     \
    device const T* W_a [[buffer(1)]],                                        \
    device const T* W_ga [[buffer(2)]],                                       \
    device const T* W_b [[buffer(3)]],                                        \
    device const T* W_gb [[buffer(4)]],                                       \
    device const float* mask [[buffer(5)]],                                   \
    device T* A_plane [[buffer(6)]],                                          \
    device T* B_plane [[buffer(7)]],                                          \
    constant AfmTriMulBwdParamsGpu& p [[buffer(8)]],                          \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]])                            \
{                                                                             \
    threadgroup float tg_X[64u * 36u];                                        \
    threadgroup float tg_W0[32u * 36u];                                       \
    threadgroup float tg_W1[32u * 36u];                                       \
    if (p.B == 0u || p.L == 0u || p.C == 0u || p.Cm == 0u ||                  \
        p.c_chunk == 0u || p.c_start >= p.Cm) return;                         \
    const ulong LL64 = ulong(p.L) * ulong(p.L);                               \
    const ulong M64 = ulong(p.B) * LL64;                                      \
    if (LL64 == 0u || M64 == 0u || M64 > ulong(0x7fffffffu)) return;          \
    const uint LL = uint(LL64), M = uint(M64);                                \
    const uint c_eff = min(p.c_chunk, p.Cm - p.c_start);                      \
    const uint col0 = gid.x * 32u, row0 = gid.y * 64u;                        \
    if (row0 >= M || col0 >= c_eff) return;                                   \
    const uint c_rem = min(32u, c_eff - col0);                                \
    afm_trimul_proj_fwd_plane_sg<T>(x_norm, W_a, W_ga, mask, A_plane, tg_X, tg_W0, tg_W1, p, M, LL, LL64, c_eff, c_rem, row0, col0, tid, sg_id); \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    afm_trimul_proj_fwd_plane_sg<T>(x_norm, W_b, W_gb, mask, B_plane, tg_X, tg_W0, tg_W1, p, M, LL, LL64, c_eff, c_rem, row0, col0, tid, sg_id); \
}                                                                             \
kernel void afm_trimul_contract_fwd_sg_##SFX(                                 \
    device const T* A_plane [[buffer(0)]],                                    \
    device const T* B_plane [[buffer(1)]],                                    \
    device T* Y_plane [[buffer(2)]],                                          \
    constant AfmTriMulBwdParamsGpu& p [[buffer(3)]],                          \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]])                            \
{                                                                             \
    threadgroup float tg_buf[4480u];                                          \
    if (p.B == 0u || p.L == 0u || p.Cm == 0u ||                               \
        p.c_chunk == 0u || p.c_start >= p.Cm) return;                         \
    const ulong LL64 = ulong(p.L) * ulong(p.L);                               \
    if (LL64 == 0u || ulong(p.L) > ulong(0x7fffffffu)) return;                \
    const uint bc = gid.z;                                                    \
    if (ulong(bc) >= ulong(p.B) * ulong(p.c_chunk)) return;                   \
    const uint b_idx = (p.B == 1u) ? 0u : afm_bwd_sg_udiv(bc, p.c_chunk);     \
    const uint c_local = bc - b_idx * p.c_chunk;                              \
    const uint c_eff = min(p.c_chunk, p.Cm - p.c_start);                      \
    if (c_local >= c_eff) return;                                             \
    const uint j0 = gid.x * 64u, i0 = gid.y * 64u;                            \
    if (i0 >= p.L || j0 >= p.L) return;                                       \
    const ulong plane_off = ulong(bc) * LL64;                                 \
    const ulong y_off = (ulong(b_idx) * ulong(p.Cm) + ulong(p.c_start + c_local)) * LL64; \
    if ((p.flags & 1u) != 0u) {                                               \
        afm_trimul_mat_ll_sg<T, true, false>(A_plane + plane_off, B_plane + plane_off, Y_plane + y_off, tg_buf, p.L, i0, j0, tid, sg_id); \
    } else {                                                                  \
        afm_trimul_mat_ll_sg<T, false, true>(A_plane + plane_off, B_plane + plane_off, Y_plane + y_off, tg_buf, p.L, i0, j0, tid, sg_id); \
    }                                                                         \
}                                                                             \
kernel void afm_trimul_out_bwd_sg_##SFX(                                      \
    device const T* Y_ln [[buffer(0)]],                                       \
    device const T* x_norm [[buffer(1)]],                                     \
    device const T* W_out [[buffer(2)]],                                      \
    device const T* W_g [[buffer(3)]],                                        \
    device const T* d_out [[buffer(4)]],                                      \
    device T* d_proj [[buffer(5)]],                                           \
    device T* d_g [[buffer(6)]],                                              \
    constant AfmTriMulBwdParamsGpu& p [[buffer(7)]],                          \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]])                            \
{                                                                             \
    threadgroup float tg_buf[4480u];                                          \
    afm_trimul_out_bwd_sg_impl<T>(Y_ln, x_norm, W_out, W_g, d_out, d_proj, d_g, tg_buf, p, gid, tid, sg_id); \
}                                                                             \
kernel void afm_trimul_contract_bwd_sg_##SFX(                                 \
    device const T* dY_plane [[buffer(0)]],                                   \
    device const T* A_plane [[buffer(1)]],                                    \
    device const T* B_plane [[buffer(2)]],                                    \
    device T* dA_plane [[buffer(3)]],                                         \
    device T* dB_plane [[buffer(4)]],                                         \
    constant AfmTriMulBwdParamsGpu& p [[buffer(5)]],                          \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]])                            \
{                                                                             \
    threadgroup float tg_buf[4480u];                                          \
    if (p.B == 0u || p.L == 0u || p.Cm == 0u ||                               \
        p.c_chunk == 0u || p.c_start >= p.Cm) return;                         \
    const ulong LL64 = ulong(p.L) * ulong(p.L);                               \
    if (LL64 == 0u || ulong(p.L) > ulong(0x7fffffffu)) return;                \
    const uint bc = gid.z;                                                    \
    if (ulong(bc) >= ulong(p.B) * ulong(p.c_chunk)) return;                   \
    const uint b_idx = (p.B == 1u) ? 0u : afm_bwd_sg_udiv(bc, p.c_chunk);     \
    const uint c_local = bc - b_idx * p.c_chunk;                              \
    const uint c_eff = min(p.c_chunk, p.Cm - p.c_start);                      \
    if (c_local >= c_eff) return;                                             \
    const uint j0 = gid.x * 64u, i0 = gid.y * 64u;                            \
    if (i0 >= p.L || j0 >= p.L) return;                                       \
    const ulong plane_off = ulong(bc) * LL64;                                 \
    const ulong y_off = (ulong(b_idx) * ulong(p.Cm) + ulong(p.c_start + c_local)) * LL64; \
    device const T* dY_p = dY_plane + y_off;                                  \
    device const T* A_p = A_plane + plane_off;                                \
    device const T* B_p = B_plane + plane_off;                                \
    device T* dA_p = dA_plane + plane_off;                                    \
    device T* dB_p = dB_plane + plane_off;                                    \
    if ((p.flags & 1u) != 0u) {                                               \
        afm_trimul_mat_ll_sg<T, false, true>(B_p, dY_p, dA_p, tg_buf, p.L, i0, j0, tid, sg_id); \
        threadgroup_barrier(mem_flags::mem_threadgroup);                      \
        afm_trimul_mat_ll_sg<T, false, false>(A_p, dY_p, dB_p, tg_buf, p.L, i0, j0, tid, sg_id); \
    } else {                                                                  \
        afm_trimul_mat_ll_sg<T, false, false>(dY_p, B_p, dA_p, tg_buf, p.L, i0, j0, tid, sg_id); \
        threadgroup_barrier(mem_flags::mem_threadgroup);                      \
        afm_trimul_mat_ll_sg<T, true, false>(dY_p, A_p, dB_p, tg_buf, p.L, i0, j0, tid, sg_id); \
    }                                                                         \
}                                                                             \
kernel void afm_trimul_proj_bwd_plane_sg_##SFX(                               \
    device const T* x_norm [[buffer(0)]],                                     \
    device const T* W_val [[buffer(1)]],                                      \
    device const T* W_gate [[buffer(2)]],                                     \
    device const float* mask [[buffer(3)]],                                   \
    device const T* d_plane [[buffer(4)]],                                    \
    device T* dp_out [[buffer(5)]],                                           \
    device T* dg_out [[buffer(6)]],                                           \
    constant AfmTriMulBwdParamsGpu& p [[buffer(7)]],                          \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint sg_id [[simdgroup_index_in_threadgroup]])                            \
{                                                                             \
    threadgroup float tg_X[64u * 36u];                                        \
    threadgroup float tg_W0[32u * 36u];                                       \
    threadgroup float tg_W1[32u * 36u];                                       \
    afm_trimul_proj_bwd_plane_sg_impl<T>(x_norm, W_val, W_gate, mask, d_plane, dp_out, dg_out, tg_X, tg_W0, tg_W1, p, gid, tid, sg_id); \
}

DEFINE_AFM_BWD_SG_KERNELS(bf16, bfloat)
DEFINE_AFM_BWD_SG_KERNELS(f16, half)
DEFINE_AFM_BWD_SG_KERNELS(f32, float)
