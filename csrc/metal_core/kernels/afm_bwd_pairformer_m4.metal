// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 4A — Native Deterministic Metal 4 (MSL 4.0 / Apple10) Backward Kernels:
//   - afm_triattn_dq_db_m4_{bf16,f16}   (D <= 64, zero-atomic dBslab, 18.5 KiB TG)
//   - afm_triattn_dkv_m4_{bf16,f16}     (D <= 64, exclusive K-tile owner, 20.5 KiB TG)
//   - afm_sapb_dq_db_d64_m4_{bf16,f16}  (D <= 64, direct d_pair_bias, 18.5 KiB TG)
//   - afm_sapb_dq_db_d128_m4_{bf16,f16} (D <= 128, direct d_pair_bias, 26.5 KiB TG)
//   - afm_sapb_dkv_d64_m4_{bf16,f16}    (D <= 64, exclusive K-tile owner, 20.5 KiB TG)
//   - afm_sapb_dkv_d128_m4_{bf16,f16}   (D <= 128, exclusive K-tile owner, 26.5 KiB TG)
//   - afm_bwd_gemm_{nn,nn_f32out,tn,nt}_m4_{bf16,f16} (0 B TG, deterministic)
//   - afm_trimul_proj_fwd_m4_{bf16,f16}      (4.1 KiB TG)
//   - afm_trimul_contract_fwd_m4_{bf16,f16}  (0 B TG)
//   - afm_trimul_out_bwd_m4_{bf16,f16}       (0 B TG)
//   - afm_trimul_contract_bwd_m4_{bf16,f16}  (0 B TG)
//   - afm_trimul_proj_bwd_plane_m4_{bf16,f16} (8.1 KiB TG)
//
// Invariants (all verified strictly):
//   - 100% self-contained MSL 4.0 (zero local includes).
//   - Zero floating-point atomics; bitwise deterministic reduction orders.
//   - Never passes `device const T*` to `metal::tensor<...>`.
//   - Never calls cooperative_tensor::store across mismatched element types.
//   - Brace-initializes `dextents<int32_t, 2>{...}`.
//   - Zero `fast::` math (compiled with safe_math=true).
//   - All static threadgroup allocations <= 28 KiB (max 27,136 B).
//   - Exact 0 * NaN sanitization on masked K/V/bias and all-masked Q rows.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ---------------------------------------------------------------------------
// ABI parameter structs (byte-exact with afm_metal_bwd.mm)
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

constant uint kTriFlagEnding        = (1u << 0);
constant uint kTriFlagHasBias       = (1u << 1);
constant uint kTriFlagBiasBhlh      = (1u << 2);
constant uint kTriFlagBiasTranspose = (1u << 3);
constant uint kTriFlagHasMask       = (1u << 4);

constant uint kSapbFlagHasPairBias  = (1u << 0);
constant uint kSapbFlagHasSeqMask   = (1u << 1);
constant uint kSapbFlagBiasBhlh     = (1u << 3);

constant uint kBwdGemmFlagAccum     = (1u << 0);

constant float kLog2e = 1.4426950408889634f;

// ---------------------------------------------------------------------------
// Helpers (strict IEEE FP32 math, zero fast:: intrinsics)
// ---------------------------------------------------------------------------
inline float afm_bwd_m4_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

inline uint afm_bwd_m4_udiv(uint n, uint d) {
    if (n < 16777216u && d < 16777216u && d > 0u) {
        uint q = uint(float(n) * (1.0f / float(d)));
        while (q * d > n) --q;
        while (n - q * d >= d) ++q;
        return q;
    }
    return n / d;
}

inline uint2 afm_bwd_m4_swizzle_tile(uint2 gid, uint2 grid_dims) {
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
inline void afm_bwd_m4_stage_tile_pair(
    device const T* src_a,
    device const T* src_b,
    threadgroup T* dst_a,
    threadgroup T* dst_b,
    ulong line_base,
    ulong seq_stride,
    uint  base_idx,
    uint  L,
    uint  D,
    uint  d_pad,
    uint  d_mask,
    uint  total_elems,
    threadgroup const uint* row_valid_tg,
    uint  tid)
{
    for (uint idx = tid; idx < total_elems; idx += 128u) {
        const uint r = idx / d_pad;
        const uint d = idx & d_mask;
        const uint g_idx = base_idx + r;
        const bool ok = (g_idx < L) && (d < D) && (row_valid_tg[r] != 0u);
        if (ok) {
            const ulong off = line_base + ulong(g_idx) * seq_stride + ulong(d);
            dst_a[idx] = src_a[off];
            dst_b[idx] = src_b[off];
        } else {
            dst_a[idx] = T(0.0f);
            dst_b[idx] = T(0.0f);
        }
    }
}

template <typename T>
inline void afm_bwd_m4_stage_tile_one(
    device const T* src,
    threadgroup T* dst,
    ulong line_base,
    ulong seq_stride,
    uint  base_idx,
    uint  L,
    uint  D,
    uint  d_pad,
    uint  d_mask,
    uint  total_elems,
    threadgroup const uint* row_valid_tg,
    uint  tid)
{
    for (uint idx = tid; idx < total_elems; idx += 128u) {
        const uint r = idx / d_pad;
        const uint d = idx & d_mask;
        const uint g_idx = base_idx + r;
        if (g_idx < L && d < D && row_valid_tg[r] != 0u) {
            dst[idx] = src[line_base + ulong(g_idx) * seq_stride + ulong(d)];
        } else {
            dst[idx] = T(0.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// FlashAttention Backward — dQ (+ dBslab / d_pair_bias) for D_PAD in {32, 64}
//   TG mem: 4 * (32*64*2) + (32*32*2) + 4*(32*4) = 18,944 B (18.5 KiB)
// ---------------------------------------------------------------------------
template <typename T, int32_t D_PAD>
inline void afm_flash_dq_db_m4_le64(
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
    threadgroup T* q_tg,
    threadgroup T* da_tg,
    threadgroup T* k_tg,
    threadgroup T* v_tg,
    threadgroup T* ds_tg,
    threadgroup float* lse_tg,
    threadgroup float* drow_tg,
    threadgroup uint* k_active_tg,
    threadgroup uint* q_valid_tg)
{
    constexpr int32_t BQ = 32;
    constexpr int32_t QS = 8;
    constexpr int32_t BK = 32;
    constexpr uint uD_PAD = uint(D_PAD);
    constexpr uint uD_MASK = uD_PAD - 1u;
    constexpr uint uELEMS = uint(BQ * D_PAD);

    const float eff_scale = (scale != 0.0f) ? scale : rsqrt(float(D));
    const float scale_log2e = eff_scale * kLog2e;
    const uint q_sg = q_base + sg_id * uint(QS);
    const bool sg_active = (q_sg < L);

    // Load query validity & LSE/D_row once for this Q tile.
    if (tid < uint(BQ)) {
        const uint q_idx = q_base + tid;
        bool q_ok = (q_idx < L);
        float lv = -INFINITY;
        float dv = 0.0f;
        if (q_ok) {
            const ulong loff = lse_line_base + ulong(q_idx) * lse_seq_stride;
            lv = lse_ptr[loff];
            if (isfinite(lv)) {
                dv = drow_ptr[loff];
            } else {
                q_ok = false;
                lv = -INFINITY;
            }
        }
        q_valid_tg[tid] = q_ok ? 1u : 0u;
        lse_tg[tid] = lv;
        drow_tg[tid] = dv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint any_q_valid = 0u;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < uint(BQ); ++i) any_q_valid |= q_valid_tg[i];

    // Stage Q and dA once per Q tile (zeroing invalid/all-masked rows pre-MMA).
    afm_bwd_m4_stage_tile_pair<T>(
        q, da, q_tg, da_tg, qkv_line_base, qkv_seq_stride,
        q_base, L, D, uD_PAD, uD_MASK, uELEMS, q_valid_tg, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using E2 = dextents<int32_t, 2>;
    threadgroup T* q_sg_ptr = q_tg + sg_id * uint(QS * D_PAD);
    threadgroup T* da_sg_ptr = da_tg + sg_id * uint(QS * D_PAD);
    threadgroup T* ds_sg_ptr = ds_tg + sg_id * uint(QS * BK);

    tensor<threadgroup T, E2, tensor_inline> tQ(q_sg_ptr, E2{D_PAD, QS}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tDA(da_sg_ptr, E2{D_PAD, QS}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tK(k_tg, E2{D_PAD, BK}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tV(v_tg, E2{D_PAD, BK}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tDS(ds_sg_ptr, E2{BK, QS}, array<int32_t, 2>{1, BK});

    constexpr auto dS = matmul2d_descriptor(
        QS, BK, D_PAD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dDQ = matmul2d_descriptor(
        QS, D_PAD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dDQ, execution_simdgroup> opDQ;

    auto dQ_acc = opDQ.template get_destination_cooperative_tensor<decltype(tDS), decltype(tK), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < dQ_acc.get_capacity(); ++e) {
        if (dQ_acc.is_valid_element(e)) dQ_acc[e] = 0.0f;
    }

    const ulong L64 = ulong(L);
    for (uint k0 = 0u; k0 < L; k0 += uint(BK)) {
        if (tid < uint(BK)) {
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
        for (uint i = 0u; i < uint(BK); ++i) any_k_active |= k_active_tg[i];

        if (any_k_active == 0u || any_q_valid == 0u) {
            if (write_db_slab && is_first_rc) {
                for (uint idx = tid; idx < uint(BQ * BK); idx += 128u) {
                    const uint q_idx = q_base + (idx >> 5u);
                    const uint k_idx = k0 + (idx & 31u);
                    if (q_idx < L && k_idx < L) {
                        dBslab[dbslab_base + ulong(q_idx) * L64 + ulong(k_idx)] = 0.0f;
                    }
                }
            } else if (write_db_direct) {
                for (uint idx = tid; idx < uint(BQ * BK); idx += 128u) {
                    const uint q_idx = q_base + (idx >> 5u);
                    const uint k_idx = k0 + (idx & 31u);
                    if (q_idx < L && k_idx < L) {
                        d_pair_bias[bias_base + ulong(q_idx) * bias_q_stride +
                                    ulong(k_idx) * bias_k_stride] = T(0.0f);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        afm_bwd_m4_stage_tile_pair<T>(
            k, v, k_tg, v_tg, qkv_line_base, qkv_seq_stride,
            k0, L, D, uD_PAD, uD_MASK, uELEMS, k_active_tg, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            auto S = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
            auto dP = opS.template get_destination_cooperative_tensor<decltype(tDA), decltype(tV), float>();
            opS.run(tQ, tK, S);
            opS.run(tDA, tV, dP);

            const uint ql_off = sg_id * uint(QS);
            _Pragma("clang loop unroll(full)")
            for (uint16_t e = 0u; e < S.get_capacity(); ++e) {
                if (!S.is_valid_element(e)) continue;
                const auto ix = S.get_multidimensional_index(e);
                const uint kl = uint(ix[0]);
                const uint ql = uint(ix[1]);
                const uint q_idx = q_sg + ql;
                const uint k_idx = k0 + kl;
                float ds_val = 0.0f;
                if (q_idx < L && k_idx < L && q_valid_tg[ql_off + ql] != 0u && k_active_tg[kl] != 0u) {
                    float score_l2 = S[e] * scale_log2e;
                    if (has_bias) {
                        const ulong boff = bias_base + ulong(q_idx) * bias_q_stride +
                                           ulong(k_idx) * bias_k_stride;
                        score_l2 += float(pair_bias[boff]) * kLog2e;
                    }
                    const float lse_l2 = lse_tg[ql_off + ql] * kLog2e;
                    const float pv = exp2(score_l2 - lse_l2);
                    ds_val = pv * (dP[e] - drow_tg[ql_off + ql]);
                }
                ds_sg_ptr[ql * uint(BK) + kl] = T(ds_val);
                if (q_idx < L && k_idx < L) {
                    if (write_db_slab) {
                        const ulong soff = dbslab_base + ulong(q_idx) * L64 + ulong(k_idx);
                        dBslab[soff] = is_first_rc ? ds_val : (dBslab[soff] + ds_val);
                    } else if (write_db_direct) {
                        const ulong boff = bias_base + ulong(q_idx) * bias_q_stride +
                                           ulong(k_idx) * bias_k_stride;
                        d_pair_bias[boff] = T(ds_val);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (write_dq) {
                opDQ.run(tDS, tK, dQ_acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (write_dq && sg_active) {
        const uint ql_off = sg_id * uint(QS);
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < dQ_acc.get_capacity(); ++e) {
            if (!dQ_acc.is_valid_element(e)) continue;
            const auto ix = dQ_acc.get_multidimensional_index(e);
            const uint d = uint(ix[0]);
            const uint ql = uint(ix[1]);
            const uint q_idx = q_sg + ql;
            if (q_idx < L && d < D) {
                const float val = (q_valid_tg[ql_off + ql] != 0u) ? (dQ_acc[e] * eff_scale) : 0.0f;
                d_q[qkv_line_base + ulong(q_idx) * qkv_seq_stride + ulong(d)] = T(val);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// FlashAttention Backward — dQ (+ direct d_pair_bias) for 64 < D <= 128
//   Reuses kv_tg[32*128] sequentially for K, V, K -> TG mem = 27,136 B (26.5 KiB)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_flash_dq_db_m4_d128(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* da,
    device const T* pair_bias,
    device const float* mask_ptr,
    device const float* lse_ptr,
    device const float* drow_ptr,
    device T* d_q,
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
    uint  L,
    uint  D,
    float scale,
    bool  has_bias,
    bool  has_mask,
    bool  mask_gt_zero,
    bool  write_dq,
    bool  write_db_direct,
    uint  q_base,
    uint  tid,
    uint  sg_id,
    threadgroup T* q_tg,
    threadgroup T* da_tg,
    threadgroup T* kv_tg,
    threadgroup T* ds_tg,
    threadgroup float* lse_tg,
    threadgroup float* drow_tg,
    threadgroup uint* k_active_tg,
    threadgroup uint* q_valid_tg)
{
    constexpr int32_t BQ = 32;
    constexpr int32_t QS = 8;
    constexpr int32_t BK = 32;
    constexpr int32_t D_PAD = 128;
    constexpr uint uD_PAD = 128u;
    constexpr uint uD_MASK = 127u;
    constexpr uint uELEMS = uint(BQ * D_PAD);

    const float eff_scale = (scale != 0.0f) ? scale : rsqrt(float(D));
    const float scale_log2e = eff_scale * kLog2e;
    const uint q_sg = q_base + sg_id * uint(QS);
    const bool sg_active = (q_sg < L);

    if (tid < uint(BQ)) {
        const uint q_idx = q_base + tid;
        bool q_ok = (q_idx < L);
        float lv = -INFINITY;
        float dv = 0.0f;
        if (q_ok) {
            const ulong loff = lse_line_base + ulong(q_idx) * lse_seq_stride;
            lv = lse_ptr[loff];
            if (isfinite(lv)) {
                dv = drow_ptr[loff];
            } else {
                q_ok = false;
                lv = -INFINITY;
            }
        }
        q_valid_tg[tid] = q_ok ? 1u : 0u;
        lse_tg[tid] = lv;
        drow_tg[tid] = dv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint any_q_valid = 0u;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < uint(BQ); ++i) any_q_valid |= q_valid_tg[i];

    afm_bwd_m4_stage_tile_pair<T>(
        q, da, q_tg, da_tg, qkv_line_base, qkv_seq_stride,
        q_base, L, D, uD_PAD, uD_MASK, uELEMS, q_valid_tg, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using E2 = dextents<int32_t, 2>;
    threadgroup T* q_sg_ptr = q_tg + sg_id * uint(QS * D_PAD);
    threadgroup T* da_sg_ptr = da_tg + sg_id * uint(QS * D_PAD);
    threadgroup T* ds_sg_ptr = ds_tg + sg_id * uint(QS * BK);

    tensor<threadgroup T, E2, tensor_inline> tQ(q_sg_ptr, E2{D_PAD, QS}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tDA(da_sg_ptr, E2{D_PAD, QS}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tKV(kv_tg, E2{D_PAD, BK}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tDS(ds_sg_ptr, E2{BK, QS}, array<int32_t, 2>{1, BK});

    constexpr auto dS = matmul2d_descriptor(
        QS, BK, D_PAD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dDQ = matmul2d_descriptor(
        QS, D_PAD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dDQ, execution_simdgroup> opDQ;

    auto dQ_acc = opDQ.template get_destination_cooperative_tensor<decltype(tDS), decltype(tKV), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < dQ_acc.get_capacity(); ++e) {
        if (dQ_acc.is_valid_element(e)) dQ_acc[e] = 0.0f;
    }

    for (uint k0 = 0u; k0 < L; k0 += uint(BK)) {
        if (tid < uint(BK)) {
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
        for (uint i = 0u; i < uint(BK); ++i) any_k_active |= k_active_tg[i];

        if (any_k_active == 0u || any_q_valid == 0u) {
            if (write_db_direct) {
                for (uint idx = tid; idx < uint(BQ * BK); idx += 128u) {
                    const uint q_idx = q_base + (idx >> 5u);
                    const uint k_idx = k0 + (idx & 31u);
                    if (q_idx < L && k_idx < L) {
                        d_pair_bias[bias_base + ulong(q_idx) * bias_q_stride +
                                    ulong(k_idx) * bias_k_stride] = T(0.0f);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // 1. Stage K -> S = Q @ K^T
        afm_bwd_m4_stage_tile_one<T>(
            k, kv_tg, qkv_line_base, qkv_seq_stride,
            k0, L, D, uD_PAD, uD_MASK, uELEMS, k_active_tg, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto S = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
        if (sg_active) {
            opS.run(tQ, tKV, S);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Stage V -> dP = dA @ V^T
        afm_bwd_m4_stage_tile_one<T>(
            v, kv_tg, qkv_line_base, qkv_seq_stride,
            k0, L, D, uD_PAD, uD_MASK, uELEMS, k_active_tg, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            auto dP = opS.template get_destination_cooperative_tensor<decltype(tDA), decltype(tKV), float>();
            opS.run(tDA, tKV, dP);

            const uint ql_off = sg_id * uint(QS);
            _Pragma("clang loop unroll(full)")
            for (uint16_t e = 0u; e < S.get_capacity(); ++e) {
                if (!S.is_valid_element(e)) continue;
                const auto ix = S.get_multidimensional_index(e);
                const uint kl = uint(ix[0]);
                const uint ql = uint(ix[1]);
                const uint q_idx = q_sg + ql;
                const uint k_idx = k0 + kl;
                float ds_val = 0.0f;
                if (q_idx < L && k_idx < L && q_valid_tg[ql_off + ql] != 0u && k_active_tg[kl] != 0u) {
                    float score_l2 = S[e] * scale_log2e;
                    if (has_bias) {
                        const ulong boff = bias_base + ulong(q_idx) * bias_q_stride +
                                           ulong(k_idx) * bias_k_stride;
                        score_l2 += float(pair_bias[boff]) * kLog2e;
                    }
                    const float lse_l2 = lse_tg[ql_off + ql] * kLog2e;
                    const float pv = exp2(score_l2 - lse_l2);
                    ds_val = pv * (dP[e] - drow_tg[ql_off + ql]);
                }
                ds_sg_ptr[ql * uint(BK) + kl] = T(ds_val);
                if (write_db_direct && q_idx < L && k_idx < L) {
                    d_pair_bias[bias_base + ulong(q_idx) * bias_q_stride +
                                ulong(k_idx) * bias_k_stride] = T(ds_val);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Re-stage K -> dQ += dS @ K
        if (write_dq) {
            afm_bwd_m4_stage_tile_one<T>(
                k, kv_tg, qkv_line_base, qkv_seq_stride,
                k0, L, D, uD_PAD, uD_MASK, uELEMS, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                opDQ.run(tDS, tKV, dQ_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (write_dq && sg_active) {
        const uint ql_off = sg_id * uint(QS);
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < dQ_acc.get_capacity(); ++e) {
            if (!dQ_acc.is_valid_element(e)) continue;
            const auto ix = dQ_acc.get_multidimensional_index(e);
            const uint d = uint(ix[0]);
            const uint ql = uint(ix[1]);
            const uint q_idx = q_sg + ql;
            if (q_idx < L && d < D) {
                const float val = (q_valid_tg[ql_off + ql] != 0u) ? (dQ_acc[e] * eff_scale) : 0.0f;
                d_q[qkv_line_base + ulong(q_idx) * qkv_seq_stride + ulong(d)] = T(val);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// FlashAttention Backward — dK & dV (exclusive key-tile owner, zero atomics)
//   D_PAD in {32, 64}, TG mem = 20,992 B (20.5 KiB)
// ---------------------------------------------------------------------------
template <typename T, int32_t D_PAD>
inline void afm_flash_dkv_m4_le64(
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
    threadgroup T* k_tg,
    threadgroup T* v_tg,
    threadgroup T* q_tg,
    threadgroup T* da_tg,
    threadgroup T* p_tg,
    threadgroup T* ds_tg,
    threadgroup float* lse_tg,
    threadgroup float* drow_tg,
    threadgroup uint* k_active_tg,
    threadgroup uint* q_valid_tg)
{
    constexpr int32_t BK = 32;
    constexpr int32_t KS = 8;
    constexpr int32_t BQ = 32;
    constexpr uint uD_PAD = uint(D_PAD);
    constexpr uint uD_MASK = uD_PAD - 1u;
    constexpr uint uELEMS = uint(BK * D_PAD);

    const float eff_scale = (scale != 0.0f) ? scale : rsqrt(float(D));
    const float scale_log2e = eff_scale * kLog2e;
    const uint k_sg = k_base + sg_id * uint(KS);
    const bool sg_active = (k_sg < L);

    if (tid < uint(BK)) {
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
    for (uint i = 0u; i < uint(BK); ++i) any_k_active |= k_active_tg[i];

    if (any_k_active == 0u) {
        // Every key in this tile is masked or out-of-bounds: emit exact zero.
        if (sg_active) {
            for (uint kl = 0u; kl < uint(KS); ++kl) {
                const uint kj = k_sg + kl;
                if (kj < L) {
                    const ulong base = qkv_line_base + ulong(kj) * qkv_seq_stride;
                    for (uint d = tid & 31u; d < D; d += 32u) {
                        if (write_dk) d_k[base + ulong(d)] = T(0.0f);
                        if (write_dv) d_v[base + ulong(d)] = T(0.0f);
                    }
                }
            }
        }
        return;
    }

    afm_bwd_m4_stage_tile_pair<T>(
        k, v, k_tg, v_tg, qkv_line_base, qkv_seq_stride,
        k_base, L, D, uD_PAD, uD_MASK, uELEMS, k_active_tg, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using E2 = dextents<int32_t, 2>;
    threadgroup T* k_sg_ptr = k_tg + sg_id * uint(KS * D_PAD);
    threadgroup T* v_sg_ptr = v_tg + sg_id * uint(KS * D_PAD);
    threadgroup T* p_sg_ptr = p_tg + sg_id * uint(KS * BQ);
    threadgroup T* ds_sg_ptr = ds_tg + sg_id * uint(KS * BQ);

    tensor<threadgroup T, E2, tensor_inline> tK(k_sg_ptr, E2{D_PAD, KS}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tV(v_sg_ptr, E2{D_PAD, KS}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tQ(q_tg, E2{D_PAD, BQ}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tDA(da_tg, E2{D_PAD, BQ}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tPT(p_sg_ptr, E2{BQ, KS}, array<int32_t, 2>{1, BQ});
    tensor<threadgroup T, E2, tensor_inline> tDST(ds_sg_ptr, E2{BQ, KS}, array<int32_t, 2>{1, BQ});

    constexpr auto dST = matmul2d_descriptor(
        KS, BQ, D_PAD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dAcc = matmul2d_descriptor(
        KS, D_PAD, BQ, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dST, execution_simdgroup> opST;
    matmul2d<dAcc, execution_simdgroup> opAcc;

    auto dK_acc = opAcc.template get_destination_cooperative_tensor<decltype(tDST), decltype(tQ), float>();
    auto dV_acc = opAcc.template get_destination_cooperative_tensor<decltype(tPT), decltype(tDA), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < dK_acc.get_capacity(); ++e) {
        if (dK_acc.is_valid_element(e)) {
            dK_acc[e] = 0.0f;
            dV_acc[e] = 0.0f;
        }
    }

    const uint kl_off = sg_id * uint(KS);
    for (uint q0 = 0u; q0 < L; q0 += uint(BQ)) {
        if (tid < uint(BQ)) {
            const uint qi = q0 + tid;
            bool q_ok = (qi < L);
            float lv = -INFINITY;
            float dv = 0.0f;
            if (q_ok) {
                const ulong loff = lse_line_base + ulong(qi) * lse_seq_stride;
                lv = lse_ptr[loff];
                if (isfinite(lv)) {
                    dv = drow_ptr[loff];
                } else {
                    q_ok = false;
                    lv = -INFINITY;
                }
            }
            q_valid_tg[tid] = q_ok ? 1u : 0u;
            lse_tg[tid] = lv;
            drow_tg[tid] = dv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_q_valid = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < uint(BQ); ++i) any_q_valid |= q_valid_tg[i];

        if (any_q_valid != 0u) {
            afm_bwd_m4_stage_tile_pair<T>(
                q, da, q_tg, da_tg, qkv_line_base, qkv_seq_stride,
                q0, L, D, uD_PAD, uD_MASK, uELEMS, q_valid_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                auto ST = opST.template get_destination_cooperative_tensor<decltype(tK), decltype(tQ), float>();
                auto dPT = opST.template get_destination_cooperative_tensor<decltype(tV), decltype(tDA), float>();
                opST.run(tK, tQ, ST);
                opST.run(tV, tDA, dPT);

                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < ST.get_capacity(); ++e) {
                    if (!ST.is_valid_element(e)) continue;
                    const auto ix = ST.get_multidimensional_index(e);
                    const uint ql = uint(ix[0]);
                    const uint kl = uint(ix[1]);
                    const uint q_idx = q0 + ql;
                    const uint k_idx = k_sg + kl;
                    float pv = 0.0f;
                    float ds_val = 0.0f;
                    if (q_idx < L && k_idx < L && q_valid_tg[ql] != 0u && k_active_tg[kl_off + kl] != 0u) {
                        float score_l2 = ST[e] * scale_log2e;
                        if (has_bias) {
                            const ulong boff = bias_base + ulong(q_idx) * bias_q_stride +
                                               ulong(k_idx) * bias_k_stride;
                            score_l2 += float(pair_bias[boff]) * kLog2e;
                        }
                        pv = exp2(score_l2 - lse_tg[ql] * kLog2e);
                        ds_val = pv * (dPT[e] - drow_tg[ql]);
                    }
                    p_sg_ptr[kl * uint(BQ) + ql] = T(pv);
                    ds_sg_ptr[kl * uint(BQ) + ql] = T(ds_val);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (write_dv) opAcc.run(tPT, tDA, dV_acc);
                if (write_dk) opAcc.run(tDST, tQ, dK_acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < dK_acc.get_capacity(); ++e) {
            if (!dK_acc.is_valid_element(e)) continue;
            const auto ix = dK_acc.get_multidimensional_index(e);
            const uint d = uint(ix[0]);
            const uint kl = uint(ix[1]);
            const uint k_idx = k_sg + kl;
            if (k_idx < L && d < D) {
                const bool k_ok = (k_active_tg[kl_off + kl] != 0u);
                const ulong off = qkv_line_base + ulong(k_idx) * qkv_seq_stride + ulong(d);
                if (write_dk) d_k[off] = T(k_ok ? (dK_acc[e] * eff_scale) : 0.0f);
                if (write_dv) d_v[off] = T(k_ok ? dV_acc[e] : 0.0f);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// FlashAttention Backward — dK & dV for 64 < D <= 128 (SingleAPB)
//   Reuses qd_tg[32*128] & p_tg[32*32] sequentially -> TG mem = 27,136 B
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_flash_dkv_m4_d128(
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
    threadgroup T* k_tg,
    threadgroup T* v_tg,
    threadgroup T* qd_tg,
    threadgroup T* p_tg,
    threadgroup float* lse_tg,
    threadgroup float* drow_tg,
    threadgroup uint* k_active_tg,
    threadgroup uint* q_valid_tg)
{
    constexpr int32_t BK = 32;
    constexpr int32_t KS = 8;
    constexpr int32_t BQ = 32;
    constexpr int32_t D_PAD = 128;
    constexpr uint uD_PAD = 128u;
    constexpr uint uD_MASK = 127u;
    constexpr uint uELEMS = uint(BK * D_PAD);

    const float eff_scale = (scale != 0.0f) ? scale : rsqrt(float(D));
    const float scale_log2e = eff_scale * kLog2e;
    const uint k_sg = k_base + sg_id * uint(KS);
    const bool sg_active = (k_sg < L);

    if (tid < uint(BK)) {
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
    for (uint i = 0u; i < uint(BK); ++i) any_k_active |= k_active_tg[i];

    if (any_k_active == 0u) {
        if (sg_active) {
            for (uint kl = 0u; kl < uint(KS); ++kl) {
                const uint kj = k_sg + kl;
                if (kj < L) {
                    const ulong base = qkv_line_base + ulong(kj) * qkv_seq_stride;
                    for (uint d = tid & 31u; d < D; d += 32u) {
                        if (write_dk) d_k[base + ulong(d)] = T(0.0f);
                        if (write_dv) d_v[base + ulong(d)] = T(0.0f);
                    }
                }
            }
        }
        return;
    }

    afm_bwd_m4_stage_tile_pair<T>(
        k, v, k_tg, v_tg, qkv_line_base, qkv_seq_stride,
        k_base, L, D, uD_PAD, uD_MASK, uELEMS, k_active_tg, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using E2 = dextents<int32_t, 2>;
    threadgroup T* k_sg_ptr = k_tg + sg_id * uint(KS * D_PAD);
    threadgroup T* v_sg_ptr = v_tg + sg_id * uint(KS * D_PAD);
    threadgroup T* p_sg_ptr = p_tg + sg_id * uint(KS * BQ);

    tensor<threadgroup T, E2, tensor_inline> tK(k_sg_ptr, E2{D_PAD, KS}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tV(v_sg_ptr, E2{D_PAD, KS}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tQD(qd_tg, E2{D_PAD, BQ}, array<int32_t, 2>{1, D_PAD});
    tensor<threadgroup T, E2, tensor_inline> tPT(p_sg_ptr, E2{BQ, KS}, array<int32_t, 2>{1, BQ});

    constexpr auto dST = matmul2d_descriptor(
        KS, BQ, D_PAD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dAcc = matmul2d_descriptor(
        KS, D_PAD, BQ, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dST, execution_simdgroup> opST;
    matmul2d<dAcc, execution_simdgroup> opAcc;

    auto dK_acc = opAcc.template get_destination_cooperative_tensor<decltype(tPT), decltype(tQD), float>();
    auto dV_acc = opAcc.template get_destination_cooperative_tensor<decltype(tPT), decltype(tQD), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < dK_acc.get_capacity(); ++e) {
        if (dK_acc.is_valid_element(e)) {
            dK_acc[e] = 0.0f;
            dV_acc[e] = 0.0f;
        }
    }

    const uint kl_off = sg_id * uint(KS);
    for (uint q0 = 0u; q0 < L; q0 += uint(BQ)) {
        if (tid < uint(BQ)) {
            const uint qi = q0 + tid;
            bool q_ok = (qi < L);
            float lv = -INFINITY;
            float dv = 0.0f;
            if (q_ok) {
                const ulong loff = lse_line_base + ulong(qi) * lse_seq_stride;
                lv = lse_ptr[loff];
                if (isfinite(lv)) {
                    dv = drow_ptr[loff];
                } else {
                    q_ok = false;
                    lv = -INFINITY;
                }
            }
            q_valid_tg[tid] = q_ok ? 1u : 0u;
            lse_tg[tid] = lv;
            drow_tg[tid] = dv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_q_valid = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < uint(BQ); ++i) any_q_valid |= q_valid_tg[i];

        if (any_q_valid == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // 1. Stage Q -> ST = K @ Q^T
        afm_bwd_m4_stage_tile_one<T>(
            q, qd_tg, qkv_line_base, qkv_seq_stride,
            q0, L, D, uD_PAD, uD_MASK, uELEMS, q_valid_tg, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto ST = opST.template get_destination_cooperative_tensor<decltype(tK), decltype(tQD), float>();
        if (sg_active) {
            opST.run(tK, tQD, ST);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Stage dA -> dPT = V @ dA^T, compute P^T & dS^T, write P^T to p_tg, dV += P^T @ dA
        afm_bwd_m4_stage_tile_one<T>(
            da, qd_tg, qkv_line_base, qkv_seq_stride,
            q0, L, D, uD_PAD, uD_MASK, uELEMS, q_valid_tg, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto dS_reg = opST.template get_destination_cooperative_tensor<decltype(tK), decltype(tQD), float>();
        if (sg_active) {
            auto dPT = opST.template get_destination_cooperative_tensor<decltype(tV), decltype(tQD), float>();
            opST.run(tV, tQD, dPT);

            _Pragma("clang loop unroll(full)")
            for (uint16_t e = 0u; e < ST.get_capacity(); ++e) {
                if (!ST.is_valid_element(e)) continue;
                const auto ix = ST.get_multidimensional_index(e);
                const uint ql = uint(ix[0]);
                const uint kl = uint(ix[1]);
                const uint q_idx = q0 + ql;
                const uint k_idx = k_sg + kl;
                float pv = 0.0f;
                float ds_val = 0.0f;
                if (q_idx < L && k_idx < L && q_valid_tg[ql] != 0u && k_active_tg[kl_off + kl] != 0u) {
                    float score_l2 = ST[e] * scale_log2e;
                    if (has_bias) {
                        const ulong boff = bias_base + ulong(q_idx) * bias_q_stride +
                                           ulong(k_idx) * bias_k_stride;
                        score_l2 += float(pair_bias[boff]) * kLog2e;
                    }
                    pv = exp2(score_l2 - lse_tg[ql] * kLog2e);
                    ds_val = pv * (dPT[e] - drow_tg[ql]);
                }
                p_sg_ptr[kl * uint(BQ) + ql] = T(pv);
                dS_reg[e] = ds_val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (write_dv) {
                opAcc.run(tPT, tQD, dV_acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Re-stage Q, overwrite p_tg with dS^T -> dK += dS^T @ Q
        if (write_dk) {
            afm_bwd_m4_stage_tile_one<T>(
                q, qd_tg, qkv_line_base, qkv_seq_stride,
                q0, L, D, uD_PAD, uD_MASK, uELEMS, q_valid_tg, tid);
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint16_t e = 0u; e < dS_reg.get_capacity(); ++e) {
                    if (!dS_reg.is_valid_element(e)) continue;
                    const auto ix = dS_reg.get_multidimensional_index(e);
                    p_sg_ptr[uint(ix[1]) * uint(BQ) + uint(ix[0])] = T(dS_reg[e]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                opAcc.run(tPT, tQD, dK_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_active) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < dK_acc.get_capacity(); ++e) {
            if (!dK_acc.is_valid_element(e)) continue;
            const auto ix = dK_acc.get_multidimensional_index(e);
            const uint d = uint(ix[0]);
            const uint kl = uint(ix[1]);
            const uint k_idx = k_sg + kl;
            if (k_idx < L && d < D) {
                const bool k_ok = (k_active_tg[kl_off + kl] != 0u);
                const ulong off = qkv_line_base + ulong(k_idx) * qkv_seq_stride + ulong(d);
                if (write_dk) d_k[off] = T(k_ok ? (dK_acc[e] * eff_scale) : 0.0f);
                if (write_dv) d_v[off] = T(k_ok ? dV_acc[e] : 0.0f);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel Entry Points: TriAttn Backward (M4, D <= 64)
// ---------------------------------------------------------------------------
#define DEFINE_AFM_TRIATTN_BWD_M4(SFX, T)                                     \
kernel void afm_triattn_dq_db_m4_##SFX(                                       \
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
    uint3 tgid [[threadgroup_position_in_grid]])                              \
{                                                                             \
    threadgroup T q_tg[32u * 64u];                                            \
    threadgroup T da_tg[32u * 64u];                                           \
    threadgroup T k_tg[32u * 64u];                                            \
    threadgroup T v_tg[32u * 64u];                                            \
    threadgroup T ds_tg[32u * 32u];                                           \
    threadgroup float lse_tg[32u];                                            \
    threadgroup float drow_tg[32u];                                           \
    threadgroup uint k_active_tg[32u];                                        \
    threadgroup uint q_valid_tg[32u];                                         \
    if (p.B == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 64u) return;\
    const uint q_base = tgid.x * 32u;                                         \
    const uint bh = tgid.z;                                                   \
    const uint b = afm_bwd_m4_udiv(bh, p.H);                                  \
    const uint h = bh - b * p.H;                                              \
    if (q_base >= p.L || b >= p.B) return;                                    \
    const bool is_ending = (p.flags & kTriFlagEnding) != 0u;                  \
    const bool has_bias  = (p.flags & kTriFlagHasBias) != 0u;                 \
    const bool bias_bhlh = (p.flags & kTriFlagBiasBhlh) != 0u;                \
    const bool bias_tr   = (p.flags & kTriFlagBiasTranspose) != 0u;           \
    const bool has_mask  = (p.flags & kTriFlagHasMask) != 0u;                 \
    const bool write_dq  = (p.write_dq != 0u);                                \
    const bool write_db  = (p.write_db != 0u) && has_bias && (p.S > 0u);      \
    const ulong L = ulong(p.L), H = ulong(p.H), D = ulong(p.D);               \
    const ulong hd_stride = H * D;                                            \
    const ulong row_stride = L * hd_stride;                                   \
    const ulong b_qkv_base = ulong(b) * L * row_stride;                       \
    const ulong qkv_seq_stride = is_ending ? row_stride : hd_stride;          \
    const ulong b_mask_base = ulong(b) * L * L;                               \
    const ulong mask_seq_stride = is_ending ? L : 1ul;                        \
    const ulong bias_base = bias_bhlh                                         \
        ? ((ulong(b) * H + ulong(h)) * L * L)                                 \
        : (ulong(b) * L * L * H + ulong(h));                                  \
    const ulong stride_i = bias_bhlh ? L : (L * H);                           \
    const ulong stride_j = bias_bhlh ? 1ul : H;                               \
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
        const ulong qkv_line_base = b_qkv_base +                              \
            (is_ending ? (ulong(rc) * hd_stride) : (ulong(rc) * row_stride)) + ulong(h) * D; \
        const ulong mask_line_base = b_mask_base + (is_ending ? ulong(rc) : (ulong(rc) * L)); \
        const ulong lse_line_base = is_ending                                 \
            ? ((ulong(b) * L * L + ulong(rc)) * H + ulong(h))                 \
            : (((ulong(b) * L + ulong(rc)) * L) * H + ulong(h));              \
        if (p.D <= 32u) {                                                     \
            afm_flash_dq_db_m4_le64<T, 32>(                                   \
                q, k, v, da, pair_bias, mask, lse, drow, d_q, dBslab, nullptr,\
                qkv_line_base, qkv_seq_stride, mask_line_base, mask_seq_stride,\
                bias_base, bias_q_stride, bias_k_stride,                      \
                lse_line_base, lse_seq_stride, dbslab_base,                   \
                p.L, p.D, p.scale, has_bias, has_mask, false,                 \
                write_dq, write_db, is_first_rc, false,                       \
                q_base, tid, sg_id, q_tg, da_tg, k_tg, v_tg, ds_tg,           \
                lse_tg, drow_tg, k_active_tg, q_valid_tg);                    \
        } else {                                                              \
            afm_flash_dq_db_m4_le64<T, 64>(                                   \
                q, k, v, da, pair_bias, mask, lse, drow, d_q, dBslab, nullptr,\
                qkv_line_base, qkv_seq_stride, mask_line_base, mask_seq_stride,\
                bias_base, bias_q_stride, bias_k_stride,                      \
                lse_line_base, lse_seq_stride, dbslab_base,                   \
                p.L, p.D, p.scale, has_bias, has_mask, false,                 \
                write_dq, write_db, is_first_rc, false,                       \
                q_base, tid, sg_id, q_tg, da_tg, k_tg, v_tg, ds_tg,           \
                lse_tg, drow_tg, k_active_tg, q_valid_tg);                    \
        }                                                                     \
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); \
    }                                                                         \
}                                                                             \
kernel void afm_triattn_dkv_m4_##SFX(                                         \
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
    uint3 tgid [[threadgroup_position_in_grid]])                              \
{                                                                             \
    threadgroup T k_tg[32u * 64u];                                            \
    threadgroup T v_tg[32u * 64u];                                            \
    threadgroup T q_tg[32u * 64u];                                            \
    threadgroup T da_tg[32u * 64u];                                           \
    threadgroup T p_tg[32u * 32u];                                            \
    threadgroup T ds_tg[32u * 32u];                                           \
    threadgroup float lse_tg[32u];                                            \
    threadgroup float drow_tg[32u];                                           \
    threadgroup uint k_active_tg[32u];                                        \
    threadgroup uint q_valid_tg[32u];                                         \
    if (p.B == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 64u) return;\
    const uint k_base = tgid.x * 32u;                                         \
    const uint rc = tgid.y;                                                   \
    const uint bh = tgid.z;                                                   \
    const uint b = afm_bwd_m4_udiv(bh, p.H);                                  \
    const uint h = bh - b * p.H;                                              \
    if (k_base >= p.L || rc >= p.L || b >= p.B) return;                       \
    const bool is_ending = (p.flags & kTriFlagEnding) != 0u;                  \
    const bool has_bias  = (p.flags & kTriFlagHasBias) != 0u;                 \
    const bool bias_bhlh = (p.flags & kTriFlagBiasBhlh) != 0u;                \
    const bool bias_tr   = (p.flags & kTriFlagBiasTranspose) != 0u;           \
    const bool has_mask  = (p.flags & kTriFlagHasMask) != 0u;                 \
    const ulong L = ulong(p.L), H = ulong(p.H), D = ulong(p.D);               \
    const ulong hd_stride = H * D;                                            \
    const ulong row_stride = L * hd_stride;                                   \
    const ulong qkv_seq_stride = is_ending ? row_stride : hd_stride;          \
    const ulong qkv_line_base = ulong(b) * L * row_stride +                   \
        (is_ending ? (ulong(rc) * hd_stride) : (ulong(rc) * row_stride)) + ulong(h) * D; \
    const ulong mask_seq_stride = is_ending ? L : 1ul;                        \
    const ulong mask_line_base = ulong(b) * L * L + (is_ending ? ulong(rc) : (ulong(rc) * L)); \
    const ulong bias_base = bias_bhlh                                         \
        ? ((ulong(b) * H + ulong(h)) * L * L)                                 \
        : (ulong(b) * L * L * H + ulong(h));                                  \
    const ulong stride_i = bias_bhlh ? L : (L * H);                           \
    const ulong stride_j = bias_bhlh ? 1ul : H;                               \
    const ulong bias_q_stride = bias_tr ? stride_j : stride_i;                \
    const ulong bias_k_stride = bias_tr ? stride_i : stride_j;                \
    const ulong lse_line_base = is_ending                                     \
        ? ((ulong(b) * L * L + ulong(rc)) * H + ulong(h))                     \
        : (((ulong(b) * L + ulong(rc)) * L) * H + ulong(h));                  \
    const ulong lse_seq_stride = is_ending ? (L * H) : H;                     \
    if (p.D <= 32u) {                                                         \
        afm_flash_dkv_m4_le64<T, 32>(                                         \
            q, k, v, da, pair_bias, mask, lse, drow, d_k, d_v,                \
            qkv_line_base, qkv_seq_stride, mask_line_base, mask_seq_stride,   \
            bias_base, bias_q_stride, bias_k_stride,                          \
            lse_line_base, lse_seq_stride, p.L, p.D, p.scale,                 \
            has_bias, has_mask, false, p.write_dk != 0u, p.write_dv != 0u,    \
            k_base, tid, sg_id, k_tg, v_tg, q_tg, da_tg, p_tg, ds_tg,         \
            lse_tg, drow_tg, k_active_tg, q_valid_tg);                        \
    } else {                                                                  \
        afm_flash_dkv_m4_le64<T, 64>(                                         \
            q, k, v, da, pair_bias, mask, lse, drow, d_k, d_v,                \
            qkv_line_base, qkv_seq_stride, mask_line_base, mask_seq_stride,   \
            bias_base, bias_q_stride, bias_k_stride,                          \
            lse_line_base, lse_seq_stride, p.L, p.D, p.scale,                 \
            has_bias, has_mask, false, p.write_dk != 0u, p.write_dv != 0u,    \
            k_base, tid, sg_id, k_tg, v_tg, q_tg, da_tg, p_tg, ds_tg,         \
            lse_tg, drow_tg, k_active_tg, q_valid_tg);                        \
    }                                                                         \
}

DEFINE_AFM_TRIATTN_BWD_M4(bf16, bfloat)
DEFINE_AFM_TRIATTN_BWD_M4(f16, half)

// ---------------------------------------------------------------------------
// Kernel Entry Points: SingleAPB Backward (M4, D <= 64 and D <= 128)
// ---------------------------------------------------------------------------
#define DEFINE_AFM_SAPB_BWD_M4(SFX, T)                                        \
kernel void afm_sapb_dq_db_d64_m4_##SFX(                                      \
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
    uint3 tgid [[threadgroup_position_in_grid]])                              \
{                                                                             \
    threadgroup T q_tg[32u * 64u];                                            \
    threadgroup T da_tg[32u * 64u];                                           \
    threadgroup T k_tg[32u * 64u];                                            \
    threadgroup T v_tg[32u * 64u];                                            \
    threadgroup T ds_tg[32u * 32u];                                           \
    threadgroup float lse_tg[32u];                                            \
    threadgroup float drow_tg[32u];                                           \
    threadgroup uint k_active_tg[32u];                                        \
    threadgroup uint q_valid_tg[32u];                                         \
    if (p.B == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 64u) return;\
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
    if (p.D <= 32u) {                                                         \
        afm_flash_dq_db_m4_le64<T, 32>(                                       \
            q, k, v, da, pair_bias, seq_mask, lse, drow, d_q, nullptr, d_pair_bias,\
            qkv_line_base, hd, mask_line_base, 1ul,                           \
            bias_base, bias_q_stride, bias_k_stride, lse_line_base, H, 0ul,   \
            p.L, p.D, p.scale, has_bias, has_mask, true,                      \
            p.write_dq != 0u, false, false, (p.write_db != 0u) && has_bias,   \
            q_base, tid, sg_id, q_tg, da_tg, k_tg, v_tg, ds_tg,               \
            lse_tg, drow_tg, k_active_tg, q_valid_tg);                        \
    } else {                                                                  \
        afm_flash_dq_db_m4_le64<T, 64>(                                       \
            q, k, v, da, pair_bias, seq_mask, lse, drow, d_q, nullptr, d_pair_bias,\
            qkv_line_base, hd, mask_line_base, 1ul,                           \
            bias_base, bias_q_stride, bias_k_stride, lse_line_base, H, 0ul,   \
            p.L, p.D, p.scale, has_bias, has_mask, true,                      \
            p.write_dq != 0u, false, false, (p.write_db != 0u) && has_bias,   \
            q_base, tid, sg_id, q_tg, da_tg, k_tg, v_tg, ds_tg,               \
            lse_tg, drow_tg, k_active_tg, q_valid_tg);                        \
    }                                                                         \
}                                                                             \
kernel void afm_sapb_dq_db_d128_m4_##SFX(                                     \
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
    uint3 tgid [[threadgroup_position_in_grid]])                              \
{                                                                             \
    threadgroup T q_tg[32u * 128u];                                           \
    threadgroup T da_tg[32u * 128u];                                          \
    threadgroup T kv_tg[32u * 128u];                                          \
    threadgroup T ds_tg[32u * 32u];                                           \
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
    afm_flash_dq_db_m4_d128<T>(                                               \
        q, k, v, da, pair_bias, seq_mask, lse, drow, d_q, d_pair_bias,        \
        qkv_line_base, hd, mask_line_base, 1ul,                               \
        bias_base, bias_q_stride, bias_k_stride, lse_line_base, H,            \
        p.L, p.D, p.scale, has_bias, has_mask, true,                          \
        p.write_dq != 0u, (p.write_db != 0u) && has_bias,                     \
        q_base, tid, sg_id, q_tg, da_tg, kv_tg, ds_tg,                        \
        lse_tg, drow_tg, k_active_tg, q_valid_tg);                            \
}                                                                             \
kernel void afm_sapb_dkv_d64_m4_##SFX(                                        \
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
    uint3 tgid [[threadgroup_position_in_grid]])                              \
{                                                                             \
    threadgroup T k_tg[32u * 64u];                                            \
    threadgroup T v_tg[32u * 64u];                                            \
    threadgroup T q_tg[32u * 64u];                                            \
    threadgroup T da_tg[32u * 64u];                                           \
    threadgroup T p_tg[32u * 32u];                                            \
    threadgroup T ds_tg[32u * 32u];                                           \
    threadgroup float lse_tg[32u];                                            \
    threadgroup float drow_tg[32u];                                           \
    threadgroup uint k_active_tg[32u];                                        \
    threadgroup uint q_valid_tg[32u];                                         \
    if (p.B == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 64u) return;\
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
    if (p.D <= 32u) {                                                         \
        afm_flash_dkv_m4_le64<T, 32>(                                         \
            q, k, v, da, pair_bias, seq_mask, lse, drow, d_k, d_v,            \
            qkv_line_base, hd, mask_line_base, 1ul,                           \
            bias_base, bias_q_stride, bias_k_stride, lse_line_base, H,        \
            p.L, p.D, p.scale, has_bias, has_mask, true,                      \
            p.write_dk != 0u, p.write_dv != 0u,                               \
            k_base, tid, sg_id, k_tg, v_tg, q_tg, da_tg, p_tg, ds_tg,         \
            lse_tg, drow_tg, k_active_tg, q_valid_tg);                        \
    } else {                                                                  \
        afm_flash_dkv_m4_le64<T, 64>(                                         \
            q, k, v, da, pair_bias, seq_mask, lse, drow, d_k, d_v,            \
            qkv_line_base, hd, mask_line_base, 1ul,                           \
            bias_base, bias_q_stride, bias_k_stride, lse_line_base, H,        \
            p.L, p.D, p.scale, has_bias, has_mask, true,                      \
            p.write_dk != 0u, p.write_dv != 0u,                               \
            k_base, tid, sg_id, k_tg, v_tg, q_tg, da_tg, p_tg, ds_tg,         \
            lse_tg, drow_tg, k_active_tg, q_valid_tg);                        \
    }                                                                         \
}                                                                             \
kernel void afm_sapb_dkv_d128_m4_##SFX(                                       \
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
    uint3 tgid [[threadgroup_position_in_grid]])                              \
{                                                                             \
    threadgroup T k_tg[32u * 128u];                                           \
    threadgroup T v_tg[32u * 128u];                                           \
    threadgroup T qd_tg[32u * 128u];                                          \
    threadgroup T p_tg[32u * 32u];                                            \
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
    afm_flash_dkv_m4_d128<T>(                                                 \
        q, k, v, da, pair_bias, seq_mask, lse, drow, d_k, d_v,                \
        qkv_line_base, hd, mask_line_base, 1ul,                               \
        bias_base, bias_q_stride, bias_k_stride, lse_line_base, H,            \
        p.L, p.D, p.scale, has_bias, has_mask, true,                          \
        p.write_dk != 0u, p.write_dv != 0u,                                   \
        k_base, tid, sg_id, k_tg, v_tg, qd_tg, p_tg,                          \
        lse_tg, drow_tg, k_active_tg, q_valid_tg);                            \
}

DEFINE_AFM_SAPB_BWD_M4(bf16, bfloat)
DEFINE_AFM_SAPB_BWD_M4(f16, half)

// ---------------------------------------------------------------------------
// Deterministic Metal 4 GEMMs: NN, NN->F32, TN, NT (0 B TG mem)
//   Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
template <typename T, typename OutT, bool TRANS_A, bool TRANS_B>
inline void afm_bwd_gemm_m4_impl(
    device T* A,
    device T* B,
    device OutT* C,
    constant AfmBwdGemmParamsGpu& p,
    uint2 tile)
{
    const uint M = p.M, N = p.N, K = p.K;
    if (M == 0u || N == 0u) return;
    const uint row0 = tile.y * 64u;
    const uint col0 = tile.x * 64u;
    if (row0 >= M || col0 >= N) return;

    const uint tileM = min(64u, M - row0);
    const uint tileN = min(64u, N - col0);
    const bool accum = (p.flags & kBwdGemmFlagAccum) != 0u;
    const bool full_tile = (tileM == 64u) && (tileN == 64u);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int32_t>(metal::dynamic_extent),
        TRANS_A, TRANS_B, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> mm;

    using E2 = dextents<int32_t, 2>;
    const int32_t lda = int32_t(p.ld_a);
    const int32_t ldb = int32_t(p.ld_b);
    const ulong ldc = ulong(p.ld_c);

    device T* A_ptr = TRANS_A ? (A + ulong(row0)) : (A + ulong(row0) * ulong(p.ld_a));
    device T* B_ptr = TRANS_B ? (B + ulong(col0) * ulong(p.ld_b)) : (B + ulong(col0));
    const E2 extA = TRANS_A ? E2{int32_t(tileM), int32_t(K)} : E2{int32_t(K), int32_t(tileM)};
    const E2 extB = TRANS_B ? E2{int32_t(K), int32_t(tileN)} : E2{int32_t(tileN), int32_t(K)};

    tensor<device T, E2, tensor_inline> tA(A_ptr, extA, array<int32_t, 2>{1, lda});
    tensor<device T, E2, tensor_inline> tB(B_ptr, extB, array<int32_t, 2>{1, ldb});

    auto ct = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < ct.get_capacity(); ++e) {
        if (ct.is_valid_element(e)) ct[e] = 0.0f;
    }
    if (K > 0u) {
        mm.run(tA, tB, ct);
    }

    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < ct.get_capacity(); ++e) {
        if (!ct.is_valid_element(e)) continue;
        const auto ix = ct.get_multidimensional_index(e);
        const uint r = row0 + uint(ix[1]);
        const uint c = col0 + uint(ix[0]);
        if (full_tile || (r < M && c < N)) {
            const ulong idx = ulong(r) * ldc + ulong(c);
            const float val = accum ? (float(C[idx]) + ct[e]) : ct[e];
            C[idx] = OutT(val);
        }
    }
}

#define DEFINE_AFM_BWD_GEMM_M4(SFX, T)                                        \
kernel void afm_bwd_gemm_nn_m4_##SFX(                                         \
    device T* A [[buffer(0)]],                                                \
    device T* B [[buffer(1)]],                                                \
    device T* C [[buffer(2)]],                                                \
    constant AfmBwdGemmParamsGpu& p [[buffer(3)]],                            \
    uint2 gid [[threadgroup_position_in_grid]],                               \
    uint2 grid_dims [[threadgroups_per_grid]])                                \
{                                                                             \
    afm_bwd_gemm_m4_impl<T, T, false, false>(A, B, C, p, afm_bwd_m4_swizzle_tile(gid, grid_dims)); \
}                                                                             \
kernel void afm_bwd_gemm_nn_f32out_m4_##SFX(                                  \
    device T* A [[buffer(0)]],                                                \
    device T* B [[buffer(1)]],                                                \
    device float* C [[buffer(2)]],                                            \
    constant AfmBwdGemmParamsGpu& p [[buffer(3)]],                            \
    uint2 gid [[threadgroup_position_in_grid]],                               \
    uint2 grid_dims [[threadgroups_per_grid]])                                \
{                                                                             \
    afm_bwd_gemm_m4_impl<T, float, false, false>(A, B, C, p, afm_bwd_m4_swizzle_tile(gid, grid_dims)); \
}                                                                             \
kernel void afm_bwd_gemm_tn_m4_##SFX(                                         \
    device T* A [[buffer(0)]],                                                \
    device T* B [[buffer(1)]],                                                \
    device T* C [[buffer(2)]],                                                \
    constant AfmBwdGemmParamsGpu& p [[buffer(3)]],                            \
    uint2 gid [[threadgroup_position_in_grid]],                               \
    uint2 grid_dims [[threadgroups_per_grid]])                                \
{                                                                             \
    afm_bwd_gemm_m4_impl<T, T, true, false>(A, B, C, p, afm_bwd_m4_swizzle_tile(gid, grid_dims)); \
}                                                                             \
kernel void afm_bwd_gemm_tn_f32out_m4_##SFX(                                  \
    device T* A [[buffer(0)]],                                                \
    device T* B [[buffer(1)]],                                                \
    device float* C [[buffer(2)]],                                            \
    constant AfmBwdGemmParamsGpu& p [[buffer(3)]],                            \
    uint2 gid [[threadgroup_position_in_grid]],                               \
    uint2 grid_dims [[threadgroups_per_grid]])                                \
{                                                                             \
    afm_bwd_gemm_m4_impl<T, float, true, false>(A, B, C, p, afm_bwd_m4_swizzle_tile(gid, grid_dims)); \
}                                                                             \
kernel void afm_bwd_gemm_nt_m4_##SFX(                                         \
    device T* A [[buffer(0)]],                                                \
    device T* B [[buffer(1)]],                                                \
    device T* C [[buffer(2)]],                                                \
    constant AfmBwdGemmParamsGpu& p [[buffer(3)]],                            \
    uint2 gid [[threadgroup_position_in_grid]],                               \
    uint2 grid_dims [[threadgroups_per_grid]])                                \
{                                                                             \
    afm_bwd_gemm_m4_impl<T, T, false, true>(A, B, C, p, afm_bwd_m4_swizzle_tile(gid, grid_dims)); \
}

DEFINE_AFM_BWD_GEMM_M4(bf16, bfloat)
DEFINE_AFM_BWD_GEMM_M4(f16, half)

// ---------------------------------------------------------------------------
// TriMul Recompute + Backward Kernels (Metal 4, zero float atomics)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_trimul_proj_fwd_plane_m4(
    device T* x_norm,
    device T* W_val,
    device T* W_gate,
    device const float* mask,
    device T* out_plane,
    threadgroup T* tg_out,
    constant AfmTriMulBwdParamsGpu& p,
    uint M,
    uint LL,
    ulong LL64,
    uint c_eff,
    uint row0,
    uint col0,
    uint tid)
{
    constexpr int TM = 64, TN = 32;
    constexpr uint TG_STRIDE = 65u;
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int32_t>(metal::dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    using E2 = dextents<int32_t, 2>;
    const array<int32_t, 2> st_c = {1, int32_t(p.C)};
    tensor<device T, E2, tensor_inline> tX(x_norm, E2{int32_t(p.C), int32_t(M)}, st_c);
    tensor<device T, E2, tensor_inline> tWv(W_val + ulong(p.c_start) * ulong(p.C), E2{int32_t(p.C), int32_t(c_eff)}, st_c);
    tensor<device T, E2, tensor_inline> tWg(W_gate + ulong(p.c_start) * ulong(p.C), E2{int32_t(p.C), int32_t(c_eff)}, st_c);

    auto mX = tX.slice(0, int32_t(row0));
    auto mWv = tWv.slice(0, int32_t(col0));
    auto mWg = tWg.slice(0, int32_t(col0));

    auto cv = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mWv), float>();
    auto cg = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mWg), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < cv.get_capacity(); ++e) {
        if (cv.is_valid_element(e)) { cv[e] = 0.0f; cg[e] = 0.0f; }
    }
    op.run(mX, mWv, cv);
    op.run(mX, mWg, cg);

    const bool has_mask = (p.flags & 2u) != 0u;
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < cv.get_capacity(); ++e) {
        if (!cv.is_valid_element(e)) continue;
        const auto ix = cv.get_multidimensional_index(e);
        const uint c_loc = uint(ix[0]), m_loc = uint(ix[1]);
        const uint c_local = col0 + c_loc, m = row0 + m_loc;
        if (m >= M || c_local >= c_eff) continue;
        const float mval = has_mask ? mask[m] : 1.0f;
        tg_out[c_loc * TG_STRIDE + m_loc] = (mval == 0.0f)
            ? T(0.0f)
            : T(cv[e] * afm_bwd_m4_sigmoid(cg[e]) * mval);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
        const uint c_loc = idx >> 6u, m_loc = idx & 63u;
        const uint c_local = col0 + c_loc, m = row0 + m_loc;
        if (m >= M || c_local >= c_eff) continue;
        const uint b_idx = (p.B == 1u) ? 0u : afm_bwd_m4_udiv(m, LL);
        const uint ij = m - b_idx * LL;
        out_plane[(ulong(b_idx) * ulong(p.c_chunk) + ulong(c_local)) * LL64 + ulong(ij)] =
            tg_out[c_loc * TG_STRIDE + m_loc];
    }
}

template <typename T, bool TRANS_A, bool TRANS_B>
inline void afm_trimul_mat_ll_m4(
    device T* A_p,
    device T* B_p,
    device T* C_p,
    uint L,
    uint i0,
    uint j0)
{
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int32_t>(metal::dynamic_extent),
        TRANS_A, TRANS_B, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    using E2 = dextents<int32_t, 2>;
    const E2 ext{int32_t(L), int32_t(L)};
    const ulong L64 = ulong(L);
    const bool full_tile = (i0 + 64u <= L) && (j0 + 64u <= L);

    tensor<device T, E2, tensor_inline> tA(A_p, ext);
    tensor<device T, E2, tensor_inline> tB(B_p, ext);
    if (full_tile) {
        tensor<device T, E2, tensor_inline> tC(C_p + ulong(i0) * L64, E2{int32_t(L), 64});
        auto sC = tC.template slice<64, 64>(int32_t(j0), 0);
        if constexpr (TRANS_A && !TRANS_B) {
            auto mA = tA.template slice<64, dynamic_extent>(int32_t(i0), 0);
            auto mB = tB.template slice<64, dynamic_extent>(int32_t(j0), 0);
            op.run(mA, mB, sC);
        } else if constexpr (!TRANS_A && TRANS_B) {
            auto mA = tA.template slice<dynamic_extent, 64>(0, int32_t(i0));
            auto mB = tB.template slice<dynamic_extent, 64>(0, int32_t(j0));
            op.run(mA, mB, sC);
        } else {
            auto mA = tA.template slice<dynamic_extent, 64>(0, int32_t(i0));
            auto mB = tB.template slice<64, dynamic_extent>(int32_t(j0), 0);
            op.run(mA, mB, sC);
        }
        return;
    }

    auto mA = TRANS_A ? tA.slice(int32_t(i0), 0) : tA.slice(0, int32_t(i0));
    auto mB = TRANS_B ? tB.slice(0, int32_t(j0)) : tB.slice(int32_t(j0), 0);
    auto ct = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < ct.get_capacity(); ++e) {
        if (ct.is_valid_element(e)) ct[e] = 0.0f;
    }
    op.run(mA, mB, ct);
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < ct.get_capacity(); ++e) {
        if (!ct.is_valid_element(e)) continue;
        const auto ix = ct.get_multidimensional_index(e);
        const uint j = j0 + uint(ix[0]);
        const uint i = i0 + uint(ix[1]);
        if (i < L && j < L) C_p[ulong(i) * L64 + ulong(j)] = T(ct[e]);
    }
}

template <typename T>
inline void afm_trimul_out_bwd_m4_impl(
    device T* Y_ln,
    device T* x_norm,
    device T* W_out,
    device T* W_g,
    device const T* d_out,
    device T* d_proj,
    device T* d_g,
    constant AfmTriMulBwdParamsGpu& p,
    uint3 gid)
{
    if (p.B == 0u || p.L == 0u || p.C == 0u || p.Cm == 0u) return;
    const ulong M64 = ulong(p.B) * ulong(p.L) * ulong(p.L);
    if (M64 == 0u || M64 > ulong(0x7fffffffu)) return;
    const uint M = uint(M64);
    const uint col0 = gid.x * 64u, row0 = gid.y * 64u;
    if (row0 >= M || col0 >= p.C) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int32_t>(metal::dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    using E2 = dextents<int32_t, 2>;
    const array<int32_t, 2> st_cm = {1, int32_t(p.Cm)};
    const array<int32_t, 2> st_c  = {1, int32_t(p.C)};
    tensor<device T, E2, tensor_inline> tY(Y_ln, E2{int32_t(p.Cm), int32_t(M)}, st_cm);
    tensor<device T, E2, tensor_inline> tWo(W_out, E2{int32_t(p.Cm), int32_t(p.C)}, st_cm);
    tensor<device T, E2, tensor_inline> tX(x_norm, E2{int32_t(p.C), int32_t(M)}, st_c);
    tensor<device T, E2, tensor_inline> tWg(W_g, E2{int32_t(p.C), int32_t(p.C)}, st_c);

    auto mY = tY.slice(0, int32_t(row0));
    auto mWo = tWo.slice(0, int32_t(col0));
    auto mX = tX.slice(0, int32_t(row0));
    auto mWg = tWg.slice(0, int32_t(col0));

    auto cv = op.template get_destination_cooperative_tensor<decltype(mY), decltype(mWo), float>();
    auto cg = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mWg), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < cv.get_capacity(); ++e) {
        if (cv.is_valid_element(e)) { cv[e] = 0.0f; cg[e] = 0.0f; }
    }
    op.run(mY, mWo, cv);
    op.run(mX, mWg, cg);

    const ulong C64 = ulong(p.C);
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < cv.get_capacity(); ++e) {
        if (!cv.is_valid_element(e)) continue;
        const auto ix = cv.get_multidimensional_index(e);
        const uint c = col0 + uint(ix[0]);
        const uint m = row0 + uint(ix[1]);
        if (m >= M || c >= p.C) continue;
        const ulong idx = ulong(m) * C64 + ulong(c);
        const float dout = float(d_out[idx]);
        const float sg = afm_bwd_m4_sigmoid(cg[e]);
        d_proj[idx] = T(dout * sg);
        d_g[idx] = T(dout * cv[e] * sg * (1.0f - sg));
    }
}

template <typename T>
inline void afm_trimul_proj_bwd_plane_m4_impl(
    device T* x_norm,
    device T* W_val,
    device T* W_gate,
    device const float* mask,
    device const T* d_plane,
    device T* dp_out,
    device T* dg_out,
    threadgroup T* tg_p,
    threadgroup T* tg_g,
    constant AfmTriMulBwdParamsGpu& p,
    uint3 gid,
    uint tid)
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

    constexpr uint TG_STRIDE = 65u;
    const bool has_mask = (p.flags & 2u) != 0u;

    // 1. Gather d_plane[B, c_chunk, L, L] -> tg_p[32, 65] with 0 * NaN mask guard.
    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
        const uint c_loc = idx >> 6u, m_loc = idx & 63u;
        const uint c_local = col0 + c_loc, m = row0 + m_loc;
        if (m >= M || c_local >= c_eff) {
            tg_p[c_loc * TG_STRIDE + m_loc] = T(0.0f);
            continue;
        }
        const float mval = has_mask ? mask[m] : 1.0f;
        if (mval == 0.0f) {
            tg_p[c_loc * TG_STRIDE + m_loc] = T(0.0f);
        } else {
            const uint b_idx = (p.B == 1u) ? 0u : afm_bwd_m4_udiv(m, LL);
            const uint ij = m - b_idx * LL;
            tg_p[c_loc * TG_STRIDE + m_loc] =
                d_plane[(ulong(b_idx) * ulong(p.c_chunk) + ulong(c_local)) * LL64 + ulong(ij)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Recompute p = x_norm @ W_val^T and gp = x_norm @ W_gate^T in strict FP32.
    constexpr auto desc = matmul2d_descriptor(
        64, 32, static_cast<int32_t>(metal::dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    using E2 = dextents<int32_t, 2>;
    const array<int32_t, 2> st_c = {1, int32_t(p.C)};
    tensor<device T, E2, tensor_inline> tX(x_norm, E2{int32_t(p.C), int32_t(M)}, st_c);
    tensor<device T, E2, tensor_inline> tWv(W_val + ulong(p.c_start) * ulong(p.C), E2{int32_t(p.C), int32_t(c_eff)}, st_c);
    tensor<device T, E2, tensor_inline> tWg(W_gate + ulong(p.c_start) * ulong(p.C), E2{int32_t(p.C), int32_t(c_eff)}, st_c);

    auto mX = tX.slice(0, int32_t(row0));
    auto mWv = tWv.slice(0, int32_t(col0));
    auto mWg = tWg.slice(0, int32_t(col0));
    auto cv = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mWv), float>();
    auto cg = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mWg), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < cv.get_capacity(); ++e) {
        if (cv.is_valid_element(e)) { cv[e] = 0.0f; cg[e] = 0.0f; }
    }
    op.run(mX, mWv, cv);
    op.run(mX, mWg, cg);

    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < cv.get_capacity(); ++e) {
        if (!cv.is_valid_element(e)) continue;
        const auto ix = cv.get_multidimensional_index(e);
        const uint c_loc = uint(ix[0]), m_loc = uint(ix[1]);
        const uint c_local = col0 + c_loc, m = row0 + m_loc;
        if (m >= M || c_local >= c_eff) continue;
        const float mval = has_mask ? mask[m] : 1.0f;
        const uint t_idx = c_loc * TG_STRIDE + m_loc;
        if (mval == 0.0f) {
            tg_p[t_idx] = T(0.0f);
            tg_g[t_idx] = T(0.0f);
        } else {
            const float da = float(tg_p[t_idx]);
            const float sg = afm_bwd_m4_sigmoid(cg[e]);
            const float dam = da * mval;
            tg_p[t_idx] = T(dam * sg);
            tg_g[t_idx] = T(dam * cv[e] * sg * (1.0f - sg));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Write row-major [M, c_chunk] dp_out and dg_out.
    const ulong cc64 = ulong(p.c_chunk);
    for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
        const uint m_loc = idx >> 5u, c_loc = idx & 31u;
        const uint m = row0 + m_loc, c_local = col0 + c_loc;
        if (m < M && c_local < c_eff) {
            const ulong oidx = ulong(m) * cc64 + ulong(c_local);
            const uint t_idx = c_loc * TG_STRIDE + m_loc;
            dp_out[oidx] = tg_p[t_idx];
            dg_out[oidx] = tg_g[t_idx];
        }
    }
}

#define DEFINE_AFM_TRIMUL_BWD_M4(SFX, T)                                      \
kernel void afm_trimul_proj_fwd_m4_##SFX(                                     \
    device T* x_norm [[buffer(0)]],                                           \
    device T* W_a [[buffer(1)]],                                              \
    device T* W_ga [[buffer(2)]],                                             \
    device T* W_b [[buffer(3)]],                                              \
    device T* W_gb [[buffer(4)]],                                             \
    device const float* mask [[buffer(5)]],                                   \
    device T* A_plane [[buffer(6)]],                                          \
    device T* B_plane [[buffer(7)]],                                          \
    constant AfmTriMulBwdParamsGpu& p [[buffer(8)]],                          \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]])                                 \
{                                                                             \
    threadgroup T tg_out[32u * 65u];                                          \
    if (p.B == 0u || p.L == 0u || p.C == 0u || p.Cm == 0u ||                  \
        p.c_chunk == 0u || p.c_start >= p.Cm) return;                         \
    const ulong LL64 = ulong(p.L) * ulong(p.L);                               \
    const ulong M64 = ulong(p.B) * LL64;                                      \
    if (LL64 == 0u || M64 == 0u || M64 > ulong(0x7fffffffu)) return;          \
    const uint LL = uint(LL64), M = uint(M64);                                \
    const uint c_eff = min(p.c_chunk, p.Cm - p.c_start);                      \
    const uint col0 = gid.x * 32u, row0 = gid.y * 64u;                        \
    if (row0 >= M || col0 >= c_eff) return;                                   \
    afm_trimul_proj_fwd_plane_m4<T>(x_norm, W_a, W_ga, mask, A_plane, tg_out, p, M, LL, LL64, c_eff, row0, col0, tid); \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    afm_trimul_proj_fwd_plane_m4<T>(x_norm, W_b, W_gb, mask, B_plane, tg_out, p, M, LL, LL64, c_eff, row0, col0, tid); \
}                                                                             \
kernel void afm_trimul_contract_fwd_m4_##SFX(                                 \
    device T* A_plane [[buffer(0)]],                                          \
    device T* B_plane [[buffer(1)]],                                          \
    device T* Y_plane [[buffer(2)]],                                          \
    constant AfmTriMulBwdParamsGpu& p [[buffer(3)]],                          \
    uint3 gid [[threadgroup_position_in_grid]])                               \
{                                                                             \
    if (p.B == 0u || p.L == 0u || p.Cm == 0u ||                               \
        p.c_chunk == 0u || p.c_start >= p.Cm) return;                         \
    const ulong LL64 = ulong(p.L) * ulong(p.L);                               \
    if (LL64 == 0u || ulong(p.L) > ulong(0x7fffffffu)) return;                \
    const uint bc = gid.z;                                                    \
    if (ulong(bc) >= ulong(p.B) * ulong(p.c_chunk)) return;                   \
    const uint b_idx = (p.B == 1u) ? 0u : afm_bwd_m4_udiv(bc, p.c_chunk);     \
    const uint c_local = bc - b_idx * p.c_chunk;                              \
    const uint c_eff = min(p.c_chunk, p.Cm - p.c_start);                      \
    if (c_local >= c_eff) return;                                             \
    const uint j0 = gid.x * 64u, i0 = gid.y * 64u;                            \
    if (i0 >= p.L || j0 >= p.L) return;                                       \
    const ulong plane_off = ulong(bc) * LL64;                                 \
    const ulong y_off = (ulong(b_idx) * ulong(p.Cm) + ulong(p.c_start + c_local)) * LL64; \
    if ((p.flags & 1u) != 0u) {                                               \
        afm_trimul_mat_ll_m4<T, true, false>(A_plane + plane_off, B_plane + plane_off, Y_plane + y_off, p.L, i0, j0); \
    } else {                                                                  \
        afm_trimul_mat_ll_m4<T, false, true>(A_plane + plane_off, B_plane + plane_off, Y_plane + y_off, p.L, i0, j0); \
    }                                                                         \
}                                                                             \
kernel void afm_trimul_out_bwd_m4_##SFX(                                      \
    device T* Y_ln [[buffer(0)]],                                             \
    device T* x_norm [[buffer(1)]],                                           \
    device T* W_out [[buffer(2)]],                                            \
    device T* W_g [[buffer(3)]],                                              \
    device const T* d_out [[buffer(4)]],                                      \
    device T* d_proj [[buffer(5)]],                                           \
    device T* d_g [[buffer(6)]],                                              \
    constant AfmTriMulBwdParamsGpu& p [[buffer(7)]],                          \
    uint3 gid [[threadgroup_position_in_grid]])                               \
{                                                                             \
    afm_trimul_out_bwd_m4_impl<T>(Y_ln, x_norm, W_out, W_g, d_out, d_proj, d_g, p, gid); \
}                                                                             \
kernel void afm_trimul_contract_bwd_m4_##SFX(                                 \
    device T* dY_plane [[buffer(0)]],                                         \
    device T* A_plane [[buffer(1)]],                                          \
    device T* B_plane [[buffer(2)]],                                          \
    device T* dA_plane [[buffer(3)]],                                         \
    device T* dB_plane [[buffer(4)]],                                         \
    constant AfmTriMulBwdParamsGpu& p [[buffer(5)]],                          \
    uint3 gid [[threadgroup_position_in_grid]])                               \
{                                                                             \
    if (p.B == 0u || p.L == 0u || p.Cm == 0u ||                               \
        p.c_chunk == 0u || p.c_start >= p.Cm) return;                         \
    const ulong LL64 = ulong(p.L) * ulong(p.L);                               \
    if (LL64 == 0u || ulong(p.L) > ulong(0x7fffffffu)) return;                \
    const uint bc = gid.z;                                                    \
    if (ulong(bc) >= ulong(p.B) * ulong(p.c_chunk)) return;                   \
    const uint b_idx = (p.B == 1u) ? 0u : afm_bwd_m4_udiv(bc, p.c_chunk);     \
    const uint c_local = bc - b_idx * p.c_chunk;                              \
    const uint c_eff = min(p.c_chunk, p.Cm - p.c_start);                      \
    if (c_local >= c_eff) return;                                             \
    const uint j0 = gid.x * 64u, i0 = gid.y * 64u;                            \
    if (i0 >= p.L || j0 >= p.L) return;                                       \
    const ulong plane_off = ulong(bc) * LL64;                                 \
    const ulong y_off = (ulong(b_idx) * ulong(p.Cm) + ulong(p.c_start + c_local)) * LL64; \
    device T* dY_p = dY_plane + y_off;                                        \
    device T* A_p = A_plane + plane_off;                                      \
    device T* B_p = B_plane + plane_off;                                      \
    device T* dA_p = dA_plane + plane_off;                                    \
    device T* dB_p = dB_plane + plane_off;                                    \
    if ((p.flags & 1u) != 0u) {                                               \
        afm_trimul_mat_ll_m4<T, false, true>(B_p, dY_p, dA_p, p.L, i0, j0);   \
        afm_trimul_mat_ll_m4<T, false, false>(A_p, dY_p, dB_p, p.L, i0, j0);  \
    } else {                                                                  \
        afm_trimul_mat_ll_m4<T, false, false>(dY_p, B_p, dA_p, p.L, i0, j0);  \
        afm_trimul_mat_ll_m4<T, true, false>(dY_p, A_p, dB_p, p.L, i0, j0);   \
    }                                                                         \
}                                                                             \
kernel void afm_trimul_proj_bwd_plane_m4_##SFX(                               \
    device T* x_norm [[buffer(0)]],                                           \
    device T* W_val [[buffer(1)]],                                            \
    device T* W_gate [[buffer(2)]],                                           \
    device const float* mask [[buffer(3)]],                                   \
    device const T* d_plane [[buffer(4)]],                                    \
    device T* dp_out [[buffer(5)]],                                           \
    device T* dg_out [[buffer(6)]],                                           \
    constant AfmTriMulBwdParamsGpu& p [[buffer(7)]],                          \
    uint3 gid [[threadgroup_position_in_grid]],                               \
    uint tid [[thread_index_in_threadgroup]])                                 \
{                                                                             \
    threadgroup T tg_p[32u * 65u];                                            \
    threadgroup T tg_g[32u * 65u];                                            \
    afm_trimul_proj_bwd_plane_m4_impl<T>(                                     \
        x_norm, W_val, W_gate, mask, d_plane, dp_out, dg_out, tg_p, tg_g, p, gid, tid); \
}

DEFINE_AFM_TRIMUL_BWD_M4(bf16, bfloat)
DEFINE_AFM_TRIMUL_BWD_M4(f16, half)
