// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 5.6 — Metal 4 (MSL 4.0 / Apple10 NAX) W8A16 dequant GEMM & fused SwiGLU
// kernels (`INT8_G128` BF16 scales, `E4M3_G32` BF16 & UE8M0 scales).
//
// Optimizations (vs Wave 5A):
//   - Constant-cache 256-entry IEEE FP32 E4M3FN lookup table (`kAfmE4m3Lut`).
//   - Tile geometry BM=64, BN=64, BK=64 (4 simdgroups / 128 threads/TG):
//     halves K-loop iterations and barrier count vs BK=32 while dividing
//     INT8_G128 (1 group/tile) and covering 2 E4M3_G32 groups (1 scale/thread).
//   - Vectorized 8-bytes/thread weight loader (uchar4 x2 -> bfloat4 x2, 4 passes).
//   - Direct `device bfloat` tensor for A on interior BF16 K-tiles (zero A_tg
//     staging), with double-buffered B_tg0 / B_tg1 (1 barrier per BK=64 tile
//     for linear; overlapped gate/up loads for SwiGLU).
//   - Fallback (FP16/FP32 or K-tail) reuses B_tg1 as A_tg so total static TG
//     memory stays EXACTLY 16 KiB (2 TGs/core on Apple10).
//   - Coalesced TG epilogue writeback (bfloat4 / half4 rows when 8B-aligned).
//
// Static threadgroup memory:
//   - Linear: B_tg0[64*16] + B_tg1[64*16] bfloat4 = 16,384 B (16 KiB)
//   - SwiGLU: B_tg0[64*16] + B_tg1[64*16] bfloat4 = 16,384 B (16 KiB)
//
// Apple10 MSL 4.0 rules honored:
//   - No `device const T*` passed to `metal::tensor` (`x_in` is non-const).
//   - All `threadgroup` arrays hoisted to `kernel void`.
//   - Brace-initialized `dextents<int32_t, 2>{...}` (no most-vexing-parse).
//   - Always `uint3 tid [[thread_position_in_threadgroup]]`.
//   - Zero `fast::` math and zero atomics.
//   - 100% self-contained: no local #include directives.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct alignas(16) AfmMetalW8FwdParamsGpu {
    uint32_t M;           // +0  Logical token rows.
    uint32_t N;           // +4  Logical output rows (for SwiGLU, 2 * out_eff).
    uint32_t K;           // +8  Logical input cols (unpadded).
    uint32_t padded_in;   // +12 ceil(K / group_size) * group_size.
    uint32_t n_groups;    // +16 ceil(K / group_size).
    uint32_t out_eff;     // +20 N/2 if is_swiglu else N.
    uint32_t format;      // +24 1=INT8_G128, 2=E4M3_G32.
    uint32_t scale_dtype; // +28 0=BF16, 1=UE8M0.
    uint32_t has_bias;    // +32 0 or 1.
    uint32_t is_swiglu;   // +36 bit0=is_swiglu, bit1=x_unaligned8, bit2=out_unaligned8.
    uint32_t in_dtype;    // +40 0=BF16, 1=FP16, 2=FP32.
    uint32_t out_dtype;   // +44 0=BF16, 1=FP16, 2=FP32.
};

static_assert(sizeof(AfmMetalW8FwdParamsGpu) == 48u,
              "AfmMetalW8FwdParamsGpu must be 48 bytes");

constant uint32_t AFM_W8_M4_FMT_INT8_G128   = 1u;
constant uint32_t AFM_W8_M4_FMT_E4M3_G32    = 2u;
constant uint32_t AFM_W8_M4_SCALE_BF16      = 0u;
constant uint32_t AFM_W8_M4_SCALE_UE8M0     = 1u;
constant uint32_t AFM_W8_M4_DTYPE_BF16      = 0u;
constant uint32_t AFM_W8_M4_DTYPE_FP16      = 1u;
constant uint32_t AFM_W8_M4_DTYPE_FP32      = 2u;
constant uint32_t AFM_W8_M4_FLAG_X_UNALN8   = 2u;
constant uint32_t AFM_W8_M4_FLAG_OUT_UNALN8 = 4u;

// Exact 256-entry OCP FP8 E4M3FN -> FP32 lookup table (bias 7, max 448, NaN -> 0).
// Verified bit-for-bit against IEEE-754 decode of all 256 byte values.
constant float kAfmE4m3Lut[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

// Exact IEEE FP32 sigmoid & SiLU (no fast::exp).
inline float afm_w8_m4_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

inline float afm_w8_m4_silu(float x) {
    return x * afm_w8_m4_sigmoid(x);
}

// Constant-cache OCP FP8 E4M3FN -> FP32 decode.
inline float afm_w8_m4_e4m3fn_to_f32(uchar c) {
    return kAfmE4m3Lut[c];
}

// Pure-bit UE8M0 -> FP32 decode (0 -> 2^-127, 255 -> 0 safe, else 2^(e-127)).
inline float afm_w8_m4_ue8m0_to_f32(uchar e) {
    if (e == uchar(255u)) return 0.0f;
    if (e == uchar(0u)) return as_type<float>(0x00400000u);
    return as_type<float>(uint(e) << 23);
}

inline float afm_w8_m4_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

template <uint32_t SCALE_DTYPE>
inline float afm_w8_m4_load_scale(device const uchar* scales, ulong idx) {
    if (SCALE_DTYPE == AFM_W8_M4_SCALE_UE8M0) {
        return afm_w8_m4_ue8m0_to_f32(scales[idx]);
    }
    device const ushort* s16 = reinterpret_cast<device const ushort*>(scales);
    return afm_w8_m4_bf16_to_f32(s16[idx]);
}

template <uint32_t FORMAT>
inline float afm_w8_m4_dequant_elem(uchar q, float scale) {
    if (FORMAT == AFM_W8_M4_FMT_INT8_G128) {
        return float(as_type<char>(q)) * scale;
    }
    return kAfmE4m3Lut[q] * scale;
}

template <uint32_t FORMAT>
inline bfloat4 afm_w8_m4_dequant_uchar4(uchar4 q, float s) {
    if (FORMAT == AFM_W8_M4_FMT_INT8_G128) {
        return bfloat4(
            bfloat(float(as_type<char>(q.x)) * s),
            bfloat(float(as_type<char>(q.y)) * s),
            bfloat(float(as_type<char>(q.z)) * s),
            bfloat(float(as_type<char>(q.w)) * s));
    }
    return bfloat4(
        bfloat(kAfmE4m3Lut[q.x] * s),
        bfloat(kAfmE4m3Lut[q.y] * s),
        bfloat(kAfmE4m3Lut[q.z] * s),
        bfloat(kAfmE4m3Lut[q.w] * s));
}

// Bijective 2D L2 tile swizzle (GROUP_M = 8) keeping quantized weights L2-resident.
inline uint2 afm_w8_m4_swizzle_tile(uint2 gid, uint2 grid_dims) {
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

// Cooperatively stage X[row0..+64, k0..+64] -> A_tg[64, 64] (as 64x16 bfloat4).
// Used only for FP16/FP32 inputs or K-tail tiles (k0 + 64 > K).
// 8 threads/row x 8 elems/thread, 16 rows/pass -> 4 passes total.
inline void afm_w8_m4_load_a_tg_v4(
    device const uchar* x_in,
    threadgroup bfloat4* A_tg_v4,
    uint row0,
    uint k0,
    uint M,
    uint K,
    uint32_t in_dtype,
    bool x_align8,
    uint tid_x)
{
    const uint row_in_pass = tid_x >> 3u;  // 0..15
    const uint col_chunk = tid_x & 7u;     // 0..7
    const uint col = col_chunk * 8u;
    const uint gk = k0 + col;
    const bfloat z = bfloat(0.0f);
    const bfloat4 z4 = bfloat4(z, z, z, z);

    if (in_dtype == AFM_W8_M4_DTYPE_BF16) {
        device const bfloat* xb = reinterpret_cast<device const bfloat*>(x_in);
        const bool k_full = (gk + 8u <= K);
        const bool vec_ok = k_full && x_align8 && ((K & 3u) == 0u);
        _Pragma("clang loop unroll(full)")
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint m_local = row_in_pass + pass * 16u;
            const uint gr = row0 + m_local;
            const uint dst_idx = m_local * 16u + col_chunk * 2u;
            if (gr < M && vec_ok) {
                device const bfloat4* src4 =
                    reinterpret_cast<device const bfloat4*>(xb + ulong(gr) * ulong(K) + ulong(gk));
                A_tg_v4[dst_idx] = src4[0];
                A_tg_v4[dst_idx + 1u] = src4[1];
            } else if (gr < M && gk < K) {
                const ulong row_base = ulong(gr) * ulong(K) + ulong(gk);
                bfloat v[8];
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 8u; ++j) {
                    v[j] = (gk + j < K) ? xb[row_base + ulong(j)] : z;
                }
                A_tg_v4[dst_idx] = bfloat4(v[0], v[1], v[2], v[3]);
                A_tg_v4[dst_idx + 1u] = bfloat4(v[4], v[5], v[6], v[7]);
            } else {
                A_tg_v4[dst_idx] = z4;
                A_tg_v4[dst_idx + 1u] = z4;
            }
        }
    } else if (in_dtype == AFM_W8_M4_DTYPE_FP16) {
        device const half* xh = reinterpret_cast<device const half*>(x_in);
        _Pragma("clang loop unroll(full)")
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint m_local = row_in_pass + pass * 16u;
            const uint gr = row0 + m_local;
            const uint dst_idx = m_local * 16u + col_chunk * 2u;
            if (gr < M && gk < K) {
                const ulong row_base = ulong(gr) * ulong(K) + ulong(gk);
                bfloat v[8];
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 8u; ++j) {
                    v[j] = (gk + j < K) ? bfloat(float(xh[row_base + ulong(j)])) : z;
                }
                A_tg_v4[dst_idx] = bfloat4(v[0], v[1], v[2], v[3]);
                A_tg_v4[dst_idx + 1u] = bfloat4(v[4], v[5], v[6], v[7]);
            } else {
                A_tg_v4[dst_idx] = z4;
                A_tg_v4[dst_idx + 1u] = z4;
            }
        }
    } else {
        device const float* xf = reinterpret_cast<device const float*>(x_in);
        _Pragma("clang loop unroll(full)")
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint m_local = row_in_pass + pass * 16u;
            const uint gr = row0 + m_local;
            const uint dst_idx = m_local * 16u + col_chunk * 2u;
            if (gr < M && gk < K) {
                const ulong row_base = ulong(gr) * ulong(K) + ulong(gk);
                bfloat v[8];
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 8u; ++j) {
                    v[j] = (gk + j < K) ? bfloat(xf[row_base + ulong(j)]) : z;
                }
                A_tg_v4[dst_idx] = bfloat4(v[0], v[1], v[2], v[3]);
                A_tg_v4[dst_idx + 1u] = bfloat4(v[4], v[5], v[6], v[7]);
            } else {
                A_tg_v4[dst_idx] = z4;
                A_tg_v4[dst_idx + 1u] = z4;
            }
        }
    }
}

// Cooperatively dequantize W[col0..+64, k0..+64] -> B_tg[64, 64] (as 64x16 bfloat4).
// 8 threads/row x 8 contiguous weights/thread (uchar4 x2 -> bfloat4 x2), 4 passes.
// Each thread's 8 weights lie strictly inside ONE quantization group:
//   - INT8_G128: g = k0 >> 7
//   - E4M3_G32:  g = (k0 >> 5) + (col_chunk >> 2)
template <uint32_t FORMAT, uint32_t SCALE_DTYPE>
inline void afm_w8_m4_load_b_tg_v4(
    device const uchar* w_q,
    device const uchar* scales,
    threadgroup bfloat4* B_tg_v4,
    uint col0,
    uint k0,
    uint N,
    uint K,
    uint padded_in,
    uint n_groups,
    uint tid_x,
    bool k_tile_full)
{
    const uint row_in_pass = tid_x >> 3u;  // 0..15
    const uint col_chunk = tid_x & 7u;     // 0..7
    const uint col = col_chunk * 8u;
    const uint gk = k0 + col;
    const uint g = (FORMAT == AFM_W8_M4_FMT_INT8_G128)
        ? (k0 >> 7u)
        : ((k0 >> 5u) + (col_chunk >> 2u));
    const bfloat z = bfloat(0.0f);
    const bfloat4 z4 = bfloat4(z, z, z, z);

    if (k_tile_full) {
        _Pragma("clang loop unroll(full)")
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint n_local = row_in_pass + pass * 16u;
            const uint gn = col0 + n_local;
            const uint dst_idx = n_local * 16u + col_chunk * 2u;
            if (gn < N) {
                const float s = afm_w8_m4_load_scale<SCALE_DTYPE>(
                    scales, ulong(gn) * ulong(n_groups) + ulong(g));
                device const uchar* w_ptr = w_q + ulong(gn) * ulong(padded_in) + ulong(gk);
                const uchar4 q0 = *reinterpret_cast<device const uchar4*>(w_ptr);
                const uchar4 q1 = *reinterpret_cast<device const uchar4*>(w_ptr + 4u);
                B_tg_v4[dst_idx] = afm_w8_m4_dequant_uchar4<FORMAT>(q0, s);
                B_tg_v4[dst_idx + 1u] = afm_w8_m4_dequant_uchar4<FORMAT>(q1, s);
            } else {
                B_tg_v4[dst_idx] = z4;
                B_tg_v4[dst_idx + 1u] = z4;
            }
        }
        return;
    }

    // K-tail path: guard both w_q and scales against OOB reads when gk >= K.
    const bool k_any = (gk < K);
    const bool k_vec_ok = (gk + 8u <= K);
    _Pragma("clang loop unroll(full)")
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint n_local = row_in_pass + pass * 16u;
        const uint gn = col0 + n_local;
        const uint dst_idx = n_local * 16u + col_chunk * 2u;
        if (gn < N && k_any) {
            const float s = afm_w8_m4_load_scale<SCALE_DTYPE>(
                scales, ulong(gn) * ulong(n_groups) + ulong(g));
            device const uchar* w_ptr = w_q + ulong(gn) * ulong(padded_in) + ulong(gk);
            if (k_vec_ok) {
                const uchar4 q0 = *reinterpret_cast<device const uchar4*>(w_ptr);
                const uchar4 q1 = *reinterpret_cast<device const uchar4*>(w_ptr + 4u);
                B_tg_v4[dst_idx] = afm_w8_m4_dequant_uchar4<FORMAT>(q0, s);
                B_tg_v4[dst_idx + 1u] = afm_w8_m4_dequant_uchar4<FORMAT>(q1, s);
            } else {
                bfloat v[8];
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 8u; ++j) {
                    v[j] = (gk + j < K) ? bfloat(afm_w8_m4_dequant_elem<FORMAT>(w_ptr[j], s)) : z;
                }
                B_tg_v4[dst_idx] = bfloat4(v[0], v[1], v[2], v[3]);
                B_tg_v4[dst_idx + 1u] = bfloat4(v[4], v[5], v[6], v[7]);
            }
        } else {
            B_tg_v4[dst_idx] = z4;
            B_tg_v4[dst_idx + 1u] = z4;
        }
    }
}

// Coalesced TG epilogue writeback (8 threads/row x 8 elems/thread, 4 passes).
// Caller writes the [64, 64] tile into `tg_v4` (8 KiB, dead after K-loop) first.
template <typename OutT, typename OutVec4>
inline void afm_w8_m4_flush_tg_v4(
    device uchar* out,
    threadgroup bfloat4* tg_v4,
    uint row0,
    uint col0,
    uint M,
    uint N_out,
    bool full_tile,
    bool out_align8,
    uint tid_x)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const OutT* out_tg = reinterpret_cast<threadgroup const OutT*>(tg_v4);
    threadgroup const OutVec4* out_tg_v4 = reinterpret_cast<threadgroup const OutVec4*>(tg_v4);
    const uint row_in_pass = tid_x >> 3u;  // 0..15
    const uint col_chunk = tid_x & 7u;     // 0..7
    const uint col_off = col_chunk * 8u;
    const uint gc0 = col0 + col_off;
    device OutT* out_ptr = reinterpret_cast<device OutT*>(out);

    _Pragma("clang loop unroll(full)")
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint lr = row_in_pass + pass * 16u;
        const uint gr = row0 + lr;
        if (gr >= M) continue;
        const ulong row_base = ulong(gr) * ulong(N_out) + ulong(gc0);
        const uint tg_idx = lr * 16u + col_chunk * 2u;
        if (full_tile || gc0 + 8u <= N_out) {
            const OutVec4 v0 = out_tg_v4[tg_idx];
            const OutVec4 v1 = out_tg_v4[tg_idx + 1u];
            if (out_align8 && ((row_base & 3ul) == 0ul)) {
                device OutVec4* dst4 = reinterpret_cast<device OutVec4*>(out_ptr + row_base);
                dst4[0] = v0;
                dst4[1] = v1;
            } else {
                out_ptr[row_base + 0u] = v0.x;
                out_ptr[row_base + 1u] = v0.y;
                out_ptr[row_base + 2u] = v0.z;
                out_ptr[row_base + 3u] = v0.w;
                out_ptr[row_base + 4u] = v1.x;
                out_ptr[row_base + 5u] = v1.y;
                out_ptr[row_base + 6u] = v1.z;
                out_ptr[row_base + 7u] = v1.w;
            }
        } else if (gc0 < N_out) {
            const uint rem = N_out - gc0;
            threadgroup const OutT* src_row = out_tg + lr * 64u + col_off;
            for (uint j = 0u; j < rem; ++j) {
                out_ptr[row_base + ulong(j)] = src_row[j];
            }
        }
    }
}

template <uint32_t FORMAT, uint32_t SCALE_DTYPE>
inline void afm_w8a16_linear_m4_impl(
    device uchar* x_in,
    device const uchar* w_q,
    device const uchar* scales,
    device const float* bias,
    device uchar* out,
    constant AfmMetalW8FwdParamsGpu& p,
    threadgroup bfloat4* B_tg0_v4,
    threadgroup bfloat4* B_tg1_v4,
    uint3 gid,
    uint3 grid_dims,
    uint3 tid)
{
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    if (M == 0u || N == 0u || K == 0u) return;

    const uint2 tile = afm_w8_m4_swizzle_tile(gid.xy, grid_dims.xy);
    const uint row0 = tile.y * 64u;
    const uint col0 = tile.x * 64u;
    if (row0 >= M || col0 >= N) return;

    const uint tid_x = tid.x;
    const uint tileM = min(64u, M - row0);
    const bool full_m = (tileM == 64u);
    const bool bf16_in = (p.in_dtype == AFM_W8_M4_DTYPE_BF16) && (K <= 0x7FFFFFFFu);
    const bool x_align8 = ((p.is_swiglu & AFM_W8_M4_FLAG_X_UNALN8) == 0u);
    const bool out_align8 = ((p.is_swiglu & AFM_W8_M4_FLAG_OUT_UNALN8) == 0u);
    const uint k_full_end = bf16_in ? (K & ~63u) : 0u;

    using E2 = dextents<int32_t, 2>;
    tensor<threadgroup bfloat, E2, tensor_inline> tB0(
        reinterpret_cast<threadgroup bfloat*>(B_tg0_v4), E2{64, 64}, array<int32_t, 2>{1, 64});
    tensor<threadgroup bfloat, E2, tensor_inline> tB1(
        reinterpret_cast<threadgroup bfloat*>(B_tg1_v4), E2{64, 64}, array<int32_t, 2>{1, 64});
    tensor<threadgroup bfloat, E2, tensor_inline> tA_tg(
        reinterpret_cast<threadgroup bfloat*>(B_tg1_v4), E2{64, 64}, array<int32_t, 2>{1, 64});

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;

    auto acc = mm.template get_destination_cooperative_tensor<decltype(tA_tg), decltype(tB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    }

    // Fast path: direct device BF16 tensor for A + double-buffered B_tg0 / B_tg1.
    // Proof of 1 barrier / K-tile: barrier(t) precedes mm.run(t) and guarantees all
    // simdgroups finished mm.run(t-1) reading B_tg[(t-1)&1] before iter (t+1) reuses it.
    if (k_full_end > 0u) {
        device bfloat* X_tile = reinterpret_cast<device bfloat*>(x_in) + ulong(row0) * ulong(K);
        uint buf = 0u;
        if (full_m) {
            tensor<device bfloat, E2, tensor_inline> tX_row(X_tile, E2{int32_t(K), 64});
            for (uint k0 = 0u; k0 < k_full_end; k0 += 64u) {
                afm_w8_m4_load_b_tg_v4<FORMAT, SCALE_DTYPE>(
                    w_q, scales, (buf == 0u) ? B_tg0_v4 : B_tg1_v4,
                    col0, k0, N, K, p.padded_in, p.n_groups, tid_x, /*k_tile_full=*/true);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sA_dev = tX_row.template slice<64, 64>(int32_t(k0), 0);
                if (buf == 0u) {
                    mm.run(sA_dev, tB0, acc);
                } else {
                    mm.run(sA_dev, tB1, acc);
                }
                buf ^= 1u;
            }
        } else {
            for (uint k0 = 0u; k0 < k_full_end; k0 += 64u) {
                afm_w8_m4_load_b_tg_v4<FORMAT, SCALE_DTYPE>(
                    w_q, scales, (buf == 0u) ? B_tg0_v4 : B_tg1_v4,
                    col0, k0, N, K, p.padded_in, p.n_groups, tid_x, /*k_tile_full=*/true);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                tensor<device bfloat, E2, tensor_inline> tA_dev(
                    X_tile + ulong(k0), E2{64, int32_t(tileM)}, array<int32_t, 2>{1, int32_t(K)});
                if (buf == 0u) {
                    mm.run(tA_dev, tB0, acc);
                } else {
                    mm.run(tA_dev, tB1, acc);
                }
                buf ^= 1u;
            }
        }
        // Drain last ping-pong mm.run before tail/epilogue reuses B_tg0 / B_tg1.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fallback path: FP16/FP32 inputs or single K-tail tile (reuses B_tg1 as A_tg).
    for (uint k0 = k_full_end; k0 < K; k0 += 64u) {
        const bool k_tile_full = (K >= 64u && k0 <= K - 64u);
        afm_w8_m4_load_a_tg_v4(x_in, B_tg1_v4, row0, k0, M, K, p.in_dtype, x_align8, tid_x);
        afm_w8_m4_load_b_tg_v4<FORMAT, SCALE_DTYPE>(
            w_q, scales, B_tg0_v4,
            col0, k0, N, K, p.padded_in, p.n_groups, tid_x, k_tile_full);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tA_tg, tB0, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool has_bias = (p.has_bias != 0u);
    const bool full_tile = full_m && (N >= 64u && col0 <= N - 64u);
    const uint32_t out_dtype = p.out_dtype;

    if (out_dtype == AFM_W8_M4_DTYPE_BF16) {
        threadgroup bfloat* out_tg = reinterpret_cast<threadgroup bfloat*>(B_tg0_v4);
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            const auto ix = acc.get_multidimensional_index(e);
            const uint lr = uint(ix[1]);
            const uint lc = uint(ix[0]);
            const uint row = row0 + lr;
            const uint col = col0 + lc;
            if (full_tile || (row < M && col < N)) {
                float v = acc[e];
                if (has_bias) v += bias[col];
                out_tg[lr * 64u + lc] = bfloat(v);
            }
        }
        afm_w8_m4_flush_tg_v4<bfloat, bfloat4>(
            out, B_tg0_v4, row0, col0, M, N, full_tile, out_align8, tid_x);
    } else if (out_dtype == AFM_W8_M4_DTYPE_FP16) {
        threadgroup half* out_tg = reinterpret_cast<threadgroup half*>(B_tg0_v4);
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            const auto ix = acc.get_multidimensional_index(e);
            const uint lr = uint(ix[1]);
            const uint lc = uint(ix[0]);
            const uint row = row0 + lr;
            const uint col = col0 + lc;
            if (full_tile || (row < M && col < N)) {
                float v = acc[e];
                if (has_bias) v += bias[col];
                out_tg[lr * 64u + lc] = half(v);
            }
        }
        afm_w8_m4_flush_tg_v4<half, half4>(
            out, B_tg0_v4, row0, col0, M, N, full_tile, out_align8, tid_x);
    } else {
        device float* out_f = reinterpret_cast<device float*>(out);
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            const auto ix = acc.get_multidimensional_index(e);
            const uint row = row0 + uint(ix[1]);
            const uint col = col0 + uint(ix[0]);
            if (full_tile || (row < M && col < N)) {
                float v = acc[e];
                if (has_bias) v += bias[col];
                out_f[ulong(row) * ulong(N) + ulong(col)] = v;
            }
        }
    }
}

// Fused SwiGLU (split halves: rows [0, out_eff) are gate, [out_eff, 2*out_eff) are up).
// Fast path: direct device BF16 tensor for A reused across gate/up with B_tg0/B_tg1
// overlapped loading. Fallback/K-tail reuses B_tg1 for A_tg and B_tg0 for gate then up.
template <uint32_t FORMAT, uint32_t SCALE_DTYPE>
inline void afm_w8a16_swiglu_m4_impl(
    device uchar* x_in,
    device const uchar* w_q,
    device const uchar* scales,
    device const float* bias,
    device uchar* out,
    constant AfmMetalW8FwdParamsGpu& p,
    threadgroup bfloat4* B_tg0_v4,
    threadgroup bfloat4* B_tg1_v4,
    uint3 gid,
    uint3 grid_dims,
    uint3 tid)
{
    const uint M = p.M;
    const uint out_eff = p.out_eff;
    const uint K = p.K;
    if (M == 0u || out_eff == 0u || K == 0u) return;

    const uint2 tile = afm_w8_m4_swizzle_tile(gid.xy, grid_dims.xy);
    const uint row0 = tile.y * 64u;
    const uint col0 = tile.x * 64u;
    if (row0 >= M || col0 >= out_eff) return;

    const uint tid_x = tid.x;
    const uint tileM = min(64u, M - row0);
    const bool full_m = (tileM == 64u);
    const bool bf16_in = (p.in_dtype == AFM_W8_M4_DTYPE_BF16) && (K <= 0x7FFFFFFFu);
    const bool x_align8 = ((p.is_swiglu & AFM_W8_M4_FLAG_X_UNALN8) == 0u);
    const bool out_align8 = ((p.is_swiglu & AFM_W8_M4_FLAG_OUT_UNALN8) == 0u);
    const uint k_full_end = bf16_in ? (K & ~63u) : 0u;

    using E2 = dextents<int32_t, 2>;
    tensor<threadgroup bfloat, E2, tensor_inline> tBg(
        reinterpret_cast<threadgroup bfloat*>(B_tg0_v4), E2{64, 64}, array<int32_t, 2>{1, 64});
    tensor<threadgroup bfloat, E2, tensor_inline> tBu(
        reinterpret_cast<threadgroup bfloat*>(B_tg1_v4), E2{64, 64}, array<int32_t, 2>{1, 64});
    tensor<threadgroup bfloat, E2, tensor_inline> tA_tg(
        reinterpret_cast<threadgroup bfloat*>(B_tg1_v4), E2{64, 64}, array<int32_t, 2>{1, 64});

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;

    auto acc_g = mm.template get_destination_cooperative_tensor<decltype(tA_tg), decltype(tBg), float>();
    auto acc_u = mm.template get_destination_cooperative_tensor<decltype(tA_tg), decltype(tBu), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0u; e < acc_g.get_capacity(); ++e) {
        if (acc_g.is_valid_element(e)) {
            acc_g[e] = 0.0f;
            acc_u[e] = 0.0f;
        }
    }

    device const uchar* w_up_base = w_q + ulong(out_eff) * ulong(p.padded_in);
    const ulong scale_elem_bytes = (SCALE_DTYPE == AFM_W8_M4_SCALE_UE8M0) ? 1ul : 2ul;
    device const uchar* s_up_base = scales + ulong(out_eff) * ulong(p.n_groups) * scale_elem_bytes;

    // Fast path: direct device BF16 A + overlapped gate (B_tg0) / up (B_tg1) loads.
    if (k_full_end > 0u) {
        device bfloat* X_tile = reinterpret_cast<device bfloat*>(x_in) + ulong(row0) * ulong(K);
        if (full_m) {
            tensor<device bfloat, E2, tensor_inline> tX_row(X_tile, E2{int32_t(K), 64});
            for (uint k0 = 0u; k0 < k_full_end; k0 += 64u) {
                auto sA_dev = tX_row.template slice<64, 64>(int32_t(k0), 0);
                afm_w8_m4_load_b_tg_v4<FORMAT, SCALE_DTYPE>(
                    w_q, scales, B_tg0_v4,
                    col0, k0, out_eff, K, p.padded_in, p.n_groups, tid_x, /*k_tile_full=*/true);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                mm.run(sA_dev, tBg, acc_g);
                afm_w8_m4_load_b_tg_v4<FORMAT, SCALE_DTYPE>(
                    w_up_base, s_up_base, B_tg1_v4,
                    col0, k0, out_eff, K, p.padded_in, p.n_groups, tid_x, /*k_tile_full=*/true);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                mm.run(sA_dev, tBu, acc_u);
            }
        } else {
            for (uint k0 = 0u; k0 < k_full_end; k0 += 64u) {
                tensor<device bfloat, E2, tensor_inline> tA_dev(
                    X_tile + ulong(k0), E2{64, int32_t(tileM)}, array<int32_t, 2>{1, int32_t(K)});
                afm_w8_m4_load_b_tg_v4<FORMAT, SCALE_DTYPE>(
                    w_q, scales, B_tg0_v4,
                    col0, k0, out_eff, K, p.padded_in, p.n_groups, tid_x, /*k_tile_full=*/true);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                mm.run(tA_dev, tBg, acc_g);
                afm_w8_m4_load_b_tg_v4<FORMAT, SCALE_DTYPE>(
                    w_up_base, s_up_base, B_tg1_v4,
                    col0, k0, out_eff, K, p.padded_in, p.n_groups, tid_x, /*k_tile_full=*/true);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                mm.run(tA_dev, tBu, acc_u);
            }
        }
        // Drain final mm.run(acc_u) before tail/epilogue reuses B_tg0 / B_tg1.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fallback path: stage A once into B_tg1; gate then up sequentially in B_tg0.
    for (uint k0 = k_full_end; k0 < K; k0 += 64u) {
        const bool k_tile_full = (K >= 64u && k0 <= K - 64u);
        afm_w8_m4_load_a_tg_v4(x_in, B_tg1_v4, row0, k0, M, K, p.in_dtype, x_align8, tid_x);
        afm_w8_m4_load_b_tg_v4<FORMAT, SCALE_DTYPE>(
            w_q, scales, B_tg0_v4,
            col0, k0, out_eff, K, p.padded_in, p.n_groups, tid_x, k_tile_full);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tA_tg, tBg, acc_g);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        afm_w8_m4_load_b_tg_v4<FORMAT, SCALE_DTYPE>(
            w_up_base, s_up_base, B_tg0_v4,
            col0, k0, out_eff, K, p.padded_in, p.n_groups, tid_x, k_tile_full);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tA_tg, tBg, acc_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool has_bias = (p.has_bias != 0u);
    const bool full_tile = full_m && (out_eff >= 64u && col0 <= out_eff - 64u);
    const uint32_t out_dtype = p.out_dtype;

    if (out_dtype == AFM_W8_M4_DTYPE_BF16) {
        threadgroup bfloat* out_tg = reinterpret_cast<threadgroup bfloat*>(B_tg0_v4);
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < acc_g.get_capacity(); ++e) {
            if (!acc_g.is_valid_element(e)) continue;
            const auto ix = acc_g.get_multidimensional_index(e);
            const uint lr = uint(ix[1]);
            const uint lc = uint(ix[0]);
            const uint row = row0 + lr;
            const uint col = col0 + lc;
            if (full_tile || (row < M && col < out_eff)) {
                float gv = acc_g[e];
                float uv = acc_u[e];
                if (has_bias) {
                    gv += bias[col];
                    uv += bias[col + out_eff];
                }
                out_tg[lr * 64u + lc] = bfloat(afm_w8_m4_silu(gv) * uv);
            }
        }
        afm_w8_m4_flush_tg_v4<bfloat, bfloat4>(
            out, B_tg0_v4, row0, col0, M, out_eff, full_tile, out_align8, tid_x);
    } else if (out_dtype == AFM_W8_M4_DTYPE_FP16) {
        threadgroup half* out_tg = reinterpret_cast<threadgroup half*>(B_tg0_v4);
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < acc_g.get_capacity(); ++e) {
            if (!acc_g.is_valid_element(e)) continue;
            const auto ix = acc_g.get_multidimensional_index(e);
            const uint lr = uint(ix[1]);
            const uint lc = uint(ix[0]);
            const uint row = row0 + lr;
            const uint col = col0 + lc;
            if (full_tile || (row < M && col < out_eff)) {
                float gv = acc_g[e];
                float uv = acc_u[e];
                if (has_bias) {
                    gv += bias[col];
                    uv += bias[col + out_eff];
                }
                out_tg[lr * 64u + lc] = half(afm_w8_m4_silu(gv) * uv);
            }
        }
        afm_w8_m4_flush_tg_v4<half, half4>(
            out, B_tg0_v4, row0, col0, M, out_eff, full_tile, out_align8, tid_x);
    } else {
        device float* out_f = reinterpret_cast<device float*>(out);
        _Pragma("clang loop unroll(full)")
        for (uint16_t e = 0u; e < acc_g.get_capacity(); ++e) {
            if (!acc_g.is_valid_element(e)) continue;
            const auto ix = acc_g.get_multidimensional_index(e);
            const uint row = row0 + uint(ix[1]);
            const uint col = col0 + uint(ix[0]);
            if (full_tile || (row < M && col < out_eff)) {
                float gv = acc_g[e];
                float uv = acc_u[e];
                if (has_bias) {
                    gv += bias[col];
                    uv += bias[col + out_eff];
                }
                out_f[ulong(row) * ulong(out_eff) + ulong(col)] = afm_w8_m4_silu(gv) * uv;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exported Metal 4 W8A16 Linear Kernels
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1), TG mem: 16 KiB.
// ---------------------------------------------------------------------------
kernel void afm_w8a16_linear_m4_int8_g128(
    device uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 grid_dims [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup bfloat4 B_tg0[64u * 16u];
    threadgroup bfloat4 B_tg1[64u * 16u];
    afm_w8a16_linear_m4_impl<AFM_W8_M4_FMT_INT8_G128, AFM_W8_M4_SCALE_BF16>(
        x_in, w_q, scales, bias, out, p, B_tg0, B_tg1, gid, grid_dims, tid);
}

kernel void afm_w8a16_linear_m4_e4m3_g32_bf16(
    device uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 grid_dims [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup bfloat4 B_tg0[64u * 16u];
    threadgroup bfloat4 B_tg1[64u * 16u];
    afm_w8a16_linear_m4_impl<AFM_W8_M4_FMT_E4M3_G32, AFM_W8_M4_SCALE_BF16>(
        x_in, w_q, scales, bias, out, p, B_tg0, B_tg1, gid, grid_dims, tid);
}

kernel void afm_w8a16_linear_m4_e4m3_g32_ue8m0(
    device uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 grid_dims [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup bfloat4 B_tg0[64u * 16u];
    threadgroup bfloat4 B_tg1[64u * 16u];
    afm_w8a16_linear_m4_impl<AFM_W8_M4_FMT_E4M3_G32, AFM_W8_M4_SCALE_UE8M0>(
        x_in, w_q, scales, bias, out, p, B_tg0, B_tg1, gid, grid_dims, tid);
}

// ---------------------------------------------------------------------------
// Exported Metal 4 W8A16 Fused SwiGLU Kernels
// Grid: ((out_eff + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1), TG mem: 16 KiB.
// ---------------------------------------------------------------------------
kernel void afm_w8a16_swiglu_m4_int8_g128(
    device uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 grid_dims [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup bfloat4 B_tg0[64u * 16u];
    threadgroup bfloat4 B_tg1[64u * 16u];
    afm_w8a16_swiglu_m4_impl<AFM_W8_M4_FMT_INT8_G128, AFM_W8_M4_SCALE_BF16>(
        x_in, w_q, scales, bias, out, p, B_tg0, B_tg1, gid, grid_dims, tid);
}

kernel void afm_w8a16_swiglu_m4_e4m3_g32_bf16(
    device uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 grid_dims [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup bfloat4 B_tg0[64u * 16u];
    threadgroup bfloat4 B_tg1[64u * 16u];
    afm_w8a16_swiglu_m4_impl<AFM_W8_M4_FMT_E4M3_G32, AFM_W8_M4_SCALE_BF16>(
        x_in, w_q, scales, bias, out, p, B_tg0, B_tg1, gid, grid_dims, tid);
}

kernel void afm_w8a16_swiglu_m4_e4m3_g32_ue8m0(
    device uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 grid_dims [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup bfloat4 B_tg0[64u * 16u];
    threadgroup bfloat4 B_tg1[64u * 16u];
    afm_w8a16_swiglu_m4_impl<AFM_W8_M4_FMT_E4M3_G32, AFM_W8_M4_SCALE_UE8M0>(
        x_in, w_q, scales, bias, out, p, B_tg0, B_tg1, gid, grid_dims, tid);
}
