// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 5.6 — Portable MSL 3.1 W8A16 quantization pack kernels, fast small-M
// (M <= 4) vectorized simdgroup GEMV kernels, and simdgroup_float8x8 tiled
// GEMM + fused SwiGLU fallback kernels.
//
// Target: Apple7/8/9/10 GPUs (`-std=metal3.1`).
// ZERO Metal 4 / <metal_tensor> / MetalPerformancePrimitives headers.
// ZERO `fast::` math and ZERO atomics.
// All `threadgroup` arrays hoisted to `kernel void`, <= 16 KiB (well below 28 KiB).
// Matching `uint3` thread-attribute parameters across every kernel.
// 100% self-contained: no local #include directives.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

struct alignas(16) AfmMetalW8PackParamsGpu {
    uint32_t out_features; // +0
    uint32_t in_features;  // +4
    uint32_t padded_in;    // +8
    uint32_t n_groups;     // +12
    uint32_t in_dtype;     // +16 0=BF16, 1=FP16, 2=FP32.
    uint32_t scale_dtype;  // +20 0=BF16, 1=UE8M0.
    uint32_t pad0;         // +24
    uint32_t pad1;         // +28
};

static_assert(sizeof(AfmMetalW8PackParamsGpu) == 32u,
              "AfmMetalW8PackParamsGpu must be 32 bytes");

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

constant uint32_t AFM_W8_SG_FMT_INT8_G128 = 1u;
constant uint32_t AFM_W8_SG_FMT_E4M3_G32  = 2u;
constant uint32_t AFM_W8_SG_SCALE_BF16    = 0u;
constant uint32_t AFM_W8_SG_SCALE_UE8M0   = 1u;
constant uint32_t AFM_W8_SG_DTYPE_BF16    = 0u;
constant uint32_t AFM_W8_SG_DTYPE_FP16    = 1u;
constant uint32_t AFM_W8_SG_DTYPE_FP32     = 2u;
constant uint32_t AFM_W8_SG_FLAG_X_UNALN8  = 2u;

// Exact 256-entry OCP FP8 E4M3FN -> FP32 lookup table (bias 7, max 448, NaN -> 0).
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
inline float afm_w8_sg_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

inline float afm_w8_sg_silu(float x) {
    return x * afm_w8_sg_sigmoid(x);
}

// Exact bit-level FP32 <-> BF16 (round-to-nearest-even, matches w8_v1.cpp).
inline ushort afm_w8_sg_f32_to_bf16_rn(float x) {
    const uint bits = as_type<uint>(x);
    const uint exp = bits & 0x7F800000u;
    const uint mant = bits & 0x007FFFFFu;
    if (exp == 0x7F800000u && mant != 0u) {
        return ushort((bits >> 16) | 0x0040u);
    }
    const uint lsb = (bits >> 16) & 1u;
    const uint rounding_bias = 0x00007FFFu + lsb;
    return ushort((bits + rounding_bias) >> 16);
}

inline float afm_w8_sg_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

// Pure-bit OCP FP8 E4M3FN encode/decode (matches w8_v1.cpp / CUDA kernel).
inline uchar afm_w8_sg_f32_to_e4m3fn_rn(float x) {
    if (!isfinite(x)) return uchar(0x7Eu);
    const uint bits = as_type<uint>(x);
    const uchar sign = uchar((bits >> 24) & 0x80u);
    const float ax = fabs(x);
    if (ax >= 448.0f) return uchar(sign | 0x7Eu);
    if (ax < (1.0f / 1024.0f)) return uchar(0u);
    if (ax < (1.0f / 64.0f)) {
        const uint iq = uint(rint(ax * 512.0f));
        if (iq >= 8u) return uchar(sign | (1u << 3));
        uchar out_byte = uchar(sign | iq);
        if ((out_byte & 0x7Fu) == 0u) out_byte = uchar(0u);
        return out_byte;
    }
    const uint abits = bits & 0x7FFFFFFFu;
    uint exp = (abits >> 23) & 0xFFu;
    const uint mant = abits & 0x7FFFFFu;
    const uint round_bit = 0x80000u;
    const uint sticky = mant & 0x7FFFFu;
    const uint lsb = (mant >> 20) & 1u;
    uint man3 = mant >> 20;
    if ((mant & round_bit) != 0u && (sticky != 0u || lsb != 0u)) {
        man3 += 1u;
        if (man3 == 8u) {
            man3 = 0u;
            exp += 1u;
        }
    }
    const int e4 = int(exp) - 120;
    if (e4 > 15 || (e4 == 15 && man3 >= 6u)) {
        return uchar(sign | 0x7Eu);
    }
    uchar out_byte = uchar(sign | (uint(e4) << 3) | man3);
    if ((out_byte & 0x7Fu) == 0u) out_byte = uchar(0u);
    return out_byte;
}

inline float afm_w8_sg_e4m3fn_to_f32(uchar c) {
    return kAfmE4m3Lut[c];
}

// Exact UE8M0 scale encode/decode (matches w8_v1.cpp / CUDA kernel).
inline uchar afm_w8_sg_amax_to_ue8m0(float amax, thread float& out_inv_scale) {
    if (!(amax > 0.0f) || !isfinite(amax)) {
        out_inv_scale = 0.0f;
        return uchar(127u);  // 2^0 = 1.0f safe zero-group scale.
    }
    const float need = amax / 448.0f;
    if (need <= as_type<float>(0x00800000u)) {
        out_inv_scale = as_type<float>((254u - 1u) << 23);
        return uchar(1u);
    }
    uint exp = (as_type<uint>(need) + 0x007FFFFFu) >> 23;
    exp = clamp(exp, 1u, 254u);
    out_inv_scale = (exp == 254u)
        ? as_type<float>(0x00400000u)
        : as_type<float>((254u - exp) << 23);
    return uchar(exp);
}

inline float afm_w8_sg_ue8m0_to_f32(uchar e) {
    if (e == uchar(255u)) return 0.0f;
    if (e == uchar(0u)) return as_type<float>(0x00400000u);
    return as_type<float>(uint(e) << 23);
}

inline float afm_w8_sg_load_elem(device const uchar* src, ulong idx, uint32_t in_dtype) {
    if (in_dtype == AFM_W8_SG_DTYPE_FP32) {
        return reinterpret_cast<device const float*>(src)[idx];
    }
    if (in_dtype == AFM_W8_SG_DTYPE_FP16) {
        return float(reinterpret_cast<device const half*>(src)[idx]);
    }
    return float(reinterpret_cast<device const bfloat*>(src)[idx]);
}

inline void afm_w8_sg_store_elem(device uchar* out, ulong idx, float v, uint32_t out_dtype) {
    if (out_dtype == AFM_W8_SG_DTYPE_FP32) {
        reinterpret_cast<device float*>(out)[idx] = v;
    } else if (out_dtype == AFM_W8_SG_DTYPE_FP16) {
        reinterpret_cast<device half*>(out)[idx] = half(v);
    } else {
        reinterpret_cast<device bfloat*>(out)[idx] = bfloat(v);
    }
}

template <uint32_t SCALE_DTYPE>
inline float afm_w8_sg_load_scale(device const uchar* scales, ulong idx) {
    if (SCALE_DTYPE == AFM_W8_SG_SCALE_UE8M0) {
        return afm_w8_sg_ue8m0_to_f32(scales[idx]);
    }
    return afm_w8_sg_bf16_to_f32(reinterpret_cast<device const ushort*>(scales)[idx]);
}

template <uint32_t FORMAT>
inline float afm_w8_sg_dequant_elem(uchar q, float scale) {
    if (FORMAT == AFM_W8_SG_FMT_INT8_G128) {
        return float(as_type<char>(q)) * scale;
    }
    return kAfmE4m3Lut[q] * scale;
}

template <uint32_t FORMAT>
inline float4 afm_w8_sg_dequant_uchar4(uchar4 q, float scale) {
    if (FORMAT == AFM_W8_SG_FMT_INT8_G128) {
        return float4(
            float(as_type<char>(q.x)) * scale,
            float(as_type<char>(q.y)) * scale,
            float(as_type<char>(q.z)) * scale,
            float(as_type<char>(q.w)) * scale);
    }
    return float4(
        kAfmE4m3Lut[q.x] * scale,
        kAfmE4m3Lut[q.y] * scale,
        kAfmE4m3Lut[q.z] * scale,
        kAfmE4m3Lut[q.w] * scale);
}

// ===========================================================================
// 1. GPU Weight Quantization Pack Kernels
//    Grid: ((out_features * n_groups + 3) / 4, 1, 1), TG: (128, 1, 1)
//    4 simdgroups/TG, 1 simdgroup of 32 lanes per quantization group.
// ===========================================================================
kernel void afm_w8_pack_int8_g128_kernel(
    device const uchar* src_w [[buffer(0)]],
    device char* dst_q [[buffer(1)]],
    device ushort* dst_scale [[buffer(2)]],
    constant AfmMetalW8PackParamsGpu& p [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    const uint sg = tid.x >> 5u;
    const uint lane = tid.x & 31u;
    const ulong wid = ulong(gid.x) * 4ul + ulong(sg);
    const ulong total_groups = ulong(p.out_features) * ulong(p.n_groups);
    if (wid >= total_groups) return;

    const ulong row = wid / ulong(p.n_groups);
    const ulong g = wid - row * ulong(p.n_groups);
    const uint k0 = uint(g) * 128u;
    const ulong src_row_off = row * ulong(p.in_features);
    const ulong dst_row_off = row * ulong(p.padded_in) + ulong(k0);

    float vals[4];
    float amax = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        const uint col = k0 + lane + i * 32u;
        if (col < p.in_features) {
            const float v = afm_w8_sg_load_elem(src_w, src_row_off + ulong(col), p.in_dtype);
            if (isfinite(v)) {
                vals[i] = v;
                amax = max(amax, fabs(v));
            } else {
                vals[i] = 0.0f;
            }
        } else {
            vals[i] = 0.0f;
        }
    }
    amax = simd_max(amax);

    float inv_s = 0.0f;
    if (amax == 0.0f) {
        if (lane == 0u) {
            dst_scale[wid] = afm_w8_sg_f32_to_bf16_rn(1.0f);
        }
    } else {
        const float scale_raw = amax / 127.0f;
        ushort sb = afm_w8_sg_f32_to_bf16_rn(scale_raw);
        float s_eff = afm_w8_sg_bf16_to_f32(sb);
        if (!isfinite(s_eff)) {
            sb = afm_w8_sg_f32_to_bf16_rn(1.0f);
            s_eff = 1.0f;
            inv_s = 0.0f;
        } else {
            if (s_eff <= 0.0f) {
                sb = afm_w8_sg_f32_to_bf16_rn(as_type<float>(0x00800000u));
                s_eff = afm_w8_sg_bf16_to_f32(sb);
            }
            inv_s = 1.0f / s_eff;
            if (!isfinite(inv_s)) {
                inv_s = 0.0f;
            }
        }
        if (lane == 0u) {
            dst_scale[wid] = sb;
        }
    }

    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        const uint j = lane + i * 32u;
        const uint col = k0 + j;
        char q = 0;
        if (col < p.in_features && amax > 0.0f) {
            const float qf = rint(vals[i] * inv_s);
            q = char(clamp(qf, -127.0f, 127.0f));
        }
        dst_q[dst_row_off + ulong(j)] = q;
    }
}

kernel void afm_w8_pack_e4m3_g32_kernel(
    device const uchar* src_w [[buffer(0)]],
    device uchar* dst_q [[buffer(1)]],
    device uchar* dst_scale [[buffer(2)]],
    constant AfmMetalW8PackParamsGpu& p [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    const uint sg = tid.x >> 5u;
    const uint lane = tid.x & 31u;
    const ulong wid = ulong(gid.x) * 4ul + ulong(sg);
    const ulong total_groups = ulong(p.out_features) * ulong(p.n_groups);
    if (wid >= total_groups) return;

    const ulong row = wid / ulong(p.n_groups);
    const ulong g = wid - row * ulong(p.n_groups);
    const uint k0 = uint(g) * 32u;
    const uint col = k0 + lane;

    float v = 0.0f;
    if (col < p.in_features) {
        const float raw = afm_w8_sg_load_elem(
            src_w, row * ulong(p.in_features) + ulong(col), p.in_dtype);
        if (isfinite(raw)) v = raw;
    }
    const float amax = simd_max(fabs(v));

    float inv_s = 0.0f;
    if (p.scale_dtype == AFM_W8_SG_SCALE_UE8M0) {
        const uchar se = afm_w8_sg_amax_to_ue8m0(amax, inv_s);
        if (lane == 0u) dst_scale[wid] = se;
    } else {
        device ushort* s16 = reinterpret_cast<device ushort*>(dst_scale);
        if (amax == 0.0f) {
            if (lane == 0u) s16[wid] = afm_w8_sg_f32_to_bf16_rn(1.0f);
        } else {
            const float scale_raw = amax / 448.0f;
            ushort sb = afm_w8_sg_f32_to_bf16_rn(scale_raw);
            float s_eff = afm_w8_sg_bf16_to_f32(sb);
            if (!isfinite(s_eff)) {
                sb = afm_w8_sg_f32_to_bf16_rn(1.0f);
                s_eff = 1.0f;
                inv_s = 0.0f;
            } else {
                if (s_eff <= 0.0f) {
                    sb = afm_w8_sg_f32_to_bf16_rn(as_type<float>(0x00800000u));
                    s_eff = afm_w8_sg_bf16_to_f32(sb);
                }
                inv_s = 1.0f / s_eff;
                if (!isfinite(inv_s)) {
                    inv_s = 0.0f;
                }
            }
            if (lane == 0u) s16[wid] = sb;
        }
    }

    dst_q[row * ulong(p.padded_in) + ulong(col)] =
        (col < p.in_features && amax > 0.0f) ? afm_w8_sg_f32_to_e4m3fn_rn(v * inv_s) : uchar(0u);
}

// Grid: ((out_features + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void afm_w8_copy_bias_kernel(
    device const float* src_bias [[buffer(0)]],
    device float* dst_bias [[buffer(1)]],
    constant uint32_t& out_features [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    const uint idx = gid.x * 256u + tid.x;
    if (idx < out_features) {
        dst_bias[idx] = src_bias[idx];
    }
}

// ===========================================================================
// 2. Fast Small-M (M <= 4) Bandwidth-Bound Vectorized Simdgroup GEMV
//    Reads quantized weights STRICTLY ONCE across all M tokens (M in 1..4).
//    32 lanes x 4 weights/lane = 128 weights per K-iteration (uchar4 / bfloat4).
//    Grid: ((out_eff + 3) / 4, 1, 1), TG: (128, 1, 1), TG mem: 0 B.
// ===========================================================================
template <uint32_t FORMAT, uint32_t SCALE_DTYPE>
inline void afm_w8a16_gemv_linear_sg_impl(
    device const uchar* x_in,
    device const uchar* w_q,
    device const uchar* scales,
    device const float* bias,
    device uchar* out,
    constant AfmMetalW8FwdParamsGpu& p,
    uint3 gid,
    uint3 tid)
{
    const uint sg = tid.x >> 5u;
    const uint lane = tid.x & 31u;
    const uint n = gid.x * 4u + sg;
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    if (n >= N || M == 0u || M > 4u || K == 0u) return;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const uchar* w_row = w_q + ulong(n) * ulong(p.padded_in);
    const ulong s_row = ulong(n) * ulong(p.n_groups);
    const bool bf16_vec4 = (p.in_dtype == AFM_W8_SG_DTYPE_BF16) &&
                           ((p.is_swiglu & AFM_W8_SG_FLAG_X_UNALN8) == 0u) &&
                           ((K & 3u) == 0u);
    device const bfloat* xb = reinterpret_cast<device const bfloat*>(x_in);
    const uint k_full_end = K & ~127u;

    for (uint k0 = 0u; k0 < k_full_end; k0 += 128u) {
        const uint gk4 = k0 + lane * 4u;
        float s = 0.0f;
        if (FORMAT == AFM_W8_SG_FMT_INT8_G128) {
            if (lane == 0u) {
                s = afm_w8_sg_load_scale<SCALE_DTYPE>(scales, s_row + ulong(k0 >> 7u));
            }
            s = simd_broadcast_first(s);
        } else {
            const uint g = (k0 >> 5u) + (lane >> 3u);
            s = afm_w8_sg_load_scale<SCALE_DTYPE>(scales, s_row + ulong(g));
        }
        const uchar4 q4 = *reinterpret_cast<device const uchar4*>(w_row + gk4);
        const float4 w4 = afm_w8_sg_dequant_uchar4<FORMAT>(q4, s);

        if (bf16_vec4) {
            for (uint m = 0u; m < M; ++m) {
                const bfloat4 x4 = *reinterpret_cast<device const bfloat4*>(
                    xb + ulong(m) * ulong(K) + ulong(gk4));
                float t = fma(float(x4.x), w4.x, acc[m]);
                t = fma(float(x4.y), w4.y, t);
                t = fma(float(x4.z), w4.z, t);
                acc[m] = fma(float(x4.w), w4.w, t);
            }
        } else {
            for (uint m = 0u; m < M; ++m) {
                const ulong x_base = ulong(m) * ulong(K) + ulong(gk4);
                float t = fma(afm_w8_sg_load_elem(x_in, x_base + 0ul, p.in_dtype), w4.x, acc[m]);
                t = fma(afm_w8_sg_load_elem(x_in, x_base + 1ul, p.in_dtype), w4.y, t);
                t = fma(afm_w8_sg_load_elem(x_in, x_base + 2ul, p.in_dtype), w4.z, t);
                acc[m] = fma(afm_w8_sg_load_elem(x_in, x_base + 3ul, p.in_dtype), w4.w, t);
            }
        }
    }

    if (k_full_end < K) {
        const uint k0 = k_full_end;
        const uint gk4 = k0 + lane * 4u;
        float s = 0.0f;
        if (FORMAT == AFM_W8_SG_FMT_INT8_G128) {
            if (lane == 0u) {
                s = afm_w8_sg_load_scale<SCALE_DTYPE>(scales, s_row + ulong(k0 >> 7u));
            }
            s = simd_broadcast_first(s);
        } else if (gk4 < K) {
            const uint g = (k0 >> 5u) + (lane >> 3u);
            s = afm_w8_sg_load_scale<SCALE_DTYPE>(scales, s_row + ulong(g));
        }

        if (gk4 + 4u <= K) {
            const uchar4 q4 = *reinterpret_cast<device const uchar4*>(w_row + gk4);
            const float4 w4 = afm_w8_sg_dequant_uchar4<FORMAT>(q4, s);
            if (bf16_vec4) {
                for (uint m = 0u; m < M; ++m) {
                    const bfloat4 x4 = *reinterpret_cast<device const bfloat4*>(
                        xb + ulong(m) * ulong(K) + ulong(gk4));
                    float t = fma(float(x4.x), w4.x, acc[m]);
                    t = fma(float(x4.y), w4.y, t);
                    t = fma(float(x4.z), w4.z, t);
                    acc[m] = fma(float(x4.w), w4.w, t);
                }
            } else {
                for (uint m = 0u; m < M; ++m) {
                    const ulong x_base = ulong(m) * ulong(K) + ulong(gk4);
                    float t = fma(afm_w8_sg_load_elem(x_in, x_base + 0ul, p.in_dtype), w4.x, acc[m]);
                    t = fma(afm_w8_sg_load_elem(x_in, x_base + 1ul, p.in_dtype), w4.y, t);
                    t = fma(afm_w8_sg_load_elem(x_in, x_base + 2ul, p.in_dtype), w4.z, t);
                    acc[m] = fma(afm_w8_sg_load_elem(x_in, x_base + 3ul, p.in_dtype), w4.w, t);
                }
            }
        } else if (gk4 < K) {
            for (uint j = 0u; j < 4u; ++j) {
                const uint gk = gk4 + j;
                if (gk < K) {
                    const float wv = afm_w8_sg_dequant_elem<FORMAT>(w_row[gk], s);
                    for (uint m = 0u; m < M; ++m) {
                        const float xv = afm_w8_sg_load_elem(
                            x_in, ulong(m) * ulong(K) + ulong(gk), p.in_dtype);
                        acc[m] = fma(xv, wv, acc[m]);
                    }
                }
            }
        }
    }

    const float b_val = (p.has_bias != 0u) ? bias[n] : 0.0f;
    for (uint m = 0u; m < M; ++m) {
        const float sum = simd_sum(acc[m]);
        if (lane == 0u) {
            afm_w8_sg_store_elem(out, ulong(m) * ulong(N) + ulong(n), sum + b_val, p.out_dtype);
        }
    }
}

template <uint32_t FORMAT, uint32_t SCALE_DTYPE>
inline void afm_w8a16_gemv_swiglu_sg_impl(
    device const uchar* x_in,
    device const uchar* w_q,
    device const uchar* scales,
    device const float* bias,
    device uchar* out,
    constant AfmMetalW8FwdParamsGpu& p,
    uint3 gid,
    uint3 tid)
{
    const uint sg = tid.x >> 5u;
    const uint lane = tid.x & 31u;
    const uint h = gid.x * 4u + sg;
    const uint M = p.M;
    const uint out_eff = p.out_eff;
    const uint K = p.K;
    if (h >= out_eff || M == 0u || M > 4u || K == 0u) return;

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint row_u = h + out_eff;
    device const uchar* wg_row = w_q + ulong(h) * ulong(p.padded_in);
    device const uchar* wu_row = w_q + ulong(row_u) * ulong(p.padded_in);
    const ulong sg_row = ulong(h) * ulong(p.n_groups);
    const ulong su_row = ulong(row_u) * ulong(p.n_groups);
    const bool bf16_vec4 = (p.in_dtype == AFM_W8_SG_DTYPE_BF16) &&
                           ((p.is_swiglu & AFM_W8_SG_FLAG_X_UNALN8) == 0u) &&
                           ((K & 3u) == 0u);
    device const bfloat* xb = reinterpret_cast<device const bfloat*>(x_in);
    const uint k_full_end = K & ~127u;

    for (uint k0 = 0u; k0 < k_full_end; k0 += 128u) {
        const uint gk4 = k0 + lane * 4u;
        float s_g = 0.0f;
        float s_u = 0.0f;
        if (FORMAT == AFM_W8_SG_FMT_INT8_G128) {
            const uint g = k0 >> 7u;
            if (lane == 0u) {
                s_g = afm_w8_sg_load_scale<SCALE_DTYPE>(scales, sg_row + ulong(g));
                s_u = afm_w8_sg_load_scale<SCALE_DTYPE>(scales, su_row + ulong(g));
            }
            s_g = simd_broadcast_first(s_g);
            s_u = simd_broadcast_first(s_u);
        } else {
            const uint g = (k0 >> 5u) + (lane >> 3u);
            s_g = afm_w8_sg_load_scale<SCALE_DTYPE>(scales, sg_row + ulong(g));
            s_u = afm_w8_sg_load_scale<SCALE_DTYPE>(scales, su_row + ulong(g));
        }
        const uchar4 qg4 = *reinterpret_cast<device const uchar4*>(wg_row + gk4);
        const uchar4 qu4 = *reinterpret_cast<device const uchar4*>(wu_row + gk4);
        const float4 wg4 = afm_w8_sg_dequant_uchar4<FORMAT>(qg4, s_g);
        const float4 wu4 = afm_w8_sg_dequant_uchar4<FORMAT>(qu4, s_u);

        if (bf16_vec4) {
            for (uint m = 0u; m < M; ++m) {
                const bfloat4 x4 = *reinterpret_cast<device const bfloat4*>(
                    xb + ulong(m) * ulong(K) + ulong(gk4));
                const float x0 = float(x4.x);
                const float x1 = float(x4.y);
                const float x2 = float(x4.z);
                const float x3 = float(x4.w);
                float tg = fma(x0, wg4.x, acc_g[m]);
                tg = fma(x1, wg4.y, tg);
                tg = fma(x2, wg4.z, tg);
                acc_g[m] = fma(x3, wg4.w, tg);
                float tu = fma(x0, wu4.x, acc_u[m]);
                tu = fma(x1, wu4.y, tu);
                tu = fma(x2, wu4.z, tu);
                acc_u[m] = fma(x3, wu4.w, tu);
            }
        } else {
            for (uint m = 0u; m < M; ++m) {
                const ulong x_base = ulong(m) * ulong(K) + ulong(gk4);
                const float x0 = afm_w8_sg_load_elem(x_in, x_base + 0ul, p.in_dtype);
                const float x1 = afm_w8_sg_load_elem(x_in, x_base + 1ul, p.in_dtype);
                const float x2 = afm_w8_sg_load_elem(x_in, x_base + 2ul, p.in_dtype);
                const float x3 = afm_w8_sg_load_elem(x_in, x_base + 3ul, p.in_dtype);
                float tg = fma(x0, wg4.x, acc_g[m]);
                tg = fma(x1, wg4.y, tg);
                tg = fma(x2, wg4.z, tg);
                acc_g[m] = fma(x3, wg4.w, tg);
                float tu = fma(x0, wu4.x, acc_u[m]);
                tu = fma(x1, wu4.y, tu);
                tu = fma(x2, wu4.z, tu);
                acc_u[m] = fma(x3, wu4.w, tu);
            }
        }
    }

    if (k_full_end < K) {
        const uint k0 = k_full_end;
        const uint gk4 = k0 + lane * 4u;
        float s_g = 0.0f;
        float s_u = 0.0f;
        if (FORMAT == AFM_W8_SG_FMT_INT8_G128) {
            const uint g = k0 >> 7u;
            if (lane == 0u) {
                s_g = afm_w8_sg_load_scale<SCALE_DTYPE>(scales, sg_row + ulong(g));
                s_u = afm_w8_sg_load_scale<SCALE_DTYPE>(scales, su_row + ulong(g));
            }
            s_g = simd_broadcast_first(s_g);
            s_u = simd_broadcast_first(s_u);
        } else if (gk4 < K) {
            const uint g = (k0 >> 5u) + (lane >> 3u);
            s_g = afm_w8_sg_load_scale<SCALE_DTYPE>(scales, sg_row + ulong(g));
            s_u = afm_w8_sg_load_scale<SCALE_DTYPE>(scales, su_row + ulong(g));
        }

        if (gk4 + 4u <= K) {
            const uchar4 qg4 = *reinterpret_cast<device const uchar4*>(wg_row + gk4);
            const uchar4 qu4 = *reinterpret_cast<device const uchar4*>(wu_row + gk4);
            const float4 wg4 = afm_w8_sg_dequant_uchar4<FORMAT>(qg4, s_g);
            const float4 wu4 = afm_w8_sg_dequant_uchar4<FORMAT>(qu4, s_u);
            if (bf16_vec4) {
                for (uint m = 0u; m < M; ++m) {
                    const bfloat4 x4 = *reinterpret_cast<device const bfloat4*>(
                        xb + ulong(m) * ulong(K) + ulong(gk4));
                    const float x0 = float(x4.x);
                    const float x1 = float(x4.y);
                    const float x2 = float(x4.z);
                    const float x3 = float(x4.w);
                    float tg = fma(x0, wg4.x, acc_g[m]);
                    tg = fma(x1, wg4.y, tg);
                    tg = fma(x2, wg4.z, tg);
                    acc_g[m] = fma(x3, wg4.w, tg);
                    float tu = fma(x0, wu4.x, acc_u[m]);
                    tu = fma(x1, wu4.y, tu);
                    tu = fma(x2, wu4.z, tu);
                    acc_u[m] = fma(x3, wu4.w, tu);
                }
            } else {
                for (uint m = 0u; m < M; ++m) {
                    const ulong x_base = ulong(m) * ulong(K) + ulong(gk4);
                    const float x0 = afm_w8_sg_load_elem(x_in, x_base + 0ul, p.in_dtype);
                    const float x1 = afm_w8_sg_load_elem(x_in, x_base + 1ul, p.in_dtype);
                    const float x2 = afm_w8_sg_load_elem(x_in, x_base + 2ul, p.in_dtype);
                    const float x3 = afm_w8_sg_load_elem(x_in, x_base + 3ul, p.in_dtype);
                    float tg = fma(x0, wg4.x, acc_g[m]);
                    tg = fma(x1, wg4.y, tg);
                    tg = fma(x2, wg4.z, tg);
                    acc_g[m] = fma(x3, wg4.w, tg);
                    float tu = fma(x0, wu4.x, acc_u[m]);
                    tu = fma(x1, wu4.y, tu);
                    tu = fma(x2, wu4.z, tu);
                    acc_u[m] = fma(x3, wu4.w, tu);
                }
            }
        } else if (gk4 < K) {
            for (uint j = 0u; j < 4u; ++j) {
                const uint gk = gk4 + j;
                if (gk < K) {
                    const float wg = afm_w8_sg_dequant_elem<FORMAT>(wg_row[gk], s_g);
                    const float wu = afm_w8_sg_dequant_elem<FORMAT>(wu_row[gk], s_u);
                    for (uint m = 0u; m < M; ++m) {
                        const float xv = afm_w8_sg_load_elem(
                            x_in, ulong(m) * ulong(K) + ulong(gk), p.in_dtype);
                        acc_g[m] = fma(xv, wg, acc_g[m]);
                        acc_u[m] = fma(xv, wu, acc_u[m]);
                    }
                }
            }
        }
    }

    const float bg = (p.has_bias != 0u) ? bias[h] : 0.0f;
    const float bu = (p.has_bias != 0u) ? bias[row_u] : 0.0f;
    for (uint m = 0u; m < M; ++m) {
        const float gv = simd_sum(acc_g[m]) + bg;
        const float uv = simd_sum(acc_u[m]) + bu;
        if (lane == 0u) {
            const float v = afm_w8_sg_silu(gv) * uv;
            afm_w8_sg_store_elem(out, ulong(m) * ulong(out_eff) + ulong(h), v, p.out_dtype);
        }
    }
}

kernel void afm_w8a16_gemv_linear_sg_int8_g128(
    device const uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    afm_w8a16_gemv_linear_sg_impl<AFM_W8_SG_FMT_INT8_G128, AFM_W8_SG_SCALE_BF16>(
        x_in, w_q, scales, bias, out, p, gid, tid);
}

kernel void afm_w8a16_gemv_linear_sg_e4m3_g32_bf16(
    device const uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    afm_w8a16_gemv_linear_sg_impl<AFM_W8_SG_FMT_E4M3_G32, AFM_W8_SG_SCALE_BF16>(
        x_in, w_q, scales, bias, out, p, gid, tid);
}

kernel void afm_w8a16_gemv_linear_sg_e4m3_g32_ue8m0(
    device const uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    afm_w8a16_gemv_linear_sg_impl<AFM_W8_SG_FMT_E4M3_G32, AFM_W8_SG_SCALE_UE8M0>(
        x_in, w_q, scales, bias, out, p, gid, tid);
}

kernel void afm_w8a16_gemv_swiglu_sg_int8_g128(
    device const uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    afm_w8a16_gemv_swiglu_sg_impl<AFM_W8_SG_FMT_INT8_G128, AFM_W8_SG_SCALE_BF16>(
        x_in, w_q, scales, bias, out, p, gid, tid);
}

kernel void afm_w8a16_gemv_swiglu_sg_e4m3_g32_bf16(
    device const uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    afm_w8a16_gemv_swiglu_sg_impl<AFM_W8_SG_FMT_E4M3_G32, AFM_W8_SG_SCALE_BF16>(
        x_in, w_q, scales, bias, out, p, gid, tid);
}

kernel void afm_w8a16_gemv_swiglu_sg_e4m3_g32_ue8m0(
    device const uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    afm_w8a16_gemv_swiglu_sg_impl<AFM_W8_SG_FMT_E4M3_G32, AFM_W8_SG_SCALE_UE8M0>(
        x_in, w_q, scales, bias, out, p, gid, tid);
}

// ===========================================================================
// 3. Portable MSL 3.1 simdgroup_float8x8 Tiled W8A16 GEMM (BM=64, BN=64, BK=32)
//    Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
//    TG memory: As[64*32] + Bs[64*32] floats = 16,384 B (16 KiB).
// ===========================================================================
template <uint32_t FORMAT, uint32_t SCALE_DTYPE>
inline void afm_w8a16_linear_sg_impl(
    device const uchar* x_in,
    device const uchar* w_q,
    device const uchar* scales,
    device const float* bias,
    device uchar* out,
    constant AfmMetalW8FwdParamsGpu& p,
    threadgroup float* As,
    threadgroup float* Bs,
    uint3 gid,
    uint3 tid)
{
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    if (M == 0u || N == 0u || K == 0u) return;

    const uint row0 = gid.y * 64u;
    const uint col0 = gid.x * 64u;
    if (row0 >= M || col0 >= N) return;

    const uint sg = tid.x >> 5u;
    const uint lane = tid.x & 31u;
    const uint sg_r0 = (sg >> 1u) * 32u;
    const uint sg_c0 = (sg & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    _Pragma("clang loop unroll(full)")
    for (uint a = 0u; a < 4u; ++a) {
        _Pragma("clang loop unroll(full)")
        for (uint b = 0u; b < 4u; ++b) {
            acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const uint gk = k0 + lane;
        const bool k_ok = (gk < K);
        const uint g = (FORMAT == AFM_W8_SG_FMT_INT8_G128) ? (k0 >> 7u) : (k0 >> 5u);

        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 16u; ++i) {
            const uint rc = sg + i * 4u;
            const uint gr = row0 + rc;
            As[rc * 32u + lane] = (gr < M && k_ok)
                ? afm_w8_sg_load_elem(x_in, ulong(gr) * ulong(K) + ulong(gk), p.in_dtype)
                : 0.0f;

            const uint gc = col0 + rc;
            float s = 0.0f;
            if (lane == 0u && gc < N) {
                s = afm_w8_sg_load_scale<SCALE_DTYPE>(
                    scales, ulong(gc) * ulong(p.n_groups) + ulong(g));
            }
            s = simd_broadcast_first(s);
            Bs[rc * 32u + lane] = (gc < N && k_ok)
                ? afm_w8_sg_dequant_elem<FORMAT>(
                      w_q[ulong(gc) * ulong(p.padded_in) + ulong(gk)], s)
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 am[4];
            simdgroup_float8x8 bm[4];
            _Pragma("clang loop unroll(full)")
            for (uint a = 0u; a < 4u; ++a) {
                simdgroup_load(am[a], As + (sg_r0 + a * 8u) * 32u + kk, 32u);
            }
            _Pragma("clang loop unroll(full)")
            for (uint b = 0u; b < 4u; ++b) {
                simdgroup_load(bm[b], Bs + (sg_c0 + b * 8u) * 32u + kk, 32u, ulong2(0u, 0u), true);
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

    const bool has_bias = (p.has_bias != 0u);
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
                        if (has_bias) v += bias[col];
                        afm_w8_sg_store_elem(out, ulong(row) * ulong(N) + ulong(col), v, p.out_dtype);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ===========================================================================
// 4. Portable MSL 3.1 simdgroup_float8x8 Tiled Fused SwiGLU (2x2 sub-tiles of 32x32)
//    Grid: ((out_eff + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
//    TG memory: As[32*32] + Bgs[32*32] + Bvs[32*32] floats = 12,288 B (12 KiB).
// ===========================================================================
template <uint32_t FORMAT, uint32_t SCALE_DTYPE>
inline void afm_w8a16_swiglu_sg_impl(
    device const uchar* x_in,
    device const uchar* w_q,
    device const uchar* scales,
    device const float* bias,
    device uchar* out,
    constant AfmMetalW8FwdParamsGpu& p,
    threadgroup float* As,
    threadgroup float* Bgs,
    threadgroup float* Bvs,
    uint3 gid,
    uint3 tid)
{
    const uint M = p.M;
    const uint out_eff = p.out_eff;
    const uint K = p.K;
    if (M == 0u || out_eff == 0u || K == 0u) return;

    const uint row0 = gid.y * 64u;
    const uint col0 = gid.x * 64u;
    if (row0 >= M || col0 >= out_eff) return;

    const uint sg = tid.x >> 5u;
    const uint lane = tid.x & 31u;
    const uint sg_r0 = (sg >> 1u) * 16u;
    const uint sg_c0 = (sg & 1u) * 16u;
    const bool has_bias = (p.has_bias != 0u);

    device const uchar* w_up_base = w_q + ulong(out_eff) * ulong(p.padded_in);
    const ulong scale_elem_bytes = (SCALE_DTYPE == AFM_W8_SG_SCALE_UE8M0) ? 1ul : 2ul;
    device const uchar* s_up_base = scales + ulong(out_eff) * ulong(p.n_groups) * scale_elem_bytes;

    threadgroup float* sg_g = As + sg * 64u;
    threadgroup float* sg_v = Bgs + sg * 64u;

    _Pragma("clang loop unroll(full)")
    for (uint sub_r = 0u; sub_r < 64u; sub_r += 32u) {
        const uint r_tile0 = row0 + sub_r;
        if (r_tile0 >= M) continue;
        _Pragma("clang loop unroll(full)")
        for (uint sub_c = 0u; sub_c < 64u; sub_c += 32u) {
            const uint c_tile0 = col0 + sub_c;
            if (c_tile0 >= out_eff) continue;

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

            for (uint k0 = 0u; k0 < K; k0 += 32u) {
                const uint gk = k0 + lane;
                const bool k_ok = (gk < K);
                const uint g = (FORMAT == AFM_W8_SG_FMT_INT8_G128) ? (k0 >> 7u) : (k0 >> 5u);

                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 8u; ++i) {
                    const uint rc = sg + i * 4u;
                    const uint gr = r_tile0 + rc;
                    As[rc * 32u + lane] = (gr < M && k_ok)
                        ? afm_w8_sg_load_elem(x_in, ulong(gr) * ulong(K) + ulong(gk), p.in_dtype)
                        : 0.0f;

                    const uint gc = c_tile0 + rc;
                    float s_g = 0.0f;
                    float s_u = 0.0f;
                    if (lane == 0u && gc < out_eff) {
                        const ulong s_idx = ulong(gc) * ulong(p.n_groups) + ulong(g);
                        s_g = afm_w8_sg_load_scale<SCALE_DTYPE>(scales, s_idx);
                        s_u = afm_w8_sg_load_scale<SCALE_DTYPE>(s_up_base, s_idx);
                    }
                    s_g = simd_broadcast_first(s_g);
                    s_u = simd_broadcast_first(s_u);
                    if (gc < out_eff && k_ok) {
                        const ulong w_idx = ulong(gc) * ulong(p.padded_in) + ulong(gk);
                        Bgs[rc * 32u + lane] = afm_w8_sg_dequant_elem<FORMAT>(w_q[w_idx], s_g);
                        Bvs[rc * 32u + lane] = afm_w8_sg_dequant_elem<FORMAT>(w_up_base[w_idx], s_u);
                    } else {
                        Bgs[rc * 32u + lane] = 0.0f;
                        Bvs[rc * 32u + lane] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                _Pragma("clang loop unroll(full)")
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 am[2];
                    simdgroup_float8x8 bgm[2];
                    simdgroup_float8x8 bvm[2];
                    _Pragma("clang loop unroll(full)")
                    for (uint a = 0u; a < 2u; ++a) {
                        simdgroup_load(am[a], As + (sg_r0 + a * 8u) * 32u + kk, 32u);
                    }
                    _Pragma("clang loop unroll(full)")
                    for (uint b = 0u; b < 2u; ++b) {
                        const uint b_off = (sg_c0 + b * 8u) * 32u + kk;
                        simdgroup_load(bgm[b], Bgs + b_off, 32u, ulong2(0u, 0u), true);
                        simdgroup_load(bvm[b], Bvs + b_off, 32u, ulong2(0u, 0u), true);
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
                    if (r_base < M && c_base < out_eff) {
                        simdgroup_store(g_acc[a][b], sg_g, 8u);
                        simdgroup_store(v_acc[a][b], sg_v, 8u);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        _Pragma("clang loop unroll(full)")
                        for (uint t = 0u; t < 2u; ++t) {
                            const uint idx8 = lane + t * 32u;
                            const uint row = r_base + (idx8 >> 3u);
                            const uint col = c_base + (idx8 & 7u);
                            if (row < M && col < out_eff) {
                                float gv = sg_g[idx8];
                                float uv = sg_v[idx8];
                                if (has_bias) {
                                    gv += bias[col];
                                    uv += bias[col + out_eff];
                                }
                                const float v = afm_w8_sg_silu(gv) * uv;
                                afm_w8_sg_store_elem(
                                    out, ulong(row) * ulong(out_eff) + ulong(col), v, p.out_dtype);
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

kernel void afm_w8a16_linear_sg_int8_g128(
    device const uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float As[64u * 32u];
    threadgroup float Bs[64u * 32u];
    afm_w8a16_linear_sg_impl<AFM_W8_SG_FMT_INT8_G128, AFM_W8_SG_SCALE_BF16>(
        x_in, w_q, scales, bias, out, p, As, Bs, gid, tid);
}

kernel void afm_w8a16_linear_sg_e4m3_g32_bf16(
    device const uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float As[64u * 32u];
    threadgroup float Bs[64u * 32u];
    afm_w8a16_linear_sg_impl<AFM_W8_SG_FMT_E4M3_G32, AFM_W8_SG_SCALE_BF16>(
        x_in, w_q, scales, bias, out, p, As, Bs, gid, tid);
}

kernel void afm_w8a16_linear_sg_e4m3_g32_ue8m0(
    device const uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float As[64u * 32u];
    threadgroup float Bs[64u * 32u];
    afm_w8a16_linear_sg_impl<AFM_W8_SG_FMT_E4M3_G32, AFM_W8_SG_SCALE_UE8M0>(
        x_in, w_q, scales, bias, out, p, As, Bs, gid, tid);
}

kernel void afm_w8a16_swiglu_sg_int8_g128(
    device const uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float As[32u * 32u];
    threadgroup float Bgs[32u * 32u];
    threadgroup float Bvs[32u * 32u];
    afm_w8a16_swiglu_sg_impl<AFM_W8_SG_FMT_INT8_G128, AFM_W8_SG_SCALE_BF16>(
        x_in, w_q, scales, bias, out, p, As, Bgs, Bvs, gid, tid);
}

kernel void afm_w8a16_swiglu_sg_e4m3_g32_bf16(
    device const uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float As[32u * 32u];
    threadgroup float Bgs[32u * 32u];
    threadgroup float Bvs[32u * 32u];
    afm_w8a16_swiglu_sg_impl<AFM_W8_SG_FMT_E4M3_G32, AFM_W8_SG_SCALE_BF16>(
        x_in, w_q, scales, bias, out, p, As, Bgs, Bvs, gid, tid);
}

kernel void afm_w8a16_swiglu_sg_e4m3_g32_ue8m0(
    device const uchar* x_in [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant AfmMetalW8FwdParamsGpu& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float As[32u * 32u];
    threadgroup float Bgs[32u * 32u];
    threadgroup float Bvs[32u * 32u];
    afm_w8a16_swiglu_sg_impl<AFM_W8_SG_FMT_E4M3_G32, AFM_W8_SG_SCALE_UE8M0>(
        x_in, w_q, scales, bias, out, p, As, Bgs, Bvs, gid, tid);
}
