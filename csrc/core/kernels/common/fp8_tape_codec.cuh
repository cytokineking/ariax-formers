// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Universal All-5-Arch (sm_80/86/89/90a/120a) Fused Epilogue/Prologue
// Split-Plane (SoA) MXFP8 UE8M0 & E4M3 Activation Tape Codec.
//
// Promoted from W17-4 Stage-1 prototype (fp8_tape_fused_proto.cuh):
// - Immutable Default: fp8_tape_mode == 0 (BC2_CUDA_FP8=0) lossless BF16 is NEVER altered.
// - Strict HybB+ Precision Laws:
//     1) T1 block pair_in (Z0) ALWAYS stays 256 B/row BF16.
//     2) TA Q and TA K ALWAYS stay 256 B/row BF16.
//     3) Saved Z0 (T2Z+), Z_bounds, TA_O, TM_tri, TM_planes use 132 B/row MXFP8 UE8M0
//        SoA split-plane: 256 B-aligned E4M3FN data plane + 256 B-aligned UE8M0 scale plane
//        (1 B per 32 contiguous elements; 4x 32-elem scales per C_z=128 row).
// - Hardware PTX E4M3FN on >= sm_890 (Ada/Hopper/Blackwell), exact IEEE RN-even satfinite
//   branchless software E4M3FN fallback on sm_80/sm_86 (Ampere).
// - 0 B stack, 0 B spills, zero cudaMalloc/cudaFree, 100% CUDA Graph capture-safe.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tc2::fp8_tape {

using bf = __nv_bfloat16;

inline constexpr int kCz = 128;
inline constexpr int kMxGroup = 32;
inline constexpr int kMxGroupsPerRow = kCz / kMxGroup;  // 4
inline constexpr uint64_t kAlignBytes = 256ULL;
inline constexpr float kE4m3Max = 448.0f;
inline constexpr float kInvE4m3Max = 1.0f / 448.0f;
inline constexpr float kMinF32Scale = 7.52316384526264e-37f;       // 2^-120
inline constexpr float kMinF16NormalScale = 6.103515625e-5f;       // 2^-14
inline constexpr float kMinF16SubnormalScale = 5.960464477539063e-8f;  // 2^-24
inline constexpr float kMinF16SafeScale = kMinF16SubnormalScale;

enum class TapeFormat : uint32_t {
  kBf16 = 0u,        // 256 B/row lossless baseline
  kE4m3F16s = 1u,    // 130 B/row: [N, 128] e4m3 + [N] fp16 per-row scale (1.969x)
  kE4m3F32s = 2u,    // 132 B/row: [N, 128] e4m3 + [N] fp32 per-row scale (1.939x)
  kMxfp8Ue8m0 = 3u   // 132 B/row: [N, 128] e4m3 + [N, 4] ue8m0 K32 scales (1.939x)
};

struct SplitPlaneLayout {
  uint64_t data_bytes;
  uint64_t scale_offset;  // 256 B-aligned offset from plane base pointer.
  uint64_t scale_bytes;
  uint64_t total_bytes;   // 256 B-aligned total slice bytes.
  uint32_t bytes_per_row_nominal;
};

__host__ __device__ constexpr uint64_t align_up_256(uint64_t n) noexcept {
  return (n + (kAlignBytes - 1ULL)) & ~(kAlignBytes - 1ULL);
}

__host__ __device__ constexpr SplitPlaneLayout compute_split_plane_layout(
    uint64_t n_rows, TapeFormat fmt) noexcept {
  if (fmt == TapeFormat::kBf16) {
    const uint64_t db = n_rows * (kCz * 2ULL);
    return {db, 0ULL, 0ULL, align_up_256(db), 256u};
  }
  const uint64_t db = n_rows * kCz;
  const uint64_t soff = align_up_256(db);
  const uint64_t sb =
      (fmt == TapeFormat::kE4m3F16s) ? (n_rows * 2ULL) : (n_rows * 4ULL);
  const uint32_t bpr = (fmt == TapeFormat::kE4m3F16s) ? 130u : 132u;
  return {db, soff, sb, align_up_256(soff + sb), bpr};
}

__host__ __device__ constexpr SplitPlaneLayout compute_mxfp8_elems_layout(
    uint64_t n_elems) noexcept {
  const uint64_t soff = align_up_256(n_elems);
  const uint64_t sb = (n_elems == 0ULL) ? 0ULL : (1ULL + (n_elems - 1ULL) / kMxGroup);
  return {n_elems, soff, sb, align_up_256(soff + sb), 132u};
}

__host__ __device__ inline void mxfp8_slice_ptrs(
    void* slice_base, uint64_t n_elems, uint8_t** out_q, uint32_t** out_s4) noexcept {
  uint8_t* base = static_cast<uint8_t*>(slice_base);
  *out_q = base;
  *out_s4 = reinterpret_cast<uint32_t*>(base + align_up_256(n_elems));
}

__host__ __device__ inline void mxfp8_slice_cptrs(
    const void* slice_base, uint64_t n_elems,
    const uint8_t** out_q, const uint32_t** out_s4) noexcept {
  const uint8_t* base = static_cast<const uint8_t*>(slice_base);
  *out_q = base;
  *out_s4 = reinterpret_cast<const uint32_t*>(base + align_up_256(n_elems));
}

// ============================================================================
// Portable IEEE Round-to-Nearest-Even Satfinite E4M3FN Software Helpers
// (Used on sm_80/sm_86 where hardware E4M3 PTX is unavailable; also host-callable.)
// ============================================================================
__host__ __device__ __forceinline__ uint8_t float_to_e4m3fn_sw(float x) noexcept {
#if defined(__CUDA_ARCH__)
  const uint32_t bits = __float_as_uint(x);
#else
  uint32_t bits = 0u;
  __builtin_memcpy(&bits, &x, sizeof(bits));
#endif
  const uint32_t sign = (bits >> 24) & 0x80u;
  const uint32_t mag = bits & 0x7fffffffu;
  if (mag > 0x7f800000u) {
    return 0x7fu;  // Canonical NaN matching PTX cvt.rn.satfinite.e4m3x2.f32
  }
  if (mag >= 0x43e00000u) {
    return static_cast<uint8_t>(sign | 0x7eu);  // Saturate >= 448.0f (incl. +/-Inf)
  }
  if (mag < 0x3c800000u) {
    // Subnormal / zero region: |x| < 2^-6 = 0.015625f.
    // Adding 2^14 = 16384.0f aligns ULP to 2^-9 and performs exact IEEE RN-even rounding;
    // overflow into 8 * 2^-9 = 2^-6 yields code 0x08 (smallest normal E4M3FN) automatically.
#if defined(__CUDA_ARCH__)
    const float am = __uint_as_float(mag);
    const uint32_t sub = __float_as_uint(am + 16384.0f) - 0x46800000u;
#else
    float am = 0.0f;
    __builtin_memcpy(&am, &mag, sizeof(am));
    const float shifted = am + 16384.0f;
    uint32_t sbits = 0u;
    __builtin_memcpy(&sbits, &shifted, sizeof(sbits));
    const uint32_t sub = sbits - 0x46800000u;
#endif
    return static_cast<uint8_t>(sign | sub);
  }
  // Normal region: 2^-6 <= |x| < 448.0f.
  // Bias shift: 127 - 7 = 120; round-to-nearest-even at bit 20.
  const uint32_t round_bias = 0x0007ffffu + ((mag >> 20) & 1u);
  const uint32_t rounded = mag + round_bias;
  if (rounded >= 0x43e00000u) {
    return static_cast<uint8_t>(sign | 0x7eu);
  }
  const uint32_t exp = (rounded >> 23) - 120u;
  const uint32_t mant = (rounded >> 20) & 0x7u;
  return static_cast<uint8_t>(sign | (exp << 3) | mant);
}

__host__ __device__ __forceinline__ float e4m3fn_to_float_sw(uint8_t c) noexcept {
  const uint32_t sign = static_cast<uint32_t>(c & 0x80u) << 24;
  const uint32_t em = static_cast<uint32_t>(c & 0x7fu);
  if (em == 0x7fu) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(0x7fc00000u);
#else
    const uint32_t qnan = 0x7fc00000u;
    float r = 0.0f;
    __builtin_memcpy(&r, &qnan, sizeof(r));
    return r;
#endif
  }
  const uint32_t exp = em >> 3;
  const uint32_t mant = em & 0x7u;
  if (exp == 0u) {
    const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
    return (sign != 0u) ? -mag : mag;
  }
  const uint32_t fbits = sign | ((exp + 120u) << 23) | (mant << 20);
#if defined(__CUDA_ARCH__)
  return __uint_as_float(fbits);
#else
  float r = 0.0f;
  __builtin_memcpy(&r, &fbits, sizeof(r));
  return r;
#endif
}

// ============================================================================
// Device Scalar / Vector Conversion Primitives (All 5 CUDA Archs)
// ============================================================================
__device__ __forceinline__ float2 bf16x2_to_f2(uint32_t v) noexcept {
  return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}

__device__ __forceinline__ uint32_t f2_to_bf16x2(float lo, float hi) noexcept {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ float rcp_approx_ftz(float x) noexcept {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ uint32_t pack_e4m3x4(
    float a0, float a1, float a2, float a3) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t r;
  asm("{\n.reg .b16 t0, t1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 t0, %2, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 t1, %4, %3;\n"
      "mov.b32 %0, {t0, t1};\n}\n"
      : "=r"(r)
      : "f"(a0), "f"(a1), "f"(a2), "f"(a3));
  return r;
#else
  const uint32_t b0 = static_cast<uint32_t>(float_to_e4m3fn_sw(a0));
  const uint32_t b1 = static_cast<uint32_t>(float_to_e4m3fn_sw(a1));
  const uint32_t b2 = static_cast<uint32_t>(float_to_e4m3fn_sw(a2));
  const uint32_t b3 = static_cast<uint32_t>(float_to_e4m3fn_sw(a3));
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

__device__ __forceinline__ float2 unpack_e4m3x2_f2(uint16_t e2) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t h2 = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(e2));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  return make_float2(
      e4m3fn_to_float_sw(static_cast<uint8_t>(e2 & 0xffu)),
      e4m3fn_to_float_sw(static_cast<uint8_t>(e2 >> 8)));
#endif
}

__device__ __forceinline__ void unpack_e4m3x4_f4(
    uint32_t q4, float& o0, float& o1, float& o2, float& o3) noexcept {
  const float2 f0 = unpack_e4m3x2_f2(static_cast<uint16_t>(q4 & 0xffffu));
  const float2 f1 = unpack_e4m3x2_f2(static_cast<uint16_t>(q4 >> 16));
  o0 = f0.x; o1 = f0.y; o2 = f1.x; o3 = f1.y;
}

__device__ __forceinline__ void compute_e4m3_f32_scale(
    float amax, float& out_s, float& out_inv_s) noexcept {
  const bool valid = (amax > 0.0f) && isfinite(amax);
  const float raw_s = amax * kInvE4m3Max;
  const bool clamp_lo = valid && (raw_s < kMinF32Scale);
  out_s = valid ? (clamp_lo ? kMinF32Scale : raw_s) : 0.0f;
  out_inv_s = valid ? (clamp_lo ? __uint_as_float(0x7b800000u) : rcp_approx_ftz(raw_s)) : 0.0f;
}

__device__ __forceinline__ void compute_e4m3_f16_scale(
    float amax, __half& out_sh, float& out_inv_s) noexcept {
  const bool valid = (amax > 0.0f) && isfinite(amax);
  const float raw_s = fminf(amax * kInvE4m3Max, 65504.0f);
  const bool clamp_lo = valid && (raw_s < kMinF16SubnormalScale);
  const __half sh = valid ? __float2half_rn(clamp_lo ? kMinF16SubnormalScale : raw_s)
                          : __float2half_rn(0.0f);
  const float eff_s = __half2float(sh);
  out_sh = sh;
  out_inv_s = (valid && eff_s > 0.0f) ? rcp_approx_ftz(eff_s) : 0.0f;
}

// Exact UE8M0 power-of-two block-32 scale encoding (3 integer ops, ZERO division/rcp!).
// Chooses S = 2^(exp-127) >= amax / 448.0f so all finite inputs map strictly inside [-448, 448].
// Contract for non-finite / zero groups (matches W17-4 reference quantizer):
//   - If amax == 0 or !isfinite(amax) (e.g. group contains +/-Inf), sets out_inv_s = 0 and
//     returns finite sentinel exp = 127 (scale = 1.0f): finite lanes in that poisoned group
//     encode to 0.0 and +/-Inf encodes to NaN (0x7F), preventing Inf scale propagation.
//   - Caller is expected to screen non-finite activations before backward replay.
__device__ __forceinline__ uint8_t amax_to_ue8m0(float amax, float& out_inv_s) noexcept {
  if (!(amax > 0.0f) || !isfinite(amax)) {
    out_inv_s = 0.0f;
    return 127u;  // 2^0 = 1.0f finite sentinel
  }
  const float need = amax * kInvE4m3Max;
  uint32_t exp = (__float_as_uint(need) + 0x007fffffu) >> 23;
  if (exp < 1u) {
    exp = 1u;
  } else if (exp > 253u) {
    exp = 253u;
  }
  out_inv_s = __uint_as_float((254u - exp) << 23);
  return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) noexcept {
  if (e == 255u) return 0.0f;
  if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127
  return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// ============================================================================
// Warp / Sub-Warp Reduction Helpers
// ============================================================================
__device__ __forceinline__ float pair_max(float v) noexcept {
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
}
__device__ __forceinline__ float quad_max(float v) noexcept {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float oct_max(float v) noexcept {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
}
__device__ __forceinline__ float warp_max(float v) noexcept {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  }
  return v;
}

__device__ __forceinline__ float compute_amax_4(const float (&v)[4]) noexcept {
  return fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
}
__device__ __forceinline__ float compute_amax_8(const float (&v)[8]) noexcept {
  const float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  const float b = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
  return fmaxf(a, b);
}
__device__ __forceinline__ float compute_amax_16(const float (&v)[16]) noexcept {
  float m = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(v[i]));
  return m;
}
__device__ __forceinline__ float compute_amax_32(const float (&v)[32]) noexcept {
  float m = 0.0f;
  #pragma unroll
  for (int i = 0; i < 32; ++i) m = fmaxf(m, fabsf(v[i]));
  return m;
}

// ============================================================================
// PRODUCTION PRIMARY API: Geometry B (tpr=8, o16, 16 elems/thread = 1x uint4)
// Winner on RTX 5090 silicon: -48.0%..-48.4% HBM time, 16 regs load, 33 regs store!
// Full-warp safe: every lane in the warp participates in __shfl_sync; global
// loads/stores are guarded by `valid`.
// ============================================================================
__device__ __forceinline__ void tc2_mxfp8_store_row_soa(
    uint8_t* __restrict__ dst_q, uint32_t* __restrict__ dst_s4,
    int64_t row, int t8, const float (&v)[16], bool valid = true) noexcept {
  const float local_am = valid ? compute_amax_16(v) : 0.0f;
  const float am = pair_max(local_am);
  float inv = 0.0f;
  const uint32_t e = static_cast<uint32_t>(amax_to_ue8m0(am, inv));
  const int base = static_cast<int>(threadIdx.x & 24u);
  const uint32_t e0 = __shfl_sync(0xffffffffu, e, base + 0);
  const uint32_t e1 = __shfl_sync(0xffffffffu, e, base + 2);
  const uint32_t e2 = __shfl_sync(0xffffffffu, e, base + 4);
  const uint32_t e3 = __shfl_sync(0xffffffffu, e, base + 6);
  if (valid) {
    if (t8 == 0) {
      dst_s4[row] = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
    }
    reinterpret_cast<uint4*>(dst_q + (row << 7))[t8] = make_uint4(
        pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv),
        pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
        pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv),
        pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
  }
}

__device__ __forceinline__ void tc2_mxfp8_load_row_soa(
    const uint8_t* __restrict__ src_q, const uint32_t* __restrict__ src_s4,
    int64_t row, int t8, float (&v)[16]) noexcept {
  const uint32_t s4 = __ldg(src_s4 + row);
  const uint8_t eb = static_cast<uint8_t>((s4 >> ((t8 >> 1) << 3)) & 0xffu);
  const float sc = ue8m0_to_f32(eb);
  const uint4 a = __ldg(reinterpret_cast<const uint4*>(src_q + (row << 7)) + t8);
  unpack_e4m3x4_f4(a.x, v[0], v[1], v[2], v[3]);
  unpack_e4m3x4_f4(a.y, v[4], v[5], v[6], v[7]);
  unpack_e4m3x4_f4(a.z, v[8], v[9], v[10], v[11]);
  unpack_e4m3x4_f4(a.w, v[12], v[13], v[14], v[15]);
  #pragma unroll
  for (int i = 0; i < 16; ++i) v[i] *= sc;
}

// ============================================================================
// K32 Quad-8 Epilogue/Prologue Helpers (4 consecutive lanes = 32 elems = 1 MXFP8 block)
// Matches TriAttn v6 F3/B3 (q4 = lane & 3, 8 elems/thread) and TriMul K1 (tg&3, 8 elems/thread).
// All 4 lanes of a quad MUST hold uniform `valid` / `dst` predicates!
// ============================================================================
__device__ __forceinline__ uint2 quad_pack_e4m3x8_ue8m0(
    const float (&v)[8], uint8_t& out_exp) noexcept {
  const float am = quad_max(compute_amax_8(v));
  float inv = 0.0f;
  out_exp = amax_to_ue8m0(am, inv);
  return make_uint2(
      pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv),
      pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv));
}

__device__ __forceinline__ uint2 quad_pack_bf16x8_ue8m0(
    uint4 bv, uint8_t& out_exp) noexcept {
  const float2 f0 = bf16x2_to_f2(bv.x);
  const float2 f1 = bf16x2_to_f2(bv.y);
  const float2 f2 = bf16x2_to_f2(bv.z);
  const float2 f3 = bf16x2_to_f2(bv.w);
  const float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
  return quad_pack_e4m3x8_ue8m0(v, out_exp);
}

// Quad-mask variant safe when sibling quads in the same warp diverge (all 4 lanes in
// each q4 = lane & 3 quad share the same predicate, e.g. TriAttn v6 F3 g8 = lane >> 2).
__device__ __forceinline__ uint2 quad_pack_bf16x8_ue8m0_qmask(
    uint4 bv, uint8_t& out_exp) noexcept {
  const float2 f0 = bf16x2_to_f2(bv.x);
  const float2 f1 = bf16x2_to_f2(bv.y);
  const float2 f2 = bf16x2_to_f2(bv.z);
  const float2 f3 = bf16x2_to_f2(bv.w);
  const float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
  const unsigned qmask = 0x0fu << (threadIdx.x & 28u);
  float am = compute_amax_8(v);
  am = fmaxf(am, __shfl_xor_sync(qmask, am, 1));
  am = fmaxf(am, __shfl_xor_sync(qmask, am, 2));
  float inv = 0.0f;
  out_exp = amax_to_ue8m0(am, inv);
  return make_uint2(
      pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv),
      pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv));
}

__device__ __forceinline__ void unpack_e4m3x8_f8_scaled(
    uint2 qv, uint8_t exp_u8, float (&v)[8]) noexcept {
  const float sc = ue8m0_to_f32(exp_u8);
  unpack_e4m3x4_f4(qv.x, v[0], v[1], v[2], v[3]);
  unpack_e4m3x4_f4(qv.y, v[4], v[5], v[6], v[7]);
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= sc;
}

__device__ __forceinline__ uint4 unpack_e4m3x8_bf16x8_scaled(
    uint2 qv, uint8_t exp_u8) noexcept {
  float v[8];
  unpack_e4m3x8_f8_scaled(qv, exp_u8, v);
  return make_uint4(
      f2_to_bf16x2(v[0], v[1]),
      f2_to_bf16x2(v[2], v[3]),
      f2_to_bf16x2(v[4], v[5]),
      f2_to_bf16x2(v[6], v[7]));
}

// ============================================================================
// GEOMETRY A: 4 threads / row (quad), 32 elems / thread = 1 full MXFP8 block
// ============================================================================
__device__ __forceinline__ void epilogue_store_e4m3_f16s_q32(
    uint8_t* __restrict__ dst_q, __half* __restrict__ dst_s,
    int64_t row, int t4, const float (&v)[32]) noexcept {
  const float am = quad_max(compute_amax_32(v));
  __half sh;
  float inv;
  compute_e4m3_f16_scale(am, sh, inv);
  if (t4 == 0) dst_s[row] = sh;
  uint4* out4 = reinterpret_cast<uint4*>(dst_q + (row << 7)) + (t4 << 1);
  out4[0] = make_uint4(
      pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv),
      pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
      pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv),
      pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
  out4[1] = make_uint4(
      pack_e4m3x4(v[16] * inv, v[17] * inv, v[18] * inv, v[19] * inv),
      pack_e4m3x4(v[20] * inv, v[21] * inv, v[22] * inv, v[23] * inv),
      pack_e4m3x4(v[24] * inv, v[25] * inv, v[26] * inv, v[27] * inv),
      pack_e4m3x4(v[28] * inv, v[29] * inv, v[30] * inv, v[31] * inv));
}

__device__ __forceinline__ void epilogue_store_e4m3_f32s_q32(
    uint8_t* __restrict__ dst_q, float* __restrict__ dst_s,
    int64_t row, int t4, const float (&v)[32]) noexcept {
  const float am = quad_max(compute_amax_32(v));
  float sc, inv;
  compute_e4m3_f32_scale(am, sc, inv);
  if (t4 == 0) dst_s[row] = sc;
  uint4* out4 = reinterpret_cast<uint4*>(dst_q + (row << 7)) + (t4 << 1);
  out4[0] = make_uint4(
      pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv),
      pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
      pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv),
      pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
  out4[1] = make_uint4(
      pack_e4m3x4(v[16] * inv, v[17] * inv, v[18] * inv, v[19] * inv),
      pack_e4m3x4(v[20] * inv, v[21] * inv, v[22] * inv, v[23] * inv),
      pack_e4m3x4(v[24] * inv, v[25] * inv, v[26] * inv, v[27] * inv),
      pack_e4m3x4(v[28] * inv, v[29] * inv, v[30] * inv, v[31] * inv));
}

__device__ __forceinline__ void epilogue_store_mxfp8_q32(
    uint8_t* __restrict__ dst_q, uint32_t* __restrict__ dst_s4,
    int64_t row, int t4, const float (&v)[32]) noexcept {
  const float am = compute_amax_32(v);
  float inv;
  const uint32_t e = static_cast<uint32_t>(amax_to_ue8m0(am, inv));
  const int base = static_cast<int>(threadIdx.x & 28u);
  const uint32_t e0 = __shfl_sync(0xffffffffu, e, base + 0);
  const uint32_t e1 = __shfl_sync(0xffffffffu, e, base + 1);
  const uint32_t e2 = __shfl_sync(0xffffffffu, e, base + 2);
  const uint32_t e3 = __shfl_sync(0xffffffffu, e, base + 3);
  if (t4 == 0) {
    dst_s4[row] = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
  }
  uint4* out4 = reinterpret_cast<uint4*>(dst_q + (row << 7)) + (t4 << 1);
  out4[0] = make_uint4(
      pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv),
      pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
      pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv),
      pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
  out4[1] = make_uint4(
      pack_e4m3x4(v[16] * inv, v[17] * inv, v[18] * inv, v[19] * inv),
      pack_e4m3x4(v[20] * inv, v[21] * inv, v[22] * inv, v[23] * inv),
      pack_e4m3x4(v[24] * inv, v[25] * inv, v[26] * inv, v[27] * inv),
      pack_e4m3x4(v[28] * inv, v[29] * inv, v[30] * inv, v[31] * inv));
}

__device__ __forceinline__ void prologue_load_e4m3_f16s_q32(
    const uint8_t* __restrict__ src_q, const __half* __restrict__ src_s,
    int64_t row, int t4, float (&v)[32]) noexcept {
  const float sc = __half2float(__ldg(src_s + row));
  const uint4* in4 = reinterpret_cast<const uint4*>(src_q + (row << 7)) + (t4 << 1);
  const uint4 a = __ldg(in4 + 0);
  const uint4 b = __ldg(in4 + 1);
  unpack_e4m3x4_f4(a.x, v[0], v[1], v[2], v[3]);
  unpack_e4m3x4_f4(a.y, v[4], v[5], v[6], v[7]);
  unpack_e4m3x4_f4(a.z, v[8], v[9], v[10], v[11]);
  unpack_e4m3x4_f4(a.w, v[12], v[13], v[14], v[15]);
  unpack_e4m3x4_f4(b.x, v[16], v[17], v[18], v[19]);
  unpack_e4m3x4_f4(b.y, v[20], v[21], v[22], v[23]);
  unpack_e4m3x4_f4(b.z, v[24], v[25], v[26], v[27]);
  unpack_e4m3x4_f4(b.w, v[28], v[29], v[30], v[31]);
  #pragma unroll
  for (int i = 0; i < 32; ++i) v[i] *= sc;
}

__device__ __forceinline__ void prologue_load_e4m3_f32s_q32(
    const uint8_t* __restrict__ src_q, const float* __restrict__ src_s,
    int64_t row, int t4, float (&v)[32]) noexcept {
  const float sc = __ldg(src_s + row);
  const uint4* in4 = reinterpret_cast<const uint4*>(src_q + (row << 7)) + (t4 << 1);
  const uint4 a = __ldg(in4 + 0);
  const uint4 b = __ldg(in4 + 1);
  unpack_e4m3x4_f4(a.x, v[0], v[1], v[2], v[3]);
  unpack_e4m3x4_f4(a.y, v[4], v[5], v[6], v[7]);
  unpack_e4m3x4_f4(a.z, v[8], v[9], v[10], v[11]);
  unpack_e4m3x4_f4(a.w, v[12], v[13], v[14], v[15]);
  unpack_e4m3x4_f4(b.x, v[16], v[17], v[18], v[19]);
  unpack_e4m3x4_f4(b.y, v[20], v[21], v[22], v[23]);
  unpack_e4m3x4_f4(b.z, v[24], v[25], v[26], v[27]);
  unpack_e4m3x4_f4(b.w, v[28], v[29], v[30], v[31]);
  #pragma unroll
  for (int i = 0; i < 32; ++i) v[i] *= sc;
}

__device__ __forceinline__ void prologue_load_mxfp8_q32(
    const uint8_t* __restrict__ src_q, const uint32_t* __restrict__ src_s4,
    int64_t row, int t4, float (&v)[32]) noexcept {
  const uint32_t s4 = __ldg(src_s4 + row);
  const uint8_t eb = static_cast<uint8_t>((s4 >> (t4 << 3)) & 0xffu);
  const float sc = ue8m0_to_f32(eb);
  const uint4* in4 = reinterpret_cast<const uint4*>(src_q + (row << 7)) + (t4 << 1);
  const uint4 a = __ldg(in4 + 0);
  const uint4 b = __ldg(in4 + 1);
  unpack_e4m3x4_f4(a.x, v[0], v[1], v[2], v[3]);
  unpack_e4m3x4_f4(a.y, v[4], v[5], v[6], v[7]);
  unpack_e4m3x4_f4(a.z, v[8], v[9], v[10], v[11]);
  unpack_e4m3x4_f4(a.w, v[12], v[13], v[14], v[15]);
  unpack_e4m3x4_f4(b.x, v[16], v[17], v[18], v[19]);
  unpack_e4m3x4_f4(b.y, v[20], v[21], v[22], v[23]);
  unpack_e4m3x4_f4(b.z, v[24], v[25], v[26], v[27]);
  unpack_e4m3x4_f4(b.w, v[28], v[29], v[30], v[31]);
  #pragma unroll
  for (int i = 0; i < 32; ++i) v[i] *= sc;
}

// ============================================================================
// GEOMETRY B: 8 threads / row (octet), 16 elems / thread = 1x uint4 E4M3
// ============================================================================
__device__ __forceinline__ void epilogue_store_e4m3_f16s_o16(
    uint8_t* __restrict__ dst_q, __half* __restrict__ dst_s,
    int64_t row, int t8, const float (&v)[16]) noexcept {
  const float am = oct_max(compute_amax_16(v));
  __half sh;
  float inv;
  compute_e4m3_f16_scale(am, sh, inv);
  if (t8 == 0) dst_s[row] = sh;
  reinterpret_cast<uint4*>(dst_q + (row << 7))[t8] = make_uint4(
      pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv),
      pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
      pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv),
      pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
}

__device__ __forceinline__ void epilogue_store_e4m3_f32s_o16(
    uint8_t* __restrict__ dst_q, float* __restrict__ dst_s,
    int64_t row, int t8, const float (&v)[16]) noexcept {
  const float am = oct_max(compute_amax_16(v));
  float sc, inv;
  compute_e4m3_f32_scale(am, sc, inv);
  if (t8 == 0) dst_s[row] = sc;
  reinterpret_cast<uint4*>(dst_q + (row << 7))[t8] = make_uint4(
      pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv),
      pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
      pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv),
      pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
}

__device__ __forceinline__ void epilogue_store_mxfp8_o16(
    uint8_t* __restrict__ dst_q, uint32_t* __restrict__ dst_s4,
    int64_t row, int t8, const float (&v)[16]) noexcept {
  tc2_mxfp8_store_row_soa(dst_q, dst_s4, row, t8, v, true);
}

__device__ __forceinline__ void prologue_load_e4m3_f16s_o16(
    const uint8_t* __restrict__ src_q, const __half* __restrict__ src_s,
    int64_t row, int t8, float (&v)[16]) noexcept {
  const float sc = __half2float(__ldg(src_s + row));
  const uint4 a = __ldg(reinterpret_cast<const uint4*>(src_q + (row << 7)) + t8);
  unpack_e4m3x4_f4(a.x, v[0], v[1], v[2], v[3]);
  unpack_e4m3x4_f4(a.y, v[4], v[5], v[6], v[7]);
  unpack_e4m3x4_f4(a.z, v[8], v[9], v[10], v[11]);
  unpack_e4m3x4_f4(a.w, v[12], v[13], v[14], v[15]);
  #pragma unroll
  for (int i = 0; i < 16; ++i) v[i] *= sc;
}

__device__ __forceinline__ void prologue_load_e4m3_f32s_o16(
    const uint8_t* __restrict__ src_q, const float* __restrict__ src_s,
    int64_t row, int t8, float (&v)[16]) noexcept {
  const float sc = __ldg(src_s + row);
  const uint4 a = __ldg(reinterpret_cast<const uint4*>(src_q + (row << 7)) + t8);
  unpack_e4m3x4_f4(a.x, v[0], v[1], v[2], v[3]);
  unpack_e4m3x4_f4(a.y, v[4], v[5], v[6], v[7]);
  unpack_e4m3x4_f4(a.z, v[8], v[9], v[10], v[11]);
  unpack_e4m3x4_f4(a.w, v[12], v[13], v[14], v[15]);
  #pragma unroll
  for (int i = 0; i < 16; ++i) v[i] *= sc;
}

__device__ __forceinline__ void prologue_load_mxfp8_o16(
    const uint8_t* __restrict__ src_q, const uint32_t* __restrict__ src_s4,
    int64_t row, int t8, float (&v)[16]) noexcept {
  tc2_mxfp8_load_row_soa(src_q, src_s4, row, t8, v);
}

// ============================================================================
// GEOMETRY C: 32 threads / row (warp), 4 elems / thread (minimal reg pressure)
// ============================================================================
__device__ __forceinline__ void epilogue_store_e4m3_f16s_w4(
    uint8_t* __restrict__ dst_q, __half* __restrict__ dst_s,
    int64_t row, int lane, const float (&v)[4]) noexcept {
  const float am = warp_max(compute_amax_4(v));
  __half sh;
  float inv;
  compute_e4m3_f16_scale(am, sh, inv);
  if (lane == 0) dst_s[row] = sh;
  reinterpret_cast<uint32_t*>(dst_q + (row << 7))[lane] =
      pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
}

__device__ __forceinline__ void epilogue_store_e4m3_f32s_w4(
    uint8_t* __restrict__ dst_q, float* __restrict__ dst_s,
    int64_t row, int lane, const float (&v)[4]) noexcept {
  const float am = warp_max(compute_amax_4(v));
  float sc, inv;
  compute_e4m3_f32_scale(am, sc, inv);
  if (lane == 0) dst_s[row] = sc;
  reinterpret_cast<uint32_t*>(dst_q + (row << 7))[lane] =
      pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
}

__device__ __forceinline__ void epilogue_store_mxfp8_w4(
    uint8_t* __restrict__ dst_q, uint32_t* __restrict__ dst_s4,
    int64_t row, int lane, const float (&v)[4]) noexcept {
  const float am = oct_max(compute_amax_4(v));
  float inv;
  const uint32_t e = static_cast<uint32_t>(amax_to_ue8m0(am, inv));
  const uint32_t e0 = __shfl_sync(0xffffffffu, e, 0);
  const uint32_t e1 = __shfl_sync(0xffffffffu, e, 8);
  const uint32_t e2 = __shfl_sync(0xffffffffu, e, 16);
  const uint32_t e3 = __shfl_sync(0xffffffffu, e, 24);
  if (lane == 0) {
    dst_s4[row] = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
  }
  reinterpret_cast<uint32_t*>(dst_q + (row << 7))[lane] =
      pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
}

__device__ __forceinline__ void prologue_load_e4m3_f16s_w4(
    const uint8_t* __restrict__ src_q, const __half* __restrict__ src_s,
    int64_t row, int lane, float (&v)[4]) noexcept {
  const float sc = __half2float(__ldg(src_s + row));
  const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(src_q + (row << 7)) + lane);
  unpack_e4m3x4_f4(q4, v[0], v[1], v[2], v[3]);
  v[0] *= sc; v[1] *= sc; v[2] *= sc; v[3] *= sc;
}

__device__ __forceinline__ void prologue_load_e4m3_f32s_w4(
    const uint8_t* __restrict__ src_q, const float* __restrict__ src_s,
    int64_t row, int lane, float (&v)[4]) noexcept {
  const float sc = __ldg(src_s + row);
  const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(src_q + (row << 7)) + lane);
  unpack_e4m3x4_f4(q4, v[0], v[1], v[2], v[3]);
  v[0] *= sc; v[1] *= sc; v[2] *= sc; v[3] *= sc;
}

__device__ __forceinline__ void prologue_load_mxfp8_w4(
    const uint8_t* __restrict__ src_q, const uint32_t* __restrict__ src_s4,
    int64_t row, int lane, float (&v)[4]) noexcept {
  const uint32_t s4 = __ldg(src_s4 + row);
  const uint8_t eb = static_cast<uint8_t>((s4 >> ((lane >> 3) << 3)) & 0xffu);
  const float sc = ue8m0_to_f32(eb);
  const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(src_q + (row << 7)) + lane);
  unpack_e4m3x4_f4(q4, v[0], v[1], v[2], v[3]);
  v[0] *= sc; v[1] *= sc; v[2] *= sc; v[3] *= sc;
}

}  // namespace tc2::fp8_tape
