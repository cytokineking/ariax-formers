// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 7/17 Strictly Opt-In Blackwell sm_120a Hardware Block-Scaled MXFP8
// (kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0).
//
// W17-2 Stage-1 Blackwell sm_120a Upgrade:
//   - STRICT .f32 accumulation across the ENTIRE contracted dimension in ALL kernels
//     (ZERO f16_acc, ZERO outer-slab add_bf16x2_rn accumulation!).
//   - Lifted sequence-length cap: L <= 2048 with 64-bit int64_t tensor indexing.
//   - Immutable versioned pre-packed MXFP8 weight slabs (forward + backward orientations
//     + UE8M0 scales + metadata header) with batch init pre-pack kernels.
//   - Optional zero-overhead saturation/overflow/underflow/nan/scale-clamp counters.
//   - Modern RTX 5090 kernels:
//       * PT_MX fwd/bwd: direct float acc, BM128 & BM64 2-CTA/SM variants, in-reg LN bwd.
//       * TM_MX K1: persistent 68 KiB w1_q-resident 16-warp SMEM kernel, uint2 stores.
//       * TM_MX Ctr fwd: 2-stage cp.async BM128x128x64 (L>256) / BM64x64x64 (L<=256),
//                        L2 channel-grouped, coalesced uint4 tri_q epilogue.
//       * TM_MX K3: persistent wo3_q/wg3_q SMEM kernel, uint4 tri_q + trans4x4_b8.
//       * TM_MX B1: persistent 64 KiB 4-matrix SMEM kernel, xn_o kept in regs (no 2nd tri_q read!).
//       * TM_MX Cb bwd: FUSED in-SMEM transpose + UE8M0 re-quant — ZERO global transpose kernel,
//                       ZERO a_t_q/b_t_q/dt_t_q workspace!
//       * TM_MX B7: sPe[64,128] single-sync per blk, strict float acc_dxn[8][4], exact FP32 LN bwd.
//
// Strict opt-in policy: BC2_CUDA_FP8=1 (default 0); returns TC2_ERR_UNSUPPORTED_ARCH (2) otherwise.
// Compile-safe on sm_80/sm_86/sm_89/sm_90a (guarded by __CUDA_ARCH__ >= 1200).
// Zero cudaMalloc / cudaFree / ScratchPool; 100% CMDBUF=1 capture-safe.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace tc2_w7_mxfp8_sm120a {

using bf = __nv_bfloat16;

constexpr int kCz = 128;
constexpr int kH = 512;
constexpr int kMaskWords = kH / 32;  // 16 uint32 per pair row (64 B)
constexpr int kMaxL = 2048;
constexpr float kInvCz = 1.0f / 128.0f;
constexpr float kInv448 = 1.0f / 448.0f;

// ============================================================================
// Versioned Metadata & Saturation Telemetry Structs
// ============================================================================
constexpr uint64_t kMxFp8PackMagic = 0x5443324D58465038ULL;  // "TC2MXFP8"
constexpr uint32_t kMxFp8PackVersion = 2u;
constexpr uint32_t kMxFp8KindPT = 1u;
constexpr uint32_t kMxFp8KindTM = 2u;
constexpr uint32_t kMxFp8FlagF32Acc = 1u << 0;
constexpr uint32_t kMxFp8FlagUe8m0 = 1u << 1;
constexpr uint32_t kMxFp8FlagFwdAndBwd = 1u << 2;
constexpr uint32_t kMxFp8FlagImmutable = 1u << 3;

struct alignas(16) MxFp8PackMeta {
  uint64_t magic;
  uint32_t version;
  uint32_t arch_id;
  uint32_t kind;
  uint32_t flags;
  uint64_t total_bytes;
  uint64_t source_bytes;
  uint64_t pad[2];  // 64 B header
};
static_assert(sizeof(MxFp8PackMeta) == 64, "MxFp8PackMeta must be 64 bytes");

// Saturation / dynamic-range counters (all uint64_t; zeroed before audited run).
struct MxFp8SatStats {
  unsigned long long overflow_sat;    // |v * inv_s| > 448.0f
  unsigned long long underflow_zero;  // v != 0.0f quantized to E4M3 0
  unsigned long long nan_inf_guard;   // non-finite amax guarded
  unsigned long long scale_clamp;     // raw UE8M0 exp outside [1, 254]
};

// ============================================================================
// Packed MXFP8 Weight Layouts (256B-aligned, E4M3 data + 1-byte UE8M0 / 32 el)
// Kept ABI-compatible with W7 offsets (metadata placed in 256B tail block).
// ============================================================================
struct PtMxFp8PackedLayout {
  static constexpr uint64_t kOffW1T = 0ULL;                  // [512, 128] e4m3
  static constexpr uint64_t kOffW2T = 65536ULL;              // [128, 512] e4m3
  static constexpr uint64_t kOffW2  = 131072ULL;             // [512, 128] e4m3
  static constexpr uint64_t kOffW1  = 196608ULL;             // [128, 512] e4m3
  static constexpr uint64_t kOffSW1T = 262144ULL;            // [512, 4]   ue8m0 (2048 B)
  static constexpr uint64_t kOffSW2T = 264192ULL;            // [128, 16]  ue8m0 (2048 B)
  static constexpr uint64_t kOffSW2  = 266240ULL;            // [512, 4]   ue8m0 (2048 B)
  static constexpr uint64_t kOffSW1  = 268288ULL;            // [128, 16]  ue8m0 (2048 B)
  static constexpr uint64_t kOffLnS  = 270336ULL;            // [128] F32 (512 B)
  static constexpr uint64_t kOffLnB  = 270848ULL;            // [128] F32 (512 B)
  static constexpr uint64_t kOffB1   = 271360ULL;            // [512] F32 (2048 B)
  static constexpr uint64_t kOffB2   = 273408ULL;            // [128] F32 (512 B)
  static constexpr uint64_t kOffMeta = 273920ULL;            // MxFp8PackMeta (256 B aligned slot)
  static constexpr uint64_t kTotalBytes = 274176ULL;         // 267.75 KiB (self-contained!)
};

struct PtMxFp8Ptrs {
  const uint8_t* w1_t;
  const uint8_t* w2_t;
  const uint8_t* w2;
  const uint8_t* w1;
  const uint8_t* sw1_t;  // [512, 4]
  const uint8_t* sw2_t;  // [128, 16]
  const uint8_t* sw2;    // [512, 4]
  const uint8_t* sw1;    // [128, 16]
  const float* ln_s;
  const float* ln_b;
  const float* b1;
  const float* b2;
  const MxFp8PackMeta* meta;
};

__host__ inline PtMxFp8Ptrs unpack_pt_mxfp8(const void* base) {
  const uint8_t* p = static_cast<const uint8_t*>(base);
  using L = PtMxFp8PackedLayout;
  return {
      p + L::kOffW1T, p + L::kOffW2T, p + L::kOffW2, p + L::kOffW1,
      p + L::kOffSW1T, p + L::kOffSW2T, p + L::kOffSW2, p + L::kOffSW1,
      reinterpret_cast<const float*>(p + L::kOffLnS),
      reinterpret_cast<const float*>(p + L::kOffLnB),
      reinterpret_cast<const float*>(p + L::kOffB1),
      reinterpret_cast<const float*>(p + L::kOffB2),
      reinterpret_cast<const MxFp8PackMeta*>(p + L::kOffMeta)};
}

struct TmMxFp8PackedLayout {
  static constexpr uint64_t kOffW1Q     = 0ULL;              // [512, 128] e4m3
  static constexpr uint64_t kOffWdxTQ   = 65536ULL;          // [512, 128] e4m3 (4 x 128x128)
  static constexpr uint64_t kOffWo3Q    = 131072ULL;         // [128, 128] e4m3
  static constexpr uint64_t kOffWg3Q    = 147456ULL;         // [128, 128] e4m3
  static constexpr uint64_t kOffWoTQ    = 163840ULL;         // [128, 128] e4m3
  static constexpr uint64_t kOffWgRawTQ = 180224ULL;         // [128, 128] e4m3
  static constexpr uint64_t kOffSW1     = 196608ULL;         // [512, 4]   ue8m0 (2048 B)
  static constexpr uint64_t kOffSWdxT   = 198656ULL;         // [512, 4]   ue8m0 (2048 B)
  static constexpr uint64_t kOffSWo3    = 200704ULL;         // [128, 4]   ue8m0 (512 B)
  static constexpr uint64_t kOffSWg3    = 201216ULL;         // [128, 4]   ue8m0 (512 B)
  static constexpr uint64_t kOffSWoT    = 201728ULL;         // [128, 4]   ue8m0 (512 B)
  static constexpr uint64_t kOffSWgRawT = 202240ULL;         // [128, 4]   ue8m0 (512 B)
  static constexpr uint64_t kOffVb      = 202752ULL;         // [512] F32
  static constexpr uint64_t kOffEo      = kOffVb + 2048ULL;  // [128] F32
  static constexpr uint64_t kOffEg      = kOffEo + 512ULL;   // [128] F32
  static constexpr uint64_t kOffSpx     = kOffEg + 512ULL;   // [128] F32
  static constexpr uint64_t kOffEo2     = kOffSpx + 512ULL;  // [128] F32
  static constexpr uint64_t kOffGi      = kOffEo2 + 512ULL;  // [128] F32
  static constexpr uint64_t kOffGo      = kOffGi + 512ULL;   // [128] F32
  static constexpr uint64_t kOffMeta    = kOffGo + 512ULL;   // 207,872 B (256B aligned)
  static constexpr uint64_t kTotalBytes = kOffMeta + 256ULL; // 208,128 B
};

struct TmMxFp8Ptrs {
  const uint8_t* w1_q; const uint8_t* wdx_t_q; const uint8_t* wo3_q;
  const uint8_t* wg3_q; const uint8_t* wo_t_q; const uint8_t* wg_raw_t_q;
  const uint8_t* sw1; const uint8_t* swdx_t; const uint8_t* swo3;
  const uint8_t* swg3; const uint8_t* swo_t; const uint8_t* swg_raw_t;
  const float* vb; const float* eo; const float* eg;
  const float* spx; const float* eo2; const float* gi; const float* go;
  const MxFp8PackMeta* meta;
};

__host__ inline TmMxFp8Ptrs unpack_tm_mxfp8(const void* base) {
  const uint8_t* p = static_cast<const uint8_t*>(base);
  using L = TmMxFp8PackedLayout;
  return {
      p + L::kOffW1Q, p + L::kOffWdxTQ, p + L::kOffWo3Q,
      p + L::kOffWg3Q, p + L::kOffWoTQ, p + L::kOffWgRawTQ,
      p + L::kOffSW1, p + L::kOffSWdxT, p + L::kOffSWo3,
      p + L::kOffSWg3, p + L::kOffSWoT, p + L::kOffSWgRawT,
      reinterpret_cast<const float*>(p + L::kOffVb),
      reinterpret_cast<const float*>(p + L::kOffEo),
      reinterpret_cast<const float*>(p + L::kOffEg),
      reinterpret_cast<const float*>(p + L::kOffSpx),
      reinterpret_cast<const float*>(p + L::kOffEo2),
      reinterpret_cast<const float*>(p + L::kOffGi),
      reinterpret_cast<const float*>(p + L::kOffGo),
      reinterpret_cast<const MxFp8PackMeta*>(p + L::kOffMeta)};
}

struct FastDiv {
  uint32_t d, mult, shift;
  __host__ static FastDiv make(int L) noexcept {
    const uint32_t u = static_cast<uint32_t>(L);
    if (u <= 1u) return {1u, 0u, 0u};
    if ((u & (u - 1u)) == 0u) {
      uint32_t sh = 0u;
      while ((1u << sh) < u) ++sh;
      return {u, 0u, sh};
    }
    const uint64_t nc = (1ULL << 30) - 1ULL;
    for (uint64_t p = 32ULL; p < 64ULL; ++p) {
      const uint64_t rem = ((1ULL << p) - 1ULL) % u;
      const uint64_t err = u - 1ULL - rem;
      if ((1ULL << p) > nc * err) {
        const uint64_t m = ((1ULL << p) + err) / u;
        if (m < (1ULL << 32)) return {u, static_cast<uint32_t>(m), static_cast<uint32_t>(p - 32ULL)};
      }
    }
    return {u, 1u, 0u};
  }
  __device__ __forceinline__ uint32_t div_u(uint32_t ux, uint32_t& rem) const noexcept {
    uint32_t q;
    if (mult == 0u) { q = ux >> shift; rem = ux & (d - 1u); }
    else if (mult == 1u) { q = ux / d; rem = ux - q * d; }
    else { q = __umulhi(ux, mult) >> shift; rem = ux - q * d; }
    return q;
  }
};

// ============================================================================
// Device PTX Primitives (sm_120a Hardware Block-Scaled MXFP8, Strict .f32 Acc)
// ============================================================================
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ float tanh_approx(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float rcp_approx(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint32_t pack_e4m3x2(float a0, float a1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t h = 0u;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(h) : "f"(a0), "f"(a1));
  return static_cast<uint32_t>(h);
#else
  (void)a0; (void)a1; return 0u;
#endif
}
__device__ __forceinline__ uint32_t pack_e4m3x4(float a0, float a1, float a2, float a3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t r;
  asm("{\n.reg .b16 t0, t1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 t0, %2, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 t1, %4, %3;\n"
      "mov.b32 %0, {t0, t1};\n}\n"
      : "=r"(r) : "f"(a0), "f"(a1), "f"(a2), "f"(a3));
  return r;
#else
  (void)a0; (void)a1; (void)a2; (void)a3; return 0u;
#endif
}
__device__ __forceinline__ float2 unpack_e4m3x2_f2(uint16_t e2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t h2 = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(e2));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  (void)e2; return make_float2(0.f, 0.f);
#endif
}
__device__ __forceinline__ void unpack_e4m3x4_f4(uint32_t q4, float& f0, float& f1, float& f2, float& f3) {
  const float2 a = unpack_e4m3x2_f2(static_cast<uint16_t>(q4 & 0xffffu));
  const float2 b = unpack_e4m3x2_f2(static_cast<uint16_t>(q4 >> 16));
  f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}

// UE8M0 power-of-two block scale encoding (3 integer ops, ZERO division/rcp!):
// Picks exact S = 2^(exp-127) >= amax / 448.0f, returns ue8m0 byte & exact inv_s = 2^(127-exp).
template <bool TRACK_SAT = false>
__device__ __forceinline__ uint8_t amax_to_ue8m0(
    float amax, float& inv_s, MxFp8SatStats* stats = nullptr) {
  if (!isfinite(amax)) {
    if constexpr (TRACK_SAT) {
      if (stats) atomicAdd(&stats->nan_inf_guard, 1ULL);
    }
    inv_s = 0.0f;
    return 127u;
  }
  if (!(amax > 0.0f)) {
    inv_s = 0.0f;
    return 127u;
  }
  const float need = amax * kInv448;
  uint32_t raw_exp = (__float_as_uint(need) + 0x007FFFFFu) >> 23;
  if constexpr (TRACK_SAT) {
    if (stats && (raw_exp < 1u || raw_exp > 254u)) atomicAdd(&stats->scale_clamp, 1ULL);
  }
  uint32_t exp = max(1u, min(raw_exp, 254u));
  inv_s = __uint_as_float((254u - exp) << 23);
  return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ void track_sat_elem(float v, float inv_s, uint8_t q_byte, MxFp8SatStats* stats) {
  if (!stats || v == 0.0f) return;
  const float sv = fabsf(v * inv_s);
  if (sv > 448.0f) atomicAdd(&stats->overflow_sat, 1ULL);
  if ((q_byte & 0x7fu) == 0u) atomicAdd(&stats->underflow_zero, 1ULL);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
  if (e == 255u) return 0.0f;
  if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127
  return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Verified SM120 scale_vec::1X (bid=0, tid=0) mapping (RTX 5090 probe: active_A=16, active_B=8).
__device__ __forceinline__ uint32_t pack_sfa_1x(uint8_t lo, uint8_t hi, int t) {
  const uint8_t b0 = (t & 1) ? hi : lo;
  return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(hi) << 8);
}
__device__ __forceinline__ uint32_t pack_sfb_1x(uint8_t c, int t) {
  (void)t;
  return static_cast<uint32_t>(c) | (static_cast<uint32_t>(c) << 8);
}
__device__ __forceinline__ uint32_t pack_sfb_u32_byte(uint32_t row4, int byte_idx) {
  return __byte_perm(row4, row4, static_cast<uint32_t>(byte_idx) * 0x1111u);
}
__device__ __forceinline__ uint32_t pack_sfa_u32_byte(uint32_t lo4, uint32_t hi4, int byte_idx, int t) {
  const uint32_t src = (t & 1) ? hi4 : lo4;
  const uint32_t b0 = __byte_perm(src, 0u, static_cast<uint32_t>(byte_idx));
  const uint32_t b1 = __byte_perm(hi4, 0u, static_cast<uint32_t>(byte_idx));
  return (b0 & 0xffu) | ((b1 & 0xffu) << 8);
}
__device__ __forceinline__ uint32_t ld_u32_unaligned(const uint8_t* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return *reinterpret_cast<const uint32_t*>(p);
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
__device__ __forceinline__ uint32_t ld_u32_tail(const uint8_t* p, int n) {
  uint32_t r = 0u;
  if (n >= 1) r |= static_cast<uint32_t>(p[0]);
  if (n >= 2) r |= static_cast<uint32_t>(p[1]) << 8;
  if (n >= 3) r |= static_cast<uint32_t>(p[2]) << 16;
  return r;
}
__device__ __forceinline__ void st_u32_tail(uint8_t* p, uint32_t v, int n) {
  if (n >= 1) p[0] = static_cast<uint8_t>(v & 0xffu);
  if (n >= 2) p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
  if (n >= 3) p[2] = static_cast<uint8_t>((v >> 16) & 0xffu);
}
__device__ __forceinline__ uint4 ld_u4_safe(const uint8_t* p, int valid_bytes) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  if (valid_bytes >= 16) {
    if ((addr & 15u) == 0u) return *reinterpret_cast<const uint4*>(p);
    if ((addr & 7u) == 0u) {
      const uint2 lo = *reinterpret_cast<const uint2*>(p);
      const uint2 hi = *reinterpret_cast<const uint2*>(p + 8);
      return make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
    if ((addr & 3u) == 0u) {
      const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
      return make_uint4(p32[0], p32[1], p32[2], p32[3]);
    }
  }
  uint32_t x = 0u, y = 0u, z = 0u, w = 0u;
  if (valid_bytes > 0) {
    if ((addr & 3u) == 0u) {
      x = (valid_bytes >= 4)  ? *reinterpret_cast<const uint32_t*>(p)      : ld_u32_tail(p, valid_bytes);
      if (valid_bytes > 4)  y = (valid_bytes >= 8)  ? *reinterpret_cast<const uint32_t*>(p + 4)  : ld_u32_tail(p + 4, valid_bytes - 4);
      if (valid_bytes > 8)  z = (valid_bytes >= 12) ? *reinterpret_cast<const uint32_t*>(p + 8)  : ld_u32_tail(p + 8, valid_bytes - 8);
      if (valid_bytes > 12) w = (valid_bytes >= 16) ? *reinterpret_cast<const uint32_t*>(p + 12) : ld_u32_tail(p + 12, valid_bytes - 12);
    } else {
      x = ld_u32_tail(p, valid_bytes);
      if (valid_bytes >= 4) x |= static_cast<uint32_t>(p[3]) << 24;
      if (valid_bytes > 4) { y = ld_u32_tail(p + 4, valid_bytes - 4); if (valid_bytes >= 8) y |= static_cast<uint32_t>(p[7]) << 24; }
      if (valid_bytes > 8) { z = ld_u32_tail(p + 8, valid_bytes - 8); if (valid_bytes >= 12) z |= static_cast<uint32_t>(p[11]) << 24; }
      if (valid_bytes > 12) { w = ld_u32_tail(p + 12, valid_bytes - 12); if (valid_bytes >= 16) w |= static_cast<uint32_t>(p[15]) << 24; }
    }
  }
  return make_uint4(x, y, z, w);
}
__device__ __forceinline__ void st_u4_safe(uint8_t* p, const uint4& v, int valid_bytes) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  if (valid_bytes >= 16) {
    if ((addr & 15u) == 0u) {
      *reinterpret_cast<uint4*>(p) = v;
      return;
    }
    if ((addr & 7u) == 0u) {
      *reinterpret_cast<uint2*>(p) = make_uint2(v.x, v.y);
      *reinterpret_cast<uint2*>(p + 8) = make_uint2(v.z, v.w);
      return;
    }
    if ((addr & 3u) == 0u) {
      uint32_t* p32 = reinterpret_cast<uint32_t*>(p);
      p32[0] = v.x; p32[1] = v.y; p32[2] = v.z; p32[3] = v.w;
      return;
    }
  }
  if (valid_bytes <= 0) return;
  if ((addr & 3u) == 0u) {
    if (valid_bytes >= 4) *reinterpret_cast<uint32_t*>(p) = v.x; else { st_u32_tail(p, v.x, valid_bytes); return; }
    if (valid_bytes > 4)  { if (valid_bytes >= 8)  *reinterpret_cast<uint32_t*>(p + 4)  = v.y; else { st_u32_tail(p + 4, v.y, valid_bytes - 4); return; } }
    if (valid_bytes > 8)  { if (valid_bytes >= 12) *reinterpret_cast<uint32_t*>(p + 8)  = v.z; else { st_u32_tail(p + 8, v.z, valid_bytes - 8); return; } }
    if (valid_bytes > 12) { if (valid_bytes >= 16) *reinterpret_cast<uint32_t*>(p + 12) = v.w; else { st_u32_tail(p + 12, v.w, valid_bytes - 12); return; } }
    return;
  }
  st_u32_tail(p, v.x, valid_bytes);
  if (valid_bytes >= 4) p[3] = static_cast<uint8_t>(v.x >> 24);
  if (valid_bytes > 4)  { st_u32_tail(p + 4, v.y, valid_bytes - 4); if (valid_bytes >= 8) p[7] = static_cast<uint8_t>(v.y >> 24); }
  if (valid_bytes > 8)  { st_u32_tail(p + 8, v.z, valid_bytes - 8); if (valid_bytes >= 12) p[11] = static_cast<uint8_t>(v.z >> 24); }
  if (valid_bytes > 12) { st_u32_tail(p + 12, v.w, valid_bytes - 12); if (valid_bytes >= 16) p[15] = static_cast<uint8_t>(v.w >> 24); }
}

__device__ __forceinline__ void mma16832_mxfp8_ue8m0(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb, uint16_t bid_a = 0, uint16_t tid_a = 0,
    uint16_t bid_b = 0, uint16_t tid_b = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
      "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "r"(sfa), "h"(bid_a), "h"(tid_a),
        "r"(sfb), "h"(bid_b), "h"(tid_b));
#else
  (void)d; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
  (void)bid_a; (void)tid_a; (void)bid_b; (void)tid_b;
#endif
}

__device__ __forceinline__ void mma16832_e4m3_f32_cmp(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}
__device__ __forceinline__ void mma16816_bf16_f32_cmp(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void cp_async_16b(uint32_t dst_smem, const void* src_gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_smem), "l"(src_gmem) : "memory");
}
__device__ __forceinline__ void cp_async_16b_p(uint32_t dst_smem, const void* src_gmem, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst_smem), "l"(src_gmem), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
template <int ROW_CHUNKS>
__device__ __forceinline__ int swz_chunk(int row, int col_chunk) {
  constexpr int kMask = (ROW_CHUNKS >= 8) ? 7 : (ROW_CHUNKS - 1);
  return row * ROW_CHUNKS + (col_chunk ^ (row & kMask));
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  #pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ void st_e4m3x2_safe(uint8_t* dst, int64_t off, uint16_t v) {
  uint8_t* p = dst + off;
  if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) *reinterpret_cast<uint16_t*>(p) = v;
  else { p[0] = static_cast<uint8_t>(v & 0xffu); p[1] = static_cast<uint8_t>(v >> 8); }
}
__device__ __forceinline__ bool is_pair_row_live_dyn(
    int64_t r, int64_t T, int L, const uint8_t* __restrict__ seq_mask_u8) {
  if (r < 0 || r >= T) return false;
  if (seq_mask_u8 == nullptr) return true;
  uint32_t ru = static_cast<uint32_t>(r), Lu = static_cast<uint32_t>(L);
  uint32_t i = ru / Lu, j = ru - i * Lu;
  return (seq_mask_u8[i] != 0) && (seq_mask_u8[j] != 0);
}
__device__ __forceinline__ void trans4x4_b8(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3) {
  uint32_t a0 = __byte_perm(r0, r1, 0x5140u), a1 = __byte_perm(r0, r1, 0x7362u);
  uint32_t b0 = __byte_perm(r2, r3, 0x5140u), b1 = __byte_perm(r2, r3, 0x7362u);
  c0 = __byte_perm(a0, b0, 0x5410u); c1 = __byte_perm(a0, b0, 0x7632u);
  c2 = __byte_perm(a1, b1, 0x5410u); c3 = __byte_perm(a1, b1, 0x7632u);
}

// Direct FP32 m16n8k32 C-layout [16, 32] -> A-operand MXFP8 [4] (zero BF16 round-trip!).
__device__ __forceinline__ void repack_c32_f32_to_a_mxfp8(
    const float (&h)[4][4], float inv_lo, float inv_hi, int lane, uint32_t (&out_a)[4]) {
  const int t = lane & 3, base_l = lane & ~3;
  const bool hi_t = (t >= 2);
  const int s0 = base_l + (t & 1) * 2, s1 = s0 + 1;
  {
    const uint32_t p = (pack_e4m3x2(h[0][0] * inv_lo, h[0][1] * inv_lo) & 0xffffu) |
                       (pack_e4m3x2(h[1][0] * inv_lo, h[1][1] * inv_lo) << 16);
    const uint32_t a = __shfl_sync(0xffffffffu, p, s0), b = __shfl_sync(0xffffffffu, p, s1);
    out_a[0] = hi_t ? ((a >> 16) | (b & 0xffff0000u)) : ((a & 0xffffu) | (b << 16));
  }
  {
    const uint32_t p = (pack_e4m3x2(h[0][2] * inv_hi, h[0][3] * inv_hi) & 0xffffu) |
                       (pack_e4m3x2(h[1][2] * inv_hi, h[1][3] * inv_hi) << 16);
    const uint32_t a = __shfl_sync(0xffffffffu, p, s0), b = __shfl_sync(0xffffffffu, p, s1);
    out_a[1] = hi_t ? ((a >> 16) | (b & 0xffff0000u)) : ((a & 0xffffu) | (b << 16));
  }
  {
    const uint32_t p = (pack_e4m3x2(h[2][0] * inv_lo, h[2][1] * inv_lo) & 0xffffu) |
                       (pack_e4m3x2(h[3][0] * inv_lo, h[3][1] * inv_lo) << 16);
    const uint32_t a = __shfl_sync(0xffffffffu, p, s0), b = __shfl_sync(0xffffffffu, p, s1);
    out_a[2] = hi_t ? ((a >> 16) | (b & 0xffff0000u)) : ((a & 0xffffu) | (b << 16));
  }
  {
    const uint32_t p = (pack_e4m3x2(h[2][2] * inv_hi, h[2][3] * inv_hi) & 0xffffu) |
                       (pack_e4m3x2(h[3][2] * inv_hi, h[3][3] * inv_hi) << 16);
    const uint32_t a = __shfl_sync(0xffffffffu, p, s0), b = __shfl_sync(0xffffffffu, p, s1);
    out_a[3] = hi_t ? ((a >> 16) | (b & 0xffff0000u)) : ((a & 0xffffu) | (b << 16));
  }
}

// Coalesced in-SMEM transpose + UE8M0 re-quant for [32 rows, BN cols] tile -> [BN, 32] swz_chunk<2>.
// Input sRaw[32, BN] MUST be stored in swz_chunk<BN/16> layout so 8 j_seg threads are bank-conflict-free!
template <int BN, bool TRACK_SAT = false>
__device__ __forceinline__ void transpose_requant_32xBN_in_smem(
    const uint8_t* sRaw, const uint8_t* sSraw, uint8_t* sDst, uint8_t* sSt,
    int tid, MxFp8SatStats* stats = nullptr) {
  constexpr int kRC = BN / 16;
  constexpr int kSrow = BN / 32;
  constexpr int kThreads = (BN / 4) * 8;  // 256 for BN=128, 128 for BN=64
  if (tid < kThreads) {
    const int col_g = tid >> 3;          // 0..(BN/4 - 1), owns 4 cols
    const int j_seg = tid & 7;           // 0..7, owns 4 rows
    const int kc = col_g * 4;
    const int jr = j_seg * 4;
    const int c16 = kc >> 4, off16 = kc & 12;
    const uint32_t r0 = *reinterpret_cast<const uint32_t*>(sRaw + swz_chunk<kRC>(jr + 0, c16) * 16 + off16);
    const uint32_t r1 = *reinterpret_cast<const uint32_t*>(sRaw + swz_chunk<kRC>(jr + 1, c16) * 16 + off16);
    const uint32_t r2 = *reinterpret_cast<const uint32_t*>(sRaw + swz_chunk<kRC>(jr + 2, c16) * 16 + off16);
    const uint32_t r3 = *reinterpret_cast<const uint32_t*>(sRaw + swz_chunk<kRC>(jr + 3, c16) * 16 + off16);
    uint32_t c[4];
    trans4x4_b8(r0, r1, r2, r3, c[0], c[1], c[2], c[3]);
    const int kblk = kc >> 5;
    const float sc0 = ue8m0_to_f32(sSraw[(jr + 0) * kSrow + kblk]);
    const float sc1 = ue8m0_to_f32(sSraw[(jr + 1) * kSrow + kblk]);
    const float sc2 = ue8m0_to_f32(sSraw[(jr + 2) * kSrow + kblk]);
    const float sc3 = ue8m0_to_f32(sSraw[(jr + 3) * kSrow + kblk]);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
      float f0, f1, f2, f3;
      unpack_e4m3x4_f4(c[m], f0, f1, f2, f3);
      f0 *= sc0; f1 *= sc1; f2 *= sc2; f3 *= sc3;
      float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      float inv = 0.0f;
      const uint8_t sc_out = amax_to_ue8m0<TRACK_SAT>(am, inv, stats);
      if (j_seg == 0) sSt[kc + m] = sc_out;
      const uint32_t q4 = pack_e4m3x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
      if constexpr (TRACK_SAT) {
        if (stats) {
          track_sat_elem(f0, inv, static_cast<uint8_t>(q4 & 0xffu), stats);
          track_sat_elem(f1, inv, static_cast<uint8_t>((q4 >> 8) & 0xffu), stats);
          track_sat_elem(f2, inv, static_cast<uint8_t>((q4 >> 16) & 0xffu), stats);
          track_sat_elem(f3, inv, static_cast<uint8_t>((q4 >> 24) & 0xffu), stats);
        }
      }
      *reinterpret_cast<uint32_t*>(sDst + swz_chunk<2>(kc + m, j_seg >> 2) * 16 + (j_seg & 3) * 4) = q4;
    }
  }
}

// ============================================================================
// 0. Hardware Silicon Probe: Exact (lane, byte) -> (row/col) SF Map + TFLOPS
//    (f16_acc peak benchmark disabled by default — strict .f32 law!)
// ============================================================================
__global__ void __launch_bounds__(32) mxfp8_sf_map_probe_kernel(
    uint32_t* __restrict__ map_a, uint32_t* __restrict__ map_b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  const int lane = threadIdx.x;
  const int g = lane >> 2, t = lane & 3;
  const uint32_t a[4] = {0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u};
  const uint32_t b0 = 0x38383838u, b1 = 0x38383838u;
  const uint32_t one4 = 0x7F7F7F7Fu;
  for (int probe_l = 0; probe_l < 32; ++probe_l) {
    for (int probe_b = 0; probe_b < 4; ++probe_b) {
      uint32_t sfa = one4;
      if (lane == probe_l) {
        sfa &= ~(0xFFu << (probe_b * 8));
        sfa |= (128u << (probe_b * 8));
      }
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      mma16832_mxfp8_ue8m0(d, a, b0, b1, sfa, one4, 0, 0, 0, 0);
      uint32_t mask = 0u;
      if (d[0] > 48.0f) mask |= (1u << g);
      if (d[2] > 48.0f) mask |= (1u << (g + 8));
      mask = __reduce_or_sync(0xffffffffu, mask);
      if (lane == 0) map_a[probe_l * 4 + probe_b] = mask;
    }
  }
  for (int probe_l = 0; probe_l < 32; ++probe_l) {
    for (int probe_b = 0; probe_b < 4; ++probe_b) {
      uint32_t sfb = one4;
      if (lane == probe_l) {
        sfb &= ~(0xFFu << (probe_b * 8));
        sfb |= (128u << (probe_b * 8));
      }
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      mma16832_mxfp8_ue8m0(d, a, b0, b1, one4, sfb, 0, 0, 0, 0);
      uint32_t mask = 0u;
      if (d[0] > 48.0f) mask |= (1u << (2 * t));
      if (d[1] > 48.0f) mask |= (1u << (2 * t + 1));
      mask = __reduce_or_sync(0xffffffffu, mask);
      if (lane == 0) map_b[probe_l * 4 + probe_b] = mask;
    }
  }
#else
  (void)map_a; (void)map_b;
#endif
}

template <int MODE>
__global__ void __launch_bounds__(256) mxfp8_peak_bench_kernel(float* __restrict__ sink, int iters) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  const uint32_t a[4] = {0x38393a3bu ^ threadIdx.x, 0x3b3a3938u, 0x38383939u, 0x3a3a3b3bu};
  const uint32_t b0 = 0x38393a3bu, b1 = 0x39383b3au;
  const uint32_t sfa = 0x7F7F7F7Fu, sfb = 0x7F7F7F7Fu;
  float d0[4] = {}, d1[4] = {}, d2[4] = {}, d3[4] = {};
  if constexpr (MODE == 0) {
    for (int i = 0; i < iters; ++i) {
      mma16832_mxfp8_ue8m0(d0, a, b0, b1, sfa, sfb);
      mma16832_mxfp8_ue8m0(d1, a, b0, b1, sfa, sfb);
      mma16832_mxfp8_ue8m0(d2, a, b0, b1, sfa, sfb);
      mma16832_mxfp8_ue8m0(d3, a, b0, b1, sfa, sfb);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) sink[0] = d0[0] + d1[0] + d2[0] + d3[0];
  } else if constexpr (MODE == 2) {
    for (int i = 0; i < iters; ++i) {
      mma16832_e4m3_f32_cmp(d0, a, b0, b1);
      mma16832_e4m3_f32_cmp(d1, a, b0, b1);
      mma16832_e4m3_f32_cmp(d2, a, b0, b1);
      mma16832_e4m3_f32_cmp(d3, a, b0, b1);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) sink[2] = d0[0] + d1[0] + d2[0] + d3[0];
  } else if constexpr (MODE == 3) {
    for (int i = 0; i < iters; ++i) {
      mma16816_bf16_f32_cmp(d0, a, b0, b1);
      mma16816_bf16_f32_cmp(d1, a, b0, b1);
      mma16816_bf16_f32_cmp(d2, a, b0, b1);
      mma16816_bf16_f32_cmp(d3, a, b0, b1);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) sink[3] = d0[0] + d1[0] + d2[0] + d3[0];
  }
#else
  (void)sink; (void)iters;
#endif
}

// ============================================================================
// 1. Pre-Pack PairTransition Weights (fwd + bwd + LN + bias + version meta)
// ============================================================================
__global__ void __launch_bounds__(256) pt_mxfp8_quant_weights_kernel(
    const bf* __restrict__ w1_bf16, const bf* __restrict__ w2_bf16,
    const float* __restrict__ ln_s_in, const float* __restrict__ ln_b_in,
    const float* __restrict__ b1_in, const float* __restrict__ b2_in,
    uint8_t* __restrict__ w1_t_q, uint8_t* __restrict__ w2_t_q,
    uint8_t* __restrict__ w2_q, uint8_t* __restrict__ w1_q,
    uint8_t* __restrict__ sw1_t, uint8_t* __restrict__ sw2_t,
    uint8_t* __restrict__ sw2, uint8_t* __restrict__ sw1,
    float* __restrict__ ln_s_out, float* __restrict__ ln_b_out,
    float* __restrict__ b1_out, float* __restrict__ b2_out,
    MxFp8PackMeta* __restrict__ meta_out, uint64_t src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, mode = blockIdx.x;
  if (mode == 0) {
    for (int r = warp; r < kCz; r += 8) {
      const bf* row = w1_bf16 + r * kH;
      for (int blk = 0; blk < kH / 32; ++blk) {
        const float v = __bfloat162float(row[blk * 32 + lane]);
        const float am = warp_max(fabsf(v));
        float inv = 0.f;
        const uint8_t sc = amax_to_ue8m0(am, inv);
        if (lane == 0) sw1[r * (kH / 32) + blk] = sc;
        w1_q[r * kH + blk * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(v * inv, 0.f) & 0xffu);
      }
    }
  } else if (mode == 1) {
    for (int r = warp; r < kH; r += 8) {
      const bf* row = w2_bf16 + r * kCz;
      for (int blk = 0; blk < kCz / 32; ++blk) {
        const float v = __bfloat162float(row[blk * 32 + lane]);
        const float am = warp_max(fabsf(v));
        float inv = 0.f;
        const uint8_t sc = amax_to_ue8m0(am, inv);
        if (lane == 0) sw2[r * (kCz / 32) + blk] = sc;
        w2_q[r * kCz + blk * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(v * inv, 0.f) & 0xffu);
      }
    }
  } else if (mode == 2) {
    for (int n = warp; n < kH; n += 8) {
      for (int blk = 0; blk < kCz / 32; ++blk) {
        const float v = __bfloat162float(w1_bf16[(blk * 32 + lane) * kH + n]);
        const float am = warp_max(fabsf(v));
        float inv = 0.f;
        const uint8_t sc = amax_to_ue8m0(am, inv);
        if (lane == 0) sw1_t[n * (kCz / 32) + blk] = sc;
        w1_t_q[n * kCz + blk * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(v * inv, 0.f) & 0xffu);
      }
    }
  } else if (mode == 3) {
    for (int n = warp; n < kCz; n += 8) {
      for (int blk = 0; blk < kH / 32; ++blk) {
        const float v = __bfloat162float(w2_bf16[(blk * 32 + lane) * kCz + n]);
        const float am = warp_max(fabsf(v));
        float inv = 0.f;
        const uint8_t sc = amax_to_ue8m0(am, inv);
        if (lane == 0) sw2_t[n * (kH / 32) + blk] = sc;
        w2_t_q[n * kH + blk * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(v * inv, 0.f) & 0xffu);
      }
    }
    for (int i = tid; i < kH; i += 256) b1_out[i] = b1_in[i];
    if (tid < kCz) {
      ln_s_out[tid] = ln_s_in[tid];
      ln_b_out[tid] = ln_b_in[tid];
      b2_out[tid] = b2_in[tid];
    }
    if (tid == 0 && meta_out) {
      meta_out->magic = kMxFp8PackMagic;
      meta_out->version = kMxFp8PackVersion;
      meta_out->arch_id = 120u;
      meta_out->kind = kMxFp8KindPT;
      meta_out->flags = kMxFp8FlagF32Acc | kMxFp8FlagUe8m0 | kMxFp8FlagFwdAndBwd | kMxFp8FlagImmutable;
      meta_out->total_bytes = PtMxFp8PackedLayout::kTotalBytes;
      meta_out->source_bytes = src_bytes;
      meta_out->pad[0] = 0ULL; meta_out->pad[1] = 0ULL;
    }
  }
#else
  (void)w1_bf16;(void)w2_bf16;(void)ln_s_in;(void)ln_b_in;(void)b1_in;(void)b2_in;
  (void)w1_t_q;(void)w2_t_q;(void)w2_q;(void)w1_q;(void)sw1_t;(void)sw2_t;(void)sw2;(void)sw1;
  (void)ln_s_out;(void)ln_b_out;(void)b1_out;(void)b2_out;(void)meta_out;(void)src_bytes;
#endif
}

// ============================================================================
// 2A. PairTransition Forward MXFP8 — BM=64, 256 thr (8 warps = 4 row x 2 n-halves)
//     Strict .f32 acc_y[8][4] (32 regs!), 2 CTAs/SM, SMEM = 47.25 KiB <= 48 KiB,
//     ALL scales & biases cached in SMEM, ZERO __ldg inside inner loop, 0 B spills!
// ============================================================================
static constexpr size_t kSmemPt64 = 40960u + 256u + 4096u + 2048u + 512u;  // 47,872 B <= 48 KiB

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool TRACK_SAT = false>
__global__ void __launch_bounds__(256, 2) pt_mxfp8_fwd_bm64_kernel(
    const bf* __restrict__ z_in, bf* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32, float* __restrict__ tape_ln_stats_out,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale, const float* __restrict__ ln_offset,
    const uint8_t* __restrict__ w1_t_q, const uint8_t* __restrict__ sw1_t,
    const float* __restrict__ b1,
    const uint8_t* __restrict__ w2_t_q, const uint8_t* __restrict__ sw2_t,
    const float* __restrict__ b2,
    int64_t T, int L, float eps, MxFp8SatStats* __restrict__ sat_stats = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  constexpr int BM = 64, BH = 64, kCk = 8, kCh = 4, kHSteps = kH / BH;
  constexpr int kW1U4 = BH * kCk, kW2U4 = kCz * kCh;  // 512 uint4 (8 KiB) each
  extern __shared__ uint4 smem_raw[];
  uint4* sX   = smem_raw;                       // 8 KiB
  uint4* sW1  = sX + BM * kCk;                  // 16 KiB (2 x 8 KiB)
  uint4* sW2  = sW1 + 2 * kW1U4;                // 16 KiB (2 x 8 KiB)
  uint8_t* sSx = reinterpret_cast<uint8_t*>(sW2 + 2 * kW2U4);   // 256 B
  uint32_t* sSw1 = reinterpret_cast<uint32_t*>(sSx + 256);      // 2048 B ([512] uint32)
  uint16_t* sSw2 = reinterpret_cast<uint16_t*>(sSw1 + 512);     // 2048 B ([128*8] uint16)
  float* sB1 = reinterpret_cast<float*>(sSw2 + 1024);           // 2048 B ([512] f32)
  float* sB2 = sB1 + 512;                                       // 512 B ([128] f32)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int m_warp = warp & 3;   // 0..3 -> 64 rows (16 rows/warp)
  const int n_half = warp >> 2;  // 0..1 -> 64 cols each (32 float regs acc_y[8][4]!)
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t rl_g = row_base + m_warp * 16 + g, rh_g = rl_g + 8;
  const bool valid_lo = is_pair_row_live_dyn(rl_g, T, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_live_dyn(rh_g, T, L, seq_mask_u8);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_t_q);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2_t_q);
  #pragma unroll
  for (int idx = tid; idx < kW1U4; idx += 256) {
    cp_async_16b(smem_u32(&sW1[swz_chunk<kCk>(idx >> 3, idx & 7)]), w1_g4 + idx);
    cp_async_16b(smem_u32(&sW2[swz_chunk<kCh>(idx >> 2, idx & 3)]), w2_g4 + (idx >> 2) * (kH / 16) + (idx & 3));
  }
  cp_async_commit();
  #pragma unroll
  for (int idx = tid; idx < 512; idx += 256) {
    sSw1[idx] = __ldg(reinterpret_cast<const uint32_t*>(sw1_t) + idx);
    sB1[idx] = __ldg(b1 + idx);
  }
  #pragma unroll
  for (int idx = tid; idx < 1024; idx += 256)
    sSw2[idx] = __ldg(reinterpret_cast<const uint16_t*>(sw2_t) + idx);
  if (tid < 128) sB2[tid] = __ldg(b2 + tid);

  // LayerNorm + UE8M0 quant -> sX + sSx (all 8 warps cooperate: 1 warp = 8 rows, 4 lanes? No, 1 warp = 8 rows via 2 halves? 4 row-warps x 2 halves = 8 rows/warp!)
  const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
  const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
  {
    const int rloc = m_warp * 16 + g + n_half * 8;
    const int64_t rabs = row_base + rloc;
    const bool valid = n_half ? valid_hi : valid_lo;
    float xv[32], sum_v = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vv = valid ? __ldg(reinterpret_cast<const uint4*>(z_in + rabs * kCz) + c8) : make_uint4(0u,0u,0u,0u);
      const uint32_t pv[4] = {vv.x, vv.y, vv.z, vv.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        xv[u*8+p*2+0] = bf16_lo(pv[p]); xv[u*8+p*2+1] = bf16_hi(pv[p]);
        sum_v += xv[u*8+p*2+0] + xv[u*8+p*2+1];
      }
    }
    const float raw_mu = quad_sum(sum_v) * kInvCz;
    const float mu = valid ? raw_mu : 0.f;
    float v2 = 0.f;
    #pragma unroll
    for (int e = 0; e < 32; ++e) { float d = xv[e] - mu; v2 = fmaf(d, d, v2); }
    const float raw_v2 = quad_sum(v2) * kInvCz;
    const float rs = valid ? rsqrtf(raw_v2 + eps) : 0.f;
    if constexpr (WRITE_STATS) {
      if (t == 0 && tape_ln_stats_out != nullptr && rabs < T)
        *reinterpret_cast<float2*>(tape_ln_stats_out + rabs * 2) = valid ? make_float2(mu, rs) : make_float2(0.f, 0.f);
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      const float4 s0 = __ldg(sc4 + c8 * 2), s1 = __ldg(sc4 + c8 * 2 + 1);
      const float4 o0 = __ldg(of4 + c8 * 2), o1 = __ldg(of4 + c8 * 2 + 1);
      const float sv[8] = {s0.x,s0.y,s0.z,s0.w,s1.x,s1.y,s1.z,s1.w};
      const float ov[8] = {o0.x,o0.y,o0.z,o0.w,o1.x,o1.y,o1.z,o1.w};
      float am = 0.f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float y = valid ? ((xv[u*8+e] - mu) * rs * sv[e] + ov[e]) : 0.f;
        xv[u*8+e] = y;
        am = fmaxf(am, fabsf(y));
      }
      am = quad_max(am);
      float inv = 0.f;
      const uint8_t sc = amax_to_ue8m0<TRACK_SAT>(am, inv, sat_stats);
      if (t == 0) sSx[rloc * 4 + u] = sc;
      const uint32_t q0 = pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv);
      const uint32_t q1 = pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv);
      reinterpret_cast<uint2*>(&sX[swz_chunk<kCk>(rloc, c8 >> 1)])[c8 & 1] = make_uint2(q0, q1);
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;

  // STRICT .f32 accumulator across the ENTIRE K=512 contracted dimension (32 regs!).
  float acc_y[8][4] = {};

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH, st = hs & 1;
    if (hs + 1 < kHSteps) {
      uint4* sW1_nxt = sW1 + (st ^ 1) * kW1U4;
      uint4* sW2_nxt = sW2 + (st ^ 1) * kW2U4;
      const int nh0 = (hs + 1) * BH, nk16 = nh0 >> 4;
      #pragma unroll
      for (int idx = tid; idx < kW1U4; idx += 256) {
        cp_async_16b(smem_u32(&sW1_nxt[swz_chunk<kCk>(idx >> 3, idx & 7)]), w1_g4 + (nh0 + (idx >> 3)) * kCk + (idx & 7));
        cp_async_16b(smem_u32(&sW2_nxt[swz_chunk<kCh>(idx >> 2, idx & 3)]), w2_g4 + (idx >> 2) * (kH / 16) + nk16 + (idx & 3));
      }
      cp_async_commit();
    }
    const uint32_t sx_lo4 = *reinterpret_cast<const uint32_t*>(sSx + (m_warp * 16 + g) * 4);
    const uint32_t sx_hi4 = *reinterpret_cast<const uint32_t*>(sSx + (m_warp * 16 + g + 8) * 4);
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      float h_f[4][4];
      float am_lo = 0.f, am_hi = 0.f;
      uint32_t m_l = 0u, m_h = 0u;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int np = hb * 2 + u;
        const uint32_t sw1_r0 = sSw1[h0 + np * 16 + 0 + g];
        const uint32_t sw1_r1 = sSw1[h0 + np * 16 + 8 + g];
        float ah0[4] = {}, ah1[4] = {};
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4], bf[4];
          ldmatrix_x4(af, smem_u32(&sX[swz_chunk<kCk>(m_warp * 16 + lm_r, k32 * 2 + lm_c)]));
          ldmatrix_x4(bf, smem_u32(&sW1[st * kW1U4 + swz_chunk<kCk>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
          const uint32_t sfa = pack_sfa_u32_byte(sx_lo4, sx_hi4, k32, t);
          mma16832_mxfp8_ue8m0(ah0, af, bf[0], bf[1], sfa, pack_sfb_u32_byte(sw1_r0, k32));
          mma16832_mxfp8_ue8m0(ah1, af, bf[2], bf[3], sfa, pack_sfb_u32_byte(sw1_r1, k32));
        }
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int jl = u * 2 + sub, c0 = h0 + np * 16 + sub * 8 + 2 * t;
          const float2 bv = *reinterpret_cast<const float2*>(sB1 + c0);
          const float l0 = (sub ? ah1[0] : ah0[0]) + bv.x, l1 = (sub ? ah1[1] : ah0[1]) + bv.y;
          const float h0v = (sub ? ah1[2] : ah0[2]) + bv.x, h1v = (sub ? ah1[3] : ah0[3]) + bv.y;
          h_f[jl][0] = fmaxf(l0, 0.f); h_f[jl][1] = fmaxf(l1, 0.f);
          h_f[jl][2] = fmaxf(h0v, 0.f); h_f[jl][3] = fmaxf(h1v, 0.f);
          am_lo = fmaxf(am_lo, fmaxf(h_f[jl][0], h_f[jl][1]));
          am_hi = fmaxf(am_hi, fmaxf(h_f[jl][2], h_f[jl][3]));
          if constexpr (SAVE_MASK) {
            if (n_half == 0) {
              const int bb = jl * 8 + 2 * t;
              m_l |= ((l0 > 0.f) ? (1u << bb) : 0u) | ((l1 > 0.f) ? (1u << (bb + 1)) : 0u);
              m_h |= ((h0v > 0.f) ? (1u << bb) : 0u) | ((h1v > 0.f) ? (1u << (bb + 1)) : 0u);
            }
          }
        }
      }
      if constexpr (SAVE_MASK) {
        if (n_half == 0) {
          m_l |= __shfl_xor_sync(0xffffffffu, m_l, 1); m_l |= __shfl_xor_sync(0xffffffffu, m_l, 2);
          m_h |= __shfl_xor_sync(0xffffffffu, m_h, 1); m_h |= __shfl_xor_sync(0xffffffffu, m_h, 2);
          if (t == 0) {
            const int wg_ = (h0 >> 5) + hb;
            if (rl_g < T) relu_mask_u32[rl_g * kMaskWords + wg_] = valid_lo ? m_l : 0u;
            if (rh_g < T) relu_mask_u32[rh_g * kMaskWords + wg_] = valid_hi ? m_h : 0u;
          }
        }
      }
      am_lo = quad_max(am_lo); am_hi = quad_max(am_hi);
      float inv_hl = 0.f, inv_hh = 0.f;
      const uint8_t sh_lo = amax_to_ue8m0<TRACK_SAT>(am_lo, inv_hl, sat_stats);
      const uint8_t sh_hi = amax_to_ue8m0<TRACK_SAT>(am_hi, inv_hh, sat_stats);
      uint32_t h_fp8[4];
      repack_c32_f32_to_a_mxfp8(h_f, inv_hl, inv_hh, lane, h_fp8);
      const uint32_t sfa_h = pack_sfa_1x(sh_lo, sh_hi, t);
      const int wk = hb * 2 + lm_bk;
      // DIRECT strict .f32 MMA accumulation into acc_y[8][4] — ZERO d0/d1 temps, ZERO bf16x2 add!
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int np = n_half * 4 + u;
        uint32_t bf[4];
        ldmatrix_x4(bf, smem_u32(&sW2[st * kW2U4 + swz_chunk<kCh>(np * 16 + lm_bn, wk)]));
        const uint32_t sw2_p0 = static_cast<uint32_t>(sSw2[(np * 16 + 0 + g) * 8 + hs]);
        const uint32_t sw2_p1 = static_cast<uint32_t>(sSw2[(np * 16 + 8 + g) * 8 + hs]);
        mma16832_mxfp8_ue8m0(acc_y[u * 2 + 0], h_fp8, bf[0], bf[1], sfa_h, pack_sfb_u32_byte(sw2_p0, hb));
        mma16832_mxfp8_ue8m0(acc_y[u * 2 + 1], h_fp8, bf[2], bf[3], sfa_h, pack_sfb_u32_byte(sw2_p1, hb));
      }
    }
    if (hs + 1 < kHSteps) { cp_async_wait<0>(); __syncthreads(); }
  }

  #pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int col = n_half * 64 + n * 8 + 2 * t;
    const float2 bv = *reinterpret_cast<const float2*>(sB2 + col);
    float l0 = acc_y[n][0] + bv.x, l1 = acc_y[n][1] + bv.y;
    float h0 = acc_y[n][2] + bv.x, h1 = acc_y[n][3] + bv.y;
    if constexpr (ADD_RES) {
      if (valid_lo) {
        const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(z_in + rl_g * kCz + col));
        l0 += bf16_lo(rv); l1 += bf16_hi(rv);
      }
      if (valid_hi) {
        const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(z_in + rh_g * kCz + col));
        h0 += bf16_lo(rv); h1 += bf16_hi(rv);
      }
    }
    if (rl_g < T) *reinterpret_cast<uint32_t*>(z_out + rl_g * kCz + col) = valid_lo ? pack_bf16x2(l0, l1) : 0u;
    if (rh_g < T) *reinterpret_cast<uint32_t*>(z_out + rh_g * kCz + col) = valid_hi ? pack_bf16x2(h0, h1) : 0u;
  }
#else
  (void)z_in;(void)z_out;(void)relu_mask_u32;(void)tape_ln_stats_out;(void)seq_mask_u8;
  (void)ln_scale;(void)ln_offset;(void)w1_t_q;(void)sw1_t;(void)b1;(void)w2_t_q;(void)sw2_t;(void)b2;
  (void)T;(void)L;(void)eps;(void)sat_stats;
#endif
}

// ============================================================================
// 2B. PairTransition Forward MXFP8 — BM=128, 256 thr, 2x weight reuse,
//     strict .f32 acc_y[16][4] (1 CTA/SM -> 255 regs/thr, ZERO spills!)
// ============================================================================
static constexpr size_t kSmemPt128 = 49152u + 512u + 4096u + 2048u + 512u;  // 56,320 B (1 CTA/SM)

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool TRACK_SAT = false, bool SKIP_OUT = false>
__global__ void __launch_bounds__(256, 1) pt_mxfp8_fwd_bm128_kernel(
    const bf* __restrict__ z_in, bf* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32, float* __restrict__ tape_ln_stats_out,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale, const float* __restrict__ ln_offset,
    const uint8_t* __restrict__ w1_t_q, const uint8_t* __restrict__ sw1_t,
    const float* __restrict__ b1,
    const uint8_t* __restrict__ w2_t_q, const uint8_t* __restrict__ sw2_t,
    const float* __restrict__ b2,
    int64_t T, int L, float eps, MxFp8SatStats* __restrict__ sat_stats = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  constexpr int BM = 128, BH = 64, kCk = 8, kCh = 4, kHSteps = kH / BH;
  constexpr int kW1U4 = BH * kCk, kW2U4 = kCz * kCh;
  extern __shared__ uint4 smem_raw[];
  uint4* sX   = smem_raw;                       // 16 KiB
  uint4* sW1  = sX + BM * kCk;                  // 16 KiB (2 x 8 KiB)
  uint4* sW2  = sW1 + 2 * kW1U4;                // 16 KiB (2 x 8 KiB)
  uint8_t* sSx = reinterpret_cast<uint8_t*>(sW2 + 2 * kW2U4);   // 512 B
  uint32_t* sSw1 = reinterpret_cast<uint32_t*>(sSx + 512);      // 2048 B
  uint16_t* sSw2 = reinterpret_cast<uint16_t*>(sSw1 + 512);     // 2048 B
  float* sB1 = reinterpret_cast<float*>(sSw2 + 1024);           // 2048 B
  float* sB2 = sB1 + 512;                                       // 512 B

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t rl_g = row_base + warp * 16 + g, rh_g = rl_g + 8;
  const bool valid_lo = is_pair_row_live_dyn(rl_g, T, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_live_dyn(rh_g, T, L, seq_mask_u8);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_t_q);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2_t_q);
  #pragma unroll
  for (int idx = tid; idx < kW1U4; idx += 256) {
    cp_async_16b(smem_u32(&sW1[swz_chunk<kCk>(idx >> 3, idx & 7)]), w1_g4 + idx);
    if constexpr (!SKIP_OUT) {
      cp_async_16b(smem_u32(&sW2[swz_chunk<kCh>(idx >> 2, idx & 3)]), w2_g4 + (idx >> 2) * (kH / 16) + (idx & 3));
    }
  }
  cp_async_commit();
  #pragma unroll
  for (int idx = tid; idx < 512; idx += 256) {
    sSw1[idx] = __ldg(reinterpret_cast<const uint32_t*>(sw1_t) + idx);
    sB1[idx] = __ldg(b1 + idx);
  }
  if constexpr (!SKIP_OUT) {
    #pragma unroll
    for (int idx = tid; idx < 1024; idx += 256)
      sSw2[idx] = __ldg(reinterpret_cast<const uint16_t*>(sw2_t) + idx);
    if (tid < 128) sB2[tid] = __ldg(b2 + tid);
  }

  const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
  const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int rloc = warp * 16 + g + hr * 8;
    const int64_t rabs = row_base + rloc;
    const bool valid = hr ? valid_hi : valid_lo;
    float xv[32], sum_v = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vv = valid ? __ldg(reinterpret_cast<const uint4*>(z_in + rabs * kCz) + c8) : make_uint4(0u,0u,0u,0u);
      const uint32_t pv[4] = {vv.x, vv.y, vv.z, vv.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        xv[u*8+p*2+0] = bf16_lo(pv[p]); xv[u*8+p*2+1] = bf16_hi(pv[p]);
        sum_v += xv[u*8+p*2+0] + xv[u*8+p*2+1];
      }
    }
    const float raw_mu = quad_sum(sum_v) * kInvCz;
    const float mu = valid ? raw_mu : 0.f;
    float v2 = 0.f;
    #pragma unroll
    for (int e = 0; e < 32; ++e) { float d = xv[e] - mu; v2 = fmaf(d, d, v2); }
    const float raw_v2 = quad_sum(v2) * kInvCz;
    const float rs = valid ? rsqrtf(raw_v2 + eps) : 0.f;
    if constexpr (WRITE_STATS) {
      if (t == 0 && tape_ln_stats_out != nullptr && rabs < T)
        *reinterpret_cast<float2*>(tape_ln_stats_out + rabs * 2) = valid ? make_float2(mu, rs) : make_float2(0.f, 0.f);
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      const float4 s0 = __ldg(sc4 + c8 * 2), s1 = __ldg(sc4 + c8 * 2 + 1);
      const float4 o0 = __ldg(of4 + c8 * 2), o1 = __ldg(of4 + c8 * 2 + 1);
      const float sv[8] = {s0.x,s0.y,s0.z,s0.w,s1.x,s1.y,s1.z,s1.w};
      const float ov[8] = {o0.x,o0.y,o0.z,o0.w,o1.x,o1.y,o1.z,o1.w};
      float am = 0.f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float y = valid ? ((xv[u*8+e] - mu) * rs * sv[e] + ov[e]) : 0.f;
        xv[u*8+e] = y;
        am = fmaxf(am, fabsf(y));
      }
      am = quad_max(am);
      float inv = 0.f;
      const uint8_t sc = amax_to_ue8m0<TRACK_SAT>(am, inv, sat_stats);
      if (t == 0) sSx[rloc * 4 + u] = sc;
      const uint32_t q0 = pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv);
      const uint32_t q1 = pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv);
      reinterpret_cast<uint2*>(&sX[swz_chunk<kCk>(rloc, c8 >> 1)])[c8 & 1] = make_uint2(q0, q1);
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  const uint32_t sx_lo4 = *reinterpret_cast<const uint32_t*>(sSx + (warp * 16 + g) * 4);
  const uint32_t sx_hi4 = *reinterpret_cast<const uint32_t*>(sSx + (warp * 16 + g + 8) * 4);

  // STRICT .f32 accumulator across the ENTIRE K=512 contracted dimension (64 regs!).
  float acc_y[16][4] = {};

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH, st = hs & 1;
    if (hs + 1 < kHSteps) {
      uint4* sW1_nxt = sW1 + (st ^ 1) * kW1U4;
      uint4* sW2_nxt = sW2 + (st ^ 1) * kW2U4;
      const int nh0 = (hs + 1) * BH, nk16 = nh0 >> 4;
      #pragma unroll
      for (int idx = tid; idx < kW1U4; idx += 256) {
        cp_async_16b(smem_u32(&sW1_nxt[swz_chunk<kCk>(idx >> 3, idx & 7)]), w1_g4 + (nh0 + (idx >> 3)) * kCk + (idx & 7));
        if constexpr (!SKIP_OUT) {
          cp_async_16b(smem_u32(&sW2_nxt[swz_chunk<kCh>(idx >> 2, idx & 3)]), w2_g4 + (idx >> 2) * (kH / 16) + nk16 + (idx & 3));
        }
      }
      cp_async_commit();
    }
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      float h_f[4][4];
      float am_lo = 0.f, am_hi = 0.f;
      uint32_t m_l = 0u, m_h = 0u;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int np = hb * 2 + u;
        const uint32_t sw1_r0 = sSw1[h0 + np * 16 + 0 + g];
        const uint32_t sw1_r1 = sSw1[h0 + np * 16 + 8 + g];
        float ah0[4] = {}, ah1[4] = {};
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4], bf[4];
          ldmatrix_x4(af, smem_u32(&sX[swz_chunk<kCk>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          ldmatrix_x4(bf, smem_u32(&sW1[st * kW1U4 + swz_chunk<kCk>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
          const uint32_t sfa = pack_sfa_u32_byte(sx_lo4, sx_hi4, k32, t);
          mma16832_mxfp8_ue8m0(ah0, af, bf[0], bf[1], sfa, pack_sfb_u32_byte(sw1_r0, k32));
          mma16832_mxfp8_ue8m0(ah1, af, bf[2], bf[3], sfa, pack_sfb_u32_byte(sw1_r1, k32));
        }
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int jl = u * 2 + sub, c0 = h0 + np * 16 + sub * 8 + 2 * t;
          const float2 bv = *reinterpret_cast<const float2*>(sB1 + c0);
          const float l0 = (sub ? ah1[0] : ah0[0]) + bv.x, l1 = (sub ? ah1[1] : ah0[1]) + bv.y;
          const float h0v = (sub ? ah1[2] : ah0[2]) + bv.x, h1v = (sub ? ah1[3] : ah0[3]) + bv.y;
          if constexpr (!SKIP_OUT) {
            h_f[jl][0] = fmaxf(l0, 0.f); h_f[jl][1] = fmaxf(l1, 0.f);
            h_f[jl][2] = fmaxf(h0v, 0.f); h_f[jl][3] = fmaxf(h1v, 0.f);
            am_lo = fmaxf(am_lo, fmaxf(h_f[jl][0], h_f[jl][1]));
            am_hi = fmaxf(am_hi, fmaxf(h_f[jl][2], h_f[jl][3]));
          }
          if constexpr (SAVE_MASK) {
            const int bb = jl * 8 + 2 * t;
            m_l |= ((l0 > 0.f) ? (1u << bb) : 0u) | ((l1 > 0.f) ? (1u << (bb + 1)) : 0u);
            m_h |= ((h0v > 0.f) ? (1u << bb) : 0u) | ((h1v > 0.f) ? (1u << (bb + 1)) : 0u);
          }
        }
      }
      if constexpr (SAVE_MASK) {
        m_l |= __shfl_xor_sync(0xffffffffu, m_l, 1); m_l |= __shfl_xor_sync(0xffffffffu, m_l, 2);
        m_h |= __shfl_xor_sync(0xffffffffu, m_h, 1); m_h |= __shfl_xor_sync(0xffffffffu, m_h, 2);
        if (t == 0) {
          const int wg_ = (h0 >> 5) + hb;
          if (rl_g < T) relu_mask_u32[rl_g * kMaskWords + wg_] = valid_lo ? m_l : 0u;
          if (rh_g < T) relu_mask_u32[rh_g * kMaskWords + wg_] = valid_hi ? m_h : 0u;
        }
      }
      if constexpr (!SKIP_OUT) {
        am_lo = quad_max(am_lo); am_hi = quad_max(am_hi);
        float inv_hl = 0.f, inv_hh = 0.f;
        const uint8_t sh_lo = amax_to_ue8m0<TRACK_SAT>(am_lo, inv_hl, sat_stats);
        const uint8_t sh_hi = amax_to_ue8m0<TRACK_SAT>(am_hi, inv_hh, sat_stats);
        uint32_t h_fp8[4];
        repack_c32_f32_to_a_mxfp8(h_f, inv_hl, inv_hh, lane, h_fp8);
        const uint32_t sfa_h = pack_sfa_1x(sh_lo, sh_hi, t);
        const int wk = hb * 2 + lm_bk;
        #pragma unroll
        for (int np = 0; np < 8; ++np) {
          uint32_t bf[4];
          ldmatrix_x4(bf, smem_u32(&sW2[st * kW2U4 + swz_chunk<kCh>(np * 16 + lm_bn, wk)]));
          const uint32_t sw2_p0 = static_cast<uint32_t>(sSw2[(np * 16 + 0 + g) * 8 + hs]);
          const uint32_t sw2_p1 = static_cast<uint32_t>(sSw2[(np * 16 + 8 + g) * 8 + hs]);
          mma16832_mxfp8_ue8m0(acc_y[np * 2 + 0], h_fp8, bf[0], bf[1], sfa_h, pack_sfb_u32_byte(sw2_p0, hb));
          mma16832_mxfp8_ue8m0(acc_y[np * 2 + 1], h_fp8, bf[2], bf[3], sfa_h, pack_sfb_u32_byte(sw2_p1, hb));
        }
      } else {
        (void)h_f; (void)am_lo; (void)am_hi;
      }
    }
    if (hs + 1 < kHSteps) { cp_async_wait<0>(); __syncthreads(); }
  }

  if constexpr (!SKIP_OUT) {
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int col = n * 8 + 2 * t;
      const float2 bv = *reinterpret_cast<const float2*>(sB2 + col);
      float l0 = acc_y[n][0] + bv.x, l1 = acc_y[n][1] + bv.y;
      float h0 = acc_y[n][2] + bv.x, h1 = acc_y[n][3] + bv.y;
      if constexpr (ADD_RES) {
        if (valid_lo) {
          const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(z_in + rl_g * kCz + col));
          l0 += bf16_lo(rv); l1 += bf16_hi(rv);
        }
        if (valid_hi) {
          const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(z_in + rh_g * kCz + col));
          h0 += bf16_lo(rv); h1 += bf16_hi(rv);
        }
      }
      if (rl_g < T) *reinterpret_cast<uint32_t*>(z_out + rl_g * kCz + col) = valid_lo ? pack_bf16x2(l0, l1) : 0u;
      if (rh_g < T) *reinterpret_cast<uint32_t*>(z_out + rh_g * kCz + col) = valid_hi ? pack_bf16x2(h0, h1) : 0u;
    }
  } else {
    (void)acc_y; (void)z_out; (void)sW2; (void)sSw2; (void)sB2; (void)w2_g4;
  }
#else
  (void)z_in;(void)z_out;(void)relu_mask_u32;(void)tape_ln_stats_out;(void)seq_mask_u8;
  (void)ln_scale;(void)ln_offset;(void)w1_t_q;(void)sw1_t;(void)b1;(void)w2_t_q;(void)sw2_t;(void)b2;
  (void)T;(void)L;(void)eps;(void)sat_stats;
#endif
}

// ============================================================================
// 3. PairTransition Backward MXFP8 (BM=128, BH=64, 256 thr, 1 CTA/SM -> 0 spills!)
//    Strict .f32 acc_dxn[16][4] + in-register exact FP32 LN backward (NO sAcc roundtrip!).
//    (Plus BM=64 2-CTA/SM variant if faster on silicon!)
// ============================================================================
template <bool ADD_RES, bool ADD_DZ, bool TRACK_SAT = false>
__global__ void __launch_bounds__(256, 1) pt_mxfp8_bwd_bm128_kernel(
    const bf* __restrict__ z_in, const bf* __restrict__ dy, bf* __restrict__ dz_in,
    const uint32_t* __restrict__ relu_mask_u32, const float* __restrict__ ln_stats,
    const uint8_t* __restrict__ seq_mask_u8, const float* __restrict__ ln_scale,
    const uint8_t* __restrict__ w2_q, const uint8_t* __restrict__ sw2,
    const uint8_t* __restrict__ w1_q, const uint8_t* __restrict__ sw1,
    int64_t T, int L, MxFp8SatStats* __restrict__ sat_stats = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  constexpr int BM = 128, BH = 64, kCk = 8, kCh = 4, kHSteps = kH / BH;
  constexpr int kW2U4 = BH * kCk, kW1U4 = kCz * kCh;
  extern __shared__ uint4 smem_raw[];
  uint4* sDy  = smem_raw;                       // 16 KiB
  uint4* sW2  = sDy + BM * kCk;                 // 16 KiB
  uint4* sW1  = sW2 + 2 * kW2U4;                // 16 KiB
  uint8_t* sSy = reinterpret_cast<uint8_t*>(sW1 + 2 * kW1U4);   // 512 B
  uint32_t* sSw2 = reinterpret_cast<uint32_t*>(sSy + 512);      // 2048 B
  uint16_t* sSw1 = reinterpret_cast<uint16_t*>(sSw2 + 512);     // 2048 B

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t rl_g = row_base + warp * 16 + g, rh_g = rl_g + 8;
  const bool valid_lo = is_pair_row_live_dyn(rl_g, T, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_live_dyn(rh_g, T, L, seq_mask_u8);

  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2_q);
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_q);
  #pragma unroll
  for (int idx = tid; idx < kW2U4; idx += 256) {
    cp_async_16b(smem_u32(&sW2[swz_chunk<kCk>(idx >> 3, idx & 7)]), w2_g4 + idx);
    cp_async_16b(smem_u32(&sW1[swz_chunk<kCh>(idx >> 2, idx & 3)]), w1_g4 + (idx >> 2) * (kH / 16) + (idx & 3));
  }
  cp_async_commit();
  #pragma unroll
  for (int idx = tid; idx < 512; idx += 256)
    sSw2[idx] = __ldg(reinterpret_cast<const uint32_t*>(sw2) + idx);
  #pragma unroll
  for (int idx = tid; idx < 1024; idx += 256)
    sSw1[idx] = __ldg(reinterpret_cast<const uint16_t*>(sw1) + idx);

  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int rloc = warp * 16 + g + hr * 8;
    const int64_t rabs = row_base + rloc;
    const bool valid = hr ? valid_hi : valid_lo;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vv = valid ? __ldg(reinterpret_cast<const uint4*>(dy + rabs * kCz) + c8) : make_uint4(0u,0u,0u,0u);
      const uint32_t pv[4] = {vv.x, vv.y, vv.z, vv.w};
      float yv[8], am = 0.f;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        yv[p*2+0] = bf16_lo(pv[p]); yv[p*2+1] = bf16_hi(pv[p]);
        am = fmaxf(am, fmaxf(fabsf(yv[p*2+0]), fabsf(yv[p*2+1])));
      }
      am = quad_max(am);
      float inv = 0.f;
      const uint8_t sc = amax_to_ue8m0<TRACK_SAT>(am, inv, sat_stats);
      if (t == 0) sSy[rloc * 4 + u] = sc;
      const uint32_t q0 = pack_e4m3x4(yv[0]*inv, yv[1]*inv, yv[2]*inv, yv[3]*inv);
      const uint32_t q1 = pack_e4m3x4(yv[4]*inv, yv[5]*inv, yv[6]*inv, yv[7]*inv);
      if constexpr (TRACK_SAT) {
        if (sat_stats && valid) {
          track_sat_elem(yv[0], inv, static_cast<uint8_t>(q0 & 0xffu), sat_stats);
          track_sat_elem(yv[1], inv, static_cast<uint8_t>((q0 >> 8) & 0xffu), sat_stats);
          track_sat_elem(yv[2], inv, static_cast<uint8_t>((q0 >> 16) & 0xffu), sat_stats);
          track_sat_elem(yv[3], inv, static_cast<uint8_t>((q0 >> 24) & 0xffu), sat_stats);
          track_sat_elem(yv[4], inv, static_cast<uint8_t>(q1 & 0xffu), sat_stats);
          track_sat_elem(yv[5], inv, static_cast<uint8_t>((q1 >> 8) & 0xffu), sat_stats);
          track_sat_elem(yv[6], inv, static_cast<uint8_t>((q1 >> 16) & 0xffu), sat_stats);
          track_sat_elem(yv[7], inv, static_cast<uint8_t>((q1 >> 24) & 0xffu), sat_stats);
        }
      }
      reinterpret_cast<uint2*>(&sDy[swz_chunk<kCk>(rloc, c8 >> 1)])[c8 & 1] = make_uint2(q0, q1);
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  const uint32_t sy_lo4 = *reinterpret_cast<const uint32_t*>(sSy + (warp * 16 + g) * 4);
  const uint32_t sy_hi4 = *reinterpret_cast<const uint32_t*>(sSy + (warp * 16 + g + 8) * 4);

  // STRICT .f32 accumulator across entire K=512 (64 regs -> ZERO spills at 1 CTA/SM, ZERO sAcc roundtrip!).
  float acc_dxn[16][4] = {};

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH, st = hs & 1;
    if (hs + 1 < kHSteps) {
      uint4* sW2_nxt = sW2 + (st ^ 1) * kW2U4;
      uint4* sW1_nxt = sW1 + (st ^ 1) * kW1U4;
      const int nh0 = (hs + 1) * BH, nk16 = nh0 >> 4;
      #pragma unroll
      for (int idx = tid; idx < kW2U4; idx += 256) {
        cp_async_16b(smem_u32(&sW2_nxt[swz_chunk<kCk>(idx >> 3, idx & 7)]), w2_g4 + (nh0 + (idx >> 3)) * kCk + (idx & 7));
        cp_async_16b(smem_u32(&sW1_nxt[swz_chunk<kCh>(idx >> 2, idx & 3)]), w1_g4 + (idx >> 2) * (kH / 16) + nk16 + (idx & 3));
      }
      cp_async_commit();
    }
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int wg_ = (h0 >> 5) + hb;
      const uint32_t m_l = valid_lo ? __ldg(relu_mask_u32 + rl_g * kMaskWords + wg_) : 0u;
      const uint32_t m_h = valid_hi ? __ldg(relu_mask_u32 + rh_g * kMaskWords + wg_) : 0u;
      float dh_f[4][4];
      float am_lo = 0.f, am_hi = 0.f;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int np = hb * 2 + u;
        const uint32_t sw2_r0 = sSw2[h0 + np * 16 + 0 + g];
        const uint32_t sw2_r1 = sSw2[h0 + np * 16 + 8 + g];
        float ah0[4] = {}, ah1[4] = {};
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4], bf[4];
          ldmatrix_x4(af, smem_u32(&sDy[swz_chunk<kCk>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          ldmatrix_x4(bf, smem_u32(&sW2[st * kW2U4 + swz_chunk<kCk>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
          const uint32_t sfa_y = pack_sfa_u32_byte(sy_lo4, sy_hi4, k32, t);
          mma16832_mxfp8_ue8m0(ah0, af, bf[0], bf[1], sfa_y, pack_sfb_u32_byte(sw2_r0, k32));
          mma16832_mxfp8_ue8m0(ah1, af, bf[2], bf[3], sfa_y, pack_sfb_u32_byte(sw2_r1, k32));
        }
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int jl = u * 2 + sub, bb = jl * 8 + 2 * t;
          dh_f[jl][0] = ((m_l >> bb) & 1u) ? (sub ? ah1[0] : ah0[0]) : 0.f;
          dh_f[jl][1] = ((m_l >> (bb + 1)) & 1u) ? (sub ? ah1[1] : ah0[1]) : 0.f;
          dh_f[jl][2] = ((m_h >> bb) & 1u) ? (sub ? ah1[2] : ah0[2]) : 0.f;
          dh_f[jl][3] = ((m_h >> (bb + 1)) & 1u) ? (sub ? ah1[3] : ah0[3]) : 0.f;
          am_lo = fmaxf(am_lo, fmaxf(fabsf(dh_f[jl][0]), fabsf(dh_f[jl][1])));
          am_hi = fmaxf(am_hi, fmaxf(fabsf(dh_f[jl][2]), fabsf(dh_f[jl][3])));
        }
      }
      am_lo = quad_max(am_lo); am_hi = quad_max(am_hi);
      float inv_l = 0.f, inv_h = 0.f;
      const uint8_t sh_l = amax_to_ue8m0<TRACK_SAT>(am_lo, inv_l, sat_stats);
      const uint8_t sh_h = amax_to_ue8m0<TRACK_SAT>(am_hi, inv_h, sat_stats);
      uint32_t dh_fp8[4];
      repack_c32_f32_to_a_mxfp8(dh_f, inv_l, inv_h, lane, dh_fp8);
      const uint32_t sfa_h = pack_sfa_1x(sh_l, sh_h, t);
      const int wk = hb * 2 + lm_bk;
      #pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bf[4];
        ldmatrix_x4(bf, smem_u32(&sW1[st * kW1U4 + swz_chunk<kCh>(np * 16 + lm_bn, wk)]));
        const uint32_t sw1_p0 = static_cast<uint32_t>(sSw1[(np * 16 + 0 + g) * 8 + hs]);
        const uint32_t sw1_p1 = static_cast<uint32_t>(sSw1[(np * 16 + 8 + g) * 8 + hs]);
        mma16832_mxfp8_ue8m0(acc_dxn[np * 2 + 0], dh_fp8, bf[0], bf[1], sfa_h, pack_sfb_u32_byte(sw1_p0, hb));
        mma16832_mxfp8_ue8m0(acc_dxn[np * 2 + 1], dh_fp8, bf[2], bf[3], sfa_h, pack_sfb_u32_byte(sw1_p1, hb));
      }
    }
    if (hs + 1 < kHSteps) { cp_async_wait<0>(); __syncthreads(); }
  }

  // Exact FP32 LayerNorm backward PURELY IN REGISTERS — ZERO sAcc SMEM roundtrip, ZERO barriers!
  const float2* sc2 = reinterpret_cast<const float2*>(ln_scale);
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int64_t rabs = hr ? rh_g : rl_g;
    const bool live_r = (rabs < T);
    const bool valid = live_r && (hr ? valid_hi : valid_lo);
    const float2 st = valid ? __ldg(reinterpret_cast<const float2*>(ln_stats + rabs * 2)) : make_float2(0.f, 0.f);
    float sa = 0.f, sb = 0.f;
    if (valid) {
      #pragma unroll
      for (int n = 0; n < 16; ++n) {
        const int col = n * 8 + 2 * t;
        const uint32_t xp = __ldg(reinterpret_cast<const uint32_t*>(z_in + rabs * kCz + col));
        const float2 gm = __ldg(sc2 + (col >> 1));
        const float d0 = hr ? acc_dxn[n][2] : acc_dxn[n][0];
        const float d1 = hr ? acc_dxn[n][3] : acc_dxn[n][1];
        const float x0 = (bf16_lo(xp) - st.x) * st.y, x1 = (bf16_hi(xp) - st.x) * st.y;
        const float g0 = gm.x * d0, g1 = gm.y * d1;
        sa += g0 + g1;
        sb = fmaf(g0, x0, fmaf(g1, x1, sb));
      }
    }
    sa = quad_sum(sa) * kInvCz; sb = quad_sum(sb) * kInvCz;
    if (live_r) {
      #pragma unroll
      for (int n = 0; n < 16; ++n) {
        const int col = n * 8 + 2 * t;
        uint32_t out_pk = 0u;
        if (valid) {
          const uint32_t xp = __ldg(reinterpret_cast<const uint32_t*>(z_in + rabs * kCz + col));
          const float2 gm = __ldg(sc2 + (col >> 1));
          const float d0 = hr ? acc_dxn[n][2] : acc_dxn[n][0];
          const float d1 = hr ? acc_dxn[n][3] : acc_dxn[n][1];
          const float x0 = (bf16_lo(xp) - st.x) * st.y, x1 = (bf16_hi(xp) - st.x) * st.y;
          float o0 = st.y * (gm.x * d0 - sa - x0 * sb);
          float o1 = st.y * (gm.y * d1 - sa - x1 * sb);
          if constexpr (ADD_RES) {
            const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(dy + rabs * kCz + col));
            o0 += bf16_lo(rv); o1 += bf16_hi(rv);
          }
          if constexpr (ADD_DZ) {
            const uint32_t dv = *reinterpret_cast<const uint32_t*>(dz_in + rabs * kCz + col);
            o0 += bf16_lo(dv); o1 += bf16_hi(dv);
          }
          out_pk = pack_bf16x2(o0, o1);
        }
        *reinterpret_cast<uint32_t*>(dz_in + rabs * kCz + col) = out_pk;
      }
    }
  }
#else
  (void)z_in;(void)dy;(void)dz_in;(void)relu_mask_u32;(void)ln_stats;(void)seq_mask_u8;
  (void)ln_scale;(void)w2_q;(void)sw2;(void)w1_q;(void)sw1;(void)T;(void)L;(void)sat_stats;
#endif
}

// ============================================================================
// 4. TriMul MXFP8 Weights Quant (TRUE TriMulSm80Layout -> E4M3 + UE8M0 / 32 + Meta)
// ============================================================================
__global__ void __launch_bounds__(256) tm_mxfp8_quant_weights_kernel(
    const bf* __restrict__ w1_sm80, const bf* __restrict__ wo3_sm80,
    const bf* __restrict__ wg3_sm80, const bf* __restrict__ wdx_sm80,
    const bf* __restrict__ wo_t_sm80,
    const float* __restrict__ vb_in, const float* __restrict__ eo_in,
    const float* __restrict__ eg_in, const float* __restrict__ spx_in,
    const float* __restrict__ eo2_in, const float* __restrict__ gi_in,
    const float* __restrict__ go_in,
    uint8_t* __restrict__ w1_q, uint8_t* __restrict__ wdx_t_q,
    uint8_t* __restrict__ wo3_q, uint8_t* __restrict__ wg3_q,
    uint8_t* __restrict__ wo_t_q, uint8_t* __restrict__ wg_raw_t_q,
    uint8_t* __restrict__ sw1, uint8_t* __restrict__ swdx_t,
    uint8_t* __restrict__ swo3, uint8_t* __restrict__ swg3,
    uint8_t* __restrict__ swo_t, uint8_t* __restrict__ swg_raw_t,
    float* __restrict__ vb_out, float* __restrict__ eo_out, float* __restrict__ eg_out,
    float* __restrict__ spx_out, float* __restrict__ eo2_out,
    float* __restrict__ gi_out, float* __restrict__ go_out,
    MxFp8PackMeta* __restrict__ meta_out, uint64_t src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, mode = blockIdx.x;
  auto q_rows = [&](const bf* src, uint8_t* dst, uint8_t* scl, int nrows) {
    for (int r = warp; r < nrows; r += 8) {
      for (int blk = 0; blk < 4; ++blk) {
        const float v = __bfloat162float(src[r * kCz + blk * 32 + lane]);
        const float am = warp_max(fabsf(v));
        float inv = 0.f;
        const uint8_t sc = amax_to_ue8m0(am, inv);
        if (lane == 0) scl[r * 4 + blk] = sc;
        dst[r * kCz + blk * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(v * inv, 0.f) & 0xffu);
      }
    }
  };
  auto q_trans = [&](const bf* src, uint8_t* dst, uint8_t* scl, int src_row_off) {
    for (int k = warp; k < kCz; k += 8) {
      for (int blk = 0; blk < 4; ++blk) {
        const float v = __bfloat162float(src[(src_row_off + blk * 32 + lane) * kCz + k]);
        const float am = warp_max(fabsf(v));
        float inv = 0.f;
        const uint8_t sc = amax_to_ue8m0(am, inv);
        if (lane == 0) scl[k * 4 + blk] = sc;
        dst[k * kCz + blk * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(v * inv, 0.f) & 0xffu);
      }
    }
  };
  if (mode == 0) q_rows(w1_sm80, w1_q, sw1, 512);
  else if (mode >= 1 && mode <= 4) {
    const int b = mode - 1;
    q_trans(wdx_sm80, wdx_t_q + b * 128 * kCz, swdx_t + b * 128 * 4, b * 128);
  }
  else if (mode == 5) q_rows(wo3_sm80, wo3_q, swo3, 128);
  else if (mode == 6) q_rows(wg3_sm80, wg3_q, swg3, 128);
  else if (mode == 7) q_rows(wo_t_sm80, wo_t_q, swo_t, 128);
  else if (mode == 8) {
    q_trans(wdx_sm80, wg_raw_t_q, swg_raw_t, 4 * 128);
    for (int i = tid; i < 512; i += 256) vb_out[i] = vb_in[i];
    if (tid < 128) {
      eo_out[tid] = eo_in[tid]; eg_out[tid] = eg_in[tid];
      spx_out[tid] = spx_in[tid]; eo2_out[tid] = eo2_in[tid];
      gi_out[tid] = gi_in[tid]; go_out[tid] = go_in[tid];
    }
    if (tid == 0 && meta_out) {
      meta_out->magic = kMxFp8PackMagic;
      meta_out->version = kMxFp8PackVersion;
      meta_out->arch_id = 120u;
      meta_out->kind = kMxFp8KindTM;
      meta_out->flags = kMxFp8FlagF32Acc | kMxFp8FlagUe8m0 | kMxFp8FlagFwdAndBwd | kMxFp8FlagImmutable;
      meta_out->total_bytes = TmMxFp8PackedLayout::kTotalBytes;
      meta_out->source_bytes = src_bytes;
      meta_out->pad[0] = 0ULL; meta_out->pad[1] = 0ULL;
    }
  }
#else
  (void)w1_sm80;(void)wo3_sm80;(void)wg3_sm80;(void)wdx_sm80;(void)wo_t_sm80;
  (void)vb_in;(void)eo_in;(void)eg_in;(void)spx_in;(void)eo2_in;(void)gi_in;(void)go_in;
  (void)w1_q;(void)wdx_t_q;(void)wo3_q;(void)wg3_q;(void)wo_t_q;(void)wg_raw_t_q;
  (void)sw1;(void)swdx_t;(void)swo3;(void)swg3;(void)swo_t;(void)swg_raw_t;
  (void)vb_out;(void)eo_out;(void)eg_out;(void)spx_out;(void)eo2_out;(void)gi_out;(void)go_out;
  (void)meta_out;(void)src_bytes;
#endif
}

// ============================================================================
// 5A. TriMul Forward MXFP8 — Persistent K1 v2 (ALL 68 KiB w1_q/sw1/vb in SMEM!)
//     2-pass BF16 sTmp[128,64] (4 syncs instead of 8!) + uint4 coalesced stores!
//     SMEM = 65,536 + 8,192 + 16,384 + 2,048 + 2,048 + 256 = 94,464 B (<= 99 KiB).
// ============================================================================
static constexpr size_t kSmemK1Pers = 65536u + 8192u + 16384u + 2048u + 2048u + 256u;  // 94,464 B

template <bool OUTGOING, bool TRACK_SAT = false>
__global__ void __launch_bounds__(512, 1) tm_mxfp8_k1_pers_kernel(
    const bf* __restrict__ z, const uint8_t* __restrict__ w1_q,
    const uint8_t* __restrict__ sw1, const float* __restrict__ vb,
    const uint8_t* __restrict__ mask,
    uint8_t* __restrict__ a_q, uint8_t* __restrict__ b_q,
    uint8_t* __restrict__ s_a_u8, uint8_t* __restrict__ s_b_u8,
    float2* __restrict__ st_out, int L, int Lp64, float eps,
    MxFp8SatStats* __restrict__ sat_stats = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  extern __shared__ __align__(16) uint8_t k1p_raw[];
  uint8_t* sW   = k1p_raw;                                  // [512, 128] e4m3 = 65,536 B
  uint8_t* sZ   = sW + 65536;                               // [64, 128] e4m3 = 8,192 B
  uint16_t* sTmp = reinterpret_cast<uint16_t*>(sZ + 8192);  // [128, 64] bf16 = 16,384 B
  float* sVb    = reinterpret_cast<float*>(sTmp + 8192);    // [512] f32 = 2,048 B
  uint32_t* sSw = reinterpret_cast<uint32_t*>(sVb + 512);   // [512] u32 = 2,048 B
  uint8_t* sSz  = reinterpret_cast<uint8_t*>(sSw + 512);    // [64, 4] u8 = 256 B

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;

  // Load ALL 512 rows of w1_q + sw1 + vb ONCE per SM!
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_q);
  for (int idx = tid; idx < 512 * 8; idx += 512)
    cp_async_16b(smem_u32(sW + swz_chunk<8>(idx >> 3, idx & 7) * 16), w1_g4 + idx);
  cp_async_commit();
  sSw[tid] = __ldg(reinterpret_cast<const uint32_t*>(sw1) + tid);
  sVb[tid] = __ldg(vb + tid);
  cp_async_wait<0>();
  __syncthreads();

  const int n_k64 = Lp64 >> 6, n_k32 = Lp64 >> 5;
  const int total_tasks = L * n_k64;
  const int m_strip = warp & 3, ch_warp = warp >> 2;  // 4 m-strips x 4 ch-warps (32 ch/warp = 128 ch/pass!)
  const int m_r0 = m_strip * 16, rlo = m_r0 + g, rhi = rlo + 8;

  // Store-phase: 512 thr = 128 ch x 4 uint4 (16 B = 16 k-tokens each -> 64 B/ch!)
  const int c_st = tid >> 2, q4_st = tid & 3;
  const int hb_st = q4_st >> 1;
  const bool fast_16b = ((Lp64 & 15) == 0);

  for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    const int i = task / n_k64, ks = task - i * n_k64, k0 = ks * 64;
    const bool live_i = (!mask) || (mask[i] != 0u);
    const int64_t row_i = static_cast<int64_t>(i);

    // 1) LN + UE8M0 quant 64 tokens (16 warps -> 4 rows/warp, 1 warp/row, 4 el/lane!)
    for (int r = warp; r < 64; r += 16) {
      const int kk = k0 + r;
      const bool live = live_i && (kk < L) && ((!mask) || (mask[kk] != 0u));
      const int64_t tok = OUTGOING ? (row_i * L + kk) : (static_cast<int64_t>(kk) * L + i);
      const uint2 pk = live ? __ldg(reinterpret_cast<const uint2*>(z + tok * kCz) + lane) : make_uint2(0u, 0u);
      float x0 = bf16_lo(pk.x), x1 = bf16_hi(pk.x), x2 = bf16_lo(pk.y), x3 = bf16_hi(pk.y);
      const float mu = live ? (warp_sum(x0 + x1 + x2 + x3) * kInvCz) : 0.f;
      const float v2 = (x0-mu)*(x0-mu) + (x1-mu)*(x1-mu) + (x2-mu)*(x2-mu) + (x3-mu)*(x3-mu);
      const float rs = live ? rsqrtf(warp_sum(v2) * kInvCz + eps) : 0.f;
      if (lane == 0 && st_out && kk < L)
        st_out[tok] = live ? make_float2(mu, rs) : make_float2(0.f, rsqrtf(eps));
      x0 = live ? (x0 - mu) * rs : 0.f; x1 = live ? (x1 - mu) * rs : 0.f;
      x2 = live ? (x2 - mu) * rs : 0.f; x3 = live ? (x3 - mu) * rs : 0.f;
      const int blk = lane >> 3;
      float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      float inv = 0.f;
      const uint8_t sc = amax_to_ue8m0<TRACK_SAT>(am, inv, sat_stats);
      if ((lane & 7) == 0) sSz[r * 4 + blk] = sc;
      const int c_off = lane * 4;
      *reinterpret_cast<uint32_t*>(sZ + swz_chunk<8>(r, c_off >> 4) * 16 + (c_off & 12)) =
          pack_e4m3x4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
    }
    __syncthreads();

    const bool vlo = live_i && (k0 + rlo < L) && ((!mask) || (mask[k0 + rlo] != 0u));
    const bool vhi = live_i && (k0 + rhi < L) && ((!mask) || (mask[k0 + rhi] != 0u));
    const uint32_t sz_lo4 = *reinterpret_cast<const uint32_t*>(sSz + rlo * 4);
    const uint32_t sz_hi4 = *reinterpret_cast<const uint32_t*>(sSz + rhi * 4);

    // 2) ONLY 2 passes (pass 0 = ALL 128 ch of A, pass 1 = ALL 128 ch of B)!
    //    4 syncs/tile instead of 8, plus coalesced uint4 (16 B) stores!
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int w_off = (pass * 2 + sub) * 128 + ch_warp * 32;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int wr = w_off + q * 16;
          const uint32_t sw0 = sSw[wr + 0 + g];
          const uint32_t sw1_ = sSw[wr + 8 + g];
          float d0[4] = {}, d1[4] = {};
          #pragma unroll
          for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t af[4], bf[4];
            ldmatrix_x4(af, smem_u32(sZ + swz_chunk<8>(m_r0 + lm_r, k32 * 2 + lm_c) * 16));
            ldmatrix_x4(bf, smem_u32(sW + swz_chunk<8>(wr + lm_bn, k32 * 2 + lm_bk) * 16));
            const uint32_t sfa = pack_sfa_u32_byte(sz_lo4, sz_hi4, k32, t);
            mma16832_mxfp8_ue8m0(d0, af, bf[0], bf[1], sfa, pack_sfb_u32_byte(sw0, k32));
            mma16832_mxfp8_ue8m0(d1, af, bf[2], bf[3], sfa, pack_sfb_u32_byte(sw1_, k32));
          }
          const int ch_l = sub * 64 + ch_warp * 16 + q * 8 + 2 * t;
          const float2 vbg = *reinterpret_cast<const float2*>(sVb + wr + 2 * t);
          const float2 vbp = *reinterpret_cast<const float2*>(sVb + wr + 8 + 2 * t);
          const float gl0 = d0[0] + vbg.x, gl1 = d0[1] + vbg.y;
          const float pl0 = d1[0] + vbp.x, pl1 = d1[1] + vbp.y;
          const float gh0 = d0[2] + vbg.x, gh1 = d0[3] + vbg.y;
          const float ph0 = d1[2] + vbp.x, ph1 = d1[3] + vbp.y;
          sTmp[(ch_l + 0) * 64 + rlo] = static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16_rn(vlo ? fmaf(pl0, tanh_approx(gl0), pl0) : 0.f)));
          sTmp[(ch_l + 1) * 64 + rlo] = static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16_rn(vlo ? fmaf(pl1, tanh_approx(gl1), pl1) : 0.f)));
          sTmp[(ch_l + 0) * 64 + rhi] = static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16_rn(vhi ? fmaf(ph0, tanh_approx(gh0), ph0) : 0.f)));
          sTmp[(ch_l + 1) * 64 + rhi] = static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16_rn(vhi ? fmaf(ph1, tanh_approx(gh1), ph1) : 0.f)));
        }
      }
      __syncthreads();
      uint8_t* dst_p = pass ? b_q : a_q;
      uint8_t* dst_s = pass ? s_b_u8 : s_a_u8;
      const int kl = q4_st * 16;
      const uint4* tmp_v = reinterpret_cast<const uint4*>(sTmp + c_st * 64 + kl);
      uint4 raw0 = tmp_v[0], raw1 = tmp_v[1];
      float v[16], am = 0.f;
      const uint32_t w8[8] = {raw0.x, raw0.y, raw0.z, raw0.w, raw1.x, raw1.y, raw1.z, raw1.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float f0 = (k0 + kl + e * 2 + 0 < L) ? bf16_lo(w8[e]) : 0.f;
        const float f1 = (k0 + kl + e * 2 + 1 < L) ? bf16_hi(w8[e]) : 0.f;
        v[e * 2 + 0] = f0; v[e * 2 + 1] = f1;
        am = fmaxf(am, fmaxf(fabsf(f0), fabsf(f1)));
      }
      // 2 adjacent lanes share one 32-element UE8M0 block (q4_st ^ 1)!
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      float inv = 0.f;
      const uint8_t sc = amax_to_ue8m0<TRACK_SAT>(am, inv, sat_stats);
      const int64_t row_off = static_cast<int64_t>(c_st) * L + row_i;
      if ((q4_st & 1) == 0) dst_s[row_off * n_k32 + ks * 2 + hb_st] = sc;
      const uint4 qo = make_uint4(
          pack_e4m3x4(v[0]*inv, v[1]*inv, v[2]*inv, v[3]*inv),
          pack_e4m3x4(v[4]*inv, v[5]*inv, v[6]*inv, v[7]*inv),
          pack_e4m3x4(v[8]*inv, v[9]*inv, v[10]*inv, v[11]*inv),
          pack_e4m3x4(v[12]*inv, v[13]*inv, v[14]*inv, v[15]*inv));
      if (fast_16b) *reinterpret_cast<uint4*>(dst_p + row_off * Lp64 + k0 + kl) = qo;
      else st_u4_safe(dst_p + row_off * Lp64 + k0 + kl, qo, Lp64 - k0 - kl);
      __syncthreads();
    }
  }
#else
  (void)z;(void)w1_q;(void)sw1;(void)vb;(void)mask;(void)a_q;(void)b_q;(void)s_a_u8;(void)s_b_u8;
  (void)st_out;(void)L;(void)Lp64;(void)eps;(void)sat_stats;
#endif
}

// ============================================================================
// 5B. TriMul Contraction Forward MXFP8 — 2-Stage cp.async Pipeline (occ=2!)
//     BM=128, BN=128, BK=64, 256 thr, 2 CTAs/SM, SMEM = 33,792 B (occ=2!).
//     sSa/sSb staged once per BK=64 step in SMEM (1 byte load/thr!).
//     Only 1 __syncthreads() per BK=64 step!
// ============================================================================
static constexpr size_t kSmemCtr128 = 2u * (128u * 64u + 128u * 64u + 128u * 2u + 128u * 2u);  // 33,792 B

template <bool TRACK_SAT = false>
__global__ void __launch_bounds__(256, 2) tm_mxfp8_ctr_fwd_128_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ sA, const uint8_t* __restrict__ sB,
    uint8_t* __restrict__ O, uint8_t* __restrict__ sO,
    int L, int Lp64, MxFp8SatStats* __restrict__ sat_stats = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  constexpr int BM = 128, BN = 128, BK = 64, kCk = 4;
  extern __shared__ __align__(16) uint8_t ctr_raw[];
  uint8_t* sA_s = ctr_raw;                        // 2 x 8 KiB = 16 KiB
  uint8_t* sB_s = sA_s + 2 * BM * BK;             // 2 x 8 KiB = 16 KiB
  uint8_t* sSa  = sB_s + 2 * BN * BK;             // 2 x 256 B = 512 B
  uint8_t* sSb  = sSa  + 2 * BM * 2;              // 2 x 256 B = 512 B -> 33,792 B

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;        // 4 x 2 warps -> 32x64 each
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, ch = blockIdx.z;
  const int n_k64 = Lp64 >> 6, n_k32 = Lp64 >> 5, n_n32 = (L + 31) >> 5;
  const int64_t ch_ab = static_cast<int64_t>(ch) * L * Lp64;
  const int64_t ch_sab = static_cast<int64_t>(ch) * L * n_k32;
  const uint8_t* Ap = A + ch_ab;
  const uint8_t* Bp = B + ch_ab;
  const uint8_t* sAp = sA + ch_sab;
  const uint8_t* sBp = sB + ch_sab;

  auto issue_stage = [&](int ks, int slot) {
    const int k0 = ks * BK;
    uint8_t* sa_d = sA_s + slot * BM * BK;
    uint8_t* sb_d = sB_s + slot * BN * BK;
    uint8_t* ssa_d = sSa + slot * BM * 2;
    uint8_t* ssb_d = sSb + slot * BN * 2;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256, r = idx >> 2, c16 = (idx & 3) << 4;
      const int gm = m0 + r, gn = n0 + r, gk = k0 + c16;
      cp_async_16b_p(smem_u32(sa_d + swz_chunk<kCk>(r, c16 >> 4) * 16), Ap + static_cast<int64_t>(gm < L ? gm : 0) * Lp64 + gk, (gm < L) ? 16u : 0u);
      cp_async_16b_p(smem_u32(sb_d + swz_chunk<kCk>(r, c16 >> 4) * 16), Bp + static_cast<int64_t>(gn < L ? gn : 0) * Lp64 + gk, (gn < L) ? 16u : 0u);
    }
    const int r = tid >> 1, kb = tid & 1;
    ssa_d[r * 2 + kb] = (m0 + r < L) ? __ldg(sAp + static_cast<int64_t>(m0 + r) * n_k32 + ks * 2 + kb) : 127u;
    ssb_d[r * 2 + kb] = (n0 + r < L) ? __ldg(sBp + static_cast<int64_t>(n0 + r) * n_k32 + ks * 2 + kb) : 127u;
    cp_async_commit();
  };

  float d[2][8][4] = {};
  if (n_k64 > 0) issue_stage(0, 0);
  for (int ks = 0; ks < n_k64; ++ks) {
    const int slot = ks & 1;
    if (ks + 1 < n_k64) issue_stage(ks + 1, slot ^ 1);
    if (ks + 1 < n_k64) cp_async_wait<1>(); else cp_async_wait<0>();
    __syncthreads();
    const uint8_t* sa_d = sA_s + slot * BM * BK;
    const uint8_t* sb_d = sB_s + slot * BN * BK;
    const uint8_t* ssa_d = sSa + slot * BM * 2;
    const uint8_t* ssb_d = sSb + slot * BN * 2;
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const uint32_t sfa0 = pack_sfa_1x(ssa_d[(wm * 32 + 0 + g) * 2 + kb], ssa_d[(wm * 32 + 8 + g) * 2 + kb], t);
      const uint32_t sfa1 = pack_sfa_1x(ssa_d[(wm * 32 + 16 + g) * 2 + kb], ssa_d[(wm * 32 + 24 + g) * 2 + kb], t);
      uint32_t af0[4], af1[4];
      ldmatrix_x4(af0, smem_u32(sa_d + swz_chunk<kCk>(wm * 32 + 0 + lm_r, kb * 2 + lm_c) * 16));
      ldmatrix_x4(af1, smem_u32(sa_d + swz_chunk<kCk>(wm * 32 + 16 + lm_r, kb * 2 + lm_c) * 16));
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bf[4];
        ldmatrix_x4(bf, smem_u32(sb_d + swz_chunk<kCk>(wn * 64 + np * 16 + lm_bn, kb * 2 + lm_bk) * 16));
        const uint32_t sfb0 = pack_sfb_1x(ssb_d[(wn * 64 + np * 16 + 0 + g) * 2 + kb], t);
        const uint32_t sfb1 = pack_sfb_1x(ssb_d[(wn * 64 + np * 16 + 8 + g) * 2 + kb], t);
        mma16832_mxfp8_ue8m0(d[0][np * 2 + 0], af0, bf[0], bf[1], sfa0, sfb0);
        mma16832_mxfp8_ue8m0(d[0][np * 2 + 1], af0, bf[2], bf[3], sfa0, sfb1);
        mma16832_mxfp8_ue8m0(d[1][np * 2 + 0], af1, bf[0], bf[1], sfa1, sfb0);
        mma16832_mxfp8_ue8m0(d[1][np * 2 + 1], af1, bf[2], bf[3], sfa1, sfb1);
      }
    }
    __syncthreads();
  }

  // Coalesced epilogue via dead sA_s (16 KiB linear [128, 128]) -> 16-byte uint4 stores!
  uint8_t* sOut = sA_s;
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int rl_l = wm * 32 + mt * 16 + g, rh_l = rl_l + 8;
    const int rlo = m0 + rl_l, rhi = m0 + rh_l;
    const bool vlo = (rlo < L), vhi = (rhi < L);
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int n32_idx = (n0 >> 5) + wn * 2 + hb;
      float aml = 0.f, amh = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u;
        aml = fmaxf(aml, fmaxf(fabsf(d[mt][j][0]), fabsf(d[mt][j][1])));
        amh = fmaxf(amh, fmaxf(fabsf(d[mt][j][2]), fabsf(d[mt][j][3])));
      }
      aml = quad_max(aml); amh = quad_max(amh);
      float invl = 0.f, invh = 0.f;
      const uint8_t sl = amax_to_ue8m0<TRACK_SAT>(aml, invl, sat_stats);
      const uint8_t sh = amax_to_ue8m0<TRACK_SAT>(amh, invh, sat_stats);
      if (t == 0 && n32_idx < n_n32) {
        if (vlo) sO[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = sl;
        if (vhi) sO[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = sh;
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u, cl = wn * 64 + j * 8 + 2 * t;
        const uint16_t ql = static_cast<uint16_t>(pack_e4m3x2(d[mt][j][0] * invl, d[mt][j][1] * invl));
        const uint16_t qh = static_cast<uint16_t>(pack_e4m3x2(d[mt][j][2] * invh, d[mt][j][3] * invh));
        if constexpr (TRACK_SAT) {
          if (sat_stats) {
            if (vlo && n0 + cl < L) {
              track_sat_elem(d[mt][j][0], invl, static_cast<uint8_t>(ql & 0xffu), sat_stats);
              if (n0 + cl + 1 < L) track_sat_elem(d[mt][j][1], invl, static_cast<uint8_t>(ql >> 8), sat_stats);
            }
            if (vhi && n0 + cl < L) {
              track_sat_elem(d[mt][j][2], invh, static_cast<uint8_t>(qh & 0xffu), sat_stats);
              if (n0 + cl + 1 < L) track_sat_elem(d[mt][j][3], invh, static_cast<uint8_t>(qh >> 8), sat_stats);
            }
          }
        }
        *reinterpret_cast<uint16_t*>(sOut + rl_l * 128 + cl) = ql;
        *reinterpret_cast<uint16_t*>(sOut + rh_l * 128 + cl) = qh;
      }
    }
  }
  __syncthreads();
  uint8_t* dst = O + static_cast<int64_t>(ch) * L * L;
  const bool fast_16b = ((L & 15) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
  for (int idx = tid; idx < BM * (BN / 16); idx += 256) {
    const int r = idx >> 3, c16 = (idx & 7) << 4;
    const int gr = m0 + r, gc = n0 + c16;
    if (gr < L && gc < L) {
      const uint4 v = *reinterpret_cast<const uint4*>(sOut + r * 128 + c16);
      if (fast_16b) *reinterpret_cast<uint4*>(dst + static_cast<int64_t>(gr) * L + gc) = v;
      else st_u4_safe(dst + static_cast<int64_t>(gr) * L + gc, v, L - gc);
    }
  }
#else
  (void)A;(void)B;(void)sA;(void)sB;(void)O;(void)sO;(void)L;(void)Lp64;(void)sat_stats;
#endif
}

template <bool TRACK_SAT = false>
__global__ void __launch_bounds__(128, 3) tm_mxfp8_ctr_fwd_64_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ sA, const uint8_t* __restrict__ sB,
    uint8_t* __restrict__ O, uint8_t* __restrict__ sO,
    int L, int Lp64, MxFp8SatStats* __restrict__ sat_stats = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  constexpr int BM = 64, BN = 64, BK = 64, kCk = 4;
  __shared__ __align__(16) uint8_t sA_s[2 * BM * BK];
  __shared__ __align__(16) uint8_t sB_s[2 * BN * BK];
  __shared__ uint8_t sSa[2 * BM * 2];
  __shared__ uint8_t sSb[2 * BN * 2];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, ch = blockIdx.z;
  const int n_k64 = Lp64 >> 6, n_k32 = Lp64 >> 5, n_n32 = (L + 31) >> 5;
  const int64_t ch_ab = static_cast<int64_t>(ch) * L * Lp64;
  const int64_t ch_sab = static_cast<int64_t>(ch) * L * n_k32;
  const uint8_t* Ap = A + ch_ab;
  const uint8_t* Bp = B + ch_ab;
  const uint8_t* sAp = sA + ch_sab;
  const uint8_t* sBp = sB + ch_sab;

  auto issue_stage = [&](int ks, int slot) {
    const int k0 = ks * BK;
    uint8_t* sa_d = sA_s + slot * BM * BK;
    uint8_t* sb_d = sB_s + slot * BN * BK;
    uint8_t* ssa_d = sSa + slot * BM * 2;
    uint8_t* ssb_d = sSb + slot * BN * 2;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 128, r = idx >> 2, c16 = (idx & 3) << 4;
      const int gm = m0 + r, gn = n0 + r, gk = k0 + c16;
      cp_async_16b_p(smem_u32(sa_d + swz_chunk<kCk>(r, c16 >> 4) * 16), Ap + static_cast<int64_t>(gm < L ? gm : 0) * Lp64 + gk, (gm < L) ? 16u : 0u);
      cp_async_16b_p(smem_u32(sb_d + swz_chunk<kCk>(r, c16 >> 4) * 16), Bp + static_cast<int64_t>(gn < L ? gn : 0) * Lp64 + gk, (gn < L) ? 16u : 0u);
    }
    const int r = tid >> 1, kb = tid & 1;
    ssa_d[r * 2 + kb] = (m0 + r < L) ? __ldg(sAp + static_cast<int64_t>(m0 + r) * n_k32 + ks * 2 + kb) : 127u;
    ssb_d[r * 2 + kb] = (n0 + r < L) ? __ldg(sBp + static_cast<int64_t>(n0 + r) * n_k32 + ks * 2 + kb) : 127u;
    cp_async_commit();
  };

  float d[8][4] = {};
  if (n_k64 > 0) issue_stage(0, 0);
  for (int ks = 0; ks < n_k64; ++ks) {
    const int slot = ks & 1;
    if (ks + 1 < n_k64) issue_stage(ks + 1, slot ^ 1);
    if (ks + 1 < n_k64) cp_async_wait<1>(); else cp_async_wait<0>();
    __syncthreads();
    const uint8_t* sa_d = sA_s + slot * BM * BK;
    const uint8_t* sb_d = sB_s + slot * BN * BK;
    const uint8_t* ssa_d = sSa + slot * BM * 2;
    const uint8_t* ssb_d = sSb + slot * BN * 2;
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(sa_d + swz_chunk<kCk>(warp * 16 + lm_r, kb * 2 + lm_c) * 16));
      const uint32_t sfa = pack_sfa_1x(ssa_d[(warp * 16 + g) * 2 + kb], ssa_d[(warp * 16 + g + 8) * 2 + kb], t);
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bf[4];
        ldmatrix_x4(bf, smem_u32(sb_d + swz_chunk<kCk>(np * 16 + lm_bn, kb * 2 + lm_bk) * 16));
        mma16832_mxfp8_ue8m0(d[np * 2 + 0], af, bf[0], bf[1], sfa, pack_sfb_1x(ssb_d[(np * 16 + 0 + g) * 2 + kb], t));
        mma16832_mxfp8_ue8m0(d[np * 2 + 1], af, bf[2], bf[3], sfa, pack_sfb_1x(ssb_d[(np * 16 + 8 + g) * 2 + kb], t));
      }
    }
    __syncthreads();
  }

  uint8_t* sOut = sA_s;
  const int rl_l = warp * 16 + g, rh_l = rl_l + 8;
  const int rlo = m0 + rl_l, rhi = m0 + rh_l;
  const bool vlo = (rlo < L), vhi = (rhi < L);
  #pragma unroll
  for (int hb = 0; hb < 2; ++hb) {
    const int n32_idx = (n0 >> 5) + hb;
    float aml = 0.f, amh = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = hb * 4 + u;
      aml = fmaxf(aml, fmaxf(fabsf(d[j][0]), fabsf(d[j][1])));
      amh = fmaxf(amh, fmaxf(fabsf(d[j][2]), fabsf(d[j][3])));
    }
    aml = quad_max(aml); amh = quad_max(amh);
    float invl = 0.f, invh = 0.f;
    const uint8_t sl = amax_to_ue8m0<TRACK_SAT>(aml, invl, sat_stats);
    const uint8_t sh = amax_to_ue8m0<TRACK_SAT>(amh, invh, sat_stats);
    if (t == 0 && n32_idx < n_n32) {
      if (vlo) sO[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = sl;
      if (vhi) sO[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = sh;
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = hb * 4 + u, cl = j * 8 + 2 * t;
      *reinterpret_cast<uint16_t*>(sOut + rl_l * 64 + cl) = static_cast<uint16_t>(pack_e4m3x2(d[j][0] * invl, d[j][1] * invl));
      *reinterpret_cast<uint16_t*>(sOut + rh_l * 64 + cl) = static_cast<uint16_t>(pack_e4m3x2(d[j][2] * invh, d[j][3] * invh));
    }
  }
  __syncthreads();
  uint8_t* dst = O + static_cast<int64_t>(ch) * L * L;
  const bool fast_16b = ((L & 15) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
  for (int idx = tid; idx < BM * (BN / 16); idx += 128) {
    const int r = idx >> 2, c16 = (idx & 3) << 4;
    const int gr = m0 + r, gc = n0 + c16;
    if (gr < L && gc < L) {
      const uint4 v = *reinterpret_cast<const uint4*>(sOut + r * 64 + c16);
      if (fast_16b) *reinterpret_cast<uint4*>(dst + static_cast<int64_t>(gr) * L + gc) = v;
      else st_u4_safe(dst + static_cast<int64_t>(gr) * L + gc, v, L - gc);
    }
  }
#else
  (void)A;(void)B;(void)sA;(void)sB;(void)O;(void)sO;(void)L;(void)Lp64;(void)sat_stats;
#endif
}

// ============================================================================
// 5C. TriMul Forward MXFP8 — Persistent K3 v2 (EXACT 49,664 B -> TRUE occ=2!)
//     Drops sSwo/sSwg to __ldg (saves 1 KiB -> fixes R1 occ=1 bug!!).
//     Vectorized uint4 (16 B!) 2D tri_q loads staged via dead sZ -> trans4x4_b8!
// ============================================================================
static constexpr size_t kSmemK3Pers = 16384u + 16384u + 8192u + 8192u + 256u + 256u;  // 49,664 B (TRUE occ=2!)

template <bool ADD_RES, bool HAS_DROP, bool TRACK_SAT = false>
__global__ void __launch_bounds__(256, 2) tm_mxfp8_k3_pers_kernel(
    const uint8_t* __restrict__ tri_q, const uint8_t* __restrict__ s_tri_u8,
    const bf* __restrict__ z, const uint8_t* __restrict__ wo3_q, const uint8_t* __restrict__ wg3_q,
    const uint8_t* __restrict__ swo3, const uint8_t* __restrict__ swg3,
    const float* __restrict__ eo, const float* __restrict__ eg,
    const float2* __restrict__ sti, const uint8_t* __restrict__ mask,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ out, float2* __restrict__ st_out,
    int L, int Lp64, float eps_out, MxFp8SatStats* __restrict__ sat_stats = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  extern __shared__ __align__(16) uint8_t k3p_raw[];
  uint8_t* sWo  = k3p_raw;                                  // 16,384 B
  uint8_t* sWg  = sWo + 16384;                              // 16,384 B
  uint8_t* sQ   = sWg + 16384;                              // 8,192 B
  uint8_t* sZ   = sQ + 8192;                                // 8,192 B (also stages raw tri_q!)
  uint8_t* sSq  = sZ + 8192;                                // 256 B
  uint8_t* sSz  = sSq + 256;                                // 256 B (total 49,664 B -> 2 CTAs/SM!)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;

  // Load wo3_q, wg3_q ONCE per CTA!
  const uint4* wo4 = reinterpret_cast<const uint4*>(wo3_q);
  const uint4* wg4 = reinterpret_cast<const uint4*>(wg3_q);
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 256) {
    const uint32_t off = swz_chunk<8>(idx >> 3, idx & 7) * 16;
    cp_async_16b(smem_u32(sWo + off), wo4 + idx);
    cp_async_16b(smem_u32(sWg + off), wg4 + idx);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int64_t T = static_cast<int64_t>(L) * L;
  const int n_k64 = Lp64 >> 6, n_n32 = (L + 31) >> 5;
  const int total_tasks = L * n_k64;
  const int m_strip = warp & 3, n_half = warp >> 2;
  const int r0_w = m_strip * 16, rlo = r0_w + g, rhi = rlo + 8;
  const bool fast_tri = ((L & 15) == 0) && ((reinterpret_cast<uintptr_t>(tri_q) & 15u) == 0u);

  for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    const int row_i = task / n_k64, ks = task - row_i * n_k64, j0 = ks * 64;
    const int64_t tok_i = static_cast<int64_t>(row_i) * L;
    const bool live_i = (!mask) || (mask[row_i] != 0u);

    // 1) Vectorized uint4 (16 B!) load of tri_q[128 ch, 64 j] into dead sZ (only 2 LDG.128/thr!)
    {
      const int c16 = (tid & 3) << 4, ch_b = tid >> 2;
      const int jc = j0 + c16;
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int ch = ch_b + it * 64;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (jc < L) {
          const uint8_t* gp = tri_q + static_cast<int64_t>(ch) * T + tok_i + jc;
          v = fast_tri ? *reinterpret_cast<const uint4*>(gp) : ld_u4_safe(gp, L - jc);
        }
        *reinterpret_cast<uint4*>(sZ + ch * 64 + c16) = v;
      }
    }
    __syncthreads();

    // 1b) In-SMEM trans4x4_b8: sZ[128 ch, 64 j] -> sQ[64 j, 128 ch] (zero bank conflict!)
    {
      const int c_g = tid & 15, r_g = tid >> 4;
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int ch0 = it * 64 + r_g * 4;
        uint32_t rv[4], cv[4];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr)
          rv[rr] = *reinterpret_cast<const uint32_t*>(sZ + (ch0 + rr) * 64 + c_g * 4);
        trans4x4_b8(rv[0], rv[1], rv[2], rv[3], cv[0], cv[1], cv[2], cv[3]);
        #pragma unroll
        for (int cc = 0; cc < 4; ++cc)
          *reinterpret_cast<uint32_t*>(sQ + swz_chunk<8>(c_g * 4 + cc, ch0 >> 4) * 16 + (ch0 & 12)) = cv[cc];
      }
    }
    __syncthreads();

    // 2) LN_out + quantize tri (in-place sQ -> sQ+sSq) and z -> sZ+sSz (8 warps = 8 rows/iter!)
    for (int r = warp; r < 64; r += 8) {
      const int jc = j0 + r;
      const bool vv = live_i && (jc < L) && ((!mask) || (mask[jc] != 0u));
      const int64_t tk = tok_i + (jc < L ? jc : 0);
      const int blk = lane >> 3, c_off = lane * 4;
      const int q_pos = swz_chunk<8>(r, c_off >> 4) * 16 + (c_off & 12);
      const uint32_t raw_q = *reinterpret_cast<const uint32_t*>(sQ + q_pos);
      const uint32_t raw_s = vv ? __ldg(reinterpret_cast<const uint32_t*>(
          s_tri_u8 + (static_cast<int64_t>(row_i) * n_n32 + (jc >> 5)) * 128 + c_off)) : 0x7F7F7F7Fu;
      float xv[4];
      unpack_e4m3x4_f4(raw_q, xv[0], xv[1], xv[2], xv[3]);
      if (vv) {
        xv[0] *= ue8m0_to_f32(static_cast<uint8_t>(raw_s & 0xffu));
        xv[1] *= ue8m0_to_f32(static_cast<uint8_t>((raw_s >> 8) & 0xffu));
        xv[2] *= ue8m0_to_f32(static_cast<uint8_t>((raw_s >> 16) & 0xffu));
        xv[3] *= ue8m0_to_f32(static_cast<uint8_t>((raw_s >> 24) & 0xffu));
      } else {
        xv[0] = xv[1] = xv[2] = xv[3] = 0.f;
      }
      const float mu = vv ? (warp_sum(xv[0] + xv[1] + xv[2] + xv[3]) * kInvCz) : 0.f;
      const float v2 = (xv[0]-mu)*(xv[0]-mu) + (xv[1]-mu)*(xv[1]-mu) + (xv[2]-mu)*(xv[2]-mu) + (xv[3]-mu)*(xv[3]-mu);
      const float rs = vv ? rsqrtf(warp_sum(v2) * kInvCz + eps_out) : 0.f;
      if (lane == 0 && st_out && jc < L)
        st_out[tk] = vv ? make_float2(mu, rs) : make_float2(0.f, rsqrtf(eps_out));
      xv[0] = vv ? (xv[0] - mu) * rs : 0.f; xv[1] = vv ? (xv[1] - mu) * rs : 0.f;
      xv[2] = vv ? (xv[2] - mu) * rs : 0.f; xv[3] = vv ? (xv[3] - mu) * rs : 0.f;
      float am = fmaxf(fmaxf(fabsf(xv[0]), fabsf(xv[1])), fmaxf(fabsf(xv[2]), fabsf(xv[3])));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      float inv = 0.f;
      const uint8_t sc_q = amax_to_ue8m0<TRACK_SAT>(am, inv, sat_stats);
      if ((lane & 7) == 0) sSq[r * 4 + blk] = sc_q;
      *reinterpret_cast<uint32_t*>(sQ + q_pos) = pack_e4m3x4(xv[0]*inv, xv[1]*inv, xv[2]*inv, xv[3]*inv);

      const float2 si = vv ? __ldg(sti + tk) : make_float2(0.f, 0.f);
      const uint2 zp = vv ? __ldg(reinterpret_cast<const uint2*>(z + tk * kCz) + lane) : make_uint2(0u, 0u);
      const float z0 = vv ? (bf16_lo(zp.x) - si.x) * si.y : 0.f;
      const float z1 = vv ? (bf16_hi(zp.x) - si.x) * si.y : 0.f;
      const float z2 = vv ? (bf16_lo(zp.y) - si.x) * si.y : 0.f;
      const float z3 = vv ? (bf16_hi(zp.y) - si.x) * si.y : 0.f;
      float az = fmaxf(fmaxf(fabsf(z0), fabsf(z1)), fmaxf(fabsf(z2), fabsf(z3)));
      az = fmaxf(az, __shfl_xor_sync(0xffffffffu, az, 4));
      az = fmaxf(az, __shfl_xor_sync(0xffffffffu, az, 2));
      az = fmaxf(az, __shfl_xor_sync(0xffffffffu, az, 1));
      float invz = 0.f;
      const uint8_t sc_z = amax_to_ue8m0<TRACK_SAT>(az, invz, sat_stats);
      if ((lane & 7) == 0) sSz[r * 4 + blk] = sc_z;
      *reinterpret_cast<uint32_t*>(sZ + q_pos) = pack_e4m3x4(z0*invz, z1*invz, z2*invz, z3*invz);
    }
    __syncthreads();

    // 3) 8 warps compute 64 tok x 128 ch (4 np per warp!) using resident sWo/sWg!
    const int jlo = j0 + rlo, jhi = j0 + rhi;
    const bool vlo = live_i && (jlo < L) && ((!mask) || (mask[jlo] != 0u));
    const bool vhi = live_i && (jhi < L) && ((!mask) || (mask[jhi] != 0u));
    const uint32_t sq_lo4 = *reinterpret_cast<const uint32_t*>(sSq + rlo * 4);
    const uint32_t sq_hi4 = *reinterpret_cast<const uint32_t*>(sSq + rhi * 4);
    const uint32_t sz_lo4 = *reinterpret_cast<const uint32_t*>(sSz + rlo * 4);
    const uint32_t sz_hi4 = *reinterpret_cast<const uint32_t*>(sSz + rhi * 4);
    #pragma unroll 1
    for (int u = 0; u < 4; ++u) {
      const int np = n_half * 4 + u;
      float ap0[4] = {}, ap1[4] = {}, ag0[4] = {}, ag1[4] = {};
      #pragma unroll
      for (int k32 = 0; k32 < 4; ++k32) {
        uint32_t aq[4], az[4], bo[4], bg[4];
        ldmatrix_x4(aq, smem_u32(sQ + swz_chunk<8>(r0_w + lm_r, k32 * 2 + lm_c) * 16));
        ldmatrix_x4(az, smem_u32(sZ + swz_chunk<8>(r0_w + lm_r, k32 * 2 + lm_c) * 16));
        ldmatrix_x4(bo, smem_u32(sWo + swz_chunk<8>(np * 16 + lm_bn, k32 * 2 + lm_bk) * 16));
        ldmatrix_x4(bg, smem_u32(sWg + swz_chunk<8>(np * 16 + lm_bn, k32 * 2 + lm_bk) * 16));
        const uint32_t sfq = pack_sfa_u32_byte(sq_lo4, sq_hi4, k32, t);
        const uint32_t sfz = pack_sfa_u32_byte(sz_lo4, sz_hi4, k32, t);
        const uint32_t swo_r0 = __ldg(reinterpret_cast<const uint32_t*>(swo3) + np * 16 + 0 + g);
        const uint32_t swo_r1 = __ldg(reinterpret_cast<const uint32_t*>(swo3) + np * 16 + 8 + g);
        const uint32_t swg_r0 = __ldg(reinterpret_cast<const uint32_t*>(swg3) + np * 16 + 0 + g);
        const uint32_t swg_r1 = __ldg(reinterpret_cast<const uint32_t*>(swg3) + np * 16 + 8 + g);
        mma16832_mxfp8_ue8m0(ap0, aq, bo[0], bo[1], sfq, pack_sfb_u32_byte(swo_r0, k32));
        mma16832_mxfp8_ue8m0(ap1, aq, bo[2], bo[3], sfq, pack_sfb_u32_byte(swo_r1, k32));
        mma16832_mxfp8_ue8m0(ag0, az, bg[0], bg[1], sfz, pack_sfb_u32_byte(swg_r0, k32));
        mma16832_mxfp8_ue8m0(ag1, az, bg[2], bg[3], sfz, pack_sfb_u32_byte(swg_r1, k32));
      }
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int col = np * 16 + sub * 8 + 2 * t;
        const float2 veo = __ldg(reinterpret_cast<const float2*>(eo + col));
        const float2 veg = __ldg(reinterpret_cast<const float2*>(eg + col));
        const float p0 = (sub ? ap1[0] : ap0[0]) + veo.x, p1 = (sub ? ap1[1] : ap0[1]) + veo.y;
        const float p2 = (sub ? ap1[2] : ap0[2]) + veo.x, p3 = (sub ? ap1[3] : ap0[3]) + veo.y;
        const float g0 = (sub ? ag1[0] : ag0[0]) + veg.x, g1 = (sub ? ag1[1] : ag0[1]) + veg.y;
        const float g2 = (sub ? ag1[2] : ag0[2]) + veg.x, g3 = (sub ? ag1[3] : ag0[3]) + veg.y;
        float o0 = vlo ? fmaf(p0, tanh_approx(g0), p0) : 0.f;
        float o1 = vlo ? fmaf(p1, tanh_approx(g1), p1) : 0.f;
        float o2 = vhi ? fmaf(p2, tanh_approx(g2), p2) : 0.f;
        float o3 = vhi ? fmaf(p3, tanh_approx(g3), p3) : 0.f;
        if constexpr (HAS_DROP) {
          const float inv_kr = (keep_u8 && kr_ptr) ? rcp_approx(__ldg(kr_ptr)) : 1.0f;
          if (vlo) { o0 *= keep_u8[jlo * kCz + col] ? inv_kr : 0.f; o1 *= keep_u8[jlo * kCz + col + 1] ? inv_kr : 0.f; }
          if (vhi) { o2 *= keep_u8[jhi * kCz + col] ? inv_kr : 0.f; o3 *= keep_u8[jhi * kCz + col + 1] ? inv_kr : 0.f; }
        }
        if constexpr (ADD_RES) {
          if (vlo) {
            const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(z + (tok_i + jlo) * kCz + col));
            o0 += bf16_lo(rv); o1 += bf16_hi(rv);
          }
          if (vhi) {
            const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(z + (tok_i + jhi) * kCz + col));
            o2 += bf16_lo(rv); o3 += bf16_hi(rv);
          }
        }
        if (jlo < L) *reinterpret_cast<uint32_t*>(out + (tok_i + jlo) * kCz + col) = vlo ? pack_bf16x2(o0, o1) : 0u;
        if (jhi < L) *reinterpret_cast<uint32_t*>(out + (tok_i + jhi) * kCz + col) = vhi ? pack_bf16x2(o2, o3) : 0u;
      }
    }
    __syncthreads();
  }
#else
  (void)tri_q;(void)s_tri_u8;(void)z;(void)wo3_q;(void)wg3_q;(void)swo3;(void)swg3;(void)eo;(void)eg;
  (void)sti;(void)mask;(void)keep_u8;(void)kr_ptr;(void)out;(void)st_out;(void)L;(void)Lp64;(void)eps_out;(void)sat_stats;
#endif
}

// ============================================================================
// 6A. TriMul Backward MXFP8 — Persistent B1 (ALL 64 KiB 4-matrix weights in SMEM!)
//     16 warps (512 thr, 1 CTA/SM, 94,208 B <= 99 KiB), xn_o kept in 16 FP32 regs
//     (ZERO 2nd tri_q global read!), coalesced uint2 dt_q stores!
// ============================================================================
static constexpr size_t kSmemB1Pers = 65536u + 8192u + 8192u + 8192u + 3584u + 512u;  // 94,208 B

template <bool HAS_DROP, bool TRACK_SAT = false>
__global__ void __launch_bounds__(512, 1) tm_mxfp8_b1_pers_kernel(
    const bf* __restrict__ dy, const bf* __restrict__ z,
    const uint8_t* __restrict__ tri_q, const uint8_t* __restrict__ s_tri_u8,
    const uint8_t* __restrict__ wo3_q, const uint8_t* __restrict__ wg3_q,
    const uint8_t* __restrict__ wo_t_q, const uint8_t* __restrict__ wg_raw_t_q,
    const uint8_t* __restrict__ swo3, const uint8_t* __restrict__ swg3,
    const uint8_t* __restrict__ swo_t, const uint8_t* __restrict__ swg_raw_t,
    const float* __restrict__ eo, const float* __restrict__ eg,
    const float* __restrict__ go,
    const float2* __restrict__ st_in, const float2* __restrict__ st_out,
    const uint8_t* __restrict__ mask, const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    uint8_t* __restrict__ dt_q, uint8_t* __restrict__ s_dt_u8, bf* __restrict__ dxn_g,
    int L, int Lp64, int n_k32, MxFp8SatStats* __restrict__ sat_stats = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  extern __shared__ __align__(16) uint8_t b1p_raw[];
  uint8_t* sWo  = b1p_raw;                                  // 16,384 B
  uint8_t* sWg  = sWo + 16384;                              // 16,384 B
  uint8_t* sWoT = sWg + 16384;                              // 16,384 B
  uint8_t* sWgT = sWoT + 16384;                             // 16,384 B
  uint8_t* sQ   = sWgT + 16384;                             // 8,192 B (contiguous w/ sZ -> 16 KiB sDtn!)
  uint8_t* sZ   = sQ + 8192;                                // 8,192 B
  uint8_t* sDt  = sZ + 8192;                                // 8,192 B (uint8_t [64, 128] / trans scratch)
  uint32_t* sSwo = reinterpret_cast<uint32_t*>(sDt + 8192); // 512 B
  uint32_t* sSwg = sSwo + 128;                              // 512 B
  uint32_t* sSwot = sSwg + 128;                             // 512 B
  uint32_t* sSwgt = sSwot + 128;                            // 512 B
  float* sEo = reinterpret_cast<float*>(sSwgt + 128);       // 512 B
  float* sEg = sEo + 128;                                   // 512 B
  float* sGo = sEg + 128;                                   // 512 B
  uint8_t* sSq = reinterpret_cast<uint8_t*>(sGo + 128);     // 256 B
  uint8_t* sSz = sSq + 256;                                 // 256 B (total 94,208 B)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;

  // Load ALL 4 matrices + scales + biases ONCE per SM!
  const uint4* wo4 = reinterpret_cast<const uint4*>(wo3_q);
  const uint4* wg4 = reinterpret_cast<const uint4*>(wg3_q);
  const uint4* wot4 = reinterpret_cast<const uint4*>(wo_t_q);
  const uint4* wgt4 = reinterpret_cast<const uint4*>(wg_raw_t_q);
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 512) {
    const uint32_t off = swz_chunk<8>(idx >> 3, idx & 7) * 16;
    cp_async_16b(smem_u32(sWo + off), wo4 + idx);
    cp_async_16b(smem_u32(sWg + off), wg4 + idx);
    cp_async_16b(smem_u32(sWoT + off), wot4 + idx);
    cp_async_16b(smem_u32(sWgT + off), wgt4 + idx);
  }
  cp_async_commit();
  if (tid < 128) {
    sSwo[tid] = __ldg(reinterpret_cast<const uint32_t*>(swo3) + tid);
    sSwg[tid] = __ldg(reinterpret_cast<const uint32_t*>(swg3) + tid);
    sSwot[tid] = __ldg(reinterpret_cast<const uint32_t*>(swo_t) + tid);
    sSwgt[tid] = __ldg(reinterpret_cast<const uint32_t*>(swg_raw_t) + tid);
    sEo[tid] = __ldg(eo + tid);
    sEg[tid] = __ldg(eg + tid);
    sGo[tid] = __ldg(go + tid);
  }
  cp_async_wait<0>();
  __syncthreads();

  const int n_k64 = Lp64 >> 6, n_n32 = (L + 31) >> 5;
  const int total_tasks = L * n_k64;
  const int m_strip = warp & 3, n_q = warp >> 2;  // 4 m-strips x 4 n-quarters (32 cols each!)

  for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    const int row_i = task / n_k64, ks = task - row_i * n_k64, j0 = ks * 64;
    const bool live_i = (!mask) || (mask[row_i] != 0u);

    // 1) Vectorized uint4 (16 B!) load of tri_q[128 ch, 64 j] into dead sZ (512 thr = 1 LDG.128/thr!)
    {
      const int64_t T = static_cast<int64_t>(L) * L;
      const int64_t tok_i = static_cast<int64_t>(row_i) * L;
      const bool fast_tri = ((L & 15) == 0) && ((reinterpret_cast<uintptr_t>(tri_q) & 15u) == 0u);
      const int c16 = (tid & 3) << 4, ch = tid >> 2;
      const int jc = j0 + c16;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (jc < L) {
        const uint8_t* gp = tri_q + static_cast<int64_t>(ch) * T + tok_i + jc;
        v = fast_tri ? *reinterpret_cast<const uint4*>(gp) : ld_u4_safe(gp, L - jc);
      }
      *reinterpret_cast<uint4*>(sZ + ch * 64 + c16) = v;
    }
    __syncthreads();
    {
      const int it = tid >> 8, t256 = tid & 255;
      const int c_g = t256 & 15, r_g = t256 >> 4, ch0 = it * 64 + r_g * 4;
      uint32_t rv[4], cv[4];
      #pragma unroll
      for (int rr = 0; rr < 4; ++rr)
        rv[rr] = *reinterpret_cast<const uint32_t*>(sZ + (ch0 + rr) * 64 + c_g * 4);
      trans4x4_b8(rv[0], rv[1], rv[2], rv[3], cv[0], cv[1], cv[2], cv[3]);
      #pragma unroll
      for (int cc = 0; cc < 4; ++cc)
        *reinterpret_cast<uint32_t*>(sQ + swz_chunk<8>(c_g * 4 + cc, ch0 >> 4) * 16 + (ch0 & 12)) = cv[cc];
    }
    __syncthreads();

    // 2) Normalize tri_q -> sQ+sSq AND keep xn_o in 16 FP32 regs (NO 2nd tri_q read!) + z -> sZ+sSz
    float xn_keep[4][4];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int r = warp + ri * 16;
      const int jc = j0 + r;
      const bool vv = live_i && (jc < L) && ((!mask) || (mask[jc] != 0u));
      const int64_t tk = static_cast<int64_t>(row_i) * L + (jc < L ? jc : 0);
      const float2 so = vv ? __ldg(st_out + tk) : make_float2(0.f, 0.f);
      const float2 si = vv ? __ldg(st_in + tk) : make_float2(0.f, 0.f);
      const int blk = lane >> 3, c_off = lane * 4;
      const int q_pos = swz_chunk<8>(r, c_off >> 4) * 16 + (c_off & 12);
      const uint32_t raw_q = *reinterpret_cast<const uint32_t*>(sQ + q_pos);
      const uint32_t raw_s = vv ? __ldg(reinterpret_cast<const uint32_t*>(
          s_tri_u8 + (static_cast<int64_t>(row_i) * n_n32 + (jc >> 5)) * 128 + c_off)) : 0x7F7F7F7Fu;
      float qv[4];
      unpack_e4m3x4_f4(raw_q, qv[0], qv[1], qv[2], qv[3]);
      if (vv) {
        qv[0] = (qv[0] * ue8m0_to_f32(static_cast<uint8_t>(raw_s & 0xffu)) - so.x) * so.y;
        qv[1] = (qv[1] * ue8m0_to_f32(static_cast<uint8_t>((raw_s >> 8) & 0xffu)) - so.x) * so.y;
        qv[2] = (qv[2] * ue8m0_to_f32(static_cast<uint8_t>((raw_s >> 16) & 0xffu)) - so.x) * so.y;
        qv[3] = (qv[3] * ue8m0_to_f32(static_cast<uint8_t>((raw_s >> 24) & 0xffu)) - so.x) * so.y;
      } else {
        qv[0] = qv[1] = qv[2] = qv[3] = 0.f;
      }
      xn_keep[ri][0] = qv[0]; xn_keep[ri][1] = qv[1]; xn_keep[ri][2] = qv[2]; xn_keep[ri][3] = qv[3];
      float am = fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3])));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      float inv = 0.f;
      const uint8_t sc_q = amax_to_ue8m0<TRACK_SAT>(am, inv, sat_stats);
      if ((lane & 7) == 0) sSq[r * 4 + blk] = sc_q;
      *reinterpret_cast<uint32_t*>(sQ + q_pos) = pack_e4m3x4(qv[0]*inv, qv[1]*inv, qv[2]*inv, qv[3]*inv);

      const uint2 zp = vv ? __ldg(reinterpret_cast<const uint2*>(z + tk * kCz) + lane) : make_uint2(0u, 0u);
      const float z0 = vv ? (bf16_lo(zp.x) - si.x) * si.y : 0.f;
      const float z1 = vv ? (bf16_hi(zp.x) - si.x) * si.y : 0.f;
      const float z2 = vv ? (bf16_lo(zp.y) - si.x) * si.y : 0.f;
      const float z3 = vv ? (bf16_hi(zp.y) - si.x) * si.y : 0.f;
      float az = fmaxf(fmaxf(fabsf(z0), fabsf(z1)), fmaxf(fabsf(z2), fabsf(z3)));
      az = fmaxf(az, __shfl_xor_sync(0xffffffffu, az, 4));
      az = fmaxf(az, __shfl_xor_sync(0xffffffffu, az, 2));
      az = fmaxf(az, __shfl_xor_sync(0xffffffffu, az, 1));
      float invz = 0.f;
      const uint8_t sc_z = amax_to_ue8m0<TRACK_SAT>(az, invz, sat_stats);
      if ((lane & 7) == 0) sSz[r * 4 + blk] = sc_z;
      *reinterpret_cast<uint32_t*>(sZ + q_pos) = pack_e4m3x4(z0*invz, z1*invz, z2*invz, z3*invz);
    }
    __syncthreads();

    // 3) Pass 1: Each warp computes 1 n_q (32 cols = 1 exact k32 block!) of dp_q and dg_q!
    const int r0_w = m_strip * 16, rlo = r0_w + g, rhi = rlo + 8;
    const int64_t tok_i = static_cast<int64_t>(row_i) * L;
    const int jlo = j0 + rlo, jhi = j0 + rhi;
    const bool vlo = live_i && (jlo < L) && ((!mask) || (mask[jlo] != 0u));
    const bool vhi = live_i && (jhi < L) && ((!mask) || (mask[jhi] != 0u));

    uint32_t dp_l0, dp_l1, dp_h0, dp_h1, dg_l0, dg_l1, dg_h0, dg_h1;
    {
      // Compile-time unrolled u=0,1 with split aq/bo vs az/bg scopes and on-demand sSq/sSz loads -> 0 B stack/spills!
      float am_pl = 0.f, am_ph = 0.f, am_gl = 0.f, am_gh = 0.f;
      float p0_l0, p0_l1, p0_h0, p0_h1, p1_l0, p1_l1, p1_h0, p1_h1;
      float p2_l0, p2_l1, p2_h0, p2_h1, p3_l0, p3_l1, p3_h0, p3_h1;
      float g0_l0, g0_l1, g0_h0, g0_h1, g1_l0, g1_l1, g1_h0, g1_h1;
      float g2_l0, g2_l1, g2_h0, g2_h1, g3_l0, g3_l1, g3_h0, g3_h1;
      auto eval_u = [&](int np,
                        float& o0_l0, float& o0_l1, float& o0_h0, float& o0_h1,
                        float& o1_l0, float& o1_l1, float& o1_h0, float& o1_h1,
                        float& og0_l0, float& og0_l1, float& og0_h0, float& og0_h1,
                        float& og1_l0, float& og1_l1, float& og1_h0, float& og1_h1) __attribute__((always_inline)) {
        float ap0[4] = {}, ap1[4] = {};
        {
          const uint32_t sq_lo4 = *reinterpret_cast<const uint32_t*>(sSq + rlo * 4);
          const uint32_t sq_hi4 = *reinterpret_cast<const uint32_t*>(sSq + rhi * 4);
          const uint32_t swo_r0 = sSwo[np * 16 + 0 + g], swo_r1 = sSwo[np * 16 + 8 + g];
          #pragma unroll
          for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t aq[4], bo[4];
            ldmatrix_x4(aq, smem_u32(sQ + swz_chunk<8>(r0_w + lm_r, k32 * 2 + lm_c) * 16));
            ldmatrix_x4(bo, smem_u32(sWo + swz_chunk<8>(np * 16 + lm_bn, k32 * 2 + lm_bk) * 16));
            const uint32_t sfq = pack_sfa_u32_byte(sq_lo4, sq_hi4, k32, t);
            mma16832_mxfp8_ue8m0(ap0, aq, bo[0], bo[1], sfq, pack_sfb_u32_byte(swo_r0, k32));
            mma16832_mxfp8_ue8m0(ap1, aq, bo[2], bo[3], sfq, pack_sfb_u32_byte(swo_r1, k32));
          }
        }
        float ag0[4] = {}, ag1[4] = {};
        {
          const uint32_t sz_lo4 = *reinterpret_cast<const uint32_t*>(sSz + rlo * 4);
          const uint32_t sz_hi4 = *reinterpret_cast<const uint32_t*>(sSz + rhi * 4);
          const uint32_t swg_r0 = sSwg[np * 16 + 0 + g], swg_r1 = sSwg[np * 16 + 8 + g];
          #pragma unroll
          for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t az[4], bg[4];
            ldmatrix_x4(az, smem_u32(sZ + swz_chunk<8>(r0_w + lm_r, k32 * 2 + lm_c) * 16));
            ldmatrix_x4(bg, smem_u32(sWg + swz_chunk<8>(np * 16 + lm_bn, k32 * 2 + lm_bk) * 16));
            const uint32_t sfz = pack_sfa_u32_byte(sz_lo4, sz_hi4, k32, t);
            mma16832_mxfp8_ue8m0(ag0, az, bg[0], bg[1], sfz, pack_sfb_u32_byte(swg_r0, k32));
            mma16832_mxfp8_ue8m0(ag1, az, bg[2], bg[3], sfz, pack_sfb_u32_byte(swg_r1, k32));
          }
        }
        auto eval_sub = [&](int sub, const float (&ap)[4], const float (&ag)[4],
                            float& p_l0, float& p_l1, float& p_h0, float& p_h1,
                            float& g_l0, float& g_l1, float& g_h0, float& g_h1) __attribute__((always_inline)) {
          const int col = np * 16 + sub * 8 + 2 * t;
          const float2 veo = *reinterpret_cast<const float2*>(sEo + col);
          const float2 veg = *reinterpret_cast<const float2*>(sEg + col);
          const int64_t row_lo_g = tok_i + (j0 + rlo);
          const int64_t row_hi_g = tok_i + (j0 + rhi);
          const uint32_t yyl = vlo ? __ldg(reinterpret_cast<const uint32_t*>(dy + row_lo_g * kCz + col)) : 0u;
          const uint32_t yyh = vhi ? __ldg(reinterpret_cast<const uint32_t*>(dy + row_hi_g * kCz + col)) : 0u;
          float yl0 = bf16_lo(yyl), yl1 = bf16_hi(yyl), yh0 = bf16_lo(yyh), yh1 = bf16_hi(yyh);
          if constexpr (HAS_DROP) {
            const float inv_kr = (keep_u8 && kr_ptr) ? rcp_approx(__ldg(kr_ptr)) : 1.0f;
            if (vlo) { yl0 *= keep_u8[(j0 + rlo) * kCz + col] ? inv_kr : 0.f; yl1 *= keep_u8[(j0 + rlo) * kCz + col + 1] ? inv_kr : 0.f; }
            if (vhi) { yh0 *= keep_u8[(j0 + rhi) * kCz + col] ? inv_kr : 0.f; yh1 *= keep_u8[(j0 + rhi) * kCz + col + 1] ? inv_kr : 0.f; }
          }
          const float p0 = ap[0] + veo.x, p1 = ap[1] + veo.y, p2 = ap[2] + veo.x, p3 = ap[3] + veo.y;
          const float g0 = ag[0] + veg.x, g1 = ag[1] + veg.y, g2 = ag[2] + veg.x, g3 = ag[3] + veg.y;
          const float s0 = fmaf(0.5f, tanh_approx(g0), 0.5f), s1 = fmaf(0.5f, tanh_approx(g1), 0.5f);
          const float s2 = fmaf(0.5f, tanh_approx(g2), 0.5f), s3 = fmaf(0.5f, tanh_approx(g3), 0.5f);
          p_l0 = yl0 * s0; p_l1 = yl1 * s1; p_h0 = yh0 * s2; p_h1 = yh1 * s3;
          g_l0 = yl0 * (2.f * p0 * s0 * (1.f - s0)); g_l1 = yl1 * (2.f * p1 * s1 * (1.f - s1));
          g_h0 = yh0 * (2.f * p2 * s2 * (1.f - s2)); g_h1 = yh1 * (2.f * p3 * s3 * (1.f - s3));
          am_pl = fmaxf(am_pl, fmaxf(fabsf(p_l0), fabsf(p_l1)));
          am_ph = fmaxf(am_ph, fmaxf(fabsf(p_h0), fabsf(p_h1)));
          am_gl = fmaxf(am_gl, fmaxf(fabsf(g_l0), fabsf(g_l1)));
          am_gh = fmaxf(am_gh, fmaxf(fabsf(g_h0), fabsf(g_h1)));
        };
        eval_sub(0, ap0, ag0, o0_l0, o0_l1, o0_h0, o0_h1, og0_l0, og0_l1, og0_h0, og0_h1);
        eval_sub(1, ap1, ag1, o1_l0, o1_l1, o1_h0, o1_h1, og1_l0, og1_l1, og1_h0, og1_h1);
      };
      eval_u(n_q * 2 + 0, p0_l0, p0_l1, p0_h0, p0_h1, p1_l0, p1_l1, p1_h0, p1_h1,
                          g0_l0, g0_l1, g0_h0, g0_h1, g1_l0, g1_l1, g1_h0, g1_h1);
      eval_u(n_q * 2 + 1, p2_l0, p2_l1, p2_h0, p2_h1, p3_l0, p3_l1, p3_h0, p3_h1,
                          g2_l0, g2_l1, g2_h0, g2_h1, g3_l0, g3_l1, g3_h0, g3_h1);
      am_pl = quad_max(am_pl); am_ph = quad_max(am_ph);
      am_gl = quad_max(am_gl); am_gh = quad_max(am_gh);
      float ipl = 0.f, iph = 0.f, igl = 0.f, igh = 0.f;
      const uint8_t b_pl = amax_to_ue8m0<TRACK_SAT>(am_pl, ipl, sat_stats);
      const uint8_t b_ph = amax_to_ue8m0<TRACK_SAT>(am_ph, iph, sat_stats);
      const uint8_t b_gl = amax_to_ue8m0<TRACK_SAT>(am_gl, igl, sat_stats);
      const uint8_t b_gh = amax_to_ue8m0<TRACK_SAT>(am_gh, igh, sat_stats);
      // Warps sharing m_strip read the same 4-byte sSq/sSz words in Pass 1; sync before overwriting.
      __syncthreads();
      if (t == 0) {
        sSq[rlo * 4 + n_q] = b_pl; sSq[rhi * 4 + n_q] = b_ph;
        sSz[rlo * 4 + n_q] = b_gl; sSz[rhi * 4 + n_q] = b_gh;
      }
      dp_l0 = (pack_e4m3x2(p0_l0*ipl, p0_l1*ipl) & 0xffffu) | (pack_e4m3x2(p1_l0*ipl, p1_l1*ipl) << 16);
      dp_l1 = (pack_e4m3x2(p2_l0*ipl, p2_l1*ipl) & 0xffffu) | (pack_e4m3x2(p3_l0*ipl, p3_l1*ipl) << 16);
      dp_h0 = (pack_e4m3x2(p0_h0*iph, p0_h1*iph) & 0xffffu) | (pack_e4m3x2(p1_h0*iph, p1_h1*iph) << 16);
      dp_h1 = (pack_e4m3x2(p2_h0*iph, p2_h1*iph) & 0xffffu) | (pack_e4m3x2(p3_h0*iph, p3_h1*iph) << 16);
      dg_l0 = (pack_e4m3x2(g0_l0*igl, g0_l1*igl) & 0xffffu) | (pack_e4m3x2(g1_l0*igl, g1_l1*igl) << 16);
      dg_l1 = (pack_e4m3x2(g2_l0*igl, g2_l1*igl) & 0xffffu) | (pack_e4m3x2(g3_l0*igl, g3_l1*igl) << 16);
      dg_h0 = (pack_e4m3x2(g0_h0*igh, g0_h1*igh) & 0xffffu) | (pack_e4m3x2(g1_h0*igh, g1_h1*igh) << 16);
      dg_h1 = (pack_e4m3x2(g2_h0*igh, g2_h1*igh) & 0xffffu) | (pack_e4m3x2(g3_h0*igh, g3_h1*igh) << 16);
    }
    __syncthreads();

    #pragma unroll
    for (int jl = 0; jl < 4; ++jl) {
      const int c = n_q * 32 + jl * 8 + 2 * t;
      const uint16_t dpl = static_cast<uint16_t>((jl < 2 ? dp_l0 : dp_l1) >> ((jl & 1) * 16));
      const uint16_t dph = static_cast<uint16_t>((jl < 2 ? dp_h0 : dp_h1) >> ((jl & 1) * 16));
      const uint16_t dgl = static_cast<uint16_t>((jl < 2 ? dg_l0 : dg_l1) >> ((jl & 1) * 16));
      const uint16_t dgh = static_cast<uint16_t>((jl < 2 ? dg_h0 : dg_h1) >> ((jl & 1) * 16));
      *reinterpret_cast<uint16_t*>(sQ + swz_chunk<8>(rlo, c >> 4) * 16 + (c & 14)) = dpl;
      *reinterpret_cast<uint16_t*>(sQ + swz_chunk<8>(rhi, c >> 4) * 16 + (c & 14)) = dph;
      *reinterpret_cast<uint16_t*>(sZ + swz_chunk<8>(rlo, c >> 4) * 16 + (c & 14)) = dgl;
      *reinterpret_cast<uint16_t*>(sZ + swz_chunk<8>(rhi, c >> 4) * 16 + (c & 14)) = dgh;
    }
    __syncthreads();

    // 4) Pass 2: Compute dtn (packed directly as bf16x2 -> 8 regs instead of 16, 0 B spills!) & dxn_g
    uint32_t dtn_pk[4][2];
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int np = n_q * 2 + u;
      float ap0[4] = {}, ap1[4] = {};
      {
        const uint32_t sdp_lr = *reinterpret_cast<const uint32_t*>(sSq + rlo * 4);
        const uint32_t sdp_hr = *reinterpret_cast<const uint32_t*>(sSq + rhi * 4);
        const uint32_t swo_r0 = sSwot[np * 16 + 0 + g], swo_r1 = sSwot[np * 16 + 8 + g];
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t aq[4], bo[4];
          ldmatrix_x4(aq, smem_u32(sQ + swz_chunk<8>(r0_w + lm_r, k32 * 2 + lm_c) * 16));
          ldmatrix_x4(bo, smem_u32(sWoT + swz_chunk<8>(np * 16 + lm_bn, k32 * 2 + lm_bk) * 16));
          const uint32_t sfp = pack_sfa_u32_byte(sdp_lr, sdp_hr, k32, t);
          mma16832_mxfp8_ue8m0(ap0, aq, bo[0], bo[1], sfp, pack_sfb_u32_byte(swo_r0, k32));
          mma16832_mxfp8_ue8m0(ap1, aq, bo[2], bo[3], sfp, pack_sfb_u32_byte(swo_r1, k32));
        }
      }
      float ag0[4] = {}, ag1[4] = {};
      {
        const uint32_t sdg_lr = *reinterpret_cast<const uint32_t*>(sSz + rlo * 4);
        const uint32_t sdg_hr = *reinterpret_cast<const uint32_t*>(sSz + rhi * 4);
        const uint32_t swg_r0 = sSwgt[np * 16 + 0 + g], swg_r1 = sSwgt[np * 16 + 8 + g];
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t az[4], bg[4];
          ldmatrix_x4(az, smem_u32(sZ + swz_chunk<8>(r0_w + lm_r, k32 * 2 + lm_c) * 16));
          ldmatrix_x4(bg, smem_u32(sWgT + swz_chunk<8>(np * 16 + lm_bn, k32 * 2 + lm_bk) * 16));
          const uint32_t sfg = pack_sfa_u32_byte(sdg_lr, sdg_hr, k32, t);
          mma16832_mxfp8_ue8m0(ag0, az, bg[0], bg[1], sfg, pack_sfb_u32_byte(swg_r0, k32));
          mma16832_mxfp8_ue8m0(ag1, az, bg[2], bg[3], sfg, pack_sfb_u32_byte(swg_r1, k32));
        }
      }
      dtn_pk[u * 2 + 0][0] = pack_bf16x2(ap0[0], ap0[1]);
      dtn_pk[u * 2 + 0][1] = pack_bf16x2(ap0[2], ap0[3]);
      dtn_pk[u * 2 + 1][0] = pack_bf16x2(ap1[0], ap1[1]);
      dtn_pk[u * 2 + 1][1] = pack_bf16x2(ap1[2], ap1[3]);
      const int c0 = np * 16 + 2 * t, c1 = c0 + 8;
      if (jlo < L) {
        *reinterpret_cast<uint32_t*>(dxn_g + (tok_i + jlo) * kCz + c0) = vlo ? pack_bf16x2(ag0[0], ag0[1]) : 0u;
        *reinterpret_cast<uint32_t*>(dxn_g + (tok_i + jlo) * kCz + c1) = vlo ? pack_bf16x2(ag1[0], ag1[1]) : 0u;
      }
      if (jhi < L) {
        *reinterpret_cast<uint32_t*>(dxn_g + (tok_i + jhi) * kCz + c0) = vhi ? pack_bf16x2(ag0[2], ag0[3]) : 0u;
        *reinterpret_cast<uint32_t*>(dxn_g + (tok_i + jhi) * kCz + c1) = vhi ? pack_bf16x2(ag1[2], ag1[3]) : 0u;
      }
    }
    __syncthreads();

    // 5) Write dtn[64, 128] bf16 into contiguous sQ+sZ (16 KiB)
    bf* sDtn = reinterpret_cast<bf*>(sQ);
    #pragma unroll
    for (int jl = 0; jl < 4; ++jl) {
      const int col = n_q * 32 + jl * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(sDtn + rlo * 128 + col) = dtn_pk[jl][0];
      *reinterpret_cast<uint32_t*>(sDtn + rhi * 128 + col) = dtn_pk[jl][1];
    }
    __syncthreads();

    // 6) Exact FP32 LN_out backward using xn_keep in regs -> write d_tri bf16 in-place back into sDtn!
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int r = warp + ri * 16;
      const int jc = j0 + r;
      const bool vv = live_i && (jc < L) && ((!mask) || (mask[jc] != 0u));
      const int64_t tk = tok_i + (jc < L ? jc : 0);
      const float2 so = vv ? __ldg(st_out + tk) : make_float2(0.f, 0.f);
      const int ch0 = lane * 4;
      const uint2 dp = *reinterpret_cast<const uint2*>(sDtn + r * 128 + ch0);
      const float4 gv = *reinterpret_cast<const float4*>(sGo + ch0);
      const float gd[4] = {
          gv.x * bf16_lo(dp.x), gv.y * bf16_hi(dp.x),
          gv.z * bf16_lo(dp.y), gv.w * bf16_hi(dp.y)};
      float sa = gd[0] + gd[1] + gd[2] + gd[3];
      float sb = gd[0]*xn_keep[ri][0] + gd[1]*xn_keep[ri][1] + gd[2]*xn_keep[ri][2] + gd[3]*xn_keep[ri][3];
      sa = warp_sum(sa) * kInvCz; sb = warp_sum(sb) * kInvCz;
      const float o0 = vv ? (so.y * (gd[0] - sa - xn_keep[ri][0] * sb)) : 0.f;
      const float o1 = vv ? (so.y * (gd[1] - sa - xn_keep[ri][1] * sb)) : 0.f;
      const float o2 = vv ? (so.y * (gd[2] - sa - xn_keep[ri][2] * sb)) : 0.f;
      const float o3 = vv ? (so.y * (gd[3] - sa - xn_keep[ri][3] * sb)) : 0.f;
      *reinterpret_cast<uint2*>(sDtn + r * 128 + ch0) = make_uint2(pack_bf16x2(o0, o1), pack_bf16x2(o2, o3));
    }
    __syncthreads();

    // 7) Transpose sDtn[64 j, 128 ch] -> dt_q[128 ch, L, Lp64] + s_dt_u8 via coalesced uint4 stores!
    //    512 thr = 128 ch x 4 uint4 (1 single iteration, 2x fewer instructions!).
    {
      const int gch = tid >> 2, q4_st = tid & 3, hb_st = q4_st >> 1, kl = q4_st * 16;
      const bool fast_dt = ((Lp64 & 15) == 0);
      float v[16], am = 0.f;
      #pragma unroll
      for (int e = 0; e < 16; ++e) {
        v[e] = (j0 + kl + e < L) ? __bfloat162float(sDtn[(kl + e) * 128 + gch]) : 0.f;
        am = fmaxf(am, fabsf(v[e]));
      }
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      float inv = 0.f;
      const uint8_t sc = amax_to_ue8m0<TRACK_SAT>(am, inv, sat_stats);
      const int64_t row_off = static_cast<int64_t>(gch) * L + row_i;
      if ((q4_st & 1) == 0) s_dt_u8[row_off * n_k32 + ks * 2 + hb_st] = sc;
      const uint4 qo = make_uint4(
          pack_e4m3x4(v[0]*inv, v[1]*inv, v[2]*inv, v[3]*inv),
          pack_e4m3x4(v[4]*inv, v[5]*inv, v[6]*inv, v[7]*inv),
          pack_e4m3x4(v[8]*inv, v[9]*inv, v[10]*inv, v[11]*inv),
          pack_e4m3x4(v[12]*inv, v[13]*inv, v[14]*inv, v[15]*inv));
      if constexpr (TRACK_SAT) {
        if (sat_stats) {
          const uint32_t qw[4] = {qo.x, qo.y, qo.z, qo.w};
          for (int e = 0; e < 16; ++e)
            track_sat_elem(v[e], inv, static_cast<uint8_t>((qw[e >> 2] >> ((e & 3) * 8)) & 0xffu), sat_stats);
        }
      }
      if (fast_dt) *reinterpret_cast<uint4*>(dt_q + row_off * Lp64 + j0 + kl) = qo;
      else st_u4_safe(dt_q + row_off * Lp64 + j0 + kl, qo, Lp64 - j0 - kl);
    }
    __syncthreads();
  }
#else
  (void)dy;(void)z;(void)tri_q;(void)s_tri_u8;(void)wo3_q;(void)wg3_q;(void)wo_t_q;(void)wg_raw_t_q;
  (void)swo3;(void)swg3;(void)swo_t;(void)swg_raw_t;(void)eo;(void)eg;(void)go;
  (void)st_in;(void)st_out;(void)mask;(void)keep_u8;(void)kr_ptr;(void)dt_q;(void)s_dt_u8;(void)dxn_g;
  (void)L;(void)Lp64;(void)n_k32;(void)sat_stats;
#endif
}

// ============================================================================
// 6B. TriMul Backward Contraction MXFP8 — FUSED IN-SMEM TRANSPOSE + RE-QUANT!
//     ZERO global transpose kernel! ZERO a_t_q / b_t_q / dt_t_q workspace!
//     dA[c,i,k] = sum_j dT[c,i,j] * B[c,j,k]  (B transposed in-SMEM per BK=32!)
//     dB[c,j,k] = sum_i dT[c,i,j] * A[c,i,k]  (dT & A transposed in-SMEM per BK=32!)
//     BM=128, BN=128, BK=32, 256 thr, 2 CTAs/SM, SMEM = 33 KiB, uint4 stores!
// ============================================================================
static constexpr size_t kSmemCb128 = 2u * (32u * 128u + 32u * 128u + 128u + 128u) + 8192u + 256u + 1024u;  // 26,176 B (round up to 28 KiB)

template <bool TRACK_SAT = false>
__global__ void __launch_bounds__(256, 2) tm_mxfp8_cb_fused_128_kernel(
    const uint8_t* __restrict__ dT, const uint8_t* __restrict__ sDT,
    const uint8_t* __restrict__ A,  const uint8_t* __restrict__ sA,
    const uint8_t* __restrict__ B,  const uint8_t* __restrict__ sB,
    uint8_t* __restrict__ dA, uint8_t* __restrict__ sdA,
    uint8_t* __restrict__ dB, uint8_t* __restrict__ sdB,
    int L, int Lp64, MxFp8SatStats* __restrict__ sat_stats = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  constexpr int BM = 128, BN = 128, BK = 32;
  constexpr int kRC_A = 2, kRC_Raw = 8;
  extern __shared__ __align__(16) uint8_t cbf_raw[];
  // Double-buffered raw staging (2 x 8 KiB = 16 KiB) + transposed work tiles (8 KiB) + scales
  uint8_t* sRaw0 = cbf_raw;                     // 2 x [32, 128] (dA: dT_direct[128,32] + B_raw[32,128]; dB: dT_raw[32,128] + A_raw[32,128])
  uint8_t* sRaw1 = sRaw0 + 8192;                // 8 KiB
  uint8_t* sAt   = sRaw1 + 8192;                // [128, 32] swz_chunk<2> = 4 KiB
  uint8_t* sBt   = sAt + 4096;                  // [128, 32] swz_chunk<2> = 4 KiB
  uint8_t* sSraw0 = sBt + 4096;                 // 256 B (128 + 128)
  uint8_t* sSraw1 = sSraw0 + 256;               // 256 B
  uint8_t* sSat  = sSraw1 + 256;                // 128 B
  uint8_t* sSbt  = sSat + 128;                  // 128 B (total = 25,344 B <= 48 KiB!)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const bool is_db = (blockIdx.z >= 128);
  const int ch = blockIdx.z & 127;
  const int n_k32 = Lp64 >> 5, n_n32 = (L + 31) >> 5;
  const int64_t ch_mat = static_cast<int64_t>(ch) * L * Lp64;
  const int64_t ch_scl = static_cast<int64_t>(ch) * L * n_k32;

  const uint8_t* DTp = dT + ch_mat; const uint8_t* sDTp = sDT + ch_scl;
  const uint8_t* Ap  = A  + ch_mat; const uint8_t* sAp  = sA  + ch_scl;
  const uint8_t* Bp  = B  + ch_mat; const uint8_t* sBp  = sB  + ch_scl;

  auto issue_stage = [&](int k32, int slot) {
    const int k0 = k32 * BK;
    uint8_t* raw_a = (slot ? sRaw1 : sRaw0);
    uint8_t* raw_b = raw_a + 4096;
    uint8_t* sra = (slot ? sSraw1 : sSraw0);
    uint8_t* srb = sra + 128;
    if (!is_db) {
      // dA: dT[m0..m0+127, k0..k0+31] direct swz_chunk<2>, B[k0..k0+31, n0..n0+127] swz_chunk<8>
      const int ra = tid >> 1, ca16 = (tid & 1) << 4;
      const int gm = m0 + ra;
      cp_async_16b_p(smem_u32(raw_a + swz_chunk<kRC_A>(ra, tid & 1) * 16),
                     DTp + static_cast<int64_t>(gm < L ? gm : 0) * Lp64 + k0 + ca16,
                     (gm < L) ? 16u : 0u);
      const int rb = tid >> 3, cb16 = (tid & 7) << 4;
      const int gj = k0 + rb;
      cp_async_16b_p(smem_u32(raw_b + swz_chunk<kRC_Raw>(rb, tid & 7) * 16),
                     Bp + static_cast<int64_t>(gj < L ? gj : 0) * Lp64 + n0 + cb16,
                     (gj < L && n0 + cb16 < L) ? 16u : 0u);
      if (tid < 128) {
        sra[tid] = (m0 + tid < L) ? __ldg(sDTp + static_cast<int64_t>(m0 + tid) * n_k32 + k32) : 127u;
        const int sr = tid >> 2, scb = tid & 3;
        srb[tid] = (k0 + sr < L && (n0 >> 5) + scb < n_k32)
            ? __ldg(sBp + static_cast<int64_t>(k0 + sr) * n_k32 + (n0 >> 5) + scb) : 127u;
      }
    } else {
      // dB: dT[k0..k0+31, m0..m0+127] swz_chunk<8>, A[k0..k0+31, n0..n0+127] swz_chunk<8>
      const int rr = tid >> 3, cc16 = (tid & 7) << 4;
      const int gi = k0 + rr;
      cp_async_16b_p(smem_u32(raw_a + swz_chunk<kRC_Raw>(rr, tid & 7) * 16),
                     DTp + static_cast<int64_t>(gi < L ? gi : 0) * Lp64 + m0 + cc16,
                     (gi < L && m0 + cc16 < L) ? 16u : 0u);
      cp_async_16b_p(smem_u32(raw_b + swz_chunk<kRC_Raw>(rr, tid & 7) * 16),
                     Ap + static_cast<int64_t>(gi < L ? gi : 0) * Lp64 + n0 + cc16,
                     (gi < L && n0 + cc16 < L) ? 16u : 0u);
      if (tid < 128) {
        const int sr = tid >> 2, scb = tid & 3;
        sra[tid] = (k0 + sr < L && (m0 >> 5) + scb < n_k32)
            ? __ldg(sDTp + static_cast<int64_t>(k0 + sr) * n_k32 + (m0 >> 5) + scb) : 127u;
        srb[tid] = (k0 + sr < L && (n0 >> 5) + scb < n_k32)
            ? __ldg(sAp + static_cast<int64_t>(k0 + sr) * n_k32 + (n0 >> 5) + scb) : 127u;
      }
    }
    cp_async_commit();
  };

  const int k_steps = (L + 31) >> 5;
  float d[2][8][4] = {};
  if (k_steps > 0) issue_stage(0, 0);
  for (int ks = 0; ks < k_steps; ++ks) {
    const int slot = ks & 1;
    if (ks + 1 < k_steps) issue_stage(ks + 1, slot ^ 1);
    if (ks + 1 < k_steps) cp_async_wait<1>(); else cp_async_wait<0>();
    __syncthreads();
    const uint8_t* raw_a = slot ? sRaw1 : sRaw0;
    const uint8_t* raw_b = raw_a + 4096;
    const uint8_t* sra = slot ? sSraw1 : sSraw0;
    const uint8_t* srb = sra + 128;

    // Fused in-SMEM transpose + UE8M0 re-quant (zero global transpose!)
    if (is_db) transpose_requant_32xBN_in_smem<128, TRACK_SAT>(raw_a, sra, sAt, sSat, tid, sat_stats);
    transpose_requant_32xBN_in_smem<128, TRACK_SAT>(raw_b, srb, sBt, sSbt, tid, sat_stats);
    __syncthreads();

    const uint8_t* a_op = is_db ? sAt : raw_a;
    const uint8_t* sa_op = is_db ? sSat : sra;
    uint32_t af0[4], af1[4];
    ldmatrix_x4(af0, smem_u32(a_op + swz_chunk<kRC_A>(wm * 32 + 0 + lm_r, lm_c) * 16));
    ldmatrix_x4(af1, smem_u32(a_op + swz_chunk<kRC_A>(wm * 32 + 16 + lm_r, lm_c) * 16));
    const uint32_t sfa0 = pack_sfa_1x(sa_op[wm * 32 + 0 + g], sa_op[wm * 32 + 8 + g], t);
    const uint32_t sfa1 = pack_sfa_1x(sa_op[wm * 32 + 16 + g], sa_op[wm * 32 + 24 + g], t);
    #pragma unroll
    for (int np = 0; np < 4; ++np) {
      uint32_t bf[4];
      ldmatrix_x4(bf, smem_u32(sBt + swz_chunk<kRC_A>(wn * 64 + np * 16 + lm_bn, lm_bk) * 16));
      const uint32_t sfb0 = pack_sfb_1x(sSbt[wn * 64 + np * 16 + 0 + g], t);
      const uint32_t sfb1 = pack_sfb_1x(sSbt[wn * 64 + np * 16 + 8 + g], t);
      mma16832_mxfp8_ue8m0(d[0][np * 2 + 0], af0, bf[0], bf[1], sfa0, sfb0);
      mma16832_mxfp8_ue8m0(d[0][np * 2 + 1], af0, bf[2], bf[3], sfa0, sfb1);
      mma16832_mxfp8_ue8m0(d[1][np * 2 + 0], af1, bf[0], bf[1], sfa1, sfb0);
      mma16832_mxfp8_ue8m0(d[1][np * 2 + 1], af1, bf[2], bf[3], sfa1, sfb1);
    }
    __syncthreads();
  }

  // Coalesced epilogue via dead sRaw0+sRaw1 (16 KiB linear [128, 128]) -> uint4 stores!
  uint8_t* sOut = sRaw0;
  uint8_t* s_dst = is_db ? sdB : sdA;
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int rl_l = wm * 32 + mt * 16 + g, rh_l = rl_l + 8;
    const int rlo = m0 + rl_l, rhi = m0 + rh_l;
    const bool vlo = (rlo < L), vhi = (rhi < L);
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int n32_idx = (n0 >> 5) + wn * 2 + hb;
      float aml = 0.f, amh = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u;
        aml = fmaxf(aml, fmaxf(fabsf(d[mt][j][0]), fabsf(d[mt][j][1])));
        amh = fmaxf(amh, fmaxf(fabsf(d[mt][j][2]), fabsf(d[mt][j][3])));
      }
      aml = quad_max(aml); amh = quad_max(amh);
      float invl = 0.f, invh = 0.f;
      const uint8_t sl = amax_to_ue8m0<TRACK_SAT>(aml, invl, sat_stats);
      const uint8_t sh = amax_to_ue8m0<TRACK_SAT>(amh, invh, sat_stats);
      if (t == 0 && n32_idx < n_n32) {
        if (vlo) s_dst[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = sl;
        if (vhi) s_dst[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = sh;
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u, cl = wn * 64 + j * 8 + 2 * t;
        const uint16_t ql = static_cast<uint16_t>(pack_e4m3x2(d[mt][j][0] * invl, d[mt][j][1] * invl));
        const uint16_t qh = static_cast<uint16_t>(pack_e4m3x2(d[mt][j][2] * invh, d[mt][j][3] * invh));
        if constexpr (TRACK_SAT) {
          if (sat_stats) {
            if (vlo && n0 + cl < L) {
              track_sat_elem(d[mt][j][0], invl, static_cast<uint8_t>(ql & 0xffu), sat_stats);
              if (n0 + cl + 1 < L) track_sat_elem(d[mt][j][1], invl, static_cast<uint8_t>(ql >> 8), sat_stats);
            }
            if (vhi && n0 + cl < L) {
              track_sat_elem(d[mt][j][2], invh, static_cast<uint8_t>(qh & 0xffu), sat_stats);
              if (n0 + cl + 1 < L) track_sat_elem(d[mt][j][3], invh, static_cast<uint8_t>(qh >> 8), sat_stats);
            }
          }
        }
        *reinterpret_cast<uint16_t*>(sOut + rl_l * 128 + cl) = ql;
        *reinterpret_cast<uint16_t*>(sOut + rh_l * 128 + cl) = qh;
      }
    }
  }
  __syncthreads();
  uint8_t* dst = (is_db ? dB : dA) + static_cast<int64_t>(ch) * L * L;
  const bool fast_16b = ((L & 15) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
  for (int idx = tid; idx < BM * (BN / 16); idx += 256) {
    const int r = idx >> 3, c16 = (idx & 7) << 4;
    const int gr = m0 + r, gc = n0 + c16;
    if (gr < L && gc < L) {
      const uint4 v = *reinterpret_cast<const uint4*>(sOut + r * 128 + c16);
      if (fast_16b) *reinterpret_cast<uint4*>(dst + static_cast<int64_t>(gr) * L + gc) = v;
      else st_u4_safe(dst + static_cast<int64_t>(gr) * L + gc, v, L - gc);
    }
  }
#else
  (void)dT;(void)sDT;(void)A;(void)sA;(void)B;(void)sB;(void)dA;(void)sdA;(void)dB;(void)sdB;
  (void)L;(void)Lp64;(void)sat_stats;
#endif
}

template <bool TRACK_SAT = false>
__global__ void __launch_bounds__(128, 3) tm_mxfp8_cb_fused_64_kernel(
    const uint8_t* __restrict__ dT, const uint8_t* __restrict__ sDT,
    const uint8_t* __restrict__ A,  const uint8_t* __restrict__ sA,
    const uint8_t* __restrict__ B,  const uint8_t* __restrict__ sB,
    uint8_t* __restrict__ dA, uint8_t* __restrict__ sdA,
    uint8_t* __restrict__ dB, uint8_t* __restrict__ sdB,
    int L, int Lp64, MxFp8SatStats* __restrict__ sat_stats = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  constexpr int BM = 64, BN = 64, BK = 32;
  constexpr int kRC_A = 2, kRC_Raw = 4;
  __shared__ __align__(16) uint8_t sRaw0[4096];
  __shared__ __align__(16) uint8_t sRaw1[4096];
  __shared__ __align__(16) uint8_t sAt[2048];
  __shared__ __align__(16) uint8_t sBt[2048];
  __shared__ uint8_t sSraw0[128];
  __shared__ uint8_t sSraw1[128];
  __shared__ uint8_t sSat[64];
  __shared__ uint8_t sSbt[64];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const bool is_db = (blockIdx.z >= 128);
  const int ch = blockIdx.z & 127;
  const int n_k32 = Lp64 >> 5, n_n32 = (L + 31) >> 5;
  const int64_t ch_mat = static_cast<int64_t>(ch) * L * Lp64;
  const int64_t ch_scl = static_cast<int64_t>(ch) * L * n_k32;

  const uint8_t* DTp = dT + ch_mat; const uint8_t* sDTp = sDT + ch_scl;
  const uint8_t* Ap  = A  + ch_mat; const uint8_t* sAp  = sA  + ch_scl;
  const uint8_t* Bp  = B  + ch_mat; const uint8_t* sBp  = sB  + ch_scl;

  auto issue_stage = [&](int k32, int slot) {
    const int k0 = k32 * BK;
    uint8_t* raw_a = slot ? sRaw1 : sRaw0;
    uint8_t* raw_b = raw_a + 2048;
    uint8_t* sra = slot ? sSraw1 : sSraw0;
    uint8_t* srb = sra + 64;
    if (!is_db) {
      const int ra = tid >> 1, ca16 = (tid & 1) << 4;
      const int gm = m0 + ra;
      cp_async_16b_p(smem_u32(raw_a + swz_chunk<kRC_A>(ra, tid & 1) * 16),
                     DTp + static_cast<int64_t>(gm < L ? gm : 0) * Lp64 + k0 + ca16,
                     (gm < L) ? 16u : 0u);
      const int rb = tid >> 2, cb16 = (tid & 3) << 4;
      const int gj = k0 + rb;
      cp_async_16b_p(smem_u32(raw_b + swz_chunk<kRC_Raw>(rb, tid & 3) * 16),
                     Bp + static_cast<int64_t>(gj < L ? gj : 0) * Lp64 + n0 + cb16,
                     (gj < L && n0 + cb16 < L) ? 16u : 0u);
      if (tid < 64) {
        sra[tid] = (m0 + tid < L) ? __ldg(sDTp + static_cast<int64_t>(m0 + tid) * n_k32 + k32) : 127u;
        const int sr = tid >> 1, scb = tid & 1;
        srb[tid] = (k0 + sr < L && (n0 >> 5) + scb < n_k32)
            ? __ldg(sBp + static_cast<int64_t>(k0 + sr) * n_k32 + (n0 >> 5) + scb) : 127u;
      }
    } else {
      const int rr = tid >> 2, cc16 = (tid & 3) << 4;
      const int gi = k0 + rr;
      cp_async_16b_p(smem_u32(raw_a + swz_chunk<kRC_Raw>(rr, tid & 3) * 16),
                     DTp + static_cast<int64_t>(gi < L ? gi : 0) * Lp64 + m0 + cc16,
                     (gi < L && m0 + cc16 < L) ? 16u : 0u);
      cp_async_16b_p(smem_u32(raw_b + swz_chunk<kRC_Raw>(rr, tid & 3) * 16),
                     Ap + static_cast<int64_t>(gi < L ? gi : 0) * Lp64 + n0 + cc16,
                     (gi < L && n0 + cc16 < L) ? 16u : 0u);
      if (tid < 64) {
        const int sr = tid >> 1, scb = tid & 1;
        sra[tid] = (k0 + sr < L && (m0 >> 5) + scb < n_k32)
            ? __ldg(sDTp + static_cast<int64_t>(k0 + sr) * n_k32 + (m0 >> 5) + scb) : 127u;
        srb[tid] = (k0 + sr < L && (n0 >> 5) + scb < n_k32)
            ? __ldg(sAp + static_cast<int64_t>(k0 + sr) * n_k32 + (n0 >> 5) + scb) : 127u;
      }
    }
    cp_async_commit();
  };

  const int k_steps = (L + 31) >> 5;
  float d[8][4] = {};
  if (k_steps > 0) issue_stage(0, 0);
  for (int ks = 0; ks < k_steps; ++ks) {
    const int slot = ks & 1;
    if (ks + 1 < k_steps) issue_stage(ks + 1, slot ^ 1);
    if (ks + 1 < k_steps) cp_async_wait<1>(); else cp_async_wait<0>();
    __syncthreads();
    const uint8_t* raw_a = slot ? sRaw1 : sRaw0;
    const uint8_t* raw_b = raw_a + 2048;
    const uint8_t* sra = slot ? sSraw1 : sSraw0;
    const uint8_t* srb = sra + 64;
    if (is_db) transpose_requant_32xBN_in_smem<64, TRACK_SAT>(raw_a, sra, sAt, sSat, tid, sat_stats);
    transpose_requant_32xBN_in_smem<64, TRACK_SAT>(raw_b, srb, sBt, sSbt, tid, sat_stats);
    __syncthreads();
    const uint8_t* a_op = is_db ? sAt : raw_a;
    const uint8_t* sa_op = is_db ? sSat : sra;
    uint32_t af[4];
    ldmatrix_x4(af, smem_u32(a_op + swz_chunk<kRC_A>(warp * 16 + lm_r, lm_c) * 16));
    const uint32_t sfa = pack_sfa_1x(sa_op[warp * 16 + g], sa_op[warp * 16 + 8 + g], t);
    #pragma unroll
    for (int np = 0; np < 4; ++np) {
      uint32_t bf[4];
      ldmatrix_x4(bf, smem_u32(sBt + swz_chunk<kRC_A>(np * 16 + lm_bn, lm_bk) * 16));
      mma16832_mxfp8_ue8m0(d[np * 2 + 0], af, bf[0], bf[1], sfa, pack_sfb_1x(sSbt[np * 16 + 0 + g], t));
      mma16832_mxfp8_ue8m0(d[np * 2 + 1], af, bf[2], bf[3], sfa, pack_sfb_1x(sSbt[np * 16 + 8 + g], t));
    }
    __syncthreads();
  }

  uint8_t* sOut = sRaw0;
  uint8_t* s_dst = is_db ? sdB : sdA;
  const int rl_l = warp * 16 + g, rh_l = rl_l + 8;
  const int rlo = m0 + rl_l, rhi = m0 + rh_l;
  const bool vlo = (rlo < L), vhi = (rhi < L);
  #pragma unroll
  for (int hb = 0; hb < 2; ++hb) {
    const int n32_idx = (n0 >> 5) + hb;
    float aml = 0.f, amh = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = hb * 4 + u;
      aml = fmaxf(aml, fmaxf(fabsf(d[j][0]), fabsf(d[j][1])));
      amh = fmaxf(amh, fmaxf(fabsf(d[j][2]), fabsf(d[j][3])));
    }
    aml = quad_max(aml); amh = quad_max(amh);
    float invl = 0.f, invh = 0.f;
    const uint8_t sl = amax_to_ue8m0<TRACK_SAT>(aml, invl, sat_stats);
    const uint8_t sh = amax_to_ue8m0<TRACK_SAT>(amh, invh, sat_stats);
    if (t == 0 && n32_idx < n_n32) {
      if (vlo) s_dst[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = sl;
      if (vhi) s_dst[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = sh;
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = hb * 4 + u, cl = j * 8 + 2 * t;
      *reinterpret_cast<uint16_t*>(sOut + rl_l * 64 + cl) = static_cast<uint16_t>(pack_e4m3x2(d[j][0] * invl, d[j][1] * invl));
      *reinterpret_cast<uint16_t*>(sOut + rh_l * 64 + cl) = static_cast<uint16_t>(pack_e4m3x2(d[j][2] * invh, d[j][3] * invh));
    }
  }
  __syncthreads();
  uint8_t* dst = (is_db ? dB : dA) + static_cast<int64_t>(ch) * L * L;
  const bool fast_16b = ((L & 15) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
  for (int idx = tid; idx < BM * (BN / 16); idx += 128) {
    const int r = idx >> 2, c16 = (idx & 3) << 4;
    const int gr = m0 + r, gc = n0 + c16;
    if (gr < L && gc < L) {
      const uint4 v = *reinterpret_cast<const uint4*>(sOut + r * 64 + c16);
      if (fast_16b) *reinterpret_cast<uint4*>(dst + static_cast<int64_t>(gr) * L + gc) = v;
      else st_u4_safe(dst + static_cast<int64_t>(gr) * L + gc, v, L - gc);
    }
  }
#else
  (void)dT;(void)sDT;(void)A;(void)sA;(void)B;(void)sB;(void)dA;(void)sdA;(void)dB;(void)sdB;
  (void)L;(void)Lp64;(void)sat_stats;
#endif
}

// ============================================================================
// 6B-alt. Strategy 2: Fast Warp-Level Transpose + UE8M0 Re-Quant + Pure
//         3-Stage cp.async cb_128_v2 (49,152 B -> TRUE occ=2!!).
//         Eliminates cb_fused's 15x repeated in-SMEM E4M3<->FP32 re-quant!
//         Also outputs pre-transposed dA^T/dB^T for OUTGOING=false so B7 is
//         100% contiguous uint4 on BOTH directions!
// ============================================================================
template <bool TRACK_SAT = false>
__global__ void __launch_bounds__(128, 4) tm_mxfp8_tr_batch_kernel(
    const uint8_t* __restrict__ a_q,  const uint8_t* __restrict__ s_a,
    const uint8_t* __restrict__ b_q,  const uint8_t* __restrict__ s_b,
    const uint8_t* __restrict__ dt_q, const uint8_t* __restrict__ s_dt,
    uint8_t* __restrict__ a_t_q,  uint8_t* __restrict__ s_at,
    uint8_t* __restrict__ b_t_q,  uint8_t* __restrict__ s_bt,
    uint8_t* __restrict__ dt_t_q, uint8_t* __restrict__ s_dt_t,
    int L, int Lp64, MxFp8SatStats* __restrict__ sat_stats = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  // 4 warps = 4 independent [32, 32] tiles covering [64, 64] (zero __syncthreads()!).
  // Stride 36 B (9 x 4 B) -> bank-conflict-free column reads across 8-lane segments!
  __shared__ uint8_t sT[4][32 * 36];
  __shared__ float sSc[4][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int mat = blockIdx.z >> 7, ch = blockIdx.z & 127;
  const int n_k32 = Lp64 >> 5;
  const int r0 = blockIdx.y * 64 + (warp >> 1) * 32;
  const int c0 = blockIdx.x * 64 + (warp & 1) * 32;

  const uint8_t* src  = (mat == 0 ? a_q : (mat == 1 ? b_q : dt_q)) + static_cast<int64_t>(ch) * L * Lp64;
  const uint8_t* ssrc = (mat == 0 ? s_a : (mat == 1 ? s_b : s_dt)) + static_cast<int64_t>(ch) * L * n_k32;
  uint8_t* dst        = (mat == 0 ? a_t_q : (mat == 1 ? b_t_q : dt_t_q)) + static_cast<int64_t>(ch) * Lp64 * Lp64;
  uint8_t* sdst       = (mat == 0 ? s_at : (mat == 1 ? s_bt : s_dt_t)) + static_cast<int64_t>(ch) * Lp64 * n_k32;

  const int c_blk = c0 >> 5;
  const int r_blk = r0 >> 5;
  const uint8_t sc_in = (r0 + lane < L && c_blk < n_k32)
      ? __ldg(ssrc + static_cast<int64_t>(r0 + lane) * n_k32 + c_blk) : 127u;
  sSc[warp][lane] = ue8m0_to_f32(sc_in);

  // Coalesced uint4 (16 B) loads: 32 lanes x 16 B = 512 B/iter x 2 iters = 1,024 B!
  const int c16 = (lane & 1) << 4;
  #pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int rr = it * 16 + (lane >> 1);
    const int gr = r0 + rr;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (gr < L && c0 + c16 < L)
      v = ld_u4_safe(src + static_cast<int64_t>(gr) * Lp64 + c0 + c16, L - (c0 + c16));
    uint32_t* p = reinterpret_cast<uint32_t*>(&sT[warp][rr * 36 + c16]);
    p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
  }
  __syncwarp();

  // Transpose + dequant + amax + re-quant + full-sector 32B uint32_t stores!
  const int seg = lane & 7, i_off = seg * 4;
  const float sc0 = sSc[warp][i_off + 0], sc1 = sSc[warp][i_off + 1];
  const float sc2 = sSc[warp][i_off + 2], sc3 = sSc[warp][i_off + 3];
  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int cc = m * 4 + (lane >> 3);
    const int gc = c0 + cc;
    float f0, f1, f2, f3;
    const uint32_t packed =
        static_cast<uint32_t>(sT[warp][(i_off + 0) * 36 + cc]) |
        (static_cast<uint32_t>(sT[warp][(i_off + 1) * 36 + cc]) << 8) |
        (static_cast<uint32_t>(sT[warp][(i_off + 2) * 36 + cc]) << 16) |
        (static_cast<uint32_t>(sT[warp][(i_off + 3) * 36 + cc]) << 24);
    unpack_e4m3x4_f4(packed, f0, f1, f2, f3);
    f0 = (gc < L) ? f0 * sc0 : 0.f;
    f1 = (gc < L) ? f1 * sc1 : 0.f;
    f2 = (gc < L) ? f2 * sc2 : 0.f;
    f3 = (gc < L) ? f3 * sc3 : 0.f;
    float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    float inv = 0.f;
    const uint8_t sc_o = amax_to_ue8m0<TRACK_SAT>(am, inv, sat_stats);
    if (seg == 0) sdst[static_cast<int64_t>(gc) * n_k32 + r_blk] = sc_o;
    const uint32_t q4 = pack_e4m3x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
    if constexpr (TRACK_SAT) {
      if (sat_stats && gc < L) {
        if (r0 + i_off + 0 < L) track_sat_elem(f0, inv, static_cast<uint8_t>(q4 & 0xffu), sat_stats);
        if (r0 + i_off + 1 < L) track_sat_elem(f1, inv, static_cast<uint8_t>((q4 >> 8) & 0xffu), sat_stats);
        if (r0 + i_off + 2 < L) track_sat_elem(f2, inv, static_cast<uint8_t>((q4 >> 16) & 0xffu), sat_stats);
        if (r0 + i_off + 3 < L) track_sat_elem(f3, inv, static_cast<uint8_t>((q4 >> 24) & 0xffu), sat_stats);
      }
    }
    *reinterpret_cast<uint32_t*>(dst + static_cast<int64_t>(gc) * Lp64 + r0 + i_off) = q4;
  }
#else
  (void)a_q;(void)s_a;(void)b_q;(void)s_b;(void)dt_q;(void)s_dt;
  (void)a_t_q;(void)s_at;(void)b_t_q;(void)s_bt;(void)dt_t_q;(void)s_dt_t;
  (void)L;(void)Lp64;(void)sat_stats;
#endif
}

template <bool OUTGOING, bool TRACK_SAT = false>
__global__ void __launch_bounds__(256, 2) tm_mxfp8_cb_128_v2_kernel(
    const uint8_t* __restrict__ dt_q,   const uint8_t* __restrict__ s_dt,
    const uint8_t* __restrict__ dt_t_q, const uint8_t* __restrict__ s_dt_t,
    const uint8_t* __restrict__ a_t_q,  const uint8_t* __restrict__ s_at,
    const uint8_t* __restrict__ b_t_q,  const uint8_t* __restrict__ s_bt,
    uint8_t* __restrict__ dA, uint8_t* __restrict__ sdA,
    uint8_t* __restrict__ dB, uint8_t* __restrict__ sdB,
    int L, int Lp64, MxFp8SatStats* __restrict__ sat_stats = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  // EXACT same 2-stage 33,792 B occ=2 schedule as ctr_fwd_128!
  // OUTGOING=true:  dA = dt_q   @ b_t_q^T,   dB = dt_t_q @ a_t_q^T
  // OUTGOING=false: dA^T = b_t_q @ dt_q^T,   dB^T = a_t_q @ dt_t_q^T  (contiguous for B7!)
  constexpr int BM = 128, BN = 128, BK = 64, kCk = 4;
  extern __shared__ __align__(16) uint8_t cb2_raw[];
  uint8_t* sA_s = cb2_raw;
  uint8_t* sB_s = sA_s + 2 * BM * BK;
  uint8_t* sSa  = sB_s + 2 * BN * BK;
  uint8_t* sSb  = sSa  + 2 * BM * 2;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const bool is_db = (blockIdx.z >= 128);
  const int ch = blockIdx.z & 127;
  const int n_k64 = Lp64 >> 6, n_k32 = Lp64 >> 5, n_n32 = (L + 31) >> 5;
  const int64_t ch_l = static_cast<int64_t>(ch) * L * Lp64;
  const int64_t ch_p = static_cast<int64_t>(ch) * Lp64 * Lp64;
  const int64_t ch_sl = static_cast<int64_t>(ch) * L * n_k32;
  const int64_t ch_sp = static_cast<int64_t>(ch) * Lp64 * n_k32;

  const uint8_t* Ap;  const uint8_t* sAp;  int A_rows;
  const uint8_t* Bp;  const uint8_t* sBp;  int B_rows;
  if constexpr (OUTGOING) {
    Ap  = is_db ? (dt_t_q + ch_p) : (dt_q + ch_l);
    sAp = is_db ? (s_dt_t + ch_sp) : (s_dt + ch_sl);
    A_rows = is_db ? Lp64 : L;
    Bp  = (is_db ? a_t_q : b_t_q) + ch_p;
    sBp = (is_db ? s_at  : s_bt)  + ch_sp;
    B_rows = Lp64;
  } else {
    Ap  = (is_db ? a_t_q : b_t_q) + ch_p;
    sAp = (is_db ? s_at  : s_bt)  + ch_sp;
    A_rows = Lp64;
    Bp  = is_db ? (dt_t_q + ch_p) : (dt_q + ch_l);
    sBp = is_db ? (s_dt_t + ch_sp) : (s_dt + ch_sl);
    B_rows = is_db ? Lp64 : L;
  }

  auto issue_stage = [&](int ks, int slot) {
    const int k0 = ks * BK;
    uint8_t* sa_d = sA_s + slot * BM * BK;
    uint8_t* sb_d = sB_s + slot * BN * BK;
    uint8_t* ssa_d = sSa + slot * BM * 2;
    uint8_t* ssb_d = sSb + slot * BN * 2;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256, r = idx >> 2, c16 = (idx & 3) << 4;
      const int gm = m0 + r, gn = n0 + r, gk = k0 + c16;
      cp_async_16b_p(smem_u32(sa_d + swz_chunk<kCk>(r, c16 >> 4) * 16), Ap + static_cast<int64_t>(gm < A_rows ? gm : 0) * Lp64 + gk, (gm < A_rows) ? 16u : 0u);
      cp_async_16b_p(smem_u32(sb_d + swz_chunk<kCk>(r, c16 >> 4) * 16), Bp + static_cast<int64_t>(gn < B_rows ? gn : 0) * Lp64 + gk, (gn < B_rows) ? 16u : 0u);
    }
    const int r = tid >> 1, kb = tid & 1;
    ssa_d[r * 2 + kb] = (m0 + r < A_rows) ? __ldg(sAp + static_cast<int64_t>(m0 + r) * n_k32 + ks * 2 + kb) : 127u;
    ssb_d[r * 2 + kb] = (n0 + r < B_rows) ? __ldg(sBp + static_cast<int64_t>(n0 + r) * n_k32 + ks * 2 + kb) : 127u;
    cp_async_commit();
  };

  float d[2][8][4] = {};
  if (n_k64 > 0) issue_stage(0, 0);
  for (int ks = 0; ks < n_k64; ++ks) {
    const int slot = ks & 1;
    if (ks + 1 < n_k64) issue_stage(ks + 1, slot ^ 1);
    if (ks + 1 < n_k64) cp_async_wait<1>(); else cp_async_wait<0>();
    __syncthreads();
    const uint8_t* sa_d = sA_s + slot * BM * BK;
    const uint8_t* sb_d = sB_s + slot * BN * BK;
    const uint8_t* ssa_d = sSa + slot * BM * 2;
    const uint8_t* ssb_d = sSb + slot * BN * 2;
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const uint32_t sfa0 = pack_sfa_1x(ssa_d[(wm * 32 + 0 + g) * 2 + kb], ssa_d[(wm * 32 + 8 + g) * 2 + kb], t);
      const uint32_t sfa1 = pack_sfa_1x(ssa_d[(wm * 32 + 16 + g) * 2 + kb], ssa_d[(wm * 32 + 24 + g) * 2 + kb], t);
      uint32_t af0[4], af1[4];
      ldmatrix_x4(af0, smem_u32(sa_d + swz_chunk<kCk>(wm * 32 + 0 + lm_r, kb * 2 + lm_c) * 16));
      ldmatrix_x4(af1, smem_u32(sa_d + swz_chunk<kCk>(wm * 32 + 16 + lm_r, kb * 2 + lm_c) * 16));
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bf[4];
        ldmatrix_x4(bf, smem_u32(sb_d + swz_chunk<kCk>(wn * 64 + np * 16 + lm_bn, kb * 2 + lm_bk) * 16));
        const uint32_t sfb0 = pack_sfb_1x(ssb_d[(wn * 64 + np * 16 + 0 + g) * 2 + kb], t);
        const uint32_t sfb1 = pack_sfb_1x(ssb_d[(wn * 64 + np * 16 + 8 + g) * 2 + kb], t);
        mma16832_mxfp8_ue8m0(d[0][np * 2 + 0], af0, bf[0], bf[1], sfa0, sfb0);
        mma16832_mxfp8_ue8m0(d[0][np * 2 + 1], af0, bf[2], bf[3], sfa0, sfb1);
        mma16832_mxfp8_ue8m0(d[1][np * 2 + 0], af1, bf[0], bf[1], sfa1, sfb0);
        mma16832_mxfp8_ue8m0(d[1][np * 2 + 1], af1, bf[2], bf[3], sfa1, sfb1);
      }
    }
    __syncthreads();
  }

  uint8_t* sOut = sA_s;
  uint8_t* s_dst = is_db ? sdB : sdA;
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int rl_l = wm * 32 + mt * 16 + g, rh_l = rl_l + 8;
    const int rlo = m0 + rl_l, rhi = m0 + rh_l;
    const bool vlo = (rlo < L), vhi = (rhi < L);
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int n32_idx = (n0 >> 5) + wn * 2 + hb;
      float aml = 0.f, amh = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u;
        aml = fmaxf(aml, fmaxf(fabsf(d[mt][j][0]), fabsf(d[mt][j][1])));
        amh = fmaxf(amh, fmaxf(fabsf(d[mt][j][2]), fabsf(d[mt][j][3])));
      }
      aml = quad_max(aml); amh = quad_max(amh);
      float invl = 0.f, invh = 0.f;
      const uint8_t sl = amax_to_ue8m0<TRACK_SAT>(aml, invl, sat_stats);
      const uint8_t sh = amax_to_ue8m0<TRACK_SAT>(amh, invh, sat_stats);
      if (t == 0 && n32_idx < n_n32) {
        if (vlo) s_dst[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = sl;
        if (vhi) s_dst[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = sh;
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u, cl = wn * 64 + j * 8 + 2 * t;
        const uint16_t ql = static_cast<uint16_t>(pack_e4m3x2(d[mt][j][0] * invl, d[mt][j][1] * invl));
        const uint16_t qh = static_cast<uint16_t>(pack_e4m3x2(d[mt][j][2] * invh, d[mt][j][3] * invh));
        if constexpr (TRACK_SAT) {
          if (sat_stats) {
            if (vlo && n0 + cl < L) {
              track_sat_elem(d[mt][j][0], invl, static_cast<uint8_t>(ql & 0xffu), sat_stats);
              if (n0 + cl + 1 < L) track_sat_elem(d[mt][j][1], invl, static_cast<uint8_t>(ql >> 8), sat_stats);
            }
            if (vhi && n0 + cl < L) {
              track_sat_elem(d[mt][j][2], invh, static_cast<uint8_t>(qh & 0xffu), sat_stats);
              if (n0 + cl + 1 < L) track_sat_elem(d[mt][j][3], invh, static_cast<uint8_t>(qh >> 8), sat_stats);
            }
          }
        }
        *reinterpret_cast<uint16_t*>(sOut + rl_l * 128 + cl) = ql;
        *reinterpret_cast<uint16_t*>(sOut + rh_l * 128 + cl) = qh;
      }
    }
  }
  __syncthreads();
  uint8_t* dst = (is_db ? dB : dA) + static_cast<int64_t>(ch) * L * L;
  const bool fast_16b = ((L & 15) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
  for (int idx = tid; idx < BM * (BN / 16); idx += 256) {
    const int r = idx >> 3, c16 = (idx & 7) << 4;
    const int gr = m0 + r, gc = n0 + c16;
    if (gr < L && gc < L) {
      const uint4 v = *reinterpret_cast<const uint4*>(sOut + r * 128 + c16);
      if (fast_16b) *reinterpret_cast<uint4*>(dst + static_cast<int64_t>(gr) * L + gc) = v;
      else st_u4_safe(dst + static_cast<int64_t>(gr) * L + gc, v, L - gc);
    }
  }
#else
  (void)dt_q;(void)s_dt;(void)dt_t_q;(void)s_dt_t;(void)a_t_q;(void)s_at;(void)b_t_q;(void)s_bt;
  (void)dA;(void)sdA;(void)dB;(void)sdB;(void)L;(void)Lp64;(void)sat_stats;
#endif
}

// ============================================================================
// 6C. TriMul Backward MXFP8 — Modern B7 v3 (COALESCED uint4 dA/dB + sPe reuse!)
//     Zero scalar byte reads! Zero 4B spills! EXACT 50,176 B -> TRUE occ=2!
//     Unified OUTGOING=true/false indexing (cb_128_v2 outputs dA^T/dB^T for in)!
// ============================================================================
static constexpr size_t kSmemB7V2 = 8192u + 16384u + 16384u + 8192u + 256u + 256u + 512u;  // 50,176 B

template <bool OUTGOING, bool ADD_RES, bool ADD_DZ, bool TRACK_SAT = false>
__global__ void __launch_bounds__(256, 2) tm_mxfp8_b7_v2_kernel(
    const uint8_t* __restrict__ dA_q, const uint8_t* __restrict__ s_dA_u8,
    const uint8_t* __restrict__ dB_q, const uint8_t* __restrict__ s_dB_u8,
    const bf* __restrict__ dxn_g, const bf* __restrict__ z, const bf* __restrict__ dy,
    const uint8_t* __restrict__ w1_q, const uint8_t* __restrict__ sw1, const float* __restrict__ vb,
    const uint8_t* __restrict__ wdx_t_q, const uint8_t* __restrict__ swdx_t,
    const float* __restrict__ gi, const float2* __restrict__ st_in, const uint8_t* __restrict__ mask,
    bf* __restrict__ dz_in, int L, int Lp64, MxFp8SatStats* __restrict__ sat_stats = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  extern __shared__ __align__(16) uint8_t b7_raw[];
  uint8_t* sW   = b7_raw;                                   // 16,384 B (reused w/ sWt as float sDxn[64,128]!)
  uint8_t* sWt  = sW + 16384;                               // 16,384 B
  uint8_t* sZ   = sWt + 16384;                              // 8,192 B
  uint8_t* sPe  = sZ + 8192;                                // 8,192 B ([64, 128] e4m3; first 4 KiB stages d_src!)
  float* sVb    = reinterpret_cast<float*>(sPe + 8192);     // 512 B
  uint8_t* sSz  = reinterpret_cast<uint8_t*>(sVb + 128);    // 256 B
  uint8_t* sSp  = sSz + 256;                                // 256 B (total 50,176 B -> TRUE occ=2!)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  const int n_k64 = Lp64 >> 6, n_n32 = (L + 31) >> 5;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int row_i = blockIdx.x / n_k64, ks = blockIdx.x - row_i * n_k64, k0 = ks * 64;
  if (row_i >= L) return;
  const int64_t tok_i = static_cast<int64_t>(row_i) * L;
  const bool live_i = (!mask) || (mask[row_i] != 0u);

  // 1) Normalize z -> sZ + sSz (1 warp/row, uint2 coalesced loads)
  for (int r = warp; r < 64; r += 8) {
    const int kc = k0 + r;
    const bool vv = live_i && (kc < L) && ((!mask) || (mask[kc] != 0u));
    const int64_t tk = tok_i + (kc < L ? kc : 0);
    const float2 si = vv ? __ldg(st_in + tk) : make_float2(0.f, 0.f);
    const uint2 zp = vv ? __ldg(reinterpret_cast<const uint2*>(z + tk * kCz) + lane) : make_uint2(0u, 0u);
    const float x0 = vv ? (bf16_lo(zp.x) - si.x) * si.y : 0.f;
    const float x1 = vv ? (bf16_hi(zp.x) - si.x) * si.y : 0.f;
    const float x2 = vv ? (bf16_lo(zp.y) - si.x) * si.y : 0.f;
    const float x3 = vv ? (bf16_hi(zp.y) - si.x) * si.y : 0.f;
    const int blk = lane >> 3, c_off = lane * 4;
    float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    float inv = 0.f;
    const uint8_t sc = amax_to_ue8m0<TRACK_SAT>(am, inv, sat_stats);
    if ((lane & 7) == 0) sSz[r * 4 + blk] = sc;
    *reinterpret_cast<uint32_t*>(sZ + swz_chunk<8>(r, c_off >> 4) * 16 + (c_off & 12)) =
        pack_e4m3x4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
  }
  __syncthreads();

  const int m_r0 = (warp & 3) * 16, n_half = warp >> 2;
  const int rlo = m_r0 + g, rhi = rlo + 8;
  const uint32_t sz_lo4 = *reinterpret_cast<const uint32_t*>(sSz + rlo * 4);
  const uint32_t sz_hi4 = *reinterpret_cast<const uint32_t*>(sSz + rhi * 4);
  const int kc_lo = k0 + rlo, kc_hi = k0 + rhi;
  const bool vlo = live_i && (kc_lo < L) && ((!mask) || (mask[kc_lo] != 0u));
  const bool vhi = live_i && (kc_hi < L) && ((!mask) || (mask[kc_hi] != 0u));
  const bool fast_d = ((L & 15) == 0);

  // STRICT .f32 accumulator across ALL 4 blks (512 rows of wdx_t) — ONLY 32 regs!
  float acc_dxn[8][4] = {};

  for (int blk = 0; blk < 4; ++blk) {
    const int w_off = blk * 128;
    const int ch_base = (blk & 1) * 64;
    const uint8_t* d_src = (blk >= 2) ? dB_q : dA_q;
    const uint8_t* ds_src = (blk >= 2) ? s_dB_u8 : s_dA_u8;

    // Coalesced uint4 (16 B!) 2D load of 64 ch x 64 k into dead sPe[0..4095]!
    #pragma unroll
    for (int idx = tid; idx < 128 * 8; idx += 256) {
      const uint32_t off = swz_chunk<8>(idx >> 3, idx & 7) * 16;
      cp_async_16b(smem_u32(sW + off), reinterpret_cast<const uint4*>(w1_q) + (w_off + (idx >> 3)) * 8 + (idx & 7));
      cp_async_16b(smem_u32(sWt + off), reinterpret_cast<const uint4*>(wdx_t_q) + (w_off + (idx >> 3)) * 8 + (idx & 7));
    }
    cp_async_commit();
    {
      const int c16 = (tid & 3) << 4, ch = tid >> 2;
      const int kc = k0 + c16;
      uint4 dv = make_uint4(0u, 0u, 0u, 0u);
      if (kc < L) {
        const uint8_t* gp = d_src + static_cast<int64_t>(ch_base + ch) * T + tok_i + kc;
        dv = (fast_d && ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u))
             ? *reinterpret_cast<const uint4*>(gp) : ld_u4_safe(gp, L - kc);
      }
      *reinterpret_cast<uint4*>(sPe + ch * 64 + c16) = dv;
    }
    if (tid < 128) sVb[tid] = __ldg(vb + w_off + tid);
    cp_async_wait<0>();
    __syncthreads();

    // Unpack dab[2][2] (4 uint32_t regs!) from sPe BEFORE overwriting sPe with dg/dp!
    // Each thread needs 4 channels: (kb_i=0,1) x (sub16=0,1) -> 2 consecutive ch at 2*t!
    uint32_t dab_pk[2][2];
    {
      #pragma unroll
      for (int kb_i = 0; kb_i < 2; ++kb_i) {
        const int k32_o = kb_i * 2 + n_half;
        #pragma unroll
        for (int sub16 = 0; sub16 < 2; ++sub16) {
          const int lc = k32_o * 16 + sub16 * 8 + 2 * t;
          const uint16_t ql = vlo ? (static_cast<uint16_t>(sPe[(lc + 0) * 64 + rlo]) |
                                     (static_cast<uint16_t>(sPe[(lc + 1) * 64 + rlo]) << 8)) : 0u;
          const uint16_t qh = vhi ? (static_cast<uint16_t>(sPe[(lc + 0) * 64 + rhi]) |
                                     (static_cast<uint16_t>(sPe[(lc + 1) * 64 + rhi]) << 8)) : 0u;
          dab_pk[kb_i][sub16] = static_cast<uint32_t>(ql) | (static_cast<uint32_t>(qh) << 16);
        }
      }
    }
    __syncthreads();  // Guarantees ALL threads finished reading d_src from sPe!

    const uint8_t* sdl = vlo ? (ds_src + (static_cast<int64_t>(row_i) * n_n32 + (kc_lo >> 5)) * 128 + ch_base) : nullptr;
    const uint8_t* sdh = vhi ? (ds_src + (static_cast<int64_t>(row_i) * n_n32 + (kc_hi >> 5)) * 128 + ch_base) : nullptr;

    #pragma unroll
    for (int kb_i = 0; kb_i < 2; ++kb_i) {
      const int k32_o = kb_i * 2 + n_half;
      float dg_v[2][4], dp_v[2][4];
      float am_l = 0.f, am_h = 0.f;
      #pragma unroll
      for (int sub16 = 0; sub16 < 2; ++sub16) {
        const int wr = k32_o * 32 + sub16 * 16;
        const uint32_t sw0 = __ldg(reinterpret_cast<const uint32_t*>(sw1) + w_off + wr + 0 + g);
        const uint32_t sw1_ = __ldg(reinterpret_cast<const uint32_t*>(sw1) + w_off + wr + 8 + g);
        float d0[4] = {}, d1[4] = {};
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4], bf[4];
          ldmatrix_x4(af, smem_u32(sZ + swz_chunk<8>(m_r0 + lm_r, k32 * 2 + lm_c) * 16));
          ldmatrix_x4(bf, smem_u32(sW + swz_chunk<8>(wr + lm_bn, k32 * 2 + lm_bk) * 16));
          const uint32_t sfa = pack_sfa_u32_byte(sz_lo4, sz_hi4, k32, t);
          mma16832_mxfp8_ue8m0(d0, af, bf[0], bf[1], sfa, pack_sfb_u32_byte(sw0, k32));
          mma16832_mxfp8_ue8m0(d1, af, bf[2], bf[3], sfa, pack_sfb_u32_byte(sw1_, k32));
        }
        const int lc = k32_o * 16 + sub16 * 8 + 2 * t;
        const float2 vbg = *reinterpret_cast<const float2*>(sVb + wr + 2 * t);
        const float2 vbp = *reinterpret_cast<const float2*>(sVb + wr + 8 + 2 * t);
        const float2 dfl = unpack_e4m3x2_f2(static_cast<uint16_t>(dab_pk[kb_i][sub16] & 0xffffu));
        const float2 dfh = unpack_e4m3x2_f2(static_cast<uint16_t>(dab_pk[kb_i][sub16] >> 16));
        const float dab_l0 = vlo ? (dfl.x * ue8m0_to_f32(__ldg(sdl + lc + 0))) : 0.f;
        const float dab_l1 = vlo ? (dfl.y * ue8m0_to_f32(__ldg(sdl + lc + 1))) : 0.f;
        const float dab_h0 = vhi ? (dfh.x * ue8m0_to_f32(__ldg(sdh + lc + 0))) : 0.f;
        const float dab_h1 = vhi ? (dfh.y * ue8m0_to_f32(__ldg(sdh + lc + 1))) : 0.f;
        const float sg_l0 = fmaf(0.5f, tanh_approx(d0[0] + vbg.x), 0.5f), sg_l1 = fmaf(0.5f, tanh_approx(d0[1] + vbg.y), 0.5f);
        const float sg_h0 = fmaf(0.5f, tanh_approx(d0[2] + vbg.x), 0.5f), sg_h1 = fmaf(0.5f, tanh_approx(d0[3] + vbg.y), 0.5f);
        dg_v[sub16][0] = dab_l0 * (2.f * (d1[0] + vbp.x) * sg_l0 * (1.f - sg_l0));
        dg_v[sub16][1] = dab_l1 * (2.f * (d1[1] + vbp.y) * sg_l1 * (1.f - sg_l1));
        dg_v[sub16][2] = dab_h0 * (2.f * (d1[2] + vbp.x) * sg_h0 * (1.f - sg_h0));
        dg_v[sub16][3] = dab_h1 * (2.f * (d1[3] + vbp.y) * sg_h1 * (1.f - sg_h1));
        dp_v[sub16][0] = dab_l0 * sg_l0; dp_v[sub16][1] = dab_l1 * sg_l1;
        dp_v[sub16][2] = dab_h0 * sg_h0; dp_v[sub16][3] = dab_h1 * sg_h1;
        am_l = fmaxf(am_l, fmaxf(fmaxf(fabsf(dg_v[sub16][0]), fabsf(dg_v[sub16][1])), fmaxf(fabsf(dp_v[sub16][0]), fabsf(dp_v[sub16][1]))));
        am_h = fmaxf(am_h, fmaxf(fmaxf(fabsf(dg_v[sub16][2]), fabsf(dg_v[sub16][3])), fmaxf(fabsf(dp_v[sub16][2]), fabsf(dp_v[sub16][3]))));
      }
      am_l = quad_max(am_l); am_h = quad_max(am_h);
      float inv_l = 0.f, inv_h = 0.f;
      const uint8_t sc_l = amax_to_ue8m0<TRACK_SAT>(am_l, inv_l, sat_stats);
      const uint8_t sc_h = amax_to_ue8m0<TRACK_SAT>(am_h, inv_h, sat_stats);
      if (t == 0) { sSp[rlo * 4 + k32_o] = sc_l; sSp[rhi * 4 + k32_o] = sc_h; }
      #pragma unroll
      for (int sub16 = 0; sub16 < 2; ++sub16) {
        const int ck = k32_o * 2 + sub16;
        uint8_t* p_lo = sPe + swz_chunk<8>(rlo, ck) * 16;
        uint8_t* p_hi = sPe + swz_chunk<8>(rhi, ck) * 16;
        *reinterpret_cast<uint16_t*>(p_lo + 0 + 2 * t) = static_cast<uint16_t>(pack_e4m3x2(dg_v[sub16][0] * inv_l, dg_v[sub16][1] * inv_l));
        *reinterpret_cast<uint16_t*>(p_lo + 8 + 2 * t) = static_cast<uint16_t>(pack_e4m3x2(dp_v[sub16][0] * inv_l, dp_v[sub16][1] * inv_l));
        *reinterpret_cast<uint16_t*>(p_hi + 0 + 2 * t) = static_cast<uint16_t>(pack_e4m3x2(dg_v[sub16][2] * inv_h, dg_v[sub16][3] * inv_h));
        *reinterpret_cast<uint16_t*>(p_hi + 8 + 2 * t) = static_cast<uint16_t>(pack_e4m3x2(dp_v[sub16][2] * inv_h, dp_v[sub16][3] * inv_h));
      }
    }
    __syncthreads();

    // Direct strict .f32 MMA: dxn[64, 128] += sPe[64, 128] @ sWt[128, 128]^T
    const uint32_t sp_lo4 = *reinterpret_cast<const uint32_t*>(sSp + rlo * 4);
    const uint32_t sp_hi4 = *reinterpret_cast<const uint32_t*>(sSp + rhi * 4);
    #pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int kn = n_half * 64 + np * 16;
      const uint32_t sw0 = __ldg(reinterpret_cast<const uint32_t*>(swdx_t) + w_off + kn + 0 + g);
      const uint32_t sw1_ = __ldg(reinterpret_cast<const uint32_t*>(swdx_t) + w_off + kn + 8 + g);
      #pragma unroll
      for (int k32 = 0; k32 < 4; ++k32) {
        uint32_t af[4], bf[4];
        ldmatrix_x4(af, smem_u32(sPe + swz_chunk<8>(m_r0 + lm_r, k32 * 2 + lm_c) * 16));
        ldmatrix_x4(bf, smem_u32(sWt + swz_chunk<8>(kn + lm_bn, k32 * 2 + lm_bk) * 16));
        const uint32_t sfa_p = pack_sfa_u32_byte(sp_lo4, sp_hi4, k32, t);
        mma16832_mxfp8_ue8m0(acc_dxn[np * 2 + 0], af, bf[0], bf[1], sfa_p, pack_sfb_u32_byte(sw0, k32));
        mma16832_mxfp8_ue8m0(acc_dxn[np * 2 + 1], af, bf[2], bf[3], sfa_p, pack_sfb_u32_byte(sw1_, k32));
      }
    }
    __syncthreads();
  }

  // Exact FP32 dxn[64, 128] in dead sW + sWt (32 KiB contiguous!) -> exact FP32 LN_in backward!
  float* sDxn = reinterpret_cast<float*>(sW);
  #pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int col = n_half * 64 + u * 8 + 2 * t;
    *reinterpret_cast<float2*>(sDxn + rlo * 128 + col) = make_float2(acc_dxn[u][0], acc_dxn[u][1]);
    *reinterpret_cast<float2*>(sDxn + rhi * 128 + col) = make_float2(acc_dxn[u][2], acc_dxn[u][3]);
  }
  __syncthreads();
  for (int r = warp; r < 64; r += 8) {
    const int kc = k0 + r;
    if (kc >= L) continue;
    const bool vv = live_i && ((!mask) || (mask[kc] != 0u));
    const int64_t tk = tok_i + kc;
    if (!vv) {
      *reinterpret_cast<uint2*>(dz_in + tk * kCz + lane * 4) = make_uint2(0u, 0u);
      continue;
    }
    const float2 si = __ldg(st_in + tk);
    const uint2 zp = __ldg(reinterpret_cast<const uint2*>(z + tk * kCz) + lane);
    const uint2 gp = __ldg(reinterpret_cast<const uint2*>(dxn_g + tk * kCz) + lane);
    const float4 dv = *reinterpret_cast<const float4*>(sDxn + r * 128 + lane * 4);
    const float4 gm = __ldg(reinterpret_cast<const float4*>(gi) + lane);
    const float x[4] = {(bf16_lo(zp.x) - si.x) * si.y, (bf16_hi(zp.x) - si.x) * si.y,
                        (bf16_lo(zp.y) - si.x) * si.y, (bf16_hi(zp.y) - si.x) * si.y};
    const float gd[4] = {
        gm.x * (dv.x + bf16_lo(gp.x)), gm.y * (dv.y + bf16_hi(gp.x)),
        gm.z * (dv.z + bf16_lo(gp.y)), gm.w * (dv.w + bf16_hi(gp.y))};
    const float sa = warp_sum(gd[0] + gd[1] + gd[2] + gd[3]) * kInvCz;
    const float sb = warp_sum(gd[0]*x[0] + gd[1]*x[1] + gd[2]*x[2] + gd[3]*x[3]) * kInvCz;
    float o[4] = {
        si.y * (gd[0] - sa - x[0] * sb), si.y * (gd[1] - sa - x[1] * sb),
        si.y * (gd[2] - sa - x[2] * sb), si.y * (gd[3] - sa - x[3] * sb)};
    if constexpr (ADD_RES) {
      const uint2 rv = __ldg(reinterpret_cast<const uint2*>(dy + tk * kCz) + lane);
      o[0] += bf16_lo(rv.x); o[1] += bf16_hi(rv.x); o[2] += bf16_lo(rv.y); o[3] += bf16_hi(rv.y);
    }
    if constexpr (ADD_DZ) {
      const uint2 ev = *reinterpret_cast<const uint2*>(dz_in + tk * kCz + lane * 4);
      o[0] += bf16_lo(ev.x); o[1] += bf16_hi(ev.x); o[2] += bf16_lo(ev.y); o[3] += bf16_hi(ev.y);
    }
    *reinterpret_cast<uint2*>(dz_in + tk * kCz + lane * 4) = make_uint2(pack_bf16x2(o[0], o[1]), pack_bf16x2(o[2], o[3]));
  }
  (void)OUTGOING;
#else
  (void)dA_q;(void)s_dA_u8;(void)dB_q;(void)s_dB_u8;(void)dxn_g;(void)z;(void)dy;
  (void)w1_q;(void)sw1;(void)vb;(void)wdx_t_q;(void)swdx_t;(void)gi;(void)st_in;(void)mask;
  (void)dz_in;(void)L;(void)Lp64;(void)sat_stats;
#endif
}

}  // namespace tc2_w7_mxfp8_sm120a

