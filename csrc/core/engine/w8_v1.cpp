// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Host C++20 W8A16 layout planner, precision-firewall validator, CUDA dispatch,
// and exact host reference quantize/dequantize/SwiGLU-GEMM implementation.
// ZERO XLA, JAX, PyTorch, or pybind11 headers.

#include "w8_v1.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
#define AFM_W8_HAS_CUDA 1
#else
#define AFM_W8_HAS_CUDA 0
#undef TC2_HAS_CUDA
#endif

#include "../core/tc2_raii.hpp"

#if AFM_W8_HAS_CUDA
#include <cuda_runtime.h>

#include "../kernels/common/w8a16_dequant_gemm.cuh"
#endif

static_assert(std::is_standard_layout_v<AfmW8RowV1>);
static_assert(std::is_standard_layout_v<AfmW8PlanV1>);

namespace ariax_formers::w8 {

namespace {

using tc2::trunk::CheckedOffset;

inline bool is_valid_arch(uint32_t arch_id) noexcept {
  return arch_id == 80u || arch_id == 86u || arch_id == 89u ||
         arch_id == 90u || arch_id == 100u || arch_id == 120u;
}

inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

inline bool ranges_overlap(
    const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0ULL || bb == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - ab || pb > UINTPTR_MAX - bb) return true;
  return (pa < pb + bb) && (pb < pa + ab);
}

inline bool mul2(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  return CheckedOffset::checked_mul(a, b, out);
}

inline bool mul3(uint64_t a, uint64_t b, uint64_t c, uint64_t* out) noexcept {
  uint64_t t = 0ULL;
  return mul2(a, b, &t) && mul2(t, c, out);
}

inline float round_even_f32(float x) noexcept {
  // std::rint uses IEEE round-to-nearest-even under default FE_TONEAREST.
  return std::rint(x);
}

inline uint32_t f32_bits(float x) noexcept {
  uint32_t b = 0u;
  std::memcpy(&b, &x, sizeof(b));
  return b;
}

inline float bits_f32(uint32_t b) noexcept {
  float x = 0.0f;
  std::memcpy(&x, &b, sizeof(x));
  return x;
}

inline uint32_t group_size_for_format(uint32_t format) noexcept {
  if (format == AFM_W8_FMT_INT8_G128) return AFM_W8_GROUP_INT8;
  if (format == AFM_W8_FMT_E4M3_G32) return AFM_W8_GROUP_E4M3;
  return 0u;
}

inline uint64_t scale_elem_bytes(uint8_t scale_dtype) noexcept {
  return (scale_dtype == AFM_W8_SCALE_UE8M0) ? 1ULL : 2ULL;
}

inline float min_positive_normal_bf16_f32() noexcept {
  return bits_f32(0x00800000u);  // 2^-126
}

inline int32_t validate_plan_base(
    const AfmW8PlanV1* plan, bool enforce_firewall, bool is_fwd) noexcept {
  if (!plan || !plan->row_desc) return AFM_W8_ERR_INVALID_ARG;
  if (plan->struct_bytes != sizeof(AfmW8PlanV1)) return AFM_W8_ERR_INVALID_ARG;
  if (plan->api_version != AFM_W8_VERSION) return AFM_W8_ERR_INVALID_ARG;
  if (!is_valid_arch(plan->arch_id)) return AFM_W8_ERR_UNSUPPORTED_ARCH;
  if ((plan->flags & ~AFM_W8_FLAG_ALL_KNOWN) != 0u) return AFM_W8_ERR_INVALID_ARG;

  // Precision firewall: refuse ANY training / requires_grad call unconditionally.
  if ((plan->flags & AFM_W8_FLAG_REQUIRES_GRAD) != 0u) {
    return AFM_W8_ERR_PRECISION_FIREWALL;
  }
  if (enforce_firewall) {
    const uint32_t required = AFM_W8_FLAG_FAST_MODE | AFM_W8_FLAG_OPT_IN;
    if ((plan->flags & required) != required) {
      return AFM_W8_ERR_PRECISION_FIREWALL;
    }
  }

  const uint32_t gsz = group_size_for_format(plan->format);
  if (gsz == 0u) return AFM_W8_ERR_INVALID_ARG;

  const AfmW8RowV1& row = *plan->row_desc;
  if (row._pad[0] != 0u || row._pad[1] != 0u) return AFM_W8_ERR_INVALID_ARG;
  if (row.role > AFM_W8_ROLE_GENERIC) return AFM_W8_ERR_INVALID_ARG;
  if (row.scale_dtype > AFM_W8_SCALE_UE8M0) return AFM_W8_ERR_INVALID_ARG;
  if (row.has_bias > 1u) return AFM_W8_ERR_INVALID_ARG;
  // INT8_G128 uses BF16 group scales; UE8M0 is defined for E4M3_G32.
  if (plan->format == AFM_W8_FMT_INT8_G128 && row.scale_dtype != AFM_W8_SCALE_BF16) {
    return AFM_W8_ERR_INVALID_ARG;
  }
  const bool flag_bias = (plan->flags & AFM_W8_FLAG_HAS_BIAS) != 0u;
  if (flag_bias != (row.has_bias != 0u)) return AFM_W8_ERR_INVALID_ARG;
  if (row.out_features == 0u || row.in_features == 0u) return AFM_W8_ERR_INVALID_ARG;
  if ((plan->flags & AFM_W8_FLAG_SWIGLU) != 0u) {
    if ((row.out_features & 1u) != 0u || row.out_features < 2u) {
      return AFM_W8_ERR_INVALID_ARG;
    }
  }
  if (is_fwd && plan->m_tokens == 0u) return AFM_W8_ERR_INVALID_ARG;
  return AFM_W8_OK;
}

inline int32_t compute_row_layout(
    uint32_t format,
    AfmW8RowV1* row,
    uint64_t* out_slab_bytes) noexcept {
  const uint64_t gsz = group_size_for_format(format);
  if (gsz == 0u || !row || !out_slab_bytes) return AFM_W8_ERR_INVALID_ARG;
  const uint64_t n = row->out_features;
  const uint64_t k = row->in_features;
  const uint64_t n_groups = (k + gsz - 1ULL) / gsz;
  uint64_t padded_in = 0ULL;
  if (!mul2(n_groups, gsz, &padded_in) || padded_in > UINT32_MAX || n_groups > UINT32_MAX) {
    return AFM_W8_ERR_OVERFLOW;
  }
  uint64_t weight_bytes = 0ULL;
  uint64_t scale_bytes = 0ULL;
  uint64_t bias_bytes = 0ULL;
  if (!mul2(n, padded_in, &weight_bytes) ||
      !mul3(n, n_groups, scale_elem_bytes(row->scale_dtype), &scale_bytes) ||
      (row->has_bias && !mul2(n, 4ULL, &bias_bytes))) {
    return AFM_W8_ERR_OVERFLOW;
  }

  CheckedOffset cur(0ULL);
  const uint64_t w_off = cur.value();
  cur = cur.add(weight_bytes).align_up(AFM_W8_ALIGN);
  if (!cur.ok()) return AFM_W8_ERR_OVERFLOW;
  const uint64_t s_off = cur.value();
  cur = cur.add(scale_bytes).align_up(AFM_W8_ALIGN);
  if (!cur.ok()) return AFM_W8_ERR_OVERFLOW;
  uint64_t b_off = 0ULL;
  if (row->has_bias) {
    b_off = cur.value();
    cur = cur.add(bias_bytes).align_up(AFM_W8_ALIGN);
    if (!cur.ok()) return AFM_W8_ERR_OVERFLOW;
  }

  row->padded_in = static_cast<uint32_t>(padded_in);
  row->n_groups = static_cast<uint32_t>(n_groups);
  row->weight_off = w_off;
  row->scale_off = s_off;
  row->bias_off = b_off;
  row->weight_bytes = weight_bytes;
  row->scale_bytes = scale_bytes;
  *out_slab_bytes = cur.value();
  return AFM_W8_OK;
}

inline bool row_layout_matches(
    uint32_t format,
    const AfmW8RowV1& got,
    uint64_t got_slab_bytes,
    AfmW8RowV1* expected_out,
    uint64_t* expected_slab_bytes) noexcept {
  AfmW8RowV1 exp = got;
  uint64_t exp_sb = 0ULL;
  if (compute_row_layout(format, &exp, &exp_sb) != AFM_W8_OK) return false;
  if (got.padded_in != exp.padded_in ||
      got.n_groups != exp.n_groups ||
      got.weight_off != exp.weight_off ||
      got.scale_off != exp.scale_off ||
      got.bias_off != exp.bias_off ||
      got.weight_bytes != exp.weight_bytes ||
      got.scale_bytes != exp.scale_bytes ||
      (got.weight_off & (AFM_W8_ALIGN - 1ULL)) != 0ULL ||
      (got.scale_off & (AFM_W8_ALIGN - 1ULL)) != 0ULL ||
      (got.has_bias && (got.bias_off & (AFM_W8_ALIGN - 1ULL)) != 0ULL) ||
      got_slab_bytes < exp_sb) {
    return false;
  }
  if (expected_out) *expected_out = exp;
  if (expected_slab_bytes) *expected_slab_bytes = exp_sb;
  return true;
}

#if AFM_W8_HAS_CUDA
inline int32_t w8_get_device_sm_cached(int dev, bool capturing, uint32_t* out_sm) noexcept {
  static constexpr int kMaxDevs = 32;
  if (!out_sm || dev < 0 || dev >= kMaxDevs) return AFM_W8_ERR_INVALID_ARG;
  static std::atomic<uint32_t> cached_sm[kMaxDevs]{};
  const uint32_t v = cached_sm[dev].load(std::memory_order_acquire);
  if (v != 0u) {
    *out_sm = v;
    return AFM_W8_OK;
  }
  if (capturing) return AFM_W8_ERR_CAPTURE_UNSAFE;
  int maj = 0;
  int min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return AFM_W8_ERR_CUDA;
  }
  if (maj <= 0 || min < 0) return AFM_W8_ERR_CUDA;
  const uint32_t sm = static_cast<uint32_t>(maj * 10 + min);
  cached_sm[dev].store(sm, std::memory_order_release);
  *out_sm = sm;
  return AFM_W8_OK;
}
#endif

}  // namespace

uint16_t f32_to_bf16_rn(float x) noexcept {
  const uint32_t bits = f32_bits(x);
  const uint32_t exp = bits & 0x7F800000u;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 0x7F800000u && mant != 0u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);  // Preserve quiet NaN.
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  const uint32_t rounding_bias = 0x00007FFFu + lsb;
  return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

float bf16_to_f32(uint16_t b) noexcept {
  return bits_f32(static_cast<uint32_t>(b) << 16);
}

uint8_t f32_to_e4m3fn_rn(float x) noexcept {
  if (!std::isfinite(x)) return 0x7Fu;
  const uint32_t bits = f32_bits(x);
  const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
  const float ax = std::fabs(x);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ax < (1.0f / 1024.0f)) return sign;
  if (ax < (1.0f / 64.0f)) {
    const uint32_t iq = static_cast<uint32_t>(round_even_f32(ax * 512.0f));
    if (iq >= 8u) return static_cast<uint8_t>(sign | (1u << 3));
    return static_cast<uint8_t>(sign | iq);
  }
  const uint32_t abits = bits & 0x7FFFFFFFu;
  uint32_t exp = (abits >> 23) & 0xFFu;
  const uint32_t mant = abits & 0x7FFFFFu;
  const uint32_t round_bit = 0x80000u;
  const uint32_t sticky = mant & 0x7FFFFu;
  const uint32_t lsb = (mant >> 20) & 1u;
  uint32_t man3 = mant >> 20;
  if ((mant & round_bit) && (sticky != 0u || lsb != 0u)) {
    man3 += 1u;
    if (man3 == 8u) {
      man3 = 0u;
      exp += 1u;
    }
  }
  const int e4 = static_cast<int>(exp) - 120;
  if (e4 > 15 || (e4 == 15 && man3 >= 6u)) {
    return static_cast<uint8_t>(sign | 0x7Eu);
  }
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | man3);
}

float e4m3fn_to_f32(uint8_t c) noexcept {
  const uint32_t sign = static_cast<uint32_t>(c & 0x80u) << 24;
  const uint32_t em = static_cast<uint32_t>(c & 0x7Fu);
  if (em == 0x7Fu) return bits_f32(0x7FC00000u);  // Canonical quiet NaN.
  const uint32_t exp = em >> 3;
  const uint32_t man = em & 0x7u;
  if (exp == 0u) {
    const float v = static_cast<float>(man) * (1.0f / 512.0f);
    return (sign != 0u) ? -v : v;
  }
  return bits_f32(sign | ((exp + 120u) << 23) | (man << 20));
}

uint8_t amax_to_ue8m0(float amax, float* out_inv_scale) noexcept {
  if (!(amax > 0.0f) || !std::isfinite(amax)) {
    if (out_inv_scale) *out_inv_scale = 0.0f;
    return 127u;  // 2^0 = 1.0f safe zero-group scale.
  }
  const float need = amax * (1.0f / 448.0f);
  if (need <= bits_f32(0x00800000u)) {
    if (out_inv_scale) *out_inv_scale = bits_f32((254u - 1u) << 23);
    return 1u;
  }
  uint32_t exp = (f32_bits(need) + 0x007FFFFFu) >> 23;
  if (exp < 1u) exp = 1u;
  if (exp > 254u) exp = 254u;
  if (out_inv_scale) {
    *out_inv_scale = (exp == 254u) ? bits_f32(0x00400000u) : bits_f32((254u - exp) << 23);
  }
  return static_cast<uint8_t>(exp);
}

float ue8m0_to_f32(uint8_t e) noexcept {
  if (e == 255u) return bits_f32(0x7FC00000u);  // NaN exponent.
  if (e == 0u) return bits_f32(0x00400000u);    // 2^-127.
  return bits_f32(static_cast<uint32_t>(e) << 23);
}

int32_t w8_query_v1(AfmW8PlanV1* plan) noexcept {
  const int32_t rc = validate_plan_base(plan, /*enforce_firewall=*/false, /*is_fwd=*/false);
  if (rc != AFM_W8_OK) return rc;
  uint64_t sb = 0ULL;
  const int32_t lrc = compute_row_layout(plan->format, plan->row_desc, &sb);
  if (lrc != AFM_W8_OK) return lrc;
  plan->slab_bytes = sb;
  return AFM_W8_OK;
}

int32_t w8_quantize_host(
    const AfmW8PlanV1* plan,
    const float* src_w,
    const float* src_bias_opt,
    uint8_t* dst_slab,
    uint64_t dst_slab_bytes) noexcept {
  const int32_t rc = validate_plan_base(plan, /*enforce_firewall=*/true, /*is_fwd=*/false);
  if (rc != AFM_W8_OK) return rc;
  if (!src_w || !dst_slab) return AFM_W8_ERR_INVALID_ARG;
  AfmW8RowV1 row{};
  uint64_t need_sb = 0ULL;
  if (!row_layout_matches(plan->format, *plan->row_desc, dst_slab_bytes, &row, &need_sb)) {
    return AFM_W8_ERR_INVALID_ARG;
  }
  if (row.has_bias && !src_bias_opt) return AFM_W8_ERR_INVALID_ARG;
  if (!row.has_bias && src_bias_opt) return AFM_W8_ERR_INVALID_ARG;

  const uint64_t gsz = group_size_for_format(plan->format);
  uint8_t* w_dst = dst_slab + row.weight_off;
  uint8_t* s_dst = dst_slab + row.scale_off;
  const float min_bf16 = min_positive_normal_bf16_f32();

  for (uint64_t n = 0ULL; n < row.out_features; ++n) {
    const float* src_row = src_w + n * row.in_features;
    uint8_t* q_row = w_dst + n * row.padded_in;
    for (uint64_t g = 0ULL; g < row.n_groups; ++g) {
      const uint64_t k0 = g * gsz;
      float amax = 0.0f;
      for (uint64_t j = 0ULL; j < gsz; ++j) {
        const uint64_t col = k0 + j;
        if (col < row.in_features) {
          const float v = src_row[col];
          if (!std::isfinite(v)) return AFM_W8_ERR_NONFINITE_SCALE;
          amax = std::max(amax, std::fabs(v));
        }
      }

      if (plan->format == AFM_W8_FMT_INT8_G128) {
        auto* s_bf16 = reinterpret_cast<uint16_t*>(s_dst) + n * row.n_groups + g;
        if (amax == 0.0f) {
          *s_bf16 = f32_to_bf16_rn(1.0f);
          std::memset(q_row + k0, 0, static_cast<size_t>(gsz));
          continue;
        }
        float scale_raw = amax / 127.0f;
        if (!std::isfinite(scale_raw) || scale_raw <= 0.0f) {
          return AFM_W8_ERR_NONFINITE_SCALE;
        }
        uint16_t sb = f32_to_bf16_rn(scale_raw);
        float s_eff = bf16_to_f32(sb);
        if (!std::isfinite(s_eff)) return AFM_W8_ERR_NONFINITE_SCALE;
        if (s_eff <= 0.0f) {
          sb = f32_to_bf16_rn(min_bf16);
          s_eff = bf16_to_f32(sb);
        }
        const float inv_s = 1.0f / s_eff;
        if (!std::isfinite(inv_s)) return AFM_W8_ERR_NONFINITE_SCALE;
        *s_bf16 = sb;
        auto* qi_row = reinterpret_cast<int8_t*>(q_row + k0);
        for (uint64_t j = 0ULL; j < gsz; ++j) {
          const uint64_t col = k0 + j;
          if (col >= row.in_features) {
            qi_row[j] = 0;
          } else {
            const float qf = round_even_f32(src_row[col] * inv_s);
            const float qc = std::max(-127.0f, std::min(127.0f, qf));
            qi_row[j] = static_cast<int8_t>(qc);
          }
        }
      } else {
        // AFM_W8_FMT_E4M3_G32
        float inv_s = 0.0f;
        if (row.scale_dtype == AFM_W8_SCALE_UE8M0) {
          const uint8_t se = amax_to_ue8m0(amax, &inv_s);
          const float s_eff = ue8m0_to_f32(se);
          if (!std::isfinite(s_eff) || s_eff <= 0.0f) return AFM_W8_ERR_NONFINITE_SCALE;
          s_dst[n * row.n_groups + g] = se;
          if (amax == 0.0f) {
            std::memset(q_row + k0, 0, static_cast<size_t>(gsz));
            continue;
          }
        } else {
          auto* s_bf16 = reinterpret_cast<uint16_t*>(s_dst) + n * row.n_groups + g;
          if (amax == 0.0f) {
            *s_bf16 = f32_to_bf16_rn(1.0f);
            std::memset(q_row + k0, 0, static_cast<size_t>(gsz));
            continue;
          }
          float scale_raw = amax / 448.0f;
          if (!std::isfinite(scale_raw) || scale_raw <= 0.0f) {
            return AFM_W8_ERR_NONFINITE_SCALE;
          }
          uint16_t sb = f32_to_bf16_rn(scale_raw);
          float s_eff = bf16_to_f32(sb);
          if (!std::isfinite(s_eff)) return AFM_W8_ERR_NONFINITE_SCALE;
          if (s_eff <= 0.0f) {
            sb = f32_to_bf16_rn(min_bf16);
            s_eff = bf16_to_f32(sb);
          }
          inv_s = 1.0f / s_eff;
          if (!std::isfinite(inv_s)) return AFM_W8_ERR_NONFINITE_SCALE;
          *s_bf16 = sb;
        }
        for (uint64_t j = 0ULL; j < gsz; ++j) {
          const uint64_t col = k0 + j;
          q_row[k0 + j] = (col >= row.in_features) ? 0u : f32_to_e4m3fn_rn(src_row[col] * inv_s);
        }
      }
    }
  }

  if (row.has_bias) {
    std::memcpy(
        dst_slab + row.bias_off,
        src_bias_opt,
        static_cast<size_t>(row.out_features) * sizeof(float));
  }
  return AFM_W8_OK;
}

int32_t w8_fwd_host_ref(
    const AfmW8PlanV1* plan,
    const float* x_in,
    const uint8_t* src_slab,
    uint64_t src_slab_bytes,
    float* out_f32) noexcept {
  const int32_t rc = validate_plan_base(plan, /*enforce_firewall=*/true, /*is_fwd=*/true);
  if (rc != AFM_W8_OK) return rc;
  if (!x_in || !src_slab || !out_f32) return AFM_W8_ERR_INVALID_ARG;
  AfmW8RowV1 row{};
  uint64_t need_sb = 0ULL;
  if (!row_layout_matches(plan->format, *plan->row_desc, src_slab_bytes, &row, &need_sb)) {
    return AFM_W8_ERR_INVALID_ARG;
  }

  const uint64_t gsz = group_size_for_format(plan->format);
  const uint8_t* w_src = src_slab + row.weight_off;
  const uint8_t* s_src = src_slab + row.scale_off;
  const float* b_src = row.has_bias
      ? reinterpret_cast<const float*>(src_slab + row.bias_off)
      : nullptr;
  const bool is_swiglu = (plan->flags & AFM_W8_FLAG_SWIGLU) != 0u;
  const uint64_t out_eff = is_swiglu ? (row.out_features / 2ULL) : row.out_features;

  auto load_scale = [&](uint64_t n, uint64_t g) noexcept -> float {
    if (row.scale_dtype == AFM_W8_SCALE_UE8M0) {
      return ue8m0_to_f32(s_src[n * row.n_groups + g]);
    }
    return bf16_to_f32(reinterpret_cast<const uint16_t*>(s_src)[n * row.n_groups + g]);
  };

  auto dot_row = [&](uint64_t m, uint64_t n) noexcept -> float {
    const float* xr = x_in + m * row.in_features;
    const uint8_t* qr = w_src + n * row.padded_in;
    float acc = 0.0f;
    for (uint64_t g = 0ULL; g < row.n_groups; ++g) {
      const float s = load_scale(n, g);
      const uint64_t k0 = g * gsz;
      const uint64_t k_end = std::min<uint64_t>(k0 + gsz, row.in_features);
      for (uint64_t k = k0; k < k_end; ++k) {
        const float wv = (plan->format == AFM_W8_FMT_INT8_G128)
            ? static_cast<float>(reinterpret_cast<const int8_t*>(qr)[k]) * s
            : e4m3fn_to_f32(qr[k]) * s;
        acc = std::fma(xr[k], wv, acc);
      }
    }
    return acc + (b_src ? b_src[n] : 0.0f);
  };

  // Reject any non-finite scale before computing outputs.
  for (uint64_t n = 0ULL; n < row.out_features; ++n) {
    for (uint64_t g = 0ULL; g < row.n_groups; ++g) {
      const float s = load_scale(n, g);
      if (!std::isfinite(s) || s <= 0.0f) return AFM_W8_ERR_NONFINITE_SCALE;
    }
  }

  for (uint64_t m = 0ULL; m < plan->m_tokens; ++m) {
    for (uint64_t h = 0ULL; h < out_eff; ++h) {
      if (is_swiglu) {
        const float g_val = dot_row(m, h);
        const float u_val = dot_row(m, h + out_eff);
        const float silu_g = g_val / (1.0f + std::exp(-g_val));
        out_f32[m * out_eff + h] = silu_g * u_val;
      } else {
        out_f32[m * out_eff + h] = dot_row(m, h);
      }
    }
  }
  return AFM_W8_OK;
}

int32_t w8_pack_v1(const AfmW8PlanV1* plan, void* stream) noexcept {
  const int32_t rc = validate_plan_base(plan, /*enforce_firewall=*/true, /*is_fwd=*/false);
  if (rc != AFM_W8_OK) return rc;
  AfmW8RowV1 row{};
  uint64_t need_sb = 0ULL;
  if (!row_layout_matches(plan->format, *plan->row_desc, plan->slab_bytes, &row, &need_sb)) {
    return AFM_W8_ERR_INVALID_ARG;
  }
  if (!plan->x_or_src_w || !ptr_aligned(plan->slab_ptr, AFM_W8_ALIGN)) {
    return AFM_W8_ERR_INVALID_ARG;
  }
  if (row.has_bias && !plan->out_ptr) return AFM_W8_ERR_INVALID_ARG;
  if (!row.has_bias && plan->out_ptr) return AFM_W8_ERR_INVALID_ARG;

  const uint64_t src_elem_b = (plan->flags & AFM_W8_FLAG_X_IN_FP32) ? 4ULL : 2ULL;
  uint64_t src_bytes = 0ULL;
  if (!mul3(row.out_features, row.in_features, src_elem_b, &src_bytes)) {
    return AFM_W8_ERR_OVERFLOW;
  }
  if (ranges_overlap(plan->slab_ptr, plan->slab_bytes, plan->x_or_src_w, src_bytes)) {
    return AFM_W8_ERR_INVALID_ARG;
  }
  if (row.has_bias &&
      ranges_overlap(plan->slab_ptr, plan->slab_bytes, plan->out_ptr, static_cast<uint64_t>(row.out_features) * 4ULL)) {
    return AFM_W8_ERR_INVALID_ARG;
  }

#if !AFM_W8_HAS_CUDA
  (void)stream;
  return AFM_W8_ERR_UNSUPPORTED_ARCH;
#else
  cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap) != cudaSuccess) return AFM_W8_ERR_CUDA;
  if (cap != cudaStreamCaptureStatusNone) return AFM_W8_ERR_CAPTURE_UNSAFE;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return AFM_W8_ERR_CUDA;
  uint32_t dev_sm = 0u;
  const int32_t sm_rc = w8_get_device_sm_cached(dev, /*capturing=*/false, &dev_sm);
  if (sm_rc != AFM_W8_OK) return sm_rc;
  if (plan->arch_id > dev_sm) return AFM_W8_ERR_UNSUPPORTED_ARCH;

  return w8_pack_cuda(*plan, row, static_cast<uint8_t*>(plan->slab_ptr), dev, cu_stream);
#endif
}

int32_t w8_fwd_v1(const AfmW8PlanV1* plan, void* stream) noexcept {
  const int32_t rc = validate_plan_base(plan, /*enforce_firewall=*/true, /*is_fwd=*/true);
  if (rc != AFM_W8_OK) return rc;
  AfmW8RowV1 row{};
  uint64_t need_sb = 0ULL;
  if (!row_layout_matches(plan->format, *plan->row_desc, plan->slab_bytes, &row, &need_sb)) {
    return AFM_W8_ERR_INVALID_ARG;
  }
  if (!plan->x_or_src_w || !plan->out_ptr || !ptr_aligned(plan->slab_ptr, AFM_W8_ALIGN)) {
    return AFM_W8_ERR_INVALID_ARG;
  }

  const bool is_swiglu = (plan->flags & AFM_W8_FLAG_SWIGLU) != 0u;
  const uint64_t out_eff = is_swiglu ? (row.out_features / 2ULL) : row.out_features;
  const uint64_t in_elem_b = (plan->flags & AFM_W8_FLAG_X_IN_FP32) ? 4ULL : 2ULL;
  const uint64_t out_elem_b = (plan->flags & AFM_W8_FLAG_OUT_FP32) ? 4ULL : 2ULL;
  uint64_t x_bytes = 0ULL;
  uint64_t o_bytes = 0ULL;
  if (!mul3(plan->m_tokens, row.in_features, in_elem_b, &x_bytes) ||
      !mul3(plan->m_tokens, out_eff, out_elem_b, &o_bytes)) {
    return AFM_W8_ERR_OVERFLOW;
  }
  if (ranges_overlap(plan->out_ptr, o_bytes, plan->x_or_src_w, x_bytes) ||
      ranges_overlap(plan->out_ptr, o_bytes, plan->slab_ptr, plan->slab_bytes) ||
      ranges_overlap(plan->x_or_src_w, x_bytes, plan->slab_ptr, plan->slab_bytes)) {
    return AFM_W8_ERR_INVALID_ARG;
  }

#if !AFM_W8_HAS_CUDA
  (void)stream;
  return AFM_W8_ERR_UNSUPPORTED_ARCH;
#else
  cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap) != cudaSuccess) return AFM_W8_ERR_CUDA;
  const bool capturing = (cap != cudaStreamCaptureStatusNone);

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return AFM_W8_ERR_CUDA;
  uint32_t dev_sm = 0u;
  const int32_t sm_rc = w8_get_device_sm_cached(dev, capturing, &dev_sm);
  if (sm_rc != AFM_W8_OK) return sm_rc;
  if (plan->arch_id > dev_sm) return AFM_W8_ERR_UNSUPPORTED_ARCH;

  return w8_fwd_cuda(*plan, row, static_cast<const uint8_t*>(plan->slab_ptr), dev, cu_stream);
#endif
}

}  // namespace ariax_formers::w8
