// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Native CUDA ProteinMPNN / SolubleMPNN / LigandMPNN-decoder engine.
// Pure C++/CUDA core (ZERO PyTorch/JAX headers).
//
// Key architectural properties:
//   - Stage 1 (ProteinFeatures): virtual Cb, deterministic ascending-j Ca kNN
//     (<= 8.3 KiB static SMEM, zero [L, L] buffer), O(LK) 25-pair RBFs (pair 0
//     uses D_neighbors matching upstream _dist), direct pos_lut[66, 16] lookup.
//   - Stage 2 (3x EncLayer): split W1=[W1_self|W1_edge|W1_nbr] and W11
//     factorization (node terms computed in O(L), layer 0 skips zero h_V^(0)).
//   - Stage 3 (96x W1-factorized persistent 3x DecLayer sampler):
//       * Precomputes P_e[3, G, L, K, 128] and P_v0[3, G, L, 128] ONCE.
//       * Folds W1_s @ W_s into L_s[3, 22, 128] (row 21 = 0 sentinel).
//       * Replaces O(BL^3) order_mask_backward einsum with O(BL) rank[b, node].
//       * Persistent L2-resident kernel (grid = B, block = 256) executes all
//         decoding steps / tied groups on-device with zero host syncs.
//       * PRECISE_FP32 (default): coalesced [in, out] SIMT with 8x weight reuse.
//       * FAST_BF16: native mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32 on
//         sm_80/86/89/90a/120a with FP32 norms, GELU, residuals, and logits.
//       * Static SMEM <= 21 KiB, zero dynamic allocations, CUDA Graph capture safe.

#include "../../abi/afm_mpnn_api.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

#if defined(__CUDACC__)
#define MPNN_LAUNCH(kernel, grid, block, smem, stream, ...) \
  kernel<<<grid, block, smem, stream>>>(__VA_ARGS__)
#else
#define MPNN_LAUNCH(kernel, grid, block, smem, stream, ...) \
  do {                                                      \
    (void)(grid);                                           \
    (void)(block);                                          \
    (void)(smem);                                           \
    (void)(stream);                                         \
    if (false) {                                            \
      kernel(__VA_ARGS__);                                  \
    }                                                       \
  } while (0)
#endif

#if defined(__CUDA_ARCH__) || defined(__clang__)
#define MPNN_UNROLL _Pragma("unroll")
#else
#define MPNN_UNROLL
#endif

__device__ inline void mpnn_atomic_min_i32(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__)
  atomicMin(addr, val);
#else
  if (val < *addr) *addr = val;
#endif
}

constexpr int kBf16TileStride = 136; // 128 + 8 bf16 padding (16B aligned rows)

// ============================================================================
// Host-side checked arithmetic, config validation, and slab/workspace layouts
// ============================================================================

inline bool mpnn_checked_add(uint64_t a, uint64_t b, uint64_t* out) {
  if (a > UINT64_MAX - b) return false;
  *out = a + b;
  return true;
}

inline bool mpnn_checked_mul(uint64_t a, uint64_t b, uint64_t* out) {
  if (a != 0ULL && b > UINT64_MAX / a) return false;
  *out = a * b;
  return true;
}

inline bool mpnn_add_aligned(uint64_t* cursor, uint64_t bytes, uint64_t* off_out) {
  uint64_t aligned = 0;
  if (!mpnn_checked_add(bytes, 255ULL, &aligned)) return false;
  aligned &= ~255ULL;
  if (off_out != nullptr) *off_out = *cursor;
  return mpnn_checked_add(*cursor, aligned, cursor);
}

inline bool mpnn_valid_arch(uint32_t arch_id) {
  return arch_id == 0u || arch_id == 80u || arch_id == 86u ||
         arch_id == 89u || arch_id == 90u || arch_id == 100u ||
         arch_id == 120u;
}

struct MpnnWsLayout {
  uint64_t coords_cb;      // [G, L, 3] f32
  uint64_t d_nbr;          // [G, L, K] f32
  uint64_t enc_h_v_tmp;    // [G, L, C] act
  uint64_t enc_p_self;     // [G, L, C] f32
  uint64_t enc_p_nbr;      // [G, L, C] f32
  uint64_t h_v_enc_int;    // [G, L, C] act (for fused sample_fwd)
  uint64_t h_e_enc_int;    // [G, L, K, C] act (for fused sample_fwd)
  uint64_t e_idx_int;      // [G, L, K] i32 (for fused sample_fwd)
  uint64_t p_e;            // [3, G, L, K, C] act
  uint64_t p_v0;           // [3, G, L, C] act
  uint64_t p_v;            // [2, B, L, C] act (layers 1..2)
  uint64_t h_v_stack;      // [3, B, L, C] act (outputs of layers 0..2)
  uint64_t rank;           // [B, L] i32
  uint64_t s_cur;          // [B, L] i32
  uint64_t total_bytes;
};

inline bool mpnn_compute_ws_layout(const AfmMpnnConfig* cfg, MpnnWsLayout* ws) {
  const bool shared_g = (cfg->flags & AFM_MPNN_FLAG_SHARED_GRAPH) != 0ULL;
  const bool is_bf16 = (cfg->flags & AFM_MPNN_FLAG_FAST_BF16) != 0ULL;
  const uint64_t G = shared_g ? 1ULL : static_cast<uint64_t>(cfg->B);
  const uint64_t B = static_cast<uint64_t>(cfg->B);
  const uint64_t L = static_cast<uint64_t>(cfg->L);
  const uint64_t K = static_cast<uint64_t>(cfg->K);
  const uint64_t C = static_cast<uint64_t>(cfg->C);
  const uint64_t ab = is_bf16 ? 2ULL : 4ULL;

  uint64_t GL = 0, GLK = 0, GLKC = 0, GLC = 0, BL = 0, BLC = 0;
  if (!mpnn_checked_mul(G, L, &GL)) return false;
  if (!mpnn_checked_mul(GL, K, &GLK)) return false;
  if (!mpnn_checked_mul(GLK, C, &GLKC)) return false;
  if (!mpnn_checked_mul(GL, C, &GLC)) return false;
  if (!mpnn_checked_mul(B, L, &BL)) return false;
  if (!mpnn_checked_mul(BL, C, &BLC)) return false;

  uint64_t b_cb = 0, b_dnbr = 0, b_glc_a = 0, b_glc_f = 0, b_glkc_a = 0;
  uint64_t b_glk_i = 0, b_pe = 0, b_pv0 = 0, b_pv = 0, b_hvs = 0, b_bl_i = 0;
  if (!mpnn_checked_mul(GL, 12ULL, &b_cb)) return false;
  if (!mpnn_checked_mul(GLK, 4ULL, &b_dnbr)) return false;
  if (!mpnn_checked_mul(GLC, ab, &b_glc_a)) return false;
  if (!mpnn_checked_mul(GLC, 4ULL, &b_glc_f)) return false;
  if (!mpnn_checked_mul(GLKC, ab, &b_glkc_a)) return false;
  if (!mpnn_checked_mul(GLK, 4ULL, &b_glk_i)) return false;
  if (!mpnn_checked_mul(3ULL, b_glkc_a, &b_pe)) return false;
  if (!mpnn_checked_mul(3ULL, b_glc_a, &b_pv0)) return false;
  if (!mpnn_checked_mul(BLC, ab, &b_pv)) return false;
  if (!mpnn_checked_mul(2ULL, b_pv, &b_pv)) return false;
  if (!mpnn_checked_mul(BLC, ab, &b_hvs)) return false;
  if (!mpnn_checked_mul(3ULL, b_hvs, &b_hvs)) return false;
  if (!mpnn_checked_mul(BL, 4ULL, &b_bl_i)) return false;

  uint64_t cur = 0;
  if (!mpnn_add_aligned(&cur, b_cb, &ws->coords_cb)) return false;
  if (!mpnn_add_aligned(&cur, b_dnbr, &ws->d_nbr)) return false;
  if (!mpnn_add_aligned(&cur, b_glc_a, &ws->enc_h_v_tmp)) return false;
  if (!mpnn_add_aligned(&cur, b_glc_f, &ws->enc_p_self)) return false;
  if (!mpnn_add_aligned(&cur, b_glc_f, &ws->enc_p_nbr)) return false;
  if (!mpnn_add_aligned(&cur, b_glc_a, &ws->h_v_enc_int)) return false;
  if (!mpnn_add_aligned(&cur, b_glkc_a, &ws->h_e_enc_int)) return false;
  if (!mpnn_add_aligned(&cur, b_glk_i, &ws->e_idx_int)) return false;
  if (!mpnn_add_aligned(&cur, b_pe, &ws->p_e)) return false;
  if (!mpnn_add_aligned(&cur, b_pv0, &ws->p_v0)) return false;
  if (!mpnn_add_aligned(&cur, b_pv, &ws->p_v)) return false;
  if (!mpnn_add_aligned(&cur, b_hvs, &ws->h_v_stack)) return false;
  if (!mpnn_add_aligned(&cur, b_bl_i, &ws->rank)) return false;
  if (!mpnn_add_aligned(&cur, b_bl_i, &ws->s_cur)) return false;
  ws->total_bytes = cur;
  return true;
}

inline int32_t mpnn_check_slab_header(
    const AfmMpnnConfig* cfg, const void* slab, AfmMpnnSlabOffsets* out_off) {
  if (slab == nullptr) return AFM_MPNN_ERR_INVALID_ARG;
  if (afm_mpnn_slab_offsets(cfg, out_off) != AFM_MPNN_OK) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  AfmMpnnSlabHeader hdr{};
#if defined(__CUDACC__)
  cudaPointerAttributes attr{};
  const cudaError_t attr_rc = cudaPointerGetAttributes(&attr, slab);
  if (attr_rc != cudaSuccess) {
    (void)cudaGetLastError();
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  if (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged) {
    // Capture-safe: never dereference or copy device/managed memory on the host.
    if ((reinterpret_cast<uintptr_t>(slab) & 15ULL) != 0ULL) {
      return AFM_MPNN_ERR_INVALID_ARG;
    }
    return AFM_MPNN_OK;
  }
  std::memcpy(&hdr, slab, sizeof(hdr));
#else
  std::memcpy(&hdr, slab, sizeof(hdr));
#endif
  const uint32_t want_bf16 =
      (cfg->flags & AFM_MPNN_FLAG_FAST_BF16) != 0ULL ? 1u : 0u;
  if (hdr.magic[0] != AFM_MPNN_SLAB_MAGIC0 ||
      hdr.magic[1] != AFM_MPNN_SLAB_MAGIC1 ||
      hdr.api_version != AFM_MPNN_API_VERSION ||
      hdr.is_bf16 != want_bf16 ||
      hdr.C != cfg->C ||
      hdr.num_enc != cfg->num_enc ||
      hdr.num_dec != cfg->num_dec ||
      hdr.num_rbf != cfg->num_rbf ||
      hdr.vocab != cfg->vocab ||
      hdr.slab_bytes < out_off->slab_bytes) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  return AFM_MPNN_OK;
}

inline const uint8_t* mpnn_slab_ptr(const void* slab, uint64_t off) {
  return static_cast<const uint8_t*>(slab) + off;
}

inline uint8_t* mpnn_ws_ptr(void* ws, uint64_t off) {
  return static_cast<uint8_t*>(ws) + off;
}

// ============================================================================
// Device low-level math, BF16 conversion, Philox4x32-10, and warp reductions
// ============================================================================

__device__ __forceinline__ float mpnn_gelu_f32(float x) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

__device__ __forceinline__ float mpnn_bf16_bits_to_f32(uint16_t bits) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
#else
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
#endif
}

__device__ __forceinline__ uint16_t mpnn_f32_to_bf16_bits(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t r = 0;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(x), "f"(x));
  return static_cast<uint16_t>(r & 0xFFFFu);
#else
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  uint32_t round_bias = 0x00007FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + round_bias) >> 16);
#endif
}

template <bool IsBf16>
struct MpnnScalar;

template <>
struct MpnnScalar<false> {
  __device__ __forceinline__ static float load(const void* base, uint64_t idx) {
    return static_cast<const float*>(base)[idx];
  }
  __device__ __forceinline__ static void store(void* base, uint64_t idx, float v) {
    static_cast<float*>(base)[idx] = v;
  }
};

template <>
struct MpnnScalar<true> {
  __device__ __forceinline__ static float load(const void* base, uint64_t idx) {
    return mpnn_bf16_bits_to_f32(static_cast<const uint16_t*>(base)[idx]);
  }
  __device__ __forceinline__ static void store(void* base, uint64_t idx, float v) {
    static_cast<uint16_t*>(base)[idx] = mpnn_f32_to_bf16_bits(v);
  }
};

// Loads matrix element W[out, in]:
//   IsBf16 == false (PRECISE_FP32): slab holds transposed [in, out].
//   IsBf16 == true  (FAST_BF16):    slab holds native [out, in].
template <bool IsBf16>
__device__ __forceinline__ float mpnn_load_w(
    const void* w, int out_idx, int in_idx, int out_dim, int in_dim) {
  if constexpr (IsBf16) {
    (void)out_dim;
    return MpnnScalar<true>::load(
        w, static_cast<uint64_t>(out_idx) * static_cast<uint64_t>(in_dim) +
               static_cast<uint64_t>(in_idx));
  } else {
    (void)in_dim;
    return MpnnScalar<false>::load(
        w, static_cast<uint64_t>(in_idx) * static_cast<uint64_t>(out_dim) +
               static_cast<uint64_t>(out_idx));
  }
}

__device__ __forceinline__ float mpnn_warp_sum(float v) {
#if defined(__CUDA_ARCH__)
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
#endif
  return v;
}

__device__ __forceinline__ float mpnn_warp_max(float v) {
#if defined(__CUDA_ARCH__)
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  }
#endif
  return v;
}

__device__ __forceinline__ uint64_t mpnn_warp_min_u64(uint64_t v) {
#if defined(__CUDA_ARCH__)
  unsigned long long uv = static_cast<unsigned long long>(v);
  for (int mask = 16; mask > 0; mask >>= 1) {
    unsigned long long other = __shfl_xor_sync(0xFFFFFFFFu, uv, mask);
    if (other < uv) uv = other;
  }
  return static_cast<uint64_t>(uv);
#else
  return v;
#endif
}

__device__ __forceinline__ uint64_t mpnn_pack_dist_idx(float d, uint32_t j) {
  uint32_t bits = 0u;
  if (d != 0.0f) {
#if defined(__CUDA_ARCH__)
    bits = static_cast<uint32_t>(__float_as_uint(d));
#else
    std::memcpy(&bits, &d, sizeof(bits));
#endif
  }
  return (static_cast<uint64_t>(bits) << 32) | static_cast<uint64_t>(j);
}

__device__ __forceinline__ float mpnn_bits_to_f32(uint32_t bits) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(bits);
#else
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

__device__ __forceinline__ uint32_t mpnn_umulhi(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__)
  return __umulhi(a, b);
#else
  return static_cast<uint32_t>(
      (static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
#endif
}

// Standard Philox4x32-10 PRNG (Salmon et al. SC11).
__device__ __forceinline__ void mpnn_philox4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1,
    uint32_t* o0, uint32_t* o1, uint32_t* o2, uint32_t* o3) {
  constexpr uint32_t kM0 = 0xD2511F53u;
  constexpr uint32_t kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u;
  constexpr uint32_t kW1 = 0xBB67AE85u;
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = mpnn_umulhi(kM0, c0);
    const uint32_t lo0 = kM0 * c0;
    const uint32_t hi1 = mpnn_umulhi(kM1, c2);
    const uint32_t lo1 = kM1 * c2;
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += kW0;
    k1 += kW1;
  }
  *o0 = c0;
  *o1 = c1;
  *o2 = c2;
  *o3 = c3;
}

__device__ __forceinline__ float mpnn_u32_to_open01(uint32_t r) {
  return (static_cast<float>(r >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

// ============================================================================
// Block-cooperative linear / LayerNorm helpers (256 threads = 8 warps)
// ============================================================================

__device__ __forceinline__ void mpnn_layernorm128_block(
    float* s_x,
    const float* gamma,
    const float* beta,
    float eps,
    float* s_red,
    int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float sum = (tid < 128) ? s_x[tid] : 0.0f;
  sum = mpnn_warp_sum(sum);
  if (lane == 0) s_red[warp] = sum;
  __syncthreads();
  float mean = 0.0f;
  if (tid < 128) {
    mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f);
  }
  __syncthreads();
  float d = (tid < 128) ? (s_x[tid] - mean) : 0.0f;
  float sq = d * d;
  sq = mpnn_warp_sum(sq);
  if (lane == 0) s_red[warp] = sq;
  __syncthreads();
  if (tid < 128) {
    const float var = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f);
    const float inv_std = rsqrtf(var + eps);
    s_x[tid] = d * inv_std * gamma[tid] + beta[tid];
  }
  __syncthreads();
}

template <bool IsBf16>
__device__ __forceinline__ void mpnn_matvec_128_to_128(
    const float* s_x,
    const void* w,
    const float* b,
    float* s_out,
    int tid) {
  if constexpr (IsBf16) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* wb = static_cast<const uint16_t*>(w);
    for (int o = warp; o < 128; o += 8) {
      const uint16_t* row = wb + o * 128;
      float acc = 0.0f;
      MPNN_UNROLL
      for (int c = lane; c < 128; c += 32) {
        acc += mpnn_bf16_bits_to_f32(row[c]) * s_x[c];
      }
      acc = mpnn_warp_sum(acc);
      if (lane == 0) s_out[o] = acc + (b != nullptr ? b[o] : 0.0f);
    }
  } else {
    if (tid < 128) {
      const float* wf = static_cast<const float*>(w);
      float acc = (b != nullptr) ? b[tid] : 0.0f;
      for (int d = 0; d < 128; ++d) {
        acc += wf[d * 128 + tid] * s_x[d];
      }
      s_out[tid] = acc;
    }
  }
}

template <bool IsBf16>
__device__ __forceinline__ void mpnn_ffn_128_512_128(
    const float* s_x,
    const void* w_in,
    const float* b_in,
    const void* w_out,
    const float* b_out,
    float* s_ff,
    float* s_out,
    float* s_half,
    int tid) {
  if constexpr (IsBf16) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* win = static_cast<const uint16_t*>(w_in);
    for (int o = warp; o < 512; o += 8) {
      const uint16_t* row = win + o * 128;
      float acc = 0.0f;
      MPNN_UNROLL
      for (int c = lane; c < 128; c += 32) {
        acc += mpnn_bf16_bits_to_f32(row[c]) * s_x[c];
      }
      acc = mpnn_warp_sum(acc);
      if (lane == 0) s_ff[o] = mpnn_gelu_f32(acc + b_in[o]);
    }
    __syncthreads();
    const uint16_t* wout = static_cast<const uint16_t*>(w_out);
    for (int o = warp; o < 128; o += 8) {
      const uint16_t* row = wout + o * 512;
      float acc = 0.0f;
      MPNN_UNROLL
      for (int c = lane; c < 512; c += 32) {
        acc += mpnn_bf16_bits_to_f32(row[c]) * s_ff[c];
      }
      acc = mpnn_warp_sum(acc);
      if (lane == 0) s_out[o] = acc + b_out[o];
    }
    (void)s_half;
  } else {
    const float* win = static_cast<const float*>(w_in);
    float a0 = b_in[tid];
    float a1 = b_in[tid + 256];
    for (int d = 0; d < 128; ++d) {
      const float x = s_x[d];
      const float* row = win + d * 512;
      a0 += row[tid] * x;
      a1 += row[tid + 256] * x;
    }
    s_ff[tid] = mpnn_gelu_f32(a0);
    s_ff[tid + 256] = mpnn_gelu_f32(a1);
    __syncthreads();

    const float* wout = static_cast<const float*>(w_out);
    const int half = tid >> 7;
    const int oc = tid & 127;
    const int d0 = half * 256;
    float acc = 0.0f;
    for (int d = d0; d < d0 + 256; ++d) {
      acc += wout[d * 128 + oc] * s_ff[d];
    }
    if (half == 1) {
      s_half[oc] = acc;
    } else {
      s_out[oc] = acc + b_out[oc];
    }
    __syncthreads();
    if (tid < 128) {
      s_out[tid] += s_half[tid];
    }
  }
  __syncthreads();
}

// ============================================================================
// Tensor-Core mma.sync.m16n8k16 helper for [<=16, 128] @ [128, 128]^T
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mpnn_mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

// Core matmul kernel helper: computes c0[4] (n0..n0+7) & c1[4] (n0+8..n0+15) for
// BF16 path, or acc[8] (rows r0..r0+7, col oc) for FP32 path.
template <bool IsBf16>
__device__ __forceinline__ void mpnn_bf16_gemm_accum(
    int k_cnt,
    const uint16_t* s_x,
    const uint16_t* w,
    int n0,
    int g,
    int t4,
    float c0[4],
    float c1[4]) {
  const int n1 = n0 + 8;
  c0[0] = 0.0f; c0[1] = 0.0f; c0[2] = 0.0f; c0[3] = 0.0f;
  c1[0] = 0.0f; c1[1] = 0.0f; c1[2] = 0.0f; c1[3] = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  (void)k_cnt;
  const uint32_t* w_u32_0 = reinterpret_cast<const uint32_t*>(w + (n0 + g) * 128);
  const uint32_t* w_u32_1 = reinterpret_cast<const uint32_t*>(w + (n1 + g) * 128);
  for (int k = 0; k < 128; k += 16) {
    const int col0 = k + t4 * 2;
    const int col1 = col0 + 8;
    uint32_t a[4];
    a[0] = *reinterpret_cast<const uint32_t*>(s_x + g * kBf16TileStride + col0);
    a[1] = *reinterpret_cast<const uint32_t*>(s_x + (g + 8) * kBf16TileStride + col0);
    a[2] = *reinterpret_cast<const uint32_t*>(s_x + g * kBf16TileStride + col1);
    a[3] = *reinterpret_cast<const uint32_t*>(s_x + (g + 8) * kBf16TileStride + col1);
    uint32_t b0[2] = {w_u32_0[col0 >> 1], w_u32_0[col1 >> 1]};
    uint32_t b1[2] = {w_u32_1[col0 >> 1], w_u32_1[col1 >> 1]};
    mpnn_mma_m16n8k16_bf16(c0, a, b0);
    mpnn_mma_m16n8k16_bf16(c1, a, b1);
  }
#else
  for (int k = 0; k < 128; ++k) {
    const float x0 = (g < k_cnt) ? mpnn_bf16_bits_to_f32(s_x[g * kBf16TileStride + k]) : 0.0f;
    const float x1 = ((g + 8) < k_cnt) ? mpnn_bf16_bits_to_f32(s_x[(g + 8) * kBf16TileStride + k]) : 0.0f;
    const float w00 = mpnn_bf16_bits_to_f32(w[(n0 + t4 * 2) * 128 + k]);
    const float w01 = mpnn_bf16_bits_to_f32(w[(n0 + t4 * 2 + 1) * 128 + k]);
    const float w10 = mpnn_bf16_bits_to_f32(w[(n1 + t4 * 2) * 128 + k]);
    const float w11 = mpnn_bf16_bits_to_f32(w[(n1 + t4 * 2 + 1) * 128 + k]);
    c0[0] += x0 * w00; c0[1] += x0 * w01; c0[2] += x1 * w00; c0[3] += x1 * w01;
    c1[0] += x0 * w10; c1[1] += x0 * w11; c1[2] += x1 * w10; c1[3] += x1 * w11;
  }
#endif
}

template <bool IsBf16, bool ApplyGelu>
__device__ __forceinline__ void mpnn_tile16_gemm_128x128(
    int k_cnt,
    const void* s_x_ptr,
    const void* w_ptr,
    const float* b_ptr,
    void* s_out_ptr,
    float* s_dh,
    float* s_red_tile,
    int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if constexpr (IsBf16) {
    const int n0 = warp * 16;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    float c0[4], c1[4];
    mpnn_bf16_gemm_accum<true>(
        k_cnt,
        static_cast<const uint16_t*>(s_x_ptr),
        static_cast<const uint16_t*>(w_ptr),
        n0, g, t4, c0, c1);
    const int oc00 = n0 + t4 * 2, oc01 = oc00 + 1;
    const int oc10 = n0 + 8 + t4 * 2, oc11 = oc10 + 1;
    const float b00 = b_ptr[oc00], b01 = b_ptr[oc01];
    const float b10 = b_ptr[oc10], b11 = b_ptr[oc11];
    c0[0] += b00; c0[1] += b01; c0[2] += b00; c0[3] += b01;
    c1[0] += b10; c1[1] += b11; c1[2] += b10; c1[3] += b11;

    if constexpr (ApplyGelu) {
      uint16_t* s_out = static_cast<uint16_t*>(s_out_ptr);
      if (g < k_cnt) {
        s_out[g * kBf16TileStride + oc00] = mpnn_f32_to_bf16_bits(mpnn_gelu_f32(c0[0]));
        s_out[g * kBf16TileStride + oc01] = mpnn_f32_to_bf16_bits(mpnn_gelu_f32(c0[1]));
        s_out[g * kBf16TileStride + oc10] = mpnn_f32_to_bf16_bits(mpnn_gelu_f32(c1[0]));
        s_out[g * kBf16TileStride + oc11] = mpnn_f32_to_bf16_bits(mpnn_gelu_f32(c1[1]));
      } else {
        s_out[g * kBf16TileStride + oc00] = 0u;
        s_out[g * kBf16TileStride + oc01] = 0u;
        s_out[g * kBf16TileStride + oc10] = 0u;
        s_out[g * kBf16TileStride + oc11] = 0u;
      }
      if ((g + 8) < k_cnt) {
        s_out[(g + 8) * kBf16TileStride + oc00] = mpnn_f32_to_bf16_bits(mpnn_gelu_f32(c0[2]));
        s_out[(g + 8) * kBf16TileStride + oc01] = mpnn_f32_to_bf16_bits(mpnn_gelu_f32(c0[3]));
        s_out[(g + 8) * kBf16TileStride + oc10] = mpnn_f32_to_bf16_bits(mpnn_gelu_f32(c1[2]));
        s_out[(g + 8) * kBf16TileStride + oc11] = mpnn_f32_to_bf16_bits(mpnn_gelu_f32(c1[3]));
      } else {
        s_out[(g + 8) * kBf16TileStride + oc00] = 0u;
        s_out[(g + 8) * kBf16TileStride + oc01] = 0u;
        s_out[(g + 8) * kBf16TileStride + oc10] = 0u;
        s_out[(g + 8) * kBf16TileStride + oc11] = 0u;
      }
    } else {
      float v00 = (g < k_cnt ? c0[0] : 0.0f) + ((g + 8) < k_cnt ? c0[2] : 0.0f);
      float v01 = (g < k_cnt ? c0[1] : 0.0f) + ((g + 8) < k_cnt ? c0[3] : 0.0f);
      float v10 = (g < k_cnt ? c1[0] : 0.0f) + ((g + 8) < k_cnt ? c1[2] : 0.0f);
      float v11 = (g < k_cnt ? c1[1] : 0.0f) + ((g + 8) < k_cnt ? c1[3] : 0.0f);
#if defined(__CUDA_ARCH__)
      for (int off = 16; off >= 4; off >>= 1) {
        v00 += __shfl_down_sync(0xFFFFFFFFu, v00, off);
        v01 += __shfl_down_sync(0xFFFFFFFFu, v01, off);
        v10 += __shfl_down_sync(0xFFFFFFFFu, v10, off);
        v11 += __shfl_down_sync(0xFFFFFFFFu, v11, off);
      }
      if (g == 0) {
        s_dh[oc00] += v00;
        s_dh[oc01] += v01;
        s_dh[oc10] += v10;
        s_dh[oc11] += v11;
      }
#else
      s_dh[oc00] += v00;
      s_dh[oc01] += v01;
      s_dh[oc10] += v10;
      s_dh[oc11] += v11;
#endif
    }
    (void)s_red_tile;
  } else {
    const float* s_x = static_cast<const float*>(s_x_ptr);
    const float* w = static_cast<const float*>(w_ptr);
    const int half = lane >> 4;
    const int oc = warp * 16 + (lane & 15);
    const int r0 = half * 8;
    const float bias = b_ptr[oc];
    float acc[8] = {bias, bias, bias, bias, bias, bias, bias, bias};
    for (int d = 0; d < 128; ++d) {
      const float wv = w[d * 128 + oc];
      MPNN_UNROLL
      for (int r = 0; r < 8; ++r) {
        acc[r] += wv * s_x[(r0 + r) * 128 + d];
      }
    }
    if constexpr (ApplyGelu) {
      float* s_out = static_cast<float*>(s_out_ptr);
      MPNN_UNROLL
      for (int r = 0; r < 8; ++r) {
        const int row = r0 + r;
        s_out[row * 128 + oc] = (row < k_cnt) ? mpnn_gelu_f32(acc[r]) : 0.0f;
      }
    } else {
      float sum = 0.0f;
      MPNN_UNROLL
      for (int r = 0; r < 8; ++r) {
        if (r0 + r < k_cnt) sum += acc[r];
      }
      if (half == 1) {
        s_red_tile[oc] = sum;
      } else {
        s_dh[oc] += sum;
      }
      __syncthreads();
      if (half == 0) {
        s_dh[oc] += s_red_tile[oc];
      }
    }
  }
}

// Masked reduction variant for EncLayer node message update:
// s_dh[oc] += sum_{r<k_cnt} s_matt[r] * (W3 @ s_h[r] + b3)[oc].
template <bool IsBf16>
__device__ __forceinline__ void mpnn_tile16_gemm_128x128_masked_sum(
    int k_cnt,
    const void* s_x_ptr,
    const void* w_ptr,
    const float* b_ptr,
    const float* s_matt,
    float* s_dh,
    float* s_red_tile,
    int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if constexpr (IsBf16) {
    const int n0 = warp * 16;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    float c0[4], c1[4];
    mpnn_bf16_gemm_accum<true>(
        k_cnt,
        static_cast<const uint16_t*>(s_x_ptr),
        static_cast<const uint16_t*>(w_ptr),
        n0, g, t4, c0, c1);
    const int oc00 = n0 + t4 * 2, oc01 = oc00 + 1;
    const int oc10 = n0 + 8 + t4 * 2, oc11 = oc10 + 1;
    const float m0 = (g < k_cnt) ? s_matt[g] : 0.0f;
    const float m1 = ((g + 8) < k_cnt) ? s_matt[g + 8] : 0.0f;
    float v00 = m0 * (c0[0] + b_ptr[oc00]) + m1 * (c0[2] + b_ptr[oc00]);
    float v01 = m0 * (c0[1] + b_ptr[oc01]) + m1 * (c0[3] + b_ptr[oc01]);
    float v10 = m0 * (c1[0] + b_ptr[oc10]) + m1 * (c1[2] + b_ptr[oc10]);
    float v11 = m0 * (c1[1] + b_ptr[oc11]) + m1 * (c1[3] + b_ptr[oc11]);
#if defined(__CUDA_ARCH__)
    for (int off = 16; off >= 4; off >>= 1) {
      v00 += __shfl_down_sync(0xFFFFFFFFu, v00, off);
      v01 += __shfl_down_sync(0xFFFFFFFFu, v01, off);
      v10 += __shfl_down_sync(0xFFFFFFFFu, v10, off);
      v11 += __shfl_down_sync(0xFFFFFFFFu, v11, off);
    }
    if (g == 0) {
      s_dh[oc00] += v00;
      s_dh[oc01] += v01;
      s_dh[oc10] += v10;
      s_dh[oc11] += v11;
    }
#else
    s_dh[oc00] += v00;
    s_dh[oc01] += v01;
    s_dh[oc10] += v10;
    s_dh[oc11] += v11;
#endif
    (void)s_red_tile;
  } else {
    const float* s_x = static_cast<const float*>(s_x_ptr);
    const float* w = static_cast<const float*>(w_ptr);
    const int half = lane >> 4;
    const int oc = warp * 16 + (lane & 15);
    const int r0 = half * 8;
    const float bias = b_ptr[oc];
    float acc[8] = {bias, bias, bias, bias, bias, bias, bias, bias};
    for (int d = 0; d < 128; ++d) {
      const float wv = w[d * 128 + oc];
      MPNN_UNROLL
      for (int r = 0; r < 8; ++r) {
        acc[r] += wv * s_x[(r0 + r) * 128 + d];
      }
    }
    float sum = 0.0f;
    MPNN_UNROLL
    for (int r = 0; r < 8; ++r) {
      if (r0 + r < k_cnt) sum += s_matt[r0 + r] * acc[r];
    }
    if (half == 1) {
      s_red_tile[oc] = sum;
    } else {
      s_dh[oc] += sum;
    }
    __syncthreads();
    if (half == 0) {
      s_dh[oc] += s_red_tile[oc];
    }
  }
}

// Epilogue-fused W1_edge @ s_h + b1 + p_self + p_nbr -> GELU -> s_z.
// If SharedSelf == true, p_self_ptr points to s_p_self[128].
// If SharedSelf == false, p_self_ptr is global p_self[G, L, 128] indexed by s_i[r].
template <bool IsBf16, bool SharedSelf>
__device__ __forceinline__ void mpnn_tile16_w1_gelu(
    int k_cnt,
    const void* s_h_ptr,
    const void* w1_edge_ptr,
    const float* b1_ptr,
    const float* p_self_ptr,
    const float* p_nbr_global,
    uint64_t g_node,
    const int32_t* s_i,
    const int32_t* s_j,
    uint32_t skip_hv_terms,
    void* s_z_ptr,
    int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if constexpr (IsBf16) {
    const int n0 = warp * 16;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    float c0[4], c1[4];
    mpnn_bf16_gemm_accum<true>(
        k_cnt,
        static_cast<const uint16_t*>(s_h_ptr),
        static_cast<const uint16_t*>(w1_edge_ptr),
        n0, g, t4, c0, c1);
    const int oc00 = n0 + t4 * 2, oc01 = oc00 + 1;
    const int oc10 = n0 + 8 + t4 * 2, oc11 = oc10 + 1;
    uint16_t* s_z = static_cast<uint16_t*>(s_z_ptr);
    for (int sub = 0; sub < 2; ++sub) {
      const int row = g + sub * 8;
      if (row < k_cnt) {
        const uint64_t ni_off = SharedSelf ? 0ULL : (g_node + static_cast<uint32_t>(s_i[row])) * 128ULL;
        const uint64_t nj_off = (g_node + static_cast<uint32_t>(s_j[row])) * 128ULL;
        const float* ps = (skip_hv_terms != 0u) ? nullptr : (p_self_ptr + ni_off);
        const float* pn = (skip_hv_terms != 0u) ? nullptr : (p_nbr_global + nj_off);
        const float v00 = (sub == 0 ? c0[0] : c0[2]) + b1_ptr[oc00] + (ps ? (ps[oc00] + pn[oc00]) : 0.0f);
        const float v01 = (sub == 0 ? c0[1] : c0[3]) + b1_ptr[oc01] + (ps ? (ps[oc01] + pn[oc01]) : 0.0f);
        const float v10 = (sub == 0 ? c1[0] : c1[2]) + b1_ptr[oc10] + (ps ? (ps[oc10] + pn[oc10]) : 0.0f);
        const float v11 = (sub == 0 ? c1[1] : c1[3]) + b1_ptr[oc11] + (ps ? (ps[oc11] + pn[oc11]) : 0.0f);
        s_z[row * kBf16TileStride + oc00] = mpnn_f32_to_bf16_bits(mpnn_gelu_f32(v00));
        s_z[row * kBf16TileStride + oc01] = mpnn_f32_to_bf16_bits(mpnn_gelu_f32(v01));
        s_z[row * kBf16TileStride + oc10] = mpnn_f32_to_bf16_bits(mpnn_gelu_f32(v10));
        s_z[row * kBf16TileStride + oc11] = mpnn_f32_to_bf16_bits(mpnn_gelu_f32(v11));
      } else {
        s_z[row * kBf16TileStride + oc00] = 0u;
        s_z[row * kBf16TileStride + oc01] = 0u;
        s_z[row * kBf16TileStride + oc10] = 0u;
        s_z[row * kBf16TileStride + oc11] = 0u;
      }
    }
  } else {
    const float* s_h = static_cast<const float*>(s_h_ptr);
    const float* w = static_cast<const float*>(w1_edge_ptr);
    float* s_z = static_cast<float*>(s_z_ptr);
    const int half = lane >> 4;
    const int oc = warp * 16 + (lane & 15);
    const int r0 = half * 8;
    const float bias = b1_ptr[oc];
    float acc[8] = {bias, bias, bias, bias, bias, bias, bias, bias};
    for (int d = 0; d < 128; ++d) {
      const float wv = w[d * 128 + oc];
      MPNN_UNROLL
      for (int r = 0; r < 8; ++r) {
        acc[r] += wv * s_h[(r0 + r) * 128 + d];
      }
    }
    MPNN_UNROLL
    for (int r = 0; r < 8; ++r) {
      const int row = r0 + r;
      if (row < k_cnt) {
        float val = acc[r];
        if (skip_hv_terms == 0u) {
          const uint64_t ni_off = SharedSelf ? 0ULL : (g_node + static_cast<uint32_t>(s_i[row])) * 128ULL;
          const uint64_t nj_off = (g_node + static_cast<uint32_t>(s_j[row])) * 128ULL;
          val += p_self_ptr[ni_off + oc] + p_nbr_global[nj_off + oc];
        }
        s_z[row * 128 + oc] = mpnn_gelu_f32(val);
      } else {
        s_z[row * 128 + oc] = 0.0f;
      }
    }
  }
}

// ============================================================================
// Stage 1: ProteinFeatures (virtual Cb, Ca kNN, O(LK) 25-pair RBFs, W_e)
// ============================================================================

__global__ __launch_bounds__(128, 4)
void mpnn_prep_cb_kernel(
    const float* __restrict__ X,
    float* __restrict__ Cb,
    uint32_t total_nodes) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_nodes) return;
  const float* base = X + static_cast<uint64_t>(idx) * 12ULL;
  const float nx = base[0], ny = base[1], nz = base[2];
  const float cax = base[3], cay = base[4], caz = base[5];
  const float cx = base[6], cy = base[7], cz = base[8];
  const float bx = cax - nx, by = cay - ny, bz = caz - nz;
  const float dx = cx - cax, dy = cy - cay, dz = cz - caz;
  const float ax = by * dz - bz * dy;
  const float ay = bz * dx - bx * dz;
  const float az = bx * dy - by * dx;
  float* out = Cb + static_cast<uint64_t>(idx) * 3ULL;
  out[0] = -0.58273431f * ax + 0.56802827f * bx - 0.54067466f * dx + cax;
  out[1] = -0.58273431f * ay + 0.56802827f * by - 0.54067466f * dy + cay;
  out[2] = -0.58273431f * az + 0.56802827f * bz - 0.54067466f * dz + caz;
}

__global__ __launch_bounds__(256, 4)
void mpnn_knn_kernel(
    const float* __restrict__ X,
    const float* __restrict__ mask,
    int32_t* __restrict__ E_idx,
    float* __restrict__ d_nbr,
    uint32_t L,
    uint32_t K) {
  __shared__ float s_d[AFM_MPNN_MAX_L];
  __shared__ float s_dmax_red[8];
  __shared__ uint64_t s_min_red[8];

  const uint32_t i = blockIdx.x;
  const uint32_t g = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31;

  const uint64_t g_node = static_cast<uint64_t>(g) * static_cast<uint64_t>(L);
  const float mi = mask[g_node + i];
  const uint64_t e_row = (g_node + i) * static_cast<uint64_t>(K);

  if (mi == 0.0f) {
    for (uint32_t k = tid; k < K; k += 256u) {
      E_idx[e_row + k] = static_cast<int32_t>(k);
      d_nbr[e_row + k] = 0.0f;
    }
    return;
  }

  const float* ca_i = X + (g_node + i) * 12ULL + 3ULL;
  const float cax = ca_i[0], cay = ca_i[1], caz = ca_i[2];

  float local_max = 0.0f;
  for (uint32_t j = tid; j < L; j += 256u) {
    const float m2 = mi * mask[g_node + j];
    if (m2 == 0.0f) {
      s_d[j] = -1.0f;
    } else {
      const float* ca_j = X + (g_node + j) * 12ULL + 3ULL;
      const float dx = cax - ca_j[0];
      const float dy = cay - ca_j[1];
      const float dz = caz - ca_j[2];
      const float dist = m2 * sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
#if defined(__CUDA_ARCH__)
      const bool dist_ok = isfinite(dist);
#else
      const bool dist_ok = std::isfinite(dist);
#endif
      if (!dist_ok) {
        s_d[j] = -1.0f;
      } else {
        s_d[j] = dist;
        local_max = fmaxf(local_max, dist);
      }
    }
  }
  local_max = mpnn_warp_max(local_max);
  if (lane == 0) s_dmax_red[warp] = local_max;
  __syncthreads();
  float d_max = 0.0f;
  MPNN_UNROLL
  for (int w = 0; w < 8; ++w) d_max = fmaxf(d_max, s_dmax_red[w]);

  for (uint32_t j = tid; j < L; j += 256u) {
    if (s_d[j] < 0.0f) s_d[j] = d_max;
  }
  __syncthreads();

  for (uint32_t step = 0; step < K; ++step) {
    uint64_t best = 0xFFFFFFFFFFFFFFFFULL;
    for (uint32_t j = tid; j < L; j += 256u) {
      const float dj = s_d[j];
#if defined(__CUDA_ARCH__)
      const bool dj_ok = isfinite(dj) && dj >= 0.0f;
#else
      const bool dj_ok = std::isfinite(dj) && dj >= 0.0f;
#endif
      if (dj_ok) {
        const uint64_t key = mpnn_pack_dist_idx(dj, j);
        if (key < best) best = key;
      }
    }
    best = mpnn_warp_min_u64(best);
    if (lane == 0) s_min_red[warp] = best;
    __syncthreads();
    if (tid == 0) {
      uint64_t gbest = s_min_red[0];
      MPNN_UNROLL
      for (int w = 1; w < 8; ++w) {
        if (s_min_red[w] < gbest) gbest = s_min_red[w];
      }
      const uint32_t bj = static_cast<uint32_t>(gbest & 0xFFFFFFFFu);
      if (gbest == 0xFFFFFFFFFFFFFFFFULL || bj >= L) {
        E_idx[e_row + step] = 0;
        d_nbr[e_row + step] = 0.0f;
      } else {
        const float bd = mpnn_bits_to_f32(static_cast<uint32_t>(gbest >> 32));
        E_idx[e_row + step] = static_cast<int32_t>(bj);
        d_nbr[e_row + step] = bd;
        s_d[bj] = -2.0f;
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void mpnn_load_atom(
    const float* X, const float* Cb, uint64_t node_idx, int atom_id,
    float* ox, float* oy, float* oz) {
  if (atom_id == 4) {
    const float* p = Cb + node_idx * 3ULL;
    *ox = p[0]; *oy = p[1]; *oz = p[2];
  } else {
    const float* p = X + node_idx * 12ULL + static_cast<uint64_t>(atom_id) * 3ULL;
    *ox = p[0]; *oy = p[1]; *oz = p[2];
  }
}

// 8 edges per CTA => s_eraw[8][416] (13 KiB) + s_e[8][128] (4 KiB) = 17 KiB SMEM.
template <bool IsBf16>
__global__ __launch_bounds__(256, 2)
void mpnn_edge_features_kernel(
    const float* __restrict__ X,
    const float* __restrict__ Cb,
    const int32_t* __restrict__ residue_idx,
    const int32_t* __restrict__ chain_labels,
    const int32_t* __restrict__ E_idx,
    const float* __restrict__ d_nbr,
    const float* __restrict__ pos_lut,
    const void* __restrict__ edge_embed_w,
    const float* __restrict__ norm_edges_w,
    const float* __restrict__ norm_edges_b,
    const void* __restrict__ w_e_w,
    const float* __restrict__ w_e_b,
    void* __restrict__ h_E_out,
    uint32_t L,
    uint32_t K,
    float eps) {
  __shared__ float s_eraw[8][AFM_MPNN_EDGE_IN];
  __shared__ float s_e[8][128];

  const uint8_t kPairU[25] = {
      1, 0, 2, 3, 4, 1, 1, 1, 1, 0, 0, 0, 4, 4, 3, 0, 2, 3, 4, 2, 3, 4, 2, 3, 2};
  const uint8_t kPairV[25] = {
      1, 0, 2, 3, 4, 0, 2, 3, 4, 2, 3, 4, 2, 3, 2, 1, 1, 1, 1, 0, 0, 0, 4, 4, 3};

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t g = blockIdx.y;
  const uint32_t total_edges = L * K;
  const uint32_t e_base = blockIdx.x * 8u;
  const uint32_t e_cnt = (e_base + 8u <= total_edges) ? 8u : (total_edges - e_base);
  const uint64_t g_node = static_cast<uint64_t>(g) * static_cast<uint64_t>(L);
  const uint64_t g_edge = static_cast<uint64_t>(g) * static_cast<uint64_t>(total_edges);

  if (warp < e_cnt) {
    const uint32_t ek = e_base + warp;
    const uint32_t i = ek / K;
    const uint64_t ei = g_edge + ek;
    const int32_t raw_j = E_idx[ei];
    const uint32_t j = (raw_j >= 0 && static_cast<uint32_t>(raw_j) < L)
                           ? static_cast<uint32_t>(raw_j)
                           : 0u;
    const uint64_t ni = g_node + i;
    const uint64_t nj = g_node + j;

    if (lane < 16) {
      int32_t bin = 65;
      if (chain_labels[ni] == chain_labels[nj]) {
        int32_t d = (residue_idx[ni] - residue_idx[nj]) + 32;
        if (d < 0) d = 0;
        if (d > 64) d = 64;
        bin = d;
      }
      s_eraw[warp][lane] = pos_lut[bin * 16 + lane];

      const float mu = 2.0f + (20.0f / 15.0f) * static_cast<float>(lane);
      for (int p = 0; p < 25; ++p) {
        float dist = 0.0f;
        if (p == 0) {
          dist = d_nbr[ei];
        } else {
          float ux, uy, uz, vx, vy, vz;
          mpnn_load_atom(X, Cb, ni, kPairU[p], &ux, &uy, &uz);
          mpnn_load_atom(X, Cb, nj, kPairV[p], &vx, &vy, &vz);
          const float dx = ux - vx, dy = uy - vy, dz = uz - vz;
          dist = sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
        }
        const float z = (dist - mu) * 0.8f;
        s_eraw[warp][16 + p * 16 + lane] = expf(-(z * z));
      }
    }
  }
  __syncthreads();

  if (warp < e_cnt) {
    for (int oc = lane; oc < 128; oc += 32) {
      float acc = 0.0f;
      for (int d = 0; d < static_cast<int>(AFM_MPNN_EDGE_IN); ++d) {
        acc += mpnn_load_w<IsBf16>(edge_embed_w, oc, d, 128, static_cast<int>(AFM_MPNN_EDGE_IN)) *
               s_eraw[warp][d];
      }
      s_e[warp][oc] = acc;
    }
  }
  __syncthreads();

  if (warp < e_cnt) {
    float v[4];
    float sum = 0.0f;
    MPNN_UNROLL
    for (int q = 0; q < 4; ++q) {
      v[q] = s_e[warp][lane + q * 32];
      sum += v[q];
    }
    const float mean = mpnn_warp_sum(sum) * (1.0f / 128.0f);
    float sq = 0.0f;
    MPNN_UNROLL
    for (int q = 0; q < 4; ++q) {
      const float diff = v[q] - mean;
      v[q] = diff;
      sq += diff * diff;
    }
    const float inv_std = rsqrtf(mpnn_warp_sum(sq) * (1.0f / 128.0f) + eps);
    MPNN_UNROLL
    for (int q = 0; q < 4; ++q) {
      const int c = lane + q * 32;
      s_e[warp][c] = v[q] * inv_std * norm_edges_w[c] + norm_edges_b[c];
    }
  }
  __syncthreads();

  if (warp < e_cnt) {
    const uint64_t dst_off = (g_edge + e_base + warp) * 128ULL;
    for (int oc = lane; oc < 128; oc += 32) {
      float acc = w_e_b[oc];
      for (int d = 0; d < 128; ++d) {
        acc += mpnn_load_w<IsBf16>(w_e_w, oc, d, 128, 128) * s_e[warp][d];
      }
      MpnnScalar<IsBf16>::store(h_E_out, dst_off + oc, acc);
    }
  }
}

// ============================================================================
// Stage 2: 3x EncLayer with split W1/W11 factorization
// ============================================================================

template <bool IsBf16>
__global__ __launch_bounds__(256, 2)
void mpnn_enc_proj_node_kernel(
    const void* __restrict__ h_V,
    const void* __restrict__ w_self,
    const void* __restrict__ w_nbr,
    float* __restrict__ p_self_out,
    float* __restrict__ p_nbr_out,
    uint32_t L) {
  __shared__ float s_hv[128];
  __shared__ float s_tmp[128];

  const uint32_t i = blockIdx.x;
  const uint32_t g = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint64_t off = (static_cast<uint64_t>(g) * L + i) * 128ULL;
  if (tid < 128) s_hv[tid] = MpnnScalar<IsBf16>::load(h_V, off + tid);
  __syncthreads();

  mpnn_matvec_128_to_128<IsBf16>(s_hv, w_self, nullptr, s_tmp, tid);
  __syncthreads();
  if (tid < 128) p_self_out[off + tid] = s_tmp[tid];
  __syncthreads();

  mpnn_matvec_128_to_128<IsBf16>(s_hv, w_nbr, nullptr, s_tmp, tid);
  __syncthreads();
  if (tid < 128) p_nbr_out[off + tid] = s_tmp[tid];
}

template <bool IsBf16>
__global__ __launch_bounds__(256, 2)
void mpnn_enc_node_kernel(
    const void* __restrict__ h_V_in,
    const void* __restrict__ h_E,
    const int32_t* __restrict__ E_idx,
    const float* __restrict__ mask,
    const float* __restrict__ p_self,
    const float* __restrict__ p_nbr,
    const void* __restrict__ w1_edge,
    const float* __restrict__ b1,
    const void* __restrict__ w2,
    const float* __restrict__ b2,
    const void* __restrict__ w3,
    const float* __restrict__ b3,
    const float* __restrict__ norm1_w,
    const float* __restrict__ norm1_b,
    const void* __restrict__ dense_in_w,
    const float* __restrict__ dense_in_b,
    const void* __restrict__ dense_out_w,
    const float* __restrict__ dense_out_b,
    const float* __restrict__ norm2_w,
    const float* __restrict__ norm2_b,
    void* __restrict__ h_V_out,
    uint32_t L,
    uint32_t K,
    uint32_t skip_hv_terms,
    float scale,
    float eps) {
  __shared__ float s_z_f32[IsBf16 ? 1 : 16][IsBf16 ? 1 : 128];
  __shared__ float s_h_f32[IsBf16 ? 1 : 16][IsBf16 ? 1 : 128];
  alignas(16) __shared__ uint16_t s_z_bf16[IsBf16 ? 16 : 1][IsBf16 ? kBf16TileStride : 1];
  alignas(16) __shared__ uint16_t s_h_bf16[IsBf16 ? 16 : 1][IsBf16 ? kBf16TileStride : 1];
  __shared__ float s_hv[128];
  __shared__ float s_p_self[128];
  __shared__ float s_dh[128];
  __shared__ float s_ff[512];
  __shared__ float s_half[128];
  __shared__ float s_red[8];
  __shared__ int32_t s_j[16];
  __shared__ float s_matt[16];

  const uint32_t i = blockIdx.x;
  const uint32_t g = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint64_t g_node = static_cast<uint64_t>(g) * L;
  const uint64_t ni = g_node + i;
  const float mi = mask[ni];

  if (mi == 0.0f) {
    if (tid < 128) MpnnScalar<IsBf16>::store(h_V_out, ni * 128ULL + tid, 0.0f);
    return;
  }

  if (tid < 128) {
    s_hv[tid] = (skip_hv_terms != 0u) ? 0.0f : MpnnScalar<IsBf16>::load(h_V_in, ni * 128ULL + tid);
    s_p_self[tid] = (skip_hv_terms != 0u) ? 0.0f : p_self[ni * 128ULL + tid];
    s_dh[tid] = 0.0f;
  }
  __syncthreads();

  void* s_z_ptr = IsBf16 ? static_cast<void*>(&s_z_bf16[0][0]) : static_cast<void*>(&s_z_f32[0][0]);
  void* s_h_ptr = IsBf16 ? static_cast<void*>(&s_h_bf16[0][0]) : static_cast<void*>(&s_h_f32[0][0]);

  const uint64_t e_row = ni * static_cast<uint64_t>(K);
  for (uint32_t k0 = 0; k0 < K; k0 += 16u) {
    const uint32_t k_cnt = (k0 + 16u <= K) ? 16u : (K - k0);
    if (tid < 16u) {
      if (tid < k_cnt) {
        const int32_t j = E_idx[e_row + k0 + tid];
        s_j[tid] = j;
        s_matt[tid] = mi * mask[g_node + static_cast<uint32_t>(j)];
      } else {
        s_j[tid] = 0;
        s_matt[tid] = 0.0f;
      }
    }
    for (uint32_t idx = tid; idx < 16u * 128u; idx += 256u) {
      const uint32_t kk = idx >> 7;
      const uint32_t c = idx & 127u;
      if constexpr (IsBf16) {
        s_h_bf16[kk][c] = (kk < k_cnt)
                              ? static_cast<const uint16_t*>(h_E)[(e_row + k0 + kk) * 128ULL + c]
                              : 0u;
      } else {
        s_h_f32[kk][c] = (kk < k_cnt)
                             ? static_cast<const float*>(h_E)[(e_row + k0 + kk) * 128ULL + c]
                             : 0.0f;
      }
    }
    __syncthreads();

    mpnn_tile16_w1_gelu<IsBf16, true>(
        static_cast<int>(k_cnt), s_h_ptr, w1_edge, b1, s_p_self, p_nbr,
        g_node, nullptr, s_j, skip_hv_terms, s_z_ptr, static_cast<int>(tid));
    __syncthreads();

    mpnn_tile16_gemm_128x128<IsBf16, true>(
        static_cast<int>(k_cnt), s_z_ptr, w2, b2, s_h_ptr, nullptr, nullptr, static_cast<int>(tid));
    __syncthreads();

    mpnn_tile16_gemm_128x128_masked_sum<IsBf16>(
        static_cast<int>(k_cnt), s_h_ptr, w3, b3, s_matt, s_dh, s_half, static_cast<int>(tid));
    __syncthreads();
  }

  const float inv_scale = 1.0f / scale;
  if (tid < 128) s_hv[tid] += s_dh[tid] * inv_scale;
  __syncthreads();
  mpnn_layernorm128_block(s_hv, norm1_w, norm1_b, eps, s_red, static_cast<int>(tid));

  mpnn_ffn_128_512_128<IsBf16>(
      s_hv, dense_in_w, dense_in_b, dense_out_w, dense_out_b,
      s_ff, s_dh, s_half, static_cast<int>(tid));
  if (tid < 128) s_hv[tid] += s_dh[tid];
  __syncthreads();
  mpnn_layernorm128_block(s_hv, norm2_w, norm2_b, eps, s_red, static_cast<int>(tid));

  if (tid < 128) {
    MpnnScalar<IsBf16>::store(h_V_out, ni * 128ULL + tid, mi * s_hv[tid]);
  }
}

template <bool IsBf16>
__global__ __launch_bounds__(256, 2)
void mpnn_enc_edge_kernel(
    void* __restrict__ h_E,
    const int32_t* __restrict__ E_idx,
    const float* __restrict__ p_self,
    const float* __restrict__ p_nbr,
    const void* __restrict__ w11_edge,
    const float* __restrict__ b11,
    const void* __restrict__ w12,
    const float* __restrict__ b12,
    const void* __restrict__ w13,
    const float* __restrict__ b13,
    const float* __restrict__ norm3_w,
    const float* __restrict__ norm3_b,
    uint32_t L,
    uint32_t K,
    float eps) {
  __shared__ float s_z_f32[IsBf16 ? 1 : 16][IsBf16 ? 1 : 128];
  __shared__ float s_h_f32[IsBf16 ? 1 : 16][IsBf16 ? 1 : 128];
  alignas(16) __shared__ uint16_t s_z_bf16[IsBf16 ? 16 : 1][IsBf16 ? kBf16TileStride : 1];
  alignas(16) __shared__ uint16_t s_h_bf16[IsBf16 ? 16 : 1][IsBf16 ? kBf16TileStride : 1];
  __shared__ float s_out_f32[16][128];
  __shared__ int32_t s_i[16];
  __shared__ int32_t s_j[16];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t g = blockIdx.y;
  const uint32_t total_edges = L * K;
  const uint32_t e_base = blockIdx.x * 16u;
  const uint32_t e_cnt = (e_base + 16u <= total_edges) ? 16u : (total_edges - e_base);
  const uint64_t g_node = static_cast<uint64_t>(g) * L;
  const uint64_t g_edge = static_cast<uint64_t>(g) * total_edges;

  if (tid < 16u) {
    if (tid < e_cnt) {
      const uint32_t ek = e_base + tid;
      s_i[tid] = static_cast<int32_t>(ek / K);
      s_j[tid] = E_idx[g_edge + ek];
    } else {
      s_i[tid] = 0;
      s_j[tid] = 0;
    }
  }
  for (uint32_t idx = tid; idx < 16u * 128u; idx += 256u) {
    const uint32_t kk = idx >> 7;
    const uint32_t c = idx & 127u;
    if constexpr (IsBf16) {
      s_h_bf16[kk][c] = (kk < e_cnt)
                            ? static_cast<const uint16_t*>(h_E)[(g_edge + e_base + kk) * 128ULL + c]
                            : 0u;
    } else {
      s_h_f32[kk][c] = (kk < e_cnt)
                           ? static_cast<const float*>(h_E)[(g_edge + e_base + kk) * 128ULL + c]
                           : 0.0f;
    }
  }
  __syncthreads();

  void* s_z_ptr = IsBf16 ? static_cast<void*>(&s_z_bf16[0][0]) : static_cast<void*>(&s_z_f32[0][0]);
  void* s_h_ptr = IsBf16 ? static_cast<void*>(&s_h_bf16[0][0]) : static_cast<void*>(&s_h_f32[0][0]);

  mpnn_tile16_w1_gelu<IsBf16, false>(
      static_cast<int>(e_cnt), s_h_ptr, w11_edge, b11, p_self, p_nbr,
      g_node, s_i, s_j, 0u, s_z_ptr, static_cast<int>(tid));
  __syncthreads();

  mpnn_tile16_gemm_128x128<IsBf16, true>(
      static_cast<int>(e_cnt), s_z_ptr, w12, b12, s_h_ptr, nullptr, nullptr, static_cast<int>(tid));
  __syncthreads();

  // Compute W13 @ s_h + b13 into s_out_f32[16][128].
  if constexpr (IsBf16) {
    const int n0 = static_cast<int>(warp) * 16;
    const int gr = static_cast<int>(lane) >> 2;
    const int t4 = static_cast<int>(lane) & 3;
    float c0[4], c1[4];
    mpnn_bf16_gemm_accum<true>(
        static_cast<int>(e_cnt),
        &s_h_bf16[0][0],
        static_cast<const uint16_t*>(w13),
        n0, gr, t4, c0, c1);
    const int oc00 = n0 + t4 * 2, oc01 = oc00 + 1;
    const int oc10 = n0 + 8 + t4 * 2, oc11 = oc10 + 1;
    if (gr < static_cast<int>(e_cnt)) {
      s_out_f32[gr][oc00] = c0[0] + b13[oc00];
      s_out_f32[gr][oc01] = c0[1] + b13[oc01];
      s_out_f32[gr][oc10] = c1[0] + b13[oc10];
      s_out_f32[gr][oc11] = c1[1] + b13[oc11];
    }
    if ((gr + 8) < static_cast<int>(e_cnt)) {
      s_out_f32[gr + 8][oc00] = c0[2] + b13[oc00];
      s_out_f32[gr + 8][oc01] = c0[3] + b13[oc01];
      s_out_f32[gr + 8][oc10] = c1[2] + b13[oc10];
      s_out_f32[gr + 8][oc11] = c1[3] + b13[oc11];
    }
  } else {
    const float* w = static_cast<const float*>(w13);
    const int half = static_cast<int>(lane) >> 4;
    const int oc = static_cast<int>(warp) * 16 + (static_cast<int>(lane) & 15);
    const int r0 = half * 8;
    const float bias = b13[oc];
    float acc[8] = {bias, bias, bias, bias, bias, bias, bias, bias};
    for (int d = 0; d < 128; ++d) {
      const float wv = w[d * 128 + oc];
      MPNN_UNROLL
      for (int r = 0; r < 8; ++r) {
        acc[r] += wv * s_h_f32[r0 + r][d];
      }
    }
    MPNN_UNROLL
    for (int r = 0; r < 8; ++r) {
      if (r0 + r < static_cast<int>(e_cnt)) s_out_f32[r0 + r][oc] = acc[r];
    }
  }
  __syncthreads();

  // Residual + LayerNorm3 + store in-place to h_E (1 warp per row).
  for (uint32_t kk = warp; kk < e_cnt; kk += 8u) {
    const uint64_t off = (g_edge + e_base + kk) * 128ULL;
    float v[4];
    float sum = 0.0f;
    MPNN_UNROLL
    for (int q = 0; q < 4; ++q) {
      const uint32_t c = lane + q * 32u;
      v[q] = MpnnScalar<IsBf16>::load(h_E, off + c) + s_out_f32[kk][c];
      sum += v[q];
    }
    const float mean = mpnn_warp_sum(sum) * (1.0f / 128.0f);
    float sq = 0.0f;
    MPNN_UNROLL
    for (int q = 0; q < 4; ++q) {
      const float d = v[q] - mean;
      v[q] = d;
      sq += d * d;
    }
    const float inv_std = rsqrtf(mpnn_warp_sum(sq) * (1.0f / 128.0f) + eps);
    MPNN_UNROLL
    for (int q = 0; q < 4; ++q) {
      const uint32_t c = lane + q * 32u;
      MpnnScalar<IsBf16>::store(h_E, off + c, v[q] * inv_std * norm3_w[c] + norm3_b[c]);
    }
  }
}

// ============================================================================
// Stage 3: 96x W1-factorized precompute + rank init + persistent sampler
// ============================================================================

template <bool IsBf16>
__global__ __launch_bounds__(256, 2)
void mpnn_dec_precompute_pe_kernel(
    const void* __restrict__ h_E_enc,
    const void* __restrict__ w1e_0, const float* __restrict__ b1_0,
    const void* __restrict__ w1e_1, const float* __restrict__ b1_1,
    const void* __restrict__ w1e_2, const float* __restrict__ b1_2,
    void* __restrict__ P_e,
    uint64_t total_edges_all_g) {
  __shared__ float s_e[8][128];
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t ek = static_cast<uint64_t>(blockIdx.x) * 8ULL + warp;
  if (ek >= total_edges_all_g) return;

  const uint64_t src_off = ek * 128ULL;
  MPNN_UNROLL
  for (int q = 0; q < 4; ++q) {
    const uint32_t c = lane + q * 32u;
    s_e[warp][c] = MpnnScalar<IsBf16>::load(h_E_enc, src_off + c);
  }
  __syncwarp();

  const void* ws[3] = {w1e_0, w1e_1, w1e_2};
  const float* bs[3] = {b1_0, b1_1, b1_2};
  const uint64_t layer_stride = total_edges_all_g * 128ULL;
  for (int l = 0; l < 3; ++l) {
    const uint64_t dst_off = static_cast<uint64_t>(l) * layer_stride + src_off;
    for (int oc = static_cast<int>(lane); oc < 128; oc += 32) {
      float acc = bs[l][oc];
      for (int d = 0; d < 128; ++d) {
        acc += mpnn_load_w<IsBf16>(ws[l], oc, d, 128, 128) * s_e[warp][d];
      }
      MpnnScalar<IsBf16>::store(P_e, dst_off + oc, acc);
    }
  }
}

template <bool IsBf16>
__global__ __launch_bounds__(256, 2)
void mpnn_dec_precompute_pv0_kernel(
    const void* __restrict__ h_V_enc,
    const void* __restrict__ w1vj_0,
    const void* __restrict__ w1vj_1,
    const void* __restrict__ w1vj_2,
    void* __restrict__ P_v0,
    uint64_t total_nodes_all_g) {
  __shared__ float s_v[8][128];
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t ni = static_cast<uint64_t>(blockIdx.x) * 8ULL + warp;
  if (ni >= total_nodes_all_g) return;

  const uint64_t src_off = ni * 128ULL;
  MPNN_UNROLL
  for (int q = 0; q < 4; ++q) {
    const uint32_t c = lane + q * 32u;
    s_v[warp][c] = MpnnScalar<IsBf16>::load(h_V_enc, src_off + c);
  }
  __syncwarp();

  const void* ws[3] = {w1vj_0, w1vj_1, w1vj_2};
  const uint64_t layer_stride = total_nodes_all_g * 128ULL;
  for (int l = 0; l < 3; ++l) {
    const uint64_t dst_off = static_cast<uint64_t>(l) * layer_stride + src_off;
    for (int oc = static_cast<int>(lane); oc < 128; oc += 32) {
      float acc = 0.0f;
      for (int d = 0; d < 128; ++d) {
        acc += mpnn_load_w<IsBf16>(ws[l], oc, d, 128, 128) * s_v[warp][d];
      }
      MpnnScalar<IsBf16>::store(P_v0, dst_off + oc, acc);
    }
  }
}

__global__ __launch_bounds__(256, 4)
void mpnn_dec_init_rank_kernel(
    const int32_t* __restrict__ decoding_order,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_nodes,
    int32_t* __restrict__ rank_out,
    int32_t* __restrict__ s_cur_out,
    uint32_t L,
    uint32_t num_groups,
    uint32_t tie_groups,
    uint32_t simultaneous_groups) {
  const uint32_t b = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint64_t b_off = static_cast<uint64_t>(b) * static_cast<uint64_t>(L);

  for (uint32_t i = tid; i < L; i += 256u) {
    s_cur_out[b_off + i] = static_cast<int32_t>(AFM_MPNN_SENTINEL_AA);
    rank_out[b_off + i] = static_cast<int32_t>(L);
  }
  if (tie_groups != 0u) {
    if (simultaneous_groups != 0u) {
      __syncthreads();
      for (uint32_t g = tid; g < num_groups; g += 256u) {
        const int32_t raw_p0 = group_offsets[g];
        const int32_t raw_p1 = group_offsets[g + 1];
        const int32_t p0 = (raw_p0 < 0) ? 0 : ((static_cast<uint32_t>(raw_p0) > L) ? static_cast<int32_t>(L) : raw_p0);
        const int32_t p1 = (raw_p1 < 0) ? 0 : ((static_cast<uint32_t>(raw_p1) > L) ? static_cast<int32_t>(L) : raw_p1);
        for (int32_t p = p0; p < p1; ++p) {
          const int32_t node = group_nodes[p];
          if (node >= 0 && static_cast<uint32_t>(node) < L) {
            mpnn_atomic_min_i32(&rank_out[b_off + static_cast<uint32_t>(node)], static_cast<int32_t>(g));
          }
        }
      }
    } else {
      for (uint32_t pos = tid; pos < L; pos += 256u) {
        const int32_t node = group_nodes[pos];
        if (node >= 0 && static_cast<uint32_t>(node) < L) {
          rank_out[b_off + static_cast<uint32_t>(node)] = static_cast<int32_t>(pos);
        }
      }
    }
  } else {
    for (uint32_t pos = tid; pos < L; pos += 256u) {
      const int32_t node = decoding_order[b_off + pos];
      if (node >= 0 && static_cast<uint32_t>(node) < L) {
        rank_out[b_off + static_cast<uint32_t>(node)] = static_cast<int32_t>(pos);
      }
    }
  }
}

struct MpnnDecLayerPtrs {
  const void* w1_vi;
  const void* w1_vj;
  const void* l_s;
  const void* w2;
  const float* b2;
  const void* w3;
  const float* b3;
  const float* norm1_w;
  const float* norm1_b;
  const void* dense_in_w;
  const float* dense_in_b;
  const void* dense_out_w;
  const float* dense_out_b;
  const float* norm2_w;
  const float* norm2_b;
};

struct MpnnDecKernelParams {
  MpnnDecLayerPtrs dec[3];
  const void* w_out_w;
  const float* w_out_b;
  const void* h_V_enc;
  const int32_t* E_idx;
  const float* mask;
  const float* chain_mask;
  const int32_t* S_true;
  const int32_t* decoding_order;
  const float* bias_per_res;
  const float* temp_per_res;
  const uint8_t* omit_mask;
  const int32_t* group_offsets;
  const int32_t* group_nodes;
  const float* group_weights;
  const float* external_noise;
  const void* P_e;
  const void* P_v0;
  void* P_v;
  void* h_V_stack;
  const int32_t* rank;
  int32_t* S_cur;
  int32_t* S_out;
  float* probs_out;
  float* log_probs_out;
  uint64_t seed;
  uint64_t rng_offset;
  uint32_t B;
  uint32_t G;
  uint32_t L;
  uint32_t K;
  uint32_t num_groups;
  uint32_t sample_mode;
  uint32_t flags;
  float scale;
  float eps;
};

// Persistent 96x W1-factorized decoder kernel: grid = B, block = 256.
// Static SMEM: FP32 = 20.1 KiB, BF16 = 12.6 KiB (both <= 32 KiB).
template <bool IsBf16>
__global__ __launch_bounds__(256, 2)
void mpnn_dec_persistent_kernel(MpnnDecKernelParams p) {
  __shared__ float s_z_f32[IsBf16 ? 1 : 16][IsBf16 ? 1 : 128];
  __shared__ float s_h_f32[IsBf16 ? 1 : 16][IsBf16 ? 1 : 128];
  alignas(16) __shared__ uint16_t s_z_bf16[IsBf16 ? 16 : 1][IsBf16 ? kBf16TileStride : 1];
  alignas(16) __shared__ uint16_t s_h_bf16[IsBf16 ? 16 : 1][IsBf16 ? kBf16TileStride : 1];
  __shared__ float s_hv[128];
  __shared__ float s_p_vi[128];
  __shared__ float s_dh[128];
  __shared__ float s_ff[512];
  __shared__ float s_half[128];
  __shared__ float s_red[8];
  __shared__ float s_logits_cur[AFM_MPNN_VOCAB];
  __shared__ float s_group_logits[AFM_MPNN_VOCAB];
  __shared__ float s_probs[AFM_MPNN_VOCAB];
  __shared__ int32_t s_j[16];
  __shared__ uint8_t s_bw[16];
  __shared__ int32_t s_aa_j[16];

  const uint32_t b = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31;

  const bool shared_g = (p.flags & AFM_MPNN_FLAG_SHARED_GRAPH) != 0u;
  const bool tie_groups = (p.flags & AFM_MPNN_FLAG_TIE_GROUPS) != 0u;
  const bool ext_noise = (p.flags & AFM_MPNN_FLAG_EXTERNAL_NOISE) != 0u;
  const bool ret_lp = (p.flags & AFM_MPNN_FLAG_RETURN_LOG_PROBS) != 0u && p.log_probs_out != nullptr;
  const bool ret_pr = (p.flags & AFM_MPNN_FLAG_RETURN_PROBS) != 0u && p.probs_out != nullptr;

  const uint32_t g_idx = shared_g ? 0u : b;
  const uint64_t L = static_cast<uint64_t>(p.L);
  const uint64_t K = static_cast<uint64_t>(p.K);
  const uint64_t B = static_cast<uint64_t>(p.B);
  const uint64_t G = static_cast<uint64_t>(p.G);
  const uint64_t g_node_base = static_cast<uint64_t>(g_idx) * L;
  const uint64_t b_node_base = static_cast<uint64_t>(b) * L;
  const uint64_t pe_layer_stride = G * L * K * 128ULL;
  const uint64_t pv0_layer_stride = G * L * 128ULL;
  const uint64_t pv_layer_stride = B * L * 128ULL;
  const uint64_t hvs_layer_stride = B * L * 128ULL;
  const float inv_scale = 1.0f / p.scale;

  void* s_z_ptr = IsBf16 ? static_cast<void*>(&s_z_bf16[0][0]) : static_cast<void*>(&s_z_f32[0][0]);
  void* s_h_ptr = IsBf16 ? static_cast<void*>(&s_h_bf16[0][0]) : static_cast<void*>(&s_h_f32[0][0]);

  const uint32_t n_grp = tie_groups ? p.num_groups : p.L;

  // Guard against malformed traced CSR leaving any output slot uninitialized.
  for (uint32_t i = tid; i < p.L; i += 256u) {
    p.S_out[b_node_base + i] = static_cast<int32_t>(AFM_MPNN_SENTINEL_AA);
  }
  if (ret_pr) {
    const uint64_t tot = static_cast<uint64_t>(p.L) * AFM_MPNN_VOCAB;
    float* pr_base = p.probs_out + b_node_base * AFM_MPNN_VOCAB;
    for (uint64_t idx = tid; idx < tot; idx += 256ULL) pr_base[idx] = 0.0f;
  }
  if (ret_lp) {
    const uint64_t tot = static_cast<uint64_t>(p.L) * AFM_MPNN_VOCAB;
    float* lp_base = p.log_probs_out + b_node_base * AFM_MPNN_VOCAB;
    for (uint64_t idx = tid; idx < tot; idx += 256ULL) lp_base[idx] = 0.0f;
  }
  __syncthreads();

  for (uint32_t grp = 0; grp < n_grp; ++grp) {
    if (tid < AFM_MPNN_VOCAB) s_group_logits[tid] = 0.0f;
    int32_t sp0 = tie_groups ? p.group_offsets[grp] : static_cast<int32_t>(grp);
    int32_t sp1 = tie_groups ? p.group_offsets[grp + 1] : static_cast<int32_t>(grp + 1u);
    if (sp0 < 0) sp0 = 0;
    if (sp1 < 0) sp1 = 0;
    const uint32_t p_start = (static_cast<uint32_t>(sp0) > p.L) ? p.L : static_cast<uint32_t>(sp0);
    const uint32_t p_end = (static_cast<uint32_t>(sp1) > p.L) ? p.L : static_cast<uint32_t>(sp1);
    if (p_end <= p_start) {
      __syncthreads();
      continue;
    }
    const int32_t raw_first = tie_groups
                                  ? p.group_nodes[p_start]
                                  : p.decoding_order[b_node_base + grp];
    const uint32_t t_first =
        (raw_first >= 0 && static_cast<uint32_t>(raw_first) < p.L)
            ? static_cast<uint32_t>(raw_first)
            : 0u;
    const int32_t raw_last =
        tie_groups ? p.group_nodes[p_end - 1u] : static_cast<int32_t>(t_first);
    const uint32_t t_last =
        (raw_last >= 0 && static_cast<uint32_t>(raw_last) < p.L)
            ? static_cast<uint32_t>(raw_last)
            : t_first;

    for (uint32_t pos = p_start; pos < p_end; ++pos) {
      const int32_t raw_t = tie_groups ? p.group_nodes[pos] : static_cast<int32_t>(t_first);
      if (raw_t < 0 || static_cast<uint32_t>(raw_t) >= p.L) continue;
      const uint32_t t = static_cast<uint32_t>(raw_t);
      const float w_t = (tie_groups && p.group_weights != nullptr) ? p.group_weights[pos] : 1.0f;
      const float m_t = p.mask[g_node_base + t];
      const float cm_t = m_t * p.chain_mask[b_node_base + t];
      const int32_t rank_t = p.rank[b_node_base + t];

      if (m_t == 0.0f) {
        if (tid < 128u) {
          s_hv[tid] = 0.0f;
          const uint64_t bt_off = (b_node_base + t) * 128ULL + tid;
          MpnnScalar<IsBf16>::store(p.h_V_stack, 0ULL * hvs_layer_stride + bt_off, 0.0f);
          MpnnScalar<IsBf16>::store(p.h_V_stack, 1ULL * hvs_layer_stride + bt_off, 0.0f);
          MpnnScalar<IsBf16>::store(p.h_V_stack, 2ULL * hvs_layer_stride + bt_off, 0.0f);
          MpnnScalar<IsBf16>::store(p.P_v, 0ULL * pv_layer_stride + bt_off, 0.0f);
          MpnnScalar<IsBf16>::store(p.P_v, 1ULL * pv_layer_stride + bt_off, 0.0f);
        }
        __syncthreads();
      } else {
        for (uint32_t l = 0; l < 3u; ++l) {
          const MpnnDecLayerPtrs& dl = p.dec[l];
          if (tid < 128u) {
            if (l == 0u) {
              s_hv[tid] = MpnnScalar<IsBf16>::load(p.h_V_enc, (g_node_base + t) * 128ULL + tid);
            } else {
              s_hv[tid] = MpnnScalar<IsBf16>::load(
                  p.h_V_stack, static_cast<uint64_t>(l - 1u) * hvs_layer_stride +
                                   (b_node_base + t) * 128ULL + tid);
            }
            s_dh[tid] = 0.0f;
          }
          __syncthreads();

          mpnn_matvec_128_to_128<IsBf16>(s_hv, dl.w1_vi, nullptr, s_p_vi, static_cast<int>(tid));
          __syncthreads();

          const uint64_t e_row = (g_node_base + t) * K;
          const uint64_t pe_base = static_cast<uint64_t>(l) * pe_layer_stride + e_row * 128ULL;
          const uint64_t pv0_base = static_cast<uint64_t>(l) * pv0_layer_stride + g_node_base * 128ULL;
          const uint64_t pv_prev_base =
              (l == 0u) ? pv0_base
                        : (static_cast<uint64_t>(l - 1u) * pv_layer_stride + b_node_base * 128ULL);

          for (uint32_t k0 = 0; k0 < p.K; k0 += 16u) {
            const uint32_t k_cnt = (k0 + 16u <= p.K) ? 16u : (p.K - k0);
            if (tid < 16u) {
              if (tid < k_cnt) {
                const int32_t raw_j = p.E_idx[e_row + k0 + tid];
                const uint32_t j = (raw_j >= 0 && static_cast<uint32_t>(raw_j) < p.L)
                                       ? static_cast<uint32_t>(raw_j)
                                       : 0u;
                s_j[tid] = static_cast<int32_t>(j);
                const uint8_t bw = (p.rank[b_node_base + j] < rank_t) ? 1u : 0u;
                s_bw[tid] = bw;
                int32_t aa = p.S_cur[b_node_base + j];
                if (aa < 0 || aa > static_cast<int32_t>(AFM_MPNN_SENTINEL_AA)) {
                  aa = static_cast<int32_t>(AFM_MPNN_SENTINEL_AA);
                }
                s_aa_j[tid] = aa;
              } else {
                s_j[tid] = 0;
                s_bw[tid] = 0u;
                s_aa_j[tid] = static_cast<int32_t>(AFM_MPNN_SENTINEL_AA);
              }
            }
            __syncthreads();

            // Form z1 = P_e + p_vi + (bw ? (L_s[S[j]] + P_v[l][j]) : P_v0[l][j]) -> GELU -> s_z.
            for (uint32_t idx = tid; idx < 16u * 128u; idx += 256u) {
              const uint32_t kk = idx >> 7;
              const uint32_t c = idx & 127u;
              if (kk < k_cnt) {
                const uint32_t j = static_cast<uint32_t>(s_j[kk]);
                float z = MpnnScalar<IsBf16>::load(
                              p.P_e, pe_base + static_cast<uint64_t>(k0 + kk) * 128ULL + c) +
                          s_p_vi[c];
                if (s_bw[kk] != 0u) {
                  z += MpnnScalar<IsBf16>::load(
                      dl.l_s, static_cast<uint64_t>(s_aa_j[kk]) * 128ULL + c);
                  if (l == 0u) {
                    z += MpnnScalar<IsBf16>::load(p.P_v0, pv0_base + static_cast<uint64_t>(j) * 128ULL + c);
                  } else {
                    z += MpnnScalar<IsBf16>::load(p.P_v, pv_prev_base + static_cast<uint64_t>(j) * 128ULL + c);
                  }
                } else {
                  z += MpnnScalar<IsBf16>::load(p.P_v0, pv0_base + static_cast<uint64_t>(j) * 128ULL + c);
                }
                const float gz = mpnn_gelu_f32(z);
                if constexpr (IsBf16) {
                  s_z_bf16[kk][c] = mpnn_f32_to_bf16_bits(gz);
                } else {
                  s_z_f32[kk][c] = gz;
                }
              } else {
                if constexpr (IsBf16) {
                  s_z_bf16[kk][c] = 0u;
                } else {
                  s_z_f32[kk][c] = 0.0f;
                }
              }
            }
            __syncthreads();

            mpnn_tile16_gemm_128x128<IsBf16, true>(
                static_cast<int>(k_cnt), s_z_ptr, dl.w2, dl.b2, s_h_ptr, nullptr, nullptr, static_cast<int>(tid));
            __syncthreads();

            mpnn_tile16_gemm_128x128<IsBf16, false>(
                static_cast<int>(k_cnt), s_h_ptr, dl.w3, dl.b3, nullptr, s_dh, s_half, static_cast<int>(tid));
            __syncthreads();
          }

          if (tid < 128u) s_hv[tid] += s_dh[tid] * inv_scale;
          __syncthreads();
          mpnn_layernorm128_block(s_hv, dl.norm1_w, dl.norm1_b, p.eps, s_red, static_cast<int>(tid));

          mpnn_ffn_128_512_128<IsBf16>(
              s_hv, dl.dense_in_w, dl.dense_in_b, dl.dense_out_w, dl.dense_out_b,
              s_ff, s_dh, s_half, static_cast<int>(tid));
          if (tid < 128u) s_hv[tid] += s_dh[tid];
          __syncthreads();
          mpnn_layernorm128_block(s_hv, dl.norm2_w, dl.norm2_b, p.eps, s_red, static_cast<int>(tid));

          if (tid < 128u) {
            s_hv[tid] *= m_t;
            MpnnScalar<IsBf16>::store(
                p.h_V_stack, static_cast<uint64_t>(l) * hvs_layer_stride +
                                 (b_node_base + t) * 128ULL + tid,
                s_hv[tid]);
          }
          __syncthreads();

          if (l + 1u < 3u) {
            mpnn_matvec_128_to_128<IsBf16>(s_hv, p.dec[l + 1u].w1_vj, nullptr, s_p_vi, static_cast<int>(tid));
            __syncthreads();
            if (tid < 128u) {
              MpnnScalar<IsBf16>::store(
                  p.P_v, static_cast<uint64_t>(l) * pv_layer_stride +
                             (b_node_base + t) * 128ULL + tid,
                  s_p_vi[tid]);
            }
            __syncthreads();
          }
        }
      }

      // Output head W_out [21, 128] -> s_logits_cur[0..20] (8 warps cooperatively).
      for (uint32_t c = warp; c < AFM_MPNN_VOCAB; c += 8u) {
        float acc = 0.0f;
        for (uint32_t d = lane; d < 128u; d += 32u) {
          acc += mpnn_load_w<IsBf16>(p.w_out_w, static_cast<int>(c), static_cast<int>(d), 21, 128) *
                 s_hv[d];
        }
        acc = mpnn_warp_sum(acc);
        if (lane == 0) s_logits_cur[c] = acc + p.w_out_b[c];
      }
      __syncthreads();

      if (tid == 0u) {
        if (ret_lp) {
          float mx = s_logits_cur[0];
          for (uint32_t c = 1; c < AFM_MPNN_VOCAB; ++c) mx = fmaxf(mx, s_logits_cur[c]);
          float sum_e = 0.0f;
          for (uint32_t c = 0; c < AFM_MPNN_VOCAB; ++c) sum_e += expf(s_logits_cur[c] - mx);
          const float lse = mx + logf(sum_e);
          float* lp_dst = p.log_probs_out + (b_node_base + t) * AFM_MPNN_VOCAB;
          for (uint32_t c = 0; c < AFM_MPNN_VOCAB; ++c) {
            lp_dst[c] = cm_t * (s_logits_cur[c] - lse);
          }
        }

        if (p.sample_mode == AFM_MPNN_SAMPLE_MODE_LIGAND) {
          for (uint32_t c = 0; c < AFM_MPNN_VOCAB; ++c) {
            s_group_logits[c] += w_t * s_logits_cur[c];
          }
        } else if (p.sample_mode == AFM_MPNN_SAMPLE_MODE_PROTEIN) {
          const float temp_t = (p.temp_per_res != nullptr) ? p.temp_per_res[b_node_base + t] : 1.0f;
          const float inv_t = 1.0f / temp_t;
          for (uint32_t c = 0; c < AFM_MPNN_VOCAB; ++c) {
            s_group_logits[c] += w_t * (s_logits_cur[c] * inv_t);
          }
        } else {
          const float* bias_t = (p.bias_per_res != nullptr)
                                    ? (p.bias_per_res + (b_node_base + t) * AFM_MPNN_VOCAB)
                                    : nullptr;
          for (uint32_t c = 0; c < AFM_MPNN_VOCAB; ++c) {
            const float bv = (bias_t != nullptr) ? bias_t[c] : 0.0f;
            s_group_logits[c] += w_t * (s_logits_cur[c] + bv);
          }
        }
      }
      __syncthreads();
    } // end group members loop

    // Sample once for the entire tied group and commit S_cur / S_out.
    if (tid == 0u) {
      const float temp_first =
          (p.temp_per_res != nullptr) ? p.temp_per_res[b_node_base + t_first] : 1.0f;
      const float temp_last =
          (p.temp_per_res != nullptr) ? p.temp_per_res[b_node_base + t_last] : 1.0f;
      const float* bias_last =
          (p.bias_per_res != nullptr) ? (p.bias_per_res + (b_node_base + t_last) * AFM_MPNN_VOCAB)
                                      : nullptr;
      const uint8_t* omit_last =
          (p.omit_mask != nullptr) ? (p.omit_mask + (b_node_base + t_last) * AFM_MPNN_VOCAB)
                                   : nullptr;

      float noise[AFM_MPNN_VOCAB];
      if (ext_noise) {
        const float* src = p.external_noise + (b_node_base + t_first) * AFM_MPNN_VOCAB;
        for (uint32_t c = 0; c < AFM_MPNN_VOCAB; ++c) noise[c] = src[c];
      } else {
        const uint32_t k0 = static_cast<uint32_t>(p.seed & 0xFFFFFFFFULL);
        const uint32_t k1 = static_cast<uint32_t>(p.seed >> 32);
        const uint32_t off_lo = static_cast<uint32_t>(p.rng_offset & 0xFFFFFFFFULL);
        const uint32_t off_hi = static_cast<uint32_t>(p.rng_offset >> 32);
        for (uint32_t chunk = 0; chunk < 6u; ++chunk) {
          uint32_t r0, r1, r2, r3;
          mpnn_philox4x32_10(b, grp, off_lo + chunk, off_hi, k0, k1, &r0, &r1, &r2, &r3);
          const uint32_t base_c = chunk * 4u;
          if (base_c + 0u < AFM_MPNN_VOCAB) noise[base_c + 0u] = mpnn_u32_to_open01(r0);
          if (base_c + 1u < AFM_MPNN_VOCAB) noise[base_c + 1u] = mpnn_u32_to_open01(r1);
          if (base_c + 2u < AFM_MPNN_VOCAB) noise[base_c + 2u] = mpnn_u32_to_open01(r2);
          if (base_c + 3u < AFM_MPNN_VOCAB) noise[base_c + 3u] = mpnn_u32_to_open01(r3);
        }
      }

      int32_t s_draw = 0;
      if (p.sample_mode == AFM_MPNN_SAMPLE_MODE_LIGAND) {
        float adj[AFM_MPNN_VOCAB];
        const float inv_t = 1.0f / temp_first;
        for (uint32_t c = 0; c < AFM_MPNN_VOCAB; ++c) {
          const float bv = (bias_last != nullptr) ? bias_last[c] : 0.0f;
          adj[c] = (s_group_logits[c] + bv) * inv_t;
        }
        float mx = adj[0];
        for (uint32_t c = 1; c < AFM_MPNN_VOCAB; ++c) mx = fmaxf(mx, adj[c]);
        float sum21 = 0.0f;
        for (uint32_t c = 0; c < AFM_MPNN_VOCAB; ++c) {
          s_probs[c] = expf(adj[c] - mx);
          sum21 += s_probs[c];
        }
        const float inv_s21 = 1.0f / sum21;
        float sum20 = 0.0f;
        for (uint32_t c = 0; c < 20u; ++c) {
          s_probs[c] *= inv_s21;
          sum20 += s_probs[c];
        }
        s_probs[20] = 0.0f;
        if (sum20 > 0.0f) {
          const float inv_s20 = 1.0f / sum20;
          for (uint32_t c = 0; c < 20u; ++c) s_probs[c] *= inv_s20;
        }
        float best_score = -1.0f;
        for (uint32_t c = 0; c < 20u; ++c) {
          const float pc = s_probs[c];
          if (pc <= 0.0f) continue;
          const float u = fminf(fmaxf(noise[c], 1e-7f), 1.0f - 1e-7f);
          const float q = -logf(u);
          const float sc = pc / q;
          if (sc > best_score) {
            best_score = sc;
            s_draw = static_cast<int32_t>(c);
          }
        }
      } else if (p.sample_mode == AFM_MPNN_SAMPLE_MODE_PROTEIN) {
        float adj[AFM_MPNN_VOCAB];
        const float inv_tl = 1.0f / temp_last;
        for (uint32_t c = 0; c < AFM_MPNN_VOCAB; ++c) {
          const float bv = (bias_last != nullptr) ? bias_last[c] : 0.0f;
          const float om = (omit_last != nullptr && omit_last[c] != 0u) ? 1e8f : 0.0f;
          adj[c] = s_group_logits[c] + bv * inv_tl - om;
        }
        float mx = adj[0];
        for (uint32_t c = 1; c < AFM_MPNN_VOCAB; ++c) mx = fmaxf(mx, adj[c]);
        float sum21 = 0.0f;
        for (uint32_t c = 0; c < AFM_MPNN_VOCAB; ++c) {
          s_probs[c] = expf(adj[c] - mx);
          sum21 += s_probs[c];
        }
        const float inv_s21 = 1.0f / sum21;
        for (uint32_t c = 0; c < AFM_MPNN_VOCAB; ++c) s_probs[c] *= inv_s21;
        float best_score = -1.0f;
        for (uint32_t c = 0; c < AFM_MPNN_VOCAB; ++c) {
          const float pc = s_probs[c];
          if (pc <= 0.0f) continue;
          const float u = fminf(fmaxf(noise[c], 1e-7f), 1.0f - 1e-7f);
          const float q = -logf(u);
          const float sc = pc / q;
          if (sc > best_score) {
            best_score = sc;
            s_draw = static_cast<int32_t>(c);
          }
        }
      } else {
        // AFM_MPNN_SAMPLE_MODE_JAX_GUMBEL
        const float inv_tf = 1.0f / temp_first;
        float mx = s_group_logits[0] * inv_tf;
        for (uint32_t c = 1; c < 20u; ++c) mx = fmaxf(mx, s_group_logits[c] * inv_tf);
        float sum20 = 0.0f;
        for (uint32_t c = 0; c < 20u; ++c) {
          s_probs[c] = expf(s_group_logits[c] * inv_tf - mx);
          sum20 += s_probs[c];
        }
        const float inv_s20 = 1.0f / sum20;
        for (uint32_t c = 0; c < 20u; ++c) s_probs[c] *= inv_s20;
        s_probs[20] = 0.0f;

        float best_val = -3.402823466e+38f;
        for (uint32_t c = 0; c < 20u; ++c) {
          float g_val = noise[c];
          if (!ext_noise) {
            const float u = fminf(fmaxf(noise[c], 1e-7f), 1.0f - 1e-7f);
            g_val = -logf(-logf(u));
          }
          const float val = s_group_logits[c] * inv_tf + g_val;
          if (c == 0u || val > best_val) {
            best_val = val;
            s_draw = static_cast<int32_t>(c);
          }
        }
      }

      // Match exact upstream LigandMPNN tied loop semantics (S_t carries across members).
      for (uint32_t pos = p_start; pos < p_end; ++pos) {
        const int32_t raw_t = tie_groups ? p.group_nodes[pos] : static_cast<int32_t>(t_first);
        if (raw_t < 0 || static_cast<uint32_t>(raw_t) >= p.L) continue;
        const uint32_t t = static_cast<uint32_t>(raw_t);
        const float cm_t = p.mask[g_node_base + t] * p.chain_mask[b_node_base + t];
        if (ret_pr) {
          float* pr_dst = p.probs_out + (b_node_base + t) * AFM_MPNN_VOCAB;
          for (uint32_t c = 0; c < AFM_MPNN_VOCAB; ++c) {
            pr_dst[c] = cm_t * s_probs[c];
          }
        }
        if (cm_t == 0.0f) {
          s_draw = p.S_true[b_node_base + t];
        }
        p.S_cur[b_node_base + t] = s_draw;
        p.S_out[b_node_base + t] = s_draw;
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// Launch helpers shared by encode, decode, and fused sample entrypoints
// ============================================================================

template <bool IsBf16>
int32_t mpnn_launch_encode_typed(
    cudaStream_t stream,
    const AfmMpnnConfig* cfg,
    const void* slab,
    const AfmMpnnSlabOffsets* off,
    const MpnnWsLayout* ws_lay,
    const float* X_backbone,
    const float* mask,
    const int32_t* residue_idx,
    const int32_t* chain_labels,
    void* h_V_out,
    void* h_E_out,
    int32_t* E_idx_out,
    void* ws) {
  const bool shared_g = (cfg->flags & AFM_MPNN_FLAG_SHARED_GRAPH) != 0ULL;
  const uint32_t G = shared_g ? 1u : cfg->B;
  const uint32_t L = cfg->L;
  const uint32_t K = cfg->K;
  const uint32_t total_nodes = G * L;
  const uint32_t total_edges = L * K;

  float* cb_ptr = reinterpret_cast<float*>(mpnn_ws_ptr(ws, ws_lay->coords_cb));
  float* d_nbr_ptr = reinterpret_cast<float*>(mpnn_ws_ptr(ws, ws_lay->d_nbr));
  void* hv_tmp = mpnn_ws_ptr(ws, ws_lay->enc_h_v_tmp);
  float* p_self = reinterpret_cast<float*>(mpnn_ws_ptr(ws, ws_lay->enc_p_self));
  float* p_nbr = reinterpret_cast<float*>(mpnn_ws_ptr(ws, ws_lay->enc_p_nbr));

  MPNN_LAUNCH(mpnn_prep_cb_kernel, (total_nodes + 127u) / 128u, 128u, 0, stream,
              X_backbone, cb_ptr, total_nodes);

  dim3 knn_grid(L, G, 1u);
  MPNN_LAUNCH(mpnn_knn_kernel, knn_grid, 256u, 0, stream,
              X_backbone, mask, E_idx_out, d_nbr_ptr, L, K);

  dim3 edge_grid((total_edges + 7u) / 8u, G, 1u);
  MPNN_LAUNCH(mpnn_edge_features_kernel<IsBf16>, edge_grid, 256u, 0, stream,
              X_backbone, cb_ptr, residue_idx, chain_labels, E_idx_out, d_nbr_ptr,
              reinterpret_cast<const float*>(mpnn_slab_ptr(slab, off->pos_lut)),
              mpnn_slab_ptr(slab, off->edge_embed_w),
              reinterpret_cast<const float*>(mpnn_slab_ptr(slab, off->norm_edges_w)),
              reinterpret_cast<const float*>(mpnn_slab_ptr(slab, off->norm_edges_b)),
              mpnn_slab_ptr(slab, off->w_e_w),
              reinterpret_cast<const float*>(mpnn_slab_ptr(slab, off->w_e_b)),
              h_E_out, L, K, cfg->eps);

  const uint64_t hv_bytes =
      static_cast<uint64_t>(total_nodes) * 128ULL * (IsBf16 ? 2ULL : 4ULL);
  if (cudaMemsetAsync(h_V_out, 0, static_cast<size_t>(hv_bytes), stream) != cudaSuccess) {
    return AFM_MPNN_ERR_CUDA;
  }

  dim3 node_grid(L, G, 1u);
  dim3 edge16_grid((total_edges + 15u) / 16u, G, 1u);
  // Start l=0 reading implicit zeros (skip_hv_terms=1) -> h_V_out,
  // l=1: h_V_out -> hv_tmp, l=2: hv_tmp -> h_V_out (final lands in h_V_out).
  void* hv_src_ptrs[3] = {nullptr, h_V_out, hv_tmp};
  void* hv_dst_ptrs[3] = {h_V_out, hv_tmp, h_V_out};

  for (uint32_t l = 0; l < 3u; ++l) {
    const AfmMpnnEncLayerOffsets& el = off->enc[l];
    if (l > 0u) {
      MPNN_LAUNCH(mpnn_enc_proj_node_kernel<IsBf16>, node_grid, 256u, 0, stream,
                  hv_src_ptrs[l],
                  mpnn_slab_ptr(slab, el.w1_self_w),
                  mpnn_slab_ptr(slab, el.w1_nbr_w),
                  p_self, p_nbr, L);
    }
    MPNN_LAUNCH(mpnn_enc_node_kernel<IsBf16>, node_grid, 256u, 0, stream,
                hv_src_ptrs[l], h_E_out, E_idx_out, mask, p_self, p_nbr,
                mpnn_slab_ptr(slab, el.w1_edge_w),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.b1)),
                mpnn_slab_ptr(slab, el.w2_w),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.b2)),
                mpnn_slab_ptr(slab, el.w3_w),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.b3)),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.norm1_w)),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.norm1_b)),
                mpnn_slab_ptr(slab, el.dense_in_w),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.dense_in_b)),
                mpnn_slab_ptr(slab, el.dense_out_w),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.dense_out_b)),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.norm2_w)),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.norm2_b)),
                hv_dst_ptrs[l], L, K, (l == 0u) ? 1u : 0u, cfg->scale, cfg->eps);

    MPNN_LAUNCH(mpnn_enc_proj_node_kernel<IsBf16>, node_grid, 256u, 0, stream,
                hv_dst_ptrs[l],
                mpnn_slab_ptr(slab, el.w11_self_w),
                mpnn_slab_ptr(slab, el.w11_nbr_w),
                p_self, p_nbr, L);

    MPNN_LAUNCH(mpnn_enc_edge_kernel<IsBf16>, edge16_grid, 256u, 0, stream,
                h_E_out, E_idx_out, p_self, p_nbr,
                mpnn_slab_ptr(slab, el.w11_edge_w),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.b11)),
                mpnn_slab_ptr(slab, el.w12_w),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.b12)),
                mpnn_slab_ptr(slab, el.w13_w),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.b13)),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.norm3_w)),
                reinterpret_cast<const float*>(mpnn_slab_ptr(slab, el.norm3_b)),
                L, K, cfg->eps);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_MPNN_OK : AFM_MPNN_ERR_CUDA;
}

template <bool IsBf16>
int32_t mpnn_launch_decode_typed(
    cudaStream_t stream,
    const AfmMpnnConfig* cfg,
    const void* slab,
    const AfmMpnnSlabOffsets* off,
    const MpnnWsLayout* ws_lay,
    const void* h_V_enc,
    const void* h_E_enc,
    const int32_t* E_idx,
    const float* mask,
    const float* chain_mask,
    const int32_t* S_true,
    const int32_t* decoding_order,
    const float* bias_per_res,
    const float* temperature_per_res,
    const uint8_t* omit_mask,
    uint32_t num_groups,
    const int32_t* group_offsets,
    const int32_t* group_nodes,
    const float* group_weights,
    const float* external_u_or_gumbel,
    uint64_t seed,
    uint64_t rng_offset,
    int32_t* S_out,
    float* probs_out,
    float* log_probs_out,
    void* ws) {
  const bool shared_g = (cfg->flags & AFM_MPNN_FLAG_SHARED_GRAPH) != 0ULL;
  const bool tie_groups = (cfg->flags & AFM_MPNN_FLAG_TIE_GROUPS) != 0ULL;
  const bool sim_groups = (cfg->flags & AFM_MPNN_FLAG_SIMULTANEOUS_GROUPS) != 0ULL;
  const uint32_t G = shared_g ? 1u : cfg->B;
  const uint64_t total_nodes_g = static_cast<uint64_t>(G) * static_cast<uint64_t>(cfg->L);
  const uint64_t total_edges_g = total_nodes_g * static_cast<uint64_t>(cfg->K);

  void* p_e = mpnn_ws_ptr(ws, ws_lay->p_e);
  void* p_v0 = mpnn_ws_ptr(ws, ws_lay->p_v0);
  void* p_v = mpnn_ws_ptr(ws, ws_lay->p_v);
  void* h_v_stack = mpnn_ws_ptr(ws, ws_lay->h_v_stack);
  int32_t* rank = reinterpret_cast<int32_t*>(mpnn_ws_ptr(ws, ws_lay->rank));
  int32_t* s_cur = reinterpret_cast<int32_t*>(mpnn_ws_ptr(ws, ws_lay->s_cur));

  MPNN_LAUNCH(mpnn_dec_precompute_pe_kernel<IsBf16>,
              static_cast<uint32_t>((total_edges_g + 7ULL) / 8ULL), 256u, 0, stream,
              h_E_enc,
              mpnn_slab_ptr(slab, off->dec[0].w1_e_w),
              reinterpret_cast<const float*>(mpnn_slab_ptr(slab, off->dec[0].b1)),
              mpnn_slab_ptr(slab, off->dec[1].w1_e_w),
              reinterpret_cast<const float*>(mpnn_slab_ptr(slab, off->dec[1].b1)),
              mpnn_slab_ptr(slab, off->dec[2].w1_e_w),
              reinterpret_cast<const float*>(mpnn_slab_ptr(slab, off->dec[2].b1)),
              p_e, total_edges_g);

  MPNN_LAUNCH(mpnn_dec_precompute_pv0_kernel<IsBf16>,
              static_cast<uint32_t>((total_nodes_g + 7ULL) / 8ULL), 256u, 0, stream,
              h_V_enc,
              mpnn_slab_ptr(slab, off->dec[0].w1_vj_w),
              mpnn_slab_ptr(slab, off->dec[1].w1_vj_w),
              mpnn_slab_ptr(slab, off->dec[2].w1_vj_w),
              p_v0, total_nodes_g);

  MPNN_LAUNCH(mpnn_dec_init_rank_kernel, cfg->B, 256u, 0, stream,
              decoding_order, group_offsets, group_nodes, rank, s_cur,
              cfg->L, tie_groups ? num_groups : cfg->L, tie_groups ? 1u : 0u,
              sim_groups ? 1u : 0u);

  MpnnDecKernelParams kp;
  std::memset(&kp, 0, sizeof(kp));
  for (uint32_t l = 0; l < 3u; ++l) {
    const AfmMpnnDecLayerOffsets& dl = off->dec[l];
    kp.dec[l].w1_vi = mpnn_slab_ptr(slab, dl.w1_vi_w);
    kp.dec[l].w1_vj = mpnn_slab_ptr(slab, dl.w1_vj_w);
    kp.dec[l].l_s = mpnn_slab_ptr(slab, dl.l_s);
    kp.dec[l].w2 = mpnn_slab_ptr(slab, dl.w2_w);
    kp.dec[l].b2 = reinterpret_cast<const float*>(mpnn_slab_ptr(slab, dl.b2));
    kp.dec[l].w3 = mpnn_slab_ptr(slab, dl.w3_w);
    kp.dec[l].b3 = reinterpret_cast<const float*>(mpnn_slab_ptr(slab, dl.b3));
    kp.dec[l].norm1_w = reinterpret_cast<const float*>(mpnn_slab_ptr(slab, dl.norm1_w));
    kp.dec[l].norm1_b = reinterpret_cast<const float*>(mpnn_slab_ptr(slab, dl.norm1_b));
    kp.dec[l].dense_in_w = mpnn_slab_ptr(slab, dl.dense_in_w);
    kp.dec[l].dense_in_b = reinterpret_cast<const float*>(mpnn_slab_ptr(slab, dl.dense_in_b));
    kp.dec[l].dense_out_w = mpnn_slab_ptr(slab, dl.dense_out_w);
    kp.dec[l].dense_out_b = reinterpret_cast<const float*>(mpnn_slab_ptr(slab, dl.dense_out_b));
    kp.dec[l].norm2_w = reinterpret_cast<const float*>(mpnn_slab_ptr(slab, dl.norm2_w));
    kp.dec[l].norm2_b = reinterpret_cast<const float*>(mpnn_slab_ptr(slab, dl.norm2_b));
  }
  kp.w_out_w = mpnn_slab_ptr(slab, off->w_out_w);
  kp.w_out_b = reinterpret_cast<const float*>(mpnn_slab_ptr(slab, off->w_out_b));
  kp.h_V_enc = h_V_enc;
  kp.E_idx = E_idx;
  kp.mask = mask;
  kp.chain_mask = chain_mask;
  kp.S_true = S_true;
  kp.decoding_order = decoding_order;
  kp.bias_per_res = bias_per_res;
  kp.temp_per_res = temperature_per_res;
  kp.omit_mask = omit_mask;
  kp.group_offsets = group_offsets;
  kp.group_nodes = group_nodes;
  kp.group_weights = group_weights;
  kp.external_noise = external_u_or_gumbel;
  kp.P_e = p_e;
  kp.P_v0 = p_v0;
  kp.P_v = p_v;
  kp.h_V_stack = h_v_stack;
  kp.rank = rank;
  kp.S_cur = s_cur;
  kp.S_out = S_out;
  kp.probs_out = probs_out;
  kp.log_probs_out = log_probs_out;
  kp.seed = seed;
  kp.rng_offset = rng_offset;
  kp.B = cfg->B;
  kp.G = G;
  kp.L = cfg->L;
  kp.K = cfg->K;
  kp.num_groups = tie_groups ? num_groups : cfg->L;
  kp.sample_mode = cfg->sample_mode;
  kp.flags = static_cast<uint32_t>(cfg->flags & 0xFFFFFFFFULL);
  kp.scale = cfg->scale;
  kp.eps = cfg->eps;

  MPNN_LAUNCH(mpnn_dec_persistent_kernel<IsBf16>, cfg->B, 256u, 0, stream, kp);
  return (cudaGetLastError() == cudaSuccess) ? AFM_MPNN_OK : AFM_MPNN_ERR_CUDA;
}

} // namespace

// ============================================================================
// Public C-ABI entrypoints
// ============================================================================

extern "C" AFM_MPNN_EXPORT uint32_t afm_mpnn_api_version(void) {
  return AFM_MPNN_API_VERSION;
}

extern "C" AFM_MPNN_EXPORT int32_t afm_mpnn_validate_config(
    const AfmMpnnConfig* cfg) {
  if (cfg == nullptr) return AFM_MPNN_ERR_INVALID_ARG;
  if (cfg->struct_bytes != sizeof(AfmMpnnConfig)) return AFM_MPNN_ERR_INVALID_ARG;
  if (cfg->version != AFM_MPNN_API_VERSION) return AFM_MPNN_ERR_INVALID_ARG;
  if (!mpnn_valid_arch(cfg->arch_id)) return AFM_MPNN_ERR_UNSUPPORTED_ARCH;
  if (cfg->B == 0u || cfg->B > AFM_MPNN_MAX_BATCH) return AFM_MPNN_ERR_INVALID_ARG;
  if (cfg->L == 0u || cfg->L > AFM_MPNN_MAX_L) return AFM_MPNN_ERR_INVALID_ARG;
  if (cfg->K == 0u || cfg->K > AFM_MPNN_MAX_K || cfg->K > cfg->L) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  if (cfg->C != AFM_MPNN_C) return AFM_MPNN_ERR_INVALID_ARG;
  if (cfg->num_enc != AFM_MPNN_NUM_ENC) return AFM_MPNN_ERR_INVALID_ARG;
  if (cfg->num_dec != AFM_MPNN_NUM_DEC) return AFM_MPNN_ERR_INVALID_ARG;
  if (cfg->num_rbf != AFM_MPNN_NUM_RBF) return AFM_MPNN_ERR_INVALID_ARG;
  if (cfg->vocab != AFM_MPNN_VOCAB) return AFM_MPNN_ERR_INVALID_ARG;
  if (cfg->sample_mode > AFM_MPNN_SAMPLE_MODE_JAX_GUMBEL) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  if (!std::isfinite(cfg->scale) || cfg->scale <= 0.0f) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  if (!std::isfinite(cfg->eps) || cfg->eps <= 0.0f) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  if ((cfg->flags & ~AFM_MPNN_FLAG_VALID_MASK) != 0ULL) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  return AFM_MPNN_OK;
}

extern "C" AFM_MPNN_EXPORT int32_t afm_mpnn_slab_offsets(
    const AfmMpnnConfig* cfg,
    AfmMpnnSlabOffsets* offsets_out) {
  if (offsets_out == nullptr) return AFM_MPNN_ERR_INVALID_ARG;
  const int32_t rc = afm_mpnn_validate_config(cfg);
  if (rc != AFM_MPNN_OK) return rc;

  const bool is_bf16 = (cfg->flags & AFM_MPNN_FLAG_FAST_BF16) != 0ULL;
  const uint64_t mb = is_bf16 ? 2ULL : 4ULL;
  uint64_t cur = sizeof(AfmMpnnSlabHeader);

  std::memset(offsets_out, 0, sizeof(*offsets_out));
  offsets_out->struct_bytes = sizeof(AfmMpnnSlabOffsets);
  offsets_out->is_bf16 = is_bf16 ? 1u : 0u;

  bool ok = true;
  ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_POS_BINS * AFM_MPNN_NUM_RBF * 4ULL, &offsets_out->pos_lut);
  ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_EDGE_IN * AFM_MPNN_C * mb, &offsets_out->edge_embed_w);
  ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &offsets_out->norm_edges_w);
  ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &offsets_out->norm_edges_b);
  ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &offsets_out->w_e_w);
  ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &offsets_out->w_e_b);
  ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_VOCAB * AFM_MPNN_C * 4ULL, &offsets_out->w_s);

  for (uint32_t l = 0; l < AFM_MPNN_NUM_ENC; ++l) {
    AfmMpnnEncLayerOffsets* e = &offsets_out->enc[l];
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &e->w1_self_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &e->w1_edge_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &e->w1_nbr_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &e->b1);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &e->w2_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &e->b2);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &e->w3_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &e->b3);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &e->norm1_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &e->norm1_b);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_FF * mb, &e->dense_in_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_FF * 4ULL, &e->dense_in_b);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_FF * AFM_MPNN_C * mb, &e->dense_out_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &e->dense_out_b);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &e->norm2_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &e->norm2_b);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &e->w11_self_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &e->w11_edge_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &e->w11_nbr_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &e->b11);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &e->w12_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &e->b12);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &e->w13_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &e->b13);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &e->norm3_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &e->norm3_b);
  }

  for (uint32_t l = 0; l < AFM_MPNN_NUM_DEC; ++l) {
    AfmMpnnDecLayerOffsets* d = &offsets_out->dec[l];
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &d->w1_vi_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &d->w1_e_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &d->w1_vj_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &d->b1);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_LS_ROWS * AFM_MPNN_C * mb, &d->l_s);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &d->w2_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &d->b2);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_C * mb, &d->w3_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &d->b3);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &d->norm1_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &d->norm1_b);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_FF * mb, &d->dense_in_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_FF * 4ULL, &d->dense_in_b);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_FF * AFM_MPNN_C * mb, &d->dense_out_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &d->dense_out_b);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &d->norm2_w);
    ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * 4ULL, &d->norm2_b);
  }

  ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_C * AFM_MPNN_VOCAB * mb, &offsets_out->w_out_w);
  ok = ok && mpnn_add_aligned(&cur, AFM_MPNN_VOCAB * 4ULL, &offsets_out->w_out_b);
  if (!ok) return AFM_MPNN_ERR_OVERFLOW;
  offsets_out->slab_bytes = cur;
  return AFM_MPNN_OK;
}

extern "C" AFM_MPNN_EXPORT int32_t afm_mpnn_query_sizes(
    const AfmMpnnConfig* cfg,
    uint64_t* slab_bytes_out,
    uint64_t* ws_bytes_out) {
  AfmMpnnSlabOffsets off;
  const int32_t rc = afm_mpnn_slab_offsets(cfg, &off);
  if (rc != AFM_MPNN_OK) return rc;
  MpnnWsLayout ws;
  if (!mpnn_compute_ws_layout(cfg, &ws)) return AFM_MPNN_ERR_OVERFLOW;
  if (slab_bytes_out != nullptr) *slab_bytes_out = off.slab_bytes;
  if (ws_bytes_out != nullptr) *ws_bytes_out = ws.total_bytes;
  return AFM_MPNN_OK;
}

extern "C" AFM_MPNN_EXPORT int32_t afm_mpnn_encode_fwd(
    void* stream,
    const AfmMpnnConfig* cfg,
    const void* slab,
    const float* X_backbone,
    const float* mask,
    const int32_t* residue_idx,
    const int32_t* chain_labels,
    void* h_V_out,
    void* h_E_out,
    int32_t* E_idx_out,
    void* ws) {
  AfmMpnnSlabOffsets off;
  const int32_t rc = mpnn_check_slab_header(cfg, slab, &off);
  if (rc != AFM_MPNN_OK) return rc;
  if (X_backbone == nullptr || mask == nullptr || residue_idx == nullptr ||
      chain_labels == nullptr || h_V_out == nullptr || h_E_out == nullptr ||
      E_idx_out == nullptr || ws == nullptr) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  MpnnWsLayout ws_lay;
  if (!mpnn_compute_ws_layout(cfg, &ws_lay)) return AFM_MPNN_ERR_OVERFLOW;

  cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
  if ((cfg->flags & AFM_MPNN_FLAG_FAST_BF16) != 0ULL) {
    return mpnn_launch_encode_typed<true>(
        cu_stream, cfg, slab, &off, &ws_lay,
        X_backbone, mask, residue_idx, chain_labels, h_V_out, h_E_out, E_idx_out, ws);
  }
  return mpnn_launch_encode_typed<false>(
      cu_stream, cfg, slab, &off, &ws_lay,
      X_backbone, mask, residue_idx, chain_labels, h_V_out, h_E_out, E_idx_out, ws);
}

extern "C" AFM_MPNN_EXPORT int32_t afm_mpnn_decode_sample_fwd(
    void* stream,
    const AfmMpnnConfig* cfg,
    const void* slab,
    const void* h_V_enc,
    const void* h_E_enc,
    const int32_t* E_idx,
    const float* mask,
    const float* chain_mask,
    const int32_t* S_true,
    const int32_t* decoding_order,
    const float* bias_per_res,
    const float* temperature_per_res,
    const uint8_t* omit_mask,
    uint32_t num_groups,
    const int32_t* group_offsets,
    const int32_t* group_nodes,
    const float* group_weights,
    const float* external_u_or_gumbel,
    uint64_t seed,
    uint64_t rng_offset,
    int32_t* S_out,
    float* probs_out,
    float* log_probs_out,
    void* ws) {
  AfmMpnnSlabOffsets off;
  const int32_t rc = mpnn_check_slab_header(cfg, slab, &off);
  if (rc != AFM_MPNN_OK) return rc;
  const bool tie_groups = (cfg->flags & AFM_MPNN_FLAG_TIE_GROUPS) != 0ULL;
  const bool ext_noise = (cfg->flags & AFM_MPNN_FLAG_EXTERNAL_NOISE) != 0ULL;
  if (h_V_enc == nullptr || h_E_enc == nullptr || E_idx == nullptr ||
      mask == nullptr || chain_mask == nullptr || S_true == nullptr ||
      S_out == nullptr || ws == nullptr) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  if (tie_groups) {
    if (num_groups == 0u || num_groups > cfg->L ||
        group_offsets == nullptr || group_nodes == nullptr) {
      return AFM_MPNN_ERR_INVALID_ARG;
    }
  } else if (decoding_order == nullptr) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  if (ext_noise && external_u_or_gumbel == nullptr) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  MpnnWsLayout ws_lay;
  if (!mpnn_compute_ws_layout(cfg, &ws_lay)) return AFM_MPNN_ERR_OVERFLOW;

  cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
  if ((cfg->flags & AFM_MPNN_FLAG_FAST_BF16) != 0ULL) {
    return mpnn_launch_decode_typed<true>(
        cu_stream, cfg, slab, &off, &ws_lay,
        h_V_enc, h_E_enc, E_idx, mask, chain_mask, S_true, decoding_order,
        bias_per_res, temperature_per_res, omit_mask,
        num_groups, group_offsets, group_nodes, group_weights,
        external_u_or_gumbel, seed, rng_offset, S_out, probs_out, log_probs_out, ws);
  }
  return mpnn_launch_decode_typed<false>(
      cu_stream, cfg, slab, &off, &ws_lay,
      h_V_enc, h_E_enc, E_idx, mask, chain_mask, S_true, decoding_order,
      bias_per_res, temperature_per_res, omit_mask,
      num_groups, group_offsets, group_nodes, group_weights,
      external_u_or_gumbel, seed, rng_offset, S_out, probs_out, log_probs_out, ws);
}

extern "C" AFM_MPNN_EXPORT int32_t afm_mpnn_sample_fwd(
    void* stream,
    const AfmMpnnConfig* cfg,
    const void* slab,
    const float* X_backbone,
    const float* mask,
    const int32_t* residue_idx,
    const int32_t* chain_labels,
    const float* chain_mask,
    const int32_t* S_true,
    const int32_t* decoding_order,
    const float* bias_per_res,
    const float* temperature_per_res,
    const uint8_t* omit_mask,
    uint32_t num_groups,
    const int32_t* group_offsets,
    const int32_t* group_nodes,
    const float* group_weights,
    const float* external_u_or_gumbel,
    uint64_t seed,
    uint64_t rng_offset,
    int32_t* S_out,
    float* probs_out,
    float* log_probs_out,
    void* ws) {
  AfmMpnnSlabOffsets off;
  int32_t rc = mpnn_check_slab_header(cfg, slab, &off);
  if (rc != AFM_MPNN_OK) return rc;
  const bool tie_groups = (cfg->flags & AFM_MPNN_FLAG_TIE_GROUPS) != 0ULL;
  const bool ext_noise = (cfg->flags & AFM_MPNN_FLAG_EXTERNAL_NOISE) != 0ULL;
  if (X_backbone == nullptr || mask == nullptr || residue_idx == nullptr ||
      chain_labels == nullptr || chain_mask == nullptr || S_true == nullptr ||
      S_out == nullptr || ws == nullptr) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  if (tie_groups) {
    if (num_groups == 0u || num_groups > cfg->L ||
        group_offsets == nullptr || group_nodes == nullptr) {
      return AFM_MPNN_ERR_INVALID_ARG;
    }
  } else if (decoding_order == nullptr) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  if (ext_noise && external_u_or_gumbel == nullptr) {
    return AFM_MPNN_ERR_INVALID_ARG;
  }
  MpnnWsLayout ws_lay;
  if (!mpnn_compute_ws_layout(cfg, &ws_lay)) return AFM_MPNN_ERR_OVERFLOW;

  void* h_v_int = mpnn_ws_ptr(ws, ws_lay.h_v_enc_int);
  void* h_e_int = mpnn_ws_ptr(ws, ws_lay.h_e_enc_int);
  int32_t* e_idx_int = reinterpret_cast<int32_t*>(mpnn_ws_ptr(ws, ws_lay.e_idx_int));

  cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
  if ((cfg->flags & AFM_MPNN_FLAG_FAST_BF16) != 0ULL) {
    rc = mpnn_launch_encode_typed<true>(
        cu_stream, cfg, slab, &off, &ws_lay,
        X_backbone, mask, residue_idx, chain_labels, h_v_int, h_e_int, e_idx_int, ws);
    if (rc != AFM_MPNN_OK) return rc;
    return mpnn_launch_decode_typed<true>(
        cu_stream, cfg, slab, &off, &ws_lay,
        h_v_int, h_e_int, e_idx_int, mask, chain_mask, S_true, decoding_order,
        bias_per_res, temperature_per_res, omit_mask,
        num_groups, group_offsets, group_nodes, group_weights,
        external_u_or_gumbel, seed, rng_offset, S_out, probs_out, log_probs_out, ws);
  }
  rc = mpnn_launch_encode_typed<false>(
      cu_stream, cfg, slab, &off, &ws_lay,
      X_backbone, mask, residue_idx, chain_labels, h_v_int, h_e_int, e_idx_int, ws);
  if (rc != AFM_MPNN_OK) return rc;
  return mpnn_launch_decode_typed<false>(
      cu_stream, cfg, slab, &off, &ws_lay,
      h_v_int, h_e_int, e_idx_int, mask, chain_mask, S_true, decoding_order,
      bias_per_res, temperature_per_res, omit_mask,
      num_groups, group_offsets, group_nodes, group_weights,
      external_u_or_gumbel, seed, rng_offset, S_out, probs_out, log_probs_out, ws);
}
