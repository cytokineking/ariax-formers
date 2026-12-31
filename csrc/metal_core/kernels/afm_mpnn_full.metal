// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 4C — Full 3-Encoder / 3-Decoder ProteinMPNN / LigandMPNN MSL 3.1 kernels
// compiled with safe_math=true (MTLMathModeSafe / strict IEEE-FP32).
//
// Architectural invariants:
//   - ZERO fast:: math calls; strict FP32 distances, RBFs, norms, GELU, softmax,
//     log_softmax, Philox4x32-10 RNG, and logits (even in FAST_BF16 mode).
//   - Exact AFMPN001 slab format matching csrc/core/abi/afm_mpnn_api.h:
//       * PRECISE_FP32: [in, out] FP32 matrices (coalesced across output channel)
//       * FAST_BF16:    [out, in] BF16 matrices (stored as ushort, RNE rounding)
//       * L_s[22, 128]: always row-major [22, 128] (row 21 == zero sentinel)
//   - Saturates all 40 M5 Max cores:
//       * Stage 1 Ca kNN:      (G * L) threadgroups x 128 threads
//       * Stage 1 edge embed:  (G * L * K) threadgroups x 128 threads
//       * Stage 2 enc proj:    (G * L) threadgroups x 128 threads
//       * Stage 2 node msg:    (G * L) threadgroups x 128 threads (deterministic k=0..K-1)
//       * Stage 2 edge update: (G * L * K) threadgroups x 128 threads
//       * Stage 3 precomp P_e: (G * L * K) threadgroups x 128 threads
//       * Stage 3 precomp P_v0:(G * L) threadgroups x 128 threads
//       * Stage 3 decode loop: B threadgroups x 128 threads (channel-parallel)
//   - All threadgroup memory allocations <= 4 KiB (strictly <= 28 KiB).
//   - Every E_idx / group_nodes / decoding_order index is bounds-checked.

#include <metal_stdlib>

using namespace metal;

constant uint kMpnnC        = 128u;
constant uint kMpnnFF       = 512u;
constant uint kMpnnNumEnc   = 3u;
constant uint kMpnnNumDec   = 3u;
constant uint kMpnnNumRbf   = 16u;
constant uint kMpnnEdgeIn   = 416u;
constant uint kMpnnVocab    = 21u;
constant uint kMpnnSentinel = 21u;
constant uint kMpnnLsRows   = 22u;

constant uint kMpnnFlagSharedGraph   = (1u << 0);
constant uint kMpnnFlagTieGroups     = (1u << 1);
constant uint kMpnnFlagSimultaneous  = (1u << 2);
constant uint kMpnnFlagExternalNoise = (1u << 3);
constant uint kMpnnFlagReturnLogProb = (1u << 5);
constant uint kMpnnFlagReturnProbs   = (1u << 6);
constant uint kMpnnFlagFastBf16      = (1u << 7);
constant uint kMpnnFlagReturnLogits  = (1u << 8);

constant uint kSampleLigand    = 0u;
constant uint kSampleProtein   = 1u;
constant uint kSampleJaxGumbel = 2u;

constant uint kPairU[25] = {
    1u, 0u, 2u, 3u, 4u, 1u, 1u, 1u, 1u, 0u, 0u, 0u, 4u,
    4u, 3u, 0u, 2u, 3u, 4u, 2u, 3u, 4u, 2u, 3u, 2u
};
constant uint kPairV[25] = {
    1u, 0u, 2u, 3u, 4u, 0u, 2u, 3u, 4u, 2u, 3u, 4u, 2u,
    3u, 2u, 1u, 1u, 1u, 1u, 0u, 0u, 0u, 4u, 4u, 3u
};

// ---------------------------------------------------------------------------
// Strict IEEE-FP32 math, BF16 RNE conversion, Philox4x32-10, and reductions
// ---------------------------------------------------------------------------
inline float afm_mpnn_bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

inline ushort afm_mpnn_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return ushort((u >> 16u) | 0x0040u);
    }
    uint lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return ushort(u >> 16u);
}

inline float afm_mpnn_load_act(device const uint* raw_ptr, ulong idx, bool is_bf16) {
    if (is_bf16) {
        device const ushort* p = reinterpret_cast<device const ushort*>(raw_ptr);
        return afm_mpnn_bf16_to_f32(p[idx]);
    }
    device const float* p = reinterpret_cast<device const float*>(raw_ptr);
    return p[idx];
}

inline void afm_mpnn_store_act(device uint* raw_ptr, ulong idx, float val, bool is_bf16) {
    if (is_bf16) {
        device ushort* p = reinterpret_cast<device ushort*>(raw_ptr);
        p[idx] = afm_mpnn_f32_to_bf16(val);
    } else {
        device float* p = reinterpret_cast<device float*>(raw_ptr);
        p[idx] = val;
    }
}

inline float afm_mpnn_round_act(float val, bool is_bf16) {
    return is_bf16 ? afm_mpnn_bf16_to_f32(afm_mpnn_f32_to_bf16(val)) : val;
}

// High-precision erf(x) in strict FP32 (Sun Microsystems / fdlibm / Cephes-style
// Abramowitz-Stegun 7.1.26 with range clamping; max abs err < 1.5e-7).
inline float afm_mpnn_erff(float x) {
    const float sign = (x < 0.0f) ? -1.0f : 1.0f;
    const float ax = fabs(x);
    if (ax >= 4.0f) return sign;
    // Winitzki/A&S refined rational approximation gives < 1.5e-7 on [0, inf).
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float p = (((((1.061405429f * t - 1.453152027f) * t)
                        + 1.421413741f) * t - 0.284496736f) * t
                      + 0.254829592f) * t;
    const float y = 1.0f - p * exp(-(ax * ax));
    return sign * y;
}

inline float afm_mpnn_gelu(float x) {
    // Exact PyTorch F.gelu(x, approximate='none') = 0.5 * x * (1 + erf(x / sqrt(2)))
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + afm_mpnn_erff(x * kInvSqrt2));
}

inline float afm_mpnn_rbf(float dist, uint r) {
    // mu_r = 2.0 + 20.0 * r / 15.0, sigma^-1 = 0.8 (matches mpnn.py:_rbf_f32).
    const float mu = 2.0f + (20.0f / 15.0f) * float(r);
    const float z = (dist - mu) * 0.8f;
    return exp(-(z * z));
}

inline uint4 afm_mpnn_philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint M0 = 0xD2511F53u;
    constexpr uint M1 = 0xCD9E8D57u;
    constexpr uint W0 = 0x9E3779B9u;
    constexpr uint W1 = 0xBB67AE85u;
    for (uint r = 0u; r < 10u; ++r) {
        const uint hi0 = mulhi(M0, ctr.x);
        const uint lo0 = M0 * ctr.x;
        const uint hi1 = mulhi(M1, ctr.z);
        const uint lo1 = M1 * ctr.z;
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

inline void afm_mpnn_philox_noise_row(
    uint b, uint grp, uint seed_lo, uint seed_hi, uint off_lo, uint off_hi,
    threadgroup float* noise_out)
{
    uint out_i = 0u;
    for (uint chunk = 0u; chunk < 6u; ++chunk) {
        const uint4 r = afm_mpnn_philox4x32_10(
            uint4(b, grp, off_lo + chunk, off_hi),
            uint2(seed_lo, seed_hi));
        const uint vals[4] = {r.x, r.y, r.z, r.w};
        for (uint k = 0u; k < 4u; ++k) {
            if (out_i < kMpnnVocab) {
                noise_out[out_i++] = (float(vals[k] >> 8u) + 0.5f) * (1.0f / 16777216.0f);
            }
        }
    }
}

inline float afm_mpnn_tg_sum4(threadgroup float* red, float val, uint tid) {
    const float s = simd_sum(val);
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (lane < 4u) ? red[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) red[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float out = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

inline float afm_mpnn_tg_max4(threadgroup float* red, float val, uint tid) {
    const float s = simd_max(val);
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (lane < 4u) ? red[lane] : -INFINITY;
        const float tot = simd_max(v);
        if (lane == 0u) red[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float out = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

inline ulong afm_mpnn_simd_min_u64(ulong val) {
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        const uint lo = simd_shuffle_xor(uint(val), offset);
        const uint hi = simd_shuffle_xor(uint(val >> 32u), offset);
        const ulong other = (ulong(hi) << 32u) | ulong(lo);
        if (other < val) val = other;
    }
    return val;
}

inline ulong afm_mpnn_tg_min_u64_4(threadgroup ulong* red, ulong val, uint tid) {
    const ulong s = afm_mpnn_simd_min_u64(val);
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const ulong v = (lane < 4u) ? red[lane] : 0xFFFFFFFFFFFFFFFFULL;
        const ulong tot = afm_mpnn_simd_min_u64(v);
        if (lane == 0u) red[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong out = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// Two-pass strict FP32 LayerNorm on length-128 vector in threadgroup memory.
inline float afm_mpnn_ln128(
    threadgroup float* tg_x,
    device const uchar* slab,
    uint64_t gamma_off,
    uint64_t beta_off,
    float eps,
    uint tid,
    threadgroup float* red)
{
    const float v = tg_x[tid];
    const float mean = afm_mpnn_tg_sum4(red, v, tid) * (1.0f / 128.0f);
    const float d = v - mean;
    const float var = afm_mpnn_tg_sum4(red, d * d, tid) * (1.0f / 128.0f);
    const float inv_std = 1.0f / sqrt(var + eps);
    device const float* g = reinterpret_cast<device const float*>(slab + gamma_off);
    device const float* b = reinterpret_cast<device const float*>(slab + beta_off);
    return (d * inv_std) * g[tid] + b[tid];
}

// Slab matrix dot product: computes row `o` of `W @ x`, handling both layouts:
//   - PRECISE_FP32: W stored [in_dim, out_dim] FP32 -> coalesced across `o`
//   - FAST_BF16:    W stored [out_dim, in_dim] BF16 -> row-major
inline float afm_mpnn_matvec(
    device const uchar* slab,
    uint64_t w_off,
    uint o,
    uint in_dim,
    uint out_dim,
    threadgroup const float* x,
    bool is_bf16)
{
    float acc = 0.0f;
    if (is_bf16) {
        device const ushort* w = reinterpret_cast<device const ushort*>(slab + w_off);
        const ulong row = ulong(o) * ulong(in_dim);
        for (uint i = 0u; i < in_dim; ++i) {
            acc = fma(x[i], afm_mpnn_bf16_to_f32(w[row + ulong(i)]), acc);
        }
    } else {
        device const float* w = reinterpret_cast<device const float*>(slab + w_off);
        for (uint i = 0u; i < in_dim; ++i) {
            acc = fma(x[i], w[ulong(i) * ulong(out_dim) + ulong(o)], acc);
        }
    }
    return acc;
}

inline float afm_mpnn_matvec_dev(
    device const uchar* slab,
    uint64_t w_off,
    uint o,
    uint in_dim,
    uint out_dim,
    device const uint* x_raw,
    ulong x_base,
    bool is_bf16)
{
    float acc = 0.0f;
    if (is_bf16) {
        device const ushort* w = reinterpret_cast<device const ushort*>(slab + w_off);
        const ulong row = ulong(o) * ulong(in_dim);
        for (uint i = 0u; i < in_dim; ++i) {
            acc = fma(afm_mpnn_load_act(x_raw, x_base + ulong(i), true),
                      afm_mpnn_bf16_to_f32(w[row + ulong(i)]), acc);
        }
    } else {
        device const float* w = reinterpret_cast<device const float*>(slab + w_off);
        for (uint i = 0u; i < in_dim; ++i) {
            acc = fma(afm_mpnn_load_act(x_raw, x_base + ulong(i), false),
                      w[ulong(i) * ulong(out_dim) + ulong(o)], acc);
        }
    }
    return acc;
}

// ---------------------------------------------------------------------------
// GPU parameter structs (byte-exact with afm_metal_mpnn_sparse.mm)
// ---------------------------------------------------------------------------
struct alignas(16) AfmMpnnEncLayerOffGpu {
    uint64_t w1_self_w;
    uint64_t w1_edge_w;
    uint64_t w1_nbr_w;
    uint64_t b1;
    uint64_t w2_w;
    uint64_t b2;
    uint64_t w3_w;
    uint64_t b3;
    uint64_t norm1_w;
    uint64_t norm1_b;
    uint64_t dense_in_w;
    uint64_t dense_in_b;
    uint64_t dense_out_w;
    uint64_t dense_out_b;
    uint64_t norm2_w;
    uint64_t norm2_b;
    uint64_t w11_self_w;
    uint64_t w11_edge_w;
    uint64_t w11_nbr_w;
    uint64_t b11;
    uint64_t w12_w;
    uint64_t b12;
    uint64_t w13_w;
    uint64_t b13;
    uint64_t norm3_w;
    uint64_t norm3_b;
};

struct alignas(16) AfmMpnnDecLayerOffGpu {
    uint64_t w1_vi_w;
    uint64_t w1_e_w;
    uint64_t w1_vj_w;
    uint64_t b1;
    uint64_t l_s;
    uint64_t w2_w;
    uint64_t b2;
    uint64_t w3_w;
    uint64_t b3;
    uint64_t norm1_w;
    uint64_t norm1_b;
    uint64_t dense_in_w;
    uint64_t dense_in_b;
    uint64_t dense_out_w;
    uint64_t dense_out_b;
    uint64_t norm2_w;
    uint64_t norm2_b;
    uint64_t pad0;
};
static_assert(sizeof(AfmMpnnEncLayerOffGpu) == 208u, "AfmMpnnEncLayerOffGpu must be 208 bytes");
static_assert(sizeof(AfmMpnnDecLayerOffGpu) == 144u, "AfmMpnnDecLayerOffGpu must be 144 bytes");

struct alignas(16) AfmMpnnSlabOffGpu {
    uint64_t pos_lut;
    uint64_t edge_embed_w;
    uint64_t norm_edges_w;
    uint64_t norm_edges_b;
    uint64_t w_e_w;
    uint64_t w_e_b;
    uint64_t w_s;
    uint64_t w_out_w;
    uint64_t w_out_b;
    uint64_t pad0;
    AfmMpnnEncLayerOffGpu enc[3];
    AfmMpnnDecLayerOffGpu dec[3];
};
static_assert(sizeof(AfmMpnnSlabOffGpu) == 1136u, "AfmMpnnSlabOffGpu must be 1136 bytes");

struct alignas(16) AfmMpnnParamsGpu {
    uint32_t B;
    uint32_t G;
    uint32_t L;
    uint32_t K;
    uint32_t flags;
    uint32_t sample_mode;
    uint32_t num_groups;
    uint32_t layer_idx;
    float    scale;
    float    eps;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t off_lo;
    uint32_t off_hi;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(AfmMpnnParamsGpu) == 64u, "AfmMpnnParamsGpu must be 64 bytes");

// ---------------------------------------------------------------------------
// 1. Stage 1a: Deterministic ascending-(dist_bits, j) Ca kNN
//    Grid: (min(G * L, 65535), 1, 1), TG: (128, 1, 1), TG mem: 48 B
// ---------------------------------------------------------------------------
kernel void afm_mpnn_knn_ca_f32(
    device const float* X_backbone [[buffer(0)]],
    device const float* mask       [[buffer(1)]],
    device int*         E_idx      [[buffer(2)]],
    device float*       D_nbr      [[buffer(3)]],
    constant AfmMpnnParamsGpu& p   [[buffer(4)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    threadgroup float red_f[4];
    threadgroup ulong red_u[4];

    const uint total_rows = p.G * p.L;
    for (uint row = tgid; row < total_rows; row += n_groups) {
        const uint g = row / p.L;
        const uint i = row - g * p.L;
        const ulong g_base = ulong(g) * ulong(p.L);
        const float mi = mask[g_base + ulong(i)];
        const ulong e_base = (g_base + ulong(i)) * ulong(p.K);

        if (mi <= 0.0f) {
            for (uint s = tid; s < p.K; s += 128u) {
                E_idx[e_base + ulong(s)] = int(s);
                D_nbr[e_base + ulong(s)] = 0.0f;
            }
            continue;
        }

        const ulong i_ca = (g_base + ulong(i)) * 12ul + 3ul;
        const float ix = X_backbone[i_ca + 0ul];
        const float iy = X_backbone[i_ca + 1ul];
        const float iz = X_backbone[i_ca + 2ul];

        // Pass 1: d_max matching mpnn.py:_deterministic_knn (guarding mj <= 0 against 0 * NaN).
        float local_max = 0.0f;
        for (uint j = tid; j < p.L; j += 128u) {
            const float mj = mask[g_base + ulong(j)];
            if (mj <= 0.0f) continue;
            const ulong j_ca = (g_base + ulong(j)) * 12ul + 3ul;
            const float dx = ix - X_backbone[j_ca + 0ul];
            const float dy = iy - X_backbone[j_ca + 1ul];
            const float dz = iz - X_backbone[j_ca + 2ul];
            const float d2 = dx * dx + dy * dy + dz * dz;
            const float m2 = mi * mj;
            const float d_raw = m2 * sqrt(d2 + 1e-6f);
            if (d_raw > local_max) local_max = d_raw;
        }
        const float d_max = afm_mpnn_tg_max4(red_f, local_max, tid);

        // Pass 2: K exact ascending-(d_adj_bits, j) rounds (100% deterministic).
        bool have_prev = false;
        ulong prev_key = 0ULL;
        for (uint s = 0u; s < p.K; ++s) {
            ulong best = 0xFFFFFFFFFFFFFFFFULL;
            for (uint j = tid; j < p.L; j += 128u) {
                const float mj = mask[g_base + ulong(j)];
                float d_adj = d_max;
                if (mj > 0.0f) {
                    const ulong j_ca = (g_base + ulong(j)) * 12ul + 3ul;
                    const float dx = ix - X_backbone[j_ca + 0ul];
                    const float dy = iy - X_backbone[j_ca + 1ul];
                    const float dz = iz - X_backbone[j_ca + 2ul];
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    const float m2 = mi * mj;
                    const float d_raw = m2 * sqrt(d2 + 1e-6f);
                    d_adj = d_raw + (1.0f - m2) * d_max;
                }
                if (d_adj == 0.0f) d_adj = 0.0f;
                const ulong key = (ulong(as_type<uint>(d_adj)) << 32u) | ulong(j);
                if ((!have_prev || key > prev_key) && key < best) {
                    best = key;
                }
            }
            const ulong win = afm_mpnn_tg_min_u64_4(red_u, best, tid);
            if (tid == 0u) {
                const uint j_win = (win == 0xFFFFFFFFFFFFFFFFULL) ? 0u : uint(win & 0xFFFFFFFFULL);
                const float d_win = (win == 0xFFFFFFFFFFFFFFFFULL) ? 0.0f : as_type<float>(uint(win >> 32u));
                E_idx[e_base + ulong(s)] = int(j_win);
                D_nbr[e_base + ulong(s)] = d_win;
            }
            prev_key = win;
            have_prev = true;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Stage 1b: Virtual Cb + 25-pair RBF + pos_lut + edge_embed + norm + W_e
//    Grid: (min(G * L * K, 65535), 1, 1), TG: (128, 1, 1), TG mem: 2,192 B
// ---------------------------------------------------------------------------
inline float3 afm_mpnn_atom(device const float* X, ulong res_idx, uint atom_id) {
    if (atom_id < 4u) {
        const ulong b = res_idx * 12ul + ulong(atom_id) * 3ul;
        return float3(X[b + 0ul], X[b + 1ul], X[b + 2ul]);
    }
    const ulong base = res_idx * 12ul;
    const float3 n_a  = float3(X[base + 0ul], X[base + 1ul], X[base + 2ul]);
    const float3 ca   = float3(X[base + 3ul], X[base + 4ul], X[base + 5ul]);
    const float3 c_a  = float3(X[base + 6ul], X[base + 7ul], X[base + 8ul]);
    const float3 bvec = ca - n_a;
    const float3 cvec = c_a - ca;
    const float3 avec = cross(bvec, cvec);
    return (-0.58273431f) * avec + 0.56802827f * bvec - 0.54067466f * cvec + ca;
}

kernel void afm_mpnn_edge_features(
    device const uchar* slab         [[buffer(0)]],
    device const float* X_backbone   [[buffer(1)]],
    device const int*   residue_idx  [[buffer(2)]],
    device const int*   chain_labels [[buffer(3)]],
    device const int*   E_idx        [[buffer(4)]],
    device uint*        h_V_out      [[buffer(5)]],
    device uint*        h_E_out      [[buffer(6)]],
    constant AfmMpnnSlabOffGpu& so   [[buffer(7)]],
    constant AfmMpnnParamsGpu&  p    [[buffer(8)]],
    device const float* mask         [[buffer(9)]],
    device const float* D_nbr        [[buffer(10)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    threadgroup float e_raw[kMpnnEdgeIn];
    threadgroup float e_norm[kMpnnC];
    threadgroup float red[4];

    const bool is_bf16 = (p.flags & kMpnnFlagFastBf16) != 0u;
    const ulong LK = ulong(p.L) * ulong(p.K);
    const ulong total_edges = ulong(p.G) * LK;

    for (ulong e_lin = ulong(tgid); e_lin < total_edges; e_lin += ulong(n_groups)) {
        const uint g = uint(e_lin / LK);
        const ulong rem = e_lin - ulong(g) * LK;
        const uint i = uint(rem / ulong(p.K));
        const uint k = uint(rem - ulong(i) * ulong(p.K));
        const ulong gi = ulong(g) * ulong(p.L) + ulong(i);

        int j_raw = E_idx[e_lin];
        const uint j = (j_raw >= 0 && uint(j_raw) < p.L) ? uint(j_raw) : 0u;
        const ulong gj = ulong(g) * ulong(p.L) + ulong(j);

        // Positional encoding LUT [66, 16] at e_raw[0..15]
        if (tid < kMpnnNumRbf) {
            const int ri = residue_idx[gi];
            const int rj = residue_idx[gj];
            const bool same_chain = (chain_labels[gi] == chain_labels[gj]);
            int diff = ri - rj + 32;
            diff = clamp(diff, 0, 64);
            const uint pbin = same_chain ? uint(diff) : 65u;
            device const float* pos_lut = reinterpret_cast<device const float*>(slab + so.pos_lut);
            e_raw[tid] = pos_lut[ulong(pbin) * 16ul + ulong(tid)];
        }

        // 25 atom pairs x 16 RBF bins = 400 floats at e_raw[16..415]
        // Pair 0 uses adjusted Ca-Ca distance D_nbr (matching mpnn.py:_deterministic_knn).
        // Masked pairs emit 0.0f for pairs 1..24 without reading X_backbone (zero 0 * NaN).
        const bool pair_valid = (mask[gi] > 0.0f) && (mask[gj] > 0.0f);
        for (uint idx = tid; idx < 400u; idx += 128u) {
            const uint pair_id = idx >> 4u;
            const uint r = idx & 15u;
            if (pair_id == 0u) {
                e_raw[16u + idx] = afm_mpnn_rbf(D_nbr[e_lin], r);
            } else if (!pair_valid) {
                e_raw[16u + idx] = 0.0f;
            } else {
                const float3 src = afm_mpnn_atom(X_backbone, gi, kPairU[pair_id]);
                const float3 dst = afm_mpnn_atom(X_backbone, gj, kPairV[pair_id]);
                const float3 dv = src - dst;
                const float d2 = dv.x * dv.x + dv.y * dv.y + dv.z * dv.z;
                const float dist = sqrt(d2 + 1e-6f);
                e_raw[16u + idx] = afm_mpnn_rbf(dist, r);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // edge_embedding: [416] -> [128] (no bias)
        e_norm[tid] = afm_mpnn_matvec(slab, so.edge_embed_w, tid, kMpnnEdgeIn, kMpnnC, e_raw, is_bf16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // norm_edges (two-pass FP32 LN)
        const float xn = afm_mpnn_ln128(e_norm, slab, so.norm_edges_w, so.norm_edges_b, p.eps, tid, red);
        e_norm[tid] = xn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // W_e: [128] -> [128] (with bias)
        device const float* b_e = reinterpret_cast<device const float*>(slab + so.w_e_b);
        float he = afm_mpnn_matvec(slab, so.w_e_w, tid, kMpnnC, kMpnnC, e_norm, is_bf16) + b_e[tid];
        he = afm_mpnn_round_act(he, is_bf16);
        afm_mpnn_store_act(h_E_out, e_lin * ulong(kMpnnC) + ulong(tid), he, is_bf16);

        if (k == 0u) {
            afm_mpnn_store_act(h_V_out, gi * ulong(kMpnnC) + ulong(tid), 0.0f, is_bf16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 3. Stage 2a: Precompute node projections p_self = W_self(h_V), p_nbr = W_nbr(h_V)
//    Grid: (min(G * L, 65535), 1, 1), TG: (128, 1, 1), TG mem: 512 B
// ---------------------------------------------------------------------------
kernel void afm_mpnn_enc_proj_nodes(
    device const uchar* slab     [[buffer(0)]],
    device const uint*  h_V      [[buffer(1)]],
    device float*       p_self   [[buffer(2)]],
    device float*       p_nbr    [[buffer(3)]],
    constant AfmMpnnSlabOffGpu& so [[buffer(4)]],
    constant AfmMpnnParamsGpu&  p  [[buffer(5)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    threadgroup float tg_h[kMpnnC];
    const bool is_bf16 = (p.flags & kMpnnFlagFastBf16) != 0u;
    const bool is_edge_upd = (p.layer_idx >= 16u);
    const uint l = p.layer_idx & 15u;
    const uint64_t ws_off = is_edge_upd ? so.enc[l].w11_self_w : so.enc[l].w1_self_w;
    const uint64_t wn_off = is_edge_upd ? so.enc[l].w11_nbr_w  : so.enc[l].w1_nbr_w;
    const uint total_rows = p.G * p.L;

    for (uint row = tgid; row < total_rows; row += n_groups) {
        const ulong base = ulong(row) * ulong(kMpnnC);
        tg_h[tid] = afm_mpnn_load_act(h_V, base + ulong(tid), is_bf16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p_self[base + ulong(tid)] = afm_mpnn_matvec(slab, ws_off, tid, kMpnnC, kMpnnC, tg_h, is_bf16);
        p_nbr[base + ulong(tid)]  = afm_mpnn_matvec(slab, wn_off, tid, kMpnnC, kMpnnC, tg_h, is_bf16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 4. Stage 2b: Encoder node message-passing + LN1 + FFN(128->512->128) + LN2
//    Grid: (min(G * L, 65535), 1, 1), TG: (128, 1, 1), TG mem: 3,088 B
// ---------------------------------------------------------------------------
kernel void afm_mpnn_enc_node_update(
    device const uchar* slab     [[buffer(0)]],
    device uint*        h_V      [[buffer(1)]],
    device const uint*  h_E      [[buffer(2)]],
    device const int*   E_idx    [[buffer(3)]],
    device const float* mask     [[buffer(4)]],
    device const float* p_self   [[buffer(5)]],
    device const float* p_nbr    [[buffer(6)]],
    constant AfmMpnnSlabOffGpu& so [[buffer(7)]],
    constant AfmMpnnParamsGpu&  p  [[buffer(8)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    threadgroup float tg_a[kMpnnC];
    threadgroup float tg_b[kMpnnC];
    threadgroup float tg_ff[kMpnnFF];
    threadgroup float red[4];

    const bool is_bf16 = (p.flags & kMpnnFlagFastBf16) != 0u;
    const uint l = p.layer_idx;
    const AfmMpnnEncLayerOffGpu eo = so.enc[l];
    device const float* b1    = reinterpret_cast<device const float*>(slab + eo.b1);
    device const float* b2    = reinterpret_cast<device const float*>(slab + eo.b2);
    device const float* b3    = reinterpret_cast<device const float*>(slab + eo.b3);
    device const float* din_b = reinterpret_cast<device const float*>(slab + eo.dense_in_b);
    device const float* dou_b = reinterpret_cast<device const float*>(slab + eo.dense_out_b);

    const uint total_rows = p.G * p.L;
    for (uint row = tgid; row < total_rows; row += n_groups) {
        const uint g = row / p.L;
        const ulong g_base = ulong(g) * ulong(p.L);
        const ulong v_base = ulong(row) * ulong(kMpnnC);
        const ulong e_row = ulong(row) * ulong(p.K);
        const float mi = mask[row];
        const float ps = p_self[v_base + ulong(tid)];
        const float b1_v = b1[tid];
        const float b2_v = b2[tid];
        const float b3_v = b3[tid];

        float msg_sum = 0.0f;
        for (uint k = 0u; k < p.K; ++k) {
            const int j_raw = E_idx[e_row + ulong(k)];
            if (j_raw < 0 || uint(j_raw) >= p.L) continue;
            const uint j = uint(j_raw);
            const float mj = mask[g_base + ulong(j)];
            if (mi <= 0.0f || mj <= 0.0f) continue;
            const float m_ij = mi * mj;
            const ulong e_base = (e_row + ulong(k)) * ulong(kMpnnC);

            tg_a[tid] = afm_mpnn_load_act(h_E, e_base + ulong(tid), is_bf16);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float z1 = afm_mpnn_matvec(slab, eo.w1_edge_w, tid, kMpnnC, kMpnnC, tg_a, is_bf16)
                     + b1_v + ps + p_nbr[(g_base + ulong(j)) * ulong(kMpnnC) + ulong(tid)];
            z1 = afm_mpnn_round_act(afm_mpnn_gelu(z1), is_bf16);
            tg_b[tid] = z1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float z2 = afm_mpnn_matvec(slab, eo.w2_w, tid, kMpnnC, kMpnnC, tg_b, is_bf16) + b2_v;
            z2 = afm_mpnn_round_act(afm_mpnn_gelu(z2), is_bf16);
            tg_a[tid] = z2;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float m_val = afm_mpnn_matvec(slab, eo.w3_w, tid, kMpnnC, kMpnnC, tg_a, is_bf16) + b3_v;
            msg_sum += m_ij * m_val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float h0 = afm_mpnn_load_act(h_V, v_base + ulong(tid), is_bf16);
        tg_a[tid] = h0 + msg_sum / p.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float h1 = afm_mpnn_ln128(tg_a, slab, eo.norm1_w, eo.norm1_b, p.eps, tid, red);
        tg_a[tid] = h1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Position-wise FFN: 128 -> 512 (GELU) -> 128
        for (uint q = 0u; q < 4u; ++q) {
            const uint h_idx = tid + q * 128u;
            const float fv = afm_mpnn_matvec(slab, eo.dense_in_w, h_idx, kMpnnC, kMpnnFF, tg_a, is_bf16)
                           + din_b[h_idx];
            tg_ff[h_idx] = afm_mpnn_gelu(fv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float ff_out = afm_mpnn_matvec(slab, eo.dense_out_w, tid, kMpnnFF, kMpnnC, tg_ff, is_bf16)
                           + dou_b[tid];
        tg_b[tid] = h1 + ff_out;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float h2 = (mi <= 0.0f)
            ? 0.0f
            : (mi * afm_mpnn_ln128(tg_b, slab, eo.norm2_w, eo.norm2_b, p.eps, tid, red));
        h2 = afm_mpnn_round_act(h2, is_bf16);
        afm_mpnn_store_act(h_V, v_base + ulong(tid), h2, is_bf16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 5. Stage 2c: Encoder edge update (W11/W12/W13 + residual + LN3)
//    Grid: (min(G * L * K, 65535), 1, 1), TG: (128, 1, 1), TG mem: 1,040 B
// ---------------------------------------------------------------------------
kernel void afm_mpnn_enc_edge_update(
    device const uchar* slab     [[buffer(0)]],
    device uint*        h_E      [[buffer(1)]],
    device const int*   E_idx    [[buffer(2)]],
    device const float* p11_self [[buffer(3)]],
    device const float* p11_nbr  [[buffer(4)]],
    constant AfmMpnnSlabOffGpu& so [[buffer(5)]],
    constant AfmMpnnParamsGpu&  p  [[buffer(6)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    threadgroup float tg_a[kMpnnC];
    threadgroup float tg_b[kMpnnC];
    threadgroup float red[4];

    const bool is_bf16 = (p.flags & kMpnnFlagFastBf16) != 0u;
    const uint l = p.layer_idx;
    const AfmMpnnEncLayerOffGpu eo = so.enc[l];
    device const float* b11 = reinterpret_cast<device const float*>(slab + eo.b11);
    device const float* b12 = reinterpret_cast<device const float*>(slab + eo.b12);
    device const float* b13 = reinterpret_cast<device const float*>(slab + eo.b13);

    const ulong LK = ulong(p.L) * ulong(p.K);
    const ulong total_edges = ulong(p.G) * LK;

    for (ulong e_lin = ulong(tgid); e_lin < total_edges; e_lin += ulong(n_groups)) {
        const uint g = uint(e_lin / LK);
        const ulong rem = e_lin - ulong(g) * LK;
        const uint i = uint(rem / ulong(p.K));
        const ulong g_base = ulong(g) * ulong(p.L);
        const ulong e_base = e_lin * ulong(kMpnnC);

        const int j_raw = E_idx[e_lin];
        const bool j_ok = (j_raw >= 0 && uint(j_raw) < p.L);
        const float he0 = afm_mpnn_load_act(h_E, e_base + ulong(tid), is_bf16);
        tg_a[tid] = he0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float ps = p11_self[(g_base + ulong(i)) * ulong(kMpnnC) + ulong(tid)];
        const float pn = j_ok ? p11_nbr[(g_base + ulong(j_raw)) * ulong(kMpnnC) + ulong(tid)] : 0.0f;
        float ze1 = afm_mpnn_matvec(slab, eo.w11_edge_w, tid, kMpnnC, kMpnnC, tg_a, is_bf16)
                  + b11[tid] + ps + pn;
        ze1 = afm_mpnn_round_act(afm_mpnn_gelu(ze1), is_bf16);
        tg_b[tid] = ze1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ze2 = afm_mpnn_matvec(slab, eo.w12_w, tid, kMpnnC, kMpnnC, tg_b, is_bf16) + b12[tid];
        ze2 = afm_mpnn_round_act(afm_mpnn_gelu(ze2), is_bf16);
        tg_a[tid] = ze2;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float upd = afm_mpnn_matvec(slab, eo.w13_w, tid, kMpnnC, kMpnnC, tg_a, is_bf16) + b13[tid];
        tg_b[tid] = he0 + upd;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float he1 = afm_mpnn_ln128(tg_b, slab, eo.norm3_w, eo.norm3_b, p.eps, tid, red);
        he1 = afm_mpnn_round_act(he1, is_bf16);
        afm_mpnn_store_act(h_E, e_base + ulong(tid), he1, is_bf16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 6. Stage 3a: Precompute P_e[3, G, L, K, 128] = W1_e(h_E_enc) + b1
//    Grid: (min(G * L * K, 65535), 1, 1), TG: (128, 1, 1), TG mem: 512 B
// ---------------------------------------------------------------------------
kernel void afm_mpnn_dec_precomp_pe(
    device const uchar* slab   [[buffer(0)]],
    device const uint*  h_E    [[buffer(1)]],
    device float*       P_e    [[buffer(2)]],
    constant AfmMpnnSlabOffGpu& so [[buffer(3)]],
    constant AfmMpnnParamsGpu&  p  [[buffer(4)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    threadgroup float tg_e[kMpnnC];
    const bool is_bf16 = (p.flags & kMpnnFlagFastBf16) != 0u;
    const ulong total_edges = ulong(p.G) * ulong(p.L) * ulong(p.K);
    const ulong layer_stride = total_edges * ulong(kMpnnC);

    for (ulong e_lin = ulong(tgid); e_lin < total_edges; e_lin += ulong(n_groups)) {
        const ulong e_base = e_lin * ulong(kMpnnC);
        tg_e[tid] = afm_mpnn_load_act(h_E, e_base + ulong(tid), is_bf16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint l = 0u; l < kMpnnNumDec; ++l) {
            device const float* b1 = reinterpret_cast<device const float*>(slab + so.dec[l].b1);
            const float v = afm_mpnn_matvec(slab, so.dec[l].w1_e_w, tid, kMpnnC, kMpnnC, tg_e, is_bf16)
                          + b1[tid];
            P_e[ulong(l) * layer_stride + e_base + ulong(tid)] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 7. Stage 3b: Precompute P_v0[3, G, L, 128] = W1_vj(h_V_enc)
//    Grid: (min(G * L, 65535), 1, 1), TG: (128, 1, 1), TG mem: 512 B
// ---------------------------------------------------------------------------
kernel void afm_mpnn_dec_precomp_pv0(
    device const uchar* slab   [[buffer(0)]],
    device const uint*  h_V    [[buffer(1)]],
    device float*       P_v0   [[buffer(2)]],
    constant AfmMpnnSlabOffGpu& so [[buffer(3)]],
    constant AfmMpnnParamsGpu&  p  [[buffer(4)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    threadgroup float tg_v[kMpnnC];
    const bool is_bf16 = (p.flags & kMpnnFlagFastBf16) != 0u;
    const ulong total_nodes = ulong(p.G) * ulong(p.L);
    const ulong layer_stride = total_nodes * ulong(kMpnnC);

    for (ulong n_lin = ulong(tgid); n_lin < total_nodes; n_lin += ulong(n_groups)) {
        const ulong n_base = n_lin * ulong(kMpnnC);
        tg_v[tid] = afm_mpnn_load_act(h_V, n_base + ulong(tid), is_bf16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint l = 0u; l < kMpnnNumDec; ++l) {
            const float v = afm_mpnn_matvec(slab, so.dec[l].w1_vj_w, tid, kMpnnC, kMpnnC, tg_v, is_bf16);
            P_v0[ulong(l) * layer_stride + n_base + ulong(tid)] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 8. Stage 3c: 96x W1-factorized 3-layer autoregressive decoder + sampler
//    Grid: (B, 1, 1), TG: (128, 1, 1), TG mem: 3,520 B
// ---------------------------------------------------------------------------
kernel void afm_mpnn_dec_autoregressive(
    device const uchar* slab           [[buffer(0)]],
    device const uint*  h_V_enc        [[buffer(1)]],
    device const int*   E_idx          [[buffer(2)]],
    device const float* mask           [[buffer(3)]],
    device const float* chain_mask     [[buffer(4)]],
    device const int*   S_in           [[buffer(5)]],
    device const int*   decoding_order [[buffer(6)]],
    device const float* bias           [[buffer(7)]],
    device const float* temperature    [[buffer(8)]],
    device const uchar* omit_aa_mask   [[buffer(9)]],
    device const int*   group_offsets  [[buffer(10)]],
    device const int*   group_nodes    [[buffer(11)]],
    device const float* group_weights  [[buffer(12)]],
    device const float* u_or_gumbel    [[buffer(13)]],
    device const float* P_e            [[buffer(14)]],
    device const float* P_v0           [[buffer(15)]],
    device float*       p_v            [[buffer(16)]],
    device uint*        rank_ws        [[buffer(17)]],
    device int*         s_cur_ws       [[buffer(18)]],
    device int*         S_out          [[buffer(19)]],
    device float*       logits_out     [[buffer(20)]],
    device float*       probs_out      [[buffer(21)]],
    device float*       log_probs_out  [[buffer(22)]],
    constant AfmMpnnSlabOffGpu& so     [[buffer(23)]],
    constant AfmMpnnParamsGpu&  p      [[buffer(24)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    const uint b = tgid;
    if (b >= p.B) return;

    threadgroup float tg_a[kMpnnC];
    threadgroup float tg_b[kMpnnC];
    threadgroup float tg_ff[kMpnnFF];
    threadgroup float red[4];
    threadgroup float tg_logits[24];
    threadgroup float tg_glogits[24];
    threadgroup float tg_noise[24];
    threadgroup float tg_probs[24];
    threadgroup int   tg_draw;

    const bool is_bf16       = (p.flags & kMpnnFlagFastBf16) != 0u;
    const bool shared_graph  = (p.flags & kMpnnFlagSharedGraph) != 0u;
    const bool tie_groups    = (p.flags & kMpnnFlagTieGroups) != 0u;
    const bool simultaneous  = (p.flags & kMpnnFlagSimultaneous) != 0u;
    const bool ext_noise     = (p.flags & kMpnnFlagExternalNoise) != 0u;
    const bool ret_lp        = (p.flags & kMpnnFlagReturnLogProb) != 0u;
    const bool ret_probs     = (p.flags & kMpnnFlagReturnProbs) != 0u;
    const bool ret_logits    = (p.flags & kMpnnFlagReturnLogits) != 0u;
    const bool has_bias      = (p.flags & (1u << 16)) != 0u;
    const bool has_temp      = (p.flags & (1u << 17)) != 0u;
    const bool has_omit      = (p.flags & (1u << 18)) != 0u;
    const bool has_gweights  = (p.flags & (1u << 19)) != 0u;

    const uint g = shared_graph ? 0u : b;
    const ulong L = ulong(p.L);
    const ulong K = ulong(p.K);
    const ulong g_node_base = ulong(g) * L;
    const ulong b_node_base = ulong(b) * L;
    const ulong pe_layer_stride = ulong(p.G) * L * K * ulong(kMpnnC);
    const ulong pv0_layer_stride = ulong(p.G) * L * ulong(kMpnnC);
    const ulong pv_layer_stride = ulong(p.B) * L * ulong(kMpnnC);

    device uint* rank = rank_ws + b_node_base;
    device int*  s_cur = s_cur_ws + b_node_base;

    // Initialize rank, s_cur sentinel (21), and p_v zeros (prevents stale scratch).
    for (uint i = tid; i < p.L; i += 128u) {
        rank[i] = 0u;
        s_cur[i] = int(kMpnnSentinel);
        S_out[b_node_base + ulong(i)] = int(kMpnnSentinel);
    }
    for (uint i = 0u; i < p.L; ++i) {
        p_v[(b_node_base + ulong(i)) * ulong(kMpnnC) + ulong(tid)] = 0.0f;
        p_v[pv_layer_stride + (b_node_base + ulong(i)) * ulong(kMpnnC) + ulong(tid)] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint n_grp = tie_groups ? p.num_groups : p.L;
    if (tid == 0u) {
        if (tie_groups) {
            for (uint grp = 0u; grp < n_grp; ++grp) {
                const int ps_raw = group_offsets[grp];
                const int pe_raw = group_offsets[grp + 1u];
                const uint ps = (ps_raw < 0) ? 0u : min(uint(ps_raw), p.L);
                const uint pe = (pe_raw < 0) ? 0u : min(uint(pe_raw), p.L);
                for (uint pos = ps; pos < pe; ++pos) {
                    const int node = group_nodes[pos];
                    if (node >= 0 && uint(node) < p.L) {
                        rank[uint(node)] = simultaneous ? grp : pos;
                    }
                }
            }
        } else {
            for (uint pos = 0u; pos < p.L; ++pos) {
                const int node = decoding_order[b_node_base + ulong(pos)];
                if (node >= 0 && uint(node) < p.L) {
                    rank[uint(node)] = pos;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    device const float* w_out_b = reinterpret_cast<device const float*>(slab + so.w_out_b);

    for (uint grp = 0u; grp < n_grp; ++grp) {
        uint p_start = grp;
        uint p_end   = grp + 1u;
        uint t_first = 0u;
        uint t_last  = 0u;
        if (tie_groups) {
            const int ps_raw = group_offsets[grp];
            const int pe_raw = group_offsets[grp + 1u];
            p_start = (ps_raw < 0) ? 0u : min(uint(ps_raw), p.L);
            p_end   = (pe_raw < 0) ? 0u : min(uint(pe_raw), p.L);
            if (p_start >= p_end) continue;
            const int tf = group_nodes[p_start];
            const int tl = group_nodes[p_end - 1u];
            t_first = (tf >= 0 && uint(tf) < p.L) ? uint(tf) : 0u;
            t_last  = (tl >= 0 && uint(tl) < p.L) ? uint(tl) : 0u;
        } else {
            const int tf = decoding_order[b_node_base + ulong(grp)];
            t_first = (tf >= 0 && uint(tf) < p.L) ? uint(tf) : 0u;
            t_last  = t_first;
        }

        if (tid < kMpnnVocab) tg_glogits[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pos = p_start; pos < p_end; ++pos) {
            const int t_raw = tie_groups ? group_nodes[pos] : decoding_order[b_node_base + ulong(pos)];
            if (t_raw < 0 || uint(t_raw) >= p.L) continue;
            const uint t = uint(t_raw);
            const float w_t = (tie_groups && has_gweights) ? group_weights[pos] : 1.0f;
            const float m_t = mask[g_node_base + ulong(t)];
            const float cm_t = m_t * chain_mask[b_node_base + ulong(t)];
            const uint rank_t = rank[t];

            float h_cur = 0.0f;
            if (m_t == 0.0f) {
                p_v[(b_node_base + ulong(t)) * ulong(kMpnnC) + ulong(tid)] = 0.0f;
                p_v[pv_layer_stride + (b_node_base + ulong(t)) * ulong(kMpnnC) + ulong(tid)] = 0.0f;
                h_cur = 0.0f;
            } else {
                const ulong gt = g_node_base + ulong(t);
                const ulong e_row = gt * K;
                h_cur = afm_mpnn_load_act(h_V_enc, gt * ulong(kMpnnC) + ulong(tid), is_bf16);

                for (uint l = 0u; l < kMpnnNumDec; ++l) {
                    const AfmMpnnDecLayerOffGpu doff = so.dec[l];
                    device const float* b2    = reinterpret_cast<device const float*>(slab + doff.b2);
                    device const float* b3    = reinterpret_cast<device const float*>(slab + doff.b3);
                    device const float* din_b = reinterpret_cast<device const float*>(slab + doff.dense_in_b);
                    device const float* dou_b = reinterpret_cast<device const float*>(slab + doff.dense_out_b);
                    const float b2_v = b2[tid];
                    const float b3_v = b3[tid];

                    tg_a[tid] = h_cur;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const float p_vi = afm_mpnn_matvec(slab, doff.w1_vi_w, tid, kMpnnC, kMpnnC, tg_a, is_bf16);

                    float msg_sum = 0.0f;
                    const ulong pe_l_base = ulong(l) * pe_layer_stride;
                    const ulong pv0_l_base = ulong(l) * pv0_layer_stride;

                    for (uint km = 0u; km < p.K; ++km) {
                        const int j_raw = E_idx[e_row + ulong(km)];
                        if (j_raw < 0 || uint(j_raw) >= p.L) continue;
                        const uint j = uint(j_raw);
                        const float bw = (rank[j] < rank_t) ? 1.0f : 0.0f;
                        const int aa_raw = s_cur[j];
                        const uint aa = (aa_raw >= 0 && uint(aa_raw) <= kMpnnSentinel)
                                            ? uint(aa_raw)
                                            : kMpnnSentinel;

                        // L_s[22, 128] is ALWAYS row-major in slab dtype.
                        float ls_val = 0.0f;
                        if (is_bf16) {
                            device const ushort* ls_p = reinterpret_cast<device const ushort*>(slab + doff.l_s);
                            ls_val = afm_mpnn_bf16_to_f32(ls_p[ulong(aa) * ulong(kMpnnC) + ulong(tid)]);
                        } else {
                            device const float* ls_p = reinterpret_cast<device const float*>(slab + doff.l_s);
                            ls_val = ls_p[ulong(aa) * ulong(kMpnnC) + ulong(tid)];
                        }

                        const float pe_v = P_e[pe_l_base + (e_row + ulong(km)) * ulong(kMpnnC) + ulong(tid)];
                        const ulong gj_c = (g_node_base + ulong(j)) * ulong(kMpnnC) + ulong(tid);
                        const float pv0_v = P_v0[pv0_l_base + gj_c];
                        const float pv_prev = (l == 0u)
                            ? P_v0[gj_c]
                            : p_v[ulong(l - 1u) * pv_layer_stride + (b_node_base + ulong(j)) * ulong(kMpnnC) + ulong(tid)];

                        float z1 = pe_v + p_vi + bw * (ls_val + pv_prev) + (1.0f - bw) * pv0_v;
                        z1 = afm_mpnn_round_act(afm_mpnn_gelu(z1), is_bf16);
                        tg_b[tid] = z1;
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        float z2 = afm_mpnn_matvec(slab, doff.w2_w, tid, kMpnnC, kMpnnC, tg_b, is_bf16) + b2_v;
                        z2 = afm_mpnn_round_act(afm_mpnn_gelu(z2), is_bf16);
                        tg_a[tid] = z2;
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        msg_sum += afm_mpnn_matvec(slab, doff.w3_w, tid, kMpnnC, kMpnnC, tg_a, is_bf16) + b3_v;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    tg_a[tid] = h_cur + msg_sum / p.scale;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const float h1 = afm_mpnn_ln128(tg_a, slab, doff.norm1_w, doff.norm1_b, p.eps, tid, red);
                    tg_a[tid] = h1;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint q = 0u; q < 4u; ++q) {
                        const uint h_idx = tid + q * 128u;
                        const float fv = afm_mpnn_matvec(slab, doff.dense_in_w, h_idx, kMpnnC, kMpnnFF, tg_a, is_bf16)
                                       + din_b[h_idx];
                        tg_ff[h_idx] = afm_mpnn_gelu(fv);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const float ff_out = afm_mpnn_matvec(slab, doff.dense_out_w, tid, kMpnnFF, kMpnnC, tg_ff, is_bf16)
                                       + dou_b[tid];
                    tg_b[tid] = h1 + ff_out;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    h_cur = m_t * afm_mpnn_ln128(tg_b, slab, doff.norm2_w, doff.norm2_b, p.eps, tid, red);

                    if (l + 1u < kMpnnNumDec) {
                        tg_a[tid] = h_cur;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const float pv_new = afm_mpnn_matvec(
                            slab, so.dec[l + 1u].w1_vj_w, tid, kMpnnC, kMpnnC, tg_a, is_bf16);
                        p_v[ulong(l) * pv_layer_stride + (b_node_base + ulong(t)) * ulong(kMpnnC) + ulong(tid)] = pv_new;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }

            // Output logits: [128] -> [21] (strict FP32)
            tg_a[tid] = h_cur;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < kMpnnVocab) {
                const float lg = afm_mpnn_matvec(slab, so.w_out_w, tid, kMpnnC, kMpnnVocab, tg_a, is_bf16)
                               + w_out_b[tid];
                tg_logits[tid] = lg;
                if (ret_logits) {
                    logits_out[(b_node_base + ulong(t)) * ulong(kMpnnVocab) + ulong(tid)] = lg;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Optional log_probs (strict FP32 log_softmax * cm_t)
            if (ret_lp && tid < 32u) {
                const float v = (tid < kMpnnVocab) ? tg_logits[tid] : -INFINITY;
                const float m = simd_max(v);
                const float ex = (tid < kMpnnVocab) ? exp(v - m) : 0.0f;
                const float lse = m + log(simd_sum(ex));
                if (tid < kMpnnVocab) {
                    log_probs_out[(b_node_base + ulong(t)) * ulong(kMpnnVocab) + ulong(tid)] =
                        cm_t * (v - lse);
                }
            }

            // Accumulate group logits per sample_mode (matching mpnn.py:871-883)
            if (tid < kMpnnVocab) {
                const float lg = tg_logits[tid];
                if (p.sample_mode == kSampleLigand) {
                    tg_glogits[tid] += w_t * lg;
                } else if (p.sample_mode == kSampleProtein) {
                    const float temp_t = has_temp ? temperature[b_node_base + ulong(t)] : 1.0f;
                    tg_glogits[tid] += w_t * (lg / temp_t);
                } else {
                    const float bt = has_bias
                        ? bias[(b_node_base + ulong(t)) * ulong(kMpnnVocab) + ulong(tid)]
                        : 0.0f;
                    tg_glogits[tid] += w_t * (lg + bt);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } // end group member loop

        // Sampling step (thread 0 for exact sequential determinism matching mpnn.py:884-947)
        if (tid == 0u) {
            const float temp_first = has_temp ? temperature[b_node_base + ulong(t_first)] : 1.0f;
            const float temp_last  = has_temp ? temperature[b_node_base + ulong(t_last)]  : 1.0f;
            const ulong b_first_v  = (b_node_base + ulong(t_first)) * ulong(kMpnnVocab);
            const ulong b_last_v   = (b_node_base + ulong(t_last))  * ulong(kMpnnVocab);

            if (ext_noise) {
                for (uint c = 0u; c < kMpnnVocab; ++c) {
                    tg_noise[c] = u_or_gumbel[b_first_v + ulong(c)];
                }
            } else {
                afm_mpnn_philox_noise_row(b, grp, p.seed_lo, p.seed_hi, p.off_lo, p.off_hi, tg_noise);
            }

            int s_draw = 0;
            if (p.sample_mode == kSampleLigand) {
                float adj[21];
                float m = -INFINITY;
                for (uint c = 0u; c < kMpnnVocab; ++c) {
                    const float bl = has_bias ? bias[b_last_v + ulong(c)] : 0.0f;
                    adj[c] = (tg_glogits[c] + bl) / temp_first;
                    if (adj[c] > m) m = adj[c];
                }
                float denom = 0.0f;
                for (uint c = 0u; c < kMpnnVocab; ++c) {
                    adj[c] = exp(adj[c] - m);
                    denom += adj[c];
                }
                float sum20 = 0.0f;
                for (uint c = 0u; c < 20u; ++c) {
                    const float pc = adj[c] / denom;
                    tg_probs[c] = pc;
                    sum20 += pc;
                }
                tg_probs[20] = 0.0f;
                if (sum20 > 0.0f) {
                    for (uint c = 0u; c < 20u; ++c) tg_probs[c] /= sum20;
                } else {
                    for (uint c = 0u; c < 20u; ++c) tg_probs[c] = 0.0f;
                }
                float best_sc = -1.0f;
                for (uint c = 0u; c < 20u; ++c) {
                    const float pc = tg_probs[c];
                    if (pc <= 0.0f) continue;
                    const float u = clamp(tg_noise[c], 1e-7f, 1.0f - 1e-7f);
                    const float sc = pc / (-log(u));
                    if (sc > best_sc) {
                        best_sc = sc;
                        s_draw = int(c);
                    }
                }
            } else if (p.sample_mode == kSampleProtein) {
                float adj[21];
                float m = -INFINITY;
                for (uint c = 0u; c < kMpnnVocab; ++c) {
                    const float bl = has_bias ? bias[b_last_v + ulong(c)] : 0.0f;
                    const float om = has_omit ? float(omit_aa_mask[b_last_v + ulong(c)]) : 0.0f;
                    adj[c] = tg_glogits[c] + bl / temp_last - 1e8f * om;
                    if (adj[c] > m) m = adj[c];
                }
                float denom = 0.0f;
                for (uint c = 0u; c < kMpnnVocab; ++c) {
                    adj[c] = exp(adj[c] - m);
                    denom += adj[c];
                }
                float best_sc = -1.0f;
                for (uint c = 0u; c < kMpnnVocab; ++c) {
                    const float pc = adj[c] / denom;
                    tg_probs[c] = pc;
                    if (pc <= 0.0f) continue;
                    const float u = clamp(tg_noise[c], 1e-7f, 1.0f - 1e-7f);
                    const float sc = pc / (-log(u));
                    if (sc > best_sc) {
                        best_sc = sc;
                        s_draw = int(c);
                    }
                }
            } else {
                // JAX_GUMBEL: argmax_{c<20}(group_logits[c] / temp_first + Gumbel(0, 1))
                float scaled[20];
                float m = -INFINITY;
                for (uint c = 0u; c < 20u; ++c) {
                    scaled[c] = tg_glogits[c] / temp_first;
                    if (scaled[c] > m) m = scaled[c];
                }
                float denom = 0.0f;
                for (uint c = 0u; c < 20u; ++c) {
                    tg_probs[c] = exp(scaled[c] - m);
                    denom += tg_probs[c];
                }
                for (uint c = 0u; c < 20u; ++c) tg_probs[c] /= denom;
                tg_probs[20] = 0.0f;

                float best_val = -INFINITY;
                for (uint c = 0u; c < 20u; ++c) {
                    float gv = 0.0f;
                    if (ext_noise) {
                        gv = tg_noise[c];
                    } else {
                        const float u = clamp(tg_noise[c], 1e-7f, 1.0f - 1e-7f);
                        gv = -log(-log(u));
                    }
                    const float val = scaled[c] + gv;
                    if (c == 0u || val > best_val) {
                        best_val = val;
                        s_draw = int(c);
                    }
                }
            }
            tg_draw = s_draw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Commit group outputs (matching mpnn.py:948-956 line-for-line).
        if (tid == 0u) {
            int s_draw = tg_draw;
            for (uint pos = p_start; pos < p_end; ++pos) {
                const int t_raw = tie_groups ? group_nodes[pos] : decoding_order[b_node_base + ulong(pos)];
                if (t_raw < 0 || uint(t_raw) >= p.L) continue;
                const uint t = uint(t_raw);
                const float cm_t = mask[g_node_base + ulong(t)] * chain_mask[b_node_base + ulong(t)];
                if (ret_probs) {
                    const ulong base = (b_node_base + ulong(t)) * ulong(kMpnnVocab);
                    for (uint c = 0u; c < kMpnnVocab; ++c) {
                        probs_out[base + ulong(c)] = cm_t * tg_probs[c];
                    }
                }
                if (cm_t == 0.0f) {
                    s_draw = S_in[b_node_base + ulong(t)];
                }
                s_cur[t] = s_draw;
                S_out[b_node_base + ulong(t)] = s_draw;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}
