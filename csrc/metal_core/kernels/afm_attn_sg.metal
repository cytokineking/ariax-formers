// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Portable MSL 3.1 simdgroup_float8x8 FlashAttention kernels (Apple7+ M1-M5):
//   - afm_triattn_fwd_sg_{bf16,f16,f32}: Triangle Attention (starting & ending), D <= 64
//   - afm_single_apb_fwd_sg_{bf16,f16,f32}: Single Attention with Pair Bias, D <= 128
//
// Key design & safety properties:
//   - 100% self-contained MSL 3.1 (zero Metal 4 / MPP headers).
//   - BQ = 32 (4 simdgroups x 8 queries), BK = 32 keys, TG = (128, 1, 1).
//   - Uses portable simdgroup_float8x8 (exact FP32 compute & accumulation, zero
//     FP16 overflow, works on M1/M2/M3/M4/M5 for bf16/f16/f32).
//   - Total static threadgroup memory = 13,440 bytes (13.125 KiB <= 20 KiB) for
//     EVERY kernel and EVERY D <= 128 (kv_tg reuses a single [32, 64] FP32 slab).
//   - Full _Pragma("clang loop unroll(full)") on all matrix-array loops — zero
//     runtime-indexed simdgroup_float8x8 arrays.
//   - Exact `0 * NaN` mask sanitization: masked K/V rows are zeroed pre-MMA,
//     masked pair_bias entries are never read, all-masked tiles skip MMA/softmax,
//     and all-masked rows skip reading gate and emit finite 0.0 + -INFINITY LSE.
//   - Diagonal-matrix row rescaling via diag_tg avoids relying on undocumented
//     simdgroup_float8x8 thread_elements() layouts.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ---------------------------------------------------------------------------
// ABI parameter structs (byte-for-byte identical to host C-ABI)
// ---------------------------------------------------------------------------
struct TriAttnParamsGpu {
    uint  B;
    uint  L;
    uint  H;
    uint  D;
    uint  flags; // bit0: ENDING, bit1: HAS_BIAS, bit2: BIAS_BHLH, bit3: BIAS_TRANSPOSE, bit4: HAS_MASK, bit5: HAS_GATE, bit6: WRITE_LSE
    float scale; // 0.0f => 1.0f / sqrt(D)
    uint  pad0;
    uint  pad1;
};
static_assert(sizeof(TriAttnParamsGpu) == 32u, "TriAttnParamsGpu must be 32 bytes");

struct AfmSingleApbParamsGpu {
    uint  B;
    uint  L;
    uint  H;
    uint  D;
    uint  flags; // bit0: HAS_PAIR_BIAS, bit1: HAS_SEQ_MASK, bit2: HAS_GATE, bit3: BIAS_BHLH, bit4: WRITE_LSE
    float scale; // 0.0f => 1.0f / sqrt(D)
    uint  pad0;
    uint  pad1;
};
static_assert(sizeof(AfmSingleApbParamsGpu) == 32u, "AfmSingleApbParamsGpu must be 32 bytes");

// TriAttnParamsGpu.flags (exact match with afm_metal_v1.h / afm_metal_core.mm)
constant uint kTriFlagEnding        = (1u << 0);
constant uint kTriFlagHasBias       = (1u << 1);
constant uint kTriFlagBiasBhlh      = (1u << 2);
constant uint kTriFlagBiasTranspose = (1u << 3);
constant uint kTriFlagHasMask       = (1u << 4);
constant uint kTriFlagHasGate       = (1u << 5);
constant uint kTriFlagWriteLse      = (1u << 6);

// AfmSingleApbParamsGpu.flags (exact match with Wave 1 contract)
constant uint kSapbFlagHasPairBias = (1u << 0);
constant uint kSapbFlagHasSeqMask  = (1u << 1);
constant uint kSapbFlagHasGate     = (1u << 2);
constant uint kSapbFlagBiasBhlh    = (1u << 3);
constant uint kSapbFlagWriteLse    = (1u << 4);

constant float kLog2e = 1.4426950408889634f;
constant float kLn2   = 0.6931471805599453f;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
inline float afm_sg_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = exp(x);
    return e / (1.0f + e);
}

inline uint afm_sg_udiv(uint n, uint d) {
    if (n < 16777216u && d < 16777216u && d > 0u) {
        uint q = uint(float(n) * (1.0f / float(d)));
        while (q * d > n) --q;
        while (n - q * d >= d) ++q;
        return q;
    }
    return n / d;
}

template <typename T>
inline void afm_sg_stage_tile(
    device const T* src,
    threadgroup float* kv_tg,
    uint base_row,
    uint d_off,
    uint kv_ld,
    uint L,
    uint D,
    ulong line_base,
    ulong seq_stride,
    threadgroup const uint* k_active_tg, // nullptr for Q staging
    uint tid)
{
    const uint total = 32u * kv_ld;
    const uint ld_mask = kv_ld - 1u;
    for (uint idx = tid; idx < total; idx += 128u) {
        uint r = idx / kv_ld;
        uint c = idx & ld_mask;
        uint row = base_row + r;
        uint d = d_off + c;
        bool active = (k_active_tg != nullptr) ? (k_active_tg[r] != 0u) : (row < L);
        if (active && d < D) {
            kv_tg[idx] = float(src[line_base + ulong(row) * seq_stride + ulong(d)]);
        } else {
            kv_tg[idx] = 0.0f;
        }
    }
}

template <typename T>
inline void afm_sg_softmax_inplace(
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
    uint  L,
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
        uint q_idx = q_sg + ql;
        float score = -INFINITY;
        if (q_idx < L && k_ok) {
            score = p_row[lane] * scale_log2e;
            if (has_bias) {
                ulong boff = bias_base + ulong(q_idx) * bias_q_stride + ulong(kj) * bias_k_stride;
                score += float(pair_bias[boff]) * kLog2e;
            }
        }
        float m_tile = simd_max(score);
        if (m_tile > -INFINITY) {
            float m_prev = m_i[ql];
            float m_new = max(m_prev, m_tile);
            float alpha = (m_prev == -INFINITY) ? 0.0f : exp2(m_prev - m_new);
            float pw = (score > -INFINITY) ? exp2(score - m_new) : 0.0f;
            float tile_sum = simd_sum(pw);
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
inline void afm_sg_write_out_strip(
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
    uint  L,
    uint  D,
    bool  has_gate,
    uint  lane)
{
    simdgroup_store(o0, p_sg + 0u,  32u);
    simdgroup_store(o1, p_sg + 8u,  32u);
    simdgroup_store(o2, p_sg + 16u, 32u);
    simdgroup_store(o3, p_sg + 24u, 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint d = d_strip + lane;
    if (d < D) {
        _Pragma("clang loop unroll(full)")
        for (uint ql = 0u; ql < 8u; ++ql) {
            uint q_idx = q_sg + ql;
            if (q_idx < L) {
                ulong off = line_base + ulong(q_idx) * seq_stride + ulong(d);
                float li = l_i[ql];
                if (li > 0.0f) {
                    float val = p_sg[ql * 32u + lane] / li;
                    if (has_gate) {
                        val *= afm_sg_sigmoid(float(gate[off]));
                    }
                    out[off] = T(val);
                } else {
                    // All-masked row: NEVER read gate, emit exact finite 0.0.
                    out[off] = T(0.0f);
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename T>
inline void afm_sg_write_o_array(
    thread simdgroup_float8x8 (&o_acc)[4],
    threadgroup float* p_sg,
    thread const float (&l_i)[8],
    device const T* gate,
    device T* out,
    ulong line_base,
    ulong seq_stride,
    uint  q_sg,
    uint  L,
    uint  D,
    bool  has_gate,
    uint  lane)
{
    afm_sg_write_out_strip<T>(
        o_acc[0], o_acc[1], o_acc[2], o_acc[3],
        p_sg, l_i, gate, out, line_base, seq_stride,
        q_sg, 0u, L, D, has_gate, lane);
}

template <typename T>
inline void afm_sg_write_o_array(
    thread simdgroup_float8x8 (&o_acc)[8],
    threadgroup float* p_sg,
    thread const float (&l_i)[8],
    device const T* gate,
    device T* out,
    ulong line_base,
    ulong seq_stride,
    uint  q_sg,
    uint  L,
    uint  D,
    bool  has_gate,
    uint  lane)
{
    afm_sg_write_out_strip<T>(
        o_acc[0], o_acc[1], o_acc[2], o_acc[3],
        p_sg, l_i, gate, out, line_base, seq_stride,
        q_sg, 0u, L, D, has_gate, lane);
    afm_sg_write_out_strip<T>(
        o_acc[4], o_acc[5], o_acc[6], o_acc[7],
        p_sg, l_i, gate, out, line_base, seq_stride,
        q_sg, 32u, L, D, has_gate, lane);
}

inline void afm_sg_write_lse(
    device float* lse_out,
    ulong lse_line_base,
    ulong lse_seq_stride,
    uint  q_sg,
    uint  L,
    thread const float (&m_i)[8],
    thread const float (&l_i)[8],
    uint  lane)
{
    _Pragma("clang loop unroll(full)")
    for (uint ql = 0u; ql < 8u; ++ql) {
        if (lane == ql) {
            uint q_idx = q_sg + ql;
            if (q_idx < L) {
                float li = l_i[ql];
                float mi = m_i[ql];
                lse_out[lse_line_base + ulong(q_idx) * lse_seq_stride] =
                    (li > 0.0f) ? (mi * kLn2 + log(li)) : -INFINITY;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Portable simdgroup_float8x8 FlashAttention for D_PAD in {32, 64}
//   kv_tg: [32, 64] float (reused sequentially for Q, K, V) = 8,192 B
//   p_tg:  [32, 32] float (4 simdgroups x 8 x 32)           = 4,096 B
//   diag_tg: [4, 64] float (4 simdgroups x 8 x 8 diagonal)  = 1,024 B
//   k_active_tg: [32] uint                                  =   128 B
//   Total: 13,440 B (13.125 KiB)
// ---------------------------------------------------------------------------
template <typename T, uint D_PAD>
inline void afm_flash_attn_sg_le64_impl(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* pair_bias,
    device const float* mask_ptr,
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
    uint  L,
    uint  D,
    float scale,
    bool  has_bias,
    bool  has_mask,
    bool  mask_gt_zero,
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
    constexpr uint KV_LD = D_PAD;
    constexpr uint D_TILES = D_PAD / 8u; // 4 (for D_PAD=32) or 8 (for D_PAD=64)

    const float eff_scale = (scale != 0.0f) ? scale : rsqrt(float(D));
    const float scale_log2e = eff_scale * kLog2e;
    const uint q_sg = q_base + sg_id * 8u;
    const bool sg_active = (q_sg < L);

    threadgroup float* p_sg = p_tg + sg_id * 256u;
    threadgroup float* diag_sg = diag_tg + sg_id * 64u;

    // Zero diagonal rescale matrices once.
    for (uint i = tid; i < 4u * 64u; i += 128u) diag_tg[i] = 0.0f;

    // Stage Q[32, D_PAD] into kv_tg and load into register fragments q_frag.
    afm_sg_stage_tile<T>(q, kv_tg, q_base, 0u, KV_LD, L, D, qkv_line_base, qkv_seq_stride, nullptr, tid);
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

    for (uint k0 = 0u; k0 < L; k0 += 32u) {
        if (tid < 32u) {
            uint kj = k0 + tid;
            bool active = (kj < L);
            if (active && has_mask) {
                float mv = mask_ptr[mask_line_base + ulong(kj) * mask_seq_stride];
                active = mask_gt_zero ? (mv > 0.0f) : (mv != 0.0f);
            }
            k_active_tg[tid] = active ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_active = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 32u; ++i) any_active |= k_active_tg[i];

        if (any_active != 0u) {
            // Stage K[32, D_PAD] (masked rows & odd cols zeroed before MMA).
            afm_sg_stage_tile<T>(k, kv_tg, k0, 0u, KV_LD, L, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                simdgroup_float8x8 s_acc[4];
                _Pragma("clang loop unroll(full)")
                for (uint kt = 0u; kt < 4u; ++kt) {
                    s_acc[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < D_TILES; ++dt) {
                        simdgroup_float8x8 k_mat;
                        simdgroup_load(
                            k_mat, kv_tg + (kt * 8u) * KV_LD + dt * 8u, KV_LD, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s_acc[kt], q_frag[dt], k_mat, s_acc[kt]);
                    }
                    simdgroup_store(s_acc[kt], p_sg + kt * 8u, 32u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                bool need_rescale = false;
                afm_sg_softmax_inplace<T>(
                    p_sg, diag_sg, m_i, l_i, need_rescale,
                    pair_bias, bias_base, bias_q_stride, bias_k_stride,
                    q_sg, k0, L, scale_log2e, has_bias, k_active_tg, lane);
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

            // Stage V[32, D_PAD] into the same kv_tg slab (masked rows & odd cols zeroed).
            afm_sg_stage_tile<T>(v, kv_tg, k0, 0u, KV_LD, L, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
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
        afm_sg_write_o_array<T>(
            o_acc, p_sg, l_i, gate, out, qkv_line_base, qkv_seq_stride,
            q_sg, L, D, has_gate, lane);
        if (write_lse) {
            afm_sg_write_lse(lse_out, lse_line_base, lse_seq_stride, q_sg, L, m_i, l_i, lane);
        }
    }
}

// ---------------------------------------------------------------------------
// Portable simdgroup_float8x8 FlashAttention for 64 < D <= 128 (Single APB)
//   Reuses kv_tg[32, 64] across two 64-col slices -> TOTAL TG mem = 13,440 B!
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_flash_attn_sg_128_impl(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* pair_bias,
    device const float* mask_ptr,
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
    uint  L,
    uint  D,
    float scale,
    bool  has_bias,
    bool  has_mask,
    bool  mask_gt_zero,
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
    const float scale_log2e = eff_scale * kLog2e;
    const uint q_sg = q_base + sg_id * 8u;
    const bool sg_active = (q_sg < L);

    threadgroup float* p_sg = p_tg + sg_id * 256u;
    threadgroup float* diag_sg = diag_tg + sg_id * 64u;
    threadgroup float* q_sg_ptr = kv_tg + (sg_id * 8u) * KV_LD;

    for (uint i = tid; i < 4u * 64u; i += 128u) diag_tg[i] = 0.0f;

    simdgroup_float8x8 q0_frag[D_TILES];
    simdgroup_float8x8 q1_frag[D_TILES];
    simdgroup_float8x8 o0_acc[D_TILES];
    simdgroup_float8x8 o1_acc[D_TILES];

    // Stage Q[32, 0..64)
    afm_sg_stage_tile<T>(q, kv_tg, q_base, 0u, KV_LD, L, D, qkv_line_base, qkv_seq_stride, nullptr, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {
        _Pragma("clang loop unroll(full)")
        for (uint dt = 0u; dt < D_TILES; ++dt) {
            simdgroup_load(q0_frag[dt], q_sg_ptr + dt * 8u, KV_LD);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage Q[32, 64..128)
    afm_sg_stage_tile<T>(q, kv_tg, q_base, 64u, KV_LD, L, D, qkv_line_base, qkv_seq_stride, nullptr, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {
        _Pragma("clang loop unroll(full)")
        for (uint dt = 0u; dt < D_TILES; ++dt) {
            simdgroup_load(q1_frag[dt], q_sg_ptr + dt * 8u, KV_LD);
        }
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

    for (uint k0 = 0u; k0 < L; k0 += 32u) {
        if (tid < 32u) {
            uint kj = k0 + tid;
            bool active = (kj < L);
            if (active && has_mask) {
                float mv = mask_ptr[mask_line_base + ulong(kj) * mask_seq_stride];
                active = mask_gt_zero ? (mv > 0.0f) : (mv != 0.0f);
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
            for (uint kt = 0u; kt < 4u; ++kt) {
                s_acc[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }

            // K slice 0: [32, 0..64)
            afm_sg_stage_tile<T>(k, kv_tg, k0, 0u, KV_LD, L, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint kt = 0u; kt < 4u; ++kt) {
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < D_TILES; ++dt) {
                        simdgroup_float8x8 k_mat;
                        simdgroup_load(
                            k_mat, kv_tg + (kt * 8u) * KV_LD + dt * 8u, KV_LD, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s_acc[kt], q0_frag[dt], k_mat, s_acc[kt]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // K slice 1: [32, 64..128)
            afm_sg_stage_tile<T>(k, kv_tg, k0, 64u, KV_LD, L, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                _Pragma("clang loop unroll(full)")
                for (uint kt = 0u; kt < 4u; ++kt) {
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < D_TILES; ++dt) {
                        simdgroup_float8x8 k_mat;
                        simdgroup_load(
                            k_mat, kv_tg + (kt * 8u) * KV_LD + dt * 8u, KV_LD, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s_acc[kt], q1_frag[dt], k_mat, s_acc[kt]);
                    }
                    simdgroup_store(s_acc[kt], p_sg + kt * 8u, 32u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                bool need_rescale = false;
                afm_sg_softmax_inplace<T>(
                    p_sg, diag_sg, m_i, l_i, need_rescale,
                    pair_bias, bias_base, bias_q_stride, bias_k_stride,
                    q_sg, k0, L, scale_log2e, has_bias, k_active_tg, lane);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (need_rescale) {
                    simdgroup_float8x8 diag_a;
                    simdgroup_load(diag_a, diag_sg, 8u);
                    _Pragma("clang loop unroll(full)")
                    for (uint dt = 0u; dt < D_TILES; ++dt) {
                        simdgroup_float8x8 t0;
                        simdgroup_multiply(t0, diag_a, o0_acc[dt]);
                        o0_acc[dt] = t0;
                        simdgroup_float8x8 t1;
                        simdgroup_multiply(t1, diag_a, o1_acc[dt]);
                        o1_acc[dt] = t1;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // V slice 0: [32, 0..64)
            afm_sg_stage_tile<T>(v, kv_tg, k0, 0u, KV_LD, L, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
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

            // V slice 1: [32, 64..128)
            afm_sg_stage_tile<T>(v, kv_tg, k0, 64u, KV_LD, L, D, qkv_line_base, qkv_seq_stride, k_active_tg, tid);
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
        afm_sg_write_out_strip<T>(
            o0_acc[0], o0_acc[1], o0_acc[2], o0_acc[3],
            p_sg, l_i, gate, out, qkv_line_base, qkv_seq_stride,
            q_sg, 0u, L, D, has_gate, lane);
        afm_sg_write_out_strip<T>(
            o0_acc[4], o0_acc[5], o0_acc[6], o0_acc[7],
            p_sg, l_i, gate, out, qkv_line_base, qkv_seq_stride,
            q_sg, 32u, L, D, has_gate, lane);
        afm_sg_write_out_strip<T>(
            o1_acc[0], o1_acc[1], o1_acc[2], o1_acc[3],
            p_sg, l_i, gate, out, qkv_line_base, qkv_seq_stride,
            q_sg, 64u, L, D, has_gate, lane);
        afm_sg_write_out_strip<T>(
            o1_acc[4], o1_acc[5], o1_acc[6], o1_acc[7],
            p_sg, l_i, gate, out, qkv_line_base, qkv_seq_stride,
            q_sg, 96u, L, D, has_gate, lane);
        if (write_lse) {
            afm_sg_write_lse(lse_out, lse_line_base, lse_seq_stride, q_sg, L, m_i, l_i, lane);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1B-1 (Portable): Flash Triangle Attention (starting & ending, D <= 64)
//   Grid: ((L + 31) / 32, L, B * H), TG: (128, 1, 1)
//   TG mem: 13,440 B (13.125 KiB)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_triattn_fwd_sg_entry(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* pair_bias,
    device const float* mask,
    device const T* gate,
    device T* out,
    device float* lse_out,
    constant TriAttnParamsGpu& p,
    uint tid,
    uint sg_id,
    uint lane,
    uint3 tgid,
    threadgroup float* kv_tg,
    threadgroup float* p_tg,
    threadgroup float* diag_tg,
    threadgroup uint* k_active_tg)
{
    if (p.B == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 64u) return;

    const uint q_base = tgid.x * 32u;
    const uint fixed_rc = tgid.y;
    const uint bh = tgid.z;
    const uint b = afm_sg_udiv(bh, p.H);
    const uint h = bh - b * p.H;
    if (q_base >= p.L || fixed_rc >= p.L || b >= p.B) return;

    const bool is_ending = (p.flags & kTriFlagEnding) != 0u;
    const bool has_bias  = (p.flags & kTriFlagHasBias) != 0u;
    const bool bias_bhlh = (p.flags & kTriFlagBiasBhlh) != 0u;
    const bool bias_tr   = (p.flags & kTriFlagBiasTranspose) != 0u;
    const bool has_mask  = (p.flags & kTriFlagHasMask) != 0u;
    const bool has_gate  = (p.flags & kTriFlagHasGate) != 0u;
    const bool write_lse = (p.flags & kTriFlagWriteLse) != 0u;

    const ulong L = ulong(p.L);
    const ulong H = ulong(p.H);
    const ulong D = ulong(p.D);
    const ulong hd_stride  = H * D;
    const ulong row_stride = L * hd_stride;
    const ulong b_qkv_base = ulong(b) * L * row_stride;

    const ulong qkv_seq_stride = is_ending ? row_stride : hd_stride;
    const ulong qkv_line_base  = b_qkv_base +
        (is_ending ? (ulong(fixed_rc) * hd_stride) : (ulong(fixed_rc) * row_stride)) +
        ulong(h) * D;

    const ulong b_mask_base     = ulong(b) * L * L;
    const ulong mask_seq_stride = is_ending ? L : 1ul;
    const ulong mask_line_base  = b_mask_base +
        (is_ending ? ulong(fixed_rc) : (ulong(fixed_rc) * L));

    const ulong bias_base = bias_bhlh
        ? ((ulong(b) * H + ulong(h)) * L * L)
        : (ulong(b) * L * L * H + ulong(h));
    const ulong stride_i = bias_bhlh ? L : (L * H);
    const ulong stride_j = bias_bhlh ? 1ul : H;
    const ulong bias_q_stride = bias_tr ? stride_j : stride_i;
    const ulong bias_k_stride = bias_tr ? stride_i : stride_j;

    const ulong lse_line_base = is_ending
        ? ((ulong(b) * L * L + ulong(fixed_rc)) * H + ulong(h))
        : (((ulong(b) * L + ulong(fixed_rc)) * L) * H + ulong(h));
    const ulong lse_seq_stride = is_ending ? (L * H) : H;

    if (p.D <= 32u) {
        afm_flash_attn_sg_le64_impl<T, 32u>(
            q, k, v, pair_bias, mask, gate, out, lse_out,
            qkv_line_base, qkv_seq_stride,
            mask_line_base, mask_seq_stride,
            bias_base, bias_q_stride, bias_k_stride,
            lse_line_base, lse_seq_stride,
            p.L, p.D, p.scale,
            has_bias, has_mask, false, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            kv_tg, p_tg, diag_tg, k_active_tg);
    } else {
        afm_flash_attn_sg_le64_impl<T, 64u>(
            q, k, v, pair_bias, mask, gate, out, lse_out,
            qkv_line_base, qkv_seq_stride,
            mask_line_base, mask_seq_stride,
            bias_base, bias_q_stride, bias_k_stride,
            lse_line_base, lse_seq_stride,
            p.L, p.D, p.scale,
            has_bias, has_mask, false, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            kv_tg, p_tg, diag_tg, k_active_tg);
    }
}

#define DEFINE_AFM_TRIATTN_SG(SFX, T)                           \
kernel void afm_triattn_fwd_sg_##SFX(                           \
    device const T* q [[buffer(0)]],                            \
    device const T* k [[buffer(1)]],                            \
    device const T* v [[buffer(2)]],                            \
    device const T* pair_bias [[buffer(3)]],                    \
    device const float* mask [[buffer(4)]],                     \
    device const T* gate [[buffer(5)]],                         \
    device T* out [[buffer(6)]],                                \
    device float* lse_out [[buffer(7)]],                        \
    constant TriAttnParamsGpu& p [[buffer(8)]],                 \
    uint tid [[thread_index_in_threadgroup]],                   \
    uint sg_id [[simdgroup_index_in_threadgroup]],              \
    uint lane [[thread_index_in_simdgroup]],                    \
    uint3 tgid [[threadgroup_position_in_grid]])                \
{                                                               \
    threadgroup float kv_tg[32u * 64u];                         \
    threadgroup float p_tg[32u * 32u];                          \
    threadgroup float diag_tg[4u * 64u];                        \
    threadgroup uint k_active_tg[32u];                          \
    afm_triattn_fwd_sg_entry<T>(                                \
        q, k, v, pair_bias, mask, gate, out, lse_out, p,        \
        tid, sg_id, lane, tgid,                                 \
        kv_tg, p_tg, diag_tg, k_active_tg);                     \
}

DEFINE_AFM_TRIATTN_SG(bf16, bfloat)
DEFINE_AFM_TRIATTN_SG(f16, half)
DEFINE_AFM_TRIATTN_SG(f32, float)

// ---------------------------------------------------------------------------
// Kernel 1B-2 (Portable): Flash Single APB (D <= 128)
//   Grid: ((L + 31) / 32, H, B), TG: (128, 1, 1)
//   TG mem: 13,440 B (13.125 KiB)
// ---------------------------------------------------------------------------
template <typename T>
inline void afm_single_apb_fwd_sg_entry(
    device const T* q,
    device const T* k,
    device const T* v,
    device const T* pair_bias,
    device const float* seq_mask,
    device const T* gate,
    device T* out,
    device float* lse_out,
    constant AfmSingleApbParamsGpu& p,
    uint tid,
    uint sg_id,
    uint lane,
    uint3 tgid,
    threadgroup float* kv_tg,
    threadgroup float* p_tg,
    threadgroup float* diag_tg,
    threadgroup uint* k_active_tg)
{
    if (p.B == 0u || p.L == 0u || p.H == 0u || p.D == 0u || p.D > 128u) return;

    const uint q_base = tgid.x * 32u;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (q_base >= p.L || h >= p.H || b >= p.B) return;

    const bool has_bias  = (p.flags & kSapbFlagHasPairBias) != 0u;
    const bool has_mask  = (p.flags & kSapbFlagHasSeqMask) != 0u;
    const bool has_gate  = (p.flags & kSapbFlagHasGate) != 0u;
    const bool bias_bhlh = (p.flags & kSapbFlagBiasBhlh) != 0u;
    const bool write_lse = (p.flags & kSapbFlagWriteLse) != 0u;

    const ulong L = ulong(p.L);
    const ulong H = ulong(p.H);
    const ulong D = ulong(p.D);
    const ulong hd_stride = H * D;
    const ulong qkv_line_base = ulong(b) * L * hd_stride + ulong(h) * D;

    const ulong mask_line_base = ulong(b) * L;
    const ulong bias_base = bias_bhlh
        ? ((ulong(b) * H + ulong(h)) * L * L)
        : (ulong(b) * L * L * H + ulong(h));
    const ulong bias_q_stride = bias_bhlh ? L : (L * H);
    const ulong bias_k_stride = bias_bhlh ? 1ul : H;

    const ulong lse_line_base = ulong(b) * L * H + ulong(h);
    const ulong lse_seq_stride = H;

    if (p.D <= 32u) {
        afm_flash_attn_sg_le64_impl<T, 32u>(
            q, k, v, pair_bias, seq_mask, gate, out, lse_out,
            qkv_line_base, hd_stride,
            mask_line_base, 1ul,
            bias_base, bias_q_stride, bias_k_stride,
            lse_line_base, lse_seq_stride,
            p.L, p.D, p.scale,
            has_bias, has_mask, true, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            kv_tg, p_tg, diag_tg, k_active_tg);
    } else if (p.D <= 64u) {
        afm_flash_attn_sg_le64_impl<T, 64u>(
            q, k, v, pair_bias, seq_mask, gate, out, lse_out,
            qkv_line_base, hd_stride,
            mask_line_base, 1ul,
            bias_base, bias_q_stride, bias_k_stride,
            lse_line_base, lse_seq_stride,
            p.L, p.D, p.scale,
            has_bias, has_mask, true, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            kv_tg, p_tg, diag_tg, k_active_tg);
    } else {
        afm_flash_attn_sg_128_impl<T>(
            q, k, v, pair_bias, seq_mask, gate, out, lse_out,
            qkv_line_base, hd_stride,
            mask_line_base, 1ul,
            bias_base, bias_q_stride, bias_k_stride,
            lse_line_base, lse_seq_stride,
            p.L, p.D, p.scale,
            has_bias, has_mask, true, has_gate, write_lse,
            q_base, tid, sg_id, lane,
            kv_tg, p_tg, diag_tg, k_active_tg);
    }
}

#define DEFINE_AFM_SINGLE_APB_SG(SFX, T)                        \
kernel void afm_single_apb_fwd_sg_##SFX(                        \
    device const T* q [[buffer(0)]],                            \
    device const T* k [[buffer(1)]],                            \
    device const T* v [[buffer(2)]],                            \
    device const T* pair_bias [[buffer(3)]],                    \
    device const float* seq_mask [[buffer(4)]],                 \
    device const T* gate [[buffer(5)]],                         \
    device T* out [[buffer(6)]],                                \
    device float* lse_out [[buffer(7)]],                        \
    constant AfmSingleApbParamsGpu& p [[buffer(8)]],            \
    uint tid [[thread_index_in_threadgroup]],                   \
    uint sg_id [[simdgroup_index_in_threadgroup]],              \
    uint lane [[thread_index_in_simdgroup]],                    \
    uint3 tgid [[threadgroup_position_in_grid]])                \
{                                                               \
    threadgroup float kv_tg[32u * 64u];                         \
    threadgroup float p_tg[32u * 32u];                          \
    threadgroup float diag_tg[4u * 64u];                        \
    threadgroup uint k_active_tg[32u];                          \
    afm_single_apb_fwd_sg_entry<T>(                             \
        q, k, v, pair_bias, seq_mask, gate, out, lse_out, p,    \
        tid, sg_id, lane, tgid,                                 \
        kv_tg, p_tg, diag_tg, k_active_tg);                     \
}

DEFINE_AFM_SINGLE_APB_SG(bf16, bfloat)
DEFINE_AFM_SINGLE_APB_SG(f16, half)
DEFINE_AFM_SINGLE_APB_SG(f32, float)
