// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 4C — Sparse kNN, Edge-Attention (F+B), and Message-Reduce (F+B) MSL 3.1
// kernels compiled with safe_math=true (MTLMathModeSafe / strict IEEE-FP32).
//
// Architectural invariants:
//   - ZERO fast:: math calls; distances, Gaussian RBFs, unit vectors, softmax,
//     reductions, and backward accumulations are ALWAYS strict FP32 even when
//     AFM_METAL_EDGE_FLAG_BF16_IO is set.
//   - Every `nbr_idx` is bounds-checked `0 <= idx && uint(idx) < N_k` before ANY
//     gather or scatter; out-of-range indices are treated as masked (`0.0f`).
//   - BITWISE-DETERMINISTIC BACKWARD WITH ZERO FLOAT ATOMICS:
//       * Builds an inverted CSR transpose (key j -> ascending edge slots e)
//         using integer counting + prefix scan + per-key deterministic sort
//         (fast TG insertion sort for cnt <= 256, iterative in-place heapsort
//         for cnt > 256).
//       * Backward gathers gradients in strict ascending `e = i * K + m` order
//         and accumulates in FP32 registers (cast to BF16 once on store).
//   - All threadgroup allocations <= 2 KiB (strictly <= 28 KiB).

#include <metal_stdlib>

using namespace metal;

constant uint kEdgeKnnExcludeSelf = (1u << 0);
constant uint kEdgeKnnComputeRbf  = (1u << 1);
constant uint kEdgeKnnComputeUnit = (1u << 2);

constant uint kEdgeFlagBf16Io      = (1u << 0);
constant uint kEdgeFlagHasEdgeBias = (1u << 1);
constant uint kEdgeFlagHasMask     = (1u << 2);
constant uint kEdgeFlagHasEdgeFeat = (1u << 3);
constant uint kEdgeFlagHasGate     = (1u << 4);
constant uint kEdgeFlagGateSigmoid = (1u << 5);

constant uint kEdgeReduceSum  = 0u;
constant uint kEdgeReduceMean = 1u;
constant uint kEdgeReduceMax  = 2u;

// ---------------------------------------------------------------------------
// Strict IEEE-FP32 helpers, BF16 RNE conversion, and SIMD/TG reductions
// ---------------------------------------------------------------------------
inline float afm_edge_bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

inline ushort afm_edge_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return ushort((u >> 16u) | 0x0040u);
    }
    uint lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return ushort(u >> 16u);
}

inline float afm_edge_load(device const uint* raw, ulong idx, bool is_bf16) {
    if (is_bf16) {
        device const ushort* p = reinterpret_cast<device const ushort*>(raw);
        return afm_edge_bf16_to_f32(p[idx]);
    }
    device const float* p = reinterpret_cast<device const float*>(raw);
    return p[idx];
}

inline void afm_edge_store(device uint* raw, ulong idx, float val, bool is_bf16) {
    if (is_bf16) {
        device ushort* p = reinterpret_cast<device ushort*>(raw);
        p[idx] = afm_edge_f32_to_bf16(val);
    } else {
        device float* p = reinterpret_cast<device float*>(raw);
        p[idx] = val;
    }
}

inline float afm_edge_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

inline bool afm_edge_valid_idx_mask(
    int idx_raw,
    uint N_k,
    bool has_mask,
    float nm_val)
{
    if (idx_raw < 0 || uint(idx_raw) >= N_k) return false;
    if (has_mask && (!isfinite(nm_val) || nm_val <= 0.0f)) return false;
    return true;
}

inline ulong afm_edge_simd_min_u64(ulong val) {
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        const uint lo = simd_shuffle_xor(uint(val), offset);
        const uint hi = simd_shuffle_xor(uint(val >> 32u), offset);
        const ulong other = (ulong(hi) << 32u) | ulong(lo);
        if (other < val) val = other;
    }
    return val;
}

inline ulong afm_edge_tg_min_u64_4(threadgroup ulong* red, ulong val, uint tid) {
    const ulong s = afm_edge_simd_min_u64(val);
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const ulong v = (lane < 4u) ? red[lane] : 0xFFFFFFFFFFFFFFFFULL;
        const ulong tot = afm_edge_simd_min_u64(v);
        if (lane == 0u) red[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong out = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// ---------------------------------------------------------------------------
// GPU parameter structs (byte-exact with afm_metal_mpnn_sparse.mm)
// ---------------------------------------------------------------------------
struct alignas(16) AfmEdgeKnnParamsGpu {
    uint32_t B;
    uint32_t N_q;
    uint32_t N_k;
    uint32_t K;
    uint32_t num_rbf;
    uint32_t flags;
    float    rbf_min;
    float    rbf_max;
    float    rbf_sigma;
    float    eps;
    uint32_t has_mask_q;
    uint32_t has_mask_k;
};
static_assert(sizeof(AfmEdgeKnnParamsGpu) == 48u, "AfmEdgeKnnParamsGpu must be 48 bytes");

struct alignas(16) AfmEdgeAttnParamsGpu {
    uint32_t B;
    uint32_t N_q;
    uint32_t N_k;
    uint32_t K;
    uint32_t H;
    uint32_t D;
    uint32_t flags;
    uint32_t write_flags; // bit0:d_q/lse, bit1:d_k, bit2:d_v, bit3:d_bias, bit4:has_lse
    float    scale;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(AfmEdgeAttnParamsGpu) == 48u, "AfmEdgeAttnParamsGpu must be 48 bytes");

struct alignas(16) AfmEdgeReduceParamsGpu {
    uint32_t B;
    uint32_t N_q;
    uint32_t N_k;
    uint32_t K;
    uint32_t C;
    uint32_t reduce_op;
    uint32_t flags;
    uint32_t write_flags; // bit0:d_src/argmax, bit1:d_edge, bit2:d_gate, bit3:has_argmax, bit4:need_base
};
static_assert(sizeof(AfmEdgeReduceParamsGpu) == 32u, "AfmEdgeReduceParamsGpu must be 32 bytes");

struct alignas(16) AfmEdgeInvParamsGpu {
    uint32_t B;
    uint32_t N_q;
    uint32_t N_k;
    uint32_t K;
    uint32_t flags; // bit2: has_mask
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(AfmEdgeInvParamsGpu) == 32u, "AfmEdgeInvParamsGpu must be 32 bytes");

// ---------------------------------------------------------------------------
// 1. Primitive 1: Deterministic self/cross kNN + Gaussian RBF + unit vectors
//    Grid: (min(B * N_q, 65535), 1, 1), TG: (128, 1, 1), TG mem: 32 B
// ---------------------------------------------------------------------------
kernel void afm_edge_knn_build_f32(
    device const float* coords_q     [[buffer(0)]],
    device const float* coords_k     [[buffer(1)]],
    device const float* mask_q       [[buffer(2)]],
    device const float* mask_k       [[buffer(3)]],
    device int*         nbr_idx      [[buffer(4)]],
    device float*       nbr_dist     [[buffer(5)]],
    device float*       nbr_mask     [[buffer(6)]],
    device float*       rbf_out      [[buffer(7)]],
    device float*       unit_vec_out [[buffer(8)]],
    constant AfmEdgeKnnParamsGpu& p  [[buffer(9)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    threadgroup ulong red_u[4];

    const bool excl_self = ((p.flags & kEdgeKnnExcludeSelf) != 0u) && (p.N_q == p.N_k);
    const bool do_rbf    = ((p.flags & kEdgeKnnComputeRbf) != 0u) && (p.num_rbf > 0u);
    const bool do_unit   = ((p.flags & kEdgeKnnComputeUnit) != 0u);
    const float sigma_raw = (p.rbf_sigma > 0.0f)
        ? p.rbf_sigma
        : ((p.num_rbf > 0u) ? (p.rbf_max - p.rbf_min) / float(p.num_rbf) : 1.0f);
    const float inv_sigma = 1.0f / max(sigma_raw, 1e-12f);

    const ulong total_rows = ulong(p.B) * ulong(p.N_q);
    for (ulong row = ulong(tgid); row < total_rows; row += ulong(n_groups)) {
        const uint b = uint(row / ulong(p.N_q));
        const uint i = uint(row - ulong(b) * ulong(p.N_q));
        const ulong q_base = row * 3ul;
        const ulong out_base = row * ulong(p.K);
        const ulong k_row_base = ulong(b) * ulong(p.N_k);

        const float qx = coords_q[q_base + 0ul];
        const float qy = coords_q[q_base + 1ul];
        const float qz = coords_q[q_base + 2ul];
        const bool q_mask_ok = (p.has_mask_q == 0u)
            ? true
            : (isfinite(mask_q[row]) && mask_q[row] > 0.0f);
        const bool q_valid = q_mask_ok && isfinite(qx) && isfinite(qy) && isfinite(qz);

        if (!q_valid) {
            for (uint s = tid; s < p.K; s += 128u) {
                const ulong slot = out_base + ulong(s);
                nbr_idx[slot] = 0;
                nbr_dist[slot] = 0.0f;
                nbr_mask[slot] = 0.0f;
                if (do_rbf) {
                    const ulong rb = slot * ulong(p.num_rbf);
                    for (uint r = 0u; r < p.num_rbf; ++r) rbf_out[rb + ulong(r)] = 0.0f;
                }
                if (do_unit) {
                    const ulong ub = slot * 3ul;
                    unit_vec_out[ub + 0ul] = 0.0f;
                    unit_vec_out[ub + 1ul] = 0.0f;
                    unit_vec_out[ub + 2ul] = 0.0f;
                }
            }
            continue;
        }

        bool have_prev = false;
        ulong prev_key = 0ULL;
        for (uint s = 0u; s < p.K; ++s) {
            ulong best = 0xFFFFFFFFFFFFFFFFULL;
            for (uint j = tid; j < p.N_k; j += 128u) {
                if (excl_self && j == i) continue;
                const ulong k_idx = k_row_base + ulong(j);
                if (p.has_mask_k != 0u) {
                    const float mk = mask_k[k_idx];
                    if (!isfinite(mk) || mk <= 0.0f) continue;
                }
                const ulong kb = k_idx * 3ul;
                const float kx = coords_k[kb + 0ul];
                const float ky = coords_k[kb + 1ul];
                const float kz = coords_k[kb + 2ul];
                if (!isfinite(kx) || !isfinite(ky) || !isfinite(kz)) continue;
                const float dx = kx - qx;
                const float dy = ky - qy;
                const float dz = kz - qz;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (!isfinite(d2)) continue;
                if (d2 == 0.0f) d2 = 0.0f;
                const ulong key = (ulong(as_type<uint>(d2)) << 32u) | ulong(j);
                if ((!have_prev || key > prev_key) && key < best) {
                    best = key;
                }
            }

            const ulong win = afm_edge_tg_min_u64_4(red_u, best, tid);
            if (tid == 0u) {
                const ulong slot = out_base + ulong(s);
                if (win == 0xFFFFFFFFFFFFFFFFULL) {
                    nbr_idx[slot] = 0;
                    nbr_dist[slot] = 0.0f;
                    nbr_mask[slot] = 0.0f;
                    if (do_rbf) {
                        const ulong rb = slot * ulong(p.num_rbf);
                        for (uint r = 0u; r < p.num_rbf; ++r) rbf_out[rb + ulong(r)] = 0.0f;
                    }
                    if (do_unit) {
                        const ulong ub = slot * 3ul;
                        unit_vec_out[ub + 0ul] = 0.0f;
                        unit_vec_out[ub + 1ul] = 0.0f;
                        unit_vec_out[ub + 2ul] = 0.0f;
                    }
                } else {
                    const uint j_win = uint(win & 0xFFFFFFFFULL);
                    const float d2_win = as_type<float>(uint(win >> 32u));
                    const float dist = sqrt(d2_win + p.eps);
                    nbr_idx[slot] = int(j_win);
                    nbr_dist[slot] = dist;
                    nbr_mask[slot] = 1.0f;
                    if (do_rbf) {
                        const ulong rb = slot * ulong(p.num_rbf);
                        for (uint r = 0u; r < p.num_rbf; ++r) {
                            const float mu = (p.num_rbf == 1u)
                                ? p.rbf_min
                                : p.rbf_min + (p.rbf_max - p.rbf_min) * float(r) / float(p.num_rbf - 1u);
                            const float z = (dist - mu) * inv_sigma;
                            rbf_out[rb + ulong(r)] = exp(-(z * z));
                        }
                    }
                    if (do_unit) {
                        const ulong ub = slot * 3ul;
                        if (dist > 0.0f) {
                            const ulong kb = (k_row_base + ulong(j_win)) * 3ul;
                            const float inv_d = 1.0f / dist;
                            unit_vec_out[ub + 0ul] = (coords_k[kb + 0ul] - qx) * inv_d;
                            unit_vec_out[ub + 1ul] = (coords_k[kb + 1ul] - qy) * inv_d;
                            unit_vec_out[ub + 2ul] = (coords_k[kb + 2ul] - qz) * inv_d;
                        } else {
                            unit_vec_out[ub + 0ul] = 0.0f;
                            unit_vec_out[ub + 1ul] = 0.0f;
                            unit_vec_out[ub + 2ul] = 0.0f;
                        }
                    }
                }
            }
            if (win == 0xFFFFFFFFFFFFFFFFULL) {
                // Remaining slots are all exhausted.
                for (uint rem_s = s + 1u + tid; rem_s < p.K; rem_s += 128u) {
                    const ulong slot = out_base + ulong(rem_s);
                    nbr_idx[slot] = 0;
                    nbr_dist[slot] = 0.0f;
                    nbr_mask[slot] = 0.0f;
                    if (do_rbf) {
                        const ulong rb = slot * ulong(p.num_rbf);
                        for (uint r = 0u; r < p.num_rbf; ++r) rbf_out[rb + ulong(r)] = 0.0f;
                    }
                    if (do_unit) {
                        const ulong ub = slot * 3ul;
                        unit_vec_out[ub + 0ul] = 0.0f;
                        unit_vec_out[ub + 1ul] = 0.0f;
                        unit_vec_out[ub + 2ul] = 0.0f;
                    }
                }
                break;
            }
            prev_key = win;
            have_prev = true;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Deterministic Inverted CSR Transpose (ZERO float atomics)
//    Maps each key (b, j) -> sorted ascending list of edge slots e = i*K + m
// ---------------------------------------------------------------------------
kernel void afm_edge_inv_zero_counts(
    device uint* counts            [[buffer(0)]],
    constant AfmEdgeInvParamsGpu& p [[buffer(1)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    const ulong total = ulong(p.B) * ulong(p.N_k + 1u);
    const ulong stride = ulong(n_groups) * 256ul;
    for (ulong idx = ulong(tgid) * 256ul + ulong(tid); idx < total; idx += stride) {
        counts[idx] = 0u;
    }
}

kernel void afm_edge_inv_count(
    device const int*   nbr_idx    [[buffer(0)]],
    device const float* nbr_mask   [[buffer(1)]],
    device atomic_uint* counts     [[buffer(2)]],
    constant AfmEdgeInvParamsGpu& p [[buffer(3)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    const bool has_mask = (p.flags & kEdgeFlagHasMask) != 0u;
    const ulong E = ulong(p.N_q) * ulong(p.K);
    const ulong total = ulong(p.B) * E;
    const ulong stride = ulong(n_groups) * 256ul;
    for (ulong lin = ulong(tgid) * 256ul + ulong(tid); lin < total; lin += stride) {
        const uint b = uint(lin / E);
        const int idx_raw = nbr_idx[lin];
        const float nm = has_mask ? nbr_mask[lin] : 1.0f;
        if (afm_edge_valid_idx_mask(idx_raw, p.N_k, has_mask, nm)) {
            atomic_fetch_add_explicit(
                &counts[ulong(b) * ulong(p.N_k + 1u) + ulong(idx_raw)],
                1u,
                memory_order_relaxed);
        }
    }
}

// Exclusive prefix sum per batch item b: offsets[b, 0..N_k], cursor[b, 0..N_k-1]
// Grid: (min(B, 65535), 1, 1), TG: (256, 1, 1), TG mem: 1,056 B
kernel void afm_edge_inv_prefix_sum(
    device const uint* counts       [[buffer(0)]],
    device uint*       offsets      [[buffer(1)]],
    device uint*       cursor       [[buffer(2)]],
    constant AfmEdgeInvParamsGpu& p [[buffer(3)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    threadgroup uint tg_sg[8];
    threadgroup uint tg_carry;

    for (ulong b = ulong(tgid); b < ulong(p.B); b += ulong(n_groups)) {
        const ulong row_base = b * ulong(p.N_k + 1u);
        const ulong cur_base = b * ulong(p.N_k);
        uint running = 0u;
        if (tid == 0u) tg_carry = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint base = 0u; base < p.N_k; base += 256u) {
            const uint j = base + tid;
            const uint val = (j < p.N_k) ? counts[row_base + ulong(j)] : 0u;
            const uint ex_lane = simd_prefix_exclusive_sum(val);
            const uint sg = tid >> 5u;
            const uint lane = tid & 31u;
            if (lane == 31u) tg_sg[sg] = ex_lane + val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint sv = (lane < 8u) ? tg_sg[lane] : 0u;
                const uint sx = simd_prefix_exclusive_sum(sv);
                if (lane < 8u) tg_sg[lane] = sx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint local_ex = tg_sg[sg] + ex_lane;
            const uint out_val = running + local_ex;
            if (j < p.N_k) {
                offsets[row_base + ulong(j)] = out_val;
                cursor[cur_base + ulong(j)] = out_val;
            }
            if (tid == 255u) {
                tg_carry = out_val + val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            running = tg_carry;
        }
        if (tid == 0u) {
            offsets[row_base + ulong(p.N_k)] = running;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void afm_edge_inv_fill_slots(
    device const int*   nbr_idx    [[buffer(0)]],
    device const float* nbr_mask   [[buffer(1)]],
    device atomic_uint* cursor     [[buffer(2)]],
    device uint*        edge_slots [[buffer(3)]],
    constant AfmEdgeInvParamsGpu& p [[buffer(4)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    const bool has_mask = (p.flags & kEdgeFlagHasMask) != 0u;
    const ulong E = ulong(p.N_q) * ulong(p.K);
    const ulong total = ulong(p.B) * E;
    const ulong stride = ulong(n_groups) * 256ul;
    for (ulong lin = ulong(tgid) * 256ul + ulong(tid); lin < total; lin += stride) {
        const uint b = uint(lin / E);
        const uint e = uint(lin - ulong(b) * E);
        const int idx_raw = nbr_idx[lin];
        const float nm = has_mask ? nbr_mask[lin] : 1.0f;
        if (afm_edge_valid_idx_mask(idx_raw, p.N_k, has_mask, nm)) {
            const uint pos = atomic_fetch_add_explicit(
                &cursor[ulong(b) * ulong(p.N_k) + ulong(idx_raw)],
                1u,
                memory_order_relaxed);
            edge_slots[ulong(b) * E + ulong(pos)] = e;
        }
    }
}

// Per-bucket sort -> strictly ascending edge slot `e` (100% bitwise deterministic).
// Grid: (min(B * N_k, 65535), 1, 1), TG: (1, 1, 1) — wait: TG=(32, 1, 1) for fast TG cache!
// TG mem: 1,024 B
inline void afm_edge_heapsort_u32(device uint* arr, uint n) {
    // Build max-heap (iterative, zero recursion).
    for (uint start = n >> 1u; start > 0u; --start) {
        uint root = start - 1u;
        const uint val = arr[root];
        for (;;) {
            uint child = (root << 1u) + 1u;
            if (child >= n) break;
            if (child + 1u < n && arr[child] < arr[child + 1u]) ++child;
            if (val >= arr[child]) break;
            arr[root] = arr[child];
            root = child;
        }
        arr[root] = val;
    }
    // Extract elements to sorted ascending order.
    for (uint end = n; end > 1u; --end) {
        const uint last = end - 1u;
        const uint val = arr[last];
        arr[last] = arr[0];
        uint root = 0u;
        for (;;) {
            uint child = (root << 1u) + 1u;
            if (child >= last) break;
            if (child + 1u < last && arr[child] < arr[child + 1u]) ++child;
            if (val >= arr[child]) break;
            arr[root] = arr[child];
            root = child;
        }
        arr[root] = val;
    }
}

kernel void afm_edge_inv_sort_buckets(
    device const uint* offsets      [[buffer(0)]],
    device uint*       edge_slots   [[buffer(1)]],
    constant AfmEdgeInvParamsGpu& p [[buffer(2)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    threadgroup uint tg_buf[256];
    const ulong E = ulong(p.N_q) * ulong(p.K);
    const ulong total_keys = ulong(p.B) * ulong(p.N_k);

    for (ulong row = ulong(tgid); row < total_keys; row += ulong(n_groups)) {
        const uint b = uint(row / ulong(p.N_k));
        const uint j = uint(row - ulong(b) * ulong(p.N_k));
        const ulong off_base = ulong(b) * ulong(p.N_k + 1u);
        const uint s = offsets[off_base + ulong(j)];
        const uint e = offsets[off_base + ulong(j + 1u)];
        const uint cnt = (e > s) ? (e - s) : 0u;
        if (cnt <= 1u) continue;

        device uint* bucket = edge_slots + ulong(b) * E + ulong(s);
        if (cnt <= 256u) {
            for (uint i = tid; i < cnt; i += 32u) {
                tg_buf[i] = bucket[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                // Insertion sort (typical cnt == K <= 64, ultra-fast).
                for (uint i = 1u; i < cnt; ++i) {
                    const uint key = tg_buf[i];
                    uint pos = i;
                    while (pos > 0u && tg_buf[pos - 1u] > key) {
                        tg_buf[pos] = tg_buf[pos - 1u];
                        --pos;
                    }
                    tg_buf[pos] = key;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < cnt; i += 32u) {
                bucket[i] = tg_buf[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (tid == 0u) {
            afm_edge_heapsort_u32(bucket, cnt);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Primitive 2a: Sparse K-neighbor Multi-Head Attention Forward
//    Grid: (min(B * N_q * H, 65535), 1, 1), TG: (32, 1, 1), TG mem: 0 B
// ---------------------------------------------------------------------------
kernel void afm_edge_attn_fwd(
    device const uint*  q        [[buffer(0)]],
    device const uint*  k        [[buffer(1)]],
    device const uint*  v        [[buffer(2)]],
    device const int*   nbr_idx  [[buffer(3)]],
    device const uint*  bias     [[buffer(4)]],
    device const float* nbr_mask [[buffer(5)]],
    device uint*        out      [[buffer(6)]],
    device float*       lse      [[buffer(7)]],
    constant AfmEdgeAttnParamsGpu& p [[buffer(8)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    const bool is_bf16   = (p.flags & kEdgeFlagBf16Io) != 0u;
    const bool has_bias  = (p.flags & kEdgeFlagHasEdgeBias) != 0u;
    const bool has_mask  = (p.flags & kEdgeFlagHasMask) != 0u;
    const bool write_lse = (p.write_flags & 1u) != 0u;

    const ulong D = ulong(p.D);
    const ulong H = ulong(p.H);
    const ulong K = ulong(p.K);
    const ulong HD = H * D;
    const ulong total_rows = ulong(p.B) * ulong(p.N_q) * H;

    for (ulong row = ulong(tgid); row < total_rows; row += ulong(n_groups)) {
        const ulong bi = row / H;
        const uint h = uint(row - bi * H);
        const uint b = uint(bi / ulong(p.N_q));
        const ulong k_batch_base = ulong(b) * ulong(p.N_k) * HD;
        const ulong q_base = bi * HD + ulong(h) * D;
        const ulong idx_base = bi * K;

        const float q0 = (tid < p.D) ? afm_edge_load(q, q_base + ulong(tid), is_bf16) : 0.0f;
        const float q1 = (tid + 32u < p.D) ? afm_edge_load(q, q_base + ulong(tid + 32u), is_bf16) : 0.0f;

        float m_val = -INFINITY;
        float d_val = 0.0f;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        bool has_any = false;

        for (uint m = 0u; m < p.K; ++m) {
            const ulong e_idx = idx_base + ulong(m);
            const int j_raw = nbr_idx[e_idx];
            const float nm = has_mask ? nbr_mask[e_idx] : 1.0f;
            if (!afm_edge_valid_idx_mask(j_raw, p.N_k, has_mask, nm)) continue;

            const ulong kv_base = k_batch_base + ulong(j_raw) * HD + ulong(h) * D;
            const float k0 = (tid < p.D) ? afm_edge_load(k, kv_base + ulong(tid), is_bf16) : 0.0f;
            const float k1 = (tid + 32u < p.D) ? afm_edge_load(k, kv_base + ulong(tid + 32u), is_bf16) : 0.0f;
            const float dot = simd_sum(q0 * k0 + q1 * k1);
            const float bv = has_bias ? afm_edge_load(bias, e_idx * H + ulong(h), is_bf16) : 0.0f;
            const float logit = p.scale * dot + bv;
            if (!isfinite(logit)) continue;

            const float v0 = (tid < p.D) ? afm_edge_load(v, kv_base + ulong(tid), is_bf16) : 0.0f;
            const float v1 = (tid + 32u < p.D) ? afm_edge_load(v, kv_base + ulong(tid + 32u), is_bf16) : 0.0f;

            if (!has_any) {
                m_val = logit;
                d_val = 1.0f;
                acc0 = v0;
                acc1 = v1;
                has_any = true;
            } else if (logit > m_val) {
                const float alpha = exp(m_val - logit);
                m_val = logit;
                d_val = d_val * alpha + 1.0f;
                acc0 = acc0 * alpha + v0;
                acc1 = acc1 * alpha + v1;
            } else {
                const float wt = exp(logit - m_val);
                d_val += wt;
                acc0 = fma(wt, v0, acc0);
                acc1 = fma(wt, v1, acc1);
            }
        }

        const float inv_d = (has_any && d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
        if (tid < p.D) {
            afm_edge_store(out, q_base + ulong(tid), has_any ? (acc0 * inv_d) : 0.0f, is_bf16);
        }
        if (tid + 32u < p.D) {
            afm_edge_store(out, q_base + ulong(tid + 32u), has_any ? (acc1 * inv_d) : 0.0f, is_bf16);
        }
        if (write_lse && tid == 0u) {
            lse[row] = (has_any && d_val > 0.0f) ? (m_val + log(d_val)) : 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Primitive 2b: Sparse K-neighbor Multi-Head Attention Backward
//    Pass 1: d_q, d_edge_bias, attn_buf[B, N_q, K, H], g_logits_buf[B, N_q, K, H]
//    Grid: (min(B * N_q * H, 65535), 1, 1), TG: (32, 1, 1), TG mem: 0 B
// ---------------------------------------------------------------------------
kernel void afm_edge_attn_bwd_prep(
    device const uint*  d_out        [[buffer(0)]],
    device const uint*  q            [[buffer(1)]],
    device const uint*  k            [[buffer(2)]],
    device const uint*  v            [[buffer(3)]],
    device const int*   nbr_idx      [[buffer(4)]],
    device const uint*  bias         [[buffer(5)]],
    device const float* nbr_mask     [[buffer(6)]],
    device const float* lse_in       [[buffer(7)]],
    device uint*        d_q          [[buffer(8)]],
    device uint*        d_bias       [[buffer(9)]],
    device float*       attn_buf     [[buffer(10)]],
    device float*       g_logits_buf [[buffer(11)]],
    constant AfmEdgeAttnParamsGpu& p [[buffer(12)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    const bool is_bf16   = (p.flags & kEdgeFlagBf16Io) != 0u;
    const bool has_bias  = (p.flags & kEdgeFlagHasEdgeBias) != 0u;
    const bool has_mask  = (p.flags & kEdgeFlagHasMask) != 0u;
    const bool write_dq  = (p.write_flags & 1u) != 0u;
    const bool write_kv  = (p.write_flags & 6u) != 0u;
    const bool write_db  = (p.write_flags & 8u) != 0u && has_bias;
    const bool has_lse   = (p.write_flags & 16u) != 0u;

    const ulong D = ulong(p.D);
    const ulong H = ulong(p.H);
    const ulong K = ulong(p.K);
    const ulong HD = H * D;
    const ulong total_rows = ulong(p.B) * ulong(p.N_q) * H;

    for (ulong row = ulong(tgid); row < total_rows; row += ulong(n_groups)) {
        const ulong bi = row / H;
        const uint h = uint(row - bi * H);
        const uint b = uint(bi / ulong(p.N_q));
        const ulong k_batch_base = ulong(b) * ulong(p.N_k) * HD;
        const ulong q_base = bi * HD + ulong(h) * D;
        const ulong idx_base = bi * K;

        const float q0 = (tid < p.D) ? afm_edge_load(q, q_base + ulong(tid), is_bf16) : 0.0f;
        const float q1 = (tid + 32u < p.D) ? afm_edge_load(q, q_base + ulong(tid + 32u), is_bf16) : 0.0f;
        const float go0 = (tid < p.D) ? afm_edge_load(d_out, q_base + ulong(tid), is_bf16) : 0.0f;
        const float go1 = (tid + 32u < p.D) ? afm_edge_load(d_out, q_base + ulong(tid + 32u), is_bf16) : 0.0f;

        // Per-thread cached slot quantities (m0 = tid, m1 = tid + 32; covers K <= 64).
        float lse_val = 0.0f;
        bool has_any = false;
        if (has_lse) {
            lse_val = lse_in[row];
        }

        // First scan: compute lse (if not provided) and check row validity.
        float m_val = -INFINITY;
        float d_val = 0.0f;
        for (uint m = 0u; m < p.K; ++m) {
            const ulong e_idx = idx_base + ulong(m);
            const int j_raw = nbr_idx[e_idx];
            const float nm = has_mask ? nbr_mask[e_idx] : 1.0f;
            if (!afm_edge_valid_idx_mask(j_raw, p.N_k, has_mask, nm)) continue;
            const ulong kv_base = k_batch_base + ulong(j_raw) * HD + ulong(h) * D;
            const float k0 = (tid < p.D) ? afm_edge_load(k, kv_base + ulong(tid), is_bf16) : 0.0f;
            const float k1 = (tid + 32u < p.D) ? afm_edge_load(k, kv_base + ulong(tid + 32u), is_bf16) : 0.0f;
            const float dot = simd_sum(q0 * k0 + q1 * k1);
            const float bv = has_bias ? afm_edge_load(bias, e_idx * H + ulong(h), is_bf16) : 0.0f;
            const float logit = p.scale * dot + bv;
            if (!isfinite(logit)) continue;
            if (!has_lse) {
                if (!has_any) {
                    m_val = logit;
                    d_val = 1.0f;
                } else if (logit > m_val) {
                    d_val = d_val * exp(m_val - logit) + 1.0f;
                    m_val = logit;
                } else {
                    d_val += exp(logit - m_val);
                }
            }
            has_any = true;
        }
        if (!has_lse && has_any && d_val > 0.0f) {
            lse_val = m_val + log(d_val);
        }
        const bool row_valid = has_any && isfinite(lse_val);

        if (!row_valid) {
            if (write_dq) {
                if (tid < p.D) afm_edge_store(d_q, q_base + ulong(tid), 0.0f, is_bf16);
                if (tid + 32u < p.D) afm_edge_store(d_q, q_base + ulong(tid + 32u), 0.0f, is_bf16);
            }
            if (write_db || write_kv) {
                for (uint m = tid; m < p.K; m += 32u) {
                    const ulong eh = (idx_base + ulong(m)) * H + ulong(h);
                    if (write_db) afm_edge_store(d_bias, eh, 0.0f, is_bf16);
                    if (write_kv) {
                        attn_buf[eh] = 0.0f;
                        g_logits_buf[eh] = 0.0f;
                    }
                }
            }
            continue;
        }

        // Second scan: attn[m], g_attn[m], dot_ga = sum_m attn[m] * g_attn[m].
        float reg_attn[2] = {0.0f, 0.0f};
        float reg_ga[2]   = {0.0f, 0.0f};
        uint  reg_ok[2]   = {0u, 0u};
        float dot_ga = 0.0f;

        for (uint m = 0u; m < p.K; ++m) {
            const ulong e_idx = idx_base + ulong(m);
            const int j_raw = nbr_idx[e_idx];
            const float nm = has_mask ? nbr_mask[e_idx] : 1.0f;
            if (!afm_edge_valid_idx_mask(j_raw, p.N_k, has_mask, nm)) continue;
            const ulong kv_base = k_batch_base + ulong(j_raw) * HD + ulong(h) * D;
            const float k0 = (tid < p.D) ? afm_edge_load(k, kv_base + ulong(tid), is_bf16) : 0.0f;
            const float k1 = (tid + 32u < p.D) ? afm_edge_load(k, kv_base + ulong(tid + 32u), is_bf16) : 0.0f;
            const float dot = simd_sum(q0 * k0 + q1 * k1);
            const float bv = has_bias ? afm_edge_load(bias, e_idx * H + ulong(h), is_bf16) : 0.0f;
            const float logit = p.scale * dot + bv;
            if (!isfinite(logit)) continue;

            const float v0 = (tid < p.D) ? afm_edge_load(v, kv_base + ulong(tid), is_bf16) : 0.0f;
            const float v1 = (tid + 32u < p.D) ? afm_edge_load(v, kv_base + ulong(tid + 32u), is_bf16) : 0.0f;
            const float ga = simd_sum(go0 * v0 + go1 * v1);
            const float a = exp(logit - lse_val);
            dot_ga = fma(a, ga, dot_ga);
            if (tid == m) {
                reg_attn[0] = a; reg_ga[0] = ga; reg_ok[0] = 1u;
            } else if (tid + 32u == m) {
                reg_attn[1] = a; reg_ga[1] = ga; reg_ok[1] = 1u;
            }
        }

        // Third step: store d_bias / attn_buf / g_logits_buf and accumulate d_q.
        float dq0 = 0.0f;
        float dq1 = 0.0f;
        for (uint qslot = 0u; qslot < 2u; ++qslot) {
            const uint m = tid + qslot * 32u;
            if (m < p.K) {
                const ulong eh = (idx_base + ulong(m)) * H + ulong(h);
                const float a = (reg_ok[qslot] != 0u) ? reg_attn[qslot] : 0.0f;
                const float gl = (reg_ok[qslot] != 0u) ? (a * (reg_ga[qslot] - dot_ga)) : 0.0f;
                if (write_db) afm_edge_store(d_bias, eh, gl, is_bf16);
                if (write_kv) {
                    attn_buf[eh] = a;
                    g_logits_buf[eh] = gl;
                }
            }
        }

        if (write_dq) {
            for (uint m = 0u; m < p.K; ++m) {
                const ushort src_lane = ushort(m & 31u);
                const uint qslot = m >> 5u;
                const uint ok = simd_broadcast(reg_ok[qslot], src_lane);
                if (ok == 0u) continue;
                const float a = simd_broadcast(reg_attn[qslot], src_lane);
                const float ga = simd_broadcast(reg_ga[qslot], src_lane);
                const float s_gl = p.scale * (a * (ga - dot_ga));
                const ulong e_idx = idx_base + ulong(m);
                const int j_raw = nbr_idx[e_idx];
                if (j_raw < 0 || uint(j_raw) >= p.N_k) continue;
                const ulong kv_base = k_batch_base + ulong(j_raw) * HD + ulong(h) * D;
                if (tid < p.D) dq0 = fma(s_gl, afm_edge_load(k, kv_base + ulong(tid), is_bf16), dq0);
                if (tid + 32u < p.D) dq1 = fma(s_gl, afm_edge_load(k, kv_base + ulong(tid + 32u), is_bf16), dq1);
            }
            if (tid < p.D) afm_edge_store(d_q, q_base + ulong(tid), dq0, is_bf16);
            if (tid + 32u < p.D) afm_edge_store(d_q, q_base + ulong(tid + 32u), dq1, is_bf16);
        }
    }
}

// Pass 2: Deterministic zero-atomic inverted-CSR gather for d_k and d_v
// Grid: (min(B * N_k * H, 65535), 1, 1), TG: (32, 1, 1), TG mem: 0 B
kernel void afm_edge_attn_bwd_kv(
    device const uint*  d_out        [[buffer(0)]],
    device const uint*  q            [[buffer(1)]],
    device const float* attn_buf     [[buffer(2)]],
    device const float* g_logits_buf [[buffer(3)]],
    device const uint*  offsets      [[buffer(4)]],
    device const uint*  edge_slots   [[buffer(5)]],
    device uint*        d_k          [[buffer(6)]],
    device uint*        d_v          [[buffer(7)]],
    constant AfmEdgeAttnParamsGpu& p [[buffer(8)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    const bool is_bf16  = (p.flags & kEdgeFlagBf16Io) != 0u;
    const bool write_dk = (p.write_flags & 2u) != 0u;
    const bool write_dv = (p.write_flags & 4u) != 0u;

    const ulong D = ulong(p.D);
    const ulong H = ulong(p.H);
    const ulong K = ulong(p.K);
    const ulong HD = H * D;
    const ulong E = ulong(p.N_q) * K;
    const ulong total_rows = ulong(p.B) * ulong(p.N_k) * H;

    for (ulong row = ulong(tgid); row < total_rows; row += ulong(n_groups)) {
        const ulong bj = row / H;
        const uint h = uint(row - bj * H);
        const uint b = uint(bj / ulong(p.N_k));
        const uint j = uint(bj - ulong(b) * ulong(p.N_k));

        const ulong off_base = ulong(b) * ulong(p.N_k + 1u);
        const uint s = offsets[off_base + ulong(j)];
        const uint end = offsets[off_base + ulong(j + 1u)];
        const ulong q_batch_base = ulong(b) * ulong(p.N_q) * HD;
        const ulong e_batch_base = ulong(b) * E;

        float dk0 = 0.0f, dk1 = 0.0f;
        float dv0 = 0.0f, dv1 = 0.0f;
        for (uint pos = s; pos < end; ++pos) {
            const uint e = edge_slots[e_batch_base + ulong(pos)];
            const uint i = e / p.K;
            const ulong eh = (e_batch_base + ulong(e)) * H + ulong(h);
            const ulong qi_base = q_batch_base + ulong(i) * HD + ulong(h) * D;
            if (write_dk) {
                const float gl = g_logits_buf[eh];
                if (gl != 0.0f) {
                    const float s_gl = p.scale * gl;
                    if (tid < p.D) dk0 = fma(s_gl, afm_edge_load(q, qi_base + ulong(tid), is_bf16), dk0);
                    if (tid + 32u < p.D) dk1 = fma(s_gl, afm_edge_load(q, qi_base + ulong(tid + 32u), is_bf16), dk1);
                }
            }
            if (write_dv) {
                const float a = attn_buf[eh];
                if (a != 0.0f) {
                    if (tid < p.D) dv0 = fma(a, afm_edge_load(d_out, qi_base + ulong(tid), is_bf16), dv0);
                    if (tid + 32u < p.D) dv1 = fma(a, afm_edge_load(d_out, qi_base + ulong(tid + 32u), is_bf16), dv1);
                }
            }
        }
        const ulong dst_base = bj * HD + ulong(h) * D;
        if (write_dk) {
            if (tid < p.D) afm_edge_store(d_k, dst_base + ulong(tid), dk0, is_bf16);
            if (tid + 32u < p.D) afm_edge_store(d_k, dst_base + ulong(tid + 32u), dk1, is_bf16);
        }
        if (write_dv) {
            if (tid < p.D) afm_edge_store(d_v, dst_base + ulong(tid), dv0, is_bf16);
            if (tid + 32u < p.D) afm_edge_store(d_v, dst_base + ulong(tid + 32u), dv1, is_bf16);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Primitive 3a: Sparse Message Reduce Forward (SUM / MEAN / MAX)
//    Grid: (min(B * N_q, 65535), 1, 1), TG: (128, 1, 1), TG mem: 580 B
// ---------------------------------------------------------------------------
kernel void afm_edge_reduce_fwd(
    device const uint*  src_nodes  [[buffer(0)]],
    device const int*   nbr_idx    [[buffer(1)]],
    device const uint*  edge_feat  [[buffer(2)]],
    device const uint*  gate       [[buffer(3)]],
    device const float* nbr_mask   [[buffer(4)]],
    device uint*        out        [[buffer(5)]],
    device int*         argmax_idx [[buffer(6)]],
    constant AfmEdgeReduceParamsGpu& p [[buffer(7)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    threadgroup int   tg_idx[64];
    threadgroup float tg_w[64];
    threadgroup uchar tg_ok[64];
    threadgroup float tg_wsum;

    const bool is_bf16   = (p.flags & kEdgeFlagBf16Io) != 0u;
    const bool has_mask  = (p.flags & kEdgeFlagHasMask) != 0u;
    const bool has_edge  = (p.flags & kEdgeFlagHasEdgeFeat) != 0u;
    const bool has_gate  = (p.flags & kEdgeFlagHasGate) != 0u;
    const bool gate_sig  = (p.flags & kEdgeFlagGateSigmoid) != 0u;
    const bool write_am  = (p.write_flags & 1u) != 0u && (p.reduce_op == kEdgeReduceMax);

    const ulong C = ulong(p.C);
    const ulong K = ulong(p.K);
    const ulong total_rows = ulong(p.B) * ulong(p.N_q);

    for (ulong row = ulong(tgid); row < total_rows; row += ulong(n_groups)) {
        const uint b = uint(row / ulong(p.N_q));
        const ulong src_batch = ulong(b) * ulong(p.N_k) * C;
        const ulong idx_base = row * K;

        if (tid < p.K) {
            const int j_raw = nbr_idx[idx_base + ulong(tid)];
            const float nm = has_mask ? nbr_mask[idx_base + ulong(tid)] : 1.0f;
            const bool ok = afm_edge_valid_idx_mask(j_raw, p.N_k, has_mask, nm);
            tg_idx[tid] = ok ? j_raw : 0;
            tg_w[tid]   = ok ? nm : 0.0f;
            tg_ok[tid]  = ok ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float ws = 0.0f;
            for (uint m = 0u; m < p.K; ++m) ws += tg_w[m];
            tg_wsum = ws;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float denom = max(tg_wsum, 1.0f);
        for (uint c = tid; c < p.C; c += 128u) {
            float acc = 0.0f;
            float best = 0.0f;
            int win = -1;
            bool has_any = false;
            for (uint m = 0u; m < p.K; ++m) {
                if (tg_ok[m] == 0u) continue;
                const uint j = uint(tg_idx[m]);
                const ulong ec = (idx_base + ulong(m)) * C + ulong(c);
                float base = afm_edge_load(src_nodes, src_batch + ulong(j) * C + ulong(c), is_bf16);
                if (has_edge) base += afm_edge_load(edge_feat, ec, is_bf16);
                float g = 1.0f;
                if (has_gate) {
                    const float gv = afm_edge_load(gate, ec, is_bf16);
                    g = gate_sig ? afm_edge_sigmoid(gv) : gv;
                }
                const float msg = base * g;
                if (p.reduce_op == kEdgeReduceMax) {
                    if (!has_any || msg > best) {
                        best = msg;
                        win = int(m);
                    }
                } else {
                    acc += msg;
                }
                has_any = true;
            }
            const ulong out_idx = row * C + ulong(c);
            if (p.reduce_op == kEdgeReduceSum) {
                afm_edge_store(out, out_idx, has_any ? acc : 0.0f, is_bf16);
            } else if (p.reduce_op == kEdgeReduceMean) {
                afm_edge_store(out, out_idx, has_any ? (acc / denom) : 0.0f, is_bf16);
            } else {
                afm_edge_store(out, out_idx, has_any ? best : 0.0f, is_bf16);
                if (write_am) argmax_idx[out_idx] = has_any ? win : -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 6. Primitive 3b: Sparse Message Reduce Backward (deterministic, zero float atomics)
//    Pass 1: d_edge_feat, d_gate, optional w_sum_buf[B, N_q] and win_buf[B, N_q, C]
//    Grid: (min(B * N_q, 65535), 1, 1), TG: (128, 1, 1), TG mem: 580 B
// ---------------------------------------------------------------------------
kernel void afm_edge_reduce_bwd_edge(
    device const uint*  d_out      [[buffer(0)]],
    device const uint*  src_nodes  [[buffer(1)]],
    device const int*   nbr_idx    [[buffer(2)]],
    device const uint*  edge_feat  [[buffer(3)]],
    device const uint*  gate       [[buffer(4)]],
    device const float* nbr_mask   [[buffer(5)]],
    device const int*   argmax_in  [[buffer(6)]],
    device uint*        d_edge     [[buffer(7)]],
    device uint*        d_gate     [[buffer(8)]],
    device float*       w_sum_buf  [[buffer(9)]],
    device int*         win_buf    [[buffer(10)]],
    constant AfmEdgeReduceParamsGpu& p [[buffer(11)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    threadgroup int   tg_idx[64];
    threadgroup float tg_w[64];
    threadgroup uchar tg_ok[64];
    threadgroup float tg_wsum;

    const bool is_bf16    = (p.flags & kEdgeFlagBf16Io) != 0u;
    const bool has_mask   = (p.flags & kEdgeFlagHasMask) != 0u;
    const bool has_edge   = (p.flags & kEdgeFlagHasEdgeFeat) != 0u;
    const bool has_gate   = (p.flags & kEdgeFlagHasGate) != 0u;
    const bool gate_sig   = (p.flags & kEdgeFlagGateSigmoid) != 0u;
    const bool write_ds   = (p.write_flags & 1u) != 0u;
    const bool write_de   = (p.write_flags & 2u) != 0u && has_edge;
    const bool write_dg   = (p.write_flags & 4u) != 0u && has_gate;
    const bool has_argmax = (p.write_flags & 8u) != 0u;
    const bool need_base  = write_dg || (p.reduce_op == kEdgeReduceMax && !has_argmax);

    const ulong C = ulong(p.C);
    const ulong K = ulong(p.K);
    const ulong total_rows = ulong(p.B) * ulong(p.N_q);

    for (ulong row = ulong(tgid); row < total_rows; row += ulong(n_groups)) {
        const uint b = uint(row / ulong(p.N_q));
        const ulong src_batch = ulong(b) * ulong(p.N_k) * C;
        const ulong idx_base = row * K;

        if (tid < p.K) {
            const int j_raw = nbr_idx[idx_base + ulong(tid)];
            const float nm = has_mask ? nbr_mask[idx_base + ulong(tid)] : 1.0f;
            const bool ok = afm_edge_valid_idx_mask(j_raw, p.N_k, has_mask, nm);
            tg_idx[tid] = ok ? j_raw : 0;
            tg_w[tid]   = ok ? nm : 0.0f;
            tg_ok[tid]  = ok ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float ws = 0.0f;
            for (uint m = 0u; m < p.K; ++m) ws += tg_w[m];
            tg_wsum = ws;
            if (write_ds && p.reduce_op == kEdgeReduceMean) {
                w_sum_buf[row] = ws;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float denom = max(tg_wsum, 1.0f);
        for (uint c = tid; c < p.C; c += 128u) {
            const ulong out_idx = row * C + ulong(c);
            const float go = afm_edge_load(d_out, out_idx, is_bf16);

            int win = -1;
            if (p.reduce_op == kEdgeReduceMax) {
                if (has_argmax) {
                    const int w_raw = argmax_in[out_idx];
                    win = (w_raw >= 0 && uint(w_raw) < p.K && tg_ok[w_raw] != 0u) ? w_raw : -1;
                } else {
                    float best = 0.0f;
                    bool has_any = false;
                    for (uint m = 0u; m < p.K; ++m) {
                        if (tg_ok[m] == 0u) continue;
                        const uint j = uint(tg_idx[m]);
                        const ulong ec = (idx_base + ulong(m)) * C + ulong(c);
                        float base = afm_edge_load(src_nodes, src_batch + ulong(j) * C + ulong(c), is_bf16);
                        if (has_edge) base += afm_edge_load(edge_feat, ec, is_bf16);
                        float g = 1.0f;
                        if (has_gate) {
                            const float gv = afm_edge_load(gate, ec, is_bf16);
                            g = gate_sig ? afm_edge_sigmoid(gv) : gv;
                        }
                        const float msg = base * g;
                        if (!has_any || msg > best) {
                            best = msg;
                            win = int(m);
                        }
                        has_any = true;
                    }
                    if (!has_any) win = -1;
                }
                if (write_ds) win_buf[out_idx] = win;
            }

            if (write_de || write_dg) {
                for (uint m = 0u; m < p.K; ++m) {
                    const ulong ec = (idx_base + ulong(m)) * C + ulong(c);
                    if (tg_ok[m] == 0u) {
                        if (write_de) afm_edge_store(d_edge, ec, 0.0f, is_bf16);
                        if (write_dg) afm_edge_store(d_gate, ec, 0.0f, is_bf16);
                        continue;
                    }
                    float d_msg = go;
                    if (p.reduce_op == kEdgeReduceMean) {
                        d_msg = go / denom;
                    } else if (p.reduce_op == kEdgeReduceMax) {
                        d_msg = (int(m) == win) ? go : 0.0f;
                    }
                    float g_eff = 1.0f;
                    if (has_gate) {
                        const float gv = afm_edge_load(gate, ec, is_bf16);
                        g_eff = gate_sig ? afm_edge_sigmoid(gv) : gv;
                    }
                    if (write_de) {
                        afm_edge_store(d_edge, ec, d_msg * g_eff, is_bf16);
                    }
                    if (write_dg && need_base) {
                        const uint j = uint(tg_idx[m]);
                        float base = afm_edge_load(src_nodes, src_batch + ulong(j) * C + ulong(c), is_bf16);
                        if (has_edge) base += afm_edge_load(edge_feat, ec, is_bf16);
                        float dg = d_msg * base;
                        if (gate_sig) dg *= g_eff * (1.0f - g_eff);
                        afm_edge_store(d_gate, ec, dg, is_bf16);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pass 2: Deterministic zero-atomic inverted-CSR gather for d_src_nodes
// Grid: (min(B * N_k, 65535), 1, 1), TG: (128, 1, 1), TG mem: 0 B
kernel void afm_edge_reduce_bwd_src(
    device const uint*  d_out       [[buffer(0)]],
    device const uint*  gate        [[buffer(1)]],
    device const float* w_sum_buf   [[buffer(2)]],
    device const int*   win_buf     [[buffer(3)]],
    device const uint*  offsets     [[buffer(4)]],
    device const uint*  edge_slots  [[buffer(5)]],
    device uint*        d_src_nodes [[buffer(6)]],
    constant AfmEdgeReduceParamsGpu& p [[buffer(7)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_groups [[threadgroups_per_grid]])
{
    const bool is_bf16  = (p.flags & kEdgeFlagBf16Io) != 0u;
    const bool has_gate = (p.flags & kEdgeFlagHasGate) != 0u;
    const bool gate_sig = (p.flags & kEdgeFlagGateSigmoid) != 0u;

    const ulong C = ulong(p.C);
    const ulong E = ulong(p.N_q) * ulong(p.K);
    const ulong total_keys = ulong(p.B) * ulong(p.N_k);

    for (ulong row = ulong(tgid); row < total_keys; row += ulong(n_groups)) {
        const uint b = uint(row / ulong(p.N_k));
        const uint j = uint(row - ulong(b) * ulong(p.N_k));
        const ulong off_base = ulong(b) * ulong(p.N_k + 1u);
        const uint s = offsets[off_base + ulong(j)];
        const uint end = offsets[off_base + ulong(j + 1u)];
        const ulong e_batch_base = ulong(b) * E;
        const ulong q_batch_base = ulong(b) * ulong(p.N_q);

        for (uint c = tid; c < p.C; c += 128u) {
            float acc = 0.0f;
            for (uint pos = s; pos < end; ++pos) {
                const uint e = edge_slots[e_batch_base + ulong(pos)];
                const uint i = e / p.K;
                const uint m = e - i * p.K;
                const ulong qi = q_batch_base + ulong(i);
                const ulong qic = qi * C + ulong(c);
                const float go = afm_edge_load(d_out, qic, is_bf16);

                float d_msg = go;
                if (p.reduce_op == kEdgeReduceMean) {
                    d_msg = go / max(w_sum_buf[qi], 1.0f);
                } else if (p.reduce_op == kEdgeReduceMax) {
                    d_msg = (win_buf[qic] == int(m)) ? go : 0.0f;
                }
                if (d_msg != 0.0f) {
                    float g_eff = 1.0f;
                    if (has_gate) {
                        const ulong ec = (e_batch_base + ulong(e)) * C + ulong(c);
                        const float gv = afm_edge_load(gate, ec, is_bf16);
                        g_eff = gate_sig ? afm_edge_sigmoid(gv) : gv;
                    }
                    acc = fma(d_msg, g_eff, acc);
                }
            }
            afm_edge_store(d_src_nodes, row * C + ulong(c), acc, is_bf16);
        }
    }
}
