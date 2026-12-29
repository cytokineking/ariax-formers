// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0
// Isolated device TU for Hopper sm_90a compact small-L TriangleMultiplication (L in [128, 256], L % 8 == 0).
// Conforms to frozen Tc2TriMulFwdArgs / Tc2TriMulBwdArgs ABI (zero cudaMalloc, CMDBUF=1 capture-safe).
#include "trimul_sm90a_small.cuh"

#include "tc2_arch_ops.h"
#include "tc2_tape_abi.h"
#include "tc2_trunk_abi.h"
#include "tc2_weights_abi.h"

namespace tc2::sm90a_short {
namespace {

inline uint64_t align_up_256(uint64_t x) noexcept {
  return (x + 255ULL) & ~255ULL;
}

struct TmSm90Weights {
  const tm::bf* w1;
  const tm::bf* wt5;
  const tm::bf* wo;
  const tm::bf* wgo;
  const float* bg_bias;
  const float* bp_bias;
  const float* bo_bias;
  const float* bgo_bias;
  const float* gi;
  const float* bi;
  const float* go;
  const float* bo_ln;
};

// Matches tc2_tape_planner.cpp SM90A TriMul sublayer layout (exact layout kind & byte size).
inline bool unpack_weights(const Tc2ExecContext* ctx, const Tc2SublayerWeightDesc* wdesc, TmSm90Weights* out) {
  if (!ctx || !ctx->weight_slab_base || !wdesc || !out) return false;
  if (wdesc->layout_kind != TC2_WLAYOUT_SM90_TRIMUL_BF16) return false;
  const uint8_t* base = static_cast<const uint8_t*>(ctx->weight_slab_base) + wdesc->offset;
  uint64_t off = 0;
  auto take = [&](uint64_t bytes) -> const void* {
    const void* p = base + off;
    off += align_up_256(bytes);
    return p;
  };
  out->w1 = static_cast<const tm::bf*>(take(512ULL * 128ULL * 2ULL));
  out->wt5 = static_cast<const tm::bf*>(take(5ULL * 128ULL * 128ULL * 2ULL));
  out->wo = static_cast<const tm::bf*>(take(128ULL * 128ULL * 2ULL));
  out->wgo = static_cast<const tm::bf*>(take(128ULL * 128ULL * 2ULL));
  out->bg_bias = static_cast<const float*>(take(256ULL * 4ULL));
  out->bp_bias = static_cast<const float*>(take(256ULL * 4ULL));
  out->bo_bias = static_cast<const float*>(take(128ULL * 4ULL));
  out->bgo_bias = static_cast<const float*>(take(128ULL * 4ULL));
  out->gi = static_cast<const float*>(take(128ULL * 4ULL));
  out->bi = static_cast<const float*>(take(128ULL * 4ULL));
  out->go = static_cast<const float*>(take(128ULL * 4ULL));
  out->bo_ln = static_cast<const float*>(take(128ULL * 4ULL));
  return wdesc->bytes == off;
}

inline bool slice_in_bounds(const Tc2ExecContext* ctx, const Tc2TapeSlice& sl, uint64_t need) noexcept {
  return ctx && ctx->tape_base && sl.offset <= ctx->tape_bytes && need <= sl.bytes &&
         sl.bytes <= ctx->tape_bytes - sl.offset;
}

inline bool pair_view_ok(const Tc2TensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && v.dtype == TC2_DTYPE_BF16 && v.rows >= T && v.cols == 128ULL && v.ld == 128ULL;
}

inline bool pair_view_ok(const Tc2ConstTensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && v.dtype == TC2_DTYPE_BF16 && v.rows >= T && v.cols == 128ULL && v.ld == 128ULL;
}

inline bool ranges_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa <= pb) return static_cast<uint64_t>(pb - pa) < a_bytes;
  return static_cast<uint64_t>(pa - pb) < b_bytes;
}

struct Bump {
  uint8_t* ptr;
  uint64_t off;
  uint64_t cap;
  void* alloc(uint64_t bytes) {
    const uint64_t a = align_up_256(bytes);
    if (off + a > cap) return nullptr;
    void* p = ptr + off;
    off += a;
    return p;
  }
};

}  // namespace

cudaError_t warmup_trimul_small(cudaStream_t stream) {
  using namespace tm;
  cudaError_t e = ensure_smem(tm_small_k1<true>, k1::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_k1<false>, k1::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_contract_wgmma64<0, 0, false>, ct::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_contract_wgmma64<1, 1, false>, ct::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_contract_wgmma64<0, 1, true>, ct::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_contract_wgmma64<0, 0, true>, ct::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_k3<false, false>, k3::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_k3<false, true>, k3::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_k3<true, false>, k3::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_k3<true, true>, k3::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_b1<false>, b1::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_b1<true>, b1::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_b7_final<false, false, false>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_b7_final<true, false, false>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_b7_final<false, true, false>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_b7_final<true, true, false>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_b7_final<false, false, true>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_b7_final<true, false, true>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_small_b7_final<false, true, true>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  return ensure_smem(tm_small_b7_final<true, true, true>, b7f::SMEM, stream);
}

Tc2Status launch_trimul_small_fwd_raw(
    int L, float eps_in, float eps_out, int outgoing, bool add_res, bool save_for_bwd,
    const tm::bf* z, const uint8_t* mask_u8, const TmSm90Weights& w,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    tm::bf* planes_buf, tm::bf* tri_buf, tm::bf* xn_buf,
    tm::bf* out, cudaStream_t stream) {
  using namespace tm;
  if (L < 128 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!z || !out || !planes_buf || !tri_buf) return TC2_ERR_INVALID_ARG;
  if (save_for_bwd && !xn_buf) return TC2_ERR_INVALID_ARG;
  const bool has_drop = (keep_u8 != nullptr);
  const int T = L * L;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t t64 = static_cast<uint64_t>(T);

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const int sms = sm_count(dev);

  // 1. K1 (flat T = L*L, 64 tok/CTA, parameterized eps_in).
  CUtensorMap tm_z{}, tm_w1{};
  if (!make_map<2>(&tm_z, z, {128ULL, t64}, {256ULL}, {64, 64}, "tm_k1_z") ||
      !make_map<2>(&tm_w1, w.w1, {128ULL, 512ULL}, {256ULL}, {64, 64}, "tm_k1_w")) {
    return TC2_ERR_INVALID_ARG;
  }
  const int ntiles_tok = T / 64;
  const int grid_k1 = std::min(ntiles_tok, sms * 2);
  if (save_for_bwd) {
    if (ensure_smem(tm_small_k1<true>, k1::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
    tm_small_k1<true><<<grid_k1, k1::NTHR, k1::SMEM, stream>>>(
        L, T, ntiles_tok, eps_in, tm_z, tm_w1, mask_u8, w.gi, w.bi, w.bg_bias, w.bp_bias, planes_buf, xn_buf);
  } else {
    if (ensure_smem(tm_small_k1<false>, k1::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
    tm_small_k1<false><<<grid_k1, k1::NTHR, k1::SMEM, stream>>>(
        L, T, ntiles_tok, eps_in, tm_z, tm_w1, mask_u8, w.gi, w.bi, w.bg_bias, w.bp_bias, planes_buf, nullptr);
  }
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  // 2. Compact 64x64 persistent WGMMA+TMA contraction on exact unpadded [128, L, L] planes.
  const bf* A = planes_buf;
  const bf* B = planes_buf + 128ULL * t64;
  CUtensorMap ma{}, mb{}, mdummy{};
  if (!make_map<3>(&ma, A, {l64, l64, 128ULL}, {l64 * 2ULL, t64 * 2ULL}, {64, 64, 1}, "tm_ct_a") ||
      !make_map<3>(&mb, B, {l64, l64, 128ULL}, {l64 * 2ULL, t64 * 2ULL}, {64, 64, 1}, "tm_ct_b")) {
    return TC2_ERR_INVALID_ARG;
  }
  mdummy = ma;
  const int mt = (L + 63) / 64, nt = (L + 63) / 64;
  const int ntiles_ct = 128 * mt * nt;
  const int grid_ct = std::min(ntiles_ct, sms * 2);
  if (outgoing) {
    if (ensure_smem(tm_small_contract_wgmma64<0, 0, false>, ct::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
    tm_small_contract_wgmma64<0, 0, false><<<grid_ct, ct::NTHR, ct::SMEM, stream>>>(
        L, T, mt, nt, ntiles_ct, ma, mb, mdummy, mdummy, tri_buf, nullptr);
  } else {
    // W3A-1's slab pre-swaps incoming halves (A=right_proj_act, B=left_proj_act),
    // so A^T @ B = sum_k R[k,i]*L[k,j] matches AF2 equation 'kjc,kic->ijc'.
    if (ensure_smem(tm_small_contract_wgmma64<1, 1, false>, ct::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
    tm_small_contract_wgmma64<1, 1, false><<<grid_ct, ct::NTHR, ct::SMEM, stream>>>(
        L, T, mt, nt, ntiles_ct, ma, mb, mdummy, mdummy, tri_buf, nullptr);
  }
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  // 3. K3 (flat T = L*L, wo+wgo resident, distinct eps_in/eps_out, exact T15 keep_u8 dropout).
  CUtensorMap tm_wo{}, tm_wg{};
  if (!make_map<2>(&tm_wo, w.wo, {128ULL, 128ULL}, {256ULL}, {64, 128}, "tm_k3_wo") ||
      !make_map<2>(&tm_wg, w.wgo, {128ULL, 128ULL}, {256ULL}, {64, 128}, "tm_k3_wg")) {
    return TC2_ERR_INVALID_ARG;
  }
  auto run_k3 = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, k3::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<grid_k1, k3::NTHR, k3::SMEM, stream>>>(
        L, T, ntiles_tok, eps_in, eps_out, tm_wo, tm_wg, tm_z, tri_buf, mask_u8,
        w.gi, w.bi, w.go, w.bo_ln, w.bo_bias, w.bgo_bias, keep_u8, keep_rate_ptr, out);
    return cudaGetLastError();
  };
  cudaError_t e = add_res
                      ? (has_drop ? run_k3(tm_small_k3<true, true>) : run_k3(tm_small_k3<true, false>))
                      : (has_drop ? run_k3(tm_small_k3<false, true>) : run_k3(tm_small_k3<false, false>));
  return (e == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status launch_trimul_small_bwd_raw(
    int L, float eps_in, float eps_out, int outgoing, bool add_res, bool add_dz, bool preserve_fp32_res,
    const tm::bf* x, const tm::bf* dy, const uint8_t* mask_u8, const TmSm90Weights& w,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const tm::bf* planes_buf, const tm::bf* tri_buf, const tm::bf* xn_buf,
    tm::bf* dg_ws, tm::bf* dt_ws, tm::bf* dl_ws, tm::bf* dr_ws,
    tm::bf* dx_out, cudaStream_t stream) {
  using namespace tm;
  if (L < 128 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!x || !dy || !dx_out || !planes_buf || !tri_buf || !xn_buf || !dg_ws || !dt_ws || !dl_ws || !dr_ws) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool has_drop = (keep_u8 != nullptr);
  const int T = L * L;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t t64 = static_cast<uint64_t>(T);

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const int sms = sm_count(dev);

  const int ntiles_tok = T / 64;
  const int grid_tok = std::min(ntiles_tok, sms * 2);

  // 1. B1 (parameterized eps_out, exact T15 keep_u8 dropout, dW-stripped).
  CUtensorMap tm_wo{}, tm_wg{};
  if (!make_map<2>(&tm_wo, w.wo, {128ULL, 128ULL}, {256ULL}, {64, 128}, "tm_b1_wo") ||
      !make_map<2>(&tm_wg, w.wgo, {128ULL, 128ULL}, {256ULL}, {64, 128}, "tm_b1_wg")) {
    return TC2_ERR_INVALID_ARG;
  }
  if (has_drop) {
    if (ensure_smem(tm_small_b1<true>, b1::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
    tm_small_b1<true><<<grid_tok, b1::NTHR, b1::SMEM, stream>>>(
        L, T, ntiles_tok, eps_out, tm_wo, tm_wg, xn_buf, tri_buf, dy,
        w.go, w.bo_ln, w.bo_bias, w.bgo_bias, mask_u8, keep_u8, keep_rate_ptr, dg_ws, dt_ws);
  } else {
    if (ensure_smem(tm_small_b1<false>, b1::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
    tm_small_b1<false><<<grid_tok, b1::NTHR, b1::SMEM, stream>>>(
        L, T, ntiles_tok, eps_out, tm_wo, tm_wg, xn_buf, tri_buf, dy,
        w.go, w.bo_ln, w.bo_bias, w.bgo_bias, mask_u8, nullptr, nullptr, dg_ws, dt_ws);
  }
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  // 2. Fused compact dL + dR backward contraction pair (1 launch, exact unpadded L!).
  const bf* A = planes_buf;
  const bf* B = planes_buf + 128ULL * t64;
  CUtensorMap mdt{}, ma{}, mb{};
  if (!make_map<3>(&mdt, dt_ws, {l64, l64, 128ULL}, {l64 * 2ULL, t64 * 2ULL}, {64, 64, 1}, "tm_bc_dt") ||
      !make_map<3>(&ma, A, {l64, l64, 128ULL}, {l64 * 2ULL, t64 * 2ULL}, {64, 64, 1}, "tm_bc_a") ||
      !make_map<3>(&mb, B, {l64, l64, 128ULL}, {l64 * 2ULL, t64 * 2ULL}, {64, 64, 1}, "tm_bc_b")) {
    return TC2_ERR_INVALID_ARG;
  }
  const int mt = (L + 63) / 64, nt = (L + 63) / 64;
  const int ntiles_ct = 128 * mt * nt;
  const int grid_ct = std::min(2 * ntiles_ct, sms * 2);
  if (outgoing) {
    // dL = dT @ B (TA=0, TB=1), dR = dT^T @ A (TA=1, TB=1)
    if (ensure_smem(tm_small_contract_wgmma64<0, 1, true>, ct::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
    tm_small_contract_wgmma64<0, 1, true><<<grid_ct, ct::NTHR, ct::SMEM, stream>>>(
        L, T, mt, nt, ntiles_ct, mdt, mb, mdt, ma, dl_ws, dr_ws);
  } else {
    // Pre-swapped incoming (A=right_proj_act, B=left_proj_act, tri = A^T @ B):
    //   op0 (TA=0,TB=0): dA = B @ dT^T -> dl_ws
    //   op1 (TA=0,TB=1): dB = A @ dT   -> dr_ws
    if (ensure_smem(tm_small_contract_wgmma64<0, 0, true>, ct::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
    tm_small_contract_wgmma64<0, 0, true><<<grid_ct, ct::NTHR, ct::SMEM, stream>>>(
        L, T, mt, nt, ntiles_ct, mb, mdt, ma, mdt, dl_ws, dr_ws);
  }
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  // 3. Non-cooperative B7 (parameterized eps_in, dW-stripped, zero ring_ws/flags_ws!).
  CUtensorMap tm_w1{}, tm_wt5{}, tm_xn{}, tm_dg{};
  if (!make_map<2>(&tm_w1, w.w1, {128ULL, 512ULL}, {256ULL}, {64, 64}, "tm_b7_w1") ||
      !make_map<2>(&tm_wt5, w.wt5, {128ULL, 640ULL}, {256ULL}, {64, 128}, "tm_b7_wt5") ||
      !make_map<2>(&tm_xn, xn_buf, {128ULL, t64}, {256ULL}, {64, 64}, "tm_b7_xn") ||
      !make_map<2>(&tm_dg, dg_ws, {128ULL, t64}, {256ULL}, {64, 64}, "tm_b7_dg")) {
    return TC2_ERR_INVALID_ARG;
  }
  auto run_b7 = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, b7f::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<grid_tok, b7f::NTHR, b7f::SMEM, stream>>>(
        L, T, ntiles_tok, eps_in, tm_w1, tm_wt5, tm_xn, tm_dg,
        x, dl_ws, dr_ws, dy, mask_u8, w.gi, w.bi, w.bg_bias, w.bp_bias, dx_out);
    return cudaGetLastError();
  };
  cudaError_t e = cudaSuccess;
  if (preserve_fp32_res) {
    e = add_res
            ? (add_dz ? run_b7(tm_small_b7_final<true, true, true>) : run_b7(tm_small_b7_final<true, false, true>))
            : (add_dz ? run_b7(tm_small_b7_final<false, true, true>) : run_b7(tm_small_b7_final<false, false, true>));
  } else {
    e = add_res
            ? (add_dz ? run_b7(tm_small_b7_final<true, true, false>) : run_b7(tm_small_b7_final<true, false, false>))
            : (add_dz ? run_b7(tm_small_b7_final<false, true, false>) : run_b7(tm_small_b7_final<false, false, false>));
  }
  return (e == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

// ---------------------------------------------------------------------------
// Frozen ABI entrypoints (Tc2TriMulFwdArgs / Tc2TriMulBwdArgs)
// ---------------------------------------------------------------------------
Tc2Status tc2_sm90a_trimul_small_fwd(const Tc2TriMulFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->ln_stats_out.valid != 0) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != tm::C) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L < 128 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (!pair_view_ok(args->z_in, T) || !pair_view_ok(args->z_out, T)) return TC2_ERR_INVALID_ARG;
  const int dir = args->outgoing ? 0 : 1;
  TmSm90Weights w{};
  if (!unpack_weights(args->ctx, args->weights, &w)) return TC2_ERR_INVALID_ARG;

  const uint64_t tri_bytes = T * tm::C * 2ULL;
  const uint64_t planes_bytes = T * 2ULL * tm::C * 2ULL;
  const bool save = (args->save_for_bwd != 0);
  bool effective_save = save;
  uint8_t* tape_base = static_cast<uint8_t*>(args->ctx->tape_base);
  Bump scratch{static_cast<uint8_t*>(args->ctx->scratch_ptr), 0, args->ctx->scratch_bytes};

  tm::bf* planes = nullptr;
  tm::bf* tri = nullptr;
  tm::bf* xn = nullptr;
  if (save) {
    if (!args->tape) return TC2_ERR_INVALID_ARG;
    const Tc2TapeSlice& s_pl = args->tape->tm_planes[dir];
    const Tc2TapeSlice& s_tri = args->tape->tm_tri[dir];
    const Tc2TapeSlice& s_ps = args->tape->tm_ps[dir];
    if (args->tape->save_mask == TC2_SAVE_MASK_TIER_1_ENTRY) {
      if (s_pl.bytes != 0 || s_tri.bytes != 0 || s_ps.bytes != 0) return TC2_ERR_INVALID_ARG;
      effective_save = false;
    } else {
      if (!slice_in_bounds(args->ctx, s_pl, planes_bytes) ||
          !slice_in_bounds(args->ctx, s_tri, tri_bytes) ||
          !slice_in_bounds(args->ctx, s_ps, tri_bytes)) {
        return TC2_ERR_INVALID_ARG;
      }
      planes = reinterpret_cast<tm::bf*>(tape_base + s_pl.offset);
      tri = reinterpret_cast<tm::bf*>(tape_base + s_tri.offset);
      xn = reinterpret_cast<tm::bf*>(tape_base + s_ps.offset);
    }
  }
  if (!effective_save) {
    planes = static_cast<tm::bf*>(scratch.alloc(planes_bytes));
    tri = static_cast<tm::bf*>(scratch.alloc(tri_bytes));
  }
  if (!planes || !tri) return TC2_ERR_OOM;

  const uint8_t* mask_u8 = args->masks ? args->masks->seq_mask_u8 : nullptr;
  return launch_trimul_small_fwd_raw(
      L, args->eps_in, args->eps_out, args->outgoing ? 1 : 0, args->add_residual != 0, effective_save,
      static_cast<const tm::bf*>(args->z_in.ptr), mask_u8, w,
      args->keep_u8, args->keep_rate_ptr,
      planes, tri, xn,
      static_cast<tm::bf*>(args->z_out.ptr),
      static_cast<cudaStream_t>(args->ctx->stream));
}

Tc2Status tc2_sm90a_trimul_small_bwd(const Tc2TriMulBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != tm::C) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L < 128 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (!pair_view_ok(args->z_in, T) || !pair_view_ok(args->dz_out, T) || !pair_view_ok(args->dz_in, T)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t tri_bytes = T * tm::C * 2ULL;
  if (ranges_overlap(args->dz_in.ptr, tri_bytes, args->z_in.ptr, tri_bytes) ||
      ranges_overlap(args->dz_in.ptr, tri_bytes, args->dz_out.ptr, tri_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int dir = args->outgoing ? 0 : 1;
  TmSm90Weights w{};
  if (!unpack_weights(args->ctx, args->weights, &w)) return TC2_ERR_INVALID_ARG;

  uint8_t* tape_base = static_cast<uint8_t*>(args->ctx->tape_base);
  const uint64_t planes_bytes = T * 2ULL * tm::C * 2ULL;
  const Tc2TapeSlice& s_pl = args->tape->tm_planes[dir];
  const Tc2TapeSlice& s_tri = args->tape->tm_tri[dir];
  const Tc2TapeSlice& s_ps = args->tape->tm_ps[dir];
  if (!slice_in_bounds(args->ctx, s_pl, planes_bytes) ||
      !slice_in_bounds(args->ctx, s_tri, tri_bytes) ||
      !slice_in_bounds(args->ctx, s_ps, tri_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const tm::bf* planes = reinterpret_cast<const tm::bf*>(tape_base + s_pl.offset);
  const tm::bf* tri = reinterpret_cast<const tm::bf*>(tape_base + s_tri.offset);
  const tm::bf* xn = reinterpret_cast<const tm::bf*>(tape_base + s_ps.offset);

  Bump scratch{static_cast<uint8_t*>(args->ctx->scratch_ptr), 0, args->ctx->scratch_bytes};
  tm::bf* dg_ws = static_cast<tm::bf*>(scratch.alloc(tri_bytes));
  tm::bf* dt_ws = static_cast<tm::bf*>(scratch.alloc(tri_bytes));
  tm::bf* dl_ws = static_cast<tm::bf*>(scratch.alloc(tri_bytes));
  tm::bf* dr_ws = static_cast<tm::bf*>(scratch.alloc(tri_bytes));
  if (!dg_ws || !dt_ws || !dl_ws || !dr_ws) return TC2_ERR_OOM;

  const uint8_t* mask_u8 = args->masks ? args->masks->seq_mask_u8 : nullptr;
  return launch_trimul_small_bwd_raw(
      L, args->eps_in, args->eps_out, args->outgoing ? 1 : 0, args->add_residual != 0,
      args->cotangent.add_dz != 0, args->cotangent.preserve_fp32_res_round != 0,
      static_cast<const tm::bf*>(args->z_in.ptr),
      static_cast<const tm::bf*>(args->dz_out.ptr), mask_u8, w,
      args->keep_u8, args->keep_rate_ptr,
      planes, tri, xn, dg_ws, dt_ws, dl_ws, dr_ws,
      static_cast<tm::bf*>(args->dz_in.ptr),
      static_cast<cudaStream_t>(args->ctx->stream));
}

}  // namespace tc2::sm90a_short

// Optional standalone test/benchmark C-ABI (excluded from sealed tc2_trunk_*.so exports by tc2_trunk.ver).
#ifdef TC2_SM90A_SHORT_TEST_API
#define TC2_W3A4_EXPORT __attribute__((visibility("default")))
extern "C" TC2_W3A4_EXPORT int tc2_w3a4_tm_warmup() {
  return static_cast<int>(tc2::sm90a_short::warmup_trimul_small(nullptr));
}
extern "C" TC2_W3A4_EXPORT int tc2_w3a4_tm_fwd(
    int L, float eps_in, float eps_out, int outgoing, int add_res, int save_for_bwd,
    const void* z, const uint8_t* mask_u8,
    const void* w1, const void* wt5, const void* wo, const void* wgo,
    const float* bg_bias, const float* bp_bias, const float* bo_bias, const float* bgo_bias,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    void* planes_buf, void* tri_buf, void* xn_buf,
    void* out, void* stream) {
  tc2::sm90a_short::TmSm90Weights w{
      static_cast<const tc2::sm90a_short::tm::bf*>(w1),
      static_cast<const tc2::sm90a_short::tm::bf*>(wt5),
      static_cast<const tc2::sm90a_short::tm::bf*>(wo),
      static_cast<const tc2::sm90a_short::tm::bf*>(wgo),
      bg_bias, bp_bias, bo_bias, bgo_bias, gi, bi, go, bo_ln};
  return static_cast<int>(tc2::sm90a_short::launch_trimul_small_fwd_raw(
      L, eps_in, eps_out, outgoing, add_res != 0, save_for_bwd != 0,
      static_cast<const tc2::sm90a_short::tm::bf*>(z), mask_u8, w, keep_u8, keep_rate_ptr,
      static_cast<tc2::sm90a_short::tm::bf*>(planes_buf),
      static_cast<tc2::sm90a_short::tm::bf*>(tri_buf),
      static_cast<tc2::sm90a_short::tm::bf*>(xn_buf),
      static_cast<tc2::sm90a_short::tm::bf*>(out),
      static_cast<cudaStream_t>(stream)));
}
extern "C" TC2_W3A4_EXPORT int tc2_w3a4_tm_bwd(
    int L, float eps_in, float eps_out, int outgoing, int add_res, int add_dz,
    const void* x, const void* dy, const uint8_t* mask_u8,
    const void* w1, const void* wt5, const void* wo, const void* wgo,
    const float* bg_bias, const float* bp_bias, const float* bo_bias, const float* bgo_bias,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const void* planes_buf, const void* tri_buf, const void* xn_buf,
    void* dg_ws, void* dt_ws, void* dl_ws, void* dr_ws,
    void* dx_out, void* stream) {
  tc2::sm90a_short::TmSm90Weights w{
      static_cast<const tc2::sm90a_short::tm::bf*>(w1),
      static_cast<const tc2::sm90a_short::tm::bf*>(wt5),
      static_cast<const tc2::sm90a_short::tm::bf*>(wo),
      static_cast<const tc2::sm90a_short::tm::bf*>(wgo),
      bg_bias, bp_bias, bo_bias, bgo_bias, gi, bi, go, bo_ln};
  return static_cast<int>(tc2::sm90a_short::launch_trimul_small_bwd_raw(
      L, eps_in, eps_out, outgoing, add_res != 0, add_dz != 0, false,
      static_cast<const tc2::sm90a_short::tm::bf*>(x),
      static_cast<const tc2::sm90a_short::tm::bf*>(dy), mask_u8, w, keep_u8, keep_rate_ptr,
      static_cast<const tc2::sm90a_short::tm::bf*>(planes_buf),
      static_cast<const tc2::sm90a_short::tm::bf*>(tri_buf),
      static_cast<const tc2::sm90a_short::tm::bf*>(xn_buf),
      static_cast<tc2::sm90a_short::tm::bf*>(dg_ws),
      static_cast<tc2::sm90a_short::tm::bf*>(dt_ws),
      static_cast<tc2::sm90a_short::tm::bf*>(dl_ws),
      static_cast<tc2::sm90a_short::tm::bf*>(dr_ws),
      static_cast<tc2::sm90a_short::tm::bf*>(dx_out),
      static_cast<cudaStream_t>(stream)));
}
extern "C" TC2_W3A4_EXPORT int tc2_w3a4_tm_fwd_abi(const Tc2TriMulFwdArgs* args) {
  return static_cast<int>(tc2::sm90a_short::tc2_sm90a_trimul_small_fwd(args));
}
extern "C" TC2_W3A4_EXPORT int tc2_w3a4_tm_bwd_abi(const Tc2TriMulBwdArgs* args) {
  return static_cast<int>(tc2::sm90a_short::tc2_sm90a_trimul_small_bwd(args));
}
#endif
