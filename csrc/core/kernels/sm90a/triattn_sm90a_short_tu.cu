// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
// Isolated device TU for Hopper sm_90a compact short-L TriangleAttention (L in [64, 256], L % 8 == 0).
// Conforms to frozen Tc2TriAttnFwdArgs / Tc2TriAttnBwdArgs ABI (zero cudaMalloc, CMDBUF=1 capture-safe).
#include "triattn_sm90a_short.cuh"

#include "tc2_arch_ops.h"
#include "tc2_tape_abi.h"
#include "tc2_trunk_abi.h"
#include "tc2_weights_abi.h"

namespace tc2::sm90a_short {
namespace {

inline uint64_t align_up_256(uint64_t x) noexcept {
  return (x + 255ULL) & ~255ULL;
}

struct TaSm90Weights {
  const ta::bf* w4;
  const ta::bf* wb16;
  const float* wb_f32;
  const float* gb_f32;
  const float* bo_f32;
  const ta::bf* wo;
  const float* gamma;
  const float* beta;
};

// Matches tc2_tape_planner.cpp SM90A TriAttn sublayer layout (exact layout kind & byte size).
inline bool unpack_weights(const Tc2ExecContext* ctx, const Tc2SublayerWeightDesc* wdesc, TaSm90Weights* out) {
  if (!ctx || !ctx->weight_slab_base || !wdesc || !out) return false;
  if (wdesc->layout_kind != TC2_WLAYOUT_SM90_TRIATTN_BF16) return false;
  const uint8_t* base = static_cast<const uint8_t*>(ctx->weight_slab_base) + wdesc->offset;
  uint64_t off = 0;
  auto take = [&](uint64_t bytes) -> const void* {
    const void* p = base + off;
    off += align_up_256(bytes);
    return p;
  };
  out->w4 = static_cast<const ta::bf*>(take(512ULL * 128ULL * 2ULL));
  out->wb16 = static_cast<const ta::bf*>(take(16ULL * 128ULL * 2ULL));
  out->wb_f32 = static_cast<const float*>(take(4ULL * 128ULL * 4ULL));
  out->gb_f32 = static_cast<const float*>(take(128ULL * 4ULL));
  out->bo_f32 = static_cast<const float*>(take(128ULL * 4ULL));
  out->wo = static_cast<const ta::bf*>(take(128ULL * 128ULL * 2ULL));
  out->gamma = static_cast<const float*>(take(128ULL * 4ULL));
  out->beta = static_cast<const float*>(take(128ULL * 4ULL));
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

inline int slab_count_compact(int B, int L, int qt_used, int dev) {
  const int sms = ta::sm_count(dev);
  const long tiles = static_cast<long>(B) * ta::NH * qt_used;
  const long ng = (L + ta::q8::QR - 1) / ta::q8::QR;
  long best_p = 1;
  double best_util = -1.0;
  for (long pc = 1; pc <= std::min<long>(8, ng); ++pc) {
    const long nt = tiles * pc;
    const long waves = (nt + sms - 1) / sms;
    const double util = static_cast<double>(nt) / static_cast<double>(waves * sms);
    if (util > best_util + 1e-9) {
      best_util = util;
      best_p = pc;
    }
  }
  return static_cast<int>(best_p);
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

cudaError_t warmup_triattn_short(cudaStream_t stream) {
  using namespace ta;
  cudaError_t e = ensure_smem(ta_short_front_wgmma, fr::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_fwd_wgmma64<0, true>, f64::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_fwd_wgmma64<0, false>, f64::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_fwd_wgmma64<8, true>, f64::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_fwd_wgmma64<8, false>, f64::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_fwd_wgmma64<16, true>, f64::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_fwd_wgmma64<16, false>, f64::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_fwd_wgmma64<32, true>, f64::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_fwd_wgmma64<32, false>, f64::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_fwd_wgmma64<64, true>, f64::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_fwd_wgmma64<64, false>, f64::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_tail_wgmma<false, false>, tl::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_tail_wgmma<false, true>, tl::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_tail_wgmma<true, false>, tl::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_tail_wgmma<true, true>, tl::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_gate_bwd_wgmma<false, false, false>, gb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_gate_bwd_wgmma<false, true, false>, gb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_gate_bwd_wgmma<true, false, false>, gb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_gate_bwd_wgmma<true, true, false>, gb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_gate_bwd_wgmma<true, false, true>, gb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_gate_bwd_wgmma<true, true, true>, gb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_bwd_kv64_exact, kv64::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_bwd_q8, q8::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_short_head_bwd_wgmma<false>, hb::SMEM, stream);
  if (e != cudaSuccess) return e;
  return ensure_smem(ta_short_head_bwd_wgmma<true>, hb::SMEM, stream);
}

static inline cudaError_t launch_core_fwd_dispatch(
    int L, int qt_used, int nk_full, int tail_k, bool save_lse,
    const CUtensorMap& qm, const CUtensorMap& km, const CUtensorMap& vm, const CUtensorMap& bm,
    ta::bf* o_ptr, float* lse_ptr, int* flags_ws, int grid, cudaStream_t stream) {
  using namespace ta;
  const long ntasks = static_cast<long>(NH) * ((L + f64::R - 1) / f64::R) * qt_used;
  const float scl = kScale * kLog2e;
  auto run = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, f64::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<grid, f64::THREADS, f64::SMEM, stream>>>(
        L, NH, L, qt_used, nk_full, tail_k, static_cast<int>(ntasks), scl,
        qm, km, vm, bm, o_ptr, lse_ptr, flags_ws);
    return cudaGetLastError();
  };
  if (tail_k == 0) return save_lse ? run(ta_short_fwd_wgmma64<0, true>) : run(ta_short_fwd_wgmma64<0, false>);
  if (tail_k <= 8) return save_lse ? run(ta_short_fwd_wgmma64<8, true>) : run(ta_short_fwd_wgmma64<8, false>);
  if (tail_k <= 16) return save_lse ? run(ta_short_fwd_wgmma64<16, true>) : run(ta_short_fwd_wgmma64<16, false>);
  if (tail_k <= 32) return save_lse ? run(ta_short_fwd_wgmma64<32, true>) : run(ta_short_fwd_wgmma64<32, false>);
  return save_lse ? run(ta_short_fwd_wgmma64<64, true>) : run(ta_short_fwd_wgmma64<64, false>);
}

Tc2Status launch_triattn_short_fwd_raw(
    int L, float eps, int ending, bool add_res, bool save_for_bwd,
    const ta::bf* x, const uint8_t* mask_u8,
    const TaSm90Weights& w,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    ta::bf* q_buf, ta::bf* k_buf, ta::bf* v_buf, ta::bf* g_buf,
    ta::bf* sbias_buf, ta::bf* o_buf, float* lse_buf,
    int* flags_ws, int* any_live_ws,
    ta::bf* out, cudaStream_t stream) {
  using namespace ta;
  if (L < 64 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!x || !out || !q_buf || !k_buf || !v_buf || !g_buf || !sbias_buf || !o_buf || !flags_ws || !any_live_ws) {
    return TC2_ERR_INVALID_ARG;
  }
  if (save_for_bwd && !lse_buf) return TC2_ERR_INVALID_ARG;
  const bool has_drop = (keep_u8 != nullptr);
  const int tr = ending ? 1 : 0;
  const int nk_full = L / 64;
  const int tail = L - nk_full * 64;
  const bool use_fringe = false;  // Pure WGMMA BM=64 with TMA OOB zero-fill (faster than mma.sync tails at L=200/208).
  const int jb_used = nk_full + (tail > 0 ? 1 : 0);
  const int j_start = jb_used * 64;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const int sms = sm_count(dev);

  ta_short_any_live<<<1, 128, 0, stream>>>(mask_u8, L, any_live_ws);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  // Build exact unpadded L tensor maps.
  CUtensorMap xm{}, wm{}, wbm{}, qm{}, km{}, vm{}, gm{}, om{}, ym{}, w_om{};
  if (!make_map<2>(&wm, w.w4, {static_cast<uint64_t>(C), static_cast<uint64_t>(4 * C)}, {static_cast<uint64_t>(C)}, {64, 256}, CU_TENSOR_MAP_SWIZZLE_128B, "sh_fr_w4")) return TC2_ERR_INVALID_ARG;
  if (!make_map<2>(&wbm, w.wb16, {static_cast<uint64_t>(C), 16ULL}, {static_cast<uint64_t>(C)}, {64, 16}, CU_TENSOR_MAP_SWIZZLE_128B, "sh_fr_wb")) return TC2_ERR_INVALID_ARG;
  if (!make_map<2>(&w_om, w.wo, {static_cast<uint64_t>(C), static_cast<uint64_t>(C)}, {static_cast<uint64_t>(C)}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "sh_tl_wo")) return TC2_ERR_INVALID_ARG;

  auto make_pair = [&](CUtensorMap* out_m, const void* ptr, const char* nm) -> bool {
    if (!tr) return make_map<3>(out_m, ptr, {static_cast<uint64_t>(C), static_cast<uint64_t>(L), static_cast<uint64_t>(L)}, {static_cast<uint64_t>(C), static_cast<uint64_t>(L) * C}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
    return make_map<4>(out_m, ptr, {static_cast<uint64_t>(C), static_cast<uint64_t>(L), static_cast<uint64_t>(L), 1ULL}, {static_cast<uint64_t>(L) * C, static_cast<uint64_t>(C), static_cast<uint64_t>(L) * L * C}, {64, 64, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  };
  auto make_l = [&](CUtensorMap* out_m, const void* ptr, const char* nm) -> bool {
    return make_map<3>(out_m, ptr, {static_cast<uint64_t>(C), static_cast<uint64_t>(L), static_cast<uint64_t>(L)}, {static_cast<uint64_t>(C), static_cast<uint64_t>(L) * C}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  };
  if (!make_pair(&xm, x, "sh_x") || !make_pair(&ym, out, "sh_y") ||
      !make_l(&qm, q_buf, "sh_q") || !make_l(&km, k_buf, "sh_k") ||
      !make_l(&vm, v_buf, "sh_v") || !make_l(&gm, g_buf, "sh_g") || !make_l(&om, o_buf, "sh_o")) {
    return TC2_ERR_INVALID_ARG;
  }

  // 1. Front (interior WGMMA + optional fringe mma.sync).
  if (jb_used > 0) {
    const int nchunks = L * jb_used;
    const int ntiles = (nchunks + 1) / 2;
    const int grid = std::min(ntiles, sms);
    if (ensure_smem(ta_short_front_wgmma, fr::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
    ta_short_front_wgmma<<<grid, fr::THREADS, fr::SMEM, stream>>>(
        L, jb_used, nchunks, ntiles, eps, kInvScale, tr,
        xm, wm, wbm, w.gamma, w.beta, mask_u8, qm, km, vm, gm, sbias_buf, any_live_ws);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  if (use_fringe) {
    const int total_rows = L * (L - j_start);
    const int grid = (total_rows + 63) / 64;
    ta_short_front_tail<<<grid, 128, 0, stream>>>(
        1, L, j_start, eps, kInvScale, tr,
        x, w.w4, w.wb16, w.gamma, w.beta, mask_u8, any_live_ws,
        q_buf, k_buf, v_buf, g_buf, sbias_buf);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 2. Core attention (BM=64, BN=64 WGMMA + tail-K narrowing + optional fringe qtail).
  const uint64_t rows = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t ld = static_cast<uint64_t>(NH * D);
  CUtensorMap cqm{}, ckm{}, cvm{}, cbm{};
  if (!make_map<2>(&cqm, q_buf, {ld, rows}, {ld}, {32, 64}, CU_TENSOR_MAP_SWIZZLE_64B, "sh_cq") ||
      !make_map<2>(&ckm, k_buf, {ld, rows}, {ld}, {32, 64}, CU_TENSOR_MAP_SWIZZLE_64B, "sh_ck") ||
      !make_map<2>(&cvm, v_buf, {ld, rows}, {ld}, {32, 64}, CU_TENSOR_MAP_SWIZZLE_64B, "sh_cv") ||
      !make_map<3>(&cbm, sbias_buf, {static_cast<uint64_t>(L), static_cast<uint64_t>(L), static_cast<uint64_t>(NH)},
                   {static_cast<uint64_t>(L), static_cast<uint64_t>(L) * L}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "sh_cb")) {
    return TC2_ERR_INVALID_ARG;
  }
  if (cudaMemsetAsync(flags_ws, 0, 2 * sizeof(int), stream) != cudaSuccess) return TC2_ERR_CUDA;
  if (jb_used > 0) {
    const long ntasks = static_cast<long>(NH) * ((L + f64::R - 1) / f64::R) * jb_used;
    const int grid = static_cast<int>(std::min<long>(ntasks, sms));
    if (launch_core_fwd_dispatch(L, jb_used, nk_full, tail, save_for_bwd, cqm, ckm, cvm, cbm, o_buf, lse_buf, flags_ws, grid, stream) != cudaSuccess) {
      return TC2_ERR_CUDA;
    }
  }

  // 3. Tail (gate + Wo + bo + exact T15 keep_u8 fused dropout + residual).
  if (jb_used > 0) {
    const int nchunks = L * jb_used;
    const int ntiles = (nchunks + 1) / 2;
    const int grid = std::min(ntiles, sms);
    auto run_tl = [&](auto kfn) -> cudaError_t {
      cudaError_t e = ensure_smem(kfn, tl::SMEM, stream);
      if (e != cudaSuccess) return e;
      kfn<<<grid, tl::THREADS, tl::SMEM, stream>>>(
          L, jb_used, nchunks, ntiles, tr, w.bo_f32, w.gb_f32, keep_u8, keep_rate_ptr,
          gm, om, xm, w_om, ym, mask_u8);
      return cudaGetLastError();
    };
    cudaError_t e = add_res
                        ? (has_drop ? run_tl(ta_short_tail_wgmma<true, true>) : run_tl(ta_short_tail_wgmma<true, false>))
                        : (has_drop ? run_tl(ta_short_tail_wgmma<false, true>) : run_tl(ta_short_tail_wgmma<false, false>));
    if (e != cudaSuccess) return TC2_ERR_CUDA;
  }
  if (use_fringe) {
    const int total_rows = L * (L - j_start);
    const int grid = (total_rows + 63) / 64;
    if (add_res) {
      if (has_drop) ta_short_tail_tail<true, true><<<grid, 128, 0, stream>>>(1, L, j_start, tr, g_buf, o_buf, x, w.wo, w.bo_f32, w.gb_f32, mask_u8, keep_u8, keep_rate_ptr, out);
      else ta_short_tail_tail<true, false><<<grid, 128, 0, stream>>>(1, L, j_start, tr, g_buf, o_buf, x, w.wo, w.bo_f32, w.gb_f32, mask_u8, nullptr, nullptr, out);
    } else {
      if (has_drop) ta_short_tail_tail<false, true><<<grid, 128, 0, stream>>>(1, L, j_start, tr, g_buf, o_buf, x, w.wo, w.bo_f32, w.gb_f32, mask_u8, keep_u8, keep_rate_ptr, out);
      else ta_short_tail_tail<false, false><<<grid, 128, 0, stream>>>(1, L, j_start, tr, g_buf, o_buf, x, w.wo, w.bo_f32, w.gb_f32, mask_u8, nullptr, nullptr, out);
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

Tc2Status launch_triattn_short_bwd_raw(
    int L, float eps, int ending, bool add_res, bool add_dz,
    const ta::bf* x, const ta::bf* dy, const uint8_t* mask_u8,
    const TaSm90Weights& w,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const ta::bf* q_buf, const ta::bf* k_buf, const ta::bf* v_buf, const ta::bf* g_buf,
    const ta::bf* sbias_buf, const ta::bf* o_buf, const float* lse_buf,
    ta::bf* dO_ws, ta::bf* dG_ws, ta::bf* dq_ws, ta::bf* dk_ws, ta::bf* dv_ws,
    float* delta_ws, float* dbias_ws, float* slab_ws, int P_alloc,
    ta::bf* dx_out, cudaStream_t stream) {
  using namespace ta;
  if (L < 64 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!x || !dy || !dx_out || !q_buf || !k_buf || !v_buf || !g_buf || !sbias_buf || !o_buf || !lse_buf ||
      !dO_ws || !dG_ws || !dq_ws || !dk_ws || !dv_ws || !delta_ws || !dbias_ws || !slab_ws || P_alloc <= 0) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool has_drop = (keep_u8 != nullptr);
  const int tr = ending ? 1 : 0;
  const int nk_full = L / 64;
  const int tail = L - nk_full * 64;
  const bool use_fringe = false;  // Pure WGMMA BM=64 with TMA OOB zero-fill (faster than mma.sync tails at L=200/208).
  const int jb_used = nk_full + (tail > 0 ? 1 : 0);
  const int ks_total = nk_full + (tail > 0 ? 1 : 0);
  const int j_start = jb_used * 64;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const int sms = sm_count(dev);

  auto make_pair = [&](CUtensorMap* out_m, const void* ptr, const char* nm) -> bool {
    if (!tr) return make_map<3>(out_m, ptr, {static_cast<uint64_t>(C), static_cast<uint64_t>(L), static_cast<uint64_t>(L)}, {static_cast<uint64_t>(C), static_cast<uint64_t>(L) * C}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
    return make_map<4>(out_m, ptr, {static_cast<uint64_t>(C), static_cast<uint64_t>(L), static_cast<uint64_t>(L), 1ULL}, {static_cast<uint64_t>(L) * C, static_cast<uint64_t>(C), static_cast<uint64_t>(L) * L * C}, {64, 64, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  };
  auto make_l = [&](CUtensorMap* out_m, const void* ptr, const char* nm) -> bool {
    return make_map<3>(out_m, ptr, {static_cast<uint64_t>(C), static_cast<uint64_t>(L), static_cast<uint64_t>(L)}, {static_cast<uint64_t>(C), static_cast<uint64_t>(L) * C}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  };

  CUtensorMap dym{}, gm{}, om{}, wom{}, dom{}, dgm{}, sm_{};
  if (!make_pair(&dym, dy, "sh_gb_dy") || !make_pair(&sm_, dx_out, "sh_gb_sd") ||
      !make_l(&gm, g_buf, "sh_gb_g") || !make_l(&om, o_buf, "sh_gb_o") ||
      !make_l(&dom, dO_ws, "sh_gb_do") || !make_l(&dgm, dG_ws, "sh_gb_dg") ||
      !make_map<2>(&wom, w.wo, {static_cast<uint64_t>(C), static_cast<uint64_t>(C)}, {static_cast<uint64_t>(C)}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "sh_gb_wo")) {
    return TC2_ERR_INVALID_ARG;
  }

  // 0. Wipe dead positions (including NaN seeds) before ADD_DZ reduce-add passes.
  if (add_dz && mask_u8 != nullptr) {
    const long nthreads = static_cast<long>(L) * static_cast<long>(L) * 16L;
    const int zgrid = static_cast<int>((nthreads + 255L) / 256L);
    ta_short_zero_dead_pair<<<zgrid, 256, 0, stream>>>(L, mask_u8, dx_out);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 1. Gate backward (with exact T15 keep_u8 fused dropout and optional ADD_DZ reduce-add).
  if (jb_used > 0) {
    const int nchunks = L * jb_used;
    const int ntiles = (nchunks + 1) / 2;
    const int grid = std::min(ntiles, sms);
    auto run_gb = [&](auto kfn) -> cudaError_t {
      cudaError_t e = ensure_smem(kfn, gb::SMEM, stream);
      if (e != cudaSuccess) return e;
      kfn<<<grid, gb::THREADS, gb::SMEM, stream>>>(
          L, jb_used, nchunks, ntiles, tr, dym, gm, om, wom, dom, dgm, sm_,
          delta_ws, w.gb_f32, mask_u8, keep_u8, keep_rate_ptr);
      return cudaGetLastError();
    };
    cudaError_t e = add_res
                        ? (add_dz
                               ? (has_drop ? run_gb(ta_short_gate_bwd_wgmma<true, true, true>)
                                           : run_gb(ta_short_gate_bwd_wgmma<true, false, true>))
                               : (has_drop ? run_gb(ta_short_gate_bwd_wgmma<true, true, false>)
                                           : run_gb(ta_short_gate_bwd_wgmma<true, false, false>)))
                        : (has_drop ? run_gb(ta_short_gate_bwd_wgmma<false, true, false>)
                                    : run_gb(ta_short_gate_bwd_wgmma<false, false, false>));
    if (e != cudaSuccess) return TC2_ERR_CUDA;
  }
  if (use_fringe) {
    const int total_rows = L * (L - j_start);
    const int grid = (total_rows + 63) / 64;
    if (add_res) {
      if (has_drop) ta_short_gate_bwd_tail<true, true><<<grid, 128, 0, stream>>>(1, L, j_start, tr, dy, g_buf, o_buf, w.wo, w.gb_f32, mask_u8, keep_u8, keep_rate_ptr, dO_ws, dG_ws, dx_out, delta_ws);
      else ta_short_gate_bwd_tail<true, false><<<grid, 128, 0, stream>>>(1, L, j_start, tr, dy, g_buf, o_buf, w.wo, w.gb_f32, mask_u8, nullptr, nullptr, dO_ws, dG_ws, dx_out, delta_ws);
    } else {
      if (has_drop) ta_short_gate_bwd_tail<false, true><<<grid, 128, 0, stream>>>(1, L, j_start, tr, dy, g_buf, o_buf, w.wo, w.gb_f32, mask_u8, keep_u8, keep_rate_ptr, dO_ws, dG_ws, dx_out, delta_ws);
      else ta_short_gate_bwd_tail<false, false><<<grid, 128, 0, stream>>>(1, L, j_start, tr, dy, g_buf, o_buf, w.wo, w.gb_f32, mask_u8, nullptr, nullptr, dO_ws, dG_ws, dx_out, delta_ws);
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 2. Core backward dK / dV (BK=64, BQ=64 + optional fringe ktail).
  const uint64_t rows = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t ld = static_cast<uint64_t>(NH * D);
  CUtensorMap cqm{}, cdm{}, ckm{}, cvm{}, cbm{};
  if (!make_map<2>(&cqm, q_buf, {ld, rows}, {ld}, {32, 64}, CU_TENSOR_MAP_SWIZZLE_64B, "sh_b_q") ||
      !make_map<2>(&cdm, dO_ws, {ld, rows}, {ld}, {32, 64}, CU_TENSOR_MAP_SWIZZLE_64B, "sh_b_do") ||
      !make_map<2>(&ckm, k_buf, {ld, rows}, {ld}, {32, 64}, CU_TENSOR_MAP_SWIZZLE_64B, "sh_b_k") ||
      !make_map<2>(&cvm, v_buf, {ld, rows}, {ld}, {32, 64}, CU_TENSOR_MAP_SWIZZLE_64B, "sh_b_v") ||
      !make_map<3>(&cbm, sbias_buf, {static_cast<uint64_t>(L), static_cast<uint64_t>(L), static_cast<uint64_t>(NH)},
                   {static_cast<uint64_t>(L), static_cast<uint64_t>(L) * L}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "sh_b_b")) {
    return TC2_ERR_INVALID_ARG;
  }
  if (jb_used > 0) {
    if (ensure_smem(ta_short_bwd_kv64_exact, kv64::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
    const long ntasks = static_cast<long>(NH) * ((L + kv64::KR - 1) / kv64::KR) * jb_used;
    const int grid = static_cast<int>(std::min<long>(ntasks, sms));
    ta_short_bwd_kv64_exact<<<grid, kv64::THREADS, kv64::SMEM, stream>>>(
        L, NH, L, jb_used, ks_total, static_cast<int>(ntasks), kScale * kLog2e, kScale,
        cqm, cdm, ckm, cvm, cbm, lse_buf, delta_ws, dk_ws, dv_ws, static_cast<long>(ld));
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 3. Core backward dQ / dBias (BQ=64, BK=64, QR=8).
  const int P = std::min(P_alloc, slab_count_compact(1, L, std::max(1, jb_used), dev));
  const long elems = static_cast<long>(NH) * L * L;
  float* target_slab = (P > 1) ? slab_ws : dbias_ws;
  if (cudaMemsetAsync(target_slab, 0, static_cast<size_t>(P) * static_cast<size_t>(elems) * sizeof(float), stream) != cudaSuccess) {
    return TC2_ERR_CUDA;
  }
  if (jb_used > 0) {
    CUtensorMap dbm{};
    if (!make_map<3>(&dbm, target_slab,
                     {static_cast<uint64_t>(L), static_cast<uint64_t>(L), static_cast<uint64_t>(P * NH)},
                     {static_cast<uint64_t>(L), static_cast<uint64_t>(L) * L}, {32, 64, 1},
                     CU_TENSOR_MAP_SWIZZLE_128B, "sh_db",
                     CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4)) {
      return TC2_ERR_INVALID_ARG;
    }
    if (ensure_smem(ta_short_bwd_q8, q8::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
    const long nt = static_cast<long>(NH) * jb_used * P;
    const int grid = static_cast<int>(std::min<long>(nt, sms));
    ta_short_bwd_q8<<<grid, q8::THREADS, q8::SMEM, stream>>>(
        L, NH, L, jb_used, ks_total, static_cast<int>(nt), P, static_cast<long>(NH) * L,
        kScale * kLog2e, kScale,
        cqm, cdm, ckm, cvm, cbm, dbm, lse_buf, delta_ws, dq_ws, static_cast<long>(ld));
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  if (P > 1) {
    const int rgrid = static_cast<int>(std::min<long>((elems + 255) / 256, static_cast<long>(sms) * 8));
    ta_short_reduce_slabs<<<rgrid, 256, 0, stream>>>(slab_ws, dbias_ws, P, elems);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 4. Head backward (LN bwd + bias bwd + residual seed reduce-add / store).
  CUtensorMap hd0{}, hd1{}, hd2{}, hd3{}, hxm{}, hwm{}, hpm{};
  if (!make_l(&hd0, dq_ws, "sh_hb_dq") || !make_l(&hd1, dk_ws, "sh_hb_dk") ||
      !make_l(&hd2, dv_ws, "sh_hb_dv") || !make_l(&hd3, dG_ws, "sh_hb_dg") ||
      !make_pair(&hxm, x, "sh_hb_x") || !make_pair(&hpm, dx_out, "sh_hb_dp") ||
      !make_map<2>(&hwm, w.w4, {static_cast<uint64_t>(C), static_cast<uint64_t>(4 * C)}, {static_cast<uint64_t>(C)}, {64, 256}, CU_TENSOR_MAP_SWIZZLE_128B, "sh_hb_w4")) {
    return TC2_ERR_INVALID_ARG;
  }
  if (jb_used > 0) {
    const int nchunks = L * jb_used;
    const int ntiles = (nchunks + 1) / 2;
    const int grid = std::min(ntiles, sms);
    auto run_hb = [&](auto kfn) -> cudaError_t {
      cudaError_t e = ensure_smem(kfn, hb::SMEM, stream);
      if (e != cudaSuccess) return e;
      kfn<<<grid, hb::THREADS, hb::SMEM, stream>>>(
          L, jb_used, nchunks, ntiles, eps, tr, hd0, hd1, hd2, hd3, hxm, hwm, hpm,
          dbias_ws, w.wb_f32, w.gamma, mask_u8);
      return cudaGetLastError();
    };
    const bool add_seed = add_res || add_dz;
    if ((add_seed ? run_hb(ta_short_head_bwd_wgmma<true>) : run_hb(ta_short_head_bwd_wgmma<false>)) != cudaSuccess) {
      return TC2_ERR_CUDA;
    }
  }
  if (use_fringe) {
    const int total_rows = L * (L - j_start);
    const int grid = (total_rows + 63) / 64;
    if (add_res || add_dz) ta_short_head_bwd_tail<true><<<grid, 128, 0, stream>>>(1, L, j_start, eps, tr, dq_ws, dk_ws, dv_ws, dG_ws, dbias_ws, x, w.w4, w.wb_f32, w.gamma, mask_u8, dx_out);
    else ta_short_head_bwd_tail<false><<<grid, 128, 0, stream>>>(1, L, j_start, eps, tr, dq_ws, dk_ws, dv_ws, dG_ws, dbias_ws, x, w.w4, w.wb_f32, w.gamma, mask_u8, dx_out);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

// ---------------------------------------------------------------------------
// Frozen ABI entrypoints (Tc2TriAttnFwdArgs / Tc2TriAttnBwdArgs)
// ---------------------------------------------------------------------------
Tc2Status tc2_sm90a_triattn_short_fwd(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->ln_stats_out.valid != 0) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != ta::C) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L < 64 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (!pair_view_ok(args->z_in, T) || !pair_view_ok(args->z_out, T)) return TC2_ERR_INVALID_ARG;
  const int dir = args->ending ? 1 : 0;
  TaSm90Weights w{};
  if (!unpack_weights(args->ctx, args->weights, &w)) return TC2_ERR_INVALID_ARG;

  const uint64_t pair_bytes = T * ta::C * 2ULL;
  const uint64_t bias_bytes = T * ta::NH * 2ULL;
  const uint64_t lse_bytes = T * ta::NH * 4ULL;
  const bool save = (args->save_for_bwd != 0);
  bool effective_save = save;
  uint8_t* tape_base = static_cast<uint8_t*>(args->ctx->tape_base);
  Bump scratch{static_cast<uint8_t*>(args->ctx->scratch_ptr), 0, args->ctx->scratch_bytes};

  ta::bf* qkvg_base = nullptr;
  ta::bf* sbias = nullptr;
  ta::bf* o_buf = nullptr;
  float* lse_buf = nullptr;
  if (save) {
    if (!args->tape) return TC2_ERR_INVALID_ARG;
    const Tc2TapeSlice& s_qkvg = args->tape->ta_qkvg[dir];
    const Tc2TapeSlice& s_bias = args->tape->ta_bias[dir];
    const Tc2TapeSlice& s_o = args->tape->ta_o[dir];
    const Tc2TapeSlice& s_lse = args->tape->ta_lse[dir];
    if (args->tape->save_mask == TC2_SAVE_MASK_TIER_1_ENTRY) {
      if (s_qkvg.bytes != 0 || s_bias.bytes != 0 || s_o.bytes != 0 || s_lse.bytes != 0) {
        return TC2_ERR_INVALID_ARG;
      }
      effective_save = false;
    } else {
      if (!slice_in_bounds(args->ctx, s_qkvg, 4ULL * pair_bytes) ||
          !slice_in_bounds(args->ctx, s_bias, bias_bytes) ||
          !slice_in_bounds(args->ctx, s_o, pair_bytes) ||
          !slice_in_bounds(args->ctx, s_lse, lse_bytes)) {
        return TC2_ERR_INVALID_ARG;
      }
      qkvg_base = reinterpret_cast<ta::bf*>(tape_base + s_qkvg.offset);
      sbias = reinterpret_cast<ta::bf*>(tape_base + s_bias.offset);
      o_buf = reinterpret_cast<ta::bf*>(tape_base + s_o.offset);
      lse_buf = reinterpret_cast<float*>(tape_base + s_lse.offset);
    }
  }
  if (!effective_save) {
    qkvg_base = static_cast<ta::bf*>(scratch.alloc(4ULL * pair_bytes));
    sbias = static_cast<ta::bf*>(scratch.alloc(bias_bytes));
    o_buf = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
  }
  int* flags_ws = static_cast<int*>(scratch.alloc(2ULL * sizeof(int)));
  int* any_live_ws = static_cast<int*>(scratch.alloc(sizeof(int)));
  if (!qkvg_base || !sbias || !o_buf || !flags_ws || !any_live_ws) return TC2_ERR_OOM;

  const uint8_t* mask_u8 = args->masks ? args->masks->seq_mask_u8 : nullptr;
  return launch_triattn_short_fwd_raw(
      L, args->eps, dir, args->add_residual != 0, effective_save,
      static_cast<const ta::bf*>(args->z_in.ptr), mask_u8, w,
      args->keep_u8, args->keep_rate_ptr,
      qkvg_base, qkvg_base + T * ta::C, qkvg_base + 2ULL * T * ta::C, qkvg_base + 3ULL * T * ta::C,
      sbias, o_buf, lse_buf, flags_ws, any_live_ws,
      static_cast<ta::bf*>(args->z_out.ptr),
      static_cast<cudaStream_t>(args->ctx->stream));
}

Tc2Status tc2_sm90a_triattn_short_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != ta::C) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L < 64 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (!pair_view_ok(args->z_in, T) || !pair_view_ok(args->dz_out, T) || !pair_view_ok(args->dz_in, T)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t pair_bytes = T * ta::C * 2ULL;
  if (ranges_overlap(args->dz_in.ptr, pair_bytes, args->z_in.ptr, pair_bytes) ||
      ranges_overlap(args->dz_in.ptr, pair_bytes, args->dz_out.ptr, pair_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int dir = args->ending ? 1 : 0;
  TaSm90Weights w{};
  if (!unpack_weights(args->ctx, args->weights, &w)) return TC2_ERR_INVALID_ARG;

  uint8_t* tape_base = static_cast<uint8_t*>(args->ctx->tape_base);
  const uint64_t bias_bytes = T * ta::NH * 2ULL;
  const uint64_t lse_bytes = T * ta::NH * 4ULL;
  const Tc2TapeSlice& s_qkvg = args->tape->ta_qkvg[dir];
  const Tc2TapeSlice& s_bias = args->tape->ta_bias[dir];
  const Tc2TapeSlice& s_o = args->tape->ta_o[dir];
  const Tc2TapeSlice& s_lse = args->tape->ta_lse[dir];
  if (!slice_in_bounds(args->ctx, s_qkvg, 4ULL * pair_bytes) ||
      !slice_in_bounds(args->ctx, s_bias, bias_bytes) ||
      !slice_in_bounds(args->ctx, s_o, pair_bytes) ||
      !slice_in_bounds(args->ctx, s_lse, lse_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const ta::bf* qkvg = reinterpret_cast<const ta::bf*>(tape_base + s_qkvg.offset);
  const ta::bf* sbias = reinterpret_cast<const ta::bf*>(tape_base + s_bias.offset);
  const ta::bf* o_buf = reinterpret_cast<const ta::bf*>(tape_base + s_o.offset);
  const float* lse_buf = reinterpret_cast<const float*>(tape_base + s_lse.offset);

  Bump scratch{static_cast<uint8_t*>(args->ctx->scratch_ptr), 0, args->ctx->scratch_bytes};
  ta::bf* dO_ws = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
  ta::bf* dG_ws = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
  ta::bf* dq_ws = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
  ta::bf* dk_ws = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
  ta::bf* dv_ws = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
  float* delta_ws = static_cast<float*>(scratch.alloc(lse_bytes));
  float* dbias_ws = static_cast<float*>(scratch.alloc(lse_bytes));
  const uint64_t rem = (scratch.cap > scratch.off) ? (scratch.cap - scratch.off) : 0ULL;
  const int P_alloc = static_cast<int>(std::min<uint64_t>(8ULL, rem / align_up_256(lse_bytes)));
  float* slab_ws = (P_alloc > 0) ? static_cast<float*>(scratch.alloc(static_cast<uint64_t>(P_alloc) * lse_bytes)) : nullptr;
  if (!dO_ws || !dG_ws || !dq_ws || !dk_ws || !dv_ws || !delta_ws || !dbias_ws || !slab_ws) return TC2_ERR_OOM;

  const uint8_t* mask_u8 = args->masks ? args->masks->seq_mask_u8 : nullptr;
  return launch_triattn_short_bwd_raw(
      L, args->eps, dir, args->add_residual != 0, args->cotangent.add_dz != 0,
      static_cast<const ta::bf*>(args->z_in.ptr),
      static_cast<const ta::bf*>(args->dz_out.ptr), mask_u8, w,
      args->keep_u8, args->keep_rate_ptr,
      qkvg, qkvg + T * ta::C, qkvg + 2ULL * T * ta::C, qkvg + 3ULL * T * ta::C,
      sbias, o_buf, lse_buf,
      dO_ws, dG_ws, dq_ws, dk_ws, dv_ws, delta_ws, dbias_ws, slab_ws, P_alloc,
      static_cast<ta::bf*>(args->dz_in.ptr),
      static_cast<cudaStream_t>(args->ctx->stream));
}

}  // namespace tc2::sm90a_short

// Optional standalone test/benchmark C-ABI (excluded from sealed tc2_trunk_*.so exports by tc2_trunk.ver).
#ifdef TC2_SM90A_SHORT_TEST_API
#define TC2_W3A4_EXPORT __attribute__((visibility("default")))
extern "C" TC2_W3A4_EXPORT int tc2_w3a4_ta_warmup() {
  return static_cast<int>(tc2::sm90a_short::warmup_triattn_short(nullptr));
}
extern "C" TC2_W3A4_EXPORT int tc2_w3a4_ta_fwd(
    int L, float eps, int ending, int add_res, int save_for_bwd,
    const void* x, const uint8_t* mask_u8,
    const void* w4, const void* wb16, const float* wb_f32, const float* gb_f32, const float* bo_f32,
    const void* wo, const float* gamma, const float* beta,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    void* sbias_buf, void* o_buf, float* lse_buf,
    int* flags_ws, int* any_live_ws,
    void* out, void* stream) {
  tc2::sm90a_short::TaSm90Weights w{
      static_cast<const tc2::sm90a_short::ta::bf*>(w4),
      static_cast<const tc2::sm90a_short::ta::bf*>(wb16),
      wb_f32, gb_f32, bo_f32,
      static_cast<const tc2::sm90a_short::ta::bf*>(wo),
      gamma, beta};
  return static_cast<int>(tc2::sm90a_short::launch_triattn_short_fwd_raw(
      L, eps, ending, add_res != 0, save_for_bwd != 0,
      static_cast<const tc2::sm90a_short::ta::bf*>(x), mask_u8, w, keep_u8, keep_rate_ptr,
      static_cast<tc2::sm90a_short::ta::bf*>(q_buf),
      static_cast<tc2::sm90a_short::ta::bf*>(k_buf),
      static_cast<tc2::sm90a_short::ta::bf*>(v_buf),
      static_cast<tc2::sm90a_short::ta::bf*>(g_buf),
      static_cast<tc2::sm90a_short::ta::bf*>(sbias_buf),
      static_cast<tc2::sm90a_short::ta::bf*>(o_buf),
      lse_buf, flags_ws, any_live_ws,
      static_cast<tc2::sm90a_short::ta::bf*>(out),
      static_cast<cudaStream_t>(stream)));
}
extern "C" TC2_W3A4_EXPORT int tc2_w3a4_ta_bwd(
    int L, float eps, int ending, int add_res,
    const void* x, const void* dy, const uint8_t* mask_u8,
    const void* w4, const void* wb16, const float* wb_f32, const float* gb_f32, const float* bo_f32,
    const void* wo, const float* gamma, const float* beta,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const void* q_buf, const void* k_buf, const void* v_buf, const void* g_buf,
    const void* sbias_buf, const void* o_buf, const float* lse_buf,
    void* dO_ws, void* dG_ws, void* dq_ws, void* dk_ws, void* dv_ws,
    float* delta_ws, float* dbias_ws, float* slab_ws, int P_alloc,
    void* dx_out, void* stream) {
  tc2::sm90a_short::TaSm90Weights w{
      static_cast<const tc2::sm90a_short::ta::bf*>(w4),
      static_cast<const tc2::sm90a_short::ta::bf*>(wb16),
      wb_f32, gb_f32, bo_f32,
      static_cast<const tc2::sm90a_short::ta::bf*>(wo),
      gamma, beta};
  return static_cast<int>(tc2::sm90a_short::launch_triattn_short_bwd_raw(
      L, eps, ending, add_res != 0, false,
      static_cast<const tc2::sm90a_short::ta::bf*>(x),
      static_cast<const tc2::sm90a_short::ta::bf*>(dy), mask_u8, w, keep_u8, keep_rate_ptr,
      static_cast<const tc2::sm90a_short::ta::bf*>(q_buf),
      static_cast<const tc2::sm90a_short::ta::bf*>(k_buf),
      static_cast<const tc2::sm90a_short::ta::bf*>(v_buf),
      static_cast<const tc2::sm90a_short::ta::bf*>(g_buf),
      static_cast<const tc2::sm90a_short::ta::bf*>(sbias_buf),
      static_cast<const tc2::sm90a_short::ta::bf*>(o_buf),
      lse_buf,
      static_cast<tc2::sm90a_short::ta::bf*>(dO_ws),
      static_cast<tc2::sm90a_short::ta::bf*>(dG_ws),
      static_cast<tc2::sm90a_short::ta::bf*>(dq_ws),
      static_cast<tc2::sm90a_short::ta::bf*>(dk_ws),
      static_cast<tc2::sm90a_short::ta::bf*>(dv_ws),
      delta_ws, dbias_ws, slab_ws, P_alloc,
      static_cast<tc2::sm90a_short::ta::bf*>(dx_out),
      static_cast<cudaStream_t>(stream)));
}
extern "C" TC2_W3A4_EXPORT int tc2_w3a4_ta_fwd_abi(const Tc2TriAttnFwdArgs* args) {
  return static_cast<int>(tc2::sm90a_short::tc2_sm90a_triattn_short_fwd(args));
}
extern "C" TC2_W3A4_EXPORT int tc2_w3a4_ta_bwd_abi(const Tc2TriAttnBwdArgs* args) {
  return static_cast<int>(tc2::sm90a_short::tc2_sm90a_triattn_short_bwd(args));
}
#endif
