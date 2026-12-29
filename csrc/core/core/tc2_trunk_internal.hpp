// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
#pragma once

#include <atomic>
#include <cstdint>

#include "../abi/tc2_arch_ops.h"
#include "../abi/tc2_tape_abi.h"
#include "../abi/tc2_trunk_abi.h"
#include "../abi/tc2_weights_abi.h"

namespace tc2::trunk {

enum Tc2RunMode : uint32_t {
  TC2_MODE_PAIR_ONLY = 0,
  TC2_MODE_FULL_EVO = 1,
};

enum Tc2RunFlags : uint32_t {
  TC2_RUNFLAG_NONE = 0u,
  TC2_RUNFLAG_EXPLICIT = (1u << 0),      // Use immutable trace-time bits instead of getenv.
  TC2_RUNFLAG_FP8 = (1u << 1),           // BC2_CUDA_FP8 == "1"
  TC2_RUNFLAG_FP8_TM = (1u << 2),        // TC2_TRUNK_FP8_TM == "1"
  TC2_RUNFLAG_FP8_F16_ACC = (1u << 3),   // TC2_FP8_F16_ACC != "0"
  TC2_RUNFLAG_TA_TM_SHIFT = 4u,
  TC2_RUNFLAG_TA_TM_MASK = (3u << 4),    // TC2_TRUNK_SM120_TA_TAPE_MODE in {0, 1, 2}
  TC2_RUNFLAG_TA_INLINE_BT = (1u << 6),  // TC2_TRUNK_SM120_TA_INLINE_BT == "1"
  // Bit 7 is reserved by core/tc2_external_tape_pool.hpp (kRunFlagExternalTape = 1u << 7).
  TC2_RUNFLAG_FP8_TAPE = (1u << 8),      // Default ON under BC2_CUDA_FP8=1 unless TC2_TRUNK_FP8_TAPE=0 (or =1 standalone).
  TC2_RUNFLAG_FP8_TA_F2 = (1u << 9),     // Opt-in TC2_TRUNK_FP8_TA_F2 == "1" (default 0).
  TC2_RUNFLAG_FP8_TM_OFF = (1u << 10),   // Explicit opt-out TC2_TRUNK_FP8_TM == "0" (sm_120a MXFP8 TM defaults ON under FP8=1).
  TC2_RUNFLAG_FP8_SM90_PT = (1u << 11),  // Diagnostic opt-in TC2_TRUNK_FP8_SM90_PT == "1" (default 0; disables slow 0.74x Hopper PT).
  TC2_RUNFLAG_FP8_TM_BWD_OFF = (1u << 12),  // Diagnostic TC2_TRUNK_FP8_TM_BWD == "0" (default 0; paired MXFP8 TM_f+TM_b).
};

// Immutable pre-packed MXFP8 weight cache lookup hook registered by trunk_ffi.cpp.
// Zero cudaMalloc and zero weight quantization inside evoformer_48.cpp or CUDA Graph capture.
using MxFp8WeightCacheLookupFn = bool (*)(
    int dev, const void* bf16_slab_base, uint32_t num_blocks, uint64_t slab_epoch,
    const void** out_pt_base, uint64_t* out_pt_stride,
    const void** out_tm_base, uint64_t* out_tm_stride) noexcept;
inline std::atomic<MxFp8WeightCacheLookupFn>& mxfp8_weight_cache_lookup_slot() noexcept {
  static std::atomic<MxFp8WeightCacheLookupFn> s_fn{nullptr};
  return s_fn;
}
inline void tc2_register_mxfp8_weight_cache_lookup(MxFp8WeightCacheLookupFn fn) noexcept {
  mxfp8_weight_cache_lookup_slot().store(fn, std::memory_order_release);
}
inline bool tc2_lookup_mxfp8_weight_cache(
    int dev, const void* bf16_slab_base, uint32_t num_blocks, uint64_t slab_epoch,
    const void** out_pt_base, uint64_t* out_pt_stride,
    const void** out_tm_base, uint64_t* out_tm_stride) noexcept {
  if (slab_epoch == 0ULL) return false;
  const auto fn = mxfp8_weight_cache_lookup_slot().load(std::memory_order_acquire);
  return fn != nullptr &&
         fn(dev, bf16_slab_base, num_blocks, slab_epoch,
            out_pt_base, out_pt_stride, out_tm_base, out_tm_stride);
}

// Thread-local authorization for internal evoformer_48.cpp calls that captured explicit
// trace-time TC2_RUNFLAG_EXPLICIT | TC2_RUNFLAG_FP8. Public C-ABI calls never enter this
// scope and therefore stay strictly gated on BC2_CUDA_FP8 == "1".
inline int& fp8_run_auth_depth() noexcept {
  thread_local int depth = 0;
  return depth;
}
inline bool fp8_run_auth_active() noexcept {
  return fp8_run_auth_depth() > 0;
}
bool tc2_fp8_f16_acc_env_enabled() noexcept;
struct ScopedFp8RunAuth {
  bool active = false;
  explicit ScopedFp8RunAuth(bool enable) noexcept : active(enable) {
    if (active) ++fp8_run_auth_depth();
  }
  ~ScopedFp8RunAuth() noexcept {
    if (active) --fp8_run_auth_depth();
  }
  ScopedFp8RunAuth(const ScopedFp8RunAuth&) = delete;
  ScopedFp8RunAuth& operator=(const ScopedFp8RunAuth&) = delete;
};

struct Tc2TrunkRunParams {
  uint32_t mode = TC2_MODE_PAIR_ONLY;
  uint32_t preset = TC2_TAPE_TIER_1_CKPT_ONLY;
  uint32_t custom_save_mask = 0;
  uint32_t run_flags = 0;  // Immutable Tc2RunFlags captured at JAX trace time (0 = legacy getenv).
  uint8_t use_dropout = 0;
  uint8_t save_for_bwd = 1;
  uint8_t opm_first = 1;
  uint8_t ta_layout_mode = 0;
  uint8_t ta_db_atomic_mode = 0;
  float eps_tm_in = 1e-5f;
  float eps_tm_out = 1e-5f;
  float eps_ta = 1e-5f;
  float eps_pt = 1e-5f;
  float eps_msa = 1e-5f;
  int32_t block_tap_idx = -1;  // [-1, 47] diagnostic tap
  uint64_t mxfp8_slab_epoch = 0;  // Non-zero monotonic slab epoch for immutable sm_120a MXFP8 cache.
};

// Extra harness ping-pong scratch appended right after plan.peak_scratch_bytes.
// Keeps z/dz/m/dm buffers strictly disjoint from sublayer workspaces and __restrict__-safe.
uint64_t compute_harness_extra_scratch_bytes(
    const Tc2Dims& dims, uint32_t mode, uint32_t arch_id) noexcept;

// Pure C++20 1-block / 48-block drivers (no CUDA allocations; driven purely via Tc2ArchOps).
Tc2Status run_evoformer_fwd(
    const Tc2ArchOps* ops,
    const Tc2ExecContext& ctx,
    const Tc2Dims& dims,
    const Tc2MaskViews& masks,
    const Tc2TapePlan& plan,
    const Tc2TrunkRunParams& rp,
    Tc2ConstTensorView m_in,
    Tc2ConstTensorView z_in,
    const uint8_t* keep_main_msa_u8,   // [N_blocks, L, C_m] or nullptr
    const uint8_t* keep_main_pair_u8,  // [N_blocks, 4, L, C_z] or nullptr
    const float* msa_kr_f32,           // device scalar or nullptr
    const float* pair_kr_f32,          // device scalar or nullptr
    Tc2TensorView m_out,
    Tc2TensorView z_out,
    void* tap_out_ptr = nullptr,       // optional [L, L, C_z] BF16
    float* block_summary_ptr = nullptr // optional [N_blocks, 2] F32 (l2_norm, max_abs)
);

Tc2Status run_evoformer_bwd(
    const Tc2ArchOps* ops,
    const Tc2ExecContext& ctx,
    const Tc2Dims& dims,
    const Tc2MaskViews& masks,
    const Tc2TapePlan& plan,
    const Tc2TrunkRunParams& rp,
    const Tc2BackwardGradInputs& grads,
    const uint8_t* keep_main_msa_u8,
    const uint8_t* keep_main_pair_u8,
    const float* msa_kr_f32,
    const float* pair_kr_f32,
    Tc2TensorView dm_out,
    Tc2TensorView dz_out);

// Per-arch vtable getters & modular registration hooks for W3A-2/3/4.
const Tc2ArchOps* tc2_get_arch_ops_sm120a() noexcept;
const Tc2ArchOps* tc2_get_arch_ops_sm90a() noexcept;
const Tc2ArchOps* tc2_get_arch_ops_sm80(uint32_t arch_id) noexcept;

// Internal CUDA helpers implemented in kernels/common/weight_pack_tu.cu and adapters/*_tu.cu.
Tc2Status tc2_trunk_pack_block_sm120(const Tc2PackBlockArgs* args);
Tc2Status tc2_trunk_pack_block_sm90(const Tc2PackBlockArgs* args);
Tc2Status tc2_trunk_write_slab_header_async(
    void* slab_base,
    const Tc2WeightSlabHeader& header,
    const Tc2BlockWeightOffsets* block_offsets,
    uint32_t num_blocks,
    Tc2StreamHandle stream);
Tc2Status tc2_trunk_copy_async(
    void* dst, const void* src, uint64_t bytes, Tc2StreamHandle stream);
Tc2Status tc2_trunk_add_bf16_async(
    void* dst, const void* a, const void* b, uint64_t num_elems, Tc2StreamHandle stream);
Tc2Status tc2_trunk_pair_summary_async(
    const void* pair_bf16, uint64_t num_elems, float* out_l2_maxabs_2, Tc2StreamHandle stream);

// Shared W3A-3 shallow-MSA / OPM native kernels (kernels/common/msa_opm_tu.cu).
Tc2Status opm_fwd_native(const Tc2OpmFwdArgs* args);
Tc2Status opm_bwd_native(const Tc2OpmBwdArgs* args);
// W7-A4 dual-read OPM backward folding dz_pair + dz_mr and optional dm_res_add (S=2).
Tc2Status opm_bwd_dual_native(
    const Tc2OpmBwdArgs* args,
    const void* dz_out_b_ptr,
    uint64_t dz_out_b_bytes,
    const void* dm_res_add_ptr,
    uint64_t dm_res_add_bytes);
Tc2Status msa_row_fwd_native(const Tc2MsaRowFwdArgs* args);
Tc2Status msa_row_bwd_native(const Tc2MsaRowBwdArgs* args);
// V7-EXACT dispatchers defined in engine/evoformer_48.cpp (route to W5-MR v2 with legacy opt-out).
Tc2Status tc2_v7_msa_row_fwd(const Tc2MsaRowFwdArgs* args);
Tc2Status tc2_v7_msa_row_bwd(const Tc2MsaRowBwdArgs* args);
Tc2Status msa_col_fwd_native(const Tc2MsaColFwdArgs* args);
Tc2Status msa_col_bwd_native(const Tc2MsaColBwdArgs* args);
Tc2Status msa_trans_fwd_native(const Tc2MsaTransFwdArgs* args);
Tc2Status msa_trans_bwd_native(const Tc2MsaTransBwdArgs* args);

#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
Tc2Status tc2_sm90a_trimul_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_sm90a_trimul_bwd(const Tc2TriMulBwdArgs* args);
Tc2Status tc2_sm90a_triattn_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_sm90a_triattn_bwd(const Tc2TriAttnBwdArgs* args);
Tc2Status tc2_sm90a_trimul_dispatch_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_sm90a_trimul_dispatch_bwd(const Tc2TriMulBwdArgs* args);
Tc2Status tc2_sm90a_triattn_dispatch_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_sm90a_triattn_dispatch_bwd(const Tc2TriAttnBwdArgs* args);
Tc2Status pair_trans_sm90a_fwd(const Tc2PairTransFwdArgs* args);
Tc2Status pair_trans_sm90a_bwd(const Tc2PairTransBwdArgs* args);
Tc2Status tc2_sm90a_warmup_all();
Tc2Status tc2_w5_warmup_arch_device(int dev, Tc2StreamHandle stream) noexcept;
#else
Tc2Status tc2_sm120a_trimul_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_sm120a_trimul_bwd(const Tc2TriMulBwdArgs* args);
Tc2Status tc2_sm120a_triattn_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_sm120a_triattn_bwd(const Tc2TriAttnBwdArgs* args);
Tc2Status tc2_sm120a_triattn_opt_dispatch_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_sm120a_triattn_opt_dispatch_bwd(const Tc2TriAttnBwdArgs* args);
Tc2Status pair_trans_sm120a_fwd(const Tc2PairTransFwdArgs* args);
Tc2Status pair_trans_sm120a_bwd(const Tc2PairTransBwdArgs* args);
Tc2Status tc2_sm120a_trimul_warmup();
Tc2Status tc2_sm120a_triattn_warmup();
Tc2Status tc2_w5_warmup_arch_device(int dev, Tc2StreamHandle stream) noexcept;
Tc2Status tc2_w5_warmup_blas_device(void* cublas_ws, uint64_t bytes, Tc2StreamHandle stream) noexcept;
#endif

}  // namespace tc2::trunk

#if defined(TC2_HAS_CUDA)
namespace tc2::sm90a_short {
#if defined(__CUDACC__)
cudaError_t warmup_trimul_small(cudaStream_t stream);
cudaError_t warmup_triattn_short(cudaStream_t stream);
#endif
Tc2Status tc2_sm90a_trimul_small_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_sm90a_trimul_small_bwd(const Tc2TriMulBwdArgs* args);
Tc2Status tc2_sm90a_triattn_short_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_sm90a_triattn_short_bwd(const Tc2TriAttnBwdArgs* args);
}  // namespace tc2::sm90a_short

namespace tc2::sm90a_fused_tm {
#if defined(__CUDACC__)
cudaError_t warmup_trimul_fused(cudaStream_t stream);
#endif
Tc2Status tc2_sm90a_trimul_fused_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_sm90a_trimul_fused_bwd(const Tc2TriMulBwdArgs* args);
}  // namespace tc2::sm90a_fused_tm

namespace tc2::sm90a_fused_ta {
#if defined(__CUDACC__)
cudaError_t warmup_triattn_fused_bwd(cudaStream_t stream);
#endif
Tc2Status tc2_sm90a_triattn_fused_bwd(const Tc2TriAttnBwdArgs* args);
}  // namespace tc2::sm90a_fused_ta

extern "C" {
Tc2Status tc2_trunk_msa_opm_warmup(int dev);
#if TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100
Tc2Status tc2_trunk_pt_warmup_sm90a(int dev);
#else
Tc2Status tc2_trunk_pt_warmup_sm120a(int dev);
int tc2_sm120a_triattn_opt_warmup(void* stream);
Tc2Status tc2_sm120a_triattn_opt_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_sm120a_triattn_opt_bwd(const Tc2TriAttnBwdArgs* args);
int tc2_sm120a_trimul_opt_warmup(void* stream);
int tc2_sm120a_trimul_opt_warmup_blas(void* cublas_ws, size_t cublas_ws_bytes, void* stream);
Tc2Status tc2_sm120a_trimul_opt_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_sm120a_trimul_opt_bwd(const Tc2TriMulBwdArgs* args);
#endif
}  // extern "C"

#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
namespace tc2::trunk {
Tc2Status tc2_sm120a_trimul_warmup_blas(void* cublas_ws, uint64_t bytes, Tc2StreamHandle stream);
}  // namespace tc2::trunk
#endif
#endif
