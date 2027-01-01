/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Zero-CUDA thin PyTorch C++ bridge for Ariax Formers C-ABI v2.1.
 *
 * Architectural invariants:
 *   1. ZERO nvcc / CUDA kernel code and ZERO cudaMalloc / cublas* calls.
 *   2. ONE registration authority: exposes raw bridge functions via
 *      PYBIND11_MODULE; schemas, FakeTensor meta kernels, and autograd are
 *      registered exclusively in Python via torch.library.custom_op.
 *   3. Allocates transient scratch via at::empty (PyTorch CUDACachingAllocator)
 *      and returns freshly allocated output tensors (zero hidden mutation).
 *   4. Passes c10::cuda::getCurrentCUDAStream(dev).stream() straight to
 *      afm_pf_*(&args, stream) and checks afm_pf_api_version() == AFM_PF_API_VERSION.
 *   5. Compiles cleanly without CUDA headers in CPU-stub mode.
 */
#include "afm_torch_contract.hpp"
#include "abi/afm_esmc_api.h"
#include "abi/afm_mpnn_api.h"
#include "abi/afm_ipa_api.h"
#include "abi/afm_sparse_edge_api.h"
#include "abi/afm_pf_grad_v1.h"
#include "abi/afm_w8_v1.h"
#include "kernels/common/ecosystem_ext.cuh"

#include <ATen/ATen.h>
#include <torch/extension.h>

#ifdef AFM_TORCH_HAS_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#if defined(AFM_TORCH_HAS_CUDA) && !defined(_WIN32)
#include <dlfcn.h>
#endif

#ifndef AFM_TORCH_EXPORT
#if defined(_WIN32)
#define AFM_TORCH_EXPORT __declspec(dllexport)
#else
#define AFM_TORCH_EXPORT __attribute__((visibility("default")))
#endif
#endif

namespace {

using ariax_formers::torch_ext::kSlabAlignmentBytes;

// Bit 16 of AfmPfConfig.op_flags encodes per-block [num_blocks, H_s, L, L]
// precomputed bias in DiffusionTransformer; kept local so the bridge compiles
// cleanly both before and after the core ABI header adds the macro.
constexpr uint64_t kPerBlockBiasFlag = (1ULL << 16);
constexpr int64_t kRequiredOpmC = 32;

// Wave 11 op_flags bits 32..37 (guarded for clean standalone compilation before
// Track A's afm_pairformer_v2_api.h update is merged).
#ifndef AFM_PF_OP_DIFF_QK_NORM
[[maybe_unused]] constexpr uint64_t kAfmOpDiffQkNorm = (1ULL << 32);
[[maybe_unused]] constexpr uint64_t kAfmOpDiffPostLnorm = (1ULL << 33);
[[maybe_unused]] constexpr uint64_t kAfmOpAtomKvChained = (1ULL << 34);
[[maybe_unused]] constexpr uint64_t kAfmOpAtomKvParallel = (1ULL << 35);
[[maybe_unused]] constexpr uint64_t kAfmOpAtomSwaRope = (1ULL << 36);
[[maybe_unused]] constexpr uint64_t kAfmOpDiffSwigluSwapAb = (1ULL << 37);
#else
[[maybe_unused]] constexpr uint64_t kAfmOpDiffQkNorm = AFM_PF_OP_DIFF_QK_NORM;
[[maybe_unused]] constexpr uint64_t kAfmOpDiffPostLnorm = AFM_PF_OP_DIFF_POST_LNORM;
[[maybe_unused]] constexpr uint64_t kAfmOpAtomKvChained = AFM_PF_OP_ATOM_KV_CHAINED;
[[maybe_unused]] constexpr uint64_t kAfmOpAtomKvParallel = AFM_PF_OP_ATOM_KV_PARALLEL;
[[maybe_unused]] constexpr uint64_t kAfmOpAtomSwaRope = AFM_PF_OP_ATOM_SWA_ROPE;
[[maybe_unused]] constexpr uint64_t kAfmOpDiffSwigluSwapAb = AFM_PF_OP_DIFF_SWIGLU_SWAP_AB;
#endif

inline void validate_mask_provenance_flags(uint64_t op_flags) {
  const bool all_valid = (op_flags & AFM_PF_OP_MASK_ALL_VALID) != 0ULL;
  const bool sep_padded = (op_flags & AFM_PF_OP_MASK_SEPARABLE_PADDED) != 0ULL;
  TORCH_CHECK(
      !(all_valid && sep_padded),
      "AFM_PF_OP_MASK_ALL_VALID and AFM_PF_OP_MASK_SEPARABLE_PADDED are mutually exclusive");
}

inline const char* route_kind_name(uint32_t rk) {
  switch (rk) {
    case AFM_PF_ROUTE_NONE: return "NONE";
    case AFM_PF_ROUTE_V1_SM120A: return "V1_SM120A";
    case AFM_PF_ROUTE_V1_SM90A: return "V1_SM90A";
    case AFM_PF_ROUTE_V1_SM80: return "V1_SM80";
    case AFM_PF_ROUTE_GENERIC_C128: return "GENERIC_C128";
    case AFM_PF_ROUTE_GENERIC_C256: return "GENERIC_C256";
    case AFM_PF_ROUTE_DIFFUSION: return "DIFFUSION";
    case AFM_PF_ROUTE_MSA_MODULE: return "MSA_MODULE";
    default: return "UNKNOWN";
  }
}

[[maybe_unused]] inline std::string afm_pf_status_str(
    int32_t rc, uint32_t arch_id = 0u, uint64_t op_flags = 0ULL) {
  const char* base = "UNKNOWN";
  switch (rc) {
    case AFM_PF_OK: base = "OK"; break;
    case AFM_PF_ERR_INVALID_ARG: base = "INVALID_ARG"; break;
    case AFM_PF_ERR_UNSUPPORTED_ARCH: base = "UNSUPPORTED_ARCH"; break;
    case AFM_PF_ERR_OOM: base = "OOM"; break;
    case AFM_PF_ERR_OVERFLOW: base = "OVERFLOW"; break;
    case AFM_PF_ERR_CAPTURE_UNSAFE: base = "CAPTURE_UNSAFE"; break;
    case AFM_PF_ERR_CUDA: base = "CUDA"; break;
    case AFM_PF_ERR_UNSUPPORTED: base = "UNSUPPORTED"; break;
    default: base = "UNKNOWN"; break;
  }
  if (rc != AFM_PF_ERR_UNSUPPORTED_ARCH) {
    return std::string(base);
  }
  std::string msg(base);
  if (op_flags != 0ULL) {
    const uint64_t sm120_mask = AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_TRIMUL_MXFP8;
    const uint64_t sm89_mask =
        AFM_PF_OP_FAST_FP8_F16 | AFM_PF_OP_COMP_HBM_STORAGE | AFM_PF_OP_DIFF_PRECOMP_E4M3_BIAS;
    if ((op_flags & sm120_mask) != 0ULL) {
      msg += " (FAST_MXFP8/TRIMUL_MXFP8 requires sm_120a";
      if (arch_id > 0u) {
        msg += ", got arch_id=" + std::to_string(arch_id);
      }
      msg += ")";
      return msg;
    }
    if ((op_flags & sm89_mask) != 0ULL) {
      msg += " (FAST_FP8_F16/COMP_HBM_STORAGE/DIFF_PRECOMP_E4M3_BIAS requires sm_89+";
      if (arch_id > 0u) {
        msg += ", got arch_id=" + std::to_string(arch_id);
      }
      msg += ")";
      return msg;
    }
  }
  if (arch_id > 0u) {
    msg += " (arch_id=" + std::to_string(arch_id) + ")";
  }
  return msg;
}

inline bool is_aligned_ptr(const void* ptr, uint64_t align) {
  if (ptr == nullptr || align == 0) {
    return ptr != nullptr;
  }
  return (reinterpret_cast<uintptr_t>(ptr) % static_cast<uintptr_t>(align)) == 0;
}

inline void check_api_version() {
#ifdef AFM_TORCH_HAS_CUDA
  const uint32_t got = afm_pf_api_version();
  TORCH_CHECK(
      got == AFM_PF_API_VERSION,
      "ariax_formers core C-ABI mismatch: expected AFM_PF_API_VERSION=",
      AFM_PF_API_VERSION,
      ", got ",
      got);
#else
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
#endif
}

inline void check_cuda_dtype(
    const at::Tensor& t,
    at::ScalarType expected,
    const char* name,
    int64_t dev_idx) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.get_device() == dev_idx, name, " must reside on CUDA device ", dev_idx);
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(
      t.scalar_type() == expected,
      name,
      " must have dtype ",
      expected,
      ", got ",
      t.scalar_type());
}

inline void check_cuda_bf16(const at::Tensor& t, const char* name, int64_t dev_idx) {
  check_cuda_dtype(t, at::kBFloat16, name, dev_idx);
}

inline void check_cuda_u8_aligned(
    const at::Tensor& t,
    const char* name,
    int64_t dev_idx,
    bool check_align) {
  check_cuda_dtype(t, at::kByte, name, dev_idx);
  if (check_align && t.numel() > 0) {
    TORCH_CHECK(
        is_aligned_ptr(t.data_ptr(), kSlabAlignmentBytes),
        name,
        " data pointer must be ",
        kSlabAlignmentBytes,
        "-byte aligned");
  }
}

#ifdef AFM_TORCH_HAS_CUDA
inline void* current_stream_ptr(int64_t dev_idx) {
  return static_cast<void*>(
      c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx)).stream());
}

inline uint32_t arch_id_from_props(const cudaDeviceProp* props) {
  TORCH_CHECK(props != nullptr, "CUDA device properties pointer is null");
  const int major = props->major;
  const int minor = props->minor;
  if (major == 8 && minor == 0) return 80u;
  if (major == 8 && minor == 6) return 86u;
  if (major == 8 && minor == 9) return 89u;
  if (major == 9 && minor == 0) return 90u;
  if (major == 10 && minor == 0) return 100u;
  if (major == 12 && minor == 0) return 120u;
  TORCH_CHECK(false, "Unsupported CUDA compute capability SM ", major, ".", minor);
}

inline uint32_t detect_arch_id(int64_t dev_idx) {
  return arch_id_from_props(at::cuda::getDeviceProperties(static_cast<c10::DeviceIndex>(dev_idx)));
}

inline uint32_t detect_current_arch_id() {
  return arch_id_from_props(at::cuda::getCurrentDeviceProperties());
}

inline at::Tensor ensure_u8_mask(const at::Tensor& t, const char* name, int64_t dev_idx) {
  if (!t.defined() || t.numel() == 0) {
    return at::Tensor{};
  }
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.get_device() == dev_idx, name, " must reside on CUDA device ", dev_idx);
  if (t.scalar_type() == at::kByte) {
    return t.is_contiguous() ? t : t.contiguous();
  }
  return (t > 0.5).to(at::kByte).contiguous();
}

inline at::Tensor alloc_aligned_u8(const at::TensorOptions& opts, uint64_t nbytes) {
  if (nbytes == 0ULL) {
    return at::empty({0}, opts.dtype(at::kByte));
  }
  // PyTorch CUDACachingAllocator normally returns 512B-aligned pointers; slice if needed.
  at::Tensor buf = at::empty({static_cast<int64_t>(nbytes)}, opts.dtype(at::kByte));
  if (is_aligned_ptr(buf.data_ptr(), kSlabAlignmentBytes)) {
    return buf;
  }
  at::Tensor padded =
      at::empty({static_cast<int64_t>(nbytes + kSlabAlignmentBytes)}, opts.dtype(at::kByte));
  const uintptr_t addr = reinterpret_cast<uintptr_t>(padded.data_ptr());
  const uintptr_t rem = addr % static_cast<uintptr_t>(kSlabAlignmentBytes);
  const int64_t off = rem == 0 ? 0 : static_cast<int64_t>(kSlabAlignmentBytes - rem);
  return padded.narrow(0, off, static_cast<int64_t>(nbytes));
}

using AfmPfAtomWindowAttnFwdFn = int32_t (*)(const AfmPfAtomWindowAttnArgs*, void*);

template <typename Fn>
inline Fn resolve_core_sym(const char* sym_name) {
#if defined(_WIN32)
  (void)sym_name;
  return nullptr;
#else
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&afm_pf_api_version), &info) != 0 &&
      info.dli_fname != nullptr) {
    void* handle = dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_LAZY);
    if (handle != nullptr) {
      void* sym = dlsym(handle, sym_name);
      dlclose(handle);
      if (sym != nullptr) {
        Fn out = nullptr;
        std::memcpy(&out, &sym, sizeof(out));
        return out;
      }
    }
  }
  void* sym = dlsym(RTLD_DEFAULT, sym_name);
  if (sym != nullptr) {
    Fn out = nullptr;
    std::memcpy(&out, &sym, sizeof(out));
    return out;
  }
  return nullptr;
#endif
}

inline AfmPfAtomWindowAttnFwdFn resolve_atom_window_attn_fwd() {
  static AfmPfAtomWindowAttnFwdFn fn = []() -> AfmPfAtomWindowAttnFwdFn {
#if defined(_WIN32)
    return &afm_pf_atom_window_attn_fwd;
#else
    return resolve_core_sym<AfmPfAtomWindowAttnFwdFn>("afm_pf_atom_window_attn_fwd");
#endif
  }();
  return fn;
}

// Wave 16 dlsym resolvers (graceful nullptr when older core .so is loaded).
using AfmEdgeReduceFwdExFn = int32_t (*)(const AfmEdgeReduceFwdArgsV1*, uint32_t, void*);
using AfmEdgeReduceBwdExFn = int32_t (*)(const AfmEdgeReduceBwdArgsV1*, uint32_t, void*);
using AfmEsmcFwdCombineFn =
    int32_t (*)(const AfmEsmcFwdArgs*, const float*, void*, uint8_t, void*);
using AfmPfGradVersionV1Fn = uint32_t (*)(void);
using AfmPfGradQueryV1Fn =
    int32_t (*)(const AfmPfGradSpecV1*, const AfmPfConfig*, AfmPfGradSizesV1*);
using AfmPfGradSaveV1Fn = int32_t (*)(const AfmPfGradCallV1*, void*);
using AfmPfGradBwdV1Fn = int32_t (*)(const AfmPfGradCallV1*, void*);
using AfmPfGradRouteStatsV1Fn = int32_t (*)(AfmPfGradRouteStatsV1*, uint32_t);
using AfmW8QueryV1Fn = int32_t (*)(AfmW8PlanV1*);
using AfmW8PackV1Fn = int32_t (*)(const AfmW8PlanV1*, void*);
using AfmW8FwdV1Fn = int32_t (*)(const AfmW8PlanV1*, void*);
using AfmEcoRope3dFn = int32_t (*)(const AfmEcoRope3dArgsV1*, void*);
using AfmEcoRfd4RmsAdaLnFn = int32_t (*)(const AfmEcoRfd4RmsAdaLnArgsV1*, void*);
using AfmEcoChai1PairMergeFn = int32_t (*)(const AfmEcoChai1PairMergeArgsV1*, void*);
using AfmEcoEsm3GeomAttnFn = int32_t (*)(const AfmEcoEsm3GeomAttnArgsV1*, void*);

inline AfmEdgeReduceFwdExFn resolve_edge_reduce_fwd_ex() {
  static AfmEdgeReduceFwdExFn fn = resolve_core_sym<AfmEdgeReduceFwdExFn>(
      "afm_edge_message_reduce_fwd_ex");
  return fn;
}
inline AfmEdgeReduceBwdExFn resolve_edge_reduce_bwd_ex() {
  static AfmEdgeReduceBwdExFn fn = resolve_core_sym<AfmEdgeReduceBwdExFn>(
      "afm_edge_message_reduce_bwd_ex");
  return fn;
}
inline AfmEsmcFwdCombineFn resolve_esmc_fwd_combine() {
  static AfmEsmcFwdCombineFn fn = resolve_core_sym<AfmEsmcFwdCombineFn>(
      "afm_esmc_fwd_combine");
  return fn;
}
inline AfmPfGradVersionV1Fn resolve_pf_grad_version_v1() {
  static AfmPfGradVersionV1Fn fn = resolve_core_sym<AfmPfGradVersionV1Fn>(
      "afm_pf_grad_version_v1");
  return fn;
}
inline AfmPfGradQueryV1Fn resolve_pf_grad_query_v1() {
  static AfmPfGradQueryV1Fn fn = resolve_core_sym<AfmPfGradQueryV1Fn>(
      "afm_pf_grad_query_v1");
  return fn;
}
inline AfmPfGradSaveV1Fn resolve_pf_grad_save_v1() {
  static AfmPfGradSaveV1Fn fn = resolve_core_sym<AfmPfGradSaveV1Fn>(
      "afm_pf_grad_save_v1");
  return fn;
}
inline AfmPfGradBwdV1Fn resolve_pf_grad_bwd_v1() {
  static AfmPfGradBwdV1Fn fn = resolve_core_sym<AfmPfGradBwdV1Fn>(
      "afm_pf_grad_bwd_v1");
  return fn;
}
inline AfmPfGradRouteStatsV1Fn resolve_pf_grad_route_stats_v1() {
  static AfmPfGradRouteStatsV1Fn fn = resolve_core_sym<AfmPfGradRouteStatsV1Fn>(
      "afm_pf_grad_route_stats_v1");
  return fn;
}
inline AfmW8QueryV1Fn resolve_w8_query_v1() {
  static AfmW8QueryV1Fn fn = resolve_core_sym<AfmW8QueryV1Fn>("afm_core_w8_query_v1");
  return fn;
}
inline AfmW8PackV1Fn resolve_w8_pack_v1() {
  static AfmW8PackV1Fn fn = resolve_core_sym<AfmW8PackV1Fn>("afm_core_w8_pack_v1");
  return fn;
}
inline AfmW8FwdV1Fn resolve_w8_fwd_v1() {
  static AfmW8FwdV1Fn fn = resolve_core_sym<AfmW8FwdV1Fn>("afm_core_w8_fwd_v1");
  return fn;
}
inline AfmEcoRope3dFn resolve_eco_rope3d_fwd() {
  static AfmEcoRope3dFn fn = resolve_core_sym<AfmEcoRope3dFn>("afm_eco_axial_rope3d_fwd");
  return fn;
}
inline AfmEcoRope3dFn resolve_eco_rope3d_bwd() {
  static AfmEcoRope3dFn fn = resolve_core_sym<AfmEcoRope3dFn>("afm_eco_axial_rope3d_bwd");
  return fn;
}
inline AfmEcoRfd4RmsAdaLnFn resolve_eco_rfd4_rms_adaln_fwd() {
  static AfmEcoRfd4RmsAdaLnFn fn = resolve_core_sym<AfmEcoRfd4RmsAdaLnFn>(
      "afm_eco_rfd4_rms_adaln_fwd");
  return fn;
}
inline AfmEcoChai1PairMergeFn resolve_eco_chai1_pair_merge() {
  static AfmEcoChai1PairMergeFn fn = resolve_core_sym<AfmEcoChai1PairMergeFn>(
      "afm_eco_chai1_parallel_pair_merge");
  return fn;
}
inline AfmEcoEsm3GeomAttnFn resolve_eco_esm3_geom_attn_fwd() {
  static AfmEcoEsm3GeomAttnFn fn = resolve_core_sym<AfmEcoEsm3GeomAttnFn>(
      "afm_eco_esm3_geom_attn_fwd");
  return fn;
}
#endif

inline bool checked_align256_u64(uint64_t n, uint64_t* out) {
  if (n > std::numeric_limits<uint64_t>::max() - 255ULL) {
    return false;
  }
  *out = (n + 255ULL) & ~255ULL;
  return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
  if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) {
    return false;
  }
  *out = a * b;
  return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out) {
  if (b > std::numeric_limits<uint64_t>::max() - a) {
    return false;
  }
  *out = a + b;
  return true;
}

inline const char* validate_atom_window_bounds(
    int64_t bsz,
    int64_t n_atoms,
    int64_t c_atom,
    int64_t h_heads,
    int64_t d_head,
    int64_t w_windows,
    bool has_q_starts,
    bool has_bias,
    int64_t c_atompair,
    bool use_e4m3,
    int64_t* eff_w_out,
    int64_t* hd_out,
    uint64_t* scratch_bytes_out) {
  constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
  constexpr int64_t kMaxGridYZ = 65535;
  const int64_t max_batch = std::min<int64_t>(static_cast<int64_t>(AFM_PF_MAX_BATCH), kMaxGridYZ);
  if (bsz < 1 || bsz > max_batch) {
    return "a_in batch size B out of supported bounds";
  }
  if (n_atoms < 1 || n_atoms > kMaxInt32) {
    return "a_in N_atoms must be in [1, INT32_MAX]";
  }
  if (c_atom < 1 || c_atom > kMaxInt32) {
    return "a_in C_atom must be in [1, INT32_MAX]";
  }
  if (h_heads < 1 || h_heads > kMaxGridYZ) {
    return "h_heads must be in [1, 65535]";
  }
  if (d_head < 1 || d_head > 64) {
    return "d_head must be in [1, 64]";
  }
  if (has_q_starts) {
    return "atom_window_attn_fwd native CUDA path requires empty q_window_start for complete, disjoint default windows";
  }
  const int64_t full_w = (n_atoms + 31) / 32;
  if (w_windows != 0 && w_windows != full_w) {
    return "atom_window_attn_fwd native CUDA path requires complete disjoint window coverage (w_windows == 0 or ceil(N_atoms / 32))";
  }
  uint64_t hd_u = 0ULL;
  uint64_t hd4_u = 0ULL;
  uint64_t bn_u = 0ULL;
  if (!checked_mul_u64(static_cast<uint64_t>(h_heads), static_cast<uint64_t>(d_head), &hd_u) ||
      hd_u > static_cast<uint64_t>(kMaxInt32) ||
      !checked_mul_u64(4ULL, hd_u, &hd4_u) ||
      hd4_u > static_cast<uint64_t>(kMaxInt32)) {
    return "atom_window_attn_fwd H*D or 4*H*D exceeds INT32_MAX";
  }
  if (!checked_mul_u64(static_cast<uint64_t>(bsz), static_cast<uint64_t>(n_atoms), &bn_u) ||
      bn_u > static_cast<uint64_t>(kMaxInt32)) {
    return "atom_window_attn_fwd B*N_atoms exceeds INT32_MAX";
  }
  uint64_t a_out_elems = 0ULL;
  if (!checked_mul_u64(bn_u, static_cast<uint64_t>(c_atom), &a_out_elems) ||
      a_out_elems > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return "atom_window_attn_fwd output element count overflow";
  }
  if (!has_bias && (c_atompair < 1 || c_atompair > kMaxInt32)) {
    return "z_atom_in C_atompair must be in [1, INT32_MAX]";
  }
  uint64_t bias_elems_u = 0ULL;
  uint64_t bias_raw_u = 0ULL;
  uint64_t bias_b = 0ULL;
  if (!checked_mul_u64(static_cast<uint64_t>(full_w), static_cast<uint64_t>(h_heads), &bias_elems_u) ||
      !checked_mul_u64(bias_elems_u, 32ULL * 128ULL, &bias_elems_u) ||
      bias_elems_u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
      !checked_mul_u64(bias_elems_u, 2ULL, &bias_raw_u)) {
    return "atom_window_attn_fwd bias size overflow";
  }
  if (!has_bias && !checked_align256_u64(bias_raw_u, &bias_b)) {
    return "atom_window_attn_fwd bias scratch alignment overflow";
  }
  uint64_t qkvg_elems = 0ULL;
  uint64_t qkvg_raw = 0ULL;
  uint64_t qkvg_b = 0ULL;
  uint64_t o_elems = 0ULL;
  uint64_t o_raw = 0ULL;
  uint64_t o_attn_b = 0ULL;
  uint64_t e4m3_b = 0ULL;
  uint64_t scales_b = 0ULL;
  if (!checked_mul_u64(bn_u, hd4_u, &qkvg_elems) ||
      !checked_mul_u64(qkvg_elems, 2ULL, &qkvg_raw) ||
      !checked_align256_u64(qkvg_raw, &qkvg_b) ||
      !checked_mul_u64(bn_u, hd_u, &o_elems) ||
      !checked_mul_u64(o_elems, 2ULL, &o_raw) ||
      !checked_align256_u64(o_raw, &o_attn_b)) {
    return "atom_window_attn_fwd scratch overflow";
  }
  if (use_e4m3) {
    if (!checked_align256_u64(qkvg_elems, &e4m3_b) ||
        !checked_align256_u64(4ULL * static_cast<uint64_t>(h_heads) * 4ULL, &scales_b)) {
      return "atom_window_attn_fwd e4m3 scratch overflow";
    }
  }
  uint64_t scratch_bytes = 0ULL;
  if (!checked_add_u64(scratch_bytes, bias_b, &scratch_bytes) ||
      !checked_add_u64(scratch_bytes, qkvg_b, &scratch_bytes) ||
      !checked_add_u64(scratch_bytes, e4m3_b, &scratch_bytes) ||
      !checked_add_u64(scratch_bytes, scales_b, &scratch_bytes) ||
      !checked_add_u64(scratch_bytes, o_attn_b, &scratch_bytes) ||
      scratch_bytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - kSlabAlignmentBytes) {
    return "atom_window_attn_fwd total scratch overflow";
  }
  if (eff_w_out != nullptr) *eff_w_out = full_w;
  if (hd_out != nullptr) *hd_out = static_cast<int64_t>(hd_u);
  if (scratch_bytes_out != nullptr) *scratch_bytes_out = scratch_bytes;
  return nullptr;
}

inline uint32_t resolve_arch_id(int64_t arch_id, bool has_dev, int64_t dev_idx) {
  if (arch_id > 0) {
    return static_cast<uint32_t>(arch_id);
  }
#ifdef AFM_TORCH_HAS_CUDA
  return has_dev ? detect_arch_id(dev_idx) : detect_current_arch_id();
#else
  (void)has_dev;
  (void)dev_idx;
  return 0u;
#endif
}

inline uint32_t resolve_and_validate_esmc_arch_id(
    int64_t arch_id, bool has_dev, int64_t dev_idx) {
  if (has_dev) {
#ifdef AFM_TORCH_HAS_CUDA
    const uint32_t dev_arch = detect_arch_id(dev_idx);
    if (arch_id > 0) {
      TORCH_CHECK(
          static_cast<uint32_t>(arch_id) == dev_arch,
          "ESMC arch_id override (",
          arch_id,
          ") does not match active CUDA device SM arch (",
          dev_arch,
          ")");
    }
    return dev_arch;
#else
    (void)dev_idx;
    return arch_id > 0 ? static_cast<uint32_t>(arch_id) : 0u;
#endif
  }
  return resolve_arch_id(arch_id, /*has_dev=*/false, /*dev_idx=*/0);
}

inline uint32_t resolve_trans_factor(
    int64_t c_z,
    int64_t c_s,
    int64_t c_m,
    int64_t pair_trans_hidden,
    int64_t single_trans_hidden,
    int64_t msa_trans_hidden,
    int64_t explicit_tf) {
  int64_t chosen = 0;
  auto check_one = [&](int64_t c, int64_t hidden, const char* label, bool allow_asym) {
    if (c <= 0 || hidden <= 0) {
      return;
    }
    TORCH_CHECK(
        (hidden % c) == 0,
        label,
        " hidden size ",
        hidden,
        " is not divisible by channel width ",
        c);
    const int64_t tf = hidden / c;
    TORCH_CHECK(
        tf == 2 || tf == 4,
        label,
        " transition expansion factor must be 2 or 4, got ",
        tf,
        " (hidden=",
        hidden,
        ", c=",
        c,
        ")");
    if (allow_asym) {
      return;
    }
    if (chosen == 0) {
      chosen = tf;
    } else {
      TORCH_CHECK(
          tf == chosen,
          "Inconsistent transition expansion factor for ",
          label,
          ": expected ",
          chosen,
          ", got ",
          tf);
    }
  };
  if (explicit_tf > 0) {
    TORCH_CHECK(
        explicit_tf == 2 || explicit_tf == 4,
        "trans_factor must be 2 or 4, got ",
        explicit_tf);
    chosen = explicit_tf;
  }
  check_one(c_z, pair_trans_hidden, "pair_trans", /*allow_asym=*/false);
  check_one(c_m, msa_trans_hidden, "msa_trans", /*allow_asym=*/false);
  check_one(c_s, single_trans_hidden, "single_trans", /*allow_asym=*/(chosen != 0));
  if (chosen == 0 && c_s > 0 && single_trans_hidden > 0) {
    chosen = single_trans_hidden / c_s;
  }
  return static_cast<uint32_t>(chosen > 0 ? chosen : 4);
}

inline void set_cfg_single_trans_factor_if_asym(
    AfmPfConfig& cfg,
    int64_t c_s,
    int64_t single_trans_hidden,
    uint32_t base_tf) {
  if (c_s <= 0 || single_trans_hidden <= 0) {
    afm_pf_set_single_trans_factor(&cfg, 0u);
    return;
  }
  TORCH_CHECK(
      (single_trans_hidden % c_s) == 0,
      "single_trans hidden size ", single_trans_hidden,
      " is not divisible by channel width ", c_s);
  const int64_t st_tf = single_trans_hidden / c_s;
  TORCH_CHECK(
      st_tf == 2 || st_tf == 4,
      "single_trans transition expansion factor must be 2 or 4, got ", st_tf);
  afm_pf_set_single_trans_factor(
      &cfg, (static_cast<uint32_t>(st_tf) == base_tf) ? 0u : static_cast<uint32_t>(st_tf));
}

inline void validate_c_opm(int64_t model_kind, int64_t c_opm) {
  if (model_kind == AFM_PF_MODEL_MSA_PAIRFORMER) {
    TORCH_CHECK(
        c_opm == kRequiredOpmC,
        "Unsupported c_opm=",
        c_opm,
        "; native MSA OPM requires c_opm == ",
        kRequiredOpmC);
  } else {
    TORCH_CHECK(
        c_opm == 0 || c_opm == kRequiredOpmC,
        "Unsupported c_opm=",
        c_opm,
        "; expected 0 or ",
        kRequiredOpmC);
  }
}

inline void check_shape_1d(const at::Tensor& t, int64_t n, const std::string& key) {
  TORCH_CHECK(
      n > 0 && t.dim() == 1 && t.size(0) == n,
      key,
      " must have shape [",
      n,
      "], got ",
      t.sizes());
}

inline void check_shape_2d(
    const at::Tensor& t,
    int64_t rows,
    int64_t cols,
    const std::string& key) {
  TORCH_CHECK(
      rows > 0 && cols > 0 && t.dim() == 2 && t.size(0) == rows && t.size(1) == cols,
      key,
      " must have shape [",
      rows,
      ", ",
      cols,
      "], got ",
      t.sizes());
}

inline uint64_t compute_batched_tape_stride(uint64_t lane_bytes, int64_t bsz) {
  if (lane_bytes == 0ULL) {
    return 0ULL;
  }
  if (bsz <= 1) {
    return lane_bytes;
  }
  TORCH_CHECK(
      lane_bytes <= std::numeric_limits<uint64_t>::max() - (kSlabAlignmentBytes - 1ULL),
      "pairformer lane tape size overflow");
  return (lane_bytes + (kSlabAlignmentBytes - 1ULL)) & ~(kSlabAlignmentBytes - 1ULL);
}

inline uint64_t compute_batched_tape_total(uint64_t lane_stride, int64_t bsz) {
  if (lane_stride == 0ULL || bsz <= 0) {
    return 0ULL;
  }
  const uint64_t max_bytes =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - kSlabAlignmentBytes;
  TORCH_CHECK(
      static_cast<uint64_t>(bsz) <= max_bytes / lane_stride,
      "batched pairformer tape size overflow for B=",
      bsz,
      ", lane_stride=",
      lane_stride);
  return static_cast<uint64_t>(bsz) * lane_stride;
}

inline void validate_pair_and_seq_shapes(
    const at::Tensor& z,
    const at::Tensor& s,
    const at::Tensor& seq_mask,
    const at::Tensor& pair_mask,
    bool has_single,
    int64_t* out_l,
    int64_t* out_c_z,
    int64_t* out_c_s,
    int64_t* out_b = nullptr) {
  const bool allow_batch = (out_b != nullptr);
  TORCH_CHECK(
      z.dim() == 3 || z.dim() == 4,
      allow_batch ? "z must have shape [L, L, C_z] or [B, L, L, C_z], got "
                  : "z must have shape [L, L, C_z] or [1, L, L, C_z], got ",
      z.sizes());
  int64_t bsz = 1;
  if (z.dim() == 4) {
    if (allow_batch) {
      bsz = z.size(0);
      TORCH_CHECK(
          bsz >= 1 && bsz <= static_cast<int64_t>(AFM_PF_MAX_BATCH),
          "z batch size must be in [1, ",
          AFM_PF_MAX_BATCH,
          "], got ",
          bsz);
    } else {
      TORCH_CHECK(z.size(0) == 1, "z batch size must be 1, got ", z.size(0));
    }
  }
  const int64_t l1 = z.size(-3);
  const int64_t l2 = z.size(-2);
  const int64_t c_z = z.size(-1);
  TORCH_CHECK(
      l1 > 0 && l1 == l2,
      allow_batch ? "z must be square [L, L, C_z] or [B, L, L, C_z], got "
                  : "z must be square [L, L, C_z] or [1, L, L, C_z], got ",
      z.sizes());
  TORCH_CHECK(c_z > 0, "z channel width C_z must be > 0");

  int64_t c_s = 0;
  if (has_single) {
    TORCH_CHECK(
        s.dim() == 2 || s.dim() == 3,
        allow_batch ? "s must have shape [L, C_s] or [B, L, C_s], got "
                    : "s must have shape [L, C_s] or [1, L, C_s], got ",
        s.sizes());
    if (s.dim() == 2) {
      TORCH_CHECK(
          bsz == 1,
          "s must have shape [B, L, C_s] when B > 1 (got B=",
          bsz,
          ", s=",
          s.sizes(),
          ")");
    } else {
      if (allow_batch) {
        TORCH_CHECK(
            s.size(0) == bsz,
            "s batch size must match z batch size=",
            bsz,
            ", got ",
            s.size(0));
      } else {
        TORCH_CHECK(s.size(0) == 1, "s batch size must be 1, got ", s.size(0));
      }
    }
    TORCH_CHECK(
        s.size(-2) == l1,
        "s seq_len must match z seq_len=",
        l1,
        ", got ",
        s.sizes());
    c_s = s.size(-1);
    TORCH_CHECK(c_s > 0, "s channel width C_s must be > 0");
  }

  if (seq_mask.defined() && seq_mask.numel() > 0) {
    TORCH_CHECK(
        seq_mask.dim() == 1 || seq_mask.dim() == 2,
        allow_batch ? "seq_mask must have shape [L], [1, L], or [B, L], got "
                    : "seq_mask must have shape [L] or [1, L], got ",
        seq_mask.sizes());
    if (seq_mask.dim() == 2) {
      if (allow_batch) {
        TORCH_CHECK(
            seq_mask.size(0) == 1 || seq_mask.size(0) == bsz,
            "seq_mask batch size must be 1 or match z batch size=",
            bsz,
            ", got ",
            seq_mask.size(0));
      } else {
        TORCH_CHECK(seq_mask.size(0) == 1, "seq_mask batch size must be 1, got ", seq_mask.size(0));
      }
    }
    TORCH_CHECK(
        seq_mask.size(-1) == l1,
        "seq_mask length must match z seq_len=",
        l1,
        ", got ",
        seq_mask.sizes());
  }

  if (pair_mask.defined() && pair_mask.numel() > 0) {
    TORCH_CHECK(
        pair_mask.dim() == 2 || pair_mask.dim() == 3,
        allow_batch ? "pair_mask must have shape [L, L], [1, L, L], or [B, L, L], got "
                    : "pair_mask must have shape [L, L] or [1, L, L], got ",
        pair_mask.sizes());
    if (pair_mask.dim() == 3) {
      if (allow_batch) {
        TORCH_CHECK(
            pair_mask.size(0) == 1 || pair_mask.size(0) == bsz,
            "pair_mask batch size must be 1 or match z batch size=",
            bsz,
            ", got ",
            pair_mask.size(0));
      } else {
        TORCH_CHECK(
            pair_mask.size(0) == 1,
            "pair_mask batch size must be 1, got ",
            pair_mask.size(0));
      }
    }
    TORCH_CHECK(
        pair_mask.size(-2) == l1 && pair_mask.size(-1) == l1,
        "pair_mask must match [L, L] with L=",
        l1,
        ", got ",
        pair_mask.sizes());
  }

  *out_l = l1;
  *out_c_z = c_z;
  *out_c_s = c_s;
  if (out_b != nullptr) {
    *out_b = bsz;
  }
}

inline AfmPfConfig make_config(
    int64_t model_kind,
    int64_t op_flags,
    int64_t seq_len,
    int64_t b_samples,
    int64_t n_msa,
    int64_t n_blocks,
    int64_t c_z,
    int64_t c_z_mid,
    int64_t c_s,
    int64_t c_m,
    int64_t h_tri,
    int64_t d_tri,
    int64_t h_s,
    int64_t d_s,
    int64_t h_msa,
    int64_t d_msa,
    int64_t trans_factor,
    double eps_norm,
    bool norm_has_offset,
    int64_t arch_id,
    bool has_dev,
    int64_t dev_idx,
    int64_t vram_budget_bytes = 0) {
  TORCH_CHECK(vram_budget_bytes >= 0, "vram_budget_bytes must be >= 0, got ", vram_budget_bytes);
  AfmPfConfig cfg{};
  cfg.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfConfig));
  cfg.arch_id = resolve_arch_id(arch_id, has_dev, dev_idx);
  cfg.model_kind = static_cast<uint32_t>(model_kind);
  cfg.num_blocks = static_cast<uint32_t>(n_blocks);
  cfg.L = static_cast<uint32_t>(seq_len);
  cfg.B_samples = static_cast<uint32_t>(b_samples > 0 ? b_samples : 1);
  cfg.N_msa = static_cast<uint32_t>(n_msa);
  cfg.C_z = static_cast<uint32_t>(c_z);
  cfg.C_z_mid = static_cast<uint32_t>(c_z_mid);
  cfg.C_s = static_cast<uint32_t>(c_s);
  cfg.C_m = static_cast<uint32_t>(c_m);
  cfg.H_tri = static_cast<uint32_t>(h_tri);
  cfg.D_tri = static_cast<uint32_t>(d_tri);
  cfg.H_s = static_cast<uint32_t>(h_s);
  cfg.D_s = static_cast<uint32_t>(d_s);
  cfg.H_m = static_cast<uint32_t>(h_msa);
  cfg.D_m = static_cast<uint32_t>(d_msa);
  cfg.trans_factor = static_cast<uint32_t>(trans_factor);
  cfg.op_flags = static_cast<uint64_t>(op_flags);
  cfg.ln_eps_f32 = static_cast<float>(eps_norm);
  cfg._pad0 = 0u;

  const uint8_t has_off = norm_has_offset ? 1u : 0u;
  const uint8_t is_adaln =
      (cfg.op_flags & AFM_PF_OP_SINGLE_ADALN) != 0ULL ? 1u : 0u;
  const float eps = static_cast<float>(eps_norm);
  cfg.norm_pair = AfmPfNormDesc{AFM_PF_NORM_LN, 1u, has_off, 0u, eps};
  cfg.norm_single = AfmPfNormDesc{
      AFM_PF_NORM_LN,
      is_adaln ? static_cast<uint8_t>(0u) : static_cast<uint8_t>(1u),
      is_adaln ? static_cast<uint8_t>(0u) : has_off,
      is_adaln,
      eps};
  cfg.norm_msa = AfmPfNormDesc{AFM_PF_NORM_LN, 1u, has_off, 0u, eps};
  afm_pf_set_vram_budget_bytes(&cfg, static_cast<uint64_t>(vram_budget_bytes));
  return cfg;
}

inline void set_cfg_c_s_cond_if_asym(AfmPfConfig& cfg, int64_t c_s, int64_t c_s_cond) {
  if (c_s_cond > 0 && c_s_cond != c_s) {
    // Track A ABI contract: cfg.reserved[2] carries C_s_cond when != C_s.
    cfg.reserved[2] = static_cast<uint32_t>(c_s_cond);
  }
}

inline void normalize_atom_slab_config(AfmPfConfig& cfg) {
  const uint64_t f = cfg.op_flags;
  if ((f & kAfmOpAtomSwaRope) != 0ULL) {
    constexpr uint64_t kKeepSwaSlabFlags =
        AFM_PF_OP_SINGLE_Q_BIAS | AFM_PF_OP_SINGLE_GO_BIAS |
        kAfmOpDiffSwigluSwapAb | AFM_PF_OP_FAST_MXFP8 |
        AFM_PF_OP_FAST_FP8_F16;
    cfg.op_flags = (f & kKeepSwaSlabFlags) | AFM_PF_OP_SINGLE_APB |
                   AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS |
                   AFM_PF_OP_SINGLE_PER_BLOCK_BIAS | AFM_PF_OP_TRANS_SWIGLU;
    cfg.L = 1u;
    cfg.C_z = 0u;
    cfg.C_z_mid = 0u;
    cfg.H_tri = 0u;
    cfg.D_tri = 0u;
    cfg.C_m = 0u;
    cfg.H_m = 0u;
    cfg.D_m = 0u;
    cfg.reserved[2] = 0u;
    cfg.norm_pair = AfmPfNormDesc{AFM_PF_NORM_LN, 1u, 0u, 0u, cfg.ln_eps_f32};
    cfg.norm_single = AfmPfNormDesc{AFM_PF_NORM_LN, 0u, 0u, 0u, cfg.ln_eps_f32};
    cfg.norm_msa = AfmPfNormDesc{AFM_PF_NORM_LN, 1u, 0u, 0u, cfg.ln_eps_f32};
  } else if ((f & (kAfmOpAtomKvChained | kAfmOpAtomKvParallel)) != 0ULL) {
    cfg.op_flags &= ~(kAfmOpAtomKvChained | kAfmOpAtomKvParallel | AFM_PF_OP_COMP_HBM_STORAGE);
    cfg.L = 1u;
  } else if (cfg.model_kind == AFM_PF_MODEL_DIFFUSION &&
             (cfg.D_s == 36u || cfg.C_s == 144u)) {
    cfg.L = 1u;
  }
}

inline bool is_atom_window_v2_cfg(
    int64_t model_kind,
    uint64_t op_flags,
    int64_t c_z,
    int64_t c_s,
    int64_t d_s) {
  return (model_kind == AFM_PF_MODEL_DIFFUSION) &&
         ((op_flags & kAfmOpAtomSwaRope) == 0ULL) &&
         (c_z == 0 || (op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL) &&
         ((op_flags & AFM_PF_OP_SINGLE_ADALN) != 0ULL) &&
         ((op_flags & AFM_PF_OP_TRANS_SWIGLU) != 0ULL) &&
         (((op_flags & (kAfmOpAtomKvChained | kAfmOpAtomKvParallel)) != 0ULL) ||
          d_s == 36 || c_s == 144);
}

inline AfmPfAtomSpecV2 make_atom_window_spec_v2(
    const AfmPfConfig& cfg,
    int64_t c_s,
    int64_t c_cond,
    int64_t single_trans_hidden,
    uint32_t tf) {
  const int64_t eff_s = (c_cond > 0) ? c_cond : c_s;
  const int64_t eff_f =
      (single_trans_hidden > 0) ? single_trans_hidden : (c_s * static_cast<int64_t>(tf));
  TORCH_CHECK(cfg.B_samples > 0u && cfg.num_blocks > 0u && cfg.H_s > 0u && cfg.D_s > 0u &&
                  cfg.C_s > 0u && eff_s > 0 && eff_s <= static_cast<int64_t>(UINT32_MAX) &&
                  eff_f > 0 && eff_f <= static_cast<int64_t>(UINT32_MAX),
              "AtomWindow V2 config dims out of range");
  AfmPfAtomSpecV2 spec{};
  spec.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfAtomSpecV2));
  spec.version = AFM_PF_EXT_V2;
  spec.kind = AFM_PF_ATOM_WINDOW;
  spec.arch_id = cfg.arch_id;
  spec.B = cfg.B_samples;
  spec.N = (cfg.L > 0u) ? cfg.L : 1u;
  spec.T = cfg.num_blocks;
  spec.H = cfg.H_s;
  spec.D = cfg.D_s;
  spec.C = cfg.C_s;
  spec.S = static_cast<uint32_t>(eff_s);
  spec.F = static_cast<uint32_t>(eff_f);
  spec.op_flags = cfg.op_flags;
  spec.io_flags = 0u;
  spec.rope_width = 0u;
  return spec;
}

inline AfmPfAtomLayoutV2 query_atom_v2_layout_checked(const AfmPfAtomSpecV2& spec) {
  AfmPfAtomLayoutV2 lay{};
#ifdef AFM_TORCH_HAS_CUDA
  const int32_t rc = afm_pf_atom_query_v2(&spec, &lay);
  TORCH_CHECK(
      rc == AFM_PF_OK,
      "afm_pf_atom_query_v2 failed with status ",
      rc,
      " (",
      afm_pf_status_str(rc, spec.arch_id, spec.op_flags),
      ")");
#else
  (void)spec;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
#endif
  return lay;
}

inline AfmPfSizes query_sizes_checked(const AfmPfConfig& cfg) {
  AfmPfSizes sizes{};
#ifdef AFM_TORCH_HAS_CUDA
  const int32_t rc = afm_pf_query_sizes(&cfg, &sizes);
  TORCH_CHECK(
      rc == AFM_PF_OK,
      "afm_pf_query_sizes failed with status ",
      rc,
      " (",
      afm_pf_status_str(rc, cfg.arch_id, cfg.op_flags),
      ")");
#else
  (void)cfg;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
#endif
  return sizes;
}

inline void check_slab_and_ws(
    const at::Tensor& weight_slab,
    const at::Tensor& cublas_ws,
    const AfmPfSizes& sizes,
    int64_t dev_idx) {
  check_cuda_u8_aligned(weight_slab, "weight_slab", dev_idx, /*check_align=*/true);
  TORCH_CHECK(
      static_cast<uint64_t>(weight_slab.numel()) >= sizes.slab_bytes,
      "weight_slab too small: need ",
      sizes.slab_bytes,
      " bytes, got ",
      weight_slab.numel());
  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);
  TORCH_CHECK(
      static_cast<uint64_t>(cublas_ws.numel()) >= sizes.cublas_ws_bytes,
      "cublas_ws too small: need ",
      sizes.cublas_ws_bytes,
      " bytes, got ",
      cublas_ws.numel());
}

inline const void* checked_linear_2d(
    const at::Tensor& t,
    int64_t rows,
    int64_t cols,
    const std::string& key,
    int64_t dev_idx,
    bool fp32_weights = false) {
  check_cuda_dtype(t, fp32_weights ? at::kFloat : at::kBFloat16, key.c_str(), dev_idx);
  check_shape_2d(t, rows, cols, key);
  return t.data_ptr();
}

inline const void* checked_bf16_2d(
    const at::Tensor& t,
    int64_t rows,
    int64_t cols,
    const std::string& key,
    int64_t dev_idx) {
  return checked_linear_2d(t, rows, cols, key, dev_idx, /*fp32_weights=*/false);
}

inline const float* checked_f32_1d(
    const at::Tensor& t,
    int64_t n,
    const std::string& key,
    int64_t dev_idx) {
  check_cuda_dtype(t, at::kFloat, key.c_str(), dev_idx);
  check_shape_1d(t, n, key);
  return t.data_ptr<float>();
}

inline bool assign_trimul_field(
    AfmPfTriMulRaw& dst,
    const AfmPfConfig& cfg,
    const std::string& field,
    const at::Tensor& t,
    const std::string& full_key,
    int64_t dev_idx) {
  const int64_t cz = static_cast<int64_t>(cfg.C_z);
  const int64_t cmid = static_cast<int64_t>(cfg.C_z_mid);
  if (field == "ln_in_scale") { dst.ln_in_scale = checked_f32_1d(t, cz, full_key, dev_idx); return true; }
  if (field == "ln_in_offset") { dst.ln_in_offset = checked_f32_1d(t, cz, full_key, dev_idx); return true; }
  if (field == "ln_out_scale") { dst.ln_out_scale = checked_f32_1d(t, cmid, full_key, dev_idx); return true; }
  if (field == "ln_out_offset") { dst.ln_out_offset = checked_f32_1d(t, cmid, full_key, dev_idx); return true; }
  if (field == "left_p_w") { dst.left_p_w = checked_bf16_2d(t, cmid, cz, full_key, dev_idx); return true; }
  if (field == "left_g_w") { dst.left_g_w = checked_bf16_2d(t, cmid, cz, full_key, dev_idx); return true; }
  if (field == "right_p_w") { dst.right_p_w = checked_bf16_2d(t, cmid, cz, full_key, dev_idx); return true; }
  if (field == "right_g_w") { dst.right_g_w = checked_bf16_2d(t, cmid, cz, full_key, dev_idx); return true; }
  if (field == "fused_p_w") { dst.fused_p_w = checked_bf16_2d(t, 2 * cmid, cz, full_key, dev_idx); return true; }
  if (field == "fused_g_w") { dst.fused_g_w = checked_bf16_2d(t, 2 * cmid, cz, full_key, dev_idx); return true; }
  if (field == "left_p_b") { dst.left_p_b = checked_f32_1d(t, cmid, full_key, dev_idx); return true; }
  if (field == "left_g_b") { dst.left_g_b = checked_f32_1d(t, cmid, full_key, dev_idx); return true; }
  if (field == "right_p_b") { dst.right_p_b = checked_f32_1d(t, cmid, full_key, dev_idx); return true; }
  if (field == "right_g_b") { dst.right_g_b = checked_f32_1d(t, cmid, full_key, dev_idx); return true; }
  if (field == "out_p_b") { dst.out_p_b = checked_f32_1d(t, cz, full_key, dev_idx); return true; }
  if (field == "out_g_b") { dst.out_g_b = checked_f32_1d(t, cz, full_key, dev_idx); return true; }
  if (field == "out_p_w") { dst.out_p_w = checked_bf16_2d(t, cz, cmid, full_key, dev_idx); return true; }
  if (field == "out_g_w") { dst.out_g_w = checked_bf16_2d(t, cz, cz, full_key, dev_idx); return true; }
  return false;
}

inline bool assign_triattn_field(
    AfmPfTriAttnRaw& dst,
    const AfmPfConfig& cfg,
    const std::string& field,
    const at::Tensor& t,
    const std::string& full_key,
    int64_t dev_idx) {
  const int64_t cz = static_cast<int64_t>(cfg.C_z);
  const int64_t ht = static_cast<int64_t>(cfg.H_tri);
  const int64_t hd = ht * static_cast<int64_t>(cfg.D_tri);
  if (field == "ln_scale") { dst.ln_scale = checked_f32_1d(t, cz, full_key, dev_idx); return true; }
  if (field == "ln_offset") { dst.ln_offset = checked_f32_1d(t, cz, full_key, dev_idx); return true; }
  if (field == "q_w") { dst.q_w = checked_bf16_2d(t, hd, cz, full_key, dev_idx); return true; }
  if (field == "k_w") { dst.k_w = checked_bf16_2d(t, hd, cz, full_key, dev_idx); return true; }
  if (field == "v_w") { dst.v_w = checked_bf16_2d(t, hd, cz, full_key, dev_idx); return true; }
  if (field == "g_w") { dst.g_w = checked_bf16_2d(t, hd, cz, full_key, dev_idx); return true; }
  if (field == "b_w") { dst.b_w = checked_bf16_2d(t, ht, cz, full_key, dev_idx); return true; }
  if (field == "o_w") { dst.o_w = checked_bf16_2d(t, cz, hd, full_key, dev_idx); return true; }
  if (field == "g_b") { dst.g_b = checked_f32_1d(t, hd, full_key, dev_idx); return true; }
  if (field == "o_b") { dst.o_b = checked_f32_1d(t, cz, full_key, dev_idx); return true; }
  return false;
}

struct PackFieldAccum {
  std::vector<at::Tensor> keepalive;
  at::Tensor q_norm_s;
  at::Tensor k_norm_s;
  at::Tensor q_norm_b;
  at::Tensor k_norm_b;
  bool swap_swiglu_ab = false;
  bool has_adaln = false;
  bool has_qk_norm = false;
  bool has_post_ln = false;
};

inline bool assign_trans_field(
    AfmPfTransRaw& dst,
    int64_t c,
    int64_t trans_factor,
    const std::string& field,
    const at::Tensor& t,
    const std::string& full_key,
    int64_t dev_idx,
    int64_t c_cond = 0,
    bool swap_swiglu_ab = false,
    bool has_post_ln = false,
    std::vector<at::Tensor>* keepalive = nullptr,
    bool fp32_weights = false) {
  const int64_t h = c * trans_factor;
  const int64_t cc = (c_cond > 0) ? c_cond : c;
  const size_t w_elem_b = fp32_weights ? 4U : 2U;
  if (field == "ln_scale") { dst.ln_scale = checked_f32_1d(t, c, full_key, dev_idx); return true; }
  if (field == "ln_offset") { dst.ln_offset = checked_f32_1d(t, c, full_key, dev_idx); return true; }
  if (field == "post_ln_scale") {
    if (has_post_ln) dst.ln_scale = checked_f32_1d(t, c, full_key, dev_idx);
    return true;
  }
  if (field == "post_ln_offset") {
    if (has_post_ln) dst.ln_offset = checked_f32_1d(t, c, full_key, dev_idx);
    return true;
  }
  if (field == "w_a") { dst.w_a = checked_linear_2d(t, h, c, full_key, dev_idx, fp32_weights); return true; }
  if (field == "w_b") { dst.w_b = checked_linear_2d(t, h, c, full_key, dev_idx, fp32_weights); return true; }
  if (field == "w_swish") {
    const void* base_ptr = checked_linear_2d(t, 2 * h, c, full_key, dev_idx, fp32_weights);
    (void)keepalive;
    (void)swap_swiglu_ab;
    const auto* u_ptr = static_cast<const uint8_t*>(base_ptr);
    const auto* g_ptr = u_ptr + static_cast<size_t>(h) * static_cast<size_t>(c) * w_elem_b;
    // BoltzGen SwiGLU row order is [u (linear); g (SiLU-gated)]; engine pack_trans
    // is the sole physical swap site when DIFF_SWIGLU_SWAP_AB is set.
    dst.w_a = static_cast<const void*>(g_ptr);
    dst.w_b = static_cast<const void*>(u_ptr);
    return true;
  }
  if (field == "w_ab") { dst.w_1 = checked_linear_2d(t, h, c, full_key, dev_idx, fp32_weights); return true; }
  if (field == "w_ba") { dst.w_out = checked_linear_2d(t, c, h, full_key, dev_idx, fp32_weights); return true; }
  if (field == "w_out") { dst.w_out = checked_linear_2d(t, c, h, full_key, dev_idx, fp32_weights); return true; }
  if (field == "w_1") { dst.w_1 = checked_linear_2d(t, h, c, full_key, dev_idx, fp32_weights); return true; }
  if (field == "b_1") { dst.b_1 = checked_f32_1d(t, h, full_key, dev_idx); return true; }
  if (field == "w_2") { dst.w_2 = checked_linear_2d(t, c, h, full_key, dev_idx, fp32_weights); return true; }
  if (field == "b_2") { dst.b_2 = checked_f32_1d(t, c, full_key, dev_idx); return true; }
  if (field == "adaln_s_ln_scale") { dst.adaln_s_ln_scale = checked_f32_1d(t, cc, full_key, dev_idx); return true; }
  if (field == "adaln_gamma_w") { dst.adaln_gamma_w = checked_bf16_2d(t, c, cc, full_key, dev_idx); return true; }
  if (field == "adaln_gamma_b") { dst.adaln_gamma_b = checked_f32_1d(t, c, full_key, dev_idx); return true; }
  if (field == "adaln_beta_w") { dst.adaln_beta_w = checked_bf16_2d(t, c, cc, full_key, dev_idx); return true; }
  if (field == "og_w") { dst.og_w = checked_bf16_2d(t, c, cc, full_key, dev_idx); return true; }
  if (field == "og_b") { dst.og_b = checked_f32_1d(t, c, full_key, dev_idx); return true; }
  return false;
}

inline bool assign_single_apb_field(
    AfmPfSingleApbRaw& dst,
    const AfmPfConfig& cfg,
    const std::string& field,
    const at::Tensor& t,
    const std::string& full_key,
    int64_t dev_idx,
    int64_t c_cond = 0,
    PackFieldAccum* acc = nullptr,
    AfmPfPackBlockArgsV2* v2_out = nullptr,
    bool fp32_weights = false) {
  const int64_t cs = static_cast<int64_t>(cfg.C_s);
  const int64_t cc = (c_cond > 0) ? c_cond : cs;
  const int64_t cz = static_cast<int64_t>(cfg.C_z);
  const int64_t hs = static_cast<int64_t>(cfg.H_s);
  const int64_t ds = static_cast<int64_t>(cfg.D_s);
  const int64_t hd = hs * ds;
  if (v2_out != nullptr) {
    if (field == "kv_adaln_s_ln_s") {
      v2_out->kv_adaln_s_ln_s = checked_f32_1d(t, cc, full_key, dev_idx);
      v2_out->v2_flags |= AFM_PF_PACK_V2_HAS_KV_ADALN;
      return true;
    }
    if (field == "kv_adaln_g_w") {
      v2_out->kv_adaln_g_w = checked_bf16_2d(t, cs, cc, full_key, dev_idx);
      v2_out->v2_flags |= AFM_PF_PACK_V2_HAS_KV_ADALN;
      return true;
    }
    if (field == "kv_adaln_g_b") {
      v2_out->kv_adaln_g_b = checked_f32_1d(t, cs, full_key, dev_idx);
      v2_out->v2_flags |= AFM_PF_PACK_V2_HAS_KV_ADALN;
      return true;
    }
    if (field == "kv_adaln_b_w") {
      v2_out->kv_adaln_b_w = checked_bf16_2d(t, cs, cc, full_key, dev_idx);
      v2_out->v2_flags |= AFM_PF_PACK_V2_HAS_KV_ADALN;
      return true;
    }
    if (field == "swa_mod_w") {
      v2_out->swa_mod_w = checked_bf16_2d(t, 6 * cs, cc, full_key, dev_idx);
      v2_out->v2_flags |= AFM_PF_PACK_V2_HAS_SWA_MOD_W;
      return true;
    }
    if (field == "swa_mod_b") {
      v2_out->swa_mod_b = checked_f32_1d(t, 6 * cs, full_key, dev_idx);
      v2_out->v2_flags |= AFM_PF_PACK_V2_HAS_SWA_MOD_B;
      return true;
    }
  }
  if (field == "ln_s_scale") { dst.ln_s_scale = checked_f32_1d(t, cs, full_key, dev_idx); return true; }
  if (field == "ln_s_offset") { dst.ln_s_offset = checked_f32_1d(t, cs, full_key, dev_idx); return true; }
  if (field == "q_norm_scale") {
    TORCH_CHECK(
        acc && acc->has_qk_norm,
        "pack_block_weights: ", full_key,
        " is unsupported when packed slab omits learned Q/K norm weights (compact SWA requires parameterless Q/K RMSNorm)");
    (void)checked_f32_1d(t, ds, full_key, dev_idx);
    acc->q_norm_s = t;
    return true;
  }
  if (field == "k_norm_scale") {
    TORCH_CHECK(
        acc && acc->has_qk_norm,
        "pack_block_weights: ", full_key,
        " is unsupported when packed slab omits learned Q/K norm weights (compact SWA requires parameterless Q/K RMSNorm)");
    (void)checked_f32_1d(t, ds, full_key, dev_idx);
    acc->k_norm_s = t;
    return true;
  }
  if (field == "q_norm_offset") {
    TORCH_CHECK(
        acc && acc->has_qk_norm,
        "pack_block_weights: ", full_key,
        " is unsupported when packed slab omits learned Q/K norm weights (compact SWA requires parameterless Q/K RMSNorm)");
    (void)checked_f32_1d(t, ds, full_key, dev_idx);
    acc->q_norm_b = t;
    return true;
  }
  if (field == "k_norm_offset") {
    TORCH_CHECK(
        acc && acc->has_qk_norm,
        "pack_block_weights: ", full_key,
        " is unsupported when packed slab omits learned Q/K norm weights (compact SWA requires parameterless Q/K RMSNorm)");
    (void)checked_f32_1d(t, ds, full_key, dev_idx);
    acc->k_norm_b = t;
    return true;
  }
  if (field == "ln_z_scale") { dst.ln_z_scale = checked_f32_1d(t, cz, full_key, dev_idx); return true; }
  if (field == "ln_z_offset") { dst.ln_z_offset = checked_f32_1d(t, cz, full_key, dev_idx); return true; }
  if (field == "z_proj_w") { dst.z_proj_w = checked_linear_2d(t, hs, cz, full_key, dev_idx, fp32_weights); return true; }
  if (field == "q_w") { dst.q_w = checked_linear_2d(t, hd, cs, full_key, dev_idx, fp32_weights); return true; }
  if (field == "q_b") { dst.q_b = checked_f32_1d(t, hd, full_key, dev_idx); return true; }
  if (field == "k_w") { dst.k_w = checked_linear_2d(t, hd, cs, full_key, dev_idx, fp32_weights); return true; }
  if (field == "v_w") { dst.v_w = checked_linear_2d(t, hd, cs, full_key, dev_idx, fp32_weights); return true; }
  if (field == "g_w") { dst.g_w = checked_linear_2d(t, hd, cs, full_key, dev_idx, fp32_weights); return true; }
  if (field == "g_b") { dst.g_b = checked_f32_1d(t, hd, full_key, dev_idx); return true; }
  if (field == "o_w") { dst.o_w = checked_linear_2d(t, cs, hd, full_key, dev_idx, fp32_weights); return true; }
  if (field == "o_b") { dst.o_b = checked_f32_1d(t, cs, full_key, dev_idx); return true; }
  if (field == "adaln_s_ln_scale") { dst.adaln_s_ln_scale = checked_f32_1d(t, cc, full_key, dev_idx); return true; }
  if (field == "adaln_gamma_w") { dst.adaln_gamma_w = checked_bf16_2d(t, cs, cc, full_key, dev_idx); return true; }
  if (field == "adaln_gamma_b") { dst.adaln_gamma_b = checked_f32_1d(t, cs, full_key, dev_idx); return true; }
  if (field == "adaln_beta_w") { dst.adaln_beta_w = checked_bf16_2d(t, cs, cc, full_key, dev_idx); return true; }
  if (field == "og_w") { dst.og_w = checked_bf16_2d(t, cs, cc, full_key, dev_idx); return true; }
  if (field == "og_b") { dst.og_b = checked_f32_1d(t, cs, full_key, dev_idx); return true; }
  return false;
}

inline bool assign_msa_opm_field(
    AfmPfMsaOpmRaw& dst,
    const AfmPfConfig& cfg,
    const std::string& field,
    const at::Tensor& t,
    const std::string& full_key,
    int64_t dev_idx) {
  const int64_t cm = static_cast<int64_t>(cfg.C_m);
  const int64_t cz = static_cast<int64_t>(cfg.C_z);
  const int64_t opm = kRequiredOpmC;
  if (field == "ln_scale") { dst.ln_scale = checked_f32_1d(t, cm, full_key, dev_idx); return true; }
  if (field == "ln_offset") { dst.ln_offset = checked_f32_1d(t, cm, full_key, dev_idx); return true; }
  if (field == "left_w") { dst.left_w = checked_bf16_2d(t, opm, cm, full_key, dev_idx); return true; }
  if (field == "right_w") { dst.right_w = checked_bf16_2d(t, opm, cm, full_key, dev_idx); return true; }
  if (field == "left_b") { dst.left_b = checked_f32_1d(t, opm, full_key, dev_idx); return true; }
  if (field == "right_b") { dst.right_b = checked_f32_1d(t, opm, full_key, dev_idx); return true; }
  if (field == "out_w") { dst.out_w = checked_bf16_2d(t, cz, opm * opm, full_key, dev_idx); return true; }
  if (field == "out_b") { dst.out_b = checked_f32_1d(t, cz, full_key, dev_idx); return true; }
  return false;
}

inline bool assign_msa_pwa_field(
    AfmPfMsaPwaRaw& dst,
    const AfmPfConfig& cfg,
    const std::string& field,
    const at::Tensor& t,
    const std::string& full_key,
    int64_t dev_idx) {
  const int64_t cm = static_cast<int64_t>(cfg.C_m);
  const int64_t cz = static_cast<int64_t>(cfg.C_z);
  const int64_t hm = static_cast<int64_t>(cfg.H_m);
  const int64_t hd = hm * static_cast<int64_t>(cfg.D_m);
  if (field == "ln_m_scale") { dst.ln_m_scale = checked_f32_1d(t, cm, full_key, dev_idx); return true; }
  if (field == "ln_m_offset") { dst.ln_m_offset = checked_f32_1d(t, cm, full_key, dev_idx); return true; }
  if (field == "ln_z_scale") { dst.ln_z_scale = checked_f32_1d(t, cz, full_key, dev_idx); return true; }
  if (field == "ln_z_offset") { dst.ln_z_offset = checked_f32_1d(t, cz, full_key, dev_idx); return true; }
  if (field == "z_proj_w") { dst.z_proj_w = checked_bf16_2d(t, hm, cz, full_key, dev_idx); return true; }
  if (field == "v_w") { dst.v_w = checked_bf16_2d(t, hd, cm, full_key, dev_idx); return true; }
  if (field == "g_w") { dst.g_w = checked_bf16_2d(t, hd, cm, full_key, dev_idx); return true; }
  if (field == "o_w") { dst.o_w = checked_bf16_2d(t, cm, hd, full_key, dev_idx); return true; }
  if (field == "o_b") { dst.o_b = checked_f32_1d(t, cm, full_key, dev_idx); return true; }
  return false;
}

inline void populate_pack_args_from_dict(
    AfmPfPackBlockArgs& args,
    const py::dict& raw_tensors,
    int64_t dev_idx,
    int64_t c_cond = 0,
    PackFieldAccum* accum_out = nullptr,
    AfmPfPackBlockArgsV2* v2_out = nullptr) {
  PackFieldAccum local_acc;
  PackFieldAccum& acc = accum_out ? *accum_out : local_acc;
  const AfmPfConfig& cfg = args.cfg;
  const bool is_diff = (cfg.model_kind == AFM_PF_MODEL_DIFFUSION);
  const bool single_seq_fp32 = (cfg.op_flags & AFM_PF_OP_SINGLE_SEQ_FP32) != 0ULL;
  const bool single_trans_fp32 =
      single_seq_fp32 || ((cfg.op_flags & AFM_PF_OP_SINGLE_TRANS_FP32) != 0ULL);
  acc.has_adaln = (cfg.op_flags & AFM_PF_OP_SINGLE_ADALN) != 0ULL;
  acc.has_qk_norm = is_diff && acc.has_adaln && ((cfg.op_flags & kAfmOpDiffQkNorm) != 0ULL);
  acc.has_post_ln = is_diff && acc.has_adaln && ((cfg.op_flags & kAfmOpDiffPostLnorm) != 0ULL);
  acc.swap_swiglu_ab = is_diff && ((cfg.op_flags & kAfmOpDiffSwigluSwapAb) != 0ULL);
  const int64_t tf = static_cast<int64_t>(cfg.trans_factor);
  const int64_t st_tf = static_cast<int64_t>(afm_pf_get_single_trans_factor(&cfg));
  const int64_t cs = static_cast<int64_t>(cfg.C_s);
  const int64_t cc = (c_cond > 0) ? c_cond : cs;
  for (const auto& item : raw_tensors) {
    const std::string key = py::cast<std::string>(item.first);
    if (item.second.is_none()) {
      continue;
    }
    const at::Tensor t = py::cast<at::Tensor>(item.second);
    if (!t.defined() || t.numel() == 0) {
      continue;
    }
    const size_t dot = key.find('.');
    TORCH_CHECK(dot != std::string::npos, "pack_block_weights key must be '<sublayer>.<field>': ", key);
    const std::string sub = key.substr(0, dot);
    const std::string fld = key.substr(dot + 1);
    bool ok = false;
    if (sub == "tm_out") {
      ok = assign_trimul_field(args.tm_out, cfg, fld, t, key, dev_idx);
    } else if (sub == "tm_in") {
      ok = assign_trimul_field(args.tm_in, cfg, fld, t, key, dev_idx);
    } else if (sub == "ta_start") {
      ok = assign_triattn_field(args.ta_start, cfg, fld, t, key, dev_idx);
    } else if (sub == "ta_end") {
      ok = assign_triattn_field(args.ta_end, cfg, fld, t, key, dev_idx);
    } else if (sub == "pair_trans") {
      ok = assign_trans_field(args.pair_trans, static_cast<int64_t>(cfg.C_z), tf, fld, t, key, dev_idx);
    } else if (sub == "single_apb") {
      ok = assign_single_apb_field(
          args.single_apb, cfg, fld, t, key, dev_idx, c_cond, &acc, v2_out, single_seq_fp32);
    } else if (sub == "kv_adaln" && v2_out != nullptr) {
      if (fld == "s_ln_s" || fld == "ln_s_scale") {
        v2_out->kv_adaln_s_ln_s = checked_f32_1d(t, cc, key, dev_idx);
        v2_out->v2_flags |= AFM_PF_PACK_V2_HAS_KV_ADALN;
        ok = true;
      } else if (fld == "g_w" || fld == "gamma_w") {
        v2_out->kv_adaln_g_w = checked_bf16_2d(t, cs, cc, key, dev_idx);
        v2_out->v2_flags |= AFM_PF_PACK_V2_HAS_KV_ADALN;
        ok = true;
      } else if (fld == "g_b" || fld == "gamma_b") {
        v2_out->kv_adaln_g_b = checked_f32_1d(t, cs, key, dev_idx);
        v2_out->v2_flags |= AFM_PF_PACK_V2_HAS_KV_ADALN;
        ok = true;
      } else if (fld == "b_w" || fld == "beta_w") {
        v2_out->kv_adaln_b_w = checked_bf16_2d(t, cs, cc, key, dev_idx);
        v2_out->v2_flags |= AFM_PF_PACK_V2_HAS_KV_ADALN;
        ok = true;
      }
    } else if (sub == "swa_mod" && v2_out != nullptr) {
      if (fld == "w") {
        v2_out->swa_mod_w = checked_bf16_2d(t, 6 * cs, cc, key, dev_idx);
        v2_out->v2_flags |= AFM_PF_PACK_V2_HAS_SWA_MOD_W;
        ok = true;
      } else if (fld == "b") {
        v2_out->swa_mod_b = checked_f32_1d(t, 6 * cs, key, dev_idx);
        v2_out->v2_flags |= AFM_PF_PACK_V2_HAS_SWA_MOD_B;
        ok = true;
      }
    } else if (sub == "single_trans") {
      ok = assign_trans_field(
          args.single_trans, static_cast<int64_t>(cfg.C_s), st_tf, fld, t, key, dev_idx,
          c_cond, acc.swap_swiglu_ab, acc.has_post_ln, &acc.keepalive, single_trans_fp32);
    } else if (sub == "msa_opm") {
      TORCH_CHECK(
          cfg.model_kind == AFM_PF_MODEL_MSA_PAIRFORMER,
          "MSA weight key '", key, "' supplied for non-MSA model_kind=", cfg.model_kind);
      ok = assign_msa_opm_field(args.msa_opm, cfg, fld, t, key, dev_idx);
    } else if (sub == "msa_pwa") {
      TORCH_CHECK(
          cfg.model_kind == AFM_PF_MODEL_MSA_PAIRFORMER,
          "MSA weight key '", key, "' supplied for non-MSA model_kind=", cfg.model_kind);
      ok = assign_msa_pwa_field(args.msa_pwa, cfg, fld, t, key, dev_idx);
    } else if (sub == "msa_trans") {
      TORCH_CHECK(
          cfg.model_kind == AFM_PF_MODEL_MSA_PAIRFORMER,
          "MSA weight key '", key, "' supplied for non-MSA model_kind=", cfg.model_kind);
      ok = assign_trans_field(args.msa_trans, static_cast<int64_t>(cfg.C_m), tf, fld, t, key, dev_idx);
    }
    TORCH_CHECK(ok, "Unknown pack_block_weights key: ", key);
  }
  if (acc.has_qk_norm) {
    if (acc.q_norm_s.defined() || acc.k_norm_s.defined()) {
      TORCH_CHECK(
          acc.q_norm_s.defined() && acc.k_norm_s.defined(),
          "DIFF_QK_NORM requires both single_apb.q_norm_scale and single_apb.k_norm_scale");
      at::Tensor qk_s = at::cat({acc.q_norm_s, acc.k_norm_s}, 0).contiguous();
      args.single_apb.ln_s_scale = qk_s.data_ptr<float>();
      acc.keepalive.push_back(std::move(qk_s));
    }
    if (acc.q_norm_b.defined() || acc.k_norm_b.defined()) {
      TORCH_CHECK(
          acc.q_norm_b.defined() && acc.k_norm_b.defined(),
          "DIFF_QK_NORM requires both single_apb.q_norm_offset and single_apb.k_norm_offset");
      at::Tensor qk_b = at::cat({acc.q_norm_b, acc.k_norm_b}, 0).contiguous();
      args.single_apb.ln_s_offset = qk_b.data_ptr<float>();
      acc.keepalive.push_back(std::move(qk_b));
    }
  }
}

}  // namespace

extern "C" {

AFM_TORCH_EXPORT uint32_t afm_torch_bridge_api_version(void) {
  return AFM_PF_API_VERSION;
}

AFM_TORCH_EXPORT int32_t afm_torch_has_cuda(void) {
#ifdef AFM_TORCH_HAS_CUDA
  return 1;
#else
  return 0;
#endif
}

}  // extern "C"

namespace {

std::vector<int64_t> py_query_sizes(
    int64_t model_kind,
    int64_t op_flags,
    int64_t seq_len,
    int64_t n_msa,
    int64_t n_blocks,
    int64_t c_z,
    int64_t c_z_mid,
    int64_t c_s,
    int64_t c_m,
    int64_t c_cond,
    int64_t c_opm,
    int64_t h_tri,
    int64_t d_tri,
    int64_t h_s,
    int64_t d_s,
    int64_t h_msa,
    int64_t d_msa,
    int64_t pair_trans_hidden,
    int64_t single_trans_hidden,
    int64_t msa_trans_hidden,
    double eps_norm,
    double attn_mask_bias,
    double opm_eps,
    bool norm_has_offset,
    bool save_for_bwd,
    int64_t b_samples,
    int64_t arch_id,
    int64_t trans_factor,
    int64_t vram_budget_bytes = 0) {
  (void)c_cond;
  (void)attn_mask_bias;
  (void)opm_eps;
  (void)save_for_bwd;
  check_api_version();
  validate_c_opm(model_kind, c_opm);
  const uint32_t tf = resolve_trans_factor(
      c_z, c_s, c_m, pair_trans_hidden, single_trans_hidden, msa_trans_hidden, trans_factor);
  AfmPfConfig cfg = make_config(
      model_kind, op_flags, seq_len, b_samples, n_msa, n_blocks,
      c_z, c_z_mid, c_s, c_m, h_tri, d_tri, h_s, d_s, h_msa, d_msa,
      tf, eps_norm, norm_has_offset, arch_id, /*has_dev=*/false, /*dev_idx=*/0,
      vram_budget_bytes);
  set_cfg_c_s_cond_if_asym(cfg, c_s, c_cond);
  set_cfg_single_trans_factor_if_asym(cfg, c_s, single_trans_hidden, tf);
  if (is_atom_window_v2_cfg(model_kind, static_cast<uint64_t>(op_flags), c_z, c_s, d_s)) {
    const AfmPfAtomLayoutV2 lay = query_atom_v2_layout_checked(
        make_atom_window_spec_v2(cfg, c_s, c_cond, single_trans_hidden, tf));
    return {
        static_cast<int64_t>(lay.block_stride),
        static_cast<int64_t>(lay.slab_bytes),
        static_cast<int64_t>(lay.scratch_bytes),
        0,
        static_cast<int64_t>(AFM_PF_CUBLAS_WS_BYTES),
        static_cast<int64_t>(AFM_PF_ALIGN),
    };
  }
  normalize_atom_slab_config(cfg);
  const bool is_batched_pf =
      (b_samples > 1) &&
      (model_kind != AFM_PF_MODEL_DIFFUSION) &&
      (model_kind != AFM_PF_MODEL_MSA_PAIRFORMER);
  if (is_batched_pf) {
    TORCH_CHECK(
        b_samples <= static_cast<int64_t>(AFM_PF_MAX_BATCH),
        "b_samples must be in [1, ",
        AFM_PF_MAX_BATCH,
        "], got ",
        b_samples);
    cfg.B_samples = 1u;
    const uint64_t lane_vram_budget =
        (vram_budget_bytes > 0) ? static_cast<uint64_t>(vram_budget_bytes / b_samples) : 0ULL;
    afm_pf_set_vram_budget_bytes(&cfg, lane_vram_budget);
  }
  const AfmPfSizes sz = query_sizes_checked(cfg);
  const uint64_t total_tape_bytes =
      is_batched_pf
          ? compute_batched_tape_total(
                compute_batched_tape_stride(sz.bwd_tape_bytes, b_samples), b_samples)
          : sz.bwd_tape_bytes;
  return {
      static_cast<int64_t>(sz.block_stride_bytes),
      static_cast<int64_t>(sz.slab_bytes),
      static_cast<int64_t>(sz.fwd_scratch_bytes),
      static_cast<int64_t>(total_tape_bytes),
      static_cast<int64_t>(sz.cublas_ws_bytes),
      static_cast<int64_t>(AFM_PF_ALIGN),
  };
}

void py_pack_block_weights(
    const py::dict& raw_tensors,
    at::Tensor slab_dst,
    int64_t block_index,
    int64_t model_kind,
    int64_t op_flags,
    int64_t seq_len,
    int64_t n_msa,
    int64_t n_blocks,
    int64_t c_z,
    int64_t c_z_mid,
    int64_t c_s,
    int64_t c_m,
    int64_t c_cond,
    int64_t c_opm,
    int64_t h_tri,
    int64_t d_tri,
    int64_t h_s,
    int64_t d_s,
    int64_t h_msa,
    int64_t d_msa,
    int64_t pair_trans_hidden,
    int64_t single_trans_hidden,
    int64_t msa_trans_hidden,
    double eps_norm,
    double attn_mask_bias,
    double opm_eps,
    bool norm_has_offset,
    int64_t b_samples,
    int64_t arch_id,
    int64_t trans_factor,
    int64_t vram_budget_bytes = 0) {
  (void)c_cond;
  (void)attn_mask_bias;
  (void)opm_eps;
  check_api_version();
  validate_c_opm(model_kind, c_opm);
  TORCH_CHECK(
      model_kind == AFM_PF_MODEL_MSA_PAIRFORMER || c_m == 0,
      "c_m > 0 is only valid for model_kind=MSA_PAIRFORMER (9), got model_kind=",
      model_kind,
      ", c_m=",
      c_m);
  TORCH_CHECK(n_blocks > 0, "n_blocks must be > 0, got ", n_blocks);
  TORCH_CHECK(block_index >= 0 && block_index < n_blocks, "block_index out of range");
  TORCH_CHECK(slab_dst.is_cuda(), "slab_dst must be a CUDA tensor");
  const int64_t dev_idx = slab_dst.get_device();
  check_cuda_u8_aligned(slab_dst, "slab_dst", dev_idx, /*check_align=*/true);

  const uint32_t tf = resolve_trans_factor(
      c_z, c_s, c_m, pair_trans_hidden, single_trans_hidden, msa_trans_hidden, trans_factor);
  AfmPfConfig cfg = make_config(
      model_kind, op_flags, seq_len, b_samples, n_msa, n_blocks,
      c_z, c_z_mid, c_s, c_m, h_tri, d_tri, h_s, d_s, h_msa, d_msa,
      tf, eps_norm, norm_has_offset, arch_id, /*has_dev=*/true, dev_idx,
      vram_budget_bytes);
  const uint64_t raw_flags = static_cast<uint64_t>(op_flags);
  TORCH_CHECK(
      !((raw_flags & kAfmOpAtomKvChained) != 0ULL &&
        (raw_flags & kAfmOpAtomKvParallel) != 0ULL),
      "ATOM_KV_CHAINED and ATOM_KV_PARALLEL are mutually exclusive");
  const bool is_atom_v2 = is_atom_window_v2_cfg(model_kind, raw_flags, c_z, c_s, d_s);
  set_cfg_c_s_cond_if_asym(cfg, c_s, c_cond);
  set_cfg_single_trans_factor_if_asym(cfg, c_s, single_trans_hidden, tf);
  normalize_atom_slab_config(cfg);

  AfmPfPackBlockArgsV2 args_v2{};
  args_v2.base.cfg = cfg;
  args_v2.base.blk_idx = static_cast<uint32_t>(block_index);
  args_v2.base.out_slab = slab_dst.data_ptr();
  args_v2.base.out_slab_bytes = static_cast<uint64_t>(slab_dst.numel());
  PackFieldAccum pack_acc;
  populate_pack_args_from_dict(args_v2.base, raw_tensors, dev_idx, c_cond, &pack_acc, &args_v2);
  const bool use_v2 = (args_v2.v2_flags != 0ULL);
  if (!use_v2) {
    if (is_atom_v2) {
      const AfmPfAtomLayoutV2 lay = query_atom_v2_layout_checked(
          make_atom_window_spec_v2(cfg, c_s, c_cond, single_trans_hidden, tf));
      TORCH_CHECK(
          static_cast<uint64_t>(slab_dst.numel()) >= lay.slab_bytes,
          "slab_dst too small: need ",
          lay.slab_bytes,
          " bytes, got ",
          slab_dst.numel());
    } else {
      const AfmPfSizes sizes = query_sizes_checked(cfg);
      TORCH_CHECK(
          static_cast<uint64_t>(slab_dst.numel()) >= sizes.slab_bytes,
          "slab_dst too small: need ",
          sizes.slab_bytes,
          " bytes, got ",
          slab_dst.numel());
    }
  }
  args_v2.base.struct_bytes = static_cast<uint32_t>(
      use_v2 ? sizeof(AfmPfPackBlockArgsV2) : sizeof(AfmPfPackBlockArgs));

#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const int32_t rc = afm_pf_pack_block_weights(
      reinterpret_cast<const AfmPfPackBlockArgs*>(&args_v2), current_stream_ptr(dev_idx));
  TORCH_CHECK(
      rc == AFM_PF_OK,
      "afm_pf_pack_block_weights failed with status ",
      rc,
      " (",
      afm_pf_status_str(rc, cfg.arch_id, cfg.op_flags),
      ")");
#else
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
#endif
}

namespace {

thread_local uint32_t g_last_pf_tape_tier = 0u;
thread_local uint64_t g_last_pf_tape_bytes = 0ULL;

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_pairformer_fwd(
    const at::Tensor& s,
    const at::Tensor& z,
    const at::Tensor& seq_mask,
    const at::Tensor& pair_mask,
    const at::Tensor& weight_slab,
    const at::Tensor& cublas_ws,
    int64_t model_kind,
    int64_t op_flags,
    int64_t n_blocks,
    int64_t c_z_mid,
    int64_t h_tri,
    int64_t d_tri,
    int64_t h_s,
    int64_t d_s,
    int64_t pair_trans_hidden,
    int64_t single_trans_hidden,
    double eps_norm,
    double attn_mask_bias,
    bool norm_has_offset,
    bool save_for_bwd,
    int64_t vram_budget_bytes = 0,
    const c10::optional<at::Tensor>& extra_single_attn_bias = c10::nullopt) {
  (void)attn_mask_bias;
  (void)save_for_bwd;
  check_api_version();
  TORCH_CHECK(vram_budget_bytes >= 0, "vram_budget_bytes must be >= 0");
  TORCH_CHECK(z.is_cuda(), "z must be a CUDA tensor");
  const int64_t dev_idx = z.get_device();
  check_cuda_bf16(z, "z", dev_idx);
  const uint64_t u_flags_chk = static_cast<uint64_t>(op_flags);
  const bool single_seq_fp32 = (u_flags_chk & AFM_PF_OP_SINGLE_SEQ_FP32) != 0ULL;
  const bool single_trans_fp32 = (u_flags_chk & AFM_PF_OP_SINGLE_TRANS_FP32) != 0ULL;
  const bool has_single =
      ((u_flags_chk & AFM_PF_OP_SINGLE_APB) != 0ULL) &&
      s.defined() && s.numel() > 0;
  TORCH_CHECK(
      !(save_for_bwd && (single_seq_fp32 || single_trans_fp32)),
      "SINGLE_SEQ_FP32 / SINGLE_TRANS_FP32 are inference-only (save_for_bwd must be False)");
  at::Tensor s_exec = s;
  if (has_single && single_seq_fp32) {
    TORCH_CHECK(s.is_cuda(), "s must be a CUDA tensor");
    TORCH_CHECK(s.get_device() == dev_idx, "s must reside on CUDA device ", dev_idx);
    if (s.scalar_type() == at::kBFloat16) {
      s_exec = s.to(at::kFloat).contiguous();
    } else {
      check_cuda_dtype(s, at::kFloat, "s", dev_idx);
    }
  } else if (has_single) {
    check_cuda_bf16(s, "s", dev_idx);
  }
  int64_t seq_len = 0;
  int64_t c_z = 0;
  int64_t c_s = 0;
  int64_t bsz = 1;
  validate_pair_and_seq_shapes(
      z, s, seq_mask, pair_mask, has_single, &seq_len, &c_z, &c_s, &bsz);
  const bool skip_tm = (static_cast<uint64_t>(op_flags) & AFM_PF_OP_SKIP_TRIMUL) != 0ULL;
  const int64_t eff_c_z_mid = (skip_tm || c_z == 0) ? 0 : c_z_mid;
  TORCH_CHECK(
      skip_tm || c_z == 0 || eff_c_z_mid > 0,
      "c_z_mid must be > 0 when TriMul is enabled");
  const uint32_t tf = resolve_trans_factor(
      c_z, c_s, /*c_m=*/0, pair_trans_hidden, has_single ? single_trans_hidden : 0, /*msa_trans_hidden=*/0, 0);

  validate_mask_provenance_flags(static_cast<uint64_t>(op_flags));
  AfmPfConfig cfg = make_config(
      model_kind, op_flags, seq_len, /*b_samples=*/1, /*n_msa=*/0, n_blocks,
      c_z, eff_c_z_mid, c_s, /*c_m=*/0, h_tri, d_tri,
      has_single ? h_s : 0, has_single ? d_s : 0, /*h_msa=*/0, /*d_msa=*/0,
      tf, eps_norm, norm_has_offset, /*arch_id=*/0, /*has_dev=*/true, dev_idx);
  const uint64_t lane_vram_budget =
      (vram_budget_bytes > 0) ? static_cast<uint64_t>(vram_budget_bytes / bsz) : 0ULL;
  afm_pf_set_vram_budget_bytes(&cfg, lane_vram_budget);
  set_cfg_single_trans_factor_if_asym(cfg, c_s, has_single ? single_trans_hidden : 0, tf);
  const AfmPfSizes sizes = query_sizes_checked(cfg);
  check_slab_and_ws(weight_slab, cublas_ws, sizes, dev_idx);

#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const uint64_t u_flags = static_cast<uint64_t>(op_flags);
  const bool mask_all_valid = (u_flags & AFM_PF_OP_MASK_ALL_VALID) != 0ULL;
  const bool mask_sep_padded = (u_flags & AFM_PF_OP_MASK_SEPARABLE_PADDED) != 0ULL;
  const at::Tensor sm_u8 =
      mask_all_valid ? at::Tensor{} : ensure_u8_mask(seq_mask, "seq_mask", dev_idx);
  const bool has_seq_mask = sm_u8.defined() && sm_u8.numel() > 0;
  const at::Tensor pm_u8 =
      (mask_all_valid || (mask_sep_padded && has_seq_mask))
          ? at::Tensor{}
          : ensure_u8_mask(pair_mask, "pair_mask", dev_idx);
  const bool has_pair_mask = pm_u8.defined() && pm_u8.numel() > 0;
  const int64_t sm_lane_stride =
      (has_seq_mask && bsz > 1 && sm_u8.dim() == 2 && sm_u8.size(0) == bsz) ? seq_len : 0;
  const int64_t pm_lane_stride =
      (has_pair_mask && bsz > 1 && pm_u8.dim() == 3 && pm_u8.size(0) == bsz)
          ? (seq_len * seq_len)
          : 0;
  const at::TensorOptions opts = z.options();
  const bool eff_save = save_for_bwd && (sizes.bwd_tape_bytes > 0ULL);
  const uint64_t lane_tape_stride =
      eff_save ? compute_batched_tape_stride(sizes.bwd_tape_bytes, bsz) : 0ULL;
  const uint64_t total_tape_bytes =
      eff_save ? compute_batched_tape_total(lane_tape_stride, bsz) : 0ULL;
  at::Tensor s_out = has_single ? at::empty(s_exec.sizes(), s_exec.options()) : at::empty({0}, opts);
  at::Tensor z_out = at::empty(z.sizes(), opts);
  at::Tensor tape = alloc_aligned_u8(opts, total_tape_bytes);
  at::Tensor scratch = alloc_aligned_u8(opts, sizes.fwd_scratch_bytes);
  TORCH_CHECK(
      static_cast<uint64_t>(scratch.numel()) >= sizes.fwd_scratch_bytes,
      "fwd_scratch allocation too small");

  const bool has_extra_single_bias =
      extra_single_attn_bias.has_value() &&
      extra_single_attn_bias->defined() &&
      extra_single_attn_bias->numel() > 0;
  at::Tensor extra_single_t;
  uint8_t extra_single_is_bf16 = 0u;
  if (has_extra_single_bias) {
    TORCH_CHECK(
        bsz == 1,
        "extra_single_attn_bias is only supported for batch size 1, got B=",
        bsz);
    TORCH_CHECK(has_single, "extra_single_attn_bias requires SINGLE_APB and non-empty s");
    extra_single_t = *extra_single_attn_bias;
    TORCH_CHECK(extra_single_t.is_cuda(), "extra_single_attn_bias must be a CUDA tensor");
    TORCH_CHECK(extra_single_t.get_device() == dev_idx,
                "extra_single_attn_bias must reside on CUDA device ", dev_idx);
    TORCH_CHECK(extra_single_t.is_contiguous(), "extra_single_attn_bias must be contiguous");
    TORCH_CHECK(
        extra_single_t.dim() == 2 &&
            extra_single_t.size(0) == seq_len &&
            extra_single_t.size(1) == seq_len,
        "extra_single_attn_bias must have shape [", seq_len, ", ", seq_len, "], got ",
        extra_single_t.sizes());
    TORCH_CHECK(
        extra_single_t.scalar_type() == at::kBFloat16 ||
            extra_single_t.scalar_type() == at::kFloat,
        "extra_single_attn_bias must have dtype BF16 or FP32, got ",
        extra_single_t.scalar_type());
    extra_single_is_bf16 = (extra_single_t.scalar_type() == at::kBFloat16) ? 1u : 0u;
  }

  const uint64_t z_lane_bytes =
      static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(seq_len) *
      static_cast<uint64_t>(c_z) * static_cast<uint64_t>(z.element_size());
  const uint64_t s_lane_bytes =
      has_single
          ? (static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(c_s) *
             static_cast<uint64_t>(s_exec.element_size()))
          : 0ULL;
  const uint8_t* z_in_base = static_cast<const uint8_t*>(z.data_ptr());
  uint8_t* z_out_base = static_cast<uint8_t*>(z_out.data_ptr());
  const uint8_t* s_in_base = has_single ? static_cast<const uint8_t*>(s_exec.data_ptr()) : nullptr;
  uint8_t* s_out_base = has_single ? static_cast<uint8_t*>(s_out.data_ptr()) : nullptr;
  const uint8_t* sm_base = has_seq_mask ? sm_u8.data_ptr<uint8_t>() : nullptr;
  const uint8_t* pm_base = has_pair_mask ? pm_u8.data_ptr<uint8_t>() : nullptr;
  uint8_t* tape_base = (eff_save && tape.numel() > 0) ? static_cast<uint8_t*>(tape.data_ptr()) : nullptr;
  void* stream_ptr = current_stream_ptr(dev_idx);

  for (int64_t b = 0; b < bsz; ++b) {
    const uint64_t ub = static_cast<uint64_t>(b);
    AfmPfPairformerFwdArgsV2 args_v2{};
    AfmPfPairformerFwdArgs& args = args_v2.base;
    args.struct_bytes = static_cast<uint32_t>(
        has_extra_single_bias ? sizeof(AfmPfPairformerFwdArgsV2) : sizeof(AfmPfPairformerFwdArgs));
    args.cfg = cfg;
    args.s_in = has_single ? (s_in_base + ub * s_lane_bytes) : nullptr;
    args.s_out = has_single ? (s_out_base + ub * s_lane_bytes) : nullptr;
    args.z_in = z_in_base + ub * z_lane_bytes;
    args.z_out = z_out_base + ub * z_lane_bytes;
    args.seq_mask_u8 = has_seq_mask ? (sm_base + b * sm_lane_stride) : nullptr;
    args.pair_mask_2d_u8 = has_pair_mask ? (pm_base + b * pm_lane_stride) : nullptr;
    args.slab = weight_slab.numel() > 0 ? weight_slab.data_ptr() : nullptr;
    args.slab_bytes = static_cast<uint64_t>(weight_slab.numel());
    args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
    args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
    args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
    args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
    args.tape_out = (tape_base != nullptr) ? (tape_base + ub * lane_tape_stride) : nullptr;
    args.tape_bytes = eff_save ? sizes.bwd_tape_bytes : 0ULL;
    args.save_for_bwd = eff_save ? 1u : 0u;
    args.flags = 0u;
    if (has_extra_single_bias) {
      args_v2.extra_single_attn_bias = extra_single_t.data_ptr();
      args_v2.extra_single_bias_is_bf16 = extra_single_is_bf16;
    }
    const int32_t rc = afm_pf_pairformer_fwd(
        reinterpret_cast<const AfmPfPairformerFwdArgs*>(&args_v2), stream_ptr);
    if (bsz > 1) {
      TORCH_CHECK(
          rc == AFM_PF_OK,
          "afm_pf_pairformer_fwd failed at batch lane ",
          b,
          "/",
          bsz,
          " with status ",
          rc,
          " (",
          afm_pf_status_str(rc, cfg.arch_id, cfg.op_flags),
          ")");
    } else {
      TORCH_CHECK(
          rc == AFM_PF_OK,
          "afm_pf_pairformer_fwd failed with status ",
          rc,
          " (",
          afm_pf_status_str(rc, cfg.arch_id, cfg.op_flags),
          ")");
    }
  }
  g_last_pf_tape_tier = eff_save ? static_cast<uint32_t>(sizes.reserved[0]) : 0u;
  g_last_pf_tape_bytes = total_tape_bytes;
  return {s_out, z_out, tape};
#else
  (void)extra_single_attn_bias;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<at::Tensor, at::Tensor> py_pair_only_fwd(
    const at::Tensor& z,
    const at::Tensor& pair_mask,
    const at::Tensor& weight_slab,
    const at::Tensor& cublas_ws,
    int64_t model_kind,
    int64_t op_flags,
    int64_t n_blocks,
    int64_t c_z_mid,
    int64_t h_tri,
    int64_t d_tri,
    int64_t pair_trans_hidden,
    double eps_norm,
    bool norm_has_offset,
    bool save_for_bwd,
    int64_t vram_budget_bytes = 0) {
  validate_mask_provenance_flags(static_cast<uint64_t>(op_flags));
  at::Tensor empty_s;
  at::Tensor empty_sm;
  int64_t eff_flags = op_flags & ~static_cast<int64_t>(AFM_PF_OP_SINGLE_APB);
  if ((static_cast<uint64_t>(eff_flags) & AFM_PF_OP_MASK_SEPARABLE_PADDED) != 0ULL &&
      pair_mask.defined() && pair_mask.numel() > 0) {
    eff_flags &= ~static_cast<int64_t>(AFM_PF_OP_MASK_SEPARABLE_PADDED);
  }
  auto [s_unused, z_out, tape] = py_pairformer_fwd(
      empty_s, z, empty_sm, pair_mask, weight_slab, cublas_ws,
      model_kind, eff_flags, n_blocks, c_z_mid, h_tri, d_tri, /*h_s=*/0, /*d_s=*/0,
      pair_trans_hidden, /*single_trans_hidden=*/0, eps_norm, /*attn_mask_bias=*/-1e9,
      norm_has_offset, save_for_bwd, vram_budget_bytes);
  (void)s_unused;
  return {z_out, tape};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_msa_module_fwd(
    const at::Tensor& m,
    const at::Tensor& z,
    const at::Tensor& msa_mask,
    const at::Tensor& pair_mask,
    const at::Tensor& weight_slab,
    const at::Tensor& cublas_ws,
    int64_t model_kind,
    int64_t op_flags,
    int64_t n_blocks,
    int64_t c_z_mid,
    int64_t c_opm,
    int64_t h_tri,
    int64_t d_tri,
    int64_t h_msa,
    int64_t d_msa,
    int64_t pair_trans_hidden,
    int64_t msa_trans_hidden,
    double eps_norm,
    double opm_eps,
    bool norm_has_offset,
    bool save_for_bwd) {
  (void)opm_eps;
  (void)save_for_bwd;
  check_api_version();
  validate_c_opm(model_kind, c_opm);
  TORCH_CHECK(z.is_cuda(), "z must be a CUDA tensor");
  const int64_t dev_idx = z.get_device();
  check_cuda_bf16(m, "m", dev_idx);
  check_cuda_bf16(z, "z", dev_idx);

  at::Tensor empty_s;
  at::Tensor empty_sm;
  int64_t seq_len = 0;
  int64_t c_z = 0;
  int64_t c_s_unused = 0;
  validate_pair_and_seq_shapes(
      z, empty_s, empty_sm, pair_mask, /*has_single=*/false, &seq_len, &c_z, &c_s_unused);
  (void)c_s_unused;
  TORCH_CHECK(
      m.dim() == 3 || m.dim() == 4,
      "m must have shape [N_msa, L, C_m] or [1, N_msa, L, C_m], got ",
      m.sizes());
  if (m.dim() == 4) {
    TORCH_CHECK(m.size(0) == 1, "m batch size must be 1, got ", m.size(0));
  }
  const int64_t n_msa = m.size(-3);
  TORCH_CHECK(n_msa > 0, "m N_msa must be > 0");
  TORCH_CHECK(
      m.size(-2) == seq_len,
      "m seq_len must match z seq_len=",
      seq_len,
      ", got ",
      m.sizes());
  const int64_t c_m = m.size(-1);
  TORCH_CHECK(c_m > 0, "m channel width C_m must be > 0");
  if (msa_mask.defined() && msa_mask.numel() > 0) {
    TORCH_CHECK(
        msa_mask.dim() == 2 || msa_mask.dim() == 3,
        "msa_mask must have shape [N_msa, L] or [1, N_msa, L], got ",
        msa_mask.sizes());
    if (msa_mask.dim() == 3) {
      TORCH_CHECK(
          msa_mask.size(0) == 1,
          "msa_mask batch size must be 1, got ",
          msa_mask.size(0));
    }
    TORCH_CHECK(
        msa_mask.size(-2) == n_msa && msa_mask.size(-1) == seq_len,
        "msa_mask must match [N_msa, L] = [",
        n_msa,
        ", ",
        seq_len,
        "], got ",
        msa_mask.sizes());
  }

  const bool skip_tm = (static_cast<uint64_t>(op_flags) & AFM_PF_OP_SKIP_TRIMUL) != 0ULL;
  const int64_t eff_c_z_mid = (skip_tm || c_z == 0) ? 0 : c_z_mid;
  TORCH_CHECK(
      skip_tm || c_z == 0 || eff_c_z_mid > 0,
      "c_z_mid must be > 0 when TriMul is enabled");
  const uint32_t tf = resolve_trans_factor(
      c_z, /*c_s=*/0, c_m, pair_trans_hidden, /*single_trans_hidden=*/0, msa_trans_hidden, 0);

  validate_mask_provenance_flags(static_cast<uint64_t>(op_flags));
  int64_t eff_op_flags = op_flags;
  if ((static_cast<uint64_t>(eff_op_flags) & AFM_PF_OP_MASK_SEPARABLE_PADDED) != 0ULL &&
      pair_mask.defined() && pair_mask.numel() > 0) {
    eff_op_flags &= ~static_cast<int64_t>(AFM_PF_OP_MASK_SEPARABLE_PADDED);
  }
  const AfmPfConfig cfg = make_config(
      model_kind, eff_op_flags, seq_len, /*b_samples=*/1, n_msa, n_blocks,
      c_z, eff_c_z_mid, /*c_s=*/0, c_m, h_tri, d_tri, /*h_s=*/0, /*d_s=*/0, h_msa, d_msa,
      tf, eps_norm, norm_has_offset, /*arch_id=*/0, /*has_dev=*/true, dev_idx);
  const AfmPfSizes sizes = query_sizes_checked(cfg);
  check_slab_and_ws(weight_slab, cublas_ws, sizes, dev_idx);

#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const uint64_t u_flags = static_cast<uint64_t>(eff_op_flags);
  const bool mask_all_valid = (u_flags & AFM_PF_OP_MASK_ALL_VALID) != 0ULL;
  const at::Tensor mm_u8 = ensure_u8_mask(msa_mask, "msa_mask", dev_idx);
  const at::Tensor pm_u8 =
      mask_all_valid
          ? at::Tensor{}
          : ensure_u8_mask(pair_mask, "pair_mask", dev_idx);
  const at::TensorOptions opts = z.options();
  at::Tensor m_out = at::empty(m.sizes(), m.options());
  at::Tensor z_out = at::empty(z.sizes(), opts);
  at::Tensor tape = at::empty({0}, opts.dtype(at::kByte));
  at::Tensor scratch = alloc_aligned_u8(opts, sizes.fwd_scratch_bytes);
  TORCH_CHECK(
      static_cast<uint64_t>(scratch.numel()) >= sizes.fwd_scratch_bytes,
      "msa fwd_scratch allocation too small");

  AfmPfMsaModuleFwdArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfMsaModuleFwdArgs));
  args.cfg = cfg;
  args.m_in = m.data_ptr();
  args.m_out = m_out.data_ptr();
  args.z_in = z.data_ptr();
  args.z_out = z_out.data_ptr();
  args.seq_mask_u8 = nullptr;
  args.msa_mask_u8 = mm_u8.defined() && mm_u8.numel() > 0 ? mm_u8.data_ptr<uint8_t>() : nullptr;
  args.pair_mask_2d_u8 =
      pm_u8.defined() && pm_u8.numel() > 0 ? pm_u8.data_ptr<uint8_t>() : nullptr;
  args.seq_weights_f32 = nullptr;
  args.slab = weight_slab.numel() > 0 ? weight_slab.data_ptr() : nullptr;
  args.slab_bytes = static_cast<uint64_t>(weight_slab.numel());
  args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
  args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
  args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
  args.flags = 0u;
  const int32_t rc = afm_pf_msa_module_fwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(
      rc == AFM_PF_OK,
      "afm_pf_msa_module_fwd failed with status ",
      rc,
      " (",
      afm_pf_status_str(rc, cfg.arch_id, cfg.op_flags),
      ")");
  return {m_out, z_out, tape};
#else
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<at::Tensor, at::Tensor> py_diff_transformer_fwd(
    const at::Tensor& a,
    const at::Tensor& s_cond,
    const at::Tensor& z_bias,
    const at::Tensor& seq_mask,
    const at::Tensor& weight_slab,
    const at::Tensor& cublas_ws,
    int64_t model_kind,
    int64_t op_flags,
    int64_t n_blocks,
    int64_t h_s,
    int64_t d_s,
    int64_t single_trans_hidden,
    double eps_norm,
    double attn_mask_bias,
    bool save_for_bwd,
    const c10::optional<at::Tensor>& pair_bias_scales = c10::nullopt,
    int64_t c_s_cond = 0,
    int64_t norm_kind = 0) {
  (void)attn_mask_bias;
  (void)save_for_bwd;
  check_api_version();
  TORCH_CHECK(a.is_cuda(), "a must be a CUDA tensor");
  const int64_t dev_idx = a.get_device();
  uint64_t eff_op_flags = static_cast<uint64_t>(op_flags);
  const bool precomp_bias =
      (eff_op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL;
  const bool scond_bcast =
      (eff_op_flags & AFM_PF_OP_DIFF_SCOND_BROADCAST_B) != 0ULL;
  const bool precomp_e4m3 =
      (eff_op_flags & AFM_PF_OP_DIFF_PRECOMP_E4M3_BIAS) != 0ULL;

  check_cuda_bf16(a, "a", dev_idx);
  check_cuda_bf16(s_cond, "s_cond", dev_idx);
  if (precomp_e4m3) {
    TORCH_CHECK(
        precomp_bias,
        "DIFF_PRECOMP_E4M3_BIAS requires SINGLE_PRECOMPUTED_BIAS");
    TORCH_CHECK(z_bias.is_cuda(), "z_bias must be a CUDA tensor");
    TORCH_CHECK(z_bias.get_device() == dev_idx, "z_bias must reside on CUDA device ", dev_idx);
    TORCH_CHECK(z_bias.is_contiguous(), "z_bias must be contiguous");
    TORCH_CHECK(
        z_bias.scalar_type() == at::kByte || z_bias.scalar_type() == at::kFloat8_e4m3fn,
        "E4M3 precomputed pair_bias_in must have dtype uint8 or float8_e4m3fn, got ",
        z_bias.scalar_type());
  } else {
    check_cuda_bf16(z_bias, "z_bias", dev_idx);
  }

  TORCH_CHECK(
      a.dim() == 3,
      "a must have shape [B_samples, L, C_s], got ",
      a.sizes());
  const int64_t b_samples = a.size(0);
  const int64_t seq_len = a.size(1);
  const int64_t c_s = a.size(2);
  TORCH_CHECK(
      b_samples >= 1 && b_samples <= static_cast<int64_t>(AFM_PF_MAX_BATCH),
      "a batch size B_samples must be in [1, ",
      AFM_PF_MAX_BATCH,
      "], got ",
      b_samples);
  TORCH_CHECK(seq_len > 0 && c_s > 0, "a must have positive L and C_s, got ", a.sizes());
  const int64_t c_s_cond_eff = (c_s_cond > 0) ? c_s_cond : s_cond.size(-1);
  TORCH_CHECK(c_s_cond_eff > 0, "s_cond width C_s_cond must be > 0");
  if (scond_bcast) {
    const bool ok_2d =
        s_cond.dim() == 2 && s_cond.size(0) == seq_len && s_cond.size(1) == c_s_cond_eff;
    const bool ok_3d =
        s_cond.dim() == 3 && s_cond.size(0) == 1 && s_cond.size(1) == seq_len &&
        s_cond.size(2) == c_s_cond_eff;
    TORCH_CHECK(
        ok_2d || ok_3d,
        "Broadcast s_cond must have shape [L, C_s_cond] or [1, L, C_s_cond] with L=",
        seq_len,
        " C_s_cond=",
        c_s_cond_eff,
        ", got ",
        s_cond.sizes());
  } else {
    TORCH_CHECK(
        s_cond.dim() == 3 && s_cond.size(0) == b_samples &&
            s_cond.size(1) == seq_len && s_cond.size(2) == c_s_cond_eff,
        "s_cond must have shape [",
        b_samples,
        ", ",
        seq_len,
        ", ",
        c_s_cond_eff,
        "], got ",
        s_cond.sizes());
  }
  if (seq_mask.defined() && seq_mask.numel() > 0) {
    TORCH_CHECK(
        seq_mask.dim() == 1 || seq_mask.dim() == 2,
        "seq_mask must have shape [L] or [1, L], got ",
        seq_mask.sizes());
    if (seq_mask.dim() == 2) {
      TORCH_CHECK(seq_mask.size(0) == 1, "seq_mask batch size must be 1, got ", seq_mask.size(0));
    }
    TORCH_CHECK(
        seq_mask.size(-1) == seq_len,
        "seq_mask length must match L=",
        seq_len,
        ", got ",
        seq_mask.sizes());
  }

  at::Tensor scales_t;
  if (precomp_bias) {
    if (z_bias.dim() == 3) {
      TORCH_CHECK(
          z_bias.size(0) == h_s && z_bias.size(1) == seq_len && z_bias.size(2) == seq_len,
          "Shared pair_bias_in must have shape [H_s, L, L] = [",
          h_s,
          ", ",
          seq_len,
          ", ",
          seq_len,
          "], got ",
          z_bias.sizes());
      TORCH_CHECK(
          (eff_op_flags & kPerBlockBiasFlag) == 0ULL,
          "SINGLE_PER_BLOCK_BIAS set with 3D shared pair_bias_in");
    } else if (z_bias.dim() == 4) {
      TORCH_CHECK(
          z_bias.size(0) == n_blocks && z_bias.size(1) == h_s &&
              z_bias.size(2) == seq_len && z_bias.size(3) == seq_len,
          "Per-block pair_bias_in must have shape [num_blocks, H_s, L, L] = [",
          n_blocks,
          ", ",
          h_s,
          ", ",
          seq_len,
          ", ",
          seq_len,
          "], got ",
          z_bias.sizes());
      eff_op_flags |= kPerBlockBiasFlag;
    } else {
      TORCH_CHECK(
          false,
          "pair_bias_in must have shape [H_s, L, L] or [num_blocks, H_s, L, L], got ",
          z_bias.sizes());
    }
  } else {
    TORCH_CHECK(
        (eff_op_flags & kPerBlockBiasFlag) == 0ULL,
        "SINGLE_PER_BLOCK_BIAS requires SINGLE_PRECOMPUTED_BIAS");
    TORCH_CHECK(
        z_bias.dim() == 3 || z_bias.dim() == 4,
        "z_in must have shape [L, L, C_z] or [1, L, L, C_z], got ",
        z_bias.sizes());
    if (z_bias.dim() == 4) {
      TORCH_CHECK(z_bias.size(0) == 1, "z_in batch size must be 1, got ", z_bias.size(0));
    }
    TORCH_CHECK(
        z_bias.size(-3) == seq_len && z_bias.size(-2) == seq_len,
        "z_in spatial dims must match [L, L] with L=",
        seq_len,
        ", got ",
        z_bias.sizes());
  }
  if (precomp_e4m3) {
    TORCH_CHECK(
        pair_bias_scales.has_value() && pair_bias_scales->defined() &&
            pair_bias_scales->numel() > 0,
        "DIFF_PRECOMP_E4M3_BIAS requires non-empty FP32 pair_bias_scales");
    scales_t = *pair_bias_scales;
    check_cuda_dtype(scales_t, at::kFloat, "pair_bias_scales", dev_idx);
    if (z_bias.dim() == 3) {
      TORCH_CHECK(
          scales_t.dim() == 1 && scales_t.size(0) == h_s,
          "Shared E4M3 pair_bias_scales must have shape [H_s] = [",
          h_s,
          "], got ",
          scales_t.sizes());
    } else {
      TORCH_CHECK(
          scales_t.dim() == 2 && scales_t.size(0) == n_blocks && scales_t.size(1) == h_s,
          "Per-block E4M3 pair_bias_scales must have shape [num_blocks, H_s] = [",
          n_blocks,
          ", ",
          h_s,
          "], got ",
          scales_t.sizes());
    }
  } else {
    TORCH_CHECK(
        !pair_bias_scales.has_value() || !pair_bias_scales->defined() ||
            pair_bias_scales->numel() == 0,
        "pair_bias_scales is only valid when DIFF_PRECOMP_E4M3_BIAS is set");
  }
  int64_t c_z = 0;
  if (!precomp_bias) {
    c_z = z_bias.size(-1);
    TORCH_CHECK(c_z > 0, "z_in channel width C_z must be > 0");
  }
  const uint32_t tf = resolve_trans_factor(
      /*c_z=*/0, c_s, /*c_m=*/0, /*pair_trans_hidden=*/0, single_trans_hidden, 0, 0);

  validate_mask_provenance_flags(eff_op_flags);
  AfmPfConfig cfg = make_config(
      model_kind, static_cast<int64_t>(eff_op_flags), seq_len, b_samples, /*n_msa=*/0, n_blocks,
      c_z, /*c_z_mid=*/0, c_s, /*c_m=*/0, /*h_tri=*/0, /*d_tri=*/0, h_s, d_s,
      /*h_msa=*/0, /*d_msa=*/0, tf, eps_norm, /*norm_has_offset=*/false,
      /*arch_id=*/0, /*has_dev=*/true, dev_idx);
  set_cfg_c_s_cond_if_asym(cfg, c_s, c_s_cond_eff);
  if (norm_kind == static_cast<int64_t>(AFM_PF_NORM_RMS)) {
    cfg.norm_single.kind = AFM_PF_NORM_RMS;
  }
  const AfmPfSizes sizes = query_sizes_checked(cfg);
  check_slab_and_ws(weight_slab, cublas_ws, sizes, dev_idx);

#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const bool mask_all_valid = (eff_op_flags & AFM_PF_OP_MASK_ALL_VALID) != 0ULL;
  const at::Tensor sm_u8 =
      mask_all_valid ? at::Tensor{} : ensure_u8_mask(seq_mask, "seq_mask", dev_idx);
  const at::TensorOptions opts = a.options();
  at::Tensor a_out = at::empty(a.sizes(), opts);
  at::Tensor tape = at::empty({0}, opts.dtype(at::kByte));
  at::Tensor scratch = alloc_aligned_u8(opts, sizes.fwd_scratch_bytes);
  TORCH_CHECK(
      static_cast<uint64_t>(scratch.numel()) >= sizes.fwd_scratch_bytes,
      "diff fwd_scratch allocation too small");

  int32_t rc = AFM_PF_OK;
  if (precomp_e4m3) {
    AfmPfDiffFwdArgsV2 args_v2{};
    args_v2.base.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfDiffFwdArgsV2));
    args_v2.base.cfg = cfg;
    args_v2.base.a_in = a.data_ptr();
    args_v2.base.a_out = a_out.data_ptr();
    args_v2.base.s_cond = s_cond.data_ptr();
    args_v2.base.z_in = nullptr;
    args_v2.base.pair_bias_in = z_bias.data_ptr();
    args_v2.base.seq_mask_u8 = sm_u8.defined() && sm_u8.numel() > 0 ? sm_u8.data_ptr<uint8_t>() : nullptr;
    args_v2.base.pair_mask_2d_u8 = nullptr;
    args_v2.base.slab = weight_slab.numel() > 0 ? weight_slab.data_ptr() : nullptr;
    args_v2.base.slab_bytes = static_cast<uint64_t>(weight_slab.numel());
    args_v2.base.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
    args_v2.base.scratch_bytes = static_cast<uint64_t>(scratch.numel());
    args_v2.base.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
    args_v2.base.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
    args_v2.base.flags = 0u;
    args_v2.pair_bias_scales_in = scales_t.data_ptr<float>();
    rc = afm_pf_diff_transformer_fwd(
        reinterpret_cast<const AfmPfDiffFwdArgs*>(&args_v2), current_stream_ptr(dev_idx));
  } else {
    AfmPfDiffFwdArgs args{};
    args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfDiffFwdArgs));
    args.cfg = cfg;
    args.a_in = a.data_ptr();
    args.a_out = a_out.data_ptr();
    args.s_cond = s_cond.data_ptr();
    args.z_in = precomp_bias ? nullptr : z_bias.data_ptr();
    args.pair_bias_in = precomp_bias ? z_bias.data_ptr() : nullptr;
    args.seq_mask_u8 = sm_u8.defined() && sm_u8.numel() > 0 ? sm_u8.data_ptr<uint8_t>() : nullptr;
    args.pair_mask_2d_u8 = nullptr;
    args.slab = weight_slab.numel() > 0 ? weight_slab.data_ptr() : nullptr;
    args.slab_bytes = static_cast<uint64_t>(weight_slab.numel());
    args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
    args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
    args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
    args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
    args.flags = 0u;
    rc = afm_pf_diff_transformer_fwd(&args, current_stream_ptr(dev_idx));
  }
  TORCH_CHECK(
      rc == AFM_PF_OK,
      "afm_pf_diff_transformer_fwd failed with status ",
      rc,
      " (",
      afm_pf_status_str(rc, cfg.arch_id, cfg.op_flags),
      ")");
  return {a_out, tape};
#else
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<at::Tensor, at::Tensor> py_pairformer_bwd(
    const at::Tensor& ds_out,
    const at::Tensor& dz_out,
    const at::Tensor& s,
    const at::Tensor& z,
    const at::Tensor& seq_mask,
    const at::Tensor& pair_mask,
    const at::Tensor& weight_slab,
    const at::Tensor& cublas_ws,
    const at::Tensor& tape,
    int64_t model_kind,
    int64_t op_flags,
    int64_t n_blocks,
    int64_t c_z_mid,
    int64_t h_tri,
    int64_t d_tri,
    int64_t h_s,
    int64_t d_s,
    int64_t pair_trans_hidden,
    int64_t single_trans_hidden,
    double eps_norm,
    double attn_mask_bias,
    bool norm_has_offset,
    int64_t vram_budget_bytes = 0) {
  (void)attn_mask_bias;
  check_api_version();
  TORCH_CHECK(vram_budget_bytes >= 0, "vram_budget_bytes must be >= 0");
  TORCH_CHECK(z.is_cuda(), "z must be a CUDA tensor");
  const int64_t dev_idx = z.get_device();
  check_cuda_bf16(dz_out, "dz_out", dev_idx);
  check_cuda_bf16(z, "z", dev_idx);
  check_cuda_u8_aligned(tape, "tape", dev_idx, /*check_align=*/true);
  const bool has_single =
      ((static_cast<uint64_t>(op_flags) & AFM_PF_OP_SINGLE_APB) != 0ULL) &&
      s.defined() && s.numel() > 0;
  if (has_single) {
    check_cuda_bf16(ds_out, "ds_out", dev_idx);
    check_cuda_bf16(s, "s", dev_idx);
  }
  int64_t seq_len = 0;
  int64_t c_z = 0;
  int64_t c_s = 0;
  int64_t bsz = 1;
  validate_pair_and_seq_shapes(
      z, s, seq_mask, pair_mask, has_single, &seq_len, &c_z, &c_s, &bsz);
  TORCH_CHECK(
      dz_out.sizes() == z.sizes(),
      "dz_out must match z shape ",
      z.sizes(),
      ", got ",
      dz_out.sizes());
  if (has_single) {
    TORCH_CHECK(
        ds_out.sizes() == s.sizes(),
        "ds_out must match s shape ",
        s.sizes(),
        ", got ",
        ds_out.sizes());
  }
  const bool skip_tm = (static_cast<uint64_t>(op_flags) & AFM_PF_OP_SKIP_TRIMUL) != 0ULL;
  const int64_t eff_c_z_mid = (skip_tm || c_z == 0) ? 0 : c_z_mid;
  TORCH_CHECK(
      skip_tm || c_z == 0 || eff_c_z_mid > 0,
      "c_z_mid must be > 0 when TriMul is enabled");
  const uint32_t tf = resolve_trans_factor(
      c_z, c_s, /*c_m=*/0, pair_trans_hidden, has_single ? single_trans_hidden : 0, /*msa_trans_hidden=*/0, 0);

  validate_mask_provenance_flags(static_cast<uint64_t>(op_flags));
  AfmPfConfig cfg = make_config(
      model_kind, op_flags, seq_len, /*b_samples=*/1, /*n_msa=*/0, n_blocks,
      c_z, eff_c_z_mid, c_s, /*c_m=*/0, h_tri, d_tri,
      has_single ? h_s : 0, has_single ? d_s : 0, /*h_msa=*/0, /*d_msa=*/0,
      tf, eps_norm, norm_has_offset, /*arch_id=*/0, /*has_dev=*/true, dev_idx);
  const uint64_t lane_vram_budget =
      (vram_budget_bytes > 0) ? static_cast<uint64_t>(vram_budget_bytes / bsz) : 0ULL;
  afm_pf_set_vram_budget_bytes(&cfg, lane_vram_budget);
  set_cfg_single_trans_factor_if_asym(cfg, c_s, has_single ? single_trans_hidden : 0, tf);
  const AfmPfSizes sizes = query_sizes_checked(cfg);
  TORCH_CHECK(
      sizes.bwd_tape_bytes > 0ULL,
      "Native CUDA Pairformer backward unavailable for this configuration (bwd_tape_bytes == 0).");
  const uint64_t lane_tape_stride = compute_batched_tape_stride(sizes.bwd_tape_bytes, bsz);
  const uint64_t total_tape_bytes = compute_batched_tape_total(lane_tape_stride, bsz);
  TORCH_CHECK(
      static_cast<uint64_t>(tape.numel()) >= total_tape_bytes,
      "tape too small: need ",
      total_tape_bytes,
      " bytes, got ",
      tape.numel());
  check_slab_and_ws(weight_slab, cublas_ws, sizes, dev_idx);

#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const uint64_t u_flags = static_cast<uint64_t>(op_flags);
  const bool mask_all_valid = (u_flags & AFM_PF_OP_MASK_ALL_VALID) != 0ULL;
  const bool mask_sep_padded = (u_flags & AFM_PF_OP_MASK_SEPARABLE_PADDED) != 0ULL;
  const at::Tensor sm_u8 =
      mask_all_valid ? at::Tensor{} : ensure_u8_mask(seq_mask, "seq_mask", dev_idx);
  const bool has_seq_mask = sm_u8.defined() && sm_u8.numel() > 0;
  const at::Tensor pm_u8 =
      (mask_all_valid || (mask_sep_padded && has_seq_mask))
          ? at::Tensor{}
          : ensure_u8_mask(pair_mask, "pair_mask", dev_idx);
  const bool has_pair_mask = pm_u8.defined() && pm_u8.numel() > 0;
  const int64_t sm_lane_stride =
      (has_seq_mask && bsz > 1 && sm_u8.dim() == 2 && sm_u8.size(0) == bsz) ? seq_len : 0;
  const int64_t pm_lane_stride =
      (has_pair_mask && bsz > 1 && pm_u8.dim() == 3 && pm_u8.size(0) == bsz)
          ? (seq_len * seq_len)
          : 0;
  const at::TensorOptions opts = z.options();
  at::Tensor ds_in = has_single ? at::empty(s.sizes(), s.options()) : at::empty({0}, opts);
  at::Tensor dz_in = at::empty(z.sizes(), opts);
  at::Tensor scratch = alloc_aligned_u8(opts, sizes.bwd_scratch_bytes);
  TORCH_CHECK(
      static_cast<uint64_t>(scratch.numel()) >= sizes.bwd_scratch_bytes,
      "bwd_scratch allocation too small");

  const uint64_t z_lane_bytes =
      static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(seq_len) *
      static_cast<uint64_t>(c_z) * static_cast<uint64_t>(z.element_size());
  const uint64_t s_lane_bytes =
      has_single
          ? (static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(c_s) *
             static_cast<uint64_t>(s.element_size()))
          : 0ULL;
  const uint8_t* ds_out_base = has_single ? static_cast<const uint8_t*>(ds_out.data_ptr()) : nullptr;
  const uint8_t* dz_out_base = static_cast<const uint8_t*>(dz_out.data_ptr());
  uint8_t* ds_in_base = has_single ? static_cast<uint8_t*>(ds_in.data_ptr()) : nullptr;
  uint8_t* dz_in_base = static_cast<uint8_t*>(dz_in.data_ptr());
  const uint8_t* sm_base = has_seq_mask ? sm_u8.data_ptr<uint8_t>() : nullptr;
  const uint8_t* pm_base = has_pair_mask ? pm_u8.data_ptr<uint8_t>() : nullptr;
  const uint8_t* tape_base = tape.numel() > 0 ? static_cast<const uint8_t*>(tape.data_ptr()) : nullptr;
  void* stream_ptr = current_stream_ptr(dev_idx);

  for (int64_t b = 0; b < bsz; ++b) {
    const uint64_t ub = static_cast<uint64_t>(b);
    AfmPfPairformerBwdArgs args{};
    args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfPairformerBwdArgs));
    args.cfg = cfg;
    args.ds_out = has_single ? (ds_out_base + ub * s_lane_bytes) : nullptr;
    args.dz_out = dz_out_base + ub * z_lane_bytes;
    args.ds_in = has_single ? (ds_in_base + ub * s_lane_bytes) : nullptr;
    args.dz_in = dz_in_base + ub * z_lane_bytes;
    args.seq_mask_u8 = has_seq_mask ? (sm_base + b * sm_lane_stride) : nullptr;
    args.pair_mask_2d_u8 = has_pair_mask ? (pm_base + b * pm_lane_stride) : nullptr;
    args.slab = weight_slab.numel() > 0 ? weight_slab.data_ptr() : nullptr;
    args.slab_bytes = static_cast<uint64_t>(weight_slab.numel());
    args.tape_in = (tape_base != nullptr) ? (tape_base + ub * lane_tape_stride) : nullptr;
    args.tape_bytes = (bsz == 1) ? static_cast<uint64_t>(tape.numel()) : sizes.bwd_tape_bytes;
    args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
    args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
    args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
    args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
    args.flags = 0u;
    const int32_t rc = afm_pf_pairformer_bwd(&args, stream_ptr);
    if (bsz > 1) {
      TORCH_CHECK(
          rc == AFM_PF_OK,
          "afm_pf_pairformer_bwd failed at batch lane ",
          b,
          "/",
          bsz,
          " with status ",
          rc,
          " (",
          afm_pf_status_str(rc, cfg.arch_id, cfg.op_flags),
          ")");
    } else {
      TORCH_CHECK(
          rc == AFM_PF_OK,
          "afm_pf_pairformer_bwd failed with status ",
          rc,
          " (",
          afm_pf_status_str(rc, cfg.arch_id, cfg.op_flags),
          ")");
    }
  }
  g_last_pf_tape_tier = static_cast<uint32_t>(sizes.reserved[0]);
  g_last_pf_tape_bytes = total_tape_bytes;
  return {ds_in, dz_in};
#else
  (void)seq_mask;
  (void)pair_mask;
  (void)ds_out;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

py::dict py_get_last_route_stats() {
  AfmPfRouteStats st{};
  st.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfRouteStats));
#ifdef AFM_TORCH_HAS_CUDA
  const int32_t rc = afm_pf_get_last_route_stats(&st);
  TORCH_CHECK(
      rc == AFM_PF_OK,
      "afm_pf_get_last_route_stats failed with status ",
      rc,
      " (",
      afm_pf_status_str(rc),
      ")");
#endif
  py::dict d;
  d["struct_bytes"] = st.struct_bytes;
  d["route_kind"] = st.route_kind;
  d["route_name"] = route_kind_name(st.route_kind);
  d["v1_pair_blocks"] = st.v1_pair_blocks;
  d["generic_pair_blocks"] = st.generic_pair_blocks;
  d["fallback_reason"] = st.fallback_reason;
  d["model_kind"] = st.model_kind;
  d["L"] = st.L;
  d["C_z"] = st.C_z;
  d["num_blocks"] = st.num_blocks;
  d["is_capturing"] = st.is_capturing != 0u;
  d["op_flags"] = st.op_flags;
  uint32_t v1_tm = 0u, v1_ta = 0u, seam1 = 0u, seam25 = 0u;
  uint32_t pt_bf16 = 0u, pt_mxfp8 = 0u, tape_tier = g_last_pf_tape_tier, tm_mxfp8 = 0u;
  (void)afm_pf_unpack_route_telemetry(
      st.reserved, &v1_tm, &v1_ta, &seam1, &seam25,
      &pt_bf16, &pt_mxfp8, &tape_tier, &tm_mxfp8);
  d["v1_trimul_blocks"] = v1_tm;
  d["v1_triattn_blocks"] = v1_ta;
  d["seam1_blocks"] = seam1;
  d["seam25_blocks"] = seam25;
  d["pairtrans_bf16_blocks"] = pt_bf16;
  d["pairtrans_mxfp8_blocks"] = pt_mxfp8;
  d["trimul_mxfp8_blocks"] = tm_mxfp8;
  d["tape_tier"] = tape_tier;
  d["tape_bytes"] = g_last_pf_tape_bytes;
  return d;
}

// ---------------------------------------------------------------------------
// ESMC (300M / 600M / 6B) zero-CUDA bridge wrappers (C-ABI afm_esmc_*)
// ---------------------------------------------------------------------------

inline void check_esmc_api_version() {
#ifdef AFM_TORCH_HAS_CUDA
  const uint32_t got = afm_esmc_api_version();
  TORCH_CHECK(
      got == AFM_ESMC_API_VERSION,
      "ariax_formers ESMC C-ABI mismatch: expected AFM_ESMC_API_VERSION=",
      AFM_ESMC_API_VERSION,
      ", got ",
      got);
#else
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
#endif
}

inline AfmEsmcConfig make_esmc_config(
    int64_t n_layers,
    int64_t d_model,
    int64_t n_heads,
    int64_t ff_hidden,
    int64_t batch_size,
    int64_t seq_len,
    int64_t fp8_weight_mode,
    int64_t seq_id_kind,
    bool collect_all_hidden,
    bool save_for_bwd,
    double residue_scaling_factor,
    double rope_base,
    double ln_eps,
    bool attn_ln_has_bias,
    bool ffn_ln_has_bias,
    bool x_in_is_fp32,
    bool x_out_is_fp32,
    int64_t arch_id,
    bool has_dev,
    int64_t dev_idx,
    int64_t op_flags = 0,
    int64_t vram_budget_bytes = 0,
    int64_t seqlen_offset = 0) {
  AfmEsmcConfig cfg{};
  cfg.struct_bytes = static_cast<uint32_t>(sizeof(AfmEsmcConfig));
  cfg.arch_id = resolve_and_validate_esmc_arch_id(arch_id, has_dev, dev_idx);
  cfg.n_layers = static_cast<uint32_t>(n_layers);
  cfg.d_model = static_cast<uint32_t>(d_model);
  cfg.n_heads = static_cast<uint32_t>(n_heads);
  cfg.head_dim = AFM_ESMC_HEAD_DIM;
  cfg.ff_hidden = static_cast<uint32_t>(ff_hidden);
  cfg.batch_size = static_cast<uint32_t>(batch_size);
  cfg.seq_len = static_cast<uint32_t>(seq_len);
  cfg.fp8_weight_mode = static_cast<uint8_t>(fp8_weight_mode);
  cfg.seq_id_kind = static_cast<uint8_t>(seq_id_kind);
  cfg.collect_all_hidden = collect_all_hidden ? 1u : 0u;
  cfg.save_for_bwd = save_for_bwd ? 1u : 0u;
  cfg.residue_scaling_factor_f32 = static_cast<float>(residue_scaling_factor);
  cfg.rope_base_f32 = static_cast<float>(rope_base);
  cfg.ln_eps_f32 = static_cast<float>(ln_eps);
  cfg.attn_ln_has_bias = attn_ln_has_bias ? 1u : 0u;
  cfg.ffn_ln_has_bias = ffn_ln_has_bias ? 1u : 0u;
  cfg.x_in_is_fp32 = x_in_is_fp32 ? 1u : 0u;
  cfg.x_out_is_fp32 = x_out_is_fp32 ? 1u : 0u;
  cfg.op_flags = static_cast<uint64_t>(op_flags);
  if (vram_budget_bytes > 0) {
    cfg.reserved[0] = static_cast<uint64_t>(vram_budget_bytes);
  }
  TORCH_CHECK(
      seqlen_offset >= 0 &&
          seqlen_offset <= static_cast<int64_t>(AFM_ESMC_MAX_ROPE_SEQLEN_OFFSET),
      "seqlen_offset must be in [0, ",
      AFM_ESMC_MAX_ROPE_SEQLEN_OFFSET,
      "], got ",
      seqlen_offset);
  afm_esmc_set_rope_seqlen_offset(&cfg, static_cast<uint32_t>(seqlen_offset));
  return cfg;
}

inline AfmEsmcSizes query_esmc_sizes_checked(const AfmEsmcConfig& cfg) {
  check_esmc_api_version();
  AfmEsmcSizes sz{};
  sz.struct_bytes = static_cast<uint32_t>(sizeof(AfmEsmcSizes));
#ifdef AFM_TORCH_HAS_CUDA
  const int32_t rc = afm_esmc_query_sizes(&cfg, &sz);
  TORCH_CHECK(rc == AFM_ESMC_OK && sz.status == AFM_ESMC_OK,
              "afm_esmc_query_sizes failed with status ", rc);
#else
  (void)cfg;
#endif
  return sz;
}

uint32_t py_esmc_api_version() {
  check_esmc_api_version();
#ifdef AFM_TORCH_HAS_CUDA
  return afm_esmc_api_version();
#else
  return AFM_ESMC_API_VERSION;
#endif
}

int64_t py_esmc_capabilities_v2() {
#ifdef AFM_TORCH_HAS_CUDA
  return static_cast<int64_t>(afm_esmc_capabilities_v2());
#else
  return 0;
#endif
}

std::tuple<int64_t, int64_t, std::vector<int64_t>> py_esmc_slab_layout(
    const std::vector<int64_t>& config) {
  TORCH_CHECK(
      config.size() == 9 || config.size() == 10,
      "esmc_slab_layout expects 9 or 10 ints: [n_layers, d_model, n_heads, ff_hidden, "
      "attn_ln_has_bias, ffn_ln_has_bias, act_is_gelu, no_qk_ln, has_proj_bias, (opt)fp8_mode]");
  const int64_t d_model = config[1];
  const int64_t ff_hidden = config[3];
  const bool attn_ln_has_bias = config[4] != 0;
  const bool ffn_ln_has_bias = config[5] != 0;
  const bool act_is_gelu = config[6] != 0;
  const bool no_qk_ln = config[7] != 0;
  const bool has_proj_bias = config[8] != 0;
  const int64_t fp8_mode = (config.size() == 10) ? config[9] : 0;
  TORCH_CHECK(
      d_model >= 64 && (d_model % 64) == 0 && ff_hidden > 0 && (ff_hidden % 16) == 0,
      "Invalid ESMC slab layout dimensions: d_model=", d_model, ", ff_hidden=", ff_hidden);
  TORCH_CHECK(
      fp8_mode >= 0 && fp8_mode <= AFM_ESMC_FP8_MXFP8_BLK32,
      "Invalid ESMC fp8_mode=", fp8_mode);
  const uint64_t elem_w = (fp8_mode != 0) ? 1ULL : 2ULL;
  const uint64_t d = static_cast<uint64_t>(d_model);
  const uint64_t ff = static_cast<uint64_t>(ff_hidden);
  const uint64_t ff_in = act_is_gelu ? ff : (2ULL * ff);

  uint64_t d_f32 = 0, d3_f32 = 0, ffin_f32 = 0;
  uint64_t w_qkv_b = 0, w_o_b = 0, w_12_b = 0, w_3_b = 0;
  uint64_t s_qkv_b = 0, s_o_b = 0, s_12_b = 0, s_3_b = 0;
  TORCH_CHECK(
      checked_mul_u64(d, 4ULL, &d_f32) &&
          checked_mul_u64(3ULL, d_f32, &d3_f32) &&
          checked_mul_u64(ff_in, 4ULL, &ffin_f32) &&
          checked_mul_u64(3ULL * d, d, &w_qkv_b) &&
          checked_mul_u64(w_qkv_b, elem_w, &w_qkv_b) &&
          checked_mul_u64(d, d, &w_o_b) &&
          checked_mul_u64(w_o_b, elem_w, &w_o_b) &&
          checked_mul_u64(ff_in, d, &w_12_b) &&
          checked_mul_u64(w_12_b, elem_w, &w_12_b) &&
          checked_mul_u64(d, ff, &w_3_b) &&
          checked_mul_u64(w_3_b, elem_w, &w_3_b),
      "ESMC slab layout size overflow");
  if (fp8_mode == AFM_ESMC_FP8_WEIGHT_E4M3) {
    TORCH_CHECK(
        checked_mul_u64(3ULL, d_f32, &s_qkv_b) &&
            checked_mul_u64(d, 4ULL, &s_o_b) &&
            checked_mul_u64(ff_in, 4ULL, &s_12_b) &&
            checked_mul_u64(d, 4ULL, &s_3_b),
        "ESMC FP8 scale size overflow");
  } else if (fp8_mode == AFM_ESMC_FP8_MXFP8_BLK32) {
    TORCH_CHECK((ff % 32ULL) == 0ULL, "MXFP8 ESMC layout requires ff_hidden % 32 == 0");
    TORCH_CHECK(
        checked_mul_u64(3ULL * d, d / 32ULL, &s_qkv_b) &&
            checked_mul_u64(d, d / 32ULL, &s_o_b) &&
            checked_mul_u64(ff_in, d / 32ULL, &s_12_b) &&
            checked_mul_u64(d, ff / 32ULL, &s_3_b),
        "ESMC MXFP8 scale size overflow");
  }

  uint64_t cur = 0ULL;
  auto alloc_f = [&](uint64_t nbytes) -> int64_t {
    if (nbytes == 0ULL) return 0;
    uint64_t off = 0ULL, aligned_n = 0ULL;
    TORCH_CHECK(
        checked_align256_u64(cur, &off) &&
            checked_align256_u64(nbytes, &aligned_n) &&
            checked_add_u64(off, aligned_n, &cur),
        "ESMC slab layout offset overflow");
    return static_cast<int64_t>(off);
  };
  const int64_t attn_ln_w = alloc_f(d_f32);
  const int64_t attn_ln_b = alloc_f(attn_ln_has_bias ? d_f32 : 0ULL);
  const int64_t w_qkv = alloc_f(w_qkv_b);
  (void)alloc_f(s_qkv_b);
  const int64_t q_ln_w = alloc_f(no_qk_ln ? 0ULL : d_f32);
  const int64_t k_ln_w = alloc_f(no_qk_ln ? 0ULL : d_f32);
  const int64_t w_o = alloc_f(w_o_b);
  (void)alloc_f(s_o_b);
  const int64_t ffn_ln_w = alloc_f(d_f32);
  const int64_t ffn_ln_b = alloc_f(ffn_ln_has_bias ? d_f32 : 0ULL);
  const int64_t w_12 = alloc_f(w_12_b);
  (void)alloc_f(s_12_b);
  const int64_t w_3 = alloc_f(w_3_b);
  (void)alloc_f(s_3_b);
  const int64_t b_qkv = alloc_f(has_proj_bias ? d3_f32 : 0ULL);
  const int64_t b_o = alloc_f(has_proj_bias ? d_f32 : 0ULL);
  const int64_t b_up = alloc_f(has_proj_bias ? ffin_f32 : 0ULL);
  const int64_t b_down = alloc_f(has_proj_bias ? d_f32 : 0ULL);
  uint64_t stride = 0ULL;
  TORCH_CHECK(checked_align256_u64(cur, &stride), "ESMC slab stride overflow");
  // Header is 256B (sizeof(EsmcSlabHeader) == AFM_ESMC_ALIGN).
  std::vector<int64_t> offs = {
      attn_ln_w, attn_ln_b, w_qkv, q_ln_w, k_ln_w, w_o,
      ffn_ln_w, ffn_ln_b, w_12, w_3, b_qkv, b_o, b_up, b_down,
  };
  return {static_cast<int64_t>(AFM_ESMC_ALIGN), static_cast<int64_t>(stride), std::move(offs)};
}

py::dict py_esmc_query_sizes(
    int64_t n_layers,
    int64_t d_model,
    int64_t n_heads,
    int64_t ff_hidden,
    int64_t batch_size,
    int64_t seq_len,
    int64_t fp8_weight_mode,
    int64_t seq_id_kind,
    bool collect_all_hidden,
    bool save_for_bwd,
    double residue_scaling_factor,
    double rope_base,
    double ln_eps,
    bool attn_ln_has_bias,
    bool ffn_ln_has_bias,
    bool x_in_is_fp32,
    bool x_out_is_fp32,
    int64_t arch_id,
    int64_t op_flags = 0,
    int64_t vram_budget_bytes = 0) {
  const AfmEsmcConfig cfg = make_esmc_config(
      n_layers, d_model, n_heads, ff_hidden, batch_size, seq_len,
      fp8_weight_mode, seq_id_kind, collect_all_hidden, save_for_bwd,
      residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias,
      x_in_is_fp32, x_out_is_fp32, arch_id, /*has_dev=*/false, /*dev_idx=*/0,
      op_flags, vram_budget_bytes);
  const AfmEsmcSizes sz = query_esmc_sizes_checked(cfg);
  py::dict d;
  d["slab_bytes"] = sz.slab_bytes;
  d["block_stride_bytes"] = sz.block_stride_bytes;
  d["fwd_scratch_bytes"] = sz.fwd_scratch_bytes;
  d["bwd_tape_bytes"] = sz.bwd_tape_bytes;
  d["bwd_scratch_bytes"] = sz.bwd_scratch_bytes;
  d["cublas_ws_bytes"] = sz.cublas_ws_bytes;
  d["all_hidden_bytes"] = sz.all_hidden_bytes;
  d["arch_id"] = cfg.arch_id;
  d["tape_tier"] = sz.reserved[0];
  d["op_flags"] = cfg.op_flags;
  return d;
}

void py_esmc_pack_slab_v2(
    const py::list& layers_py,
    const at::Tensor& slab_dst,
    int64_t layer_start,
    int64_t n_layers,
    int64_t d_model,
    int64_t n_heads,
    int64_t ff_hidden,
    int64_t fp8_weight_mode,
    double residue_scaling_factor,
    double rope_base,
    double ln_eps,
    bool attn_ln_has_bias,
    bool ffn_ln_has_bias,
    int64_t arch_id,
    int64_t op_flags = 0,
    int64_t vram_budget_bytes = 0) {
  check_esmc_api_version();
  TORCH_CHECK(slab_dst.is_cuda(), "slab_dst must be a CUDA tensor");
  const int64_t dev_idx = slab_dst.get_device();
  check_cuda_u8_aligned(slab_dst, "slab_dst", dev_idx, /*check_align=*/true);
  const int64_t layer_count = static_cast<int64_t>(layers_py.size());
  TORCH_CHECK(layer_count >= 1, "layers must be non-empty");
  const AfmEsmcConfig cfg = make_esmc_config(
      n_layers, d_model, n_heads, ff_hidden, /*batch_size=*/1, /*seq_len=*/8,
      fp8_weight_mode, AFM_ESMC_SEQID_NONE, false, false,
      residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias,
      false, false, arch_id, /*has_dev=*/true, dev_idx, op_flags, vram_budget_bytes);
  const AfmEsmcSizes sz = query_esmc_sizes_checked(cfg);
  TORCH_CHECK(static_cast<uint64_t>(slab_dst.numel()) >= sz.slab_bytes,
              "slab_dst too small: need ", sz.slab_bytes, ", got ", slab_dst.numel());

#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  std::vector<AfmEsmcLayerRawV2> raw_layers(static_cast<size_t>(layer_count));
  std::vector<at::Tensor> keepalive;
  keepalive.reserve(static_cast<size_t>(layer_count) * 14);

  auto check_shape = [](const at::Tensor& t, const char* k, at::IntArrayRef expected) {
    TORCH_CHECK(
        t.dim() == static_cast<int64_t>(expected.size()) && t.sizes() == expected,
        "ESMC layer tensor '", k, "' shape mismatch: expected ", expected, ", got ", t.sizes());
  };
  auto get_req = [&](const py::dict& ld, const char* k, at::ScalarType dt, at::IntArrayRef expected) -> const void* {
    TORCH_CHECK(ld.contains(k), "ESMC layer dict missing required key '", k, "'");
    at::Tensor t = ld[k].cast<at::Tensor>();
    check_cuda_dtype(t, dt, k, dev_idx);
    check_shape(t, k, expected);
    keepalive.push_back(t);
    return t.data_ptr();
  };
  auto get_opt = [&](const py::dict& ld, const char* k, at::ScalarType dt, at::IntArrayRef expected) -> const void* {
    if (!ld.contains(k) || ld[k].is_none()) return nullptr;
    at::Tensor t = ld[k].cast<at::Tensor>();
    if (!t.defined() || t.numel() == 0) return nullptr;
    check_cuda_dtype(t, dt, k, dev_idx);
    check_shape(t, k, expected);
    keepalive.push_back(t);
    return t.data_ptr();
  };

  const uint64_t u_flags = static_cast<uint64_t>(op_flags);
  const bool is_gelu = (u_flags & AFM_ESMC_FLAG_ACT_GELU) != 0ULL;
  const bool ln_bias_flag = (u_flags & AFM_ESMC_FLAG_LN_BIAS) != 0ULL;
  const bool use_qk_ln = (u_flags & AFM_ESMC_FLAG_NO_QK_LN) == 0ULL;
  const bool has_proj_bias = (u_flags & AFM_ESMC_FLAG_PROJ_BIAS) != 0ULL;
  const bool req_attn_ln_b = attn_ln_has_bias || ln_bias_flag;
  const bool req_ffn_ln_b = ffn_ln_has_bias || ln_bias_flag;
  const int64_t ff_in = is_gelu ? ff_hidden : (2 * ff_hidden);
  const int64_t vec_d[1] = {d_model};
  const int64_t vec_3d[1] = {3 * d_model};
  const int64_t vec_ffin[1] = {ff_in};
  const int64_t mat_qkv[2] = {3 * d_model, d_model};
  const int64_t mat_o[2] = {d_model, d_model};
  const int64_t mat_12[2] = {ff_in, d_model};
  const int64_t mat_3[2] = {d_model, ff_hidden};

  for (int64_t i = 0; i < layer_count; ++i) {
    const py::dict ld = layers_py[static_cast<size_t>(i)].cast<py::dict>();
    AfmEsmcLayerRawV2& r = raw_layers[static_cast<size_t>(i)];
    r.attn_ln_w = static_cast<const float*>(get_req(ld, "attn_ln_w", at::kFloat, vec_d));
    r.attn_ln_b = req_attn_ln_b
        ? static_cast<const float*>(get_req(ld, "attn_ln_b", at::kFloat, vec_d))
        : static_cast<const float*>(get_opt(ld, "attn_ln_b", at::kFloat, vec_d));
    r.w_qkv = get_req(ld, "w_qkv", at::kBFloat16, mat_qkv);
    r.q_ln_w = use_qk_ln
        ? static_cast<const float*>(get_req(ld, "q_ln_w", at::kFloat, vec_d))
        : static_cast<const float*>(get_opt(ld, "q_ln_w", at::kFloat, vec_d));
    r.k_ln_w = use_qk_ln
        ? static_cast<const float*>(get_req(ld, "k_ln_w", at::kFloat, vec_d))
        : static_cast<const float*>(get_opt(ld, "k_ln_w", at::kFloat, vec_d));
    r.w_o = get_req(ld, "w_o", at::kBFloat16, mat_o);
    r.ffn_ln_w = static_cast<const float*>(get_req(ld, "ffn_ln_w", at::kFloat, vec_d));
    r.ffn_ln_b = req_ffn_ln_b
        ? static_cast<const float*>(get_req(ld, "ffn_ln_b", at::kFloat, vec_d))
        : static_cast<const float*>(get_opt(ld, "ffn_ln_b", at::kFloat, vec_d));
    r.w_12 = get_req(ld, "w_12", at::kBFloat16, mat_12);
    r.w_3 = get_req(ld, "w_3", at::kBFloat16, mat_3);
    r.b_qkv = static_cast<const float*>(get_opt(ld, "b_qkv", at::kFloat, vec_3d));
    r.b_o = static_cast<const float*>(get_opt(ld, "b_o", at::kFloat, vec_d));
    r.b_up = static_cast<const float*>(get_opt(ld, "b_up", at::kFloat, vec_ffin));
    r.b_down = static_cast<const float*>(get_opt(ld, "b_down", at::kFloat, vec_d));
    TORCH_CHECK(
        has_proj_bias || (!r.b_qkv && !r.b_o && !r.b_up && !r.b_down),
        "ESMC projection biases require AFM_ESMC_FLAG_PROJ_BIAS");
  }

  AfmEsmcPackSlabV2Args args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEsmcPackSlabV2Args));
  args.cfg = cfg;
  args.layers = raw_layers.data();
  args.layer_start = static_cast<uint32_t>(layer_start);
  args.layer_count = static_cast<uint32_t>(layer_count);
  args.out_slab = slab_dst.data_ptr();
  args.out_slab_bytes = static_cast<uint64_t>(slab_dst.numel());
  const int32_t rc = afm_esmc_pack_slab_v2(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_ESMC_OK, "afm_esmc_pack_slab_v2 failed with status ", rc);
#else
  (void)layer_start;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
#endif
}

void py_esmc_pack_slab(
    const py::list& layers_py,
    const at::Tensor& slab_dst,
    int64_t layer_start,
    int64_t n_layers,
    int64_t d_model,
    int64_t n_heads,
    int64_t ff_hidden,
    int64_t fp8_weight_mode,
    double residue_scaling_factor,
    double rope_base,
    double ln_eps,
    bool attn_ln_has_bias,
    bool ffn_ln_has_bias,
    int64_t arch_id,
    int64_t op_flags = 0,
    int64_t vram_budget_bytes = 0) {
  check_esmc_api_version();
  TORCH_CHECK(slab_dst.is_cuda(), "slab_dst must be a CUDA tensor");
  const int64_t dev_idx = slab_dst.get_device();
  check_cuda_u8_aligned(slab_dst, "slab_dst", dev_idx, /*check_align=*/true);
  const int64_t layer_count = static_cast<int64_t>(layers_py.size());
  TORCH_CHECK(layer_count >= 1, "layers must be non-empty");
  const AfmEsmcConfig cfg = make_esmc_config(
      n_layers, d_model, n_heads, ff_hidden, /*batch_size=*/1, /*seq_len=*/8,
      fp8_weight_mode, AFM_ESMC_SEQID_NONE, false, false,
      residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias,
      false, false, arch_id, /*has_dev=*/true, dev_idx, op_flags, vram_budget_bytes);
  const AfmEsmcSizes sz = query_esmc_sizes_checked(cfg);
  TORCH_CHECK(static_cast<uint64_t>(slab_dst.numel()) >= sz.slab_bytes,
              "slab_dst too small: need ", sz.slab_bytes, ", got ", slab_dst.numel());

  if ((static_cast<uint64_t>(op_flags) & (AFM_ESMC_FLAG_NO_QK_LN | AFM_ESMC_FLAG_PROJ_BIAS)) != 0ULL) {
    py_esmc_pack_slab_v2(
        layers_py, slab_dst, layer_start, n_layers, d_model, n_heads, ff_hidden,
        fp8_weight_mode, residue_scaling_factor, rope_base, ln_eps,
        attn_ln_has_bias, ffn_ln_has_bias, arch_id, op_flags, vram_budget_bytes);
    return;
  }

#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  std::vector<AfmEsmcLayerRaw> raw_layers(static_cast<size_t>(layer_count));
  std::vector<at::Tensor> keepalive;
  keepalive.reserve(static_cast<size_t>(layer_count) * 10);

  auto check_shape = [](const at::Tensor& t, const char* k, at::IntArrayRef expected) {
    TORCH_CHECK(
        t.dim() == static_cast<int64_t>(expected.size()) && t.sizes() == expected,
        "ESMC layer tensor '", k, "' shape mismatch: expected ", expected, ", got ", t.sizes());
  };
  auto get_req = [&](const py::dict& ld, const char* k, at::ScalarType dt, at::IntArrayRef expected) -> const void* {
    TORCH_CHECK(ld.contains(k), "ESMC layer dict missing required key '", k, "'");
    at::Tensor t = ld[k].cast<at::Tensor>();
    check_cuda_dtype(t, dt, k, dev_idx);
    check_shape(t, k, expected);
    keepalive.push_back(t);
    return t.data_ptr();
  };
  auto get_opt = [&](const py::dict& ld, const char* k, at::ScalarType dt, at::IntArrayRef expected) -> const void* {
    if (!ld.contains(k) || ld[k].is_none()) return nullptr;
    at::Tensor t = ld[k].cast<at::Tensor>();
    if (!t.defined() || t.numel() == 0) return nullptr;
    check_cuda_dtype(t, dt, k, dev_idx);
    check_shape(t, k, expected);
    keepalive.push_back(t);
    return t.data_ptr();
  };

  const bool is_gelu = (static_cast<uint64_t>(op_flags) & AFM_ESMC_FLAG_ACT_GELU) != 0ULL;
  const bool ln_bias_flag = (static_cast<uint64_t>(op_flags) & AFM_ESMC_FLAG_LN_BIAS) != 0ULL;
  const bool req_attn_ln_b = attn_ln_has_bias || ln_bias_flag;
  const bool req_ffn_ln_b = ffn_ln_has_bias || ln_bias_flag;
  const int64_t vec_d[1] = {d_model};
  const int64_t mat_qkv[2] = {3 * d_model, d_model};
  const int64_t mat_o[2] = {d_model, d_model};
  const int64_t mat_12[2] = {is_gelu ? ff_hidden : (2 * ff_hidden), d_model};
  const int64_t mat_3[2] = {d_model, ff_hidden};

  for (int64_t i = 0; i < layer_count; ++i) {
    const py::dict ld = layers_py[static_cast<size_t>(i)].cast<py::dict>();
    AfmEsmcLayerRaw& r = raw_layers[static_cast<size_t>(i)];
    r.attn_ln_w = static_cast<const float*>(get_req(ld, "attn_ln_w", at::kFloat, vec_d));
    r.attn_ln_b = req_attn_ln_b
        ? static_cast<const float*>(get_req(ld, "attn_ln_b", at::kFloat, vec_d))
        : static_cast<const float*>(get_opt(ld, "attn_ln_b", at::kFloat, vec_d));
    r.w_qkv = get_req(ld, "w_qkv", at::kBFloat16, mat_qkv);
    r.q_ln_w = static_cast<const float*>(get_req(ld, "q_ln_w", at::kFloat, vec_d));
    r.k_ln_w = static_cast<const float*>(get_req(ld, "k_ln_w", at::kFloat, vec_d));
    r.w_o = get_req(ld, "w_o", at::kBFloat16, mat_o);
    r.ffn_ln_w = static_cast<const float*>(get_req(ld, "ffn_ln_w", at::kFloat, vec_d));
    r.ffn_ln_b = req_ffn_ln_b
        ? static_cast<const float*>(get_req(ld, "ffn_ln_b", at::kFloat, vec_d))
        : static_cast<const float*>(get_opt(ld, "ffn_ln_b", at::kFloat, vec_d));
    r.w_12 = get_req(ld, "w_12", at::kBFloat16, mat_12);
    r.w_3 = get_req(ld, "w_3", at::kBFloat16, mat_3);
  }

  AfmEsmcPackSlabArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEsmcPackSlabArgs));
  args.cfg = cfg;
  args.layers = raw_layers.data();
  args.layer_start = static_cast<uint32_t>(layer_start);
  args.layer_count = static_cast<uint32_t>(layer_count);
  args.out_slab = slab_dst.data_ptr();
  args.out_slab_bytes = static_cast<uint64_t>(slab_dst.numel());
  const int32_t rc = afm_esmc_pack_slab(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_ESMC_OK, "afm_esmc_pack_slab failed with status ", rc);
#else
  (void)layer_start;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_esmc_fwd(
    const at::Tensor& x_in,
    const at::Tensor& sequence_id,
    const at::Tensor& weight_slab,
    const at::Tensor& cublas_ws,
    int64_t n_layers,
    int64_t n_heads,
    int64_t ff_hidden,
    int64_t fp8_weight_mode,
    int64_t seq_id_kind,
    bool collect_all_hidden,
    bool save_for_bwd,
    double residue_scaling_factor,
    double rope_base,
    double ln_eps,
    bool attn_ln_has_bias,
    bool ffn_ln_has_bias,
    bool x_out_is_fp32,
    int64_t op_flags = 0,
    int64_t vram_budget_bytes = 0,
    int64_t arch_id = 0,
    int64_t seqlen_offset = 0) {
  check_esmc_api_version();
  TORCH_CHECK(x_in.is_cuda() && x_in.dim() == 3, "x_in must be a 3D CUDA tensor [B, L, d_model]");
  const int64_t dev_idx = x_in.get_device();
  const bool x_in_f32 = (x_in.scalar_type() == at::kFloat);
  TORCH_CHECK(x_in_f32 || x_in.scalar_type() == at::kBFloat16,
              "x_in must be BF16 or FP32, got ", x_in.scalar_type());
  check_cuda_dtype(x_in, x_in.scalar_type(), "x_in", dev_idx);
  check_cuda_u8_aligned(weight_slab, "weight_slab", dev_idx, /*check_align=*/true);
  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);

  const int64_t bsz = x_in.size(0);
  const int64_t seq_len = x_in.size(1);
  const int64_t d_model = x_in.size(2);
  const AfmEsmcConfig cfg = make_esmc_config(
      n_layers, d_model, n_heads, ff_hidden, bsz, seq_len,
      fp8_weight_mode, seq_id_kind, collect_all_hidden, save_for_bwd,
      residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias,
      x_in_f32, x_out_is_fp32, arch_id, /*has_dev=*/true, dev_idx,
      op_flags, vram_budget_bytes, seqlen_offset);
  const AfmEsmcSizes sz = query_esmc_sizes_checked(cfg);
  TORCH_CHECK(static_cast<uint64_t>(weight_slab.numel()) >= sz.slab_bytes,
              "weight_slab too small: need ", sz.slab_bytes, ", got ", weight_slab.numel());
  TORCH_CHECK(static_cast<uint64_t>(cublas_ws.numel()) >= sz.cublas_ws_bytes,
              "cublas_ws too small: need ", sz.cublas_ws_bytes, ", got ", cublas_ws.numel());

#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  TORCH_CHECK(
      seq_id_kind >= AFM_ESMC_SEQID_NONE && seq_id_kind <= AFM_ESMC_SEQID_KEY_MASK_U8,
      "Invalid ESMC seq_id_kind: ", seq_id_kind);
  const void* seq_id_ptr = nullptr;
  if (seq_id_kind == AFM_ESMC_SEQID_I32) {
    check_cuda_dtype(sequence_id, at::kInt, "sequence_id", dev_idx);
    TORCH_CHECK(sequence_id.numel() == bsz * seq_len, "sequence_id shape mismatch");
    seq_id_ptr = sequence_id.data_ptr();
  } else if (seq_id_kind == AFM_ESMC_SEQID_I64) {
    check_cuda_dtype(sequence_id, at::kLong, "sequence_id", dev_idx);
    TORCH_CHECK(sequence_id.numel() == bsz * seq_len, "sequence_id shape mismatch");
    seq_id_ptr = sequence_id.data_ptr();
  } else if (seq_id_kind == AFM_ESMC_SEQID_KEY_MASK_U8) {
    check_cuda_dtype(sequence_id, at::kByte, "sequence_id", dev_idx);
    TORCH_CHECK(
        sequence_id.dim() == 2 && sequence_id.size(0) == bsz && sequence_id.size(1) == seq_len,
        "KEY_MASK_U8 sequence_id must have shape [B, L]");
    seq_id_ptr = sequence_id.data_ptr();
  }
  const at::TensorOptions u8_opts = x_in.options().dtype(at::kByte);
  const at::TensorOptions out_opts = x_in.options().dtype(x_out_is_fp32 ? at::kFloat : at::kBFloat16);
  at::Tensor x_out = at::empty({bsz, seq_len, d_model}, out_opts);
  at::Tensor all_hidden = collect_all_hidden
      ? at::empty({n_layers + 1, bsz, seq_len, d_model}, out_opts)
      : at::empty({0}, out_opts);
  const uint64_t tape_bytes = save_for_bwd ? sz.bwd_tape_bytes : 0ULL;
  at::Tensor tape = alloc_aligned_u8(u8_opts, tape_bytes);
  at::Tensor scratch = alloc_aligned_u8(u8_opts, sz.fwd_scratch_bytes);
  TORCH_CHECK(
      static_cast<uint64_t>(scratch.numel()) >= sz.fwd_scratch_bytes,
      "ESMC fwd_scratch allocation too small");

  AfmEsmcFwdArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEsmcFwdArgs));
  args.cfg = cfg;
  args.x_in = x_in.data_ptr();
  args.sequence_id = seq_id_ptr;
  args.x_out = x_out.data_ptr();
  args.all_hidden_out = collect_all_hidden ? all_hidden.data_ptr() : nullptr;
  args.slab = weight_slab.numel() > 0 ? weight_slab.data_ptr() : nullptr;
  args.slab_bytes = static_cast<uint64_t>(weight_slab.numel());
  args.tape_out = (save_for_bwd && tape.numel() > 0) ? tape.data_ptr() : nullptr;
  args.tape_bytes = tape_bytes;
  args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
  args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
  args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
  args.flags = 0u;
  const int32_t rc = afm_esmc_fwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_ESMC_OK, "afm_esmc_fwd failed with status ", rc);
  return {x_out, all_hidden, tape};
#else
  (void)sequence_id;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

at::Tensor py_esmc_bwd(
    const at::Tensor& dx_out,
    const at::Tensor& sequence_id,
    const at::Tensor& weight_slab,
    const at::Tensor& cublas_ws,
    const at::Tensor& tape,
    int64_t n_layers,
    int64_t n_heads,
    int64_t ff_hidden,
    int64_t fp8_weight_mode,
    int64_t seq_id_kind,
    double residue_scaling_factor,
    double rope_base,
    double ln_eps,
    bool attn_ln_has_bias,
    bool ffn_ln_has_bias,
    bool x_in_is_fp32,
    int64_t op_flags = 0,
    int64_t vram_budget_bytes = 0,
    int64_t arch_id = 0,
    int64_t seqlen_offset = 0) {
  check_esmc_api_version();
  TORCH_CHECK(dx_out.is_cuda() && dx_out.dim() == 3, "dx_out must be a 3D CUDA tensor [B, L, d_model]");
  const int64_t dev_idx = dx_out.get_device();
  const bool x_out_f32 = (dx_out.scalar_type() == at::kFloat);
  TORCH_CHECK(x_out_f32 || dx_out.scalar_type() == at::kBFloat16,
              "dx_out must be BF16 or FP32, got ", dx_out.scalar_type());
  check_cuda_dtype(dx_out, dx_out.scalar_type(), "dx_out", dev_idx);
  check_cuda_u8_aligned(weight_slab, "weight_slab", dev_idx, /*check_align=*/true);
  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);
  check_cuda_u8_aligned(tape, "tape", dev_idx, /*check_align=*/true);

  const int64_t bsz = dx_out.size(0);
  const int64_t seq_len = dx_out.size(1);
  const int64_t d_model = dx_out.size(2);
  const AfmEsmcConfig cfg = make_esmc_config(
      n_layers, d_model, n_heads, ff_hidden, bsz, seq_len,
      fp8_weight_mode, seq_id_kind, false, /*save_for_bwd=*/true,
      residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias,
      x_in_is_fp32, x_out_f32, arch_id, /*has_dev=*/true, dev_idx,
      op_flags, vram_budget_bytes, seqlen_offset);
  const AfmEsmcSizes sz = query_esmc_sizes_checked(cfg);
  TORCH_CHECK(static_cast<uint64_t>(tape.numel()) >= sz.bwd_tape_bytes,
              "ESMC tape too small: need ", sz.bwd_tape_bytes, ", got ", tape.numel());
  TORCH_CHECK(static_cast<uint64_t>(weight_slab.numel()) >= sz.slab_bytes,
              "weight_slab too small: need ", sz.slab_bytes, ", got ", weight_slab.numel());
  TORCH_CHECK(static_cast<uint64_t>(cublas_ws.numel()) >= sz.cublas_ws_bytes,
              "cublas_ws too small: need ", sz.cublas_ws_bytes, ", got ", cublas_ws.numel());

#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  TORCH_CHECK(
      seq_id_kind >= AFM_ESMC_SEQID_NONE && seq_id_kind <= AFM_ESMC_SEQID_KEY_MASK_U8,
      "Invalid ESMC seq_id_kind: ", seq_id_kind);
  const void* seq_id_ptr = nullptr;
  if (seq_id_kind == AFM_ESMC_SEQID_I32) {
    check_cuda_dtype(sequence_id, at::kInt, "sequence_id", dev_idx);
    TORCH_CHECK(sequence_id.numel() == bsz * seq_len, "sequence_id shape mismatch");
    seq_id_ptr = sequence_id.data_ptr();
  } else if (seq_id_kind == AFM_ESMC_SEQID_I64) {
    check_cuda_dtype(sequence_id, at::kLong, "sequence_id", dev_idx);
    TORCH_CHECK(sequence_id.numel() == bsz * seq_len, "sequence_id shape mismatch");
    seq_id_ptr = sequence_id.data_ptr();
  } else if (seq_id_kind == AFM_ESMC_SEQID_KEY_MASK_U8) {
    check_cuda_dtype(sequence_id, at::kByte, "sequence_id", dev_idx);
    TORCH_CHECK(
        sequence_id.dim() == 2 && sequence_id.size(0) == bsz && sequence_id.size(1) == seq_len,
        "KEY_MASK_U8 sequence_id must have shape [B, L]");
    seq_id_ptr = sequence_id.data_ptr();
  }
  const at::TensorOptions u8_opts = dx_out.options().dtype(at::kByte);
  const at::TensorOptions in_opts = dx_out.options().dtype(x_in_is_fp32 ? at::kFloat : at::kBFloat16);
  at::Tensor dx_in = at::empty({bsz, seq_len, d_model}, in_opts);
  at::Tensor scratch = alloc_aligned_u8(u8_opts, sz.bwd_scratch_bytes);
  TORCH_CHECK(
      static_cast<uint64_t>(scratch.numel()) >= sz.bwd_scratch_bytes,
      "ESMC bwd_scratch allocation too small");

  AfmEsmcBwdArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEsmcBwdArgs));
  args.cfg = cfg;
  args.dx_out = dx_out.data_ptr();
  args.sequence_id = seq_id_ptr;
  args.dx_in = dx_in.data_ptr();
  args.slab = weight_slab.numel() > 0 ? weight_slab.data_ptr() : nullptr;
  args.slab_bytes = static_cast<uint64_t>(weight_slab.numel());
  args.tape_in = tape.numel() > 0 ? tape.data_ptr() : nullptr;
  args.tape_bytes = static_cast<uint64_t>(tape.numel());
  args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
  args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
  args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
  args.flags = 0u;
  const int32_t rc = afm_esmc_bwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_ESMC_OK, "afm_esmc_bwd failed with status ", rc);
  return dx_in;
#else
  (void)sequence_id;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

// ---------------------------------------------------------------------------
// BoltzGen C-ABI v2.2 thin wrappers (zero raw CUDA calls)
// ---------------------------------------------------------------------------

inline bool is_present(const at::Tensor& t) {
  return t.defined() && t.numel() > 0;
}

#ifdef AFM_TORCH_HAS_CUDA
inline at::Tensor ensure_aligned16_bf16(const at::Tensor& t) {
  if (!is_present(t) || is_aligned_ptr(t.data_ptr(), 16)) {
    return t;
  }
  return t.clone();
}
#endif

inline uint8_t canonicalize_boltzgen_masks(
    const at::Tensor& seq_mask_in,
    const at::Tensor& pair_mask_in,
    int64_t bsz,
    int64_t seq_len,
    int64_t dev_idx,
    at::Tensor* seq_mask_out,
    at::Tensor* pair_mask_out) {
  const bool has_sm = is_present(seq_mask_in);
  const bool has_pm = is_present(pair_mask_in);
  bool sm_batched = false;
  bool pm_batched = false;
  if (has_sm) {
    check_cuda_dtype(seq_mask_in, at::kByte, "seq_mask_u8", dev_idx);
    if (seq_mask_in.dim() == 1) {
      TORCH_CHECK(
          seq_mask_in.size(0) == seq_len,
          "seq_mask_u8 length must equal L=", seq_len, ", got ", seq_mask_in.sizes());
    } else if (seq_mask_in.dim() == 2) {
      TORCH_CHECK(
          seq_mask_in.size(1) == seq_len &&
              (seq_mask_in.size(0) == 1 || seq_mask_in.size(0) == bsz),
          "seq_mask_u8 must have shape [L], [1, L], or [B, L] with B=",
          bsz, ", L=", seq_len, ", got ", seq_mask_in.sizes());
      sm_batched = (bsz > 1 && seq_mask_in.size(0) == bsz);
    } else {
      TORCH_CHECK(
          false,
          "seq_mask_u8 must have rank 1 or 2, got ", seq_mask_in.sizes());
    }
  }
  if (has_pm) {
    check_cuda_dtype(pair_mask_in, at::kByte, "pair_mask_2d", dev_idx);
    if (pair_mask_in.dim() == 2) {
      TORCH_CHECK(
          pair_mask_in.size(0) == seq_len && pair_mask_in.size(1) == seq_len,
          "pair_mask_2d must have shape [L, L] with L=", seq_len, ", got ", pair_mask_in.sizes());
    } else if (pair_mask_in.dim() == 3) {
      TORCH_CHECK(
          pair_mask_in.size(1) == seq_len && pair_mask_in.size(2) == seq_len &&
              (pair_mask_in.size(0) == 1 || pair_mask_in.size(0) == bsz),
          "pair_mask_2d must have shape [L, L], [1, L, L], or [B, L, L] with B=",
          bsz, ", L=", seq_len, ", got ", pair_mask_in.sizes());
      pm_batched = (bsz > 1 && pair_mask_in.size(0) == bsz);
    } else {
      TORCH_CHECK(
          false,
          "pair_mask_2d must have rank 2 or 3, got ", pair_mask_in.sizes());
    }
  }
  const bool batched = sm_batched || pm_batched;
  if (has_sm) {
    *seq_mask_out = (batched && !sm_batched)
                        ? seq_mask_in.reshape({1, seq_len}).expand({bsz, seq_len}).contiguous()
                        : seq_mask_in;
  } else {
    *seq_mask_out = at::Tensor{};
  }
  if (has_pm) {
    *pair_mask_out = (batched && !pm_batched)
                         ? pair_mask_in.reshape({1, seq_len, seq_len}).expand({bsz, seq_len, seq_len}).contiguous()
                         : pair_mask_in;
  } else {
    *pair_mask_out = at::Tensor{};
  }
  return batched ? 1u : 0u;
}

at::Tensor py_boltzgen_mini_trimul_fwd(
    const at::Tensor& z_in,
    const at::Tensor& ln_in_s,
    const at::Tensor& ln_in_b,
    const at::Tensor& w_p_in,
    const at::Tensor& w_g_in,
    const at::Tensor& ln_out_s,
    const at::Tensor& ln_out_b,
    const at::Tensor& w_p_out,
    const at::Tensor& w_g_out,
    const at::Tensor& seq_mask_u8,
    const at::Tensor& pair_mask_2d,
    const at::Tensor& cublas_ws,
    int64_t c_mid,
    bool add_residual,
    double eps_in,
    double eps_out) {
  check_api_version();
  TORCH_CHECK(z_in.is_cuda() && z_in.dim() == 4, "z_in must be 4D CUDA [B, L, L, C_z]");
  const int64_t dev_idx = z_in.get_device();
  check_cuda_bf16(z_in, "z_in", dev_idx);
  const int64_t bsz = z_in.size(0);
  const int64_t seq_len = z_in.size(1);
  const int64_t seq_len2 = z_in.size(2);
  const int64_t c_z = z_in.size(3);
  TORCH_CHECK(bsz >= 1 && bsz <= static_cast<int64_t>(AFM_PF_MAX_BATCH),
              "z_in batch size out of range: ", bsz);
  TORCH_CHECK(seq_len >= 1 && seq_len == seq_len2,
              "z_in must be square [B, L, L, C_z], got ", z_in.sizes());
  TORCH_CHECK(c_z >= 4 && (c_z & 1) == 0,
              "z_in channel width C_z must be even and >= 4, got ", c_z);
  TORCH_CHECK(c_mid >= 0, "c_mid must be >= 0, got ", c_mid);
  const int64_t eff_c_mid = (c_mid > 0) ? c_mid : (c_z / 2);
  TORCH_CHECK(eff_c_mid >= 2 && (eff_c_mid & 1) == 0,
              "effective C_mid must be even and >= 2, got ", eff_c_mid);
  TORCH_CHECK(std::isfinite(eps_in) && eps_in > 0.0, "eps_in must be finite and > 0");
  TORCH_CHECK(std::isfinite(eps_out) && eps_out > 0.0, "eps_out must be finite and > 0");
  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);

  const bool has_ln_in_s = is_present(ln_in_s);
  const bool has_ln_in_b = is_present(ln_in_b);
  const bool has_ln_out_s = is_present(ln_out_s);
  const bool has_ln_out_b = is_present(ln_out_b);
  const float* ln_in_s_ptr = has_ln_in_s ? checked_f32_1d(ln_in_s, c_z, "ln_in_s", dev_idx) : nullptr;
  const float* ln_in_b_ptr = has_ln_in_b ? checked_f32_1d(ln_in_b, c_z, "ln_in_b", dev_idx) : nullptr;
  const float* ln_out_s_ptr = has_ln_out_s ? checked_f32_1d(ln_out_s, eff_c_mid, "ln_out_s", dev_idx) : nullptr;
  const float* ln_out_b_ptr = has_ln_out_b ? checked_f32_1d(ln_out_b, eff_c_mid, "ln_out_b", dev_idx) : nullptr;
  const void* w_p_in_ptr = checked_bf16_2d(w_p_in, 2 * eff_c_mid, c_z, "w_p_in", dev_idx);
  const void* w_g_in_ptr = checked_bf16_2d(w_g_in, 2 * eff_c_mid, c_z, "w_g_in", dev_idx);
  const void* w_p_out_ptr = checked_bf16_2d(w_p_out, c_z, eff_c_mid, "w_p_out", dev_idx);
  const void* w_g_out_ptr = checked_bf16_2d(w_g_out, c_z, eff_c_mid, "w_g_out", dev_idx);
  at::Tensor sm_canon;
  at::Tensor pm_canon;
  const uint8_t batched_masks = canonicalize_boltzgen_masks(
      seq_mask_u8, pair_mask_2d, bsz, seq_len, dev_idx, &sm_canon, &pm_canon);
#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  AfmPfBoltzGenMiniTriMulConfig cfg{};
  cfg.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBoltzGenMiniTriMulConfig));
  cfg.arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  cfg.B = static_cast<uint32_t>(bsz);
  cfg.L = static_cast<uint32_t>(seq_len);
  cfg.C_z = static_cast<uint32_t>(c_z);
  cfg.C_mid = static_cast<uint32_t>(eff_c_mid);
  cfg.norm_kind = AFM_PF_NORM_LN;
  cfg.has_scale = (has_ln_in_s || has_ln_out_s) ? 1u : 0u;
  cfg.has_offset = (has_ln_in_b || has_ln_out_b) ? 1u : 0u;
  cfg.add_residual = add_residual ? 1u : 0u;
  cfg.batched_masks = batched_masks;
  cfg.eps_in = static_cast<float>(eps_in);
  cfg.eps_out = static_cast<float>(eps_out);
  cfg.eps_post = static_cast<float>(eps_out);
  AfmPfBoltzGenSizes sz{};
  sz.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBoltzGenSizes));
  const int32_t qrc = afm_pf_boltzgen_mini_trimul_query_sizes(&cfg, &sz);
  TORCH_CHECK(qrc == AFM_PF_OK && sz.status == AFM_PF_OK,
              "afm_pf_boltzgen_mini_trimul_query_sizes failed with status ", qrc);
  TORCH_CHECK(
      static_cast<uint64_t>(cublas_ws.numel()) >= sz.cublas_ws_bytes,
      "cublas_ws too small: need ", sz.cublas_ws_bytes, " bytes, got ", cublas_ws.numel());
  at::Tensor z_out = at::empty_like(z_in);
  at::Tensor scratch = alloc_aligned_u8(z_in.options().dtype(at::kByte), sz.scratch_bytes);
  TORCH_CHECK(
      static_cast<uint64_t>(scratch.numel()) >= sz.scratch_bytes,
      "boltzgen mini_trimul scratch allocation too small");
  AfmPfBoltzGenMiniTriMulArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBoltzGenMiniTriMulArgs));
  args.cfg = cfg;
  args.ln_in_s = ln_in_s_ptr;
  args.ln_in_b = ln_in_b_ptr;
  args.w_p_in = w_p_in_ptr;
  args.w_g_in = w_g_in_ptr;
  args.ln_out_s = ln_out_s_ptr;
  args.ln_out_b = ln_out_b_ptr;
  args.w_p_out = w_p_out_ptr;
  args.w_g_out = w_g_out_ptr;
  args.z_in = z_in.data_ptr();
  args.z_out = z_out.data_ptr();
  args.seq_mask_u8 = is_present(sm_canon) ? sm_canon.data_ptr<uint8_t>() : nullptr;
  args.pair_mask_2d = is_present(pm_canon) ? pm_canon.data_ptr<uint8_t>() : nullptr;
  args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
  args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
  args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
  const int32_t rc = afm_pf_boltzgen_mini_trimul_fwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_boltzgen_mini_trimul_fwd failed with status ", rc);
  return z_out;
#else
  (void)ln_in_s_ptr; (void)ln_in_b_ptr; (void)w_p_in_ptr; (void)w_g_in_ptr;
  (void)ln_out_s_ptr; (void)ln_out_b_ptr; (void)w_p_out_ptr; (void)w_g_out_ptr;
  (void)batched_masks; (void)add_residual;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<at::Tensor, at::Tensor> py_boltzgen_miniformer_fwd(
    const at::Tensor& s_in,
    const at::Tensor& z_in,
    const py::list& layers_py,
    const at::Tensor& seq_mask_u8,
    const at::Tensor& pair_mask_2d,
    const at::Tensor& cublas_ws,
    int64_t c_mid,
    int64_t h_s,
    int64_t d_s,
    int64_t h_z_trans,
    int64_t h_s_trans,
    bool has_single,
    bool has_s_to_z,
    bool has_s_post_norm,
    bool has_z_post_norm,
    bool is_swiglu,
    bool has_q_bias,
    bool has_go_bias,
    double eps) {
  check_api_version();
  TORCH_CHECK(z_in.is_cuda() && z_in.dim() == 4, "z_in must be 4D CUDA [B, L, L, C_z]");
  const int64_t dev_idx = z_in.get_device();
  check_cuda_bf16(z_in, "z_in", dev_idx);
  const int64_t bsz = z_in.size(0);
  const int64_t seq_len = z_in.size(1);
  const int64_t seq_len2 = z_in.size(2);
  const int64_t c_z = z_in.size(3);
  TORCH_CHECK(bsz >= 1 && bsz <= static_cast<int64_t>(AFM_PF_MAX_BATCH),
              "z_in batch size out of range: ", bsz);
  TORCH_CHECK(seq_len >= 1 && seq_len == seq_len2,
              "z_in must be square [B, L, L, C_z], got ", z_in.sizes());
  TORCH_CHECK(c_z >= 4 && (c_z & 1) == 0,
              "z_in channel width C_z must be even and >= 4, got ", c_z);
  TORCH_CHECK(c_mid >= 0, "c_mid must be >= 0, got ", c_mid);
  const int64_t eff_c_mid = (c_mid > 0) ? c_mid : (c_z / 2);
  TORCH_CHECK(eff_c_mid >= 2 && (eff_c_mid & 1) == 0,
              "effective C_mid must be even and >= 2, got ", eff_c_mid);
  TORCH_CHECK(h_z_trans >= 0, "h_z_trans must be >= 0, got ", h_z_trans);
  TORCH_CHECK(h_s_trans >= 0, "h_s_trans must be >= 0, got ", h_s_trans);
  TORCH_CHECK(std::isfinite(eps) && eps > 0.0, "eps must be finite and > 0");
  int64_t c_s = 0;
  if (has_single) {
    check_cuda_bf16(s_in, "s_in", dev_idx);
    TORCH_CHECK(
        s_in.dim() == 3 && s_in.size(0) == bsz && s_in.size(1) == seq_len && s_in.size(2) > 0,
        "s_in must have shape [B, L, C_s] with B=", bsz, ", L=", seq_len, ", got ", s_in.sizes());
    c_s = s_in.size(2);
    TORCH_CHECK(
        h_s > 0 && d_s > 0 && h_s * d_s == c_s,
        "h_s * d_s must equal C_s=", c_s, ", got h_s=", h_s, ", d_s=", d_s);
  }
  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);
  const int64_t n_blocks = static_cast<int64_t>(layers_py.size());
  TORCH_CHECK(
      n_blocks >= 1 && n_blocks <= static_cast<int64_t>(AFM_PF_MAX_BLOCKS),
      "layers count out of range [1, ", AFM_PF_MAX_BLOCKS, "]: ", n_blocks);
  at::Tensor sm_canon;
  at::Tensor pm_canon;
  const uint8_t batched_masks = canonicalize_boltzgen_masks(
      seq_mask_u8, pair_mask_2d, bsz, seq_len, dev_idx, &sm_canon, &pm_canon);

  std::vector<AfmPfBoltzGenMiniformerLayerRaw> raw(static_cast<size_t>(n_blocks));
  std::vector<at::Tensor> keep;
  keep.reserve(static_cast<size_t>(n_blocks) * 32);

  auto full_key = [](int64_t idx, const char* k) -> std::string {
    return "layers[" + std::to_string(idx) + "]." + k;
  };
  auto get_req_bf16 = [&](const py::dict& d, int64_t idx, const char* k, int64_t rows, int64_t cols) -> const void* {
    TORCH_CHECK(d.contains(k) && !d[k].is_none(), full_key(idx, k), " is required");
    at::Tensor t = d[k].cast<at::Tensor>();
    const void* ptr = checked_bf16_2d(t, rows, cols, full_key(idx, k), dev_idx);
    keep.push_back(t);
    return ptr;
  };
  auto get_opt_f32 = [&](const py::dict& d, int64_t idx, const char* k, int64_t n) -> const float* {
    if (!d.contains(k) || d[k].is_none()) return nullptr;
    at::Tensor t = d[k].cast<at::Tensor>();
    if (!is_present(t)) return nullptr;
    const float* ptr = checked_f32_1d(t, n, full_key(idx, k), dev_idx);
    keep.push_back(t);
    return ptr;
  };
  auto get_req_f32 = [&](const py::dict& d, int64_t idx, const char* k, int64_t n) -> const float* {
    TORCH_CHECK(d.contains(k) && !d[k].is_none(), full_key(idx, k), " is required");
    at::Tensor t = d[k].cast<at::Tensor>();
    const float* ptr = checked_f32_1d(t, n, full_key(idx, k), dev_idx);
    keep.push_back(t);
    return ptr;
  };

  int64_t eff_h_z_trans = h_z_trans;
  int64_t eff_h_s_trans = has_single ? h_s_trans : 0;
  bool any_scale = false;
  bool any_offset = false;

  for (int64_t i = 0; i < n_blocks; ++i) {
    const py::dict ld = layers_py[static_cast<size_t>(i)].cast<py::dict>();
    // Infer and validate transition hidden widths from output projections (w_out: [C, H]).
    TORCH_CHECK(ld.contains("tz_w_out") && !ld["tz_w_out"].is_none(),
                full_key(i, "tz_w_out"), " is required");
    at::Tensor tz_w_out_t = ld["tz_w_out"].cast<at::Tensor>();
    check_cuda_bf16(tz_w_out_t, full_key(i, "tz_w_out").c_str(), dev_idx);
    TORCH_CHECK(
        tz_w_out_t.dim() == 2 && tz_w_out_t.size(0) == c_z && tz_w_out_t.size(1) > 0,
        full_key(i, "tz_w_out"), " must have shape [", c_z, ", H_z] with H_z > 0, got ",
        tz_w_out_t.sizes());
    const int64_t layer_hz = tz_w_out_t.size(1);
    if (eff_h_z_trans == 0) {
      eff_h_z_trans = layer_hz;
    } else {
      TORCH_CHECK(
          layer_hz == eff_h_z_trans,
          full_key(i, "tz_w_out"), " hidden width mismatch: expected ", eff_h_z_trans,
          ", got ", layer_hz);
    }

    int64_t layer_hs = 0;
    at::Tensor ts_w_out_t;
    if (has_single) {
      TORCH_CHECK(ld.contains("ts_w_out") && !ld["ts_w_out"].is_none(),
                  full_key(i, "ts_w_out"), " is required");
      ts_w_out_t = ld["ts_w_out"].cast<at::Tensor>();
      check_cuda_bf16(ts_w_out_t, full_key(i, "ts_w_out").c_str(), dev_idx);
      TORCH_CHECK(
          ts_w_out_t.dim() == 2 && ts_w_out_t.size(0) == c_s && ts_w_out_t.size(1) > 0,
          full_key(i, "ts_w_out"), " must have shape [", c_s, ", H_s] with H_s > 0, got ",
          ts_w_out_t.sizes());
      layer_hs = ts_w_out_t.size(1);
      if (eff_h_s_trans == 0) {
        eff_h_s_trans = layer_hs;
      } else {
        TORCH_CHECK(
            layer_hs == eff_h_s_trans,
            full_key(i, "ts_w_out"), " hidden width mismatch: expected ", eff_h_s_trans,
            ", got ", layer_hs);
      }
    }

    AfmPfBoltzGenMiniformerLayerRaw& r = raw[static_cast<size_t>(i)];
    r.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBoltzGenMiniformerLayerRaw));
    if (has_single && has_s_to_z) {
      r.s2z_w1 = get_req_bf16(ld, i, "s2z_w1", c_z, c_s);
      r.s2z_w2 = get_req_bf16(ld, i, "s2z_w2", c_z, c_s);
    }
    r.tm_ln_in_s = get_opt_f32(ld, i, "tm_ln_in_s", c_z);
    r.tm_ln_in_b = get_opt_f32(ld, i, "tm_ln_in_b", c_z);
    r.tm_w_p_in = get_req_bf16(ld, i, "tm_w_p_in", 2 * eff_c_mid, c_z);
    r.tm_w_g_in = get_req_bf16(ld, i, "tm_w_g_in", 2 * eff_c_mid, c_z);
    r.tm_ln_out_s = get_opt_f32(ld, i, "tm_ln_out_s", eff_c_mid);
    r.tm_ln_out_b = get_opt_f32(ld, i, "tm_ln_out_b", eff_c_mid);
    r.tm_w_p_out = get_req_bf16(ld, i, "tm_w_p_out", c_z, eff_c_mid);
    r.tm_w_g_out = get_req_bf16(ld, i, "tm_w_g_out", c_z, eff_c_mid);

    r.tz_ln_s = get_opt_f32(ld, i, "tz_ln_s", c_z);
    r.tz_ln_b = get_opt_f32(ld, i, "tz_ln_b", c_z);
    r.tz_w_ab = get_req_bf16(ld, i, "tz_w_ab", is_swiglu ? (2 * eff_h_z_trans) : eff_h_z_trans, c_z);
    r.tz_w_out = tz_w_out_t.data_ptr();
    keep.push_back(tz_w_out_t);
    r.tz_b1 = get_opt_f32(ld, i, "tz_b1", eff_h_z_trans);
    r.tz_b2 = get_opt_f32(ld, i, "tz_b2", c_z);

    any_scale = any_scale || (r.tm_ln_in_s != nullptr) || (r.tm_ln_out_s != nullptr) || (r.tz_ln_s != nullptr);
    any_offset = any_offset || (r.tm_ln_in_b != nullptr) || (r.tm_ln_out_b != nullptr) || (r.tz_ln_b != nullptr);

    if (has_single) {
      r.apb_ln_s_s = get_opt_f32(ld, i, "apb_ln_s_s", c_s);
      r.apb_ln_s_b = get_opt_f32(ld, i, "apb_ln_s_b", c_s);
      r.apb_ln_z_s = get_opt_f32(ld, i, "apb_ln_z_s", c_z);
      r.apb_ln_z_b = get_opt_f32(ld, i, "apb_ln_z_b", c_z);
      r.apb_z_proj_w = get_req_bf16(ld, i, "apb_z_proj_w", h_s, c_z);
      r.apb_w_qkvg = get_req_bf16(ld, i, "apb_w_qkvg", 4 * c_s, c_s);
      r.apb_q_b = has_q_bias ? get_req_f32(ld, i, "apb_q_b", c_s) : get_opt_f32(ld, i, "apb_q_b", c_s);
      r.apb_g_b = get_opt_f32(ld, i, "apb_g_b", c_s);
      r.apb_o_w = get_req_bf16(ld, i, "apb_o_w", c_s, c_s);
      r.apb_o_b = get_opt_f32(ld, i, "apb_o_b", c_s);
      r.ts_ln_s = get_opt_f32(ld, i, "ts_ln_s", c_s);
      r.ts_ln_b = get_opt_f32(ld, i, "ts_ln_b", c_s);
      r.ts_w_ab = get_req_bf16(ld, i, "ts_w_ab", is_swiglu ? (2 * eff_h_s_trans) : eff_h_s_trans, c_s);
      r.ts_w_out = ts_w_out_t.data_ptr();
      keep.push_back(ts_w_out_t);
      r.ts_b1 = get_opt_f32(ld, i, "ts_b1", eff_h_s_trans);
      r.ts_b2 = get_opt_f32(ld, i, "ts_b2", c_s);
      if (has_s_post_norm) {
        r.s_post_ln_s = get_req_f32(ld, i, "s_post_ln_s", c_s);
        r.s_post_ln_b = get_opt_f32(ld, i, "s_post_ln_b", c_s);
      }
      any_scale = any_scale || (r.apb_ln_s_s != nullptr) || (r.apb_ln_z_s != nullptr) || (r.ts_ln_s != nullptr);
      any_offset = any_offset || (r.apb_ln_s_b != nullptr) || (r.apb_ln_z_b != nullptr) || (r.ts_ln_b != nullptr);
    } else if (has_z_post_norm) {
      r.z_post_ln_s = get_req_f32(ld, i, "z_post_ln_s", c_z);
      r.z_post_ln_b = get_opt_f32(ld, i, "z_post_ln_b", c_z);
    }
  }
  TORCH_CHECK(eff_h_z_trans > 0, "Miniformer H_z_trans could not be resolved to a positive width");
  TORCH_CHECK(
      !has_single || eff_h_s_trans > 0,
      "Miniformer H_s_trans could not be resolved to a positive width");

#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  AfmPfBoltzGenMiniformerConfig cfg{};
  cfg.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBoltzGenMiniformerConfig));
  cfg.arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  cfg.num_blocks = static_cast<uint32_t>(n_blocks);
  cfg.B = static_cast<uint32_t>(bsz);
  cfg.L = static_cast<uint32_t>(seq_len);
  cfg.C_z = static_cast<uint32_t>(c_z);
  cfg.C_mid = static_cast<uint32_t>(eff_c_mid);
  cfg.C_s = has_single ? static_cast<uint32_t>(c_s) : 0u;
  cfg.H_s = has_single ? static_cast<uint32_t>(h_s) : 0u;
  cfg.D_s = has_single ? static_cast<uint32_t>(d_s) : 0u;
  cfg.H_z_trans = static_cast<uint32_t>(eff_h_z_trans);
  cfg.H_s_trans = has_single ? static_cast<uint32_t>(eff_h_s_trans) : 0u;
  cfg.has_single = has_single ? 1u : 0u;
  cfg.has_s_to_z = has_s_to_z ? 1u : 0u;
  cfg.has_s_post_norm = has_s_post_norm ? 1u : 0u;
  cfg.has_z_post_norm = has_z_post_norm ? 1u : 0u;
  cfg.batched_masks = batched_masks;
  cfg.norm_kind = AFM_PF_NORM_LN;
  cfg.has_scale = any_scale ? 1u : 0u;
  cfg.has_offset = any_offset ? 1u : 0u;
  cfg.is_swiglu = is_swiglu ? 1u : 0u;
  cfg.has_q_bias = has_q_bias ? 1u : 0u;
  cfg.has_go_bias = has_go_bias ? 1u : 0u;
  cfg.eps = static_cast<float>(eps);
  AfmPfBoltzGenSizes sz{};
  sz.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBoltzGenSizes));
  const int32_t qrc = afm_pf_boltzgen_miniformer_query_sizes(&cfg, &sz);
  TORCH_CHECK(qrc == AFM_PF_OK && sz.status == AFM_PF_OK,
              "afm_pf_boltzgen_miniformer_query_sizes failed with status ", qrc);
  TORCH_CHECK(
      static_cast<uint64_t>(cublas_ws.numel()) >= sz.cublas_ws_bytes,
      "cublas_ws too small: need ", sz.cublas_ws_bytes, " bytes, got ", cublas_ws.numel());
  at::Tensor z_out = at::empty_like(z_in);
  at::Tensor s_out = has_single ? at::empty_like(s_in) : at::empty({0}, z_in.options());
  at::Tensor scratch = alloc_aligned_u8(z_in.options().dtype(at::kByte), sz.scratch_bytes);
  TORCH_CHECK(
      static_cast<uint64_t>(scratch.numel()) >= sz.scratch_bytes,
      "boltzgen miniformer scratch allocation too small");
  AfmPfBoltzGenMiniformerArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBoltzGenMiniformerArgs));
  args.cfg = cfg;
  args.layers = raw.data();
  args.s_in = has_single ? s_in.data_ptr() : nullptr;
  args.z_in = z_in.data_ptr();
  args.s_out = has_single ? s_out.data_ptr() : nullptr;
  args.z_out = z_out.data_ptr();
  args.seq_mask_u8 = is_present(sm_canon) ? sm_canon.data_ptr<uint8_t>() : nullptr;
  args.pair_mask_2d = is_present(pm_canon) ? pm_canon.data_ptr<uint8_t>() : nullptr;
  args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
  args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
  args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
  const int32_t rc = afm_pf_boltzgen_miniformer_fwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_boltzgen_miniformer_fwd failed with status ", rc);
  return {s_out, z_out};
#else
  (void)batched_masks; (void)has_s_to_z; (void)has_s_post_norm; (void)has_z_post_norm;
  (void)has_go_bias; (void)any_scale; (void)any_offset;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

at::Tensor py_boltzgen_cond_trans_fwd(
    const at::Tensor& a_in,
    const at::Tensor& s_cond,
    const at::Tensor& adaln_s_ln_s,
    const at::Tensor& adaln_scale_w,
    const at::Tensor& adaln_scale_b,
    const at::Tensor& adaln_bias_w,
    const at::Tensor& w_swish,
    const at::Tensor& w_ab,
    const at::Tensor& w_ba,
    const at::Tensor& og_w,
    const at::Tensor& og_b,
    const at::Tensor& res_in,
    const at::Tensor& post_ln_s,
    const at::Tensor& post_ln_b,
    const at::Tensor& cublas_ws,
    double eps_a,
    double eps_s,
    double eps_post) {
  check_api_version();
  TORCH_CHECK(a_in.is_cuda() && a_in.dim() >= 2, "a_in must be >=2D CUDA [..., C_a]");
  const int64_t dev_idx = a_in.get_device();
  check_cuda_bf16(a_in, "a_in", dev_idx);
  TORCH_CHECK(s_cond.dim() >= 2, "s_cond must be >=2D CUDA [..., C_cond]");
  check_cuda_bf16(s_cond, "s_cond", dev_idx);
  const int64_t c_a = a_in.size(-1);
  const int64_t c_cond = s_cond.size(-1);
  TORCH_CHECK(c_a > 0, "a_in channel width C_a must be > 0");
  TORCH_CHECK(c_cond > 0, "s_cond channel width C_cond must be > 0");
  TORCH_CHECK(
      s_cond.dim() == a_in.dim() &&
          s_cond.sizes().slice(0, s_cond.dim() - 1) == a_in.sizes().slice(0, a_in.dim() - 1),
      "s_cond token shape must match a_in token shape ",
      a_in.sizes().slice(0, a_in.dim() - 1),
      ", got ",
      s_cond.sizes().slice(0, s_cond.dim() - 1));
  const int64_t n_tok = a_in.numel() / c_a;
  TORCH_CHECK(n_tok > 0, "a_in must contain at least 1 token");
  TORCH_CHECK(std::isfinite(eps_a) && eps_a > 0.0, "eps_a must be finite and > 0");
  TORCH_CHECK(std::isfinite(eps_s) && eps_s > 0.0, "eps_s must be finite and > 0");
  TORCH_CHECK(std::isfinite(eps_post) && eps_post > 0.0, "eps_post must be finite and > 0");
  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);

  TORCH_CHECK(w_ab.dim() == 2 && w_ab.size(0) > 0, "w_ab must be 2D [H, C_a] with H > 0");
  const int64_t h_dim = w_ab.size(0);
  (void)checked_bf16_2d(w_ab, h_dim, c_a, "w_ab", dev_idx);
  const float* adaln_s_ln_s_ptr = checked_f32_1d(adaln_s_ln_s, c_cond, "adaln_s_ln_s", dev_idx);
  (void)checked_bf16_2d(adaln_scale_w, c_a, c_cond, "adaln_scale_w", dev_idx);
  const float* adaln_scale_b_ptr = checked_f32_1d(adaln_scale_b, c_a, "adaln_scale_b", dev_idx);
  (void)checked_bf16_2d(adaln_bias_w, c_a, c_cond, "adaln_bias_w", dev_idx);
  (void)checked_bf16_2d(w_swish, 2 * h_dim, c_a, "w_swish", dev_idx);
  (void)checked_bf16_2d(w_ba, c_a, h_dim, "w_ba", dev_idx);
  (void)checked_bf16_2d(og_w, c_a, c_cond, "og_w", dev_idx);
  const float* og_b_ptr = checked_f32_1d(og_b, c_a, "og_b", dev_idx);
  const bool has_res_in = is_present(res_in);
  if (has_res_in) {
    check_cuda_bf16(res_in, "res_in", dev_idx);
    TORCH_CHECK(
        res_in.sizes() == a_in.sizes(),
        "res_in shape must match a_in shape ", a_in.sizes(), ", got ", res_in.sizes());
  }
  const bool has_post_ln = is_present(post_ln_s);
  const bool has_post_ln_b = is_present(post_ln_b);
  TORCH_CHECK(!has_post_ln_b || has_post_ln, "post_ln_b requires post_ln_s");
  const float* post_ln_s_ptr = has_post_ln ? checked_f32_1d(post_ln_s, c_a, "post_ln_s", dev_idx) : nullptr;
  const float* post_ln_b_ptr = has_post_ln_b ? checked_f32_1d(post_ln_b, c_a, "post_ln_b", dev_idx) : nullptr;
#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  AfmPfBoltzGenCondTransConfig cfg{};
  cfg.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBoltzGenCondTransConfig));
  cfg.arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  cfg.num_tokens = static_cast<uint64_t>(n_tok);
  cfg.C_a = static_cast<uint32_t>(c_a);
  cfg.C_cond = static_cast<uint32_t>(c_cond);
  cfg.H = static_cast<uint32_t>(h_dim);
  cfg.has_post_ln = has_post_ln ? 1u : 0u;
  cfg.eps_a = static_cast<float>(eps_a);
  cfg.eps_s = static_cast<float>(eps_s);
  cfg.eps_post = static_cast<float>(eps_post);
  AfmPfBoltzGenSizes sz{};
  sz.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBoltzGenSizes));
  const int32_t qrc = afm_pf_boltzgen_cond_trans_query_sizes(&cfg, &sz);
  TORCH_CHECK(qrc == AFM_PF_OK && sz.status == AFM_PF_OK,
              "afm_pf_boltzgen_cond_trans_query_sizes failed with status ", qrc);
  TORCH_CHECK(
      static_cast<uint64_t>(cublas_ws.numel()) >= sz.cublas_ws_bytes,
      "cublas_ws too small: need ", sz.cublas_ws_bytes, " bytes, got ", cublas_ws.numel());

  at::Tensor a_out = at::empty_like(a_in);
  at::Tensor a_in_t = a_in;
  at::Tensor s_cond_t = s_cond;
  at::Tensor res_in_t = res_in;
  at::Tensor adaln_scale_w_t = adaln_scale_w;
  at::Tensor adaln_bias_w_t = adaln_bias_w;
  at::Tensor w_swish_t = w_swish;
  at::Tensor w_ab_t = w_ab;
  at::Tensor w_ba_t = w_ba;
  at::Tensor og_w_t = og_w;

  uint64_t scratch_bytes_need = sz.scratch_bytes;
  if (scratch_bytes_need == 0ULL) {
    a_in_t = ensure_aligned16_bf16(a_in_t);
    s_cond_t = ensure_aligned16_bf16(s_cond_t);
    res_in_t = ensure_aligned16_bf16(res_in_t);
    adaln_scale_w_t = ensure_aligned16_bf16(adaln_scale_w_t);
    adaln_bias_w_t = ensure_aligned16_bf16(adaln_bias_w_t);
    w_swish_t = ensure_aligned16_bf16(w_swish_t);
    w_ab_t = ensure_aligned16_bf16(w_ab_t);
    w_ba_t = ensure_aligned16_bf16(w_ba_t);
    og_w_t = ensure_aligned16_bf16(og_w_t);
    const bool all_aligned16 =
        is_aligned_ptr(a_in_t.data_ptr(), 16) &&
        is_aligned_ptr(s_cond_t.data_ptr(), 16) &&
        (!has_res_in || is_aligned_ptr(res_in_t.data_ptr(), 16)) &&
        is_aligned_ptr(a_out.data_ptr(), 16) &&
        is_aligned_ptr(adaln_scale_w_t.data_ptr(), 16) &&
        is_aligned_ptr(adaln_bias_w_t.data_ptr(), 16) &&
        is_aligned_ptr(w_swish_t.data_ptr(), 16) &&
        is_aligned_ptr(w_ab_t.data_ptr(), 16) &&
        is_aligned_ptr(w_ba_t.data_ptr(), 16) &&
        is_aligned_ptr(og_w_t.data_ptr(), 16);
    if (!all_aligned16) {
      constexpr uint64_t kChunk = 16384ULL;
      const uint64_t t_max = static_cast<uint64_t>(n_tok) < kChunk ? static_cast<uint64_t>(n_tok) : kChunk;
      auto align256 = [](uint64_t n) -> uint64_t { return (n + 255ULL) & ~255ULL; };
      const uint64_t ca_b = align256(t_max * static_cast<uint64_t>(c_a) * 2ULL);
      const uint64_t cc_b = align256(t_max * static_cast<uint64_t>(c_cond) * 2ULL);
      const uint64_t h_b = align256(t_max * static_cast<uint64_t>(h_dim) * 2ULL);
      scratch_bytes_need = 3ULL * ca_b + cc_b + 4ULL * h_b;
    }
  }
  at::Tensor scratch = alloc_aligned_u8(a_in.options().dtype(at::kByte), scratch_bytes_need);
  TORCH_CHECK(
      static_cast<uint64_t>(scratch.numel()) >= scratch_bytes_need,
      "boltzgen cond_trans scratch allocation too small");
  AfmPfBoltzGenCondTransArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBoltzGenCondTransArgs));
  args.cfg = cfg;
  args.adaln_s_ln_s = adaln_s_ln_s_ptr;
  args.adaln_scale_w = adaln_scale_w_t.data_ptr();
  args.adaln_scale_b = adaln_scale_b_ptr;
  args.adaln_bias_w = adaln_bias_w_t.data_ptr();
  args.w_swish = w_swish_t.data_ptr();
  args.w_ab = w_ab_t.data_ptr();
  args.w_ba = w_ba_t.data_ptr();
  args.og_w = og_w_t.data_ptr();
  args.og_b = og_b_ptr;
  args.post_ln_s = post_ln_s_ptr;
  args.post_ln_b = post_ln_b_ptr;
  args.a_in = a_in_t.data_ptr();
  args.s_cond = s_cond_t.data_ptr();
  args.res_in = has_res_in ? res_in_t.data_ptr() : nullptr;
  args.a_out = a_out.data_ptr();
  args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
  args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
  args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
  const int32_t rc = afm_pf_boltzgen_cond_trans_fwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_boltzgen_cond_trans_fwd failed with status ", rc);
  return a_out;
#else
  (void)adaln_s_ln_s_ptr; (void)adaln_scale_b_ptr;
  (void)og_b_ptr; (void)post_ln_s_ptr; (void)post_ln_b_ptr;
  (void)has_res_in;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_atom_window_attn_fwd(
    const at::Tensor& a_in,
    const at::Tensor& w_qkvg,
    const at::Tensor& o_w,
    const at::Tensor& q_b,
    const at::Tensor& g_b,
    const at::Tensor& o_b,
    const at::Tensor& z_atom_in,
    const at::Tensor& atom_pair_bias_in,
    const at::Tensor& ln_z_s,
    const at::Tensor& ln_z_b,
    const at::Tensor& z_proj_w,
    const at::Tensor& z_proj_b,
    const at::Tensor& q_window_start,
    const at::Tensor& k_window_start,
    const at::Tensor& atom_mask_u8,
    const at::Tensor& cublas_ws,
    int64_t h_heads,
    int64_t d_head,
    int64_t w_windows,
    int64_t norm_z_kind,
    bool norm_z_scale,
    bool norm_z_offset,
    bool clamp_k_window,
    bool has_gate,
    int64_t share_4win,
    double eps_z,
    double scale_override,
    double mask_bias,
    int64_t op_flags,
    bool save_bias,
    bool save_lse) {
  check_api_version();
  TORCH_CHECK(a_in.is_cuda(), "a_in must be a CUDA tensor");
  const int64_t dev_idx = a_in.get_device();
  check_cuda_bf16(a_in, "a_in", dev_idx);
  TORCH_CHECK(
      a_in.dim() == 3,
      "a_in must have shape [B, N_atoms, C_atom], got ",
      a_in.sizes());
  const int64_t bsz = a_in.size(0);
  const int64_t n_atoms = a_in.size(1);
  const int64_t c_atom = a_in.size(2);
  TORCH_CHECK(
      norm_z_kind == static_cast<int64_t>(AFM_PF_NORM_LN) ||
          norm_z_kind == static_cast<int64_t>(AFM_PF_NORM_RMS) ||
          norm_z_kind == static_cast<int64_t>(AFM_PF_NORM_IDENTITY),
      "norm_z_kind must be 0 (LN), 1 (RMS), or 2 (IDENTITY), got ",
      norm_z_kind);
  TORCH_CHECK(
      share_4win == 0 || share_4win == 1 || share_4win == 2,
      "share_4win must be 0 (auto), 1 (force 4-win), or 2 (single-win), got ",
      share_4win);
  TORCH_CHECK(
      op_flags >= 0 && (static_cast<uint64_t>(op_flags) & ~AFM_PF_OP_VALID_MASK) == 0ULL,
      "op_flags contains invalid bits: ",
      op_flags);
  TORCH_CHECK(std::isfinite(eps_z) && eps_z > 0.0, "eps_z must be finite and > 0");
  TORCH_CHECK(std::isfinite(scale_override) && scale_override >= 0.0, "scale_override must be finite and >= 0");
  TORCH_CHECK(std::isfinite(mask_bias), "mask_bias must be finite");

  const bool has_bias = is_present(atom_pair_bias_in);
  const bool has_z = is_present(z_atom_in);
  TORCH_CHECK(has_bias || has_z, "atom_window_attn_fwd requires either atom_pair_bias_in or z_atom_in");
  const bool has_q_starts = is_present(q_window_start);
  const int64_t c_atompair_chk = (!has_bias && z_atom_in.dim() == 4) ? z_atom_in.size(3) : 0;
  const uint64_t flags_u64 = static_cast<uint64_t>(op_flags);
  const bool use_e4m3 = (flags_u64 & AFM_PF_OP_COMP_HBM_STORAGE) != 0ULL;
  int64_t eff_w = 0;
  int64_t hd = 0;
  uint64_t scratch_bytes = 0ULL;
  const char* bounds_err = validate_atom_window_bounds(
      bsz,
      n_atoms,
      c_atom,
      h_heads,
      d_head,
      w_windows,
      has_q_starts,
      has_bias,
      c_atompair_chk,
      use_e4m3,
      &eff_w,
      &hd,
      &scratch_bytes);
  TORCH_CHECK(bounds_err == nullptr, bounds_err ? bounds_err : "");

  const void* w_qkvg_ptr = checked_bf16_2d(w_qkvg, 4 * hd, c_atom, "w_qkvg", dev_idx);
  const void* o_w_ptr = checked_bf16_2d(o_w, c_atom, hd, "o_w", dev_idx);
  const float* q_b_ptr = is_present(q_b) ? checked_f32_1d(q_b, hd, "q_b", dev_idx) : nullptr;
  const float* g_b_ptr = is_present(g_b) ? checked_f32_1d(g_b, hd, "g_b", dev_idx) : nullptr;
  const float* o_b_ptr = is_present(o_b) ? checked_f32_1d(o_b, c_atom, "o_b", dev_idx) : nullptr;

  const void* bias_ptr = nullptr;
  const void* z_atom_ptr = nullptr;
  const float* ln_z_s_ptr = nullptr;
  const float* ln_z_b_ptr = nullptr;
  const void* z_proj_w_ptr = nullptr;
  const float* z_proj_b_ptr = nullptr;
  int64_t c_atompair = 0;

  if (has_bias) {
    check_cuda_bf16(atom_pair_bias_in, "atom_pair_bias_in", dev_idx);
    TORCH_CHECK(
        atom_pair_bias_in.dim() == 4 &&
            atom_pair_bias_in.size(0) == eff_w &&
            atom_pair_bias_in.size(1) == h_heads &&
            atom_pair_bias_in.size(2) == 32 &&
            atom_pair_bias_in.size(3) == 128,
        "atom_pair_bias_in must have shape [",
        eff_w,
        ", ",
        h_heads,
        ", 32, 128], got ",
        atom_pair_bias_in.sizes());
    bias_ptr = atom_pair_bias_in.data_ptr();
  } else {
    check_cuda_bf16(z_atom_in, "z_atom_in", dev_idx);
    TORCH_CHECK(
        z_atom_in.dim() == 4 &&
            z_atom_in.size(0) == eff_w &&
            z_atom_in.size(1) == 32 &&
            z_atom_in.size(2) == 128 &&
            z_atom_in.size(3) > 0,
        "z_atom_in must have shape [",
        eff_w,
        ", 32, 128, C_atompair] with C_atompair > 0, got ",
        z_atom_in.sizes());
    c_atompair = z_atom_in.size(3);
    z_atom_ptr = z_atom_in.data_ptr();
    z_proj_w_ptr = checked_bf16_2d(z_proj_w, h_heads, c_atompair, "z_proj_w", dev_idx);
    ln_z_s_ptr = is_present(ln_z_s) ? checked_f32_1d(ln_z_s, c_atompair, "ln_z_s", dev_idx) : nullptr;
    ln_z_b_ptr = is_present(ln_z_b) ? checked_f32_1d(ln_z_b, c_atompair, "ln_z_b", dev_idx) : nullptr;
    z_proj_b_ptr = is_present(z_proj_b) ? checked_f32_1d(z_proj_b, h_heads, "z_proj_b", dev_idx) : nullptr;
  }

  const int32_t* k_ws_ptr = nullptr;
  if (is_present(k_window_start)) {
    check_cuda_dtype(k_window_start, at::kInt, "k_window_start", dev_idx);
    check_shape_1d(k_window_start, eff_w, "k_window_start");
    k_ws_ptr = k_window_start.data_ptr<int32_t>();
  }
  const uint8_t* mask_ptr = nullptr;
  if (is_present(atom_mask_u8)) {
    check_cuda_dtype(atom_mask_u8, at::kByte, "atom_mask_u8", dev_idx);
    check_shape_1d(atom_mask_u8, n_atoms, "atom_mask_u8");
    mask_ptr = atom_mask_u8.data_ptr<uint8_t>();
  }

  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);
  TORCH_CHECK(
      static_cast<uint64_t>(cublas_ws.numel()) >= static_cast<uint64_t>(AFM_PF_CUBLAS_WS_BYTES),
      "cublas_ws too small: need ",
      static_cast<uint64_t>(AFM_PF_CUBLAS_WS_BYTES),
      " bytes, got ",
      cublas_ws.numel());

#ifdef AFM_TORCH_HAS_CUDA
  const AfmPfAtomWindowAttnFwdFn fwd_fn = resolve_atom_window_attn_fwd();
  TORCH_CHECK(
      fwd_fn != nullptr,
      "afm_pf_atom_window_attn_fwd symbol not found in libariax_formers_core");

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const at::TensorOptions opts = a_in.options();
  at::Tensor a_out = at::empty({bsz, n_atoms, c_atom}, opts);
  at::Tensor saved_bias = save_bias
                              ? at::empty({eff_w, h_heads, 32, 128}, opts)
                              : at::empty({0}, opts);
  at::Tensor saved_lse = save_lse
                             ? at::empty({bsz, h_heads, n_atoms}, opts.dtype(at::kFloat))
                             : at::empty({0}, opts.dtype(at::kFloat));
  at::Tensor scratch = alloc_aligned_u8(opts.dtype(at::kByte), scratch_bytes);
  TORCH_CHECK(
      static_cast<uint64_t>(scratch.numel()) >= scratch_bytes,
      "atom_window_attn_fwd scratch allocation too small");

  AfmPfAtomWindowAttnArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfAtomWindowAttnArgs));
  args.arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  args.B = static_cast<uint32_t>(bsz);
  args.N_atoms = static_cast<uint32_t>(n_atoms);
  args.W = static_cast<uint32_t>(eff_w);
  args.H = static_cast<uint32_t>(h_heads);
  args.D = static_cast<uint32_t>(d_head);
  args.C_atompair = static_cast<uint32_t>(c_atompair);
  args.C_atom = static_cast<uint32_t>(c_atom);
  args.norm_z_kind = static_cast<uint8_t>(norm_z_kind);
  args.norm_z_scale = norm_z_scale ? 1u : 0u;
  args.norm_z_offset = norm_z_offset ? 1u : 0u;
  args.clamp_k_window = clamp_k_window ? 1u : 0u;
  args.has_gate = has_gate ? 1u : 0u;
  args.packed_qkvg = 0u;
  args.share_4win = static_cast<uint8_t>(share_4win);
  args._pad[0] = 0u;
  args.eps_z = static_cast<float>(eps_z);
  args.scale_override = static_cast<float>(scale_override);
  args.mask_bias = static_cast<float>(mask_bias);
  args.op_flags = flags_u64;
  args.ln_z_s = ln_z_s_ptr;
  args.ln_z_b = ln_z_b_ptr;
  args.z_proj_w = z_proj_w_ptr;
  args.z_proj_b = z_proj_b_ptr;
  args.w_qkvg = w_qkvg_ptr;
  args.q_b = q_b_ptr;
  args.g_b = g_b_ptr;
  args.o_w = o_w_ptr;
  args.o_b = o_b_ptr;
  args.a_in = a_in.data_ptr();
  args.z_atom_in = z_atom_ptr;
  args.atom_pair_bias_in = bias_ptr;
  args.q_window_start = nullptr;
  args.k_window_start = k_ws_ptr;
  args.atom_mask_u8 = mask_ptr;
  args.a_out = a_out.data_ptr();
  args.save_bias_out = save_bias ? saved_bias.data_ptr() : nullptr;
  args.save_lse_out = save_lse ? saved_lse.data_ptr<float>() : nullptr;
  args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
  args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
  args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());

  const int32_t rc = fwd_fn(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_atom_window_attn_fwd failed with status ", rc);
  return {a_out, saved_bias, saved_lse};
#else
  (void)w_qkvg_ptr; (void)o_w_ptr; (void)q_b_ptr; (void)g_b_ptr; (void)o_b_ptr;
  (void)bias_ptr; (void)z_atom_ptr; (void)ln_z_s_ptr; (void)ln_z_b_ptr;
  (void)z_proj_w_ptr; (void)z_proj_b_ptr; (void)c_atompair;
  (void)k_ws_ptr; (void)mask_ptr;
  (void)norm_z_scale; (void)norm_z_offset; (void)clamp_k_window; (void)has_gate;
  (void)save_bias; (void)save_lse;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

// ---------------------------------------------------------------------------
// Wave 11 C++ bridge wrappers (reconciled against afm_pairformer_v2_api.h)
// ---------------------------------------------------------------------------

std::tuple<at::Tensor, at::Tensor> py_diff_precompute_biases(
    const at::Tensor& z,
    const at::Tensor& weight_slab,
    const at::Tensor& cublas_ws,
    int64_t model_kind,
    int64_t op_flags,
    int64_t n_blocks,
    int64_t h_s,
    double eps_norm = 1e-5,
    bool use_e4m3 = false,
    const c10::optional<at::Tensor>& extra_attn_bias = c10::nullopt,
    const c10::optional<at::Tensor>& seq_mask = c10::nullopt) {
  (void)weight_slab; (void)cublas_ws;
#if defined(AFM_TORCH_HAS_CUDA) && defined(AFM_PF_OP_DIFF_QK_NORM)
  check_api_version();
  TORCH_CHECK(z.is_cuda(), "z must be a CUDA tensor");
  const int64_t dev_idx = z.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  TORCH_CHECK(n_blocks >= 1 && n_blocks <= static_cast<int64_t>(AFM_PF_MAX_BLOCKS), "n_blocks out of range");
  TORCH_CHECK(h_s >= 1 && h_s <= 64, "h_s out of range");

  const uint64_t u_flags = static_cast<uint64_t>(op_flags);
  const bool precomp_in = (u_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL;
  uint8_t src_mode = 0u;
  at::Tensor packed_in;
  int64_t seq_len = 0;
  if (precomp_in && z.dim() == 3 && z.size(0) == z.size(1) && z.size(2) == n_blocks * h_s) {
    src_mode = 1u;
    seq_len = z.size(0);
    packed_in = z;
  } else if (precomp_in && z.dim() == 4 && z.size(0) == 1 && z.size(1) == z.size(2) && z.size(3) == n_blocks * h_s) {
    src_mode = 1u;
    seq_len = z.size(1);
    packed_in = z[0];
  } else if (precomp_in && z.dim() == 4 && z.size(0) == n_blocks && z.size(1) == h_s && z.size(2) == z.size(3)) {
    src_mode = 2u;
    seq_len = z.size(2);
    packed_in = z;
  } else {
    TORCH_CHECK(
        false,
        "afm_pf_diff_precompute_biases mode 0 (raw z projection) requires explicit slab projection pointers; "
        "pass precomputed [L, L, n_blocks*H_s] or [n_blocks, H_s, L, L] BF16 bias");
  }
  check_cuda_bf16(packed_in, "z", dev_idx);
  TORCH_CHECK(seq_len >= 1 && seq_len <= static_cast<int64_t>(AFM_PF_MAX_L), "seq_len out of range");

  at::Tensor extra_t;
  uint8_t extra_is_bf16 = 0u;
  if (extra_attn_bias.has_value() && extra_attn_bias->defined() && extra_attn_bias->numel() > 0) {
    extra_t = *extra_attn_bias;
    TORCH_CHECK(extra_t.is_cuda() && extra_t.get_device() == dev_idx, "extra_attn_bias must match z CUDA device");
    TORCH_CHECK(extra_t.dim() == 2 && extra_t.size(0) == seq_len && extra_t.size(1) == seq_len,
                "extra_attn_bias must have shape [L, L]");
    TORCH_CHECK(extra_t.scalar_type() == at::kBFloat16 || extra_t.scalar_type() == at::kFloat,
                "extra_attn_bias must be BF16 or FP32");
    extra_t = extra_t.contiguous();
    extra_is_bf16 = (extra_t.scalar_type() == at::kBFloat16) ? 1u : 0u;
  }
  at::Tensor sm_u8;
  if (seq_mask.has_value() && seq_mask->defined() && seq_mask->numel() > 0) {
    sm_u8 = ensure_u8_mask(*seq_mask, "seq_mask", dev_idx).reshape({-1});
    TORCH_CHECK(sm_u8.size(0) == seq_len, "seq_mask length must match L");
  }

  const bool has_mask = sm_u8.defined();
  const bool eff_use_e4m3 = use_e4m3 && !has_mask;
  const at::TensorOptions opts = packed_in.options();
  at::Tensor bias_out = at::empty(
      {n_blocks, h_s, seq_len, seq_len},
      opts.dtype(eff_use_e4m3 ? at::kFloat8_e4m3fn : at::kBFloat16));
  at::Tensor scales_out = eff_use_e4m3
                              ? at::empty({n_blocks, h_s}, opts.dtype(at::kFloat))
                              : at::empty({0}, opts.dtype(at::kFloat));
  const bool has_extras = extra_t.defined() || has_mask;
  uint64_t scratch_b = 0ULL;
  if (eff_use_e4m3 && src_mode == 1u) {
    scratch_b = static_cast<uint64_t>(n_blocks) * static_cast<uint64_t>(h_s) *
                static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(seq_len) * 2ULL;
  } else if (eff_use_e4m3 && src_mode == 2u && has_extras) {
    scratch_b = static_cast<uint64_t>(h_s) *
                static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(seq_len) * 2ULL;
  }
  at::Tensor bf16_scratch = alloc_aligned_u8(opts.dtype(at::kByte), scratch_b);

  AfmPfDiffPrecomputeBiasArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfDiffPrecomputeBiasArgs));
  args.arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  args.num_blocks = static_cast<uint32_t>(n_blocks);
  args.L = static_cast<uint32_t>(seq_len);
  args.C_z = 0u;
  args.H_s = static_cast<uint32_t>(h_s);
  args.norm_z_kind = AFM_PF_NORM_LN;
  args.norm_z_scale = 1u;
  args.norm_z_offset = 0u;
  args.out_is_e4m3 = eff_use_e4m3 ? 1u : 0u;
  args.src_layout_mode = src_mode;
  args.extra_bias_is_bf16 = extra_is_bf16;
  args.eps_z = static_cast<float>(eps_norm);
  args.mask_bias = (model_kind == AFM_PF_MODEL_BOLTZ2 || model_kind == AFM_PF_MODEL_BOLTZGEN)
                       ? -1e6f
                       : -1e9f;
  args.packed_bias_in = packed_in.data_ptr();
  args.extra_attn_bias = extra_t.defined() ? extra_t.data_ptr() : nullptr;
  args.seq_mask_u8 = sm_u8.defined() ? sm_u8.data_ptr<uint8_t>() : nullptr;
  args.all_pair_bias_out = bias_out.data_ptr();
  args.scales_out = eff_use_e4m3 ? scales_out.data_ptr<float>() : nullptr;
  args.bf16_scratch = (scratch_b > 0ULL) ? bf16_scratch.data_ptr() : nullptr;
  args.bf16_scratch_bytes = scratch_b;

  const int32_t rc = afm_pf_diff_precompute_biases(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_diff_precompute_biases failed with status ", rc);
  return {bias_out, scales_out};
#else
  (void)z; (void)model_kind; (void)op_flags; (void)n_blocks; (void)h_s;
  (void)eps_norm; (void)use_e4m3; (void)extra_attn_bias; (void)seq_mask;
  TORCH_CHECK(
      false,
      "afm_pf_diff_precompute_biases unavailable in this build (requires Wave 11 core ABI)");
  return {};
#endif
}

at::Tensor py_atom_transformer_fwd(
    const at::Tensor& a,
    const at::Tensor& s_cond,
    const at::Tensor& pair_bias_or_z,
    const at::Tensor& atom_mask,
    const at::Tensor& weight_slab,
    const at::Tensor& cublas_ws,
    int64_t op_flags,
    int64_t n_blocks,
    int64_t h_s,
    int64_t d_s,
    int64_t w_q = 32,
    int64_t w_k = 128,
    int64_t single_trans_hidden = 0,
    double eps_norm = 1e-5,
    double attn_mask_bias = -1e9) {
  (void)w_q; (void)w_k;
#if defined(AFM_TORCH_HAS_CUDA) && defined(AFM_PF_OP_DIFF_QK_NORM)
  check_api_version();
  TORCH_CHECK(a.is_cuda(), "a must be a CUDA tensor");
  const int64_t dev_idx = a.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  check_cuda_bf16(a, "a", dev_idx);
  check_cuda_bf16(s_cond, "s_cond", dev_idx);
  check_cuda_bf16(pair_bias_or_z, "pair_bias_or_z", dev_idx);
  TORCH_CHECK(a.dim() == 3, "a must have shape [B, N_atoms, C_atom]");
  TORCH_CHECK(n_blocks >= 1 && n_blocks <= static_cast<int64_t>(AFM_PF_MAX_BLOCKS),
              "n_blocks out of range");
  TORCH_CHECK(h_s >= 1 && d_s >= 1 && d_s <= 64, "h_s/d_s out of range");
  TORCH_CHECK(std::isfinite(eps_norm) && eps_norm > 0.0, "eps_norm must be finite and > 0");
  TORCH_CHECK(std::isfinite(attn_mask_bias), "attn_mask_bias must be finite");
  const uint64_t u_flags = static_cast<uint64_t>(op_flags);
  TORCH_CHECK((u_flags & ~AFM_PF_OP_VALID_MASK) == 0ULL, "op_flags contains invalid bits");
  TORCH_CHECK(
      (u_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL,
      "afm_pf_atom_transformer_fwd requires precomputed atom_pair_bias_in [n_blocks, W, H, 32, 128] or [W, H, 32, 128]");

  const int64_t bsz = a.size(0);
  const int64_t n_atoms = a.size(1);
  const int64_t c_atom = a.size(2);
  TORCH_CHECK(bsz >= 1 && bsz <= static_cast<int64_t>(AFM_PF_MAX_BATCH), "batch B out of range");
  TORCH_CHECK(n_atoms >= 1, "N_atoms must be >= 1");
  TORCH_CHECK(c_atom == h_s * d_s, "C_atom must equal h_s * d_s");
  TORCH_CHECK(s_cond.dim() == 2 || s_cond.dim() == 3, "s_cond must have rank 2 or 3");
  const int64_t c_cond = s_cond.size(-1);
  TORCH_CHECK(c_cond >= 1, "C_cond must be >= 1");
  bool cond_bcast = false;
  if (s_cond.dim() == 2) {
    TORCH_CHECK(s_cond.size(0) == n_atoms, "2D s_cond shape must be [N_atoms, C_cond]");
    cond_bcast = (bsz > 1);
  } else {
    TORCH_CHECK(
        (s_cond.size(0) == 1 || s_cond.size(0) == bsz) && s_cond.size(1) == n_atoms,
        "3D s_cond shape must be [B or 1, N_atoms, C_cond]");
    cond_bcast = (s_cond.size(0) == 1 && bsz > 1);
  }
  const int64_t eff_w = (n_atoms + 31) / 32;
  const int64_t f_atom = (single_trans_hidden > 0) ? single_trans_hidden : (2 * c_atom);

  // Strict precomputed atom bias validation: 5D [n_blocks, W, H, 32, 128] or shared 4D [W, H, 32, 128].
  bool bias_shared = false;
  if (pair_bias_or_z.dim() == 5) {
    TORCH_CHECK(
        pair_bias_or_z.size(0) == n_blocks &&
            pair_bias_or_z.size(1) == eff_w &&
            pair_bias_or_z.size(2) == h_s &&
            pair_bias_or_z.size(3) == 32 &&
            pair_bias_or_z.size(4) == 128,
        "5D atom_pair_bias_in must have shape [n_blocks, W, H, 32, 128], got ",
        pair_bias_or_z.sizes());
    bias_shared = false;
  } else if (pair_bias_or_z.dim() == 4) {
    TORCH_CHECK(
        pair_bias_or_z.size(0) == eff_w &&
            pair_bias_or_z.size(1) == h_s &&
            pair_bias_or_z.size(2) == 32 &&
            pair_bias_or_z.size(3) == 128,
        "4D shared atom_pair_bias_in must have shape [W, H, 32, 128], got ",
        pair_bias_or_z.sizes());
    bias_shared = true;
  } else {
    TORCH_CHECK(
        false,
        "atom_pair_bias_in must have shape [n_blocks, W, H, 32, 128] or [W, H, 32, 128], got ",
        pair_bias_or_z.sizes());
  }

  // Strict atom_mask shape & device validation.
  bool mask_batch = false;
  at::Tensor sm_u8;
  if (atom_mask.defined() && atom_mask.numel() > 0) {
    TORCH_CHECK(atom_mask.dim() == 1 || atom_mask.dim() == 2,
                "atom_mask must have rank 1 or 2, got ", atom_mask.sizes());
    if (atom_mask.dim() == 1) {
      TORCH_CHECK(atom_mask.size(0) == n_atoms, "1D atom_mask length must match N_atoms");
      mask_batch = false;
    } else {
      TORCH_CHECK(
          (atom_mask.size(0) == 1 || atom_mask.size(0) == bsz) && atom_mask.size(1) == n_atoms,
          "2D atom_mask must have shape [1 or B, N_atoms], got ", atom_mask.sizes());
      mask_batch = (atom_mask.size(0) == bsz && bsz > 1);
    }
    sm_u8 = ensure_u8_mask(atom_mask, "atom_mask", dev_idx);
  }

  check_cuda_u8_aligned(weight_slab, "weight_slab", dev_idx, /*check_align=*/true);
  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);
  TORCH_CHECK(
      static_cast<uint64_t>(cublas_ws.numel()) >= static_cast<uint64_t>(AFM_PF_CUBLAS_WS_BYTES),
      "cublas_ws too small");

  const uint32_t arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  AfmPfAtomSpecV2 spec{};
  spec.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfAtomSpecV2));
  spec.version = AFM_PF_EXT_V2;
  spec.kind = AFM_PF_ATOM_WINDOW;
  spec.arch_id = arch_id;
  spec.B = static_cast<uint32_t>(bsz);
  spec.N = static_cast<uint32_t>(n_atoms);
  spec.T = static_cast<uint32_t>(n_blocks);
  spec.H = static_cast<uint32_t>(h_s);
  spec.D = static_cast<uint32_t>(d_s);
  spec.C = static_cast<uint32_t>(c_atom);
  spec.S = static_cast<uint32_t>(c_cond);
  spec.F = static_cast<uint32_t>(f_atom);
  spec.op_flags = u_flags;
  spec.io_flags =
      (cond_bcast ? AFM_ATOM_IO_COND_BCAST : 0u) |
      (bias_shared ? AFM_ATOM_IO_BIAS_SHARED : 0u) |
      (mask_batch ? AFM_ATOM_IO_MASK_BATCH : 0u);
  spec.rope_width = 0u;
  const AfmPfAtomLayoutV2 lay = query_atom_v2_layout_checked(spec);

  const at::TensorOptions opts = a.options();
  at::Tensor a_out = at::empty(a.sizes(), opts);
  at::Tensor scratch = alloc_aligned_u8(opts.dtype(at::kByte), lay.scratch_bytes);
  TORCH_CHECK(
      static_cast<uint64_t>(scratch.numel()) >= lay.scratch_bytes,
      "atom_transformer_fwd scratch allocation too small");

  AfmPfAtomTransformerFwdArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfAtomTransformerFwdArgs));
  args.arch_id = arch_id;
  args.num_blocks = static_cast<uint32_t>(n_blocks);
  args.B = static_cast<uint32_t>(bsz);
  args.N_atoms = static_cast<uint32_t>(n_atoms);
  args.W = static_cast<uint32_t>(eff_w);
  args.H = static_cast<uint32_t>(h_s);
  args.D = static_cast<uint32_t>(d_s);
  args.C_atom = static_cast<uint32_t>(c_atom);
  args.C_cond = static_cast<uint32_t>(c_cond);
  args.C_atompair = 0u;
  args.F_atom = static_cast<uint32_t>(f_atom);
  args.op_flags = u_flags;
  args.norm_kind = AFM_PF_NORM_LN;
  args.clamp_k_window = 0u;
  args.share_4win = 0u;
  args.cond_broadcast_b = cond_bcast ? 1u : 0u;
  args.eps_a = static_cast<float>(eps_norm);
  args.eps_s = static_cast<float>(eps_norm);
  args.eps_post = static_cast<float>(eps_norm);
  args.scale_override = 0.0f;
  args.mask_bias = static_cast<float>(attn_mask_bias);
  args.a_in = a.data_ptr();
  args.s_cond = s_cond.data_ptr();
  args.atom_pair_bias_in = pair_bias_or_z.data_ptr();
  args.atom_mask_u8 = (sm_u8.defined() && sm_u8.numel() > 0) ? sm_u8.data_ptr<uint8_t>() : nullptr;
  args.slab = weight_slab.numel() > 0 ? weight_slab.data_ptr() : nullptr;
  args.slab_bytes = static_cast<uint64_t>(weight_slab.numel());
  args.a_out = a_out.data_ptr();
  args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
  args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
  args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
  afm_pf_atom_set_ext(&args, bias_shared ? 1u : 0u, mask_batch ? 1u : 0u, /*zero_invalid_q=*/0u);

  const int32_t rc = afm_pf_atom_transformer_fwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_atom_transformer_fwd failed with status ", rc);
  return a_out;
#else
  (void)a; (void)s_cond; (void)pair_bias_or_z; (void)atom_mask; (void)weight_slab;
  (void)cublas_ws; (void)op_flags; (void)n_blocks; (void)h_s; (void)d_s;
  (void)single_trans_hidden; (void)eps_norm; (void)attn_mask_bias;
  TORCH_CHECK(
      false,
      "afm_pf_atom_transformer_fwd unavailable in this build (requires Wave 11 core ABI)");
  return at::Tensor{};
#endif
}

at::Tensor py_atom_swa_transformer_fwd(
    const at::Tensor& a,
    const at::Tensor& mod_6way,
    const at::Tensor& rope_cos,
    const at::Tensor& rope_sin,
    const at::Tensor& atom_mask,
    const at::Tensor& weight_slab,
    const at::Tensor& cublas_ws,
    int64_t op_flags,
    int64_t n_blocks,
    int64_t h_s,
    int64_t d_s,
    int64_t half_window = 64,
    int64_t single_trans_hidden = 0,
    double eps_norm = 1e-5,
    bool has_gate = false,
    bool mod_silu = false,
    bool zero_invalid_q = false,
    bool rope_interleaved = false,
    bool zero_invalid_attn_only = false) {
#if defined(AFM_TORCH_HAS_CUDA) && defined(AFM_PF_OP_DIFF_QK_NORM)
  check_api_version();
  TORCH_CHECK(a.is_cuda(), "a must be a CUDA tensor");
  TORCH_CHECK(
      !(zero_invalid_q && zero_invalid_attn_only),
      "zero_invalid_q and zero_invalid_attn_only cannot both be true");
  const int64_t dev_idx = a.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  check_cuda_bf16(a, "a", dev_idx);
  check_cuda_bf16(mod_6way, "mod_6way", dev_idx);
  TORCH_CHECK(a.dim() == 3, "a must have shape [B, N_atoms, C_atom]");
  TORCH_CHECK(n_blocks >= 1 && n_blocks <= static_cast<int64_t>(AFM_PF_MAX_BLOCKS),
              "n_blocks out of range");
  TORCH_CHECK(h_s >= 1 && d_s >= 1 && d_s <= 64, "h_s/d_s out of range");
  TORCH_CHECK(half_window >= 0, "half_window must be >= 0");
  TORCH_CHECK(std::isfinite(eps_norm) && eps_norm > 0.0, "eps_norm must be finite and > 0");
  const uint64_t u_flags = static_cast<uint64_t>(op_flags);
  TORCH_CHECK((u_flags & ~AFM_PF_OP_VALID_MASK) == 0ULL, "op_flags contains invalid bits");

  const int64_t bsz = a.size(0);
  const int64_t n_atoms = a.size(1);
  const int64_t c_atom = a.size(2);
  TORCH_CHECK(bsz >= 1 && bsz <= static_cast<int64_t>(AFM_PF_MAX_BATCH), "batch B out of range");
  TORCH_CHECK(n_atoms >= 1, "N_atoms must be >= 1");
  TORCH_CHECK(c_atom == h_s * d_s, "C_atom must equal h_s * d_s");
  const int64_t f_atom = (single_trans_hidden > 0) ? single_trans_hidden : (2 * c_atom);
  const int64_t mod_last = 6 * c_atom;
  bool cond_bcast = false;
  if (mod_6way.dim() == 4) {
    TORCH_CHECK(
        mod_6way.size(0) == n_blocks &&
            (mod_6way.size(1) == 1 || mod_6way.size(1) == bsz) &&
            mod_6way.size(2) == n_atoms &&
            mod_6way.size(3) == mod_last,
        "4D mod_6way must have shape [n_blocks, 1 or B, N_atoms, 6*C_atom], got ",
        mod_6way.sizes());
    cond_bcast = (mod_6way.size(1) == 1 && bsz > 1);
  } else if (mod_6way.dim() == 3 && n_blocks == 1) {
    TORCH_CHECK(
        (mod_6way.size(0) == 1 || mod_6way.size(0) == bsz) &&
            mod_6way.size(1) == n_atoms &&
            mod_6way.size(2) == mod_last,
        "3D mod_6way (n_blocks=1) must have shape [1 or B, N_atoms, 6*C_atom], got ",
        mod_6way.sizes());
    cond_bcast = (mod_6way.size(0) == 1 && bsz > 1);
  } else if (mod_6way.dim() == 3) {
    TORCH_CHECK(
        mod_6way.size(0) == n_blocks &&
            mod_6way.size(1) == n_atoms &&
            mod_6way.size(2) == mod_last,
        "3D mod_6way must have shape [n_blocks, N_atoms, 6*C_atom], got ",
        mod_6way.sizes());
    cond_bcast = (bsz > 1);
  } else {
    TORCH_CHECK(
        false,
        "mod_6way must be precomputed with last dim 6*C_atom (raw conditioning unsupported), got ",
        mod_6way.sizes());
  }

  // Strict RoPE validation (independent rope_broadcast_b, rope_dtype, rope_layout).
  const bool has_cos = rope_cos.defined() && rope_cos.numel() > 0;
  const bool has_sin = rope_sin.defined() && rope_sin.numel() > 0;
  TORCH_CHECK(has_cos == has_sin, "rope_cos and rope_sin must both be provided or both empty");
  uint8_t rope_dtype = AFM_PF_ROPE_DTYPE_FP32;
  uint8_t rope_layout = AFM_PF_ROPE_LAYOUT_HALF_ROT_HALF;
  uint8_t rope_bcast = 0u;
  uint32_t rope_width = 0u;
  at::Tensor rope_cos_arg;
  at::Tensor rope_sin_arg;
  if (has_cos) {
    TORCH_CHECK(rope_cos.is_cuda() && rope_sin.is_cuda(),
                "rope_cos and rope_sin must be CUDA tensors");
    TORCH_CHECK(rope_cos.get_device() == dev_idx && rope_sin.get_device() == dev_idx,
                "rope_cos and rope_sin must reside on CUDA device ", dev_idx);
    TORCH_CHECK(rope_cos.is_contiguous() && rope_sin.is_contiguous(),
                "rope_cos and rope_sin must be contiguous");
    TORCH_CHECK(rope_cos.sizes() == rope_sin.sizes(),
                "rope_cos and rope_sin shapes must match");
    TORCH_CHECK(rope_cos.scalar_type() == rope_sin.scalar_type(),
                "rope_cos and rope_sin dtypes must match");
    if (rope_cos.scalar_type() == at::kBFloat16) {
      rope_dtype = AFM_PF_ROPE_DTYPE_BF16;
    } else if (rope_cos.scalar_type() == at::kFloat) {
      rope_dtype = AFM_PF_ROPE_DTYPE_FP32;
    } else {
      TORCH_CHECK(false, "rope_cos/rope_sin must be FP32 or BF16, got ",
                  rope_cos.scalar_type());
    }
    rope_cos_arg = rope_cos;
    rope_sin_arg = rope_sin;
    const int64_t rw = rope_cos.size(-1);
    if (rw == d_s) {
      if (rope_interleaved) {
        TORCH_CHECK((d_s & 1) == 0, "interleaved RoPE requires even D, got ", d_s);
        // Legacy kernel expects D/2 stride for interleaved cos/sin.
        rope_cos_arg = rope_cos.slice(/*dim=*/-1, /*start=*/0, /*end=*/d_s, /*step=*/2).contiguous();
        rope_sin_arg = rope_sin.slice(/*dim=*/-1, /*start=*/0, /*end=*/d_s, /*step=*/2).contiguous();
        rope_layout = AFM_PF_ROPE_LAYOUT_INTERLEAVED;
        rope_width = static_cast<uint32_t>(d_s / 2);
      } else {
        rope_layout = AFM_PF_ROPE_LAYOUT_FULL_ROT_HALF;
        rope_width = static_cast<uint32_t>(rw);
      }
    } else if ((d_s & 1) == 0 && rw == (d_s / 2)) {
      rope_layout = rope_interleaved ? AFM_PF_ROPE_LAYOUT_INTERLEAVED : AFM_PF_ROPE_LAYOUT_HALF_ROT_HALF;
      rope_width = static_cast<uint32_t>(rw);
    } else {
      TORCH_CHECK(false, "rope_cos/rope_sin last dim must be D/2 or D, got ", rw);
    }
    if (rope_cos.dim() == 2) {
      TORCH_CHECK(rope_cos.size(0) == n_atoms, "2D rope_cos must have shape [N_atoms, rope_width]");
      rope_bcast = (bsz > 1) ? 1u : 0u;
    } else if (rope_cos.dim() == 3) {
      TORCH_CHECK(
          (rope_cos.size(0) == 1 || rope_cos.size(0) == bsz) && rope_cos.size(1) == n_atoms,
          "3D rope_cos must have shape [1 or B, N_atoms, rope_width]");
      rope_bcast = (rope_cos.size(0) == 1 && bsz > 1) ? 1u : 0u;
    } else {
      TORCH_CHECK(false, "rope_cos/rope_sin must have rank 2 or 3, got ", rope_cos.sizes());
    }
  }

  // Strict atom_mask shape & device validation.
  bool mask_batch = false;
  at::Tensor sm_u8;
  if (atom_mask.defined() && atom_mask.numel() > 0) {
    TORCH_CHECK(atom_mask.dim() == 1 || atom_mask.dim() == 2,
                "atom_mask must have rank 1 or 2, got ", atom_mask.sizes());
    if (atom_mask.dim() == 1) {
      TORCH_CHECK(atom_mask.size(0) == n_atoms, "1D atom_mask length must match N_atoms");
      mask_batch = false;
    } else {
      TORCH_CHECK(
          (atom_mask.size(0) == 1 || atom_mask.size(0) == bsz) && atom_mask.size(1) == n_atoms,
          "2D atom_mask must have shape [1 or B, N_atoms], got ", atom_mask.sizes());
      mask_batch = (atom_mask.size(0) == bsz && bsz > 1);
    }
    sm_u8 = ensure_u8_mask(atom_mask, "atom_mask", dev_idx);
  }

  check_cuda_u8_aligned(weight_slab, "weight_slab", dev_idx, /*check_align=*/true);
  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);
  TORCH_CHECK(
      static_cast<uint64_t>(cublas_ws.numel()) >= static_cast<uint64_t>(AFM_PF_CUBLAS_WS_BYTES),
      "cublas_ws too small");

  const bool qk_norm = (u_flags & kAfmOpDiffQkNorm) != 0ULL;
  const uint32_t arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  AfmPfAtomSpecV2 spec{};
  spec.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfAtomSpecV2));
  spec.version = AFM_PF_EXT_V2;
  spec.kind = AFM_PF_ATOM_SWA;
  spec.arch_id = arch_id;
  spec.B = static_cast<uint32_t>(bsz);
  spec.N = static_cast<uint32_t>(n_atoms);
  spec.T = static_cast<uint32_t>(n_blocks);
  spec.H = static_cast<uint32_t>(h_s);
  spec.D = static_cast<uint32_t>(d_s);
  spec.C = static_cast<uint32_t>(c_atom);
  spec.S = static_cast<uint32_t>(c_atom);
  spec.F = static_cast<uint32_t>(f_atom);
  spec.op_flags = u_flags;
  spec.io_flags =
      AFM_ATOM_IO_MOD_PRECOMP |
      (cond_bcast ? AFM_ATOM_IO_COND_BCAST : 0u) |
      (rope_bcast ? AFM_ATOM_IO_ROPE_BCAST : 0u) |
      ((rope_dtype == AFM_PF_ROPE_DTYPE_BF16) ? AFM_ATOM_IO_ROPE_BF16 : 0u) |
      (has_gate ? AFM_ATOM_IO_HAS_GATE : 0u) |
      (mod_silu ? AFM_ATOM_IO_MOD_SILU : 0u) |
      (mask_batch ? AFM_ATOM_IO_MASK_BATCH : 0u) |
      (zero_invalid_q ? AFM_ATOM_IO_ZERO_QUERY : 0u) |
      (zero_invalid_attn_only ? AFM_ATOM_IO_ZERO_ATTN_ONLY : 0u) |
      (rope_interleaved ? AFM_ATOM_IO_ROPE_INTERLEAVED : 0u);
  spec.rope_width = rope_width;
  const AfmPfAtomLayoutV2 lay = query_atom_v2_layout_checked(spec);

  const at::TensorOptions opts = a.options();
  at::Tensor a_out = at::empty(a.sizes(), opts);
  at::Tensor scratch = alloc_aligned_u8(opts.dtype(at::kByte), lay.scratch_bytes);
  TORCH_CHECK(
      static_cast<uint64_t>(scratch.numel()) >= lay.scratch_bytes,
      "atom_swa_transformer_fwd scratch allocation too small");

  AfmPfAtomSwaFwdArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfAtomSwaFwdArgs));
  args.arch_id = arch_id;
  args.num_blocks = static_cast<uint32_t>(n_blocks);
  args.B = static_cast<uint32_t>(bsz);
  args.N_atoms = static_cast<uint32_t>(n_atoms);
  args.H = static_cast<uint32_t>(h_s);
  args.D = static_cast<uint32_t>(d_s);
  args.half_window = static_cast<uint32_t>(half_window);
  args.C_atom = static_cast<uint32_t>(c_atom);
  args.C_cond = static_cast<uint32_t>(c_atom);
  args.F_atom = static_cast<uint32_t>(f_atom);
  args.op_flags = u_flags;
  args.eps_a = static_cast<float>(eps_norm);
  args.eps_qk = static_cast<float>(eps_norm);
  args.scale_override = 0.0f;
  args.mod_is_precomputed = 1u;
  args.cond_broadcast_b = cond_bcast ? 1u : 0u;
  args.a_in = a.data_ptr();
  args.c_cond_or_mod = mod_6way.data_ptr();
  args.rope_cos = has_cos ? rope_cos_arg.data_ptr() : nullptr;
  args.rope_sin = has_sin ? rope_sin_arg.data_ptr() : nullptr;
  args.atom_mask_u8 = (sm_u8.defined() && sm_u8.numel() > 0) ? sm_u8.data_ptr<uint8_t>() : nullptr;
  args.slab = weight_slab.numel() > 0 ? weight_slab.data_ptr() : nullptr;
  args.slab_bytes = static_cast<uint64_t>(weight_slab.numel());
  args.a_out = a_out.data_ptr();
  args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
  args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
  args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
  afm_pf_swa_set_ext(
      &args,
      rope_dtype,
      rope_layout,
      rope_bcast,
      has_gate ? 1u : 0u,
      mod_silu ? 1u : 0u,
      qk_norm ? 1u : 0u,
      mask_batch ? 1u : 0u,
      zero_invalid_q ? 1u : 0u);
  afm_pf_swa_set_zero_invalid_attn_only(&args, zero_invalid_attn_only ? 1u : 0u);

  const int32_t rc = afm_pf_atom_swa_transformer_fwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_atom_swa_transformer_fwd failed with status ", rc);
  return a_out;
#else
  (void)a; (void)mod_6way; (void)rope_cos; (void)rope_sin; (void)atom_mask;
  (void)weight_slab; (void)cublas_ws; (void)op_flags; (void)n_blocks;
  (void)h_s; (void)d_s; (void)half_window; (void)single_trans_hidden; (void)eps_norm;
  (void)has_gate; (void)mod_silu; (void)zero_invalid_q; (void)rope_interleaved;
  (void)zero_invalid_attn_only;
  TORCH_CHECK(
      false,
      "afm_pf_atom_swa_transformer_fwd unavailable in this build (requires Wave 11 core ABI)");
  return at::Tensor{};
#endif
}

at::Tensor py_kabsch_align_fwd(
    const at::Tensor& x_src,
    const at::Tensor& x_tgt,
    const at::Tensor& weights) {
#if defined(AFM_TORCH_HAS_CUDA) && defined(AFM_PF_OP_DIFF_QK_NORM)
  check_api_version();
  TORCH_CHECK(x_src.is_cuda(), "x_src must be a CUDA tensor");
  const int64_t dev_idx = x_src.get_device();
  TORCH_CHECK(x_tgt.is_cuda() && x_tgt.get_device() == dev_idx,
              "x_tgt must reside on CUDA device ", dev_idx);
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const bool squeezed = x_src.dim() == 2;
  TORCH_CHECK(squeezed || x_src.dim() == 3, "x_src must have shape [N, 3] or [B, N, 3]");
  const int64_t bsz = squeezed ? 1 : x_src.size(0);
  const int64_t n_pts = squeezed ? x_src.size(0) : x_src.size(1);
  TORCH_CHECK(x_src.size(-1) == 3, "x_src last dim must be 3");
  TORCH_CHECK(x_tgt.sizes() == x_src.sizes(), "x_tgt shape must match x_src");

  at::Tensor src_f = x_src.to(at::kFloat).contiguous();
  at::Tensor tgt_f = x_tgt.to(at::kFloat).contiguous();
  at::Tensor w_f;
  const float* w_ptr = nullptr;
  if (weights.defined() && weights.numel() > 0) {
    TORCH_CHECK(weights.is_cuda() && weights.get_device() == dev_idx,
                "weights must reside on CUDA device ", dev_idx);
    w_f = weights.to(at::kFloat);
    if (w_f.dim() == 1) {
      TORCH_CHECK(w_f.size(0) == n_pts, "weights length must match N");
      w_f = (bsz > 1) ? w_f.unsqueeze(0).expand({bsz, n_pts}).contiguous() : w_f.contiguous();
    } else if (w_f.dim() == 2 && w_f.size(0) == 1 && bsz > 1) {
      TORCH_CHECK(w_f.size(1) == n_pts, "weights length must match N");
      w_f = w_f.expand({bsz, n_pts}).contiguous();
    } else {
      TORCH_CHECK(w_f.dim() == 2 && w_f.size(0) == bsz && w_f.size(1) == n_pts,
                  "weights shape incompatible with [B, N]");
      w_f = w_f.contiguous();
    }
    w_ptr = w_f.data_ptr<float>();
  }

  at::Tensor out = at::empty(x_src.sizes(), x_src.options().dtype(at::kFloat));
  AfmPfKabschAlignArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfKabschAlignArgs));
  args.arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  args.B = static_cast<uint32_t>(bsz);
  args.N = static_cast<uint32_t>(n_pts);
  args.x_src = src_f.data_ptr<float>();
  args.x_tgt = tgt_f.data_ptr<float>();
  args.weights = w_ptr;
  args.x_aligned = out.data_ptr<float>();

  const int32_t rc = afm_pf_kabsch_align_fwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_kabsch_align_fwd failed with status ", rc);
  return out;
#else
  (void)x_src; (void)x_tgt; (void)weights;
  TORCH_CHECK(
      false,
      "afm_pf_kabsch_align_fwd unavailable in this build (requires Wave 11 core ABI)");
  return at::Tensor{};
#endif
}

at::Tensor py_diff_edm_step_update(
    const at::Tensor& x,
    const at::Tensor& x_denoised,
    const at::Tensor& noise,
    const at::Tensor& sigma_sched,
    const at::Tensor& step_idx,
    double gamma0 = 0.8,
    double gamma_min = 1.0,
    double noise_scale = 1.003,
    double step_scale = 1.5,
    int64_t gamma_policy = 0) {
#if defined(AFM_TORCH_HAS_CUDA) && defined(AFM_PF_OP_DIFF_QK_NORM)
  check_api_version();
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  const int64_t dev_idx = x.get_device();
  TORCH_CHECK(x_denoised.is_cuda() && x_denoised.get_device() == dev_idx,
              "x_denoised must reside on CUDA device ", dev_idx);
  TORCH_CHECK(sigma_sched.is_cuda() && sigma_sched.get_device() == dev_idx,
              "sigma_sched must reside on CUDA device ", dev_idx);
  TORCH_CHECK(step_idx.is_cuda() && step_idx.get_device() == dev_idx,
              "step_idx must reside on CUDA device ", dev_idx);
  TORCH_CHECK(std::isfinite(gamma0) && gamma0 >= 0.0, "gamma0 must be finite and >= 0");
  TORCH_CHECK(std::isfinite(gamma_min) && gamma_min >= 0.0, "gamma_min must be finite and >= 0");
  TORCH_CHECK(std::isfinite(noise_scale) && std::isfinite(step_scale),
              "noise_scale and step_scale must be finite");
  TORCH_CHECK(gamma_policy == AFM_EDM_GAMMA_CURRENT || gamma_policy == AFM_EDM_GAMMA_NEXT,
              "gamma_policy must be 0 (CURRENT) or 1 (NEXT)");
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  TORCH_CHECK(sigma_sched.dim() == 1 && sigma_sched.numel() >= 2, "sigma_sched must have length >= 2");
  TORCH_CHECK(x_denoised.sizes() == x.sizes(), "x_denoised shape must match x");
  at::Tensor x_f = x.to(at::kFloat).contiguous();
  at::Tensor xd_f = x_denoised.to(at::kFloat).contiguous();
  at::Tensor noise_f;
  const float* noise_ptr = nullptr;
  if (noise.defined() && noise.numel() > 0) {
    TORCH_CHECK(noise.is_cuda() && noise.get_device() == dev_idx,
                "noise must reside on CUDA device ", dev_idx);
    TORCH_CHECK(noise.numel() == x_f.numel(), "noise numel must match x");
    noise_f = noise.to(at::kFloat).contiguous();
    noise_ptr = noise_f.data_ptr<float>();
  }
  at::Tensor sched_f = sigma_sched.to(at::kFloat).contiguous();
  at::Tensor step_u = step_idx.to(at::kInt).reshape({1}).contiguous();
  at::Tensor x_hat = at::empty(x_f.sizes(), x_f.options());
  at::Tensor out = at::empty(x_f.sizes(), x_f.options());

  const uint32_t arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  const uint32_t num_steps = static_cast<uint32_t>(sched_f.numel() - 1);
  void* stream = current_stream_ptr(dev_idx);

  AfmPfDiffEdmStepArgsV2 pre_v2{};
  pre_v2.base.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfDiffEdmStepArgsV2));
  pre_v2.base.arch_id = arch_id;
  pre_v2.base.num_elems = static_cast<uint64_t>(x_f.numel());
  pre_v2.base.num_steps = num_steps;
  pre_v2.base.phase = 0u;  // AFM_DIFF_EDM_PRE_NOISE
  pre_v2.base.noise_scale = noise_ptr ? static_cast<float>(noise_scale) : 0.0f;
  pre_v2.base.step_scale = static_cast<float>(step_scale);
  pre_v2.base.step_idx_ptr = reinterpret_cast<uint32_t*>(step_u.data_ptr<int32_t>());
  pre_v2.base.sigmas = sched_f.data_ptr<float>();
  pre_v2.base.x_a = x_f.data_ptr<float>();
  pre_v2.base.x_out = x_hat.data_ptr<float>();
  pre_v2.noise = noise_ptr;
  pre_v2.gamma0 = static_cast<float>(gamma0);
  pre_v2.gamma_min = static_cast<float>(gamma_min);
  pre_v2.gamma_policy = static_cast<uint32_t>(gamma_policy);
  int32_t rc = afm_pf_diff_edm_step_update(
      reinterpret_cast<const AfmPfDiffEdmStepArgs*>(&pre_v2), stream);
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_diff_edm_step_update (PRE_NOISE) failed with status ", rc);

  AfmPfDiffEdmStepArgsV2 post_v2 = pre_v2;
  post_v2.base.phase = 1u;  // AFM_DIFF_EDM_POST_EULER
  post_v2.base.x_a = x_hat.data_ptr<float>();
  post_v2.base.x_b = xd_f.data_ptr<float>();
  post_v2.base.x_out = out.data_ptr<float>();
  rc = afm_pf_diff_edm_step_update(
      reinterpret_cast<const AfmPfDiffEdmStepArgs*>(&post_v2), stream);
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_diff_edm_step_update (POST_EULER) failed with status ", rc);
  return out;
#else
  (void)x; (void)x_denoised; (void)noise; (void)sigma_sched; (void)step_idx;
  (void)gamma0; (void)gamma_min; (void)noise_scale; (void)step_scale; (void)gamma_policy;
  TORCH_CHECK(
      false,
      "afm_pf_diff_edm_step_update unavailable in this build (requires Wave 11 core ABI)");
  return at::Tensor{};
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_diff_edm_pre_v2(
    const at::Tensor& x,
    const at::Tensor& noise,
    const at::Tensor& sigma_sched,
    const at::Tensor& step_idx,
    const at::Tensor& aug_rot,
    const at::Tensor& aug_trans,
    const at::Tensor& atom_weights,
    double gamma0 = 0.8,
    double gamma_min = 1.0,
    double noise_scale = 1.003,
    int64_t gamma_policy = 0,
    bool center = false,
    double sigma_data = 0.0,
    int64_t seed_k0 = 0,
    int64_t seed_k1 = 0) {
#if defined(AFM_TORCH_HAS_CUDA) && defined(AFM_EDM_PRE_VALID_MASK)
  check_api_version();
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  const int64_t dev_idx = x.get_device();
  TORCH_CHECK(sigma_sched.is_cuda() && sigma_sched.get_device() == dev_idx,
              "sigma_sched must reside on CUDA device ", dev_idx);
  TORCH_CHECK(step_idx.is_cuda() && step_idx.get_device() == dev_idx,
              "step_idx must reside on CUDA device ", dev_idx);
  TORCH_CHECK(std::isfinite(gamma0) && gamma0 >= 0.0, "gamma0 must be finite and >= 0");
  TORCH_CHECK(std::isfinite(gamma_min) && gamma_min >= 0.0, "gamma_min must be finite and >= 0");
  TORCH_CHECK(std::isfinite(noise_scale) && noise_scale >= 0.0,
              "noise_scale must be finite and >= 0");
  TORCH_CHECK(std::isfinite(sigma_data) && sigma_data >= 0.0,
              "sigma_data must be finite and >= 0");
  TORCH_CHECK(gamma_policy == AFM_EDM_GAMMA_CURRENT || gamma_policy == AFM_EDM_GAMMA_NEXT,
              "gamma_policy must be 0 (CURRENT) or 1 (NEXT)");
  TORCH_CHECK(sigma_sched.dim() == 1 && sigma_sched.numel() >= 2, "sigma_sched must have length >= 2");
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));

  at::Tensor x_f = x.to(at::kFloat).contiguous();
  at::Tensor noise_f;
  const float* noise_ptr = nullptr;
  if (noise.defined() && noise.numel() > 0) {
    TORCH_CHECK(noise.is_cuda() && noise.get_device() == dev_idx,
                "noise must reside on CUDA device ", dev_idx);
    TORCH_CHECK(noise.numel() == x_f.numel(), "noise numel must match x");
    noise_f = noise.to(at::kFloat).contiguous();
    noise_ptr = noise_f.data_ptr<float>();
  }
  const bool has_rot = aug_rot.defined() && aug_rot.numel() > 0;
  const bool has_trans = aug_trans.defined() && aug_trans.numel() > 0;
  const bool has_se3 = center || has_rot || has_trans;
  uint32_t bsz = 0u, n_atoms = 0u;
  at::Tensor rot_f, trans_f, w_f;
  const float* rot_ptr = nullptr;
  const float* trans_ptr = nullptr;
  const float* w_ptr = nullptr;
  if (has_se3) {
    const bool squeezed = (x_f.dim() == 2);
    TORCH_CHECK(squeezed || x_f.dim() == 3, "x must have shape [N, 3] or [B, N, 3] for SE(3) aug/center");
    TORCH_CHECK(x_f.size(-1) == 3, "x last dim must be 3 for SE(3) aug/center");
    bsz = static_cast<uint32_t>(squeezed ? 1 : x_f.size(0));
    n_atoms = static_cast<uint32_t>(squeezed ? x_f.size(0) : x_f.size(1));
    if (has_rot) {
      TORCH_CHECK(aug_rot.is_cuda() && aug_rot.get_device() == dev_idx,
                  "aug_rot must reside on CUDA device ", dev_idx);
      rot_f = aug_rot.to(at::kFloat);
      if (rot_f.dim() == 2) {
        TORCH_CHECK(rot_f.size(0) == 3 && rot_f.size(1) == 3, "aug_rot must have shape [3, 3] or [B, 3, 3]");
        rot_f = (bsz > 1u) ? rot_f.unsqueeze(0).expand({bsz, 3, 3}).contiguous() : rot_f.contiguous();
      } else {
        TORCH_CHECK(rot_f.dim() == 3 && rot_f.size(0) == bsz && rot_f.size(1) == 3 && rot_f.size(2) == 3,
                    "aug_rot must have shape [B, 3, 3]");
        rot_f = rot_f.contiguous();
      }
      rot_ptr = rot_f.data_ptr<float>();
    }
    if (has_trans) {
      TORCH_CHECK(aug_trans.is_cuda() && aug_trans.get_device() == dev_idx,
                  "aug_trans must reside on CUDA device ", dev_idx);
      trans_f = aug_trans.to(at::kFloat);
      if (trans_f.dim() == 1) {
        TORCH_CHECK(trans_f.size(0) == 3, "aug_trans must have shape [3] or [B, 3]");
        trans_f = (bsz > 1u) ? trans_f.unsqueeze(0).expand({bsz, 3}).contiguous() : trans_f.contiguous();
      } else {
        TORCH_CHECK(trans_f.dim() == 2 && trans_f.size(0) == bsz && trans_f.size(1) == 3,
                    "aug_trans must have shape [B, 3]");
        trans_f = trans_f.contiguous();
      }
      trans_ptr = trans_f.data_ptr<float>();
    }
    if (atom_weights.defined() && atom_weights.numel() > 0) {
      TORCH_CHECK(atom_weights.is_cuda() && atom_weights.get_device() == dev_idx,
                  "atom_weights must reside on CUDA device ", dev_idx);
      w_f = atom_weights.to(at::kFloat);
      if (w_f.dim() == 1) {
        TORCH_CHECK(w_f.size(0) == n_atoms, "atom_weights length must match N_atoms");
        w_f = (bsz > 1u) ? w_f.unsqueeze(0).expand({bsz, n_atoms}).contiguous() : w_f.contiguous();
      } else {
        TORCH_CHECK(w_f.dim() == 2 && w_f.size(0) == bsz && w_f.size(1) == n_atoms,
                    "atom_weights must have shape [B, N_atoms]");
        w_f = w_f.contiguous();
      }
      w_ptr = w_f.data_ptr<float>();
    }
  }
  at::Tensor sched_f = sigma_sched.to(at::kFloat).contiguous();
  at::Tensor step_u = step_idx.to(at::kInt).reshape({1}).contiguous();
  at::Tensor x_aug = at::empty(x_f.sizes(), x_f.options());
  const bool scale_cin = (sigma_data > 0.0);
  at::Tensor x_noisy_in = at::empty(x_f.sizes(), x_f.options());
  at::Tensor t_hat = at::empty({1}, x_f.options());

  AfmPfDiffEdmPreV2Args args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfDiffEdmPreV2Args));
  args.arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  args.num_elems = static_cast<uint64_t>(x_f.numel());
  args.num_steps = static_cast<uint32_t>(sched_f.numel() - 1);
  args.seed_k0 = static_cast<uint32_t>(static_cast<uint64_t>(seed_k0) & 0xFFFFFFFFULL);
  args.seed_k1 = static_cast<uint32_t>(static_cast<uint64_t>(seed_k1) & 0xFFFFFFFFULL);
  args.noise_scale = noise_ptr ? static_cast<float>(noise_scale) : 0.0f;
  args.gamma0 = static_cast<float>(gamma0);
  args.gamma_min = static_cast<float>(gamma_min);
  args.gamma_policy = static_cast<uint32_t>(gamma_policy);
  args.B = bsz;
  args.N_atoms = n_atoms;
  args.flags = (center ? AFM_EDM_PRE_CENTER : 0u) | (scale_cin ? AFM_EDM_PRE_SCALE_C_IN : 0u);
  args.sigma_data = static_cast<float>(sigma_data);
  args.step_idx_ptr = reinterpret_cast<uint32_t*>(step_u.data_ptr<int32_t>());
  args.sigmas = sched_f.data_ptr<float>();
  args.x_in = x_f.data_ptr<float>();
  args.noise = noise_ptr;
  args.aug_rot = rot_ptr;
  args.aug_trans = trans_ptr;
  args.atom_weights = w_ptr;
  args.x_aug_out = x_aug.data_ptr<float>();
  args.x_noisy_in_out = x_noisy_in.data_ptr<float>();
  args.t_hat_out = t_hat.data_ptr<float>();
  const int32_t rc = afm_pf_diff_edm_pre_v2(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_diff_edm_pre_v2 failed with status ", rc);
  return {x_noisy_in, x_aug, t_hat};
#else
  (void)x; (void)noise; (void)sigma_sched; (void)step_idx; (void)aug_rot; (void)aug_trans;
  (void)atom_weights; (void)gamma0; (void)gamma_min; (void)noise_scale; (void)gamma_policy;
  (void)center; (void)sigma_data; (void)seed_k0; (void)seed_k1;
  TORCH_CHECK(
      false,
      "afm_pf_diff_edm_pre_v2 unavailable in this build (requires Wave 13 core ABI)");
  return {at::Tensor{}, at::Tensor{}, at::Tensor{}};
#endif
}

at::Tensor py_diff_edm_post_v2(
    const at::Tensor& x_aug,
    const at::Tensor& x_denoised,
    const at::Tensor& sigma_sched,
    const at::Tensor& step_idx,
    const at::Tensor& align_weights,
    double gamma0 = 0.8,
    double gamma_min = 1.0,
    double step_scale = 1.5,
    int64_t gamma_policy = 0,
    bool do_kabsch = false) {
#if defined(AFM_TORCH_HAS_CUDA) && defined(AFM_EDM_POST_VALID_MASK)
  check_api_version();
  TORCH_CHECK(x_aug.is_cuda(), "x_aug must be a CUDA tensor");
  const int64_t dev_idx = x_aug.get_device();
  TORCH_CHECK(x_denoised.is_cuda() && x_denoised.get_device() == dev_idx,
              "x_denoised must reside on CUDA device ", dev_idx);
  TORCH_CHECK(sigma_sched.is_cuda() && sigma_sched.get_device() == dev_idx,
              "sigma_sched must reside on CUDA device ", dev_idx);
  TORCH_CHECK(step_idx.is_cuda() && step_idx.get_device() == dev_idx,
              "step_idx must reside on CUDA device ", dev_idx);
  TORCH_CHECK(x_denoised.sizes() == x_aug.sizes(), "x_denoised shape must match x_aug");
  TORCH_CHECK(sigma_sched.dim() == 1 && sigma_sched.numel() >= 2, "sigma_sched must have length >= 2");
  TORCH_CHECK(std::isfinite(gamma0) && gamma0 >= 0.0, "gamma0 must be finite and >= 0");
  TORCH_CHECK(std::isfinite(gamma_min) && gamma_min >= 0.0, "gamma_min must be finite and >= 0");
  TORCH_CHECK(std::isfinite(step_scale), "step_scale must be finite");
  TORCH_CHECK(gamma_policy == AFM_EDM_GAMMA_CURRENT || gamma_policy == AFM_EDM_GAMMA_NEXT,
              "gamma_policy must be 0 (CURRENT) or 1 (NEXT)");
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));

  at::Tensor xa_f = x_aug.to(at::kFloat).contiguous();
  at::Tensor xd_f = x_denoised.to(at::kFloat).contiguous();
  uint32_t bsz = 0u, n_atoms = 0u;
  at::Tensor w_f, aligned_ws;
  const float* w_ptr = nullptr;
  float* aligned_ptr = nullptr;
  if (do_kabsch) {
    const bool squeezed = (xa_f.dim() == 2);
    TORCH_CHECK(squeezed || xa_f.dim() == 3, "x_aug must have shape [N, 3] or [B, N, 3] when do_kabsch=True");
    TORCH_CHECK(xa_f.size(-1) == 3, "x_aug last dim must be 3 when do_kabsch=True");
    bsz = static_cast<uint32_t>(squeezed ? 1 : xa_f.size(0));
    n_atoms = static_cast<uint32_t>(squeezed ? xa_f.size(0) : xa_f.size(1));
    if (align_weights.defined() && align_weights.numel() > 0) {
      TORCH_CHECK(align_weights.is_cuda() && align_weights.get_device() == dev_idx,
                  "align_weights must reside on CUDA device ", dev_idx);
      w_f = align_weights.to(at::kFloat);
      if (w_f.dim() == 1) {
        TORCH_CHECK(w_f.size(0) == n_atoms, "align_weights length must match N_atoms");
        w_f = (bsz > 1u) ? w_f.unsqueeze(0).expand({bsz, n_atoms}).contiguous() : w_f.contiguous();
      } else {
        TORCH_CHECK(w_f.dim() == 2 && w_f.size(0) == bsz && w_f.size(1) == n_atoms,
                    "align_weights must have shape [B, N_atoms]");
        w_f = w_f.contiguous();
      }
      w_ptr = w_f.data_ptr<float>();
    }
    aligned_ws = at::empty(xa_f.sizes(), xa_f.options());
    aligned_ptr = aligned_ws.data_ptr<float>();
  }
  at::Tensor sched_f = sigma_sched.to(at::kFloat).contiguous();
  at::Tensor step_u = step_idx.to(at::kInt).reshape({1}).contiguous();
  at::Tensor out = at::empty(xa_f.sizes(), xa_f.options());

  AfmPfDiffEdmPostV2Args args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfDiffEdmPostV2Args));
  args.arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  args.num_elems = static_cast<uint64_t>(xa_f.numel());
  args.num_steps = static_cast<uint32_t>(sched_f.numel() - 1);
  args.gamma_policy = static_cast<uint32_t>(gamma_policy);
  args.step_scale = static_cast<float>(step_scale);
  args.gamma0 = static_cast<float>(gamma0);
  args.gamma_min = static_cast<float>(gamma_min);
  args.B = bsz;
  args.N_atoms = n_atoms;
  args.flags = do_kabsch ? AFM_EDM_POST_KABSCH : 0u;
  args.step_idx_ptr = reinterpret_cast<uint32_t*>(step_u.data_ptr<int32_t>());
  args.sigmas = sched_f.data_ptr<float>();
  args.x_aug = xa_f.data_ptr<float>();
  args.x_denoised = xd_f.data_ptr<float>();
  args.align_weights = w_ptr;
  args.x_aligned_ws = aligned_ptr;
  args.x_out = out.data_ptr<float>();
  const int32_t rc = afm_pf_diff_edm_post_v2(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_diff_edm_post_v2 failed with status ", rc);
  return out;
#else
  (void)x_aug; (void)x_denoised; (void)sigma_sched; (void)step_idx; (void)align_weights;
  (void)gamma0; (void)gamma_min; (void)step_scale; (void)gamma_policy; (void)do_kabsch;
  TORCH_CHECK(
      false,
      "afm_pf_diff_edm_post_v2 unavailable in this build (requires Wave 13 core ABI)");
  return at::Tensor{};
#endif
}

// ---------------------------------------------------------------------------
// Wave 12 Track A C-ABI v2.3 bridge wrappers
// ---------------------------------------------------------------------------

int64_t py_pf_capabilities_v2() {
#ifdef AFM_TORCH_HAS_CUDA
  return static_cast<int64_t>(afm_pf_capabilities_v2());
#else
  return 0;
#endif
}

inline uint32_t checked_u32_arg(int64_t v, const char* name) {
  TORCH_CHECK(
      v >= 0 && v <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
      name, " out of uint32 range: ", v);
  return static_cast<uint32_t>(v);
}

inline AfmPfAtomSpecV2 parse_atom_spec_v2(const std::vector<int64_t>& spec_vec) {
  TORCH_CHECK(
      spec_vec.size() == 13,
      "AtomSpecV2 expects 13 ints: [kind, arch, B, N, T, H, D, C, S, F, op_flags, io_flags, rope_width], got ",
      spec_vec.size());
  AfmPfAtomSpecV2 sp{};
  sp.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfAtomSpecV2));
  sp.version = AFM_PF_EXT_V2;
  sp.kind = checked_u32_arg(spec_vec[0], "kind");
  sp.arch_id = checked_u32_arg(spec_vec[1], "arch_id");
  sp.B = checked_u32_arg(spec_vec[2], "B");
  sp.N = checked_u32_arg(spec_vec[3], "N");
  sp.T = checked_u32_arg(spec_vec[4], "T");
  sp.H = checked_u32_arg(spec_vec[5], "H");
  sp.D = checked_u32_arg(spec_vec[6], "D");
  sp.C = checked_u32_arg(spec_vec[7], "C");
  sp.S = checked_u32_arg(spec_vec[8], "S");
  sp.F = checked_u32_arg(spec_vec[9], "F");
  TORCH_CHECK(spec_vec[10] >= 0, "op_flags must be non-negative, got ", spec_vec[10]);
  sp.op_flags = static_cast<uint64_t>(spec_vec[10]);
  sp.io_flags = checked_u32_arg(spec_vec[11], "io_flags");
  sp.rope_width = checked_u32_arg(spec_vec[12], "rope_width");
  return sp;
}

at::Tensor py_bias_projection_pack_v2(
    const py::list& weights,
    int64_t num_blocks,
    int64_t c_z,
    int64_t h_s,
    int64_t norm_kind,
    int64_t flags,
    double eps,
    int64_t generation) {
  check_api_version();
  TORCH_CHECK(num_blocks >= 1 && num_blocks <= static_cast<int64_t>(AFM_PF_MAX_BLOCKS),
              "num_blocks out of range");
  TORCH_CHECK(c_z > 0, "c_z must be > 0");
  TORCH_CHECK(h_s >= 1 && h_s <= 64, "h_s must be in [1, 64]");
  TORCH_CHECK(norm_kind >= AFM_PF_NORM_LN && norm_kind <= AFM_PF_NORM_IDENTITY,
              "norm_kind out of range");
  TORCH_CHECK(flags >= 0 && (static_cast<uint64_t>(flags) & ~AFM_PF_ZP_VALID_MASK) == 0ULL,
              "flags contains invalid AFM_PF_ZP_* bits");
  TORCH_CHECK(std::isfinite(eps) && eps > 0.0, "eps must be finite and > 0");
  TORCH_CHECK(generation >= 0, "generation must be >= 0");
  TORCH_CHECK(static_cast<int64_t>(weights.size()) == num_blocks,
              "weights length must equal num_blocks=", num_blocks);
  TORCH_CHECK(!weights.empty(), "weights must be non-empty");
  const py::dict d0 = weights[0].cast<py::dict>();
  TORCH_CHECK(d0.contains("z_proj_w") && !d0["z_proj_w"].is_none(),
              "weights[0] missing required key 'z_proj_w'");
  const at::Tensor w0 = d0["z_proj_w"].cast<at::Tensor>();
  TORCH_CHECK(w0.is_cuda(), "z_proj_w must be a CUDA tensor");
  const int64_t dev_idx = w0.get_device();

#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  AfmPfBiasProjectionV2 desc{};
  desc.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBiasProjectionV2));
  desc.version = AFM_PF_EXT_V2;
  desc.arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  desc.num_blocks = static_cast<uint32_t>(num_blocks);
  desc.C_z = static_cast<uint32_t>(c_z);
  desc.H_s = static_cast<uint32_t>(h_s);
  desc.flags = static_cast<uint32_t>(flags);
  desc.norm_kind = static_cast<uint32_t>(norm_kind);
  desc.eps_z = static_cast<float>(eps);
  desc.generation = static_cast<uint64_t>(generation);
  uint64_t block_stride = 0ULL;
  uint64_t proj_bytes = 0ULL;
  int32_t rc = afm_pf_bias_projection_bytes_v2(&desc, &block_stride, &proj_bytes);
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_bias_projection_bytes_v2 failed with status ", rc);

  at::Tensor slab = alloc_aligned_u8(w0.options().dtype(at::kByte), proj_bytes);
  const bool need_s = (desc.flags & AFM_PF_ZP_SCALE) != 0u;
  const bool need_b = (desc.flags & AFM_PF_ZP_OFFSET) != 0u;
  const bool need_pb = (desc.flags & AFM_PF_ZP_PROJ_BIAS) != 0u;
  void* stream = current_stream_ptr(dev_idx);

  for (int64_t i = 0; i < num_blocks; ++i) {
    const py::dict di = weights[static_cast<size_t>(i)].cast<py::dict>();
    TORCH_CHECK(di.contains("z_proj_w") && !di["z_proj_w"].is_none(),
                "weights[", i, "] missing required 'z_proj_w'");
    at::Tensor zw = di["z_proj_w"].cast<at::Tensor>();
    const void* zw_ptr = checked_bf16_2d(zw, h_s, c_z, "z_proj_w", dev_idx);
    at::Tensor ls_t, lb_t, pb_t;
    const float* ls_ptr = nullptr;
    const float* lb_ptr = nullptr;
    const float* pb_ptr = nullptr;
    if (need_s) {
      TORCH_CHECK(di.contains("ln_z_s") && !di["ln_z_s"].is_none(),
                  "weights[", i, "] missing required 'ln_z_s'");
      ls_t = di["ln_z_s"].cast<at::Tensor>();
      ls_ptr = checked_f32_1d(ls_t, c_z, "ln_z_s", dev_idx);
    }
    if (need_b) {
      TORCH_CHECK(di.contains("ln_z_b") && !di["ln_z_b"].is_none(),
                  "weights[", i, "] missing required 'ln_z_b'");
      lb_t = di["ln_z_b"].cast<at::Tensor>();
      lb_ptr = checked_f32_1d(lb_t, c_z, "ln_z_b", dev_idx);
    }
    if (need_pb) {
      TORCH_CHECK(di.contains("z_proj_b") && !di["z_proj_b"].is_none(),
                  "weights[", i, "] missing required 'z_proj_b'");
      pb_t = di["z_proj_b"].cast<at::Tensor>();
      pb_ptr = checked_f32_1d(pb_t, h_s, "z_proj_b", dev_idx);
    }
    AfmPfBiasProjPackArgsV2 pa{};
    pa.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBiasProjPackArgsV2));
    pa.blk_idx = static_cast<uint32_t>(i);
    pa.desc = &desc;
    pa.ln_z_s = ls_ptr;
    pa.ln_z_b = lb_ptr;
    pa.z_proj_w = zw_ptr;
    pa.z_proj_b = pb_ptr;
    pa.out_slab = slab.data_ptr();
    pa.out_slab_bytes = static_cast<uint64_t>(slab.numel());
    rc = afm_pf_bias_projection_pack_v2(&pa, stream);
    TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_bias_projection_pack_v2 failed with status ", rc);
  }
  return slab;
#else
  (void)dev_idx;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return at::Tensor{};
#endif
}

std::tuple<at::Tensor, at::Tensor> py_diff_precompute_biases_v2(
    const at::Tensor& z,
    const c10::optional<at::Tensor>& projection_slab,
    const c10::optional<at::Tensor>& extra_bias,
    const c10::optional<at::Tensor>& seq_mask,
    const c10::optional<at::Tensor>& pair_mask,
    int64_t num_blocks,
    int64_t h_s,
    int64_t c_z,
    int64_t source_layout,
    int64_t flags,
    double eps,
    bool use_e4m3,
    int64_t norm_kind = 0,
    double mask_bias = -1e9) {
#ifdef AFM_TORCH_HAS_CUDA
  check_api_version();
  TORCH_CHECK(z.is_cuda(), "z must be a CUDA tensor");
  const int64_t dev_idx = z.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  check_cuda_bf16(z, "z", dev_idx);
  TORCH_CHECK(num_blocks >= 1 && num_blocks <= static_cast<int64_t>(AFM_PF_MAX_BLOCKS),
              "num_blocks out of range");
  TORCH_CHECK(h_s >= 1 && h_s <= 64, "h_s must be in [1, 64]");
  TORCH_CHECK(source_layout == 0 || source_layout == 1 || source_layout == 2,
              "source_layout must be 0, 1, or 2");
  TORCH_CHECK(norm_kind >= AFM_PF_NORM_LN && norm_kind <= AFM_PF_NORM_IDENTITY,
              "norm_kind out of range");
  TORCH_CHECK(std::isfinite(eps) && eps > 0.0, "eps must be finite and > 0");
  TORCH_CHECK(std::isfinite(mask_bias), "mask_bias must be finite");

  at::Tensor z_in = z;
  int64_t seq_len = 0;
  if (source_layout == 0) {
    TORCH_CHECK(c_z > 0, "c_z must be > 0 for source_layout==0");
    if (z.dim() == 4) {
      TORCH_CHECK(z.size(0) == 1, "4D z must have batch 1");
      z_in = z[0];
    }
    TORCH_CHECK(
        z_in.dim() == 3 && z_in.size(0) == z_in.size(1) && z_in.size(2) == c_z,
        "z must have shape [L, L, C_z] or [1, L, L, C_z]");
    seq_len = z_in.size(0);
  } else if (source_layout == 1) {
    if (z.dim() == 4) {
      TORCH_CHECK(z.size(0) == 1, "4D packed bias must have batch 1");
      z_in = z[0];
    }
    TORCH_CHECK(
        z_in.dim() == 3 && z_in.size(0) == z_in.size(1) && z_in.size(2) == num_blocks * h_s,
        "packed bias must have shape [L, L, T*H]");
    seq_len = z_in.size(0);
  } else {
    TORCH_CHECK(
        z_in.dim() == 4 && z_in.size(0) == num_blocks && z_in.size(1) == h_s &&
            z_in.size(2) == z_in.size(3),
        "packed bias mode 2 must have shape [T, H, L, L]");
    seq_len = z_in.size(2);
  }
  TORCH_CHECK(seq_len >= 1 && seq_len <= static_cast<int64_t>(AFM_PF_MAX_L),
              "seq_len out of range");

  AfmPfBiasProjectionV2 desc{};
  at::Tensor proj_t;
  const uint32_t arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  if (source_layout == 0) {
    TORCH_CHECK(
        flags >= 0 && (static_cast<uint64_t>(flags) & ~AFM_PF_ZP_VALID_MASK) == 0ULL,
        "flags contains invalid AFM_PF_ZP_* bits");
    TORCH_CHECK(
        projection_slab.has_value() && projection_slab->defined() && projection_slab->numel() > 0,
        "projection_slab is required for source_layout==0");
    proj_t = *projection_slab;
    check_cuda_u8_aligned(proj_t, "projection_slab", dev_idx, /*check_align=*/true);
    desc.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBiasProjectionV2));
    desc.version = AFM_PF_EXT_V2;
    desc.arch_id = arch_id;
    desc.num_blocks = static_cast<uint32_t>(num_blocks);
    desc.C_z = static_cast<uint32_t>(c_z);
    desc.H_s = static_cast<uint32_t>(h_s);
    desc.flags = static_cast<uint32_t>(flags);
    desc.norm_kind = static_cast<uint32_t>(norm_kind);
    desc.eps_z = static_cast<float>(eps);
    uint64_t block_stride = 0ULL;
    uint64_t proj_bytes = 0ULL;
    const int32_t brc = afm_pf_bias_projection_bytes_v2(&desc, &block_stride, &proj_bytes);
    TORCH_CHECK(brc == AFM_PF_OK, "afm_pf_bias_projection_bytes_v2 failed with status ", brc);
    TORCH_CHECK(static_cast<uint64_t>(proj_t.numel()) >= proj_bytes,
                "projection_slab too small: need ", proj_bytes, ", got ", proj_t.numel());
    desc.projection = proj_t.data_ptr();
    desc.projection_bytes = static_cast<uint64_t>(proj_t.numel());
    desc.block_stride = block_stride;
  }

  at::Tensor extra_t;
  uint8_t extra_is_bf16 = 0u;
  if (extra_bias.has_value() && extra_bias->defined() && extra_bias->numel() > 0) {
    extra_t = *extra_bias;
    TORCH_CHECK(extra_t.is_cuda() && extra_t.get_device() == dev_idx,
                "extra_bias must reside on CUDA device ", dev_idx);
    TORCH_CHECK(extra_t.dim() == 2 && extra_t.size(0) == seq_len && extra_t.size(1) == seq_len,
                "extra_bias must have shape [L, L]");
    TORCH_CHECK(extra_t.scalar_type() == at::kBFloat16 || extra_t.scalar_type() == at::kFloat,
                "extra_bias must be BF16 or FP32");
    extra_t = extra_t.contiguous();
    extra_is_bf16 = (extra_t.scalar_type() == at::kBFloat16) ? 1u : 0u;
  }
  at::Tensor sm_u8;
  if (seq_mask.has_value() && seq_mask->defined() && seq_mask->numel() > 0) {
    TORCH_CHECK(
        seq_mask->dim() == 1 || (seq_mask->dim() == 2 && seq_mask->size(0) == 1),
        "seq_mask must have shape [L] or [1, L]");
    TORCH_CHECK(seq_mask->size(-1) == seq_len, "seq_mask length must match L");
    sm_u8 = ensure_u8_mask(*seq_mask, "seq_mask", dev_idx).reshape({seq_len});
  }
  at::Tensor pm_u8;
  if (pair_mask.has_value() && pair_mask->defined() && pair_mask->numel() > 0) {
    TORCH_CHECK(
        pair_mask->dim() == 2 || (pair_mask->dim() == 3 && pair_mask->size(0) == 1),
        "pair_mask must have shape [L, L] or [1, L, L]");
    TORCH_CHECK(
        pair_mask->size(-2) == seq_len && pair_mask->size(-1) == seq_len,
        "pair_mask shape must match [L, L]");
    pm_u8 = ensure_u8_mask(*pair_mask, "pair_mask", dev_idx).reshape({seq_len, seq_len});
  }

  const bool has_mask = sm_u8.defined() || pm_u8.defined();
  const bool eff_use_e4m3 = use_e4m3 && !has_mask;
  const at::TensorOptions opts = z_in.options();
  at::Tensor bias_out = at::empty(
      {num_blocks, h_s, seq_len, seq_len},
      opts.dtype(eff_use_e4m3 ? at::kFloat8_e4m3fn : at::kBFloat16));
  at::Tensor scales_out = eff_use_e4m3
                              ? at::empty({num_blocks, h_s}, opts.dtype(at::kFloat))
                              : at::empty({0}, opts.dtype(at::kFloat));
  const bool has_extras = extra_t.defined() || has_mask;
  uint64_t scratch_b = 0ULL;
  if (eff_use_e4m3) {
    if (source_layout == 1) {
      scratch_b = static_cast<uint64_t>(num_blocks) * static_cast<uint64_t>(h_s) *
                  static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(seq_len) * 2ULL;
    } else if (source_layout == 0 || has_extras) {
      scratch_b = static_cast<uint64_t>(h_s) *
                  static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(seq_len) * 2ULL;
    }
  }
  at::Tensor bf16_scratch = alloc_aligned_u8(opts.dtype(at::kByte), scratch_b);

  AfmPfDiffPrecomputeBiasArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfDiffPrecomputeBiasArgs));
  args.arch_id = arch_id;
  args.num_blocks = static_cast<uint32_t>(num_blocks);
  args.L = static_cast<uint32_t>(seq_len);
  args.C_z = (source_layout == 0) ? static_cast<uint32_t>(c_z) : 0u;
  args.H_s = static_cast<uint32_t>(h_s);
  args.norm_z_kind = static_cast<uint8_t>(norm_kind);
  args.norm_z_scale = (flags & AFM_PF_ZP_SCALE) ? 1u : 0u;
  args.norm_z_offset = (flags & AFM_PF_ZP_OFFSET) ? 1u : 0u;
  args.out_is_e4m3 = eff_use_e4m3 ? 1u : 0u;
  args.src_layout_mode = static_cast<uint8_t>(source_layout);
  args.extra_bias_is_bf16 = extra_is_bf16;
  args.eps_z = static_cast<float>(eps);
  args.mask_bias = static_cast<float>(mask_bias);
  args.z_in = (source_layout == 0) ? z_in.data_ptr() : nullptr;
  args.packed_bias_in = (source_layout != 0) ? z_in.data_ptr() : nullptr;
  args.extra_attn_bias = extra_t.defined() ? extra_t.data_ptr() : nullptr;
  args.seq_mask_u8 = sm_u8.defined() ? sm_u8.data_ptr<uint8_t>() : nullptr;
  args.pair_mask_2d_u8 = pm_u8.defined() ? pm_u8.data_ptr<uint8_t>() : nullptr;
  args.all_pair_bias_out = bias_out.data_ptr();
  args.scales_out = eff_use_e4m3 ? scales_out.data_ptr<float>() : nullptr;
  args.bf16_scratch = (scratch_b > 0ULL) ? bf16_scratch.data_ptr() : nullptr;
  args.bf16_scratch_bytes = scratch_b;

  const int32_t rc = afm_pf_diff_precompute_biases_v2(
      (source_layout == 0) ? &desc : nullptr, &args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_diff_precompute_biases_v2 failed with status ", rc);
  return {bias_out, scales_out};
#else
  (void)z; (void)projection_slab; (void)extra_bias; (void)seq_mask; (void)pair_mask;
  (void)num_blocks; (void)h_s; (void)c_z; (void)source_layout; (void)flags;
  (void)eps; (void)use_e4m3; (void)norm_kind; (void)mask_bias;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<int64_t, int64_t, int64_t, std::vector<int64_t>> py_atom_query_v2(
    const std::vector<int64_t>& spec_vec) {
  const AfmPfAtomSpecV2 spec = parse_atom_spec_v2(spec_vec);
  const AfmPfAtomLayoutV2 lay = query_atom_v2_layout_checked(spec);
  std::vector<int64_t> offs(40);
  for (size_t i = 0; i < 40; ++i) {
    offs[i] = static_cast<int64_t>(lay.off[i]);
  }
  return {
      static_cast<int64_t>(lay.block_stride),
      static_cast<int64_t>(lay.slab_bytes),
      static_cast<int64_t>(lay.scratch_bytes),
      std::move(offs),
  };
}

at::Tensor py_atom_fwd_v2(
    const at::Tensor& x,
    const at::Tensor& cond,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& rope_cos,
    const c10::optional<at::Tensor>& rope_sin,
    const c10::optional<at::Tensor>& mask,
    const c10::optional<at::Tensor>& q_start,
    const c10::optional<at::Tensor>& k_start,
    const at::Tensor& slab,
    const at::Tensor& scratch,
    const at::Tensor& cublas_ws,
    const std::vector<int64_t>& spec_vec,
    double eps_a,
    double eps_s,
    double eps_qk,
    double eps_post,
    double scale,
    double mask_bias = -1e9) {
#ifdef AFM_TORCH_HAS_CUDA
  check_api_version();
  const AfmPfAtomSpecV2 spec = parse_atom_spec_v2(spec_vec);
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  const int64_t dev_idx = x.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  check_cuda_bf16(x, "x", dev_idx);
  check_cuda_bf16(cond, "cond", dev_idx);
  check_cuda_u8_aligned(slab, "slab", dev_idx, /*check_align=*/true);
  check_cuda_u8_aligned(scratch, "scratch", dev_idx, /*check_align=*/true);
  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);

  const AfmPfAtomLayoutV2 lay = query_atom_v2_layout_checked(spec);
  TORCH_CHECK(static_cast<uint64_t>(slab.numel()) >= lay.slab_bytes,
              "slab too small: need ", lay.slab_bytes, ", got ", slab.numel());
  TORCH_CHECK(static_cast<uint64_t>(scratch.numel()) >= lay.scratch_bytes,
              "scratch too small: need ", lay.scratch_bytes, ", got ", scratch.numel());
  TORCH_CHECK(static_cast<uint64_t>(cublas_ws.numel()) >= static_cast<uint64_t>(AFM_PF_CUBLAS_WS_BYTES),
              "cublas_ws too small");

  auto tensor_nbytes = [](const at::Tensor& t) -> uint64_t {
    return (t.defined() && t.numel() > 0) ? static_cast<uint64_t>(t.numel()) * static_cast<uint64_t>(t.element_size()) : 0ULL;
  };
  at::Tensor bias_t, cos_t, sin_t, mask_t, qs_t, ks_t;
  if (bias.has_value() && bias->defined() && bias->numel() > 0) {
    bias_t = *bias;
    check_cuda_bf16(bias_t, "bias", dev_idx);
  }
  const bool has_cos = rope_cos.has_value() && rope_cos->defined() && rope_cos->numel() > 0;
  const bool has_sin = rope_sin.has_value() && rope_sin->defined() && rope_sin->numel() > 0;
  TORCH_CHECK(has_cos == has_sin, "rope_cos and rope_sin must both be provided or both empty");
  if (has_cos) {
    cos_t = *rope_cos;
    sin_t = *rope_sin;
    TORCH_CHECK(cos_t.is_cuda() && sin_t.is_cuda() &&
                    cos_t.get_device() == dev_idx && sin_t.get_device() == dev_idx,
                "rope_cos/rope_sin must reside on CUDA device ", dev_idx);
    TORCH_CHECK(cos_t.is_contiguous() && sin_t.is_contiguous(),
                "rope_cos/rope_sin must be contiguous");
    TORCH_CHECK(cos_t.sizes() == sin_t.sizes() && cos_t.scalar_type() == sin_t.scalar_type(),
                "rope_cos and rope_sin shapes/dtypes must match");
    TORCH_CHECK(cos_t.scalar_type() == at::kFloat || cos_t.scalar_type() == at::kBFloat16,
                "rope_cos/rope_sin must be FP32 or BF16");
  }
  if (mask.has_value() && mask->defined() && mask->numel() > 0) {
    mask_t = ensure_u8_mask(*mask, "mask", dev_idx);
  }
  if (q_start.has_value() && q_start->defined() && q_start->numel() > 0) {
    qs_t = *q_start;
    check_cuda_dtype(qs_t, at::kInt, "q_start", dev_idx);
  }
  if (k_start.has_value() && k_start->defined() && k_start->numel() > 0) {
    ks_t = *k_start;
    check_cuda_dtype(ks_t, at::kInt, "k_start", dev_idx);
  }

  at::Tensor out = at::empty(x.sizes(), x.options());
  AfmPfAtomCallV2 call{};
  call.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfAtomCallV2));
  call.version = AFM_PF_EXT_V2;
  call.spec = spec;
  call.eps_a = static_cast<float>(eps_a);
  call.eps_s = static_cast<float>(eps_s);
  call.eps_qk = static_cast<float>(eps_qk);
  call.eps_post = static_cast<float>(eps_post);
  call.scale = static_cast<float>(scale);
  call.mask_bias = static_cast<float>(mask_bias);
  call.x = x.data_ptr();
  call.cond = cond.data_ptr();
  call.bias = bias_t.defined() ? bias_t.data_ptr() : nullptr;
  call.rope_cos = cos_t.defined() ? cos_t.data_ptr() : nullptr;
  call.rope_sin = sin_t.defined() ? sin_t.data_ptr() : nullptr;
  call.slab = slab.data_ptr();
  call.mask = mask_t.defined() ? mask_t.data_ptr<uint8_t>() : nullptr;
  call.q_start = qs_t.defined() ? qs_t.data_ptr<int32_t>() : nullptr;
  call.k_start = ks_t.defined() ? ks_t.data_ptr<int32_t>() : nullptr;
  call.out = out.data_ptr();
  call.scratch = scratch.data_ptr();
  call.cublas_ws = cublas_ws.data_ptr();
  call.nbytes[0] = tensor_nbytes(x);
  call.nbytes[1] = tensor_nbytes(cond);
  call.nbytes[2] = tensor_nbytes(bias_t);
  call.nbytes[3] = tensor_nbytes(cos_t);
  call.nbytes[4] = tensor_nbytes(sin_t);
  call.nbytes[5] = tensor_nbytes(slab);
  call.nbytes[6] = tensor_nbytes(mask_t);
  call.nbytes[7] = tensor_nbytes(qs_t);
  call.nbytes[8] = tensor_nbytes(ks_t);
  call.nbytes[9] = tensor_nbytes(out);
  call.nbytes[10] = tensor_nbytes(scratch);
  call.nbytes[11] = tensor_nbytes(cublas_ws);

  const int32_t rc = afm_pf_atom_fwd_v2(&call, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_atom_fwd_v2 failed with status ", rc);
  return out;
#else
  (void)x; (void)cond; (void)bias; (void)rope_cos; (void)rope_sin; (void)mask;
  (void)q_start; (void)k_start; (void)slab; (void)scratch; (void)cublas_ws;
  (void)spec_vec; (void)eps_a; (void)eps_s; (void)eps_qk; (void)eps_post;
  (void)scale; (void)mask_bias;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return at::Tensor{};
#endif
}

at::Tensor py_boltzgen_cond_trans_fwd_f32(
    const at::Tensor& a_in,
    const at::Tensor& s_cond,
    const at::Tensor& adaln_s_ln_s,
    const at::Tensor& adaln_scale_w,
    const at::Tensor& adaln_scale_b,
    const at::Tensor& adaln_bias_w,
    const at::Tensor& w_swish,
    const at::Tensor& w_ab,
    const at::Tensor& w_ba,
    const at::Tensor& og_w,
    const at::Tensor& og_b,
    const at::Tensor& res_in,
    const at::Tensor& post_ln_s,
    const at::Tensor& post_ln_b,
    const at::Tensor& cublas_ws,
    double eps_a = 1e-5,
    double eps_s = 1e-5,
    double eps_post = 1e-5) {
  check_api_version();
  TORCH_CHECK(a_in.is_cuda() && a_in.dim() >= 2, "a_in must be >=2D CUDA [..., C_a]");
  const int64_t dev_idx = a_in.get_device();
  check_cuda_dtype(a_in, at::kFloat, "a_in", dev_idx);
  TORCH_CHECK(s_cond.dim() >= 2, "s_cond must be >=2D CUDA [..., C_cond]");
  check_cuda_dtype(s_cond, at::kFloat, "s_cond", dev_idx);
  const int64_t c_a = a_in.size(-1);
  const int64_t c_cond = s_cond.size(-1);
  TORCH_CHECK(c_a > 0 && c_cond > 0, "C_a and C_cond must be > 0");
  TORCH_CHECK(
      s_cond.dim() == a_in.dim() &&
          s_cond.sizes().slice(0, s_cond.dim() - 1) == a_in.sizes().slice(0, a_in.dim() - 1),
      "s_cond token shape must match a_in token shape");
  const int64_t n_tok = a_in.numel() / c_a;
  TORCH_CHECK(n_tok > 0, "a_in must contain at least 1 token");
  TORCH_CHECK(std::isfinite(eps_a) && eps_a > 0.0, "eps_a must be finite and > 0");
  TORCH_CHECK(std::isfinite(eps_s) && eps_s > 0.0, "eps_s must be finite and > 0");
  TORCH_CHECK(std::isfinite(eps_post) && eps_post > 0.0, "eps_post must be finite and > 0");
  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);

  TORCH_CHECK(w_ab.dim() == 2 && w_ab.size(0) > 0, "w_ab must be 2D [H, C_a] with H > 0");
  const int64_t h_dim = w_ab.size(0);
  auto check_f32_2d = [&](const at::Tensor& t, int64_t r, int64_t c, const char* nm) {
    check_cuda_dtype(t, at::kFloat, nm, dev_idx);
    check_shape_2d(t, r, c, nm);
  };
  check_f32_2d(w_ab, h_dim, c_a, "w_ab");
  const float* adaln_s_ln_s_ptr = checked_f32_1d(adaln_s_ln_s, c_cond, "adaln_s_ln_s", dev_idx);
  check_f32_2d(adaln_scale_w, c_a, c_cond, "adaln_scale_w");
  const float* adaln_scale_b_ptr = checked_f32_1d(adaln_scale_b, c_a, "adaln_scale_b", dev_idx);
  check_f32_2d(adaln_bias_w, c_a, c_cond, "adaln_bias_w");
  check_f32_2d(w_swish, 2 * h_dim, c_a, "w_swish");
  check_f32_2d(w_ba, c_a, h_dim, "w_ba");
  check_f32_2d(og_w, c_a, c_cond, "og_w");
  const float* og_b_ptr = checked_f32_1d(og_b, c_a, "og_b", dev_idx);
  const bool has_res_in = is_present(res_in);
  if (has_res_in) {
    check_cuda_dtype(res_in, at::kFloat, "res_in", dev_idx);
    TORCH_CHECK(res_in.sizes() == a_in.sizes(), "res_in shape must match a_in");
  }
  const bool has_post_ln = is_present(post_ln_s);
  const bool has_post_ln_b = is_present(post_ln_b);
  TORCH_CHECK(!has_post_ln_b || has_post_ln, "post_ln_b requires post_ln_s");
  const float* post_ln_s_ptr = has_post_ln ? checked_f32_1d(post_ln_s, c_a, "post_ln_s", dev_idx) : nullptr;
  const float* post_ln_b_ptr = has_post_ln_b ? checked_f32_1d(post_ln_b, c_a, "post_ln_b", dev_idx) : nullptr;

#ifdef AFM_TORCH_HAS_CUDA
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  AfmPfBoltzGenCondTransConfig cfg{};
  cfg.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBoltzGenCondTransConfig));
  cfg.arch_id = resolve_arch_id(0, /*has_dev=*/true, dev_idx);
  cfg.num_tokens = static_cast<uint64_t>(n_tok);
  cfg.C_a = static_cast<uint32_t>(c_a);
  cfg.C_cond = static_cast<uint32_t>(c_cond);
  cfg.H = static_cast<uint32_t>(h_dim);
  cfg.has_post_ln = has_post_ln ? 1u : 0u;
  cfg.eps_a = static_cast<float>(eps_a);
  cfg.eps_s = static_cast<float>(eps_s);
  cfg.eps_post = static_cast<float>(eps_post);
  AfmPfBoltzGenSizes sz{};
  sz.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBoltzGenSizes));
  const int32_t qrc = afm_pf_boltzgen_cond_trans_f32_query_sizes(&cfg, &sz);
  TORCH_CHECK(qrc == AFM_PF_OK && sz.status == AFM_PF_OK,
              "afm_pf_boltzgen_cond_trans_f32_query_sizes failed with status ", qrc);
  TORCH_CHECK(static_cast<uint64_t>(cublas_ws.numel()) >= sz.cublas_ws_bytes,
              "cublas_ws too small");
  at::Tensor a_out = at::empty_like(a_in);
  at::Tensor scratch = alloc_aligned_u8(a_in.options().dtype(at::kByte), sz.scratch_bytes);
  TORCH_CHECK(static_cast<uint64_t>(scratch.numel()) >= sz.scratch_bytes,
              "boltzgen cond_trans_f32 scratch allocation too small");

  AfmPfBoltzGenCondTransArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfBoltzGenCondTransArgs));
  args.cfg = cfg;
  args.adaln_s_ln_s = adaln_s_ln_s_ptr;
  args.adaln_scale_w = adaln_scale_w.data_ptr();
  args.adaln_scale_b = adaln_scale_b_ptr;
  args.adaln_bias_w = adaln_bias_w.data_ptr();
  args.w_swish = w_swish.data_ptr();
  args.w_ab = w_ab.data_ptr();
  args.w_ba = w_ba.data_ptr();
  args.og_w = og_w.data_ptr();
  args.og_b = og_b_ptr;
  args.post_ln_s = post_ln_s_ptr;
  args.post_ln_b = post_ln_b_ptr;
  args.a_in = a_in.data_ptr();
  args.s_cond = s_cond.data_ptr();
  args.res_in = has_res_in ? res_in.data_ptr() : nullptr;
  args.a_out = a_out.data_ptr();
  args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
  args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
  args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
  const int32_t rc = afm_pf_boltzgen_cond_trans_f32_fwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_PF_OK, "afm_pf_boltzgen_cond_trans_f32_fwd failed with status ", rc);
  return a_out;
#else
  (void)adaln_s_ln_s_ptr; (void)adaln_scale_b_ptr; (void)og_b_ptr;
  (void)post_ln_s_ptr; (void)post_ln_b_ptr; (void)has_res_in;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return at::Tensor{};
#endif
}

// ---------------------------------------------------------------------------
// Wave 12 Track C MPNN bridge wrappers (C-ABI afm_mpnn_*)
// ---------------------------------------------------------------------------

[[maybe_unused]] inline AfmMpnnConfig make_mpnn_config(
    int64_t bsz,
    int64_t seq_len,
    int64_t k_neighbors,
    int64_t sample_mode,
    int64_t flags,
    double scale,
    double eps,
    int64_t arch_id,
    bool has_dev,
    int64_t dev_idx) {
  TORCH_CHECK(bsz >= 1 && bsz <= static_cast<int64_t>(AFM_MPNN_MAX_BATCH), "MPNN B out of range");
  TORCH_CHECK(seq_len >= 1 && seq_len <= static_cast<int64_t>(AFM_MPNN_MAX_L), "MPNN L out of range");
  TORCH_CHECK(k_neighbors >= 1 && k_neighbors <= static_cast<int64_t>(AFM_MPNN_MAX_K),
              "MPNN K out of range");
  TORCH_CHECK(sample_mode >= AFM_MPNN_SAMPLE_MODE_LIGAND &&
                  sample_mode <= AFM_MPNN_SAMPLE_MODE_JAX_GUMBEL,
              "MPNN sample_mode out of range");
  TORCH_CHECK(flags >= 0 && (static_cast<uint64_t>(flags) & ~AFM_MPNN_FLAG_VALID_MASK) == 0ULL,
              "MPNN flags contain invalid bits");
  TORCH_CHECK(std::isfinite(scale) && scale > 0.0, "MPNN scale must be finite and > 0");
  TORCH_CHECK(std::isfinite(eps) && eps > 0.0, "MPNN eps must be finite and > 0");
  AfmMpnnConfig cfg{};
  cfg.struct_bytes = static_cast<uint32_t>(sizeof(AfmMpnnConfig));
  cfg.version = AFM_MPNN_API_VERSION;
  cfg.arch_id = (arch_id > 0) ? checked_u32_arg(arch_id, "arch_id")
                              : (has_dev ? resolve_arch_id(0, true, dev_idx) : 0u);
  cfg.B = static_cast<uint32_t>(bsz);
  cfg.L = static_cast<uint32_t>(seq_len);
  cfg.K = static_cast<uint32_t>(std::min<int64_t>(k_neighbors, seq_len));
  cfg.C = AFM_MPNN_C;
  cfg.num_enc = AFM_MPNN_NUM_ENC;
  cfg.num_dec = AFM_MPNN_NUM_DEC;
  cfg.num_rbf = AFM_MPNN_NUM_RBF;
  cfg.vocab = AFM_MPNN_VOCAB;
  cfg.sample_mode = static_cast<uint32_t>(sample_mode);
  cfg.scale = static_cast<float>(scale);
  cfg.eps = static_cast<float>(eps);
  cfg.flags = static_cast<uint64_t>(flags);
  return cfg;
}

[[maybe_unused]] inline AfmMpnnConfig parse_mpnn_config_vec(const std::vector<int64_t>& cfg_vec) {
  TORCH_CHECK(
      cfg_vec.size() == 5 || cfg_vec.size() == 6,
      "MPNN config_vec expects 5 ints [B, L, K, sample_mode, flags] or 6 ints [arch_id, B, L, K, sample_mode, flags]");
  if (cfg_vec.size() == 5) {
    return make_mpnn_config(cfg_vec[0], cfg_vec[1], cfg_vec[2], cfg_vec[3], cfg_vec[4], 30.0, 1e-5, 0, false, 0);
  }
  return make_mpnn_config(cfg_vec[1], cfg_vec[2], cfg_vec[3], cfg_vec[4], cfg_vec[5], 30.0, 1e-5, cfg_vec[0], false, 0);
}

std::vector<int64_t> py_mpnn_query_sizes(const std::vector<int64_t>& cfg_vec) {
#ifdef AFM_TORCH_HAS_CUDA
  const AfmMpnnConfig cfg = parse_mpnn_config_vec(cfg_vec);
  uint64_t slab_bytes = 0ULL;
  uint64_t ws_bytes = 0ULL;
  const int32_t rc = afm_mpnn_query_sizes(&cfg, &slab_bytes, &ws_bytes);
  TORCH_CHECK(rc == AFM_MPNN_OK, "afm_mpnn_query_sizes failed with status ", rc);
  return {static_cast<int64_t>(slab_bytes), static_cast<int64_t>(ws_bytes)};
#else
  (void)cfg_vec;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::vector<int64_t> py_mpnn_slab_offsets(const std::vector<int64_t>& cfg_vec) {
#ifdef AFM_TORCH_HAS_CUDA
  const AfmMpnnConfig cfg = parse_mpnn_config_vec(cfg_vec);
  AfmMpnnSlabOffsets off{};
  off.struct_bytes = static_cast<uint32_t>(sizeof(AfmMpnnSlabOffsets));
  const int32_t rc = afm_mpnn_slab_offsets(&cfg, &off);
  TORCH_CHECK(rc == AFM_MPNN_OK, "afm_mpnn_slab_offsets failed with status ", rc);
  std::vector<int64_t> out;
  out.reserve(140);
  out.push_back(static_cast<int64_t>(off.slab_bytes));
  out.push_back(static_cast<int64_t>(off.is_bf16));
  out.push_back(static_cast<int64_t>(off.pos_lut));
  out.push_back(static_cast<int64_t>(off.edge_embed_w));
  out.push_back(static_cast<int64_t>(off.norm_edges_w));
  out.push_back(static_cast<int64_t>(off.norm_edges_b));
  out.push_back(static_cast<int64_t>(off.w_e_w));
  out.push_back(static_cast<int64_t>(off.w_e_b));
  out.push_back(static_cast<int64_t>(off.w_s));
  for (uint32_t i = 0; i < AFM_MPNN_NUM_ENC; ++i) {
    const auto& e = off.enc[i];
    out.push_back(static_cast<int64_t>(e.w1_self_w));
    out.push_back(static_cast<int64_t>(e.w1_edge_w));
    out.push_back(static_cast<int64_t>(e.w1_nbr_w));
    out.push_back(static_cast<int64_t>(e.b1));
    out.push_back(static_cast<int64_t>(e.w2_w));
    out.push_back(static_cast<int64_t>(e.b2));
    out.push_back(static_cast<int64_t>(e.w3_w));
    out.push_back(static_cast<int64_t>(e.b3));
    out.push_back(static_cast<int64_t>(e.norm1_w));
    out.push_back(static_cast<int64_t>(e.norm1_b));
    out.push_back(static_cast<int64_t>(e.dense_in_w));
    out.push_back(static_cast<int64_t>(e.dense_in_b));
    out.push_back(static_cast<int64_t>(e.dense_out_w));
    out.push_back(static_cast<int64_t>(e.dense_out_b));
    out.push_back(static_cast<int64_t>(e.norm2_w));
    out.push_back(static_cast<int64_t>(e.norm2_b));
    out.push_back(static_cast<int64_t>(e.w11_self_w));
    out.push_back(static_cast<int64_t>(e.w11_edge_w));
    out.push_back(static_cast<int64_t>(e.w11_nbr_w));
    out.push_back(static_cast<int64_t>(e.b11));
    out.push_back(static_cast<int64_t>(e.w12_w));
    out.push_back(static_cast<int64_t>(e.b12));
    out.push_back(static_cast<int64_t>(e.w13_w));
    out.push_back(static_cast<int64_t>(e.b13));
    out.push_back(static_cast<int64_t>(e.norm3_w));
    out.push_back(static_cast<int64_t>(e.norm3_b));
  }
  for (uint32_t i = 0; i < AFM_MPNN_NUM_DEC; ++i) {
    const auto& d = off.dec[i];
    out.push_back(static_cast<int64_t>(d.w1_vi_w));
    out.push_back(static_cast<int64_t>(d.w1_e_w));
    out.push_back(static_cast<int64_t>(d.w1_vj_w));
    out.push_back(static_cast<int64_t>(d.b1));
    out.push_back(static_cast<int64_t>(d.l_s));
    out.push_back(static_cast<int64_t>(d.w2_w));
    out.push_back(static_cast<int64_t>(d.b2));
    out.push_back(static_cast<int64_t>(d.w3_w));
    out.push_back(static_cast<int64_t>(d.b3));
    out.push_back(static_cast<int64_t>(d.norm1_w));
    out.push_back(static_cast<int64_t>(d.norm1_b));
    out.push_back(static_cast<int64_t>(d.dense_in_w));
    out.push_back(static_cast<int64_t>(d.dense_in_b));
    out.push_back(static_cast<int64_t>(d.dense_out_w));
    out.push_back(static_cast<int64_t>(d.dense_out_b));
    out.push_back(static_cast<int64_t>(d.norm2_w));
    out.push_back(static_cast<int64_t>(d.norm2_b));
  }
  out.push_back(static_cast<int64_t>(off.w_out_w));
  out.push_back(static_cast<int64_t>(off.w_out_b));
  return out;
#else
  (void)cfg_vec;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_mpnn_encode_fwd(
    const at::Tensor& slab,
    const at::Tensor& X_backbone,
    const at::Tensor& mask,
    const at::Tensor& residue_idx,
    const at::Tensor& chain_labels,
    int64_t k_neighbors,
    int64_t flags,
    double scale = 30.0,
    double eps = 1e-5) {
#ifdef AFM_TORCH_HAS_CUDA
  TORCH_CHECK(X_backbone.is_cuda() && X_backbone.dim() == 4 &&
                  X_backbone.size(2) == 4 && X_backbone.size(3) == 3,
              "X_backbone must be CUDA [G, L, 4, 3]");
  const int64_t dev_idx = X_backbone.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const int64_t gsz = X_backbone.size(0);
  const int64_t seq_len = X_backbone.size(1);
  const uint64_t u_flags = static_cast<uint64_t>(flags) & ~AFM_MPNN_FLAG_SHARED_GRAPH;
  const AfmMpnnConfig cfg = make_mpnn_config(
      gsz, seq_len, k_neighbors, AFM_MPNN_SAMPLE_MODE_LIGAND, static_cast<int64_t>(u_flags),
      scale, eps, 0, true, dev_idx);
  const int64_t k_eff = static_cast<int64_t>(cfg.K);
  check_cuda_u8_aligned(slab, "slab", dev_idx, /*check_align=*/true);
  check_cuda_dtype(X_backbone, at::kFloat, "X_backbone", dev_idx);
  check_cuda_dtype(mask, at::kFloat, "mask", dev_idx);
  check_cuda_dtype(residue_idx, at::kInt, "residue_idx", dev_idx);
  check_cuda_dtype(chain_labels, at::kInt, "chain_labels", dev_idx);
  TORCH_CHECK(mask.dim() == 2 && mask.size(0) == gsz && mask.size(1) == seq_len,
              "mask shape must be [G, L]");
  TORCH_CHECK(residue_idx.sizes() == mask.sizes() && chain_labels.sizes() == mask.sizes(),
              "residue_idx and chain_labels shapes must match [G, L]");

  uint64_t slab_bytes = 0ULL, ws_bytes = 0ULL;
  int32_t rc = afm_mpnn_query_sizes(&cfg, &slab_bytes, &ws_bytes);
  TORCH_CHECK(rc == AFM_MPNN_OK, "afm_mpnn_query_sizes failed with status ", rc);
  TORCH_CHECK(static_cast<uint64_t>(slab.numel()) >= slab_bytes,
              "MPNN slab too small: need ", slab_bytes, ", got ", slab.numel());

  const bool is_bf16 = (cfg.flags & AFM_MPNN_FLAG_FAST_BF16) != 0ULL;
  const at::ScalarType act_dt = is_bf16 ? at::kBFloat16 : at::kFloat;
  const at::TensorOptions act_opts = X_backbone.options().dtype(act_dt);
  at::Tensor h_v = at::empty({gsz, seq_len, static_cast<int64_t>(AFM_MPNN_C)}, act_opts);
  at::Tensor h_e = at::empty({gsz, seq_len, k_eff, static_cast<int64_t>(AFM_MPNN_C)}, act_opts);
  at::Tensor e_idx = at::empty({gsz, seq_len, k_eff}, X_backbone.options().dtype(at::kInt));
  at::Tensor ws = alloc_aligned_u8(X_backbone.options().dtype(at::kByte), ws_bytes);
  rc = afm_mpnn_encode_fwd(
      current_stream_ptr(dev_idx),
      &cfg,
      slab.data_ptr(),
      X_backbone.data_ptr<float>(),
      mask.data_ptr<float>(),
      residue_idx.data_ptr<int32_t>(),
      chain_labels.data_ptr<int32_t>(),
      h_v.data_ptr(),
      h_e.data_ptr(),
      e_idx.data_ptr<int32_t>(),
      ws.data_ptr());
  TORCH_CHECK(rc == AFM_MPNN_OK, "afm_mpnn_encode_fwd failed with status ", rc);
  return {h_v, h_e, e_idx};
#else
  (void)slab; (void)X_backbone; (void)mask; (void)residue_idx; (void)chain_labels;
  (void)k_neighbors; (void)flags; (void)scale; (void)eps;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

struct MpnnOptInputs {
  at::Tensor decoding_order;
  at::Tensor bias_per_res;
  at::Tensor temperature_per_res;
  at::Tensor omit_mask;
  at::Tensor group_offsets;
  at::Tensor group_nodes;
  at::Tensor group_weights;
  at::Tensor ext_noise;
  uint32_t num_groups = 0u;
};

#ifdef AFM_TORCH_HAS_CUDA
inline MpnnOptInputs validate_mpnn_sample_optionals(
    const AfmMpnnConfig& cfg,
    int64_t dev_idx,
    const c10::optional<at::Tensor>& decoding_order,
    const c10::optional<at::Tensor>& bias_per_res,
    const c10::optional<at::Tensor>& temperature_per_res,
    const c10::optional<at::Tensor>& omit_mask,
    const c10::optional<at::Tensor>& group_offsets,
    const c10::optional<at::Tensor>& group_nodes,
    const c10::optional<at::Tensor>& group_weights,
    const c10::optional<at::Tensor>& external_u_or_gumbel) {
  const int64_t bsz = static_cast<int64_t>(cfg.B);
  const int64_t seq_len = static_cast<int64_t>(cfg.L);
  const bool tie_groups = (cfg.flags & AFM_MPNN_FLAG_TIE_GROUPS) != 0ULL;
  const bool ext_noise = (cfg.flags & AFM_MPNN_FLAG_EXTERNAL_NOISE) != 0ULL;
  MpnnOptInputs out;
  if (decoding_order.has_value() && decoding_order->defined() && decoding_order->numel() > 0) {
    out.decoding_order = *decoding_order;
    check_cuda_dtype(out.decoding_order, at::kInt, "decoding_order", dev_idx);
    check_shape_2d(out.decoding_order, bsz, seq_len, "decoding_order");
  } else {
    TORCH_CHECK(tie_groups, "decoding_order is required unless TIE_GROUPS is set");
  }
  if (bias_per_res.has_value() && bias_per_res->defined() && bias_per_res->numel() > 0) {
    out.bias_per_res = *bias_per_res;
    check_cuda_dtype(out.bias_per_res, at::kFloat, "bias_per_res", dev_idx);
    TORCH_CHECK(
        out.bias_per_res.dim() == 3 && out.bias_per_res.size(0) == bsz &&
            out.bias_per_res.size(1) == seq_len &&
            out.bias_per_res.size(2) == static_cast<int64_t>(AFM_MPNN_VOCAB),
        "bias_per_res must have shape [B, L, 21]");
  }
  if (temperature_per_res.has_value() && temperature_per_res->defined() &&
      temperature_per_res->numel() > 0) {
    out.temperature_per_res = *temperature_per_res;
    check_cuda_dtype(out.temperature_per_res, at::kFloat, "temperature_per_res", dev_idx);
    check_shape_2d(out.temperature_per_res, bsz, seq_len, "temperature_per_res");
  }
  if (omit_mask.has_value() && omit_mask->defined() && omit_mask->numel() > 0) {
    out.omit_mask = *omit_mask;
    check_cuda_dtype(out.omit_mask, at::kByte, "omit_mask", dev_idx);
    TORCH_CHECK(
        out.omit_mask.dim() == 3 && out.omit_mask.size(0) == bsz &&
            out.omit_mask.size(1) == seq_len &&
            out.omit_mask.size(2) == static_cast<int64_t>(AFM_MPNN_VOCAB),
        "omit_mask must have shape [B, L, 21]");
  }
  if (tie_groups) {
    TORCH_CHECK(
        group_offsets.has_value() && group_offsets->defined() && group_offsets->numel() >= 2 &&
            group_nodes.has_value() && group_nodes->defined() && group_nodes->numel() > 0,
        "TIE_GROUPS requires non-empty group_offsets and group_nodes");
    out.group_offsets = *group_offsets;
    out.group_nodes = *group_nodes;
    check_cuda_dtype(out.group_offsets, at::kInt, "group_offsets", dev_idx);
    check_cuda_dtype(out.group_nodes, at::kInt, "group_nodes", dev_idx);
    const int64_t ng = out.group_offsets.size(0) - 1;
    TORCH_CHECK(out.group_offsets.dim() == 1 && ng >= 1 && ng <= seq_len,
                "group_offsets must have shape [num_groups + 1] with 1 <= num_groups <= L");
    check_shape_1d(out.group_nodes, seq_len, "group_nodes");
    out.num_groups = static_cast<uint32_t>(ng);
    if (group_weights.has_value() && group_weights->defined() && group_weights->numel() > 0) {
      out.group_weights = *group_weights;
      check_cuda_dtype(out.group_weights, at::kFloat, "group_weights", dev_idx);
      check_shape_1d(out.group_weights, seq_len, "group_weights");
    }
  }
  if (ext_noise) {
    TORCH_CHECK(
        external_u_or_gumbel.has_value() && external_u_or_gumbel->defined() &&
            external_u_or_gumbel->numel() > 0,
        "EXTERNAL_NOISE requires non-empty external_u_or_gumbel");
    out.ext_noise = *external_u_or_gumbel;
    check_cuda_dtype(out.ext_noise, at::kFloat, "external_u_or_gumbel", dev_idx);
    TORCH_CHECK(
        out.ext_noise.dim() == 3 && out.ext_noise.size(0) == bsz &&
            out.ext_noise.size(1) == seq_len &&
            out.ext_noise.size(2) == static_cast<int64_t>(AFM_MPNN_VOCAB),
        "external_u_or_gumbel must have shape [B, L, 21]");
  }
  return out;
}
#endif

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_mpnn_decode_sample_fwd(
    const at::Tensor& slab,
    const at::Tensor& h_V_enc,
    const at::Tensor& h_E_enc,
    const at::Tensor& E_idx,
    const at::Tensor& mask,
    const at::Tensor& chain_mask,
    const at::Tensor& S_true,
    const c10::optional<at::Tensor>& decoding_order,
    const c10::optional<at::Tensor>& bias_per_res,
    const c10::optional<at::Tensor>& temperature_per_res,
    const c10::optional<at::Tensor>& omit_mask,
    const c10::optional<at::Tensor>& group_offsets,
    const c10::optional<at::Tensor>& group_nodes,
    const c10::optional<at::Tensor>& group_weights,
    const c10::optional<at::Tensor>& external_u_or_gumbel,
    uint64_t seed,
    uint64_t rng_offset,
    int64_t sample_mode,
    int64_t flags,
    double scale = 30.0,
    double eps = 1e-5) {
#ifdef AFM_TORCH_HAS_CUDA
  TORCH_CHECK(S_true.is_cuda() && S_true.dim() == 2, "S_true must be CUDA [B, L]");
  const int64_t dev_idx = S_true.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const int64_t bsz = S_true.size(0);
  const int64_t seq_len = S_true.size(1);
  TORCH_CHECK(E_idx.dim() == 3, "E_idx must be [G, L, K]");
  const int64_t gsz = E_idx.size(0);
  const int64_t k_eff = E_idx.size(2);
  const AfmMpnnConfig cfg = make_mpnn_config(
      bsz, seq_len, k_eff, sample_mode, flags, scale, eps, 0, true, dev_idx);
  const int64_t expected_g = ((cfg.flags & AFM_MPNN_FLAG_SHARED_GRAPH) != 0ULL) ? 1 : bsz;
  TORCH_CHECK(gsz == expected_g && E_idx.size(1) == seq_len,
              "E_idx shape must be [G, L, K] with G=", expected_g);
  const bool is_bf16 = (cfg.flags & AFM_MPNN_FLAG_FAST_BF16) != 0ULL;
  const at::ScalarType act_dt = is_bf16 ? at::kBFloat16 : at::kFloat;
  check_cuda_u8_aligned(slab, "slab", dev_idx, /*check_align=*/true);
  check_cuda_dtype(h_V_enc, act_dt, "h_V_enc", dev_idx);
  check_cuda_dtype(h_E_enc, act_dt, "h_E_enc", dev_idx);
  check_cuda_dtype(E_idx, at::kInt, "E_idx", dev_idx);
  check_cuda_dtype(mask, at::kFloat, "mask", dev_idx);
  check_cuda_dtype(chain_mask, at::kFloat, "chain_mask", dev_idx);
  check_cuda_dtype(S_true, at::kInt, "S_true", dev_idx);
  TORCH_CHECK(h_V_enc.dim() == 3 && h_V_enc.size(0) == gsz &&
                  h_V_enc.size(1) == seq_len && h_V_enc.size(2) == static_cast<int64_t>(AFM_MPNN_C),
              "h_V_enc must have shape [G, L, 128]");
  TORCH_CHECK(h_E_enc.dim() == 4 && h_E_enc.size(0) == gsz &&
                  h_E_enc.size(1) == seq_len && h_E_enc.size(2) == k_eff &&
                  h_E_enc.size(3) == static_cast<int64_t>(AFM_MPNN_C),
              "h_E_enc must have shape [G, L, K, 128]");
  check_shape_2d(mask, gsz, seq_len, "mask");
  check_shape_2d(chain_mask, bsz, seq_len, "chain_mask");
  const MpnnOptInputs opt = validate_mpnn_sample_optionals(
      cfg, dev_idx, decoding_order, bias_per_res, temperature_per_res, omit_mask,
      group_offsets, group_nodes, group_weights, external_u_or_gumbel);

  uint64_t slab_bytes = 0ULL, ws_bytes = 0ULL;
  int32_t rc = afm_mpnn_query_sizes(&cfg, &slab_bytes, &ws_bytes);
  TORCH_CHECK(rc == AFM_MPNN_OK, "afm_mpnn_query_sizes failed with status ", rc);
  TORCH_CHECK(static_cast<uint64_t>(slab.numel()) >= slab_bytes,
              "MPNN slab too small: need ", slab_bytes, ", got ", slab.numel());

  const bool ret_p = (cfg.flags & AFM_MPNN_FLAG_RETURN_PROBS) != 0ULL;
  const bool ret_lp = (cfg.flags & AFM_MPNN_FLAG_RETURN_LOG_PROBS) != 0ULL;
  const at::TensorOptions f_opts = S_true.options().dtype(at::kFloat);
  at::Tensor s_out = at::empty({bsz, seq_len}, S_true.options().dtype(at::kInt));
  at::Tensor probs = ret_p ? at::empty({bsz, seq_len, static_cast<int64_t>(AFM_MPNN_VOCAB)}, f_opts)
                           : at::empty({0}, f_opts);
  at::Tensor log_probs = ret_lp ? at::empty({bsz, seq_len, static_cast<int64_t>(AFM_MPNN_VOCAB)}, f_opts)
                                : at::empty({0}, f_opts);
  at::Tensor ws = alloc_aligned_u8(S_true.options().dtype(at::kByte), ws_bytes);

  rc = afm_mpnn_decode_sample_fwd(
      current_stream_ptr(dev_idx),
      &cfg,
      slab.data_ptr(),
      h_V_enc.data_ptr(),
      h_E_enc.data_ptr(),
      E_idx.data_ptr<int32_t>(),
      mask.data_ptr<float>(),
      chain_mask.data_ptr<float>(),
      S_true.data_ptr<int32_t>(),
      opt.decoding_order.defined() ? opt.decoding_order.data_ptr<int32_t>() : nullptr,
      opt.bias_per_res.defined() ? opt.bias_per_res.data_ptr<float>() : nullptr,
      opt.temperature_per_res.defined() ? opt.temperature_per_res.data_ptr<float>() : nullptr,
      opt.omit_mask.defined() ? opt.omit_mask.data_ptr<uint8_t>() : nullptr,
      opt.num_groups,
      opt.group_offsets.defined() ? opt.group_offsets.data_ptr<int32_t>() : nullptr,
      opt.group_nodes.defined() ? opt.group_nodes.data_ptr<int32_t>() : nullptr,
      opt.group_weights.defined() ? opt.group_weights.data_ptr<float>() : nullptr,
      opt.ext_noise.defined() ? opt.ext_noise.data_ptr<float>() : nullptr,
      seed,
      rng_offset,
      s_out.data_ptr<int32_t>(),
      ret_p ? probs.data_ptr<float>() : nullptr,
      ret_lp ? log_probs.data_ptr<float>() : nullptr,
      ws.data_ptr());
  TORCH_CHECK(rc == AFM_MPNN_OK, "afm_mpnn_decode_sample_fwd failed with status ", rc);
  return {s_out, probs, log_probs};
#else
  (void)slab; (void)h_V_enc; (void)h_E_enc; (void)E_idx; (void)mask;
  (void)chain_mask; (void)S_true; (void)decoding_order; (void)bias_per_res;
  (void)temperature_per_res; (void)omit_mask; (void)group_offsets;
  (void)group_nodes; (void)group_weights; (void)external_u_or_gumbel;
  (void)seed; (void)rng_offset; (void)sample_mode; (void)flags; (void)scale; (void)eps;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_mpnn_sample_fwd(
    const at::Tensor& slab,
    const at::Tensor& X_backbone,
    const at::Tensor& mask,
    const at::Tensor& residue_idx,
    const at::Tensor& chain_labels,
    const at::Tensor& chain_mask,
    const at::Tensor& S_true,
    const c10::optional<at::Tensor>& decoding_order,
    const c10::optional<at::Tensor>& bias_per_res,
    const c10::optional<at::Tensor>& temperature_per_res,
    const c10::optional<at::Tensor>& omit_mask,
    const c10::optional<at::Tensor>& group_offsets,
    const c10::optional<at::Tensor>& group_nodes,
    const c10::optional<at::Tensor>& group_weights,
    const c10::optional<at::Tensor>& external_u_or_gumbel,
    uint64_t seed,
    uint64_t rng_offset,
    int64_t k_neighbors,
    int64_t sample_mode,
    int64_t flags,
    double scale = 30.0,
    double eps = 1e-5) {
#ifdef AFM_TORCH_HAS_CUDA
  TORCH_CHECK(S_true.is_cuda() && S_true.dim() == 2, "S_true must be CUDA [B, L]");
  const int64_t dev_idx = S_true.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const int64_t bsz = S_true.size(0);
  const int64_t seq_len = S_true.size(1);
  const AfmMpnnConfig cfg = make_mpnn_config(
      bsz, seq_len, k_neighbors, sample_mode, flags, scale, eps, 0, true, dev_idx);
  const int64_t expected_g = ((cfg.flags & AFM_MPNN_FLAG_SHARED_GRAPH) != 0ULL) ? 1 : bsz;
  check_cuda_u8_aligned(slab, "slab", dev_idx, /*check_align=*/true);
  check_cuda_dtype(X_backbone, at::kFloat, "X_backbone", dev_idx);
  check_cuda_dtype(mask, at::kFloat, "mask", dev_idx);
  check_cuda_dtype(residue_idx, at::kInt, "residue_idx", dev_idx);
  check_cuda_dtype(chain_labels, at::kInt, "chain_labels", dev_idx);
  check_cuda_dtype(chain_mask, at::kFloat, "chain_mask", dev_idx);
  check_cuda_dtype(S_true, at::kInt, "S_true", dev_idx);
  TORCH_CHECK(
      X_backbone.dim() == 4 && X_backbone.size(0) == expected_g &&
          X_backbone.size(1) == seq_len && X_backbone.size(2) == 4 && X_backbone.size(3) == 3,
      "X_backbone must have shape [G, L, 4, 3] with G=", expected_g);
  check_shape_2d(mask, expected_g, seq_len, "mask");
  check_shape_2d(residue_idx, expected_g, seq_len, "residue_idx");
  check_shape_2d(chain_labels, expected_g, seq_len, "chain_labels");
  check_shape_2d(chain_mask, bsz, seq_len, "chain_mask");
  const MpnnOptInputs opt = validate_mpnn_sample_optionals(
      cfg, dev_idx, decoding_order, bias_per_res, temperature_per_res, omit_mask,
      group_offsets, group_nodes, group_weights, external_u_or_gumbel);

  uint64_t slab_bytes = 0ULL, ws_bytes = 0ULL;
  int32_t rc = afm_mpnn_query_sizes(&cfg, &slab_bytes, &ws_bytes);
  TORCH_CHECK(rc == AFM_MPNN_OK, "afm_mpnn_query_sizes failed with status ", rc);
  TORCH_CHECK(static_cast<uint64_t>(slab.numel()) >= slab_bytes,
              "MPNN slab too small: need ", slab_bytes, ", got ", slab.numel());

  const bool ret_p = (cfg.flags & AFM_MPNN_FLAG_RETURN_PROBS) != 0ULL;
  const bool ret_lp = (cfg.flags & AFM_MPNN_FLAG_RETURN_LOG_PROBS) != 0ULL;
  const at::TensorOptions f_opts = S_true.options().dtype(at::kFloat);
  at::Tensor s_out = at::empty({bsz, seq_len}, S_true.options().dtype(at::kInt));
  at::Tensor probs = ret_p ? at::empty({bsz, seq_len, static_cast<int64_t>(AFM_MPNN_VOCAB)}, f_opts)
                           : at::empty({0}, f_opts);
  at::Tensor log_probs = ret_lp ? at::empty({bsz, seq_len, static_cast<int64_t>(AFM_MPNN_VOCAB)}, f_opts)
                                : at::empty({0}, f_opts);
  at::Tensor ws = alloc_aligned_u8(S_true.options().dtype(at::kByte), ws_bytes);

  rc = afm_mpnn_sample_fwd(
      current_stream_ptr(dev_idx),
      &cfg,
      slab.data_ptr(),
      X_backbone.data_ptr<float>(),
      mask.data_ptr<float>(),
      residue_idx.data_ptr<int32_t>(),
      chain_labels.data_ptr<int32_t>(),
      chain_mask.data_ptr<float>(),
      S_true.data_ptr<int32_t>(),
      opt.decoding_order.defined() ? opt.decoding_order.data_ptr<int32_t>() : nullptr,
      opt.bias_per_res.defined() ? opt.bias_per_res.data_ptr<float>() : nullptr,
      opt.temperature_per_res.defined() ? opt.temperature_per_res.data_ptr<float>() : nullptr,
      opt.omit_mask.defined() ? opt.omit_mask.data_ptr<uint8_t>() : nullptr,
      opt.num_groups,
      opt.group_offsets.defined() ? opt.group_offsets.data_ptr<int32_t>() : nullptr,
      opt.group_nodes.defined() ? opt.group_nodes.data_ptr<int32_t>() : nullptr,
      opt.group_weights.defined() ? opt.group_weights.data_ptr<float>() : nullptr,
      opt.ext_noise.defined() ? opt.ext_noise.data_ptr<float>() : nullptr,
      seed,
      rng_offset,
      s_out.data_ptr<int32_t>(),
      ret_p ? probs.data_ptr<float>() : nullptr,
      ret_lp ? log_probs.data_ptr<float>() : nullptr,
      ws.data_ptr());
  TORCH_CHECK(rc == AFM_MPNN_OK, "afm_mpnn_sample_fwd failed with status ", rc);
  return {s_out, probs, log_probs};
#else
  (void)slab; (void)X_backbone; (void)mask; (void)residue_idx; (void)chain_labels;
  (void)chain_mask; (void)S_true; (void)decoding_order; (void)bias_per_res;
  (void)temperature_per_res; (void)omit_mask; (void)group_offsets;
  (void)group_nodes; (void)group_weights; (void)external_u_or_gumbel;
  (void)seed; (void)rng_offset; (void)k_neighbors; (void)sample_mode; (void)flags;
  (void)scale; (void)eps;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

// ---------------------------------------------------------------------------
// Wave 14 Track W14-I: Parameterized Flash-IPA (afm_ipa_*) bridge
// ---------------------------------------------------------------------------

#ifdef AFM_TORCH_HAS_CUDA
inline bool is_nonempty_opt(const c10::optional<at::Tensor>& opt) {
  return opt.has_value() && opt->defined() && opt->numel() > 0;
}

inline uint32_t flatten_lead_batch_u32(
    const at::Tensor& t,
    int64_t tail_dims,
    const char* name) {
  TORCH_CHECK(t.dim() >= tail_dims, name, " rank must be >= ", tail_dims);
  const int64_t lead_dims = t.dim() - tail_dims;
  uint64_t prod = 1ULL;
  for (int64_t i = 0; i < lead_dims; ++i) {
    const int64_t d = t.size(i);
    TORCH_CHECK(d >= 1, name, " leading dimensions must be >= 1");
    TORCH_CHECK(
        prod <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) /
                    static_cast<uint64_t>(d),
        name,
        " flattened batch size overflows uint32");
    prod *= static_cast<uint64_t>(d);
  }
  return static_cast<uint32_t>(prod);
}

inline bool lead_shapes_match(
    const at::Tensor& a,
    int64_t a_tail,
    const at::Tensor& b,
    int64_t b_tail) {
  if (a.dim() - a_tail != b.dim() - b_tail) return false;
  const int64_t lead = a.dim() - a_tail;
  for (int64_t i = 0; i < lead; ++i) {
    if (a.size(i) != b.size(i)) return false;
  }
  return true;
}

inline std::vector<int64_t> lead_plus_dims(
    const at::Tensor& ref,
    int64_t ref_tail,
    std::initializer_list<int64_t> tail) {
  const int64_t lead = ref.dim() - ref_tail;
  std::vector<int64_t> out;
  out.reserve(static_cast<size_t>(lead) + tail.size());
  for (int64_t i = 0; i < lead; ++i) {
    out.push_back(ref.size(i));
  }
  for (int64_t d : tail) {
    out.push_back(d);
  }
  return out;
}

inline void check_ipa_api_version() {
  const uint32_t got = afm_ipa_api_version();
  TORCH_CHECK(
      got == AFM_IPA_API_VERSION,
      "ariax_formers IPA C-ABI mismatch: expected ",
      AFM_IPA_API_VERSION,
      ", got ",
      got);
}

inline void check_edge_api_version() {
  const uint32_t got = afm_edge_api_version();
  TORCH_CHECK(
      got == AFM_EDGE_API_VERSION,
      "ariax_formers sparse-edge C-ABI mismatch: expected ",
      AFM_EDGE_API_VERSION,
      ", got ",
      got);
}

inline uint32_t parse_edge_reduce_op(const std::string& reduce_op) {
  if (reduce_op == "sum") return static_cast<uint32_t>(AFM_EDGE_REDUCE_SUM);
  if (reduce_op == "mean") return static_cast<uint32_t>(AFM_EDGE_REDUCE_MEAN);
  if (reduce_op == "max") return static_cast<uint32_t>(AFM_EDGE_REDUCE_MAX);
  TORCH_CHECK(false, "Unsupported sparse-edge reduce_op: ", reduce_op);
  return 0u;
}

inline AfmIpaConfigV1 build_ipa_cfg_from_tensors(
    const at::Tensor& q_scalar,
    const at::Tensor& k_scalar,
    const at::Tensor& v_scalar,
    const at::Tensor& q_pts,
    const at::Tensor& k_pts,
    const at::Tensor& v_pts,
    const at::Tensor& rot,
    const at::Tensor& trans,
    const at::Tensor& head_weights,
    const c10::optional<at::Tensor>& pair_bias,
    const c10::optional<at::Tensor>& z,
    const c10::optional<at::Tensor>& mask,
    double logit_scale_scalar,
    double logit_scale_point,
    double logit_scale_pair,
    bool raw_head_weights,
    double eps,
    int64_t dev_idx) {
  const at::ScalarType io_dt = q_scalar.scalar_type();
  TORCH_CHECK(
      io_dt == at::kFloat || io_dt == at::kBFloat16,
      "IPA native bridge supports FP32 or BF16 scalar/pair I/O, got ",
      io_dt);
  check_cuda_dtype(q_scalar, io_dt, "q_scalar", dev_idx);
  check_cuda_dtype(k_scalar, io_dt, "k_scalar", dev_idx);
  check_cuda_dtype(v_scalar, io_dt, "v_scalar", dev_idx);
  TORCH_CHECK(q_scalar.dim() >= 3, "q_scalar must have shape (*lead, N, H, C_h)");
  TORCH_CHECK(k_scalar.sizes() == q_scalar.sizes(), "k_scalar shape must match q_scalar");
  TORCH_CHECK(v_scalar.sizes() == q_scalar.sizes(), "v_scalar shape must match q_scalar (C_v == C_h)");

  const uint32_t b_flat = flatten_lead_batch_u32(q_scalar, 3, "q_scalar");
  const int64_t n = q_scalar.size(-3);
  const int64_t h = q_scalar.size(-2);
  const int64_t c_h = q_scalar.size(-1);
  TORCH_CHECK(n >= 1 && n <= static_cast<int64_t>(AFM_IPA_MAX_N), "IPA N out of range [1, 4096]");
  TORCH_CHECK(h >= 1 && h <= static_cast<int64_t>(AFM_IPA_MAX_H), "IPA H out of range [1, 32]");
  TORCH_CHECK(c_h >= 1 && c_h <= static_cast<int64_t>(AFM_IPA_MAX_CH), "IPA C_h out of range [1, 64]");

  TORCH_CHECK(
      q_pts.dim() == q_scalar.dim() + 1 && lead_shapes_match(q_scalar, 3, q_pts, 4) &&
          q_pts.size(-4) == n && q_pts.size(-3) == h && q_pts.size(-1) == 3,
      "q_pts must have shape (*lead, N, H, N_qp, 3)");
  TORCH_CHECK(k_pts.sizes() == q_pts.sizes(), "k_pts shape must match q_pts");
  const int64_t n_qp = q_pts.size(-2);
  TORCH_CHECK(n_qp >= 0 && n_qp <= static_cast<int64_t>(AFM_IPA_MAX_NQP), "IPA N_qp out of range [0, 16]");
  check_cuda_dtype(q_pts, at::kFloat, "q_pts", dev_idx);
  check_cuda_dtype(k_pts, at::kFloat, "k_pts", dev_idx);

  TORCH_CHECK(
      v_pts.dim() == q_scalar.dim() + 1 && lead_shapes_match(q_scalar, 3, v_pts, 4) &&
          v_pts.size(-4) == n && v_pts.size(-3) == h && v_pts.size(-1) == 3,
      "v_pts must have shape (*lead, N, H, N_vp, 3)");
  const int64_t n_vp = v_pts.size(-2);
  TORCH_CHECK(n_vp >= 0 && n_vp <= static_cast<int64_t>(AFM_IPA_MAX_NVP), "IPA N_vp out of range [0, 16]");
  check_cuda_dtype(v_pts, at::kFloat, "v_pts", dev_idx);

  TORCH_CHECK(
      rot.dim() == q_scalar.dim() && lead_shapes_match(q_scalar, 3, rot, 3) &&
          rot.size(-3) == n && rot.size(-2) == 3 && rot.size(-1) == 3,
      "rot must have shape (*lead, N, 3, 3)");
  TORCH_CHECK(
      trans.dim() == q_scalar.dim() - 1 && lead_shapes_match(q_scalar, 3, trans, 2) &&
          trans.size(-2) == n && trans.size(-1) == 3,
      "trans must have shape (*lead, N, 3)");
  check_cuda_dtype(rot, at::kFloat, "rot", dev_idx);
  check_cuda_dtype(trans, at::kFloat, "trans", dev_idx);
  check_cuda_dtype(head_weights, at::kFloat, "head_weights", dev_idx);
  TORCH_CHECK(head_weights.numel() == h, "head_weights must have H elements");

  uint32_t flags = 0u;
  if (io_dt == at::kBFloat16) flags |= AFM_IPA_FLAG_BF16_IO;
  if (raw_head_weights) flags |= AFM_IPA_FLAG_RAW_HEAD_W;

  if (is_nonempty_opt(pair_bias)) {
    check_cuda_dtype(*pair_bias, io_dt, "pair_bias", dev_idx);
    TORCH_CHECK(
        pair_bias->dim() == q_scalar.dim() && lead_shapes_match(q_scalar, 3, *pair_bias, 3) &&
            pair_bias->size(-3) == n && pair_bias->size(-2) == n && pair_bias->size(-1) == h,
        "pair_bias must have shape (*lead, N, N, H)");
    flags |= AFM_IPA_FLAG_HAS_PAIR_BIAS;
  }

  uint32_t c_z = 0u;
  if (is_nonempty_opt(z)) {
    check_cuda_dtype(*z, io_dt, "z", dev_idx);
    TORCH_CHECK(
        z->dim() == q_scalar.dim() && lead_shapes_match(q_scalar, 3, *z, 3) &&
            z->size(-3) == n && z->size(-2) == n,
        "z must have shape (*lead, N, N, C_z)");
    const int64_t cz_i = z->size(-1);
    TORCH_CHECK(cz_i >= 1 && cz_i <= static_cast<int64_t>(AFM_IPA_MAX_CZ), "IPA C_z out of range [1, 256]");
    c_z = static_cast<uint32_t>(cz_i);
    flags |= AFM_IPA_FLAG_HAS_PAIR_VAL;
  }

  if (is_nonempty_opt(mask)) {
    check_cuda_dtype(*mask, at::kFloat, "mask", dev_idx);
    TORCH_CHECK(
        mask->dim() == q_scalar.dim() - 2 && lead_shapes_match(q_scalar, 3, *mask, 1) &&
            mask->size(-1) == n,
        "IPA native bridge expects 1D FP32 mask (*lead, N)");
    flags |= AFM_IPA_FLAG_HAS_MASK;
  }

  AfmIpaConfigV1 cfg{};
  cfg.struct_bytes = static_cast<uint32_t>(sizeof(AfmIpaConfigV1));
  cfg.arch_id = detect_arch_id(dev_idx);
  cfg.B = b_flat;
  cfg.N = static_cast<uint32_t>(n);
  cfg.H = static_cast<uint32_t>(h);
  cfg.C_h = static_cast<uint32_t>(c_h);
  cfg.N_qp = static_cast<uint32_t>(n_qp);
  cfg.N_vp = static_cast<uint32_t>(n_vp);
  cfg.C_z = c_z;
  cfg.flags = flags;
  cfg.logit_scale_scalar = static_cast<float>(logit_scale_scalar);
  cfg.logit_scale_point = static_cast<float>(logit_scale_point);
  cfg.logit_scale_pair = static_cast<float>(logit_scale_pair);
  cfg.eps = static_cast<float>(eps);
  return cfg;
}
#endif  // AFM_TORCH_HAS_CUDA

std::vector<int64_t> py_ipa_query_sizes(
    int64_t B,
    int64_t N,
    int64_t H,
    int64_t C_h,
    int64_t N_qp,
    int64_t N_vp,
    int64_t C_z,
    int64_t flags,
    double logit_scale_scalar = 0.0,
    double logit_scale_point = 0.0,
    double logit_scale_pair = 0.0,
    double eps = 1e-8,
    int64_t arch_id = 0) {
#ifdef AFM_TORCH_HAS_CUDA
  check_ipa_api_version();
  TORCH_CHECK(B >= 1 && N >= 1 && H >= 1 && C_h >= 1, "IPA dimensions B/N/H/C_h must be >= 1");
  TORCH_CHECK(N_qp >= 0 && N_vp >= 0 && C_z >= 0 && arch_id >= 0, "IPA dimensions must be non-negative");
  AfmIpaConfigV1 cfg{};
  cfg.struct_bytes = static_cast<uint32_t>(sizeof(AfmIpaConfigV1));
  cfg.arch_id = static_cast<uint32_t>(arch_id);
  cfg.B = static_cast<uint32_t>(B);
  cfg.N = static_cast<uint32_t>(N);
  cfg.H = static_cast<uint32_t>(H);
  cfg.C_h = static_cast<uint32_t>(C_h);
  cfg.N_qp = static_cast<uint32_t>(N_qp);
  cfg.N_vp = static_cast<uint32_t>(N_vp);
  cfg.C_z = static_cast<uint32_t>(C_z);
  cfg.flags = static_cast<uint32_t>(flags);
  cfg.logit_scale_scalar = static_cast<float>(logit_scale_scalar);
  cfg.logit_scale_point = static_cast<float>(logit_scale_point);
  cfg.logit_scale_pair = static_cast<float>(logit_scale_pair);
  cfg.eps = static_cast<float>(eps);
  AfmIpaSizesV1 sizes{};
  sizes.struct_bytes = static_cast<uint32_t>(sizeof(AfmIpaSizesV1));
  const int32_t rc = afm_ipa_query_sizes(&cfg, &sizes);
  TORCH_CHECK(rc == AFM_IPA_OK, "afm_ipa_query_sizes failed with status ", rc);
  return {static_cast<int64_t>(sizes.fwd_ws_bytes), static_cast<int64_t>(sizes.bwd_ws_bytes)};
#else
  (void)B; (void)N; (void)H; (void)C_h; (void)N_qp; (void)N_vp; (void)C_z;
  (void)flags; (void)logit_scale_scalar; (void)logit_scale_point;
  (void)logit_scale_pair; (void)eps; (void)arch_id;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> py_ipa_fwd(
    const at::Tensor& q_scalar,
    const at::Tensor& k_scalar,
    const at::Tensor& v_scalar,
    const at::Tensor& q_pts,
    const at::Tensor& k_pts,
    const at::Tensor& v_pts,
    const at::Tensor& rot,
    const at::Tensor& trans,
    const at::Tensor& head_weights,
    const c10::optional<at::Tensor>& pair_bias,
    const c10::optional<at::Tensor>& z,
    const c10::optional<at::Tensor>& mask,
    double logit_scale_scalar,
    double logit_scale_point,
    double logit_scale_pair,
    bool raw_head_weights,
    double eps) {
#ifdef AFM_TORCH_HAS_CUDA
  check_ipa_api_version();
  TORCH_CHECK(q_scalar.is_cuda(), "q_scalar must be a CUDA tensor");
  const int64_t dev_idx = q_scalar.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const AfmIpaConfigV1 cfg = build_ipa_cfg_from_tensors(
      q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights,
      pair_bias, z, mask, logit_scale_scalar, logit_scale_point, logit_scale_pair,
      raw_head_weights, eps, dev_idx);

  AfmIpaSizesV1 sizes{};
  sizes.struct_bytes = static_cast<uint32_t>(sizeof(AfmIpaSizesV1));
  int32_t rc = afm_ipa_query_sizes(&cfg, &sizes);
  TORCH_CHECK(rc == AFM_IPA_OK, "afm_ipa_query_sizes failed with status ", rc);

  const bool has_bias = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_VAL) != 0u;
  const bool has_mask = (cfg.flags & AFM_IPA_FLAG_HAS_MASK) != 0u;
  const bool has_qp = cfg.N_qp > 0u;
  const bool has_vp = cfg.N_vp > 0u;
  const bool has_frames = has_qp || has_vp;

  const at::TensorOptions io_opts = q_scalar.options();
  const at::TensorOptions f32_opts = q_scalar.options().dtype(at::kFloat);
  at::Tensor out_s = at::empty(q_scalar.sizes(), io_opts);
  at::Tensor out_pl = at::empty(v_pts.sizes(), f32_opts);
  at::Tensor out_pn = at::empty(
      lead_plus_dims(q_scalar, 3, {static_cast<int64_t>(cfg.N), static_cast<int64_t>(cfg.H), static_cast<int64_t>(cfg.N_vp)}),
      f32_opts);
  at::Tensor out_p = has_z
                         ? at::empty(
                               lead_plus_dims(q_scalar, 3, {static_cast<int64_t>(cfg.N), static_cast<int64_t>(cfg.H), static_cast<int64_t>(cfg.C_z)}),
                               io_opts)
                         : at::empty({0}, io_opts);
  at::Tensor lse = at::empty(
      {static_cast<int64_t>(cfg.B), static_cast<int64_t>(cfg.H), static_cast<int64_t>(cfg.N)},
      f32_opts);
  at::Tensor ws = alloc_aligned_u8(q_scalar.options().dtype(at::kByte), sizes.fwd_ws_bytes);

  AfmIpaFwdArgsV1 args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmIpaFwdArgsV1));
  args.cfg = cfg;
  args.q_scalar = q_scalar.data_ptr();
  args.k_scalar = k_scalar.data_ptr();
  args.v_scalar = v_scalar.data_ptr();
  args.q_pts = has_qp ? q_pts.data_ptr<float>() : nullptr;
  args.k_pts = has_qp ? k_pts.data_ptr<float>() : nullptr;
  args.v_pts = has_vp ? v_pts.data_ptr<float>() : nullptr;
  args.rot = has_frames ? rot.data_ptr<float>() : nullptr;
  args.trans = has_frames ? trans.data_ptr<float>() : nullptr;
  args.head_weights = has_qp ? head_weights.data_ptr<float>() : nullptr;
  args.pair_bias = has_bias ? pair_bias->data_ptr() : nullptr;
  args.z = has_z ? z->data_ptr() : nullptr;
  args.mask = has_mask ? mask->data_ptr<float>() : nullptr;
  args.out_scalar = out_s.data_ptr();
  args.out_pts_local = has_vp ? out_pl.data_ptr<float>() : nullptr;
  args.out_pts_norm = has_vp ? out_pn.data_ptr<float>() : nullptr;
  args.out_pair = has_z ? out_p.data_ptr() : nullptr;
  args.lse = lse.data_ptr<float>();
  args.ws = (sizes.fwd_ws_bytes > 0ULL) ? ws.data_ptr() : nullptr;
  args.ws_bytes = sizes.fwd_ws_bytes;

  rc = afm_ipa_fwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_IPA_OK, "afm_ipa_fwd failed with status ", rc);
  return {out_s, out_pl, out_pn, out_p, lse};
#else
  (void)q_scalar; (void)k_scalar; (void)v_scalar; (void)q_pts; (void)k_pts;
  (void)v_pts; (void)rot; (void)trans; (void)head_weights; (void)pair_bias;
  (void)z; (void)mask; (void)logit_scale_scalar; (void)logit_scale_point;
  (void)logit_scale_pair; (void)raw_head_weights; (void)eps;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
py_ipa_bwd(
    const c10::optional<at::Tensor>& grad_out_scalar,
    const c10::optional<at::Tensor>& grad_out_pts_local,
    const c10::optional<at::Tensor>& grad_out_pts_norm,
    const c10::optional<at::Tensor>& grad_out_pair,
    const at::Tensor& q_scalar,
    const at::Tensor& k_scalar,
    const at::Tensor& v_scalar,
    const at::Tensor& q_pts,
    const at::Tensor& k_pts,
    const at::Tensor& v_pts,
    const at::Tensor& rot,
    const at::Tensor& trans,
    const at::Tensor& head_weights,
    const c10::optional<at::Tensor>& pair_bias,
    const c10::optional<at::Tensor>& z,
    const c10::optional<at::Tensor>& mask,
    const at::Tensor& out_scalar,
    const at::Tensor& out_pts_local,
    const at::Tensor& out_pts_norm,
    const c10::optional<at::Tensor>& out_pair,
    const at::Tensor& lse,
    double logit_scale_scalar,
    double logit_scale_point,
    double logit_scale_pair,
    bool raw_head_weights,
    double eps) {
#ifdef AFM_TORCH_HAS_CUDA
  check_ipa_api_version();
  TORCH_CHECK(q_scalar.is_cuda(), "q_scalar must be a CUDA tensor");
  const int64_t dev_idx = q_scalar.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const AfmIpaConfigV1 cfg = build_ipa_cfg_from_tensors(
      q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights,
      pair_bias, z, mask, logit_scale_scalar, logit_scale_point, logit_scale_pair,
      raw_head_weights, eps, dev_idx);

  const at::ScalarType io_dt = q_scalar.scalar_type();
  const bool has_bias = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_VAL) != 0u;
  const bool has_mask = (cfg.flags & AFM_IPA_FLAG_HAS_MASK) != 0u;
  const bool has_qp = cfg.N_qp > 0u;
  const bool has_vp = cfg.N_vp > 0u;
  const bool has_frames = has_qp || has_vp;

  check_cuda_dtype(lse, at::kFloat, "lse", dev_idx);
  TORCH_CHECK(
      lse.dim() == 3 && lse.size(0) == static_cast<int64_t>(cfg.B) &&
          lse.size(1) == static_cast<int64_t>(cfg.H) &&
          lse.size(2) == static_cast<int64_t>(cfg.N),
      "lse must have shape [B, H, N]");

  const bool has_dos = is_nonempty_opt(grad_out_scalar);
  const bool has_dopl = has_vp && is_nonempty_opt(grad_out_pts_local);
  const bool has_dopn = has_vp && is_nonempty_opt(grad_out_pts_norm);
  const bool has_dop = has_z && is_nonempty_opt(grad_out_pair);

  if (has_dos) {
    check_cuda_dtype(*grad_out_scalar, io_dt, "grad_out_scalar", dev_idx);
    TORCH_CHECK(grad_out_scalar->sizes() == q_scalar.sizes(), "grad_out_scalar shape mismatch");
    check_cuda_dtype(out_scalar, io_dt, "out_scalar", dev_idx);
    TORCH_CHECK(out_scalar.sizes() == q_scalar.sizes(), "out_scalar shape mismatch");
  }
  if (has_dopl) {
    check_cuda_dtype(*grad_out_pts_local, at::kFloat, "grad_out_pts_local", dev_idx);
    TORCH_CHECK(grad_out_pts_local->sizes() == v_pts.sizes(), "grad_out_pts_local shape mismatch");
  }
  const auto expected_pn_shape = lead_plus_dims(
      q_scalar, 3, {static_cast<int64_t>(cfg.N), static_cast<int64_t>(cfg.H), static_cast<int64_t>(cfg.N_vp)});
  const auto expected_p_shape = lead_plus_dims(
      q_scalar, 3, {static_cast<int64_t>(cfg.N), static_cast<int64_t>(cfg.H), static_cast<int64_t>(cfg.C_z)});
  if (has_dopn) {
    check_cuda_dtype(*grad_out_pts_norm, at::kFloat, "grad_out_pts_norm", dev_idx);
    TORCH_CHECK(grad_out_pts_norm->sizes() == at::IntArrayRef(expected_pn_shape),
                "grad_out_pts_norm shape mismatch");
  }
  if (has_dopl || has_dopn) {
    check_cuda_dtype(out_pts_local, at::kFloat, "out_pts_local", dev_idx);
    TORCH_CHECK(out_pts_local.sizes() == v_pts.sizes(), "out_pts_local shape mismatch");
  }
  const bool has_opn = has_vp && out_pts_norm.defined() && out_pts_norm.numel() > 0;
  if (has_opn) {
    check_cuda_dtype(out_pts_norm, at::kFloat, "out_pts_norm", dev_idx);
    TORCH_CHECK(out_pts_norm.sizes() == at::IntArrayRef(expected_pn_shape), "out_pts_norm shape mismatch");
  }
  if (has_dop) {
    check_cuda_dtype(*grad_out_pair, io_dt, "grad_out_pair", dev_idx);
    TORCH_CHECK(grad_out_pair->sizes() == at::IntArrayRef(expected_p_shape), "grad_out_pair shape mismatch");
    TORCH_CHECK(is_nonempty_opt(out_pair), "out_pair is required when grad_out_pair is provided");
    check_cuda_dtype(*out_pair, io_dt, "out_pair", dev_idx);
    TORCH_CHECK(out_pair->sizes() == at::IntArrayRef(expected_p_shape), "out_pair shape mismatch");
  }

  AfmIpaSizesV1 sizes{};
  sizes.struct_bytes = static_cast<uint32_t>(sizeof(AfmIpaSizesV1));
  int32_t rc = afm_ipa_query_sizes(&cfg, &sizes);
  TORCH_CHECK(rc == AFM_IPA_OK, "afm_ipa_query_sizes failed with status ", rc);

  const at::TensorOptions io_opts = q_scalar.options();
  const at::TensorOptions f32_opts = q_scalar.options().dtype(at::kFloat);
  at::Tensor d_qs = at::empty(q_scalar.sizes(), io_opts);
  at::Tensor d_ks = at::empty(k_scalar.sizes(), io_opts);
  at::Tensor d_vs = at::empty(v_scalar.sizes(), io_opts);
  at::Tensor d_qp = at::empty(q_pts.sizes(), f32_opts);
  at::Tensor d_kp = at::empty(k_pts.sizes(), f32_opts);
  at::Tensor d_vp = at::empty(v_pts.sizes(), f32_opts);
  at::Tensor d_rot = has_frames ? at::empty(rot.sizes(), f32_opts) : at::zeros(rot.sizes(), f32_opts);
  at::Tensor d_trans = has_frames ? at::empty(trans.sizes(), f32_opts) : at::zeros(trans.sizes(), f32_opts);
  at::Tensor d_hw = has_qp ? at::empty(head_weights.sizes(), f32_opts) : at::zeros(head_weights.sizes(), f32_opts);
  at::Tensor d_pb = has_bias ? at::empty(pair_bias->sizes(), io_opts) : at::empty({0}, io_opts);
  at::Tensor d_z = has_z ? at::empty(z->sizes(), io_opts) : at::empty({0}, io_opts);
  at::Tensor ws = alloc_aligned_u8(q_scalar.options().dtype(at::kByte), sizes.bwd_ws_bytes);

  AfmIpaBwdArgsV1 args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmIpaBwdArgsV1));
  args.cfg = cfg;
  args.q_scalar = q_scalar.data_ptr();
  args.k_scalar = k_scalar.data_ptr();
  args.v_scalar = v_scalar.data_ptr();
  args.q_pts = has_qp ? q_pts.data_ptr<float>() : nullptr;
  args.k_pts = has_qp ? k_pts.data_ptr<float>() : nullptr;
  args.v_pts = has_vp ? v_pts.data_ptr<float>() : nullptr;
  args.rot = has_frames ? rot.data_ptr<float>() : nullptr;
  args.trans = has_frames ? trans.data_ptr<float>() : nullptr;
  args.head_weights = has_qp ? head_weights.data_ptr<float>() : nullptr;
  args.pair_bias = has_bias ? pair_bias->data_ptr() : nullptr;
  args.z = has_z ? z->data_ptr() : nullptr;
  args.mask = has_mask ? mask->data_ptr<float>() : nullptr;
  args.out_scalar = has_dos ? out_scalar.data_ptr() : nullptr;
  args.out_pts_local = (has_dopl || has_dopn) ? out_pts_local.data_ptr<float>() : nullptr;
  args.out_pts_norm = has_opn ? out_pts_norm.data_ptr<float>() : nullptr;
  args.out_pair = has_dop ? out_pair->data_ptr() : nullptr;
  args.lse = lse.data_ptr<float>();
  args.d_out_scalar = has_dos ? grad_out_scalar->data_ptr() : nullptr;
  args.d_out_pts_local = has_dopl ? grad_out_pts_local->data_ptr<float>() : nullptr;
  args.d_out_pts_norm = has_dopn ? grad_out_pts_norm->data_ptr<float>() : nullptr;
  args.d_out_pair = has_dop ? grad_out_pair->data_ptr() : nullptr;
  args.d_q_scalar = d_qs.data_ptr();
  args.d_k_scalar = d_ks.data_ptr();
  args.d_v_scalar = d_vs.data_ptr();
  args.d_q_pts = has_qp ? d_qp.data_ptr<float>() : nullptr;
  args.d_k_pts = has_qp ? d_kp.data_ptr<float>() : nullptr;
  args.d_v_pts = has_vp ? d_vp.data_ptr<float>() : nullptr;
  args.d_rot = has_frames ? d_rot.data_ptr<float>() : nullptr;
  args.d_trans = has_frames ? d_trans.data_ptr<float>() : nullptr;
  args.d_head_weights = has_qp ? d_hw.data_ptr<float>() : nullptr;
  args.d_pair_bias = has_bias ? d_pb.data_ptr() : nullptr;
  args.d_z = has_z ? d_z.data_ptr() : nullptr;
  args.ws = ws.data_ptr();
  args.ws_bytes = sizes.bwd_ws_bytes;

  rc = afm_ipa_bwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_IPA_OK, "afm_ipa_bwd failed with status ", rc);
  return std::make_tuple(d_qs, d_ks, d_vs, d_qp, d_kp, d_vp, d_rot, d_trans, d_hw, d_pb, d_z);
#else
  (void)grad_out_scalar; (void)grad_out_pts_local; (void)grad_out_pts_norm; (void)grad_out_pair;
  (void)q_scalar; (void)k_scalar; (void)v_scalar; (void)q_pts; (void)k_pts;
  (void)v_pts; (void)rot; (void)trans; (void)head_weights; (void)pair_bias;
  (void)z; (void)mask; (void)out_scalar; (void)out_pts_local; (void)out_pts_norm;
  (void)out_pair; (void)lse; (void)logit_scale_scalar; (void)logit_scale_point;
  (void)logit_scale_pair; (void)raw_head_weights; (void)eps;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

// ---------------------------------------------------------------------------
// Wave 14 Track W14-I: Sparse Neighborhood / Edge-Attention / Reduce bridge
// ---------------------------------------------------------------------------

int64_t py_edge_query_sizes(
    int64_t op_kind,
    int64_t B,
    int64_t N_q,
    int64_t N_k,
    int64_t K,
    int64_t H,
    int64_t D_or_C,
    int64_t flags) {
#ifdef AFM_TORCH_HAS_CUDA
  check_edge_api_version();
  TORCH_CHECK(op_kind >= 0 && B >= 1 && N_q >= 1 && N_k >= 1 && K >= 1, "Invalid edge query dimensions");
  AfmEdgeQueryArgsV1 qa{};
  qa.struct_bytes = static_cast<uint32_t>(sizeof(AfmEdgeQueryArgsV1));
  qa.op_kind = static_cast<uint32_t>(op_kind);
  qa.B = static_cast<uint32_t>(B);
  qa.N_q = static_cast<uint32_t>(N_q);
  qa.N_k = static_cast<uint32_t>(N_k);
  qa.K = static_cast<uint32_t>(K);
  qa.H = static_cast<uint32_t>(std::max<int64_t>(0, H));
  qa.D_or_C = static_cast<uint32_t>(std::max<int64_t>(0, D_or_C));
  qa.flags = static_cast<uint32_t>(flags);
  AfmEdgeSizesV1 sizes{};
  sizes.struct_bytes = static_cast<uint32_t>(sizeof(AfmEdgeSizesV1));
  const int32_t rc = afm_edge_query_sizes(&qa, &sizes);
  TORCH_CHECK(rc == AFM_EDGE_OK, "afm_edge_query_sizes failed with status ", rc);
  return static_cast<int64_t>(sizes.scratch_bytes);
#else
  (void)op_kind; (void)B; (void)N_q; (void)N_k; (void)K; (void)H; (void)D_or_C; (void)flags;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return 0;
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> py_edge_knn_build(
    const at::Tensor& coords_q,
    const c10::optional<at::Tensor>& coords_k,
    const c10::optional<at::Tensor>& mask_q,
    const c10::optional<at::Tensor>& mask_k,
    int64_t k,
    bool exclude_self,
    int64_t num_rbf,
    double rbf_min,
    double rbf_max,
    double rbf_sigma,
    bool compute_unit_vec,
    double eps) {
#ifdef AFM_TORCH_HAS_CUDA
  check_edge_api_version();
  TORCH_CHECK(coords_q.is_cuda(), "coords_q must be a CUDA tensor");
  const int64_t dev_idx = coords_q.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  check_cuda_dtype(coords_q, at::kFloat, "coords_q", dev_idx);
  TORCH_CHECK(coords_q.dim() >= 2 && coords_q.size(-1) == 3, "coords_q must have shape (*lead, N_q, 3)");
  const uint32_t b_flat = flatten_lead_batch_u32(coords_q, 2, "coords_q");
  const int64_t n_q = coords_q.size(-2);
  constexpr int64_t kMaxSparseEdgeSeq = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 1;
  TORCH_CHECK(n_q >= 1 && n_q <= kMaxSparseEdgeSeq, "N_q out of range [1, INT32_MAX - 1]");

  const bool is_self = !is_nonempty_opt(coords_k);
  const at::Tensor& ck = is_self ? coords_q : *coords_k;
  if (!is_self) {
    check_cuda_dtype(ck, at::kFloat, "coords_k", dev_idx);
    TORCH_CHECK(
        ck.dim() == coords_q.dim() && lead_shapes_match(coords_q, 2, ck, 2) && ck.size(-1) == 3,
        "coords_k must have shape (*lead, N_k, 3)");
  }
  const int64_t n_k = ck.size(-2);
  TORCH_CHECK(n_k >= 1 && n_k <= kMaxSparseEdgeSeq, "N_k out of range [1, INT32_MAX - 1]");
  TORCH_CHECK(k >= 1 && k <= static_cast<int64_t>(AFM_EDGE_MAX_K), "k out of range [1, 64]");
  TORCH_CHECK(num_rbf >= 0 && num_rbf <= static_cast<int64_t>(AFM_EDGE_MAX_RBF), "num_rbf out of range [0, 64]");

  const bool has_mq = is_nonempty_opt(mask_q);
  if (has_mq) {
    check_cuda_dtype(*mask_q, at::kFloat, "mask_q", dev_idx);
    TORCH_CHECK(
        mask_q->dim() == coords_q.dim() - 1 && lead_shapes_match(coords_q, 2, *mask_q, 1) &&
            mask_q->size(-1) == n_q,
        "mask_q must have shape (*lead, N_q)");
  }
  const bool explicit_mk = is_nonempty_opt(mask_k);
  if (explicit_mk) {
    check_cuda_dtype(*mask_k, at::kFloat, "mask_k", dev_idx);
    TORCH_CHECK(
        mask_k->dim() == coords_q.dim() - 1 && lead_shapes_match(coords_q, 2, *mask_k, 1) &&
            mask_k->size(-1) == n_k,
        "mask_k must have shape (*lead, N_k)");
  }
  const float* mq_ptr = has_mq ? mask_q->data_ptr<float>() : nullptr;
  const float* mk_ptr = explicit_mk ? mask_k->data_ptr<float>() : ((is_self && has_mq) ? mq_ptr : nullptr);

  uint32_t flags = 0u;
  if (exclude_self) flags |= AFM_EDGE_KNN_EXCLUDE_SELF;
  if (num_rbf > 0) flags |= AFM_EDGE_KNN_COMPUTE_RBF;
  if (compute_unit_vec) flags |= AFM_EDGE_KNN_COMPUTE_UNIT;

  const at::TensorOptions f32_opts = coords_q.options().dtype(at::kFloat);
  const at::TensorOptions i32_opts = coords_q.options().dtype(at::kInt);
  const auto out_qk = lead_plus_dims(coords_q, 2, {n_q, k});
  at::Tensor nbr_idx = at::empty(out_qk, i32_opts);
  at::Tensor nbr_dist = at::empty(out_qk, f32_opts);
  at::Tensor nbr_mask = at::empty(out_qk, f32_opts);
  at::Tensor rbf_out = (num_rbf > 0)
                           ? at::empty(lead_plus_dims(coords_q, 2, {n_q, k, num_rbf}), f32_opts)
                           : at::empty({0}, f32_opts);
  at::Tensor uvec_out = compute_unit_vec
                            ? at::empty(lead_plus_dims(coords_q, 2, {n_q, k, 3}), f32_opts)
                            : at::empty({0}, f32_opts);

  AfmEdgeKnnArgsV1 args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEdgeKnnArgsV1));
  args.flags = flags;
  args.B = b_flat;
  args.N_q = static_cast<uint32_t>(n_q);
  args.N_k = static_cast<uint32_t>(n_k);
  args.K = static_cast<uint32_t>(k);
  args.num_rbf = static_cast<uint32_t>(num_rbf);
  args.rbf_min = static_cast<float>(rbf_min);
  args.rbf_max = static_cast<float>(rbf_max);
  args.rbf_sigma = static_cast<float>(rbf_sigma);
  args.eps = static_cast<float>(eps);
  args.coords_q = coords_q.data_ptr<float>();
  args.coords_k = ck.data_ptr<float>();
  args.mask_q = mq_ptr;
  args.mask_k = mk_ptr;
  args.nbr_idx = nbr_idx.data_ptr<int32_t>();
  args.nbr_dist = nbr_dist.data_ptr<float>();
  args.nbr_mask = nbr_mask.data_ptr<float>();
  args.rbf_out = (num_rbf > 0) ? rbf_out.data_ptr<float>() : nullptr;
  args.unit_vec_out = compute_unit_vec ? uvec_out.data_ptr<float>() : nullptr;

  const int32_t rc = afm_edge_knn_build(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_EDGE_OK, "afm_edge_knn_build failed with status ", rc);
  return {nbr_idx, nbr_dist, nbr_mask, rbf_out, uvec_out};
#else
  (void)coords_q; (void)coords_k; (void)mask_q; (void)mask_k; (void)k;
  (void)exclude_self; (void)num_rbf; (void)rbf_min; (void)rbf_max;
  (void)rbf_sigma; (void)compute_unit_vec; (void)eps;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<at::Tensor, at::Tensor> py_edge_attn_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& nbr_idx,
    const c10::optional<at::Tensor>& edge_bias,
    const c10::optional<at::Tensor>& nbr_mask,
    double scale) {
#ifdef AFM_TORCH_HAS_CUDA
  check_edge_api_version();
  TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
  const int64_t dev_idx = q.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const at::ScalarType io_dt = q.scalar_type();
  TORCH_CHECK(io_dt == at::kFloat || io_dt == at::kBFloat16, "edge_attn supports FP32 or BF16");
  check_cuda_dtype(q, io_dt, "q", dev_idx);
  check_cuda_dtype(k, io_dt, "k", dev_idx);
  check_cuda_dtype(v, io_dt, "v", dev_idx);
  check_cuda_dtype(nbr_idx, at::kInt, "nbr_idx", dev_idx);
  TORCH_CHECK(q.dim() >= 3, "q must have shape (*lead, N_q, H, D)");
  const uint32_t b_flat = flatten_lead_batch_u32(q, 3, "q");
  const int64_t n_q = q.size(-3);
  const int64_t h = q.size(-2);
  const int64_t d = q.size(-1);
  TORCH_CHECK(
      k.dim() == q.dim() && lead_shapes_match(q, 3, k, 3) && k.size(-2) == h && k.size(-1) == d,
      "k shape mismatch");
  TORCH_CHECK(v.sizes() == k.sizes(), "v shape must match k (D_v == D)");
  const int64_t n_k = k.size(-3);
  constexpr int64_t kMaxSparseEdgeSeq = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 1;
  TORCH_CHECK(n_q >= 1 && n_q <= kMaxSparseEdgeSeq, "N_q out of range [1, INT32_MAX - 1]");
  TORCH_CHECK(n_k >= 1 && n_k <= kMaxSparseEdgeSeq, "N_k out of range [1, INT32_MAX - 1]");
  TORCH_CHECK(
      nbr_idx.dim() == q.dim() - 1 && lead_shapes_match(q, 3, nbr_idx, 2) && nbr_idx.size(-2) == n_q,
      "nbr_idx shape mismatch");
  const int64_t k_nbr = nbr_idx.size(-1);
  TORCH_CHECK(k_nbr >= 1 && k_nbr <= static_cast<int64_t>(AFM_EDGE_MAX_K), "K out of range [1, 64]");
  TORCH_CHECK(h >= 1 && h <= static_cast<int64_t>(AFM_EDGE_MAX_H), "H out of range [1, 32]");
  TORCH_CHECK(d >= 1 && d <= static_cast<int64_t>(AFM_EDGE_MAX_D), "D out of range [1, 64]");

  uint32_t flags = (io_dt == at::kBFloat16) ? AFM_EDGE_FLAG_BF16_IO : 0u;
  const bool has_bias = is_nonempty_opt(edge_bias);
  if (has_bias) {
    check_cuda_dtype(*edge_bias, io_dt, "edge_bias", dev_idx);
    TORCH_CHECK(
        edge_bias->dim() == q.dim() && lead_shapes_match(q, 3, *edge_bias, 3) &&
            edge_bias->size(-3) == n_q && edge_bias->size(-2) == k_nbr && edge_bias->size(-1) == h,
        "edge_bias shape mismatch");
    flags |= AFM_EDGE_FLAG_HAS_EDGE_BIAS;
  }
  const bool has_mask = is_nonempty_opt(nbr_mask);
  if (has_mask) {
    check_cuda_dtype(*nbr_mask, at::kFloat, "nbr_mask", dev_idx);
    TORCH_CHECK(nbr_mask->sizes() == nbr_idx.sizes(), "nbr_mask shape mismatch");
    flags |= AFM_EDGE_FLAG_HAS_MASK;
  }

  at::Tensor out = at::empty(q.sizes(), q.options());
  at::Tensor lse = at::empty({static_cast<int64_t>(b_flat), n_q, h}, q.options().dtype(at::kFloat));

  AfmEdgeAttnFwdArgsV1 args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEdgeAttnFwdArgsV1));
  args.flags = flags;
  args.B = b_flat;
  args.N_q = static_cast<uint32_t>(n_q);
  args.N_k = static_cast<uint32_t>(n_k);
  args.K = static_cast<uint32_t>(k_nbr);
  args.H = static_cast<uint32_t>(h);
  args.D = static_cast<uint32_t>(d);
  args.scale = static_cast<float>(scale);
  args.q = q.data_ptr();
  args.k = k.data_ptr();
  args.v = v.data_ptr();
  args.nbr_idx = nbr_idx.data_ptr<int32_t>();
  args.edge_bias = has_bias ? edge_bias->data_ptr() : nullptr;
  args.nbr_mask = has_mask ? nbr_mask->data_ptr<float>() : nullptr;
  args.out = out.data_ptr();
  args.lse = lse.data_ptr<float>();

  const int32_t rc = afm_edge_attn_fwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_EDGE_OK, "afm_edge_attn_fwd failed with status ", rc);
  return {out, lse};
#else
  (void)q; (void)k; (void)v; (void)nbr_idx; (void)edge_bias; (void)nbr_mask; (void)scale;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> py_edge_attn_bwd(
    const at::Tensor& grad_out,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& nbr_idx,
    const c10::optional<at::Tensor>& edge_bias,
    const c10::optional<at::Tensor>& nbr_mask,
    const at::Tensor& out,
    const c10::optional<at::Tensor>& lse,
    double scale) {
#ifdef AFM_TORCH_HAS_CUDA
  (void)out;
  check_edge_api_version();
  TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
  const int64_t dev_idx = q.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const at::ScalarType io_dt = q.scalar_type();
  TORCH_CHECK(io_dt == at::kFloat || io_dt == at::kBFloat16, "edge_attn_bwd supports FP32 or BF16");
  check_cuda_dtype(grad_out, io_dt, "grad_out", dev_idx);
  check_cuda_dtype(q, io_dt, "q", dev_idx);
  check_cuda_dtype(k, io_dt, "k", dev_idx);
  check_cuda_dtype(v, io_dt, "v", dev_idx);
  check_cuda_dtype(nbr_idx, at::kInt, "nbr_idx", dev_idx);
  TORCH_CHECK(q.dim() >= 3 && grad_out.sizes() == q.sizes(), "grad_out/q shape mismatch");
  const uint32_t b_flat = flatten_lead_batch_u32(q, 3, "q");
  const int64_t n_q = q.size(-3);
  const int64_t h = q.size(-2);
  const int64_t d = q.size(-1);
  TORCH_CHECK(
      k.dim() == q.dim() && lead_shapes_match(q, 3, k, 3) && k.size(-2) == h && k.size(-1) == d,
      "k shape mismatch");
  TORCH_CHECK(v.sizes() == k.sizes(), "v shape must match k (D_v == D)");
  const int64_t n_k = k.size(-3);
  constexpr int64_t kMaxSparseEdgeSeq = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 1;
  TORCH_CHECK(n_q >= 1 && n_q <= kMaxSparseEdgeSeq, "N_q out of range [1, INT32_MAX - 1]");
  TORCH_CHECK(n_k >= 1 && n_k <= kMaxSparseEdgeSeq, "N_k out of range [1, INT32_MAX - 1]");
  TORCH_CHECK(
      nbr_idx.dim() == q.dim() - 1 && lead_shapes_match(q, 3, nbr_idx, 2) && nbr_idx.size(-2) == n_q,
      "nbr_idx shape mismatch");
  const int64_t k_nbr = nbr_idx.size(-1);

  uint32_t flags = (io_dt == at::kBFloat16) ? AFM_EDGE_FLAG_BF16_IO : 0u;
  const bool has_bias = is_nonempty_opt(edge_bias);
  if (has_bias) {
    check_cuda_dtype(*edge_bias, io_dt, "edge_bias", dev_idx);
    TORCH_CHECK(
        edge_bias->dim() == q.dim() && lead_shapes_match(q, 3, *edge_bias, 3) &&
            edge_bias->size(-3) == n_q && edge_bias->size(-2) == k_nbr && edge_bias->size(-1) == h,
        "edge_bias shape mismatch");
    flags |= AFM_EDGE_FLAG_HAS_EDGE_BIAS;
  }
  const bool has_mask = is_nonempty_opt(nbr_mask);
  if (has_mask) {
    check_cuda_dtype(*nbr_mask, at::kFloat, "nbr_mask", dev_idx);
    TORCH_CHECK(nbr_mask->sizes() == nbr_idx.sizes(), "nbr_mask shape mismatch");
    flags |= AFM_EDGE_FLAG_HAS_MASK;
  }
  const bool has_lse = is_nonempty_opt(lse);
  if (has_lse) {
    check_cuda_dtype(*lse, at::kFloat, "lse", dev_idx);
    TORCH_CHECK(
        lse->dim() == 3 && lse->size(0) == static_cast<int64_t>(b_flat) &&
            lse->size(1) == n_q && lse->size(2) == h,
        "lse must have shape [B, N_q, H]");
  }

  AfmEdgeQueryArgsV1 qa{};
  qa.struct_bytes = static_cast<uint32_t>(sizeof(AfmEdgeQueryArgsV1));
  qa.op_kind = static_cast<uint32_t>(AFM_EDGE_OP_ATTN_BWD);
  qa.B = b_flat;
  qa.N_q = static_cast<uint32_t>(n_q);
  qa.N_k = static_cast<uint32_t>(n_k);
  qa.K = static_cast<uint32_t>(k_nbr);
  qa.H = static_cast<uint32_t>(h);
  qa.D_or_C = static_cast<uint32_t>(d);
  qa.flags = flags;
  AfmEdgeSizesV1 sizes{};
  sizes.struct_bytes = static_cast<uint32_t>(sizeof(AfmEdgeSizesV1));
  int32_t rc = afm_edge_query_sizes(&qa, &sizes);
  TORCH_CHECK(rc == AFM_EDGE_OK, "afm_edge_query_sizes(ATTN_BWD) failed with status ", rc);

  at::Tensor d_q = at::empty(q.sizes(), q.options());
  at::Tensor d_k = at::empty(k.sizes(), q.options());
  at::Tensor d_v = at::empty(v.sizes(), q.options());
  at::Tensor d_bias = has_bias ? at::empty(edge_bias->sizes(), q.options()) : at::empty({0}, q.options());
  at::Tensor scratch = alloc_aligned_u8(q.options().dtype(at::kByte), sizes.scratch_bytes);

  AfmEdgeAttnBwdArgsV1 args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEdgeAttnBwdArgsV1));
  args.flags = flags;
  args.B = b_flat;
  args.N_q = static_cast<uint32_t>(n_q);
  args.N_k = static_cast<uint32_t>(n_k);
  args.K = static_cast<uint32_t>(k_nbr);
  args.H = static_cast<uint32_t>(h);
  args.D = static_cast<uint32_t>(d);
  args.scale = static_cast<float>(scale);
  args.d_out = grad_out.data_ptr();
  args.q = q.data_ptr();
  args.k = k.data_ptr();
  args.v = v.data_ptr();
  args.nbr_idx = nbr_idx.data_ptr<int32_t>();
  args.edge_bias = has_bias ? edge_bias->data_ptr() : nullptr;
  args.nbr_mask = has_mask ? nbr_mask->data_ptr<float>() : nullptr;
  args.lse = has_lse ? lse->data_ptr<float>() : nullptr;
  args.d_q = d_q.data_ptr();
  args.d_k = d_k.data_ptr();
  args.d_v = d_v.data_ptr();
  args.d_edge_bias = has_bias ? d_bias.data_ptr() : nullptr;
  args.scratch = (sizes.scratch_bytes > 0ULL) ? scratch.data_ptr() : nullptr;
  args.scratch_bytes = sizes.scratch_bytes;

  rc = afm_edge_attn_bwd(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_EDGE_OK, "afm_edge_attn_bwd failed with status ", rc);
  return {d_q, d_k, d_v, d_bias};
#else
  (void)grad_out; (void)q; (void)k; (void)v; (void)nbr_idx;
  (void)edge_bias; (void)nbr_mask; (void)out; (void)lse; (void)scale;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<at::Tensor, at::Tensor> py_edge_message_reduce_fwd(
    const at::Tensor& src_nodes,
    const at::Tensor& nbr_idx,
    const c10::optional<at::Tensor>& edge_feat,
    const c10::optional<at::Tensor>& gate,
    bool gate_sigmoid,
    const c10::optional<at::Tensor>& nbr_mask,
    const std::string& reduce_op) {
#ifdef AFM_TORCH_HAS_CUDA
  check_edge_api_version();
  TORCH_CHECK(src_nodes.is_cuda(), "src_nodes must be a CUDA tensor");
  const int64_t dev_idx = src_nodes.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const at::ScalarType io_dt = src_nodes.scalar_type();
  TORCH_CHECK(io_dt == at::kFloat || io_dt == at::kBFloat16, "edge_message_reduce supports FP32 or BF16");
  check_cuda_dtype(src_nodes, io_dt, "src_nodes", dev_idx);
  check_cuda_dtype(nbr_idx, at::kInt, "nbr_idx", dev_idx);
  TORCH_CHECK(src_nodes.dim() >= 2, "src_nodes must have shape (*lead, N_k, C)");
  const uint32_t b_flat = flatten_lead_batch_u32(src_nodes, 2, "src_nodes");
  const int64_t n_k = src_nodes.size(-2);
  const int64_t c = src_nodes.size(-1);
  TORCH_CHECK(
      nbr_idx.dim() == src_nodes.dim() && lead_shapes_match(src_nodes, 2, nbr_idx, 2),
      "nbr_idx shape mismatch");
  const int64_t n_q = nbr_idx.size(-2);
  const int64_t k_nbr = nbr_idx.size(-1);
  constexpr int64_t kMaxSparseEdgeSeq = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 1;
  TORCH_CHECK(n_q >= 1 && n_q <= kMaxSparseEdgeSeq, "N_q out of range [1, INT32_MAX - 1]");
  TORCH_CHECK(n_k >= 1 && n_k <= kMaxSparseEdgeSeq, "N_k out of range [1, INT32_MAX - 1]");
  TORCH_CHECK(k_nbr >= 1 && k_nbr <= static_cast<int64_t>(AFM_EDGE_MAX_K), "K out of range [1, 64]");
  TORCH_CHECK(c >= 1 && c <= static_cast<int64_t>(AFM_EDGE_MAX_C), "C out of range [1, 512]");
  const uint32_t red_enum = parse_edge_reduce_op(reduce_op);

  uint32_t flags = (io_dt == at::kBFloat16) ? AFM_EDGE_FLAG_BF16_IO : 0u;
  const bool has_ef = is_nonempty_opt(edge_feat);
  if (has_ef) {
    check_cuda_dtype(*edge_feat, io_dt, "edge_feat", dev_idx);
    TORCH_CHECK(
        edge_feat->sizes() == at::IntArrayRef(lead_plus_dims(src_nodes, 2, {n_q, k_nbr, c})),
        "edge_feat shape mismatch");
    flags |= AFM_EDGE_FLAG_HAS_EDGE_FEAT;
  }
  const bool has_gate = is_nonempty_opt(gate);
  uint32_t gate_channels = 0u;
  if (has_gate) {
    check_cuda_dtype(*gate, io_dt, "gate", dev_idx);
    const auto full_shape = lead_plus_dims(src_nodes, 2, {n_q, k_nbr, c});
    const auto scalar4_shape = lead_plus_dims(src_nodes, 2, {n_q, k_nbr, 1});
    const auto scalar3_shape = lead_plus_dims(src_nodes, 2, {n_q, k_nbr});
    if (gate->sizes() == at::IntArrayRef(full_shape)) {
      gate_channels = static_cast<uint32_t>(c);
    } else if (gate->sizes() == at::IntArrayRef(scalar4_shape) ||
               gate->sizes() == at::IntArrayRef(scalar3_shape)) {
      gate_channels = 1u;
    } else {
      TORCH_CHECK(
          false,
          "gate must have shape (*lead, N_q, K, C), (*lead, N_q, K, 1), or (*lead, N_q, K)");
    }
    flags |= AFM_EDGE_FLAG_HAS_GATE;
    if (gate_sigmoid) flags |= AFM_EDGE_FLAG_GATE_SIGMOID;
  }
  const bool has_mask = is_nonempty_opt(nbr_mask);
  if (has_mask) {
    check_cuda_dtype(*nbr_mask, at::kFloat, "nbr_mask", dev_idx);
    TORCH_CHECK(nbr_mask->sizes() == nbr_idx.sizes(), "nbr_mask shape mismatch");
    flags |= AFM_EDGE_FLAG_HAS_MASK;
  }

  at::Tensor out = at::empty(lead_plus_dims(src_nodes, 2, {n_q, c}), src_nodes.options());
  const bool want_argmax = (red_enum == static_cast<uint32_t>(AFM_EDGE_REDUCE_MAX));
  at::Tensor argmax_idx = want_argmax
                              ? at::empty({static_cast<int64_t>(b_flat), n_q, c}, src_nodes.options().dtype(at::kInt))
                              : at::empty({0}, src_nodes.options().dtype(at::kInt));

  AfmEdgeReduceFwdArgsV1 args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEdgeReduceFwdArgsV1));
  args.flags = flags;
  args.reduce_op = red_enum;
  args.B = b_flat;
  args.N_q = static_cast<uint32_t>(n_q);
  args.N_k = static_cast<uint32_t>(n_k);
  args.K = static_cast<uint32_t>(k_nbr);
  args.C = static_cast<uint32_t>(c);
  args.src_nodes = src_nodes.data_ptr();
  args.nbr_idx = nbr_idx.data_ptr<int32_t>();
  args.edge_feat = has_ef ? edge_feat->data_ptr() : nullptr;
  args.gate = has_gate ? gate->data_ptr() : nullptr;
  args.nbr_mask = has_mask ? nbr_mask->data_ptr<float>() : nullptr;
  args.out = out.data_ptr();
  args.argmax_idx = want_argmax ? argmax_idx.data_ptr<int32_t>() : nullptr;

  int32_t rc = AFM_EDGE_OK;
  if (auto fwd_ex = resolve_edge_reduce_fwd_ex()) {
    rc = fwd_ex(&args, gate_channels, current_stream_ptr(dev_idx));
  } else {
    if (gate_channels == 1u && c != 1) {
      args.flags |= (1u << 6);  // kEdgeFlagGateScalar
    }
    rc = afm_edge_message_reduce_fwd(&args, current_stream_ptr(dev_idx));
  }
  TORCH_CHECK(rc == AFM_EDGE_OK, "afm_edge_message_reduce_fwd failed with status ", rc);
  return {out, argmax_idx};
#else
  (void)src_nodes; (void)nbr_idx; (void)edge_feat; (void)gate;
  (void)gate_sigmoid; (void)nbr_mask; (void)reduce_op;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_edge_message_reduce_bwd(
    const at::Tensor& grad_out,
    const at::Tensor& src_nodes,
    const at::Tensor& nbr_idx,
    const c10::optional<at::Tensor>& edge_feat,
    const c10::optional<at::Tensor>& gate,
    bool gate_sigmoid,
    const c10::optional<at::Tensor>& nbr_mask,
    const std::string& reduce_op,
    const at::Tensor& out,
    const c10::optional<at::Tensor>& argmax_idx) {
#ifdef AFM_TORCH_HAS_CUDA
  (void)out;
  check_edge_api_version();
  TORCH_CHECK(src_nodes.is_cuda(), "src_nodes must be a CUDA tensor");
  const int64_t dev_idx = src_nodes.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const at::ScalarType io_dt = src_nodes.scalar_type();
  TORCH_CHECK(io_dt == at::kFloat || io_dt == at::kBFloat16, "edge_message_reduce_bwd supports FP32 or BF16");
  check_cuda_dtype(grad_out, io_dt, "grad_out", dev_idx);
  check_cuda_dtype(src_nodes, io_dt, "src_nodes", dev_idx);
  check_cuda_dtype(nbr_idx, at::kInt, "nbr_idx", dev_idx);
  TORCH_CHECK(src_nodes.dim() >= 2, "src_nodes must have shape (*lead, N_k, C)");
  const uint32_t b_flat = flatten_lead_batch_u32(src_nodes, 2, "src_nodes");
  const int64_t n_k = src_nodes.size(-2);
  const int64_t c = src_nodes.size(-1);
  TORCH_CHECK(
      nbr_idx.dim() == src_nodes.dim() && lead_shapes_match(src_nodes, 2, nbr_idx, 2),
      "nbr_idx shape mismatch");
  const int64_t n_q = nbr_idx.size(-2);
  const int64_t k_nbr = nbr_idx.size(-1);
  constexpr int64_t kMaxSparseEdgeSeq = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 1;
  TORCH_CHECK(n_q >= 1 && n_q <= kMaxSparseEdgeSeq, "N_q out of range [1, INT32_MAX - 1]");
  TORCH_CHECK(n_k >= 1 && n_k <= kMaxSparseEdgeSeq, "N_k out of range [1, INT32_MAX - 1]");
  TORCH_CHECK(
      grad_out.sizes() == at::IntArrayRef(lead_plus_dims(src_nodes, 2, {n_q, c})),
      "grad_out shape mismatch");
  const uint32_t red_enum = parse_edge_reduce_op(reduce_op);

  uint32_t flags = (io_dt == at::kBFloat16) ? AFM_EDGE_FLAG_BF16_IO : 0u;
  const bool has_ef = is_nonempty_opt(edge_feat);
  if (has_ef) {
    check_cuda_dtype(*edge_feat, io_dt, "edge_feat", dev_idx);
    TORCH_CHECK(
        edge_feat->sizes() == at::IntArrayRef(lead_plus_dims(src_nodes, 2, {n_q, k_nbr, c})),
        "edge_feat shape mismatch");
    flags |= AFM_EDGE_FLAG_HAS_EDGE_FEAT;
  }
  const bool has_gate = is_nonempty_opt(gate);
  uint32_t gate_channels = 0u;
  if (has_gate) {
    check_cuda_dtype(*gate, io_dt, "gate", dev_idx);
    const auto full_shape = lead_plus_dims(src_nodes, 2, {n_q, k_nbr, c});
    const auto scalar4_shape = lead_plus_dims(src_nodes, 2, {n_q, k_nbr, 1});
    const auto scalar3_shape = lead_plus_dims(src_nodes, 2, {n_q, k_nbr});
    if (gate->sizes() == at::IntArrayRef(full_shape)) {
      gate_channels = static_cast<uint32_t>(c);
    } else if (gate->sizes() == at::IntArrayRef(scalar4_shape) ||
               gate->sizes() == at::IntArrayRef(scalar3_shape)) {
      gate_channels = 1u;
    } else {
      TORCH_CHECK(
          false,
          "gate must have shape (*lead, N_q, K, C), (*lead, N_q, K, 1), or (*lead, N_q, K)");
    }
    flags |= AFM_EDGE_FLAG_HAS_GATE;
    if (gate_sigmoid) flags |= AFM_EDGE_FLAG_GATE_SIGMOID;
  }
  const bool has_mask = is_nonempty_opt(nbr_mask);
  if (has_mask) {
    check_cuda_dtype(*nbr_mask, at::kFloat, "nbr_mask", dev_idx);
    TORCH_CHECK(nbr_mask->sizes() == nbr_idx.sizes(), "nbr_mask shape mismatch");
    flags |= AFM_EDGE_FLAG_HAS_MASK;
  }
  const bool use_argmax =
      (red_enum == static_cast<uint32_t>(AFM_EDGE_REDUCE_MAX)) && is_nonempty_opt(argmax_idx);
  if (use_argmax) {
    check_cuda_dtype(*argmax_idx, at::kInt, "argmax_idx", dev_idx);
    TORCH_CHECK(
        argmax_idx->dim() == 3 && argmax_idx->size(0) == static_cast<int64_t>(b_flat) &&
            argmax_idx->size(1) == n_q && argmax_idx->size(2) == c,
        "argmax_idx shape mismatch");
  }

  AfmEdgeQueryArgsV1 qa{};
  qa.struct_bytes = static_cast<uint32_t>(sizeof(AfmEdgeQueryArgsV1));
  qa.op_kind = static_cast<uint32_t>(AFM_EDGE_OP_REDUCE_BWD);
  qa.B = b_flat;
  qa.N_q = static_cast<uint32_t>(n_q);
  qa.N_k = static_cast<uint32_t>(n_k);
  qa.K = static_cast<uint32_t>(k_nbr);
  qa.D_or_C = static_cast<uint32_t>(c);
  qa.flags = flags;
  AfmEdgeSizesV1 sizes{};
  sizes.struct_bytes = static_cast<uint32_t>(sizeof(AfmEdgeSizesV1));
  int32_t rc = afm_edge_query_sizes(&qa, &sizes);
  TORCH_CHECK(rc == AFM_EDGE_OK, "afm_edge_query_sizes(REDUCE_BWD) failed with status ", rc);

  at::Tensor d_src = at::empty(src_nodes.sizes(), src_nodes.options());
  at::Tensor d_ef = has_ef ? at::empty(edge_feat->sizes(), src_nodes.options()) : at::empty({0}, src_nodes.options());
  at::Tensor d_gate = has_gate ? at::empty(gate->sizes(), src_nodes.options()) : at::empty({0}, src_nodes.options());
  at::Tensor scratch = alloc_aligned_u8(src_nodes.options().dtype(at::kByte), sizes.scratch_bytes);

  AfmEdgeReduceBwdArgsV1 args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEdgeReduceBwdArgsV1));
  args.flags = flags;
  args.reduce_op = red_enum;
  args.B = b_flat;
  args.N_q = static_cast<uint32_t>(n_q);
  args.N_k = static_cast<uint32_t>(n_k);
  args.K = static_cast<uint32_t>(k_nbr);
  args.C = static_cast<uint32_t>(c);
  args.d_out = grad_out.data_ptr();
  args.src_nodes = src_nodes.data_ptr();
  args.nbr_idx = nbr_idx.data_ptr<int32_t>();
  args.edge_feat = has_ef ? edge_feat->data_ptr() : nullptr;
  args.gate = has_gate ? gate->data_ptr() : nullptr;
  args.nbr_mask = has_mask ? nbr_mask->data_ptr<float>() : nullptr;
  args.argmax_idx = use_argmax ? argmax_idx->data_ptr<int32_t>() : nullptr;
  args.d_src_nodes = d_src.data_ptr();
  args.d_edge_feat = has_ef ? d_ef.data_ptr() : nullptr;
  args.d_gate = has_gate ? d_gate.data_ptr() : nullptr;
  args.scratch = (sizes.scratch_bytes > 0ULL) ? scratch.data_ptr() : nullptr;
  args.scratch_bytes = sizes.scratch_bytes;

  if (auto bwd_ex = resolve_edge_reduce_bwd_ex()) {
    rc = bwd_ex(&args, gate_channels, current_stream_ptr(dev_idx));
  } else {
    if (gate_channels == 1u && c != 1) {
      args.flags |= (1u << 6);  // kEdgeFlagGateScalar
    }
    rc = afm_edge_message_reduce_bwd(&args, current_stream_ptr(dev_idx));
  }
  TORCH_CHECK(rc == AFM_EDGE_OK, "afm_edge_message_reduce_bwd failed with status ", rc);
  return {d_src, d_ef, d_gate};
#else
  (void)grad_out; (void)src_nodes; (void)nbr_idx; (void)edge_feat; (void)gate;
  (void)gate_sigmoid; (void)nbr_mask; (void)reduce_op; (void)out; (void)argmax_idx;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

// ---------------------------------------------------------------------------
// Wave 16-I additive bridge exports (dlsym-resolved for graceful fallback)
// ---------------------------------------------------------------------------

int64_t py_pf_grad_version_v1() {
#ifdef AFM_TORCH_HAS_CUDA
  auto fn = resolve_pf_grad_version_v1();
  if (!fn) return 0;
  return static_cast<int64_t>(fn());
#else
  return 0;
#endif
}

#ifdef AFM_TORCH_HAS_CUDA
inline AfmPfGradSpecV1 parse_pf_grad_spec_dict(const py::dict& d) {
  AfmPfGradSpecV1 s{};
  s.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfGradSpecV1));
  auto get_u32 = [&](const char* k, uint32_t def = 0u) -> uint32_t {
    if (!d.contains(k) || d[k].is_none()) return def;
    const int64_t v = d[k].cast<int64_t>();
    TORCH_CHECK(
        v >= 0 && v <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
        "pf_grad spec field '", k, "' out of uint32 range: ", v);
    return static_cast<uint32_t>(v);
  };
  auto get_u8 = [&](const char* k, uint8_t def = 0u) -> uint8_t {
    if (!d.contains(k) || d[k].is_none()) return def;
    const int64_t v = d[k].cast<int64_t>();
    TORCH_CHECK(
        v >= 0 && v <= static_cast<int64_t>(std::numeric_limits<uint8_t>::max()),
        "pf_grad spec field '", k, "' out of uint8 range: ", v);
    return static_cast<uint8_t>(v);
  };
  s.kind = get_u32("kind", 0u);
  s.flags = get_u32("flags", 0u);
  s.segment_blocks = get_u32("segment_blocks", 0u);
  s.n_atoms = get_u32("n_atoms", 0u);
  s.half_window = get_u32("half_window", 0u);
  s.kv_mode = get_u32("kv_mode", 0u);
  s.ffn_mode = get_u32("ffn_mode", 0u);
  s.c_s_cond = get_u32("c_s_cond", 0u);
  s.rope_width = get_u32("rope_width", 0u);
  s.rope_layout = get_u8("rope_layout", 0u);
  s.rope_is_bf16 = get_u8("rope_is_bf16", 0u);
  s.clamp_k_window = get_u8("clamp_k_window", 0u);
  s.save_o_res = get_u8("save_o_res", 0u);
  s.has_qk_norm = get_u8("has_qk_norm", 0u);
  s.has_post_ln = get_u8("has_post_ln", 0u);
  s.has_gate = get_u8("has_gate", 0u);
  return s;
}

inline AfmPfConfig parse_pf_cfg_dict(const py::dict& d, bool has_dev, int64_t dev_idx) {
  auto get_i64 = [&](const char* k, int64_t def = 0) -> int64_t {
    return d.contains(k) && !d[k].is_none() ? d[k].cast<int64_t>() : def;
  };
  auto get_f64 = [&](const char* k, double def = 0.0) -> double {
    return d.contains(k) && !d[k].is_none() ? d[k].cast<double>() : def;
  };
  auto get_bool = [&](const char* k, bool def = false) -> bool {
    return d.contains(k) && !d[k].is_none() ? d[k].cast<bool>() : def;
  };
  const int64_t c_s = get_i64("C_s", 0);
  const int64_t tf_i = get_i64("trans_factor", 4);
  AfmPfConfig cfg = make_config(
      get_i64("model_kind", AFM_PF_MODEL_AF3),
      get_i64("op_flags", 0),
      get_i64("L", 1),
      get_i64("B_samples", 1),
      get_i64("N_msa", 0),
      get_i64("num_blocks", 1),
      get_i64("C_z", 0),
      get_i64("C_z_mid", 0),
      c_s,
      get_i64("C_m", 0),
      get_i64("H_tri", 0),
      get_i64("D_tri", 0),
      get_i64("H_s", 0),
      get_i64("D_s", 0),
      get_i64("H_m", 0),
      get_i64("D_m", 0),
      tf_i,
      get_f64("ln_eps_f32", 1e-5),
      get_bool("norm_has_offset", true),
      get_i64("arch_id", 0),
      has_dev,
      dev_idx,
      get_i64("vram_budget_bytes", 0));
  if (d.contains("c_s_cond") && !d["c_s_cond"].is_none()) {
    set_cfg_c_s_cond_if_asym(cfg, c_s, get_i64("c_s_cond", 0));
  }
  if (d.contains("single_trans_factor") && !d["single_trans_factor"].is_none()) {
    const int64_t st_tf = get_i64("single_trans_factor", 0);
    TORCH_CHECK(st_tf == 0 || st_tf == 2 || st_tf == 4 || (st_tf > 0 && st_tf <= 8),
                "pf_grad cfg field 'single_trans_factor' out of supported range: ", st_tf);
    if (st_tf > 0 && st_tf != tf_i) {
      afm_pf_set_single_trans_factor(&cfg, static_cast<uint32_t>(st_tf));
    }
  } else if (d.contains("single_trans_hidden") && !d["single_trans_hidden"].is_none()) {
    set_cfg_single_trans_factor_if_asym(
        cfg, c_s, get_i64("single_trans_hidden", 0), static_cast<uint32_t>(tf_i));
  }
  return cfg;
}

inline c10::optional<at::Tensor> opt_cuda_contig_checked(
    const c10::optional<at::Tensor>& opt,
    at::ScalarType expected,
    const char* name,
    int64_t dev_idx,
    int64_t expected_numel = -1) {
  if (!is_nonempty_opt(opt)) return c10::nullopt;
  TORCH_CHECK(opt->is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(opt->get_device() == dev_idx, name, " must reside on CUDA device ", dev_idx);
  TORCH_CHECK(opt->scalar_type() == expected, name, " must have dtype ", expected, ", got ", opt->scalar_type());
  at::Tensor c = opt->is_contiguous() ? *opt : opt->contiguous();
  if (expected_numel >= 0) {
    TORCH_CHECK(c.numel() == expected_numel, name, " numel mismatch: expected ", expected_numel, ", got ", c.numel());
  }
  return c;
}

inline at::Tensor cuda_contig_checked(
    const at::Tensor& t,
    at::ScalarType expected,
    const char* name,
    int64_t dev_idx,
    int64_t expected_numel = -1) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.get_device() == dev_idx, name, " must reside on CUDA device ", dev_idx);
  TORCH_CHECK(t.scalar_type() == expected, name, " must have dtype ", expected, ", got ", t.scalar_type());
  at::Tensor c = t.is_contiguous() ? t : t.contiguous();
  if (expected_numel >= 0) {
    TORCH_CHECK(c.numel() == expected_numel, name, " numel mismatch: expected ", expected_numel, ", got ", c.numel());
  }
  return c;
}

inline void validate_pf_grad_tensors(
    const AfmPfGradSpecV1& spec,
    const AfmPfConfig& cfg,
    bool is_bwd,
    int64_t dev_idx,
    const at::Tensor& x_primary,
    const c10::optional<at::Tensor>& x_aux,
    const c10::optional<at::Tensor>& x_cond,
    const c10::optional<at::Tensor>& x_bias,
    const c10::optional<at::Tensor>& y_or_dy_primary,
    const c10::optional<at::Tensor>& dy_aux,
    const c10::optional<at::Tensor>& seq_mask_u8,
    const c10::optional<at::Tensor>& pair_mask_2d_u8,
    const c10::optional<at::Tensor>& msa_mask_u8,
    const c10::optional<at::Tensor>& seq_weights_f32,
    at::Tensor* out_x_primary,
    c10::optional<at::Tensor>* out_x_aux,
    c10::optional<at::Tensor>* out_x_cond,
    c10::optional<at::Tensor>* out_x_bias,
    at::Tensor* out_dy_primary,
    c10::optional<at::Tensor>* out_dy_aux,
    c10::optional<at::Tensor>* out_seq_m,
    c10::optional<at::Tensor>* out_pair_m,
    c10::optional<at::Tensor>* out_msa_m,
    c10::optional<at::Tensor>* out_seq_w,
    bool* out_pf_has_single) {
  const int64_t B = cfg.B_samples ? static_cast<int64_t>(cfg.B_samples) : 1;
  const int64_t L = static_cast<int64_t>(cfg.L);
  const int64_t N_msa = static_cast<int64_t>(cfg.N_msa);
  const int64_t C_z = static_cast<int64_t>(cfg.C_z);
  const int64_t C_s = static_cast<int64_t>(cfg.C_s);
  const int64_t C_m = static_cast<int64_t>(cfg.C_m);
  const int64_t H_s = static_cast<int64_t>(cfg.H_s);
  const int64_t D_s = static_cast<int64_t>(cfg.D_s);
  const int64_t n_atoms = spec.n_atoms ? static_cast<int64_t>(spec.n_atoms) : L;
  const int64_t Cc = spec.c_s_cond > 0u ? static_cast<int64_t>(spec.c_s_cond)
                                       : static_cast<int64_t>(afm_pf_get_c_s_cond(&cfg));
  const int64_t W = (n_atoms + 31) / 32;
  const bool pf_has_single =
      (spec.kind == AFM_PF_GRAD_KIND_PAIRFORMER) &&
      (((cfg.op_flags & AFM_PF_OP_SINGLE_APB) != 0ULL) || (cfg.model_kind == AFM_PF_MODEL_DIFFUSION));
  *out_pf_has_single = pf_has_single;

  int64_t prim_numel = 0;
  int64_t aux_numel = -1;
  int64_t cond_numel = -1;
  int64_t bias_numel = -1;
  bool aux_required = false;
  bool cond_required = false;
  at::ScalarType cond_dt = at::kBFloat16;
  at::ScalarType bias_dt = at::kBFloat16;

  if (spec.kind == AFM_PF_GRAD_KIND_PAIRFORMER) {
    prim_numel = L * L * C_z;
    if (pf_has_single) {
      aux_required = true;
      aux_numel = L * C_s;
    }
  } else if (spec.kind == AFM_PF_GRAD_KIND_MSA) {
    prim_numel = N_msa * L * C_m;
    aux_required = true;
    aux_numel = L * L * C_z;
  } else if (spec.kind == AFM_PF_GRAD_KIND_DIFF) {
    prim_numel = B * L * C_s;
    const bool bcast_s = ((spec.flags & AFM_PF_GRAD_FLAG_BROADCAST_SCOND) != 0u) ||
                         ((cfg.op_flags & AFM_PF_OP_DIFF_SCOND_BROADCAST_B) != 0ULL);
    const bool per_blk = ((spec.flags & AFM_PF_GRAD_FLAG_PER_BLOCK_BIAS) != 0u) ||
                         ((cfg.op_flags & AFM_PF_OP_SINGLE_PER_BLOCK_BIAS) != 0ULL);
    const bool eff_precomp = ((spec.flags & AFM_PF_GRAD_FLAG_PRECOMP_BIAS) != 0u) ||
                             ((cfg.op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL);
    cond_required = true;
    cond_numel = (bcast_s ? L : B * L) * Cc;
    if (eff_precomp) {
      TORCH_CHECK(!is_nonempty_opt(x_aux),
                  "DIFF x_aux (z_in) is unused when precomputed bias is enabled");
    } else {
      aux_required = true;
      aux_numel = L * L * C_z;
    }
    bias_numel = (per_blk ? static_cast<int64_t>(cfg.num_blocks) : 1) * H_s * L * L;
  } else if (spec.kind == AFM_PF_GRAD_KIND_ATOM_WINDOW) {
    prim_numel = B * n_atoms * C_s;
    const bool bcast_s = ((spec.flags & AFM_PF_GRAD_FLAG_BROADCAST_SCOND) != 0u);
    const bool per_blk = ((spec.flags & AFM_PF_GRAD_FLAG_PER_BLOCK_BIAS) != 0u);
    const bool eff_precomp = ((spec.flags & AFM_PF_GRAD_FLAG_PRECOMP_BIAS) != 0u) ||
                             ((cfg.op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL);
    cond_required = true;
    cond_numel = (bcast_s ? n_atoms : B * n_atoms) * Cc;
    if (eff_precomp) {
      TORCH_CHECK(!is_nonempty_opt(x_aux),
                  "ATOM_WINDOW x_aux (z_atom) is unused when precomputed bias is enabled");
    } else {
      aux_required = true;
      aux_numel = W * 32 * 128 * C_z;
    }
    bias_numel = (per_blk ? static_cast<int64_t>(cfg.num_blocks) : 1) * W * H_s * 32 * 128;
  } else if (spec.kind == AFM_PF_GRAD_KIND_ATOM_SWA) {
    prim_numel = B * n_atoms * C_s;
    const bool mod_pre = ((spec.flags & AFM_PF_GRAD_FLAG_USE_MOD_PRECOMP) != 0u);
    const bool mod_bcast = ((spec.flags & AFM_PF_GRAD_FLAG_MOD_BCAST_B) != 0u);
    const bool rope_bcast = ((spec.flags & AFM_PF_GRAD_FLAG_ROPE_BCAST_B) != 0u);
    const int64_t U = mod_bcast ? n_atoms : B * n_atoms;
    const int64_t eff_w = spec.rope_width > 0u ? static_cast<int64_t>(spec.rope_width)
                                               : ((spec.rope_layout == 1u) ? D_s : (D_s / 2));
    aux_required = true;
    aux_numel = mod_pre ? (static_cast<int64_t>(cfg.num_blocks) * U * 6 * C_s) : (U * Cc);
    cond_dt = spec.rope_is_bf16 ? at::kBFloat16 : at::kFloat;
    bias_dt = cond_dt;
    cond_numel = (rope_bcast ? n_atoms : B * n_atoms) * eff_w;
    bias_numel = cond_numel;
  }

  *out_x_primary = cuda_contig_checked(x_primary, at::kBFloat16, "x_primary", dev_idx, prim_numel);
  if (is_bwd) {
    TORCH_CHECK(y_or_dy_primary.has_value(), "dy_primary is required for backward");
    *out_dy_primary = cuda_contig_checked(*y_or_dy_primary, at::kBFloat16, "dy_primary", dev_idx, prim_numel);
  }
  if (aux_required) {
    TORCH_CHECK(is_nonempty_opt(x_aux), "x_aux is required for selected grad kind");
  }
  *out_x_aux = opt_cuda_contig_checked(x_aux, at::kBFloat16, "x_aux", dev_idx, aux_numel);
  if (is_bwd && (pf_has_single || spec.kind == AFM_PF_GRAD_KIND_MSA)) {
    TORCH_CHECK(is_nonempty_opt(dy_aux), "dy_aux is required for selected grad kind");
    *out_dy_aux = opt_cuda_contig_checked(dy_aux, at::kBFloat16, "dy_aux", dev_idx, aux_numel);
  } else if (is_bwd && is_nonempty_opt(dy_aux)) {
    *out_dy_aux = opt_cuda_contig_checked(dy_aux, at::kBFloat16, "dy_aux", dev_idx, aux_numel);
  }
  if (cond_required) {
    TORCH_CHECK(is_nonempty_opt(x_cond), "x_cond is required for selected grad kind");
  }
  *out_x_cond = opt_cuda_contig_checked(x_cond, cond_dt, "x_cond", dev_idx, cond_numel);
  *out_x_bias = opt_cuda_contig_checked(x_bias, bias_dt, "x_bias", dev_idx, bias_numel);
  if (spec.kind == AFM_PF_GRAD_KIND_ATOM_SWA) {
    TORCH_CHECK(out_x_cond->has_value() == out_x_bias->has_value(),
                "AtomSWA rope_cos (x_cond) and rope_sin (x_bias) must both be provided or both omitted");
  }
  const int64_t seq_m_numel =
      (spec.kind >= AFM_PF_GRAD_KIND_ATOM_WINDOW)
          ? (((spec.flags & AFM_PF_GRAD_FLAG_MASK_BATCH) != 0u) ? (B * n_atoms) : n_atoms)
          : L;
  *out_seq_m = opt_cuda_contig_checked(seq_mask_u8, at::kByte, "seq_mask_u8", dev_idx, seq_m_numel);
  *out_pair_m = opt_cuda_contig_checked(
      pair_mask_2d_u8, at::kByte, "pair_mask_2d_u8", dev_idx,
      (spec.kind <= AFM_PF_GRAD_KIND_DIFF) ? (L * L) : -1);
  if (spec.kind == AFM_PF_GRAD_KIND_ATOM_WINDOW) {
    *out_msa_m = opt_cuda_contig_checked(msa_mask_u8, at::kInt, "q_win_start", dev_idx, W);
    *out_seq_w = opt_cuda_contig_checked(seq_weights_f32, at::kInt, "k_win_start", dev_idx, W);
  } else {
    *out_msa_m = opt_cuda_contig_checked(
        msa_mask_u8, at::kByte, "msa_mask_u8", dev_idx,
        (spec.kind == AFM_PF_GRAD_KIND_MSA) ? (N_msa * L) : -1);
    *out_seq_w = opt_cuda_contig_checked(
        seq_weights_f32, at::kFloat, "seq_weights_f32", dev_idx,
        (spec.kind == AFM_PF_GRAD_KIND_MSA) ? N_msa : -1);
  }
}

inline const void* opt_ptr(const c10::optional<at::Tensor>& t) {
  return is_nonempty_opt(t) ? t->data_ptr() : nullptr;
}

inline void* opt_mut_ptr(const c10::optional<at::Tensor>& t) {
  return is_nonempty_opt(t) ? t->data_ptr() : nullptr;
}
#endif

py::dict py_pf_grad_query_v1(const py::dict& spec_dict, const py::dict& cfg_dict) {
#ifdef AFM_TORCH_HAS_CUDA
  auto fn = resolve_pf_grad_query_v1();
  TORCH_CHECK(fn != nullptr, "afm_pf_grad_query_v1 unavailable in loaded core library");
  const AfmPfGradSpecV1 spec = parse_pf_grad_spec_dict(spec_dict);
  const AfmPfConfig cfg = parse_pf_cfg_dict(cfg_dict, /*has_dev=*/false, /*dev_idx=*/0);
  AfmPfGradSizesV1 sz{};
  sz.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfGradSizesV1));
  const int32_t rc = fn(&spec, &cfg, &sz);
  py::dict out;
  out["status"] = static_cast<int64_t>(rc);
  out["tape_bytes"] = static_cast<int64_t>(sz.tape_bytes);
  out["fwd_scratch_bytes"] = static_cast<int64_t>(sz.fwd_scratch_bytes);
  out["bwd_scratch_bytes"] = static_cast<int64_t>(sz.bwd_scratch_bytes);
  out["cublas_ws_bytes"] = static_cast<int64_t>(sz.cublas_ws_bytes);
  out["num_segments"] = static_cast<int64_t>(sz.num_segments);
  out["boundary_slots"] = static_cast<int64_t>(sz.boundary_slots);
  out["intra_slots"] = static_cast<int64_t>(sz.intra_slots);
  out["route_caps"] = static_cast<int64_t>(sz.route_caps);
  out["full_t0_tape_bytes"] = static_cast<int64_t>(sz.full_t0_tape_bytes);
  out["plan_hash_u64"] = static_cast<uint64_t>(sz.plan_hash_u64);
  out["o_res_bytes"] = static_cast<int64_t>(sz.o_res_bytes);
  return out;
#else
  (void)spec_dict; (void)cfg_dict;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return py::dict();
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_pf_grad_save_v1(
    const py::dict& spec_dict,
    const py::dict& cfg_dict,
    const at::Tensor& slab,
    const at::Tensor& cublas_ws,
    const at::Tensor& x_primary,
    const c10::optional<at::Tensor>& x_aux,
    const c10::optional<at::Tensor>& x_cond,
    const c10::optional<at::Tensor>& x_bias,
    const c10::optional<at::Tensor>& seq_mask_u8,
    const c10::optional<at::Tensor>& pair_mask_2d_u8,
    const c10::optional<at::Tensor>& msa_mask_u8,
    const c10::optional<at::Tensor>& seq_weights_f32) {
#ifdef AFM_TORCH_HAS_CUDA
  auto q_fn = resolve_pf_grad_query_v1();
  auto s_fn = resolve_pf_grad_save_v1();
  TORCH_CHECK(q_fn && s_fn, "afm_pf_grad_{query,save}_v1 unavailable in loaded core library");
  TORCH_CHECK(x_primary.is_cuda(), "x_primary must be a CUDA tensor");
  const int64_t dev_idx = x_primary.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  check_cuda_u8_aligned(slab, "slab", dev_idx, /*check_align=*/true);
  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);
  const AfmPfGradSpecV1 spec = parse_pf_grad_spec_dict(spec_dict);
  const AfmPfConfig cfg = parse_pf_cfg_dict(cfg_dict, /*has_dev=*/true, dev_idx);
  AfmPfGradSizesV1 sz{};
  sz.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfGradSizesV1));
  const int32_t qrc = q_fn(&spec, &cfg, &sz);
  TORCH_CHECK(
      qrc == AFM_PF_OK,
      "afm_pf_grad_query_v1 failed with status ",
      qrc,
      " (",
      afm_pf_status_str(qrc, cfg.arch_id, cfg.op_flags),
      ")");

  const at::TensorOptions u8_opts = x_primary.options().dtype(at::kByte);
  at::Tensor x_primary_c, unused_dy_c;
  c10::optional<at::Tensor> x_aux_c, x_cond_c, x_bias_c, unused_dy_aux_c;
  c10::optional<at::Tensor> seq_m_c, pair_m_c, msa_m_c, seq_w_c;
  bool pf_has_single = false;
  validate_pf_grad_tensors(
      spec, cfg, /*is_bwd=*/false, dev_idx,
      x_primary, x_aux, x_cond, x_bias, c10::nullopt, c10::nullopt,
      seq_mask_u8, pair_mask_2d_u8, msa_mask_u8, seq_weights_f32,
      &x_primary_c, &x_aux_c, &x_cond_c, &x_bias_c, &unused_dy_c, &unused_dy_aux_c,
      &seq_m_c, &pair_m_c, &msa_m_c, &seq_w_c, &pf_has_single);
  at::Tensor tape = alloc_aligned_u8(u8_opts, sz.tape_bytes);
  at::Tensor scratch = alloc_aligned_u8(u8_opts, sz.fwd_scratch_bytes);
  at::Tensor y_primary = at::empty_like(x_primary_c);
  at::Tensor y_aux = (is_nonempty_opt(x_aux_c) && (pf_has_single || spec.kind == AFM_PF_GRAD_KIND_MSA))
                         ? at::empty_like(*x_aux_c)
                         : at::empty({0}, x_primary_c.options());

  AfmPfGradCallV1 call{};
  call.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfGradCallV1));
  call.spec = &spec;
  call.cfg = &cfg;
  call.slab = slab.data_ptr();
  call.slab_bytes = static_cast<uint64_t>(slab.numel());
  call.tape = AfmBufV1{tape.numel() > 0 ? tape.data_ptr() : nullptr, static_cast<uint64_t>(tape.numel())};
  call.scratch = AfmBufV1{scratch.numel() > 0 ? scratch.data_ptr() : nullptr, static_cast<uint64_t>(scratch.numel())};
  call.cublas_ws = AfmBufV1{cublas_ws.data_ptr(), static_cast<uint64_t>(cublas_ws.numel())};
  call.seq_mask_u8 = opt_ptr(seq_m_c);
  call.pair_mask_2d_u8 = opt_ptr(pair_m_c);
  call.msa_mask_u8 = opt_ptr(msa_m_c);
  call.seq_weights_f32 = opt_ptr(seq_w_c);
  call.x_primary = x_primary_c.data_ptr();
  call.x_aux = opt_ptr(x_aux_c);
  call.x_cond = opt_ptr(x_cond_c);
  call.x_bias = opt_ptr(x_bias_c);
  call.y_or_dy_primary = y_primary.data_ptr();
  call.y_or_dy_aux = (y_aux.numel() > 0) ? y_aux.data_ptr() : nullptr;

  const int32_t rc = s_fn(&call, current_stream_ptr(dev_idx));
  TORCH_CHECK(
      rc == AFM_PF_OK,
      "afm_pf_grad_save_v1 failed with status ",
      rc,
      " (",
      afm_pf_status_str(rc, cfg.arch_id, cfg.op_flags),
      ")");
  return {y_primary, y_aux, tape};
#else
  (void)spec_dict; (void)cfg_dict; (void)slab; (void)cublas_ws;
  (void)x_primary; (void)x_aux; (void)x_cond; (void)x_bias;
  (void)seq_mask_u8; (void)pair_mask_2d_u8; (void)msa_mask_u8; (void)seq_weights_f32;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> py_pf_grad_bwd_v1(
    const py::dict& spec_dict,
    const py::dict& cfg_dict,
    const at::Tensor& slab,
    const at::Tensor& cublas_ws,
    const at::Tensor& tape,
    const at::Tensor& x_primary,
    const c10::optional<at::Tensor>& x_aux,
    const c10::optional<at::Tensor>& x_cond,
    const c10::optional<at::Tensor>& x_bias,
    const at::Tensor& dy_primary,
    const c10::optional<at::Tensor>& dy_aux,
    const c10::optional<at::Tensor>& seq_mask_u8,
    const c10::optional<at::Tensor>& pair_mask_2d_u8,
    const c10::optional<at::Tensor>& msa_mask_u8,
    const c10::optional<at::Tensor>& seq_weights_f32,
    bool need_dx_aux = false,
    bool need_dx_cond = false,
    bool need_dx_bias = false) {
#ifdef AFM_TORCH_HAS_CUDA
  auto q_fn = resolve_pf_grad_query_v1();
  auto b_fn = resolve_pf_grad_bwd_v1();
  TORCH_CHECK(q_fn && b_fn, "afm_pf_grad_{query,bwd}_v1 unavailable in loaded core library");
  TORCH_CHECK(x_primary.is_cuda(), "x_primary must be a CUDA tensor");
  const int64_t dev_idx = x_primary.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  check_cuda_u8_aligned(slab, "slab", dev_idx, /*check_align=*/true);
  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);
  check_cuda_u8_aligned(tape, "tape", dev_idx, /*check_align=*/true);
  const AfmPfGradSpecV1 spec = parse_pf_grad_spec_dict(spec_dict);
  const AfmPfConfig cfg = parse_pf_cfg_dict(cfg_dict, /*has_dev=*/true, dev_idx);
  AfmPfGradSizesV1 sz{};
  sz.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfGradSizesV1));
  const int32_t qrc = q_fn(&spec, &cfg, &sz);
  TORCH_CHECK(
      qrc == AFM_PF_OK,
      "afm_pf_grad_query_v1 failed with status ",
      qrc,
      " (",
      afm_pf_status_str(qrc, cfg.arch_id, cfg.op_flags),
      ")");

  if (spec.kind == AFM_PF_GRAD_KIND_ATOM_SWA) {
    TORCH_CHECK(!need_dx_cond && !need_dx_bias,
                "AtomSWA backward does not support RoPE cos/sin gradients");
  }
  const at::TensorOptions u8_opts = x_primary.options().dtype(at::kByte);
  at::Tensor x_primary_c, dy_primary_c;
  c10::optional<at::Tensor> x_aux_c, x_cond_c, x_bias_c, dy_aux_c;
  c10::optional<at::Tensor> seq_m_c, pair_m_c, msa_m_c, seq_w_c;
  bool pf_has_single = false;
  validate_pf_grad_tensors(
      spec, cfg, /*is_bwd=*/true, dev_idx,
      x_primary, x_aux, x_cond, x_bias, dy_primary, dy_aux,
      seq_mask_u8, pair_mask_2d_u8, msa_mask_u8, seq_weights_f32,
      &x_primary_c, &x_aux_c, &x_cond_c, &x_bias_c, &dy_primary_c, &dy_aux_c,
      &seq_m_c, &pair_m_c, &msa_m_c, &seq_w_c, &pf_has_single);
  const bool accum_dx = (spec.flags & AFM_PF_GRAD_FLAG_ACCUM_DX) != 0u;
  const bool require_dx_aux_buf = pf_has_single || (spec.kind == AFM_PF_GRAD_KIND_MSA);
  const bool eff_precomp =
      (spec.kind == AFM_PF_GRAD_KIND_DIFF || spec.kind == AFM_PF_GRAD_KIND_ATOM_WINDOW) &&
      (((spec.flags & AFM_PF_GRAD_FLAG_PRECOMP_BIAS) != 0u) ||
       ((cfg.op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL));
  const bool aux_grad_supported =
      require_dx_aux_buf ||
      (spec.kind == AFM_PF_GRAD_KIND_ATOM_SWA) ||
      ((spec.kind == AFM_PF_GRAD_KIND_DIFF || spec.kind == AFM_PF_GRAD_KIND_ATOM_WINDOW) &&
       !eff_precomp);
  if (need_dx_aux && !aux_grad_supported) {
    TORCH_CHECK(false, "dx_aux requested for a gradient mode that does not produce an aux gradient");
  }
  auto alloc_grad_like = [&](const at::Tensor& ref) {
    return accum_dx ? at::zeros_like(ref) : at::empty_like(ref);
  };
  at::Tensor scratch = alloc_aligned_u8(u8_opts, sz.bwd_scratch_bytes);
  at::Tensor dx_primary = alloc_grad_like(x_primary_c);
  at::Tensor dx_aux = ((need_dx_aux || require_dx_aux_buf) && aux_grad_supported && is_nonempty_opt(x_aux_c))
                          ? (accum_dx || (need_dx_aux && !require_dx_aux_buf)
                                 ? at::zeros_like(*x_aux_c)
                                 : alloc_grad_like(*x_aux_c))
                          : at::empty({0}, x_primary_c.options());
  at::Tensor dx_cond = (need_dx_cond && is_nonempty_opt(x_cond_c))
                           ? at::zeros_like(*x_cond_c)
                           : at::empty({0}, x_primary_c.options());
  at::Tensor dx_bias = (need_dx_bias && is_nonempty_opt(x_bias_c))
                           ? at::zeros_like(*x_bias_c)
                           : at::empty({0}, x_primary_c.options());

  AfmPfGradCallV1 call{};
  call.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfGradCallV1));
  call.spec = &spec;
  call.cfg = &cfg;
  call.slab = slab.data_ptr();
  call.slab_bytes = static_cast<uint64_t>(slab.numel());
  call.tape = AfmBufV1{tape.numel() > 0 ? tape.data_ptr() : nullptr, static_cast<uint64_t>(tape.numel())};
  call.scratch = AfmBufV1{scratch.numel() > 0 ? scratch.data_ptr() : nullptr, static_cast<uint64_t>(scratch.numel())};
  call.cublas_ws = AfmBufV1{cublas_ws.data_ptr(), static_cast<uint64_t>(cublas_ws.numel())};
  call.seq_mask_u8 = opt_ptr(seq_m_c);
  call.pair_mask_2d_u8 = opt_ptr(pair_m_c);
  call.msa_mask_u8 = opt_ptr(msa_m_c);
  call.seq_weights_f32 = opt_ptr(seq_w_c);
  call.x_primary = x_primary_c.data_ptr();
  call.x_aux = opt_ptr(x_aux_c);
  call.x_cond = opt_ptr(x_cond_c);
  call.x_bias = opt_ptr(x_bias_c);
  call.y_or_dy_primary = dy_primary_c.data_ptr();
  call.y_or_dy_aux = opt_mut_ptr(dy_aux_c);
  call.dx_primary = dx_primary.data_ptr();
  call.dx_aux = (dx_aux.numel() > 0) ? dx_aux.data_ptr() : nullptr;
  call.dx_cond = (dx_cond.numel() > 0) ? dx_cond.data_ptr() : nullptr;
  call.dx_bias = (dx_bias.numel() > 0) ? dx_bias.data_ptr() : nullptr;

  const int32_t rc = b_fn(&call, current_stream_ptr(dev_idx));
  TORCH_CHECK(
      rc == AFM_PF_OK,
      "afm_pf_grad_bwd_v1 failed with status ",
      rc,
      " (",
      afm_pf_status_str(rc, cfg.arch_id, cfg.op_flags),
      ")");
  if (!need_dx_aux && require_dx_aux_buf) {
    dx_aux = at::empty({0}, x_primary_c.options());
  }
  return {dx_primary, dx_aux, dx_cond, dx_bias};
#else
  (void)spec_dict; (void)cfg_dict; (void)slab; (void)cublas_ws; (void)tape;
  (void)x_primary; (void)x_aux; (void)x_cond; (void)x_bias;
  (void)dy_primary; (void)dy_aux;
  (void)seq_mask_u8; (void)pair_mask_2d_u8; (void)msa_mask_u8; (void)seq_weights_f32;
  (void)need_dx_aux; (void)need_dx_cond; (void)need_dx_bias;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

py::dict py_pf_grad_route_stats_v1(bool reset = false) {
#ifdef AFM_TORCH_HAS_CUDA
  auto fn = resolve_pf_grad_route_stats_v1();
  TORCH_CHECK(fn != nullptr, "afm_pf_grad_route_stats_v1 unavailable in loaded core library");
  AfmPfGradRouteStatsV1 st{};
  st.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfGradRouteStatsV1));
  const int32_t rc = fn(&st, reset ? 1u : 0u);
  TORCH_CHECK(
      rc == AFM_PF_OK,
      "afm_pf_grad_route_stats_v1 failed with status ",
      rc,
      " (",
      afm_pf_status_str(rc),
      ")");
  py::dict out;
  out["last_kind"] = static_cast<int64_t>(st.last_kind);
  out["last_route_reason"] = static_cast<int64_t>(st.last_route_reason);
  out["tc_path_hits"] = static_cast<int64_t>(st.tc_path_hits);
  out["scalar_fallback_hits"] = static_cast<int64_t>(st.scalar_fallback_hits);
  out["fast_f1_hits"] = static_cast<int64_t>(st.fast_f1_hits);
  out["wide_f1_hits"] = static_cast<int64_t>(st.wide_f1_hits);
  out["scalar_f1_hits"] = static_cast<int64_t>(st.scalar_f1_hits);
  out["fused_dbwb_hits"] = static_cast<int64_t>(st.fused_dbwb_hits);
  return out;
#else
  (void)reset;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return py::dict();
#endif
}

py::dict py_w8_query_v1(
    int64_t format,
    int64_t flags,
    int64_t out_features,
    int64_t in_features,
    int64_t role = 0,
    int64_t scale_dtype = 0,
    int64_t m_tokens = 0,
    int64_t arch_id = 0) {
#ifdef AFM_TORCH_HAS_CUDA
  auto fn = resolve_w8_query_v1();
  TORCH_CHECK(fn != nullptr, "afm_core_w8_query_v1 unavailable in loaded core library");
  AfmW8RowV1 row{};
  row.out_features = static_cast<uint32_t>(out_features);
  row.in_features = static_cast<uint32_t>(in_features);
  row.role = static_cast<uint32_t>(role);
  row.scale_dtype = static_cast<uint8_t>(scale_dtype);
  row.has_bias = ((flags & AFM_W8_FLAG_HAS_BIAS) != 0) ? 1u : 0u;
  AfmW8PlanV1 plan{};
  plan.struct_bytes = static_cast<uint32_t>(sizeof(AfmW8PlanV1));
  plan.api_version = AFM_W8_VERSION;
  plan.format = static_cast<uint32_t>(format);
  plan.flags = static_cast<uint32_t>(flags);
  plan.m_tokens = static_cast<uint32_t>(m_tokens);
  plan.arch_id = resolve_arch_id(arch_id, /*has_dev=*/false, /*dev_idx=*/0);
  plan.row_desc = &row;
  const int32_t rc = fn(&plan);
  py::dict out;
  out["status"] = static_cast<int64_t>(rc);
  out["slab_bytes"] = static_cast<int64_t>(plan.slab_bytes);
  out["padded_in"] = static_cast<int64_t>(row.padded_in);
  out["n_groups"] = static_cast<int64_t>(row.n_groups);
  out["weight_off"] = static_cast<int64_t>(row.weight_off);
  out["scale_off"] = static_cast<int64_t>(row.scale_off);
  out["bias_off"] = static_cast<int64_t>(row.bias_off);
  out["weight_bytes"] = static_cast<int64_t>(row.weight_bytes);
  out["scale_bytes"] = static_cast<int64_t>(row.scale_bytes);
  return out;
#else
  (void)format; (void)flags; (void)out_features; (void)in_features;
  (void)role; (void)scale_dtype; (void)m_tokens; (void)arch_id;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return py::dict();
#endif
}

at::Tensor py_w8_pack_v1(
    const at::Tensor& src_w,
    const c10::optional<at::Tensor>& src_bias,
    int64_t format,
    int64_t flags,
    int64_t role = 0,
    int64_t scale_dtype = 0,
    int64_t arch_id = 0) {
#ifdef AFM_TORCH_HAS_CUDA
  auto q_fn = resolve_w8_query_v1();
  auto p_fn = resolve_w8_pack_v1();
  TORCH_CHECK(q_fn && p_fn, "afm_core_w8_{query,pack}_v1 unavailable in loaded core library");
  TORCH_CHECK(src_w.is_cuda() && src_w.dim() == 2, "src_w must be a 2D CUDA tensor [out, in]");
  TORCH_CHECK(!src_w.requires_grad(), "W8 precision firewall: src_w must not require gradients");
  const int64_t dev_idx = src_w.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const bool src_fp32 = (src_w.scalar_type() == at::kFloat);
  TORCH_CHECK(src_fp32 || src_w.scalar_type() == at::kBFloat16, "src_w must be BF16 or FP32");
  check_cuda_dtype(src_w, src_w.scalar_type(), "src_w", dev_idx);
  const bool has_bias = is_nonempty_opt(src_bias);
  if (has_bias) {
    TORCH_CHECK(!src_bias->requires_grad(), "W8 precision firewall: src_bias must not require gradients");
    check_cuda_dtype(*src_bias, at::kFloat, "src_bias", dev_idx);
    TORCH_CHECK(src_bias->dim() == 1 && src_bias->size(0) == src_w.size(0), "src_bias shape mismatch");
  }
  uint32_t eff_flags = static_cast<uint32_t>(flags);
  if (src_fp32) eff_flags |= AFM_W8_FLAG_X_IN_FP32;
  else eff_flags &= ~AFM_W8_FLAG_X_IN_FP32;
  if (has_bias) eff_flags |= AFM_W8_FLAG_HAS_BIAS;
  else eff_flags &= ~AFM_W8_FLAG_HAS_BIAS;

  AfmW8RowV1 row{};
  row.out_features = static_cast<uint32_t>(src_w.size(0));
  row.in_features = static_cast<uint32_t>(src_w.size(1));
  row.role = static_cast<uint32_t>(role);
  row.scale_dtype = static_cast<uint8_t>(scale_dtype);
  row.has_bias = has_bias ? 1u : 0u;
  AfmW8PlanV1 plan{};
  plan.struct_bytes = static_cast<uint32_t>(sizeof(AfmW8PlanV1));
  plan.api_version = AFM_W8_VERSION;
  plan.format = static_cast<uint32_t>(format);
  plan.flags = eff_flags;
  plan.m_tokens = 0u;
  plan.arch_id = resolve_arch_id(arch_id, /*has_dev=*/true, dev_idx);
  plan.row_desc = &row;
  int32_t rc = q_fn(&plan);
  TORCH_CHECK(rc == AFM_W8_OK, "afm_core_w8_query_v1 failed with status ", rc);

  at::Tensor slab = alloc_aligned_u8(src_w.options().dtype(at::kByte), plan.slab_bytes);
  plan.x_or_src_w = src_w.data_ptr();
  plan.out_ptr = has_bias ? src_bias->data_ptr() : nullptr;
  plan.slab_ptr = slab.data_ptr();
  rc = p_fn(&plan, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_W8_OK, "afm_core_w8_pack_v1 failed with status ", rc);
  return slab;
#else
  (void)src_w; (void)src_bias; (void)format; (void)flags;
  (void)role; (void)scale_dtype; (void)arch_id;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return at::Tensor{};
#endif
}

at::Tensor py_w8_fwd_v1(
    const at::Tensor& x_in,
    const at::Tensor& slab,
    int64_t out_features,
    int64_t in_features,
    int64_t format,
    int64_t flags,
    int64_t role = 0,
    int64_t scale_dtype = 0,
    int64_t arch_id = 0) {
#ifdef AFM_TORCH_HAS_CUDA
  auto q_fn = resolve_w8_query_v1();
  auto f_fn = resolve_w8_fwd_v1();
  TORCH_CHECK(q_fn && f_fn, "afm_core_w8_{query,fwd}_v1 unavailable in loaded core library");
  TORCH_CHECK(x_in.is_cuda() && x_in.dim() >= 2, "x_in must be a >=2D CUDA tensor [..., in_features]");
  TORCH_CHECK(!x_in.requires_grad(), "W8 precision firewall: x_in must not require gradients");
  const int64_t dev_idx = x_in.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const bool x_fp32 = (x_in.scalar_type() == at::kFloat);
  TORCH_CHECK(x_fp32 || x_in.scalar_type() == at::kBFloat16, "x_in must be BF16 or FP32");
  check_cuda_dtype(x_in, x_in.scalar_type(), "x_in", dev_idx);
  check_cuda_u8_aligned(slab, "slab", dev_idx, /*check_align=*/true);
  TORCH_CHECK(in_features > 0 && out_features > 0, "in_features and out_features must be > 0");
  TORCH_CHECK(x_in.size(-1) == in_features, "x_in last dim mismatch");
  const int64_t m_tokens = x_in.numel() / in_features;
  uint32_t eff_flags = static_cast<uint32_t>(flags);
  if (x_fp32) eff_flags |= AFM_W8_FLAG_X_IN_FP32;
  else eff_flags &= ~AFM_W8_FLAG_X_IN_FP32;
  const bool is_swiglu = (eff_flags & AFM_W8_FLAG_SWIGLU) != 0u;
  const bool out_fp32 = (eff_flags & AFM_W8_FLAG_OUT_FP32) != 0u;
  TORCH_CHECK(!is_swiglu || (out_features % 2) == 0, "SWIGLU requires even out_features");
  const int64_t out_eff = is_swiglu ? (out_features / 2) : out_features;

  AfmW8RowV1 row{};
  row.out_features = static_cast<uint32_t>(out_features);
  row.in_features = static_cast<uint32_t>(in_features);
  row.role = static_cast<uint32_t>(role);
  row.scale_dtype = static_cast<uint8_t>(scale_dtype);
  row.has_bias = ((eff_flags & AFM_W8_FLAG_HAS_BIAS) != 0u) ? 1u : 0u;
  AfmW8PlanV1 plan{};
  plan.struct_bytes = static_cast<uint32_t>(sizeof(AfmW8PlanV1));
  plan.api_version = AFM_W8_VERSION;
  plan.format = static_cast<uint32_t>(format);
  plan.flags = eff_flags;
  plan.m_tokens = static_cast<uint32_t>(m_tokens);
  plan.arch_id = resolve_arch_id(arch_id, /*has_dev=*/true, dev_idx);
  plan.row_desc = &row;
  int32_t rc = q_fn(&plan);
  TORCH_CHECK(rc == AFM_W8_OK, "afm_core_w8_query_v1 failed with status ", rc);
  TORCH_CHECK(static_cast<uint64_t>(slab.numel()) >= plan.slab_bytes, "W8 slab too small");

  std::vector<int64_t> out_shape(x_in.sizes().begin(), x_in.sizes().end());
  out_shape.back() = out_eff;
  at::Tensor out = at::empty(out_shape, x_in.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16));
  plan.x_or_src_w = x_in.data_ptr();
  plan.out_ptr = out.data_ptr();
  plan.slab_ptr = slab.data_ptr();
  rc = f_fn(&plan, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_W8_OK, "afm_core_w8_fwd_v1 failed with status ", rc);
  return out;
#else
  (void)x_in; (void)slab; (void)out_features; (void)in_features;
  (void)format; (void)flags; (void)role; (void)scale_dtype; (void)arch_id;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return at::Tensor{};
#endif
}

std::tuple<at::Tensor, at::Tensor> py_esmc_fwd_combine(
    const at::Tensor& x_in,
    const at::Tensor& sequence_id,
    const at::Tensor& weight_slab,
    const at::Tensor& cublas_ws,
    const at::Tensor& combine_weights,
    int64_t n_layers,
    int64_t n_heads,
    int64_t ff_hidden,
    int64_t fp8_weight_mode,
    int64_t seq_id_kind,
    double residue_scaling_factor,
    double rope_base,
    double ln_eps,
    bool attn_ln_has_bias,
    bool ffn_ln_has_bias,
    bool x_out_is_fp32,
    bool combine_out_is_fp32,
    int64_t op_flags = 0,
    int64_t vram_budget_bytes = 0,
    int64_t arch_id = 0,
    int64_t seqlen_offset = 0) {
#ifdef AFM_TORCH_HAS_CUDA
  auto comb_fn = resolve_esmc_fwd_combine();
  TORCH_CHECK(comb_fn != nullptr, "afm_esmc_fwd_combine unavailable in loaded core library");
  check_esmc_api_version();
  TORCH_CHECK(x_in.is_cuda() && x_in.dim() == 3, "x_in must be a 3D CUDA tensor [B, L, d_model]");
  const int64_t dev_idx = x_in.get_device();
  const bool x_in_f32 = (x_in.scalar_type() == at::kFloat);
  TORCH_CHECK(x_in_f32 || x_in.scalar_type() == at::kBFloat16,
              "x_in must be BF16 or FP32, got ", x_in.scalar_type());
  check_cuda_dtype(x_in, x_in.scalar_type(), "x_in", dev_idx);
  check_cuda_u8_aligned(weight_slab, "weight_slab", dev_idx, /*check_align=*/true);
  check_cuda_u8_aligned(cublas_ws, "cublas_ws", dev_idx, /*check_align=*/true);
  check_cuda_dtype(combine_weights, at::kFloat, "combine_weights", dev_idx);
  TORCH_CHECK(
      combine_weights.dim() == 1 && combine_weights.size(0) == (n_layers + 1),
      "combine_weights must have shape [n_layers + 1]");

  const int64_t bsz = x_in.size(0);
  const int64_t seq_len = x_in.size(1);
  const int64_t d_model = x_in.size(2);
  const AfmEsmcConfig cfg = make_esmc_config(
      n_layers, d_model, n_heads, ff_hidden, bsz, seq_len,
      fp8_weight_mode, seq_id_kind, /*collect_all_hidden=*/false, /*save_for_bwd=*/false,
      residue_scaling_factor, rope_base, ln_eps, attn_ln_has_bias, ffn_ln_has_bias,
      x_in_f32, x_out_is_fp32, arch_id, /*has_dev=*/true, dev_idx,
      op_flags, vram_budget_bytes, seqlen_offset);
  const AfmEsmcSizes sz = query_esmc_sizes_checked(cfg);
  TORCH_CHECK(static_cast<uint64_t>(weight_slab.numel()) >= sz.slab_bytes,
              "weight_slab too small: need ", sz.slab_bytes, ", got ", weight_slab.numel());
  TORCH_CHECK(static_cast<uint64_t>(cublas_ws.numel()) >= sz.cublas_ws_bytes,
              "cublas_ws too small: need ", sz.cublas_ws_bytes, ", got ", cublas_ws.numel());

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const void* seq_id_ptr = nullptr;
  if (seq_id_kind == AFM_ESMC_SEQID_I32) {
    check_cuda_dtype(sequence_id, at::kInt, "sequence_id", dev_idx);
    TORCH_CHECK(sequence_id.numel() == bsz * seq_len, "sequence_id shape mismatch");
    seq_id_ptr = sequence_id.data_ptr();
  } else if (seq_id_kind == AFM_ESMC_SEQID_I64) {
    check_cuda_dtype(sequence_id, at::kLong, "sequence_id", dev_idx);
    TORCH_CHECK(sequence_id.numel() == bsz * seq_len, "sequence_id shape mismatch");
    seq_id_ptr = sequence_id.data_ptr();
  } else if (seq_id_kind == AFM_ESMC_SEQID_KEY_MASK_U8) {
    check_cuda_dtype(sequence_id, at::kByte, "sequence_id", dev_idx);
    TORCH_CHECK(
        sequence_id.dim() == 2 && sequence_id.size(0) == bsz && sequence_id.size(1) == seq_len,
        "KEY_MASK_U8 sequence_id must have shape [B, L]");
    seq_id_ptr = sequence_id.data_ptr();
  }
  const at::TensorOptions u8_opts = x_in.options().dtype(at::kByte);
  const at::TensorOptions out_opts = x_in.options().dtype(x_out_is_fp32 ? at::kFloat : at::kBFloat16);
  const at::TensorOptions comb_opts =
      x_in.options().dtype(combine_out_is_fp32 ? at::kFloat : at::kBFloat16);
  at::Tensor x_out = at::empty({bsz, seq_len, d_model}, out_opts);
  at::Tensor combine_out = at::empty({bsz, seq_len, d_model}, comb_opts);
  at::Tensor scratch = alloc_aligned_u8(u8_opts, sz.fwd_scratch_bytes);

  AfmEsmcFwdArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEsmcFwdArgs));
  args.cfg = cfg;
  args.x_in = x_in.data_ptr();
  args.sequence_id = seq_id_ptr;
  args.x_out = x_out.data_ptr();
  args.all_hidden_out = nullptr;
  args.slab = weight_slab.numel() > 0 ? weight_slab.data_ptr() : nullptr;
  args.slab_bytes = static_cast<uint64_t>(weight_slab.numel());
  args.tape_out = nullptr;
  args.tape_bytes = 0ULL;
  args.scratch = scratch.numel() > 0 ? scratch.data_ptr() : nullptr;
  args.scratch_bytes = static_cast<uint64_t>(scratch.numel());
  args.cublas_ws = cublas_ws.numel() > 0 ? cublas_ws.data_ptr() : nullptr;
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws.numel());
  args.flags = 0u;

  const int32_t rc = comb_fn(
      &args,
      combine_weights.data_ptr<float>(),
      combine_out.data_ptr(),
      combine_out_is_fp32 ? 1u : 0u,
      current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_ESMC_OK, "afm_esmc_fwd_combine failed with status ", rc);
  return {x_out, combine_out};
#else
  (void)x_in; (void)sequence_id; (void)weight_slab; (void)cublas_ws;
  (void)combine_weights; (void)n_layers; (void)n_heads; (void)ff_hidden;
  (void)fp8_weight_mode; (void)seq_id_kind; (void)residue_scaling_factor;
  (void)rope_base; (void)ln_eps; (void)attn_ln_has_bias; (void)ffn_ln_has_bias;
  (void)x_out_is_fp32; (void)combine_out_is_fp32; (void)op_flags;
  (void)vram_budget_bytes; (void)arch_id; (void)seqlen_offset;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

at::Tensor py_eco_axial_rope3d_fwd(
    const at::Tensor& x,
    const at::Tensor& coords,
    const c10::optional<at::Tensor>& inv_freq,
    int64_t out_dim = 0,
    double rope_base = 10000.0,
    bool interleaved = false) {
#ifdef AFM_TORCH_HAS_CUDA
  auto fn = resolve_eco_rope3d_fwd();
  TORCH_CHECK(fn != nullptr, "afm_eco_axial_rope3d_fwd unavailable in loaded core library");
  TORCH_CHECK(x.is_cuda() && x.dim() == 4, "x must be 4D CUDA tensor [B, N, H, D_in]");
  const int64_t dev_idx = x.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const at::ScalarType io_dt = x.scalar_type();
  TORCH_CHECK(io_dt == at::kFloat || io_dt == at::kBFloat16, "x must be FP32 or BF16");
  check_cuda_dtype(x, io_dt, "x", dev_idx);
  check_cuda_dtype(coords, at::kFloat, "coords", dev_idx);
  const int64_t bsz = x.size(0), n_tok = x.size(1), heads = x.size(2), d_in = x.size(3);
  const int64_t d_out = (out_dim > 0) ? out_dim : d_in;
  TORCH_CHECK(bsz > 0 && n_tok > 0 && heads > 0, "x dimensions must be > 0");
  TORCH_CHECK(d_in == 36 || d_in == 48, "axial_rope3d D_in must be 36 or 48");
  TORCH_CHECK(d_out == d_in || (d_in == 36 && d_out == 48), "axial_rope3d invalid D_out");
  TORCH_CHECK(coords.dim() == 3 && coords.size(0) == bsz && coords.size(1) == n_tok && coords.size(2) == 3,
              "coords must have shape [B, N, 3]");
  if (is_nonempty_opt(inv_freq)) {
    check_cuda_dtype(*inv_freq, at::kFloat, "inv_freq", dev_idx);
    TORCH_CHECK(inv_freq->dim() == 1 && inv_freq->size(0) == (d_in / 6),
                "inv_freq must have shape [D_in / 6]");
  }
  at::Tensor out = at::empty({bsz, n_tok, heads, d_out}, x.options());
  AfmEcoRope3dArgsV1 args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEcoRope3dArgsV1));
  args.flags = ((io_dt == at::kBFloat16) ? AFM_ECO_FLAG_BF16_IO : 0u) |
               (interleaved ? AFM_ECO_ROPE_INTERLEAVED : 0u);
  args.B = static_cast<uint32_t>(bsz);
  args.N = static_cast<uint32_t>(n_tok);
  args.H = static_cast<uint32_t>(heads);
  args.D_in = static_cast<uint32_t>(d_in);
  args.D_out = static_cast<uint32_t>(d_out);
  args.rope_base = static_cast<float>(rope_base);
  args.x = x.data_ptr();
  args.coords = coords.data_ptr<float>();
  args.inv_freq = is_nonempty_opt(inv_freq) ? inv_freq->data_ptr<float>() : nullptr;
  args.out = out.data_ptr();
  const int32_t rc = fn(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_ECO_OK, "afm_eco_axial_rope3d_fwd failed with status ", rc);
  return out;
#else
  (void)x; (void)coords; (void)inv_freq; (void)out_dim; (void)rope_base; (void)interleaved;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return at::Tensor{};
#endif
}

std::tuple<at::Tensor, at::Tensor> py_eco_axial_rope3d_bwd(
    const at::Tensor& d_out,
    const at::Tensor& coords,
    const c10::optional<at::Tensor>& x,
    const c10::optional<at::Tensor>& inv_freq,
    int64_t in_dim = 0,
    double rope_base = 10000.0,
    bool interleaved = false,
    bool need_d_x = true,
    bool need_d_coords = false) {
#ifdef AFM_TORCH_HAS_CUDA
  auto fn = resolve_eco_rope3d_bwd();
  TORCH_CHECK(fn != nullptr, "afm_eco_axial_rope3d_bwd unavailable in loaded core library");
  TORCH_CHECK(d_out.is_cuda() && d_out.dim() == 4, "d_out must be 4D CUDA tensor [B, N, H, D_out]");
  const int64_t dev_idx = d_out.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const at::ScalarType io_dt = d_out.scalar_type();
  TORCH_CHECK(io_dt == at::kFloat || io_dt == at::kBFloat16, "d_out must be FP32 or BF16");
  check_cuda_dtype(d_out, io_dt, "d_out", dev_idx);
  check_cuda_dtype(coords, at::kFloat, "coords", dev_idx);
  const int64_t bsz = d_out.size(0), n_tok = d_out.size(1), heads = d_out.size(2), d_out_dim = d_out.size(3);
  const int64_t d_in = (in_dim > 0) ? in_dim : (is_nonempty_opt(x) ? x->size(3) : d_out_dim);
  TORCH_CHECK(bsz > 0 && n_tok > 0 && heads > 0, "d_out dimensions must be > 0");
  TORCH_CHECK(d_in == 36 || d_in == 48, "axial_rope3d D_in must be 36 or 48");
  TORCH_CHECK(d_out_dim == d_in || (d_in == 36 && d_out_dim == 48), "axial_rope3d invalid D_out");
  TORCH_CHECK(coords.dim() == 3 && coords.size(0) == bsz && coords.size(1) == n_tok && coords.size(2) == 3,
              "coords must have shape [B, N, 3]");
  if (is_nonempty_opt(x)) {
    check_cuda_dtype(*x, io_dt, "x", dev_idx);
    TORCH_CHECK(x->dim() == 4 && x->size(0) == bsz && x->size(1) == n_tok &&
                    x->size(2) == heads && x->size(3) == d_in,
                "x must have shape [B, N, H, D_in]");
  }
  if (is_nonempty_opt(inv_freq)) {
    check_cuda_dtype(*inv_freq, at::kFloat, "inv_freq", dev_idx);
    TORCH_CHECK(inv_freq->dim() == 1 && inv_freq->size(0) == (d_in / 6),
                "inv_freq must have shape [D_in / 6]");
  }
  at::Tensor d_x = need_d_x ? at::empty({bsz, n_tok, heads, d_in}, d_out.options()) : at::empty({0}, d_out.options());
  at::Tensor d_coords = need_d_coords ? at::empty({bsz, n_tok, 3}, coords.options()) : at::empty({0}, coords.options());
  AfmEcoRope3dArgsV1 args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEcoRope3dArgsV1));
  args.flags = ((io_dt == at::kBFloat16) ? AFM_ECO_FLAG_BF16_IO : 0u) |
               (interleaved ? AFM_ECO_ROPE_INTERLEAVED : 0u);
  args.B = static_cast<uint32_t>(bsz);
  args.N = static_cast<uint32_t>(n_tok);
  args.H = static_cast<uint32_t>(heads);
  args.D_in = static_cast<uint32_t>(d_in);
  args.D_out = static_cast<uint32_t>(d_out_dim);
  args.rope_base = static_cast<float>(rope_base);
  args.x = opt_ptr(x);
  args.coords = coords.data_ptr<float>();
  args.inv_freq = is_nonempty_opt(inv_freq) ? inv_freq->data_ptr<float>() : nullptr;
  args.out = d_out.data_ptr();
  args.d_x = need_d_x ? d_x.data_ptr() : nullptr;
  args.d_coords = need_d_coords ? d_coords.data_ptr<float>() : nullptr;
  const int32_t rc = fn(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_ECO_OK, "afm_eco_axial_rope3d_bwd failed with status ", rc);
  return {d_x, d_coords};
#else
  (void)d_out; (void)coords; (void)x; (void)inv_freq; (void)in_dim;
  (void)rope_base; (void)interleaved; (void)need_d_x; (void)need_d_coords;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

py::dict py_eco_rfd4_rms_adaln_fwd(
    int64_t B,
    int64_t L,
    int64_t C,
    int64_t H,
    int64_t C_ff,
    int64_t C_z,
    double eps,
    bool bf16_io,
    bool qk_per_head,
    const c10::optional<at::Tensor>& a,
    const c10::optional<at::Tensor>& gamma_a,
    const c10::optional<at::Tensor>& scale_raw,
    const c10::optional<at::Tensor>& shift,
    const c10::optional<at::Tensor>& q_in,
    const c10::optional<at::Tensor>& k_in,
    const c10::optional<at::Tensor>& gamma_q,
    const c10::optional<at::Tensor>& gamma_k,
    const c10::optional<at::Tensor>& swiglu_ab,
    const c10::optional<at::Tensor>& z,
    const c10::optional<at::Tensor>& gamma_z,
    const c10::optional<at::Tensor>& w_pair_2h) {
#ifdef AFM_TORCH_HAS_CUDA
  auto fn = resolve_eco_rfd4_rms_adaln_fwd();
  TORCH_CHECK(fn != nullptr, "afm_eco_rfd4_rms_adaln_fwd unavailable in loaded core library");
  const at::Tensor* ref_t = is_nonempty_opt(a) ? &(*a)
                          : is_nonempty_opt(q_in) ? &(*q_in)
                          : is_nonempty_opt(swiglu_ab) ? &(*swiglu_ab)
                          : is_nonempty_opt(z) ? &(*z) : nullptr;
  TORCH_CHECK(ref_t != nullptr && ref_t->is_cuda(), "At least one CUDA input tensor is required");
  TORCH_CHECK(B > 0 && L > 0 && C > 0, "RFD4 B, L, C must be > 0");
  const int64_t dev_idx = ref_t->get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const at::ScalarType io_dt = bf16_io ? at::kBFloat16 : at::kFloat;
  const at::TensorOptions io_opts = ref_t->options().dtype(io_dt);
  const int64_t bl = B * L;
  const int64_t blc = bl * C;

  at::Tensor out_a, q_out, k_out, swiglu_out, bias_0, bias_1;
  AfmEcoRfd4RmsAdaLnArgsV1 args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEcoRfd4RmsAdaLnArgsV1));
  args.flags = (bf16_io ? AFM_ECO_FLAG_BF16_IO : 0u) | (qk_per_head ? AFM_ECO_RFD4_QK_PER_HEAD : 0u);
  args.B = static_cast<uint32_t>(B);
  args.L = static_cast<uint32_t>(L);
  args.C = static_cast<uint32_t>(C);
  args.H = static_cast<uint32_t>(H);
  args.C_ff = static_cast<uint32_t>(C_ff);
  args.C_z = static_cast<uint32_t>(C_z);
  args.eps = static_cast<float>(eps);
  if (is_nonempty_opt(a)) {
    check_cuda_dtype(*a, io_dt, "a", dev_idx);
    TORCH_CHECK(a->numel() == blc, "a numel must equal B*L*C");
    TORCH_CHECK(is_nonempty_opt(scale_raw), "scale_raw is required when a is provided");
    check_cuda_dtype(*scale_raw, io_dt, "scale_raw", dev_idx);
    TORCH_CHECK(scale_raw->numel() == blc, "scale_raw numel must equal B*L*C");
    if (is_nonempty_opt(gamma_a)) {
      check_cuda_dtype(*gamma_a, at::kFloat, "gamma_a", dev_idx);
      TORCH_CHECK(gamma_a->numel() == C, "gamma_a numel must equal C");
    }
    if (is_nonempty_opt(shift)) {
      check_cuda_dtype(*shift, io_dt, "shift", dev_idx);
      TORCH_CHECK(shift->numel() == blc, "shift numel must equal B*L*C");
    }
    out_a = at::empty(a->sizes(), io_opts);
    args.a = a->data_ptr();
    args.gamma_a = is_nonempty_opt(gamma_a) ? gamma_a->data_ptr<float>() : nullptr;
    args.scale_raw = opt_ptr(scale_raw);
    args.shift = opt_ptr(shift);
    args.out_a = out_a.data_ptr();
  }
  const int64_t qk_gamma_n = qk_per_head ? (H > 0 && (C % H) == 0 ? (C / H) : -1) : C;
  if (is_nonempty_opt(q_in)) {
    TORCH_CHECK(qk_gamma_n > 0, "RFD4 qk_per_head requires H > 0 dividing C");
    check_cuda_dtype(*q_in, io_dt, "q_in", dev_idx);
    TORCH_CHECK(q_in->numel() == blc, "q_in numel must equal B*L*C");
    if (is_nonempty_opt(gamma_q)) {
      check_cuda_dtype(*gamma_q, at::kFloat, "gamma_q", dev_idx);
      TORCH_CHECK(gamma_q->numel() == qk_gamma_n, "gamma_q numel mismatch");
    }
    q_out = at::empty(q_in->sizes(), io_opts);
    args.q_in = q_in->data_ptr();
    args.gamma_q = is_nonempty_opt(gamma_q) ? gamma_q->data_ptr<float>() : nullptr;
    args.q_out = q_out.data_ptr();
  }
  if (is_nonempty_opt(k_in)) {
    TORCH_CHECK(qk_gamma_n > 0, "RFD4 qk_per_head requires H > 0 dividing C");
    check_cuda_dtype(*k_in, io_dt, "k_in", dev_idx);
    TORCH_CHECK(k_in->numel() == blc, "k_in numel must equal B*L*C");
    if (is_nonempty_opt(gamma_k)) {
      check_cuda_dtype(*gamma_k, at::kFloat, "gamma_k", dev_idx);
      TORCH_CHECK(gamma_k->numel() == qk_gamma_n, "gamma_k numel mismatch");
    }
    k_out = at::empty(k_in->sizes(), io_opts);
    args.k_in = k_in->data_ptr();
    args.gamma_k = is_nonempty_opt(gamma_k) ? gamma_k->data_ptr<float>() : nullptr;
    args.k_out = k_out.data_ptr();
  }
  if (is_nonempty_opt(swiglu_ab)) {
    TORCH_CHECK(C_ff > 0, "RFD4 C_ff must be > 0 when swiglu_ab is provided");
    check_cuda_dtype(*swiglu_ab, io_dt, "swiglu_ab", dev_idx);
    TORCH_CHECK(swiglu_ab->numel() == bl * 2 * C_ff, "swiglu_ab numel must equal B*L*2*C_ff");
    swiglu_out = at::empty({bl, C_ff}, io_opts);
    args.swiglu_ab = swiglu_ab->data_ptr();
    args.swiglu_out = swiglu_out.data_ptr();
  }
  if (is_nonempty_opt(z)) {
    TORCH_CHECK(C_z > 0 && H > 0, "RFD4 C_z and H must be > 0 when z is provided");
    check_cuda_dtype(*z, io_dt, "z", dev_idx);
    TORCH_CHECK(z->numel() == bl * L * C_z, "z numel must equal B*L*L*C_z");
    TORCH_CHECK(is_nonempty_opt(w_pair_2h), "w_pair_2h is required when z is provided");
    check_cuda_dtype(*w_pair_2h, io_dt, "w_pair_2h", dev_idx);
    TORCH_CHECK(w_pair_2h->numel() == 2 * H * C_z, "w_pair_2h numel must equal 2*H*C_z");
    if (is_nonempty_opt(gamma_z)) {
      check_cuda_dtype(*gamma_z, at::kFloat, "gamma_z", dev_idx);
      TORCH_CHECK(gamma_z->numel() == C_z, "gamma_z numel must equal C_z");
    }
    bias_0 = at::empty({bl * L, H}, io_opts);
    bias_1 = at::empty({bl * L, H}, io_opts);
    args.z = z->data_ptr();
    args.gamma_z = is_nonempty_opt(gamma_z) ? gamma_z->data_ptr<float>() : nullptr;
    args.w_pair_2h = opt_ptr(w_pair_2h);
    args.bias_0 = bias_0.data_ptr();
    args.bias_1 = bias_1.data_ptr();
  }
  const int32_t rc = fn(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_ECO_OK, "afm_eco_rfd4_rms_adaln_fwd failed with status ", rc);
  py::dict out;
  if (out_a.defined()) out["out_a"] = out_a;
  if (q_out.defined()) out["q_out"] = q_out;
  if (k_out.defined()) out["k_out"] = k_out;
  if (swiglu_out.defined()) out["swiglu_out"] = swiglu_out;
  if (bias_0.defined()) out["bias_0"] = bias_0;
  if (bias_1.defined()) out["bias_1"] = bias_1;
  return out;
#else
  (void)B; (void)L; (void)C; (void)H; (void)C_ff; (void)C_z; (void)eps;
  (void)bf16_io; (void)qk_per_head; (void)a; (void)gamma_a; (void)scale_raw;
  (void)shift; (void)q_in; (void)k_in; (void)gamma_q; (void)gamma_k;
  (void)swiglu_ab; (void)z; (void)gamma_z; (void)w_pair_2h;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return py::dict();
#endif
}

at::Tensor py_eco_chai1_parallel_pair_merge(
    const at::Tensor& z_in,
    const at::Tensor& tri_mul_out,
    const at::Tensor& tri_attn_out,
    const c10::optional<at::Tensor>& gate_mul,
    const c10::optional<at::Tensor>& gate_attn,
    const c10::optional<at::Tensor>& pair_mask) {
#ifdef AFM_TORCH_HAS_CUDA
  auto fn = resolve_eco_chai1_pair_merge();
  TORCH_CHECK(fn != nullptr, "afm_eco_chai1_parallel_pair_merge unavailable in loaded core library");
  TORCH_CHECK(z_in.is_cuda() && z_in.dim() == 4, "z_in must be 4D CUDA tensor [B, L, L, C_z]");
  TORCH_CHECK(z_in.size(0) > 0 && z_in.size(1) > 0 && z_in.size(1) == z_in.size(2) && z_in.size(3) > 0,
              "z_in must be non-empty square [B, L, L, C_z]");
  const int64_t dev_idx = z_in.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const at::ScalarType io_dt = z_in.scalar_type();
  TORCH_CHECK(io_dt == at::kFloat || io_dt == at::kBFloat16, "z_in must be FP32 or BF16");
  check_cuda_dtype(z_in, io_dt, "z_in", dev_idx);
  check_cuda_dtype(tri_mul_out, io_dt, "tri_mul_out", dev_idx);
  check_cuda_dtype(tri_attn_out, io_dt, "tri_attn_out", dev_idx);
  TORCH_CHECK(tri_mul_out.sizes() == z_in.sizes(), "tri_mul_out shape must match z_in");
  TORCH_CHECK(tri_attn_out.sizes() == z_in.sizes(), "tri_attn_out shape must match z_in");
  uint32_t flags = (io_dt == at::kBFloat16) ? AFM_ECO_FLAG_BF16_IO : 0u;
  const int64_t B = z_in.size(0), L = z_in.size(1), C_z = z_in.size(3);
  if (is_nonempty_opt(pair_mask)) {
    check_cuda_dtype(*pair_mask, at::kFloat, "pair_mask", dev_idx);
    TORCH_CHECK(pair_mask->dim() == 3 && pair_mask->size(0) == B &&
                    pair_mask->size(1) == L && pair_mask->size(2) == L,
                "pair_mask must have shape [B, L, L]");
    flags |= AFM_ECO_CHAI1_HAS_MASK;
  }
  const bool has_gm = is_nonempty_opt(gate_mul);
  const bool has_ga = is_nonempty_opt(gate_attn);
  if (has_gm) {
    check_cuda_dtype(*gate_mul, at::kFloat, "gate_mul", dev_idx);
    TORCH_CHECK(gate_mul->numel() == 1 || gate_mul->numel() == C_z, "gate_mul must have 1 or C_z elements");
  }
  if (has_ga) {
    check_cuda_dtype(*gate_attn, at::kFloat, "gate_attn", dev_idx);
    TORCH_CHECK(gate_attn->numel() == 1 || gate_attn->numel() == C_z, "gate_attn must have 1 or C_z elements");
  }
  if (has_gm && has_ga && C_z != 1) {
    TORCH_CHECK(gate_mul->numel() == gate_attn->numel(), "gate_mul and gate_attn must both be scalar or [C_z]");
  }
  const bool g_scalar =
      (has_gm && gate_mul->numel() == 1) ||
      (has_ga && gate_attn->numel() == 1);
  if (g_scalar) flags |= AFM_ECO_CHAI1_GATE_SCALAR;
  at::Tensor z_out = at::empty_like(z_in);
  AfmEcoChai1PairMergeArgsV1 args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEcoChai1PairMergeArgsV1));
  args.flags = flags;
  args.B = static_cast<uint32_t>(z_in.size(0));
  args.L = static_cast<uint32_t>(z_in.size(1));
  args.C_z = static_cast<uint32_t>(z_in.size(3));
  args.z_in = z_in.data_ptr();
  args.tri_mul_out = tri_mul_out.data_ptr();
  args.tri_attn_out = tri_attn_out.data_ptr();
  args.gate_mul = is_nonempty_opt(gate_mul) ? gate_mul->data_ptr<float>() : nullptr;
  args.gate_attn = is_nonempty_opt(gate_attn) ? gate_attn->data_ptr<float>() : nullptr;
  args.pair_mask = is_nonempty_opt(pair_mask) ? pair_mask->data_ptr<float>() : nullptr;
  args.z_out = z_out.data_ptr();
  const int32_t rc = fn(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_ECO_OK, "afm_eco_chai1_parallel_pair_merge failed with status ", rc);
  return z_out;
#else
  (void)z_in; (void)tri_mul_out; (void)tri_attn_out;
  (void)gate_mul; (void)gate_attn; (void)pair_mask;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return at::Tensor{};
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_eco_esm3_geom_attn_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& rot,
    const at::Tensor& trans,
    const c10::optional<at::Tensor>& q_dist_pts,
    const c10::optional<at::Tensor>& k_dist_pts,
    const c10::optional<at::Tensor>& q_dir_vecs,
    const c10::optional<at::Tensor>& k_dir_vecs,
    const c10::optional<at::Tensor>& v_pts,
    const c10::optional<at::Tensor>& dist_w,
    const c10::optional<at::Tensor>& dir_w,
    const c10::optional<at::Tensor>& mask,
    double scale_scalar = 0.0,
    double scale_dist = 0.0,
    double scale_dir = 0.0,
    bool raw_weights = false,
    bool origin_dist = false,
    bool return_lse = false) {
#ifdef AFM_TORCH_HAS_CUDA
  auto fn = resolve_eco_esm3_geom_attn_fwd();
  TORCH_CHECK(fn != nullptr, "afm_eco_esm3_geom_attn_fwd unavailable in loaded core library");
  TORCH_CHECK(q.is_cuda() && q.dim() == 4, "q must be 4D CUDA tensor [B, L, H, D]");
  const int64_t dev_idx = q.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
  const at::ScalarType io_dt = q.scalar_type();
  TORCH_CHECK(io_dt == at::kFloat || io_dt == at::kBFloat16, "q must be FP32 or BF16");
  check_cuda_dtype(q, io_dt, "q", dev_idx);
  check_cuda_dtype(k, io_dt, "k", dev_idx);
  check_cuda_dtype(v, io_dt, "v", dev_idx);
  check_cuda_dtype(rot, at::kFloat, "rot", dev_idx);
  check_cuda_dtype(trans, at::kFloat, "trans", dev_idx);
  const int64_t bsz = q.size(0), seq_len = q.size(1), heads = q.size(2), dim = q.size(3);
  TORCH_CHECK(bsz > 0 && seq_len > 0 && heads > 0 && heads <= AFM_ECO_MAX_ESM3_H &&
                  dim > 0 && dim <= AFM_ECO_MAX_ESM3_D,
              "ESM3 q shape out of supported bounds");
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(), "k and v shapes must match q");
  TORCH_CHECK(rot.dim() == 4 && rot.size(0) == bsz && rot.size(1) == seq_len &&
                  rot.size(2) == 3 && rot.size(3) == 3,
              "rot must have shape [B, L, 3, 3]");
  TORCH_CHECK(trans.dim() == 3 && trans.size(0) == bsz && trans.size(1) == seq_len &&
                  trans.size(2) == 3,
              "trans must have shape [B, L, 3]");
  const bool has_q_dist = is_nonempty_opt(q_dist_pts);
  const bool has_k_dist = is_nonempty_opt(k_dist_pts);
  TORCH_CHECK(has_q_dist == has_k_dist, "q_dist_pts and k_dist_pts must both be provided or omitted");
  uint32_t n_dist = 0u;
  if (has_q_dist) {
    check_cuda_dtype(*q_dist_pts, at::kFloat, "q_dist_pts", dev_idx);
    check_cuda_dtype(*k_dist_pts, at::kFloat, "k_dist_pts", dev_idx);
    TORCH_CHECK(q_dist_pts->dim() == 5 && q_dist_pts->size(0) == bsz &&
                    q_dist_pts->size(1) == seq_len && q_dist_pts->size(2) == heads &&
                    q_dist_pts->size(3) <= AFM_ECO_MAX_ESM3_PTS && q_dist_pts->size(4) == 3 &&
                    k_dist_pts->sizes() == q_dist_pts->sizes(),
                "q_dist_pts/k_dist_pts must have shape [B, L, H, num_dist_pts<=8, 3]");
    n_dist = static_cast<uint32_t>(q_dist_pts->size(3));
  }
  const bool has_q_dir = is_nonempty_opt(q_dir_vecs);
  const bool has_k_dir = is_nonempty_opt(k_dir_vecs);
  TORCH_CHECK(has_q_dir == has_k_dir, "q_dir_vecs and k_dir_vecs must both be provided or omitted");
  uint32_t n_dir = 0u;
  if (has_q_dir) {
    check_cuda_dtype(*q_dir_vecs, at::kFloat, "q_dir_vecs", dev_idx);
    check_cuda_dtype(*k_dir_vecs, at::kFloat, "k_dir_vecs", dev_idx);
    TORCH_CHECK(q_dir_vecs->dim() == 5 && q_dir_vecs->size(0) == bsz &&
                    q_dir_vecs->size(1) == seq_len && q_dir_vecs->size(2) == heads &&
                    q_dir_vecs->size(3) <= AFM_ECO_MAX_ESM3_DIRS && q_dir_vecs->size(4) == 3 &&
                    k_dir_vecs->sizes() == q_dir_vecs->sizes(),
                "q_dir_vecs/k_dir_vecs must have shape [B, L, H, num_dir_vecs<=8, 3]");
    n_dir = static_cast<uint32_t>(q_dir_vecs->size(3));
  }
  uint32_t n_vpts = 0u;
  if (is_nonempty_opt(v_pts)) {
    check_cuda_dtype(*v_pts, at::kFloat, "v_pts", dev_idx);
    TORCH_CHECK(v_pts->dim() == 5 && v_pts->size(0) == bsz &&
                    v_pts->size(1) == seq_len && v_pts->size(2) == heads &&
                    v_pts->size(3) <= AFM_ECO_MAX_ESM3_PTS && v_pts->size(4) == 3,
                "v_pts must have shape [B, L, H, num_v_pts<=8, 3]");
    n_vpts = static_cast<uint32_t>(v_pts->size(3));
  }
  if (is_nonempty_opt(dist_w)) {
    check_cuda_dtype(*dist_w, at::kFloat, "dist_w", dev_idx);
    TORCH_CHECK(dist_w->dim() == 1 && dist_w->size(0) == heads, "dist_w must have shape [H]");
  }
  if (is_nonempty_opt(dir_w)) {
    check_cuda_dtype(*dir_w, at::kFloat, "dir_w", dev_idx);
    TORCH_CHECK(dir_w->dim() == 1 && dir_w->size(0) == heads, "dir_w must have shape [H]");
  }
  uint32_t flags = (io_dt == at::kBFloat16) ? AFM_ECO_FLAG_BF16_IO : 0u;
  if (raw_weights) flags |= AFM_ECO_ESM3_RAW_WEIGHTS;
  if (origin_dist) flags |= AFM_ECO_ESM3_ORIGIN_DIST;
  if (is_nonempty_opt(mask)) {
    check_cuda_dtype(*mask, at::kFloat, "mask", dev_idx);
    if (mask->dim() == 3) {
      TORCH_CHECK(mask->size(0) == bsz && mask->size(1) == seq_len && mask->size(2) == seq_len,
                  "3D mask must have shape [B, L, L]");
      flags |= AFM_ECO_ESM3_HAS_MASK_2D;
    } else if (mask->dim() == 2) {
      TORCH_CHECK(mask->size(0) == bsz && mask->size(1) == seq_len,
                  "2D mask must have shape [B, L]");
      flags |= AFM_ECO_ESM3_HAS_MASK_1D;
    } else {
      TORCH_CHECK(false, "mask must have shape [B, L] or [B, L, L]");
    }
  }
  at::Tensor out_s = at::empty_like(q);
  at::Tensor out_v_pts = (n_vpts > 0u)
      ? at::empty({bsz, seq_len, heads, static_cast<int64_t>(n_vpts), 3}, rot.options())
      : at::empty({0}, rot.options());
  at::Tensor lse = return_lse
      ? at::empty({bsz, seq_len, heads}, rot.options())
      : at::empty({0}, rot.options());

  AfmEcoEsm3GeomAttnArgsV1 args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmEcoEsm3GeomAttnArgsV1));
  args.flags = flags;
  args.B = static_cast<uint32_t>(bsz);
  args.L = static_cast<uint32_t>(seq_len);
  args.H = static_cast<uint32_t>(heads);
  args.D = static_cast<uint32_t>(dim);
  args.num_dist_pts = n_dist;
  args.num_dir_vecs = n_dir;
  args.num_v_pts = n_vpts;
  args.scale_scalar = static_cast<float>(scale_scalar);
  args.scale_dist = static_cast<float>(scale_dist);
  args.scale_dir = static_cast<float>(scale_dir);
  args.q = q.data_ptr();
  args.k = k.data_ptr();
  args.v = v.data_ptr();
  args.rot = rot.data_ptr<float>();
  args.trans = trans.data_ptr<float>();
  args.q_dist_pts = is_nonempty_opt(q_dist_pts) ? q_dist_pts->data_ptr<float>() : nullptr;
  args.k_dist_pts = is_nonempty_opt(k_dist_pts) ? k_dist_pts->data_ptr<float>() : nullptr;
  args.q_dir_vecs = is_nonempty_opt(q_dir_vecs) ? q_dir_vecs->data_ptr<float>() : nullptr;
  args.k_dir_vecs = is_nonempty_opt(k_dir_vecs) ? k_dir_vecs->data_ptr<float>() : nullptr;
  args.v_pts = is_nonempty_opt(v_pts) ? v_pts->data_ptr<float>() : nullptr;
  args.dist_w = is_nonempty_opt(dist_w) ? dist_w->data_ptr<float>() : nullptr;
  args.dir_w = is_nonempty_opt(dir_w) ? dir_w->data_ptr<float>() : nullptr;
  args.mask = is_nonempty_opt(mask) ? mask->data_ptr<float>() : nullptr;
  args.out_s = out_s.data_ptr();
  args.out_v_pts = (n_vpts > 0u) ? out_v_pts.data_ptr<float>() : nullptr;
  args.lse = return_lse ? lse.data_ptr<float>() : nullptr;

  const int32_t rc = fn(&args, current_stream_ptr(dev_idx));
  TORCH_CHECK(rc == AFM_ECO_OK, "afm_eco_esm3_geom_attn_fwd failed with status ", rc);
  return {out_s, out_v_pts, lse};
#else
  (void)q; (void)k; (void)v; (void)rot; (void)trans;
  (void)q_dist_pts; (void)k_dist_pts; (void)q_dir_vecs; (void)k_dir_vecs;
  (void)v_pts; (void)dist_w; (void)dir_w; (void)mask;
  (void)scale_scalar; (void)scale_dist; (void)scale_dir;
  (void)raw_weights; (void)origin_dist; (void)return_lse;
  TORCH_CHECK(false, "ariax_formers torch bridge compiled without AFM_TORCH_HAS_CUDA");
  return {};
#endif
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Ariax Formers thin zero-CUDA PyTorch bridge (C-ABI v2.1).";
  m.def("afm_torch_api_version", &afm_torch_bridge_api_version);
  m.def("afm_torch_has_cuda", &afm_torch_has_cuda);
  m.def(
      "afm_torch_query_sizes",
      &py_query_sizes,
      py::arg("model_kind"),
      py::arg("op_flags"),
      py::arg("seq_len"),
      py::arg("n_msa"),
      py::arg("n_blocks"),
      py::arg("c_z"),
      py::arg("c_z_mid"),
      py::arg("c_s"),
      py::arg("c_m"),
      py::arg("c_cond"),
      py::arg("c_opm"),
      py::arg("h_tri"),
      py::arg("d_tri"),
      py::arg("h_s"),
      py::arg("d_s"),
      py::arg("h_msa"),
      py::arg("d_msa"),
      py::arg("pair_trans_hidden"),
      py::arg("single_trans_hidden"),
      py::arg("msa_trans_hidden"),
      py::arg("eps_norm"),
      py::arg("attn_mask_bias"),
      py::arg("opm_eps"),
      py::arg("norm_has_offset"),
      py::arg("save_for_bwd"),
      py::arg("b_samples") = 1,
      py::arg("arch_id") = 0,
      py::arg("trans_factor") = 0,
      py::arg("vram_budget_bytes") = 0);
  m.def(
      "afm_torch_pack_block_weights",
      &py_pack_block_weights,
      py::arg("raw_tensors"),
      py::arg("slab_dst"),
      py::arg("block_index"),
      py::arg("model_kind"),
      py::arg("op_flags"),
      py::arg("seq_len"),
      py::arg("n_msa"),
      py::arg("n_blocks"),
      py::arg("c_z"),
      py::arg("c_z_mid"),
      py::arg("c_s"),
      py::arg("c_m"),
      py::arg("c_cond"),
      py::arg("c_opm"),
      py::arg("h_tri"),
      py::arg("d_tri"),
      py::arg("h_s"),
      py::arg("d_s"),
      py::arg("h_msa"),
      py::arg("d_msa"),
      py::arg("pair_trans_hidden"),
      py::arg("single_trans_hidden"),
      py::arg("msa_trans_hidden"),
      py::arg("eps_norm"),
      py::arg("attn_mask_bias"),
      py::arg("opm_eps"),
      py::arg("norm_has_offset"),
      py::arg("b_samples") = 1,
      py::arg("arch_id") = 0,
      py::arg("trans_factor") = 0,
      py::arg("vram_budget_bytes") = 0);
  m.def(
      "afm_torch_pairformer_fwd",
      &py_pairformer_fwd,
      py::arg("s"),
      py::arg("z"),
      py::arg("seq_mask"),
      py::arg("pair_mask"),
      py::arg("weight_slab"),
      py::arg("cublas_ws"),
      py::arg("model_kind"),
      py::arg("op_flags"),
      py::arg("n_blocks"),
      py::arg("c_z_mid"),
      py::arg("h_tri"),
      py::arg("d_tri"),
      py::arg("h_s"),
      py::arg("d_s"),
      py::arg("pair_trans_hidden"),
      py::arg("single_trans_hidden"),
      py::arg("eps_norm"),
      py::arg("attn_mask_bias"),
      py::arg("norm_has_offset"),
      py::arg("save_for_bwd"),
      py::arg("vram_budget_bytes") = 0,
      py::arg("extra_single_attn_bias") = c10::nullopt);
  m.def(
      "afm_torch_pair_only_fwd",
      &py_pair_only_fwd,
      py::arg("z"),
      py::arg("pair_mask"),
      py::arg("weight_slab"),
      py::arg("cublas_ws"),
      py::arg("model_kind"),
      py::arg("op_flags"),
      py::arg("n_blocks"),
      py::arg("c_z_mid"),
      py::arg("h_tri"),
      py::arg("d_tri"),
      py::arg("pair_trans_hidden"),
      py::arg("eps_norm"),
      py::arg("norm_has_offset"),
      py::arg("save_for_bwd"),
      py::arg("vram_budget_bytes") = 0);
  m.def("afm_torch_msa_module_fwd", &py_msa_module_fwd);
  m.def(
      "afm_torch_diff_transformer_fwd",
      &py_diff_transformer_fwd,
      py::arg("a"),
      py::arg("s_cond"),
      py::arg("z_bias"),
      py::arg("seq_mask"),
      py::arg("weight_slab"),
      py::arg("cublas_ws"),
      py::arg("model_kind"),
      py::arg("op_flags"),
      py::arg("n_blocks"),
      py::arg("h_s"),
      py::arg("d_s"),
      py::arg("single_trans_hidden"),
      py::arg("eps_norm"),
      py::arg("attn_mask_bias"),
      py::arg("save_for_bwd"),
      py::arg("pair_bias_scales") = c10::nullopt,
      py::arg("c_s_cond") = 0,
      py::arg("norm_kind") = 0);
  m.def(
      "afm_torch_pairformer_bwd",
      &py_pairformer_bwd,
      py::arg("ds_out"),
      py::arg("dz_out"),
      py::arg("s"),
      py::arg("z"),
      py::arg("seq_mask"),
      py::arg("pair_mask"),
      py::arg("weight_slab"),
      py::arg("cublas_ws"),
      py::arg("tape"),
      py::arg("model_kind"),
      py::arg("op_flags"),
      py::arg("n_blocks"),
      py::arg("c_z_mid"),
      py::arg("h_tri"),
      py::arg("d_tri"),
      py::arg("h_s"),
      py::arg("d_s"),
      py::arg("pair_trans_hidden"),
      py::arg("single_trans_hidden"),
      py::arg("eps_norm"),
      py::arg("attn_mask_bias"),
      py::arg("norm_has_offset"),
      py::arg("vram_budget_bytes") = 0);
  m.def("afm_torch_get_last_route_stats", &py_get_last_route_stats);
  m.def("afm_torch_esmc_api_version", &py_esmc_api_version);
  m.def("afm_torch_esmc_capabilities", &py_esmc_capabilities_v2);
  m.def("afm_torch_esmc_capabilities_v2", &py_esmc_capabilities_v2);
  m.def("afm_torch_esmc_slab_layout", &py_esmc_slab_layout, py::arg("config"));
  m.def(
      "afm_torch_esmc_query_sizes",
      &py_esmc_query_sizes,
      py::arg("n_layers"),
      py::arg("d_model"),
      py::arg("n_heads"),
      py::arg("ff_hidden"),
      py::arg("batch_size"),
      py::arg("seq_len"),
      py::arg("fp8_weight_mode") = 0,
      py::arg("seq_id_kind") = 0,
      py::arg("collect_all_hidden") = false,
      py::arg("save_for_bwd") = false,
      py::arg("residue_scaling_factor") = 1.0,
      py::arg("rope_base") = 10000.0,
      py::arg("ln_eps") = 1e-5,
      py::arg("attn_ln_has_bias") = false,
      py::arg("ffn_ln_has_bias") = false,
      py::arg("x_in_is_fp32") = false,
      py::arg("x_out_is_fp32") = false,
      py::arg("arch_id") = 0,
      py::arg("op_flags") = 0,
      py::arg("vram_budget_bytes") = 0);
  m.def(
      "afm_torch_esmc_pack_slab",
      &py_esmc_pack_slab,
      py::arg("layers"),
      py::arg("slab_dst"),
      py::arg("layer_start"),
      py::arg("n_layers"),
      py::arg("d_model"),
      py::arg("n_heads"),
      py::arg("ff_hidden"),
      py::arg("fp8_weight_mode") = 0,
      py::arg("residue_scaling_factor") = 1.0,
      py::arg("rope_base") = 10000.0,
      py::arg("ln_eps") = 1e-5,
      py::arg("attn_ln_has_bias") = false,
      py::arg("ffn_ln_has_bias") = false,
      py::arg("arch_id") = 0,
      py::arg("op_flags") = 0,
      py::arg("vram_budget_bytes") = 0);
  m.def(
      "afm_torch_esmc_pack_slab_v2",
      &py_esmc_pack_slab_v2,
      py::arg("layers"),
      py::arg("slab_dst"),
      py::arg("layer_start"),
      py::arg("n_layers"),
      py::arg("d_model"),
      py::arg("n_heads"),
      py::arg("ff_hidden"),
      py::arg("fp8_weight_mode") = 0,
      py::arg("residue_scaling_factor") = 1.0,
      py::arg("rope_base") = 10000.0,
      py::arg("ln_eps") = 1e-5,
      py::arg("attn_ln_has_bias") = false,
      py::arg("ffn_ln_has_bias") = false,
      py::arg("arch_id") = 0,
      py::arg("op_flags") = 0,
      py::arg("vram_budget_bytes") = 0);
  m.def(
      "afm_torch_esmc_fwd",
      &py_esmc_fwd,
      py::arg("x_in"),
      py::arg("sequence_id"),
      py::arg("weight_slab"),
      py::arg("cublas_ws"),
      py::arg("n_layers"),
      py::arg("n_heads"),
      py::arg("ff_hidden"),
      py::arg("fp8_weight_mode"),
      py::arg("seq_id_kind"),
      py::arg("collect_all_hidden"),
      py::arg("save_for_bwd"),
      py::arg("residue_scaling_factor"),
      py::arg("rope_base"),
      py::arg("ln_eps"),
      py::arg("attn_ln_has_bias"),
      py::arg("ffn_ln_has_bias"),
      py::arg("x_out_is_fp32"),
      py::arg("op_flags") = 0,
      py::arg("vram_budget_bytes") = 0,
      py::arg("arch_id") = 0,
      py::arg("seqlen_offset") = 0);
  m.def(
      "afm_torch_esmc_bwd",
      &py_esmc_bwd,
      py::arg("dx_out"),
      py::arg("sequence_id"),
      py::arg("weight_slab"),
      py::arg("cublas_ws"),
      py::arg("tape"),
      py::arg("n_layers"),
      py::arg("n_heads"),
      py::arg("ff_hidden"),
      py::arg("fp8_weight_mode"),
      py::arg("seq_id_kind"),
      py::arg("residue_scaling_factor"),
      py::arg("rope_base"),
      py::arg("ln_eps"),
      py::arg("attn_ln_has_bias"),
      py::arg("ffn_ln_has_bias"),
      py::arg("x_in_is_fp32"),
      py::arg("op_flags") = 0,
      py::arg("vram_budget_bytes") = 0,
      py::arg("arch_id") = 0,
      py::arg("seqlen_offset") = 0);
  m.def("afm_torch_boltzgen_mini_trimul_fwd", &py_boltzgen_mini_trimul_fwd);
  m.def("afm_torch_boltzgen_miniformer_fwd", &py_boltzgen_miniformer_fwd);
  m.def("afm_torch_boltzgen_cond_trans_fwd", &py_boltzgen_cond_trans_fwd);
  m.def(
      "afm_torch_atom_window_attn_fwd",
      &py_atom_window_attn_fwd,
      py::arg("a_in"),
      py::arg("w_qkvg"),
      py::arg("o_w"),
      py::arg("q_b"),
      py::arg("g_b"),
      py::arg("o_b"),
      py::arg("z_atom_in"),
      py::arg("atom_pair_bias_in"),
      py::arg("ln_z_s"),
      py::arg("ln_z_b"),
      py::arg("z_proj_w"),
      py::arg("z_proj_b"),
      py::arg("q_window_start"),
      py::arg("k_window_start"),
      py::arg("atom_mask_u8"),
      py::arg("cublas_ws"),
      py::arg("h_heads"),
      py::arg("d_head"),
      py::arg("w_windows") = 0,
      py::arg("norm_z_kind") = 0,
      py::arg("norm_z_scale") = true,
      py::arg("norm_z_offset") = false,
      py::arg("clamp_k_window") = false,
      py::arg("has_gate") = true,
      py::arg("share_4win") = 0,
      py::arg("eps_z") = 1e-5,
      py::arg("scale_override") = 0.0,
      py::arg("mask_bias") = -1e9,
      py::arg("op_flags") = 0,
      py::arg("save_bias") = false,
      py::arg("save_lse") = false);
  m.def(
      "afm_torch_diff_precompute_biases",
      &py_diff_precompute_biases,
      py::arg("z"),
      py::arg("weight_slab"),
      py::arg("cublas_ws"),
      py::arg("model_kind"),
      py::arg("op_flags"),
      py::arg("n_blocks"),
      py::arg("h_s"),
      py::arg("eps_norm") = 1e-5,
      py::arg("use_e4m3") = false,
      py::arg("extra_attn_bias") = c10::nullopt,
      py::arg("seq_mask") = c10::nullopt);
  m.def(
      "afm_torch_atom_transformer_fwd",
      &py_atom_transformer_fwd,
      py::arg("a"),
      py::arg("s_cond"),
      py::arg("pair_bias_or_z"),
      py::arg("atom_mask"),
      py::arg("weight_slab"),
      py::arg("cublas_ws"),
      py::arg("op_flags"),
      py::arg("n_blocks"),
      py::arg("h_s"),
      py::arg("d_s"),
      py::arg("w_q") = 32,
      py::arg("w_k") = 128,
      py::arg("single_trans_hidden") = 0,
      py::arg("eps_norm") = 1e-5,
      py::arg("attn_mask_bias") = -1e9);
  m.def(
      "afm_torch_atom_swa_transformer_fwd",
      &py_atom_swa_transformer_fwd,
      py::arg("a"),
      py::arg("mod_6way"),
      py::arg("rope_cos"),
      py::arg("rope_sin"),
      py::arg("atom_mask"),
      py::arg("weight_slab"),
      py::arg("cublas_ws"),
      py::arg("op_flags"),
      py::arg("n_blocks"),
      py::arg("h_s"),
      py::arg("d_s"),
      py::arg("half_window") = 64,
      py::arg("single_trans_hidden") = 0,
      py::arg("eps_norm") = 1e-5,
      py::arg("has_gate") = false,
      py::arg("mod_silu") = false,
      py::arg("zero_invalid_q") = false,
      py::arg("rope_interleaved") = false,
      py::arg("zero_invalid_attn_only") = false);
  m.def(
      "afm_torch_kabsch_align_fwd",
      &py_kabsch_align_fwd,
      py::arg("x_src"),
      py::arg("x_tgt"),
      py::arg("weights"));
  m.def(
      "afm_torch_diff_edm_step_update",
      &py_diff_edm_step_update,
      py::arg("x"),
      py::arg("x_denoised"),
      py::arg("noise"),
      py::arg("sigma_sched"),
      py::arg("step_idx"),
      py::arg("gamma0") = 0.8,
      py::arg("gamma_min") = 1.0,
      py::arg("noise_scale") = 1.003,
      py::arg("step_scale") = 1.5,
      py::arg("gamma_policy") = 0);
  m.def(
      "afm_torch_diff_edm_pre_v2",
      &py_diff_edm_pre_v2,
      py::arg("x"),
      py::arg("noise"),
      py::arg("sigma_sched"),
      py::arg("step_idx"),
      py::arg("aug_rot"),
      py::arg("aug_trans"),
      py::arg("atom_weights"),
      py::arg("gamma0") = 0.8,
      py::arg("gamma_min") = 1.0,
      py::arg("noise_scale") = 1.003,
      py::arg("gamma_policy") = 0,
      py::arg("center") = false,
      py::arg("sigma_data") = 0.0,
      py::arg("seed_k0") = 0,
      py::arg("seed_k1") = 0);
  m.def(
      "afm_torch_diff_edm_post_v2",
      &py_diff_edm_post_v2,
      py::arg("x_aug"),
      py::arg("x_denoised"),
      py::arg("sigma_sched"),
      py::arg("step_idx"),
      py::arg("align_weights"),
      py::arg("gamma0") = 0.8,
      py::arg("gamma_min") = 1.0,
      py::arg("step_scale") = 1.5,
      py::arg("gamma_policy") = 0,
      py::arg("do_kabsch") = false);
  // Wave 12 Track A V2 exports.
  m.def("afm_torch_pf_capabilities_v2", &py_pf_capabilities_v2);
  m.def(
      "afm_torch_bias_projection_pack_v2",
      &py_bias_projection_pack_v2,
      py::arg("weights"),
      py::arg("T"),
      py::arg("Z"),
      py::arg("H"),
      py::arg("norm_kind") = 0,
      py::arg("flags") = 5,
      py::arg("eps") = 1e-5,
      py::arg("generation") = 0);
  m.def(
      "afm_torch_diff_precompute_biases_v2",
      &py_diff_precompute_biases_v2,
      py::arg("z"),
      py::arg("projection_slab"),
      py::arg("extra_bias"),
      py::arg("seq_mask"),
      py::arg("pair_mask"),
      py::arg("T"),
      py::arg("H"),
      py::arg("Z"),
      py::arg("source_layout"),
      py::arg("flags"),
      py::arg("eps"),
      py::arg("use_e4m3"),
      py::arg("norm_kind") = 0,
      py::arg("mask_bias") = -1e9);
  m.def("afm_torch_atom_query_v2", &py_atom_query_v2, py::arg("spec"));
  m.def(
      "afm_torch_atom_fwd_v2",
      &py_atom_fwd_v2,
      py::arg("x"),
      py::arg("cond"),
      py::arg("bias"),
      py::arg("rope_cos"),
      py::arg("rope_sin"),
      py::arg("mask"),
      py::arg("q_start"),
      py::arg("k_start"),
      py::arg("slab"),
      py::arg("scratch"),
      py::arg("cublas_ws"),
      py::arg("spec"),
      py::arg("eps_a"),
      py::arg("eps_s"),
      py::arg("eps_qk"),
      py::arg("eps_post"),
      py::arg("scale"),
      py::arg("mask_bias") = -1e9);
  m.def(
      "afm_torch_boltzgen_cond_trans_fwd_f32",
      &py_boltzgen_cond_trans_fwd_f32,
      py::arg("a"),
      py::arg("s"),
      py::arg("ln_s"),
      py::arg("gamma_w"),
      py::arg("gamma_b"),
      py::arg("beta_w"),
      py::arg("w_swish"),
      py::arg("w_ab"),
      py::arg("w_ba"),
      py::arg("og_w"),
      py::arg("og_b"),
      py::arg("residual"),
      py::arg("post_ln_s"),
      py::arg("post_ln_b"),
      py::arg("cublas_ws"),
      py::arg("eps_a") = 1e-5,
      py::arg("eps_s") = 1e-5,
      py::arg("eps_post") = 1e-5);
  // Wave 12 Track C MPNN exports.
  m.def("afm_torch_mpnn_query_sizes", &py_mpnn_query_sizes, py::arg("config"));
  m.def("afm_torch_mpnn_slab_offsets", &py_mpnn_slab_offsets, py::arg("config"));
  m.def(
      "afm_torch_mpnn_encode_fwd",
      &py_mpnn_encode_fwd,
      py::arg("slab"),
      py::arg("X_backbone"),
      py::arg("mask"),
      py::arg("residue_idx"),
      py::arg("chain_labels"),
      py::arg("k_neighbors"),
      py::arg("flags"),
      py::arg("scale") = 30.0,
      py::arg("eps") = 1e-5);
  m.def(
      "afm_torch_mpnn_decode_sample_fwd",
      &py_mpnn_decode_sample_fwd,
      py::arg("slab"),
      py::arg("h_V_enc"),
      py::arg("h_E_enc"),
      py::arg("E_idx"),
      py::arg("mask"),
      py::arg("chain_mask"),
      py::arg("S_true"),
      py::arg("decoding_order") = c10::nullopt,
      py::arg("bias_per_res") = c10::nullopt,
      py::arg("temperature_per_res") = c10::nullopt,
      py::arg("omit_mask") = c10::nullopt,
      py::arg("group_offsets") = c10::nullopt,
      py::arg("group_nodes") = c10::nullopt,
      py::arg("group_weights") = c10::nullopt,
      py::arg("external_u_or_gumbel") = c10::nullopt,
      py::arg("seed") = 0ULL,
      py::arg("rng_offset") = 0ULL,
      py::arg("sample_mode") = 0,
      py::arg("flags") = 0,
      py::arg("scale") = 30.0,
      py::arg("eps") = 1e-5);
  m.def(
      "afm_torch_mpnn_sample_fwd",
      &py_mpnn_sample_fwd,
      py::arg("slab"),
      py::arg("X_backbone"),
      py::arg("mask"),
      py::arg("residue_idx"),
      py::arg("chain_labels"),
      py::arg("chain_mask"),
      py::arg("S_true"),
      py::arg("decoding_order") = c10::nullopt,
      py::arg("bias_per_res") = c10::nullopt,
      py::arg("temperature_per_res") = c10::nullopt,
      py::arg("omit_mask") = c10::nullopt,
      py::arg("group_offsets") = c10::nullopt,
      py::arg("group_nodes") = c10::nullopt,
      py::arg("group_weights") = c10::nullopt,
      py::arg("external_u_or_gumbel") = c10::nullopt,
      py::arg("seed") = 0ULL,
      py::arg("rng_offset") = 0ULL,
      py::arg("k_neighbors") = 48,
      py::arg("sample_mode") = 0,
      py::arg("flags") = 0,
      py::arg("scale") = 30.0,
      py::arg("eps") = 1e-5);
  // Wave 14 Track W14-I Flash-IPA & Sparse-Edge exports.
  m.def(
      "afm_torch_ipa_query_sizes",
      &py_ipa_query_sizes,
      py::arg("B"),
      py::arg("N"),
      py::arg("H"),
      py::arg("C_h"),
      py::arg("N_qp"),
      py::arg("N_vp"),
      py::arg("C_z"),
      py::arg("flags"),
      py::arg("logit_scale_scalar") = 0.0,
      py::arg("logit_scale_point") = 0.0,
      py::arg("logit_scale_pair") = 0.0,
      py::arg("eps") = 1e-8,
      py::arg("arch_id") = 0);
  m.def(
      "afm_torch_ipa_fwd",
      &py_ipa_fwd,
      py::arg("q_scalar"),
      py::arg("k_scalar"),
      py::arg("v_scalar"),
      py::arg("q_pts"),
      py::arg("k_pts"),
      py::arg("v_pts"),
      py::arg("rot"),
      py::arg("trans"),
      py::arg("head_weights"),
      py::arg("pair_bias") = c10::nullopt,
      py::arg("z") = c10::nullopt,
      py::arg("mask") = c10::nullopt,
      py::arg("logit_scale_scalar") = 0.0,
      py::arg("logit_scale_point") = 0.0,
      py::arg("logit_scale_pair") = 0.0,
      py::arg("raw_head_weights") = false,
      py::arg("eps") = 1e-8);
  m.def(
      "afm_torch_ipa_bwd",
      &py_ipa_bwd,
      py::arg("grad_out_scalar"),
      py::arg("grad_out_pts_local"),
      py::arg("grad_out_pts_norm"),
      py::arg("grad_out_pair"),
      py::arg("q_scalar"),
      py::arg("k_scalar"),
      py::arg("v_scalar"),
      py::arg("q_pts"),
      py::arg("k_pts"),
      py::arg("v_pts"),
      py::arg("rot"),
      py::arg("trans"),
      py::arg("head_weights"),
      py::arg("pair_bias"),
      py::arg("z"),
      py::arg("mask"),
      py::arg("out_scalar"),
      py::arg("out_pts_local"),
      py::arg("out_pts_norm"),
      py::arg("out_pair"),
      py::arg("lse"),
      py::arg("logit_scale_scalar") = 0.0,
      py::arg("logit_scale_point") = 0.0,
      py::arg("logit_scale_pair") = 0.0,
      py::arg("raw_head_weights") = false,
      py::arg("eps") = 1e-8);
  m.def(
      "afm_torch_edge_query_sizes",
      &py_edge_query_sizes,
      py::arg("op_kind"),
      py::arg("B"),
      py::arg("N_q"),
      py::arg("N_k"),
      py::arg("K"),
      py::arg("H"),
      py::arg("D_or_C"),
      py::arg("flags"));
  m.def(
      "afm_torch_edge_knn_build",
      &py_edge_knn_build,
      py::arg("coords_q"),
      py::arg("coords_k") = c10::nullopt,
      py::arg("mask_q") = c10::nullopt,
      py::arg("mask_k") = c10::nullopt,
      py::arg("k") = 48,
      py::arg("exclude_self") = true,
      py::arg("num_rbf") = 16,
      py::arg("rbf_min") = 2.0,
      py::arg("rbf_max") = 22.0,
      py::arg("rbf_sigma") = 0.0,
      py::arg("compute_unit_vec") = false,
      py::arg("eps") = 1e-6);
  m.def(
      "afm_torch_edge_attn_fwd",
      &py_edge_attn_fwd,
      py::arg("q"),
      py::arg("k"),
      py::arg("v"),
      py::arg("nbr_idx"),
      py::arg("edge_bias") = c10::nullopt,
      py::arg("nbr_mask") = c10::nullopt,
      py::arg("scale") = 0.0);
  m.def(
      "afm_torch_edge_attn_bwd",
      &py_edge_attn_bwd,
      py::arg("grad_out"),
      py::arg("q"),
      py::arg("k"),
      py::arg("v"),
      py::arg("nbr_idx"),
      py::arg("edge_bias"),
      py::arg("nbr_mask"),
      py::arg("out"),
      py::arg("lse"),
      py::arg("scale") = 0.0);
  m.def(
      "afm_torch_edge_message_reduce_fwd",
      &py_edge_message_reduce_fwd,
      py::arg("src_nodes"),
      py::arg("nbr_idx"),
      py::arg("edge_feat") = c10::nullopt,
      py::arg("gate") = c10::nullopt,
      py::arg("gate_sigmoid") = false,
      py::arg("nbr_mask") = c10::nullopt,
      py::arg("reduce_op") = std::string("sum"));
  m.def(
      "afm_torch_edge_message_reduce_bwd",
      &py_edge_message_reduce_bwd,
      py::arg("grad_out"),
      py::arg("src_nodes"),
      py::arg("nbr_idx"),
      py::arg("edge_feat"),
      py::arg("gate"),
      py::arg("gate_sigmoid"),
      py::arg("nbr_mask"),
      py::arg("reduce_op"),
      py::arg("out"),
      py::arg("argmax_idx"));
  // Wave 16-I additive exports (pf_grad_v1, w8_v1, esmc_fwd_combine, ecosystem_ext).
  m.def("afm_torch_pf_grad_version_v1", &py_pf_grad_version_v1);
  m.def(
      "afm_torch_pf_grad_query_v1",
      &py_pf_grad_query_v1,
      py::arg("spec"),
      py::arg("cfg"));
  m.def(
      "afm_torch_pf_grad_save_v1",
      &py_pf_grad_save_v1,
      py::arg("spec"),
      py::arg("cfg"),
      py::arg("slab"),
      py::arg("cublas_ws"),
      py::arg("x_primary"),
      py::arg("x_aux") = c10::nullopt,
      py::arg("x_cond") = c10::nullopt,
      py::arg("x_bias") = c10::nullopt,
      py::arg("seq_mask_u8") = c10::nullopt,
      py::arg("pair_mask_2d_u8") = c10::nullopt,
      py::arg("msa_mask_u8") = c10::nullopt,
      py::arg("seq_weights_f32") = c10::nullopt);
  m.def(
      "afm_torch_pf_grad_bwd_v1",
      &py_pf_grad_bwd_v1,
      py::arg("spec"),
      py::arg("cfg"),
      py::arg("slab"),
      py::arg("cublas_ws"),
      py::arg("tape"),
      py::arg("x_primary"),
      py::arg("x_aux") = c10::nullopt,
      py::arg("x_cond") = c10::nullopt,
      py::arg("x_bias") = c10::nullopt,
      py::arg("dy_primary"),
      py::arg("dy_aux") = c10::nullopt,
      py::arg("seq_mask_u8") = c10::nullopt,
      py::arg("pair_mask_2d_u8") = c10::nullopt,
      py::arg("msa_mask_u8") = c10::nullopt,
      py::arg("seq_weights_f32") = c10::nullopt,
      py::arg("need_dx_aux") = false,
      py::arg("need_dx_cond") = false,
      py::arg("need_dx_bias") = false);
  m.def(
      "afm_torch_pf_grad_route_stats_v1",
      &py_pf_grad_route_stats_v1,
      py::arg("reset") = false);
  m.def(
      "afm_torch_w8_query_v1",
      &py_w8_query_v1,
      py::arg("format"),
      py::arg("flags"),
      py::arg("out_features"),
      py::arg("in_features"),
      py::arg("role") = 0,
      py::arg("scale_dtype") = 0,
      py::arg("m_tokens") = 0,
      py::arg("arch_id") = 0);
  m.def(
      "afm_torch_w8_pack_v1",
      &py_w8_pack_v1,
      py::arg("src_w"),
      py::arg("src_bias") = c10::nullopt,
      py::arg("format"),
      py::arg("flags"),
      py::arg("role") = 0,
      py::arg("scale_dtype") = 0,
      py::arg("arch_id") = 0);
  m.def(
      "afm_torch_w8_fwd_v1",
      &py_w8_fwd_v1,
      py::arg("x_in"),
      py::arg("slab"),
      py::arg("out_features"),
      py::arg("in_features"),
      py::arg("format"),
      py::arg("flags"),
      py::arg("role") = 0,
      py::arg("scale_dtype") = 0,
      py::arg("arch_id") = 0);
  m.def(
      "afm_torch_esmc_fwd_combine",
      &py_esmc_fwd_combine,
      py::arg("x_in"),
      py::arg("sequence_id"),
      py::arg("weight_slab"),
      py::arg("cublas_ws"),
      py::arg("combine_weights"),
      py::arg("n_layers"),
      py::arg("n_heads"),
      py::arg("ff_hidden"),
      py::arg("fp8_weight_mode"),
      py::arg("seq_id_kind"),
      py::arg("residue_scaling_factor"),
      py::arg("rope_base"),
      py::arg("ln_eps"),
      py::arg("attn_ln_has_bias"),
      py::arg("ffn_ln_has_bias"),
      py::arg("x_out_is_fp32"),
      py::arg("combine_out_is_fp32"),
      py::arg("op_flags") = 0,
      py::arg("vram_budget_bytes") = 0,
      py::arg("arch_id") = 0,
      py::arg("seqlen_offset") = 0);
  m.def(
      "afm_torch_eco_axial_rope3d_fwd",
      &py_eco_axial_rope3d_fwd,
      py::arg("x"),
      py::arg("coords"),
      py::arg("inv_freq") = c10::nullopt,
      py::arg("out_dim") = 0,
      py::arg("rope_base") = 10000.0,
      py::arg("interleaved") = false);
  m.def(
      "afm_torch_eco_axial_rope3d_bwd",
      &py_eco_axial_rope3d_bwd,
      py::arg("d_out"),
      py::arg("coords"),
      py::arg("x") = c10::nullopt,
      py::arg("inv_freq") = c10::nullopt,
      py::arg("in_dim") = 0,
      py::arg("rope_base") = 10000.0,
      py::arg("interleaved") = false,
      py::arg("need_d_x") = true,
      py::arg("need_d_coords") = false);
  m.def(
      "afm_torch_eco_rfd4_rms_adaln_fwd",
      &py_eco_rfd4_rms_adaln_fwd,
      py::arg("B"),
      py::arg("L"),
      py::arg("C"),
      py::arg("H"),
      py::arg("C_ff"),
      py::arg("C_z"),
      py::arg("eps") = 1e-5,
      py::arg("bf16_io") = false,
      py::arg("qk_per_head") = false,
      py::arg("a") = c10::nullopt,
      py::arg("gamma_a") = c10::nullopt,
      py::arg("scale_raw") = c10::nullopt,
      py::arg("shift") = c10::nullopt,
      py::arg("q_in") = c10::nullopt,
      py::arg("k_in") = c10::nullopt,
      py::arg("gamma_q") = c10::nullopt,
      py::arg("gamma_k") = c10::nullopt,
      py::arg("swiglu_ab") = c10::nullopt,
      py::arg("z") = c10::nullopt,
      py::arg("gamma_z") = c10::nullopt,
      py::arg("w_pair_2h") = c10::nullopt);
  m.def(
      "afm_torch_eco_chai1_parallel_pair_merge",
      &py_eco_chai1_parallel_pair_merge,
      py::arg("z_in"),
      py::arg("tri_mul_out"),
      py::arg("tri_attn_out"),
      py::arg("gate_mul") = c10::nullopt,
      py::arg("gate_attn") = c10::nullopt,
      py::arg("pair_mask") = c10::nullopt);
  m.def(
      "afm_torch_eco_esm3_geom_attn_fwd",
      &py_eco_esm3_geom_attn_fwd,
      py::arg("q"),
      py::arg("k"),
      py::arg("v"),
      py::arg("rot"),
      py::arg("trans"),
      py::arg("q_dist_pts") = c10::nullopt,
      py::arg("k_dist_pts") = c10::nullopt,
      py::arg("q_dir_vecs") = c10::nullopt,
      py::arg("k_dir_vecs") = c10::nullopt,
      py::arg("v_pts") = c10::nullopt,
      py::arg("dist_w") = c10::nullopt,
      py::arg("dir_w") = c10::nullopt,
      py::arg("mask") = c10::nullopt,
      py::arg("scale_scalar") = 0.0,
      py::arg("scale_dist") = 0.0,
      py::arg("scale_dir") = 0.0,
      py::arg("raw_weights") = false,
      py::arg("origin_dist") = false,
      py::arg("return_lse") = false);
}
