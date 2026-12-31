# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 13 Track W13-A CPU verification tests:
  1. Split EDM V2 PRE / POST C-ABI structs, validation, stub dispatch, and PyTorch ops/refs.
  2. Wide Pairformer (C_z=256/320/384/512) Seam 1, L%8!=0 tail handling, and C_z=256 TM_in->PT fusion.
  3. H_tri <= 16 backward ceiling (engine layout, ops eligibility, reduce_db SMEM template).
  4. Asymmetric single_trans expansion factor (C_s=512, C_trans_s=2048 w/ pair_trans factor=2).
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import shutil
import subprocess
import sysconfig

import pytest
from _cuda_mock_helpers import ENGINE_FP32_LAUNCHER_STUBS_BODY
import torch
from torch.utils import cpp_extension

from ariax_formers.core.paths import csrc_root
from ariax_formers.torch import ops as torch_ops

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = csrc_root() / "core"
ABI_DIR = CORE_DIR / "abi"
TORCH_EXT_DIR = csrc_root() / "torch_ext"

AFM_PF_OK = 0
AFM_PF_ERR_INVALID_ARG = 1
AFM_PF_ERR_UNSUPPORTED_ARCH = 2
AFM_PF_ERR_UNSUPPORTED = 7

AFM_PF_MODEL_AF3 = 1
AFM_PF_MODEL_ESMFOLD2 = 6

AFM_PF_OP_SKIP_TRIATTN = 1 << 0
AFM_PF_OP_TRANS_SWIGLU = 1 << 2
AFM_PF_OP_SINGLE_APB = 1 << 3
AFM_PF_OP_MASK_ALL_VALID = 1 << 17

AFM_EDM_PRE_CENTER = 1 << 0
AFM_EDM_PRE_SCALE_C_IN = 1 << 1
AFM_EDM_POST_KABSCH = 1 << 0


class AfmPfNormDesc(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint8),
        ("has_scale", ctypes.c_uint8),
        ("has_offset", ctypes.c_uint8),
        ("is_adaln", ctypes.c_uint8),
        ("eps_f32", ctypes.c_float),
    ]


class AfmPfConfig(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("model_kind", ctypes.c_uint32),
        ("num_blocks", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("B_samples", ctypes.c_uint32),
        ("N_msa", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("C_z_mid", ctypes.c_uint32),
        ("C_s", ctypes.c_uint32),
        ("C_m", ctypes.c_uint32),
        ("H_tri", ctypes.c_uint32),
        ("D_tri", ctypes.c_uint32),
        ("H_s", ctypes.c_uint32),
        ("D_s", ctypes.c_uint32),
        ("H_m", ctypes.c_uint32),
        ("D_m", ctypes.c_uint32),
        ("trans_factor", ctypes.c_uint32),
        ("op_flags", ctypes.c_uint64),
        ("ln_eps_f32", ctypes.c_float),
        ("_pad0", ctypes.c_uint32),
        ("norm_pair", AfmPfNormDesc),
        ("norm_single", AfmPfNormDesc),
        ("norm_msa", AfmPfNormDesc),
        ("reserved", ctypes.c_uint32 * 8),
    ]


class AfmPfSizes(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("slab_bytes", ctypes.c_uint64),
        ("block_stride_bytes", ctypes.c_uint64),
        ("fwd_scratch_bytes", ctypes.c_uint64),
        ("bwd_tape_bytes", ctypes.c_uint64),
        ("bwd_scratch_bytes", ctypes.c_uint64),
        ("cublas_ws_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 4),
    ]


class AfmPfDiffEdmPreV2Args(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("num_elems", ctypes.c_uint64),
        ("num_steps", ctypes.c_uint32),
        ("step_idx_imm", ctypes.c_uint32),
        ("seed_k0", ctypes.c_uint32),
        ("seed_k1", ctypes.c_uint32),
        ("noise_scale", ctypes.c_float),
        ("gamma0", ctypes.c_float),
        ("gamma_min", ctypes.c_float),
        ("gamma_policy", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_atoms", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("sigma_data", ctypes.c_float),
        ("step_idx_ptr", ctypes.c_void_p),
        ("sigmas", ctypes.c_void_p),
        ("gammas", ctypes.c_void_p),
        ("x_in", ctypes.c_void_p),
        ("noise", ctypes.c_void_p),
        ("aug_rot", ctypes.c_void_p),
        ("aug_trans", ctypes.c_void_p),
        ("atom_weights", ctypes.c_void_p),
        ("x_aug_out", ctypes.c_void_p),
        ("x_noisy_in_out", ctypes.c_void_p),
        ("t_hat_out", ctypes.c_void_p),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class AfmPfDiffEdmPostV2Args(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("num_elems", ctypes.c_uint64),
        ("num_steps", ctypes.c_uint32),
        ("step_idx_imm", ctypes.c_uint32),
        ("advance_step_idx", ctypes.c_uint32),
        ("gamma_policy", ctypes.c_uint32),
        ("step_scale", ctypes.c_float),
        ("gamma0", ctypes.c_float),
        ("gamma_min", ctypes.c_float),
        ("B", ctypes.c_uint32),
        ("N_atoms", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("step_idx_ptr", ctypes.c_void_p),
        ("sigmas", ctypes.c_void_p),
        ("gammas", ctypes.c_void_p),
        ("x_aug", ctypes.c_void_p),
        ("x_denoised", ctypes.c_void_p),
        ("align_weights", ctypes.c_void_p),
        ("x_aligned_ws", ctypes.c_void_p),
        ("x_out", ctypes.c_void_p),
        ("t_hat_out", ctypes.c_void_p),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class AfmPfPairformerFwdArgs(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("cfg", AfmPfConfig),
        ("s_in", ctypes.c_void_p),
        ("s_out", ctypes.c_void_p),
        ("z_in", ctypes.c_void_p),
        ("z_out", ctypes.c_void_p),
        ("seq_mask_u8", ctypes.c_void_p),
        ("pair_mask_2d_u8", ctypes.c_void_p),
        ("slab", ctypes.c_void_p),
        ("slab_bytes", ctypes.c_uint64),
        ("scratch", ctypes.c_void_p),
        ("scratch_bytes", ctypes.c_uint64),
        ("cublas_ws", ctypes.c_void_p),
        ("cublas_ws_bytes", ctypes.c_uint64),
        ("tape_out", ctypes.c_void_p),
        ("tape_bytes", ctypes.c_uint64),
        ("save_for_bwd", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


def _build_cpu_core_so(tmp_path: Path) -> ctypes.CDLL:
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None
    so_path = tmp_path / "libafm_w13_cpu.so"
    cmd = [
        cxx, "-std=c++20", "-O1", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror",
        f"-I{CORE_DIR}",
        f"-I{ABI_DIR}",
        f"-I{CORE_DIR / 'core'}",
        f"-I{CORE_DIR / 'engine'}",
        str(CORE_DIR / "core" / "afm_pairformer_api.cpp"),
        str(CORE_DIR / "engine" / "pairformer_engine.cpp"),
        "-o", str(so_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CPU core build failed:\n{proc.stderr}"
    return ctypes.CDLL(str(so_path))


def _build_cuda_stub_core_so(tmp_path: Path) -> ctypes.CDLL:
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None
    stub_inc = tmp_path / "cu_inc"
    stub_inc.mkdir(exist_ok=True)
    (stub_inc / "cuda_runtime.h").write_text(
        r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorInvalidValue = 1;
constexpr unsigned int cudaEventDisableTiming = 2u;
constexpr unsigned int cudaStreamNonBlocking = 1u;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };
enum cudaDeviceAttr {
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76,
  cudaDevAttrMultiProcessorCount = 16,
};
#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __restrict__
#define __restrict__
#endif
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {
  *v = (a == cudaDevAttrComputeCapabilityMajor) ? 12 : 0; return cudaSuccess;
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = cudaStreamCaptureStatusNone; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) { *e = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void**, size_t) { return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
""",
        encoding="utf-8",
    )
    (stub_inc / "cuda_fp16.h").write_text("#pragma once\nstruct __half { unsigned short x; };\n", encoding="utf-8")
    (stub_inc / "cublas_v2.h").write_text(
        r"""
#pragma once
#include <cstddef>
using cublasHandle_t = void*;
using cublasStatus_t = int;
constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = 0;
enum cudaDataType { CUDA_R_16BF = 14 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cublasComputeType_t { CUBLAS_COMPUTE_32F = 68 };
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
inline cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = reinterpret_cast<void*>(0x100); return 0; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, void*) { return 0; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return 0; }
inline cublasStatus_t cublasGemmEx(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType, int, const void*, cudaDataType, int,
    const void*, void*, cudaDataType, int, cublasComputeType_t, cublasGemmAlgo_t) { return 0; }
inline cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType, int, long long, const void*, cudaDataType, int, long long,
    const void*, void*, cudaDataType, int, long long, int, cublasComputeType_t, cublasGemmAlgo_t) { return 0; }
""",
        encoding="utf-8",
    )
    (stub_inc / "cuda_bf16.h").write_text("#pragma once\nstruct __nv_bfloat16 { unsigned short x; };\n", encoding="utf-8")

    stub_cpp = tmp_path / "stubs.cpp"
    stub_cpp.write_text(
        r"""
#include <cstdint>
#include <cstring>
#include "core/tc2_trunk_internal.hpp"
#include "engine/pairformer_engine.hpp"
#include "kernels/common/pair_swiglu.cuh"
#include "kernels/common/trimul_c256.cuh"
#include "kernels/common/single_apb.cuh"
#include "kernels/common/atom_window_attn.cuh"
#include "kernels/common/boltzgen_ops.cuh"
#include "kernels/common/msa_opm_mxfp8.hpp"
#include "kernels/common/msa_pwa.cuh"
#include "kernels/common/diffusion_200step.cuh"
#include "kernels/common/pairformer_bwd.cuh"
#include "kernels/sm120a/pairformer_megafuse_sm120a.cuh"
#include "kernels/sm120a/pairformer_mxfp8_sm120a.cuh"

static struct {
  int edm_step_calls, edm_pre_phase, edm_post_phase, edm_pre_backend_calls, edm_adv_calls, kabsch_calls;
  int seam1_calls, seam1_cz, seam1_ls, seam1_zmid_nonnull;
  int ctr_only_calls, ctr_from_ab_calls, seam_tmin_pt_calls, seam_tmin_pt_ls, from_ab_calls;
  int seam_tmin_pt_ret;
  int tm_launch_calls, pt_launch_calls;
} g_rec{};

extern "C" void w13_reset() { std::memset(&g_rec, 0, sizeof(g_rec)); }
extern "C" void w13_set_tmin_pt_ret(int r) { g_rec.seam_tmin_pt_ret = r; }
extern "C" int w13_get(int idx) {
  switch (idx) {
    case 0: return g_rec.edm_step_calls;
    case 1: return g_rec.edm_pre_phase;
    case 2: return g_rec.edm_post_phase;
    case 3: return g_rec.edm_pre_backend_calls;
    case 4: return g_rec.edm_adv_calls;
    case 5: return g_rec.kabsch_calls;
    case 6: return g_rec.seam1_calls;
    case 7: return g_rec.seam1_cz;
    case 8: return g_rec.seam1_ls;
    case 9: return g_rec.seam1_zmid_nonnull;
    case 10: return g_rec.ctr_only_calls;
    case 11: return g_rec.ctr_from_ab_calls;
    case 12: return g_rec.seam_tmin_pt_calls;
    case 13: return g_rec.seam_tmin_pt_ls;
    case 14: return g_rec.from_ab_calls;
    case 15: return g_rec.tm_launch_calls;
    case 16: return g_rec.pt_launch_calls;
    default: return -1;
  }
}

extern "C" Tc2Status tc2_trunk_get_arch_ops(uint32_t, const Tc2ArchOps** out_ops) {
  if (out_ops) *out_ops = nullptr;
  return static_cast<Tc2Status>(-1);
}
namespace tc2::trunk {
uint64_t wl_block_bytes(uint32_t) noexcept { return 4096ULL; }
int32_t launch_mxfp8_prepack_wout(uint32_t, uint8_t, const void*, uint8_t*, uint8_t*, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_fused_opm(int32_t, const MxFp8FusedOpmParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
}

namespace ariax_formers::pf {
int32_t pf_norm_rows_launch(const void*, void*, float*, uint64_t, uint32_t, uint8_t, uint8_t, uint8_t, const float*, const float*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_adaln_launch(const void*, const void*, void*, void*, const float*, const void*, const float*, const void*, uint64_t, uint32_t, float, void*, void*, cublasHandle_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_gated_residual_launch(const void*, const void*, const float*, const void*, const float*, void*, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_write_slab_header_async(void*, const void*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trans_fwd_launch(const PfTransParams&, const void*, const void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { ++g_rec.pt_launch_calls; return AFM_PF_OK; }
int32_t pf_trans_bwd_launch(const PfTransParams&, const void*, const float*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_pack_launch(uint32_t, uint32_t, uint8_t, uint8_t, const AfmPfTriMulRaw&, uint8_t*, const PfTriMulOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_pack_launch(uint32_t, uint32_t, uint32_t, uint8_t, const AfmPfTriAttnRaw&, uint8_t*, const PfTriAttnOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_pack_v1_pair_c128_launch(uint32_t, uint8_t, const AfmPfTriMulRaw&, const AfmPfTriMulRaw&, const AfmPfTriAttnRaw&, const AfmPfTriAttnRaw&, uint8_t*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_launch(const PfTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { ++g_rec.tm_launch_calls; return AFM_PF_OK; }
int32_t pf_trimul_fwd_save_tcll_launch(const PfTriMulParams&, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_ctr_only_launch(const PfTriMulParams& p, const void*, void*, uint32_t* out_np, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_rec.ctr_only_calls;
  *out_np = (p.L + 7u) & ~7u;
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_from_ab_launch(const PfTriMulParams&, const void*, const void*, const void*, uint32_t, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_rec.from_ab_calls;
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_ctr_only_from_ab_backend(uint32_t, uint32_t, uint8_t, uint32_t, const void*, const void*, void*, void*, uint64_t, int, void*) noexcept {
  ++g_rec.ctr_from_ab_calls;
  return AFM_PF_OK;
}
int32_t pf_seam_tmin_k3_to_pt_backend(const PfSeamTmInPtArgs& a, int, void*) noexcept {
  ++g_rec.seam_tmin_pt_calls;
  g_rec.seam_tmin_pt_ls = static_cast<int>(a.Ls);
  return g_rec.seam_tmin_pt_ret;
}
int32_t pf_triattn_fwd_launch(const PfTriAttnParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_single_apb_fwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, float*, void*, void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_single_apb_bwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, const void*, void*, void*, void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trans_swiglu_bwd_launch(const PfTransParams&, const void*, const void*, const float*, const void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_bwd_zero_atomic_launch(const PfTriAttnParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, void*, unsigned long long, void*, unsigned long long, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_with_saved_tcll_launch(const PfTriMulParams&, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, unsigned long long, void*, unsigned long long, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_msa_pwa_fused_v2_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, unsigned long long, void*, unsigned long long, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_atom_window_attn_fwd_v2_launch(const PfAtomWindowAttnParams&, uint8_t, uint8_t, const void*, const void*, const void*, const int*, const int*, const uint8_t*, void*, void*, float*, void*, unsigned long long, void*, unsigned long long, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_gemm_nt_bf16_lt(void*, int, void*, void*, unsigned long long, int, int, int, const void*, int, const void*, int, void*, int, float, float) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_qk_norm_packed_qkvg_launch(const PfBoltzGenQkNormParams&, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_mini_trimul_fwd_launch(const PfBoltzGenMiniTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, unsigned long long, void*, unsigned long long, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_miniformer_stack_fwd_launch(const PfBoltzGenMiniformerLayerParams*, uint32_t, const void*, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, unsigned long long, void*, unsigned long long, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_cond_trans_fwd_launch(const PfBoltzGenCondTransParams&, const void*, const void*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_single_apb_fp32_fwd_launch(const PfSingleApbParams&, const float*, const void*, const void*, const void*, uint8_t, float*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_single_trans_fp32_fwd_launch(const PfTransParams&, const void*, void*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_transpose_mask_lm_to_cll_launch(const void*, void*, uint32_t, uint32_t, const uint8_t*, const uint8_t*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_opm_fwd_launch(const PfOpmParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_cond_trans_f32_fwd_launch(const PfBoltzGenCondTransParams&, const void*, const void*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_msa_pwa_fwd_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_precompute_all_biases_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_precompute_all_biases_e4m3_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, uint8_t*, float*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_transpose_llh_to_hll_launch(const void*, void*, uint64_t, uint64_t, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_bf16_bias_to_e4m3_launch(const void*, uint8_t*, float*, uint32_t, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_multisample_apb_attn_launch(const PfDiffAttnParams&, const void*, const void*, const void*, const void*, const void*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_multisample_apb_attn_v2_launch(const PfDiffAttnV2Params&, const void*, const void*, const void*, const void*, const float*, const void*, const float*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_unpack_llbh_to_bhll_launch(const void*, void*, uint32_t, uint32_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_fold_extra_and_mask_bf16_launch(void*, uint32_t, uint32_t, uint32_t, const void*, uint8_t, const uint8_t*, const uint8_t*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_kabsch_align_fwd_launch(const float*, const float*, const float*, float*, uint32_t, uint32_t, cudaStream_t) noexcept { ++g_rec.kabsch_calls; return AFM_PF_OK; }
int32_t pf_diff_edm_step_update_launch(const PfDiffEdmStepParams& p, const float*, const float*, float*, float*, cudaStream_t) noexcept {
  ++g_rec.edm_step_calls;
  if (p.phase == 0u) g_rec.edm_pre_phase = 1;
  if (p.phase == 1u) g_rec.edm_post_phase = 1;
  return AFM_PF_OK;
}
int32_t pf_diff_edm_pre_v2_backend(const AfmPfDiffEdmPreV2Args*, void*) noexcept { ++g_rec.edm_pre_backend_calls; return AFM_PF_OK; }
int32_t pf_diff_step_idx_advance_launch(uint32_t*, uint32_t, cudaStream_t) noexcept { ++g_rec.edm_adv_calls; return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_window_launch(const PfDiffCondWindowParams&, const void*, const float*, const float*, const void*, const void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_launch(uint64_t, uint32_t, float, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_2site_launch(uint64_t, uint32_t, float, float, const void*, const float*, const void*, const void*, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_fused_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, const void*, const void*, const void*, const float*, void*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_cublas_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_double_gate_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, const float*, const float*, uint8_t, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_norm_modulate_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_norm_modulate_v2_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_norm_modulate_v3_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, uint8_t, float, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_outproj_gated_res_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_outproj_gated_res_v2_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_add_q_bias_inplace_launch(void*, const float*, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
void pf_diff_set_cublaslt_tile(int) noexcept {}
int32_t pf_diff_adaln_cond_direct_asym_launch(uint64_t, uint32_t, uint32_t, float, uint8_t, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_2site_asym_launch(uint64_t, uint32_t, uint32_t, float, float, uint8_t, const void*, const float*, const void*, const void*, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
uint32_t pf_cached_sm_count(int, cudaStream_t) noexcept { return 120u; }
int32_t pf_trimul_bwd_launch(const PfTriMulParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_from_saved_launch(const PfTriMulParams&, const void*, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_bwd_launch(const PfTriAttnParams&, const void*, const void*, const void*, const void*, const float*, uint8_t, const uint8_t*, const uint8_t*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_norm_bwd_launch(const void*, const void*, const void*, const float*, const void*, void*, uint64_t, uint32_t, uint8_t, uint8_t, const float*, uint8_t, cudaStream_t) noexcept { return AFM_PF_OK; }

namespace megafuse {
int32_t launch_seam1_tm_out_k3_to_tm_in_k1(int32_t cz, const Seam1LaunchParams& p, int32_t, void*) noexcept {
  ++g_rec.seam1_calls;
  g_rec.seam1_cz = cz;
  g_rec.seam1_ls = static_cast<int>(p.Ls);
  g_rec.seam1_zmid_nonnull = (p.z_mid_out != nullptr) ? 1 : 0;
  return AFM_PF_OK;
}
int32_t launch_seam25_swiglu_dual_emit(int32_t, const Seam25LaunchParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_pair_trans_wide_sm120a(int32_t, const PairTransWideParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
}

namespace mxfp8 {
int32_t launch_pack_bf16_to_mxfp8_hbm(int32_t, const void*, uint8_t*, uint8_t*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_pair_swiglu(int32_t, int32_t, const MxFp8PairSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_trimul_k1_producer(int32_t, int32_t, int32_t, const MxFp8TriMulK1Params&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_trimul_contraction(int32_t, int32_t, const MxFp8TriMulCtrParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_diff_ffw_swiglu(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_diff_ffw_swiglu_ws(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, uint64_t, void*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
}
}
""",
        encoding="utf-8",
    )
    so_path = tmp_path / "libafm_w13_stub_cuda.so"
    cmd = [
        cxx, "-std=c++20", "-O1", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror",
        "-DAFM_PF_HAS_CUDA=1", "-DTC2_HAS_CUDA=1",
        f"-I{stub_inc}",
        f"-I{CORE_DIR}",
        f"-I{ABI_DIR}",
        f"-I{CORE_DIR / 'core'}",
        f"-I{CORE_DIR / 'engine'}",
        str(CORE_DIR / "core" / "afm_pairformer_api.cpp"),
        str(CORE_DIR / "engine" / "pairformer_engine.cpp"),
        str(stub_cpp),
        "-o", str(so_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CUDA-stub core build failed:\n{proc.stderr}"
    return ctypes.CDLL(str(so_path))


def _make_pf_cfg(
    *,
    L: int = 64,
    C_z: int = 128,
    C_z_mid: int = 128,
    C_s: int = 0,
    H_tri: int = 4,
    D_tri: int = 32,
    H_s: int = 0,
    D_s: int = 0,
    trans_factor: int = 4,
    op_flags: int = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_MASK_ALL_VALID,
    model_kind: int = AFM_PF_MODEL_AF3,
    arch_id: int = 120,
    single_trans_factor: int = 0,
) -> AfmPfConfig:
    cfg = AfmPfConfig()
    cfg.struct_bytes = ctypes.sizeof(cfg)
    cfg.arch_id = arch_id
    cfg.model_kind = model_kind
    cfg.num_blocks = 1
    cfg.L = L
    cfg.B_samples = 1
    cfg.C_z = C_z
    cfg.C_z_mid = C_z_mid
    cfg.C_s = C_s
    cfg.H_tri = H_tri
    cfg.D_tri = D_tri
    cfg.H_s = H_s
    cfg.D_s = D_s
    cfg.trans_factor = trans_factor
    cfg.op_flags = op_flags
    cfg.ln_eps_f32 = 1e-5
    cfg.norm_pair = AfmPfNormDesc(0, 1, 1, 0, 1e-5)
    cfg.norm_single = AfmPfNormDesc(0, 1, 1, 0, 1e-5)
    cfg.reserved[3] = single_trans_factor
    return cfg


def _align256(n: int) -> int:
    return (n + 255) & ~255


def test_w13_edm_pre_post_abi_and_cpu_validation(tmp_path: Path) -> None:
    assert ctypes.sizeof(AfmPfConfig) == 144
    assert ctypes.sizeof(AfmPfDiffEdmPreV2Args) == 168
    assert ctypes.sizeof(AfmPfDiffEdmPostV2Args) == 144
    assert AfmPfDiffEdmPreV2Args.x_aug_out.offset == 128
    assert AfmPfDiffEdmPostV2Args.x_out.offset == 112

    lib = _build_cpu_core_so(tmp_path)
    lib.afm_pf_diff_edm_pre_v2.argtypes = [ctypes.POINTER(AfmPfDiffEdmPreV2Args), ctypes.c_void_p]
    lib.afm_pf_diff_edm_pre_v2.restype = ctypes.c_int32
    lib.afm_pf_diff_edm_post_v2.argtypes = [ctypes.POINTER(AfmPfDiffEdmPostV2Args), ctypes.c_void_p]
    lib.afm_pf_diff_edm_post_v2.restype = ctypes.c_int32

    ptr = ctypes.c_void_p(0x10000)
    pre = AfmPfDiffEdmPreV2Args()
    assert lib.afm_pf_diff_edm_pre_v2(ctypes.byref(pre), None) == AFM_PF_ERR_INVALID_ARG
    pre.struct_bytes = ctypes.sizeof(pre)
    pre.arch_id = 120
    pre.num_elems = 48
    pre.num_steps = 10
    pre.sigmas = ptr
    pre.x_in = ptr
    pre.x_aug_out = ptr
    assert lib.afm_pf_diff_edm_pre_v2(ctypes.byref(pre), None) == AFM_PF_ERR_UNSUPPORTED_ARCH
    pre.flags = AFM_EDM_PRE_CENTER
    assert lib.afm_pf_diff_edm_pre_v2(ctypes.byref(pre), None) == AFM_PF_ERR_INVALID_ARG  # missing B/N_atoms
    pre.B = 2
    pre.N_atoms = 8
    assert lib.afm_pf_diff_edm_pre_v2(ctypes.byref(pre), None) == AFM_PF_ERR_UNSUPPORTED_ARCH
    pre.flags = AFM_EDM_PRE_SCALE_C_IN
    assert lib.afm_pf_diff_edm_pre_v2(ctypes.byref(pre), None) == AFM_PF_ERR_INVALID_ARG  # missing x_noisy_in_out
    pre.x_noisy_in_out = ptr
    pre.noise_scale = -1.0
    assert lib.afm_pf_diff_edm_pre_v2(ctypes.byref(pre), None) == AFM_PF_ERR_INVALID_ARG

    post = AfmPfDiffEdmPostV2Args()
    post.struct_bytes = ctypes.sizeof(post)
    post.arch_id = 120
    post.num_elems = 48
    post.num_steps = 10
    post.sigmas = ptr
    post.x_aug = ptr
    post.x_denoised = ptr
    post.x_out = ptr
    assert lib.afm_pf_diff_edm_post_v2(ctypes.byref(post), None) == AFM_PF_ERR_UNSUPPORTED_ARCH
    post.advance_step_idx = 1
    assert lib.afm_pf_diff_edm_post_v2(ctypes.byref(post), None) == AFM_PF_ERR_INVALID_ARG
    post.step_idx_ptr = ptr
    post.flags = AFM_EDM_POST_KABSCH
    assert lib.afm_pf_diff_edm_post_v2(ctypes.byref(post), None) == AFM_PF_ERR_INVALID_ARG  # missing B/N/ws
    post.B = 2
    post.N_atoms = 8
    post.x_aligned_ws = ptr
    assert lib.afm_pf_diff_edm_post_v2(ctypes.byref(post), None) == AFM_PF_ERR_UNSUPPORTED_ARCH


def test_w13_edm_pre_post_and_wide_dispatch_cuda_stubs(tmp_path: Path) -> None:
    lib = _build_cuda_stub_core_so(tmp_path)
    lib.afm_pf_query_sizes.argtypes = [ctypes.POINTER(AfmPfConfig), ctypes.POINTER(AfmPfSizes)]
    lib.afm_pf_query_sizes.restype = ctypes.c_int32
    lib.afm_pf_pairformer_fwd.argtypes = [ctypes.POINTER(AfmPfPairformerFwdArgs), ctypes.c_void_p]
    lib.afm_pf_pairformer_fwd.restype = ctypes.c_int32
    lib.afm_pf_diff_edm_pre_v2.argtypes = [ctypes.POINTER(AfmPfDiffEdmPreV2Args), ctypes.c_void_p]
    lib.afm_pf_diff_edm_pre_v2.restype = ctypes.c_int32
    lib.afm_pf_diff_edm_post_v2.argtypes = [ctypes.POINTER(AfmPfDiffEdmPostV2Args), ctypes.c_void_p]
    lib.afm_pf_diff_edm_post_v2.restype = ctypes.c_int32
    lib.w13_reset.argtypes = []
    lib.w13_set_tmin_pt_ret.argtypes = [ctypes.c_int]
    lib.w13_get.argtypes = [ctypes.c_int]
    lib.w13_get.restype = ctypes.c_int

    ptr = ctypes.c_void_p(0x100000)

    # 1) Pure noise-only PRE_V2 reuses pf_diff_edm_step_update_launch(phase=0).
    lib.w13_reset()
    pre = AfmPfDiffEdmPreV2Args(
        struct_bytes=ctypes.sizeof(AfmPfDiffEdmPreV2Args),
        arch_id=120, num_elems=48, num_steps=4, sigmas=ptr, x_in=ptr, x_aug_out=ptr,
    )
    assert lib.afm_pf_diff_edm_pre_v2(ctypes.byref(pre), None) == AFM_PF_OK
    assert lib.w13_get(0) == 1 and lib.w13_get(1) == 1 and lib.w13_get(3) == 0

    # 2) SE(3)/c_in PRE_V2 dispatches pf_diff_edm_pre_v2_backend.
    lib.w13_reset()
    pre.B, pre.N_atoms = 2, 8
    pre.flags = AFM_EDM_PRE_CENTER | AFM_EDM_PRE_SCALE_C_IN
    pre.sigma_data = 16.0
    pre.x_noisy_in_out = ptr
    assert lib.afm_pf_diff_edm_pre_v2(ctypes.byref(pre), None) == AFM_PF_OK
    assert lib.w13_get(3) == 1

    # 3) POST_V2 with Kabsch + advance calls Kabsch -> POST_EULER -> step advance.
    lib.w13_reset()
    post = AfmPfDiffEdmPostV2Args(
        struct_bytes=ctypes.sizeof(AfmPfDiffEdmPostV2Args),
        arch_id=120, num_elems=48, num_steps=4, advance_step_idx=1,
        step_scale=1.5, B=2, N_atoms=8, flags=AFM_EDM_POST_KABSCH,
        step_idx_ptr=ptr, sigmas=ptr, x_aug=ptr, x_denoised=ptr, x_aligned_ws=ptr, x_out=ptr,
    )
    assert lib.afm_pf_diff_edm_post_v2(ctypes.byref(post), None) == AFM_PF_OK
    assert lib.w13_get(5) == 1 and lib.w13_get(2) == 1 and lib.w13_get(4) == 1

    # 4) OpenDDE-v2 wide L=233 (%8 != 0), C_z=512 stays off Seam 1 (W13.5 faster unfused TriMul),
    # while aligned wide C_z=384, L=232 (%8 == 0) still dispatches Seam 1 with Ls=232!
    cfg_odde = _make_pf_cfg(L=233, C_z=512, C_z_mid=512, H_tri=8, D_tri=64, arch_id=120)
    sz = AfmPfSizes()
    assert lib.afm_pf_query_sizes(ctypes.byref(cfg_odde), ctypes.byref(sz)) == AFM_PF_OK
    z_in_addr = 0x10000000
    z_out_addr = 0x20000000
    ws_buf_addr = 0x40000000
    cws_addr = 0x90000000
    slab_addr = 0x100000000
    pfa = AfmPfPairformerFwdArgs(
        struct_bytes=ctypes.sizeof(AfmPfPairformerFwdArgs),
        cfg=cfg_odde,
        z_in=ctypes.c_void_p(z_in_addr),
        z_out=ctypes.c_void_p(z_out_addr),
        slab=ctypes.c_void_p(slab_addr),
        slab_bytes=sz.slab_bytes,
        scratch=ctypes.c_void_p(ws_buf_addr),
        scratch_bytes=sz.fwd_scratch_bytes,
        cublas_ws=ctypes.c_void_p(cws_addr),
        cublas_ws_bytes=sz.cublas_ws_bytes,
    )
    lib.w13_reset()
    assert lib.afm_pf_pairformer_fwd(ctypes.byref(pfa), None) == AFM_PF_OK
    assert lib.w13_get(6) == 0

    cfg_w384 = _make_pf_cfg(L=232, C_z=384, C_z_mid=384, H_tri=6, D_tri=64, arch_id=120)
    sz_w384 = AfmPfSizes()
    assert lib.afm_pf_query_sizes(ctypes.byref(cfg_w384), ctypes.byref(sz_w384)) == AFM_PF_OK
    pfa_w384 = AfmPfPairformerFwdArgs(
        struct_bytes=ctypes.sizeof(AfmPfPairformerFwdArgs),
        cfg=cfg_w384,
        z_in=ctypes.c_void_p(z_in_addr),
        z_out=ctypes.c_void_p(z_out_addr),
        slab=ctypes.c_void_p(slab_addr),
        slab_bytes=sz_w384.slab_bytes,
        scratch=ctypes.c_void_p(ws_buf_addr),
        scratch_bytes=sz_w384.fwd_scratch_bytes,
        cublas_ws=ctypes.c_void_p(cws_addr),
        cublas_ws_bytes=sz_w384.cublas_ws_bytes,
    )
    lib.w13_reset()
    assert lib.afm_pf_pairformer_fwd(ctypes.byref(pfa_w384), None) == AFM_PF_OK
    assert lib.w13_get(6) == 1 and lib.w13_get(7) == 384 and lib.w13_get(8) == 232

    # 5) ESMFold2-Fast (L=180, C_z=256, SKIP_TRIATTN) dispatches Seam 1 + TM_in->PT with Ls=184!
    cfg_ef2 = _make_pf_cfg(
        L=180, C_z=256, C_z_mid=256, H_tri=0, D_tri=0,
        op_flags=AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_MASK_ALL_VALID,
        model_kind=AFM_PF_MODEL_ESMFOLD2, arch_id=120,
    )
    sz_ef2 = AfmPfSizes()
    assert lib.afm_pf_query_sizes(ctypes.byref(cfg_ef2), ctypes.byref(sz_ef2)) == AFM_PF_OK
    pfa_ef2 = AfmPfPairformerFwdArgs(
        struct_bytes=ctypes.sizeof(AfmPfPairformerFwdArgs),
        cfg=cfg_ef2,
        z_in=ctypes.c_void_p(z_in_addr),
        z_out=ctypes.c_void_p(z_out_addr),
        slab=ctypes.c_void_p(slab_addr),
        slab_bytes=sz_ef2.slab_bytes,
        scratch=ctypes.c_void_p(ws_buf_addr),
        scratch_bytes=sz_ef2.fwd_scratch_bytes,
        cublas_ws=ctypes.c_void_p(cws_addr),
        cublas_ws_bytes=sz_ef2.cublas_ws_bytes,
    )
    lib.w13_reset()
    lib.w13_set_tmin_pt_ret(AFM_PF_OK)
    assert lib.afm_pf_pairformer_fwd(ctypes.byref(pfa_ef2), None) == AFM_PF_OK
    assert lib.w13_get(6) == 1 and lib.w13_get(8) == 184 and lib.w13_get(9) == 1
    assert lib.w13_get(11) == 1 and lib.w13_get(12) == 1 and lib.w13_get(13) == 184
    assert lib.w13_get(14) == 0 and lib.w13_get(16) == 0

    # Fallback gracefully when TM_in->PT backend returns AFM_PF_ERR_UNSUPPORTED.
    lib.w13_reset()
    lib.w13_set_tmin_pt_ret(AFM_PF_ERR_UNSUPPORTED)
    assert lib.afm_pf_pairformer_fwd(ctypes.byref(pfa_ef2), None) == AFM_PF_OK
    assert lib.w13_get(12) == 1 and lib.w13_get(14) == 1 and lib.w13_get(16) == 1


def test_w13_h_tri_16_bwd_and_single_trans_factor_asym(tmp_path: Path) -> None:
    lib = _build_cpu_core_so(tmp_path)
    lib.afm_pf_query_sizes.argtypes = [ctypes.POINTER(AfmPfConfig), ctypes.POINTER(AfmPfSizes)]
    lib.afm_pf_query_sizes.restype = ctypes.c_int32

    # H_tri = 10, 12, 16 backward eligibility & exact 256B-aligned sizing.
    for h_tri, d_tri, cz in ((10, 32, 512), (12, 32, 384), (16, 32, 512), (16, 64, 512)):
        cfg = _make_pf_cfg(L=32, C_z=cz, C_z_mid=cz, H_tri=h_tri, D_tri=d_tri)
        sz = AfmPfSizes()
        assert lib.afm_pf_query_sizes(ctypes.byref(cfg), ctypes.byref(sz)) == AFM_PF_OK
        assert sz.bwd_tape_bytes > 0 and (sz.bwd_tape_bytes % 256) == 0
        assert sz.bwd_scratch_bytes > 0 and (sz.bwd_scratch_bytes % 256) == 0
        assert torch_ops._is_native_pf_bwd_supported(
            model_kind=AFM_PF_MODEL_AF3, op_flags=AFM_PF_OP_TRANS_SWIGLU,
            c_z=cz, h_tri=h_tri, d_tri=d_tri,
        )

    # H_tri = 17 rejected by both C-ABI and Python eligibility mirror.
    cfg_17 = _make_pf_cfg(L=32, C_z=512, C_z_mid=512, H_tri=17, D_tri=32)
    sz_17 = AfmPfSizes()
    assert lib.afm_pf_query_sizes(ctypes.byref(cfg_17), ctypes.byref(sz_17)) == AFM_PF_ERR_INVALID_ARG
    assert not torch_ops._is_native_pf_bwd_supported(
        model_kind=AFM_PF_MODEL_AF3, op_flags=AFM_PF_OP_TRANS_SWIGLU,
        c_z=512, h_tri=17, d_tri=32,
    )

    # Asymmetric single_trans expansion factor (OpenDDE-v2 structural_token_refiner:
    # pair_trans factor=2, C_s=512, single_trans C_trans_s=2048 -> factor=4).
    pf_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_MASK_ALL_VALID
    cfg_base = _make_pf_cfg(
        L=16, C_z=128, C_z_mid=128, C_s=512, H_tri=4, D_tri=32, H_s=8, D_s=64,
        trans_factor=2, op_flags=pf_flags, single_trans_factor=0,
    )
    cfg_asym = _make_pf_cfg(
        L=16, C_z=128, C_z_mid=128, C_s=512, H_tri=4, D_tri=32, H_s=8, D_s=64,
        trans_factor=2, op_flags=pf_flags, single_trans_factor=4,
    )
    sz_base, sz_asym = AfmPfSizes(), AfmPfSizes()
    assert lib.afm_pf_query_sizes(ctypes.byref(cfg_base), ctypes.byref(sz_base)) == AFM_PF_OK
    assert lib.afm_pf_query_sizes(ctypes.byref(cfg_asym), ctypes.byref(sz_asym)) == AFM_PF_OK
    # Delta in single_trans SwiGLU weights: (w_ab: 2*1024*512*2) + (w_out: 1024*512*2) = 3,145,728 B.
    expected_delta = _align256(2 * 1024 * 512 * 2) + _align256(1024 * 512 * 2)
    assert sz_asym.block_stride_bytes - sz_base.block_stride_bytes == expected_delta
    assert sz_asym.bwd_tape_bytes > 0 and sz_asym.bwd_scratch_bytes >= sz_base.bwd_scratch_bytes

    # Invalid single_trans_factor values rejected.
    for bad_stf in (1, 3, 5, 8):
        cfg_bad = _make_pf_cfg(
            L=16, C_z=128, C_z_mid=128, C_s=512, H_tri=4, D_tri=32, H_s=8, D_s=64,
            trans_factor=2, op_flags=pf_flags, single_trans_factor=bad_stf,
        )
        assert lib.afm_pf_query_sizes(ctypes.byref(cfg_bad), ctypes.byref(sz_base)) == AFM_PF_ERR_INVALID_ARG

    # Non-zero reserved[3] rejected when SINGLE_APB is off on non-diffusion models.
    cfg_no_single = _make_pf_cfg(L=16, C_z=128, C_z_mid=128, trans_factor=2, single_trans_factor=4)
    assert lib.afm_pf_query_sizes(ctypes.byref(cfg_no_single), ctypes.byref(sz_base)) == AFM_PF_ERR_INVALID_ARG


def test_w13_ops_edm_pre_post_parity_and_pack_infer(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(1301)
    sched = torch.tensor([3.0, 1.5, 0.5, 0.0], dtype=torch.float32)
    x = torch.randn(2, 10, 3, dtype=torch.float32) * 2.0
    x_den = torch.randn(2, 10, 3, dtype=torch.float32) * 2.0
    noise = torch.randn(2, 10, 3, dtype=torch.float32)

    assert "diff_edm_pre_v2" in torch_ops.__all__
    assert "diff_edm_post_v2" in torch_ops.__all__

    # Exact parity with diff_edm_step_update across gamma_policy in (0, 1) and noise / noise=None.
    for gp in (0, 1):
        for n_arg in (noise, None):
            ref = torch_ops.diff_edm_step_update(
                x, x_den, n_arg, sched, 0,
                gamma0=0.8, gamma_min=1.0, noise_scale=1.003, step_scale=1.5, gamma_policy=gp,
            )
            x_noisy_in, x_aug, t_hat = torch_ops.diff_edm_pre_v2(
                x, n_arg, sched, 0,
                gamma0=0.8, gamma_min=1.0, noise_scale=1.003, gamma_policy=gp,
            )
            assert torch.allclose(x_noisy_in, x_aug, atol=0.0)
            assert t_hat.shape == (1,) and t_hat.dtype == torch.float32
            out = torch_ops.diff_edm_post_v2(
                x_aug, x_den, sched, 0,
                gamma0=0.8, gamma_min=1.0, step_scale=1.5, gamma_policy=gp,
            )
            assert torch.allclose(out, ref, atol=1e-6), f"mismatch gp={gp}, noise={n_arg is not None}"

    # SE(3) centering + rotation + translation + sigma_data c_in scaling.
    q_rot, _ = torch.linalg.qr(torch.randn(2, 3, 3, dtype=torch.float64))
    dets = torch.linalg.det(q_rot)
    q_rot[dets < 0, :, 2] *= -1.0
    r_mat = q_rot.float()
    t_vec = torch.tensor([[1.0, -2.0, 3.0], [-0.5, 0.25, 4.0]], dtype=torch.float32)
    x_noisy_in, x_aug, t_hat = torch_ops.diff_edm_pre_v2(
        x, None, sched, 0, aug_rot=r_mat, aug_trans=t_vec, center=True, sigma_data=16.0,
    )
    expected_aug = torch.matmul(x - x.mean(dim=1, keepdim=True), r_mat.transpose(-1, -2)) + t_vec.unsqueeze(1)
    assert torch.allclose(x_aug, expected_aug, atol=1e-5)
    expected_cin = 1.0 / math.sqrt(float(t_hat.item()) ** 2 + 16.0 ** 2)
    assert torch.allclose(x_noisy_in, x_aug * expected_cin, atol=1e-6)

    # POST_V2 with do_kabsch=True aligns x_denoised to x_aug (proper rotation det=+1).
    x_den_rot = torch.matmul(x_aug, r_mat.transpose(-1, -2)) + 5.0
    out_kab = torch_ops.diff_edm_post_v2(x_aug, x_den_rot, sched, 0, do_kabsch=True)
    # After exact rigid alignment, x_den_rot matches x_aug -> Euler step leaves x_aug unchanged!
    assert float((out_kab - x_aug).abs().max().item()) < 1e-4

    # Meta / register_fake shapes & dtypes.
    xm = torch.empty((2, 10, 3), device="meta", dtype=torch.float32)
    sm = torch.empty((4,), device="meta", dtype=torch.float32)
    im = torch.empty((), device="meta", dtype=torch.int64)
    em = torch.empty((0,), device="meta", dtype=torch.float32)
    yn, ya, yt = torch.ops.ariax_formers.diff_edm_pre_v2(xm, em, sm, im, em, em, em)
    yp = torch.ops.ariax_formers.diff_edm_post_v2(ya, xm, sm, im, em)
    assert yn.shape == (2, 10, 3) and ya.shape == (2, 10, 3) and yt.shape == (1,) and yp.shape == (2, 10, 3)

    # Verify pack_pairformer_slab infers st_h=2048 when trans_factor=2 and single_trans.w_a is [2048, 512].
    seen: dict[str, int] = {}

    class _FakeExt:
        @staticmethod
        def afm_torch_has_cuda() -> int:
            return 1

        @staticmethod
        def afm_torch_query_sizes(*args, **kwargs):
            seen["q_pt_h"] = int(args[17])
            seen["q_st_h"] = int(args[18])
            return [256, 256, 256, 0, 33554432, 256]

        @staticmethod
        def afm_torch_pack_block_weights(*args, **kwargs):
            seen["p_pt_h"] = int(args[20])
            seen["p_st_h"] = int(args[21])

    monkeypatch.setattr(torch_ops, "load_torch_ext", lambda allow_build=True: _FakeExt())
    monkeypatch.setattr(torch_ops, "detect_cuda_arch_id", lambda dev: 120)
    monkeypatch.setattr(torch_ops, "_alloc_aligned_cuda_u8", lambda n, dev: torch.zeros(n, dtype=torch.uint8))
    monkeypatch.setattr(
        torch_ops,
        "_cast_pack_tensor",
        lambda t, dst_field, device, fp32_weights=False: t.detach().to(
            dtype=torch.float32
            if fp32_weights
            else (torch.bfloat16 if (dst_field.endswith("_w") or dst_field in torch_ops._BF16_EXACT_FIELDS) else torch.float32)
        ).contiguous(),
    )
    w_dict = {
        "b0.single_trans.w_a": torch.zeros(2048, 512, dtype=torch.bfloat16),
        "b0.single_trans.w_b": torch.zeros(2048, 512, dtype=torch.bfloat16),
        "b0.single_trans.w_out": torch.zeros(512, 2048, dtype=torch.bfloat16),
    }
    orig_dev = torch.device

    class _FakeDev:
        def __init__(self, d):
            self.type = "cuda"
            self.index = 0

    monkeypatch.setattr(torch_ops.torch, "device", _FakeDev)
    try:
        torch_ops.pack_pairformer_slab(
            w_dict, device="cuda:0", model_kind=AFM_PF_MODEL_AF3,
            op_flags=AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB,
            n_blocks=1, c_z=128, c_z_mid=128, c_s=512, c_m=0,
            h_tri=4, d_tri=32, h_s=8, d_s=64, h_m=0, d_m=0, trans_factor=2,
        )
    finally:
        monkeypatch.setattr(torch_ops.torch, "device", orig_dev)
    assert seen["q_pt_h"] == 256 and seen["q_st_h"] == 2048
    assert seen["p_pt_h"] == 256 and seen["p_st_h"] == 2048


def test_w13_source_invariants_and_bridge_compile(tmp_path: Path) -> None:
    bwd_src = (CORE_DIR / "kernels" / "common" / "pairformer_bwd_tu.cu").read_text(encoding="utf-8")
    assert "triattn_bwd_reduce_db_det_kernel<9>" in bwd_src
    assert "triattn_bwd_reduce_db_det_kernel<17>" in bwd_src
    assert "(p.H_tri >= 1u && p.H_tri <= 16u)" in bwd_src

    mf_hdr = (CORE_DIR / "kernels" / "sm120a" / "pairformer_megafuse_sm120a.cuh").read_text(encoding="utf-8")
    assert "Seam1WideSmemBytes" in mf_hdr
    assert "SeamTmInPtSmemBytes" in mf_hdr
    assert "const int c8 = idx - r * kCk;" in mf_hdr

    mf_tu = (CORE_DIR / "kernels" / "sm120a" / "pairformer_megafuse_sm120a_tu.cu").read_text(encoding="utf-8")
    assert "if (c_z != 128 && c_z != 256) return AFM_PF_ERR_INVALID_ARG;" in mf_tu

    bridge_src = (TORCH_EXT_DIR / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    assert "py_diff_edm_pre_v2" in bridge_src and "py_diff_edm_post_v2" in bridge_src
    assert bridge_src.count("noise_ptr ? static_cast<float>(noise_scale) : 0.0f") >= 2
    assert "set_cfg_single_trans_factor_if_asym" in bridge_src

    # Verify afm_torch_bridge.cpp compiles cleanly with stub CUDA headers (-Werror).
    cxx = shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None
    stub_inc = tmp_path / "cuda_stub"
    (stub_inc / "ATen" / "cuda").mkdir(parents=True)
    (stub_inc / "c10" / "cuda").mkdir(parents=True)
    (stub_inc / "cuda_runtime.h").write_text(
        "struct cudaDeviceProp { int major; int minor; };\nusing cudaStream_t = void*;\n",
        encoding="utf-8",
    )
    (stub_inc / "ATen" / "cuda" / "CUDAContext.h").write_text(
        "#include <cuda_runtime.h>\n#include <c10/core/Device.h>\n"
        "namespace at::cuda {\n"
        "inline cudaDeviceProp* getDeviceProperties(c10::DeviceIndex) { static cudaDeviceProp p{12, 0}; return &p; }\n"
        "inline cudaDeviceProp* getCurrentDeviceProperties() { static cudaDeviceProp p{12, 0}; return &p; }\n}\n",
        encoding="utf-8",
    )
    (stub_inc / "c10" / "cuda" / "CUDAGuard.h").write_text(
        "#include <c10/core/Device.h>\nnamespace c10::cuda { struct CUDAGuard { explicit CUDAGuard(c10::DeviceIndex) {} }; }\n",
        encoding="utf-8",
    )
    (stub_inc / "c10" / "cuda" / "CUDAStream.h").write_text(
        "#include <c10/core/Device.h>\nnamespace c10::cuda {\n"
        "struct CUDAStream { void* stream() const { return nullptr; } };\n"
        "inline CUDAStream getCurrentCUDAStream(c10::DeviceIndex = -1) { return {}; }\n}\n",
        encoding="utf-8",
    )
    cxx11 = int(getattr(getattr(torch, "_C", None), "_GLIBCXX_USE_CXX11_ABI", 1))
    base_cmd = [
        cxx, "-std=c++20", "-O0", "-fPIC", "-Wall", "-Wextra", "-Werror",
        f"-D_GLIBCXX_USE_CXX11_ABI={cxx11}",
        "-DTORCH_EXTENSION_NAME=afm_w13_syntax_test",
        f"-I{TORCH_EXT_DIR}", f"-I{CORE_DIR}",
    ]
    for inc in cpp_extension.include_paths(device_type="cpu"):
        base_cmd.extend(["-isystem", str(inc)])
    py_inc = sysconfig.get_path("include")
    if py_inc:
        base_cmd.extend(["-isystem", str(py_inc)])
    for extra in ([], ["-DAFM_TORCH_HAS_CUDA=1", f"-I{stub_inc}"]):
        proc = subprocess.run(
            [*base_cmd, *extra, "-fsyntax-only", str(TORCH_EXT_DIR / "afm_torch_bridge.cpp")],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"afm_torch_bridge.cpp compile failed ({extra}):\n{proc.stderr}"
