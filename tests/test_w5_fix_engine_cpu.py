# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU regression tests for Wave 5 pre-GPU engine/ABI/JAX fixes (W5-FIX-ENGINE).

Covers:
  - P0-02: SingleAPB forward/backward passes nullptr for saved O/LSE until ungated O is emitted.
  - P0-03: Diffusion C768 removes redundant second pf_gated_residual_launch.
  - P1-01: Seam 1 and wide PairTransition honor Seam 2.5 mask & bwd-saving exclusions.
  - P1-02: COMP_HBM_STORAGE TriMul is ineligible for backward (forward/backward consistency).
  - P1-05 & P1-16: Unsupported generic op flags return AFM_PF_ERR_UNSUPPORTED (7);
    DIFF_WINDOWED_COND rejected when unsupported; standalone BoltzGen APIs unaffected.
  - P1-08: Seam 1 requires (L & 7) == 0 and 3*m + max(3*z, 2*z + 2*m) scratch.
  - P1-10: JAX propagates vram_budget_bytes across config/query/pack/FFI and mirrors
    native wide MXFP8 + graded tape + Diffusion E4M3 sizing verbatim.
  - P1-14: Diffusion D48 caches real sm_count per device safely outside capture.
  - P1-15: Single shared diff_can_use_e4m3_precomp_bias predicate prevents wasted
    E4M3 bias allocation/precomputation under COMP_HBM_STORAGE + SINGLE_GO_BIAS.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from ariax_formers.jax import pairformer_ops as pf_ops

try:
    import jax
    import jax.numpy as jnp

    HAS_JAX = True
except ImportError:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    HAS_JAX = False

REPO_ROOT = Path(__file__).resolve().parent.parent
CSRC_DIR = REPO_ROOT / "csrc"
ABI_DIR = CSRC_DIR / "core" / "abi"
CORE_DIR = CSRC_DIR / "core"
ENGINE_DIR = CORE_DIR / "engine"
FFI_DIR = CSRC_DIR / "jax_ffi"


def _write_cuda_stubs(stub_dir: Path) -> None:
    (stub_dir / "cuda_runtime.h").write_text(
        """
#pragma once
#include <stddef.h>
#include <stdint.h>
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef int cudaError_t;
typedef int cudaMemcpyKind;
typedef int cudaDeviceAttr;
enum {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaEventDisableTiming = 2,
  cudaStreamNonBlocking = 1,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToDevice = 3,
  cudaStreamCaptureStatusNone = 0,
  cudaStreamCaptureStatusActive = 1,
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76
};
typedef int cudaStreamCaptureStatus;
extern "C" cudaError_t cudaGetDevice(int*);
extern "C" cudaError_t cudaSetDevice(int);
extern "C" cudaError_t cudaDeviceGetAttribute(int*, int, int);
extern "C" cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*);
extern "C" cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t);
extern "C" cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t);
extern "C" cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t);
extern "C" cudaError_t cudaMemset2DAsync(void*, size_t, int, size_t, size_t, cudaStream_t);
extern "C" cudaError_t cudaMalloc(void**, size_t);
extern "C" cudaError_t cudaFree(void*);
extern "C" cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int);
extern "C" cudaError_t cudaEventDestroy(cudaEvent_t);
extern "C" cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t);
extern "C" cudaError_t cudaEventSynchronize(cudaEvent_t);
extern "C" cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);
extern "C" cudaError_t cudaStreamDestroy(cudaStream_t);
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int);
extern "C" cudaError_t cudaGetLastError(void);
extern "C" const char* cudaGetErrorString(cudaError_t);
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_bf16.h").write_text(
        "#pragma once\ntypedef struct { unsigned short x; } __nv_bfloat16;\n",
        encoding="utf-8",
    )
    (stub_dir / "cuda_fp16.h").write_text(
        "#pragma once\ntypedef struct { unsigned short x; } __half;\n",
        encoding="utf-8",
    )
    (stub_dir / "cublas_v2.h").write_text(
        """
#pragma once
#include <stddef.h>
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
enum {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUDA_R_16BF = 14,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};
extern "C" cublasStatus_t cublasCreate(cublasHandle_t*);
extern "C" cublasStatus_t cublasSetStream(cublasHandle_t, void*);
extern "C" cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t);
extern "C" cublasStatus_t cublasGemmEx(
    cublasHandle_t, int, int, int, int, int, const void*,
    const void*, int, int, const void*, int, int, const void*,
    void*, int, int, int, int);
""",
        encoding="utf-8",
    )


def _compilers() -> list[str]:
    found: list[str] = []
    for name in ("clang++", "g++-16"):
        path = shutil.which(name)
        if path:
            found.append(path)
    if not found:
        fallback = shutil.which("c++")
        assert fallback is not None, "No C++20 compiler found on PATH"
        found.append(fallback)
    return found


def _build_host_pf_so(tmp_path: Path) -> Path:
    cc = _compilers()[0]
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    out_so = tmp_path / f"libariax_formers_core_w5fix{suffix}"
    cmd = [
        cc,
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-O2",
        "-shared",
        "-fPIC",
        "-DTC2_HAS_CUDA=0",
        f"-I{ABI_DIR}",
        f"-I{CORE_DIR}",
        str(CORE_DIR / "core" / "afm_pairformer_api.cpp"),
        str(ENGINE_DIR / "pairformer_engine.cpp"),
        "-o",
        str(out_so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Host core build failed:\n{res.stderr}"
    return out_so


def test_w5_fix_engine_5arch_2compiler_clean_compile(tmp_path: Path):
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    _write_cuda_stubs(stub_dir)

    compilers = _compilers()
    assert len(compilers) >= 1
    for cc in compilers:
        tag = Path(cc).name
        for arch in (80, 86, 89, 90, 120):
            out_eng = tmp_path / f"pf_engine_{tag}_{arch}.o"
            cmd_eng = [
                cc,
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DTC2_HAS_CUDA=1",
                f"-DTC2_ARCH_ID={arch}",
                f"-I{ABI_DIR}",
                f"-I{CORE_DIR}",
                f"-I{stub_dir}",
                "-c",
                str(ENGINE_DIR / "pairformer_engine.cpp"),
                "-o",
                str(out_eng),
            ]
            res = subprocess.run(cmd_eng, capture_output=True, text=True, check=False)
            assert res.returncode == 0, f"{tag} sm_{arch} engine compile failed:\n{res.stderr}"

            out_ffi = tmp_path / f"pf_ffi_{tag}_{arch}.o"
            cmd_ffi = [
                cc,
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DTC2_HAS_CUDA=0",
                "-DTC2_NO_XLA_FFI",
                f"-DTC2_ARCH_ID={arch}",
                f"-I{ABI_DIR}",
                "-c",
                str(FFI_DIR / "pairformer_ffi.cpp"),
                "-o",
                str(out_ffi),
            ]
            res_ffi = subprocess.run(cmd_ffi, capture_output=True, text=True, check=False)
            assert res_ffi.returncode == 0, f"{tag} sm_{arch} ffi compile failed:\n{res_ffi.stderr}"


def test_w5_fix_engine_all_runtime_guards(tmp_path: Path):
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    _write_cuda_stubs(stub_dir)

    harness = tmp_path / "w5_fix_harness.cpp"
    harness.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <cstring>

#include "abi/afm_pairformer_v2_api.h"
#include "abi/tc2_arch_ops.h"
#include "engine/pairformer_engine.hpp"
#include "kernels/common/atom_window_attn.cuh"
#include "kernels/common/boltzgen_ops.cuh"
#include "kernels/common/diffusion_200step.cuh"
#include "kernels/common/extra_msa_populated.cuh"
#include "kernels/common/msa_opm_mxfp8.hpp"
#include "kernels/common/msa_pwa.cuh"
#include "kernels/common/pair_swiglu.cuh"
#include "kernels/common/pairformer_bwd.cuh"
#include "kernels/common/single_apb.cuh"
#include "kernels/common/trimul_c256.cuh"
#include "kernels/sm120a/pairformer_megafuse_sm120a.cuh"
#include "kernels/sm120a/pairformer_mxfp8_sm120a.cuh"

static int g_dev = 0;
static int g_capturing = 0;
static int g_sm_attr_queries = 0;
static int g_sm_per_dev[4] = {80, 96, 128, 114};

static int g_seam1 = 0;
static int g_pair_trans_wide = 0;
static int g_tm_fwd = 0;
static int g_pt_fwd = 0;
static int g_apb_fwd = 0;
static int g_apb_fwd_saw_nonnull_o = 0;
static int g_apb_fwd_saw_nonnull_lse = 0;
static int g_apb_fwd_last_precomp = -1;
static int g_apb_bwd = 0;
static int g_apb_bwd_saw_nonnull_o = 0;
static int g_apb_bwd_saw_nonnull_lse = 0;
static int g_diff_precomp_e4m3 = 0;
static int g_diff_ms_v2 = 0;
static uint32_t g_diff_ms_v2_last_sm = 999u;
static int g_diff_adaln_swiglu = 0;
static uint8_t g_diff_adaln_last_fuse_mode = 99u;
static int g_gated_residual = 0;
static int g_diff_cond_win = 0;
static int g_mxfp8_diff_ffw = 0;

static void reset_counters() {
  g_seam1 = g_pair_trans_wide = g_tm_fwd = g_pt_fwd = 0;
  g_apb_fwd = g_apb_fwd_saw_nonnull_o = g_apb_fwd_saw_nonnull_lse = 0;
  g_apb_fwd_last_precomp = -1;
  g_apb_bwd = g_apb_bwd_saw_nonnull_o = g_apb_bwd_saw_nonnull_lse = 0;
  g_diff_precomp_e4m3 = g_diff_ms_v2 = 0;
  g_diff_ms_v2_last_sm = 999u;
  g_diff_adaln_swiglu = 0;
  g_diff_adaln_last_fuse_mode = 99u;
  g_gated_residual = g_diff_cond_win = g_mxfp8_diff_ffw = 0;
}

extern "C" {
cudaError_t cudaGetDevice(int* d) { *d = g_dev; return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* v, int attr, int dev) {
  if (attr == cudaDevAttrComputeCapabilityMajor) { *v = 12; return cudaSuccess; }
  if (attr == cudaDevAttrMultiProcessorCount) {
    assert(g_capturing == 0);  // Must NEVER query driver attributes during stream capture!
    ++g_sm_attr_queries;
    *v = (dev >= 0 && dev < 4) ? g_sm_per_dev[dev] : 0;
    return cudaSuccess;
  }
  *v = 0;
  return cudaSuccess;
}
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
  *s = g_capturing ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = reinterpret_cast<cublasHandle_t>(0x1); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetStream(cublasHandle_t, void*) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasGemmEx(
    cublasHandle_t, int, int, int, int, int, const void*,
    const void*, int, int, const void*, int, int, const void*,
    void*, int, int, int, int) { return CUBLAS_STATUS_SUCCESS; }
Tc2Status tc2_trunk_get_arch_ops(uint32_t, const Tc2ArchOps** out) {
  static Tc2ArchOps ops{};
  *out = &ops;
  return TC2_OK;
}
}

namespace tc2::trunk {
int32_t launch_mxfp8_fused_opm(int32_t, const MxFp8FusedOpmParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
}

namespace ariax_formers::pf {
int32_t pf_write_slab_header_async(void*, const void*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_pack_launch(uint32_t, uint32_t, uint8_t, uint8_t, const AfmPfTriMulRaw&, uint8_t*, const PfTriMulOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_pack_launch(uint32_t, uint32_t, uint32_t, uint8_t, const AfmPfTriAttnRaw&, uint8_t*, const PfTriAttnOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_pack_v1_pair_c128_launch(uint32_t, uint8_t, const AfmPfTriMulRaw&, const AfmPfTriMulRaw&, const AfmPfTriAttnRaw&, const AfmPfTriAttnRaw&, uint8_t*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_launch(const PfTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_tm_fwd;
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_save_tcll_launch(const PfTriMulParams&, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_tm_fwd;
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_ctr_only_launch(const PfTriMulParams& p, const void*, void*, uint32_t* out_np, const uint8_t*, const uint8_t*, void*, uint64_t scratch_bytes, void*, uint64_t, int, cudaStream_t) noexcept {
  // Enforce exact trimul_c256_tu.cu:2327 requirement!
  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint64_t z_b = (L2 * p.C_z * 2ULL + 255ULL) & ~255ULL;
  const uint64_t m_b = (L2 * p.C_mid * 2ULL + 255ULL) & ~255ULL;
  if (scratch_bytes < 2ULL * z_b + 2ULL * m_b) return AFM_PF_ERR_OOM;
  if (out_np) *out_np = p.L;
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_from_ab_launch(const PfTriMulParams& p, const void*, const void*, const void*, uint32_t np, void*, void*, uint64_t scratch_bytes, void*, uint64_t, int, cudaStream_t) noexcept {
  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint64_t np2 = static_cast<uint64_t>(np) * np;
  const uint64_t z_b = (L2 * p.C_z * 2ULL + 255ULL) & ~255ULL;
  const uint64_t m_b = (np2 * p.C_mid * 2ULL + 255ULL) & ~255ULL;
  if (scratch_bytes < 2ULL * z_b + m_b) return AFM_PF_ERR_OOM;
  if (m_b < z_b && scratch_bytes < 3ULL * z_b) return AFM_PF_ERR_OOM;
  return AFM_PF_OK;
}
int32_t pf_triattn_fwd_launch(const PfTriAttnParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trans_fwd_launch(const PfTransParams&, const void*, const void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_pt_fwd;
  return AFM_PF_OK;
}
int32_t pf_trans_bwd_launch(const PfTransParams&, const void*, const float*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_single_apb_fwd_launch(const PfSingleApbParams& p, const void*, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, float*, void*, void*, void* save_o_out, float* save_lse_out, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_apb_fwd;
  g_apb_fwd_last_precomp = static_cast<int>(p.use_precomputed_bias);
  if (save_o_out != nullptr) ++g_apb_fwd_saw_nonnull_o;
  if (save_lse_out != nullptr) ++g_apb_fwd_saw_nonnull_lse;
  return AFM_PF_OK;
}
int32_t pf_opm_fwd_launch(const PfOpmParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_msa_pwa_fwd_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_msa_pwa_fused_v2_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_launch(const PfTriMulParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_with_saved_tcll_launch(const PfTriMulParams&, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trans_swiglu_bwd_launch(const PfTransParams&, const void*, const void*, const float*, const void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_bwd_zero_atomic_launch(const PfTriAttnParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_single_apb_bwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, const void*, void*, void*, void*, void*, const uint8_t*, const uint8_t*, const void* saved_o_in, const void*, const float* saved_lse_in, uint8_t, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_apb_bwd;
  if (saved_o_in != nullptr) ++g_apb_bwd_saw_nonnull_o;
  if (saved_lse_in != nullptr) ++g_apb_bwd_saw_nonnull_lse;
  return AFM_PF_OK;
}
int32_t pf_norm_rows_launch(const void*, void*, float*, uint64_t, uint32_t, uint8_t, uint8_t, uint8_t, const float*, const float*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_adaln_launch(const void*, const void*, void*, void*, const float*, const void*, const float*, const void*, uint64_t, uint32_t, float, void*, void*, cublasHandle_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_gated_residual_launch(const void*, const void*, const float*, const void*, const float*, void*, uint64_t, uint32_t, cudaStream_t) noexcept {
  ++g_gated_residual;
  return AFM_PF_OK;
}
int32_t pf_diff_precompute_all_biases_e4m3_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, uint8_t*, float*, void*, cudaStream_t) noexcept {
  ++g_diff_precomp_e4m3;
  return AFM_PF_OK;
}
int32_t pf_diff_transpose_llh_to_hll_launch(const void*, void*, uint64_t, uint64_t, uint64_t, uint32_t, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_diff_bf16_bias_to_e4m3_launch(const void*, uint8_t*, float*, uint32_t, uint64_t, cudaStream_t) noexcept {
  ++g_diff_precomp_e4m3;
  return AFM_PF_OK;
}
int32_t pf_diff_multisample_apb_attn_launch(const PfDiffAttnParams&, const void*, const void*, const void*, const void*, const void*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_multisample_apb_attn_v2_launch(const PfDiffAttnV2Params& p, const void*, const void*, const void*, const void*, const float*, const void*, const float*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept {
  ++g_diff_ms_v2;
  g_diff_ms_v2_last_sm = p.sm_count;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_window_launch(const PfDiffCondWindowParams&, const void*, const float*, const float*, const void*, const void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_diff_cond_win;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_direct_launch(uint64_t, uint32_t, float, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_diff_cond_win;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_direct_2site_launch(uint64_t, uint32_t, float, float, const void*, const float*, const void*, const void*, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_norm_modulate_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_norm_modulate_v2_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, uint64_t, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_diff_outproj_gated_res_launch(uint64_t, uint32_t, uint32_t, uint8_t fuse_res, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  if (!fuse_res) ++g_gated_residual;
  return AFM_PF_OK;
}
int32_t pf_diff_outproj_gated_res_v2_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_swiglu_fused_launch(const PfDiffAdalnSwigluParams& p, const void*, const void*, const float*, const void*, const void*, const void*, const void*, const float*, void*, void*, cudaStream_t) noexcept {
  ++g_diff_adaln_swiglu;
  g_diff_adaln_last_fuse_mode = p.fuse_res_mode;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_swiglu_cublas_launch(const PfDiffAdalnSwigluParams& p, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_diff_adaln_swiglu;
  g_diff_adaln_last_fuse_mode = p.fuse_res_mode;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_swiglu_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_atom_window_attn_fwd_v2_launch(const PfAtomWindowAttnParams&, uint8_t, uint8_t, const void*, const void*, const void*, const int32_t*, const int32_t*, const uint8_t*, void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_mini_trimul_fwd_launch(const PfBoltzGenMiniTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_miniformer_stack_fwd_launch(const PfBoltzGenMiniformerLayerParams*, uint32_t, const void*, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_cond_trans_fwd_launch(const PfBoltzGenCondTransParams&, const void*, const void*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
void pf_diff_set_cublaslt_tile(int) noexcept { }
int32_t pf_diff_gemm_nt_bf16_lt(cublasHandle_t, int, cudaStream_t, void*, uint64_t, int, int, int, const void*, int, const void*, int, void*, int, float, float) noexcept { return AFM_PF_OK; }
int32_t pf_kabsch_align_fwd_launch(const float*, const float*, const float*, float*, uint32_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_edm_step_update_launch(const PfDiffEdmStepParams&, const float*, const float*, float*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_step_idx_advance_launch(uint32_t*, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_add_q_bias_inplace_launch(void*, const float*, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_unpack_llbh_to_bhll_launch(const void*, void*, uint32_t, uint32_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_fold_extra_and_mask_bf16_launch(void*, uint32_t, uint32_t, uint32_t, const void*, uint8_t, const uint8_t*, const uint8_t*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_precompute_all_biases_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_asym_launch(uint64_t, uint32_t, uint32_t, float, uint8_t, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_2site_asym_launch(uint64_t, uint32_t, uint32_t, float, float, uint8_t, const void*, const float*, const void*, const void*, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_norm_modulate_v3_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, uint8_t, float, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_double_gate_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, const float*, const float*, uint8_t, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_qk_norm_packed_qkvg_launch(const PfBoltzGenQkNormParams&, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
namespace megafuse {
int32_t launch_seam1_tm_out_k3_to_tm_in_k1(int32_t, const Seam1LaunchParams& p, int32_t, void*) noexcept {
  assert((p.Ls & 7u) == 0u);  // Must never reach Seam 1 with non-mod-8 Ls!
  ++g_seam1;
  return AFM_PF_OK;
}
int32_t launch_seam25_swiglu_dual_emit(int32_t, const Seam25LaunchParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_pair_trans_wide_sm120a(int32_t, const PairTransWideParams&, int32_t, void*) noexcept {
  ++g_pair_trans_wide;
  return AFM_PF_OK;
}
}
namespace mxfp8 {
int32_t launch_pack_bf16_to_mxfp8_hbm(int32_t, const void*, uint8_t*, uint8_t*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_pair_swiglu(int32_t, int32_t, const MxFp8PairSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_diff_ffw_swiglu(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, int32_t, void*) noexcept {
  ++g_mxfp8_diff_ffw;
  return AFM_PF_OK;
}
int32_t launch_mxfp8_diff_ffw_swiglu_ws(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, uint64_t, void*, uint64_t, int32_t, void*) noexcept {
  ++g_mxfp8_diff_ffw;
  return AFM_PF_OK;
}
int32_t launch_mxfp8_trimul_k1_producer(int32_t, int32_t, int32_t, const MxFp8TriMulK1Params&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_trimul_contraction(int32_t, int32_t, const MxFp8TriMulCtrParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
}
}  // namespace ariax_formers::pf

static void* fp(uintptr_t p) { return reinterpret_cast<void*>(p << 32); }

static AfmPfConfig mk_pf(uint32_t arch, uint32_t kind) {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(c);
  c.arch_id = arch;
  c.model_kind = kind;
  c.num_blocks = 1;
  c.L = 64;
  c.B_samples = 1;
  c.C_z = 256;
  c.C_z_mid = 256;
  c.trans_factor = 4;
  c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  c.norm_single = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  c.norm_msa = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  return c;
}

int main() {
  // 1) P0-02: SingleAPB forward & backward MUST pass nullptr saved O/LSE even under T1_OLSE budget.
  {
    reset_counters();
    AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_AF3);
    c.C_z = 128; c.C_z_mid = 128; c.C_s = 384; c.H_tri = 4; c.D_tri = 32; c.H_s = 16; c.D_s = 24;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL;
    afm_pf_set_vram_budget_bytes(&c, 2ULL << 30);
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    assert((sz.reserved[0] & 1ULL) != 0ULL);  // T1_OLSE planned.

    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c;
    fa.s_in = fp(1); fa.s_out = fp(2); fa.z_in = fp(3); fa.z_out = fp(4);
    fa.seq_mask_u8 = static_cast<const uint8_t*>(fp(9));
    fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
    fa.scratch = fp(0x100); fa.scratch_bytes = sz.fwd_scratch_bytes;
    fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    fa.tape_out = fp(0x500); fa.tape_bytes = sz.bwd_tape_bytes; fa.save_for_bwd = 1;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_apb_fwd == 1 && g_apb_fwd_saw_nonnull_o == 0 && g_apb_fwd_saw_nonnull_lse == 0);

    AfmPfPairformerBwdArgs ba{};
    ba.struct_bytes = sizeof(ba); ba.cfg = c;
    ba.ds_out = fp(5); ba.dz_out = fp(6); ba.ds_in = fp(7); ba.dz_in = fp(8);
    ba.seq_mask_u8 = static_cast<const uint8_t*>(fp(9));
    ba.slab = fp(0x10); ba.slab_bytes = sz.slab_bytes;
    ba.tape_in = fp(0x500); ba.tape_bytes = sz.bwd_tape_bytes;
    ba.scratch = fp(0x100); ba.scratch_bytes = sz.bwd_scratch_bytes;
    ba.cublas_ws = fp(0x400); ba.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_bwd(&ba, nullptr) == AFM_PF_OK);
    assert(g_apb_bwd == 1 && g_apb_bwd_saw_nonnull_o == 0 && g_apb_bwd_saw_nonnull_lse == 0);
  }

  // 2) P0-03: Diffusion C768 unfused (sm_90a L=512, 2 blocks) MUST NOT double-apply pf_gated_residual_launch.
  {
    reset_counters();
    AfmPfConfig c = mk_pf(90, AFM_PF_MODEL_DIFFUSION);
    c.num_blocks = 2; c.L = 512; c.B_samples = 1;
    c.C_z = 128; c.C_z_mid = 0; c.C_s = 768; c.H_s = 16; c.D_s = 48; c.trans_factor = 2;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN |
                 AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da); da.cfg = c;
    da.a_in = fp(1); da.s_cond = fp(2); da.pair_bias_in = fp(3); da.a_out = fp(4);
    da.slab = fp(0x10); da.slab_bytes = sz.slab_bytes;
    da.scratch = fp(0x100); da.scratch_bytes = sz.fwd_scratch_bytes;
    da.cublas_ws = fp(0x400); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_diff_adaln_swiglu == 2);
    assert(g_diff_adaln_last_fuse_mode == 2u);  // Unfused on sm_90a L=512.
    // Only the 2 attention blocks invoke pf_gated_residual_launch (ZERO redundant FFW residual calls!).
    assert(g_diff_ms_v2 == 2 && g_gated_residual == 2);
  }

  // 3) P1-01: Seam 1 & wide PairTransition honor MASK_PRESERVE_INVALID_RESIDUAL & save_for_bwd exclusions.
  {
    reset_counters();
    AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_ESMFOLD2);
    c.L = 64; c.C_z = 256; c.C_z_mid = 128;  // m_b = 0.5*z_b so Seam 1 scratch easily fits!
    c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c; fa.z_in = fp(1); fa.z_out = fp(2);
    fa.seq_mask_u8 = static_cast<const uint8_t*>(fp(9));
    fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
    fa.scratch = fp(0x100); fa.scratch_bytes = sz.fwd_scratch_bytes;
    fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_seam1 == 0 && g_pair_trans_wide == 0 && g_tm_fwd == 2 && g_pt_fwd == 1);

    // T0 backward with active mask also bypasses Seam 1 and wide PairTransition.
    reset_counters();
    c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    fa.cfg = c; fa.save_for_bwd = 1; fa.tape_out = fp(0x500); fa.tape_bytes = sz.bwd_tape_bytes;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_seam1 == 0 && g_pair_trans_wide == 0 && g_tm_fwd == 2 && g_pt_fwd == 1);

    // Without mask and without save_for_bwd: C_z=256 engages Seam 1 and routes PT to fast BM=32 pf_trans_fwd_launch
    // (while C_z >= 320 engages launch_pair_trans_wide_sm120a).
    reset_counters();
    fa.seq_mask_u8 = nullptr; fa.save_for_bwd = 0; fa.tape_out = nullptr; fa.tape_bytes = 0;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_seam1 == 1 && g_pair_trans_wide == 0 && g_pt_fwd == 1);
  }

  // 4) P1-02: COMP_HBM_STORAGE with TriMul rejects backward.
  {
    AfmPfConfig c = mk_pf(90, AFM_PF_MODEL_AF3);
    c.C_z = 64; c.C_z_mid = 64;
    c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_COMP_HBM_STORAGE;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    assert(sz.bwd_tape_bytes == 0ULL && sz.bwd_scratch_bytes == 0ULL);

    AfmPfPairformerBwdArgs ba{};
    ba.struct_bytes = sizeof(ba); ba.cfg = c;
    ba.dz_out = fp(5); ba.dz_in = fp(6);
    ba.slab = fp(0x10); ba.slab_bytes = sz.slab_bytes;
    ba.tape_in = fp(0x500); ba.tape_bytes = 4096;
    ba.scratch = fp(0x100); ba.scratch_bytes = 4096;
    ba.cublas_ws = fp(0x400); ba.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_bwd(&ba, nullptr) == AFM_PF_ERR_INVALID_ARG);

    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c; fa.z_in = fp(1); fa.z_out = fp(2);
    fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
    fa.scratch = fp(0x100); fa.scratch_bytes = sz.fwd_scratch_bytes;
    fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    fa.tape_out = fp(0x500); fa.tape_bytes = 4096; fa.save_for_bwd = 1;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_ERR_INVALID_ARG);

    // Without TriMul, COMP_HBM_STORAGE remains backward-eligible.
    c.C_z_mid = 0; c.op_flags |= AFM_PF_OP_SKIP_TRIMUL;
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    assert(sz.bwd_tape_bytes > 0ULL);
  }

  // 5) P1-05 & P1-16: Unsupported generic op flags return AFM_PF_ERR_UNSUPPORTED (7).
  {
    assert(AFM_PF_ERR_UNSUPPORTED == 7);
    AfmPfSizes sz{};
    for (uint64_t bad : {AFM_PF_OP_SINGLE_TRANS_FP32,
                         AFM_PF_OP_BOLTZGEN_DOUBLE_GATE,
                         AFM_PF_OP_BOLTZGEN_MINIFORMER}) {
      AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_ESMFOLD2);
      c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU | bad;
      assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_UNSUPPORTED);
    }
    // DIFF_WINDOWED_COND on non-diffusion -> INVALID_ARG.
    {
      AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_ESMFOLD2);
      c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_DIFF_WINDOWED_COND;
      assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_INVALID_ARG);
    }
    // DIFF_WINDOWED_COND on BF16 diffusion C_s=384 -> UNSUPPORTED.
    {
      AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_DIFFUSION);
      c.C_z = 128; c.C_z_mid = 0; c.C_s = 384; c.H_s = 16; c.D_s = 24;
      c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN |
                   AFM_PF_OP_DIFF_WINDOWED_COND;
      assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_UNSUPPORTED);
    }
    // DIFF_WINDOWED_COND on C_s=768 without SwiGLU -> UNSUPPORTED.
    {
      AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_DIFFUSION);
      c.C_z = 128; c.C_z_mid = 0; c.C_s = 768; c.H_s = 16; c.D_s = 48; c.trans_factor = 2;
      c.op_flags = AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN | AFM_PF_OP_DIFF_WINDOWED_COND;
      assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_UNSUPPORTED);
    }
    // DIFF_WINDOWED_COND on C_s=768 AdaLN+SwiGLU -> OK & hits windowed branch.
    {
      reset_counters();
      AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_DIFFUSION);
      c.C_z = 128; c.C_z_mid = 0; c.C_s = 768; c.H_s = 16; c.D_s = 48; c.trans_factor = 2;
      c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN |
                   AFM_PF_OP_DIFF_WINDOWED_COND;
      assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
      AfmPfDiffFwdArgs da{};
      da.struct_bytes = sizeof(da); da.cfg = c;
      da.a_in = fp(1); da.s_cond = fp(2); da.z_in = fp(3); da.a_out = fp(4);
      da.slab = fp(0x10); da.slab_bytes = sz.slab_bytes;
      da.scratch = fp(0x100); da.scratch_bytes = sz.fwd_scratch_bytes;
      da.cublas_ws = fp(0x400); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
      assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
      assert(g_diff_cond_win == 1 && g_diff_adaln_swiglu == 1);
    }
    // DIFF_WINDOWED_COND on sm_120a FAST_MXFP8 C_s=384 AdaLN+SwiGLU -> OK.
    {
      reset_counters();
      AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_DIFFUSION);
      c.C_z = 128; c.C_z_mid = 0; c.C_s = 384; c.H_s = 16; c.D_s = 24; c.trans_factor = 2;
      c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN |
                   AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_DIFF_WINDOWED_COND;
      assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
      AfmPfDiffFwdArgs da{};
      da.struct_bytes = sizeof(da); da.cfg = c;
      da.a_in = fp(1); da.s_cond = fp(2); da.z_in = fp(3); da.a_out = fp(4);
      da.slab = fp(0x10); da.slab_bytes = sz.slab_bytes;
      da.scratch = fp(0x100); da.scratch_bytes = sz.fwd_scratch_bytes;
      da.cublas_ws = fp(0x400); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
      assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
      assert(g_diff_cond_win == 1 && g_mxfp8_diff_ffw == 1);
    }
    // Standalone BoltzGen entrypoints remain unaffected.
    {
      AfmPfBoltzGenMiniTriMulConfig mc{};
      mc.struct_bytes = sizeof(mc); mc.arch_id = 120; mc.B = 1; mc.L = 32; mc.C_z = 128;
      mc.eps_in = mc.eps_out = mc.eps_post = 1e-5f;
      AfmPfBoltzGenSizes bsz{};
      assert(afm_pf_boltzgen_mini_trimul_query_sizes(&mc, &bsz) == AFM_PF_OK);
    }
  }

  // 6) P1-08: Seam 1 non-mod-8 L (L=130) & L=512 C_z=C_mid=256 scratch check (ZERO OOM!).
  {
    reset_counters();
    AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_ESMFOLD2);
    c.L = 130; c.C_z = 256; c.C_z_mid = 128;
    c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c; fa.z_in = fp(1); fa.z_out = fp(2);
    fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
    fa.scratch = fp(0x100); fa.scratch_bytes = sz.fwd_scratch_bytes;
    fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_seam1 == 0 && g_tm_fwd == 2);

    // L=512, C_z=C_mid=256 with exact queried scratch must NOT OOM (falls back cleanly from Seam 1).
    reset_counters();
    c.L = 512; c.C_z = 256; c.C_z_mid = 256; c.trans_factor = 2;
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    fa.cfg = c; fa.slab_bytes = sz.slab_bytes; fa.scratch_bytes = sz.fwd_scratch_bytes;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_seam1 == 0 && g_tm_fwd == 2);

    // With extra +128 MiB headroom (1 plane), Seam 1 passes exact check and succeeds!
    reset_counters();
    const uint64_t one_plane = 512ULL * 512ULL * 256ULL * 2ULL;
    fa.scratch_bytes = sz.fwd_scratch_bytes + one_plane;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_seam1 == 1);
  }

  // 7) P1-14: Cached sm_count per device (capture-safe).
  {
    reset_counters();
    g_capturing = 0;
    AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_DIFFUSION);
    c.B_samples = 5; c.L = 64; c.C_z = 0; c.C_z_mid = 0;
    c.C_s = 768; c.H_s = 16; c.D_s = 48; c.trans_factor = 2;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN |
                 AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da); da.cfg = c;
    da.a_in = fp(1); da.s_cond = fp(2); da.pair_bias_in = fp(3); da.a_out = fp(4);
    da.slab = fp(0x10); da.slab_bytes = sz.slab_bytes;
    da.scratch = fp(0x100); da.scratch_bytes = sz.fwd_scratch_bytes;
    da.cublas_ws = fp(0x400); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;

    // Dev 0 was already warmed in step 5: returns cached 80 with zero extra driver queries!
    g_dev = 0;
    const int q_before0 = g_sm_attr_queries;
    assert(afm_pf_diff_transformer_fwd(&da, reinterpret_cast<void*>(0x1)) == AFM_PF_OK);
    assert(g_sm_attr_queries == q_before0 && g_diff_ms_v2_last_sm == 80u);

    // Fresh dev 2 queries once outside capture, then serves cached 128 inside active capture.
    reset_counters();
    g_dev = 2; g_capturing = 0;
    const int q_before2 = g_sm_attr_queries;
    assert(afm_pf_diff_transformer_fwd(&da, reinterpret_cast<void*>(0x1)) == AFM_PF_OK);
    assert(g_sm_attr_queries == q_before2 + 1 && g_diff_ms_v2_last_sm == 128u);
    g_capturing = 1;
    assert(afm_pf_diff_transformer_fwd(&da, reinterpret_cast<void*>(0x1)) == AFM_PF_OK);
    assert(g_sm_attr_queries == q_before2 + 1 && g_diff_ms_v2_last_sm == 128u);

    // Uncached dev 3 during active capture fails closed without querying driver attributes.
    reset_counters();
    g_dev = 3; g_capturing = 1;
    assert(afm_pf_diff_transformer_fwd(&da, reinterpret_cast<void*>(0x1)) == AFM_PF_ERR_CAPTURE_UNSAFE);
    assert(g_sm_attr_queries == q_before2 + 1);
    g_capturing = 0; g_dev = 0;
  }

  // 8) P1-15: COMP_HBM_STORAGE + SINGLE_GO_BIAS reserves & computes ZERO E4M3 bias.
  {
    AfmPfConfig c_no_go = mk_pf(120, AFM_PF_MODEL_DIFFUSION);
    c_no_go.num_blocks = 48; c_no_go.L = 2048; c_no_go.B_samples = 1;
    c_no_go.C_z = 128; c_no_go.C_z_mid = 0; c_no_go.C_s = 768; c_no_go.H_s = 16; c_no_go.D_s = 48;
    c_no_go.trans_factor = 2;
    c_no_go.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN |
                       AFM_PF_OP_COMP_HBM_STORAGE;
    AfmPfConfig c_go = c_no_go;
    c_go.op_flags |= AFM_PF_OP_SINGLE_GO_BIAS;
    AfmPfSizes sz_no_go{}, sz_go{};
    assert(afm_pf_query_sizes(&c_no_go, &sz_no_go) == AFM_PF_OK);
    assert(afm_pf_query_sizes(&c_go, &sz_go) == AFM_PF_OK);
    // Stateless 1-block E4M3 bias inside attention workspace saves 50% of 1 BF16 bias buffer (64 MiB at L=2048, H=16)!
    assert(sz_no_go.fwd_scratch_bytes < sz_go.fwd_scratch_bytes);
    assert(sz_go.fwd_scratch_bytes - sz_no_go.fwd_scratch_bytes >= (60ULL << 20));

    // Runtime dispatch under SINGLE_GO_BIAS skips E4M3 precomp and multisample consumer.
    reset_counters();
    c_go.num_blocks = 2; c_go.L = 64;
    assert(afm_pf_query_sizes(&c_go, &sz_go) == AFM_PF_OK);
    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da); da.cfg = c_go;
    da.a_in = fp(1); da.s_cond = fp(2); da.z_in = fp(3); da.a_out = fp(4);
    da.slab = fp(0x10); da.slab_bytes = sz_go.slab_bytes;
    da.scratch = fp(0x100); da.scratch_bytes = sz_go.fwd_scratch_bytes;
    da.cublas_ws = fp(0x400); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_diff_precomp_e4m3 == 0 && g_diff_ms_v2 == 0);
    assert(g_apb_fwd == 2 && g_apb_fwd_last_precomp == 0);
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "w5_fix_harness"
    cc = _compilers()[0]
    cmd = [
        cc,
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-O2",
        "-DTC2_HAS_CUDA=1",
        "-DTC2_ARCH_ID=120",
        f"-I{ABI_DIR}",
        f"-I{CORE_DIR}",
        f"-I{stub_dir}",
        str(CORE_DIR / "core" / "afm_pairformer_api.cpp"),
        str(ENGINE_DIR / "pairformer_engine.cpp"),
        str(harness),
        "-o",
        str(exe),
    ]
    comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"Harness compile failed:\n{comp.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Harness failed (rc={run.returncode}):\n{run.stderr}"


def test_w5_fix_jax_vram_budget_and_native_sizing_parity(tmp_path: Path):
    # 1) P1-10: vram_budget_bytes flows cleanly through _normalize_cfg & _build_c_pf_config.
    budget = 200 << 20
    hi_budget = (3 << 32) | (200 << 20)
    for b in (0, budget, hi_budget):
        cfg = {
            "arch_id": 120,
            "model_kind": pf_ops.AFM_PF_MODEL_AF3,
            "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB,
            "num_blocks": 4,
            "L": 64,
            "C_z": 128,
            "C_z_mid": 128,
            "C_s": 384,
            "H_tri": 4,
            "D_tri": 32,
            "H_s": 16,
            "D_s": 24,
            "trans_factor": 4,
            "vram_budget_bytes": b,
        }
        c_cfg = pf_ops._build_c_pf_config(cfg)
        assert pf_ops.afm_pf_get_vram_budget_bytes(c_cfg) == b

    with pytest.raises(ValueError):
        pf_ops._normalize_cfg({"vram_budget_bytes": -1})
    with pytest.raises(ValueError):
        pf_ops._normalize_cfg({"vram_budget_bytes": 1 << 64})

    # 2) Byte-for-byte parity between analytical fallback and native host core library.
    so_path = _build_host_pf_so(tmp_path)
    cases = [
        # Exact P1-10 repro: C_z=512 FAST_MXFP8 (was 6,295,808 vs 9,539,840 shortfall!).
        {
            "arch_id": 120,
            "model_kind": pf_ops.AFM_PF_MODEL_ESMFOLD2,
            "op_flags": pf_ops.AFM_PF_OP_SKIP_TRIMUL
            | pf_ops.AFM_PF_OP_SKIP_TRIATTN
            | pf_ops.AFM_PF_OP_TRANS_SWIGLU
            | pf_ops.AFM_PF_OP_FAST_MXFP8,
            "num_blocks": 1,
            "L": 128,
            "C_z": 512,
            "C_z_mid": 0,
            "H_tri": 0,
            "D_tri": 0,
            "trans_factor": 4,
        },
        # Wide MXFP8 pair widths 192..512.
        *[
            {
                "arch_id": 120,
                "model_kind": pf_ops.AFM_PF_MODEL_ESMFOLD2,
                "op_flags": pf_ops.AFM_PF_OP_SKIP_TRIMUL
                | pf_ops.AFM_PF_OP_SKIP_TRIATTN
                | pf_ops.AFM_PF_OP_TRANS_SWIGLU
                | pf_ops.AFM_PF_OP_FAST_MXFP8,
                "num_blocks": 2,
                "L": 129,
                "C_z": cz,
                "C_z_mid": 0,
                "H_tri": 0,
                "D_tri": 0,
                "trans_factor": 2,
            }
            for cz in (64, 192, 320, 384, 448, 512)
        ],
        # Diffusion FAST_MXFP8 + DIFF_WINDOWED_COND + COMP_HBM_STORAGE (with & without GO bias).
        {
            "arch_id": 120,
            "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
            "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU
            | pf_ops.AFM_PF_OP_SINGLE_APB
            | pf_ops.AFM_PF_OP_SINGLE_ADALN
            | pf_ops.AFM_PF_OP_FAST_MXFP8
            | pf_ops.AFM_PF_OP_DIFF_WINDOWED_COND
            | pf_ops.AFM_PF_OP_COMP_HBM_STORAGE,
            "num_blocks": 2,
            "B_samples": 5,
            "L": 64,
            "C_z": 128,
            "C_z_mid": 0,
            "C_s": 768,
            "H_s": 16,
            "D_s": 48,
            "trans_factor": 2,
        },
        {
            "arch_id": 120,
            "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
            "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU
            | pf_ops.AFM_PF_OP_SINGLE_APB
            | pf_ops.AFM_PF_OP_SINGLE_ADALN
            | pf_ops.AFM_PF_OP_COMP_HBM_STORAGE
            | pf_ops.AFM_PF_OP_SINGLE_GO_BIAS,
            "num_blocks": 4,
            "B_samples": 2,
            "L": 128,
            "C_z": 128,
            "C_z_mid": 0,
            "C_s": 768,
            "H_s": 16,
            "D_s": 48,
            "trans_factor": 2,
        },
        # MSA FAST_MXFP8 OPM scratch parity.
        {
            "arch_id": 120,
            "model_kind": pf_ops.AFM_PF_MODEL_MSA_PAIRFORMER,
            "op_flags": pf_ops.AFM_PF_OP_SKIP_TRIMUL
            | pf_ops.AFM_PF_OP_SKIP_TRIATTN
            | pf_ops.AFM_PF_OP_TRANS_SWIGLU
            | pf_ops.AFM_PF_OP_FAST_MXFP8,
            "num_blocks": 1,
            "N_msa": 37,
            "L": 64,
            "C_z": 128,
            "C_z_mid": 0,
            "C_m": 64,
            "H_m": 8,
            "D_m": 8,
            "trans_factor": 4,
        },
        # COMP_HBM_STORAGE + TriMul -> bwd_tape_bytes == 0.
        {
            "arch_id": 120,
            "model_kind": pf_ops.AFM_PF_MODEL_ESMFOLD2,
            "op_flags": pf_ops.AFM_PF_OP_SKIP_TRIATTN
            | pf_ops.AFM_PF_OP_TRANS_SWIGLU
            | pf_ops.AFM_PF_OP_COMP_HBM_STORAGE,
            "num_blocks": 2,
            "L": 64,
            "C_z": 256,
            "C_z_mid": 256,
            "trans_factor": 4,
        },
        # Graded backward tape across multiple budgets.
        *[
            {
                "arch_id": 120,
                "model_kind": pf_ops.AFM_PF_MODEL_AF3,
                "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB,
                "num_blocks": 4,
                "L": 64,
                "C_z": 128,
                "C_z_mid": 128,
                "C_s": 384,
                "H_tri": 4,
                "D_tri": 32,
                "H_s": 16,
                "D_s": 24,
                "trans_factor": 4,
                "vram_budget_bytes": vb,
            }
            for vb in (0, 5 << 20, 20 << 20, 40 << 20, 200 << 20, 2 << 30)
        ],
    ]
    for cfg in cases:
        native = pf_ops.query_pairformer_sizes(cfg, so_path=so_path, require_native=True)
        analytic = pf_ops._compute_pairformer_sizes_analytical(cfg)
        assert analytic == native, f"Mismatch for cfg={cfg}:\n  analytic={analytic}\n  native={native}"
    assert pf_ops._compute_pairformer_sizes_analytical(cases[0])["slab_bytes"] == 9_539_840


@pytest.mark.skipif(not HAS_JAX, reason="JAX not installed in this venv")
def test_w5_fix_jax_ffi_lowers_vram_budget_attrs(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(pf_ops, "ensure_pairformer_ffi_registered", lambda **_: pf_ops.PAIRFORMER_FFI_TARGETS)
    budget = (2 << 32) | (200 << 20)
    lo_exp, hi_exp = pf_ops._split_u64(budget)
    L, C_z, C_s = 64, 128, 384
    cfg = {
        "arch_id": 120,
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB,
        "num_blocks": 2,
        "L": L,
        "C_z": C_z,
        "C_z_mid": C_z,
        "C_s": C_s,
        "H_tri": 4,
        "D_tri": 32,
        "H_s": 16,
        "D_s": 24,
        "trans_factor": 4,
        "vram_budget_bytes": budget,
    }
    sizes = pf_ops.query_pairformer_sizes(cfg)
    slab = pf_ops.PackedPairformerSlab(
        slab=jnp.zeros((sizes["slab_bytes"],), dtype=jnp.uint8),
        cfg=cfg,
        sizes=sizes,
        weights=(),
        using_native_slab=True,
    )
    s = jnp.zeros((L, C_s), dtype=jnp.bfloat16)
    z = jnp.zeros((L, L, C_z), dtype=jnp.bfloat16)

    def _loss(sa, za):
        so, zo = pf_ops.pairformer_fwd_jax(sa, za, slab, use_ffi=True)
        return jnp.sum(so.astype(jnp.float32)) + jnp.sum(zo.astype(jnp.float32))

    mlir = jax.jit(jax.grad(_loss, argnums=(0, 1))).lower(s, z).as_text()
    for sym in ("afm_jax_pf_pairformer_fwd", "afm_jax_pf_pairformer_bwd"):
        m = re.search(
            rf"stablehlo\.custom_call @{re.escape(sym)}\(.*?mhlo\.backend_config = \{{([^}}]*)\}}",
            mlir,
            flags=re.DOTALL,
        )
        assert m is not None, f"Missing {sym} in lowered MLIR:\n{mlir}"
        block = m.group(1)
        assert f"vram_budget_lo = {int(lo_exp)} : i32" in block
        assert f"vram_budget_hi = {int(hi_exp)} : i32" in block
