# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Shared mock-CUDA headers, launcher stubs, and portable compiler discovery for CPU tests."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

import pytest


def find_cxx_compilers(*, names: tuple[str, ...] = ("clang++", "g++", "g++-16", "c++")) -> list[str]:
    """Discover installed C++ compilers via PATH without hardcoded workstation paths."""
    found: list[str] = []
    seen_real: set[str] = set()
    for name in names:
        path = shutil.which(name)
        if not path:
            continue
        real = os.path.realpath(path)
        if real in seen_real:
            continue
        seen_real.add(real)
        found.append(path)
    if not found:
        pytest.skip("No C++ compiler found on PATH")
    return found


def find_cxx() -> str:
    """Return a single portable C++ compiler path from PATH."""
    return find_cxx_compilers()[0]


# Bare definitions for test harnesses already inside `namespace ariax_formers::pf { ... }`.
# Matches common/pf_single_fp32.cuh and common/boltzgen_ops.cuh.
ENGINE_FP32_LAUNCHER_STUBS_BODY = r"""
int32_t pf_single_apb_fp32_fwd_launch(
    const PfSingleApbParams&,
    const float*,
    const void*,
    const void*,
    const void*,
    uint8_t,
    float*,
    const uint8_t*,
    void*,
    uint64_t,
    void*,
    uint64_t,
    int,
    cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_single_trans_fp32_fwd_launch(
    const PfTransParams&,
    const void*,
    void*,
    uint8_t,
    void*,
    uint64_t,
    void*,
    uint64_t,
    int,
    cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_transpose_mask_lm_to_cll_launch(
    const void*,
    void*,
    uint32_t,
    uint32_t,
    const uint8_t*,
    const uint8_t*,
    cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_boltzgen_cond_trans_f32_fwd_launch(
    const PfBoltzGenCondTransParams&,
    const void*,
    const void*,
    const void*,
    void*,
    void*,
    uint64_t,
    void*,
    uint64_t,
    int,
    cudaStream_t) noexcept {
  return AFM_PF_OK;
}
"""

ENGINE_FP32_LAUNCHER_STUBS = (
    "namespace ariax_formers::pf {\n"
    + ENGINE_FP32_LAUNCHER_STUBS_BODY
    + "}  // namespace ariax_formers::pf\n"
)

# Minimal mock cublasLt.h covering symbols used by diffusion_200step_tu.cu and pairformer_mxfp8_sm120a_tu.cu.
MOCK_CUBLASLT_HEADER = r"""#pragma once
#include <stddef.h>
#include <stdint.h>
#include "cublas_v2.h"
#include "cuda_runtime.h"

struct cublasLtContext;
using cublasLtHandle_t = cublasLtContext*;
struct cublasLtMatmulDescOpaque_t { uint64_t data[1]; };
struct cublasLtMatrixLayoutOpaque_t { uint64_t data[1]; };
struct cublasLtMatmulPreferenceOpaque_t { uint64_t data[1]; };
using cublasLtMatmulDesc_t = cublasLtMatmulDescOpaque_t*;
using cublasLtMatrixLayout_t = cublasLtMatrixLayoutOpaque_t*;
using cublasLtMatmulPreference_t = cublasLtMatmulPreferenceOpaque_t*;
struct cublasLtMatmulAlgo_t { uint64_t data[8]; };
struct cublasLtMatmulHeuristicResult_t {
  cublasLtMatmulAlgo_t algo{};
  size_t workspaceSize = 0;
  cublasStatus_t state = CUBLAS_STATUS_SUCCESS;
  float wavesCount = 0.0f;
  int reserved[4]{};
};
enum cublasLtMatmulDescAttributes_t {
  CUBLASLT_MATMUL_DESC_TRANSA = 1,
  CUBLASLT_MATMUL_DESC_TRANSB = 2,
  CUBLASLT_MATMUL_DESC_A_SCALE_MODE = 31,
  CUBLASLT_MATMUL_DESC_B_SCALE_MODE = 32,
  CUBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17,
  CUBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18,
  CUBLASLT_MATMUL_DESC_D_SCALE_POINTER = 19,
  CUBLASLT_MATMUL_DESC_EPILOGUE = 23,
  CUBLASLT_MATMUL_DESC_FAST_ACCUM = 26,
};
enum cublasLtMatmulMatrixScale_t {
  CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F = 0,
  CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 = 1,
  CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F = 2,
};
enum cublasLtMatmulPreferenceAttributes_t {
  CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1,
};
enum cublasLtMatmulAlgoConfigAttributes_t {
  CUBLASLT_ALGO_CONFIG_TILE_ID = 1,
  CUBLASLT_ALGO_CONFIG_SPLITK_NUM = 2,
};
"""

# Declarations commonly missing from older mock cuda_runtime.h headers when compiling
# pairformer_mxfp8_sm120a_tu.cu and diffusion_200step_tu.cu in host-stub mode.
MOCK_CUDA_DEV_ATTR_EXTRAS = r"""
#ifndef AFM_MOCK_CUDA_DEV_ATTR_EXTRAS
#define AFM_MOCK_CUDA_DEV_ATTR_EXTRAS 1
#ifdef __cplusplus
#ifndef cudaDevAttrComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMajor static_cast<cudaDeviceAttr>(75)
#endif
#ifndef cudaDevAttrComputeCapabilityMinor
#define cudaDevAttrComputeCapabilityMinor static_cast<cudaDeviceAttr>(76)
#endif
#endif
#endif
"""


def write_mock_cublaslt_header(stub_dir: Path) -> Path:
    """Write a minimal mock `cublasLt.h` into `stub_dir` and return its path."""
    stub_dir.mkdir(parents=True, exist_ok=True)
    path = stub_dir / "cublasLt.h"
    path.write_text(MOCK_CUBLASLT_HEADER, encoding="utf-8")
    return path


def ensure_mock_cuda_runtime_extras(stub_dir: Path) -> None:
    """Augment an existing mock `cuda_runtime.h` if it lacks CC attrs or `cudaGetDevice`."""
    rt_path = stub_dir / "cuda_runtime.h"
    if not rt_path.exists():
        return
    txt = rt_path.read_text(encoding="utf-8")
    additions: list[str] = []
    if "cudaDevAttrComputeCapabilityMajor" not in txt:
        additions.append(
            "static constexpr cudaDeviceAttr cudaDevAttrComputeCapabilityMajor = static_cast<cudaDeviceAttr>(75);"
        )
    if "cudaDevAttrComputeCapabilityMinor" not in txt:
        additions.append(
            "static constexpr cudaDeviceAttr cudaDevAttrComputeCapabilityMinor = static_cast<cudaDeviceAttr>(76);"
        )
    if "cudaGetDevice(" not in txt:
        additions.append(
            'extern "C" inline cudaError_t cudaGetDevice(int* d) { if (d) *d = 0; return cudaSuccess; }'
        )
    if "cudaDeviceGetAttribute(" not in txt:
        additions.append(
            'extern "C" inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { if (v) *v = 0; return cudaSuccess; }'
        )
    if additions:
        rt_path.write_text(txt + "\n" + "\n".join(additions) + "\n", encoding="utf-8")


def write_full_mock_cuda_headers(stub_dir: Path) -> None:
    """Write a complete self-contained mock CUDA + cuBLAS + cuBLASLt header set."""
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "cuda_runtime.h").write_text(
        r"""#pragma once
#include <stddef.h>
#include <stdint.h>
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef int cudaError_t;
typedef int cudaMemcpyKind;
typedef int cudaDeviceAttr;
typedef int cudaStreamCaptureStatus;
typedef int cudaFuncAttribute;
enum {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaEventDisableTiming = 2,
  cudaStreamNonBlocking = 1,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaStreamCaptureStatusNone = 0,
  cudaStreamCaptureStatusActive = 1,
  cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76
};
#ifdef __cplusplus
extern "C" {
#endif
cudaError_t cudaGetDevice(int*);
cudaError_t cudaSetDevice(int);
cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*);
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t);
cudaError_t cudaMemset2DAsync(void*, size_t, int, size_t, size_t, cudaStream_t);
cudaError_t cudaMalloc(void**, size_t);
cudaError_t cudaFree(void*);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int);
cudaError_t cudaGetLastError(void);
const char* cudaGetErrorString(cudaError_t);
#ifdef __cplusplus
}
#endif
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_bf16.h").write_text(
        "#pragma once\n#include <stdint.h>\ntypedef struct { uint16_t raw; } __nv_bfloat16;\n",
        encoding="utf-8",
    )
    (stub_dir / "cuda_fp16.h").write_text(
        "#pragma once\n#include <stdint.h>\ntypedef struct { uint16_t raw; } __half;\n",
        encoding="utf-8",
    )
    (stub_dir / "cublas_v2.h").write_text(
        r"""#pragma once
#include <stddef.h>
#include "cuda_runtime.h"
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
typedef int cudaDataType_t;
typedef cudaDataType_t cudaDataType;
typedef int cublasComputeType_t;
typedef int cublasGemmAlgo_t;
enum {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUDA_R_16BF = 14,
  CUDA_R_32F = 0,
  CUDA_R_8F_E4M3 = 28,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_COMPUTE_32F_PEDANTIC = 73,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};
#ifdef __cplusplus
extern "C" {
#endif
cublasStatus_t cublasCreate(cublasHandle_t*);
cublasStatus_t cublasDestroy(cublasHandle_t);
cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t);
cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t);
cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int,
    const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t);
cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType_t, int, long long,
    const void*, cudaDataType_t, int, long long,
    const void*, void*, cudaDataType_t, int, long long,
    int, cublasComputeType_t, cublasGemmAlgo_t);
#ifdef __cplusplus
}
#endif
""",
        encoding="utf-8",
    )
    write_mock_cublaslt_header(stub_dir)
