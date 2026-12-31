# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification for Wave 2-4 core, FFI, build, and Torch-bridge wiring."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
from _cuda_mock_helpers import ENGINE_FP32_LAUNCHER_STUBS_BODY
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

REPO = Path(__file__).resolve().parents[1]
CORE_DIR = REPO / "csrc" / "core"
ABI_DIR = CORE_DIR / "abi"
ENGINE_DIR = CORE_DIR / "engine"
FFI_DIR = REPO / "csrc" / "jax_ffi"
TORCH_EXT_DIR = REPO / "csrc" / "torch_ext"

sys.path.insert(0, str(REPO / "python"))

from ariax_formers.jax import build as jax_build
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import (
    EsmcFp8Mode,
    EsmcSeqIdKind,
    ModelKind,
    OpFlag,
    pack_esmc_slab,
    pack_ref_slab,
)


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//.*", "", text)
    return text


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
"""
    )
    (stub_dir / "cuda_bf16.h").write_text("#pragma once\ntypedef struct { unsigned short x; } __nv_bfloat16;\n")
    (stub_dir / "cuda_fp16.h").write_text("#pragma once\ntypedef struct { unsigned short x; } __half;\n")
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
"""
    )


def _compile_obj(src: Path, out: Path, extra_flags: list[str]) -> None:
    cmd = [
        "c++",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-O2",
        "-I" + str(ABI_DIR),
        "-I" + str(CORE_DIR),
        *extra_flags,
        "-c",
        str(src),
        "-o",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Compile failed: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_abi_flags_version_scripts_and_extra_msa_header():
    api_h = (ABI_DIR / "afm_pairformer_v2_api.h").read_text()
    assert "#define AFM_PF_OP_MSA_OPM_AFTER_PWA             (1ULL << 20)" in api_h
    assert "#define AFM_PF_OP_FAST_MXFP8                    (1ULL << 21)" in api_h
    assert "#define AFM_PF_OP_FAST_FP8_F16                  (1ULL << 22)" in api_h
    assert "#define AFM_PF_OP_COMP_HBM_STORAGE              (1ULL << 23)" in api_h
    assert "#define AFM_PF_OP_BWD_DET_ZERO_ATOMIC           (1ULL << 24)" in api_h
    assert "#define AFM_PF_OP_SINGLE_TRANS_FP32             (1ULL << 25)" in api_h
    assert "#define AFM_PF_OP_DIFF_WINDOWED_COND            (1ULL << 26)" in api_h
    assert "#define AFM_PF_OP_BOLTZGEN_DOUBLE_GATE          (1ULL << 27)" in api_h
    assert "#define AFM_PF_OP_BOLTZGEN_MINIFORMER           (1ULL << 28)" in api_h
    assert "#define AFM_PF_OP_TRIMUL_MXFP8                  (1ULL << 29)" in api_h
    assert "#define AFM_PF_OP_DIFF_SCOND_BROADCAST_B        (1ULL << 30)" in api_h
    assert "#define AFM_PF_OP_DIFF_PRECOMP_E4M3_BIAS        (1ULL << 31)" in api_h
    assert "#define AFM_PF_OP_VALID_MASK ((1ULL << 39) - 1ULL)" in api_h

    for name, bit in (
        ("SKIP_TRIATTN", 0),
        ("SKIP_TRIMUL", 1),
        ("TRANS_SWIGLU", 2),
        ("SINGLE_APB", 3),
        ("SINGLE_ADALN", 4),
        ("SINGLE_PRECOMPUTED_BIAS", 5),
        ("TRIMUL_IN_SWAP_AB", 6),
        ("TRIATTN_END_BIAS_NO_TRANSPOSE", 7),
        ("OPM_BIAS_AFTER_MEAN", 8),
        ("SINGLE_Q_BIAS", 9),
        ("SINGLE_GO_BIAS", 10),
        ("TRIMUL_HAS_BIAS", 11),
        ("TRIATTN_HAS_BIAS", 12),
        ("OPM_HAS_LR_BIAS", 13),
        ("OPM_HAS_OUT_BIAS", 14),
        ("MSA_SKIP_LAST_M_UPDATE", 15),
        ("SINGLE_PER_BLOCK_BIAS", 16),
        ("MASK_ALL_VALID", 17),
        ("MASK_SEPARABLE_PADDED", 18),
        ("MASK_PRESERVE_INVALID_RESIDUAL", 19),
        ("MSA_OPM_AFTER_PWA", 20),
        ("FAST_MXFP8", 21),
        ("FAST_FP8_F16", 22),
        ("COMP_HBM_STORAGE", 23),
        ("BWD_DET_ZERO_ATOMIC", 24),
        ("SINGLE_TRANS_FP32", 25),
        ("DIFF_WINDOWED_COND", 26),
        ("BOLTZGEN_DOUBLE_GATE", 27),
        ("BOLTZGEN_MINIFORMER", 28),
        ("TRIMUL_MXFP8", 29),
        ("DIFF_SCOND_BROADCAST_B", 30),
        ("DIFF_PRECOMP_E4M3_BIAS", 31),
    ):
        assert int(getattr(OpFlag, name)) == (1 << bit)

    assert "afm_esmc_*;" in (ABI_DIR / "afm_core.ver").read_text()
    assert "afm_jax_pf_*;" in (FFI_DIR / "afm_jax_ffi.ver").read_text()

    extra_cuh = (CORE_DIR / "kernels" / "common" / "extra_msa_populated.cuh").read_text()
    assert '#include "../../abi/afm_pairformer_v2_api.h"' in extra_cuh
    assert "1ULL << 17" not in extra_cuh
    assert "AFM_PF_OP_MSA_OPM_AFTER_PWA" in extra_cuh

    bridge_stripped = _strip_cpp_comments((TORCH_EXT_DIR / "afm_torch_bridge.cpp").read_text())
    for forbidden in ("cudaMalloc", "cudaFree", "cublasCreate", "cublasGemm", "<<<", "__global__", "TORCH_LIBRARY"):
        assert forbidden not in bridge_stripped, f"Forbidden token {forbidden} found in afm_torch_bridge.cpp"


def test_jax_build_registers_all_wave234_tus():
    expected_common_and_eng = {
        "esmc_engine.cpp",
        "esmc_transformer_tu.cu",
        "atom_window_attn_tu.cu",
        "diffusion_200step_tu.cu",
        "pairformer_bwd_tu.cu",
        "extra_msa_populated_tu.cu",
        "boltzgen_ops_tu.cu",
    }
    expected_sm120 = {
        "pairformer_megafuse_sm120a_tu.cu",
        "pairformer_mxfp8_sm120a_tu.cu",
    }
    for arch_tag in ("sm120a", "sm90a", "sm100a"):
        host_cpps, cu_files = jax_build._discover_trunk_sources(arch_tag)
        names = {p.name for p in host_cpps} | {p.name for p in cu_files}
        assert expected_common_and_eng.issubset(names), f"{arch_tag}: missing {expected_common_and_eng - names}"
        assert expected_sm120.issubset(names), f"{arch_tag}: missing {expected_sm120 - names}"
        # Focus selector must resolve every new TU.
        all_srcs = list(host_cpps) + list(cu_files)
        for name in expected_common_and_eng | expected_sm120:
            matched = jax_build.select_focus_tus(all_srcs, name)
            assert any(p.name == name for p in matched)

    build_py = (REPO / "python" / "ariax_formers" / "jax" / "build.py").read_text()
    assert 'pairformer_ffi.cpp' in build_py


def test_strict_cpp20_compile_and_engine_wiring_behavior(tmp_path: Path):
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    _write_cuda_stubs(stub_dir)

    # 1) Strict -Wall -Wextra -Werror compile of host-only C++20 TUs.
    _compile_obj(CORE_DIR / "core" / "afm_pairformer_api.cpp", tmp_path / "afm_pf_api.o", ["-DTC2_HAS_CUDA=0"])
    _compile_obj(ENGINE_DIR / "pairformer_engine.cpp", tmp_path / "pf_eng_cpu.o", ["-DTC2_HAS_CUDA=0"])
    _compile_obj(ENGINE_DIR / "esmc_engine.cpp", tmp_path / "esmc_eng_cpu.o", ["-DTC2_HAS_CUDA=0"])
    _compile_obj(
        ENGINE_DIR / "aux_evo_engine.cpp",
        tmp_path / "aux_eng_cpu.o",
        ["-DTC2_HAS_CUDA=0", "-I" + str(CORE_DIR / "core"), "-I" + str(stub_dir)],
    )
    _compile_obj(FFI_DIR / "pairformer_ffi.cpp", tmp_path / "pf_ffi.o", [])
    _compile_obj(
        ENGINE_DIR / "aux_evo_engine.cpp",
        tmp_path / "aux_eng_cuda.o",
        ["-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120", "-I" + str(CORE_DIR / "core"), "-I" + str(stub_dir)],
    )

    # 2) Compile pairformer_engine.cpp with -DTC2_HAS_CUDA=1 + rich mock driver exercising all 7 pillars.
    harness = tmp_path / "harness.cpp"
    harness.write_text(
        r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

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

static std::vector<std::string> g_events;
static std::vector<uint8_t> g_trimul_bwd_swaps;
static std::vector<uintptr_t> g_memcpy_dsts;
static int g_seam25_calls = 0;
static int g_mxfp8_pack_calls = 0;
static int g_mxfp8_swiglu_calls = 0;
static int g_ms_apb_calls = 0;
static int g_pwa_v2_calls = 0;
static int g_apb_precomp_flag = -1;

extern "C" {
cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* v, int attr, int) {
  *v = (attr == cudaDevAttrComputeCapabilityMajor) ? 12 : 0;
  return cudaSuccess;
}
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
  *s = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* dst, const void*, size_t, int, cudaStream_t) {
  g_memcpy_dsts.push_back(reinterpret_cast<uintptr_t>(dst));
  return cudaSuccess;
}
cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = reinterpret_cast<cublasHandle_t>(0x1); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetStream(cublasHandle_t, void*) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasGemmEx(
    cublasHandle_t, int, int, int, int, int, const void*,
    const void*, int, int, const void*, int, int, const void*,
    void*, int, int, int, int) { return CUBLAS_STATUS_SUCCESS; }
static Tc2Status mock_v1_tm(const Tc2TriMulFwdArgs*) { g_events.push_back("v1_tm"); return TC2_OK; }
static Tc2Status mock_v1_ta(const Tc2TriAttnFwdArgs*) { g_events.push_back("v1_ta"); return TC2_OK; }
Tc2Status tc2_trunk_get_arch_ops(uint32_t, const Tc2ArchOps** out) {
  static Tc2ArchOps ops{};
  ops.trimul_fwd = &mock_v1_tm;
  ops.triattn_fwd = &mock_v1_ta;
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
int32_t pf_trimul_fwd_launch(const PfTriMulParams& p, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_events.push_back(p.outgoing ? "tm_out_fwd" : "tm_in_fwd");
  return AFM_PF_OK;
}
int32_t pf_triattn_fwd_launch(const PfTriAttnParams& p, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_events.push_back(p.ending ? "ta_end_fwd" : "ta_start_fwd");
  return AFM_PF_OK;
}
int32_t pf_trans_fwd_launch(const PfTransParams&, const void*, const void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_events.push_back("trans_fwd");
  return AFM_PF_OK;
}
int32_t pf_trans_bwd_launch(const PfTransParams&, const void*, const float*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_single_apb_fwd_launch(const PfSingleApbParams& p, const void*, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, float*, void*, void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_apb_precomp_flag = static_cast<int>(p.use_precomputed_bias);
  g_events.push_back("single_apb_fwd");
  return AFM_PF_OK;
}
int32_t pf_opm_fwd_launch(const PfOpmParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_events.push_back("opm_fwd");
  return AFM_PF_OK;
}
int32_t pf_msa_pwa_fwd_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_events.push_back("pwa_v1_fwd");
  return AFM_PF_OK;
}
int32_t pf_msa_pwa_fused_v2_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_pwa_v2_calls;
  g_events.push_back("pwa_v2_fwd");
  return AFM_PF_OK;
}
int32_t pf_trimul_bwd_launch(const PfTriMulParams& p, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t swap_ab, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_trimul_bwd_swaps.push_back(swap_ab);
  g_events.push_back(p.outgoing ? "tm_out_bwd" : "tm_in_bwd");
  return AFM_PF_OK;
}
int32_t pf_trans_swiglu_bwd_launch(const PfTransParams&, const void*, const void*, const float*, const void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_events.push_back("trans_bwd");
  return AFM_PF_OK;
}
int32_t pf_triattn_bwd_zero_atomic_launch(const PfTriAttnParams& p, const void*, const void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_events.push_back(p.ending ? "ta_end_bwd" : "ta_start_bwd");
  return AFM_PF_OK;
}
int32_t pf_single_apb_bwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, const void*, void*, void*, void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, uint8_t accum_dz, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  assert(accum_dz == 1u);
  g_events.push_back("single_apb_bwd");
  return AFM_PF_OK;
}
int32_t pf_norm_rows_launch(const void*, void*, float*, uint64_t, uint32_t, uint8_t, uint8_t, uint8_t, const float*, const float*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_adaln_launch(const void*, const void*, void*, void*, const float*, const void*, const float*, const void*, uint64_t, uint32_t, float, void*, void*, cublasHandle_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_gated_residual_launch(const void*, const void*, const float*, const void*, const float*, void*, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_multisample_apb_attn_launch(const PfDiffAttnParams&, const void*, const void*, const void*, const void*, const void*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept {
  ++g_ms_apb_calls;
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_save_tcll_launch(const PfTriMulParams&, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_ctr_only_launch(const PfTriMulParams& p, const void*, void*, uint32_t* out_np, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { if (out_np) *out_np = p.L; return AFM_PF_OK; }
int32_t pf_trimul_fwd_from_ab_launch(const PfTriMulParams&, const void*, const void*, const void*, uint32_t, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_with_saved_tcll_launch(const PfTriMulParams&, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_precompute_all_biases_e4m3_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, uint8_t*, float*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_multisample_apb_attn_v2_launch(const PfDiffAttnV2Params&, const void*, const void*, const void*, const void*, const float*, const void*, const float*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept {
  ++g_ms_apb_calls;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_window_launch(const PfDiffCondWindowParams&, const void*, const float*, const float*, const void*, const void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_launch(uint64_t, uint32_t, float, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_2site_launch(uint64_t, uint32_t, float, float, const void*, const float*, const void*, const void*, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_norm_modulate_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_norm_modulate_v2_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_outproj_gated_res_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_outproj_gated_res_v2_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_fused_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, const void*, const void*, const void*, const float*, void*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_cublas_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_transpose_llh_to_hll_launch(const void*, void*, uint64_t, uint64_t, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_bf16_bias_to_e4m3_launch(const void*, uint8_t*, float*, uint32_t, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_atom_window_attn_fwd_v2_launch(const PfAtomWindowAttnParams&, uint8_t, uint8_t, const void*, const void*, const void*, const int32_t*, const int32_t*, const uint8_t*, void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_mini_trimul_fwd_launch(const PfBoltzGenMiniTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_miniformer_stack_fwd_launch(const PfBoltzGenMiniformerLayerParams*, uint32_t, const void*, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_cond_trans_fwd_launch(const PfBoltzGenCondTransParams&, const void*, const void*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
"""
        + ENGINE_FP32_LAUNCHER_STUBS_BODY
        + r"""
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
int32_t launch_seam1_tm_out_k3_to_tm_in_k1(int32_t, const Seam1LaunchParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_pair_trans_wide_sm120a(int32_t, const PairTransWideParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_seam25_swiglu_dual_emit(int32_t, const Seam25LaunchParams&, int32_t, void*) noexcept {
  ++g_seam25_calls;
  g_events.push_back("seam25");
  return AFM_PF_OK;
}
}
namespace mxfp8 {
int32_t launch_pack_bf16_to_mxfp8_hbm(int32_t mode, const void*, uint8_t*, uint8_t*, uint64_t, int32_t, void*) noexcept {
  assert(mode == kPrecisionCompStorageBf16Math);
  ++g_mxfp8_pack_calls;
  return AFM_PF_OK;
}
int32_t launch_mxfp8_diff_ffw_swiglu(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_diff_ffw_swiglu_ws(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, uint64_t, void*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_trimul_k1_producer(int32_t, int32_t, int32_t, const MxFp8TriMulK1Params&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_trimul_contraction(int32_t, int32_t, const MxFp8TriMulCtrParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_pair_swiglu(int32_t mode, int32_t, const MxFp8PairSwiGluParams&, int32_t, void*) noexcept {
  assert(mode == kPrecisionMxFp8F32);
  ++g_mxfp8_swiglu_calls;
  g_events.push_back("mxfp8_swiglu");
  return AFM_PF_OK;
}
}
}  // namespace ariax_formers::pf

static AfmPfConfig mk_cfg(uint32_t arch, uint32_t kind) {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(c);
  c.arch_id = arch;
  c.model_kind = kind;
  c.num_blocks = 1;
  c.L = 128;
  c.B_samples = 1;
  c.C_z = 128;
  c.C_z_mid = 128;
  c.H_tri = 4;
  c.D_tri = 32;
  c.trans_factor = 4;
  c.op_flags = AFM_PF_OP_TRANS_SWIGLU;
  c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  c.norm_single = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  c.norm_msa = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  return c;
}
static void* fp(uintptr_t p) { return reinterpret_cast<void*>(p << 32); }

int main() {
  static_assert(sizeof(AfmPfConfig) == 144, "AfmPfConfig must stay 144B");

  // Exact T0 boundary-only tape sizes.
  {
    AfmPfConfig esm = mk_cfg(120, AFM_PF_MODEL_ESMFOLD2);
    esm.num_blocks = 24; esm.L = 335; esm.C_z = 256; esm.C_z_mid = 256;
    esm.H_tri = 0; esm.D_tri = 0; esm.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&esm, &sz) == AFM_PF_OK);
    assert(sz.bwd_tape_bytes == 1379020800ULL);

    AfmPfConfig b2 = mk_cfg(120, AFM_PF_MODEL_BOLTZ2);
    b2.num_blocks = 64; b2.L = 384; b2.C_z = 128; b2.C_z_mid = 128;
    b2.C_s = 384; b2.H_s = 16; b2.D_s = 24; b2.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
    assert(afm_pf_query_sizes(&b2, &sz) == AFM_PF_OK);
    assert(sz.bwd_tape_bytes == 2434793472ULL);
  }

  // T0-only writes + Seam 2.5 on SM120a exact BF16 + backward reverse ordering for num_blocks=1,2,3.
  for (uint32_t nb : {1u, 2u, 3u}) {
    AfmPfConfig c = mk_cfg(120, AFM_PF_MODEL_AF3);
    c.num_blocks = nb; c.C_s = 384; c.H_s = 16; c.D_s = 24;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_TRIMUL_IN_SWAP_AB;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    g_events.clear(); g_memcpy_dsts.clear(); g_seam25_calls = 0; g_apb_precomp_flag = -1;
    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c;
    fa.s_in = fp(1); fa.s_out = fp(2); fa.z_in = fp(3); fa.z_out = fp(4);
    fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
    fa.scratch = fp(0x100); fa.scratch_bytes = sz.fwd_scratch_bytes;
    fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    fa.tape_out = fp(0x500); fa.tape_bytes = sz.bwd_tape_bytes; fa.save_for_bwd = 1;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_seam25_calls == static_cast<int>(nb));
    assert(g_apb_precomp_flag == 1);
    // T0 writes strictly 2 memcpys per block: z_bounds[0] and s_in.
    assert(g_memcpy_dsts.size() == 2u * nb);

    g_events.clear(); g_trimul_bwd_swaps.clear();
    AfmPfPairformerBwdArgs ba{};
    ba.struct_bytes = sizeof(ba); ba.cfg = c;
    ba.ds_out = fp(5); ba.dz_out = fp(6); ba.ds_in = fp(7); ba.dz_in = fp(8);
    ba.slab = fp(0x10); ba.slab_bytes = sz.slab_bytes;
    ba.tape_in = fp(0x500); ba.tape_bytes = sz.bwd_tape_bytes;
    ba.scratch = fp(0x100); ba.scratch_bytes = sz.bwd_scratch_bytes;
    ba.cublas_ws = fp(0x400); ba.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_bwd(&ba, nullptr) == AFM_PF_OK);
    assert(g_trimul_bwd_swaps.size() == 2u * nb);
    for (uint8_t sw : g_trimul_bwd_swaps) assert(sw == 0u);
    auto has_ev = [&](const char* e) { return std::find(g_events.begin(), g_events.end(), e) != g_events.end(); };
    assert(has_ev("single_apb_bwd") && has_ev("ta_end_bwd") && has_ev("ta_start_bwd") && has_ev("tm_in_bwd") && has_ev("tm_out_bwd"));

    // Aliasing dz_out == dz_in rejected cleanly.
    ba.dz_in = const_cast<void*>(ba.dz_out);
    assert(afm_pf_pairformer_bwd(&ba, nullptr) == AFM_PF_ERR_INVALID_ARG);
  }

  // Seam 2.5 skipped when preserve_invalid && mask present.
  {
    AfmPfConfig c = mk_cfg(120, AFM_PF_MODEL_AF3);
    c.C_s = 384; c.H_s = 16; c.D_s = 24;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    g_seam25_calls = 0; g_apb_precomp_flag = -1;
    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c;
    fa.s_in = fp(1); fa.s_out = fp(2); fa.z_in = fp(3); fa.z_out = fp(4);
    fa.seq_mask_u8 = static_cast<const uint8_t*>(fp(9));
    fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
    fa.scratch = fp(0x100); fa.scratch_bytes = sz.fwd_scratch_bytes;
    fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_seam25_calls == 0);
    assert(g_apb_precomp_flag == 0);
  }

  // MXFP8 pack + fwd dispatch on sm_120a + mutex / arch rejection.
  {
    AfmPfConfig c = mk_cfg(120, AFM_PF_MODEL_ESMFOLD2);
    c.C_z = 256; c.C_z_mid = 256; c.H_tri = 0; c.D_tri = 0;
    c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_FAST_MXFP8;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfPackBlockArgs pa{};
    pa.struct_bytes = sizeof(pa); pa.cfg = c; pa.out_slab = fp(0x10); pa.out_slab_bytes = sz.slab_bytes;
    pa.tm_out.ln_in_scale = pa.tm_out.ln_out_scale = static_cast<const float*>(fp(0x20));
    pa.tm_out.left_p_w = pa.tm_out.left_g_w = pa.tm_out.right_p_w = pa.tm_out.right_g_w = fp(0x21);
    pa.tm_out.out_p_w = pa.tm_out.out_g_w = fp(0x22);
    pa.tm_in = pa.tm_out;
    pa.pair_trans.ln_scale = static_cast<const float*>(fp(0x23));
    pa.pair_trans.w_a = pa.pair_trans.w_b = pa.pair_trans.w_out = fp(0x24);
    g_mxfp8_pack_calls = 0; g_mxfp8_swiglu_calls = 0;
    assert(afm_pf_pack_block_weights(&pa, nullptr) == AFM_PF_OK);
    assert(g_mxfp8_pack_calls == 3);
    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c; fa.z_in = fp(1); fa.z_out = fp(2);
    fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
    fa.scratch = fp(0x100); fa.scratch_bytes = sz.fwd_scratch_bytes;
    fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_mxfp8_swiglu_calls == 1);

    c.op_flags |= AFM_PF_OP_FAST_FP8_F16;
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_INVALID_ARG);
    c.arch_id = 90; c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_FAST_MXFP8;
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_UNSUPPORTED_ARCH);
    c.arch_id = 80; c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_FAST_FP8_F16;
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  }

  // MSA block ordering: default (OPM -> PWA_v2 -> Trans) vs OPM_AFTER_PWA (PWA_v2 -> Trans -> OPM).
  for (bool after : {false, true}) {
    AfmPfConfig c = mk_cfg(120, AFM_PF_MODEL_MSA_PAIRFORMER);
    c.N_msa = 32; c.C_m = 64; c.H_m = 8; c.D_m = 8;
    c.op_flags = AFM_PF_OP_SKIP_TRIMUL | AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU |
                 (after ? AFM_PF_OP_MSA_OPM_AFTER_PWA : 0ULL);
    c.C_z_mid = 0; c.H_tri = 0; c.D_tri = 0;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    g_events.clear(); g_pwa_v2_calls = 0;
    AfmPfMsaModuleFwdArgs ma{};
    ma.struct_bytes = sizeof(ma); ma.cfg = c;
    ma.m_in = fp(1); ma.z_in = fp(2); ma.z_out = fp(3); ma.m_out = fp(4);
    ma.slab = fp(0x10); ma.slab_bytes = sz.slab_bytes;
    ma.scratch = fp(0x100); ma.scratch_bytes = sz.fwd_scratch_bytes;
    ma.cublas_ws = fp(0x400); ma.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_msa_module_fwd(&ma, nullptr) == AFM_PF_OK);
    assert(g_pwa_v2_calls == 1);
    if (!after) {
      assert(g_events[0] == "opm_fwd" && g_events[1] == "pwa_v2_fwd" && g_events[2] == "trans_fwd");
    } else {
      assert(g_events[0] == "pwa_v2_fwd" && g_events[1] == "trans_fwd" && g_events[2] == "opm_fwd");
    }
  }

  // Diffusion multi-sample APB dispatch (B_samples=4, D_s=48, precomputed bias).
  {
    AfmPfConfig c = mk_cfg(120, AFM_PF_MODEL_DIFFUSION);
    c.L = 64; c.B_samples = 4; c.C_z = 0; c.C_z_mid = 0; c.H_tri = 0; c.D_tri = 0;
    c.C_s = 768; c.H_s = 16; c.D_s = 48; c.trans_factor = 2;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN | AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    g_ms_apb_calls = 0;
    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da); da.cfg = c;
    da.a_in = fp(1); da.s_cond = fp(2); da.pair_bias_in = fp(3); da.a_out = fp(4);
    da.slab = fp(0x10); da.slab_bytes = sz.slab_bytes;
    da.scratch = fp(0x100); da.scratch_bytes = sz.fwd_scratch_bytes;
    da.cublas_ws = fp(0x400); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_ms_apb_calls == 1);
  }
  return 0;
}
"""
    )
    bin_path = tmp_path / "harness"
    cmd = [
        "c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2",
        "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
        "-I" + str(ABI_DIR), "-I" + str(CORE_DIR), "-I" + str(stub_dir),
        str(CORE_DIR / "core" / "afm_pairformer_api.cpp"),
        str(ENGINE_DIR / "pairformer_engine.cpp"),
        str(harness),
        "-o", str(bin_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Harness compile failed:\n{proc.stderr}"
    run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Harness run failed (rc={run.returncode}):\n{run.stderr}"


def test_torch_bridge_cpp20_syntax_compile(tmp_path: Path):
    import sysconfig
    import torch.utils.cpp_extension as ce

    stub_dir = tmp_path / "cuda_stubs"
    stub_dir.mkdir()
    _write_cuda_stubs(stub_dir)
    py_inc = sysconfig.get_path("include")
    flags: list[str] = []
    inc_flags: list[str] = []
    for p in ce.include_paths():
        inc_flags.extend(["-isystem", p])
    inc_flags.extend(["-isystem", py_inc])
    cmd = [
        "c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O1", "-fsyntax-only",
        "-DTORCH_EXTENSION_NAME=afm_torch_test",
        "-I" + str(CORE_DIR), "-I" + str(TORCH_EXT_DIR),
        *flags, *inc_flags,
        str(TORCH_EXT_DIR / "afm_torch_bridge.cpp"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"afm_torch_bridge.cpp compile failed:\n{proc.stderr}"


def test_torch_ops_esmc_and_pair_only_autograd_cpu():
    torch.manual_seed(7)
    bsz, seq_len, d_model, n_heads, ff = 2, 5, 64, 1, 128
    layers = [
        {
            "attn_ln_w": torch.ones(d_model),
            "attn_ln_b": torch.zeros(d_model),
            "w_qkv": torch.randn(3 * d_model, d_model) * 0.05,
            "q_ln_w": torch.ones(d_model),
            "k_ln_w": torch.ones(d_model),
            "w_o": torch.randn(d_model, d_model) * 0.05,
            "ffn_ln_w": torch.ones(d_model),
            "ffn_ln_b": torch.zeros(d_model),
            "w_12": torch.randn(2 * ff, d_model) * 0.05,
            "w_3": torch.randn(d_model, ff) * 0.05,
        }
        for _ in range(2)
    ]
    slab = pack_esmc_slab(
        layers, device="cpu", d_model=d_model, n_heads=n_heads, ff_hidden=ff,
        attn_ln_has_bias=True, ffn_ln_has_bias=True,
    )
    ws = torch.zeros((256,), dtype=torch.uint8)
    x = torch.randn(bsz, seq_len, d_model, dtype=torch.float32, requires_grad=True)
    seq_id = torch.tensor([[0, 0, 1, 1, -1], [0, 0, 0, -1, -1]], dtype=torch.int32)
    args = (
        x, seq_id, slab, ws, 2, n_heads, ff, int(EsmcFp8Mode.OFF), int(EsmcSeqIdKind.I32),
        True, True, 1.0, 10000.0, 1e-5, True, True, True,
    )
    x_out, all_hid, tape = torch.ops.ariax_formers.esmc_fwd(*args)
    assert x_out.shape == x.shape and x_out.dtype == torch.float32
    assert all_hid.shape == (3, bsz, seq_len, d_model)
    assert tape.dtype == torch.uint8 and tape.shape == (128,)
    (x_out * torch.randn_like(x_out)).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert torch.all(x.grad[0, 4] == x.grad[0, 4])

    # FakeTensor shape check for ESMC.
    x_det = x.detach()
    with FakeTensorMode() as mode:
        fx, fsid, fsl, fws = (mode.from_tensor(t) for t in (x_det, seq_id, slab, ws))
        fxo, fh, ft = torch.ops.ariax_formers.esmc_fwd(
            fx, fsid, fsl, fws, 2, n_heads, ff, 0, int(EsmcSeqIdKind.I32),
            True, True, 1.0, 10000.0, 1e-5, True, True, True,
        )
        assert fxo.shape == x.shape and fh.shape == (3, bsz, seq_len, d_model) and ft.shape == (128,)

    # Verify opcheck passes for esmc_fwd.
    torch.library.opcheck(
        torch.ops.ariax_formers.esmc_fwd,
        (x.detach(), seq_id, slab, ws, 2, n_heads, ff, 0, int(EsmcSeqIdKind.I32), True, True, 1.0, 10000.0, 1e-5, True, True, True),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )

    # Pair-only autograd works on CPU via register_autograd.
    L, C_z = 4, 8
    w_po = {
        "b0.tm_out.ln_in.w": torch.ones(C_z), "b0.tm_out.ln_in.b": torch.zeros(C_z),
        "b0.tm_out.ln_out.w": torch.ones(C_z), "b0.tm_out.ln_out.b": torch.zeros(C_z),
        "b0.tm_out.pa.w": torch.randn(C_z, C_z) * 0.1, "b0.tm_out.ga.w": torch.randn(C_z, C_z) * 0.1,
        "b0.tm_out.pb.w": torch.randn(C_z, C_z) * 0.1, "b0.tm_out.gb.w": torch.randn(C_z, C_z) * 0.1,
        "b0.tm_out.o.w": torch.randn(C_z, C_z) * 0.1, "b0.tm_out.go.w": torch.randn(C_z, C_z) * 0.1,
        "b0.tm_in.ln_in.w": torch.ones(C_z), "b0.tm_in.ln_in.b": torch.zeros(C_z),
        "b0.tm_in.ln_out.w": torch.ones(C_z), "b0.tm_in.ln_out.b": torch.zeros(C_z),
        "b0.tm_in.pa.w": torch.randn(C_z, C_z) * 0.1, "b0.tm_in.ga.w": torch.randn(C_z, C_z) * 0.1,
        "b0.tm_in.pb.w": torch.randn(C_z, C_z) * 0.1, "b0.tm_in.gb.w": torch.randn(C_z, C_z) * 0.1,
        "b0.tm_in.o.w": torch.randn(C_z, C_z) * 0.1, "b0.tm_in.go.w": torch.randn(C_z, C_z) * 0.1,
        "b0.tz.ln.w": torch.ones(C_z), "b0.tz.ln.b": torch.zeros(C_z),
        "b0.tz.a.w": torch.randn(16, C_z) * 0.1, "b0.tz.b.w": torch.randn(16, C_z) * 0.1,
        "b0.tz.o.w": torch.randn(C_z, 16) * 0.1,
    }
    po_flags = int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU)
    po_slab = pack_ref_slab(w_po, model_kind=int(ModelKind.ESMFOLD2), op_flags=po_flags, n_blocks=1)
    z = torch.randn(1, L, L, C_z, requires_grad=True)
    pm = torch.ones(1, L, L)
    z_out, _ = torch.ops.ariax_formers.pair_only_fwd(
        z, pm, po_slab, ws, int(ModelKind.ESMFOLD2), po_flags, 1, C_z, 0, 0, 16, 1e-5, True, True
    )
    z_out.sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()

    # Exact CUDA FakeTensor T0 tape sizing metadata matches pf_bwd_plan_tape_from_cfg.
    fz_esm = torch.empty((1, 335, 335, 256), dtype=torch.bfloat16, device="meta")
    assert torch_ops._query_pf_bwd_tape_bytes_meta(
        fz_esm, None, int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU), 24, True
    ) == 24 * 64  # meta device is not cuda
    class _FakeCudaTensor:
        is_cuda = True
        shape = (1, 335, 335, 256)
        def numel(self): return 335 * 335 * 256
    assert torch_ops._query_pf_bwd_tape_bytes_meta(
        _FakeCudaTensor(), None, int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU), 24, True
    ) == 1379020800
    class _FakeCudaZ:
        is_cuda = True
        shape = (1, 384, 384, 128)
        def numel(self): return 384 * 384 * 128
    class _FakeCudaS:
        is_cuda = True
        shape = (1, 384, 384)
        def numel(self): return 384 * 384
    assert torch_ops._query_pf_bwd_tape_bytes_meta(
        _FakeCudaZ(), _FakeCudaS(), int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB), 64, True
    ) == 2434793472
