# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Regression tests for Sprint-1 Core/Engine/Bridge/Build P1 audit fixes.

Covers:
  - P1-01: TriMul unequal-width scratch overlap across all 18,432 (L, C_z, C_mid) combos
  - P1-02: Bit-18 MASK_SEPARABLE_PADDED preserving pair_mask when seq_mask is absent
           and rejecting inconsistent calls with neither mask
  - P1-03: Valid packed offset 0 preserved via kPfNoOffset (UINT64_MAX) sentinel
  - P1-04: V1 packer nulling disabled normalization scales when has_scale == 0
  - P1-05: D_s == 64 APB accepted when H_s * D_s == C_s (e.g. 1024 = 16 * 64)
  - P1-06: MSA_SKIP_LAST_M_UPDATE skipping final-block PWA/MSATrans validation, packing,
           and reference execution
  - P1-10: Prebuilt sidecar manifest discovery resolving core & torch_ext without nvcc/cxx
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import types

import pytest
import torch

from ariax_formers.core.paths import csrc_root
from ariax_formers.jax import build as jax_build
from ariax_formers.torch import build as torch_build
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import ModelKind, OpFlag, pack_ref_slab


from _cuda_mock_helpers import ENGINE_FP32_LAUNCHER_STUBS_BODY, find_cxx


def _find_cxx() -> str:
    return find_cxx()


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _write_cuda_stub_headers(stub_dir: Path) -> None:
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "cuda_runtime.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToDevice = 3 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };
constexpr unsigned int cudaStreamNonBlocking = 1u;
constexpr unsigned int cudaEventDisableTiming = 2u;
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { *v = 132; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) { *e = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) { *p = std::malloc(n); return *p ? cudaSuccess : cudaErrorInvalidValue; }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) {
  std::memset(p, v, n);
  return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
  if (n > 0) std::memcpy(dst, src, n);
  return cudaSuccess;
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
  *s = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
""",
        encoding="utf-8",
    )
    (stub_dir / "cublas_v2.h").write_text(
        """#pragma once
#include <cstddef>
#include "cuda_runtime.h"
typedef void* cublasHandle_t;
enum cublasStatus_t { CUBLAS_STATUS_SUCCESS = 0 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cudaDataType_t { CUDA_R_16BF = 14 };
enum cublasComputeType_t { CUBLAS_COMPUTE_32F = 68 };
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
inline cublasStatus_t cublasCreate(cublasHandle_t*) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasDestroy(cublasHandle_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int,
    const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t, int,
    cublasComputeType_t, cublasGemmAlgo_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int, long long,
    const void*, cudaDataType_t, int, long long, const void*,
    void*, cudaDataType_t, int, long long, int,
    cublasComputeType_t, cublasGemmAlgo_t) { return CUBLAS_STATUS_SUCCESS; }
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_bf16.h").write_text(
        """#pragma once
#include <cstdint>
struct __nv_bfloat16 { uint16_t raw = 0; };
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_fp16.h").write_text(
        """#pragma once
#include <cstdint>
struct __half { uint16_t raw = 0; };
""",
        encoding="utf-8",
    )


def test_p1_01_trimul_unequal_width_scratch_exhaustive():
    """Verify g_b = max(z_b, align256(2*L*C_mid)) covers all 18,432 (L, C_z, C_mid) combos."""
    tm_src = (csrc_root() / "core" / "kernels" / "common" / "trimul_c256_tu.cu").read_text(
        encoding="utf-8"
    )
    eng_src = (csrc_root() / "core" / "engine" / "pairformer_engine.cpp").read_text(
        encoding="utf-8"
    )
    assert "const uint64_t row_b = 2ULL * static_cast<uint64_t>(p.L) * p.C_mid;" in tm_src
    assert "const uint64_t g_b = std::max(z_b, pf_align256(row_b));" in tm_src
    assert "const uint64_t need = z_b + g_b + 3ULL * m_b;" in tm_src
    assert "bf* z_tmp = reinterpret_cast<bf*>(ws);" in tm_src
    assert "std::min<uint64_t>(p.L, std::max<uint64_t>(1ULL, g_b / row_b))" in tm_src
    assert "g_b = std::max(z_b, row_b);" in eng_src
    assert "CheckedOffset::checked_add(z_b, g_b, &tm_ws)" in eng_src

    checked = 0
    for L in range(1, 2049):
        L2 = L * L
        for c_z in (64, 128, 256):
            z_b = _align256(L2 * c_z * 2)
            for c_mid in (64, 128, 256):
                checked += 1
                m_b = _align256(L2 * c_mid * 2)
                row_b = 2 * L * c_mid
                g_b = max(z_b, _align256(row_b))
                alloc_total = z_b + g_b + 3 * m_b
                assert alloc_total >= z_b + g_b + 3 * m_b
                if c_z >= c_mid:
                    assert g_b >= z_b >= m_b
                else:
                    r_chunk = min(L, max(1, g_b // row_b))
                    used_per_buf = r_chunk * row_b
                    assert used_per_buf <= g_b, (L, c_z, c_mid, used_per_buf, g_b)
                    assert used_per_buf <= m_b, (L, c_z, c_mid, used_per_buf, m_b)
    assert checked == 2048 * 3 * 3 == 18432


def test_p1_01_02_03_04_05_06_engine_cuda_stub_driver(tmp_path: Path):
    """Compile pairformer_engine.cpp with TC2_HAS_CUDA=1 against capturing launcher stubs."""
    cxx = _find_cxx()
    core_root = csrc_root() / "core"
    stub_dir = tmp_path / "cuda_stub"
    _write_cuda_stub_headers(stub_dir)

    driver = tmp_path / "test_core_engine.cpp"
    driver.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#include "abi/afm_pairformer_v2_api.h"
#include "abi/tc2_arch_ops.h"
#include "core/tc2_weight_layout.hpp"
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

using namespace ariax_formers::pf;

namespace {

// Capture state for verifying exact pointers passed from engine into launchers.
struct Capture {
  int v1_pack_calls = 0;
  uint8_t v1_tmo_has_in_s = 0, v1_tmo_has_out_s = 0;
  uint8_t v1_tmi_has_in_s = 0, v1_tmi_has_out_s = 0;
  uint8_t v1_tas_has_s = 0, v1_tae_has_s = 0;

  int apb_calls = 0;
  const float* last_apb_ln_s_s = nullptr;
  const float* last_apb_ln_z_s = nullptr;
  const uint8_t* last_apb_seq_mask = nullptr;
  const uint8_t* last_apb_pair_mask = nullptr;

  int trans_calls = 0;
  const float* last_trans_ln_s = nullptr;

  int trimul_calls = 0;
  const uint8_t* last_tm_seq_mask = nullptr;
  const uint8_t* last_tm_pair_mask = nullptr;

  int triattn_calls = 0;
  const uint8_t* last_ta_seq_mask = nullptr;
  const uint8_t* last_ta_pair_mask = nullptr;

  int opm_calls = 0;
  int pwa_calls = 0;
  int msa_trans_calls = 0;
};

Capture g_cap;

inline uint64_t align256(uint64_t x) { return (x + 255ULL) & ~255ULL; }

inline void* alloc256(size_t n) {
  size_t sz = static_cast<size_t>(align256(n == 0 ? 256 : n));
  void* p = nullptr;
  assert(posix_memalign(&p, 256, sz) == 0);
  std::memset(p, 0, sz);
  return p;
}

}  // namespace

extern "C" Tc2Status tc2_trunk_get_arch_ops(uint32_t, const Tc2ArchOps** out_ops) {
  *out_ops = nullptr;
  return TC2_ERR_UNSUPPORTED_ARCH;
}

namespace tc2::trunk {
int32_t launch_mxfp8_fused_opm(int32_t, const MxFp8FusedOpmParams&, int32_t, void*) noexcept {
  return AFM_PF_OK;
}
}  // namespace tc2::trunk

namespace ariax_formers::pf {

int32_t pf_write_slab_header_async(void* slab, const void* hdr, uint64_t bytes, cudaStream_t) noexcept {
  std::memcpy(slab, hdr, static_cast<size_t>(bytes));
  return AFM_PF_OK;
}

int32_t pf_trimul_pack_launch(
    uint32_t, uint32_t, uint8_t, uint8_t,
    const AfmPfTriMulRaw&, uint8_t*, const PfTriMulOffsets&, cudaStream_t) noexcept {
  return AFM_PF_OK;
}

int32_t pf_triattn_pack_launch(
    uint32_t, uint32_t, uint32_t, uint8_t,
    const AfmPfTriAttnRaw&, uint8_t*, const PfTriAttnOffsets&, cudaStream_t) noexcept {
  return AFM_PF_OK;
}

int32_t pf_pack_v1_pair_c128_launch(
    uint32_t, uint8_t,
    const AfmPfTriMulRaw& tm_out, const AfmPfTriMulRaw& tm_in,
    const AfmPfTriAttnRaw& ta_start, const AfmPfTriAttnRaw& ta_end,
    uint8_t*, uint64_t, cudaStream_t) noexcept {
  g_cap.v1_pack_calls += 1;
  g_cap.v1_tmo_has_in_s = tm_out.ln_in_scale ? 1u : 0u;
  g_cap.v1_tmo_has_out_s = tm_out.ln_out_scale ? 1u : 0u;
  g_cap.v1_tmi_has_in_s = tm_in.ln_in_scale ? 1u : 0u;
  g_cap.v1_tmi_has_out_s = tm_in.ln_out_scale ? 1u : 0u;
  g_cap.v1_tas_has_s = ta_start.ln_scale ? 1u : 0u;
  g_cap.v1_tae_has_s = ta_end.ln_scale ? 1u : 0u;
  return AFM_PF_OK;
}

int32_t pf_trimul_fwd_launch(
    const PfTriMulParams&, const void*, void*,
    const uint8_t* seq_mask, const uint8_t* pair_mask,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_cap.trimul_calls += 1;
  g_cap.last_tm_seq_mask = seq_mask;
  g_cap.last_tm_pair_mask = pair_mask;
  return AFM_PF_OK;
}

int32_t pf_triattn_fwd_launch(
    const PfTriAttnParams&, const void*, void*,
    const uint8_t* seq_mask, const uint8_t* pair_mask,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_cap.triattn_calls += 1;
  g_cap.last_ta_seq_mask = seq_mask;
  g_cap.last_ta_pair_mask = pair_mask;
  return AFM_PF_OK;
}

int32_t pf_trans_fwd_launch(
    const PfTransParams& p, const void*, const void*, void*, float*,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_cap.trans_calls += 1;
  g_cap.last_trans_ln_s = p.ln_s;
  if (p.num_tokens == 32ULL) {
    g_cap.msa_trans_calls += 1;
  }
  return AFM_PF_OK;
}

int32_t pf_trans_bwd_launch(
    const PfTransParams&, const void*, const float*, const void*, void*,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  return AFM_PF_OK;
}

int32_t pf_norm_rows_launch(
    const void*, void*, float*, uint64_t, uint32_t, uint8_t, uint8_t, uint8_t,
    const float*, const float*, float, cudaStream_t) noexcept {
  return AFM_PF_OK;
}

int32_t pf_adaln_launch(
    const void*, const void*, void*, void*, const float*, const void*, const float*, const void*,
    uint64_t, uint32_t, float, void*, void*, cublasHandle_t, cudaStream_t) noexcept {
  return AFM_PF_OK;
}

int32_t pf_diff_multisample_apb_attn_launch(
    const PfDiffAttnParams&, const void*, const void*, const void*, const void*, const void*,
    const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_diff_precompute_all_biases_e4m3_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, uint8_t*, float*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_transpose_llh_to_hll_launch(const void*, void*, uint64_t, uint64_t, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_bf16_bias_to_e4m3_launch(const void*, uint8_t*, float*, uint32_t, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_multisample_apb_attn_v2_launch(const PfDiffAttnV2Params&, const void*, const void*, const void*, const void*, const float*, const void*, const float*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_launch(uint64_t, uint32_t, float, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_2site_launch(uint64_t, uint32_t, float, float, const void*, const float*, const void*, const void*, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_norm_modulate_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_norm_modulate_v2_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_outproj_gated_res_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_outproj_gated_res_v2_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_cublas_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_save_tcll_launch(const PfTriMulParams&, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_ctr_only_launch(const PfTriMulParams& p, const void*, void*, uint32_t* out_np, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { if (out_np) *out_np = p.L; return AFM_PF_OK; }
int32_t pf_trimul_fwd_from_ab_launch(const PfTriMulParams&, const void*, const void*, const void*, uint32_t, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_with_saved_tcll_launch(const PfTriMulParams&, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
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

int32_t pf_trimul_bwd_launch(
    const PfTriMulParams&, const void*, const void*, void*,
    const uint8_t*, const uint8_t*, uint8_t,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  return AFM_PF_OK;
}

int32_t pf_trans_swiglu_bwd_launch(
    const PfTransParams&, const void*, const void*, const float*,
    const void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  return AFM_PF_OK;
}

int32_t pf_triattn_bwd_zero_atomic_launch(
    const PfTriAttnParams&, const void*, const void*, void*,
    const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  return AFM_PF_OK;
}

int32_t pf_single_apb_bwd_launch(
    const PfSingleApbParams&, const void*, const void*, const void*, const void*, const void*,
    void*, void*, void*, void*, const uint8_t*, const uint8_t*,
    const void*, const void*, const float*, uint8_t, uint8_t,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  return AFM_PF_OK;
}

int32_t pf_gated_residual_launch(
    const void*, const void*, const float*, const void*, const float*,
    void*, uint64_t, uint32_t, cudaStream_t) noexcept {
  return AFM_PF_OK;
}

int32_t pf_single_apb_fwd_launch(
    const PfSingleApbParams& p, const void*, const void*, const void*, const void*, void*,
    const uint8_t* seq_mask, const uint8_t* pair_mask,
    float*, void*, void*, void*, float*,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_cap.apb_calls += 1;
  g_cap.last_apb_ln_s_s = p.ln_s_s;
  g_cap.last_apb_ln_z_s = p.ln_z_s;
  g_cap.last_apb_seq_mask = seq_mask;
  g_cap.last_apb_pair_mask = pair_mask;
  return AFM_PF_OK;
}

int32_t pf_opm_fwd_launch(
    const PfOpmParams&, const void*, const void*, void*,
    const uint8_t*, const uint8_t*, const uint8_t*, const float*,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_cap.opm_calls += 1;
  return AFM_PF_OK;
}

int32_t pf_msa_pwa_fwd_launch(
    const PfMsaPwaParams&, const void*, const void*, void*,
    const uint8_t*, const uint8_t*,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_cap.pwa_calls += 1;
  return AFM_PF_OK;
}

int32_t pf_msa_pwa_fused_v2_launch(
    const PfMsaPwaParams&, const void*, const void*, void*,
    const uint8_t*, const uint8_t*,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_cap.pwa_calls += 1;
  return AFM_PF_OK;
}

namespace megafuse {
int32_t launch_seam1_tm_out_k3_to_tm_in_k1(int32_t, const Seam1LaunchParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_pair_trans_wide_sm120a(int32_t, const PairTransWideParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_seam25_swiglu_dual_emit(int32_t, const Seam25LaunchParams&, int32_t, void*) noexcept {
  return AFM_PF_OK;
}
}  // namespace megafuse

namespace mxfp8 {
int32_t launch_pack_bf16_to_mxfp8_hbm(int32_t, const void*, uint8_t*, uint8_t*, uint64_t, int32_t, void*) noexcept {
  return AFM_PF_OK;
}
int32_t launch_mxfp8_pair_swiglu(int32_t, int32_t, const MxFp8PairSwiGluParams&, int32_t, void*) noexcept {
  return AFM_PF_OK;
}
int32_t launch_mxfp8_diff_ffw_swiglu_ws(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, uint64_t, void*, uint64_t, int32_t, void*) noexcept {
  return AFM_PF_OK;
}
int32_t launch_mxfp8_trimul_k1_producer(int32_t, int32_t, int32_t, const MxFp8TriMulK1Params&, int32_t, void*) noexcept {
  return AFM_PF_OK;
}
int32_t launch_mxfp8_trimul_contraction(int32_t, int32_t, const MxFp8TriMulCtrParams&, int32_t, void*) noexcept {
  return AFM_PF_OK;
}
}  // namespace mxfp8

}  // namespace ariax_formers::pf

static AfmPfConfig base_pair_cfg(uint32_t L = 4, uint32_t cz = 64, uint32_t cmid = 256) {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(AfmPfConfig);
  c.arch_id = 120u;
  c.model_kind = AFM_PF_MODEL_BOLTZ2;
  c.num_blocks = 1u;
  c.L = L;
  c.B_samples = 1u;
  c.C_z = cz;
  c.C_z_mid = cmid;
  c.trans_factor = 4u;
  c.op_flags = AFM_PF_OP_TRANS_SWIGLU;
  c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  c.norm_single = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  c.norm_msa = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  return c;
}

int main() {
  void* cublas_ws = alloc256(AFM_PF_CUBLAS_WS_BYTES);
  std::vector<float> dummy_f(4096, 2.5f);
  std::vector<uint16_t> dummy_b(65536, 0x3c00u);
  uint8_t dummy_seq[16] = {1, 0, 1, 0};
  uint8_t dummy_pair[256] = {1, 0, 0, 0};

  // --- P1-01: Engine fwd_scratch_bytes reflects g_b = max(z_b, align256(2*L*C_mid)) ---
  {
    const uint32_t Ls[] = {1u, 1u, 2u, 3u};
    const uint32_t Czs[] = {64u, 128u, 64u, 64u};
    const uint32_t expected_need_extra[] = {512u, 512u, 1024u, 1536u};
    for (int i = 0; i < 4; ++i) {
      AfmPfConfig c = base_pair_cfg(Ls[i], Czs[i], 256u);
      c.H_tri = 4u;
      c.D_tri = 16u;
      if (Czs[i] == 128u) {
        c.D_tri = 32u;
      }
      AfmPfSizes sz{};
      assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
      const uint64_t L2 = static_cast<uint64_t>(Ls[i]) * Ls[i];
      const uint64_t z_b = align256(L2 * Czs[i] * 2ULL);
      const uint64_t m_b = align256(L2 * 256u * 2ULL);
      const uint64_t min_tm_total = 2ULL * z_b + 2ULL * z_b + z_b + expected_need_extra[i] + 3ULL * m_b;
      assert(sz.fwd_scratch_bytes >= min_tm_total);
    }
  }

  // --- P1-02: MASK_SEPARABLE_PADDED without seq_mask ---
  {
    AfmPfConfig c = base_pair_cfg(4u, 64u, 64u);
    c.H_tri = 4u;
    c.D_tri = 16u;
    c.op_flags |= AFM_PF_OP_MASK_SEPARABLE_PADDED;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    void* slab = alloc256(sz.slab_bytes);
    void* scratch = alloc256(sz.fwd_scratch_bytes);
    void* z_in = alloc256(4 * 4 * 64 * 2);
    void* z_out = alloc256(4 * 4 * 64 * 2);

    // 1) Pure helper: seq_mask == nullptr MUST NOT drop pair_mask_2d!
    PairMaskResolution pm = pf_resolve_pair_masks(c.op_flags, nullptr, dummy_pair);
    assert(pm.eff_seq_mask == nullptr && pm.eff_pair_mask == dummy_pair);
    PfBlockLayout blk{};
    assert(pf_compute_layout(c, &blk, &sz) == AFM_PF_OK);
    PfPairRouteDecision d = pf_decide_pair_route(c, blk, pm);
    assert(!d.use_v1 && (d.fallback_reason & AFM_PF_FALLBACK_HAS_PAIR_MASK_2D) != 0u);

    // 2) Neither mask provided -> AFM_PF_ERR_INVALID_ARG!
    AfmPfPairformerFwdArgs args{};
    args.struct_bytes = sizeof(args);
    args.cfg = c;
    args.z_in = z_in;
    args.z_out = z_out;
    args.seq_mask_u8 = nullptr;
    args.pair_mask_2d_u8 = nullptr;
    args.slab = slab;
    args.slab_bytes = sz.slab_bytes;
    args.scratch = scratch;
    args.scratch_bytes = sz.fwd_scratch_bytes;
    args.cublas_ws = cublas_ws;
    args.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_fwd(&args, nullptr) == AFM_PF_ERR_INVALID_ARG);

    // 3) Pair mask only -> accepted and preserved all the way to TriMul & TriAttn!
    g_cap = Capture{};
    args.pair_mask_2d_u8 = dummy_pair;
    assert(afm_pf_pairformer_fwd(&args, nullptr) == AFM_PF_OK);
    assert(g_cap.trimul_calls == 2 && g_cap.last_tm_pair_mask == dummy_pair);
    assert(g_cap.triattn_calls == 2 && g_cap.last_ta_pair_mask == dummy_pair);

    // 4) Pairformer bwd with neither mask -> AFM_PF_ERR_INVALID_ARG!
    AfmPfPairformerBwdArgs bargs{};
    bargs.struct_bytes = sizeof(bargs);
    bargs.cfg = c;
    bargs.dz_out = z_out;
    bargs.dz_in = z_in;
    bargs.slab = slab;
    bargs.slab_bytes = sz.slab_bytes;
    bargs.scratch = scratch;
    bargs.scratch_bytes = sz.fwd_scratch_bytes;
    bargs.cublas_ws = cublas_ws;
    bargs.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_bwd(&bargs, nullptr) == AFM_PF_ERR_INVALID_ARG);

    // 5) MSA module with neither mask -> AFM_PF_ERR_INVALID_ARG!
    AfmPfConfig mc = base_pair_cfg(4u, 64u, 64u);
    mc.model_kind = AFM_PF_MODEL_MSA_PAIRFORMER;
    mc.N_msa = 2u;
    mc.C_m = 64u;
    mc.H_tri = 4u;
    mc.D_tri = 16u;
    mc.H_m = 8u;
    mc.D_m = 8u;
    mc.op_flags |= AFM_PF_OP_MASK_SEPARABLE_PADDED;
    AfmPfSizes msz{};
    assert(afm_pf_query_sizes(&mc, &msz) == AFM_PF_OK);
    void* mslab = alloc256(msz.slab_bytes);
    void* mscr = alloc256(msz.fwd_scratch_bytes);
    void* m_in = alloc256(2 * 4 * 64 * 2);
    AfmPfMsaModuleFwdArgs margs{};
    margs.struct_bytes = sizeof(margs);
    margs.cfg = mc;
    margs.m_in = m_in;
    margs.z_in = z_in;
    margs.z_out = z_out;
    margs.slab = mslab;
    margs.slab_bytes = msz.slab_bytes;
    margs.scratch = mscr;
    margs.scratch_bytes = msz.fwd_scratch_bytes;
    margs.cublas_ws = cublas_ws;
    margs.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_msa_module_fwd(&margs, nullptr) == AFM_PF_ERR_INVALID_ARG);

    std::free(mslab); std::free(mscr); std::free(m_in);
    std::free(slab); std::free(scratch); std::free(z_in); std::free(z_out);
  }

  // --- P1-03: Offset 0 preserved for all three cases ---
  {
    // Case A: Diffusion AdaLN with raw pair -> ln_z_s at offset 0.
    AfmPfConfig dc{};
    dc.struct_bytes = sizeof(dc);
    dc.arch_id = 120u;
    dc.model_kind = AFM_PF_MODEL_DIFFUSION;
    dc.num_blocks = 1u;
    dc.L = 4u;
    dc.B_samples = 1u;
    dc.C_z = 64u;
    dc.C_s = 384u;
    dc.H_s = 16u;
    dc.D_s = 24u;
    dc.trans_factor = 4u;
    dc.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN;
    dc.ln_eps_f32 = 1e-5f;
    dc.norm_pair = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
    dc.norm_single = {AFM_PF_NORM_LN, 0u, 0u, 1u, 1e-5f};
    dc.norm_msa = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
    PfBlockLayout dblk{};
    AfmPfSizes dsz{};
    assert(pf_compute_layout(dc, &dblk, &dsz) == AFM_PF_OK);
    assert(dblk.single_apb.ln_s_s == kPfNoOffset);
    assert(dblk.single_apb.ln_z_s == 0ULL);

    void* slab = alloc256(dsz.slab_bytes);
    void* scratch = alloc256(dsz.fwd_scratch_bytes);
    void* a_in = alloc256(4 * 384 * 2);
    void* a_out = alloc256(4 * 384 * 2);
    void* s_cond = alloc256(4 * 384 * 2);
    void* z_in = alloc256(4 * 4 * 64 * 2);
    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da);
    da.cfg = dc;
    da.a_in = a_in; da.a_out = a_out; da.s_cond = s_cond; da.z_in = z_in;
    da.slab = slab; da.slab_bytes = dsz.slab_bytes;
    da.scratch = scratch; da.scratch_bytes = dsz.fwd_scratch_bytes;
    da.cublas_ws = cublas_ws; da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    g_cap = Capture{};
    assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_cap.apb_calls == 1);
    assert(g_cap.last_apb_ln_s_s == nullptr);
    assert(g_cap.last_apb_ln_z_s == reinterpret_cast<const float*>(static_cast<uint8_t*>(slab) + dblk.data_offset));
    std::free(slab); std::free(scratch); std::free(a_in); std::free(a_out); std::free(s_cond); std::free(z_in);

    // Case B: Diffusion non-AdaLN -> ln_s_s at offset 0.
    dc.op_flags = AFM_PF_OP_TRANS_SWIGLU;
    dc.norm_single = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
    assert(pf_compute_layout(dc, &dblk, &dsz) == AFM_PF_OK);
    assert(dblk.single_apb.ln_s_s == 0ULL);
    slab = alloc256(dsz.slab_bytes);
    scratch = alloc256(dsz.fwd_scratch_bytes);
    a_in = alloc256(4 * 384 * 2);
    a_out = alloc256(4 * 384 * 2);
    s_cond = alloc256(4 * 384 * 2);
    z_in = alloc256(4 * 4 * 64 * 2);
    da = AfmPfDiffFwdArgs{};
    da.struct_bytes = sizeof(da);
    da.cfg = dc;
    da.a_in = a_in; da.a_out = a_out; da.s_cond = s_cond; da.z_in = z_in;
    da.slab = slab; da.slab_bytes = dsz.slab_bytes;
    da.scratch = scratch; da.scratch_bytes = dsz.fwd_scratch_bytes;
    da.cublas_ws = cublas_ws; da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    g_cap = Capture{};
    assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_cap.apb_calls == 1);
    assert(g_cap.last_apb_ln_s_s == reinterpret_cast<const float*>(static_cast<uint8_t*>(slab) + dblk.data_offset));
    std::free(slab); std::free(scratch); std::free(a_in); std::free(a_out); std::free(s_cond); std::free(z_in);

    // Case C: Pair-only skipping both TriMul and TriAttn -> tz.ln_s at offset 0.
    AfmPfConfig pc = base_pair_cfg(4u, 64u, 0u);
    pc.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SKIP_TRIMUL | AFM_PF_OP_SKIP_TRIATTN;
    PfBlockLayout pblk{};
    AfmPfSizes psz{};
    assert(pf_compute_layout(pc, &pblk, &psz) == AFM_PF_OK);
    assert(pblk.pair_trans.ln_s == 0ULL);
    slab = alloc256(psz.slab_bytes);
    scratch = alloc256(psz.fwd_scratch_bytes);
    z_in = alloc256(4 * 4 * 64 * 2);
    void* z_out = alloc256(4 * 4 * 64 * 2);
    AfmPfPairformerFwdArgs pa{};
    pa.struct_bytes = sizeof(pa);
    pa.cfg = pc;
    pa.z_in = z_in; pa.z_out = z_out;
    pa.slab = slab; pa.slab_bytes = psz.slab_bytes;
    pa.scratch = scratch; pa.scratch_bytes = psz.fwd_scratch_bytes;
    pa.cublas_ws = cublas_ws; pa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    g_cap = Capture{};
    assert(afm_pf_pairformer_fwd(&pa, nullptr) == AFM_PF_OK);
    assert(g_cap.trans_calls == 1);
    assert(g_cap.last_trans_ln_s == reinterpret_cast<const float*>(static_cast<uint8_t*>(slab) + pblk.data_offset));
    std::free(slab); std::free(scratch); std::free(z_in); std::free(z_out);
  }

  // --- P1-04: V1 packer nulls disabled ln scales when has_scale == 0 ---
  {
    AfmPfConfig c = base_pair_cfg(128u, 128u, 128u);
    c.H_tri = 4u;
    c.D_tri = 32u;
    c.norm_pair = {AFM_PF_NORM_LN, 0u, 0u, 0u, 1e-5f};
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    void* slab = alloc256(sz.slab_bytes);

    AfmPfPackBlockArgs pk{};
    pk.struct_bytes = sizeof(pk);
    pk.cfg = c;
    pk.blk_idx = 0u;
    pk.out_slab = slab;
    pk.out_slab_bytes = sz.slab_bytes;
    auto fill_tm = [&](AfmPfTriMulRaw& tm) {
      tm.ln_in_scale = dummy_f.data();
      tm.ln_out_scale = dummy_f.data();
      tm.left_p_w = dummy_b.data();
      tm.left_g_w = dummy_b.data();
      tm.right_p_w = dummy_b.data();
      tm.right_g_w = dummy_b.data();
      tm.out_p_w = dummy_b.data();
      tm.out_g_w = dummy_b.data();
    };
    auto fill_ta = [&](AfmPfTriAttnRaw& ta) {
      ta.ln_scale = dummy_f.data();
      ta.q_w = dummy_b.data();
      ta.k_w = dummy_b.data();
      ta.v_w = dummy_b.data();
      ta.g_w = dummy_b.data();
      ta.b_w = dummy_b.data();
      ta.o_w = dummy_b.data();
    };
    fill_tm(pk.tm_out);
    fill_tm(pk.tm_in);
    fill_ta(pk.ta_start);
    fill_ta(pk.ta_end);
    pk.pair_trans.w_a = dummy_b.data();
    pk.pair_trans.w_b = dummy_b.data();
    pk.pair_trans.w_out = dummy_b.data();
    g_cap = Capture{};
    assert(afm_pf_pack_block_weights(&pk, nullptr) == AFM_PF_OK);
    assert(g_cap.v1_pack_calls == 1);
    assert(g_cap.v1_tmo_has_in_s == 0u && g_cap.v1_tmo_has_out_s == 0u);
    assert(g_cap.v1_tmi_has_in_s == 0u && g_cap.v1_tmi_has_out_s == 0u);
    assert(g_cap.v1_tas_has_s == 0u && g_cap.v1_tae_has_s == 0u);
    std::free(slab);
  }

  // --- P1-05: D_s == 64 accepted when H_s * D_s == C_s ---
  {
    AfmPfConfig c = base_pair_cfg(64u, 128u, 128u);
    c.H_tri = 4u;
    c.D_tri = 32u;
    c.C_s = 1024u;
    c.H_s = 16u;
    c.D_s = 64u;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    // Product mismatch still rejected.
    c.H_s = 8u;
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_INVALID_ARG);
  }

  // --- P1-06: MSA_SKIP_LAST_M_UPDATE allows null final-block PWA/MSATrans ---
  {
    AfmPfConfig mc = base_pair_cfg(8u, 64u, 64u);
    mc.model_kind = AFM_PF_MODEL_MSA_PAIRFORMER;
    mc.num_blocks = 2u;
    mc.N_msa = 4u;
    mc.C_m = 64u;
    mc.H_tri = 4u;
    mc.D_tri = 16u;
    mc.H_m = 8u;
    mc.D_m = 8u;
    mc.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE;
    AfmPfSizes msz{};
    assert(afm_pf_query_sizes(&mc, &msz) == AFM_PF_OK);
    void* slab = alloc256(msz.slab_bytes);

    auto make_msa_pk = [&](uint32_t blk_idx, bool with_m_update) {
      AfmPfPackBlockArgs pk{};
      pk.struct_bytes = sizeof(pk);
      pk.cfg = mc;
      pk.blk_idx = blk_idx;
      pk.out_slab = slab;
      pk.out_slab_bytes = msz.slab_bytes;
      auto fill_tm = [&](AfmPfTriMulRaw& tm) {
        tm.ln_in_scale = dummy_f.data(); tm.ln_out_scale = dummy_f.data();
        tm.left_p_w = dummy_b.data(); tm.left_g_w = dummy_b.data();
        tm.right_p_w = dummy_b.data(); tm.right_g_w = dummy_b.data();
        tm.out_p_w = dummy_b.data(); tm.out_g_w = dummy_b.data();
      };
      auto fill_ta = [&](AfmPfTriAttnRaw& ta) {
        ta.ln_scale = dummy_f.data();
        ta.q_w = dummy_b.data(); ta.k_w = dummy_b.data(); ta.v_w = dummy_b.data();
        ta.g_w = dummy_b.data(); ta.b_w = dummy_b.data(); ta.o_w = dummy_b.data();
      };
      fill_tm(pk.tm_out); fill_tm(pk.tm_in);
      fill_ta(pk.ta_start); fill_ta(pk.ta_end);
      pk.pair_trans.ln_scale = dummy_f.data();
      pk.pair_trans.w_a = dummy_b.data(); pk.pair_trans.w_b = dummy_b.data(); pk.pair_trans.w_out = dummy_b.data();
      pk.msa_opm.ln_scale = dummy_f.data();
      pk.msa_opm.left_w = dummy_b.data(); pk.msa_opm.right_w = dummy_b.data(); pk.msa_opm.out_w = dummy_b.data();
      if (with_m_update) {
        pk.msa_pwa.ln_m_scale = dummy_f.data(); pk.msa_pwa.ln_z_scale = dummy_f.data();
        pk.msa_pwa.z_proj_w = dummy_b.data(); pk.msa_pwa.v_w = dummy_b.data();
        pk.msa_pwa.g_w = dummy_b.data(); pk.msa_pwa.o_w = dummy_b.data();
        pk.msa_trans.ln_scale = dummy_f.data();
        pk.msa_trans.w_a = dummy_b.data(); pk.msa_trans.w_b = dummy_b.data(); pk.msa_trans.w_out = dummy_b.data();
      }
      return pk;
    };

    // Block 0 (non-final) STILL requires PWA/MSATrans.
    AfmPfPackBlockArgs pk0_bad = make_msa_pk(0u, false);
    assert(afm_pf_pack_block_weights(&pk0_bad, nullptr) == AFM_PF_ERR_INVALID_ARG);
    AfmPfPackBlockArgs pk0_ok = make_msa_pk(0u, true);
    assert(afm_pf_pack_block_weights(&pk0_ok, nullptr) == AFM_PF_OK);

    // Block 1 (final) accepts null PWA/MSATrans cleanly!
    AfmPfPackBlockArgs pk1_ok = make_msa_pk(1u, false);
    assert(afm_pf_pack_block_weights(&pk1_ok, nullptr) == AFM_PF_OK);

    // Block 1 still requires OPM weights!
    AfmPfPackBlockArgs pk1_bad_opm = make_msa_pk(1u, false);
    pk1_bad_opm.msa_opm.out_w = nullptr;
    assert(afm_pf_pack_block_weights(&pk1_bad_opm, nullptr) == AFM_PF_ERR_INVALID_ARG);

    // Forward executes OPM on both blocks, PWA/MSATrans on block 0 ONLY.
    void* m_in = alloc256(4 * 8 * 64 * 2);
    void* z_in = alloc256(8 * 8 * 64 * 2);
    void* z_out = alloc256(8 * 8 * 64 * 2);
    void* scr = alloc256(msz.fwd_scratch_bytes);
    AfmPfMsaModuleFwdArgs margs{};
    margs.struct_bytes = sizeof(margs);
    margs.cfg = mc;
    margs.m_in = m_in; margs.z_in = z_in; margs.z_out = z_out;
    margs.seq_mask_u8 = dummy_seq;
    margs.slab = slab; margs.slab_bytes = msz.slab_bytes;
    margs.scratch = scr; margs.scratch_bytes = msz.fwd_scratch_bytes;
    margs.cublas_ws = cublas_ws; margs.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    g_cap = Capture{};
    assert(afm_pf_msa_module_fwd(&margs, nullptr) == AFM_PF_OK);
    assert(g_cap.opm_calls == 2);
    assert(g_cap.pwa_calls == 1);
    assert(g_cap.msa_trans_calls == 1);

    std::free(m_in); std::free(z_in); std::free(z_out); std::free(scr); std::free(slab);
  }

  std::free(cublas_ws);
  std::cout << "OK\n";
  return 0;
}
""",
        encoding="utf-8",
    )

    exe = tmp_path / "test_core_engine"
    subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DTC2_HAS_CUDA=1",
            f"-I{stub_dir}",
            f"-I{core_root}",
            str(driver),
            str(core_root / "core" / "afm_pairformer_api.cpp"),
            str(core_root / "engine" / "pairformer_engine.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"


def test_p1_02_ops_and_bridge_never_drop_pair_mask_without_seq_mask(monkeypatch: pytest.MonkeyPatch):
    c_z, c_z_mid, h_tri, d_tri, L = 16, 8, 2, 8, 4
    w = {
        "b0.tz.ln.w": torch.ones(c_z),
        "b0.tz.ln.b": torch.zeros(c_z),
        "b0.tz.a.w": torch.randn(c_z * 4, c_z) * 0.1,
        "b0.tz.b.w": torch.randn(c_z * 4, c_z) * 0.1,
        "b0.tz.o.w": torch.randn(c_z, c_z * 4) * 0.1,
    }
    base_flags = int(OpFlag.TRANS_SWIGLU | OpFlag.SKIP_TRIMUL | OpFlag.SKIP_TRIATTN)
    slab = pack_ref_slab(w, model_kind=int(ModelKind.ESMFOLD2), op_flags=base_flags, n_blocks=1)
    ws = torch.zeros((256,), dtype=torch.uint8)
    z = torch.randn(1, L, L, c_z)
    pm = torch.ones(1, L, L)
    pm[:, 2:, :] = 0.0
    pm[:, :, 2:] = 0.0

    # Pure helper: without seq_mask, pair_mask MUST be retained even with bit 18 set.
    sm_out, pm_out = torch_ops._strip_redundant_masks_for_cuda(
        None, pm, base_flags | int(OpFlag.MASK_SEPARABLE_PADDED), torch.device("cpu")
    )
    assert sm_out is None and pm_out is pm
    empty_sm = torch.empty((0,), dtype=torch.uint8)
    sm_out2, pm_out2 = torch_ops._strip_redundant_masks_for_cuda(
        empty_sm, pm, base_flags | int(OpFlag.MASK_SEPARABLE_PADDED), torch.device("cpu")
    )
    assert sm_out2 is empty_sm and pm_out2 is pm

    # pair_only_fwd & msa_module_fwd clear bit 18 and preserve pair_mask to the bridge.
    seen_pair_only: list[tuple[torch.Tensor, int]] = []
    seen_msa: list[tuple[torch.Tensor, int]] = []
    fake_ext = types.SimpleNamespace(
        afm_torch_has_cuda=lambda: 1,
        afm_torch_pair_only_fwd=lambda *args: (
            seen_pair_only.append((args[1], int(args[5]))),
            (args[0].clone(), torch.empty((0,), dtype=torch.uint8)),
        )[1],
        afm_torch_msa_module_fwd=lambda *args: (
            seen_msa.append((args[3], int(args[7]))),
            (args[0].clone(), args[1].clone(), torch.empty((0,), dtype=torch.uint8)),
        )[1],
    )
    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: fake_ext)

    torch.ops.ariax_formers.pair_only_fwd(
        z, pm, slab, ws, int(ModelKind.ESMFOLD2),
        base_flags | int(OpFlag.MASK_SEPARABLE_PADDED),
        1, c_z_mid, h_tri, d_tri, c_z * 4, 1e-5, True, False,
    )
    assert len(seen_pair_only) == 1
    assert seen_pair_only[0][0] is pm
    assert (seen_pair_only[0][1] & int(OpFlag.MASK_SEPARABLE_PADDED)) == 0

    m = torch.randn(1, 2, L, 8)
    mm = torch.ones(1, 2, L)
    torch.ops.ariax_formers.msa_module_fwd(
        m, z, mm, pm, slab, ws, int(ModelKind.MSA_PAIRFORMER),
        base_flags | int(OpFlag.MASK_SEPARABLE_PADDED),
        1, c_z_mid, 32, h_tri, d_tri, 8, 8, c_z * 4, 32, 1e-5, 1e-3, True, False,
    )
    assert len(seen_msa) == 1
    assert seen_msa[0][0] is pm
    assert (seen_msa[0][1] & int(OpFlag.MASK_SEPARABLE_PADDED)) == 0

    # Static check on afm_torch_bridge.cpp guards.
    bridge_src = (csrc_root() / "torch_ext" / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    assert "(mask_all_valid || (mask_sep_padded && has_seq_mask))" in bridge_src
    assert bridge_src.count("AFM_PF_OP_MASK_SEPARABLE_PADDED);\n") >= 2


def test_p1_06_msa_ref_honors_skip_last_m_update_even_with_weights():
    torch.manual_seed(11)
    L, n_msa, c_z, c_mid, c_m, h_tri, d_tri, h_m, d_m = 4, 3, 8, 8, 8, 2, 4, 2, 4
    w: dict[str, torch.Tensor] = {}
    for b in range(2):
        p = f"b{b}"
        w[f"{p}.opm.ln.w"] = torch.ones(c_m)
        w[f"{p}.opm.a.w"] = torch.randn(4, c_m) * 0.2
        w[f"{p}.opm.b.w"] = torch.randn(4, c_m) * 0.2
        w[f"{p}.opm.o.w"] = torch.randn(c_z, 16) * 0.2
        w[f"{p}.pwa.ln_m.w"] = torch.ones(c_m)
        w[f"{p}.pwa.ln_z.w"] = torch.ones(c_z)
        w[f"{p}.pwa.b.w"] = torch.randn(h_m, c_z) * 0.2
        w[f"{p}.pwa.v.w"] = torch.randn(h_m * d_m, c_m) * 0.2
        w[f"{p}.pwa.g.w"] = torch.randn(h_m * d_m, c_m) * 0.2
        w[f"{p}.pwa.o.w"] = torch.randn(c_m, h_m * d_m) * 0.2
        w[f"{p}.tm.ln.w"] = torch.ones(c_m)
        w[f"{p}.tm.a.w"] = torch.randn(c_m * 2, c_m) * 0.2
        w[f"{p}.tm.b.w"] = torch.randn(c_m * 2, c_m) * 0.2
        w[f"{p}.tm.o.w"] = torch.randn(c_m, c_m * 2) * 0.2
        for tm in ("tm_out", "tm_in"):
            w[f"{p}.{tm}.ln_in.w"] = torch.ones(c_z)
            w[f"{p}.{tm}.ln_out.w"] = torch.ones(c_mid)
            for k in ("pa", "ga", "pb", "gb"):
                w[f"{p}.{tm}.{k}.w"] = torch.randn(c_mid, c_z) * 0.1
            w[f"{p}.{tm}.o.w"] = torch.randn(c_z, c_mid) * 0.1
            w[f"{p}.{tm}.go.w"] = torch.randn(c_z, c_z) * 0.1
        for ta in ("ta_start", "ta_end"):
            w[f"{p}.{ta}.ln.w"] = torch.ones(c_z)
            for k in ("q", "k", "v", "g"):
                w[f"{p}.{ta}.{k}.w"] = torch.randn(c_z, c_z) * 0.1
            w[f"{p}.{ta}.b.w"] = torch.randn(h_tri, c_z) * 0.1
            w[f"{p}.{ta}.o.w"] = torch.randn(c_z, c_z) * 0.1
        w[f"{p}.tz.ln.w"] = torch.ones(c_z)
        w[f"{p}.tz.a.w"] = torch.randn(c_z * 2, c_z) * 0.1
        w[f"{p}.tz.b.w"] = torch.randn(c_z * 2, c_z) * 0.1
        w[f"{p}.tz.o.w"] = torch.randn(c_z, c_z * 2) * 0.1

    m = torch.randn(1, n_msa, L, c_m)
    z = torch.randn(1, L, L, c_z)
    mm = torch.ones(1, n_msa, L)
    pm = torch.ones(1, L, L)
    flags_skip = int(OpFlag.TRANS_SWIGLU | OpFlag.MSA_SKIP_LAST_M_UPDATE)

    # Compare full dict with skip flag vs dict with final-block PWA/MSATrans omitted.
    w_no_last = {k: v for k, v in w.items() if not k.startswith(("b1.pwa.", "b1.tm."))}
    m_with_all, z_with_all = torch_ops._run_msa_module_ref(
        m, z, mm, pm, w,
        op_flags=flags_skip, n_blocks=2, h_tri=h_tri, d_tri=d_tri,
        h_msa=h_m, d_msa=d_m, eps_norm=1e-5, opm_eps=1e-3, norm_has_offset=False,
    )
    m_no_last, z_no_last = torch_ops._run_msa_module_ref(
        m, z, mm, pm, w_no_last,
        op_flags=flags_skip, n_blocks=2, h_tri=h_tri, d_tri=d_tri,
        h_msa=h_m, d_msa=d_m, eps_norm=1e-5, opm_eps=1e-3, norm_has_offset=False,
    )
    torch.testing.assert_close(m_with_all, m_no_last, atol=0.0, rtol=0.0)
    torch.testing.assert_close(z_with_all, z_no_last, atol=0.0, rtol=0.0)

    # Without the skip flag, final-block m output differs!
    m_unskipped, _ = torch_ops._run_msa_module_ref(
        m, z, mm, pm, w,
        op_flags=int(OpFlag.TRANS_SWIGLU), n_blocks=2, h_tri=h_tri, d_tri=d_tri,
        h_msa=h_m, d_msa=d_m, eps_norm=1e-5, opm_eps=1e-3, norm_has_offset=False,
    )
    assert not torch.allclose(m_with_all, m_unskipped, atol=1e-4)


def test_p1_10_manifest_discovery_without_nvcc_or_cxx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.delenv("AFM_CORE_SO", raising=False)
    monkeypatch.delenv("AFM_TORCH_EXT_SO", raising=False)

    # Fail loudly if compiler discovery is ever called!
    def _boom(*_args, **_kwargs):
        raise AssertionError("Compiler discovery must NOT be invoked when valid manifest matches!")

    monkeypatch.setattr(jax_build, "_find_nvcc", _boom)
    monkeypatch.setattr(jax_build, "compute_expected_core_digest", _boom)
    monkeypatch.setattr(torch_build, "find_host_cxx", _boom)
    monkeypatch.setattr(torch_build, "_torch_ext_build_spec", _boom)

    core_dir = tmp_path / "cuda_trunk"
    ext_dir = tmp_path / "torch_ext"
    core_dir.mkdir()
    ext_dir.mkdir()
    monkeypatch.setattr(torch_build, "torch_cache_dir", lambda _sub="torch_ext": ext_dir)

    arch = "sm120a"
    core_digest = "0123456789abcdef"
    core_so = core_dir / f"libariax_formers_core_{arch}_{core_digest}.so"
    core_so.write_bytes(b"fake-core")
    jax_build.write_core_manifest(core_so, arch_tag=arch, full_digest=core_digest)

    # Resolves core .so cleanly with ZERO nvcc!
    found_core = torch_build.find_core_library(arch, search_dirs=(core_dir,))
    assert found_core == core_so

    # Tampered source_only_digest rejects stale manifest (falls through to compiler digest -> _boom)!
    mpath = jax_build.core_manifest_path(core_so)
    data = json.loads(mpath.read_text(encoding="utf-8"))
    bad_data = dict(data, source_only_digest="deadbeefdeadbeef")
    mpath.write_text(json.dumps(bad_data), encoding="utf-8")
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert torch_build.find_core_library(arch, search_dirs=(core_dir,)) is None
    assert "Compiler discovery" in caplog.text

    # Path-traversal so_filename is rejected (falls through to compiler digest -> _boom)!
    mpath.write_text(json.dumps(dict(data, so_filename=f"../{core_so.name}")), encoding="utf-8")
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert torch_build.find_core_library(arch, search_dirs=(core_dir,)) is None
    assert "Compiler discovery" in caplog.text
    mpath.write_text(json.dumps(data), encoding="utf-8")

    # Torch ext manifest resolution hits BEFORE _torch_ext_build_spec / find_host_cxx!
    short_ver, torch_abi_tag = torch_build.get_torch_abi_tag()
    ext_digest = "fedcba9876543210"
    ext_so = ext_dir / torch_build.torch_ext_filename(arch, short_ver, ext_digest)
    ext_so.write_bytes(b"fake-ext")
    torch_build.write_torch_ext_manifest(
        ext_so,
        arch_tag=arch,
        full_digest=ext_digest,
        core_digest=core_digest,
        short_torch_ver=short_ver,
        torch_abi_tag=torch_abi_tag,
    )
    found_ext = torch_build._find_torch_ext_via_manifest(
        arch,
        core_digest=core_digest,
        short_ver=short_ver,
        torch_abi_tag=torch_abi_tag,
        out_dir=ext_dir,
    )
    assert found_ext == ext_so

    # Mismatched core_digest invalidates ext manifest!
    assert (
        torch_build._find_torch_ext_via_manifest(
            arch,
            core_digest="aaaaaaaaaaaaaaaa",
            short_ver=short_ver,
            torch_abi_tag=torch_abi_tag,
            out_dir=ext_dir,
        )
        is None
    )

    # load_torch_ext resolves BOTH core & ext via manifest without invoking compilers!
    sentinel_mod = types.SimpleNamespace(ok=True)
    monkeypatch.setattr(torch_build.ctypes, "CDLL", lambda *_a, **_k: object())
    monkeypatch.setattr(
        torch_build.importlib.util,
        "spec_from_file_location",
        lambda *_a, **_k: types.SimpleNamespace(loader=types.SimpleNamespace(exec_module=lambda _m: None)),
    )
    monkeypatch.setattr(torch_build.importlib.util, "module_from_spec", lambda _s: sentinel_mod)
    torch_build._LOADED_EXT_MODULES.clear()
    torch_build._LOADED_CORE_LIBS.clear()
    orig_find_core = torch_build.find_core_library
    monkeypatch.setattr(
        torch_build,
        "find_core_library",
        lambda a=None, search_dirs=None, auto_build=False: orig_find_core(
            a, search_dirs=search_dirs or (core_dir,), auto_build=auto_build
        ),
    )
    loaded = torch_build.load_torch_ext(arch_tag=arch, allow_build=False, allow_cpu_stub=False)
    assert loaded is sentinel_mod
    assert torch_build.get_loaded_binary_provenance()["core_digest"] == core_digest
    assert torch_build.get_loaded_binary_provenance()["ext_digest"] == ext_digest


def test_diffusion_fwd_scratch_bytes_analytical_vs_native_parity(tmp_path: Path):
    """Verify JAX analytical Diffusion fwd_scratch_bytes matches native afm_pf_query_sizes."""
    from ariax_formers.jax import pairformer_ops as pf_ops

    cxx = _find_cxx()
    core_root = csrc_root() / "core"
    so_path = tmp_path / "libariax_core_diff_ws.dylib"
    res = subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-shared", "-fPIC", "-DTC2_HAS_CUDA=0",
            f"-I{core_root / 'abi'}", f"-I{core_root}",
            str(core_root / "core" / "afm_pairformer_api.cpp"),
            str(core_root / "engine" / "pairformer_engine.cpp"),
            "-o", str(so_path),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr

    for B, L, extra in (
        (1, 384, 0),
        (5, 200, pf_ops.AFM_PF_OP_COMP_HBM_STORAGE),
        (5, 400, 0),
        (5, 400, pf_ops.AFM_PF_OP_COMP_HBM_STORAGE),
        (5, 600, pf_ops.AFM_PF_OP_COMP_HBM_STORAGE),
        (1, 1400, pf_ops.AFM_PF_OP_COMP_HBM_STORAGE),
    ):
        cfg = {
            "arch_id": 120,
            "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
            "num_blocks": 24,
            "B_samples": B,
            "L": L,
            "C_z": 128,
            "C_z_mid": 0,
            "C_s": 768,
            "H_s": 16,
            "D_s": 48,
            "trans_factor": 2,
            "op_flags": (
                pf_ops.AFM_PF_OP_TRANS_SWIGLU
                | pf_ops.AFM_PF_OP_SINGLE_APB
                | pf_ops.AFM_PF_OP_SINGLE_ADALN
                | extra
            ),
        }
        native = pf_ops.query_pairformer_sizes(cfg, so_path=so_path, require_native=True)
        analytic = pf_ops._compute_pairformer_sizes_analytical(cfg)
        assert analytic["fwd_scratch_bytes"] == native["fwd_scratch_bytes"], (B, L, extra, analytic, native)
        assert analytic["slab_bytes"] == native["slab_bytes"], (B, L, extra)
