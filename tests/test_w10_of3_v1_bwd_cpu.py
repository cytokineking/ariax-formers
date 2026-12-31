# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU-only verification for Wave 10-C (OF3 V1 SM120A 0x11 & Boltz-2 < 650 ms bwd).

Covers:
  1. OF3 V1 SM120A end_bias_no_transpose routing (arch==120 && L<=1920), planner/replay
     parity (bwd_cfg_uses_v1_skip_tcll, pf_ta_replay_olse_scratch_bytes), reserved|=0x11
     propagation across fwd/bwd-replay/OLSE-replay, and evoformer_48 L<=256 onchip bypass.
  2. Persistent SingleAPB pre-gate O+LSE (19.5 MiB @ 64xC128 L=384), fwd->bwd handoff
     with lse_is_log2=0u, and elimination of internal ping-pong D2D cudaMemcpyAsync copies.
  3. Fiber-simulated real CUDA kernel execution (ARM64/ucontext) with FP64 parity &
     bitwise determinism:
       - attn_gate_bwd_delta_from_planar_o_kernel (D in {16,32,64}, start/end, mask/unmask, O_res, b_g)
       - triattn_bwd_dkv_tc_kernel (UNMASKED & masked, 0-bank-conflict sBiasT swizzle proof)
       - triattn_bwd_dkv_tc_m2_unmasked_kernel (M_OUTER=2, even & odd L tails)
       - fused_accum_transpose_ll_01_f32_dbwb4_kernel & norm_bwd_subwarp_vec_dbwb4_kernel<{false,true}>
       - single_apb_bwd_dq_db_b1_kernel (tightened 0-spill body, bitwise parity vs dq_det+db_det)
  4. 5-arch ({80,86,89,90,120}) x 2-compiler (clang++, g++-16) C++20 -Wall -Wextra -Werror checks
     and static CUDA hygiene (zero atomics/heap/sync/env, capture safety, SMEM budget).
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import subprocess
import textwrap

import numpy as np
import pytest
from _cuda_mock_helpers import ENGINE_FP32_LAUNCHER_STUBS_BODY, find_cxx_compilers

ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT / "csrc"
ABI_DIR = CORE_DIR / "core" / "abi"
ENG_CPP = CORE_DIR / "core" / "engine" / "pairformer_engine.cpp"
EVO_CPP = CORE_DIR / "core" / "engine" / "evoformer_48.cpp"
BWD_HDR = CORE_DIR / "core" / "kernels" / "common" / "pairformer_bwd.cuh"
BWD_TU = CORE_DIR / "core" / "kernels" / "common" / "pairformer_bwd_tu.cu"


def _extract_block(src: str, marker: str) -> str:
    idx = src.find(marker)
    assert idx >= 0, f"Marker not found: {marker}"
    start = src.rfind("\n", 0, idx)
    start = 0 if start < 0 else start + 1
    if start > 0:
        prev_end = start - 1
        prev_start = src.rfind("\n", 0, prev_end)
        prev_line = src[0 if prev_start < 0 else prev_start + 1 : prev_end]
        if prev_line.lstrip().startswith("template "):
            start = 0 if prev_start < 0 else prev_start + 1
    brace = src.find("{", idx)
    assert brace >= 0, f"Opening brace not found for: {marker}"
    depth = 0
    pos = brace
    while pos < len(src):
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : pos + 1]
        pos += 1
    raise AssertionError(f"Unbalanced braces for: {marker}")


def _write_cuda_stubs(stub_dir: Path) -> None:
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "cuda_runtime.h").write_text(
        textwrap.dedent(
            """\
            #pragma once
            #include <cstddef>
            #include <cstdint>
            #include <cstring>
            using cudaError_t = int;
            constexpr cudaError_t cudaSuccess = 0;
            constexpr cudaError_t cudaErrorInvalidValue = 1;
            using cudaStream_t = void*;
            enum cudaMemcpyKind { cudaMemcpyDeviceToDevice = 3 };
            enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };
            extern "C" {
            int cudaGetDevice(int* d);
            int cudaGetLastError();
            int cudaMemcpyAsync(void* dst, const void* src, size_t n, int kind, void* s);
            int cudaMemsetAsync(void* dst, int v, size_t n, void* s);
            int cudaStreamIsCapturing(void* s, cudaStreamCaptureStatus* st);
            }
            """
        ),
        encoding="utf-8",
    )
    (stub_dir / "cublas_v2.h").write_text("#pragma once\n", encoding="utf-8")


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f = np.asarray(arr, dtype=np.float32)
    u = f.view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    nan_mask = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = ((u + bias) >> np.uint32(16)).astype(np.uint16)
    out = np.where(nan_mask, np.uint16(0x7FC0), out)
    return out


def _bf16_u16_to_f64(arr: np.ndarray) -> np.ndarray:
    u = np.asarray(arr, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).astype(np.float64)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _compile_and_run_mock(tmp_path: Path) -> None:
    import sys
    sys.path.insert(0, str(ROOT / "tests"))
    from test_w9_pf_bwd_cpu import _write_cuda_stubs as _w9_write_cuda_stubs

    stub_dir = tmp_path / "stubs"
    _w9_write_cuda_stubs(stub_dir)

    evo_src = EVO_CPP.read_text(encoding="utf-8")
    ebnt_pred_fn = _extract_block(
        evo_src, "inline bool ta_v6_ebnt_eligible(uint32_t L, bool cols_512, bool db_atomic_ok) noexcept {"
    )
    w5_fn = _extract_block(evo_src, "Tc2Status tc2_w5_sm120a_triattn_fwd(const Tc2TriAttnFwdArgs* args) {")
    w5_bwd_fn = _extract_block(evo_src, "Tc2Status tc2_w5_sm120a_triattn_bwd(const Tc2TriAttnBwdArgs* args) {")

    harness = tmp_path / "w10c_mock_harness.cpp"
    harness.write_text(
        textwrap.dedent(
            f"""\
            #include <cassert>
            #include <cstdint>
            #include <cstdio>
            #include <cstdlib>
            #include <cstring>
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
            #include "kernels/common/pairformer_bwd.cuh"
            #include "kernels/common/pair_swiglu.cuh"
            #include "kernels/common/single_apb.cuh"
            #include "kernels/common/trimul_c256.cuh"
            #include "kernels/sm120a/pairformer_megafuse_sm120a.cuh"
            #include "kernels/sm120a/pairformer_mxfp8_sm120a.cuh"

            namespace {{
            int g_ta_fwd_end_calls = 0;
            int g_ta_fwd_end_rsv_0x11 = 0;
            int g_ta_fwd_start_rsv_0 = 0;
            int g_ta_olse_calls = 0;
            int g_ta_olse_end_rsv_0x11 = 0;
            int g_apb_fwd_calls = 0;
            int g_apb_fwd_saved_olse = 0;
            int g_apb_bwd_calls = 0;
            int g_apb_bwd_used_saved_olse = 0;
            int g_apb_bwd_lse_is_ln = 0;
            std::vector<const void*> g_saved_apb_o;
            std::vector<const float*> g_saved_apb_lse;
            int g_w5_v6 = 0;
            int g_w5_onchip = 0;
            int g_w5_opt = 0;
            int g_w5b_v6 = 0;
            int g_w5b_onchip = 0;
            int g_w5b_opt = 0;
            bool g_force_legacy_ta = false;
            bool g_force_v6_small_ta = false;
            bool g_track_bwd_d2d = false;
            int g_bwd_d2d_copies = 0;
            size_t g_last_z_bytes = 0;
            }}  // namespace

            static Tc2Status mock_v1_tm(const Tc2TriMulFwdArgs*) {{ return TC2_OK; }}
            static Tc2Status mock_v1_ta(const Tc2TriAttnFwdArgs* a) {{
              if (a->ending) {{
                ++g_ta_fwd_end_calls;
                if ((a->reserved & 0x11u) == 0x11u) ++g_ta_fwd_end_rsv_0x11;
              }} else if (a->reserved == 0u) {{
                ++g_ta_fwd_start_rsv_0;
              }}
              return TC2_OK;
            }}

            extern "C" {{
            cudaError_t cudaGetDevice(int* d) {{ *d = 0; return cudaSuccess; }}
            cudaError_t cudaSetDevice(int) {{ return cudaSuccess; }}
            cudaError_t cudaDeviceGetAttribute(int* v, int attr, int) {{
              *v = (attr == cudaDevAttrMultiProcessorCount) ? 170 : 12;
              return cudaSuccess;
            }}
            cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {{
              *s = cudaStreamCaptureStatusNone; return cudaSuccess;
            }}
            cudaError_t cudaMemcpyAsync(void*, const void*, size_t n, int, cudaStream_t) {{
              if (g_track_bwd_d2d && n == g_last_z_bytes) ++g_bwd_d2d_copies;
              return cudaSuccess;
            }}
            cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t) {{ return cudaSuccess; }}
            cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) {{ return cudaSuccess; }}
            cudaError_t cudaMemset2DAsync(void*, size_t, int, size_t, size_t, cudaStream_t) {{ return cudaSuccess; }}
            cudaError_t cudaMalloc(void** p, size_t) {{ *p = nullptr; return cudaErrorInvalidValue; }}
            cudaError_t cudaFree(void*) {{ return cudaSuccess; }}
            cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int) {{ return cudaSuccess; }}
            cudaError_t cudaEventDestroy(cudaEvent_t) {{ return cudaSuccess; }}
            cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) {{ return cudaSuccess; }}
            cudaError_t cudaEventSynchronize(cudaEvent_t) {{ return cudaSuccess; }}
            cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int) {{ return cudaSuccess; }}
            cudaError_t cudaStreamDestroy(cudaStream_t) {{ return cudaSuccess; }}
            cudaError_t cudaStreamSynchronize(cudaStream_t) {{ return cudaSuccess; }}
            cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) {{ return cudaSuccess; }}
            cudaError_t cudaGetLastError(void) {{ return cudaSuccess; }}
            const char* cudaGetErrorString(cudaError_t) {{ return "ok"; }}
            cublasStatus_t cublasCreate(cublasHandle_t* h) {{ *h = reinterpret_cast<cublasHandle_t>(0x1); return CUBLAS_STATUS_SUCCESS; }}
            cublasStatus_t cublasSetStream(cublasHandle_t, void*) {{ return CUBLAS_STATUS_SUCCESS; }}
            cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) {{ return CUBLAS_STATUS_SUCCESS; }}
            cublasStatus_t cublasGemmEx(cublasHandle_t, int, int, int, int, int, const void*, const void*, int, int, const void*, int, int, const void*, void*, int, int, int, int) {{ return CUBLAS_STATUS_SUCCESS; }}
            Tc2Status tc2_trunk_get_arch_ops(uint32_t, const Tc2ArchOps** out) {{
              static Tc2ArchOps ops{{}};
              ops.trimul_fwd = &mock_v1_tm;
              ops.triattn_fwd = &mock_v1_ta;
              *out = &ops;
              return TC2_OK;
            }}
            Tc2Status tc2_w10c_sm120a_ta_v6_fwd_olse(const Tc2TriAttnFwdArgs* a) {{
              ++g_ta_olse_calls;
              if (a->ending && (a->reserved & 0x11u) == 0x11u) ++g_ta_olse_end_rsv_0x11;
              return TC2_OK;
            }}
            }}

            // Mock evoformer_48 helpers for extracted tc2_w5_sm120a_triattn_{{fwd,bwd}}
            static Tc2Status ensure_w4_warmed_once(int, Tc2StreamHandle) {{ return TC2_OK; }}
            static bool v7_bw_ta_legacy_enabled() {{ return g_force_legacy_ta; }}
            static bool v7_bw_ta_v6_small_enabled() {{ return g_force_v6_small_ta; }}
            static Tc2Status tc2_trunk_sm120a_ta_v6_fwd(const Tc2TriAttnFwdArgs*) {{ ++g_w5_v6; return TC2_OK; }}
            static Tc2Status tc2_sm120a_triattn_onchip_fwd(const Tc2TriAttnFwdArgs*) {{ ++g_w5_onchip; return TC2_OK; }}
            static Tc2Status tc2_sm120a_triattn_opt_dispatch_fwd(const Tc2TriAttnFwdArgs*) {{ ++g_w5_opt; return TC2_OK; }}
            static Tc2Status tc2_trunk_sm120a_ta_v6_bwd(const Tc2TriAttnBwdArgs*) {{ ++g_w5b_v6; return TC2_OK; }}
            static Tc2Status tc2_sm120a_triattn_onchip_bwd(const Tc2TriAttnBwdArgs*) {{ ++g_w5b_onchip; return TC2_OK; }}
            static Tc2Status tc2_sm120a_triattn_opt_dispatch_bwd(const Tc2TriAttnBwdArgs*) {{ ++g_w5b_opt; return TC2_OK; }}
            {ebnt_pred_fn}
            {w5_fn}
            {w5_bwd_fn}

            namespace ariax_formers::pf {{
            int32_t pf_write_slab_header_async(void*, const void*, uint64_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_trimul_pack_launch(uint32_t, uint32_t, uint8_t, uint8_t, const AfmPfTriMulRaw&, uint8_t*, const PfTriMulOffsets&, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_triattn_pack_launch(uint32_t, uint32_t, uint32_t, uint8_t, const AfmPfTriAttnRaw&, uint8_t*, const PfTriAttnOffsets&, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_pack_v1_pair_c128_launch(uint32_t, uint8_t, const AfmPfTriMulRaw&, const AfmPfTriMulRaw&, const AfmPfTriAttnRaw&, const AfmPfTriAttnRaw&, uint8_t*, uint64_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_trimul_fwd_launch(const PfTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_trimul_fwd_save_tcll_launch(const PfTriMulParams&, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_trimul_fwd_from_ab_launch(const PfTriMulParams&, const void*, const void*, const void*, uint32_t, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_trimul_fwd_ctr_only_launch(const PfTriMulParams&, const void*, void*, uint32_t*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_triattn_fwd_launch(const PfTriAttnParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_trans_fwd_launch(const PfTransParams&, const void*, const void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_trans_bwd_launch(const PfTransParams&, const void*, const float*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_single_apb_fwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, float*, void*, void*, void* save_o, float* save_lse, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{
              ++g_apb_fwd_calls;
              if (save_o && save_lse) {{
                ++g_apb_fwd_saved_olse;
                g_saved_apb_o.push_back(save_o);
                g_saved_apb_lse.push_back(save_lse);
              }}
              return AFM_PF_OK;
            }}
            int32_t pf_opm_fwd_launch(const PfOpmParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_msa_pwa_fwd_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_msa_pwa_fused_v2_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_trimul_bwd_launch(const PfTriMulParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_trimul_bwd_with_saved_tcll_launch(const PfTriMulParams&, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_trans_swiglu_bwd_launch(const PfTransParams&, const void*, const void*, const float*, const void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_triattn_bwd_zero_atomic_launch(const PfTriAttnParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_single_apb_bwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, const void*, void*, void*, void*, void*, const uint8_t*, const uint8_t*, const void* saved_o, const void*, const float* saved_lse, uint8_t lse_flag, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{
              ++g_apb_bwd_calls;
              if (saved_o && saved_lse) {{
                ++g_apb_bwd_used_saved_olse;
                bool fo = false, fl = false;
                for (const void* p : g_saved_apb_o) if (p == saved_o) fo = true;
                for (const float* p : g_saved_apb_lse) if (p == saved_lse) fl = true;
                assert(fo && fl);
              }}
              if ((lse_flag & 1u) == 0u) ++g_apb_bwd_lse_is_ln;
              return AFM_PF_OK;
            }}
            int32_t pf_norm_rows_launch(const void*, void*, float*, uint64_t, uint32_t, uint8_t, uint8_t, uint8_t, const float*, const float*, float, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_adaln_launch(const void*, const void*, void*, void*, const float*, const void*, const float*, const void*, uint64_t, uint32_t, float, void*, void*, cublasHandle_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_gated_residual_launch(const void*, const void*, const float*, const void*, const float*, void*, uint64_t, uint32_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_precompute_all_biases_e4m3_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, uint8_t*, float*, void*, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_transpose_llh_to_hll_launch(const void*, void*, uint64_t, uint64_t, uint64_t, uint32_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_bf16_bias_to_e4m3_launch(const void*, uint8_t*, float*, uint32_t, uint64_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_multisample_apb_attn_launch(const PfDiffAttnParams&, const void*, const void*, const void*, const void*, const void*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_multisample_apb_attn_v2_launch(const PfDiffAttnV2Params&, const void*, const void*, const void*, const void*, const float*, const void*, const float*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_adaln_cond_window_launch(const PfDiffCondWindowParams&, const void*, const float*, const float*, const void*, const void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_adaln_cond_direct_launch(uint64_t, uint32_t, float, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_adaln_cond_direct_2site_launch(uint64_t, uint32_t, float, float, const void*, const float*, const void*, const void*, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_adaln_norm_modulate_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_adaln_norm_modulate_v2_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, uint64_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_outproj_gated_res_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_outproj_gated_res_v2_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_adaln_swiglu_fused_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, const void*, const void*, const void*, const float*, void*, void*, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_adaln_swiglu_cublas_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_adaln_swiglu_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_atom_window_attn_fwd_v2_launch(const PfAtomWindowAttnParams&, uint8_t, uint8_t, const void*, const void*, const void*, const int32_t*, const int32_t*, const uint8_t*, void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_boltzgen_mini_trimul_fwd_launch(const PfBoltzGenMiniTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_boltzgen_miniformer_stack_fwd_launch(const PfBoltzGenMiniformerLayerParams*, uint32_t, const void*, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_boltzgen_cond_trans_fwd_launch(const PfBoltzGenCondTransParams&, const void*, const void*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
"""
            + ENGINE_FP32_LAUNCHER_STUBS_BODY.replace("{", "{{").replace("}", "}}")
            + rf"""
            void pf_diff_set_cublaslt_tile(int) noexcept {{ }}
            int32_t pf_diff_gemm_nt_bf16_lt(cublasHandle_t, int, cudaStream_t, void*, uint64_t, int, int, int, const void*, int, const void*, int, void*, int, float, float) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_kabsch_align_fwd_launch(const float*, const float*, const float*, float*, uint32_t, uint32_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_edm_step_update_launch(const PfDiffEdmStepParams&, const float*, const float*, float*, float*, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_step_idx_advance_launch(uint32_t*, uint32_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_add_q_bias_inplace_launch(void*, const float*, uint64_t, uint32_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_unpack_llbh_to_bhll_launch(const void*, void*, uint32_t, uint32_t, uint32_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_fold_extra_and_mask_bf16_launch(void*, uint32_t, uint32_t, uint32_t, const void*, uint8_t, const uint8_t*, const uint8_t*, float, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_precompute_all_biases_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, void*, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_adaln_cond_direct_asym_launch(uint64_t, uint32_t, uint32_t, float, uint8_t, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_adaln_cond_direct_2site_asym_launch(uint64_t, uint32_t, uint32_t, float, float, uint8_t, const void*, const float*, const void*, const void*, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_adaln_norm_modulate_v3_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, uint8_t, float, uint64_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_diff_adaln_double_gate_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, const float*, const float*, uint8_t, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            int32_t pf_boltzgen_qk_norm_packed_qkvg_launch(const PfBoltzGenQkNormParams&, void*, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
            namespace megafuse {{
            int32_t launch_seam1_tm_out_k3_to_tm_in_k1(int32_t, const Seam1LaunchParams&, int32_t, void*) noexcept {{ return AFM_PF_OK; }}
            int32_t launch_seam25_swiglu_dual_emit(int32_t, const Seam25LaunchParams&, int32_t, void*) noexcept {{ return AFM_PF_OK; }}
            int32_t launch_pair_trans_wide_sm120a(int32_t, const PairTransWideParams&, int32_t, void*) noexcept {{ return AFM_PF_OK; }}
            }}
            namespace mxfp8 {{
            int32_t launch_pack_bf16_to_mxfp8_hbm(int32_t, const void*, uint8_t*, uint8_t*, uint64_t, int32_t, void*) noexcept {{ return AFM_PF_OK; }}
            int32_t launch_mxfp8_pair_swiglu(int32_t, int32_t, const MxFp8PairSwiGluParams&, int32_t, void*) noexcept {{ return AFM_PF_OK; }}
            int32_t launch_mxfp8_diff_ffw_swiglu(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, int32_t, void*) noexcept {{ return AFM_PF_OK; }}
            int32_t launch_mxfp8_diff_ffw_swiglu_ws(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, uint64_t, void*, uint64_t, int32_t, void*) noexcept {{ return AFM_PF_OK; }}
            int32_t launch_mxfp8_trimul_k1_producer(int32_t, int32_t, int32_t, const MxFp8TriMulK1Params&, int32_t, void*) noexcept {{ return AFM_PF_OK; }}
            int32_t launch_mxfp8_trimul_contraction(int32_t, int32_t, const MxFp8TriMulCtrParams&, int32_t, void*) noexcept {{ return AFM_PF_OK; }}
            }}
            }}  // namespace ariax_formers::pf
            namespace tc2::trunk {{
            int32_t launch_mxfp8_fused_opm(int32_t, const MxFp8FusedOpmParams&, int32_t, void*) noexcept {{ return AFM_PF_OK; }}
            }}

            static void* fp(uint64_t tag) {{ return reinterpret_cast<void*>(tag << 32); }}

            int main() {{
              using namespace ariax_formers::pf;
              // 1) tc2_w5_sm120a_triattn_{{fwd,bwd}} EBNT routing parity & explicit rejection
              auto call_w5_st = [](uint32_t L, uint8_t ending, uint8_t rsv, uint8_t save, Tc2BlockTapeDesc* tape) {{
                Tc2ExecContext ctx{{}};
                Tc2Dims dims{{}}; dims.L = L; dims.C_z = 128u;
                Tc2TriAttnFwdArgs a{{}};
                a.ctx = &ctx; a.dims = &dims; a.ending = ending; a.reserved = rsv;
                a.save_for_bwd = save; a.tape = tape;
                return tc2_w5_sm120a_triattn_fwd(&a);
              }};
              auto call_w5b_st = [](uint32_t L, uint8_t ending, uint8_t rsv0, Tc2BlockTapeDesc* tape) {{
                Tc2ExecContext ctx{{}};
                Tc2Dims dims{{}}; dims.L = L; dims.C_z = 128u;
                Tc2TriAttnBwdArgs a{{}};
                a.ctx = &ctx; a.dims = &dims; a.ending = ending; a.reserved[0] = rsv0;
                a.tape = tape;
                return tc2_w5_sm120a_triattn_bwd(&a);
              }};
              auto reset_w5 = []() {{
                g_w5_v6 = g_w5_onchip = g_w5_opt = 0;
                g_w5b_v6 = g_w5b_onchip = g_w5b_opt = 0;
              }};
              Tc2BlockTapeDesc ok_tape{{}}; ok_tape.ta_y_cols = 512u; ok_tape.db_atomic = 1u;
              Tc2BlockTapeDesc legacy_tape{{}}; legacy_tape.ta_y_cols = 512u; legacy_tape.db_atomic = 0u;
              Tc2BlockTapeDesc cols520_tape{{}}; cols520_tape.ta_y_cols = 520u; cols520_tape.db_atomic = 1u;
              for (uint32_t L : {{64u, 128u, 256u, 384u, 1920u}}) {{
                for (uint8_t rsv : {{0x11u, 0x13u, 0x19u}}) {{
                  g_force_legacy_ta = false; g_force_v6_small_ta = false;
                  reset_w5();
                  assert(call_w5_st(L, 1u, rsv, 1u, &ok_tape) == TC2_OK);
                  assert(call_w5b_st(L, 1u, rsv, &ok_tape) == TC2_OK);
                  assert(g_w5_v6 == 1 && g_w5_onchip == 0 && g_w5_opt == 0);
                  assert(g_w5b_v6 == 1 && g_w5b_onchip == 0 && g_w5b_opt == 0);

                  // Even if TC2_TRUNK_BW_TA_LEGACY=1, EBNT must still route to v6 (never ignore 0x11).
                  g_force_legacy_ta = true;
                  reset_w5();
                  assert(call_w5_st(L, 1u, rsv, 1u, &ok_tape) == TC2_OK);
                  assert(call_w5b_st(L, 1u, rsv, &ok_tape) == TC2_OK);
                  assert(g_w5_v6 == 1 && g_w5_onchip == 0 && g_w5_opt == 0);
                  assert(g_w5b_v6 == 1 && g_w5b_onchip == 0 && g_w5b_opt == 0);
                }}
              }}
              g_force_legacy_ta = false;
              for (uint32_t L : {{128u, 256u}}) {{
                reset_w5(); assert(call_w5_st(L, 1u, 0x10u, 0u, nullptr) == TC2_OK);
                assert(call_w5b_st(L, 1u, 0x10u, &ok_tape) == TC2_OK);
                assert(g_w5_v6 == 0 && g_w5_onchip == 1 && g_w5_opt == 0);
                assert(g_w5b_v6 == 0 && g_w5b_onchip == 1 && g_w5b_opt == 0);
                reset_w5(); assert(call_w5_st(L, 1u, 0x01u, 0u, nullptr) == TC2_OK);
                assert(call_w5b_st(L, 1u, 0x01u, &ok_tape) == TC2_OK);
                assert(g_w5_v6 == 0 && g_w5_onchip == 1 && g_w5_opt == 0);
                assert(g_w5b_v6 == 0 && g_w5b_onchip == 1 && g_w5b_opt == 0);
                reset_w5(); assert(call_w5_st(L, 1u, 0x00u, 0u, nullptr) == TC2_OK);
                assert(call_w5b_st(L, 1u, 0x00u, &ok_tape) == TC2_OK);
                assert(g_w5_v6 == 0 && g_w5_onchip == 1 && g_w5_opt == 0);
                assert(g_w5b_v6 == 0 && g_w5b_onchip == 1 && g_w5b_opt == 0);
                reset_w5(); assert(call_w5_st(L, 0u, 0x11u, 0u, nullptr) == TC2_OK);
                assert(call_w5b_st(L, 0u, 0x11u, &ok_tape) == TC2_OK);
                assert(g_w5_v6 == 0 && g_w5_onchip == 1 && g_w5_opt == 0);
                assert(g_w5b_v6 == 0 && g_w5b_onchip == 1 && g_w5b_opt == 0);
              }}
              // Fwd without save_for_bwd does not touch tape db_atomic.
              reset_w5(); assert(call_w5_st(256u, 1u, 0x11u, 0u, &legacy_tape) == TC2_OK);
              assert(g_w5_v6 == 1 && g_w5_onchip == 0 && g_w5_opt == 0);

              // Incompatible EBNT geometry/tape must fail explicitly with zero dispatches.
              for (uint32_t bad_L : {{32u, 1928u}}) {{
                reset_w5();
                assert(call_w5_st(bad_L, 1u, 0x11u, 0u, nullptr) == TC2_ERR_INVALID_ARG);
                assert(call_w5b_st(bad_L, 1u, 0x11u, &ok_tape) == TC2_ERR_INVALID_ARG);
                assert(g_w5_v6 == 0 && g_w5_onchip == 0 && g_w5_opt == 0);
                assert(g_w5b_v6 == 0 && g_w5b_onchip == 0 && g_w5b_opt == 0);
              }}
              for (uint32_t L : {{128u, 384u}}) {{
                reset_w5();
                assert(call_w5_st(L, 1u, 0x11u, 1u, &legacy_tape) == TC2_ERR_INVALID_ARG);
                assert(call_w5b_st(L, 1u, 0x11u, &legacy_tape) == TC2_ERR_INVALID_ARG);
                assert(g_w5_v6 == 0 && g_w5_onchip == 0 && g_w5_opt == 0);
                assert(g_w5b_v6 == 0 && g_w5b_onchip == 0 && g_w5b_opt == 0);

                reset_w5();
                assert(call_w5_st(L, 1u, 0x11u, 1u, &cols520_tape) == TC2_ERR_INVALID_ARG);
                assert(call_w5b_st(L, 1u, 0x11u, &cols520_tape) == TC2_ERR_INVALID_ARG);
                assert(g_w5_v6 == 0 && g_w5_onchip == 0 && g_w5_opt == 0);
                assert(g_w5b_v6 == 0 && g_w5b_onchip == 0 && g_w5b_opt == 0);

                reset_w5();
                assert(call_w5_st(L, 1u, 0x11u, 1u, nullptr) == TC2_ERR_INVALID_ARG);
                assert(call_w5b_st(L, 1u, 0x11u, nullptr) == TC2_ERR_INVALID_ARG);
                assert(g_w5_v6 == 0 && g_w5_onchip == 0 && g_w5_opt == 0);
                assert(g_w5b_v6 == 0 && g_w5b_onchip == 0 && g_w5b_opt == 0);
              }}

              // 2) pf_decide_pair_route + bwd_cfg_uses_v1_skip_tcll + pf_ta_replay_olse_scratch_bytes
              AfmPfConfig cfg{{}};
              cfg.struct_bytes = sizeof(cfg);
              cfg.model_kind = AFM_PF_MODEL_OPENFOLD3;
              cfg.num_blocks = 4u; cfg.B_samples = 1u; cfg.C_z = 128u; cfg.C_z_mid = 128u;
              cfg.H_tri = 4u; cfg.D_tri = 32u; cfg.trans_factor = 4u; cfg.ln_eps_f32 = 1e-5f;
              cfg.norm_pair = {{AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f}};
              cfg.norm_single = {{AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f}};
              cfg.norm_msa = {{AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f}};
              cfg.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE;
              PfBlockLayout blk{{}}; blk.has_v1_pair_c128 = 1u;
              PairMaskResolution pm{{}}; pm.all_valid = true;

              for (uint32_t L : {{64u, 128u, 256u, 384u, 1920u}}) {{
                cfg.arch_id = 120u; cfg.L = L;
                auto d = pf_decide_pair_route(cfg, blk, pm);
                assert(d.use_v1 && d.route_kind == AFM_PF_ROUTE_V1_SM120A && d.fallback_reason == AFM_PF_FALLBACK_NONE);
                assert(bwd_cfg_uses_v1_skip_tcll(cfg));
                if (L >= 320u) assert(pf_ta_replay_olse_scratch_bytes(cfg) > 0ULL);
              }}
              cfg.arch_id = 120u; cfg.L = 1928u;
              assert(!pf_decide_pair_route(cfg, blk, pm).use_v1);
              assert((pf_decide_pair_route(cfg, blk, pm).fallback_reason & AFM_PF_FALLBACK_END_BIAS_NO_T) != 0u);
              assert(!bwd_cfg_uses_v1_skip_tcll(cfg));
              assert(pf_ta_replay_olse_scratch_bytes(cfg) == 0ULL);

              for (uint32_t arch : {{80u, 86u, 89u, 90u}}) {{
                cfg.arch_id = arch; cfg.L = 384u;
                auto d = pf_decide_pair_route(cfg, blk, pm);
                assert(!d.use_v1 && (d.fallback_reason & AFM_PF_FALLBACK_END_BIAS_NO_T) != 0u);
                assert(!bwd_cfg_uses_v1_skip_tcll(cfg));
                assert(pf_ta_replay_olse_scratch_bytes(cfg) == 0ULL);
              }}

              // 3) OF3 fwd + bwd replay (L=256) and OLSE replay (L=384) propagate reserved |= 0x11
              for (uint32_t L : {{256u, 384u}}) {{
                g_ta_fwd_end_calls = g_ta_fwd_end_rsv_0x11 = g_ta_fwd_start_rsv_0 = 0;
                g_ta_olse_calls = g_ta_olse_end_rsv_0x11 = 0;
                AfmPfConfig c = cfg;
                c.arch_id = 120u; c.L = L; c.num_blocks = 2u;
                afm_pf_set_vram_budget_bytes(&c, 0ULL);
                AfmPfSizes sz{{}};
                assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);

                AfmPfPairformerFwdArgs fa{{}}; fa.struct_bytes = sizeof(fa); fa.cfg = c;
                fa.z_in = fp(1); fa.z_out = fp(2);
                fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
                fa.tape_out = fp(0x500); fa.tape_bytes = sz.bwd_tape_bytes;
                fa.scratch = fp(0x200); fa.scratch_bytes = sz.fwd_scratch_bytes;
                fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
                fa.save_for_bwd = 1u;
                assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
                assert(g_ta_fwd_end_calls == 2 && g_ta_fwd_end_rsv_0x11 == 2 && g_ta_fwd_start_rsv_0 == 2);

                AfmPfPairformerBwdArgs ba{{}}; ba.struct_bytes = sizeof(ba); ba.cfg = c;
                ba.dz_out = fp(6); ba.dz_in = fp(8);
                ba.slab = fp(0x10); ba.slab_bytes = sz.slab_bytes;
                ba.tape_in = fp(0x500); ba.tape_bytes = sz.bwd_tape_bytes;
                ba.scratch = fp(0x200); ba.scratch_bytes = sz.bwd_scratch_bytes;
                ba.cublas_ws = fp(0x400); ba.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
                assert(afm_pf_pairformer_bwd(&ba, nullptr) == AFM_PF_OK);
                if (L == 256u) {{
                  assert(g_ta_fwd_end_calls == 4 && g_ta_fwd_end_rsv_0x11 == 4);
                }} else {{
                  assert(g_ta_olse_calls == 4 && g_ta_olse_end_rsv_0x11 == 2);
                }}
              }}

              // 4) Boltz-2 64xC128 L=384 persistent SingleAPB O+LSE (exact 19.5 MiB) & zero internal D2D copy
              AfmPfConfig bz{{}};
              bz.struct_bytes = sizeof(bz); bz.arch_id = 120u; bz.model_kind = AFM_PF_MODEL_BOLTZ2;
              bz.num_blocks = 64u; bz.B_samples = 1u; bz.L = 384u; bz.C_z = 128u; bz.C_z_mid = 128u;
              bz.C_s = 384u; bz.H_tri = 4u; bz.D_tri = 32u; bz.H_s = 16u; bz.D_s = 24u;
              bz.trans_factor = 4u; bz.ln_eps_f32 = 1e-5f;
              bz.norm_pair = {{AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f}};
              bz.norm_single = {{AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f}};
              bz.norm_msa = {{AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f}};
              bz.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;

              constexpr uint64_t GiB = 1ULL << 30;
              constexpr uint64_t kExpectedApbOlseTotal = 64ULL * (294912ULL + 24576ULL);
              static_assert(kExpectedApbOlseTotal == 20447232ULL);  // exact 19.5 MiB
              for (uint64_t bud : {{4ULL * GiB, 10ULL * GiB, 12ULL * GiB, 32ULL * GiB, 80ULL * GiB}}) {{
                PfBwdTapePlan p{{}}, p_no{{}};
                assert(pf_bwd_plan_tape_from_cfg(bz, bud, true, false, &p) == AFM_PF_OK);
                assert(pf_bwd_plan_tape_from_cfg(bz, bud, true, false, &p_no, false, false, true, false) == AFM_PF_OK);
                assert((p.tier_mask & PF_BWD_TAPE_T1_OLSE) != 0u);
                assert(p.blocks[0].apb_o != 0ULL && p.blocks[0].apb_lse != 0ULL);
                assert(p.apb_o_bytes == 294912ULL && p.apb_lse_bytes == 24576ULL);
                assert(p.total_bytes - p_no.total_bytes == kExpectedApbOlseTotal);
              }}

              // Fwd -> bwd mock execution with 4 blocks @ L=128 under 4 GiB budget
              g_apb_fwd_calls = g_apb_fwd_saved_olse = g_apb_bwd_calls = g_apb_bwd_used_saved_olse = g_apb_bwd_lse_is_ln = 0;
              g_saved_apb_o.clear(); g_saved_apb_lse.clear();
              AfmPfConfig bz4 = bz; bz4.num_blocks = 4u; bz4.L = 128u;
              afm_pf_set_vram_budget_bytes(&bz4, 4ULL * GiB);
              AfmPfSizes bsz{{}};
              assert(afm_pf_query_sizes(&bz4, &bsz) == AFM_PF_OK);
              const size_t zb = 128u * 128u * 128u * 2u;

              AfmPfPairformerFwdArgs fa{{}}; fa.struct_bytes = sizeof(fa); fa.cfg = bz4;
              fa.z_in = fp(1); fa.z_out = fp(2); fa.s_in = fp(3); fa.s_out = fp(4);
              fa.slab = fp(0x10); fa.slab_bytes = bsz.slab_bytes;
              fa.tape_out = fp(0x500); fa.tape_bytes = bsz.bwd_tape_bytes;
              fa.scratch = fp(0x200); fa.scratch_bytes = bsz.fwd_scratch_bytes;
              fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
              fa.save_for_bwd = 1u;
              assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
              assert(g_apb_fwd_calls == 4 && g_apb_fwd_saved_olse == 4);

              g_last_z_bytes = zb; g_bwd_d2d_copies = 0; g_track_bwd_d2d = true;
              AfmPfPairformerBwdArgs ba{{}}; ba.struct_bytes = sizeof(ba); ba.cfg = bz4;
              ba.dz_out = fp(6); ba.dz_in = fp(8); ba.ds_out = fp(5); ba.ds_in = fp(7);
              ba.slab = fp(0x10); ba.slab_bytes = bsz.slab_bytes;
              ba.tape_in = fp(0x500); ba.tape_bytes = bsz.bwd_tape_bytes;
              ba.scratch = fp(0x200); ba.scratch_bytes = bsz.bwd_scratch_bytes;
              ba.cublas_ws = fp(0x400); ba.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
              assert(afm_pf_pairformer_bwd(&ba, nullptr) == AFM_PF_OK);
              g_track_bwd_d2d = false;
              assert(g_apb_bwd_calls == 4 && g_apb_bwd_used_saved_olse == 4 && g_apb_bwd_lse_is_ln == 4);
              // Only the final backward block (bi == num_blocks - 1) copies caller's args->dz_out.
              assert(g_bwd_d2d_copies == 1);
              return 0;
            }}
            """
        ),
        encoding="utf-8",
    )

    bin_path = tmp_path / "w10c_mock"
    comp = subprocess.run(
        [
            "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120", "-DAFM_PF_LINK_TA_V6_OLSE",
            f"-I{ABI_DIR}", f"-I{CORE_DIR / 'core'}", f"-I{stub_dir}",
            str(CORE_DIR / "core" / "core" / "afm_pairformer_api.cpp"),
            str(ENG_CPP), str(harness), "-o", str(bin_path),
        ],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, f"Mock compile failed:\n{comp.stderr}"
    env = dict(os.environ)
    env["AFM_PF_BWD_REPLAY_OLSE"] = "1"
    run = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Mock execution failed:\n{run.stderr}"


def test_w10c_of3_v1_routing_and_ebnt_dispatch(tmp_path: Path) -> None:
    """Verify OF3 V1 SM120A 0x11 routing, evoformer_48 L<=256 bypass, and persistent APB O+LSE."""
    _compile_and_run_mock(tmp_path)


def _build_w10c_fiber_lib(tmp_path: Path) -> ctypes.CDLL:
    bwd_src = BWD_TU.read_text(encoding="utf-8")
    extracted = "\n\n".join(
        [
            _extract_block(bwd_src, "__device__ __forceinline__ int ta_swz_d("),
            _extract_block(bwd_src, "__device__ __forceinline__ int ta_swz_b_dkv_p("),
            _extract_block(bwd_src, "__device__ __forceinline__ bool is_valid_lse("),
            _extract_block(bwd_src, "template <uint32_t SUBWARP>\n__device__ __forceinline__ float subwarp_sum("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(256) fused_accum_transpose_ll_01_f32_dbwb4_kernel("),
            _extract_block(bwd_src, "void __launch_bounds__(256) norm_bwd_subwarp_vec_dbwb4_kernel("),
            _extract_block(bwd_src, "void __launch_bounds__(128) attn_gate_bwd_delta_from_planar_o_kernel("),
            _extract_block(bwd_src, "void __launch_bounds__(128, 3) triattn_bwd_dkv_tc_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(128, 3) triattn_bwd_dkv_tc_m2_unmasked_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(128) single_apb_bwd_dq_det_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(128) single_apb_bwd_db_det_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(128) single_apb_bwd_dq_db_b1_kernel("),
        ]
    ).replace("__shared__ __align__(16)", "alignas(16) __shared__")

    sim_cpp = tmp_path / "w10c_sim.cpp"
    sim_cpp.write_text(
        textwrap.dedent(
            r"""\
            #ifndef _XOPEN_SOURCE
            #define _XOPEN_SOURCE 600
            #endif
            #include <algorithm>
            #include <cfloat>
            #include <cmath>
            #include <cstdint>
            #include <cstdlib>
            #include <cstring>
            #include <functional>
            #include <type_traits>
            #include <ucontext.h>
            #include <vector>

            static constexpr uint8_t AFM_PF_NORM_LN = 0u;
            static constexpr uint8_t AFM_PF_NORM_RMS = 1u;
            static constexpr uint8_t AFM_PF_NORM_IDENTITY = 2u;

            struct uint3 { unsigned x, y, z; };
            struct dim3 {
              unsigned x, y, z;
              constexpr dim3(unsigned x_=1, unsigned y_=1, unsigned z_=1) : x(x_), y(y_), z(z_) {}
            };
            #define __global__
            #define __device__
            #define __forceinline__ inline
            #define __restrict__
            #define __shared__ static
            #define __align__(n)
            #define __launch_bounds__(...)

            struct alignas(2) bf { uint16_t raw; };
            struct alignas(8) uint2 { uint32_t x, y; };
            struct alignas(16) uint4 { uint32_t x, y, z, w; };
            struct alignas(8) float2 { float x, y; };
            struct alignas(16) float4 { float x, y, z, w; };
            static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
            static inline float2 make_float2(float x, float y) { return {x, y}; }
            static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

            static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
            static inline float __bfloat162float(bf v) { return __uint_as_float(static_cast<uint32_t>(v.raw) << 16); }
            static inline bf __float2bfloat16_rn(float f) {
              uint32_t u; std::memcpy(&u, &f, 4);
              uint32_t ax = u & 0x7fffffffu;
              if (ax > 0x7f800000u) return bf{0x7fc0u};
              uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
              return bf{static_cast<uint16_t>((u + bias) >> 16)};
            }
            static inline uint32_t pack_bf16x2(float a, float b) {
              return static_cast<uint32_t>(__float2bfloat16_rn(a).raw) |
                     (static_cast<uint32_t>(__float2bfloat16_rn(b).raw) << 16);
            }
            static inline float bf16_lo(uint32_t p) { return __uint_as_float(p << 16); }
            static inline float bf16_hi(uint32_t p) { return __uint_as_float(p & 0xffff0000u); }
            static inline float __expf(float x) { return std::exp(x); }
            static inline float sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }
            static inline float ex2_ftz(float x) {
              float r = std::exp2(x);
              return (std::fabs(r) < FLT_MIN && r != 0.0f) ? 0.0f : r;
            }
            static constexpr float kLog2E = 1.4426950408889634074f;
            using std::isfinite;
            template <typename T> static inline T __ldg(const T* p) { return *p; }

            static constexpr int kMaxThreads = 256;
            alignas(16) static char g_stacks[kMaxThreads][64 * 1024];
            static uint3 g_tidx[kMaxThreads];
            static uint3 blockIdx{0, 0, 0};
            static dim3 blockDim{1, 1, 1};
            static dim3 gridDim{1, 1, 1};
            static int g_cur_tid = 0;
            static bool g_done[kMaxThreads];
            static bool g_at_bar[kMaxThreads];
            static bool g_at_warp[kMaxThreads];
            static const std::function<void()>* g_active_fn = nullptr;
            #define threadIdx (g_tidx[g_cur_tid])

            #if defined(__aarch64__) && defined(__APPLE__)
            static void* g_sched_sp = nullptr;
            static void* g_fsp[kMaxThreads];
            extern "C" void w10c_fiber_swap(void** from_sp, void* to_sp);
            __asm__(
                ".text\n"
                ".p2align 2\n"
                ".globl _w10c_fiber_swap\n"
                "_w10c_fiber_swap:\n"
                "  sub sp, sp, #176\n"
                "  stp x19, x20, [sp, #0]\n"
                "  stp x21, x22, [sp, #16]\n"
                "  stp x23, x24, [sp, #32]\n"
                "  stp x25, x26, [sp, #48]\n"
                "  stp x27, x28, [sp, #64]\n"
                "  stp x29, x30, [sp, #80]\n"
                "  stp d8,  d9,  [sp, #96]\n"
                "  stp d10, d11, [sp, #112]\n"
                "  stp d12, d13, [sp, #128]\n"
                "  stp d14, d15, [sp, #144]\n"
                "  mov x9, sp\n"
                "  str x9, [x0]\n"
                "  mov sp, x1\n"
                "  ldp x19, x20, [sp, #0]\n"
                "  ldp x21, x22, [sp, #16]\n"
                "  ldp x23, x24, [sp, #32]\n"
                "  ldp x25, x26, [sp, #48]\n"
                "  ldp x27, x28, [sp, #64]\n"
                "  ldp x29, x30, [sp, #80]\n"
                "  ldp d8,  d9,  [sp, #96]\n"
                "  ldp d10, d11, [sp, #112]\n"
                "  ldp d12, d13, [sp, #128]\n"
                "  ldp d14, d15, [sp, #144]\n"
                "  add sp, sp, #176\n"
                "  ret\n"
            );
            static inline void fiber_yield() { w10c_fiber_swap(&g_fsp[g_cur_tid], g_sched_sp); }
            #else
            static ucontext_t g_sched_ctx;
            static ucontext_t g_fctx[kMaxThreads];
            static inline void fiber_yield() { swapcontext(&g_fctx[g_cur_tid], &g_sched_ctx); }
            #endif
            static inline void __syncthreads() { g_at_bar[g_cur_tid] = true; fiber_yield(); }

            struct WarpState {
              int count = 0;
              float shfl_f[32];
              float shfl_out[32];
              unsigned shfl_sub_mask[32];
              uint32_t ldsm_addr[32];
              uint32_t ldsm_out[32][4];
              uint32_t mma_a[32][4];
              uint32_t mma_b0[32];
              uint32_t mma_b1[32];
              float mma_d_out[32][4];
              void reset() { count = 0; for (int i = 0; i < 32; ++i) shfl_sub_mask[i] = 0u; }
              template <typename Fn>
              void collective(Fn&& on_last) {
                const int base = g_cur_tid & ~31;
                g_at_warp[g_cur_tid] = true;
                if (++count == 32) {
                  on_last();
                  count = 0;
                  for (int i = 0; i < 32; ++i) g_at_warp[base + i] = false;
                }
                fiber_yield();
              }
            };
            static WarpState g_warps[8];
            static inline int cur_wid() { return g_cur_tid >> 5; }
            static inline int cur_lane() { return g_cur_tid & 31; }
            static inline void __syncwarp() { g_warps[cur_wid()].collective([](){}); }

            static inline float __shfl_xor_sync(unsigned active_mask, float v, int mask) {
              WarpState& w = g_warps[cur_wid()];
              int l = cur_lane();
              if (active_mask == 0xffffffffu) {
                w.shfl_f[l] = v;
                w.collective([&]() { for (int i = 0; i < 32; ++i) w.shfl_out[i] = w.shfl_f[i ^ mask]; });
                return w.shfl_out[l];
              }
              const int base = g_cur_tid & ~31;
              w.shfl_f[l] = v;
              w.shfl_sub_mask[l] = active_mask;
              g_at_warp[g_cur_tid] = true;
              unsigned ready = 0u;
              for (int i = 0; i < 32; ++i) {
                if (((active_mask >> i) & 1u) && g_at_warp[base + i] && w.shfl_sub_mask[i] == active_mask) {
                  ready |= (1u << i);
                }
              }
              if (ready == active_mask) {
                for (int i = 0; i < 32; ++i) {
                  if ((active_mask >> i) & 1u) {
                    w.shfl_out[i] = w.shfl_f[i ^ mask];
                    w.shfl_sub_mask[i] = 0u;
                    g_at_warp[base + i] = false;
                  }
                }
              }
              fiber_yield();
              return w.shfl_out[l];
            }
            static inline float warp_sum(float v) {
              for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
              return v;
            }

            static char g_smem_anchor[16];
            static inline uint32_t smem_u32(const void* p) {
              return static_cast<uint32_t>(static_cast<int32_t>(reinterpret_cast<const char*>(p) - g_smem_anchor));
            }
            static inline void* smem_ptr(uint32_t u) {
              return const_cast<char*>(g_smem_anchor + static_cast<intptr_t>(static_cast<int32_t>(u)));
            }
            struct CpOp { uint32_t dst; const void* src; };
            static std::vector<CpOp> g_cp_pending[kMaxThreads];
            static std::vector<std::vector<CpOp>> g_cp_groups[kMaxThreads];
            static inline void cp16_nb(uint32_t dst, const void* src) { g_cp_pending[g_cur_tid].push_back({dst, src}); }
            static inline void cp_commit() {
              g_cp_groups[g_cur_tid].push_back(std::move(g_cp_pending[g_cur_tid]));
              g_cp_pending[g_cur_tid].clear();
            }
            template <int N> static inline void cp_wait() {
              auto& grps = g_cp_groups[g_cur_tid];
              while (static_cast<int>(grps.size()) > N) {
                for (const CpOp& op : grps.front()) std::memcpy(smem_ptr(op.dst), op.src, 16);
                grps.erase(grps.begin());
              }
            }
            static inline uint32_t lds32(uint32_t addr) { uint32_t v; std::memcpy(&v, smem_ptr(addr), 4); return v; }
            static inline void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
              WarpState& w = g_warps[cur_wid()];
              int t = cur_lane();
              w.ldsm_addr[t] = addr;
              w.collective([&]() {
                for (int l = 0; l < 32; ++l) {
                  int row = l >> 2, col_b = (l & 3) * 4;
                  for (int m = 0; m < 4; ++m) {
                    const uint8_t* p = static_cast<const uint8_t*>(smem_ptr(w.ldsm_addr[m * 8 + row])) + col_b;
                    std::memcpy(&w.ldsm_out[l][m], p, 4);
                  }
                }
              });
              for (int m = 0; m < 4; ++m) r[m] = w.ldsm_out[t][m];
            }
            static inline void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
              WarpState& w = g_warps[cur_wid()];
              int t = cur_lane();
              w.ldsm_addr[t] = addr;
              w.collective([&]() {
                for (int l = 0; l < 32; ++l) {
                  int gid = l >> 2, tid4 = l & 3;
                  for (int m = 0; m < 4; ++m) {
                    const uint8_t* p0 = static_cast<const uint8_t*>(smem_ptr(w.ldsm_addr[m * 8 + 2 * tid4])) + gid * 2;
                    const uint8_t* p1 = static_cast<const uint8_t*>(smem_ptr(w.ldsm_addr[m * 8 + 2 * tid4 + 1])) + gid * 2;
                    uint16_t u0, u1; std::memcpy(&u0, p0, 2); std::memcpy(&u1, p1, 2);
                    w.ldsm_out[l][m] = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
                  }
                }
              });
              for (int m = 0; m < 4; ++m) r[m] = w.ldsm_out[t][m];
            }
            static inline void mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
              WarpState& w = g_warps[cur_wid()];
              int t = cur_lane();
              for (int i = 0; i < 4; ++i) { w.mma_a[t][i] = a[i]; w.mma_d_out[t][i] = d[i]; }
              w.mma_b0[t] = b0; w.mma_b1[t] = b1;
              w.collective([&]() {
                float A[16][16], B[16][8];
                for (int l = 0; l < 32; ++l) {
                  int r = l >> 2, c = (l & 3) * 2;
                  A[r][c] = bf16_lo(w.mma_a[l][0]); A[r][c+1] = bf16_hi(w.mma_a[l][0]);
                  A[r+8][c] = bf16_lo(w.mma_a[l][1]); A[r+8][c+1] = bf16_hi(w.mma_a[l][1]);
                  A[r][c+8] = bf16_lo(w.mma_a[l][2]); A[r][c+9] = bf16_hi(w.mma_a[l][2]);
                  A[r+8][c+8] = bf16_lo(w.mma_a[l][3]); A[r+8][c+9] = bf16_hi(w.mma_a[l][3]);
                  int n = r;
                  B[c][n] = bf16_lo(w.mma_b0[l]); B[c+1][n] = bf16_hi(w.mma_b0[l]);
                  B[c+8][n] = bf16_lo(w.mma_b1[l]); B[c+9][n] = bf16_hi(w.mma_b1[l]);
                }
                for (int l = 0; l < 32; ++l) {
                  int gid = l >> 2, tid4 = l & 3;
                  int rows[2] = {gid, gid + 8}, cols[2] = {2 * tid4, 2 * tid4 + 1};
                  for (int ri = 0; ri < 2; ++ri) for (int ci = 0; ci < 2; ++ci) {
                    float acc = w.mma_d_out[l][ri * 2 + ci];
                    for (int k = 0; k < 16; ++k) acc = std::fma(A[rows[ri]][k], B[k][cols[ci]], acc);
                    w.mma_d_out[l][ri * 2 + ci] = acc;
                  }
                }
              });
              for (int i = 0; i < 4; ++i) d[i] = w.mma_d_out[t][i];
            }

            static void fiber_entry() { (*g_active_fn)(); g_done[g_cur_tid] = true; fiber_yield(); }
            #if defined(__aarch64__) && defined(__APPLE__)
            static void fiber_trampoline() { fiber_entry(); __builtin_trap(); }
            #endif
            template <typename Fn>
            static void launch_cta(dim3 grid, dim3 block, Fn&& fn) {
              const int nt = static_cast<int>(block.x * block.y * block.z);
              blockDim = block; gridDim = grid;
              std::function<void()> bound(std::forward<Fn>(fn));
              g_active_fn = &bound;
              for (unsigned bz = 0; bz < grid.z; ++bz)
                for (unsigned by = 0; by < grid.y; ++by)
                  for (unsigned bx = 0; bx < grid.x; ++bx) {
                    blockIdx = {bx, by, bz};
                    for (int w = 0; w < 8; ++w) g_warps[w].reset();
                    for (int t = 0; t < nt; ++t) {
                      g_tidx[t] = {static_cast<unsigned>(t % block.x),
                                   static_cast<unsigned>((t / block.x) % block.y),
                                   static_cast<unsigned>(t / (block.x * block.y))};
                      g_done[t] = g_at_bar[t] = g_at_warp[t] = false;
                      g_cp_pending[t].clear(); g_cp_groups[t].clear();
            #if defined(__aarch64__) && defined(__APPLE__)
                      uintptr_t sp_top = reinterpret_cast<uintptr_t>(g_stacks[t] + sizeof(g_stacks[t])) & ~uintptr_t(15);
                      sp_top -= 176;
                      std::memset(reinterpret_cast<void*>(sp_top), 0, 176);
                      reinterpret_cast<uintptr_t*>(sp_top)[11] = reinterpret_cast<uintptr_t>(&fiber_trampoline);
                      g_fsp[t] = reinterpret_cast<void*>(sp_top);
            #else
                      getcontext(&g_fctx[t]);
                      g_fctx[t].uc_stack.ss_sp = g_stacks[t];
                      g_fctx[t].uc_stack.ss_size = sizeof(g_stacks[t]);
                      g_fctx[t].uc_link = nullptr;
                      makecontext(&g_fctx[t], fiber_entry, 0);
            #endif
                    }
                    for (;;) {
                      bool progressed = false, any_live = false;
                      for (int t = 0; t < nt; ++t) {
                        if (g_done[t]) continue;
                        any_live = true;
                        if (!g_at_bar[t] && !g_at_warp[t]) {
                          g_cur_tid = t; progressed = true;
            #if defined(__aarch64__) && defined(__APPLE__)
                          w10c_fiber_swap(&g_sched_sp, g_fsp[t]);
            #else
                          swapcontext(&g_sched_ctx, &g_fctx[t]);
            #endif
                        }
                      }
                      if (!any_live) break;
                      if (!progressed) {
                        for (int t = 0; t < nt; ++t) g_at_bar[t] = false;
                      }
                    }
                  }
              g_active_fn = nullptr;
            }

            """
            + extracted
            + r"""

            extern "C" int check_dkv_bias_swizzle_zero_conflicts() {
              // Verify write banks (fixed p, k=0..31 & 32..63) and read banks (fixed wid, ns, gid=0..7, tid4=0..3)
              for (int p = 0; p < 16; ++p) {
                for (int k_half = 0; k_half < 2; ++k_half) {
                  uint32_t seen = 0u;
                  for (int kl = 0; kl < 32; ++kl) {
                    int k = k_half * 32 + kl;
                    int bank = (16 * (k & 1) + ta_swz_b_dkv_p(k, p)) & 31;
                    if ((seen >> bank) & 1u) return 1;
                    seen |= (1u << bank);
                  }
                }
              }
              for (int wid = 0; wid < 4; ++wid) {
                for (int ns = 0; ns < 4; ++ns) {
                  for (int off8 = 0; off8 <= 8; off8 += 8) {
                    uint32_t seen = 0u;
                    for (int lane = 0; lane < 32; ++lane) {
                      int gid = lane >> 2, tid4 = lane & 3;
                      int r = wid * 16 + gid + off8;
                      int p = ns * 4 + tid4;
                      int bank = (16 * (r & 1) + ta_swz_b_dkv_p(r, p)) & 31;
                      if ((seen >> bank) & 1u) return 2;
                      seen |= (1u << bank);
                    }
                  }
                }
              }
              return 0;
            }

            extern "C" void run_fused_planar_gate(
                const uint16_t* saved_o, const uint16_t* saved_o_res, const float* saved_lse,
                const uint8_t* seq_mask, const uint8_t* pair_mask, uint16_t* dy_to_do,
                const uint16_t* g_buf, const float* b_g, uint16_t* dg_buf,
                float* lse_log2, float* delta_f32,
                uint32_t L, uint32_t H, uint32_t D, uint8_t already_log2, uint8_t transposed, uint8_t check_mask) {
              const uint64_t qrows = static_cast<uint64_t>(L) * L * H;
              auto run_d = [&](auto dv_tag) {
                constexpr int DV = decltype(dv_tag)::value;
                constexpr uint32_t rpb = 128u / DV;
                const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((qrows + rpb - 1ULL) / rpb, 65535ULL));
                launch_cta(dim3(grid, 1, 1), dim3(128, 1, 1), [&]() {
                  if (check_mask) {
                    attn_gate_bwd_delta_from_planar_o_kernel<DV, true>(
                        reinterpret_cast<const bf*>(saved_o), reinterpret_cast<const bf*>(saved_o_res),
                        saved_lse, seq_mask, pair_mask, reinterpret_cast<bf*>(dy_to_do),
                        reinterpret_cast<const bf*>(g_buf), b_g, reinterpret_cast<bf*>(dg_buf),
                        lse_log2, delta_f32, L, H, already_log2, transposed);
                  } else {
                    attn_gate_bwd_delta_from_planar_o_kernel<DV, false>(
                        reinterpret_cast<const bf*>(saved_o), reinterpret_cast<const bf*>(saved_o_res),
                        saved_lse, nullptr, nullptr, reinterpret_cast<bf*>(dy_to_do),
                        reinterpret_cast<const bf*>(g_buf), b_g, reinterpret_cast<bf*>(dg_buf),
                        lse_log2, delta_f32, L, H, already_log2, transposed);
                  }
                });
              };
              if (D == 16u) run_d(std::integral_constant<int, 2>{});
              else if (D == 32u) run_d(std::integral_constant<int, 4>{});
              else run_d(std::integral_constant<int, 8>{});
            }

            extern "C" void run_dkv_tc(
                const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* do_b,
                const uint16_t* b_llh, const float* lse, const float* delta,
                const uint8_t* seq_mask, const uint8_t* pair_mask,
                uint16_t* dk, uint16_t* dv,
                uint32_t L, uint32_t H, uint32_t D, uint8_t tr, uint8_t unmasked, float scale, float scale_log2) {
              const dim3 grid((L + 63u) / 64u, H, L);
              launch_cta(grid, dim3(128, 1, 1), [&]() {
                if (D == 32u) {
                  if (unmasked) {
                    triattn_bwd_dkv_tc_kernel<32, false, true>(
                        reinterpret_cast<const bf*>(q), reinterpret_cast<const bf*>(k),
                        reinterpret_cast<const bf*>(v), reinterpret_cast<const bf*>(do_b),
                        reinterpret_cast<const bf*>(b_llh), lse, delta, nullptr, nullptr,
                        reinterpret_cast<bf*>(dk), reinterpret_cast<bf*>(dv), L, H, scale, scale_log2);
                  } else if (tr) {
                    triattn_bwd_dkv_tc_kernel<32, true, false>(
                        reinterpret_cast<const bf*>(q), reinterpret_cast<const bf*>(k),
                        reinterpret_cast<const bf*>(v), reinterpret_cast<const bf*>(do_b),
                        reinterpret_cast<const bf*>(b_llh), lse, delta, seq_mask, pair_mask,
                        reinterpret_cast<bf*>(dk), reinterpret_cast<bf*>(dv), L, H, scale, scale_log2);
                  } else {
                    triattn_bwd_dkv_tc_kernel<32, false, false>(
                        reinterpret_cast<const bf*>(q), reinterpret_cast<const bf*>(k),
                        reinterpret_cast<const bf*>(v), reinterpret_cast<const bf*>(do_b),
                        reinterpret_cast<const bf*>(b_llh), lse, delta, seq_mask, pair_mask,
                        reinterpret_cast<bf*>(dk), reinterpret_cast<bf*>(dv), L, H, scale, scale_log2);
                  }
                } else {
                  if (unmasked) {
                    triattn_bwd_dkv_tc_kernel<16, false, true>(
                        reinterpret_cast<const bf*>(q), reinterpret_cast<const bf*>(k),
                        reinterpret_cast<const bf*>(v), reinterpret_cast<const bf*>(do_b),
                        reinterpret_cast<const bf*>(b_llh), lse, delta, nullptr, nullptr,
                        reinterpret_cast<bf*>(dk), reinterpret_cast<bf*>(dv), L, H, scale, scale_log2);
                  } else {
                    triattn_bwd_dkv_tc_kernel<16, true, false>(
                        reinterpret_cast<const bf*>(q), reinterpret_cast<const bf*>(k),
                        reinterpret_cast<const bf*>(v), reinterpret_cast<const bf*>(do_b),
                        reinterpret_cast<const bf*>(b_llh), lse, delta, seq_mask, pair_mask,
                        reinterpret_cast<bf*>(dk), reinterpret_cast<bf*>(dv), L, H, scale, scale_log2);
                  }
                }
              });
            }

            extern "C" void run_dkv_tc_m2(
                const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* do_b,
                const uint16_t* b_llh, const float* lse, const float* delta,
                uint16_t* dk, uint16_t* dv,
                uint32_t L, uint32_t H, float scale, float scale_log2) {
              const dim3 grid((L + 63u) / 64u, H, (L + 1u) / 2u);
              launch_cta(grid, dim3(128, 1, 1), [&]() {
                triattn_bwd_dkv_tc_m2_unmasked_kernel(
                    reinterpret_cast<const bf*>(q), reinterpret_cast<const bf*>(k),
                    reinterpret_cast<const bf*>(v), reinterpret_cast<const bf*>(do_b),
                    reinterpret_cast<const bf*>(b_llh), lse, delta,
                    reinterpret_cast<bf*>(dk), reinterpret_cast<bf*>(dv), L, H, scale, scale_log2);
              });
            }

            extern "C" void run_fused_accum_tr_dbwb4(
                const uint16_t* t0, const uint16_t* t1, const uint16_t* t2, const uint16_t* t3,
                const uint16_t* db_llh, const uint16_t* w_b, float* dst_f32, uint32_t L) {
              const dim3 grid((L + 7u) / 8u, (L + 7u) / 8u, 1u);
              launch_cta(grid, dim3(256, 1, 1), [&]() {
                fused_accum_transpose_ll_01_f32_dbwb4_kernel(
                    reinterpret_cast<const bf*>(t0), reinterpret_cast<const bf*>(t1),
                    reinterpret_cast<const bf*>(t2), reinterpret_cast<const bf*>(t3),
                    reinterpret_cast<const bf*>(db_llh), reinterpret_cast<const bf*>(w_b),
                    dst_f32, L);
              });
            }

            extern "C" void run_norm_bwd_dbwb4(
                const uint16_t* x_in, const float* stats, const void* dy_primary,
                const uint16_t* t1, const uint16_t* t2, const uint16_t* t3,
                const uint16_t* db_llh, const uint16_t* w_b, const uint16_t* res_grad,
                uint16_t* dx_in, uint64_t num_rows, uint8_t norm_kind, uint8_t has_scale,
                const float* gamma, uint8_t accum_dst, uint8_t dy_is_f32) {
              const unsigned grid = static_cast<unsigned>((num_rows + 15ULL) / 16ULL);
              launch_cta(dim3(grid, 1, 1), dim3(256, 1, 1), [&]() {
                if (dy_is_f32) {
                  norm_bwd_subwarp_vec_dbwb4_kernel<true>(
                      reinterpret_cast<const bf*>(x_in), stats, dy_primary,
                      nullptr, nullptr, nullptr,
                      reinterpret_cast<const bf*>(db_llh), reinterpret_cast<const bf*>(w_b),
                      reinterpret_cast<const bf*>(res_grad), reinterpret_cast<bf*>(dx_in),
                      num_rows, norm_kind, has_scale, gamma, accum_dst);
                } else {
                  norm_bwd_subwarp_vec_dbwb4_kernel<false>(
                      reinterpret_cast<const bf*>(x_in), stats, dy_primary,
                      reinterpret_cast<const bf*>(t1), reinterpret_cast<const bf*>(t2),
                      reinterpret_cast<const bf*>(t3),
                      reinterpret_cast<const bf*>(db_llh), reinterpret_cast<const bf*>(w_b),
                      reinterpret_cast<const bf*>(res_grad), reinterpret_cast<bf*>(dx_in),
                      num_rows, norm_kind, has_scale, gamma, accum_dst);
                }
              });
            }

            extern "C" void run_apb_b1_compare(
                const uint16_t* qkvg, const uint16_t* bias_hll, const float* do_f32,
                const float* lse_bhl, const float* delta_blh, const uint8_t* seq_mask,
                uint16_t* dqkvg_fused, uint16_t* db_fused,
                uint16_t* dqkvg_ref, uint16_t* db_ref,
                uint32_t L, uint32_t H, uint32_t D, float scale) {
              const uint64_t qrows = static_cast<uint64_t>(H) * L;
              const unsigned grid = static_cast<unsigned>((qrows + 3ULL) / 4ULL);
              launch_cta(dim3(grid, 1, 1), dim3(128, 1, 1), [&]() {
                single_apb_bwd_dq_db_b1_kernel(
                    reinterpret_cast<const bf*>(qkvg), reinterpret_cast<const bf*>(bias_hll),
                    do_f32, lse_bhl, delta_blh, seq_mask, nullptr,
                    reinterpret_cast<bf*>(dqkvg_fused), reinterpret_cast<bf*>(db_fused),
                    L, H, D, scale, -1e6f);
              });
              launch_cta(dim3(grid, 1, 1), dim3(128, 1, 1), [&]() {
                single_apb_bwd_dq_det_kernel(
                    reinterpret_cast<const bf*>(qkvg), reinterpret_cast<const bf*>(bias_hll),
                    do_f32, lse_bhl, delta_blh, seq_mask, nullptr,
                    reinterpret_cast<bf*>(dqkvg_ref), 1u, L, H, D, scale, -1e6f);
              });
              const dim3 db_grid((static_cast<unsigned>(H) * L * L + 3u) / 4u, 1, 1);
              launch_cta(db_grid, dim3(128, 1, 1), [&]() {
                single_apb_bwd_db_det_kernel(
                    reinterpret_cast<const bf*>(qkvg), reinterpret_cast<const bf*>(bias_hll),
                    do_f32, lse_bhl, delta_blh, seq_mask, nullptr,
                    reinterpret_cast<bf*>(db_ref), 1u, L, H, D, scale, -1e6f);
              });
            }
            """
        ),
        encoding="utf-8",
    )
    so_path = tmp_path / "libw10c_sim.so"
    comp = subprocess.run(
        [
            "clang++", "-std=c++20", "-shared", "-fPIC", "-O2",
            "-Wall", "-Wextra", "-Wno-unused-function", "-Wno-unknown-pragmas",
            str(sim_cpp), "-o", str(so_path),
        ],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, f"Fiber sim compile failed:\n{comp.stderr}"
    return ctypes.CDLL(str(so_path))


def _p(arr: np.ndarray | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(0 if arr is None else arr.ctypes.data)


def test_w10c_fiber_sim_fused_kernels_and_dkv_m2(tmp_path: Path) -> None:
    """Execute actual extracted CUDA kernels in the fiber simulator against FP64 references."""
    lib = _build_w10c_fiber_lib(tmp_path)
    assert lib.check_dkv_bias_swizzle_zero_conflicts() == 0

    rng = np.random.default_rng(20261227)

    # 1) Fused planar O+LSE+mask+gate_bwd+delta across D in {16, 32, 64}, start/end, mask/unmask, O_res, b_g.
    for D in (16, 32, 64):
        for ending in (0, 1):
            for masked in (False, True):
                for use_ores in (False, True):
                    for already_log2 in (0, 1):
                        L = 17 if D == 32 else 12
                        H = 4 if D == 32 else 3
                        L2 = L * L
                        saved_o_f = rng.normal(0, 0.5, (H, L2, D)).astype(np.float32)
                        ores_f = rng.normal(0, 0.02, (H, L2, D)).astype(np.float32) if use_ores else None
                        saved_o = _f32_to_bf16_u16(saved_o_f)
                        saved_ores = _f32_to_bf16_u16(ores_f) if use_ores else None
                        lse_f = rng.normal(0.5, 1.0, (H, L2)).astype(np.float32)
                        lse_f[0, 3] = -1e38  # sentinel test
                        dy_in = _f32_to_bf16_u16(rng.normal(0, 0.5, (L2, H, D)).astype(np.float32))
                        g_in = _f32_to_bf16_u16(rng.normal(0, 0.8, (L2, H, D)).astype(np.float32))
                        b_g = rng.normal(0, 0.3, (H, D)).astype(np.float32) if (D == 32) else None
                        seq_m = rng.integers(0, 2, size=L, dtype=np.uint8) if masked else None
                        if masked:
                            seq_m[0] = 1
                            seq_m[-1] = 0
                        pair_m = rng.integers(0, 2, size=(L, L), dtype=np.uint8) if (masked and ending == 1) else None

                        dy_buf = dy_in.copy()
                        dg_buf = np.zeros_like(dy_in)
                        lse_out = np.zeros((L2, H), dtype=np.float32)
                        delta_out = np.zeros((L2, H), dtype=np.float32)
                        lib.run_fused_planar_gate(
                            _p(saved_o), _p(saved_ores), _p(lse_f), _p(seq_m), _p(pair_m),
                            _p(dy_buf), _p(g_in), _p(b_g), _p(dg_buf), _p(lse_out), _p(delta_out),
                            ctypes.c_uint32(L), ctypes.c_uint32(H), ctypes.c_uint32(D),
                            ctypes.c_uint8(already_log2), ctypes.c_uint8(ending),
                            ctypes.c_uint8(1 if masked else 0),
                        )

                        # Independent FP64 reference
                        ov = _bf16_u16_to_f64(saved_o).transpose(1, 0, 2)
                        if use_ores:
                            ov = ov + _bf16_u16_to_f64(saved_ores).transpose(1, 0, 2)
                        dy_ref = _bf16_u16_to_f64(dy_in)
                        g_ref = _bf16_u16_to_f64(g_in)
                        if b_g is not None:
                            g_ref = g_ref + b_g.astype(np.float64)[None, :, :]
                        sig = 1.0 / (1.0 + np.exp(-g_ref))
                        do_ref = dy_ref * sig
                        dg_ref = dy_ref * ov * sig * (1.0 - sig)
                        delta_ref = np.sum(do_ref * ov, axis=-1)
                        lse_ref = lse_f.T.astype(np.float64) * (1.0 if already_log2 else math.log2(math.e))
                        valid = np.isfinite(lse_f.T) & (lse_f.T > -1e37) & (lse_f.T < 1e37)
                        if masked:
                            for r in range(L2):
                                r0, r1 = divmod(r, L)
                                ii, jj = (r1, r0) if ending else (r0, r1)
                                if seq_m[ii] == 0 or seq_m[jj] == 0:
                                    valid[r, :] = False
                                if pair_m is not None and pair_m[ii, jj] == 0:
                                    valid[r, :] = False
                        do_ref[~valid] = 0.0
                        dg_ref[~valid] = 0.0
                        delta_ref[~valid] = 0.0
                        lse_ref[~valid] = -np.finfo(np.float32).max

                        assert _cos_sim(_bf16_u16_to_f64(dy_buf), do_ref) > 0.99995
                        assert _cos_sim(_bf16_u16_to_f64(dg_buf), dg_ref) > 0.99995
                        assert _cos_sim(delta_out, delta_ref) > 0.99995
                        np.testing.assert_allclose(lse_out[valid], lse_ref[valid], rtol=1e-5, atol=1e-5)
                        assert np.all(lse_out[~valid] == -np.finfo(np.float32).max)
                        assert np.all(dy_buf[~valid] == 0)
                        assert np.all(dg_buf[~valid] == 0)
                        assert np.all(delta_out[~valid] == 0.0)

    # 2) triattn_bwd_dkv_tc_kernel (unmasked & masked, D=16/32) + triattn_bwd_dkv_tc_m2_unmasked_kernel
    for L, H, D, masked in ((32, 4, 32, False), (33, 4, 32, False), (65, 2, 32, False), (35, 3, 32, True), (33, 2, 16, False)):
        q_u = _f32_to_bf16_u16(rng.normal(0, 0.5, (L, L, H, D)).astype(np.float32))
        k_u = _f32_to_bf16_u16(rng.normal(0, 0.5, (L, L, H, D)).astype(np.float32))
        v_u = _f32_to_bf16_u16(rng.normal(0, 0.5, (L, L, H, D)).astype(np.float32))
        do_u = _f32_to_bf16_u16(rng.normal(0, 0.5, (L, L, H, D)).astype(np.float32))
        b_u = _f32_to_bf16_u16(rng.normal(0, 0.3, (L, L, H)).astype(np.float32))
        scale = 1.0 / math.sqrt(D)
        scale_log2 = scale * math.log2(math.e)
        seq_m = rng.integers(0, 2, size=L, dtype=np.uint8) if masked else None
        if masked:
            seq_m[0] = 1
            seq_m[1] = 1
            seq_m[-1] = 0
        pair_m = rng.integers(0, 2, size=(L, L), dtype=np.uint8) if masked else None

        q64 = _bf16_u16_to_f64(q_u)
        k64 = _bf16_u16_to_f64(k_u)
        v64 = _bf16_u16_to_f64(v_u)
        do64 = _bf16_u16_to_f64(do_u)
        b64 = _bf16_u16_to_f64(b_u)

        lse_log2 = np.full((L, L, H), -np.finfo(np.float32).max, dtype=np.float32)
        delta_f = np.zeros((L, L, H), dtype=np.float32)
        dk_ref = np.zeros((L, L, H, D), dtype=np.float64)
        dv_ref = np.zeros((L, L, H, D), dtype=np.float64)

        for outer in range(L):
            for h in range(H):
                valid_k = np.ones(L, dtype=bool)
                if masked:
                    valid_k &= (seq_m[outer] != 0) & (seq_m != 0)
                    valid_k &= (pair_m[:, outer] != 0)  # ending=1 transposed mask
                if not np.any(valid_k):
                    continue
                S = (q64[outer, :, h, :] @ k64[outer, :, h, :].T) * scale + b64[:, :, h]
                S[:, ~valid_k] = -np.inf
                m = np.max(S, axis=-1, keepdims=True)
                P = np.exp(S - m)
                denom = np.sum(P, axis=-1, keepdims=True)
                P = P / denom
                P[~valid_k, :] = 0.0
                lse_nat = (m + np.log(denom))[:, 0]
                O = P @ v64[outer, :, h, :]
                dlt = np.sum(do64[outer, :, h, :] * O, axis=-1)
                dP = do64[outer, :, h, :] @ v64[outer, :, h, :].T
                dS = P * (dP - dlt[:, None])
                dv_ref[outer, :, h, :] = P.T @ do64[outer, :, h, :]
                dk_ref[outer, :, h, :] = (dS.T @ q64[outer, :, h, :]) * scale
                lse_vals = (lse_nat * math.log2(math.e)).astype(np.float32)
                lse_vals[~valid_k] = -np.finfo(np.float32).max
                lse_log2[outer, :, h] = lse_vals
                dlt[~valid_k] = 0.0
                delta_f[outer, :, h] = dlt.astype(np.float32)

        dk_out = np.zeros_like(q_u)
        dv_out = np.zeros_like(q_u)
        lib.run_dkv_tc(
            _p(q_u), _p(k_u), _p(v_u), _p(do_u), _p(b_u), _p(lse_log2), _p(delta_f),
            _p(seq_m), _p(pair_m), _p(dk_out), _p(dv_out),
            ctypes.c_uint32(L), ctypes.c_uint32(H), ctypes.c_uint32(D),
            ctypes.c_uint8(1 if masked else 0), ctypes.c_uint8(0 if masked else 1),
            ctypes.c_float(scale), ctypes.c_float(scale_log2),
        )
        assert _cos_sim(_bf16_u16_to_f64(dk_out), dk_ref) > 0.9999
        assert _cos_sim(_bf16_u16_to_f64(dv_out), dv_ref) > 0.9999

        if (not masked) and D == 32:
            dk_m2_a = np.zeros_like(q_u)
            dv_m2_a = np.zeros_like(q_u)
            dk_m2_b = np.zeros_like(q_u)
            dv_m2_b = np.zeros_like(q_u)
            lib.run_dkv_tc_m2(
                _p(q_u), _p(k_u), _p(v_u), _p(do_u), _p(b_u), _p(lse_log2), _p(delta_f),
                _p(dk_m2_a), _p(dv_m2_a), ctypes.c_uint32(L), ctypes.c_uint32(H),
                ctypes.c_float(scale), ctypes.c_float(scale_log2),
            )
            lib.run_dkv_tc_m2(
                _p(q_u), _p(k_u), _p(v_u), _p(do_u), _p(b_u), _p(lse_log2), _p(delta_f),
                _p(dk_m2_b), _p(dv_m2_b), ctypes.c_uint32(L), ctypes.c_uint32(H),
                ctypes.c_float(scale), ctypes.c_float(scale_log2),
            )
            assert _cos_sim(_bf16_u16_to_f64(dk_m2_a), dk_ref) > 0.9999
            assert _cos_sim(_bf16_u16_to_f64(dv_m2_a), dv_ref) > 0.9999
            # Exact bitwise determinism across repeated runs & exact parity vs single-outer kernel!
            assert np.array_equal(dk_m2_a, dk_m2_b)
            assert np.array_equal(dv_m2_a, dv_m2_b)
            assert np.array_equal(dk_m2_a, dk_out)
            assert np.array_equal(dv_m2_a, dv_out)

    # 3) Fused db_llh@w_b kernels (eliminating K=4 align1 GEMM & z_tmp HBM traffic)
    for L in (17, 33):
        L2 = L * L
        C = 128
        t = [_f32_to_bf16_u16(rng.normal(0, 0.3, (L2, C)).astype(np.float32)) for _ in range(4)]
        db_llh = _f32_to_bf16_u16(rng.normal(0, 0.3, (L2, 4)).astype(np.float32))
        w_b = _f32_to_bf16_u16(rng.normal(0, 0.3, (4, C)).astype(np.float32))
        dbwb_ref = _bf16_u16_to_f64(db_llh) @ _bf16_u16_to_f64(w_b)
        sum4_ref = sum(_bf16_u16_to_f64(x) for x in t)

        # 3a) fused_accum_transpose_ll_01_f32_dbwb4_kernel
        dst_f32 = np.zeros((L, L, C), dtype=np.float32)
        lib.run_fused_accum_tr_dbwb4(
            _p(t[0]), _p(t[1]), _p(t[2]), _p(t[3]), _p(db_llh), _p(w_b), _p(dst_f32), ctypes.c_uint32(L)
        )
        tr_ref = (sum4_ref + dbwb_ref).reshape(L, L, C).transpose(1, 0, 2)
        assert _cos_sim(dst_f32, tr_ref) > 0.999999

        # 3b) norm_bwd_subwarp_vec_dbwb4_kernel<{false, true}> across LN / RMS / Identity
        x_f = rng.normal(0.2, 0.7, (L2, C)).astype(np.float32)
        x_u = _f32_to_bf16_u16(x_f)
        x64 = _bf16_u16_to_f64(x_u)
        res_u = _f32_to_bf16_u16(rng.normal(0, 0.2, (L2, C)).astype(np.float32))
        res64 = _bf16_u16_to_f64(res_u)
        gamma = rng.normal(1.0, 0.2, C).astype(np.float32)
        for dy_is_f32 in (0, 1):
            dy_f32_in = rng.normal(0, 0.4, (L2, C)).astype(np.float32) if dy_is_f32 else None
            dy64 = (dy_f32_in.astype(np.float64) if dy_is_f32 else sum4_ref) + dbwb_ref
            for norm_kind in (0, 1, 2):
                if norm_kind == 0:
                    mean = np.mean(x64, axis=-1)
                    rstd = 1.0 / np.sqrt(np.mean((x64 - mean[:, None]) ** 2, axis=-1) + 1e-5)
                elif norm_kind == 1:
                    mean = np.zeros(L2, dtype=np.float64)
                    rstd = 1.0 / np.sqrt(np.mean(x64 ** 2, axis=-1) + 1e-5)
                else:
                    mean = np.zeros(L2, dtype=np.float64)
                    rstd = np.ones(L2, dtype=np.float64)
                stats = np.stack([mean, rstd], axis=-1).astype(np.float32)
                dx_out = np.zeros_like(x_u)
                lib.run_norm_bwd_dbwb4(
                    _p(x_u), _p(stats), _p(dy_f32_in if dy_is_f32 else t[0]),
                    _p(t[1]), _p(t[2]), _p(t[3]), _p(db_llh), _p(w_b), _p(res_u), _p(dx_out),
                    ctypes.c_uint64(L2), ctypes.c_uint8(norm_kind), ctypes.c_uint8(1),
                    _p(gamma), ctypes.c_uint8(0), ctypes.c_uint8(dy_is_f32),
                )
                if norm_kind == 2:
                    dx_ref = dy64 + res64
                else:
                    dy_g = dy64 * gamma.astype(np.float64)[None, :]
                    xhat = (x64 - stats[:, 0:1].astype(np.float64)) * stats[:, 1:2].astype(np.float64)
                    s1 = np.mean(dy_g, axis=-1, keepdims=True) if norm_kind == 0 else 0.0
                    s2 = np.mean(dy_g * xhat, axis=-1, keepdims=True)
                    dx_ref = stats[:, 1:2].astype(np.float64) * (dy_g - s1 - xhat * s2) + res64
                assert _cos_sim(_bf16_u16_to_f64(dx_out), dx_ref) > 0.99995

    # 4) Tightened single_apb_bwd_dq_db_b1_kernel bitwise parity vs dq_det + db_det
    for D in (24, 32, 64):
        for L in (19, 37):
            H = 4
            HD = H * D
            qkvg = _f32_to_bf16_u16(rng.normal(0, 0.5, (L, 4 * HD)).astype(np.float32))
            bias_hll = _f32_to_bf16_u16(rng.normal(0, 0.3, (H, L, L)).astype(np.float32))
            do_f = rng.normal(0, 0.5, (L, HD)).astype(np.float32)
            lse_bhl = rng.normal(0.5, 0.8, (H, L)).astype(np.float32)
            lse_bhl[0, 2] = -1e38
            delta_blh = rng.normal(0, 0.5, (L, H)).astype(np.float32)
            seq_m = rng.integers(0, 2, size=L, dtype=np.uint8)
            seq_m[0] = 1
            seq_m[-1] = 0
            dq_f = np.zeros_like(qkvg)
            db_f = np.zeros_like(bias_hll)
            dq_r = np.zeros_like(qkvg)
            db_r = np.zeros_like(bias_hll)
            lib.run_apb_b1_compare(
                _p(qkvg), _p(bias_hll), _p(do_f), _p(lse_bhl), _p(delta_blh), _p(seq_m),
                _p(dq_f), _p(db_f), _p(dq_r), _p(db_r),
                ctypes.c_uint32(L), ctypes.c_uint32(H), ctypes.c_uint32(D),
                ctypes.c_float(1.0 / math.sqrt(D)),
            )
            assert np.array_equal(dq_f, dq_r)
            assert np.array_equal(db_f, db_r)


def test_w10c_5arch_2compiler_werror(tmp_path: Path) -> None:
    """Verify C++20 -Wall -Wextra -Werror across 5 archs x 2 compilers + CUDA hygiene."""
    bwd_src = BWD_TU.read_text(encoding="utf-8")
    assert "LicenseRef-AriaxBio-SAL-1.2" in bwd_src
    for forbidden in ("atomicAdd(", "cudaMalloc(", "getenv(", "cudaDeviceSynchronize("):
        assert forbidden not in bwd_src, f"Forbidden token in pairformer_bwd_tu.cu: {forbidden}"
    assert "cudaStreamIsCapturing(" in bwd_src
    assert "launch_dkv_tc_m2_unmasked(" in bwd_src
    assert "attn_gate_bwd_delta_from_planar_o_kernel" in bwd_src
    assert "fused_accum_transpose_ll_01_f32_dbwb4_kernel" in bwd_src
    assert "norm_bwd_subwarp_vec_dbwb4_kernel" in bwd_src

    stub = tmp_path / "hdr_check.cpp"
    stub.write_text(
        '#include "core/kernels/common/pairformer_bwd.cuh"\n'
        '#include "core/engine/pairformer_engine.h"\n'
        "int main() { return 0; }\n",
        encoding="utf-8",
    )
    for cc in ("clang++", "g++-16"):
        for arch in (80, 86, 89, 90, 120):
            obj = tmp_path / f"pf_eng_{cc}_{arch}.o"
            cmd = [
                cc, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2",
                "-DTC2_HAS_CUDA=0", f"-DTC2_ARCH_ID={arch}",
                f"-I{ABI_DIR}", f"-I{CORE_DIR / 'core'}",
                "-c", str(ENG_CPP), "-o", str(obj),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert res.returncode == 0, f"{cc} sm_{arch} failed:\n{res.stderr}"
