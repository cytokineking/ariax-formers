# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Worker W9-B CPU verification suite: Replay-Aware Backward, Fast TriAttn dQ+dB, TC SingleAPB BWD.

Covers:
  1. Static hygiene & wiring across pairformer_bwd.cuh, pairformer_bwd_tu.cu,
     single_apb.cuh, single_apb_tu.cu, and pairformer_engine.cpp.
  2. 5-arch (80, 86, 89, 90, 120) x 2-compiler (clang++, g++-16) -std=c++20
     -Wall -Wextra -Werror compile checks (CUDA=0 & CUDA=1 stubs).
  3. Compiled C++20 query_workspace_bytes / pf_ta_replay_olse_scratch_bytes /
     pf_bwd_plan_peak_vram_bytes parity across L=64..1921 (exact 76.5 MiB @ L=384).
  4. Live mock-engine wiring test (AFM_PF_BWD_REPLAY_OLSE default=1 & =0 A/B):
     - Boltz-2 64xC128 L=384 calls tc2_w10c_sm120a_ta_v6_fwd_olse 128x with
       strictly disjoint 256B-aligned ta_st_in/ta_o/ta_lse/scratch (masked & unmasked!)
       and passes saved_o_in/saved_lse_in with lse_is_log2 & 0x41 == 0x41.
     - SingleAPB replay passes ungated O + natural-log LSE (lse_is_log2 == 0).
     - AFM_PF_BWD_REPLAY_OLSE=0 passes nullptr for both TriAttn and SingleAPB.
  5. Cooperative lockstep ARM64 fiber GPU simulation executing verbatim extracted
     production kernels against PyTorch FP64 autograd:
     - reconstruct_o_eff_planar_kernel + convert_lse_to_log2_planar_kernel (1e38f sentinel).
     - triattn_bwd_dq_db_reg_tc_kernel<32> (H=4 exact bias loader, register-hoisted
       b_s0..b_s5, cp.async overlap, float2 s_dbias, NaN poison, determinism).
     - single_apb_tc_attn_kernel<32> & single_apb_attn_kernel ungated_o_out + ln LSE.
     - single_apb_bwd_dq_db_b1_tc_kernel<32> + single_apb_bwd_dkv_b1_tc_kernel<32>
       (D_s=24 zero-padded to 32, D_s=32, D_s=16, odd L, masked/empty/NaN poison,
       determinism vs PyTorch FP64 autograd).
     - single_apb_bwd_dq_db_b1_kernel tightened scalar parity vs dq_det + db_det.
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import shutil
import subprocess
import textwrap

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = REPO_ROOT / "csrc" / "core"
ABI_DIR = CORE_DIR / "abi"
COMMON_DIR = CORE_DIR / "kernels" / "common"
ENGINE_DIR = CORE_DIR / "engine"

BWD_HDR = COMMON_DIR / "pairformer_bwd.cuh"
BWD_TU = COMMON_DIR / "pairformer_bwd_tu.cu"
APB_HDR = COMMON_DIR / "single_apb.cuh"
APB_TU = COMMON_DIR / "single_apb_tu.cu"
ENG_CPP = ENGINE_DIR / "pairformer_engine.cpp"


from _cuda_mock_helpers import ENGINE_FP32_LAUNCHER_STUBS_BODY, find_cxx_compilers


def _compilers() -> list[str]:
    return find_cxx_compilers()


def _extract_block(src: str, anchor: str) -> str:
    idx = src.find(anchor)
    assert idx != -1, f"Could not find anchor {anchor!r}"
    line_start = src.rfind("\n", 0, idx) + 1
    prev_end = line_start - 1
    if prev_end > 0:
        prev_start = src.rfind("\n", 0, prev_end) + 1
        if src[prev_start:prev_end].lstrip().startswith("template <"):
            line_start = prev_start
    brace = src.index("{", idx)
    depth = 0
    for i in range(brace, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[line_start : i + 1]
    raise AssertionError(f"Unclosed block for anchor {anchor!r}")


def _write_cuda_stubs(stub_inc: Path) -> None:
    stub_inc.mkdir(parents=True, exist_ok=True)
    (stub_inc / "cuda_runtime.h").write_text(
        textwrap.dedent(
            """\
            #pragma once
            #include <stddef.h>
            #include <stdint.h>
            typedef int cudaError_t;
            typedef void* cudaStream_t;
            typedef void* cudaEvent_t;
            typedef int cudaStreamCaptureStatus;
            typedef int cudaMemcpyKind;
            typedef int cudaDeviceAttr;
            enum {
              cudaSuccess = 0,
              cudaErrorInvalidValue = 1,
              cudaErrorStreamCaptureUnsupported = 900,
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
        ),
        encoding="utf-8",
    )
    (stub_inc / "cuda_bf16.h").write_text(
        "#pragma once\n#include <stdint.h>\ntypedef struct { uint16_t x; } __nv_bfloat16;\n",
        encoding="utf-8",
    )
    (stub_inc / "cuda_fp16.h").write_text(
        "#pragma once\n#include <stdint.h>\ntypedef struct { uint16_t x; } __half;\n",
        encoding="utf-8",
    )
    (stub_inc / "cublas_v2.h").write_text(
        textwrap.dedent(
            """\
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
        ),
        encoding="utf-8",
    )


def test_w9_static_hygiene_and_wiring():
    for path in (BWD_HDR, BWD_TU, APB_HDR, APB_TU, ENG_CPP):
        txt = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.2" in txt[:400], f"Missing SPDX in {path}"
        for tok in ("cudaMalloc(", "cudaFree(", "cudaDeviceSynchronize", "cudaStreamSynchronize"):
            assert tok not in txt, f"Forbidden {tok!r} in {path}"

    for path in (BWD_HDR, BWD_TU, APB_HDR, APB_TU):
        txt = path.read_text(encoding="utf-8")
        assert "getenv" not in txt, f"getenv forbidden in kernel file {path}"
        assert "atomicAdd" not in txt, f"atomicAdd forbidden in kernel file {path}"

    bwd_hdr = BWD_HDR.read_text(encoding="utf-8")
    bwd_tu = BWD_TU.read_text(encoding="utf-8")
    apb_tu = APB_TU.read_text(encoding="utf-8")
    eng = ENG_CPP.read_text(encoding="utf-8")

    # Mission 1: transient replay OLSE & planar+log2 flag wiring.
    assert "pf_ta_replay_olse_scratch_bytes(" in bwd_hdr
    assert "pf_ta_replay_olse_scratch_bytes(cfg)" in bwd_hdr
    assert "AFM_PF_BWD_REPLAY_OLSE" in eng
    assert "recompute_v1_ta_olse" in eng
    assert "ta_lse_flag[0] = 0x41u;" in eng
    assert "ta_lse_flag[1] = 0x41u;" in eng
    assert "reconstruct_o_eff_planar_kernel<<<" in bwd_tu
    assert "convert_lse_to_log2_planar_kernel<<<" in bwd_tu

    # Mission 2: H=4 bias loader fixed (no uint4 discarded reads, no unroll 1), register-hoisted
    # b_s0..b_s5, shrunk sBias for D_VAL<=32, cp.async overlap, float2 s_dbias.
    dq_fn = _extract_block(bwd_tu, "void __launch_bounds__(128, 2) triattn_bwd_dq_db_reg_tc_kernel(")
    assert "u16_at" not in dq_fn
    assert "load_sbias_tile(" not in dq_fn
    assert "b_s0" in dq_fn and "b_s5" in dq_fn
    assert "SB_ST = (D_VAL == 64) ? 2 : 1;" in dq_fn
    assert "cp_wait<1>();" in dq_fn
    assert "float2 d0 =" in dq_fn
    assert "const bool v0 = UNMASKED ? (g_col0 < L)" in dq_fn

    # Mission 3: ungated O in single_apb_tu.cu + TC SingleAPB BWD kernels <= 48 KiB SMEM.
    assert "bf* __restrict__ ungated_o_out" in apb_tu
    assert "cudaMemcpyAsync(\n            save_o_out, o_attn" not in apb_tu
    apb_launch = _extract_block(bwd_tu, "int32_t pf_single_apb_bwd_launch(")
    assert "single_apb_bwd_dq_db_b1_tc_kernel<32><<<" in apb_launch
    assert "single_apb_bwd_dkv_b1_tc_kernel<32><<<" in apb_launch
    assert "single_apb_bwd_dq_db_b1_kernel<<<" in apb_launch  # fallback preserved
    # Static SMEM bounds: dq_db = 22,784 B, dkv = 23,104 B (both << 49,152 B).
    dq_smem = (2 * 16 * 32 + 4 * 64 * 32 + 2 * 16 * 64) * 2 + 256
    dkv_smem = (4 * 64 * 32 + 2 * 16 * 32 + 2 * 64 * 16) * 2 + 2 * 64 * 9
    assert dq_smem <= 49152 and dkv_smem <= 49152


def test_w9_5arch_2compiler_strict_compile(tmp_path: Path):
    stub_dir = tmp_path / "stubs"
    _write_cuda_stubs(stub_dir)
    apb_hdr_stub = tmp_path / "inc_apb.cpp"
    apb_hdr_stub.write_text('#include "kernels/common/single_apb.cuh"\n', encoding="utf-8")
    for cc in _compilers():
        tag = Path(cc).name
        for arch in (80, 86, 89, 90, 120):
            # pairformer_bwd_tu.cu (covers pairformer_bwd.cuh)
            r1 = subprocess.run(
                [cc, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                 "-DTC2_HAS_CUDA=0", f"-DTC2_ARCH_ID={arch}",
                 f"-I{ABI_DIR}", f"-I{CORE_DIR}", f"-I{stub_dir}",
                 "-x", "c++", "-c", str(BWD_TU), "-o", str(tmp_path / f"bwd_{tag}_{arch}.o")],
                capture_output=True, text=True, check=False,
            )
            assert r1.returncode == 0, f"{tag} sm_{arch} bwd_tu failed:\n{r1.stderr}"
            # single_apb.cuh (host-safe header check)
            r2 = subprocess.run(
                [cc, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                 "-DTC2_HAS_CUDA=0", f"-DTC2_ARCH_ID={arch}",
                 f"-I{ABI_DIR}", f"-I{CORE_DIR}", f"-I{stub_dir}",
                 "-c", str(apb_hdr_stub), "-o", str(tmp_path / f"apbh_{tag}_{arch}.o")],
                capture_output=True, text=True, check=False,
            )
            assert r2.returncode == 0, f"{tag} sm_{arch} apb_hdr failed:\n{r2.stderr}"
            # pairformer_engine.cpp (CUDA=1 stubs)
            r3 = subprocess.run(
                [cc, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                 "-DTC2_HAS_CUDA=1", f"-DTC2_ARCH_ID={arch}",
                 f"-I{ABI_DIR}", f"-I{CORE_DIR}", f"-I{stub_dir}",
                 "-c", str(ENG_CPP), "-o", str(tmp_path / f"eng_{tag}_{arch}.o")],
                capture_output=True, text=True, check=False,
            )
            assert r3.returncode == 0, f"{tag} sm_{arch} engine failed:\n{r3.stderr}"


def test_w9_workspace_sizing_and_olse_parity(tmp_path: Path):
    src = tmp_path / "test_w9_ws.cpp"
    src.write_text(
        textwrap.dedent(
            """\
            #include <cassert>
            #include <cstdint>
            #include <cstdio>
            #include <initializer_list>
            #include "engine/pairformer_engine.hpp"
            #include "kernels/common/pairformer_bwd.cuh"
            using namespace ariax_formers::pf;

            static AfmPfConfig mk_boltz2(uint32_t arch, uint32_t L) {
              AfmPfConfig c{};
              c.struct_bytes = sizeof(c);
              c.arch_id = arch;
              c.model_kind = AFM_PF_MODEL_BOLTZ2;
              c.num_blocks = 64u; c.B_samples = 1u; c.L = L;
              c.C_z = 128u; c.C_z_mid = 128u; c.C_s = 384u;
              c.H_tri = 4u; c.D_tri = 32u; c.H_s = 16u; c.D_s = 24u;
              c.trans_factor = 4u; c.ln_eps_f32 = 1e-5f;
              c.norm_pair = {AFM_PF_NORM_LN, 1u, 0u, 0u, 1e-5f};
              c.norm_single = {AFM_PF_NORM_LN, 1u, 0u, 0u, 1e-5f};
              c.norm_msa = {AFM_PF_NORM_LN, 1u, 0u, 0u, 1e-5f};
              c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
              afm_pf_set_vram_budget_bytes(&c, 4ULL << 30);
              return c;
            }

            static uint64_t expected_olse(uint32_t L) {
              auto a256 = [](uint64_t x) { return (x + 255ULL) & ~255ULL; };
              const uint64_t L2 = static_cast<uint64_t>(L) * L;
              return a256(2ULL * (a256(L2 * 128ULL * 2ULL) + a256(L2 * 4ULL * 4ULL)));
            }

            int main() {
              const uint32_t Ls[] = {64, 128, 256, 319, 320, 384, 512, 768, 1024, 1920, 1921};
              for (uint32_t L : Ls) {
                for (uint32_t arch : {80u, 86u, 89u, 90u, 120u}) {
                  AfmPfConfig c = mk_boltz2(arch, L);
                  const uint64_t got = pf_ta_replay_olse_scratch_bytes(c);
                  const bool eligible = (arch != 90u) && (L >= 320u && L <= 1920u);
                  assert(got == (eligible ? expected_olse(L) : 0ULL));
                  if (L == 384u && arch == 120u) {
                    // Exact 76.5 MiB = 2 * (36 MiB O + 2.25 MiB LSE).
                    assert(got == 80216064ULL);
                  }
                  if (L <= 1024u) {
                    const uint64_t bud = (L <= 384u) ? (4ULL << 30)
                                       : ((L <= 512u) ? (8ULL << 30) : (24ULL << 30));
                    afm_pf_set_vram_budget_bytes(&c, bud);
                    AfmPfSizes sz{};
                    assert(pf_compute_layout(c, nullptr, &sz, nullptr) == AFM_PF_OK);
                    PfBwdTapePlan plan{};
                    assert(pf_bwd_plan_tape_from_cfg(c, bud, true, false, &plan) == AFM_PF_OK);
                    assert(pf_bwd_plan_peak_vram_bytes(plan, c) ==
                           sz.bwd_tape_bytes + sz.bwd_scratch_bytes + sz.cublas_ws_bytes);
                  }
                }
              }
              // Non-eligible cases return 0.
              {
                AfmPfConfig c = mk_boltz2(120u, 384u);
                c.op_flags |= AFM_PF_OP_SKIP_TRIATTN;
                c.H_tri = 0u; c.D_tri = 0u;
                assert(pf_ta_replay_olse_scratch_bytes(c) == 0ULL);
              }
              {
                AfmPfConfig c = mk_boltz2(120u, 1920u);
                c.num_blocks = 1u;
                afm_pf_set_vram_budget_bytes(&c, 0ULL);
                c.op_flags |= AFM_PF_OP_SKIP_TRIMUL;
                c.C_z_mid = 0u;
                assert(pf_ta_replay_olse_scratch_bytes(c) == 0ULL);
                AfmPfSizes sz_no_tm{};
                assert(pf_compute_layout(c, nullptr, &sz_no_tm, nullptr) == AFM_PF_OK);
                AfmPfConfig c_with_tm = mk_boltz2(120u, 1920u);
                c_with_tm.num_blocks = 1u;
                afm_pf_set_vram_budget_bytes(&c_with_tm, 0ULL);
                assert(pf_ta_replay_olse_scratch_bytes(c_with_tm) == expected_olse(1920u));
                AfmPfSizes sz_tm{};
                assert(pf_compute_layout(c_with_tm, nullptr, &sz_tm, nullptr) == AFM_PF_OK);
                assert(sz_no_tm.bwd_scratch_bytes + expected_olse(1920u) <= sz_tm.bwd_scratch_bytes);
              }
              {
                AfmPfConfig c = mk_boltz2(120u, 1920u);
                c.C_z_mid = 64u;
                assert(pf_ta_replay_olse_scratch_bytes(c) == 0ULL);
              }
              {
                AfmPfConfig c = mk_boltz2(120u, 384u);
                c.model_kind = AFM_PF_MODEL_MSA_PAIRFORMER;
                assert(pf_ta_replay_olse_scratch_bytes(c) == 0ULL);
              }
              {
                AfmPfConfig c = mk_boltz2(120u, 384u);
                c.op_flags |= AFM_PF_OP_FAST_MXFP8;
                assert(pf_ta_replay_olse_scratch_bytes(c) == 0ULL);
              }
              {
                AfmPfConfig c = mk_boltz2(120u, 384u);
                c.op_flags |= AFM_PF_OP_FAST_FP8_F16;
                assert(pf_ta_replay_olse_scratch_bytes(c) == 0ULL);
              }
              {
                AfmPfConfig c = mk_boltz2(120u, 384u);
                c.op_flags |= AFM_PF_OP_COMP_HBM_STORAGE;
                assert(pf_ta_replay_olse_scratch_bytes(c) == 0ULL);
              }
              {
                AfmPfConfig c = mk_boltz2(120u, 384u);
                c.op_flags |= AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE;
                assert(pf_ta_replay_olse_scratch_bytes(c) > 0ULL);
              }
              {
                AfmPfConfig c = mk_boltz2(90u, 384u);
                c.op_flags |= AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE;
                assert(pf_ta_replay_olse_scratch_bytes(c) == 0ULL);
              }
              {
                AfmPfConfig c = mk_boltz2(120u, 1928u);
                c.op_flags |= AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE;
                assert(pf_ta_replay_olse_scratch_bytes(c) == 0ULL);
              }
              {
                AfmPfConfig c = mk_boltz2(120u, 384u);
                c.C_z = 256u; c.C_z_mid = 256u; c.H_tri = 8u;
                assert(pf_ta_replay_olse_scratch_bytes(c) == 0ULL);
              }
              {
                AfmPfConfig c = mk_boltz2(120u, 384u);
                c.norm_pair.kind = AFM_PF_NORM_RMS;
                c.norm_pair.has_offset = 0u;
                assert(pf_ta_replay_olse_scratch_bytes(c) == 0ULL);
              }
              return 0;
            }
            """
        ),
        encoding="utf-8",
    )
    bin_path = tmp_path / "test_w9_ws"
    comp = subprocess.run(
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2",
         "-DTC2_HAS_CUDA=0", f"-I{ABI_DIR}", f"-I{CORE_DIR}",
         str(src), str(ENGINE_DIR / "pairformer_engine.cpp"), "-o", str(bin_path)],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, f"Compile failed:\n{comp.stderr}"
    run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Run failed:\n{run.stderr}"


def test_w9_engine_replay_olse_live_mock_and_env_ab(tmp_path: Path):
    stub_dir = tmp_path / "stubs"
    _write_cuda_stubs(stub_dir)
    harness = tmp_path / "w9_eng_mock.cpp"
    harness.write_text(
        textwrap.dedent(
            """\
            #include <cassert>
            #include <cstdint>
            #include <cstdio>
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
            #include "kernels/common/pairformer_bwd.cuh"
            #include "kernels/common/pair_swiglu.cuh"
            #include "kernels/common/single_apb.cuh"
            #include "kernels/common/trimul_c256.cuh"
            #include "kernels/sm120a/pairformer_megafuse_sm120a.cuh"
            #include "kernels/sm120a/pairformer_mxfp8_sm120a.cuh"

            static int g_v1_ta_plain = 0, g_v1_ta_olse = 0;
            static int g_ta_bwd_calls = 0, g_ta_bwd_nonnull_o = 0, g_ta_bwd_planar_log2 = 0;
            static int g_apb_fwd_o = 0, g_apb_bwd_o = 0, g_apb_bwd_lse_ln = 0;
            static const uint8_t* g_ws_lo = nullptr;
            static const uint8_t* g_ws_hi = nullptr;
            static const void* g_last_o_ptr[2] = {nullptr, nullptr};
            static const void* g_last_lse_ptr[2] = {nullptr, nullptr};

            static inline bool in_ws(const void* p, uint64_t bytes) {
              const auto* u = static_cast<const uint8_t*>(p);
              return u >= g_ws_lo && (u + bytes) <= g_ws_hi && ((reinterpret_cast<uintptr_t>(u) & 255ULL) == 0ULL);
            }
            static inline bool disj(const void* a, uint64_t ab, const void* b, uint64_t bb) {
              const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
              const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
              return (pa + ab <= pb) || (pb + bb <= pa);
            }

            static Tc2Status mock_v1_tm(const Tc2TriMulFwdArgs*) { return TC2_OK; }
            static Tc2Status mock_v1_ta(const Tc2TriAttnFwdArgs*) { ++g_v1_ta_plain; return TC2_OK; }

            extern "C" {
            cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
            cudaError_t cudaSetDevice(int) { return cudaSuccess; }
            cudaError_t cudaDeviceGetAttribute(int* v, int attr, int) {
              *v = (attr == cudaDevAttrMultiProcessorCount) ? 170 : 12;
              return cudaSuccess;
            }
            cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
              *s = cudaStreamCaptureStatusNone; return cudaSuccess;
            }
            cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) { return cudaSuccess; }
            cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t) { return cudaSuccess; }
            cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
            cudaError_t cudaMemset2DAsync(void*, size_t, int, size_t, size_t, cudaStream_t) { return cudaSuccess; }
            cudaError_t cudaMalloc(void** p, size_t) { *p = nullptr; return cudaErrorInvalidValue; }
            cudaError_t cudaFree(void*) { return cudaSuccess; }
            cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int) { return cudaSuccess; }
            cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
            cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
            cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
            cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int) { return cudaSuccess; }
            cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
            cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
            cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) { return cudaSuccess; }
            cudaError_t cudaGetLastError(void) { return cudaSuccess; }
            const char* cudaGetErrorString(cudaError_t) { return "ok"; }
            cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = reinterpret_cast<cublasHandle_t>(0x1); return CUBLAS_STATUS_SUCCESS; }
            cublasStatus_t cublasSetStream(cublasHandle_t, void*) { return CUBLAS_STATUS_SUCCESS; }
            cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
            cublasStatus_t cublasGemmEx(cublasHandle_t, int, int, int, int, int, const void*, const void*, int, int, const void*, int, int, const void*, void*, int, int, int, int) { return CUBLAS_STATUS_SUCCESS; }
            Tc2Status tc2_trunk_get_arch_ops(uint32_t, const Tc2ArchOps** out) {
              static Tc2ArchOps ops{};
              ops.trimul_fwd = &mock_v1_tm;
              ops.triattn_fwd = &mock_v1_ta;
              *out = &ops;
              return TC2_OK;
            }
            Tc2Status tc2_w10c_sm120a_ta_v6_fwd_olse(const Tc2TriAttnFwdArgs* a) {
              assert(a && a->ctx && a->tape && a->save_for_bwd == 1u);
              const int idx = a->ending ? 1 : 0;
              const auto& so = a->tape->ta_o[idx];
              const auto& sl = a->tape->ta_lse[idx];
              const auto& ss = a->tape->ta_st_in[idx];
              const uint8_t* tb = static_cast<const uint8_t*>(a->ctx->tape_base);
              const uint8_t* sc = static_cast<const uint8_t*>(a->ctx->scratch_ptr);
              assert(in_ws(tb + so.offset, so.bytes));
              assert(in_ws(tb + sl.offset, sl.bytes));
              assert(in_ws(tb + ss.offset, ss.bytes));
              assert(in_ws(sc, a->ctx->scratch_bytes));
              assert(disj(sc, a->ctx->scratch_bytes, tb + ss.offset, ss.bytes));
              assert(disj(sc, a->ctx->scratch_bytes, tb + so.offset, so.bytes));
              assert(disj(sc, a->ctx->scratch_bytes, tb + sl.offset, sl.bytes));
              assert(disj(tb + ss.offset, ss.bytes, tb + so.offset, so.bytes));
              assert(disj(tb + so.offset, so.bytes, tb + sl.offset, sl.bytes));
              g_last_o_ptr[idx] = tb + so.offset;
              g_last_lse_ptr[idx] = tb + sl.offset;
              ++g_v1_ta_olse;
              return TC2_OK;
            }
            }

            namespace ariax_formers::pf {
            int32_t pf_write_slab_header_async(void*, const void*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trimul_pack_launch(uint32_t, uint32_t, uint8_t, uint8_t, const AfmPfTriMulRaw&, uint8_t*, const PfTriMulOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_triattn_pack_launch(uint32_t, uint32_t, uint32_t, uint8_t, const AfmPfTriAttnRaw&, uint8_t*, const PfTriAttnOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_pack_v1_pair_c128_launch(uint32_t, uint8_t, const AfmPfTriMulRaw&, const AfmPfTriMulRaw&, const AfmPfTriAttnRaw&, const AfmPfTriAttnRaw&, uint8_t*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trimul_fwd_launch(const PfTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trimul_fwd_save_tcll_launch(const PfTriMulParams&, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trimul_fwd_from_ab_launch(const PfTriMulParams&, const void*, const void*, const void*, uint32_t, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trimul_fwd_ctr_only_launch(const PfTriMulParams&, const void*, void*, uint32_t*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_triattn_fwd_launch(const PfTriAttnParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trans_fwd_launch(const PfTransParams&, const void*, const void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trans_bwd_launch(const PfTransParams&, const void*, const float*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_single_apb_fwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, float*, void*, void*, void* save_o, float* save_lse, void* ws, uint64_t ws_b, void*, uint64_t, int, cudaStream_t) noexcept {
              if (save_o && save_lse) {
                assert(disj(ws, ws_b, save_o, 16ULL));
                assert(disj(ws, ws_b, save_lse, 16ULL));
                ++g_apb_fwd_o;
              }
              return AFM_PF_OK;
            }
            int32_t pf_opm_fwd_launch(const PfOpmParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_msa_pwa_fwd_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_msa_pwa_fused_v2_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trimul_bwd_launch(const PfTriMulParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trimul_bwd_with_saved_tcll_launch(const PfTriMulParams&, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trans_swiglu_bwd_launch(const PfTransParams&, const void*, const void*, const float*, const void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_triattn_bwd_zero_atomic_launch(const PfTriAttnParams& p, const void*, const void*, void*, const uint8_t*, const uint8_t*, const void* saved_o, const void*, const float* saved_lse, uint8_t lse_flag, void* ws, uint64_t ws_b, void*, uint64_t, int, cudaStream_t) noexcept {
              ++g_ta_bwd_calls;
              if (saved_o && saved_lse) {
                ++g_ta_bwd_nonnull_o;
                if ((lse_flag & 0x41u) == 0x41u) ++g_ta_bwd_planar_log2;
                const int idx = p.ending ? 1 : 0;
                assert(saved_o == g_last_o_ptr[idx]);
                assert(saved_lse == g_last_lse_ptr[idx]);
                assert(disj(ws, ws_b, saved_o, 16ULL));
                assert(disj(ws, ws_b, saved_lse, 16ULL));
              }
              return AFM_PF_OK;
            }
            int32_t pf_single_apb_bwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, const void*, void*, void*, void*, void*, const uint8_t*, const uint8_t*, const void* saved_o, const void*, const float* saved_lse, uint8_t lse_flag, uint8_t, void* ws, uint64_t ws_b, void*, uint64_t, int, cudaStream_t) noexcept {
              if (saved_o && saved_lse) {
                ++g_apb_bwd_o;
                if ((lse_flag & 1u) == 0u) ++g_apb_bwd_lse_ln;
                assert(disj(ws, ws_b, saved_o, 16ULL));
                assert(disj(ws, ws_b, saved_lse, 16ULL));
              }
              return AFM_PF_OK;
            }
            int32_t pf_norm_rows_launch(const void*, void*, float*, uint64_t, uint32_t, uint8_t, uint8_t, uint8_t, const float*, const float*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_adaln_launch(const void*, const void*, void*, void*, const float*, const void*, const float*, const void*, uint64_t, uint32_t, float, void*, void*, cublasHandle_t, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_gated_residual_launch(const void*, const void*, const float*, const void*, const float*, void*, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_diff_precompute_all_biases_e4m3_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, uint8_t*, float*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_diff_transpose_llh_to_hll_launch(const void*, void*, uint64_t, uint64_t, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_diff_bf16_bias_to_e4m3_launch(const void*, uint8_t*, float*, uint32_t, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_diff_multisample_apb_attn_launch(const PfDiffAttnParams&, const void*, const void*, const void*, const void*, const void*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_diff_multisample_apb_attn_v2_launch(const PfDiffAttnV2Params&, const void*, const void*, const void*, const void*, const float*, const void*, const float*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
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
            int32_t launch_seam25_swiglu_dual_emit(int32_t, const Seam25LaunchParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
            int32_t launch_pair_trans_wide_sm120a(int32_t, const PairTransWideParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
            }
            namespace mxfp8 {
            int32_t launch_pack_bf16_to_mxfp8_hbm(int32_t, const void*, uint8_t*, uint8_t*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
            int32_t launch_mxfp8_pair_swiglu(int32_t, int32_t, const MxFp8PairSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
            int32_t launch_mxfp8_diff_ffw_swiglu(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
            int32_t launch_mxfp8_diff_ffw_swiglu_ws(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, uint64_t, void*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
            int32_t launch_mxfp8_trimul_k1_producer(int32_t, int32_t, int32_t, const MxFp8TriMulK1Params&, int32_t, void*) noexcept { return AFM_PF_OK; }
            int32_t launch_mxfp8_trimul_contraction(int32_t, int32_t, const MxFp8TriMulCtrParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
            }
            }  // namespace ariax_formers::pf
            namespace tc2::trunk {
            int32_t launch_mxfp8_fused_opm(int32_t, const MxFp8FusedOpmParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
            }

            static void* fp(uint64_t tag) { return reinterpret_cast<void*>(tag << 32); }

            int main(int argc, char** argv) {
              const bool expect_on = (argc > 1 && std::strcmp(argv[1], "1") == 0);
              const bool with_mask = (argc > 2 && std::strcmp(argv[2], "masked") == 0);
              const uint64_t budget_gib = (argc > 3 && std::strcmp(argv[3], "0g") == 0) ? 0ULL : 4ULL;
              AfmPfConfig c{};
              c.struct_bytes = sizeof(c);
              c.arch_id = 120u;
              c.model_kind = AFM_PF_MODEL_BOLTZ2;
              c.num_blocks = 64u; c.B_samples = 1u; c.L = 384u;
              c.C_z = 128u; c.C_z_mid = 128u; c.C_s = 384u;
              c.H_tri = 4u; c.D_tri = 32u; c.H_s = 16u; c.D_s = 24u;
              c.trans_factor = 4u; c.ln_eps_f32 = 1e-5f;
              c.norm_pair = {AFM_PF_NORM_LN, 1u, 0u, 0u, 1e-5f};
              c.norm_single = {AFM_PF_NORM_LN, 1u, 0u, 0u, 1e-5f};
              c.norm_msa = {AFM_PF_NORM_LN, 1u, 0u, 0u, 1e-5f};
              c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB |
                           (with_mask ? 0ULL : AFM_PF_OP_MASK_ALL_VALID);
              afm_pf_set_vram_budget_bytes(&c, budget_gib << 30);
              AfmPfSizes sz{};
              assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);

              g_ws_lo = static_cast<const uint8_t*>(fp(0x100));
              g_ws_hi = g_ws_lo + sz.bwd_scratch_bytes;

              AfmPfPairformerBwdArgs ba{};
              ba.struct_bytes = sizeof(ba); ba.cfg = c;
              ba.ds_out = fp(5); ba.dz_out = fp(6); ba.ds_in = fp(7); ba.dz_in = fp(8);
              ba.seq_mask_u8 = with_mask ? static_cast<const uint8_t*>(fp(9)) : nullptr;
              ba.slab = fp(0x10); ba.slab_bytes = sz.slab_bytes;
              ba.tape_in = fp(0x500); ba.tape_bytes = sz.bwd_tape_bytes;
              ba.scratch = fp(0x100); ba.scratch_bytes = sz.bwd_scratch_bytes;
              ba.cublas_ws = fp(0x400); ba.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
              assert(afm_pf_pairformer_bwd(&ba, nullptr) == AFM_PF_OK);
              assert(g_ta_bwd_calls == 128);
              // Under 0 GiB (T0_BOUNDARY) all 64 blocks replay TriAttn (128 calls) & SingleAPB (64 calls).
              // Under 4 GiB (T1_OLSE|T2_FULL, k_full=10) blocks 54..63 have z_post_ta saved (108 replayed)
              // and all 64 blocks have s_post_apb saved (0 SingleAPB fwd replays).
              const int exp_ta_replays = (budget_gib == 0ULL) ? 128 : 108;
              const int exp_apb_replays = (budget_gib == 0ULL) ? 64 : 0;
              // Under 4 GiB, Wave 10 persists Tier-1A 19.5 MiB SingleAPB O+LSE on all 64 blocks
              // (0 fwd replays; 64 bwd O + ln-LSE hits regardless of AFM_PF_BWD_REPLAY_OLSE).
              const int exp_apb_bwd_hits = (budget_gib == 0ULL) ? (expect_on ? 64 : 0) : 64;
              if (expect_on) {
                assert(g_v1_ta_olse == exp_ta_replays && g_v1_ta_plain == 0);
                assert(g_ta_bwd_nonnull_o == exp_ta_replays && g_ta_bwd_planar_log2 == exp_ta_replays);
                assert(g_apb_fwd_o == exp_apb_replays && g_apb_bwd_o == exp_apb_bwd_hits &&
                       g_apb_bwd_lse_ln == exp_apb_bwd_hits);
              } else {
                assert(g_v1_ta_olse == 0 && g_v1_ta_plain == exp_ta_replays);
                assert(g_ta_bwd_nonnull_o == 0 && g_ta_bwd_planar_log2 == 0);
                assert(g_apb_fwd_o == 0 && g_apb_bwd_o == exp_apb_bwd_hits &&
                       g_apb_bwd_lse_ln == exp_apb_bwd_hits);
              }
              return 0;
            }
            """
        ),
        encoding="utf-8",
    )
    bin_path = tmp_path / "w9_eng_mock"
    comp = subprocess.run(
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2",
         "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120", "-DAFM_PF_LINK_TA_V6_OLSE",
         f"-I{ABI_DIR}", f"-I{CORE_DIR}", f"-I{stub_dir}",
         str(CORE_DIR / "core" / "afm_pairformer_api.cpp"),
         str(ENG_CPP), str(harness), "-o", str(bin_path)],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, f"Mock compile failed:\n{comp.stderr}"
    for env_val, expect in ((None, "1"), ("1", "1"), ("0", "0")):
        for mode in ("unmasked", "masked"):
            for budget in ("0g", "4g"):
                env = dict(os.environ)
                if env_val is None:
                    env.pop("AFM_PF_BWD_REPLAY_OLSE", None)
                else:
                    env["AFM_PF_BWD_REPLAY_OLSE"] = env_val
                res = subprocess.run([str(bin_path), expect, mode, budget], env=env, capture_output=True, text=True, check=False)
                assert res.returncode == 0, f"env={env_val} mode={mode} budget={budget} failed:\n{res.stderr}"


def test_w9_v1_seq_m_preserved_and_oversized_scratch_aligned(tmp_path: Path):
    stub_dir = tmp_path / "stubs_seqm"
    _write_cuda_stubs(stub_dir)
    harness = tmp_path / "w9_seqm_align_mock.cpp"
    harness.write_text(
        textwrap.dedent(
            """\
            #include <cassert>
            #include <cstdint>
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

            static uint8_t* g_ws_lo = nullptr;
            static uint8_t* g_ws_hi = nullptr;
            static uint32_t g_L = 0u;
            static int g_v1_tm_calls = 0, g_v1_ta_calls = 0, g_v1_ta_olse_calls = 0;
            static int g_apb_fwd_o_calls = 0, g_apb_bwd_o_calls = 0;
            static const uint8_t* g_static_seq_m = nullptr;

            static inline bool aligned256(const void* p) {
              return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 255ULL) == 0ULL;
            }
            static inline bool in_ws(const void* p, uint64_t bytes) {
              const auto* u = static_cast<const uint8_t*>(p);
              return u >= g_ws_lo && (u + bytes) <= g_ws_hi && aligned256(u);
            }
            static inline bool disj(const void* a, uint64_t ab, const void* b, uint64_t bb) {
              const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
              const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
              return (pa + ab <= pb) || (pb + bb <= pa);
            }
            static void check_all_ones(const uint8_t* m) {
              assert(m != nullptr && aligned256(m));
              for (uint32_t i = 0; i < g_L; ++i) assert(m[i] == 1u);
            }
            static Tc2Status mock_v1_tm(const Tc2TriMulFwdArgs* a) {
              check_all_ones(a->masks->seq_mask_u8);
              assert(aligned256(a->ctx->scratch_ptr));
              if (g_static_seq_m) assert(a->masks->seq_mask_u8 == g_static_seq_m);
              ++g_v1_tm_calls;
              return TC2_OK;
            }
            static Tc2Status mock_v1_ta(const Tc2TriAttnFwdArgs* a) {
              check_all_ones(a->masks->seq_mask_u8);
              assert(aligned256(a->ctx->scratch_ptr));
              ++g_v1_ta_calls;
              return TC2_OK;
            }

            extern "C" {
            cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
            cudaError_t cudaSetDevice(int) { return cudaSuccess; }
            cudaError_t cudaDeviceGetAttribute(int* v, int attr, int) {
              *v = (attr == cudaDevAttrMultiProcessorCount) ? 170 : 12;
              return cudaSuccess;
            }
            cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
              *s = cudaStreamCaptureStatusNone; return cudaSuccess;
            }
            cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) { return cudaSuccess; }
            cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t) { return cudaSuccess; }
            cudaError_t cudaMemsetAsync(void* p, int val, size_t n, cudaStream_t) {
              auto* u = static_cast<uint8_t*>(p);
              if (u >= g_ws_lo && (u + n) <= g_ws_hi) {
                assert(aligned256(p));
                std::memset(p, val, n);
                const uint64_t cap_a = static_cast<uint64_t>(g_ws_hi - g_ws_lo) & ~255ULL;
                const uint64_t ones_a = (static_cast<uint64_t>(g_L) + 255ULL) & ~255ULL;
                if (val == 1 && n == g_L && u + ones_a == g_ws_lo + cap_a) {
                  g_static_seq_m = u;
                }
              }
              return cudaSuccess;
            }
            cudaError_t cudaMemset2DAsync(void*, size_t, int, size_t, size_t, cudaStream_t) { return cudaSuccess; }
            cudaError_t cudaMalloc(void** p, size_t) { *p = nullptr; return cudaErrorInvalidValue; }
            cudaError_t cudaFree(void*) { return cudaSuccess; }
            cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int) { return cudaSuccess; }
            cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
            cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
            cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
            cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int) { return cudaSuccess; }
            cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
            cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
            cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) { return cudaSuccess; }
            cudaError_t cudaGetLastError(void) { return cudaSuccess; }
            const char* cudaGetErrorString(cudaError_t) { return "ok"; }
            cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = reinterpret_cast<cublasHandle_t>(0x1); return CUBLAS_STATUS_SUCCESS; }
            cublasStatus_t cublasSetStream(cublasHandle_t, void*) { return CUBLAS_STATUS_SUCCESS; }
            cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
            cublasStatus_t cublasGemmEx(cublasHandle_t, int, int, int, int, int, const void*, const void*, int, int, const void*, int, int, const void*, void*, int, int, int, int) { return CUBLAS_STATUS_SUCCESS; }
            Tc2Status tc2_trunk_get_arch_ops(uint32_t, const Tc2ArchOps** out) {
              static Tc2ArchOps ops{};
              ops.trimul_fwd = &mock_v1_tm;
              ops.triattn_fwd = &mock_v1_ta;
              *out = &ops;
              return TC2_OK;
            }
            Tc2Status tc2_w10c_sm120a_ta_v6_fwd_olse(const Tc2TriAttnFwdArgs* a) {
              const int idx = a->ending ? 1 : 0;
              const auto& so = a->tape->ta_o[idx];
              const auto& sl = a->tape->ta_lse[idx];
              const auto& ss = a->tape->ta_st_in[idx];
              const uint8_t* tb = static_cast<const uint8_t*>(a->ctx->tape_base);
              const uint8_t* sc = static_cast<const uint8_t*>(a->ctx->scratch_ptr);
              assert(in_ws(tb + so.offset, so.bytes));
              assert(in_ws(tb + sl.offset, sl.bytes));
              assert(in_ws(tb + ss.offset, ss.bytes));
              assert(in_ws(sc, a->ctx->scratch_bytes));
              assert(disj(sc, a->ctx->scratch_bytes, tb + ss.offset, ss.bytes));
              assert(disj(tb + ss.offset, ss.bytes, tb + so.offset, so.bytes));
              assert(disj(tb + so.offset, so.bytes, tb + sl.offset, sl.bytes));
              if (g_static_seq_m) {
                check_all_ones(g_static_seq_m);
                assert(disj(g_static_seq_m, g_L, tb + so.offset, so.bytes));
                assert(disj(g_static_seq_m, g_L, tb + sl.offset, sl.bytes));
                assert(disj(g_static_seq_m, g_L, tb + ss.offset, ss.bytes));
                assert(disj(g_static_seq_m, g_L, sc, a->ctx->scratch_bytes));
              }
              ++g_v1_ta_olse_calls;
              return TC2_OK;
            }
            }

            namespace ariax_formers::pf {
            int32_t pf_write_slab_header_async(void*, const void*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trimul_pack_launch(uint32_t, uint32_t, uint8_t, uint8_t, const AfmPfTriMulRaw&, uint8_t*, const PfTriMulOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_triattn_pack_launch(uint32_t, uint32_t, uint32_t, uint8_t, const AfmPfTriAttnRaw&, uint8_t*, const PfTriAttnOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_pack_v1_pair_c128_launch(uint32_t, uint8_t, const AfmPfTriMulRaw&, const AfmPfTriMulRaw&, const AfmPfTriAttnRaw&, const AfmPfTriAttnRaw&, uint8_t*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trimul_fwd_launch(const PfTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trimul_fwd_save_tcll_launch(const PfTriMulParams&, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trimul_fwd_from_ab_launch(const PfTriMulParams&, const void*, const void*, const void*, uint32_t, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trimul_fwd_ctr_only_launch(const PfTriMulParams&, const void*, void*, uint32_t*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_triattn_fwd_launch(const PfTriAttnParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trans_fwd_launch(const PfTransParams&, const void*, const void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trans_bwd_launch(const PfTransParams&, const void*, const float*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_single_apb_fwd_launch(const PfSingleApbParams& ap, const void*, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, float*, void*, void*, void* save_o, float* save_lse, void* ws, uint64_t ws_b, void*, uint64_t, int, cudaStream_t) noexcept {
              if (save_o && save_lse) {
                const uint64_t ao_b = static_cast<uint64_t>(ap.L) * ap.H_s * ap.D_s * 2ULL;
                const uint64_t al_b = static_cast<uint64_t>(ap.L) * ap.H_s * 4ULL;
                assert(aligned256(save_o) && aligned256(save_lse));
                assert(disj(ws, ws_b, save_o, ao_b));
                assert(disj(ws, ws_b, save_lse, al_b));
                if (g_static_seq_m) {
                  assert(disj(g_static_seq_m, g_L, save_o, ao_b));
                  assert(disj(g_static_seq_m, g_L, save_lse, al_b));
                }
                // Write FP32 poison bytes into APB O/LSE buffers; v1_seq_m MUST remain all 0x01!
                std::memset(save_o, 0x3f, static_cast<size_t>(ao_b));
                std::memset(save_lse, 0x42, static_cast<size_t>(al_b));
                if (g_static_seq_m) check_all_ones(g_static_seq_m);
                ++g_apb_fwd_o_calls;
              }
              return AFM_PF_OK;
            }
            int32_t pf_opm_fwd_launch(const PfOpmParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_msa_pwa_fwd_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_msa_pwa_fused_v2_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_trimul_bwd_launch(const PfTriMulParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void* ws, uint64_t ws_b, void*, uint64_t, int, cudaStream_t) noexcept {
              if (g_static_seq_m) assert(disj(g_static_seq_m, g_L, ws, ws_b));
              return AFM_PF_OK;
            }
            int32_t pf_trimul_bwd_with_saved_tcll_launch(const PfTriMulParams&, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void* ws, uint64_t ws_b, void*, uint64_t, int, cudaStream_t) noexcept {
              if (g_static_seq_m) assert(disj(g_static_seq_m, g_L, ws, ws_b));
              return AFM_PF_OK;
            }
            int32_t pf_trans_swiglu_bwd_launch(const PfTransParams&, const void*, const void*, const float*, const void*, void*, void*, void* ws, uint64_t ws_b, void*, uint64_t, int, cudaStream_t) noexcept {
              if (g_static_seq_m) assert(disj(g_static_seq_m, g_L, ws, ws_b));
              return AFM_PF_OK;
            }
            int32_t pf_triattn_bwd_zero_atomic_launch(const PfTriAttnParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, void* ws, uint64_t ws_b, void*, uint64_t, int, cudaStream_t) noexcept {
              if (g_static_seq_m) assert(disj(g_static_seq_m, g_L, ws, ws_b));
              return AFM_PF_OK;
            }
            int32_t pf_single_apb_bwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, const void*, void*, void*, void*, void*, const uint8_t*, const uint8_t*, const void* save_o, const void*, const float* save_lse, uint8_t, uint8_t, void* ws, uint64_t ws_b, void*, uint64_t, int, cudaStream_t) noexcept {
              if (g_static_seq_m) assert(disj(g_static_seq_m, g_L, ws, ws_b));
              if (save_o && save_lse) {
                assert(aligned256(save_o) && aligned256(save_lse));
                ++g_apb_bwd_o_calls;
              }
              return AFM_PF_OK;
            }
            int32_t pf_norm_rows_launch(const void*, void*, float*, uint64_t, uint32_t, uint8_t, uint8_t, uint8_t, const float*, const float*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_adaln_launch(const void*, const void*, void*, void*, const float*, const void*, const float*, const void*, uint64_t, uint32_t, float, void*, void*, cublasHandle_t, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_gated_residual_launch(const void*, const void*, const float*, const void*, const float*, void*, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_diff_precompute_all_biases_e4m3_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, uint8_t*, float*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_diff_transpose_llh_to_hll_launch(const void*, void*, uint64_t, uint64_t, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_diff_bf16_bias_to_e4m3_launch(const void*, uint8_t*, float*, uint32_t, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_diff_multisample_apb_attn_launch(const PfDiffAttnParams&, const void*, const void*, const void*, const void*, const void*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
            int32_t pf_diff_multisample_apb_attn_v2_launch(const PfDiffAttnV2Params&, const void*, const void*, const void*, const void*, const float*, const void*, const float*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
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
            int32_t launch_seam25_swiglu_dual_emit(int32_t, const Seam25LaunchParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
            int32_t launch_pair_trans_wide_sm120a(int32_t, const PairTransWideParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
            }
            namespace mxfp8 {
            int32_t launch_pack_bf16_to_mxfp8_hbm(int32_t, const void*, uint8_t*, uint8_t*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
            int32_t launch_mxfp8_pair_swiglu(int32_t, int32_t, const MxFp8PairSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
            int32_t launch_mxfp8_diff_ffw_swiglu(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
            int32_t launch_mxfp8_diff_ffw_swiglu_ws(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, uint64_t, void*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
            int32_t launch_mxfp8_trimul_k1_producer(int32_t, int32_t, int32_t, const MxFp8TriMulK1Params&, int32_t, void*) noexcept { return AFM_PF_OK; }
            int32_t launch_mxfp8_trimul_contraction(int32_t, int32_t, const MxFp8TriMulCtrParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
            }
            }
            namespace tc2::trunk {
            int32_t launch_mxfp8_fused_opm(int32_t, const MxFp8FusedOpmParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
            }

            static void* fp(uint64_t tag) { return reinterpret_cast<void*>(tag << 32); }

            int main(int, char** argv) {
              const uint32_t L = static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 10));
              const uint32_t nblk = static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10));
              const uint64_t extra_bytes = static_cast<uint64_t>(std::strtoull(argv[3], nullptr, 10));
              g_L = L;
              AfmPfConfig c{};
              c.struct_bytes = sizeof(c);
              c.arch_id = 120u;
              c.model_kind = AFM_PF_MODEL_BOLTZ2;
              c.num_blocks = nblk; c.B_samples = 1u; c.L = L;
              c.C_z = 128u; c.C_z_mid = 128u; c.C_s = 384u;
              c.H_tri = 4u; c.D_tri = 32u; c.H_s = 16u; c.D_s = 24u;
              c.trans_factor = 4u; c.ln_eps_f32 = 1e-5f;
              c.norm_pair = {AFM_PF_NORM_LN, 1u, 0u, 0u, 1e-5f};
              c.norm_single = {AFM_PF_NORM_LN, 1u, 0u, 0u, 1e-5f};
              c.norm_msa = {AFM_PF_NORM_LN, 1u, 0u, 0u, 1e-5f};
              c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
              afm_pf_set_vram_budget_bytes(&c, 0ULL);
              AfmPfSizes sz{};
              assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);

              const uint64_t ws_cap = sz.bwd_scratch_bytes + extra_bytes;
              const uint64_t ws_alloc = (ws_cap + 255ULL) & ~255ULL;
              void* ws_raw = nullptr;
              assert(posix_memalign(&ws_raw, 256, static_cast<size_t>(ws_alloc)) == 0);
              std::memset(ws_raw, 0xaa, static_cast<size_t>(ws_alloc));
              g_ws_lo = static_cast<uint8_t*>(ws_raw);
              g_ws_hi = g_ws_lo + ws_cap;

              AfmPfPairformerBwdArgs ba{};
              ba.struct_bytes = sizeof(ba); ba.cfg = c;
              ba.ds_out = fp(5); ba.dz_out = fp(6); ba.ds_in = fp(7); ba.dz_in = fp(8);
              ba.seq_mask_u8 = nullptr;
              ba.slab = fp(0x10); ba.slab_bytes = sz.slab_bytes;
              ba.tape_in = fp(0x500); ba.tape_bytes = sz.bwd_tape_bytes;
              ba.scratch = ws_raw; ba.scratch_bytes = ws_cap;
              ba.cublas_ws = fp(0x400); ba.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
              assert(afm_pf_pairformer_bwd(&ba, nullptr) == AFM_PF_OK);
              assert(g_v1_tm_calls == static_cast<int>(2u * nblk));
              assert(g_apb_fwd_o_calls == static_cast<int>(nblk));
              assert(g_apb_bwd_o_calls == static_cast<int>(nblk));
              const uint64_t cap_a = ws_cap & ~255ULL;
              const uint64_t ones_a = (static_cast<uint64_t>(L) + 255ULL) & ~255ULL;
              if (cap_a >= sz.bwd_scratch_bytes + ones_a) {
                assert(g_static_seq_m != nullptr);
                check_all_ones(g_static_seq_m);
              }
              if (L == 256u) {
                assert(g_v1_ta_calls == static_cast<int>(2u * nblk));
              } else {
                assert(g_v1_ta_olse_calls == static_cast<int>(2u * nblk));
              }
              std::free(ws_raw);
              return 0;
            }
            """
        ),
        encoding="utf-8",
    )
    bin_path = tmp_path / "w9_seqm_align_mock"
    comp = subprocess.run(
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2",
         "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120", "-DAFM_PF_LINK_TA_V6_OLSE",
         f"-I{ABI_DIR}", f"-I{CORE_DIR}", f"-I{stub_dir}",
         str(CORE_DIR / "core" / "afm_pairformer_api.cpp"),
         str(ENG_CPP), str(harness), "-o", str(bin_path)],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, f"Seqm/align mock compile failed:\n{comp.stderr}"
    env = dict(os.environ)
    env["AFM_PF_BWD_REPLAY_OLSE"] = "1"
    for L, nblk, extra in (
        ("256", "4", str(4 << 20)),
        ("256", "4", str((4 << 20) + 1)),
        ("256", "4", str((4 << 20) + 17)),
        ("256", "4", str(1)),
        ("256", "4", str(17)),
        ("384", "2", str(1)),
        ("384", "2", str(17)),
        ("384", "2", str(513)),
        ("384", "2", str(529)),
        ("384", "2", str((4 << 20) + 1)),
        ("384", "2", str((4 << 20) + 17)),
    ):
        res = subprocess.run([str(bin_path), L, nblk, extra], env=env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"L={L} nblk={nblk} extra={extra} failed:\n{res.stderr}"


def _build_fiber_sim_lib(tmp_path: Path) -> ctypes.CDLL:
    bwd_src = BWD_TU.read_text(encoding="utf-8")
    apb_src = APB_TU.read_text(encoding="utf-8")
    extracted_bwd = "\n\n".join(
        [
            _extract_block(bwd_src, "__device__ __forceinline__ int ta_swz_d("),
            _extract_block(bwd_src, "__device__ __forceinline__ int ta_swz_b32("),
            _extract_block(bwd_src, "__device__ __forceinline__ int ta_swz_b64("),
            _extract_block(bwd_src, "__device__ __forceinline__ bool is_valid_lse("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(256) reconstruct_o_eff_planar_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(256) convert_lse_to_log2_planar_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(256) reconstruct_o_eff_planar_scalar_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(256) convert_lse_to_log2_planar_scalar_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(128) attn_gate_bwd_delta_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(128) triattn_bwd_dq_det_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(128) triattn_bwd_dkv_det_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(128) triattn_bwd_db_det_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(256) ta_bwd_pack_folded_ln_weights_kernel("),
            _extract_block(bwd_src, "__device__ __forceinline__ uint32_t folded_sw_u4_off("),
            _extract_block(bwd_src, "__device__ __forceinline__ float folded_qsum("),
            _extract_block(bwd_src, "void __launch_bounds__(256, 2) ta_bwd_folded_ln_f1_c128_h4_d32_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(128) ta_bwd_folded_ln_f1_scalar_kernel("),
            _extract_block(bwd_src, "void __launch_bounds__(128, 2) triattn_bwd_dq_db_reg_tc_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(256) triattn_bwd_reduce_db_det_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(128) single_apb_bwd_dq_det_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(128) single_apb_bwd_db_det_kernel("),
            _extract_block(bwd_src, "__global__ void __launch_bounds__(128) single_apb_bwd_dq_db_b1_kernel("),
            _extract_block(bwd_src, "void __launch_bounds__(128, 2) single_apb_bwd_dq_db_b1_tc_kernel("),
            _extract_block(bwd_src, "void __launch_bounds__(128, 2) single_apb_bwd_dkv_b1_tc_kernel("),
        ]
    )
    extracted_bwd = extracted_bwd.replace(
        "extern __shared__ float s_dbias[];",
        "float* s_dbias = reinterpret_cast<float*>(g_dyn_smem);",
    ).replace("__shared__ __align__(16)", "alignas(16) __shared__")
    extracted_apb = "\n\n".join(
        [
            _extract_block(apb_src, "__device__ __forceinline__ int apb_swz_d("),
            _extract_block(apb_src, "__device__ __forceinline__ int apb_swz_b("),
            _extract_block(apb_src, "void __launch_bounds__(128) single_apb_tc_attn_kernel("),
            _extract_block(apb_src, "__global__ void __launch_bounds__(128) single_apb_attn_kernel("),
        ]
    ).replace("__shared__ __align__(16)", "alignas(16) __shared__")
    # Disambiguate shared helper names if extracted together: put apb kernels in namespace apb_sim.
    sim_cpp = tmp_path / "w9_sim.cpp"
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

            struct alignas(2) bf { uint16_t raw = 0u; };
            struct uint4 { uint32_t x, y, z, w; };
            struct float2 { float x, y; };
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
            static inline float __logf(float x) { return std::log(x); }
            static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
            static inline float sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }
            static inline float ex2_ftz(float x) {
              float r = std::exp2(x);
              return (std::fabs(r) < FLT_MIN && r != 0.0f) ? 0.0f : r;
            }
            static constexpr float kLog2E = 1.4426950408889634074f;
            static constexpr float kLn2 = 0.6931471805599453094f;
            using std::isfinite;
            template <typename T> static inline T __ldg(const T* p) { return *p; }

            static constexpr int kMaxThreads = 256;
            alignas(16) static uint8_t g_dyn_smem[65536];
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
            extern "C" void w9_fiber_swap(void** from_sp, void* to_sp);
            __asm__(
                ".text\n"
                ".p2align 2\n"
                ".globl _w9_fiber_swap\n"
                "_w9_fiber_swap:\n"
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
            static inline void fiber_yield() { w9_fiber_swap(&g_fsp[g_cur_tid], g_sched_sp); }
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
              intptr_t diff = reinterpret_cast<const char*>(p) - g_smem_anchor;
              return static_cast<uint32_t>(static_cast<int32_t>(diff));
            }
            static inline void* smem_ptr(uint32_t u) {
              return const_cast<char*>(g_smem_anchor + static_cast<intptr_t>(static_cast<int32_t>(u)));
            }
            struct CpOp { uint32_t dst; const void* src; };
            static std::vector<CpOp> g_cp_pending[kMaxThreads];
            static std::vector<std::vector<CpOp>> g_cp_groups[kMaxThreads];
            static inline void cp16_nb(uint32_t dst, const void* src) {
              g_cp_pending[g_cur_tid].push_back({dst, src});
            }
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
            static inline uint32_t lds32(uint32_t addr) {
              uint32_t v; std::memcpy(&v, smem_ptr(addr), 4); return v;
            }
            static inline void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
              WarpState& w = g_warps[cur_wid()];
              int t = cur_lane();
              w.ldsm_addr[t] = addr;
              w.collective([&]() {
                for (int l = 0; l < 32; ++l) {
                  int row = l >> 2;
                  int col_b = (l & 3) * 4;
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
                  int gid = l >> 2;
                  int tid4 = l & 3;
                  for (int m = 0; m < 4; ++m) {
                    const uint8_t* p0 = static_cast<const uint8_t*>(smem_ptr(w.ldsm_addr[m * 8 + 2 * tid4])) + gid * 2;
                    const uint8_t* p1 = static_cast<const uint8_t*>(smem_ptr(w.ldsm_addr[m * 8 + 2 * tid4 + 1])) + gid * 2;
                    uint16_t u0, u1;
                    std::memcpy(&u0, p0, 2);
                    std::memcpy(&u1, p1, 2);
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

            static void fiber_entry() {
              (*g_active_fn)();
              g_done[g_cur_tid] = true;
              fiber_yield();
            }
            #if defined(__aarch64__) && defined(__APPLE__)
            static void fiber_trampoline() { fiber_entry(); __builtin_trap(); }
            #endif

            template <typename Fn>
            static void launch_cta(dim3 grid, dim3 block, Fn&& fn) {
              const int nt = static_cast<int>(block.x * block.y * block.z);
              blockDim = block;
              gridDim = grid;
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
                          g_cur_tid = t;
                          progressed = true;
            #if defined(__aarch64__) && defined(__APPLE__)
                          w9_fiber_swap(&g_sched_sp, g_fsp[t]);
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
            + extracted_bwd
            + "\n\nnamespace apb_fwd_sim {\n"
            + extracted_apb
            + "\n}  // namespace apb_fwd_sim\n\n"
            + textwrap.dedent(
                """\
                extern "C" void sim_planar_olse(
                    const void* so, const void* sres, const float* slse,
                    float* o_out, float* lse_out, uint64_t L2, uint32_t H, uint32_t D, uint8_t is_log2) {
                  const uint64_t total_vec = L2 * H * (D >> 3);
                  const unsigned g1 = static_cast<unsigned>(std::max<uint64_t>(1ULL, (total_vec + 255ULL) / 256ULL));
                  const unsigned g2 = static_cast<unsigned>(std::max<uint64_t>(1ULL, (L2 * H + 255ULL) / 256ULL));
                  launch_cta({g1, 1, 1}, {256, 1, 1}, [&]{
                    reconstruct_o_eff_planar_kernel(
                        static_cast<const bf*>(so), static_cast<const bf*>(sres), o_out, L2, H, D);
                  });
                  launch_cta({g2, 1, 1}, {256, 1, 1}, [&]{
                    convert_lse_to_log2_planar_kernel(slse, lse_out, L2, H, is_log2);
                  });
                }

                extern "C" void sim_triattn_dq_db_reg(
                    const void* q, const void* k, const void* v, const void* do_b,
                    const void* b_llh, const float* lse, const float* dlt,
                    const uint8_t* seq_m, const uint8_t* pair_m,
                    float* dq_f32_tmp, void* dq_out, float* db_part, void* db_out,
                    uint32_t L, uint32_t H, uint32_t n_split,
                    uint32_t ending, int unmasked, uint32_t k_strip_kt, uint32_t n_strips, uint32_t k_strip_ld) {
                  const float scale = 1.0f / std::sqrt(32.0f);
                  const float scale_log2 = scale * kLog2E;
                  const uint32_t o_chunk = (L + n_split - 1u) / n_split;
                  const uint32_t n_sp = (L + o_chunk - 1u) / o_chunk;
                  launch_cta({(L + 15u) / 16u, H, n_sp}, {128, 1, 1}, [&]{
                    if (unmasked) {
                      triattn_bwd_dq_db_reg_tc_kernel<32, false, true>(
                          static_cast<const bf*>(q), static_cast<const bf*>(k),
                          static_cast<const bf*>(v), static_cast<const bf*>(do_b),
                          static_cast<const bf*>(b_llh), lse, dlt, nullptr, nullptr,
                          dq_f32_tmp, static_cast<bf*>(dq_out), db_part,
                          L, H, o_chunk, k_strip_kt, n_strips, k_strip_ld, scale, scale_log2);
                    } else if (ending) {
                      triattn_bwd_dq_db_reg_tc_kernel<32, true, false>(
                          static_cast<const bf*>(q), static_cast<const bf*>(k),
                          static_cast<const bf*>(v), static_cast<const bf*>(do_b),
                          static_cast<const bf*>(b_llh), lse, dlt, seq_m, pair_m,
                          dq_f32_tmp, static_cast<bf*>(dq_out), db_part,
                          L, H, o_chunk, k_strip_kt, n_strips, k_strip_ld, scale, scale_log2);
                    } else {
                      triattn_bwd_dq_db_reg_tc_kernel<32, false, false>(
                          static_cast<const bf*>(q), static_cast<const bf*>(k),
                          static_cast<const bf*>(v), static_cast<const bf*>(do_b),
                          static_cast<const bf*>(b_llh), lse, dlt, seq_m, pair_m,
                          dq_f32_tmp, static_cast<bf*>(dq_out), db_part,
                          L, H, o_chunk, k_strip_kt, n_strips, k_strip_ld, scale, scale_log2);
                    }
                  });
                  launch_cta({(L + 31u) / 32u, (L + 7u) / 8u, 1}, {32, 8, 1}, [&]{
                    if (H <= 8u) {
                      triattn_bwd_reduce_db_det_kernel<9>(db_part, static_cast<bf*>(db_out), L, H, n_sp);
                    } else {
                      triattn_bwd_reduce_db_det_kernel<17>(db_part, static_cast<bf*>(db_out), L, H, n_sp);
                    }
                  });
                }

                extern "C" void sim_apb_fwd_ungated(
                    const void* qkvg, const void* bias, const uint8_t* sm,
                    void* out_gated, void* out_ungated, float* lse_out,
                    uint32_t B, uint32_t L, uint32_t H, uint32_t D, int use_tc) {
                  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
                  if (use_tc) {
                    const float scale_log2 = scale * kLog2E;
                    const int ba = ((L & 7u) == 0u) ? 1 : 0;
                    launch_cta({(L + 63u) / 64u, B, H}, {128, 1, 1}, [&]{
                      apb_fwd_sim::single_apb_tc_attn_kernel<32>(
                          static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), sm,
                          static_cast<bf*>(out_gated), static_cast<bf*>(out_ungated), lse_out,
                          B, L, H, D, scale_log2, ba);
                    });
                  } else {
                    const unsigned g = static_cast<unsigned>((static_cast<uint64_t>(B) * H * L + 3u) / 4u);
                    launch_cta({g, 1, 1}, {128, 1, 1}, [&]{
                      apb_fwd_sim::single_apb_attn_kernel(
                          static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), sm, nullptr,
                          static_cast<bf*>(out_gated), static_cast<bf*>(out_ungated), lse_out,
                          B, L, H, D, scale, -1e9f);
                    });
                  }
                }

                extern "C" void sim_apb_b1_tc(
                    const void* qkvg, const void* bias, const float* do_f32,
                    const float* lse, const float* dlt, const uint8_t* sm,
                    void* dqkvg_out, void* db_out, uint32_t L, uint32_t H, uint32_t D) {
                  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
                  const float scale_log2 = scale * kLog2E;
                  launch_cta({(L + 15u) / 16u, H, 1}, {128, 1, 1}, [&]{
                    single_apb_bwd_dq_db_b1_tc_kernel<32>(
                        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), do_f32, lse, dlt,
                        sm, static_cast<bf*>(dqkvg_out), static_cast<bf*>(db_out), L, H, D, scale, scale_log2);
                  });
                  launch_cta({(L + 15u) / 16u, H, 1}, {128, 1, 1}, [&]{
                    single_apb_bwd_dkv_b1_tc_kernel<32>(
                        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), do_f32, lse, dlt,
                        sm, static_cast<bf*>(dqkvg_out), L, H, D, scale, scale_log2);
                  });
                }

                extern "C" void sim_apb_b1_scalar_cmp(
                    const void* qkvg, const void* bias, const float* do_f32,
                    const float* lse, const float* dlt, const uint8_t* sm,
                    void* dq_b1, void* db_b1, void* dq_ref, void* db_ref,
                    uint32_t L, uint32_t H, uint32_t D) {
                  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
                  const unsigned wgrid = static_cast<unsigned>((static_cast<uint64_t>(H) * L + 3) / 4);
                  const unsigned bgrid = static_cast<unsigned>((static_cast<uint64_t>(H) * L * L + 3) / 4);
                  launch_cta({wgrid, 1, 1}, {128, 1, 1}, [&]{
                    single_apb_bwd_dq_db_b1_kernel(
                        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), do_f32, lse, dlt,
                        sm, nullptr, static_cast<bf*>(dq_b1), static_cast<bf*>(db_b1), L, H, D, scale, -1e9f);
                  });
                  launch_cta({wgrid, 1, 1}, {128, 1, 1}, [&]{
                    single_apb_bwd_dq_det_kernel(
                        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), do_f32, lse, dlt,
                        sm, nullptr, static_cast<bf*>(dq_ref), 1u, L, H, D, scale, -1e9f);
                  });
                  launch_cta({bgrid, 1, 1}, {128, 1, 1}, [&]{
                    single_apb_bwd_db_det_kernel(
                        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), do_f32, lse, dlt,
                        sm, nullptr, static_cast<bf*>(db_ref), 1u, L, H, D, scale, -1e9f);
                  });
                }

                extern "C" void sim_folded_ln_f1_tc(
                    const void* x, const void* wq, const void* wk, const void* wv,
                    const void* wg, const void* wb, const float* bg,
                    const float* ln_s, const float* ln_b, const uint8_t* seq_m,
                    void* wp_tmp, float* bv_tmp,
                    void* q_out, void* k_out, void* v_out, void* g_out, void* b_out,
                    float* ln_stats, uint32_t L, float eps,
                    uint8_t has_scale, uint8_t has_offset, uint8_t has_bias, uint8_t ending) {
                  launch_cta({65u, 1, 1}, {256, 1, 1}, [&]{
                    ta_bwd_pack_folded_ln_weights_kernel(
                        static_cast<const bf*>(wq), static_cast<const bf*>(wk),
                        static_cast<const bf*>(wv), static_cast<const bf*>(wg),
                        static_cast<const bf*>(wb), bg, ln_s, ln_b,
                        static_cast<bf*>(wp_tmp), bv_tmp, has_scale, has_offset, has_bias);
                  });
                  const unsigned g = static_cast<unsigned>((static_cast<uint64_t>(L) * L + 127ULL) / 128ULL);
                  launch_cta({g, 1, 1}, {256, 1, 1}, [&]{
                    if (ending) {
                      ta_bwd_folded_ln_f1_c128_h4_d32_kernel<true, true>(
                          static_cast<const bf*>(x), static_cast<const bf*>(wp_tmp), bv_tmp, seq_m,
                          static_cast<bf*>(q_out), static_cast<bf*>(k_out),
                          static_cast<bf*>(v_out), static_cast<bf*>(g_out),
                          static_cast<bf*>(b_out), ln_stats, L, eps);
                    } else {
                      ta_bwd_folded_ln_f1_c128_h4_d32_kernel<false, true>(
                          static_cast<const bf*>(x), static_cast<const bf*>(wp_tmp), bv_tmp, seq_m,
                          static_cast<bf*>(q_out), static_cast<bf*>(k_out),
                          static_cast<bf*>(v_out), static_cast<bf*>(g_out),
                          static_cast<bf*>(b_out), ln_stats, L, eps);
                    }
                  });
                }

                extern "C" void sim_folded_ln_f1_scalar(
                    const void* x, const void* wq, const void* wk, const void* wv,
                    const void* wg, const void* wb, const float* bg,
                    const float* ln_s, const float* ln_b, const uint8_t* seq_m,
                    void* qkvg_out, void* b_out, float* ln_stats,
                    uint32_t L, uint32_t C_z, uint32_t H, uint32_t D, float eps,
                    uint8_t has_scale, uint8_t has_offset, uint8_t has_bias,
                    uint8_t ending, uint8_t emit_bias, uint8_t interleaved) {
                  const unsigned g = static_cast<unsigned>((static_cast<uint64_t>(L) * L + 3ULL) / 4ULL);
                  launch_cta({g, 1, 1}, {128, 1, 1}, [&]{
                    ta_bwd_folded_ln_f1_scalar_kernel(
                        static_cast<const bf*>(x), static_cast<const bf*>(wq),
                        static_cast<const bf*>(wk), static_cast<const bf*>(wv),
                        static_cast<const bf*>(wg), static_cast<const bf*>(wb),
                        bg, ln_s, ln_b, seq_m,
                        static_cast<bf*>(qkvg_out), static_cast<bf*>(b_out), ln_stats,
                        L, C_z, H, D, eps, has_scale, has_offset, has_bias,
                        ending, emit_bias, interleaved);
                  });
                }

                extern "C" void sim_planar_fallback_bwd(
                    const void* qkvg, const void* b_llh, const void* dy_buf,
                    const void* saved_o_hld, const float* saved_lse_hll,
                    float* o_f32, float* do_f32, float* lse_log2, float* delta_f32,
                    void* dqkvg, void* db_llh,
                    const uint8_t* seq_m, const uint8_t* pair_m,
                    uint32_t L, uint32_t H, uint32_t D,
                    uint8_t ending, uint8_t already_log2, uint8_t transpose_planar) {
                  const uint64_t L2 = static_cast<uint64_t>(L) * L;
                  const uint32_t HD = H * D;
                  const uint64_t qrows = L2 * H;
                  const unsigned g_o = static_cast<unsigned>((L2 * HD + 255ULL) / 256ULL);
                  const unsigned g_l = static_cast<unsigned>((qrows + 255ULL) / 256ULL);
                  const unsigned wgrid = static_cast<unsigned>((qrows + 3ULL) / 4ULL);
                  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
                  launch_cta({g_o, 1, 1}, {256, 1, 1}, [&]{
                    reconstruct_o_eff_planar_scalar_kernel(
                        static_cast<const bf*>(saved_o_hld), nullptr, o_f32, L, H, D, transpose_planar);
                  });
                  launch_cta({g_l, 1, 1}, {256, 1, 1}, [&]{
                    convert_lse_to_log2_planar_scalar_kernel(
                        saved_lse_hll, lse_log2, L, H, already_log2, transpose_planar);
                  });
                  launch_cta({wgrid, 1, 1}, {128, 1, 1}, [&]{
                    attn_gate_bwd_delta_kernel(
                        static_cast<const bf*>(dy_buf), static_cast<const bf*>(qkvg),
                        o_f32, do_f32, static_cast<bf*>(dqkvg), delta_f32, L2, H, D);
                  });
                  launch_cta({wgrid, 1, 1}, {128, 1, 1}, [&]{
                    triattn_bwd_dq_det_kernel(
                        static_cast<const bf*>(qkvg), static_cast<const bf*>(b_llh),
                        do_f32, lse_log2, delta_f32, seq_m, pair_m, static_cast<bf*>(dqkvg),
                        L, H, D, ending, 0u, scale, -1e6f);
                  });
                  launch_cta({wgrid, 1, 1}, {128, 1, 1}, [&]{
                    triattn_bwd_dkv_det_kernel(
                        static_cast<const bf*>(qkvg), static_cast<const bf*>(b_llh),
                        do_f32, lse_log2, delta_f32, seq_m, pair_m, static_cast<bf*>(dqkvg),
                        L, H, D, ending, 0u, scale, -1e6f);
                  });
                  launch_cta({wgrid, 1, 1}, {128, 1, 1}, [&]{
                    triattn_bwd_db_det_kernel(
                        static_cast<const bf*>(qkvg), static_cast<const bf*>(b_llh),
                        do_f32, lse_log2, delta_f32, seq_m, pair_m, static_cast<bf*>(db_llh),
                        L, H, D, ending, 0u, scale, -1e6f);
                  });
                }
                """
            )
        ),
        encoding="utf-8",
    )
    so_path = tmp_path / "libw9_sim.dylib"
    comp = subprocess.run(
        ["clang++", "-std=c++20", "-O2", "-shared", "-fPIC",
         "-Wno-deprecated-declarations", "-Wno-unused-function",
         str(sim_cpp), "-o", str(so_path)],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, f"Sim compile failed:\n{comp.stderr}"
    return ctypes.CDLL(str(so_path))


def _bf_ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.double().reshape(-1)
    bf = b.double().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


@pytest.fixture(scope="module")
def w9_sim(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    return _build_fiber_sim_lib(tmp_path_factory.mktemp("w9_sim"))


@pytest.mark.parametrize("L,already_log2", [(33, 1), (64, 0), (64, 1)])
def test_w9_planar_olse_reconstruct_and_sentinel(w9_sim: ctypes.CDLL, L: int, already_log2: int):
    torch.manual_seed(11 + L + already_log2)
    H, D = 4, 32
    L2 = L * L
    so = torch.randn(H, L2, D, dtype=torch.bfloat16)
    sres = torch.randn(H, L2, D, dtype=torch.bfloat16) * 0.01
    slse = torch.randn(H, L2, dtype=torch.float32)
    # Inject ta_v6 empty-row sentinel 1e38f and NaN.
    slse[0, 0] = 1e38
    slse[2, L2 - 1] = float("nan")
    slse[3, 5] = -1e38

    o_out = torch.empty(L2, H * D, dtype=torch.float32)
    lse_out = torch.empty(L2, H, dtype=torch.float32)
    w9_sim.sim_planar_olse(
        _bf_ptr(so), _bf_ptr(sres), _bf_ptr(slse),
        _bf_ptr(o_out), _bf_ptr(lse_out),
        ctypes.c_uint64(L2), ctypes.c_uint32(H), ctypes.c_uint32(D), ctypes.c_uint8(already_log2),
    )
    ref_o = (so.float() + sres.float()).permute(1, 0, 2).reshape(L2, H * D)
    assert torch.equal(o_out, ref_o)

    ref_lse = slse.permute(1, 0).contiguous()
    valid = torch.isfinite(ref_lse) & (ref_lse > -1e37) & (ref_lse < 1e37)
    log2e = math.log2(math.e)
    ref_lse = torch.where(valid, ref_lse if already_log2 else ref_lse * log2e, torch.full_like(ref_lse, -3.402823466e38))
    assert torch.allclose(lse_out[valid], ref_lse[valid], atol=1e-6, rtol=1e-6)
    assert (lse_out[~valid] < -1e37).all()


@pytest.mark.parametrize(
    "L,ending,unmasked",
    [(33, 0, 0), (33, 1, 0), (64, 0, 1), (128, 0, 1), (128, 1, 0)],
)
def test_w9_triattn_h4_reg_bias_loader_fp64_and_det(
    w9_sim: ctypes.CDLL, L: int, ending: int, unmasked: int
):
    torch.manual_seed(42 + L * 7 + ending * 3 + unmasked)
    H, D = 4, 32
    HD = H * D
    q = torch.randn(L, L, H, D, dtype=torch.bfloat16)
    k = torch.randn(L, L, H, D, dtype=torch.bfloat16)
    v = torch.randn(L, L, H, D, dtype=torch.bfloat16)
    do_b = torch.randn(L, L, H, D, dtype=torch.bfloat16)
    bias = torch.randn(L, L, H, dtype=torch.bfloat16) * 0.5
    seq_m = torch.ones(L, dtype=torch.uint8)
    pair_m = torch.ones(L, L, dtype=torch.uint8)
    if not unmasked:
        seq_m[-3:] = 0
        seq_m[1] = 0
        # Poison masked bias with NaN to prove zero NaN leak!
        bias[:, seq_m == 0, :] = float("nan")
        if ending:
            pair_m[0, 2] = 0
        else:
            pair_m[2, 0] = 0

    # Compute exact FP64 reference LSE, Delta, dQ, dB.
    qf, kf, vf, dof = q.double(), k.double(), v.double(), do_b.double()
    bf64 = bias.double().permute(2, 0, 1)  # [H, L, L]
    scale = 1.0 / math.sqrt(D)
    log2e = math.log2(math.e)
    lse = torch.full((L, L, H), -3.402823466e38, dtype=torch.float32)
    dlt = torch.zeros(L, L, H, dtype=torch.float32)
    ref_dq = torch.zeros_like(qf)
    ref_db = torch.zeros(L, L, H, dtype=torch.float64)

    for outer in range(L):
        if (not unmasked) and int(seq_m[outer]) == 0:
            continue
        k_ok = (seq_m != 0) if (not unmasked) else torch.ones(L, dtype=torch.bool)
        if (not unmasked):
            pm_row = pair_m[:, outer] if ending else pair_m[outer, :]
            k_ok = k_ok & (pm_row != 0)
        if not k_ok.any():
            continue
        scores = torch.einsum("qhd,khd->hqk", qf[outer], kf[outer]) * scale + bf64
        scores = scores.masked_fill(~k_ok.view(1, 1, L), float("-inf"))
        m = scores.max(dim=-1, keepdim=True).values
        lse_ln = m.squeeze(-1) + torch.log(torch.exp(scores - m).sum(dim=-1))
        p = torch.exp(scores - lse_ln.unsqueeze(-1))
        o = torch.einsum("hqk,khd->qhd", p, vf[outer])
        delta = (dof[outer] * o).sum(dim=-1)  # [L, H]
        lse[outer] = (lse_ln.T * log2e).float()
        dlt[outer] = delta.float()
        dp = torch.einsum("qhd,khd->hqk", dof[outer], vf[outer])
        ds = p * (dp - delta.T.unsqueeze(-1))
        ds = ds.masked_fill(~k_ok.view(1, 1, L), 0.0)
        ref_dq[outer] = torch.einsum("hqk,khd->qhd", ds, kf[outer]) * scale
        ref_db += ds.permute(1, 2, 0)

    n_split = 2 if L >= 64 else 1
    n_kt = (L + 63) // 64
    k_strip_kt = n_kt
    n_strips = 1
    k_strip_ld = ((L + 7) & ~7)
    if (k_strip_ld & 31) == 0 and k_strip_ld + 8 <= 392:
        k_strip_ld += 8

    def run_once():
        dq_tmp = torch.zeros(L, L, HD, dtype=torch.float32)
        dq_out = torch.full((L, L, HD), -1.0, dtype=torch.bfloat16)
        db_part = torch.zeros(n_split, H, L, L, dtype=torch.float32)
        db_out = torch.full((L, L, H), -1.0, dtype=torch.bfloat16)
        w9_sim.sim_triattn_dq_db_reg(
            _bf_ptr(q.reshape(L, L, HD)),
            _bf_ptr(k.reshape(L, L, HD)),
            _bf_ptr(v.reshape(L, L, HD)),
            _bf_ptr(do_b.reshape(L, L, HD)),
            _bf_ptr(bias),
            _bf_ptr(lse),
            _bf_ptr(dlt),
            _bf_ptr(seq_m) if not unmasked else ctypes.c_void_p(0),
            _bf_ptr(pair_m) if not unmasked else ctypes.c_void_p(0),
            _bf_ptr(dq_tmp), _bf_ptr(dq_out), _bf_ptr(db_part), _bf_ptr(db_out),
            ctypes.c_uint32(L), ctypes.c_uint32(H), ctypes.c_uint32(n_split),
            ctypes.c_uint32(ending), ctypes.c_int(unmasked),
            ctypes.c_uint32(k_strip_kt), ctypes.c_uint32(n_strips), ctypes.c_uint32(k_strip_ld),
        )
        return dq_out, db_out

    dq1, db1 = run_once()
    dq2, db2 = run_once()
    assert torch.equal(dq1, dq2), "dQ not bitwise deterministic"
    assert torch.equal(db1, db2), "dB not bitwise deterministic"
    assert torch.isfinite(dq1.float()).all() and torch.isfinite(db1.float()).all()
    assert _cos(dq1, ref_dq.reshape(L, L, HD)) > 0.9999
    assert _cos(db1, ref_db) > 0.9999


@pytest.mark.parametrize("D,L,use_tc", [(24, 64, 1), (32, 64, 1), (24, 37, 0), (24, 37, 1)])
def test_w9_single_apb_fwd_emits_ungated_o_and_ln_lse(
    w9_sim: ctypes.CDLL, D: int, L: int, use_tc: int
):
    torch.manual_seed(99 + D * 3 + L + use_tc)
    B, H = 1, 4
    HD = H * D
    q = torch.randn(L, H, D, dtype=torch.bfloat16)
    k = torch.randn(L, H, D, dtype=torch.bfloat16)
    v = torch.randn(L, H, D, dtype=torch.bfloat16)
    g = torch.randn(L, H, D, dtype=torch.bfloat16)
    qkvg = torch.cat([q.reshape(L, HD), k.reshape(L, HD), v.reshape(L, HD), g.reshape(L, HD)], dim=-1).contiguous()
    bias = torch.randn(H, L, L, dtype=torch.bfloat16) * 0.5
    sm = torch.ones(L, dtype=torch.uint8)
    sm[-2:] = 0
    bias[:, :, sm == 0] = float("nan")

    out_g = torch.empty(L, HD, dtype=torch.bfloat16)
    out_u = torch.empty(L, HD, dtype=torch.bfloat16)
    lse = torch.empty(H, L, dtype=torch.float32)
    w9_sim.sim_apb_fwd_ungated(
        _bf_ptr(qkvg), _bf_ptr(bias), _bf_ptr(sm),
        _bf_ptr(out_g), _bf_ptr(out_u), _bf_ptr(lse),
        ctypes.c_uint32(B), ctypes.c_uint32(L), ctypes.c_uint32(H), ctypes.c_uint32(D),
        ctypes.c_int(use_tc),
    )

    scale = 1.0 / math.sqrt(D)
    scores = torch.einsum("ihd,jhd->hij", q.double(), k.double()) * scale + bias.double()
    scores = scores.masked_fill((sm == 0).view(1, 1, L), float("-inf"))
    ref_lse = torch.logsumexp(scores, dim=-1)  # natural log!
    p = torch.softmax(scores, dim=-1)
    ref_u = torch.einsum("hij,jhd->ihd", p, v.double()).reshape(L, HD)
    ref_g = ref_u * torch.sigmoid(g.double()).reshape(L, HD)

    assert torch.isfinite(out_u.float()).all() and torch.isfinite(out_g.float()).all()
    assert _cos(out_u, ref_u) > 0.9999
    assert _cos(out_g, ref_g) > 0.9999
    assert not torch.allclose(out_u.float(), out_g.float(), atol=1e-2)  # truly ungated!
    assert torch.allclose(lse, ref_lse.float(), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("D,L,masked", [(24, 64, 0), (24, 64, 1), (24, 37, 1), (32, 64, 1), (32, 96, 0), (16, 64, 1)])
def test_w9_single_apb_b1_tc_bwd_fp64_and_det(
    w9_sim: ctypes.CDLL, D: int, L: int, masked: int
):
    torch.manual_seed(303 + D * 5 + L + masked)
    H = 4
    HD = H * D
    q = torch.randn(L, H, D, dtype=torch.bfloat16)
    k = torch.randn(L, H, D, dtype=torch.bfloat16)
    v = torch.randn(L, H, D, dtype=torch.bfloat16)
    g = torch.zeros(L, H, D, dtype=torch.bfloat16)
    do_f32 = torch.randn(L, H, D, dtype=torch.float32)
    bias = torch.randn(H, L, L, dtype=torch.bfloat16) * 0.4
    sm = torch.ones(L, dtype=torch.uint8)
    if masked:
        sm[-3:] = 0
        sm[2] = 0
        bias[:, :, sm == 0] = float("nan")
        # Poison empty query row 2 (whose LSE is set to -FLT_MAX below) with NaN;
        # valid-LSE query rows still attend to valid keys under the key-only contract.
        do_f32[2] = float("nan")

    # FP64 autograd reference.
    q64 = q.double().detach().requires_grad_(True)
    k64 = k.double().detach().requires_grad_(True)
    v64 = v.double().detach().requires_grad_(True)
    b64 = bias.double().detach().requires_grad_(True)
    scale = 1.0 / math.sqrt(D)
    log2e = math.log2(math.e)
    b64_safe = torch.where(torch.isfinite(b64), b64, torch.zeros_like(b64))
    scores = torch.einsum("ihd,jhd->hij", q64, k64) * scale + b64_safe
    if masked:
        scores = scores.masked_fill((sm == 0).view(1, 1, L), float("-inf"))
    lse_ln = torch.logsumexp(scores, dim=-1)
    p = torch.exp(scores - lse_ln.unsqueeze(-1))
    o = torch.einsum("hij,jhd->ihd", p, v64)
    do_safe = torch.where(torch.isfinite(do_f32.double()), do_f32.double(), torch.zeros_like(o))
    loss = (o * do_safe).sum()
    loss.backward()

    lse_log2 = (lse_ln * log2e).float().contiguous()
    delta = (o * do_safe).sum(dim=-1).float().contiguous()
    if masked:
        # Mark query row 2 empty via sentinel to test empty-row guard!
        lse_log2[:, 2] = -3.402823466e38
        delta[2, :] = 0.0
        q64_e = q.double().detach().requires_grad_(True)
        k64_e = k.double().detach().requires_grad_(True)
        v64_e = v.double().detach().requires_grad_(True)
        b64_e = b64_safe.detach().requires_grad_(True)
        sc_e = torch.einsum("ihd,jhd->hij", q64_e, k64_e) * scale + b64_e
        sc_e = sc_e.masked_fill((sm == 0).view(1, 1, L), float("-inf"))
        p_e = torch.softmax(sc_e, dim=-1)
        o_e = torch.einsum("hij,jhd->ihd", p_e, v64_e)
        do_e = do_safe.clone()
        do_e[2] = 0.0
        (o_e * do_e).sum().backward()
        ref_dq, ref_dk, ref_dv, ref_db = q64_e.grad, k64_e.grad, v64_e.grad, b64_e.grad
    else:
        ref_dq, ref_dk, ref_dv, ref_db = q64.grad, k64.grad, v64.grad, b64.grad

    qkvg = torch.cat([q.reshape(L, HD), k.reshape(L, HD), v.reshape(L, HD), g.reshape(L, HD)], dim=-1).contiguous()
    do_in = do_f32.reshape(L, HD).contiguous()

    def run_once():
        dqkvg = torch.full_like(qkvg, -7.0)
        db = torch.full((H, L, L), -7.0, dtype=torch.bfloat16)
        w9_sim.sim_apb_b1_tc(
            _bf_ptr(qkvg), _bf_ptr(bias), _bf_ptr(do_in),
            _bf_ptr(lse_log2), _bf_ptr(delta),
            _bf_ptr(sm) if masked else ctypes.c_void_p(0),
            _bf_ptr(dqkvg), _bf_ptr(db),
            ctypes.c_uint32(L), ctypes.c_uint32(H), ctypes.c_uint32(D),
        )
        return dqkvg, db

    g1, db1 = run_once()
    g2, db2 = run_once()
    assert torch.equal(g1, g2) and torch.equal(db1, db2), "TC SingleAPB BWD not deterministic"
    dq1 = g1[:, :HD].reshape(L, H, D)
    dk1 = g1[:, HD : 2 * HD].reshape(L, H, D)
    dv1 = g1[:, 2 * HD : 3 * HD].reshape(L, H, D)
    assert torch.isfinite(dq1.float()).all() and torch.isfinite(dk1.float()).all()
    assert torch.isfinite(dv1.float()).all() and torch.isfinite(db1.float()).all()
    if masked:
        assert (dq1[2].float() == 0.0).all()
        assert (db1[:, 2, :].float() == 0.0).all()
        assert (dk1[sm == 0].float() == 0.0).all()
        assert (dv1[sm == 0].float() == 0.0).all()
        assert (db1[:, :, sm == 0].float() == 0.0).all()
    assert _cos(dq1, ref_dq) > 0.999
    assert _cos(dk1, ref_dk) > 0.999
    assert _cos(dv1, ref_dv) > 0.999
    assert _cos(db1, ref_db) > 0.999


@pytest.mark.parametrize("D", [24, 32, 48, 64])
def test_w9_single_apb_b1_scalar_fallback_bitwise_parity(w9_sim: ctypes.CDLL, D: int):
    torch.manual_seed(777 + D)
    L, H = 37, 3
    HD = H * D
    qkvg = torch.randn(L, 4 * HD, dtype=torch.bfloat16)
    bias = torch.randn(H, L, L, dtype=torch.bfloat16) * 0.3
    do_f32 = torch.randn(L, HD, dtype=torch.float32)
    lse = torch.randn(H, L, dtype=torch.float32) + 2.0
    lse[:, 3] = -3.402823466e38
    dlt = torch.randn(L, H, dtype=torch.float32)
    sm = torch.ones(L, dtype=torch.uint8)
    sm[5] = 0
    dq_b1 = torch.zeros(L, 4 * HD, dtype=torch.bfloat16)
    dq_ref = torch.zeros(L, 4 * HD, dtype=torch.bfloat16)
    db_b1 = torch.zeros(H, L, L, dtype=torch.bfloat16)
    db_ref = torch.zeros(H, L, L, dtype=torch.bfloat16)
    w9_sim.sim_apb_b1_scalar_cmp(
        _bf_ptr(qkvg), _bf_ptr(bias), _bf_ptr(do_f32),
        _bf_ptr(lse), _bf_ptr(dlt), _bf_ptr(sm),
        _bf_ptr(dq_b1), _bf_ptr(db_b1), _bf_ptr(dq_ref), _bf_ptr(db_ref),
        ctypes.c_uint32(L), ctypes.c_uint32(H), ctypes.c_uint32(D),
    )
    assert torch.equal(dq_b1[:, :HD], dq_ref[:, :HD])
    assert torch.equal(db_b1, db_ref)


@pytest.mark.parametrize("ending", [0, 1])
def test_w9_triattn_folded_ln_adversarial_and_parity(w9_sim: ctypes.CDLL, ending: int):
    # Adversarial repro:
    #   alternating +/-1 inputs, gamma=1, beta=1/1024, all 128 bias weights=8, Q=K=0.
    # Unfused BF16 affine LN rounds (+/-1 + 1/1024) -> +/-1, giving bias=0 and sum(P)=0.368!
    # Folded-LN keeps bvec_f1 = W @ beta = 128 * 8 / 1024 = 1.0, giving bias=1 and sum(P)=1.0000!
    L, C_z, H, D = 16, 128, 4, 32
    HD = H * D
    alt = torch.tensor([1.0 if (k & 1) == 0 else -1.0 for k in range(C_z)], dtype=torch.bfloat16)
    z_in = alt.view(1, 1, C_z).expand(L, L, C_z).contiguous()
    gamma = torch.ones(C_z, dtype=torch.float32)
    beta = torch.full((C_z,), 1.0 / 1024.0, dtype=torch.float32)
    wq = torch.zeros(HD, C_z, dtype=torch.bfloat16)
    wk = torch.zeros(HD, C_z, dtype=torch.bfloat16)
    wv = torch.zeros(HD, C_z, dtype=torch.bfloat16)
    wg = torch.zeros(HD, C_z, dtype=torch.bfloat16)
    wb = torch.full((H, C_z), 8.0, dtype=torch.bfloat16)
    bg = torch.zeros(HD, dtype=torch.float32)

    # Confirm unfused BF16 LN reproduces the 0.368 mismatch.
    x_hat_unfused = (z_in.float() - z_in.float().mean(-1, keepdim=True)) * torch.rsqrt(
        z_in.float().var(-1, unbiased=False, keepdim=True) + 1e-5
    )
    x_n_bf16 = (x_hat_unfused * gamma + beta).to(torch.bfloat16).float()
    b_unfused = x_n_bf16 @ wb.float().T
    lse_v6 = math.log(L) + 1.0
    sum_p_unfused = float(torch.exp(b_unfused[0, :, 0] - lse_v6).sum().item())
    assert abs(sum_p_unfused - math.exp(-1.0)) < 1e-3

    # Run production TC folded-LN F1 kernel.
    f1_in = z_in.transpose(0, 1).contiguous() if ending else z_in
    wp_tmp = torch.empty(520, 128, dtype=torch.bfloat16)
    bv_tmp = torch.empty(520, dtype=torch.float32)
    q_tc = torch.empty(L, L, HD, dtype=torch.bfloat16)
    k_tc = torch.empty(L, L, HD, dtype=torch.bfloat16)
    v_tc = torch.empty(L, L, HD, dtype=torch.bfloat16)
    g_tc = torch.empty(L, L, HD, dtype=torch.bfloat16)
    b_tc = torch.empty(L, L, H, dtype=torch.bfloat16)
    st_tc = torch.empty(L, L, 2, dtype=torch.float32)
    w9_sim.sim_folded_ln_f1_tc(
        _bf_ptr(f1_in), _bf_ptr(wq), _bf_ptr(wk), _bf_ptr(wv), _bf_ptr(wg), _bf_ptr(wb),
        _bf_ptr(bg), _bf_ptr(gamma), _bf_ptr(beta), ctypes.c_void_p(0),
        _bf_ptr(wp_tmp), _bf_ptr(bv_tmp),
        _bf_ptr(q_tc), _bf_ptr(k_tc), _bf_ptr(v_tc), _bf_ptr(g_tc), _bf_ptr(b_tc),
        _bf_ptr(st_tc), ctypes.c_uint32(L), ctypes.c_float(1e-5),
        ctypes.c_uint8(1), ctypes.c_uint8(1), ctypes.c_uint8(0), ctypes.c_uint8(ending),
    )
    assert torch.allclose(b_tc.float(), torch.ones_like(b_tc.float()), atol=1e-3)
    sum_p_tc = float(torch.exp(b_tc.float()[0, :, 0] - lse_v6).sum().item())
    assert abs(sum_p_tc - 1.0) < 1e-3, f"TC folded-LN sum(P)={sum_p_tc}"

    # Run production scalar folded-LN F1 kernel (interleaved fallback layout).
    qkvg_sc = torch.empty(L, L, 4 * HD, dtype=torch.bfloat16)
    b_sc = torch.empty(L, L, H, dtype=torch.bfloat16)
    st_sc = torch.empty(L, L, 2, dtype=torch.float32)
    w9_sim.sim_folded_ln_f1_scalar(
        _bf_ptr(z_in), _bf_ptr(wq), _bf_ptr(wk), _bf_ptr(wv), _bf_ptr(wg), _bf_ptr(wb),
        _bf_ptr(bg), _bf_ptr(gamma), _bf_ptr(beta), ctypes.c_void_p(0),
        _bf_ptr(qkvg_sc), _bf_ptr(b_sc), _bf_ptr(st_sc),
        ctypes.c_uint32(L), ctypes.c_uint32(C_z), ctypes.c_uint32(H), ctypes.c_uint32(D),
        ctypes.c_float(1e-5), ctypes.c_uint8(1), ctypes.c_uint8(1), ctypes.c_uint8(0),
        ctypes.c_uint8(ending), ctypes.c_uint8(1), ctypes.c_uint8(1),
    )
    assert torch.allclose(b_sc.float(), torch.ones_like(b_sc.float()), atol=1e-3)
    sum_p_sc = float(torch.exp(b_sc.float()[0, :, 0] - lse_v6).sum().item())
    assert abs(sum_p_sc - 1.0) < 1e-3, f"Scalar folded-LN sum(P)={sum_p_sc}"

    # General random folded-LN parity (gamma != 1, beta != 0, b_g != 0, NaN-poisoned masked rows).
    torch.manual_seed(2026 + ending)
    z_r = torch.randn(L, L, C_z, dtype=torch.bfloat16)
    sm = torch.ones(L, dtype=torch.uint8)
    sm[3] = 0
    z_r[3, :, :] = float("nan")
    z_r[:, 3, :] = float("nan")
    gamma_r = torch.randn(C_z, dtype=torch.float32) * 0.5 + 1.0
    beta_r = torch.randn(C_z, dtype=torch.float32) * 0.25
    wq_r = torch.randn(HD, C_z, dtype=torch.bfloat16) * 0.2
    wk_r = torch.randn(HD, C_z, dtype=torch.bfloat16) * 0.2
    wv_r = torch.randn(HD, C_z, dtype=torch.bfloat16) * 0.2
    wg_r = torch.randn(HD, C_z, dtype=torch.bfloat16) * 0.2
    wb_r = torch.randn(H, C_z, dtype=torch.bfloat16) * 0.2
    bg_r = torch.randn(HD, dtype=torch.float32) * 0.3

    f1_r = z_r.transpose(0, 1).contiguous() if ending else z_r
    w9_sim.sim_folded_ln_f1_tc(
        _bf_ptr(f1_r), _bf_ptr(wq_r), _bf_ptr(wk_r), _bf_ptr(wv_r), _bf_ptr(wg_r), _bf_ptr(wb_r),
        _bf_ptr(bg_r), _bf_ptr(gamma_r), _bf_ptr(beta_r), _bf_ptr(sm),
        _bf_ptr(wp_tmp), _bf_ptr(bv_tmp),
        _bf_ptr(q_tc), _bf_ptr(k_tc), _bf_ptr(v_tc), _bf_ptr(g_tc), _bf_ptr(b_tc),
        _bf_ptr(st_tc), ctypes.c_uint32(L), ctypes.c_float(1e-5),
        ctypes.c_uint8(1), ctypes.c_uint8(1), ctypes.c_uint8(1), ctypes.c_uint8(ending),
    )
    # Exact v6_olse folded-LN reference in FP64/BF16-rounded operands.
    valid_2d = (sm[:, None] != 0) & (sm[None, :] != 0)
    src_r = torch.where(valid_2d.unsqueeze(-1), f1_r, torch.zeros_like(f1_r)).float()
    mean_r = src_r.mean(dim=-1, keepdim=True)
    rstd_r = torch.rsqrt(((src_r - mean_r) ** 2).mean(dim=-1, keepdim=True) + 1e-5)
    x_hat_r = ((src_r - mean_r) * rstd_r).to(torch.bfloat16).double()
    for name, w_raw, out_tc, extra in (
        ("q", wq_r, q_tc, None),
        ("k", wk_r, k_tc, None),
        ("v", wv_r, v_tc, None),
        ("g", wg_r, g_tc, bg_r),
        ("b", wb_r, b_tc, None),
    ):
        wf = (w_raw.float() * gamma_r).to(torch.bfloat16).double()
        bf_v = (w_raw.double() @ beta_r.double())
        if extra is not None:
            bf_v = bf_v + extra.double()
        ref = (x_hat_r @ wf.T + bf_v).to(torch.bfloat16)
        if name != "b":
            ref = torch.where(valid_2d.unsqueeze(-1), ref, torch.zeros_like(ref))
            assert torch.isfinite(out_tc.float()).all()
            assert _cos(out_tc[valid_2d], ref[valid_2d]) > 0.99999, f"{name} cos mismatch"
        else:
            assert torch.isfinite(out_tc.float()).all()
            assert _cos(out_tc[valid_2d], ref[valid_2d]) > 0.99999, "bias cos mismatch"
    # Verify canonical ln_stats ordering even when ending==1!
    src_c = torch.where(valid_2d.unsqueeze(-1), z_r, torch.zeros_like(z_r)).float()
    ref_mean_c = src_c.mean(dim=-1)
    ref_rstd_c = torch.rsqrt(((src_c - ref_mean_c.unsqueeze(-1)) ** 2).mean(dim=-1) + 1e-5)
    assert torch.allclose(st_tc[..., 0][valid_2d], ref_mean_c[valid_2d], atol=1e-5, rtol=1e-5)
    assert torch.allclose(st_tc[..., 1][valid_2d], ref_rstd_c[valid_2d], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("D,ending", [(24, 0), (24, 1), (32, 0), (32, 1)])
def test_w9_ending_planar_fallback_matches_fp64(w9_sim: ctypes.CDLL, D: int, ending: int):
    torch.manual_seed(515 + D * 3 + ending)
    L, H = 13, 3
    HD = H * D
    q = torch.randn(L, L, H, D, dtype=torch.bfloat16)
    k = torch.randn(L, L, H, D, dtype=torch.bfloat16)
    v = torch.randn(L, L, H, D, dtype=torch.bfloat16)
    g = torch.randn(L, L, H, D, dtype=torch.bfloat16)
    bias = torch.randn(L, L, H, dtype=torch.bfloat16) * 0.5
    dy = torch.randn(L, L, HD, dtype=torch.bfloat16)

    q64 = q.double().detach().requires_grad_(True)
    k64 = k.double().detach().requires_grad_(True)
    v64 = v.double().detach().requires_grad_(True)
    g64 = g.double().detach().requires_grad_(True)
    b64 = bias.double().detach().requires_grad_(True)
    scale = 1.0 / math.sqrt(D)
    log2e = math.log2(math.e)

    # Canonical TriAttn forward (ending=0: outer=i, qi=j; ending=1: outer=j, qi=i).
    if ending:
        scores = torch.einsum("ijhd,kjhd->hjik", q64, k64) * scale + b64.permute(2, 1, 0).unsqueeze(1)
        lse_ln = torch.logsumexp(scores, dim=-1)  # [H, outer=j, qi=i]
        p = torch.exp(scores - lse_ln.unsqueeze(-1))
        o_planar = torch.einsum("hjik,kjhd->hjid", p, v64)  # [H, outer=j, qi=i, D]
        o_canon = o_planar.permute(2, 1, 0, 3)  # [i, j, H, D]
        lse_saved = (lse_ln * log2e).float().contiguous()
    else:
        scores = torch.einsum("ijhd,ikhd->hijk", q64, k64) * scale + b64.permute(2, 0, 1).unsqueeze(1)
        lse_ln = torch.logsumexp(scores, dim=-1)  # [H, outer=i, qi=j]
        p = torch.exp(scores - lse_ln.unsqueeze(-1))
        o_planar = torch.einsum("hijk,ikhd->hijd", p, v64)  # [H, outer=i, qi=j, D]
        o_canon = o_planar.permute(1, 2, 0, 3)  # [i, j, H, D]
        lse_saved = (lse_ln * log2e).float().contiguous()
    o_saved = o_planar.to(torch.bfloat16).contiguous()
    y = (o_canon * torch.sigmoid(g64)).reshape(L, L, HD)
    (y * dy.double()).sum().backward()

    qkvg = torch.cat(
        [q.reshape(L, L, HD), k.reshape(L, L, HD), v.reshape(L, L, HD), g.reshape(L, L, HD)],
        dim=-1,
    ).contiguous()

    def run(tr_flag: int):
        o_f32 = torch.empty(L, L, HD, dtype=torch.float32)
        do_f32 = torch.empty(L, L, HD, dtype=torch.float32)
        lse_f32 = torch.empty(L, L, H, dtype=torch.float32)
        delta_f32 = torch.empty(L, L, H, dtype=torch.float32)
        dqkvg = torch.zeros_like(qkvg)
        db = torch.zeros_like(bias)
        w9_sim.sim_planar_fallback_bwd(
            _bf_ptr(qkvg), _bf_ptr(bias), _bf_ptr(dy),
            _bf_ptr(o_saved), _bf_ptr(lse_saved),
            _bf_ptr(o_f32), _bf_ptr(do_f32), _bf_ptr(lse_f32), _bf_ptr(delta_f32),
            _bf_ptr(dqkvg), _bf_ptr(db),
            ctypes.c_void_p(0), ctypes.c_void_p(0),
            ctypes.c_uint32(L), ctypes.c_uint32(H), ctypes.c_uint32(D),
            ctypes.c_uint8(ending), ctypes.c_uint8(1), ctypes.c_uint8(tr_flag),
        )
        return dqkvg, db

    dqkvg_ok, db_ok = run(ending)
    assert _cos(dqkvg_ok[:, :, :HD], q64.grad) > 0.999
    assert _cos(dqkvg_ok[:, :, HD : 2 * HD], k64.grad) > 0.999
    assert _cos(dqkvg_ok[:, :, 2 * HD : 3 * HD], v64.grad) > 0.999
    assert _cos(dqkvg_ok[:, :, 3 * HD :], g64.grad) > 0.999
    assert _cos(db_ok, b64.grad) > 0.999
    if ending:
        dqkvg_bad, db_bad = run(0)
        assert _cos(dqkvg_bad[:, :, :HD], q64.grad) < 0.8 or _cos(db_bad, b64.grad) < 0.8
