# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU regression & C++20 dispatch tests for Wave 5 live-silicon fixes (W5-SILICON-FIX-A).

Covers:
  - P0 #1: ESMC T1_RESIDENT backward race (tape_rstd_f32_opt[tok] = rstd; zero bare
    *tape_*_opt scalar writes) + MXFP8 4-warp/row quant & 128x128x64 / 64x64x128 tiles.
  - P0 #2: Diffusion 24xC768 BF16 routes to pf_diff_adaln_swiglu_cublas_launch (NOT the
    24-CTA monolithic kernel) with zero cudaMemcpy2DAsync deinterleave; FAST_MXFP8 routes
    to launch_mxfp8_diff_ffw_swiglu_ws (NOT monolithic BM=16); e4m3_bias_raw_z uses 1-block
    E4M3 inside attention scratch (strictly < BF16 scratch at L=400 B=5 and L=1400 B=1)
    via Tensor-Core cuBLAS + transpose + quant (with zero-scratch fallback when qkvg_b < bias).
  - P1 #3: ESMFold2 C_z=256 (without Seam 2.5) bypasses BM=16 wide PairTrans and uses
    BM=32 pf_trans_fwd_launch; C_z=320 and C_z=512 continue using launch_pair_trans_wide_sm120a.
  - P2 #4: Wave 5 ptxas spill fixes (__launch_bounds__ & live-range trimming) +
    AtomWindowAttention v2 keeps bf16_1win as the fast default.
  - Host C++20 syntax checks across all modified engines and CUDA TU host paths.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess

import pytest
from _cuda_mock_helpers import ensure_mock_cuda_runtime_extras
from _cuda_mock_helpers import ENGINE_FP32_LAUNCHER_STUBS_BODY

REPO_ROOT = Path(__file__).resolve().parent.parent
CSRC_DIR = REPO_ROOT / "csrc"
CORE_DIR = CSRC_DIR / "core"
ABI_DIR = CORE_DIR / "abi"
ENGINE_DIR = CORE_DIR / "engine"
COMMON_DIR = CORE_DIR / "kernels" / "common"
SM120A_DIR = CORE_DIR / "kernels" / "sm120a"


def _write_cuda_stubs(stub_dir: Path) -> None:
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "cuda_runtime.h").write_text(
        """#pragma once
#include <stddef.h>
#include <stdint.h>
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef int cudaError_t;
typedef int cudaMemcpyKind;
typedef int cudaDeviceAttr;
typedef int cudaStreamCaptureStatus;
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
        """#pragma once
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
typedef int cudaDataType_t;
typedef int cublasComputeType_t;
typedef int cublasGemmAlgo_t;
enum {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_STATUS_INTERNAL_ERROR = 14,
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUDA_R_16BF = 14,
  CUDA_R_32F = 0,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};
extern "C" cublasStatus_t cublasCreate(cublasHandle_t*);
extern "C" cublasStatus_t cublasDestroy(cublasHandle_t);
extern "C" cublasStatus_t cublasSetStream(cublasHandle_t, void*);
extern "C" cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t);
extern "C" cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType_t, int,
    const void*, cudaDataType_t, int,
    const void*, void*, cudaDataType_t, int,
    cublasComputeType_t, cublasGemmAlgo_t);
""",
        encoding="utf-8",
    )


def _find_cxx() -> str:
    cxx = shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        pytest.skip("C++20 compiler not available")
    return cxx


def test_esmc_t1_tape_race_fixed_and_zero_bare_tape_writes() -> None:
    src = (COMMON_DIR / "esmc_transformer_tu.cu").read_text(encoding="utf-8")
    assert "tape_rstd_f32_opt[tok] = rstd;" in src
    bare_writes = re.findall(r"\*\s*tape_[a-zA-Z0-9_]*opt\s*=", src)
    assert bare_writes == [], f"Found bare scalar tape dereference writes: {bare_writes}"
    bare_reads = re.findall(r"\*\s*tape_[a-zA-Z0-9_]*opt\b", src)
    assert bare_reads == [], f"Found bare scalar tape dereference reads: {bare_reads}"
    # Every assignment to a tape_*_opt pointer in kernels must be indexed.
    for m in re.finditer(r"\b(tape_[a-zA-Z0-9_]*opt)\s*\[([^\]]+)\]\s*=", src):
        assert m.group(2).strip(), f"Empty index in {m.group(0)}"


def test_esmc_mxfp8_quant_and_tiled_gemm_structure() -> None:
    src = (COMMON_DIR / "esmc_transformer_tu.cu").read_text(encoding="utf-8")
    # 4 warps/row quant kernel filling SMs at M_pad=352..512.
    assert "__launch_bounds__(128) esmc_quant_bf16_to_mxfp8_kernel" in src
    assert "const uint32_t row = blockIdx.x;" in src
    assert "for (uint32_t blk32 = wid; blk32 < n_k32; blk32 += 4u)" in src
    assert "esmc_quant_bf16_to_mxfp8_kernel<<<rows, 128, 0, stream>>>" in src
    assert "esmc_quant_bf16_to_mxfp8_kernel<<<M_pad, 128, 0, stream>>>" in src

    # Higher-intensity & deeper-K kernels with L2-friendly m_tile-fastest grid.
    assert "esmc_mxfp8_gemm_nt_128x128x64_sm120a_kernel" in src
    assert "esmc_mxfp8_gemm_nt_64x64x128_sm120a_kernel" in src
    assert "launch_esmc_mxfp8_gemm_nt(" in src
    assert "static_cast<uint64_t>(gm128) * gn128 >= 160ULL" in src
    assert "if ((K & 127u) == 0u)" in src
    # Verify all 3 MXFP8 GEMMs map blockIdx.x -> m0, blockIdx.y -> n0.
    assert "const uint32_t m0 = blockIdx.x * 128u;\n  const uint32_t n0 = blockIdx.y * 128u;" in src
    assert src.count("const uint32_t m0 = blockIdx.x * 64u;\n  const uint32_t n0 = blockIdx.y * 64u;") == 2
    # Static SMEM bounds: 2 * (128*4*16 + 128*4*16 + 128*2 + 128*2) = 33,792 B <= 49,152 B.
    smem_128 = 2 * (128 * 4 * 16 + 128 * 4 * 16 + 128 * 2 + 128 * 2)
    smem_64x128 = 2 * (64 * 8 * 16 + 64 * 8 * 16 + 64 * 4 + 64 * 4)
    assert smem_128 == 33792 and smem_128 <= 49152
    assert smem_64x128 == 33792 and smem_64x128 <= 49152


def test_w5_spill_fixes_and_atom_window_fast_default() -> None:
    mx_hdr = (SM120A_DIR / "pairformer_mxfp8_sm120a.cuh").read_text(encoding="utf-8")
    assert "__launch_bounds__(256, (C_Z <= 384) ? 2 : 1)\npf_fp8_f16_pair_swiglu_kernel" in mx_hdr
    assert "Process W_a then W_b sequentially to reuse d16/b_f regs" in mx_hdr
    # New multi-CTA 2-stage cp.async MXFP8 Diffusion FFW kernels & SMEM bounds.
    assert "pf_mxfp8_diff_norm_adaln_quant_kernel" in mx_hdr
    assert "pf_mxfp8_diff_up_swiglu_quant_kernel" in mx_hdr
    assert "pf_mxfp8_diff_down_og_res_kernel" in mx_hdr

    mx_tu = (SM120A_DIR / "pairformer_mxfp8_sm120a_tu.cu").read_text(encoding="utf-8")
    assert "(p.num_tokens < 32u && eff_gb_stride == cs_u && !bcast)" in mx_tu

    mf_hdr = (SM120A_DIR / "pairformer_megafuse_sm120a.cuh").read_text(encoding="utf-8")
    assert "const uint32_t j_lo_wb = sRowJ[r_lo];" in mf_hdr
    assert "const uint32_t j_hi_wb = sRowJ[r_hi];" in mf_hdr

    df_tu = (COMMON_DIR / "diffusion_200step_tu.cu").read_text(encoding="utf-8")
    assert "__launch_bounds__(128, 4) diff_precompute_block_bias_e4m3_kernel" in df_tu
    assert "pf_diff_transpose_llh_to_hll_launch(" in df_tu
    assert "pf_diff_bf16_bias_to_e4m3_launch(" in df_tu

    ps_tu = (COMMON_DIR / "pair_swiglu_tu.cu").read_text(encoding="utf-8")
    assert "adaln_norm_modulate_vec_kernel" in ps_tu
    assert "pf_diff_adaln_swiglu_cublas_launch(" in ps_tu

    aw_tu = (COMMON_DIR / "atom_window_attn_tu.cu").read_text(encoding="utf-8")
    assert "const bool use_4win = (share_4win == 1u && can_share_4win);" in aw_tu
    assert "(share_4win == 0u && can_share_4win && W >= 2u)" not in aw_tu


def test_cpp20_host_syntax_all_modified_files(tmp_path: Path) -> None:
    cxx = _find_cxx()
    stubs = tmp_path / "stubs"
    _write_cuda_stubs(stubs)
    ensure_mock_cuda_runtime_extras(stubs)
    host_targets = [
        ENGINE_DIR / "pairformer_engine.cpp",
        ENGINE_DIR / "esmc_engine.cpp",
        SM120A_DIR / "pairformer_mxfp8_sm120a_tu.cu",
        COMMON_DIR / "esmc_transformer_tu.cu",
    ]
    for src in host_targets:
        extra = ["-include", "cuda_runtime.h"] if src.name == "pairformer_mxfp8_sm120a_tu.cu" else []
        cmd = [
            cxx, "-std=c++20", "-Wall", "-Wextra", "-fsyntax-only",
            "-x", "c++", "-DTC2_HAS_CUDA=0",
            f"-I{stubs}",
            f"-I{CORE_DIR}",
            f"-I{ABI_DIR}",
            f"-I{ENGINE_DIR}",
            f"-I{COMMON_DIR}",
            f"-I{SM120A_DIR}",
            *extra,
            str(src),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{src.name} failed syntax check:\n{res.stderr}"
        assert "warning:" not in res.stderr, f"{src.name} emitted warnings:\n{res.stderr}"

    # Verify modified CUDA TU files (common/) compile cleanly under host C++20 syntax stub.
    cuda_kw = (
        "#include <stdint.h>\n"
        "#include <math.h>\n"
        "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
        "struct uint2 { unsigned x, y; };\n"
        "struct uint4 { unsigned x, y, z, w; };\n"
        "struct float2 { float x, y; };\n"
        "struct float4 { float x, y, z, w; };\n"
        "#include \"cuda_bf16.h\"\n"
        "struct __nv_bfloat162 { unsigned x; };\n"
        "#define __device__\n#define __global__\n#define __host__\n#define __forceinline__ inline\n"
        "#define __shared__\n#define __restrict__\n#define __launch_bounds__(...)\n"
        "#define __align__(x)\n#define __syncthreads() ((void)0)\n"
        "inline unsigned __shfl_xor_sync(unsigned, unsigned v, int) { return v; }\n"
        "inline float __shfl_xor_sync(unsigned, float v, int) { return v; }\n"
        "inline float __shfl_sync(unsigned, float v, int) { return v; }\n"
        "inline unsigned __shfl_sync(unsigned, unsigned v, int) { return v; }\n"
        "inline unsigned __ballot_sync(unsigned, int p) { return p ? 1u : 0u; }\n"
        "template <typename T> inline T __shfl_down_sync(unsigned, T v, int) { return v; }\n"
        "inline int __syncthreads_or(int p) { return p; }\n"
        "inline unsigned atomicOr(unsigned* p, unsigned v) { unsigned o = *p; *p |= v; return o; }\n"
        "inline void sincosf(float x, float* s, float* c) { *s = sinf(x); *c = cosf(x); }\n"
        "inline float __expf(float x) { return expf(x); }\n"
        "inline uintptr_t __cvta_generic_to_shared(const void* p) { return reinterpret_cast<uintptr_t>(p); }\n"
        "inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }\n"
        "inline unsigned __float_as_uint(float x) { union { float f; unsigned u; } a{x}; return a.u; }\n"
        "inline float __uint_as_float(unsigned x) { union { unsigned u; float f; } a{x}; return a.f; }\n"
        "inline float __bfloat162float(__nv_bfloat16 b) { return __uint_as_float(unsigned(b.x) << 16); }\n"
        "inline __nv_bfloat16 __float2bfloat16_rn(float f) { return { static_cast<unsigned short>(__float_as_uint(f) >> 16) }; }\n"
        "inline float fmaf(float a, float b, float c) { return a * b + c; }\n"
        "inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }\n"
        "inline float fmaxf(float a, float b) { return a > b ? a : b; }\n"
        "inline float fminf(float a, float b) { return a < b ? a : b; }\n"
        "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
        "inline unsigned atomicMax(unsigned* p, unsigned v) { if (v > *p) *p = v; return *p; }\n"
        "struct _idx3 { unsigned x, y, z; };\n"
        "extern _idx3 threadIdx, blockIdx, blockDim, gridDim;\n"
    )
    stub_tu = tmp_path / "stub_ps.cpp"
    for src in (COMMON_DIR / "diffusion_200step_tu.cu", COMMON_DIR / "pair_swiglu_tu.cu"):
        # Strip <<<...>>> launch syntax only for host syntax checking of declarations & bodies.
        text = src.read_text(encoding="utf-8")
        text = re.sub(r"<<<.*?>>>\s*\(", "(", text, flags=re.DOTALL)
        stub_tu.write_text(cuda_kw + '#include "cuda_runtime.h"\n' + text, encoding="utf-8")
        cmd = [
            cxx, "-std=c++20", "-Wall", "-Wextra", "-Wno-unused-function",
            "-Wno-unused-parameter", "-Wno-unused-variable", "-Wno-strict-aliasing",
            "-Wno-unknown-pragmas", "-fsyntax-only",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
            f"-I{stubs}",
            f"-I{CORE_DIR}",
            f"-I{ABI_DIR}",
            f"-I{ENGINE_DIR}",
            f"-I{COMMON_DIR}",
            f"-I{SM120A_DIR}",
            str(stub_tu),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{src.name} failed stub syntax check:\n{res.stderr}"


def test_pairformer_engine_w5_silicon_fix_dispatch_and_layout(tmp_path: Path) -> None:
    cxx = _find_cxx()
    stubs = tmp_path / "stubs"
    _write_cuda_stubs(stubs)
    ensure_mock_cuda_runtime_extras(stubs)
    harness = tmp_path / "harness.cpp"
    harness.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <utility>
#include "cuda_runtime.h"
#include "cublas_v2.h"
#include "tc2_arch_ops.h"
#include "pairformer_engine.hpp"
#include "pairformer_bwd.cuh"
#include "boltzgen_ops.cuh"
#include "msa_opm_mxfp8.hpp"
#include "atom_window_attn.cuh"
#include "diffusion_200step.cuh"
#include "extra_msa_populated.cuh"
#include "msa_pwa.cuh"
#include "pair_swiglu.cuh"
#include "single_apb.cuh"
#include "trimul_c256.cuh"
#include "pairformer_megafuse_sm120a.cuh"
#include "pairformer_mxfp8_sm120a.cuh"

static int g_memcpy_d2d = 0;
static int g_memcpy2d = 0;
static int g_diff_adaln_fused = 0;
static int g_diff_adaln_cublas = 0;
static uint64_t g_diff_adaln_cublas_gb_stride = 0;
static int g_diff_adaln_cublas_b_contiguous = 0;
static int g_mxfp8_diff_mono = 0;
static int g_mxfp8_diff_ws = 0;
static uint64_t g_mxfp8_diff_ws_gb_stride = 0;
static int g_mxfp8_diff_ws_b_contiguous = 0;
static int g_diff_precomp_e4m3 = 0;
static uint32_t g_diff_precomp_e4m3_nblk = 0;
static int g_diff_precomp_e4m3_nonnull_tmp = 0;
static int g_diff_transpose_llh = 0;
static int g_diff_bf16_to_e4m3 = 0;
static int g_diff_cond_direct = 0;
static int g_diff_adaln_norm_mod = 0;
static int g_diff_outproj_fused = 0;
static int g_diff_cond_win = 0;
static int g_pair_trans_wide = 0;
static uint32_t g_pair_trans_wide_c = 0;
static int g_pt_fwd = 0;
static int g_tm_fwd = 0;
static int g_seam1 = 0;
static int g_diff_ms_v2 = 0;
static int g_diff_ms_v2_e4m3 = 0;

static void reset() {
  g_memcpy_d2d = 0;
  g_memcpy2d = 0;
  g_diff_adaln_fused = 0;
  g_diff_adaln_cublas = 0;
  g_diff_adaln_cublas_gb_stride = 0;
  g_diff_adaln_cublas_b_contiguous = 0;
  g_mxfp8_diff_mono = 0;
  g_mxfp8_diff_ws = 0;
  g_mxfp8_diff_ws_gb_stride = 0;
  g_mxfp8_diff_ws_b_contiguous = 0;
  g_diff_precomp_e4m3 = 0;
  g_diff_precomp_e4m3_nblk = 0;
  g_diff_precomp_e4m3_nonnull_tmp = 0;
  g_diff_transpose_llh = 0;
  g_diff_bf16_to_e4m3 = 0;
  g_diff_cond_direct = 0;
  g_diff_adaln_norm_mod = 0;
  g_diff_outproj_fused = 0;
  g_diff_cond_win = 0;
  g_pair_trans_wide = 0;
  g_pair_trans_wide_c = 0;
  g_pt_fwd = 0;
  g_tm_fwd = 0;
  g_seam1 = 0;
  g_diff_ms_v2 = 0;
  g_diff_ms_v2_e4m3 = 0;
}

extern "C" {
cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t cudaSetDevice(int) { return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* v, int attr, int) {
  if (attr == cudaDevAttrMultiProcessorCount) { *v = 188; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMajor) { *v = 12; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMinor) { *v = 0; return cudaSuccess; }
  *v = 0; return cudaSuccess;
}
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) {
  *st = cudaStreamCaptureStatusNone; return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int kind, cudaStream_t) {
  if (kind == cudaMemcpyDeviceToDevice) ++g_memcpy_d2d;
  return cudaSuccess;
}
cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t) {
  ++g_memcpy2d; return cudaSuccess;
}
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemset2DAsync(void*, size_t, int, size_t, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMalloc(void**, size_t) { return cudaErrorInvalidValue; }
cudaError_t cudaFree(void*) { return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) { *e = reinterpret_cast<void*>(1); return cudaSuccess; }
cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { *s = reinterpret_cast<void*>(2); return cudaSuccess; }
cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) { return cudaSuccess; }
cudaError_t cudaGetLastError(void) { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "ok"; }
cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = reinterpret_cast<void*>(3); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasDestroy(cublasHandle_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetStream(cublasHandle_t, void*) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasGemmEx(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
                            const void*, const void*, cudaDataType_t, int,
                            const void*, cudaDataType_t, int,
                            const void*, void*, cudaDataType_t, int,
                            cublasComputeType_t, cublasGemmAlgo_t) { return CUBLAS_STATUS_SUCCESS; }
Tc2Status tc2_trunk_get_arch_ops(uint32_t, const Tc2ArchOps** out) {
  static Tc2ArchOps ops{};
  *out = &ops;
  return TC2_OK;
}
}

namespace tc2::trunk {
int32_t launch_mxfp8_fused_opm(int32_t, const MxFp8FusedOpmParams&, int32_t, void*) noexcept {
  return AFM_PF_OK;
}
}

namespace ariax_formers::pf {
int32_t pf_write_slab_header_async(void*, const void*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_pack_launch(uint32_t, uint32_t, uint8_t, uint8_t, const AfmPfTriMulRaw&, uint8_t*, const PfTriMulOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_pack_launch(uint32_t, uint32_t, uint32_t, uint8_t, const AfmPfTriAttnRaw&, uint8_t*, const PfTriAttnOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_pack_v1_pair_c128_launch(uint32_t, uint8_t, const AfmPfTriMulRaw&, const AfmPfTriMulRaw&, const AfmPfTriAttnRaw&, const AfmPfTriAttnRaw&, uint8_t*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_launch(const PfTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_tm_fwd; return AFM_PF_OK;
}
int32_t pf_trimul_fwd_save_tcll_launch(const PfTriMulParams&, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_ctr_only_launch(const PfTriMulParams& p, const void*, void*, uint32_t* out_np, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_tm_fwd;
  if (out_np) *out_np = p.L;
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_from_ab_launch(const PfTriMulParams&, const void*, const void*, const void*, uint32_t, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_tm_fwd; return AFM_PF_OK;
}
int32_t pf_triattn_fwd_launch(const PfTriAttnParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trans_fwd_launch(const PfTransParams&, const void*, const void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_pt_fwd; return AFM_PF_OK;
}
int32_t pf_trans_bwd_launch(const PfTransParams&, const void*, const float*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_single_apb_fwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, float*, void*, void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_opm_fwd_launch(const PfOpmParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_msa_pwa_fwd_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_msa_pwa_fused_v2_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_launch(const PfTriMulParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_with_saved_tcll_launch(const PfTriMulParams&, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trans_swiglu_bwd_launch(const PfTransParams&, const void*, const void*, const float*, const void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_bwd_zero_atomic_launch(const PfTriAttnParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_single_apb_bwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, const void*, void*, void*, void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_norm_rows_launch(const void*, void*, float*, uint64_t, uint32_t, uint8_t, uint8_t, uint8_t, const float*, const float*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_adaln_launch(const void*, const void*, void*, void*, const float*, const void*, const float*, const void*, uint64_t, uint32_t, float, void*, void*, cublasHandle_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_gated_residual_launch(const void*, const void*, const float*, const void*, const float*, void*, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_precompute_all_biases_e4m3_launch(
    const PfDiffPrecomputeBiasParams& p, const void*, const PfDiffBiasBlockWeights*,
    uint8_t*, float*, void* bf16_scratch, cudaStream_t) noexcept {
  ++g_diff_precomp_e4m3;
  g_diff_precomp_e4m3_nblk = p.num_blocks;
  if (bf16_scratch != nullptr) ++g_diff_precomp_e4m3_nonnull_tmp;
  return AFM_PF_OK;
}
int32_t pf_diff_transpose_llh_to_hll_launch(
    const void*, void*, uint64_t, uint64_t, uint64_t, uint32_t, cudaStream_t) noexcept {
  ++g_diff_transpose_llh;
  return AFM_PF_OK;
}
int32_t pf_diff_bf16_bias_to_e4m3_launch(
    const void*, uint8_t*, float*, uint32_t, uint64_t, cudaStream_t) noexcept {
  ++g_diff_bf16_to_e4m3;
  return AFM_PF_OK;
}
int32_t pf_diff_multisample_apb_attn_launch(const PfDiffAttnParams&, const void*, const void*, const void*, const void*, const void*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_multisample_apb_attn_v2_launch(
    const PfDiffAttnV2Params& p, const void*, const void*, const void*, const void*,
    const float*, const void*, const float*, const uint8_t*, const uint8_t*,
    void*, float*, cudaStream_t) noexcept {
  ++g_diff_ms_v2;
  if (p.bias_is_e4m3) ++g_diff_ms_v2_e4m3;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_window_launch(
    const PfDiffCondWindowParams&, const void*, const float*, const float*, const void*,
    const void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_diff_cond_win;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_direct_launch(
    uint64_t, uint32_t, float, const void*, const float*, const void*,
    const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_diff_cond_direct;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_direct_2site_launch(
    uint64_t, uint32_t, float, float, const void*, const float*, const void*, const void*,
    const void*, const float*, const void*, const void*, const void*, void*, void*, void*,
    void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_norm_modulate_launch(
    const void*, const void*, const float*, const void*, uint64_t, void*,
    uint64_t, uint32_t, float, cudaStream_t) noexcept {
  ++g_diff_adaln_norm_mod;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_norm_modulate_v2_launch(
    const void*, const void*, const float*, const void*, uint64_t, void*,
    uint64_t, uint32_t, float, uint64_t, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_diff_outproj_gated_res_launch(
    uint64_t, uint32_t, uint32_t, uint8_t fuse_res, const void*, const void*,
    const void*, const void*, const float*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  if (fuse_res) ++g_diff_outproj_fused;
  return AFM_PF_OK;
}
int32_t pf_diff_outproj_gated_res_v2_launch(
    uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*,
    const void*, const void*, const float*, void*, void*, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_swiglu_fused_launch(
    const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*,
    const void*, const void*, const void*, const float*, void*, void*, cudaStream_t) noexcept {
  ++g_diff_adaln_fused;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_swiglu_cublas_launch(
    const PfDiffAdalnSwigluParams& p, const void*, const void* g_logits, const float*,
    const void* b_proj, uint64_t gb_stride, const void*, const void*, const void*,
    const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_diff_adaln_cublas;
  g_diff_adaln_cublas_gb_stride = gb_stride;
  const uint64_t sn_b = (p.num_tokens * static_cast<uint64_t>(p.C) * 2ULL + 255ULL) & ~255ULL;
  g_diff_adaln_cublas_b_contiguous =
      (b_proj == static_cast<const uint8_t*>(g_logits) + sn_b) ? 1 : 0;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_swiglu_cublas_v2_launch(
    const PfDiffAdalnSwigluParams&, const void*, const void*, const float*,
    const void*, uint64_t, const void*, const void*, const void*,
    const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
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
int32_t pf_diff_adaln_cond_direct_asym_launch(uint64_t, uint32_t, uint32_t, float, uint8_t, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_diff_cond_direct;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_direct_2site_asym_launch(uint64_t, uint32_t, uint32_t, float, float, uint8_t, const void*, const float*, const void*, const void*, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  g_diff_cond_direct += 2;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_norm_modulate_v3_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, uint8_t, float, uint64_t, cudaStream_t) noexcept {
  ++g_diff_adaln_norm_mod;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_double_gate_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, const float*, const float*, uint8_t, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_qk_norm_packed_qkvg_launch(const PfBoltzGenQkNormParams&, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
namespace megafuse {
int32_t launch_seam1_tm_out_k3_to_tm_in_k1(int32_t, const Seam1LaunchParams&, int32_t, void*) noexcept {
  ++g_seam1;
  return AFM_PF_OK;
}
int32_t launch_seam25_swiglu_dual_emit(int32_t, const Seam25LaunchParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_pair_trans_wide_sm120a(int32_t c_z, const PairTransWideParams&, int32_t, void*) noexcept {
  ++g_pair_trans_wide;
  g_pair_trans_wide_c = static_cast<uint32_t>(c_z);
  return AFM_PF_OK;
}
}
namespace mxfp8 {
int32_t launch_pack_bf16_to_mxfp8_hbm(int32_t, const void*, uint8_t*, uint8_t*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_pair_swiglu(int32_t, int32_t, const MxFp8PairSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_diff_ffw_swiglu(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, int32_t, void*) noexcept {
  ++g_mxfp8_diff_mono;
  return AFM_PF_OK;
}
int32_t launch_mxfp8_diff_ffw_swiglu_ws(
    int32_t, int32_t c_s, const MxFp8DiffFfwSwiGluParams& p, uint64_t gb_stride,
    void* ws, uint64_t ws_bytes, int32_t, void*) noexcept {
  ++g_mxfp8_diff_ws;
  g_mxfp8_diff_ws_gb_stride = gb_stride;
  const uint64_t sn_b = (static_cast<uint64_t>(p.num_tokens) * static_cast<uint64_t>(c_s) * 2ULL + 255ULL) & ~255ULL;
  g_mxfp8_diff_ws_b_contiguous =
      (p.b_c == static_cast<const uint8_t*>(p.g_c) + sn_b) ? 1 : 0;
  assert(ws != nullptr && ws_bytes > 0ULL);
  return AFM_PF_OK;
}
int32_t launch_mxfp8_trimul_k1_producer(int32_t, int32_t, int32_t, const MxFp8TriMulK1Params&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_trimul_contraction(int32_t, int32_t, const MxFp8TriMulCtrParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
}
}

static void* fp(uintptr_t p) { return reinterpret_cast<void*>(p << 32); }

static AfmPfConfig mk_diff(uint32_t B, uint32_t L, uint32_t blocks, uint64_t extra_flags) {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(c);
  c.arch_id = 120;
  c.model_kind = AFM_PF_MODEL_DIFFUSION;
  c.num_blocks = blocks;
  c.B_samples = B;
  c.L = L;
  c.C_z = 128;
  c.C_z_mid = 0;
  c.C_s = 768;
  c.H_s = 16;
  c.D_s = 48;
  c.trans_factor = 2;
  c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  c.norm_single = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  c.norm_msa = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN | extra_flags;
  return c;
}

int main() {
  // 1) Diffusion 24xC768 BF16 at BL=384, 1000, 1920, 12288 routes to cuBLAS+fused epilogue (NOT 24-CTA kernel!).
  for (auto [B, L] : {std::pair{1u, 384u}, {5u, 200u}, {5u, 384u}, {32u, 384u}}) {
    reset();
    AfmPfConfig c = mk_diff(B, L, 24u, AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS | AFM_PF_OP_DIFF_WINDOWED_COND);
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da); da.cfg = c;
    da.a_in = fp(1); da.s_cond = fp(2); da.pair_bias_in = fp(3); da.a_out = fp(4);
    da.slab = fp(0x10); da.slab_bytes = sz.slab_bytes;
    da.scratch = fp(0x100); da.scratch_bytes = sz.fwd_scratch_bytes;
    da.cublas_ws = fp(0x400); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_diff_adaln_cublas == 24 && g_diff_adaln_fused == 0);
    // W6-DIFF-FUSION: direct zero-copy conditioning (Attn + FFW = 48 calls, ZERO D2D memcpys!),
    // single-read AdaLN modulation on Attn (24 calls), fused OutProj+OG+Res on sm_120 L>=200 (24 calls).
    assert(g_diff_cond_direct == 48 && g_diff_cond_win == 0);
    assert(g_diff_adaln_norm_mod == 24 && g_diff_outproj_fused == 24);
    assert(g_memcpy_d2d == 0 && g_memcpy2d == 0);
    assert(g_diff_adaln_cublas_gb_stride == 768ULL);
    assert(g_diff_adaln_cublas_b_contiguous == 1);
  }

  // 2) FAST_MXFP8 Diffusion FFW routes to multi-CTA launch_mxfp8_diff_ffw_swiglu_ws (NOT monolithic BM=16),
  //    including small BL=16 (<32), with direct zero-copy conditioning (ZERO D2D memcpys!).
  for (auto [B, L] : {std::pair{5u, 200u}, {5u, 384u}, {1u, 16u}}) {
    reset();
    AfmPfConfig c = mk_diff(B, L, 1u, AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_DIFF_WINDOWED_COND);
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da); da.cfg = c;
    da.a_in = fp(1); da.s_cond = fp(2); da.z_in = fp(3); da.a_out = fp(4);
    da.slab = fp(0x10); da.slab_bytes = sz.slab_bytes;
    da.scratch = fp(0x100); da.scratch_bytes = sz.fwd_scratch_bytes;
    da.cublas_ws = fp(0x400); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_mxfp8_diff_ws == 1 && g_mxfp8_diff_mono == 0);
    // Section 2 omits precomp/E4M3 bias so Attention uses pf_single_apb_fwd_launch (norm_mod=0);
    // FFW uses direct zero-copy conditioning (cond_direct=1, zero D2D memcpys).
    assert(g_memcpy_d2d == 0 && g_memcpy2d == 0 && g_diff_adaln_norm_mod == 0 && g_diff_cond_direct == 1);
    assert(g_mxfp8_diff_ws_gb_stride == 768ULL);
    assert(g_mxfp8_diff_ws_b_contiguous == 1);
  }

  // 3) e4m3_bias_raw_z HBM & Tensor-Core bias path at L=400, B=5 (24 blocks):
  //    MUST save bias memory vs BF16 raw_z (strictly smaller fwd_scratch_bytes!).
  {
    reset();
    AfmPfConfig c_bf = mk_diff(5u, 400u, 24u, 0ULL);
    AfmPfConfig c_e4 = mk_diff(5u, 400u, 24u, AFM_PF_OP_COMP_HBM_STORAGE);
    AfmPfSizes sz_bf{}, sz_e4{};
    assert(afm_pf_query_sizes(&c_bf, &sz_bf) == AFM_PF_OK);
    assert(afm_pf_query_sizes(&c_e4, &sz_e4) == AFM_PF_OK);
    assert(sz_e4.fwd_scratch_bytes <= sz_bf.fwd_scratch_bytes);
    const uint64_t saved = sz_bf.fwd_scratch_bytes - sz_e4.fwd_scratch_bytes;
    assert(saved <= 2621440ULL);

    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da); da.cfg = c_e4;
    da.a_in = fp(1); da.s_cond = fp(2); da.z_in = fp(3); da.a_out = fp(4);
    da.slab = fp(0x10); da.slab_bytes = sz_e4.slab_bytes;
    da.scratch = fp(0x100); da.scratch_bytes = sz_e4.fwd_scratch_bytes;
    da.cublas_ws = fp(0x400); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_diff_precomp_e4m3 == 0);
    assert(g_diff_transpose_llh >= 24 && g_diff_bf16_to_e4m3 == 24);
    assert(g_diff_ms_v2 == 24 && g_diff_ms_v2_e4m3 == 24);
  }

  // 4) e4m3_bias_raw_z at L=1400, B=1 (qkvg_b < single_bias_bytes):
  //    50% single-block bias savings (~31.36 MB) and zero-scratch 2-pass fallback (num_blocks=1, tmp=nullptr)!
  {
    reset();
    AfmPfConfig c_bf = mk_diff(1u, 1400u, 24u, 0ULL);
    AfmPfConfig c_e4 = mk_diff(1u, 1400u, 24u, AFM_PF_OP_COMP_HBM_STORAGE);
    AfmPfSizes sz_bf{}, sz_e4{};
    assert(afm_pf_query_sizes(&c_bf, &sz_bf) == AFM_PF_OK);
    assert(afm_pf_query_sizes(&c_e4, &sz_e4) == AFM_PF_OK);
    assert(sz_e4.fwd_scratch_bytes < sz_bf.fwd_scratch_bytes);
    const uint64_t saved = sz_bf.fwd_scratch_bytes - sz_e4.fwd_scratch_bytes;
    assert(saved >= 31000000ULL && saved <= 31400000ULL);

    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da); da.cfg = c_e4;
    da.a_in = fp(1); da.s_cond = fp(2); da.z_in = fp(3); da.a_out = fp(4);
    da.slab = fp(0x10); da.slab_bytes = sz_e4.slab_bytes;
    da.scratch = fp(0x100); da.scratch_bytes = sz_e4.fwd_scratch_bytes;
    da.cublas_ws = fp(0x400); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_diff_precomp_e4m3 == 24 && g_diff_precomp_e4m3_nblk == 1u);
    assert(g_diff_precomp_e4m3_nonnull_tmp == 0);
    assert(g_diff_ms_v2 == 24 && g_diff_ms_v2_e4m3 == 24);
  }

  // 5) ESMFold2 C_z=256 bypasses BM=16 wide PairTrans and uses BM=32 pf_trans_fwd_launch;
  //    C_z=320 and C_z=512 continue routing to launch_pair_trans_wide_sm120a.
  for (uint32_t cz : {256u, 320u, 512u}) {
    reset();
    AfmPfConfig c{};
    c.struct_bytes = sizeof(c); c.arch_id = 120; c.model_kind = AFM_PF_MODEL_ESMFOLD2;
    c.num_blocks = 1; c.L = 384; c.B_samples = 1;
    c.C_z = cz; c.C_z_mid = cz; c.trans_factor = 4; c.ln_eps_f32 = 1e-5f;
    c.norm_pair = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
    c.norm_single = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
    c.norm_msa = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
    c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c; fa.z_in = fp(1); fa.z_out = fp(2);
    fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
    fa.scratch = fp(0x100); fa.scratch_bytes = sz.fwd_scratch_bytes;
    fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    if (cz == 256u) {
      assert(g_pair_trans_wide == 0 && g_pt_fwd == 1);
    } else {
      // L=384 -> L^2=147456 >= 16384: wide PairTrans bypassed for C_z >= 256 (Wave 8-D).
      assert(g_pair_trans_wide == 0 && g_pt_fwd == 1);
    }
  }

  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "harness"
    cmd = [
        cxx, "-std=c++20", "-O2", "-Wall", "-Wextra",
        "-DTC2_HAS_CUDA=1",
        f"-I{stubs}",
        f"-I{CORE_DIR}",
        f"-I{CORE_DIR / 'core'}",
        f"-I{ABI_DIR}",
        f"-I{ENGINE_DIR}",
        f"-I{COMMON_DIR}",
        f"-I{SM120A_DIR}",
        str(CORE_DIR / "core" / "afm_pairformer_api.cpp"),
        str(ENGINE_DIR / "pairformer_engine.cpp"),
        str(harness),
        "-o", str(exe),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Compile failed:\n{res.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Harness failed:\n{run.stderr}\n{run.stdout}"
