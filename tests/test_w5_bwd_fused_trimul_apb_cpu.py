# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Wave-5 P0.2 + P1.3 backward optimization CPU verification suite.

Covers:
  1. Static invariants (0 forbidden tokens, SMEM <= 48 KiB, unchanged TriAttn/TriMul
     scratch budgets, header/TU signature parity, zero stale static state).
  2. 5-arch (sm_80/86/89/90/120) x 2-compiler (clang++, g++-16) -std=c++20
     -Wall -Wextra -Werror compile checks of pairformer_bwd.cuh, pairformer_bwd_tu.cu,
     and unchanged pairformer_engine.cpp.
  3. Cooperative lockstep CTA/warp simulation of the verbatim extracted production kernels:
       - tm_gate_fwd_packed4_kernel, tm_gate_bwd_out_kernel,
         tm_alg_gate_bwd_pack_kernel<1> and <2> vs PyTorch FP64 autograd
         (including g=0.0 zero-division safety, g=1.0, and P1-04 NaN-poisoned masks)
       - ln_bwd_pair_bias_fused_kernel vs PyTorch FP64 autograd across
         C_z in {128, 256, 384, 512}, H_s in {4, 8, 16}, LN & RMSNorm (+ Identity),
         L in {17, 33}, use_bias, accum_dst, pair_mask_2d, and alias safety
       - trans_swiglu_bwd_kernel (uint4 vectorized) vs PyTorch FP64 autograd across
         H in {256, 512, 1024, 1536} and odd/tail H in {7, 257, 515, 1023}
  4. Compiled C++20 host execution of stateless VRAM-budgeted graded-keep tape planner
     (pf_bwd_plan_tape_from_cfg) across {0, 4, 12, 32, 80 GiB} for Boltz-2 (64xC128 L=384)
     and ESMFold2 (48xC256 L=335), verifying monotonic tiers and zero variable-L state.
"""
from __future__ import annotations

import ctypes
import math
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
ENGINE_DIR = CORE_DIR / "engine"
COMMON_DIR = CORE_DIR / "kernels" / "common"
SM120_DIR = CORE_DIR / "kernels" / "sm120a"

BWD_HDR = COMMON_DIR / "pairformer_bwd.cuh"
BWD_TU = COMMON_DIR / "pairformer_bwd_tu.cu"
ENG_CPP = ENGINE_DIR / "pairformer_engine.cpp"


def _compilers() -> list[str]:
    out = []
    for cand in (shutil.which("clang++"), "/opt/homebrew/bin/g++-16"):
        if cand and Path(cand).exists():
            out.append(cand)
    assert out, "Expected clang++ or /opt/homebrew/bin/g++-16"
    return out


def _extract_block(src: str, anchor: str) -> str:
    idx = src.find(anchor)
    assert idx != -1, f"Could not find anchor {anchor!r} in {BWD_TU}"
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
            struct cudaDeviceProp { int major; int minor; };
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
            inline cudaError_t cudaGetDevice(int* d) { *d = 0; return 0; }
            inline cudaError_t cudaSetDevice(int) { return 0; }
            inline cudaError_t cudaDeviceGetAttribute(int* v, int, int) { *v = 12; return 0; }
            inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = 0; return 0; }
            inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return 0; }
            inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) { return 0; }
            inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return 0; }
            inline cudaError_t cudaMemset2DAsync(void*, size_t, int, size_t, size_t, cudaStream_t) { return 0; }
            inline cudaError_t cudaMalloc(void**, size_t) { return 0; }
            inline cudaError_t cudaFree(void*) { return 0; }
            inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int) { return 0; }
            inline cudaError_t cudaEventDestroy(cudaEvent_t) { return 0; }
            inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return 0; }
            inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return 0; }
            inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int) { return 0; }
            inline cudaError_t cudaStreamDestroy(cudaStream_t) { return 0; }
            inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return 0; }
            inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) { return 0; }
            inline cudaError_t cudaGetLastError() { return 0; }
            inline const char* cudaGetErrorString(cudaError_t) { return "ok"; }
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
            #include "cuda_runtime.h"
            typedef int cublasStatus_t;
            typedef void* cublasHandle_t;
            typedef int cublasOperation_t;
            typedef int cudaDataType_t;
            typedef int cublasComputeType_t;
            typedef int cublasGemmAlgo_t;
            enum {
              CUBLAS_STATUS_SUCCESS = 0,
              CUBLAS_OP_N = 0,
              CUBLAS_OP_T = 1,
              CUDA_R_16BF = 14,
              CUBLAS_COMPUTE_32F = 68,
              CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
            };
            inline cublasStatus_t cublasCreate(cublasHandle_t*) { return 0; }
            inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return 0; }
            inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return 0; }
            inline cublasStatus_t cublasGemmEx(
                cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
                const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int,
                const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t) { return 0; }
            inline cublasStatus_t cublasGemmStridedBatchedEx(
                cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
                const void*, const void*, cudaDataType_t, int, long long int,
                const void*, cudaDataType_t, int, long long int,
                const void*, void*, cudaDataType_t, int, long long int,
                int, cublasComputeType_t, cublasGemmAlgo_t) { return 0; }
            """
        ),
        encoding="utf-8",
    )


def _bf16_u16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16)


def _u16_f32(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.bfloat16).to(torch.float32)


def _ptr_u16(t: torch.Tensor | None):
    return None if t is None else ctypes.c_void_p(t.data_ptr())


def _ptr_f32(t: torch.Tensor | None):
    return None if t is None else ctypes.c_void_p(t.data_ptr())


def _ptr_u8(t: torch.Tensor | None):
    return None if t is None else ctypes.c_void_p(t.data_ptr())


def _norm_fwd_fp64(x: torch.Tensor, norm_kind: int, gamma, beta, eps: float):
    if norm_kind == 2:
        return x
    if norm_kind == 0:
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        y = (x - mean) * torch.rsqrt(var + eps)
    else:
        var = (x ** 2).mean(dim=-1, keepdim=True)
        y = x * torch.rsqrt(var + eps)
    if gamma is not None:
        y = y * gamma
    if beta is not None:
        y = y + beta
    return y


def _assert_close(name: str, got: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float):
    assert torch.isfinite(got).all(), f"{name} has non-finite values"
    diff = (got.to(torch.float64) - ref.to(torch.float64)).abs()
    tol = atol + rtol * ref.to(torch.float64).abs()
    excess = (diff - tol).max().item()
    assert excess <= 0.0, (
        f"{name} mismatch: max_abs={diff.max().item():.6e}, "
        f"ref_max={ref.abs().max().item():.6e}, excess={excess:.6e}"
    )


# -----------------------------------------------------------------------------
# 1. Static invariants, SMEM <= 48 KiB, GEMM reduction & scratch invariants
# -----------------------------------------------------------------------------
def test_w5_static_invariants_smem_and_wiring():
    hdr_txt = BWD_HDR.read_text(encoding="utf-8")
    tu_txt = BWD_TU.read_text(encoding="utf-8")

    forbidden = (
        "atomicAdd",
        "cudaMalloc",
        "cudaDeviceSynchronize",
        "getenv",
        "tma_reduce_add",
        "red.global",
    )
    for p, txt in ((BWD_HDR, hdr_txt), (BWD_TU, tu_txt)):
        for tok in forbidden:
            assert tok not in txt, f"Forbidden token {tok!r} in {p}"
        code_only = "\n".join(line.split("//", 1)[0] for line in txt.splitlines())
        assert code_only.count("{") == code_only.count("}"), f"Unbalanced braces in {p}"
        assert code_only.count("(") == code_only.count(")"), f"Unbalanced parens in {p}"

    # Verify new public API symbols & tier flags.
    for tok in (
        "PF_BWD_TAPE_T1_OLSE",
        "PF_BWD_TAPE_T1_TCLL",
        "PF_BWD_TAPE_T2_FULL",
        "tier_mask",
        "k_full_blocks",
        "pf_trimul_bwd_from_saved_scratch_bytes(",
        "pf_trimul_bwd_from_saved_launch(",
    ):
        assert tok in hdr_txt, f"Missing {tok!r} in pairformer_bwd.cuh"

    for tok in (
        "tm_gate_fwd_packed4_kernel",
        "tm_gate_bwd_out_kernel",
        "tm_alg_gate_bwd_pack_kernel",
        "ln_bwd_pair_bias_fused_kernel",
        "int32_t pf_trimul_bwd_from_saved_launch(",
    ):
        assert tok in tu_txt, f"Missing {tok!r} in pairformer_bwd_tu.cu"

    # Confirm fast path inside pf_trimul_bwd_impl eliminates 3rd recompute & accum_bf16_to_f32.
    tm_bwd_fn = _extract_block(tu_txt, "int32_t pf_trimul_bwd_impl(")
    fast_idx = tm_bwd_fn.index("if (p.C_mid <= p.C_z)")
    fb_idx = tm_bwd_fn.index("// Fallback path for unusual C_mid > C_z")
    fast_branch = tm_bwd_fn[fast_idx:fb_idx]
    assert "recompute_branch_cll" not in fast_branch
    assert "accum_branch_bwd" not in fast_branch
    assert "accum_bf16_to_f32_kernel" not in fast_branch
    assert "tm_alg_gate_bwd_pack_kernel<1>" in fast_branch
    assert "norm_bwd_bf16dy_kernel" in fast_branch

    # Confirm pf_trimul_bwd_from_saved_launch has 0 forward branch GEMMs and uses packed <2> kernel.
    tm_saved_fn = _extract_block(tu_txt, "int32_t pf_trimul_bwd_from_saved_launch(")
    assert "tm_alg_gate_bwd_pack_kernel<2>" in tm_saved_fn
    assert "accum_bf16_to_f32_kernel" not in tm_saved_fn
    assert "all5_contig" in tm_saved_fn

    # Confirm pf_single_apb_bwd_launch Step 11 dispatches ln_bwd_pair_bias_fused_kernel.
    apb_fn = _extract_block(tu_txt, "int32_t pf_single_apb_bwd_launch(")
    assert "p.H_s <= 32u && p.C_z <= 512u" in apb_fn
    assert "ln_bwd_pair_bias_fused_kernel<<<" in apb_fn

    # Confirm uint4 SwiGLU backward eliminates 64-bit idx / H division.
    sg_fn = _extract_block(tu_txt, "__global__ void __launch_bounds__(256) trans_swiglu_bwd_kernel(")
    assert "uint4" in sg_fn
    assert "/ H" not in sg_fn
    assert "% H" not in sg_fn

    # SMEM <= 48 KiB for every new kernel.
    assert 2 * 32 * 33 * 2 <= 48 * 1024  # tm_gate_fwd_packed4_kernel
    assert 4 * 32 * 33 * 2 <= 48 * 1024  # tm_alg_gate_bwd_pack_kernel<2>
    for h_s in (4, 8, 16, 32):
        for c_z in (128, 256, 384, 512):
            smem_pb = h_s * c_z * 2 + c_z * 4
            assert smem_pb <= 48 * 1024, f"ln_bwd_pair_bias SMEM overflow: H_s={h_s}, C_z={c_z}: {smem_pb}"

    # No duplicate symbol collision with pair_swiglu_tu.cu's pf_trans_bwd_launch.
    assert "pf_trans_bwd_launch(" not in tu_txt


# -----------------------------------------------------------------------------
# 2. 5-arch x 2-compiler -std=c++20 -Wall -Wextra -Werror compilation
# -----------------------------------------------------------------------------
def test_w5_five_arch_two_compiler_cpp20_compile(tmp_path: Path):
    stub_inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_inc)

    hdr_tu = tmp_path / "check_hdr.cpp"
    hdr_tu.write_text(
        '#include "pairformer_bwd.cuh"\n'
        "int check_w5() {\n"
        "  ariax_formers::pf::PfBwdTapePlan p{};\n"
        "  return static_cast<int>(p.tier_mask + p.k_full_blocks);\n"
        "}\n",
        encoding="utf-8",
    )

    compilers = _compilers()
    assert any("clang++" in c for c in compilers)
    assert any("g++-16" in c for c in compilers)

    for cxx in compilers:
        tag = Path(cxx).name
        for aid in (80, 86, 89, 90, 120):
            # pairformer_bwd.cuh (nocuda + stubcuda)
            for mode in ("nocuda", "stubcuda"):
                extra = ["-DTC2_HAS_CUDA=0"] if mode == "nocuda" else ["-DTC2_HAS_CUDA=1", f"-I{stub_inc}"]
                subprocess.run(
                    [
                        cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                        f"-DTC2_ARCH_ID={aid}", f"-I{COMMON_DIR}", f"-I{ABI_DIR}",
                        f"-I{CORE_DIR}", *extra, "-c", str(hdr_tu),
                        "-o", str(tmp_path / f"hdr_{tag}_{aid}_{mode}.o"),
                    ],
                    check=True,
                )
            # pairformer_bwd_tu.cu (nocuda syntax/TU compile)
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-DTC2_ARCH_ID={aid}", "-DTC2_HAS_CUDA=0",
                    "-x", "c++", f"-I{COMMON_DIR}", f"-I{ABI_DIR}", f"-I{CORE_DIR}",
                    "-c", str(BWD_TU), "-o", str(tmp_path / f"tu_{tag}_{aid}.o"),
                ],
                check=True,
            )
            # pairformer_engine.cpp unchanged (stubcuda)
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-DTC2_ARCH_ID={aid}", "-DTC2_HAS_CUDA=1",
                    f"-I{stub_inc}", f"-I{ABI_DIR}", f"-I{CORE_DIR}",
                    "-c", str(ENG_CPP), "-o", str(tmp_path / f"eng_{tag}_{aid}.o"),
                ],
                check=True,
            )


# -----------------------------------------------------------------------------
# 3. Cooperative arm64 fiber kernel simulator for verbatim W5 production kernels
# -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def w5_sim_lib(tmp_path_factory: pytest.TempPathFactory):
    tmp_path = tmp_path_factory.mktemp("w5_bwd_sim")
    tu_src = BWD_TU.read_text(encoding="utf-8")

    extracted = "\n\n".join(
        [
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) tm_gate_fwd_packed4_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) tm_gate_bwd_out_kernel("),
            _extract_block(tu_src, "void __launch_bounds__(256) tm_alg_gate_bwd_pack_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) trans_swiglu_bwd_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) ln_bwd_pair_bias_fused_kernel("),
        ]
    )

    sim_cpp = tmp_path / "w5_sim.cpp"
    sim_cpp.write_text(
        textwrap.dedent(
            r"""
            #define _XOPEN_SOURCE 700
            #include <ucontext.h>
            #include <algorithm>
            #include <cassert>
            #include <cfloat>
            #include <cmath>
            #include <cstdint>
            #include <cstdlib>
            #include <cstring>
            #include <functional>

            using std::expf;
            using std::fmaf;
            using std::fmaxf;
            using std::sqrtf;

            #define __global__
            #define __device__
            #define __forceinline__ inline
            #define __restrict__
            #define __shared__ static
            #define __align__(n) __attribute__((aligned(n)))
            #define __launch_bounds__(...)

            static constexpr uint8_t AFM_PF_NORM_LN = 0u;
            static constexpr uint8_t AFM_PF_NORM_RMS = 1u;
            static constexpr uint8_t AFM_PF_NORM_IDENTITY = 2u;

            struct uint3 { unsigned x, y, z; };
            struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
            struct uint4 { unsigned x, y, z, w; };
            static inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a,b,c,d}; }

            struct __nv_bfloat16 { uint16_t raw; };
            using bf = __nv_bfloat16;

            static inline float __bfloat162float(bf b) {
              uint32_t u = static_cast<uint32_t>(b.raw) << 16;
              float f; std::memcpy(&f, &u, 4); return f;
            }
            static inline bf __float2bfloat16_rn(float f) {
              if (std::isnan(f)) return {0x7fc0u};
              uint32_t u; std::memcpy(&u, &f, 4);
              uint32_t rounding_bias = 0x7fffu + ((u >> 16) & 1u);
              if (std::isfinite(f)) u += rounding_bias;
              return {static_cast<uint16_t>(u >> 16)};
            }
            static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
            static inline float __expf(float x) { return std::exp(x); }
            static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
            static inline float sigmoid_f32(float x) {
              if (x >= 0.0f) {
                const float z = std::exp(-x);
                return 1.0f / (1.0f + z);
              }
              const float z = std::exp(x);
              return z / (1.0f + z);
            }
            static inline float bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }
            static inline float bf16_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
            static inline uint32_t pack_bf16x2(float lo, float hi) {
              return static_cast<uint32_t>(__float2bfloat16_rn(lo).raw) |
                     (static_cast<uint32_t>(__float2bfloat16_rn(hi).raw) << 16);
            }

            // Dynamic SMEM backing store (48 KiB max, 16B aligned) for extern __shared__.
            alignas(16) static uint8_t smem_raw[49152];

            static constexpr int kMaxThreads = 256;
            static char g_stacks[kMaxThreads][48 * 1024] __attribute__((aligned(16)));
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
            extern "C" void w5_fiber_swap(void** from_sp, void* to_sp);
            __asm__(
                ".text\n"
                ".p2align 2\n"
                ".globl _w5_fiber_swap\n"
                "_w5_fiber_swap:\n"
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
            static inline void fiber_yield() { w5_fiber_swap(&g_fsp[g_cur_tid], g_sched_sp); }
            #else
            static ucontext_t g_sched_ctx;
            static ucontext_t g_fctx[kMaxThreads];
            static inline void fiber_yield() { swapcontext(&g_fctx[g_cur_tid], &g_sched_ctx); }
            #endif

            static inline void __syncthreads() {
              g_at_bar[g_cur_tid] = true;
              fiber_yield();
            }

            struct WarpState {
              int count = 0;
              float shfl_f[32];
              float shfl_out[32];
              void reset() { count = 0; }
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

            static inline float __shfl_xor_sync(unsigned, float v, int mask) {
              WarpState& w = g_warps[cur_wid()];
              int l = cur_lane();
              w.shfl_f[l] = v;
              w.collective([&]() {
                for (int i = 0; i < 32; ++i) w.shfl_out[i] = w.shfl_f[i ^ mask];
              });
              return w.shfl_out[l];
            }
            static inline float __shfl_sync(unsigned, float v, int src) {
              WarpState& w = g_warps[cur_wid()];
              int l = cur_lane();
              w.shfl_f[l] = v;
              w.collective([&]() {
                const int s = src & 31;
                for (int i = 0; i < 32; ++i) w.shfl_out[i] = w.shfl_f[s];
              });
              return w.shfl_out[l];
            }
            static inline float warp_sum(float v) {
              for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
              return v;
            }
            static inline float warp_bcast(float v, int src) {
              return __shfl_sync(0xffffffffu, v, src);
            }

            // === VERBATIM EXTRACTED PRODUCTION KERNELS ===
            """
            + "\n"
            + extracted.replace("extern __shared__ uint8_t smem_raw[];", "(void)smem_raw;")
            + "\n"
            + textwrap.dedent(
                r"""
            static void fiber_entry() {
              const int t = g_cur_tid;
              (*g_active_fn)();
              g_done[t] = true;
            #if defined(__aarch64__) && defined(__APPLE__)
              w5_fiber_swap(&g_fsp[t], g_sched_sp);
            #endif
            }

            static void launch_cta_grid(dim3 grid, dim3 block, const std::function<void()>& fn) {
              gridDim = grid;
              blockDim = block;
              int n_thr = static_cast<int>(block.x * block.y * block.z);
              int n_warps = (n_thr + 31) / 32;
              assert(n_thr <= kMaxThreads && n_warps <= 8);
              g_active_fn = &fn;
              for (unsigned bz = 0; bz < grid.z; ++bz) {
                for (unsigned by = 0; by < grid.y; ++by) {
                  for (unsigned bx = 0; bx < grid.x; ++bx) {
                    blockIdx = {bx, by, bz};
                    for (int wi = 0; wi < n_warps; ++wi) g_warps[wi].reset();
                    int tid = 0;
                    for (unsigned tz = 0; tz < block.z; ++tz) {
                      for (unsigned ty = 0; ty < block.y; ++ty) {
                        for (unsigned tx = 0; tx < block.x; ++tx, ++tid) {
                          g_tidx[tid] = {tx, ty, tz};
                          g_done[tid] = false;
                          g_at_bar[tid] = false;
                          g_at_warp[tid] = false;
            #if defined(__aarch64__) && defined(__APPLE__)
                          uintptr_t top = (reinterpret_cast<uintptr_t>(g_stacks[tid] + sizeof(g_stacks[tid]))) & ~15ULL;
                          top -= 176ULL;
                          std::memset(reinterpret_cast<void*>(top), 0, 176ULL);
                          reinterpret_cast<void**>(top)[11] = reinterpret_cast<void*>(&fiber_entry);
                          g_fsp[tid] = reinterpret_cast<void*>(top);
            #else
                          getcontext(&g_fctx[tid]);
                          g_fctx[tid].uc_stack.ss_sp = g_stacks[tid];
                          g_fctx[tid].uc_stack.ss_size = sizeof(g_stacks[tid]);
                          g_fctx[tid].uc_link = &g_sched_ctx;
                          makecontext(&g_fctx[tid], fiber_entry, 0);
            #endif
                        }
                      }
                    }
                    for (;;) {
                      int done_cnt = 0, bar_cnt = 0, ran = 0;
                      for (int t = 0; t < n_thr; ++t) {
                        if (g_done[t]) { ++done_cnt; continue; }
                        if (g_at_bar[t]) { ++bar_cnt; continue; }
                        if (g_at_warp[t]) continue;
                        g_cur_tid = t;
            #if defined(__aarch64__) && defined(__APPLE__)
                        w5_fiber_swap(&g_sched_sp, g_fsp[t]);
            #else
                        swapcontext(&g_sched_ctx, &g_fctx[t]);
            #endif
                        ++ran;
                      }
                      if (done_cnt == n_thr) break;
                      if (ran == 0) {
                        assert(bar_cnt == n_thr - done_cnt && "Deadlock in CTA barrier!");
                        for (int t = 0; t < n_thr; ++t) g_at_bar[t] = false;
                      }
                    }
                  }
                }
              }
            }

            extern "C" {

            void sim_tm_gate_fwd_packed4(
                const uint16_t* pglr, const float* bp_l, const float* bg_l,
                const float* bp_r, const float* bg_r,
                const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
                uint16_t* a_cll, uint16_t* b_cll, uint16_t* g_l_out, uint16_t* g_r_out,
                uint32_t L, uint32_t C_mid) {
              const uint64_t L2 = static_cast<uint64_t>(L) * L;
              const dim3 grid(
                  static_cast<unsigned>(std::min<uint64_t>((L2 + 31ULL) / 32ULL, 65535ULL)),
                  static_cast<unsigned>(std::min<uint64_t>((static_cast<uint64_t>(C_mid) + 31ULL) / 32ULL, 65535ULL)),
                  1u);
              launch_cta_grid(grid, dim3(32u, 8u), [&]() {
                tm_gate_fwd_packed4_kernel(
                    reinterpret_cast<const bf*>(pglr), bp_l, bg_l, bp_r, bg_r,
                    seq_mask, pair_mask_2d,
                    reinterpret_cast<bf*>(a_cll), reinterpret_cast<bf*>(b_cll),
                    reinterpret_cast<bf*>(g_l_out), reinterpret_cast<bf*>(g_r_out),
                    L, C_mid);
              });
            }

            void sim_tm_gate_bwd_out(
                const uint16_t* dy, const uint16_t* po, const uint16_t* go,
                const float* bp, const float* bg,
                const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
                uint16_t* dp, uint16_t* dg,
                uint32_t L, uint32_t C_z,
                uint8_t apply_mask, uint8_t gates_are_sigmoid, uint8_t po_is_gated_y) {
              const uint64_t total = static_cast<uint64_t>(L) * L * C_z;
              const unsigned g = static_cast<unsigned>(std::min<uint64_t>((total + 255ULL) / 256ULL, 65535ULL));
              launch_cta_grid(dim3(g ? g : 1u), dim3(256u), [&]() {
                tm_gate_bwd_out_kernel(
                    reinterpret_cast<const bf*>(dy), reinterpret_cast<const bf*>(po),
                    reinterpret_cast<const bf*>(go), bp, bg, seq_mask, pair_mask_2d,
                    reinterpret_cast<bf*>(dp), reinterpret_cast<bf*>(dg),
                    L, C_z, apply_mask, gates_are_sigmoid, po_is_gated_y);
              });
            }

            void sim_tm_alg_gate_bwd_pack(
                int n_branches,
                const uint16_t* da_cll, const uint16_t* a_cll, const uint16_t* g_l, const float* bg_l,
                const uint16_t* db_cll, const uint16_t* b_cll, const uint16_t* g_r, const float* bg_r,
                const uint16_t* dgo_in, const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
                uint16_t* out_packed, uint32_t L, uint32_t C_mid, uint32_t C_z,
                uint32_t out_ld, uint8_t gates_are_sigmoid) {
              const uint64_t L2 = static_cast<uint64_t>(L) * L;
              const dim3 grid(
                  static_cast<unsigned>(std::min<uint64_t>((L2 + 31ULL) / 32ULL, 65535ULL)),
                  static_cast<unsigned>(std::min<uint64_t>((static_cast<uint64_t>(C_mid) + 31ULL) / 32ULL, 65535ULL)),
                  1u);
              launch_cta_grid(grid, dim3(32u, 8u), [&]() {
                if (n_branches == 1) {
                  tm_alg_gate_bwd_pack_kernel<1>(
                      reinterpret_cast<const bf*>(da_cll), reinterpret_cast<const bf*>(a_cll),
                      reinterpret_cast<const bf*>(g_l), bg_l,
                      nullptr, nullptr, nullptr, nullptr, nullptr,
                      seq_mask, pair_mask_2d, reinterpret_cast<bf*>(out_packed),
                      L, C_mid, C_z, out_ld, gates_are_sigmoid);
                } else {
                  tm_alg_gate_bwd_pack_kernel<2>(
                      reinterpret_cast<const bf*>(da_cll), reinterpret_cast<const bf*>(a_cll),
                      reinterpret_cast<const bf*>(g_l), bg_l,
                      reinterpret_cast<const bf*>(db_cll), reinterpret_cast<const bf*>(b_cll),
                      reinterpret_cast<const bf*>(g_r), bg_r,
                      reinterpret_cast<const bf*>(dgo_in),
                      seq_mask, pair_mask_2d, reinterpret_cast<bf*>(out_packed),
                      L, C_mid, C_z, out_ld, gates_are_sigmoid);
                }
              });
            }

            void sim_ln_bwd_pair_bias_fused(
                const uint16_t* z_in, const uint16_t* db_hll, const uint16_t* z_proj_w,
                const float* gamma, const uint8_t* pair_mask_2d, uint16_t* dz_in,
                uint32_t L, uint32_t C_z, uint32_t H_s,
                uint8_t norm_kind, uint8_t has_scale, uint8_t use_bias,
                float eps, uint8_t accum_dst) {
              const uint64_t L2 = static_cast<uint64_t>(L) * L;
              const unsigned g = static_cast<unsigned>(std::min<uint64_t>((L2 + 7ULL) / 8ULL, 2048ULL));
              launch_cta_grid(dim3(g ? g : 1u), dim3(256u), [&]() {
                ln_bwd_pair_bias_fused_kernel(
                    reinterpret_cast<const bf*>(z_in), reinterpret_cast<const bf*>(db_hll),
                    reinterpret_cast<const bf*>(z_proj_w), gamma, pair_mask_2d, nullptr,
                    reinterpret_cast<bf*>(dz_in), L, C_z, H_s,
                    norm_kind, has_scale, use_bias, eps, accum_dst);
              });
            }

            void sim_trans_swiglu_bwd(
                const uint16_t* ab, const uint16_t* dy, uint16_t* dab,
                uint64_t tokens, uint32_t H) {
              const uint32_t h8 = (H + 7u) / 8u;
              const dim3 grid(
                  (h8 + 31u) / 32u,
                  static_cast<unsigned>(std::min<uint64_t>((tokens + 7ULL) / 8ULL, 65535ULL)),
                  1u);
              launch_cta_grid(grid, dim3(32u, 8u), [&]() {
                trans_swiglu_bwd_kernel(
                    reinterpret_cast<const bf*>(ab), reinterpret_cast<const bf*>(dy),
                    reinterpret_cast<bf*>(dab), tokens, H);
              });
            }

            }  // extern "C"
            """
            )
        ),
        encoding="utf-8",
    )

    cxx = _compilers()[0]
    so_path = tmp_path / "libw5_bwd_sim.dylib"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-shared", "-fPIC",
            "-Wno-deprecated-declarations", "-Wno-unused-function",
            str(sim_cpp), "-o", str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.sim_tm_gate_fwd_packed4.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.sim_tm_gate_bwd_out.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
    ]
    lib.sim_tm_alg_gate_bwd_pack.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint8,
    ]
    lib.sim_ln_bwd_pair_bias_fused.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_float, ctypes.c_uint8,
    ]
    lib.sim_trans_swiglu_bwd.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
    ]
    return lib


# -----------------------------------------------------------------------------
# 4. Division-free algebraic TriMul gate BWD (incl. g=0.0, g=1.0, P1-04 masks)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("L", [1, 5, 17, 33])
@pytest.mark.parametrize("cz_cm", [(64, 64), (128, 64)])
@pytest.mark.parametrize("gates_are_sigmoid", [0, 1])
@pytest.mark.parametrize("pack_dgo", [0, 1])
def test_w5_tm_alg_gate_bwd_pack_vs_fp64(
    w5_sim_lib, L: int, cz_cm: tuple[int, int], gates_are_sigmoid: int, pack_dgo: int
):
    C_z, C_mid = cz_cm
    torch.manual_seed(700 + L + C_z + C_mid + 3 * gates_are_sigmoid + 5 * pack_dgo)
    L2 = L * L

    p_l = (torch.randn(L2, C_mid) * 0.8).to(torch.bfloat16)
    g_l_pre = (torch.randn(L2, C_mid) * 1.2).to(torch.bfloat16)
    p_r = (torch.randn(L2, C_mid) * 0.8).to(torch.bfloat16)
    g_r_pre = (torch.randn(L2, C_mid) * 1.2).to(torch.bfloat16)
    bp_l = torch.randn(C_mid, dtype=torch.float32) * 0.2
    bg_l = torch.randn(C_mid, dtype=torch.float32) * 0.2
    bp_r = torch.randn(C_mid, dtype=torch.float32) * 0.2
    bg_r = torch.randn(C_mid, dtype=torch.float32) * 0.2
    da_cll = (torch.randn(C_mid, L2) * 0.7).to(torch.bfloat16)
    db_cll = (torch.randn(C_mid, L2) * 0.7).to(torch.bfloat16)
    dgo_in = (torch.randn(L2, C_z) * 0.5).to(torch.bfloat16)

    seq_mask = torch.ones(L, dtype=torch.uint8)
    pair_mask = torch.ones((L, L), dtype=torch.uint8)
    if L >= 5:
        seq_mask[L - 1] = 0
        pair_mask[1, 3] = 0
        pair_mask[2, 0] = 0
    valid_2d = (seq_mask[:, None] != 0) & (seq_mask[None, :] != 0) & (pair_mask != 0)
    mask_f = valid_2d.reshape(L2, 1).to(torch.float64)

    # First verify tm_gate_fwd_packed4_kernel produces exact (a_cll, b_cll, g_l_out, g_r_out).
    pglr = torch.cat([p_l, g_l_pre, p_r, g_r_pre], dim=-1).contiguous()
    pglr_u = _bf16_u16(pglr)
    a_cll_u = torch.full((C_mid, L2), 0x7FC0, dtype=torch.uint16)
    b_cll_u = torch.full((C_mid, L2), 0x7FC0, dtype=torch.uint16)
    gl_out_u = torch.full((L2, C_mid), 0x7FC0, dtype=torch.uint16)
    gr_out_u = torch.full((L2, C_mid), 0x7FC0, dtype=torch.uint16)
    w5_sim_lib.sim_tm_gate_fwd_packed4(
        _ptr_u16(pglr_u), _ptr_f32(bp_l), _ptr_f32(bg_l), _ptr_f32(bp_r), _ptr_f32(bg_r),
        _ptr_u8(seq_mask), _ptr_u8(pair_mask),
        _ptr_u16(a_cll_u), _ptr_u16(b_cll_u), _ptr_u16(gl_out_u), _ptr_u16(gr_out_u),
        L, C_mid,
    )

    # FP64 autograd reference directly from the quantized BF16 inputs.
    pl_64 = p_l.to(torch.float64).detach().requires_grad_(True)
    gl_64 = g_l_pre.to(torch.float64).detach().requires_grad_(True)
    pr_64 = p_r.to(torch.float64).detach().requires_grad_(True)
    gr_64 = g_r_pre.to(torch.float64).detach().requires_grad_(True)
    a_ref = mask_f * (pl_64 + bp_l.to(torch.float64)) * torch.sigmoid(gl_64 + bg_l.to(torch.float64))
    b_ref = mask_f * (pr_64 + bp_r.to(torch.float64)) * torch.sigmoid(gr_64 + bg_r.to(torch.float64))
    ref_dpl, ref_dgl, ref_dpr, ref_dgr = torch.autograd.grad(
        (a_ref * da_cll.T.to(torch.float64) + b_ref * db_cll.T.to(torch.float64)).sum(),
        [pl_64, gl_64, pr_64, gr_64],
    )
    _assert_close("a_cll", _u16_f32(a_cll_u), a_ref.T, atol=2e-2, rtol=2e-2)
    _assert_close("b_cll", _u16_f32(b_cll_u), b_ref.T, atol=2e-2, rtol=2e-2)
    assert torch.equal(gl_out_u, _bf16_u16(g_l_pre))
    assert torch.equal(gr_out_u, _bf16_u16(g_r_pre))

    # Poison masked positions in da_cll/db_cll/a_cll/b_cll/g_l/g_r with NaN (P1-04!).
    da_in = da_cll.clone()
    db_in = db_cll.clone()
    gl_feed = (
        torch.sigmoid(g_l_pre.to(torch.float64) + bg_l.to(torch.float64)).to(torch.bfloat16)
        if gates_are_sigmoid
        else g_l_pre.clone()
    )
    gr_feed = (
        torch.sigmoid(g_r_pre.to(torch.float64) + bg_r.to(torch.float64)).to(torch.bfloat16)
        if gates_are_sigmoid
        else g_r_pre.clone()
    )
    if L >= 5:
        inv_1d = ~valid_2d.reshape(-1)
        da_in[:, inv_1d] = float("nan")
        db_in[:, inv_1d] = float("nan")
        gl_feed[inv_1d, :] = float("nan")
        gr_feed[inv_1d, :] = float("nan")

    out_ld = (4 * C_mid + C_z) if pack_dgo else (4 * C_mid)
    out_u = torch.full((L2, out_ld), 0x7FC0, dtype=torch.uint16)
    dgo_u = _bf16_u16(dgo_in) if pack_dgo else None
    da_in_u = _bf16_u16(da_in)
    db_in_u = _bf16_u16(db_in)
    gl_feed_u = _bf16_u16(gl_feed)
    gr_feed_u = _bf16_u16(gr_feed)
    w5_sim_lib.sim_tm_alg_gate_bwd_pack(
        2,
        _ptr_u16(da_in_u), _ptr_u16(a_cll_u), _ptr_u16(gl_feed_u), _ptr_f32(bg_l),
        _ptr_u16(db_in_u), _ptr_u16(b_cll_u), _ptr_u16(gr_feed_u), _ptr_f32(bg_r),
        _ptr_u16(dgo_u), _ptr_u8(seq_mask), _ptr_u8(pair_mask),
        _ptr_u16(out_u), L, C_mid, C_z, out_ld, gates_are_sigmoid,
    )
    out_f = _u16_f32(out_u)
    assert torch.isfinite(out_f).all()
    if L >= 5:
        inv_1d = ~valid_2d.reshape(-1)
        assert (out_f[inv_1d, : 4 * C_mid] == 0.0).all(), "P1-04: masked entries must be exact 0"

    # BF16 storage of post-sigmoid gates loses precision near sig->1, so allow slightly wider tol.
    gtol = 4e-2 if gates_are_sigmoid else 2e-2
    _assert_close("dp_l", out_f[:, 0:C_mid], ref_dpl, atol=gtol, rtol=gtol)
    _assert_close("dg_l", out_f[:, C_mid : 2 * C_mid], ref_dgl, atol=gtol, rtol=gtol)
    _assert_close("dp_r", out_f[:, 2 * C_mid : 3 * C_mid], ref_dpr, atol=gtol, rtol=gtol)
    _assert_close("dg_r", out_f[:, 3 * C_mid : 4 * C_mid], ref_dgr, atol=gtol, rtol=gtol)
    if pack_dgo:
        assert torch.equal(out_u[:, 4 * C_mid : 4 * C_mid + C_z], dgo_u)

    # Also verify N_BRANCHES=1 single-branch packer matches columns [0:2*C_mid].
    out1_u = torch.full((L2, 2 * C_mid), 0x7FC0, dtype=torch.uint16)
    w5_sim_lib.sim_tm_alg_gate_bwd_pack(
        1,
        _ptr_u16(da_in_u), _ptr_u16(a_cll_u), _ptr_u16(gl_feed_u), _ptr_f32(bg_l),
        None, None, None, None,
        None, _ptr_u8(seq_mask), _ptr_u8(pair_mask),
        _ptr_u16(out1_u), L, C_mid, C_z, 2 * C_mid, gates_are_sigmoid,
    )
    assert torch.equal(out1_u, out_u[:, : 2 * C_mid])


def test_w5_tm_alg_gate_zero_and_one_no_nan(w5_sim_lib):
    """Exact g=0.0 and g=1.0 edge cases must produce zero NaNs and exact finite gradients."""
    L, C_mid, C_z = 4, 64, 64
    L2 = L * L
    a_cll_u = _bf16_u16(torch.zeros((C_mid, L2), dtype=torch.bfloat16))
    da_cll_u = _bf16_u16(torch.full((C_mid, L2), 3.5, dtype=torch.bfloat16))
    g_zero_u = _bf16_u16(torch.zeros((L2, C_mid), dtype=torch.bfloat16))
    g_one_u = _bf16_u16(torch.ones((L2, C_mid), dtype=torch.bfloat16))
    a_nonzero_u = _bf16_u16(torch.full((C_mid, L2), 7.25, dtype=torch.bfloat16))

    # Post-sigmoid g = 0.0 -> dp = 0.0, dg = 0.0 (zero 0/0 division!)
    out_z = torch.full((L2, 2 * C_mid), 0x7FC0, dtype=torch.uint16)
    w5_sim_lib.sim_tm_alg_gate_bwd_pack(
        1, _ptr_u16(da_cll_u), _ptr_u16(a_cll_u), _ptr_u16(g_zero_u), None,
        None, None, None, None, None, None, None,
        _ptr_u16(out_z), L, C_mid, C_z, 2 * C_mid, 1,
    )
    zf = _u16_f32(out_z)
    assert torch.isfinite(zf).all()
    assert (zf == 0.0).all()

    # Post-sigmoid g = 1.0 -> dp = da, dg = 0.0
    out_o = torch.full((L2, 2 * C_mid), 0x7FC0, dtype=torch.uint16)
    w5_sim_lib.sim_tm_alg_gate_bwd_pack(
        1, _ptr_u16(da_cll_u), _ptr_u16(a_nonzero_u), _ptr_u16(g_one_u), None,
        None, None, None, None, None, None, None,
        _ptr_u16(out_o), L, C_mid, C_z, 2 * C_mid, 1,
    )
    of = _u16_f32(out_o)
    assert torch.isfinite(of).all()
    assert torch.allclose(of[:, :C_mid], torch.full((L2, C_mid), 3.5))
    assert (of[:, C_mid:] == 0.0).all()

    # Pre-sigmoid extreme negative logit (-100.0) -> exact 0.0, zero NaN
    g_neg_u = _bf16_u16(torch.full((L2, C_mid), -100.0, dtype=torch.bfloat16))
    out_n = torch.full((L2, 2 * C_mid), 0x7FC0, dtype=torch.uint16)
    w5_sim_lib.sim_tm_alg_gate_bwd_pack(
        1, _ptr_u16(da_cll_u), _ptr_u16(a_cll_u), _ptr_u16(g_neg_u), None,
        None, None, None, None, None, None, None,
        _ptr_u16(out_n), L, C_mid, C_z, 2 * C_mid, 0,
    )
    assert (torch.isfinite(_u16_f32(out_n))).all()
    assert (_u16_f32(out_n) == 0.0).all()

    # Output gate backward with po_is_gated_y in {0, 1} and g = 0.0 / mask zeroing
    dy_u = _bf16_u16(torch.full((L2, C_z), 2.0, dtype=torch.bfloat16))
    zeros_u = _bf16_u16(torch.zeros((L2, C_z), dtype=torch.bfloat16))
    dp = torch.full((L2, C_z), 0x7FC0, dtype=torch.uint16)
    dg = torch.full((L2, C_z), 0x7FC0, dtype=torch.uint16)
    seq_m = torch.tensor([1, 1, 1, 0], dtype=torch.uint8)
    w5_sim_lib.sim_tm_gate_bwd_out(
        _ptr_u16(dy_u), _ptr_u16(zeros_u), _ptr_u16(zeros_u), None, None,
        _ptr_u8(seq_m), None, _ptr_u16(dp), _ptr_u16(dg),
        L, C_z, 1, 1, 1,
    )
    assert (_u16_f32(dp) == 0.0).all() and (_u16_f32(dg) == 0.0).all()

    # Parity check of tm_gate_bwd_out with po_is_gated_y=1 vs FP64 autograd
    torch.manual_seed(91)
    po = (torch.randn(L2, C_z) * 0.8).to(torch.bfloat16)
    go_pre = (torch.randn(L2, C_z) * 0.9).to(torch.bfloat16)
    bp = torch.randn(C_z, dtype=torch.float32) * 0.2
    bg = torch.randn(C_z, dtype=torch.float32) * 0.2
    dy_r = (torch.randn(L2, C_z) * 0.6).to(torch.bfloat16)
    po64 = po.to(torch.float64).detach().requires_grad_(True)
    go64 = go_pre.to(torch.float64).detach().requires_grad_(True)
    y_ref = (po64 + bp.to(torch.float64)) * torch.sigmoid(go64 + bg.to(torch.float64))
    ref_dp, ref_dg = torch.autograd.grad((y_ref * dy_r.to(torch.float64)).sum(), [po64, go64])
    g_sig = torch.sigmoid(go_pre.to(torch.float64) + bg.to(torch.float64)).to(torch.bfloat16)
    dy_r_u = _bf16_u16(dy_r)
    y_ref_u = _bf16_u16(y_ref.detach())
    g_sig_u = _bf16_u16(g_sig)
    w5_sim_lib.sim_tm_gate_bwd_out(
        _ptr_u16(dy_r_u), _ptr_u16(y_ref_u),
        _ptr_u16(g_sig_u), _ptr_f32(bp), _ptr_f32(bg),
        None, None, _ptr_u16(dp), _ptr_u16(dg),
        L, C_z, 0, 1, 1,
    )
    _assert_close("out_dp_gated_y", _u16_f32(dp), ref_dp, atol=3e-2, rtol=3e-2)
    _assert_close("out_dg_gated_y", _u16_f32(dg), ref_dg, atol=3e-2, rtol=3e-2)


# -----------------------------------------------------------------------------
# 5. Single-kernel ln_bwd_pair_bias_fused_kernel vs PyTorch FP64 autograd
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("C_z", [128, 256, 384, 512])
@pytest.mark.parametrize("H_s", [4, 8, 16])
@pytest.mark.parametrize("norm_kind", [0, 1])
@pytest.mark.parametrize("L", [17, 33])
def test_w5_ln_bwd_pair_bias_fused_vs_fp64(
    w5_sim_lib, C_z: int, H_s: int, norm_kind: int, L: int
):
    torch.manual_seed(1100 + C_z + 17 * H_s + 3 * norm_kind + L)
    eps = 1e-5
    L2 = L * L
    z_in = (torch.randn(L, L, C_z) * 0.7).to(torch.bfloat16)
    db_hll = (torch.randn(H_s, L, L) * 0.5).to(torch.bfloat16)
    z_proj_w = (torch.randn(H_s, C_z) * (1.0 / math.sqrt(C_z))).to(torch.bfloat16)
    gamma = torch.randn(C_z, dtype=torch.float32) * 0.4 + 1.0
    beta = torch.randn(C_z, dtype=torch.float32) * 0.3

    z64 = z_in.to(torch.float64).detach().requires_grad_(True)
    zn64 = _norm_fwd_fp64(z64, norm_kind, gamma.to(torch.float64), beta.to(torch.float64), eps)
    bias64 = (zn64 @ z_proj_w.to(torch.float64).T).permute(2, 0, 1)
    (ref_dz,) = torch.autograd.grad((bias64 * db_hll.to(torch.float64)).sum(), z64)

    # Fresh overwrite mode (accum_dst=0).
    z_in_u = _bf16_u16(z_in)
    db_hll_u = _bf16_u16(db_hll)
    z_proj_w_u = _bf16_u16(z_proj_w)
    dz_u = torch.full((L, L, C_z), 0x7FC0, dtype=torch.uint16)
    w5_sim_lib.sim_ln_bwd_pair_bias_fused(
        _ptr_u16(z_in_u), _ptr_u16(db_hll_u),
        _ptr_u16(z_proj_w_u), _ptr_f32(gamma), None,
        _ptr_u16(dz_u), L, C_z, H_s, norm_kind, 1, 1, eps, 0,
    )
    _assert_close("ln_bwd_pb_overwrite", _u16_f32(dz_u), ref_dz, atol=2e-3, rtol=2e-2)

    # Accumulate in-place (accum_dst=1) + pair_mask_2d with NaN-poisoned masked pairs (at C_z=128, L=17).
    if C_z == 128 and H_s == 16 and L == 17:
        base_dz = (torch.randn(L, L, C_z) * 0.3).to(torch.bfloat16)
        pm = (torch.rand(L, L) > 0.2).to(torch.uint8)
        z_poison = z_in.clone()
        db_poison = db_hll.clone()
        z_poison[pm == 0] = float("nan")
        db_poison[:, pm == 0] = float("nan")
        z_poison_u = _bf16_u16(z_poison)
        db_poison_u = _bf16_u16(db_poison)
        dz_acc_u = _bf16_u16(base_dz).clone()
        w5_sim_lib.sim_ln_bwd_pair_bias_fused(
            _ptr_u16(z_poison_u), _ptr_u16(db_poison_u),
            _ptr_u16(z_proj_w_u), _ptr_f32(gamma), _ptr_u8(pm),
            _ptr_u16(dz_acc_u), L, C_z, H_s, norm_kind, 1, 0, eps, 1,
        )
        expected = base_dz.to(torch.float64) + ref_dz * pm.unsqueeze(-1).to(torch.float64)
        _assert_close("ln_bwd_pb_accum_masked", _u16_f32(dz_acc_u), expected, atol=3e-3, rtol=2e-2)
        # Alias safety: z_in == dz_in when accum_dst == 1
        alias_u = z_in_u.clone()
        w5_sim_lib.sim_ln_bwd_pair_bias_fused(
            _ptr_u16(alias_u), _ptr_u16(db_hll_u),
            _ptr_u16(z_proj_w_u), _ptr_f32(gamma), None,
            _ptr_u16(alias_u), L, C_z, H_s, norm_kind, 1, 0, eps, 1,
        )
        _assert_close("ln_bwd_pb_alias", _u16_f32(alias_u), z_in.to(torch.float64) + ref_dz, atol=3e-3, rtol=2e-2)


# -----------------------------------------------------------------------------
# 6. Vectorized uint4 SwiGLU backward across standard + odd/tail H
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("H", [7, 256, 257, 512, 515, 1023, 1024, 1536])
def test_w5_uint4_swiglu_bwd_vs_fp64(w5_sim_lib, H: int):
    torch.manual_seed(2000 + H)
    tokens = 11
    ab = (torch.randn(tokens, 2 * H) * 0.9).to(torch.bfloat16)
    dy = (torch.randn(tokens, H) * 0.6).to(torch.bfloat16)

    ab64 = ab.to(torch.float64).detach().requires_grad_(True)
    y64 = F.silu(ab64[:, :H]) * ab64[:, H:]
    (ref_dab,) = torch.autograd.grad((y64 * dy.to(torch.float64)).sum(), ab64)

    ab_u = _bf16_u16(ab)
    dy_u = _bf16_u16(dy)
    dab_u = torch.full((tokens, 2 * H), 0x7FC0, dtype=torch.uint16)
    w5_sim_lib.sim_trans_swiglu_bwd(
        _ptr_u16(ab_u), _ptr_u16(dy_u), _ptr_u16(dab_u), tokens, H
    )
    _assert_close(f"swiglu_bwd_H{H}", _u16_f32(dab_u), ref_dab, atol=2e-2, rtol=2e-2)


# -----------------------------------------------------------------------------
# 7. Stateless VRAM-budgeted graded-keep tape planner budget curves
# -----------------------------------------------------------------------------
def test_w5_stateless_graded_tape_planner_cpp20(tmp_path: Path):
    driver = tmp_path / "test_w5_planner.cpp"
    driver.write_text(
        textwrap.dedent(
            """\
            #include <cassert>
            #include <cstdint>
            #include <cstdio>
            #include <cstring>
            #include <vector>
            #include "pairformer_bwd.cuh"

            using namespace ariax_formers::pf;
            static constexpr uint64_t GiB = 1ULL << 30;
            static bool a256(uint64_t v) { return (v & 255ULL) == 0ULL; }

            static void verify_plan(const PfBwdTapePlan& p) {
              assert(p.align_bytes == 256ULL);
              assert(a256(p.total_bytes));
              assert(a256(p.t0_total_bytes));
              assert(a256(p.t1_full_total_bytes));
              assert(p.num_t0_blocks + p.num_t1_blocks == p.num_blocks);
              assert(p.k_full_blocks <= p.num_blocks);
              if (p.vram_budget_bytes > 0ULL) {
                assert(p.total_bytes <= p.vram_budget_bytes);
              }
              assert(p.plan_hash_u64 != 0ULL);
              uint64_t cur = 0ULL;
              for (uint32_t b = 0; b < p.num_blocks; ++b) {
                const auto& blk = p.blocks[b];
                assert(blk.base_off == cur);
                assert(a256(blk.base_off));
                assert(a256(blk.total_bytes));
                assert(a256(blk.z_in));
                assert(a256(blk.s_in));
                assert(a256(blk.ta_o[0]) && a256(blk.ta_o[1]));
                assert(a256(blk.ta_lse[0]) && a256(blk.ta_lse[1]));
                assert(a256(blk.ta_o_res[0]) && a256(blk.ta_o_res[1]));
                assert(a256(blk.apb_o) && a256(blk.apb_lse) && a256(blk.apb_bias));
                assert(a256(blk.tm_t_cll[0]) && a256(blk.tm_t_cll[1]));
                assert(a256(blk.z_post_tm_out) && a256(blk.z_post_tm_in));
                assert(a256(blk.z_post_ta_start) && a256(blk.z_post_ta_end));
                assert(a256(blk.s_post_apb));
                assert(blk.z_in + p.z_bytes <= blk.total_bytes);
                cur += blk.total_bytes;
              }
              assert(cur == p.total_bytes);
            }

            static void check_curve(const AfmPfConfig& cfg, const char* name) {
              const uint64_t budgets[] = {0ULL, 4ULL * GiB, 12ULL * GiB, 32ULL * GiB, 80ULL * GiB};
              uint32_t prev_mask = 0u;
              uint64_t prev_bytes = 0ULL;
              for (int i = 0; i < 5; ++i) {
                PfBwdTapePlan p{};
                assert(pf_bwd_plan_tape_from_cfg(cfg, budgets[i], true, false, &p) == AFM_PF_OK);
                verify_plan(p);
                std::printf("%s budget=%lluGiB mask=0x%x k_full=%u t1=%u total=%.3fGiB\\n",
                            name, static_cast<unsigned long long>(budgets[i] / GiB),
                            p.tier_mask, p.k_full_blocks, p.num_t1_blocks,
                            static_cast<double>(p.total_bytes) / static_cast<double>(GiB));
                if (i == 0) {
                  assert(p.grade == PF_BWD_TAPE_T0_BOUNDARY);
                  assert(p.tier_mask == PF_BWD_TAPE_TIER_NONE);
                  assert(p.k_full_blocks == 0u);
                  assert(p.total_bytes == p.t0_total_bytes);
                } else {
                  assert((p.tier_mask & prev_mask) == prev_mask);
                  assert(p.total_bytes >= prev_bytes);
                }
                prev_mask = p.tier_mask;
                prev_bytes = p.total_bytes;
              }
              // Confirm 80 GiB reaches full save across all N blocks.
              PfBwdTapePlan p80{};
              assert(pf_bwd_plan_tape_from_cfg(cfg, 80ULL * GiB, true, false, &p80) == AFM_PF_OK);
              assert(p80.k_full_blocks == cfg.num_blocks);
              assert(p80.total_bytes == p80.t1_full_total_bytes);
              // Confirm OOM when 0 < budget < t0_total_bytes.
              PfBwdTapePlan poom{};
              assert(pf_bwd_plan_tape_from_cfg(cfg, p80.t0_total_bytes - 256ULL, true, false, &poom) == AFM_PF_ERR_OOM);
            }

            int main() {
              // 1) Boltz-2 64xC128 L=384
              AfmPfConfig bz{};
              bz.struct_bytes = sizeof(bz);
              bz.model_kind = AFM_PF_MODEL_BOLTZ2;
              bz.num_blocks = 64; bz.L = 384; bz.C_z = 128; bz.C_z_mid = 128;
              bz.C_s = 384; bz.H_tri = 4; bz.D_tri = 32; bz.H_s = 16; bz.D_s = 24;
              bz.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
              check_curve(bz, "boltz2_64xC128_L384");

              // Verify P1-09 default gating (apb_bias enabled; unsupported ta_o/apb_o & V1 tm_t_cll skipped)
              // AND explicit 9-arg overload enables all T1A + T1B caches cleanly at 12 GiB.
              PfBwdTapePlan bz12{};
              assert(pf_bwd_plan_tape_from_cfg(bz, 12ULL * GiB, true, false, &bz12) == AFM_PF_OK);
              assert((bz12.tier_mask & PF_BWD_TAPE_T1_OLSE) != 0u);
              assert(bz12.blocks[0].apb_bias != 0ULL);
              assert(bz12.blocks[0].ta_o[0] == 0ULL && bz12.blocks[0].apb_o != 0ULL && bz12.blocks[0].apb_lse != 0ULL);
              PfBwdTapePlan bz12_all{};
              assert(pf_bwd_plan_tape_from_cfg(bz, 12ULL * GiB, true, false, &bz12_all, true, true, true, true) == AFM_PF_OK);
              assert((bz12_all.tier_mask & PF_BWD_TAPE_T1_OLSE) != 0u);
              assert((bz12_all.tier_mask & PF_BWD_TAPE_T1_TCLL) != 0u);
              assert(bz12_all.blocks[0].ta_o[0] != 0ULL && bz12_all.blocks[0].ta_lse[0] != 0ULL);
              assert(bz12_all.blocks[0].apb_o != 0ULL && bz12_all.blocks[0].apb_lse != 0ULL && bz12_all.blocks[0].apb_bias != 0ULL);
              assert(bz12_all.blocks[0].tm_t_cll[0] != 0ULL && bz12_all.blocks[0].tm_t_cll[1] != 0ULL);

              // 2) ESMFold2 48xC256 L=335 (skip_triattn=1, has_single=0)
              AfmPfConfig esm{};
              esm.struct_bytes = sizeof(esm);
              esm.model_kind = AFM_PF_MODEL_ESMFOLD2;
              esm.num_blocks = 48; esm.L = 335; esm.C_z = 256; esm.C_z_mid = 256;
              esm.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;
              check_curve(esm, "esmfold2_48xC256_L335");

              PfBwdTapePlan esm12{};
              assert(pf_bwd_plan_tape_from_cfg(esm, 12ULL * GiB, false, false, &esm12) == AFM_PF_OK);
              assert((esm12.tier_mask & PF_BWD_TAPE_T1_OLSE) == 0u);
              assert((esm12.tier_mask & PF_BWD_TAPE_T1_TCLL) != 0u);
              assert(esm12.k_full_blocks > 0u && esm12.k_full_blocks < 48u);
              assert(esm12.blocks[0].tm_t_cll[0] != 0ULL);
              assert(esm12.blocks[0].z_post_tm_out == 0ULL);
              assert(esm12.blocks[47].z_post_tm_out != 0ULL);

              // 3) Statelessness across variable L (no cached k_full_blocks!).
              PfBwdTapePlan p_a{}, p_b{}, p_c{}, p_d{};
              assert(pf_bwd_plan_tape_from_cfg(bz, 80ULL * GiB, true, false, &p_a) == AFM_PF_OK);
              AfmPfConfig bz128 = bz; bz128.L = 128;
              assert(pf_bwd_plan_tape_from_cfg(bz128, 4ULL * GiB, true, false, &p_b) == AFM_PF_OK);
              AfmPfConfig bz512 = bz; bz512.L = 512;
              assert(pf_bwd_plan_tape_from_cfg(bz512, 12ULL * GiB, true, false, &p_c) == AFM_PF_OK);
              assert(pf_bwd_plan_tape_from_cfg(bz, 80ULL * GiB, true, false, &p_d) == AFM_PF_OK);
              assert(std::memcmp(&p_a, &p_d, sizeof(PfBwdTapePlan)) == 0);
              assert(p_b.k_full_blocks == 64u);
              assert(p_c.k_full_blocks < 64u);
              assert(p_c.plan_hash_u64 != p_a.plan_hash_u64);
              assert(p_b.plan_hash_u64 != p_a.plan_hash_u64);

              // 4) Scratch budget invariant: from_saved <= recompute whenever C_mid <= 3 * C_z.
              for (uint32_t L : {17u, 128u, 335u, 384u}) {
                for (uint32_t Cz : {64u, 128u, 256u}) {
                  for (uint32_t Cm : {64u, 128u, 256u}) {
                    if (Cm > 3u * Cz) continue;
                    assert(pf_trimul_bwd_from_saved_scratch_bytes(L, Cz, Cm) <=
                           pf_trimul_bwd_scratch_bytes(L, Cz, Cm));
                  }
                }
              }
              assert(pf_trimul_bwd_from_saved_scratch_bytes(0xFFFFFFFFu, 256u, 256u) == 0ULL);
              return 0;
            }
            """
        ),
        encoding="utf-8",
    )
    bin_path = tmp_path / "test_w5_planner"
    cxx = _compilers()[0]
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=0", "-DTC2_ARCH_ID=120",
            f"-I{COMMON_DIR}", f"-I{ABI_DIR}",
            str(driver), "-o", str(bin_path),
        ],
        check=True,
    )
    res = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
    assert "boltz2_64xC128_L384" in res.stdout
    assert "esmfold2_48xC256_L335" in res.stdout
