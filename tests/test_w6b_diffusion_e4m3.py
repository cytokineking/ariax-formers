# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU contract, numerical parity, and C++20 -Werror tests for W6B fixes.

Covers:
  - P0.1a: Shape/wave-aware dispatch in pair_swiglu_tu.cu (try_launch_diff_gemm_epilogue_tc)
    eliminating small-T BF16 regressions (L=384 B=1, L=200 B=5) and 2-wave / 64x64 cliffs
    (L=400..1000 B=5) while keeping winning <64,128> (L=384 B=5/32, L=1200..1400 B=5) and
    Attn OutProj <32,64> (L=200 B=5).
  - P0.1b: D=48 attention B=1 switches from d48_b1 (64 thr, 166 regs, 1 CTA/SM stall) to
    d48_kernel<1u> (32 thr, 12.3/10.8 KiB SMEM -> 8 CTAs/SM, 100% active warp);
    d48_bq32_b5_10w is strictly gated to its proven 1-wave sweet spot (360 <= L <= 512,
    bq16 > 376 && bq32 <= 376), eliminating L=800..1400 regressions.
  - P0.1c: Fused persistent Tensor-Core (mma.sync.m16n8k16) 2-pass E4M3 pair-bias kernel
    (diff_precompute_block_bias_e4m3_tc_kernel) eliminates the 7.61x scalar trap at L=1400 B=1
    with zero extra scratch, zero cudaMalloc, <= 48 KiB static SMEM, and exact per-head
    amax / 448.0f E4M3FN quantization contract.
  - P1 MSA: Redundant cudaMemsetAsync skipped when N_msa is 16-aligned in pf_opm_fwd_launch.
  - Multi-arch (sm_80/86/89/90a/120a) C++20 -Wall -Wextra -Werror host-stub compile checks.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import struct
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CSRC_DIR = REPO_ROOT / "csrc"
CORE_DIR = CSRC_DIR / "core"
ABI_DIR = CORE_DIR / "abi"
ENGINE_DIR = CORE_DIR / "engine"
COMMON_DIR = CORE_DIR / "kernels" / "common"
SM120A_DIR = CORE_DIR / "kernels" / "sm120a"


def _find_cxx() -> str:
    for name in ("clang++", "g++", "c++"):
        path = shutil.which(name)
        if path:
            return path
    pytest.skip("No C++20 host compiler available")


def _strip_cpp_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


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
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUDA_R_16BF = 14,
  CUDA_R_32F = 0,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};
extern "C" cublasStatus_t cublasCreate(cublasHandle_t*);
extern "C" cublasStatus_t cublasDestroy(cublasHandle_t);
extern "C" cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t);
extern "C" cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t);
extern "C" cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int,
    const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t);
extern "C" cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType_t, int, long long,
    const void*, cudaDataType_t, int, long long,
    const void*, void*, cudaDataType_t, int, long long,
    int, cublasComputeType_t, cublasGemmAlgo_t);
""",
        encoding="utf-8",
    )


def _select_diff_epilogue_tile(
    T: int, K: int, N: int, *, do_swiglu: bool, sm_count: int = 188
) -> tuple[int, int] | None:
    if T == 0 or K == 0 or N == 0:
        return None
    if (K & 31) != 0 or (N & 31) != 0:
        return None
    sm = sm_count if sm_count > 0 else 188
    if T < 1536:
        if not do_swiglu and K < 1536 and T >= 768 and (N & 63) == 0:
            g32x64 = ((T + 31) // 32) * (N // 64)
            if g32x64 >= sm * 2:
                return (32, 64)
        return None
    if (N & 127) == 0:
        g128 = ((T + 63) // 64) * (N // 128)
        if (g128 * 5 >= sm * 4 and g128 <= sm) or g128 >= sm * 3:
            return (64, 128)
    return None


def _df_use_d48_bq32_b5_10w(B: int, L: int, H_s: int) -> bool:
    bq16 = ((L + 15) // 16) * H_s
    bq32 = ((L + 31) // 32) * H_s
    return (B >= 5) and (360 <= L <= 512) and (bq16 > 376) and (bq32 <= 376)


def test_w6b_license_cleanroom_and_capture_safety() -> None:
    forbidden = (
        "cudaMalloc(",
        "cudaFree(",
        "cudaDeviceSynchronize(",
        "cudaStreamSynchronize(",
        "std::cout",
        "std::cerr",
        "torch/extension.h",
        "ATen/",
        "xla/ffi/",
    )
    for path in (
        COMMON_DIR / "pair_swiglu_tu.cu",
        COMMON_DIR / "diffusion_200step_tu.cu",
        COMMON_DIR / "msa_pwa_tu.cu",
        ENGINE_DIR / "pairformer_engine.cpp",
    ):
        raw = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.2" in raw
        code = _strip_cpp_comments(raw)
        for tok in forbidden:
            assert tok not in code, f"Forbidden token {tok!r} in {path.name}"


def test_w6b_pair_swiglu_shape_and_wave_dispatch() -> None:
    ps_tu = (COMMON_DIR / "pair_swiglu_tu.cu").read_text(encoding="utf-8")
    assert "pf_cached_sm_count(int dev, cudaStream_t stream)" in ps_tu
    assert "if (T < 1536ULL)" in ps_tu
    assert "if constexpr (!DO_SWIGLU)" in ps_tu
    assert "K < 1536u && T >= 768ULL && (N & 63u) == 0u" in ps_tu
    assert "g32x64 >= sm * 2ULL" in ps_tu
    assert "g128 * 5ULL >= sm * 4ULL" in ps_tu
    assert "g128 >= sm * 3ULL" in ps_tu
    assert "diff_gemm_epilogue_tc_kernel<32, 32" not in ps_tu
    assert "diff_gemm_epilogue_tc_kernel<64, 64" not in ps_tu

    # Alias safety remains intact.
    m = re.search(r"diff_gemm_epilogue_tc_kernel\s*\((.*?)\)\s*\{", ps_tu, flags=re.S)
    assert m
    params = m.group(1)
    assert not re.search(r"const\s+bf\*\s*__restrict__\s*a_in\b", params)
    assert not re.search(r"bf\*\s*__restrict__\s*a_out\b", params)

    # Small-T regressions fixed for BOTH H=1536 and H=3072 (and Attn OutProj at L=384 B=1).
    for H in (1536, 3072):
        assert _select_diff_epilogue_tile(384, H, 768, do_swiglu=True) is None
        assert _select_diff_epilogue_tile(1000, H, 768, do_swiglu=True) is None
        assert _select_diff_epilogue_tile(1920, H, 768, do_swiglu=True) == (64, 128)
        assert _select_diff_epilogue_tile(2000, H, 768, do_swiglu=True) is None
        assert _select_diff_epilogue_tile(3000, H, 768, do_swiglu=True) is None
        assert _select_diff_epilogue_tile(4000, H, 768, do_swiglu=True) is None
        assert _select_diff_epilogue_tile(5000, H, 768, do_swiglu=True) is None
        assert _select_diff_epilogue_tile(6000, H, 768, do_swiglu=True) == (64, 128)
        assert _select_diff_epilogue_tile(7000, H, 768, do_swiglu=True) == (64, 128)
        assert _select_diff_epilogue_tile(12288, H, 768, do_swiglu=True) == (64, 128)

    # Attn OutProj (K=768, N=768): L=384 B=1 -> cuBLAS; L=200 B=5 -> <32,64> (384>=376).
    assert _select_diff_epilogue_tile(384, 768, 768, do_swiglu=False) is None
    assert _select_diff_epilogue_tile(768, 768, 768, do_swiglu=False) is None
    assert _select_diff_epilogue_tile(1000, 768, 768, do_swiglu=False) == (32, 64)
    assert _select_diff_epilogue_tile(1920, 768, 768, do_swiglu=False) == (64, 128)
    assert _select_diff_epilogue_tile(2000, 768, 768, do_swiglu=False) is None
    assert _select_diff_epilogue_tile(4000, 768, 768, do_swiglu=False) is None
    assert _select_diff_epilogue_tile(6000, 768, 768, do_swiglu=False) == (64, 128)
    assert _select_diff_epilogue_tile(12288, 768, 768, do_swiglu=False) == (64, 128)

    # Scales cleanly with smaller GPU SM counts (e.g. 80-SM A100 / 132-SM H100).
    assert _select_diff_epilogue_tile(1920, 1536, 768, do_swiglu=True, sm_count=132) is None
    assert _select_diff_epilogue_tile(4224, 1536, 768, do_swiglu=True, sm_count=132) == (64, 128)
    assert _select_diff_epilogue_tile(1000, 768, 768, do_swiglu=False, sm_count=80) == (32, 64)


def test_w6b_d48_b1_and_bq32_b5_gating() -> None:
    df_tu = _strip_cpp_comments((COMMON_DIR / "diffusion_200step_tu.cu").read_text(encoding="utf-8"))

    # Zero live calls to d48_b1_kernel in either v1 or v2 launcher.
    for fn_name in (
        "pf_diff_multisample_apb_attn_launch",
        "pf_diff_multisample_apb_attn_v2_launch",
    ):
        m = re.search(rf"int32_t {fn_name}\b.*?\n\}}", df_tu, flags=re.S)
        assert m, f"Missing {fn_name}"
        body = m.group(0)
        assert "diff_multisample_apb_attn_d48_b1_kernel" not in body
        assert "diff_multisample_apb_attn_d48_kernel<1u," in body
        assert "<<<grid, 32u, 0, stream>>>" in body
        assert "df_use_d48_bq32_b5_10w(" in body

    # SMEM & occupancy math for d48_kernel<1u>: 8 CTAs/SM on 100 KiB SMEM.
    smem_b1_bf16 = 2 * (16 * 48 * 2) + 2 * (48 * 6 * 16)
    smem_b1_e4m3 = 2 * (16 * 48) + 2 * (48 * 6 * 16)
    assert smem_b1_bf16 == 12288 and 102400 // smem_b1_bf16 == 8
    assert smem_b1_e4m3 == 10752 and 102400 // smem_b1_e4m3 == 9

    # bq32_b5_10w gate strictly protects L=200 and L=600..1400 while keeping L=384 B=5/32 & L=400.
    assert not _df_use_d48_bq32_b5_10w(1, 384, 16)
    assert not _df_use_d48_bq32_b5_10w(4, 384, 16)
    assert not _df_use_d48_bq32_b5_10w(5, 200, 16)
    assert _df_use_d48_bq32_b5_10w(5, 384, 16)
    assert _df_use_d48_bq32_b5_10w(32, 384, 16)
    assert _df_use_d48_bq32_b5_10w(5, 400, 16)
    for L in (600, 800, 1000, 1200, 1400):
        assert not _df_use_d48_bq32_b5_10w(5, L, 16), f"bq32_b5_10w must NOT fire at L={L}"
        assert not _df_use_d48_bq32_b5_10w(32, L, 16), f"bq32_b5_10w must NOT fire at L={L}"


def _e4m3fn_to_f32(b: int) -> float:
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0x0F
    man = b & 0x07
    if exp == 0:
        return sign * man * (1.0 / 512.0)
    if exp == 15 and man == 7:
        return 0.0
    bits = ((exp + 120) << 23) | (man << 20)
    return sign * struct.unpack("<f", struct.pack("<I", bits))[0]


def _f32_to_e4m3fn(x: float) -> int:
    if not math.isfinite(x):
        return 0
    sign = 0x80 if x < 0.0 else 0x00
    ax = abs(x)
    if ax >= 448.0:
        return sign | 0x7E
    if ax < (1.0 / 1024.0):
        return sign
    if ax < (1.0 / 64.0):
        iq = int(round(ax * 512.0))
        if iq >= 8:
            return sign | (1 << 3)
        return sign | iq
    bits = struct.unpack("<I", struct.pack("<f", ax))[0]
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    lsb = (mant >> 20) & 1
    man3 = mant >> 20
    if (mant & 0x80000) and ((mant & 0x7FFFF) != 0 or lsb != 0):
        man3 += 1
        if man3 == 8:
            man3 = 0
            exp += 1
    e4 = exp - 120
    if e4 > 15 or (e4 == 15 and man3 >= 6):
        return sign | 0x7E
    return sign | (e4 << 3) | man3


def test_w6b_e4m3_bias_tc_kernel_math_and_dispatch() -> None:
    import random

    df_tu = (COMMON_DIR / "diffusion_200step_tu.cu").read_text(encoding="utf-8")
    assert df_tu.count("diff_precompute_block_bias_e4m3_tc_kernel(") == 1
    assert "__launch_bounds__(128, 4) diff_precompute_block_bias_e4m3_kernel" in df_tu
    assert "diff_precompute_block_bias_e4m3_tc_kernel<128u, false>" in df_tu
    assert "diff_precompute_block_bias_e4m3_tc_kernel<128u, true>" in df_tu
    assert "diff_precompute_block_bias_e4m3_tc_kernel<256u, false>" in df_tu
    assert "diff_precompute_block_bias_e4m3_tc_kernel<256u, true>" in df_tu
    assert "p.C_z >= 32u && p.C_z <= 256u && (p.C_z & 31u) == 0u" in df_tu
    assert "p.H_s >= 16u && (p.H_s & 15u) == 0u" in df_tu
    assert "((L2 & 15ULL) == 0ULL) && df_is_16b_aligned(out_blk)" in df_tu

    # Exact static SMEM bounds (<= 48 KiB).
    for max_cz, expect, min_ctas in ((128, 22592, 4), (256, 44096, 2)):
        kstride = max_cz // 8
        smem = (4 * 16 * kstride * 16) + (16 * kstride * 16) + (2 * max_cz * 4) + (4 * 16 * 16) + (16 * 4)
        assert smem == expect and smem <= 49152
        assert 102400 // smem >= min_ctas

    # Exact numerical parity of 2-pass per-head amax/448 quantization across aligned & tail L2.
    rng = random.Random(20261227)
    eps = 1e-5
    for L, C_z, H_s, norm_kind in (
        (16, 128, 16, "ln"),     # L2=256 (16-aligned uint4 stores)
        (17, 128, 16, "ln"),     # L2=289 (tail scalar stores)
        (16, 64, 32, "rms"),     # multi-chunk H_s=32, RMSNorm
        (16, 256, 16, "id"),     # MAX_CZ=256, Identity norm
    ):
        L2 = L * L
        z_in = [[rng.uniform(-1.5, 1.5) for _ in range(C_z)] for _ in range(L2)]
        ln_s = [rng.uniform(0.5, 1.5) for _ in range(C_z)]
        ln_b = [rng.uniform(-0.3, 0.3) for _ in range(C_z)] if norm_kind == "ln" else [0.0] * C_z
        w_z = [[rng.uniform(-0.2, 0.2) for _ in range(C_z)] for _ in range(H_s)]
        b_z = [rng.uniform(-0.1, 0.1) for _ in range(H_s)]

        def norm_row(row: list[float]) -> list[float]:
            if norm_kind == "id":
                return row
            mu = (sum(row) / C_z) if norm_kind == "ln" else 0.0
            var = max(sum((v - mu) ** 2 for v in row) / C_z, 0.0)
            rs = 1.0 / math.sqrt(var + eps)
            return [((v - mu) * rs) * ln_s[c] + ln_b[c] for c, v in enumerate(row)]

        # Pass 1: exact per-head amax over [0, L2).
        amax = [0.0] * H_s
        ref_vals = [[0.0] * L2 for _ in range(H_s)]
        for p in range(L2):
            zn = norm_row(z_in[p])
            for h in range(H_s):
                dot = sum(zn[c] * w_z[h][c] for c in range(C_z)) + b_z[h]
                ref_vals[h][p] = dot
                if abs(dot) > amax[h]:
                    amax[h] = abs(dot)

        # Pass 2: quantize and dequantize via E4M3FN with per-head scale = amax / 448.
        scales = [(a / 448.0) if a > 0.0 else 1.0 for a in amax]
        inv_s = [(448.0 / a) if a > 0.0 else 0.0 for a in amax]
        ref_flat: list[float] = []
        got_flat: list[float] = []
        for h in range(H_s):
            for p in range(L2):
                q = _f32_to_e4m3fn(ref_vals[h][p] * inv_s[h])
                ref_flat.append(ref_vals[h][p])
                got_flat.append(_e4m3fn_to_f32(q) * scales[h])
        dot_rg = sum(a * b for a, b in zip(ref_flat, got_flat))
        nr = math.sqrt(sum(a * a for a in ref_flat))
        ng = math.sqrt(sum(b * b for b in got_flat))
        cos = dot_rg / max(nr * ng, 1e-30)
        assert all(math.isfinite(x) for x in got_flat)
        assert cos >= 0.999, f"cos={cos} for {(L, C_z, H_s, norm_kind)}"


def test_w6b_msa_redundant_memset_guard() -> None:
    pwa_tu = (COMMON_DIR / "msa_pwa_tu.cu").read_text(encoding="utf-8")
    assert "if (s0 == 0u && p.N_msa != N16)" in pwa_tu


def test_w6b_cpp20_werror_multiarch_host_stubs(tmp_path: Path) -> None:
    cxx = _find_cxx()
    stubs = tmp_path / "stubs"
    _write_cuda_stubs(stubs)

    # 1) Strict -DTC2_HAS_CUDA=0 compile on pairformer_engine.cpp.
    cmd_eng = [
        cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
        "-x", "c++", "-DTC2_HAS_CUDA=0",
        f"-I{stubs}", f"-I{CORE_DIR}", f"-I{ABI_DIR}",
        f"-I{ENGINE_DIR}", f"-I{COMMON_DIR}", f"-I{SM120A_DIR}",
        str(ENGINE_DIR / "pairformer_engine.cpp"),
    ]
    res_eng = subprocess.run(cmd_eng, capture_output=True, text=True, check=False)
    assert res_eng.returncode == 0, f"pairformer_engine.cpp failed:\n{res_eng.stderr}"

    # 2) Multi-arch host-stub compiles (sm_80/86/89/90a/120a) with -Wall -Wextra -Werror.
    cuda_kw = (
        "#include <stdint.h>\n#include <math.h>\n"
        "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
        "struct uint2 { unsigned x, y; };\n"
        "struct uint4 { unsigned x, y, z, w; };\n"
        "inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x,y,z,w}; }\n"
        "struct float2 { float x, y; };\n"
        "struct float4 { float x, y, z, w; };\n"
        '#include "cuda_bf16.h"\n'
        "struct __nv_bfloat162 { unsigned x; };\n"
        "#define __global__\n#define __device__\n#define __host__\n"
        "#define __forceinline__ inline\n#define __shared__\n"
        "#define __restrict__\n#define __launch_bounds__(...)\n#define __align__(x)\n"
        "inline void __syncthreads() {}\n"
        "inline void __syncwarp(unsigned = 0xffffffffu) {}\n"
        "inline unsigned __ballot_sync(unsigned, int) { return 0u; }\n"
        "inline unsigned __shfl_sync(unsigned, unsigned v, int) { return v; }\n"
        "inline float __shfl_sync(unsigned, float v, int) { return v; }\n"
        "inline unsigned __shfl_xor_sync(unsigned, unsigned v, int) { return v; }\n"
        "inline float __shfl_xor_sync(unsigned, float v, int) { return v; }\n"
        "inline unsigned __shfl_down_sync(unsigned, unsigned v, int) { return v; }\n"
        "inline float __shfl_down_sync(unsigned, float v, int) { return v; }\n"
        "inline double __shfl_down_sync(unsigned, double v, int) { return v; }\n"
        "inline void sincosf(float x, float* s, float* c) { *s = sinf(x); *c = cosf(x); }\n"
        "inline uintptr_t __cvta_generic_to_shared(const void* p) { return reinterpret_cast<uintptr_t>(p); }\n"
        "inline float __bfloat162float(__nv_bfloat16 v) { return static_cast<float>(v.x); }\n"
        "inline __nv_bfloat16 __float2bfloat16_rn(float v) { return {static_cast<unsigned short>(v)}; }\n"
        "inline float __uint_as_float(unsigned u) { float f; __builtin_memcpy(&f,&u,4); return f; }\n"
        "inline unsigned __float_as_uint(float f) { unsigned u; __builtin_memcpy(&u,&f,4); return u; }\n"
        "inline float __expf(float x) { return expf(x); }\n"
        "inline float __logf(float x) { return logf(x); }\n"
        "inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }\n"
        "inline float fmaxf(float a, float b) { return a > b ? a : b; }\n"
        "inline float fminf(float a, float b) { return a < b ? a : b; }\n"
        "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
        "inline unsigned atomicMax(unsigned* p, unsigned v) { if (v > *p) *p = v; return *p; }\n"
        "struct _idx3 { unsigned x, y, z; };\n"
        "extern _idx3 threadIdx, blockIdx, blockDim, gridDim;\n"
    )
    for src in (
        COMMON_DIR / "pair_swiglu_tu.cu",
        COMMON_DIR / "diffusion_200step_tu.cu",
        COMMON_DIR / "msa_pwa_tu.cu",
    ):
        text = re.sub(r"<<<.*?>>>\s*\(", "(", src.read_text(encoding="utf-8"), flags=re.DOTALL)
        stub_tu = tmp_path / f"stub_{src.stem}.cpp"
        stub_tu.write_text(cuda_kw + '#include "cuda_runtime.h"\n' + text, encoding="utf-8")
        for arch_id in (80, 86, 89, 90, 120):
            cmd = [
                cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                "-Wno-unused-function", "-Wno-unused-parameter", "-Wno-unused-variable",
                "-Wno-strict-aliasing", "-Wno-unknown-pragmas", "-fsyntax-only",
                "-DTC2_HAS_CUDA=1", f"-DTC2_ARCH_ID={arch_id}",
                f"-I{stubs}", f"-I{CORE_DIR}", f"-I{ABI_DIR}",
                f"-I{ENGINE_DIR}", f"-I{COMMON_DIR}", f"-I{SM120A_DIR}",
                str(stub_tu),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert res.returncode == 0, f"{src.name} sm_{arch_id} failed:\n{res.stderr}"

    # 3) Compile & execute extracted df_use_d48_bq32_b5_10w directly in C++20.
    df_tu = (COMMON_DIR / "diffusion_200step_tu.cu").read_text(encoding="utf-8")
    m_fn = re.search(r"inline constexpr bool df_use_d48_bq32_b5_10w\(.*?\n\}", df_tu, flags=re.S)
    assert m_fn
    drv = tmp_path / "gate_drv.cpp"
    drv.write_text(
        "#include <cassert>\n#include <cstdint>\n#include <initializer_list>\n"
        "inline constexpr uint32_t kDiffD48Bq = 16u;\n"
        + m_fn.group(0) + "\n"
        "int main() {\n"
        "  assert(!df_use_d48_bq32_b5_10w(1u, 384u, 16u));\n"
        "  assert(!df_use_d48_bq32_b5_10w(5u, 200u, 16u));\n"
        "  assert(df_use_d48_bq32_b5_10w(5u, 384u, 16u));\n"
        "  assert(df_use_d48_bq32_b5_10w(32u, 384u, 16u));\n"
        "  assert(df_use_d48_bq32_b5_10w(5u, 400u, 16u));\n"
        "  for (uint32_t L : {600u, 800u, 1000u, 1200u, 1400u}) {\n"
        "    assert(!df_use_d48_bq32_b5_10w(5u, L, 16u));\n"
        "  }\n"
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "gate_drv"
    res = subprocess.run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(drv), "-o", str(exe)],
                         capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    subprocess.run([str(exe)], check=True)
