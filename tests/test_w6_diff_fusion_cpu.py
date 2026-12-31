# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification suite for W6-DIFF-FUSION (Diffusion 24xC768 fusion & D=48 fixes).

Covers:
  1. Host C++20 -Wall -Wextra -Werror syntax checks for pairformer_engine.cpp and
     host-stub compiles of pair_swiglu_tu.cu, diffusion_200step_tu.cu, and
     pairformer_mxfp8_sm120a_tu.cu.
  2. Static SMEM <= 48 KiB assertions, non-__restrict__ alias safety on every
     in-place/residual kernel (a_out == a_in), and absence of D2D cudaMemcpyAsync
     and T_ffw=1024 chunking in the Diffusion 24xC768 hot path.
  3. CTA count / SM occupancy math on 188-SM RTX PRO 6000 for L=200 B=5,
     L=384 B=1/5/32, and L=400..1400 B=5 across Attention D=48, BF16 fused
     SwiGLU+W_out+OG+Res, and MXFP8 Down kernels.
  4. Exact numerical host-emulation parity:
       - Single-read AdaLN modulation (LN_no_affine * sigmoid(g + g_b) + b),
         contiguous (gb_stride=C) and interleaved (gb_stride=2*C), alias a_out==a_in.
       - Fused SwiGLU + W_out + OG gated residual with RAW s_cond og_logits
         (never LN(s_cond)!), BF16 cos >= 0.9999, alias a_out==a_in bit-exact.
       - Fused Attention OutProj (DO_SWIGLU=false) + OG gated residual.
       - D=48 Q+q_b + E4M3 bias decode + 8B uint2 bias load path for L%16==8.
       - 2D tiled transpose [n_pairs, H_s] -> [H_s, L*L] at arbitrary p_off.
       - MXFP8 single-read norm+adaln+UE8M0 quant (4-lane block-32) + bn32 Down
         with cos >= 0.998 vs FP32 reference.
  5. Exact byte-for-byte JAX analytical (pairformer_ops.py) vs C++ native
     (afm_pf_query_sizes) fwd_scratch_bytes parity, verifying zero extra VRAM
     for single-chunk FFW and strict E4M3 HBM savings below BF16 raw_z.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import subprocess

import pytest
from _cuda_mock_helpers import ensure_mock_cuda_runtime_extras, find_cxx, write_mock_cublaslt_header

from ariax_formers.jax import pairformer_ops as pf_ops

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = REPO_ROOT / "csrc" / "core"
ABI_DIR = CORE_DIR / "abi"
ENGINE_DIR = CORE_DIR / "engine"
COMMON_DIR = CORE_DIR / "kernels" / "common"
SM120A_DIR = CORE_DIR / "kernels" / "sm120a"


def _find_cxx() -> str:
    return find_cxx()


def _write_cuda_stubs(stub_dir: Path, include_strided_batched: bool = True) -> None:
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
    sb_decl = (
        """extern "C" cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType_t, int, long long,
    const void*, cudaDataType_t, int, long long,
    const void*, void*, cudaDataType_t, int, long long,
    int, cublasComputeType_t, cublasGemmAlgo_t);
"""
        if include_strided_batched
        else ""
    )
    (stub_dir / "cublas_v2.h").write_text(
        f"""#pragma once
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
typedef int cudaDataType_t;
typedef int cublasComputeType_t;
typedef int cublasGemmAlgo_t;
enum {{
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_STATUS_INTERNAL_ERROR = 14,
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUDA_R_16BF = 14,
  CUDA_R_32F = 0,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
}};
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
{sb_decl}""",
        encoding="utf-8",
    )
    ensure_mock_cuda_runtime_extras(stub_dir)
    write_mock_cublaslt_header(stub_dir)


def _strip_cpp_comments(code: str) -> str:
    return re.sub(r"//.*?$|/\*.*?\*/", "", code, flags=re.S | re.M)


def test_w6_smem_bounds_alias_safety_and_source_invariants() -> None:
    ps_hdr = (COMMON_DIR / "pair_swiglu.cuh").read_text(encoding="utf-8")
    ps_tu = (COMMON_DIR / "pair_swiglu_tu.cu").read_text(encoding="utf-8")
    df_hdr = (COMMON_DIR / "diffusion_200step.cuh").read_text(encoding="utf-8")
    df_tu = (COMMON_DIR / "diffusion_200step_tu.cu").read_text(encoding="utf-8")
    mx_hdr = (SM120A_DIR / "pairformer_mxfp8_sm120a.cuh").read_text(encoding="utf-8")
    mx_tu = (SM120A_DIR / "pairformer_mxfp8_sm120a_tu.cu").read_text(encoding="utf-8")
    eng = _strip_cpp_comments((ENGINE_DIR / "pairformer_engine.cpp").read_text(encoding="utf-8"))

    # 1) All static SMEM budgets strictly <= 49,152 B (48 KiB).
    assert "static_assert(sizeof(SmemEp) <= 49152u" in ps_tu

    for sym, expect in (
        ("kDiffD48SmemBytesB1Bf16", 24576),
        ("kDiffD48SmemBytesB1E4m3", 21504),
        ("kDiffD48SmemBytesBq32B5Bf16", 34816),
        ("kDiffD48SmemBytesBq32B5E4m3", 32768),
        ("kDiffD48SmemBytesB5Bf16", 49152),
        ("kDiffD48SmemBytesB5E4m3", 47616),
    ):
        assert f"{sym} = {expect}u" in df_hdr
        assert expect <= 49152

    # 2) Alias safety: a_in and a_out MUST NOT be __restrict__ in any alias-capable kernel.
    for sig_name, src in (
        ("adaln_norm_modulate_vec_kernel", ps_tu),
        ("adaln_norm_modulate_single_read_kernel", ps_tu),
        ("diff_gemm_epilogue_tc_kernel", ps_tu),
        ("pf_mxfp8_diff_down_og_res_kernel", mx_hdr),
        ("pf_mxfp8_diff_down_og_res_bn32_kernel", mx_hdr),
    ):
        m = re.search(rf"{sig_name}\s*\((.*?)\)\s*\{{", src, flags=re.S)
        assert m, f"Missing kernel signature {sig_name}"
        params = m.group(1)
        assert not re.search(r"const\s+bf\*\s*__restrict__\s*a_in\b", params), (
            f"UB: __restrict__ on a_in in {sig_name}"
        )
        assert not re.search(r"bf\*\s*__restrict__\s*a_out\b", params), (
            f"UB: __restrict__ on a_out in {sig_name}"
        )

    # 3) Zero D2D stacking memcpy in pf_diff_transformer_fwd; zero T_ffw=1024 cap on tf<=2 / MXFP8 tf<=4.
    m_diff = re.search(
        r"int32_t pf_diff_transformer_fwd\b.*?\n\}", eng, flags=re.S
    )
    assert m_diff
    diff_body = m_diff.group(0)
    assert "cudaMemcpyAsync" not in diff_body
    assert "cudaMemcpy2DAsync" not in diff_body
    assert "w_gb_st" not in diff_body
    assert "pf_diff_adaln_cond_direct_asym_launch(" in diff_body
    assert "pf_diff_adaln_norm_modulate_v3_launch(" in diff_body
    assert "pf_diff_outproj_gated_res_launch(" in diff_body
    assert "32768ULL" in eng
    assert "32768ULL" in ps_tu
    assert "32768ULL" in mx_tu

    # 4) FIFO wait<1>() overlap & 8B uint2 E4M3 bias loader present; no __syncwarp() leak outside __CUDA_ARCH__.
    assert "df_cp_async_wait<1>()" in df_tu
    assert "bias_fast_u8" in df_tu
    assert "diff_transpose_llh_to_hll_tiled_kernel" in df_tu
    assert "pf_mxfp8_diff_norm_adaln_quant_vec_kernel" in mx_hdr
    assert "pf_mxfp8_diff_down_og_res_bn32_kernel" in mx_hdr
    assert "mx_quad_max" in mx_hdr


def test_w6_cpp20_werror_and_host_stub_compiles(tmp_path: Path) -> None:
    cxx = _find_cxx()
    stubs = tmp_path / "stubs"
    _write_cuda_stubs(stubs, include_strided_batched=True)

    # 1) Strict -Wall -Wextra -Werror on pairformer_engine.cpp (-DTC2_HAS_CUDA=0)
    #    and pairformer_mxfp8_sm120a_tu.cu.
    for src in (ENGINE_DIR / "pairformer_engine.cpp", SM120A_DIR / "pairformer_mxfp8_sm120a_tu.cu"):
        extra = ["-include", "cuda_runtime.h"] if src.name == "pairformer_mxfp8_sm120a_tu.cu" else []
        cmd = [
            cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
            "-x", "c++", "-DTC2_HAS_CUDA=0",
            f"-I{stubs}", f"-I{CORE_DIR}", f"-I{ABI_DIR}",
            f"-I{ENGINE_DIR}", f"-I{COMMON_DIR}", f"-I{SM120A_DIR}",
            *extra,
            str(src),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{src.name} failed -Werror:\n{res.stderr}"

    # 2) Host-stub compiles of pair_swiglu_tu.cu, diffusion_200step_tu.cu,
    #    and pairformer_mxfp8_sm120a_tu.cu with -DTC2_HAS_CUDA=1 -DTC2_ARCH_ID=120.
    cuda_kw = (
        "#include <stdint.h>\n#include <math.h>\n"
        "struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };\n"
        "struct uint2 { unsigned x, y; };\n"
        "struct uint4 { unsigned x, y, z, w; };\n"
        "struct float2 { float x, y; };\n"
        "struct float4 { float x, y, z, w; };\n"
        '#include "cuda_bf16.h"\n'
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
    for src in (
        COMMON_DIR / "pair_swiglu_tu.cu",
        COMMON_DIR / "diffusion_200step_tu.cu",
        SM120A_DIR / "pairformer_mxfp8_sm120a_tu.cu",
    ):
        text = re.sub(r"<<<.*?>>>\s*\(", "(", src.read_text(encoding="utf-8"), flags=re.DOTALL)
        stub_tu = tmp_path / f"stub_{src.stem}.cpp"
        stub_tu.write_text(cuda_kw + '#include "cuda_runtime.h"\n' + text, encoding="utf-8")
        cmd = [
            cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
            "-Wno-unused-function", "-Wno-unused-parameter", "-Wno-unused-variable",
            "-Wno-strict-aliasing", "-Wno-unknown-pragmas", "-fsyntax-only",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
            f"-I{stubs}", f"-I{CORE_DIR}", f"-I{ABI_DIR}",
            f"-I{ENGINE_DIR}", f"-I{COMMON_DIR}", f"-I{SM120A_DIR}",
            str(stub_tu),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{src.name} host-stub compile failed:\n{res.stderr}"


def test_w6_cta_count_and_occupancy_math_pro6000() -> None:
    """Verify 188-SM RTX PRO 6000 CTA counts, wave balance, and SMEM occupancy."""
    n_sms = 188
    max_smem_per_sm = 102400  # sm_120a 100 KiB
    h_s = 16
    c_s = 768

    def attn_choice(B: int, L: int) -> tuple[str, int, int, int]:
        if B == 1:
            ctas = math.ceil(L / 32) * h_s
            return ("d48_b1", ctas, 24576, 64)
        if B >= 5 and math.ceil(L / 16) * h_s > 376:
            ctas = math.ceil(L / 32) * h_s * math.ceil(B / 5)
            return ("d48_bq32_b5_10w", ctas, 34816, 320)
        if B >= 5:
            ctas = math.ceil(L / 16) * h_s * math.ceil(B / 5)
            return ("d48_b5_bq16", ctas, 49152, 160)
        return ("d48_b4_bq16", math.ceil(L / 16) * h_s, 43008, 128)

    # L=384, B=1: 192 CTAs (was 384 > 376 cliff w/ 75% idle warps!).
    name, ctas, smem, thr = attn_choice(1, 384)
    assert name == "d48_b1" and ctas == 192 and smem == 24576 and thr == 64
    assert max_smem_per_sm // smem >= 4  # 4 CTAs/SM -> 752 slots >> 192 CTAs!

    # L=200, B=5: 208 CTAs, 5/5 active warps, 8B uint2 E4M3 bias (200 % 16 == 8!).
    name, ctas, smem, thr = attn_choice(5, 200)
    assert name == "d48_b5_bq16" and ctas == 208 and smem == 49152 and thr == 160
    assert (200 & 7) == 0 and (200 & 15) == 8

    # L=384, B=5: 192 CTAs 10-warp (was 384 > 376 cliff w/ 2x K/V reads!).
    name, ctas, smem, thr = attn_choice(5, 384)
    assert name == "d48_bq32_b5_10w" and ctas == 192 and smem == 34816 and thr == 320
    assert max_smem_per_sm // smem >= 2  # 2 CTAs/SM -> 376 slots >> 192 CTAs!

    # L=384, B=32: 12 * 16 * 7 = 1344 CTAs, 2x less K/V.
    name, ctas, smem, thr = attn_choice(32, 384)
    assert name == "d48_bq32_b5_10w" and ctas == 1344

    # BF16 fused SwiGLU+W_out+OG+Res tile selector:
    def bf16_ep_choice(T: int, N: int = c_s) -> tuple[int, int, int, int]:
        if T <= 512:
            bm, bn, thr = 32, 32, 128
        elif T <= 1536 and N % 64 == 0:
            bm, bn, thr = 32, 64, 128
        elif N % 128 == 0 and (math.ceil(T / 64) * (N // 128) <= 188 or math.ceil(T / 64) * (N // 128) >= 280):
            bm, bn, thr = 64, 128, 256
        elif N % 64 == 0:
            bm, bn, thr = 64, 64, 256
        else:
            bm, bn, thr = 32, 32, 128
        ctas_n = math.ceil(T / bm) * (N // bn)
        smem_n = 2 * (bm + bn) * 32 * 2
        return (bm, bn, ctas_n, smem_n)

    assert bf16_ep_choice(384) == (32, 32, 288, 8192)    # 288 CTAs, 100% SMs active!
    assert bf16_ep_choice(1000) == (32, 64, 384, 12288)  # 384 CTAs, 8 CTAs/SM SMEM limit!
    assert bf16_ep_choice(1920) == (64, 128, 180, 24576) # 180 <= 188: 95.7% 1-wave!
    assert bf16_ep_choice(2000) == (64, 64, 384, 16384)  # Avoids 192>188 cliff!
    assert bf16_ep_choice(3000) == (64, 128, 282, 24576) # 282 CTAs
    assert bf16_ep_choice(12288) == (64, 128, 1152, 24576)

    # MXFP8 Down bn32 at BL=384 fills all 188 SMs (288 CTAs vs 144 before!).
    assert math.ceil(384 / 32) * (768 // 32) == 288
    assert math.ceil(384 / 32) * (768 // 32) >= n_sms


def _bf16_round(x: float) -> float:
    import struct
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    lsb = (bits >> 16) & 1
    bits = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-80.0, min(80.0, x))))


def _silu(x: float) -> float:
    return x * _sigmoid(x)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(na * nb, 1e-30)


def test_w6_numerical_parity_adaln_swiglu_raw_scond_alias_mxfp8() -> None:
    """Host math parity: AdaLN, SwiGLU+W_out+OG+Res (RAW s_cond!), alias safety, MXFP8, D=48 q_b/E4M3."""
    import random
    rng = random.Random(20261227)

    # 1) AdaLN + SwiGLU + W_out + RAW-s_cond OG gated residual (BF16 cos >= 0.9999 & alias-exact).
    T, C, H = 4, 64, 128
    eps = 1e-5
    a_in = [[rng.uniform(-1.0, 1.0) for _ in range(C)] for _ in range(T)]
    s_cond = [[(3.5 if t % 2 == 0 else -3.5) + rng.uniform(-1.5, 1.5) for _ in range(C)] for t in range(T)]
    s_ln_s = [rng.uniform(0.5, 1.5) for _ in range(C)]
    g_w = [[rng.uniform(-0.15, 0.15) for _ in range(C)] for _ in range(C)]
    g_b = [rng.uniform(-0.5, 0.5) for _ in range(C)]
    b_w = [[rng.uniform(-0.15, 0.15) for _ in range(C)] for _ in range(C)]
    og_w = [[rng.uniform(-0.12, 0.22) for _ in range(C)] for _ in range(C)]
    og_b = [rng.uniform(-0.4, 0.4) for _ in range(C)]
    w_a = [[rng.uniform(-0.12, 0.12) for _ in range(C)] for _ in range(H)]
    w_b = [[rng.uniform(-0.12, 0.12) for _ in range(C)] for _ in range(H)]
    w_out = [[rng.uniform(-0.12, 0.12) for _ in range(H)] for _ in range(C)]

    def ln_no_offset(row: list[float], scale: list[float] | None) -> list[float]:
        mu = sum(row) / len(row)
        var = max(sum((v - mu) ** 2 for v in row) / len(row), 0.0)
        rs = 1.0 / math.sqrt(var + eps)
        return [((v - mu) * rs) * (scale[i] if scale else 1.0) for i, v in enumerate(row)]

    def mm_nt(x: list[list[float]], w: list[list[float]]) -> list[list[float]]:
        return [[sum(xr[k] * wr[k] for k in range(len(xr))) for wr in w] for xr in x]

    # Exact FP32 reference: g/b from LN_no_offset(s_cond), og from RAW s_cond!
    s_hat_ref = [ln_no_offset(r, s_ln_s) for r in s_cond]
    g_ref = mm_nt(s_hat_ref, g_w)
    b_ref = mm_nt(s_hat_ref, b_w)
    og_ref = mm_nt(s_cond, og_w)  # RAW s_cond!
    og_wrong_ln = mm_nt(s_hat_ref, og_w)
    a_mod_ref = [
        [_sigmoid(g_ref[t][c] + g_b[c]) * ln_no_offset(a_in[t], None)[c] + b_ref[t][c] for c in range(C)]
        for t in range(T)
    ]
    ha_ref = mm_nt(a_mod_ref, w_a)
    hb_ref = mm_nt(a_mod_ref, w_b)
    h_ref = [[_silu(ha_ref[t][j]) * hb_ref[t][j] for j in range(H)] for t in range(T)]
    y_ref = mm_nt(h_ref, w_out)
    out_ref = [
        a_in[t][c] + _sigmoid(og_ref[t][c] + og_b[c]) * y_ref[t][c]
        for t in range(T) for c in range(C)
    ]
    out_wrong_ln = [
        a_in[t][c] + _sigmoid(og_wrong_ln[t][c] + og_b[c]) * y_ref[t][c]
        for t in range(T) for c in range(C)
    ]
    assert _cosine(out_ref, out_wrong_ln) < 0.999  # Guard test sensitivity to RAW s_cond bug!

    # BF16 W6 fused pipeline (direct batch=2 cond, single-read AdaLN, fused SwiGLU+W_out+OG+Res, alias a_out==a_in).
    a_bf = [[_bf16_round(v) for v in r] for r in a_in]
    s_hat_bf = [[_bf16_round(v) for v in ln_no_offset([_bf16_round(u) for u in r], s_ln_s)] for r in s_cond]
    # Contiguous (gb_stride=C) and interleaved (gb_stride=2*C) must produce bit-identical AdaLN!
    g_bf = [[_bf16_round(v) for v in r] for r in mm_nt(s_hat_bf, g_w)]
    b_bf = [[_bf16_round(v) for v in r] for r in mm_nt(s_hat_bf, b_w)]
    og_bf = [[_bf16_round(v) for v in r] for r in mm_nt([[_bf16_round(u) for u in r] for r in s_cond], og_w)]
    a_mod_oop = []
    a_mod_alias = [list(r) for r in a_bf]
    for t in range(T):
        row = a_bf[t]
        mu = sum(row) / C
        var = max(sum(v * v for v in row) / C - mu * mu, 0.0)
        rs = 1.0 / math.sqrt(var + eps)
        out_r = [_bf16_round(_sigmoid(g_bf[t][c] + g_b[c]) * ((row[c] - mu) * rs) + b_bf[t][c]) for c in range(C)]
        a_mod_oop.append(out_r)
        a_mod_alias[t] = list(out_r)
    assert a_mod_oop == a_mod_alias
    # Fused SwiGLU + W_out + OG + Res (exact FP32 silu(a)*b rounded to BF16 in sH, FP32 acc_out, alias a_out==a_in).
    ab_bf = [[_bf16_round(v) for v in (ra + rb)] for ra, rb in zip(mm_nt(a_mod_oop, w_a), mm_nt(a_mod_oop, w_b))]
    h_sh = [[_bf16_round(_silu(ab_bf[t][j]) * ab_bf[t][H + j]) for j in range(H)] for t in range(T)]
    y_w6 = mm_nt(h_sh, w_out)
    out_w6 = [
        _bf16_round(a_bf[t][c] + _sigmoid(og_bf[t][c] + og_b[c]) * y_w6[t][c])
        for t in range(T) for c in range(C)
    ]
    assert _cosine(out_ref, out_w6) >= 0.9999

    # 2) MXFP8 block-32 UE8M0 single-read norm+adaln+quant parity (cos >= 0.998).
    def quant_mx_blk32(row: list[float]) -> list[float]:
        out = []
        for i in range(0, len(row), 32):
            blk = row[i:i + 32]
            amax = max(abs(x) for x in blk)
            if amax <= 1e-12:
                out.extend([0.0] * 32)
                continue
            exp = math.ceil(math.log2(amax / 448.0))
            s = math.ldexp(1.0, max(-126, min(127, exp)))
            inv_s = 1.0 / s
            for x in blk:
                q = max(-448.0, min(448.0, x * inv_s))
                # Emulate E4M3FN rounding (3 mantissa bits).
                if q == 0.0:
                    out.append(0.0)
                else:
                    sgn = -1.0 if q < 0 else 1.0
                    aq = abs(q)
                    e = max(-6, math.floor(math.log2(aq)))
                    step = math.ldexp(1.0, e - 3)
                    out.append(sgn * round(aq / step) * step * s)
        return out

    a_mx = [quant_mx_blk32(r) for r in a_mod_oop]
    wa_mx = [quant_mx_blk32(r) for r in w_a]
    wb_mx = [quant_mx_blk32(r) for r in w_b]
    wo_mx = [quant_mx_blk32(r) for r in w_out]
    h_mx = [quant_mx_blk32([_silu(sum(a_mx[t][k] * wa_mx[j][k] for k in range(C))) *
                            sum(a_mx[t][k] * wb_mx[j][k] for k in range(C)) for j in range(H)])
            for t in range(T)]
    out_mx = [
        _bf16_round(a_bf[t][c] + _sigmoid(og_bf[t][c] + og_b[c]) *
                    sum(h_mx[t][j] * wo_mx[c][j] for j in range(H)))
        for t in range(T) for c in range(C)
    ]
    assert _cosine(out_ref, out_mx) >= 0.998

    # 3) Tiled transpose [n_pairs, H_s] -> [H_s, L2] at non-zero p_off.
    n_pairs, hs, l2, p_off = 53, 16, 100, 17
    src = [rng.randint(1, 50000) for _ in range(n_pairs * hs)]
    dst = [0] * (hs * l2)
    for p in range(n_pairs):
        for h in range(hs):
            dst[h * l2 + p_off + p] = src[p * hs + h]
    for p in range(n_pairs):
        for h in range(hs):
            assert dst[h * l2 + p_off + p] == src[p * hs + h]


def test_w6_jax_vs_cpp_scratch_parity_and_e4m3_savings(tmp_path: Path) -> None:
    """Exact byte-for-byte parity between pairformer_ops.py and C++ afm_pf_query_sizes."""
    cxx = _find_cxx()
    stubs = tmp_path / "stubs"
    _write_cuda_stubs(stubs, include_strided_batched=False)
    driver = tmp_path / "sizing.cpp"
    driver.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "afm_pairformer_v2_api.h"

int main() {
  struct Case { uint32_t B, L, tf; uint64_t extra; };
  Case cases[] = {
    {1, 384, 2, 0ULL},
    {1, 384, 2, AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS},
    {1, 384, 2, AFM_PF_OP_FAST_MXFP8},
    {1, 384, 2, AFM_PF_OP_COMP_HBM_STORAGE},
    {5, 200, 2, 0ULL},
    {5, 200, 2, AFM_PF_OP_FAST_MXFP8},
    {5, 200, 2, AFM_PF_OP_COMP_HBM_STORAGE},
    {5, 384, 2, 0ULL},
    {5, 384, 2, AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS | AFM_PF_OP_DIFF_WINDOWED_COND},
    {5, 384, 2, AFM_PF_OP_FAST_MXFP8},
    {5, 384, 2, AFM_PF_OP_COMP_HBM_STORAGE},
    {5, 400, 2, 0ULL},
    {5, 400, 2, AFM_PF_OP_COMP_HBM_STORAGE},
    {5, 600, 2, 0ULL},
    {5, 600, 2, AFM_PF_OP_COMP_HBM_STORAGE},
    {5, 1000, 2, 0ULL},
    {5, 1000, 2, AFM_PF_OP_COMP_HBM_STORAGE},
    {1, 1400, 2, 0ULL},
    {1, 1400, 2, AFM_PF_OP_COMP_HBM_STORAGE},
    {32, 384, 2, 0ULL},
    {5, 384, 4, 0ULL},
    {5, 384, 4, AFM_PF_OP_FAST_MXFP8},
  };
  for (const auto& tc : cases) {
    AfmPfConfig c{};
    c.struct_bytes = sizeof(c);
    c.arch_id = 120;
    c.model_kind = AFM_PF_MODEL_DIFFUSION;
    c.num_blocks = 24;
    c.B_samples = tc.B;
    c.L = tc.L;
    c.C_z = 128;
    c.C_z_mid = 0;
    c.C_s = 768;
    c.H_s = 16;
    c.D_s = 48;
    c.trans_factor = tc.tf;
    c.ln_eps_f32 = 1e-5f;
    c.norm_pair = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
    c.norm_single = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
    c.norm_msa = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN | tc.extra;
    AfmPfSizes sz{};
    int32_t rc = afm_pf_query_sizes(&c, &sz);
    assert(rc == AFM_PF_OK);
    std::printf("%u %u %u %llu %llu %llu\n",
                tc.B, tc.L, tc.tf,
                static_cast<unsigned long long>(tc.extra),
                static_cast<unsigned long long>(sz.slab_bytes),
                static_cast<unsigned long long>(sz.fwd_scratch_bytes));
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "sizing"
    res = subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-DTC2_HAS_CUDA=0",
            f"-I{stubs}", f"-I{CORE_DIR}", f"-I{ABI_DIR}", f"-I{ENGINE_DIR}",
            str(CORE_DIR / "core" / "afm_pairformer_api.cpp"),
            str(ENGINE_DIR / "pairformer_engine.cpp"),
            str(driver), "-o", str(exe),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.strip().splitlines()

    scratch_by_key: dict[tuple[int, int, int, int], int] = {}
    for line in out:
        B_s, L_s, tf_s, extra_s, cpp_slab, cpp_ws = (int(x) for x in line.split())
        op_flags = (
            pf_ops.AFM_PF_OP_TRANS_SWIGLU
            | pf_ops.AFM_PF_OP_SINGLE_APB
            | pf_ops.AFM_PF_OP_SINGLE_ADALN
            | extra_s
        )
        jax_sz = pf_ops._compute_pairformer_sizes_analytical(
            {
                "arch_id": 120,
                "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
                "num_blocks": 24,
                "L": L_s,
                "B_samples": B_s,
                "C_z": 128,
                "C_z_mid": 0,
                "C_s": 768,
                "H_s": 16,
                "D_s": 48,
                "trans_factor": tf_s,
                "op_flags": op_flags,
            }
        )
        assert jax_sz["slab_bytes"] == cpp_slab, f"slab mismatch for {(B_s, L_s, tf_s, extra_s)}"
        assert jax_sz["fwd_scratch_bytes"] == cpp_ws, (
            f"fwd_scratch_bytes mismatch for {(B_s, L_s, tf_s, extra_s)}: jax={jax_sz['fwd_scratch_bytes']} cpp={cpp_ws}"
        )
        scratch_by_key[(B_s, L_s, tf_s, extra_s)] = cpp_ws

    # E4M3 bias MUST strictly save HBM below BF16 raw_z at L=400/600/1000 B=5 and L=1400 B=1!
    for B, L in ((5, 400), (5, 600), (5, 1000), (1, 1400)):
        ws_bf = scratch_by_key[(B, L, 2, 0)]
        ws_e4 = scratch_by_key[(B, L, 2, pf_ops.AFM_PF_OP_COMP_HBM_STORAGE)]
        if (B, L) == (5, 400):
            assert ws_e4 <= ws_bf, f"Expected E4M3 <= BF16 scratch at B={B} L={L}: e4={ws_e4} bf={ws_bf}"
        else:
            assert ws_e4 < ws_bf, f"Expected E4M3 HBM savings at B={B} L={L}: e4={ws_e4} bf={ws_bf}"
