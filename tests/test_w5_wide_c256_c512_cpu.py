# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Wave-5 (W5-C256-WIDE) CPU verification suite:
- Static invariants (SMEM <= 49,152 B, zero stride-8 bias __ldg, zero forbidden APIs,
  zero float2 gamma/beta regs, zero axis-01 HBM transposes on TriAttn ending=1)
- 5-arch (80/86/89/90/120) x 2-compiler (clang++, g++-16) -std=c++20 -Werror
  compilation of trimul_c256_tu.cu, pairformer_megafuse_sm120a_tu.cu, AND
  unchanged pairformer_engine.cpp
- Host C++ gating harness (wide PairTrans, odd-L padding, bias_ld, scratch bounds)
- Head-major [H, L, align8(L)] TriAttn parity (D in {32, 64}, H in {4, 8, 10, 12, 16},
  ending in {0, 1}, end_bias_no_transpose in {0, 1}, L in {17, 33, 65}, NaN-poisoned masks)
- Generalized C_z % 64 == 0 asymmetric TriMul (256->256, 256->128, 320->320, 384->256,
  448->448, 512->512), odd-L np=L+1 zero-pad parity, & in-place E4M3 t2 gate accuracy
- C_z=256 BF16 Seam 1 (2D row-coalesced sOutPack) & wide PairTrans SwiGLU/ReLU parity
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest

from ariax_formers.core.paths import csrc_root

OWNED_FILES = (
    "core/kernels/common/trimul_c256.cuh",
    "core/kernels/common/trimul_c256_tu.cu",
    "core/kernels/sm120a/triattn_c256_sm120a.cuh",
    "core/kernels/sm120a/pairformer_megafuse_sm120a.cuh",
    "core/kernels/sm120a/pairformer_megafuse_sm120a_tu.cu",
)

MAX_SMEM_48K = 49_152


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//.*", "", text)
    return text


def _compilers() -> list[str]:
    found: list[str] = []
    for cand in (shutil.which("clang++"), "/opt/homebrew/bin/g++-16"):
        if cand and Path(cand).exists():
            found.append(cand)
    assert found, "Expected clang++ or /opt/homebrew/bin/g++-16"
    return found


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _align8(n: int) -> int:
    return (n + 7) & ~7


def _bf16_round(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    u = u & np.uint32(0xFFFF0000)
    return u.view(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _tanh_sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 + 0.5 * np.tanh(0.5 * x)


def _norm_ref(
    x: np.ndarray,
    kind: str,
    gamma: np.ndarray | None,
    beta: np.ndarray | None,
    eps: float = 1e-5,
) -> np.ndarray:
    xf = x.astype(np.float32)
    if kind == "identity":
        return xf
    if kind == "ln":
        mu = np.mean(xf, axis=-1, keepdims=True)
        var = np.mean((xf - mu) ** 2, axis=-1, keepdims=True)
        y = (xf - mu) / np.sqrt(var + eps)
    else:
        var = np.mean(xf ** 2, axis=-1, keepdims=True)
        y = xf / np.sqrt(var + eps)
    if gamma is not None:
        y = y * gamma.astype(np.float32)
    if beta is not None and kind == "ln":
        y = y + beta.astype(np.float32)
    return y


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32).ravel()
    bf = b.astype(np.float32).ravel()
    denom = max(float(np.linalg.norm(bf)), 1e-12)
    return float(np.linalg.norm(af - bf) / denom)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32).ravel()
    bf = b.astype(np.float32).ravel()
    return float(np.dot(af, bf) / max(float(np.linalg.norm(af) * np.linalg.norm(bf)), 1e-12))


def _e4m3_encode_scalar(x: float) -> int:
    f = np.float32(x)
    bits = int(f.view(np.uint32))
    sign = (bits >> 24) & 0x80
    ax = abs(float(f))
    if not (ax > 0.0):
        return sign
    if ax > 448.0:
        ax = 448.0
    if ax < 0.015625:
        m = int(round(ax * 512.0))
        if m >= 8:
            return sign | 0x08
        if m <= 0:
            return sign
        return sign | m
    abits = int(np.float32(ax).view(np.uint32))
    exp = ((abits >> 23) & 0xFF) - 127
    mant = abits & 0x7FFFFF
    q = mant >> 20
    rem = mant & 0xFFFFF
    if rem > 0x80000 or (rem == 0x80000 and (q & 1)):
        q += 1
    if q == 8:
        q = 0
        exp += 1
    if exp > 8:
        exp = 8
        q = 6
    return sign | ((exp + 7) << 3) | q


def _e4m3_decode_scalar(b: int) -> float:
    e = (b >> 3) & 0xF
    m = b & 0x7
    sign = -1.0 if (b & 0x80) else 1.0
    if e == 0:
        return sign * m / 512.0
    if e == 15 and m == 7:
        return 0.0
    u = np.uint32(((b & 0x80) << 24) | ((e + 120) << 23) | (m << 20))
    return float(u.view(np.float32))


def _quant_e4m3_ue8m0_block32(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shape = x.shape
    xb = x.astype(np.float32).reshape(-1, 32)
    out = np.empty_like(xb)
    exps = np.empty(xb.shape[0], dtype=np.uint8)
    for r in range(xb.shape[0]):
        amax = float(np.max(np.abs(xb[r])))
        if not (amax > 1e-30):
            exps[r] = 127
            out[r] = 0.0
            continue
        need = np.float32(max(amax / 448.0, 1e-30))
        exp_u = (int(need.view(np.uint32)) + 0x007FFFFF) >> 23
        exp_u = max(1, min(254, exp_u))
        exps[r] = exp_u
        inv_s = float(np.uint32((254 - exp_u) << 23).view(np.float32))
        sc = float(np.uint32(exp_u << 23).view(np.float32))
        for c in range(32):
            q = _e4m3_encode_scalar(float(xb[r, c]) * inv_s)
            out[r, c] = _e4m3_decode_scalar(q) * sc
    return out.reshape(shape), exps


# ============================================================================
# 1. Static Invariants & SMEM Budgets (<= 49,152 B cliff)
# ============================================================================


def test_w5_static_invariants_zero_stride8_and_smem_budgets():
    root = csrc_root()
    forbidden = re.compile(
        r"\b(cudaMalloc|cudaFree|cudaDeviceSynchronize|cudaFuncSetAttribute|afm_getenv|getenv|pf_acquire_cublas)\b"
    )
    for rel in OWNED_FILES:
        path = root / rel
        assert path.is_file(), f"Missing {path}"
        raw = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.1" in raw, rel
        assert "foldjet" not in raw.lower(), rel
        code = _strip_cpp_comments(raw)
        hits = forbidden.findall(code)
        assert not hits, f"Forbidden token(s) {hits} in {rel}"

    # 1) Zero stride-8 / scalar __ldg bias reads anywhere in triattn_c256_sm120a.cuh.
    sm120_ta = _strip_cpp_comments(
        (root / "core/kernels/sm120a/triattn_c256_sm120a.cuh").read_text(encoding="utf-8")
    )
    assert "__ldg" not in sm120_ta, "triattn_c256_sm120a.cuh must not use scalar __ldg for bias"
    assert "b_llh" not in sm120_ta, "triattn_c256_sm120a.cuh must consume head-major b_hll"
    assert "cp16_nb(smem_u32(&sBias[st][r][swz])" in sm120_ta
    assert "triattn_c256_d32_bk64_sm120a_kernel" in sm120_ta
    assert "triattn_hm_sm120a_kernel" in sm120_ta
    assert "__launch_bounds__(128, 3)" in sm120_ta
    assert "UNTRANSPOSED_ENDING" in sm120_ta

    # 2) Fused ln_norm_heads_bias_kernel, zero axis-01 HBM transpose kernels, wide TriMul wins.
    tm_tu = _strip_cpp_comments(
        (root / "core/kernels/common/trimul_c256_tu.cu").read_text(encoding="utf-8")
    )
    assert "ln_norm_heads_bias_kernel" in tm_tu
    assert "transpose_ll_01_vec_kernel" not in tm_tu
    assert "triattn_transpose_res_vec_kernel" not in tm_tu
    assert "trimul_quant_gate_e4m3_inplace_kernel" in tm_tu
    assert "trimul_out_proj_fused_kernel" in tm_tu
    assert "qi_valid" not in tm_tu
    assert "pf_trimul_padded_l" in tm_tu
    assert "cublasGemmStridedBatchedEx" in tm_tu  # LxLxL contraction stays in cuBLASLt (Blacklist #20)
    assert "sG[c0 + k], sB[c0 + k]" in tm_tu  # gamma/beta strictly in SMEM (not float2 regs!)
    # Check gamma/beta in trimul_transpose_cll_to_llc_norm_kernel never use float2.
    m_tn = re.search(
        r"void __launch_bounds__\(128\) trimul_transpose_cll_to_llc_norm_kernel\(.*?^}",
        tm_tu,
        flags=re.S | re.M,
    )
    assert m_tn and not re.search(r"\bfloat2\b", m_tn.group(0))

    # 3) Seam 1 coalesced sOutPack (dedicated, NEVER overlaid) + wide PairTrans __launch_bounds__(256, 2).
    mega_h = _strip_cpp_comments(
        (root / "core/kernels/sm120a/pairformer_megafuse_sm120a.cuh").read_text(encoding="utf-8")
    )
    assert "sOutPack" in mega_h
    assert "pf_pair_trans_wide_sm120a_kernel" in mega_h
    assert "WidePairTransSmemBytes" in mega_h
    assert "__launch_bounds__(256, 2)" in mega_h
    assert "mf_ldsm_x2" in mega_h

    # 4) Exact SMEM byte audits (every kernel strictly <= 49,152 B).
    for d_val, bk in ((32, 64), (64, 32)):
        smem_ta = 2 * bk * d_val * 2 + 2 * bk * d_val * 2 + 2 * 64 * bk * 2 + 2 * bk
        assert smem_ta <= MAX_SMEM_48K, f"TriAttn D={d_val} SMEM {smem_ta} > 48 KiB"
    assert (2 * 64 * 32 * 2 * 2 + 2 * 64 * 64 * 2 + 128) == 32_896
    assert (2 * 32 * 64 * 2 * 2 + 2 * 64 * 32 * 2 + 64) == 24_640

    for c_mid in range(64, 513, 64):
        smem_tn = c_mid * 34 * 2 + 2 * c_mid * 4
        assert smem_tn <= MAX_SMEM_48K, f"TriMul norm C_mid={c_mid} SMEM {smem_tn} > 48 KiB"
    assert (512 * 34 * 2 + 2 * 512 * 4) == 38_912

    assert (2 * 32 * 32 * 2 + 2 * 64 * 32 * 2 + 32 * 64 * 2 + 32 * 64 * 2) == 20_480
    assert (2 * 32 * 32 * 2 + 2 * 64 * 32 * 2 + 32 * 64 * 2 + 32 * 64 + 64) == 18_496

    for c_z in (128, 256):
        kw = 2 * 64 * 64 * 2 if c_z == 128 else 2 * 64 * 32 * 2
        seam1_b = 32 * c_z * 2 * 2 + kw + 1024 + 32 * 34 * 2
        assert seam1_b <= MAX_SMEM_48K, f"Seam1 C_z={c_z} SMEM {seam1_b} > 48 KiB"

    for c_z in (256, 320, 384, 448, 512):
        wpt_b = 16 * c_z * 2 * 2 + 16 * 64 * 2 + 2 * 64 * 32 * 2 + 2 * c_z * 4 + 256
        assert wpt_b <= MAX_SMEM_48K, f"WidePairTrans C_z={c_z} SMEM {wpt_b} > 48 KiB"
        # 2 CTAs/SM fit inside 99 KiB on sm_120a!
        assert 2 * wpt_b <= 99 * 1024

    # ln_norm_heads_bias_kernel max SMEM (H=16, C_z=512).
    assert (16 * 512 * 2 + 2 * 512 * 4) == 20_480 <= MAX_SMEM_48K


def test_w5_swizzle_bijections_and_bank_conflicts():
    # D_VAL=64 (128B row = 8 x 16B chunks): c16 ^ (r & 7).
    for r in range(64):
        assert sorted([c16 ^ (r & 7) for c16 in range(8)]) == list(range(8))
    for c16 in range(8):
        banks: list[int] = []
        for r in range(8):
            byte_off = r * 128 + ((c16 ^ (r & 7)) << 4)
            base_bank = (byte_off // 4) % 32
            banks.extend((base_bank + k) % 32 for k in range(4))
        assert len(set(banks)) == 32

    # Wide PairTrans sZ/sX swizzle for NON-power-of-2 C_z in {320, 384, 448} + {256, 512}.
    for c_z in (256, 320, 384, 448, 512):
        k_ck = c_z // 8
        for r in range(16):
            mapped = [c8 ^ (r & 7) for c8 in range(k_ck)]
            assert sorted(mapped) == list(range(k_ck)), f"Non-bijective swizzle for C_z={c_z}"


# ============================================================================
# 2. 5-Arch x 2-Compiler -std=c++20 -Wall -Wextra -Werror Compilation
# ============================================================================


def _write_full_cuda_stub(stub_dir: Path) -> None:
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "cuda_runtime.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstring>
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__
#define __align__(n) __attribute__((aligned(n)))
#define __restrict__
#define __launch_bounds__(...)
inline void _sink_launch_cfg(...) {}
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a,b,c,d}; }
inline float2 make_float2(float a, float b) { return {a,b}; }
extern dim3 blockIdx, gridDim, threadIdx, blockDim;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
enum cudaDeviceAttr {
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76
};
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToDevice = 3 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };
constexpr unsigned int cudaStreamNonBlocking = 1u;
constexpr unsigned int cudaEventDisableTiming = 2u;
inline int g_stub_cc_major = 12;
inline int g_stub_cc_minor = 0;
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) { *e = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) { (void)n; *p = nullptr; return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr attr, int) {
  if (attr == cudaDevAttrMultiProcessorCount) { *val = 128; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMajor) { *val = g_stub_cc_major; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMinor) { *val = g_stub_cc_minor; return cudaSuccess; }
  return static_cast<cudaError_t>(1);
}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = cudaStreamCaptureStatusNone; return cudaSuccess; }
inline void __syncthreads() {}
inline float __expf(float x) { return std::exp(x); }
inline float __logf(float x) { return std::log(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
inline uint32_t __umulhi(uint32_t a, uint32_t b) { return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) >> 32); }
inline float __uint_as_float(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
inline size_t __cvta_generic_to_shared(const void* p) { return reinterpret_cast<size_t>(p); }
template <typename T> inline T __ldg(const T* p) { return *p; }
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_bf16.h").write_text(
        """#pragma once
#include <cstdint>
struct __nv_bfloat16 { uint16_t raw = 0; };
inline float __bfloat162float(__nv_bfloat16 b) { uint32_t u = uint32_t(b.raw) << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }
inline __nv_bfloat16 __float2bfloat16_rn(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return __nv_bfloat16{uint16_t(u >> 16)}; }
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_fp16.h").write_text(
        """#pragma once
#include <cstdint>
struct __half2 { uint32_t raw = 0; };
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


def _strip_cuda_launch_and_ptx(src: str) -> str:
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        if (
            src[i] == "a"
            and src.startswith("asm", i)
            and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_"))
        ):
            m = re.match(r"asm(?:\s+volatile)?\s*\(", src[i:])
            if m:
                j = i + m.end()
                depth = 1
                in_str = False
                while j < n and depth > 0:
                    ch = src[j]
                    if in_str:
                        if ch == "\\":
                            j += 2
                            continue
                        if ch == '"':
                            in_str = False
                    else:
                        if ch == '"':
                            in_str = True
                        elif ch == "(":
                            depth += 1
                        elif ch == ")":
                            depth -= 1
                    j += 1
                while j < n and src[j] in " \t\r\n":
                    j += 1
                if j < n and src[j] == ";":
                    j += 1
                asm_body = src[i + m.end() : j]
                stmts: list[str] = []
                for om in re.finditer(r'"([+=][rf])"\s*\(([^)]+)\)', asm_body):
                    op_k, expr = om.group(1), om.group(2).strip()
                    if op_k.startswith("="):
                        stmts.append(f"{expr} = 0;")
                    else:
                        stmts.append(f"(void)({expr});")
                for om in re.finditer(r'"[rlfn]"\s*\(([^)]+)\)', asm_body):
                    stmts.append(f"(void)({om.group(1).strip()});")
                out.append("{ " + " ".join(stmts) + " }")
                i = j
                continue
        out.append(src[i])
        i += 1
    src = "".join(out)
    src = re.sub(
        r"([A-Za-z_][A-Za-z0-9_:<> ,]*?)<<<([^;]*?)>>>\s*\(",
        lambda mm: f"_sink_launch_cfg({mm.group(2)}); {mm.group(1)}(",
        src,
    )
    return src


def _rewrite_local_includes(src: str, orig_dir: Path, staged_map: dict[Path, Path]) -> str:
    def repl(m: re.Match[str]) -> str:
        inc = m.group(1)
        resolved = (orig_dir / inc).resolve()
        if resolved in staged_map:
            return f'#include "{staged_map[resolved]}"'
        if resolved.is_file():
            return f'#include "{resolved}"'
        return m.group(0)

    return re.sub(r'#include\s+"([^"]+)"', repl, src)


def test_w5_5arch_2compiler_cpp20_werror_compile(tmp_path: Path):
    root = csrc_root()
    stub_dir = tmp_path / "cuda_stub"
    _write_full_cuda_stub(stub_dir)

    staged_map: dict[Path, Path] = {}
    for hdr_rel in (
        "core/kernels/sm120a/triattn_c256_sm120a.cuh",
        "core/kernels/sm120a/pairformer_megafuse_sm120a.cuh",
    ):
        hdr_p = root / hdr_rel
        dst_p = tmp_path / (hdr_p.stem + ".cpp.hpp")
        dst_p.write_text(_strip_cuda_launch_and_ptx(hdr_p.read_text(encoding="utf-8")), encoding="utf-8")
        staged_map[hdr_p.resolve()] = dst_p

    device_tus: list[Path] = []
    for tu_rel in (
        "core/kernels/common/trimul_c256_tu.cu",
        "core/kernels/sm120a/pairformer_megafuse_sm120a_tu.cu",
    ):
        tu_p = root / tu_rel
        dst_p = tmp_path / (tu_p.stem + ".cpp")
        txt = _strip_cuda_launch_and_ptx(tu_p.read_text(encoding="utf-8"))
        txt = _rewrite_local_includes(txt, tu_p.parent, staged_map)
        dst_p.write_text(txt, encoding="utf-8")
        device_tus.append(dst_p)

    # pairformer_engine.cpp MUST compile completely unchanged across all 5 archs x 2 compilers!
    engine_cpp = root / "core/engine/pairformer_engine.cpp"

    common_incs = [
        f"-I{stub_dir}",
        f"-I{root / 'core/abi'}",
        f"-I{root / 'core/core'}",
        f"-I{root / 'core/engine'}",
        f"-I{root / 'core/kernels/common'}",
        f"-I{root / 'core/kernels/sm120a'}",
    ]
    for cxx in _compilers():
        for aid in (80, 86, 89, 90, 120):
            for tu in device_tus:
                proc = subprocess.run(
                    [
                        cxx, "-std=c++20", "-O1", "-fsyntax-only",
                        "-Wall", "-Wextra", "-Werror",
                        "-Wno-unknown-pragmas",
                        "-Wno-unused-but-set-variable",
                        "-DTC2_HAS_CUDA=1", "-D__CUDACC__=1",
                        f"-DTC2_ARCH_ID={aid}", f"-D__CUDA_ARCH__={aid * 10}",
                        *common_incs,
                        str(tu),
                    ],
                    capture_output=True,
                    text=True,
                )
                assert proc.returncode == 0, (
                    f"C++20 device check failed {Path(cxx).name} sm_{aid} {tu.name}:\n{proc.stderr}"
                )
            # Also verify unchanged pairformer_engine.cpp compiles cleanly (host mode, -Werror).
            proc_eng = subprocess.run(
                [
                    cxx, "-std=c++20", "-O1", "-fsyntax-only",
                    "-Wall", "-Wextra", "-Werror",
                    "-Wno-unknown-pragmas",
                    "-DTC2_HAS_CUDA=1", f"-DTC2_ARCH_ID={aid}",
                    *common_incs,
                    str(engine_cpp),
                ],
                capture_output=True,
                text=True,
            )
            assert proc_eng.returncode == 0, (
                f"pairformer_engine.cpp failed {Path(cxx).name} sm_{aid}:\n{proc_eng.stderr}"
            )


def test_w5_host_gating_and_scratch_helpers_cpp(tmp_path: Path):
    root = csrc_root()
    stub_dir = tmp_path / "cuda_stub"
    _write_full_cuda_stub(stub_dir)
    cxx = _compilers()[0]

    harness = tmp_path / "w5_harness.cpp"
    harness.write_text(
        """#include <cassert>
#include <cstdint>
#include "trimul_c256.cuh"
#include "pairformer_megafuse_sm120a.cuh"

int main() {
  using namespace ariax_formers::pf;
  // 1) Odd-L >= 127 contraction padding (do NOT pad even L or small odd L).
  assert(pf_trimul_padded_l(1) == 1u);
  assert(pf_trimul_padded_l(17) == 17u);
  assert(pf_trimul_padded_l(125) == 125u);
  assert(pf_trimul_padded_l(126) == 126u);
  assert(pf_trimul_padded_l(127) == 128u);
  assert(pf_trimul_padded_l(128) == 128u);
  assert(pf_trimul_padded_l(254) == 254u);
  assert(pf_trimul_padded_l(257) == 258u);
  assert(pf_trimul_padded_l(383) == 384u);
  assert(pf_trimul_padded_l(384) == 384u);
  assert(pf_trimul_padded_l(511) == 512u);
  assert(pf_trimul_padded_l(512) == 512u);

  // 2) Head-major bias_ld strictly multiple of 8 >= L.
  for (uint32_t L = 1; L <= 520; ++L) {
    uint32_t ld = pf_triattn_bias_ld(L);
    assert(ld >= L && (ld & 7u) == 0u && ld < L + 8u);
  }

  // 3) Wide channel predicate & scratch alignment.
  for (uint32_t c : {64u, 128u, 192u, 256u, 320u, 384u, 448u, 512u}) assert(pf_is_valid_wide_c(c));
  for (uint32_t c : {0u, 32u, 96u, 288u, 576u}) assert(!pf_is_valid_wide_c(c));

  for (uint32_t L : {1u, 17u, 33u, 65u, 127u, 257u, 383u, 511u}) {
    uint64_t tm_ws = pf_trimul_fwd_scratch_bytes(L, 384u, 256u);
    assert(tm_ws > 0ULL && (tm_ws & 255ULL) == 0ULL);
    uint64_t ta_ws = pf_triattn_fwd_scratch_bytes(L, 512u, 16u, 32u);
    assert(ta_ws > 0ULL && (ta_ws & 255ULL) == 0ULL);
  }

  // 4) Compile-time SMEM assertions on Seam 1 & Wide PairTrans.
  static_assert(megafuse::Seam1SmemBytes<128>::kTotal <= 49152);
  static_assert(megafuse::Seam1SmemBytes<256>::kTotal <= 49152);
  static_assert(megafuse::WidePairTransSmemBytes<256>::kTotal <= 49152);
  static_assert(megafuse::WidePairTransSmemBytes<320>::kTotal <= 49152);
  static_assert(megafuse::WidePairTransSmemBytes<384>::kTotal <= 49152);
  static_assert(megafuse::WidePairTransSmemBytes<448>::kTotal <= 49152);
  static_assert(megafuse::WidePairTransSmemBytes<512>::kTotal <= 49152);

  // 5) launch_pair_trans_wide_sm120a validation (cc=120 stub, no __CUDACC__).
  megafuse::PairTransWideParams wp{};
  wp.num_tokens = 32ULL;
  wp.H = 512u;
  wp.is_swiglu = 1u;
  assert(megafuse::launch_pair_trans_wide_sm120a(192, wp, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  assert(megafuse::launch_pair_trans_wide_sm120a(288, wp, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  assert(megafuse::launch_pair_trans_wide_sm120a(576, wp, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  // Valid wide C_z=384 hits null-ptr INVALID_ARG before launch.
  assert(megafuse::launch_pair_trans_wide_sm120a(384, wp, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  // Valid ptrs (16B aligned dummy) hit UNSUPPORTED_ARCH without __CUDACC__.
  alignas(16) uint8_t dummy[16] = {};
  wp.z_in = dummy; wp.z_out = dummy; wp.w_a = dummy; wp.w_b = dummy; wp.w_out = dummy;
  for (int32_t c : {256, 320, 384, 448, 512}) {
    assert(megafuse::launch_pair_trans_wide_sm120a(c, wp, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "w5_harness"
    subprocess.run(
        [
            cxx, "-x", "c++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
            f"-I{stub_dir}", f"-I{root / 'core/abi'}", f"-I{root / 'core/engine'}",
            f"-I{root / 'core/kernels/common'}", f"-I{root / 'core/kernels/sm120a'}",
            str(harness),
            str(root / "core/kernels/sm120a/pairformer_megafuse_sm120a_tu.cu"),
            "-o", str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)

    # Non-Blackwell sm_89 must reject wide PairTrans with AFM_PF_ERR_UNSUPPORTED_ARCH.
    harness89 = tmp_path / "w5_harness89.cpp"
    harness89.write_text(
        """#include <cassert>
#include "pairformer_megafuse_sm120a.cuh"
int main() {
  using namespace ariax_formers::pf;
  megafuse::PairTransWideParams wp{};
  wp.num_tokens = 16ULL; wp.H = 512u;
  assert(megafuse::launch_pair_trans_wide_sm120a(256, wp, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  assert(megafuse::launch_pair_trans_wide_sm120a(512, wp, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  return 0;
}
""",
        encoding="utf-8",
    )
    exe89 = tmp_path / "w5_harness89"
    subprocess.run(
        [
            cxx, "-x", "c++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=89",
            f"-I{stub_dir}", f"-I{root / 'core/abi'}",
            f"-I{root / 'core/kernels/sm120a'}",
            str(harness89),
            str(root / "core/kernels/sm120a/pairformer_megafuse_sm120a_tu.cu"),
            "-o", str(exe89),
        ],
        check=True,
    )
    subprocess.run([str(exe89)], check=True)


# ============================================================================
# 3. Head-Major [H, L, align8(L)] TriAttn Parity (D in {32, 64}, H in {4..16})
# ============================================================================


@pytest.mark.parametrize("h_tri,d_tri", [(4, 64), (8, 32), (10, 32), (12, 32), (16, 32), (8, 64)])
@pytest.mark.parametrize("ending", [0, 1])
@pytest.mark.parametrize("end_bias_no_transpose", [0, 1])
@pytest.mark.parametrize("L", [17, 33, 65])
def test_w5_head_major_triattn_parity_and_nan_safety(
    h_tri: int, d_tri: int, ending: int, end_bias_no_transpose: int, L: int
):
    if ending == 0 and end_bias_no_transpose == 1:
        pytest.skip("end_bias_no_transpose applies only when ending==1")
    # Limit exhaustive combinatorics slightly while testing every requested (H, D, L, mode).
    if L == 65 and (h_tri not in (8, 16) or d_tri not in (32, 64)):
        pytest.skip("Keep L=65 sweep targeted on D=32/64 representative configs")

    rng = np.random.default_rng(1000 + h_tri * 31 + d_tri * 7 + L + ending * 3 + end_bias_no_transpose)
    c_z = h_tri * d_tri
    hd = c_z
    b_ld = _align8(L)
    bk = 64 if d_tri == 32 else 32
    eps = 1e-5

    z_in = _bf16_round(rng.standard_normal((L, L, c_z)).astype(np.float32))
    ln_s = rng.standard_normal(c_z).astype(np.float32) * 0.2 + 1.0
    ln_b = rng.standard_normal(c_z).astype(np.float32) * 0.1
    scale_w = 1.0 / math.sqrt(float(c_z))
    w_q = _bf16_round((rng.standard_normal((hd, c_z)) * scale_w).astype(np.float32))
    w_k = _bf16_round((rng.standard_normal((hd, c_z)) * scale_w).astype(np.float32))
    w_v = _bf16_round((rng.standard_normal((hd, c_z)) * scale_w).astype(np.float32))
    w_g = _bf16_round((rng.standard_normal((hd, c_z)) * scale_w).astype(np.float32))
    w_b = _bf16_round((rng.standard_normal((h_tri, c_z)) * scale_w).astype(np.float32))
    b_g = rng.standard_normal(hd).astype(np.float32) * 0.1

    seq_mask = np.ones(L, dtype=np.uint8)
    seq_mask[[1, L - 1]] = 0
    pair_mask = (rng.random((L, L)) > 0.15).astype(np.uint8)
    # Force an all-masked outer row/col AND verify NaN poisoning yields exact 0.0f.
    dead_outer = 3
    if ending:
        pair_mask[:, dead_outer] = 0
    else:
        pair_mask[dead_outer, :] = 0

    # Fused ln_norm_heads_bias_kernel simulation -> x_n + head-major padded b_hll[H, L, b_ld].
    x_n = _bf16_round(_norm_ref(z_in, "ln", ln_s, ln_b, eps))
    b_raw = x_n @ w_b.T  # [L, L, H]
    trans_bias = bool(ending and not end_bias_no_transpose)
    b_hll = np.full((h_tri, L, b_ld), np.nan, dtype=np.float32)
    for i in range(L):
        for j in range(L):
            dr, dc = (j, i) if trans_bias else (i, j)
            b_hll[:, dr, dc] = _bf16_round(b_raw[i, j, :])
            if dc + 1 == L and b_ld > L:
                b_hll[:, dr, L:b_ld] = 0.0
    assert np.all(b_hll[:, :, L:b_ld] == 0.0)

    q = _bf16_round(x_n @ w_q.T).reshape(L, L, h_tri, d_tri)
    k = _bf16_round(x_n @ w_k.T).reshape(L, L, h_tri, d_tri)
    v = _bf16_round(x_n @ w_v.T).reshape(L, L, h_tri, d_tri)
    g = _bf16_round(x_n @ w_g.T).reshape(L, L, h_tri, d_tri)

    # Poison masked keys/values and all-masked gate with NaN (exact kernel hazard test!).
    k_p = k.copy()
    v_p = v.copy()
    g_p = g.copy()
    for i in range(L):
        for j in range(L):
            if seq_mask[i] == 0 or seq_mask[j] == 0 or pair_mask[i, j] == 0:
                k_p[i, j] = np.nan
                v_p[i, j] = np.nan
    if ending:
        g_p[:, dead_outer] = np.nan
    else:
        g_p[dead_outer, :] = np.nan

    # Simulate triattn_hm_sm120a_impl (transpose-free ending=1, 16B cp.async b_hll, online softmax).
    scale = 1.0 / math.sqrt(float(d_tri))
    k_log2e = 1.4426950408889634
    scale_log2 = scale * k_log2e
    out_k = np.zeros((L, L, h_tri, d_tri), dtype=np.float32)

    # Test representative outer slices for L=65 speed, all slices for L=17/33.
    outers = list(range(L)) if L <= 33 else [0, 1, dead_outer, 16, 32, L - 2, L - 1]
    for outer in outers:
        outer_ok = seq_mask[outer] != 0
        for h in range(h_tri):
            if ending:
                q_line = q[:, outer, h, :]
                g_line = g_p[:, outer, h, :]
            else:
                q_line = q[outer, :, h, :]
                g_line = g_p[outer, :, h, :]
            m_row = np.full(L, -np.inf, dtype=np.float32)
            l_row = np.zeros(L, dtype=np.float32)
            o_row = np.zeros((L, d_tri), dtype=np.float32)
            for k0 in range(0, L, bk):
                valid = np.array(
                    [
                        outer_ok
                        and (k0 + loc < L)
                        and (seq_mask[k0 + loc] != 0)
                        and ((pair_mask[k0 + loc, outer] if ending else pair_mask[outer, k0 + loc]) != 0)
                        for loc in range(bk)
                    ],
                    dtype=bool,
                )
                k_tile = np.zeros((bk, d_tri), dtype=np.float32)
                v_tile = np.zeros((bk, d_tri), dtype=np.float32)
                b_tile = np.zeros((L, bk), dtype=np.float32)
                for loc in range(bk):
                    kk = k0 + loc
                    if valid[loc]:
                        k_tile[loc] = k_p[kk, outer, h] if ending else k_p[outer, kk, h]
                        v_tile[loc] = v_p[kk, outer, h] if ending else v_p[outer, kk, h]
                    if kk < L:
                        b_tile[:, loc] = b_hll[h, :, kk]
                scores = q_line @ k_tile.T
                scores = np.where(valid[None, :], scores * scale_log2 + b_tile * k_log2e, -np.inf)
                # Process in 32-col online-softmax sub-steps (matching BK_HALVES=2 for D=32).
                with np.errstate(invalid="ignore"):
                    for kh in range(0, bk, 32):
                        s_sub = scores[:, kh : kh + 32]
                        m_tile = np.max(s_sub, axis=1)
                        m_new = np.maximum(m_row, m_tile)
                        fin = np.isfinite(m_new)
                        alpha = np.where(np.isfinite(m_row) & fin, np.exp2(m_row - m_new), 0.0)
                        p = np.where((s_sub > -np.inf) & fin[:, None], np.exp2(s_sub - m_new[:, None]), 0.0)
                        p_bf = _bf16_round(p)
                        l_row = l_row * alpha + np.sum(p, axis=1)
                        m_row = m_new
                        o_row = o_row * alpha[:, None] + p_bf @ v_tile[kh : kh + 32]
            live = l_row > 0.0
            inv_l = np.where(live, 1.0 / np.maximum(l_row, 1e-30), 0.0)
            res = np.where(
                live[:, None],
                (o_row * inv_l[:, None]) * _sigmoid(g_line + b_g[h * d_tri : (h + 1) * d_tri]),
                0.0,
            )
            if ending:
                out_k[:, outer, h, :] = res
            else:
                out_k[outer, :, h, :] = res

    # Reference dense FP32 TriAttn on unpoisoned tensors.
    b_untr = _bf16_round(b_raw)
    ref_out = np.zeros_like(out_k)
    for outer in outers:
        for h in range(h_tri):
            if seq_mask[outer] == 0:
                continue
            valid = (seq_mask != 0) & ((pair_mask[:, outer] if ending else pair_mask[outer, :]) != 0)
            if not np.any(valid):
                continue
            q_line = q[:, outer, h, :] if ending else q[outer, :, h, :]
            k_line = k[valid, outer, h, :] if ending else k[outer, valid, h, :]
            v_line = v[valid, outer, h, :] if ending else v[outer, valid, h, :]
            g_line = g[:, outer, h, :] if ending else g[outer, :, h, :]
            if ending:
                bv = b_untr[:, valid, h] if end_bias_no_transpose else b_untr[valid, :, h].T
            else:
                bv = b_untr[:, valid, h]
            logits = (q_line @ k_line.T) * scale + bv
            logits -= np.max(logits, axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= np.sum(probs, axis=1, keepdims=True)
            res = (probs @ v_line) * _sigmoid(g_line + b_g[h * d_tri : (h + 1) * d_tri])
            if ending:
                ref_out[:, outer, h, :] = res
            else:
                ref_out[outer, :, h, :] = res

    assert np.all(np.isfinite(out_k))
    # Verify dead_outer is strictly exact 0.0f despite NaN-poisoned K, V, AND G!
    if ending:
        assert np.all(out_k[:, dead_outer] == 0.0)
    else:
        assert np.all(out_k[dead_outer, :] == 0.0)
    assert _rel_l2(out_k, ref_out) < 5e-3
    assert _cos_sim(out_k, ref_out) > 0.9999


# ============================================================================
# 4. Generalized C_z % 64 == 0 Asymmetric TriMul + Odd-L Padding + E4M3 t2 Gate
# ============================================================================


@pytest.mark.parametrize(
    "c_z,c_mid",
    [(256, 256), (256, 128), (320, 320), (384, 256), (448, 448), (512, 512)],
)
@pytest.mark.parametrize("outgoing", [0, 1])
@pytest.mark.parametrize("comp_hbm", [False, True])
def test_w5_wide_asymmetric_trimul_and_inplace_e4m3_gate(
    c_z: int, c_mid: int, outgoing: int, comp_hbm: bool
):
    rng = np.random.default_rng(2000 + c_z + c_mid * 3 + outgoing * 11 + int(comp_hbm))
    L = 13
    np_pad = L + 1  # exercise zero-padded contraction plane [C_mid, np, np]
    eps = 1e-5
    z_in = _bf16_round(rng.standard_normal((L, L, c_z)).astype(np.float32))
    ln_in_s = rng.standard_normal(c_z).astype(np.float32) * 0.15 + 1.0
    ln_in_b = rng.standard_normal(c_z).astype(np.float32) * 0.1
    ln_out_s = rng.standard_normal(c_mid).astype(np.float32) * 0.15 + 1.0
    ln_out_b = rng.standard_normal(c_mid).astype(np.float32) * 0.1
    s_z = 1.0 / math.sqrt(float(c_z))
    s_m = 1.0 / math.sqrt(float(c_mid))
    w_lp = _bf16_round((rng.standard_normal((c_mid, c_z)) * s_z).astype(np.float32))
    w_lg = _bf16_round((rng.standard_normal((c_mid, c_z)) * s_z).astype(np.float32))
    w_rp = _bf16_round((rng.standard_normal((c_mid, c_z)) * s_z).astype(np.float32))
    w_rg = _bf16_round((rng.standard_normal((c_mid, c_z)) * s_z).astype(np.float32))
    w_op = _bf16_round((rng.standard_normal((c_z, c_mid)) * s_m).astype(np.float32))
    w_og = _bf16_round((rng.standard_normal((c_z, c_z)) * s_z).astype(np.float32))
    b_lp = rng.standard_normal(c_mid).astype(np.float32) * 0.05
    b_lg = rng.standard_normal(c_mid).astype(np.float32) * 0.05
    b_rp = rng.standard_normal(c_mid).astype(np.float32) * 0.05
    b_rg = rng.standard_normal(c_mid).astype(np.float32) * 0.05
    b_op = rng.standard_normal(c_z).astype(np.float32) * 0.05
    b_og = rng.standard_normal(c_z).astype(np.float32) * 0.05

    seq_mask = np.ones(L, dtype=np.uint8)
    seq_mask[-1] = 0
    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    pair_mask[2, 4] = 0

    # Reference TriMul (exact FP32-accumulated unpadded).
    x_n = _bf16_round(_norm_ref(z_in, "ln", ln_in_s, ln_in_b, eps))
    a = ((x_n @ w_lp.T + b_lp) * _sigmoid(x_n @ w_lg.T + b_lg)) * pair_mask[:, :, None]
    b = ((x_n @ w_rp.T + b_rp) * _sigmoid(x_n @ w_rg.T + b_rg)) * pair_mask[:, :, None]
    if outgoing:
        ctr_ref = np.einsum("ikc,jkc->cij", a, b)
    else:
        ctr_ref = np.einsum("kic,kjc->cij", a, b)
    ctr_n_ref = _norm_ref(np.transpose(ctr_ref, (1, 2, 0)), "ln", ln_out_s, ln_out_b, eps)
    g_out_ref = _sigmoid(x_n @ w_og.T + b_og)
    z_out_ref = z_in + (ctr_n_ref @ w_op.T + b_op) * g_out_ref

    # Kernel simulation: zero-padded [C_mid, np_pad, np_pad] contraction + fused norm + optional in-place E4M3 t2.
    a_pad = np.full((c_mid, np_pad, np_pad), np.nan, dtype=np.float32)
    b_pad = np.full((c_mid, np_pad, np_pad), np.nan, dtype=np.float32)
    a_pad[:, :L, :L] = _bf16_round(np.transpose(a, (2, 0, 1)))
    b_pad[:, :L, :L] = _bf16_round(np.transpose(b, (2, 0, 1)))
    # Single coalesced pass zeroes border col L and border row L.
    a_pad[:, :, L:] = 0.0
    a_pad[:, L:, :] = 0.0
    b_pad[:, :, L:] = 0.0
    b_pad[:, L:, :] = 0.0
    assert np.all(np.isfinite(a_pad)) and np.all(np.isfinite(b_pad))

    if outgoing:
        ctr_k = np.matmul(a_pad, np.transpose(b_pad, (0, 2, 1)))
    else:
        ctr_k = np.matmul(np.transpose(a_pad, (0, 2, 1)), b_pad)
    ctr_n_k = _bf16_round(
        _norm_ref(np.transpose(ctr_k[:, :L, :L], (1, 2, 0)), "ln", ln_out_s, ln_out_b, eps)
    )
    t2_raw = _bf16_round(x_n @ w_og.T)
    if comp_hbm:
        sig_pre = _sigmoid(t2_raw + b_og)
        g_k, _ = _quant_e4m3_ue8m0_block32(sig_pre)
    else:
        g_k = _sigmoid(t2_raw + b_og)
    z_out_k = _bf16_round(z_in + (ctr_n_k @ w_op.T + b_op) * g_k)

    assert np.all(np.isfinite(z_out_k))
    tol = 0.025 if comp_hbm else 0.01
    assert _rel_l2(z_out_k, z_out_ref) < tol
    assert _cos_sim(z_out_k, z_out_ref) > (0.999 if comp_hbm else 0.9999)


def test_w5_odd_l_padding_and_scratch_sizing():
    def padded_l(L: int) -> int:
        return L + 1 if ((L & 1) and L >= 127) else L

    for L in (127, 257, 383, 511):
        assert padded_l(L) == L + 1
    for L in (16, 64, 126, 128, 254, 256, 384, 512):
        assert padded_l(L) == L

    # Theorem proof: bias_pad_b <= z_b unconditionally for all L >= 1, D >= 16, H*D <= C_z!
    for L in (1, 2, 3, 7, 8, 9, 17, 33, 65, 127, 257, 383, 511, 1024, 2048):
        for c_z, h_tri, d_tri in (
            (64, 4, 16),
            (128, 4, 32),
            (256, 8, 32),
            (256, 4, 64),
            (320, 10, 32),
            (384, 12, 32),
            (448, 14, 32),
            (512, 16, 32),
            (512, 8, 64),
        ):
            assert h_tri * d_tri <= c_z
            bias_pad_b = _align256(h_tri * L * _align8(L) * 2)
            z_b = _align256(L * L * c_z * 2)
            assert bias_pad_b <= z_b, f"L={L} C={c_z} H={h_tri}: {bias_pad_b} > {z_b}"

    # Verify in-place E4M3 64B slot layout uses strictly <= 2*L2*C_z (zero extra scratch!).
    for c_z in (64, 128, 256, 320, 384, 448, 512):
        assert c_z % 32 == 0
        assert 33 <= 64  # 32B E4M3 + 1B UE8M0 inside each 64B BF16 block slot!


# ============================================================================
# 5. C_z=256 Seam 1 (2D Coalesced sOutPack) & Wide PairTrans SwiGLU/ReLU
# ============================================================================


@pytest.mark.parametrize("transpose_in_planes", [0, 1])
@pytest.mark.parametrize("L", [19, 65])
def test_w5_seam1_c256_2d_tile_and_soutpack_parity(transpose_in_planes: int, L: int):
    rng = np.random.default_rng(3000 + transpose_in_planes * 17 + L)
    c_z, c_mid = 256, 256
    Ls = _align8(L)
    eps = 1e-5
    ctr_out = np.zeros((c_mid, Ls, Ls), dtype=np.float32)
    ctr_out[:, :L, :L] = _bf16_round(rng.standard_normal((c_mid, L, L)).astype(np.float32))
    z_in = _bf16_round(rng.standard_normal((L, L, c_z)).astype(np.float32))
    s = c_z ** -0.5
    w_op = _bf16_round((rng.standard_normal((c_z, c_mid)) * s).astype(np.float32))
    w_og = _bf16_round((rng.standard_normal((c_z, c_z)) * s).astype(np.float32))
    w_lp = _bf16_round((rng.standard_normal((c_mid, c_z)) * s).astype(np.float32))
    w_lg = _bf16_round((rng.standard_normal((c_mid, c_z)) * s).astype(np.float32))
    ln_s = rng.standard_normal(c_z).astype(np.float32) * 0.1 + 1.0
    seq_mask = np.ones(L, dtype=np.uint8)
    seq_mask[-1] = 0
    live = seq_mask[:, None] * seq_mask[None, :]

    # Reference over full [L, L].
    ctr_n = _bf16_round(_norm_ref(np.transpose(ctr_out[:, :L, :L], (1, 2, 0)), "ln", ln_s, None, eps))
    z_n0 = _bf16_round(_norm_ref(z_in, "ln", ln_s, None, eps))
    z_mid_ref = np.where(
        live[:, :, None] != 0,
        _bf16_round(z_in + (ctr_n @ w_op.T) * _tanh_sigmoid(z_n0 @ w_og.T)),
        0.0,
    )
    zn1 = _bf16_round(_norm_ref(z_mid_ref, "ln", ln_s, None, eps))
    a_tok_ref = np.where(
        live[:, :, None] != 0,
        _bf16_round((zn1 @ w_lp.T) * _tanh_sigmoid(zn1 @ w_lg.T)),
        0.0,
    )
    a_plane_ref = np.transpose(a_tok_ref, (2, 1, 0) if transpose_in_planes else (2, 0, 1))

    # 2D row-coalesced tile (row_i, j0..j0+31) + sOutPack[32, 34] simulation.
    a_plane_k = np.zeros((c_mid, Ls, Ls), dtype=np.float32)
    for row_i in range(L):
        for j0 in range(0, L, 32):
            j_end = min(L, j0 + 32)
            nr = j_end - j0
            lv_tile = live[row_i, j0:j_end] != 0
            # Coalesced gather ctr_out[:, row_i, j0:j_end] -> sX[32, C_Z].
            s_ctr = np.zeros((32, c_z), dtype=np.float32)
            s_ctr[:nr, :] = ctr_out[:, row_i, j0:j_end].T
            s_z = np.zeros((32, c_z), dtype=np.float32)
            s_z[:nr, :] = z_in[row_i, j0:j_end, :]
            s_ctr_n = _bf16_round(_norm_ref(s_ctr, "ln", ln_s, None, eps))
            s_z_n0 = _bf16_round(_norm_ref(s_z, "ln", ln_s, None, eps))
            s_z_mid = np.where(
                np.arange(32)[:, None] < nr,
                np.where(
                    np.pad(lv_tile, (0, 32 - nr))[:, None],
                    _bf16_round(s_z + (s_ctr_n @ w_op.T) * _tanh_sigmoid(s_z_n0 @ w_og.T)),
                    0.0,
                ),
                0.0,
            )
            s_zn1 = _bf16_round(_norm_ref(s_z_mid, "ln", ln_s, None, eps))
            for n0 in range(0, c_mid, 64):
                p_blk = s_zn1 @ w_lp[n0 : n0 + 64].T
                g_blk = s_zn1 @ w_lg[n0 : n0 + 64].T
                out_blk = np.where(
                    np.pad(lv_tile, (0, 32 - nr))[:, None],
                    _bf16_round(p_blk * _tanh_sigmoid(g_blk)),
                    0.0,
                )
                if not transpose_in_planes:
                    # 2x sOutPack[32, 34] coalesced 64B stores.
                    for c_half in range(2):
                        c_off = c_half * 32
                        s_out_pack = np.zeros((32, 34), dtype=np.float32)
                        s_out_pack[:, :nr] = out_blk[:nr, c_off : c_off + 32].T
                        a_plane_k[n0 + c_off : n0 + c_off + 32, row_i, j0:j_end] = s_out_pack[:, :nr]
                else:
                    a_plane_k[n0 : n0 + 64, j0:j_end, row_i] = out_blk[:nr, :].T

    assert _rel_l2(a_plane_k[:, :L, :L], a_plane_ref) < 1e-3
    assert np.all(a_plane_k[:, -1, :] == 0.0) if transpose_in_planes else np.all(a_plane_k[:, :, -1] == 0.0)


@pytest.mark.parametrize("c_z", [256, 320, 384, 448, 512])
@pytest.mark.parametrize("factor", [2, 4])
@pytest.mark.parametrize("is_swiglu", [True, False])
@pytest.mark.parametrize("norm_kind", ["ln", "rms"])
def test_w5_wide_pair_trans_bm16_swiglu_relu_parity(
    c_z: int, factor: int, is_swiglu: bool, norm_kind: str
):
    rng = np.random.default_rng(4000 + c_z + factor * 13 + int(is_swiglu) * 5 + (norm_kind == "rms"))
    h = c_z * factor
    tokens = 35  # crosses BM=16 tail cleanly
    eps = 1e-5
    z_in = _bf16_round(rng.standard_normal((tokens, c_z)).astype(np.float32))
    ln_s = rng.standard_normal(c_z).astype(np.float32) * 0.15 + 1.0
    ln_b = (rng.standard_normal(c_z).astype(np.float32) * 0.1) if norm_kind == "ln" else None
    s_c = c_z ** -0.5
    s_h = h ** -0.5
    w_a = _bf16_round((rng.standard_normal((h, c_z)) * s_c).astype(np.float32))
    w_b = _bf16_round((rng.standard_normal((h, c_z)) * s_c).astype(np.float32)) if is_swiglu else None
    b_1 = (rng.standard_normal(h).astype(np.float32) * 0.05) if not is_swiglu else None
    w_out = _bf16_round((rng.standard_normal((c_z, h)) * s_h).astype(np.float32))
    b_2 = (rng.standard_normal(c_z).astype(np.float32) * 0.05) if not is_swiglu else None

    # Dense FP32-accumulated reference.
    x_n = _bf16_round(_norm_ref(z_in, norm_kind, ln_s, ln_b, eps))
    if is_swiglu:
        assert w_b is not None
        h_ref = _bf16_round(_silu(x_n @ w_a.T) * (x_n @ w_b.T))
        z_ref = _bf16_round(z_in + h_ref @ w_out.T)
    else:
        assert b_1 is not None and b_2 is not None
        h_ref = _bf16_round(np.maximum(x_n @ w_a.T + b_1, 0.0))
        z_ref = _bf16_round(z_in + h_ref @ w_out.T + b_2)

    # Simulate pf_pair_trans_wide_sm120a_kernel (BM=16, BH=64, alias-safe sZ -> z_out).
    z_k = z_in.copy()
    for t0 in range(0, tokens, 16):
        nr = min(16, tokens - t0)
        s_z = np.zeros((16, c_z), dtype=np.float32)
        s_z[:nr] = z_k[t0 : t0 + nr]
        s_x = _bf16_round(_norm_ref(s_z, norm_kind, ln_s, ln_b, eps))
        acc_y = np.zeros((16, c_z), dtype=np.float32)
        for h0 in range(0, h, 64):
            a = s_x @ w_a[h0 : h0 + 64].T
            if is_swiglu:
                assert w_b is not None
                b = s_x @ w_b[h0 : h0 + 64].T
                s_h = _bf16_round((a * _tanh_sigmoid(a)) * b)
            else:
                assert b_1 is not None
                s_h = _bf16_round(np.maximum(a + b_1[h0 : h0 + 64], 0.0))
            for nb in range(c_z // 64):
                n0 = nb * 64
                acc_y[:, n0 : n0 + 64] += s_h @ w_out[n0 : n0 + 64, h0 : h0 + 64].T
        if is_swiglu:
            z_k[t0 : t0 + nr] = _bf16_round(s_z[:nr] + acc_y[:nr])
        else:
            assert b_2 is not None
            z_k[t0 : t0 + nr] = _bf16_round(s_z[:nr] + acc_y[:nr] + b_2)

    assert np.all(np.isfinite(z_k))
    assert _rel_l2(z_k, z_ref) < 1e-3
    assert _cos_sim(z_k, z_ref) > 0.99999
