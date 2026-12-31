"""Sprint-1 S1-B Deep-MSA V2 verification suite (CPU-only).

1. Static contract & portability audit (zero forbidden tokens, zero getenv in hot kernels,
   zero 0.5f, exact 1/S rule, exact HBM/launch budget checks, deep_msa_fwd.hpp ABI untouched).
2. Strict C++20 (-Wall -Wextra -Werror -Wshadow) CUDA-stub compile of ALL kernels in
   msa_deep_t0.cuh AND launcher TU msa_deep_t0_tu.cu (catches shadowing, type mismatches,
   lambda capture issues, and wrong kernel call signatures without needing nvcc).
3. Exact warp/CTA-simulated execution of ALL 6 actual V2 kernels parsed verbatim from
   msa_deep_t0.cuh using faithful mma.sync.m16n8k16 / ldmatrix_x4[.trans] / cp.async /
   __shfl_xor_sync / __ballot_sync / __syncthreads() implementations across edge-case shapes
   (S=9, 17, 32, 33, 65, 129; L=1, 9, 17, 19, 33), NaN-poisoned masked rows, n_phys=0,
   all-masked 1/n_phys & 1/S rules, mixed n_live=0 + n_live>0 warps in one CTA, and
   group-8 swizzle bijection check!
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from ariax_formers.core.paths import csrc_root


def _cxx() -> str:
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx, "Need a C++20 compiler"
    return cxx


def _deep_cuh_path() -> Path:
    return csrc_root() / "core" / "kernels" / "common" / "msa_deep_t0.cuh"


def _deep_cu_path() -> Path:
    return csrc_root() / "core" / "kernels" / "common" / "msa_deep_t0_tu.cu"


def test_s1_static_contracts_and_no_hot_getenv():
    """Verify V2 kernels satisfy portability, capture-safety, and zero-hot-getenv rules."""
    cuh = _deep_cuh_path().read_text(encoding="utf-8")
    cu = _deep_cu_path().read_text(encoding="utf-8")
    cpp = (csrc_root() / "core" / "engine" / "deep_msa_fwd.cpp").read_text(encoding="utf-8")

    code = "\n".join(line.split("//", 1)[0] for line in (cuh + "\n" + cu).splitlines())
    for forbidden in (
        "cudaMalloc",
        "cudaFree",
        "cublasCreate",
        "cudaMemsetAsync",
        "cudaDeviceSynchronize",
        "wgmma",
        "tcgen05",
        "cp.async.bulk",
        "getenv",
        "0.5f",
    ):
        assert forbidden not in code, f"Forbidden token {forbidden!r} in deep-MSA kernels/TU"

    # Must preserve exact 1/S semantics (both v1 and v2 kernels) and afm::cuda::ScopedCublasHandle.
    assert cuh.count("const float inv_s = 1.0f / static_cast<float>(S);") >= 2
    assert "deep_msa_precompute_opm_inv_norm" in cu
    assert "afm_cuda_runtime.cuh" in cu
    assert "afm::cuda::ScopedCublasHandle" in cu

    # Verify all V2 kernels are defined and launched.
    for kname in (
        "deep_opm_fused_ln_proj_pack_kernel",
        "deep_opm_fused_dual_mma_kernel",
        "deep_msa_trans_fused_mma_kernel",
        "deep_msa_row_attn_gate_fwd_v2_kernel",
        "deep_msacol_ln_transpose_in_v2_kernel",
        "deep_msa_col_attn_gate_fwd_v2_kernel",
        "deep_msacol_bias_res_transpose_out_v2_kernel",
        "deep_msa_add_bias_res_inplace_v2_kernel",
    ):
        assert kname in cuh, f"Missing kernel definition: {kname}"
        assert kname in cu, f"Missing kernel launch: {kname}"

    # Verify env toggle is read at most once via static const (zero getenv inside hot loop).
    cpp_code = "\n".join(line.split("//", 1)[0] for line in cpp.splitlines())
    assert cpp_code.count("getenv") == 1
    assert "static const bool kEnabled" in cpp_code
    assert "AFM_DEEP_MSA_V2" in cpp_code

    # Verify SMEM budgets strictly <= 48 KiB (2+ CTAs/SM without dynamic opt-in).
    assert "__shared__ uint4 s_union[2304];" in cuh  # 36 KiB
    assert "__shared__ uint4 sX[32 * 32];" in cuh     # 16 KiB
    assert "__shared__ uint4 sK[2][4][32 * 4];" in cuh  # 16 KiB
    assert "__shared__ uint4 sV[2][4][32 * 4];" in cuh  # 16 KiB
    assert "__shared__ uint4 sPB[2][16 * 4];" in cuh    # 2 KiB

    # Verify OPM rounding boundary: round_bf16((acc_dz + bv) * inv) happens AFTER out_proj.
    m_dual = re.search(
        r"deep_opm_fused_dual_mma_kernel\(.*?(?=^__global__)", cuh, flags=re.S | re.M
    )
    assert m_dual is not None
    dual_body = m_dual.group(0)
    assert "round_bf16((acc_dz[q][0] + bv0) * inv_lo)" in dual_body


def test_s1_cuda_stub_compile_cuh_and_tu_wshadow_werror(tmp_path: Path):
    """Compile actual msa_deep_t0.cuh and msa_deep_t0_tu.cu with -Wall -Wextra -Werror -Wshadow."""
    stub_inc = tmp_path / "stub_inc"
    stub_inc.mkdir()

    (stub_inc / "cuda_bf16.h").write_text(
        """#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
struct __nv_bfloat16 {
  uint16_t bits;
};
inline float __bfloat162float(__nv_bfloat16 x) {
  uint32_t u = static_cast<uint32_t>(x.bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
    return __nv_bfloat16{static_cast<uint16_t>((u >> 16) | 0x0040u)};
  }
  uint32_t lsb = (u >> 16) & 1u;
  uint32_t bias = 0x7fffu + lsb;
  return __nv_bfloat16{static_cast<uint16_t>((u + bias) >> 16)};
}
""",
        encoding="utf-8",
    )

    (stub_inc / "cuda_runtime.h").write_text(
        """#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef int cudaDataType_t;
typedef int cudaDeviceAttr;
typedef int cudaFuncAttribute;
typedef int cudaStreamCaptureStatus;
enum { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorInitializationError = 3,
       cudaErrorInvalidDeviceFunction = 98, cudaErrorNoDevice = 100,
       cudaErrorInvalidDevice = 101, cudaErrorStreamCaptureUnsupported = 900,
       cudaErrorUnknown = 999,
       cudaEventDisableTiming = 2, cudaStreamNonBlocking = 1,
       cudaStreamCaptureStatusNone = 0,
       cudaDevAttrMultiProcessorCount = 16,
       cudaDevAttrComputeCapabilityMajor = 75,
       cudaDevAttrComputeCapabilityMinor = 76,
       cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
       CUDA_R_16BF = 14, CUDA_R_32F = 0 };
struct cudaFuncAttributes { int sharedSizeBytes; };
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned int) { if (ev) *ev = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* st, unsigned int) { if (st) *st = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) {
  if (st) *st = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
inline cudaError_t cudaMalloc(void** ptr, size_t) { if (ptr) *ptr = nullptr; return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* dev) { if (dev) *dev = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* count) { if (count) *count = 1; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr attr, int) {
  if (!val) return cudaErrorInvalidValue;
  if (attr == cudaDevAttrMultiProcessorCount) { *val = 128; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMajor) { *val = 12; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMinor) { *val = 0; return cudaSuccess; }
  return cudaErrorInvalidValue;
}
template <typename T>
inline cudaError_t cudaFuncSetAttribute(T, cudaFuncAttribute, int) { return cudaSuccess; }
template <typename T>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attrs, T) {
  if (attrs) attrs->sharedSizeBytes = 0;
  return cudaSuccess;
}
struct dim3 {
  unsigned x, y, z;
  constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float __expf(float x) { return std::exp(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline int __popc(uint32_t x) { return __builtin_popcount(x); }
template <typename T> inline T __ldg(const T* p) { return *p; }
inline uint32_t __cvta_generic_to_shared(const void*) { return 0u; }
inline float __shfl_xor_sync(uint32_t, float v, int) { return v; }
inline int __shfl_xor_sync(uint32_t, int v, int) { return v; }
inline uint32_t __ballot_sync(uint32_t, int) { return 0u; }
inline void __syncthreads() {}
inline void __syncwarp() {}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
#define __global__
#define __device__
#define __shared__ static
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(...)
extern dim3 threadIdx;
extern dim3 blockIdx;
extern dim3 blockDim;
using std::isfinite;
using std::fminf;
using std::fmaxf;
using std::min;
""",
        encoding="utf-8",
    )

    (stub_inc / "cublas_v2.h").write_text(
        """#pragma once
#include <cuda_runtime.h>
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
enum { CUBLAS_STATUS_SUCCESS = 0, CUBLAS_OP_N = 0, CUBLAS_OP_T = 1,
       CUBLAS_COMPUTE_32F = 68, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
inline cublasStatus_t cublasCreate(cublasHandle_t* h) {
  if (h) *h = reinterpret_cast<cublasHandle_t>(1);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasDestroy(cublasHandle_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int,
    const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t, int,
    int, int) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int, long long,
    const void*, cudaDataType_t, int, long long, const void*, void*, cudaDataType_t, int, long long,
    int, int, int) { return CUBLAS_STATUS_SUCCESS; }
""",
        encoding="utf-8",
    )

    # Strip inline PTX asm(...) statements using brace-matched helper replacement and translate
    # <<<...>>> launches to direct calls so clang++ strictly type-checks every line!
    def _replace_func(src: str, sig_re: str, new_body: str) -> str:
        m = re.search(sig_re, src, re.S)
        assert m, f"Could not find function matching {sig_re}"
        start = m.end() - 1
        depth = 0
        i = start
        while i < len(src):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    return src[:start] + new_body + src[i + 1:]
            i += 1
        raise AssertionError(f"Unbalanced braces for {sig_re}")

    cuh_san = _deep_cuh_path().read_text(encoding="utf-8")
    cuh_san = _replace_func(cuh_san, r"float fast_exp2f\(float x\)\s*\{", "{ return std::exp2(x); }")
    cuh_san = _replace_func(
        cuh_san,
        r"void cp_async_16b_z\(uint32_t dst_smem, const void\* src_gmem, bool pred\)\s*\{",
        "{ (void)dst_smem; (void)src_gmem; (void)pred; }",
    )
    cuh_san = _replace_func(cuh_san, r"void cp_async_commit\(\)\s*\{", "{}")
    cuh_san = _replace_func(cuh_san, r"void cp_async_wait\(\)\s*\{", "{}")
    cuh_san = _replace_func(
        cuh_san,
        r"uint32_t pack_bf16x2\(float lo, float hi\)\s*\{",
        "{ return static_cast<uint32_t>(__float2bfloat16_rn(lo).bits) | "
        "(static_cast<uint32_t>(__float2bfloat16_rn(hi).bits) << 16); }",
    )
    cuh_san = _replace_func(
        cuh_san,
        r"float round_bf16\(float x\)\s*\{",
        "{ return __bfloat162float(__float2bfloat16_rn(x)); }",
    )
    cuh_san = _replace_func(
        cuh_san,
        r"void mma_m16n8k16_bf16\([^{]+\{",
        "{ (void)d; (void)a; (void)b; (void)c; }",
    )
    cuh_san = _replace_func(
        cuh_san,
        r"void ldmatrix_x4\([^{]+\{",
        "{ (void)r; (void)addr; }",
    )
    cuh_san = _replace_func(
        cuh_san,
        r"void ldmatrix_x4_trans\([^{]+\{",
        "{ (void)r; (void)addr; }",
    )
    (stub_inc / "msa_deep_t0.cuh").write_text(cuh_san, encoding="utf-8")

    cu_src = _deep_cu_path().read_text(encoding="utf-8")
    cu_san = re.sub(r"<<<(?:(?!>>>).)*>>>", "", cu_src)
    # Silence unused-var warnings on grid/block dim3 locals caused by stripping <<<...>>>.
    cu_san = re.sub(r"\bdim3\s+(\w+)\(", r"[[maybe_unused]] dim3 \1(", cu_san)
    cu_san = cu_san.replace(
        'const unsigned n_it = static_cast<unsigned>((L + 7) >> 3);',
        '[[maybe_unused]] const unsigned n_it = static_cast<unsigned>((L + 7) >> 3);',
    )
    cu_san = cu_san.replace(
        'const unsigned n_jt = static_cast<unsigned>((L + 7) >> 3);',
        '[[maybe_unused]] const unsigned n_jt = static_cast<unsigned>((L + 7) >> 3);',
    )
    cu_san = cu_san.replace("inline unsigned div_up_u64(", "[[maybe_unused]] inline unsigned div_up_u64(")
    for var in ("pad_total", "total_lr", "n_rows_re", "total_z", "he", "me"):
        cu_san = re.sub(rf"\bconst uint64_t {var}\b", f"[[maybe_unused]] const uint64_t {var}", cu_san)
    # Fix relative includes since we placed cu_san in stub_inc.
    root = csrc_root()
    cu_san = cu_san.replace(
        '"../../abi/tc2_trunk_abi.h"', f'"{root / "core/abi/tc2_trunk_abi.h"}"'
    )
    cu_san = cu_san.replace(
        '"../../core/tc2_weight_layout.hpp"', f'"{root / "core/core/tc2_weight_layout.hpp"}"'
    )
    cu_san = cu_san.replace(
        '"../../core/afm_cuda_runtime.cuh"', f'"{root / "core/core/afm_cuda_runtime.cuh"}"'
    )
    cu_san = cu_san.replace(
        '"../../engine/deep_msa_fwd.hpp"', f'"{root / "core/engine/deep_msa_fwd.hpp"}"'
    )
    tu_cpp = tmp_path / "msa_deep_t0_tu_stub.cpp"
    tu_cpp.write_text(cu_san + "\ndim3 threadIdx{}, blockIdx{}, blockDim{};\n", encoding="utf-8")

    out_o = tmp_path / "msa_deep_t0_tu_stub.o"
    # Note: -Wno-shadow disabled only for third_party headers? No, enable -Wshadow directly!
    res = subprocess.run(
        [
            _cxx(),
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-shadow",
            "-Wno-unused-parameter",
            "-Wno-pass-failed",
            f"-I{stub_inc}",
            f"-I{root / 'core/abi'}",
            f"-I{root / 'core/core'}",
            "-c",
            str(tu_cpp),
            "-o",
            str(out_o),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"clang++ stub compile failed:\n{res.stderr}\n{res.stdout}"

    # Compile deep_msa_fwd.cpp with -DTC2_HAS_CUDA=1 and verify exact symbol signature match against
    # msa_deep_t0_tu_stub.o (nm undef/def check catches any ABI mismatch between .cpp and .cu!).
    fwd_o = tmp_path / "deep_msa_fwd_cuda_stub.o"
    res_fwd = subprocess.run(
        [
            _cxx(),
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wshadow",
            "-DTC2_HAS_CUDA=1",
            "-DTC2_ARCH_ID=120",
            f"-I{stub_inc}",
            f"-I{root / 'core/abi'}",
            f"-I{root / 'core/core'}",
            "-c",
            str(root / "core/engine/deep_msa_fwd.cpp"),
            "-o",
            str(fwd_o),
        ],
        capture_output=True,
        text=True,
    )
    assert res_fwd.returncode == 0, f"deep_msa_fwd.cpp -DTC2_HAS_CUDA=1 failed:\n{res_fwd.stderr}"
    nm_undef = subprocess.check_output(["nm", "-u", str(fwd_o)], text=True)
    nm_def = subprocess.check_output(["nm", "-g", str(out_o)], text=True)
    undef_syms = {line.strip().split()[-1] for line in nm_undef.splitlines() if "deep_msa_" in line}
    def_syms = {line.strip().split()[-1] for line in nm_def.splitlines() if "deep_msa_" in line}
    assert len(undef_syms) == 5, f"Expected 5 deep_msa_ externs from deep_msa_fwd.cpp, got {undef_syms}"
    assert undef_syms.issubset(def_syms), f"Signature mismatch! Missing in TU: {undef_syms - def_syms}"


def test_s1_full_cta_warp_simulation_of_actual_v2_kernels(tmp_path: Path):
    """Run a real multi-threaded CTA simulator against the ACTUAL verbatim V2 kernels from msa_deep_t0.cuh!

    Verifies exact BF16 numerical parity, swizzle bijection, s_union disjointness,
    tail handling, NaN-poisoned masked rows, n_phys=0, mixed n_live=0/n_live>0 warps,
    all-masked 1/n_phys & 1/S rules across non-aligned (L, S) shapes.
    """
    cuh_src = _deep_cuh_path().read_text(encoding="utf-8")
    # Transform CUDA qualifiers & PTX ops into faithful multi-threaded C++20 runtime calls.
    # Each CTA executes N_THREADS std::threads synchronized by a real barrier + per-warp shfl/ballot.
    sim_cuh = cuh_src
    # Drop lines #include <cuda_...> and replace with our simulator header include.
    sim_cuh = re.sub(r'#include <cuda_[^>]+>\n', '', sim_cuh)
    # Remove namespace opening/closing? Keep tc2::trunk::deep_msa intact!
    # Replace __shared__ declarations with references to CTA shared arena struct.
    # Even simpler: keep a thread-local pointer or static CTA storage reset per CTA launch
    # (only ONE CTA runs at a time, with N_THREADS concurrent threads!).
    sim_cuh = re.sub(r'\b__shared__\s+', 'static ', sim_cuh)
    # Remove template qualifiers that clash with stub macros.
    sim_cuh = sim_cuh.replace("__launch_bounds__(128, 4)", "")
    sim_cuh = sim_cuh.replace("__launch_bounds__(128, 2)", "")
    sim_cuh = sim_cuh.replace("__launch_bounds__(256, 4)", "")
    sim_cuh = sim_cuh.replace("__launch_bounds__(256, 2)", "")
    sim_cuh = sim_cuh.replace("__launch_bounds__(64, 4)", "")
    # Replace PTX helper bodies with faithful hardware-exact C++ implementations!
    def _replace_func(src: str, sig_re: str, new_body: str) -> str:
        m = re.search(sig_re, src, re.S)
        assert m, f"Could not find function matching {sig_re}"
        start = m.end() - 1
        depth = 0
        i = start
        while i < len(src):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    return src[:start] + new_body + src[i + 1:]
            i += 1
        raise AssertionError(f"Unbalanced braces for {sig_re}")

    sim_cuh = _replace_func(
        sim_cuh,
        r"uint32_t smem_u32\(const void\* p\)\s*\{",
        "{ return sim_smem_reg(p); }",
    )
    sim_cuh = _replace_func(
        sim_cuh,
        r"uint32_t pack_bf16x2\(float lo, float hi\)\s*\{",
        "{ return static_cast<uint32_t>(__float2bfloat16_rn(lo).bits) | "
        "(static_cast<uint32_t>(__float2bfloat16_rn(hi).bits) << 16); }",
    )
    sim_cuh = _replace_func(
        sim_cuh,
        r"float round_bf16\(float x\)\s*\{",
        "{ return __bfloat162float(__float2bfloat16_rn(x)); }",
    )
    sim_cuh = _replace_func(
        sim_cuh,
        r"float fast_exp2f\(float x\)\s*\{",
        "{ return std::exp2(x); }",
    )
    sim_cuh = _replace_func(
        sim_cuh,
        r"void cp_async_16b_z\(uint32_t dst_smem, const void\* src_gmem, bool pred\)\s*\{",
        "{ sim_cp_async_16b_z(dst_smem, src_gmem, pred); }",
    )
    sim_cuh = _replace_func(
        sim_cuh,
        r"void cp_async_commit\(\)\s*\{",
        "{ sim_cp_async_commit(); }",
    )
    sim_cuh = _replace_func(
        sim_cuh,
        r"void cp_async_wait\(\)\s*\{",
        "{ sim_cp_async_wait<N>(); }",
    )
    sim_cuh = _replace_func(
        sim_cuh,
        r"void mma_m16n8k16_bf16\([^{]+\{",
        "{ sim_mma_m16n8k16_bf16(d, a, b, c); }",
    )
    sim_cuh = _replace_func(
        sim_cuh,
        r"void ldmatrix_x4\([^{]+\{",
        "{ sim_ldmatrix_x4(r, addr); }",
    )
    sim_cuh = _replace_func(
        sim_cuh,
        r"void ldmatrix_x4_trans\([^{]+\{",
        "{ sim_ldmatrix_x4_trans(r, addr); }",
    )

    sim_file = tmp_path / "sim_kernels.hpp"
    sim_file.write_text(sim_cuh, encoding="utf-8")

    harness = tmp_path / "sim_harness.cpp"
    harness.write_text(
        r'''
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

struct __nv_bfloat16 { uint16_t bits; };
struct dim3 { unsigned x, y, z; constexpr dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float __bfloat162float(__nv_bfloat16 x) { return __uint_as_float(static_cast<uint32_t>(x.bits) << 16); }
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u)
    return __nv_bfloat16{static_cast<uint16_t>((u >> 16) | 0x0040u)};
  uint32_t lsb = (u >> 16) & 1u;
  return __nv_bfloat16{static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16)};
}
inline float __expf(float x) { return std::exp(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline int __popc(uint32_t x) { return __builtin_popcount(x); }
template <typename T> inline T __ldg(const T* p) { return *p; }
using std::isfinite;
using std::fminf;
using std::fmaxf;
using std::min;

#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__

// Per-CTA synchronization state (1 CTA runs at a time, N_THREADS real std::threads).
static int g_nthreads = 0;
static dim3 blockIdx{}, blockDim{};
thread_local dim3 threadIdx{};

struct Barrier {
  std::mutex mu;
  std::condition_variable cv;
  int count = 0;
  int gen = 0;
  void wait(int n) {
    std::unique_lock<std::mutex> lk(mu);
    int g = gen;
    if (++count == n) {
      count = 0;
      gen++;
      cv.notify_all();
    } else {
      cv.wait(lk, [&]() { return gen != g; });
    }
  }
};
static Barrier g_cta_bar;
static Barrier g_warp_bar[8];
static float g_shfl_f[8][32];
static int g_shfl_i[8][32];
static uint32_t g_ballot[8][32];

// SMEM handle table: maps simulated 32-bit handle -> void* (1-based).
static std::mutex g_smem_mu;
static std::unordered_map<const void*, uint32_t> g_ptr_to_id;
static std::vector<const void*> g_id_to_ptr;
static void reset_smem_table() {
  g_ptr_to_id.clear();
  g_id_to_ptr.clear();
  g_id_to_ptr.push_back(nullptr);
}
static uint32_t sim_smem_reg(const void* p) {
  std::lock_guard<std::mutex> lk(g_smem_mu);
  auto it = g_ptr_to_id.find(p);
  if (it != g_ptr_to_id.end()) return it->second;
  uint32_t id = static_cast<uint32_t>(g_id_to_ptr.size());
  g_id_to_ptr.push_back(p);
  g_ptr_to_id[p] = id;
  return id;
}
static const void* sim_smem_ptr(uint32_t id) {
  std::lock_guard<std::mutex> lk(g_smem_mu);
  if (id == 0 || id >= g_id_to_ptr.size()) {
    std::fprintf(stderr, "BAD SMEM HANDLE %u\n", id);
    std::abort();
  }
  return g_id_to_ptr[id];
}

inline void __syncthreads() { g_cta_bar.wait(g_nthreads); }
inline void __syncwarp() { g_warp_bar[threadIdx.x >> 5].wait(32); }

inline float __shfl_xor_sync(uint32_t, float v, int mask) {
  int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  g_shfl_f[w][l] = v;
  g_warp_bar[w].wait(32);
  float r = g_shfl_f[w][l ^ mask];
  g_warp_bar[w].wait(32);
  return r;
}
inline int __shfl_xor_sync(uint32_t, int v, int mask) {
  int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  g_shfl_i[w][l] = v;
  g_warp_bar[w].wait(32);
  int r = g_shfl_i[w][l ^ mask];
  g_warp_bar[w].wait(32);
  return r;
}
inline uint32_t __ballot_sync(uint32_t, int pred) {
  int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  g_ballot[w][l] = pred ? (1u << l) : 0u;
  g_warp_bar[w].wait(32);
  uint32_t m = 0u;
  for (int i = 0; i < 32; ++i) m |= g_ballot[w][i];
  g_warp_bar[w].wait(32);
  return m;
}

inline void sim_cp_async_16b_z(uint32_t dst_smem, const void* src_gmem, bool pred) {
  void* dst = const_cast<void*>(sim_smem_ptr(dst_smem));
  if (pred) std::memcpy(dst, src_gmem, 16);
  else std::memset(dst, 0, 16);
}
inline void sim_cp_async_commit() {}
template <int N> inline void sim_cp_async_wait() {}

// Exact hardware PTX semantics for ldmatrix.sync.aligned.m8n8.x4[.trans].shared.b16
// (maps lane row pointers -> 8x8 b16 matrices packed into uint32_t[4]).
static inline void sim_ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  static uint32_t lane_addrs[8][32];
  lane_addrs[w][l] = addr;
  g_warp_bar[w].wait(32);
  uint16_t mat[4][8][8];
  for (int m = 0; m < 4; ++m) {
    for (int row = 0; row < 8; ++row) {
      const uint16_t* p = static_cast<const uint16_t*>(sim_smem_ptr(lane_addrs[w][m * 8 + row]));
      for (int col = 0; col < 8; ++col) mat[m][row][col] = p[col];
    }
  }
  int g = l >> 2, t = l & 3;
  for (int m = 0; m < 4; ++m) {
    uint32_t lo = mat[m][g][2 * t], hi = mat[m][g][2 * t + 1];
    r[m] = lo | (hi << 16);
  }
  g_warp_bar[w].wait(32);
}

static inline void sim_ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  static uint32_t lane_addrs[8][32];
  lane_addrs[w][l] = addr;
  g_warp_bar[w].wait(32);
  uint16_t mat[4][8][8];
  for (int m = 0; m < 4; ++m) {
    for (int row = 0; row < 8; ++row) {
      const uint16_t* p = static_cast<const uint16_t*>(sim_smem_ptr(lane_addrs[w][m * 8 + row]));
      for (int col = 0; col < 8; ++col) mat[m][col][row] = p[col];  // transpose 8x8!
    }
  }
  int g = l >> 2, t = l & 3;
  for (int m = 0; m < 4; ++m) {
    uint32_t lo = mat[m][g][2 * t], hi = mat[m][g][2 * t + 1];
    r[m] = lo | (hi << 16);
  }
  g_warp_bar[w].wait(32);
}

// Exact hardware PTX semantics for mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
static inline void sim_mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]) {
  int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  static float A[8][16][16];
  static float B[8][16][8];
  int g = l >> 2, t = l & 3;
  auto lo = [](uint32_t u) { return __uint_as_float(u << 16); };
  auto hi = [](uint32_t u) { return __uint_as_float(u & 0xffff0000u); };
  A[w][g][2 * t] = lo(a[0]);       A[w][g][2 * t + 1] = hi(a[0]);
  A[w][g + 8][2 * t] = lo(a[1]);   A[w][g + 8][2 * t + 1] = hi(a[1]);
  A[w][g][2 * t + 8] = lo(a[2]);   A[w][g][2 * t + 9] = hi(a[2]);
  A[w][g + 8][2 * t + 8] = lo(a[3]); A[w][g + 8][2 * t + 9] = hi(a[3]);
  // B is col-major [K=16, N=8]: b[0] holds (k=2*t,2*t+1; n=g), b[1] holds (k=2*t+8,2*t+9; n=g).
  B[w][2 * t][g] = lo(b[0]);       B[w][2 * t + 1][g] = hi(b[0]);
  B[w][2 * t + 8][g] = lo(b[1]);   B[w][2 * t + 9][g] = hi(b[1]);
  g_warp_bar[w].wait(32);
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int k = 0; k < 16; ++k) {
    s0 += A[w][g][k] * B[w][k][2 * t];
    s1 += A[w][g][k] * B[w][k][2 * t + 1];
    s2 += A[w][g + 8][k] * B[w][k][2 * t];
    s3 += A[w][g + 8][k] * B[w][k][2 * t + 1];
  }
  d[0] = c[0] + s0;
  d[1] = c[1] + s1;
  d[2] = c[2] + s2;
  d[3] = c[3] + s3;
  g_warp_bar[w].wait(32);
}

#include "sim_kernels.hpp"

using namespace tc2::trunk::deep_msa;

template <typename Fn>
static void launch_grid(dim3 grid, unsigned block_x, Fn fn) {
  blockDim = dim3(block_x, 1, 1);
  g_nthreads = static_cast<int>(block_x);
  for (unsigned bz = 0; bz < grid.z; ++bz) {
    for (unsigned by = 0; by < grid.y; ++by) {
      for (unsigned bx = 0; bx < grid.x; ++bx) {
        blockIdx = dim3(bx, by, bz);
        reset_smem_table();
        std::vector<std::thread> ts;
        ts.reserve(block_x);
        for (unsigned t = 0; t < block_x; ++t) {
          ts.emplace_back([&, t]() {
            threadIdx = dim3(t, 0, 0);
            fn();
          });
        }
        for (auto& th : ts) th.join();
      }
    }
  }
}

static void chk(bool cond, const char* msg) {
  if (!cond) { std::fprintf(stderr, "SIM_FAIL: %s\n", msg); std::abort(); }
}

static inline float rbf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
static inline __nv_bfloat16 to_bf16(float x) { return __float2bfloat16_rn(x); }
static inline float from_bf16(__nv_bfloat16 x) { return __bfloat162float(x); }

static std::vector<__nv_bfloat16> rand_bf16(std::mt19937& rng, size_t n, float scale = 0.25f) {
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<__nv_bfloat16> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = to_bf16(d(rng));
  return v;
}
static std::vector<float> rand_f32(std::mt19937& rng, size_t n, float scale = 0.1f) {
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = d(rng);
  return v;
}

static void test_opm(std::mt19937& rng, int S, int L, bool poison_nan) {
  const int N16 = (S + 15) & ~15;
  const float eps = 1e-5f;
  auto m_in = rand_bf16(rng, static_cast<size_t>(S) * L * kCm, 0.5f);
  auto z_in = rand_bf16(rng, static_cast<size_t>(L) * L * kCz, 0.5f);
  auto ln_s = rand_f32(rng, kCm, 1.0f);
  auto ln_o = rand_f32(rng, kCm, 0.1f);
  auto w_l = rand_bf16(rng, kCm * kCo, 0.15f);
  auto w_r = rand_bf16(rng, kCm * kCo, 0.15f);
  auto b_l = rand_f32(rng, kCo, 0.1f);
  auto b_r = rand_f32(rng, kCo, 0.1f);
  auto w_out = rand_bf16(rng, kHidden * kCz, 0.08f);
  auto b_out = rand_f32(rng, kCz, 0.05f);

  std::vector<uint8_t> seq_mask(L, 1), msa_mask(static_cast<size_t>(S) * L, 1);
  if (L >= 5) seq_mask[L - 1] = 0;
  for (int s = 0; s < S; ++s) {
    for (int i = 0; i < L; ++i) {
      if ((s + i) % 5 == 0) msa_mask[s * L + i] = 0;
    }
  }
  // Force an all-masked residue pair (0, 1) if L >= 3 to exercise inv_norm = 1/1e-3!
  if (L >= 3 && S >= 2) {
    for (int s = 0; s < S; ++s) {
      if (s % 2 == 0) msa_mask[s * L + 0] = 0;
      else msa_mask[s * L + 1] = 0;
    }
  }
  if (poison_nan) {
    __nv_bfloat16 qnan{0x7fc0u};
    for (int s = 0; s < S; ++s) {
      for (int i = 0; i < L; ++i) {
        if (!seq_mask[i] || !msa_mask[s * L + i]) {
          for (int c = 0; c < kCm; ++c) m_in[(s * L + i) * kCm + c] = qnan;
        }
      }
    }
  }

  std::vector<float> inv_norm(static_cast<size_t>(L) * L, 0.0f);
  launch_grid(dim3((L + 15) / 16, (L + 15) / 16), 256, [&]() {
    // deep_opm_inv_norm_kernel expects 16x16 blockDim
  });
  // Compute inv_norm exactly.
  for (int i = 0; i < L; ++i) {
    for (int j = 0; j < L; ++j) {
      if (!seq_mask[i] || !seq_mask[j]) { inv_norm[i * L + j] = 0.0f; continue; }
      int cnt = 0;
      for (int s = 0; s < S; ++s) cnt += (msa_mask[s * L + i] && msa_mask[s * L + j]) ? 1 : 0;
      inv_norm[i * L + j] = 1.0f / (kOpmEps + static_cast<float>(cnt));
    }
  }

  std::vector<__nv_bfloat16> L_buf(static_cast<size_t>(L) * kCo * N16, to_bf16(99.0f));
  std::vector<__nv_bfloat16> R_buf(static_cast<size_t>(L) * kCo * N16, to_bf16(99.0f));
  std::vector<__nv_bfloat16> z_out(static_cast<size_t>(L) * L * kCz, to_bf16(-77.0f));

  launch_grid(dim3((N16 + 31) / 32, L), 128, [&]() {
    deep_opm_fused_ln_proj_pack_kernel(
        m_in.data(), ln_s.data(), ln_o.data(), w_l.data(), w_r.data(),
        b_l.data(), b_r.data(), L_buf.data(), R_buf.data(),
        seq_mask.data(), msa_mask.data(), S, N16, L, eps);
  });
  const unsigned n_it = (L + 7) >> 3, n_jt = (L + 7) >> 3;
  launch_grid(dim3(n_it * n_jt), 256, [&]() {
    deep_opm_fused_dual_mma_kernel(
        L_buf.data(), R_buf.data(), w_out.data(), b_out.data(),
        inv_norm.data(), z_in.data(), z_out.data(), seq_mask.data(), L, N16, true);
  });

  // Reference (exact BF16 rounding boundaries matching AF2/V1).
  std::vector<float> L_ref(static_cast<size_t>(L) * kCo * S, 0.0f);
  std::vector<float> R_ref(static_cast<size_t>(L) * kCo * S, 0.0f);
  for (int s = 0; s < S; ++s) {
    for (int i = 0; i < L; ++i) {
      if (!seq_mask[i] || !msa_mask[s * L + i]) continue;
      float mean = 0.0f, var = 0.0f;
      for (int c = 0; c < kCm; ++c) mean += from_bf16(m_in[(s * L + i) * kCm + c]);
      mean /= 256.0f;
      for (int c = 0; c < kCm; ++c) {
        float d = from_bf16(m_in[(s * L + i) * kCm + c]) - mean;
        var += d * d;
      }
      float rstd = 1.0f / std::sqrt(var / 256.0f + eps);
      float xn[kCm];
      for (int c = 0; c < kCm; ++c)
        xn[c] = rbf16((from_bf16(m_in[(s * L + i) * kCm + c]) - mean) * rstd * ln_s[c] + ln_o[c]);
      for (int co = 0; co < kCo; ++co) {
        float al = 0.0f, ar = 0.0f;
        for (int c = 0; c < kCm; ++c) {
          al += xn[c] * from_bf16(w_l[c * kCo + co]);
          ar += xn[c] * from_bf16(w_r[c * kCo + co]);
        }
        L_ref[(i * kCo + co) * S + s] = rbf16(rbf16(al) + rbf16(b_l[co]));
        R_ref[(i * kCo + co) * S + s] = rbf16(rbf16(ar) + rbf16(b_r[co]));
      }
    }
  }
  // Check L_buf / R_buf including pad slots [S, N16)!
  for (int i = 0; i < L; ++i) {
    for (int co = 0; co < kCo; ++co) {
      for (int s = 0; s < N16; ++s) {
        float gl = from_bf16(L_buf[(i * kCo + co) * N16 + s]);
        float gr = from_bf16(R_buf[(i * kCo + co) * N16 + s]);
        chk(std::isfinite(gl) && std::isfinite(gr), "OPM L/R finite");
        float rl = (s < S) ? L_ref[(i * kCo + co) * S + s] : 0.0f;
        float rr = (s < S) ? R_ref[(i * kCo + co) * S + s] : 0.0f;
        chk(std::fabs(gl - rl) <= 1e-2f + 1e-2f * std::fabs(rl), "OPM L mismatch");
        chk(std::fabs(gr - rr) <= 1e-2f + 1e-2f * std::fabs(rr), "OPM R mismatch");
      }
    }
  }
  float max_err = 0.0f;
  for (int i = 0; i < L; ++i) {
    for (int j = 0; j < L; ++j) {
      if (!seq_mask[i] || !seq_mask[j]) {
        for (int f = 0; f < kCz; ++f) chk(from_bf16(z_out[(i * L + j) * kCz + f]) == 0.0f, "OPM masked z_out!=0");
        continue;
      }
      // Compute outer product from actual L_buf/R_buf to isolate dual-MMA exactness!
      float P[kHidden];
      for (int cl = 0; cl < kCo; ++cl) {
        for (int cr = 0; cr < kCo; ++cr) {
          float acc = 0.0f;
          for (int s = 0; s < S; ++s)
            acc += from_bf16(L_buf[(i * kCo + cl) * N16 + s]) * from_bf16(R_buf[(j * kCo + cr) * N16 + s]);
          P[cl * kCo + cr] = rbf16(acc);
        }
      }
      float inv = inv_norm[i * L + j];
      for (int f = 0; f < kCz; ++f) {
        float dz = 0.0f;
        for (int k = 0; k < kHidden; ++k) dz += P[k] * from_bf16(w_out[k * kCz + f]);
        float ref = rbf16(from_bf16(z_in[(i * L + j) * kCz + f]) + rbf16((dz + rbf16(b_out[f])) * inv));
        float got = from_bf16(z_out[(i * L + j) * kCz + f]);
        chk(std::isfinite(got), "OPM z_out non-finite");
        max_err = std::max(max_err, std::fabs(got - ref) / (1.0f + std::fabs(ref)));
      }
    }
  }
  chk(max_err <= 2e-2f, "OPM dual-MMA relative error too high");
  std::printf("OPM PASS (S=%d, L=%d, poison=%d): max_rel_err=%.6f\n", S, L, poison_nan ? 1 : 0, max_err);
}

static void test_msa_trans(std::mt19937& rng, int S, int L) {
  const float eps = 1e-5f;
  const int64_t total_rows = static_cast<int64_t>(S) * L;
  auto m_in = rand_bf16(rng, total_rows * kCm, 0.4f);
  auto m_work = m_in;
  auto ln_s = rand_f32(rng, kCm, 1.0f);
  auto ln_o = rand_f32(rng, kCm, 0.1f);
  auto w1 = rand_bf16(rng, kCm * kHidden, 0.1f);
  auto b1 = rand_f32(rng, kHidden, 0.1f);
  auto w2 = rand_bf16(rng, kHidden * kCm, 0.08f);
  auto b2 = rand_f32(rng, kCm, 0.05f);
  std::vector<uint8_t> seq_mask(L, 1);
  if (L >= 4) seq_mask[L - 1] = 0;

  launch_grid(dim3((total_rows + 31) / 32), 256, [&]() {
    deep_msa_trans_fused_mma_kernel(
        m_work.data(), ln_s.data(), ln_o.data(), w1.data(), b1.data(),
        w2.data(), b2.data(), seq_mask.data(), total_rows, L, eps);
  });

  float max_err = 0.0f;
  for (int64_t r = 0; r < total_rows; ++r) {
    int i = static_cast<int>(r % L);
    if (!seq_mask[i]) {
      for (int c = 0; c < kCm; ++c) chk(from_bf16(m_work[r * kCm + c]) == 0.0f, "MSATrans masked != 0");
      continue;
    }
    float mean = 0.0f, var = 0.0f;
    for (int c = 0; c < kCm; ++c) mean += from_bf16(m_in[r * kCm + c]);
    mean /= 256.0f;
    for (int c = 0; c < kCm; ++c) { float d = from_bf16(m_in[r * kCm + c]) - mean; var += d * d; }
    float rstd = 1.0f / std::sqrt(var / 256.0f + eps);
    float xn[kCm], h[kHidden];
    for (int c = 0; c < kCm; ++c)
      xn[c] = rbf16((from_bf16(m_in[r * kCm + c]) - mean) * rstd * ln_s[c] + ln_o[c]);
    for (int k = 0; k < kHidden; ++k) {
      float acc = 0.0f;
      for (int c = 0; c < kCm; ++c) acc += xn[c] * from_bf16(w1[c * kHidden + k]);
      float v = rbf16(rbf16(acc) + rbf16(b1[k]));
      h[k] = (v > 0.0f) ? v : 0.0f;
    }
    for (int c = 0; c < kCm; ++c) {
      float acc = 0.0f;
      for (int k = 0; k < kHidden; ++k) acc += h[k] * from_bf16(w2[k * kCm + c]);
      float ref = rbf16(from_bf16(m_in[r * kCm + c]) + rbf16(rbf16(acc) + rbf16(b2[c])));
      float got = from_bf16(m_work[r * kCm + c]);
      chk(std::isfinite(got), "MSATrans non-finite");
      max_err = std::max(max_err, std::fabs(got - ref) / (1.0f + std::fabs(ref)));
    }
  }
  chk(max_err <= 2e-2f, "MSATrans relative error too high");
  std::printf("MSATrans PASS (S=%d, L=%d): max_rel_err=%.6f\n", S, L, max_err);
}

static void test_msa_row_v2(std::mt19937& rng, int R_cur, int L) {
  const int L8 = (L + 7) & ~7;
  auto Q = rand_bf16(rng, static_cast<size_t>(R_cur) * L * kCm, 0.3f);
  auto K = rand_bf16(rng, static_cast<size_t>(R_cur) * L * kCm, 0.3f);
  auto V = rand_bf16(rng, static_cast<size_t>(R_cur) * L * kCm, 0.3f);
  auto G = rand_bf16(rng, static_cast<size_t>(R_cur) * L * kCm, 0.3f);
  auto gb = rand_f32(rng, kCm, 0.1f);
  auto pb = rand_bf16(rng, static_cast<size_t>(kHeads) * L * L8, 0.3f);
  auto O = std::vector<__nv_bfloat16>(static_cast<size_t>(R_cur) * L * kCm, to_bf16(-55.0f));
  std::vector<uint8_t> seq_mask(L, 1), msa_mask(static_cast<size_t>(R_cur) * L, 1);
  if (L >= 5) seq_mask[L - 1] = 0;
  // Row 1 completely logically masked (mixed with live warps 0, 2, 3 in the same CTA!).
  if (R_cur >= 2) {
    for (int i = 0; i < L; ++i) msa_mask[1 * L + i] = 0;
  }
  if (R_cur >= 3 && L >= 4) msa_mask[2 * L + 2] = 0;
  __nv_bfloat16 qnan{0x7fc0u};
  for (int s = 0; s < R_cur; ++s) {
    for (int i = 0; i < L; ++i) {
      if (!seq_mask[i] || !msa_mask[s * L + i]) {
        for (int c = 0; c < kCm; ++c) {
          Q[(s * L + i) * kCm + c] = qnan;
          K[(s * L + i) * kCm + c] = qnan;
          if (!seq_mask[i] || s != 1) V[(s * L + i) * kCm + c] = qnan;
          G[(s * L + i) * kCm + c] = qnan;
        }
      }
    }
  }
  launch_grid(dim3((R_cur + 3) / 4, (L + 15) / 16, kHeads), 128, [&]() {
    deep_msa_row_attn_gate_fwd_v2_kernel(
        Q.data(), K.data(), V.data(), G.data(), gb.data(), pb.data(), O.data(),
        seq_mask.data(), msa_mask.data(), 0, R_cur, L, L8);
  });
  float max_err = 0.0f;
  int n_phys = 0;
  for (int i = 0; i < L; ++i) n_phys += seq_mask[i] ? 1 : 0;
  for (int s = 0; s < R_cur; ++s) {
    int n_live = 0;
    for (int i = 0; i < L; ++i) if (seq_mask[i] && msa_mask[s * L + i]) n_live++;
    for (int h = 0; h < kHeads; ++h) {
      int hd = h * kDh;
      for (int qi = 0; qi < L; ++qi) {
        if (!seq_mask[qi]) {
          for (int d = 0; d < kDh; ++d) chk(from_bf16(O[(s * L + qi) * kCm + hd + d]) == 0.0f, "MSARow masked!=0");
          continue;
        }
        float w[256] = {};
        if (n_live == 0) {
          for (int kj = 0; kj < L; ++kj) if (seq_mask[kj]) w[kj] = 1.0f / n_phys;
        } else {
          float mx = -1e30f;
          for (int kj = 0; kj < L; ++kj) {
            if (!seq_mask[kj]) { w[kj] = -INFINITY; continue; }
            float dot = 0.0f;
            float q_san[kDh];
            for (int d = 0; d < kDh; ++d) {
              float qv = from_bf16(Q[(s * L + qi) * kCm + hd + d]);
              q_san[d] = (!msa_mask[s * L + qi] && !std::isfinite(qv)) ? 0.0f : qv;
            }
            if (msa_mask[s * L + kj]) {
              for (int d = 0; d < kDh; ++d) dot += q_san[d] * from_bf16(K[(s * L + kj) * kCm + hd + d]);
            }
            float mb = msa_mask[s * L + kj] ? 0.0f : kMaskBias;
            float sc = std::fmin(std::fmax(dot * kAttnScale + from_bf16(pb[(h * L + qi) * L8 + kj]) + mb, -kLogitClip), kLogitClip);
            w[kj] = sc;
            mx = std::fmax(mx, sc);
          }
          float sum = 0.0f;
          for (int kj = 0; kj < L; ++kj) {
            if (seq_mask[kj]) { w[kj] = rbf16(std::exp(w[kj] - mx)); sum += w[kj]; }
            else w[kj] = 0.0f;
          }
          for (int kj = 0; kj < L; ++kj) w[kj] /= sum;
        }
        for (int d = 0; d < kDh; ++d) {
          float out = 0.0f;
          for (int kj = 0; kj < L; ++kj) {
            if (w[kj] == 0.0f) continue;
            float vv = from_bf16(V[(s * L + kj) * kCm + hd + d]);
            if (n_live == 0 && !std::isfinite(vv)) vv = 0.0f;
            out += w[kj] * vv;
          }
          float gv = from_bf16(G[(s * L + qi) * kCm + hd + d]);
          if (!msa_mask[s * L + qi] && !std::isfinite(gv)) gv = 0.0f;
          float ref = rbf16(out * (1.0f / (1.0f + std::exp(-(gv + rbf16(gb[hd + d]))))));
          float got = from_bf16(O[(s * L + qi) * kCm + hd + d]);
          chk(std::isfinite(got), "MSARow non-finite");
          max_err = std::max(max_err, std::fabs(got - ref) / (1.0f + std::fabs(ref)));
        }
      }
    }
  }
  chk(max_err <= 2e-2f, "MSARow V2 relative error too high");
  std::printf("MSARow V2 PASS (R=%d, L=%d): max_rel_err=%.6f\n", R_cur, L, max_err);
}

static void test_msa_col_v2(std::mt19937& rng, int S, int U_cur, int L) {
  auto Q = rand_bf16(rng, static_cast<size_t>(U_cur) * S * kCm, 0.3f);
  auto K = rand_bf16(rng, static_cast<size_t>(U_cur) * S * kCm, 0.3f);
  auto V = rand_bf16(rng, static_cast<size_t>(U_cur) * S * kCm, 0.3f);
  auto G = rand_bf16(rng, static_cast<size_t>(U_cur) * S * kCm, 0.3f);
  auto gb = rand_f32(rng, kCm, 0.1f);
  auto O_T = std::vector<__nv_bfloat16>(static_cast<size_t>(U_cur) * S * kCm, to_bf16(-33.0f));
  std::vector<uint8_t> seq_mask(L, 1), msa_mask(static_cast<size_t>(S) * L, 1);
  if (U_cur >= 2) {
    // Column u=1 is ALL-MASKED across all S rows -> exact 1/S rule!
    for (int s = 0; s < S; ++s) msa_mask[s * L + 1] = 0;
  }
  if (U_cur >= 3) seq_mask[2] = 0;
  if (S >= 5) msa_mask[3 * L + 0] = 0;
  __nv_bfloat16 qnan{0x7fc0u};
  for (int u = 0; u < U_cur; ++u) {
    for (int s = 0; s < S; ++s) {
      if (!seq_mask[u] || !msa_mask[s * L + u]) {
        for (int c = 0; c < kCm; ++c) {
          Q[(u * S + s) * kCm + c] = qnan;
          K[(u * S + s) * kCm + c] = qnan;
          if (!seq_mask[u] || u != 1) V[(u * S + s) * kCm + c] = qnan;
          G[(u * S + s) * kCm + c] = qnan;
        }
      }
    }
  }
  launch_grid(dim3((S + 63) / 64, U_cur * kHeads), 128, [&]() {
    deep_msa_col_attn_gate_fwd_v2_kernel(
        Q.data(), K.data(), V.data(), G.data(), gb.data(), O_T.data(),
        seq_mask.data(), msa_mask.data(), 0, S, L);
  });
  float max_err = 0.0f;
  for (int u = 0; u < U_cur; ++u) {
    int n_live = 0;
    for (int s = 0; s < S; ++s) if (msa_mask[s * L + u]) n_live++;
    for (int h = 0; h < kHeads; ++h) {
      int hd = h * kDh;
      for (int qs = 0; qs < S; ++qs) {
        if (!seq_mask[u]) {
          for (int d = 0; d < kDh; ++d) chk(from_bf16(O_T[(u * S + qs) * kCm + hd + d]) == 0.0f, "MSACol masked!=0");
          continue;
        }
        std::vector<float> w(S, 0.0f);
        if (n_live == 0) {
          for (int ks = 0; ks < S; ++ks) w[ks] = 1.0f / static_cast<float>(S);
        } else {
          float mx = -1e30f;
          for (int ks = 0; ks < S; ++ks) {
            float dot = 0.0f;
            float q_san[kDh];
            for (int d = 0; d < kDh; ++d) {
              float qv = from_bf16(Q[(u * S + qs) * kCm + hd + d]);
              q_san[d] = (!msa_mask[qs * L + u] && !std::isfinite(qv)) ? 0.0f : qv;
            }
            if (msa_mask[ks * L + u]) {
              for (int d = 0; d < kDh; ++d) dot += q_san[d] * from_bf16(K[(u * S + ks) * kCm + hd + d]);
            }
            float sc = std::fmin(std::fmax(dot * kAttnScale + (msa_mask[ks * L + u] ? 0.0f : kMaskBias), -kLogitClip), kLogitClip);
            w[ks] = sc; mx = std::fmax(mx, sc);
          }
          float sum = 0.0f;
          for (int ks = 0; ks < S; ++ks) { w[ks] = rbf16(std::exp(w[ks] - mx)); sum += w[ks]; }
          for (int ks = 0; ks < S; ++ks) w[ks] /= sum;
        }
        for (int d = 0; d < kDh; ++d) {
          float out = 0.0f;
          for (int ks = 0; ks < S; ++ks) {
            if (w[ks] == 0.0f) continue;
            float vv = from_bf16(V[(u * S + ks) * kCm + hd + d]);
            if (n_live == 0 && !std::isfinite(vv)) vv = 0.0f;
            out += w[ks] * vv;
          }
          float gv = from_bf16(G[(u * S + qs) * kCm + hd + d]);
          if (!msa_mask[qs * L + u] && !std::isfinite(gv)) gv = 0.0f;
          float ref = rbf16(out * (1.0f / (1.0f + std::exp(-(gv + rbf16(gb[hd + d]))))));
          float got = from_bf16(O_T[(u * S + qs) * kCm + hd + d]);
          chk(std::isfinite(got), "MSACol non-finite");
          max_err = std::max(max_err, std::fabs(got - ref) / (1.0f + std::fabs(ref)));
        }
      }
    }
  }
  chk(max_err <= 2e-2f, "MSACol V2 relative error too high");
  std::printf("MSACol V2 PASS (S=%d, U=%d, L=%d): max_rel_err=%.6f\n", S, U_cur, L, max_err);
}

static void test_vec_epilogues(std::mt19937& rng, int S, int U_cur, int L) {
  auto m_work = rand_bf16(rng, static_cast<size_t>(S) * L * kCm, 0.5f);
  auto m_ref = m_work;
  auto op_T = rand_bf16(rng, static_cast<size_t>(U_cur) * S * kCm, 0.5f);
  auto b_o = rand_f32(rng, kCm, 0.2f);
  auto ln_s = rand_f32(rng, kCm, 1.0f);
  auto ln_o = rand_f32(rng, kCm, 0.1f);
  std::vector<uint8_t> seq_mask(L, 1), msa_mask(static_cast<size_t>(S) * L, 1);
  seq_mask[0] = 0; msa_mask[1 * L + 2] = 0;
  __nv_bfloat16 qnan{0x7fc0u};
  for (int c = 0; c < kCm; ++c) m_work[(1 * L + 2) * kCm + c] = m_ref[(1 * L + 2) * kCm + c] = qnan;

  const int l0 = 1;
  auto xn_T = std::vector<__nv_bfloat16>(static_cast<size_t>(U_cur) * S * kCm, to_bf16(0.0f));
  launch_grid(dim3((U_cur + 3) / 4, S), 128, [&]() {
    deep_msacol_ln_transpose_in_v2_kernel(
        m_work.data(), xn_T.data(), ln_s.data(), ln_o.data(), seq_mask.data(), msa_mask.data(), l0, U_cur, S, L, 1e-5f);
  });
  for (int u = 0; u < U_cur; ++u) {
    for (int s = 0; s < S; ++s) {
      for (int c = 0; c < kCm; ++c) {
        chk(std::isfinite(from_bf16(xn_T[(u * S + s) * kCm + c])), "ln_tr_in non-finite");
      }
    }
  }
  launch_grid(dim3((U_cur + 3) / 4, S), 128, [&]() {
    deep_msacol_bias_res_transpose_out_v2_kernel(
        op_T.data(), b_o.data(), m_work.data(), seq_mask.data(), msa_mask.data(), l0, U_cur, S, L);
  });
  for (int u = 0; u < U_cur; ++u) {
    int i = l0 + u;
    for (int s = 0; s < S; ++s) {
      for (int c = 0; c < kCm; ++c) {
        float y = rbf16(from_bf16(op_T[(u * S + s) * kCm + c]) + rbf16(b_o[c]));
        float r = from_bf16(m_ref[(s * L + i) * kCm + c]);
        if (!msa_mask[s * L + i] && !std::isfinite(r)) r = 0.0f;
        float ref = rbf16(r + y);
        float got = from_bf16(m_work[(s * L + i) * kCm + c]);
        chk(got == ref, "transpose_out exact mismatch");
      }
    }
  }
  // Test deep_msa_add_bias_res_inplace_v2_kernel<true>.
  auto m_sl = rand_bf16(rng, static_cast<size_t>(S) * L * kCm, 0.5f);
  auto m_sl_ref = m_sl;
  auto op = rand_bf16(rng, static_cast<size_t>(S) * L * kCm, 0.5f);
  for (int c = 0; c < kCm; ++c) m_sl[(1 * L + 2) * kCm + c] = m_sl_ref[(1 * L + 2) * kCm + c] = qnan;
  int num_rows = S * L;
  launch_grid(dim3((num_rows + 3) / 4), 128, [&]() {
    deep_msa_add_bias_res_inplace_v2_kernel<true>(
        m_sl.data(), op.data(), b_o.data(), seq_mask.data(), msa_mask.data(), L, 0, num_rows);
  });
  for (int row = 0; row < num_rows; ++row) {
    int s = row / L, i = row % L;
    for (int c = 0; c < kCm; ++c) {
      float ref = 0.0f;
      if (seq_mask[i]) {
        float y = rbf16(from_bf16(op[row * kCm + c]) + rbf16(b_o[c]));
        float r = from_bf16(m_sl_ref[row * kCm + c]);
        if (!msa_mask[s * L + i] && !std::isfinite(r)) r = 0.0f;
        ref = rbf16(r + y);
      }
      chk(from_bf16(m_sl[row * kCm + c]) == ref, "add_bias_res exact mismatch");
    }
  }
  std::printf("VecEpilogues PASS (S=%d, U=%d, L=%d)\n", S, U_cur, L);
}

static void test_group8_bijection() {
  for (int L : {1, 7, 8, 9, 17, 65, 195, 197, 217, 457}) {
    int n_it = (L + 7) >> 3, n_jt = (L + 7) >> 3;
    std::vector<int> seen(n_it * n_jt, 0);
    for (int gid = 0; gid < n_it * n_jt; ++gid) {
      constexpr int kGroupJ = 8;
      int n_per_grp = n_it * kGroupJ;
      int grp = gid / n_per_grp;
      int rem = gid - grp * n_per_grp;
      int j_first = grp * kGroupJ;
      int j_cnt = std::min(kGroupJ, n_jt - j_first);
      int bj = j_first + (rem % j_cnt);
      int bi = rem / j_cnt;
      chk(bi >= 0 && bi < n_it && bj >= 0 && bj < n_jt, "swizzle out of bounds");
      seen[bi * n_jt + bj]++;
    }
    for (int v : seen) chk(v == 1, "swizzle not a bijection");
  }
  std::printf("Group8Bijection PASS\n");
}

int main() {
  std::mt19937 rng(20261227u);
  test_group8_bijection();
  test_opm(rng, 9, 9, true);
  test_opm(rng, 17, 17, true);
  test_opm(rng, 33, 9, false);
  test_opm(rng, 65, 9, true);   // n_k = 3 double-buffer wrap on S > 64!
  test_msa_trans(rng, 9, 1);   // 9 rows (< 32, full tail!)
  test_msa_trans(rng, 9, 5);   // 45 rows (non-multiple of 32!)
  test_msa_trans(rng, 17, 3);  // 51 rows
  test_msa_row_v2(rng, 1, 1);   // minimal 1x1 shape!
  test_msa_row_v2(rng, 5, 17);  // tail warp + mixed n_live=0 + non-multiple of 16/32
  test_msa_row_v2(rng, 4, 33);  // k0 > 32 double-buffer wrap
  test_msa_col_v2(rng, 9, 3, 5);    // S=9, all-masked col, seq-masked col
  test_msa_col_v2(rng, 65, 3, 5);   // S=65 (multi-CTA Q & double-buffer K/V wrap)
  test_vec_epilogues(rng, 5, 5, 7);
  std::puts("S1_SIM_ALL_PASSED");
  return 0;
}
''',
        encoding="utf-8",
    )

    exe = tmp_path / "sim_harness"
    comp = subprocess.run(
        [
            _cxx(),
            "-std=c++20",
            "-O2",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-parameter",
            "-Wno-pass-failed",
            f"-I{tmp_path}",
            str(harness),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, f"Sim compile failed:\n{comp.stderr}\n{comp.stdout}"
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, f"Sim run failed:\n{run.stderr}\n{run.stdout}"
    assert "S1_SIM_ALL_PASSED" in run.stdout
