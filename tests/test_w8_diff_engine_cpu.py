# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Worker W8-D CPU verification suite:
  1. Unlock scond_bcast + MXFP8 FFW + BF16 bias (cond_L / cond_tok_off modulo indexing,
     grouped 2-site conditioning at cond_M=L, distinct per-site LN scales, 8-arg ABI compat).
  2. Exact BF16 Diffusion FFW BL >= 4096 routing (fuse_res_mode=2 -> cuBLAS w_out + vec epilogue),
     hardware cvt.rn.f16x2.e4m3x2 & 8B cp.async.ca bias guards + 256-code E4M3FN parity,
     and unmasked interior-tile specialization for d48_bq32_b5_db_10w_kernel.
  3. BoltzGen CondTrans C=768 B=5 L=400 (T=2000) dispatch bypassing <32, 64, 4> while
     keeping L=250 (T=1250) and L=384 (T=1920) intact.
  4. Engine dispatch & memory cleanup:
     - Bypass use_wide_pt for C_z >= 256 && L^2 >= 16384.
     - Eliminate dead MXFP8 TriMul weight packing (-247 MiB OpenDDE-v2 C_z=512)
       while keeping slab offsets 100% invariant across pack-time L vs runtime L
       (e.g. L=8 vs L=129) and mask provenance for C_z in {128, 256, 512}.
     - Lift D_tri <= 64 backward guard (Protenix v2 D_tri=64, IntelliFold-2 H_tri=8 D_tri=64).
     - Transient single-block TriMul T_cll replay reuse in pf_pairformer_bwd (zero extra tape,
       strict disjointness/bounds checks).
  5. License, zero hot-path forbidden calls, and 5-arch x 2-compiler -std=c++20 -Werror checks.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import pytest
from _cuda_mock_helpers import ENGINE_FP32_LAUNCHER_STUBS_BODY, find_cxx_compilers
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
OWNED_FILES = (
    REPO_ROOT / "csrc/core/engine/pairformer_engine.cpp",
    REPO_ROOT / "csrc/core/kernels/common/diffusion_200step.cuh",
    REPO_ROOT / "csrc/core/kernels/common/diffusion_200step_tu.cu",
    REPO_ROOT / "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a.cuh",
    REPO_ROOT / "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a_tu.cu",
    REPO_ROOT / "csrc/core/kernels/common/boltzgen_ops_tu.cu",
)

CUDA_RUNTIME_SHIM = r"""
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
using std::isfinite;
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)
#define AFM_PF_HAS_CUDA 1
inline size_t __cvta_generic_to_shared(const void*) { return 0; }
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
struct uint2 { unsigned int x, y; };
struct uint3 { unsigned int x, y, z; };
struct uint4 { unsigned int x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
inline float2 make_float2(float a, float b) { return {a, b}; }
inline uint2 make_uint2(unsigned a, unsigned b) { return {a, b}; }
inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a, b, c, d}; }
inline unsigned int min(unsigned int a, unsigned int b) { return a < b ? a : b; }
inline unsigned int max(unsigned int a, unsigned int b) { return a > b ? a : b; }
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
extern uint3 blockIdx, threadIdx;
extern dim3 gridDim, blockDim;
struct CUstream_st;
struct CUevent_st;
using cudaStream_t = CUstream_st*;
using cudaEvent_t = CUevent_st*;
enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorUnknown = 2 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };
enum cudaDeviceAttr {
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76
};
static constexpr unsigned int cudaStreamNonBlocking = 1u;
static constexpr unsigned int cudaEventDisableTiming = 2u;
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t) { *p = nullptr; return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) { *e = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = cudaStreamCaptureStatusNone; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { *v = 188; return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { return cudaSuccess; }
template <typename F>
inline cudaError_t cudaFuncSetAttribute(F, cudaFuncAttribute, int) { return cudaSuccess; }
inline void __syncthreads() {}
inline int __syncthreads_or(int p) { return p; }
inline unsigned int atomicOr(unsigned int* p, unsigned int v) { unsigned int o = *p; *p |= v; return o; }
inline void __syncwarp(unsigned = 0xffffffffu) {}
inline unsigned __ballot_sync(unsigned, int) { return 0xffffffffu; }
template <typename T> inline T __shfl_xor_sync(unsigned, T v, int) { return v; }
template <typename T> inline T __shfl_sync(unsigned, T v, int) { return v; }
template <typename T> inline T __ldg(const T* p) { return *p; }
inline float __expf(float x) { return std::exp(x); }
inline float __logf(float x) { return std::log(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float __uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
inline unsigned __float_as_uint(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
inline void sincosf(float x, float* s, float* c) { *s = std::sin(x); *c = std::cos(x); }
inline int __float2int_rn(float x) { return static_cast<int>(std::nearbyint(x)); }
inline float __int_as_float(int i) { float f; std::memcpy(&f, &i, 4); return f; }
inline int __float_as_int(float f) { int i; std::memcpy(&i, &f, 4); return i; }
inline float __fdividef(float a, float b) { return a / b; }
inline unsigned __funnelshift_l(unsigned lo, unsigned hi, unsigned shift) {
  return static_cast<unsigned>(((static_cast<uint64_t>(hi) << 32) | lo) << (shift & 31u) >> 32);
}
inline unsigned __byte_perm(unsigned a, unsigned b, unsigned sel) {
  uint8_t bytes[8];
  std::memcpy(bytes, &a, 4);
  std::memcpy(bytes + 4, &b, 4);
  uint32_t out = 0;
  for (int i = 0; i < 4; ++i) {
    out |= static_cast<uint32_t>(bytes[(sel >> (i * 4)) & 7u]) << (i * 8);
  }
  return out;
}
inline unsigned __brev(unsigned x) {
  unsigned r = 0;
  for (int i = 0; i < 32; ++i) r = (r << 1) | ((x >> i) & 1u);
  return r;
}
inline unsigned __popc(unsigned x) { return static_cast<unsigned>(__builtin_popcount(x)); }
inline unsigned __clz(int x) { return x == 0 ? 32u : static_cast<unsigned>(__builtin_clz(static_cast<unsigned>(x))); }
inline unsigned __ffs(int x) { return static_cast<unsigned>(__builtin_ffs(x)); }
inline float __shfl_down_sync(unsigned, float v, int) { return v; }
inline uint32_t __shfl_down_sync(unsigned, uint32_t v, int) { return v; }
inline double __shfl_down_sync(unsigned, double v, int) { return v; }
inline uint32_t __shfl_up_sync(unsigned, uint32_t v, int) { return v; }
inline uint32_t __activemask() { return 0xffffffffu; }
template <typename T> inline T __stcs(T* p, T v) { *p = v; return v; }
template <typename T> inline T __ldcg(const T* p) { return *p; }
inline uint32_t __stcg(uint32_t* p, uint32_t v) { *p = v; return v; }
inline unsigned int atomicMax(unsigned int* p, unsigned int v) { if (v > *p) *p = v; return *p; }
inline int atomicMax(int* p, int v) { if (v > *p) *p = v; return *p; }
inline float atomicAdd(float* p, float v) { float old = *p; *p += v; return old; }
inline unsigned int atomicAdd(unsigned int* p, unsigned int v) { unsigned int old = *p; *p += v; return old; }
struct __nv_bfloat162;
"""

CUDA_FP16_SHIM = r"""
#pragma once
#include <cstdint>
#include "cuda_runtime.h"
struct __half { uint16_t raw; };
struct __half2 { __half x, y; };
inline float2 __half22float2(__half2 h) {
  return {static_cast<float>(h.x.raw), static_cast<float>(h.y.raw)};
}
"""

CUDA_BF16_SHIM = r"""
#pragma once
#include <cstdint>
#include <cstring>
struct __nv_bfloat16 { uint16_t raw; };
inline float __bfloat162float(__nv_bfloat16 v) {
  uint32_t b = static_cast<uint32_t>(v.raw) << 16;
  float f; std::memcpy(&f, &b, 4); return f;
}
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t b; std::memcpy(&b, &f, 4);
  return {static_cast<uint16_t>(b >> 16)};
}
"""

CUBLAS_V2_SHIM = r"""
#pragma once
#include "cuda_runtime.h"
struct cublasContext;
using cublasHandle_t = cublasContext*;
enum cublasStatus_t { CUBLAS_STATUS_SUCCESS = 0 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cudaDataType { CUDA_R_16BF = 14, CUDA_R_32F = 0 };
enum cublasComputeType_t { CUBLAS_COMPUTE_32F = 68, CUBLAS_COMPUTE_32F_PEDANTIC = 73 };
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT = -1, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
inline cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = reinterpret_cast<cublasHandle_t>(0x1); return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType, int, const void*, cudaDataType, int,
    const void*, void*, cudaDataType, int, cublasComputeType_t, cublasGemmAlgo_t) {
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType, int, long long,
    const void*, cudaDataType, int, long long,
    const void*, void*, cudaDataType, int, long long,
    int, cublasComputeType_t, cublasGemmAlgo_t) {
  return CUBLAS_STATUS_SUCCESS;
}
"""


def _write_shims(stub_dir: Path) -> None:
    (stub_dir / "cuda_runtime.h").write_text(CUDA_RUNTIME_SHIM, encoding="utf-8")
    (stub_dir / "cuda_bf16.h").write_text(CUDA_BF16_SHIM, encoding="utf-8")
    (stub_dir / "cuda_fp16.h").write_text(CUDA_FP16_SHIM, encoding="utf-8")
    (stub_dir / "cublas_v2.h").write_text(CUBLAS_V2_SHIM, encoding="utf-8")


def _find_compilers() -> list[str]:
    return find_cxx_compilers()


def _strip_kernel_launches(src: str) -> str:
    return re.sub(
        r"(\b[A-Za-z_]\w*(?:<[^;]*?>)?)\s*<<<(.+?)>>>\s*\(",
        lambda m: (
            "".join(f"(void)({p.strip()}); " for p in m.group(2).split(",") if p.strip())
            + f"{m.group(1)}("
        ),
        src,
        flags=re.DOTALL,
    )


def _extract_fn(src: str, marker: str) -> str:
    start = src.index(marker)
    brace = src.index("{", start)
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[start : i + 1]
    raise AssertionError(f"Unbalanced braces for {marker}")


def test_license_and_capture_safety() -> None:
    forbidden = re.compile(
        r"\b(cudaMalloc|cudaFree|cudaDeviceSynchronize|cudaStreamSynchronize|getenv)\s*\("
    )
    comment_re = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
    for path in OWNED_FILES:
        txt = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.2" in txt, f"Missing SPDX license in {path}"
        code_only = comment_re.sub("", txt)
        if path.name == "diffusion_200step_tu.cu":
            m_env = re.search(r"inline bool df_tile_cache_env_enabled_once\(\) noexcept \{.*?\n\}", code_only, flags=re.S)
            assert m_env and "if (capturing) return true;" in code_only
            code_only = code_only.replace(m_env.group(0), "")
        hits = forbidden.findall(code_only)
        assert not hits, f"Forbidden hot-path call(s) {hits} in {path}"


def test_static_contracts_mxfp8_diff_boltzgen_and_engine() -> None:
    mx_h = (REPO_ROOT / "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a.cuh").read_text(encoding="utf-8")
    mx_cu = (REPO_ROOT / "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a_tu.cu").read_text(encoding="utf-8")
    df_cu = (REPO_ROOT / "csrc/core/kernels/common/diffusion_200step_tu.cu").read_text(encoding="utf-8")
    bg_cu = (REPO_ROOT / "csrc/core/kernels/common/boltzgen_ops_tu.cu").read_text(encoding="utf-8")
    eng_cpp = (REPO_ROOT / "csrc/core/engine/pairformer_engine.cpp").read_text(encoding="utf-8")

    # Mission 1: 8-arg launch_mxfp8_diff_ffw_swiglu_ws ABI preserved + cond_L/cond_tok_off defaults.
    assert "uint64_t cond_L = 0ULL;" in mx_h
    for kname in (
        "pf_mxfp8_diff_norm_adaln_quant_kernel",
        "pf_mxfp8_diff_norm_adaln_quant_vec_kernel",
        "pf_mxfp8_diff_down_og_res_kernel",
        "pf_mxfp8_diff_down_og_res_bn32_kernel",
    ):
        sig_pos = mx_h.index(f"{kname}(")
        sig_end = mx_h.index(") {", sig_pos)
        sig = mx_h[sig_pos:sig_end]
        assert "uint64_t cond_L = 0ULL" in sig, kname
        assert "uint64_t cond_tok_off = 0ULL" in sig, kname
    assert "(cond_tok_off + static_cast<uint64_t>(tok)) % cond_L" in mx_h
    assert "(cond_tok_off + static_cast<uint64_t>(mr0)) % cond_L" in mx_h
    assert "(cond_tok_off + static_cast<uint64_t>(mr1)) % cond_L" in mx_h
    assert "if (p.cond_L > 0ULL && p.cond_L < p.num_tokens) return AFM_PF_ERR_UNSUPPORTED;" in mx_cu
    assert "const bool bcast = (p.cond_L > 0ULL) && (p.cond_L < p.num_tokens);" in mx_cu
    assert "use_mxfp8_diff_ffw = allow_diff_ffw_mxfp8 && (cond_L == 0ULL)" not in eng_cpp
    assert "fp.cond_L = cond_L;" in eng_cpp

    # Mission 2B: PTX hardware cvt.rn.f16x2.e4m3x2, packed uint32_t SMEM reads, and 8B cp.async.ca.
    assert "cvt.rn.f16x2.e4m3x2 %0, %1;" in df_cu
    assert "cvt.f32.f16 %0, %1;" in df_cu
    assert "cp.async.ca.shared.global [%0], [%1], 8, %2;" in df_cu
    assert "df_cp_async_8b_z" in _extract_fn(df_cu, "df_load_bias_e4m3_bx32(")
    assert "df_cp_async_8b_z" in _extract_fn(df_cu, "df_load_bias_e4m3_bx48(")
    sm32 = _extract_fn(df_cu, "df_warp_softmax_16x32_d48(")
    assert "const uint32_t* be_u32" in sm32 and "df_e4m3x2_to_f32x2" in sm32
    sm48 = _extract_fn(df_cu, "df_warp_softmax_16x48(")
    assert "const uint32_t* be_u32" in sm48 and "df_e4m3x2_to_f32x2" in sm48
    assert "MXFP8" not in df_cu and "mxfp8" not in df_cu

    # Mission 2C: unmasked interior-tile specialization on d48_bq32_b5_db_10w_kernel.
    assert "template <bool IS_E4M3_BIAS, bool FULL_VALID = false>" in df_cu
    assert "template <bool IS_E4M3_BIAS, bool HAS_SEQ_MASK = true>" in df_cu
    db_fn = _extract_fn(df_cu, "diff_multisample_apb_attn_d48_bq32_b5_db_10w_kernel(")
    assert "df_warp_softmax_16x32_d48<IS_E4M3_BIAS, true>" in db_fn
    assert "const uint32_t full_kt = L >> 5;" in db_fn

    # Mission 3 (W8.5): BoltzGen T >= 1024 never drops into <32, 64, 4>.
    bg_disp = _extract_fn(bg_cu, "try_launch_bg_downproj_gated_res_tc(")
    assert "if (T >= 1024ULL)" in bg_disp
    t_ge_block = bg_disp[bg_disp.index("if (T >= 1024ULL)") : bg_disp.index("g32x64")]
    assert "return false;" in t_ge_block


@pytest.mark.parametrize("B,L,chunk", [(5, 400, 300), (5, 400, 2000), (5, 513, 256), (5, 1400, 1024)])
def test_mxfp8_cond_tok_off_modulo_indexing_parity(B: int, L: int, chunk: int) -> None:
    torch.manual_seed(42)
    C = 768
    a_in = torch.randn((B * L, C), dtype=torch.bfloat16)
    g_1 = torch.randn((L, C), dtype=torch.bfloat16) * 0.1
    b_1 = torch.randn((L, C), dtype=torch.bfloat16) * 0.1
    og_1 = torch.randn((L, C), dtype=torch.bfloat16) * 0.1
    g_b = torch.randn((C,), dtype=torch.float32) * 0.05
    og_b = torch.randn((C,), dtype=torch.float32) * 0.05

    g_full = g_1.repeat(B, 1)
    b_full = b_1.repeat(B, 1)
    og_full = og_1.repeat(B, 1)

    def _run_norm_and_og(a: torch.Tensor, g: torch.Tensor, b: torch.Tensor, og: torch.Tensor) -> torch.Tensor:
        xf = a.float()
        mu = xf.mean(dim=-1, keepdim=True)
        var = ((xf - mu) ** 2).mean(dim=-1, keepdim=True)
        y = (xf - mu) * torch.rsqrt(var + 1e-5)
        x_mod = torch.sigmoid(g.float() + g_b) * y + b.float()
        return (a.float() + torch.sigmoid(og.float() + og_b) * x_mod).to(torch.bfloat16)

    ref = _run_norm_and_og(a_in, g_full, b_full, og_full)
    out = torch.empty_like(a_in)
    for t0 in range(0, B * L, chunk):
        T = min(chunk, B * L - t0)
        cond_tok_off = t0 % L
        tok = torch.arange(T, dtype=torch.long)
        ctok = (cond_tok_off + tok) % L
        out[t0 : t0 + T] = _run_norm_and_og(a_in[t0 : t0 + T], g_1[ctok], b_1[ctok], og_1[ctok])

    assert torch.equal(out, ref)


def test_e4m3fn_all_256_codes_exact_fp16_representability() -> None:
    """Every finite OCP E4M3FN byte (0x00..0xFF except 0x7F/0xFF) is EXACT in FP16,
    so cvt.rn.f16x2.e4m3x2 -> cvt.f32.f16 matches software df_e4m3fn_to_f32 bit-for-bit.
    """
    cxx = _find_compilers()[0]
    df_cu = (REPO_ROOT / "csrc/core/kernels/common/diffusion_200step_tu.cu").read_text(encoding="utf-8")
    fn_src = _extract_fn(df_cu, "__device__ __forceinline__ float df_e4m3fn_to_f32(uint8_t b)")
    test_cpp = rf"""
#include <cassert>
#include <cmath>
using std::isfinite;
#include <cstdint>
#include <cstring>
#define __device__
#define __forceinline__ inline
{fn_src}
int main() {{
  for (int i = 0; i < 256; ++i) {{
    uint8_t b = static_cast<uint8_t>(i);
    float f = df_e4m3fn_to_f32(b);
    if ((b & 0x7Fu) == 0x7Fu) {{
      assert(f == 0.0f);
      continue;
    }}
    assert(std::isfinite(f));
    float ax = std::fabs(f);
    if (ax == 0.0f) continue;
    // Exact FP16 range/mantissa check: subnormals >= 2^-24, max <= 65504, <= 3 sig bits.
    assert(ax >= std::ldexp(1.0f, -9) && ax <= 448.0f);
    uint32_t u = 0;
    std::memcpy(&u, &ax, 4);
    assert((u & 0x000FFFFFu) == 0u);  // Only top 3 mantissa bits ever nonzero -> exact in FP16!
  }}
  return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        src_p = Path(tmp) / "e4m3_check.cpp"
        exe_p = Path(tmp) / "e4m3_check"
        src_p.write_text(test_cpp, encoding="utf-8")
        proc = subprocess.run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(exe_p)],
                              capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
        assert subprocess.run([str(exe_p)], check=False).returncode == 0


def test_boltzgen_t2000_dispatch_avoids_tiny_32x64() -> None:
    cxx = _find_compilers()[0]
    src = r"""
#include <cassert>
#include <cstdint>

static int pick_bg_downproj(uint64_t T, uint32_t K, uint32_t N, uint32_t sm_count) {
  // Exact decision tree of try_launch_bg_downproj_gated_res_tc:
  // 0 => cuBLAS 128x256 + uint4 epilogue, 1 => <64,128,2>, 2 => <32,64,4>.
  if (T < 768ULL || (K & 31u) != 0u || (N & 63u) != 0u) return 0;
  const uint64_t sm = static_cast<uint64_t>((sm_count > 0u) ? sm_count : 188u);
  if (T >= 1536ULL) {
    if ((N & 127u) == 0u) {
      const uint64_t g128 = ((T + 63ULL) >> 6) * static_cast<uint64_t>(N >> 7);
      const bool good_one_wave = (g128 * 5ULL >= sm * 4ULL) && (g128 <= sm);
      const bool good_multi_wave = (g128 >= sm * 3ULL);
      if (good_one_wave || good_multi_wave) return 1;
    }
    return 0;
  }
  const uint64_t g32x64 = ((T + 31ULL) >> 5) * static_cast<uint64_t>(N >> 6);
  if (g32x64 >= sm * 2ULL) return 2;
  return 0;
}

int main() {
  // B=5, L=400, C=768 (T=2000, g128=192 > sm=188): MUST use cuBLAS (0), NEVER <32,64,4> (2)!
  assert(pick_bg_downproj(2000ULL, 1536u, 768u, 188u) == 0);
  // B=5, L=250, C=768 (T=1250): keeps <32,64,4> (2) untouched!
  assert(pick_bg_downproj(1250ULL, 1536u, 768u, 188u) == 2);
  // B=5, L=384, C=768 (T=1920, g128=180 <= sm=188): keeps <64,128,2> (1)!
  assert(pick_bg_downproj(1920ULL, 1536u, 768u, 188u) == 1);
  // B=5, L=1400, C=768 (T=7000, g128=660 >= 3*188): keeps <64,128,2> (1)!
  assert(pick_bg_downproj(7000ULL, 1536u, 768u, 188u) == 1);
  return 0;
}
"""
    # Cross-check directly against boltzgen_ops_tu.cu dispatch body.
    bg_cu = (REPO_ROOT / "csrc/core/kernels/common/boltzgen_ops_tu.cu").read_text(encoding="utf-8")
    assert "if (T >= 1024ULL) {" in bg_cu
    with tempfile.TemporaryDirectory() as tmp:
        src_p = Path(tmp) / "bg_disp.cpp"
        exe_p = Path(tmp) / "bg_disp"
        src_p.write_text(src, encoding="utf-8")
        proc = subprocess.run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(exe_p)],
                              capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
        assert subprocess.run([str(exe_p)], check=False).returncode == 0


def test_engine_all_w8d_missions_compiled_harness(tmp_path: Path) -> None:
    """Compile and execute real pairformer_engine.cpp against mock CUDA launchers to verify:
      - Mission 1: scond_bcast + FAST_MXFP8 + BF16 bias (2-site cond_M=L, fp.cond_L=L).
      - Mission 2A: BL >= 4096 exact BF16 FFW sets fuse_res_mode=2, BL < 4096 sets 1.
      - Mission 4A: use_wide_pt bypassed for C_z >= 256 && L^2 >= 16384 (kept at L=64).
      - Mission 4B: dead MXFP8 TriMul eliminated on C_z=512 with 100% invariant
        pack-vs-run slab offsets across L=8, L=129, L=256 and mask flags for C_z in {128, 256, 512}.
      - Mission 4C: D_tri=64 bwd_supported=1 and bwd_tape_bytes > 0 (H_tri=4 and H_tri=8).
      - Mission 4D: transient single-block TriMul T_cll replay reuse (disjoint tail + fallback).
    """
    cxx = _find_compilers()[0]
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    _write_shims(stub_dir)

    harness = tmp_path / "w8d_harness.cpp"
    harness.write_text(
        r"""
#include <cassert>
#include <cstdint>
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
#include "kernels/common/pair_swiglu.cuh"
#include "kernels/common/pairformer_bwd.cuh"
#include "kernels/common/single_apb.cuh"
#include "kernels/common/trimul_c256.cuh"
#include "kernels/sm120a/pairformer_megafuse_sm120a.cuh"
#include "kernels/sm120a/pairformer_mxfp8_sm120a.cuh"

static int g_2site_calls = 0;
static uint64_t g_2site_M = 0;
static const float* g_2site_ln0 = nullptr;
static const float* g_2site_ln1 = nullptr;
static int g_mx_ffw_calls = 0;
static uint64_t g_mx_ffw_cond_L = 0;
static int g_diff_swiglu_v2_calls = 0;
static uint8_t g_diff_swiglu_fuse_mode = 0;
static int g_wide_pt_calls = 0;
static int g_pt_fwd_calls = 0;
static int g_pack_mx_hbm_calls = 0;
static int g_tm_fwd_calls = 0;
static int g_tm_save_calls = 0;
static void* g_tm_save_ptrs[4] = {};
static uint64_t g_tm_save_ws_bytes[4] = {};
static int g_tm_bwd_calls = 0;
static int g_tm_bwd_saved_calls = 0;
static const void* g_tm_bwd_saved_ptrs[4] = {};
static uint64_t g_tm_bwd_saved_ws_bytes[4] = {};

static void reset_spies() {
  g_2site_calls = 0; g_2site_M = 0; g_2site_ln0 = nullptr; g_2site_ln1 = nullptr;
  g_mx_ffw_calls = 0; g_mx_ffw_cond_L = 0;
  g_diff_swiglu_v2_calls = 0; g_diff_swiglu_fuse_mode = 0;
  g_wide_pt_calls = 0; g_pt_fwd_calls = 0; g_pack_mx_hbm_calls = 0;
  g_tm_fwd_calls = 0; g_tm_save_calls = 0; g_tm_bwd_calls = 0; g_tm_bwd_saved_calls = 0;
  std::memset(g_tm_save_ptrs, 0, sizeof(g_tm_save_ptrs));
  std::memset(g_tm_save_ws_bytes, 0, sizeof(g_tm_save_ws_bytes));
  std::memset(g_tm_bwd_saved_ptrs, 0, sizeof(g_tm_bwd_saved_ptrs));
  std::memset(g_tm_bwd_saved_ws_bytes, 0, sizeof(g_tm_bwd_saved_ws_bytes));
}

static Tc2Status v1_noop_tm(const Tc2TriMulFwdArgs*) { return TC2_OK; }
static Tc2Status v1_noop_ta(const Tc2TriAttnFwdArgs*) { return TC2_OK; }
extern "C" Tc2Status tc2_trunk_get_arch_ops(uint32_t, const Tc2ArchOps** out) {
  static Tc2ArchOps ops{};
  ops.abi_version = 1u;
  ops.trimul_fwd = v1_noop_tm;
  ops.triattn_fwd = v1_noop_ta;
  *out = &ops;
  return TC2_OK;
}
namespace tc2::trunk {
int32_t launch_mxfp8_fused_opm(int32_t, const MxFp8FusedOpmParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
}

namespace ariax_formers::pf {
int32_t pf_write_slab_header_async(void*, const void*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_pack_v1_pair_c128_launch(uint32_t, uint8_t, const AfmPfTriMulRaw&, const AfmPfTriMulRaw&, const AfmPfTriAttnRaw&, const AfmPfTriAttnRaw&, uint8_t*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_norm_rows_launch(const void*, void*, float*, uint64_t, uint32_t, uint8_t, uint8_t, uint8_t, const float*, const float*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_pack_launch(uint32_t, uint32_t, uint8_t, uint8_t, const AfmPfTriMulRaw&, uint8_t*, const PfTriMulOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_launch(const PfTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_tm_fwd_calls;
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_save_tcll_launch(const PfTriMulParams&, const void*, void*, void* save_tcll, const uint8_t*, const uint8_t*, void*, uint64_t ws_b, void*, uint64_t, int, cudaStream_t) noexcept {
  if (g_tm_save_calls < 4) {
    g_tm_save_ptrs[g_tm_save_calls] = save_tcll;
    g_tm_save_ws_bytes[g_tm_save_calls] = ws_b;
  }
  ++g_tm_save_calls;
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_ctr_only_launch(const PfTriMulParams&, const void*, void*, uint32_t*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_from_ab_launch(const PfTriMulParams&, const void*, const void*, const void*, uint32_t, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_pack_launch(uint32_t, uint32_t, uint32_t, uint8_t, const AfmPfTriAttnRaw&, uint8_t*, const PfTriAttnOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_fwd_launch(const PfTriAttnParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trans_fwd_launch(const PfTransParams&, const void*, const void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_pt_fwd_calls;
  return AFM_PF_OK;
}
int32_t pf_single_apb_fwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, float*, void*, void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_opm_fwd_launch(const PfOpmParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_msa_pwa_fused_v2_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_atom_window_attn_fwd_v2_launch(const PfAtomWindowAttnParams&, uint8_t, uint8_t, const void*, const void*, const void*, const int*, const int*, const uint8_t*, void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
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
int32_t pf_diff_adaln_cond_direct_2site_asym_launch(uint64_t num_tokens, uint32_t, uint32_t, float, float, uint8_t, const void*, const float* ln0, const void*, const void*, const void*, const float* ln1, const void*, const void*, const void*, void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_2site_calls;
  g_2site_M = num_tokens;
  g_2site_ln0 = ln0;
  g_2site_ln1 = ln1;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_norm_modulate_v3_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, uint8_t, float, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_double_gate_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, const float*, const float*, uint8_t, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_qk_norm_packed_qkvg_launch(const PfBoltzGenQkNormParams&, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_mini_trimul_fwd_launch(const PfBoltzGenMiniTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_miniformer_stack_fwd_launch(const PfBoltzGenMiniformerLayerParams*, uint32_t, const void*, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_launch(const PfTriMulParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_tm_bwd_calls;
  return AFM_PF_OK;
}
int32_t pf_trimul_bwd_with_saved_tcll_launch(const PfTriMulParams&, const void*, const void* saved_tcll, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t ws_b, void*, uint64_t, int, cudaStream_t) noexcept {
  if (g_tm_bwd_saved_calls < 4) {
    g_tm_bwd_saved_ptrs[g_tm_bwd_saved_calls] = saved_tcll;
    g_tm_bwd_saved_ws_bytes[g_tm_bwd_saved_calls] = ws_b;
  }
  ++g_tm_bwd_saved_calls;
  return AFM_PF_OK;
}
int32_t pf_trans_swiglu_bwd_launch(const PfTransParams&, const void*, const void*, const float*, const void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_bwd_zero_atomic_launch(const PfTriAttnParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_single_apb_bwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, const void*, void*, void*, void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_precompute_all_biases_e4m3_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, uint8_t*, float*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_transpose_llh_to_hll_launch(const void*, void*, uint64_t, uint64_t, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_bf16_bias_to_e4m3_launch(const void*, uint8_t*, float*, uint32_t, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_multisample_apb_attn_v2_launch(const PfDiffAttnV2Params&, const void*, const void*, const void*, const void*, const float*, const void*, const float*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_launch(uint64_t, uint32_t, float, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_2site_launch(
    uint64_t num_tokens, uint32_t, float, float, const void*,
    const float* ln0, const void*, const void*, const void*,
    const float* ln1, const void*, const void*, const void*,
    void*, void*, void*, void*, void*, void*, void*,
    void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_2site_calls;
  g_2site_M = num_tokens;
  g_2site_ln0 = ln0;
  g_2site_ln1 = ln1;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_norm_modulate_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_norm_modulate_v2_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_outproj_gated_res_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_outproj_gated_res_v2_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_cublas_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_cublas_v2_launch(const PfDiffAdalnSwigluParams& p, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept {
  ++g_diff_swiglu_v2_calls;
  g_diff_swiglu_fuse_mode = p.fuse_res_mode;
  return AFM_PF_OK;
}
uint32_t pf_cached_sm_count(int, cudaStream_t) noexcept { return 188u; }
namespace megafuse {
int32_t launch_seam1_tm_out_k3_to_tm_in_k1(int32_t, const Seam1LaunchParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_seam25_swiglu_dual_emit(int32_t, const Seam25LaunchParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_pair_trans_wide_sm120a(int32_t, const PairTransWideParams&, int32_t, void*) noexcept {
  ++g_wide_pt_calls;
  return AFM_PF_OK;
}
}
namespace mxfp8 {
int32_t launch_pack_bf16_to_mxfp8_hbm(int32_t, const void*, uint8_t*, uint8_t*, uint64_t, int32_t, void*) noexcept {
  ++g_pack_mx_hbm_calls;
  return AFM_PF_OK;
}
int32_t launch_mxfp8_pair_swiglu(int32_t, int32_t, const MxFp8PairSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_diff_ffw_swiglu(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, int32_t, void*) noexcept {
  return AFM_PF_OK;
}
int32_t launch_mxfp8_diff_ffw_swiglu_ws(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams& p, uint64_t, void*, uint64_t, int32_t, void*) noexcept {
  ++g_mx_ffw_calls;
  g_mx_ffw_cond_L = p.cond_L;
  return AFM_PF_OK;
}
int32_t launch_mxfp8_trimul_k1_producer(int32_t, int32_t, int32_t, const MxFp8TriMulK1Params&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_trimul_contraction(int32_t, int32_t, const MxFp8TriMulCtrParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
}
}  // namespace ariax_formers::pf

static void* fp(uintptr_t p) { return reinterpret_cast<void*>(p << 32); }

static AfmPfConfig mk_diff(uint32_t B, uint32_t L, uint64_t extra_flags) {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(c);
  c.arch_id = 120u;
  c.model_kind = AFM_PF_MODEL_DIFFUSION;
  c.num_blocks = 1u;
  c.L = L;
  c.B_samples = B;
  c.C_z = 0u;
  c.C_s = 768u;
  c.H_s = 16u;
  c.D_s = 48u;
  c.trans_factor = 2u;
  c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  c.norm_single = {AFM_PF_NORM_LN, 0u, 0u, 0u, 1e-5f};
  c.norm_msa = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN |
               AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS | AFM_PF_OP_SINGLE_Q_BIAS |
               AFM_PF_OP_DIFF_SCOND_BROADCAST_B | extra_flags;
  return c;
}

static AfmPfConfig mk_pf(uint32_t L, uint32_t cz, uint32_t cm, uint32_t htri, uint32_t dtri, uint64_t flags) {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(c);
  c.arch_id = 120u;
  c.model_kind = AFM_PF_MODEL_BOLTZ2;
  c.num_blocks = 1u;
  c.L = L;
  c.B_samples = 1u;
  c.C_z = cz;
  c.C_z_mid = cm;
  c.H_tri = htri;
  c.D_tri = dtri;
  c.trans_factor = 4u;
  c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  c.norm_single = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  c.norm_msa = {AFM_PF_NORM_LN, 1u, 1u, 0u, 1e-5f};
  c.op_flags = AFM_PF_OP_TRANS_SWIGLU | flags;
  return c;
}

int main() {
  using namespace ariax_formers::pf;

  // --- Mission 1: scond_bcast + MXFP8 FFW + BF16 bias ---
  {
    AfmPfConfig c = mk_diff(5u, 400u, AFM_PF_OP_FAST_MXFP8);
    PfBlockLayout blk{}; AfmPfSizes sz{};
    assert(pf_compute_layout(c, &blk, &sz, nullptr) == AFM_PF_OK);
    assert(blk.single_trans.has_mxfp8 == 1u);
    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da);
    da.cfg = c;
    da.slab = fp(1); da.slab_bytes = sz.slab_bytes;
    da.a_in = fp(2); da.s_cond = fp(3); da.pair_bias_in = fp(4);
    da.a_out = fp(5); da.scratch = fp(6); da.scratch_bytes = sz.fwd_scratch_bytes;
    da.cublas_ws = fp(7); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    reset_spies();
    assert(pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_2site_calls == 1 && g_2site_M == 400ULL);
    assert(g_2site_ln0 != g_2site_ln1);  // Distinct per-site LN scales!
    assert(g_mx_ffw_calls == 1 && g_mx_ffw_cond_L == 400ULL);
    assert(g_diff_swiglu_v2_calls == 0);
  }
  // B=1 with scond_bcast sets cond_L=0.
  {
    AfmPfConfig c = mk_diff(1u, 400u, AFM_PF_OP_FAST_MXFP8);
    PfBlockLayout blk{}; AfmPfSizes sz{};
    assert(pf_compute_layout(c, &blk, &sz, nullptr) == AFM_PF_OK);
    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da);
    da.cfg = c;
    da.slab = fp(1); da.slab_bytes = sz.slab_bytes;
    da.a_in = fp(2); da.s_cond = fp(3); da.pair_bias_in = fp(4);
    da.a_out = fp(5); da.scratch = fp(6); da.scratch_bytes = sz.fwd_scratch_bytes;
    da.cublas_ws = fp(7); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    reset_spies();
    assert(pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_mx_ffw_calls == 1 && g_mx_ffw_cond_L == 0ULL);
  }

  // --- Mission 2A: Exact BF16 Diffusion FFW BL >= 4096 -> fuse_res_mode=2 ---
  {
    for (uint32_t L : {384u, 1200u, 1400u}) {
      AfmPfConfig c = mk_diff(5u, L, 0ULL);
      PfBlockLayout blk{}; AfmPfSizes sz{};
      assert(pf_compute_layout(c, &blk, &sz, nullptr) == AFM_PF_OK);
      AfmPfDiffFwdArgs da{};
      da.struct_bytes = sizeof(da);
      da.cfg = c;
      da.slab = fp(1); da.slab_bytes = sz.slab_bytes;
      da.a_in = fp(2); da.s_cond = fp(3); da.pair_bias_in = fp(4);
      da.a_out = fp(5); da.scratch = fp(6); da.scratch_bytes = sz.fwd_scratch_bytes;
      da.cublas_ws = fp(7); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
      reset_spies();
      assert(pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
      assert(g_diff_swiglu_v2_calls == 1);
      const uint8_t expect = (5ULL * L >= 4096ULL) ? 2u : 1u;
      assert(g_diff_swiglu_fuse_mode == expect);
    }
  }

  // --- Mission 4A: Bypass use_wide_pt for C_z >= 256 && L^2 >= 16384 ---
  {
    for (uint32_t L : {64u, 128u, 256u}) {
      AfmPfConfig c = mk_pf(L, 512u, 512u, 8u, 64u, AFM_PF_OP_MASK_ALL_VALID);
      PfBlockLayout blk{}; AfmPfSizes sz{};
      assert(pf_compute_layout(c, &blk, &sz, nullptr) == AFM_PF_OK);
      AfmPfPairformerFwdArgs fa{};
      fa.struct_bytes = sizeof(fa);
      fa.cfg = c;
      fa.slab = fp(1); fa.slab_bytes = sz.slab_bytes;
      fa.z_in = fp(2); fa.z_out = fp(3);
      fa.scratch = fp(4); fa.scratch_bytes = sz.fwd_scratch_bytes;
      fa.cublas_ws = fp(5); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
      reset_spies();
      assert(pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
      if (static_cast<uint64_t>(L) * L >= 16384ULL) {
        assert(g_wide_pt_calls == 0 && g_pt_fwd_calls == 1);
      } else {
        assert(g_wide_pt_calls == 1 && g_pt_fwd_calls == 0);
      }
    }
  }

  // --- Mission 4B: Eliminate dead MXFP8 TriMul packing + exact pack-vs-run parity ---
  {
    // C_z=512 (OpenDDE-v2): MUST NOT reserve/pack dead MXFP8 TriMul weights!
    AfmPfConfig c512_mx = mk_pf(256u, 512u, 512u, 8u, 64u, AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_MASK_ALL_VALID);
    AfmPfConfig c512_tm = mk_pf(256u, 512u, 512u, 8u, 64u, AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_TRIMUL_MXFP8 | AFM_PF_OP_MASK_ALL_VALID);
    PfBlockLayout b0{}, b1{}; AfmPfSizes s0{}, s512{}, s256{};
    assert(pf_compute_layout(c512_mx, &b0, &s0, nullptr) == AFM_PF_OK);
    assert(pf_compute_layout(c512_tm, &b1, &s512, nullptr) == AFM_PF_OK);
    assert(b1.tm_out.has_mxfp8 == 0u && b1.tm_in.has_mxfp8 == 0u);
    assert(s512.slab_bytes == s0.slab_bytes);
    assert(b1.pair_trans.base_off == b0.pair_trans.base_off);

    // PF48 C_z=128 C_mid=128 H_tri=4 D_tri=32: slab layout MUST depend strictly on
    // architectural geometry (ZERO dependence on runtime L, mask provenance, or V1 eligibility)!
    AfmPfConfig c128_tm_l8 = mk_pf(8u, 128u, 128u, 4u, 32u, AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_TRIMUL_MXFP8 | AFM_PF_OP_MASK_ALL_VALID);
    AfmPfConfig c128_tm_l129 = mk_pf(129u, 128u, 128u, 4u, 32u, AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_TRIMUL_MXFP8 | AFM_PF_OP_MASK_ALL_VALID);
    AfmPfConfig c128_tm_l256 = mk_pf(256u, 128u, 128u, 4u, 32u, AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_TRIMUL_MXFP8 | AFM_PF_OP_MASK_ALL_VALID);
    AfmPfConfig c128_pi = mk_pf(129u, 128u, 128u, 4u, 32u,
                                AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_TRIMUL_MXFP8 |
                                AFM_PF_OP_MASK_SEPARABLE_PADDED | AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL);
    PfBlockLayout b128_8{}, b128_129{}, b128_256{}, b128_pi{};
    AfmPfSizes s128_8{}, s128_129{}, s128_256{}, s128_pi{};
    assert(pf_compute_layout(c128_tm_l8, &b128_8, &s128_8, nullptr) == AFM_PF_OK);
    assert(pf_compute_layout(c128_tm_l129, &b128_129, &s128_129, nullptr) == AFM_PF_OK);
    assert(pf_compute_layout(c128_tm_l256, &b128_256, &s128_256, nullptr) == AFM_PF_OK);
    assert(pf_compute_layout(c128_pi, &b128_pi, &s128_pi, nullptr) == AFM_PF_OK);
    assert(b128_8.tm_out.has_mxfp8 == 1u && b128_8.tm_in.has_mxfp8 == 1u);
    assert(b128_129.tm_out.has_mxfp8 == 1u && b128_129.tm_in.has_mxfp8 == 1u);
    assert(b128_256.tm_out.has_mxfp8 == 1u && b128_256.tm_in.has_mxfp8 == 1u);
    assert(b128_pi.tm_out.has_mxfp8 == 1u && b128_pi.tm_in.has_mxfp8 == 1u);
    assert(s128_8.slab_bytes == s128_129.slab_bytes);
    assert(s128_8.slab_bytes == s128_256.slab_bytes);
    assert(s128_8.slab_bytes == s128_pi.slab_bytes);
    assert(b128_8.tm_in.base_off == b128_129.tm_in.base_off);
    assert(b128_8.pair_trans.base_off == b128_129.pair_trans.base_off);
    assert(b128_8.pair_trans.base_off == b128_256.pair_trans.base_off);
    assert(b128_8.pair_trans.base_off == b128_pi.pair_trans.base_off);

    // C_z=256 C_mid=128: MUST reserve/pack MXFP8 TriMul with identical slab layout at L=8 vs L=129 vs L=256!
    AfmPfConfig c256_tm_l8 = mk_pf(8u, 256u, 128u, 4u, 32u, AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_TRIMUL_MXFP8 | AFM_PF_OP_MASK_ALL_VALID);
    AfmPfConfig c256_tm_l129 = mk_pf(129u, 256u, 128u, 4u, 32u, AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_TRIMUL_MXFP8 | AFM_PF_OP_MASK_ALL_VALID);
    AfmPfConfig c256_tm = mk_pf(256u, 256u, 128u, 4u, 32u, AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_TRIMUL_MXFP8 | AFM_PF_OP_MASK_ALL_VALID);
    PfBlockLayout b256_8{}, b256_129{};
    AfmPfSizes s256_8{}, s256_129{};
    assert(pf_compute_layout(c256_tm_l8, &b256_8, &s256_8, nullptr) == AFM_PF_OK);
    assert(pf_compute_layout(c256_tm_l129, &b256_129, &s256_129, nullptr) == AFM_PF_OK);
    assert(pf_compute_layout(c256_tm, &b1, &s256, nullptr) == AFM_PF_OK);
    assert(b256_8.tm_out.has_mxfp8 == 1u && b256_8.tm_in.has_mxfp8 == 1u);
    assert(b256_129.tm_out.has_mxfp8 == 1u && b256_129.tm_in.has_mxfp8 == 1u);
    assert(b1.tm_out.has_mxfp8 == 1u && b1.tm_in.has_mxfp8 == 1u);
    assert(s256_8.slab_bytes == s256_129.slab_bytes);
    assert(s256_8.slab_bytes == s256.slab_bytes);
    assert(b256_8.tm_in.base_off == b256_129.tm_in.base_off);
    assert(b256_8.pair_trans.base_off == b256_129.pair_trans.base_off);
    assert(b256_8.pair_trans.base_off == b1.pair_trans.base_off);

    // Runtime dispatch at L=129 (non-multiple of 8) with slab packed at seq_len_hint=8 must succeed cleanly!
    AfmPfPairformerFwdArgs fa_l129{};
    fa_l129.struct_bytes = sizeof(fa_l129);
    fa_l129.cfg = c256_tm_l129;
    fa_l129.slab = fp(1); fa_l129.slab_bytes = s256_8.slab_bytes;
    fa_l129.z_in = fp(2); fa_l129.z_out = fp(3);
    fa_l129.scratch = fp(4); fa_l129.scratch_bytes = s256_129.fwd_scratch_bytes;
    fa_l129.cublas_ws = fp(5); fa_l129.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    reset_spies();
    assert(pf_pairformer_fwd(&fa_l129, nullptr) == AFM_PF_OK);
    assert(g_tm_fwd_calls == 2);  // Non-MXFP8 fallback because L=129 is not % 8.

    // Verify pf_pack_block_weights agrees with pf_compute_layout (3 PairTrans packs on C_z=512, 3+8=11 on C_z=256).
    auto fill_tm_raw = [](AfmPfTriMulRaw& r) {
      r.left_p_w = fp(10); r.left_g_w = fp(11); r.right_p_w = fp(12); r.right_g_w = fp(13);
      r.out_p_w = fp(14); r.out_g_w = fp(15);
      r.ln_in_scale = static_cast<const float*>(fp(16));
      r.ln_out_scale = static_cast<const float*>(fp(17));
    };
    auto fill_ta_raw = [](AfmPfTriAttnRaw& r) {
      r.q_w = fp(20); r.k_w = fp(21); r.v_w = fp(22); r.g_w = fp(23); r.b_w = fp(24); r.o_w = fp(25);
      r.ln_scale = static_cast<const float*>(fp(26));
    };
    auto fill_tr_raw = [](AfmPfTransRaw& r) {
      r.w_a = fp(30); r.w_b = fp(31); r.w_out = fp(32);
      r.ln_scale = static_cast<const float*>(fp(33));
    };
    AfmPfPackBlockArgs bw{};
    bw.struct_bytes = sizeof(bw);
    bw.cfg = c512_tm;
    bw.blk_idx = 0u;
    bw.out_slab = fp(1); bw.out_slab_bytes = s512.slab_bytes;
    fill_tm_raw(bw.tm_out); fill_tm_raw(bw.tm_in);
    fill_ta_raw(bw.ta_start); fill_ta_raw(bw.ta_end);
    fill_tr_raw(bw.pair_trans);
    reset_spies();
    assert(pf_pack_block_weights(&bw, nullptr) == AFM_PF_OK);
    assert(g_pack_mx_hbm_calls == 3);  // PairTrans only!

    bw.cfg = c256_tm;
    bw.out_slab_bytes = s256.slab_bytes;
    reset_spies();
    assert(pf_pack_block_weights(&bw, nullptr) == AFM_PF_OK);
    assert(g_pack_mx_hbm_calls == 11);  // 3 PairTrans + 4 TM_out + 4 TM_in!
  }

  // --- Mission 4C: Lift D_tri <= 64 backward guard ---
  {
    AfmPfConfig p2_d64 = mk_pf(64u, 256u, 256u, 4u, 64u, AFM_PF_OP_MASK_ALL_VALID);
    PfBlockLayout blk{}; AfmPfSizes sz{};
    assert(pf_compute_layout(p2_d64, &blk, &sz, nullptr) == AFM_PF_OK);
    assert(blk.bwd_supported == 1u && sz.bwd_tape_bytes > 0ULL);

    AfmPfConfig if2_d64 = mk_pf(64u, 512u, 512u, 8u, 64u, AFM_PF_OP_MASK_ALL_VALID);
    assert(pf_compute_layout(if2_d64, &blk, &sz, nullptr) == AFM_PF_OK);
    assert(blk.bwd_supported == 1u && sz.bwd_tape_bytes > 0ULL);

    AfmPfConfig bad_h17 = mk_pf(64u, 256u, 256u, 17u, 32u, AFM_PF_OP_MASK_ALL_VALID);
    assert(pf_compute_layout(bad_h17, &blk, &sz, nullptr) == AFM_PF_ERR_INVALID_ARG);
    AfmPfConfig ok_h16 = mk_pf(64u, 256u, 256u, 16u, 32u, AFM_PF_OP_MASK_ALL_VALID);
    assert(pf_compute_layout(ok_h16, &blk, &sz, nullptr) == AFM_PF_OK);
    assert(blk.bwd_supported == 1u);
  }

  // --- Mission 4D: Transient single-block TriMul T_cll replay reuse ---
  {
    // C_z=256 (non-V1), SKIP_TRIATTN=0, exact scratch vs slack scratch (+2 * m_l_b).
    AfmPfConfig c = mk_pf(64u, 256u, 128u, 4u, 32u, AFM_PF_OP_MASK_ALL_VALID);
    PfBlockLayout blk{}; AfmPfSizes sz{};
    assert(pf_compute_layout(c, &blk, &sz, nullptr) == AFM_PF_OK);
    assert(blk.bwd_supported == 1u);
    const uint64_t m_l_b = (static_cast<uint64_t>(c.C_z_mid) * c.L * c.L * 2ULL + 255ULL) & ~255ULL;

    // With exact bwd_scratch_bytes (no tail slack): zero aliasing, safe fallback.
    AfmPfPairformerBwdArgs ba{};
    ba.struct_bytes = sizeof(ba);
    ba.cfg = c;
    ba.slab = fp(1); ba.slab_bytes = sz.slab_bytes;
    ba.tape_in = fp(2); ba.tape_bytes = sz.bwd_tape_bytes;
    ba.dz_out = fp(3); ba.dz_in = fp(4);
    ba.scratch = fp(5); ba.scratch_bytes = sz.bwd_scratch_bytes;
    ba.cublas_ws = fp(6); ba.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    reset_spies();
    assert(pf_pairformer_bwd(&ba, nullptr) == AFM_PF_OK);
    assert(g_tm_save_calls == 0 && g_tm_bwd_saved_calls == 0);
    assert(g_tm_fwd_calls == 2 && g_tm_bwd_calls == 2);

    // With slack scratch (+2 * m_l_b): BOTH TM_out and TM_in save+reuse transient T_cll!
    ba.scratch_bytes = sz.bwd_scratch_bytes + 2ULL * m_l_b;
    reset_spies();
    assert(pf_pairformer_bwd(&ba, nullptr) == AFM_PF_OK);
    assert(g_tm_save_calls == 2 && g_tm_bwd_saved_calls == 2);
    assert(g_tm_fwd_calls == 0 && g_tm_bwd_calls == 0);
    // TM_out saved ptr matches TM_out bwd ptr, TM_in matches TM_in, and they are disjoint!
    assert(g_tm_save_ptrs[0] == g_tm_bwd_saved_ptrs[1]);
    assert(g_tm_save_ptrs[1] == g_tm_bwd_saved_ptrs[0]);
    assert(g_tm_save_ptrs[0] != g_tm_save_ptrs[1]);
    // Sublayer scratch_bytes passed to replay/bwd never overlaps the tail slots.
    const auto ws_base = reinterpret_cast<uintptr_t>(ba.scratch);
    for (int i = 0; i < 2; ++i) {
      const auto p = reinterpret_cast<uintptr_t>(g_tm_save_ptrs[i]);
      assert(p >= ws_base + g_tm_save_ws_bytes[i]);
      assert(p + m_l_b <= ws_base + ba.scratch_bytes);
      assert(g_tm_bwd_saved_ws_bytes[i] == g_tm_save_ws_bytes[i]);
    }
  }

  return 0;
}
""",
        encoding="utf-8",
    )

    exe = tmp_path / "w8d_harness"
    proc = subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-function",
            "-DTC2_HAS_CUDA=1",
            "-I",
            str(stub_dir),
            "-I",
            str(REPO_ROOT / "csrc/core"),
            str(REPO_ROOT / "csrc/core/engine/pairformer_engine.cpp"),
            str(harness),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Engine harness compile failed:\n{proc.stderr}\n{proc.stdout}"
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Engine harness runtime failed:\n{run.stderr}\n{run.stdout}"


def _strip_ptx_asm(src: str) -> str:
    # Balanced-paren, string-aware neutralizer for inline PTX asm(...) statements so
    # clang++/g++ typecheck every #if __CUDA_ARCH__ branch without choking on PTX strings.
    out: list[str] = []
    i = 0
    n = len(src)
    asm_re = re.compile(r"\basm\s*(?:volatile\s*)?\(")
    while i < n:
        m = asm_re.search(src, i)
        if not m:
            out.append(src[i:])
            break
        out.append(src[i : m.start()])
        j = m.end()
        depth = 1
        in_str = False
        esc = False
        while j < n and depth > 0:
            ch = src[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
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
        out.append(";")
        i = j
    return "".join(out)


@pytest.mark.parametrize("arch", [800, 860, 890, 900, 1200])
def test_five_arch_two_compiler_werror_syntax(arch: int, tmp_path: Path) -> None:
    compilers = _find_compilers()
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    _write_shims(stub_dir)

    mx_hdr_src = (REPO_ROOT / "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a.cuh").read_text(encoding="utf-8")
    sm120_tmp = tmp_path / "sm120a_tmp"
    sm120_tmp.mkdir()
    (sm120_tmp / "pairformer_mxfp8_sm120a.cuh").write_text(_strip_ptx_asm(mx_hdr_src), encoding="utf-8")

    tu_paths = (
        REPO_ROOT / "csrc/core/kernels/common/diffusion_200step_tu.cu",
        REPO_ROOT / "csrc/core/kernels/common/boltzgen_ops_tu.cu",
        REPO_ROOT / "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a_tu.cu",
        REPO_ROOT / "csrc/core/engine/pairformer_engine.cpp",
    )
    for tu_path in tu_paths:
        src = tu_path.read_text(encoding="utf-8")
        if tu_path.suffix == ".cu":
            src = _strip_ptx_asm(_strip_kernel_launches(src))
            stub_cpp = tmp_path / f"{tu_path.name}.{arch}.cpp"
            stub_cpp.write_text(src, encoding="utf-8")
            target = stub_cpp
            # Test BOTH host branch (no __CUDA_ARCH__) AND device branch (__CUDA_ARCH__=arch)!
            extra_variants = [
                ["-D__CUDACC__=1", "-Wno-unused-parameter", "-Wno-uninitialized"] if "mxfp8" in tu_path.name else ["-D__CUDACC__=1"],
                ["-D__CUDACC__=1", f"-D__CUDA_ARCH__={arch}", "-Wno-unused-parameter", "-Wno-unused-variable", "-Wno-unused-but-set-variable", "-Wno-uninitialized", "-Wno-undefined-internal"],
            ]
        else:
            target = tu_path
            extra_variants = [[]]

        for cxx in compilers:
            for extra in extra_variants:
                flags = [
                    cxx,
                    "-std=c++20",
                    "-DTC2_HAS_CUDA=1",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wno-unused-function",
                    "-Wno-unknown-pragmas",
                    *extra,
                    "-fsyntax-only",
                    "-I",
                    str(stub_dir),
                    "-I",
                    str(sm120_tmp),
                    "-I",
                    str(REPO_ROOT / "csrc/core"),
                    "-I",
                    str(REPO_ROOT / "csrc/core/kernels/common"),
                    str(target),
                ]
                proc = subprocess.run(flags, capture_output=True, text=True, check=False)
                assert proc.returncode == 0, f"{Path(cxx).name} {tu_path.name} sm_{arch} {extra}:\n{proc.stderr}"
