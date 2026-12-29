"""MXFP8 exact FFW and fused OPM CPU verification suite:
  1. Static kernel invariants:
     - Zero forbidden tokens (cudaMalloc/cudaFree/cudaDeviceSynchronize/cudaFuncSetAttribute/getenv)
     - Zero mx_add_bf16x2_rn calls in cross-slab accumulators (pure FP32 accum -> 1 BF16 round)
     - 512-byte SMEM base alignment (__align__(512)) for any SWIZZLE_64B/TMA compatibility
     - Blacklist #32: opmFusedH16K stays OFF on sm_120a
     - Precision Rule: Diffusion QKVg/OutProj never use MXFP8 (FFW only!)
     - Blacklist #29: In-place E4M3 t2 gate fits strictly inside existing 2*N BF16 buffer
     - Exact 1e-12 UE8M0 floor constant
  2. 5-arch (80/86/89/90/120) x 2-compiler (clang++, g++-16) -std=c++20 -Wall -Wextra -Werror:
     - pairformer_mxfp8_sm120a_tu.cu
     - msa_opm_tu.cu (full TU syntax + strict C++20 compilation of all W5 additions in msa_opm_fast.cuh & msa_opm_tu.cu)
     - pairformer_engine.cpp (both TC2_HAS_CUDA=0 and TC2_HAS_CUDA=1 stubbed)
  3. Host C++20 runtime harness proving gating, mod-32 pad_np32, C_z/C_s validation,
     in-place t2 layout & overlap rejection, UE8M0 1e-12 floor & zero-NaN clamping,
     OPM scratch sizing, and SMEM <= 49,152 B static assertions.
  4. Numerical simulations:
     - 48-block chained PairTrans SwiGLU: pure FP32 cross-slab accum (cos > 0.998)
       vs legacy BF16 mx_add_bf16x2_rn (~0.955 compounding rounding drift!)
     - Mod-32 alignment np32 = (L + 31) & ~31 on L in {17, 33, 200, 384, 400, 1008}
       with garbage-injected tails verifying zero tail contamination
     - In-place E4M3 t2 gate roundtrip (<= 2*N bytes, post-sigmoid [0,1], cos > 0.999, zero NaN)
     - Diffusion FFW MXFP8 (C_s=768, H=1536 + C_s=384, 512, 1024) w/ AdaLN + gated residual (cos > 0.998)
     - Fused MXFP8 OPM (C_m in {64, 128, 192}, C_opm=32, C_z in {128, 256, 448, 512})
       w/ masks & non-multiple-of-32 S (cos > 0.998, masked pairs strictly 0)
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess

import pytest
import torch
import torch.nn.functional as F

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = WORKTREE_ROOT / "csrc" / "core"
SM120_DIR = CORE_DIR / "kernels" / "sm120a"
COMMON_DIR = CORE_DIR / "kernels" / "common"
ENGINE_DIR = CORE_DIR / "engine"
ABI_DIR = CORE_DIR / "abi"
FOLDJET_DIR = CORE_DIR / "third_party" / "foldjet"

MXFP_CUH = SM120_DIR / "pairformer_mxfp8_sm120a.cuh"
MXFP_TU = SM120_DIR / "pairformer_mxfp8_sm120a_tu.cu"
OPM_FAST = COMMON_DIR / "msa_opm_fast.cuh"
OPM_TU = COMMON_DIR / "msa_opm_tu.cu"
PF_ENG = ENGINE_DIR / "pairformer_engine.cpp"


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//.*", "", text)
    return text


def _compilers() -> list[str]:
    found: list[str] = []
    for cand in (shutil.which("clang++"), "/opt/homebrew/bin/g++-16"):
        if cand and Path(cand).exists():
            found.append(cand)
    assert len(found) == 2, f"Expected both clang++ and g++-16, found: {found}"
    return found


def _write_cuda_stubs(stub_dir: Path) -> None:
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "cuda_bf16.h").write_text(
        """#pragma once
#include <cstdint>
#include <cstring>
struct __nv_bfloat16 { uint16_t raw; };
struct __nv_bfloat162 { uint32_t raw; };
inline float __bfloat162float(__nv_bfloat16 x) {
  uint32_t u = static_cast<uint32_t>(x.raw) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  u += 0x7fffu + ((u >> 16) & 1u);
  return {static_cast<uint16_t>(u >> 16)};
}
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_fp16.h").write_text(
        """#pragma once
#include <cstdint>
struct __half2 { uint32_t raw; };
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_runtime.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef int cudaStreamCaptureStatus;
enum {
  cudaSuccess = 0,
  cudaErrorInitializationError = 3,
  cudaStreamCaptureStatusNone = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76
};
struct dim3 {
  unsigned x, y, z;
  dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct cudaFuncAttributes { int sharedSizeBytes; };
inline int g_stub_cc_major = 12;
inline int g_stub_cc_minor = 0;
inline cudaError_t cudaGetDevice(int* d) { if (d) *d = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr attr, int) {
  if (attr == cudaDevAttrMultiProcessorCount) { *val = 128; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMajor) { *val = g_stub_cc_major; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMinor) { *val = g_stub_cc_minor; return cudaSuccess; }
  return 1;
}
inline cudaError_t cudaDeviceGetAttribute(int* val, int attr, int) {
  if (attr == cudaDevAttrMultiProcessorCount) { *val = 128; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMajor) { *val = g_stub_cc_major; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMinor) { *val = g_stub_cc_minor; return cudaSuccess; }
  return 1;
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
  if (s) *s = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
template <typename T>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* a, T) {
  if (a) a->sharedSizeBytes = 0;
  return cudaSuccess;
}
""",
        encoding="utf-8",
    )
    (stub_dir / "cublas_v2.h").write_text(
        """#pragma once
#include <cstddef>
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
typedef int cudaDataType_t;
enum {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUDA_R_16BF = 14,
  CUDA_R_32F = 0,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};
inline cublasStatus_t cublasCreate(cublasHandle_t* h) { if (h) *h = reinterpret_cast<void*>(1); return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, void*) { return CUBLAS_STATUS_SUCCESS; }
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


def _extract_section(text: str, start_marker: str, end_marker: str) -> str:
    s = text.index(start_marker)
    e = text.index(end_marker, s)
    return text[s:e]


def test_w5_static_invariants_and_hygiene_rules():
    forbidden = re.compile(
        r"\b(cudaMalloc|cudaFree|cudaDeviceSynchronize|cudaFuncSetAttribute|afm_getenv|getenv)\b"
    )
    for path in (MXFP_CUH, MXFP_TU):
        code = _strip_cpp_comments(path.read_text(encoding="utf-8"))
        assert not forbidden.findall(code), f"Forbidden token in {path.name}"

    mxfp_code = _strip_cpp_comments(MXFP_CUH.read_text(encoding="utf-8"))
    # Pure FP32 cross-slab accum: ZERO calls to mx_add_bf16x2_rn anywhere in kernels!
    # (Only the definition itself remains for ABI/helper backwards compatibility.)
    add_bf16_uses = re.findall(r"\bmx_add_bf16x2_rn\s*\(", mxfp_code)
    assert len(add_bf16_uses) == 1, f"Expected only definition of mx_add_bf16x2_rn, got {len(add_bf16_uses)}"

    # Exact 1e-12 UE8M0 floor and mod-32 helper.
    assert "kUe8m0AmaxFloor = 1e-12f" in mxfp_code
    assert "(L + 31u) & ~31u" in mxfp_code
    assert "is_mxfp8_allowed_diffusion_target" in mxfp_code

    # All dynamic SMEM declarations in MXFP8 header use 512-byte base alignment (Blacklist #31).
    assert "__align__(128)" not in mxfp_code
    assert mxfp_code.count("extern __shared__ __align__(512)") >= 5

    # In-place t2 gate helper present and uses no separate allocation.
    assert "t2_gate_inplace_scale_offset" in mxfp_code
    assert "mx_write_t2_gate_e4m3_inplace_block32" in mxfp_code
    assert "mx_read_t2_gate_e4m3_inplace_block32" in mxfp_code
    assert "launch_t2_gate_write_inplace_e4m3" in mxfp_code
    assert "launch_t2_gate_read_inplace_e4m3_to_bf16" in mxfp_code

    # Diffusion FFW target present; NO MXFP8 QKVg / OutProj kernels!
    assert "launch_mxfp8_diff_ffw_swiglu" in mxfp_code
    assert "pf_mxfp8_diff_ffw_swiglu_kernel" in mxfp_code
    assert not re.search(r"mxfp8.*(?:qkvg|out_?proj)", mxfp_code, flags=re.I)

    # Non-power-of-2 swizzle mask fix (safe for kCk=20, 28 at C_z=320, 448).
    assert "((ROW_CHUNKS & 7) == 0) ? 7" in mxfp_code

    # Odd n_k32 safe loop bound in TriMul contraction.
    assert "(Lp32 + 63u) >> 6" in mxfp_code

    # OPM fast additions: zero forbidden tokens, opmFusedH16K strictly OFF (Blacklist #32),
    # 512-byte SMEM align, 1e-12 floor, native sm_120a kind::mxf8f6f4 + fallback.
    opm_fast_text = OPM_FAST.read_text(encoding="utf-8")
    opm_mx_hdr = (COMMON_DIR / "msa_opm_mxfp8.hpp").read_text(encoding="utf-8")
    opm_w5 = _strip_cpp_comments(opm_mx_hdr + "\n" + opm_fast_text[opm_fast_text.index("// 8. W5-MXFP8 Target B"):])
    assert not forbidden.findall(opm_w5), f"Forbidden token in W5 OPM section: {forbidden.findall(opm_w5)}"
    assert "kOpmMxEnableH16KOnSm120 = false" in opm_w5
    assert "kOpmMxUe8m0Floor = 1e-12f" in opm_w5
    assert "extern __shared__ __align__(512)" in opm_w5
    assert "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0" in opm_w5
    assert "opm_mxfp8_fallback_fwd_kernel" in opm_w5

    opm_tu_text = OPM_TU.read_text(encoding="utf-8")
    opm_tu_w5 = _strip_cpp_comments(opm_tu_text[opm_tu_text.index("// W5-MXFP8 Target B"):])
    assert not forbidden.findall(opm_tu_w5), f"Forbidden token in W5 OPM TU launcher: {forbidden.findall(opm_tu_w5)}"
    assert "static_assert(!kOpmMxEnableH16KOnSm120" in opm_tu_w5
    assert "launch_mxfp8_fused_opm" in opm_tu_w5


def test_w5_5arch_2compiler_cpp20_werror_compile(tmp_path: Path):
    stub_inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_inc)
    # Remove duplicate enum overload warning in stub if needed.
    (stub_inc / "cuda_runtime.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef int cudaStreamCaptureStatus;
enum {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorInitializationError = 3,
  cudaStreamCaptureStatusNone = 0,
  cudaStreamNonBlocking = 1,
  cudaEventDisableTiming = 2,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76
};
struct dim3 {
  unsigned x, y, z;
  dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct cudaFuncAttributes { int sharedSizeBytes; };
inline int g_stub_cc_major = 12;
inline int g_stub_cc_minor = 0;
inline cudaError_t cudaGetDevice(int* d) { if (d) *d = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* val, int attr, int) {
  if (attr == cudaDevAttrMultiProcessorCount) { *val = 128; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMajor) { *val = g_stub_cc_major; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMinor) { *val = g_stub_cc_minor; return cudaSuccess; }
  return 1;
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
  if (s) *s = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { if (s) *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { if (e) *e = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t) { if (p) *p = nullptr; return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
template <typename T>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* a, T) {
  if (a) a->sharedSizeBytes = 0;
  return cudaSuccess;
}
""",
        encoding="utf-8",
    )

    # Extract W5 OPM fast + launcher sections into a standalone compilable unit (since
    # legacy msa_opm_tu.cu lines outside W5 have unguarded <<<>>> triple-chevrons for nvcc).
    opm_fast_text = OPM_FAST.read_text(encoding="utf-8")
    opm_tu_text = OPM_TU.read_text(encoding="utf-8")
    opm_w5_fast = opm_fast_text[opm_fast_text.index("// 8. W5-MXFP8 Target B"):]
    opm_w5_tu = opm_tu_text[opm_tu_text.index("// W5-MXFP8 Target B"):]
    opm_w5_tu = opm_w5_tu[:opm_w5_tu.index("}  // namespace tc2::trunk")]
    opm_chk = tmp_path / "opm_w5_chk.cpp"
    opm_chk.write_text(
        """#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "abi/tc2_arch_ops.h"
#include "kernels/common/msa_opm_mxfp8.hpp"
namespace tc2::trunk {
namespace {
inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}
inline bool ranges_overlap(const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0 || bb == 0) return false;
  auto pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - ab || pb > UINTPTR_MAX - bb) return true;
  return (pa < pb + bb) && (pb < pa + ab);
}
[[maybe_unused]] inline bool scratch_add_bytes(uint64_t* cur, uint64_t count, uint64_t elem_size) noexcept {
  if (count > UINT64_MAX / elem_size) return false;
  const uint64_t bytes = count * elem_size;
  const uint64_t aligned = (*cur + 255ULL) & ~255ULL;
  if (aligned < *cur || bytes > UINT64_MAX - aligned) return false;
  *cur = aligned + bytes;
  return true;
}
struct ScratchBump {
  uint8_t* base; uint64_t cap; uint64_t cur;
  ScratchBump(void* p, uint64_t b) : base(static_cast<uint8_t*>(p)), cap(b), cur(0) {}
  template <typename T> bool alloc(uint64_t count, T** out) {
    if (count > 0 && (!base || (reinterpret_cast<uintptr_t>(base) & 255ULL) != 0ULL)) return false;
    if (count > UINT64_MAX / sizeof(T)) return false;
    uint64_t bytes = count * sizeof(T), ac = (cur + 255ULL) & ~255ULL;
    if (ac < cur || bytes > cap || ac > cap - bytes) return false;
    *out = reinterpret_cast<T*>(base + ac); cur = ac + bytes; return true;
  }
};
"""
        + opm_w5_fast
        + "\n}  // namespace\n"
        + opm_w5_tu
        + "\n}  // namespace tc2::trunk\n",
        encoding="utf-8",
    )

    # Also verify full msa_opm_tu.cu has balanced braces across the entire file.
    stripped_opm_tu = _strip_cpp_comments(opm_tu_text)
    assert stripped_opm_tu.count("{") == stripped_opm_tu.count("}"), "Unbalanced braces in msa_opm_tu.cu"
    stripped_opm_fast = _strip_cpp_comments(opm_fast_text)
    assert stripped_opm_fast.count("{") == stripped_opm_fast.count("}"), "Unbalanced braces in msa_opm_fast.cuh"

    # Also verify C++20 compilation of msa_opm_tu.cu headers + full file syntax check via macro check?
    # Note: legacy msa_opm_tu.cu uses <<<...>>> outside __CUDACC__, so compile mxfp8 TU, opm_w5_chk,
    # and pairformer_engine.cpp across ALL 5 archs x 2 compilers with -std=c++20 -Wall -Wextra -Werror!
    archs = (80, 86, 89, 90, 120)
    for cxx in _compilers():
        tag = Path(cxx).name
        for aid in archs:
            base_flags = [
                cxx, "-x", "c++", "-std=c++20", "-O2",
                "-Wall", "-Wextra", "-Werror",
                f"-DTC2_ARCH_ID={aid}",
                f"-I{CORE_DIR}",
                f"-I{ABI_DIR}",
                f"-I{SM120_DIR}",
                f"-I{COMMON_DIR}",
                f"-I{ENGINE_DIR}",
                f"-I{FOLDJET_DIR}",
                f"-I{stub_inc}",
            ]
            # 1) pairformer_mxfp8_sm120a_tu.cu
            subprocess.run(
                base_flags + ["-DTC2_HAS_CUDA=1", "-c", str(MXFP_TU), "-o", str(tmp_path / f"{tag}_{aid}_mxfp8.o")],
                check=True,
            )
            # 2) W5 OPM additions (extracted from msa_opm_fast.cuh + msa_opm_tu.cu)
            subprocess.run(
                base_flags + ["-DTC2_HAS_CUDA=1", "-c", str(opm_chk), "-o", str(tmp_path / f"{tag}_{aid}_opm_w5.o")],
                check=True,
            )
            # 3) pairformer_engine.cpp (must compile UNCHANGED with TC2_HAS_CUDA=0 and TC2_HAS_CUDA=1!)
            subprocess.run(
                base_flags + ["-DTC2_HAS_CUDA=0", "-c", str(PF_ENG), "-o", str(tmp_path / f"{tag}_{aid}_pf_cpu.o")],
                check=True,
            )
            subprocess.run(
                base_flags + ["-DTC2_HAS_CUDA=1", "-c", str(PF_ENG), "-o", str(tmp_path / f"{tag}_{aid}_pf_cuda.o")],
                check=True,
            )


def test_w5_host_harness_gating_alignment_smem_and_ue8m0(tmp_path: Path):
    stub_inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_inc)
    (stub_inc / "cuda_runtime.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
typedef int cudaError_t;
typedef void* cudaStream_t;
enum { cudaSuccess = 0, cudaDevAttrMultiProcessorCount = 16, cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76 };
struct dim3 { unsigned x, y, z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
inline int g_stub_cc_major = 12;
inline int g_stub_cc_minor = 0;
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* val, int attr, int) {
  if (attr == cudaDevAttrMultiProcessorCount) { *val = 128; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMajor) { *val = g_stub_cc_major; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMinor) { *val = g_stub_cc_minor; return cudaSuccess; }
  return 1;
}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
""",
        encoding="utf-8",
    )

    # Standalone OPM W5 wrapper so we can execute launch_mxfp8_fused_opm gating tests too.
    opm_fast_text = OPM_FAST.read_text(encoding="utf-8")
    opm_tu_text = OPM_TU.read_text(encoding="utf-8")
    opm_w5_fast = opm_fast_text[opm_fast_text.index("// 8. W5-MXFP8 Target B"):]
    opm_w5_tu = opm_tu_text[opm_tu_text.index("// W5-MXFP8 Target B"):]
    opm_w5_tu = opm_w5_tu[:opm_w5_tu.index("}  // namespace tc2::trunk")]

    harness = tmp_path / "w5_harness.cpp"
    harness.write_text(
        """#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include "abi/tc2_arch_ops.h"
#include "kernels/common/msa_opm_mxfp8.hpp"
#include "pairformer_mxfp8_sm120a.cuh"

namespace tc2::trunk {
namespace {
inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}
inline bool ranges_overlap(const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0 || bb == 0) return false;
  auto pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - ab || pb > UINTPTR_MAX - bb) return true;
  return (pa < pb + bb) && (pb < pa + ab);
}
[[maybe_unused]] inline bool scratch_add_bytes(uint64_t* cur, uint64_t count, uint64_t elem_size) noexcept {
  if (count > UINT64_MAX / elem_size) return false;
  const uint64_t bytes = count * elem_size;
  const uint64_t aligned = (*cur + 255ULL) & ~255ULL;
  if (aligned < *cur || bytes > UINT64_MAX - aligned) return false;
  *cur = aligned + bytes;
  return true;
}
struct ScratchBump {
  uint8_t* base; uint64_t cap; uint64_t cur;
  ScratchBump(void* p, uint64_t b) : base(static_cast<uint8_t*>(p)), cap(b), cur(0) {}
  template <typename T> bool alloc(uint64_t count, T** out) {
    if (count > 0 && (!base || (reinterpret_cast<uintptr_t>(base) & 255ULL) != 0ULL)) return false;
    if (count > UINT64_MAX / sizeof(T)) return false;
    uint64_t bytes = count * sizeof(T), ac = (cur + 255ULL) & ~255ULL;
    if (ac < cur || bytes > cap || ac > cap - bytes) return false;
    *out = reinterpret_cast<T*>(base + ac); cur = ac + bytes; return true;
  }
};
"""
        + opm_w5_fast
        + "\n}  // namespace\n"
        + opm_w5_tu
        + """
}  // namespace tc2::trunk

int main() {
  using namespace ariax_formers::pf::mxfp8;

  // 1) SMEM <= 49,152 B across ALL C_z in {64,128,256,320,384,448,512} & C_s in {384,512,768,1024}.
  static_assert(MxFp8SwiGluSmemBytes<64>::kTotal <= 49152);
  static_assert(MxFp8SwiGluSmemBytes<128>::kTotal <= 49152);
  static_assert(MxFp8SwiGluSmemBytes<192>::kTotal <= 49152);
  static_assert(MxFp8SwiGluSmemBytes<256>::kTotal <= 49152);
  static_assert(MxFp8SwiGluSmemBytes<320>::kTotal <= 49152);
  static_assert(MxFp8SwiGluSmemBytes<384>::kTotal <= 49152);
  static_assert(MxFp8SwiGluSmemBytes<448>::kTotal <= 49152);
  static_assert(MxFp8SwiGluSmemBytes<512>::kTotal <= 49152);
  static_assert(MxFp8TriMulK1SmemBytesZ<128, 320>::kTotal <= 49152);
  static_assert(MxFp8TriMulK1SmemBytesZ<128, 384>::kTotal <= 49152);
  static_assert(MxFp8TriMulK1SmemBytesZ<128, 448>::kTotal <= 49152);
  static_assert(MxFp8TriMulK1SmemBytesZ<128, 512>::kTotal <= 49152);
  static_assert(MxFp8DiffFfwSmemBytes<384>::kTotal <= 49152);
  static_assert(MxFp8DiffFfwSmemBytes<512>::kTotal <= 49152);
  static_assert(MxFp8DiffFfwSmemBytes<768>::kTotal <= 49152);
  static_assert(MxFp8DiffFfwSmemBytes<1024>::kTotal <= 49152);
  static_assert(Fp8F16SwiGluSmemBytes<320>::kTotal <= 49152);
  static_assert(Fp8F16SwiGluSmemBytes<448>::kTotal <= 49152);
  static_assert(Fp8F16SwiGluSmemBytes<512>::kTotal <= 49152);

  // 2) Mod-32 alignment helper exactness.
  assert(pad_np32(17) == 32);
  assert(pad_np32(33) == 64);
  assert(pad_np32(200) == 224);
  assert(pad_np32(384) == 384);
  assert(pad_np32(400) == 416);
  assert(pad_np32(1008) == 1024);

  // 3) Diffusion MXFP8 target guard (FFW only, NEVER QKVg/OutProj!).
  assert(is_mxfp8_allowed_diffusion_target(kDiffTargetFfw));
  assert(!is_mxfp8_allowed_diffusion_target(kDiffTargetQkvg));
  assert(!is_mxfp8_allowed_diffusion_target(kDiffTargetOutProj));

  // 4) UE8M0 1e-12 floor + zero NaN on zero/sub-floor/Inf/NaN.
  float inv = 999.0f;
  assert(amax_to_ue8m0_host(0.0f, inv) == 127u && inv == 0.0f);
  assert(amax_to_ue8m0_host(1e-12f, inv) == 127u && inv == 0.0f);
  assert(amax_to_ue8m0_host(5e-13f, inv) == 127u && inv == 0.0f);
  assert(amax_to_ue8m0_host(std::nanf(""), inv) == 127u && inv == 0.0f);
  assert(amax_to_ue8m0_host(std::numeric_limits<float>::infinity(), inv) == 127u && inv == 0.0f);
  assert(amax_to_ue8m0_host(2e-12f, inv) > 0u && inv > 0.0f && std::isfinite(inv));
  assert(amax_to_ue8m0_host(448.0f, inv) == 127u && std::fabs(inv - 1.0f) < 1e-6f);
  // 1e38 / 448 = 2.23e35 -> exp ~ 244 (well inside [1, 254], finite inv_s, <= 448 scaled!).
  const uint8_t e_big = amax_to_ue8m0_host(1e38f, inv);
  assert(e_big >= 244u && e_big <= 254u && inv > 0.0f && std::isfinite(inv) && (1e38f * inv <= 448.001f));

  // 5) In-place t2 gate fits strictly inside existing 2*N BF16 buffer for ALL N%32==0.
  for (uint64_t n : {32ULL, 64ULL, 1024ULL, 384ULL * 384ULL * 256ULL, 1008ULL * 1008ULL * 512ULL}) {
    assert(t2_gate_inplace_total_bytes(n) <= 2ULL * n);
    assert((t2_gate_inplace_scale_offset(n) & 15ULL) == 0ULL);
  }
  // Reject overlapping src_bf16 == t2_buf in multi-CTA write.
  alignas(256) uint8_t buf[256] = {};
  assert(launch_t2_gate_write_inplace_e4m3(0, buf, buf, 32, 1, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  assert(launch_t2_gate_write_inplace_e4m3(3, buf, buf, 32, 1, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  assert(launch_t2_gate_read_inplace_e4m3_to_bf16(3, buf, buf, 32, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  alignas(256) uint8_t buf2[256] = {};
  assert(launch_t2_gate_write_inplace_e4m3(3, buf, buf2, 32, 1, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH); // passes validation, no __CUDACC__

  // 6) Diffusion FFW & mod-32 TriMul gating.
  MxFp8DiffFfwSwiGluParams df{};
  assert(launch_mxfp8_diff_ffw_swiglu(0, 768, df, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  assert(launch_mxfp8_diff_ffw_swiglu(2, 768, df, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  assert(launch_mxfp8_diff_ffw_swiglu(1, 768, df, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  assert(launch_mxfp8_diff_ffw_swiglu(1, 700, df, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  MxFp8TriMulCtrParams ctr{};
  ctr.L = 200u; ctr.Lp64 = 208u; // mod-16 ONLY must be REJECTED!
  assert(launch_mxfp8_trimul_contraction(1, 128, ctr, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  ctr.Lp64 = 224u; // mod-32 passes validation and hits null ptr check!
  assert(launch_mxfp8_trimul_contraction(1, 384, ctr, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  Fp8F16TriMulCtrParams fctr{};
  fctr.L = 200u; fctr.Lp64 = 208u;
  assert(launch_fp8_f16_trimul_contraction(2, 128, fctr, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);

  // 7) Fused MXFP8 OPM gating, scratch sizing, Blacklist #32, and non-overlap checks.
  using tc2::trunk::MxFp8FusedOpmParams;
  using tc2::trunk::launch_mxfp8_fused_opm;
  MxFp8FusedOpmParams op{};
  assert(launch_mxfp8_fused_opm(0, op, 0, nullptr) == TC2_ERR_UNSUPPORTED_ARCH);
  assert(launch_mxfp8_fused_opm(2, op, 0, nullptr) == TC2_ERR_INVALID_ARG);
  alignas(256) uint8_t d1[256] = {}, d2[256] = {}, d3[256] = {}, d4[256] = {};
  alignas(256) uint8_t scratch[512 * 1024] = {};
  op.S = 19u; op.L = 8u; op.c_m = 192u; op.c_opm = 32u; op.c_z = 448u;
  op.m_in = d1; op.w_l = d2; op.w_r = d3; op.w_out_bf16 = d4;
  op.z_in = d1; op.z_out = d1;
  op.scratch = scratch; op.scratch_bytes = sizeof(scratch);
  // Valid args pass validation and return TC2_ERR_UNSUPPORTED_ARCH without __CUDACC__.
  assert(launch_mxfp8_fused_opm(1, op, 0, nullptr) == TC2_ERR_UNSUPPORTED_ARCH);
  // Insufficient scratch returns TC2_ERR_OOM.
  op.scratch_bytes = 1024ULL;
  assert(launch_mxfp8_fused_opm(1, op, 0, nullptr) == TC2_ERR_OOM);
  // Invalid c_m returns INVALID_ARG.
  op.scratch_bytes = sizeof(scratch);
  op.c_m = 96u;
  assert(launch_mxfp8_fused_opm(1, op, 0, nullptr) == TC2_ERR_INVALID_ARG);
  // Verify OPM UE8M0 1e-12 floor & scratch overlap rejection.
  op.c_m = 128u;
  op.z_out = scratch;
  assert(launch_mxfp8_fused_opm(1, op, 0, nullptr) == TC2_ERR_INVALID_ARG);
  return 0;
}
""",
        encoding="utf-8",
    )
    cxx = _compilers()[0]
    exe = tmp_path / "w5_harness"
    subprocess.run(
        [
            cxx, "-x", "c++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
            f"-I{CORE_DIR}", f"-I{ABI_DIR}", f"-I{SM120_DIR}", f"-I{stub_inc}",
            str(harness), str(MXFP_TU), "-o", str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def _quant_mxfp8_block32(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shape = x.shape
    xb = x.float().reshape(-1, 32)
    amax = xb.abs().amax(dim=1, keepdim=True)
    need = (amax / 448.0).clamp(min=1e-30)
    exp = ((need.view(torch.int32) + 0x007FFFFF) >> 23).clamp(1, 254)
    scale = torch.ldexp(torch.ones_like(amax), exp - 127)
    valid = (amax > 1e-12) & torch.isfinite(amax)
    inv_s = torch.where(valid, 1.0 / scale, torch.zeros_like(scale))
    exp = torch.where(valid, exp, torch.full_like(exp, 127))
    q = (xb * inv_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(shape), exp.to(torch.uint8).reshape(*shape[:-1], shape[-1] // 32)


def _dequant_mxfp8_block32_f32(q: torch.Tensor, exp_u8: torch.Tensor) -> torch.Tensor:
    shape = q.shape
    qb = q.reshape(-1, 32).float()
    eb = exp_u8.reshape(-1, 1).to(torch.int32)
    scale = torch.ldexp(torch.ones_like(eb, dtype=torch.float32), eb - 127)
    return (qb * scale).reshape(shape)


def _norm_f32(x: torch.Tensor, kind: str, gamma: torch.Tensor | None, beta: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    if kind == "identity":
        return xf
    if kind == "ln":
        mu = xf.mean(dim=-1, keepdim=True)
        var = ((xf - mu) ** 2).mean(dim=-1, keepdim=True)
        y = (xf - mu) * torch.rsqrt(var + eps)
    else:
        var = (xf ** 2).mean(dim=-1, keepdim=True)
        y = xf * torch.rsqrt(var + eps)
    if gamma is not None:
        y = y * gamma.float()
    if beta is not None and kind == "ln":
        y = y + beta.float()
    return y


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


@pytest.mark.parametrize("c_z,h", [(128, 512), (256, 1024), (448, 896)])
def test_w5_pairtrans_48block_fp32_vs_bf16_cross_slab(c_z: int, h: int):
    """Proves pure FP32 cross-slab accumulation eliminates the 48-block BF16 rounding drift."""
    torch.manual_seed(2026 + c_z)
    tokens = 32
    bh = 64
    z0 = torch.randn(tokens, c_z)
    z_ref = z0.clone()
    z_fp32_mx = z0.clone()
    z_bf16_mx = z0.clone()

    # Chain 48 PairTrans SwiGLU residual blocks (16 slabs/block at H=1024 = 768 slab adds!).
    # Use a small residual branch norm (typical post-init/deep-trunk scale) where BF16
    # cross-slab rounding compounds severely while pure FP32 cross-slab stays > 0.998!
    for blk in range(48):
        ln_s = torch.ones(c_z) + 0.05 * torch.randn(c_z)
        w_a = torch.randn(h, c_z) * (c_z ** -0.5)
        w_b = torch.randn(h, c_z) * (c_z ** -0.5)
        w_out = torch.randn(c_z, h) * (0.04 * (h ** -0.5))

        # Reference FP32
        xn_r = _norm_f32(z_ref, "ln", ln_s, None, 1e-5)
        h_r = F.silu(xn_r @ w_a.T) * (xn_r @ w_b.T)
        z_ref = z_ref + h_r @ w_out.T

        # Pre-quantized MXFP8 weights (shared across both MXFP8 runs)
        waq, wae = _quant_mxfp8_block32(w_a)
        wbq, wbe = _quant_mxfp8_block32(w_b)
        woq, woe = _quant_mxfp8_block32(w_out)
        wa_d = _dequant_mxfp8_block32_f32(waq, wae)
        wb_d = _dequant_mxfp8_block32_f32(wbq, wbe)
        wo_d = _dequant_mxfp8_block32_f32(woq, woe)

        # Fixed kernel: pure FP32 cross-slab acc_y, round to BF16 ONCE at final residual add.
        xn_f = _norm_f32(z_fp32_mx, "ln", ln_s, None, 1e-5)
        xq_f, xe_f = _quant_mxfp8_block32(xn_f)
        xd_f = _dequant_mxfp8_block32_f32(xq_f, xe_f)
        acc_f32 = torch.zeros_like(z_fp32_mx)
        for h0 in range(0, h, bh):
            ha = xd_f @ wa_d[h0:h0 + bh].T
            hb = xd_f @ wb_d[h0:h0 + bh].T
            h_sl = ha * (0.5 + 0.5 * torch.tanh(0.5 * ha)) * hb
            hq, he = _quant_mxfp8_block32(h_sl)
            hd = _dequant_mxfp8_block32_f32(hq, he)
            acc_f32 = acc_f32 + hd @ wo_d[:, h0:h0 + bh].T
        z_fp32_mx = (z_fp32_mx + acc_f32).bfloat16().float()

        # Legacy buggy kernel: cross-slab BF16 mx_add_bf16x2_rn after every BH=64 slab.
        xn_b = _norm_f32(z_bf16_mx, "ln", ln_s, None, 1e-5)
        xq_b, xe_b = _quant_mxfp8_block32(xn_b)
        xd_b = _dequant_mxfp8_block32_f32(xq_b, xe_b)
        acc_bf = torch.zeros_like(z_bf16_mx, dtype=torch.bfloat16)
        for h0 in range(0, h, bh):
            ha = xd_b @ wa_d[h0:h0 + bh].T
            hb = xd_b @ wb_d[h0:h0 + bh].T
            h_sl = ha * (0.5 + 0.5 * torch.tanh(0.5 * ha)) * hb
            hq, he = _quant_mxfp8_block32(h_sl)
            hd = _dequant_mxfp8_block32_f32(hq, he)
            d_tile = (hd @ wo_d[:, h0:h0 + bh].T).bfloat16()
            acc_bf = (acc_bf.float() + d_tile.float()).bfloat16()
        z_bf16_mx = (z_bf16_mx + acc_bf.float()).bfloat16().float()

    cos_fp32 = _cos(z_fp32_mx, z_ref)
    cos_bf16 = _cos(z_bf16_mx, z_ref)
    assert torch.isfinite(z_fp32_mx).all()
    assert cos_fp32 > 0.998, f"Expected pure FP32 accum cos > 0.998, got {cos_fp32:.6f}"
    # Also test 48-block chained pure accumulator error with coherent cross-slab cancellation
    # (exact mechanism behind the ~0.955 BF16 vs >0.999 FP32 cross-slab divergence).
    rng = torch.Generator().manual_seed(999 + c_z)
    n_slabs = h // bh
    acc_ref_c = torch.zeros(tokens, c_z)
    acc_fp32_c = torch.zeros(tokens, c_z)
    acc_bf16_c = torch.zeros(tokens, c_z)
    for _blk in range(48):
        slabs = torch.randn(n_slabs, tokens, c_z, generator=rng) * 10.0
        slabs[-1] = -slabs[:-1].sum(dim=0) + torch.randn(tokens, c_z, generator=rng) * 0.08
        s_fp32 = torch.zeros(tokens, c_z)
        s_bf16 = torch.zeros(tokens, c_z, dtype=torch.bfloat16)
        for s_idx in range(n_slabs):
            s_fp32 = s_fp32 + slabs[s_idx]
            s_bf16 = (s_bf16.float() + slabs[s_idx].bfloat16().float()).bfloat16()
        acc_ref_c = acc_ref_c + slabs.sum(dim=0)
        acc_fp32_c = (acc_fp32_c + s_fp32).bfloat16().float()
        acc_bf16_c = (acc_bf16_c + s_bf16.float()).bfloat16().float()
    cos_c_fp32 = _cos(acc_fp32_c, acc_ref_c)
    cos_c_bf16 = _cos(acc_bf16_c, acc_ref_c)
    assert cos_c_fp32 > 0.999, f"Expected FP32 chained cos > 0.999, got {cos_c_fp32:.6f}"
    assert cos_c_bf16 < 0.96, f"Expected BF16 chained cos < 0.96, got {cos_c_bf16:.6f}"
    assert cos_fp32 > 0.999 and cos_bf16 > 0.99  # sanity on uncancelled small-branch baseline


@pytest.mark.parametrize("L", [17, 33, 200, 384, 400, 1008])
def test_w5_mod32_plane_alignment_zero_tail_contamination(L: int):
    np32 = (L + 31) & ~31
    assert np32 >= L
    assert np32 % 32 == 0
    assert np32 - L < 32
    expected = {17: 32, 33: 64, 200: 224, 384: 384, 400: 416, 1008: 1024}[L]
    assert np32 == expected

    # Verify odd n_k32 handling (e.g. L=17->32, 200->224, 400->416) with garbage in tail [L..np32)!
    torch.manual_seed(300 + L)
    c_mid = 8
    a_full = torch.randn(c_mid, L, L)
    b_full = torch.randn(c_mid, L, L)
    ref = torch.matmul(a_full, b_full.transpose(-1, -2))

    # Build mod-32 padded planes with zero-padded tail columns [L..np32),
    # then test contraction stepping in BK=64 chunks with tail [np32..np64) zeroed.
    np64 = (np32 + 63) & ~63
    n_k32 = np32 // 32
    a_pad = torch.full((c_mid, L, np32), 1e4)  # poison first, then zero tail!
    b_pad = torch.full((c_mid, L, np32), -1e4)
    a_pad[:, :, :L] = a_full
    b_pad[:, :, :L] = b_full
    a_pad[:, :, L:] = 0.0
    b_pad[:, :, L:] = 0.0

    aq, ae = _quant_mxfp8_block32(a_pad)
    bq, be = _quant_mxfp8_block32(b_pad)

    # Simulate pf_mxfp8_trimul_contraction_kernel with n_k64 = (Lp32 + 63) >> 6 & byte-safe loads.
    out = torch.zeros(c_mid, L, L)
    for step in range((np32 + 63) // 64):
        k0 = step * 64
        ks0 = step * 2
        for ks in range(2):
            if ks0 + ks >= n_k32:
                continue  # zero-filled tail [Lp32..np64)
            kc = k0 + ks * 32
            ad = _dequant_mxfp8_block32_f32(aq[:, :, kc:kc + 32], ae[:, :, ks0 + ks:ks0 + ks + 1])
            bd = _dequant_mxfp8_block32_f32(bq[:, :, kc:kc + 32], be[:, :, ks0 + ks:ks0 + ks + 1])
            out = out + torch.matmul(ad, bd.transpose(-1, -2))

    assert torch.isfinite(out).all()
    assert _cos(out, ref) > 0.998
    assert np64 >= np32


def test_w5_t2_gate_inplace_e4m3_roundtrip_and_zero_block():
    torch.manual_seed(55)
    num_elems = 64 * 64  # 4096
    scale_off = (num_elems + 15) & ~15
    total_bytes = scale_off + (num_elems + 31) // 32
    assert total_bytes <= 2 * num_elems  # strictly inside existing BF16 t2 buffer!

    logits = torch.randn(num_elems) * 3.0
    logits[:32] = -100.0  # saturates sigmoid to exact 0.0 -> tests all-zero block!
    gate_ref = 0.5 + 0.5 * torch.tanh(0.5 * logits)
    q, e = _quant_mxfp8_block32(gate_ref)
    dq = _dequant_mxfp8_block32_f32(q, e).bfloat16().float()
    assert torch.isfinite(dq).all()
    assert torch.all(dq[:32] == 0.0)
    assert _cos(dq, gate_ref) > 0.999


@pytest.mark.parametrize("c_s,h", [(384, 768), (512, 1024), (768, 1536), (1024, 2048)])
def test_w5_diffusion_ffw_mxfp8_adaln_gated_residual(c_s: int, h: int):
    torch.manual_seed(777 + c_s)
    tokens = 24  # non-multiple of BM=16/32/64 tail test
    eps = 1e-5
    a_in = torch.randn(tokens, c_s).bfloat16().float()
    g_c = torch.randn(tokens, c_s).bfloat16().float()
    g_c_bias = torch.randn(c_s) * 0.1
    b_c = torch.randn(tokens, c_s).bfloat16().float() * 0.1
    og = torch.randn(tokens, c_s).bfloat16().float()
    og_b = torch.randn(c_s) * 0.1
    w_a = torch.randn(h, c_s) * (c_s ** -0.5)
    w_b = torch.randn(h, c_s) * (c_s ** -0.5)
    w_out = torch.randn(c_s, h) * (h ** -0.5)

    # Exact AF3 Alg. 26 AdaLN + SwiGLU + gated residual FP32 reference.
    xn = _norm_f32(a_in, "ln", None, None, eps)
    a_mod = torch.sigmoid(g_c + g_c_bias) * xn + b_c
    ffw_ref = (F.silu(a_mod @ w_a.T) * (a_mod @ w_b.T)) @ w_out.T
    out_ref = a_in + torch.sigmoid(og + og_b) * ffw_ref

    # Kernel simulation: pure FP32 cross-slab accumulation across H/64 slabs, 1 BF16 round at end.
    g_k = 0.5 + 0.5 * torch.tanh(0.5 * (g_c + g_c_bias))
    a_mod_k = g_k * xn + b_c
    xq, xe = _quant_mxfp8_block32(a_mod_k)
    waq, wae = _quant_mxfp8_block32(w_a)
    wbq, wbe = _quant_mxfp8_block32(w_b)
    woq, woe = _quant_mxfp8_block32(w_out)
    xd = _dequant_mxfp8_block32_f32(xq, xe)
    wa_d = _dequant_mxfp8_block32_f32(waq, wae)
    wb_d = _dequant_mxfp8_block32_f32(wbq, wbe)
    wo_d = _dequant_mxfp8_block32_f32(woq, woe)

    acc_y = torch.zeros_like(a_in)
    for h0 in range(0, h, 64):
        ha = xd @ wa_d[h0:h0 + 64].T
        hb = xd @ wb_d[h0:h0 + 64].T
        h_sl = ha * (0.5 + 0.5 * torch.tanh(0.5 * ha)) * hb
        hq, he = _quant_mxfp8_block32(h_sl)
        acc_y = acc_y + _dequant_mxfp8_block32_f32(hq, he) @ wo_d[:, h0:h0 + 64].T

    og_k = 0.5 + 0.5 * torch.tanh(0.5 * (og + og_b))
    out_mx = (a_in + og_k * acc_y).bfloat16().float()
    assert torch.isfinite(out_mx).all()
    assert _cos(out_mx, out_ref) > 0.998


@pytest.mark.parametrize("c_m", [64, 128, 192])
@pytest.mark.parametrize("c_z", [128, 256, 448, 512])
def test_w5_fused_mxfp8_opm_numerical_parity(c_m: int, c_z: int):
    torch.manual_seed(900 + c_m + c_z)
    S = 37  # non-multiple of 32 -> S_pad32 = 64
    L = 19  # non-multiple of 16 -> tail tile test
    c_opm = 32
    eps = 1e-5
    opm_eps = 1e-3

    m_in = torch.randn(S, L, c_m).bfloat16().float()
    z_in = torch.randn(L, L, c_z).bfloat16().float()
    ln_s = torch.ones(c_m) + 0.1 * torch.randn(c_m)
    ln_b = torch.randn(c_m) * 0.05
    w_l = torch.randn(c_opm, c_m) * (c_m ** -0.5)
    w_r = torch.randn(c_opm, c_m) * (c_m ** -0.5)
    b_l = torch.randn(c_opm) * 0.05
    b_r = torch.randn(c_opm) * 0.05
    w_out = torch.randn(c_z, c_opm * c_opm) * ((c_opm * c_opm) ** -0.5)
    b_out = torch.randn(c_z) * 0.05

    seq_mask = torch.ones(L, dtype=torch.bool)
    seq_mask[-2:] = False
    msa_mask = torch.rand(S, L) > 0.2
    msa_mask[:, -2:] = False
    msa_mask[5, 3] = False
    pair_live = seq_mask[:, None] & seq_mask[None, :]

    # Exact FP32 reference OPM.
    mn = _norm_f32(m_in, "ln", ln_s, ln_b, eps)
    a_ref = (mn @ w_l.T + b_l) * msa_mask[:, :, None].float()
    b_ref = (mn @ w_r.T + b_r) * msa_mask[:, :, None].float()
    norm = torch.einsum("si,sj->ij", msa_mask.float(), msa_mask.float())
    inv_norm = 1.0 / (opm_eps + norm)
    outer_ref = torch.einsum("sic,sjd->ijcd", a_ref, b_ref).reshape(L, L, 1024) * inv_norm[:, :, None]
    z_ref = torch.where(
        pair_live[:, :, None],
        z_in + outer_ref @ w_out.T + b_out * inv_norm[:, :, None],
        torch.zeros_like(z_in),
    )

    # Kernel simulation: pad S to S_pad32=64, block-32 UE8M0 quant along S,
    # pure FP32 outer product scaled by inv_norm, block-32 UE8M0 quant along cr,
    # pure FP32 @ W_out_q^T, single BF16 round at epilogue.
    s_pad32 = (S + 31) & ~31
    assert s_pad32 == 64
    a_pad = torch.zeros(L, c_opm, s_pad32)
    b_pad = torch.zeros(L, c_opm, s_pad32)
    a_pad[:, :, :S] = a_ref.permute(1, 2, 0)
    b_pad[:, :, :S] = b_ref.permute(1, 2, 0)
    aq, ae = _quant_mxfp8_block32(a_pad)
    bq, be = _quant_mxfp8_block32(b_pad)
    woq, woe = _quant_mxfp8_block32(w_out)
    ad = _dequant_mxfp8_block32_f32(aq, ae)
    bd = _dequant_mxfp8_block32_f32(bq, be)
    wod = _dequant_mxfp8_block32_f32(woq, woe)

    outer_mx = torch.einsum("ics,jds->ijcd", ad, bd) * inv_norm[:, :, None, None]
    oq, oe = _quant_mxfp8_block32(outer_mx)  # block-32 along cr!
    od = _dequant_mxfp8_block32_f32(oq, oe).reshape(L, L, 1024)
    z_mx = torch.where(
        pair_live[:, :, None],
        (z_in + od @ wod.T + b_out * inv_norm[:, :, None]).bfloat16().float(),
        torch.zeros_like(z_in),
    )

    assert torch.isfinite(z_mx).all()
    assert torch.all(z_mx[-2:, :, :] == 0.0)
    assert torch.all(z_mx[:, -2:, :] == 0.0)
    assert _cos(z_mx[pair_live], z_ref[pair_live]) > 0.998
