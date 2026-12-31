# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU C11/C++20/CUDA-stub compile & ctypes runtime parity tests for Wave 14 Track W14-B.

Covers `afm_sparse_edge_api.h`, `sparse_edge_engine.{hpp,cpp}`, and `sparse_edge_tu.cu`:
  - Strict C11 (`-Wpadded -Werror`) + C++20 (`-Werror`) host-ref and `-DAFM_EDGE_HAS_CUDA=1` builds.
  - Strict C++17 (`-Werror`) syntax check of `sparse_edge_tu.cu` against minimal CUDA stubs.
  - Capture-safety static check (no dynamic alloc/sync/print calls in CUDA TU).
  - ABI size/offset/query_sizes/error-validation and CUDA-stub dispatch checks.
  - Exact ctypes parity vs PyTorch autograd for:
      * Primitive 1: self/cross kNN + RBF + unit vectors + tie-breaking + NaN/Inf/mask safety.
      * Primitive 2: sparse edge attention fwd/bwd (FP32 & BF16, bias, mask, all-masked, OOB idx).
      * Primitive 3: edge message reduce fwd/bwd (SUM/MEAN/MAX, edge_feat, linear/sigmoid gate, FP32 & BF16).
"""

from __future__ import annotations

import ctypes
import math
import pathlib
import re
import shutil
import subprocess

import pytest
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ABI_HEADER = REPO_ROOT / "csrc" / "core" / "abi" / "afm_sparse_edge_api.h"
ENGINE_HPP = REPO_ROOT / "csrc" / "core" / "engine" / "sparse_edge_engine.hpp"
ENGINE_CPP = REPO_ROOT / "csrc" / "core" / "engine" / "sparse_edge_engine.cpp"
KERNEL_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "sparse_edge_tu.cu"

# ABI constants mirroring afm_sparse_edge_api.h
AFM_EDGE_API_VERSION = 1
AFM_EDGE_ALIGN = 256

AFM_EDGE_OK = 0
AFM_EDGE_ERR_INVALID_ARG = 1
AFM_EDGE_ERR_UNSUPPORTED = 2
AFM_EDGE_ERR_CUDA = 3
AFM_EDGE_ERR_OOM = 4

AFM_EDGE_REDUCE_SUM = 0
AFM_EDGE_REDUCE_MEAN = 1
AFM_EDGE_REDUCE_MAX = 2

AFM_EDGE_OP_KNN = 0
AFM_EDGE_OP_ATTN_FWD = 1
AFM_EDGE_OP_ATTN_BWD = 2
AFM_EDGE_OP_REDUCE_FWD = 3
AFM_EDGE_OP_REDUCE_BWD = 4

AFM_EDGE_KNN_EXCLUDE_SELF = 1 << 0
AFM_EDGE_KNN_COMPUTE_RBF = 1 << 1
AFM_EDGE_KNN_COMPUTE_UNIT = 1 << 2

AFM_EDGE_FLAG_BF16_IO = 1 << 0
AFM_EDGE_FLAG_HAS_EDGE_BIAS = 1 << 1
AFM_EDGE_FLAG_HAS_MASK = 1 << 2
AFM_EDGE_FLAG_HAS_EDGE_FEAT = 1 << 3
AFM_EDGE_FLAG_HAS_GATE = 1 << 4
AFM_EDGE_FLAG_GATE_SIGMOID = 1 << 5


class AfmEdgeQueryArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("op_kind", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D_or_C", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
    ]


class AfmEdgeSizesV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("scratch_bytes", ctypes.c_uint64),
    ]


class AfmEdgeKnnArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("num_rbf", ctypes.c_uint32),
        ("rbf_min", ctypes.c_float),
        ("rbf_max", ctypes.c_float),
        ("rbf_sigma", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("_pad0", ctypes.c_uint32),
        ("coords_q", ctypes.c_void_p),
        ("coords_k", ctypes.c_void_p),
        ("mask_q", ctypes.c_void_p),
        ("mask_k", ctypes.c_void_p),
        ("nbr_idx", ctypes.c_void_p),
        ("nbr_dist", ctypes.c_void_p),
        ("nbr_mask", ctypes.c_void_p),
        ("rbf_out", ctypes.c_void_p),
        ("unit_vec_out", ctypes.c_void_p),
    ]


class AfmEdgeAttnFwdArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("_pad0", ctypes.c_uint32),
        ("q", ctypes.c_void_p),
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("nbr_idx", ctypes.c_void_p),
        ("edge_bias", ctypes.c_void_p),
        ("nbr_mask", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("lse", ctypes.c_void_p),
    ]


class AfmEdgeAttnBwdArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("_pad0", ctypes.c_uint32),
        ("d_out", ctypes.c_void_p),
        ("q", ctypes.c_void_p),
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("nbr_idx", ctypes.c_void_p),
        ("edge_bias", ctypes.c_void_p),
        ("nbr_mask", ctypes.c_void_p),
        ("lse", ctypes.c_void_p),
        ("d_q", ctypes.c_void_p),
        ("d_k", ctypes.c_void_p),
        ("d_v", ctypes.c_void_p),
        ("d_edge_bias", ctypes.c_void_p),
        ("scratch", ctypes.c_void_p),
        ("scratch_bytes", ctypes.c_uint64),
    ]


class AfmEdgeReduceFwdArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reduce_op", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("src_nodes", ctypes.c_void_p),
        ("nbr_idx", ctypes.c_void_p),
        ("edge_feat", ctypes.c_void_p),
        ("gate", ctypes.c_void_p),
        ("nbr_mask", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("argmax_idx", ctypes.c_void_p),
    ]


class AfmEdgeReduceBwdArgsV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reduce_op", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N_q", ctypes.c_uint32),
        ("N_k", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("d_out", ctypes.c_void_p),
        ("src_nodes", ctypes.c_void_p),
        ("nbr_idx", ctypes.c_void_p),
        ("edge_feat", ctypes.c_void_p),
        ("gate", ctypes.c_void_p),
        ("nbr_mask", ctypes.c_void_p),
        ("argmax_idx", ctypes.c_void_p),
        ("d_src_nodes", ctypes.c_void_p),
        ("d_edge_feat", ctypes.c_void_p),
        ("d_gate", ctypes.c_void_p),
        ("scratch", ctypes.c_void_p),
        ("scratch_bytes", ctypes.c_uint64),
    ]


def _align256(x: int) -> int:
    return (x + 255) & ~255


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.detach().float()
    e = expected.detach().float()
    denom = float(torch.linalg.norm(e.reshape(-1)).item())
    num = float(torch.linalg.norm((a - e).reshape(-1)).item())
    if denom == 0.0:
        return num
    return num / denom


def _bind_lib(path: pathlib.Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.afm_edge_api_version.argtypes = []
    lib.afm_edge_api_version.restype = ctypes.c_uint32
    lib.afm_edge_query_sizes.argtypes = [ctypes.POINTER(AfmEdgeQueryArgsV1), ctypes.POINTER(AfmEdgeSizesV1)]
    lib.afm_edge_query_sizes.restype = ctypes.c_int32
    lib.afm_edge_knn_build.argtypes = [ctypes.POINTER(AfmEdgeKnnArgsV1), ctypes.c_void_p]
    lib.afm_edge_knn_build.restype = ctypes.c_int32
    lib.afm_edge_attn_fwd.argtypes = [ctypes.POINTER(AfmEdgeAttnFwdArgsV1), ctypes.c_void_p]
    lib.afm_edge_attn_fwd.restype = ctypes.c_int32
    lib.afm_edge_attn_bwd.argtypes = [ctypes.POINTER(AfmEdgeAttnBwdArgsV1), ctypes.c_void_p]
    lib.afm_edge_attn_bwd.restype = ctypes.c_int32
    lib.afm_edge_message_reduce_fwd.argtypes = [ctypes.POINTER(AfmEdgeReduceFwdArgsV1), ctypes.c_void_p]
    lib.afm_edge_message_reduce_fwd.restype = ctypes.c_int32
    lib.afm_edge_message_reduce_bwd.argtypes = [ctypes.POINTER(AfmEdgeReduceBwdArgsV1), ctypes.c_void_p]
    lib.afm_edge_message_reduce_bwd.restype = ctypes.c_int32
    return lib


@pytest.fixture(scope="module")
def edge_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    cxx = shutil.which("clang++")
    if cxx is None:
        pytest.skip("clang++ not available")
    out_so = tmp_path_factory.mktemp("afm_edge_cpu") / "libafm_sparse_edge_cpu.so"
    proc = subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-O2",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(ENGINE_CPP),
            "-o",
            str(out_so),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Host CPU compile failed:\n{proc.stderr}"
    return _bind_lib(out_so)


def test_struct_layout_and_strict_compiles(tmp_path: pathlib.Path) -> None:
    assert ctypes.sizeof(AfmEdgeQueryArgsV1) == 40
    assert ctypes.sizeof(AfmEdgeSizesV1) == 16
    assert ctypes.sizeof(AfmEdgeKnnArgsV1) == 120
    assert ctypes.sizeof(AfmEdgeAttnFwdArgsV1) == 104
    assert ctypes.sizeof(AfmEdgeAttnBwdArgsV1) == 152
    assert ctypes.sizeof(AfmEdgeReduceFwdArgsV1) == 88
    assert ctypes.sizeof(AfmEdgeReduceBwdArgsV1) == 128

    cc = shutil.which("clang")
    cxx = shutil.which("clang++")
    assert cc is not None and cxx is not None

    # 1. Pure C11 header check with -Wpadded -Werror.
    p_c11 = subprocess.run(
        [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wpadded", "-x", "c", "-fsyntax-only", str(ABI_HEADER)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_c11.returncode == 0, f"C11 header check failed:\n{p_c11.stderr}"

    # 2. C++20 host-ref and -DAFM_EDGE_HAS_CUDA=1 / -DTC2_HAS_CUDA=1 checks.
    for extra in ([], ["-DAFM_EDGE_HAS_CUDA=1"], ["-DTC2_HAS_CUDA=1"]):
        p_cxx = subprocess.run(
            [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", *extra, "-fsyntax-only", str(ENGINE_CPP)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_cxx.returncode == 0, f"C++20 engine check {extra} failed:\n{p_cxx.stderr}"

    # 3. C++17 syntax check of sparse_edge_tu.cu against minimal CUDA stub headers.
    stub_inc = tmp_path / "cuda_stub_inc"
    stub_inc.mkdir()
    (stub_inc / "cuda_runtime.h").write_text(
        """#pragma once
#include <cmath>
#include <cstdint>
struct CUstream_st;
using cudaStream_t = CUstream_st*;
enum cudaError_t { cudaSuccess = 0 };
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
struct uint3_stub { unsigned x, y, z; };
struct dim3 {
  unsigned x, y, z;
  constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __restrict__
#define __restrict__
#endif
inline void __syncthreads() {}
inline void __syncwarp(unsigned = 0xffffffffu) {}
inline unsigned __ballot_sync(unsigned, int pred) { return pred ? 1u : 0u; }
inline int __ffs(int x) { return x ? __builtin_ffs(x) : 0; }
template <typename T> inline T __shfl_sync(unsigned, T v, int) { return v; }
template <typename T> inline T __shfl_up_sync(unsigned, T v, unsigned) { return v; }
template <typename T> inline T __shfl_xor_sync(unsigned, T v, int) { return v; }
inline float atomicAdd(float* addr, float val) { *addr += val; return *addr; }
extern uint3_stub threadIdx;
extern uint3_stub blockIdx;
extern uint3_stub blockDim;
extern uint3_stub gridDim;
using std::isfinite;
using std::expf;
using std::logf;
using std::fmaxf;
using std::sqrtf;
""",
        encoding="utf-8",
    )
    (stub_inc / "cuda_bf16.h").write_text(
        """#pragma once
#include <cstdint>
#include <cstring>
struct __nv_bfloat16 { uint16_t bits; };
inline float __bfloat162float(__nv_bfloat16 x) {
  uint32_t u = static_cast<uint32_t>(x.bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return __nv_bfloat16{static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16)};
}
""",
        encoding="utf-8",
    )
    p_cu = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-x",
            "c++",
            f"-I{stub_inc}",
            "-fsyntax-only",
            str(KERNEL_CU),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_cu.returncode == 0, f"sparse_edge_tu.cu stub syntax check failed:\n{p_cu.stderr}"

    # Also syntax-check the __CUDA_ARCH__ branches for sm_80/90/120!
    for arch in (800, 900, 1200):
        p_cu_arch = subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-D__CUDA_ARCH__={arch}",
                "-x",
                "c++",
                f"-I{stub_inc}",
                "-fsyntax-only",
                str(KERNEL_CU),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_cu_arch.returncode == 0, f"sparse_edge_tu.cu __CUDA_ARCH__={arch} failed:\n{p_cu_arch.stderr}"

    # 4. Capture-safety static check on sparse_edge_tu.cu (strip comments first).
    cu_text = KERNEL_CU.read_text(encoding="utf-8")
    cu_code = re.sub(r"//.*", "", cu_text)
    cu_code = re.sub(r"/\*.*?\*/", "", cu_code, flags=re.S)
    for forbidden in ("cudaMalloc", "cudaFree", "cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaMemcpy", "printf("):
        assert forbidden not in cu_code, f"Forbidden capture-unsafe call {forbidden!r} in sparse_edge_tu.cu"


def test_cuda_stub_dispatch_and_offsets(tmp_path: pathlib.Path) -> None:
    cxx = shutil.which("clang++")
    assert cxx is not None
    stub_cpp = tmp_path / "edge_cuda_stub.cpp"
    stub_cpp.write_text(
        f"""
#define AFM_EDGE_HAS_CUDA 1
#include "{ENGINE_HPP}"
namespace {{
int g_calls[5] = {{}};
uint64_t g_dk_off = 0, g_dv_off = 0, g_dsrc_off = 0;
}}
namespace ariax_formers::sparse_edge {{
int32_t edge_knn_build_cuda(const AfmEdgeKnnArgsV1*, void*) noexcept {{ g_calls[0]++; return AFM_EDGE_OK; }}
int32_t edge_attn_fwd_cuda(const AfmEdgeAttnFwdArgsV1*, void*) noexcept {{ g_calls[1]++; return AFM_EDGE_OK; }}
int32_t edge_attn_bwd_cuda(const AfmEdgeAttnBwdArgsV1*, uint64_t dk, uint64_t dv, void*) noexcept {{
  g_calls[2]++; g_dk_off = dk; g_dv_off = dv; return AFM_EDGE_OK;
}}
int32_t edge_reduce_fwd_cuda(const AfmEdgeReduceFwdArgsV1*, void*) noexcept {{ g_calls[3]++; return AFM_EDGE_OK; }}
int32_t edge_reduce_bwd_cuda(const AfmEdgeReduceBwdArgsV1*, uint64_t ds, void*) noexcept {{
  g_calls[4]++; g_dsrc_off = ds; return AFM_EDGE_OK;
}}
}}
extern "C" int32_t stub_get_calls(int idx) {{ return g_calls[idx]; }}
extern "C" uint64_t stub_get_dk_off() {{ return g_dk_off; }}
extern "C" uint64_t stub_get_dv_off() {{ return g_dv_off; }}
extern "C" uint64_t stub_get_dsrc_off() {{ return g_dsrc_off; }}
""",
        encoding="utf-8",
    )
    so_path = tmp_path / "libedge_cuda_stub.so"
    proc = subprocess.run(
        [cxx, "-std=c++20", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror", "-DAFM_EDGE_HAS_CUDA=1",
         str(ENGINE_CPP), str(stub_cpp), "-o", str(so_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CUDA-stub link failed:\n{proc.stderr}"
    lib = _bind_lib(so_path)
    lib.stub_get_calls.argtypes = [ctypes.c_int]
    lib.stub_get_calls.restype = ctypes.c_int32
    lib.stub_get_dk_off.restype = ctypes.c_uint64
    lib.stub_get_dv_off.restype = ctypes.c_uint64
    lib.stub_get_dsrc_off.restype = ctypes.c_uint64

    B, N_q, N_k, K, H, D, C = 2, 3, 5, 4, 2, 7, 11
    coords = torch.zeros(B, N_k, 3)
    coords_q = coords[:, :N_q, :].contiguous()
    nbr_idx = torch.zeros(B, N_q, K, dtype=torch.int32)
    nbr_dist = torch.zeros(B, N_q, K)
    nbr_mask = torch.ones(B, N_q, K)
    knn = AfmEdgeKnnArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeKnnArgsV1),
        flags=0, B=B, N_q=N_q, N_k=N_k, K=K, num_rbf=0,
        rbf_min=0.0, rbf_max=1.0, rbf_sigma=0.0, eps=1e-6, _pad0=0,
        coords_q=coords_q.data_ptr(), coords_k=coords.data_ptr(), mask_q=None, mask_k=None,
        nbr_idx=nbr_idx.data_ptr(), nbr_dist=nbr_dist.data_ptr(), nbr_mask=nbr_mask.data_ptr(),
        rbf_out=None, unit_vec_out=None,
    )
    assert lib.afm_edge_knn_build(ctypes.byref(knn), None) == AFM_EDGE_OK

    q = torch.zeros(B, N_q, H, D, dtype=torch.bfloat16)
    k = torch.zeros(B, N_k, H, D, dtype=torch.bfloat16)
    v = torch.zeros(B, N_k, H, D, dtype=torch.bfloat16)
    out = torch.zeros(B, N_q, H, D, dtype=torch.bfloat16)
    af = AfmEdgeAttnFwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeAttnFwdArgsV1),
        flags=AFM_EDGE_FLAG_BF16_IO, B=B, N_q=N_q, N_k=N_k, K=K, H=H, D=D, scale=0.0, _pad0=0,
        q=q.data_ptr(), k=k.data_ptr(), v=v.data_ptr(), nbr_idx=nbr_idx.data_ptr(),
        edge_bias=None, nbr_mask=None, out=out.data_ptr(), lse=None,
    )
    assert lib.afm_edge_attn_fwd(ctypes.byref(af), None) == AFM_EDGE_OK

    one_buf = _align256(B * N_k * H * D * 4)
    scratch = torch.zeros(2 * one_buf, dtype=torch.uint8)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    ab = AfmEdgeAttnBwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeAttnBwdArgsV1),
        flags=AFM_EDGE_FLAG_BF16_IO, B=B, N_q=N_q, N_k=N_k, K=K, H=H, D=D, scale=0.0, _pad0=0,
        d_out=out.data_ptr(), q=q.data_ptr(), k=k.data_ptr(), v=v.data_ptr(),
        nbr_idx=nbr_idx.data_ptr(), edge_bias=None, nbr_mask=None, lse=None,
        d_q=None, d_k=dk.data_ptr(), d_v=dv.data_ptr(), d_edge_bias=None,
        scratch=scratch.data_ptr(), scratch_bytes=scratch.numel(),
    )
    assert lib.afm_edge_attn_bwd(ctypes.byref(ab), None) == AFM_EDGE_OK
    assert lib.stub_get_dk_off() == 0
    assert lib.stub_get_dv_off() == one_buf

    src = torch.zeros(B, N_k, C, dtype=torch.bfloat16)
    rout = torch.zeros(B, N_q, C, dtype=torch.bfloat16)
    dsrc = torch.zeros_like(src)
    rf = AfmEdgeReduceFwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeReduceFwdArgsV1),
        flags=AFM_EDGE_FLAG_BF16_IO, reduce_op=AFM_EDGE_REDUCE_SUM,
        B=B, N_q=N_q, N_k=N_k, K=K, C=C,
        src_nodes=src.data_ptr(), nbr_idx=nbr_idx.data_ptr(),
        edge_feat=None, gate=None, nbr_mask=None, out=rout.data_ptr(), argmax_idx=None,
    )
    assert lib.afm_edge_message_reduce_fwd(ctypes.byref(rf), None) == AFM_EDGE_OK

    rb_scratch = torch.zeros(_align256(B * N_k * C * 4), dtype=torch.uint8)
    rb = AfmEdgeReduceBwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeReduceBwdArgsV1),
        flags=AFM_EDGE_FLAG_BF16_IO, reduce_op=AFM_EDGE_REDUCE_SUM,
        B=B, N_q=N_q, N_k=N_k, K=K, C=C,
        d_out=rout.data_ptr(), src_nodes=None, nbr_idx=nbr_idx.data_ptr(),
        edge_feat=None, gate=None, nbr_mask=None, argmax_idx=None,
        d_src_nodes=dsrc.data_ptr(), d_edge_feat=None, d_gate=None,
        scratch=rb_scratch.data_ptr(), scratch_bytes=rb_scratch.numel(),
    )
    assert lib.afm_edge_message_reduce_bwd(ctypes.byref(rb), None) == AFM_EDGE_OK
    assert lib.stub_get_dsrc_off() == 0
    assert [lib.stub_get_calls(i) for i in range(5)] == [1, 1, 1, 1, 1]


def test_api_version_query_sizes_and_validation(edge_lib: ctypes.CDLL) -> None:
    assert edge_lib.afm_edge_api_version() == AFM_EDGE_API_VERSION

    sz = AfmEdgeSizesV1(struct_bytes=ctypes.sizeof(AfmEdgeSizesV1))
    # Zero scratch for KNN / ATTN_FWD / REDUCE_FWD / FP32 BWDs
    for op, flags, expected in (
        (AFM_EDGE_OP_KNN, 0, 0),
        (AFM_EDGE_OP_ATTN_FWD, AFM_EDGE_FLAG_BF16_IO, 0),
        (AFM_EDGE_OP_ATTN_BWD, 0, 0),
        (AFM_EDGE_OP_ATTN_BWD, AFM_EDGE_FLAG_BF16_IO, 2 * _align256(2 * 13 * 4 * 17 * 4)),
        (AFM_EDGE_OP_REDUCE_FWD, AFM_EDGE_FLAG_BF16_IO, 0),
        (AFM_EDGE_OP_REDUCE_BWD, 0, 0),
        (AFM_EDGE_OP_REDUCE_BWD, AFM_EDGE_FLAG_BF16_IO, _align256(2 * 13 * 37 * 4)),
    ):
        qa = AfmEdgeQueryArgsV1(
            struct_bytes=ctypes.sizeof(AfmEdgeQueryArgsV1),
            op_kind=op, B=2, N_q=9, N_k=13, K=8, H=4,
            D_or_C=17 if op in (AFM_EDGE_OP_ATTN_FWD, AFM_EDGE_OP_ATTN_BWD) else 37,
            flags=flags, _pad0=0,
        )
        assert edge_lib.afm_edge_query_sizes(ctypes.byref(qa), ctypes.byref(sz)) == AFM_EDGE_OK
        assert sz.scratch_bytes == expected

    # Unsupported op_kind
    bad_op = AfmEdgeQueryArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeQueryArgsV1),
        op_kind=99, B=1, N_q=1, N_k=1, K=1, H=1, D_or_C=1, flags=0, _pad0=0,
    )
    assert edge_lib.afm_edge_query_sizes(ctypes.byref(bad_op), ctypes.byref(sz)) == AFM_EDGE_ERR_UNSUPPORTED

    # GATE_SIGMOID without HAS_GATE rejected
    bad_gate = AfmEdgeQueryArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeQueryArgsV1),
        op_kind=AFM_EDGE_OP_REDUCE_FWD, B=1, N_q=1, N_k=1, K=1, H=1, D_or_C=8,
        flags=AFM_EDGE_FLAG_GATE_SIGMOID, _pad0=0,
    )
    assert edge_lib.afm_edge_query_sizes(ctypes.byref(bad_gate), ctypes.byref(sz)) == AFM_EDGE_ERR_INVALID_ARG

    # Out-of-bounds K/H/D/C rejected
    for kw in ({"K": 0}, {"K": 65}, {"H": 33}, {"D_or_C": 65}):
        params = dict(struct_bytes=ctypes.sizeof(AfmEdgeQueryArgsV1), op_kind=AFM_EDGE_OP_ATTN_FWD,
                      B=1, N_q=2, N_k=2, K=4, H=2, D_or_C=8, flags=0, _pad0=0)
        params.update(kw)
        qa = AfmEdgeQueryArgsV1(**params)
        assert edge_lib.afm_edge_query_sizes(ctypes.byref(qa), ctypes.byref(sz)) == AFM_EDGE_ERR_INVALID_ARG

    qa_c = AfmEdgeQueryArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeQueryArgsV1),
        op_kind=AFM_EDGE_OP_REDUCE_FWD, B=1, N_q=2, N_k=2, K=4, H=1, D_or_C=513, flags=0, _pad0=0,
    )
    assert edge_lib.afm_edge_query_sizes(ctypes.byref(qa_c), ctypes.byref(sz)) == AFM_EDGE_ERR_INVALID_ARG

    # Bad struct_bytes, bad eps, overlap, and insufficient BF16 scratch
    coords = torch.randn(1, 4, 3)
    nbr_idx = torch.zeros(1, 4, 2, dtype=torch.int32)
    nbr_dist = torch.zeros(1, 4, 2)
    nbr_mask = torch.zeros(1, 4, 2)
    knn_bad = AfmEdgeKnnArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeKnnArgsV1), flags=0,
        B=1, N_q=4, N_k=4, K=2, num_rbf=0, rbf_min=2.0, rbf_max=22.0, rbf_sigma=0.0,
        eps=-1.0, _pad0=0, coords_q=coords.data_ptr(), coords_k=coords.data_ptr(),
        mask_q=None, mask_k=None, nbr_idx=nbr_idx.data_ptr(), nbr_dist=nbr_dist.data_ptr(),
        nbr_mask=nbr_mask.data_ptr(), rbf_out=None, unit_vec_out=None,
    )
    assert edge_lib.afm_edge_knn_build(ctypes.byref(knn_bad), None) == AFM_EDGE_ERR_INVALID_ARG

    # Overlapping output buffers rejected
    knn_bad.eps = 1e-6
    knn_bad.nbr_dist = nbr_idx.data_ptr()
    assert edge_lib.afm_edge_knn_build(ctypes.byref(knn_bad), None) == AFM_EDGE_ERR_INVALID_ARG

    # Auto sigma with rbf_max <= rbf_min rejected
    rbf = torch.zeros(1, 4, 2, 8)
    knn_bad.nbr_dist = nbr_dist.data_ptr()
    knn_bad.flags = AFM_EDGE_KNN_COMPUTE_RBF
    knn_bad.num_rbf = 8
    knn_bad.rbf_min = 5.0
    knn_bad.rbf_max = 5.0
    knn_bad.rbf_out = rbf.data_ptr()
    assert edge_lib.afm_edge_knn_build(ctypes.byref(knn_bad), None) == AFM_EDGE_ERR_INVALID_ARG

    # Insufficient scratch in BF16 attn bwd returns ERR_OOM
    q = torch.randn(1, 2, 2, 4, dtype=torch.bfloat16)
    k = torch.randn(1, 3, 2, 4, dtype=torch.bfloat16)
    v = torch.randn(1, 3, 2, 4, dtype=torch.bfloat16)
    dout = torch.randn(1, 2, 2, 4, dtype=torch.bfloat16)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    idx_s = torch.zeros(1, 2, 2, dtype=torch.int32)
    tiny = torch.zeros(4, dtype=torch.uint8)
    ab_bad = AfmEdgeAttnBwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeAttnBwdArgsV1), flags=AFM_EDGE_FLAG_BF16_IO,
        B=1, N_q=2, N_k=3, K=2, H=2, D=4, scale=0.0, _pad0=0,
        d_out=dout.data_ptr(), q=q.data_ptr(), k=k.data_ptr(), v=v.data_ptr(),
        nbr_idx=idx_s.data_ptr(), edge_bias=None, nbr_mask=None, lse=None,
        d_q=None, d_k=dk.data_ptr(), d_v=dv.data_ptr(), d_edge_bias=None,
        scratch=tiny.data_ptr(), scratch_bytes=4,
    )
    assert edge_lib.afm_edge_attn_bwd(ctypes.byref(ab_bad), None) == AFM_EDGE_ERR_OOM

    # Non-NULL argmax_idx on REDUCE_SUM rejected
    src = torch.randn(1, 3, 4)
    rout = torch.empty(1, 2, 4)
    am = torch.zeros(1, 2, 4, dtype=torch.int32)
    rf_bad = AfmEdgeReduceFwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeReduceFwdArgsV1), flags=0,
        reduce_op=AFM_EDGE_REDUCE_SUM, B=1, N_q=2, N_k=3, K=2, C=4,
        src_nodes=src.data_ptr(), nbr_idx=idx_s.data_ptr(),
        edge_feat=None, gate=None, nbr_mask=None, out=rout.data_ptr(), argmax_idx=am.data_ptr(),
    )
    assert edge_lib.afm_edge_message_reduce_fwd(ctypes.byref(rf_bad), None) == AFM_EDGE_ERR_INVALID_ARG


def _ref_knn(
    coords_q: torch.Tensor,
    coords_k: torch.Tensor,
    K: int,
    exclude_self: bool,
    mask_q: torch.Tensor | None,
    mask_k: torch.Tensor | None,
    num_rbf: int,
    rbf_min: float,
    rbf_max: float,
    rbf_sigma: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    B, N_q, _ = coords_q.shape
    N_k = coords_k.shape[1]
    nbr_idx = torch.zeros(B, N_q, K, dtype=torch.int32)
    nbr_dist = torch.zeros(B, N_q, K, dtype=torch.float32)
    nbr_mask = torch.zeros(B, N_q, K, dtype=torch.float32)
    rbf_out = torch.zeros(B, N_q, K, num_rbf, dtype=torch.float32) if num_rbf > 0 else None
    unit_out = torch.zeros(B, N_q, K, 3, dtype=torch.float32)

    do_excl = exclude_self and (N_q == N_k)
    sigma = rbf_sigma if rbf_sigma > 0.0 else ((rbf_max - rbf_min) / max(num_rbf, 1))
    mus = torch.linspace(rbf_min, rbf_max, num_rbf) if num_rbf > 1 else torch.tensor([rbf_min])

    for b in range(B):
        for i in range(N_q):
            qx, qy, qz = [float(x) for x in coords_q[b, i]]
            mq_ok = mask_q is None or (math.isfinite(float(mask_q[b, i])) and float(mask_q[b, i]) > 0.0)
            if not (mq_ok and math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz)):
                continue
            cands: list[tuple[float, int]] = []
            for j in range(N_k):
                if do_excl and j == i:
                    continue
                if mask_k is not None:
                    mk = float(mask_k[b, j])
                    if not (math.isfinite(mk) and mk > 0.0):
                        continue
                kx, ky, kz = [float(x) for x in coords_k[b, j]]
                if not (math.isfinite(kx) and math.isfinite(ky) and math.isfinite(kz)):
                    continue
                dx = math.fsum([kx, -qx])
                dy = math.fsum([ky, -qy])
                dz = math.fsum([kz, -qz])
                d2 = float(torch.tensor(dx, dtype=torch.float32) ** 2 + torch.tensor(dy, dtype=torch.float32) ** 2 + torch.tensor(dz, dtype=torch.float32) ** 2)
                if not (math.isfinite(d2) and math.isfinite(d2 + eps)):
                    continue
                cands.append((d2, j))
            cands.sort(key=lambda t: (t[0], t[1]))
            for m, (d2, j) in enumerate(cands[:K]):
                d = math.sqrt(d2 + eps)
                nbr_idx[b, i, m] = j
                nbr_dist[b, i, m] = d
                nbr_mask[b, i, m] = 1.0
                if rbf_out is not None:
                    rbf_out[b, i, m] = torch.exp(-((d - mus) / sigma) ** 2)
                if d > 0.0:
                    unit_out[b, i, m] = (coords_k[b, j] - coords_q[b, i]) / d
    return nbr_idx, nbr_dist, nbr_mask, rbf_out, unit_out


def test_knn_self_cross_ties_nan_and_rbf(edge_lib: ctypes.CDLL) -> None:
    g = torch.Generator().manual_seed(1401)

    # 1. Self-kNN (coords_q == coords_k) with exclude_self, ties, RBF (auto sigma), unit vectors.
    B, N, K, num_rbf = 2, 18, 8, 16
    coords = torch.randn(B, N, 3, generator=g) * 6.0
    # Force exact duplicate coordinates to test deterministic lowest-index tie-breaking.
    coords[0, 5] = coords[0, 2]
    coords[0, 11] = coords[0, 2]
    coords[1, 3] = coords[1, 0]
    mask = torch.ones(B, N)
    mask[0, 7] = 0.0
    mask[1, 12] = float("nan")
    # Inject NaN, Inf, and overflow coords.
    coords[0, 4, 1] = float("nan")
    coords[0, 9, 0] = float("inf")
    coords[1, 6, 2] = 1e25

    nbr_idx = torch.full((B, N, K), -7, dtype=torch.int32)
    nbr_dist = torch.full((B, N, K), -9.0)
    nbr_mask = torch.full((B, N, K), -9.0)
    rbf_out = torch.full((B, N, K, num_rbf), -9.0)
    unit_out = torch.full((B, N, K, 3), -9.0)

    args = AfmEdgeKnnArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeKnnArgsV1),
        flags=AFM_EDGE_KNN_EXCLUDE_SELF | AFM_EDGE_KNN_COMPUTE_RBF | AFM_EDGE_KNN_COMPUTE_UNIT,
        B=B, N_q=N, N_k=N, K=K, num_rbf=num_rbf,
        rbf_min=2.0, rbf_max=22.0, rbf_sigma=0.0, eps=1e-6, _pad0=0,
        coords_q=coords.data_ptr(), coords_k=coords.data_ptr(),
        mask_q=mask.data_ptr(), mask_k=mask.data_ptr(),
        nbr_idx=nbr_idx.data_ptr(), nbr_dist=nbr_dist.data_ptr(), nbr_mask=nbr_mask.data_ptr(),
        rbf_out=rbf_out.data_ptr(), unit_vec_out=unit_out.data_ptr(),
    )
    assert edge_lib.afm_edge_knn_build(ctypes.byref(args), None) == AFM_EDGE_OK

    ref_idx, ref_dist, ref_mask, ref_rbf, ref_unit = _ref_knn(
        coords, coords, K, True, mask, mask, num_rbf, 2.0, 22.0, 0.0, 1e-6
    )
    assert torch.equal(nbr_idx, ref_idx)
    assert torch.equal(nbr_mask, ref_mask)
    assert _rel_l2(nbr_dist, ref_dist) <= 1e-6
    assert ref_rbf is not None and _rel_l2(rbf_out, ref_rbf) <= 1e-5
    assert _rel_l2(unit_out, ref_unit) <= 1e-5
    # Verify invalid query rows emit clean zero sentinels.
    for b, i in ((0, 4), (0, 7), (0, 9), (1, 6), (1, 12)):
        assert torch.all(nbr_idx[b, i] == 0)
        assert torch.all(nbr_dist[b, i] == 0)
        assert torch.all(nbr_mask[b, i] == 0)
        assert torch.all(rbf_out[b, i] == 0)
        assert torch.all(unit_out[b, i] == 0)
    # Coincident query 0,2 must select 5 then 11 (self excluded, lowest index first) with zero NaN.
    assert int(nbr_idx[0, 2, 0]) == 5
    assert int(nbr_idx[0, 2, 1]) == 11
    assert torch.isfinite(unit_out).all()
    assert torch.isfinite(rbf_out).all()

    # 2. Cross-kNN (LigandMPNN protein->ligand) where K > N_k (exhausted sentinel!) & EXCLUDE_SELF ignored.
    B2, N_q, N_k, K2 = 2, 14, 5, 8
    cq = torch.randn(B2, N_q, 3, generator=g) * 5.0
    ck = torch.randn(B2, N_k, 3, generator=g) * 5.0
    cq[0, 0] = ck[0, 0]  # Identical coords at j==i=0 with eps=0 must NOT be excluded and must have unit=0.
    mk = torch.ones(B2, N_k)
    mk[1, :] = 0.0  # All keys masked for batch 1!
    n_idx = torch.full((B2, N_q, K2), -1, dtype=torch.int32)
    n_dist = torch.full((B2, N_q, K2), -1.0)
    n_mask = torch.full((B2, N_q, K2), -1.0)
    n_rbf = torch.full((B2, N_q, K2, 1), -1.0)
    n_unit = torch.full((B2, N_q, K2, 3), -1.0)
    args2 = AfmEdgeKnnArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeKnnArgsV1),
        flags=AFM_EDGE_KNN_EXCLUDE_SELF | AFM_EDGE_KNN_COMPUTE_RBF | AFM_EDGE_KNN_COMPUTE_UNIT,
        B=B2, N_q=N_q, N_k=N_k, K=K2, num_rbf=1,
        rbf_min=0.0, rbf_max=10.0, rbf_sigma=2.5, eps=0.0, _pad0=0,
        coords_q=cq.data_ptr(), coords_k=ck.data_ptr(),
        mask_q=None, mask_k=mk.data_ptr(),
        nbr_idx=n_idx.data_ptr(), nbr_dist=n_dist.data_ptr(), nbr_mask=n_mask.data_ptr(),
        rbf_out=n_rbf.data_ptr(), unit_vec_out=n_unit.data_ptr(),
    )
    assert edge_lib.afm_edge_knn_build(ctypes.byref(args2), None) == AFM_EDGE_OK
    r_idx, r_dist, r_mask, r_rbf, r_unit = _ref_knn(cq, ck, K2, True, None, mk, 1, 0.0, 10.0, 2.5, 0.0)
    assert torch.equal(n_idx, r_idx)
    assert torch.equal(n_mask, r_mask)
    assert _rel_l2(n_dist, r_dist) <= 1e-6
    assert r_rbf is not None and _rel_l2(n_rbf, r_rbf) <= 1e-5
    assert _rel_l2(n_unit, r_unit) <= 1e-5
    assert int(n_idx[0, 0, 0]) == 0 and float(n_dist[0, 0, 0]) == 0.0
    assert torch.all(n_unit[0, 0, 0] == 0.0)
    assert torch.all(n_mask[0, :, N_k:] == 0.0)
    assert torch.all(n_idx[0, :, N_k:] == 0)
    assert torch.all(n_mask[1] == 0.0) and torch.all(n_idx[1] == 0)


def _ref_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    nbr_idx: torch.Tensor,
    edge_bias: torch.Tensor | None,
    nbr_mask: torch.Tensor | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, N_q, H, D = q.shape
    N_k = k.shape[1]
    K = nbr_idx.shape[2]
    eff_scale = scale if scale > 0.0 else (1.0 / math.sqrt(D))
    idx_ok = (nbr_idx >= 0) & (nbr_idx < N_k)
    safe_idx = nbr_idx.clamp(0, N_k - 1).long()
    valid = idx_ok
    if nbr_mask is not None:
        valid = valid & torch.isfinite(nbr_mask) & (nbr_mask > 0.0)

    b_arange = torch.arange(B)[:, None, None]
    kg = k[b_arange, safe_idx]  # [B, N_q, K, H, D]
    vg = v[b_arange, safe_idx]
    logits = (q.unsqueeze(2) * kg).sum(dim=-1) * eff_scale  # [B, N_q, K, H]
    if edge_bias is not None:
        logits = logits + edge_bias
    valid_h = valid.unsqueeze(-1).expand_as(logits) & torch.isfinite(logits)
    row_has_any = valid_h.any(dim=2, keepdim=True)
    masked_logits = torch.where(valid_h, logits, torch.full_like(logits, -1e9))
    # For truly masked rows use exact -inf handling without NaN.
    lse = torch.where(
        row_has_any.squeeze(2),
        torch.logsumexp(torch.where(valid_h, logits, torch.full_like(logits, float("-inf"))), dim=2),
        torch.zeros(B, N_q, H, dtype=logits.dtype),
    )
    alpha = torch.where(valid_h, torch.exp(masked_logits - lse.unsqueeze(2)), torch.zeros_like(logits))
    out = (alpha.unsqueeze(-1) * vg).sum(dim=2)
    out = torch.where(row_has_any.squeeze(2).unsqueeze(-1), out, torch.zeros_like(out))
    return out, lse


@pytest.mark.parametrize("bf16_io", [False, True])
@pytest.mark.parametrize("with_bias,with_mask,pass_lse", [(True, True, True), (True, True, False), (False, False, True)])
def test_edge_attn_fwd_bwd_parity(
    edge_lib: ctypes.CDLL,
    bf16_io: bool,
    with_bias: bool,
    with_mask: bool,
    pass_lse: bool,
) -> None:
    g = torch.Generator().manual_seed(1402 + int(bf16_io) * 10 + int(with_bias) * 3 + int(pass_lse))
    B, N_q, N_k, K, H, D = 2, 11, 9, 7, 4, 17
    dtype = torch.bfloat16 if bf16_io else torch.float32
    flags = (AFM_EDGE_FLAG_BF16_IO if bf16_io else 0)
    if with_bias:
        flags |= AFM_EDGE_FLAG_HAS_EDGE_BIAS
    if with_mask:
        flags |= AFM_EDGE_FLAG_HAS_MASK

    q = (torch.randn(B, N_q, H, D, generator=g) * 0.6).to(dtype)
    k = (torch.randn(B, N_k, H, D, generator=g) * 0.6).to(dtype)
    v = (torch.randn(B, N_k, H, D, generator=g) * 0.6).to(dtype)
    dout = (torch.randn(B, N_q, H, D, generator=g) * 0.6).to(dtype)
    # Include deliberate duplicate indices (collision test!) and out-of-range indices (OOB guard test!).
    nbr_idx = torch.randint(0, N_k, (B, N_q, K), generator=g, dtype=torch.int32)
    nbr_idx[0, 1, 2] = nbr_idx[0, 1, 0]
    nbr_idx[0, 2, 0] = -3
    nbr_idx[0, 2, 1] = N_k + 5
    edge_bias = (torch.randn(B, N_q, K, H, generator=g) * 0.3).to(dtype) if with_bias else None
    nbr_mask = torch.ones(B, N_q, K) if with_mask else None
    if nbr_mask is not None:
        nbr_mask[0, 0, :] = 0.0  # all-masked row
        nbr_mask[1, 3, 2::2] = 0.0
        nbr_mask[1, 4, 1] = float("nan")
    if edge_bias is not None and nbr_mask is not None:
        edge_bias[0, 0, :, :] = float("nan")  # masked bias must never pollute softmax

    out = torch.full_like(q, float("nan"))
    lse = torch.full((B, N_q, H), float("nan"), dtype=torch.float32)
    af = AfmEdgeAttnFwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeAttnFwdArgsV1),
        flags=flags, B=B, N_q=N_q, N_k=N_k, K=K, H=H, D=D, scale=0.0, _pad0=0,
        q=q.data_ptr(), k=k.data_ptr(), v=v.data_ptr(), nbr_idx=nbr_idx.data_ptr(),
        edge_bias=edge_bias.data_ptr() if edge_bias is not None else None,
        nbr_mask=nbr_mask.data_ptr() if nbr_mask is not None else None,
        out=out.data_ptr(), lse=lse.data_ptr(),
    )
    assert edge_lib.afm_edge_attn_fwd(ctypes.byref(af), None) == AFM_EDGE_OK

    q_r = q.float().detach().requires_grad_(True)
    k_r = k.float().detach().requires_grad_(True)
    v_r = v.float().detach().requires_grad_(True)
    b_r = edge_bias.float().detach().requires_grad_(True) if edge_bias is not None else None
    ref_out, ref_lse = _ref_attn(q_r, k_r, v_r, nbr_idx, b_r, nbr_mask, 0.0)
    (ref_out * dout.float()).sum().backward()

    tol = 1.5e-2 if bf16_io else 1e-5
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    assert _rel_l2(out, ref_out) <= tol
    assert _rel_l2(lse, ref_lse) <= (1e-5 if not bf16_io else 1e-4)
    if with_mask:
        assert torch.all(out[0, 0] == 0) and torch.all(lse[0, 0] == 0)

    qa = AfmEdgeQueryArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeQueryArgsV1),
        op_kind=AFM_EDGE_OP_ATTN_BWD, B=B, N_q=N_q, N_k=N_k, K=K, H=H, D_or_C=D, flags=flags, _pad0=0,
    )
    sz = AfmEdgeSizesV1(struct_bytes=ctypes.sizeof(AfmEdgeSizesV1))
    assert edge_lib.afm_edge_query_sizes(ctypes.byref(qa), ctypes.byref(sz)) == AFM_EDGE_OK
    scratch = torch.zeros(max(sz.scratch_bytes, 4), dtype=torch.uint8) if sz.scratch_bytes > 0 else None

    dq = torch.full_like(q, 99.0)
    dk = torch.full_like(k, 99.0)
    dv = torch.full_like(v, 99.0)
    db = torch.full_like(edge_bias, 99.0) if edge_bias is not None else None
    ab = AfmEdgeAttnBwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeAttnBwdArgsV1),
        flags=flags, B=B, N_q=N_q, N_k=N_k, K=K, H=H, D=D, scale=0.0, _pad0=0,
        d_out=dout.data_ptr(), q=q.data_ptr(), k=k.data_ptr(), v=v.data_ptr(),
        nbr_idx=nbr_idx.data_ptr(),
        edge_bias=edge_bias.data_ptr() if edge_bias is not None else None,
        nbr_mask=nbr_mask.data_ptr() if nbr_mask is not None else None,
        lse=lse.data_ptr() if pass_lse else None,
        d_q=dq.data_ptr(), d_k=dk.data_ptr(), d_v=dv.data_ptr(),
        d_edge_bias=db.data_ptr() if db is not None else None,
        scratch=scratch.data_ptr() if scratch is not None else None,
        scratch_bytes=scratch.numel() if scratch is not None else 0,
    )
    assert edge_lib.afm_edge_attn_bwd(ctypes.byref(ab), None) == AFM_EDGE_OK
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()
    assert _rel_l2(dq, q_r.grad) <= tol
    assert _rel_l2(dk, k_r.grad) <= tol
    assert _rel_l2(dv, v_r.grad) <= tol
    if db is not None and b_r is not None:
        assert torch.isfinite(db).all()
        assert _rel_l2(db, b_r.grad) <= tol
        assert torch.all(db[0, 2, 0] == 0) and torch.all(db[0, 2, 1] == 0)
        if with_mask:
            assert torch.all(db[0, 0] == 0)
    if with_mask:
        assert torch.all(dq[0, 0] == 0)


def test_edge_attn_max_kd_and_selective_null_bwd(edge_lib: ctypes.CDLL) -> None:
    g = torch.Generator().manual_seed(1409)
    B, N_q, N_k, K, H, D = 1, 4, 8, 64, 2, 64
    q = torch.randn(B, N_q, H, D, generator=g) * 0.4
    k = torch.randn(B, N_k, H, D, generator=g) * 0.4
    v = torch.randn(B, N_k, H, D, generator=g) * 0.4
    dout = torch.randn(B, N_q, H, D, generator=g) * 0.4
    nbr_idx = torch.randint(0, N_k, (B, N_q, K), generator=g, dtype=torch.int32)
    out = torch.empty_like(q)
    af = AfmEdgeAttnFwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeAttnFwdArgsV1),
        flags=0, B=B, N_q=N_q, N_k=N_k, K=K, H=H, D=D, scale=0.2, _pad0=0,
        q=q.data_ptr(), k=k.data_ptr(), v=v.data_ptr(), nbr_idx=nbr_idx.data_ptr(),
        edge_bias=None, nbr_mask=None, out=out.data_ptr(), lse=None,
    )
    assert edge_lib.afm_edge_attn_fwd(ctypes.byref(af), None) == AFM_EDGE_OK
    q_r, k_r, v_r = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    ref_out, _ = _ref_attn(q_r, k_r, v_r, nbr_idx, None, None, 0.2)
    (ref_out * dout).sum().backward()
    assert _rel_l2(out, ref_out) <= 1e-5

    # Only d_v requested (d_q, d_k, d_edge_bias all NULL).
    dv = torch.empty_like(v)
    ab = AfmEdgeAttnBwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeAttnBwdArgsV1),
        flags=0, B=B, N_q=N_q, N_k=N_k, K=K, H=H, D=D, scale=0.2, _pad0=0,
        d_out=dout.data_ptr(), q=q.data_ptr(), k=k.data_ptr(), v=v.data_ptr(),
        nbr_idx=nbr_idx.data_ptr(), edge_bias=None, nbr_mask=None, lse=None,
        d_q=None, d_k=None, d_v=dv.data_ptr(), d_edge_bias=None, scratch=None, scratch_bytes=0,
    )
    assert edge_lib.afm_edge_attn_bwd(ctypes.byref(ab), None) == AFM_EDGE_OK
    assert _rel_l2(dv, v_r.grad) <= 1e-5

    # All outputs NULL => valid no-op.
    ab.d_v = None
    assert edge_lib.afm_edge_attn_bwd(ctypes.byref(ab), None) == AFM_EDGE_OK


def _ref_reduce(
    src: torch.Tensor,
    nbr_idx: torch.Tensor,
    edge_feat: torch.Tensor | None,
    gate: torch.Tensor | None,
    gate_sigmoid: bool,
    nbr_mask: torch.Tensor | None,
    reduce_op: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, N_q, K = nbr_idx.shape
    N_k = src.shape[1]
    C = src.shape[2]
    idx_ok = (nbr_idx >= 0) & (nbr_idx < N_k)
    safe_idx = nbr_idx.clamp(0, N_k - 1).long()
    valid = idx_ok
    w = torch.ones_like(nbr_idx, dtype=torch.float32)
    if nbr_mask is not None:
        valid = valid & torch.isfinite(nbr_mask) & (nbr_mask > 0.0)
        w = torch.where(valid, nbr_mask, torch.zeros_like(nbr_mask))
    else:
        w = torch.where(valid, w, torch.zeros_like(w))

    b_arange = torch.arange(B)[:, None, None]
    base = src[b_arange, safe_idx]  # [B, N_q, K, C]
    if edge_feat is not None:
        base = base + edge_feat
    if gate is not None:
        g = torch.sigmoid(gate) if gate_sigmoid else gate
        msg = base * g
    else:
        msg = base
    vm = valid.unsqueeze(-1).expand_as(msg)
    zeroed = torch.where(vm, msg, torch.zeros_like(msg))
    row_has = vm.any(dim=2)
    if reduce_op == AFM_EDGE_REDUCE_SUM:
        return zeroed.sum(dim=2), torch.full((B, N_q, C), -1, dtype=torch.int32)
    if reduce_op == AFM_EDGE_REDUCE_MEAN:
        denom = w.sum(dim=2).clamp(min=1.0).unsqueeze(-1)
        out = zeroed.sum(dim=2) / denom
        return torch.where(row_has, out, torch.zeros_like(out)), torch.full((B, N_q, C), -1, dtype=torch.int32)
    # MAX with lowest-slot tie-breaking via argmax on masked -inf tensor.
    masked_max = torch.where(vm, msg, torch.full_like(msg, float("-inf")))
    vals, idxs = masked_max.max(dim=2)
    out = torch.where(row_has, vals, torch.zeros_like(vals))
    idxs = torch.where(row_has, idxs.to(torch.int32), torch.full_like(idxs, -1, dtype=torch.int32))
    return out, idxs


@pytest.mark.parametrize("reduce_op", [AFM_EDGE_REDUCE_SUM, AFM_EDGE_REDUCE_MEAN, AFM_EDGE_REDUCE_MAX])
@pytest.mark.parametrize("gate_mode", ["none", "linear", "sigmoid"])
@pytest.mark.parametrize("bf16_io", [False, True])
def test_edge_reduce_fwd_bwd_parity(
    edge_lib: ctypes.CDLL,
    reduce_op: int,
    gate_mode: str,
    bf16_io: bool,
) -> None:
    g = torch.Generator().manual_seed(1450 + reduce_op * 17 + len(gate_mode) * 5 + int(bf16_io))
    B, N_q, N_k, K, C = 2, 7, 6, 5, 37
    dtype = torch.bfloat16 if bf16_io else torch.float32
    flags = (AFM_EDGE_FLAG_BF16_IO if bf16_io else 0) | AFM_EDGE_FLAG_HAS_EDGE_FEAT | AFM_EDGE_FLAG_HAS_MASK
    has_gate = gate_mode != "none"
    gate_sig = gate_mode == "sigmoid"
    if has_gate:
        flags |= AFM_EDGE_FLAG_HAS_GATE
    if gate_sig:
        flags |= AFM_EDGE_FLAG_GATE_SIGMOID

    src = (torch.randn(B, N_k, C, generator=g) * 0.7).to(dtype)
    ef = (torch.randn(B, N_q, K, C, generator=g) * 0.5).to(dtype)
    gate = (torch.randn(B, N_q, K, C, generator=g) * 1.2).to(dtype) if has_gate else None
    if gate is not None and gate_sig:
        gate[0, 1, 0, 0] = -40.0
        gate[0, 1, 1, 0] = 40.0
    dout = (torch.randn(B, N_q, C, generator=g) * 0.6).to(dtype)
    nbr_idx = torch.randint(0, N_k, (B, N_q, K), generator=g, dtype=torch.int32)
    nbr_idx[0, 2, 1] = nbr_idx[0, 2, 0]  # collision
    nbr_idx[1, 0, 0] = -5                # OOB negative
    nbr_idx[1, 0, 1] = N_k + 3           # OOB positive
    nbr_mask = torch.ones(B, N_q, K)
    nbr_mask[0, 0, :] = 0.0              # all masked
    nbr_mask[0, 3, 0] = 0.5              # fractional mask weight check for MEAN

    out = torch.full((B, N_q, C), float("nan"), dtype=dtype)
    argmax = torch.full((B, N_q, C), -99, dtype=torch.int32) if reduce_op == AFM_EDGE_REDUCE_MAX else None
    rf = AfmEdgeReduceFwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeReduceFwdArgsV1),
        flags=flags, reduce_op=reduce_op, B=B, N_q=N_q, N_k=N_k, K=K, C=C,
        src_nodes=src.data_ptr(), nbr_idx=nbr_idx.data_ptr(),
        edge_feat=ef.data_ptr(), gate=gate.data_ptr() if gate is not None else None,
        nbr_mask=nbr_mask.data_ptr(), out=out.data_ptr(),
        argmax_idx=argmax.data_ptr() if argmax is not None else None,
    )
    assert edge_lib.afm_edge_message_reduce_fwd(ctypes.byref(rf), None) == AFM_EDGE_OK

    src_r = src.float().detach().requires_grad_(True)
    ef_r = ef.float().detach().requires_grad_(True)
    gate_r = gate.float().detach().requires_grad_(True) if gate is not None else None
    ref_out, ref_am = _ref_reduce(src_r, nbr_idx, ef_r, gate_r, gate_sig, nbr_mask, reduce_op)
    (ref_out * dout.float()).sum().backward()

    tol = 1.5e-2 if bf16_io else 1e-5
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref_out) <= tol
    assert torch.all(out[0, 0] == 0)
    if argmax is not None:
        assert torch.equal(argmax, ref_am)
        assert torch.all(argmax[0, 0] == -1)

    # Test backward both with argmax_idx (if MAX) and with recomputed argmax (argmax_idx=None).
    am_variants = [argmax, None] if reduce_op == AFM_EDGE_REDUCE_MAX else [None]
    for am_buf in am_variants:
        qa = AfmEdgeQueryArgsV1(
            struct_bytes=ctypes.sizeof(AfmEdgeQueryArgsV1),
            op_kind=AFM_EDGE_OP_REDUCE_BWD, B=B, N_q=N_q, N_k=N_k, K=K, H=1, D_or_C=C, flags=flags, _pad0=0,
        )
        sz = AfmEdgeSizesV1(struct_bytes=ctypes.sizeof(AfmEdgeSizesV1))
        assert edge_lib.afm_edge_query_sizes(ctypes.byref(qa), ctypes.byref(sz)) == AFM_EDGE_OK
        scratch = torch.zeros(max(sz.scratch_bytes, 4), dtype=torch.uint8) if sz.scratch_bytes > 0 else None

        dsrc = torch.full_like(src, 999.0)
        def_ = torch.full_like(ef, 999.0)
        dgate = torch.full_like(gate, 999.0) if gate is not None else None
        rb = AfmEdgeReduceBwdArgsV1(
            struct_bytes=ctypes.sizeof(AfmEdgeReduceBwdArgsV1),
            flags=flags, reduce_op=reduce_op, B=B, N_q=N_q, N_k=N_k, K=K, C=C,
            d_out=dout.data_ptr(), src_nodes=src.data_ptr(), nbr_idx=nbr_idx.data_ptr(),
            edge_feat=ef.data_ptr(), gate=gate.data_ptr() if gate is not None else None,
            nbr_mask=nbr_mask.data_ptr(),
            argmax_idx=am_buf.data_ptr() if am_buf is not None else None,
            d_src_nodes=dsrc.data_ptr(), d_edge_feat=def_.data_ptr(),
            d_gate=dgate.data_ptr() if dgate is not None else None,
            scratch=scratch.data_ptr() if scratch is not None else None,
            scratch_bytes=scratch.numel() if scratch is not None else 0,
        )
        assert edge_lib.afm_edge_message_reduce_bwd(ctypes.byref(rb), None) == AFM_EDGE_OK
        assert torch.isfinite(dsrc).all() and torch.isfinite(def_).all()
        assert _rel_l2(dsrc, src_r.grad) <= tol
        assert _rel_l2(def_, ef_r.grad) <= tol
        assert torch.all(def_[0, 0] == 0)
        assert torch.all(def_[1, 0, 0] == 0) and torch.all(def_[1, 0, 1] == 0)
        if dgate is not None and gate_r is not None:
            assert torch.isfinite(dgate).all()
            assert _rel_l2(dgate, gate_r.grad) <= tol
            assert torch.all(dgate[0, 0] == 0)
            assert torch.all(dgate[1, 0, 0] == 0) and torch.all(dgate[1, 0, 1] == 0)


def test_edge_reduce_max_c512_tie_and_minimal_bwd(edge_lib: ctypes.CDLL) -> None:
    B, N_q, N_k, K, C = 1, 2, 3, 4, 512
    src = torch.ones(B, N_k, C) * 2.5  # exact tie across all neighbors!
    nbr_idx = torch.tensor([[[0, 1, 2, 0], [2, 1, 0, 1]]], dtype=torch.int32)
    out = torch.empty(B, N_q, C)
    am = torch.empty(B, N_q, C, dtype=torch.int32)
    rf = AfmEdgeReduceFwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeReduceFwdArgsV1), flags=0,
        reduce_op=AFM_EDGE_REDUCE_MAX, B=B, N_q=N_q, N_k=N_k, K=K, C=C,
        src_nodes=src.data_ptr(), nbr_idx=nbr_idx.data_ptr(),
        edge_feat=None, gate=None, nbr_mask=None, out=out.data_ptr(), argmax_idx=am.data_ptr(),
    )
    assert edge_lib.afm_edge_message_reduce_fwd(ctypes.byref(rf), None) == AFM_EDGE_OK
    assert torch.all(out == 2.5)
    assert torch.all(am == 0)  # lowest slot m=0 wins deterministically!

    # src_nodes == NULL permitted in bwd when argmax_idx provided and d_gate == NULL.
    dout = torch.ones(B, N_q, C) * 3.0
    dsrc = torch.empty_like(src)
    rb = AfmEdgeReduceBwdArgsV1(
        struct_bytes=ctypes.sizeof(AfmEdgeReduceBwdArgsV1), flags=0,
        reduce_op=AFM_EDGE_REDUCE_MAX, B=B, N_q=N_q, N_k=N_k, K=K, C=C,
        d_out=dout.data_ptr(), src_nodes=None, nbr_idx=nbr_idx.data_ptr(),
        edge_feat=None, gate=None, nbr_mask=None, argmax_idx=am.data_ptr(),
        d_src_nodes=dsrc.data_ptr(), d_edge_feat=None, d_gate=None,
        scratch=None, scratch_bytes=0,
    )
    assert edge_lib.afm_edge_message_reduce_bwd(ctypes.byref(rb), None) == AFM_EDGE_OK
    expected = torch.zeros_like(src)
    expected[0, 0] = 3.0
    expected[0, 2] = 3.0
    assert torch.equal(dsrc, expected)
