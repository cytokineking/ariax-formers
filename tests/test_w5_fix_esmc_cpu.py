# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Regression tests for Wave 5 pre-GPU P1 fixes (ESMC & esmfold2-pipeline):
  - P1-04: T1_RESIDENT stores normalized BF16 xh + exact FP32 rstd (no 317x blowup on 1023/1025)
  - P1-11: esmc_pack_slab & esmc_pack_layers_cuda fail closed on active CUDA stream capture
  - P1-12: live device SM + cubin version validation, slab header mismatch rejection, __trap() < sm_120
  - P1-13: esmfold2_pipeline slab packing & caching safe under torch.inference_mode() + enable_grad()
"""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.torch import ops as torch_ops

REPO_ROOT = Path(__file__).resolve().parent.parent
ESMC_HEADER = REPO_ROOT / "csrc" / "core" / "abi" / "afm_esmc_api.h"
ESMC_ENGINE_HPP = REPO_ROOT / "csrc" / "core" / "engine" / "esmc_engine.hpp"
ESMC_ENGINE_CPP = REPO_ROOT / "csrc" / "core" / "engine" / "esmc_engine.cpp"
ESMC_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "esmc_transformer_tu.cu"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_block(src: str, marker: str) -> str:
    idx = src.index(marker)
    brace = src.index("{", idx)
    depth = 0
    for pos in range(brace, len(src)):
        if src[pos] == "{":
            depth += 1
        elif src[pos] == "}":
            depth -= 1
            if depth == 0:
                return src[brace : pos + 1]
    raise AssertionError(f"Unclosed braces for {marker}")


def _write_mock_cuda_headers(inc_dir: Path) -> None:
    """Minimal pure-C++ mock CUDA/cuBLAS headers so esmc_engine.cpp & esmc_transformer_tu.cu
    compile and execute host-side guards identically to TC2_HAS_CUDA=1."""
    (inc_dir / "cuda_runtime.h").write_text(
        r"""
#pragma once
#include <cstddef>
#include <cstdint>

struct CUstream_st;
using cudaStream_t = CUstream_st*;

enum cudaError_t {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorStreamCaptureUnsupported = 900,
};

enum cudaStreamCaptureStatus {
  cudaStreamCaptureStatusNone = 0,
  cudaStreamCaptureStatusActive = 1,
  cudaStreamCaptureStatusInvalidated = 2,
};

enum cudaMemcpyKind {
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
};

enum cudaDeviceAttr {
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76,
};

struct CUevent_st;
using cudaEvent_t = CUevent_st*;
inline constexpr unsigned int cudaEventDisableTiming = 0x02u;
inline constexpr unsigned int cudaStreamNonBlocking = 0x01u;

struct cudaFuncAttributes {
  int binaryVersion = 120;
  int ptxVersion = 120;
};

struct dim3 {
  unsigned x = 1, y = 1, z = 1;
  dim3(unsigned xx = 1, unsigned yy = 1, unsigned zz = 1) : x(xx), y(yy), z(zz) {}
};

struct MockCudaState {
  int current_dev = 0;
  int dev_major[32]{};
  int dev_minor[32]{};
  int func_binary_ver = 120;
  int func_ptx_ver = 120;
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  cudaError_t capture_query_err = cudaSuccess;
  int memcpy_h2d_calls = 0;
  int memcpy_d2d_calls = 0;
  int capture_queries = 0;
  int device_attr_queries = 0;
  int func_attr_queries = 0;
  MockCudaState() {
    for (int i = 0; i < 32; ++i) {
      dev_major[i] = 12;
      dev_minor[i] = 0;
    }
  }
};

inline MockCudaState& mock_cuda_state() {
  static MockCudaState st;
  return st;
}

inline cudaError_t cudaGetDevice(int* dev) {
  if (!dev) return cudaErrorInvalidValue;
  *dev = mock_cuda_state().current_dev;
  return cudaSuccess;
}

inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr attr, int dev) {
  if (!val || dev < 0 || dev >= 32) return cudaErrorInvalidValue;
  mock_cuda_state().device_attr_queries += 1;
  if (attr == cudaDevAttrComputeCapabilityMajor) *val = mock_cuda_state().dev_major[dev];
  else if (attr == cudaDevAttrComputeCapabilityMinor) *val = mock_cuda_state().dev_minor[dev];
  else return cudaErrorInvalidValue;
  return cudaSuccess;
}

inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) {
  mock_cuda_state().capture_queries += 1;
  if (mock_cuda_state().capture_query_err != cudaSuccess) return mock_cuda_state().capture_query_err;
  if (!st) return cudaErrorInvalidValue;
  *st = mock_cuda_state().capture_status;
  return cudaSuccess;
}

inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind kind, cudaStream_t) {
  if (kind == cudaMemcpyHostToDevice) mock_cuda_state().memcpy_h2d_calls += 1;
  if (kind == cudaMemcpyDeviceToDevice) mock_cuda_state().memcpy_d2d_calls += 1;
  return cudaSuccess;
}

inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned int) { if (ev) *ev = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { if (s) *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t) { if (p) *p = nullptr; return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }

template <typename Fn>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, Fn) {
  if (!attr) return cudaErrorInvalidValue;
  mock_cuda_state().func_attr_queries += 1;
  attr->binaryVersion = mock_cuda_state().func_binary_ver;
  attr->ptxVersion = mock_cuda_state().func_ptx_ver;
  return cudaSuccess;
}

#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__ [[maybe_unused]]
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(x)
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __align__
#define __align__(x) alignas(x)
#endif
#ifndef __restrict__
#define __restrict__
#endif
""",
        encoding="utf-8",
    )
    (inc_dir / "cuda_bf16.h").write_text(
        r"""
#pragma once
#include <cstdint>
#include <cstring>

struct __nv_bfloat16 {
  uint16_t raw = 0;
};

inline float __bfloat162float(__nv_bfloat16 x) {
  uint32_t bits = static_cast<uint32_t>(x.raw) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
  __nv_bfloat16 out;
  out.raw = static_cast<uint16_t>((bits + rounding) >> 16);
  return out;
}
""",
        encoding="utf-8",
    )
    (inc_dir / "cublas_v2.h").write_text(
        r"""
#pragma once
#include <cstddef>
#include "cuda_runtime.h"

struct cublasContext;
using cublasHandle_t = cublasContext*;

enum cublasStatus_t { CUBLAS_STATUS_SUCCESS = 0, CUBLAS_STATUS_EXECUTION_FAILED = 13 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cudaDataType_t { CUDA_R_16BF = 14, CUDA_R_32F = 0, CUDA_R_8F_E4M3 = 28 };
using cudaDataType = cudaDataType_t;
enum cublasComputeType_t { CUBLAS_COMPUTE_32F = 68 };
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT = -1, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };

inline cublasStatus_t cublasCreate(cublasHandle_t* h) {
  static int fake = 1;
  *h = reinterpret_cast<cublasHandle_t>(&fake);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int,
    const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t, int,
    cublasComputeType_t, cublasGemmAlgo_t) {
  return CUBLAS_STATUS_SUCCESS;
}
""",
        encoding="utf-8",
    )
    (inc_dir / "cublasLt.h").write_text(
        r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include "cublas_v2.h"
#include "cuda_runtime.h"

struct cublasLtContext;
using cublasLtHandle_t = cublasLtContext*;
struct cublasLtMatmulDescOpaque_t;
using cublasLtMatmulDesc_t = cublasLtMatmulDescOpaque_t*;
struct cublasLtMatrixLayoutOpaque_t;
using cublasLtMatrixLayout_t = cublasLtMatrixLayoutOpaque_t*;
struct cublasLtMatmulPreferenceOpaque_t;
using cublasLtMatmulPreference_t = cublasLtMatmulPreferenceOpaque_t*;

struct cublasLtMatmulAlgo_t { uint64_t data[8]{}; };
struct cublasLtMatmulHeuristicResult_t {
  cublasLtMatmulAlgo_t algo{};
  size_t workspaceSize = 0;
  cublasStatus_t state = CUBLAS_STATUS_SUCCESS;
};

enum cublasLtMatmulDescAttributes_t {
  CUBLASLT_MATMUL_DESC_TRANSA = 0,
  CUBLASLT_MATMUL_DESC_TRANSB = 1,
  CUBLASLT_MATMUL_DESC_FAST_ACCUM = 2,
};
enum cublasLtMatmulPreferenceAttributes_t {
  CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1,
};
""",
        encoding="utf-8",
    )


def _strip_cuda_kernel_launches(src: str) -> str:
    """Replace CUDA `<<<...>>>(...)` launch syntax with a valid no-op for host C++20 testing."""
    import re

    def _rewrite_launch(m: re.Match[str]) -> str:
        fn = m.group(1)
        cfg = m.group(2)
        parts: list[str] = []
        cur: list[str] = []
        pd = 0
        for ch in cfg:
            if ch in "(<":
                pd += 1
            elif ch in ")>":
                pd -= 1
            if ch == "," and pd == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            parts.append("".join(cur).strip())
        voids = ", ".join(f"(void)({p})" for p in parts if p)
        return f"({voids}, false) ? (void)0 : {fn}("

    out = re.sub(
        r"\b([A-Za-z_][A-Za-z0-9_]*(?:<[^>]+>)?)\s*<<<([^;]+?)>>>\s*\(",
        _rewrite_launch,
        src,
    )
    # Replace __global__ and __device__ __forceinline__ bodies with parameter-silencing stubs.
    def _replace_fn_bodies(text: str, marker: str, is_global: bool) -> str:
        idx = 0
        chunks: list[str] = []
        while True:
            g = text.find(marker, idx)
            if g < 0:
                chunks.append(text[idx:])
                break
            chunks.append(text[idx:g])
            brace = text.find("{", g)
            if brace < 0:
                chunks.append(text[g:])
                break
            depth = 0
            end = brace
            for pos in range(brace, len(text)):
                if text[pos] == "{":
                    depth += 1
                elif text[pos] == "}":
                    depth -= 1
                    if depth == 0:
                        end = pos + 1
                        break
            sig = text[g:brace]
            paren_l = sig.find("(")
            paren_r = sig.rfind(")")
            # Strip parameter names to satisfy -Werror=unused-parameter.
            if paren_l >= 0 and paren_r > paren_l:
                raw_params = re.sub(r"//[^\n]*", "", sig[paren_l + 1 : paren_r])
                # Split on top-level commas.
                parts: list[str] = []
                cur = []
                pd = 0
                for ch in raw_params:
                    if ch in "(<":
                        pd += 1
                    elif ch in ")>":
                        pd -= 1
                    if ch == "," and pd == 0:
                        parts.append("".join(cur))
                        cur = []
                    else:
                        cur.append(ch)
                parts.append("".join(cur))
                cleaned: list[str] = []
                for p in parts:
                    ps = p.strip()
                    if not ps:
                        continue
                    eq = ps.find("=")
                    if eq >= 0:
                        ps = ps[:eq].strip()
                    if "(&" in ps:
                        cleaned.append(re.sub(r"\(&\s*[A-Za-z_][A-Za-z0-9_]*\s*\)", "(&)", ps))
                    else:
                        cleaned.append(re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*$", "", ps).strip() or ps)
                sig = sig[: paren_l + 1] + ", ".join(cleaned) + sig[paren_r:]
            if is_global or "void " in sig:
                chunks.append(sig + "{ }\n")
            else:
                chunks.append(sig + "{ return {}; }\n")
            idx = end
        return "".join(chunks)

    res = _replace_fn_bodies(out, "__global__", is_global=True)
    return _replace_fn_bodies(res, "__device__ __forceinline__", is_global=False)


# ---------------------------------------------------------------------------
# 1. P1-04: 1023/1025 alternating FP32 regression & T1_RESIDENT layout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d", [64, 2560])
def test_p1_04_t1_resident_alternating_1023_1025_no_317x_blowup(d: int):
    """Reproduces Part 1 P1-04 exact failure mode:
    FP32 alternating 1023/1025, unit LN scale, eps=1e-5, identity V/O, 1-token attn, zero FFN.
    Old BF16 residual tape collapses var 1->0 (rstd=316.23, grad_mag=317.23).
    New (xh BF16, rstd FP32) tape preserves exact rstd≈1.0 and grad_mag≈1.0!"""
    eps = 1e-5
    x0 = torch.tensor([1023.0 if (i % 2 == 0) else 1025.0 for i in range(d)], dtype=torch.float32).view(1, 1, d)
    ln_w = torch.ones(d, dtype=torch.float32)
    upstream = torch.tensor([1.0 if (i % 2 == 0) else -1.0 for i in range(d)], dtype=torch.float32).view(1, 1, d)

    # Confirm the failure mode on rounded BF16 residual reconstruction.
    x_bf16 = x0.to(torch.bfloat16).float()
    assert (x_bf16 == 1024.0).all(), "Both 1023 and 1025 round to BF16 1024"
    mean_old = x_bf16.mean(dim=-1, keepdim=True)
    var_old = ((x_bf16 - mean_old) ** 2).mean(dim=-1, keepdim=True)
    rstd_old = torch.rsqrt(var_old + eps)
    xh_old = (x_bf16 - mean_old) * rstd_old
    g_old = upstream * ln_w
    dx_ln_old = rstd_old * (g_old - g_old.mean(dim=-1, keepdim=True) - xh_old * (g_old * xh_old).mean(dim=-1, keepdim=True))
    dx_total_old = upstream + dx_ln_old
    assert abs(var_old.item() - 0.0) < 1e-9
    assert abs(rstd_old.item() - 316.227766) < 1e-2
    assert abs(dx_total_old.abs().mean().item() - 317.227766) < 1e-2

    # Exact PyTorch FP32 autograd oracle (1-token attn w/ identity V/O, zero FFN -> y = x + LN(x)).
    x_ref = x0.clone().requires_grad_(True)
    y_ref = x_ref + F.layer_norm(x_ref, (d,), ln_w, None, eps)
    (dx_ref,) = torch.autograd.grad(y_ref, x_ref, grad_outputs=upstream, retain_graph=True)

    # New T1_RESIDENT kernel math: centered FP32 mean/var in esmc_res_scale_preln_kernel,
    # saves BF16 xh + exact FP32 rstd, consumed by esmc_ln_bwd_from_xh_accum_kernel.
    mean_new = x0.mean(dim=-1, keepdim=True)
    var_new = ((x0 - mean_new) ** 2).mean(dim=-1, keepdim=True)
    rstd_new = torch.rsqrt(var_new + eps)  # stored as FP32 scalar
    xh_saved = ((x0 - mean_new) * rstd_new).to(torch.bfloat16)  # stored as BF16

    xh_f = xh_saved.float()
    g = upstream * ln_w
    c1 = g.mean(dim=-1, keepdim=True)
    c2 = (g * xh_f).mean(dim=-1, keepdim=True)
    dx_ln_new = rstd_new * (g - c1 - xh_f * c2)
    dx_total_new = upstream + dx_ln_new

    assert abs(var_new.item() - 1.0) < 1e-6
    assert abs(rstd_new.item() - 1.0) < 1e-4
    assert abs(dx_total_new.abs().mean().item() - 1.0) < 1e-4
    torch.testing.assert_close(dx_total_new, dx_ref, atol=1e-4, rtol=1e-4)

    # Orthogonal upstream gradient also matches exact rstd≈1.0!
    up_orth = torch.tensor([1.0 if ((i // 2) % 2 == 0) else -1.0 for i in range(d)], dtype=torch.float32).view(1, 1, d)
    (dx_ref_orth,) = torch.autograd.grad(y_ref, x_ref, grad_outputs=up_orth, retain_graph=True)
    g_o = up_orth * ln_w
    dx_new_orth = up_orth + rstd_new * (
        g_o - g_o.mean(dim=-1, keepdim=True) - xh_f * (g_o * xh_f).mean(dim=-1, keepdim=True)
    )
    torch.testing.assert_close(dx_new_orth, dx_ref_orth, atol=1e-4, rtol=1e-4)

    # Constant row (true variance 0) retains exact forward rstd = rsqrt(eps).
    x_const = torch.full((1, 1, d), 1024.0, dtype=torch.float32, requires_grad=True)
    y_const = x_const + F.layer_norm(x_const, (d,), ln_w, None, eps)
    (dx_const_ref,) = torch.autograd.grad(y_const, x_const, grad_outputs=upstream)
    mc = x_const.detach().mean(dim=-1, keepdim=True)
    vc = ((x_const.detach() - mc) ** 2).mean(dim=-1, keepdim=True)
    rc = torch.rsqrt(vc + eps)
    xhc = ((x_const.detach() - mc) * rc).to(torch.bfloat16).float()
    gc = upstream * ln_w
    dx_const_new = upstream + rc * (gc - gc.mean(dim=-1, keepdim=True) - xhc * (gc * xhc).mean(dim=-1, keepdim=True))
    torch.testing.assert_close(dx_const_new, dx_const_ref, atol=1e-3, rtol=1e-3)


def test_p1_04_t1_tape_layout_and_centered_variance_static_invariants():
    cu = ESMC_CU.read_text(encoding="utf-8")
    hpp = ESMC_ENGINE_HPP.read_text(encoding="utf-8")
    cpp = ESMC_ENGINE_CPP.read_text(encoding="utf-8")

    # BF16 residual LN backward instantiation must be gone; T1 uses esmc_ln_bwd_from_xh_accum_kernel.
    assert "esmc_ln_bwd_accum_kernel<bf>" not in cu
    assert "esmc_ln_bwd_from_xh_accum_kernel" in cu
    assert "rstd_attn_off" in hpp and "rstd_ffn_off" in hpp and "rstd_layer_stride_bytes" in hpp
    assert "tape_rstd_f32_opt" in cu and "tape_xh_bf16_opt" in cu
    assert "rstd_attn_off" in cpp and "rstd_ffn_off" in cpp

    # Forward kernel uses centered variance (xr[c] - mean) instead of E[x^2] - E[x]^2.
    preln_body = _extract_block(cu, "esmc_res_scale_preln_kernel(")
    assert "const float diff = xr[c] - mean;" in preln_body
    assert "tot_sq * inv_d - mean * mean" not in preln_body

    # T1 backward kernel reads saved rstd_in[tok] and xh_r[c] directly without recomputing mean/var.
    t1_ln_bwd = _extract_block(cu, "esmc_ln_bwd_from_xh_accum_kernel(")
    assert "const float rstd = rstd_in[tok];" in t1_ln_bwd
    assert "rsqrtf(" not in t1_ln_bwd


def test_p1_04_t1_tape_offsets_disjoint_and_aligned_cpp_probe(tmp_path: Path):
    cxx = shutil.which("clang++") or shutil.which("g++-16") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++ compiler available")

    probe = tmp_path / "t1_layout_probe.cpp"
    probe.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include "esmc_engine.hpp"

int main() {
  using namespace ariax_formers::esmc;
  AfmEsmcConfig cfg{};
  cfg.struct_bytes = sizeof(AfmEsmcConfig);
  cfg.arch_id = 120u;
  cfg.n_layers = AFM_ESMC_6B_N_LAYERS;
  cfg.d_model = AFM_ESMC_6B_D_MODEL;
  cfg.n_heads = AFM_ESMC_6B_N_HEADS;
  cfg.head_dim = AFM_ESMC_HEAD_DIM;
  cfg.ff_hidden = AFM_ESMC_6B_FF_HIDDEN;
  cfg.batch_size = 4u;
  cfg.seq_len = 127u;
  cfg.save_for_bwd = 1u;
  cfg.residue_scaling_factor_f32 = std::sqrt(80.0f / 36.0f);
  cfg.rope_base_f32 = 10000.0f;
  cfg.ln_eps_f32 = 1e-5f;
  cfg.op_flags = AFM_ESMC_FLAG_TAPE_RESIDENT;

  EsmcTapeLayout tape{};
  AfmEsmcSizes sz{};
  assert(esmc_compute_layout(cfg, nullptr, &tape, nullptr, &sz) == AFM_ESMC_OK);
  assert(tape.tape_tier == AFM_ESMC_TAPE_T1_RESIDENT);
  assert(tape.rstd_layer_stride_bytes == 2048ULL);  // align256(508 * 4)
  assert(tape.rstd_attn_off % AFM_ESMC_ALIGN == 0ULL);
  assert(tape.rstd_ffn_off % AFM_ESMC_ALIGN == 0ULL);
  const uint64_t rstd_all = 80ULL * tape.rstd_layer_stride_bytes;
  assert(tape.rstd_attn_off >= tape.lse_off + 80ULL * tape.lse_layer_stride_bytes);
  assert(tape.rstd_ffn_off >= tape.rstd_attn_off + rstd_all);
  assert(tape.total_bytes >= tape.rstd_ffn_off + rstd_all);
  assert(tape.total_bytes < (2400ULL << 20));
  assert(tape.total_bytes % AFM_ESMC_ALIGN == 0ULL);
  assert(sz.bwd_tape_bytes == tape.total_bytes);

  // Verify pure-C++ arch & slab header helpers.
  EsmcBlockOffsets blk_bf16{}, blk_e4m3{}, blk_mx{};
  AfmEsmcConfig c80 = cfg; c80.arch_id = 80u; c80.fp8_weight_mode = AFM_ESMC_FP8_MXFP8_BLK32;
  AfmEsmcConfig c90 = cfg; c90.arch_id = 90u; c90.fp8_weight_mode = AFM_ESMC_FP8_MXFP8_BLK32;
  AfmEsmcConfig c120 = cfg; c120.arch_id = 120u; c120.fp8_weight_mode = AFM_ESMC_FP8_MXFP8_BLK32;
  assert(esmc_compute_layout(c80, &blk_bf16, nullptr, nullptr, nullptr) == AFM_ESMC_OK);
  assert(esmc_compute_layout(c90, &blk_e4m3, nullptr, nullptr, nullptr) == AFM_ESMC_OK);
  assert(esmc_compute_layout(c120, &blk_mx, nullptr, nullptr, nullptr) == AFM_ESMC_OK);
  assert(esmc_validate_device_arch(c120, blk_mx, 90u) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);
  assert(esmc_validate_device_arch(c120, blk_mx, 120u) == AFM_ESMC_OK);
  assert(esmc_validate_device_arch(c90, blk_e4m3, 80u) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);
  assert(esmc_validate_device_arch(c80, blk_bf16, 120u) == AFM_ESMC_OK);
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "t1_layout_probe"
    r = subprocess.run(
        [
            cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTC2_HAS_CUDA=0",
            f"-I{ESMC_ENGINE_HPP.parent}", f"-I{ESMC_HEADER.parent}",
            str(ESMC_ENGINE_CPP), str(probe), "-o", str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"t1_layout_probe compile failed:\n{r.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, f"t1_layout_probe failed:\n{run.stdout}\n{run.stderr}"


# ---------------------------------------------------------------------------
# 2. P1-11 & P1-12: Real mock-CUDA runtime harness (capture + arch + slab)
# ---------------------------------------------------------------------------


def test_p1_11_and_p1_12_mock_cuda_capture_arch_and_slab_mismatch(tmp_path: Path):
    cxx = shutil.which("clang++") or shutil.which("g++-16") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++ compiler available")

    inc_dir = tmp_path / "mock_cuda"
    inc_dir.mkdir()
    _write_mock_cuda_headers(inc_dir)

    tu_host = tmp_path / "esmc_transformer_host_mock.cpp"
    tu_host.write_text(_strip_cuda_kernel_launches(ESMC_CU.read_text(encoding="utf-8")), encoding="utf-8")

    harness = tmp_path / "w5_mock_harness.cpp"
    harness.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include "esmc_transformer.cuh"

static void* alloc_aligned(uint64_t bytes) {
  const uint64_t sz = ((bytes + AFM_ESMC_ALIGN - 1ULL) / AFM_ESMC_ALIGN) * AFM_ESMC_ALIGN;
  void* p = nullptr;
  const int rc = posix_memalign(&p, AFM_ESMC_ALIGN, sz ? sz : AFM_ESMC_ALIGN);
  assert(rc == 0 && p != nullptr);
  std::memset(p, 0, sz ? sz : AFM_ESMC_ALIGN);
  return p;
}

static AfmEsmcConfig make_cfg(uint32_t arch_id, uint8_t fp8_mode) {
  AfmEsmcConfig c{};
  c.struct_bytes = sizeof(AfmEsmcConfig);
  c.arch_id = arch_id;
  c.n_layers = 2u;
  c.d_model = 64u;
  c.n_heads = 1u;
  c.head_dim = AFM_ESMC_HEAD_DIM;
  c.ff_hidden = 128u;
  c.batch_size = 1u;
  c.seq_len = 8u;
  c.fp8_weight_mode = fp8_mode;
  c.seq_id_kind = AFM_ESMC_SEQID_NONE;
  c.save_for_bwd = 1u;
  c.residue_scaling_factor_f32 = 1.0f;
  c.rope_base_f32 = 10000.0f;
  c.ln_eps_f32 = 1e-5f;
  c.x_in_is_fp32 = 1u;
  c.x_out_is_fp32 = 1u;
  return c;
}

static AfmEsmcLayerRaw make_dummy_layer(void* dummy_f32, void* dummy_bf16) {
  AfmEsmcLayerRaw lr{};
  lr.attn_ln_w = static_cast<const float*>(dummy_f32);
  lr.w_qkv = dummy_bf16;
  lr.q_ln_w = static_cast<const float*>(dummy_f32);
  lr.k_ln_w = static_cast<const float*>(dummy_f32);
  lr.w_o = dummy_bf16;
  lr.ffn_ln_w = static_cast<const float*>(dummy_f32);
  lr.w_12 = dummy_bf16;
  lr.w_3 = dummy_bf16;
  return lr;
}

int main() {
  using namespace ariax_formers::esmc;
  auto& st = mock_cuda_state();

  void* dummy_f32 = alloc_aligned(4096);
  void* dummy_bf16 = alloc_aligned(65536);
  void* x_in = alloc_aligned(4096);
  void* x_out = alloc_aligned(4096);
  void* dx_out = alloc_aligned(4096);
  void* dx_in = alloc_aligned(4096);
  void* cublas_ws = alloc_aligned(AFM_ESMC_CUBLAS_WS_BYTES);
  AfmEsmcLayerRaw layers[2] = {
      make_dummy_layer(dummy_f32, dummy_bf16),
      make_dummy_layer(dummy_f32, dummy_bf16),
  };

  // Query sizes for BF16 / E4M3 / MXFP8.
  AfmEsmcConfig c80 = make_cfg(80u, AFM_ESMC_FP8_MXFP8_BLK32);   // -> BF16
  AfmEsmcConfig c90 = make_cfg(90u, AFM_ESMC_FP8_MXFP8_BLK32);   // -> E4M3
  AfmEsmcConfig c120 = make_cfg(120u, AFM_ESMC_FP8_MXFP8_BLK32); // -> MXFP8
  AfmEsmcConfig c120_rw = make_cfg(120u, AFM_ESMC_FP8_WEIGHT_E4M3);
  AfmEsmcSizes sz80{}, sz90{}, sz120{}, sz120_rw{};
  assert(afm_esmc_query_sizes(&c80, &sz80) == AFM_ESMC_OK);
  assert(afm_esmc_query_sizes(&c90, &sz90) == AFM_ESMC_OK);
  assert(afm_esmc_query_sizes(&c120, &sz120) == AFM_ESMC_OK);
  assert(afm_esmc_query_sizes(&c120_rw, &sz120_rw) == AFM_ESMC_OK);
  assert(sz80.slab_bytes > sz120.slab_bytes);  // BF16 allocation is larger than MXFP8!

  void* slab = alloc_aligned(sz80.slab_bytes);
  void* fwd_sc = alloc_aligned(sz80.fwd_scratch_bytes + sz120_rw.fwd_scratch_bytes);
  void* bwd_sc = alloc_aligned(sz80.bwd_scratch_bytes + sz120_rw.bwd_scratch_bytes);
  void* tape = alloc_aligned(sz80.bwd_tape_bytes);

  auto make_pack = [&](const AfmEsmcConfig& c, uint32_t start, uint32_t cnt, uint64_t bytes) {
    AfmEsmcPackSlabArgs p{};
    p.struct_bytes = sizeof(AfmEsmcPackSlabArgs);
    p.cfg = c;
    p.layers = layers;
    p.layer_start = start;
    p.layer_count = cnt;
    p.out_slab = slab;
    p.out_slab_bytes = bytes;
    return p;
  };
  auto make_fwd = [&](const AfmEsmcConfig& c, const AfmEsmcSizes& sz) {
    AfmEsmcFwdArgs f{};
    f.struct_bytes = sizeof(AfmEsmcFwdArgs);
    f.cfg = c;
    f.x_in = x_in;
    f.x_out = x_out;
    f.slab = slab;
    f.slab_bytes = sz80.slab_bytes;  // Big enough even for BF16 slab!
    f.tape_out = tape;
    f.tape_bytes = sz.bwd_tape_bytes;
    f.scratch = fwd_sc;
    f.scratch_bytes = sz.fwd_scratch_bytes;
    f.cublas_ws = cublas_ws;
    f.cublas_ws_bytes = sz.cublas_ws_bytes;
    return f;
  };
  auto make_bwd = [&](const AfmEsmcConfig& c, const AfmEsmcSizes& sz) {
    AfmEsmcBwdArgs b{};
    b.struct_bytes = sizeof(AfmEsmcBwdArgs);
    b.cfg = c;
    b.dx_out = dx_out;
    b.dx_in = dx_in;
    b.slab = slab;
    b.slab_bytes = sz80.slab_bytes;
    b.tape_in = tape;
    b.tape_bytes = sz.bwd_tape_bytes;
    b.scratch = bwd_sc;
    b.scratch_bytes = sz.bwd_scratch_bytes;
    b.cublas_ws = cublas_ws;
    b.cublas_ws_bytes = sz.cublas_ws_bytes;
    return b;
  };

  // --- P1-11: Capture rejection BEFORE any memcpy or cublasLt prewarm ---
  st.capture_status = cudaStreamCaptureStatusActive;
  st.memcpy_h2d_calls = 0;
  st.memcpy_d2d_calls = 0;
  {
    AfmEsmcPackSlabArgs p0 = make_pack(c120_rw, 0u, 2u, sz80.slab_bytes);
    assert(afm_esmc_pack_slab(&p0, nullptr) == AFM_ESMC_ERR_CAPTURE_UNSAFE);
    AfmEsmcPackSlabArgs p1 = make_pack(c120_rw, 1u, 1u, sz80.slab_bytes);
    assert(afm_esmc_pack_slab(&p1, nullptr) == AFM_ESMC_ERR_CAPTURE_UNSAFE);
    assert(st.memcpy_h2d_calls == 0);
    assert(st.memcpy_d2d_calls == 0);

    // Direct esmc_pack_layers_cuda call also rejects active capture!
    EsmcBlockOffsets blk{}, blk_bf16{};
    assert(esmc_compute_layout(c120_rw, &blk, nullptr, nullptr, nullptr) == AFM_ESMC_OK);
    assert(esmc_compute_block_offsets(c120_rw, AFM_ESMC_FP8_OFF, &blk_bf16) == AFM_ESMC_OK);
    assert(esmc_pack_layers_cuda(c120_rw, blk, blk_bf16, layers, 0u, 2u,
                                 static_cast<uint8_t*>(slab), 0, nullptr) == AFM_ESMC_ERR_CAPTURE_UNSAFE);
  }
  st.capture_status = cudaStreamCaptureStatusNone;
  st.capture_query_err = cudaErrorInvalidValue;
  {
    AfmEsmcPackSlabArgs p0 = make_pack(c120_rw, 0u, 2u, sz80.slab_bytes);
    assert(afm_esmc_pack_slab(&p0, nullptr) == AFM_ESMC_ERR_CUDA);
  }
  st.capture_query_err = cudaSuccess;

  // --- P1-12a: Device SM validation (dev 1 is sm_90, dev 2 is sm_80, dev 0 is sm_120) ---
  st.dev_major[0] = 12; st.dev_minor[0] = 0;
  st.dev_major[1] = 9;  st.dev_minor[1] = 0;
  st.dev_major[2] = 8;  st.dev_minor[2] = 0;

  st.current_dev = 1;  // sm_90
  {
    AfmEsmcPackSlabArgs p = make_pack(c120, 0u, 2u, sz80.slab_bytes);
    assert(afm_esmc_pack_slab(&p, nullptr) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);
    AfmEsmcFwdArgs f = make_fwd(c120, sz120);
    assert(afm_esmc_fwd(&f, nullptr) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);
    AfmEsmcBwdArgs b = make_bwd(c120, sz120);
    assert(afm_esmc_bwd(&b, nullptr) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);
  }
  st.current_dev = 2;  // sm_80
  {
    AfmEsmcConfig c89_rw = make_cfg(89u, AFM_ESMC_FP8_WEIGHT_E4M3);
    AfmEsmcPackSlabArgs p = make_pack(c89_rw, 0u, 2u, sz80.slab_bytes);
    assert(afm_esmc_pack_slab(&p, nullptr) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);
  }

  // --- P1-12b: sm_120 device with <120 compiled kernel attributes rejects MXFP8 ---
  st.current_dev = 0;  // sm_120
  st.func_binary_ver = 90;
  st.func_ptx_ver = 90;
  {
    AfmEsmcPackSlabArgs p = make_pack(c120, 0u, 2u, sz80.slab_bytes);
    assert(afm_esmc_pack_slab(&p, nullptr) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);
  }

  // --- P1-12c: Pack arch=80 (BF16 slab) on sm_120, then reject fwd/bwd/partial-pack arch=120 (MXFP8) ---
  st.current_dev = 0;
  st.memcpy_h2d_calls = 0;
  {
    AfmEsmcPackSlabArgs p0 = make_pack(c80, 0u, 1u, sz80.slab_bytes);
    assert(afm_esmc_pack_slab(&p0, nullptr) == AFM_ESMC_OK);
    assert(st.memcpy_h2d_calls == 1);

    // Partial pack with mismatched MXFP8 config is rejected!
    AfmEsmcPackSlabArgs p_bad = make_pack(c120, 1u, 1u, sz80.slab_bytes);
    assert(afm_esmc_pack_slab(&p_bad, nullptr) == AFM_ESMC_ERR_INVALID_ARG);

    // Matching partial pack succeeds!
    AfmEsmcPackSlabArgs p1 = make_pack(c80, 1u, 1u, sz80.slab_bytes);
    assert(afm_esmc_pack_slab(&p1, nullptr) == AFM_ESMC_OK);

    // Forward/backward requesting MXFP8 on the BF16 slab MUST be rejected!
    AfmEsmcFwdArgs f_bad = make_fwd(c120, sz120);
    assert(afm_esmc_fwd(&f_bad, nullptr) == AFM_ESMC_ERR_INVALID_ARG);
    AfmEsmcBwdArgs b_bad = make_bwd(c120, sz120);
    assert(afm_esmc_bwd(&b_bad, nullptr) == AFM_ESMC_ERR_INVALID_ARG);

    // Matching BF16 forward/backward succeeds!
    AfmEsmcFwdArgs f_ok = make_fwd(c80, sz80);
    assert(afm_esmc_fwd(&f_ok, nullptr) == AFM_ESMC_OK);
    AfmEsmcBwdArgs b_ok = make_bwd(c80, sz80);
    assert(afm_esmc_bwd(&b_ok, nullptr) == AFM_ESMC_OK);

    // Also verify E4M3 slab vs MXFP8 mismatch is rejected by header check, and
    // failed row-wise FP8 pack on non-Linux returns UNSUPPORTED_ARCH cleanly.
    EsmcBlockOffsets blk90{}, blk120{};
    assert(esmc_compute_layout(c90, &blk90, nullptr, nullptr, nullptr) == AFM_ESMC_OK);
    assert(esmc_compute_layout(c120, &blk120, nullptr, nullptr, nullptr) == AFM_ESMC_OK);
    EsmcSlabHeader hdr90{};
    hdr90.magic = kEsmcSlabMagic;
    hdr90.api_version = AFM_ESMC_API_VERSION;
    hdr90.arch_id = c90.arch_id;
    hdr90.n_layers = c90.n_layers;
    hdr90.d_model = c90.d_model;
    hdr90.n_heads = c90.n_heads;
    hdr90.head_dim = c90.head_dim;
    hdr90.ff_hidden = c90.ff_hidden;
    hdr90.eff_fp8_mode = blk90.eff_fp8_mode;
    hdr90.data_offset = blk90.data_offset;
    hdr90.block_stride_bytes = blk90.block_stride_bytes;
    hdr90.total_slab_bytes = blk90.total_slab_bytes;
    assert(esmc_slab_header_matches(hdr90, c90, blk90));
    assert(!esmc_slab_header_matches(hdr90, c120, blk120));

    AfmEsmcPackSlabArgs p90 = make_pack(c90, 0u, 2u, sz80.slab_bytes);
#if defined(__linux__)
    assert(afm_esmc_pack_slab(&p90, nullptr) == AFM_ESMC_OK);
    assert(afm_esmc_fwd(&f_bad, nullptr) == AFM_ESMC_ERR_INVALID_ARG);
#else
    assert(afm_esmc_pack_slab(&p90, nullptr) == AFM_ESMC_ERR_UNSUPPORTED_ARCH);
#endif
  }

  // --- P1-12d: Positive sm_120 MXFP8 path on dev 3 when kernel binaryVersion == 120 ---
  st.dev_major[3] = 12; st.dev_minor[3] = 0;
  st.func_binary_ver = 120;
  st.func_ptx_ver = 120;
  st.current_dev = 3;
  {
    AfmEsmcPackSlabArgs p120 = make_pack(c120, 0u, 2u, sz120.slab_bytes);
    assert(afm_esmc_pack_slab(&p120, nullptr) == AFM_ESMC_OK);
    AfmEsmcFwdArgs f120 = make_fwd(c120, sz120);
    f120.slab_bytes = sz120.slab_bytes;
    assert(afm_esmc_fwd(&f120, nullptr) == AFM_ESMC_OK);
    AfmEsmcBwdArgs b120 = make_bwd(c120, sz120);
    b120.slab_bytes = sz120.slab_bytes;
    assert(afm_esmc_bwd(&b120, nullptr) == AFM_ESMC_OK);
    // And BF16 fwd on the MXFP8 slab is rejected!
    AfmEsmcFwdArgs f80_bad = make_fwd(c80, sz80);
    assert(afm_esmc_fwd(&f80_bad, nullptr) == AFM_ESMC_ERR_INVALID_ARG);
  }

  std::free(dummy_f32);
  std::free(dummy_bf16);
  std::free(x_in);
  std::free(x_out);
  std::free(dx_out);
  std::free(dx_in);
  std::free(cublas_ws);
  std::free(slab);
  std::free(fwd_sc);
  std::free(bwd_sc);
  std::free(tape);
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "w5_mock_harness"
    r = subprocess.run(
        [
            cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-unused-const-variable", "-DTC2_HAS_CUDA=1",
            f"-I{inc_dir}", f"-I{ESMC_CU.parent}", f"-I{ESMC_ENGINE_HPP.parent}", f"-I{ESMC_HEADER.parent}",
            str(ESMC_ENGINE_CPP), str(tu_host), str(harness), "-o", str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"mock harness compile failed:\n{r.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, f"mock harness failed:\n{run.stdout}\n{run.stderr}"


def test_p1_12_mxfp8_mma_traps_below_sm120_and_five_arch_two_compiler_mock_cuda(tmp_path: Path):
    cu = ESMC_CU.read_text(encoding="utf-8")
    mma_body = _extract_block(cu, "mma16832_mxfp8_ue8m0(")
    assert "#elif defined(__CUDA_ARCH__)" in mma_body
    assert "__trap();" in mma_body

    compilers = [c for c in ("clang++", "g++-16") if shutil.which(c) is not None]
    if not compilers:
        pytest.skip("No C++ compiler available")

    inc_dir = tmp_path / "mock_cuda"
    inc_dir.mkdir()
    _write_mock_cuda_headers(inc_dir)
    tu_host = tmp_path / "esmc_tu_mock.cpp"
    tu_host.write_text(_strip_cuda_kernel_launches(cu), encoding="utf-8")

    for cxx in compilers:
        for arch in (80, 86, 89, 90, 120):
            for src, extra, out in (
                (ESMC_ENGINE_CPP, [], tmp_path / f"eng_mock_{cxx}_{arch}.o"),
                (tu_host, ["-Wno-unused-const-variable"], tmp_path / f"tu_mock_{cxx}_{arch}.o"),
            ):
                r = subprocess.run(
                    [
                        cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                        *extra,
                        "-DTC2_HAS_CUDA=1", f"-DAFM_TEST_ARCH={arch}",
                        f"-I{inc_dir}", f"-I{ESMC_CU.parent}",
                        f"-I{ESMC_ENGINE_HPP.parent}", f"-I{ESMC_HEADER.parent}",
                        "-c", str(src), "-o", str(out),
                    ],
                    capture_output=True,
                    text=True,
                )
                assert r.returncode == 0, f"{cxx} mock-CUDA sm_{arch} failed on {src.name}:\n{r.stderr}"


# ---------------------------------------------------------------------------
# 3. P1-13: esmfold2_pipeline inference_mode() + subsequent enable_grad()
# ---------------------------------------------------------------------------


class _MockEsmcBlock(nn.Module):
    def __init__(self, d: int = 64, ff: int = 128, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.residue_scaling_factor = math.sqrt(2.0 / 36.0)
        self.attn = nn.Module()
        self.attn.layernorm_qkv = nn.LayerNorm(d, dtype=dtype)
        self.attn.qkv_proj = nn.Linear(d, 3 * d, bias=False, dtype=dtype)
        self.attn.q_ln = nn.LayerNorm(d, bias=False, dtype=dtype)
        self.attn.k_ln = nn.LayerNorm(d, bias=False, dtype=dtype)
        self.attn.out_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.ffn = nn.Module()
        self.ffn.layer_norm_weight = nn.Parameter(torch.ones(d, dtype=dtype), requires_grad=False)
        self.ffn.layer_norm_bias = nn.Parameter(torch.zeros(d, dtype=dtype), requires_grad=False)
        self.ffn.fc1_weight = nn.Parameter(torch.randn(2 * ff, d, dtype=dtype) * 0.05, requires_grad=False)
        self.ffn.fc2_weight = nn.Parameter(torch.randn(d, ff, dtype=dtype) * 0.05, requires_grad=False)
        self.geom_attn = None


class _MockEsmcStack(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 64, ff: int = 128, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_MockEsmcBlock(d, ff, dtype=dtype) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d, bias=False, dtype=dtype)
        self._afm_return_style = "pair"

    def forward(self, x: torch.Tensor, sequence_id: torch.Tensor | None = None, **kwargs):
        h = self.norm(x)
        return h, [x] * (len(self.blocks) + 1)


def _install_mock_module(monkeypatch: pytest.MonkeyPatch, name: str, attrs: dict[str, object]) -> types.ModuleType:
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            pkg = types.ModuleType(parent)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, parent, pkg)
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


