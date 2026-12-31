# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Regression tests for Wave 2-4 audit fixes: P0-01, P1-01, P1-05, P1-06, P1-07, P1-08, P1-10, P1-11, P1-15."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import types

import pytest
from _cuda_mock_helpers import ENGINE_FP32_LAUNCHER_STUBS_BODY
import torch

REPO = Path(__file__).resolve().parents[1]
CORE_DIR = REPO / "csrc" / "core"
ABI_DIR = CORE_DIR / "abi"
ENGINE_DIR = CORE_DIR / "engine"
COMMON_KERNELS_DIR = CORE_DIR / "kernels" / "common"
TORCH_EXT_DIR = REPO / "csrc" / "torch_ext"

sys.path.insert(0, str(REPO / "python"))

from ariax_formers.torch import build as torch_build
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import (
    EsmcFp8Mode,
    EsmcSeqIdKind,
    ModelKind,
    OpFlag,
    pack_esmc_slab,
    pack_ref_slab,
)


def _write_cuda_stubs(stub_dir: Path) -> None:
    (stub_dir / "cuda_runtime.h").write_text(
        """
#pragma once
#include <stddef.h>
#include <stdint.h>
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef int cudaError_t;
typedef int cudaMemcpyKind;
typedef int cudaDeviceAttr;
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
typedef int cudaStreamCaptureStatus;
struct cudaDeviceProp { int major; int minor; };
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
"""
    )
    (stub_dir / "cuda_bf16.h").write_text("#pragma once\ntypedef struct { unsigned short x; } __nv_bfloat16;\n")
    (stub_dir / "cuda_fp16.h").write_text("#pragma once\ntypedef struct { unsigned short x; } __half;\n")
    (stub_dir / "cublas_v2.h").write_text(
        """
#pragma once
#include <stddef.h>
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
enum {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUDA_R_16BF = 14,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};
extern "C" cublasStatus_t cublasCreate(cublasHandle_t*);
extern "C" cublasStatus_t cublasSetStream(cublasHandle_t, void*);
extern "C" cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t);
extern "C" cublasStatus_t cublasGemmEx(
    cublasHandle_t, int, int, int, int, int, const void*,
    const void*, int, int, const void*, int, int, const void*,
    void*, int, int, int, int);
"""
    )
    (stub_dir / "cuda_runtime_api.h").write_text("#pragma once\n#include \"cuda_runtime.h\"\n")
    at_cuda = stub_dir / "ATen" / "cuda"
    at_cuda.mkdir(parents=True, exist_ok=True)
    (at_cuda / "CUDAContext.h").write_text(
        """
#pragma once
#include <c10/core/Device.h>
#include <cuda_runtime.h>
namespace at::cuda {
inline cudaDeviceProp* getDeviceProperties(c10::DeviceIndex) {
  static cudaDeviceProp p{12, 0};
  return &p;
}
inline cudaDeviceProp* getCurrentDeviceProperties() {
  static cudaDeviceProp p{12, 0};
  return &p;
}
}
"""
    )
    c10_cuda = stub_dir / "c10" / "cuda"
    c10_cuda.mkdir(parents=True, exist_ok=True)
    (c10_cuda / "CUDAGuard.h").write_text(
        """
#pragma once
#include <c10/core/Device.h>
namespace c10::cuda {
struct CUDAGuard {
  explicit CUDAGuard(c10::DeviceIndex) {}
};
}
"""
    )
    (c10_cuda / "CUDAStream.h").write_text(
        """
#pragma once
#include <c10/core/Device.h>
namespace c10::cuda {
struct CUDAStream {
  void* stream() const { return nullptr; }
};
inline CUDAStream getCurrentCUDAStream(c10::DeviceIndex = -1) { return CUDAStream{}; }
}
"""
    )


def _extract_func_body(src: str, signature_prefix: str) -> str:
    idx = src.find(signature_prefix)
    assert idx != -1, f"Could not find {signature_prefix!r}"
    brace = src.find("{", idx)
    assert brace != -1
    depth = 0
    for pos in range(brace, len(src)):
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
    raise AssertionError(f"Unbalanced braces in {signature_prefix!r}")


# ---------------------------------------------------------------------------
# P0-01: ESMC weight shape validation in afm_torch_bridge.cpp (CUDA + CPU)
# ---------------------------------------------------------------------------


def test_p0_01_esmc_bridge_cuda_syntax_and_shape_validation(tmp_path: Path):
    import sysconfig
    import torch.utils.cpp_extension as ce

    stub_dir = tmp_path / "cuda_stubs"
    stub_dir.mkdir()
    _write_cuda_stubs(stub_dir)

    inc_flags: list[str] = []
    for p in ce.include_paths():
        inc_flags.extend(["-isystem", p])
    inc_flags.extend(["-isystem", sysconfig.get_path("include")])

    # Strict -Wall -Wextra -Werror syntax compile of BOTH CPU and CUDA branches.
    for extra in ([], ["-DAFM_TORCH_HAS_CUDA=1", "-I" + str(stub_dir)]):
        cmd = [
            "c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O1", "-fsyntax-only",
            "-DTORCH_EXTENSION_NAME=afm_torch_test",
            "-I" + str(CORE_DIR), "-I" + str(TORCH_EXT_DIR),
            *extra, *inc_flags,
            str(TORCH_EXT_DIR / "afm_torch_bridge.cpp"),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"afm_torch_bridge.cpp compile failed ({extra}):\n{proc.stderr}"

    # Extract the real py_esmc_pack_slab validation block and execute it on every bad shape.
    bridge_src = (TORCH_EXT_DIR / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    pack_fn = _extract_func_body(bridge_src, "void py_esmc_pack_slab(")
    m_start = pack_fn.find("auto check_shape =")
    m_end = pack_fn.find("AfmEsmcPackSlabArgs args{};")
    assert m_start != -1 and m_end != -1
    check_block = pack_fn[m_start:m_end]

    harness = tmp_path / "esmc_shape_harness.cpp"
    harness.write_text(
        f"""
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace at {{
enum ScalarType {{ kFloat, kBFloat16 }};
struct IntArrayRef {{
  const int64_t* p = nullptr;
  size_t n = 0;
  template <size_t N>
  IntArrayRef(const int64_t (&arr)[N]) : p(arr), n(N) {{}}
  size_t size() const {{ return n; }}
  const int64_t* data() const {{ return p; }}
}};
inline bool operator==(const std::vector<int64_t>& a, const IntArrayRef& b) {{
  if (a.size() != b.n) return false;
  for (size_t i = 0; i < b.n; ++i) {{ if (a[i] != b.p[i]) return false; }}
  return true;
}}
inline std::ostream& operator<<(std::ostream& os, const IntArrayRef& r) {{
  os << "[";
  for (size_t i = 0; i < r.n; ++i) {{ if (i) os << ","; os << r.p[i]; }}
  return os << "]";
}}
struct Tensor {{
  std::vector<int64_t> shp;
  ScalarType dt = kFloat;
  bool def = true;
  int64_t dim() const {{ return static_cast<int64_t>(shp.size()); }}
  const std::vector<int64_t>& sizes() const {{ return shp; }}
  ScalarType scalar_type() const {{ return dt; }}
  bool defined() const {{ return def; }}
  int64_t numel() const {{
    int64_t n = 1;
    for (int64_t s : shp) n *= s;
    return n;
  }}
  const void* data_ptr() const {{ return this; }}
}};
}}

namespace py {{
struct Value {{
  at::Tensor t;
  bool none = false;
  bool is_none() const {{ return none; }}
  template <typename T> T cast() const {{ return t; }}
}};
struct dict {{
  std::unordered_map<std::string, Value> m;
  bool contains(const char* k) const {{ return m.find(k) != m.end(); }}
  Value operator[](const char* k) const {{ return m.at(k); }}
}};
struct Value_d;
struct list {{
  std::vector<dict> items;
  size_t size() const {{ return items.size(); }}
  Value_d operator[](size_t i) const;
}};
struct Value_d {{
  dict d;
  template <typename T> T cast() const {{ return d; }}
}};
inline Value_d list::operator[](size_t i) const {{ return Value_d{{items[i]}}; }}
}}

struct AfmEsmcLayerRaw {{
  const float* attn_ln_w;
  const float* attn_ln_b;
  const void* w_qkv;
  const float* q_ln_w;
  const float* k_ln_w;
  const void* w_o;
  const float* ffn_ln_w;
  const float* ffn_ln_b;
  const void* w_12;
  const void* w_3;
}};

template <typename T>
inline std::ostream& operator<<(std::ostream& os, const std::vector<T>& v) {{
  os << "[";
  for (size_t i = 0; i < v.size(); ++i) {{ if (i) os << ","; os << v[i]; }}
  return os << "]";
}}

#define TORCH_CHECK(cond, ...) do {{ \\
  if (!(cond)) {{ \\
    std::ostringstream _oss; \\
    auto _append = [&](auto&&... xs) {{ ((_oss << xs), ...); }}; \\
    _append(__VA_ARGS__); \\
    throw std::invalid_argument(_oss.str()); \\
  }} \\
}} while (0)

inline void check_cuda_dtype(const at::Tensor& t, at::ScalarType dt, const char* k, int64_t) {{
  TORCH_CHECK(t.scalar_type() == dt, "dtype mismatch for ", k);
}}

static constexpr uint64_t AFM_ESMC_FLAG_ACT_GELU = (1ULL << 4);
static constexpr uint64_t AFM_ESMC_FLAG_LN_BIAS = (1ULL << 5);

static void run_pack_validate(
    const py::list& layers_py, int64_t d_model, int64_t ff_hidden,
    bool attn_ln_has_bias, bool ffn_ln_has_bias, int64_t op_flags = 0) {{
  const int64_t dev_idx = 0;
  const int64_t layer_count = static_cast<int64_t>(layers_py.size());
  std::vector<AfmEsmcLayerRaw> raw_layers(static_cast<size_t>(layer_count));
  std::vector<at::Tensor> keepalive;
  keepalive.reserve(static_cast<size_t>(layer_count) * 10);
  {check_block}
  (void)raw_layers;
}}

static py::dict make_valid_layer(int64_t d, int64_t ff, bool ab, bool fb) {{
  py::dict ld;
  ld.m["attn_ln_w"] = py::Value{{at::Tensor{{{{d}}, at::kFloat, true}}, false}};
  if (ab) ld.m["attn_ln_b"] = py::Value{{at::Tensor{{{{d}}, at::kFloat, true}}, false}};
  ld.m["w_qkv"] = py::Value{{at::Tensor{{{{3 * d, d}}, at::kBFloat16, true}}, false}};
  ld.m["q_ln_w"] = py::Value{{at::Tensor{{{{d}}, at::kFloat, true}}, false}};
  ld.m["k_ln_w"] = py::Value{{at::Tensor{{{{d}}, at::kFloat, true}}, false}};
  ld.m["w_o"] = py::Value{{at::Tensor{{{{d, d}}, at::kBFloat16, true}}, false}};
  ld.m["ffn_ln_w"] = py::Value{{at::Tensor{{{{d}}, at::kFloat, true}}, false}};
  if (fb) ld.m["ffn_ln_b"] = py::Value{{at::Tensor{{{{d}}, at::kFloat, true}}, false}};
  ld.m["w_12"] = py::Value{{at::Tensor{{{{2 * ff, d}}, at::kBFloat16, true}}, false}};
  ld.m["w_3"] = py::Value{{at::Tensor{{{{d, ff}}, at::kBFloat16, true}}, false}};
  return ld;
}}

int main() {{
  const int64_t d = 128, ff = 256;
  auto expect_fail = [&](const char* key, std::vector<int64_t> bad_shp, at::ScalarType dt, bool ab, bool fb) {{
    py::dict ld = make_valid_layer(d, ff, ab, fb);
    ld.m[key] = py::Value{{at::Tensor{{bad_shp, dt, true}}, false}};
    py::list l{{{{ld}}}};
    try {{
      run_pack_validate(l, d, ff, ab, fb);
      std::cerr << "Expected rejection for " << key << " shape " << bad_shp << "\\n";
      return false;
    }} catch (const std::invalid_argument&) {{
      return true;
    }}
  }};

  // Valid layer passes (with and without biases).
  run_pack_validate(py::list{{{{make_valid_layer(d, ff, false, false)}}}}, d, ff, false, false);
  run_pack_validate(py::list{{{{make_valid_layer(d, ff, true, true)}}}}, d, ff, true, true);

  // Exact audit counterexamples & every raw tensor shape mismatch rejected.
  if (!expect_fail("w_qkv", {{d, d}}, at::kBFloat16, false, false)) return 1;
  if (!expect_fail("w_qkv", {{3 * d * d}}, at::kBFloat16, false, false)) return 2;
  if (!expect_fail("q_ln_w", {{64}}, at::kFloat, false, false)) return 3;
  if (!expect_fail("k_ln_w", {{64}}, at::kFloat, false, false)) return 4;
  if (!expect_fail("attn_ln_w", {{d, 1}}, at::kFloat, false, false)) return 5;
  if (!expect_fail("attn_ln_b", {{d - 1}}, at::kFloat, true, false)) return 6;
  if (!expect_fail("attn_ln_b", {{d - 1}}, at::kFloat, false, false)) return 7;
  if (!expect_fail("w_o", {{d, d - 1}}, at::kBFloat16, false, false)) return 8;
  if (!expect_fail("ffn_ln_w", {{d + 1}}, at::kFloat, false, false)) return 9;
  if (!expect_fail("ffn_ln_b", {{d + 1}}, at::kFloat, false, true)) return 10;
  if (!expect_fail("w_12", {{ff, d}}, at::kBFloat16, false, false)) return 11;
  if (!expect_fail("w_3", {{d, 2 * ff}}, at::kBFloat16, false, false)) return 12;
  return 0;
}}
"""
    )
    bin_path = tmp_path / "esmc_shape_harness"
    c_proc = subprocess.run(
        ["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2", str(harness), "-o", str(bin_path)],
        capture_output=True, text=True, check=False,
    )
    assert c_proc.returncode == 0, f"Shape harness compile failed:\n{c_proc.stderr}"
    r_proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
    assert r_proc.returncode == 0, f"Shape harness failed (rc={r_proc.returncode}):\n{r_proc.stderr}"


# ---------------------------------------------------------------------------
# P1-01: detect_cuda_arch_id(device) accepts optional device argument
# ---------------------------------------------------------------------------


def test_p1_01_detect_cuda_arch_device_arg(monkeypatch: pytest.MonkeyPatch):
    assert torch_build.detect_cuda_arch_id(torch.device("cpu")) is None
    assert torch_build.detect_cuda_arch_id("cpu") is None
    assert torch_build.detect_cuda_arch_tag(torch.device("cpu")) is None
    assert torch_build.detect_cuda_arch_id(-1) is None
    assert torch_build.detect_cuda_arch_id(True) is None

    seen_args: list[object] = []

    def fake_cap(device=None):
        seen_args.append(device)
        if device is None:
            return (9, 0)
        idx = device.index if isinstance(device, torch.device) else int(device)
        return (12, 0) if idx == 1 else (8, 9)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", fake_cap)

    assert torch_build.detect_cuda_arch_id() == 90
    assert torch_build.detect_cuda_arch_tag() == "sm90a"
    assert torch_build.detect_cuda_arch_id(1) == 120
    assert torch_build.detect_cuda_arch_id(torch.device("cuda:1")) == 120
    assert torch_build.detect_cuda_arch_id("cuda:1") == 120
    assert torch_build.detect_cuda_arch_tag(torch.device("cuda:0")) == "sm89"
    assert torch_build.detect_cuda_arch_id(torch.device("cpu")) is None
    assert seen_args == [None, None, 1, torch.device("cuda:1"), torch.device("cuda:1"), torch.device("cuda:0")]


# ---------------------------------------------------------------------------
# P1-05: Non-contiguous & zero-stride cotangents materialized before native dispatch
# ---------------------------------------------------------------------------


def test_p1_05_non_contiguous_cotangents_all_autograd_ops(monkeypatch: pytest.MonkeyPatch):
    seen_calls: list[tuple[str, list[tuple[str, bool, tuple[int, ...]]]]] = []

    class _FakeCudaExt:
        @staticmethod
        def afm_torch_pairformer_fwd(s, z, *args):
            return torch.empty_like(s), torch.empty_like(z), torch.zeros((64,), dtype=torch.uint8)

        @staticmethod
        def afm_torch_pair_only_fwd(z, *args):
            return torch.empty_like(z), torch.zeros((64,), dtype=torch.uint8)

        @staticmethod
        def afm_torch_pairformer_bwd(ds_out, dz_out, s, z, *args):
            seen_calls.append((
                "pairformer_bwd",
                [
                    ("ds_out", ds_out.is_contiguous(), tuple(ds_out.stride())),
                    ("dz_out", dz_out.is_contiguous(), tuple(dz_out.stride())),
                ],
            ))
            return torch.zeros_like(s), torch.zeros_like(z)

        @staticmethod
        def afm_torch_esmc_fwd(x, *args):
            return torch.empty_like(x), torch.empty((0,), dtype=x.dtype), torch.zeros((64,), dtype=torch.uint8)

        @staticmethod
        def afm_torch_esmc_bwd(dx_out, *args):
            seen_calls.append((
                "esmc_bwd",
                [("dx_out", dx_out.is_contiguous(), tuple(dx_out.stride()))],
            ))
            return torch.zeros_like(dx_out)

    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: _FakeCudaExt)
    monkeypatch.setattr(torch_ops, "_strip_redundant_masks_for_cuda", lambda sm, pm, flags, dev: (sm, pm))

    ws = torch.zeros((256,), dtype=torch.uint8)
    slab = torch.zeros((256,), dtype=torch.uint8)
    sm = torch.ones((1, 4), dtype=torch.uint8)
    pm = torch.ones((1, 4, 4), dtype=torch.uint8)

    # 1) pairformer_fwd with output.sum().backward() (zero-stride expanded cotangents).
    s = torch.randn(1, 4, 8, requires_grad=True)
    z = torch.randn(1, 4, 4, 8, requires_grad=True)
    so, zo, _ = torch.ops.ariax_formers.pairformer_fwd(
        s, z, sm, pm, slab, ws, int(ModelKind.AF3), int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB),
        1, 8, 2, 4, 2, 4, 16, 16, 1e-5, -1e9, True, True,
    )
    (so.sum() + zo.sum()).backward()
    assert seen_calls[-1][0] == "pairformer_bwd"
    assert all(is_c for _, is_c, _ in seen_calls[-1][1])

    # Transposed non-contiguous cotangents on pairformer_fwd.
    s2 = torch.randn(1, 4, 8, requires_grad=True)
    z2 = torch.randn(1, 4, 4, 8, requires_grad=True)
    so2, zo2, _ = torch.ops.ariax_formers.pairformer_fwd(
        s2, z2, sm, pm, slab, ws, int(ModelKind.AF3), int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB),
        1, 8, 2, 4, 2, 4, 16, 16, 1e-5, -1e9, True, True,
    )
    gs_nc = torch.randn(1, 8, 4).transpose(1, 2)
    gz_nc = torch.randn(1, 4, 8, 4).transpose(2, 3)
    assert not gs_nc.is_contiguous() and not gz_nc.is_contiguous()
    torch.autograd.backward([so2, zo2], [gs_nc, gz_nc])
    assert all(is_c for _, is_c, _ in seen_calls[-1][1])

    # 2) pair_only_fwd with output.sum().backward() (zero-stride expanded cotangent).
    zp = torch.randn(1, 4, 4, 8, requires_grad=True)
    zpo, _ = torch.ops.ariax_formers.pair_only_fwd(
        zp, pm, slab, ws, int(ModelKind.ESMFOLD2), int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU),
        1, 8, 0, 0, 16, 1e-5, True, True,
    )
    zpo.sum().backward()
    assert seen_calls[-1][0] == "pairformer_bwd"
    assert all(is_c for _, is_c, _ in seen_calls[-1][1])

    # 3) esmc_fwd with output.sum().backward() and transposed cotangent.
    x = torch.randn(2, 5, 64, requires_grad=True)
    sid = torch.zeros((2, 5), dtype=torch.int32)
    xo, _, _ = torch.ops.ariax_formers.esmc_fwd(
        x, sid, slab, ws, 1, 1, 128, int(EsmcFp8Mode.OFF), int(EsmcSeqIdKind.I32),
        False, True, 1.0, 10000.0, 1e-5, False, False, True,
    )
    xo.sum().backward()
    assert seen_calls[-1][0] == "esmc_bwd"
    assert all(is_c for _, is_c, _ in seen_calls[-1][1])

    x2 = torch.randn(2, 5, 64, requires_grad=True)
    xo2, _, _ = torch.ops.ariax_formers.esmc_fwd(
        x2, sid, slab, ws, 1, 1, 128, int(EsmcFp8Mode.OFF), int(EsmcSeqIdKind.I32),
        False, True, 1.0, 10000.0, 1e-5, False, False, True,
    )
    gx_nc = torch.randn(2, 64, 5).transpose(1, 2)
    assert not gx_nc.is_contiguous()
    xo2.backward(gx_nc)
    assert seen_calls[-1][0] == "esmc_bwd"
    assert all(is_c for _, is_c, _ in seen_calls[-1][1])

    # 4) Direct custom op calls with zero-stride expanded cotangents.
    z_exp = torch.ones((1,)).expand(1, 4, 4, 8)
    s_exp = torch.ones((1,)).expand(1, 4, 8)
    x_exp = torch.ones((1,)).expand(2, 5, 64)
    assert not z_exp.is_contiguous() and not s_exp.is_contiguous() and not x_exp.is_contiguous()
    torch.ops.ariax_formers.pairformer_bwd(
        s_exp, z_exp, s.detach(), z.detach(), sm, pm, slab, ws, torch.zeros((64,), dtype=torch.uint8),
        int(ModelKind.AF3), int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB),
        1, 8, 2, 4, 2, 4, 16, 16, 1e-5, -1e9, True,
    )
    assert all(is_c for _, is_c, _ in seen_calls[-1][1])
    torch.ops.ariax_formers.esmc_bwd(
        x_exp, x.detach(), sid, slab, ws, torch.zeros((64,), dtype=torch.uint8),
        1, 1, 128, int(EsmcFp8Mode.OFF), int(EsmcSeqIdKind.I32), 1.0, 10000.0, 1e-5, False, False, True,
    )
    assert all(is_c for _, is_c, _ in seen_calls[-1][1])


# ---------------------------------------------------------------------------
# P1-06 & P1-07: Execute real TriAttn/Single-APB/Diffusion kernels in CPU warp sim
# ---------------------------------------------------------------------------


def test_p1_06_p1_07_masked_triattn_apb_and_diffusion_kernels(tmp_path: Path):
    bwd_src = (COMMON_KERNELS_DIR / "pairformer_bwd_tu.cu").read_text(encoding="utf-8")
    diff_src = (COMMON_KERNELS_DIR / "diffusion_200step_tu.cu").read_text(encoding="utf-8")

    # Verify diffusion tensor-core softmax ignores pair_mask_2d (P1-07).
    df_sm = _extract_func_body(diff_src, "void df_warp_softmax_16x32(")
    assert "const uint32_t vm0 = k_valid_bits;" in df_sm
    assert "const uint32_t vm1 = k_valid_bits;" in df_sm
    assert "pair_mask_2d[" not in df_sm

    # Extract actual kernel functions from pairformer_bwd_tu.cu and diffusion_200step_tu.cu.
    funcs = [
        _extract_func_body(bwd_src, "__global__ void __launch_bounds__(128) triattn_o_lse_kernel("),
        _extract_func_body(bwd_src, "__device__ __forceinline__ bool is_valid_lse("),
        _extract_func_body(bwd_src, "__global__ void __launch_bounds__(256) convert_lse_to_log2_kernel("),
        _extract_func_body(bwd_src, "__global__ void __launch_bounds__(128) triattn_bwd_dq_det_kernel("),
        _extract_func_body(bwd_src, "__global__ void __launch_bounds__(128) triattn_bwd_dkv_det_kernel("),
        _extract_func_body(bwd_src, "__global__ void __launch_bounds__(128) triattn_bwd_db_det_kernel("),
        _extract_func_body(bwd_src, "__global__ void __launch_bounds__(128) single_apb_o_lse_kernel("),
        _extract_func_body(bwd_src, "__global__ void __launch_bounds__(128) single_apb_bwd_dq_det_kernel("),
        _extract_func_body(bwd_src, "__global__ void __launch_bounds__(128) single_apb_bwd_dkv_det_kernel("),
        _extract_func_body(bwd_src, "__global__ void __launch_bounds__(128) single_apb_bwd_db_det_kernel("),
        _extract_func_body(diff_src, "__global__ void __launch_bounds__(128) diff_multisample_apb_attn_scalar_kernel("),
    ]
    body_code = "\n\n".join(funcs)
    # Use a warp-cooperative fiber-free wrapper: each kernel only calls warp_sum across lanes 0..31.
    # For D <= 32, lanes execute independently except warp_sum(x) which sums across lanes via C++ array!
    # We replace `for (uint32_t lane...)` by running with C++20 coroutine-free transformation:
    # Actually simplest exact simulation: use pthread/condvar? Even cleaner: POSIX ucontext is deprecated
    # on macOS; instead launch 32 std::threads with a reusable barrier (100% standard C++20, ~15 lines)!
    harness = tmp_path / "warp_sim_harness.cpp"
    harness.write_text(
        f"""
#include <barrier>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(x)

using std::isfinite;

struct bf {{
  float v = 0.0f;
}};
inline float __bfloat162float(bf x) {{ return x.v; }}
inline bf __float2bfloat16_rn(float x) {{ return bf{{x}}; }}
inline float df_bf16_to_f32(bf x) {{ return x.v; }}
inline bf df_f32_to_bf16(float x) {{ return bf{{x}}; }}
inline float df_sigmoid_f32(float x) {{ return 1.0f / (1.0f + std::exp(-x)); }}
static constexpr float kLog2E = 1.4426950408889634f;

struct Dim3 {{ uint32_t x = 0, y = 0, z = 0; }};
static thread_local Dim3 threadIdx{{}}, blockIdx{{}}, gridDim{{1, 1, 1}};
static float g_shfl[32];
static std::barrier<>* g_bar = nullptr;

inline float warp_sum(float x) {{
  g_shfl[threadIdx.x & 31u] = x;
  g_bar->arrive_and_wait();
  float s = 0.0f;
  for (int i = 0; i < 32; ++i) s += g_shfl[i];
  g_bar->arrive_and_wait();
  return s;
}}
inline float df_warp_sum(float x) {{ return warp_sum(x); }}

template <typename Fn>
static void run_warps(uint32_t n_warps, Fn&& fn) {{
  std::barrier<> bar(32);
  g_bar = &bar;
  const uint32_t n_blocks = (n_warps + 3u) / 4u;
  for (uint32_t bx = 0; bx < n_blocks; ++bx) {{
    for (uint32_t wid = 0; wid < 4u; ++wid) {{
      std::vector<std::thread> ths;
      ths.reserve(32);
      for (uint32_t lane = 0; lane < 32u; ++lane) {{
        ths.emplace_back([&, bx, wid, lane]() {{
          blockIdx.x = bx;
          threadIdx.x = wid * 32u + lane;
          fn();
        }});
      }}
      for (auto& t : ths) t.join();
    }}
  }}
  g_bar = nullptr;
}}

{body_code}

int main() {{
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const uint32_t L = 2, H = 1, D = 2, HD = H * D;

  // --- 1) TriAttn fully masked row + NaN invalid key isolation ---
  {{
    std::vector<bf> qkvg(L * L * 4 * HD, bf{{0.0f}});
    std::vector<bf> bias(L * L * H, bf{{0.0f}});
    // Fill invalid positions with NaN to ensure they are skipped BEFORE evaluation.
    for (uint32_t ij = 0; ij < L * L; ++ij) {{
      for (uint32_t d = 0; d < 4 * HD; ++d) qkvg[ij * 4 * HD + d] = bf{{qnan}};
      bias[ij] = bf{{qnan}};
    }}
    std::vector<uint8_t> seq_mask = {{0, 0}};
    std::vector<float> o_f32(L * L * HD, 99.0f);
    std::vector<float> lse(L * L * H, 99.0f);
    std::vector<float> do_f32(L * L * HD, 1.0f);
    std::vector<float> delta(L * L * H, 0.5f);
    std::vector<bf> dqkvg(L * L * 4 * HD, bf{{99.0f}});
    std::vector<bf> db(L * L * H, bf{{99.0f}});

    run_warps(L * L * H, [&]() {{
      triattn_o_lse_kernel(qkvg.data(), bias.data(), seq_mask.data(), nullptr,
                           o_f32.data(), lse.data(), L, H, D, 0, 0, 1.0f / std::sqrt(2.0f), -1e9f);
    }});
    for (float v : o_f32) assert(v == 0.0f);
    for (float v : lse) assert(v == -FLT_MAX);

    run_warps(L * L * H, [&]() {{
      triattn_bwd_dq_det_kernel(qkvg.data(), bias.data(), do_f32.data(), lse.data(), delta.data(),
                                seq_mask.data(), nullptr, dqkvg.data(), L, H, D, 0, 0, 1.0f / std::sqrt(2.0f), -1e9f);
    }});
    run_warps(L * L * H, [&]() {{
      triattn_bwd_dkv_det_kernel(qkvg.data(), bias.data(), do_f32.data(), lse.data(), delta.data(),
                                 seq_mask.data(), nullptr, dqkvg.data(), L, H, D, 0, 0, 1.0f / std::sqrt(2.0f), -1e9f);
    }});
    run_warps(L * L * H, [&]() {{
      triattn_bwd_db_det_kernel(qkvg.data(), bias.data(), do_f32.data(), lse.data(), delta.data(),
                                seq_mask.data(), nullptr, db.data(), L, H, D, 0, 0, 1.0f / std::sqrt(2.0f), -1e9f);
    }});
    for (uint32_t ij = 0; ij < L * L; ++ij) {{
      for (uint32_t d = 0; d < 3 * HD; ++d) assert(dqkvg[ij * 4 * HD + d].v == 0.0f);
      assert(db[ij].v == 0.0f);
    }}

    // convert_lse_to_log2_kernel preserves -FLT_MAX sentinel and rejects legacy 1e38f.
    std::vector<float> lse_in = {{-FLT_MAX, 1e38f, 2.0f}};
    std::vector<float> lse_out(3, 0.0f);
    gridDim.x = 1; blockIdx.x = 0;
    for (uint32_t t = 0; t < 3; ++t) {{
      threadIdx.x = t;
      convert_lse_to_log2_kernel(lse_in.data(), lse_out.data(), 3, 0);
    }}
    assert(lse_out[0] == -FLT_MAX);
    assert(lse_out[1] == -FLT_MAX);
    assert(std::fabs(lse_out[2] - 2.0f * kLog2E) < 1e-5f);
  }}

  // --- 2) Single APB fully masked + nonseparable pair_mask_2d ignored (P1-06 + P1-07) ---
  {{
    const uint32_t B = 2;
    std::vector<bf> qkvg(B * L * 4 * HD, bf{{0.0f}});
    std::vector<bf> bias(H * L * L, bf{{0.0f}});
    for (uint32_t t = 0; t < B * L; ++t) {{
      for (uint32_t d = 0; d < HD; ++d) {{
        qkvg[t * 4 * HD + 0 * HD + d] = bf{{0.3f * static_cast<float>(t + d + 1)}};
        qkvg[t * 4 * HD + 1 * HD + d] = bf{{0.2f * static_cast<float>(t + d + 1)}};
        qkvg[t * 4 * HD + 2 * HD + d] = bf{{0.4f * static_cast<float>(t + d + 1)}};
      }}
    }}
    bias[0] = bf{{0.1f}}; bias[1] = bf{{-0.2f}}; bias[2] = bf{{0.3f}}; bias[3] = bf{{0.05f}};

    std::vector<uint8_t> seq_all = {{1, 1}};
    std::vector<uint8_t> pm_zero = {{0, 0, 0, 0}};
    std::vector<float> o_null(B * L * HD, 0.0f), o_pm(B * L * HD, 0.0f);
    std::vector<float> lse_null(B * H * L, 0.0f), lse_pm(B * H * L, 0.0f);
    std::vector<float> do_f32(B * L * HD, 1.0f), delta(B * L * H, 0.25f);
    std::vector<bf> dq_null(B * L * 4 * HD, bf{{0.0f}}), dq_pm(B * L * 4 * HD, bf{{0.0f}});
    std::vector<bf> db_null(H * L * L, bf{{0.0f}}), db_pm(H * L * L, bf{{0.0f}});

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    run_warps(B * H * L, [&]() {{
      single_apb_o_lse_kernel(qkvg.data(), bias.data(), seq_all.data(), nullptr, o_null.data(), lse_null.data(), B, L, H, D, scale, -1e9f);
    }});
    run_warps(B * H * L, [&]() {{
      single_apb_o_lse_kernel(qkvg.data(), bias.data(), seq_all.data(), pm_zero.data(), o_pm.data(), lse_pm.data(), B, L, H, D, scale, -1e9f);
    }});
    assert(o_null == o_pm && lse_null == lse_pm);

    run_warps(B * H * L, [&]() {{
      single_apb_bwd_dq_det_kernel(qkvg.data(), bias.data(), do_f32.data(), lse_null.data(), delta.data(), seq_all.data(), nullptr, dq_null.data(), B, L, H, D, scale, -1e9f);
    }});
    run_warps(B * H * L, [&]() {{
      single_apb_bwd_dq_det_kernel(qkvg.data(), bias.data(), do_f32.data(), lse_pm.data(), delta.data(), seq_all.data(), pm_zero.data(), dq_pm.data(), B, L, H, D, scale, -1e9f);
    }});
    run_warps(B * H * L, [&]() {{
      single_apb_bwd_dkv_det_kernel(qkvg.data(), bias.data(), do_f32.data(), lse_null.data(), delta.data(), seq_all.data(), nullptr, dq_null.data(), B, L, H, D, scale, -1e9f);
    }});
    run_warps(B * H * L, [&]() {{
      single_apb_bwd_dkv_det_kernel(qkvg.data(), bias.data(), do_f32.data(), lse_pm.data(), delta.data(), seq_all.data(), pm_zero.data(), dq_pm.data(), B, L, H, D, scale, -1e9f);
    }});
    run_warps(H * L * L, [&]() {{
      single_apb_bwd_db_det_kernel(qkvg.data(), bias.data(), do_f32.data(), lse_null.data(), delta.data(), seq_all.data(), nullptr, db_null.data(), B, L, H, D, scale, -1e9f);
    }});
    run_warps(H * L * L, [&]() {{
      single_apb_bwd_db_det_kernel(qkvg.data(), bias.data(), do_f32.data(), lse_pm.data(), delta.data(), seq_all.data(), pm_zero.data(), db_pm.data(), B, L, H, D, scale, -1e9f);
    }});
    for (size_t i = 0; i < dq_null.size(); ++i) assert(dq_null[i].v == dq_pm[i].v);
    for (size_t i = 0; i < db_null.size(); ++i) assert(db_null[i].v == db_pm[i].v);

    // Wave 11 P0 fix: Diffusion multi-sample scalar kernel now honors pair_mask_2d (all-zero masks to 0.0f).
    std::vector<bf> do_n(B * L * HD, bf{{0.0f}}), do_p(B * L * HD, bf{{0.0f}});
    run_warps(B * H * L, [&]() {{
      diff_multisample_apb_attn_scalar_kernel(
          qkvg.data(), qkvg.data() + HD, qkvg.data() + 2 * HD, nullptr, bias.data(),
          seq_all.data(), nullptr, do_n.data(), nullptr, B, L, H, D, 4 * HD, scale);
    }});
    run_warps(B * H * L, [&]() {{
      diff_multisample_apb_attn_scalar_kernel(
          qkvg.data(), qkvg.data() + HD, qkvg.data() + 2 * HD, nullptr, bias.data(),
          seq_all.data(), pm_zero.data(), do_p.data(), nullptr, B, L, H, D, 4 * HD, scale);
    }});
    for (size_t i = 0; i < do_p.size(); ++i) assert(do_p[i].v == 0.0f);

    // Fully masked Single APB row emits exact 0 output, -FLT_MAX LSE, and 0 grads (P1-06).
    std::vector<uint8_t> seq_none = {{0, 0}};
    for (auto& x : qkvg) x = bf{{qnan}};
    for (auto& x : bias) x = bf{{qnan}};
    std::fill(o_null.begin(), o_null.end(), 7.0f);
    std::fill(lse_null.begin(), lse_null.end(), 7.0f);
    std::fill(dq_null.begin(), dq_null.end(), bf{{7.0f}});
    std::fill(db_null.begin(), db_null.end(), bf{{7.0f}});
    run_warps(B * H * L, [&]() {{
      single_apb_o_lse_kernel(qkvg.data(), bias.data(), seq_none.data(), nullptr, o_null.data(), lse_null.data(), B, L, H, D, scale, -1e9f);
    }});
    for (float v : o_null) assert(v == 0.0f);
    for (float v : lse_null) assert(v == -FLT_MAX);
    run_warps(B * H * L, [&]() {{
      single_apb_bwd_dq_det_kernel(qkvg.data(), bias.data(), do_f32.data(), lse_null.data(), delta.data(), seq_none.data(), nullptr, dq_null.data(), B, L, H, D, scale, -1e9f);
    }});
    run_warps(B * H * L, [&]() {{
      single_apb_bwd_dkv_det_kernel(qkvg.data(), bias.data(), do_f32.data(), lse_null.data(), delta.data(), seq_none.data(), nullptr, dq_null.data(), B, L, H, D, scale, -1e9f);
    }});
    run_warps(H * L * L, [&]() {{
      single_apb_bwd_db_det_kernel(qkvg.data(), bias.data(), do_f32.data(), lse_null.data(), delta.data(), seq_none.data(), nullptr, db_null.data(), B, L, H, D, scale, -1e9f);
    }});
    for (uint32_t t = 0; t < B * L; ++t) {{
      for (uint32_t d = 0; d < 3 * HD; ++d) assert(dq_null[t * 4 * HD + d].v == 0.0f);
    }}
    for (auto& x : db_null) assert(x.v == 0.0f);
  }}
  return 0;
}}
"""
    )
    bin_path = tmp_path / "warp_sim_harness"
    c_proc = subprocess.run(
        ["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2", "-pthread", str(harness), "-o", str(bin_path)],
        capture_output=True, text=True, check=False,
    )
    assert c_proc.returncode == 0, f"Warp sim compile failed:\n{c_proc.stderr}"
    r_proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
    assert r_proc.returncode == 0, f"Warp sim failed (rc={r_proc.returncode}):\n{r_proc.stderr}"


# ---------------------------------------------------------------------------
# P1-07, P1-08, P1-10: pairformer_engine.cpp C++20 runtime harness
# ---------------------------------------------------------------------------


def test_p1_07_p1_08_p1_10_pairformer_engine_contracts(tmp_path: Path):
    stub_dir = tmp_path / "cuda_stubs"
    stub_dir.mkdir()
    _write_cuda_stubs(stub_dir)

    harness = tmp_path / "pf_audit_harness.cpp"
    harness.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "afm_pairformer_v2_api.h"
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
#include "abi/tc2_arch_ops.h"
#include "core/tc2_weight_layout.hpp"

extern "C" {
cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t cudaSetDevice(int) { return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* v, int, int) { *v = 12; return cudaSuccess; }
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = cudaStreamCaptureStatusNone; return cudaSuccess; }
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemset2DAsync(void*, size_t, int, size_t, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMalloc(void**, size_t) { return cudaSuccess; }
cudaError_t cudaFree(void*) { return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int) { return cudaSuccess; }
cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int) { return cudaSuccess; }
cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) { return cudaSuccess; }
cudaError_t cudaGetLastError(void) { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "ok"; }
cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = reinterpret_cast<cublasHandle_t>(0x1234); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetStream(cublasHandle_t, void*) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasGemmEx(cublasHandle_t, int, int, int, int, int, const void*,
                            const void*, int, int, const void*, int, int, const void*,
                            void*, int, int, int, int) { return CUBLAS_STATUS_SUCCESS; }
}

static int g_seam25_calls = 0;
static int g_apb_fwd_pm_nonnull = 0;
static int g_apb_bwd_pm_nonnull = 0;
static int g_ms_apb_pm_nonnull = 0;
static int g_apb_precomp_flag = -1;

static Tc2Status dummy_tm(const Tc2TriMulFwdArgs*) noexcept { return TC2_OK; }
static Tc2Status dummy_ta(const Tc2TriAttnFwdArgs*) noexcept { return TC2_OK; }
extern "C" Tc2Status tc2_trunk_get_arch_ops(uint32_t, const Tc2ArchOps** out) {
  static Tc2ArchOps ops{};
  ops.trimul_fwd = &dummy_tm;
  ops.triattn_fwd = &dummy_ta;
  *out = &ops;
  return TC2_OK;
}

namespace tc2::trunk {
int32_t launch_mxfp8_fused_opm(int32_t, const MxFp8FusedOpmParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
}
namespace ariax_formers::pf {
int32_t pf_write_slab_header_async(void*, const void*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_pack_launch(uint32_t, uint32_t, uint8_t, uint8_t, const AfmPfTriMulRaw&, uint8_t*, const PfTriMulOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_pack_launch(uint32_t, uint32_t, uint32_t, uint8_t, const AfmPfTriAttnRaw&, uint8_t*, const PfTriAttnOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_pack_v1_pair_c128_launch(uint32_t, uint8_t, const AfmPfTriMulRaw&, const AfmPfTriMulRaw&, const AfmPfTriAttnRaw&, const AfmPfTriAttnRaw&, uint8_t*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_norm_rows_launch(const void*, void*, float*, uint64_t, uint32_t, uint8_t, uint8_t, uint8_t, const float*, const float*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_adaln_launch(const void*, const void*, void*, void*, const float*, const void*, const float*, const void*, uint64_t, uint32_t, float, void*, void*, cublasHandle_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_gated_residual_launch(const void*, const void*, const float*, const void*, const float*, void*, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_launch(const PfTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_fwd_launch(const PfTriAttnParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trans_fwd_launch(const PfTransParams&, const void*, const void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trans_bwd_launch(const PfTransParams&, const void*, const float*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_single_apb_fwd_launch(const PfSingleApbParams& p, const void*, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t* pm, float*, void*, void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  g_apb_precomp_flag = static_cast<int>(p.use_precomputed_bias);
  if (pm != nullptr) ++g_apb_fwd_pm_nonnull;
  return AFM_PF_OK;
}
int32_t pf_opm_fwd_launch(const PfOpmParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_msa_pwa_fwd_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_msa_pwa_fused_v2_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_multisample_apb_attn_launch(const PfDiffAttnParams&, const void*, const void*, const void*, const void*, const void*, const uint8_t*, const uint8_t* pm, void*, float*, cudaStream_t) noexcept {
  if (pm != nullptr) ++g_ms_apb_pm_nonnull;
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_save_tcll_launch(const PfTriMulParams&, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_ctr_only_launch(const PfTriMulParams& p, const void*, void*, uint32_t* out_np, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { if (out_np) *out_np = p.L; return AFM_PF_OK; }
int32_t pf_trimul_fwd_from_ab_launch(const PfTriMulParams&, const void*, const void*, const void*, uint32_t, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_with_saved_tcll_launch(const PfTriMulParams&, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_precompute_all_biases_e4m3_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, uint8_t*, float*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_multisample_apb_attn_v2_launch(const PfDiffAttnV2Params&, const void*, const void*, const void*, const void*, const float*, const void*, const float*, const uint8_t*, const uint8_t* pm, void*, float*, cudaStream_t) noexcept {
  if (pm != nullptr) ++g_ms_apb_pm_nonnull;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_window_launch(const PfDiffCondWindowParams&, const void*, const float*, const float*, const void*, const void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_fused_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, const void*, const void*, const void*, const float*, void*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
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
int32_t pf_diff_adaln_cond_direct_asym_launch(uint64_t, uint32_t, uint32_t, float, uint8_t, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_2site_asym_launch(uint64_t, uint32_t, uint32_t, float, float, uint8_t, const void*, const float*, const void*, const void*, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_norm_modulate_v3_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, uint8_t, float, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_double_gate_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, const float*, const float*, uint8_t, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_transpose_llh_to_hll_launch(const void*, void*, uint64_t, uint64_t, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_bf16_bias_to_e4m3_launch(const void*, uint8_t*, float*, uint32_t, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_outproj_gated_res_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_outproj_gated_res_v2_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_cublas_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_swiglu_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_qk_norm_packed_qkvg_launch(const PfBoltzGenQkNormParams&, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_launch(const PfTriMulParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trans_swiglu_bwd_launch(const PfTransParams&, const void*, const void*, const float*, const void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_bwd_zero_atomic_launch(const PfTriAttnParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_single_apb_bwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, const void*, void*, void*, void*, void*, const uint8_t*, const uint8_t* pm, const void*, const void*, const float*, uint8_t, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  if (pm != nullptr) ++g_apb_bwd_pm_nonnull;
  return AFM_PF_OK;
}
namespace megafuse {
int32_t launch_seam1_tm_out_k3_to_tm_in_k1(int32_t, const Seam1LaunchParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_pair_trans_wide_sm120a(int32_t, const PairTransWideParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_seam25_swiglu_dual_emit(int32_t, const Seam25LaunchParams&, int32_t, void*) noexcept {
  ++g_seam25_calls;
  return AFM_PF_OK;
}
}
namespace mxfp8 {
int32_t launch_pack_bf16_to_mxfp8_hbm(int32_t, const void*, uint8_t*, uint8_t*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_diff_ffw_swiglu(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_diff_ffw_swiglu_ws(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, uint64_t, void*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_trimul_k1_producer(int32_t, int32_t, int32_t, const MxFp8TriMulK1Params&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_trimul_contraction(int32_t, int32_t, const MxFp8TriMulCtrParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_pair_swiglu(int32_t, int32_t, const MxFp8PairSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
}
}

static void* fp(uintptr_t slot) { return reinterpret_cast<void*>(0x1000000000ULL + slot * 0x10000000ULL); }

static AfmPfConfig mk_cfg(uint32_t arch, uint32_t model) {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(c);
  c.arch_id = arch; c.model_kind = model;
  c.num_blocks = 1; c.L = 32; c.B_samples = 1;
  c.C_z = 128; c.C_z_mid = 128; c.H_tri = 4; c.D_tri = 32;
  c.trans_factor = 4; c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1, 1, 0, 0.0f};
  c.norm_single = {AFM_PF_NORM_LN, 1, 1, 0, 0.0f};
  c.norm_msa = {AFM_PF_NORM_LN, 1, 1, 0, 0.0f};
  return c;
}

int main() {
  // P1-08: Seam 2.5 disabled whenever save_for_bwd != 0 and any effective mask is present.
  {
    AfmPfConfig c = mk_cfg(120, AFM_PF_MODEL_AF3);
    c.C_s = 384; c.H_s = 16; c.D_s = 24;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);

    // 1) Inference (save_for_bwd=0) with seq_mask -> Seam 2.5 allowed.
    g_seam25_calls = 0; g_apb_fwd_pm_nonnull = 0;
    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c;
    fa.s_in = fp(1); fa.s_out = fp(2); fa.z_in = fp(3); fa.z_out = fp(4);
    fa.seq_mask_u8 = static_cast<const uint8_t*>(fp(9));
    fa.pair_mask_2d_u8 = static_cast<const uint8_t*>(fp(10));
    fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
    fa.scratch = fp(0x100); fa.scratch_bytes = sz.fwd_scratch_bytes;
    fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_seam25_calls == 1);
    assert(g_apb_fwd_pm_nonnull == 0);  // P1-07!

    // 2) save_for_bwd=1 with seq_mask -> Seam 2.5 MUST be disabled!
    g_seam25_calls = 0; g_apb_precomp_flag = -1;
    fa.save_for_bwd = 1; fa.tape_out = fp(0x500); fa.tape_bytes = sz.bwd_tape_bytes;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_seam25_calls == 0);
    assert(g_apb_precomp_flag == 0);
    assert(g_apb_fwd_pm_nonnull == 0);

    // 3) save_for_bwd=1 with pair_mask only -> Seam 2.5 MUST be disabled!
    g_seam25_calls = 0;
    fa.seq_mask_u8 = nullptr;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_seam25_calls == 0);

    // 4) save_for_bwd=1 with MASK_ALL_VALID -> Seam 2.5 stays enabled!
    g_seam25_calls = 0;
    fa.cfg.op_flags |= AFM_PF_OP_MASK_ALL_VALID;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_seam25_calls == 1);

    // P1-07: backward Single APB also receives nullptr pair_mask_2d.
    g_apb_fwd_pm_nonnull = 0; g_apb_bwd_pm_nonnull = 0;
    AfmPfPairformerBwdArgs ba{};
    ba.struct_bytes = sizeof(ba); ba.cfg = c;
    ba.ds_out = fp(5); ba.dz_out = fp(6); ba.ds_in = fp(7); ba.dz_in = fp(8);
    ba.seq_mask_u8 = static_cast<const uint8_t*>(fp(9));
    ba.pair_mask_2d_u8 = static_cast<const uint8_t*>(fp(10));
    ba.slab = fp(0x10); ba.slab_bytes = sz.slab_bytes;
    ba.tape_in = fp(0x500); ba.tape_bytes = sz.bwd_tape_bytes;
    ba.scratch = fp(0x100); ba.scratch_bytes = sz.bwd_scratch_bytes;
    ba.cublas_ws = fp(0x400); ba.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_bwd(&ba, nullptr) == AFM_PF_OK);
    assert(g_apb_fwd_pm_nonnull == 0 && g_apb_bwd_pm_nonnull == 0);
  }

  // P1-07: Diffusion multi-sample APB receives nullptr pair_mask_2d.
  {
    AfmPfConfig c = mk_cfg(120, AFM_PF_MODEL_DIFFUSION);
    c.L = 32; c.B_samples = 4; c.C_z = 0; c.C_z_mid = 0; c.H_tri = 0; c.D_tri = 0;
    c.C_s = 768; c.H_s = 16; c.D_s = 48; c.trans_factor = 2;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN | AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    g_ms_apb_pm_nonnull = 0;
    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da); da.cfg = c;
    da.a_in = fp(1); da.s_cond = fp(2); da.pair_bias_in = fp(3); da.a_out = fp(4);
    da.seq_mask_u8 = static_cast<const uint8_t*>(fp(9));
    da.slab = fp(0x10); da.slab_bytes = sz.slab_bytes;
    da.scratch = fp(0x100); da.scratch_bytes = sz.fwd_scratch_bytes;
    da.cublas_ws = fp(0x400); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_ms_apb_pm_nonnull == 0);
  }

  // P1-10: FAST_MXFP8 and FAST_FP8_F16 advertise bwd_tape_bytes == 0 and reject save_for_bwd/bwd.
  for (uint64_t qflag : {AFM_PF_OP_FAST_MXFP8, AFM_PF_OP_FAST_FP8_F16}) {
    AfmPfConfig c = mk_cfg(120, AFM_PF_MODEL_ESMFOLD2);
    c.C_z = 256; c.C_z_mid = 256; c.H_tri = 0; c.D_tri = 0;
    c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU | qflag;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    assert(sz.bwd_tape_bytes == 0ULL);
    assert(sz.bwd_scratch_bytes == 0ULL);

    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c; fa.z_in = fp(1); fa.z_out = fp(2);
    fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
    fa.scratch = fp(0x100); fa.scratch_bytes = sz.fwd_scratch_bytes;
    fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    fa.save_for_bwd = 0;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    fa.save_for_bwd = 1; fa.tape_out = fp(0x500); fa.tape_bytes = 256;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_ERR_INVALID_ARG);

    AfmPfPairformerBwdArgs ba{};
    ba.struct_bytes = sizeof(ba); ba.cfg = c;
    ba.dz_out = fp(6); ba.dz_in = fp(8);
    ba.slab = fp(0x10); ba.slab_bytes = sz.slab_bytes;
    ba.tape_in = fp(0x500); ba.tape_bytes = 0;
    ba.scratch = fp(0x100); ba.scratch_bytes = 0;
    ba.cublas_ws = fp(0x400); ba.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_bwd(&ba, nullptr) == AFM_PF_ERR_INVALID_ARG);
  }
  return 0;
}
"""
    )
    bin_path = tmp_path / "pf_audit_harness"
    cmd = [
        "c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2",
        "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
        "-I" + str(ABI_DIR), "-I" + str(CORE_DIR), "-I" + str(stub_dir),
        str(CORE_DIR / "core" / "afm_pairformer_api.cpp"),
        str(ENGINE_DIR / "pairformer_engine.cpp"),
        str(harness),
        "-o", str(bin_path),
    ]
    c_proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert c_proc.returncode == 0, f"PF audit harness compile failed:\n{c_proc.stderr}"
    r_proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
    assert r_proc.returncode == 0, f"PF audit harness failed (rc={r_proc.returncode}):\n{r_proc.stderr}"


# ---------------------------------------------------------------------------
# P1-11: Populated ExtraMsaStack 4-block ping-pong zero-alias check
# ---------------------------------------------------------------------------


def test_p1_11_extra_msa_populated_multi_block_no_alias(tmp_path: Path):
    aux_src = (ENGINE_DIR / "aux_evo_engine.cpp").read_text(encoding="utf-8")
    fn_code = _extract_func_body(aux_src, "int32_t aux_extra_msa_populated_fwd(")

    harness = tmp_path / "extra_msa_harness.cpp"
    harness.write_text(
        f"""
#include <cassert>
#include <cstdint>
#include <vector>

using cudaStream_t = void*;
constexpr int32_t AFM_PF_OK = 0;
constexpr int32_t AFM_PF_ERR_INVALID_ARG = -1;
constexpr int32_t AFM_PF_ERR_OOM = -2;
constexpr uint32_t kExtraCm = 64u;
constexpr uint32_t kExtraCz = 128u;
constexpr uint32_t kExtraMaxE = 5120u;
constexpr uint64_t kExtraScratchBudgetBytes = 64ULL * 1024ULL * 1024ULL;

struct ExtraRowAttn {{ uint32_t L = 0, E = 0; }};
struct ExtraMsaBlockParams {{ ExtraRowAttn row_attn; }};
struct ExtraMsaScratchLayout {{ uint64_t peak_bytes = 1024; }};

static bool extra_ranges_overlap(const void* a, uint64_t ab, const void* b, uint64_t bb) {{
  if (!a || !b || ab == 0 || bb == 0) return false;
  auto sa = reinterpret_cast<uintptr_t>(a);
  auto sb = reinterpret_cast<uintptr_t>(b);
  return !(sa + ab <= sb || sb + bb <= sa);
}}
static int32_t extra_msa_populated_scratch_bytes(uint32_t, uint32_t, ExtraMsaScratchLayout* lay) {{
  lay->peak_bytes = 1024;
  return AFM_PF_OK;
}}

struct CallRec {{ const void* cur_m; void* ping_m; void* nxt_m; const void* cur_z; void* z_out; }};
static std::vector<CallRec> g_calls;

static int32_t extra_msa_populated_block_fwd_launch(
    const ExtraMsaBlockParams& bp, const void* m_in, const void* z_in,
    void* m_tmp, void* m_out, void* z_out,
    const uint8_t*, const uint8_t*, const float*,
    void*, uint64_t, cudaStream_t) noexcept {{
  const uint64_t m_bytes = static_cast<uint64_t>(bp.row_attn.E) * bp.row_attn.L * kExtraCm * 2ULL;
  if (extra_ranges_overlap(m_tmp, m_bytes, m_in, m_bytes) ||
      extra_ranges_overlap(m_tmp, m_bytes, m_out, m_bytes)) {{
    return AFM_PF_ERR_INVALID_ARG;
  }}
  g_calls.push_back({{m_in, m_tmp, m_out, z_in, z_out}});
  return AFM_PF_OK;
}}

{fn_code}

int main() {{
  const uint32_t E = 8, L = 16;
  const uint64_t m_bytes = static_cast<uint64_t>(E) * L * kExtraCm * 2ULL;
  const uint64_t z_bytes = static_cast<uint64_t>(L) * L * kExtraCz * 2ULL;
  std::vector<uint8_t> m_in(m_bytes), m_tmp(m_bytes), m_out(m_bytes);
  std::vector<uint8_t> z_in(z_bytes), z_out(z_bytes), scratch(4096);

  for (uint32_t nb : {{1u, 2u, 3u, 4u, 6u}}) {{
    std::vector<ExtraMsaBlockParams> blocks(nb);
    for (auto& b : blocks) {{ b.row_attn.L = L; b.row_attn.E = E; }}
    g_calls.clear();
    const int32_t rc = aux_extra_msa_populated_fwd(
        blocks.data(), nb, E, kExtraCm, kExtraCz,
        m_in.data(), z_in.data(), m_tmp.data(), m_out.data(), z_out.data(),
        nullptr, nullptr, nullptr, scratch.data(), scratch.size(), nullptr);
    assert(rc == AFM_PF_OK);
    assert(g_calls.size() == nb);
    for (uint32_t i = 0; i < nb; ++i) {{
      assert(g_calls[i].ping_m == m_tmp.data());
      assert(g_calls[i].cur_m == (i == 0u ? m_in.data() : m_out.data()));
      assert(g_calls[i].nxt_m == m_out.data());
      assert(g_calls[i].cur_z == (i == 0u ? z_in.data() : z_out.data()));
      assert(g_calls[i].z_out == z_out.data());
    }}
  }}
  return 0;
}}
"""
    )
    bin_path = tmp_path / "extra_msa_harness"
    c_proc = subprocess.run(
        ["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2", str(harness), "-o", str(bin_path)],
        capture_output=True, text=True, check=False,
    )
    assert c_proc.returncode == 0, f"ExtraMSA harness compile failed:\n{c_proc.stderr}"
    r_proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
    assert r_proc.returncode == 0, f"ExtraMSA harness failed (rc={r_proc.returncode}):\n{r_proc.stderr}"


# ---------------------------------------------------------------------------
# P1-15: Packaged wheel _lib/manifest.json discovery and load ordering
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_p1_15_packaged_wheel_manifest_discovery_and_load_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    lib_dir = tmp_path / "_lib"
    lib_dir.mkdir()
    core_name = "libariax_formers_core_sm120a.so.3"
    ext_name = "libariax_formers_torch_ext_abi3.so"
    core_bytes = b"fake-core-sm120a-elf"
    ext_bytes = b"fake-torch-ext-abi3-elf"
    (lib_dir / core_name).write_bytes(core_bytes)
    (lib_dir / ext_name).write_bytes(ext_bytes)
    manifest = {
        "schema": "ariax_formers.wheel_manifest.v1",
        "name": "ariax-formers",
        "version": "0.1.0",
        "arches": ["sm120a"],
        "binaries": [
            {
                "filename": core_name,
                "expected_soname": core_name,
                "kind": "core",
                "arch_tag": "sm120a",
                "sha256": _sha256_bytes(core_bytes),
            },
            {
                "filename": ext_name,
                "expected_soname": ext_name,
                "kind": "torch_ext",
                "arch_tag": None,
                "sha256": _sha256_bytes(ext_bytes),
            },
        ],
    }
    (lib_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.delenv("AFM_CORE_SO", raising=False)
    monkeypatch.delenv("AFM_TORCH_EXT_SO", raising=False)
    monkeypatch.setattr(torch_build, "_packaged_lib_dir", lambda: lib_dir)
    monkeypatch.setattr(torch_build, "_LOADED_CORE_LIBS", {})
    monkeypatch.setattr(torch_build, "_LOADED_EXT_MODULES", {})

    assert torch_build.find_core_library("sm120a") == lib_dir / core_name
    assert torch_build.find_core_library("sm90a") is None

    events: list[tuple[str, str]] = []

    class _FakeCDLL:
        def __init__(self, path: str, mode: int = 0):
            events.append(("cdll", Path(path).name))

    class _FakeLoader:
        def exec_module(self, mod):
            events.append(("exec_module", Path(mod._path).name))

    def _fake_spec_from_file(name: str, location: str):
        return types.SimpleNamespace(name=name, location=location, loader=_FakeLoader())

    def _fake_module_from_spec(spec):
        return types.SimpleNamespace(_path=spec.location)

    monkeypatch.setattr(torch_build.ctypes, "CDLL", _FakeCDLL)
    monkeypatch.setattr(torch_build.importlib.util, "spec_from_file_location", _fake_spec_from_file)
    monkeypatch.setattr(torch_build.importlib.util, "module_from_spec", _fake_module_from_spec)

    mod = torch_build.load_torch_ext(arch_tag="sm120a", allow_build=False)
    assert mod is not None
    assert events == [("cdll", core_name), ("exec_module", ext_name)]
    prov = torch_build.get_loaded_binary_provenance()
    assert prov["core_so_path"] == str((lib_dir / core_name).resolve())
    assert prov["ext_so_path"] == str((lib_dir / ext_name).resolve())

    # Reject tampered sha256 and mismatched ABI metadata.
    bad = json.loads(json.dumps(manifest))
    bad["binaries"][1]["sha256"] = "0" * 64
    (lib_dir / "manifest.json").write_text(json.dumps(bad), encoding="utf-8")
    assert torch_build._find_packaged_wheel_binaries("sm120a") == (lib_dir / core_name, None)

    bad_abi = json.loads(json.dumps(manifest))
    bad_abi["binaries"][1]["abi_version"] = 99
    (lib_dir / "manifest.json").write_text(json.dumps(bad_abi), encoding="utf-8")
    assert torch_build._find_packaged_wheel_binaries("sm120a") == (lib_dir / core_name, None)

    # Env override still takes precedence over packaged wheel manifest.
    (lib_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    override = tmp_path / "override_core.so"
    override.write_bytes(b"x")
    monkeypatch.setenv("AFM_CORE_SO", str(override))
    assert torch_build.find_core_library("sm120a") == override
