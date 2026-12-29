# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Wave 13 Track W13-B CPU/ABI/compile & numerical-parity verification.

Covers:
  1. Strict C++20 (-Wall -Wextra -Werror) compile & 5-arch XLA FFI stub compile
     + runtime validation harness for ``csrc/jax_ffi/afm_jax_mpnn_ffi.cpp``.
  2. Zero eager ``jax`` / ``torch`` imports and zero ``jax.devices()`` probing.
  3. Byte-for-byte slab offset, workspace size, and packed weight parity against
     ``csrc/core/abi/afm_mpnn_api.h`` / ``mpnn_sample_tu.cu`` and
     ``ariax_formers.plugins.mpnn`` (PyTorch + Haiku/ColabDesign dicts, FP32 & BF16).
  4. Exact numerical parity (<1e-5) for ``JAX_GUMBEL``, ``PROTEIN``, ``LIGAND``,
     sequential & simultaneous tied groups, Philox4x32-10, and FFI lowering spec.
  5. JAX Pairformer ``D_tri <= 64`` backward-eligibility lift in ``pairformer_ops.py``.
"""
from __future__ import annotations

import ast
import ctypes
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest

from ariax_formers.core.paths import csrc_root
from ariax_formers.jax import mpnn_ops as jmpnn
from ariax_formers.jax import pairformer_ops as pf_ops

REPO_ROOT = Path(__file__).resolve().parent.parent
FFI_DIR = REPO_ROOT / "csrc" / "jax_ffi"
ABI_DIR = REPO_ROOT / "csrc" / "core" / "abi"
MPNN_FFI_SRC = FFI_DIR / "afm_jax_mpnn_ffi.cpp"
MPNN_TU_SRC = csrc_root() / "core" / "kernels" / "common" / "mpnn_sample_tu.cu"


def _compilers() -> list[str]:
    out: list[str] = []
    for cand in (shutil.which("clang++"), "/opt/homebrew/bin/g++-16", shutil.which("g++")):
        if cand and cand not in out and Path(cand).exists():
            out.append(cand)
    assert out, "Need a C++20 compiler (clang++ or g++-16)"
    return out


def _write_cuda_stubs(stub_inc: Path) -> None:
    stub_inc.mkdir(parents=True, exist_ok=True)
    (stub_inc / "cuda_runtime.h").write_text(
        """#pragma once
#include <stddef.h>
#include <stdint.h>
#include <math.h>
typedef int cudaError_t;
typedef void* cudaStream_t;
enum { cudaSuccess = 0 };
struct dim3 {
  unsigned int x, y, z;
  dim3(unsigned int vx = 1u, unsigned int vy = 1u, unsigned int vz = 1u) : x(vx), y(vy), z(vz) {}
};
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__
#define __launch_bounds__(a, b)
struct _mpnn_idx3 { unsigned int x = 0, y = 0, z = 0; };
static constexpr _mpnn_idx3 blockIdx{};
static constexpr _mpnn_idx3 threadIdx{};
static constexpr _mpnn_idx3 blockDim{256, 1, 1};
inline void __syncthreads() {}
inline void __syncwarp() {}
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
""",
        encoding="utf-8",
    )
    (stub_inc / "cuda_bf16.h").write_text(
        "#pragma once\n#include <stdint.h>\ntypedef struct { uint16_t x; } __nv_bfloat16;\n",
        encoding="utf-8",
    )


def _write_xla_ffi_stubs(stub_inc: Path) -> None:
    api_dir = stub_inc / "xla" / "ffi" / "api"
    api_dir.mkdir(parents=True, exist_ok=True)
    (api_dir / "c_api.h").write_text(
        """#pragma once
#include <stdint.h>
typedef struct XLA_FFI_CallFrame XLA_FFI_CallFrame;
typedef struct XLA_FFI_Error XLA_FFI_Error;
typedef XLA_FFI_Error* (*XLA_FFI_Handler)(XLA_FFI_CallFrame*);
""",
        encoding="utf-8",
    )
    (api_dir / "ffi.h").write_text(
        """#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <xla/ffi/api/c_api.h>

namespace xla::ffi {

enum DataType { U8, S32, F32, BF16 };

template <DataType DT> struct _ElemType;
template <> struct _ElemType<U8> { using type = uint8_t; };
template <> struct _ElemType<S32> { using type = int32_t; };
template <> struct _ElemType<F32> { using type = float; };
template <> struct _ElemType<BF16> { using type = uint16_t; };

class Error {
 public:
  bool ok_ = true;
  int code_ = 0;
  std::string msg_;
  static Error Success() { return {true, 0, {}}; }
  static Error InvalidArgument(std::string m) { return {false, 1, std::move(m)}; }
  static Error Internal(std::string m) { return {false, 2, std::move(m)}; }
  bool failure() const { return !ok_; }
  bool success() const { return ok_; }
  const std::string& message() const { return msg_; }
};

template <DataType DT>
class Buffer {
 public:
  using T = typename _ElemType<DT>::type;
  T* data_ = nullptr;
  std::vector<int64_t> dims_;
  int64_t nbytes_ = 0;
  Buffer() = default;
  Buffer(T* d, std::vector<int64_t> dims, int64_t nb = -1) : data_(d), dims_(std::move(dims)) {
    if (nb >= 0) {
      nbytes_ = nb;
    } else {
      int64_t elems = 1;
      for (int64_t v : dims_) elems *= v;
      nbytes_ = elems * static_cast<int64_t>(sizeof(T));
    }
  }
  const std::vector<int64_t>& dimensions() const { return dims_; }
  T* typed_data() const { return data_; }
  int64_t size_bytes() const { return nbytes_; }
};

template <DataType DT>
class ResultBuffer {
 public:
  Buffer<DT> buf_;
  ResultBuffer() = default;
  explicit ResultBuffer(Buffer<DT> b) : buf_(std::move(b)) {}
  Buffer<DT>* operator->() { return &buf_; }
  const Buffer<DT>* operator->() const { return &buf_; }
  Buffer<DT>& operator*() { return buf_; }
  const Buffer<DT>& operator*() const { return buf_; }
};

template <typename StreamT>
class PlatformStream {};

struct BindBuilder {
  template <typename T> BindBuilder& Ctx() { return *this; }
  template <typename T> BindBuilder& Arg() { return *this; }
  template <typename T> BindBuilder& Attr(const char*) { return *this; }
  template <typename T> BindBuilder& Ret() { return *this; }
};

struct Ffi {
  static BindBuilder Bind() { return {}; }
};

}  // namespace xla::ffi

#define XLA_FFI_DEFINE_HANDLER_SYMBOL(name, impl, binding) \
  extern "C" XLA_FFI_Error* name(XLA_FFI_CallFrame*) {     \
    (void)(impl);                                          \
    (void)(binding);                                       \
    return nullptr;                                        \
  }
""",
        encoding="utf-8",
    )


class _AfmMpnnEncLayerOffsets(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint64)
        for name in (
            "w1_self_w", "w1_edge_w", "w1_nbr_w", "b1",
            "w2_w", "b2", "w3_w", "b3",
            "norm1_w", "norm1_b",
            "dense_in_w", "dense_in_b", "dense_out_w", "dense_out_b",
            "norm2_w", "norm2_b",
            "w11_self_w", "w11_edge_w", "w11_nbr_w", "b11",
            "w12_w", "b12", "w13_w", "b13",
            "norm3_w", "norm3_b",
        )
    ]


class _AfmMpnnDecLayerOffsets(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint64)
        for name in (
            "w1_vi_w", "w1_e_w", "w1_vj_w", "b1", "l_s",
            "w2_w", "b2", "w3_w", "b3",
            "norm1_w", "norm1_b",
            "dense_in_w", "dense_in_b", "dense_out_w", "dense_out_b",
            "norm2_w", "norm2_b",
        )
    ]


class _AfmMpnnSlabOffsets(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("is_bf16", ctypes.c_uint32),
        ("slab_bytes", ctypes.c_uint64),
        ("pos_lut", ctypes.c_uint64),
        ("edge_embed_w", ctypes.c_uint64),
        ("norm_edges_w", ctypes.c_uint64),
        ("norm_edges_b", ctypes.c_uint64),
        ("w_e_w", ctypes.c_uint64),
        ("w_e_b", ctypes.c_uint64),
        ("w_s", ctypes.c_uint64),
        ("enc", _AfmMpnnEncLayerOffsets * 3),
        ("dec", _AfmMpnnDecLayerOffsets * 3),
        ("w_out_w", ctypes.c_uint64),
        ("w_out_b", ctypes.c_uint64),
    ]


def _build_mpnn_host_so(tmp_path: Path, cxx: str) -> Path:
    stub_inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_inc)
    so_path = tmp_path / "libafm_mpnn_core_stub.so"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-fPIC", "-shared", "-fvisibility=hidden",
            "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
            f"-I{stub_inc}",
            "-x", "c++",
            str(MPNN_TU_SRC),
            "-o", str(so_path),
        ],
        check=True,
    )
    return so_path


def _make_pytorch_weight_dict(seed: int = 123) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w: dict[str, np.ndarray] = {}
    for key, shape, kind in jmpnn._ALL_STATE_SPECS:
        if kind == "norm_scale":
            w[key] = (1.0 + 0.1 * rng.standard_normal(shape)).astype(np.float32)
        elif kind in ("norm_offset", "vec"):
            w[key] = (0.1 * rng.standard_normal(shape)).astype(np.float32)
        else:
            scale = 1.0 / math.sqrt(shape[-1])
            w[key] = (scale * rng.standard_normal(shape)).astype(np.float32)
    return w


def _pytorch_to_haiku_nested(pt_w: dict[str, np.ndarray]) -> dict[str, Any]:
    nested: dict[str, Any] = {}
    kind_by_key = {k: kind for k, _s, kind in jmpnn._ALL_STATE_SPECS}
    for key, arr in pt_w.items():
        kind = kind_by_key[key]
        parts = key.split(".")
        leaf = parts[-1]
        if kind == "linear":
            new_leaf = "w"
            val = np.ascontiguousarray(arr.T)
        elif kind == "embed":
            new_leaf = "embeddings"
            val = arr.copy()
        elif kind == "vec":
            new_leaf = "b"
            val = arr.copy()
        elif kind == "norm_scale":
            new_leaf = "scale"
            val = arr.copy()
        elif kind == "norm_offset":
            new_leaf = "offset"
            val = arr.copy()
        else:
            new_leaf = leaf
            val = arr.copy()
        cur = nested
        for seg in parts[:-1]:
            cur = cur.setdefault(seg, {})
        cur[new_leaf] = val
    return nested


def _make_backbone_np(
    bsz: int,
    length: int,
    *,
    seed: int = 7,
    mask_holes: tuple[int, ...] = (),
    chain_split: int | None = None,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    ca = np.zeros((bsz, length, 3), dtype=np.float32)
    for i in range(length):
        ang = 0.7 * i
        ca[:, i, 0] = 2.3 * math.cos(ang)
        ca[:, i, 1] = 2.3 * math.sin(ang)
        ca[:, i, 2] = 1.5 * i
    ca = ca + (0.15 * rng.standard_normal((bsz, length, 3))).astype(np.float32)
    n_at = ca + np.asarray([-1.2, -0.6, -0.4], dtype=np.float32) + (0.05 * rng.standard_normal((bsz, length, 3))).astype(np.float32)
    c_at = ca + np.asarray([1.1, 0.5, 0.6], dtype=np.float32) + (0.05 * rng.standard_normal((bsz, length, 3))).astype(np.float32)
    o_at = c_at + np.asarray([0.3, -1.1, 0.2], dtype=np.float32) + (0.05 * rng.standard_normal((bsz, length, 3))).astype(np.float32)
    x = np.stack([n_at, ca, c_at, o_at], axis=2).astype(np.float32)
    mask = np.ones((bsz, length), dtype=np.float32)
    for idx in mask_holes:
        if 0 <= idx < length:
            mask[:, idx] = 0.0
    r_idx = np.tile(np.arange(length, dtype=np.int32)[None, :], (bsz, 1))
    c_lbl = np.zeros((bsz, length), dtype=np.int32)
    if chain_split is not None and 0 < chain_split < length:
        c_lbl[:, chain_split:] = 1
        r_idx[:, chain_split:] = np.arange(length - chain_split, dtype=np.int32)
    s_true = rng.integers(0, 20, size=(bsz, length), dtype=np.int32)
    return {"X": x, "mask": mask, "R_idx": r_idx, "chain_labels": c_lbl, "S": s_true}


# ---------------------------------------------------------------------------
# 1. C++20 strict compile, 5-arch XLA FFI stub compile & validation harness
# ---------------------------------------------------------------------------

def test_afm_jax_mpnn_ffi_cpp_strict_compile_and_hygiene(tmp_path: Path) -> None:
    src = MPNN_FFI_SRC.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("//", 1)[0] for line in src.splitlines())
    for forbidden in (
        "cudaMalloc(",
        "cudaFree(",
        "cudaDeviceSynchronize(",
        "cudaStreamSynchronize(",
        "<torch/",
        "<cuda_runtime.h>",
        "core/core/",
        "core/engine/",
    ):
        assert forbidden not in code_only, f"Forbidden token in afm_jax_mpnn_ffi.cpp: {forbidden}"
    assert "XLA_FFI_DEFINE_HANDLER_SYMBOL(" in src
    assert "afm_jax_mpnn_sample_fwd" in src

    ver_txt = (FFI_DIR / "afm_jax_ffi.ver").read_text(encoding="utf-8")
    assert "afm_jax_mpnn_*;" in ver_txt
    core_ver_txt = (ABI_DIR / "afm_core.ver").read_text(encoding="utf-8")
    assert "afm_mpnn_*;" in core_ver_txt
    build_txt = (REPO_ROOT / "python" / "ariax_formers" / "jax" / "build.py").read_text(encoding="utf-8")
    assert "afm_jax_mpnn_ffi.cpp" in build_txt

    xla_stub = tmp_path / "xla_stub"
    _write_xla_ffi_stubs(xla_stub)

    for idx, cxx in enumerate(_compilers()):
        # Host-only compile (TC2_HAS_CUDA=0, TC2_NO_XLA_FFI).
        subprocess.run(
            [
                cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
                "-Wall", "-Wextra", "-Werror",
                "-DTC2_HAS_CUDA=0", "-DTC2_NO_XLA_FFI",
                f"-I{ABI_DIR}",
                "-c", str(MPNN_FFI_SRC),
                "-o", str(tmp_path / f"mpnn_ffi_cpu_{idx}.o"),
            ],
            check=True,
        )
        # All 5 GPU arch targets against XLA FFI header stub.
        for arch in (80, 86, 89, 90, 120):
            obj = tmp_path / f"mpnn_ffi_{idx}_{arch}.o"
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-fPIC", "-fvisibility=hidden",
                    "-Wall", "-Wextra", "-Werror",
                    "-DTC2_HAS_CUDA=1", f"-DTC2_ARCH_ID={arch}",
                    f"-I{ABI_DIR}",
                    f"-isystem{xla_stub}",
                    "-c", str(MPNN_FFI_SRC),
                    "-o", str(obj),
                ],
                check=True,
            )


def test_afm_jax_mpnn_ffi_runtime_validation_harness(tmp_path: Path) -> None:
    xla_stub = tmp_path / "xla_stub"
    _write_xla_ffi_stubs(xla_stub)
    cxx = _compilers()[0]

    harness = tmp_path / "mpnn_ffi_harness.cpp"
    harness.write_text(
        f"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include "{MPNN_FFI_SRC}"

struct CUstream_st {{ int tag; }};

static struct MockState {{
  uint32_t api_ver = AFM_MPNN_API_VERSION;
  int32_t query_rc = AFM_MPNN_OK;
  int32_t sample_rc = AFM_MPNN_OK;
  int call_count = 0;
  void* last_stream = nullptr;
  AfmMpnnConfig last_cfg{{}};
  uint32_t last_num_groups = 999u;
  uint64_t last_seed = 0ULL;
  uint64_t last_rng = 0ULL;
  bool dord_null = false;
  bool bias_null = false;
  bool temp_null = false;
  bool omit_null = false;
  bool goff_null = false;
  bool gnod_null = false;
  bool gwt_null = false;
  bool ext_null = false;
  bool probs_null = false;
  bool lp_null = false;
}} g_mock;

extern "C" uint32_t afm_mpnn_api_version(void) {{ return g_mock.api_ver; }}
extern "C" int32_t afm_mpnn_query_sizes(const AfmMpnnConfig*, uint64_t* slab_b, uint64_t* ws_b) {{
  if (g_mock.query_rc != AFM_MPNN_OK) return g_mock.query_rc;
  *slab_b = 512ULL;
  *ws_b = 256ULL;
  return AFM_MPNN_OK;
}}
extern "C" int32_t afm_mpnn_sample_fwd(
    void* stream, const AfmMpnnConfig* cfg, const void*, const float*, const float*,
    const int32_t*, const int32_t*, const float*, const int32_t*,
    const int32_t* dord, const float* bias, const float* temp, const uint8_t* omit,
    uint32_t num_groups, const int32_t* goff, const int32_t* gnod, const float* gwt,
    const float* ext, uint64_t seed, uint64_t rng_off,
    int32_t*, float* probs, float* lp, void*) {{
  ++g_mock.call_count;
  g_mock.last_stream = stream;
  g_mock.last_cfg = *cfg;
  g_mock.last_num_groups = num_groups;
  g_mock.last_seed = seed;
  g_mock.last_rng = rng_off;
  g_mock.dord_null = (dord == nullptr);
  g_mock.bias_null = (bias == nullptr);
  g_mock.temp_null = (temp == nullptr);
  g_mock.omit_null = (omit == nullptr);
  g_mock.goff_null = (goff == nullptr);
  g_mock.gnod_null = (gnod == nullptr);
  g_mock.gwt_null = (gwt == nullptr);
  g_mock.ext_null = (ext == nullptr);
  g_mock.probs_null = (probs == nullptr);
  g_mock.lp_null = (lp == nullptr);
  return g_mock.sample_rc;
}}

int main() {{
  alignas(256) uint8_t slab_mem[512]{{}};
  alignas(256) uint8_t ws_mem[256]{{}};
  alignas(256) float x_mem[1 * 4 * 4 * 3]{{}};
  alignas(256) float mask_mem[1 * 4]{{}};
  alignas(256) int32_t ridx_mem[1 * 4]{{}};
  alignas(256) int32_t clbl_mem[1 * 4]{{}};
  alignas(256) float cm_mem[2 * 4]{{}};
  alignas(256) int32_t st_mem[2 * 4]{{}};
  alignas(256) int32_t dord_mem[2 * 4]{{}};
  alignas(256) float bias_mem[2 * 4 * 21]{{}};
  alignas(256) float temp_mem[2 * 4]{{}};
  alignas(256) uint8_t omit_mem[2 * 4 * 21]{{}};
  alignas(256) int32_t goff_mem[3] = {{0, 2, 4}};
  alignas(256) int32_t gnod_mem[4] = {{0, 2, 1, 3}};
  alignas(256) float gwt_mem[4] = {{0.5f, 0.5f, 0.5f, 0.5f}};
  alignas(256) float ext_mem[2 * 4 * 21]{{}};
  alignas(256) int32_t sout_mem[2 * 4]{{}};
  alignas(256) float probs_mem[2 * 4 * 21]{{}};
  alignas(256) float lp_mem[2 * 4 * 21]{{}};
  CUstream_st fake_stream{{42}};

  using namespace afm::jax_ffi::mpnn;
  namespace ffi = xla::ffi;

  // 1) Happy path: JAX_GUMBEL + SHARED_GRAPH + TIE_GROUPS + SIMULTANEOUS_GROUPS + EXTERNAL_NOISE + RETURN_PROBS/LOG_PROBS
  const uint64_t f_tied = AFM_MPNN_FLAG_SHARED_GRAPH | AFM_MPNN_FLAG_TIE_GROUPS |
      AFM_MPNN_FLAG_SIMULTANEOUS_GROUPS | AFM_MPNN_FLAG_EXTERNAL_NOISE |
      AFM_MPNN_FLAG_RETURN_PROBS | AFM_MPNN_FLAG_RETURN_LOG_PROBS;
  const uint64_t seed = 0x0123456789ABCDEFULL;
  const uint64_t rng = 0xFEDCBA9876543210ULL;
  auto err = MpnnSampleFwdImpl(
      &fake_stream,
      ffi::Buffer<ffi::U8>(slab_mem, {{512}}),
      ffi::Buffer<ffi::F32>(x_mem, {{1, 4, 4, 3}}),
      ffi::Buffer<ffi::F32>(mask_mem, {{1, 4}}),
      ffi::Buffer<ffi::S32>(ridx_mem, {{1, 4}}),
      ffi::Buffer<ffi::S32>(clbl_mem, {{1, 4}}),
      ffi::Buffer<ffi::F32>(cm_mem, {{2, 4}}),
      ffi::Buffer<ffi::S32>(st_mem, {{2, 4}}),
      ffi::Buffer<ffi::S32>(nullptr, {{0}}),
      ffi::Buffer<ffi::F32>(bias_mem, {{2, 4, 21}}),
      ffi::Buffer<ffi::F32>(temp_mem, {{2, 4}}),
      ffi::Buffer<ffi::U8>(nullptr, {{0}}),
      ffi::Buffer<ffi::S32>(goff_mem, {{3}}),
      ffi::Buffer<ffi::S32>(gnod_mem, {{4}}),
      ffi::Buffer<ffi::F32>(gwt_mem, {{4}}),
      ffi::Buffer<ffi::F32>(ext_mem, {{2, 4, 21}}),
      120, 4, AFM_MPNN_SAMPLE_MODE_JAX_GUMBEL,
      static_cast<int32_t>(f_tied & 0xFFFFFFFFu), static_cast<int32_t>(f_tied >> 32),
      2,
      static_cast<int32_t>(seed & 0xFFFFFFFFu), static_cast<int32_t>(seed >> 32),
      static_cast<int32_t>(rng & 0xFFFFFFFFu), static_cast<int32_t>(rng >> 32),
      30.0f, 1e-5f,
      ffi::ResultBuffer<ffi::S32>(ffi::Buffer<ffi::S32>(sout_mem, {{2, 4}})),
      ffi::ResultBuffer<ffi::F32>(ffi::Buffer<ffi::F32>(probs_mem, {{2, 4, 21}})),
      ffi::ResultBuffer<ffi::F32>(ffi::Buffer<ffi::F32>(lp_mem, {{2, 4, 21}})),
      ffi::ResultBuffer<ffi::U8>(ffi::Buffer<ffi::U8>(ws_mem, {{256}})));
  assert(err.success());
  assert(g_mock.call_count == 1);
  assert(g_mock.last_stream == &fake_stream);
  assert(g_mock.last_cfg.sample_mode == AFM_MPNN_SAMPLE_MODE_JAX_GUMBEL);
  assert(g_mock.last_cfg.B == 2u && g_mock.last_cfg.L == 4u && g_mock.last_cfg.K == 4u);
  assert(g_mock.last_num_groups == 2u);
  assert(g_mock.last_seed == seed && g_mock.last_rng == rng);
  assert(g_mock.dord_null && !g_mock.bias_null && !g_mock.temp_null && g_mock.omit_null);
  assert(!g_mock.goff_null && !g_mock.gnod_null && !g_mock.gwt_null && !g_mock.ext_null);
  assert(!g_mock.probs_null && !g_mock.lp_null);

  // 2) Untied Philox path without probs/log_probs outputs
  const uint64_t f_untied = AFM_MPNN_FLAG_SHARED_GRAPH;
  err = MpnnSampleFwdImpl(
      &fake_stream,
      ffi::Buffer<ffi::U8>(slab_mem, {{512}}),
      ffi::Buffer<ffi::F32>(x_mem, {{1, 4, 4, 3}}),
      ffi::Buffer<ffi::F32>(mask_mem, {{1, 4}}),
      ffi::Buffer<ffi::S32>(ridx_mem, {{1, 4}}),
      ffi::Buffer<ffi::S32>(clbl_mem, {{1, 4}}),
      ffi::Buffer<ffi::F32>(cm_mem, {{2, 4}}),
      ffi::Buffer<ffi::S32>(st_mem, {{2, 4}}),
      ffi::Buffer<ffi::S32>(dord_mem, {{2, 4}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      ffi::Buffer<ffi::U8>(omit_mem, {{2, 4, 21}}),
      ffi::Buffer<ffi::S32>(nullptr, {{0}}),
      ffi::Buffer<ffi::S32>(nullptr, {{0}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      0, 4, AFM_MPNN_SAMPLE_MODE_PROTEIN,
      static_cast<int32_t>(f_untied), 0, 99, 7, 0, 0, 0, 30.0f, 1e-5f,
      ffi::ResultBuffer<ffi::S32>(ffi::Buffer<ffi::S32>(sout_mem, {{2, 4}})),
      ffi::ResultBuffer<ffi::F32>(ffi::Buffer<ffi::F32>(nullptr, {{0}})),
      ffi::ResultBuffer<ffi::F32>(ffi::Buffer<ffi::F32>(nullptr, {{0}})),
      ffi::ResultBuffer<ffi::U8>(ffi::Buffer<ffi::U8>(ws_mem, {{256}})));
  assert(err.success() && g_mock.call_count == 2);
  assert(!g_mock.dord_null && g_mock.goff_null && g_mock.gnod_null && g_mock.ext_null);
  assert(!g_mock.omit_null && g_mock.probs_null && g_mock.lp_null && g_mock.last_num_groups == 0u);

  // 3) Reject misaligned slab, overlapping writable buffer, missing decoding_order, api version mismatch
  err = MpnnSampleFwdImpl(
      &fake_stream,
      ffi::Buffer<ffi::U8>(slab_mem + 1, {{512}}),
      ffi::Buffer<ffi::F32>(x_mem, {{1, 4, 4, 3}}),
      ffi::Buffer<ffi::F32>(mask_mem, {{1, 4}}),
      ffi::Buffer<ffi::S32>(ridx_mem, {{1, 4}}),
      ffi::Buffer<ffi::S32>(clbl_mem, {{1, 4}}),
      ffi::Buffer<ffi::F32>(cm_mem, {{2, 4}}),
      ffi::Buffer<ffi::S32>(st_mem, {{2, 4}}),
      ffi::Buffer<ffi::S32>(dord_mem, {{2, 4}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      ffi::Buffer<ffi::U8>(nullptr, {{0}}),
      ffi::Buffer<ffi::S32>(nullptr, {{0}}),
      ffi::Buffer<ffi::S32>(nullptr, {{0}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      120, 4, AFM_MPNN_SAMPLE_MODE_JAX_GUMBEL,
      static_cast<int32_t>(f_untied), 0, 0, 0, 0, 0, 0, 30.0f, 1e-5f,
      ffi::ResultBuffer<ffi::S32>(ffi::Buffer<ffi::S32>(sout_mem, {{2, 4}})),
      ffi::ResultBuffer<ffi::F32>(ffi::Buffer<ffi::F32>(nullptr, {{0}})),
      ffi::ResultBuffer<ffi::F32>(ffi::Buffer<ffi::F32>(nullptr, {{0}})),
      ffi::ResultBuffer<ffi::U8>(ffi::Buffer<ffi::U8>(ws_mem, {{256}})));
  assert(err.failure());

  err = MpnnSampleFwdImpl(
      &fake_stream,
      ffi::Buffer<ffi::U8>(slab_mem, {{512}}),
      ffi::Buffer<ffi::F32>(x_mem, {{1, 4, 4, 3}}),
      ffi::Buffer<ffi::F32>(mask_mem, {{1, 4}}),
      ffi::Buffer<ffi::S32>(ridx_mem, {{1, 4}}),
      ffi::Buffer<ffi::S32>(clbl_mem, {{1, 4}}),
      ffi::Buffer<ffi::F32>(cm_mem, {{2, 4}}),
      ffi::Buffer<ffi::S32>(st_mem, {{2, 4}}),
      ffi::Buffer<ffi::S32>(dord_mem, {{2, 4}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      ffi::Buffer<ffi::U8>(nullptr, {{0}}),
      ffi::Buffer<ffi::S32>(nullptr, {{0}}),
      ffi::Buffer<ffi::S32>(nullptr, {{0}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      120, 4, AFM_MPNN_SAMPLE_MODE_JAX_GUMBEL,
      static_cast<int32_t>(f_untied), 0, 0, 0, 0, 0, 0, 30.0f, 1e-5f,
      ffi::ResultBuffer<ffi::S32>(ffi::Buffer<ffi::S32>(st_mem, {{2, 4}})), // aliases S_true!
      ffi::ResultBuffer<ffi::F32>(ffi::Buffer<ffi::F32>(nullptr, {{0}})),
      ffi::ResultBuffer<ffi::F32>(ffi::Buffer<ffi::F32>(nullptr, {{0}})),
      ffi::ResultBuffer<ffi::U8>(ffi::Buffer<ffi::U8>(ws_mem, {{256}})));
  assert(err.failure());

  g_mock.api_ver = 99u;
  err = MpnnSampleFwdImpl(
      &fake_stream,
      ffi::Buffer<ffi::U8>(slab_mem, {{512}}),
      ffi::Buffer<ffi::F32>(x_mem, {{1, 4, 4, 3}}),
      ffi::Buffer<ffi::F32>(mask_mem, {{1, 4}}),
      ffi::Buffer<ffi::S32>(ridx_mem, {{1, 4}}),
      ffi::Buffer<ffi::S32>(clbl_mem, {{1, 4}}),
      ffi::Buffer<ffi::F32>(cm_mem, {{2, 4}}),
      ffi::Buffer<ffi::S32>(st_mem, {{2, 4}}),
      ffi::Buffer<ffi::S32>(dord_mem, {{2, 4}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      ffi::Buffer<ffi::U8>(nullptr, {{0}}),
      ffi::Buffer<ffi::S32>(nullptr, {{0}}),
      ffi::Buffer<ffi::S32>(nullptr, {{0}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      ffi::Buffer<ffi::F32>(nullptr, {{0}}),
      120, 4, AFM_MPNN_SAMPLE_MODE_JAX_GUMBEL,
      static_cast<int32_t>(f_untied), 0, 0, 0, 0, 0, 0, 30.0f, 1e-5f,
      ffi::ResultBuffer<ffi::S32>(ffi::Buffer<ffi::S32>(sout_mem, {{2, 4}})),
      ffi::ResultBuffer<ffi::F32>(ffi::Buffer<ffi::F32>(nullptr, {{0}})),
      ffi::ResultBuffer<ffi::F32>(ffi::Buffer<ffi::F32>(nullptr, {{0}})),
      ffi::ResultBuffer<ffi::U8>(ffi::Buffer<ffi::U8>(ws_mem, {{256}})));
  assert(err.failure());
  assert(g_mock.call_count == 2);
  std::cout << "OK\\n";
  return 0;
}}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "mpnn_ffi_harness"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
            f"-I{ABI_DIR}", f"-isystem{xla_stub}",
            str(harness), "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 2. Zero eager jax/torch imports & zero jax.devices() init hygiene
# ---------------------------------------------------------------------------

def test_mpnn_ops_zero_torch_ast_and_zero_eager_jax_imports() -> None:
    tree = ast.parse(
        (REPO_ROOT / "python" / "ariax_formers" / "jax" / "mpnn_ops.py").read_text(encoding="utf-8")
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] != "torch" for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "torch"

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    script = """
import importlib.abc, json, sys
BLOCKED = {"jax", "jaxlib", "torch"}
attempts = []
class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            attempts.append(fullname)
            raise ModuleNotFoundError(fullname)
        return None
sys.meta_path.insert(0, _Blocker())
import ariax_formers
import ariax_formers.jax as afm_jax
from ariax_formers.jax import mpnn_ops
assert hasattr(afm_jax, "mpnn_sample_fwd")
assert hasattr(afm_jax, "pack_mpnn_weights")
assert hasattr(afm_jax, "is_jax_mpnn_available")
assert mpnn_ops.is_jax_mpnn_available() is False
loaded = sorted(k for k in sys.modules if k.split(".", 1)[0] in BLOCKED)
assert not loaded, f"Loaded forbidden modules: {loaded}"
assert not attempts, f"Attempted forbidden imports: {attempts}"
print(json.dumps({"ok": True}))
"""
    proc = subprocess.run([sys.executable, "-B", "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert json.loads(proc.stdout)["ok"] is True

    # Ensure jax.devices() is never called even when jax is already present in sys.modules.
    probe_script = """
import json, sys, types
fake_jax = types.ModuleType("jax")
def _boom(*a, **kw):
    raise AssertionError("jax.devices() must NOT be called")
fake_jax.devices = _boom
sys.modules["jax"] = fake_jax
from ariax_formers.jax import is_jax_mpnn_available
assert is_jax_mpnn_available() is False
print(json.dumps({"ok": True}))
"""
    proc2 = subprocess.run([sys.executable, "-B", "-c", probe_script], env=env, capture_output=True, text=True, check=False)
    assert proc2.returncode == 0, f"stderr:\n{proc2.stderr}\nstdout:\n{proc2.stdout}"
    assert json.loads(proc2.stdout)["ok"] is True


# ---------------------------------------------------------------------------
# 3. Byte-for-byte slab offsets, workspace size, and packing parity
# ---------------------------------------------------------------------------

def test_slab_offsets_and_ws_bytes_match_c_abi(tmp_path: Path) -> None:
    so_path = _build_mpnn_host_so(tmp_path, _compilers()[0])
    lib = ctypes.CDLL(str(so_path))
    lib.afm_mpnn_slab_offsets.argtypes = [ctypes.POINTER(jmpnn._CAfmMpnnConfig), ctypes.POINTER(_AfmMpnnSlabOffsets)]
    lib.afm_mpnn_slab_offsets.restype = ctypes.c_int32
    lib.afm_mpnn_query_sizes.argtypes = [
        ctypes.POINTER(jmpnn._CAfmMpnnConfig),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.afm_mpnn_query_sizes.restype = ctypes.c_int32

    for is_bf16 in (False, True):
        for shared_graph in (True, False):
            for bsz, length, k in ((1, 1, 1), (4, 32, 16), (8, 128, 48)):
                flags = int(jmpnn.MpnnFlags.SHARED_GRAPH if shared_graph else 0)
                if is_bf16:
                    flags |= int(jmpnn.MpnnFlags.FAST_BF16)
                cfg = jmpnn._CAfmMpnnConfig(
                    struct_bytes=ctypes.sizeof(jmpnn._CAfmMpnnConfig),
                    version=jmpnn.AFM_MPNN_API_VERSION,
                    arch_id=120, B=bsz, L=length, K=k,
                    C=128, num_enc=3, num_dec=3, num_rbf=16, vocab=21,
                    sample_mode=int(jmpnn.SampleMode.JAX_GUMBEL),
                    scale=30.0, eps=1e-5, flags=flags,
                )
                c_off = _AfmMpnnSlabOffsets()
                assert lib.afm_mpnn_slab_offsets(ctypes.byref(cfg), ctypes.byref(c_off)) == 0
                py_off = jmpnn.compute_mpnn_slab_offsets(is_bf16=is_bf16)
                assert c_off.slab_bytes == py_off["slab_bytes"]
                for key in ("pos_lut", "edge_embed_w", "norm_edges_w", "norm_edges_b", "w_e_w", "w_e_b", "w_s", "w_out_w", "w_out_b"):
                    assert getattr(c_off, key) == py_off[key]
                    assert py_off[key] % 256 == 0
                for l in range(3):
                    for f_name, _ in _AfmMpnnEncLayerOffsets._fields_:
                        assert getattr(c_off.enc[l], f_name) == py_off["enc"][l][f_name]
                    for f_name, _ in _AfmMpnnDecLayerOffsets._fields_:
                        assert getattr(c_off.dec[l], f_name) == py_off["dec"][l][f_name]

                slab_b = ctypes.c_uint64(0)
                ws_b = ctypes.c_uint64(0)
                assert lib.afm_mpnn_query_sizes(ctypes.byref(cfg), ctypes.byref(slab_b), ctypes.byref(ws_b)) == 0
                assert ws_b.value == jmpnn.compute_mpnn_ws_bytes(bsz, length, k, shared_graph=shared_graph, is_bf16=is_bf16)
                queried = jmpnn.query_mpnn_sizes(
                    bsz, length, k, shared_graph=shared_graph, is_bf16=is_bf16, core_so_path=so_path
                )
                assert queried == {"slab_bytes": int(slab_b.value), "ws_bytes": int(ws_b.value)}


@pytest.mark.parametrize("is_bf16", (False, True))
def test_pack_mpnn_weights_byte_exact_vs_plugin_and_haiku(is_bf16: bool) -> None:
    torch = pytest.importorskip("torch")
    from ariax_formers.plugins import mpnn as plugin_mpnn

    pt_w = _make_pytorch_weight_dict(seed=2026)
    hk_w = _pytorch_to_haiku_nested(pt_w)

    # Build a minimal mock nn.Module holding the exact parameter names.
    class _MockMpnn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for k, arr in pt_w.items():
                parts = k.split(".")
                cur: Any = self
                for seg in parts[:-1]:
                    if not hasattr(cur, seg):
                        setattr(cur, seg, torch.nn.Module())
                    cur = getattr(cur, seg)
                setattr(cur, parts[-1], torch.nn.Parameter(torch.from_numpy(arr.copy()), requires_grad=False))

    mock_model = _MockMpnn()
    slab_pt_plugin, _ = plugin_mpnn.pack_mpnn_slab(mock_model, is_bf16=is_bf16, use_cache=False)
    slab_np_pt, off = jmpnn.pack_mpnn_weights(pt_w, is_bf16=is_bf16, layout="pytorch", return_offsets=True)
    slab_np_hk = jmpnn.pack_mpnn_weights(hk_w, is_bf16=is_bf16, layout="auto")

    plugin_bytes = slab_pt_plugin.numpy().tobytes()
    assert slab_np_pt.dtype == np.uint8
    assert slab_np_pt.tobytes() == plugin_bytes
    assert slab_np_hk.tobytes() == plugin_bytes

    hdr = struct.unpack_from("<IIIIIIIIIIQ", slab_np_pt, 0)
    assert hdr[0] == jmpnn.AFM_MPNN_SLAB_MAGIC0
    assert hdr[1] == jmpnn.AFM_MPNN_SLAB_MAGIC1
    assert hdr[2] == jmpnn.AFM_MPNN_API_VERSION
    assert hdr[3] == (1 if is_bf16 else 0)
    assert hdr[4:9] == (128, 3, 3, 16, 21)
    assert hdr[10] == off["slab_bytes"]

    # Verify L_s row 21 zero sentinel in every decoder layer.
    for l in range(3):
        ls = jmpnn._read_rows_mat_np(slab_np_pt, off["dec"][l]["l_s"], 22, 128, is_bf16=is_bf16)
        assert np.all(ls[21] == 0.0)

    # Validation errors on bad dicts.
    bad_missing = dict(pt_w)
    bad_missing.pop("W_out.bias")
    with pytest.raises(ValueError, match="missing"):
        jmpnn.pack_mpnn_weights(bad_missing)
    bad_nan = dict(pt_w)
    bad_nan["W_e.bias"] = bad_nan["W_e.bias"].copy()
    bad_nan["W_e.bias"][0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        jmpnn.pack_mpnn_weights(bad_nan)
    bad_mix = dict(pt_w)
    bad_mix["W_e.w"] = pt_w["W_e.weight"].T
    with pytest.raises(ValueError, match="Ambiguous"):
        jmpnn.pack_mpnn_weights(bad_mix, layout="auto")


# ---------------------------------------------------------------------------
# 4. Exact numerical parity (<1e-5) vs plugins/mpnn.py + XLA FFI lowering check
# ---------------------------------------------------------------------------

def test_mpnn_numpy_and_fwd_exact_parity_vs_plugins_mpnn() -> None:
    torch = pytest.importorskip("torch")
    from ariax_formers.plugins import mpnn as plugin_mpnn

    pt_w = _make_pytorch_weight_dict(seed=91)
    slab_np = jmpnn.pack_mpnn_weights(pt_w, is_bf16=False)
    slab_t = torch.from_numpy(slab_np.copy())

    length = 16
    bsz = 2
    k = 8
    feat = _make_backbone_np(1, length, seed=11, mask_holes=(3,), chain_split=8)
    cm = np.ones((bsz, length), dtype=np.float32)
    cm[:, 0] = 0.0
    s_true = np.tile(feat["S"], (bsz, 1))
    bias = (0.25 * np.random.default_rng(5).standard_normal((bsz, length, 21))).astype(np.float32)
    temp = np.linspace(0.25, 0.9, length, dtype=np.float32)[None, :].repeat(bsz, axis=0)
    d_order = np.stack([np.arange(length, dtype=np.int32), np.arange(length - 1, -1, -1, dtype=np.int32)], axis=0)

    # 1) Untied JAX_GUMBEL with external Gumbel noise.
    gumbel = np.random.default_rng(17).standard_normal((bsz, length, 21)).astype(np.float32)
    got_j = jmpnn.mpnn_sample_fwd(
        slab_np, feat["X"], feat["mask"], feat["R_idx"], feat["chain_labels"], cm, s_true,
        decoding_order=d_order, bias_per_res=bias, temperature_per_res=temp,
        external_u_or_gumbel=gumbel, k_neighbors=k,
        sample_mode=jmpnn.SampleMode.JAX_GUMBEL, shared_graph=True, use_ffi=False,
    )
    ref_j = plugin_mpnn.mpnn_sample_ref(
        slab_t, torch.from_numpy(feat["X"]), torch.from_numpy(feat["mask"]),
        torch.from_numpy(feat["R_idx"]), torch.from_numpy(feat["chain_labels"]),
        torch.from_numpy(cm), torch.from_numpy(s_true), k_neighbors=k,
        decoding_order=torch.from_numpy(d_order), bias_per_res=torch.from_numpy(bias),
        temperature_per_res=torch.from_numpy(temp), external_u_or_gumbel=torch.from_numpy(gumbel),
        sample_mode=plugin_mpnn.SampleMode.JAX_GUMBEL, shared_graph=True,
    )
    assert np.array_equal(got_j["S"], ref_j["S"].numpy())
    assert np.max(np.abs(got_j["log_probs"] - ref_j["log_probs"].numpy())) < 1e-5
    assert np.max(np.abs(got_j["probs"] - ref_j["probs"].numpy())) < 1e-5

    # 2) Simultaneous tied JAX_GUMBEL with internal Philox4x32-10 & fixed+designed group [0, 1].
    groups = [[0, 1], [4, 5], [7, 15]]
    g_off, g_nod, g_wt, _ = jmpnn.build_tied_csr(d_order[0].tolist(), groups, length=length, divide_by_group_size=True)
    got_t = jmpnn.mpnn_sample_fwd(
        slab_np, feat["X"], feat["mask"], feat["R_idx"], feat["chain_labels"], cm, s_true,
        bias_per_res=bias, temperature_per_res=temp,
        group_offsets=g_off, group_nodes=g_nod, group_weights=g_wt,
        seed=0xDEADBEEFCAFEBABE, rng_offset=3, k_neighbors=k,
        sample_mode=jmpnn.SampleMode.JAX_GUMBEL,
        tie_groups=True, simultaneous_groups=True, shared_graph=True, use_ffi=False,
    )
    ref_t = plugin_mpnn.mpnn_sample_ref(
        slab_t, torch.from_numpy(feat["X"]), torch.from_numpy(feat["mask"]),
        torch.from_numpy(feat["R_idx"]), torch.from_numpy(feat["chain_labels"]),
        torch.from_numpy(cm), torch.from_numpy(s_true), k_neighbors=k,
        bias_per_res=torch.from_numpy(bias), temperature_per_res=torch.from_numpy(temp),
        group_offsets=torch.from_numpy(g_off), group_nodes=torch.from_numpy(g_nod),
        group_weights=torch.from_numpy(g_wt),
        seed=0xDEADBEEFCAFEBABE, rng_offset=3,
        sample_mode=plugin_mpnn.SampleMode.JAX_GUMBEL,
        tie_groups=True, simultaneous_groups=True, shared_graph=True,
    )
    assert np.array_equal(got_t["S"], ref_t["S"].numpy())
    assert np.max(np.abs(got_t["log_probs"] - ref_t["log_probs"].numpy())) < 1e-5
    assert np.max(np.abs(got_t["probs"] - ref_t["probs"].numpy())) < 1e-5
    assert np.array_equal(got_t["S"][:, 0], got_t["S"][:, 1])

    # 3) PROTEIN mode with omit_mask + sequential tied groups.
    omit = np.zeros((bsz, length, 21), dtype=np.uint8)
    omit[:, :, 0] = 1
    omit[:, :, 20] = 1
    got_p = jmpnn.mpnn_sample_fwd(
        slab_np, feat["X"], feat["mask"], feat["R_idx"], feat["chain_labels"], cm, s_true,
        bias_per_res=bias, temperature_per_res=temp, omit_mask=omit,
        group_offsets=g_off, group_nodes=g_nod, group_weights=g_wt,
        seed=12345, k_neighbors=k,
        sample_mode=jmpnn.SampleMode.PROTEIN,
        tie_groups=True, simultaneous_groups=False, shared_graph=True, use_ffi=False,
    )
    ref_p = plugin_mpnn.mpnn_sample_ref(
        slab_t, torch.from_numpy(feat["X"]), torch.from_numpy(feat["mask"]),
        torch.from_numpy(feat["R_idx"]), torch.from_numpy(feat["chain_labels"]),
        torch.from_numpy(cm), torch.from_numpy(s_true), k_neighbors=k,
        bias_per_res=torch.from_numpy(bias), temperature_per_res=torch.from_numpy(temp),
        omit_mask=torch.from_numpy(omit),
        group_offsets=torch.from_numpy(g_off), group_nodes=torch.from_numpy(g_nod),
        group_weights=torch.from_numpy(g_wt),
        seed=12345, sample_mode=plugin_mpnn.SampleMode.PROTEIN,
        tie_groups=True, simultaneous_groups=False, shared_graph=True,
    )
    assert np.array_equal(got_p["S"], ref_p["S"].numpy())
    assert np.max(np.abs(got_p["log_probs"] - ref_p["log_probs"].numpy())) < 1e-5
    assert np.max(np.abs(got_p["probs"] - ref_p["probs"].numpy())) < 1e-5

    # 4) LIGAND mode with unshared graph (G=B=2).
    feat_b2 = _make_backbone_np(bsz, length, seed=29, chain_split=8)
    u_noise = np.random.default_rng(7).uniform(1e-5, 1.0 - 1e-5, size=(bsz, length, 21)).astype(np.float32)
    got_l = jmpnn.mpnn_sample_fwd(
        slab_np, feat_b2["X"], feat_b2["mask"], feat_b2["R_idx"], feat_b2["chain_labels"], cm, feat_b2["S"],
        decoding_order=d_order, bias_per_res=bias, temperature_per_res=temp,
        external_u_or_gumbel=u_noise, k_neighbors=k,
        sample_mode=jmpnn.SampleMode.LIGAND, shared_graph=False, use_ffi=False,
    )
    ref_l = plugin_mpnn.mpnn_sample_ref(
        slab_t, torch.from_numpy(feat_b2["X"]), torch.from_numpy(feat_b2["mask"]),
        torch.from_numpy(feat_b2["R_idx"]), torch.from_numpy(feat_b2["chain_labels"]),
        torch.from_numpy(cm), torch.from_numpy(feat_b2["S"]), k_neighbors=k,
        decoding_order=torch.from_numpy(d_order), bias_per_res=torch.from_numpy(bias),
        temperature_per_res=torch.from_numpy(temp), external_u_or_gumbel=torch.from_numpy(u_noise),
        sample_mode=plugin_mpnn.SampleMode.LIGAND, shared_graph=False,
    )
    assert np.array_equal(got_l["S"], ref_l["S"].numpy())
    assert np.max(np.abs(got_l["log_probs"] - ref_l["log_probs"].numpy())) < 1e-5
    assert np.max(np.abs(got_l["probs"] - ref_l["probs"].numpy())) < 1e-5

    # 5) FAST_BF16 slab parity vs plugins/mpnn.py.
    slab_bf = jmpnn.pack_mpnn_weights(pt_w, is_bf16=True)
    got_bf = jmpnn.mpnn_sample_fwd(
        slab_bf, feat["X"], feat["mask"], feat["R_idx"], feat["chain_labels"], cm, s_true,
        decoding_order=d_order, external_u_or_gumbel=gumbel, k_neighbors=k,
        sample_mode=jmpnn.SampleMode.JAX_GUMBEL, is_bf16=True, shared_graph=True, use_ffi=False,
    )
    ref_bf = plugin_mpnn.mpnn_sample_ref(
        torch.from_numpy(slab_bf.copy()), torch.from_numpy(feat["X"]), torch.from_numpy(feat["mask"]),
        torch.from_numpy(feat["R_idx"]), torch.from_numpy(feat["chain_labels"]),
        torch.from_numpy(cm), torch.from_numpy(s_true), k_neighbors=k,
        decoding_order=torch.from_numpy(d_order), external_u_or_gumbel=torch.from_numpy(gumbel),
        sample_mode=plugin_mpnn.SampleMode.JAX_GUMBEL, is_bf16=True, shared_graph=True,
    )
    assert np.array_equal(got_bf["S"], ref_bf["S"].numpy())
    # BF16 rounding midpoints can differ by 1 BF16 ULP due to NumPy vs ATen FP32 GEMM summation order.
    bf_lp_diff = np.abs(got_bf["log_probs"] - ref_bf["log_probs"].numpy())
    assert float(bf_lp_diff.max()) < 0.02
    assert float(bf_lp_diff.mean()) < 1e-3

    # Verify _f32_to_bf16_u16 matches torch.bfloat16 bit-for-bit on finite/zero/inf values.
    test_vals = np.random.default_rng(123).standard_normal(10000).astype(np.float32)
    test_vals[:4] = np.asarray([0.0, -0.0, np.inf, -np.inf], dtype=np.float32)
    assert np.array_equal(
        jmpnn._f32_to_bf16_u16(test_vals),
        torch.from_numpy(test_vals).bfloat16().view(torch.uint16).numpy(),
    )


def test_mpnn_sample_fwd_ffi_lowering_matches_cpp_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    cpp_src = MPNN_FFI_SRC.read_text(encoding="utf-8")
    m = re.search(r"XLA_FFI_DEFINE_HANDLER_SYMBOL\(\s*afm_jax_mpnn_sample_fwd\b.*?\)\);", cpp_src, re.S)
    assert m is not None
    block = m.group(0)
    cpp_attrs = {
        name: ("i32" if ctype == "int32_t" else "f32")
        for ctype, name in re.findall(r'\.Attr<([^>]+)>\("([^"]+)"\)', block)
    }

    captured: dict[str, Any] = {}

    class _FakeSDS:
        def __init__(self, shape: tuple[int, ...], dtype: Any) -> None:
            self.shape = shape
            self.dtype = dtype

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.int32 = np.int32
    fake_jnp.float32 = np.float32
    fake_jnp.uint8 = np.uint8
    fake_jnp.empty = lambda shape, dtype=np.float32: np.empty(shape, dtype=dtype)
    fake_jnp.asarray = lambda x, dtype=None: np.asarray(x, dtype=dtype)

    def _fake_ffi_call(target: str, out_specs: tuple[_FakeSDS, ...]):
        def _invoke(*args: Any, **attrs: Any):
            captured["target"] = target
            captured["out_specs"] = out_specs
            captured["args"] = args
            captured["attrs"] = attrs
            return tuple(np.zeros(s.shape, dtype=s.dtype) for s in out_specs)
        return _invoke

    fake_ffi = types.ModuleType("jax.ffi")
    fake_ffi.ffi_call = _fake_ffi_call
    fake_jax = types.ModuleType("jax")
    fake_jax.ShapeDtypeStruct = _FakeSDS
    fake_jax.numpy = fake_jnp
    fake_jax.ffi = fake_ffi

    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    monkeypatch.setitem(sys.modules, "jax.ffi", fake_ffi)
    monkeypatch.setattr(jmpnn, "ensure_mpnn_ffi_registered", lambda **_: jmpnn.MPNN_FFI_TARGETS)

    slab_bytes = jmpnn.compute_mpnn_slab_offsets(is_bf16=False)["slab_bytes"]
    slab = np.zeros((slab_bytes,), dtype=np.uint8)
    feat = _make_backbone_np(1, 8, seed=3)
    cm = np.ones((2, 8), dtype=np.float32)
    s_true = np.zeros((2, 8), dtype=np.int32)
    d_order = np.tile(np.arange(8, dtype=np.int32)[None, :], (2, 1))

    out = jmpnn.mpnn_sample_fwd(
        slab, feat["X"], feat["mask"], feat["R_idx"], feat["chain_labels"], cm, s_true,
        decoding_order=d_order, seed=0x1122334455667788, rng_offset=0xAABBCCDDEEFF0011,
        k_neighbors=8, sample_mode=jmpnn.SampleMode.JAX_GUMBEL,
        shared_graph=True, arch_id=120, return_probs=True, return_log_probs=False, use_ffi=True,
    )
    assert captured["target"] == "afm_jax_mpnn_sample_fwd"
    assert len(captured["args"]) == 15
    assert set(captured["attrs"].keys()) == set(cpp_attrs.keys())
    for k, want_t in cpp_attrs.items():
        val = captured["attrs"][k]
        assert isinstance(val, np.int32 if want_t == "i32" else np.float32), f"{k}: {type(val)}"
    assert [s.shape for s in captured["out_specs"]] == [
        (2, 8), (2, 8, 21), (0,),
        (jmpnn.compute_mpnn_ws_bytes(2, 8, 8, shared_graph=True, is_bf16=False),),
    ]
    assert out["probs"] is not None and out["log_probs"] is None and out["sampling_probs"].shape == (2, 8, 20)

    # use_ffi=True must raise when native FFI is unavailable.
    monkeypatch.setattr(jmpnn, "ensure_mpnn_ffi_registered", lambda **_: ())
    with pytest.raises(RuntimeError, match="unavailable"):
        jmpnn.mpnn_sample_fwd(
            slab, feat["X"], feat["mask"], feat["R_idx"], feat["chain_labels"], cm, s_true,
            decoding_order=d_order, k_neighbors=8, use_ffi=True,
        )


def test_mpnn_sample_fwd_input_validation_errors() -> None:
    slab_bytes = jmpnn.compute_mpnn_slab_offsets(is_bf16=False)["slab_bytes"]
    slab = np.zeros((slab_bytes,), dtype=np.uint8)
    feat = _make_backbone_np(1, 6, seed=1)
    cm = np.ones((1, 6), dtype=np.float32)
    d_order = np.arange(6, dtype=np.int32)[None, :]
    with pytest.raises(ValueError, match="arch_id"):
        jmpnn.mpnn_sample_fwd(
            slab, feat["X"], feat["mask"], feat["R_idx"], feat["chain_labels"], cm, feat["S"],
            decoding_order=d_order, arch_id=75, use_ffi=False,
        )
    with pytest.raises(ValueError, match="EXTERNAL_NOISE"):
        jmpnn.mpnn_sample_fwd(
            slab, feat["X"], feat["mask"], feat["R_idx"], feat["chain_labels"], cm, feat["S"],
            decoding_order=d_order, flags=int(jmpnn.MpnnFlags.SHARED_GRAPH | jmpnn.MpnnFlags.EXTERNAL_NOISE),
            use_ffi=False,
        )
    with pytest.raises(ValueError, match="group_offsets"):
        jmpnn.mpnn_sample_fwd(
            slab, feat["X"], feat["mask"], feat["R_idx"], feat["chain_labels"], cm, feat["S"],
            tie_groups=True, use_ffi=False,
        )
    with pytest.raises(ValueError, match="scale"):
        jmpnn.mpnn_sample_fwd(
            slab, feat["X"], feat["mask"], feat["R_idx"], feat["chain_labels"], cm, feat["S"],
            decoding_order=d_order, scale=0.0, use_ffi=False,
        )


# ---------------------------------------------------------------------------
# 5. JAX Pairformer D_tri <= 64 backward-eligibility lift
# ---------------------------------------------------------------------------

def test_pairformer_ops_d_tri_64_bwd_lift_matches_engine() -> None:
    eng_src = (csrc_root() / "core" / "engine" / "pairformer_engine.cpp").read_text(encoding="utf-8")
    assert "cfg.D_tri <= 64u && cfg.H_tri <= 16u" in eng_src

    def _sizes(cz: int, h_tri: int, d_tri: int, op_flags: int = pf_ops.AFM_PF_OP_TRANS_SWIGLU) -> dict[str, int]:
        return pf_ops._compute_pairformer_sizes_analytical({
            "arch_id": 120,
            "model_kind": pf_ops.AFM_PF_MODEL_AF3,
            "op_flags": op_flags,
            "num_blocks": 2,
            "L": 64,
            "C_z": cz,
            "C_z_mid": cz,
            "H_tri": h_tri,
            "D_tri": d_tri,
            "trans_factor": 4,
        })

    # D_tri=32 and D_tri=64 with H_tri<=16 are backward-eligible.
    s_d32 = _sizes(128, 4, 32)
    s_d64_h4 = _sizes(256, 4, 64)
    s_d64_h8 = _sizes(512, 8, 64)
    s_h16 = _sizes(512, 16, 32)
    assert s_d32["bwd_tape_bytes"] > 0 and s_d32["bwd_scratch_bytes"] > 0
    assert s_d64_h4["bwd_tape_bytes"] > 0 and s_d64_h4["bwd_scratch_bytes"] > 0
    assert s_d64_h8["bwd_tape_bytes"] > 0 and s_d64_h8["bwd_scratch_bytes"] > 0
    assert s_h16["bwd_tape_bytes"] > 0 and s_h16["bwd_scratch_bytes"] > 0

    # D_tri > 64 or H_tri > 16 remain ineligible.
    s_d128 = _sizes(512, 4, 128)
    s_h20 = _sizes(640, 20, 32)
    assert s_d128["bwd_tape_bytes"] == 0 and s_d128["bwd_scratch_bytes"] == 0
    assert s_h20["bwd_tape_bytes"] == 0 and s_h20["bwd_scratch_bytes"] == 0

    # skip_triattn=True stays backward-eligible.
    s_skip = _sizes(128, 0, 0, pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SKIP_TRIATTN)
    assert s_skip["bwd_tape_bytes"] > 0 and s_skip["bwd_scratch_bytes"] > 0
