# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU unit tests for Track W16-C1:
  - W8A16 C-ABI (afm_w8_v1.h) LP64 static_asserts & C99/C11/C++20 -Werror checks
  - Precision firewall & host-reference quantize/dequantize/SwiGLU-GEMM parity
    (INT8 group-128 & FP8 E4M3FN group-32 UE8M0/BF16, zero-group, non-finite reject)
  - Streaming esm_s_combine equivalence & bridge hook
  - AFM_ESMC_RESIDENCY=staged park/reload/restore lifecycle & state_dict integrity
  - Padded PLM key_mask_u8 routing (incl. first-call load & transformers 5.x OHS)
  - slab_disk_cache.py W8 v1 namespace isolation vs Schema 1
  - Zero eager torch/jax/numpy imports
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest

from ariax_formers.core import slab_disk_cache as sdc
from ariax_formers.plugins import esmc as esmc_plugin

REPO_ROOT = Path(__file__).resolve().parent.parent

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    F = None
    HAS_TORCH = False

HAS_CLANG = shutil.which("clang") is not None and shutil.which("clang++") is not None

AFM_W8_VERSION = 1
AFM_W8_FMT_INT8_G128 = 1
AFM_W8_FMT_E4M3_G32 = 2
AFM_W8_SCALE_BF16 = 0
AFM_W8_SCALE_UE8M0 = 1
AFM_W8_ROLE_ESMC_QKV = 1
AFM_W8_ROLE_ESMC_FFN_UP = 3
AFM_W8_ROLE_DIFF_FFN_UP = 7

AFM_W8_OK = 0
AFM_W8_ERR_INVALID_ARG = 1
AFM_W8_ERR_UNSUPPORTED_ARCH = 2
AFM_W8_ERR_NONFINITE_SCALE = 7
AFM_W8_ERR_PRECISION_FIREWALL = 8

AFM_W8_FLAG_FAST_MODE = 1 << 0
AFM_W8_FLAG_OPT_IN = 1 << 1
AFM_W8_FLAG_REQUIRES_GRAD = 1 << 2
AFM_W8_FLAG_SWIGLU = 1 << 3
AFM_W8_FLAG_HAS_BIAS = 1 << 4
AFM_W8_FLAG_OUT_FP32 = 1 << 5
AFM_W8_FLAG_X_IN_FP32 = 1 << 6


class AfmW8RowV1(ctypes.Structure):
    _fields_ = [
        ("out_features", ctypes.c_uint32),
        ("in_features", ctypes.c_uint32),
        ("padded_in", ctypes.c_uint32),
        ("n_groups", ctypes.c_uint32),
        ("weight_off", ctypes.c_uint64),
        ("scale_off", ctypes.c_uint64),
        ("bias_off", ctypes.c_uint64),
        ("weight_bytes", ctypes.c_uint64),
        ("scale_bytes", ctypes.c_uint64),
        ("role", ctypes.c_uint32),
        ("scale_dtype", ctypes.c_uint8),
        ("has_bias", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


class AfmW8PlanV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("format", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("m_tokens", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("slab_bytes", ctypes.c_uint64),
        ("x_or_src_w", ctypes.c_void_p),
        ("out_ptr", ctypes.c_void_p),
        ("slab_ptr", ctypes.c_void_p),
        ("row_desc", ctypes.POINTER(AfmW8RowV1)),
    ]


def _build_w8_host_lib(tmp_path: Path) -> ctypes.CDLL:
    wrapper_cpp = tmp_path / "w8_host_test_wrap.cpp"
    wrapper_cpp.write_text(
        """
#include "csrc/core/abi/afm_w8_v1.h"
#include "csrc/core/engine/w8_v1.hpp"

extern "C" {
int32_t test_w8_quantize_host(
    const AfmW8PlanV1* plan,
    const float* src_w,
    const float* src_bias_opt,
    uint8_t* dst_slab,
    uint64_t dst_slab_bytes) {
  return ariax_formers::w8::w8_quantize_host(plan, src_w, src_bias_opt, dst_slab, dst_slab_bytes);
}

int32_t test_w8_fwd_host_ref(
    const AfmW8PlanV1* plan,
    const float* x_in,
    const uint8_t* src_slab,
    uint64_t src_slab_bytes,
    float* out_f32) {
  return ariax_formers::w8::w8_fwd_host_ref(plan, x_in, src_slab, src_slab_bytes, out_f32);
}

uint8_t test_amax_to_ue8m0(float amax, float* out_inv_scale) {
  return ariax_formers::w8::amax_to_ue8m0(amax, out_inv_scale);
}

float test_ue8m0_to_f32(uint8_t e) {
  return ariax_formers::w8::ue8m0_to_f32(e);
}
}
""",
        encoding="utf-8",
    )
    so_ext = ".dylib" if sys.platform == "darwin" else ".so"
    out_so = tmp_path / f"libafm_w8_host_test{so_ext}"
    cmd = [
        "clang++",
        "-std=c++20",
        "-O2",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{REPO_ROOT}",
        str(REPO_ROOT / "csrc/core/core/afm_w8_api.cpp"),
        str(REPO_ROOT / "csrc/core/engine/w8_v1.cpp"),
        str(wrapper_cpp),
        "-o",
        str(out_so),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"clang++ failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lib = ctypes.CDLL(str(out_so))
    lib.afm_core_w8_query_v1.argtypes = [ctypes.POINTER(AfmW8PlanV1)]
    lib.afm_core_w8_query_v1.restype = ctypes.c_int32
    lib.afm_core_w8_pack_v1.argtypes = [ctypes.POINTER(AfmW8PlanV1), ctypes.c_void_p]
    lib.afm_core_w8_pack_v1.restype = ctypes.c_int32
    lib.afm_core_w8_fwd_v1.argtypes = [ctypes.POINTER(AfmW8PlanV1), ctypes.c_void_p]
    lib.afm_core_w8_fwd_v1.restype = ctypes.c_int32
    lib.test_w8_quantize_host.argtypes = [
        ctypes.POINTER(AfmW8PlanV1),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.test_w8_quantize_host.restype = ctypes.c_int32
    lib.test_w8_fwd_host_ref.argtypes = [
        ctypes.POINTER(AfmW8PlanV1),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    lib.test_w8_fwd_host_ref.restype = ctypes.c_int32
    lib.test_amax_to_ue8m0.argtypes = [ctypes.c_float, ctypes.POINTER(ctypes.c_float)]
    lib.test_amax_to_ue8m0.restype = ctypes.c_uint8
    lib.test_ue8m0_to_f32.argtypes = [ctypes.c_uint8]
    lib.test_ue8m0_to_f32.restype = ctypes.c_float
    return lib


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if float(np.max(np.abs(af - bf))) == 0.0 else 0.0
    return float(np.dot(af, bf) / denom)


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# 1. C99/C11/C++20 ABI static assertions, license headers & source invariants
# ---------------------------------------------------------------------------


def test_w8_ctypes_struct_layout_and_spdx_headers():
    assert ctypes.sizeof(AfmW8RowV1) == 64
    assert ctypes.alignment(AfmW8RowV1) == 8
    assert AfmW8RowV1.weight_off.offset == 16
    assert AfmW8RowV1.scale_off.offset == 24
    assert AfmW8RowV1.bias_off.offset == 32
    assert AfmW8RowV1.role.offset == 56
    assert AfmW8RowV1.scale_dtype.offset == 60

    assert ctypes.sizeof(AfmW8PlanV1) == 64
    assert ctypes.alignment(AfmW8PlanV1) == 8
    assert AfmW8PlanV1.slab_bytes.offset == 24
    assert AfmW8PlanV1.x_or_src_w.offset == 32
    assert AfmW8PlanV1.out_ptr.offset == 40
    assert AfmW8PlanV1.slab_ptr.offset == 48
    assert AfmW8PlanV1.row_desc.offset == 56

    new_files = [
        REPO_ROOT / "csrc/core/abi/afm_w8_v1.h",
        REPO_ROOT / "csrc/core/core/afm_w8_api.cpp",
        REPO_ROOT / "csrc/core/engine/w8_v1.hpp",
        REPO_ROOT / "csrc/core/engine/w8_v1.cpp",
        REPO_ROOT / "csrc/core/kernels/common/w8a16_dequant_gemm.cuh",
        REPO_ROOT / "csrc/core/kernels/common/w8a16_dequant_gemm_tu.cu",
        REPO_ROOT / "tests/test_w16c1_w8a16_esmc_cpu.py",
    ]
    for p in new_files:
        head = "\n".join(p.read_text(encoding="utf-8").splitlines()[:3])
        assert "Copyright (c) 2026 Ariax Bio, LLC. All rights reserved." in head, p
        assert "SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2" in head, p

    tu_text = (REPO_ROOT / "csrc/core/kernels/common/w8a16_dequant_gemm_tu.cu").read_text(encoding="utf-8")
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in tu_text
    assert not any("cuda_fp8.h" in line and "#include" in line for line in tu_text.splitlines())
    assert "w8a16_gemm_swiglu_kernel" in tu_text
    assert "w8a16_gemm_linear_kernel" in tu_text


@pytest.mark.skipif(not HAS_CLANG, reason="clang/clang++ not available")
def test_c99_c11_cxx20_werror_syntax_checks():
    checks = [
        ["clang", "-std=c99", "-Wall", "-Wextra", "-Werror", "-x", "c-header", "-fsyntax-only", "csrc/core/abi/afm_w8_v1.h"],
        ["clang", "-std=c11", "-Wall", "-Wextra", "-Werror", "-x", "c-header", "-fsyntax-only", "csrc/core/abi/afm_w8_v1.h"],
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-x", "c++-header", "-fsyntax-only", "csrc/core/abi/afm_w8_v1.h"],
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "csrc/core/core/afm_w8_api.cpp"],
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-x", "c++-header", "-fsyntax-only", "csrc/core/engine/w8_v1.hpp"],
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "csrc/core/engine/w8_v1.cpp"],
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-x", "c++-header", "-fsyntax-only", "csrc/core/engine/esmc_engine.hpp"],
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "csrc/core/engine/esmc_engine.cpp"],
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-x", "c++-header", "-fsyntax-only", "csrc/core/kernels/common/w8a16_dequant_gemm.cuh"],
        ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-x", "c++-header", "-fsyntax-only", "csrc/core/kernels/common/esmc_transformer.cuh"],
    ]
    for cmd in checks:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Failed {cmd}:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Compiled C++ W8A16 ABI, firewall, quantization & SwiGLU parity tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CLANG, reason="clang++ not available")
def test_w8_cabi_query_firewall_and_quantize_parity(tmp_path: Path):
    lib = _build_w8_host_lib(tmp_path)
    rng = np.random.default_rng(20261229)

    # Precision firewall checks
    row = AfmW8RowV1(out_features=64, in_features=193, role=AFM_W8_ROLE_ESMC_QKV, scale_dtype=AFM_W8_SCALE_BF16)
    plan = AfmW8PlanV1(
        struct_bytes=ctypes.sizeof(AfmW8PlanV1),
        api_version=AFM_W8_VERSION,
        format=AFM_W8_FMT_INT8_G128,
        flags=AFM_W8_FLAG_FAST_MODE | AFM_W8_FLAG_OPT_IN,
        m_tokens=4,
        arch_id=120,
        row_desc=ctypes.pointer(row),
    )
    assert lib.afm_core_w8_query_v1(ctypes.byref(plan)) == AFM_W8_OK
    assert row.padded_in == 256
    assert row.n_groups == 2
    assert row.weight_off == 0
    assert row.scale_off % 256 == 0
    assert row.weight_bytes == 64 * 256
    assert row.scale_bytes == 64 * 2 * 2
    assert plan.slab_bytes % 256 == 0

    slab = np.zeros(plan.slab_bytes, dtype=np.uint8)
    w_src = rng.standard_normal((64, 193), dtype=np.float32) * 0.05
    x_in = rng.standard_normal((4, 193), dtype=np.float32)
    out = np.zeros((4, 64), dtype=np.float32)

    # Reject missing FAST_MODE, missing OPT_IN, or REQUIRES_GRAD
    for bad_flags in (
        0,
        AFM_W8_FLAG_FAST_MODE,
        AFM_W8_FLAG_OPT_IN,
        AFM_W8_FLAG_FAST_MODE | AFM_W8_FLAG_OPT_IN | AFM_W8_FLAG_REQUIRES_GRAD,
    ):
        plan.flags = bad_flags
        assert (
            lib.test_w8_quantize_host(ctypes.byref(plan), w_src.ctypes.data, None, slab.ctypes.data, plan.slab_bytes)
            == AFM_W8_ERR_PRECISION_FIREWALL
        )
        assert (
            lib.test_w8_fwd_host_ref(ctypes.byref(plan), x_in.ctypes.data, slab.ctypes.data, plan.slab_bytes, out.ctypes.data)
            == AFM_W8_ERR_PRECISION_FIREWALL
        )
    # Reject REQUIRES_GRAD even in query
    plan.flags = AFM_W8_FLAG_FAST_MODE | AFM_W8_FLAG_OPT_IN | AFM_W8_FLAG_REQUIRES_GRAD
    assert lib.afm_core_w8_query_v1(ctypes.byref(plan)) == AFM_W8_ERR_PRECISION_FIREWALL

    # Reject INT8_G128 + UE8M0
    row_bad = AfmW8RowV1(out_features=32, in_features=128, scale_dtype=AFM_W8_SCALE_UE8M0)
    plan_bad = AfmW8PlanV1(
        struct_bytes=ctypes.sizeof(AfmW8PlanV1),
        api_version=AFM_W8_VERSION,
        format=AFM_W8_FMT_INT8_G128,
        flags=AFM_W8_FLAG_FAST_MODE | AFM_W8_FLAG_OPT_IN,
        arch_id=120,
        row_desc=ctypes.pointer(row_bad),
    )
    assert lib.afm_core_w8_query_v1(ctypes.byref(plan_bad)) == AFM_W8_ERR_INVALID_ARG

    # Valid INT8_G128 linear quantize + zero-group + zero-padding check
    plan.flags = AFM_W8_FLAG_FAST_MODE | AFM_W8_FLAG_OPT_IN
    w_src[0, :128] = 0.0  # force an all-zero group
    assert (
        lib.test_w8_quantize_host(ctypes.byref(plan), w_src.ctypes.data, None, slab.ctypes.data, plan.slab_bytes)
        == AFM_W8_OK
    )
    q_mat = slab[row.weight_off : row.weight_off + row.weight_bytes].view(np.int8).reshape(64, 256)
    assert np.all(q_mat[:, 193:] == 0)  # zero-padded cols
    assert np.all(q_mat[0, :128] == 0)
    s0_bf16 = int(slab[row.scale_off : row.scale_off + 2].view(np.uint16)[0])
    s0_f32 = np.uint32(s0_bf16 << 16).view(np.float32).item()
    assert s0_f32 == 1.0  # zero group -> 1.0

    assert (
        lib.test_w8_fwd_host_ref(ctypes.byref(plan), x_in.ctypes.data, slab.ctypes.data, plan.slab_bytes, out.ctypes.data)
        == AFM_W8_OK
    )
    ref = x_in @ w_src.T
    assert _cos_sim(out, ref) >= 0.999

    # Non-finite weight rejected with AFM_W8_ERR_NONFINITE_SCALE
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        w_nan = w_src.copy()
        w_nan[3, 17] = bad_val
        assert (
            lib.test_w8_quantize_host(ctypes.byref(plan), w_nan.ctypes.data, None, slab.ctypes.data, plan.slab_bytes)
            == AFM_W8_ERR_NONFINITE_SCALE
        )

    # Corrupt stored BF16 scale with NaN rejected on fwd
    slab_bad_scale = slab.copy()
    slab_bad_scale[row.scale_off : row.scale_off + 2].view(np.uint16)[0] = 0x7FC0
    assert (
        lib.test_w8_fwd_host_ref(
            ctypes.byref(plan), x_in.ctypes.data, slab_bad_scale.ctypes.data, plan.slab_bytes, out.ctypes.data
        )
        == AFM_W8_ERR_NONFINITE_SCALE
    )

    # Also check E4M3_G32 + UE8M0 linear GEMM cos >= 0.999
    r_e4l = AfmW8RowV1(out_features=64, in_features=160, role=AFM_W8_ROLE_ESMC_QKV, scale_dtype=AFM_W8_SCALE_UE8M0)
    p_e4l = AfmW8PlanV1(
        struct_bytes=ctypes.sizeof(AfmW8PlanV1),
        api_version=AFM_W8_VERSION,
        format=AFM_W8_FMT_E4M3_G32,
        flags=AFM_W8_FLAG_FAST_MODE | AFM_W8_FLAG_OPT_IN,
        m_tokens=5,
        arch_id=120,
        row_desc=ctypes.pointer(r_e4l),
    )
    assert lib.afm_core_w8_query_v1(ctypes.byref(p_e4l)) == AFM_W8_OK
    sl_e4l = np.zeros(p_e4l.slab_bytes, dtype=np.uint8)
    w_e4l = rng.standard_normal((64, 160), dtype=np.float32) * 0.08
    x_e4l = rng.standard_normal((5, 160), dtype=np.float32)
    o_e4l = np.zeros((5, 64), dtype=np.float32)
    assert lib.test_w8_quantize_host(ctypes.byref(p_e4l), w_e4l.ctypes.data, None, sl_e4l.ctypes.data, p_e4l.slab_bytes) == AFM_W8_OK
    assert lib.test_w8_fwd_host_ref(ctypes.byref(p_e4l), x_e4l.ctypes.data, sl_e4l.ctypes.data, p_e4l.slab_bytes, o_e4l.ctypes.data) == AFM_W8_OK
    assert _cos_sim(o_e4l, x_e4l @ w_e4l.T) >= 0.999

    # E4M3_G32 + UE8M0 exact 1.03125 B/weight + SwiGLU + bias parity
    for fmt, gsz, s_dt, role, h_dim, k_dim, min_cos in (
        (AFM_W8_FMT_E4M3_G32, 32, AFM_W8_SCALE_UE8M0, AFM_W8_ROLE_ESMC_FFN_UP, 32, 160, 0.998),
        (AFM_W8_FMT_E4M3_G32, 32, AFM_W8_SCALE_BF16, AFM_W8_ROLE_DIFF_FFN_UP, 24, 97, 0.999),
        (AFM_W8_FMT_INT8_G128, 128, AFM_W8_SCALE_BF16, AFM_W8_ROLE_ESMC_FFN_UP, 16, 256, 0.999),
    ):
        r_sw = AfmW8RowV1(
            out_features=2 * h_dim,
            in_features=k_dim,
            role=role,
            scale_dtype=s_dt,
            has_bias=1,
        )
        p_sw = AfmW8PlanV1(
            struct_bytes=ctypes.sizeof(AfmW8PlanV1),
            api_version=AFM_W8_VERSION,
            format=fmt,
            flags=AFM_W8_FLAG_FAST_MODE | AFM_W8_FLAG_OPT_IN | AFM_W8_FLAG_SWIGLU | AFM_W8_FLAG_HAS_BIAS,
            m_tokens=5,
            arch_id=120,
            row_desc=ctypes.pointer(r_sw),
        )
        assert lib.afm_core_w8_query_v1(ctypes.byref(p_sw)) == AFM_W8_OK
        if fmt == AFM_W8_FMT_E4M3_G32 and s_dt == AFM_W8_SCALE_UE8M0 and k_dim % gsz == 0:
            raw_b_per_w = (r_sw.weight_bytes + r_sw.scale_bytes) / float(2 * h_dim * k_dim)
            assert abs(raw_b_per_w - 1.03125) < 1e-12
        sl_sw = np.zeros(p_sw.slab_bytes, dtype=np.uint8)
        w_sw = rng.standard_normal((2 * h_dim, k_dim), dtype=np.float32) * 0.08
        b_sw = rng.standard_normal((2 * h_dim,), dtype=np.float32) * 0.05
        x_sw = rng.standard_normal((5, k_dim), dtype=np.float32)
        o_sw = np.zeros((5, h_dim), dtype=np.float32)
        assert (
            lib.test_w8_quantize_host(
                ctypes.byref(p_sw), w_sw.ctypes.data, b_sw.ctypes.data, sl_sw.ctypes.data, p_sw.slab_bytes
            )
            == AFM_W8_OK
        )
        if fmt == AFM_W8_FMT_E4M3_G32 and s_dt == AFM_W8_SCALE_UE8M0:
            sl_bad = sl_sw.copy()
            sl_bad[r_sw.scale_off] = 255  # NaN UE8M0 exponent
            assert (
                lib.test_w8_fwd_host_ref(
                    ctypes.byref(p_sw), x_sw.ctypes.data, sl_bad.ctypes.data, p_sw.slab_bytes, o_sw.ctypes.data
                )
                == AFM_W8_ERR_NONFINITE_SCALE
            )
        assert (
            lib.test_w8_fwd_host_ref(
                ctypes.byref(p_sw), x_sw.ctypes.data, sl_sw.ctypes.data, p_sw.slab_bytes, o_sw.ctypes.data
            )
            == AFM_W8_OK
        )
        lin = x_sw @ w_sw.T + b_sw
        ref_sw = _silu_np(lin[:, :h_dim]) * lin[:, h_dim:]
        assert _cos_sim(o_sw, ref_sw) >= min_cos

    # UE8M0 boundary exponents: max finite float (exp=247), UE8M0 254 (2^127), inf guard, subnormal (exp=1)
    inv_s = ctypes.c_float(0.0)
    e_hi = lib.test_amax_to_ue8m0(ctypes.c_float(3.0e38), ctypes.byref(inv_s))
    assert e_hi == 247
    assert math.isclose(inv_s.value, 2.0**-120, rel_tol=1e-6)
    assert math.isclose(lib.test_ue8m0_to_f32(254), 2.0**127, rel_tol=1e-6)
    e_inf = lib.test_amax_to_ue8m0(ctypes.c_float(float("inf")), ctypes.byref(inv_s))
    assert e_inf == 127 and inv_s.value == 0.0
    e_min = lib.test_amax_to_ue8m0(ctypes.c_float(1e-39), ctypes.byref(inv_s))
    assert e_min == 1
    assert math.isclose(lib.test_ue8m0_to_f32(e_min), 2.0**-126, rel_tol=1e-6)
    e_zero = lib.test_amax_to_ue8m0(ctypes.c_float(0.0), ctypes.byref(inv_s))
    assert e_zero == 127
    assert lib.test_ue8m0_to_f32(e_zero) == 1.0
    assert inv_s.value == 0.0

    # Non-CUDA host build returns UNSUPPORTED_ARCH on runtime pack/fwd
    plan.out_ptr = ctypes.c_void_p(out.ctypes.data)
    plan.x_or_src_w = ctypes.c_void_p(x_in.ctypes.data)
    slab_aligned = np.zeros(plan.slab_bytes + 256, dtype=np.uint8)
    rem = slab_aligned.ctypes.data % 256
    base = slab_aligned.ctypes.data + (0 if rem == 0 else 256 - rem)
    plan.slab_ptr = ctypes.c_void_p(base)
    assert lib.afm_core_w8_fwd_v1(ctypes.byref(plan), None) == AFM_W8_ERR_UNSUPPORTED_ARCH


# ---------------------------------------------------------------------------
# 3. Streaming esm_s_combine equivalence, precision firewall & staged residency
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_streaming_combine_equivalence_and_esmc_stack_op_hook(monkeypatch):
    torch.manual_seed(0)
    n_layers, bsz, seq_len, d_model = 8, 2, 11, 64
    hiddens = torch.randn((n_layers + 1, bsz, seq_len, d_model), dtype=torch.float32)
    weights = torch.softmax(torch.randn((n_layers + 1,), dtype=torch.float32), dim=0)

    # Materialized reference
    ref = (hiddens * weights.view(-1, 1, 1, 1)).sum(dim=0)

    # Streaming accumulator (mirrors esmc_res_scale_preln_kernel exact init + fma loop)
    acc = torch.empty((bsz, seq_len, d_model), dtype=torch.float32)
    for l_idx in range(n_layers + 1):
        if l_idx == 0:
            acc = hiddens[l_idx] * weights[l_idx]
        else:
            acc = torch.addcmul(acc, hiddens[l_idx], weights[l_idx])
    max_abs = float((acc - ref).abs().max().item())
    assert max_abs <= 1e-5

    # Test _run_esmc_stack_op streaming hook with fake ext & fallback path
    spec = esmc_plugin.EsmcStandaloneSpec(
        kind="esmc",
        n_total_layers=n_layers,
        prefix_blocks=0,
        n_native_layers=n_layers,
        d_model=d_model,
        n_heads=1,
        head_dim=64,
        ff_hidden=128,
        residue_scaling_factor=1.0,
        rope_base=10000.0,
        ln_eps=1e-5,
        attn_ln_has_bias=False,
        ffn_ln_has_bias=False,
        has_final_norm=True,
        return_style="quad",
        op_flags=0,
    )
    x = hiddens[0]
    slab = torch.zeros((256,), dtype=torch.uint8)
    called = {"combine": False, "fallback_collect": None}

    def _fake_comb(x_in, *_args):
        called["combine"] = True
        return hiddens[-1], acc

    fake_ext = types.SimpleNamespace(afm_torch_esmc_fwd_combine=_fake_comb)
    monkeypatch.setattr("ariax_formers.torch.build.get_loaded_torch_ext", lambda: fake_ext)
    monkeypatch.setattr(esmc_plugin, "_get_workspace", lambda _dev: torch.zeros((1,), dtype=torch.uint8))
    x_out, comb_out = esmc_plugin._run_esmc_stack_op(
        x, None, slab, spec, collect_all=False, save_for_bwd=False, x_out_is_fp32=True, combine_weights=weights
    )
    assert called["combine"] is True
    assert float((comb_out - ref).abs().max().item()) <= 1e-5
    assert torch.equal(x_out, hiddens[-1])

    # Fallback path when bridge doesn't yet expose afm_torch_esmc_fwd_combine
    monkeypatch.setattr("ariax_formers.torch.build.get_loaded_torch_ext", lambda: None)

    def _fake_esmc_fwd(x_in, sid, sl, ws, nl, nh, ff, fp8, sk, collect_all, *_rest):
        called["fallback_collect"] = bool(collect_all)
        return hiddens[-1], hiddens, torch.empty((0,))

    monkeypatch.setattr(torch.ops.ariax_formers, "esmc_fwd", _fake_esmc_fwd)
    _x2, comb_fb = esmc_plugin._run_esmc_stack_op(
        x, None, slab, spec, collect_all=False, save_for_bwd=False, x_out_is_fp32=True, combine_weights=weights
    )
    assert called["fallback_collect"] is True
    assert float((comb_fb - ref).abs().max().item()) <= 1e-5


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_w8_precision_firewall_and_staged_residency_lifecycle(monkeypatch):
    spec_big = esmc_plugin.EsmcStandaloneSpec(
        kind="hf_esmc_model",
        n_total_layers=80,
        prefix_blocks=0,
        n_native_layers=80,
        d_model=2560,
        n_heads=40,
        head_dim=64,
        ff_hidden=6912,
        residue_scaling_factor=math.sqrt(80.0 / 36.0),
        rope_base=10000.0,
        ln_eps=1e-5,
        attn_ln_has_bias=False,
        ffn_ln_has_bias=False,
        has_final_norm=True,
        return_style="hf_esmc_base",
        op_flags=0,
    )
    cpu = torch.device("cpu")

    # Precision firewall matrix
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("AFM_W8", raising=False)
    assert esmc_plugin._esmc_w8_enabled() is False

    monkeypatch.setenv("AFM_PRECISION", "exact")
    monkeypatch.setenv("AFM_W8", "esmc")
    assert esmc_plugin._esmc_w8_enabled() is False

    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.delenv("AFM_W8", raising=False)
    assert esmc_plugin._esmc_w8_enabled() is False

    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.setenv("AFM_W8", "diff")
    assert esmc_plugin._esmc_w8_enabled() is False

    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.setenv("AFM_W8", "esmc")
    assert esmc_plugin._esmc_w8_enabled() is True
    assert esmc_plugin._esmc_w8_enabled(any_req_grad=True) is False
    assert esmc_plugin._esmc_w8_enabled(grad_active=True) is False

    monkeypatch.setenv("AFM_W8_FORMAT", "e4m0")
    with pytest.raises(ValueError, match="Sub-8-bit"):
        esmc_plugin._esmc_w8_format_name()
    monkeypatch.setenv("AFM_W8_FORMAT", "e4m3_g32")
    assert esmc_plugin._esmc_w8_format_name() == "e4m3_g32"

    # Residency mode resolution
    monkeypatch.delenv("AFM_ESMC_RESIDENCY", raising=False)
    assert esmc_plugin._resolve_esmc_residency_mode(spec_big, cpu, free_vram_bytes=30 * (1 << 30)) == "staged"
    assert esmc_plugin._resolve_esmc_residency_mode(spec_big, cpu, free_vram_bytes=48 * (1 << 30)) == "resident"
    assert esmc_plugin._resolve_esmc_residency_mode(spec_big, cpu, any_req_grad=True, free_vram_bytes=16 * (1 << 30)) == "resident"
    monkeypatch.setenv("AFM_ESMC_RESIDENCY", "staged")
    assert esmc_plugin._resolve_esmc_residency_mode(spec_big, cpu, free_vram_bytes=80 * (1 << 30)) == "staged"
    assert esmc_plugin._resolve_esmc_residency_mode(spec_big, cpu, grad_active=True, free_vram_bytes=16 * (1 << 30)) == "resident"
    monkeypatch.setenv("AFM_ESMC_RESIDENCY", "resident")
    assert esmc_plugin._resolve_esmc_residency_mode(spec_big, cpu, free_vram_bytes=16 * (1 << 30)) == "resident"

    # Park / reload / state_dict integrity / restore lifecycle (both BF16 & W8-staged)
    for w8_flag, w8_fmt in ((False, "bf16"), (True, "e4m3_g32")):
        mod = nn.Sequential(nn.Linear(64, 64, bias=False), nn.LayerNorm(64))
        for p in mod.parameters():
            p.requires_grad_(False)
        orig_sd = {k: v.detach().clone() for k, v in mod.state_dict().items()}
        slab = torch.randint(0, 255, (4096,), dtype=torch.uint8)

        esmc_plugin._stage_esmc_module_for_residency(
            mod, spec_big, cpu, slab=slab, offs=None, w8_enabled=w8_flag, w8_format=w8_fmt, host_orig_params=orig_sd
        )
        freed = esmc_plugin._park_esmc_staged_slab(mod)
        assert freed == 4096
        assert all(int(p.numel()) == 0 for p in mod.parameters())
        stats_parked = esmc_plugin.esmc_residency_stats(mod)
        assert stats_parked["parked"] is True
        assert stats_parked["parked_bytes"] == 4096
        assert stats_parked["parks"] == 1
        assert stats_parked["reloads"] == 0
        assert stats_parked["w8_enabled"] is w8_flag
        assert stats_parked["peak_embed_gib"] > 0.0

        # state_dict() MUST remain bit-identical while parked (and when W8-staged)!
        parked_sd = mod.state_dict()
        for k, v in orig_sd.items():
            assert torch.equal(parked_sd[k], v), f"state_dict mismatch for {k} (w8={w8_flag})"

        # Reload restores slab and increments counter
        reloaded = esmc_plugin._reload_esmc_staged_slab(mod)
        assert reloaded is not None and torch.equal(reloaded, slab)
        stats_reloaded = esmc_plugin.esmc_residency_stats(mod)
        assert stats_reloaded["parked"] is False
        assert stats_reloaded["parked_bytes"] == 0
        assert stats_reloaded["reloads"] == 1

        # Restore returns exact standalone params
        restored_n = esmc_plugin._restore_esmc_staged_params(mod)
        assert restored_n == len(orig_sd)
        for k, v in orig_sd.items():
            assert torch.equal(mod.state_dict()[k], v)

    # Refuse W8 staging if any param has requires_grad=True
    mod_grad = nn.Linear(64, 64, bias=False)
    with pytest.raises(RuntimeError, match="requires_grad"):
        esmc_plugin._stage_esmc_module_for_residency(
            mod_grad, spec_big, cpu, slab=torch.zeros((256,), dtype=torch.uint8), w8_enabled=True, w8_format="e4m3_g32"
        )


# ---------------------------------------------------------------------------
# 4. Padded PLM key_mask_u8 routing + transformers 5.x output_hidden_states
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_key_mask_u8_first_call_load_and_tf5_output_hidden_states(monkeypatch):
    # Verify _esmc_key_mask_u8_supported loads extension on first CUDA call
    fake_ext = types.SimpleNamespace(afm_torch_esmc_capabilities=lambda: 1)
    monkeypatch.setattr("ariax_formers.torch.build.get_loaded_torch_ext", lambda: None)
    monkeypatch.setattr("ariax_formers.torch.build.load_torch_ext", lambda allow_build=False: fake_ext)
    assert esmc_plugin._esmc_key_mask_u8_supported(torch.device("cuda", 0)) is True

    # Build minimal synthetic HF EsmEncoder (esm2_hf) with dormant transformers 5.x OutputRecorder hook
    class _FakeSelfAttn(nn.Module):
        def __init__(self, d: int = 64, h: int = 1):
            super().__init__()
            self.num_attention_heads = h
            self.position_embedding_type = "rotary"
            self.rotary_embeddings = nn.Identity()
            self.LayerNorm = nn.LayerNorm(d)
            self.query = nn.Linear(d, d)
            self.key = nn.Linear(d, d)
            self.value = nn.Linear(d, d)

    class _FakeAttnOut(nn.Module):
        def __init__(self, d: int = 64):
            super().__init__()
            self.dense = nn.Linear(d, d)

    class _FakeAttn(nn.Module):
        def __init__(self, d: int = 64):
            super().__init__()
            self.self = _FakeSelfAttn(d)
            self.output = _FakeAttnOut(d)

    class _FakeInter(nn.Module):
        def __init__(self, d: int = 64, ff: int = 128):
            super().__init__()
            self.dense = nn.Linear(d, ff)

    class _FakeOut(nn.Module):
        def __init__(self, d: int = 64, ff: int = 128):
            super().__init__()
            self.dense = nn.Linear(ff, d)

    class _FakeEsmLayer(nn.Module):
        def __init__(self, d: int = 64, ff: int = 128):
            super().__init__()
            self.attention = _FakeAttn(d)
            self.LayerNorm = nn.LayerNorm(d)
            self.intermediate = _FakeInter(d, ff)
            self.output = _FakeOut(d, ff)

    class _FakeEsmEncoder(nn.Module):
        def __init__(self, n_layers: int = 2, d: int = 64, ff: int = 128):
            super().__init__()
            self.layer = nn.ModuleList([_FakeEsmLayer(d, ff) for _ in range(n_layers)])
            self.emb_layer_norm_after = nn.LayerNorm(d)

        def forward(
            self,
            hidden_states,
            attention_mask=None,
            head_mask=None,
            encoder_hidden_states=None,
            encoder_attention_mask=None,
            past_key_values=None,
            use_cache=None,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
            position_embeddings=None,
        ):
            raise AssertionError("Original fallback should NOT be called when native path handles mask+OHS!")

    enc = _FakeEsmEncoder(n_layers=2, d=64, ff=128).eval()
    for p in enc.parameters():
        p.requires_grad_(False)

    # Register a fake transformers.utils.output_capturing module with dormant OutputRecorder hook
    import contextvars

    fake_oc_mod = types.ModuleType("transformers.utils.output_capturing")
    fake_collector_var: contextvars.ContextVar[Any] = contextvars.ContextVar("_active_collector", default=None)
    fake_oc_mod._active_collector = fake_collector_var  # type: ignore[attr-defined]

    def output_capturing_hook(_m, _inp, _out):
        return None

    output_capturing_hook.__module__ = "transformers.utils.output_capturing"
    output_capturing_hook.__qualname__ = "install_output_hook.<locals>.output_capturing_hook"
    monkeypatch.setitem(sys.modules, "transformers.utils.output_capturing", fake_oc_mod)
    enc.layer[0].register_forward_hook(output_capturing_hook)

    captured: dict[str, Any] = {}

    def _fake_pack_slab(*_a, **_kw):
        return torch.zeros((256,), dtype=torch.uint8)

    def _fake_esmc_fwd(x, sid, slab, ws, nl, nh, ff, fp8, sid_kind, collect_all, *_rest):
        captured["sid"] = sid.clone()
        captured["sid_kind"] = int(sid_kind)
        captured["collect_all"] = bool(collect_all)
        all_h = torch.stack([x + float(i) for i in range(int(nl) + 1)], dim=0)
        return x + float(nl), all_h, torch.empty((0,))

    monkeypatch.setattr("ariax_formers.torch.ops.pack_esmc_slab", _fake_pack_slab)
    monkeypatch.setattr(torch.ops.ariax_formers, "esmc_fwd", _fake_esmc_fwd)
    monkeypatch.setattr(esmc_plugin, "_get_workspace", lambda _dev: torch.zeros((1,), dtype=torch.uint8))

    res = esmc_plugin.patch_module(enc)
    assert res.active is True
    try:
        x = torch.randn((2, 6, 64), dtype=torch.float32)
        attn_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=torch.long)

        # Case A: dormant OutputRecorder hook + padded attention_mask + output_hidden_states=True
        out = enc(x, attention_mask=attn_mask, output_hidden_states=True, return_dict=True)
        assert captured["sid_kind"] == 3  # AFM_ESMC_SEQID_KEY_MASK_U8
        assert captured["collect_all"] is True
        assert torch.equal(captured["sid"], attn_mask.to(torch.uint8))
        assert len(out.hidden_states) == 3

        # Case B: active hidden_states-only transformers 5.x collector gets populated
        col_list: list[Any] = []
        tok = fake_collector_var.set({"hidden_states": col_list})
        try:
            out2 = enc(x, attention_mask=attn_mask, output_hidden_states=True, return_dict=True)
        finally:
            fake_collector_var.reset(tok)
        assert len(col_list) == 2
        torch.testing.assert_close(col_list[0], x + 1.0)
        torch.testing.assert_close(col_list[1], x + 2.0)
        assert len(out2.hidden_states) == 3
    finally:
        esmc_plugin.unpatch_module(enc)


# ---------------------------------------------------------------------------
# 5. slab_disk_cache.py W8 v1 vs Schema 1 namespace isolation
# ---------------------------------------------------------------------------


def test_slab_disk_cache_w8_v1_namespace_isolation(tmp_path: Path):
    cache = sdc.SlabDiskCache(tmp_path)
    bf16_key = sdc.SlabCacheKey(
        arch_tag="sm120",
        abi_version=1,
        model_kind="esmc",
        config_hash="cfg123",
        weight_fingerprint="fp123",
    )
    w8_key = sdc.make_w8_cache_key(
        format="e4m3_g32",
        group=32,
        role_mask=0xF,
        layout_version=1,
        arch="sm120",
        weight_epoch="ep1",
        scales_digest="sc1",
        abi_version=1,
        model_kind="esmc",
        config_hash="cfg123",
        weight_fingerprint="fp123",
    )

    bf16_path = cache.put(bf16_key, b"BF16SLABDATA")
    w8_path = cache.put(w8_key, b"W8A16SLABDATA")
    assert bf16_path is not None and w8_path is not None
    assert bf16_path.parent == tmp_path
    assert w8_path.parent == tmp_path / "w8_v1"
    assert bf16_key.digest() != w8_key.digest()

    with cache.get(bf16_key) as h_bf16:
        assert h_bf16 is not None and bytes(h_bf16.memoryview()) == b"BF16SLABDATA"
    with cache.get(w8_key) as h_w8:
        assert h_w8 is not None and bytes(h_w8.memoryview()) == b"W8A16SLABDATA"

    # Mutating any single W8 dimension changes digest
    base_kw = dict(
        format="e4m3_g32",
        group=32,
        role_mask=0xF,
        layout_version=1,
        arch="sm120",
        weight_epoch="ep1",
        scales_digest="sc1",
    )
    for k, v in (
        ("format", "int8_g128"),
        ("group", 128),
        ("role_mask", 0x3),
        ("layout_version", 2),
        ("arch", "sm90"),
        ("weight_epoch", "ep2"),
        ("scales_digest", "sc2"),
    ):
        alt = sdc.make_w8_cache_key(**{**base_kw, k: v})
        assert alt.digest() != w8_key.digest(), f"digest failed to change for {k}"

    # Reject sub-8-bit format names
    for bad_fmt in ("e4m0", "e4m2", "int4", "fp4"):
        with pytest.raises(ValueError, match="Sub-8-bit"):
            sdc.make_w8_cache_key(**{**base_kw, "format": bad_fmt})

    # Cross-copying a w8_v1 sidecar into root MUST be rejected by Schema 1 loader
    cross_meta = tmp_path / f"{w8_key.digest()}.meta.json"
    cross_slab = tmp_path / f"{w8_key.digest()}.slab"
    shutil.copy2(w8_path, cross_slab)
    shutil.copy2(w8_path.with_suffix(".meta.json"), cross_meta)
    assert cache._load_meta(cross_meta, expected_schema=sdc._SIDECAR_SCHEMA) is None

    # Clear removes both root Schema 1 and w8_v1 entries
    cleared = cache.clear()
    assert cleared["removed_entries"] >= 2
    assert cache.get(bf16_key) is None
    assert cache.get(w8_key) is None


# ---------------------------------------------------------------------------
# 6. Zero eager torch / jax / numpy imports
# ---------------------------------------------------------------------------


def test_zero_eager_ml_imports_for_slab_cache_and_esmc_plugin():
    import ast

    # 1. Runtime check: slab_disk_cache imports zero of torch/jax/numpy; plugins.esmc imports zero torch/jax.
    # (Note: unrelated pre-existing plugins/_af2_common.py:42 eagerly imports numpy via plugins/__init__.py.)
    code = """
import sys
import ariax_formers.core.slab_disk_cache
bad_sdc = [m for m in ("torch", "jax", "numpy") if m in sys.modules]
assert not bad_sdc, f"Unexpected eager imports in slab_disk_cache: {bad_sdc}"
import ariax_formers.plugins.esmc
bad_esmc = [m for m in ("torch", "jax") if m in sys.modules]
assert not bad_esmc, f"Unexpected eager torch/jax imports in plugins.esmc: {bad_esmc}"
print("OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert "OK" in proc.stdout

    # 2. Static AST check: zero module-level torch/jax/numpy imports in both owned Python files.
    for rel in ("python/ariax_formers/core/slab_disk_cache.py", "python/ariax_formers/plugins/esmc.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in ("torch", "jax", "numpy"), f"{rel}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in ("torch", "jax", "numpy"), f"{rel}: {node.module}"
