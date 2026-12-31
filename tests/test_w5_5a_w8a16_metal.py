# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 5A Phase 1 CPU-only contract tests for Metal W8A16 core ABI & kernels.

Strictly ZERO GPU execution: does NOT create an MTLDevice or invoke MPS/JAX.
Verifies:
  1. Pure C99 header compilation (`clang -std=c99 -Wall -Wextra -Werror -fsyntax-only`).
  2. Strict ObjC++20 compilation & dylib link of `afm_metal_caps.mm` + `afm_metal_w8.mm`
     with `-Wall -Wextra -Werror` and exact exported `nm -gU` symbols.
  3. Direct `ctypes` CPU tests of `afm_metal_w8_query_v1`, precision firewall,
     256B-aligned slab layout parity with `afm_w8_v1.h`, validation guards, and
     NULL device/encoder/overlap rejection in `pack` and `fwd`.
  4. Static MSL source sanity checks on `afm_w8a16_m4.metal` and `afm_w8a16_sg.metal`,
     plus concurrency barrier checks in `afm_metal_w8.mm`.
  5. Phase 2 placeholder hooks skipped when `torch.ops.ariax_formers_mps.w8_*` is
     not yet wired.
"""
from __future__ import annotations

import ctypes
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
METAL_CORE = REPO_ROOT / "csrc" / "metal_core"
W8_HEADER = METAL_CORE / "afm_metal_w8_v1.h"
W8_CAPS_MM = METAL_CORE / "afm_metal_caps.mm"
W8_ENGINE_MM = METAL_CORE / "engine" / "afm_metal_w8.mm"
W8_M4_METAL = METAL_CORE / "kernels" / "afm_w8a16_m4.metal"
W8_SG_METAL = METAL_CORE / "kernels" / "afm_w8a16_sg.metal"

# Constants mirroring csrc/metal_core/afm_metal_w8_v1.h
AFM_METAL_W8_VERSION = 1
AFM_METAL_W8_ALIGN = 256
AFM_METAL_W8_GROUP_INT8 = 128
AFM_METAL_W8_GROUP_E4M3 = 32

AFM_METAL_W8_FMT_NONE = 0
AFM_METAL_W8_FMT_INT8_G128 = 1
AFM_METAL_W8_FMT_E4M3_G32 = 2

AFM_METAL_W8_SCALE_BF16 = 0
AFM_METAL_W8_SCALE_UE8M0 = 1

AFM_METAL_W8_ROLE_GENERIC = 10

AFM_METAL_W8_OK = 0
AFM_METAL_W8_ERR_INVALID_ARG = 1
AFM_METAL_W8_ERR_OVERFLOW = 4
AFM_METAL_W8_ERR_PRECISION_FIREWALL = 8

AFM_METAL_W8_FLAG_FAST_MODE = 1 << 0
AFM_METAL_W8_FLAG_OPT_IN = 1 << 1
AFM_METAL_W8_FLAG_REQUIRES_GRAD = 1 << 2
AFM_METAL_W8_FLAG_SWIGLU = 1 << 3
AFM_METAL_W8_FLAG_HAS_BIAS = 1 << 4
AFM_METAL_W8_FLAG_OUT_FP32 = 1 << 5
AFM_METAL_W8_FLAG_X_IN_FP32 = 1 << 6
AFM_METAL_W8_FLAG_OUT_FP16 = 1 << 7
AFM_METAL_W8_FLAG_X_IN_FP16 = 1 << 8

REQUIRED_FLAGS = AFM_METAL_W8_FLAG_FAST_MODE | AFM_METAL_W8_FLAG_OPT_IN

EXPECTED_EXPORTS = (
    "afm_metal_w8_last_error_v1",
    "afm_metal_w8_capabilities_v1",
    "afm_metal_w8_query_v1",
    "afm_metal_w8_pack_v1",
    "afm_metal_w8_fwd_v1",
)


class AfmMetalSpanV1(ctypes.Structure):
    _fields_ = [
        ("buffer", ctypes.c_void_p),
        ("offset", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
    ]


class AfmMetalW8RowV1(ctypes.Structure):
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


class AfmMetalW8PlanV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("format", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("m_tokens", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("slab_bytes", ctypes.c_uint64),
        ("x_or_src_w", AfmMetalSpanV1),
        ("out_or_bias", AfmMetalSpanV1),
        ("slab", AfmMetalSpanV1),
        ("row_desc", ctypes.POINTER(AfmMetalW8RowV1)),
    ]


def _align_up_256(n: int) -> int:
    return (n + AFM_METAL_W8_ALIGN - 1) & ~(AFM_METAL_W8_ALIGN - 1)


def _expected_layout(out_f: int, in_f: int, fmt: int, scale_dtype: int, has_bias: int):
    gsz = AFM_METAL_W8_GROUP_INT8 if fmt == AFM_METAL_W8_FMT_INT8_G128 else AFM_METAL_W8_GROUP_E4M3
    n_groups = (in_f + gsz - 1) // gsz
    padded_in = n_groups * gsz
    weight_bytes = out_f * padded_in
    scale_elem_b = 1 if scale_dtype == AFM_METAL_W8_SCALE_UE8M0 else 2
    scale_bytes = out_f * n_groups * scale_elem_b
    weight_off = 0
    scale_off = _align_up_256(weight_bytes)
    if has_bias:
        bias_off = _align_up_256(scale_off + scale_bytes)
        slab_bytes = _align_up_256(bias_off + out_f * 4)
    else:
        bias_off = 0
        slab_bytes = _align_up_256(scale_off + scale_bytes)
    return {
        "padded_in": padded_in,
        "n_groups": n_groups,
        "weight_off": weight_off,
        "scale_off": scale_off,
        "bias_off": bias_off,
        "weight_bytes": weight_bytes,
        "scale_bytes": scale_bytes,
        "slab_bytes": slab_bytes,
    }


def _make_plan(
    out_f: int = 128,
    in_f: int = 256,
    fmt: int = AFM_METAL_W8_FMT_INT8_G128,
    scale_dtype: int = AFM_METAL_W8_SCALE_BF16,
    flags: int = REQUIRED_FLAGS,
    has_bias: int = 0,
    m_tokens: int = 0,
    role: int = AFM_METAL_W8_ROLE_GENERIC,
):
    row = AfmMetalW8RowV1()
    row.out_features = out_f
    row.in_features = in_f
    row.role = role
    row.scale_dtype = scale_dtype
    row.has_bias = has_bias
    plan = AfmMetalW8PlanV1()
    plan.struct_bytes = ctypes.sizeof(AfmMetalW8PlanV1)
    plan.api_version = AFM_METAL_W8_VERSION
    plan.format = fmt
    plan.flags = flags
    plan.m_tokens = m_tokens
    plan.reserved = 0
    plan.row_desc = ctypes.pointer(row)
    return plan, row


@pytest.fixture(scope="module")
def w8_dylib(tmp_path_factory):
    """Build libafm_metal_w8_test.dylib once on CPU (never invokes Metal runtime)."""
    out_dir = tmp_path_factory.mktemp("afm_metal_w8_cpu")
    dylib = out_dir / "libafm_metal_w8_test.dylib"
    cmd = [
        "clang++",
        "-ObjC++",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-dynamiclib",
        "-fvisibility=hidden",
        "-I",
        str(METAL_CORE),
        str(W8_CAPS_MM),
        str(W8_ENGINE_MM),
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
        "-o",
        str(dylib),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"ObjC++ build failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    return dylib


@pytest.fixture(scope="module")
def w8_lib(w8_dylib):
    lib = ctypes.CDLL(str(w8_dylib))
    lib.afm_metal_w8_last_error_v1.argtypes = []
    lib.afm_metal_w8_last_error_v1.restype = ctypes.c_char_p
    lib.afm_metal_w8_capabilities_v1.argtypes = [ctypes.c_void_p]
    lib.afm_metal_w8_capabilities_v1.restype = ctypes.c_uint64
    lib.afm_metal_w8_query_v1.argtypes = [ctypes.POINTER(AfmMetalW8PlanV1)]
    lib.afm_metal_w8_query_v1.restype = ctypes.c_int32
    lib.afm_metal_w8_pack_v1.argtypes = [
        ctypes.POINTER(AfmMetalW8PlanV1),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.afm_metal_w8_pack_v1.restype = ctypes.c_int32
    lib.afm_metal_w8_fwd_v1.argtypes = [
        ctypes.POINTER(AfmMetalW8PlanV1),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.afm_metal_w8_fwd_v1.restype = ctypes.c_int32
    return lib


def test_ctypes_abi_sizes_and_offsets():
    assert ctypes.sizeof(AfmMetalSpanV1) == 24
    assert ctypes.sizeof(AfmMetalW8RowV1) == 64
    assert AfmMetalW8RowV1.weight_off.offset == 16
    assert AfmMetalW8RowV1.scale_off.offset == 24
    assert AfmMetalW8RowV1.bias_off.offset == 32
    assert AfmMetalW8RowV1.weight_bytes.offset == 40
    assert AfmMetalW8RowV1.scale_bytes.offset == 48
    assert AfmMetalW8RowV1.role.offset == 56
    assert AfmMetalW8RowV1.scale_dtype.offset == 60
    assert AfmMetalW8RowV1.has_bias.offset == 61

    assert ctypes.sizeof(AfmMetalW8PlanV1) == 112
    assert AfmMetalW8PlanV1.slab_bytes.offset == 24
    assert AfmMetalW8PlanV1.x_or_src_w.offset == 32
    assert AfmMetalW8PlanV1.out_or_bias.offset == 56
    assert AfmMetalW8PlanV1.slab.offset == 80
    assert AfmMetalW8PlanV1.row_desc.offset == 104


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal frameworks required")
def test_c99_header_syntax_clean():
    res = subprocess.run(
        [
            "clang",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsyntax-only",
            str(W8_HEADER),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"C99 syntax check failed:\n{res.stderr}"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal frameworks required")
def test_exported_symbols_nm(w8_dylib):
    res = subprocess.run(["nm", "-gU", str(w8_dylib)], capture_output=True, text=True, check=True)
    exported = set()
    for line in res.stdout.splitlines():
        parts = line.split()
        if parts:
            sym = parts[-1].lstrip("_")
            exported.add(sym)
    missing = [s for s in EXPECTED_EXPORTS if s not in exported]
    assert not missing, f"Missing exported symbols: {missing}\nGot: {sorted(exported)}"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal frameworks required")
@pytest.mark.parametrize(
    "bad_flags",
    [
        0,
        AFM_METAL_W8_FLAG_FAST_MODE,
        AFM_METAL_W8_FLAG_OPT_IN,
        REQUIRED_FLAGS | AFM_METAL_W8_FLAG_REQUIRES_GRAD,
        AFM_METAL_W8_FLAG_REQUIRES_GRAD,
    ],
)
def test_precision_firewall_enforced_in_query_pack_fwd(w8_lib, bad_flags):
    plan, _ = _make_plan(flags=bad_flags, m_tokens=4)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_PRECISION_FIREWALL
    assert w8_lib.afm_metal_w8_last_error_v1()
    assert w8_lib.afm_metal_w8_pack_v1(ctypes.byref(plan), None, None) == AFM_METAL_W8_ERR_PRECISION_FIREWALL
    assert w8_lib.afm_metal_w8_fwd_v1(ctypes.byref(plan), None, None) == AFM_METAL_W8_ERR_PRECISION_FIREWALL


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal frameworks required")
@pytest.mark.parametrize(
    ("out_f", "in_f", "fmt", "scale_dtype", "has_bias", "swiglu"),
    [
        (1, 1, AFM_METAL_W8_FMT_INT8_G128, AFM_METAL_W8_SCALE_BF16, 0, False),
        (17, 130, AFM_METAL_W8_FMT_INT8_G128, AFM_METAL_W8_SCALE_BF16, 1, False),
        (3072, 1152, AFM_METAL_W8_FMT_INT8_G128, AFM_METAL_W8_SCALE_BF16, 0, True),
        (13824, 2560, AFM_METAL_W8_FMT_E4M3_G32, AFM_METAL_W8_SCALE_BF16, 1, True),
        (13824, 2560, AFM_METAL_W8_FMT_E4M3_G32, AFM_METAL_W8_SCALE_UE8M0, 0, True),
        (33, 33, AFM_METAL_W8_FMT_E4M3_G32, AFM_METAL_W8_SCALE_UE8M0, 1, False),
        (64, 32, AFM_METAL_W8_FMT_E4M3_G32, AFM_METAL_W8_SCALE_BF16, 0, False),
    ],
)
def test_query_slab_layout_exact_parity(w8_lib, out_f, in_f, fmt, scale_dtype, has_bias, swiglu):
    flags = REQUIRED_FLAGS
    if has_bias:
        flags |= AFM_METAL_W8_FLAG_HAS_BIAS
    if swiglu:
        flags |= AFM_METAL_W8_FLAG_SWIGLU
    plan, row = _make_plan(
        out_f=out_f,
        in_f=in_f,
        fmt=fmt,
        scale_dtype=scale_dtype,
        flags=flags,
        has_bias=has_bias,
    )
    rc = w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan))
    assert rc == AFM_METAL_W8_OK, w8_lib.afm_metal_w8_last_error_v1().decode()

    exp = _expected_layout(out_f, in_f, fmt, scale_dtype, has_bias)
    assert row.padded_in == exp["padded_in"]
    assert row.n_groups == exp["n_groups"]
    assert row.weight_off == exp["weight_off"]
    assert row.scale_off == exp["scale_off"]
    assert row.bias_off == exp["bias_off"]
    assert row.weight_bytes == exp["weight_bytes"]
    assert row.scale_bytes == exp["scale_bytes"]
    assert plan.slab_bytes == exp["slab_bytes"]
    assert (row.weight_off % AFM_METAL_W8_ALIGN) == 0
    assert (row.scale_off % AFM_METAL_W8_ALIGN) == 0
    assert (row.bias_off % AFM_METAL_W8_ALIGN) == 0
    assert (plan.slab_bytes % AFM_METAL_W8_ALIGN) == 0


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal frameworks required")
def test_query_validation_rejections(w8_lib):
    # NULL plan
    assert w8_lib.afm_metal_w8_query_v1(None) == AFM_METAL_W8_ERR_INVALID_ARG

    # Wrong struct_bytes checked BEFORE dereferencing row_desc (truncated buffer safety)
    tiny_buf = (ctypes.c_uint32 * 2)(8, AFM_METAL_W8_VERSION)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.cast(tiny_buf, ctypes.POINTER(AfmMetalW8PlanV1))) == AFM_METAL_W8_ERR_INVALID_ARG
    assert b"struct_bytes" in w8_lib.afm_metal_w8_last_error_v1()

    # Wrong struct_bytes / api_version / reserved
    plan, _ = _make_plan()
    plan.struct_bytes = 64
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG
    assert b"struct_bytes" in w8_lib.afm_metal_w8_last_error_v1()

    plan, _ = _make_plan()
    plan.api_version = 2
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG

    plan, _ = _make_plan()
    plan.reserved = 1
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG

    # Unknown flag
    plan, _ = _make_plan(flags=REQUIRED_FLAGS | (1 << 20))
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG

    # INT8_G128 + UE8M0 unsupported
    plan, _ = _make_plan(fmt=AFM_METAL_W8_FMT_INT8_G128, scale_dtype=AFM_METAL_W8_SCALE_UE8M0)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG

    # Invalid format
    plan, _ = _make_plan(fmt=AFM_METAL_W8_FMT_NONE)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG

    # Odd out_features with SWIGLU
    plan, _ = _make_plan(out_f=127, flags=REQUIRED_FLAGS | AFM_METAL_W8_FLAG_SWIGLU)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG

    # Conflicting FP32/FP16 flags
    plan, _ = _make_plan(flags=REQUIRED_FLAGS | AFM_METAL_W8_FLAG_X_IN_FP32 | AFM_METAL_W8_FLAG_X_IN_FP16)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG
    plan, _ = _make_plan(flags=REQUIRED_FLAGS | AFM_METAL_W8_FLAG_OUT_FP32 | AFM_METAL_W8_FLAG_OUT_FP16)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG

    # Zero dimensions
    plan, _ = _make_plan(out_f=0, in_f=128)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG
    plan, _ = _make_plan(out_f=128, in_f=0)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG

    # Overflow padded_in (> UINT32_MAX)
    plan, _ = _make_plan(out_f=1, in_f=0xFFFFFFFF, fmt=AFM_METAL_W8_FMT_INT8_G128)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_OVERFLOW

    # HAS_BIAS mismatch
    plan, _ = _make_plan(flags=REQUIRED_FLAGS | AFM_METAL_W8_FLAG_HAS_BIAS, has_bias=0)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG
    plan, _ = _make_plan(flags=REQUIRED_FLAGS, has_bias=1)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG

    # Non-zero _pad / invalid role
    plan, row = _make_plan()
    row._pad[0] = 1
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG
    plan, _ = _make_plan(role=99)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_ERR_INVALID_ARG


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal frameworks required")
def test_pack_and_fwd_cpu_guard_rejections(w8_lib):
    plan, _ = _make_plan(out_f=64, in_f=128, m_tokens=4)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan)) == AFM_METAL_W8_OK

    # NULL buffers & NULL device/encoder
    assert w8_lib.afm_metal_w8_pack_v1(ctypes.byref(plan), None, None) == AFM_METAL_W8_ERR_INVALID_ARG
    assert b"NULL" in w8_lib.afm_metal_w8_last_error_v1()
    assert w8_lib.afm_metal_w8_fwd_v1(ctypes.byref(plan), None, None) == AFM_METAL_W8_ERR_INVALID_ARG
    assert b"NULL" in w8_lib.afm_metal_w8_last_error_v1()

    # Zero m_tokens rejected in fwd
    plan_m0, _ = _make_plan(out_f=64, in_f=128, m_tokens=0)
    assert w8_lib.afm_metal_w8_query_v1(ctypes.byref(plan_m0)) == AFM_METAL_W8_OK
    assert w8_lib.afm_metal_w8_fwd_v1(ctypes.byref(plan_m0), None, None) == AFM_METAL_W8_ERR_INVALID_ARG
    assert b"m_tokens" in w8_lib.afm_metal_w8_last_error_v1()

    # Overlapping fake buffer pointers rejected with overlap error before any ObjC dereference
    fake_buf = ctypes.c_void_p(0x10000)
    plan.x_or_src_w = AfmMetalSpanV1(fake_buf, 0, 64 * 128 * 2)
    plan.slab = AfmMetalSpanV1(fake_buf, 0, plan.slab_bytes)
    assert w8_lib.afm_metal_w8_pack_v1(ctypes.byref(plan), None, None) == AFM_METAL_W8_ERR_INVALID_ARG
    assert b"overlap" in w8_lib.afm_metal_w8_last_error_v1().lower()

    plan.out_or_bias = AfmMetalSpanV1(fake_buf, 0, 4 * 64 * 2)
    assert w8_lib.afm_metal_w8_fwd_v1(ctypes.byref(plan), None, None) == AFM_METAL_W8_ERR_INVALID_ARG
    assert b"overlap" in w8_lib.afm_metal_w8_last_error_v1().lower()

    # Distinct fake pointers still fail cleanly on NULL device/encoder
    plan.x_or_src_w = AfmMetalSpanV1(ctypes.c_void_p(0x10000), 0, 64 * 128 * 2)
    plan.slab = AfmMetalSpanV1(ctypes.c_void_p(0x20000), 0, plan.slab_bytes)
    plan.out_or_bias = AfmMetalSpanV1(None, 0, 0)
    assert w8_lib.afm_metal_w8_pack_v1(ctypes.byref(plan), None, None) == AFM_METAL_W8_ERR_INVALID_ARG
    assert b"mtl_device or mtl_encoder" in w8_lib.afm_metal_w8_last_error_v1()

    plan.out_or_bias = AfmMetalSpanV1(ctypes.c_void_p(0x30000), 0, 4 * 64 * 2)
    assert w8_lib.afm_metal_w8_fwd_v1(ctypes.byref(plan), None, None) == AFM_METAL_W8_ERR_INVALID_ARG
    assert b"mtl_device or mtl_encoder" in w8_lib.afm_metal_w8_last_error_v1()

    # Unaligned slab offset rejected with alignment error (not generic null-encoder error)
    plan.slab = AfmMetalSpanV1(ctypes.c_void_p(0x20000), 16, plan.slab_bytes)
    assert w8_lib.afm_metal_w8_fwd_v1(ctypes.byref(plan), None, None) == AFM_METAL_W8_ERR_INVALID_ARG
    assert b"256-byte aligned" in w8_lib.afm_metal_w8_last_error_v1()


def _strip_comments(src: str) -> str:
    src = re.sub(r"//.*", "", src)
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return src


@pytest.mark.parametrize("metal_path", [W8_M4_METAL, W8_SG_METAL])
def test_msl_static_safety_invariants(metal_path):
    raw = metal_path.read_text(encoding="utf-8")
    code = _strip_comments(raw)

    assert "fast::" not in code, f"Forbidden fast:: math in {metal_path.name}"
    assert "atomic_float" not in code and "atomic_fetch_add" not in code, (
        f"Forbidden atomics in {metal_path.name}"
    )
    assert not re.search(r"metal::tensor<\s*device\s+const\b|\btensor<\s*device\s+const\b", code), (
        f"Forbidden device const pointer in metal::tensor in {metal_path.name}"
    )
    # Ensure no threadgroup local array declarations inside non-kernel helper functions
    for m in re.finditer(r"\b(?:inline\s+[\w:<>\s]+\s+\w+|kernel\s+void\s+\w+)\s*\([^)]*\)\s*\{", code):
        header = m.group(0)
        if header.lstrip().startswith("kernel"):
            continue
        start = m.end()
        depth = 1
        pos = start
        while pos < len(code) and depth > 0:
            if code[pos] == "{":
                depth += 1
            elif code[pos] == "}":
                depth -= 1
            pos += 1
        body = code[start:pos]
        assert not re.search(r"\bthreadgroup\s+\w+\s+\w+\s*\[", body), (
            f"threadgroup local array inside helper function: {header}"
        )


def test_msl_dialect_separation_and_engine_barriers():
    m4_code = _strip_comments(W8_M4_METAL.read_text(encoding="utf-8"))
    sg_code = _strip_comments(W8_SG_METAL.read_text(encoding="utf-8"))
    mm_code = _strip_comments(W8_ENGINE_MM.read_text(encoding="utf-8"))

    assert "<metal_tensor>" in m4_code
    assert "MetalPerformancePrimitives" in m4_code
    assert "<metal_tensor>" not in sg_code
    assert "MetalPerformancePrimitives" not in sg_code

    # Every dispatchThreadgroups call must be paired with maybe_concurrent_barrier
    dispatches = len(re.findall(r"\bdispatchThreadgroups\s*:", mm_code))
    barriers = len(re.findall(r"\bmaybe_concurrent_barrier\s*\(", mm_code))
    assert dispatches >= 3
    assert barriers >= dispatches + 1  # definition + every dispatch call
    assert "commit]" not in mm_code and "endEncoding]" not in mm_code
    assert "waitUntilCompleted]" not in mm_code
    assert "AFM_METAL_FORCE_SG" in mm_code
    assert "/*safe_math=*/true" in mm_code or "safe_math=true" in mm_code or ", true, nil," in mm_code


def _mps_w8_op_available() -> bool:
    import os

    if os.environ.get("AFM_DISABLE_MPS_TESTS", "").strip() in ("1", "true", "yes"):
        return False
    try:
        import torch
        from ariax_formers.metal import _mps_dispatch as md

        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return False
        ext = md._get_ext(require=False, auto_build=False)
        return ext is not None and hasattr(ext, "w8_fwd")
    except Exception:
        return False


def test_cpu_phase2_build_backends_and_python_firewall_contracts(monkeypatch):
    import sys
    import types
    from ariax_formers.core import backends as afm_backends
    from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
    from ariax_formers.metal import _metal_af3, _mps_dispatch as md, mps_build

    assert afm_backends.DEFAULT_SUPPORTED_PRECISIONS["metal"] == ("exact", "fast")
    assert "engine/afm_metal_w8.mm" in mps_build._CORE_SOURCES
    assert "afm_metal_w8_v1.h" in mps_build._CORE_HEADERS
    assert "engine/afm_metal_w8.mm" in _metal_af3._CORE_MM_REL_PATHS
    srcs = mps_build.metal_source_files()
    assert srcs["w8_header"].is_file()
    assert srcs["w8a16_m4_metal"].is_file()
    assert srcs["w8a16_sg_metal"].is_file()

    # Format parser contracts & sub-8-bit rejections.
    assert md.parse_w8_format("int8_g128") == (md.W8_FMT_INT8_G128, md.W8_SCALE_BF16, "int8_g128")
    assert md.parse_w8_format("e4m3_g32") == (md.W8_FMT_E4M3_G32, md.W8_SCALE_UE8M0, "e4m3_g32_ue8m0")
    assert md.parse_w8_format("e4m3_g32_ue8m0") == (md.W8_FMT_E4M3_G32, md.W8_SCALE_UE8M0, "e4m3_g32_ue8m0")
    assert md.parse_w8_format("e4m3_g32_bf16") == (md.W8_FMT_E4M3_G32, md.W8_SCALE_BF16, "e4m3_g32_bf16")
    for bad_fmt in ("int4", "e4m2_g32", "e4m0_g32", "mxfp4", "nf4", "fp4", "bogus_fmt"):
        with pytest.raises(ValueError):
            md.parse_w8_format(bad_fmt)

    # Zero-overhead default firewall: AFM_PRECISION=exact keeps W8 disabled.
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("AFM_W8", raising=False)
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    assert not md.w8_enabled_for_role(md.W8_ROLE_ESMC_QKV)
    assert not md.w8_enabled_for_role(md.W8_ROLE_DIFF_QKV)

    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.delenv("AFM_W8", raising=False)
    assert not md.w8_enabled_for_role(md.W8_ROLE_ESMC_QKV)

    monkeypatch.setenv("AFM_W8", "esmc")
    assert md.w8_enabled_for_role(md.W8_ROLE_ESMC_QKV)
    assert not md.w8_enabled_for_role(md.W8_ROLE_DIFF_QKV)
    assert not md.w8_enabled_for_role(md.W8_ROLE_ESMC_QKV, requires_grad=True)
    assert not md.w8_enabled_for_role(md.W8_ROLE_ESMC_QKV, training=True)

    monkeypatch.setenv("AFM_W8", "diff")
    assert md.w8_enabled_for_role(md.W8_ROLE_DIFF_FFN_UP)
    assert not md.w8_enabled_for_role(md.W8_ROLE_ESMC_FFN_UP)

    monkeypatch.setenv("AFM_W8", "all")
    assert md.w8_enabled_for_role(md.W8_ROLE_ESMC_QKV)
    assert md.w8_enabled_for_role(md.W8_ROLE_DIFF_QKV)
    assert md.w8_enabled_for_role(md.W8_ROLE_GENERIC)

    monkeypatch.setenv("AFM_DISABLE", "1")
    assert not md.w8_enabled_for_role(md.W8_ROLE_ESMC_QKV)
    monkeypatch.delenv("AFM_DISABLE", raising=False)

    # Mocked CPU test of W8 slab cache reuse, telemetry, and exact firewall bypass.
    import torch

    md.reset_w8_cache_stats(clear_cache=True)
    reset_dispatch_stats()
    pack_calls = []
    fwd_calls = []

    fake_ext = types.SimpleNamespace(
        w8_capabilities=lambda: md.W8_CAP_BIT_INT8_G128 | md.W8_CAP_BIT_E4M3_G32,
        w8_query=lambda out_f, in_f, fmt, sd, flags, role: torch.tensor([128, 1, 0, 256, 0, 256, 64, 512], dtype=torch.int64),
        w8_pack=lambda w, b, fmt, sd, flags, role: (pack_calls.append((fmt, sd, flags, role)), torch.zeros((512,), dtype=torch.uint8))[1],
        w8_fwd=lambda x, slab, out_f, in_f, fmt, sd, flags, role: (fwd_calls.append((fmt, sd, flags, role)), torch.zeros((*x.shape[:-1], out_f // 2 if (flags & md.W8_FLAG_SWIGLU) else out_f), dtype=torch.float32 if (flags & md.W8_FLAG_OUT_FP32) else x.dtype))[1],
    )
    monkeypatch.setattr(md, "_get_ext", lambda **_kw: fake_ext)

    # Verify ops.py precision firewall blocks default exact even with mocked ext.
    monkeypatch.setenv("AFM_PRECISION", "exact")
    monkeypatch.setenv("AFM_W8", "all")
    with pytest.raises(RuntimeError, match="AFM_PRECISION=fast"):
        md.w8_pack(torch.zeros(4, 32))
    with pytest.raises(RuntimeError, match="AFM_PRECISION=fast"):
        md.w8_fwd(torch.zeros(2, 32), torch.zeros(512, dtype=torch.uint8), 4, 32)
    assert not pack_calls and not fwd_calls

    # Verify cache hit/miss & telemetry on valid mocked MPS tensors.
    class _FakeMpsDev:
        type = "mps"

        def __eq__(self, other):
            return getattr(other, "type", None) == "mps"

    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.setenv("AFM_W8", "all")
    q_info = md.w8_query(8, 32, md.W8_FMT_E4M3_G32, md.W8_SCALE_UE8M0, REQUIRED_FLAGS, md.W8_ROLE_GENERIC)
    assert q_info is not None and q_info["status"] == 0 and q_info["slab_bytes"] == 512

    w = torch.zeros(8, 32)
    x = torch.zeros(2, 32)
    b = torch.zeros(8)
    w_key = md._w8_tensor_key_part(w)
    b_key = md._w8_tensor_key_part(b)
    k1 = ("lin", w_key, b_key, md.W8_FMT_E4M3_G32, md.W8_SCALE_UE8M0, md.W8_ROLE_GENERIC, True)
    s1 = md._w8_get_or_pack_slab(k1, (w, b), lambda: md.w8_pack(w, src_bias=b, role=md.W8_ROLE_GENERIC))
    s2 = md._w8_get_or_pack_slab(k1, (w, b), lambda: md.w8_pack(w, src_bias=b, role=md.W8_ROLE_GENERIC))
    assert s1 is s2
    _ = md.w8_fwd(x, s1, 8, 32, role=md.W8_ROLE_GENERIC)
    assert (fwd_calls[-1][2] & md.W8_FLAG_HAS_BIAS) != 0
    with pytest.raises(ValueError, match="HAS_BIAS"):
        md.w8_fwd(x, s1, 8, 32, role=md.W8_ROLE_GENERIC, flags=REQUIRED_FLAGS)
    # M == 0 must not increment fwds or mps_kernel_hits.
    _ = md.w8_fwd(torch.zeros(0, 32), s1, 8, 32, role=md.W8_ROLE_GENERIC)
    st = md.w8_cache_stats()
    assert st["packs"] == 1
    assert st["hits"] == 1
    assert st["misses"] == 1
    assert st["fwds"] == 1
    assert st["mps_kernel_hits"] == 1
    assert get_dispatch_stats()["total_dispatches"] >= 1
    assert "metal.w8:linear:mps" in get_dispatch_stats()["dispatches"]

    # Dead weakref sweeping clears GC'd cache entries automatically.
    import gc

    tmp_w = torch.zeros(8, 32)
    tmp_k = ("lin", md._w8_tensor_key_part(tmp_w), ("none",), md.W8_FMT_E4M3_G32, md.W8_SCALE_UE8M0, md.W8_ROLE_GENERIC, False)
    _ = md._w8_get_or_pack_slab(tmp_k, (tmp_w,), lambda: md.w8_pack(tmp_w, role=md.W8_ROLE_GENERIC))
    assert md.w8_cache_stats()["cached_entries"] == 2
    del tmp_w
    gc.collect()
    assert md.w8_cache_stats()["cached_entries"] == 1

    # Verify afm.activate(backend="metal", precision="fast", ...) allows MPS targets even when
    # MetalAf2Backend declares exact-only precision.
    import ariax_formers as afm

    class _ExactMetalAf2:
        name = "metal"
        backend_name = "metal"
        supported_precisions = ("exact",)

        def is_available(self) -> bool:
            return True

        def is_device_supported(self) -> tuple[bool, str]:
            return True, "ok"

    with monkeypatch.context() as mp:
        mp.setattr(afm_backends, "select_af2_backend", lambda **_kw: _ExactMetalAf2())
        with afm.accelerated(backend="metal", precision="fast", strict=False, targets={"boltz2"}) as res:
            assert res["boltz2"].reason == "boltz2_not_installed"
        with pytest.raises(RuntimeError, match="boltz2_not_installed"):
            with afm.accelerated(backend="metal", precision="fast", strict=True, targets={"boltz2"}):
                pass
        with pytest.raises(ValueError, match="Unsupported precision 'fast'"):
            with afm.accelerated(backend="metal", precision="fast", strict=True, targets={"alphafold2"}):
                pass

    # Verify bridge source registers all 4 w8_* ops and exact dispatch keys.
    bridge_src = (REPO_ROOT / "csrc" / "torch_mps_ext" / "afm_torch_mps_bridge.mm").read_text(encoding="utf-8")
    for tok in (
        '#include "../metal_core/afm_metal_w8_v1.h"',
        'm.def("w8_capabilities() -> int");',
        'm.def("w8_query(',
        'm.def("w8_pack(',
        'm.def("w8_fwd(',
        'm.impl("w8_capabilities", &op_w8_capabilities);',
        'm.impl("w8_query", &op_w8_query);',
        'm.impl("w8_pack", &op_w8_pack);',
        'm.impl("w8_fwd", &op_w8_fwd);',
    ):
        assert tok in bridge_src, f"Missing {tok} in afm_torch_mps_bridge.mm"

    # Keep sys check clean for lazy imports.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import ariax_formers.metal._mps_dispatch; "
                "import ariax_formers.metal.mps_build; "
                "assert 'torch' not in sys.modules; "
                "assert 'jax' not in sys.modules; "
                "assert 'numpy' not in sys.modules"
            ),
        ],
        env={"PYTHONPATH": str(REPO_ROOT / "python")},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    md.reset_w8_cache_stats(clear_cache=True)


def _cpu_w8_dequant_ref(w_f32, bias_f32, fmt: int, scale_dtype: int, swiglu: bool, x_f32):
    """Exact CPU reference simulating W8A16 quantization error bounds."""
    import torch
    import torch.nn.functional as F

    out_f, in_f = w_f32.shape
    gsz = AFM_METAL_W8_GROUP_INT8 if fmt == AFM_METAL_W8_FMT_INT8_G128 else AFM_METAL_W8_GROUP_E4M3
    n_groups = (in_f + gsz - 1) // gsz
    padded_in = n_groups * gsz
    wp = F.pad(w_f32.float(), (0, padded_in - in_f)).reshape(out_f, n_groups, gsz)
    amax = wp.abs().amax(dim=-1, keepdim=True)
    if fmt == AFM_METAL_W8_FMT_INT8_G128:
        scale = (amax / 127.0).clamp(min=1e-12).to(torch.bfloat16).float()
        wq = torch.where(amax > 0, (wp / scale).round().clamp(-127, 127) * scale, torch.zeros_like(wp))
    else:
        if scale_dtype == AFM_METAL_W8_SCALE_UE8M0:
            raw_s = (amax / 448.0).clamp(min=2.0**-126)
            exp = torch.ceil(torch.log2(raw_s)).clamp(-126, 127)
            scale = torch.pow(2.0, exp)
        else:
            scale = (amax / 448.0).clamp(min=1e-12).to(torch.bfloat16).float()
        scaled = torch.where(amax > 0, (wp / scale).clamp(-448.0, 448.0), torch.zeros_like(wp))
        wq = scaled.to(torch.float8_e4m3fn).float() * scale
    w_deq = wq.reshape(out_f, padded_in)[:, :in_f]
    y = F.linear(x_f32.float(), w_deq, bias_f32.float() if bias_f32 is not None else None)
    if swiglu:
        half = out_f // 2
        y = F.silu(y[..., :half]) * y[..., half:]
    return y


@pytest.mark.skipif(not _mps_w8_op_available(), reason="Live MPS w8_* ops unavailable or disabled")
def test_gpu_mps_w8_capabilities():
    from ariax_formers.metal import _mps_dispatch as md

    caps = md.w8_capabilities()
    assert (caps & md.W8_CAP_BIT_INT8_G128) != 0
    assert (caps & md.W8_CAP_BIT_E4M3_G32) != 0


@pytest.mark.skipif(not _mps_w8_op_available(), reason="Live MPS w8_* ops unavailable or disabled")
@pytest.mark.parametrize(
    ("fmt", "scale_dtype", "rel_tol"),
    [
        (AFM_METAL_W8_FMT_INT8_G128, AFM_METAL_W8_SCALE_BF16, 2e-2),
        (AFM_METAL_W8_FMT_E4M3_G32, AFM_METAL_W8_SCALE_BF16, 5e-2),
        (AFM_METAL_W8_FMT_E4M3_G32, AFM_METAL_W8_SCALE_UE8M0, 5e-2),
    ],
)
@pytest.mark.parametrize("swiglu", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("force_sg", ["0", "1"])
@pytest.mark.parametrize("m_tok,k_dim,n_dim", [(1, 128, 64), (7, 33, 64), (16, 257, 130), (17, 128, 130), (65, 384, 512)])
def test_gpu_mps_w8_pack_fwd_parity(
    monkeypatch, fmt, scale_dtype, rel_tol, swiglu, has_bias, force_sg, m_tok, k_dim, n_dim
):
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.setenv("AFM_W8", "all")
    monkeypatch.setenv("AFM_METAL_FORCE_SG", force_sg)

    torch.manual_seed(42)
    w_cpu = torch.randn(n_dim, k_dim, dtype=torch.bfloat16) * 0.5
    b_cpu = torch.randn(n_dim, dtype=torch.float32) * 0.1 if has_bias else None
    x_cpu = torch.randn(m_tok, k_dim, dtype=torch.bfloat16)

    flags = REQUIRED_FLAGS
    if swiglu:
        flags |= AFM_METAL_W8_FLAG_SWIGLU
    if has_bias:
        flags |= AFM_METAL_W8_FLAG_HAS_BIAS
    flags |= AFM_METAL_W8_FLAG_OUT_FP32

    slab = md.w8_pack(
        w_cpu.to("mps"),
        src_bias=b_cpu.to("mps") if b_cpu is not None else None,
        format_id=fmt,
        scale_dtype=scale_dtype,
        flags=flags,
        role=AFM_METAL_W8_ROLE_GENERIC,
    )
    out = md.w8_fwd(
        x_cpu.to("mps"),
        slab,
        n_dim,
        k_dim,
        format_id=fmt,
        scale_dtype=scale_dtype,
        flags=flags,
        role=AFM_METAL_W8_ROLE_GENERIC,
    ).cpu()
    assert out.shape == (m_tok, n_dim // 2 if swiglu else n_dim)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()

    ref = _cpu_w8_dequant_ref(w_cpu.float(), b_cpu, fmt, scale_dtype, swiglu, x_cpu.float())
    rel_l2 = (out - ref).norm() / (ref.norm().clamp(min=1e-6))
    assert rel_l2.item() < rel_tol, f"rel_l2={rel_l2.item():.5f} >= {rel_tol}"


@pytest.mark.skipif(not _mps_w8_op_available(), reason="Live MPS w8_* ops unavailable or disabled")
@pytest.mark.parametrize("io_dtype_name", ["bfloat16", "float16", "float32"])
def test_gpu_mps_w8_dtypes_and_3d_batched(monkeypatch, io_dtype_name):
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.setenv("AFM_W8", "all")
    dt = getattr(torch, io_dtype_name)
    torch.manual_seed(7)
    w = (torch.randn(128, 160, dtype=dt) * 0.25).to("mps")
    x3 = torch.randn(2, 11, 160, dtype=dt).to("mps")
    out = md.w8_linear_mps(x3, w, fmt="e4m3_g32_bf16", out_dtype=dt, role=md.W8_ROLE_GENERIC)
    assert out.shape == (2, 11, 128)
    assert out.dtype == dt
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not _mps_w8_op_available(), reason="Live MPS w8_* ops unavailable or disabled")
def test_gpu_mps_w8_live_precision_firewall_and_ops_cache(monkeypatch):
    import torch
    from ariax_formers.metal import _mps_dispatch as md
    from ariax_formers.torch import ops as afm_ops

    ext = md._get_ext(require=True, auto_build=False)
    w = torch.randn(64, 128, device="mps", dtype=torch.bfloat16)
    x = torch.randn(4, 128, device="mps", dtype=torch.bfloat16)

    # Raw bridge firewall checks: env firewall, missing FAST_MODE, missing OPT_IN,
    # REQUIRES_GRAD flag & tensor.
    monkeypatch.setenv("AFM_PRECISION", "exact")
    monkeypatch.setenv("AFM_W8", "all")
    with pytest.raises(RuntimeError, match="AFM_METAL_W8_ERR_PRECISION_FIREWALL"):
        ext.w8_pack(w, None, AFM_METAL_W8_FMT_INT8_G128, AFM_METAL_W8_SCALE_BF16, REQUIRED_FLAGS, 0)
    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.delenv("AFM_W8", raising=False)
    with pytest.raises(RuntimeError, match="AFM_METAL_W8_ERR_PRECISION_FIREWALL"):
        ext.w8_pack(w, None, AFM_METAL_W8_FMT_INT8_G128, AFM_METAL_W8_SCALE_BF16, REQUIRED_FLAGS, 0)
    monkeypatch.setenv("AFM_W8", "all")
    with pytest.raises(RuntimeError):
        ext.w8_pack(w, None, AFM_METAL_W8_FMT_INT8_G128, AFM_METAL_W8_SCALE_BF16, AFM_METAL_W8_FLAG_OPT_IN, 0)
    with pytest.raises(RuntimeError):
        ext.w8_pack(w, None, AFM_METAL_W8_FMT_INT8_G128, AFM_METAL_W8_SCALE_BF16, AFM_METAL_W8_FLAG_FAST_MODE, 0)
    with pytest.raises(RuntimeError):
        ext.w8_pack(w, None, AFM_METAL_W8_FMT_INT8_G128, AFM_METAL_W8_SCALE_BF16, REQUIRED_FLAGS | AFM_METAL_W8_FLAG_REQUIRES_GRAD, 0)
    w_rg = w.clone().requires_grad_(True)
    with pytest.raises(RuntimeError):
        ext.w8_pack(w_rg, None, AFM_METAL_W8_FMT_INT8_G128, AFM_METAL_W8_SCALE_BF16, REQUIRED_FLAGS, 0)

    slab = ext.w8_pack(w, None, AFM_METAL_W8_FMT_INT8_G128, AFM_METAL_W8_SCALE_BF16, REQUIRED_FLAGS, 0)
    monkeypatch.setenv("AFM_PRECISION", "exact")
    with pytest.raises(RuntimeError, match="AFM_METAL_W8_ERR_PRECISION_FIREWALL"):
        ext.w8_fwd(x, slab, 64, 128, AFM_METAL_W8_FMT_INT8_G128, AFM_METAL_W8_SCALE_BF16, REQUIRED_FLAGS, 0)
    monkeypatch.setenv("AFM_PRECISION", "fast")
    x_rg = x.clone().requires_grad_(True)
    with pytest.raises(RuntimeError):
        ext.w8_fwd(x_rg, slab, 64, 128, AFM_METAL_W8_FMT_INT8_G128, AFM_METAL_W8_SCALE_BF16, REQUIRED_FLAGS, 0)

    # Exact mode MUST stay dense and never invoke W8A16.
    md.reset_w8_cache_stats(clear_cache=True)
    monkeypatch.setenv("AFM_PRECISION", "exact")
    monkeypatch.setenv("AFM_W8", "all")
    y_dense = md.w8_linear_mps(x, w, role=md.W8_ROLE_ESMC_QKV)
    assert y_dense.shape == (4, 64)
    assert md.w8_cache_stats()["fwds"] == 0

    # Opt-in AFM_PRECISION=fast + AFM_W8=esmc uses W8A16 and caches slab across calls.
    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.setenv("AFM_W8", "esmc")
    y1 = md.w8_linear_mps(x, w, role=md.W8_ROLE_ESMC_QKV, fmt="int8_g128")
    y2 = md.w8_linear_mps(x, w, role=md.W8_ROLE_ESMC_QKV, fmt="int8_g128")
    assert torch.allclose(y1, y2)
    st = md.w8_cache_stats()
    assert st["packs"] == 1 and st["hits"] == 1 and st["fwds"] == 2

    # Role mismatch declines back to dense.
    _ = md.w8_linear_mps(x, w, role=md.W8_ROLE_DIFF_QKV, fmt="int8_g128")
    assert md.w8_cache_stats()["fwds"] == 2

    # High-level torch/ops.py MPS routing.
    monkeypatch.setenv("AFM_W8", "all")
    op_slab = afm_ops.w8_pack_v1(w, format_id=AFM_METAL_W8_FMT_E4M3_G32, scale_dtype=AFM_METAL_W8_SCALE_UE8M0)
    op_out = afm_ops.w8_fwd_v1(x, op_slab, 64, 128, format_id=AFM_METAL_W8_FMT_E4M3_G32, scale_dtype=AFM_METAL_W8_SCALE_UE8M0)
    assert op_out.shape == (4, 64) and torch.isfinite(op_out).all()


@pytest.mark.skipif(not _mps_w8_op_available(), reason="Live MPS w8_* ops unavailable or disabled")
def test_gpu_mps_w8_nonfinite_weight_rejection(monkeypatch):
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.setenv("AFM_W8", "all")
    w_nan = torch.zeros(64, 128, device="mps", dtype=torch.bfloat16)
    w_nan[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="AFM_METAL_W8_ERR_NONFINITE_SCALE"):
        md.w8_pack(w_nan, format_id=AFM_METAL_W8_FMT_INT8_G128, scale_dtype=AFM_METAL_W8_SCALE_BF16, role=md.W8_ROLE_GENERIC)
    w_ok = torch.zeros(64, 128, device="mps", dtype=torch.bfloat16)
    b_inf = torch.zeros(64, device="mps", dtype=torch.float32)
    b_inf[3] = float("inf")
    with pytest.raises(RuntimeError, match="AFM_METAL_W8_ERR_NONFINITE_SCALE"):
        md.w8_pack(w_ok, src_bias=b_inf, format_id=AFM_METAL_W8_FMT_INT8_G128, scale_dtype=AFM_METAL_W8_SCALE_BF16, role=md.W8_ROLE_GENERIC)


@pytest.mark.skipif(not _mps_w8_op_available(), reason="Live MPS w8_* ops unavailable or disabled")
def test_gpu_mps_w8_direct_bias_metadata_inheritance(monkeypatch):
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.setenv("AFM_W8", "all")
    w = torch.zeros(64, 128, device="mps", dtype=torch.bfloat16)
    b = torch.full((64,), 2.5, device="mps", dtype=torch.float32)
    x = torch.zeros(3, 128, device="mps", dtype=torch.bfloat16)
    slab = md.w8_pack(w, src_bias=b, format_id=AFM_METAL_W8_FMT_INT8_G128, scale_dtype=AFM_METAL_W8_SCALE_BF16, role=md.W8_ROLE_GENERIC)
    out = md.w8_fwd(x, slab, 64, 128, format_id=AFM_METAL_W8_FMT_INT8_G128, scale_dtype=AFM_METAL_W8_SCALE_BF16, role=md.W8_ROLE_GENERIC)
    assert torch.allclose(out.cpu().float(), torch.full((3, 64), 2.5), atol=1e-2)
    with pytest.raises(ValueError, match="HAS_BIAS"):
        md.w8_fwd(x, slab, 64, 128, format_id=AFM_METAL_W8_FMT_INT8_G128, scale_dtype=AFM_METAL_W8_SCALE_BF16, flags=REQUIRED_FLAGS, role=md.W8_ROLE_GENERIC)


@pytest.mark.skipif(not _mps_w8_op_available(), reason="Live MPS w8_* ops unavailable or disabled")
def test_gpu_mps_w8_cond_trans_non_broadcasting_shape(monkeypatch):
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.setenv("AFM_W8", "diff")
    c_dim, cs_dim, h_dim = 64, 32, 128
    a = torch.randn(2, 1, c_dim, device="mps", dtype=torch.bfloat16)
    s = torch.randn(2, cs_dim, device="mps", dtype=torch.bfloat16)
    w_s = torch.randn(c_dim, cs_dim, device="mps", dtype=torch.bfloat16) * 0.1
    w_b = torch.randn(c_dim, cs_dim, device="mps", dtype=torch.bfloat16) * 0.1
    w_g = torch.randn(h_dim, c_dim, device="mps", dtype=torch.bfloat16) * 0.1
    w_v = torch.randn(h_dim, c_dim, device="mps", dtype=torch.bfloat16) * 0.1
    w_d = torch.randn(c_dim, h_dim, device="mps", dtype=torch.bfloat16) * 0.1
    w_og = torch.randn(c_dim, cs_dim, device="mps", dtype=torch.bfloat16) * 0.1
    out = md.cond_trans_w8_fwd(a, s, w_s, w_b, w_g, w_v, w_d, w_og)
    assert out is not None and out.shape == (2, 1, c_dim) and torch.isfinite(out).all()


@pytest.mark.skipif(not _mps_w8_op_available(), reason="Live MPS w8_* ops unavailable or disabled")
def test_gpu_mps_w8_swiglu_bias_length_rejection(monkeypatch):
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.setenv("AFM_W8", "all")
    h_dim, in_f = 64, 128
    x = torch.randn(2, in_f, device="mps", dtype=torch.bfloat16)
    wg = torch.randn(h_dim, in_f, device="mps", dtype=torch.bfloat16) * 0.1
    wu = torch.randn(h_dim, in_f, device="mps", dtype=torch.bfloat16) * 0.1
    bg_bad = torch.zeros(h_dim - 1, device="mps", dtype=torch.float32)
    bu_bad = torch.zeros(h_dim + 1, device="mps", dtype=torch.float32)
    with pytest.raises(ValueError, match="bias_gate"):
        md.w8_swiglu_mps(x, wg, wu, b_gate=bg_bad, b_up=bu_bad, role=md.W8_ROLE_GENERIC)
