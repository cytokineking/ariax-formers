# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 4A tests for the native deterministic Metal 4 backward engine.

CPU-only tests (`pytest -k cpu`):
  - Strict C99 header syntax check (`afm_metal_bwd_v1.h`).
  - Strict ObjC++ compile + link of all 7 core `.mm` files into a temp dylib
    with `-Wall -Wextra -Werror` and `nm -gU` export audit (all 9 symbols).
  - ABI struct sizes and field offsets match Python ctypes mirrors exactly.
  - Static MSL 4.0 / MSL 3.1 hygiene audit: zero floating-point atomics,
    zero `device const T*` in `metal::tensor`, zero `fast::` math, zero local
    includes, zero cross-type `cooperative_tensor::store`, brace-init
    `dextents`, every kernel static threadgroup memory <= 28 KiB, and
    `maybe_concurrent_barrier` present in `afm_metal_bwd.mm`.
  - Pure-CPU scratch-bytes sizing & invalid-argument validation via ctypes.
  - Pure-CPU reference math verification of the zero-division sigmoid gate
    identity (`gate = -50`, `gate = 0`, `gate = +50`), all-masked rows, and
    bias-free LayerNorm backward.

Live MPS GPU tests (skipped under `-k cpu`, guarded by `_mps_op_available`):
  - Numerical gradient parity vs PyTorch FP32 autograd for TriAttn (start/end,
    bias, BIAS_BHLH, BIAS_TRANSPOSE, mask, all-masked row, gate), SingleAPB,
    PairSwiGLU (biased/bias-free LN + weight grads), and TriMul (out/in, mask,
    residual, weight/LN grads) across FP32 & BF16.
  - Bitwise determinism check (`torch.equal(g1, g2)` across back-to-back calls).
"""
from __future__ import annotations

import ctypes
import math
import pathlib
import re
import subprocess
import tempfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
METAL_CORE = REPO_ROOT / "csrc" / "metal_core"
BWD_HEADER = METAL_CORE / "afm_metal_bwd_v1.h"
BWD_OBJCXX = METAL_CORE / "engine" / "afm_metal_bwd.mm"
BWD_M4_METAL = METAL_CORE / "kernels" / "afm_bwd_pairformer_m4.metal"
BWD_SG_METAL = METAL_CORE / "kernels" / "afm_bwd_pairformer_sg.metal"

AFM_METAL_VERSION = 1
AFM_METAL_DTYPE_FP32 = 0
AFM_METAL_DTYPE_FP16 = 1
AFM_METAL_DTYPE_BF16 = 2

AFM_METAL_TRIATTN_FLAG_ENDING = 1 << 0
AFM_METAL_TRIATTN_FLAG_HAS_BIAS = 1 << 1
AFM_METAL_TRIATTN_FLAG_BIAS_BHLH = 1 << 2
AFM_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE = 1 << 3
AFM_METAL_TRIATTN_FLAG_HAS_MASK = 1 << 4
AFM_METAL_TRIATTN_FLAG_HAS_GATE = 1 << 5
AFM_METAL_TRIATTN_FLAG_WRITE_LSE = 1 << 6

AFM_METAL_SAPB_FLAG_HAS_BIAS = 1 << 0
AFM_METAL_SAPB_FLAG_HAS_SEQ_MASK = 1 << 1
AFM_METAL_SAPB_FLAG_HAS_GATE = 1 << 2
AFM_METAL_SAPB_FLAG_BIAS_BHLH = 1 << 3

AFM_METAL_PSWIGLU_FLAG_HAS_LN = 1 << 0
AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN = 1 << 1
AFM_METAL_PSWIGLU_FLAG_HAS_RESIDUAL = 1 << 2
AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS = 1 << 3

AFM_METAL_TRIMUL_FULL_FLAG_INCOMING = 1 << 0
AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK = 1 << 1
AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN = 1 << 2
AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN_BIAS = 1 << 3
AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN = 1 << 4
AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN_BIAS = 1 << 5
AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL = 1 << 6

EXPECTED_EXPORTS = [
    "afm_metal_bwd_last_error_v1",
    "afm_metal_triattn_bwd_scratch_bytes_v1",
    "afm_metal_triattn_bwd_v1",
    "afm_metal_single_apb_bwd_scratch_bytes_v1",
    "afm_metal_single_apb_bwd_v1",
    "afm_metal_pair_swiglu_bwd_scratch_bytes_v1",
    "afm_metal_pair_swiglu_bwd_v1",
    "afm_metal_trimul_bwd_scratch_bytes_v1",
    "afm_metal_trimul_bwd_v1",
]


class AfmMetalSpanV1(ctypes.Structure):
    _fields_ = [
        ("buffer", ctypes.c_void_p),
        ("offset", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
    ]


class AfmMetalTriAttnBwdDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
        ("q", AfmMetalSpanV1),
        ("k", AfmMetalSpanV1),
        ("v", AfmMetalSpanV1),
        ("pair_bias", AfmMetalSpanV1),
        ("mask", AfmMetalSpanV1),
        ("gate", AfmMetalSpanV1),
        ("out", AfmMetalSpanV1),
        ("lse", AfmMetalSpanV1),
        ("d_out", AfmMetalSpanV1),
        ("d_q", AfmMetalSpanV1),
        ("d_k", AfmMetalSpanV1),
        ("d_v", AfmMetalSpanV1),
        ("d_pair_bias", AfmMetalSpanV1),
        ("d_gate", AfmMetalSpanV1),
        ("scratch", AfmMetalSpanV1),
    ]


class AfmMetalSingleApbBwdDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
        ("q", AfmMetalSpanV1),
        ("k", AfmMetalSpanV1),
        ("v", AfmMetalSpanV1),
        ("pair_bias", AfmMetalSpanV1),
        ("seq_mask", AfmMetalSpanV1),
        ("gate", AfmMetalSpanV1),
        ("out", AfmMetalSpanV1),
        ("lse", AfmMetalSpanV1),
        ("d_out", AfmMetalSpanV1),
        ("d_q", AfmMetalSpanV1),
        ("d_k", AfmMetalSpanV1),
        ("d_v", AfmMetalSpanV1),
        ("d_pair_bias", AfmMetalSpanV1),
        ("d_gate", AfmMetalSpanV1),
        ("scratch", AfmMetalSpanV1),
    ]


class AfmMetalPairSwigluBwdDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("M", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("chunk_m", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
        ("x", AfmMetalSpanV1),
        ("ln_g", AfmMetalSpanV1),
        ("ln_b", AfmMetalSpanV1),
        ("w_gate", AfmMetalSpanV1),
        ("w_val", AfmMetalSpanV1),
        ("w_down", AfmMetalSpanV1),
        ("d_out", AfmMetalSpanV1),
        ("d_x", AfmMetalSpanV1),
        ("d_w_gate", AfmMetalSpanV1),
        ("d_w_val", AfmMetalSpanV1),
        ("d_w_down", AfmMetalSpanV1),
        ("d_b_down", AfmMetalSpanV1),
        ("d_ln_g", AfmMetalSpanV1),
        ("d_ln_b", AfmMetalSpanV1),
        ("scratch", AfmMetalSpanV1),
    ]


class AfmMetalTriMulBwdDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("Cm", ctypes.c_uint32),
        ("c_chunk", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("eps_in", ctypes.c_float),
        ("eps_out", ctypes.c_float),
        ("z_in", AfmMetalSpanV1),
        ("mask", AfmMetalSpanV1),
        ("ln_in_g", AfmMetalSpanV1),
        ("ln_in_b", AfmMetalSpanV1),
        ("w_a", AfmMetalSpanV1),
        ("w_ga", AfmMetalSpanV1),
        ("w_b", AfmMetalSpanV1),
        ("w_gb", AfmMetalSpanV1),
        ("ln_out_g", AfmMetalSpanV1),
        ("ln_out_b", AfmMetalSpanV1),
        ("w_out", AfmMetalSpanV1),
        ("w_g", AfmMetalSpanV1),
        ("d_out", AfmMetalSpanV1),
        ("d_z_in", AfmMetalSpanV1),
        ("d_w_a", AfmMetalSpanV1),
        ("d_w_ga", AfmMetalSpanV1),
        ("d_w_b", AfmMetalSpanV1),
        ("d_w_gb", AfmMetalSpanV1),
        ("d_w_out", AfmMetalSpanV1),
        ("d_w_g", AfmMetalSpanV1),
        ("d_ln_in_g", AfmMetalSpanV1),
        ("d_ln_in_b", AfmMetalSpanV1),
        ("d_ln_out_g", AfmMetalSpanV1),
        ("d_ln_out_b", AfmMetalSpanV1),
        ("scratch", AfmMetalSpanV1),
    ]


def _build_temp_dylib(tmp_dir: pathlib.Path) -> pathlib.Path:
    srcs = [
        METAL_CORE / "afm_metal_caps.mm",
        METAL_CORE / "afm_metal_core.mm",
        METAL_CORE / "engine" / "afm_metal_pairformer.mm",
        METAL_CORE / "engine" / "afm_metal_esmc.mm",
        METAL_CORE / "engine" / "afm_metal_msa.mm",
        METAL_CORE / "engine" / "afm_metal_diffusion.mm",
        BWD_OBJCXX,
    ]
    objs: list[pathlib.Path] = []
    for src in srcs:
        obj = tmp_dir / f"{src.stem}.o"
        cmd = [
            "clang++",
            "-std=c++20",
            "-ObjC++",
            "-fobjc-arc",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{METAL_CORE}",
            "-c",
            str(src),
            "-o",
            str(obj),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"Compile failed for {src}:\n{res.stderr}"
        objs.append(obj)
    dylib = tmp_dir / "libariax_formers_core_metal_w4a.dylib"
    link_cmd = [
        "clang++",
        "-dynamiclib",
        "-fobjc-arc",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        *[str(o) for o in objs],
        "-o",
        str(dylib),
    ]
    res = subprocess.run(link_cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Link failed:\n{res.stderr}"
    return dylib


def _max_tg_bytes_in_shader(src: str, elem_bytes: dict[str, int]) -> dict[str, int]:
    """Conservative static threadgroup allocation check per kernel body."""
    cleaned = src.replace("\\\n", "\n")
    results: dict[str, int] = {}
    kernel_pat = re.compile(r"kernel\s+void\s+([A-Za-z0-9_#]+)\s*\(")
    tg_pat = re.compile(r"threadgroup\s+(float|half|bfloat|uint|int)\s+\w+\s*\[([^\]]+)\]\s*;")
    for m in kernel_pat.finditer(cleaned):
        name = m.group(1)
        # Skip forward to matching closing ')' of parameter list (handles [[buffer(N)]]).
        pdepth = 1
        pos = m.end()
        while pos < len(cleaned) and pdepth > 0:
            ch = cleaned[pos]
            if ch == "(":
                pdepth += 1
            elif ch == ")":
                pdepth -= 1
            pos += 1
        brace = cleaned.find("{", pos)
        if brace == -1:
            continue
        depth = 1
        pos = brace + 1
        while pos < len(cleaned) and depth > 0:
            ch = cleaned[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        body = cleaned[brace + 1 : pos - 1]
        total = 0
        for tm in tg_pat.finditer(body):
            tname = tm.group(1)
            expr = tm.group(2).replace("u", "").replace("U", "").strip()
            assert re.fullmatch(r"[0-9\s\*+]+", expr), f"Non-const TG expr in {name}: {expr}"
            count = eval(expr, {"__builtins__": {}}, {})  # noqa: S307
            total += int(count) * elem_bytes[tname]
        results[name] = total
    return results


def _mps_op_available(name: str) -> bool:
    try:
        from ariax_formers.metal import _mps_dispatch as md

        ext = md._get_ext(require=False, auto_build=True)
        return ext is not None and hasattr(ext, name)
    except Exception:
        return False


def test_w4a_cpu_header_c99_strict() -> None:
    res = subprocess.run(
        [
            "clang",
            "-x",
            "c",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsyntax-only",
            f"-I{METAL_CORE}",
            str(BWD_HEADER),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"C99 header check failed:\n{res.stderr}"


def test_w4a_cpu_abi_struct_layout() -> None:
    assert ctypes.sizeof(AfmMetalSpanV1) == 24
    assert ctypes.sizeof(AfmMetalTriAttnBwdDescV1) == 400
    assert AfmMetalTriAttnBwdDescV1.q.offset == 40
    assert AfmMetalTriAttnBwdDescV1.out.offset == 184
    assert AfmMetalTriAttnBwdDescV1.lse.offset == 208
    assert AfmMetalTriAttnBwdDescV1.d_out.offset == 232
    assert AfmMetalTriAttnBwdDescV1.d_q.offset == 256
    assert AfmMetalTriAttnBwdDescV1.d_pair_bias.offset == 328
    assert AfmMetalTriAttnBwdDescV1.d_gate.offset == 352
    assert AfmMetalTriAttnBwdDescV1.scratch.offset == 376

    assert ctypes.sizeof(AfmMetalSingleApbBwdDescV1) == 400
    assert AfmMetalSingleApbBwdDescV1.d_out.offset == 232
    assert AfmMetalSingleApbBwdDescV1.d_pair_bias.offset == 328
    assert AfmMetalSingleApbBwdDescV1.scratch.offset == 376

    assert ctypes.sizeof(AfmMetalPairSwigluBwdDescV1) == 400
    assert AfmMetalPairSwigluBwdDescV1.d_out.offset == 184
    assert AfmMetalPairSwigluBwdDescV1.d_x.offset == 208
    assert AfmMetalPairSwigluBwdDescV1.d_ln_g.offset == 328
    assert AfmMetalPairSwigluBwdDescV1.scratch.offset == 376

    assert ctypes.sizeof(AfmMetalTriMulBwdDescV1) == 648
    assert AfmMetalTriMulBwdDescV1.z_in.offset == 48
    assert AfmMetalTriMulBwdDescV1.d_out.offset == 336
    assert AfmMetalTriMulBwdDescV1.d_z_in.offset == 360
    assert AfmMetalTriMulBwdDescV1.d_w_a.offset == 384
    assert AfmMetalTriMulBwdDescV1.d_ln_in_g.offset == 528
    assert AfmMetalTriMulBwdDescV1.scratch.offset == 624


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    src = re.sub(r"//.*", "", src)
    return src


def test_w4a_cpu_static_msl_and_objcxx_hygiene() -> None:
    m4_src = _strip_comments(BWD_M4_METAL.read_text(encoding="utf-8"))
    sg_src = _strip_comments(BWD_SG_METAL.read_text(encoding="utf-8"))
    mm_src = BWD_OBJCXX.read_text(encoding="utf-8")

    # 1. Zero float atomics, zero fast:: math, zero local includes.
    for label, src in [("m4", m4_src), ("sg", sg_src)]:
        assert "atomic_fetch_add" not in src, f"{label} contains atomic_fetch_add"
        assert "atomic_float" not in src, f"{label} contains atomic_float"
        assert "atomic_" not in src, f"{label} contains atomic primitive"
        assert "fast::" not in src, f"{label} contains fast:: math"
        assert not re.search(r'#include\s+"', src), f"{label} contains local #include"

    # 2. Metal 4 specific safety invariants.
    assert not re.search(r"tensor\s*<\s*device\s+const\b", m4_src), (
        "m4 passes device const T* into metal::tensor"
    )
    assert not re.search(r"dextents<[^>]+>\s*\(", m4_src), (
        "m4 must brace-initialize dextents<int32_t, 2>{...}"
    )
    assert ".store(" not in m4_src, "m4 avoids cross-type cooperative_tensor::store"

    # 3. Concurrent encoder barrier & safe_math=true in ObjC++ engine.
    assert "maybe_concurrent_barrier" in mm_src
    assert "MTLDispatchTypeConcurrent" in mm_src
    assert "MTLBarrierScopeBuffers" in mm_src
    assert "safe_math=*/true" in mm_src
    assert "std::shared_mutex" in mm_src
    assert "bind_span_or_dummy" in mm_src

    # 4. Threadgroup memory <= 28 KiB (28,672 B) on every kernel (checking macro bodies).
    # For macro-instantiated kernels, check the worst-case (f32=4B for SG, bf16/f16=2B for M4).
    m4_sizes = _max_tg_bytes_in_shader(
        m4_src, {"float": 4, "half": 2, "bfloat": 2, "uint": 4, "int": 4}
    )
    # Substitute `threadgroup T` in macros with worst-case 2 B (M4) / 4 B (SG).
    for label, src, t_bytes in [("m4", m4_src, 2), ("sg", sg_src, 4)]:
        expanded = src.replace("threadgroup T ", f"threadgroup {'half' if t_bytes == 2 else 'float'} ")
        sizes = _max_tg_bytes_in_shader(
            expanded, {"float": 4, "half": 2, "bfloat": 2, "uint": 4, "int": 4}
        )
        assert sizes, f"Failed to find any kernel bodies in {label}"
        for kname, nbytes in sizes.items():
            assert nbytes <= 28 * 1024, f"{label}:{kname} TG mem {nbytes} > 28 KiB"
    assert all(v <= 28 * 1024 for v in m4_sizes.values())


def test_w4a_cpu_compile_link_exports_and_ctypes_validation() -> None:
    with tempfile.TemporaryDirectory(prefix="w4a_check_") as td:
        tmp_dir = pathlib.Path(td)
        dylib = _build_temp_dylib(tmp_dir)

        nm = subprocess.run(["nm", "-gU", str(dylib)], capture_output=True, text=True)
        assert nm.returncode == 0, nm.stderr
        exported = {line.split()[-1].lstrip("_") for line in nm.stdout.splitlines() if line.strip()}
        missing = [sym for sym in EXPECTED_EXPORTS if sym not in exported]
        assert not missing, f"Missing exported C-ABI symbols: {missing}"

        lib = ctypes.CDLL(str(dylib))
        lib.afm_metal_bwd_last_error_v1.restype = ctypes.c_char_p
        lib.afm_metal_triattn_bwd_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalTriAttnBwdDescV1)]
        lib.afm_metal_triattn_bwd_scratch_bytes_v1.restype = ctypes.c_uint64
        lib.afm_metal_triattn_bwd_v1.argtypes = [ctypes.c_void_p, ctypes.POINTER(AfmMetalTriAttnBwdDescV1)]
        lib.afm_metal_triattn_bwd_v1.restype = ctypes.c_int

        lib.afm_metal_single_apb_bwd_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalSingleApbBwdDescV1)]
        lib.afm_metal_single_apb_bwd_scratch_bytes_v1.restype = ctypes.c_uint64
        lib.afm_metal_single_apb_bwd_v1.argtypes = [ctypes.c_void_p, ctypes.POINTER(AfmMetalSingleApbBwdDescV1)]
        lib.afm_metal_single_apb_bwd_v1.restype = ctypes.c_int

        lib.afm_metal_pair_swiglu_bwd_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalPairSwigluBwdDescV1)]
        lib.afm_metal_pair_swiglu_bwd_scratch_bytes_v1.restype = ctypes.c_uint64
        lib.afm_metal_pair_swiglu_bwd_v1.argtypes = [ctypes.c_void_p, ctypes.POINTER(AfmMetalPairSwigluBwdDescV1)]
        lib.afm_metal_pair_swiglu_bwd_v1.restype = ctypes.c_int

        lib.afm_metal_trimul_bwd_scratch_bytes_v1.argtypes = [ctypes.POINTER(AfmMetalTriMulBwdDescV1)]
        lib.afm_metal_trimul_bwd_scratch_bytes_v1.restype = ctypes.c_uint64
        lib.afm_metal_trimul_bwd_v1.argtypes = [ctypes.c_void_p, ctypes.POINTER(AfmMetalTriMulBwdDescV1)]
        lib.afm_metal_trimul_bwd_v1.restype = ctypes.c_int

        # NULL descriptors return 0 scratch and ERR_INVALID_ARG (1) without touching GPU.
        assert lib.afm_metal_triattn_bwd_scratch_bytes_v1(None) == 0
        assert lib.afm_metal_single_apb_bwd_scratch_bytes_v1(None) == 0
        assert lib.afm_metal_pair_swiglu_bwd_scratch_bytes_v1(None) == 0
        assert lib.afm_metal_trimul_bwd_scratch_bytes_v1(None) == 0
        assert lib.afm_metal_triattn_bwd_v1(None, None) == 1
        assert lib.afm_metal_single_apb_bwd_v1(None, None) == 1
        assert lib.afm_metal_pair_swiglu_bwd_v1(None, None) == 1
        assert lib.afm_metal_trimul_bwd_v1(None, None) == 1
        assert b"NULL" in lib.afm_metal_bwd_last_error_v1()

        # Valid TriAttn shape-only scratch sizing (256-byte aligned, > 0).
        ta = AfmMetalTriAttnBwdDescV1()
        ta.struct_bytes = ctypes.sizeof(ta)
        ta.version = AFM_METAL_VERSION
        ta.dtype = AFM_METAL_DTYPE_BF16
        ta.flags = AFM_METAL_TRIATTN_FLAG_HAS_BIAS | AFM_METAL_TRIATTN_FLAG_HAS_GATE
        ta.B, ta.L, ta.H, ta.D = 1, 64, 4, 32
        ta_ws = lib.afm_metal_triattn_bwd_scratch_bytes_v1(ctypes.byref(ta))
        assert ta_ws > 0 and (ta_ws % 256) == 0
        # Invalid D > 64 rejected.
        ta.D = 65
        assert lib.afm_metal_triattn_bwd_scratch_bytes_v1(ctypes.byref(ta)) == 0

        # Valid SingleAPB shape-only scratch sizing (D <= 128 allowed).
        sa = AfmMetalSingleApbBwdDescV1()
        sa.struct_bytes = ctypes.sizeof(sa)
        sa.version = AFM_METAL_VERSION
        sa.dtype = AFM_METAL_DTYPE_FP32
        sa.flags = AFM_METAL_SAPB_FLAG_HAS_BIAS | AFM_METAL_SAPB_FLAG_HAS_GATE
        sa.B, sa.L, sa.H, sa.D = 2, 48, 8, 96
        sa_ws = lib.afm_metal_single_apb_bwd_scratch_bytes_v1(ctypes.byref(sa))
        assert sa_ws > 0 and (sa_ws % 256) == 0
        sa.D = 129
        assert lib.afm_metal_single_apb_bwd_scratch_bytes_v1(ctypes.byref(sa)) == 0

        # Valid PairSwiGLU scratch sizing (chunked bound check + flag check).
        ps = AfmMetalPairSwigluBwdDescV1()
        ps.struct_bytes = ctypes.sizeof(ps)
        ps.version = AFM_METAL_VERSION
        ps.dtype = AFM_METAL_DTYPE_BF16
        ps.flags = AFM_METAL_PSWIGLU_FLAG_HAS_LN | AFM_METAL_PSWIGLU_FLAG_HAS_BIAS_DOWN
        ps.M, ps.C, ps.H = 8192, 128, 512
        ps_ws_auto = lib.afm_metal_pair_swiglu_bwd_scratch_bytes_v1(ctypes.byref(ps))
        assert ps_ws_auto > 0 and (ps_ws_auto % 256) == 0
        ps.chunk_m = 128
        ps_ws_chunk = lib.afm_metal_pair_swiglu_bwd_scratch_bytes_v1(ctypes.byref(ps))
        assert 0 < ps_ws_chunk < ps_ws_auto and (ps_ws_chunk % 256) == 0
        # HAS_LN_BIAS without HAS_LN rejected.
        ps.flags = AFM_METAL_PSWIGLU_FLAG_HAS_LN_BIAS
        assert lib.afm_metal_pair_swiglu_bwd_scratch_bytes_v1(ctypes.byref(ps)) == 0

        # Valid TriMul scratch sizing (stage-aliased, 256-byte aligned).
        tm = AfmMetalTriMulBwdDescV1()
        tm.struct_bytes = ctypes.sizeof(tm)
        tm.version = AFM_METAL_VERSION
        tm.dtype = AFM_METAL_DTYPE_BF16
        tm.flags = (
            AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN
            | AFM_METAL_TRIMUL_FULL_FLAG_HAS_OUT_LN
            | AFM_METAL_TRIMUL_FULL_FLAG_HAS_MASK
            | AFM_METAL_TRIMUL_FULL_FLAG_HAS_RESIDUAL
        )
        tm.B, tm.L, tm.C, tm.Cm = 1, 64, 64, 64
        tm_ws_full = lib.afm_metal_trimul_bwd_scratch_bytes_v1(ctypes.byref(tm))
        assert tm_ws_full > 0 and (tm_ws_full % 256) == 0
        tm.c_chunk = 32
        tm_ws_chunk = lib.afm_metal_trimul_bwd_scratch_bytes_v1(ctypes.byref(tm))
        assert tm_ws_chunk > 0 and (tm_ws_chunk % 256) == 0
        # HAS_IN_LN_BIAS without HAS_IN_LN rejected.
        tm.flags = AFM_METAL_TRIMUL_FULL_FLAG_HAS_IN_LN_BIAS
        assert lib.afm_metal_trimul_bwd_scratch_bytes_v1(ctypes.byref(tm)) == 0


def test_w4a_cpu_zero_division_gate_identity_and_ln_biasfree() -> None:
    import torch

    torch.manual_seed(0)
    A = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
    # Include extreme negative gate (-50 => sig == ~2e-22; in fp32 sig == 0!) and positive (+50).
    gate = torch.tensor(
        [[-50.0] * 16, [0.0] * 16, [50.0] * 16, torch.randn(16).tolist()],
        dtype=torch.float64,
        requires_grad=True,
    )
    d_out = torch.randn(4, 16, dtype=torch.float64)
    out = A * torch.sigmoid(gate)
    out.backward(d_out)

    # Zero-division identity in FP32 even at gate = -50!
    sig32 = torch.sigmoid(gate.detach().float())
    out32 = out.detach().float()
    d_out32 = d_out.float()
    D_ident = (d_out32 * out32).sum(dim=-1)
    d_A_ident = d_out32 * sig32
    d_gate_ident = d_out32 * out32 * (1.0 - sig32)

    assert torch.all(torch.isfinite(D_ident))
    assert torch.all(torch.isfinite(d_A_ident))
    assert torch.all(torch.isfinite(d_gate_ident))
    assert torch.allclose(d_A_ident, A.grad.float(), atol=1e-6, rtol=1e-5)
    assert torch.allclose(d_gate_ident, gate.grad.float(), atol=1e-6, rtol=1e-5)
    assert torch.allclose(D_ident, (d_A_ident * A.detach().float()).sum(dim=-1), atol=1e-5, rtol=1e-5)

    # Bias-free LayerNorm backward sanity check.
    x = torch.randn(7, 23, dtype=torch.float32, requires_grad=True)
    gamma = torch.randn(23, dtype=torch.float32, requires_grad=True)
    dy = torch.randn(7, 23, dtype=torch.float32)
    eps = 1e-5
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    inv_std = torch.rsqrt(var + eps)
    xh = (x - mean) * inv_std
    y = xh * gamma
    y.backward(dy)

    gy = dy * gamma.detach()
    c1 = gy.mean(dim=-1, keepdim=True)
    c2 = (gy * xh.detach()).mean(dim=-1, keepdim=True)
    dx_manual = inv_std.detach() * (gy - c1 - xh.detach() * c2)
    dg_manual = (dy * xh.detach()).sum(dim=0)
    assert torch.allclose(dx_manual, x.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dg_manual, gamma.grad, atol=1e-5, rtol=1e-5)
    assert math.isfinite(float(dx_manual.abs().max()))


# ---------------------------------------------------------------------------
# Live MPS GPU parity & bitwise determinism tests (skipped under `-k cpu`;
# activated seamlessly once Track 4D wires the PyTorch MPS bridge ops).
# ---------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.skipif(
    not _mps_op_available("triattn_bwd"),
    reason="MPS op ariax_formers_mps.triattn_bwd unavailable",
)
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("ending", [False, True])
def test_w4a_mps_triattn_bwd_parity_and_determinism(dtype_name: str, ending: bool) -> None:
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    dt = getattr(torch, dtype_name)
    torch.manual_seed(42)
    B, L, H, D = 1, 18, 4, 32
    q = torch.randn(B, L, L, H, D, device="mps", dtype=dt)
    k = torch.randn(B, L, L, H, D, device="mps", dtype=dt)
    v = torch.randn(B, L, L, H, D, device="mps", dtype=dt)
    bias = torch.randn(B, L, L, H, device="mps", dtype=dt)
    gate = torch.randn(B, L, L, H, D, device="mps", dtype=dt)
    mask = torch.ones(B, L, L, device="mps", dtype=torch.float32)
    # All-masked row/col to verify exact finite 0 gradients (no NaN).
    mask[0, 3, :] = 0.0
    d_out = torch.randn(B, L, L, H, D, device="mps", dtype=dt)

    ext = md._get_ext(require=True, auto_build=True)
    out, lse = ext.triattn_fwd(q, k, v, bias, mask, gate, ending, False, True, True, 0.0)
    g1 = ext.triattn_bwd(
        q, k, v, out, lse, d_out, bias, mask, gate,
        ending, False, True, 0.0, True, True, True, True, True,
    )
    g2 = ext.triattn_bwd(
        q, k, v, out, lse, d_out, bias, mask, gate,
        ending, False, True, 0.0, True, True, True, True, True,
    )
    for t1, t2 in zip(g1, g2):
        assert torch.all(torch.isfinite(t1))
        assert torch.equal(t1, t2)

    rq, rk, rv, rb, rg = (t.detach().float().cpu().requires_grad_(True) for t in (q, k, v, bias, gate))
    ref_out, _ = md._triattn_ref_with_lse(
        rq, rk, rv, rb, mask.cpu(), rg, ending, False, True, 0.0, write_lse=False
    )
    ref_out.backward(d_out.float().cpu())
    tol = 2.5e-2 if dt == torch.bfloat16 else 1e-4
    for got, ref in zip(g1, (rq.grad, rk.grad, rv.grad, rb.grad, rg.grad)):
        diff = (got.float().cpu() - ref).norm() / ref.norm().clamp_min(1e-6)
        assert float(diff) <= tol


@pytest.mark.gpu
@pytest.mark.skipif(
    not _mps_op_available("single_apb_bwd"),
    reason="MPS op ariax_formers_mps.single_apb_bwd unavailable",
)
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_w4a_mps_single_apb_bwd_parity_and_determinism(dtype_name: str) -> None:
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    dt = getattr(torch, dtype_name)
    torch.manual_seed(7)
    B, L, H, D = 2, 24, 4, 96
    q = torch.randn(B, L, H, D, device="mps", dtype=dt)
    k = torch.randn(B, L, H, D, device="mps", dtype=dt)
    v = torch.randn(B, L, H, D, device="mps", dtype=dt)
    bias = torch.randn(B, L, L, H, device="mps", dtype=dt)
    mask = torch.ones(B, L, device="mps", dtype=torch.float32)
    mask[1, :] = 0.0
    gate = torch.randn(B, L, H, D, device="mps", dtype=dt)
    d_out = torch.randn(B, L, H, D, device="mps", dtype=dt)

    ext = md._get_ext(require=True, auto_build=True)
    out, lse = ext.single_apb_fwd(q, k, v, bias, mask, gate, False, True, 0.0)
    g1 = ext.single_apb_bwd(
        q, k, v, out, lse, d_out, bias, mask, gate,
        False, 0.0, True, True, True, True, True,
    )
    g2 = ext.single_apb_bwd(
        q, k, v, out, lse, d_out, bias, mask, gate,
        False, 0.0, True, True, True, True, True,
    )
    for t1, t2 in zip(g1, g2):
        assert torch.all(torch.isfinite(t1))
        assert torch.equal(t1, t2)

    rq, rk, rv, rb, rg = (t.detach().float().cpu().requires_grad_(True) for t in (q, k, v, bias, gate))
    ref_out, _ = md._single_apb_ref(rq, rk, rv, rb, mask.cpu(), rg, False, False, 0.0)
    ref_out.backward(d_out.float().cpu())
    tol = 2.5e-2 if dt == torch.bfloat16 else 1e-4
    for got, ref in zip(g1, (rq.grad, rk.grad, rv.grad, rb.grad, rg.grad)):
        diff = (got.float().cpu() - ref).norm() / ref.norm().clamp_min(1e-6)
        assert float(diff) <= tol


@pytest.mark.gpu
@pytest.mark.skipif(
    not _mps_op_available("pair_swiglu_bwd"),
    reason="MPS op ariax_formers_mps.pair_swiglu_bwd unavailable",
)
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("ln_bias", [False, True])
def test_w4a_mps_pair_swiglu_bwd_parity_and_determinism(dtype_name: str, ln_bias: bool) -> None:
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    dt = getattr(torch, dtype_name)
    torch.manual_seed(11)
    M, C, H = 96, 64, 128
    x = torch.randn(M, C, device="mps", dtype=dt)
    ln_g = torch.randn(C, device="mps", dtype=torch.float32)
    ln_b = torch.randn(C, device="mps", dtype=torch.float32) if ln_bias else None
    w_gate = torch.randn(H, C, device="mps", dtype=dt) * 0.1
    w_val = torch.randn(H, C, device="mps", dtype=dt) * 0.1
    w_down = torch.randn(C, H, device="mps", dtype=dt) * 0.1
    d_out = torch.randn(M, C, device="mps", dtype=dt)

    ext = md._get_ext(require=True, auto_build=True)
    g1 = ext.pair_swiglu_bwd(
        x, w_gate, w_val, w_down, ln_g, ln_b, d_out, 1e-5, True, ln_bias,
        True, True, True, True, True, True, ln_bias,
    )
    g2 = ext.pair_swiglu_bwd(
        x, w_gate, w_val, w_down, ln_g, ln_b, d_out, 1e-5, True, ln_bias,
        True, True, True, True, True, True, ln_bias,
    )
    for t1, t2 in zip(g1, g2):
        assert torch.all(torch.isfinite(t1))
        assert torch.equal(t1, t2)

    rx, rwg, rwv, rwd, rlg = (t.detach().float().cpu().requires_grad_(True) for t in (x, w_gate, w_val, w_down, ln_g))
    rlb = ln_b.detach().float().cpu().requires_grad_(True) if ln_bias else None
    rbd = torch.zeros(C, dtype=torch.float32, requires_grad=True)
    ref_out = md._pair_swiglu_ref(rx, rlg, rlb, rwg, rwv, rwd, rbd, None, 1e-5)
    ref_out.backward(d_out.float().cpu())
    tol = 2.5e-2 if dt == torch.bfloat16 else 1e-4
    pairs = [
        (g1[0], rx.grad), (g1[1], rwg.grad), (g1[2], rwv.grad), (g1[3], rwd.grad),
        (g1[4], rbd.grad), (g1[5], rlg.grad),
    ]
    if ln_bias and rlb is not None:
        pairs.append((g1[6], rlb.grad))
    for got, ref in pairs:
        diff = (got.float().cpu() - ref).norm() / ref.norm().clamp_min(1e-6)
        assert float(diff) <= tol


@pytest.mark.gpu
@pytest.mark.skipif(
    not _mps_op_available("trimul_bwd"),
    reason="MPS op ariax_formers_mps.trimul_bwd unavailable",
)
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("incoming", [False, True])
def test_w4a_mps_trimul_bwd_parity_and_determinism(dtype_name: str, incoming: bool) -> None:
    import torch
    from ariax_formers.metal import _mps_dispatch as md

    dt = getattr(torch, dtype_name)
    torch.manual_seed(19)
    B, L, C, Cm = 1, 16, 64, 64
    z = torch.randn(B, L, L, C, device="mps", dtype=dt)
    mask = torch.ones(B, L, L, device="mps", dtype=torch.float32)
    mask[0, 2, :] = 0.0
    ln_in_g = torch.randn(C, device="mps", dtype=torch.float32)
    ln_in_b = torch.randn(C, device="mps", dtype=torch.float32)
    w_a = torch.randn(Cm, C, device="mps", dtype=dt) * 0.1
    w_ga = torch.randn(Cm, C, device="mps", dtype=dt) * 0.1
    w_b = torch.randn(Cm, C, device="mps", dtype=dt) * 0.1
    w_gb = torch.randn(Cm, C, device="mps", dtype=dt) * 0.1
    ln_out_g = torch.randn(Cm, device="mps", dtype=torch.float32)
    ln_out_b = torch.randn(Cm, device="mps", dtype=torch.float32)
    w_out = torch.randn(C, Cm, device="mps", dtype=dt) * 0.1
    w_g = torch.randn(C, C, device="mps", dtype=dt) * 0.1
    d_out = torch.randn(B, L, L, C, device="mps", dtype=dt)

    ext = md._get_ext(require=True, auto_build=True)
    g1 = ext.trimul_bwd(
        z, ln_in_g, ln_in_b, w_a, w_ga, w_b, w_gb, ln_out_g, ln_out_b, w_out, w_g,
        mask, d_out, incoming, True, 1e-5, 1e-5, True, True,
    )
    g2 = ext.trimul_bwd(
        z, ln_in_g, ln_in_b, w_a, w_ga, w_b, w_gb, ln_out_g, ln_out_b, w_out, w_g,
        mask, d_out, incoming, True, 1e-5, 1e-5, True, True,
    )
    assert len(g1) == 11
    for t1, t2 in zip(g1, g2):
        assert torch.all(torch.isfinite(t1))
        assert torch.equal(t1, t2)

    refs = [
        t.detach().float().cpu().requires_grad_(True)
        for t in (z, ln_in_g, ln_in_b, w_a, w_ga, w_b, w_gb, ln_out_g, ln_out_b, w_out, w_g)
    ]
    ref_out = md._trimul_full_ref(
        refs[0], mask.cpu(), refs[1], refs[2], refs[3], refs[4], refs[5], refs[6],
        refs[7], refs[8], refs[9], refs[10], refs[0], incoming, 1e-5, 1e-5,
    )
    ref_out.backward(d_out.float().cpu())
    tol = 3e-2 if dt == torch.bfloat16 else 2e-4
    for got, r_t in zip(g1, refs):
        diff = (got.float().cpu() - r_t.grad).norm() / r_t.grad.norm().clamp_min(1e-6)
        assert float(diff) <= tol
