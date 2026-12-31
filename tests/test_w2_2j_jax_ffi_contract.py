# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 2 Track 2-J contract & parity tests for `csrc/jax_metal_ffi/`.

Test split:
  - CPU test (`test_cpu_*`): zero Metal/MPS GPU execution. Verifies pure C99
    and C++20 strict `-Wall -Wextra -Werror` header cleanliness, forbidden
    dependency absence, ctypes struct layout, compile+link of
    `afm_jax_metal_ffi.mm` against the Metal core, capabilities and four engines,
    exported symbols via `nm -gU`, library linkage via `otool -L`, and
    fail-closed negative argument validation before any Metal call.
  - GPU test (`@pytest.mark.gpu`): invokes the built FFI dylib directly via
    ctypes with zero PyTorch MPS / JAX runtime dependency, testing BOTH
    `metaljax` (borrowed `MTLComputeCommandEncoder`) and `jax-graft` (borrowed
    `MTLCommandBuffer`) handoff modes with `+256 B` nonzero buffer offsets and
    guard-byte checks against a PyTorch CPU reference.
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import re
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FFI_DIR = REPO_ROOT / "csrc" / "jax_metal_ffi"
CORE_DIR = REPO_ROOT / "csrc" / "metal_core"
FFI_HEADER = FFI_DIR / "afm_jax_metal_ffi.h"
FFI_MM = FFI_DIR / "afm_jax_metal_ffi.mm"
_CORE_MM_FILES = (
    CORE_DIR / "afm_metal_core.mm",
    CORE_DIR / "afm_metal_caps.mm",
    CORE_DIR / "engine" / "afm_metal_pairformer.mm",
    CORE_DIR / "engine" / "afm_metal_esmc.mm",
    CORE_DIR / "engine" / "afm_metal_msa.mm",
    CORE_DIR / "engine" / "afm_metal_diffusion.mm",
    CORE_DIR / "engine" / "afm_metal_bwd.mm",
    CORE_DIR / "engine" / "afm_metal_ipa_sm.mm",
    CORE_DIR / "engine" / "afm_metal_mpnn_sparse.mm",
    CORE_DIR / "engine" / "afm_metal_w8.mm",
)
KERNELS_METAL = CORE_DIR / "afm_metal_kernels.metal"
KERNELS_DIR = CORE_DIR / "kernels"

AFM_JAX_METAL_FFI_ABI_VERSION = 1
AFM_JAX_METAL_OK = 0
AFM_JAX_METAL_ERR_INVALID_ARG = 1

AFM_JAX_METAL_DTYPE_FP32 = 0
AFM_JAX_METAL_DTYPE_FP16 = 1
AFM_JAX_METAL_DTYPE_BF16 = 2

AFM_JAX_METAL_TRIATTN_FLAG_ENDING = 1 << 0
AFM_JAX_METAL_TRIATTN_FLAG_HAS_BIAS = 1 << 1
AFM_JAX_METAL_TRIATTN_FLAG_BIAS_BHLH = 1 << 2
AFM_JAX_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE = 1 << 3
AFM_JAX_METAL_TRIATTN_FLAG_HAS_MASK = 1 << 4
AFM_JAX_METAL_TRIATTN_FLAG_HAS_GATE = 1 << 5
AFM_JAX_METAL_TRIATTN_FLAG_WRITE_LSE = 1 << 6

AFM_JAX_METAL_SELFTEST_MODE_ENCODER = 0
AFM_JAX_METAL_SELFTEST_MODE_CMDBUF = 1

_EXPECTED_EXPORTS = {
    "_afm_jax_metal_ffi_api_version",
    "_afm_jax_metal_ffi_last_error_v1",
    "_afm_jax_metal_ffi_init_v1",
    "_afm_jax_metal_ffi_triattn_fwd_v1",
    "_afm_jax_metal_ffi_gemm_v1",
    "_afm_jax_metal_ffi_run_selftest_triattn_v1",
    "_afm_jax_metal_ffi_dispatch_v1",
    "_afm_jax_metal_ffi_register_with_metaljax_v1",
}


class AfmJaxMetalContextV1(ctypes.Structure):
    _fields_ = [
        ("mtl_device", ctypes.c_void_p),
        ("mtl_command_encoder", ctypes.c_void_p),
        ("mtl_command_buffer", ctypes.c_void_p),
    ]


class AfmJaxMetalBufferViewV1(ctypes.Structure):
    _fields_ = [
        ("mtl_buffer", ctypes.c_void_p),
        ("byte_offset", ctypes.c_uint64),
        ("byte_length", ctypes.c_uint64),
        ("dtype", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("dims", ctypes.c_uint32 * 6),
    ]


class AfmJaxMetalTriAttnAttrV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("reserved0", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32),
    ]


class AfmJaxMetalGemmAttrV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("alpha", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
    ]


class AfmJaxMetalTriAttnSelftestDescV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("D", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("byte_offset", ctypes.c_uint64),
        ("q_f32", ctypes.POINTER(ctypes.c_float)),
        ("k_f32", ctypes.POINTER(ctypes.c_float)),
        ("v_f32", ctypes.POINTER(ctypes.c_float)),
        ("pair_bias_f32", ctypes.POINTER(ctypes.c_float)),
        ("mask_f32", ctypes.POINTER(ctypes.c_float)),
        ("gate_f32", ctypes.POINTER(ctypes.c_float)),
        ("out_f32", ctypes.POINTER(ctypes.c_float)),
        ("lse_f32", ctypes.POINTER(ctypes.c_float)),
        ("out_max_abs_err", ctypes.POINTER(ctypes.c_float)),
        ("lse_max_abs_err", ctypes.POINTER(ctypes.c_float)),
    ]


def _run_checked(cmd: list[str], desc: str, *, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        input=input_text,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"{desc} failed (exit {proc.returncode}):\n"
        f"CMD: {' '.join(cmd)}\n"
        f"STDOUT:\n{proc.stdout}\n"
        f"STDERR:\n{proc.stderr}"
    )
    return proc


def _build_ffi_dylibs(out_dir: Path) -> tuple[Path, Path]:
    """Compile `libariax_formers_core_metal.dylib` and `libariax_formers_jax_metal_ffi.dylib`."""
    core_dylib = out_dir / "libariax_formers_core_metal.dylib"
    ffi_dylib = out_dir / "libariax_formers_jax_metal_ffi.dylib"

    common_flags = [
        "-ObjC++",
        "-std=c++20",
        "-O2",
        "-fPIC",
        "-fobjc-arc",
        "-fvisibility=hidden",
        "-dynamiclib",
        "-Wall",
        "-Wextra",
        "-Werror",
    ]
    _run_checked(
        [
            "clang++",
            *common_flags,
            "-install_name",
            "@rpath/libariax_formers_core_metal.dylib",
            "-I",
            str(CORE_DIR),
            *(str(source) for source in _CORE_MM_FILES),
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            "-o",
            str(core_dylib),
        ],
        "build libariax_formers_core_metal.dylib",
    )
    _run_checked(
        [
            "clang++",
            *common_flags,
            "-install_name",
            "@rpath/libariax_formers_jax_metal_ffi.dylib",
            "-I",
            str(FFI_DIR),
            "-I",
            str(CORE_DIR),
            str(FFI_MM),
            "-L",
            str(out_dir),
            "-lariax_formers_core_metal",
            "-Wl,-rpath,@loader_path",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            "-o",
            str(ffi_dylib),
        ],
        "build libariax_formers_jax_metal_ffi.dylib",
    )
    return core_dylib, ffi_dylib


def _bind_ffi(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.afm_jax_metal_ffi_api_version.argtypes = []
    lib.afm_jax_metal_ffi_api_version.restype = ctypes.c_uint32
    lib.afm_jax_metal_ffi_last_error_v1.argtypes = []
    lib.afm_jax_metal_ffi_last_error_v1.restype = ctypes.c_char_p
    lib.afm_jax_metal_ffi_init_v1.argtypes = [ctypes.c_void_p]
    lib.afm_jax_metal_ffi_init_v1.restype = ctypes.c_int
    lib.afm_jax_metal_ffi_triattn_fwd_v1.argtypes = [
        ctypes.POINTER(AfmJaxMetalContextV1),
        ctypes.POINTER(AfmJaxMetalTriAttnAttrV1),
        ctypes.POINTER(AfmJaxMetalBufferViewV1),
        ctypes.c_uint32,
        ctypes.POINTER(AfmJaxMetalBufferViewV1),
        ctypes.c_uint32,
    ]
    lib.afm_jax_metal_ffi_triattn_fwd_v1.restype = ctypes.c_int
    lib.afm_jax_metal_ffi_gemm_v1.argtypes = [
        ctypes.POINTER(AfmJaxMetalContextV1),
        ctypes.POINTER(AfmJaxMetalGemmAttrV1),
        ctypes.POINTER(AfmJaxMetalBufferViewV1),
        ctypes.c_uint32,
        ctypes.POINTER(AfmJaxMetalBufferViewV1),
        ctypes.c_uint32,
    ]
    lib.afm_jax_metal_ffi_gemm_v1.restype = ctypes.c_int
    lib.afm_jax_metal_ffi_run_selftest_triattn_v1.argtypes = [
        ctypes.POINTER(AfmJaxMetalTriAttnSelftestDescV1),
    ]
    lib.afm_jax_metal_ffi_run_selftest_triattn_v1.restype = ctypes.c_int
    return lib


# ---------------------------------------------------------------------------
# 1. Pure CPU tests (zero Metal/MPS runtime execution)
# ---------------------------------------------------------------------------


def test_cpu_jax_metal_ffi_c99_and_compile_link(tmp_path: Path) -> None:
    assert sys.platform == "darwin", "Metal Objective-C++ compile/link check requires macOS"
    assert FFI_HEADER.is_file()
    assert FFI_MM.is_file()
    assert (FFI_DIR / "README.md").is_file()

    # 1) Pure C99 header hygiene: zero framework / Metal / core header includes.
    hdr_text = FFI_HEADER.read_text(encoding="utf-8")
    includes = re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', hdr_text, flags=re.MULTILINE)
    assert includes == ["stddef.h", "stdint.h"], f"Unexpected header includes: {includes}"

    # 2) Strict C99 and C++20 syntax checks with -Wall -Wextra -Werror.
    c99_probe = f"""
#include <stddef.h>
#include "{FFI_HEADER}"
int main(void) {{
    if (AFM_JAX_METAL_FFI_ABI_VERSION != 1u) return 1;
    if (sizeof(AfmJaxMetalContextV1) != 24u) return 2;
    if (sizeof(AfmJaxMetalBufferViewV1) != 56u) return 3;
    if (sizeof(AfmJaxMetalTriAttnAttrV1) != 24u) return 4;
    if (sizeof(AfmJaxMetalGemmAttrV1) != 24u) return 5;
    if (sizeof(AfmJaxMetalTriAttnSelftestDescV1) != 128u) return 6;
    return 0;
}}
"""
    _run_checked(
        ["clang", "-x", "c", "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fsyntax-only", "-"],
        "C99 header syntax check",
        input_text=c99_probe,
    )
    _run_checked(
        ["clang++", "-x", "c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-"],
        "C++20 header syntax check",
        input_text=c99_probe,
    )

    # 3) Exact ctypes ABI mirror layout checks.
    assert ctypes.sizeof(AfmJaxMetalContextV1) == 24
    assert AfmJaxMetalContextV1.mtl_command_encoder.offset == 8
    assert AfmJaxMetalContextV1.mtl_command_buffer.offset == 16
    assert ctypes.sizeof(AfmJaxMetalBufferViewV1) == 56
    assert AfmJaxMetalBufferViewV1.byte_offset.offset == 8
    assert AfmJaxMetalBufferViewV1.byte_length.offset == 16
    assert AfmJaxMetalBufferViewV1.dtype.offset == 24
    assert AfmJaxMetalBufferViewV1.rank.offset == 28
    assert AfmJaxMetalBufferViewV1.dims.offset == 32
    assert ctypes.sizeof(AfmJaxMetalTriAttnAttrV1) == 24
    assert ctypes.sizeof(AfmJaxMetalGemmAttrV1) == 24
    assert ctypes.sizeof(AfmJaxMetalTriAttnSelftestDescV1) == 128
    assert AfmJaxMetalTriAttnSelftestDescV1.byte_offset.offset == 40
    assert AfmJaxMetalTriAttnSelftestDescV1.q_f32.offset == 48
    assert AfmJaxMetalTriAttnSelftestDescV1.lse_max_abs_err.offset == 120

    # 4) Compile and link against the complete Metal core.
    core_dylib, ffi_dylib = _build_ffi_dylibs(tmp_path)
    assert core_dylib.is_file()
    assert ffi_dylib.is_file()

    # 5) Verify the exact set of FFI entry points with `nm -gU`.
    nm_proc = _run_checked(["nm", "-gU", str(ffi_dylib)], "nm -gU on FFI dylib")
    exported = set()
    for line in nm_proc.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 3:
            exported.add(parts[-1])
    assert _EXPECTED_EXPORTS.issubset(exported), f"Missing exports: {_EXPECTED_EXPORTS - exported}"
    assert exported == _EXPECTED_EXPORTS, f"Unexpected extra exports: {exported - _EXPECTED_EXPORTS}"

    # 6) Verify zero PyTorch / JAX / MLX / PJRT / XLA dynamic linkage.
    otool_proc = _run_checked(["otool", "-L", str(ffi_dylib)], "otool -L on FFI dylib")
    dep_lines = [
        ln.strip()
        for ln in otool_proc.stdout.splitlines()[1:]
        if ln.strip() and not ln.strip().startswith("@rpath/libariax_formers_jax_metal_ffi.dylib")
    ]
    deps_lower = "\n".join(dep_lines).lower()
    for forbidden in ("torch", "c10", "jax", "xla", "pjrt", "mlx", "python"):
        assert forbidden not in deps_lower, f"Forbidden dependency '{forbidden}' in:\n{otool_proc.stdout}"
    assert any("libariax_formers_core_metal.dylib" in ln for ln in dep_lines)

    # 7) Pure-CPU negative validation via ctypes (never initializes Metal or creates a device).
    lib = _bind_ffi(ctypes.CDLL(str(ffi_dylib)))
    assert lib.afm_jax_metal_ffi_api_version() == AFM_JAX_METAL_FFI_ABI_VERSION

    # NULL context
    assert lib.afm_jax_metal_ffi_triattn_fwd_v1(None, None, None, 0, None, 0) == AFM_JAX_METAL_ERR_INVALID_ARG
    assert b"Context" in (lib.afm_jax_metal_ffi_last_error_v1() or b"")

    # Both encoder and command buffer NULL
    empty_ctx = AfmJaxMetalContextV1()
    assert lib.afm_jax_metal_ffi_gemm_v1(ctypes.byref(empty_ctx), None, None, 0, None, 0) == AFM_JAX_METAL_ERR_INVALID_ARG

    # Both encoder and command buffer populated (must fail closed without dereferencing either)
    both_ctx = AfmJaxMetalContextV1(mtl_device=None, mtl_command_encoder=0x1, mtl_command_buffer=0x2)
    assert lib.afm_jax_metal_ffi_triattn_fwd_v1(ctypes.byref(both_ctx), None, None, 0, None, 0) == AFM_JAX_METAL_ERR_INVALID_ARG

    # Invalid selftest descriptor (never touches Metal device)
    assert lib.afm_jax_metal_ffi_run_selftest_triattn_v1(None) == AFM_JAX_METAL_ERR_INVALID_ARG
    bad_selftest = AfmJaxMetalTriAttnSelftestDescV1()
    bad_selftest.struct_bytes = 4
    bad_selftest.version = AFM_JAX_METAL_FFI_ABI_VERSION
    assert lib.afm_jax_metal_ffi_run_selftest_triattn_v1(ctypes.byref(bad_selftest)) == AFM_JAX_METAL_ERR_INVALID_ARG


# ---------------------------------------------------------------------------
# 2. Live Metal GPU parity test (WRITE ONLY in Wave 2 Track 2-J)
# ---------------------------------------------------------------------------


def _pytorch_triattn_ref(
    q,
    k,
    v,
    *,
    pair_bias=None,
    mask=None,
    gate=None,
    ending: bool = False,
    bias_bhlh: bool = False,
    bias_transpose: bool = False,
    scale: float = 0.0,
):
    """Pure PyTorch CPU reference matching `afm_metal_triattn_fwd_v1` semantics."""
    import torch

    B, L, L2, H, D = q.shape
    assert L == L2
    eff_scale = (1.0 / math.sqrt(D)) if scale == 0.0 else scale

    qf = q.float()
    kf = k.float()
    vf = v.float()
    if ending:
        qf = qf.transpose(1, 2).contiguous()
        kf = kf.transpose(1, 2).contiguous()
        vf = vf.transpose(1, 2).contiguous()

    # [B, L_fixed, H, L_q, L_k]
    qf_h = qf.permute(0, 1, 3, 2, 4)
    kf_h = kf.permute(0, 1, 3, 2, 4)
    vf_h = vf.permute(0, 1, 3, 2, 4)
    logits = torch.matmul(qf_h, kf_h.transpose(-1, -2)) * eff_scale

    if pair_bias is not None:
        bf = pair_bias.float()
        if bias_bhlh:
            b_eff = bf  # [B, H, L, L]
        else:
            b_eff = bf.permute(0, 3, 1, 2)  # [B, H, L, L]
        if bias_transpose:
            b_eff = b_eff.transpose(-1, -2)
        logits = logits + b_eff.unsqueeze(1)

    if mask is not None:
        mf = mask.float()
        if ending:
            mf = mf.transpose(1, 2)
        valid = mf != 0.0  # [B, L_fixed, L_k]
        logits = logits.masked_fill(~valid.unsqueeze(2).unsqueeze(3), float("-inf"))

    row_max = logits.amax(dim=-1, keepdim=True)
    all_masked = ~torch.isfinite(row_max)
    safe_logits = torch.where(all_masked, torch.zeros_like(logits), logits)
    lse = torch.logsumexp(safe_logits, dim=-1)
    lse = torch.where(all_masked.squeeze(-1), torch.full_like(lse, float("-inf")), lse)

    probs = torch.softmax(safe_logits, dim=-1)
    probs = torch.where(all_masked, torch.zeros_like(probs), probs)
    out = torch.matmul(probs, vf_h).permute(0, 1, 3, 2, 4).contiguous()  # [B, L_fixed, L_q, H, D]
    if ending:
        out = out.transpose(1, 2).contiguous()
        lse_out = lse.permute(0, 3, 1, 2).contiguous()  # [B, L_q, L_fixed, H]
    else:
        lse_out = lse.permute(0, 1, 3, 2).contiguous()  # [B, L_fixed, L_q, H]

    if gate is not None:
        out = out * torch.sigmoid(gate.float())
    return out, lse_out


@pytest.mark.gpu
def test_gpu_jax_metal_ffi_borrowed_encoder_and_cmdbuf_nonzero_offset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if sys.platform != "darwin":
        pytest.skip("Metal GPU test requires macOS")
    torch = pytest.importorskip("torch")

    _, ffi_dylib = _build_ffi_dylibs(tmp_path)
    monkeypatch.setenv("AFM_METAL_KERNEL_SOURCE", str(KERNELS_METAL))
    monkeypatch.setenv("AFM_METAL_KERNELS_DIR", str(KERNELS_DIR))

    lib = _bind_ffi(ctypes.CDLL(str(ffi_dylib)))
    init_st = lib.afm_jax_metal_ffi_init_v1(None)
    assert init_st == AFM_JAX_METAL_OK, f"init failed: {lib.afm_jax_metal_ffi_last_error_v1()}"

    gen = torch.Generator(device="cpu").manual_seed(2026)
    B, L, H, D = 2, 11, 4, 32
    nonzero_offset = 256

    cases = [
        (AFM_JAX_METAL_DTYPE_FP32, torch.float32, 1e-4, 1e-4, False, False, False),
        (AFM_JAX_METAL_DTYPE_FP16, torch.float16, 1.5e-2, 1.5e-2, False, True, False),
        (AFM_JAX_METAL_DTYPE_BF16, torch.bfloat16, 4e-2, 4e-2, True, False, True),
    ]

    for c_dtype, pt_dtype, out_tol, lse_tol, ending, bias_bhlh, bias_tr in cases:
        q = (torch.randn((B, L, L, H, D), generator=gen, dtype=torch.float32) * 0.35).to(pt_dtype)
        k = (torch.randn((B, L, L, H, D), generator=gen, dtype=torch.float32) * 0.35).to(pt_dtype)
        v = (torch.randn((B, L, L, H, D), generator=gen, dtype=torch.float32) * 0.35).to(pt_dtype)
        bias_shape = (B, H, L, L) if bias_bhlh else (B, L, L, H)
        bias = (torch.randn(bias_shape, generator=gen, dtype=torch.float32) * 0.2).to(pt_dtype)
        mask = torch.ones((B, L, L), dtype=torch.float32)
        mask[0, 3, :] = 0.0  # fully masked row
        mask[1, :, 5] = 0.0  # masked key column
        gate = (torch.randn((B, L, L, H, D), generator=gen, dtype=torch.float32) * 0.5).to(pt_dtype)

        # Quantize round-trip to match exact inputs seen by the Metal kernel.
        q_f32 = q.float().contiguous()
        k_f32 = k.float().contiguous()
        v_f32 = v.float().contiguous()
        bias_f32 = bias.float().contiguous()
        mask_f32 = mask.contiguous()
        gate_f32 = gate.float().contiguous()

        out_ref, lse_ref = _pytorch_triattn_ref(
            q_f32,
            k_f32,
            v_f32,
            pair_bias=bias_f32,
            mask=mask_f32,
            gate=gate_f32,
            ending=ending,
            bias_bhlh=bias_bhlh,
            bias_transpose=bias_tr,
        )

        flags = (
            AFM_JAX_METAL_TRIATTN_FLAG_HAS_BIAS
            | AFM_JAX_METAL_TRIATTN_FLAG_HAS_MASK
            | AFM_JAX_METAL_TRIATTN_FLAG_HAS_GATE
            | AFM_JAX_METAL_TRIATTN_FLAG_WRITE_LSE
        )
        if ending:
            flags |= AFM_JAX_METAL_TRIATTN_FLAG_ENDING
        if bias_bhlh:
            flags |= AFM_JAX_METAL_TRIATTN_FLAG_BIAS_BHLH
        if bias_tr:
            flags |= AFM_JAX_METAL_TRIATTN_FLAG_BIAS_TRANSPOSE

        for mode in (AFM_JAX_METAL_SELFTEST_MODE_ENCODER, AFM_JAX_METAL_SELFTEST_MODE_CMDBUF):
            out_gpu = torch.empty((B, L, L, H, D), dtype=torch.float32)
            lse_gpu = torch.empty((B, L, L, H), dtype=torch.float32)
            out_err = ctypes.c_float(0.0)
            lse_err = ctypes.c_float(0.0)

            desc = AfmJaxMetalTriAttnSelftestDescV1()
            desc.struct_bytes = ctypes.sizeof(desc)
            desc.version = AFM_JAX_METAL_FFI_ABI_VERSION
            desc.mode = mode
            desc.dtype = c_dtype
            desc.flags = flags
            desc.B = B
            desc.L = L
            desc.H = H
            desc.D = D
            desc.scale = 0.0
            desc.byte_offset = nonzero_offset
            desc.q_f32 = ctypes.cast(q_f32.data_ptr(), ctypes.POINTER(ctypes.c_float))
            desc.k_f32 = ctypes.cast(k_f32.data_ptr(), ctypes.POINTER(ctypes.c_float))
            desc.v_f32 = ctypes.cast(v_f32.data_ptr(), ctypes.POINTER(ctypes.c_float))
            desc.pair_bias_f32 = ctypes.cast(bias_f32.data_ptr(), ctypes.POINTER(ctypes.c_float))
            desc.mask_f32 = ctypes.cast(mask_f32.data_ptr(), ctypes.POINTER(ctypes.c_float))
            desc.gate_f32 = ctypes.cast(gate_f32.data_ptr(), ctypes.POINTER(ctypes.c_float))
            desc.out_f32 = ctypes.cast(out_gpu.data_ptr(), ctypes.POINTER(ctypes.c_float))
            desc.lse_f32 = ctypes.cast(lse_gpu.data_ptr(), ctypes.POINTER(ctypes.c_float))
            desc.out_max_abs_err = ctypes.pointer(out_err)
            desc.lse_max_abs_err = ctypes.pointer(lse_err)

            rc = lib.afm_jax_metal_ffi_run_selftest_triattn_v1(ctypes.byref(desc))
            assert rc == AFM_JAX_METAL_OK, (
                f"selftest failed (dtype={c_dtype}, mode={mode}): {lib.afm_jax_metal_ffi_last_error_v1()}"
            )
            assert out_err.value <= out_tol, f"internal out err {out_err.value} > {out_tol}"
            assert lse_err.value <= lse_tol, f"internal lse err {lse_err.value} > {lse_tol}"

            # Parity vs PyTorch CPU reference (finite entries + matching -inf LSE on fully masked rows).
            pt_out_err = float((out_gpu - out_ref).abs().max().item())
            assert pt_out_err <= out_tol, f"PyTorch out parity {pt_out_err} > {out_tol} (dtype={c_dtype}, mode={mode})"

            ref_inf = ~torch.isfinite(lse_ref)
            gpu_inf = ~torch.isfinite(lse_gpu)
            assert torch.equal(ref_inf, gpu_inf), f"LSE -inf mask mismatch (dtype={c_dtype}, mode={mode})"
            assert torch.all(lse_gpu[gpu_inf] < 0)
            finite_diff = (lse_gpu[~ref_inf] - lse_ref[~ref_inf]).abs()
            pt_lse_err = float(finite_diff.max().item()) if finite_diff.numel() else 0.0
            assert pt_lse_err <= lse_tol, f"PyTorch lse parity {pt_lse_err} > {lse_tol} (dtype={c_dtype}, mode={mode})"
