# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 4J tests: Shared JAX-Metal FFI Backward / VJP, Flash-IPA v2 & StructureModule.

Test split:
  - CPU tests (`test_cpu_*`): zero Metal/GPU execution. Run with `-k cpu`.
    Covers pure-C99 and C++20 header hygiene, compile+link of all 9 core `.mm`
    sources + `afm_jax_metal_ffi.mm` with `-Wall -Wextra -Werror`, exact 8
    `nm -gU` exports, `otool -L` zero torch/jax/mlx/pjrt linkage, ctypes ABI
    size/offset parity for all 7 new attr structs and 7 new core desc structs,
    pure-CPU scratch planners, SHA-256 build cache coverage, fail-closed
    negative validation, and mocked `jax.custom_vjp` autodiff tracing.
  - Live GPU tests (`@pytest.mark.gpu`, `test_gpu_*`): target Apple Silicon
    M5 Max with `metaljax 0.11.9+fbc9` exporting `metaljax_register_external_ffi`.
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
from unittest import mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = REPO_ROOT / "csrc" / "metal_core"
FFI_DIR = REPO_ROOT / "csrc" / "jax_metal_ffi"
FFI_HEADER = FFI_DIR / "afm_jax_metal_ffi.h"
FFI_MM = FFI_DIR / "afm_jax_metal_ffi.mm"

_CORE_MM_FILES = (
    CORE_DIR / "afm_metal_core.mm",
    CORE_DIR / "afm_metal_caps.mm",
    CORE_DIR / "engine" / "afm_metal_pairformer.mm",
    CORE_DIR / "engine" / "afm_metal_msa.mm",
    CORE_DIR / "engine" / "afm_metal_diffusion.mm",
    CORE_DIR / "engine" / "afm_metal_esmc.mm",
    CORE_DIR / "engine" / "afm_metal_bwd.mm",
    CORE_DIR / "engine" / "afm_metal_ipa_sm.mm",
    CORE_DIR / "engine" / "afm_metal_mpnn_sparse.mm",
    CORE_DIR / "engine" / "afm_metal_w8.mm",
)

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


class AfmJaxMetalTriAttnBwdAttrV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("grad_mask", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class AfmJaxMetalSingleApbBwdAttrV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("grad_mask", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class AfmJaxMetalSwiGluBwdAttrV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("chunk_m", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("grad_mask", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32),
    ]


class AfmJaxMetalTriMulBwdAttrV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("c_chunk", ctypes.c_uint32),
        ("eps_in", ctypes.c_float),
        ("eps_out", ctypes.c_float),
        ("grad_mask", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32),
        ("reserved2", ctypes.c_uint32),
    ]


class AfmJaxMetalIpaFwdAttrV2(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("C_h", ctypes.c_uint32),
        ("N_qp", ctypes.c_uint32),
        ("N_vp", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("logit_scale_scalar", ctypes.c_float),
        ("logit_scale_point", ctypes.c_float),
        ("logit_scale_pair", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("out_mask", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class AfmJaxMetalIpaBwdAttrV2(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("C_h", ctypes.c_uint32),
        ("N_qp", ctypes.c_uint32),
        ("N_vp", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("logit_scale_scalar", ctypes.c_float),
        ("logit_scale_point", ctypes.c_float),
        ("logit_scale_pair", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("grad_mask", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class AfmJaxMetalStructureModuleAttrV1(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("N", ctypes.c_uint32),
        ("C_s", ctypes.c_uint32),
        ("C_z", ctypes.c_uint32),
        ("C_t", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("C_h", ctypes.c_uint32),
        ("N_qp", ctypes.c_uint32),
        ("N_vp", ctypes.c_uint32),
        ("n_iters", ctypes.c_uint32),
        ("n_weight_layers", ctypes.c_uint32),
        ("ln_eps", ctypes.c_float),
        ("ipa_eps", ctypes.c_float),
        ("logit_scale_scalar", ctypes.c_float),
        ("logit_scale_point", ctypes.c_float),
        ("logit_scale_pair", ctypes.c_float),
        ("slot_table_len", ctypes.c_uint32),
    ]


def _run_checked(
    cmd: list[str], desc: str, *, input_text: str | None = None
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, input=input_text, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"{desc} failed (exit {proc.returncode}):\n"
        f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return proc


def _compile_all_9_dylibs(out_dir: Path) -> tuple[Path, Path]:
    core_dylib = out_dir / "libariax_formers_core_metal.dylib"
    ffi_dylib = out_dir / "libariax_formers_jax_metal_ffi.dylib"
    flags = [
        "-ObjC++", "-std=c++20", "-O2", "-fPIC", "-fobjc-arc",
        "-fvisibility=hidden", "-dynamiclib", "-Wall", "-Wextra", "-Werror",
    ]
    _run_checked(
        [
            "clang++", *flags,
            "-install_name", "@rpath/libariax_formers_core_metal.dylib",
            "-I", str(CORE_DIR),
            *(str(p) for p in _CORE_MM_FILES),
            "-framework", "Metal", "-framework", "Foundation",
            "-o", str(core_dylib),
        ],
        "compile libariax_formers_core_metal.dylib (9 .mm)",
    )
    _run_checked(
        [
            "clang++", *flags,
            "-install_name", "@rpath/libariax_formers_jax_metal_ffi.dylib",
            "-I", str(FFI_DIR), "-I", str(CORE_DIR),
            str(FFI_MM),
            "-L", str(out_dir), "-lariax_formers_core_metal",
            "-Wl,-rpath,@loader_path",
            "-framework", "Metal", "-framework", "Foundation",
            "-o", str(ffi_dylib),
        ],
        "compile libariax_formers_jax_metal_ffi.dylib",
    )
    return core_dylib, ffi_dylib


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    num = float(np.linalg.norm(af - bf))
    den = max(float(np.linalg.norm(bf)), 1e-12)
    return num / den


# ---------------------------------------------------------------------------
# Pure CPU tests (ZERO Metal/GPU execution)
# ---------------------------------------------------------------------------


def test_cpu_w4j_c99_abi_compile_link_and_validation(tmp_path: Path) -> None:
    assert sys.platform == "darwin", "Metal compile/link check requires macOS"
    hdr_text = FFI_HEADER.read_text(encoding="utf-8")
    includes = re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', hdr_text, flags=re.MULTILINE)
    assert includes == ["stddef.h", "stdint.h"], f"Unexpected header includes: {includes}"

    probe = f"""
#include <stddef.h>
#include "{FFI_HEADER}"
int main(void) {{
    if (sizeof(AfmJaxMetalTriAttnBwdAttrV1) != 24u) return 1;
    if (sizeof(AfmJaxMetalSingleApbBwdAttrV1) != 24u) return 2;
    if (sizeof(AfmJaxMetalSwiGluBwdAttrV1) != 32u) return 3;
    if (sizeof(AfmJaxMetalTriMulBwdAttrV1) != 40u) return 4;
    if (sizeof(AfmJaxMetalIpaFwdAttrV2) != 64u) return 5;
    if (sizeof(AfmJaxMetalIpaBwdAttrV2) != 64u) return 6;
    if (sizeof(AfmJaxMetalStructureModuleAttrV1) != 80u) return 7;
    if (offsetof(AfmJaxMetalTriAttnBwdAttrV1, grad_mask) != 16u) return 8;
    if (offsetof(AfmJaxMetalSingleApbBwdAttrV1, grad_mask) != 16u) return 9;
    if (offsetof(AfmJaxMetalSwiGluBwdAttrV1, grad_mask) != 20u) return 10;
    if (offsetof(AfmJaxMetalTriMulBwdAttrV1, grad_mask) != 24u) return 11;
    if (offsetof(AfmJaxMetalIpaFwdAttrV2, out_mask) != 56u) return 12;
    if (offsetof(AfmJaxMetalIpaBwdAttrV2, grad_mask) != 56u) return 13;
    if (offsetof(AfmJaxMetalStructureModuleAttrV1, slot_table_len) != 76u) return 14;
    return 0;
}}
"""
    _run_checked(
        ["clang", "-x", "c", "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fsyntax-only", "-"],
        "C99 header syntax check",
        input_text=probe,
    )
    _run_checked(
        ["clang++", "-x", "c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-"],
        "C++20 header syntax check",
        input_text=probe,
    )

    # Exact ctypes ABI struct size and offset parity for all 7 new attr structs.
    assert ctypes.sizeof(AfmJaxMetalTriAttnBwdAttrV1) == 24
    assert AfmJaxMetalTriAttnBwdAttrV1.grad_mask.offset == 16
    assert ctypes.sizeof(AfmJaxMetalSingleApbBwdAttrV1) == 24
    assert AfmJaxMetalSingleApbBwdAttrV1.grad_mask.offset == 16
    assert ctypes.sizeof(AfmJaxMetalSwiGluBwdAttrV1) == 32
    assert AfmJaxMetalSwiGluBwdAttrV1.eps.offset == 16
    assert AfmJaxMetalSwiGluBwdAttrV1.grad_mask.offset == 20
    assert ctypes.sizeof(AfmJaxMetalTriMulBwdAttrV1) == 40
    assert AfmJaxMetalTriMulBwdAttrV1.eps_in.offset == 16
    assert AfmJaxMetalTriMulBwdAttrV1.grad_mask.offset == 24
    assert ctypes.sizeof(AfmJaxMetalIpaFwdAttrV2) == 64
    assert AfmJaxMetalIpaFwdAttrV2.logit_scale_scalar.offset == 40
    assert AfmJaxMetalIpaFwdAttrV2.out_mask.offset == 56
    assert ctypes.sizeof(AfmJaxMetalIpaBwdAttrV2) == 64
    assert AfmJaxMetalIpaBwdAttrV2.logit_scale_scalar.offset == 40
    assert AfmJaxMetalIpaBwdAttrV2.grad_mask.offset == 56
    assert ctypes.sizeof(AfmJaxMetalStructureModuleAttrV1) == 80
    assert AfmJaxMetalStructureModuleAttrV1.ln_eps.offset == 56
    assert AfmJaxMetalStructureModuleAttrV1.slot_table_len.offset == 76

    # Compile and link all 9 core .mm + afm_jax_metal_ffi.mm.
    core_dylib, ffi_dylib = _compile_all_9_dylibs(tmp_path)

    nm_proc = _run_checked(["nm", "-gU", str(ffi_dylib)], "nm -gU")
    exported = {
        ln.strip().split()[-1]
        for ln in nm_proc.stdout.splitlines()
        if len(ln.strip().split()) >= 3
    }
    assert exported == _EXPECTED_EXPORTS, f"Export mismatch: {exported ^ _EXPECTED_EXPORTS}"

    otool_proc = _run_checked(["otool", "-L", str(ffi_dylib)], "otool -L")
    deps = [
        ln.strip()
        for ln in otool_proc.stdout.splitlines()[1:]
        if ln.strip() and not ln.strip().startswith("@rpath/libariax_formers_jax_metal_ffi.dylib")
    ]
    deps_lower = "\n".join(deps).lower()
    for forbidden in ("torch", "c10", "jax", "xla", "pjrt", "mlx", "python"):
        assert forbidden not in deps_lower, f"Forbidden link dep {forbidden!r}:\n{otool_proc.stdout}"
    assert any("libariax_formers_core_metal.dylib" in d for d in deps)

    # Core ctypes struct size parity check vs C99 compiler.
    from ariax_formers.metal import _metal_af3 as af3

    sz_probe = f"""
#include <stdio.h>
#include "{CORE_DIR / 'afm_metal_bwd_v1.h'}"
#include "{CORE_DIR / 'afm_metal_ipa_sm_v1.h'}"
int main(void) {{
    printf("%zu %zu %zu %zu %zu %zu %zu\\n",
        sizeof(AfmMetalTriAttnBwdDescV1),
        sizeof(AfmMetalSingleApbBwdDescV1),
        sizeof(AfmMetalPairSwigluBwdDescV1),
        sizeof(AfmMetalTriMulBwdDescV1),
        sizeof(AfmMetalIpaConfigV2),
        sizeof(AfmMetalIpaSizesV2),
        sizeof(AfmMetalStructureModuleDescV1));
    return 0;
}}
"""
    exe = tmp_path / "w4j_sz_probe"
    _run_checked(
        ["clang", "-x", "c", "-std=c99", "-I", str(CORE_DIR), "-", "-o", str(exe)],
        "w4j_sz_probe compile",
        input_text=sz_probe,
    )
    c_sizes = [int(x) for x in _run_checked([str(exe)], "w4j_sz_probe run").stdout.strip().split()]
    py_sizes = [
        ctypes.sizeof(af3._CAfmMetalTriAttnBwdDescV1),
        ctypes.sizeof(af3._CAfmMetalSingleApbBwdDescV1),
        ctypes.sizeof(af3._CAfmMetalPairSwigluBwdDescV1),
        ctypes.sizeof(af3._CAfmMetalTriMulBwdDescV1),
        ctypes.sizeof(af3._CAfmMetalIpaConfigV2),
        ctypes.sizeof(af3._CAfmMetalIpaSizesV2),
        ctypes.sizeof(af3._CAfmMetalStructureModuleDescV1),
    ]
    assert py_sizes == c_sizes, f"ctypes size mismatch: {py_sizes} != {c_sizes}"

    # Verify all 10 core .mm files and all 7 new binary packers.
    assert len(af3._CORE_MM_REL_PATHS) == 10
    assert all((CORE_DIR / rel).is_file() for rel in af3._CORE_MM_REL_PATHS)
    assert len(af3.pack_triattn_bwd_attr(flags=0, grad_mask=7)) == 24
    assert len(af3.pack_single_apb_bwd_attr(flags=0, grad_mask=7)) == 24
    assert len(af3.pack_swiglu_bwd_attr(flags=0, grad_mask=15)) == 32
    assert len(af3.pack_trimul_bwd_attr(flags=0, grad_mask=127)) == 40
    assert len(af3.pack_ipa_fwd_v2_attr(B=1, N=4, H=2, C_h=8, N_qp=2, N_vp=2, C_z=4, flags=3, out_mask=31)) == 64
    assert len(af3.pack_ipa_bwd_v2_attr(B=1, N=4, H=2, C_h=8, N_qp=2, N_vp=2, C_z=4, flags=3, grad_mask=0x7FF)) == 64
    sm_tbl = [0] * (af3.AFM_JAX_METAL_SM_HEADER_SLOTS + af3.AFM_JAX_METAL_SM_LAYER_STRIDE)
    sm_bcfg = af3.pack_structure_module_attr(
        flags=0, B=1, N=4, C_s=8, C_z=4, C_t=8, H=2, C_h=4, N_qp=2, N_vp=2,
        n_iters=1, n_weight_layers=1, slot_table=sm_tbl,
    )
    assert len(sm_bcfg) == 80 + len(sm_tbl) * 2

    # Pure-CPU scratch planners via ctypes (zero GPU device init).
    core_lib = af3._bind_core_scratch_fns(ctypes.CDLL(str(core_dylib), mode=getattr(ctypes, "RTLD_GLOBAL", 0)))
    ffi_lib = af3._bind_ffi_lib(ctypes.CDLL(str(ffi_dylib)))
    ffi_lib.afm_jax_metal_ffi_dispatch_v1.argtypes = [
        ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint64,
        ctypes.c_char_p, ctypes.c_uint64,
    ]
    ffi_lib.afm_jax_metal_ffi_dispatch_v1.restype = ctypes.c_int

    with mock.patch.object(af3, "ensure_jax_metal_ffi_loaded", return_value=(core_lib, ffi_lib)):
        assert af3._triattn_bwd_scratch_bytes(1, 8, 4, 16, 0, af3.AFM_JAX_METAL_TRIATTN_FLAG_HAS_BIAS) > 0
        assert af3._single_apb_bwd_scratch_bytes(1, 8, 4, 16, 0, af3.AFM_JAX_METAL_SAPB_FLAG_HAS_GATE) > 0
        assert af3._pair_swiglu_bwd_scratch_bytes(16, 8, 16, 0, af3.AFM_JAX_METAL_PSWIGLU_FLAG_HAS_LN) > 0
        assert af3._trimul_bwd_scratch_bytes(1, 8, 16, 16, 0, af3.AFM_JAX_METAL_TRIMUL_FLAG_HAS_IN_LN) > 0
        fwd_ws, bwd_ws = af3._ipa_v2_sizes(
            B=1, N=8, H=2, C_h=8, N_qp=2, N_vp=2, C_z=4,
            flags=af3.AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_VAL,
        )
        assert fwd_ws > 0 and bwd_ws > 0
        fwd_ws0, bwd_ws0 = af3._ipa_v2_sizes(B=1, N=8, H=2, C_h=8, N_qp=0, N_vp=0, C_z=0, flags=0)
        assert fwd_ws0 == 0 and bwd_ws0 > 0
        assert af3._structure_module_scratch_bytes(
            B=1, N=8, C_s=16, C_z=8, C_t=16, H=2, C_h=8, N_qp=2, N_vp=2,
            n_iters=8, n_weight_layers=1, flags=af3.AFM_JAX_METAL_SM_FLAG_SHARED_WEIGHTS,
        ) > 0

        # Fail-closed validation on invalid geometries (pure CPU).
        with pytest.raises(ValueError, match="triattn_bwd"):
            af3._triattn_bwd_scratch_bytes(1, 8, 0, 16, 0, 0)
        with pytest.raises(ValueError, match="single_apb_bwd"):
            af3._single_apb_bwd_scratch_bytes(1, 8, 64, 16, 0, 0)
        with pytest.raises(ValueError, match="pair_swiglu_bwd"):
            af3._pair_swiglu_bwd_scratch_bytes(0, 8, 16, 0, 0)
        with pytest.raises(ValueError, match="trimul_bwd"):
            af3._trimul_bwd_scratch_bytes(1, 8, 0, 16, 0, 0)
        with pytest.raises(ValueError, match="Flash-IPA v2"):
            af3._ipa_v2_sizes(B=1, N=8, H=2, C_h=8, N_qp=2, N_vp=2, C_z=0, flags=af3.AFM_JAX_METAL_IPA_V2_FLAG_HAS_PAIR_VAL)
        with pytest.raises(ValueError, match="structure_module_fwd"):
            af3._structure_module_scratch_bytes(
                B=1, N=8, C_s=16, C_z=8, C_t=16, H=2, C_h=8, N_qp=2, N_vp=2,
                n_iters=8, n_weight_layers=2, flags=af3.AFM_JAX_METAL_SM_FLAG_SHARED_WEIGHTS,
            )

    # Fail-closed dispatch validation before any Metal call.
    err_buf = ctypes.create_string_buffer(256)
    assert ffi_lib.afm_jax_metal_ffi_dispatch_v1(None, None, None, 0, None, 0, None, None, 0, err_buf, 256) == 1
    assert ffi_lib.afm_jax_metal_ffi_dispatch_v1(
        b"afm_metal_ffi.triattn_bwd_v1", None, None, 0, None, 0, None, None, 0, err_buf, 256
    ) == 1


def test_cpu_w4j_custom_vjp_tracing_and_fail_closed() -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from ariax_formers.metal import _metal_af3 as af3

    # Verify SHA-256 digest includes new headers/mm/metal files.
    digest = af3._compute_sources_sha256(CORE_DIR, FFI_DIR)
    assert len(digest) == 16
    assert (CORE_DIR / "afm_metal_bwd_v1.h").is_file()
    assert (CORE_DIR / "afm_metal_ipa_sm_v1.h").is_file()
    assert (CORE_DIR / "afm_metal_mpnn_sparse_v1.h").is_file()
    for rel in (
        "kernels/afm_bwd_pairformer_m4.metal",
        "kernels/afm_bwd_pairformer_sg.metal",
        "kernels/afm_ipa_sm_sg.metal",
        "kernels/afm_mpnn_full.metal",
        "kernels/afm_sparse_edge.metal",
    ):
        assert (CORE_DIR / rel).is_file()

    # Verify Python-level fail-closed validation.
    with pytest.raises(ValueError, match="2D"):
        af3.metal_pair_swiglu_vjp(
            jnp.zeros((2, 4, 8), jnp.float32),
            jnp.zeros((16, 8), jnp.float32),
            jnp.zeros((16, 8), jnp.float32),
            jnp.zeros((8, 16), jnp.float32),
        )
    with pytest.raises(ValueError, match="ln_gamma"):
        af3.metal_pair_swiglu_vjp(
            jnp.zeros((4, 8), jnp.float32),
            jnp.zeros((16, 8), jnp.float32),
            jnp.zeros((16, 8), jnp.float32),
            jnp.zeros((8, 16), jnp.float32),
            ln_beta=jnp.zeros((8,), jnp.float32),
        )
    with pytest.raises(ValueError, match="ln_in_g"):
        af3.metal_trimul_vjp(
            jnp.zeros((1, 4, 4, 8), jnp.float32),
            jnp.zeros((8, 8), jnp.float32),
            jnp.zeros((8, 8), jnp.float32),
            jnp.zeros((8, 8), jnp.float32),
            jnp.zeros((8, 8), jnp.float32),
            jnp.zeros((8, 8), jnp.float32),
            jnp.zeros((8, 8), jnp.float32),
            ln_in_b=jnp.zeros((8,), jnp.float32),
        )
    with pytest.raises(TypeError, match="bf16_io"):
        af3.metal_ipa_v2(
            jnp.zeros((1, 4, 2, 8), jnp.bfloat16),
            jnp.zeros((1, 4, 2, 8), jnp.bfloat16),
            jnp.zeros((1, 4, 2, 8), jnp.bfloat16),
            bf16_io=False,
        )
    with pytest.raises(ValueError, match="both rot_in and trans_in"):
        af3.metal_structure_module_fwd(
            jnp.zeros((1, 4, 8), jnp.float32),
            jnp.zeros((1, 4, 4, 4), jnp.float32),
            [{"w_q_s": jnp.zeros((8, 8), jnp.float32)}],
            rot_in=jnp.zeros((1, 4, 3, 3), jnp.float32),
        )

    # Trace all 5 custom_vjp wrappers + StructureModule with mocked ext_ffi_call on CPU.
    calls: list[tuple[str, int, int, int]] = []

    def _fake_ext_call(target_name, operands, out_specs, backend_config, *, register=True):
        del register
        calls.append((target_name, len(operands), len(out_specs), len(backend_config)))
        return tuple(jnp.zeros(shp, dtype=dt) for shp, dt in out_specs)

    with (
        mock.patch.object(af3, "ext_ffi_call", side_effect=_fake_ext_call),
        mock.patch.object(af3, "_triattn_bwd_scratch_bytes", return_value=4096),
        mock.patch.object(af3, "_single_apb_bwd_scratch_bytes", return_value=4096),
        mock.patch.object(af3, "_pair_swiglu_scratch_bytes", return_value=4096),
        mock.patch.object(af3, "_pair_swiglu_bwd_scratch_bytes", return_value=4096),
        mock.patch.object(af3, "_trimul_scratch_bytes", return_value=4096),
        mock.patch.object(af3, "_trimul_bwd_scratch_bytes", return_value=4096),
        mock.patch.object(af3, "_ipa_v2_sizes", return_value=(4096, 4096)),
        mock.patch.object(af3, "_structure_module_scratch_bytes", return_value=4096),
    ):
        # 1. triattn_vjp
        B, L, H, D = 1, 4, 2, 8
        q5 = jnp.zeros((B, L, L, H, D), jnp.float32)
        b4 = jnp.zeros((B, L, L, H), jnp.float32)
        m3 = jnp.ones((B, L, L), jnp.float32)
        grads_ta = jax.grad(
            lambda q, k, v, b, m, g: jnp.sum(af3.metal_triattn_vjp(q, k, v, b, m, g)),
            argnums=(0, 1, 2, 3, 5),
        )(q5, q5, q5, b4, m3, q5)
        assert len(grads_ta) == 5
        assert [c[0] for c in calls[-2:]] == [
            "afm_metal_ffi.triattn_fwd_v1",
            "afm_metal_ffi.triattn_bwd_v1",
        ]
        assert calls[-1] == ("afm_metal_ffi.triattn_bwd_v1", 9, 6, 24)

        # 2. single_apb_vjp
        q4 = jnp.zeros((B, L, H, D), jnp.float32)
        sm2 = jnp.ones((B, L), jnp.float32)
        grads_sa = jax.grad(
            lambda q, k, v, b, m, g: jnp.sum(af3.metal_single_apb_vjp(q, k, v, b, m, g)),
            argnums=(0, 1, 2, 3, 5),
        )(q4, q4, q4, b4, sm2, q4)
        assert len(grads_sa) == 5
        assert calls[-1] == ("afm_metal_ffi.single_apb_bwd_v1", 9, 6, 24)

        # 3. pair_swiglu_vjp
        M, C, Hw = 8, 8, 16
        grads_sw = jax.grad(
            lambda x, wg, wv, wd, bd, lg, lb: jnp.sum(
                af3.metal_pair_swiglu_vjp(x, wg, wv, wd, bd, lg, lb)
            ),
            argnums=(0, 1, 2, 3, 4, 5, 6),
        )(
            jnp.zeros((M, C), jnp.float32),
            jnp.zeros((Hw, C), jnp.float32),
            jnp.zeros((Hw, C), jnp.float32),
            jnp.zeros((C, Hw), jnp.float32),
            jnp.zeros((C,), jnp.float32),
            jnp.ones((C,), jnp.float32),
            jnp.zeros((C,), jnp.float32),
        )
        assert len(grads_sw) == 7
        assert calls[-1] == ("afm_metal_ffi.pair_swiglu_bwd_v1", 7, 8, 32)

        # 4. trimul_vjp
        z4 = jnp.zeros((B, L, L, C), jnp.float32)
        wc = jnp.zeros((C, C), jnp.float32)
        lc = jnp.ones((C,), jnp.float32)
        grads_tm = jax.grad(
            lambda z, wa, wga, wb, wgb, wo, wg, m, lig, lib, log, lob: jnp.sum(
                af3.metal_trimul_vjp(z, wa, wga, wb, wgb, wo, wg, m, lig, lib, log, lob, add_residual=True)
            ),
            argnums=(0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11),
        )(z4, wc, wc, wc, wc, wc, wc, m3, lc, lc, lc, lc)
        assert len(grads_tm) == 11
        assert calls[-1] == ("afm_metal_ffi.trimul_bwd_v1", 13, 12, 40)

        # 5. ipa_v2
        N_qp, N_vp, C_z = 2, 2, 4
        qp = jnp.zeros((B, L, H, N_qp, 3), jnp.float32)
        vp = jnp.zeros((B, L, H, N_vp, 3), jnp.float32)
        rot = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (B, L, 3, 3))
        tr = jnp.zeros((B, L, 3), jnp.float32)
        hw = jnp.ones((H,), jnp.float32)
        pb = jnp.zeros((B, L, L, H), jnp.float32)
        zz = jnp.zeros((B, L, L, C_z), jnp.float32)
        val, grads_ipa = jax.value_and_grad(
            lambda qs, ks, vs, qpt, kpt, vpt, r, t, h_w, p_b, z_, m_: sum(
                jnp.sum(x) for x in af3.metal_ipa_v2(qs, ks, vs, qpt, kpt, vpt, r, t, h_w, p_b, z_, m_) if x is not None
            ),
            argnums=tuple(range(11)),
        )(q4, q4, q4, qp, qp, vp, rot, tr, hw, pb, zz, sm2)
        assert val.shape == ()
        assert len(grads_ipa) == 11
        assert calls[-2] == ("afm_metal_ffi.ipa_fwd_v2", 12, 6, 64)
        assert calls[-1] == ("afm_metal_ffi.ipa_bwd_v2", 21, 12, 64)

        # 6. structure_module_fwd
        C_s = 8
        c_cat = H * (D + 4 * N_vp + C_z)
        sm_layer = {
            "w_q_s": jnp.zeros((H * D, C_s), jnp.float32),
            "w_k_s": jnp.zeros((H * D, C_s), jnp.float32),
            "w_v_s": jnp.zeros((H * D, C_s), jnp.float32),
            "w_q_pts": jnp.zeros((H * N_qp * 3, C_s), jnp.float32),
            "w_k_pts": jnp.zeros((H * N_qp * 3, C_s), jnp.float32),
            "w_v_pts": jnp.zeros((H * N_vp * 3, C_s), jnp.float32),
            "head_weights": jnp.ones((H,), jnp.float32),
            "w_o": jnp.zeros((C_s, c_cat), jnp.float32),
            "ipa_ln_g": jnp.ones((C_s,), jnp.float32),
            "trans_w1": jnp.zeros((C_s, C_s), jnp.float32),
            "trans_w2": jnp.zeros((C_s, C_s), jnp.float32),
            "trans_w3": jnp.zeros((C_s, C_s), jnp.float32),
            "trans_ln_g": jnp.ones((C_s,), jnp.float32),
            "w_bb": jnp.zeros((6, C_s), jnp.float32),
        }
        sm_out = af3.metal_structure_module_fwd(
            jnp.zeros((B, L, C_s), jnp.float32), zz, [sm_layer],
            n_iters=8, shared_weights=True, write_traj=True,
        )
        assert len(sm_out) == 5
        assert calls[-1][0] == "afm_metal_ffi.structure_module_fwd_v1"
        assert calls[-1][2] == 6
        assert calls[-1][3] == 80 + (5 + 29) * 2


# ---------------------------------------------------------------------------
# Live M5 Max metaljax 0.11.9+fbc9 GPU tests (skipped under `-k cpu`)
# ---------------------------------------------------------------------------


def _require_live_metal_ext_ffi():
    if sys.platform != "darwin":
        pytest.skip("Requires macOS Apple Silicon")
    jax = pytest.importorskip("jax")
    from ariax_formers.metal import _metal_af3 as af3

    try:
        devs = jax.devices("metal")
    except Exception as exc:
        pytest.skip(f"No Metal JAX device: {exc}")
    if not devs:
        pytest.skip("No Metal JAX device")
    if not af3.ensure_metaljax_external_ffi_registered(probe_device=True):
        pytest.skip("Active metaljax does not export metaljax_register_external_ffi")
    return jax, devs[0], af3


def _jax_layernorm_ref(x, g, b, eps: float):
    import jax
    import jax.numpy as jnp

    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
    y = (x - mean) * jax.lax.rsqrt(var + eps)
    if g is not None:
        y = y * g
    if b is not None:
        y = y + b
    return y


def _jax_triattn_ref(q, k, v, pair_bias, mask, gate, *, ending: bool = False):
    import jax
    import jax.numpy as jnp

    D = q.shape[-1]
    qf, kf, vf = (jnp.swapaxes(x, 1, 2) if ending else x for x in (q, k, v))
    mf = jnp.swapaxes(mask, 1, 2) if (mask is not None and ending) else mask
    logits = jnp.einsum("bijhd,bikhd->bihjk", qf, kf) * (1.0 / math.sqrt(D))
    if pair_bias is not None:
        logits = logits + jnp.transpose(pair_bias, (0, 3, 1, 2))[:, None, :, :, :]
    if mf is not None:
        valid_k = mf[:, :, None, None, :] != 0.0
        has_valid = jnp.any(valid_k, axis=-1, keepdims=True)
        logits = jnp.where(valid_k, logits, -1e9)
        probs = jnp.where(has_valid, jax.nn.softmax(logits, axis=-1), 0.0)
        out = jnp.where(has_valid, jnp.einsum("bihjk,bikhd->bijhd", probs, vf), 0.0)
    else:
        out = jnp.einsum("bihjk,bikhd->bijhd", jax.nn.softmax(logits, axis=-1), vf)
    out = jnp.swapaxes(out, 1, 2) if ending else out
    if gate is not None:
        out = out * jax.nn.sigmoid(gate)
    return out


def _jax_sapb_ref(q, k, v, pair_bias, seq_mask, gate, *, bias_bhlh: bool = False):
    import jax
    import jax.numpy as jnp

    D = q.shape[-1]
    logits = jnp.einsum("bihd,bjhd->bhij", q, k) * (1.0 / math.sqrt(D))
    if pair_bias is not None:
        b_eff = pair_bias if bias_bhlh else jnp.transpose(pair_bias, (0, 3, 1, 2))
        logits = logits + b_eff
    if seq_mask is not None:
        valid_k = seq_mask[:, None, None, :] > 0.0
        has_valid = jnp.any(valid_k, axis=-1, keepdims=True)
        logits = jnp.where(valid_k, logits, -1e9)
        probs = jnp.where(has_valid, jax.nn.softmax(logits, axis=-1), 0.0)
        out = jnp.where(has_valid, jnp.einsum("bhij,bjhd->bihd", probs, v), 0.0)
    else:
        out = jnp.einsum("bhij,bjhd->bihd", jax.nn.softmax(logits, axis=-1), v)
    if gate is not None:
        out = out * jax.nn.sigmoid(gate)
    return out


def _jax_trimul_ref(
    z, w_a, w_ga, w_b, w_gb, w_out, w_g, mask, ln_in_g, ln_in_b, ln_out_g, ln_out_b,
    *, incoming: bool = False, add_residual: bool = False, eps_in: float = 1e-5, eps_out: float = 1e-5,
):
    import jax
    import jax.numpy as jnp

    def _ln(x, g, b, eps):
        mu = jnp.mean(x, axis=-1, keepdims=True)
        va = jnp.mean((x - mu) ** 2, axis=-1, keepdims=True)
        y = (x - mu) * jax.lax.rsqrt(va + eps)
        if g is not None:
            y = y * g
        if b is not None:
            y = y + b
        return y

    z_eff = jnp.where(mask[..., None] != 0.0, z, 0.0) if mask is not None else z
    x = _ln(z_eff, ln_in_g, ln_in_b, eps_in) if ln_in_g is not None else z_eff
    a = (x @ w_a.T) * jax.nn.sigmoid(x @ w_ga.T)
    b = (x @ w_b.T) * jax.nn.sigmoid(x @ w_gb.T)
    if mask is not None:
        m = (mask[..., None] != 0.0).astype(x.dtype)
        a = a * m
        b = b * m
    if incoming:
        y = jnp.einsum("bkic,bkjc->bijc", a, b)
    else:
        y = jnp.einsum("bikc,bjkc->bijc", a, b)
    y = _ln(y, ln_out_g, ln_out_b, eps_out) if ln_out_g is not None else y
    out = (y @ w_out.T) * jax.nn.sigmoid(x @ w_g.T)
    if add_residual:
        out = out + z
    return out


def _jax_ipa_v2_ref(
    q_s, k_s, v_s, q_pts, k_pts, v_pts, rot, trans, head_w, pair_bias, z, mask,
    *, raw_head_w: bool = False, no_pair_term_scale: bool = False, eps: float = 0.0,
):
    import jax
    import jax.numpy as jnp

    C_h = q_s.shape[-1]
    N_qp = 0 if q_pts is None else q_pts.shape[3]
    has_pb = pair_bias is not None
    w_l = 1.0 if no_pair_term_scale else (math.sqrt(1.0 / 3.0) if has_pb else math.sqrt(1.0 / 2.0))
    s_sc = w_l / math.sqrt(C_h)
    s_pt = w_l * math.sqrt(2.0 / (9.0 * N_qp)) if N_qp > 0 else 0.0
    s_pr = w_l if has_pb else 0.0

    logits = s_sc * jnp.einsum("bihd,bjhd->bhij", q_s, k_s)
    if N_qp > 0:
        w_h = jax.nn.softplus(head_w) if raw_head_w else head_w
        q_g = jnp.einsum("bnij,bnhpj->bnhpi", rot, q_pts) + trans[:, :, None, None, :]
        k_g = jnp.einsum("bnij,bnhpj->bnhpi", rot, k_pts) + trans[:, :, None, None, :]
        diff = q_g[:, :, None, :, :, :] - k_g[:, None, :, :, :, :]  # [B, N, N, H, P, 3]
        sq = jnp.sum(diff * diff, axis=(-2, -1))  # [B, N, N, H]
        logits = logits - 0.5 * s_pt * w_h[None, :, None, None] * jnp.transpose(sq, (0, 3, 1, 2))
    if has_pb:
        logits = logits + s_pr * jnp.transpose(pair_bias, (0, 3, 1, 2))
    if mask is not None:
        vm = mask[:, None, None, :] > 0.0
        has_v = jnp.any(vm, axis=-1, keepdims=True)
        logits = jnp.where(vm, logits, -1e9)
        attn = jnp.where(has_v, jax.nn.softmax(logits, axis=-1), 0.0)
        qm = (mask > 0.0)[:, :, None, None]
    else:
        attn = jax.nn.softmax(logits, axis=-1)
        qm = None

    out_s = jnp.einsum("bhij,bjhd->bihd", attn, v_s)
    if qm is not None:
        out_s = jnp.where(qm, out_s, 0.0)
    out_pl = out_pn = out_p = None
    if v_pts is not None:
        v_g = jnp.einsum("bnij,bnhpj->bnhpi", rot, v_pts) + trans[:, :, None, None, :]
        o_g = jnp.einsum("bhij,bjhpc->bihpc", attn, v_g)
        out_pl = jnp.einsum("bnji,bnhpj->bnhpi", rot, o_g - trans[:, :, None, None, :])
        if qm is not None:
            out_pl = jnp.where(qm[..., None], out_pl, 0.0)
        out_pn = jnp.sqrt(jnp.sum(out_pl * out_pl, axis=-1) + eps)
        if qm is not None:
            out_pn = jnp.where(qm, out_pn, 0.0)
    if z is not None:
        out_p = jnp.einsum("bhij,bijc->bihc", attn, z)
        if qm is not None:
            out_p = jnp.where(qm, out_p, 0.0)
    return out_s, out_pl, out_pn, out_p


@pytest.mark.gpu
def test_gpu_w4j_vjp_parity_and_determinism() -> None:
    jax, dev, af3 = _require_live_metal_ext_ffi()
    import jax.numpy as jnp

    rng = np.random.default_rng(202604)
    _put = lambda x: jax.device_put(jnp.asarray(x, jnp.float32), dev)

    # 1. triattn_vjp (start + end, bias, mask with all-masked row, gate, bitwise determinism)
    B, L, H, D = 1, 8, 4, 16
    q = _put(rng.normal(0, 0.3, (B, L, L, H, D)))
    k = _put(rng.normal(0, 0.3, (B, L, L, H, D)))
    v = _put(rng.normal(0, 0.3, (B, L, L, H, D)))
    bias = _put(rng.normal(0, 0.2, (B, L, L, H)))
    mask_np = np.ones((B, L, L), dtype=np.float32)
    mask_np[0, 3, :] = 0.0
    mask = _put(mask_np)
    gate = _put(rng.normal(0, 0.3, (B, L, L, H, D)))
    w_loss = _put(rng.normal(0, 0.3, (B, L, L, H, D)))

    for ending in (False, True):
        fn_m = jax.grad(
            jax.jit(lambda q_, k_, v_, b_, m_, g_: jnp.sum(af3.metal_triattn_vjp(q_, k_, v_, b_, m_, g_, ending=ending) * w_loss)),
            argnums=(0, 1, 2, 3, 5),
        )
        fn_r = jax.grad(
            jax.jit(lambda q_, k_, v_, b_, m_, g_: jnp.sum(_jax_triattn_ref(q_, k_, v_, b_, m_, g_, ending=ending) * w_loss)),
            argnums=(0, 1, 2, 3, 5),
        )
        gm1 = fn_m(q, k, v, bias, mask, gate)
        gm2 = fn_m(q, k, v, bias, mask, gate)
        gr = fn_r(q, k, v, bias, mask, gate)
        for a, b in zip(gm1, gm2):
            assert np.array_equal(np.asarray(a), np.asarray(b))
        for a, r in zip(gm1, gr):
            assert _rel_l2(np.asarray(a), np.asarray(r)) < 2e-3

    # 2. single_apb_vjp (+ bitwise determinism)
    q4 = _put(rng.normal(0, 0.3, (B, L, H, D)))
    k4 = _put(rng.normal(0, 0.3, (B, L, H, D)))
    v4 = _put(rng.normal(0, 0.3, (B, L, H, D)))
    g4 = _put(rng.normal(0, 0.3, (B, L, H, D)))
    sm_np = np.ones((B, L), dtype=np.float32)
    sm_np[0, 5] = 0.0
    sm = _put(sm_np)
    w4 = _put(rng.normal(0, 0.3, (B, L, H, D)))
    sapb_m = jax.grad(
        jax.jit(lambda q_, k_, v_, b_, m_, g_: jnp.sum(af3.metal_single_apb_vjp(q_, k_, v_, b_, m_, g_) * w4)),
        argnums=(0, 1, 2, 3, 5),
    )
    sapb_r = jax.grad(
        jax.jit(lambda q_, k_, v_, b_, m_, g_: jnp.sum(_jax_sapb_ref(q_, k_, v_, b_, m_, g_) * w4)),
        argnums=(0, 1, 2, 3, 5),
    )
    sm1 = sapb_m(q4, k4, v4, bias, sm, g4)
    sm2 = sapb_m(q4, k4, v4, bias, sm, g4)
    sr = sapb_r(q4, k4, v4, bias, sm, g4)
    for a, b in zip(sm1, sm2):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    for a, r in zip(sm1, sr):
        assert _rel_l2(np.asarray(a), np.asarray(r)) < 2e-3

    # 3. pair_swiglu_vjp (with & without LN bias)
    M, C, Hw = 32, 32, 64
    x = _put(rng.normal(0, 0.3, (M, C)))
    wg = _put(rng.normal(0, 0.2, (Hw, C)))
    wv = _put(rng.normal(0, 0.2, (Hw, C)))
    wd = _put(rng.normal(0, 0.2, (C, Hw)))
    bd = _put(rng.normal(0, 0.1, (C,)))
    lg = _put(rng.uniform(0.8, 1.2, (C,)))
    lb = _put(rng.normal(0, 0.1, (C,)))
    wsw = _put(rng.normal(0, 0.2, (M, C)))

    for use_lb in (True, False):
        lb_arg = lb if use_lb else None
        sw_m = jax.grad(
            jax.jit(lambda x_, g_, v_, d_, b_, lg_, lb_: jnp.sum(af3.metal_pair_swiglu_vjp(x_, g_, v_, d_, b_, lg_, lb_) * wsw)),
            argnums=(0, 1, 2, 3, 4, 5, 6) if use_lb else (0, 1, 2, 3, 4, 5),
        )
        def _sw_ref(x_, g_, v_, d_, b_, lg_, lb_):
            mu = jnp.mean(x_, axis=-1, keepdims=True)
            va = jnp.mean((x_ - mu) ** 2, axis=-1, keepdims=True)
            xn = (x_ - mu) * jax.lax.rsqrt(va + 1e-5) * lg_
            if lb_ is not None:
                xn = xn + lb_
            return (jax.nn.silu(xn @ g_.T) * (xn @ v_.T)) @ d_.T + b_
        sw_r = jax.grad(
            jax.jit(lambda x_, g_, v_, d_, b_, lg_, lb_: jnp.sum(_sw_ref(x_, g_, v_, d_, b_, lg_, lb_) * wsw)),
            argnums=(0, 1, 2, 3, 4, 5, 6) if use_lb else (0, 1, 2, 3, 4, 5),
        )
        for a, r in zip(sw_m(x, wg, wv, wd, bd, lg, lb_arg), sw_r(x, wg, wv, wd, bd, lg, lb_arg)):
            assert _rel_l2(np.asarray(a), np.asarray(r)) < 2e-3

    # 4. trimul_vjp (outgoing + incoming, mask, LN in/out)
    Lt, Ct = 8, 32
    zt = _put(rng.normal(0, 0.2, (1, Lt, Lt, Ct)))
    wa = _put(rng.normal(0, 0.15, (Ct, Ct)))
    wga = _put(rng.normal(0, 0.15, (Ct, Ct)))
    wb = _put(rng.normal(0, 0.15, (Ct, Ct)))
    wgb = _put(rng.normal(0, 0.15, (Ct, Ct)))
    wo = _put(rng.normal(0, 0.15, (Ct, Ct)))
    wgg = _put(rng.normal(0, 0.15, (Ct, Ct)))
    lig = _put(rng.uniform(0.8, 1.2, (Ct,)))
    lib = _put(rng.normal(0, 0.1, (Ct,)))
    log = _put(rng.uniform(0.8, 1.2, (Ct,)))
    lob = _put(rng.normal(0, 0.1, (Ct,)))
    wtm = _put(rng.normal(0, 0.2, (1, Lt, Lt, Ct)))
    for incoming in (False, True):
        tm_m = jax.grad(
            jax.jit(lambda z_, a_, ga_, b_, gb_, o_, g_, m_, ig_, ib_, og_, ob_: jnp.sum(
                af3.metal_trimul_vjp(z_, a_, ga_, b_, gb_, o_, g_, m_, ig_, ib_, og_, ob_, incoming=incoming, add_residual=True) * wtm
            )),
            argnums=(0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11),
        )
        tm_r = jax.grad(
            jax.jit(lambda z_, a_, ga_, b_, gb_, o_, g_, m_, ig_, ib_, og_, ob_: jnp.sum(
                _jax_trimul_ref(z_, a_, ga_, b_, gb_, o_, g_, m_, ig_, ib_, og_, ob_, incoming=incoming, add_residual=True) * wtm
            )),
            argnums=(0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11),
        )
        for a, r in zip(
            tm_m(zt, wa, wga, wb, wgb, wo, wgg, mask, lig, lib, log, lob),
            tm_r(zt, wa, wga, wb, wgb, wo, wgg, mask, lig, lib, log, lob),
        ):
            assert _rel_l2(np.asarray(a), np.asarray(r)) < 3e-3


@pytest.mark.gpu
def test_gpu_w4j_ipa_v2_and_structure_module_parity() -> None:
    jax, dev, af3 = _require_live_metal_ext_ffi()
    import jax.numpy as jnp

    rng = np.random.default_rng(7777)
    _put = lambda x: jax.device_put(jnp.asarray(x, jnp.float32), dev)

    # 5. Flash-IPA v2 F+B strict IEEE-FP32 (relL2 <= 5e-6 on d_rot, d_trans, d_head_w, d_pair_bias, d_z)
    B, N, H, C_h, N_qp, N_vp, C_z = 1, 8, 4, 8, 3, 3, 6
    qs = _put(rng.normal(0, 0.3, (B, N, H, C_h)))
    ks = _put(rng.normal(0, 0.3, (B, N, H, C_h)))
    vs = _put(rng.normal(0, 0.3, (B, N, H, C_h)))
    qp = _put(rng.normal(0, 0.3, (B, N, H, N_qp, 3)))
    kp = _put(rng.normal(0, 0.3, (B, N, H, N_qp, 3)))
    vp = _put(rng.normal(0, 0.3, (B, N, H, N_vp, 3)))
    rots = np.zeros((B, N, 3, 3), dtype=np.float32)
    for bi in range(B):
        for ni in range(N):
            u, _, vt = np.linalg.svd(rng.normal(0, 1, (3, 3)))
            r = u @ vt
            if np.linalg.det(r) < 0:
                u[:, -1] *= -1
                r = u @ vt
            rots[bi, ni] = r
    rot = _put(rots)
    tr = _put(rng.normal(0, 1.0, (B, N, 3)))
    hw = _put(rng.normal(0, 0.2, (H,)))
    pb = _put(rng.normal(0, 0.2, (B, N, N, H)))
    zz = _put(rng.normal(0, 0.2, (B, N, N, C_z)))
    m_np = np.ones((B, N), dtype=np.float32)
    m_np[0, -1] = 0.0
    m = _put(m_np)
    w_os = _put(rng.normal(0, 0.3, (B, N, H, C_h)))
    w_pl = _put(rng.normal(0, 0.3, (B, N, H, N_vp, 3)))
    w_pn = _put(rng.normal(0, 0.3, (B, N, H, N_vp)))
    w_op = _put(rng.normal(0, 0.3, (B, N, H, C_z)))

    def _loss(fn, *args):
        os_, opl, opn, op = fn(*args, raw_head_w=True, eps=1e-6)
        return jnp.sum(os_ * w_os) + jnp.sum(opl * w_pl) + jnp.sum(opn * w_pn) + jnp.sum(op * w_op)

    vg_m = jax.value_and_grad(
        jax.jit(lambda *a: _loss(af3.metal_ipa_v2, *a)),
        argnums=tuple(range(11)),
    )
    vg_r = jax.value_and_grad(
        jax.jit(lambda *a: _loss(_jax_ipa_v2_ref, *a)),
        argnums=tuple(range(11)),
    )
    val1, g1 = vg_m(qs, ks, vs, qp, kp, vp, rot, tr, hw, pb, zz, m)
    val2, g2 = vg_m(qs, ks, vs, qp, kp, vp, rot, tr, hw, pb, zz, m)
    val_r, gr = vg_r(qs, ks, vs, qp, kp, vp, rot, tr, hw, pb, zz, m)
    assert np.array_equal(np.asarray(val1), np.asarray(val2))
    for a, b in zip(g1, g2):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert abs(float(val1) - float(val_r)) / max(abs(float(val_r)), 1e-12) <= 5e-6
    for idx in (6, 7, 8, 9, 10):  # d_rot, d_trans, d_head_w, d_pair_bias, d_z
        assert _rel_l2(np.asarray(g1[idx]), np.asarray(gr[idx])) <= 5e-6
    for idx in range(6):
        assert _rel_l2(np.asarray(g1[idx]), np.asarray(gr[idx])) <= 5e-6

    # 6. StructureModule forward (8 iterations, det(R) == +1, parity vs pure JAX FP32 ref)
    C_s = 16
    c_cat = H * (C_h + 4 * N_vp + C_z)
    s_in = _put(rng.normal(0, 0.2, (B, N, C_s)))

    def _make_layer():
        return {
            "w_q_s": _put(rng.normal(0, 0.15, (H * C_h, C_s))),
            "b_q_s": _put(rng.normal(0, 0.05, (H * C_h,))),
            "w_k_s": _put(rng.normal(0, 0.15, (H * C_h, C_s))),
            "w_v_s": _put(rng.normal(0, 0.15, (H * C_h, C_s))),
            "w_q_pts": _put(rng.normal(0, 0.1, (H * N_qp * 3, C_s))),
            "w_k_pts": _put(rng.normal(0, 0.1, (H * N_qp * 3, C_s))),
            "w_v_pts": _put(rng.normal(0, 0.1, (H * N_vp * 3, C_s))),
            "w_pb": _put(rng.normal(0, 0.1, (H, C_z))),
            "head_weights": _put(rng.normal(0, 0.2, (H,))),
            "w_o": _put(rng.normal(0, 0.1, (C_s, c_cat))),
            "ipa_ln_g": _put(rng.uniform(0.9, 1.1, (C_s,))),
            "trans_w1": _put(rng.normal(0, 0.15, (C_s, C_s))),
            "trans_w2": _put(rng.normal(0, 0.15, (C_s, C_s))),
            "trans_w3": _put(rng.normal(0, 0.15, (C_s, C_s))),
            "trans_ln_g": _put(rng.uniform(0.9, 1.1, (C_s,))),
            "w_bb": _put(rng.normal(0, 0.05, (6, C_s))),
        }

    layer = _make_layer()
    s_m, r_m, t_m, tr_r_m, tr_t_m = jax.jit(
        lambda s_, z_, l_: af3.metal_structure_module_fwd(
            s_, z_, [l_], n_iters=8, shared_weights=True, raw_head_w=True, write_traj=True, ipa_eps=1e-6
        )
    )(s_in, zz, layer)

    dets = np.linalg.det(np.asarray(r_m))
    assert np.allclose(dets, 1.0, atol=1e-5)
    assert tr_r_m.shape == (8, B, N, 3, 3)
    assert tr_t_m.shape == (8, B, N, 3)

    # Pure JAX FP32 reference for 8-iter shared-weight StructureModule.
    cur_s = s_in
    cur_r = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (B, N, 3, 3))
    cur_t = jnp.zeros((B, N, 3), dtype=jnp.float32)
    pb_ref = zz @ layer["w_pb"].T
    for _ in range(8):
        qs_ = (cur_s @ layer["w_q_s"].T + layer["b_q_s"]).reshape(B, N, H, C_h)
        ks_ = (cur_s @ layer["w_k_s"].T).reshape(B, N, H, C_h)
        vs_ = (cur_s @ layer["w_v_s"].T).reshape(B, N, H, C_h)
        qp_ = (cur_s @ layer["w_q_pts"].T).reshape(B, N, H, N_qp, 3)
        kp_ = (cur_s @ layer["w_k_pts"].T).reshape(B, N, H, N_qp, 3)
        vp_ = (cur_s @ layer["w_v_pts"].T).reshape(B, N, H, N_vp, 3)
        os_, opl, opn, op = _jax_ipa_v2_ref(
            qs_, ks_, vs_, qp_, kp_, vp_, cur_r, cur_t, layer["head_weights"], pb_ref, zz, None,
            raw_head_w=True, eps=1e-6,
        )
        cat = jnp.concatenate(
            [
                os_.reshape(B, N, H * C_h),
                opl.reshape(B, N, H * N_vp * 3),
                opn.reshape(B, N, H * N_vp),
                op.reshape(B, N, H * C_z),
            ],
            axis=-1,
        )
        cur_s = _jax_layernorm_ref(cur_s + cat @ layer["w_o"].T, layer["ipa_ln_g"], None, 1e-5)
        h1 = jax.nn.relu(cur_s @ layer["trans_w1"].T)
        h2 = jax.nn.relu(h1 @ layer["trans_w2"].T)
        cur_s = _jax_layernorm_ref(cur_s + h2 @ layer["trans_w3"].T, layer["trans_ln_g"], None, 1e-5)
        bb = cur_s @ layer["w_bb"].T
        b_, c_, d_ = bb[..., 0], bb[..., 1], bb[..., 2]
        nrm = jnp.sqrt(1.0 + b_ * b_ + c_ * c_ + d_ * d_)
        qa, qx, qy, qz = 1.0 / nrm, b_ / nrm, c_ / nrm, d_ / nrm
        r_d = jnp.stack(
            [
                jnp.stack([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qa * qz), 2 * (qx * qz + qa * qy)], axis=-1),
                jnp.stack([2 * (qx * qy + qa * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qa * qx)], axis=-1),
                jnp.stack([2 * (qx * qz - qa * qy), 2 * (qy * qz + qa * qx), 1 - 2 * (qx * qx + qy * qy)], axis=-1),
            ],
            axis=-2,
        )
        next_r = cur_r @ r_d
        next_t = jnp.einsum("bnij,bnj->bni", cur_r, bb[..., 3:6]) + cur_t
        cur_r, cur_t = next_r, next_t
    assert _rel_l2(np.asarray(s_m), np.asarray(cur_s)) < 1e-4
    assert _rel_l2(np.asarray(r_m), np.asarray(cur_r)) < 1e-4
    assert _rel_l2(np.asarray(t_m), np.asarray(cur_t)) < 1e-4
