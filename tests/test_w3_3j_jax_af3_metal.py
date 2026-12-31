# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 3J tests: shared JAX-Metal external FFI, AF3 Metal ops, and JAX 0.11.2 fixes.

Split cleanly:
  - CPU tests (`test_cpu_*`): zero Metal/GPU execution. Run with `-k cpu`.
  - Live GPU tests (`@pytest.mark.gpu`, `test_gpu_*`): run on Apple Silicon
    with `metaljax 0.11.9+fbc9` exporting `metaljax_register_external_ffi`.
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = REPO_ROOT / "csrc" / "metal_core"
FFI_DIR = REPO_ROOT / "csrc" / "jax_metal_ffi"
FFI_HEADER = FFI_DIR / "afm_jax_metal_ffi.h"
FFI_MM = FFI_DIR / "afm_jax_metal_ffi.mm"

_CORE_MM_FILES = [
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
]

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


def _run_checked(cmd: list[str], desc: str, *, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, input=input_text, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"{desc} failed (exit {proc.returncode}):\n"
        f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return proc


def _compile_all_dylibs(out_dir: Path) -> tuple[Path, Path]:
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
            *[str(p) for p in _CORE_MM_FILES],
            "-framework", "Metal", "-framework", "Foundation",
            "-o", str(core_dylib),
        ],
        "compile libariax_formers_core_metal.dylib (6 .mm)",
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


# ---------------------------------------------------------------------------
# Pure CPU tests (ZERO Metal/GPU execution)
# ---------------------------------------------------------------------------


def test_cpu_c99_header_compile_link_and_negative_validation(tmp_path: Path) -> None:
    assert sys.platform == "darwin", "Metal compile/link check requires macOS"
    hdr_text = FFI_HEADER.read_text(encoding="utf-8")
    includes = re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', hdr_text, flags=re.MULTILINE)
    assert includes == ["stddef.h", "stdint.h"], f"Unexpected includes: {includes}"

    probe = f"""
#include <stddef.h>
#include "{FFI_HEADER}"
int main(void) {{
    if (sizeof(AfmJaxMetalSingleApbAttrV1) != 24u) return 1;
    if (sizeof(AfmJaxMetalTriMulAttrV1) != 32u) return 2;
    if (sizeof(AfmJaxMetalSwiGluAttrV1) != 24u) return 3;
    if (sizeof(AfmJaxMetalAtomWindowAttrV1) != 32u) return 4;
    if (sizeof(AfmJaxMetalHornAlignAttrV1) != 16u) return 5;
    if (sizeof(AfmJaxMetalPairformerStackAttrV1) != 80u) return 6;
    if (sizeof(AfmJaxMetalMsaStackAttrV1) != 88u) return 7;
    if (sizeof(AfmJaxMetalDiffTransformerAttrV1) != 72u) return 8;
    return 0;
}}
"""
    _run_checked(
        ["clang", "-x", "c", "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fsyntax-only", "-"],
        "C99 syntax check",
        input_text=probe,
    )
    _run_checked(
        ["clang++", "-x", "c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-"],
        "C++20 syntax check",
        input_text=probe,
    )

    core_dylib, ffi_dylib = _compile_all_dylibs(tmp_path)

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

    # Pure-CPU check of _metal_af3 ctypes desc mirrors and binary attr packers.
    from ariax_formers.metal import _metal_af3 as af3

    assert ctypes.sizeof(af3._CAfmMetalMsaStackDescV1) == 240
    assert ctypes.sizeof(af3._CAfmMetalDiffTransformerDescV1) == 200
    assert ctypes.sizeof(af3._CAfmMetalSpanV1) == 24
    assert len(af3.pack_triattn_attr(flags=0)) == 24
    assert len(af3.pack_gemm_attr(flags=0)) == 24
    assert len(af3.pack_single_apb_attr(flags=0)) == 24
    assert len(af3.pack_trimul_attr(flags=0)) == 32
    assert len(af3.pack_swiglu_attr(flags=0)) == 24
    assert len(af3.pack_atom_window_attr(flags=0)) == 32
    assert len(af3.pack_horn_align_attr(flags=0)) == 16
    assert len(af3.pack_pairformer_stack_attr(
        flags=0, dtype_code=0, B=1, L=4, C_z=8, C_m=8, H_ta=2, D_ta=4, H_z_ff=16,
        C_s=0, H_s=0, D_s=0, H_s_ff=0, n_blocks=1,
    )) == 80
    assert len(af3.pack_msa_stack_attr(
        flags=0, dtype_code=0, B=1, S=2, L=4, C_m=8, C_z=8, C_o=4, H_pwa=2, D_pwa=4,
        H_m_ff=16, C_tm=8, H_ta=2, D_ta=4, H_z_ff=16,
    )) == 88
    assert len(af3.pack_diff_transformer_attr(
        flags=0, dtype_code=0, B=1, L=4, C_a=8, C_s=8, C_z=8, H=2, D=4, H_ff=16, n_blocks=1,
    )) == 72

    # Check exact C sizeof match for the remaining 3 core desc structs too.
    sz_probe = f"""
#include <stdio.h>
#include "{CORE_DIR / 'afm_metal_pairformer_v1.h'}"
#include "{CORE_DIR / 'afm_metal_msa_v1.h'}"
#include "{CORE_DIR / 'afm_metal_diffusion_v1.h'}"
int main(void) {{
    printf("%zu %zu %zu %zu %zu\\n",
        sizeof(AfmMetalTriMulFullDescV1),
        sizeof(AfmMetalPairSwigluDescV1),
        sizeof(AfmMetalPairformerStackDescV1),
        sizeof(AfmMetalMsaStackDescV1),
        sizeof(AfmMetalDiffTransformerDescV1));
    return 0;
}}
"""
    exe = tmp_path / "sz_probe"
    _run_checked(["clang", "-x", "c", "-std=c99", "-I", str(CORE_DIR), "-", "-o", str(exe)], "sz_probe compile", input_text=sz_probe)
    sz_out = _run_checked([str(exe)], "sz_probe run").stdout.strip().split()
    c_tm, c_sw, c_pf, c_msa, c_dt = (int(x) for x in sz_out)
    assert ctypes.sizeof(af3._CAfmMetalTriMulFullDescV1) == c_tm
    assert ctypes.sizeof(af3._CAfmMetalPairSwigluDescV1) == c_sw
    assert ctypes.sizeof(af3._CAfmMetalPairformerStackDescV1) == c_pf
    assert ctypes.sizeof(af3._CAfmMetalMsaStackDescV1) == c_msa
    assert ctypes.sizeof(af3._CAfmMetalDiffTransformerDescV1) == c_dt

    # metaljax_register_external_ffi is absent in core_dylib handle (zero GPU).
    core_lib = ctypes.CDLL(str(core_dylib), mode=getattr(ctypes, "RTLD_GLOBAL", 0))
    lib = ctypes.CDLL(str(ffi_dylib))
    lib.afm_jax_metal_ffi_dispatch_v1.argtypes = [
        ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint64,
        ctypes.c_char_p, ctypes.c_uint64,
    ]
    lib.afm_jax_metal_ffi_dispatch_v1.restype = ctypes.c_int
    lib.afm_jax_metal_ffi_register_with_metaljax_v1.argtypes = [ctypes.c_void_p]
    lib.afm_jax_metal_ffi_register_with_metaljax_v1.restype = ctypes.c_int

    err_buf = ctypes.create_string_buffer(256)
    rc = lib.afm_jax_metal_ffi_dispatch_v1(None, None, None, 0, None, 0, None, None, 0, err_buf, 256)
    assert rc == 1 and b"target_name" in err_buf.value

    rc2 = lib.afm_jax_metal_ffi_dispatch_v1(
        b"afm_metal_ffi.unknown_v1", None, None, 0, None, 0, None, None, 0, err_buf, 256
    )
    assert rc2 == 1 and len(err_buf.value) > 0

    reg_rc = lib.afm_jax_metal_ffi_register_with_metaljax_v1(ctypes.c_void_p(core_lib._handle))
    assert reg_rc == 2  # AFM_JAX_METAL_ERR_UNSUPPORTED


def test_cpu_metal_af3_lazy_import_and_fail_open(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = _run_checked(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from ariax_formers.metal import get_metal_af2_backend; "
                "b = get_metal_af2_backend(); "
                "_ = b.supports_af3_ops; _ = b.get_af3_ops(); "
                "assert 'jax' not in sys.modules, 'jax eagerly imported!'; "
                "assert 'torch' not in sys.modules, 'torch eagerly imported!'"
            ),
        ],
        "zero-JAX/zero-torch import check",
    )
    assert proc.returncode == 0

    from ariax_formers.metal import _metal_af3 as af3
    from ariax_formers.metal.backend import get_metal_af2_backend

    b = get_metal_af2_backend()
    with (
        mock.patch("ariax_formers.metal._apple._native_apple", return_value=True),
        mock.patch("ariax_formers.metal._apple._plugin_installed", return_value=True),
        mock.patch("ariax_formers.metal._metal_af3.has_external_ffi_support", return_value=True),
    ):
        monkeypatch.delenv("AFM_DISABLE", raising=False)
        monkeypatch.delenv("AFM_METAL_DISABLE", raising=False)
        monkeypatch.delenv("AFM_METAL_AF3", raising=False)
        monkeypatch.delenv("JAX_PLATFORMS", raising=False)
        monkeypatch.delenv("JAX_PLATFORM_NAME", raising=False)
        monkeypatch.setenv("AFM_BACKEND", "metal")
        assert b.supports_af3_ops is True
        ops = b.get_af3_ops()
        assert set(ops) == set(af3.AF3_SUPPORTED_CLASSES) | {"dispatch"}

        # Kill switches fail open cleanly.
        monkeypatch.setenv("AFM_METAL_AF3", "0")
        assert b.supports_af3_ops is False
        assert b.get_af3_ops() == {}
        monkeypatch.delenv("AFM_METAL_AF3", raising=False)

        monkeypatch.setenv("AFM_BACKEND", "cuda")
        assert b.supports_af3_ops is False
        assert b.get_af3_ops() == {}
        monkeypatch.setenv("AFM_BACKEND", "metal")

        assert af3.metal_af3_dispatch("UnknownClass", object()) is None
        assert af3.metal_af3_dispatch("PairformerStack", object(), is_training=True) is None
        assert af3.metal_af3_dispatch("PairformerStack", object(), use_ffi=False) is None

    with mock.patch("ariax_formers.metal._metal_af3.has_external_ffi_support", return_value=False):
        assert b.supports_af3_ops is False
        assert b.get_af3_ops() == {}
        assert af3.metal_af3_dispatch("PairformerStack", object()) is None


def test_cpu_plugins_alphafold3_routes_metal_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.plugins import alphafold3 as af3_plugin

    called: list[tuple[str, object]] = []

    class _FakeMetalBackend:
        name = "metal"
        backend_name = "metal"
        supports_af3_ops = True
        supported_precisions = ("exact",)

        def is_available(self) -> bool:
            return True

        def device_summary(self) -> str:
            return "Apple M5 Max"

        def get_af3_ops(self):
            def _fn(cname, inst, *args, **kwargs):
                del args, kwargs
                called.append((cname, inst))
                return ("metal_s", "metal_z")

            return {k: _fn for k in ("PairformerStack", "PairformerIteration", "MsaModule", "DiffusionTransformer")}

    fake = _FakeMetalBackend()
    monkeypatch.setenv("AFM_BACKEND", "metal")
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    with (
        mock.patch("ariax_formers.core.backends.select_af2_backend", return_value=fake),
        mock.patch.object(af3_plugin, "_ensure_af3_ffi_backend", side_effect=AssertionError("CUDA must not be called")),
    ):
        handled, out = af3_plugin._dispatch_af3_alt_backend_ops(
            "alphafold3",
            "PairFormerIteration",
            SimpleNamespace(with_single=True),
            (None, object()),
            {},
            strict=False,
        )
    assert handled is True
    assert out == ("metal_z", "metal_s")
    assert len(called) == 1 and called[0][0] == "PairformerIteration"

    # Also verify AFM_BACKEND=auto picks Metal when select_af2_backend returns Metal.
    called.clear()
    monkeypatch.setenv("AFM_BACKEND", "auto")
    with (
        mock.patch("ariax_formers.core.backends.select_af2_backend", return_value=fake),
        mock.patch("ariax_formers.core.backends.is_cuda_selected", return_value=False),
    ):
        handled2, out2 = af3_plugin._dispatch_af3_alt_backend_ops(
            "alphafold3", "EvoformerIteration", object(), (object(), object()), {}, strict=False
        )
    assert handled2 is True
    assert out2 == {"msa": "metal_s", "pair": "metal_z"}
    assert len(called) == 1 and called[0][0] == "MsaModule"


def test_cpu_metal_trunk_jax_config_compat() -> None:
    from ariax_formers.metal import _metal_trunk as trunk

    saved_jax = trunk.jax
    saved_ready = trunk._JAX_READY
    try:
        # Simulate a JAX module lacking `.config` attribute directly.
        fake_jax = SimpleNamespace(
            dtypes=SimpleNamespace(issubdtype=lambda _a, _b: False, prng_key=object()),
        )
        trunk.jax = fake_jax
        trunk._JAX_READY = True
        assert trunk._jax_config_value("jax_default_prng_impl", "threefry2x32") == "threefry2x32"
        assert trunk._jax_config_value("jax_threefry_partitionable", True) is True
        assert trunk._is_threefry2x32_key(SimpleNamespace(dtype=object())) is True
    finally:
        trunk.jax = saved_jax
        trunk._JAX_READY = saved_ready


def test_cpu_pairformer_slot_table_and_swap_ab() -> None:
    pytest.importorskip("jax")
    from ariax_formers.jax import pairformer_ops as pf_ops
    from ariax_formers.metal import _metal_af3 as af3

    C_z, C_m, H_ta, D_ta, H_z_ff = 16, 16, 2, 8, 32

    def _tm():
        return {
            "ln_in_scale": np.ones((C_z,), np.float32),
            "ln_out_scale": np.ones((C_m,), np.float32),
            "left_p_w": np.full((C_m, C_z), 1.0, np.float32),
            "left_g_w": np.full((C_m, C_z), 2.0, np.float32),
            "right_p_w": np.full((C_m, C_z), 3.0, np.float32),
            "right_g_w": np.full((C_m, C_z), 4.0, np.float32),
            "out_p_w": np.zeros((C_z, C_m), np.float32),
            "out_g_w": np.zeros((C_z, C_z), np.float32),
        }

    def _ta():
        hd = H_ta * D_ta
        return {
            "ln_scale": np.ones((C_z,), np.float32),
            "q_w": np.zeros((hd, C_z), np.float32),
            "k_w": np.zeros((hd, C_z), np.float32),
            "v_w": np.zeros((hd, C_z), np.float32),
            "g_w": np.zeros((hd, C_z), np.float32),
            "b_w": np.zeros((H_ta, C_z), np.float32),
            "o_w": np.zeros((C_z, hd), np.float32),
        }

    blk = {
        "tm_out": _tm(),
        "tm_in": _tm(),
        "ta_start": _ta(),
        "ta_end": _ta(),
        "pair_trans": {
            "ln_scale": np.ones((C_z,), np.float32),
            "w_a": np.zeros((H_z_ff, C_z), np.float32),
            "w_b": np.zeros((H_z_ff, C_z), np.float32),
            "w_out": np.zeros((C_z, H_z_ff), np.float32),
        },
    }
    cfg = {
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_TRIMUL_IN_SWAP_AB,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "C_z_mid": C_m,
        "H_tri": H_ta,
        "D_tri": D_ta,
        "trans_factor": 2,
        "ln_eps_f32": 1e-5,
    }
    z = np.zeros((4, 4, C_z), np.float32)
    with mock.patch.object(af3, "_pairformer_scratch_bytes", return_value=4096):
        packed = af3._pairformer_ops_from_cfg(None, z, [blk], cfg)
    assert packed is not None
    operands, out_specs, bcfg, unbatched_z, unbatched_s = packed
    assert unbatched_z is True and unbatched_s is False
    assert len(out_specs) == 2
    expected_slots = af3.AFM_JAX_METAL_PF_HEADER_SLOTS + af3.AFM_JAX_METAL_PF_BLOCK_STRIDE
    assert len(bcfg) == 80 + expected_slots * 2
    tbl = struct.unpack(f"<{expected_slots}H", bcfg[80:])
    # tm_in starts at slot 4 + 10 = 14; w_a is +2, w_ga is +3, w_b is +4, w_gb is +5.
    assert float(operands[tbl[14 + 2]][0, 0]) == 3.0
    assert float(operands[tbl[14 + 3]][0, 0]) == 4.0
    assert float(operands[tbl[14 + 4]][0, 0]) == 1.0
    assert float(operands[tbl[14 + 5]][0, 0]) == 2.0

    # Unsupported norm_kind / SKIP_TRIMUL / SINGLE_ADALN fail open cleanly.
    assert af3._pairformer_ops_from_cfg(None, z, [blk], {**cfg, "norm_kind": pf_ops.AFM_PF_NORM_RMS}) is None
    assert af3._pairformer_ops_from_cfg(None, z, [blk], {**cfg, "op_flags": pf_ops.AFM_PF_OP_SKIP_TRIMUL}) is None
    assert af3._pairformer_ops_from_cfg(None, z, [blk], {**cfg, "op_flags": pf_ops.AFM_PF_OP_SINGLE_ADALN}) is None


def test_cpu_af3_bit7_aliases_zero_widths_and_mixed_dtype() -> None:
    pytest.importorskip("jax")
    from ariax_formers.jax import pairformer_ops as pf_ops
    from ariax_formers.metal import _metal_af3 as af3

    assert af3.AFM_JAX_METAL_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE == (1 << 7)
    assert af3.AFM_JAX_METAL_MSA_STACK_FLAG_MSA_TRANS_RELU == (1 << 7)
    assert af3.AFM_JAX_METAL_MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE == (1 << 8)

    B, L, S, C_z, C_s, C_m, C_o, H_ta, D_ta, H_s, D_s, H_m, D_m = 1, 4, 2, 8, 8, 8, 4, 2, 4, 2, 4, 2, 4
    H_ff = 16

    def _tm():
        return {
            "ln_in_scale": np.ones((C_z,), np.float32), "ln_out_scale": np.ones((C_m,), np.float32),
            "left_p_w": np.full((C_m, C_z), 1.0, np.float32), "left_g_w": np.full((C_m, C_z), 2.0, np.float32),
            "right_p_w": np.full((C_m, C_z), 3.0, np.float32), "right_g_w": np.full((C_m, C_z), 4.0, np.float32),
            "out_p_w": np.zeros((C_z, C_m), np.float32), "out_g_w": np.zeros((C_z, C_z), np.float32),
        }

    def _ta():
        hd = H_ta * D_ta
        return {
            "ln_scale": np.ones((C_z,), np.float32),
            "q_w": np.zeros((hd, C_z), np.float32), "k_w": np.zeros((hd, C_z), np.float32),
            "v_w": np.zeros((hd, C_z), np.float32), "g_w": np.zeros((hd, C_z), np.float32),
            "b_w": np.zeros((H_ta, C_z), np.float32), "o_w": np.zeros((C_z, hd), np.float32),
        }

    def _sw(c: int, h: int):
        return {
            "ln_scale": np.ones((c,), np.float32),
            "w_a": np.zeros((h, c), np.float32), "w_b": np.zeros((h, c), np.float32),
            "w_out": np.zeros((c, h), np.float32),
        }

    def _rl(c: int, h: int):
        return {
            "ln_scale": np.ones((c,), np.float32),
            "w_1": np.zeros((h, c), np.float32), "w_2": np.zeros((c, h), np.float32),
        }

    pf_blk = {
        "tm_out": _tm(), "tm_in": _tm(), "ta_start": _ta(), "ta_end": _ta(),
        "pair_trans": _sw(C_z, H_ff),
        "single_apb": {
            "ln_s_scale": np.ones((C_s,), np.float32), "ln_z_scale": np.ones((C_z,), np.float32),
            "z_proj_w": np.zeros((H_s, C_z), np.float32),
            "q_w": np.zeros((H_s * D_s, C_s), np.float32), "q_b": np.zeros((H_s * D_s,), np.float32),
            "k_w": np.zeros((H_s * D_s, C_s), np.float32), "v_w": np.zeros((H_s * D_s, C_s), np.float32),
            "g_w": np.zeros((H_s * D_s, C_s), np.float32), "o_w": np.zeros((C_s, H_s * D_s), np.float32),
        },
        "single_trans": _sw(C_s, H_ff),
    }
    pf_cfg = {
        "op_flags": (
            pf_ops.AFM_PF_OP_TRANS_SWIGLU
            | pf_ops.AFM_PF_OP_SINGLE_APB
            | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS
            | pf_ops.AFM_PF_OP_TRIMUL_IN_SWAP_AB
            | pf_ops.AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE
        ),
        "norm_kind": pf_ops.AFM_PF_NORM_LN, "norm_has_offset": False,
        "C_z_mid": C_m, "H_tri": H_ta, "D_tri": D_ta, "H_s": H_s, "D_s": D_s,
        "pair_trans_hidden": 0, "single_trans_hidden": 0, "eps_norm": 1e-6,
    }
    z = np.zeros((B, L, L, C_z), np.float32)
    s = np.zeros((B, L, C_s), np.float32)
    with mock.patch.object(af3, "_pairformer_scratch_bytes", return_value=4096):
        packed = af3._pairformer_ops_from_cfg(s, z, [pf_blk], pf_cfg)
    assert packed is not None
    ops, out_specs, bcfg, _, _ = packed
    pf_flags, = struct.unpack_from("<I", bcfg, 8)
    hz_ff_packed, _, _, _, hs_ff_packed = struct.unpack_from("<IIIII", bcfg, 40)
    eps_packed, = struct.unpack_from("<f", bcfg, 68)
    assert pf_flags & af3.AFM_JAX_METAL_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE
    assert hz_ff_packed == H_ff and hs_ff_packed == H_ff
    assert abs(eps_packed - 1e-6) < 1e-10
    expected_slots = af3.AFM_JAX_METAL_PF_HEADER_SLOTS + af3.AFM_JAX_METAL_PF_BLOCK_STRIDE
    tbl = struct.unpack(f"<{expected_slots}H", bcfg[80:])
    assert float(ops[tbl[14 + 2]][0, 0]) == 3.0  # tm_in swap retained
    assert out_specs[0][1] == z.dtype and out_specs[1][1] == s.dtype

    # N7: mixed s/z dtypes must be rejected cleanly before packing.
    with mock.patch.object(af3, "_pairformer_scratch_bytes", return_value=4096):
        assert af3._pairformer_ops_from_cfg(s.astype(np.float16), z, [pf_blk], pf_cfg) is None
    with pytest.raises(ValueError, match="Unsupported Pairformer configuration"):
        af3.metal_pairformer_stack_fwd(z, [pf_blk], pf_cfg, s_in=s.astype(np.float16))

    # MSA stack: bit 8 distinct from bit 7 (MSA_TRANS_RELU), aliases H_msa/D_msa/eps_norm, zero msa_trans_hidden inferred.
    def _msa_blk(is_relu: bool):
        return {
            "msa_opm": {
                "ln_scale": np.ones((C_z,), np.float32), "left_w": np.zeros((C_o, C_z), np.float32),
                "right_w": np.zeros((C_o, C_z), np.float32), "out_w": np.zeros((C_z, C_o * C_o), np.float32),
            },
            "msa_pwa": {
                "ln_m_scale": np.ones((C_z,), np.float32), "ln_z_scale": np.ones((C_z,), np.float32),
                "z_proj_w": np.zeros((H_m, C_z), np.float32), "v_w": np.zeros((H_m * D_m, C_z), np.float32),
                "g_w": np.zeros((H_m * D_m, C_z), np.float32), "o_w": np.zeros((C_z, H_m * D_m), np.float32),
            },
            "msa_trans": _rl(C_z, H_ff) if is_relu else _sw(C_z, H_ff),
            "tm_out": _tm(), "tm_in": _tm(), "ta_start": _ta(), "ta_end": _ta(),
            "pair_trans": _rl(C_z, H_ff) if is_relu else _sw(C_z, H_ff),
        }

    m = np.zeros((B, S, L, C_z), np.float32)
    captured: list[tuple[list, bytes]] = []

    def _fake_ffi(_name, operands, _out_specs, cfg_bytes):
        captured.append((operands, cfg_bytes))
        return (m, z, np.zeros((4096,), np.uint8))

    for is_relu in (False, True):
        captured.clear()
        m_flags = pf_ops.AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE | pf_ops.AFM_PF_OP_TRIMUL_IN_SWAP_AB
        if not is_relu:
            m_flags |= pf_ops.AFM_PF_OP_TRANS_SWIGLU
        msa_cfg = {
            "op_flags": m_flags, "norm_kind": pf_ops.AFM_PF_NORM_LN, "norm_has_offset": False,
            "C_opm": C_o, "H_msa": H_m, "D_msa": D_m, "C_z_mid": C_m,
            "H_tri": H_ta, "D_tri": D_ta, "msa_trans_hidden": 0, "pair_trans_hidden": 0, "eps_norm": 2e-6,
        }
        with mock.patch.object(af3, "_msa_stack_scratch_bytes", return_value=4096), mock.patch.object(
            af3, "ext_ffi_call", side_effect=_fake_ffi
        ):
            af3.metal_msa_stack_fwd(m, z, [_msa_blk(is_relu)], msa_cfg)
        assert len(captured) == 1
        m_ops, m_cfg_b = captured[0]
        got_flags, = struct.unpack_from("<I", m_cfg_b, 8)
        h_pwa_p, d_pwa_p, h_m_ff_p, _, _, _, h_z_ff_p = struct.unpack_from("<IIIIIII", m_cfg_b, 40)
        eps_m_p, = struct.unpack_from("<f", m_cfg_b, 76)
        assert bool(got_flags & af3.AFM_JAX_METAL_MSA_STACK_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE) is True
        assert bool(got_flags & af3.AFM_JAX_METAL_MSA_STACK_FLAG_MSA_TRANS_RELU) is is_relu
        assert (h_pwa_p, d_pwa_p, h_m_ff_p, h_z_ff_p) == (H_m, D_m, H_ff, H_ff)
        assert abs(eps_m_p - 2e-6) < 1e-10
        m_slots = af3.AFM_JAX_METAL_MSA_HEADER_SLOTS + af3.AFM_JAX_METAL_MSA_BLOCK_STRIDE
        m_tbl = struct.unpack(f"<{m_slots}H", m_cfg_b[88:])
        tm_in_off = 5 + 8 + 9 + 7 + 10
        assert float(m_ops[m_tbl[tm_in_off + 2]][0, 0]) == 3.0  # tm_in swap retained

    # Negative width / zero weight width rejected cleanly.
    bad_msa_cfg = {
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU, "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "C_opm": C_o, "H_msa": 0, "D_msa": D_m, "C_z_mid": C_m, "H_tri": H_ta, "D_tri": D_ta,
    }
    with pytest.raises(ValueError, match="positive"):
        af3.metal_msa_stack_fwd(m, z, [_msa_blk(False)], bad_msa_cfg)
    bad_blk = _msa_blk(False)
    bad_blk["msa_trans"] = {**bad_blk["msa_trans"], "w_a": np.zeros((0, C_z), np.float32)}
    with pytest.raises(ValueError, match="positive"):
        af3.metal_msa_stack_fwd(
            m, z, [bad_blk],
            {**bad_msa_cfg, "H_msa": H_m, "msa_trans_hidden": 0},
        )


def test_cpu_audit3_pairformer_seq_mask_outer_product() -> None:
    pytest.importorskip("jax")
    from ariax_formers.jax import pairformer_ops as pf_ops
    from ariax_formers.metal import _metal_af3 as af3

    B, L, C_z, C_s, C_m, H_ta, D_ta, H_s, D_s = 2, 4, 8, 8, 8, 2, 4, 2, 4
    H_ff = C_z * 2

    def _tm():
        return {
            "ln_in_scale": np.ones((C_z,), np.float32),
            "ln_out_scale": np.ones((C_m,), np.float32),
            "left_p_w": np.zeros((C_m, C_z), np.float32),
            "left_g_w": np.zeros((C_m, C_z), np.float32),
            "right_p_w": np.zeros((C_m, C_z), np.float32),
            "right_g_w": np.zeros((C_m, C_z), np.float32),
            "out_p_w": np.zeros((C_z, C_m), np.float32),
            "out_g_w": np.zeros((C_z, C_z), np.float32),
        }

    def _ta():
        hd = H_ta * D_ta
        return {
            "ln_scale": np.ones((C_z,), np.float32),
            "q_w": np.zeros((hd, C_z), np.float32),
            "k_w": np.zeros((hd, C_z), np.float32),
            "v_w": np.zeros((hd, C_z), np.float32),
            "g_w": np.zeros((hd, C_z), np.float32),
            "b_w": np.zeros((H_ta, C_z), np.float32),
            "o_w": np.zeros((C_z, hd), np.float32),
        }

    blk = {
        "tm_out": _tm(),
        "tm_in": _tm(),
        "ta_start": _ta(),
        "ta_end": _ta(),
        "pair_trans": {
            "ln_scale": np.ones((C_z,), np.float32),
            "w_a": np.zeros((H_ff, C_z), np.float32),
            "w_b": np.zeros((H_ff, C_z), np.float32),
            "w_out": np.zeros((C_z, H_ff), np.float32),
        },
        "single_apb": {
            "ln_s_scale": np.ones((C_s,), np.float32),
            "ln_z_scale": np.ones((C_z,), np.float32),
            "z_proj_w": np.zeros((H_s, C_z), np.float32),
            "q_w": np.zeros((H_s * D_s, C_s), np.float32),
            "k_w": np.zeros((H_s * D_s, C_s), np.float32),
            "v_w": np.zeros((H_s * D_s, C_s), np.float32),
            "g_w": np.zeros((H_s * D_s, C_s), np.float32),
            "o_w": np.zeros((C_s, H_s * D_s), np.float32),
        },
        "single_trans": {
            "ln_scale": np.ones((C_s,), np.float32),
            "w_a": np.zeros((H_ff, C_s), np.float32),
            "w_b": np.zeros((H_ff, C_s), np.float32),
            "w_out": np.zeros((C_s, H_ff), np.float32),
        },
    }
    z = np.zeros((B, L, L, C_z), np.float32)
    s = np.zeros((B, L, C_s), np.float32)
    seq_mask = np.array([[1, 1, 0, 1], [1, 0, 0, 1]], dtype=np.float32)
    pair_mask = np.ones((B, L, L), dtype=np.float32)
    pair_mask[0, 0, 3] = 0.0
    outer = seq_mask[:, :, None] * seq_mask[:, None, :]

    cfg_pair = {
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "C_z_mid": C_m,
        "H_tri": H_ta,
        "D_tri": D_ta,
        "trans_factor": 2,
    }
    cfg_single = {
        **cfg_pair,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB,
        "H_s": H_s,
        "D_s": D_s,
    }
    with mock.patch.object(af3, "_pairformer_scratch_bytes", return_value=4096):
        # Pair-only with seq_mask only -> effective pair_mask = outer(seq_mask, seq_mask), HAS_SEQ_MASK unset.
        ops, _, bcfg, _, _ = af3._pairformer_ops_from_cfg(None, z, [blk], cfg_pair, seq_mask=seq_mask)
        flags = struct.unpack_from("<I", bcfg, 8)[0]
        assert flags & af3.AFM_JAX_METAL_PF_FLAG_HAS_PAIR_MASK
        assert not (flags & af3.AFM_JAX_METAL_PF_FLAG_HAS_SEQ_MASK)
        tbl = struct.unpack(f"<{af3.AFM_JAX_METAL_PF_HEADER_SLOTS}H", bcfg[80 : 80 + 8])
        np.testing.assert_allclose(np.asarray(ops[tbl[2]]), outer)

        # Pair+single with both masks -> effective pair_mask = pair_mask * outer(seq_mask, seq_mask).
        ops2, _, bcfg2, _, _ = af3._pairformer_ops_from_cfg(s, z, [blk], cfg_single, pair_mask=pair_mask, seq_mask=seq_mask)
        flags2 = struct.unpack_from("<I", bcfg2, 8)[0]
        assert flags2 & af3.AFM_JAX_METAL_PF_FLAG_HAS_PAIR_MASK
        assert flags2 & af3.AFM_JAX_METAL_PF_FLAG_HAS_SEQ_MASK
        tbl2 = struct.unpack(f"<{af3.AFM_JAX_METAL_PF_HEADER_SLOTS}H", bcfg2[80 : 80 + 8])
        np.testing.assert_allclose(np.asarray(ops2[tbl2[2]]), pair_mask * outer)
        np.testing.assert_allclose(np.asarray(ops2[tbl2[3]]), seq_mask)


def test_cpu_audit5_and_13_diff_transformer_bias_and_s_cond() -> None:
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from ariax_formers.jax import pairformer_ops as pf_ops
    from ariax_formers.metal import _metal_af3 as af3

    L, C_s, H_s, D_s, tf = 4, 8, 2, 4, 2

    def _make_dt_blk():
        return {
            "single_apb": {
                "adaln_s_ln_scale": np.ones((C_s,), np.float32),
                "adaln_gamma_w": np.zeros((C_s, C_s), np.float32),
                "adaln_beta_w": np.zeros((C_s, C_s), np.float32),
                "q_w": np.zeros((H_s * D_s, C_s), np.float32),
                "k_w": np.zeros((H_s * D_s, C_s), np.float32),
                "v_w": np.zeros((H_s * D_s, C_s), np.float32),
                "g_w": np.zeros((H_s * D_s, C_s), np.float32),
                "o_w": np.zeros((C_s, H_s * D_s), np.float32),
                "og_w": np.zeros((C_s, C_s), np.float32),
            },
            "single_trans": {
                "adaln_s_ln_scale": np.ones((C_s,), np.float32),
                "adaln_gamma_w": np.zeros((C_s, C_s), np.float32),
                "adaln_beta_w": np.zeros((C_s, C_s), np.float32),
                "w_a": np.zeros((C_s * tf, C_s), np.float32),
                "w_b": np.zeros((C_s * tf, C_s), np.float32),
                "w_out": np.zeros((C_s, C_s * tf), np.float32),
                "og_w": np.zeros((C_s, C_s), np.float32),
            },
        }

    base_flags = pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB | pf_ops.AFM_PF_OP_SINGLE_ADALN
    cfg_shared = {
        "op_flags": base_flags, "norm_kind": pf_ops.AFM_PF_NORM_LN, "norm_has_offset": False,
        "H_s": H_s, "D_s": D_s, "trans_factor": tf, "ln_eps_f32": 1e-5,
    }
    cfg_per_blk = {**cfg_shared, "op_flags": base_flags | pf_ops.AFM_PF_OP_SINGLE_PER_BLOCK_BIAS}
    captured: list[tuple[list, bytes]] = []

    def _fake_call(_target, operands, out_specs, bcfg):
        captured.append((operands, bcfg))
        return [jnp.zeros(sp[0], dtype=sp[1]) for sp in out_specs]

    with (
        mock.patch.object(af3, "_diff_transformer_scratch_bytes", return_value=4096),
        mock.patch.object(af3, "ext_ffi_call", side_effect=_fake_call),
    ):
        # 1) B == n_blocks == 2, PER_BLOCK_BIAS unset -> [B, H, L, L] broadcast across blocks, rank-2 s_cond broadcast across batch.
        a = np.zeros((2, L, C_s), np.float32)
        sc2 = np.arange(L * C_s, dtype=np.float32).reshape(L, C_s)
        pb_bhll = np.arange(2 * H_s * L * L, dtype=np.float32).reshape(2, H_s, L, L)
        af3.metal_diff_transformer_fwd(a, sc2, [_make_dt_blk(), _make_dt_blk()], cfg_shared, pair_bias_in=pb_bhll)
        ops, _ = captured[-1]
        assert tuple(ops[1].shape) == (2, L, C_s)
        np.testing.assert_allclose(np.asarray(ops[1][0]), sc2)
        np.testing.assert_allclose(np.asarray(ops[1][1]), sc2)
        assert tuple(ops[2].shape) == (2, 2, H_s, L, L)
        np.testing.assert_allclose(np.asarray(ops[2][0, 1]), pb_bhll[0])
        np.testing.assert_allclose(np.asarray(ops[2][1, 0]), pb_bhll[1])

        # 2) B == 2, n_blocks == 3, PER_BLOCK_BIAS set -> 5D [n_blocks, B, H, L, L] transposed to [B, n_blocks, H, L, L].
        pb_5d = np.arange(3 * 2 * H_s * L * L, dtype=np.float32).reshape(3, 2, H_s, L, L)
        af3.metal_diff_transformer_fwd(
            a, np.zeros((2, L, C_s), np.float32),
            [_make_dt_blk(), _make_dt_blk(), _make_dt_blk()], cfg_per_blk, pair_bias_in=pb_5d,
        )
        ops2, _ = captured[-1]
        assert tuple(ops2[2].shape) == (2, 3, H_s, L, L)
        np.testing.assert_allclose(np.asarray(ops2[2]), np.transpose(pb_5d, (1, 0, 2, 3, 4)))

        # 3) Flag/rank mismatches raise ValueError.
        with pytest.raises(ValueError, match="incompatible with AFM_PF_OP_SINGLE_PER_BLOCK_BIAS"):
            af3.metal_diff_transformer_fwd(
                a, sc2, [_make_dt_blk()], cfg_per_blk, pair_bias_in=np.zeros((H_s, L, L), np.float32)
            )
        with pytest.raises(ValueError, match="requires AFM_PF_OP_SINGLE_PER_BLOCK_BIAS"):
            af3.metal_diff_transformer_fwd(
                a, sc2, [_make_dt_blk()], cfg_shared, pair_bias_in=np.zeros((1, 2, H_s, L, L), np.float32)
            )

        # 4) Mixed dtypes between a_in and s_cond / z_in / pair_bias_in must raise ValueError before packing.
        a_bf16 = np.zeros((2, L, C_s), np.float32).astype(jnp.bfloat16)
        with pytest.raises(ValueError, match="matching s_cond dtype"):
            af3.metal_diff_transformer_fwd(
                a_bf16, sc2, [_make_dt_blk()], cfg_shared, pair_bias_in=pb_bhll.astype(jnp.bfloat16)
            )
        with pytest.raises(ValueError, match="matching z_in dtype"):
            af3.metal_diff_transformer_fwd(
                a_bf16, sc2.astype(jnp.bfloat16), [_make_dt_blk()], cfg_shared,
                z_in=np.zeros((L, L, C_s), np.float32),
            )
        with pytest.raises(ValueError, match="matching pair_bias_in dtype"):
            af3.metal_diff_transformer_fwd(
                a_bf16, sc2.astype(jnp.bfloat16), [_make_dt_blk()], cfg_shared, pair_bias_in=pb_bhll
            )


def test_cpu_audit6_rejects_learned_gate_bias_g_b() -> None:
    pytest.importorskip("jax")
    from ariax_formers.jax import pairformer_ops as pf_ops
    from ariax_formers.metal import _metal_af3 as af3

    L, S, C, C_o, H, D, tf = 4, 2, 8, 4, 2, 4, 2
    z = np.zeros((L, L, C), np.float32)
    m = np.zeros((S, L, C), np.float32)

    def _tm():
        return {
            "ln_in_scale": np.ones((C,), np.float32), "ln_out_scale": np.ones((C,), np.float32),
            "left_p_w": np.zeros((C, C), np.float32), "left_g_w": np.zeros((C, C), np.float32),
            "right_p_w": np.zeros((C, C), np.float32), "right_g_w": np.zeros((C, C), np.float32),
            "out_p_w": np.zeros((C, C), np.float32), "out_g_w": np.zeros((C, C), np.float32),
        }

    def _ta(with_gb: bool = False):
        d = {
            "ln_scale": np.ones((C,), np.float32),
            "q_w": np.zeros((H * D, C), np.float32), "k_w": np.zeros((H * D, C), np.float32),
            "v_w": np.zeros((H * D, C), np.float32), "g_w": np.zeros((H * D, C), np.float32),
            "b_w": np.zeros((H, C), np.float32), "o_w": np.zeros((C, H * D), np.float32),
        }
        if with_gb:
            d["g_b"] = np.zeros((H * D,), np.float32)
        return d

    def _msa_blk(*, pwa_gb: bool = False, ta_gb: bool = False):
        pwa = {
            "ln_m_scale": np.ones((C,), np.float32), "ln_z_scale": np.ones((C,), np.float32),
            "z_proj_w": np.zeros((H, C), np.float32), "v_w": np.zeros((H * D, C), np.float32),
            "g_w": np.zeros((H * D, C), np.float32), "o_w": np.zeros((C, H * D), np.float32),
        }
        if pwa_gb:
            pwa["g_b"] = np.zeros((H * D,), np.float32)
        return {
            "msa_opm": {
                "ln_scale": np.ones((C,), np.float32), "left_w": np.zeros((C_o, C), np.float32),
                "right_w": np.zeros((C_o, C), np.float32), "out_w": np.zeros((C, C_o * C_o), np.float32),
            },
            "msa_pwa": pwa,
            "msa_trans": {
                "ln_scale": np.ones((C,), np.float32), "w_a": np.zeros((C * tf, C), np.float32),
                "w_b": np.zeros((C * tf, C), np.float32), "w_out": np.zeros((C, C * tf), np.float32),
            },
            "tm_out": _tm(), "tm_in": _tm(),
            "ta_start": _ta(with_gb=ta_gb), "ta_end": _ta(with_gb=False),
            "pair_trans": {
                "ln_scale": np.ones((C,), np.float32), "w_a": np.zeros((C * tf, C), np.float32),
                "w_b": np.zeros((C * tf, C), np.float32), "w_out": np.zeros((C, C * tf), np.float32),
            },
        }

    msa_cfg = {
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_TRIATTN_HAS_BIAS,
        "norm_kind": pf_ops.AFM_PF_NORM_LN, "norm_has_offset": False,
        "C_opm": C_o, "H_m": H, "D_m": D, "C_z_mid": C, "H_tri": H, "D_tri": D, "trans_factor": tf,
    }
    with pytest.raises(ValueError, match="MSA PWA learned gate bias g_b"):
        af3.metal_msa_stack_fwd(m, z, [_msa_blk(pwa_gb=True)], msa_cfg)
    with pytest.raises(ValueError, match="TriAttn learned gate bias g_b"):
        af3.metal_msa_stack_fwd(m, z, [_msa_blk(ta_gb=True)], msa_cfg)

    dt_blk = {
        "single_apb": {
            "adaln_s_ln_scale": np.ones((C,), np.float32),
            "adaln_gamma_w": np.zeros((C, C), np.float32), "adaln_beta_w": np.zeros((C, C), np.float32),
            "q_w": np.zeros((H * D, C), np.float32), "k_w": np.zeros((H * D, C), np.float32),
            "v_w": np.zeros((H * D, C), np.float32), "g_w": np.zeros((H * D, C), np.float32),
            "g_b": np.zeros((H * D,), np.float32),
            "o_w": np.zeros((C, H * D), np.float32), "og_w": np.zeros((C, C), np.float32),
        },
        "single_trans": {
            "adaln_s_ln_scale": np.ones((C,), np.float32),
            "adaln_gamma_w": np.zeros((C, C), np.float32), "adaln_beta_w": np.zeros((C, C), np.float32),
            "w_a": np.zeros((C * tf, C), np.float32), "w_b": np.zeros((C * tf, C), np.float32),
            "w_out": np.zeros((C, C * tf), np.float32), "og_w": np.zeros((C, C), np.float32),
        },
    }
    dt_cfg = {
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB | pf_ops.AFM_PF_OP_SINGLE_ADALN,
        "norm_kind": pf_ops.AFM_PF_NORM_LN, "norm_has_offset": False,
        "H_s": H, "D_s": D, "trans_factor": tf,
    }
    with pytest.raises(ValueError, match="learned gate bias g_b"):
        af3.metal_diff_transformer_fwd(np.zeros((1, L, C), np.float32), np.zeros((1, L, C), np.float32), [dt_blk], dt_cfg)

    # Verify metal_af3_dispatch fails open cleanly (returns None) on g_b rejection.
    with (
        mock.patch.object(af3, "is_af3_metal_supported", return_value=True),
        mock.patch.object(af3, "ensure_metaljax_external_ffi_registered", return_value=True),
        mock.patch.object(pf_ops, "_extract_af3_blocks_and_cfg", return_value=([dt_blk], dt_cfg)),
    ):
        assert af3.metal_af3_dispatch(
            "DiffusionTransformer", object(), np.zeros((1, L, C), np.float32), np.zeros((1, L, C), np.float32)
        ) is None


def test_cpu_g2_is_threefry2x32_key_without_jax_dtypes_attr() -> None:
    pytest.importorskip("jax")
    import jax.dtypes as jax_dtypes_mod
    from ariax_formers.metal import _metal_trunk as mt

    fake_jax = SimpleNamespace(
        random=SimpleNamespace(key_impl=lambda _k: "threefry2x32"),
        config=SimpleNamespace(jax_default_prng_impl="threefry2x32"),
    )
    assert not hasattr(fake_jax, "dtypes")
    fake_key = SimpleNamespace(dtype=np.dtype("uint32"))
    with (
        mock.patch.object(mt, "_ensure_jax", return_value=None),
        mock.patch.object(mt, "jax", fake_jax),
        mock.patch.object(jax_dtypes_mod, "issubdtype", return_value=True),
    ):
        assert mt._is_threefry2x32_key(fake_key) is True
    with (
        mock.patch.object(mt, "_ensure_jax", return_value=None),
        mock.patch.object(mt, "jax", fake_jax),
        mock.patch.object(jax_dtypes_mod, "issubdtype", return_value=False),
    ):
        assert mt._is_threefry2x32_key(fake_key) is True


# ---------------------------------------------------------------------------
# Live M5 Max metaljax 0.11.9+fbc9 GPU parity tests (skipped under `-k cpu`)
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


@pytest.mark.gpu
def test_gpu_metaljax_register_and_single_ops_parity() -> None:
    jax, dev, af3 = _require_live_metal_ext_ffi()
    import jax.numpy as jnp

    rng = np.random.default_rng(2026)
    _put = lambda x: jax.device_put(x, dev)

    # 1. triattn_fwd_v1 (starting + ending, bias, mask, gate, lse)
    B, L, H, D = 1, 8, 4, 16
    q = _put(jnp.asarray(rng.normal(0, 0.3, (B, L, L, H, D)).astype(np.float32)))
    k = _put(jnp.asarray(rng.normal(0, 0.3, (B, L, L, H, D)).astype(np.float32)))
    v = _put(jnp.asarray(rng.normal(0, 0.3, (B, L, L, H, D)).astype(np.float32)))
    bias = _put(jnp.asarray(rng.normal(0, 0.2, (B, L, L, H)).astype(np.float32)))
    mask = _put(jnp.ones((B, L, L), dtype=jnp.float32).at[0, :, 3].set(0.0))
    gate = _put(jnp.asarray(rng.normal(0, 0.4, (B, L, L, H, D)).astype(np.float32)))
    for ending in (False, True):
        out_m, lse_m = jax.jit(
            lambda q_, k_, v_, b_, m_, g_: af3.metal_triattn_fwd(
                q_, k_, v_, pair_bias=b_, mask=m_, gate=g_, ending=ending, write_lse=True
            )
        )(q, k, v, bias, mask, gate)
        qf, kf, vf = (jnp.swapaxes(x, 1, 2) if ending else x for x in (q, k, v))
        mf = jnp.swapaxes(mask, 1, 2) if ending else mask
        logits = jnp.einsum("bijhd,bikhd->bihjk", qf, kf) * (1.0 / math.sqrt(D))
        logits = logits + jnp.transpose(bias, (0, 3, 1, 2))[:, None, :, :, :]
        valid_k = mf[:, :, None, None, :] != 0.0
        has_valid = jnp.any(valid_k, axis=-1, keepdims=True)
        logits = jnp.where(valid_k, logits, -1e9)
        probs = jnp.where(has_valid, jax.nn.softmax(logits, axis=-1), 0.0)
        ref = jnp.einsum("bihjk,bikhd->bijhd", probs, vf)
        ref = jnp.where(has_valid, ref, 0.0)
        ref = jnp.swapaxes(ref, 1, 2) if ending else ref
        ref = ref * jax.nn.sigmoid(gate)
        assert float(jnp.max(jnp.abs(out_m - ref))) < 1e-4
        if ending:
            # mask[0, :, 3] = 0 swaps to mf[0, 3, :] = 0, making fixed_rc=3 all-masked.
            assert bool(jnp.all(lse_m[0, :, 3, :] == -jnp.inf))
            unmasked_lse = jnp.concatenate([lse_m[0, :, :3, :], lse_m[0, :, 4:, :]], axis=1)
            assert bool(jnp.all(jnp.isfinite(unmasked_lse)))
        else:
            assert bool(jnp.all(jnp.isfinite(lse_m)))

    # 2. gemm_v1 (bias + residual)
    M, K, N = 16, 32, 24
    x = _put(jnp.asarray(rng.normal(0, 0.3, (M, K)).astype(np.float32)))
    w = _put(jnp.asarray(rng.normal(0, 0.3, (N, K)).astype(np.float32)))
    b = _put(jnp.asarray(rng.normal(0, 0.1, (N,)).astype(np.float32)))
    res = _put(jnp.asarray(rng.normal(0, 0.2, (M, N)).astype(np.float32)))
    g_out = jax.jit(lambda x_, w_, b_, r_: af3.metal_gemm(x_, w_, bias=b_, residual=r_))(x, w, b, res)
    g_ref = x @ w.T + b[None, :] + res
    assert float(jnp.max(jnp.abs(g_out - g_ref))) < 1e-4

    # 3. atom_window_attn_v1 (block-local)
    Nw, Wq, Wk, Ha, Da = 2, 8, 12, 4, 16
    aq = _put(jnp.asarray(rng.normal(0, 0.3, (1, Nw, Wq, Ha, Da)).astype(np.float32)))
    ak = _put(jnp.asarray(rng.normal(0, 0.3, (1, Nw, Wk, Ha, Da)).astype(np.float32)))
    av = _put(jnp.asarray(rng.normal(0, 0.3, (1, Nw, Wk, Ha, Da)).astype(np.float32)))
    ab = _put(jnp.asarray(rng.normal(0, 0.2, (1, Nw, Wq, Wk, Ha)).astype(np.float32)))
    am = _put(jnp.ones((1, Nw, Wk), dtype=jnp.float32).at[0, 0, -1].set(0.0))
    ag = _put(jnp.asarray(rng.normal(0, 0.4, (1, Nw, Wq, Ha, Da)).astype(np.float32)))
    a_out = jax.jit(
        lambda q_, k_, v_, b_, m_, g_: af3.metal_atom_window_attn(q_, k_, v_, pair_bias=b_, mask=m_, gate=g_)
    )(aq, ak, av, ab, am, ag)
    alog = jnp.einsum("bnqhd,bnkhd->bnhqk", aq, ak) * (1.0 / math.sqrt(Da))
    alog = alog + jnp.transpose(ab, (0, 1, 4, 2, 3))
    alog = jnp.where(am[:, :, None, None, :] > 0.0, alog, -1e9)
    a_ref = jnp.einsum("bnhqk,bnkhd->bnqhd", jax.nn.softmax(alog, axis=-1), av) * jax.nn.sigmoid(ag)
    assert float(jnp.max(jnp.abs(a_out - a_ref))) < 1e-4

    # 4. horn_align_v1
    Np = 16
    src = _put(jnp.asarray(rng.normal(0, 2.0, (2, Np, 3)).astype(np.float32)))
    u, _, vt = np.linalg.svd(rng.normal(0, 1.0, (3, 3)))
    R_true = u @ vt
    if np.linalg.det(R_true) < 0:
        u[:, -1] *= -1
        R_true = u @ vt
    t_true = np.array([1.5, -2.0, 0.7], dtype=np.float32)
    dst = _put(jnp.asarray((np.asarray(src) @ R_true.T) + t_true))
    aligned, rot_out, trans_out = jax.jit(
        lambda s_, d_: af3.metal_horn_align(s_, d_, write_rot=True, write_trans=True)
    )(src, dst)
    assert float(jnp.max(jnp.abs(aligned - dst))) < 1e-4
    assert float(jnp.max(np.abs(np.asarray(rot_out[0]) - R_true))) < 1e-4
    assert float(jnp.max(np.abs(np.asarray(trans_out[0]) - t_true))) < 1e-4


@pytest.mark.gpu
def test_gpu_metaljax_af3_stacks_parity() -> None:
    jax, dev, af3 = _require_live_metal_ext_ffi()
    import jax.numpy as jnp
    from ariax_formers.jax import pairformer_ops as pf_ops

    rng = np.random.default_rng(31415)
    _put = lambda x: jax.device_put(x, dev)

    def _rand(shape, scale=0.2):
        return _put(jnp.asarray(rng.normal(0.0, scale, shape).astype(np.float32)))

    # 1. PairformerStack (pair + single, SwiGLU)
    L, C_z, C_s, C_m, H_ta, D_ta, H_s, D_s, tf = 8, 32, 32, 32, 2, 16, 2, 16, 2
    pf_blk = {
        "tm_out": {
            "ln_in_scale": jnp.ones((C_z,), jnp.float32), "ln_out_scale": jnp.ones((C_m,), jnp.float32),
            "left_p_w": _rand((C_m, C_z)), "left_g_w": _rand((C_m, C_z)),
            "right_p_w": _rand((C_m, C_z)), "right_g_w": _rand((C_m, C_z)),
            "out_p_w": _rand((C_z, C_m)), "out_g_w": _rand((C_z, C_z)),
        },
        "tm_in": {
            "ln_in_scale": jnp.ones((C_z,), jnp.float32), "ln_out_scale": jnp.ones((C_m,), jnp.float32),
            "left_p_w": _rand((C_m, C_z)), "left_g_w": _rand((C_m, C_z)),
            "right_p_w": _rand((C_m, C_z)), "right_g_w": _rand((C_m, C_z)),
            "out_p_w": _rand((C_z, C_m)), "out_g_w": _rand((C_z, C_z)),
        },
        "ta_start": {
            "ln_scale": jnp.ones((C_z,), jnp.float32),
            "q_w": _rand((H_ta * D_ta, C_z)), "k_w": _rand((H_ta * D_ta, C_z)),
            "v_w": _rand((H_ta * D_ta, C_z)), "g_w": _rand((H_ta * D_ta, C_z)),
            "b_w": _rand((H_ta, C_z)), "o_w": _rand((C_z, H_ta * D_ta)),
        },
        "ta_end": {
            "ln_scale": jnp.ones((C_z,), jnp.float32),
            "q_w": _rand((H_ta * D_ta, C_z)), "k_w": _rand((H_ta * D_ta, C_z)),
            "v_w": _rand((H_ta * D_ta, C_z)), "g_w": _rand((H_ta * D_ta, C_z)),
            "b_w": _rand((H_ta, C_z)), "o_w": _rand((C_z, H_ta * D_ta)),
        },
        "pair_trans": {
            "ln_scale": jnp.ones((C_z,), jnp.float32),
            "w_a": _rand((C_z * tf, C_z)), "w_b": _rand((C_z * tf, C_z)), "w_out": _rand((C_z, C_z * tf)),
        },
        "single_apb": {
            "ln_s_scale": jnp.ones((C_s,), jnp.float32), "ln_z_scale": jnp.ones((C_z,), jnp.float32),
            "z_proj_w": _rand((H_s, C_z)),
            "q_w": _rand((H_s * D_s, C_s)), "q_b": _rand((H_s * D_s,), 0.05),
            "k_w": _rand((H_s * D_s, C_s)), "v_w": _rand((H_s * D_s, C_s)),
            "g_w": _rand((H_s * D_s, C_s)), "o_w": _rand((C_s, H_s * D_s)),
        },
        "single_trans": {
            "ln_scale": jnp.ones((C_s,), jnp.float32),
            "w_a": _rand((C_s * tf, C_s)), "w_b": _rand((C_s * tf, C_s)), "w_out": _rand((C_s, C_s * tf)),
        },
    }
    pf_cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS,
        "norm_kind": pf_ops.AFM_PF_NORM_LN, "norm_has_offset": False,
        "L": L, "C_z": C_z, "C_z_mid": C_m, "C_s": C_s,
        "H_tri": H_ta, "D_tri": D_ta, "H_s": H_s, "D_s": D_s, "trans_factor": tf, "ln_eps_f32": 1e-5,
    }
    pf_blk = jax.tree_util.tree_map(_put, pf_blk)
    s_in = _rand((L, C_s), 0.3)
    z_in = _rand((L, L, C_z), 0.3)
    s_ref, z_ref = pf_ops.pairformer_fwd_jax(s_in, z_in, pf_ops.pack_pairformer_slab_jax([pf_blk], pf_cfg, use_native=False), use_ffi=False)
    s_met, z_met = jax.jit(lambda s_, z_: af3.metal_pairformer_stack_fwd(z_, [pf_blk], pf_cfg, s_in=s_))(s_in, z_in)
    assert float(jnp.max(jnp.abs(z_met - z_ref))) < 1e-3
    assert float(jnp.max(jnp.abs(s_met - s_ref))) < 1e-3

    # 2. MsaModule (SwiGLU, AF3 order)
    S_msa, C_o, H_m, D_m = 4, 8, 2, 16
    msa_blk = {
        **{k: pf_blk[k] for k in ("tm_out", "tm_in", "ta_start", "ta_end", "pair_trans")},
        "msa_opm": {
            "ln_scale": jnp.ones((C_z,), jnp.float32),
            "left_w": _rand((C_o, C_z)), "right_w": _rand((C_o, C_z)),
            "out_w": _rand((C_z, C_o * C_o), 0.05),
        },
        "msa_pwa": {
            "ln_m_scale": jnp.ones((C_z,), jnp.float32), "ln_z_scale": jnp.ones((C_z,), jnp.float32),
            "z_proj_w": _rand((H_m, C_z)),
            "v_w": _rand((H_m * D_m, C_z)), "g_w": _rand((H_m * D_m, C_z)), "o_w": _rand((C_z, H_m * D_m)),
        },
        "msa_trans": {
            "ln_scale": jnp.ones((C_z,), jnp.float32),
            "w_a": _rand((C_z * tf, C_z)), "w_b": _rand((C_z * tf, C_z)), "w_out": _rand((C_z, C_z * tf)),
        },
    }
    msa_cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_MSA_PAIRFORMER,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN,
        "norm_kind": pf_ops.AFM_PF_NORM_LN, "norm_has_offset": False,
        "L": L, "N_msa": S_msa, "C_m": C_z, "C_z": C_z, "C_z_mid": C_m, "C_opm": C_o,
        "H_m": H_m, "D_m": D_m, "H_tri": H_ta, "D_tri": D_ta, "trans_factor": tf, "ln_eps_f32": 1e-5,
    }
    msa_blk = jax.tree_util.tree_map(_put, msa_blk)
    m_in = _rand((S_msa, L, C_z), 0.3)
    m_ref, zm_ref = pf_ops.msa_module_fwd_jax(m_in, z_in, pf_ops.pack_pairformer_slab_jax([msa_blk], msa_cfg, use_native=False), use_ffi=False)
    m_met, zm_met = jax.jit(lambda m_, z_: af3.metal_msa_stack_fwd(m_, z_, [msa_blk], msa_cfg))(m_in, z_in)
    assert float(jnp.max(jnp.abs(m_met - m_ref))) < 1e-3
    assert float(jnp.max(jnp.abs(zm_met - zm_ref))) < 1e-3

    # 3. DiffusionTransformer (with z_in + seq_mask)
    B_d = 2
    dt_blk = {
        "single_apb": {
            "adaln_s_ln_scale": jnp.ones((C_s,), jnp.float32),
            "adaln_gamma_w": _rand((C_s, C_s)), "adaln_gamma_b": _rand((C_s,), 0.05),
            "adaln_beta_w": _rand((C_s, C_s)),
            "ln_z_scale": jnp.ones((C_z,), jnp.float32), "z_proj_w": _rand((H_s, C_z)),
            "q_w": _rand((H_s * D_s, C_s)), "q_b": _rand((H_s * D_s,), 0.05),
            "k_w": _rand((H_s * D_s, C_s)), "v_w": _rand((H_s * D_s, C_s)),
            "g_w": _rand((H_s * D_s, C_s)), "o_w": _rand((C_s, H_s * D_s)),
            "og_w": _rand((C_s, C_s)), "og_b": _rand((C_s,), 0.05),
        },
        "single_trans": {
            "adaln_s_ln_scale": jnp.ones((C_s,), jnp.float32),
            "adaln_gamma_w": _rand((C_s, C_s)), "adaln_gamma_b": _rand((C_s,), 0.05),
            "adaln_beta_w": _rand((C_s, C_s)),
            "w_a": _rand((C_s * tf, C_s)), "w_b": _rand((C_s * tf, C_s)), "w_out": _rand((C_s, C_s * tf)),
            "og_w": _rand((C_s, C_s)), "og_b": _rand((C_s,), 0.05),
        },
    }
    dt_cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB | pf_ops.AFM_PF_OP_SINGLE_ADALN | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS,
        "norm_kind": pf_ops.AFM_PF_NORM_LN, "norm_has_offset": False,
        "B_samples": B_d, "L": L, "C_s": C_s, "C_z": C_z, "H_s": H_s, "D_s": D_s,
        "trans_factor": tf, "ln_eps_f32": 1e-5,
    }
    dt_blk = jax.tree_util.tree_map(_put, dt_blk)
    a_in = _rand((B_d, L, C_s), 0.3)
    s_cond = _rand((B_d, L, C_s), 0.3)
    a_ref = pf_ops.diff_transformer_fwd_jax(
        a_in, s_cond, pf_ops.pack_pairformer_slab_jax([dt_blk], dt_cfg, use_native=False), z_in=z_in, use_ffi=False
    )
    a_met = jax.jit(lambda a_, sc_, z_: af3.metal_diff_transformer_fwd(a_, sc_, [dt_blk], dt_cfg, z_in=z_))(a_in, s_cond, z_in)
    assert float(jnp.max(jnp.abs(a_met - a_ref))) < 1e-3


@pytest.mark.gpu
def test_gpu_metaljax_end_bias_no_transpose_parity() -> None:
    jax, dev, af3 = _require_live_metal_ext_ffi()
    import jax.numpy as jnp
    from ariax_formers.jax import pairformer_ops as pf_ops

    rng = np.random.default_rng(77)

    def _put(x):
        return jax.device_put(jnp.asarray(x), dev)

    def _rand(shape, scale=0.25):
        return _put(rng.normal(size=shape).astype(np.float32) * scale)

    L, S_msa, C_z, C_s, C_m, C_o, H_ta, D_ta, H_s, D_s, H_m, D_m, tf = 5, 3, 8, 8, 8, 4, 2, 4, 2, 4, 2, 4, 2
    # Deliberately asymmetric pair input so ending bias transpose flips outputs.
    asym = _put(np.linspace(-1.0, 1.0, L, dtype=np.float32).reshape(L, 1, 1) * 0.6)
    z_in = _rand((L, L, C_z), 0.3) + asym
    s_in = _rand((L, C_s), 0.3)
    m_in = _rand((S_msa, L, C_z), 0.3)

    def _tm():
        return {
            "ln_in_scale": _put(np.ones((C_z,), np.float32)), "ln_out_scale": _put(np.ones((C_m,), np.float32)),
            "left_p_w": _rand((C_m, C_z)), "left_g_w": _rand((C_m, C_z)),
            "right_p_w": _rand((C_m, C_z)), "right_g_w": _rand((C_m, C_z)),
            "out_p_w": _rand((C_z, C_m)), "out_g_w": _rand((C_z, C_z)),
        }

    def _ta():
        return {
            "ln_scale": _put(np.ones((C_z,), np.float32)),
            "q_w": _rand((H_ta * D_ta, C_z)), "k_w": _rand((H_ta * D_ta, C_z)),
            "v_w": _rand((H_ta * D_ta, C_z)), "g_w": _rand((H_ta * D_ta, C_z)),
            "b_w": _rand((H_ta, C_z), 0.6), "o_w": _rand((C_z, H_ta * D_ta)),
        }

    def _sw(c: int):
        return {
            "ln_scale": _put(np.ones((c,), np.float32)),
            "w_a": _rand((c * tf, c)), "w_b": _rand((c * tf, c)), "w_out": _rand((c, c * tf)),
        }

    def _rl(c: int):
        return {
            "ln_scale": _put(np.ones((c,), np.float32)),
            "w_1": _rand((c * tf, c)), "b_1": _rand((c * tf,), 0.05),
            "w_2": _rand((c, c * tf)), "b_2": _rand((c,), 0.05),
        }

    pf_blk = {
        "tm_out": _tm(), "tm_in": _tm(), "ta_start": _ta(), "ta_end": _ta(),
        "pair_trans": _sw(C_z),
        "single_apb": {
            "ln_s_scale": _put(np.ones((C_s,), np.float32)), "ln_z_scale": _put(np.ones((C_z,), np.float32)),
            "z_proj_w": _rand((H_s, C_z)),
            "q_w": _rand((H_s * D_s, C_s)), "q_b": _rand((H_s * D_s,), 0.05),
            "k_w": _rand((H_s * D_s, C_s)), "v_w": _rand((H_s * D_s, C_s)),
            "g_w": _rand((H_s * D_s, C_s)), "o_w": _rand((C_s, H_s * D_s)),
        },
        "single_trans": _sw(C_s),
    }

    z_outs = {}
    for end_no_t in (False, True):
        pf_flags = (
            pf_ops.AFM_PF_OP_TRANS_SWIGLU
            | pf_ops.AFM_PF_OP_SINGLE_APB
            | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS
            | pf_ops.AFM_PF_OP_TRIMUL_IN_SWAP_AB
            | (pf_ops.AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE if end_no_t else 0)
        )
        pf_cfg = {
            "model_kind": pf_ops.AFM_PF_MODEL_AF3, "op_flags": pf_flags,
            "norm_kind": pf_ops.AFM_PF_NORM_LN, "norm_has_offset": False,
            "L": L, "C_z": C_z, "C_z_mid": C_m, "C_s": C_s,
            "H_tri": H_ta, "D_tri": D_ta, "H_s": H_s, "D_s": D_s,
            "pair_trans_hidden": 0, "single_trans_hidden": 0, "eps_norm": 1e-5,
        }
        s_ref, z_ref = pf_ops.pairformer_fwd_jax(
            s_in, z_in, pf_ops.pack_pairformer_slab_jax([pf_blk], pf_cfg, use_native=False), use_ffi=False
        )
        s_met, z_met = jax.jit(
            lambda s_, z_: af3.metal_pairformer_stack_fwd(z_, [pf_blk], pf_cfg, s_in=s_),
        )(s_in, z_in)
        assert float(jnp.max(jnp.abs(z_met - z_ref))) < 1e-3
        assert float(jnp.max(jnp.abs(s_met - s_ref))) < 1e-3
        z_outs[end_no_t] = z_met
    assert float(jnp.max(jnp.abs(z_outs[False] - z_outs[True]))) > 1e-3

    # MSA stack: test both SwiGLU/ReLU (bit 7) x both orientations (bit 8) with incoming swap.
    for is_relu in (False, True):
        msa_blk = {
            **{k: pf_blk[k] for k in ("tm_out", "tm_in", "ta_start", "ta_end")},
            "pair_trans": _rl(C_z) if is_relu else _sw(C_z),
            "msa_opm": {
                "ln_scale": _put(np.ones((C_z,), np.float32)),
                "left_w": _rand((C_o, C_z)), "right_w": _rand((C_o, C_z)),
                "out_w": _rand((C_z, C_o * C_o), 0.05),
            },
            "msa_pwa": {
                "ln_m_scale": _put(np.ones((C_z,), np.float32)), "ln_z_scale": _put(np.ones((C_z,), np.float32)),
                "z_proj_w": _rand((H_m, C_z)),
                "v_w": _rand((H_m * D_m, C_z)), "g_w": _rand((H_m * D_m, C_z)), "o_w": _rand((C_z, H_m * D_m)),
            },
            "msa_trans": _rl(C_z) if is_relu else _sw(C_z),
        }
        zm_outs = {}
        for end_no_t in (False, True):
            m_flags = pf_ops.AFM_PF_OP_TRIMUL_IN_SWAP_AB | pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN
            if not is_relu:
                m_flags |= pf_ops.AFM_PF_OP_TRANS_SWIGLU
            if end_no_t:
                m_flags |= pf_ops.AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE
            msa_cfg = {
                "model_kind": pf_ops.AFM_PF_MODEL_MSA_PAIRFORMER, "op_flags": m_flags,
                "norm_kind": pf_ops.AFM_PF_NORM_LN, "norm_has_offset": False,
                "L": L, "N_msa": S_msa, "C_m": C_z, "C_z": C_z, "C_z_mid": C_m, "C_opm": C_o,
                "H_msa": H_m, "D_msa": D_m, "H_tri": H_ta, "D_tri": D_ta,
                "msa_trans_hidden": 0, "pair_trans_hidden": 0, "eps_norm": 1e-5,
            }
            m_ref, zm_ref = pf_ops.msa_module_fwd_jax(
                m_in, z_in, pf_ops.pack_pairformer_slab_jax([msa_blk], msa_cfg, use_native=False), use_ffi=False
            )
            m_met, zm_met = jax.jit(
                lambda m_, z_: af3.metal_msa_stack_fwd(m_, z_, [msa_blk], msa_cfg),
            )(m_in, z_in)
            assert float(jnp.max(jnp.abs(m_met - m_ref))) < 1e-3
            assert float(jnp.max(jnp.abs(zm_met - zm_ref))) < 1e-3
            zm_outs[end_no_t] = zm_met
        assert float(jnp.max(jnp.abs(zm_outs[False] - zm_outs[True]))) > 1e-3
