# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Track D (v1.0.0) tests for Apple Silicon JAX Metal & PyTorch MPS backends.

Covers:
  1. Missing ``metaljax_fbc_kernels_abi`` detection pre-JAX (no pre-/post-JAX
     availability flip), truthful ``install_hint``, and ``missing_extras``
     without the ``ariax-formers[metal]`` upgrade loop.
  2. Pure-Python Mach-O ``LC_SYMTAB`` export inspection (no ``dlopen`` / JAX).
  3. ``metal_layernorm_forward`` compatibility with stock ``dm-haiku``
     ``hk.LayerNorm`` and missing ``param_axis`` while preserving AF2
     ``_temp_create_scale`` / ``_temp_create_offset`` precedence.
  4. ``is_mps_native_available()`` opt-in default (``require_experimental_flag=True``)
     with zero eager ``torch`` import when disabled/unset.
  5. ``mps_build.py`` digest-verified cache discovery (no broad glob fallback)
     and intermediate ``afm_metal_kernels.air`` cleanup after ``xcrun metallib``.
  6. ``dispatch_converted_module`` opt-in ``auto_build`` + coarse stack routing
     for ``pairformer``, ``pair_only``, and ``esmfold2`` (live MPS parity vs
     ``ariax_formers.torch.ops._run_pairformer_ref``) + ``flash_ipa_fwd(..., eps=...)``.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import types
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from ariax_formers.metal import _mps_dispatch as mps_dispatch
from ariax_formers.metal import backend as metal_backend
from ariax_formers.metal import mps_build


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _has_live_mps() -> bool:
    if not mps_build.is_macos_arm64() or not _has_module("torch"):
        return False
    try:
        import torch

        return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        return False


def _compile_tiny_dylib(out_path: Path, c_source: str) -> Path:
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("clang not available to compile fixture Mach-O dylib")
    src = out_path.with_suffix(".c")
    src.write_text(c_source, encoding="utf-8")
    proc = subprocess.run(
        [clang, "-dynamiclib", "-o", str(out_path), str(src)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"clang failed:\n{proc.stderr}"
    return out_path


# ---------------------------------------------------------------------------
# 1. Missing FBC ABI hint, missing_extras, and pre-JAX Mach-O detection
# ---------------------------------------------------------------------------


def test_macho_exported_symbols_positive_negative_and_non_macho(tmp_path: Path) -> None:
    non_macho = tmp_path / "fake.dylib"
    non_macho.write_bytes(b"metaljax_fbc_kernels_abi\x00not_a_macho")
    assert metal_backend._macho_exported_symbols(str(non_macho), (b"metaljax_fbc_kernels_abi",)) == set()

    if sys.platform != "darwin":
        pytest.skip("Mach-O dylib fixture test requires macOS")

    no_abi = _compile_tiny_dylib(
        tmp_path / "libnoabi.dylib",
        "int some_other_symbol(void) { return 7; }\n",
    )
    assert (
        metal_backend._macho_exported_symbols(
            str(no_abi), (b"metaljax_fbc_kernels_abi", b"metaljax_fbc_kernels_abi_v2")
        )
        == set()
    )

    with_abi = _compile_tiny_dylib(
        tmp_path / "libwithabi.dylib",
        "unsigned int metaljax_fbc_kernels_abi(void) { return 1u; }\n",
    )
    assert metal_backend._macho_exported_symbols(
        str(with_abi), (b"metaljax_fbc_kernels_abi", b"metaljax_fbc_kernels_abi_v2")
    ) == {b"metaljax_fbc_kernels_abi"}


def test_missing_fbc_abi_pre_jax_eliminates_flip_and_install_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if sys.platform != "darwin":
        pytest.skip("Mach-O dylib fixture test requires macOS")
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    monkeypatch.delenv("AFM_PRECISION", raising=False)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delenv("JAX_PLATFORM_NAME", raising=False)
    monkeypatch.delenv("JAX_XLA_BACKEND", raising=False)

    pypi_like_dylib = _compile_tiny_dylib(
        tmp_path / "libmetal_pjrt_native.dylib",
        "int public_metaljax_only(void) { return 0; }\n",
    )
    backend = metal_backend.get_metal_af2_backend()
    with (
        mock.patch("ariax_formers.metal._apple._native_apple", return_value=True),
        mock.patch("ariax_formers.metal._apple._plugin_installed", return_value=True),
        mock.patch("ariax_formers.metal._apple._jax_choice", return_value=""),
        mock.patch(
            "ariax_formers.metal._metal_memory_policy.metal_plugin_identity",
            return_value={"loaded": False, "dylib_path": str(pypi_like_dylib), "caps": None},
        ),
    ):
        assert backend.is_available(probe_device=False) is False
        sup_ok, sup_reason = backend.is_device_supported(probe_device=False)
        assert sup_ok is False
        assert sup_reason == "missing_metaljax_fbc_kernels_abi"
        hw = backend.describe_hardware(probe_device=False)
        assert hw["available"] is False
        assert hw["eligible"] is False
        assert hw["reason"] == "missing_metaljax_fbc_kernels_abi"
        assert hw["has_fbc_kernels_abi"] is False
        assert hw["missing_extras"] == ["metaljax"]
        assert "ariax-formers[metal]" not in hw["missing_extras"]
        hint = hw["install_hint"]
        assert isinstance(hint, str) and hint
        assert "pip install -U 'ariax-formers[metal]'" not in hint
        assert "public PyPI" in hint
        assert "metaljax_fbc_kernels_abi" in hint
        assert "Generic JAX still runs on Metal" in hint
        assert "AFM_MPS=0" in hint

    # Loaded plugin missing ABI also omits ariax-formers[metal] from missing_extras.
    with (
        mock.patch("ariax_formers.metal._apple._native_apple", return_value=True),
        mock.patch("ariax_formers.metal._apple._plugin_installed", return_value=True),
        mock.patch(
            "ariax_formers.metal._metal_memory_policy.metal_plugin_identity",
            return_value={"loaded": True, "dylib_path": str(pypi_like_dylib), "caps": "0x0"},
        ),
        mock.patch("ctypes.CDLL", return_value=object()),
    ):
        hw_loaded = backend.describe_hardware(probe_device=False)
        assert hw_loaded["reason"] == "missing_metaljax_fbc_kernels_abi"
        assert hw_loaded["missing_extras"] == ["metaljax"]
        assert "ariax-formers[metal]" not in hw_loaded["missing_extras"]
        assert hw_loaded["install_hint"] and "AFM_MPS=0" in hw_loaded["install_hint"]


def test_real_metaljax_on_disk_abi_check_without_jax_import() -> None:
    if sys.platform != "darwin" or not _has_module("metaljax"):
        pytest.skip("metaljax not installed on macOS")
    code = r"""
import importlib.abc, sys
class _BlockJax(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in ("jax", "jaxlib", "ml_dtypes"):
            raise AssertionError(f"Eager JAX import: {fullname}")
        return None
sys.meta_path.insert(0, _BlockJax())
from ariax_formers.metal import get_metal_af2_backend
from ariax_formers.metal import _metal_memory_policy as mp
ident = mp.metal_plugin_identity()
assert ident["loaded"] is False
assert ident["dylib_path"] is not None
b = get_metal_af2_backend()
hw = b.describe_hardware(probe_device=False)
assert "jax" not in sys.modules
print("HAS_ABI=" + str(hw["has_fbc_kernels_abi"]))
print("AVAIL=" + str(hw["available"]))
print("REASON=" + str(hw["reason"]))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PY_ROOT)
    for k in ("AFM_DISABLE", "AFM_BACKEND", "JAX_PLATFORMS", "JAX_PLATFORM_NAME", "JAX_XLA_BACKEND"):
        env.pop(k, None)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    kv = dict(line.split("=", 1) for line in proc.stdout.strip().splitlines() if "=" in line)
    assert (kv["AVAIL"] == "True") == (kv["HAS_ABI"] == "True")
    if kv["HAS_ABI"] == "False":
        assert kv["REASON"] == "missing_metaljax_fbc_kernels_abi"
    else:
        assert kv["REASON"] == "ok"


# ---------------------------------------------------------------------------
# 2. metal_layernorm_forward on stock dm-haiku hk.LayerNorm & AF2 subclasses
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (_has_module("jax") and _has_module("haiku")), reason="jax/haiku not installed")
def test_metal_layernorm_forward_stock_haiku_and_af2_subclass(monkeypatch: pytest.MonkeyPatch) -> None:
    import haiku as hk
    import jax
    import jax.numpy as jnp

    from ariax_formers.metal import _accel_metal as am
    from ariax_formers.metal import _metal_dispatch_policy as policy

    class _Af2Sub(hk.LayerNorm):
        def __init__(self, axis=-1, create_scale=True, create_offset=True, eps=1e-5):
            super().__init__(axis=axis, create_scale=False, create_offset=False, eps=eps)
            self._temp_create_scale = create_scale
            self._temp_create_offset = create_offset

    # Direct helper precedence checks (hk.Module instances require an hk.transform frame).
    def _check_flags():
        stock_on = hk.LayerNorm(axis=-1, create_scale=True, create_offset=True)
        stock_off = hk.LayerNorm(axis=-1, create_scale=False, create_offset=False)
        assert am._haiku_ln_flag(stock_on, "_temp_create_scale", "create_scale") is True
        assert am._haiku_ln_flag(stock_on, "_temp_create_offset", "create_offset") is True
        assert am._haiku_ln_flag(stock_off, "_temp_create_scale", "create_scale") is False
        assert am._haiku_ln_flag(stock_off, "_temp_create_offset", "create_offset") is False
        af2_on = _Af2Sub(axis=-1, create_scale=True, create_offset=True)
        assert am._haiku_ln_flag(af2_on, "_temp_create_scale", "create_scale") is True
        assert am._haiku_ln_flag(af2_on, "_temp_create_offset", "create_offset") is True
        return jnp.zeros((), dtype=jnp.float32)

    hk.transform(_check_flags).init(jax.random.PRNGKey(1))

    # _temp_* must take precedence even when standard attr is True.
    fake_override = types.SimpleNamespace(
        _temp_create_scale=False, create_scale=True, _temp_create_offset=False, create_offset=True
    )
    assert am._haiku_ln_flag(fake_override, "_temp_create_scale", "create_scale") is False
    assert am._haiku_ln_flag(fake_override, "_temp_create_offset", "create_offset") is False

    calls: list[tuple[tuple[int, ...], str]] = []

    def _fake_ln(x, scale, offset, eps):
        calls.append((tuple(int(d) for d in x.shape), str(x.dtype)))
        return x

    def _run_stock(x):
        ln = hk.LayerNorm(axis=-1, create_scale=True, create_offset=True, eps=1e-5)
        out = am.metal_layernorm_forward(ln, x)
        assert out is not None
        return out

    def _run_no_param_axis(x):
        ln = types.SimpleNamespace(
            axis=(-1,),
            create_scale=True,
            create_offset=True,
            eps=1e-5,
            scale_init=jnp.ones,
            offset_init=jnp.zeros,
        )
        out = am.metal_layernorm_forward(ln, x)
        assert out is not None
        return out

    def _run_stock_disabled(x):
        ln = hk.LayerNorm(axis=-1, create_scale=False, create_offset=True, eps=1e-5)
        return am.metal_layernorm_forward(ln, x)

    def _run_af2_sub(x):
        ln = _Af2Sub(axis=-1, create_scale=True, create_offset=True, eps=1e-5)
        out = am.metal_layernorm_forward(ln, x)
        assert out is not None
        return out

    x = jnp.ones((4, 8), dtype=jnp.float32)
    key = jax.random.PRNGKey(0)
    monkeypatch.setattr(am, "_metal_haiku_layernorm", _fake_ln, raising=False)
    monkeypatch.setattr(am, "_ensure_lazy_ops", lambda: None)
    monkeypatch.setattr(am, "is_metal_backend", lambda: True)
    monkeypatch.setattr(am, "metal_plugin_capabilities", lambda: 0x3FF)
    monkeypatch.setattr(
        am, "select_layernorm_policy", lambda caps=None: policy.LayerNormDecision(enabled=True, reason="ok")
    )
    monkeypatch.setattr(am, "native_batched_ffi_available", lambda _name: False)
    hk.transform(_run_stock).init(key, x)
    hk.transform(_run_no_param_axis).init(key, x)
    hk.transform(_run_af2_sub).init(key, x)
    assert hk.transform(_run_stock_disabled).init(key, x) is not None
    res_off = hk.transform(_run_stock_disabled).apply({}, None, x)
    assert res_off is None

    assert len(calls) == 3


# ---------------------------------------------------------------------------
# 3. PyTorch MPS zero-eager opt-in default, eps alias, auto_build, mps_build
# ---------------------------------------------------------------------------


def test_is_mps_native_available_default_zero_eager_torch(tmp_path: Path) -> None:
    sig = inspect.signature(mps_dispatch.is_mps_native_available)
    assert sig.parameters["require_experimental_flag"].default is True

    code = r"""
import importlib.abc, os, sys

class _BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in ("torch", "jax", "numpy", "metaljax"):
            raise AssertionError(f"Forbidden eager import: {fullname}")
        return None

sys.meta_path.insert(0, _BlockTorch())
from ariax_formers.metal import _mps_dispatch as md
os.environ.pop("AFM_MPS", None)
os.environ.pop("AFM_MPS_EXPERIMENTAL", None)
# Default-ON with empty cache dir & auto_build=False still pays zero eager torch import.
assert md.mps_enabled() is True
assert md.is_mps_native_available(auto_build=False) is False
# Explicit opt-outs via AFM_MPS=0 and legacy AFM_MPS_EXPERIMENTAL=0 pay zero eager torch import.
os.environ["AFM_MPS"] = "0"
assert md.is_mps_native_available(auto_build=True) is False
os.environ.pop("AFM_MPS", None)
os.environ["AFM_MPS_EXPERIMENTAL"] = "0"
assert md.is_mps_native_available(auto_build=True) is False
assert "torch" not in sys.modules
print("ZERO_TORCH_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PY_ROOT)
    env["AFM_CACHE_DIR"] = str(tmp_path / "empty_cache")
    env.pop("AFM_MPS", None)
    env.pop("AFM_MPS_EXPERIMENTAL", None)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert proc.stdout.strip() == "ZERO_TORCH_OK"


def test_mps_build_digest_verified_discovery_and_air_unlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AFM_CACHE_DIR", str(tmp_path))
    fake_core_dir = tmp_path / "src" / "metal_core"
    fake_core_dir.mkdir(parents=True, exist_ok=True)
    fake_srcs = {}
    for name in ("abi_header", "kernels_metal", "core_mm", "caps_mm", "bridge_mm"):
        p = fake_core_dir / f"{name}.txt"
        p.write_text(f"source:{name}", encoding="utf-8")
        fake_srcs[name] = p
    for rel_src in mps_build._CORE_SOURCES:
        if rel_src.startswith(f"{mps_build._ENGINE_SUBDIR_NAME}/"):
            p = fake_core_dir / rel_src
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"source:{rel_src}", encoding="utf-8")
            fake_srcs[rel_src] = p

    monkeypatch.setattr(mps_build, "metal_source_files", lambda: fake_srcs)
    core_flags = mps_build._core_compile_flags(werror=True)
    fake_tc = {
        "is_macos_arm64": True,
        "clangxx": "/usr/bin/clang++",
        "clangxx_version": "Apple clang version 17.0.0",
        "sdk_version": "26.0",
        "mac_version": "26.0",
        "metal": "/usr/bin/metal",
        "metallib": "/usr/bin/metallib",
        "aot_metallib_supported": True,
        "runtime_source_supported": True,
    }
    monkeypatch.setattr(mps_build, "probe_metal_toolchain", lambda: fake_tc)

    torch_ver = "2.16.0"
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    os_rel = platform.release()
    expected_digest = mps_build._compute_build_digest(
        fake_srcs,
        torch_ver,
        "metallib",
        compiler_path=fake_tc["clangxx"],
        compiler_version=fake_tc["clangxx_version"],
        mac_version=fake_tc["mac_version"],
        sdk_version=fake_tc["sdk_version"],
        compile_flags=core_flags,
        werror=True,
    )

    # 1. Arbitrary unrelated cache directory (old broad-glob trap) must be rejected.
    stale_dir = tmp_path / "metal_mps" / f"m{mps_build.AFM_METAL_ABI_VERSION}_deadbeef"
    stale_dir.mkdir(parents=True)
    (stale_dir / mps_build._TORCH_EXT_NAME).write_bytes(b"stale")
    (stale_dir / mps_build._CORE_DYLIB_NAME).write_bytes(b"stale")
    (stale_dir / mps_build._MANIFEST_NAME).write_text(
        json.dumps(
            {
                "abi_version": mps_build.AFM_METAL_ABI_VERSION,
                "digest": "deadbeef",
                "shader_mode": "metallib",
                "torch_version": torch_ver,
                "python_version": py_ver,
                "os_release": os_rel,
                "mac_version": fake_tc["mac_version"],
                "sdk_version": fake_tc["sdk_version"],
                "compiler_path": fake_tc["clangxx"],
                "compiler_version": fake_tc["clangxx_version"],
                "compile_flags": list(core_flags),
                "machine": platform.machine(),
                "sys_platform": sys.platform,
            }
        ),
        encoding="utf-8",
    )
    assert mps_build._find_cached_metal_mps_ext(torch_ver) is None

    # 2. Matching dir with mismatched python_version or os_release or digest must be rejected.
    good_dir = tmp_path / "metal_mps" / f"m{mps_build.AFM_METAL_ABI_VERSION}_{expected_digest}"
    good_dir.mkdir(parents=True)
    good_ext = good_dir / mps_build._TORCH_EXT_NAME
    good_ext.write_bytes(b"good")
    (good_dir / mps_build._CORE_DYLIB_NAME).write_bytes(b"good")
    base_manifest = {
        "abi_version": mps_build.AFM_METAL_ABI_VERSION,
        "digest": expected_digest,
        "shader_mode": "metallib",
        "torch_version": torch_ver,
        "python_version": py_ver,
        "os_release": os_rel,
        "mac_version": fake_tc["mac_version"],
        "sdk_version": fake_tc["sdk_version"],
        "compiler_path": fake_tc["clangxx"],
        "compiler_version": fake_tc["clangxx_version"],
        "compile_flags": list(core_flags),
        "machine": platform.machine(),
        "sys_platform": sys.platform,
    }
    for bad_key, bad_val in (
        ("digest", "0000000000000000"),
        ("python_version", "3.9"),
        ("os_release", "99.0.0"),
        ("shader_mode", "source"),
        ("compiler_version", "other"),
        ("sdk_version", "0.0"),
    ):
        bad_m = dict(base_manifest, **{bad_key: bad_val})
        (good_dir / mps_build._MANIFEST_NAME).write_text(json.dumps(bad_m), encoding="utf-8")
        assert mps_build._find_cached_metal_mps_ext(torch_ver) is None

    # 3. Full digest + ABI match succeeds.
    (good_dir / mps_build._MANIFEST_NAME).write_text(json.dumps(base_manifest), encoding="utf-8")
    assert mps_build._find_cached_metal_mps_ext(torch_ver) == good_ext

    # 4. Missing sources (FileNotFoundError) must NOT fall back to broad glob.
    monkeypatch.setattr(mps_build, "metal_source_files", lambda: (_ for _ in ()).throw(FileNotFoundError("no src")))
    assert mps_build._find_cached_metal_mps_ext(torch_ver) is None

    # 5. build_metal_mps_backend unlinks intermediate afm_metal_kernels.air after metallib link.
    monkeypatch.setattr(mps_build, "metal_source_files", lambda: fake_srcs)
    monkeypatch.setattr(mps_build, "is_macos_arm64", lambda: True)

    def _fake_run(cmd: list[str], desc: str) -> None:
        if "-o" in cmd:
            out_file = Path(cmd[cmd.index("-o") + 1])
            out_file.write_bytes(b"built:" + desc.encode("utf-8"))

    monkeypatch.setattr(mps_build, "_run_checked", _fake_run)
    res = mps_build.build_metal_mps_backend(force_rebuild=True, build_torch_ext=False)
    assert res.metallib is not None and res.metallib.is_file()
    assert not (res.build_dir / "afm_metal_kernels.air").exists()
    manifest = json.loads((res.build_dir / mps_build._MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["python_version"] == py_ver
    assert manifest["os_release"] == os_rel
    assert manifest["digest"] == res.digest


def test_dispatch_converted_module_auto_build_opt_in_and_flash_ipa_eps_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_auto_build: list[bool] = []

    def _fake_get_ext(*, require: bool = False, auto_build: bool = True):
        del require
        seen_auto_build.append(auto_build)
        return None

    monkeypatch.setattr(mps_dispatch, "_get_ext", _fake_get_ext)
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_MPS", raising=False)
    monkeypatch.delenv("AFM_MPS_EXPERIMENTAL", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    # Default-ON auto mode allows on-demand auto_build on MPS tensors.
    assert mps_dispatch.dispatch_converted_module(None, "pair_only", object(), {}) is None

    monkeypatch.setenv("AFM_MPS", "0")
    assert mps_dispatch.dispatch_converted_module(None, "pair_only", object(), {}) is None

    monkeypatch.delenv("AFM_MPS")
    monkeypatch.setenv("AFM_MPS_EXPERIMENTAL", "0")
    assert mps_dispatch.dispatch_converted_module(None, "pair_only", object(), {}) is None

    monkeypatch.delenv("AFM_MPS_EXPERIMENTAL")
    monkeypatch.setenv("AFM_BACKEND", "cpu")
    assert mps_dispatch.dispatch_converted_module(None, "pair_only", object(), {}) is None

    monkeypatch.delenv("AFM_BACKEND")
    monkeypatch.setenv("AFM_MPS_EXPERIMENTAL", "1")
    assert mps_dispatch.dispatch_converted_module(None, "pair_only", object(), {}) is None

    monkeypatch.delenv("AFM_MPS_EXPERIMENTAL")
    monkeypatch.setenv("AFM_BACKEND", "metal")
    assert mps_dispatch.dispatch_converted_module(None, "pair_only", object(), {}) is None

    monkeypatch.setenv("AFM_MPS", "0")
    assert mps_dispatch.dispatch_converted_module(None, "pair_only", object(), {}) is None

    assert seen_auto_build == [True, False, False, False, True, True, False]

    # flash_ipa_fwd eps alias forwards cleanly to ext.flash_ipa_fwd norm_eps arg.
    captured_eps: list[float] = []

    class _FakeExt:
        def flash_ipa_fwd(self, *args):
            captured_eps.append(args[-1])
            return (None, None, None, None, None)

    monkeypatch.setattr(mps_dispatch, "_get_ext", lambda **kw: _FakeExt())
    mps_dispatch.flash_ipa_fwd(None, None, None, None, None, None, None, norm_eps=1e-7)
    mps_dispatch.flash_ipa_fwd(None, None, None, None, None, None, None, eps=1e-6)
    mps_dispatch.flash_ipa_fwd(None, None, None, None, None, None, None, norm_eps=1e-7, eps=2e-6)
    assert captured_eps == [1e-7, 1e-6, 2e-6]


# ---------------------------------------------------------------------------
# 4. Live Apple Silicon MPS coarse stack dispatch parity vs _run_pairformer_ref
# ---------------------------------------------------------------------------


def _make_synthetic_stack_weights(
    *,
    n_blocks: int,
    c_z: int,
    c_mid: int,
    h_tri: int,
    d_tri: int,
    z_hid: int,
    skip_ta: bool = False,
    has_single: bool = False,
    c_s: int = 0,
    h_s: int = 0,
    d_s: int = 0,
    s_hid: int = 0,
    has_offset: bool = True,
    device: str = "mps",
):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(1234)

    def _w(out_d: int, in_d: int, scale: float = 0.08):
        return (torch.randn(out_d, in_d, generator=gen, dtype=torch.float32) * scale).to(device)

    def _b(d: int, scale: float = 0.02):
        return (torch.randn(d, generator=gen, dtype=torch.float32) * scale).to(device)

    def _ln(dst: dict, prefix: str, d: int):
        dst[f"{prefix}.w"] = (torch.ones(d, dtype=torch.float32) + torch.randn(d, generator=gen) * 0.05).to(device)
        if has_offset:
            dst[f"{prefix}.b"] = (torch.randn(d, generator=gen, dtype=torch.float32) * 0.05).to(device)

    weights: dict[str, torch.Tensor] = {}
    for i in range(n_blocks):
        p = f"b{i}"
        for tm in ("tm_out", "tm_in"):
            tp = f"{p}.{tm}"
            _ln(weights, f"{tp}.ln_in", c_z)
            _ln(weights, f"{tp}.ln_out", c_mid)
            for name in ("pa", "ga", "pb", "gb"):
                weights[f"{tp}.{name}.w"] = _w(c_mid, c_z)
                weights[f"{tp}.{name}.b"] = _b(c_mid)
            weights[f"{tp}.o.w"] = _w(c_z, c_mid)
            weights[f"{tp}.o.b"] = _b(c_z)
            weights[f"{tp}.go.w"] = _w(c_z, c_z)
            weights[f"{tp}.go.b"] = _b(c_z)
        if not skip_ta:
            for ta in ("ta_start", "ta_end"):
                tap = f"{p}.{ta}"
                _ln(weights, f"{tap}.ln", c_z)
                for name in ("q", "k", "v", "g"):
                    weights[f"{tap}.{name}.w"] = _w(h_tri * d_tri, c_z)
                    weights[f"{tap}.{name}.b"] = _b(h_tri * d_tri)
                weights[f"{tap}.b.w"] = _w(h_tri, c_z)
                weights[f"{tap}.b.b"] = _b(h_tri)
                weights[f"{tap}.o.w"] = _w(c_z, h_tri * d_tri)
                weights[f"{tap}.o.b"] = _b(c_z)
        tzp = f"{p}.tz"
        _ln(weights, f"{tzp}.ln", c_z)
        weights[f"{tzp}.a.w"] = _w(z_hid, c_z)
        weights[f"{tzp}.b.w"] = _w(z_hid, c_z)
        weights[f"{tzp}.o.w"] = _w(c_z, z_hid)
        weights[f"{tzp}.o.b"] = _b(c_z)
        if has_single:
            ap = f"{p}.apb"
            _ln(weights, f"{ap}.ln_s", c_s)
            _ln(weights, f"{ap}.ln_z", c_z)
            for name in ("q", "k", "v", "g"):
                weights[f"{ap}.{name}.w"] = _w(h_s * d_s, c_s)
                weights[f"{ap}.{name}.b"] = _b(h_s * d_s)
            weights[f"{ap}.z.w"] = _w(h_s, c_z)
            weights[f"{ap}.o.w"] = _w(c_s, h_s * d_s)
            weights[f"{ap}.o.b"] = _b(c_s)
            tsp = f"{p}.ts"
            _ln(weights, f"{tsp}.ln", c_s)
            weights[f"{tsp}.a.w"] = _w(s_hid, c_s)
            weights[f"{tsp}.b.w"] = _w(s_hid, c_s)
            weights[f"{tsp}.o.w"] = _w(c_s, s_hid)
            weights[f"{tsp}.o.b"] = _b(c_s)
    return weights


def _rel_l2(a, b) -> float:
    af = a.detach().float()
    bf = b.detach().float()
    return float((af - bf).norm() / max(float(bf.norm()), 1e-12))


@pytest.mark.skipif(not _has_live_mps(), reason="No live Apple Silicon MPS device")
@pytest.mark.parametrize(
    "kind,skip_ta,has_single,swap_ab,end_no_t,has_offset,ret_none_s",
    [
        ("pair_only", False, False, False, False, True, False),
        ("pair_only", False, False, True, True, True, True),
        ("esmfold2", True, False, False, False, False, False),
        ("pairformer", False, True, False, False, True, False),
    ],
)
def test_dispatch_converted_module_coarse_stacks_live_mps_parity(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    skip_ta: bool,
    has_single: bool,
    swap_ab: bool,
    end_no_t: bool,
    has_offset: bool,
    ret_none_s: bool,
) -> None:
    import torch

    from ariax_formers.torch import ops as torch_ops

    monkeypatch.setenv("AFM_MPS_EXPERIMENTAL", "1")
    n_blocks, bsz, seq_len = 2, 1, 13
    c_z, c_mid, h_tri, d_tri, z_hid = 32, 32, 4, 8, 64
    c_s, h_s, d_s, s_hid = 32, 4, 8, 64
    flags = int(torch_ops.OpFlag.TRANS_SWIGLU)
    if skip_ta:
        flags |= int(torch_ops.OpFlag.SKIP_TRIATTN)
    if has_single:
        flags |= int(torch_ops.OpFlag.SINGLE_APB)
    if swap_ab:
        flags |= int(torch_ops.OpFlag.TRIMUL_IN_SWAP_AB)
    if end_no_t:
        flags |= int(torch_ops.OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)

    arch = types.SimpleNamespace(
        n_blocks=n_blocks,
        C_z=c_z,
        C_mid=c_mid,
        H_tri=h_tri,
        D_tri=d_tri,
        C_s=c_s if has_single else 0,
        H_s=h_s if has_single else 0,
        D_s=d_s if has_single else 0,
        eps=1e-5,
        norm_has_offset=has_offset,
        attn_mask_bias=-1e9,
        op_flags=flags,
        tri_in_swap_ab=swap_ab,
        end_bias_no_transpose=end_no_t,
        trans_kind="swiglu",
    )
    desc = types.SimpleNamespace(arch=arch)
    weights = _make_synthetic_stack_weights(
        n_blocks=n_blocks,
        c_z=c_z,
        c_mid=c_mid,
        h_tri=h_tri,
        d_tri=d_tri,
        z_hid=z_hid,
        skip_ta=skip_ta,
        has_single=has_single,
        c_s=c_s,
        h_s=h_s,
        d_s=d_s,
        s_hid=s_hid,
        has_offset=has_offset,
    )
    torch.manual_seed(42)
    z = torch.randn(bsz, seq_len, seq_len, c_z, device="mps", dtype=torch.float32) * 0.3
    s = torch.randn(bsz, seq_len, c_s, device="mps", dtype=torch.float32) * 0.3 if has_single else None
    seq_mask = torch.ones(bsz, seq_len, device="mps", dtype=torch.float32)
    seq_mask[0, -2:] = 0.0
    pair_mask = seq_mask[:, :, None] * seq_mask[:, None, :]

    mod = torch.nn.Identity().eval()
    inputs = {
        "z": z,
        "pair_mask": pair_mask,
        "return_none_s_tuple": ret_none_s,
    }
    if has_single:
        inputs["s"] = s
        inputs["seq_mask"] = seq_mask

    # Fail-open cleanly when no state/weights provided.
    with torch.no_grad():
        assert mps_dispatch.dispatch_converted_module(desc, kind, mod, inputs) is None

    state = types.SimpleNamespace(extractor=lambda _m: weights)
    with torch.no_grad():
        out_nat = mps_dispatch.dispatch_converted_module(desc, kind, mod, inputs, state=state)
        s_ref, z_ref = torch_ops._run_pairformer_ref(
            s if has_single else torch.empty(0, device="mps", dtype=torch.float32),
            z,
            seq_mask,
            pair_mask,
            weights,
            op_flags=flags,
            n_blocks=n_blocks,
            h_tri=h_tri,
            d_tri=d_tri,
            h_s=h_s,
            d_s=d_s,
            eps_norm=1e-5,
            attn_mask_bias=-1e9,
            norm_has_offset=has_offset,
        )
    torch.mps.synchronize()
    assert out_nat is not None
    # Note: native Metal triattn_fwd zeros all-masked rows (no NaN, -inf LSE),
    # whereas torch_ops._triattn_ref softmaxes (-1e9) uniformly across masked keys.
    # Verify exact sub-1e-4 parity on all valid positions (and full tensor when skip_ta).
    z_nat = out_nat[1] if isinstance(out_nat, tuple) else out_nat
    valid_z = pair_mask[..., None].expand_as(z_ref).bool()
    assert torch.isfinite(z_nat).all()
    assert _rel_l2(z_nat[valid_z], z_ref[valid_z]) < 1e-4
    if skip_ta:
        assert _rel_l2(z_nat, z_ref) < 2e-4
    if has_single:
        assert isinstance(out_nat, tuple) and len(out_nat) == 2
        valid_s = seq_mask[..., None].expand_as(s_ref).bool()
        assert torch.isfinite(out_nat[0]).all()
        assert _rel_l2(out_nat[0][valid_s], s_ref[valid_s]) < 1e-4
    elif ret_none_s:
        assert isinstance(out_nat, tuple) and out_nat[0] is None
    else:
        assert isinstance(out_nat, torch.Tensor)

    # Also verify full-tensor parity (zero masking differences) on all-valid inputs.
    if not skip_ta and not has_single and not ret_none_s:
        ones_pm = torch.ones_like(pair_mask)
        ones_sm = torch.ones_like(seq_mask)
        inputs_full = {"z": z, "pair_mask": ones_pm}
        with torch.no_grad():
            out_full = mps_dispatch.dispatch_converted_module(desc, kind, mod, inputs_full, state=state)
            _, ref_full = torch_ops._run_pairformer_ref(
                torch.empty(0, device="mps", dtype=torch.float32),
                z,
                ones_sm,
                ones_pm,
                weights,
                op_flags=flags,
                n_blocks=n_blocks,
                h_tri=h_tri,
                d_tri=d_tri,
                h_s=h_s,
                d_s=d_s,
                eps_norm=1e-5,
                attn_mask_bias=-1e9,
                norm_has_offset=has_offset,
            )
        torch.mps.synchronize()
        assert out_full is not None
        assert _rel_l2(out_full, ref_full) < 1e-4
