# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU-only tests for installed and editable Metal ``_csrc``/``csrc`` discovery."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from ariax_formers.core import paths as core_paths
from ariax_formers.metal import _metal_af3

REPO_ROOT = Path(__file__).resolve().parent.parent


def _populate_csrc_tree(csrc_root: Path, *, omit: str | None = None) -> tuple[Path, Path]:
    core_dir = csrc_root / "metal_core"
    ffi_dir = csrc_root / "jax_metal_ffi"
    core_dir.mkdir(parents=True, exist_ok=True)
    ffi_dir.mkdir(parents=True, exist_ok=True)

    for rel in (*_metal_af3._CORE_MM_REL_PATHS, "afm_metal_v1.h", "afm_metal_kernels.metal"):
        if omit == rel:
            continue
        target = core_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("// stub\n", encoding="utf-8")

    for name in ("afm_jax_metal_ffi.mm", "afm_jax_metal_ffi.h"):
        if omit == name:
            continue
        (ffi_dir / name).write_text("// stub\n", encoding="utf-8")

    return core_dir, ffi_dir


def test_locate_csrc_dirs_editable_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AFM_METAL_CORE_DIR", raising=False)
    dirs = _metal_af3._locate_csrc_dirs()
    assert dirs is not None
    core_dir, ffi_dir = dirs
    assert core_dir.resolve() == (REPO_ROOT / "csrc" / "metal_core").resolve()
    assert ffi_dir.resolve() == (REPO_ROOT / "csrc" / "jax_metal_ffi").resolve()
    assert (ffi_dir / "afm_jax_metal_ffi.mm").is_file()
    assert (ffi_dir / "afm_jax_metal_ffi.h").is_file()
    assert all((core_dir / rel).is_file() for rel in _metal_af3._CORE_MM_REL_PATHS)


def test_locate_csrc_dirs_installed_wheel_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AFM_METAL_CORE_DIR", raising=False)
    pkg_dir = tmp_path / "site_packages" / "ariax_formers"
    bundled_csrc = pkg_dir / "_csrc"
    expected_core, expected_ffi = _populate_csrc_tree(bundled_csrc)

    monkeypatch.setattr(_metal_af3, "__file__", str(pkg_dir / "metal" / "_metal_af3.py"))
    monkeypatch.setattr(core_paths, "__file__", str(pkg_dir / "core" / "paths.py"))

    dirs = _metal_af3._locate_csrc_dirs()
    assert dirs == (expected_core.resolve(), expected_ffi.resolve())


def test_locate_csrc_dirs_uses_find_csrc_root_when_here_has_no_csrc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AFM_METAL_CORE_DIR", raising=False)
    empty_pkg = tmp_path / "isolated_pkg" / "ariax_formers"
    bundled_csrc = tmp_path / "external_wheel_csrc"
    expected_core, expected_ffi = _populate_csrc_tree(bundled_csrc)

    monkeypatch.setattr(_metal_af3, "__file__", str(empty_pkg / "metal" / "_metal_af3.py"))
    monkeypatch.setattr(core_paths, "find_csrc_root", lambda: bundled_csrc)

    dirs = _metal_af3._locate_csrc_dirs()
    assert dirs == (expected_core.resolve(), expected_ffi.resolve())


def test_locate_csrc_dirs_fallback_when_find_csrc_root_returns_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AFM_METAL_CORE_DIR", raising=False)
    pkg_dir = tmp_path / "site_packages" / "ariax_formers"
    expected_core, expected_ffi = _populate_csrc_tree(pkg_dir / "_csrc")

    monkeypatch.setattr(_metal_af3, "__file__", str(pkg_dir / "metal" / "_metal_af3.py"))
    monkeypatch.setattr(core_paths, "find_csrc_root", lambda: None)

    dirs = _metal_af3._locate_csrc_dirs()
    assert dirs == (expected_core.resolve(), expected_ffi.resolve())


@pytest.mark.parametrize("point_to_metal_core", (True, False))
def test_locate_csrc_dirs_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    point_to_metal_core: bool,
) -> None:
    override_csrc = tmp_path / "override_csrc"
    expected_core, expected_ffi = _populate_csrc_tree(override_csrc)
    override_val = expected_core if point_to_metal_core else override_csrc
    monkeypatch.setenv("AFM_METAL_CORE_DIR", str(override_val))

    dirs = _metal_af3._locate_csrc_dirs()
    assert dirs == (expected_core.resolve(), expected_ffi.resolve())


@pytest.mark.parametrize(
    "missing_rel",
    (
        "afm_jax_metal_ffi.mm",
        "afm_jax_metal_ffi.h",
        "afm_metal_v1.h",
        "afm_metal_kernels.metal",
        _metal_af3._CORE_MM_REL_PATHS[0],
        _metal_af3._CORE_MM_REL_PATHS[-1],
    ),
)
def test_locate_csrc_dirs_missing_required_file_returns_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_rel: str,
) -> None:
    monkeypatch.delenv("AFM_METAL_CORE_DIR", raising=False)
    pkg_dir = tmp_path / "site_packages" / "ariax_formers"
    _populate_csrc_tree(pkg_dir / "_csrc", omit=missing_rel)

    monkeypatch.setattr(_metal_af3, "__file__", str(pkg_dir / "metal" / "_metal_af3.py"))
    monkeypatch.setattr(core_paths, "__file__", str(pkg_dir / "core" / "paths.py"))

    assert _metal_af3._locate_csrc_dirs() is None


@pytest.mark.parametrize("missing_rel", ("afm_metal_v1.h", "afm_metal_kernels.metal"))
def test_locate_csrc_dirs_incomplete_override_falls_through_to_bundled_csrc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_rel: str,
) -> None:
    incomplete_override = tmp_path / "incomplete_csrc"
    _populate_csrc_tree(incomplete_override, omit=missing_rel)
    pkg_dir = tmp_path / "site_packages" / "ariax_formers"
    expected_core, expected_ffi = _populate_csrc_tree(pkg_dir / "_csrc")

    monkeypatch.setenv("AFM_METAL_CORE_DIR", str(incomplete_override))
    monkeypatch.setattr(_metal_af3, "__file__", str(pkg_dir / "metal" / "_metal_af3.py"))
    monkeypatch.setattr(core_paths, "__file__", str(pkg_dir / "core" / "paths.py"))

    dirs = _metal_af3._locate_csrc_dirs()
    assert dirs == (expected_core.resolve(), expected_ffi.resolve())


def test_default_cache_root_env_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ffi_dir = tmp_path / "explicit_ffi"
    afm_cache = tmp_path / "afm_cache"
    xdg_cache = tmp_path / "xdg_cache"

    monkeypatch.setenv(_metal_af3.ENV_METAL_AF3_CACHE_DIR, str(ffi_dir))
    monkeypatch.setenv("AFM_CACHE_DIR", str(afm_cache))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))
    assert _metal_af3._default_cache_root() == ffi_dir

    monkeypatch.delenv(_metal_af3.ENV_METAL_AF3_CACHE_DIR, raising=False)
    assert _metal_af3._default_cache_root() == afm_cache / "jax_metal_ffi"

    monkeypatch.delenv("AFM_CACHE_DIR", raising=False)
    assert _metal_af3._default_cache_root() == xdg_cache / "ariax_formers" / "jax_metal_ffi"


def test_locate_csrc_dirs_zero_eager_heavy_imports() -> None:
    env = dict(os.environ)
    env.pop("AFM_METAL_CORE_DIR", None)
    existing_pp = env.get("PYTHONPATH", "")
    py_root = str(REPO_ROOT / "python")
    parts = [p for p in existing_pp.split(os.pathsep) if p and p != py_root]
    env["PYTHONPATH"] = os.pathsep.join([py_root, *parts])

    script = """
import importlib.abc, json, sys

BLOCKED = {"torch", "jax", "jaxlib", "numpy"}
attempts = []

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in BLOCKED:
            attempts.append(fullname)
            raise ModuleNotFoundError(f"blocked heavy import: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())
from ariax_formers.metal import _metal_af3

dirs = _metal_af3._locate_csrc_dirs()
loaded = sorted(k for k in sys.modules if k.split(".", 1)[0] in BLOCKED)
assert dirs is not None, "_locate_csrc_dirs returned None in checkout"
assert not attempts, f"Forbidden eager import attempts: {attempts}"
assert not loaded, f"Forbidden heavy frameworks loaded: {loaded}"
print(json.dumps({"ok": True, "core": dirs[0].name, "ffi": dirs[1].name}))
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    payload = json.loads(proc.stdout)
    assert payload == {"ok": True, "core": "metal_core", "ffi": "jax_metal_ffi"}
