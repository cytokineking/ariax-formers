# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU release-packaging verification tests (sdist, wheel, PEP 639 metadata, build_wheel.py)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile

import pytest

import ariax_formers as afm

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import build_wheel  # noqa: E402

EXPECTED_VERSION = afm.__version__
EXPECTED_METAL_FILES = (
    "metal_core/afm_metal_core.mm",
    "metal_core/afm_metal_kernels.metal",
    "torch_mps_ext/afm_torch_mps_bridge.mm",
)
EXPECTED_LEGAL_FILES = (
    "LICENSE",
    "AGENTS.md",
    "LICENSES/THIRD_PARTY_NOTICES.md",
    "LICENSES/THIRD_PARTY_LICENSE_APACHE2.txt",
    "LICENSES/THIRD_PARTY_LICENSE_FOLDJET_MIT.txt",
    "LICENSES/THIRD_PARTY_NOTICE_ANTHROPIC.txt",
)
MAX_ARCHIVE_BYTES = 15 * 1024 * 1024
FORBIDDEN_SUFFIXES = (".so", ".dylib", ".pyc", ".pyo", ".o")
FORBIDDEN_PREFIXES = ("tests/", "results/", ".worktrees/", "dist/", "build/")


def _copy_clean_repo(dst: Path) -> Path:
    """Copy repository sources into an isolated directory without polluting the worktree."""
    ignore = shutil.ignore_patterns(
        ".git",
        ".worktrees",
        "__pycache__",
        "*.pyc",
        "*.pyo",
        "*.egg-info",
        "dist",
        "build",
        "results",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".DS_Store",
    )
    shutil.copytree(REPO_ROOT, dst, ignore=ignore)
    return dst


def _build_sdist_and_wheel_isolated(src_root: Path, out_dir: Path) -> tuple[Path, Path]:
    """Build real sdist and wheel using setuptools.build_meta in a clean subprocess."""
    out_dir.mkdir(parents=True, exist_ok=True)
    code = (
        "import sys; "
        "from setuptools import build_meta; "
        f"out = {str(out_dir)!r}; "
        "sdist = build_meta.build_sdist(out); "
        "whl = build_meta.build_wheel(out); "
        "print(sdist); print(whl)"
    )
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        cwd=str(src_root),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Build failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) >= 2, f"Unexpected build output:\n{proc.stdout}"
    return out_dir / lines[-2], out_dir / lines[-1]


def _assert_clean_pypi_metadata(metadata: str, version: str) -> None:
    assert "Metadata-Version: 2.4" in metadata
    assert "License-Expression: LicenseRef-AriaxBio-SAL-1.1" in metadata
    assert "Description-Content-Type: text/markdown" in metadata
    for rel in EXPECTED_LEGAL_FILES:
        assert f"License-File: {rel}" in metadata, f"Missing License-File header for {rel}"

    hero_url = f"https://raw.githubusercontent.com/cytokineking/ariax-formers/v{version}/docs/assets/hero.png"
    assert hero_url in metadata
    assert (
        f"https://raw.githubusercontent.com/cytokineking/ariax-formers/v{version}/docs/assets/speedups_overview.png"
        in metadata
    )
    assert (
        f"https://raw.githubusercontent.com/cytokineking/ariax-formers/v{version}/docs/assets/protein_hunter_campaign.png"
        in metadata
    )
    assert f"https://github.com/cytokineking/ariax-formers/blob/v{version}/LICENSE" in metadata
    assert f"https://github.com/cytokineking/ariax-formers/blob/v{version}/AGENTS.md" in metadata
    assert (
        f"https://github.com/cytokineking/ariax-formers/blob/v{version}/LICENSES/THIRD_PARTY_NOTICES.md"
        in metadata
    )
    assert f"https://github.com/cytokineking/ariax-formers/blob/v{version}/pyproject.toml" in metadata
    assert (
        f"https://github.com/cytokineking/ariax-formers/blob/v{version}/docs/BENCHMARKS_AND_FIDELITY.md"
        in metadata
    )

    body = metadata.split("\n\n", 1)[1]
    for bad_rel in ("](docs/", "](./docs/", "](LICENSE)", "](AGENTS.md)", "](LICENSES/", "](pyproject.toml)"):
        assert bad_rel not in body, f"Found unrewritten relative link {bad_rel!r} in PyPI METADATA"
    assert not re.search(r"\]\((?:\./)?(?:docs/|LICENSES/|LICENSE\)|AGENTS\.md\)|pyproject\.toml\))", body)


def test_pyproject_pep639_and_extras_contract() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "setuptools>=77.0.3" in data["build-system"]["requires"]

    proj = data["project"]
    assert proj["version"] == EXPECTED_VERSION
    assert proj["license"] == "LicenseRef-AriaxBio-SAL-1.1"
    assert proj["license-files"] == ["LICENSE", "AGENTS.md", "LICENSES/*"]
    assert "readme" not in proj
    assert "readme" in proj["dynamic"]
    assert "Programming Language :: Python :: 3.13" in proj["classifiers"]

    extras = proj["optional-dependencies"]
    assert extras["torch"] == ["torch>=2.6"]
    assert len(extras["metal"]) == 2
    for dep in extras["metal"]:
        assert "python_version >= '3.12'" in dep
        assert "sys_platform == 'darwin'" in dep
        assert "platform_machine == 'arm64'" in dep
    assert extras["all"] == ["ariax-formers[jax,torch]"]

    pkg_data = data["tool"]["setuptools"]["package-data"]["ariax_formers"]
    for pat in ("_csrc/**/*.mm", "_csrc/**/*.metal"):
        assert pat in pkg_data
    assert any(pat.startswith("_licenses/") for pat in pkg_data)


def test_real_sdist_and_wheel_build_and_sdist_roundtrip(tmp_path: Path) -> None:
    src_root = _copy_clean_repo(tmp_path / "repo")
    out_dir = tmp_path / "dist"
    sdist_path, whl_path = _build_sdist_and_wheel_isolated(src_root, out_dir)

    assert sdist_path.is_file()
    assert whl_path.is_file()
    assert sdist_path.stat().st_size < MAX_ARCHIVE_BYTES
    assert whl_path.stat().st_size < MAX_ARCHIVE_BYTES

    # Verify sdist contents
    with tarfile.open(sdist_path, "r:gz") as tf:
        sdist_rels: set[str] = set()
        for member in tf.getmembers():
            parts = member.name.split("/", 1)
            rel = parts[1] if len(parts) == 2 else member.name
            sdist_rels.add(rel)
            for bad_pref in FORBIDDEN_PREFIXES:
                assert not rel.startswith(bad_pref), f"Leaked {bad_pref!r} into sdist: {member.name}"
            if member.isfile():
                for ext in FORBIDDEN_SUFFIXES:
                    assert not rel.endswith(ext) and ".so." not in rel, f"Forbidden artifact in sdist: {rel}"
        for rel in EXPECTED_METAL_FILES:
            assert f"csrc/{rel}" in sdist_rels, f"Missing Metal/MPS source in sdist: csrc/{rel}"
        for rel in EXPECTED_LEGAL_FILES:
            assert rel in sdist_rels, f"Missing legal file in sdist: {rel}"

    # Verify wheel contents
    dist_info = f"ariax_formers-{EXPECTED_VERSION}.dist-info"
    with zipfile.ZipFile(whl_path, "r") as zf:
        znames = set(zf.namelist())
        for name in znames:
            for bad_pref in FORBIDDEN_PREFIXES:
                assert not name.startswith(bad_pref), f"Leaked {bad_pref!r} into wheel: {name}"
            for ext in FORBIDDEN_SUFFIXES:
                assert not name.endswith(ext) and ".so." not in name, f"Forbidden artifact in wheel: {name}"
        for rel in EXPECTED_METAL_FILES:
            assert f"ariax_formers/_csrc/{rel}" in znames, f"Missing Metal/MPS source in wheel: {rel}"
        for rel in EXPECTED_LEGAL_FILES:
            assert f"{dist_info}/licenses/{rel}" in znames, f"Missing dist-info license: {rel}"
            assert f"ariax_formers/_licenses/{rel}" in znames, f"Missing _licenses copy: {rel}"
        metadata = zf.read(f"{dist_info}/METADATA").decode("utf-8")
        _assert_clean_pypi_metadata(metadata, EXPECTED_VERSION)

    # Round-trip: build a wheel straight from the unpacked sdist tarball
    unpack_dir = tmp_path / "unpacked"
    unpack_dir.mkdir()
    with tarfile.open(sdist_path, "r:gz") as tf:
        tf.extractall(unpack_dir, filter="data")
    sdist_roots = [p for p in unpack_dir.iterdir() if p.is_dir()]
    assert len(sdist_roots) == 1
    _, rt_whl_path = _build_sdist_and_wheel_isolated(sdist_roots[0], tmp_path / "rt_dist")
    with zipfile.ZipFile(rt_whl_path, "r") as zf:
        znames = set(zf.namelist())
        for rel in EXPECTED_METAL_FILES:
            assert f"ariax_formers/_csrc/{rel}" in znames
        for rel in EXPECTED_LEGAL_FILES:
            assert f"{dist_info}/licenses/{rel}" in znames
            assert f"ariax_formers/_licenses/{rel}" in znames
        _assert_clean_pypi_metadata(zf.read(f"{dist_info}/METADATA").decode("utf-8"), EXPECTED_VERSION)


def test_setup_py_enforces_required_legal_files(tmp_path: Path) -> None:
    src_root = _copy_clean_repo(tmp_path / "missing_lic_repo")
    (src_root / "LICENSES" / "THIRD_PARTY_NOTICES.md").unlink()
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            f"from setuptools import build_meta; build_meta.build_wheel({str(tmp_path / 'out')!r})",
        ],
        cwd=str(src_root),
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "THIRD_PARTY_NOTICES.md" in (proc.stderr + proc.stdout)


def test_build_wheel_py_dry_run_metadata_bridge_csrc_and_strict_legal(tmp_path: Path) -> None:
    # 1) --dry-run without --libs-dir MUST report ok=False and return non-zero exit code.
    res = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "build_wheel.py"), "--dry-run", "--json"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 2
    dry = json.loads(res.stdout)
    assert dry["dry_run"] is True
    assert dry["ok"] is False
    assert len(dry["missing_binaries"]) > 0
    assert dry["missing_license_files"] == []

    # 2) Missing even one of the 6 required legal files must fail strictly.
    fake_repo = _copy_clean_repo(tmp_path / "fake_repo")
    (fake_repo / "LICENSES" / "THIRD_PARTY_LICENSE_FOLDJET_MIT.txt").unlink()
    dry_missing_lic = build_wheel.build_wheel(repo_root=fake_repo, dry_run=True)
    assert dry_missing_lic["ok"] is False
    assert "LICENSES/THIRD_PARTY_LICENSE_FOLDJET_MIT.txt" in dry_missing_lic["missing_license_files"]

    libs_dir = tmp_path / "libs"
    libs_dir.mkdir()
    for arch in build_wheel.SUPPORTED_ARCHES:
        (libs_dir / build_wheel.core_so_name(arch)).write_bytes(b"CORE")
    (libs_dir / build_wheel.JAX_FFI_SO_NAME).write_bytes(b"FFI")
    (libs_dir / build_wheel.TORCH_EXT_ABI3_SO_NAME).write_bytes(b"ABI3")
    with pytest.raises(FileNotFoundError, match="THIRD_PARTY_LICENSE_FOLDJET_MIT.txt"):
        build_wheel.build_wheel(
            repo_root=fake_repo,
            libs_dir=libs_dir,
            output_dir=tmp_path / "bad_dist",
            strict_elf=False,
        )

    # 3) Full binary wheel bundles Metadata 2.4 + PyPI README + 6 legal files + bridge _csrc.
    ok_manifest = build_wheel.build_wheel(
        repo_root=REPO_ROOT,
        libs_dir=libs_dir,
        output_dir=tmp_path / "ok_dist",
        strict_elf=False,
    )
    assert ok_manifest["ok"] is True
    assert ok_manifest["bridge_csrc_file_count"] > 0

    with zipfile.ZipFile(ok_manifest["wheel_path"], "r") as zf:
        znames = set(zf.namelist())
        dist_info = ok_manifest["dist_info"]
        _assert_clean_pypi_metadata(zf.read(f"{dist_info}/METADATA").decode("utf-8"), EXPECTED_VERSION)
        for rel in EXPECTED_LEGAL_FILES:
            assert f"{dist_info}/licenses/{rel}" in znames
            assert f"ariax_formers/_licenses/{rel}" in znames
        assert "ariax_formers/_csrc/torch_ext/afm_torch_bridge.cpp" in znames
        assert "ariax_formers/_csrc/torch_ext/afm_torch_stable_abi3.cpp" in znames
        assert "ariax_formers/_csrc/torch_ext/afm_torch.ver" in znames
        assert "ariax_formers/_csrc/core/abi/afm_pairformer_v2_api.h" in znames
        assert "ariax_formers/_csrc/core/kernels/common/ecosystem_ext.cuh" in znames

    # 4) --dry-run WITH complete --libs-dir succeeds cleanly.
    dry_ok = build_wheel.build_wheel(
        repo_root=REPO_ROOT,
        libs_dir=libs_dir,
        dry_run=True,
        strict_elf=False,
    )
    assert dry_ok["ok"] is True
    assert dry_ok["missing_binaries"] == []
    assert dry_ok["missing_license_files"] == []


def test_github_workflows_exist_and_leak_grep_passes() -> None:
    rel_wf = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "ubuntu-latest" in rel_wf
    assert "twine check --strict" in rel_wf
    assert "pypa/gh-action-pypi-publish@release/v1" in rel_wf
    assert "id-token: write" in rel_wf
    assert "softprops/action-gh-release" in rel_wf
    assert "SHA256SUMS" in rel_wf

    uc_wf = (REPO_ROOT / ".github" / "workflows" / "upstream-contracts.yml").read_text(encoding="utf-8")
    assert '"pyproject.toml"' in uc_wf
    assert '"setup.py"' in uc_wf
    assert '"MANIFEST.in"' in uc_wf

    # Verify the exact whole-repo leak check command from upstream-contracts.yml passes.
    proc = subprocess.run(
        [
            "git",
            "grep",
            "-En",
            r"(/Users/[A-Za-z0-9_-]+|/home/[A-Za-z0-9_-]+)",
            "--",
            ".",
            ":!tests/test_s1_dispatch_masks_cpu.py",
            ":!tests/test_w4_af3_batch_wheels_cpu.py",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1, f"Unexpected absolute-path leak(s):\n{proc.stdout}"
