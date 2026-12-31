# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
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
    "metal_core/afm_metal_caps.mm",
    "metal_core/afm_metal_kernels.metal",
    "metal_core/engine/afm_metal_pairformer.mm",
    "metal_core/engine/afm_metal_w8.mm",
    "metal_core/kernels/afm_w8a16_m4.metal",
    "jax_metal_ffi/afm_jax_metal_ffi.mm",
    "jax_metal_ffi/afm_jax_metal_ffi.h",
    "torch_mps_ext/afm_torch_mps_bridge.mm",
)
APPLE_CSRC_SUBDIRS = ("metal_core", "jax_metal_ffi", "torch_mps_ext")
EXPECTED_LEGAL_FILES = (
    "LICENSE",
    "AGENTS.md",
    "CLAUDE.md",
    "LICENSES/THIRD_PARTY_NOTICES.md",
    "LICENSES/THIRD_PARTY_LICENSE_FOLDJET_MIT.txt",
)
FORBIDDEN_LEGAL_FILES = (
    "LICENSES/THIRD_PARTY_LICENSE_APACHE2.txt",
    "LICENSES/THIRD_PARTY_NOTICE_ANTHROPIC.txt",
)
EXPECTED_FOLDJET_MIT_FILES = (
    "csrc/core/kernels/common/weight_pack_tu.cu",
    "csrc/core/kernels/sm120a/pair_cross_fuse_sm120a.cuh",
    "csrc/core/kernels/sm120a/triattn_sm120a_onchip.cuh",
    "csrc/core/kernels/sm120a/triattn_sm120a_opt.cuh",
    "csrc/core/kernels/sm120a/triattn_sm120a_v6.cuh",
    "csrc/core/kernels/sm120a/triattn_sm120a_v6_tu.cu",
    "csrc/core/kernels/sm120a/trimul_sm120a_k1k3b_fast.cuh",
    "csrc/core/kernels/sm120a/trimul_sm120a_k1k3b_fast_tu.cu",
    "csrc/core/kernels/sm120a/trimul_sm120a_panres.cuh",
    "csrc/core/kernels/sm90a/pair_cross_fuse_sm90a.cuh",
    "csrc/core/kernels/sm90a/pair_cross_fuse_sm90a_tu.cu",
    "csrc/core/kernels/sm90a/triattn_sm90a_fa3.cuh",
    "csrc/core/kernels/sm90a/triattn_sm90a_fa3_ws.cuh",
    "csrc/core/kernels/sm90a/triattn_sm90a_fused_bwd.cuh",
    "csrc/core/kernels/sm90a/triattn_sm90a_fwd_ws.cuh",
    "csrc/core/kernels/sm90a/triattn_sm90a_onchip.cuh",
    "csrc/core/kernels/sm90a/triattn_sm90a_short.cuh",
    "csrc/core/kernels/sm90a/triattn_sm90a_w8.cuh",
    "csrc/core/kernels/sm90a/trimul_sm90a_chanres.cuh",
    "csrc/core/kernels/sm90a/trimul_sm90a_cluster4.cuh",
    "csrc/core/kernels/sm90a/trimul_sm90a_cluster4_tu.cu",
    "csrc/core/kernels/sm90a/trimul_sm90a_k1k3b_fast.cuh",
    "csrc/core/kernels/sm90a/trimul_sm90a_persist.cuh",
    "csrc/core/kernels/sm90a/trimul_sm90a_v6.cuh",
)
MAX_ARCHIVE_BYTES = 15 * 1024 * 1024
FORBIDDEN_SUFFIXES = (".so", ".dylib", ".pyc", ".pyo", ".o", ".bak", ".orig", ".air", ".metallib", ".log", ".ptx", ".cubin", ".fatbin")
FORBIDDEN_PREFIXES = ("tests/", "results/", "logs/", ".worktrees/", "dist/", "build/")


def _tracked_apple_csrc_files() -> dict[str, bytes]:
    """Use the tracked Apple sources as an independent reference for both builds."""
    csrc_root = REPO_ROOT / "csrc"
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", *APPLE_CSRC_SUBDIRS], cwd=csrc_root, text=True
    )
    return {rel: (csrc_root / rel).read_bytes() for rel in tracked.split("\0") if rel}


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
    assert "License-Expression: LicenseRef-AriaxBio-SAL-1.2" in metadata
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
    assert f"https://github.com/cytokineking/ariax-formers/blob/v{version}/CLAUDE.md" in metadata
    assert f"https://github.com/cytokineking/ariax-formers/blob/v{version}/CONTRIBUTING.md" in metadata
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
    changelog_url = f"https://github.com/cytokineking/ariax-formers/blob/v{version}/CHANGELOG.md"
    assert f"[CHANGELOG.md]({changelog_url})" in body, f"Missing changelog link: {changelog_url}"
    for bad_rel in ("](docs/", "](./docs/", "](LICENSE)", "](AGENTS.md)", "](CLAUDE.md)", "](CONTRIBUTING.md)", "](CHANGELOG.md)", "](LICENSES/", "](pyproject.toml)"):
        assert bad_rel not in body, f"Found unrewritten relative link {bad_rel!r} in PyPI METADATA"
    assert not re.search(r"\]\((?:\./)?(?:docs/|LICENSES/|LICENSE\)|AGENTS\.md\)|CLAUDE\.md\)|CONTRIBUTING\.md\)|CHANGELOG\.md\)|pyproject\.toml\))", body)


def test_pyproject_pep639_and_extras_contract() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "setuptools>=77.0.3" in data["build-system"]["requires"]

    proj = data["project"]
    assert proj["version"] == EXPECTED_VERSION
    assert proj["license"] == "LicenseRef-AriaxBio-SAL-1.2"
    assert proj["license-files"] == ["LICENSE", "AGENTS.md", "CLAUDE.md", "LICENSES/*"]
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
    apple_csrc = _tracked_apple_csrc_files()
    assert len(apple_csrc) >= 43, f"Expected >= 43 Apple native files, got {len(apple_csrc)}"
    assert set(EXPECTED_METAL_FILES).issubset(apple_csrc)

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
        sdist_apple_bytes: dict[str, bytes] = {}
        for member in tf.getmembers():
            parts = member.name.split("/", 1)
            rel = parts[1] if len(parts) == 2 else member.name
            sdist_rels.add(rel)
            for bad_pref in FORBIDDEN_PREFIXES:
                assert not rel.startswith(bad_pref), f"Leaked {bad_pref!r} into sdist: {member.name}"
            if member.isfile():
                for ext in FORBIDDEN_SUFFIXES:
                    assert not rel.endswith(ext) and ".so." not in rel, f"Forbidden artifact in sdist: {rel}"
                if rel.startswith("csrc/"):
                    csrc_rel = rel[len("csrc/") :]
                    if csrc_rel in apple_csrc:
                        extracted = tf.extractfile(member)
                        assert extracted is not None, f"Unreadable tar member: {member.name}"
                        sdist_apple_bytes[csrc_rel] = extracted.read()
        for rel in EXPECTED_METAL_FILES:
            assert f"csrc/{rel}" in sdist_rels, f"Missing Metal/MPS source in sdist: csrc/{rel}"
        for rel, expected_bytes in apple_csrc.items():
            assert rel in sdist_apple_bytes, f"Missing Apple csrc file in sdist: csrc/{rel}"
            assert sdist_apple_bytes[rel] == expected_bytes, f"Content mismatch in sdist: csrc/{rel}"
        for rel in EXPECTED_LEGAL_FILES:
            assert rel in sdist_rels, f"Missing legal file in sdist: {rel}"
        for rel in FORBIDDEN_LEGAL_FILES:
            assert rel not in sdist_rels, f"Forbidden legacy legal file in sdist: {rel}"
        assert "CHANGELOG.md" in sdist_rels, "Missing CHANGELOG.md in sdist"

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
        for rel, expected_bytes in apple_csrc.items():
            arc_name = f"ariax_formers/_csrc/{rel}"
            assert arc_name in znames, f"Missing Apple csrc file in wheel: {arc_name}"
            assert zf.read(arc_name) == expected_bytes, f"Content mismatch in wheel: {arc_name}"
        for rel in EXPECTED_LEGAL_FILES:
            assert f"{dist_info}/licenses/{rel}" in znames, f"Missing dist-info license: {rel}"
            assert f"ariax_formers/_licenses/{rel}" in znames, f"Missing _licenses copy: {rel}"
        for rel in FORBIDDEN_LEGAL_FILES:
            assert f"{dist_info}/licenses/{rel}" not in znames, f"Forbidden dist-info license: {rel}"
            assert f"ariax_formers/_licenses/{rel}" not in znames, f"Forbidden _licenses copy: {rel}"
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
        for rel, expected_bytes in apple_csrc.items():
            arc_name = f"ariax_formers/_csrc/{rel}"
            assert arc_name in znames, f"Missing Apple csrc file in round-trip wheel: {arc_name}"
            assert zf.read(arc_name) == expected_bytes, f"Content mismatch in round-trip wheel: {arc_name}"
        for rel in EXPECTED_LEGAL_FILES:
            assert f"{dist_info}/licenses/{rel}" in znames
            assert f"ariax_formers/_licenses/{rel}" in znames
        _assert_clean_pypi_metadata(zf.read(f"{dist_info}/METADATA").decode("utf-8"), EXPECTED_VERSION)


def test_setup_py_enforces_required_and_forbidden_legal_files(tmp_path: Path) -> None:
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

    missing_mit_root = _copy_clean_repo(tmp_path / "missing_mit_repo")
    (missing_mit_root / "LICENSES" / "THIRD_PARTY_LICENSE_FOLDJET_MIT.txt").unlink()
    proc_mit = subprocess.run(
        [
            sys.executable,
            "-c",
            f"from setuptools import build_meta; build_meta.build_wheel({str(tmp_path / 'out_mit')!r})",
        ],
        cwd=str(missing_mit_root),
        capture_output=True,
        text=True,
    )
    assert proc_mit.returncode != 0
    assert "THIRD_PARTY_LICENSE_FOLDJET_MIT.txt" in (proc_mit.stderr + proc_mit.stdout)

    bad_root = _copy_clean_repo(tmp_path / "bad_apache_repo")
    (bad_root / "LICENSES" / "THIRD_PARTY_NOTICE_ANTHROPIC.txt").write_text("NOTICE\n", encoding="utf-8")
    proc_bad = subprocess.run(
        [
            sys.executable,
            "-c",
            f"from setuptools import build_meta; build_meta.build_wheel({str(tmp_path / 'out_bad')!r})",
        ],
        cwd=str(bad_root),
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode != 0
    assert "THIRD_PARTY_NOTICE_ANTHROPIC.txt" in (proc_bad.stderr + proc_bad.stdout)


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

    # 2) Missing any required legal file must fail strictly.
    fake_repo = _copy_clean_repo(tmp_path / "fake_repo")
    (fake_repo / "LICENSES" / "THIRD_PARTY_NOTICES.md").unlink()
    dry_missing_lic = build_wheel.build_wheel(repo_root=fake_repo, dry_run=True)
    assert dry_missing_lic["ok"] is False
    assert "LICENSES/THIRD_PARTY_NOTICES.md" in dry_missing_lic["missing_license_files"]

    libs_dir = tmp_path / "libs"
    libs_dir.mkdir()
    for arch in build_wheel.SUPPORTED_ARCHES:
        (libs_dir / build_wheel.core_so_name(arch)).write_bytes(b"CORE")
    (libs_dir / build_wheel.JAX_FFI_SO_NAME).write_bytes(b"FFI")
    (libs_dir / build_wheel.TORCH_EXT_ABI3_SO_NAME).write_bytes(b"ABI3")
    with pytest.raises(FileNotFoundError, match="THIRD_PARTY_NOTICES.md"):
        build_wheel.build_wheel(
            repo_root=fake_repo,
            libs_dir=libs_dir,
            output_dir=tmp_path / "bad_dist",
            strict_elf=False,
        )

    # 2b) Re-introducing any forbidden Apache-2.0 / Anthropic notice file must fail strictly.
    bad_lic_repo = _copy_clean_repo(tmp_path / "bad_lic_repo")
    (bad_lic_repo / "LICENSES" / "THIRD_PARTY_NOTICE_ANTHROPIC.txt").write_text("NOTICE\n", encoding="utf-8")
    dry_forbidden_lic = build_wheel.build_wheel(repo_root=bad_lic_repo, dry_run=True)
    assert dry_forbidden_lic["ok"] is False
    assert "LICENSES/THIRD_PARTY_NOTICE_ANTHROPIC.txt" in dry_forbidden_lic["forbidden_license_files"]
    with pytest.raises(ValueError, match="THIRD_PARTY_NOTICE_ANTHROPIC.txt"):
        build_wheel.build_wheel(
            repo_root=bad_lic_repo,
            libs_dir=libs_dir,
            output_dir=tmp_path / "forbidden_dist",
            strict_elf=False,
        )

    # 2c) Stale forbidden legacy notices under python/ariax_formers/_licenses/ must also fail strictly.
    bad_pkg_lic_repo = _copy_clean_repo(tmp_path / "bad_pkg_lic_repo")
    bad_pkg_lic = (
        bad_pkg_lic_repo
        / "python"
        / "ariax_formers"
        / "_licenses"
        / "LICENSES"
        / "THIRD_PARTY_LICENSE_APACHE2.txt"
    )
    bad_pkg_lic.parent.mkdir(parents=True, exist_ok=True)
    bad_pkg_lic.write_text("Apache-2.0\n", encoding="utf-8")
    dry_forbidden_pkg_lic = build_wheel.build_wheel(repo_root=bad_pkg_lic_repo, dry_run=True)
    assert dry_forbidden_pkg_lic["ok"] is False
    assert (
        "ariax_formers/_licenses/LICENSES/THIRD_PARTY_LICENSE_APACHE2.txt"
        in dry_forbidden_pkg_lic["forbidden_license_files"]
    )
    with pytest.raises(ValueError, match="THIRD_PARTY_LICENSE_APACHE2.txt"):
        build_wheel.build_wheel(
            repo_root=bad_pkg_lic_repo,
            libs_dir=libs_dir,
            output_dir=tmp_path / "forbidden_pkg_dist",
            strict_elf=False,
        )

    # 3) Full binary wheel bundles Metadata 2.4 + PyPI README + 5 legal files + bridge _csrc.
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
        for rel in FORBIDDEN_LEGAL_FILES:
            assert f"{dist_info}/licenses/{rel}" not in znames
            assert f"ariax_formers/_licenses/{rel}" not in znames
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


def test_audit_w1_packaging_rejects_misplaced_and_stray_legal_files(tmp_path: Path) -> None:
    libs_dir = tmp_path / "libs"
    libs_dir.mkdir()
    for arch in build_wheel.SUPPORTED_ARCHES:
        (libs_dir / build_wheel.core_so_name(arch)).write_bytes(b"CORE")
    (libs_dir / build_wheel.JAX_FFI_SO_NAME).write_bytes(b"FFI")
    (libs_dir / build_wheel.TORCH_EXT_ABI3_SO_NAME).write_bytes(b"ABI3")

    cases = (
        (
            "csrc/torch_ext/THIRD_PARTY_NOTICE_ANTHROPIC.txt",
            "ariax_formers/_csrc/torch_ext/THIRD_PARTY_NOTICE_ANTHROPIC.txt",
            "NOTICE\n",
            "THIRD_PARTY_NOTICE_ANTHROPIC.txt",
        ),
        (
            "LICENSES/THIRD_PARTY_LICENSE_APACHE2.txt.bak",
            "LICENSES/THIRD_PARTY_LICENSE_APACHE2.txt.bak",
            "Apache-2.0\n",
            "THIRD_PARTY_LICENSE_APACHE2.txt.bak",
        ),
        (
            "LICENSES/.env.private",
            "LICENSES/.env.private",
            "SECRET=1\n",
            ".env.private",
        ),
    )
    for idx, (rel_path, expected_forbidden, body, needle) in enumerate(cases):
        repo = _copy_clean_repo(tmp_path / f"audit_w1_bad_{idx}")
        target = repo / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")

        # Explicit legal allowlist never collects stray/backup/env files.
        collected = {rel for rel, _ in build_wheel.collect_license_entries(repo)}
        assert collected == set(EXPECTED_LEGAL_FILES)

        dry = build_wheel.build_wheel(repo_root=repo, libs_dir=libs_dir, dry_run=True, strict_elf=False)
        assert dry["ok"] is False, rel_path
        assert expected_forbidden in dry["forbidden_license_files"], (expected_forbidden, dry["forbidden_license_files"])
        with pytest.raises(ValueError, match=re.escape(needle)):
            build_wheel.build_wheel(
                repo_root=repo,
                libs_dir=libs_dir,
                output_dir=tmp_path / f"dist_{idx}",
                strict_elf=False,
            )

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                f"from setuptools import build_meta; build_meta.build_wheel({str(tmp_path / f'su_dist_{idx}')!r})",
            ],
            cwd=str(repo),
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0, f"setup.py accepted {rel_path}"
        assert needle in (proc.stderr + proc.stdout), (rel_path, proc.stderr, proc.stdout)

    # release.yml must scan every archive member (not only LICENSES/).
    rel_wf = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "is_forbidden_legal_name(Path(name).name)" in rel_wf
    assert "expected_licenses_dir_files" in rel_wf


def test_readme_link_rewrite_includes_changelog(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import setuptools

    monkeypatch.setattr(setuptools, "setup", lambda **_kw: None)
    spec = importlib.util.spec_from_file_location("afm_setup_link_test", REPO_ROOT / "setup.py")
    assert spec is not None and spec.loader is not None
    setup_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup_mod)

    expected = f"[Changelog](https://github.com/cytokineking/ariax-formers/blob/v{EXPECTED_VERSION}/CHANGELOG.md)"
    assert setup_mod._rewrite_readme_links_for_pypi("[Changelog](CHANGELOG.md)", EXPECTED_VERSION) == expected
    assert build_wheel.rewrite_readme_links_for_pypi("[Changelog](CHANGELOG.md)", EXPECTED_VERSION) == expected
    expected_anchor = f"{expected[:-1]}#110---2026-12-30)"
    assert setup_mod._rewrite_readme_links_for_pypi("[Changelog](./CHANGELOG.md#110---2026-12-30)", EXPECTED_VERSION) == expected_anchor
    assert build_wheel.rewrite_readme_links_for_pypi("[Changelog](./CHANGELOG.md#110---2026-12-30)", EXPECTED_VERSION) == expected_anchor


def test_github_workflows_exist_and_leak_grep_passes() -> None:
    rel_wf = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "ubuntu-latest" in rel_wf
    assert "twine check --strict" in rel_wf
    assert "pypa/gh-action-pypi-publish@release/v1" in rel_wf
    assert "id-token: write" in rel_wf
    assert "softprops/action-gh-release" in rel_wf
    assert "SHA256SUMS" in rel_wf
    assert "cwd=td" in rel_wf
    assert "find_csrc_root()" in rel_wf
    assert "_locate_csrc_dirs()" in rel_wf
    assert '"CHANGELOG.md" in names' in rel_wf
    assert "](CHANGELOG.md)" in rel_wf
    for rel in EXPECTED_METAL_FILES:
        assert f'"{rel}"' in rel_wf, f"Missing Metal/MPS sentinel {rel} in release.yml"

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


def test_claude_harness_settings_and_gitignore_contract() -> None:
    settings_path = REPO_ROOT / ".claude" / "settings.json"
    assert settings_path.is_file(), f"Missing Claude harness settings: {settings_path}"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    permissions = settings.get("permissions")
    assert isinstance(permissions, dict), "Expected object at permissions"
    deny = permissions.get("deny")
    assert isinstance(deny, list), "Expected list at permissions.deny"
    for entry in ("Bash", "Edit", "Write", "Read(csrc/**)", "Read(python/**)"):
        assert entry in deny, f"Missing {entry!r} in .claude/settings.json permissions.deny"
    assert "Read" not in deny, "Bare 'Read' must not be denied (legal docs must remain readable)"
    assert "Read(*)" not in deny, "'Read(*)' must not be denied (legal docs must remain readable)"

    claude_md_path = REPO_ROOT / "CLAUDE.md"
    assert claude_md_path.is_file(), f"Missing CLAUDE.md: {claude_md_path}"
    claude_md = claude_md_path.read_text(encoding="utf-8")
    assert "LicenseRef-AriaxBio-SAL-1.2" in claude_md
    assert "AGENTS.md" in claude_md

    gitignore_lines = [
        ln.strip()
        for ln in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert "**/.claude/*" in gitignore_lines, ".gitignore must keep **/.claude/* ignored"
    assert "!/.claude/settings.json" in gitignore_lines, ".gitignore must un-ignore !/.claude/settings.json"
    assert gitignore_lines.index("**/.claude/*") < gitignore_lines.index("!/.claude/settings.json"), (
        ".gitignore must list **/.claude/* before !/.claude/settings.json"
    )


def test_build_wheel_collectors_reject_scratch_and_binary_artifacts(tmp_path: Path) -> None:
    repo = _copy_clean_repo(tmp_path / "junk_repo")
    junk_names = (
        "libfoo.so.3",
        "scratch.bak",
        "scratch.orig",
        "run.log",
        "kernel.ptx",
        "kernel.cubin",
        "kernel.fatbin",
        "shader.air",
        "shader.metallib",
        ".env",
        ".env.local",
        "drift_report.json",
        "bench.csv",
    )
    for jname in junk_names:
        (repo / "python" / "ariax_formers" / jname).write_text("junk\n", encoding="utf-8")
        (repo / "csrc" / "torch_ext" / jname).write_text("junk\n", encoding="utf-8")

    py_arcs = {arc for arc, _ in build_wheel.collect_python_entries(repo)}
    bridge_arcs = {arc for arc, _ in build_wheel.collect_bridge_csrc_entries(repo)}
    for jname in junk_names:
        assert f"ariax_formers/{jname}" not in py_arcs
        assert f"ariax_formers/_csrc/torch_ext/{jname}" not in bridge_arcs


def test_option_1b_foldjet_mit_notices_and_zero_apache_anthropic() -> None:
    for rel in FORBIDDEN_LEGAL_FILES:
        assert not (REPO_ROOT / rel).exists(), f"Forbidden legacy license file still exists: {rel}"
    for rel_dir in ("csrc/core/third_party", "csrc/core/adapters"):
        assert not (REPO_ROOT / rel_dir).exists(), f"Forbidden legacy directory still exists: {rel_dir}"

    mit_path = REPO_ROOT / "LICENSES" / "THIRD_PARTY_LICENSE_FOLDJET_MIT.txt"
    assert mit_path.is_file(), "LICENSES/THIRD_PARTY_LICENSE_FOLDJET_MIT.txt must exist"
    mit_text = mit_path.read_text(encoding="utf-8")
    assert "MIT License" in mit_text
    assert "Copyright (c) 2026 Sanggeun Park" in mit_text
    assert "anthropic" not in mit_text.lower()
    assert "apache-2.0" not in mit_text.lower()
    assert "apache 2.0" not in mit_text.lower()

    notices = (REPO_ROOT / "LICENSES" / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "LicenseRef-AriaxBio-SAL-1.2" in notices
    assert "THIRD_PARTY_LICENSE_FOLDJET_MIT.txt" in notices
    assert "Copyright (c) 2026 Sanggeun Park" in notices
    assert "AND MIT" in notices
    assert "completely removed" in notices.lower()

    rel_wf = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    for rel in EXPECTED_LEGAL_FILES:
        assert rel in rel_wf, f"release.yml must require legal file {rel}"
    for rel in FORBIDDEN_LEGAL_FILES:
        assert rel in rel_wf, f"release.yml must negatively audit forbidden legacy file {rel}"
    assert set(build_wheel.REQUIRED_LICENSE_FILES) == set(EXPECTED_LEGAL_FILES)
    assert set(build_wheel.FORBIDDEN_LICENSE_FILES) == set(FORBIDDEN_LEGAL_FILES)


def test_shipped_python_has_no_foldjet_references() -> None:
    sources = sorted((REPO_ROOT / "python" / "ariax_formers").rglob("*.py"))
    assert sources, "No packaged Python sources found"
    offenders = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in sources
        if "foldjet" in path.read_text(encoding="utf-8").casefold()
    ]
    assert not offenders, f"Unexpected FoldJet references in shipped Python: {', '.join(offenders)}"


def test_assert_exact_24_foldjet_mit_and_zero_apache_anthropic_headers() -> None:
    and_mit_files: list[str] = []
    apache_or_anthropic: list[str] = []
    and_mit_pat = re.compile(r"\bAND\s+MIT\b")
    apache_spdx_pat = re.compile(r"SPDX-License-Identifier:[^\n]*Apache-2\.0", re.IGNORECASE)
    anthropic_cp_pat = re.compile(r"Copyright[^\n]*Anthropic", re.IGNORECASE)
    for root_rel in ("csrc", "python"):
        base = REPO_ROOT / root_rel
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            rel = p.relative_to(REPO_ROOT).as_posix()
            if and_mit_pat.search(text):
                and_mit_files.append(rel)
            if apache_spdx_pat.search(text) or anthropic_cp_pat.search(text):
                apache_or_anthropic.append(rel)

    assert not apache_or_anthropic, (
        "Unexpected Apache-2.0 SPDX or Anthropic copyright header(s): "
        + ", ".join(apache_or_anthropic)
    )
    assert len(EXPECTED_FOLDJET_MIT_FILES) == 24
    assert sorted(and_mit_files) == sorted(EXPECTED_FOLDJET_MIT_FILES), (
        f"AND MIT file mismatch.\nExtra: {sorted(set(and_mit_files) - set(EXPECTED_FOLDJET_MIT_FILES))}\n"
        f"Missing: {sorted(set(EXPECTED_FOLDJET_MIT_FILES) - set(and_mit_files))}"
    )
    notices = (REPO_ROOT / "LICENSES" / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    for rel in and_mit_files:
        assert rel in notices, f"{rel} carries AND MIT but is not listed in LICENSES/THIRD_PARTY_NOTICES.md"
