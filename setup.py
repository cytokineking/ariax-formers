# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Setuptools build hook bundling repo-root ``csrc/``, ``LICENSE``, ``AGENTS.md``, ``CLAUDE.md``, and ``LICENSES/`` into wheels.

Keeps ``csrc/`` at repository root for C++/CUDA developers while producing
self-contained wheels with ``ariax_formers/_csrc/`` for on-demand per-arch JIT.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

_ROOT = Path(__file__).resolve().parent
_GITHUB_REPO = "cytokineking/ariax-formers"
_CSRC_EXTS = {
    ".c",
    ".cc",
    ".cpp",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".inc",
    ".metal",
    ".mm",
    ".ver",
    ".txt",
    ".md",
}
_REQUIRED_CSRC_FILES = (
    "core/abi/afm_pairformer_abi.h",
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
_REQUIRED_LICENSE_FILES = (
    "LICENSE",
    "AGENTS.md",
    "CLAUDE.md",
    "LICENSES/THIRD_PARTY_NOTICES.md",
    "LICENSES/THIRD_PARTY_LICENSE_FOLDJET_MIT.txt",
)
_FORBIDDEN_LICENSE_FILES = (
    "LICENSES/THIRD_PARTY_LICENSE_APACHE2.txt",
    "LICENSES/THIRD_PARTY_NOTICE_ANTHROPIC.txt",
)
_FORBIDDEN_LICENSE_BASENAMES = frozenset(Path(p).name for p in _FORBIDDEN_LICENSE_FILES)


def _is_forbidden_license_name(name: str) -> bool:
    low = name.lower()
    return any(
        low == bad.lower() or low.startswith(bad.lower() + ".")
        for bad in _FORBIDDEN_LICENSE_BASENAMES
    )
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
_REPO_BLOB_FILES = {"LICENSE", "AGENTS.md", "CLAUDE.md", "CONTRIBUTING.md", "CHANGELOG.md", "pyproject.toml", "setup.py", "MANIFEST.in", "README.md"}
_MD_LINK_TARGET_RE = re.compile(r"(\]\()([^)\s]+)(\))")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def _project_version() -> str:
    pyproject = _ROOT / "pyproject.toml"
    raw = pyproject.read_text(encoding="utf-8")
    try:
        import tomllib
    except ModuleNotFoundError:
        m = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', raw)
        if not m:
            raise RuntimeError(f"Could not determine [project].version from {pyproject}")
        return m.group(1)
    data = tomllib.loads(raw)
    version = data.get("project", {}).get("version")
    if not isinstance(version, str) or not version.strip():
        raise RuntimeError(f"Missing [project].version in {pyproject}")
    return version.strip()


def _rewrite_readme_links_for_pypi(readme_text: str, version: str) -> str:
    """Rewrite repo-relative Markdown links/images to immutable ``v{version}`` GitHub URLs."""
    raw_base = f"https://raw.githubusercontent.com/{_GITHUB_REPO}/v{version}/"
    blob_base = f"https://github.com/{_GITHUB_REPO}/blob/v{version}/"

    def _replace(match: re.Match[str]) -> str:
        prefix, target, suffix = match.group(1), match.group(2), match.group(3)
        if target.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)
        path_part, hash_sep, frag = target.partition("#")
        rel = path_part
        while rel.startswith("./"):
            rel = rel[2:]
        if not rel or rel.startswith("/"):
            return match.group(0)
        anchor = f"{hash_sep}{frag}" if hash_sep else ""
        if rel.startswith("docs/assets/") and Path(rel).suffix.lower() in _IMAGE_EXTS:
            return f"{prefix}{raw_base}{rel}{anchor}{suffix}"
        if rel.startswith(("docs/", "LICENSES/")) or rel in _REPO_BLOB_FILES:
            return f"{prefix}{blob_base}{rel}{anchor}{suffix}"
        return match.group(0)

    out_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in readme_text.splitlines(keepends=True):
        m_fence = _FENCE_RE.match(line)
        if m_fence:
            marker = m_fence.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            out_lines.append(line)
            continue
        out_lines.append(line if in_fence else _MD_LINK_TARGET_RE.sub(_replace, line))
    return "".join(out_lines)


def _pypi_long_description() -> str:
    readme_path = _ROOT / "README.md"
    if not readme_path.is_file():
        raise RuntimeError(f"Required README.md missing at {readme_path}")
    return _rewrite_readme_links_for_pypi(
        readme_path.read_text(encoding="utf-8"),
        _project_version(),
    )


class _BuildPyWithCsrc(_build_py):
    def run(self) -> None:
        super().run()
        if self.editable_mode:
            return
        pkg_build_dir = Path(self.build_lib) / "ariax_formers"
        csrc_src = _ROOT / "csrc"
        missing_csrc = [
            rel for rel in _REQUIRED_CSRC_FILES if not (csrc_src / rel).is_file()
        ]
        if missing_csrc:
            raise RuntimeError(
                f"Required native source file(s) missing under {csrc_src}: "
                f"{', '.join(missing_csrc)}; ensure MANIFEST.in includes csrc/ in source distributions."
            )
        csrc_dst = pkg_build_dir / "_csrc"
        for src in csrc_src.rglob("*"):
            if src.is_file() and src.suffix in _CSRC_EXTS:
                rel = src.relative_to(csrc_src)
                dst = csrc_dst / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

        missing_lic = [
            rel for rel in _REQUIRED_LICENSE_FILES if not (_ROOT / rel).is_file()
        ]
        if missing_lic:
            raise RuntimeError(
                f"Required legal/license file(s) missing at repository root: "
                f"{', '.join(missing_lic)}; ensure MANIFEST.in includes LICENSE, AGENTS.md, CLAUDE.md, and LICENSES/."
            )
        forbidden_found: set[str] = {
            rel for rel in _FORBIDDEN_LICENSE_FILES if (_ROOT / rel).exists()
        }
        lic_src = _ROOT / "LICENSES"
        pkg_src = _ROOT / "python"
        for scan_root in (csrc_src, pkg_src, lic_src):
            if not scan_root.is_dir():
                continue
            for src in scan_root.rglob("*"):
                if not src.is_file():
                    continue
                if _is_forbidden_license_name(src.name):
                    forbidden_found.add(src.relative_to(_ROOT).as_posix())
                elif scan_root == lic_src:
                    rel_posix = src.relative_to(_ROOT).as_posix()
                    if src.name == ".DS_Store":
                        continue
                    if (
                        src.name == ".env"
                        or src.name.startswith(".env.")
                        or src.suffix.lower() in {".bak", ".orig"}
                        or rel_posix not in _REQUIRED_LICENSE_FILES
                    ):
                        forbidden_found.add(rel_posix)
        if forbidden_found:
            raise RuntimeError(
                f"Forbidden legacy third-party license/notice file(s) present: "
                f"{', '.join(sorted(forbidden_found))}"
            )
        lic_dst = pkg_build_dir / "_licenses"
        for rel in _REQUIRED_LICENSE_FILES:
            src = _ROOT / rel
            dst = lic_dst / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


setup(
    cmdclass={"build_py": _BuildPyWithCsrc},
    long_description=_pypi_long_description(),
    long_description_content_type="text/markdown",
)
