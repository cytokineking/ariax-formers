"""Setuptools build hook bundling repo-root ``csrc/``, ``LICENSE``, ``AGENTS.md``, and ``LICENSES/`` into wheels.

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
    "metal_core/afm_metal_kernels.metal",
    "torch_mps_ext/afm_torch_mps_bridge.mm",
)
_REQUIRED_LICENSE_FILES = (
    "LICENSE",
    "AGENTS.md",
    "LICENSES/THIRD_PARTY_NOTICES.md",
)
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
_REPO_BLOB_FILES = {"LICENSE", "AGENTS.md", "pyproject.toml", "setup.py", "MANIFEST.in", "README.md"}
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
                f"{', '.join(missing_lic)}; ensure MANIFEST.in includes LICENSE, AGENTS.md, and LICENSES/."
            )
        lic_dst = pkg_build_dir / "_licenses"
        for root_doc in ("LICENSE", "AGENTS.md"):
            src = _ROOT / root_doc
            dst = lic_dst / root_doc
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        lic_src = _ROOT / "LICENSES"
        if lic_src.is_dir():
            for src in lic_src.rglob("*"):
                if src.is_file() and src.name != ".DS_Store":
                    rel = src.relative_to(lic_src)
                    dst = lic_dst / "LICENSES" / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)


setup(
    cmdclass={"build_py": _BuildPyWithCsrc},
    long_description=_pypi_long_description(),
    long_description_content_type="text/markdown",
)
