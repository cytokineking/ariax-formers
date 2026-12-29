# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Source-tree and installed-wheel path resolution for ``ariax-formers``."""
from __future__ import annotations

from pathlib import Path


def package_root() -> Path:
    """Return the installed ``ariax_formers`` Python package directory."""
    return Path(__file__).resolve().parent.parent


def hook_dir() -> Path:
    """Return the directory holding ``sitecustomize.py`` for ``ariax-accel``."""
    return package_root() / "_hook"


def find_csrc_root() -> Path | None:
    """Return the native C++/CUDA source tree directory if present, else ``None``."""
    bundled = package_root() / "_csrc"
    if bundled.is_dir():
        return bundled
    repo_csrc = package_root().parent.parent / "csrc"
    if repo_csrc.is_dir():
        return repo_csrc
    return None


def csrc_root() -> Path:
    """Resolve the native C++/CUDA source tree.

    Prefers ``ariax_formers/_csrc`` (packaged inside built wheels) and falls back
    to the repository-root ``csrc/`` directory in editable checkouts.
    """
    found = find_csrc_root()
    if found is not None:
        return found
    bundled = package_root() / "_csrc"
    repo_csrc = package_root().parent.parent / "csrc"
    raise FileNotFoundError(
        "Unable to locate native C++/CUDA sources at either "
        f"{bundled} or {repo_csrc}."
    )
