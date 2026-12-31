# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Source-free binary-wheel discovery and SHA-256 verification shared by JAX and Torch bridges."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any

CORE_API_VERSION = 3
LIB_DIR = Path(__file__).resolve().parents[1] / "_lib"


@lru_cache(maxsize=32)
def _digest(path: Path, identity: tuple[int, ...]) -> str:
    # Large core DSOs should be hashed only once per file identity.
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    """Return cached lowercase SHA-256 hex digest for *path* keyed by stat identity."""
    st = path.stat()
    return _digest(path, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))


def wheel_entries(base: Path, arch: str) -> list[dict[str, Any]]:
    """Return validated wheel-manifest binary entries matching *arch*."""
    try:
        data = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict) or data.get("schema") != "ariax_formers.wheel_manifest.v1":
        return []
    arches = data.get("arches")
    entries = data.get("binaries")
    if not isinstance(arches, list) or arch not in arches or not isinstance(entries, list):
        return []
    return [e for e in entries if isinstance(e, dict)]


def verified_binary(base: Path, entry: dict[str, Any], name: str) -> Path | None:
    """Return ``base / name`` iff manifest filename, expected SONAME, and SHA-256 all match."""
    if Path(name).name != name or entry.get("filename") != name:
        return None
    if entry.get("expected_soname", name) != name:
        return None
    path = base / name
    digest = entry.get("sha256")
    try:
        if isinstance(digest, str) and path.is_file() and file_sha256(path) == digest.lower():
            return path
    except OSError:
        pass
    return None
