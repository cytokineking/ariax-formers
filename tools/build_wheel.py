#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-compile PEP 427 multi-arch wheel assembler for ``ariax-formers``.

Packages:
  - Python sources under ``python/ariax_formers/``
  - Prebuilt multi-arch pure C-ABI core DSOs:
      ``libariax_formers_core_sm{80,86,89,90a,120a}.so.3``
      (stable semantic SONAME matching ``AFM_CORE_API_VERSION = 3``,
      ``$ORIGIN`` RPATH, zero Torch/Python deps, zero absolute build paths)
  - Thin header-only XLA FFI bridge: ``libariax_formers_jax_ffi.so``
  - True PyTorch stable ABI3 bridge (optional, Torch 2.10+):
      ``libariax_formers_torch_ext_stable_abi3.so``
      (ELF-audited to FORBID ``libtorch_python.so`` and ``libpython3.*.so``)
  - Honest ABI-qualified PyTorch bridge(s) (1 or multiple Torch versions):
      ``libariax_formers_torch_ext_torch{short_ver}_{abi_tag}.so``
      with explicit ``torch_version``, ``torch_abi_tag``, ``python_abi``,
      and ``cuda_major`` metadata in ``_lib/manifest.json``.

Produces ``ariax_formers-<ver>-cp312-cp312-manylinux_2_28_x86_64.whl`` with
deterministic ZIP timestamps/ordering, SHA-256 ``RECORD``, embedded ELF audit
manifest (``ariax_formers/_lib/manifest.json``), and ``--dry-run`` inspection.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Reading pyproject.toml requires stdlib 'tomllib' (Python 3.11+) "
            "or 'tomli' on Python 3.10 ('pip install tomli')."
        ) from exc
from typing import Sequence
import zipfile

SUPPORTED_ARCHES: tuple[str, ...] = ("sm80", "sm86", "sm89", "sm90a", "sm120a")
CORE_SONAME_MAJOR = 3
JAX_FFI_SO_NAME = "libariax_formers_jax_ffi.so"
TORCH_EXT_STABLE_ABI3_SO_NAME = "libariax_formers_torch_ext_stable_abi3.so"
# Deprecated legacy strict-ABI3 alias slot (NEVER allowed to link libtorch_python.so
# or libpython3.*.so). Honest pybind11 builds MUST use torch_bridge_so_name().
TORCH_EXT_ABI3_SO_NAME = "libariax_formers_torch_ext_abi3.so"
_HONEST_TORCH_BRIDGE_RE = re.compile(
    r"^libariax_formers_torch_ext_torch([0-9]+(?:_[0-9]+)*)_([A-Za-z0-9_.-]+)\.so$"
)
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_VERSIONED_LIBPYTHON_RE = re.compile(r"^libpython\d")
_STABLE_ABI3_FORBIDDEN_NEEDED = (
    "libtorch_python",
    "libpython",
)

DEFAULT_PYTHON_TAG = "cp312"
DEFAULT_ABI_TAG = "cp312"
DEFAULT_PLATFORM_TAG = "manylinux_2_28_x86_64"

GITHUB_REPO = "cytokineking/ariax-formers"
REQUIRED_LICENSE_FILES: tuple[str, ...] = (
    "LICENSE",
    "AGENTS.md",
    "CLAUDE.md",
    "LICENSES/THIRD_PARTY_NOTICES.md",
    "LICENSES/THIRD_PARTY_LICENSE_FOLDJET_MIT.txt",
)
FORBIDDEN_LICENSE_FILES: tuple[str, ...] = (
    "LICENSES/THIRD_PARTY_LICENSE_APACHE2.txt",
    "LICENSES/THIRD_PARTY_NOTICE_ANTHROPIC.txt",
)
_FORBIDDEN_LICENSE_BASENAMES = frozenset(Path(p).name for p in FORBIDDEN_LICENSE_FILES)


def _is_forbidden_license_name(name: str) -> bool:
    low = name.lower()
    return any(
        low == bad.lower() or low.startswith(bad.lower() + ".")
        for bad in _FORBIDDEN_LICENSE_BASENAMES
    )
_BRIDGE_CSRC_DIRS: tuple[str, ...] = (
    "csrc/torch_ext",
    "csrc/core/abi",
)
_BRIDGE_CSRC_FILES: tuple[str, ...] = (
    "csrc/core/kernels/common/ecosystem_ext.cuh",
)
_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"})
_REPO_BLOB_FILES = frozenset({"LICENSE", "AGENTS.md", "CLAUDE.md", "CONTRIBUTING.md", "CHANGELOG.md", "pyproject.toml", "setup.py", "MANIFEST.in", "README.md"})
_MD_LINK_TARGET_RE = re.compile(r"(\]\()([^)\s]+)(\))")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")

_FIXED_ZIP_DATE = (2026, 1, 1, 0, 0, 0)
_EXCLUDED_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_PYTHON_ALLOWED_SUFFIXES = frozenset({".py", ".pyi"})
_PYTHON_ALLOWED_NAMES = frozenset({"py.typed"})
_BRIDGE_CSRC_ALLOWED_SUFFIXES = frozenset({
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
})
_EXCLUDED_SUFFIXES = frozenset({
    ".pyc",
    ".pyo",
    ".pyd",
    ".lock",
    ".o",
    ".so",
    ".dylib",
    ".bak",
    ".orig",
    ".log",
    ".ptx",
    ".cubin",
    ".fatbin",
    ".air",
    ".metallib",
    ".csv",
    ".json",
    ".env",
})
_LEAKED_PATH_PATTERNS = (
    re.compile(rb"/Users/[A-Za-z0-9_.\-]+"),
    re.compile(rb"/home/[A-Za-z0-9_.\-]+"),
    re.compile(rb"/private/var/folders/[A-Za-z0-9_.\-/]+"),
    re.compile(rb"/tmp/build[A-Za-z0-9_.\-/]*"),
)
_CORE_FORBIDDEN_NEEDED = frozenset({
    "libtorch.so",
    "libtorch_cpu.so",
    "libtorch_cuda.so",
    "libc10.so",
    "libpython",
    "libjax",
    "libcuda.so.1",
})


@dataclass(frozen=True)
class BinaryArtifactSpec:
    """Expected prebuilt native shared library inside ``ariax_formers/_lib/``."""

    filename: str
    expected_soname: str
    kind: str  # "core" | "jax_ffi" | "torch_ext_stable_abi3" | "torch_ext"
    arch_tag: str | None = None
    require_origin_rpath: bool = True
    optional: bool = False
    abi_stable: bool = False
    legacy_alias: bool = False
    torch_version: str | None = None
    short_torch_ver: str | None = None
    torch_abi_tag: str | None = None
    python_abi: str | None = None
    cuda_major: str | None = None
    abi_version: int | None = None


@dataclass(frozen=True)
class ElfAuditResult:
    """Result of ELF SONAME, RPATH, DT_NEEDED, and leaked-path hygiene checks."""

    path: str
    filename: str
    is_elf: bool
    soname: str | None
    rpath: str | None
    needed: tuple[str, ...]
    leaked_paths: tuple[str, ...]
    tool_used: str
    ok: bool
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def core_so_name(arch_tag: str, major: int = CORE_SONAME_MAJOR) -> str:
    if arch_tag not in SUPPORTED_ARCHES:
        raise ValueError(f"Unsupported arch tag {arch_tag!r}; expected one of {SUPPORTED_ARCHES}")
    return f"libariax_formers_core_{arch_tag}.so.{int(major)}"


def jax_ffi_so_name(arch_tag: str | None = None) -> str:
    if arch_tag is None:
        return JAX_FFI_SO_NAME
    if arch_tag not in SUPPORTED_ARCHES:
        raise ValueError(f"Unsupported arch tag {arch_tag!r}; expected one of {SUPPORTED_ARCHES}")
    return f"libariax_formers_jax_ffi_{arch_tag}.so"


def torch_bridge_so_name(short_torch_ver: str, abi_tag: str, *, arch_tag: str | None = None) -> str:
    """Return honest ABI-qualified filename for a version-coupled PyTorch bridge.

    When *abi_tag* contains runtime metadata delimiters such as ``:``, ``|``, or
    ``+``, derives a deterministic filename-safe ``abi_<sha256[:16]>`` slug while
    callers preserve the full exact ``torch_abi_tag`` inside ``manifest.json``.
    """
    s_ver = str(short_torch_ver).strip().replace(".", "_")
    s_abi = str(abi_tag).strip()
    if not s_ver or not re.fullmatch(r"[0-9]+(?:_[0-9]+)*", s_ver):
        raise ValueError(f"Invalid short_torch_ver {short_torch_ver!r}")
    if not s_abi or any(ch in s_abi for ch in ("/", "\\", "\x00")) or ".." in s_abi:
        raise ValueError(f"Invalid abi_tag {abi_tag!r}")
    if not _SAFE_TOKEN_RE.fullmatch(s_abi):
        digest = hashlib.sha256(s_abi.encode("utf-8")).hexdigest()[:16]
        s_abi = f"abi_{digest}"
    if arch_tag is not None:
        if arch_tag not in SUPPORTED_ARCHES:
            raise ValueError(f"Unsupported arch tag {arch_tag!r}; expected one of {SUPPORTED_ARCHES}")
        return f"libariax_formers_torch_ext_torch{s_ver}_{s_abi}_{arch_tag}.so"
    return f"libariax_formers_torch_ext_torch{s_ver}_{s_abi}.so"


def parse_torch_bridge_filename(filename: str) -> tuple[str, str] | None:
    """Parse ``(short_torch_ver, abi_tag)`` from an honest torch bridge filename."""
    m = _HONEST_TORCH_BRIDGE_RE.match(filename)
    if not m:
        return None
    return m.group(1), m.group(2)


def _normalize_sidecar_fields(sc: dict[str, object]) -> dict[str, object]:
    """Normalize torch/build.py sidecar keys (torch_ver/python_tag/cuda_ver/arch) to wheel schema."""
    out = dict(sc)
    if "arch_tag" not in out and out.get("arch"):
        out["arch_tag"] = str(out["arch"])
    if "torch_version" not in out and out.get("torch_ver"):
        out["torch_version"] = str(out["torch_ver"])
    if "python_abi" not in out and out.get("python_tag"):
        py_tag = str(out["python_tag"]).strip()
        out["python_abi"] = ("cp" + py_tag.replace(".", "")) if "." in py_tag else py_tag
    if "cuda_major" not in out and out.get("cuda_ver"):
        cver = str(out["cuda_ver"]).strip().lower()
        out["cuda_major"] = "cpu" if cver in ("", "none", "cpu") else cver.split(".", 1)[0]
    return out


def _normalize_torch_bridge_entry(entry: dict[str, object]) -> BinaryArtifactSpec:
    entry = _normalize_sidecar_fields(entry)
    arch_raw = entry.get("arch_tag")
    arch_tag: str | None = str(arch_raw).strip() if arch_raw not in (None, "") else None
    if arch_tag is not None and arch_tag not in SUPPORTED_ARCHES:
        raise ValueError(f"Unsupported arch tag {arch_tag!r}; expected one of {SUPPORTED_ARCHES}")

    fn_raw = entry.get("filename")
    if isinstance(fn_raw, str) and fn_raw.strip():
        fn = Path(fn_raw).name
        if fn != fn_raw.strip():
            raise ValueError(f"Torch bridge filename must not contain path separators: {fn_raw!r}")
        if fn in (TORCH_EXT_ABI3_SO_NAME, TORCH_EXT_STABLE_ABI3_SO_NAME):
            raise ValueError(
                f"Version-coupled PyTorch bridge must NOT be labeled {fn!r}; "
                "use torch_bridge_so_name(short_torch_ver, abi_tag)."
            )
        parsed = parse_torch_bridge_filename(fn)
    else:
        short_raw = str(entry.get("short_torch_ver") or entry.get("torch_version") or "").split("+", 1)[0]
        abi_raw = str(entry.get("torch_abi_tag") or "").strip()
        fn = torch_bridge_so_name(short_raw, abi_raw, arch_tag=arch_tag)
        parsed = parse_torch_bridge_filename(fn)

    if parsed is None:
        raise ValueError(
            f"Honest PyTorch bridge filename {fn!r} must match "
            "'libariax_formers_torch_ext_torch<short_ver>_<abi_tag>[_<arch>].so'."
        )
    short_ver, file_abi_tag = parsed
    if arch_tag is None:
        for cand_arch in SUPPORTED_ARCHES:
            if file_abi_tag.endswith(f"_{cand_arch}"):
                arch_tag = cand_arch
                break
    clean_file_abi_tag = (
        file_abi_tag[: -(len(arch_tag) + 1)]
        if arch_tag is not None and file_abi_tag.endswith(f"_{arch_tag}")
        else file_abi_tag
    )
    torch_version = str(entry.get("torch_version") or short_ver.replace("_", "."))
    torch_abi_tag = str(entry.get("torch_abi_tag") or clean_file_abi_tag)
    python_abi = str(entry["python_abi"]) if entry.get("python_abi") is not None else None
    cuda_major = str(entry["cuda_major"]) if entry.get("cuda_major") is not None else None
    abi_version = int(entry["abi_version"]) if entry.get("abi_version") is not None else 1
    return BinaryArtifactSpec(
        filename=fn,
        expected_soname=fn,
        kind="torch_ext",
        arch_tag=arch_tag,
        require_origin_rpath=True,
        optional=False,
        abi_stable=False,
        legacy_alias=False,
        torch_version=torch_version,
        short_torch_ver=short_ver,
        torch_abi_tag=torch_abi_tag,
        python_abi=python_abi,
        cuda_major=cuda_major,
        abi_version=abi_version,
    )


def expected_binary_specs(
    arches: Sequence[str] = SUPPORTED_ARCHES,
    *,
    include_stable_abi3: bool = True,
    include_legacy_abi3: bool = True,
    torch_bridges: Sequence[dict[str, object]] = (),
    per_arch_jax_ffi: bool = False,
) -> list[BinaryArtifactSpec]:
    specs = [
        BinaryArtifactSpec(
            filename=core_so_name(arch),
            expected_soname=core_so_name(arch),
            kind="core",
            arch_tag=arch,
            require_origin_rpath=True,
        )
        for arch in arches
    ]
    if per_arch_jax_ffi:
        for arch in arches:
            jname = jax_ffi_so_name(arch)
            specs.append(
                BinaryArtifactSpec(
                    filename=jname,
                    expected_soname=jname,
                    kind="jax_ffi",
                    arch_tag=arch,
                    require_origin_rpath=True,
                )
            )
    else:
        specs.append(
            BinaryArtifactSpec(
                filename=JAX_FFI_SO_NAME,
                expected_soname=JAX_FFI_SO_NAME,
                kind="jax_ffi",
                arch_tag=arches[0] if len(arches) == 1 else None,
                require_origin_rpath=True,
            )
        )
    if include_stable_abi3:
        specs.append(
            BinaryArtifactSpec(
                filename=TORCH_EXT_STABLE_ABI3_SO_NAME,
                expected_soname=TORCH_EXT_STABLE_ABI3_SO_NAME,
                kind="torch_ext_stable_abi3",
                require_origin_rpath=True,
                optional=True,
                abi_stable=True,
                abi_version=1,
            )
        )
    seen_torch: set[str] = set()
    for bridge in torch_bridges:
        bspec = _normalize_torch_bridge_entry(dict(bridge))
        if bspec.filename not in seen_torch:
            seen_torch.add(bspec.filename)
            specs.append(bspec)
    if include_legacy_abi3:
        specs.append(
            BinaryArtifactSpec(
                filename=TORCH_EXT_ABI3_SO_NAME,
                expected_soname=TORCH_EXT_ABI3_SO_NAME,
                kind="torch_ext",
                require_origin_rpath=True,
                optional=bool(torch_bridges),
                abi_stable=True,
                legacy_alias=True,
                abi_version=1,
            )
        )
    return specs


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def load_project_metadata(repo_root: Path) -> dict[str, object]:
    pyproject = repo_root / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = data.get("project")
    if not isinstance(project, dict):
        raise ValueError(f"Missing [project] table in {pyproject}")
    return project


def wheel_filename(
    name: str,
    version: str,
    python_tag: str = DEFAULT_PYTHON_TAG,
    abi_tag: str = DEFAULT_ABI_TAG,
    platform_tag: str = DEFAULT_PLATFORM_TAG,
) -> str:
    dist = normalize_dist_name(name)
    return f"{dist}-{version}-{python_tag}-{abi_tag}-{platform_tag}.whl"


def _append_extra_marker(dep: str, extra: str) -> str:
    """Combine a PEP 508 dependency string with an ``extra == "..."`` marker cleanly."""
    if ";" in dep:
        req_part, marker_part = dep.split(";", 1)
        return f'{req_part.strip()}; ({marker_part.strip()}) and extra == "{extra}"'
    return f'{dep.strip()}; extra == "{extra}"'


def rewrite_readme_links_for_pypi(readme_text: str, version: str) -> str:
    """Rewrite repo-relative Markdown links/images to immutable ``v{version}`` GitHub URLs."""
    raw_base = f"https://raw.githubusercontent.com/{GITHUB_REPO}/v{version}/"
    blob_base = f"https://github.com/{GITHUB_REPO}/blob/v{version}/"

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


def _load_pypi_readme(repo_root: Path, version: str) -> str | None:
    readme_path = repo_root / "README.md"
    if not readme_path.is_file():
        return None
    return rewrite_readme_links_for_pypi(readme_path.read_text(encoding="utf-8"), version)


def render_metadata_txt(
    project: dict[str, object],
    *,
    version_override: str | None = None,
    license_files: Sequence[str] = (),
    readme_text: str | None = None,
) -> str:
    name = str(project["name"])
    version = str(version_override or project["version"])
    summary = str(project.get("description", "")).replace("\n", " ").strip()
    requires_python = str(project.get("requires-python", ">=3.10"))
    license_info = project.get("license")
    license_str = (
        str(license_info.get("text", "")) if isinstance(license_info, dict) else str(license_info or "")
    )
    lines = [
        "Metadata-Version: 2.4",
        f"Name: {name}",
        f"Version: {version}",
        f"Summary: {summary}",
        f"Requires-Python: {requires_python}",
    ]
    if license_str:
        lines.append(f"License-Expression: {license_str}")
    for rel in sorted(dict.fromkeys(str(f) for f in license_files)):
        lines.append(f"License-File: {rel}")
    authors = project.get("authors")
    if isinstance(authors, list) and authors:
        first = authors[0]
        if isinstance(first, dict):
            if first.get("name"):
                lines.append(f"Author: {first['name']}")
            if first.get("email"):
                lines.append(f"Author-email: {first['email']}")
    urls = project.get("urls")
    if isinstance(urls, dict):
        for label, url in urls.items():
            lines.append(f"Project-URL: {label}, {url}")
    keywords = project.get("keywords")
    if isinstance(keywords, list) and keywords:
        lines.append(f"Keywords: {','.join(str(k) for k in keywords)}")
    for clf in project.get("classifiers") or []:
        lines.append(f"Classifier: {clf}")
    for dep in project.get("dependencies") or []:
        lines.append(f"Requires-Dist: {dep}")
    opt_deps = project.get("optional-dependencies")
    if isinstance(opt_deps, dict):
        for extra in sorted(opt_deps):
            lines.append(f"Provides-Extra: {extra}")
            for dep in opt_deps[extra]:
                lines.append(f"Requires-Dist: {_append_extra_marker(str(dep), str(extra))}")
    if readme_text is not None:
        lines.append("Description-Content-Type: text/markdown")
        return "\n".join(lines) + "\n\n" + readme_text.rstrip("\n") + "\n"
    return "\n".join(lines) + "\n"


def render_wheel_txt(
    python_tag: str = DEFAULT_PYTHON_TAG,
    abi_tag: str = DEFAULT_ABI_TAG,
    platform_tag: str = DEFAULT_PLATFORM_TAG,
) -> str:
    return (
        "Wheel-Version: 1.0\n"
        "Generator: ariax_formers/tools/build_wheel.py\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {python_tag}-{abi_tag}-{platform_tag}\n"
    )


def render_entry_points_txt(project: dict[str, object]) -> str:
    scripts = project.get("scripts")
    if not isinstance(scripts, dict) or not scripts:
        return ""
    lines = ["[console_scripts]"]
    for key in sorted(scripts):
        lines.append(f"{key} = {scripts[key]}")
    return "\n".join(lines) + "\n"


def _sha256_record_digest(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _scan_leaked_paths(data: bytes) -> tuple[str, ...]:
    hits: list[str] = []
    seen: set[str] = set()
    for pat in _LEAKED_PATH_PATTERNS:
        for match in pat.findall(data):
            text = match.decode("utf-8", errors="replace")
            if text not in seen:
                seen.add(text)
                hits.append(text)
    return tuple(sorted(hits))


def _is_elf_bytes(data: bytes) -> bool:
    return len(data) >= 4 and data[:4] == b"\x7fELF"


def _parse_elf64_dynamic_minimal(data: bytes) -> tuple[str | None, str | None, tuple[str, ...]]:
    """Minimal stdlib ELF64 PT_DYNAMIC parser (fallback when ``readelf`` is absent)."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2:
        return None, None, ()
    endian = "<" if data[5] == 1 else ">"
    e_phoff = struct.unpack_from(endian + "Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from(endian + "HH", data, 54)
    if e_phoff == 0 or e_phentsize < 56:
        return None, None, ()

    load_segments: list[tuple[int, int, int]] = []
    dyn_off = dyn_size = 0
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        if off + 56 > len(data):
            break
        p_type, _p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, _p_memsz, _p_align = (
            struct.unpack_from(endian + "IIQQQQQQ", data, off)
        )
        if p_type == 1:  # PT_LOAD
            load_segments.append((p_vaddr, p_offset, p_filesz))
        elif p_type == 2:  # PT_DYNAMIC
            dyn_off, dyn_size = p_offset, p_filesz

    if dyn_off == 0 or dyn_off + dyn_size > len(data):
        return None, None, ()

    def _vaddr_to_off(va: int) -> int | None:
        for base_va, base_off, fsz in load_segments:
            if base_va <= va < base_va + fsz:
                return base_off + (va - base_va)
        return None

    dyn_entries: list[tuple[int, int]] = []
    strtab_va = None
    for off in range(dyn_off, dyn_off + dyn_size, 16):
        if off + 16 > len(data):
            break
        d_tag, d_val = struct.unpack_from(endian + "qQ", data, off)
        if d_tag == 0:
            break
        dyn_entries.append((d_tag, d_val))
        if d_tag == 5:  # DT_STRTAB
            strtab_va = d_val

    if strtab_va is None:
        return None, None, ()
    strtab_off = _vaddr_to_off(strtab_va)
    if strtab_off is None:
        return None, None, ()

    def _read_cstr(idx: int) -> str:
        start = strtab_off + idx
        if start < 0 or start >= len(data):
            return ""
        end = data.find(b"\x00", start)
        if end == -1:
            end = len(data)
        return data[start:end].decode("utf-8", errors="replace")

    soname: str | None = None
    rpath: str | None = None
    needed: list[str] = []
    for d_tag, d_val in dyn_entries:
        if d_tag == 14:  # DT_SONAME
            soname = _read_cstr(int(d_val))
        elif d_tag in (15, 29):  # DT_RPATH / DT_RUNPATH
            rpath = _read_cstr(int(d_val))
        elif d_tag == 1:  # DT_NEEDED
            needed.append(_read_cstr(int(d_val)))
    return soname, rpath, tuple(needed)


def _read_elf_metadata(path: Path, raw_data: bytes) -> tuple[str | None, str | None, tuple[str, ...], str]:
    readelf = shutil.which("readelf")
    patchelf = shutil.which("patchelf")
    if readelf:
        res = subprocess.run([readelf, "-d", str(path)], capture_output=True, text=True)
        if res.returncode == 0:
            soname = None
            rpath = None
            needed: list[str] = []
            for line in res.stdout.splitlines():
                m_soname = re.search(r"\(SONAME\).*\[([^\]]+)\]", line)
                if m_soname:
                    soname = m_soname.group(1)
                m_rpath = re.search(r"\((?:RPATH|RUNPATH)\).*\[([^\]]+)\]", line)
                if m_rpath:
                    rpath = m_rpath.group(1)
                m_needed = re.search(r"\(NEEDED\).*\[([^\]]+)\]", line)
                if m_needed:
                    needed.append(m_needed.group(1))
            return soname, rpath, tuple(needed), "readelf"
    if patchelf:
        s_res = subprocess.run([patchelf, "--print-soname", str(path)], capture_output=True, text=True)
        r_res = subprocess.run([patchelf, "--print-rpath", str(path)], capture_output=True, text=True)
        n_res = subprocess.run([patchelf, "--print-needed", str(path)], capture_output=True, text=True)
        if s_res.returncode == 0 or r_res.returncode == 0:
            soname = s_res.stdout.strip() or None
            rpath = r_res.stdout.strip() or None
            needed = tuple(ln.strip() for ln in n_res.stdout.splitlines() if ln.strip())
            return soname, rpath, needed, "patchelf"
    soname, rpath, needed = _parse_elf64_dynamic_minimal(raw_data)
    return soname, rpath, needed, "stdlib-elf64"


def audit_elf_hygiene(
    path: Path,
    spec: BinaryArtifactSpec,
    *,
    strict_elf: bool = True,
) -> ElfAuditResult:
    """Validate SONAME, ``$ORIGIN`` RPATH, ``DT_NEEDED``, and absolute-path leakage."""
    raw = path.read_bytes()
    is_elf = _is_elf_bytes(raw)
    leaked = _scan_leaked_paths(raw)
    issues: list[str] = []

    soname: str | None = None
    rpath: str | None = None
    needed: tuple[str, ...] = ()
    tool_used = "bytes-scan"

    if not raw:
        issues.append(f"{path.name} is empty (0 bytes)")
    elif is_elf:
        soname, rpath, needed, tool_used = _read_elf_metadata(path, raw)
        if soname != spec.expected_soname:
            issues.append(f"SONAME mismatch: got {soname!r}, expected {spec.expected_soname!r}")
        if spec.require_origin_rpath:
            if not rpath or "$ORIGIN" not in rpath:
                issues.append(f"RPATH/RUNPATH must contain '$ORIGIN', got {rpath!r}")
        if rpath:
            for part in rpath.split(":"):
                if part.startswith("/") and not part.startswith("$ORIGIN"):
                    issues.append(f"Absolute path in RPATH/RUNPATH: {part!r}")
        is_strict_abi3 = (
            spec.kind == "torch_ext_stable_abi3"
            or spec.abi_stable
            or spec.filename.endswith("_abi3.so")
        )
        for dep in needed:
            if dep.startswith("/"):
                issues.append(f"Absolute path in DT_NEEDED: {dep!r}")
            if spec.kind == "core":
                for bad in _CORE_FORBIDDEN_NEEDED:
                    if dep == bad or dep.startswith(bad):
                        issues.append(f"Forbidden DT_NEEDED in core DSO: {dep!r}")
            elif dep.startswith("libariax_formers_core_"):
                if not re.fullmatch(r"libariax_formers_core_[a-z0-9]+\.so\.\d+", dep):
                    issues.append(
                        f"Non-canonical core DT_NEEDED in {spec.filename}: {dep!r} "
                        "(stage & normalize core SONAME before linking bridge)"
                    )
                elif spec.arch_tag is not None and dep != core_so_name(spec.arch_tag):
                    issues.append(
                        f"Core DT_NEEDED arch mismatch in {spec.filename}: got {dep!r}, "
                        f"expected {core_so_name(spec.arch_tag)!r}"
                    )
            if is_strict_abi3:
                low_dep = Path(dep).name.lower()
                if any(low_dep.startswith(bad) for bad in _STABLE_ABI3_FORBIDDEN_NEEDED) or _VERSIONED_LIBPYTHON_RE.match(low_dep):
                    issues.append(
                        f"Forbidden version-coupled DT_NEEDED in ABI3 bridge {spec.filename}: {dep!r} "
                        "(use torch/csrc/stable without libtorch_python/libpython, or package honestly as "
                        "libariax_formers_torch_ext_torch<ver>_<abi>.so)"
                    )
    elif strict_elf:
        issues.append(f"{path.name} is not an ELF binary")

    if leaked:
        issues.append(f"Leaked build path(s): {', '.join(leaked)}")

    return ElfAuditResult(
        path=path.name,
        filename=spec.filename,
        is_elf=is_elf,
        soname=soname,
        rpath=rpath,
        needed=needed,
        leaked_paths=leaked,
        tool_used=tool_used,
        ok=(len(issues) == 0),
        issues=tuple(issues),
    )


def fix_elf_with_patchelf(path: Path, spec: BinaryArtifactSpec) -> None:
    """Normalize ELF SONAME and ``$ORIGIN`` RPATH using ``patchelf`` (Linux builds)."""
    patchelf = shutil.which("patchelf")
    if not patchelf:
        raise RuntimeError("patchelf not found on PATH; cannot run --fix-elf")
    subprocess.run([patchelf, "--set-soname", spec.expected_soname, str(path)], check=True)
    if spec.require_origin_rpath:
        subprocess.run([patchelf, "--set-rpath", "$ORIGIN", str(path)], check=True)


def _is_forbidden_artifact_name(path: Path) -> bool:
    name = path.name
    return (
        name == ".DS_Store"
        or name == ".env"
        or name.startswith(".env.")
        or ".so." in name
        or path.suffix.lower() in _EXCLUDED_SUFFIXES
    )


def collect_python_entries(repo_root: Path) -> list[tuple[str, Path]]:
    """Collect deterministic ``(arcname, src_path)`` pairs from ``python/ariax_formers``."""
    pkg_src = repo_root / "python" / "ariax_formers"
    if not pkg_src.is_dir():
        raise FileNotFoundError(f"Package directory not found: {pkg_src}")
    entries: list[tuple[str, Path]] = []
    for p in sorted(pkg_src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(repo_root / "python")
        if any(part in _EXCLUDED_DIR_NAMES for part in rel.parts):
            continue
        if _is_forbidden_artifact_name(p):
            continue
        if p.suffix.lower() not in _PYTHON_ALLOWED_SUFFIXES and p.name not in _PYTHON_ALLOWED_NAMES:
            continue
        entries.append((rel.as_posix(), p))
    return entries


def collect_bridge_csrc_entries(repo_root: Path) -> list[tuple[str, Path]]:
    """Collect thin C++ bridge sources bundled into ``ariax_formers/_csrc/`` for nvcc-free JIT."""
    csrc_root = repo_root / "csrc"
    entries: dict[str, Path] = {}
    for rel_dir in _BRIDGE_CSRC_DIRS:
        base = repo_root / rel_dir
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(csrc_root)
            if any(part in _EXCLUDED_DIR_NAMES for part in rel.parts):
                continue
            if _is_forbidden_artifact_name(p) or p.suffix.lower() not in _BRIDGE_CSRC_ALLOWED_SUFFIXES:
                continue
            entries[f"ariax_formers/_csrc/{rel.as_posix()}"] = p
    for rel_file in _BRIDGE_CSRC_FILES:
        p = repo_root / rel_file
        if p.is_file() and not _is_forbidden_artifact_name(p) and p.suffix.lower() in _BRIDGE_CSRC_ALLOWED_SUFFIXES:
            rel = p.relative_to(csrc_root)
            entries[f"ariax_formers/_csrc/{rel.as_posix()}"] = p
    return sorted(entries.items())


def collect_license_entries(repo_root: Path) -> list[tuple[str, Path]]:
    """Collect ``(rel_arcname, src_path)`` strictly for ``REQUIRED_LICENSE_FILES``."""
    entries: list[tuple[str, Path]] = []
    for rel in REQUIRED_LICENSE_FILES:
        path = repo_root / rel
        if path.is_file():
            entries.append((rel, path))
    return entries


def _discover_torch_bridges(
    libs_dir: Path | None,
    explicit_bridges: Sequence[dict[str, object]] | None,
) -> list[dict[str, object]]:
    by_name: dict[str, dict[str, object]] = {}
    for raw in explicit_bridges or ():
        item = dict(raw)
        spec = _normalize_torch_bridge_entry(item)
        item["filename"] = spec.filename
        by_name[spec.filename] = item
    if libs_dir is not None and libs_dir.is_dir():
        for p in sorted(libs_dir.glob("libariax_formers_torch_ext_torch*.so")):
            if not p.is_file() or parse_torch_bridge_filename(p.name) is None:
                continue
            entry = dict(by_name.get(p.name, {"filename": p.name}))
            sidecar = p.with_suffix(".manifest.json")
            if sidecar.is_file():
                try:
                    sc = json.loads(sidecar.read_text(encoding="utf-8"))
                    if isinstance(sc, dict):
                        sc_norm = _normalize_sidecar_fields(sc)
                        for key in ("torch_version", "short_torch_ver", "torch_abi_tag", "python_abi", "cuda_major", "arch_tag", "abi_version"):
                            if key in sc_norm and key not in entry and sc_norm[key] is not None:
                                entry[key] = sc_norm[key]
                except (OSError, ValueError, TypeError):
                    pass
            by_name[p.name] = entry
    return [by_name[k] for k in sorted(by_name)]


def build_wheel(
    *,
    repo_root: Path | None = None,
    libs_dir: Path | None = None,
    output_dir: Path | None = None,
    arches: Sequence[str] = SUPPORTED_ARCHES,
    version_override: str | None = None,
    python_tag: str = DEFAULT_PYTHON_TAG,
    abi_tag: str = DEFAULT_ABI_TAG,
    platform_tag: str = DEFAULT_PLATFORM_TAG,
    dry_run: bool = False,
    allow_partial: bool = False,
    fix_elf: bool = False,
    strict_elf: bool = True,
    torch_bridges: Sequence[dict[str, object]] | None = None,
    include_stable_abi3: bool = True,
    include_legacy_abi3: bool = True,
    per_arch_jax_ffi: bool | None = None,
) -> dict[str, object]:
    """Assemble (or dry-run plan) a PEP 427 zero-compile multi-arch wheel."""
    root = repo_root or _repo_root()
    project = load_project_metadata(root)
    name = str(project["name"])
    version = str(version_override or project["version"])
    dist_info = f"{normalize_dist_name(name)}-{version}.dist-info"
    whl_name = wheel_filename(name, version, python_tag, abi_tag, platform_tag)
    out_dir = output_dir or (root / "dist")
    whl_path = out_dir / whl_name

    discovered_bridges = _discover_torch_bridges(libs_dir, torch_bridges)
    has_stable_in_dir = bool(
        libs_dir is not None and (libs_dir / TORCH_EXT_STABLE_ABI3_SO_NAME).is_file()
    )
    has_legacy_in_dir = bool(
        libs_dir is not None and (libs_dir / TORCH_EXT_ABI3_SO_NAME).is_file()
    )
    # Stop requiring the deprecated legacy alias once any honest Torch bridge or
    # true stable_abi3 artifact is supplied.
    eff_include_legacy = include_legacy_abi3 and (
        has_legacy_in_dir or (not discovered_bridges and not has_stable_in_dir)
    )

    py_entries = collect_python_entries(root)
    bridge_csrc_entries = collect_bridge_csrc_entries(root)
    license_entries = collect_license_entries(root)
    lic_rel_set = {rel for rel, _ in license_entries}
    missing_lics = [req for req in REQUIRED_LICENSE_FILES if req not in lic_rel_set]
    licenses_dir = root / "LICENSES"
    lic_dir_bad: set[str] = set()
    if licenses_dir.is_dir():
        for p in licenses_dir.rglob("*"):
            if not p.is_file() or p.name == ".DS_Store":
                continue
            rel_posix = p.relative_to(root).as_posix()
            if (
                _is_forbidden_license_name(p.name)
                or _is_forbidden_artifact_name(p)
                or rel_posix not in REQUIRED_LICENSE_FILES
            ):
                lic_dir_bad.add(rel_posix)
    pkg_lic_dir = root / "python" / "ariax_formers" / "_licenses"
    pkg_lic_rels = (
        {
            p.relative_to(root / "python").as_posix()
            for p in pkg_lic_dir.rglob("*")
            if p.is_file()
        }
        if pkg_lic_dir.is_dir()
        else set()
    )
    all_member_rels = (
        lic_rel_set
        | {arcname for arcname, _ in py_entries}
        | {arcname for arcname, _ in bridge_csrc_entries}
        | pkg_lic_rels
    )
    forbidden_lics = sorted(
        {
            rel
            for rel in all_member_rels
            if rel in FORBIDDEN_LICENSE_FILES or _is_forbidden_license_name(Path(rel).name)
        }
        | lic_dir_bad
        | {bad for bad in FORBIDDEN_LICENSE_FILES if (root / bad).exists()}
    )
    eff_per_arch_jax_ffi = (
        bool(per_arch_jax_ffi)
        if per_arch_jax_ffi is not None
        else bool(
            libs_dir is not None
            and any((libs_dir / jax_ffi_so_name(a)).is_file() for a in arches)
        )
    )
    specs = expected_binary_specs(
        arches,
        include_stable_abi3=include_stable_abi3,
        include_legacy_abi3=eff_include_legacy,
        torch_bridges=discovered_bridges,
        per_arch_jax_ffi=eff_per_arch_jax_ffi,
    )
    bin_statuses: list[dict[str, object]] = []
    present_bins: list[tuple[BinaryArtifactSpec, Path, ElfAuditResult | None]] = []
    missing_bins: list[str] = []
    hygiene_failures: list[str] = []

    for spec in specs:
        candidate = (libs_dir / spec.filename) if libs_dir is not None else None
        exists = candidate is not None and candidate.is_file()
        audit: ElfAuditResult | None = None
        if exists and candidate is not None:
            if fix_elf and not dry_run:
                fix_elf_with_patchelf(candidate, spec)
            audit = audit_elf_hygiene(candidate, spec, strict_elf=strict_elf)
            if not audit.ok:
                hygiene_failures.append(f"{spec.filename}: {'; '.join(audit.issues)}")
            present_bins.append((spec, candidate, audit))
        elif not spec.optional:
            missing_bins.append(spec.filename)
        row: dict[str, object] = {
            "filename": spec.filename,
            "arcname": f"ariax_formers/_lib/{spec.filename}",
            "kind": spec.kind,
            "arch_tag": spec.arch_tag,
            "expected_soname": spec.expected_soname,
            "optional": spec.optional,
            "abi_stable": spec.abi_stable,
            "legacy_alias": spec.legacy_alias,
            "present": exists,
            "source_path": candidate.name if exists and candidate is not None else None,
            "audit": audit.to_dict() if audit is not None else None,
        }
        if spec.abi_version is not None:
            row["abi_version"] = spec.abi_version
        for field in ("torch_version", "short_torch_ver", "torch_abi_tag", "python_abi", "cuda_major"):
            val = getattr(spec, field)
            if val is not None:
                row[field] = val
        bin_statuses.append(row)

    readme_text = _load_pypi_readme(root, version)
    metadata_txt = render_metadata_txt(
        project,
        version_override=version_override,
        license_files=[rel for rel, _ in license_entries],
        readme_text=readme_text,
    )
    wheel_txt = render_wheel_txt(python_tag, abi_tag, platform_tag)
    entry_points_txt = render_entry_points_txt(project)

    torch_bridge_summaries = [
        {
            k: s[k]
            for k in (
                "filename",
                "kind",
                "arch_tag",
                "abi_stable",
                "legacy_alias",
                "abi_version",
                "torch_version",
                "short_torch_ver",
                "torch_abi_tag",
                "python_abi",
                "cuda_major",
                "present",
            )
            if k in s
        }
        for s in bin_statuses
        if s["kind"] in ("torch_ext", "torch_ext_stable_abi3")
    ]

    manifest: dict[str, object] = {
        "schema": "ariax_formers.wheel_manifest.v1",
        "name": name,
        "version": version,
        "wheel_filename": whl_name,
        "wheel_path": str(whl_path),
        "dist_info": dist_info,
        "tags": f"{python_tag}-{abi_tag}-{platform_tag}",
        "arches": list(arches),
        "dry_run": dry_run,
        "python_file_count": len(py_entries),
        "bridge_csrc_file_count": len(bridge_csrc_entries),
        "license_files": [f"{dist_info}/licenses/{rel}" for rel, _ in license_entries],
        "missing_license_files": missing_lics,
        "forbidden_license_files": forbidden_lics,
        "binaries": bin_statuses,
        "torch_bridges": torch_bridge_summaries,
        "missing_binaries": missing_bins,
        "hygiene_failures": hygiene_failures,
        "ok": (
            len(hygiene_failures) == 0
            and len(missing_lics) == 0
            and len(forbidden_lics) == 0
            and (allow_partial or len(missing_bins) == 0)
            and (dry_run or len(present_bins) > 0)
        ),
    }

    if dry_run:
        return manifest
    if missing_bins and not allow_partial:
        raise FileNotFoundError(
            f"Missing required prebuilt libraries in {libs_dir}: {', '.join(missing_bins)}"
        )
    if not present_bins:
        raise FileNotFoundError(
            f"No prebuilt libraries found in {libs_dir}; refusing to assemble an empty native wheel."
        )
    if hygiene_failures:
        raise ValueError("ELF hygiene audit failed: " + " | ".join(hygiene_failures))
    if missing_lics:
        raise FileNotFoundError(
            f"Missing required license/notice files in repository root: {', '.join(missing_lics)}"
        )
    if forbidden_lics:
        raise ValueError(
            f"Forbidden legacy third-party license/notice file(s) present: {', '.join(forbidden_lics)}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    archive_blobs: dict[str, bytes] = {}
    for arcname, src in py_entries:
        archive_blobs[arcname] = src.read_bytes()
    for arcname, src in bridge_csrc_entries:
        archive_blobs[arcname] = src.read_bytes()
    for spec, src, _audit in present_bins:
        archive_blobs[f"ariax_formers/_lib/{spec.filename}"] = src.read_bytes()

    def _portable_audit_dict(audit_obj: object, filename: str) -> dict[str, object] | None:
        if not isinstance(audit_obj, dict):
            return None
        sanitized = dict(audit_obj)
        sanitized["path"] = f"ariax_formers/_lib/{filename}"
        return sanitized

    def _portable_bin_entry(s: dict[str, object]) -> dict[str, object]:
        entry: dict[str, object] = {
            "filename": s["filename"],
            "expected_soname": s["expected_soname"],
            "kind": s["kind"],
            "arch_tag": s["arch_tag"],
            "sha256": hashlib.sha256(
                archive_blobs[f"ariax_formers/_lib/{s['filename']}"]
            ).hexdigest(),
            "audit": _portable_audit_dict(s["audit"], str(s["filename"])),
        }
        for key in (
            "abi_stable",
            "legacy_alias",
            "abi_version",
            "torch_version",
            "short_torch_ver",
            "torch_abi_tag",
            "python_abi",
            "cuda_major",
        ):
            if key in s:
                entry[key] = s[key]
        return entry

    manifest_entries = [_portable_bin_entry(s) for s in bin_statuses if s["present"]]
    archive_blobs["ariax_formers/_lib/manifest.json"] = (
        json.dumps(
            {
                "schema": manifest["schema"],
                "name": name,
                "version": version,
                "arches": list(arches),
                "torch_bridges": [e for e in torch_bridge_summaries if e["present"]],
                "binaries": manifest_entries,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    for rel, src in license_entries:
        data = src.read_bytes()
        archive_blobs[f"{dist_info}/licenses/{rel}"] = data
        archive_blobs[f"ariax_formers/_licenses/{rel}"] = data
    archive_blobs[f"{dist_info}/METADATA"] = metadata_txt.encode("utf-8")
    archive_blobs[f"{dist_info}/WHEEL"] = wheel_txt.encode("utf-8")
    if entry_points_txt:
        archive_blobs[f"{dist_info}/entry_points.txt"] = entry_points_txt.encode("utf-8")

    record_path = f"{dist_info}/RECORD"
    record_lines: list[str] = []
    for arcname in sorted(archive_blobs):
        payload = archive_blobs[arcname]
        record_lines.append(f"{arcname},{_sha256_record_digest(payload)},{len(payload)}")
    record_lines.append(f"{record_path},,")
    archive_blobs[record_path] = ("\n".join(record_lines) + "\n").encode("utf-8")

    tmp_whl = whl_path.with_suffix(".whl.tmp")
    with zipfile.ZipFile(tmp_whl, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname in sorted(archive_blobs):
            zi = zipfile.ZipInfo(filename=arcname, date_time=_FIXED_ZIP_DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if arcname.endswith(".so") or ".so." in arcname else 0o644) << 16
            zf.writestr(zi, archive_blobs[arcname])
    tmp_whl.replace(whl_path)
    manifest["sha256"] = hashlib.sha256(whl_path.read_bytes()).hexdigest()
    manifest["size_bytes"] = whl_path.stat().st_size
    manifest["entry_count"] = len(archive_blobs)
    return manifest


def _parse_torch_bridge_arg(raw: str) -> dict[str, object]:
    text = raw.strip()
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("--torch-bridge JSON must be an object")
        return parsed
    parts = text.split(":")
    if len(parts) not in (3, 4, 5):
        raise ValueError(
            "--torch-bridge expects JSON or 'filename:torch_version:torch_abi_tag[:python_abi[:cuda_major]]'"
        )
    out: dict[str, object] = {
        "filename": parts[0],
        "torch_version": parts[1],
        "torch_abi_tag": parts[2],
    }
    if len(parts) >= 4 and parts[3]:
        out["python_abi"] = parts[3]
    if len(parts) >= 5 and parts[4]:
        out["cuda_major"] = parts[4]
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Assemble a zero-compile multi-arch PEP 427 wheel for ariax-formers."
    )
    p.add_argument("--libs-dir", type=Path, default=None, help="Directory holding prebuilt .so binaries.")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory for the .whl file.")
    p.add_argument(
        "--arches",
        nargs="+",
        default=list(SUPPORTED_ARCHES),
        choices=list(SUPPORTED_ARCHES),
        help="Target SM architectures to include.",
    )
    p.add_argument(
        "--torch-bridge",
        action="append",
        default=[],
        help="Honest ABI-qualified torch bridge JSON or 'file:torch_ver:abi_tag[:py_abi[:cuda_major]]' (repeatable).",
    )
    p.add_argument("--no-stable-abi3", action="store_true", help="Omit optional torch/csrc/stable ABI3 bridge slot.")
    p.add_argument("--no-legacy-abi3", action="store_true", help="Omit deprecated libariax_formers_torch_ext_abi3.so slot.")
    p.add_argument(
        "--per-arch-jax-ffi",
        action="store_true",
        default=None,
        help="Require one architecture-qualified libariax_formers_jax_ffi_<arch>.so per arch (auto-enabled if present in --libs-dir).",
    )
    p.add_argument("--version", default=None, help="Optional PEP 440 version override.")
    p.add_argument("--python-tag", default=DEFAULT_PYTHON_TAG)
    p.add_argument("--abi-tag", default=DEFAULT_ABI_TAG)
    p.add_argument("--platform-tag", default=DEFAULT_PLATFORM_TAG)
    p.add_argument("--dry-run", action="store_true", help="Inspect wheel manifest without writing archive.")
    p.add_argument("--allow-partial", action="store_true", help="Allow building without all arch binaries.")
    p.add_argument("--fix-elf", action="store_true", help="Normalize SONAME and $ORIGIN RPATH via patchelf.")
    p.add_argument("--json", action="store_true", help="Emit JSON manifest to stdout.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        bridges = [_parse_torch_bridge_arg(raw) for raw in (args.torch_bridge or ())]
        manifest = build_wheel(
            libs_dir=args.libs_dir,
            output_dir=args.output_dir,
            arches=tuple(args.arches),
            version_override=args.version,
            python_tag=args.python_tag,
            abi_tag=args.abi_tag,
            platform_tag=args.platform_tag,
            dry_run=bool(args.dry_run),
            allow_partial=bool(args.allow_partial),
            fix_elf=bool(args.fix_elf),
            torch_bridges=bridges,
            include_stable_abi3=not bool(args.no_stable_abi3),
            include_legacy_abi3=not bool(args.no_legacy_abi3),
            per_arch_jax_ffi=args.per_arch_jax_ffi,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        mode = "DRY-RUN" if manifest["dry_run"] else "BUILT"
        print(f"[{mode}] {manifest['wheel_filename']} ({manifest['tags']})")
        print(f"  python files : {manifest['python_file_count']}")
        print(f"  binaries     : {len(manifest['binaries'])} expected, {len(manifest['missing_binaries'])} missing")
        if manifest["missing_binaries"]:
            print(f"  missing      : {', '.join(manifest['missing_binaries'])}")
        if manifest["hygiene_failures"]:
            print(f"  hygiene FAIL : {' | '.join(manifest['hygiene_failures'])}")
        if manifest.get("forbidden_license_files"):
            print(f"  forbidden lic: {', '.join(manifest['forbidden_license_files'])}")
    return 0 if manifest["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
