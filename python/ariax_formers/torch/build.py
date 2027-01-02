# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Build, digest, discovery, and RTLD_LOCAL loader for ``libariax_formers_torch_ext``.

Links solely against ``libariax_formers_core_{arch}_{digest}.so`` via ``$ORIGIN``
(``@loader_path`` on macOS) with hidden visibility, ``--exclude-libs,ALL``, and
``csrc/torch_ext/afm_torch.ver``. Contains zero CUDA kernel compilation logic.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import fcntl
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Iterator

from ariax_formers.core import env as _afm_env
from ariax_formers.core.env import cache_root
from ariax_formers.core.paths import csrc_root, find_csrc_root


# Self-contained Wave 14 IPA & Sparse-Edge core source and CUDA flag declarations.
# (jax/build.py auto-discovers engine/*.cpp and kernels/common/*_tu.cu with -DTC2_HAS_CUDA=1.)
W14_CORE_HOST_SOURCES: tuple[str, ...] = (
    "core/engine/ipa_engine.cpp",
    "core/engine/sparse_edge_engine.cpp",
)
W14_CORE_CUDA_SOURCES: tuple[str, ...] = (
    "core/kernels/common/ipa_generic_tu.cu",
    "core/kernels/common/sparse_edge_tu.cu",
)
W14_CORE_CUDA_DEFINES: tuple[str, ...] = (
    "-DAFM_IPA_HAS_CUDA=1",
    "-DAFM_EDGE_HAS_CUDA=1",
)
W14_SUPPORTED_CUDA_ARCHS: tuple[str, ...] = (
    "sm80",
    "sm86",
    "sm89",
    "sm90a",
    "sm120a",
)

W16_CORE_HOST_SOURCES: tuple[str, ...] = (
    "core/core/afm_pf_grad_api.cpp",
    "core/engine/pf_grad_v1.cpp",
    "core/core/afm_w8_api.cpp",
    "core/engine/w8_v1.cpp",
)
W16_CORE_CUDA_SOURCES: tuple[str, ...] = (
    "core/kernels/common/msa_diff_atom_bwd_tu.cu",
    "core/kernels/common/w8a16_dequant_gemm_tu.cu",
    "core/kernels/common/ecosystem_ext_tu.cu",
)
W16_SM90A_ONLY_CUDA_SOURCES: tuple[str, ...] = (
    "core/kernels/sm90a/pf_wide_diff_sm90a_tu.cu",
)
W16_CORE_CUDA_DEFINES: tuple[str, ...] = (
    "-DAFM_ECO_HAS_CUDA=1",
)


def w16_core_sources(
    arch_tag: str = "sm80",
    root: Path | None = None,
) -> tuple[list[Path], list[Path]]:
    """Return resolved Wave 16 ``(host_cpp_paths, cuda_cu_paths)`` under ``csrc/``."""
    base = csrc_root() if root is None else Path(root)
    host_paths = [base / rel for rel in W16_CORE_HOST_SOURCES]
    cu_rels = list(W16_CORE_CUDA_SOURCES)
    if arch_tag == "sm90a":
        cu_rels.extend(W16_SM90A_ONLY_CUDA_SOURCES)
    cu_paths = [base / rel for rel in cu_rels]
    return host_paths, cu_paths


def w14_core_sources(root: Path | None = None) -> tuple[list[Path], list[Path]]:
    """Return resolved Wave 14 ``(host_cpp_paths, cuda_cu_paths)`` under ``csrc/``."""
    base = csrc_root() if root is None else Path(root)
    host_paths = [base / rel for rel in W14_CORE_HOST_SOURCES]
    cu_paths = [base / rel for rel in W14_CORE_CUDA_SOURCES]
    return host_paths, cu_paths


def _csrc_paths() -> tuple[Path, Path, Path, Path, Path]:
    root = csrc_root()
    torch_ext_dir = root / "torch_ext"
    core_abi_dir = root / "core" / "abi"
    return (
        root,
        torch_ext_dir,
        core_abi_dir,
        torch_ext_dir / "afm_torch.ver",
        torch_ext_dir / "afm_torch_bridge.cpp",
    )

_LOG = logging.getLogger(__name__)
_LOAD_LOCK = threading.RLock()
_LOADED_CORE_LIBS: dict[str, ctypes.CDLL] = {}
_LOADED_EXT_MODULES: dict[str, Any] = {}
_LAST_LOADED_EXT: Any | None = None
_FATAL_BUILD_FAILURES: dict[tuple[str, str], str] = {}
_FATAL_BUILD_WARNED: set[tuple[str, str]] = set()
_LOADED_PROVENANCE: dict[str, str | None] = {
    "core_so_path": None,
    "core_digest": None,
    "ext_so_path": None,
    "ext_digest": None,
}


def normalize_arch_tag(arch_tag: str | None) -> str | None:
    """Normalize CUDA arch tags (e.g. ``'sm_80'`` -> ``'sm80'``, ``'sm_120'`` -> ``'sm120a'``)."""
    if arch_tag is None:
        return None
    raw = str(arch_tag).strip().lower()
    if not raw:
        return None
    if raw.startswith("sm_"):
        raw = "sm" + raw[3:]
    if raw == "sm90":
        return "sm90a"
    if raw == "sm100":
        return "sm100a"
    if raw == "sm120":
        return "sm120a"
    return raw


def reset_build_failure_cache() -> None:
    """Clear memoized fatal native build failures (primarily for tests)."""
    with _LOAD_LOCK:
        _FATAL_BUILD_FAILURES.clear()
        _FATAL_BUILD_WARNED.clear()


def _classify_fatal_build_error(
    exc: BaseException,
    *,
    stderr_text: str | None = None,
) -> tuple[str, str] | None:
    if stderr_text is not None:
        raw = str(stderr_text)
    elif hasattr(exc, "afm_stderr"):
        raw = str(getattr(exc, "afm_stderr") or "")
    else:
        raw = str(exc)
    low = raw.lower()
    if "nvcc not found" in low:
        return (
            "missing_nvcc",
            "NVIDIA CUDA compiler `nvcc` was not found on PATH or in CUDA_HOME. "
            "Install the NVIDIA CUDA Toolkit (`nvcc`) or run `conda install -c conda-forge 'cuda-nvcc>=12.8'`.",
        )
    if "python.h" in low and ("no such file" in low or "missing" in low):
        return (
            "missing_python_h",
            "Python development headers (`Python.h`) are missing. "
            "Install them (e.g. `apt install python3-dev` or `conda install python`) to build the PyTorch bridge.",
        )
    if (
        "crt/host_defines.h" in low
        or "cuda_runtime.h" in low
        or "cuda_bf16.h" in low
        or "cublas_v2.h" in low
    ) and ("no such file" in low or "not found" in low or "fatal error" in low):
        return (
            "missing_cuda_headers",
            "CUDA development headers (e.g. `crt/host_defines.h` / `cuda_runtime.h`) were not found. "
            "Install them via `conda install -c conda-forge 'cuda-nvcc>=12.8' cuda-cudart-dev libcublas-dev` "
            "or point `CUDA_HOME` at a full CUDA Toolkit.",
        )
    if "bundled _csrc sources not found" in low or find_csrc_root() is None:
        return (
            "missing_csrc",
            "Bundled C++/CUDA sources (`_csrc`) are not available in this installation. "
            "Install a prebuilt `ariax-formers` wheel matching your CUDA and PyTorch ABI.",
        )
    if "no c++20 host compiler" in low:
        return (
            "missing_cxx",
            "No C++20 host compiler (`g++`/`clang++`) was found on PATH. "
            "Install `build-essential` / `g++` (or `clang++`) to build the PyTorch bridge.",
        )
    return None


def _record_fatal_build_failure(arch_tag: str, reason: str, remediation: str) -> None:
    key = (arch_tag, reason)
    should_warn = False
    with _LOAD_LOCK:
        _FATAL_BUILD_FAILURES[key] = remediation
        if key not in _FATAL_BUILD_WARNED:
            _FATAL_BUILD_WARNED.add(key)
            should_warn = True
    if should_warn:
        try:
            sys.stderr.write(
                f"[ariax-formers] Native PyTorch bridge build unavailable for {arch_tag} ({reason}): "
                f"{remediation} Falling back to stock PyTorch.\n"
            )
            sys.stderr.flush()
        except Exception:
            pass


def _has_fatal_build_failure(arch_tag: str) -> bool:
    with _LOAD_LOCK:
        return any(a == arch_tag for a, _r in _FATAL_BUILD_FAILURES)


def _digest_from_so_path(path: Path | None) -> str | None:
    if path is None:
        return None
    stem = path.stem
    if "_" in stem:
        tail = stem.rsplit("_", 1)[-1]
        if len(tail) == 16 and all(c in "0123456789abcdef" for c in tail.lower()):
            return tail.lower()
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:16]


def get_loaded_binary_provenance() -> dict[str, str | None]:
    """Return paths and 16-hex digests of the loaded core and PyTorch extension libraries."""
    with _LOAD_LOCK:
        return dict(_LOADED_PROVENANCE)


def get_loaded_torch_ext() -> Any | None:
    """Return the most recently loaded PyTorch bridge module without triggering load/build."""
    with _LOAD_LOCK:
        return _LAST_LOADED_EXT


def torch_cache_dir(subdir: str = "torch_ext") -> Path:
    """Return content-addressed build cache directory under ``cache_root()``."""
    d = Path(cache_root()) / subdir
    d.mkdir(parents=True, exist_ok=True)
    return d


@contextmanager
def _destination_lock(out_path: Path) -> Iterator[None]:
    lock_path = out_path.with_suffix(out_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def find_host_cxx() -> str:
    """Locate a C++20 host compiler (respecting ``CXX`` env override)."""
    env_cxx = os.environ.get("CXX", "").strip()
    if env_cxx and shutil.which(env_cxx):
        return env_cxx
    cands = ("g++", "clang++", "c++") if sys.platform.startswith("linux") else ("clang++", "g++", "c++")
    for cand in cands:
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("No C++20 host compiler (g++/clang++) found on PATH.")


def _compiler_abi_tag(compiler: str) -> str:
    try:
        out = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=False)
        text = ((out.stdout or "") + "\n" + (out.stderr or "")).strip()
        lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
        return "\n".join(lines) if lines else Path(compiler).name
    except OSError:
        return Path(compiler).name


def get_torch_abi_tag() -> tuple[str, str]:
    """Return ``(short_torch_ver, full_abi_tag)`` for deterministic cache keying."""
    import torch

    ver = str(torch.__version__).split("+", 1)[0]
    short_ver = ver.replace(".", "_")
    cxx11 = getattr(getattr(torch, "_C", None), "_GLIBCXX_USE_CXX11_ABI", "unk")
    cuda_ver = str(getattr(torch.version, "cuda", None) or "cpu")
    full = f"torch:{torch.__version__}|cxx11:{cxx11}|cuda:{cuda_ver}|py:{sys.version_info.major}.{sys.version_info.minor}"
    return short_ver, full


def torch_ext_source_only_digest(
    *,
    arch_tag: str,
    core_digest: str,
    torch_abi_tag: str = "",
    torch_ext_dir: Path | None = None,
    abi_dir: Path | None = None,
) -> str:
    """Pure-Python SHA-256[:16] over ``csrc/torch_ext/*`` + ABI header (zero nvcc/cxx)."""
    root = find_csrc_root()
    if torch_ext_dir is None or abi_dir is None:
        resolved_root, resolved_ext, resolved_abi, _ver, _src = _csrc_paths()
        root = resolved_root
        if torch_ext_dir is None:
            torch_ext_dir = resolved_ext
        if abi_dir is None:
            abi_dir = resolved_abi
    h = hashlib.sha256()
    seen: set[Path] = set()
    files: list[Path] = []
    for pat in ("*.cpp", "*.hpp", "*.h", "*.ver"):
        for p in sorted(torch_ext_dir.rglob(pat)):
            if p.is_file() and p not in seen:
                seen.add(p)
                files.append(p)
    for hdr_name in (
        "afm_pairformer_v2_api.h",
        "afm_pf_grad_v1.h",
        "afm_w8_v1.h",
        "afm_esmc_api.h",
        "afm_mpnn_api.h",
        "afm_ipa_api.h",
        "afm_sparse_edge_api.h",
        "../kernels/common/ecosystem_ext.cuh",
    ):
        hdr_path = (abi_dir / hdr_name).resolve()
        if hdr_path.is_file() and hdr_path not in seen:
            seen.add(hdr_path)
            files.append(hdr_path)
    files.sort(key=lambda p: str(p))
    for p in files:
        try:
            rel = str(p.relative_to(root)) if root is not None else p.name
        except ValueError:
            rel = p.name
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    h.update(
        f"torch_ext_source_only:v1|arch:{arch_tag}|core:{core_digest}|torch:{torch_abi_tag}".encode("utf-8")
    )
    return h.hexdigest()[:16]


def torch_ext_manifest_path(so_path: Path) -> Path:
    """Return sidecar manifest path for a compiled PyTorch extension."""
    return so_path.with_suffix(".manifest.json")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)
        tf.write(data)
    try:
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _parse_torch_abi_components(torch_abi_tag: str) -> dict[str, str]:
    """Parse ``python_tag``, ``torch_ver``, and ``cuda_ver`` from ``torch_abi_tag``."""
    out: dict[str, str] = {}
    for part in str(torch_abi_tag or "").split("|"):
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        if k == "py":
            out["python_tag"] = v
        elif k == "torch":
            out["torch_ver"] = v
        elif k == "cuda":
            out["cuda_ver"] = v
    return out


def _current_env_prefix() -> str:
    try:
        return str(Path(sys.prefix).resolve())
    except OSError:
        return str(sys.prefix)


def write_torch_ext_manifest(
    so_path: Path,
    *,
    arch_tag: str,
    full_digest: str,
    core_digest: str,
    short_torch_ver: str,
    torch_abi_tag: str,
    source_only_digest: str | None = None,
    abi_version: int = 1,
    env_prefix: str | None = None,
) -> Path:
    """Write validated sidecar ``.manifest.json`` alongside ``libariax_formers_torch_ext_*.so``."""
    src_digest = (
        torch_ext_source_only_digest(
            arch_tag=arch_tag,
            core_digest=core_digest,
            torch_abi_tag=torch_abi_tag,
        )
        if source_only_digest is None
        else source_only_digest
    )
    parts = _parse_torch_abi_components(torch_abi_tag)
    eff_env_prefix = _current_env_prefix() if env_prefix is None else str(env_prefix)
    mpath = torch_ext_manifest_path(so_path)
    payload: dict[str, Any] = {
        "kind": "torch_ext",
        "source_only_digest": src_digest,
        "full_digest": full_digest,
        "arch": arch_tag,
        "arch_tag": arch_tag,
        "core_digest": core_digest,
        "short_torch_ver": short_torch_ver,
        "torch_abi_tag": torch_abi_tag,
        "abi_version": int(abi_version),
        "so_filename": so_path.name,
        "env_prefix": eff_env_prefix,
    }
    for key in ("python_tag", "torch_ver", "cuda_ver"):
        if key in parts:
            payload[key] = parts[key]
    if "torch_ver" in parts:
        payload["torch_version"] = parts["torch_ver"]
    if "python_tag" in parts:
        py_tag = str(parts["python_tag"])
        payload["python_abi"] = ("cp" + py_tag.replace(".", "")) if "." in py_tag else py_tag
    if "cuda_ver" in parts:
        payload["cuda_major"] = get_cuda_major_tag(torch_abi_tag)
    _write_json_atomic(mpath, payload)
    return mpath


def _iter_manifest_files(d: Path, stem_glob: str) -> list[Path]:
    cands = sorted(d.glob(f"{stem_glob}.manifest.json"))
    single = d / "manifest.json"
    if single.is_file():
        cands.append(single)
    return cands


def _find_core_via_manifest(
    eff_arch: str,
    dirs: tuple[Path, ...],
) -> tuple[list[tuple[str, Path]], str]:
    from ariax_formers.jax.build import TC2_TRUNK_ABI_VERSION, core_source_only_digest

    expected_src = core_source_only_digest(arch_tag=eff_arch)
    seen_digests: dict[str, Path] = {}
    for d in dirs:
        if not d.is_dir():
            continue
        for mp in _iter_manifest_files(d, f"libariax_formers_core_{eff_arch}_*"):
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            if not isinstance(data, dict):
                continue
            if data.get("kind") not in (None, "core"):
                continue
            if data.get("arch") != eff_arch:
                continue
            if data.get("abi_version") != TC2_TRUNK_ABI_VERSION:
                continue
            if data.get("source_only_digest") != expected_src:
                continue
            so_name = data.get("so_filename")
            full_dig = data.get("full_digest")
            if not isinstance(so_name, str) or not so_name or Path(so_name).name != so_name:
                continue
            if not isinstance(full_dig, str) or not full_dig:
                continue
            cand = d / so_name
            if not cand.is_file() or not so_name.startswith(f"libariax_formers_core_{eff_arch}_"):
                continue
            if _digest_from_so_path(cand) != full_dig.lower():
                continue
            seen_digests.setdefault(full_dig.lower(), cand)
    return list(seen_digests.items()), expected_src


def _find_torch_ext_via_manifest(
    arch_tag: str,
    *,
    core_digest: str,
    short_ver: str,
    torch_abi_tag: str,
    out_dir: Path,
    env_prefix: str | None = None,
) -> Path | None:
    if not out_dir.is_dir():
        return None
    expected_src = torch_ext_source_only_digest(
        arch_tag=arch_tag,
        core_digest=core_digest,
        torch_abi_tag=torch_abi_tag,
    )
    expected_parts = _parse_torch_abi_components(torch_abi_tag)
    eff_env_prefix = _current_env_prefix() if env_prefix is None else str(env_prefix)
    matches: dict[str, tuple[Path, dict[str, Any]]] = {}
    for mp in _iter_manifest_files(out_dir, f"libariax_formers_torch_ext_{arch_tag}_{short_ver}_*"):
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(data, dict):
            continue
        if data.get("kind") not in (None, "torch_ext"):
            continue
        if data.get("arch") != arch_tag:
            continue
        if data.get("abi_version") != 1:
            continue
        if data.get("source_only_digest") != expected_src:
            continue
        if "core_digest" in data and data.get("core_digest") != core_digest:
            continue
        if "torch_abi_tag" in data and data.get("torch_abi_tag") != torch_abi_tag:
            continue
        if any(key in data and key in expected_parts and data.get(key) != expected_parts[key] for key in ("python_tag", "torch_ver", "cuda_ver")):
            continue
        so_name = data.get("so_filename")
        full_dig = data.get("full_digest")
        if not isinstance(so_name, str) or not so_name or Path(so_name).name != so_name:
            continue
        if not isinstance(full_dig, str) or not full_dig:
            continue
        prefix = f"libariax_formers_torch_ext_{arch_tag}_{short_ver}_"
        cand = out_dir / so_name
        if not cand.is_file() or not so_name.startswith(prefix):
            continue
        if _digest_from_so_path(cand) != full_dig.lower():
            continue
        matches.setdefault(full_dig.lower(), (cand, data))
    if len(matches) == 1:
        return next(iter(matches.values()))[0]
    if len(matches) > 1:
        env_matches = [
            cand
            for cand, data in matches.values()
            if data.get("env_prefix") == eff_env_prefix
        ]
        if len(env_matches) == 1:
            return env_matches[0]
        seen_prefixes = [data.get("env_prefix") for _, data in matches.values()]
        distinct_non_empty = all(isinstance(p, str) and p for p in seen_prefixes) and len(set(seen_prefixes)) == len(seen_prefixes)
        if distinct_non_empty and len(env_matches) == 0:
            _LOG.debug(
                "Cached torch ext manifests for %s (source_only_digest=%s) belong to other venvs; falling back to compiler digest.",
                arch_tag,
                expected_src,
            )
            return None
        _LOG.warning(
            "Multiple cached torch ext manifests matched source_only_digest=%s for %s; falling back to compiler digest.",
            expected_src,
            arch_tag,
        )
    return None


def torch_ext_source_digest(
    *,
    arch_tag: str,
    core_digest: str,
    host_cxx_tag: str = "",
    torch_abi_tag: str = "",
    compile_flags: tuple[str, ...] | list[str] = (),
    link_flags: tuple[str, ...] | list[str] = (),
    torch_ext_dir: Path | None = None,
    abi_dir: Path | None = None,
) -> str:
    """Compute SHA-256[:16] over ``csrc/torch_ext/*``, ABI headers, and build tags."""
    root = find_csrc_root()
    if torch_ext_dir is None or abi_dir is None:
        resolved_root, resolved_ext, resolved_abi, _ver, _src = _csrc_paths()
        root = resolved_root
        if torch_ext_dir is None:
            torch_ext_dir = resolved_ext
        if abi_dir is None:
            abi_dir = resolved_abi
    h = hashlib.sha256()
    seen: set[Path] = set()
    files: list[Path] = []
    for pat in ("*.cpp", "*.hpp", "*.h", "*.ver"):
        for p in sorted(torch_ext_dir.rglob(pat)):
            if p.is_file() and p not in seen:
                seen.add(p)
                files.append(p)
    for hdr_name in (
        "afm_pairformer_v2_api.h",
        "afm_pf_grad_v1.h",
        "afm_w8_v1.h",
        "afm_esmc_api.h",
        "afm_mpnn_api.h",
        "afm_ipa_api.h",
        "afm_sparse_edge_api.h",
        "../kernels/common/ecosystem_ext.cuh",
    ):
        hdr_path = (abi_dir / hdr_name).resolve()
        if hdr_path.is_file() and hdr_path not in seen:
            seen.add(hdr_path)
            files.append(hdr_path)
    files.sort(key=lambda p: str(p))
    for p in files:
        try:
            rel = str(p.relative_to(root)) if root is not None else p.name
        except ValueError:
            rel = p.name
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    h.update(
        (
            f"torch_ext_abi:v1|arch:{arch_tag}|core:{core_digest}|cxx:{host_cxx_tag}"
            f"|torch:{torch_abi_tag}|cflags:{' '.join(compile_flags)}|lflags:{' '.join(link_flags)}"
        ).encode("utf-8")
    )
    h.update(b"|iso:hidden,exclude-libs-ALL,ver-script,origin-rpath,rtld-local")
    return h.hexdigest()[:16]


def torch_ext_filename(arch_tag: str, short_torch_ver: str, digest: str) -> str:
    """Return canonical shared-library filename for the PyTorch bridge.

    Always uses ``.so`` so Python's ``ExtensionFileLoader`` loads it cleanly on
    both Linux and macOS (even when linked with ``-dynamiclib`` on Darwin).
    """
    return f"libariax_formers_torch_ext_{arch_tag}_{short_torch_ver}_{digest}.so"


class UnsupportedCudaArchError(RuntimeError):
    """Raised when no supported CUDA architecture (sm80/86/89/90a/100a/120a) is detected."""


_CUDA_CC_MAP: dict[tuple[int, int], tuple[str, int]] = {
    (8, 0): ("sm80", 80),
    (8, 6): ("sm86", 86),
    (8, 9): ("sm89", 89),
    (9, 0): ("sm90a", 90),
    (10, 0): ("sm100a", 100),
    (12, 0): ("sm120a", 120),
}
_ARCH_TAG_TO_CC: dict[str, tuple[int, int]] = {tag: cc for cc, (tag, _aid) in _CUDA_CC_MAP.items()}


_PACKAGED_LIB_DIR = Path(__file__).resolve().parents[1] / "_lib"
_WHEEL_MANIFEST_SCHEMA = "ariax_formers.wheel_manifest.v1"
_PACKAGED_CORE_ABI_MAJOR = 3
_PACKAGED_TORCH_EXT_STABLE_ABI3_NAME = "libariax_formers_torch_ext_stable_abi3.so"
_PACKAGED_TORCH_EXT_ABI3_NAME = "libariax_formers_torch_ext_abi3.so"
TORCH_STABLE_ABI3_MIN_VERSION: tuple[int, int] = (2, 10)
_HONEST_TORCH_EXT_RE = re.compile(
    r"^libariax_formers_torch_ext_torch([0-9]+(?:_[0-9]+)*)_([A-Za-z0-9_.-]+)\.so$"
)


def parse_torch_major_minor(torch_ver: str | None) -> tuple[int, int] | None:
    """Parse ``(major, minor)`` from a PyTorch version string such as ``'2.16.0+cu128'``."""
    if not torch_ver:
        return None
    base = str(torch_ver).strip().split("+", 1)[0]
    m = re.match(r"^(\d+)\.(\d+)", base)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


def is_stable_abi3_eligible(torch_ver: str | None = None) -> bool:
    """Return True when *torch_ver* (or loaded ``torch``) supports ``torch/csrc/stable`` ABI3 (2.10+)."""
    ver = torch_ver
    if ver is None:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            ver = str(getattr(torch_mod, "__version__", "") or "")
    parsed = parse_torch_major_minor(ver)
    if parsed is None:
        return False
    return parsed >= TORCH_STABLE_ABI3_MIN_VERSION


def get_python_abi_tag() -> str:
    """Return CPython ABI tag (e.g. ``'cp312'``)."""
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def get_cuda_major_tag(torch_abi_tag: str | None = None) -> str:
    """Return CUDA major version string (e.g. ``'12'``, ``'13'``) or ``'cpu'``."""
    if torch_abi_tag:
        cuda_ver = _parse_torch_abi_components(torch_abi_tag).get("cuda_ver", "")
    else:
        import torch

        cuda_ver = str(getattr(torch.version, "cuda", None) or "cpu")
    low = cuda_ver.strip().lower()
    if not low or low in ("none", "cpu"):
        return "cpu"
    return low.split(".", 1)[0]


def honest_torch_ext_filename(
    short_torch_ver: str,
    abi_tag: str,
    *,
    arch_tag: str | None = None,
) -> str:
    """Return honest ABI-qualified filename ``libariax_formers_torch_ext_torch{ver}_{abi}[_{arch}].so``.

    When *abi_tag* contains runtime delimiters such as ``:``, ``|``, or ``+``,
    hashes it to a deterministic filename-safe ``abi_<sha256[:16]>`` slug while
    callers keep the full exact ``torch_abi_tag`` in ``manifest.json``.
    """
    s_ver = str(short_torch_ver).strip().replace(".", "_")
    s_abi = str(abi_tag).strip()
    if not s_abi or any(ch in s_abi for ch in ("/", "\\", "\x00")) or ".." in s_abi:
        raise ValueError(f"Invalid abi_tag {abi_tag!r}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", s_abi):
        digest = hashlib.sha256(s_abi.encode("utf-8")).hexdigest()[:16]
        s_abi = f"abi_{digest}"
    if arch_tag is not None:
        norm_arch = normalize_arch_tag(arch_tag) or str(arch_tag).strip()
        return f"libariax_formers_torch_ext_torch{s_ver}_{s_abi}_{norm_arch}.so"
    return f"libariax_formers_torch_ext_torch{s_ver}_{s_abi}.so"


def _packaged_lib_dir() -> Path:
    return _PACKAGED_LIB_DIR


def _verify_file_sha256(path: Path, expected_sha256: Any) -> bool:
    if expected_sha256 is None:
        return True
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        return False
    try:
        actual = hashlib.sha256(path.read_bytes()).hexdigest().lower()
    except OSError:
        return False
    return actual == expected_sha256.lower()


def _find_packaged_wheel_binaries(
    eff_arch: str,
    *,
    short_ver: str | None = None,
    torch_abi_tag: str | None = None,
    python_abi: str | None = None,
    cuda_major: str | None = None,
    torch_version: str | None = None,
    lib_dir: Path | None = None,
    include_stable_abi3: bool = True,
    stable_abi3_only: bool = False,
) -> tuple[Path | None, Path | None]:
    """Resolve and validate wheel-installed ``ariax_formers/_lib/manifest.json``.

    Resolution priority for the PyTorch bridge:
      1. Exact honest ABI-qualified ``libariax_formers_torch_ext_torch<ver>_<abi>.so``
         matching ``(short_torch_ver, torch_abi_tag, python_abi, cuda_major)``.
      2. True ``torch/csrc/stable`` ABI3 ``libariax_formers_torch_ext_stable_abi3.so``
         when PyTorch >= 2.10 (``is_stable_abi3_eligible``).
      3. Legacy ``libariax_formers_torch_ext_abi3.so`` if present and verified.
    """
    eff_arch = normalize_arch_tag(eff_arch) or eff_arch
    base = _packaged_lib_dir() if lib_dir is None else lib_dir
    mpath = base / "manifest.json"
    if not mpath.is_file():
        return None, None
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None, None
    if not isinstance(data, dict):
        return None, None
    if data.get("schema") != _WHEEL_MANIFEST_SCHEMA:
        return None, None
    arches = data.get("arches")
    if isinstance(arches, list) and eff_arch not in arches:
        return None, None
    entries = data.get("binaries")
    if not isinstance(entries, list):
        return None, None

    expected_core_name = f"libariax_formers_core_{eff_arch}.so.{_PACKAGED_CORE_ABI_MAJOR}"
    eff_torch_ver = torch_version
    if eff_torch_ver is None and torch_abi_tag:
        eff_torch_ver = _parse_torch_abi_components(torch_abi_tag).get("torch_ver")
    eff_cuda_major = cuda_major
    if eff_cuda_major is None and torch_abi_tag:
        eff_cuda_major = get_cuda_major_tag(torch_abi_tag)
    eff_py_abi = python_abi
    if eff_py_abi is None and torch_abi_tag:
        py_tag = _parse_torch_abi_components(torch_abi_tag).get("python_tag")
        if py_tag and "." in py_tag:
            eff_py_abi = "cp" + py_tag.replace(".", "")

    core_path: Path | None = None
    exact_ext_arch: Path | None = None
    exact_ext_generic: Path | None = None
    stable_ext: Path | None = None
    legacy_ext: Path | None = None

    def _entry_core_dep_ok(ent: dict[str, Any]) -> bool:
        audit = ent.get("audit")
        if isinstance(audit, dict):
            for dep in audit.get("needed", ()):
                if isinstance(dep, str) and dep.startswith("libariax_formers_core_") and dep != expected_core_name:
                    return False
        return True

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        kind = entry.get("kind")
        fn = entry.get("filename")
        if not isinstance(fn, str) or not fn or Path(fn).name != fn:
            continue
        expected_soname = entry.get("expected_soname")
        if expected_soname is not None and expected_soname != fn:
            continue
        cand = base / fn
        if not cand.is_file():
            continue
        if kind == "core":
            if entry.get("arch_tag") != eff_arch or fn != expected_core_name:
                continue
            if not _verify_file_sha256(cand, entry.get("sha256")):
                continue
            core_path = cand
        elif kind == "torch_ext_stable_abi3" and fn == _PACKAGED_TORCH_EXT_STABLE_ABI3_NAME:
            if entry.get("arch_tag") not in (None, eff_arch) or not _entry_core_dep_ok(entry):
                continue
            if "abi_version" in entry and entry["abi_version"] not in (None, 1):
                continue
            if eff_torch_ver is not None and not is_stable_abi3_eligible(eff_torch_ver):
                continue
            if not _verify_file_sha256(cand, entry.get("sha256")):
                continue
            stable_ext = cand
        elif kind == "torch_ext":
            if entry.get("arch_tag") not in (None, eff_arch) or not _entry_core_dep_ok(entry):
                continue
            if "abi_version" in entry and entry["abi_version"] not in (None, 1):
                continue
            if not _verify_file_sha256(cand, entry.get("sha256")):
                continue
            if _HONEST_TORCH_EXT_RE.match(fn):
                if short_ver is not None and "short_torch_ver" in entry and entry["short_torch_ver"] != short_ver:
                    continue
                if torch_abi_tag is not None and "torch_abi_tag" in entry and entry["torch_abi_tag"] != torch_abi_tag:
                    continue
                if eff_py_abi is not None and "python_abi" in entry and entry["python_abi"] != eff_py_abi:
                    continue
                if eff_cuda_major is not None and "cuda_major" in entry and str(entry["cuda_major"]) != str(eff_cuda_major):
                    continue
                # If caller specifies short_ver/torch_abi_tag, require exact match fields when present.
                if short_ver is not None and entry.get("short_torch_ver") is None:
                    parsed = _HONEST_TORCH_EXT_RE.match(fn)
                    if parsed is None or parsed.group(1) != short_ver:
                        continue
                if entry.get("arch_tag") == eff_arch:
                    exact_ext_arch = cand
                else:
                    exact_ext_generic = cand
            elif fn == _PACKAGED_TORCH_EXT_ABI3_NAME:
                if short_ver is not None and "short_torch_ver" in entry and entry["short_torch_ver"] != short_ver:
                    continue
                if torch_abi_tag is not None and "torch_abi_tag" in entry and entry["torch_abi_tag"] != torch_abi_tag:
                    continue
                if eff_py_abi is not None and "python_abi" in entry and entry["python_abi"] != eff_py_abi:
                    continue
                if eff_cuda_major is not None and "cuda_major" in entry and str(entry["cuda_major"]) != str(eff_cuda_major):
                    continue
                legacy_ext = cand

    if stable_abi3_only:
        return core_path, stable_ext
    ext_path = exact_ext_arch or exact_ext_generic or (stable_ext if include_stable_abi3 else None) or legacy_ext
    return core_path, ext_path


def load_torch_stable_abi3(
    *,
    arch_tag: str | None = None,
    lib_dir: Path | None = None,
) -> Any | None:
    """Explicitly load the raw-pointer ``libariax_formers_torch_ext_stable_abi3.so`` bridge.

    Kept separate from :func:`load_torch_ext` because this ABI3 module does not
    export the version-coupled ``afm_torch_has_cuda()`` / tensor operator surface.
    """
    target_arch = normalize_arch_tag(arch_tag) or detect_cuda_arch_tag()
    if target_arch is None:
        return None
    _short_ver, torch_abi_tag = get_torch_abi_tag()
    torch_ver_str = _parse_torch_abi_components(torch_abi_tag).get("torch_ver")
    if not is_stable_abi3_eligible(torch_ver_str):
        return None
    core_path, ext_path = _find_packaged_wheel_binaries(
        target_arch,
        torch_abi_tag=torch_abi_tag,
        torch_version=torch_ver_str,
        lib_dir=lib_dir,
        include_stable_abi3=True,
        stable_abi3_only=True,
    )
    if ext_path is None or ext_path.name != _PACKAGED_TORCH_EXT_STABLE_ABI3_NAME or not ext_path.is_file():
        return None
    rtld_local = getattr(ctypes, "RTLD_LOCAL", 0)
    if core_path is not None and core_path.is_file():
        core_key = str(core_path.resolve())
        if core_key not in _LOADED_CORE_LIBS:
            _LOADED_CORE_LIBS[core_key] = ctypes.CDLL(core_key, mode=rtld_local)
    cache_key = f"stable_abi3:{ext_path.resolve()}"
    with _LOAD_LOCK:
        if cache_key in _LOADED_EXT_MODULES:
            return _LOADED_EXT_MODULES[cache_key]
        spec_mod = importlib.util.spec_from_file_location("afm_torch_stable_abi3", str(ext_path))
        if spec_mod is None or spec_mod.loader is None:
            return None
        old_dlopen = sys.getdlopenflags() if hasattr(sys, "getdlopenflags") else None
        try:
            if old_dlopen is not None and hasattr(os, "RTLD_LOCAL") and hasattr(os, "RTLD_LAZY"):
                sys.setdlopenflags(os.RTLD_LAZY | os.RTLD_LOCAL)
            mod = importlib.util.module_from_spec(spec_mod)
            spec_mod.loader.exec_module(mod)
        finally:
            if old_dlopen is not None and hasattr(sys, "setdlopenflags"):
                sys.setdlopenflags(old_dlopen)
        _LOADED_EXT_MODULES[cache_key] = mod
        return mod


def _detect_cuda_cc(device: Any = None) -> tuple[int, int] | None:
    try:
        import torch

        if device is not None:
            if isinstance(device, bool):
                return None
            if isinstance(device, int):
                if device < 0:
                    return None
                target: Any = device
            else:
                dev = torch.device(device)
                if dev.type != "cuda":
                    return None
                target = dev
            if not torch.cuda.is_available():
                return None
            cc = torch.cuda.get_device_capability(target)
            return (int(cc[0]), int(cc[1]))

        if not torch.cuda.is_available():
            return None
        cc = torch.cuda.get_device_capability()
        return (int(cc[0]), int(cc[1]))
    except Exception:
        return None


def detect_cuda_arch_tag(device: Any = None) -> str | None:
    """Return canonical core arch tag (e.g. ``sm120a``) for the target CUDA GPU, or ``None``."""
    cc = _detect_cuda_cc(device)
    if cc is None:
        return None
    entry = _CUDA_CC_MAP.get(cc)
    return entry[0] if entry is not None else None


def detect_cuda_arch_id(device: Any = None) -> int | None:
    """Return numeric C-ABI arch ID (e.g. ``120``) for the target CUDA GPU, or ``None``."""
    cc = _detect_cuda_cc(device)
    if cc is None:
        return None
    entry = _CUDA_CC_MAP.get(cc)
    return entry[1] if entry is not None else None


def find_core_library(
    arch_tag: str | None = None,
    *,
    search_dirs: tuple[Path, ...] | None = None,
    auto_build: bool = False,
) -> Path | None:
    """Locate (or optionally build) the exact digest-matched ``libariax_formers_core_{arch}_{digest}.so``.

    Refuses blind ``newest-by-mtime`` selection: matches the deterministic
    ``core_source_digest`` from ``ariax_formers.jax.build`` unless explicitly
    overridden via ``AFM_CORE_SO``.
    """
    env_core = os.environ.get("AFM_CORE_SO", "").strip()
    if env_core:
        p = Path(env_core)
        _LOG.warning("Using AFM_CORE_SO env override: %s", p)
        return p if p.is_file() else None
    eff_arch = normalize_arch_tag(arch_tag) or detect_cuda_arch_tag()
    if eff_arch is None:
        return None
    if search_dirs is None:
        pkg_core, _pkg_ext = _find_packaged_wheel_binaries(eff_arch)
        if pkg_core is not None:
            return pkg_core
    dirs = search_dirs or (
        Path(cache_root()) / "cuda_trunk",
        torch_cache_dir("torch_ext"),
    )
    cc = _ARCH_TAG_TO_CC.get(eff_arch)
    manifest_matches, expected_src_digest = _find_core_via_manifest(eff_arch, dirs)
    if len(manifest_matches) == 1:
        return manifest_matches[0][1]
    if len(manifest_matches) > 1:
        _LOG.warning(
            "Multiple cached core manifests matched source_only_digest=%s for %s; attempting compiler digest disambiguation.",
            expected_src_digest,
            eff_arch,
        )

    expected_digest: str | None = None
    if cc is not None:
        try:
            from ariax_formers.jax.build import compute_expected_core_digest

            _dig_arch, expected_digest = compute_expected_core_digest(cc=cc)
        except Exception as exc:
            _LOG.warning(
                "Could not compute deterministic core_source_digest for %s (%s); "
                "refusing mtime fallback (set AFM_CORE_SO to override).",
                eff_arch,
                exc,
            )
            if auto_build:
                from ariax_formers.jax.build import build_core_lib

                return build_core_lib(cc=cc)
            return None
    if expected_digest is None:
        return None

    target_name = f"libariax_formers_core_{eff_arch}_{expected_digest}.so"
    for d in dirs:
        if not d.is_dir():
            continue
        cand = d / target_name
        if cand.is_file():
            return cand
    if auto_build and cc is not None:
        from ariax_formers.jax.build import build_core_lib

        return build_core_lib(cc=cc)
    stale: list[str] = []
    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob(f"libariax_formers_core_{eff_arch}_*.so")):
            stale.append(p.name)
    if stale:
        _LOG.warning(
            "Expected core library %s not found; ignoring stale cached candidate(s): %s "
            "(rebuild or set AFM_CORE_SO to override).",
            target_name,
            ", ".join(stale),
        )
    return None


def _cpp_ext_include_paths(cpp_extension: Any, device_type: str) -> list[str]:
    """Call ``cpp_extension.include_paths`` with fallback for older PyTorch signatures."""
    try:
        return [str(p) for p in cpp_extension.include_paths(device_type=device_type)]
    except TypeError:
        if device_type == "cuda":
            try:
                return [str(p) for p in cpp_extension.include_paths(cuda=True)]
            except TypeError:
                pass
        return [str(p) for p in cpp_extension.include_paths()]


def _cpp_ext_library_paths(cpp_extension: Any, device_type: str) -> list[str]:
    """Call ``cpp_extension.library_paths`` with fallback for older PyTorch signatures."""
    try:
        return [str(p) for p in cpp_extension.library_paths(device_type=device_type)]
    except TypeError:
        if device_type == "cuda":
            try:
                return [str(p) for p in cpp_extension.library_paths(cuda=True)]
            except TypeError:
                pass
        return [str(p) for p in cpp_extension.library_paths()]


_CUDA_TARGET_SUBDIRS: tuple[str, ...] = (
    "x86_64-linux",
    "sbsa-linux",
    "aarch64-linux",
)


def _is_stubs_lib_dir(path: str | Path) -> bool:
    parts = [p.lower() for p in Path(path).parts]
    return "stubs" in parts


def _candidate_cuda_roots() -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()

    def _add(p: str | Path | None) -> None:
        if not p:
            return
        cand = Path(p)
        key = str(cand)
        if key not in seen and cand.is_dir():
            seen.add(key)
            roots.append(cand)

    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        _add(os.environ.get(env_key))
    nvcc_bin = shutil.which("nvcc")
    if nvcc_bin:
        _add(Path(nvcc_bin).resolve().parent.parent)
    _add(os.environ.get("CONDA_PREFIX"))
    _add(sys.prefix)
    try:
        from torch.utils import cpp_extension

        _add(getattr(cpp_extension, "CUDA_HOME", None))
    except Exception:
        pass
    _add("/usr/local/cuda")
    return roots


def _resolve_cuda_include_dirs(*, include_torch_cpp_ext: bool = True) -> list[str]:
    """Discover toolkit, conda ``targets/*/include``, and ``nvidia/*/include`` headers."""
    incs: list[str] = []
    seen: set[str] = set()

    def _add_inc(p: str | Path | None) -> None:
        if not p:
            return
        s = str(p)
        if s and s not in seen and os.path.isdir(s):
            if os.path.realpath(s) == "/usr/include":
                return
            seen.add(s)
            incs.append(s)

    if include_torch_cpp_ext:
        try:
            from torch.utils import cpp_extension

            for inc in _cpp_ext_include_paths(cpp_extension, "cuda"):
                _add_inc(inc)
        except Exception:
            pass

    for root in _candidate_cuda_roots():
        _add_inc(root / "include")
        for sub in _CUDA_TARGET_SUBDIRS:
            _add_inc(root / "targets" / sub / "include")

    try:
        import nvidia  # type: ignore[import-not-found]

        for root in getattr(nvidia, "__path__", ()):
            for p in sorted(Path(root).glob("*/include")):
                _add_inc(p)
    except Exception:
        pass
    return incs


def _torch_lib_dirs(*, has_cuda: bool = False) -> list[str]:
    """Return deduplicated PyTorch shared-library directories for ELF linking/rpath."""
    import torch

    dirs: list[str] = []
    try:
        from torch.utils import cpp_extension

        for s in _cpp_ext_library_paths(cpp_extension, "cpu"):
            if s and not _is_stubs_lib_dir(s) and s not in dirs:
                dirs.append(s)
        if has_cuda:
            for s in _cpp_ext_library_paths(cpp_extension, "cuda"):
                if s and not _is_stubs_lib_dir(s) and s not in dirs:
                    dirs.append(s)
            for root in _candidate_cuda_roots():
                for rel in ("lib64", "lib", *(f"targets/{t}/lib" for t in _CUDA_TARGET_SUBDIRS)):
                    cand = root / rel
                    s = str(cand)
                    if cand.is_dir() and not _is_stubs_lib_dir(cand) and s not in dirs:
                        dirs.append(s)
    except Exception:
        pass
    fallback = str(Path(torch.__file__).resolve().parent / "lib")
    if fallback not in dirs and not _is_stubs_lib_dir(fallback):
        dirs.append(fallback)
    return dirs


def torch_ext_link_command(
    cxx: str,
    objs: list[str],
    out_so: Path,
    *,
    core_so_path: Path | None = None,
    is_linux_elf: bool = True,
    has_cuda: bool = False,
    version_script: Path | None = None,
    extra_ldflags: list[str] | None = None,
) -> list[str]:
    """Construct linker command isolating symbols and binding ``$ORIGIN`` rpath."""
    if version_script is None and is_linux_elf:
        version_script = csrc_root() / "torch_ext" / "afm_torch.ver"
    cmd = [cxx, "-shared" if is_linux_elf else "-dynamiclib", *objs]
    if core_so_path is not None:
        cmd.append(f"-L{core_so_path.parent}")
        if is_linux_elf:
            cmd.extend([
                f"-l:{core_so_path.name}",
                "-Wl,-rpath,$ORIGIN",
            ])
        else:
            cmd.extend([str(core_so_path), "-Wl,-rpath,@loader_path"])
    if is_linux_elf:
        for torch_lib in _torch_lib_dirs(has_cuda=has_cuda):
            cmd.extend([f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}"])
        cmd.extend(["-ltorch_python", "-ltorch", "-ltorch_cpu", "-lc10"])
        if has_cuda:
            cmd.extend(["-ltorch_cuda", "-lc10_cuda"])
        cmd.extend([
            "-Wl,--exclude-libs,ALL",
            f"-Wl,--version-script={version_script}",
        ])
    else:
        torch_lib = _torch_lib_dirs(has_cuda=False)[0]
        cmd.extend(["-undefined", "dynamic_lookup", f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}"])
    if extra_ldflags:
        cmd.extend(extra_ldflags)
    cmd.extend(["-o", str(out_so)])
    return cmd


def _torch_include_flags() -> list[str]:
    import sysconfig
    from torch.utils import cpp_extension

    flags: list[str] = []
    for inc in _cpp_ext_include_paths(cpp_extension, "cpu"):
        flags.extend(["-isystem", str(inc)])
    py_inc = sysconfig.get_path("include")
    if py_inc:
        flags.extend(["-isystem", str(py_inc)])
    return flags


def _torch_compile_flags(*, has_cuda: bool, module_name: str) -> list[str]:
    import torch

    cxx11 = int(getattr(getattr(torch, "_C", None), "_GLIBCXX_USE_CXX11_ABI", 1))
    flags = [
        "-std=c++20",
        "-O3",
        "-fPIC",
        "-fvisibility=hidden",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-D_GLIBCXX_USE_CXX11_ABI={cxx11}",
        f"-DTORCH_EXTENSION_NAME={module_name}",
    ]
    if has_cuda:
        flags.extend(["-DAFM_TORCH_HAS_CUDA=1", *W14_CORE_CUDA_DEFINES])
    return flags


def _ensure_colocated_core(core_so: Path, dest_dir: Path) -> Path:
    """Ensure ``core_so`` is reachable via ``$ORIGIN`` by atomically symlinking into ``dest_dir``."""
    target = core_so.resolve()
    if core_so.parent.resolve() == dest_dir.resolve():
        return core_so
    dest_dir.mkdir(parents=True, exist_ok=True)
    link = dest_dir / core_so.name
    if link.is_symlink():
        try:
            if link.resolve() == target:
                return link
        except OSError:
            pass
    elif link.exists():
        if link.resolve() == target:
            return link
        raise RuntimeError(
            f"Refusing to overwrite regular file {link} with symlink to {target}"
        )
    tmp_link = dest_dir / f".{core_so.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        if tmp_link.is_symlink():
            tmp_link.unlink()
        tmp_link.symlink_to(target)
        os.replace(tmp_link, link)
    finally:
        if tmp_link.is_symlink():
            try:
                tmp_link.unlink()
            except OSError:
                pass
    return link


def _torch_ext_build_spec(
    *,
    arch_tag: str,
    core_path: Path | None,
    has_cuda: bool,
) -> dict[str, Any] | None:
    if find_csrc_root() is None:
        return None
    norm_arch = normalize_arch_tag(arch_tag) or arch_tag
    is_linux = sys.platform.startswith("linux")
    cxx = find_host_cxx()
    cxx_tag = _compiler_abi_tag(cxx)
    short_ver, torch_abi_tag = get_torch_abi_tag()
    core_digest = "nocore" if core_path is None else (_digest_from_so_path(core_path) or "nocore")
    module_name = "ariax_formers_torch_ext"
    cflags = _torch_compile_flags(has_cuda=bool(has_cuda), module_name=module_name)
    out_dir = torch_cache_dir("torch_ext")
    _root, _torch_ext_dir, _abi_dir, version_script, _bridge_src = _csrc_paths()
    lflags = torch_ext_link_command(
        cxx,
        [],
        out_dir / "placeholder",
        core_so_path=core_path,
        is_linux_elf=is_linux,
        has_cuda=bool(has_cuda),
        version_script=version_script,
    )
    cuda_incs = _resolve_cuda_include_dirs() if has_cuda else []
    digest_cflags = [*cflags, *(f"-isystem{p}" for p in cuda_incs)]
    digest = torch_ext_source_digest(
        arch_tag=norm_arch,
        core_digest=core_digest,
        host_cxx_tag=cxx_tag,
        torch_abi_tag=torch_abi_tag,
        compile_flags=digest_cflags,
        link_flags=lflags,
    )
    out_path = out_dir / torch_ext_filename(norm_arch, short_ver, digest)
    return {
        "is_linux": is_linux,
        "cxx": cxx,
        "short_ver": short_ver,
        "torch_abi_tag": torch_abi_tag,
        "core_digest": core_digest,
        "cflags": cflags,
        "cuda_incs": cuda_incs,
        "out_dir": out_dir,
        "digest": digest,
        "out_path": out_path,
    }


def build_torch_ext(
    *,
    arch_tag: str | None = None,
    core_so_path: Path | str | None = None,
    has_cuda: bool | None = None,
    force: bool = False,
) -> Path:
    """Compile and cache ``libariax_formers_torch_ext_{arch}_{torch_ver}_{digest}.{so|dylib}``."""
    arch_tag = normalize_arch_tag(arch_tag)
    if arch_tag is None:
        if has_cuda is False:
            arch_tag = f"cpu-{platform.machine()}"
        else:
            arch_tag = detect_cuda_arch_tag()
            if arch_tag is None:
                raise UnsupportedCudaArchError(
                    "No supported CUDA architecture detected "
                    "(supported: sm80, sm86, sm89, sm90a, sm100a, sm120a)."
                )
    if force:
        with _LOAD_LOCK:
            for key in [k for k in _FATAL_BUILD_FAILURES if k[0] == arch_tag]:
                _FATAL_BUILD_FAILURES.pop(key, None)
                _FATAL_BUILD_WARNED.discard(key)
    if find_csrc_root() is None:
        exc = FileNotFoundError(
            f"Cannot build PyTorch bridge for {arch_tag}: bundled _csrc sources not found."
        )
        info = _classify_fatal_build_error(exc)
        if info is not None:
            _record_fatal_build_failure(arch_tag, info[0], info[1])
        raise exc
    try:
        core_path: Path | None = Path(core_so_path) if core_so_path is not None else (
            find_core_library(arch_tag, auto_build=(has_cuda is True)) if has_cuda is not False else None
        )
    except Exception as exc:
        info = _classify_fatal_build_error(exc)
        if info is not None:
            _record_fatal_build_failure(arch_tag, info[0], info[1])
        raise
    if has_cuda is None:
        has_cuda = core_path is not None
    if has_cuda and (core_path is None or not core_path.is_file()):
        raise FileNotFoundError(
            f"Cannot build CUDA PyTorch bridge for {arch_tag}: libariax_formers_core_{arch_tag}_*.so not found."
        )

    try:
        spec = _torch_ext_build_spec(arch_tag=arch_tag, core_path=core_path, has_cuda=bool(has_cuda))
    except Exception as exc:
        info = _classify_fatal_build_error(exc)
        if info is not None:
            _record_fatal_build_failure(arch_tag, info[0], info[1])
        raise
    if spec is None:
        exc = FileNotFoundError(
            f"Cannot build PyTorch bridge for {arch_tag}: bundled _csrc sources not found."
        )
        info = _classify_fatal_build_error(exc)
        if info is not None:
            _record_fatal_build_failure(arch_tag, info[0], info[1])
        raise exc
    is_linux = spec["is_linux"]
    cxx = spec["cxx"]
    cflags = spec["cflags"]
    out_dir = spec["out_dir"]
    out_path = spec["out_path"]
    if out_path.is_file() and not force:
        with _destination_lock(out_path):
            if core_path is not None:
                _ensure_colocated_core(core_path, out_dir)
            if not torch_ext_manifest_path(out_path).is_file():
                write_torch_ext_manifest(
                    out_path,
                    arch_tag=arch_tag,
                    full_digest=spec["digest"],
                    core_digest=spec["core_digest"],
                    short_torch_ver=spec["short_ver"],
                    torch_abi_tag=spec["torch_abi_tag"],
                )
        return out_path

    with _destination_lock(out_path):
        if out_path.is_file() and not force:
            if core_path is not None:
                _ensure_colocated_core(core_path, out_dir)
            if not torch_ext_manifest_path(out_path).is_file():
                write_torch_ext_manifest(
                    out_path,
                    arch_tag=arch_tag,
                    full_digest=spec["digest"],
                    core_digest=spec["core_digest"],
                    short_torch_ver=spec["short_ver"],
                    torch_abi_tag=spec["torch_abi_tag"],
                )
            return out_path
        csrc_dir, torch_ext_dir, _abi_dir, version_script, bridge_src = _csrc_paths()
        colocated_core = _ensure_colocated_core(core_path, out_dir) if core_path is not None else None
        inc_flags = [
            f"-I{torch_ext_dir}",
            f"-I{csrc_dir / 'core'}",
            *_torch_include_flags(),
        ]
        if has_cuda:
            cuda_incs: list[str] = list(spec.get("cuda_incs") or _resolve_cuda_include_dirs())
            seen_incs = {inc_flags[i + 1] for i in range(len(inc_flags) - 1) if inc_flags[i] == "-isystem"}
            for flag in cuda_incs:
                if flag and os.path.isdir(flag) and flag not in seen_incs:
                    inc_flags.extend(["-isystem", flag])
                    seen_incs.add(flag)

        suffix = out_path.suffix
        if not _afm_env.get_env_bool("AFM_QUIET", default=False) and not _afm_env.no_banner_enabled():
            try:
                torch_ver_label = str(spec["short_ver"]).replace("_", ".")
                sys.stderr.write(
                    f"[ariax-formers] Compiling native PyTorch bridge for {arch_tag} "
                    f"(Torch {torch_ver_label} into {out_dir})...\n"
                )
                sys.stderr.flush()
            except Exception:
                pass
        with tempfile.TemporaryDirectory(dir=str(out_dir)) as td:
            obj_path = Path(td) / "afm_torch_bridge.o"
            tmp_so = Path(td) / f"tmp_ext{suffix}"
            compile_cmd = [cxx, *cflags, *inc_flags, "-c", str(bridge_src), "-o", str(obj_path)]
            proc = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                err = RuntimeError(
                    f"PyTorch bridge compile failed ({' '.join(compile_cmd)}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
                setattr(err, "afm_stderr", proc.stderr)
                info = _classify_fatal_build_error(err, stderr_text=proc.stderr)
                if info is not None:
                    _record_fatal_build_failure(arch_tag, info[0], info[1])
                raise err
            link_cmd = torch_ext_link_command(
                cxx,
                [str(obj_path)],
                tmp_so,
                core_so_path=colocated_core,
                is_linux_elf=is_linux,
                has_cuda=bool(has_cuda),
                version_script=version_script,
            )
            proc = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"PyTorch bridge link failed ({' '.join(link_cmd)}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            os.replace(tmp_so, out_path)
            write_torch_ext_manifest(
                out_path,
                arch_tag=arch_tag,
                full_digest=spec["digest"],
                core_digest=spec["core_digest"],
                short_torch_ver=spec["short_ver"],
                torch_abi_tag=spec["torch_abi_tag"],
            )
    return out_path


def compile_torch_bridge_no_nvcc(
    core_so_path: Path | str,
    *,
    arch_tag: str | None = None,
    has_cuda: bool | None = None,
    force: bool = False,
) -> Path:
    """Fast ``nvcc``-free host-C++ compilation of ``afm_torch_bridge.cpp``.

    Links solely against an already-built ``libariax_formers_core_sm*.so.3``
    (or digest-suffixed core DSO) using ``g++`` / ``clang++`` — never invokes
    ``nvcc`` — so users running a different PyTorch version against a prebuilt
    wheel can rebuild only the thin bridge in a few seconds.
    """
    core_path = Path(core_so_path)
    if not core_path.is_file():
        raise FileNotFoundError(f"Prebuilt core library not found: {core_path}")
    return build_torch_ext(
        arch_tag=arch_tag,
        core_so_path=core_path,
        has_cuda=has_cuda,
        force=force,
    )


def load_torch_ext(
    *,
    arch_tag: str | None = None,
    core_so_path: Path | str | None = None,
    allow_build: bool = False,
    allow_cpu_stub: bool = False,
) -> Any | None:
    """Load the sealed PyTorch bridge extension using ``RTLD_LOCAL``.

    Returns ``None`` cleanly when no prebuilt core/extension library is present
    and ``allow_build`` is False, allowing CPU/reference fallback paths to run.
    """
    rtld_local = getattr(ctypes, "RTLD_LOCAL", 0)
    env_ext = os.environ.get("AFM_TORCH_EXT_SO", "").strip()
    norm_arch = normalize_arch_tag(arch_tag)
    target_arch = norm_arch or (f"cpu-{platform.machine()}" if allow_cpu_stub else detect_cuda_arch_tag())
    if not env_ext and target_arch is None:
        return None
    cache_key = env_ext or f"{target_arch}:{core_so_path or 'auto'}:{int(allow_cpu_stub)}"

    with _LOAD_LOCK:
        if cache_key in _LOADED_EXT_MODULES:
            return _LOADED_EXT_MODULES[cache_key]

        ext_path: Path | None = Path(env_ext) if env_ext else None
        core_path: Path | None = Path(core_so_path) if core_so_path is not None else None
        if env_ext:
            _LOG.warning("Using AFM_TORCH_EXT_SO env override: %s", ext_path)

        if ext_path is None:
            short_ver, torch_abi_tag = get_torch_abi_tag()
            py_abi = get_python_abi_tag()
            cuda_maj = get_cuda_major_tag(torch_abi_tag)
            torch_ver_str = _parse_torch_abi_components(torch_abi_tag).get("torch_ver")
            if not allow_cpu_stub and core_path is None:
                pkg_core, pkg_ext = _find_packaged_wheel_binaries(
                    target_arch,
                    short_ver=short_ver,
                    torch_abi_tag=torch_abi_tag,
                    python_abi=py_abi,
                    cuda_major=cuda_maj,
                    torch_version=torch_ver_str,
                    include_stable_abi3=False,
                )
                if pkg_core is not None:
                    core_path = pkg_core
                    if pkg_ext is not None and pkg_ext.name != _PACKAGED_TORCH_EXT_STABLE_ABI3_NAME:
                        ext_path = pkg_ext
                else:
                    # Check prebuilt/cached core libraries before honoring fatal build cache.
                    core_path = find_core_library(target_arch, auto_build=False)
                    if core_path is None:
                        if not allow_build or _has_fatal_build_failure(target_arch):
                            return None
                        try:
                            core_path = find_core_library(target_arch, auto_build=True)
                        except Exception as exc:
                            info = _classify_fatal_build_error(exc)
                            if info is not None:
                                _record_fatal_build_failure(target_arch, info[0], info[1])
                                return None
                            raise
                        if core_path is None:
                            return None
        if ext_path is None:
            out_dir = torch_cache_dir("torch_ext")
            short_ver, torch_abi_tag = get_torch_abi_tag()
            core_digest = (
                "nocore"
                if (allow_cpu_stub or core_path is None)
                else (_digest_from_so_path(core_path) or "nocore")
            )
            manifest_ext = _find_torch_ext_via_manifest(
                target_arch,
                core_digest=core_digest,
                short_ver=short_ver,
                torch_abi_tag=torch_abi_tag,
                out_dir=out_dir,
            )
            if manifest_ext is not None:
                ext_path = manifest_ext
            else:
                if allow_build and _has_fatal_build_failure(target_arch):
                    return None
                try:
                    spec = _torch_ext_build_spec(
                        arch_tag=target_arch,
                        core_path=core_path if not allow_cpu_stub else None,
                        has_cuda=not allow_cpu_stub,
                    )
                except Exception as exc:
                    info = _classify_fatal_build_error(exc)
                    if info is not None and allow_build:
                        _record_fatal_build_failure(target_arch, info[0], info[1])
                        return None
                    raise
                if spec is None:
                    if allow_build:
                        _record_fatal_build_failure(
                            target_arch,
                            "missing_csrc",
                            "Bundled C++/CUDA sources (`_csrc`) are not available in this installation. "
                            "Install a prebuilt `ariax-formers` wheel matching your CUDA and PyTorch ABI.",
                        )
                    return None
                expected_ext: Path = spec["out_path"]
                if expected_ext.is_file():
                    ext_path = expected_ext
                    if core_path is not None:
                        with _destination_lock(expected_ext):
                            _ensure_colocated_core(core_path, out_dir)
                elif allow_build:
                    if _has_fatal_build_failure(target_arch):
                        return None
                    try:
                        ext_path = build_torch_ext(
                            arch_tag=target_arch,
                            core_so_path=core_path,
                            has_cuda=not allow_cpu_stub,
                        )
                    except Exception as exc:
                        info = _classify_fatal_build_error(exc)
                        if info is not None:
                            _record_fatal_build_failure(target_arch, info[0], info[1])
                            return None
                        raise
                else:
                    out_dir = spec["out_dir"]
                    short_ver = spec["short_ver"]
                    stale = sorted(
                        p.name
                        for p in out_dir.glob(f"libariax_formers_torch_ext_{target_arch}_{short_ver}_*.*")
                        if p.suffix in (".so", ".dylib")
                    )
                    if stale:
                        _LOG.warning(
                            "Expected torch ext %s not found; ignoring stale cached candidate(s): %s "
                            "(rebuild or set AFM_TORCH_EXT_SO to override).",
                            expected_ext.name,
                            ", ".join(stale),
                        )
                    return None

        if ext_path is None or not ext_path.is_file():
            return None

        if core_path is None and not allow_cpu_stub:
            core_path = find_core_library(
                target_arch, search_dirs=(ext_path.parent, Path(cache_root()) / "cuda_trunk")
            )
        if core_path is not None and core_path.is_file():
            core_key = str(core_path.resolve())
            if core_key not in _LOADED_CORE_LIBS:
                _LOADED_CORE_LIBS[core_key] = ctypes.CDLL(core_key, mode=rtld_local)

        mod_name = (
            "afm_torch_stable_abi3"
            if ext_path.name == _PACKAGED_TORCH_EXT_STABLE_ABI3_NAME
            else "ariax_formers_torch_ext"
        )
        spec_mod = importlib.util.spec_from_file_location(mod_name, str(ext_path))
        if spec_mod is None or spec_mod.loader is None:
            return None
        old_dlopen = sys.getdlopenflags() if hasattr(sys, "getdlopenflags") else None
        try:
            if old_dlopen is not None and hasattr(os, "RTLD_LOCAL") and hasattr(os, "RTLD_LAZY"):
                sys.setdlopenflags(os.RTLD_LAZY | os.RTLD_LOCAL)
            mod = importlib.util.module_from_spec(spec_mod)
            spec_mod.loader.exec_module(mod)
        finally:
            if old_dlopen is not None and hasattr(sys, "setdlopenflags"):
                sys.setdlopenflags(old_dlopen)

        global _LAST_LOADED_EXT
        _LOADED_EXT_MODULES[cache_key] = mod
        _LAST_LOADED_EXT = mod
        _LOADED_PROVENANCE["core_so_path"] = str(core_path.resolve()) if (core_path is not None and core_path.is_file()) else None
        _LOADED_PROVENANCE["core_digest"] = _digest_from_so_path(core_path) if (core_path is not None and core_path.is_file()) else None
        _LOADED_PROVENANCE["ext_so_path"] = str(ext_path.resolve())
        _LOADED_PROVENANCE["ext_digest"] = _digest_from_so_path(ext_path)
        if not allow_cpu_stub:
            try:
                from ariax_formers.core import backends as _afm_backends

                gpu_name = ""
                try:
                    import torch as _torch

                    if _torch.cuda.is_available():
                        gpu_name = str(_torch.cuda.get_device_name(_torch.cuda.current_device()) or "")
                except Exception:
                    pass
                det = _afm_backends.format_cuda_device_detail(gpu_name, target_arch) or f"PyTorch {target_arch}"
                _afm_backends.emit_startup_banner("cuda", det)
            except Exception:
                pass
        return mod
