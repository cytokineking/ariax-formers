# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""AOT/JIT builder for the native Apple Silicon Metal PyTorch MPS backend.

Builds into a content-addressed cache directory under ``cache_root()/metal_mps``:
  - ``ariax_formers.metallib`` (when ``xcrun metal`` & ``xcrun metallib`` exist)
    or a content-addressed ``afm_metal_kernels.metal`` for Metal's native
    runtime compiler (``newLibraryWithSource:options:error:``).
  - ``libariax_formers_core_metal.dylib`` (framework-agnostic C99 ABI runtime)
  - ``libariax_formers_torch_mps.so`` (thin PyTorch MPS ``TORCH_LIBRARY`` bridge)

Pure standard-library at module import time: ZERO eager ``torch``, ``jax``,
or ``numpy`` imports and ZERO Metal device probes at import time.
"""
from __future__ import annotations

from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

from ariax_formers.core import env as afm_env
from ariax_formers.core.paths import find_csrc_root

AFM_METAL_ABI_VERSION = 1
_CORE_DYLIB_NAME = "libariax_formers_core_metal.dylib"
_TORCH_EXT_NAME = "libariax_formers_torch_mps.so"
_METALLIB_NAME = "ariax_formers.metallib"
_KERNEL_SRC_NAME = "afm_metal_kernels.metal"
_MANIFEST_NAME = "build_manifest.json"


@dataclass(frozen=True)
class MetalMpsBuildResult:
    """Paths and provenance metadata produced by :func:`build_metal_mps_backend`."""

    build_dir: Path
    core_dylib: Path
    torch_ext: Path
    metallib: Path | None
    kernel_source: Path
    shader_mode: str  # "metallib" or "source"
    digest: str
    torch_version: str


def is_macos_arm64() -> bool:
    """Return True iff running on native Apple Silicon macOS."""
    return sys.platform == "darwin" and platform.machine().lower() == "arm64"


def metal_mps_cache_dir() -> Path:
    """Return the base cache directory for compiled Metal/MPS artifacts."""
    d = Path(afm_env.cache_root()) / "metal_mps"
    d.mkdir(parents=True, exist_ok=True)
    return d


def metal_source_files() -> dict[str, Path]:
    """Locate Metal core and PyTorch MPS bridge source files."""
    root = find_csrc_root()
    if root is None:
        raise FileNotFoundError("Could not locate csrc/ directory for ariax-formers.")
    files = {
        "abi_header": root / "metal_core" / "afm_metal_v1.h",
        "kernels_metal": root / "metal_core" / "afm_metal_kernels.metal",
        "core_mm": root / "metal_core" / "afm_metal_core.mm",
        "bridge_mm": root / "torch_mps_ext" / "afm_torch_mps_bridge.mm",
    }
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Metal/MPS source files: {', '.join(missing)}")
    return files


def _xcrun_find(tool: str) -> str | None:
    if not is_macos_arm64() and sys.platform != "darwin":
        return None
    xcrun = shutil.which("xcrun")
    if not xcrun:
        return None
    proc = subprocess.run([xcrun, "-f", tool], capture_output=True, text=True, check=False)
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return None


def probe_metal_toolchain() -> dict[str, Any]:
    """Inspect macOS compiler tools without initializing Metal or PyTorch."""
    clangxx = shutil.which("clang++") or _xcrun_find("clang++")
    metal_cc = _xcrun_find("metal")
    metallib_ld = _xcrun_find("metallib")
    return {
        "is_macos_arm64": is_macos_arm64(),
        "clangxx": clangxx,
        "metal": metal_cc,
        "metallib": metallib_ld,
        "aot_metallib_supported": bool(metal_cc and metallib_ld),
        "runtime_source_supported": bool(is_macos_arm64() and clangxx),
    }


def _compute_build_digest(files: dict[str, Path], torch_version: str, shader_mode: str) -> str:
    h = hashlib.sha256()
    h.update(f"abi:{AFM_METAL_ABI_VERSION}|torch:{torch_version}|mode:{shader_mode}".encode())
    h.update(f"|py:{sys.version_info.major}.{sys.version_info.minor}".encode())
    h.update(f"|arch:{platform.machine()}|os:{platform.release()}".encode())
    for key in sorted(files):
        h.update(f"|{key}:".encode())
        h.update(files[key].read_bytes())
    return h.hexdigest()[:16]


def _run_checked(cmd: list[str], desc: str) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{desc} failed (exit {proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )


def _get_torch_paths() -> tuple[str, list[str], Path]:
    """Lazily import torch solely to locate headers and libtorch directory."""
    import torch

    torch_root = Path(torch.__file__).resolve().parent
    inc_root = torch_root / "include"
    api_inc = inc_root / "torch" / "csrc" / "api" / "include"
    lib_dir = torch_root / "lib"
    includes = [str(inc_root)]
    if api_inc.is_dir():
        includes.append(str(api_inc))
    return str(torch.__version__), includes, lib_dir


def build_metal_mps_backend(
    *,
    force_rebuild: bool = False,
    werror: bool = True,
    build_torch_ext: bool = True,
) -> MetalMpsBuildResult:
    """Build core Metal dylib, shader artifact, and (optionally) PyTorch MPS extension.

    Uses ``xcrun metal`` + ``xcrun metallib`` when Xcode's Metal Toolchain is
    installed, and falls back seamlessly to copying ``afm_metal_kernels.metal``
    so Metal's native ``newLibraryWithSource:options:error:`` compiles it at
    runtime on CommandLineTools-only Macs.
    """
    if not is_macos_arm64():
        raise RuntimeError(
            f"Native Metal/MPS build requires macOS arm64 (got {sys.platform}/{platform.machine()})."
        )
    tc = probe_metal_toolchain()
    clangxx = tc["clangxx"]
    if not clangxx:
        raise RuntimeError("No clang++ compiler found for building Metal/MPS extension.")

    files = metal_source_files()
    if build_torch_ext:
        torch_ver, torch_includes, torch_lib_dir = _get_torch_paths()
    else:
        torch_ver, torch_includes, torch_lib_dir = "none", [], Path(".")

    shader_mode = "metallib" if tc["aot_metallib_supported"] else "source"
    digest = _compute_build_digest(files, torch_ver, shader_mode)
    build_dir = metal_mps_cache_dir() / f"m{AFM_METAL_ABI_VERSION}_{digest}"
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / ".build.lock"

    core_dylib = build_dir / _CORE_DYLIB_NAME
    torch_ext = build_dir / _TORCH_EXT_NAME
    metallib_out = build_dir / _METALLIB_NAME if shader_mode == "metallib" else None
    kernel_src_out = build_dir / _KERNEL_SRC_NAME
    manifest_path = build_dir / _MANIFEST_NAME

    with lock_path.open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        need_build = force_rebuild or not manifest_path.is_file() or not core_dylib.is_file()
        if build_torch_ext and not torch_ext.is_file():
            need_build = True
        if metallib_out is not None and not metallib_out.is_file():
            need_build = True
        if not kernel_src_out.is_file():
            need_build = True

        if not need_build:
            return MetalMpsBuildResult(
                build_dir=build_dir,
                core_dylib=core_dylib,
                torch_ext=torch_ext,
                metallib=metallib_out,
                kernel_source=kernel_src_out,
                shader_mode=shader_mode,
                digest=digest,
                torch_version=torch_ver,
            )

        # Stage kernel source next to dylib (used directly in runtime_source mode and as fallback).
        shutil.copy2(files["kernels_metal"], kernel_src_out)

        # 1) Optional AOT .metallib compilation when Xcode Metal Toolchain is present.
        if shader_mode == "metallib":
            air_path = build_dir / "afm_metal_kernels.air"
            _run_checked(
                [
                    tc["metal"],
                    "-std=metal3.1",
                    "-O2",
                    "-fno-fast-math",
                    "-c",
                    str(files["kernels_metal"]),
                    "-o",
                    str(air_path),
                ],
                "xcrun metal compile",
            )
            _run_checked(
                [tc["metallib"], str(air_path), "-o", str(metallib_out)],
                "xcrun metallib link",
            )
            air_path.unlink(missing_ok=True)

        warn_flags = ["-Wall", "-Wextra"]
        if werror:
            warn_flags.append("-Werror")

        # 2) Build framework-agnostic core Metal DSO.
        core_tmp = build_dir / f"{_CORE_DYLIB_NAME}.tmp"
        core_cmd = [
            clangxx,
            "-ObjC++",
            "-std=c++20",
            "-O3",
            "-fPIC",
            "-fobjc-arc",
            "-fvisibility=hidden",
            "-dynamiclib",
            *warn_flags,
            "-install_name",
            f"@rpath/{_CORE_DYLIB_NAME}",
            "-I",
            str(files["abi_header"].parent),
            str(files["core_mm"]),
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            "-o",
            str(core_tmp),
        ]
        _run_checked(core_cmd, "build libariax_formers_core_metal.dylib")
        core_tmp.replace(core_dylib)

        # 3) Build thin PyTorch MPS TORCH_LIBRARY extension.
        if build_torch_ext:
            ext_tmp = build_dir / f"{_TORCH_EXT_NAME}.tmp"
            inc_flags: list[str] = []
            for inc in torch_includes:
                inc_flags.extend(["-isystem", inc])
            ext_cmd = [
                clangxx,
                "-ObjC++",
                "-std=c++20",
                "-O3",
                "-fPIC",
                "-fobjc-arc",
                "-dynamiclib",
                *warn_flags,
                "-I",
                str(files["abi_header"].parent),
                *inc_flags,
                str(files["bridge_mm"]),
                "-L",
                str(build_dir),
                "-lariax_formers_core_metal",
                "-L",
                str(torch_lib_dir),
                "-ltorch",
                "-ltorch_cpu",
                "-lc10",
                "-Wl,-rpath,@loader_path",
                f"-Wl,-rpath,{torch_lib_dir}",
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                "-o",
                str(ext_tmp),
            ]
            _run_checked(ext_cmd, "build libariax_formers_torch_mps.so")
            ext_tmp.replace(torch_ext)

        manifest = {
            "abi_version": AFM_METAL_ABI_VERSION,
            "digest": digest,
            "shader_mode": shader_mode,
            "torch_version": torch_ver,
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
            "os_release": platform.release(),
            "core_dylib": str(core_dylib),
            "torch_ext": str(torch_ext) if build_torch_ext else None,
            "metallib": str(metallib_out) if metallib_out is not None else None,
            "kernel_source": str(kernel_src_out),
            "machine": platform.machine(),
            "sys_platform": sys.platform,
        }
        manifest_tmp = build_dir / f"{_MANIFEST_NAME}.tmp"
        manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        manifest_tmp.replace(manifest_path)

    return MetalMpsBuildResult(
        build_dir=build_dir,
        core_dylib=core_dylib,
        torch_ext=torch_ext,
        metallib=metallib_out,
        kernel_source=kernel_src_out,
        shader_mode=shader_mode,
        digest=digest,
        torch_version=torch_ver,
    )


def _find_cached_metal_mps_ext(torch_version: str) -> Path | None:
    """Locate a digest-verified prebuilt ``libariax_formers_torch_mps.so`` in cache."""
    base = Path(afm_env.cache_root()) / "metal_mps"
    if not base.is_dir():
        return None
    try:
        files = metal_source_files()
    except FileNotFoundError:
        return None
    tc = probe_metal_toolchain()
    modes = ("metallib", "source") if tc["aot_metallib_supported"] else ("source", "metallib")
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    os_rel = platform.release()
    for sm in modes:
        expected_digest = _compute_build_digest(files, torch_version, sm)
        bdir = base / f"m{AFM_METAL_ABI_VERSION}_{expected_digest}"
        manifest_path = bdir / _MANIFEST_NAME
        torch_ext = bdir / _TORCH_EXT_NAME
        core_dylib = bdir / _CORE_DYLIB_NAME
        if not (manifest_path.is_file() and torch_ext.is_file() and core_dylib.is_file()):
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            int(manifest.get("abi_version", -1)) == AFM_METAL_ABI_VERSION
            and str(manifest.get("digest", "")) == expected_digest
            and str(manifest.get("shader_mode", "")) == sm
            and str(manifest.get("torch_version", "")) == str(torch_version)
            and str(manifest.get("machine", "")) == platform.machine()
            and str(manifest.get("sys_platform", "")) == sys.platform
            and str(manifest.get("python_version", "")) == py_ver
            and str(manifest.get("os_release", "")) == os_rel
        ):
            return torch_ext
    return None


def load_metal_mps_ext(*, auto_build: bool = True) -> Any:
    """Load ``libariax_formers_torch_mps.so`` into ``torch.ops.ariax_formers_mps``."""
    import torch

    if hasattr(torch.ops, "ariax_formers_mps") and hasattr(
        torch.ops.ariax_formers_mps, "api_version"
    ):
        return torch.ops.ariax_formers_mps
    cached_ext = _find_cached_metal_mps_ext(str(torch.__version__))
    if cached_ext is not None:
        torch.ops.load_library(str(cached_ext))
        return torch.ops.ariax_formers_mps
    if not auto_build:
        raise RuntimeError("ariax_formers_mps extension is not loaded and auto_build=False.")
    res = build_metal_mps_backend(build_torch_ext=True)
    torch.ops.load_library(str(res.torch_ext))
    return torch.ops.ariax_formers_mps
