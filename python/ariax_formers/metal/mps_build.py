# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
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

from collections.abc import Mapping, Sequence
import ctypes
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
AFM_METAL_CAPS_ABI_VERSION = 1
_CORE_DYLIB_NAME = "libariax_formers_core_metal.dylib"
_TORCH_EXT_NAME = "libariax_formers_torch_mps.so"
_METALLIB_NAME = "ariax_formers.metallib"
_KERNEL_SRC_NAME = "afm_metal_kernels.metal"
_KERNELS_SUBDIR_NAME = "kernels"
_ENGINE_SUBDIR_NAME = "engine"
_MANIFEST_NAME = "build_manifest.json"
_CORE_SOURCES = (
    "afm_metal_core.mm",
    "afm_metal_caps.mm",
    "engine/afm_metal_pairformer.mm",
    "engine/afm_metal_esmc.mm",
    "engine/afm_metal_msa.mm",
    "engine/afm_metal_diffusion.mm",
    "engine/afm_metal_bwd.mm",
    "engine/afm_metal_ipa_sm.mm",
    "engine/afm_metal_mpnn_sparse.mm",
    "engine/afm_metal_w8.mm",
)
_CORE_HEADERS = (
    "afm_metal_v1.h",
    "afm_metal_caps.h",
    "afm_metal_pairformer_v1.h",
    "afm_metal_esmc_v1.h",
    "afm_metal_msa_v1.h",
    "afm_metal_diffusion_v1.h",
    "afm_metal_bwd_v1.h",
    "afm_metal_ipa_sm_v1.h",
    "afm_metal_mpnn_sparse_v1.h",
    "afm_metal_w8_v1.h",
)
_METAL_HASH_SUFFIXES = frozenset({".h", ".mm", ".metal"})
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_TOOL_META_CACHE: dict[tuple[str, ...], str] = {}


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
    extra_kernels: tuple[Path, ...] = ()


class _AfmMetalDeviceCapsV1(ctypes.Structure):
    """ctypes mirror of ``AfmMetalDeviceCapsV1`` (exact 168 bytes, align 8)."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("gpu_family_apple9", ctypes.c_uint8),
        ("gpu_family_apple10", ctypes.c_uint8),
        ("supports_metal3", ctypes.c_uint8),
        ("supports_metal4", ctypes.c_uint8),
        ("supports_mpp_matmul2d_bf16", ctypes.c_uint8),
        ("supports_mpp_matmul2d_f16", ctypes.c_uint8),
        ("msl4_compile_ok", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("max_threadgroup_memory_bytes", ctypes.c_uint64),
        ("recommended_max_working_set_bytes", ctypes.c_uint64),
        ("max_buffer_length", ctypes.c_uint64),
        ("device_name", ctypes.c_char * 128),
    ]


def is_macos_arm64() -> bool:
    """Return True iff running on native Apple Silicon macOS."""
    return sys.platform == "darwin" and platform.machine().lower() == "arm64"


def msl4_disabled_by_env(environ: Mapping[str, str] | None = None) -> bool:
    """Return True when ``AFM_METAL_DISABLE_MSL4`` disables MSL 4.0 probing/compilation."""
    src = os.environ if environ is None else environ
    raw = str(src.get("AFM_METAL_DISABLE_MSL4", "")).strip().lower()
    return raw in _TRUTHY_ENV


def metal_mps_cache_dir() -> Path:
    """Return the base cache directory for compiled Metal/MPS artifacts."""
    d = Path(afm_env.cache_root()) / "metal_mps"
    d.mkdir(parents=True, exist_ok=True)
    return d


def discover_metal_kernel_files(csrc_root: Path | None = None) -> list[Path]:
    """Return sorted extra ``*.metal`` files under ``csrc/metal_core/kernels/``."""
    root = find_csrc_root() if csrc_root is None else csrc_root
    if root is None:
        return []
    kdir = root / "metal_core" / _KERNELS_SUBDIR_NAME
    if not kdir.is_dir():
        return []
    return sorted(p for p in kdir.rglob("*.metal") if p.is_file())


def discover_metal_engine_files(csrc_root: Path | None = None) -> list[Path]:
    """Return sorted engine ``*.mm`` files under ``csrc/metal_core/engine/``."""
    root = find_csrc_root() if csrc_root is None else csrc_root
    if root is None:
        return []
    edir = root / "metal_core" / _ENGINE_SUBDIR_NAME
    if not edir.is_dir():
        return []
    return sorted(p for p in edir.rglob("*.mm") if p.is_file())


def metal_source_files(csrc_root: Path | None = None) -> dict[str, Path]:
    """Locate Metal core, capability probe, PyTorch MPS bridge, and kernel sources."""
    root = find_csrc_root() if csrc_root is None else csrc_root
    if root is None:
        raise FileNotFoundError("Could not locate csrc/ directory for ariax-formers.")
    core_dir = root / "metal_core"
    files: dict[str, Path] = {
        "abi_header": core_dir / "afm_metal_v1.h",
        "caps_header": core_dir / "afm_metal_caps.h",
        "pairformer_header": core_dir / "afm_metal_pairformer_v1.h",
        "esmc_header": core_dir / "afm_metal_esmc_v1.h",
        "msa_header": core_dir / "afm_metal_msa_v1.h",
        "diffusion_header": core_dir / "afm_metal_diffusion_v1.h",
        "bwd_header": core_dir / "afm_metal_bwd_v1.h",
        "ipa_sm_header": core_dir / "afm_metal_ipa_sm_v1.h",
        "mpnn_sparse_header": core_dir / "afm_metal_mpnn_sparse_v1.h",
        "w8_header": core_dir / "afm_metal_w8_v1.h",
        "kernels_metal": core_dir / _KERNEL_SRC_NAME,
        "w8a16_m4_metal": core_dir / _KERNELS_SUBDIR_NAME / "afm_w8a16_m4.metal",
        "w8a16_sg_metal": core_dir / _KERNELS_SUBDIR_NAME / "afm_w8a16_sg.metal",
        "core_mm": core_dir / "afm_metal_core.mm",
        "caps_mm": core_dir / "afm_metal_caps.mm",
        "bridge_mm": root / "torch_mps_ext" / "afm_torch_mps_bridge.mm",
    }
    for rel_src in _CORE_SOURCES:
        if rel_src.startswith(f"{_ENGINE_SUBDIR_NAME}/"):
            files[rel_src] = core_dir / rel_src
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Metal/MPS source files: {', '.join(missing)}")

    known_paths = {p.resolve() for p in files.values()}
    for path in sorted(core_dir.iterdir()):
        if path.is_file() and path.suffix in _METAL_HASH_SUFFIXES and path.resolve() not in known_paths:
            files[f"core/{path.name}"] = path
            known_paths.add(path.resolve())

    kdir = core_dir / _KERNELS_SUBDIR_NAME
    if kdir.is_dir():
        for path in sorted(kdir.rglob("*")):
            if path.is_file() and path.suffix in _METAL_HASH_SUFFIXES and path.resolve() not in known_paths:
                rel = path.relative_to(kdir).as_posix()
                files[f"{_KERNELS_SUBDIR_NAME}/{rel}"] = path
                known_paths.add(path.resolve())

    edir = core_dir / _ENGINE_SUBDIR_NAME
    if edir.is_dir():
        for path in sorted(edir.rglob("*")):
            if path.is_file() and path.suffix in _METAL_HASH_SUFFIXES and path.resolve() not in known_paths:
                rel = path.relative_to(edir).as_posix()
                files[f"{_ENGINE_SUBDIR_NAME}/{rel}"] = path
                known_paths.add(path.resolve())
    return files


def _run_tool_stdout(cmd: Sequence[str]) -> str:
    key = tuple(cmd)
    if key in _TOOL_META_CACHE:
        return _TOOL_META_CACHE[key]
    try:
        proc = subprocess.run(list(cmd), capture_output=True, text=True, check=False)
        out = proc.stdout.strip() if proc.returncode == 0 else ""
    except OSError:
        out = ""
    _TOOL_META_CACHE[key] = out
    return out


def _xcrun_find(tool: str) -> str | None:
    if not is_macos_arm64() and sys.platform != "darwin":
        return None
    xcrun = shutil.which("xcrun")
    if not xcrun:
        return None
    out = _run_tool_stdout((xcrun, "-f", tool))
    return out or None


def _compiler_version(clangxx: str | None) -> str:
    if not clangxx:
        return ""
    out = _run_tool_stdout((clangxx, "--version"))
    return out.splitlines()[0].strip() if out else ""


def _sdk_version() -> str:
    if sys.platform != "darwin":
        return ""
    xcrun = shutil.which("xcrun")
    if not xcrun:
        return ""
    return _run_tool_stdout((xcrun, "--show-sdk-version"))


def _core_compile_flags(*, werror: bool = True) -> tuple[str, ...]:
    flags = [
        "-ObjC++",
        "-std=c++20",
        "-O3",
        "-fPIC",
        "-fobjc-arc",
        "-fvisibility=hidden",
        "-dynamiclib",
        "-Wall",
        "-Wextra",
    ]
    if werror:
        flags.append("-Werror")
    return tuple(flags)


def probe_metal_toolchain() -> dict[str, Any]:
    """Inspect macOS compiler tools without initializing Metal or PyTorch."""
    clangxx = shutil.which("clang++") or _xcrun_find("clang++")
    metal_cc = _xcrun_find("metal")
    metallib_ld = _xcrun_find("metallib")
    return {
        "is_macos_arm64": is_macos_arm64(),
        "clangxx": clangxx,
        "clangxx_version": _compiler_version(clangxx),
        "sdk_version": _sdk_version(),
        "mac_version": platform.mac_ver()[0] if sys.platform == "darwin" else "",
        "metal": metal_cc,
        "metallib": metallib_ld,
        "aot_metallib_supported": bool(metal_cc and metallib_ld),
        "runtime_source_supported": bool(is_macos_arm64() and clangxx),
    }


def _compute_build_digest(
    files: dict[str, Path],
    torch_version: str,
    shader_mode: str,
    *,
    compiler_path: str | None = None,
    compiler_version: str | None = None,
    mac_version: str | None = None,
    sdk_version: str | None = None,
    compile_flags: Sequence[str] | None = None,
    werror: bool = True,
) -> str:
    if compiler_path is None:
        compiler_path = shutil.which("clang++") or _xcrun_find("clang++") or ""
    if compiler_version is None:
        compiler_version = _compiler_version(compiler_path)
    if mac_version is None:
        mac_version = platform.mac_ver()[0] if sys.platform == "darwin" else ""
    if sdk_version is None:
        sdk_version = _sdk_version()
    eff_flags = tuple(_core_compile_flags(werror=werror) if compile_flags is None else compile_flags)

    h = hashlib.sha256()
    header_parts = (
        f"abi:{AFM_METAL_ABI_VERSION}",
        f"torch:{torch_version}",
        f"mode:{shader_mode}",
        f"py:{sys.version_info.major}.{sys.version_info.minor}",
        f"arch:{platform.machine()}",
        f"os:{platform.release()}",
        f"mac:{mac_version}",
        f"sdk:{sdk_version}",
        f"cc:{compiler_path}",
        f"ccver:{compiler_version}",
        f"flags:{' '.join(eff_flags)}",
    )
    h.update("|".join(header_parts).encode("utf-8"))
    for key in sorted(files):
        data = files[key].read_bytes()
        h.update(f"|{key}:{len(data)}:".encode("utf-8"))
        h.update(data)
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
    core_flags = _core_compile_flags(werror=werror)
    digest = _compute_build_digest(
        files,
        torch_ver,
        shader_mode,
        compiler_path=clangxx,
        compiler_version=tc["clangxx_version"],
        mac_version=tc["mac_version"],
        sdk_version=tc["sdk_version"],
        compile_flags=core_flags,
        werror=werror,
    )
    build_dir = metal_mps_cache_dir() / f"m{AFM_METAL_ABI_VERSION}_{digest}"
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / ".build.lock"

    core_dylib = build_dir / _CORE_DYLIB_NAME
    torch_ext = build_dir / _TORCH_EXT_NAME
    metallib_out = build_dir / _METALLIB_NAME if shader_mode == "metallib" else None
    kernel_src_out = build_dir / _KERNEL_SRC_NAME
    manifest_path = build_dir / _MANIFEST_NAME

    extra_src_root = files["kernels_metal"].parent / _KERNELS_SUBDIR_NAME
    core_root = files["kernels_metal"].parent.parent
    extra_src_files = discover_metal_kernel_files(core_root)
    discovered_engines = discover_metal_engine_files(core_root)
    seen_engines = {p.resolve() for p in discovered_engines}
    engine_src_files = list(discovered_engines)
    for rel_src in _CORE_SOURCES:
        if rel_src.startswith(f"{_ENGINE_SUBDIR_NAME}/"):
            cand = core_root / "metal_core" / rel_src
            if not cand.is_file():
                raise FileNotFoundError(f"Missing required Metal engine source: {cand}")
            if cand.resolve() not in seen_engines:
                engine_src_files.append(cand)
                seen_engines.add(cand.resolve())
    engine_src_files.sort()
    staged_extra_kernels = tuple(
        build_dir / _KERNELS_SUBDIR_NAME / p.relative_to(extra_src_root)
        for p in extra_src_files
    )

    with lock_path.open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        need_build = force_rebuild or not manifest_path.is_file() or not core_dylib.is_file()
        if build_torch_ext and not torch_ext.is_file():
            need_build = True
        if metallib_out is not None and not metallib_out.is_file():
            need_build = True
        if not kernel_src_out.is_file():
            need_build = True
        if any(not p.is_file() for p in staged_extra_kernels):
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
                extra_kernels=staged_extra_kernels,
            )

        # Stage primary kernel source next to dylib (used in runtime_source mode and fallback).
        shutil.copy2(files["kernels_metal"], kernel_src_out)

        # Stage any additional .metal kernels under kernels/ (e.g., Wave 1 MSL 4.0 kernels).
        for src_p, dst_p in zip(extra_src_files, staged_extra_kernels):
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_p, dst_p)

        # 1) Optional AOT .metallib compilation when Xcode Metal Toolchain is present.
        #    Note: extra MSL 4.0 kernels under kernels/ are compiled at runtime via
        #    afm_metal_compile_library_v1 so single-file metal3.1 AOT stays intact.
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

        # 2) Build framework-agnostic core Metal DSO (includes Metal 4 caps, loader, and Wave 2 engines).
        core_tmp = build_dir / f"{_CORE_DYLIB_NAME}.tmp"
        core_cmd = [
            clangxx,
            *core_flags,
            "-install_name",
            f"@rpath/{_CORE_DYLIB_NAME}",
            "-I",
            str(files["abi_header"].parent),
            str(files["core_mm"]),
            str(files["caps_mm"]),
            *[str(p) for p in engine_src_files],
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
            "mac_version": tc["mac_version"],
            "sdk_version": tc["sdk_version"],
            "compiler_path": clangxx,
            "compiler_version": tc["clangxx_version"],
            "compile_flags": list(core_flags),
            "core_dylib": str(core_dylib),
            "torch_ext": str(torch_ext) if build_torch_ext else None,
            "metallib": str(metallib_out) if metallib_out is not None else None,
            "kernel_source": str(kernel_src_out),
            "kernel_files": [str(p) for p in staged_extra_kernels],
            "engine_files": [str(p) for p in engine_src_files],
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
        extra_kernels=staged_extra_kernels,
    )


def _find_cached_metal_mps_dir(
    torch_version: str,
    *,
    require_torch_ext: bool = True,
) -> Path | None:
    """Locate a digest-verified prebuilt Metal build directory in cache."""
    base = Path(afm_env.cache_root()) / "metal_mps"
    if not base.is_dir():
        return None
    try:
        files = metal_source_files()
    except FileNotFoundError:
        return None
    tc = probe_metal_toolchain()
    clangxx = tc["clangxx"] or ""
    modes = ("metallib", "source") if tc["aot_metallib_supported"] else ("source", "metallib")
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    os_rel = platform.release()
    for werror in (True, False):
        core_flags = _core_compile_flags(werror=werror)
        for sm in modes:
            expected_digest = _compute_build_digest(
                files,
                torch_version,
                sm,
                compiler_path=clangxx,
                compiler_version=tc["clangxx_version"],
                mac_version=tc["mac_version"],
                sdk_version=tc["sdk_version"],
                compile_flags=core_flags,
                werror=werror,
            )
            bdir = base / f"m{AFM_METAL_ABI_VERSION}_{expected_digest}"
            manifest_path = bdir / _MANIFEST_NAME
            torch_ext = bdir / _TORCH_EXT_NAME
            core_dylib = bdir / _CORE_DYLIB_NAME
            if not (manifest_path.is_file() and core_dylib.is_file()):
                continue
            if require_torch_ext and not torch_ext.is_file():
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
                and str(manifest.get("mac_version", "")) == tc["mac_version"]
                and str(manifest.get("sdk_version", "")) == tc["sdk_version"]
                and str(manifest.get("compiler_path", "")) == clangxx
                and str(manifest.get("compiler_version", "")) == tc["clangxx_version"]
                and list(manifest.get("compile_flags", ())) == list(core_flags)
            ):
                return bdir
    return None


def has_any_cached_torch_ext() -> bool:
    """Pure-stdlib check for any cached ``libariax_formers_torch_mps.so`` (zero ``torch`` import)."""
    base = Path(afm_env.cache_root()) / "metal_mps"
    if not base.is_dir():
        return False
    try:
        for entry in base.iterdir():
            if entry.is_dir() and (entry / _TORCH_EXT_NAME).is_file():
                return True
    except OSError:
        return False
    return False


def _find_cached_metal_mps_ext(torch_version: str) -> Path | None:
    """Locate a digest-verified prebuilt ``libariax_formers_torch_mps.so`` in cache."""
    bdir = _find_cached_metal_mps_dir(torch_version, require_torch_ext=True)
    return (bdir / _TORCH_EXT_NAME) if bdir is not None else None


def query_metal_device_caps(
    *,
    dylib_path: Path | str | None = None,
    auto_build: bool = True,
) -> dict[str, Any]:
    """Query Metal 3/4 (Apple10) device caps via ``afm_metal_query_device_caps_v1``.

    Calling this function touches the Metal runtime on macOS arm64. Pass
    ``dylib_path`` to inspect an explicitly built ``libariax_formers_core_metal.dylib``.
    """
    if dylib_path is not None:
        core_dylib = Path(dylib_path)
    else:
        cached = _find_cached_metal_mps_dir("none", require_torch_ext=False)
        if cached is not None:
            core_dylib = cached / _CORE_DYLIB_NAME
        elif auto_build:
            res = build_metal_mps_backend(build_torch_ext=False)
            core_dylib = res.core_dylib
        else:
            raise FileNotFoundError(
                "No cached libariax_formers_core_metal.dylib found and auto_build=False."
            )

    lib = ctypes.CDLL(str(core_dylib))
    fn = lib.afm_metal_query_device_caps_v1
    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_AfmMetalDeviceCapsV1)]
    fn.restype = ctypes.c_int

    caps = _AfmMetalDeviceCapsV1()
    caps.abi_version = AFM_METAL_CAPS_ABI_VERSION
    caps.struct_size = ctypes.sizeof(_AfmMetalDeviceCapsV1)
    rc = int(fn(None, ctypes.byref(caps)))
    if rc != 0:
        raise RuntimeError(f"afm_metal_query_device_caps_v1 failed with status {rc}")

    return {
        "abi_version": int(caps.abi_version),
        "struct_size": int(caps.struct_size),
        "gpu_family_apple9": int(caps.gpu_family_apple9),
        "gpu_family_apple10": int(caps.gpu_family_apple10),
        "supports_metal3": int(caps.supports_metal3),
        "supports_metal4": int(caps.supports_metal4),
        "supports_mpp_matmul2d_bf16": int(caps.supports_mpp_matmul2d_bf16),
        "supports_mpp_matmul2d_f16": int(caps.supports_mpp_matmul2d_f16),
        "msl4_compile_ok": int(caps.msl4_compile_ok),
        "max_threadgroup_memory_bytes": int(caps.max_threadgroup_memory_bytes),
        "recommended_max_working_set_bytes": int(caps.recommended_max_working_set_bytes),
        "max_buffer_length": int(caps.max_buffer_length),
        "device_name": bytes(caps.device_name).split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
    }


def _emit_mps_startup_banner() -> None:
    try:
        from ariax_formers.core import backends as _afm_backends
        from ariax_formers.metal import _metal_memory_policy as _metal_mem

        chip = str(_metal_mem._chip_name() or "").strip()
        det = f"{chip}, MPS" if chip else "Apple Silicon MPS"
        _afm_backends.emit_startup_banner("metal", det)
    except Exception:
        pass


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
        _emit_mps_startup_banner()
        return torch.ops.ariax_formers_mps
    if not auto_build:
        raise RuntimeError("ariax_formers_mps extension is not loaded and auto_build=False.")
    res = build_metal_mps_backend(build_torch_ext=True)
    torch.ops.load_library(str(res.torch_ext))
    _emit_mps_startup_banner()
    return torch.ops.ariax_formers_mps
