# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Standalone CUDA environment detection & NVIDIA pip library preloader.

Provides standalone CUDA toolkit and NVIDIA pip-wheel discovery with zero
external coupling to ``bindcraft``.
"""
from __future__ import annotations

import contextlib
import contextvars
import ctypes
import importlib.metadata
import importlib.util
from pathlib import Path
import site
import sys
import sysconfig
from typing import Iterator

from ariax_formers.core.env import get_env_str, is_disabled

_NVIDIA_LIBS_PRELOADED = False
_BACKEND_CACHE_KEY: tuple[object, ...] | None = None
_BACKEND_CACHE_VAL: bool = False

_FAST_KERNELS_OVERRIDE: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "afm_fast_kernels_override",
    default=None,
)

_NON_NVIDIA_MARKERS = (
    "metal",
    "amd",
    "radeon",
    "instinct",
    "rocm",
    "gfx",
    "apple",
    "intel",
    "arc",
)
_NVIDIA_MARKERS = (
    "nvidia",
    "geforce",
    "rtx",
    "tesla",
    "quadro",
    "a100",
    "h100",
    "h200",
    "b100",
    "b200",
    "l4",
    "l40",
    "t4",
    "v100",
    "gb10",
    "gb200",
)


def fast_kernels_enabled() -> bool:
    """Master switch for fast native kernels (``AFM_FAST_KERNELS`` / ``BC2_FAST_KERNELS``)."""
    if is_disabled():
        return False
    override = _FAST_KERNELS_OVERRIDE.get()
    if override is not None:
        return bool(override)
    raw = get_env_str("AFM_FAST_KERNELS", aliases=("TC2_FAST_KERNELS", "BC2_FAST_KERNELS"), default="1")
    return (raw or "1").strip().lower() not in {"0", "false", "f", "no", "n", "off"}


@contextlib.contextmanager
def fast_kernels_context(enabled: bool | None) -> Iterator[None]:
    """Temporarily override ``fast_kernels_enabled()`` in the current context."""
    tok = _FAST_KERNELS_OVERRIDE.set(enabled)
    try:
        yield
    finally:
        _FAST_KERNELS_OVERRIDE.reset(tok)


def installed_cuda_major(*, allow_torch_import: bool = True) -> int | None:
    """Detect installed NVIDIA pip wheel CUDA major version (13, 12, or None)."""
    for mod, major in (
        ("jax_plugins.xla_cuda13", 13),
        ("jax_plugins.xla_cuda12", 12),
    ):
        try:
            if importlib.util.find_spec(mod) is not None:
                return major
        except Exception:
            pass

    for dist_name, major in (
        ("jax-cuda13-plugin", 13),
        ("cuequivariance-ops-jax-cu13", 13),
        ("nvidia-cuda-runtime-cu13", 13),
        ("jax-cuda12-plugin", 12),
        ("cuequivariance-ops-jax-cu12", 12),
        ("nvidia-cuda-runtime-cu12", 12),
    ):
        try:
            importlib.metadata.version(dist_name)
            return major
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue

    torch_mod = None
    if allow_torch_import:
        try:
            import torch  # type: ignore

            torch_mod = torch
        except Exception:
            torch_mod = None
    else:
        torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            cuda_ver = getattr(getattr(torch_mod, "version", None), "cuda", None)
            if cuda_ver:
                return int(str(cuda_ver).split(".", 1)[0])
        except Exception:
            pass

    return None


def _nvidia_site_roots() -> list[Path]:
    roots: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        try:
            rp = p.resolve()
        except OSError:
            return
        if rp.is_dir() and rp not in seen:
            seen.add(rp)
            roots.append(rp)

    try:
        import nvidia  # type: ignore

        for entry in getattr(nvidia, "__path__", ()):
            _add(Path(entry))
    except Exception:
        pass

    candidates: list[str] = []
    paths = sysconfig.get_paths()
    for key in ("purelib", "platlib"):
        val = paths.get(key)
        if val:
            candidates.append(val)
    try:
        candidates.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            candidates.append(user_site)
    except Exception:
        pass

    for base in candidates:
        _add(Path(base) / "nvidia")

    return roots


def preload_nvidia_pip_libs(*, allow_torch_import: bool = True) -> None:
    """Public wrapper preloading NVIDIA pip-wheel shared libraries when present."""
    if allow_torch_import:
        _preload_nvidia_pip_libs()
    else:
        _preload_nvidia_pip_libs(allow_torch_import=False)


def _preload_nvidia_pip_libs(*, allow_torch_import: bool = True) -> None:
    """Idempotently preload NVIDIA pip shared libs with ``RTLD_GLOBAL`` in strict order."""
    global _NVIDIA_LIBS_PRELOADED
    if _NVIDIA_LIBS_PRELOADED:
        return

    cuda_major = installed_cuda_major(allow_torch_import=allow_torch_import)
    if allow_torch_import or cuda_major is not None:
        _NVIDIA_LIBS_PRELOADED = True
    if cuda_major == 13:
        load_specs = (
            ("cu13/lib", "libnvJitLink.so*"),
            ("cu13/lib", "libnvrtc-builtins.so*"),
            ("cu13/lib", "libnvrtc.so*"),
            ("cu13/lib", "libcudart.so*"),
            ("cu13/lib", "libcublasLt.so*"),
            ("cu13/lib", "libcublas.so*"),
        )
    else:
        load_specs = (
            ("nvjitlink/lib", "libnvJitLink.so*"),
            ("cuda_nvrtc/lib", "libnvrtc-builtins.so*"),
            ("cuda_nvrtc/lib", "libnvrtc.so*"),
            ("cuda_runtime/lib", "libcudart.so*"),
            ("cublas/lib", "libcublasLt.so*"),
            ("cublas/lib", "libcublas.so*"),
        )

    roots = _nvidia_site_roots()
    if not roots:
        return

    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    for subdir, pattern in load_specs:
        loaded = False
        for root in roots:
            lib_dir = root / subdir
            if not lib_dir.is_dir():
                continue
            matches = sorted(
                p for p in lib_dir.glob(pattern) if ".alt" not in p.name and p.is_file()
            )
            for lib_path in matches:
                try:
                    ctypes.CDLL(str(lib_path), mode=rtld_global)
                    loaded = True
                    break
                except OSError:
                    continue
            if loaded:
                break


def _parse_cc(raw: object) -> tuple[int, int]:
    if raw is None:
        return (0, 0)
    if isinstance(raw, (tuple, list)) and len(raw) >= 2:
        try:
            return (int(raw[0]), int(raw[1]))
        except (TypeError, ValueError):
            return (0, 0)
    if isinstance(raw, int):
        if raw >= 10:
            return divmod(raw, 10)
        return (0, 0)
    if isinstance(raw, str):
        s = raw.strip()
        if "." in s:
            parts = s.split(".", 1)
            try:
                return (int(parts[0]), int(parts[1]))
            except ValueError:
                return (0, 0)
        try:
            iv = int(s)
            return divmod(iv, 10) if iv >= 10 else (0, 0)
        except ValueError:
            return (0, 0)
    return (0, 0)


def is_cuda_backend() -> bool:
    """Fail-closed check that active JAX default backend is an NVIDIA CUDA GPU."""
    global _BACKEND_CACHE_KEY, _BACKEND_CACHE_VAL
    try:
        import jax  # type: ignore
    except Exception:
        return False

    try:
        default_dev = getattr(getattr(jax, "config", None), "jax_default_device", None)
    except Exception:
        default_dev = None
    if default_dev is not None:
        backend = str(getattr(default_dev, "platform", "") or "").lower()
        if backend not in ("gpu", "cuda"):
            return False
        devs = [default_dev]
    else:
        try:
            backend = str(jax.default_backend()).lower()
        except Exception:
            return False
        if backend not in ("gpu", "cuda"):
            return False
        try:
            devs = list(jax.devices())
        except Exception:
            return False

    sig = tuple(
        (
            str(getattr(d, "platform", "")).lower(),
            str(getattr(d, "device_kind", "")).lower(),
            getattr(d, "compute_capability", None),
            str(getattr(getattr(d, "client", None), "platform_version", "")).lower(),
        )
        for d in devs
    )
    cache_key = (jax.default_backend, jax.devices, default_dev is not None, backend, sig)
    if _BACKEND_CACHE_KEY == cache_key:
        return _BACKEND_CACHE_VAL

    ok = False
    for platform, kind, cc, plat_ver in sig:
        if any(m in kind for m in _NON_NVIDIA_MARKERS):
            ok = False
            break
        if any(m in plat_ver for m in ("rocm", "hip", "metal")):
            ok = False
            break
        if (
            platform == "cuda"
            or cc is not None
            or any(m in kind for m in _NVIDIA_MARKERS)
            or "cuda" in plat_ver
        ):
            ok = True

    _BACKEND_CACHE_KEY = cache_key
    _BACKEND_CACHE_VAL = ok
    return ok


def cuda_compute_capability() -> tuple[int, int]:
    """Return ``(major, minor)`` compute capability of the active NVIDIA CUDA GPU."""
    # Primary path: JAX active default device or GPU device 0.
    try:
        import jax  # type: ignore

        dev = getattr(getattr(jax, "config", None), "jax_default_device", None)
        if dev is None or str(getattr(dev, "platform", "")).lower() not in ("gpu", "cuda"):
            gpu_devs = jax.devices("gpu")
            dev = gpu_devs[0] if gpu_devs else None
        if dev is not None:
            cc = _parse_cc(getattr(dev, "compute_capability", None))
            if cc != (0, 0):
                return cc
    except Exception:
        pass

    # Secondary path: PyTorch CUDA device capability (Phase 2 / non-JAX callers).
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            maj, mn = torch.cuda.get_device_capability(0)
            return (int(maj), int(mn))
    except Exception:
        pass

    return (0, 0)
