# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""JAX XLA FFI bindings, pure-NumPy slab packer, and CPU reference for native MPNN.

Wraps the thin XLA FFI handler ``afm_jax_mpnn_sample_fwd`` exported by
``csrc/jax_ffi/afm_jax_mpnn_ffi.cpp`` (calling ``afm_mpnn_sample_fwd`` in
``libariax_formers_core``). Supports ``ProteinMPNN``, ``SolubleMPNN``, and
``LigandMPNN``-layout weight dicts converted from PyTorch or Haiku/ColabDesign.

Architectural invariants:
  - ZERO ``torch`` imports anywhere in this module.
  - ZERO eager ``jax`` imports or ``jax.devices()`` initialization on import.
  - Byte-for-byte slab layout parity with ``csrc/core/abi/afm_mpnn_api.h`` and
    ``ariax_formers.plugins.mpnn``.
  - ``mpnn_sample_fwd`` defaults to ``SampleMode.JAX_GUMBEL`` and falls back to
    an exact pure-NumPy reference implementation on CPU-only hosts or when
    ``libariax_formers_jax_ffi.so`` is unavailable.
"""
from __future__ import annotations

import ctypes
from enum import IntEnum, IntFlag
import glob
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from ariax_formers.core import env as _afm_env

AFM_MPNN_API_VERSION = 1
AFM_MPNN_ALIGN = 256
AFM_MPNN_MAX_BATCH = 64
AFM_MPNN_MAX_L = 2048
AFM_MPNN_MAX_K = 64
AFM_MPNN_C = 128
AFM_MPNN_FF = 512
AFM_MPNN_NUM_ENC = 3
AFM_MPNN_NUM_DEC = 3
AFM_MPNN_NUM_RBF = 16
AFM_MPNN_POS_BINS = 66
AFM_MPNN_EDGE_IN = 416
AFM_MPNN_VOCAB = 21
AFM_MPNN_SENTINEL_AA = 21
AFM_MPNN_LS_ROWS = 22

AFM_MPNN_SLAB_MAGIC0 = 0x504D4641  # "AFMP" little-endian
AFM_MPNN_SLAB_MAGIC1 = 0x3130304E  # "N001" little-endian
AFM_MPNN_FLAG_VALID_MASK = 0xFF
_SLAB_HEADER_BYTES = 256

MPNN_FFI_TARGETS: tuple[str, ...] = ("afm_jax_mpnn_sample_fwd",)

_VALID_ARCH_IDS: frozenset[int] = frozenset({0, 80, 86, 89, 90, 100, 120})
_CC_TO_ARCH_TAG: dict[tuple[int, int], str] = {
    (8, 0): "sm80",
    (8, 6): "sm86",
    (8, 9): "sm89",
    (9, 0): "sm90a",
    (12, 0): "sm120a",
}

_PAIR_U: tuple[int, ...] = (
    1, 0, 2, 3, 4, 1, 1, 1, 1, 0, 0, 0, 4, 4, 3, 0, 2, 3, 4, 2, 3, 4, 2, 3, 2
)
_PAIR_V: tuple[int, ...] = (
    1, 0, 2, 3, 4, 0, 2, 3, 4, 2, 3, 4, 2, 3, 2, 1, 1, 1, 1, 0, 0, 0, 4, 4, 3
)

_REGISTER_LOCK = threading.RLock()
_REGISTERED_TARGETS: dict[str, tuple[str, ...]] = {}
_LOADED_LIBS: dict[str, ctypes.CDLL] = {}
_LOADED_CORE_LIBS: dict[str, ctypes.CDLL] = {}


class SampleMode(IntEnum):
    """Exact mirror of ``AfmMpnnSampleMode`` in ``afm_mpnn_api.h``."""

    LIGAND = 0
    PROTEIN = 1
    JAX_GUMBEL = 2


class MpnnFlags(IntFlag):
    """Exact mirror of ``AFM_MPNN_FLAG_*`` in ``afm_mpnn_api.h``."""

    PRECISE_FP32 = 0
    SHARED_GRAPH = 1 << 0
    TIE_GROUPS = 1 << 1
    SIMULTANEOUS_GROUPS = 1 << 2
    EXTERNAL_NOISE = 1 << 3
    LIGAND_MODE = 1 << 4
    RETURN_LOG_PROBS = 1 << 5
    RETURN_PROBS = 1 << 6
    FAST_BF16 = 1 << 7


class _CAfmMpnnConfig(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("B", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("C", ctypes.c_uint32),
        ("num_enc", ctypes.c_uint32),
        ("num_dec", ctypes.c_uint32),
        ("num_rbf", ctypes.c_uint32),
        ("vocab", ctypes.c_uint32),
        ("sample_mode", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("flags", ctypes.c_uint64),
    ]


def _align256(n: int) -> int:
    return (int(n) + (AFM_MPNN_ALIGN - 1)) & ~(AFM_MPNN_ALIGN - 1)


def _split_u64(val: int, *, name: str = "value") -> tuple[np.int32, np.int32]:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    u = int(val)
    if u < 0 or u > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"{name}={u} out of uint64 range [0, 2^64 - 1]")
    lo = struct.unpack("<i", struct.pack("<I", u & 0xFFFFFFFF))[0]
    hi = struct.unpack("<i", struct.pack("<I", (u >> 32) & 0xFFFFFFFF))[0]
    return np.int32(lo), np.int32(hi)


def _i32(val: Any) -> np.int32:
    return np.int32(int(val))


def _f32(val: Any) -> np.float32:
    return np.float32(float(val))


def _erf_f32(x: np.ndarray) -> np.ndarray:
    """Exact libm ``erf`` in FP32 without requiring SciPy."""
    arr = np.asarray(x, dtype=np.float32)
    return np.frompyfunc(math.erf, 1, 1)(arr).astype(np.float32)


def _gelu_f32(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    inv_sqrt2 = np.float32(0.7071067811865475)
    return (np.float32(0.5) * arr * (np.float32(1.0) + _erf_f32(arr * inv_sqrt2))).astype(np.float32)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE RNE FP32 -> BF16 (uint16) matching ``mpnn_f32_to_bf16_bits``."""
    f = np.ascontiguousarray(arr, dtype=np.float32)
    u = f.view(np.uint32)
    is_nan = ((u & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) & ((u & np.uint32(0x007FFFFF)) != np.uint32(0))
    round_bias = np.uint32(0x00007FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    rounded = ((u + round_bias) >> np.uint32(16)).astype(np.uint16)
    nan_q = ((u >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_q, rounded)


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    u16 = np.ascontiguousarray(arr, dtype=np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _round_bf16_f32(arr: np.ndarray) -> np.ndarray:
    return _bf16_u16_to_f32(_f32_to_bf16_u16(arr))


# ---------------------------------------------------------------------------
# Lazy JAX / DSO discovery & XLA FFI registration (zero eager init)
# ---------------------------------------------------------------------------

def _lazy_jax() -> tuple[Any, Any]:
    import jax
    import jax.numpy as jnp

    return jax, jnp


def _detect_target_arch_tag() -> str | None:
    try:
        from ariax_formers.core import cuda_env as _cuda_env

        cc = tuple(_cuda_env.cuda_compute_capability())
        return _CC_TO_ARCH_TAG.get((int(cc[0]), int(cc[1])))
    except Exception:
        return None


def _filter_so_candidates(matches: Sequence[str]) -> list[str]:
    return sorted(
        {m for m in matches if not Path(m).name.endswith((".lock", ".tmp"))}
    )


def _pick_arch_matched_glob(directory: Path, target_arch: str | None) -> Path | None:
    if target_arch is not None:
        for pat in (
            f"libariax_formers_core_{target_arch}.so*",
            f"libariax_formers_core_{target_arch}_*.so*",
            f"libariax_formers_core_{target_arch}*.dylib",
        ):
            matches = _filter_so_candidates(glob.glob(str(directory / pat)))
            if matches:
                return Path(matches[-1])
        return None
    matches: list[str] = []
    for pat in ("libariax_formers_core*.so*", "libariax_formers_core*.dylib"):
        matches.extend(glob.glob(str(directory / pat)))
    unique = _filter_so_candidates(matches)
    return Path(unique[0]) if len(unique) == 1 else None


def _discover_core_so(explicit_path: str | Path | None = None) -> Path | None:
    if explicit_path is not None:
        p = Path(explicit_path)
        return p if p.is_file() else None
    env_override = _afm_env.get_env_str("AFM_CORE_SO", default=None)
    if env_override:
        p = Path(env_override)
        return p if p.is_file() else None
    target_arch = _detect_target_arch_tag()
    pkg_lib_dir = Path(__file__).resolve().parent.parent / "_lib"
    if pkg_lib_dir.is_dir():
        manifest_path = pkg_lib_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                core_candidates: list[Path] = []
                for entry in manifest.get("binaries", ()):
                    if not isinstance(entry, Mapping) or entry.get("kind") != "core":
                        continue
                    fname = entry.get("filename")
                    if not isinstance(fname, str) or Path(fname).name != fname:
                        continue
                    cand = pkg_lib_dir / fname
                    if not cand.is_file():
                        continue
                    if target_arch is not None:
                        if entry.get("arch_tag") == target_arch:
                            return cand
                    else:
                        core_candidates.append(cand)
                if target_arch is None and len(core_candidates) == 1:
                    return core_candidates[0]
            except Exception:
                pass
        else:
            found = _pick_arch_matched_glob(pkg_lib_dir, target_arch)
            if found is not None:
                return found
    cache_dir = Path(_afm_env.cache_root()) / "cuda_trunk"
    if cache_dir.is_dir():
        found = _pick_arch_matched_glob(cache_dir, target_arch)
        if found is not None:
            return found
    return None


def _select_jax_ffi_so(
    matches: Sequence[str],
    *,
    arch_tag: str | None,
    jax_tag: str | None,
) -> Path | None:
    if not matches:
        return None
    cands = [Path(m) for m in sorted(matches)]
    if arch_tag is not None:
        arch_tok = f"_{arch_tag}_"
        cands = [p for p in cands if arch_tok in p.name]
    if jax_tag is not None:
        jax_tok = f"_{jax_tag}_"
        cands = [p for p in cands if jax_tok in p.name]
    if not cands:
        return None
    return cands[-1]


def _is_jax_tracer(x: Any) -> bool:
    jax_mod = sys.modules.get("jax")
    if jax_mod is None:
        return False
    core = getattr(jax_mod, "core", None)
    tracer_cls = getattr(core, "Tracer", None)
    return bool(tracer_cls is not None and isinstance(x, tracer_cls))


def _validate_tied_csr_host(
    group_offsets: Any,
    group_nodes: Any,
    *,
    length: int,
    num_groups: int,
) -> None:
    if _is_jax_tracer(group_offsets) or _is_jax_tracer(group_nodes):
        return
    if not isinstance(group_offsets, np.ndarray) or not isinstance(group_nodes, np.ndarray):
        return
    off = np.asarray(group_offsets, dtype=np.int64)
    nod = np.asarray(group_nodes, dtype=np.int64)
    if off.shape != (num_groups + 1,) or int(off[0]) != 0 or int(off[-1]) != length:
        raise ValueError(
            f"group_offsets must start at 0 and end at L={length}, got [{int(off[0])}, ..., {int(off[-1])}]"
        )
    if bool(np.any(off[1:] <= off[:-1])):
        raise ValueError("group_offsets must be strictly increasing (non-empty CSR groups)")
    if nod.shape != (length,):
        raise ValueError(f"group_nodes must have shape ({length},), got {tuple(nod.shape)}")
    if not np.array_equal(np.sort(nod), np.arange(length, dtype=np.int64)):
        raise ValueError(f"group_nodes must be a valid permutation of 0..{length - 1}")


def _discover_jax_ffi_so(explicit_path: str | Path | None = None) -> Path | None:
    if explicit_path is not None:
        p = Path(explicit_path)
        return p if p.is_file() else None
    env_override = _afm_env.get_env_str("AFM_JAX_FFI_SO", default=None)
    if env_override:
        p = Path(env_override)
        return p if p.is_file() else None
    pkg_lib_dir = Path(__file__).resolve().parent.parent / "_lib"
    wheel_so = pkg_lib_dir / "libariax_formers_jax_ffi.so"
    if wheel_so.is_file():
        return wheel_so
    cache_dir = Path(_afm_env.cache_root()) / "cuda_trunk"
    if cache_dir.is_dir():
        matches = _filter_so_candidates(glob.glob(str(cache_dir / "libariax_formers_jax_ffi*.so")))
        if matches:
            arch_tag: str | None = None
            jax_tag: str | None = None
            try:
                from ariax_formers.core import cuda_env as _cuda_env
                from ariax_formers.jax import build as _jax_build

                cc = _cuda_env.cuda_compute_capability()
                if cc is not None:
                    arch_tag, _ = _jax_build.arch_flags(cc)
                jax_tag = _jax_build._sanitize_tag(_jax_build._jax_version_tag())
            except Exception:
                pass
            return _select_jax_ffi_so(matches, arch_tag=arch_tag, jax_tag=jax_tag)
    return None


def _load_core_lib(so_path: str | Path | None = None) -> ctypes.CDLL | None:
    with _REGISTER_LOCK:
        resolved = _discover_core_so(so_path)
        if resolved is None:
            return None
        key = str(resolved.resolve())
        lib = _LOADED_CORE_LIBS.get(key)
        if lib is not None:
            return lib
        try:
            from ariax_formers.core import cuda_env as _cuda_env

            _cuda_env.preload_nvidia_pip_libs()
        except Exception:
            pass
        try:
            rtld_local = getattr(ctypes, "RTLD_LOCAL", 0)
            lib = ctypes.CDLL(key, mode=rtld_local)
        except OSError:
            return None
        api_ver = getattr(lib, "afm_mpnn_api_version", None)
        query_fn = getattr(lib, "afm_mpnn_query_sizes", None)
        if api_ver is None or query_fn is None:
            return None
        api_ver.argtypes = []
        api_ver.restype = ctypes.c_uint32
        query_fn.argtypes = [
            ctypes.POINTER(_CAfmMpnnConfig),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        query_fn.restype = ctypes.c_int32
        if int(api_ver()) != AFM_MPNN_API_VERSION:
            return None
        _LOADED_CORE_LIBS[key] = lib
        return lib


def _load_ffi_lib(so_path: str | Path | None = None) -> ctypes.CDLL | None:
    with _REGISTER_LOCK:
        resolved = _discover_jax_ffi_so(so_path)
        if resolved is None:
            return None
        key = str(resolved.resolve())
        lib = _LOADED_LIBS.get(key)
        if lib is not None:
            return lib
        try:
            from ariax_formers.core import cuda_env as _cuda_env

            _cuda_env.preload_nvidia_pip_libs()
        except Exception:
            pass
        _load_core_lib()
        try:
            rtld_local = getattr(ctypes, "RTLD_LOCAL", 0)
            lib = ctypes.CDLL(key, mode=rtld_local)
        except OSError:
            return None
        _LOADED_LIBS[key] = lib
        return lib


def _has_cuda_backend(jax_mod: Any) -> bool:
    try:
        devs = jax_mod.devices()
    except Exception:
        return False
    return any(getattr(d, "platform", "") in ("gpu", "cuda") for d in devs)


def _has_jax_installed() -> bool:
    try:
        return importlib.util.find_spec("jax") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def is_jax_mpnn_available(
    so_path: str | Path | None = None,
    *,
    check_devices: bool = False,
) -> bool:
    """Return True if JAX and ``afm_jax_mpnn_sample_fwd`` are available.

    Never imports ``torch`` and never calls ``jax.devices()`` unless
    ``check_devices=True`` (safe to probe on CPU-only or uninitialized hosts).
    """
    resolved = _discover_jax_ffi_so(so_path)
    if resolved is None:
        return False
    if not _has_jax_installed():
        return False
    lib = _load_ffi_lib(resolved)
    if lib is None or getattr(lib, MPNN_FFI_TARGETS[0], None) is None:
        return False
    if check_devices:
        jax, _ = _lazy_jax()
        return _has_cuda_backend(jax)
    return True


def register_mpnn_ffi_capsules(
    capsules: Mapping[str, Any],
    *,
    platform: str = "CUDA",
) -> tuple[str, ...]:
    """Register explicit ``afm_jax_mpnn_*`` PyCapsules with ``jax.ffi``."""
    try:
        import jax.ffi  # type: ignore
    except Exception:
        return ()
    registered: list[str] = []
    with _REGISTER_LOCK:
        for name in MPNN_FFI_TARGETS:
            cap = capsules.get(name)
            if cap is None:
                continue
            jax.ffi.register_ffi_target(name, cap, platform=platform)
            registered.append(name)
        if len(registered) == len(MPNN_FFI_TARGETS):
            _REGISTERED_TARGETS[platform] = tuple(registered)
    return tuple(registered)


def ensure_mpnn_ffi_registered(
    so_path: str | Path | None = None,
    *,
    platform: str = "CUDA",
    require_cuda_device: bool = True,
) -> tuple[str, ...]:
    """Lazily load ``libariax_formers_jax_ffi.so`` and register ``afm_jax_mpnn_*`` targets.

    Returns ``()`` cleanly on CPU-only hosts, when JAX is unavailable, or when
    the native FFI shared library is absent or lacks ``afm_jax_mpnn_sample_fwd``.
    """
    with _REGISTER_LOCK:
        existing = _REGISTERED_TARGETS.get(platform)
        if existing and so_path is None:
            return existing
        resolved = _discover_jax_ffi_so(so_path)
        if resolved is None:
            return ()
        if not _has_jax_installed():
            return ()
        try:
            jax, _ = _lazy_jax()
            import jax.ffi  # type: ignore
        except Exception:
            return ()
        if require_cuda_device and platform.upper() in ("CUDA", "GPU") and not _has_cuda_backend(jax):
            return ()
        lib = _load_ffi_lib(resolved)
        if lib is None:
            return ()
        registered: list[str] = []
        for sym in MPNN_FFI_TARGETS:
            fn = getattr(lib, sym, None)
            if fn is None:
                continue
            jax.ffi.register_ffi_target(sym, jax.ffi.pycapsule(fn), platform=platform)
            registered.append(sym)
        if len(registered) == len(MPNN_FFI_TARGETS):
            _REGISTERED_TARGETS[platform] = tuple(registered)
        return tuple(registered)


def _should_use_ffi(use_ffi: bool | None) -> bool:
    if use_ffi is False:
        return False
    if not _afm_env.native_trunk_enabled():
        if use_ffi is True:
            raise RuntimeError(
                "Requested native CUDA MPNN FFI, but native trunk execution is disabled."
            )
        return False
    targets = ensure_mpnn_ffi_registered(platform="CUDA")
    if len(targets) != len(MPNN_FFI_TARGETS):
        if use_ffi is True:
            raise RuntimeError(
                "Requested native CUDA MPNN FFI, but afm_jax_mpnn_sample_fwd is unavailable."
            )
        return False
    return True


# ---------------------------------------------------------------------------
# Exact slab offset table, workspace sizing, and pure-NumPy weight packing
# ---------------------------------------------------------------------------

def compute_mpnn_slab_offsets(*, is_bf16: bool = False) -> dict[str, Any]:
    """Return exact 256B-aligned offsets matching ``afm_mpnn_slab_offsets()``."""
    mb = 2 if is_bf16 else 4
    cur = _SLAB_HEADER_BYTES

    def alloc(nbytes: int) -> int:
        nonlocal cur
        off = cur
        cur += _align256(nbytes)
        return off

    out: dict[str, Any] = {
        "is_bf16": bool(is_bf16),
        "pos_lut": alloc(AFM_MPNN_POS_BINS * AFM_MPNN_NUM_RBF * 4),
        "edge_embed_w": alloc(AFM_MPNN_EDGE_IN * AFM_MPNN_C * mb),
        "norm_edges_w": alloc(AFM_MPNN_C * 4),
        "norm_edges_b": alloc(AFM_MPNN_C * 4),
        "w_e_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
        "w_e_b": alloc(AFM_MPNN_C * 4),
        "w_s": alloc(AFM_MPNN_VOCAB * AFM_MPNN_C * 4),
        "enc": [],
        "dec": [],
    }
    for _ in range(AFM_MPNN_NUM_ENC):
        out["enc"].append(
            {
                "w1_self_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "w1_edge_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "w1_nbr_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b1": alloc(AFM_MPNN_C * 4),
                "w2_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b2": alloc(AFM_MPNN_C * 4),
                "w3_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b3": alloc(AFM_MPNN_C * 4),
                "norm1_w": alloc(AFM_MPNN_C * 4),
                "norm1_b": alloc(AFM_MPNN_C * 4),
                "dense_in_w": alloc(AFM_MPNN_C * AFM_MPNN_FF * mb),
                "dense_in_b": alloc(AFM_MPNN_FF * 4),
                "dense_out_w": alloc(AFM_MPNN_FF * AFM_MPNN_C * mb),
                "dense_out_b": alloc(AFM_MPNN_C * 4),
                "norm2_w": alloc(AFM_MPNN_C * 4),
                "norm2_b": alloc(AFM_MPNN_C * 4),
                "w11_self_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "w11_edge_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "w11_nbr_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b11": alloc(AFM_MPNN_C * 4),
                "w12_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b12": alloc(AFM_MPNN_C * 4),
                "w13_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b13": alloc(AFM_MPNN_C * 4),
                "norm3_w": alloc(AFM_MPNN_C * 4),
                "norm3_b": alloc(AFM_MPNN_C * 4),
            }
        )
    for _ in range(AFM_MPNN_NUM_DEC):
        out["dec"].append(
            {
                "w1_vi_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "w1_e_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "w1_vj_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b1": alloc(AFM_MPNN_C * 4),
                "l_s": alloc(AFM_MPNN_LS_ROWS * AFM_MPNN_C * mb),
                "w2_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b2": alloc(AFM_MPNN_C * 4),
                "w3_w": alloc(AFM_MPNN_C * AFM_MPNN_C * mb),
                "b3": alloc(AFM_MPNN_C * 4),
                "norm1_w": alloc(AFM_MPNN_C * 4),
                "norm1_b": alloc(AFM_MPNN_C * 4),
                "dense_in_w": alloc(AFM_MPNN_C * AFM_MPNN_FF * mb),
                "dense_in_b": alloc(AFM_MPNN_FF * 4),
                "dense_out_w": alloc(AFM_MPNN_FF * AFM_MPNN_C * mb),
                "dense_out_b": alloc(AFM_MPNN_C * 4),
                "norm2_w": alloc(AFM_MPNN_C * 4),
                "norm2_b": alloc(AFM_MPNN_C * 4),
            }
        )
    out["w_out_w"] = alloc(AFM_MPNN_C * AFM_MPNN_VOCAB * mb)
    out["w_out_b"] = alloc(AFM_MPNN_VOCAB * 4)
    out["slab_bytes"] = cur
    return out


def compute_mpnn_ws_bytes(
    B: int,
    L: int,
    K: int,
    *,
    shared_graph: bool = True,
    is_bf16: bool = False,
) -> int:
    """Exact mirror of ``mpnn_compute_ws_layout()`` in ``mpnn_sample_tu.cu``."""
    b = int(B)
    length = int(L)
    k = int(K)
    if b <= 0 or b > AFM_MPNN_MAX_BATCH:
        raise ValueError(f"B={b} out of range [1..{AFM_MPNN_MAX_BATCH}]")
    if length <= 0 or length > AFM_MPNN_MAX_L:
        raise ValueError(f"L={length} out of range [1..{AFM_MPNN_MAX_L}]")
    if k <= 0 or k > AFM_MPNN_MAX_K or k > length:
        raise ValueError(f"K={k} out of range [1..min({AFM_MPNN_MAX_K}, {length})]")
    g = 1 if shared_graph else b
    c = AFM_MPNN_C
    ab = 2 if is_bf16 else 4
    gl = g * length
    glk = gl * k
    glkc = glk * c
    glc = gl * c
    bl = b * length
    blc = bl * c
    return (
        _align256(gl * 12)
        + _align256(glk * 4)
        + _align256(glc * ab)
        + _align256(glc * 4)
        + _align256(glc * 4)
        + _align256(glc * ab)
        + _align256(glkc * ab)
        + _align256(glk * 4)
        + _align256(3 * glkc * ab)
        + _align256(3 * glc * ab)
        + _align256(2 * blc * ab)
        + _align256(3 * blc * ab)
        + _align256(bl * 4)
        + _align256(bl * 4)
    )


def query_mpnn_sizes(
    B: int,
    L: int,
    K: int,
    *,
    shared_graph: bool = True,
    is_bf16: bool = False,
    sample_mode: SampleMode | int = SampleMode.JAX_GUMBEL,
    arch_id: int = 0,
    scale: float = 30.0,
    eps: float = 1e-5,
    core_so_path: str | Path | None = None,
) -> dict[str, int]:
    """Query exact 256B-aligned ``(slab_bytes, ws_bytes)`` from core DSO or mirror."""
    flags = int(MpnnFlags.SHARED_GRAPH if shared_graph else 0)
    if is_bf16:
        flags |= int(MpnnFlags.FAST_BF16)
    lib = _load_core_lib(core_so_path)
    if lib is not None:
        cfg = _CAfmMpnnConfig(
            struct_bytes=ctypes.sizeof(_CAfmMpnnConfig),
            version=AFM_MPNN_API_VERSION,
            arch_id=int(arch_id),
            B=int(B),
            L=int(L),
            K=int(K),
            C=AFM_MPNN_C,
            num_enc=AFM_MPNN_NUM_ENC,
            num_dec=AFM_MPNN_NUM_DEC,
            num_rbf=AFM_MPNN_NUM_RBF,
            vocab=AFM_MPNN_VOCAB,
            sample_mode=int(sample_mode),
            scale=float(scale),
            eps=float(eps),
            flags=flags,
        )
        slab_b = ctypes.c_uint64(0)
        ws_b = ctypes.c_uint64(0)
        rc = int(lib.afm_mpnn_query_sizes(ctypes.byref(cfg), ctypes.byref(slab_b), ctypes.byref(ws_b)))
        if rc != 0:
            raise ValueError(f"afm_mpnn_query_sizes failed with status {rc}")
        return {"slab_bytes": int(slab_b.value), "ws_bytes": int(ws_b.value)}
    return {
        "slab_bytes": int(compute_mpnn_slab_offsets(is_bf16=is_bf16)["slab_bytes"]),
        "ws_bytes": compute_mpnn_ws_bytes(B, L, K, shared_graph=shared_graph, is_bf16=is_bf16),
    }


def _layer_state_specs() -> list[tuple[str, tuple[int, ...], str]]:
    """Return ``(canonical_key, pytorch_shape, kind)`` for every slab parameter."""
    specs: list[tuple[str, tuple[int, ...], str]] = [
        ("features.embeddings.linear.weight", (16, 66), "linear"),
        ("features.embeddings.linear.bias", (16,), "vec"),
        ("features.edge_embedding.weight", (128, 416), "linear"),
        ("features.norm_edges.weight", (128,), "norm_scale"),
        ("features.norm_edges.bias", (128,), "norm_offset"),
        ("W_e.weight", (128, 128), "linear"),
        ("W_e.bias", (128,), "vec"),
        ("W_s.weight", (21, 128), "embed"),
        ("W_out.weight", (21, 128), "linear"),
        ("W_out.bias", (21,), "vec"),
    ]
    for l in range(AFM_MPNN_NUM_ENC):
        p = f"encoder_layers.{l}"
        specs.extend(
            [
                (f"{p}.W1.weight", (128, 384), "linear"),
                (f"{p}.W1.bias", (128,), "vec"),
                (f"{p}.W2.weight", (128, 128), "linear"),
                (f"{p}.W2.bias", (128,), "vec"),
                (f"{p}.W3.weight", (128, 128), "linear"),
                (f"{p}.W3.bias", (128,), "vec"),
                (f"{p}.norm1.weight", (128,), "norm_scale"),
                (f"{p}.norm1.bias", (128,), "norm_offset"),
                (f"{p}.dense.W_in.weight", (512, 128), "linear"),
                (f"{p}.dense.W_in.bias", (512,), "vec"),
                (f"{p}.dense.W_out.weight", (128, 512), "linear"),
                (f"{p}.dense.W_out.bias", (128,), "vec"),
                (f"{p}.norm2.weight", (128,), "norm_scale"),
                (f"{p}.norm2.bias", (128,), "norm_offset"),
                (f"{p}.W11.weight", (128, 384), "linear"),
                (f"{p}.W11.bias", (128,), "vec"),
                (f"{p}.W12.weight", (128, 128), "linear"),
                (f"{p}.W12.bias", (128,), "vec"),
                (f"{p}.W13.weight", (128, 128), "linear"),
                (f"{p}.W13.bias", (128,), "vec"),
                (f"{p}.norm3.weight", (128,), "norm_scale"),
                (f"{p}.norm3.bias", (128,), "norm_offset"),
            ]
        )
    for l in range(AFM_MPNN_NUM_DEC):
        p = f"decoder_layers.{l}"
        specs.extend(
            [
                (f"{p}.W1.weight", (128, 512), "linear"),
                (f"{p}.W1.bias", (128,), "vec"),
                (f"{p}.W2.weight", (128, 128), "linear"),
                (f"{p}.W2.bias", (128,), "vec"),
                (f"{p}.W3.weight", (128, 128), "linear"),
                (f"{p}.W3.bias", (128,), "vec"),
                (f"{p}.norm1.weight", (128,), "norm_scale"),
                (f"{p}.norm1.bias", (128,), "norm_offset"),
                (f"{p}.dense.W_in.weight", (512, 128), "linear"),
                (f"{p}.dense.W_in.bias", (512,), "vec"),
                (f"{p}.dense.W_out.weight", (128, 512), "linear"),
                (f"{p}.dense.W_out.bias", (128,), "vec"),
                (f"{p}.norm2.weight", (128,), "norm_scale"),
                (f"{p}.norm2.bias", (128,), "norm_offset"),
            ]
        )
    return specs


_ALL_STATE_SPECS: tuple[tuple[str, tuple[int, ...], str], ...] = tuple(_layer_state_specs())


def _flatten_param_dict(weights: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for k, v in weights.items():
        full = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            flat.update(_flatten_param_dict(v, full))
        else:
            flat[full] = v
    return flat


def _to_f32_ndarray(name: str, val: Any) -> np.ndarray:
    arr = np.asarray(val)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"MPNN param {name!r} has non-float dtype {arr.dtype}")
    f32 = np.asarray(arr, dtype=np.float32)
    if not bool(np.all(np.isfinite(f32))):
        raise ValueError(f"MPNN param {name!r} contains non-finite values")
    return f32


def _extract_weight_arrays(
    weights: Mapping[str, Any],
    *,
    layout: str = "auto",
) -> dict[str, np.ndarray]:
    if layout not in ("auto", "pytorch", "haiku"):
        raise ValueError(f"layout must be 'auto', 'pytorch', or 'haiku'; got {layout!r}")
    flat = _flatten_param_dict(weights)
    has_pt = any(k in flat for k in ("W_e.weight", "encoder_layers.0.W1.weight", "features.edge_embedding.weight"))
    has_hk = any(k in flat for k in ("W_e.w", "encoder_layers.0.W1.w", "features.norm_edges.scale"))
    if layout == "auto":
        if has_pt and has_hk:
            raise ValueError("Ambiguous MPNN weight dict mixes PyTorch and Haiku leaf names")
        eff_layout = "haiku" if has_hk else "pytorch"
    else:
        eff_layout = layout

    out: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for key, pt_shape, kind in _ALL_STATE_SPECS:
        raw_key = key
        transpose = False
        if eff_layout == "haiku":
            if kind == "linear":
                cand = key[:-7] + ".w"
                if cand in flat:
                    raw_key = cand
                    transpose = True
                elif key in flat:
                    raw_key = key
                    transpose = True
            elif kind == "embed":
                cand = key[:-7] + ".embeddings"
                if cand in flat:
                    raw_key = cand
                elif key[:-7] + ".w" in flat:
                    raw_key = key[:-7] + ".w"
            elif kind == "vec":
                cand = key[:-5] + ".b"
                if cand in flat:
                    raw_key = cand
            elif kind == "norm_scale":
                cand = key[:-7] + ".scale"
                if cand in flat:
                    raw_key = cand
            elif kind == "norm_offset":
                cand = key[:-5] + ".offset"
                if cand in flat:
                    raw_key = cand
        if raw_key not in flat:
            missing.append(raw_key)
            continue
        arr = _to_f32_ndarray(raw_key, flat[raw_key])
        if transpose:
            expected_in_out = (pt_shape[1], pt_shape[0])
            if arr.shape != expected_in_out:
                raise ValueError(
                    f"MPNN param {raw_key!r} (haiku layout) has shape {arr.shape}, expected {expected_in_out}"
                )
            arr = np.ascontiguousarray(arr.T)
        elif arr.shape != pt_shape:
            raise ValueError(
                f"MPNN param {raw_key!r} has shape {arr.shape}, expected {pt_shape}"
            )
        out[key] = arr
    if missing:
        raise ValueError(f"MPNN weight dict missing required parameters: {missing[:4]}")
    return out


def _write_bytes_np(slab: np.ndarray, off: int, arr: np.ndarray) -> None:
    raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
    slab[off : off + raw.size] = raw


def _write_f32_np(slab: np.ndarray, off: int, arr: np.ndarray) -> None:
    _write_bytes_np(slab, off, np.ascontiguousarray(arr, dtype=np.float32))


def _write_mat_np(slab: np.ndarray, off: int, mat_out_in: np.ndarray, *, is_bf16: bool) -> None:
    """Write ``[out, in]`` matrix in slab layout (``[in, out]`` FP32 or ``[out, in]`` BF16)."""
    if is_bf16:
        _write_bytes_np(slab, off, _f32_to_bf16_u16(mat_out_in))
    else:
        _write_bytes_np(slab, off, np.ascontiguousarray(mat_out_in.T, dtype=np.float32))


def _read_f32_np(slab: np.ndarray, off: int, shape: tuple[int, ...]) -> np.ndarray:
    n = math.prod(shape)
    return np.frombuffer(slab, dtype=np.float32, count=n, offset=off).reshape(shape)


def _read_mat_out_in_np(
    slab: np.ndarray, off: int, out_dim: int, in_dim: int, *, is_bf16: bool
) -> np.ndarray:
    if is_bf16:
        u16 = np.frombuffer(slab, dtype=np.uint16, count=out_dim * in_dim, offset=off).reshape(out_dim, in_dim)
        return _bf16_u16_to_f32(u16)
    return np.frombuffer(slab, dtype=np.float32, count=in_dim * out_dim, offset=off).reshape(in_dim, out_dim).T


def _read_rows_mat_np(
    slab: np.ndarray, off: int, rows: int, cols: int, *, is_bf16: bool
) -> np.ndarray:
    if is_bf16:
        u16 = np.frombuffer(slab, dtype=np.uint16, count=rows * cols, offset=off).reshape(rows, cols)
        return _bf16_u16_to_f32(u16)
    return np.frombuffer(slab, dtype=np.float32, count=rows * cols, offset=off).reshape(rows, cols)


def pack_mpnn_weights(
    weights: Mapping[str, Any],
    *,
    is_bf16: bool = False,
    layout: str = "auto",
    return_offsets: bool = False,
    as_jax: bool = False,
) -> Any:
    """Pack a ProteinMPNN / SolubleMPNN weight dict into a 256B-aligned slab.

    Pure NumPy implementation (ZERO ``torch`` import required). Accepts either:
      - Flat or nested PyTorch-style dicts (``weight``/``bias``, ``[out, in]``)
      - Flat or nested Haiku/ColabDesign-style dicts (``w``/``b``/``scale``/``offset``,
        ``[in, out]`` linear matrices, ``W_s.embeddings`` or ``W_s.weight``)
    """
    tensors = _extract_weight_arrays(weights, layout=layout)
    offsets = compute_mpnn_slab_offsets(is_bf16=is_bf16)
    slab = np.zeros((offsets["slab_bytes"],), dtype=np.uint8)
    hdr = struct.pack(
        "<IIIIIIIIIIQ",
        AFM_MPNN_SLAB_MAGIC0,
        AFM_MPNN_SLAB_MAGIC1,
        AFM_MPNN_API_VERSION,
        1 if is_bf16 else 0,
        AFM_MPNN_C,
        AFM_MPNN_NUM_ENC,
        AFM_MPNN_NUM_DEC,
        AFM_MPNN_NUM_RBF,
        AFM_MPNN_VOCAB,
        0,
        offsets["slab_bytes"],
    )
    slab[: len(hdr)] = np.frombuffer(hdr, dtype=np.uint8)

    w_pos = tensors["features.embeddings.linear.weight"]
    b_pos = tensors["features.embeddings.linear.bias"]
    pos_lut = (w_pos.T + b_pos[None, :]).astype(np.float32)  # [66, 16]
    _write_f32_np(slab, offsets["pos_lut"], pos_lut)
    _write_mat_np(slab, offsets["edge_embed_w"], tensors["features.edge_embedding.weight"], is_bf16=is_bf16)
    _write_f32_np(slab, offsets["norm_edges_w"], tensors["features.norm_edges.weight"])
    _write_f32_np(slab, offsets["norm_edges_b"], tensors["features.norm_edges.bias"])
    _write_mat_np(slab, offsets["w_e_w"], tensors["W_e.weight"], is_bf16=is_bf16)
    _write_f32_np(slab, offsets["w_e_b"], tensors["W_e.bias"])
    w_s = tensors["W_s.weight"]
    _write_f32_np(slab, offsets["w_s"], w_s)

    for l in range(AFM_MPNN_NUM_ENC):
        p = f"encoder_layers.{l}"
        eo = offsets["enc"][l]
        w1 = tensors[f"{p}.W1.weight"]
        _write_mat_np(slab, eo["w1_self_w"], w1[:, 0:128], is_bf16=is_bf16)
        _write_mat_np(slab, eo["w1_edge_w"], w1[:, 128:256], is_bf16=is_bf16)
        _write_mat_np(slab, eo["w1_nbr_w"], w1[:, 256:384], is_bf16=is_bf16)
        _write_f32_np(slab, eo["b1"], tensors[f"{p}.W1.bias"])
        _write_mat_np(slab, eo["w2_w"], tensors[f"{p}.W2.weight"], is_bf16=is_bf16)
        _write_f32_np(slab, eo["b2"], tensors[f"{p}.W2.bias"])
        _write_mat_np(slab, eo["w3_w"], tensors[f"{p}.W3.weight"], is_bf16=is_bf16)
        _write_f32_np(slab, eo["b3"], tensors[f"{p}.W3.bias"])
        _write_f32_np(slab, eo["norm1_w"], tensors[f"{p}.norm1.weight"])
        _write_f32_np(slab, eo["norm1_b"], tensors[f"{p}.norm1.bias"])
        _write_mat_np(slab, eo["dense_in_w"], tensors[f"{p}.dense.W_in.weight"], is_bf16=is_bf16)
        _write_f32_np(slab, eo["dense_in_b"], tensors[f"{p}.dense.W_in.bias"])
        _write_mat_np(slab, eo["dense_out_w"], tensors[f"{p}.dense.W_out.weight"], is_bf16=is_bf16)
        _write_f32_np(slab, eo["dense_out_b"], tensors[f"{p}.dense.W_out.bias"])
        _write_f32_np(slab, eo["norm2_w"], tensors[f"{p}.norm2.weight"])
        _write_f32_np(slab, eo["norm2_b"], tensors[f"{p}.norm2.bias"])

        w11 = tensors[f"{p}.W11.weight"]
        _write_mat_np(slab, eo["w11_self_w"], w11[:, 0:128], is_bf16=is_bf16)
        _write_mat_np(slab, eo["w11_edge_w"], w11[:, 128:256], is_bf16=is_bf16)
        _write_mat_np(slab, eo["w11_nbr_w"], w11[:, 256:384], is_bf16=is_bf16)
        _write_f32_np(slab, eo["b11"], tensors[f"{p}.W11.bias"])
        _write_mat_np(slab, eo["w12_w"], tensors[f"{p}.W12.weight"], is_bf16=is_bf16)
        _write_f32_np(slab, eo["b12"], tensors[f"{p}.W12.bias"])
        _write_mat_np(slab, eo["w13_w"], tensors[f"{p}.W13.weight"], is_bf16=is_bf16)
        _write_f32_np(slab, eo["b13"], tensors[f"{p}.W13.bias"])
        _write_f32_np(slab, eo["norm3_w"], tensors[f"{p}.norm3.weight"])
        _write_f32_np(slab, eo["norm3_b"], tensors[f"{p}.norm3.bias"])

    for l in range(AFM_MPNN_NUM_DEC):
        p = f"decoder_layers.{l}"
        do = offsets["dec"][l]
        w1 = tensors[f"{p}.W1.weight"]
        w1_vi = w1[:, 0:128]
        w1_e = w1[:, 128:256]
        w1_s = w1[:, 256:384]
        w1_vj = w1[:, 384:512]
        _write_mat_np(slab, do["w1_vi_w"], w1_vi, is_bf16=is_bf16)
        _write_mat_np(slab, do["w1_e_w"], w1_e, is_bf16=is_bf16)
        _write_mat_np(slab, do["w1_vj_w"], w1_vj, is_bf16=is_bf16)
        _write_f32_np(slab, do["b1"], tensors[f"{p}.W1.bias"])

        l_s = np.zeros((AFM_MPNN_LS_ROWS, AFM_MPNN_C), dtype=np.float32)
        l_s[:AFM_MPNN_VOCAB] = w_s @ w1_s.T
        if is_bf16:
            _write_bytes_np(slab, do["l_s"], _f32_to_bf16_u16(l_s))
        else:
            _write_f32_np(slab, do["l_s"], l_s)

        _write_mat_np(slab, do["w2_w"], tensors[f"{p}.W2.weight"], is_bf16=is_bf16)
        _write_f32_np(slab, do["b2"], tensors[f"{p}.W2.bias"])
        _write_mat_np(slab, do["w3_w"], tensors[f"{p}.W3.weight"], is_bf16=is_bf16)
        _write_f32_np(slab, do["b3"], tensors[f"{p}.W3.bias"])
        _write_f32_np(slab, do["norm1_w"], tensors[f"{p}.norm1.weight"])
        _write_f32_np(slab, do["norm1_b"], tensors[f"{p}.norm1.bias"])
        _write_mat_np(slab, do["dense_in_w"], tensors[f"{p}.dense.W_in.weight"], is_bf16=is_bf16)
        _write_f32_np(slab, do["dense_in_b"], tensors[f"{p}.dense.W_in.bias"])
        _write_mat_np(slab, do["dense_out_w"], tensors[f"{p}.dense.W_out.weight"], is_bf16=is_bf16)
        _write_f32_np(slab, do["dense_out_b"], tensors[f"{p}.dense.W_out.bias"])
        _write_f32_np(slab, do["norm2_w"], tensors[f"{p}.norm2.weight"])
        _write_f32_np(slab, do["norm2_b"], tensors[f"{p}.norm2.bias"])

    _write_mat_np(slab, offsets["w_out_w"], tensors["W_out.weight"], is_bf16=is_bf16)
    _write_f32_np(slab, offsets["w_out_b"], tensors["W_out.bias"])

    out_slab: Any = slab
    if as_jax:
        _, jnp = _lazy_jax()
        out_slab = jnp.asarray(slab, dtype=jnp.uint8)
    if return_offsets:
        return out_slab, offsets
    return out_slab


# ---------------------------------------------------------------------------
# Tied CSR builder & bit-exact pure-NumPy reference implementation
# ---------------------------------------------------------------------------

def build_tied_csr(
    decoding_order_row0: Sequence[int],
    groups: Sequence[Sequence[int]],
    weights_map: Mapping[int, float] | Sequence[Sequence[float]] | Sequence[float] | None = None,
    length: int | None = None,
    *,
    divide_by_group_size: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build CSR tied decoding group arrays matching ``plugins.mpnn._build_tied_csr``."""
    eff_len = len(decoding_order_row0) if length is None else int(length)
    weight_by_res = [1.0] * eff_len
    if isinstance(weights_map, Mapping):
        for res_i, w in weights_map.items():
            if 0 <= int(res_i) < eff_len:
                weight_by_res[int(res_i)] = float(w)
    elif weights_map is not None:
        if (
            getattr(weights_map, "ndim", None) == 1
            or (
                isinstance(weights_map, Sequence)
                and not isinstance(weights_map, (str, bytes))
                and len(weights_map) > 0
                and not isinstance(weights_map[0], (Sequence, Mapping))
                and getattr(weights_map[0], "ndim", 0) == 0
            )
        ):
            for res_i, w in enumerate(weights_map):
                if 0 <= res_i < eff_len:
                    weight_by_res[res_i] = float(w)
        else:
            for grp, w_grp in zip(groups, weights_map):
                for res_i, w in zip(grp, w_grp):  # type: ignore[arg-type]
                    if 0 <= int(res_i) < eff_len:
                        weight_by_res[int(res_i)] = float(w)

    seen: set[int] = set()
    new_groups: list[list[int]] = []
    for t_dec in decoding_order_row0:
        t_int = int(t_dec)
        if t_int in seen:
            continue
        matched = next((list(g) for g in groups if t_int in g), None)
        grp_list = [int(x) for x in matched] if matched is not None else [t_int]
        new_groups.append(grp_list)
        seen.update(grp_list)

    offsets = [0]
    nodes: list[int] = []
    weights: list[float] = []
    for g_list in new_groups:
        denom = float(len(g_list)) if (divide_by_group_size and len(g_list) > 0) else 1.0
        for idx in g_list:
            nodes.append(idx)
            weights.append(weight_by_res[idx] / denom)
        offsets.append(len(nodes))

    return (
        np.asarray(offsets, dtype=np.int32),
        np.asarray(nodes, dtype=np.int32),
        np.asarray(weights, dtype=np.float32),
        np.asarray(list(itertools.chain(*new_groups)), dtype=np.int32),
    )


def _philox4x32_10(
    c0: int, c1: int, c2: int, c3: int, k0: int, k1: int
) -> tuple[int, int, int, int]:
    m0 = 0xD2511F53
    m1 = 0xCD9E8D57
    w0 = 0x9E3779B9
    w1 = 0xBB67AE85
    mask32 = 0xFFFFFFFF
    c0 &= mask32
    c1 &= mask32
    c2 &= mask32
    c3 &= mask32
    k0 &= mask32
    k1 &= mask32
    for _ in range(10):
        p0 = m0 * c0
        p1 = m1 * c2
        hi0 = (p0 >> 32) & mask32
        lo0 = p0 & mask32
        hi1 = (p1 >> 32) & mask32
        lo1 = p1 & mask32
        c0 = (hi1 ^ c1 ^ k0) & mask32
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & mask32
        c3 = lo0
        k0 = (k0 + w0) & mask32
        k1 = (k1 + w1) & mask32
    return c0, c1, c2, c3


def _philox_noise_row_np(b: int, grp: int, seed: int, rng_offset: int) -> np.ndarray:
    k0 = seed & 0xFFFFFFFF
    k1 = (seed >> 32) & 0xFFFFFFFF
    off_lo = rng_offset & 0xFFFFFFFF
    off_hi = (rng_offset >> 32) & 0xFFFFFFFF
    vals: list[float] = []
    for chunk in range(6):
        r0, r1, r2, r3 = _philox4x32_10(b, grp, off_lo + chunk, off_hi, k0, k1)
        for r in (r0, r1, r2, r3):
            if len(vals) < AFM_MPNN_VOCAB:
                vals.append(((r >> 8) + 0.5) * (1.0 / 16777216.0))
    return np.asarray(vals, dtype=np.float32)


def _linear_np(x: np.ndarray, w_out_in: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    y = np.matmul(x, w_out_in.T).astype(np.float32, copy=False)
    if b is not None:
        y = (y + b).astype(np.float32, copy=False)
    return y


def _layernorm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    diff = x - mean
    var = (diff * diff).mean(axis=-1, keepdims=True)
    return (diff / np.sqrt(var + np.float32(eps)) * w + b).astype(np.float32, copy=False)


def _softmax_np(x: np.ndarray) -> np.ndarray:
    xm = x - x.max(axis=-1, keepdims=True)
    ex = np.exp(xm)
    return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32, copy=False)


def _log_softmax_np(x: np.ndarray) -> np.ndarray:
    xm = x - x.max(axis=-1, keepdims=True)
    return (xm - np.log(np.exp(xm).sum(axis=-1, keepdims=True))).astype(np.float32, copy=False)


def _rbf_np(dist: np.ndarray) -> np.ndarray:
    mu = np.linspace(2.0, 22.0, AFM_MPNN_NUM_RBF, dtype=np.float32)
    z = (dist[..., None] - mu) * np.float32(0.8)
    return np.exp(-(z * z)).astype(np.float32, copy=False)


def _deterministic_knn_np(ca: np.ndarray, mask: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    g_sz, length, _ = ca.shape
    d_nbr_out = np.empty((g_sz, length, k), dtype=np.float32)
    e_idx_out = np.empty((g_sz, length, k), dtype=np.int32)
    for g in range(g_sz):
        ca_g = ca[g]
        m_g = mask[g]
        d2 = np.sum((ca_g[:, None, :] - ca_g[None, :, :]) ** 2, axis=-1)
        m2 = m_g[:, None] * m_g[None, :]
        d_raw = (m2 * np.sqrt(d2 + np.float32(1e-6))).astype(np.float32)
        d_max = d_raw.max(axis=-1, keepdims=True)
        d_adj = d_raw + (np.float32(1.0) - m2) * d_max
        for i in range(length):
            if float(m_g[i]) == 0.0:
                e_idx_out[g, i] = np.arange(k, dtype=np.int32)
                d_nbr_out[g, i] = 0.0
            else:
                order = np.argsort(d_adj[i], kind="stable")[:k].astype(np.int32)
                e_idx_out[g, i] = order
                d_nbr_out[g, i] = d_adj[i, order]
    return d_nbr_out, e_idx_out


def mpnn_encode_numpy(
    slab: np.ndarray,
    X_backbone: np.ndarray,
    mask: np.ndarray,
    residue_idx: np.ndarray,
    chain_labels: np.ndarray,
    *,
    k_neighbors: int = 48,
    is_bf16: bool = False,
    scale: float = 30.0,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact pure-NumPy reference for Stage 1+2 directly from a packed MPNN slab."""
    slab_u8 = np.ascontiguousarray(slab, dtype=np.uint8)
    off = compute_mpnn_slab_offsets(is_bf16=is_bf16)
    x = np.asarray(X_backbone, dtype=np.float32)
    m = np.asarray(mask, dtype=np.float32)
    r_idx = np.asarray(residue_idx, dtype=np.int64)
    c_lbl = np.asarray(chain_labels, dtype=np.int64)
    g_sz, length, _, _ = x.shape
    k = min(int(k_neighbors), length)

    n_a, ca, c_a, o_a = x[:, :, 0, :], x[:, :, 1, :], x[:, :, 2, :], x[:, :, 3, :]
    b_vec = ca - n_a
    c_vec = c_a - ca
    a_vec = np.cross(b_vec, c_vec, axis=-1)
    cb = (
        np.float32(-0.58273431) * a_vec
        + np.float32(0.56802827) * b_vec
        - np.float32(0.54067466) * c_vec
        + ca
    ).astype(np.float32)
    atoms = (n_a, ca, c_a, o_a, cb)

    d_nbr, e_idx = _deterministic_knn_np(ca, m, k)
    g_idx_arr = np.arange(g_sz)[:, None, None]

    rbf_list: list[np.ndarray] = [_rbf_np(d_nbr)]
    for p in range(1, 25):
        src = atoms[_PAIR_U[p]]
        dst_nbr = atoms[_PAIR_V[p]][g_idx_arr, e_idx]
        dist = np.sqrt(np.sum((src[:, :, None, :] - dst_nbr) ** 2, axis=-1) + np.float32(1e-6))
        rbf_list.append(_rbf_np(dist))
    rbf_all = np.concatenate(rbf_list, axis=-1)

    r_j = r_idx[g_idx_arr, e_idx]
    c_j = c_lbl[g_idx_arr, e_idx]
    same_chain = (c_lbl[:, :, None] == c_j).astype(np.int64)
    pos_bin = np.clip(r_idx[:, :, None] - r_j + 32, 0, 64) * same_chain + (1 - same_chain) * 65
    pos_lut = _read_f32_np(slab_u8, off["pos_lut"], (AFM_MPNN_POS_BINS, AFM_MPNN_NUM_RBF))
    e_pos = pos_lut[pos_bin]

    e_raw = np.concatenate([e_pos, rbf_all], axis=-1)
    w_ee = _read_mat_out_in_np(slab_u8, off["edge_embed_w"], 128, AFM_MPNN_EDGE_IN, is_bf16=is_bf16)
    ne_w = _read_f32_np(slab_u8, off["norm_edges_w"], (128,))
    ne_b = _read_f32_np(slab_u8, off["norm_edges_b"], (128,))
    w_e = _read_mat_out_in_np(slab_u8, off["w_e_w"], 128, 128, is_bf16=is_bf16)
    b_e = _read_f32_np(slab_u8, off["w_e_b"], (128,))

    e_emb = _linear_np(e_raw, w_ee)
    e_norm = _layernorm_np(e_emb, ne_w, ne_b, eps)
    h_e = _linear_np(e_norm, w_e, b_e)
    h_v = np.zeros((g_sz, length, 128), dtype=np.float32)
    if is_bf16:
        h_e = _round_bf16_f32(h_e)

    m_j = m[g_idx_arr, e_idx]
    m_att = (m[:, :, None] * m_j)[..., None]

    for l in range(AFM_MPNN_NUM_ENC):
        eo = off["enc"][l]
        w1_s = _read_mat_out_in_np(slab_u8, eo["w1_self_w"], 128, 128, is_bf16=is_bf16)
        w1_e = _read_mat_out_in_np(slab_u8, eo["w1_edge_w"], 128, 128, is_bf16=is_bf16)
        w1_n = _read_mat_out_in_np(slab_u8, eo["w1_nbr_w"], 128, 128, is_bf16=is_bf16)
        b1 = _read_f32_np(slab_u8, eo["b1"], (128,))
        w2 = _read_mat_out_in_np(slab_u8, eo["w2_w"], 128, 128, is_bf16=is_bf16)
        b2 = _read_f32_np(slab_u8, eo["b2"], (128,))
        w3 = _read_mat_out_in_np(slab_u8, eo["w3_w"], 128, 128, is_bf16=is_bf16)
        b3 = _read_f32_np(slab_u8, eo["b3"], (128,))
        n1_w = _read_f32_np(slab_u8, eo["norm1_w"], (128,))
        n1_b = _read_f32_np(slab_u8, eo["norm1_b"], (128,))
        din_w = _read_mat_out_in_np(slab_u8, eo["dense_in_w"], 512, 128, is_bf16=is_bf16)
        din_b = _read_f32_np(slab_u8, eo["dense_in_b"], (512,))
        dout_w = _read_mat_out_in_np(slab_u8, eo["dense_out_w"], 128, 512, is_bf16=is_bf16)
        dout_b = _read_f32_np(slab_u8, eo["dense_out_b"], (128,))
        n2_w = _read_f32_np(slab_u8, eo["norm2_w"], (128,))
        n2_b = _read_f32_np(slab_u8, eo["norm2_b"], (128,))

        if l == 0:
            z1 = _linear_np(h_e, w1_e, b1)
        else:
            p_self = _linear_np(h_v, w1_s)
            p_nbr = _linear_np(h_v, w1_n)
            p_nbr_j = p_nbr[g_idx_arr, e_idx]
            z1 = _linear_np(h_e, w1_e, b1) + p_self[:, :, None, :] + p_nbr_j
        z1 = _gelu_f32(z1)
        if is_bf16:
            z1 = _round_bf16_f32(z1)
        z2 = _gelu_f32(_linear_np(z1, w2, b2))
        if is_bf16:
            z2 = _round_bf16_f32(z2)
        msg = m_att * _linear_np(z2, w3, b3)
        dh = msg.sum(axis=2) / np.float32(scale)
        h_v = _layernorm_np(h_v + dh, n1_w, n1_b, eps)
        ff = _linear_np(_gelu_f32(_linear_np(h_v, din_w, din_b)), dout_w, dout_b)
        h_v = (m[:, :, None] * _layernorm_np(h_v + ff, n2_w, n2_b, eps)).astype(np.float32)
        if is_bf16:
            h_v = _round_bf16_f32(h_v)

        w11_s = _read_mat_out_in_np(slab_u8, eo["w11_self_w"], 128, 128, is_bf16=is_bf16)
        w11_e = _read_mat_out_in_np(slab_u8, eo["w11_edge_w"], 128, 128, is_bf16=is_bf16)
        w11_n = _read_mat_out_in_np(slab_u8, eo["w11_nbr_w"], 128, 128, is_bf16=is_bf16)
        b11 = _read_f32_np(slab_u8, eo["b11"], (128,))
        w12 = _read_mat_out_in_np(slab_u8, eo["w12_w"], 128, 128, is_bf16=is_bf16)
        b12 = _read_f32_np(slab_u8, eo["b12"], (128,))
        w13 = _read_mat_out_in_np(slab_u8, eo["w13_w"], 128, 128, is_bf16=is_bf16)
        b13 = _read_f32_np(slab_u8, eo["b13"], (128,))
        n3_w = _read_f32_np(slab_u8, eo["norm3_w"], (128,))
        n3_b = _read_f32_np(slab_u8, eo["norm3_b"], (128,))

        p11_self = _linear_np(h_v, w11_s)
        p11_nbr = _linear_np(h_v, w11_n)
        p11_nbr_j = p11_nbr[g_idx_arr, e_idx]
        ze1 = _gelu_f32(_linear_np(h_e, w11_e, b11) + p11_self[:, :, None, :] + p11_nbr_j)
        if is_bf16:
            ze1 = _round_bf16_f32(ze1)
        ze2 = _gelu_f32(_linear_np(ze1, w12, b12))
        if is_bf16:
            ze2 = _round_bf16_f32(ze2)
        h_e = _layernorm_np(h_e + _linear_np(ze2, w13, b13), n3_w, n3_b, eps)
        if is_bf16:
            h_e = _round_bf16_f32(h_e)

    return h_v, h_e, e_idx


def mpnn_decode_sample_numpy(
    slab: np.ndarray,
    h_V_enc: np.ndarray,
    h_E_enc: np.ndarray,
    E_idx: np.ndarray,
    mask: np.ndarray,
    chain_mask: np.ndarray,
    S_true: np.ndarray,
    *,
    decoding_order: np.ndarray | None = None,
    bias_per_res: np.ndarray | None = None,
    temperature_per_res: np.ndarray | None = None,
    omit_mask: np.ndarray | None = None,
    group_offsets: np.ndarray | None = None,
    group_nodes: np.ndarray | None = None,
    group_weights: np.ndarray | None = None,
    external_u_or_gumbel: np.ndarray | None = None,
    seed: int = 0,
    rng_offset: int = 0,
    sample_mode: SampleMode | int = SampleMode.JAX_GUMBEL,
    tie_groups: bool = False,
    simultaneous_groups: bool = False,
    shared_graph: bool = True,
    is_bf16: bool = False,
    scale: float = 30.0,
    eps: float = 1e-5,
    return_probs: bool = True,
    return_log_probs: bool = True,
) -> dict[str, np.ndarray | None]:
    """Exact pure-NumPy reference for the 96x ``W1``-factorized persistent decoder."""
    slab_u8 = np.ascontiguousarray(slab, dtype=np.uint8)
    off = compute_mpnn_slab_offsets(is_bf16=is_bf16)
    hv_enc = np.asarray(h_V_enc, dtype=np.float32)
    he_enc = np.asarray(h_E_enc, dtype=np.float32)
    e_idx = np.asarray(E_idx, dtype=np.int64)
    m = np.asarray(mask, dtype=np.float32)
    cm = np.asarray(chain_mask, dtype=np.float32)
    s_true = np.asarray(S_true, dtype=np.int32)
    bias_arr = None if bias_per_res is None else np.asarray(bias_per_res, dtype=np.float32)
    temp_arr = None if temperature_per_res is None else np.asarray(temperature_per_res, dtype=np.float32)
    omit_arr = None if omit_mask is None else (np.asarray(omit_mask) != 0).astype(np.float32)
    ext_arr = None if external_u_or_gumbel is None else np.asarray(external_u_or_gumbel, dtype=np.float32)
    mode = SampleMode(int(sample_mode))
    bsz, length = int(s_true.shape[0]), int(s_true.shape[1])

    dec_w = []
    for l in range(AFM_MPNN_NUM_DEC):
        do = off["dec"][l]
        dec_w.append(
            {
                "w1_vi": _read_mat_out_in_np(slab_u8, do["w1_vi_w"], 128, 128, is_bf16=is_bf16),
                "w1_e": _read_mat_out_in_np(slab_u8, do["w1_e_w"], 128, 128, is_bf16=is_bf16),
                "w1_vj": _read_mat_out_in_np(slab_u8, do["w1_vj_w"], 128, 128, is_bf16=is_bf16),
                "b1": _read_f32_np(slab_u8, do["b1"], (128,)),
                "l_s": _read_rows_mat_np(slab_u8, do["l_s"], AFM_MPNN_LS_ROWS, 128, is_bf16=is_bf16),
                "w2": _read_mat_out_in_np(slab_u8, do["w2_w"], 128, 128, is_bf16=is_bf16),
                "b2": _read_f32_np(slab_u8, do["b2"], (128,)),
                "w3": _read_mat_out_in_np(slab_u8, do["w3_w"], 128, 128, is_bf16=is_bf16),
                "b3": _read_f32_np(slab_u8, do["b3"], (128,)),
                "n1_w": _read_f32_np(slab_u8, do["norm1_w"], (128,)),
                "n1_b": _read_f32_np(slab_u8, do["norm1_b"], (128,)),
                "din_w": _read_mat_out_in_np(slab_u8, do["dense_in_w"], 512, 128, is_bf16=is_bf16),
                "din_b": _read_f32_np(slab_u8, do["dense_in_b"], (512,)),
                "dout_w": _read_mat_out_in_np(slab_u8, do["dense_out_w"], 128, 512, is_bf16=is_bf16),
                "dout_b": _read_f32_np(slab_u8, do["dense_out_b"], (128,)),
                "n2_w": _read_f32_np(slab_u8, do["norm2_w"], (128,)),
                "n2_b": _read_f32_np(slab_u8, do["norm2_b"], (128,)),
            }
        )
    w_out_w = _read_mat_out_in_np(slab_u8, off["w_out_w"], 21, 128, is_bf16=is_bf16)
    w_out_b = _read_f32_np(slab_u8, off["w_out_b"], (21,))

    p_e = [_linear_np(he_enc, dec_w[l]["w1_e"], dec_w[l]["b1"]) for l in range(3)]
    p_v0 = [_linear_np(hv_enc, dec_w[l]["w1_vj"]) for l in range(3)]

    s_out = np.full((bsz, length), AFM_MPNN_SENTINEL_AA, dtype=np.int32)
    probs_out = np.zeros((bsz, length, AFM_MPNN_VOCAB), dtype=np.float32) if return_probs else None
    lp_out = np.zeros((bsz, length, AFM_MPNN_VOCAB), dtype=np.float32) if return_log_probs else None

    if tie_groups:
        assert group_offsets is not None and group_nodes is not None
        g_off = [int(v) for v in np.asarray(group_offsets).reshape(-1)]
        g_nod = [int(v) for v in np.asarray(group_nodes).reshape(-1)]
        g_wt = (
            [float(v) for v in np.asarray(group_weights).reshape(-1)]
            if group_weights is not None
            else [1.0] * length
        )
        n_grp = len(g_off) - 1
        d_ord_list: list[list[int]] = []
    else:
        assert decoding_order is not None
        d_ord_list = [[int(v) for v in row] for row in np.asarray(decoding_order)]
        g_off = []
        g_nod = []
        g_wt = []
        n_grp = length

    for b in range(bsz):
        g_idx = 0 if shared_graph else b
        rank = [0] * length
        if tie_groups:
            for grp in range(n_grp):
                for pos in range(g_off[grp], g_off[grp + 1]):
                    rank[g_nod[pos]] = grp if simultaneous_groups else pos
        else:
            for pos in range(length):
                rank[d_ord_list[b][pos]] = pos

        s_cur = [AFM_MPNN_SENTINEL_AA] * length
        h_v_stack = [np.zeros((length, 128), dtype=np.float32) for _ in range(3)]
        p_v = [np.zeros((length, 128), dtype=np.float32) for _ in range(2)]

        for grp in range(n_grp):
            if tie_groups:
                p_start, p_end = g_off[grp], g_off[grp + 1]
                t_first = g_nod[p_start]
                t_last = g_nod[p_end - 1]
            else:
                p_start, p_end = grp, grp + 1
                t_first = d_ord_list[b][grp]
                t_last = t_first

            group_logits = np.zeros((AFM_MPNN_VOCAB,), dtype=np.float32)
            for pos in range(p_start, p_end):
                t = g_nod[pos] if tie_groups else t_first
                w_t = np.float32(g_wt[pos] if tie_groups else 1.0)
                m_t = np.float32(m[g_idx, t])
                cm_t = np.float32(m_t * cm[b, t])
                rank_t = rank[t]

                if float(m_t) == 0.0:
                    h_v_t = np.zeros((128,), dtype=np.float32)
                    for l in range(3):
                        h_v_stack[l][t] = 0.0
                    for l in range(2):
                        p_v[l][t] = 0.0
                else:
                    nbrs = e_idx[g_idx, t]
                    bw_mask = np.asarray(
                        [1.0 if rank[int(j)] < rank_t else 0.0 for j in nbrs],
                        dtype=np.float32,
                    )[:, None]
                    aa_j = np.asarray(
                        [s_cur[int(j)] if 0 <= s_cur[int(j)] <= 21 else 21 for j in nbrs],
                        dtype=np.int64,
                    )

                    for l in range(3):
                        dw = dec_w[l]
                        h_cur = hv_enc[g_idx, t] if l == 0 else h_v_stack[l - 1][t]
                        p_vi = _linear_np(h_cur, dw["w1_vi"])
                        ls_j = dw["l_s"][aa_j]
                        pv_j = p_v0[0][g_idx, nbrs] if l == 0 else p_v[l - 1][nbrs]
                        pv0_j = p_v0[l][g_idx, nbrs]
                        z1 = (
                            p_e[l][g_idx, t]
                            + p_vi[None, :]
                            + bw_mask * (ls_j + pv_j)
                            + (np.float32(1.0) - bw_mask) * pv0_j
                        )
                        z1 = _gelu_f32(z1)
                        if is_bf16:
                            z1 = _round_bf16_f32(z1)
                        z2 = _gelu_f32(_linear_np(z1, dw["w2"], dw["b2"]))
                        if is_bf16:
                            z2 = _round_bf16_f32(z2)
                        dh = _linear_np(z2, dw["w3"], dw["b3"]).sum(axis=0) / np.float32(scale)
                        h_cur = _layernorm_np(h_cur + dh, dw["n1_w"], dw["n1_b"], eps)
                        ff = _linear_np(
                            _gelu_f32(_linear_np(h_cur, dw["din_w"], dw["din_b"])),
                            dw["dout_w"],
                            dw["dout_b"],
                        )
                        h_cur = (m_t * _layernorm_np(h_cur + ff, dw["n2_w"], dw["n2_b"], eps)).astype(np.float32)
                        h_v_stack[l][t] = h_cur
                        if l + 1 < 3:
                            p_v[l][t] = _linear_np(h_cur, dec_w[l + 1]["w1_vj"])
                    h_v_t = h_v_stack[2][t]

                logits = _linear_np(h_v_t, w_out_w, w_out_b)
                if lp_out is not None:
                    lp_out[b, t] = cm_t * _log_softmax_np(logits)

                if mode == SampleMode.LIGAND:
                    group_logits = group_logits + w_t * logits
                elif mode == SampleMode.PROTEIN:
                    temp_t = np.float32(temp_arr[b, t] if temp_arr is not None else 1.0)
                    group_logits = group_logits + w_t * (logits / temp_t)
                else:
                    bias_t = (
                        bias_arr[b, t]
                        if bias_arr is not None
                        else np.zeros((AFM_MPNN_VOCAB,), dtype=np.float32)
                    )
                    group_logits = group_logits + w_t * (logits + bias_t)

            temp_first = float(temp_arr[b, t_first]) if temp_arr is not None else 1.0
            temp_last = float(temp_arr[b, t_last]) if temp_arr is not None else 1.0
            bias_last = (
                bias_arr[b, t_last]
                if bias_arr is not None
                else np.zeros((AFM_MPNN_VOCAB,), dtype=np.float32)
            )
            omit_last = (
                omit_arr[b, t_last]
                if omit_arr is not None
                else np.zeros((AFM_MPNN_VOCAB,), dtype=np.float32)
            )

            if ext_arr is not None:
                noise = ext_arr[b, t_first]
            else:
                noise = _philox_noise_row_np(b, grp, int(seed), int(rng_offset))

            s_draw = 0
            if mode == SampleMode.LIGAND:
                p21 = _softmax_np((group_logits + bias_last) / np.float32(temp_first))
                sum20 = float(p21[:20].sum())
                probs = np.zeros((AFM_MPNN_VOCAB,), dtype=np.float32)
                if sum20 > 0.0:
                    probs[:20] = p21[:20] / np.float32(sum20)
                best_sc = -1.0
                for c in range(20):
                    pc = float(probs[c])
                    if pc <= 0.0:
                        continue
                    u = max(min(float(noise[c]), 1.0 - 1e-7), 1e-7)
                    sc = pc / (-math.log(u))
                    if sc > best_sc:
                        best_sc = sc
                        s_draw = c
            elif mode == SampleMode.PROTEIN:
                adj = group_logits + bias_last / np.float32(temp_last) - np.float32(1e8) * omit_last
                probs = _softmax_np(adj)
                best_sc = -1.0
                for c in range(AFM_MPNN_VOCAB):
                    pc = float(probs[c])
                    if pc <= 0.0:
                        continue
                    u = max(min(float(noise[c]), 1.0 - 1e-7), 1e-7)
                    sc = pc / (-math.log(u))
                    if sc > best_sc:
                        best_sc = sc
                        s_draw = c
            else:
                scaled = group_logits / np.float32(temp_first)
                probs = np.zeros((AFM_MPNN_VOCAB,), dtype=np.float32)
                probs[:20] = _softmax_np(scaled[:20])
                best_val = -float("inf")
                for c in range(20):
                    if ext_arr is not None:
                        gv = float(noise[c])
                    else:
                        u = max(min(float(noise[c]), 1.0 - 1e-7), 1e-7)
                        gv = -math.log(-math.log(u))
                    val = float(scaled[c]) + gv
                    if c == 0 or val > best_val:
                        best_val = val
                        s_draw = c

            for pos in range(p_start, p_end):
                t = g_nod[pos] if tie_groups else t_first
                cm_t = float(m[g_idx, t]) * float(cm[b, t])
                if probs_out is not None:
                    probs_out[b, t] = np.float32(cm_t) * probs
                if cm_t == 0.0:
                    s_draw = int(s_true[b, t])
                s_cur[t] = s_draw
                s_out[b, t] = s_draw

    return {
        "S": s_out,
        "probs": probs_out,
        "sampling_probs": None if probs_out is None else probs_out[:, :, :20],
        "log_probs": lp_out,
    }


def mpnn_sample_numpy(
    slab: np.ndarray,
    X_backbone: np.ndarray,
    mask: np.ndarray,
    residue_idx: np.ndarray,
    chain_labels: np.ndarray,
    chain_mask: np.ndarray,
    S_true: np.ndarray,
    *,
    k_neighbors: int = 48,
    **kwargs: Any,
) -> dict[str, np.ndarray | None]:
    """Fused pure-NumPy reference: ``mpnn_encode_numpy`` + ``mpnn_decode_sample_numpy``."""
    is_bf16 = bool(kwargs.get("is_bf16", False))
    scale = float(kwargs.get("scale", 30.0))
    eps = float(kwargs.get("eps", 1e-5))
    h_v, h_e, e_idx = mpnn_encode_numpy(
        slab,
        X_backbone,
        mask,
        residue_idx,
        chain_labels,
        k_neighbors=k_neighbors,
        is_bf16=is_bf16,
        scale=scale,
        eps=eps,
    )
    return mpnn_decode_sample_numpy(
        slab, h_v, h_e, e_idx, mask, chain_mask, S_true, **kwargs
    )


# ---------------------------------------------------------------------------
# Public JAX XLA FFI entrypoint (`afm_jax_mpnn_sample_fwd`)
# ---------------------------------------------------------------------------

def mpnn_sample_fwd(
    slab: Any,
    X_backbone: Any,
    mask: Any,
    residue_idx: Any,
    chain_labels: Any,
    chain_mask: Any,
    S_true: Any,
    *,
    decoding_order: Any | None = None,
    bias_per_res: Any | None = None,
    temperature_per_res: Any | None = None,
    omit_mask: Any | None = None,
    group_offsets: Any | None = None,
    group_nodes: Any | None = None,
    group_weights: Any | None = None,
    external_u_or_gumbel: Any | None = None,
    seed: int = 0,
    rng_offset: int = 0,
    k_neighbors: int = 48,
    sample_mode: SampleMode | int = SampleMode.JAX_GUMBEL,
    tie_groups: bool = False,
    simultaneous_groups: bool = False,
    shared_graph: bool = True,
    is_bf16: bool = False,
    return_probs: bool = True,
    return_log_probs: bool = True,
    flags: int | None = None,
    scale: float = 30.0,
    eps: float = 1e-5,
    arch_id: int = 0,
    use_ffi: bool | None = None,
) -> dict[str, Any]:
    """Run fused ProteinMPNN / SolubleMPNN encode + autoregressive decode sampler.

    Uses the zero-copy CUDA XLA FFI handler ``afm_jax_mpnn_sample_fwd`` (100%
    ``jax.jit`` / CUDA-Graph capture safe) when registered on a CUDA backend,
    and falls back cleanly to :func:`mpnn_sample_numpy` otherwise.
    """
    s_shape = tuple(int(d) for d in S_true.shape)
    if len(s_shape) != 2 or s_shape[0] <= 0 or s_shape[1] <= 0:
        raise ValueError(f"S_true must have shape [B, L], got {s_shape}")
    bsz, length = s_shape
    if bsz > AFM_MPNN_MAX_BATCH:
        raise ValueError(f"B={bsz} exceeds AFM_MPNN_MAX_BATCH={AFM_MPNN_MAX_BATCH}")
    if length > AFM_MPNN_MAX_L:
        raise ValueError(f"L={length} exceeds AFM_MPNN_MAX_L={AFM_MPNN_MAX_L}")

    k = min(int(k_neighbors), length)
    if k <= 0 or k > AFM_MPNN_MAX_K:
        raise ValueError(f"k_neighbors={k_neighbors} yields K={k} outside [1..{AFM_MPNN_MAX_K}]")

    aid = int(arch_id)
    if aid not in _VALID_ARCH_IDS:
        raise ValueError(f"Invalid arch_id={aid}; expected one of {sorted(_VALID_ARCH_IDS)}")
    mode = SampleMode(int(sample_mode))
    scale_f = float(scale)
    eps_f = float(eps)
    if not math.isfinite(scale_f) or scale_f <= 0.0:
        raise ValueError(f"scale must be finite and > 0, got {scale!r}")
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")

    if flags is None:
        eff_flags = 0
        if shared_graph:
            eff_flags |= int(MpnnFlags.SHARED_GRAPH)
        if tie_groups:
            eff_flags |= int(MpnnFlags.TIE_GROUPS)
        if simultaneous_groups:
            eff_flags |= int(MpnnFlags.SIMULTANEOUS_GROUPS)
        if external_u_or_gumbel is not None:
            eff_flags |= int(MpnnFlags.EXTERNAL_NOISE)
        if return_log_probs:
            eff_flags |= int(MpnnFlags.RETURN_LOG_PROBS)
        if return_probs:
            eff_flags |= int(MpnnFlags.RETURN_PROBS)
        if is_bf16:
            eff_flags |= int(MpnnFlags.FAST_BF16)
    else:
        eff_flags = int(flags)
        if (eff_flags & ~AFM_MPNN_FLAG_VALID_MASK) != 0:
            raise ValueError(f"Unknown bit set in flags=0x{eff_flags:x}")

    eff_shared = bool(eff_flags & int(MpnnFlags.SHARED_GRAPH))
    eff_tie = bool(eff_flags & int(MpnnFlags.TIE_GROUPS))
    eff_sim = bool(eff_flags & int(MpnnFlags.SIMULTANEOUS_GROUPS))
    eff_ext = bool(eff_flags & int(MpnnFlags.EXTERNAL_NOISE))
    eff_ret_lp = bool(eff_flags & int(MpnnFlags.RETURN_LOG_PROBS))
    eff_ret_p = bool(eff_flags & int(MpnnFlags.RETURN_PROBS))
    eff_bf16 = bool(eff_flags & int(MpnnFlags.FAST_BF16))

    g_sz = 1 if eff_shared else bsz
    if tuple(int(d) for d in X_backbone.shape) != (g_sz, length, 4, 3):
        raise ValueError(f"X_backbone must have shape {(g_sz, length, 4, 3)}, got {tuple(X_backbone.shape)}")
    if tuple(int(d) for d in mask.shape) != (g_sz, length):
        raise ValueError(f"mask must have shape {(g_sz, length)}, got {tuple(mask.shape)}")
    if tuple(int(d) for d in residue_idx.shape) != (g_sz, length):
        raise ValueError(f"residue_idx must have shape {(g_sz, length)}, got {tuple(residue_idx.shape)}")
    if tuple(int(d) for d in chain_labels.shape) != (g_sz, length):
        raise ValueError(f"chain_labels must have shape {(g_sz, length)}, got {tuple(chain_labels.shape)}")
    if tuple(int(d) for d in chain_mask.shape) != (bsz, length):
        raise ValueError(f"chain_mask must have shape {(bsz, length)}, got {tuple(chain_mask.shape)}")

    if eff_tie:
        if group_offsets is None or group_nodes is None:
            raise ValueError("group_offsets and group_nodes are required when TIE_GROUPS is set")
        if len(group_offsets.shape) != 1 or int(group_offsets.shape[0]) < 2:
            raise ValueError("group_offsets must be 1D with length num_groups + 1 >= 2")
        num_groups = int(group_offsets.shape[0]) - 1
        if num_groups < 1 or num_groups > length:
            raise ValueError(f"num_groups={num_groups} out of range [1..{length}]")
        if tuple(int(d) for d in group_nodes.shape) != (length,):
            raise ValueError(f"group_nodes must have shape {(length,)}, got {tuple(group_nodes.shape)}")
        _validate_tied_csr_host(group_offsets, group_nodes, length=length, num_groups=num_groups)
        if group_weights is not None and tuple(int(d) for d in group_weights.shape) != (length,):
            raise ValueError(f"group_weights must have shape {(length,)}, got {tuple(group_weights.shape)}")
        if decoding_order is not None and tuple(int(d) for d in decoding_order.shape) != (bsz, length):
            raise ValueError(f"decoding_order must have shape {(bsz, length)}, got {tuple(decoding_order.shape)}")
    else:
        num_groups = 0
        if decoding_order is None:
            raise ValueError("decoding_order is required when TIE_GROUPS is not set")
        if tuple(int(d) for d in decoding_order.shape) != (bsz, length):
            raise ValueError(f"decoding_order must have shape {(bsz, length)}, got {tuple(decoding_order.shape)}")
        if group_offsets is not None or group_nodes is not None or group_weights is not None:
            raise ValueError("group_offsets/group_nodes/group_weights require TIE_GROUPS flag")

    if bias_per_res is not None and tuple(int(d) for d in bias_per_res.shape) != (bsz, length, AFM_MPNN_VOCAB):
        raise ValueError(f"bias_per_res must have shape {(bsz, length, AFM_MPNN_VOCAB)}")
    if temperature_per_res is not None and tuple(int(d) for d in temperature_per_res.shape) != (bsz, length):
        raise ValueError(f"temperature_per_res must have shape {(bsz, length)}")
    if omit_mask is not None and tuple(int(d) for d in omit_mask.shape) != (bsz, length, AFM_MPNN_VOCAB):
        raise ValueError(f"omit_mask must have shape {(bsz, length, AFM_MPNN_VOCAB)}")
    if eff_ext:
        if external_u_or_gumbel is None:
            raise ValueError("external_u_or_gumbel is required when EXTERNAL_NOISE is set")
        if tuple(int(d) for d in external_u_or_gumbel.shape) != (bsz, length, AFM_MPNN_VOCAB):
            raise ValueError(f"external_u_or_gumbel must have shape {(bsz, length, AFM_MPNN_VOCAB)}")
    elif external_u_or_gumbel is not None:
        raise ValueError("external_u_or_gumbel passed without EXTERNAL_NOISE flag")

    flags_lo, flags_hi = _split_u64(eff_flags, name="flags")
    seed_lo, seed_hi = _split_u64(seed, name="seed")
    rng_lo, rng_hi = _split_u64(rng_offset, name="rng_offset")

    slab_need = int(compute_mpnn_slab_offsets(is_bf16=eff_bf16)["slab_bytes"])
    if len(slab.shape) != 1 or int(slab.shape[0]) < slab_need:
        raise ValueError(f"slab must be 1D uint8 with >= {slab_need} bytes, got shape {tuple(slab.shape)}")

    if _should_use_ffi(use_ffi):
        jax, jnp = _lazy_jax()
        import jax.ffi  # type: ignore

        empty_i32 = jnp.empty((0,), dtype=jnp.int32)
        empty_f32 = jnp.empty((0,), dtype=jnp.float32)
        empty_u8 = jnp.empty((0,), dtype=jnp.uint8)

        ws_bytes = compute_mpnn_ws_bytes(bsz, length, k, shared_graph=eff_shared, is_bf16=eff_bf16)
        p_shape = (bsz, length, AFM_MPNN_VOCAB) if eff_ret_p else (0,)
        lp_shape = (bsz, length, AFM_MPNN_VOCAB) if eff_ret_lp else (0,)

        dord_arg = empty_i32 if decoding_order is None else jnp.asarray(decoding_order, dtype=jnp.int32)
        bias_arg = empty_f32 if bias_per_res is None else jnp.asarray(bias_per_res, dtype=jnp.float32)
        temp_arg = empty_f32 if temperature_per_res is None else jnp.asarray(temperature_per_res, dtype=jnp.float32)
        omit_arg = empty_u8 if omit_mask is None else (jnp.asarray(omit_mask) != 0).astype(jnp.uint8)
        goff_arg = empty_i32 if (not eff_tie or group_offsets is None) else jnp.asarray(group_offsets, dtype=jnp.int32)
        gnod_arg = empty_i32 if (not eff_tie or group_nodes is None) else jnp.asarray(group_nodes, dtype=jnp.int32)
        gwt_arg = empty_f32 if (not eff_tie or group_weights is None) else jnp.asarray(group_weights, dtype=jnp.float32)
        ext_arg = empty_f32 if not eff_ext else jnp.asarray(external_u_or_gumbel, dtype=jnp.float32)

        s_out, probs_out, lp_out, _ws = jax.ffi.ffi_call(
            MPNN_FFI_TARGETS[0],
            (
                jax.ShapeDtypeStruct((bsz, length), jnp.int32),
                jax.ShapeDtypeStruct(p_shape, jnp.float32),
                jax.ShapeDtypeStruct(lp_shape, jnp.float32),
                jax.ShapeDtypeStruct((ws_bytes,), jnp.uint8),
            ),
        )(
            jnp.asarray(slab, dtype=jnp.uint8),
            jnp.asarray(X_backbone, dtype=jnp.float32),
            jnp.asarray(mask, dtype=jnp.float32),
            jnp.asarray(residue_idx, dtype=jnp.int32),
            jnp.asarray(chain_labels, dtype=jnp.int32),
            jnp.asarray(chain_mask, dtype=jnp.float32),
            jnp.asarray(S_true, dtype=jnp.int32),
            dord_arg,
            bias_arg,
            temp_arg,
            omit_arg,
            goff_arg,
            gnod_arg,
            gwt_arg,
            ext_arg,
            arch_id=_i32(aid),
            k_neighbors=_i32(k),
            sample_mode=_i32(int(mode)),
            flags_lo=flags_lo,
            flags_hi=flags_hi,
            num_groups=_i32(num_groups),
            seed_lo=seed_lo,
            seed_hi=seed_hi,
            rng_offset_lo=rng_lo,
            rng_offset_hi=rng_hi,
            scale=_f32(scale_f),
            eps=_f32(eps_f),
        )
        return {
            "S": s_out,
            "probs": probs_out if eff_ret_p else None,
            "sampling_probs": probs_out[:, :, :20] if eff_ret_p else None,
            "log_probs": lp_out if eff_ret_lp else None,
        }

    return mpnn_sample_numpy(
        np.asarray(slab, dtype=np.uint8),
        np.asarray(X_backbone, dtype=np.float32),
        np.asarray(mask, dtype=np.float32),
        np.asarray(residue_idx, dtype=np.int32),
        np.asarray(chain_labels, dtype=np.int32),
        np.asarray(chain_mask, dtype=np.float32),
        np.asarray(S_true, dtype=np.int32),
        k_neighbors=k,
        decoding_order=None if decoding_order is None else np.asarray(decoding_order, dtype=np.int32),
        bias_per_res=None if bias_per_res is None else np.asarray(bias_per_res, dtype=np.float32),
        temperature_per_res=None if temperature_per_res is None else np.asarray(temperature_per_res, dtype=np.float32),
        omit_mask=None if omit_mask is None else (np.asarray(omit_mask) != 0).astype(np.uint8),
        group_offsets=None if group_offsets is None else np.asarray(group_offsets, dtype=np.int32),
        group_nodes=None if group_nodes is None else np.asarray(group_nodes, dtype=np.int32),
        group_weights=None if group_weights is None else np.asarray(group_weights, dtype=np.float32),
        external_u_or_gumbel=None if external_u_or_gumbel is None else np.asarray(external_u_or_gumbel, dtype=np.float32),
        seed=int(seed),
        rng_offset=int(rng_offset),
        sample_mode=mode,
        tie_groups=eff_tie,
        simultaneous_groups=eff_sim,
        shared_graph=eff_shared,
        is_bf16=eff_bf16,
        scale=scale_f,
        eps=eps_f,
        return_probs=eff_ret_p,
        return_log_probs=eff_ret_lp,
    )


__all__ = [
    "AFM_MPNN_API_VERSION",
    "AFM_MPNN_ALIGN",
    "AFM_MPNN_C",
    "AFM_MPNN_EDGE_IN",
    "AFM_MPNN_FF",
    "AFM_MPNN_FLAG_VALID_MASK",
    "AFM_MPNN_LS_ROWS",
    "AFM_MPNN_MAX_BATCH",
    "AFM_MPNN_MAX_K",
    "AFM_MPNN_MAX_L",
    "AFM_MPNN_NUM_DEC",
    "AFM_MPNN_NUM_ENC",
    "AFM_MPNN_NUM_RBF",
    "AFM_MPNN_POS_BINS",
    "AFM_MPNN_SENTINEL_AA",
    "AFM_MPNN_SLAB_MAGIC0",
    "AFM_MPNN_SLAB_MAGIC1",
    "AFM_MPNN_VOCAB",
    "MPNN_FFI_TARGETS",
    "MpnnFlags",
    "SampleMode",
    "build_tied_csr",
    "compute_mpnn_slab_offsets",
    "compute_mpnn_ws_bytes",
    "ensure_mpnn_ffi_registered",
    "is_jax_mpnn_available",
    "mpnn_decode_sample_numpy",
    "mpnn_encode_numpy",
    "mpnn_sample_fwd",
    "mpnn_sample_numpy",
    "pack_mpnn_weights",
    "query_mpnn_sizes",
    "register_mpnn_ffi_capsules",
]
