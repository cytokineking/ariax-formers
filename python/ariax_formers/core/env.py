# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Centralized environment-variable configuration for ``ariax-formers``.

Canonical prefix is ``AFM_*``; legacy ``TC2_TRUNK_*`` / ``BC2_CUDA_*`` aliases
are honored as fallbacks when the canonical ``AFM_*`` variable is unset so
existing scripts and benchmarks keep working.
"""
from __future__ import annotations

import glob
import os
import sys
import types
from typing import Any, Sequence

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

# Non-mechanical CUDA env aliases shared by planner, workers, and runtime identity.
_CUDA_NAMES: dict[str, str] = {
    "BC2_CUDA_NATIVE_TRUNK_TAPE_TIER": "AFM_TAPE_TIER",
    "BC2_CUDA_NATIVE_EXTRA_TAPE_TIER": "AFM_EXTRA_TAPE_TIER",
    "BC2_CUDA_NATIVE_SM_TF32": "AFM_SM_TF32",
}


def get_env_raw(
    primary: str,
    aliases: Sequence[str] = (),
    default: str | None = None,
) -> str | None:
    """Return the first set non-empty RAW env value without stripping whitespace."""
    for name in (primary, *aliases):
        val = os.environ.get(name)
        if val is not None and val != "":
            return val
    return default


def canonical_name(name: str) -> str:
    """Return the canonical ``AFM_*`` spelling for an engine env control."""
    if name in _CUDA_NAMES:
        return _CUDA_NAMES[name]
    for prefix in ("TC2_TRUNK_", "TC2_CUDA_", "BC2_CUDA_", "TC2_", "BC2_"):
        if name.startswith(prefix):
            return "AFM_" + name[len(prefix):]
    if name.startswith("METALJAX_"):
        return "AFM_METAL_" + name[len("METALJAX_"):]
    return name


def kernel_env_raw(legacy: str) -> str | None:
    """Match native ``afm_getenv`` precedence on raw kernel and planner flags."""
    return get_env_raw(canonical_name(legacy), (legacy,))


def _safe_module_attr(mod: Any, name: str, default: Any = None) -> Any:
    """Read *name* from *mod*'s own ``__dict__`` without triggering PEP 562 ``__getattr__``."""
    if mod is None:
        return default
    try:
        ns = object.__getattribute__(mod, "__dict__")
    except Exception:
        ns = None
    if isinstance(ns, dict) and name in ns:
        return ns[name]
    if isinstance(mod, types.ModuleType):
        return default
    for cls in type(mod).__mro__:
        try:
            cls_ns = object.__getattribute__(cls, "__dict__")
        except Exception:
            continue
        if name in cls_ns:
            return cls_ns[name]
    return default


def package_uses_explicit_api(package_name: str | None) -> bool:
    """Return True if an already-loaded package root declares ``__ariax_formers_explicit_api__``."""
    if not package_name:
        return False
    root_name = str(package_name).split(".", 1)[0]
    root = sys.modules.get(root_name)
    if root is None:
        return False
    return bool(_safe_module_attr(root, "__ariax_formers_explicit_api__", False))


def get_env_str(
    primary: str,
    aliases: Sequence[str] = (),
    default: str | None = None,
) -> str | None:
    """Return the first non-empty stripped env value across *primary* then *aliases*."""
    if primary == "BC2_FAST_KERNELS":
        primary, aliases = "AFM_FAST_KERNELS", ("TC2_FAST_KERNELS", primary, *aliases)
    elif primary.startswith("BC2_METAL_"):
        primary, aliases = canonical_name(primary), (primary, *aliases)
    for name in (primary, *aliases):
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            return val.strip()
    return default


def get_env_bool(
    primary: str,
    aliases: Sequence[str] = (),
    default: bool = False,
) -> bool:
    """Parse a boolean env flag with fallback aliases."""
    raw = get_env_str(primary, aliases=aliases, default=None)
    if raw is None:
        return default
    low = raw.lower()
    if low in _TRUTHY:
        return True
    if low in _FALSY:
        return False
    return default


def get_env_int(
    primary: str,
    aliases: Sequence[str] = (),
    default: int = 0,
) -> int:
    """Parse an integer env flag with fallback aliases."""
    raw = get_env_str(primary, aliases=aliases, default=None)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def is_disabled() -> bool:
    """Global kill switch: ``AFM_DISABLE=1`` disables all native acceleration."""
    return get_env_bool("AFM_DISABLE", default=False)


def autoload_enabled() -> bool:
    """Return whether zero-touch ``.pth`` autoloading is enabled (default: ``True``).

    Returns ``False`` when ``AFM_DISABLE=1`` or ``AFM_AUTOLOAD`` is explicitly falsy
    (``0``, ``false``, ``no``, ``off``). Explicit ``ariax-accel`` and
    ``ariax_formers.activate()`` only obey :func:`is_disabled`.
    """
    if is_disabled():
        return False
    return get_env_bool("AFM_AUTOLOAD", default=True)


def native_trunk_enabled() -> bool:
    """Master enable switch for the native CUDA trunk (default: enabled)."""
    if is_disabled():
        return False
    return get_env_bool(
        "AFM_NATIVE_TRUNK",
        aliases=("BC2_CUDA_NATIVE_TRUNK",),
        default=True,
    )


def fp8_opt_in_enabled() -> bool:
    """Strict opt-in for FP8/MXFP8 paths (requires exact raw ``'1'``; default OFF)."""
    raw = get_env_raw("AFM_FP8", aliases=("BC2_CUDA_FP8",), default="0")
    return raw == "1"


def sm_tf32_opt_in_enabled() -> bool:
    """Strict opt-in for TF32 in StructureModule/IPA (exact raw ``'1'``; default OFF)."""
    raw = get_env_raw("AFM_SM_TF32", aliases=("BC2_CUDA_NATIVE_SM_TF32",), default="0")
    return raw == "1"


def cmdbuf_enabled() -> bool:
    """CUDA Graph / XLA command-buffer compatible FFI aliases (default ON)."""
    return get_env_bool("AFM_CMDBUF", default=True)


def hoist_inference_tensors_enabled() -> bool:
    """Allow ``PairBiasHoistCache`` to cache versionless inference-mode conditioning tensors.

    Default ``True`` to preserve rollout hoisting hits under ``torch.inference_mode()``,
    assuming read-only diffusion conditioning tensors are immutable within a rollout.
    Set ``AFM_HOIST_INFERENCE_TENSORS=0`` to disable inference-tensor hoist caching.
    """
    return get_env_bool("AFM_HOIST_INFERENCE_TENSORS", default=True)


def verify_enabled() -> bool:
    """Return True when ``AFM_VERIFY=1`` enables runtime output-structure checks."""
    return get_env_bool("AFM_VERIFY", default=False)


def force_override_enabled() -> bool:
    """Return True when ``AFM_FORCE_OVERRIDE=1`` overrides host-native yield checks."""
    return get_env_bool("AFM_FORCE_OVERRIDE", default=False)


def strict_audit_enabled() -> bool:
    """Return True when ``AFM_STRICT_AUDIT=1`` enforces the no-silent-decline invariant."""
    return get_env_bool("AFM_STRICT_AUDIT", default=False)


def no_banner_enabled() -> bool:
    """Return True when ``AFM_NO_BANNER=1`` suppresses startup banners and cold-compile notices."""
    return get_env_bool("AFM_NO_BANNER", default=False)


def verbose_summary_enabled() -> bool:
    """Return True when ``AFM_VERBOSE=1`` requests the dispatch summary (independent of ``AFM_NO_BANNER``)."""
    if is_disabled():
        return False
    return get_env_bool("AFM_VERBOSE", default=False)


def _available_cpu_count() -> int:
    if sys.platform.startswith("linux") and hasattr(os, "sched_getaffinity"):
        try:
            affinity = os.sched_getaffinity(0)
            if affinity:
                return max(1, len(affinity))
        except OSError:
            pass
    return max(1, int(os.cpu_count() or 4))


def _read_available_memory_gib() -> float:
    candidates: list[float] = []
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            candidates.append(int(parts[1]) / (1024.0 * 1024.0))
                        break
        except OSError:
            pass
        try:
            with open("/sys/fs/cgroup/memory.max", encoding="utf-8") as fh_max:
                raw_max = fh_max.read().strip()
            if raw_max.isdigit():
                with open("/sys/fs/cgroup/memory.current", encoding="utf-8") as fh_cur:
                    raw_cur = fh_cur.read().strip()
                cur_b = int(raw_cur) if raw_cur.isdigit() else 0
                inact_file = 0
                try:
                    with open("/sys/fs/cgroup/memory.stat", encoding="utf-8") as fh_stat:
                        for line in fh_stat:
                            if line.startswith("inactive_file "):
                                parts = line.split()
                                if len(parts) >= 2 and parts[1].isdigit():
                                    inact_file = int(parts[1])
                                break
                except OSError:
                    pass
                eff_used = max(0, cur_b - inact_file)
                candidates.append(max(0, int(raw_max) - eff_used) / (1024.0 ** 3))
        except OSError:
            pass
    if candidates:
        return min(candidates)
    return 16.0


def nvcc_jobs() -> int:
    """Parallel host/device build workers (RAM/cgroup-v2-safe auto-scaling when unset)."""
    raw = get_env_str("AFM_NVCC_JOBS", default=None)
    if raw is not None:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    cpu_avail = _available_cpu_count()
    avail_gib = _read_available_memory_gib()
    return max(2, min(16, cpu_avail, int(avail_gib // 2.5)))


def cache_root() -> str:
    """Content-addressed native build cache root."""
    override = get_env_str("AFM_CACHE_DIR", default=None)
    if override:
        return os.path.expanduser(override)
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = os.path.expanduser(xdg) if xdg else os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "ariax_formers")


# ---------------------------------------------------------------------------
# Wave 16 typed feature & policy getters (exact BF16 defaults preserved)
# ---------------------------------------------------------------------------


def wide_bwd_tc_mode() -> str:
    """Return ``AFM_WIDE_BWD_TC`` normalized to ``'auto' | 'on' | 'off'`` (default ``'auto'``)."""
    raw = (get_env_str("AFM_WIDE_BWD_TC", default="auto") or "auto").lower()
    if raw in _FALSY:
        return "off"
    if raw in _TRUTHY:
        return "on"
    if raw in ("auto", "on", "off"):
        return raw
    return "auto"


def pf_segment_blocks() -> int:
    """Return ``AFM_PF_SEGMENT_BLOCKS`` checkpoint replay segment length (default ``0``)."""
    return max(0, get_env_int("AFM_PF_SEGMENT_BLOCKS", default=0))


def grad_modules() -> frozenset[str]:
    """Return lowercase module names enabled in ``AFM_GRAD_MODULES`` (default empty)."""
    raw = get_env_str("AFM_GRAD_MODULES", default="") or ""
    if not raw:
        return frozenset()
    return frozenset(tok.strip().lower() for tok in raw.split(",") if tok.strip())


def grad_module_enabled(name: str) -> bool:
    """Return True iff *name* (or ``'all'``) is enabled in ``AFM_GRAD_MODULES``."""
    if is_disabled():
        return False
    mods = grad_modules()
    if not mods:
        return False
    low = str(name or "").strip().lower()
    return ("all" in mods) or (low in mods)


def rollout_steps() -> str:
    """Return ``AFM_ROLLOUT_STEPS`` normalized to ``'1' | '4' | '8' | 'while'`` (default ``'1'``)."""
    raw = (get_env_str("AFM_ROLLOUT_STEPS", default="1") or "1").lower()
    if raw in ("1", "4", "8", "while"):
        return raw
    return "1"


def diff_tile_cache_enabled() -> bool:
    """Return ``AFM_DIFF_TILE_CACHE`` toggle (default ``True``)."""
    return get_env_bool("AFM_DIFF_TILE_CACHE", default=True)


def hopper_wide_mode() -> str:
    """Return ``AFM_HOPPER_WIDE`` normalized to ``'off' | 'auto' | 'on' | 'profile'`` (default ``'off'``)."""
    raw = (get_env_str("AFM_HOPPER_WIDE", default="off") or "off").lower()
    if raw in ("off", "0", "false", "no"):
        return "off"
    if raw == "profile":
        return "profile"
    if raw in ("on", "1", "true", "yes"):
        return "on"
    if raw == "auto":
        return "auto"
    return "off"


def w8_scope() -> str:
    """Return explicit ``AFM_W8`` opt-in scope (default ``''`` = disabled)."""
    return (get_env_str("AFM_W8", default="") or "").lower()


def w8_format() -> str:
    """Return ``AFM_W8_FORMAT`` weight format name (default ``'e4m3_g32'``)."""
    return (get_env_str("AFM_W8_FORMAT", default="e4m3_g32") or "e4m3_g32").lower()


def esmc_residency_mode() -> str:
    """Return ``AFM_ESMC_RESIDENCY`` policy (``'auto' | 'resident' | 'staged'``)."""
    raw = (get_env_str("AFM_ESMC_RESIDENCY", default="auto") or "auto").lower()
    if raw in ("auto", "resident", "staged"):
        return raw
    return "auto"


_TPU_ENV_HINTS = (
    "TPU_NAME",
    "TPU_ACCELERATOR_TYPE",
    "TPU_LIBRARY_PATH",
    "XRT_TPU_CONFIG",
    "TPU_VISIBLE_CHIPS",
)
_TPU_PCI_VENDOR = "0x1ae0"
_TPU_PCI_CLASS_PREFIXES = ("0x12", "0xff")


def _has_vfio_tpu_device() -> bool:
    """Detect Google TPU chips exposed via Linux VFIO sysfs without importing JAX."""
    try:
        entries = glob.glob("/sys/class/vfio-dev/vfio*")
    except OSError:
        return False
    for entry in entries:
        suffix = os.path.basename(entry)[4:]
        if not suffix.isdigit():
            continue
        try:
            with open(os.path.join(entry, "device", "vendor"), encoding="utf-8") as fh:
                vendor = fh.read().strip().lower()
        except OSError:
            continue
        if vendor != _TPU_PCI_VENDOR:
            continue
        try:
            with open(os.path.join(entry, "device", "class"), encoding="utf-8") as fh:
                pci_class = fh.read().strip().lower()
        except OSError:
            pci_class = ""
        if pci_class and not pci_class.startswith(_TPU_PCI_CLASS_PREFIXES):
            continue
        return True
    return False


def has_tpu_runtime_hint() -> bool:
    """Check for a possible TPU host without importing accelerator runtimes."""
    if os.environ.get("PJRT_DEVICE", "").strip().upper() == "TPU":
        return True
    for key in ("JAX_PLATFORMS", "JAX_PLATFORM_NAME"):
        raw = os.environ.get(key, "").strip().lower()
        if not raw:
            continue
        tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
        if tokens:
            if "tpu" in tokens:
                return True
            break
    if any(os.environ.get(var, "").strip() for var in _TPU_ENV_HINTS):
        return True
    if not sys.platform.startswith("linux"):
        return False
    return os.path.exists("/dev/accel0") or _has_vfio_tpu_device()


def tpu_msa_fwd_mode() -> str:
    """Return ``AFM_TPU_MSA_FWD`` normalized to ``'auto' | 'xla' | 'pallas' | 'stream'``."""
    raw = (get_env_str("AFM_TPU_MSA_FWD", default="auto") or "auto").lower()
    if raw in ("auto", "xla", "pallas", "stream"):
        return raw
    return "auto"


def tpu_trimul_s2_mxu256_mode() -> str:
    """Return ``AFM_TPU_TRIMUL_S2_MXU256`` normalized mode (default ``'auto'``)."""
    raw = (get_env_str("AFM_TPU_TRIMUL_S2_MXU256", default="auto") or "auto").lower()
    if raw in _FALSY:
        return "off"
    if raw in _TRUTHY:
        return "on"
    return raw


def tpu_torch_xla_enabled() -> bool:
    """Return ``AFM_TPU_TORCH_XLA`` toggle (default ``True`` when not disabled)."""
    if is_disabled():
        return False
    return get_env_bool("AFM_TPU_TORCH_XLA", default=True)


def mps_explicitly_disabled() -> bool:
    """Return True when canonical ``AFM_MPS`` is explicitly set falsy (e.g. ``AFM_MPS=0``)."""
    raw = get_env_str("AFM_MPS", default=None)
    if raw is None:
        return False
    return raw.lower() in _FALSY


def mps_enabled() -> bool:
    """Return whether native Apple Silicon PyTorch MPS routing is enabled (default ``True``).

    Honors ``AFM_DISABLE=1`` (disabled), canonical ``AFM_MPS=0|1``, and legacy
    ``AFM_MPS_EXPERIMENTAL=0|1`` as a fallback alias when ``AFM_MPS`` is unset.
    """
    if is_disabled():
        return False
    return get_env_bool("AFM_MPS", aliases=("AFM_MPS_EXPERIMENTAL",), default=True)


def mps_experimental_enabled() -> bool:
    """Backwards-compatible alias for :func:`mps_enabled` (default ``True``)."""
    return mps_enabled()
