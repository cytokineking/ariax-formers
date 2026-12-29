# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Minimal pre-JAX Cloud TPU detection & chip-visibility helpers.

Intentionally stdlib-only and NEVER imports JAX so CLI startup, allocator
configuration, compile-cache namespacing, and multi-chip worker launchers can
inspect TPU environments without initializing PJRT / libtpu.
"""
from __future__ import annotations

import glob
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import threading
import time
from collections.abc import Mapping
from typing import Any

_ACCEL_TYPE_RE = re.compile(r"^v(\d+)([a-z]*)-(\d+)$", re.IGNORECASE)
_JAX_VER_RE = re.compile(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?")
_TPU_ENV_KEYS = ("TPU_ACCELERATOR_TYPE", "TPU_LIBRARY_PATH", "XRT_TPU_CONFIG", "TPU_VISIBLE_CHIPS")
_TPU_PCI_VENDOR = "0x1ae0"
_TPU_PCI_CLASS_PREFIXES = ("0x12", "0xff")
_TPU_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_TPU_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
_DEFAULT_TPU_VMEM_BYTES = 128 * 1024 * 1024
TPU_MIN_JAX_VERSION = (0, 8, 0)
TPU_LEGACY_JAX_INSTALL_HINT = (
    'TPU Pallas Mosaic requires Python >= 3.11 and jax[tpu]>=0.8.0 '
    '(failing open to stock XLA). Upgrade Python (e.g. uv venv -p 3.12) '
    'and run: pip install "ariax-formers[tpu]"'
)
_TPU_QUAL_KERNEL_FILES = (
    "_pallas_tpu.py",
    "_pallas_tpu_ops.py",
    "_pallas_transition_tpu.py",
    "_pallas_pair_boundary_tpu.py",
    "_pallas_trimul_tpu.py",
    "_pallas_trimul_mosaic.py",
    "_pallas_ipa_tpu.py",
    "_tpu_trimul_resident.py",
    "_tpu_triattn_resident.py",
    "_accel_tpu.py",
    "_tpu_tuning.py",
    "_tpu_remat.py",
)


def _platform_selector_tokens(mapping: Mapping[str, str]) -> list[str]:
    for key in ("JAX_PLATFORMS", "JAX_PLATFORM_NAME"):
        raw = str(mapping.get(key, "") or "").strip().lower()
        if not raw:
            continue
        tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
        if tokens:
            return tokens
    return []


def _vfio_tpu_chip_indices() -> list[str]:
    """Enumerate Google TPU chips exposed via Linux VFIO sysfs without importing JAX."""
    indices: list[int] = []
    try:
        entries = glob.glob("/sys/class/vfio-dev/vfio*")
    except OSError:
        return []
    for entry in entries:
        base = os.path.basename(entry)
        suffix = base[4:]
        if not suffix.isdigit():
            continue
        try:
            with open(os.path.join(entry, "device", "vendor"), encoding="utf-8") as fh:
                vendor = fh.read().strip().lower()
        except OSError:
            continue
        if vendor != _TPU_PCI_VENDOR:
            continue
        class_path = os.path.join(entry, "device", "class")
        try:
            with open(class_path, encoding="utf-8") as fh:
                pci_class = fh.read().strip().lower()
        except OSError:
            pci_class = ""
        if pci_class and not pci_class.startswith(_TPU_PCI_CLASS_PREFIXES):
            continue
        indices.append(int(suffix))
    return [str(idx) for idx in sorted(set(indices))[:8]]


def _local_tpu_chip_indices() -> list[str]:
    """Enumerate local host TPU device files (/dev/accel* or Google VFIO TPUs)."""
    accel_indices: list[int] = []
    try:
        for path in glob.glob("/dev/accel*"):
            suffix = os.path.basename(path)[5:]
            if suffix.isdigit():
                accel_indices.append(int(suffix))
    except OSError:
        pass
    if accel_indices:
        return [str(idx) for idx in sorted(set(accel_indices))[:8]]
    return _vfio_tpu_chip_indices()


def _has_tpu_device_files() -> bool:
    if os.path.exists("/dev/accel0"):
        return True
    if _vfio_tpu_chip_indices():
        return True
    try:
        vfio = glob.glob("/dev/vfio/*")
        if any(os.path.basename(p).isdigit() for p in vfio):
            # Only treat anonymous /dev/vfio/<n> as TPU when paired with libtpu or TPU env markers.
            if any(os.environ.get(k, "").strip() for k in _TPU_ENV_KEYS):
                return True
    except OSError:
        pass
    return False


def tpu_requested(env: Mapping[str, str] | None = None) -> bool:
    """Return True when Cloud TPU is selected or present without importing JAX."""
    mapping = os.environ if env is None else env
    tokens = _platform_selector_tokens(mapping)
    if tokens:
        return "tpu" in tokens
    return tpu_present(env)


def tpu_present(env: Mapping[str, str] | None = None) -> bool:
    """Look for TPU markers independently of the parent process's JAX backend."""
    mapping = os.environ if env is None else env
    if any(str(mapping.get(k, "") or "").strip() for k in _TPU_ENV_KEYS):
        return True
    if env is None:
        return _has_tpu_device_files()
    return False


def tpu_accelerator_name(env: Mapping[str, str] | None = None) -> str | None:
    """Return normalized TPU accelerator type (e.g. 'v5e-1', 'v6e-8') or 'tpu'."""
    mapping = os.environ if env is None else env
    raw = str(mapping.get("TPU_ACCELERATOR_TYPE", "") or "").strip().lower()
    if raw:
        return re.sub(r"[^a-z0-9._-]+", "-", raw).strip("-") or "tpu"
    if tpu_requested(env):
        return "tpu"
    return None


def _chip_count_from_accelerator_type(raw_type: str) -> int | None:
    """Parse local host chip count from TPU_ACCELERATOR_TYPE.

    Notes:
      - v5e / v6e (1 TensorCore per chip): v5e-1 -> 1, v5e-4 -> 4, v5e-8 -> 8,
        v6e-1 -> 1, v6e-4 -> 4, v6e-8 -> 8 (capped at 8 chips/host).
      - v4 / v5p (2 TensorCores per chip in slice naming): v4-8 -> 4 chips/host,
        v5p-8 -> 4 chips/host (capped at 4 chips/host).
    """
    m = _ACCEL_TYPE_RE.match(raw_type.strip().lower())
    if not m:
        return None
    gen = int(m.group(1))
    suffix_kind = m.group(2)
    count = int(m.group(3))
    if count <= 0:
        return None
    if gen >= 5 and suffix_kind == "e":
        # v5e, v6e: 1 core/chip, up to 8 chips per single host.
        return min(count, 8)
    if (gen == 4 and suffix_kind == "") or (gen == 5 and suffix_kind == "p"):
        # v4, v5p: 2 cores/chip in slice notation (e.g. v4-8 / v5p-8 == 4 chips/host).
        return max(1, min(count // 2 if count >= 2 else 1, 4))
    return min(count, 8)


def _reconcile_chip_count(expected_count: int, local_chips: list[str]) -> list[str]:
    """Reconcile env-derived chip count against locally observed device files without overstating slices."""
    if expected_count <= 0:
        return []
    if local_chips:
        if len(local_chips) <= expected_count:
            return local_chips
        return local_chips[:expected_count]
    return [str(i) for i in range(expected_count)]


def resolve_tpu_chip_selection(chips: list[str], selector: str | int | list | tuple | None) -> tuple[list[str], list[str]]:
    """Resolve user TPU chip selector against visible physical chips.

    Returns ``(selected_physical_chips, missing_tokens)``.
    Disambiguates overlapping logical ordinals vs physical chip IDs (e.g.
    ``TPU_VISIBLE_CHIPS=1,2,3`` with ``gpu_ids=0,2``):
      - If all requested tokens are visible physical IDs and at least one is not a
        valid logical ordinal, interpret all tokens as physical chip IDs.
      - Otherwise prefer logical ordinals (matching ``CUDA_VISIBLE_DEVICES``
        semantics) and fall back to physical chip IDs for out-of-range tokens
        such as ``chips=['4','5','6','7']`` with ``selector='5,7'``.
    """
    if selector in (None, "", "all"):
        return list(chips), []
    named = selector.split(",") if isinstance(selector, str) else selector if isinstance(selector, (list, tuple)) else [selector]
    requested = [str(device).strip() for device in named if str(device).strip()]
    if not requested:
        return list(chips), []
    ordinal_map = {str(i): chip for i, chip in enumerate(chips)}
    physical_map = {chip: chip for chip in chips}
    all_physical = all(tok in physical_map for tok in requested)
    all_ordinal = all(tok in ordinal_map for tok in requested)
    if all_physical and not all_ordinal:
        aliases = ordinal_map | physical_map
    else:
        aliases = physical_map | ordinal_map
    missing = [tok for tok in requested if tok not in aliases]
    selected = list(dict.fromkeys(aliases[tok] for tok in requested if tok in aliases))
    return selected, missing


def visible_tpu_chips(env: Mapping[str, str] | None = None) -> list[str]:
    """Enumerate chips only when this process requests a TPU backend."""
    return discover_tpu_chips(env) if tpu_requested(env) else []


def discover_tpu_chips(env: Mapping[str, str] | None = None) -> list[str]:
    """Enumerate visible chips for a confirmed TPU target, including a child process.

    Precedence:
      1. Explicit `TPU_VISIBLE_CHIPS` (comma-separated chip indices).
      2. `TPU_ACCELERATOR_TYPE` suffix reconciled against locally observed device
         files (preserves Colab `v5e-1` with `TPU_CHIPS_PER_HOST_BOUNDS=2,2,1`
         while never overstating sliced hosts that expose fewer VFIO/accel files).
      3. `TPU_CHIPS_PER_HOST_BOUNDS` product (only when accelerator type is absent),
         likewise reconciled against local device files when `env is None`.
      4. Local TPU device files (`/dev/accel*` or Google `0x1ae0` VFIO sysfs entries,
         only when `env is None`, because Cloud TPU VMs omit `TPU_ACCELERATOR_TYPE`
         and `TPU_CHIPS_PER_HOST_BOUNDS` by default).
      5. ['0'] for a confirmed TPU target with unknown topology.
    """
    mapping = os.environ if env is None else env
    raw_vis = str(mapping.get("TPU_VISIBLE_CHIPS", "") or "").strip()
    if raw_vis:
        chips: list[str] = []
        for tok in raw_vis.split(","):
            t = tok.strip()
            if not t:
                continue
            if t not in chips:
                chips.append(t)
        return chips
    local_chips = _local_tpu_chip_indices() if env is None else []
    accel_type = str(mapping.get("TPU_ACCELERATOR_TYPE", "") or "").strip()
    if accel_type:
        n = _chip_count_from_accelerator_type(accel_type)
        if n is not None:
            return _reconcile_chip_count(n, local_chips)
    bounds = str(mapping.get("TPU_CHIPS_PER_HOST_BOUNDS", "") or "").strip()
    if bounds:
        try:
            parts = [int(p.strip()) for p in bounds.split(",") if p.strip()]
            if parts and all(p > 0 for p in parts):
                prod = 1
                for p in parts:
                    prod *= p
                if 1 <= prod <= 8:
                    return _reconcile_chip_count(prod, local_chips)
        except ValueError:
            pass
    if local_chips:
        return local_chips
    return ["0"]


def tpu_disk_qual_cache_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when persistent disk caching of TPU kernel selftests is enabled."""
    mapping = os.environ if env is None else env
    from ariax_formers.tpu._env import get_tpu_env
    raw = str(get_tpu_env("AFM_TPU_DISK_QUAL_CACHE", "1", env=mapping) or "1").strip().lower()
    return raw not in _TPU_FALSE_VALUES


def tpu_kernel_version_hash(paths: tuple[str, ...] | None = None) -> str:
    """Hash TPU kernel source files so any kernel edit invalidates disk qualification caches."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    targets = paths if paths is not None else tuple(os.path.join(base_dir, name) for name in _TPU_QUAL_KERNEL_FILES)
    digest = hashlib.sha256()
    for path in sorted(targets):
        name = os.path.basename(path)
        digest.update(name.encode("utf-8"))
        digest.update(b"\x00")
        try:
            with open(path, "rb") as fh:
                digest.update(fh.read())
        except OSError:
            digest.update(b"<missing>")
        digest.update(b"\x00")
    return digest.hexdigest()[:16]


def parse_tpu_hw_label(label: str | None) -> tuple[int, int, int, str] | None:
    """Parse a TPU chip/device_kind/accelerator label into ``(vmem_bytes, cores, mxu, chip)``."""
    if not label:
        return None
    low = str(label).strip().lower()
    if not low or low in ("non_tpu", "tpu", "unknown", "other"):
        return None
    if "v6" in low or "trillium" in low:
        return (128 * 1024 * 1024, 1, 256, "v6e")
    if "v5e" in low or "v5lite" in low or "v5 lite" in low or low == "5e":
        return (128 * 1024 * 1024, 1, 128, "v5e")
    if "v5p" in low or low == "5p" or low == "tpu v5" or low == "v5":
        return (64 * 1024 * 1024, 2, 128, "v5p")
    if "v4" in low:
        return (16 * 1024 * 1024, 2, 128, "v4")
    return None


def resolve_tpu_hw_fallback(
    device_kind: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[int, int, int, str]:
    """Infer ``(vmem_bytes, cores, mxu, chip)`` from ``device_kind`` then ``TPU_ACCELERATOR_TYPE``."""
    parsed = parse_tpu_hw_label(device_kind)
    if parsed is not None:
        return parsed
    mapping = os.environ if env is None else env
    parsed = parse_tpu_hw_label(str(mapping.get("TPU_ACCELERATOR_TYPE", "") or ""))
    if parsed is not None:
        return parsed
    return (_DEFAULT_TPU_VMEM_BYTES, 1, 128, "tpu")


def query_tpu_hw_info(
    jax_mod: Any = None,
    pltpu_mod: Any = None,
    env: Mapping[str, str] | None = None,
) -> tuple[int, int, int, str]:
    """Canonical TPU HW query returning ``(vmem_bytes, cores, mxu, chip)``.

    Prefers ``pltpu.get_tpu_info()``; on ``AttributeError``/``Exception`` (e.g.
    ``jax < 0.8.0``), falls back cleanly to parsing ``jax.devices()[0].device_kind``
    and then ``TPU_ACCELERATOR_TYPE`` so ``v6e`` never misdetects as ``mxu=128``.
    """
    if jax_mod is None:
        jax_mod = sys.modules.get("jax")
    device_kind: str | None = None
    if jax_mod is not None:
        try:
            devs = jax_mod.devices()
            if devs:
                device_kind = getattr(devs[0], "device_kind", None)
        except Exception:
            device_kind = None
    try:
        pt = pltpu_mod
        if pt is None:
            from jax.experimental.pallas import tpu as pt  # type: ignore[no-redef]
        ti = pt.get_tpu_info()
        cv = getattr(ti, "chip_version", None)
        raw_label = str(getattr(cv, "value", cv) or "").strip()
        parsed = parse_tpu_hw_label(raw_label) or parse_tpu_hw_label(device_kind)
        if parsed is None:
            mapping = os.environ if env is None else env
            parsed = parse_tpu_hw_label(str(mapping.get("TPU_ACCELERATOR_TYPE", "") or ""))
        label = raw_label or (parsed[3] if parsed is not None else "tpu")
        vmem = int(getattr(ti, "vmem_capacity_bytes", 0) or (parsed[0] if parsed is not None else _DEFAULT_TPU_VMEM_BYTES))
        mxu = int(getattr(ti, "mxu_column_size", 0) or (parsed[2] if parsed is not None else 128))
        cores = int(getattr(ti, "num_cores", 0) or 0)
        if cores <= 0:
            cores = parsed[1] if parsed is not None else 1
        elif cores <= 1 and ("v5p" in label.lower() or label.lower() == "tpu v5"):
            cores = 2
        return (vmem, max(1, cores), mxu, label)
    except Exception:
        return resolve_tpu_hw_fallback(device_kind=device_kind, env=env)


def tpu_jax_version_supported(
    *,
    env: Mapping[str, str] | None = None,
    jax_version: str | None = None,
    has_get_tpu_info: bool | None = None,
) -> tuple[bool, str | None]:
    """Return ``(supported, reason)`` checking ``jax >= 0.8.0`` and ``pltpu.get_tpu_info``.

    Honors opt-in escape hatch ``AFM_TPU_ALLOW_LEGACY_JAX=1``. Never imports ``jax``
    when checking version metadata.
    """
    mapping = os.environ if env is None else env
    from ariax_formers.tpu._env import get_tpu_env

    allow_legacy = str(get_tpu_env("AFM_TPU_ALLOW_LEGACY_JAX", "", env=mapping) or "").strip().lower()
    if allow_legacy in _TPU_TRUE_VALUES:
        return True, None
    ver_str = jax_version
    if ver_str is None:
        jax_mod = sys.modules.get("jax")
        if jax_mod is not None:
            ver_str = getattr(jax_mod, "__version__", None)
        if ver_str is None:
            try:
                ver_str = importlib.metadata.version("jax")
            except Exception:
                return True, None
    ver_text = str(ver_str or "").strip()
    m = _JAX_VER_RE.match(ver_text)
    if m is not None:
        maj = int(m.group(1))
        mn = int(m.group(2) or 0)
        pat = int(m.group(3) or 0)
        if (maj, mn, pat) < TPU_MIN_JAX_VERSION:
            return False, f"unsupported_jax_version:{ver_text}"
    eff_has = has_get_tpu_info
    if eff_has is None:
        pltpu_mod = sys.modules.get("jax.experimental.pallas.tpu")
        if pltpu_mod is not None:
            eff_has = hasattr(pltpu_mod, "get_tpu_info")
    if eff_has is False:
        return False, f"unsupported_jax_version:{ver_text or 'unknown'}_no_get_tpu_info"
    return True, None


def _resolve_cache_root(env: Mapping[str, str] | None = None) -> str | None:
    if env is None:
        from ariax_formers.core import env as afm_env

        return afm_env.cache_root()
    override = str(env.get("AFM_CACHE_DIR", "") or "").strip()
    if override:
        return os.path.expanduser(override)
    xdg = str(env.get("XDG_CACHE_HOME", "") or "").strip()
    if xdg:
        return os.path.join(os.path.expanduser(xdg), "ariax_formers")
    home = str(env.get("HOME", "") or "").strip() or os.path.expanduser("~")
    if not home:
        return None
    return os.path.join(home, ".cache", "ariax_formers")


def tpu_qual_cache_dir(env: Mapping[str, str] | None = None) -> str | None:
    """Resolve local directory for persisted TPU qualification results (stdlib-only)."""
    mapping = os.environ if env is None else env
    from ariax_formers.tpu._env import get_tpu_env
    override = str(get_tpu_env("AFM_TPU_QUAL_CACHE_DIR", "", env=mapping) or "").strip()
    if override:
        return None if "://" in override else override
    jax_cache = str(mapping.get("JAX_COMPILATION_CACHE_DIR", "") or "").strip()
    if jax_cache and "://" not in jax_cache:
        return os.path.join(jax_cache, ".tc2_tpu_qual")
    root = _resolve_cache_root(env)
    if not root or "://" in root:
        return None
    return os.path.join(root, "tpu_qual")


def tpu_qual_cache_key(
    *,
    namespace: str,
    subkey: str = "",
    libtpu_version: str | None = None,
    jax_version: str | None = None,
    chip_version: str | None = None,
    kernel_version_hash: str | None = None,
) -> str:
    """Build deterministic cache key isolated by (libtpu, jax, chip, kernel_version_hash)."""
    khash = tpu_kernel_version_hash() if kernel_version_hash is None else str(kernel_version_hash)
    payload = {
        "schema": 1,
        "namespace": str(namespace or "default"),
        "subkey": str(subkey or ""),
        "libtpu_version": str(libtpu_version or "unknown"),
        "jax_version": str(jax_version or "unknown"),
        "chip_version": str(chip_version or "unknown"),
        "kernel_version_hash": khash,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def _tpu_qual_entry_path(cache_key: str, *, env: Mapping[str, str] | None = None) -> str | None:
    cache_dir = tpu_qual_cache_dir(env)
    if not cache_dir:
        return None
    safe_key = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(cache_key or "")).strip("_")
    if not safe_key:
        return None
    return os.path.join(cache_dir, f"qual_{safe_key}.json")


def read_tpu_qual_cache(cache_key: str, *, env: Mapping[str, str] | None = None) -> bool | None:
    """Read a persisted TPU qualification verdict, returning None on miss/disabled/corruption."""
    if not tpu_disk_qual_cache_enabled(env):
        return None
    path = _tpu_qual_entry_path(cache_key, env=env)
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, Mapping) or data.get("key") != cache_key or data.get("schema") != 1:
        return None
    ok = data.get("ok")
    return ok if isinstance(ok, bool) else None


def write_tpu_qual_cache(
    cache_key: str,
    ok: bool,
    *,
    metadata: Mapping[str, object] | None = None,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Atomically persist a TPU qualification verdict on disk; returns path or None."""
    if not tpu_disk_qual_cache_enabled(env):
        return None
    path = _tpu_qual_entry_path(cache_key, env=env)
    if not path:
        return None
    cache_dir = os.path.dirname(path)
    tmp_path = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    payload: dict[str, object] = {
        "schema": 1,
        "key": cache_key,
        "ok": bool(ok),
        "written_at": round(time.time(), 3),
    }
    if metadata:
        payload["metadata"] = dict(metadata)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, sort_keys=True, separators=(",", ":"))
            fh.write("\n")
        os.replace(tmp_path, path)
        return path
    except OSError:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return None
