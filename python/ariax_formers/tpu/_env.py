# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Pure-stdlib environment variable resolution for the Cloud TPU backend.

Canonical prefix is ``AFM_*`` / ``AFM_TPU_*``. Legacy ``TC2_*`` / ``TC2_TPU_*``
and ``BC2_*`` / ``BC2_TPU_*`` names are honored as fallbacks whenever the
canonical ``AFM_*`` variable is unset or empty, preserving existing SKU-aware
``v5e``/``v5p``/``v6e`` tuning overrides.

Intentionally NEVER imports ``jax``, ``haiku``, ``torch``, or any kernel module.
"""
from __future__ import annotations

from collections.abc import Mapping
import os

from ariax_formers.core.env import (
    get_env_bool,
    get_env_int,
    get_env_str,
    is_disabled as _core_is_disabled,
)

_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})

ENV_AFM_BACKEND = "AFM_BACKEND"
ENV_AFM_PRECISION = "AFM_PRECISION"
ENV_AFM_VERBOSE = "AFM_VERBOSE"
ENV_AFM_DISABLE = "AFM_DISABLE"
ENV_AFM_FAST_KERNELS = "AFM_FAST_KERNELS"


def tpu_env_names(name: str) -> tuple[str, ...]:
    """Expand a canonical or legacy TPU env var name to ``(AFM_*, TC2_*, BC2_*)``."""
    raw = str(name or "").strip()
    if raw.startswith("AFM_TPU_"):
        suffix = raw[len("AFM_TPU_") :]
        return (f"AFM_TPU_{suffix}", f"TC2_TPU_{suffix}", f"BC2_TPU_{suffix}")
    if raw.startswith("TC2_TPU_"):
        suffix = raw[len("TC2_TPU_") :]
        return (f"AFM_TPU_{suffix}", f"TC2_TPU_{suffix}", f"BC2_TPU_{suffix}")
    if raw.startswith("BC2_TPU_"):
        suffix = raw[len("BC2_TPU_") :]
        return (f"AFM_TPU_{suffix}", f"TC2_TPU_{suffix}", f"BC2_TPU_{suffix}")
    if raw in ("AFM_FAST_KERNELS", "TC2_FAST_KERNELS", "BC2_FAST_KERNELS"):
        return ("AFM_FAST_KERNELS", "TC2_FAST_KERNELS", "BC2_FAST_KERNELS")
    if raw in ("AFM_VERBOSE", "TC2_LOG_COMPILES", "BC2_LOG_COMPILES"):
        return ("AFM_VERBOSE", "TC2_LOG_COMPILES", "BC2_LOG_COMPILES")
    return (raw,)


def get_tpu_env(
    name: str,
    default: str = "",
    env: Mapping[str, str] | None = None,
) -> str:
    """Return the first non-empty env value across ``AFM_*`` -> ``TC2_*`` -> ``BC2_*``."""
    src = os.environ if env is None else env
    for key in tpu_env_names(name):
        val = src.get(key)
        if val is not None and str(val).strip() != "":
            return str(val)
    return default


def tpu_env_enabled(
    name: str,
    default: str = "0",
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True unless the resolved env value is an explicit falsy token."""
    raw = get_tpu_env(name, default=default, env=env).strip().lower()
    if not raw:
        raw = str(default).strip().lower()
    return raw not in _FALSE_VALUES


def tpu_env_disabled(
    name: str,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when the resolved env value is an explicit falsy token."""
    return get_tpu_env(name, default="1", env=env).strip().lower() in _FALSE_VALUES


def tpu_opt_int(
    name: str,
    env: Mapping[str, str] | None = None,
    *,
    min_val: int = 0,
) -> int | None:
    """Parse an optional integer across ``AFM_*`` -> ``TC2_*`` -> ``BC2_*``."""
    raw = get_tpu_env(name, default="", env=env).strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val >= min_val else None


def tpu_parse_int(
    name: str,
    default: int,
    env: Mapping[str, str] | None = None,
    *,
    min_val: int = 0,
) -> int:
    """Parse an integer with fallback default across ``AFM_*`` -> ``TC2_*`` -> ``BC2_*``."""
    parsed = tpu_opt_int(name, env=env, min_val=min_val)
    return default if parsed is None else parsed


def tpu_parse_bool(
    name: str,
    default: bool,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Parse a strict boolean across ``AFM_*`` -> ``TC2_*`` -> ``BC2_*``."""
    raw = get_tpu_env(name, default="", env=env).strip().lower()
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    return default


ENV_AFM_TPU_DISABLE = "AFM_TPU_DISABLE"
SUPPORTED_TPU_PRECISIONS: tuple[str, ...] = ("exact",)
_EXACT_PRECISION_ALIASES = frozenset({"", "exact", "bf16", "bfloat16"})
_FP32_PRECISION_ALIASES = frozenset({"fp32", "float32", "f32", "strict"})


def is_disabled(env: Mapping[str, str] | None = None) -> bool:
    """Global kill switch: ``AFM_DISABLE=1`` or ``AFM_TPU_DISABLE=1`` disables TPU acceleration."""
    if env is None:
        return _core_is_disabled() or get_env_bool(ENV_AFM_TPU_DISABLE, default=False)
    for key in (ENV_AFM_DISABLE, ENV_AFM_TPU_DISABLE):
        raw = str(env.get(key, "") or "").strip().lower()
        if raw in _TRUE_VALUES:
            return True
    return False


def get_afm_backend(env: Mapping[str, str] | None = None) -> str:
    """Return normalized ``AFM_BACKEND`` value (``''`` when unset)."""
    if env is None:
        val = get_env_str(ENV_AFM_BACKEND, default="")
    else:
        val = str(env.get(ENV_AFM_BACKEND, "") or "").strip()
    return (val or "").lower()


def get_afm_precision(env: Mapping[str, str] | None = None) -> str:
    """Return normalized ``AFM_PRECISION`` value (default ``'exact'``)."""
    if env is None:
        val = get_env_str(ENV_AFM_PRECISION, default="exact")
    else:
        val = str(env.get(ENV_AFM_PRECISION, "") or "").strip() or "exact"
    return val.lower()


def is_tpu_precision_supported(
    raw: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Validate whether *raw* (or ``AFM_PRECISION``) is supported on TPU.

    TPU supports ``('exact',)`` (BF16 exact Mosaic kernels; ``fp32`` declines BF16
    fast kernels). Modes such as ``'fast'`` and ``'big'`` are explicitly rejected.
    """
    tok = get_afm_precision(env=env) if raw is None else str(raw).strip().lower()
    if tok in _EXACT_PRECISION_ALIASES or tok in _FP32_PRECISION_ALIASES:
        return True, tok or "exact"
    return False, tok


def resolve_tpu_precision(env: Mapping[str, str] | None = None) -> str:
    """Resolve TPU precision mode (``'exact'`` or ``'fp32'``), raising on unsupported modes."""
    raw = get_afm_precision(env=env)
    if raw in _EXACT_PRECISION_ALIASES:
        return "exact"
    if raw in _FP32_PRECISION_ALIASES:
        return "fp32"
    raise ValueError(
        f"Unsupported AFM_PRECISION={raw!r} on TPU backend; "
        f"supported_precisions={SUPPORTED_TPU_PRECISIONS!r} (aliases: 'bf16', 'fp32')."
    )


def afm_verbose(env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``AFM_VERBOSE`` (or ``TC2_LOG_COMPILES`` / ``BC2_LOG_COMPILES``) is set."""
    if env is None:
        return get_env_bool(
            ENV_AFM_VERBOSE,
            aliases=("TC2_LOG_COMPILES", "BC2_LOG_COMPILES"),
            default=False,
        )
    return tpu_parse_bool(ENV_AFM_VERBOSE, default=False, env=env)


def afm_fast_kernels_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True unless ``AFM_DISABLE=1`` or ``AFM_FAST_KERNELS``/legacy aliases are falsy."""
    if is_disabled(env=env):
        return False
    return not tpu_env_disabled(ENV_AFM_FAST_KERNELS, env=env)


__all__ = [
    "ENV_AFM_BACKEND",
    "ENV_AFM_DISABLE",
    "ENV_AFM_FAST_KERNELS",
    "ENV_AFM_PRECISION",
    "ENV_AFM_TPU_DISABLE",
    "ENV_AFM_VERBOSE",
    "SUPPORTED_TPU_PRECISIONS",
    "afm_fast_kernels_enabled",
    "afm_verbose",
    "get_afm_backend",
    "get_afm_precision",
    "get_tpu_env",
    "get_env_int",
    "is_disabled",
    "is_tpu_precision_supported",
    "resolve_tpu_precision",
    "tpu_env_disabled",
    "tpu_env_enabled",
    "tpu_env_names",
    "tpu_opt_int",
    "tpu_parse_bool",
    "tpu_parse_int",
]
