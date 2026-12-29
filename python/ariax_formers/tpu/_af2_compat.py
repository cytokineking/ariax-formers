# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Lazy optional AlphaFold2 / ColabDesign compatibility shims for TPU Haiku wrappers.

Zero eager imports of ``jax``, ``haiku``, ``alphafold``, or ``colabdesign``.
Explicit ``Af2ModelBindings`` take priority over optional package discovery.
Never imports ``bindcraft.*`` (already-loaded modules in ``sys.modules`` are
checked dynamically so co-installed ecosystems resolve consistently).
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import importlib
import sys
from typing import Any, Iterator

from ariax_formers.tpu._env import afm_fast_kernels_enabled


@dataclass(frozen=True, slots=True)
class Af2ModelBindings:
    """Exact model objects for one trace. Omitted helpers use local fallbacks."""

    layer_stack: Any = None
    modules: Any = None
    common_modules: Any = None
    prng: Any = None
    utils: Any = None
    accel: Any = None
    glorot_uniform: Any = None


_BINDINGS: ContextVar[Af2ModelBindings | None] = ContextVar("afm_af2_bindings", default=None)

_AF2_PREFIXES: tuple[tuple[str, str], ...] = (
    ("bindcraft", "bindcraft.af.alphafold.model"),
    ("colabdesign", "colabdesign.af.alphafold.model"),
    ("alphafold", "alphafold.model"),
)
_AF2_DEFAULT_PREFIXES: tuple[str, ...] = (
    "alphafold.model",
    "colabdesign.af.alphafold.model",
)


def _resolve_bindings(bindings: Af2ModelBindings | None, helpers: dict[str, Any]) -> Af2ModelBindings | None:
    if bindings is not None and (helpers or not isinstance(bindings, Af2ModelBindings)):
        raise TypeError("Pass an Af2ModelBindings instance or named model helpers")
    return Af2ModelBindings(**helpers) if helpers else bindings


def set_af2_model_bindings(
    bindings: Af2ModelBindings | None = None, **helpers: Any
) -> Af2ModelBindings | None:
    """Register in the current context and return the previous bindings. None restores probing."""
    previous = _BINDINGS.get()
    _BINDINGS.set(_resolve_bindings(bindings, helpers))
    return previous


@contextmanager
def af2_model_bindings(
    bindings: Af2ModelBindings | None = None, **helpers: Any
) -> Iterator[Af2ModelBindings | None]:
    """Scope model references to trace preparation, including nested or concurrent traces."""
    value = _resolve_bindings(bindings, helpers)
    token = _BINDINGS.set(value)
    try:
        yield value
    finally:
        _BINDINGS.reset(token)


def _import_af2_module(subpath: str, owner_module: Any = None) -> Any | None:
    """Resolve AF2 ``<subpath>``, honoring explicit bindings and loaded packages first."""
    bindings = _BINDINGS.get()
    if bindings is not None:
        # Never mix different model packages or SafeKey implementations.
        return getattr(bindings, subpath)

    candidates: list[str] = []
    if owner_module is not None:
        owner_pkg = str(getattr(owner_module.__class__, "__module__", "") or "")
        if "." in owner_pkg:
            cand = f"{owner_pkg.rsplit('.', 1)[0]}.{subpath}"
            if cand not in candidates:
                candidates.append(cand)
    # Prefer exact loaded modules first.
    for _root, prefix in _AF2_PREFIXES:
        cand = f"{prefix}.{subpath}"
        if sys.modules.get(cand) is not None and cand not in candidates:
            candidates.append(cand)
    # Then prefer packages whose root or submodule tree is already loaded.
    for root, prefix in _AF2_PREFIXES:
        cand = f"{prefix}.{subpath}"
        if cand in candidates:
            continue
        if sys.modules.get(root) is not None or any(
            k.startswith(f"{root}.") and mod is not None for k, mod in list(sys.modules.items())
        ):
            candidates.append(cand)
    # Finally fall back to standard importable packages.
    for prefix in _AF2_DEFAULT_PREFIXES:
        cand = f"{prefix}.{subpath}"
        if cand not in candidates:
            candidates.append(cand)

    for mod_name in candidates:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            return mod
    for mod_name in candidates:
        if mod_name == "bindcraft" or mod_name.startswith("bindcraft."):
            continue
        try:
            return importlib.import_module(mod_name)
        except ImportError:
            continue
    return None


class _AccelShim:
    """Minimal stand-in for optional AF2 acceleration helper calls."""

    @staticmethod
    def fast_kernels_enabled() -> bool:
        return afm_fast_kernels_enabled()

    @staticmethod
    def attend(*args: Any, **kwargs: Any) -> Any:
        bindings = _BINDINGS.get()
        if bindings is not None and bindings.accel is not None:
            return bindings.accel.attend(*args, **kwargs)
        mod = _import_af2_module("modules")
        if mod is not None and hasattr(mod, "attend"):
            return mod.attend(*args, **kwargs)
        bc_accel = sys.modules.get("bindcraft.af.accel")
        if bc_accel is not None and hasattr(bc_accel, "attend"):
            return bc_accel.attend(*args, **kwargs)
        raise ImportError(
            "Fallback attention requires 'alphafold' or 'colabdesign' to be installed, "
            "a loaded host accel module, or af2_model_bindings(accel=...)."
        )


accel = _AccelShim()


def load_layer_stack() -> Any:
    """Load AlphaFold2 ``layer_stack`` module lazily."""
    mod = _import_af2_module("layer_stack")
    if mod is None:
        raise ImportError(
            "TPU layer_stack remat execution requires 'alphafold' or 'colabdesign' "
            "to be installed, or af2_model_bindings(layer_stack=...)."
        )
    return mod


def load_common_modules() -> Any:
    mod = _import_af2_module("common_modules")
    if mod is not None:
        return mod
    return _CommonModulesFallback


def load_modules() -> Any:
    mod = _import_af2_module("modules")
    if mod is None:
        raise ImportError(
            "Haiku Triangle/Transition module construction requires 'alphafold' or "
            "'colabdesign' to be installed, or af2_model_bindings(modules=...)."
        )
    return mod


def load_prng() -> Any:
    mod = _import_af2_module("prng")
    if mod is not None:
        return mod
    return _PrngFallback


def load_utils() -> Any:
    mod = _import_af2_module("utils")
    if mod is not None:
        return mod
    return _UtilsFallback


def glorot_uniform() -> Any:
    bindings = _BINDINGS.get()
    if bindings is not None and bindings.glorot_uniform is not None:
        return bindings.glorot_uniform()
    mod = _import_af2_module("modules")
    if mod is not None and hasattr(mod, "glorot_uniform"):
        return mod.glorot_uniform()
    import haiku as hk

    return hk.initializers.VarianceScaling(scale=1.0, mode="fan_avg", distribution="uniform")


class _CommonModulesFallback:
    """Minimal pure-JAX/Haiku fallback for AF2 ``common_modules`` helpers."""

    @staticmethod
    def get_initializer_scale(initializer_name: str, input_shape: tuple[int, ...]) -> Any:
        import haiku as hk

        name = str(initializer_name or "linear").lower()
        if name == "zeros":
            return hk.initializers.Constant(0.0)
        if name == "relu":
            return hk.initializers.VarianceScaling(
                scale=2.0, mode="fan_in", distribution="truncated_normal"
            )
        if name == "linear":
            return hk.initializers.VarianceScaling(
                scale=1.0, mode="fan_in", distribution="truncated_normal"
            )
        if name == "gating":
            return hk.initializers.Constant(0.0)
        return hk.initializers.VarianceScaling(scale=1.0, mode="fan_avg", distribution="uniform")

    @staticmethod
    def LayerNorm(*args: Any, **kwargs: Any) -> Any:
        import haiku as hk

        return hk.LayerNorm(*args, **kwargs)


class _PrngFallback:
    @staticmethod
    def should_skip_dropout(dropout_rate: float, global_config: Any, use_dropout: bool) -> bool:
        """Bypass only a statically proven no-op; never concretize traced scalars."""
        import numpy as np

        if (
            isinstance(dropout_rate, (int, float, np.integer, np.floating))
            and not isinstance(dropout_rate, bool)
            and dropout_rate == 0
        ):
            return True
        getter = getattr(global_config, "get", None)
        deterministic = (
            getter("deterministic", False)
            if callable(getter)
            else getattr(global_config, "deterministic", False)
        )
        if isinstance(deterministic, (bool, np.bool_)) and deterministic:
            return True
        return isinstance(use_dropout, (bool, np.bool_)) and not use_dropout


class _UtilsFallback:
    @staticmethod
    def final_init(global_config: Any) -> str:
        getter = getattr(global_config, "get", None)
        zero_init = (
            getter("zero_init", True)
            if callable(getter)
            else getattr(global_config, "zero_init", True)
        )
        return "zeros" if zero_init else "linear"
