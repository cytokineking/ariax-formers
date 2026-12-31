# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Standalone ``SafeKey`` PyTree compatible with DeepMind AlphaFold / ColabDesign.

Replaces ``from bindcraft.af.alphafold.model import prng`` while preserving
the caller's exact ``SafeKey`` class identity whenever an upstream caller passes
its own ``SafeKey`` instance.
"""
from __future__ import annotations

import threading
from typing import Any

_PYTREE_REGISTERED = False
_PYTREE_LOCK = threading.Lock()


class SafeKey:
    """One-shot JAX PRNG key wrapper matching DeepMind AlphaFold's ``prng.SafeKey``."""

    def __init__(self, key: Any) -> None:
        ensure_safekey_pytree_registered()
        self._key = key
        self._used = False

    def _assert_not_used(self) -> None:
        if self._used:
            raise RuntimeError("Random key has been used previously.")

    def get(self) -> Any:
        self._assert_not_used()
        self._used = True
        return self._key

    def split(self, num_keys: int = 2) -> list[SafeKey]:
        import jax  # type: ignore

        self._assert_not_used()
        self._used = True
        new_keys = jax.random.split(self._key, num_keys)
        return [SafeKey(k) for k in new_keys]

    def duplicate(self, num_keys: int = 2) -> list[SafeKey]:
        self._assert_not_used()
        self._used = True
        return [SafeKey(self._key) for _ in range(num_keys)]

    @classmethod
    def _from_tree(cls, key: Any, used: bool) -> SafeKey:
        inst = cls(key)
        inst._used = bool(used)
        return inst


def ensure_safekey_pytree_registered() -> bool:
    """Register ``SafeKey`` as a JAX PyTree node once JAX is importable.

    Returns ``True`` if registered, ``False`` if JAX is not installed.
    Propagates unexpected registration errors instead of silently ignoring them.
    """
    global _PYTREE_REGISTERED
    if _PYTREE_REGISTERED:
        return True
    try:
        import jax  # type: ignore
    except ModuleNotFoundError:
        return False

    with _PYTREE_LOCK:
        if _PYTREE_REGISTERED:
            return True
        jax.tree_util.register_pytree_node(
            SafeKey,
            lambda sk: ((sk._key,), sk._used),
            lambda used, children: SafeKey._from_tree(children[0], used),
        )
        _PYTREE_REGISTERED = True
        return True


def wrap_like_safekey(template_safe_key: Any, raw_key: Any) -> Any:
    """Wrap *raw_key* using the caller's ``SafeKey`` type if provided, else local ``SafeKey``."""
    if template_safe_key is not None:
        return type(template_safe_key)(raw_key)
    return SafeKey(raw_key)
