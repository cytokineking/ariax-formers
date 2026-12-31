# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Pure-stdlib lazy attribute namespace for zero-heavy-import public op re-exports."""
from __future__ import annotations

import importlib
import sys
import types
from typing import Any, Mapping


class LazyOpsNamespace(types.ModuleType):
    """Lazy module proxy exposing public backend ops without private submodule imports."""

    def __init__(
        self,
        name: str,
        *,
        attrs: Mapping[str, tuple[str, str]],
        modules: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(name)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_attrs", dict(attrs))
        object.__setattr__(self, "_modules", dict(modules or {}))
        object.__setattr__(self, "_cache", {})
        sys.modules.setdefault(name, self)

    def __getattr__(self, attr: str) -> Any:
        cache: dict[str, Any] = object.__getattribute__(self, "_cache")
        if attr in cache:
            return cache[attr]
        modules: dict[str, str] = object.__getattribute__(self, "_modules")
        if attr in modules:
            val = importlib.import_module(modules[attr])
            cache[attr] = val
            return val
        attrs: dict[str, tuple[str, str]] = object.__getattribute__(self, "_attrs")
        spec = attrs.get(attr)
        if spec is None:
            ns_name = object.__getattribute__(self, "_name")
            raise AttributeError(f"{ns_name!r} has no attribute {attr!r}")
        mod_name, sym_name = spec
        mod = importlib.import_module(mod_name)
        val = getattr(mod, sym_name)
        cache[attr] = val
        return val

    def __dir__(self) -> list[str]:
        attrs: dict[str, tuple[str, str]] = object.__getattribute__(self, "_attrs")
        modules: dict[str, str] = object.__getattribute__(self, "_modules")
        return sorted(set(attrs) | set(modules))

    def __repr__(self) -> str:
        ns_name = object.__getattribute__(self, "_name")
        return f"<LazyOpsNamespace {ns_name}>"
