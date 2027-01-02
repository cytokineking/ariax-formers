# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Shared pure-stdlib provenance, guard, and lazy-refresh helpers for PyTorch plugins."""
from __future__ import annotations

from collections.abc import Callable
import functools
import importlib
from itertools import chain
import sys
import threading
from typing import Any
import weakref

from ariax_formers.core.env import native_trunk_enabled, verbose_summary_enabled
from ariax_formers.core.patch_manager import (
    PATCH_MANAGER,
    PATCH_SOURCE_AUTO_PTH,
    PATCH_SOURCE_EXPLICIT,
    current_patch_source,
    get_instance_patch_owner,
    get_instance_patch_source,
    is_instance_autopatch_opted_out,
    is_instance_method_patched,
    patch_source_priority,
    unpatch_instance_method,
    unpatch_instance_methods_by_source,
)
from ariax_formers.plugins import (
    PatchResult,
    check_plugin_backend_eligibility,
    should_skip_candidate_module,
)


def guarded_plugin_patch(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Check eligibility before acquiring the plugin's reentrant installation guard."""

    @functools.wraps(fn)
    def _guarded(self: Any, *, strict: bool = False, **kwargs: Any) -> PatchResult:
        if not native_trunk_enabled():
            return PatchResult(self.name, active=False, reason="disabled_by_env")
        inelig = check_plugin_backend_eligibility(self.name, strict=strict)
        if inelig is not None:
            return inelig
        with PATCH_MANAGER.install_guard(self.name) as entered:
            if not entered:
                return PatchResult(
                    self.name,
                    active=bool(self._active),
                    reason="already_patched" if self._active else "installing",
                    patched_symbols=tuple(self._patched_symbols),
                )
            return fn(self, strict=strict, **kwargs)

    return _guarded


def is_hook_rescan() -> bool:
    """Return True while the lazy auto-patch import hook is invoking ``plugin.patch()``."""
    from ariax_formers.plugins import _loaded_hook_modules

    for sc in _loaded_hook_modules():
        is_auto_fn = getattr(sc, "is_auto_patch_active", None)
        if callable(is_auto_fn) and is_auto_fn():
            return True
    return False


def can_fallback_restore_forward(mod: Any, plugin_name: str) -> bool:
    """Return True only when fallback restore cannot overwrite an externally replaced ``forward``."""
    del plugin_name
    inst_dict = getattr(mod, "__dict__", None)
    if not isinstance(inst_dict, dict) or "forward" not in inst_dict:
        return True
    live = inst_dict["forward"]
    return bool(getattr(live, "_afm_legacy_wrapper", False))


def promote_autopth_instance(
    mod: Any,
    plugin_name: str,
    *,
    auto_instances: weakref.WeakSet[Any] | None = None,
    lock: threading.RLock | None = None,
    unpatch_fn: Callable[[Any], Any] | None = None,
) -> bool:
    """Remove an ``auto_pth`` patch so direct explicit ``patch_module()`` can reinstall it."""
    if (
        current_patch_source() != PATCH_SOURCE_EXPLICIT
        or is_hook_rescan()
        or get_instance_patch_source(mod, "forward") != PATCH_SOURCE_AUTO_PTH
    ):
        return False
    if unpatch_fn is not None:
        unpatch_fn(mod)
    else:
        unpatch_instance_method(mod, "forward", plugin_name)
    if auto_instances is not None:
        if lock is not None:
            with lock:
                auto_instances.discard(mod)
        else:
            auto_instances.discard(mod)
    return True


def is_autopatch_receiver_opted_out(inst: Any, cls_src: str) -> bool:
    """Return True when *inst* (or its concrete class/module) opts out of ``auto_pth`` patching."""
    if cls_src != PATCH_SOURCE_AUTO_PTH:
        return False
    if is_instance_autopatch_opted_out(inst):
        return True
    if bool(getattr(inst, "__ariax_formers_explicit_api__", False)):
        return True
    inst_cls = type(inst)
    mod_name = str(getattr(inst_cls, "__module__", "") or "")
    if should_skip_candidate_module(mod_name, target_cls=inst_cls):
        return True
    if mod_name:
        from ariax_formers.plugins import _loaded_hook_modules

        for hm in _loaded_hook_modules():
            pkg_fn = getattr(hm, "_package_uses_explicit_api", None)
            if callable(pkg_fn) and pkg_fn(mod_name):
                return True
    return False


def resolve_lazy_cls_source(
    cls_ref: weakref.ReferenceType[Any],
    attr: str = "forward",
) -> str:
    """Resolve the live provenance source for a lazily wrapped class attribute."""
    def_cls = cls_ref()
    return (
        (PATCH_MANAGER.get_source(def_cls, attr) if def_cls is not None else None)
        or PATCH_SOURCE_EXPLICIT
    )


def should_skip_lazy_autopatch(
    cls_ref: weakref.ReferenceType[Any],
    inst: Any,
    attr: str = "forward",
) -> tuple[bool, str]:
    """Return ``(should_skip, cls_src)`` for a lazily wrapped class method receiver."""
    cls_src = resolve_lazy_cls_source(cls_ref, attr)
    return is_autopatch_receiver_opted_out(inst, cls_src), cls_src


def resolve_candidate_class(
    mod_name: str,
    cls_name: str,
    *,
    attr: str = "forward",
) -> tuple[type | None, bool]:
    """Import *mod_name* and return ``(cls, saw_explicit_api)`` honoring opt-outs."""
    if should_skip_candidate_module(mod_name):
        return None, True
    try:
        mod = importlib.import_module(mod_name)
    except (ImportError, ModuleNotFoundError):
        return None, False
    cls = getattr(mod, cls_name, None)
    if not isinstance(cls, type) or not hasattr(cls, attr):
        return None, False
    if should_skip_candidate_module(mod_name, target_cls=cls):
        return None, True
    return cls, False


def begin_plugin_config_upgrade(
    plugin: Any,
    *,
    eff_source: str,
    already_active: bool,
) -> tuple[str | None, bool, bool]:
    """Compute ``(prev_source, upgrading_source, should_apply_config)`` for ``patch()``."""
    prev_source = plugin.patch_source or PATCH_MANAGER.get_plugin_source(plugin.name)
    upgrading_source = already_active and (
        patch_source_priority(eff_source) > patch_source_priority(prev_source)
    )
    should_apply_config = (
        (not already_active)
        or upgrading_source
        or (eff_source == PATCH_SOURCE_EXPLICIT and not is_hook_rescan())
    )
    return prev_source, upgrading_source, should_apply_config


def finalize_plugin_provenance(
    plugin: Any,
    *,
    eff_source: str,
    prev_source: str | None,
    upgrading_source: bool,
    config_changed: bool = False,
    refresh_fn: Callable[..., int] | None = None,
    detail: str = "",
) -> None:
    """Commit provenance upgrades, refresh stale ``auto_pth`` instances, and emit verbose notice."""
    from_autopth = upgrading_source and prev_source == PATCH_SOURCE_AUTO_PTH
    if upgrading_source:
        PATCH_MANAGER.upgrade_plugin_source(plugin.name, eff_source)
    if refresh_fn is not None and (config_changed or from_autopth):
        refresh_fn(include_autopth=from_autopth, include_all_auto=config_changed)
    if from_autopth and verbose_summary_enabled():
        suffix = f" ({detail})" if detail else ""
        sys.stderr.write(
            f"[ariax-formers] Upgraded {plugin.name} from {prev_source} to {eff_source}{suffix}\n"
        )
        sys.stderr.flush()
    plugin._mark_patch_source(eff_source)


def refresh_lazy_plugin_instances(
    plugin_name: str,
    *,
    auto_instances: weakref.WeakSet[Any],
    lock: threading.RLock,
    extra_registries: tuple[Any, ...] = (),
    include_autopth: bool = True,
    include_all_auto: bool = False,
    attrs: tuple[str, ...] = ("forward",),
    unpatch_fn: Callable[[Any], Any],
    cleanup_autopth: Callable[[Any], None],
) -> int:
    """Refresh lazy instances while preserving direct patches and transferred owners.

    Bulk removal needs plugin-specific cleanup. On configuration changes the
    plugin's individual unpatch function already handles its own caches.
    """
    with lock:
        auto_insts = list(auto_instances)
        if include_autopth:
            candidates = {id(obj): obj for obj in chain(auto_insts, *extra_registries)}
    refreshed = 0
    if include_autopth:
        stale_insts = [
            inst
            for inst in candidates.values()
            if any(
                get_instance_patch_owner(inst, attr) == plugin_name
                and get_instance_patch_source(inst, attr) == PATCH_SOURCE_AUTO_PTH
                for attr in attrs
            )
        ]
        unpatch_instance_methods_by_source(plugin_name, PATCH_SOURCE_AUTO_PTH)
        refreshed = len(stale_insts)
        for inst in stale_insts:
            if not any(is_instance_method_patched(inst, attr, owner_plugin=plugin_name) for attr in attrs):
                with lock:
                    auto_instances.discard(inst)
            cleanup_autopth(inst)
    if include_all_auto:
        for inst in auto_insts:
            if is_instance_method_patched(inst, "forward", owner_plugin=plugin_name):
                refreshed += 1
                unpatch_fn(inst)
                with lock:
                    auto_instances.discard(inst)
    return refreshed
