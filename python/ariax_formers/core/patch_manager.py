# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Descriptor-safe instance & class-level patch ownership manager.

Pure standard-library at import time: ZERO eager ``jax``, ``torch``, or ``numpy``
imports. Fixes:
  - ``copy.deepcopy(patched_mod)`` executing the original instance's weights
    (instance overrides implement ``__deepcopy__`` and rebind the original
    unbound callable to the copied owner).
  - ``WeakKeyDictionary`` storing bound methods that strongly pin models
    forever (records store weakrefs + unbound functions only, working for both
    hashable and unhashable weak-referenceable instances).
  - Multi-plugin class ownership collisions, reentrant lazy installation,
    partial multi-symbol failures (transactional rollback), and out-of-order
    teardown (strict reverse installation order, restoring only if still owned).
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import copy
from dataclasses import dataclass, replace
import inspect
import threading
import types
from typing import Any
import weakref

_MISSING = object()

PATCH_SOURCE_AUTO_PTH = "auto_pth"
PATCH_SOURCE_LAUNCHER = "launcher_accel"
PATCH_SOURCE_EXPLICIT = "explicit"

_SOURCE_PRIORITY: dict[str, int] = {
    PATCH_SOURCE_AUTO_PTH: 1,
    PATCH_SOURCE_LAUNCHER: 2,
    PATCH_SOURCE_EXPLICIT: 3,
}

_PATCH_SOURCE_LOCAL = threading.local()


def patch_source_priority(source: str | None) -> int:
    """Return integer priority for a patch source (``0`` for ``None``/unknown)."""
    if source is None:
        return 0
    return _SOURCE_PRIORITY.get(str(source), 0)


def higher_patch_source(a: str | None, b: str | None) -> str:
    """Return the higher-priority provenance source between *a* and *b*."""
    pa = patch_source_priority(a)
    pb = patch_source_priority(b)
    if pb > pa:
        return str(b)
    if pa > 0:
        return str(a)
    return PATCH_SOURCE_EXPLICIT


def _normalize_patch_source(source: str | None) -> str:
    if source is None:
        return current_patch_source()
    if source not in _SOURCE_PRIORITY:
        raise ValueError(
            f"Invalid patch source {source!r}; expected one of {tuple(_SOURCE_PRIORITY)}"
        )
    return source


def _source_stack() -> list[str]:
    stack = getattr(_PATCH_SOURCE_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _PATCH_SOURCE_LOCAL.stack = stack
    return stack


def in_patch_source_scope() -> bool:
    """Return True iff the current thread is inside :func:`patch_source_scope`."""
    stack = getattr(_PATCH_SOURCE_LOCAL, "stack", None)
    return bool(stack)


def current_patch_source() -> str:
    """Return the active thread-local patch source (defaults to ``'explicit'``)."""
    stack = getattr(_PATCH_SOURCE_LOCAL, "stack", None)
    if stack:
        return stack[-1]
    return PATCH_SOURCE_EXPLICIT


@contextlib.contextmanager
def patch_source_scope(source: str) -> Iterator[str]:
    """Push *source* as the thread-local provenance for patches installed in this block."""
    eff = _normalize_patch_source(source)
    stack = _source_stack()
    stack.append(eff)
    try:
        yield eff
    finally:
        stack.pop()


class PatchOwnershipError(RuntimeError):
    """Raised when a plugin attempts to overwrite or steal another plugin's patch."""


# ---------------------------------------------------------------------------
# Instance-level deepcopy-safe & GC-safe method patching
# ---------------------------------------------------------------------------


def _safe_instance_dict(mod: Any) -> dict[str, Any]:
    d = object.__getattribute__(mod, "__dict__")
    if not isinstance(d, dict):
        raise TypeError(f"{type(mod).__name__} does not expose a mutable __dict__")
    return d


def _lookup_class_attr(cls: type, attr: str) -> tuple[bool, Any]:
    found, _, raw = _lookup_class_attr_owner(cls, attr)
    return found, raw


def _lookup_class_attr_owner(cls: type, attr: str) -> tuple[bool, type | None, Any]:
    for base in cls.__mro__:
        if attr in base.__dict__:
            return True, base, base.__dict__[attr]
    return False, None, _MISSING


class _BoundInstancePatch:
    """Instance ``__dict__`` callable that never pins its owner and deepcopies cleanly."""

    def __init__(
        self,
        *,
        owner_ref: weakref.ReferenceType[Any],
        owner_id: int,
        attr: str,
        orig_attr: Any,
        orig_kind: str,
        wrapper_fn: Callable[..., Any],
        owner_plugin: str,
        source: str = PATCH_SOURCE_EXPLICIT,
    ) -> None:
        self._owner_ref = owner_ref
        self._owner_id = owner_id
        self._attr = attr
        self._orig_attr = orig_attr
        self._orig_kind = orig_kind
        self._wrapper_fn = wrapper_fn
        self._afm_owner_plugin = owner_plugin
        self._afm_patch_source = source
        self._afm_instance_patched = True
        self.__name__ = getattr(orig_attr, "__name__", attr)
        self.__qualname__ = getattr(orig_attr, "__qualname__", attr)
        self.__doc__ = getattr(orig_attr, "__doc__", None)
        self.__module__ = getattr(orig_attr, "__module__", None)

    @property
    def owner_plugin(self) -> str:
        return self._afm_owner_plugin

    @property
    def patch_source(self) -> str:
        return self._afm_patch_source

    @property
    def __signature__(self) -> inspect.Signature:
        override = getattr(self._wrapper_fn, "__signature__", None)
        if isinstance(override, inspect.Signature):
            return override
        sig = inspect.signature(self._orig_attr)
        params = list(sig.parameters.values())
        if (
            self._orig_kind in ("class_function", "bound_self_method")
            and params
            and params[0].kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ):
            return sig.replace(parameters=params[1:])
        return sig

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        owner = self._owner_ref()
        if owner is None:
            raise ReferenceError(
                f"Patched instance for {self._attr!r} (plugin {self._afm_owner_plugin!r}) "
                "has been garbage-collected."
            )
        return self._wrapper_fn(owner, *args, **kwargs)

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        new_owner = memo.get(self._owner_id)
        if self._orig_kind in ("class_function", "class_descriptor"):
            orig_attr = self._orig_attr
            orig_kind = self._orig_kind
            if new_owner is not None:
                found, unwrapped = PATCH_MANAGER.get_original_attr(type(new_owner), self._attr)
                if found:
                    orig_attr = unwrapped
                    orig_kind = (
                        "class_descriptor"
                        if isinstance(unwrapped, (classmethod, staticmethod))
                        else "class_function"
                    )
                if orig_kind == "class_descriptor":
                    return orig_attr.__get__(new_owner, type(new_owner))
                return types.MethodType(orig_attr, new_owner)
            return orig_attr
        if self._orig_kind == "bound_self_method":
            if new_owner is not None:
                return types.MethodType(self._orig_attr, new_owner)
            return self._orig_attr
        if self._orig_kind == "instance_attr":
            return copy.deepcopy(self._orig_attr, memo)
        return self._orig_attr

    def __repr__(self) -> str:
        return (
            f"<_BoundInstancePatch attr={self._attr!r} "
            f"plugin={self._afm_owner_plugin!r} alive={self._owner_ref() is not None}>"
        )


@dataclass(frozen=True)
class _InstancePatchRecord:
    owner_ref: weakref.ReferenceType[Any]
    owner_id: int
    attr: str
    owner_plugin: str
    was_in_dict: bool
    orig_attr: Any
    orig_kind: str
    installed_patch: _BoundInstancePatch
    source: str = PATCH_SOURCE_EXPLICIT


_INST_LOCK = threading.RLock()
_INST_RECORDS: dict[tuple[int, str], _InstancePatchRecord] = {}
# Opt-outs belong to individual instances, including unhashable modules and
# distinct modules that compare equal. Never keep a module alive here.
_AUTOPATCH_OPTED_OUT_INSTANCES: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()


def mark_instance_autopatch_opted_out(mod: Any) -> None:
    """Mark *mod* as opted out from future auto-patching (e.g. after ``unconvert``)."""
    with _INST_LOCK:
        try:
            _AUTOPATCH_OPTED_OUT_INSTANCES[id(mod)] = mod
        except TypeError:
            pass


def clear_instance_autopatch_opted_out(mod: Any) -> None:
    """Clear a prior auto-patch opt-out marker on *mod*."""
    with _INST_LOCK:
        _AUTOPATCH_OPTED_OUT_INSTANCES.pop(id(mod), None)


def is_instance_autopatch_opted_out(mod: Any) -> bool:
    """Return True if *mod* has been opted out from future auto-patching."""
    with _INST_LOCK:
        return _AUTOPATCH_OPTED_OUT_INSTANCES.get(id(mod), _MISSING) is mod


def _unwrap_class_orig_if_patched(cls: type, attr: str, orig_attr: Any, orig_kind: str) -> tuple[Any, str]:
    """Return the true unwrapped stock descriptor when the defining class attr is patched."""
    found_cls, cls_base, _ = _lookup_class_attr_owner(cls, attr)
    if found_cls and cls_base is not None and PATCH_MANAGER.get_owner(cls_base, attr) is not None:
        has_orig, true_orig = PATCH_MANAGER.get_original_attr(cls_base, attr)
        if has_orig:
            new_kind = (
                "class_descriptor"
                if isinstance(true_orig, (classmethod, staticmethod))
                else "class_function"
            )
            return true_orig, new_kind
    return orig_attr, orig_kind


def _make_instance_cleanup(key: tuple[int, str], owner_ref: weakref.ReferenceType[Any]) -> Callable[[weakref.ReferenceType[Any]], None]:
    def _cleanup(
        dead_ref: weakref.ReferenceType[Any],
        _lock: Any = _INST_LOCK,
        _records: Any = _INST_RECORDS,
    ) -> None:
        del dead_ref
        if _lock is None or _records is None:
            return
        with _lock:
            rec = _records.get(key)
            if rec is not None and rec.owner_ref is owner_ref:
                _records.pop(key, None)

    return _cleanup


def patch_instance_method(
    mod: Any,
    attr: str,
    wrapper_factory: Callable[[Any], Callable[..., Any]],
    *,
    owner_plugin: str,
    strict: bool = True,
    source: str | None = None,
    allow_autopth_takeover: bool = False,
) -> bool:
    """Install a deepcopy-safe, GC-safe method override on *mod*.

    *wrapper_factory* receives the original unbound callable (never a bound
    method referencing *mod*) and must return ``wrapped(self, *args, **kwargs)``.
    Returns ``True`` if newly installed, ``False`` if already patched by the
    same plugin (or declined when ``strict=False``).
    """
    mod_dict = _safe_instance_dict(mod)
    mod_id = id(mod)
    key = (mod_id, attr)

    eff_source = _normalize_patch_source(source)

    with _INST_LOCK:
        existing = _INST_RECORDS.get(key)
        taking_over_existing = False
        if existing is not None and existing.owner_ref() is mod:
            if mod_dict.get(attr) is not existing.installed_patch:
                # A user replaced or deleted the method after installation.
                return False
            if existing.owner_plugin == owner_plugin:
                if patch_source_priority(eff_source) > patch_source_priority(existing.source):
                    existing.installed_patch._afm_patch_source = eff_source
                    _INST_RECORDS[key] = replace(existing, source=eff_source)
                return False
            if (
                allow_autopth_takeover
                and existing.source == PATCH_SOURCE_AUTO_PTH
                and eff_source != PATCH_SOURCE_AUTO_PTH
            ):
                taking_over_existing = True
                was_in_dict = existing.was_in_dict
                orig_attr = existing.orig_attr
                orig_kind = existing.orig_kind
                if orig_kind in ("class_function", "class_descriptor"):
                    orig_attr, orig_kind = _unwrap_class_orig_if_patched(
                        type(mod), attr, orig_attr, orig_kind
                    )
            else:
                msg = (
                    f"Instance method {type(mod).__name__}.{attr} is already owned by "
                    f"plugin {existing.owner_plugin!r} (requested by {owner_plugin!r})"
                )
                if strict:
                    raise PatchOwnershipError(msg)
                return False

        if not taking_over_existing:
            was_in_dict = attr in mod_dict
            if was_in_dict:
                raw_orig = mod_dict[attr]
                if isinstance(raw_orig, _BoundInstancePatch):
                    if raw_orig.owner_plugin == owner_plugin:
                        return False
                    if (
                        allow_autopth_takeover
                        and raw_orig.patch_source == PATCH_SOURCE_AUTO_PTH
                        and eff_source != PATCH_SOURCE_AUTO_PTH
                    ):
                        taking_over_existing = True
                        orig_attr = raw_orig._orig_attr
                        orig_kind = raw_orig._orig_kind
                        was_in_dict = orig_kind in ("instance_attr", "bound_self_method")
                        if orig_kind in ("class_function", "class_descriptor"):
                            orig_attr, orig_kind = _unwrap_class_orig_if_patched(
                                type(mod), attr, orig_attr, orig_kind
                            )
                    else:
                        msg = (
                            f"Instance method {type(mod).__name__}.{attr} is already wrapped by "
                            f"plugin {raw_orig.owner_plugin!r} (requested by {owner_plugin!r})"
                        )
                        if strict:
                            raise PatchOwnershipError(msg)
                        return False
                elif isinstance(raw_orig, types.MethodType) and raw_orig.__self__ is mod:
                    orig_attr = raw_orig.__func__
                    orig_kind = "bound_self_method"
                else:
                    orig_attr = raw_orig
                    orig_kind = "instance_attr"
            else:
                found, cls_base, cls_raw = _lookup_class_attr_owner(type(mod), attr)
                if not found:
                    raise AttributeError(f"{type(mod).__name__!r} object has no attribute {attr!r}")
                if (
                    allow_autopth_takeover
                    and cls_base is not None
                    and PATCH_MANAGER.get_owner(cls_base, attr) is not None
                ):
                    has_orig, true_orig = PATCH_MANAGER.get_original_attr(cls_base, attr)
                    if has_orig:
                        cls_raw = true_orig
                if isinstance(cls_raw, (classmethod, staticmethod)):
                    orig_attr = cls_raw
                    orig_kind = "class_descriptor"
                else:
                    orig_attr = cls_raw
                    orig_kind = "class_function"

        wrapper_fn = wrapper_factory(orig_attr)
        if not callable(wrapper_fn):
            raise TypeError("wrapper_factory must return a callable accepting (self, *args, **kwargs)")

        ref_holder: list[weakref.ReferenceType[Any]] = []

        def _cleanup(
            dead_ref: weakref.ReferenceType[Any],
            _lock: Any = _INST_LOCK,
            _records: Any = _INST_RECORDS,
        ) -> None:
            if _lock is None or _records is None:
                return
            with _lock:
                rec = _records.get(key)
                if rec is not None and (
                    rec.owner_ref is dead_ref or (ref_holder and rec.owner_ref is ref_holder[0])
                ):
                    _records.pop(key, None)

        owner_ref = weakref.ref(mod, _cleanup)
        ref_holder.append(owner_ref)

        patch_obj = _BoundInstancePatch(
            owner_ref=owner_ref,
            owner_id=mod_id,
            attr=attr,
            orig_attr=orig_attr,
            orig_kind=orig_kind,
            wrapper_fn=wrapper_fn,
            owner_plugin=owner_plugin,
            source=eff_source,
        )
        mod_dict[attr] = patch_obj
        _INST_RECORDS[key] = _InstancePatchRecord(
            owner_ref=owner_ref,
            owner_id=mod_id,
            attr=attr,
            owner_plugin=owner_plugin,
            was_in_dict=was_in_dict,
            orig_attr=orig_attr,
            orig_kind=orig_kind,
            installed_patch=patch_obj,
            source=eff_source,
        )
        return True


def _live_instance_patch(mod: Any, attr: str) -> _BoundInstancePatch | None:
    try:
        cur = _safe_instance_dict(mod).get(attr)
    except (AttributeError, TypeError):
        return None
    if isinstance(cur, _BoundInstancePatch) and cur._owner_ref() is mod:
        return cur
    return None


def get_instance_patch_owner(mod: Any, attr: str) -> str | None:
    """Return the owning plugin name for ``mod.<attr>`` if instance-patched, else ``None``."""
    cur = _live_instance_patch(mod, attr)
    return cur.owner_plugin if cur is not None else None


def get_instance_patch_source(mod: Any, attr: str) -> str | None:
    """Return the provenance source for ``mod.<attr>`` if instance-patched, else ``None``."""
    cur = _live_instance_patch(mod, attr)
    return cur.patch_source if cur is not None else None


def is_instance_method_patched(mod: Any, attr: str, *, owner_plugin: str | None = None) -> bool:
    """Return True if ``mod.<attr>`` currently holds an active instance patch."""
    cur = _live_instance_patch(mod, attr)
    return cur is not None and (owner_plugin is None or cur.owner_plugin == owner_plugin)


def _restore_instance_record(rec: _InstancePatchRecord) -> bool:
    owner = rec.owner_ref()
    if owner is None:
        return False
    try:
        mod_dict = _safe_instance_dict(owner)
    except TypeError:
        return False
    if mod_dict.get(rec.attr) is not rec.installed_patch:
        return False
    if rec.was_in_dict:
        if rec.orig_kind == "bound_self_method":
            mod_dict[rec.attr] = types.MethodType(rec.orig_attr, owner)
        else:
            mod_dict[rec.attr] = rec.orig_attr
    else:
        mod_dict.pop(rec.attr, None)
    return True


def unpatch_instance_method(mod: Any, attr: str, owner_plugin: str) -> bool:
    """Restore ``mod.<attr>`` if owned by *owner_plugin* and unmodified since install."""
    key = (id(mod), attr)
    with _INST_LOCK:
        rec = _INST_RECORDS.get(key)
        if rec is None or rec.owner_ref() is not mod:
            return False
        if rec.owner_plugin != owner_plugin:
            return False
        _INST_RECORDS.pop(key, None)
        return _restore_instance_record(rec)


def unpatch_instance_methods_by_source(owner_plugin: str, source: str) -> int:
    """Restore live instance patches owned by *owner_plugin* whose provenance matches *source*."""
    with _INST_LOCK:
        keys = [
            k
            for k, rec in _INST_RECORDS.items()
            if rec.owner_plugin == owner_plugin and rec.source == source
        ]
        recs = [_INST_RECORDS.pop(k) for k in reversed(keys)]
    restored = 0
    for rec in recs:
        if _restore_instance_record(rec):
            restored += 1
    return restored


def unpatch_all_instance_methods(owner_plugin: str | None = None) -> int:
    """Restore all live instance method patches (filtered by *owner_plugin* if given)."""
    with _INST_LOCK:
        keys = [
            k
            for k, rec in _INST_RECORDS.items()
            if owner_plugin is None or rec.owner_plugin == owner_plugin
        ]
        recs = [_INST_RECORDS.pop(k) for k in reversed(keys)]
    restored = 0
    for rec in recs:
        if _restore_instance_record(rec):
            restored += 1
    return restored


def instance_patch_count(owner_plugin: str | None = None) -> int:
    """Return number of live tracked instance patch records."""
    with _INST_LOCK:
        stale = [k for k, rec in _INST_RECORDS.items() if rec.owner_ref() is None]
        for k in stale:
            _INST_RECORDS.pop(k, None)
        if owner_plugin is None:
            return len(_INST_RECORDS)
        return sum(1 for rec in _INST_RECORDS.values() if rec.owner_plugin == owner_plugin)


# ---------------------------------------------------------------------------
# Class & module-level ownership manager
# ---------------------------------------------------------------------------


def _format_symbol(target: Any, attr: str) -> str:
    mod = getattr(target, "__module__", None)
    qname = getattr(target, "__qualname__", None) or getattr(target, "__name__", None)
    if mod and qname:
        return f"{mod}.{qname}.{attr}"
    if qname:
        return f"{qname}.{attr}"
    return f"{type(target).__name__}.{attr}"


@dataclass(frozen=True)
class PatchRecord:
    """Immutable ownership record for one class- or module-level patched attribute."""

    target_id: int
    target_ref: weakref.ReferenceType[Any] | None
    strong_target: Any | None
    attr: str
    owner_plugin: str
    had_attr: bool
    orig_descriptor: Any
    installed_descriptor: Any
    generation: int
    symbol_name: str
    source: str = PATCH_SOURCE_EXPLICIT

    def get_target(self) -> Any | None:
        if self.target_ref is not None:
            return self.target_ref()
        return self.strong_target


class PatchManager:
    """Tracks exclusive symbol ownership, reentrancy guards, transactions, and LIFO teardown."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._generation = 0
        self._records: dict[tuple[int, str], PatchRecord] = {}
        self._install_order: list[PatchRecord] = []
        self._installing: set[str] = set()
        self._tx_local = threading.local()

    def _prune_dead_locked(self) -> None:
        dead_keys = [k for k, rec in self._records.items() if rec.get_target() is None]
        if not dead_keys:
            return
        dead_set = set(dead_keys)
        for k in dead_keys:
            self._records.pop(k, None)
        self._install_order = [
            rec for rec in self._install_order if (rec.target_id, rec.attr) not in dead_set
        ]

    def _tx_stack(self) -> list[tuple[str, list[PatchRecord]]]:
        stack = getattr(self._tx_local, "stack", None)
        if stack is None:
            stack = []
            self._tx_local.stack = stack
        return stack

    def begin_install(self, plugin: str) -> bool:
        """Mark *plugin* as installing; returns ``False`` on reentrant/concurrent attempt."""
        with self._lock:
            if plugin in self._installing:
                return False
            self._installing.add(plugin)
            return True

    def end_install(self, plugin: str) -> None:
        with self._lock:
            self._installing.discard(plugin)

    def is_installing(self, plugin: str) -> bool:
        with self._lock:
            return plugin in self._installing

    def _handoff_set(self) -> set[str]:
        handoff = getattr(self._tx_local, "hook_handoff", None)
        if handoff is None:
            handoff = set()
            self._tx_local.hook_handoff = handoff
        return handoff

    @contextlib.contextmanager
    def _hook_install_guard(self, plugin: str) -> Iterator[bool]:
        """Acquire install ownership for the import hook, allowing one handoff to ``plugin.patch()``."""
        entered = self.begin_install(plugin)
        if not entered:
            yield False
            return
        handoff = self._handoff_set()
        handoff.add(plugin)
        try:
            yield True
        finally:
            handoff.discard(plugin)
            self.end_install(plugin)

    @contextlib.contextmanager
    def install_guard(self, plugin: str) -> Iterator[bool]:
        """Context manager yielding ``True`` iff this caller acquired install ownership."""
        handoff = getattr(self._tx_local, "hook_handoff", None)
        if handoff is not None and plugin in handoff:
            handoff.discard(plugin)
            yield True
            return
        entered = self.begin_install(plugin)
        try:
            yield entered
        finally:
            if entered:
                self.end_install(plugin)

    @contextlib.contextmanager
    def transaction(self, owner_plugin: str) -> Iterator[list[PatchRecord]]:
        """Transactional multi-symbol patch; rolls back in LIFO order on exception."""
        recorded: list[PatchRecord] = []
        stack = self._tx_stack()
        stack.append((owner_plugin, recorded))
        try:
            yield recorded
        except BaseException:
            stack.pop()
            with self._lock:
                for rec in reversed(recorded):
                    self._rollback_record_locked(rec)
            raise
        else:
            stack.pop()

    def get_owner(self, target: Any, attr: str) -> str | None:
        with self._lock:
            rec = self._records.get((id(target), attr))
            if rec is None or rec.get_target() is not target:
                return None
            return rec.owner_plugin

    def get_source(self, target: Any, attr: str) -> str | None:
        """Return the provenance source for a live patched attribute, else ``None``."""
        with self._lock:
            rec = self._records.get((id(target), attr))
            if rec is None or rec.get_target() is not target:
                return None
            return rec.source

    def get_plugin_source(self, owner_plugin: str) -> str | None:
        """Return highest-priority live ``source`` across records owned by *owner_plugin*."""
        with self._lock:
            self._prune_dead_locked()
            best: str | None = None
            best_prio = 0
            for rec in self._install_order:
                if rec.owner_plugin != owner_plugin:
                    continue
                prio = patch_source_priority(rec.source)
                if best is None or prio > best_prio:
                    best = rec.source
                    best_prio = prio
            return best

    def upgrade_plugin_source(self, owner_plugin: str, new_source: str) -> int:
        """Promote ``rec.source`` on live records owned by *owner_plugin* when priority increases."""
        eff_new = _normalize_patch_source(new_source)
        new_prio = patch_source_priority(eff_new)
        upgraded = 0
        with self._lock:
            self._prune_dead_locked()
            new_order: list[PatchRecord] = []
            for rec in self._install_order:
                if rec.owner_plugin == owner_plugin and new_prio > patch_source_priority(rec.source):
                    updated = replace(rec, source=eff_new)
                    key = (rec.target_id, rec.attr)
                    if self._records.get(key) is rec:
                        self._records[key] = updated
                    new_order.append(updated)
                    upgraded += 1
                else:
                    new_order.append(rec)
            if upgraded:
                self._install_order = new_order
        return upgraded

    def snapshot_record_sources(
        self,
        owner_plugins: set[str] | None = None,
    ) -> list[tuple[tuple[int, str], int, str]]:
        """Return ``((target_id, attr), generation, source)`` for live records."""
        with self._lock:
            self._prune_dead_locked()
            return [
                ((rec.target_id, rec.attr), rec.generation, rec.source)
                for rec in self._install_order
                if owner_plugins is None or rec.owner_plugin in owner_plugins
            ]

    def restore_record_sources(
        self,
        snapshot: list[tuple[tuple[int, str], int, str]],
    ) -> int:
        """Restore ``rec.source`` (including downgrades) for matching live generations."""
        restored = 0
        with self._lock:
            by_key = {key: (gen, src) for key, gen, src in snapshot}
            new_order: list[PatchRecord] = []
            for rec in self._install_order:
                key = (rec.target_id, rec.attr)
                saved = by_key.get(key)
                if saved is not None and rec.generation == saved[0] and rec.source != saved[1]:
                    updated = replace(rec, source=saved[1])
                    if self._records.get(key) is rec:
                        self._records[key] = updated
                    new_order.append(updated)
                    restored += 1
                else:
                    new_order.append(rec)
            if restored:
                self._install_order = new_order
        return restored

    def get_original_attr(self, target: Any, attr: str) -> tuple[bool, Any]:
        """Return ``(True, orig_descriptor)`` for a live managed patch (walking MRO for types)."""
        with self._lock:
            candidates: tuple[Any, ...] = target.__mro__ if isinstance(target, type) else (target,)
            original = _MISSING
            for cand in candidates:
                raw = getattr(cand, "__dict__", {}).get(attr, _MISSING)
                if raw is _MISSING:
                    continue
                rec = self._records.get((id(cand), attr))
                if rec is None or rec.get_target() is not cand or raw is not rec.installed_descriptor:
                    break  # An unmanaged override shadows all base implementations.
                if original is not _MISSING and raw is not original:
                    break
                original = rec.orig_descriptor
                if rec.had_attr or original is _MISSING:
                    break
                # An inherited descriptor may itself be a managed base wrapper.
            return original is not _MISSING, original

    def patch_attr(
        self,
        target: Any,
        attr: str,
        replacement: Any,
        *,
        owner_plugin: str,
        allow_same_owner: bool = False,
        source: str | None = None,
    ) -> PatchRecord:
        """Install *replacement* on ``target.<attr>`` with exclusive ownership."""
        return self.patch_attr_with(
            target,
            attr,
            lambda _orig: replacement,
            owner_plugin=owner_plugin,
            allow_same_owner=allow_same_owner,
            source=source,
        )

    def patch_attr_with(
        self,
        target: Any,
        attr: str,
        factory: Callable[[Any], Any],
        *,
        owner_plugin: str,
        allow_same_owner: bool = False,
        source: str | None = None,
    ) -> PatchRecord:
        """Atomically build and install ``target.<attr>`` from its raw original descriptor."""
        eff_source = _normalize_patch_source(source)
        key = (id(target), attr)
        with self._lock:
            self._prune_dead_locked()
            sym = _format_symbol(target, attr)
            existing = self._records.get(key)
            if existing is not None and existing.get_target() is target:
                if existing.owner_plugin == owner_plugin:
                    if allow_same_owner:
                        if patch_source_priority(eff_source) > patch_source_priority(existing.source):
                            updated = replace(existing, source=eff_source)
                            self._records[key] = updated
                            self._install_order = [
                                updated if r is existing else r for r in self._install_order
                            ]
                            return updated
                        return existing
                    raise PatchOwnershipError(
                        f"{sym} is already patched by plugin {owner_plugin!r}"
                    )
                raise PatchOwnershipError(
                    f"{sym} is already owned by plugin {existing.owner_plugin!r} "
                    f"(requested by {owner_plugin!r})"
                )

            target_dict = getattr(target, "__dict__", {})
            had_attr = attr in target_dict
            if had_attr:
                orig_desc = target_dict[attr]
            else:
                orig_desc = _MISSING
                if isinstance(target, type):
                    _, orig_desc = _lookup_class_attr(target, attr)

            replacement = factory(None if orig_desc is _MISSING else orig_desc)
            setattr(target, attr, replacement)

            # Read back the exact stored raw descriptor so identity checks match verbatim.
            post_dict = getattr(target, "__dict__", {})
            installed_desc = post_dict.get(attr, replacement)

            try:
                t_ref: weakref.ReferenceType[Any] | None = weakref.ref(target)
                strong_t: Any | None = None
            except TypeError:
                t_ref = None
                strong_t = target

            self._generation += 1
            rec = PatchRecord(
                target_id=key[0],
                target_ref=t_ref,
                strong_target=strong_t,
                attr=attr,
                owner_plugin=owner_plugin,
                had_attr=had_attr,
                orig_descriptor=orig_desc,
                installed_descriptor=installed_desc,
                generation=self._generation,
                symbol_name=sym,
                source=eff_source,
            )
            self._records[key] = rec
            self._install_order.append(rec)

            stack = self._tx_stack()
            if stack and stack[-1][0] == owner_plugin:
                stack[-1][1].append(rec)
            return rec

    def _rollback_record_locked(self, rec: PatchRecord) -> bool:
        key = (rec.target_id, rec.attr)
        cur_rec = self._records.get(key)
        # Source promotion replaces the frozen record while a transaction can
        # still hold its earlier version. Only unwind the same installation.
        if cur_rec is None or cur_rec.generation != rec.generation:
            return False
        rec = self._records.pop(key)
        self._install_order = [r for r in self._install_order if r is not rec]

        target = rec.get_target()
        if target is None:
            return False
        target_dict = getattr(target, "__dict__", {})
        if target_dict.get(rec.attr, _MISSING) is not rec.installed_descriptor:
            return False
        if rec.had_attr:
            setattr(target, rec.attr, rec.orig_descriptor)
        else:
            try:
                delattr(target, rec.attr)
            except AttributeError:
                return False
        return True

    def unpatch_attr(
        self,
        target: Any,
        attr: str,
        *,
        owner_plugin: str | None = None,
    ) -> bool:
        """Restore ``target.<attr>`` iff still owned and unmodified since install."""
        key = (id(target), attr)
        with self._lock:
            rec = self._records.get(key)
            if rec is None or rec.get_target() is not target:
                return False
            if owner_plugin is not None and rec.owner_plugin != owner_plugin:
                return False
            return self._rollback_record_locked(rec)

    def unpatch_plugin(self, owner_plugin: str) -> int:
        """Restore all patches owned by *owner_plugin* in reverse installation order."""
        with self._lock:
            recs = [rec for rec in reversed(self._install_order) if rec.owner_plugin == owner_plugin]
            restored = 0
            for rec in recs:
                if self._rollback_record_locked(rec):
                    restored += 1
            return restored

    def unpatch_all(self) -> int:
        """Restore all managed patches across all plugins in reverse installation order."""
        with self._lock:
            recs = list(reversed(self._install_order))
            restored = 0
            for rec in recs:
                if self._rollback_record_locked(rec):
                    restored += 1
            return restored

    def snapshot(self) -> list[dict[str, Any]]:
        """Return a diagnostic snapshot of active managed class/module patches."""
        with self._lock:
            self._prune_dead_locked()
            return [
                {
                    "symbol": rec.symbol_name,
                    "attr": rec.attr,
                    "owner_plugin": rec.owner_plugin,
                    "generation": rec.generation,
                    "source": rec.source,
                }
                for rec in self._install_order
            ]


PATCH_MANAGER = PatchManager()


def get_patch_manager() -> PatchManager:
    """Return the process-wide :class:`PatchManager` singleton."""
    return PATCH_MANAGER


__all__ = [
    "PATCH_MANAGER",
    "PATCH_SOURCE_AUTO_PTH",
    "PATCH_SOURCE_EXPLICIT",
    "PATCH_SOURCE_LAUNCHER",
    "PatchManager",
    "PatchOwnershipError",
    "PatchRecord",
    "clear_instance_autopatch_opted_out",
    "current_patch_source",
    "get_instance_patch_owner",
    "get_instance_patch_source",
    "get_patch_manager",
    "higher_patch_source",
    "in_patch_source_scope",
    "instance_patch_count",
    "is_instance_autopatch_opted_out",
    "is_instance_method_patched",
    "mark_instance_autopatch_opted_out",
    "patch_instance_method",
    "patch_source_priority",
    "patch_source_scope",
    "unpatch_all_instance_methods",
    "unpatch_instance_method",
    "unpatch_instance_methods_by_source",
]
