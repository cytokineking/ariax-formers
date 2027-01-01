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
from dataclasses import dataclass
import inspect
import threading
import types
from typing import Any
import weakref

_MISSING = object()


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
    for base in cls.__mro__:
        if attr in base.__dict__:
            return True, base.__dict__[attr]
    return False, _MISSING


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
    ) -> None:
        self._owner_ref = owner_ref
        self._owner_id = owner_id
        self._attr = attr
        self._orig_attr = orig_attr
        self._orig_kind = orig_kind
        self._wrapper_fn = wrapper_fn
        self._afm_owner_plugin = owner_plugin
        self._afm_instance_patched = True
        self.__name__ = getattr(orig_attr, "__name__", attr)
        self.__qualname__ = getattr(orig_attr, "__qualname__", attr)
        self.__doc__ = getattr(orig_attr, "__doc__", None)
        self.__module__ = getattr(orig_attr, "__module__", None)

    @property
    def owner_plugin(self) -> str:
        return self._afm_owner_plugin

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
        if self._orig_kind in ("class_function", "bound_self_method"):
            if new_owner is not None:
                return types.MethodType(self._orig_attr, new_owner)
            return self._orig_attr
        if self._orig_kind == "class_descriptor":
            if new_owner is not None:
                return self._orig_attr.__get__(new_owner, type(new_owner))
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


_INST_LOCK = threading.RLock()
_INST_RECORDS: dict[tuple[int, str], _InstancePatchRecord] = {}


def _make_instance_cleanup(key: tuple[int, str], owner_ref: weakref.ReferenceType[Any]) -> Callable[[weakref.ReferenceType[Any]], None]:
    def _cleanup(dead_ref: weakref.ReferenceType[Any]) -> None:
        del dead_ref
        with _INST_LOCK:
            rec = _INST_RECORDS.get(key)
            if rec is not None and rec.owner_ref is owner_ref:
                _INST_RECORDS.pop(key, None)

    return _cleanup


def patch_instance_method(
    mod: Any,
    attr: str,
    wrapper_factory: Callable[[Any], Callable[..., Any]],
    *,
    owner_plugin: str,
    strict: bool = True,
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

    with _INST_LOCK:
        existing = _INST_RECORDS.get(key)
        if existing is not None and existing.owner_ref() is mod:
            if existing.owner_plugin == owner_plugin:
                return False
            msg = (
                f"Instance method {type(mod).__name__}.{attr} is already owned by "
                f"plugin {existing.owner_plugin!r} (requested by {owner_plugin!r})"
            )
            if strict:
                raise PatchOwnershipError(msg)
            return False

        was_in_dict = attr in mod_dict
        if was_in_dict:
            raw_orig = mod_dict[attr]
            if isinstance(raw_orig, _BoundInstancePatch):
                if raw_orig.owner_plugin == owner_plugin:
                    return False
                msg = (
                    f"Instance method {type(mod).__name__}.{attr} is already wrapped by "
                    f"plugin {raw_orig.owner_plugin!r} (requested by {owner_plugin!r})"
                )
                if strict:
                    raise PatchOwnershipError(msg)
                return False
            if isinstance(raw_orig, types.MethodType) and raw_orig.__self__ is mod:
                orig_attr = raw_orig.__func__
                orig_kind = "bound_self_method"
            else:
                orig_attr = raw_orig
                orig_kind = "instance_attr"
        else:
            found, cls_raw = _lookup_class_attr(type(mod), attr)
            if not found:
                raise AttributeError(f"{type(mod).__name__!r} object has no attribute {attr!r}")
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

        def _cleanup(dead_ref: weakref.ReferenceType[Any]) -> None:
            with _INST_LOCK:
                rec = _INST_RECORDS.get(key)
                if rec is not None and (
                    rec.owner_ref is dead_ref or (ref_holder and rec.owner_ref is ref_holder[0])
                ):
                    _INST_RECORDS.pop(key, None)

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
        )
        return True


def is_instance_method_patched(mod: Any, attr: str, *, owner_plugin: str | None = None) -> bool:
    """Return True if ``mod.<attr>`` currently holds an active instance patch."""
    try:
        mod_dict = _safe_instance_dict(mod)
    except TypeError:
        return False
    cur = mod_dict.get(attr)
    if not isinstance(cur, _BoundInstancePatch):
        return False
    if owner_plugin is not None and cur.owner_plugin != owner_plugin:
        return False
    return cur._owner_ref() is mod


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

    @contextlib.contextmanager
    def install_guard(self, plugin: str) -> Iterator[bool]:
        """Context manager yielding ``True`` iff this caller acquired install ownership."""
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

    def patch_attr(
        self,
        target: Any,
        attr: str,
        replacement: Any,
        *,
        owner_plugin: str,
        allow_same_owner: bool = False,
    ) -> PatchRecord:
        """Install *replacement* on ``target.<attr>`` with exclusive ownership."""
        return self.patch_attr_with(
            target,
            attr,
            lambda _orig: replacement,
            owner_plugin=owner_plugin,
            allow_same_owner=allow_same_owner,
        )

    def patch_attr_with(
        self,
        target: Any,
        attr: str,
        factory: Callable[[Any], Any],
        *,
        owner_plugin: str,
        allow_same_owner: bool = False,
    ) -> PatchRecord:
        """Atomically build and install ``target.<attr>`` from its raw original descriptor."""
        key = (id(target), attr)
        with self._lock:
            self._prune_dead_locked()
            sym = _format_symbol(target, attr)
            existing = self._records.get(key)
            if existing is not None and existing.get_target() is target:
                if existing.owner_plugin == owner_plugin:
                    if allow_same_owner:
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
        if cur_rec is rec:
            self._records.pop(key, None)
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
                }
                for rec in self._install_order
            ]


PATCH_MANAGER = PatchManager()


def get_patch_manager() -> PatchManager:
    """Return the process-wide :class:`PatchManager` singleton."""
    return PATCH_MANAGER


__all__ = [
    "PATCH_MANAGER",
    "PatchManager",
    "PatchOwnershipError",
    "PatchRecord",
    "get_patch_manager",
    "instance_patch_count",
    "is_instance_method_patched",
    "patch_instance_method",
    "unpatch_all_instance_methods",
    "unpatch_instance_method",
]
