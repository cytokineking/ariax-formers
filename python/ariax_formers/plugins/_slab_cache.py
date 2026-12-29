# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Two-tier hybrid weight-slab cache for zero-patch JAX upstream plugins.

Implements the architecture specified in ``docs/ARCHITECTURE.md``:
  - **Tier 1 (Host AOT Cache):** Stores full tree structure/keys AND
    ``weakref.ref`` handles to every leaf array, validating live object identity
    (``ref() is leaf``) on every cache hit and auto-evicting as soon as any leaf
    array is garbage-collected. Eliminates CPython ``id()``-reuse aliasing bugs
    while preserving zero-repack, zero-recompile rotation across models 1..5.
  - **Tier 2 (Trace-Time Hoisted Scope):** Thread-local scope populated once at
    the entry of ``AlphaFold.__call__`` (outside ``hk.while_loop`` /
    ``hk.fori_loop``) for callers bypassing ``RunModel``, cleaned up in a
    ``finally`` block so tracers never escape their JAX trace context.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib
import threading
from typing import Any, Callable, Iterator
import weakref

_SLABS_PYTREE_REGISTERED = False
_SLABS_PYTREE_LOCK = threading.Lock()


@dataclass(frozen=True)
class PackedModelSlabs:
    """JAX PyTree container for prepacked device weight slabs of one folding model."""

    evo: Any = None
    tmpl: Any = None
    extra: Any = None
    sm: Any = None
    arch_id: int = 0
    model_family: str = "multimer"

    def __post_init__(self) -> None:
        ensure_packed_slabs_pytree_registered()


def ensure_packed_slabs_pytree_registered() -> bool:
    """Register ``PackedModelSlabs`` as a JAX PyTree once JAX is importable.

    Returns ``True`` if registered with JAX, ``False`` if JAX is not installed.
    Propagates unexpected registration errors instead of silently ignoring them.
    """
    global _SLABS_PYTREE_REGISTERED
    if _SLABS_PYTREE_REGISTERED:
        return True
    try:
        import jax  # type: ignore
    except ModuleNotFoundError:
        return False

    with _SLABS_PYTREE_LOCK:
        if _SLABS_PYTREE_REGISTERED:
            return True
        jax.tree_util.register_pytree_node(
            PackedModelSlabs,
            lambda s: ((s.evo, s.tmpl, s.extra, s.sm), (s.arch_id, s.model_family)),
            lambda aux, children: PackedModelSlabs(
                evo=children[0],
                tmpl=children[1],
                extra=children[2],
                sm=children[3],
                arch_id=aux[0],
                model_family=aux[1],
            ),
        )
        _SLABS_PYTREE_REGISTERED = True
        return True


def _extract_structure_and_leaves(tree: Any) -> tuple[object, list[Any]]:
    """Return an exact structural/key fingerprint plus ordered leaf references."""
    leaves: list[Any] = []

    def _walk(node: Any) -> object:
        if isinstance(node, dict):
            items = []
            for k in sorted(node.keys(), key=lambda x: (type(x).__qualname__, str(x))):
                items.append((k, _walk(node[k])))
            return ("dict", tuple(items))
        if isinstance(node, list):
            return ("list", tuple(_walk(v) for v in node))
        if isinstance(node, tuple):
            return ("tuple", tuple(_walk(v) for v in node))
        idx = len(leaves)
        leaves.append(node)
        return ("leaf", idx)

    struct = _walk(tree)
    return struct, leaves


def _is_array_or_base_writeable(obj: Any) -> bool:
    """Return True if *obj* or any array in its ``.base`` chain is writeable."""
    cur = obj
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        flags = getattr(cur, "flags", None)
        if flags is not None and bool(getattr(flags, "writeable", False)):
            return True
        cur = getattr(cur, "base", None)
    return False


def _mutable_leaf_digest(leaf: Any) -> tuple[bool, object]:
    """Return ``(is_mutable, fingerprint)`` without eagerly importing ``numpy``."""
    if not _is_array_or_base_writeable(leaf):
        return False, None
    cls = type(leaf)
    top_mod = (getattr(cls, "__module__", "") or "").split(".", 1)[0]
    if top_mod != "numpy" and not hasattr(leaf, "tobytes"):
        return False, None
    shape = getattr(leaf, "shape", None)
    dtype = getattr(leaf, "dtype", None)
    tobytes = getattr(leaf, "tobytes", None)
    if not callable(tobytes):
        return True, (id(leaf), shape, str(dtype), None)
    try:
        raw = tobytes()
        digest = hashlib.blake2b(raw, digest_size=16).digest()
        return True, (tuple(shape) if shape is not None else None, str(dtype), digest)
    except Exception:
        return True, (id(leaf), shape, str(dtype), None)


@dataclass
class _CacheEntry:
    slabs: PackedModelSlabs
    leaf_refs: tuple[weakref.ReferenceType[Any], ...]
    mutable_fingerprints: tuple[tuple[int, object], ...] = ()
    owner_fin: weakref.finalize | None = None


class HostSlabCache:
    """Thread-safe Tier-1 host weight-slab cache immune to CPython ``id()`` reuse."""

    def __init__(self, max_entries: int = 16) -> None:
        self._lock = threading.RLock()
        self._max_entries = max(1, int(max_entries))
        self._entries: dict[tuple[object, ...], _CacheEntry] = {}

    def _evict_key(self, key: tuple[object, ...]) -> None:
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is not None and entry.owner_fin is not None:
                entry.owner_fin.detach()

    def _make_key_and_leaves(
        self,
        params: Any,
        *,
        device_id: object,
        arch_id: int,
        model_family: str,
    ) -> tuple[tuple[object, ...] | None, list[Any]]:
        struct, leaves = _extract_structure_and_leaves(params)
        if not leaves:
            return None, leaves
        leaf_ids = tuple(id(leaf) for leaf in leaves)
        key = (struct, leaf_ids, device_id, int(arch_id), str(model_family))
        return key, leaves

    def get_or_build(
        self,
        params: Any,
        *,
        device_id: object,
        arch_id: int,
        model_family: str,
        builder: Callable[[], PackedModelSlabs],
        weakref_owner: Any = None,
    ) -> PackedModelSlabs:
        key, leaves = self._make_key_and_leaves(
            params,
            device_id=device_id,
            arch_id=arch_id,
            model_family=model_family,
        )
        if key is None:
            return builder()

        mut_fps: list[tuple[int, object]] = []
        # Verify every leaf supports weakref and fingerprint any writable NumPy buffers.
        try:
            for idx, leaf in enumerate(leaves):
                is_mut, fp = _mutable_leaf_digest(leaf)
                if is_mut:
                    if isinstance(fp, tuple) and fp and fp[-1] is None:
                        return builder()
                    mut_fps.append((idx, fp))
                weakref.ref(leaf)
        except TypeError:
            # Non-weakrefable leaves (e.g. bare Python ints/floats / plain np.ndarray): bypass cache safely.
            return builder()
        mut_fps_t = tuple(mut_fps)

        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                if (
                    len(entry.leaf_refs) == len(leaves)
                    and entry.mutable_fingerprints == mut_fps_t
                    and all(ref() is leaf for ref, leaf in zip(entry.leaf_refs, leaves))
                ):
                    return entry.slabs
                # Stale entry whose address was reused or mutable buffer contents changed: evict immediately.
                self._evict_key(key)

        built = builder()

        with self._lock:
            existing = self._entries.get(key)
            if (
                existing is not None
                and len(existing.leaf_refs) == len(leaves)
                and existing.mutable_fingerprints == mut_fps_t
                and all(ref() is leaf for ref, leaf in zip(existing.leaf_refs, leaves))
            ):
                return existing.slabs

            if len(self._entries) >= self._max_entries:
                oldest_key = next(iter(self._entries))
                self._evict_key(oldest_key)

            def _on_leaf_dead(_ref: object, k: tuple[object, ...] = key) -> None:
                self._evict_key(k)

            leaf_refs = tuple(weakref.ref(leaf, _on_leaf_dead) for leaf in leaves)
            owner_fin: weakref.finalize | None = None
            if weakref_owner is not None:
                try:
                    owner_fin = weakref.finalize(weakref_owner, self._evict_key, key)
                except TypeError:
                    owner_fin = None

            self._entries[key] = _CacheEntry(
                slabs=built,
                leaf_refs=leaf_refs,
                mutable_fingerprints=mut_fps_t,
                owner_fin=owner_fin,
            )
            return built

    def clear(self) -> None:
        with self._lock:
            for entry in self._entries.values():
                if entry.owner_fin is not None:
                    entry.owner_fin.detach()
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


_TRACE_LOCAL = threading.local()


def _trace_stack() -> list[tuple[object, PackedModelSlabs]]:
    stack = getattr(_TRACE_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _TRACE_LOCAL.stack = stack
    return stack


@contextlib.contextmanager
def trace_slab_scope(scope_key: object, slabs: PackedModelSlabs) -> Iterator[PackedModelSlabs]:
    """Tier-2 thread-local scope holding tracer slabs across one ``AlphaFold.__call__``."""
    stack = _trace_stack()
    stack.append((scope_key, slabs))
    try:
        yield slabs
    finally:
        stack.pop()


def current_trace_slabs(scope_key: object | None = None) -> PackedModelSlabs | None:
    """Return active Tier-2 tracer slabs for the current thread (optionally matching *scope_key*)."""
    stack = _trace_stack()
    for k, slabs in reversed(stack):
        if scope_key is None or k == scope_key:
            return slabs
    return None


GLOBAL_HOST_SLAB_CACHE = HostSlabCache()
