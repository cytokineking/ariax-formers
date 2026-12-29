# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Weak-keyed immutable packed weight-slab cache for PyTorch modules.

Keyed by ``(id(module), tuple((p.data_ptr(), p._version if not is_inf else 0,
module_epoch, tuple(p.shape), tuple(p.stride()), str(p.dtype)) for p in params),
device, arch_id, precision_policy, model_kind, op_flags)`` inside a
``weakref.WeakKeyDictionary`` so:
  - Garbage-collecting a module immediately evicts its packed slabs and prevents
    any ``id(module)`` address-reuse aliasing.
  - In-place parameter mutation (e.g. ``p.add_(1.0)``) bumps ``_version`` and
    triggers a clean repack.
  - All slab allocations and weight packing execute inside
    ``with torch.inference_mode(False), torch.no_grad():`` on detached views so
    cached slabs are NEVER ``InferenceTensor``s (safe across both
    ``torch.inference_mode()`` and ``torch.enable_grad()`` autograd runs).
  - Normal ``nn.Module`` parameters created outside ``torch.inference_mode()``
    keep ``is_inference() == False`` and live ``_version`` counters even when
    used inside ``with torch.inference_mode():``, so they cache safely with
    default ``allow_inference_cache=False``.
  - Truly versionless tensors created inside ``torch.inference_mode()``
    (``is_inference() == True``) bypass automatic caching by default so
    in-place mutations can never return stale slabs unless the caller
    explicitly passes ``allow_inference_cache=True``.
  - ``is_current_stream_capturing()`` is checked alongside ``capture_guard()``
    before any cache-miss build.
  - A ``load_state_dict`` post-hook is registered once per module to increment
    ``module._afm_weight_epoch`` and invalidate cached slabs immediately
    whenever weights are reloaded.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any, Callable, Sequence
import weakref

import torch
import torch.nn as nn


def _safe_version(tensor: torch.Tensor) -> tuple[bool, int | None]:
    """Return ``(is_inference, version_or_none)`` safely for inference tensors."""
    is_inf = False
    is_inf_fn = getattr(tensor, "is_inference", None)
    if callable(is_inf_fn):
        try:
            is_inf = bool(is_inf_fn())
        except RuntimeError:
            is_inf = True
    if is_inf:
        return (True, None)
    try:
        return (False, int(tensor._version))
    except RuntimeError:
        return (True, None)


def _module_weight_epoch(module: nn.Module) -> int:
    try:
        return int(getattr(module, "_afm_weight_epoch", 0))
    except (TypeError, ValueError):
        return 0


def _bump_module_weight_epoch(module: nn.Module) -> int:
    next_epoch = _module_weight_epoch(module) + 1
    try:
        setattr(module, "_afm_weight_epoch", next_epoch)
    except (AttributeError, TypeError):
        pass
    return next_epoch


def _ensure_non_inference_slab(slab: torch.Tensor) -> torch.Tensor:
    """Guarantee a cached slab is never an ``InferenceTensor``."""
    is_inf = False
    is_inf_fn = getattr(slab, "is_inference", None)
    if callable(is_inf_fn):
        try:
            is_inf = bool(is_inf_fn())
        except RuntimeError:
            is_inf = True
    if not is_inf:
        return slab
    with torch.inference_mode(False), torch.no_grad():
        return slab.detach().clone()


def _param_signature(
    params: Sequence[torch.Tensor],
    *,
    weight_epoch: int = 0,
) -> tuple[tuple[Any, ...], bool]:
    sig: list[tuple[Any, ...]] = []
    has_inf = False
    for p in params:
        is_inf, ver = _safe_version(p)
        if is_inf:
            has_inf = True
        ver_int = 0 if (is_inf or ver is None) else int(ver)
        sig.append(
            (
                int(p.data_ptr()),
                ver_int,
                int(weight_epoch),
                is_inf,
                tuple(int(d) for d in p.shape),
                tuple(int(s) for s in p.stride()),
                str(p.dtype),
            )
        )
    return tuple(sig), has_inf


@dataclass(frozen=True)
class PackedSlabEntry:
    """Immutable packed slab artifact bound to one exact module weight snapshot."""

    slab: torch.Tensor
    model_kind: int
    op_flags: int
    arch_id: int
    precision_policy: str
    device: str
    has_inference_tensors: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class _CaptureGuardState:
    def __init__(self) -> None:
        self._local = threading.local()

    def is_capturing(self) -> bool:
        return bool(getattr(self._local, "depth", 0) > 0)

    def push(self) -> None:
        self._local.depth = int(getattr(self._local, "depth", 0)) + 1

    def pop(self) -> None:
        depth = int(getattr(self._local, "depth", 0))
        self._local.depth = max(0, depth - 1)


_CAPTURE_GUARD = _CaptureGuardState()


def _is_cuda_stream_capturing() -> bool:
    """Return True when the active CUDA stream is currently capturing a graph."""
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


def is_in_graph_capture() -> bool:
    """Return True inside ``graphs.capture_guard()`` or active CUDA stream capture."""
    return _CAPTURE_GUARD.is_capturing() or _is_cuda_stream_capturing()


def push_capture_guard() -> None:
    _CAPTURE_GUARD.push()


def pop_capture_guard() -> None:
    _CAPTURE_GUARD.pop()


class TorchWeightSlabCache:
    """Thread-safe weak-keyed cache mapping ``nn.Module`` snapshots to immutable slabs."""

    def __init__(self, *, max_entries_per_module: int = 4) -> None:
        self._lock = threading.RLock()
        self._store: weakref.WeakKeyDictionary[nn.Module, dict[tuple[Any, ...], PackedSlabEntry]] = (
            weakref.WeakKeyDictionary()
        )
        self._hooked: weakref.WeakSet[nn.Module] = weakref.WeakSet()
        self._hook_handles: weakref.WeakKeyDictionary[nn.Module, Any] = weakref.WeakKeyDictionary()
        self._max_per_module = max(1, int(max_entries_per_module))
        self.hits = 0
        self.misses = 0
        self.packs = 0
        self.frozen_local_hits = 0
        self.invalidations = 0
        self.invalidation_reasons: dict[str, int] = {}
        self.evictions = 0
        self._generation = 0
        self._alive_refs: set[int] = set()

    def _register_hooks_locked(self, module: nn.Module) -> None:
        if module in self._hooked:
            return
        self._hooked.add(module)
        cache_ref = weakref.ref(self)
        mod_ref = weakref.ref(module)
        mod_id = id(module)
        self._alive_refs.add(mod_id)

        def _on_finalize(_mid: int = mod_id) -> None:
            c = cache_ref()
            if c is None:
                return
            with c._lock:
                c._alive_refs.discard(_mid)
                c.evictions += 1

        weakref.finalize(module, _on_finalize)

        register_post = getattr(module, "register_load_state_dict_post_hook", None)
        if callable(register_post):
            def _on_load_state_dict(_mod: nn.Module, _incompatible: Any) -> None:
                c = cache_ref()
                m = mod_ref()
                if m is not None:
                    _bump_module_weight_epoch(m)
                if c is not None and m is not None:
                    c.invalidate(m, reason="load_state_dict")

            handle = register_post(_on_load_state_dict)
            if handle is not None:
                self._hook_handles[module] = handle

    def make_key(
        self,
        module: nn.Module,
        params: Sequence[torch.Tensor],
        *,
        device: torch.device | str,
        arch_id: int,
        precision_policy: str,
        model_kind: int,
        op_flags: int = 0,
    ) -> tuple[tuple[Any, ...], bool]:
        epoch = _module_weight_epoch(module)
        param_sig, has_inf = _param_signature(params, weight_epoch=epoch)
        key = (
            id(module),
            param_sig,
            epoch,
            str(torch.device(device)),
            int(arch_id),
            str(precision_policy),
            int(model_kind),
            int(op_flags),
        )
        return key, has_inf

    def get(
        self,
        module: nn.Module,
        params: Sequence[torch.Tensor],
        *,
        device: torch.device | str,
        arch_id: int,
        precision_policy: str,
        model_kind: int,
        op_flags: int = 0,
    ) -> PackedSlabEntry | None:
        key, has_inf = self.make_key(
            module,
            params,
            device=device,
            arch_id=arch_id,
            precision_policy=precision_policy,
            model_kind=model_kind,
            op_flags=op_flags,
        )
        if has_inf:
            with self._lock:
                bucket = self._store.get(module)
                if bucket is None:
                    return None
                entry = bucket.get(key)
                if entry is not None and entry.metadata.get("allow_inference_cache", False):
                    return entry
                return None
        with self._lock:
            bucket = self._store.get(module)
            if bucket is None:
                return None
            return bucket.get(key)

    def get_or_build(
        self,
        module: nn.Module,
        params: Sequence[torch.Tensor],
        *,
        device: torch.device | str,
        arch_id: int,
        precision_policy: str,
        model_kind: int,
        op_flags: int,
        builder: Callable[[], torch.Tensor | PackedSlabEntry],
        allow_inference_cache: bool = False,
    ) -> PackedSlabEntry:
        """Look up immutable slab for *module* or build & cache outside graph capture."""
        dev_str = str(torch.device(device))
        key, has_inf = self.make_key(
            module,
            params,
            device=dev_str,
            arch_id=arch_id,
            precision_policy=precision_policy,
            model_kind=model_kind,
            op_flags=op_flags,
        )
        allow_inf = bool(allow_inference_cache)
        bypass_cache = has_inf and not allow_inf
        if not bypass_cache:
            with self._lock:
                pub_gen = self._generation
                bucket = self._store.get(module)
                if bucket is not None and key in bucket:
                    self.hits += 1
                    return bucket[key]
        else:
            with self._lock:
                pub_gen = self._generation

        if is_in_graph_capture():
            raise RuntimeError(
                "Lazy weight-slab packing is forbidden during CUDA Graph capture. "
                "Pre-pack weights via warmup/prepack before entering capture."
            )

        # Execute all slab allocations and weight packing outside inference_mode
        # and autograd so cached slabs are NEVER InferenceTensors.
        with torch.inference_mode(False), torch.no_grad():
            built = builder()
            if isinstance(built, PackedSlabEntry):
                safe_slab = _ensure_non_inference_slab(built.slab)
                entry = built
                meta = dict(entry.metadata)
                if has_inf and allow_inf:
                    meta["allow_inference_cache"] = True
                if (
                    safe_slab is not entry.slab
                    or (has_inf and not entry.has_inference_tensors)
                    or meta != entry.metadata
                ):
                    entry = PackedSlabEntry(
                        slab=safe_slab,
                        model_kind=entry.model_kind,
                        op_flags=entry.op_flags,
                        arch_id=entry.arch_id,
                        precision_policy=entry.precision_policy,
                        device=entry.device,
                        has_inference_tensors=(has_inf or entry.has_inference_tensors),
                        metadata=meta,
                    )
            else:
                safe_slab = _ensure_non_inference_slab(built)
                meta = {"allow_inference_cache": True} if (has_inf and allow_inf) else {}
                entry = PackedSlabEntry(
                    slab=safe_slab,
                    model_kind=int(model_kind),
                    op_flags=int(op_flags),
                    arch_id=int(arch_id),
                    precision_policy=str(precision_policy),
                    device=dev_str,
                    has_inference_tensors=has_inf,
                    metadata=meta,
                )

        with self._lock:
            self.misses += 1
            self.packs += 1
            if not bypass_cache and self._generation == pub_gen:
                self._register_hooks_locked(module)
                bucket = self._store.get(module)
                if bucket is None:
                    bucket = {}
                    self._store[module] = bucket
                if key not in bucket and len(bucket) >= self._max_per_module:
                    oldest_key = next(iter(bucket))
                    del bucket[oldest_key]
                bucket[key] = entry
        return entry

    def ensure_epoch_hook(self, module: nn.Module) -> None:
        """Ensure ``load_state_dict`` post-hook is registered on *module*."""
        with self._lock:
            self._register_hooks_locked(module)

    def record_frozen_local_hit(self) -> None:
        """Record a module-local frozen slab cache hit."""
        with self._lock:
            self.frozen_local_hits += 1

    def _record_invalidation_reason_locked(self, reason: str, count: int) -> None:
        if count <= 0:
            return
        r = str(reason or "manual")
        self.invalidation_reasons[r] = self.invalidation_reasons.get(r, 0) + count

    def invalidate(self, module: nn.Module, *, reason: str = "manual") -> int:
        """Explicitly drop all cached packed slabs associated with *module*."""
        with self._lock:
            self._generation += 1
            bucket = self._store.pop(module, None)
            if not bucket:
                return 0
            count = len(bucket)
            self.invalidations += count
            self._record_invalidation_reason_locked(reason, count)
            return count

    def evict_module(
        self,
        module: nn.Module,
        *,
        remove_hook: bool = False,
        reason: str = "evict_module",
    ) -> int:
        """Invalidate cached slabs for *module* and optionally detach its state-dict hook."""
        with self._lock:
            self._generation += 1
            count = 0
            bucket = self._store.pop(module, None)
            if bucket:
                count = len(bucket)
                self.invalidations += count
                self._record_invalidation_reason_locked(reason, count)
            if remove_hook:
                handle = self._hook_handles.pop(module, None)
                if handle is not None:
                    try:
                        handle.remove()
                    except Exception:
                        pass
                self._hooked.discard(module)
                self._alive_refs.discard(id(module))
            return count

    def evict_subtree(self, root: nn.Module, *, remove_hooks: bool = False) -> int:
        """Evict cached slabs for *root* and all descendant submodules."""
        total = 0
        for mod in root.modules():
            total += self.evict_module(mod, remove_hook=remove_hooks)
        return total

    def clear(self) -> None:
        with self._lock:
            self._generation += 1
            dropped = sum(len(b) for b in self._store.values())
            self._store.clear()
            if dropped:
                self._record_invalidation_reason_locked("clear", dropped)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            live_entries = sum(len(b) for b in self._store.values())
            inf_entries = sum(
                1 for b in self._store.values() for e in b.values() if e.has_inference_tensors
            )
            return {
                "live_modules": len(self._store),
                "live_entries": live_entries,
                "inference_entries": inf_entries,
                "hits": self.hits,
                "misses": self.misses,
                "packs": self.packs,
                "frozen_local_hits": self.frozen_local_hits,
                "invalidations": self.invalidations,
                "invalidation_reasons": dict(self.invalidation_reasons),
                "evictions": self.evictions,
            }

    def __len__(self) -> int:
        with self._lock:
            return sum(len(b) for b in self._store.values())


def _fast_raw_tensor_versions(
    tensors: Sequence[torch.Tensor | None],
) -> tuple[tuple[Any, ...], bool]:
    """Return ``(signature_tuple, has_inference)`` with minimal hot-path overhead."""
    sig: list[Any] = []
    has_inf = False
    for t in tensors:
        if t is None:
            sig.append(None)
            continue
        try:
            ver = t._version
        except RuntimeError:
            has_inf = True
            sig.append((t.data_ptr(), -1, True, t.shape, tuple(t.stride()), t.dtype))
            continue
        sig.append((t.data_ptr(), ver, False, t.shape, tuple(t.stride()), t.dtype))
    return tuple(sig), has_inf


class TorchTensorDictCache:
    """Thread-safe weak-keyed version-checked cache for extracted tensor dicts.

    Used by BoltzGen standalone wrappers (``ConditionedTransitionBlock`` and
    ``MiniTriangularUpdate``) so steady-state forward calls avoid per-call
    detach/cast/contiguous allocations while still invalidating immediately on
    in-place parameter mutation (``p._version``), ``load_state_dict()``,
    ``.to()``, parameter replacement (``data_ptr()``), or GC eviction.
    """

    def __init__(self, *, max_entries_per_module: int = 4) -> None:
        self._lock = threading.RLock()
        self._store: weakref.WeakKeyDictionary[nn.Module, dict[tuple[Any, ...], tuple[bool, dict[str, Any]]]] = (
            weakref.WeakKeyDictionary()
        )
        self._hooked: weakref.WeakSet[nn.Module] = weakref.WeakSet()
        self._hook_handles: weakref.WeakKeyDictionary[nn.Module, Any] = weakref.WeakKeyDictionary()
        self._max_per_module = max(1, int(max_entries_per_module))
        self.hits = 0
        self.misses = 0
        self.packs = 0
        self.frozen_local_hits = 0
        self.invalidations = 0
        self.invalidation_reasons: dict[str, int] = {}
        self.evictions = 0
        self._generation = 0
        self._alive_refs: set[int] = set()

    def _register_hooks_locked(self, module: nn.Module) -> None:
        if module in self._hooked:
            return
        self._hooked.add(module)
        cache_ref = weakref.ref(self)
        mod_ref = weakref.ref(module)
        mod_id = id(module)
        self._alive_refs.add(mod_id)

        def _on_finalize(_mid: int = mod_id) -> None:
            c = cache_ref()
            if c is None:
                return
            with c._lock:
                c._alive_refs.discard(_mid)
                c.evictions += 1

        weakref.finalize(module, _on_finalize)

        register_post = getattr(module, "register_load_state_dict_post_hook", None)
        if callable(register_post):
            def _on_load_state_dict(_mod: nn.Module, _incompatible: Any) -> None:
                c = cache_ref()
                m = mod_ref()
                if m is not None:
                    _bump_module_weight_epoch(m)
                if c is not None and m is not None:
                    c.invalidate(m, reason="load_state_dict")

            handle = register_post(_on_load_state_dict)
            if handle is not None:
                self._hook_handles[module] = handle

    def get_or_build(
        self,
        module: nn.Module,
        raw_tensors: Sequence[torch.Tensor | None],
        key_extra: tuple[Any, ...],
        builder: Callable[[], dict[str, Any]],
        *,
        allow_inference_cache: bool = False,
    ) -> dict[str, Any]:
        """Return cached tensor dict for exact version snapshot, or build & cache."""
        epoch = int(module.__dict__.get("_afm_weight_epoch", 0))
        sig, has_inf = _fast_raw_tensor_versions(raw_tensors)
        key = (sig, epoch, key_extra)
        allow_inf = bool(allow_inference_cache)
        bypass_cache = has_inf and not allow_inf
        if not bypass_cache:
            with self._lock:
                bucket = self._store.get(module)
                if bucket is not None:
                    hit = bucket.get(key)
                    if hit is not None:
                        self.hits += 1
                        return hit[1]

        if is_in_graph_capture():
            raise RuntimeError(
                "Lazy tensor-dict weight extraction is forbidden during CUDA Graph capture. "
                "Pre-warm the module before entering capture."
            )

        with torch.inference_mode(False), torch.no_grad():
            built = builder()
            safe_dict: dict[str, Any] = {}
            for k, v in built.items():
                if isinstance(v, torch.Tensor):
                    safe_dict[k] = _ensure_non_inference_slab(v)
                else:
                    safe_dict[k] = v

        with self._lock:
            self.misses += 1
            if not bypass_cache:
                self._register_hooks_locked(module)
                bucket = self._store.get(module)
                if bucket is None:
                    bucket = {}
                    self._store[module] = bucket
                if key not in bucket and len(bucket) >= self._max_per_module:
                    oldest_key = next(iter(bucket))
                    del bucket[oldest_key]
                bucket[key] = (has_inf, safe_dict)
        return safe_dict

    def invalidate(self, module: nn.Module) -> int:
        with self._lock:
            bucket = self._store.pop(module, None)
            if not bucket:
                return 0
            count = len(bucket)
            self.invalidations += count
            return count

    def evict_module(self, module: nn.Module, *, remove_hook: bool = False) -> int:
        with self._lock:
            count = 0
            bucket = self._store.pop(module, None)
            if bucket:
                count = len(bucket)
                self.invalidations += count
            if remove_hook:
                handle = self._hook_handles.pop(module, None)
                if handle is not None:
                    try:
                        handle.remove()
                    except Exception:
                        pass
                self._hooked.discard(module)
                self._alive_refs.discard(id(module))
            return count

    def evict_subtree(self, root: nn.Module, *, remove_hooks: bool = False) -> int:
        total = 0
        for mod in root.modules():
            total += self.evict_module(mod, remove_hook=remove_hooks)
        return total

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            live_entries = sum(len(b) for b in self._store.values())
            inf_entries = sum(
                1 for b in self._store.values() for has_inf, _ in b.values() if has_inf
            )
            return {
                "live_modules": len(self._store),
                "live_entries": live_entries,
                "inference_entries": inf_entries,
                "hits": self.hits,
                "misses": self.misses,
                "invalidations": self.invalidations,
                "evictions": self.evictions,
            }

    def __len__(self) -> int:
        with self._lock:
            return sum(len(b) for b in self._store.values())


GLOBAL_TORCH_SLAB_CACHE = TorchWeightSlabCache()
GLOBAL_BOLTZGEN_TENSOR_CACHE = TorchTensorDictCache()
