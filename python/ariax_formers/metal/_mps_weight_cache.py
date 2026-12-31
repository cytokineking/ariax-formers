# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Weakref-keyed, version-validated MPS weight slab cache.

Caches pre-cast ``(w_dtype, ln_fp32)`` parameter tensors across recycles and
repeated calls for ``pairformer`` / ``pair_only`` / ``esmfold2`` stacks with
automatic invalidation on:
  - in-place parameter mutation (``param._version`` change)
  - parameter replacement (weakref identity mismatch)
  - source or target ``dtype`` / ``device`` change
  - owner module garbage collection (``weakref.WeakKeyDictionary``)

Strict lazy-import invariant: importing this module NEVER imports ``torch``,
``jax``, or ``numpy``, and NEVER initializes a Metal or MPS device.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any
import weakref


@dataclass
class _WeightCacheEntry:
    src_ref: weakref.ReferenceType[Any]
    src_version: int | None
    src_data_ptr: int | None
    src_shape: tuple[int, ...] | None
    src_stride: tuple[int, ...] | None
    src_dtype: str
    src_device: str
    cast_tensor: Any


@dataclass
class _DefaultTensorEntry:
    width: int
    tensor: Any


def _try_weakref(obj: Any) -> weakref.ReferenceType[Any] | None:
    if obj is None:
        return None
    try:
        return weakref.ref(obj)
    except TypeError:
        return None


def _norm_key_part(val: Any) -> str:
    return str(val)


class MpsWeightCache:
    """Thread-safe, weakref-keyed parameter cast cache for Metal/MPS blocks."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._store: weakref.WeakKeyDictionary[Any, dict[tuple[str, str, str], _WeightCacheEntry]] = (
            weakref.WeakKeyDictionary()
        )
        self._defaults: weakref.WeakKeyDictionary[
            Any, dict[tuple[str, str, str], _DefaultTensorEntry]
        ] = weakref.WeakKeyDictionary()
        self._hits = 0
        self._misses = 0
        self._invalidations = 0

    def _get_owner_bucket(
        self, owner: Any, *, create: bool
    ) -> dict[tuple[str, str, str], _WeightCacheEntry] | None:
        bucket = self._store.get(owner)
        if bucket is None and create:
            bucket = {}
            self._store[owner] = bucket
        return bucket

    def _get_default_bucket(
        self, owner: Any, *, create: bool
    ) -> dict[tuple[str, str, str], _DefaultTensorEntry] | None:
        bucket = self._defaults.get(owner)
        if bucket is None and create:
            bucket = {}
            self._defaults[owner] = bucket
        return bucket

    @staticmethod
    def _cast_tensor(tensor: Any, device: Any, dtype: Any) -> Any:
        cur_dev = getattr(tensor, "device", None)
        cur_dt = getattr(tensor, "dtype", None)
        if cur_dev == device and cur_dt == dtype:
            if hasattr(tensor, "is_contiguous") and not tensor.is_contiguous():
                return tensor.contiguous()
            return tensor
        out = tensor.to(device=device, dtype=dtype)
        if hasattr(out, "is_contiguous") and not out.is_contiguous():
            out = out.contiguous()
        return out

    def get_or_cast(
        self,
        owner: Any,
        name: str,
        tensor: Any,
        device: Any,
        dtype: Any,
    ) -> Any:
        """Return a cached contiguous cast of ``tensor`` on ``(device, dtype)``."""
        owner_ref = _try_weakref(owner)
        src_ref = _try_weakref(tensor)
        if owner_ref is None or src_ref is None:
            with self._lock:
                self._misses += 1
            return self._cast_tensor(tensor, device, dtype)

        key = (str(name), _norm_key_part(device), _norm_key_part(dtype))
        try:
            cur_ver: int | None = int(getattr(tensor, "_version", -1))
        except RuntimeError:
            # Tensors created inside torch.inference_mode() do not track a version counter.
            with self._lock:
                self._misses += 1
            return self._cast_tensor(tensor, device, dtype)

        data_ptr_fn = getattr(tensor, "data_ptr", None)
        cur_data_ptr: int | None = int(data_ptr_fn()) if callable(data_ptr_fn) else None
        raw_shape = getattr(tensor, "shape", None)
        cur_shape: tuple[int, ...] | None = tuple(int(d) for d in raw_shape) if raw_shape is not None else None
        stride_fn = getattr(tensor, "stride", None)
        cur_stride: tuple[int, ...] | None = tuple(int(s) for s in stride_fn()) if callable(stride_fn) else None
        cur_dt = _norm_key_part(getattr(tensor, "dtype", ""))
        cur_dev = _norm_key_part(getattr(tensor, "device", ""))

        with self._lock:
            bucket = self._get_owner_bucket(owner, create=True)
            assert bucket is not None
            entry = bucket.get(key)
            if entry is not None:
                alive = entry.src_ref()
                if (
                    alive is tensor
                    and entry.src_data_ptr == cur_data_ptr
                    and entry.src_shape == cur_shape
                    and entry.src_stride == cur_stride
                    and entry.src_version == cur_ver
                    and entry.src_dtype == cur_dt
                    and entry.src_device == cur_dev
                ):
                    self._hits += 1
                    return entry.cast_tensor
                self._invalidations += 1

            self._misses += 1
            cast_t = self._cast_tensor(tensor, device, dtype)
            bucket[key] = _WeightCacheEntry(
                src_ref=src_ref,
                src_version=cur_ver,
                src_data_ptr=cur_data_ptr,
                src_shape=cur_shape,
                src_stride=cur_stride,
                src_dtype=cur_dt,
                src_device=cur_dev,
                cast_tensor=cast_t,
            )
            return cast_t

    def get_or_cast_opt(
        self,
        owner: Any,
        name: str,
        tensor: Any | None,
        device: Any,
        dtype: Any,
    ) -> Any | None:
        """Like :meth:`get_or_cast`, returning ``None`` cleanly when ``tensor is None``."""
        if tensor is None:
            return None
        return self.get_or_cast(owner, name, tensor, device, dtype)

    def _get_default_vector(
        self,
        owner: Any,
        key_name: str,
        width: int,
        device: Any,
        dtype: Any,
        *,
        fill_one: bool,
    ) -> Any:
        import torch

        def _make() -> Any:
            fn = torch.ones if fill_one else torch.zeros
            return fn((int(width),), device=device, dtype=dtype)

        owner_ref = _try_weakref(owner)
        if owner_ref is None:
            with self._lock:
                self._misses += 1
            return _make()

        key = (key_name, _norm_key_part(device), _norm_key_part(dtype))
        with self._lock:
            bucket = self._get_default_bucket(owner, create=True)
            assert bucket is not None
            entry = bucket.get(key)
            if entry is not None and entry.width == int(width):
                self._hits += 1
                return entry.tensor
            if entry is not None:
                self._invalidations += 1
            self._misses += 1
            t = _make()
            bucket[key] = _DefaultTensorEntry(width=int(width), tensor=t)
            return t

    def get_zero_bias(
        self,
        owner: Any,
        name: str,
        width: int,
        device: Any,
        dtype: Any,
    ) -> Any:
        """Return a cached zero-filled 1D bias vector of shape ``(width,)``."""
        return self._get_default_vector(
            owner,
            f"{name}.__default_zeros__",
            width,
            device,
            dtype,
            fill_one=False,
        )

    def get_ln_params(
        self,
        owner: Any,
        weights: dict[str, Any],
        prefix: str,
        width: int,
        device: Any,
        has_offset: bool,
    ) -> tuple[Any, Any]:
        """Return cached FP32 ``(gamma, beta)`` LayerNorm parameters for ``prefix``."""
        import torch

        fp32 = torch.float32
        w_key = f"{prefix}.w"
        b_key = f"{prefix}.b"
        w = weights.get(w_key)
        b = weights.get(b_key) if has_offset else None
        if isinstance(w, torch.Tensor):
            gamma = self.get_or_cast(owner, w_key, w, device, fp32)
        else:
            gamma = self._get_default_vector(
                owner, f"{w_key}.__default_ones__", width, device, fp32, fill_one=True
            )
        if isinstance(b, torch.Tensor):
            beta = self.get_or_cast(owner, b_key, b, device, fp32)
        else:
            beta = self._get_default_vector(
                owner, f"{b_key}.__default_zeros__", width, device, fp32, fill_one=False
            )
        return gamma, beta

    def get_block_params(
        self,
        owner: Any,
        weights: dict[str, Any],
        prefix: str,
        device: Any,
        dtype: Any,
        *,
        ln_prefixes: tuple[str, ...] = (),
        f32_bias_keys: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Cache and return pre-cast ``(w_dtype, ln_fp32)`` entries for a block prefix."""
        import torch

        pfx = f"{prefix}."
        ln_set = {f"{prefix}.{lp}.w" for lp in ln_prefixes} | {
            f"{prefix}.{lp}.b" for lp in ln_prefixes
        }
        f32_set = {f"{prefix}.{bk}" for bk in f32_bias_keys}
        out: dict[str, Any] = {}
        for k, v in weights.items():
            if not k.startswith(pfx) or not isinstance(v, torch.Tensor):
                continue
            target_dt = torch.float32 if (k in ln_set or k in f32_set) else dtype
            out[k] = self.get_or_cast(owner, k, v, device, target_dt)
        return out

    def invalidate(self, owner: Any) -> None:
        """Drop all cached tensors associated with ``owner``."""
        with self._lock:
            removed = 0
            try:
                if owner in self._store:
                    removed += len(self._store.pop(owner))
                if owner in self._defaults:
                    removed += len(self._defaults.pop(owner))
            except TypeError:
                return
            self._invalidations += removed

    def clear(self) -> None:
        """Drop all cached entries across all owners."""
        with self._lock:
            self._store.clear()
            self._defaults.clear()

    def reset_stats(self) -> None:
        """Reset hit/miss/invalidation telemetry counters without clearing entries."""
        with self._lock:
            self._hits = 0
            self._misses = 0
            self._invalidations = 0

    def stats(self) -> dict[str, int | float]:
        """Return cache telemetry counters and live owner/entry counts."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total) if total > 0 else 0.0
            n_entries = sum(len(b) for b in self._store.values()) + sum(
                len(b) for b in self._defaults.values()
            )
            owner_ids = {id(k) for k in self._store.keys()} | {id(k) for k in self._defaults.keys()}
            return {
                "hits": self._hits,
                "misses": self._misses,
                "invalidations": self._invalidations,
                "hit_rate": hit_rate,
                "cached_owners": len(owner_ids),
                "cached_entries": n_entries,
            }

    def __len__(self) -> int:
        with self._lock:
            owners = set()
            for k in self._store.keys():
                owners.add(id(k))
            for k in self._defaults.keys():
                owners.add(id(k))
            return len(owners)


GLOBAL_MPS_WEIGHT_CACHE = MpsWeightCache()
