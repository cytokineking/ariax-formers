# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Content-addressed persistent disk ``mmap`` weight-slab cache.

Design invariants:
  1. Pure Python stdlib (``mmap``, ``hashlib``, ``json``, ``os``, ``pathlib``)
     at import time: ZERO eager ``torch``, ``jax``, or ``numpy`` imports.
  2. Atomic multi-process-safe writes via temp file + ``fsync`` + ``os.replace``.
  3. Zero-copy read-only ``mmap`` opens returning a ``memoryview``, with lazy
     ``to_numpy()`` and ``to_torch(..., pin_memory=..., device=...)`` helpers.
  4. Content-addressed keys over ``(schema_version, arch_tag, abi_version,
     model_kind, config_hash, weight_fingerprint)`` plus payload SHA-256
     integrity verification and LRU eviction enforcing ``max_bytes``.
"""
from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
try:
    import fcntl  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]
import hashlib
import json
import mmap
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Iterator, Mapping, Sequence
import warnings

SLAB_CACHE_SCHEMA_VERSION = 1
_SIDECAR_SCHEMA = "ariax_formers.slab_disk_cache.v1"
W8_SLAB_CACHE_SCHEMA_VERSION = 1
W8_SLAB_CACHE_SUBDIR = "w8_v1"
_W8_SIDECAR_SCHEMA = "ariax_formers.slab_disk_cache.w8_v1"
_FORBIDDEN_SUB8_TOKENS = ("e4m0", "e4m2", "int4", "fp4", "nf4", "mxfp4", "sub8", "2bit", "4bit")
_DEFAULT_SAMPLE_BYTES = 4096
_COPY_CHUNK_BYTES = 4 * 1024 * 1024


def _env_is_disabled() -> bool:
    raw = os.environ.get("AFM_DISABLE", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def default_slab_cache_dir() -> Path:
    """Return the default opt-in persistent slab cache directory."""
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "ariax_formers" / "slabs"


def slab_cache_dir_from_env() -> Path | None:
    """Return ``AFM_SLAB_CACHE_DIR`` when set and not disabled, else ``None``."""
    if _env_is_disabled():
        return None
    raw = os.environ.get("AFM_SLAB_CACHE_DIR", "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def is_slab_cache_enabled() -> bool:
    """Return True when ``AFM_SLAB_CACHE_DIR`` is explicitly configured."""
    return slab_cache_dir_from_env() is not None


def _hash_buffer_slices(
    hasher: "hashlib._Hash",
    buf: bytes | bytearray | memoryview,
    *,
    full_sha256: bool = False,
    sample_bytes: int = _DEFAULT_SAMPLE_BYTES,
) -> int:
    """Update *hasher* with length + full contents or head/mid/tail slices."""
    mv = memoryview(buf)
    if mv.ndim != 1 or mv.format != "B":
        mv = mv.cast("B")
    total = len(mv)
    hasher.update(total.to_bytes(8, "little", signed=False))
    if total == 0:
        return 0
    slice_len = max(1, int(sample_bytes))
    if full_sha256 or total <= 3 * slice_len:
        hasher.update(mv)
    else:
        mid_start = max(0, (total - slice_len) // 2)
        hasher.update(mv[:slice_len])
        hasher.update(b"\x01")
        hasher.update(mv[mid_start : mid_start + slice_len])
        hasher.update(b"\x02")
        hasher.update(mv[total - slice_len :])
    return total


def compute_config_hash(config: Mapping[str, Any] | str | bytes) -> str:
    """Compute a deterministic SHA-256 hex digest for a slab configuration."""
    if isinstance(config, bytes):
        raw = config
    elif isinstance(config, str):
        raw = config.encode("utf-8")
    else:
        raw = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_weight_fingerprint(
    tensors: Sequence[tuple[str, Sequence[int], str, bytes | bytearray | memoryview]],
    *,
    full_sha256: bool = False,
    sample_bytes: int = _DEFAULT_SAMPLE_BYTES,
) -> str:
    """Fingerprint tensor metadata + head/mid/tail byte slices (or full SHA-256).

    Accepts pure-Python buffer descriptors ``(name, shape, dtype_str, buf)`` so
    computing keys never imports ``torch``, ``jax``, or ``numpy``.
    """
    mode = "full" if full_sha256 else f"hmt:{max(1, int(sample_bytes))}"
    h = hashlib.sha256()
    h.update(f"afm_weight_fp:v1|{mode}|count:{len(tensors)}\x00".encode("utf-8"))
    for name, shape, dtype_str, buf in tensors:
        shape_str = ",".join(str(int(d)) for d in shape)
        h.update(str(name).encode("utf-8"))
        h.update(b"|")
        h.update(shape_str.encode("ascii"))
        h.update(b"|")
        h.update(str(dtype_str).encode("utf-8"))
        h.update(b"|")
        _hash_buffer_slices(h, buf, full_sha256=full_sha256, sample_bytes=sample_bytes)
        h.update(b"\x00")
    return h.hexdigest()


@dataclass(frozen=True)
class SlabCacheKey:
    """Content-addressed cache key for a packed weight slab."""

    arch_tag: str
    abi_version: int
    model_kind: str
    config_hash: str
    weight_fingerprint: str
    schema_version: int = SLAB_CACHE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        payload = json.dumps(
            {
                "schema_version": int(self.schema_version),
                "arch_tag": str(self.arch_tag),
                "abi_version": int(self.abi_version),
                "model_kind": str(self.model_kind),
                "config_hash": str(self.config_hash),
                "weight_fingerprint": str(self.weight_fingerprint),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class W8SlabCacheKey:
    """Content-addressed W8A16 cache key isolated under ``w8_v1/``.

    Incorporates ``(format, group, role_mask, layout_version, arch, weight_epoch,
    scales_digest)`` plus a distinct namespace/schema tag so W8 slabs can NEVER
    collide with or be loaded by BF16 Schema-1 kernels.
    """

    format: str
    group: int
    role_mask: int
    layout_version: int
    arch: str
    weight_epoch: str
    scales_digest: str
    abi_version: int = 1
    model_kind: str = "esmc"
    config_hash: str = ""
    weight_fingerprint: str = ""
    namespace: str = W8_SLAB_CACHE_SUBDIR
    schema_version: int = W8_SLAB_CACHE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        fmt_low = str(self.format).strip().lower()
        if not fmt_low:
            raise ValueError("W8SlabCacheKey.format must be non-empty")
        if any(tok in fmt_low for tok in _FORBIDDEN_SUB8_TOKENS):
            raise ValueError(f"Sub-8-bit quantization format rejected: {self.format!r}")
        if int(self.group) <= 0:
            raise ValueError(f"W8SlabCacheKey.group must be > 0, got {self.group}")
        if str(self.namespace) != W8_SLAB_CACHE_SUBDIR:
            raise ValueError(
                f"W8SlabCacheKey.namespace must be {W8_SLAB_CACHE_SUBDIR!r}, got {self.namespace!r}"
            )
        if not str(self.arch).strip():
            raise ValueError("W8SlabCacheKey.arch must be non-empty")
        if not str(self.scales_digest).strip():
            raise ValueError("W8SlabCacheKey.scales_digest must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        payload = json.dumps(
            {
                "schema_tag": _W8_SIDECAR_SCHEMA,
                "namespace": str(self.namespace),
                "schema_version": int(self.schema_version),
                "format": str(self.format).strip().lower(),
                "group": int(self.group),
                "role_mask": int(self.role_mask),
                "layout_version": int(self.layout_version),
                "arch": str(self.arch).strip(),
                "weight_epoch": str(self.weight_epoch),
                "scales_digest": str(self.scales_digest).strip(),
                "abi_version": int(self.abi_version),
                "model_kind": str(self.model_kind),
                "config_hash": str(self.config_hash),
                "weight_fingerprint": str(self.weight_fingerprint),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def make_w8_cache_key(
    *,
    format: str,
    group: int,
    role_mask: int,
    layout_version: int,
    arch: str,
    weight_epoch: str,
    scales_digest: str,
    abi_version: int = 1,
    model_kind: str = "esmc",
    config_hash: str = "",
    weight_fingerprint: str = "",
) -> W8SlabCacheKey:
    """Build a collision-proof ``w8_v1`` namespace cache key."""
    return W8SlabCacheKey(
        format=str(format).strip().lower(),
        group=int(group),
        role_mask=int(role_mask),
        layout_version=int(layout_version),
        arch=str(arch).strip(),
        weight_epoch=str(weight_epoch),
        scales_digest=str(scales_digest).strip(),
        abi_version=int(abi_version),
        model_kind=str(model_kind),
        config_hash=str(config_hash),
        weight_fingerprint=str(weight_fingerprint),
    )


class SlabDiskHandle:
    """Read-only zero-copy ``mmap`` handle over a cached weight slab."""

    def __init__(
        self,
        *,
        path: Path,
        key_digest: str,
        size_bytes: int,
        payload_sha256: str,
        metadata: dict[str, Any],
        file_obj: Any,
        mmap_obj: mmap.mmap | None,
        empty_bytes: bytes = b"",
    ) -> None:
        self.path = path
        self.key_digest = key_digest
        self.size_bytes = int(size_bytes)
        self.payload_sha256 = payload_sha256
        self.metadata = dict(metadata)
        self._file = file_obj
        self._mmap = mmap_obj
        self._empty_bytes = empty_bytes
        self._view: memoryview | None = None
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def memoryview(self) -> memoryview:
        """Return a read-only zero-copy ``memoryview`` backed by the ``mmap``."""
        if self._closed:
            raise ValueError("SlabDiskHandle is closed")
        if self._view is None:
            if self._mmap is not None:
                self._view = memoryview(self._mmap)
            else:
                self._view = memoryview(self._empty_bytes)
        return self._view

    def to_numpy(self, dtype: Any = "uint8", shape: Sequence[int] | None = None) -> Any:
        """Return a zero-copy read-only ``np.ndarray`` view over the ``mmap``."""
        import numpy as np  # lazy import

        arr = np.frombuffer(self.memoryview(), dtype=dtype)
        if shape is not None:
            arr = arr.reshape(tuple(int(d) for d in shape))
        return arr

    def to_torch(
        self,
        *,
        dtype: Any = None,
        shape: Sequence[int] | None = None,
        device: Any = None,
        pin_memory: bool = False,
        non_blocking: bool = True,
        copy: bool = True,
    ) -> Any:
        """Return a ``torch.Tensor`` loaded from the slab (safe writable copy by default).

        By default (``copy=True``), copies bytes via ``bytearray(mv)`` so escaping CPU
        tensors never dangle after ``close()`` or fault on writes against ``ACCESS_READ``.
        Pass ``copy=False`` strictly when consuming a read-only zero-copy view while the
        ``SlabDiskHandle`` context manager remains open.
        """
        import torch  # lazy import

        target_dtype = torch.uint8 if dtype is None else dtype
        mv = self.memoryview()
        if self.size_bytes == 0:
            t = torch.empty((0,), dtype=target_dtype)
        elif copy:
            t = torch.frombuffer(bytearray(mv), dtype=target_dtype)
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r".*not writable.*",
                    category=UserWarning,
                )
                try:
                    t = torch.frombuffer(mv, dtype=target_dtype)
                except (TypeError, ValueError):
                    t = torch.frombuffer(bytearray(mv), dtype=target_dtype)
        if shape is not None:
            t = t.reshape(tuple(int(d) for d in shape))
        if pin_memory and t.device.type == "cpu":
            t = t.pin_memory()
        if device is not None:
            dev = torch.device(device)
            if dev != t.device:
                t = t.to(device=dev, non_blocking=bool(non_blocking and t.is_pinned()))
        return t

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._view is not None:
            try:
                self._view.release()
            except BufferError:
                pass
            self._view = None
        if self._mmap is not None:
            try:
                self._mmap.close()
            except BufferError:
                pass
            self._mmap = None
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None

    def __enter__(self) -> "SlabDiskHandle":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _fsync_and_replace(tmp_path: Path, dst_path: Path) -> None:
    os.replace(tmp_path, dst_path)


def _write_bytes_atomic(path: Path, data: bytes | bytearray | memoryview | os.PathLike[str]) -> tuple[int, str]:
    """Write *data* atomically into *path* and return ``(size_bytes, sha256_hex)``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    size = 0
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            if isinstance(data, os.PathLike):
                with open(data, "rb") as src:
                    while True:
                        chunk = src.read(_COPY_CHUNK_BYTES)
                        if not chunk:
                            break
                        tf.write(chunk)
                        h.update(chunk)
                        size += len(chunk)
            else:
                mv = memoryview(data)
                if mv.ndim != 1 or mv.format != "B":
                    mv = mv.cast("B")
                size = len(mv)
                if size > 0:
                    tf.write(mv)
                    h.update(mv)
            tf.flush()
            os.fsync(tf.fileno())
        _fsync_and_replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return size, h.hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    raw = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")
    _write_bytes_atomic(path, raw)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(_COPY_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class SlabDiskCache:
    """Thread- and multi-process-safe content-addressed disk ``mmap`` slab cache."""

    def __init__(
        self,
        cache_dir: str | os.PathLike[str] | None = None,
        *,
        max_bytes: int | None = None,
    ) -> None:
        base = default_slab_cache_dir() if cache_dir is None else Path(cache_dir).expanduser()
        self.cache_dir = base
        self.max_bytes = None if max_bytes is None else max(0, int(max_bytes))
        self._lock = threading.RLock()
        self._flock_fd: int | None = None
        self._flock_depth = 0
        self._hits = 0
        self._misses = 0
        self._corrupt_rejections = 0
        self._writes = 0
        self._evictions = 0
        self._last_ts = 0.0

    @contextlib.contextmanager
    def _locked_dir(self, *, create: bool = False) -> Iterator[bool]:
        """Acquire in-process RLock plus POSIX directory advisory ``flock`` (``.lock``)."""
        with self._lock:
            if create:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
            elif not self.cache_dir.is_dir():
                yield False
                return
            if fcntl is None:
                yield True
                return
            if self._flock_depth > 0:
                self._flock_depth += 1
                try:
                    yield True
                finally:
                    self._flock_depth -= 1
                return
            lock_path = self.cache_dir / ".lock"
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                self._flock_fd = fd
                self._flock_depth = 1
                try:
                    yield True
                finally:
                    self._flock_depth = 0
                    self._flock_fd = None
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _next_timestamp_locked(self) -> float:
        now = time.time()
        if now <= self._last_ts:
            now = self._last_ts + 1e-6
        self._last_ts = now
        return now

    def _paths_for_digest(self, digest: str) -> tuple[Path, Path]:
        return self.cache_dir / f"{digest}.slab", self.cache_dir / f"{digest}.meta.json"

    def _paths_for_key(self, key: SlabCacheKey | W8SlabCacheKey) -> tuple[Path, Path]:
        digest = key.digest()
        if isinstance(key, W8SlabCacheKey):
            ns_dir = self.cache_dir / W8_SLAB_CACHE_SUBDIR
            return ns_dir / f"{digest}.slab", ns_dir / f"{digest}.meta.json"
        return self._paths_for_digest(digest)

    @staticmethod
    def _sidecar_schema_for_key(key: SlabCacheKey | W8SlabCacheKey) -> str:
        return _W8_SIDECAR_SCHEMA if isinstance(key, W8SlabCacheKey) else _SIDECAR_SCHEMA

    def _load_meta(self, meta_path: Path, *, expected_schema: str = _SIDECAR_SCHEMA) -> dict[str, Any] | None:
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(data, dict):
            return None
        if data.get("schema") != expected_schema:
            return None
        return data

    def _remove_entry_files(self, slab_path: Path, meta_path: Path) -> int:
        freed = 0
        for p in (slab_path, meta_path):
            try:
                if p.exists():
                    if p == slab_path:
                        freed += int(p.stat().st_size)
                    p.unlink()
            except OSError:
                pass
        return freed

    def _iter_entries_locked(self) -> list[tuple[float, str, Path, Path, dict[str, Any], int]]:
        if not self.cache_dir.is_dir():
            return []
        entries: list[tuple[float, str, Path, Path, dict[str, Any], int]] = []
        scan_dirs: list[tuple[Path, str]] = [(self.cache_dir, _SIDECAR_SCHEMA)]
        w8_dir = self.cache_dir / W8_SLAB_CACHE_SUBDIR
        if w8_dir.is_dir():
            scan_dirs.append((w8_dir, _W8_SIDECAR_SCHEMA))
        for base_dir, exp_schema in scan_dirs:
            for meta_path in sorted(base_dir.glob("*.meta.json")):
                digest = meta_path.name[: -len(".meta.json")]
                slab_path = base_dir / f"{digest}.slab"
                meta = self._load_meta(meta_path, expected_schema=exp_schema)
                if meta is None or not slab_path.is_file():
                    continue
                try:
                    st = slab_path.stat()
                    size = int(st.st_size)
                except OSError:
                    continue
                ts_raw = meta.get("last_accessed_at", meta.get("created_at"))
                try:
                    ts = float(ts_raw) if ts_raw is not None else float(st.st_mtime)
                except (TypeError, ValueError):
                    ts = float(st.st_mtime)
                entries.append((ts, digest, slab_path, meta_path, meta, size))
        entries.sort(key=lambda item: (item[0], item[1]))
        return entries

    def _enforce_max_bytes_locked(self, limit: int | None, *, protect_digest: str | None = None) -> tuple[int, int]:
        if limit is None:
            return 0, 0
        entries = self._iter_entries_locked()
        total = sum(item[5] for item in entries)
        evicted_count = 0
        freed_bytes = 0
        for _ts, digest, slab_path, meta_path, _meta, size in entries:
            if total <= limit:
                break
            if protect_digest is not None and digest == protect_digest:
                continue
            self._remove_entry_files(slab_path, meta_path)
            total -= size
            evicted_count += 1
            freed_bytes += size
            self._evictions += 1
        return evicted_count, freed_bytes

    def put(
        self,
        key: SlabCacheKey | W8SlabCacheKey,
        data: bytes | bytearray | memoryview | os.PathLike[str],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path | None:
        """Atomically persist *data* under *key* and enforce LRU ``max_bytes``.

        Returns the final ``.slab`` path, or ``None`` if the payload exceeds
        ``max_bytes`` (leaving existing cached entries untouched).
        """
        digest = key.digest()
        sidecar_schema = self._sidecar_schema_for_key(key)
        with self._locked_dir(create=True):
            if isinstance(data, os.PathLike):
                est_size = int(Path(data).stat().st_size)
            else:
                mv = memoryview(data)
                if mv.ndim != 1 or mv.format != "B":
                    mv = mv.cast("B")
                est_size = len(mv)
            if self.max_bytes is not None and est_size > self.max_bytes:
                return None

            slab_path, meta_path = self._paths_for_key(key)
            size_bytes, payload_sha256 = _write_bytes_atomic(slab_path, data)
            ts = self._next_timestamp_locked()
            sidecar = {
                "schema": sidecar_schema,
                "digest": digest,
                "key": key.to_dict(),
                "size_bytes": size_bytes,
                "payload_sha256": payload_sha256,
                "created_at": ts,
                "last_accessed_at": ts,
                "metadata": dict(metadata or {}),
            }
            _write_json_atomic(meta_path, sidecar)
            self._writes += 1
            if self.max_bytes is not None:
                self._enforce_max_bytes_locked(self.max_bytes, protect_digest=digest)
            return slab_path

    def get(
        self,
        key: SlabCacheKey | W8SlabCacheKey,
        *,
        verify_sha256: bool = True,
    ) -> SlabDiskHandle | None:
        """Open a cached slab via read-only zero-copy ``mmap``, or return ``None``."""
        digest = key.digest()
        slab_path, meta_path = self._paths_for_key(key)
        exp_schema = self._sidecar_schema_for_key(key)
        with self._locked_dir(create=False) as dir_ok:
            if not dir_ok or not slab_path.is_file() or not meta_path.is_file():
                self._misses += 1
                return None
            meta = self._load_meta(meta_path, expected_schema=exp_schema)
            if meta is None or meta.get("digest") != digest or meta.get("key") != key.to_dict():
                self._remove_entry_files(slab_path, meta_path)
                self._corrupt_rejections += 1
                self._misses += 1
                return None
            expected_size = meta.get("size_bytes")
            expected_sha = meta.get("payload_sha256")
            if not isinstance(expected_size, int) or expected_size < 0:
                self._remove_entry_files(slab_path, meta_path)
                self._corrupt_rejections += 1
                self._misses += 1
                return None
            if not isinstance(expected_sha, str) or len(expected_sha) != 64:
                self._remove_entry_files(slab_path, meta_path)
                self._corrupt_rejections += 1
                self._misses += 1
                return None
            try:
                actual_size = int(slab_path.stat().st_size)
            except OSError:
                self._misses += 1
                return None
            if actual_size != expected_size:
                self._remove_entry_files(slab_path, meta_path)
                self._corrupt_rejections += 1
                self._misses += 1
                return None
            if verify_sha256:
                try:
                    actual_sha = _sha256_file(slab_path)
                except OSError:
                    self._misses += 1
                    return None
                if actual_sha.lower() != expected_sha.lower():
                    self._remove_entry_files(slab_path, meta_path)
                    self._corrupt_rejections += 1
                    self._misses += 1
                    return None

            fobj = slab_path.open("rb")
            mm: mmap.mmap | None = None
            try:
                if actual_size > 0:
                    mm = mmap.mmap(fobj.fileno(), length=actual_size, access=mmap.ACCESS_READ)
            except OSError:
                fobj.close()
                self._misses += 1
                return None

            # Update LRU access timestamp atomically.
            ts = self._next_timestamp_locked()
            meta["last_accessed_at"] = ts
            try:
                _write_json_atomic(meta_path, meta)
            except OSError:
                pass
            self._hits += 1
            return SlabDiskHandle(
                path=slab_path,
                key_digest=digest,
                size_bytes=actual_size,
                payload_sha256=expected_sha,
                metadata=dict(meta.get("metadata") or {}),
                file_obj=fobj,
                mmap_obj=mm,
            )

    def contains(self, key: SlabCacheKey | W8SlabCacheKey) -> bool:
        slab_path, meta_path = self._paths_for_key(key)
        return slab_path.is_file() and meta_path.is_file()

    def delete(self, key: SlabCacheKey | W8SlabCacheKey) -> bool:
        slab_path, meta_path = self._paths_for_key(key)
        with self._locked_dir(create=False) as dir_ok:
            if not dir_ok:
                return False
            existed = slab_path.exists() or meta_path.exists()
            self._remove_entry_files(slab_path, meta_path)
            return existed

    def prune(self, *, max_bytes: int | None = None) -> dict[str, int]:
        """Remove orphan temp/dangling files and enforce *max_bytes* (default ``self.max_bytes``)."""
        limit = self.max_bytes if max_bytes is None else max(0, int(max_bytes))
        removed_orphans = 0
        with self._locked_dir(create=False) as dir_ok:
            if not dir_ok:
                return {"evicted_entries": 0, "freed_bytes": 0, "removed_orphans": 0}
            scan_dirs: list[tuple[Path, str]] = [(self.cache_dir, _SIDECAR_SCHEMA)]
            w8_dir = self.cache_dir / W8_SLAB_CACHE_SUBDIR
            if w8_dir.is_dir():
                scan_dirs.append((w8_dir, _W8_SIDECAR_SCHEMA))
            for base_dir, exp_schema in scan_dirs:
                for tmp in list(base_dir.glob("*.tmp")):
                    try:
                        tmp.unlink()
                        removed_orphans += 1
                    except OSError:
                        pass
                for meta_path in list(base_dir.glob("*.meta.json")):
                    digest = meta_path.name[: -len(".meta.json")]
                    slab_path = base_dir / f"{digest}.slab"
                    if not slab_path.is_file() or self._load_meta(meta_path, expected_schema=exp_schema) is None:
                        self._remove_entry_files(slab_path, meta_path)
                        removed_orphans += 1
                for slab_path in list(base_dir.glob("*.slab")):
                    digest = slab_path.name[: -len(".slab")]
                    meta_path = base_dir / f"{digest}.meta.json"
                    if not meta_path.is_file():
                        try:
                            slab_path.unlink()
                            removed_orphans += 1
                        except OSError:
                            pass
            evicted, freed = self._enforce_max_bytes_locked(limit)
            return {
                "evicted_entries": evicted,
                "freed_bytes": freed,
                "removed_orphans": removed_orphans,
            }

    def clear(self) -> dict[str, int]:
        """Remove all cached ``.slab``, ``.meta.json``, and stale ``.tmp`` files."""
        removed_entries = 0
        freed_bytes = 0
        with self._locked_dir(create=False) as dir_ok:
            if not dir_ok:
                return {"removed_entries": 0, "freed_bytes": 0}
            scan_dirs = [self.cache_dir]
            w8_dir = self.cache_dir / W8_SLAB_CACHE_SUBDIR
            if w8_dir.is_dir():
                scan_dirs.append(w8_dir)
            for base_dir in scan_dirs:
                for p in list(base_dir.iterdir()):
                    if not p.is_file():
                        continue
                    if p.name.endswith(".slab"):
                        try:
                            freed_bytes += int(p.stat().st_size)
                            p.unlink()
                            removed_entries += 1
                        except OSError:
                            pass
                    elif p.name.endswith(".meta.json") or p.name.endswith(".tmp"):
                        try:
                            p.unlink()
                        except OSError:
                            pass
        return {"removed_entries": removed_entries, "freed_bytes": freed_bytes}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            entries = self._iter_entries_locked()
            total_bytes = sum(item[5] for item in entries)
            return {
                "cache_dir": str(self.cache_dir),
                "enabled": is_slab_cache_enabled(),
                "entry_count": len(entries),
                "total_bytes": total_bytes,
                "max_bytes": self.max_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "writes": self._writes,
                "evictions": self._evictions,
                "corrupt_rejections": self._corrupt_rejections,
            }


__all__ = [
    "SLAB_CACHE_SCHEMA_VERSION",
    "W8_SLAB_CACHE_SCHEMA_VERSION",
    "W8_SLAB_CACHE_SUBDIR",
    "SlabCacheKey",
    "SlabDiskCache",
    "SlabDiskHandle",
    "W8SlabCacheKey",
    "compute_config_hash",
    "compute_weight_fingerprint",
    "default_slab_cache_dir",
    "is_slab_cache_enabled",
    "make_w8_cache_key",
    "slab_cache_dir_from_env",
]
