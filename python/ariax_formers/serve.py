# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Lightweight persistent Unix-domain-socket JSON-RPC worker for ``ariax-formers``.

Eliminates repeated Python + checkpoint reload overhead across sequential
predictions using pure stdlib (``socket``, ``json``, ``threading``) — zero
FastAPI/uvicorn dependencies and zero eager ``torch``/``jax``/``numpy`` imports.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
from typing import Any, Callable

DEFAULT_IDLE_TIMEOUT_S = 1800.0
DEFAULT_MAX_REQUEST_BYTES = 64 * 1024 * 1024


def _env_is_disabled() -> bool:
    raw = os.environ.get("AFM_DISABLE", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def default_socket_path() -> Path:
    """Return user-scoped Unix domain socket path (respecting ``AFM_SERVE_SOCKET``)."""
    override = os.environ.get("AFM_SERVE_SOCKET", "").strip()
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_RUNTIME_DIR", "").strip() or tempfile.gettempdir()
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return Path(base) / f"afm_serve_{uid}.sock"


class AriaxServeError(RuntimeError):
    """Raised when ``AriaxServeClient`` receives a JSON-RPC error response."""

    def __init__(self, message: str, *, code: str = "error") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class HandlerSpec:
    """Registered model handler lifecycle callbacks."""

    name: str
    loader_fn: Callable[[dict[str, Any]], Any]
    runner_fn: Callable[[Any, Any], Any]
    unloader_fn: Callable[[Any], None] | None = None


_REGISTRY_LOCK = threading.RLock()
_GLOBAL_HANDLERS: dict[str, HandlerSpec] = {}


def register_handler(
    name: str,
    loader_fn: Callable[[dict[str, Any]], Any],
    runner_fn: Callable[[Any, Any], Any],
    unloader_fn: Callable[[Any], None] | None = None,
) -> None:
    """Register a named model handler globally for ``AriaxServeDaemon``."""
    clean = str(name or "").strip()
    if not clean:
        raise ValueError("Handler name must be non-empty")
    with _REGISTRY_LOCK:
        _GLOBAL_HANDLERS[clean] = HandlerSpec(
            name=clean,
            loader_fn=loader_fn,
            runner_fn=runner_fn,
            unloader_fn=unloader_fn,
        )


def unregister_handler(name: str) -> bool:
    with _REGISTRY_LOCK:
        return _GLOBAL_HANDLERS.pop(str(name or "").strip(), None) is not None


def list_handlers() -> list[str]:
    with _REGISTRY_LOCK:
        return sorted(_GLOBAL_HANDLERS)


def _import_target(spec: str) -> Any:
    """Resolve ``module.path:attr.path`` lazily."""
    if ":" not in spec:
        raise ValueError(f"Expected 'module:attribute' target spec, got {spec!r}")
    mod_name, attr_path = spec.split(":", 1)
    obj: Any = importlib.import_module(mod_name.strip())
    for part in attr_path.strip().split("."):
        if not part:
            raise ValueError(f"Invalid attribute path in target spec {spec!r}")
        obj = getattr(obj, part)
    return obj


def _builtin_callable_loader(load_args: dict[str, Any]) -> dict[str, Any]:
    """Generic lazy loader for ``callable`` handler (``runner`` + optional ``loader``)."""
    runner_spec = load_args.get("runner") or load_args.get("target")
    if not isinstance(runner_spec, str) or not runner_spec.strip():
        raise ValueError("callable handler requires load_args['runner'] = 'pkg.mod:func'")
    runner = _import_target(runner_spec)
    loader_spec = load_args.get("loader")
    model_obj: Any = None
    if isinstance(loader_spec, str) and loader_spec.strip():
        loader = _import_target(loader_spec)
        loader_kwargs = load_args.get("loader_kwargs") or {}
        if not isinstance(loader_kwargs, dict):
            raise ValueError("load_args['loader_kwargs'] must be a dict")
        model_obj = loader(**loader_kwargs)
    return {"runner": runner, "model": model_obj}


def _builtin_callable_runner(state: dict[str, Any], payload: Any) -> Any:
    runner = state["runner"]
    model = state["model"]
    if model is not None:
        return runner(model, payload)
    return runner(payload)


def _builtin_module_loader(load_args: dict[str, Any]) -> Any:
    """Generic lazy loader importing a Python module target by name."""
    mod_name = load_args.get("module")
    if not isinstance(mod_name, str) or not mod_name.strip():
        raise ValueError("module handler requires load_args['module'] = 'pkg.mod'")
    return importlib.import_module(mod_name.strip())


def _builtin_module_runner(mod: Any, payload: Any) -> Any:
    if not isinstance(payload, dict):
        raise ValueError("module handler expects payload dict with 'attr' and optional 'args'/'kwargs'")
    attr = payload.get("attr")
    if not isinstance(attr, str) or not attr.strip():
        raise ValueError("module handler payload requires 'attr'")
    fn = getattr(mod, attr)
    args = payload.get("args") or ()
    kwargs = payload.get("kwargs") or {}
    return fn(*args, **kwargs)


_BUILTIN_HANDLERS: dict[str, HandlerSpec] = {
    "callable": HandlerSpec("callable", _builtin_callable_loader, _builtin_callable_runner),
    "module": HandlerSpec("module", _builtin_module_loader, _builtin_module_runner),
}


def _readline_bounded(sock: socket.socket, max_bytes: int) -> bytes:
    """Read a single newline-terminated UTF-8 frame up to *max_bytes*."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = sock.recv(65536)
        if not chunk:
            break
        nl = chunk.find(b"\n")
        if nl != -1:
            part = chunk[:nl]
            total += len(part)
            if total > max_bytes:
                raise ValueError(f"Request exceeds max_request_bytes ({max_bytes})")
            chunks.append(part)
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"Request exceeds max_request_bytes ({max_bytes})")
        chunks.append(chunk)
    return b"".join(chunks)


def _send_json_line(conn: socket.socket, payload: dict[str, Any]) -> None:
    raw = (json.dumps(payload, separators=(",", ":"), default=str) + "\n").encode("utf-8")
    conn.sendall(raw)


class AriaxServeDaemon:
    """Persistent single-process model worker over a user-only ``AF_UNIX`` socket."""

    def __init__(
        self,
        socket_path: str | os.PathLike[str] | None = None,
        *,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT_S,
        activate_afm: bool = True,
        max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    ) -> None:
        self.socket_path = default_socket_path() if socket_path is None else Path(socket_path).expanduser()
        self.idle_timeout = max(0.0, float(idle_timeout))
        self.activate_afm = bool(activate_afm)
        self.max_request_bytes = max(1024, int(max_request_bytes))

        self._lock = threading.RLock()
        self._model_locks: dict[str, threading.Lock] = {}
        self._handlers: dict[str, HandlerSpec] = {}
        self._loaded_models: dict[str, tuple[str, Any]] = {}  # model_key -> (handler_name, model)
        self._load_counts: dict[str, int] = {}
        self._predict_calls = 0
        self._active_requests = 0

        self._started_at = 0.0
        self._last_activity = 0.0
        self._stop_event = threading.Event()
        self._server_sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._watchdog_thread: threading.Thread | None = None
        self._conn_threads: set[threading.Thread] = set()
        self._afm_activated = False

    def register_handler(
        self,
        name: str,
        loader_fn: Callable[[dict[str, Any]], Any],
        runner_fn: Callable[[Any, Any], Any],
        unloader_fn: Callable[[Any], None] | None = None,
    ) -> None:
        clean = str(name or "").strip()
        if not clean:
            raise ValueError("Handler name must be non-empty")
        with self._lock:
            self._handlers[clean] = HandlerSpec(
                name=clean,
                loader_fn=loader_fn,
                runner_fn=runner_fn,
                unloader_fn=unloader_fn,
            )

    def _resolve_handler(self, name: str) -> HandlerSpec | None:
        with self._lock:
            if name in self._handlers:
                return self._handlers[name]
        with _REGISTRY_LOCK:
            if name in _GLOBAL_HANDLERS:
                return _GLOBAL_HANDLERS[name]
        return _BUILTIN_HANDLERS.get(name)

    def _all_handler_names(self) -> list[str]:
        names = set(_BUILTIN_HANDLERS)
        with self._lock:
            names.update(self._handlers)
        with _REGISTRY_LOCK:
            names.update(_GLOBAL_HANDLERS)
        return sorted(names)

    def _get_model_lock(self, model_key: str) -> threading.Lock:
        with self._lock:
            lk = self._model_locks.get(model_key)
            if lk is None:
                lk = threading.Lock()
                self._model_locks[model_key] = lk
            return lk

    def _touch(self) -> None:
        with self._lock:
            self._last_activity = time.monotonic()

    def _prepare_socket(self) -> socket.socket:
        if self.socket_path.exists():
            # Probe whether a live daemon owns the socket before removing.
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.settimeout(0.5)
                probe.connect(str(self.socket_path))
                probe.close()
                raise RuntimeError(f"ariax-formers serve already listening on {self.socket_path}")
            except OSError:
                try:
                    probe.close()
                except OSError:
                    pass
                try:
                    self.socket_path.unlink()
                except OSError:
                    pass

        parent = self.socket_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o177)
        try:
            sock.bind(str(self.socket_path))
        finally:
            os.umask(old_umask)
        os.chmod(self.socket_path, 0o600)
        sock.listen(64)
        sock.settimeout(0.25)
        return sock

    def _maybe_activate_afm(self) -> None:
        if not self.activate_afm or _env_is_disabled():
            self._afm_activated = False
            return
        try:
            import ariax_formers as afm

            afm.activate()
            self._afm_activated = True
        except Exception:
            self._afm_activated = False

    def _build_status(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            uptime = (now - self._started_at) if self._started_at > 0 else 0.0
            idle = (now - self._last_activity) if self._last_activity > 0 else 0.0
            return {
                "pid": os.getpid(),
                "socket_path": str(self.socket_path),
                "uptime_s": round(uptime, 4),
                "idle_s": round(idle, 4),
                "idle_timeout_s": self.idle_timeout,
                "afm_disabled": _env_is_disabled(),
                "afm_activated": self._afm_activated,
                "handlers": self._all_handler_names(),
                "loaded_models": sorted(self._loaded_models),
                "load_counts": dict(self._load_counts),
                "predict_calls": self._predict_calls,
                "active_requests": self._active_requests,
            }

    def _handle_unload(self, params: dict[str, Any]) -> dict[str, Any]:
        target_key = params.get("model_key")
        unloaded: list[str] = []
        with self._lock:
            keys = [str(target_key)] if target_key is not None else list(self._loaded_models)
        # Strict lock order: model_lock -> self._lock (matches _handle_predict).
        for key in keys:
            model_lock = self._get_model_lock(key)
            with model_lock:
                with self._lock:
                    entry = self._loaded_models.pop(key, None)
                if entry is None:
                    continue
                handler_name, model = entry
                spec = self._resolve_handler(handler_name)
                if spec is not None and spec.unloader_fn is not None:
                    try:
                        spec.unloader_fn(model)
                    except Exception:
                        pass
                unloaded.append(key)
        with self._lock:
            remaining = sorted(self._loaded_models)
        return {"unloaded": sorted(unloaded), "loaded_models": remaining}

    def _handle_predict(self, params: dict[str, Any]) -> dict[str, Any]:
        handler_name = params.get("handler")
        if not isinstance(handler_name, str) or not handler_name.strip():
            raise ValueError("predict requires non-empty 'handler'")
        handler_name = handler_name.strip()
        spec = self._resolve_handler(handler_name)
        if spec is None:
            raise KeyError(f"Unknown handler: {handler_name!r}")
        model_key = str(params.get("model_key") or handler_name)
        load_args = params.get("load_args") or {}
        if not isinstance(load_args, dict):
            raise ValueError("predict 'load_args' must be a dict")
        payload = params.get("payload")

        t0 = time.perf_counter()
        cache_hit = False
        model_lock = self._get_model_lock(model_key)
        with model_lock:
            with self._lock:
                existing = self._loaded_models.get(model_key)
            if existing is not None and existing[0] == handler_name:
                model = existing[1]
                cache_hit = True
            else:
                model = spec.loader_fn(load_args)
                with self._lock:
                    self._loaded_models[model_key] = (handler_name, model)
                    self._load_counts[model_key] = self._load_counts.get(model_key, 0) + 1
            output = spec.runner_fn(model, payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._predict_calls += 1
            loads = self._load_counts.get(model_key, 0)
        return {
            "output": output,
            "handler": handler_name,
            "model_key": model_key,
            "cache_hit": cache_hit,
            "load_count": loads,
            "latency_ms": round(dt_ms, 3),
        }

    def _dispatch_rpc(self, req: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}
        if not isinstance(params, dict):
            return {
                "id": req_id,
                "ok": False,
                "error": {"code": "invalid_params", "message": "params must be a JSON object"},
            }, False
        try:
            if method == "ping":
                return {"id": req_id, "ok": True, "result": {"pong": True, "pid": os.getpid()}}, False
            if method == "status":
                return {"id": req_id, "ok": True, "result": self._build_status()}, False
            if method == "unload":
                return {"id": req_id, "ok": True, "result": self._handle_unload(params)}, False
            if method == "predict":
                return {"id": req_id, "ok": True, "result": self._handle_predict(params)}, False
            if method == "shutdown":
                return {"id": req_id, "ok": True, "result": {"shutting_down": True}}, True
            return {
                "id": req_id,
                "ok": False,
                "error": {"code": "method_not_found", "message": f"Unknown method: {method!r}"},
            }, False
        except KeyError as exc:
            return {
                "id": req_id,
                "ok": False,
                "error": {"code": "not_found", "message": str(exc)},
            }, False
        except ValueError as exc:
            return {
                "id": req_id,
                "ok": False,
                "error": {"code": "invalid_params", "message": str(exc)},
            }, False
        except Exception as exc:
            return {
                "id": req_id,
                "ok": False,
                "error": {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"},
            }, False

    def _serve_conn(self, conn: socket.socket) -> None:
        should_stop = False
        try:
            conn.settimeout(30.0)
            with self._lock:
                self._active_requests += 1
            self._touch()
            raw = _readline_bounded(conn, self.max_request_bytes)
            if not raw:
                return
            try:
                req = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                _send_json_line(
                    conn,
                    {"id": None, "ok": False, "error": {"code": "parse_error", "message": str(exc)}},
                )
                return
            if not isinstance(req, dict):
                _send_json_line(
                    conn,
                    {"id": None, "ok": False, "error": {"code": "invalid_request", "message": "expected JSON object"}},
                )
                return
            resp, should_stop = self._dispatch_rpc(req)
            _send_json_line(conn, resp)
        except Exception:
            pass
        finally:
            with self._lock:
                self._active_requests = max(0, self._active_requests - 1)
            self._touch()
            try:
                conn.close()
            except OSError:
                pass
            if should_stop:
                self._stop_event.set()
            with self._lock:
                self._conn_threads.discard(threading.current_thread())

    def _idle_watchdog(self) -> None:
        poll = min(0.25, max(0.05, self.idle_timeout / 4.0))
        while not self._stop_event.wait(poll):
            with self._lock:
                if self._active_requests > 0:
                    continue
                idle = time.monotonic() - self._last_activity
            if idle >= self.idle_timeout:
                self._stop_event.set()
                break

    def _accept_loop(self) -> None:
        assert self._server_sock is not None
        if self.idle_timeout > 0:
            self._watchdog_thread = threading.Thread(
                target=self._idle_watchdog,
                name="ariax-serve-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()

        while not self._stop_event.is_set():
            try:
                conn, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._serve_conn, args=(conn,), daemon=True)
            with self._lock:
                self._conn_threads.add(t)
            t.start()

        self._cleanup()

    def start_background(self) -> Path:
        """Bind socket (``chmod 0600``) and run the worker loop in a background thread."""
        with self._lock:
            if self._server_sock is not None:
                return self.socket_path
            self._stop_event.clear()
            self._maybe_activate_afm()
            self._server_sock = self._prepare_socket()
            now = time.monotonic()
            self._started_at = now
            self._last_activity = now
            self._accept_thread = threading.Thread(
                target=self._accept_loop,
                name="ariax-serve-accept",
                daemon=True,
            )
            self._accept_thread.start()
        return self.socket_path

    def serve_forever(self) -> None:
        """Bind socket (``chmod 0600``) and block until ``shutdown`` or idle timeout."""
        with self._lock:
            if self._server_sock is None:
                self._stop_event.clear()
                self._maybe_activate_afm()
                self._server_sock = self._prepare_socket()
                now = time.monotonic()
                self._started_at = now
                self._last_activity = now
        self._accept_loop()

    def _drain_conn_threads(self, *, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + max(0.0, float(timeout))
        cur = threading.current_thread()
        while True:
            with self._lock:
                conns = [t for t in self._conn_threads if t is not cur]
                active = self._active_requests
            if not conns and active <= 0:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            for t in conns:
                step = max(0.0, deadline - time.monotonic())
                if step <= 0.0:
                    return
                t.join(timeout=min(step, 0.25))
            if not conns:
                time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))

    def _cleanup(self, *, drain_timeout: float = 5.0) -> None:
        with self._lock:
            sock = self._server_sock
            self._server_sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        self._drain_conn_threads(timeout=drain_timeout)
        try:
            if self.socket_path.exists():
                self.socket_path.unlink()
        except OSError:
            pass
        self._handle_unload({})

    def shutdown(self, *, join_timeout: float = 5.0) -> None:
        """Stop the daemon, drain active worker threads, unload warm models, and remove the socket."""
        self._stop_event.set()
        accept_t = self._accept_thread
        if accept_t is not None and accept_t is not threading.current_thread():
            accept_t.join(timeout=join_timeout)
        self._drain_conn_threads(timeout=join_timeout)
        self._cleanup(drain_timeout=join_timeout)


class AriaxServeClient:
    """Thin pure-stdlib client talking to ``AriaxServeDaemon`` over ``AF_UNIX``."""

    def __init__(
        self,
        socket_path: str | os.PathLike[str] | None = None,
        *,
        timeout: float = 30.0,
        max_response_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    ) -> None:
        self.socket_path = default_socket_path() if socket_path is None else Path(socket_path).expanduser()
        self.timeout = float(timeout)
        self.max_response_bytes = max(1024, int(max_response_bytes))
        self._next_id = 1
        self._lock = threading.Lock()

    def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
        payload = {"id": req_id, "method": str(method), "params": dict(params or {})}
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(str(self.socket_path))
            _send_json_line(sock, payload)
            raw = _readline_bounded(sock, self.max_response_bytes)
        finally:
            try:
                sock.close()
            except OSError:
                pass
        if not raw:
            raise AriaxServeError("Empty response from ariax-formers serve", code="empty_response")
        resp = json.loads(raw.decode("utf-8"))
        if not resp.get("ok"):
            err = resp.get("error") or {}
            raise AriaxServeError(
                str(err.get("message") or "Unknown serve error"),
                code=str(err.get("code") or "error"),
            )
        return resp.get("result")

    def ping(self) -> dict[str, Any]:
        return dict(self.request("ping"))

    def status(self) -> dict[str, Any]:
        return dict(self.request("status"))

    def predict(
        self,
        handler: str,
        payload: Any = None,
        *,
        model_key: str | None = None,
        load_args: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"handler": handler, "payload": payload}
        if model_key is not None:
            params["model_key"] = model_key
        if load_args is not None:
            params["load_args"] = dict(load_args)
        return dict(self.request("predict", params))

    def unload(self, model_key: str | None = None) -> dict[str, Any]:
        params = {} if model_key is None else {"model_key": model_key}
        return dict(self.request("unload", params))

    def shutdown(self) -> dict[str, Any]:
        return dict(self.request("shutdown"))


__all__ = [
    "AriaxServeClient",
    "AriaxServeDaemon",
    "AriaxServeError",
    "DEFAULT_IDLE_TIMEOUT_S",
    "HandlerSpec",
    "default_socket_path",
    "list_handlers",
    "register_handler",
    "unregister_handler",
]
