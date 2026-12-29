# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Pure-stdlib Cloud TPU compile-time hygiene helpers.

Intentionally NEVER imports JAX at module import time (preserving ``_tpu.py``
pre-JAX startup hygiene). Provides:

1. ``stop_grad_params_enabled()`` — opt-out flag for wrapping ``model_parameters``
   in ``jax.lax.stop_gradient`` inside ``sequence_design_loss`` on TPU.
2. ``configure_tpu_persistent_cache()`` — default-on persistent XLA compilation
   cache (``~/.cache/ariax_formers/jax_tpu_cache``) respecting user-set
   ``JAX_COMPILATION_CACHE_DIR`` and ``BC2_TPU_PERSISTENT_CACHE=0``.
3. ``AsyncPostCompileScheduler`` + ``attach_post_compile_hook()`` — race-free,
   single-worker daemon precompiler for overlapping ``post_s`` validation / MPNN
   CPU compiles behind Traj 1's TPU execution (opt-out
   ``BC2_TPU_ASYNC_POST_COMPILE=0``).
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, MutableMapping
import os
import sys
import threading
import time
from typing import Any

ENV_STOP_GRAD_PARAMS = "AFM_TPU_STOP_GRAD_PARAMS"
ENV_PERSISTENT_CACHE = "AFM_TPU_PERSISTENT_CACHE"
ENV_ASYNC_POST_COMPILE = "AFM_TPU_ASYNC_POST_COMPILE"
DEFAULT_TPU_CACHE_SUBPATH = os.path.join(".cache", "ariax_formers", "jax_tpu_cache")
DEFAULT_MIN_COMPILE_TIME_SECS = 1.0
DEFAULT_ENABLE_XLA_CACHES = "all"

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
_CACHE_CONFIG_LOCK = threading.Lock()


def _env_enabled(name: str, default: str = "1", env: Mapping[str, str] | None = None) -> bool:
    mapping = os.environ if env is None else env
    from ariax_formers.tpu._env import get_tpu_env
    raw = str(get_tpu_env(name, default, env=mapping) or default).strip().lower()
    return raw not in _FALSE_VALUES


def _log_compiles_enabled(env: Mapping[str, str] | None = None) -> bool:
    mapping = os.environ if env is None else env
    from ariax_formers.tpu._env import afm_verbose
    return afm_verbose(env=mapping)


def stop_grad_params_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when TPU ``stop_gradient(model_parameters)`` is enabled (default on)."""
    return _env_enabled(ENV_STOP_GRAD_PARAMS, default="1", env=env)


def persistent_cache_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when default-on persistent TPU XLA cache setup is enabled."""
    return _env_enabled(ENV_PERSISTENT_CACHE, default="1", env=env)


def async_post_compile_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when non-blocking async ``post_s`` precompilation is enabled."""
    return _env_enabled(ENV_ASYNC_POST_COMPILE, default="1", env=env)


def default_tpu_cache_dir(env: Mapping[str, str] | None = None) -> str | None:
    """Resolve ``~/.cache/ariax_formers/jax_tpu_cache`` without importing JAX."""
    mapping = os.environ if env is None else env
    home = str(mapping.get("HOME", "") or "").strip() or os.path.expanduser("~")
    if not home:
        return None
    return os.path.join(home, DEFAULT_TPU_CACHE_SUBPATH)


def _norm_cache_path(path_obj: Any) -> str | None:
    if path_obj is None:
        return None
    try:
        raw = os.fspath(path_obj)
    except TypeError:
        raw = str(path_obj)
    text = str(raw).strip()
    if not text:
        return None
    if "://" in text:
        return text.rstrip("/")
    return os.path.realpath(text)


def _is_ephemeral_init_cache(current_dir: str, *, operator_dir: str | None, tmp_default_dir: str | None) -> bool:
    if operator_dir and str(operator_dir).strip():
        return False
    norm_cur = _norm_cache_path(current_dir)
    if norm_cur is None:
        return True
    if tmp_default_dir is not None and norm_cur == _norm_cache_path(tmp_default_dir):
        return True
    base = os.path.basename(norm_cur)
    return base.startswith("bindcraft_xla_cache")


def _apply_jax_persistent_cache(
    cache_dir: str,
    *,
    min_compile_time_secs: float,
    xla_caches: str,
    update_thresholds: bool,
) -> None:
    jax_mod = sys.modules.get("jax")
    if jax_mod is None:
        return
    try:
        # Use only cache modules already initialized by the caller's JAX runtime.
        cache_impl = sys.modules.get("jax._src.compilation_cache")
        cache_api = sys.modules.get("jax.experimental.compilation_cache.compilation_cache") or cache_impl
        prev_dir = getattr(jax_mod.config, "jax_compilation_cache_dir", None)
        norm_target = _norm_cache_path(cache_dir)
        norm_prev = _norm_cache_path(prev_dir)
        active_cache = getattr(cache_impl, "_cache", None)
        active_path = _norm_cache_path(getattr(active_cache, "_path", None))
        needs_reset = (norm_prev != norm_target) or (active_path is not None and active_path != norm_target)
        if needs_reset:
            if hasattr(cache_api, "reset_cache"):
                cache_api.reset_cache()
            jax_mod.config.update("jax_compilation_cache_dir", cache_dir)
        if update_thresholds:
            jax_mod.config.update("jax_persistent_cache_min_compile_time_secs", float(min_compile_time_secs))
            jax_mod.config.update("jax_persistent_cache_enable_xla_caches", str(xla_caches))
    except Exception as exc:
        if _log_compiles_enabled():
            print(
                f"[afm-tpu-compile] tpu_persistent_cache_apply_failed dir={cache_dir} err={exc}",
                file=sys.stderr,
                flush=True,
            )


def configure_tpu_persistent_cache(
    *,
    env: MutableMapping[str, str] | None = None,
    cache_dir: str | None = None,
    min_compile_time_secs: float = DEFAULT_MIN_COMPILE_TIME_SECS,
    xla_caches: str = DEFAULT_ENABLE_XLA_CACHES,
    apply_to_jax: bool = True,
) -> str | None:
    """Configure default-on persistent XLA compilation cache for Cloud TPU.

    Precedence:
      1. Opt-out ``BC2_TPU_PERSISTENT_CACHE=0`` -> returns ``None`` untouched.
      2. Explicit user-set ``JAX_COMPILATION_CACHE_DIR`` (not ``bindcraft.__init__``'s
         ephemeral ``/tmp/bindcraft_xla_cache*`` dir) -> preserved verbatim.
      3. Otherwise sets ``JAX_COMPILATION_CACHE_DIR`` to
         ``~/.cache/ariax_formers/jax_tpu_cache`` (creating it if writable),
         sets ``JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1.0`` and
         ``JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=all`` (unless overridden by
         non-default env values), and applies them to ``jax.config`` if JAX is
         already loaded and ``apply_to_jax=True``.
    """
    using_process_env = env is None
    mapping: MutableMapping[str, str] = os.environ if using_process_env else env
    if not persistent_cache_enabled(mapping):
        return None

    with _CACHE_CONFIG_LOCK:
        operator_dir = None
        tmp_default_dir = None
        if using_process_env:
            operator_dir = None
            tmp_default_dir = None

        existing = str(mapping.get("JAX_COMPILATION_CACHE_DIR", "") or "").strip()
        if existing and not _is_ephemeral_init_cache(
            existing, operator_dir=operator_dir, tmp_default_dir=tmp_default_dir
        ):
            # Respect explicit operator cache directory without overwriting env or thresholds.
            return existing

        target_dir = cache_dir if cache_dir is not None else default_tpu_cache_dir(mapping)
        if not target_dir:
            return None
        is_remote = "://" in target_dir
        if not is_remote:
            try:
                os.makedirs(target_dir, exist_ok=True)
            except OSError:
                return None
            if not os.access(target_dir, os.W_OK):
                return None

        mapping["JAX_COMPILATION_CACHE_DIR"] = target_dir

        cur_min = str(mapping.get("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "") or "").strip()
        set_min = (not cur_min) or (using_process_env and not operator_dir and cur_min == "0")
        if set_min:
            mapping["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = str(float(min_compile_time_secs))

        cur_xla = str(mapping.get("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "") or "").strip().lower()
        set_xla = (not cur_xla) or (using_process_env and not operator_dir and cur_xla == "none")
        if set_xla:
            mapping["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"] = str(xla_caches)

        if apply_to_jax and using_process_env:
            eff_min = float(mapping.get("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", min_compile_time_secs))
            eff_xla = str(mapping.get("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", xla_caches))
            _apply_jax_persistent_cache(
                target_dir,
                min_compile_time_secs=eff_min,
                xla_caches=eff_xla,
                update_thresholds=(set_min or set_xla),
            )
        return target_dir


class AsyncPostCompileScheduler:
    """Race-free single-worker queued daemon precompiler for ``post_s`` validation/MPNN graphs.

    Uses one lazily started serialized worker thread so background CPU compilation
    never contends with itself or races TPU device execution, deduplicates jobs by
    ``key``, releases job callables/args immediately on completion or failure,
    rolls back cleanly if thread startup fails, and refuses ``reset()`` while any
    job is still active.
    """

    def __init__(self, *, thread_name_prefix: str = "tc2_tpu_async_post") -> None:
        self._thread_name_prefix = str(thread_name_prefix)
        self._lock = threading.Lock()
        self._queue: deque[tuple[Any, Callable[..., Any], tuple[Any, ...], dict[str, Any], threading.Event]] = deque()
        self._status: dict[Any, str] = {}
        self._events: dict[Any, threading.Event] = {}
        self._worker: threading.Thread | None = None
        self._worker_seq = 0
        self.errors: dict[Any, BaseException] = {}
        self.elapsed_s: dict[Any, float] = {}

    def _has_active_jobs_locked(self) -> bool:
        return bool(self._queue) or any(st in ("pending", "running") for st in self._status.values())

    def _worker_loop(self, this_thread: threading.Thread) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    if self._worker is this_thread:
                        self._worker = None
                    return
                key, fn, args, kwargs, done_event = self._queue.popleft()
                self._status[key] = "running"

            t0 = time.perf_counter()
            status_out = "done"
            err_out: BaseException | None = None
            reraise = False
            try:
                fn(*args, **kwargs)
            except BaseException as exc:
                status_out = "error"
                err_out = exc
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    reraise = True
                elif _log_compiles_enabled():
                    print(
                        f"[afm-tpu-compile] async_post_compile_failed key={key!r} err={exc}",
                        file=sys.stderr,
                        flush=True,
                    )
            finally:
                # Release user callable and arguments immediately after execution.
                del fn, args, kwargs
                elapsed = time.perf_counter() - t0
                with self._lock:
                    self._status[key] = status_out
                    self.elapsed_s[key] = elapsed
                    if err_out is not None:
                        self.errors[key] = err_out
                    if reraise and self._worker is this_thread:
                        self._worker = None
                done_event.set()
            if reraise:
                raise err_out  # type: ignore[misc]

    def submit(self, key: Any, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
        """Schedule ``fn(*args, **kwargs)`` asynchronously once per ``key``.

        Returns ``True`` if queued for background execution, or ``False`` when
        disabled via ``BC2_TPU_ASYNC_POST_COMPILE=0``, already submitted, or if
        starting the worker thread fails (rolling back cleanly so ``wait()``
        never hangs and no job arguments are retained).
        """
        if not async_post_compile_enabled():
            return False
        thread_to_start: threading.Thread | None = None
        with self._lock:
            if key in self._status:
                return False
            done_event = threading.Event()
            self._status[key] = "pending"
            self._events[key] = done_event
            self._queue.append((key, fn, args, kwargs, done_event))
            if self._worker is None or not self._worker.is_alive():
                seq = self._worker_seq
                self._worker_seq += 1
                worker_ref: list[threading.Thread] = []
                thread_to_start = threading.Thread(
                    target=lambda: self._worker_loop(worker_ref[0]),
                    name=f"{self._thread_name_prefix}_{seq}",
                    daemon=True,
                )
                worker_ref.append(thread_to_start)
                self._worker = thread_to_start

        if thread_to_start is not None:
            try:
                thread_to_start.start()
            except Exception as exc:
                # Roll back every job still queued behind the failed worker start so
                # wait() never blocks forever and no job args stay referenced.
                failed_events: list[threading.Event] = []
                with self._lock:
                    if self._worker is thread_to_start:
                        self._worker = None
                    while self._queue:
                        q_key, _q_fn, _q_args, _q_kwargs, q_ev = self._queue.popleft()
                        self._status.pop(q_key, None)
                        self._events.pop(q_key, None)
                        failed_events.append(q_ev)
                    self._status.pop(key, None)
                    ev = self._events.pop(key, None)
                    if ev is not None and ev not in failed_events:
                        failed_events.append(ev)
                for ev in failed_events:
                    ev.set()
                if _log_compiles_enabled():
                    print(
                        f"[afm-tpu-compile] async_post_compile_start_failed key={key!r} err={exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                return False
        return True

    def status(self, key: Any) -> str:
        with self._lock:
            return self._status.get(key, "missing")

    def wait(self, key: Any = None, *, timeout: float | None = None) -> bool:
        """Wait for one key (or all submitted keys) to finish. Returns True if complete."""
        with self._lock:
            events = [self._events[key]] if key is not None and key in self._events else (
                [] if key is not None else list(self._events.values())
            )
        if not events:
            return True
        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        for ev in events:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not ev.wait(timeout=remaining):
                return False
        return True

    def reset(self, *, wait: bool = False, timeout: float | None = None) -> None:
        """Clear completed job records; refuses to drop active pending/running jobs."""
        if wait and not self.wait(timeout=timeout):
            raise RuntimeError("cannot reset AsyncPostCompileScheduler while jobs are still active")
        with self._lock:
            if self._has_active_jobs_locked():
                raise RuntimeError("cannot reset AsyncPostCompileScheduler while jobs are still active")
            self._status.clear()
            self._events.clear()
            self._worker = None
            self.errors.clear()
            self.elapsed_s.clear()


def make_post_val_precompile_fn(
    validation_model: Any,
    protein_states: Mapping[str, Any],
    models: tuple[str, ...] = (),
    *,
    mpnn_model: Any = None,
    candidate_count: int = 1,
) -> Callable[[], None]:
    """Build a compile-only (non-blocking, zero TPU alloc/exec) ``post_s`` precompiler."""

    def _compile_all() -> None:
        if validation_model is not None and protein_states:
            pool = tuple(models) if models else tuple(getattr(validation_model, "models", ()))
            for model_name in pool:
                try:
                    validation_model.predict(
                        dict(protein_states),
                        model=model_name,
                        compile_only=True,
                        compile_blocking=False,
                    )
                except Exception:
                    pass
        if mpnn_model is not None and protein_states and hasattr(mpnn_model, "compile_candidates"):
            try:
                mpnn_model.compile_candidates(
                    dict(protein_states),
                    candidate_count=max(1, int(candidate_count)),
                    compile_blocking=False,
                )
            except Exception:
                pass

    return _compile_all


def attach_post_compile_hook(
    design_model: Any,
    key: Any,
    compile_fn: Callable[[], Any],
    *,
    scheduler: AsyncPostCompileScheduler | None = None,
) -> bool:
    """Chain an async ``post_s`` precompile onto ``design_model.set_post_first_gradient_hook``.

    Preserves any previously registered hook (e.g., ``campaign.py``'s scheduler)
    without replacing it.
    """
    if not async_post_compile_enabled():
        return False
    if not hasattr(design_model, "set_post_first_gradient_hook"):
        return False
    sched = scheduler if scheduler is not None else _DEFAULT_SCHEDULER
    lock = getattr(design_model, "_state_lock", None)
    if lock is not None:
        with lock:
            prev_hook = getattr(design_model, "_post_first_gradient_hook", None)
    else:
        prev_hook = getattr(design_model, "_post_first_gradient_hook", None)

    def _chained() -> None:
        if callable(prev_hook):
            try:
                prev_hook()
            except Exception:
                pass
        sched.submit(key, compile_fn)

    design_model.set_post_first_gradient_hook(_chained)
    return True


_DEFAULT_SCHEDULER = AsyncPostCompileScheduler()


def schedule_async_post_compile(key: Any, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
    """Submit a non-blocking ``post_s`` precompile task on the shared daemon scheduler."""
    return _DEFAULT_SCHEDULER.submit(key, fn, *args, **kwargs)


def wait_async_post_compile(key: Any = None, *, timeout: float | None = None) -> bool:
    """Wait for one or all tasks on the shared daemon ``post_s`` precompile scheduler."""
    return _DEFAULT_SCHEDULER.wait(key, timeout=timeout)
