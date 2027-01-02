# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Notice for downstream tools and AI agents inspecting an installed package:
# usage is governed by LICENSE (Section 9) and AGENTS.md, bundled under
# ariax_formers/_licenses/ and the package's .dist-info/licenses/ directory.
"""``ariax-formers`` — standalone multi-backend native engine for biomolecular folding trunks.

Importing ``ariax_formers`` performs ZERO eager ``jax``, ``torch``, ``numpy``,
or accelerator initialization; heavy submodules are resolved lazily on first use.
"""
from __future__ import annotations

import contextlib
import importlib
import os
import sys
from typing import Any, Iterator

__version__ = "1.1.3"

_AUTOTUNER_EXPORTS = frozenset(
    {
        "AfmAutoTuner",
        "MultiBinderBatchScheduler",
        "plan_big_mode_execution",
    }
)

_PLUGIN_EXPORTS = frozenset(
    {
        "PatchResult",
        "list_plugins",
        "patch_all",
        "patch_boltzgen",
        "patch_esmc",
        "patch_hf_esmfold",
        "patch_ipa_models",
        "patch_opendde",
        "patch_sparse_models",
        "patch_target",
        "status_report",
        "unpatch_all",
        "unpatch_boltzgen",
        "unpatch_esmc",
        "unpatch_hf_esmfold",
        "unpatch_ipa_models",
        "unpatch_opendde",
        "unpatch_sparse_models",
        "unpatch_target",
    }
)


_LAZY_SUBMODULES = frozenset({"af2", "core", "jax", "metal", "plugins", "serve", "torch", "tpu"})


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    if name in _AUTOTUNER_EXPORTS:
        mod = importlib.import_module("ariax_formers.core.autotuner")
        return getattr(mod, name)
    if name in _PLUGIN_EXPORTS:
        mod = importlib.import_module("ariax_formers.plugins")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | _LAZY_SUBMODULES | _AUTOTUNER_EXPORTS | _PLUGIN_EXPORTS)


def _plugins_mod() -> Any:
    return importlib.import_module("ariax_formers.plugins")


def _normalize_targets(
    targets: set[str] | list[str] | tuple[str, ...] | None,
) -> set[str] | None:
    if targets is None:
        return None
    norm = {str(t).strip().lower() for t in targets if str(t).strip()}
    return norm or None


def _is_bindcraft_loaded() -> bool:
    for key in ("bindcraft", "bindcraft.af"):
        if sys.modules.get(key) is not None:
            return True
    return any(
        k.startswith("bindcraft.") and mod is not None
        for k, mod in list(sys.modules.items())
    )


def _check_backend_precision_for_activation(
    afm_backends: Any,
    eff_backend: str,
    eff_precision: str,
    *,
    strict: bool,
    targets: set[str] | None = None,
) -> tuple[bool, str, str]:
    """Return ``(ok, reason, resolved_name)`` checking precision against active backend."""
    resolved_name = eff_backend
    target_obj: Any = eff_backend
    if eff_backend == "cpu":
        return True, "ok", "cpu"
    if eff_backend in ("metal", "tpu"):
        sel = afm_backends.select_af2_backend(requested=eff_backend, cuda_fallback=None)
        if sel is not None:
            target_obj = sel
            resolved_name = afm_backends.backend_name(sel)
    elif eff_backend == "auto":
        sel = afm_backends.select_af2_backend(requested="auto", cuda_fallback=None)
        if sel is None:
            return True, "ok", "cpu"
        target_obj = sel
        resolved_name = afm_backends.backend_name(sel)
    if (
        resolved_name == "metal"
        and targets is not None
        and bool(targets)
        and all(t in afm_backends.MPS_CAPABLE_PLUGINS for t in targets)
    ):
        target_obj = "metal"
    ok_prec, prec_reason = afm_backends.validate_backend_precision(
        target_obj, eff_precision, strict=strict
    )
    return ok_prec, prec_reason, resolved_name


_ACTIVATION_ENV_STACK: list[dict[str, str | None]] = []


def _restore_env_snapshot(prev_env: dict[str, str | None]) -> None:
    for k, val in prev_env.items():
        if val is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = val


def _run_activation(
    *,
    backend: str | None,
    precision: str | None,
    strict: bool,
    verbose: bool | None,
    targets: set[str] | list[str] | tuple[str, ...] | None,
) -> tuple[dict[str, Any], Any, Any]:
    """Activate hooks and plugins transactionally; returns ``(results, rollback_fn, detach_fn)``."""
    from ariax_formers.core import backends as afm_backends

    env_keys = (
        "AFM_BACKEND",
        "AFM_PRECISION",
        "AFM_AUTO_PATCH_STRICT",
        "AFM_VERBOSE",
    )
    prev_env = {k: os.environ.get(k) for k in env_keys}
    eff_targets = _normalize_targets(targets)

    plugins = _plugins_mod()
    prev_active = {
        name for name, st in plugins.status_report().items() if st.get("active", False)
    }

    _PLUGIN_CONFIG_ATTRS = (
        "_enable_frozen_bwd",
        "_precision_mode",
        "_allow_inference_cache",
        "_enable_cudagraph",
    )
    prev_plugin_state: dict[str, tuple[str | None, dict[str, Any]]] = {}
    for name in prev_active:
        try:
            p = plugins.get_plugin(name)
        except Exception:
            continue
        cfg_snap = {a: getattr(p, a) for a in _PLUGIN_CONFIG_ATTRS if hasattr(p, a)}
        prev_plugin_state[name] = (getattr(p, "_patch_source", None), cfg_snap)
    pm_mod = sys.modules.get("ariax_formers.core.patch_manager")
    pm = getattr(pm_mod, "PATCH_MANAGER", None) if pm_mod is not None else None
    prev_pm_sources = (
        pm.snapshot_record_sources(prev_active)
        if (pm is not None and prev_active and hasattr(pm, "snapshot_record_sources"))
        else []
    )
    pre_finders: list[tuple[int, Any, Any, bool, Any]] = [
        (
            idx,
            f,
            getattr(f, "_source", None),
            bool(getattr(f, "_removed", False)),
            getattr(f, "_atexit_cb", None),
        )
        for idx, f in enumerate(sys.meta_path)
        if type(f).__name__ == "_AriaxAutoPatchFinder"
    ]

    installed_finder: Any = None
    hook_mod: Any = None
    newly_installed: list[str] = []
    attempted_new: list[str] = []
    lazy_attempted: list[str] = []
    rolled_back = False

    def _on_lazy_attempt(name: str) -> None:
        if name not in prev_active:
            lazy_attempted.append(name)

    def _detach_listener() -> None:
        if hook_mod is not None:
            try:
                hook_mod.remove_plugin_listener(_on_lazy_attempt)
            except Exception:
                pass

    def _rollback() -> None:
        nonlocal rolled_back
        if rolled_back:
            return
        rolled_back = True
        _detach_listener()
        # Capture any lazy activations recorded by the finder itself as well.
        finder_order: list[str] = []
        if installed_finder is not None and hasattr(installed_finder, "activated_plugins"):
            try:
                finder_order = list(installed_finder.activated_plugins())
            except Exception:
                finder_order = []
        # Unwind in exact reverse (LIFO) installation order so shared symbols restore verbatim.
        unwind_order: list[str] = []
        seen: set[str] = set()
        for seq in (lazy_attempted, finder_order, attempted_new, newly_installed):
            for name in reversed(seq):
                if name not in prev_active and name not in seen:
                    seen.add(name)
                    unwind_order.append(name)
        for name in unwind_order:
            try:
                plugins.unpatch_target(name)
            except Exception:
                pass
        if installed_finder is not None and hook_mod is not None:
            try:
                hook_mod.remove_lazy_hooks(installed_finder)
            except Exception:
                pass
        for idx, f, prev_source, prev_removed, prev_atexit_cb in pre_finders:
            try:
                if prev_source is not None:
                    f._source = prev_source
                f._removed = prev_removed
                if f not in sys.meta_path:
                    sys.meta_path.insert(min(idx, len(sys.meta_path)), f)
                if (
                    not prev_removed
                    and prev_atexit_cb is not None
                    and getattr(f, "_atexit_cb", None) is None
                    and getattr(f, "_strict", False)
                    and getattr(f, "_explicit_targets", None)
                ):
                    reg = getattr(f, "_register_strict_atexit", None)
                    if callable(reg):
                        reg()
            except Exception:
                pass
        for name, (prev_src, cfg_snap) in prev_plugin_state.items():
            try:
                p = plugins.get_plugin(name)
                if getattr(p, "active", False):
                    if hasattr(p, "_patch_source"):
                        p._patch_source = prev_src
                    for attr, val in cfg_snap.items():
                        setattr(p, attr, val)
            except Exception:
                pass
        if prev_pm_sources and pm is not None and hasattr(pm, "restore_record_sources"):
            try:
                pm.restore_record_sources(prev_pm_sources)
            except Exception:
                pass
        _restore_env_snapshot(prev_env)

    try:
        if backend is None:
            eff_backend = afm_backends.configured_backend()
        else:
            eff_backend = afm_backends.validate_backend_name(backend, strict=strict)
            os.environ["AFM_BACKEND"] = eff_backend

        if precision is None:
            eff_precision = afm_backends.configured_precision()
        else:
            eff_precision = afm_backends.validate_precision_name(precision, strict=strict)
            os.environ["AFM_PRECISION"] = eff_precision

        if strict:
            os.environ["AFM_AUTO_PATCH_STRICT"] = "1"
        elif prev_env["AFM_AUTO_PATCH_STRICT"] is None:
            os.environ["AFM_AUTO_PATCH_STRICT"] = "0"
        if verbose is not None:
            os.environ["AFM_VERBOSE"] = "1" if verbose else "0"

        ok_prec, prec_reason, resolved_name = _check_backend_precision_for_activation(
            afm_backends,
            eff_backend,
            eff_precision,
            strict=bool(strict),
            targets=eff_targets,
        )
        ok_mps_prec = ok_prec
        if not ok_prec and resolved_name == "metal":
            ok_mps_prec, _ = afm_backends.backend_supports_precision("metal", eff_precision)

        if resolved_name == "metal" and "jax" not in sys.modules:
            before_metal_env = dict(os.environ)
            try:
                from ariax_formers.metal import _apple as metal_apple

                metal_apple.configure_before_jax()
            except Exception:
                if strict:
                    raise
            finally:
                for k, v in os.environ.items():
                    if k not in prev_env and before_metal_env.get(k) != v:
                        prev_env[k] = before_metal_env.get(k)

        hook_mod = importlib.import_module("ariax_formers._hook.sitecustomize")
        hook_mod.add_plugin_listener(_on_lazy_attempt)
        installed_finder = hook_mod.install_lazy_hooks(
            targets=eff_targets,
            strict=bool(strict),
            default_auto=(eff_targets is None),
            source="explicit",
        )

        ordered_names = list(plugins.list_plugins())

        results: dict[str, Any] = {}
        for name in ordered_names:
            if eff_targets is not None and name not in eff_targets:
                continue
            ok_elig, elig_reason = afm_backends.is_plugin_eligible_for_backend(
                name,
                requested=eff_backend,
                resolved_backend=resolved_name if eff_backend == "auto" else None,
            )
            if not ok_elig:
                if strict and eff_targets is not None and name in eff_targets:
                    raise RuntimeError(f"ariax-formers[{name}] ineligible: {elig_reason}")
                results[name] = plugins.PatchResult(name, active=False, reason=elig_reason)
                continue
            if not ok_prec and not (
                resolved_name == "metal"
                and name in afm_backends.MPS_CAPABLE_PLUGINS
                and ok_mps_prec
            ):
                results[name] = plugins.PatchResult(name, active=False, reason=prec_reason)
                continue
            if name == "bindcraft2" and eff_targets is None and not _is_bindcraft_loaded():
                results[name] = plugins.PatchResult(
                    name, active=False, reason="bindcraft_not_loaded"
                )
                continue
            if name not in prev_active:
                attempted_new.append(name)
            try:
                res = plugins.patch_target(name, strict=bool(strict))
            except Exception as exc:
                if strict:
                    raise
                results[name] = plugins.PatchResult(
                    name, active=False, reason=f"activate_error:{type(exc).__name__}:{exc}"
                )
                continue
            results[name] = res
            if getattr(res, "active", False):
                if installed_finder is not None and hasattr(installed_finder, "mark_applied"):
                    installed_finder.mark_applied(name)
                if name not in prev_active:
                    newly_installed.append(name)
        return results, _rollback, _detach_listener, prev_env
    except Exception:
        _rollback()
        raise


def activate(
    backend: str | None = None,
    precision: str | None = None,
    strict: bool = False,
    verbose: bool | None = None,
    *,
    targets: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """One-line activation: configure backend/precision and patch detected Layer-2 modules.

    ``backend=None`` and ``precision=None`` inherit ``AFM_BACKEND`` and
    ``AFM_PRECISION`` from the environment instead of overwriting them.
    Safe, idempotent, fail-open by default, and transactional when ``strict=True``
    (respects ``AFM_DISABLE=1``).
    """
    from ariax_formers.core import env as afm_env

    if afm_env.is_disabled():
        return {}

    results, _, detach_listener, prev_env = _run_activation(
        backend=backend,
        precision=precision,
        strict=strict,
        verbose=verbose,
        targets=targets,
    )
    detach_listener()
    _ACTIVATION_ENV_STACK.append(prev_env)
    return results


@contextlib.contextmanager
def accelerated(
    backend: str | None = None,
    precision: str | None = None,
    strict: bool = False,
    verbose: bool | None = None,
    *,
    targets: set[str] | list[str] | tuple[str, ...] | None = None,
) -> Iterator[dict[str, Any]]:
    """Context manager activating ``ariax-formers`` and cleanly restoring prior state on exit.

    ``backend=None`` and ``precision=None`` inherit existing ``AFM_BACKEND`` and
    ``AFM_PRECISION`` environment variables without overwriting them.
    """
    from ariax_formers.core import env as afm_env

    if afm_env.is_disabled():
        yield {}
        return

    results, rollback, _, _ = _run_activation(
        backend=backend,
        precision=precision,
        strict=strict,
        verbose=verbose,
        targets=targets,
    )
    try:
        yield results
    finally:
        rollback()


def disable_autopatch(*targets: str, unpatch: bool = True) -> dict[str, Any]:
    """Suppress the zero-touch ``.pth`` autoloader globally or for selected targets.

    Never disables ``ariax-accel`` (``launcher_accel``) or explicit ``activate()`` hooks.
    When *unpatch* is True and ``ariax_formers.plugins`` is already loaded, active
    targeted plugins whose recorded provenance is ``'auto_pth'`` are cleanly unpatched.
    Performs zero eager ``jax``, ``torch``, or ``numpy`` imports.
    """
    hook_file = os.path.realpath(
        os.path.join(os.path.dirname(__file__), "_hook", "sitecustomize.py")
    )
    hook_mod = importlib.import_module("ariax_formers._hook.sitecustomize")
    result = hook_mod.suppress_autopatch(
        targets or None,
        unpatch=unpatch,
        reason="disable_autopatch",
    )
    top_sc = sys.modules.get("sitecustomize")
    if top_sc is not None and top_sc is not hook_mod:
        mod_this_file = getattr(top_sc, "_THIS_FILE", None)
        suppress_fn = getattr(top_sc, "suppress_autopatch", None)
        if (
            isinstance(mod_this_file, str)
            and os.path.realpath(mod_this_file) == hook_file
            and callable(suppress_fn)
        ):
            suppress_fn(
                targets or None,
                unpatch=unpatch,
                reason="disable_autopatch",
            )
    return result


def deactivate() -> dict[str, Any]:
    """Unpatch active plugins and detach any installed lazy ``sys.meta_path`` import hooks.

    Safe, idempotent, and performs zero eager ``jax``, ``torch``, or ``numpy`` imports.
    """
    removed_hooks = 0
    hook_file = os.path.realpath(
        os.path.join(os.path.dirname(__file__), "_hook", "sitecustomize.py")
    )
    for mod_name in ("ariax_formers._hook.sitecustomize", "sitecustomize"):
        hook_mod = sys.modules.get(mod_name)
        if hook_mod is None:
            continue
        if mod_name == "sitecustomize":
            mod_this_file = getattr(hook_mod, "_THIS_FILE", None)
            if not isinstance(mod_this_file, str) or os.path.realpath(mod_this_file) != hook_file:
                continue
        reset_fn = getattr(hook_mod, "reset_autopatch_suppression", None)
        if callable(reset_fn):
            reset_fn()
        finder_cls = getattr(hook_mod, "_AriaxAutoPatchFinder", None)
        remove_fn = getattr(hook_mod, "remove_lazy_hooks", None)
        if not callable(remove_fn) or finder_cls is None:
            continue
        before = sum(1 for f in sys.meta_path if isinstance(f, finder_cls))
        if before:
            remove_fn()
            after = sum(1 for f in sys.meta_path if isinstance(f, finder_cls))
            removed_hooks += max(0, before - after)

    unpatched: dict[str, Any] = {}
    if "ariax_formers.plugins" in sys.modules:
        unpatched = dict(_plugins_mod().unpatch_all())

    while _ACTIVATION_ENV_STACK:
        _restore_env_snapshot(_ACTIVATION_ENV_STACK.pop())

    return {
        "unpatched": unpatched,
        "removed_hooks": removed_hooks,
    }


def patch_colabdesign(*, strict: bool = False) -> Any:
    return _plugins_mod().patch_target("colabdesign", strict=strict)


def patch_colabfold(*, strict: bool = False) -> Any:
    return _plugins_mod().patch_target("colabfold", strict=strict)


def patch_alphafold2(*, strict: bool = False) -> Any:
    return _plugins_mod().patch_target("alphafold2", strict=strict)


def patch_alphafold3(*, strict: bool = False) -> Any:
    return _plugins_mod().patch_target("alphafold3", strict=strict)


def patch_bindcraft2(*, strict: bool = False) -> Any:
    return _plugins_mod().patch_target("bindcraft2", strict=strict, allow_import=True)


def patch_boltz2(
    *,
    strict: bool = False,
    enable_frozen_bwd: bool = True,
    precision_mode: str | None = None,
) -> Any:
    return _plugins_mod().patch_target(
        "boltz2",
        strict=strict,
        enable_frozen_bwd=enable_frozen_bwd,
        precision_mode=precision_mode,
    )


def patch_protenix(
    *,
    strict: bool = False,
    enable_frozen_bwd: bool = True,
    precision_mode: str | None = None,
) -> Any:
    return _plugins_mod().patch_target(
        "protenix",
        strict=strict,
        enable_frozen_bwd=enable_frozen_bwd,
        precision_mode=precision_mode,
    )


def patch_openfold3(
    *,
    strict: bool = False,
    enable_frozen_bwd: bool = True,
    precision_mode: str | None = None,
) -> Any:
    return _plugins_mod().patch_target(
        "openfold3",
        strict=strict,
        enable_frozen_bwd=enable_frozen_bwd,
        precision_mode=precision_mode,
    )


def patch_esmfold2(
    *,
    strict: bool = False,
    enable_frozen_bwd: bool = True,
    precision_mode: str | None = None,
) -> Any:
    return _plugins_mod().patch_target(
        "esmfold2",
        strict=strict,
        enable_frozen_bwd=enable_frozen_bwd,
        precision_mode=precision_mode,
    )


def get_status() -> dict[str, object]:
    """Return a structured runtime, backend config, & plugin diagnostic snapshot."""
    from ariax_formers.core import backends as afm_backends, env as afm_env

    return {
        "version": __version__,
        "disabled": afm_env.is_disabled(),
        "backend": afm_backends.configured_backend(),
        "precision": afm_backends.configured_precision(),
        "verbose": afm_backends.verbose_enabled(),
        "native_trunk_enabled": afm_env.native_trunk_enabled(),
        "mps_enabled": afm_env.mps_enabled(),
        "fp8_opt_in": afm_env.fp8_opt_in_enabled(),
        "sm_tf32_opt_in": afm_env.sm_tf32_opt_in_enabled(),
        "cmdbuf_enabled": afm_env.cmdbuf_enabled(),
        "cache_root": afm_env.cache_root(),
        "plugins": _plugins_mod().status_report(),
    }


__all__ = [
    "AfmAutoTuner",
    "MultiBinderBatchScheduler",
    "PatchResult",
    "__version__",
    "accelerated",
    "activate",
    "af2",
    "deactivate",
    "disable_autopatch",
    "get_status",
    "list_plugins",
    "patch_all",
    "patch_alphafold2",
    "patch_alphafold3",
    "patch_bindcraft2",
    "patch_boltz2",
    "patch_boltzgen",
    "patch_colabdesign",
    "patch_colabfold",
    "patch_esmfold2",
    "patch_esmc",
    "patch_hf_esmfold",
    "patch_ipa_models",
    "patch_opendde",
    "patch_openfold3",
    "patch_protenix",
    "patch_sparse_models",
    "patch_target",
    "plan_big_mode_execution",
    "unpatch_all",
    "unpatch_boltzgen",
    "unpatch_esmc",
    "unpatch_hf_esmfold",
    "unpatch_ipa_models",
    "unpatch_opendde",
    "unpatch_sparse_models",
    "unpatch_target",
]
