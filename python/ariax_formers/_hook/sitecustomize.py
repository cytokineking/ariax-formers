# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Zero-patch ``sitecustomize.py`` & ``.pth`` lazy import hook for ``ariax-formers``.

Design invariants:
  1. Never swallow an existing environment's ``sitecustomize.py`` — chain-load
     the next ``sitecustomize`` further down ``sys.path`` first (only when
     loaded as top-level ``sitecustomize``).
  2. ZERO eager ``import jax``, ``import torch``, ``import numpy``, or
     ``import ariax_formers.plugins`` during hook registration (``< 15 ms``).
     Built-in trigger mappings are pure-stdlib static tables and plugins are
     imported ONLY after an actual target module finishes loading.
  3. Respect ``AFM_DISABLE=1`` immediately with zero side effects.
  4. Map each trigger module to an ordered list of candidate plugins (preventing
     overlapping triggers like ``alphafold.model.modules_multimer`` from
     overwriting each other) and mark a plugin applied ONLY when
     ``PatchResult.active`` is ``True``.
"""
from __future__ import annotations

import atexit
import os
import sys
from typing import Any

_THIS_FILE = os.path.realpath(__file__)
_THIS_DIR = os.path.dirname(_THIS_FILE)

_TRUTHY = frozenset({"1", "true", "yes", "on"})

# Pure-stdlib priority-ordered mirror of ariax_formers.plugins.ordered_trigger_map()
# for default Layer-2 neural-network module plugins ONLY.
# Keeping this table static guarantees zero plugin/numpy/jax/torch imports in .pth startup.
_STATIC_TRIGGER_NAMES: dict[str, tuple[str, ...]] = {
    "ImmuneBuilder.util": ("ipa_models",),
    "LigandMPNN.model_utils": ("mpnn",),
    "alphafold.model.modules": ("colabfold", "alphafold2"),
    "alphafold.model.modules_multimer": ("colabfold", "alphafold2"),
    "alphafold3.model.network.diffusion_transformer": ("alphafold3",),
    "alphafold3.model.network.evoformer": ("alphafold3",),
    "alphafold3.model.network.modules": ("alphafold3",),
    "antifold.models.attention": ("sparse_models",),
    "bindcraft.af.alphafold.model.modules_multimer": ("bindcraft2",),
    "bioemu.denoiser": ("ipa_models",),
    "bioemu2.model.bioemu2": ("bioemu2",),
    "bioemu2.model.denoiser": ("bioemu2",),
    "bioemu2.model.dual_stream": ("bioemu2",),
    "bioemu2.model.msa": ("bioemu2",),
    "bioemu2.model.pairmixer": ("bioemu2",),
    "boltz.model.layers.pairformer": ("boltz2",),
    "boltz.model.loss.diffusionv2": ("boltz2",),
    "boltz.model.modules.affinity": ("boltz2",),
    "boltz.model.modules.diffusionv2": ("boltz2",),
    "boltz.model.modules.encoders": ("boltz2",),
    "boltz.model.modules.encodersv2": ("boltz2",),
    "boltz.model.modules.transformers": ("boltz2",),
    "boltz.model.modules.transformersv2": ("boltz2",),
    "boltz.model.modules.trunk": ("boltz2",),
    "boltz.model.modules.trunkv2": ("boltz2",),
    "boltzgen.model.layers.miniformer": ("boltzgen",),
    "boltzgen.model.layers.pairformer": ("boltzgen",),
    "boltzgen.model.layers.transition": ("boltzgen",),
    "boltzgen.model.layers.triangular": ("boltzgen",),
    "boltzgen.model.loss.diffusion": ("boltzgen",),
    "boltzgen.model.modules.encoders": ("boltzgen",),
    "boltzgen.model.modules.transformers": ("boltzgen",),
    "chai_lab.model.chai1": ("chai1_eager",),
    "chai_lab.models.diffusion": ("chai1_eager",),
    "chai_lab.models.esm": ("chai1_eager",),
    "chai_lab.models.trunk": ("chai1_eager",),
    "colabdesign.af.alphafold.model.modules": ("colabdesign",),
    "colabdesign.af.alphafold.model.modules_multimer": ("colabdesign",),
    "colabfold.alphafold.models": ("colabfold",),
    "esm.layers.transformer_stack": ("esmc",),
    "esm.model.esm2": ("esmc",),
    "esm.models.esm3": ("esmc",),
    "esm.models.esmc.layers": ("esmc",),
    "esm.models.esmfold2": ("esmfold2",),
    "esm.models.esmfold2.layers": ("esmfold2",),
    "esmfold2.model.trunk": ("esmfold2",),
    "frame2seq.models.ipa": ("ipa_models",),
    "genie.model.modules.invariant_point_attention": ("ipa_models",),
    "igfold.model.components.invariant_point_attention": ("ipa_models",),
    "mol1.model.pairformer": ("mol1",),
    "mol1.model.trunk": ("mol1",),
    "molence.model.mol1": ("mol1",),
    "openfold.model.structure_module": ("ipa_models",),
    "openfold3.core.model.heads.diffusion_transformer": ("openfold3",),
    "openfold3.core.model.latent.msa": ("openfold3",),
    "openfold3.core.model.latent.msa_module": ("openfold3",),
    "openfold3.core.model.latent.pairformer": ("openfold3",),
    "openfold3.core.model.layers.diffusion_transformer": ("openfold3",),
    "openfold3.core.model.layers.msa": ("openfold3",),
    "openfold3.core.model.layers.pairformer": ("openfold3",),
    "openfold3.core.model.structure.diffusion_transformer": ("openfold3",),
    "opendde.model.modules.diffusion": ("opendde",),
    "opendde.model.modules.pairformer": ("opendde",),
    "opendde.model.modules.transformer": ("opendde",),
    "opendde.model.opendde": ("opendde",),
    "opendde.model.utils": ("opendde",),
    "promera.model.transformers": ("promera2",),
    "promera.models.attention": ("sparse_models",),
    "promera2.model.atom_attention": ("promera2",),
    "promera2.model.pairformer": ("promera2",),
    "promera2.model.promera2": ("promera2",),
    "promera2.model.transformers": ("promera2",),
    "proteina.models.attention": ("sparse_models",),
    "proteina.models.proteina": ("rfd4_proteina",),
    "proteina.models.transformer": ("rfd4_proteina",),
    "proteina_complexa.models.transformer": ("rfd4_proteina",),
    "protein_mpnn_utils": ("mpnn",),
    "protenix.model.modules.diffusion": ("protenix",),
    "protenix.model.modules.msa": ("protenix",),
    "protenix.model.modules.pairformer": ("protenix",),
    "protenix.model.modules.transformer": ("protenix",),
    "protenix.model.utils": ("protenix",),
    "rf3.model.RF3": ("rf3_rfd3",),
    "rf3.model.layers.af3_diffusion_transformer": ("rf3_rfd3",),
    "rf3.model.layers.diffusion_module": ("rf3_rfd3",),
    "rf3.model.layers.pairformer_layers": ("rf3_rfd3",),
    "rf3.model.rf3": ("rf3_rfd3",),
    "rf3.models.attention": ("sparse_models",),
    "rfd3.model.RFD3": ("rf3_rfd3",),
    "rfd3.model.layers.af3_diffusion_transformer": ("rf3_rfd3",),
    "rfd3.model.layers.diffusion_module": ("rf3_rfd3",),
    "rfd3.model.layers.pairformer_layers": ("rf3_rfd3",),
    "rfd3.model.rfd3": ("rf3_rfd3",),
    "rfd3.models.attention": ("sparse_models",),
    "rfd3na.model.rfd3na": ("rf3_rfd3",),
    "rfd4.model.dit": ("rfd4_proteina",),
    "rfd4.model.trunk": ("rfd4_proteina",),
    "rfproteina.nn.local_latents_transformer": ("rfd4_proteina",),
    "rfdiffusion.Attention_module": ("ipa_models",),
    "rfdiffusion.SE3_network": ("ipa_models",),
    "transformers.models.esm.modeling_esm": ("esmc",),
    "transformers.models.esm.modeling_esmfold": ("hf_esmfold", "esmfold2"),
    "transformers.models.esmc.modeling_esmc": ("esmc",),
    "transformers.models.esmfold2.generation_esmfold2": ("esmfold2",),
    "transformers.models.esmfold2.modeling_esmfold2": ("esmfold2",),
    "transformers.models.esmfold2.modeling_esmfold2_common": ("esmfold2",),
}

_KNOWN_BUILTINS = frozenset(
    name for names in _STATIC_TRIGGER_NAMES.values() for name in names
)


def _is_env_truthy(var: str) -> bool:
    return os.environ.get(var, "").strip().lower() in _TRUTHY


def _package_uses_explicit_api(fullname: str) -> bool:
    """Return True if *fullname*'s loaded root package declares ``__ariax_formers_explicit_api__``."""
    root_name = fullname.split(".", 1)[0]
    root = sys.modules.get(root_name)
    if root is not None and bool(getattr(root, "__ariax_formers_explicit_api__", False)):
        return True
    mod = sys.modules.get(fullname)
    return mod is not None and bool(getattr(mod, "__ariax_formers_explicit_api__", False))


def _metaljax_spec_present() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("metaljax") is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _maybe_configure_metal_before_jax(*, strict: bool = False, allow_auto: bool = False) -> None:
    """Run stdlib-only Metal pre-JAX setup when explicitly requested or loading an AF2/JAX target."""
    if _is_env_truthy("AFM_DISABLE") or "jax" in sys.modules:
        return
    req = os.environ.get("AFM_BACKEND", "auto").strip().lower() or "auto"
    should_run = req == "metal"
    if not should_run and allow_auto and req == "auto":
        import platform

        should_run = (
            sys.platform == "darwin"
            and platform.machine().lower() in ("arm64", "aarch64")
            and _metaljax_spec_present()
        )
    if not should_run:
        return
    try:
        from ariax_formers.metal import _apple as metal_apple

        metal_apple.configure_before_jax()
    except Exception:
        if strict:
            raise


def _check_precision_for_backend(
    afm_backends: Any,
    req_backend: str,
    *,
    strict: bool,
) -> tuple[bool, str | None]:
    """Validate ``AFM_PRECISION`` for explicit and ``auto``-resolved non-CUDA backends."""
    eff_precision = afm_backends.configured_precision()
    target_obj: Any = None
    resolved_name: str | None = None
    if req_backend in ("metal", "tpu"):
        sel = afm_backends.select_af2_backend(requested=req_backend, cuda_fallback=None)
        target_obj = sel if sel is not None else req_backend
        resolved_name = afm_backends.backend_name(sel) if sel is not None else req_backend
    elif req_backend == "auto":
        sel = afm_backends.select_af2_backend(requested="auto", cuda_fallback=None)
        if sel is None:
            return True, "cpu"
        target_obj = sel
        resolved_name = afm_backends.backend_name(sel)
    else:
        return True, req_backend
    ok_prec, _ = afm_backends.validate_backend_precision(
        target_obj, eff_precision, strict=strict
    )
    return ok_prec, resolved_name


def _chain_other_sitecustomize() -> None:
    """Execute any pre-existing ``sitecustomize.py`` located elsewhere on ``sys.path``."""
    import importlib.machinery
    import importlib.util

    remaining_paths = []
    for entry in sys.path:
        try:
            if os.path.realpath(entry) == _THIS_DIR:
                continue
        except OSError:
            pass
        remaining_paths.append(entry)

    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", remaining_paths)
    if spec is None or spec.origin is None or spec.loader is None:
        return
    try:
        if os.path.realpath(spec.origin) == _THIS_FILE:
            return
    except OSError:
        pass
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)


def _resolve_triggers(
    targets: set[str] | None,
) -> dict[str, list[tuple[str, Any | None]]]:
    """Build trigger map purely from stdlib tables when possible (zero heavy imports)."""
    if targets is None or targets.issubset(_KNOWN_BUILTINS):
        out: dict[str, list[tuple[str, Any | None]]] = {}
        for mod_name, names in _STATIC_TRIGGER_NAMES.items():
            filtered = [n for n in names if targets is None or n in targets]
            if filtered:
                out[mod_name] = [(n, None) for n in filtered]
        return out
    from ariax_formers.plugins import ordered_trigger_map

    return ordered_trigger_map(targets=targets)


class _PostImportLoader:
    """Wraps a real module loader and fires an idempotent callback after ``exec_module``."""

    def __init__(
        self,
        inner: Any,
        callback,
        *,
        on_exec_enter=None,
        on_exec_exit=None,
    ) -> None:
        self._inner = inner
        self._callback = callback
        self._on_exec_enter = on_exec_enter
        self._on_exec_exit = on_exec_exit

    def create_module(self, spec):
        if hasattr(self._inner, "create_module"):
            return self._inner.create_module(spec)
        return None

    def exec_module(self, module) -> None:
        fullname = module.__name__
        entered = True
        if self._on_exec_enter is not None:
            entered = bool(self._on_exec_enter(fullname))
        try:
            self._inner.exec_module(module)
            if entered:
                self._callback(fullname)
        finally:
            if entered and self._on_exec_exit is not None:
                self._on_exec_exit(fullname)

    def is_package(self, fullname: str) -> bool:
        fn = getattr(self._inner, "is_package", None)
        if fn is None:
            raise ImportError(f"loader for {fullname!r} does not implement is_package")
        return bool(fn(fullname))

    def get_source(self, fullname: str) -> str | None:
        fn = getattr(self._inner, "get_source", None)
        if fn is None:
            return None
        return fn(fullname)

    def get_code(self, fullname: str) -> Any:
        fn = getattr(self._inner, "get_code", None)
        if fn is None:
            return None
        return fn(fullname)

    def __getattr__(self, name: str) -> Any:
        inner = object.__getattribute__(self, "_inner")
        return getattr(inner, name)

    def __dir__(self) -> list[str]:
        inner = object.__getattribute__(self, "_inner")
        return sorted(set(super().__dir__()) | set(dir(inner)))


_SESSION_LISTENERS: list[Any] = []
_SESSION_LISTENERS_LOCK: Any | None = None
_VERBOSE_ATEXIT_REGISTERED: bool = False


def _emit_verbose_dispatch_summary() -> None:
    """Emit a concise one-line dispatch/decline summary when ``AFM_VERBOSE=1``."""
    if _is_env_truthy("AFM_DISABLE"):
        return
    contract_mod = sys.modules.get("ariax_formers.core.contract")
    if contract_mod is None:
        return
    getter = getattr(contract_mod, "get_dispatch_stats", None)
    if not callable(getter):
        return
    try:
        stats = getter()
    except Exception:
        return
    total_disp = int(stats.get("total_dispatches", 0) or 0)
    total_decl = int(stats.get("total_declines", 0) or 0)
    if total_disp == 0 and total_decl == 0:
        return
    by_plugin = stats.get("by_plugin") or {}
    parts = [
        f"{pname}={int(p.get('total_dispatches', 0))}/{int(p.get('total_declines', 0))}"
        for pname, p in sorted(by_plugin.items())
    ]
    detail = f" [{', '.join(parts)}]" if parts else ""
    try:
        sys.stderr.write(
            f"[ariax-formers] Dispatch summary: {total_disp} dispatched, {total_decl} declined{detail}\n"
        )
        sys.stderr.flush()
    except Exception:
        pass


def _register_verbose_atexit_if_enabled() -> None:
    global _VERBOSE_ATEXIT_REGISTERED
    if _VERBOSE_ATEXIT_REGISTERED or not _is_env_truthy("AFM_VERBOSE"):
        return
    _VERBOSE_ATEXIT_REGISTERED = True
    atexit.register(_emit_verbose_dispatch_summary)


def _get_listeners_lock() -> Any:
    global _SESSION_LISTENERS_LOCK
    if _SESSION_LISTENERS_LOCK is None:
        import threading

        _SESSION_LISTENERS_LOCK = threading.RLock()
    return _SESSION_LISTENERS_LOCK


def add_plugin_listener(callback: Any) -> None:
    """Register a callback notified with plugin name before lazy ``patch()`` runs."""
    with _get_listeners_lock():
        if callback not in _SESSION_LISTENERS:
            _SESSION_LISTENERS.append(callback)


def remove_plugin_listener(callback: Any) -> None:
    """Unregister a previously registered lazy-patch session listener."""
    with _get_listeners_lock():
        _SESSION_LISTENERS[:] = [cb for cb in _SESSION_LISTENERS if cb is not callback]


def _notify_plugin_listeners(name: str) -> None:
    with _get_listeners_lock():
        listeners = list(_SESSION_LISTENERS)
    for cb in listeners:
        try:
            cb(name)
        except Exception:
            pass


class _AriaxAutoPatchFinder:
    """Non-intrusive ``sys.meta_path`` hook with lazy plugin resolution."""

    def __init__(
        self,
        triggers: dict[str, list[tuple[str, Any | None]]],
        strict: bool,
        explicit_targets: frozenset[str] | None = None,
    ) -> None:
        self._triggers = triggers
        self._strict = strict
        self._explicit_targets = explicit_targets
        self._lock: Any | None = None
        self._finding: set[str] = set()
        self._exec_in_progress: set[str] = set()
        self._installing_plugins: set[str] = set()
        self._applied: set[str] = set()
        self._applied_triggers: set[tuple[str, str]] = set()
        self._session_order: list[str] = []
        self._plugins_mod: Any | None = None
        self._removed: bool = False
        self._metal_prejax_done: bool = False
        self._atexit_cb: Any | None = None
        self._orig_sys_exit: Any | None = None
        self._wrapped_sys_exit: Any | None = None
        self._orig_excepthook: Any | None = None
        self._wrapped_excepthook: Any | None = None
        self._exit_failed: bool = False
        if self._strict and self._explicit_targets:
            self._register_strict_atexit()

    def _register_strict_atexit(self) -> None:
        orig_exit = sys.exit
        orig_excepthook = sys.excepthook

        def _is_nonzero_exit(code: Any) -> bool:
            if code is None:
                return False
            if isinstance(code, bool):
                return bool(code)
            if isinstance(code, int):
                return code != 0
            return True

        def _tracked_exit(code: Any = None) -> Any:
            if _is_nonzero_exit(code):
                self._exit_failed = True
            return orig_exit(code)

        def _tracked_excepthook(exc_type: Any, exc_value: Any, tb: Any) -> Any:
            if exc_type is not SystemExit:
                self._exit_failed = True
            elif _is_nonzero_exit(getattr(exc_value, "code", None)):
                self._exit_failed = True
            return orig_excepthook(exc_type, exc_value, tb)

        self._orig_sys_exit = orig_exit
        self._wrapped_sys_exit = _tracked_exit
        sys.exit = _tracked_exit
        self._orig_excepthook = orig_excepthook
        self._wrapped_excepthook = _tracked_excepthook
        sys.excepthook = _tracked_excepthook

        def _verify_activated_on_exit() -> None:
            if self._removed or _is_env_truthy("AFM_DISABLE"):
                return
            if self._exit_failed:
                return
            assert self._explicit_targets is not None
            with self._get_lock():
                activated = set(self._applied)
            missing_targets = sorted(self._explicit_targets - activated)
            if not missing_targets:
                return
            missing = ", ".join(missing_targets)
            sys.stderr.write(
                f"ariax-formers --strict: requested target(s) did not activate: {missing}\n"
            )
            try:
                sys.stdout.flush()
            except Exception:
                pass
            try:
                sys.stderr.flush()
            except Exception:
                pass
            os._exit(2)

        self._atexit_cb = _verify_activated_on_exit
        atexit.register(_verify_activated_on_exit)

    def _unregister_atexit(self) -> None:
        self._removed = True
        if self._wrapped_sys_exit is not None and sys.exit is self._wrapped_sys_exit:
            sys.exit = self._orig_sys_exit
        self._orig_sys_exit = None
        self._wrapped_sys_exit = None
        if self._wrapped_excepthook is not None and sys.excepthook is self._wrapped_excepthook:
            sys.excepthook = self._orig_excepthook
        self._orig_excepthook = None
        self._wrapped_excepthook = None
        cb = self._atexit_cb
        if cb is not None:
            self._atexit_cb = None
            try:
                atexit.unregister(cb)
            except Exception:
                pass

    def activated_plugins(self) -> list[str]:
        """Return plugins attempted or activated lazily by this finder in order."""
        with self._get_lock():
            return list(self._session_order)

    def _get_lock(self) -> Any:
        if self._lock is None:
            import threading

            self._lock = threading.RLock()
        return self._lock

    def _get_plugin(self, name: str, plugin_obj: Any | None) -> Any | None:
        if plugin_obj is not None:
            return plugin_obj
        if self._plugins_mod is None:
            import importlib

            self._plugins_mod = importlib.import_module("ariax_formers.plugins")
        return self._plugins_mod.get_plugin(name)

    def _on_exec_enter(self, fullname: str) -> bool:
        with self._get_lock():
            if fullname in self._exec_in_progress:
                return False
            self._exec_in_progress.add(fullname)
            return True

    def _on_exec_exit(self, fullname: str) -> None:
        with self._get_lock():
            self._exec_in_progress.discard(fullname)

    def _on_loaded(self, fullname: str) -> None:
        if self._removed or _is_env_truthy("AFM_DISABLE"):
            return
        if _package_uses_explicit_api(fullname):
            return
        candidates = self._triggers.get(fullname)
        if not candidates:
            return
        eff_strict = bool(self._strict or _is_env_truthy("AFM_AUTO_PATCH_STRICT"))
        from ariax_formers.core import backends as afm_backends

        req_backend = afm_backends.configured_backend()
        if req_backend in ("auto", "metal") and any(
            name not in afm_backends.CUDA_ONLY_PLUGINS for name, _ in candidates
        ):
            _maybe_configure_metal_before_jax(strict=eff_strict, allow_auto=True)
        ok_prec, resolved_name = _check_precision_for_backend(
            afm_backends, req_backend, strict=eff_strict
        )
        lock = self._get_lock()
        for name, plugin_obj in candidates:
            ok_elig, _ = afm_backends.is_plugin_eligible_for_backend(
                name,
                requested=req_backend,
                resolved_backend=resolved_name if req_backend == "auto" else None,
            )
            if not ok_elig:
                continue
            if not ok_prec:
                continue
            trigger_key = (fullname, name)
            with lock:
                if trigger_key in self._applied_triggers:
                    continue
                if name in self._installing_plugins:
                    continue
                self._installing_plugins.add(name)
            try:
                plugin = self._get_plugin(name, plugin_obj)
                if plugin is None:
                    continue
                was_active = bool(getattr(plugin, "active", False))
                if not was_active:
                    with lock:
                        self._session_order.append(name)
                    _notify_plugin_listeners(name)
                res = plugin.patch(strict=eff_strict)
            except Exception:
                if eff_strict:
                    raise
                continue
            finally:
                with lock:
                    self._installing_plugins.discard(name)
            if getattr(res, "active", False):
                with lock:
                    self._applied.add(name)
                    self._applied_triggers.add(trigger_key)

    def _is_strictly_cuda_only_targets(self) -> bool:
        if not self._explicit_targets:
            return False
        try:
            from ariax_formers.core import backends as afm_backends

            return all(t in afm_backends.CUDA_ONLY_PLUGINS for t in self._explicit_targets)
        except Exception:
            return False

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target=None,
    ):
        if (
            fullname == "jax"
            and sys.platform == "darwin"
            and not self._removed
            and not self._metal_prejax_done
            and not _is_env_truthy("AFM_DISABLE")
        ):
            self._metal_prejax_done = True
            if not self._is_strictly_cuda_only_targets():
                _maybe_configure_metal_before_jax(
                    strict=bool(self._strict or _is_env_truthy("AFM_AUTO_PATCH_STRICT")),
                    allow_auto=True,
                )
            return None
        if self._removed or fullname not in self._triggers:
            return None
        if _is_env_truthy("AFM_DISABLE"):
            return None
        if _package_uses_explicit_api(fullname):
            return None
        lock = self._get_lock()
        with lock:
            if fullname in self._finding or fullname in self._exec_in_progress:
                return None
            self._finding.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportLoader(
                        spec.loader,
                        self._on_loaded,
                        on_exec_enter=self._on_exec_enter,
                        on_exec_exit=self._on_exec_exit,
                    )
                    return spec
            return None
        finally:
            with lock:
                self._finding.discard(fullname)


def install_lazy_hooks(
    *,
    targets: set[str] | None = None,
    strict: bool | None = None,
    default_auto: bool = False,
) -> _AriaxAutoPatchFinder | None:
    """Install the lightweight ``sys.meta_path`` hook without importing JAX/PyTorch.

    Activates Layer-2 neural-network module plugins on import.

    Returns the newly installed finder, or ``None`` if disabled/no-op/already installed.
    """
    if _is_env_truthy("AFM_DISABLE"):
        return None
    _register_verbose_atexit_if_enabled()
    eff_strict = _is_env_truthy("AFM_AUTO_PATCH_STRICT") if strict is None else bool(strict)

    eff_targets = targets
    explicit_targets: frozenset[str] | None = None
    if eff_targets is None:
        raw_targets = os.environ.get("AFM_AUTO_PATCH", "").strip()
        if not raw_targets:
            if not default_auto:
                return None
            eff_targets = None
        elif raw_targets.lower() in {"auto", "all", "*"}:
            eff_targets = None
        else:
            eff_targets = {t.strip().lower() for t in raw_targets.split(",") if t.strip()}
            if eff_targets:
                explicit_targets = frozenset(eff_targets)
    else:
        norm = {t.strip().lower() for t in eff_targets if t.strip()}
        eff_targets = norm or None
        explicit_targets = frozenset(norm) if norm else None

    _maybe_configure_metal_before_jax(strict=eff_strict, allow_auto=False)

    triggers = _resolve_triggers(eff_targets)
    if eff_strict and explicit_targets:
        known_in_triggers = {name for pairs in triggers.values() for name, _ in pairs}
        unknown = sorted(explicit_targets - known_in_triggers)
        if unknown:
            raise ValueError(
                f"ariax-formers --strict: unknown target(s): {', '.join(unknown)}"
            )
    if not triggers:
        return None

    for existing in list(sys.meta_path):
        if type(existing).__name__ != "_AriaxAutoPatchFinder":
            continue
        ex_strict = getattr(existing, "_strict", None)
        ex_explicit = getattr(existing, "_explicit_targets", None)
        ex_triggers = getattr(existing, "_triggers", None)
        if (
            ex_strict == eff_strict
            and ex_explicit == explicit_targets
            and ex_triggers == triggers
        ):
            return None
        # Upgrade a broad default-auto finder (e.g. from .pth activate) when an explicit
        # aria-accel --targets/--strict invocation asks for narrower/stricter behavior.
        if ex_explicit is None and not ex_strict and (explicit_targets is not None or eff_strict):
            unreg = getattr(existing, "_unregister_atexit", None)
            if callable(unreg):
                unreg()
            try:
                sys.meta_path.remove(existing)
            except ValueError:
                pass

    finder = _AriaxAutoPatchFinder(
        triggers=triggers,
        strict=eff_strict,
        explicit_targets=explicit_targets,
    )
    sys.meta_path.insert(0, finder)
    return finder


def remove_lazy_hooks(finder: _AriaxAutoPatchFinder | None = None) -> None:
    """Remove *finder* (or all ``_AriaxAutoPatchFinder`` instances) from ``sys.meta_path``."""
    keep: list[Any] = []
    for f in sys.meta_path:
        is_afm_finder = type(f).__name__ == "_AriaxAutoPatchFinder"
        should_remove = f is finder if finder is not None else is_afm_finder
        if should_remove:
            if is_afm_finder:
                unreg = getattr(f, "_unregister_atexit", None)
                if callable(unreg):
                    unreg()
        else:
            keep.append(f)
    sys.meta_path[:] = keep


def _install_auto_patch() -> None:
    install_lazy_hooks(targets=None, strict=None, default_auto=False)


if __name__ == "sitecustomize":
    _chain_other_sitecustomize()
    try:
        _install_auto_patch()
    except Exception:
        if _is_env_truthy("AFM_AUTO_PATCH_STRICT"):
            raise
