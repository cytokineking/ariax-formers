# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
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
import types
from typing import Any

_THIS_FILE = os.path.realpath(__file__)
_THIS_DIR = os.path.dirname(_THIS_FILE)

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

_PATCH_SOURCE_AUTO_PTH = "auto_pth"
_PATCH_SOURCE_LAUNCHER = "launcher_accel"
_PATCH_SOURCE_EXPLICIT = "explicit"
_SOURCE_PRIORITY: dict[str, int] = {
    _PATCH_SOURCE_AUTO_PTH: 1,
    _PATCH_SOURCE_LAUNCHER: 2,
    _PATCH_SOURCE_EXPLICIT: 3,
}

# Pure-stdlib priority-ordered mirror of ariax_formers.plugins.ordered_trigger_map()
# for default Layer-2 neural-network module plugins ONLY.
# Keeping this table static guarantees zero plugin/numpy/jax/torch imports in .pth startup.
_STATIC_TRIGGER_NAMES: dict[str, tuple[str, ...]] = {
    "ImmuneBuilder.models": ("ipa_models",),
    "LigandMPNN.model_utils": ("mpnn",),
    "alphafold.model.model": ("alphafold2",),
    "alphafold.model.modules": ("colabfold", "alphafold2"),
    "alphafold.model.modules_multimer": ("colabfold", "alphafold2"),
    "alphafold3.model.network.diffusion_transformer": ("alphafold3",),
    "alphafold3.model.network.evoformer": ("alphafold3",),
    "alphafold3.model.network.modules": ("alphafold3",),
    "bindcraft.af.alphafold.model.model": ("bindcraft2",),
    "bindcraft.af.alphafold.model.modules": ("bindcraft2",),
    "bindcraft.af.alphafold.model.modules_multimer": ("bindcraft2",),
    "bioemu.structure_module": ("ipa_models",),
    "bioemu2.biomoa.modules.diffusion": ("bioemu2",),
    "bioemu2.biomoa.modules.pairmixer": ("bioemu2",),
    "bioemu2.biomoa.modules.transformer": ("bioemu2",),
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
    "boltzgen.model.modules.trunk": ("boltzgen",),
    "chai_lab.chai1": ("chai1_eager",),
    "colabdesign.af.alphafold.model.model": ("colabdesign",),
    "colabdesign.af.alphafold.model.modules": ("colabdesign",),
    "colabdesign.af.alphafold.model.modules_multimer": ("colabdesign",),
    "colabdesign.af.model": ("colabdesign",),
    "colabfold.alphafold.models": ("colabfold",),
    "custom_design.colabdesign.af.model": ("colabdesign",),
    "disco.model.modules.diffusion": ("protenix",),
    "disco.model.modules.pairformer": ("protenix",),
    "disco.model.modules.transformer": ("protenix",),
    "esm.layers.transformer_stack": ("esmc",),
    "esm.model.esm2": ("esmc",),
    "esm.models.esm3": ("esmc",),
    "esm.models.esmc.layers": ("esmc",),
    "esm.models.esmfold2": ("esmfold2",),
    "esm.models.esmfold2.layers": ("esmfold2",),
    "esmfold2.model.trunk": ("esmfold2",),
    "frame2seq.openfold.model.structure_module": ("ipa_models",),
    "genie.model.modules.invariant_point_attention": ("ipa_models",),
    "genie3.generation.model.module.invariant_point_attention": ("ipa_models",),
    "igfold.model.components.IPABlock": ("ipa_models",),
    "mber.models.alphafold.model.model": ("alphafold2",),
    "mber.models.alphafold.model.modules": ("alphafold2",),
    "mber.models.alphafold.model.modules_multimer": ("alphafold2",),
    "mol.model.modules.pairformer": ("mol1",),
    "mol.model.mol": ("mol1",),
    "opendde.metrics.rmsd": ("opendde",),
    "opendde.model.modules.diffusion": ("opendde",),
    "opendde.model.modules.pairformer": ("opendde",),
    "opendde.model.modules.transformer": ("opendde",),
    "opendde.model.opendde": ("opendde",),
    "opendde.model.utils": ("opendde",),
    "openfold.model.structure_module": ("ipa_models",),
    "openfold3.core.model.latent.msa_module": ("openfold3",),
    "openfold3.core.model.latent.pairformer": ("openfold3",),
    "openfold3.core.model.layers.diffusion_transformer": ("openfold3",),
    "openfold3.core.model.layers.msa": ("openfold3",),
    "promera.model.transformers": ("promera2",),
    "promera.model.trunk": ("promera2",),
    "promera2.model.model": ("promera2",),
    "promera2.model.transformers": ("promera2",),
    "promera2.model.trunk": ("promera2",),
    "protein_mpnn.protein_mpnn_utils": ("mpnn",),
    "protein_mpnn_utils": ("mpnn",),
    "proteinfoundation.nn.local_latents_transformer": ("rfd4_proteina",),
    "proteinfoundation.nn.local_latents_transformer_v2": ("rfd4_proteina",),
    "proteinfoundation.nn.protein_transformer": ("rfd4_proteina",),
    "protenix.metrics.rmsd": ("protenix",),
    "protenix.model.modules.diffusion": ("protenix",),
    "protenix.model.modules.pairformer": ("protenix",),
    "protenix.model.modules.transformer": ("protenix",),
    "protenix.model.utils": ("protenix",),
    "protpardelle.integrations.protein_mpnn": ("mpnn",),
    "pxdbench.tools.protmpnn.protein_mpnn_utils": ("mpnn",),
    "rf3.model.RF3": ("rf3_rfd3",),
    "rf3.model.RF3_structure": ("rf3_rfd3",),
    "rf3.model.layers.af3_diffusion_transformer": ("rf3_rfd3",),
    "rf3.model.layers.pairformer_layers": ("rf3_rfd3",),
    "rfantibody.proteinmpnn.model.protein_mpnn_utils": ("mpnn",),
    "rfd3.model.RFD3": ("rf3_rfd3",),
    "rfd3.model.RFD3_diffusion_module": ("rf3_rfd3",),
    "rfd3.model.layers.blocks": ("rf3_rfd3",),
    "rfd3.model.layers.pairformer_layers": ("rf3_rfd3",),
    "rfd3na.model.RFD3": ("rf3_rfd3",),
    "rfd3na.model.RFD3_diffusion_module": ("rf3_rfd3",),
    "rfd3na.model.layers.blocks": ("rf3_rfd3",),
    "rfd3na.model.layers.pairformer_layers": ("rf3_rfd3",),
    "rfproteina.nn.local_latents_transformer": ("rfd4_proteina",),
    "src.custom_design.colabdesign.af.model": ("colabdesign",),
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
_KNOWN_BUILTINS_BY_LOWER: dict[str, str] = {n.lower(): n for n in _KNOWN_BUILTINS}

_AUTOPATCH_TARGET_ALIASES: dict[str, tuple[str, ...]] = {
    "boltz": ("boltz2",),
    "alphafold": ("alphafold2",),
    "bindcraft": ("bindcraft2",),
    "esm": ("esmc", "esmfold2"),
    "transformers": ("esmc", "esmfold2", "hf_esmfold"),
    "rf3": ("rf3_rfd3",),
    "rfd3": ("rf3_rfd3",),
    "rfd3na": ("rf3_rfd3",),
    "rfproteina": ("rfd4_proteina",),
    "proteinfoundation": ("rfd4_proteina",),
    "mol": ("mol1",),
    "promera": ("promera2",),
    "chai_lab": ("chai1_eager",),
    "disco": ("protenix",),
    "mber": ("alphafold2",),
    "af2": ("alphafold2", "colabfold", "colabdesign", "bindcraft2"),
}

_EXPLICIT_API_HOST_PACKAGES: dict[str, tuple[str, ...]] = {
    "colabdesign": ("functions",),
    "custom_design": ("functions",),
    "src.custom_design": ("functions",),
}


def _is_env_truthy(var: str) -> bool:
    return os.environ.get(var, "").strip().lower() in _TRUTHY


def _is_autoload_disabled() -> bool:
    if _is_env_truthy("AFM_DISABLE"):
        return True
    return os.environ.get("AFM_AUTOLOAD", "").strip().lower() in _FALSY


def _source_priority(source: str | None) -> int:
    if source is None:
        return 0
    return _SOURCE_PRIORITY.get(str(source), 0)


def _higher_source(a: str | None, b: str | None) -> str:
    pa = _source_priority(a)
    pb = _source_priority(b)
    if pb > pa:
        return str(b)
    if pa > 0:
        return str(a)
    return _PATCH_SOURCE_EXPLICIT


def _resolve_autopatch_targets(targets: Any) -> set[str]:
    if targets is None:
        return set()
    items = [targets] if isinstance(targets, str) else list(targets)
    resolved: set[str] = set()
    for raw in items:
        if raw is None:
            continue
        tok = str(raw).strip().lower()
        if not tok:
            continue
        if tok in _AUTOPATCH_TARGET_ALIASES:
            resolved.update(_AUTOPATCH_TARGET_ALIASES[tok])
        elif tok in _KNOWN_BUILTINS_BY_LOWER:
            resolved.add(_KNOWN_BUILTINS_BY_LOWER[tok])
        else:
            resolved.add(tok)
    return resolved


def _safe_module_attr(mod: Any, name: str, default: Any = None) -> Any:
    """Read *name* from *mod*'s own ``__dict__`` without triggering PEP 562 ``__getattr__``."""
    if mod is None:
        return default
    try:
        ns = object.__getattribute__(mod, "__dict__")
    except Exception:
        ns = None
    if isinstance(ns, dict) and name in ns:
        return ns[name]
    if isinstance(mod, types.ModuleType):
        return default
    for cls in type(mod).__mro__:
        try:
            cls_ns = object.__getattribute__(cls, "__dict__")
        except Exception:
            continue
        if name in cls_ns:
            return cls_ns[name]
    return default


def _package_uses_explicit_api(fullname: str) -> bool:
    """Return True if *fullname* or a loaded host package declares explicit Tier-1 ownership."""
    parts = fullname.split(".")
    root_name = parts[0]
    two_seg = f"{parts[0]}.{parts[1]}" if len(parts) >= 2 else ""
    prefix_names = (root_name, two_seg) if two_seg else (root_name,)
    check_names = (*prefix_names, fullname) if fullname not in prefix_names else prefix_names
    for mod_name in check_names:
        mod = sys.modules.get(mod_name)
        if mod is not None and bool(_safe_module_attr(mod, "__ariax_formers_explicit_api__", False)):
            return True
    for prefix in prefix_names:
        for host_name in _EXPLICIT_API_HOST_PACKAGES.get(prefix, ()):
            host = sys.modules.get(host_name)
            if host is not None and bool(_safe_module_attr(host, "__ariax_formers_explicit_api__", False)):
                return True
    match_keys = (*check_names, "*")
    for loaded in tuple(sys.modules.values()):
        if loaded is None:
            continue
        targets = _safe_module_attr(loaded, "__ariax_formers_explicit_api_targets__", None)
        if not targets:
            continue
        if isinstance(targets, str):
            if targets in match_keys:
                return True
        elif isinstance(targets, (tuple, list, set, frozenset)):
            if any(k in targets for k in match_keys):
                return True
    return False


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


# Exact/FP32 aliases accepted by metal/_metal_dispatch_policy.py and tpu/_env.py.
_BACKEND_PRECISION_ALIASES = frozenset({"bf16", "bfloat16", "fp32", "float32", "f32", "strict"})


def _normalize_precision_for_hook(afm_backends: Any, raw_precision: str) -> str:
    """Validate ``AFM_PRECISION`` while preserving backend-recognized exact/fp32 aliases."""
    norm = str(raw_precision or "").strip().lower()
    if norm in _BACKEND_PRECISION_ALIASES:
        return "exact"
    return afm_backends.validate_precision_name(raw_precision, strict=True)


def _is_standalone_mps_auto(
    afm_backends: Any,
    req_backend: str,
    resolved_name: str,
    plugin_name: str,
) -> bool:
    """Return True for standalone macOS arm64 MPS auto-mode without importing torch."""
    if req_backend != "auto" or resolved_name != "cpu":
        return False
    if plugin_name not in afm_backends.MPS_CAPABLE_PLUGINS:
        return False
    if sys.platform != "darwin":
        return False
    import platform

    if platform.machine().lower() not in ("arm64", "aarch64"):
        return False
    from ariax_formers.core import env as afm_env

    return bool(afm_env.mps_enabled())


def _has_tpu_runtime_hint() -> bool:
    """Keep the shared hint check lazy during sitecustomize registration."""
    from ariax_formers.core import env as afm_env

    return afm_env.has_tpu_runtime_hint()


def _resolve_backend_target(
    afm_backends: Any,
    req_backend: str,
) -> tuple[Any, str]:
    """Resolve ``(target_obj, resolved_name)`` once for eligibility and precision checks."""
    if req_backend == "cuda":
        return "cuda", "cuda"
    sel = afm_backends.select_af2_backend(requested=req_backend, cuda_fallback=None)
    if sel is not None:
        return sel, afm_backends.backend_name(sel)
    if req_backend == "auto":
        return None, "cpu"
    if req_backend == "metal":
        # A missing metaljax runtime must not give JAX plugins the MPS fast mode.
        try:
            from ariax_formers.metal import MetalAf2Backend

            return MetalAf2Backend, "metal"
        except ImportError:
            import types

            return types.SimpleNamespace(
                name="metal",
                backend_name="metal",
                supported_precisions=("exact",),
            ), "metal"
    return req_backend, req_backend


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
_AUTO_PATCH_LOCAL: Any | None = None
_VERBOSE_ATEXIT_REGISTERED: bool = False
_SUPPRESSED_AUTOPATCH_ALL: bool = False
_SUPPRESSED_AUTOPATCH_PLUGINS: set[str] = set()


def _get_auto_patch_local() -> Any:
    global _AUTO_PATCH_LOCAL
    loc = _AUTO_PATCH_LOCAL
    if loc is None:
        with _get_listeners_lock():
            loc = _AUTO_PATCH_LOCAL
            if loc is None:
                import threading

                loc = threading.local()
                _AUTO_PATCH_LOCAL = loc
    return loc


def is_auto_patch_active() -> bool:
    """Return True while the lazy auto-patch hook is calling ``plugin.patch()``."""
    loc = _AUTO_PATCH_LOCAL
    return loc is not None and int(getattr(loc, "depth", 0)) > 0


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


def is_autopatch_suppressed(plugin_name: str) -> bool:
    """Return True if ``auto_pth`` autoloading is suppressed globally or for *plugin_name*."""
    low = str(plugin_name or "").strip().lower()
    with _get_listeners_lock():
        if _SUPPRESSED_AUTOPATCH_ALL:
            return True
        return (plugin_name in _SUPPRESSED_AUTOPATCH_PLUGINS) or (low in _SUPPRESSED_AUTOPATCH_PLUGINS)


def reset_autopatch_suppression() -> None:
    """Clear process-wide ``auto_pth`` suppression state."""
    global _SUPPRESSED_AUTOPATCH_ALL
    with _get_listeners_lock():
        _SUPPRESSED_AUTOPATCH_ALL = False
        _SUPPRESSED_AUTOPATCH_PLUGINS.clear()


def credit_strict_target(name: str) -> None:
    """Record *name* as satisfied on active strict ``_AriaxAutoPatchFinder`` instances."""
    for f in list(sys.meta_path):
        if type(f).__name__ != "_AriaxAutoPatchFinder":
            continue
        if (
            getattr(f, "_strict", False)
            and getattr(f, "_explicit_targets", None)
            and name in f._explicit_targets
        ):
            mark = getattr(f, "mark_applied", None)
            if callable(mark):
                mark(name)


def _is_auto_pth_provenance(p_src: str | None, pm_src: str | None) -> bool:
    if p_src is not None and p_src != _PATCH_SOURCE_AUTO_PTH:
        return False
    if pm_src is not None and pm_src != _PATCH_SOURCE_AUTO_PTH:
        return False
    return (p_src == _PATCH_SOURCE_AUTO_PTH) or (pm_src == _PATCH_SOURCE_AUTO_PTH)


def suppress_autopatch(
    targets: Any = None,
    *,
    unpatch: bool = True,
    reason: str = "",
) -> dict[str, Any]:
    """Suppress ``auto_pth`` autoloading globally or for *targets*.

    Never touches ``launcher_accel`` or ``explicit`` finders/plugins.
    """
    global _SUPPRESSED_AUTOPATCH_ALL
    if targets is None:
        suppress_all = True
        resolved_targets: set[str] | None = None
    elif isinstance(targets, str):
        suppress_all = False
        resolved_targets = _resolve_autopatch_targets(targets)
    else:
        target_list = list(targets)
        if not target_list:
            suppress_all = True
            resolved_targets = None
        else:
            suppress_all = False
            resolved_targets = _resolve_autopatch_targets(target_list)

    with _get_listeners_lock():
        if suppress_all:
            _SUPPRESSED_AUTOPATCH_ALL = True
        elif resolved_targets:
            _SUPPRESSED_AUTOPATCH_PLUGINS.update(resolved_targets)
        sup_all = _SUPPRESSED_AUTOPATCH_ALL
        sup_plugins = sorted(_SUPPRESSED_AUTOPATCH_PLUGINS)

    unpatched: list[str] = []
    plugins_mod = sys.modules.get("ariax_formers.plugins")
    if unpatch and plugins_mod is not None:
        pm_mod = sys.modules.get("ariax_formers.core.patch_manager")
        pm = getattr(pm_mod, "PATCH_MANAGER", None) if pm_mod is not None else None
        if suppress_all:
            candidates = list(plugins_mod.list_plugins())
        else:
            candidates = sorted(resolved_targets or ())
        for name in candidates:
            try:
                plugin = plugins_mod.get_plugin(name)
            except KeyError:
                continue
            if not bool(getattr(plugin, "active", False)):
                continue
            p_src = getattr(plugin, "patch_source", None)
            pm_src = pm.get_plugin_source(name) if pm is not None else None
            if not _is_auto_pth_provenance(p_src, pm_src):
                continue
            res = plugins_mod.unpatch_target(name)
            if not bool(getattr(res, "active", False)):
                unpatched.append(name)
                for f in list(sys.meta_path):
                    if type(f).__name__ != "_AriaxAutoPatchFinder":
                        continue
                    if getattr(f, "_source", _PATCH_SOURCE_AUTO_PTH) != _PATCH_SOURCE_AUTO_PTH:
                        continue
                    get_lock = getattr(f, "_get_lock", None)
                    lock = get_lock() if callable(get_lock) else None
                    if lock is not None:
                        with lock:
                            f._applied.discard(name)
                            f._applied_triggers = {
                                pair for pair in f._applied_triggers if pair[1] != name
                            }
                    else:
                        f._applied.discard(name)
                        f._applied_triggers = {
                            pair for pair in f._applied_triggers if pair[1] != name
                        }

    unpatched_sorted = sorted(unpatched)
    if (
        _is_env_truthy("AFM_VERBOSE")
        and not _is_env_truthy("AFM_DISABLE")
        and (suppress_all or resolved_targets or unpatched_sorted)
    ):
        scope_desc = "all" if suppress_all else ",".join(sorted(resolved_targets or ()))
        why = f", reason={reason}" if reason else ""
        extra = f", unpatched={','.join(unpatched_sorted)}" if unpatched_sorted else ""
        try:
            sys.stderr.write(
                f"[ariax-formers] Yielded .pth autoloader (targets={scope_desc}{why}{extra})\n"
            )
            sys.stderr.flush()
        except Exception:
            pass

    return {
        "suppressed_all": sup_all,
        "suppressed_plugins": sup_plugins,
        "unpatched": unpatched_sorted,
    }


class _AriaxAutoPatchFinder:
    """Non-intrusive ``sys.meta_path`` hook with lazy plugin resolution."""

    def __init__(
        self,
        triggers: dict[str, list[tuple[str, Any | None]]],
        strict: bool,
        explicit_targets: frozenset[str] | None = None,
        source: str = _PATCH_SOURCE_AUTO_PTH,
    ) -> None:
        self._triggers = triggers
        self._strict = strict
        self._explicit_targets = explicit_targets
        self._source = source if source in _SOURCE_PRIORITY else _PATCH_SOURCE_AUTO_PTH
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
        self._orig_atexit_register: Any | None = None
        self._wrapped_atexit_register: Any | None = None
        self._orig_atexit_unregister: Any | None = None
        self._wrapped_atexit_unregister: Any | None = None
        self._atexit_wrappers: list[tuple[Any, Any]] = []
        self._atexit_wrapper_code: Any | None = None
        self._in_atexit: int = 0
        self._monitor_tool_id: int | None = None
        self._pending_sysexit: BaseException | None = None
        self._sys_exit_nonzero: bool = False
        self._exit_failed: bool = False
        if self._strict and self._explicit_targets:
            self._register_strict_atexit()

    def _register_strict_atexit(self) -> None:
        import threading

        main_thread = threading.main_thread()
        orig_excepthook = sys.excepthook
        orig_register = atexit.register
        orig_unregister = atexit.unregister

        def _is_nonzero_exit(code: Any) -> bool:
            if code is None:
                return False
            if isinstance(code, bool):
                return bool(code)
            if isinstance(code, int):
                return code != 0
            return True

        def _tracked_atexit_register(func: Any, /, *args: Any, **kwargs: Any) -> Any:
            if self._removed:
                return orig_register(func, *args, **kwargs)

            def _wrapped_atexit_cb() -> Any:
                is_main = (not self._removed) and (threading.current_thread() is main_thread)
                if is_main:
                    self._in_atexit += 1
                try:
                    return func(*args, **kwargs)
                finally:
                    if is_main:
                        self._in_atexit -= 1

            self._atexit_wrapper_code = _wrapped_atexit_cb.__code__
            self._atexit_wrappers.append((func, _wrapped_atexit_cb))
            orig_register(_wrapped_atexit_cb)
            return func

        def _tracked_atexit_unregister(func: Any) -> None:
            kept: list[tuple[Any, Any]] = []
            matched: list[Any] = []
            for orig_fn, wrapped_fn in self._atexit_wrappers:
                try:
                    same = orig_fn == func
                except Exception:
                    same = orig_fn is func
                if same:
                    matched.append(wrapped_fn)
                else:
                    kept.append((orig_fn, wrapped_fn))
            self._atexit_wrappers = kept
            for wrapped_fn in matched:
                orig_unregister(wrapped_fn)
            orig_unregister(func)

        self._orig_atexit_register = orig_register
        self._wrapped_atexit_register = _tracked_atexit_register
        self._orig_atexit_unregister = orig_unregister
        self._wrapped_atexit_unregister = _tracked_atexit_unregister
        atexit.register = _tracked_atexit_register  # type: ignore[assignment]
        atexit.unregister = _tracked_atexit_unregister  # type: ignore[assignment]

        def _tracked_excepthook(exc_type: Any, exc_value: Any, tb: Any) -> Any:
            if self._in_atexit == 0 and threading.current_thread() is main_thread:
                if exc_type is not SystemExit:
                    self._exit_failed = True
                elif _is_nonzero_exit(getattr(exc_value, "code", None)):
                    self._exit_failed = True
            return orig_excepthook(exc_type, exc_value, tb)

        self._orig_excepthook = orig_excepthook
        self._wrapped_excepthook = _tracked_excepthook
        sys.excepthook = _tracked_excepthook

        monitoring = getattr(sys, "monitoring", None)
        if monitoring is not None:
            events = monitoring.events
            for tool_id in (4, 3, 2):
                try:
                    monitoring.use_tool_id(tool_id, "ariax_formers_strict_exit")
                except ValueError:
                    continue
                self._monitor_tool_id = tool_id

                def _on_sysexit(code: Any, _offset: Any, exc: Any) -> None:
                    if (
                        self._in_atexit == 0
                        and code is not self._atexit_wrapper_code
                        and threading.current_thread() is main_thread
                        and isinstance(exc, SystemExit)
                    ):
                        self._pending_sysexit = exc if _is_nonzero_exit(exc.code) else None

                def _on_handled(code: Any, _offset: Any, exc: Any) -> None:
                    if (
                        self._in_atexit == 0
                        and code is not self._atexit_wrapper_code
                        and threading.current_thread() is main_thread
                        and isinstance(exc, SystemExit)
                        and self._pending_sysexit is exc
                    ):
                        self._pending_sysexit = None

                monitoring.register_callback(tool_id, events.RAISE, _on_sysexit)
                monitoring.register_callback(tool_id, events.RERAISE, _on_sysexit)
                monitoring.register_callback(tool_id, events.PY_UNWIND, _on_sysexit)
                monitoring.register_callback(tool_id, events.EXCEPTION_HANDLED, _on_handled)
                monitoring.set_events(
                    tool_id,
                    events.RAISE | events.RERAISE | events.PY_UNWIND | events.EXCEPTION_HANDLED,
                )
                break

        if self._monitor_tool_id is None:
            orig_exit = sys.exit

            def _tracked_exit(code: Any = None) -> Any:
                if self._in_atexit == 0 and threading.current_thread() is main_thread:
                    self._sys_exit_nonzero = _is_nonzero_exit(code)
                return orig_exit(code)

            self._orig_sys_exit = orig_exit
            self._wrapped_sys_exit = _tracked_exit
            sys.exit = _tracked_exit

        def _verify_activated_on_exit() -> None:
            if self._removed or _is_env_truthy("AFM_DISABLE"):
                return
            if self._exit_failed or self._sys_exit_nonzero or self._pending_sysexit is not None:
                return
            assert self._explicit_targets is not None
            with self._get_lock():
                activated = set(self._applied)
            missing_targets = sorted(self._explicit_targets - activated)
            if self._source == _PATCH_SOURCE_AUTO_PTH:
                if _is_autoload_disabled():
                    return
                missing_targets = [n for n in missing_targets if not is_autopatch_suppressed(n)]
            if missing_targets:
                plugins_mod = sys.modules.get("ariax_formers.plugins")
                if plugins_mod is not None:
                    still_missing: list[str] = []
                    newly_credited: list[str] = []
                    for target_name in missing_targets:
                        try:
                            plugin = plugins_mod.get_plugin(target_name)
                        except Exception:
                            still_missing.append(target_name)
                            continue
                        if bool(getattr(plugin, "active", False)):
                            newly_credited.append(target_name)
                        else:
                            still_missing.append(target_name)
                    if newly_credited:
                        with self._get_lock():
                            self._applied.update(newly_credited)
                        activated.update(newly_credited)
                    missing_targets = still_missing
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
        orig_register(_verify_activated_on_exit)

    def _unregister_atexit(self) -> None:
        self._removed = True
        tool_id = self._monitor_tool_id
        self._monitor_tool_id = None
        if tool_id is not None:
            monitoring = getattr(sys, "monitoring", None)
            if monitoring is not None:
                try:
                    events = monitoring.events
                    monitoring.set_events(tool_id, 0)
                    for ev in (events.RAISE, events.RERAISE, events.PY_UNWIND, events.EXCEPTION_HANDLED):
                        monitoring.register_callback(tool_id, ev, None)
                    monitoring.free_tool_id(tool_id)
                except Exception:
                    pass
        self._pending_sysexit = None
        self._sys_exit_nonzero = False
        self._in_atexit = 0
        self._atexit_wrapper_code = None
        self._atexit_wrappers.clear()
        if (
            self._wrapped_atexit_register is not None
            and atexit.register is self._wrapped_atexit_register
        ):
            atexit.register = self._orig_atexit_register  # type: ignore[assignment]
        if (
            self._wrapped_atexit_unregister is not None
            and atexit.unregister is self._wrapped_atexit_unregister
        ):
            atexit.unregister = self._orig_atexit_unregister  # type: ignore[assignment]
        orig_unreg = self._orig_atexit_unregister or atexit.unregister
        self._orig_atexit_register = None
        self._wrapped_atexit_register = None
        self._orig_atexit_unregister = None
        self._wrapped_atexit_unregister = None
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
                orig_unreg(cb)
            except Exception:
                pass

    def activated_plugins(self) -> list[str]:
        """Return plugins attempted or activated lazily by this finder in order."""
        with self._get_lock():
            return list(self._session_order)

    def mark_applied(self, name: str) -> None:
        """Record an already-imported target patched eagerly by ``activate()``."""
        with self._get_lock():
            self._applied.add(name)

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
        if self._source == _PATCH_SOURCE_AUTO_PTH and (
            _is_autoload_disabled() or _SUPPRESSED_AUTOPATCH_ALL
        ):
            return
        if _package_uses_explicit_api(fullname):
            return
        candidates = self._triggers.get(fullname)
        if not candidates:
            return
        if self._source == _PATCH_SOURCE_AUTO_PTH:
            candidates = [(n, p) for n, p in candidates if not is_autopatch_suppressed(n)]
            if not candidates:
                return
        eff_strict = bool(self._strict or _is_env_truthy("AFM_AUTO_PATCH_STRICT"))
        from ariax_formers.core import backends as afm_backends

        try:
            precision = _normalize_precision_for_hook(
                afm_backends, os.environ.get("AFM_PRECISION", "")
            )
        except ValueError:
            if eff_strict:
                raise
            return
        req_backend = afm_backends.configured_backend()
        has_non_cuda_only = any(
            name not in afm_backends.CUDA_ONLY_PLUGINS for name, _ in candidates
        )
        if req_backend in ("auto", "metal") and has_non_cuda_only:
            _maybe_configure_metal_before_jax(strict=eff_strict, allow_auto=True)
        from ariax_formers.core import env as afm_env

        if req_backend == "auto" and not has_non_cuda_only and not _has_tpu_runtime_hint():
            # Pure-PyTorch triggers in auto mode only depend on CUDA/MPS/CPU (plus TPU when hinted);
            # skip select_af2_backend so we never import _af2_common or jax unnecessarily.
            target_obj, resolved_name = None, "cpu"
        else:
            target_obj, resolved_name = _resolve_backend_target(afm_backends, req_backend)
        # Validate the entire trigger before applying any patches in strict mode.
        eligible = []
        for name, plugin_obj in candidates:
            ok_elig, _ = afm_backends.is_plugin_eligible_for_backend(
                name,
                requested=req_backend,
                resolved_backend=resolved_name if req_backend == "auto" else None,
            )
            if not ok_elig:
                continue
            # PyTorch MPS supports fast even when the JAX adapter is exact-only.
            is_mps = (
                (
                    resolved_name == "metal"
                    and name in afm_backends.MPS_CAPABLE_PLUGINS
                    and not afm_env.mps_explicitly_disabled()
                )
                or _is_standalone_mps_auto(afm_backends, req_backend, resolved_name, name)
            )
            ok_prec, _ = afm_backends.validate_backend_precision(
                "metal" if is_mps else target_obj, precision, strict=eff_strict
            )
            if ok_prec:
                eligible.append((name, plugin_obj))

        lock = self._get_lock()
        for name, plugin_obj in eligible:
            trigger_key = (fullname, name)
            with lock:
                if trigger_key in self._applied_triggers:
                    continue
                if name in self._installing_plugins:
                    continue
                self._installing_plugins.add(name)
            try:
                pm_mod = sys.modules.get("ariax_formers.core.patch_manager")
                if pm_mod is None:
                    import importlib

                    pm_mod = importlib.import_module("ariax_formers.core.patch_manager")
                pm = pm_mod.PATCH_MANAGER
                if pm.is_installing(name):
                    continue
                if (
                    fullname == "transformers.models.esm.modeling_esmfold"
                    and name == "esmfold2"
                    and pm.is_installing("hf_esmfold")
                ):
                    continue
                plugin = self._get_plugin(name, plugin_obj)
                if plugin is None:
                    continue
                was_active = bool(getattr(plugin, "active", False))
                if not was_active:
                    with lock:
                        self._session_order.append(name)
                    _notify_plugin_listeners(name)
                if self._source == _PATCH_SOURCE_AUTO_PTH and is_autopatch_suppressed(name):
                    continue
                guard_cm = (
                    pm._hook_install_guard(name)
                    if hasattr(pm, "_hook_install_guard")
                    else pm.install_guard(name)
                )
                with guard_cm as entered:
                    if not entered:
                        continue
                    with pm_mod.patch_source_scope(self._source):
                        auto_loc = _get_auto_patch_local()
                        auto_loc.depth = int(getattr(auto_loc, "depth", 0)) + 1
                        try:
                            res = plugin.patch(strict=eff_strict)
                        finally:
                            auto_loc.depth = max(0, int(getattr(auto_loc, "depth", 1)) - 1)
            except Exception:
                if eff_strict:
                    raise
                continue
            finally:
                with lock:
                    self._installing_plugins.discard(name)
            if getattr(res, "active", False):
                if (
                    self._source == _PATCH_SOURCE_AUTO_PTH
                    and not was_active
                    and is_autopatch_suppressed(name)
                    and _is_auto_pth_provenance(
                        getattr(plugin, "patch_source", None),
                        pm.get_plugin_source(name) if hasattr(pm, "get_plugin_source") else None,
                    )
                ):
                    try:
                        plugin.unpatch()
                    except Exception:
                        if eff_strict:
                            raise
                    continue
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
            if self._source == _PATCH_SOURCE_AUTO_PTH and (
                _is_autoload_disabled() or _SUPPRESSED_AUTOPATCH_ALL
            ):
                return None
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
        if self._source == _PATCH_SOURCE_AUTO_PTH:
            if _is_autoload_disabled() or _SUPPRESSED_AUTOPATCH_ALL:
                return None
            if all(is_autopatch_suppressed(name) for name, _ in self._triggers[fullname]):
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
    source: str | None = None,
) -> _AriaxAutoPatchFinder | None:
    """Install the lightweight ``sys.meta_path`` hook without importing JAX/PyTorch.

    Activates Layer-2 neural-network module plugins on import.

    Returns the newly installed finder, or ``None`` if disabled/no-op/already installed.
    """
    if _is_env_truthy("AFM_DISABLE"):
        return None
    if source is not None:
        if source not in _SOURCE_PRIORITY:
            raise ValueError(
                f"Invalid patch source {source!r}; expected one of {tuple(_SOURCE_PRIORITY)}"
            )
        eff_source = source
    elif default_auto:
        eff_source = _PATCH_SOURCE_AUTO_PTH
    else:
        eff_source = _PATCH_SOURCE_LAUNCHER
    if eff_source == _PATCH_SOURCE_AUTO_PTH and _is_autoload_disabled():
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
        ex_source = getattr(existing, "_source", _PATCH_SOURCE_AUTO_PTH)
        # A late .pth or launcher must not replace a stronger finder or widen
        # its target list by installing a second, lower-priority finder.
        if _source_priority(ex_source) > _source_priority(eff_source):
            return None
        if (
            ex_strict == eff_strict
            and ex_explicit == explicit_targets
            and ex_triggers == triggers
        ):
            upgraded_source = _higher_source(ex_source, eff_source)
            if upgraded_source != ex_source:
                existing._source = upgraded_source
            return None
        # Upgrade a broad default-auto or auto_pth finder when an explicit or
        # higher-priority invocation asks for narrower/stricter/higher-provenance behavior.
        if (
            (ex_explicit is None and not ex_strict and (explicit_targets is not None or eff_strict))
            or (ex_source == _PATCH_SOURCE_AUTO_PTH and eff_source != _PATCH_SOURCE_AUTO_PTH)
        ):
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
        source=eff_source,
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
    install_lazy_hooks(
        targets=None,
        strict=None,
        default_auto=False,
        source=_PATCH_SOURCE_LAUNCHER,
    )


if __name__ == "sitecustomize":
    _chain_other_sitecustomize()
    try:
        _install_auto_patch()
    except Exception:
        if _is_env_truthy("AFM_AUTO_PATCH_STRICT"):
            raise
