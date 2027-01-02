# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-patch upstream plugin registry for ``ariax-formers``.

Every upstream integration (ColabDesign, ColabFold, AlphaFold 2, AlphaFold 3,
BindCraft2) follows the same contract:
  1. Idempotent ``patch()`` with exact original-callable preservation.
  2. Fail-open fallback to the unmodified upstream implementation whenever an
     input shape, dtype, hardware target, or feature flag is outside the exact
     native eligibility envelope.
  3. Clean ``unpatch()`` restoring original upstream attributes verbatim.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import os
import sys
from typing import Any, Callable

_HOOK_FILE = os.path.realpath(
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "_hook", "sitecustomize.py")
)


def _loaded_hook_modules() -> tuple[Any, ...]:
    out: list[Any] = []
    pkg_sc = sys.modules.get("ariax_formers._hook.sitecustomize")
    if pkg_sc is not None:
        out.append(pkg_sc)
    top_sc = sys.modules.get("sitecustomize")
    if top_sc is not None and top_sc is not pkg_sc:
        mod_file = getattr(top_sc, "_THIS_FILE", None)
        if isinstance(mod_file, str) and os.path.realpath(mod_file) == _HOOK_FILE:
            out.append(top_sc)
    return tuple(out)


def should_skip_candidate_module(mod_name: str, *, target_cls: Any = None) -> bool:
    """Return True when *mod_name* / *target_cls* opts out of patching.

    ``__ariax_formers_explicit_api__`` blocks both automatic and explicit patching;
    ``__ariax_formers_explicit_api_targets__`` blocks automatic patching only so
    explicit ``get_plugin(...).patch()`` remains permitted.
    """
    from ariax_formers.core import env as afm_env

    if afm_env.package_uses_explicit_api(mod_name):
        return True
    cls_mod = ""
    if target_cls is not None:
        if bool(getattr(target_cls, "__ariax_formers_explicit_api__", False)):
            return True
        cls_mod = str(getattr(target_cls, "__module__", "") or "")
        if cls_mod and afm_env.package_uses_explicit_api(cls_mod):
            return True
    for sc in _loaded_hook_modules():
        is_auto_fn = getattr(sc, "is_auto_patch_active", None)
        if not callable(is_auto_fn) or not is_auto_fn():
            continue
        pkg_fn = getattr(sc, "_package_uses_explicit_api", None)
        if not callable(pkg_fn):
            continue
        if pkg_fn(mod_name):
            return True
        if cls_mod and pkg_fn(cls_mod):
            return True
    return False


@dataclass(frozen=True)
class PatchResult:
    """Outcome of a zero-patch plugin install or uninstall operation."""

    target: str
    active: bool
    reason: str = ""
    patched_symbols: tuple[str, ...] = field(default_factory=tuple)


class UpstreamPlugin:
    """Base contract for a reversible zero-patch upstream plugin."""

    name: str = ""
    trigger_modules: tuple[str, ...] = ()
    layer: int = 2

    def __init__(self) -> None:
        self._active: bool = False
        self._patched_symbols: list[str] = []
        self._patch_source: str | None = None

    @property
    def active(self) -> bool:
        return self._active

    @property
    def patch_source(self) -> str | None:
        return self._patch_source

    def _mark_patch_source(self, source: str | None = None) -> str:
        from ariax_formers.core.patch_manager import current_patch_source, higher_patch_source

        eff = source if source is not None else current_patch_source()
        if self._patch_source is None:
            self._patch_source = eff
        else:
            self._patch_source = higher_patch_source(self._patch_source, eff)
        return self._patch_source

    def _clear_patch_source(self) -> None:
        self._patch_source = None

    def patch(self, *, strict: bool = False) -> PatchResult:
        raise NotImplementedError

    def unpatch(self) -> PatchResult:
        raise NotImplementedError


_REGISTRY: dict[str, UpstreamPlugin] = {}


def register_plugin(plugin: UpstreamPlugin) -> UpstreamPlugin:
    if not plugin.name:
        raise ValueError("UpstreamPlugin.name must be non-empty")
    _REGISTRY[plugin.name] = plugin
    return plugin


def get_plugin(name: str) -> UpstreamPlugin:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown ariax-formers plugin: {name!r}")
    return _REGISTRY[name]


def list_plugins() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY.keys()))


def check_plugin_backend_eligibility(
    name: str,
    *,
    strict: bool = False,
) -> PatchResult | None:
    """Return an inactive ``PatchResult`` (or raise if strict) when *name* is ineligible."""
    from ariax_formers.core import backends as afm_backends, env as afm_env

    ok_elig, elig_reason = afm_backends.is_plugin_eligible_for_backend(name)
    if ok_elig:
        return None
    if strict or afm_env.get_env_bool("AFM_AUTO_PATCH_STRICT", default=False):
        raise RuntimeError(f"ariax-formers[{name}] ineligible: {elig_reason}")
    return PatchResult(name, active=False, reason=elig_reason)


def patch_target(name: str, *, strict: bool = False, **kwargs: Any) -> PatchResult:
    plugin = get_plugin(name)
    inelig = check_plugin_backend_eligibility(name, strict=strict)
    if inelig is not None:
        return inelig
    res = plugin.patch(strict=strict, **kwargs) if kwargs else plugin.patch(strict=strict)
    if getattr(res, "active", False):
        from ariax_formers.core.patch_manager import PATCH_MANAGER, current_patch_source

        eff_src = current_patch_source()
        active_plugin = _REGISTRY.get(name, plugin)
        if hasattr(active_plugin, "_mark_patch_source"):
            active_plugin._mark_patch_source(eff_src)
        PATCH_MANAGER.upgrade_plugin_source(name, eff_src)
        for sc in _loaded_hook_modules():
            credit_fn = getattr(sc, "credit_strict_target", None)
            if callable(credit_fn):
                credit_fn(name)
    return res


def unpatch_target(name: str) -> PatchResult:
    return get_plugin(name).unpatch()


def patch_all(
    targets: set[str] | None = None,
    *,
    strict: bool = False,
) -> dict[str, PatchResult]:
    """Activate registered Layer-2 neural-network module plugins (alphabetical order)."""
    order = sorted(_REGISTRY.keys())
    out: dict[str, PatchResult] = {}
    for name in order:
        if targets is not None and name not in targets:
            continue
        plugin = _REGISTRY[name]
        inelig = check_plugin_backend_eligibility(name, strict=strict)
        if inelig is not None:
            out[name] = inelig
            continue
        out[name] = plugin.patch(strict=strict)
    return out


def unpatch_all() -> dict[str, PatchResult]:
    return {name: plugin.unpatch() for name, plugin in _REGISTRY.items()}


def status_report() -> dict[str, dict[str, object]]:
    return {
        name: {
            "active": plugin.active,
            "source": plugin.patch_source,
            "layer": 2,
            "default_auto": True,
            "trigger_modules": list(plugin.trigger_modules),
        }
        for name, plugin in sorted(_REGISTRY.items())
    }


# Priority order when multiple plugins share an upstream trigger module
# (e.g. colabfold wraps alphafold.model.modules_multimer alongside alphafold2).
_PLUGIN_PRIORITY: tuple[str, ...] = (
    "bindcraft2",
    "colabdesign",
    "colabfold",
    "alphafold2",
    "alphafold3",
    "boltz2",
    "boltzgen",
    "protenix",
    "openfold3",
    "opendde",
    "hf_esmfold",
    "esmfold2",
    "esmc",
    "mpnn",
    "ipa_models",
    "sparse_models",
    "rf3_rfd3",
    "rfd4_proteina",
    "mol1",
    "promera2",
    "bioemu2",
    "chai1_eager",
)


def ordered_trigger_map(
    targets: set[str] | None = None,
) -> dict[str, list[tuple[str, UpstreamPlugin]]]:
    """Map import module names to priority-ordered ``[(name, plugin), ...]`` lists.

    Matches ``ariax_formers._hook.sitecustomize._STATIC_TRIGGER_NAMES``.
    """
    order = list(_PLUGIN_PRIORITY) + [
        name for name in sorted(_REGISTRY.keys()) if name not in _PLUGIN_PRIORITY
    ]
    out: dict[str, list[tuple[str, UpstreamPlugin]]] = {}
    for name in order:
        if name not in _REGISTRY:
            continue
        if targets is not None and name not in targets:
            continue
        plugin = _REGISTRY[name]
        for mod_name in plugin.trigger_modules:
            out.setdefault(mod_name, []).append((name, plugin))
    return out


def trigger_map() -> dict[str, list[Callable[[], PatchResult]]]:
    """Map import module prefixes to ordered idempotent patch callables."""
    return {
        mod_name: [plugin.patch for _, plugin in pairs]
        for mod_name, pairs in ordered_trigger_map().items()
    }


# Import built-in plugin registrations (none of these import torch or jax at module load).
from ariax_formers.plugins import (  # noqa: E402, F401
    alphafold2,
    alphafold3,
    bindcraft2,
    boltz2,
    boltzgen,
    colabdesign,
    colabfold,
    esmc,
    esmfold2,
    hf_esmfold,
    opendde,
    openfold3,
    protenix,
)
from ariax_formers.plugins.boltzgen import patch_boltzgen, unpatch_boltzgen  # noqa: E402
from ariax_formers.plugins.esmc import patch_esmc, unpatch_esmc  # noqa: E402
from ariax_formers.plugins.hf_esmfold import patch_hf_esmfold, unpatch_hf_esmfold  # noqa: E402
from ariax_formers.plugins.opendde import patch_opendde, unpatch_opendde  # noqa: E402


class _LazyMpnnPlugin(UpstreamPlugin):
    """Lazy proxy keeping ``mpnn`` (top-level ``torch`` import) out of JAX-only venvs."""

    name = "mpnn"
    layer = 2
    trigger_modules = (
        "protein_mpnn_utils",
        "LigandMPNN.model_utils",
        "pxdbench.tools.protmpnn.protein_mpnn_utils",
        "rfantibody.proteinmpnn.model.protein_mpnn_utils",
        "protpardelle.integrations.protein_mpnn",
        "protein_mpnn.protein_mpnn_utils",
    )

    def _real_plugin(self) -> UpstreamPlugin | None:
        current = _REGISTRY.get(self.name)
        if current is not None and current is not self:
            return current
        try:
            mod = importlib.import_module("ariax_formers.plugins.mpnn")
        except (ImportError, ModuleNotFoundError):
            return None
        return getattr(mod, "PLUGIN", None)

    @property
    def active(self) -> bool:
        current = _REGISTRY.get(self.name)
        if current is not None and current is not self:
            return current.active
        return False

    @property
    def patch_source(self) -> str | None:
        current = _REGISTRY.get(self.name)
        if current is not None and current is not self:
            return current.patch_source
        return None

    def patch(self, *, strict: bool = False, **kwargs: Any) -> PatchResult:
        inelig = check_plugin_backend_eligibility(self.name, strict=strict)
        if inelig is not None:
            return inelig
        real = self._real_plugin()
        if real is None or real is self:
            reason = "torch_not_installed"
            if strict:
                raise RuntimeError(f"mpnn plugin unavailable: {reason}")
            return PatchResult(self.name, active=False, reason=reason)
        if kwargs:
            return real.patch(strict=strict, **kwargs)
        return real.patch(strict=strict)

    def unpatch(self) -> PatchResult:
        current = _REGISTRY.get(self.name)
        if current is not None and current is not self:
            return current.unpatch()
        return PatchResult(self.name, active=False, reason="not_loaded")


# Register lazy proxy so mpnn auto-patch works without eagerly importing torch.
register_plugin(_LazyMpnnPlugin())


class _LazyIpaModelsPlugin(UpstreamPlugin):
    """Lazy proxy keeping ``ipa_models`` unloaded until an IPA upstream module is imported."""

    name = "ipa_models"
    layer = 2
    trigger_modules = (
        "openfold.model.structure_module",
        "genie.model.modules.invariant_point_attention",
        "genie3.generation.model.module.invariant_point_attention",
        "bioemu.structure_module",
        "ImmuneBuilder.models",
        "igfold.model.components.IPABlock",
        "frame2seq.openfold.model.structure_module",
    )

    def _real_plugin(self) -> UpstreamPlugin | None:
        current = _REGISTRY.get(self.name)
        if current is not None and current is not self:
            return current
        try:
            mod = importlib.import_module("ariax_formers.plugins.ipa_models")
        except (ImportError, ModuleNotFoundError):
            return None
        real = getattr(mod, "PLUGIN", None)
        if real is not None and real is not self:
            register_plugin(real)
        return real

    @property
    def active(self) -> bool:
        current = _REGISTRY.get(self.name)
        if current is not None and current is not self:
            return current.active
        return False

    @property
    def patch_source(self) -> str | None:
        current = _REGISTRY.get(self.name)
        if current is not None and current is not self:
            return current.patch_source
        return None

    def patch(self, *, strict: bool = False, **kwargs: Any) -> PatchResult:
        inelig = check_plugin_backend_eligibility(self.name, strict=strict)
        if inelig is not None:
            return inelig
        real = self._real_plugin()
        if real is None or real is self:
            reason = "ipa_models_unavailable"
            if strict:
                raise RuntimeError(f"ipa_models plugin unavailable: {reason}")
            return PatchResult(self.name, active=False, reason=reason)
        if kwargs:
            return real.patch(strict=strict, **kwargs)
        return real.patch(strict=strict)

    def unpatch(self) -> PatchResult:
        current = _REGISTRY.get(self.name)
        if current is not None and current is not self:
            return current.unpatch()
        return PatchResult(self.name, active=False, reason="not_loaded")


class _LazySparseModelsPlugin(UpstreamPlugin):
    """Lazy proxy keeping ``sparse_models`` unloaded until a sparse-edge module is imported."""

    name = "sparse_models"
    layer = 2
    trigger_modules = ()

    def _real_plugin(self) -> UpstreamPlugin | None:
        current = _REGISTRY.get(self.name)
        if current is not None and current is not self:
            return current
        try:
            mod = importlib.import_module("ariax_formers.plugins.sparse_models")
        except (ImportError, ModuleNotFoundError):
            return None
        real = getattr(mod, "PLUGIN", None)
        if real is not None and real is not self:
            register_plugin(real)
        return real

    @property
    def active(self) -> bool:
        current = _REGISTRY.get(self.name)
        if current is not None and current is not self:
            return current.active
        return False

    @property
    def patch_source(self) -> str | None:
        current = _REGISTRY.get(self.name)
        if current is not None and current is not self:
            return current.patch_source
        return None

    def patch(self, *, strict: bool = False, **kwargs: Any) -> PatchResult:
        inelig = check_plugin_backend_eligibility(self.name, strict=strict)
        if inelig is not None:
            return inelig
        real = self._real_plugin()
        if real is None or real is self:
            reason = "sparse_models_unavailable"
            if strict:
                raise RuntimeError(f"sparse_models plugin unavailable: {reason}")
            return PatchResult(self.name, active=False, reason=reason)
        if kwargs:
            return real.patch(strict=strict, **kwargs)
        return real.patch(strict=strict)

    def unpatch(self) -> PatchResult:
        current = _REGISTRY.get(self.name)
        if current is not None and current is not self:
            return current.unpatch()
        return PatchResult(self.name, active=False, reason="not_loaded")


register_plugin(_LazyIpaModelsPlugin())
register_plugin(_LazySparseModelsPlugin())


def _make_lazy_ecosystem_plugin(
    plugin_name: str,
    module_name: str,
    triggers: tuple[str, ...],
) -> UpstreamPlugin:
    class _LazyEcosystemPlugin(UpstreamPlugin):
        name = plugin_name
        layer = 2
        trigger_modules = triggers

        def _real_plugin(self) -> UpstreamPlugin | None:
            current = _REGISTRY.get(self.name)
            if current is not None and current is not self:
                return current
            try:
                mod = importlib.import_module(module_name)
            except (ImportError, ModuleNotFoundError):
                return None
            real = getattr(mod, "PLUGIN", None)
            if real is not None and real is not self:
                register_plugin(real)
            return real

        @property
        def active(self) -> bool:
            current = _REGISTRY.get(self.name)
            if current is not None and current is not self:
                return current.active
            return False

        @property
        def patch_source(self) -> str | None:
            current = _REGISTRY.get(self.name)
            if current is not None and current is not self:
                return current.patch_source
            return None

        def patch(self, *, strict: bool = False, **kwargs: Any) -> PatchResult:
            inelig = check_plugin_backend_eligibility(self.name, strict=strict)
            if inelig is not None:
                return inelig
            real = self._real_plugin()
            if real is None or real is self:
                reason = f"{self.name}_unavailable"
                if strict:
                    raise RuntimeError(f"{self.name} plugin unavailable: {reason}")
                return PatchResult(self.name, active=False, reason=reason)
            if kwargs:
                return real.patch(strict=strict, **kwargs)
            return real.patch(strict=strict)

        def unpatch(self) -> PatchResult:
            current = _REGISTRY.get(self.name)
            if current is not None and current is not self:
                return current.unpatch()
            return PatchResult(self.name, active=False, reason="not_loaded")

    return _LazyEcosystemPlugin()


for _eco_name, _eco_mod, _eco_triggers in (
    (
        "rf3_rfd3",
        "ariax_formers.plugins.rf3_rfd3",
        (
            "rf3.model.RF3",
            "rf3.model.RF3_structure",
            "rf3.model.layers.pairformer_layers",
            "rf3.model.layers.af3_diffusion_transformer",
            "rfd3.model.RFD3",
            "rfd3.model.RFD3_diffusion_module",
            "rfd3.model.layers.pairformer_layers",
            "rfd3.model.layers.blocks",
            "rfd3na.model.RFD3",
            "rfd3na.model.RFD3_diffusion_module",
            "rfd3na.model.layers.pairformer_layers",
            "rfd3na.model.layers.blocks",
        ),
    ),
    (
        "rfd4_proteina",
        "ariax_formers.plugins.rfd4_proteina",
        (
            "rfproteina.nn.local_latents_transformer",
            "proteinfoundation.nn.protein_transformer",
            "proteinfoundation.nn.local_latents_transformer",
            "proteinfoundation.nn.local_latents_transformer_v2",
        ),
    ),
    (
        "mol1",
        "ariax_formers.plugins.mol1",
        (
            "mol.model.modules.pairformer",
            "mol.model.mol",
        ),
    ),
    (
        "promera2",
        "ariax_formers.plugins.promera2",
        (
            "promera2.model.model",
            "promera2.model.trunk",
            "promera2.model.transformers",
            "promera.model.trunk",
            "promera.model.transformers",
        ),
    ),
    (
        "bioemu2",
        "ariax_formers.plugins.bioemu2",
        (
            "bioemu2.biomoa.modules.pairmixer",
            "bioemu2.biomoa.modules.diffusion",
            "bioemu2.biomoa.modules.transformer",
        ),
    ),
    (
        "chai1_eager",
        "ariax_formers.plugins.chai1_eager",
        (
            "chai_lab.chai1",
        ),
    ),
):
    register_plugin(_make_lazy_ecosystem_plugin(_eco_name, _eco_mod, _eco_triggers))


def patch_ipa_models(*, strict: bool = False) -> PatchResult:
    """Lazily install reversible zero-patch Layer-2 hooks for IPA model modules."""
    return patch_target("ipa_models", strict=strict)


def unpatch_ipa_models() -> PatchResult:
    """Restore all patched IPA model classes and instances."""
    return unpatch_target("ipa_models")


def patch_sparse_models(*, strict: bool = False) -> PatchResult:
    """Lazily install reversible zero-patch Layer-2 hooks for sparse-edge model modules."""
    return patch_target("sparse_models", strict=strict)


def unpatch_sparse_models() -> PatchResult:
    """Restore all patched sparse-edge model classes and instances."""
    return unpatch_target("sparse_models")


__all__ = [
    "PatchResult",
    "UpstreamPlugin",
    "get_plugin",
    "list_plugins",
    "ordered_trigger_map",
    "patch_all",
    "patch_boltzgen",
    "patch_esmc",
    "patch_hf_esmfold",
    "patch_ipa_models",
    "patch_opendde",
    "patch_sparse_models",
    "patch_target",
    "register_plugin",
    "should_skip_candidate_module",
    "status_report",
    "trigger_map",
    "unpatch_all",
    "unpatch_boltzgen",
    "unpatch_esmc",
    "unpatch_hf_esmfold",
    "unpatch_ipa_models",
    "unpatch_opendde",
    "unpatch_sparse_models",
    "unpatch_target",
]
