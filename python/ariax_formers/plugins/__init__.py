# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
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
from typing import Any, Callable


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

    @property
    def active(self) -> bool:
        return self._active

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
    if kwargs:
        return plugin.patch(strict=strict, **kwargs)
    return plugin.patch(strict=strict)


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
        "rfdiffusion.Attention_module",
        "rfdiffusion.SE3_network",
        "genie.model.modules.invariant_point_attention",
        "bioemu.denoiser",
        "ImmuneBuilder.util",
        "igfold.model.components.invariant_point_attention",
        "frame2seq.models.ipa",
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
    trigger_modules = (
        "rf3.models.attention",
        "rfd3.models.attention",
        "promera.models.attention",
        "proteina.models.attention",
        "antifold.models.attention",
    )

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
            "rf3.model.rf3",
            "rf3.model.RF3",
            "rf3.model.layers.pairformer_layers",
            "rf3.model.layers.diffusion_module",
            "rf3.model.layers.af3_diffusion_transformer",
            "rfd3.model.rfd3",
            "rfd3.model.RFD3",
            "rfd3.model.layers.pairformer_layers",
            "rfd3.model.layers.diffusion_module",
            "rfd3.model.layers.af3_diffusion_transformer",
            "rfd3na.model.rfd3na",
        ),
    ),
    (
        "rfd4_proteina",
        "ariax_formers.plugins.rfd4_proteina",
        (
            "rfd4.model.trunk",
            "rfd4.model.dit",
            "rfproteina.nn.local_latents_transformer",
            "proteina.models.proteina",
            "proteina.models.transformer",
            "proteina_complexa.models.transformer",
        ),
    ),
    (
        "mol1",
        "ariax_formers.plugins.mol1",
        (
            "mol1.model.trunk",
            "mol1.model.pairformer",
            "molence.model.mol1",
        ),
    ),
    (
        "promera2",
        "ariax_formers.plugins.promera2",
        (
            "promera2.model.promera2",
            "promera2.model.transformers",
            "promera2.model.pairformer",
            "promera2.model.atom_attention",
            "promera.model.transformers",
        ),
    ),
    (
        "bioemu2",
        "ariax_formers.plugins.bioemu2",
        (
            "bioemu2.model.bioemu2",
            "bioemu2.model.pairmixer",
            "bioemu2.model.msa",
            "bioemu2.model.denoiser",
            "bioemu2.model.dual_stream",
        ),
    ),
    (
        "chai1_eager",
        "ariax_formers.plugins.chai1_eager",
        (
            "chai_lab.model.chai1",
            "chai_lab.models.trunk",
            "chai_lab.models.diffusion",
            "chai_lab.models.esm",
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
