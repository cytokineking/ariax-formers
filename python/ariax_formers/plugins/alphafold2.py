# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-patch plugin for ``google-deepmind/alphafold`` and ``manifoldbio/mber-open`` (Phase 1)."""
from __future__ import annotations

from ariax_formers.core import env as afm_env
from ariax_formers.plugins import PatchResult, get_plugin, register_plugin, should_skip_candidate_module
from ariax_formers.plugins._af2_common import Af2PatchPlugin, is_module_available, strict_mode


class AlphaFold2Plugin(Af2PatchPlugin):
    name = "alphafold2"
    root_package = "alphafold"
    trigger_modules = (
        "alphafold.model.modules_multimer",
        "alphafold.model.modules",
        "alphafold.model.model",
        "mber.models.alphafold.model.modules_multimer",
        "mber.models.alphafold.model.modules",
        "mber.models.alphafold.model.model",
    )
    outer_model_module = "alphafold.model.model"
    extra_outer_hooks = (
        ("mber.models.alphafold.model.model", "RunModel", "__init__", "run_model_init"),
        ("mber.models.alphafold.model.model", "RunModel", "predict", "run_model_predict"),
    )
    module_names = (
        "alphafold.model.modules_multimer",
        "alphafold.model.modules",
        "mber.models.alphafold.model.modules_multimer",
        "mber.models.alphafold.model.modules",
    )
    folding_module_names = (
        "alphafold.model.folding_multimer",
        "alphafold.model.folding",
        "mber.models.alphafold.model.folding_multimer",
        "mber.models.alphafold.model.folding",
    )

    def _colabfold_active(self) -> bool:
        try:
            return bool(get_plugin("colabfold").active)
        except KeyError:
            return False

    def _precheck_available(self, *, strict: bool) -> PatchResult | None:
        if not afm_env.native_trunk_enabled():
            return PatchResult(self.name, active=False, reason="disabled_by_env")
        has_af = is_module_available("alphafold")
        has_mber = is_module_available("mber")
        cf_active = self._colabfold_active()
        af_explicit = should_skip_candidate_module("alphafold")
        mber_explicit = should_skip_candidate_module("mber")

        if cf_active and not has_mber:
            return PatchResult(self.name, active=False, reason="superseded_by_colabfold")
        if not has_af and not has_mber:
            if af_explicit or mber_explicit:
                return PatchResult(self.name, active=False, reason="explicit_api")
            msg = "package_not_installed"
            if strict_mode(strict):
                raise RuntimeError(f"ariax-formers[{self.name}] unavailable: {msg}")
            return PatchResult(self.name, active=False, reason=msg)
        can_af = has_af and not cf_active and not af_explicit
        can_mber = has_mber and not mber_explicit
        if not can_af and not can_mber:
            reason = "superseded_by_colabfold" if (has_af and cf_active and not has_mber) else "explicit_api"
            return PatchResult(self.name, active=False, reason=reason)
        return None

    def _apply_seams(self, *, strict: bool, allow_bindcraft: bool = False) -> bool:
        can_af = (
            is_module_available("alphafold")
            and not self._colabfold_active()
            and not should_skip_candidate_module("alphafold")
        )
        can_mber = (
            is_module_available("mber")
            and not should_skip_candidate_module("mber")
        )
        outer = self.outer_model_module if can_af else ""
        extra = tuple(
            hook for hook in self.extra_outer_hooks
            if (can_mber if hook[0].startswith("mber.") else can_af)
        )
        mods = tuple(
            m for m in self.module_names
            if (can_mber if m.startswith("mber.") else can_af)
        )
        fmods = tuple(
            m for m in self.folding_module_names
            if (can_mber if m.startswith("mber.") else can_af)
        )
        return self._apply_seams_for(
            outer_model_module=outer,
            extra_outer_hooks=extra,
            module_names=mods,
            folding_module_names=fmods,
            strict=strict,
            allow_bindcraft=allow_bindcraft,
        )


PLUGIN = register_plugin(AlphaFold2Plugin())
