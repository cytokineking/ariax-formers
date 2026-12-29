# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Zero-patch plugin for ``google-deepmind/alphafold`` (Phase 1)."""
from __future__ import annotations

from ariax_formers.plugins import PatchResult, get_plugin, register_plugin
from ariax_formers.plugins._af2_common import Af2PatchPlugin


class AlphaFold2Plugin(Af2PatchPlugin):
    name = "alphafold2"
    root_package = "alphafold"
    trigger_modules = (
        "alphafold.model.modules_multimer",
        "alphafold.model.modules",
    )
    outer_model_module = "alphafold.model.model"
    module_names = (
        "alphafold.model.modules_multimer",
        "alphafold.model.modules",
    )
    folding_module_names = (
        "alphafold.model.folding_multimer",
        "alphafold.model.folding",
    )

    def _precheck_available(self, *, strict: bool) -> PatchResult | None:
        # Yield cleanly to ColabFold when ColabFold already owns alphafold.model.*.
        try:
            cf = get_plugin("colabfold")
            if cf.active:
                return PatchResult(self.name, active=False, reason="superseded_by_colabfold")
        except KeyError:
            pass
        return super()._precheck_available(strict=strict)


PLUGIN = register_plugin(AlphaFold2Plugin())
