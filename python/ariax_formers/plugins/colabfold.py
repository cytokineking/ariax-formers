# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Zero-patch plugin for ``sokrypton/ColabFold`` (Phase 1)."""
from __future__ import annotations

from ariax_formers.plugins import register_plugin
from ariax_formers.plugins._af2_common import Af2PatchPlugin


class ColabFoldPlugin(Af2PatchPlugin):
    name = "colabfold"
    root_package = "colabfold"
    trigger_modules = (
        "colabfold.alphafold.models",
        "alphafold.model.modules_multimer",
        "alphafold.model.modules",
    )
    outer_model_module = "alphafold.model.model"
    extra_outer_hooks = (
        ("colabfold.alphafold.models", "", "load_models_and_params", "load_models_and_params"),
    )
    module_names = (
        "alphafold.model.modules_multimer",
        "alphafold.model.modules",
    )
    folding_module_names = (
        "alphafold.model.folding_multimer",
        "alphafold.model.folding",
    )


PLUGIN = register_plugin(ColabFoldPlugin())
