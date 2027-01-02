# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-patch plugin for ``sokrypton/ColabDesign`` (Phase 1)."""
from __future__ import annotations

from ariax_formers.plugins import register_plugin
from ariax_formers.plugins._af2_common import Af2PatchPlugin


class ColabDesignPlugin(Af2PatchPlugin):
    name = "colabdesign"
    root_package = "colabdesign"
    sibling_roots = ("custom_design", "src.custom_design")
    trigger_modules = (
        "colabdesign.af.alphafold.model.modules_multimer",
        "colabdesign.af.alphafold.model.modules",
        "colabdesign.af.alphafold.model.model",
        "colabdesign.af.model",
        "custom_design.colabdesign.af.model",
        "src.custom_design.colabdesign.af.model",
    )
    outer_model_module = "colabdesign.af.alphafold.model.model"
    extra_outer_hooks = (
        ("colabdesign.af.model", "mk_af_model", "_get_model", "colabdesign_get_model"),
        ("custom_design.colabdesign.af.model", "mk_custom_af_model", "_get_model", "colabdesign_get_model"),
        ("src.custom_design.colabdesign.af.model", "mk_custom_af_model", "_get_model", "colabdesign_get_model"),
    )
    module_names = (
        "colabdesign.af.alphafold.model.modules_multimer",
        "colabdesign.af.alphafold.model.modules",
    )
    folding_module_names = (
        "colabdesign.af.alphafold.model.folding_multimer",
        "colabdesign.af.alphafold.model.folding",
    )


PLUGIN = register_plugin(ColabDesignPlugin())
