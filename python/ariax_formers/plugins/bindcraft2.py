# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-patch plugin for BindCraft2 (Phase 1)."""
from __future__ import annotations

import importlib
import sys

from ariax_formers.core import backends as afm_backends
from ariax_formers.core.patch_manager import PATCH_MANAGER
from ariax_formers.plugins import PatchResult, register_plugin, should_skip_candidate_module
from ariax_formers.plugins._af2_common import Af2PatchPlugin


def _is_bindcraft_loaded() -> bool:
    for key in ("bindcraft", "bindcraft.af"):
        if sys.modules.get(key) is not None:
            return True
    return any(
        k.startswith("bindcraft.") and mod is not None
        for k, mod in list(sys.modules.items())
    )


class BindCraft2Plugin(Af2PatchPlugin):
    name = "bindcraft2"
    root_package = "bindcraft"
    trigger_modules = (
        "bindcraft.af.alphafold.model.modules_multimer",
        "bindcraft.af.alphafold.model.modules",
        "bindcraft.af.alphafold.model.model",
    )
    outer_model_module = "bindcraft.af.alphafold.model.model"
    extra_outer_hooks = ()
    module_names = (
        "bindcraft.af.alphafold.model.modules_multimer",
        "bindcraft.af.alphafold.model.modules",
    )
    folding_module_names = (
        "bindcraft.af.alphafold.model.folding_multimer",
        "bindcraft.af.alphafold.model.folding",
    )

    def patch(self, *, strict: bool = False, allow_import: bool = False) -> PatchResult:
        with PATCH_MANAGER.install_guard(self.name) as entered:
            if not entered:
                return PatchResult(
                    self.name,
                    active=bool(self._active),
                    reason="already_patched" if self._active else "installing",
                    patched_symbols=tuple(self._patched_symbols),
                )
            if should_skip_candidate_module(self.root_package):
                return PatchResult(self.name, active=False, reason="explicit_api")
            if allow_import and sys.modules.get(self.root_package) is None:
                try:
                    importlib.import_module(self.root_package)
                except ImportError:
                    pass
                if should_skip_candidate_module(self.root_package):
                    return PatchResult(self.name, active=False, reason="explicit_api")
            if not allow_import and not _is_bindcraft_loaded():
                return PatchResult(self.name, active=False, reason="bindcraft_not_loaded")
            bname = afm_backends.configured_backend()
            yield_host, yield_reason = afm_backends.host_native_accel_detected(self.name, bname)
            if yield_host:
                return PatchResult(self.name, active=False, reason=f"yielded_to_host:{yield_reason}")
            return self._patch_inner(strict=strict, allow_bindcraft=allow_import)


PLUGIN = register_plugin(BindCraft2Plugin())
