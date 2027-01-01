# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Tests enforcing the clean 2-tier architecture.

Verifies:
  1. Removed legacy Layer-3 modules do not exist and are not exported anywhere.
  2. No --preset CLI flag, AFM_PRESET handling, enable_preset/list_presets,
     or discover_presets APIs remain.
  3. mpnn plugin is promoted to layer == 2, uses PATCH_MANAGER, does NOT
     auto-trigger on bare "model_utils", and never eagerly imports "model_utils".
  4. Generic tool-agnostic __ariax_formers_explicit_api__ = 1 opt-out works
     cleanly across bindcraft2, colabdesign, boltz2, mpnn, esmfold2, and esmc
     with zero hardcoded host-package submodule probes.
  5. Zero eager jax / torch imports on `import ariax_formers` and exact parity
     between _STATIC_TRIGGER_NAMES and ordered_trigger_map().
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import subprocess
import sys
import types

import pytest

import ariax_formers as afm
from ariax_formers import cli
from ariax_formers import plugins as afm_plugins
from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import backends as afm_backends
from ariax_formers.core import env as afm_env
from ariax_formers.core.patch_manager import PATCH_MANAGER

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_deleted_layer3_modules_and_exports_absent() -> None:
    plugins_dir = REPO_ROOT / "python" / "ariax_formers" / "plugins"
    for removed_mod in ("freebindcraft", "protein_hunter", "esmfold2_pipeline"):
        assert not (plugins_dir / f"{removed_mod}.py").exists()
        assert removed_mod not in afm.list_plugins()
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(f"ariax_formers.plugins.{removed_mod}")
        with pytest.raises(KeyError):
            afm_plugins.get_plugin(removed_mod)

    removed_top = (
        "HallucinationSession",
        "enable_preset",
        "list_presets",
        "patch_freebindcraft",
        "patch_protein_hunter",
        "unpatch_protein_hunter",
        "get_protein_hunter_stats",
        "patch_esmfold2_pipeline",
        "unpatch_esmfold2_pipeline",
        "get_esmfold2_pipeline_stats",
    )
    for sym in removed_top:
        assert not hasattr(afm, sym), sym
        assert sym not in afm.__all__, sym

    for sym in (
        "HallucinationSession",
        "patch_protein_hunter",
        "unpatch_protein_hunter",
        "get_protein_hunter_stats",
        "patch_esmfold2_pipeline",
        "unpatch_esmfold2_pipeline",
        "get_esmfold2_pipeline_stats",
    ):
        assert not hasattr(afm_plugins, sym), sym
        assert sym not in afm_plugins.__all__, sym

    assert not hasattr(afm_backends, "discover_presets")
    assert not hasattr(afm_env, "list_presets")
    assert not hasattr(afm_env, "PRESET_PLUGINS")
    assert not hasattr(afm_hook, "_PRESET_PLUGINS")


def test_no_preset_cli_flag_and_doctor_clean(monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path) -> None:
    assert cli.accel_main(["--print-env", "python3", "-c", "pass"]) == 0
    env_payload = json.loads(capsys.readouterr().out)
    assert "AFM_PRESET" not in env_payload

    with pytest.raises(SystemExit) as exc_info:
        cli.accel_main(["--preset", "protein-hunter", "--print-env"])
    assert exc_info.value.code == 2

    def _mock_probe():
        return {
            "platform": "linux",
            "machine": "x86_64",
            "jax_installed": False,
            "torch_installed": True,
            "disabled": False,
            "configured_backend": "auto",
            "configured_precision": "exact",
            "active_backend": "cuda",
            "accelerators": [],
            "recommendations": [],
        }

    monkeypatch.setattr(afm_backends, "probe_accelerators", _mock_probe)
    sp = tmp_path / "site-packages"
    sp.mkdir()
    capsys.readouterr()
    assert cli.main(["doctor", "--json", "--site-packages", str(sp)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "presets" not in report
    tool_names = {row["tool"] for row in report["tools"]}
    assert "freebindcraft" not in tool_names
    assert "protein-hunter" not in tool_names


def test_static_triggers_exact_parity_and_no_tc2_fbc_triggers() -> None:
    static = afm_hook._STATIC_TRIGGER_NAMES
    dyn = {k: tuple(n for n, _ in v) for k, v in afm_plugins.ordered_trigger_map().items()}
    assert static == dyn
    for forbidden in (
        "bindcraft.af2",
        "functions.cuda_utils",
        "model_utils",
        "pipeline",
        "boltz_ph.model_utils",
        "boltz_ph.pipeline",
        "esmfold2_pipeline.design.plm",
        "esmfold2_pipeline.esm_adapter.resident_blocks",
        "esmfold2_pipeline.validation.protenix",
    ):
        assert forbidden not in static, forbidden
    assert static["LigandMPNN.model_utils"] == ("mpnn",)
    assert static["protein_mpnn_utils"] == ("mpnn",)

    # No Layer-3 hooks remain on colabdesign / bindcraft2 plugins.
    from ariax_formers.plugins import bindcraft2, colabdesign, _af2_common

    assert not hasattr(_af2_common.Af2PatchPlugin, "reapply_on_top")
    assert not hasattr(_af2_common, "_wrap_colabdesign_prep_model")
    assert not hasattr(_af2_common, "_wrap_colabdesign_recycle")
    assert not hasattr(_af2_common, "_wrap_colabdesign_run")
    assert not hasattr(_af2_common, "_wrap_bindcraft_get_native_trunk_slab")
    assert [h[3] for h in colabdesign.PLUGIN.extra_outer_hooks] == [
        "colabdesign_get_model",
        "colabdesign_get_model",
        "colabdesign_get_model",
    ]
    assert bindcraft2.PLUGIN.extra_outer_hooks == ()


def test_mpnn_layer2_hardening_and_no_bare_model_utils_import(monkeypatch: pytest.MonkeyPatch) -> None:
    # Check lazy proxy before importing plugins.mpnn
    lazy_entry = afm_plugins.get_plugin("mpnn")
    assert lazy_entry.layer == 2
    assert "model_utils" not in lazy_entry.trigger_modules
    assert "protein_mpnn_utils" in lazy_entry.trigger_modules
    assert "LigandMPNN.model_utils" in lazy_entry.trigger_modules

    from ariax_formers.plugins import mpnn as mpnn_plugin

    assert afm_plugins.get_plugin("mpnn") is mpnn_plugin.PLUGIN
    assert mpnn_plugin.PLUGIN.layer == 2
    assert "model_utils" not in mpnn_plugin.PLUGIN.trigger_modules
    assert afm_plugins.status_report()["mpnn"]["layer"] == 2
    assert afm_plugins.status_report()["mpnn"]["default_auto"] is True

    # Ensure patch() never calls importlib.import_module("model_utils")
    real_import = importlib.import_module
    imported: list[str] = []

    def _spy_import(name: str, package: str | None = None):
        imported.append(name)
        if name == "model_utils":
            raise AssertionError("mpnn.patch() must NEVER eagerly import bare 'model_utils'")
        if name in ("LigandMPNN.model_utils", "protein_mpnn_utils"):
            raise ModuleNotFoundError(name)
        return real_import(name, package)

    class _AvailCuda:
        name = "cuda"
        backend_name = "cuda"

        def is_available(self) -> bool:
            return True

    monkeypatch.setattr(afm_backends, "_CUDA_BACKEND_FACTORY", lambda: _AvailCuda())
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delitem(sys.modules, "model_utils", raising=False)
    monkeypatch.setattr(importlib, "import_module", _spy_import)
    try:
        res_missing = mpnn_plugin.PLUGIN.patch()
        assert res_missing.active is False
        assert res_missing.reason == "mpnn_upstream_not_installed"
        assert "model_utils" not in imported

        # When bare model_utils IS already loaded with ProteinMPNN.sample, patch uses PATCH_MANAGER.
        fake_mu = types.ModuleType("model_utils")

        class _FakeMPNN:
            def sample(self, *a, **kw):
                return ("orig", a, kw)

        orig_sample = _FakeMPNN.sample
        fake_mu.ProteinMPNN = _FakeMPNN
        monkeypatch.setitem(sys.modules, "model_utils", fake_mu)
        res_ok = mpnn_plugin.PLUGIN.patch()
        assert res_ok.active is True
        assert PATCH_MANAGER.get_owner(_FakeMPNN, "sample") == "mpnn"
        assert _FakeMPNN.sample is not orig_sample

        mpnn_plugin.PLUGIN.unpatch()
        assert _FakeMPNN.sample is orig_sample
        assert PATCH_MANAGER.get_owner(_FakeMPNN, "sample") is None

        # AFM_DISABLE=1 disables mpnn.patch() cleanly.
        monkeypatch.setenv("AFM_DISABLE", "1")
        res_dis = mpnn_plugin.PLUGIN.patch()
        assert res_dis.active is False
        assert res_dis.reason == "disabled_by_env"
    finally:
        mpnn_plugin.PLUGIN.unpatch()
        monkeypatch.setattr(importlib, "import_module", real_import)


def test_generic_explicit_api_opt_out_across_plugins_and_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AFM_FORCE_OVERRIDE", raising=False)
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.setenv("AFM_BACKEND", "cuda")

    class _AvailCuda:
        name = "cuda"
        backend_name = "cuda"

        def is_available(self) -> bool:
            return True

    monkeypatch.setattr(afm_backends, "_CUDA_BACKEND_FACTORY", lambda: _AvailCuda())

    # No hardcoded host-package submodule probes remain.
    monkeypatch.setitem(sys.modules, "bindcraft._accel_metal", types.ModuleType("bindcraft._accel_metal"))
    monkeypatch.setitem(sys.modules, "bindcraft._engine", types.ModuleType("bindcraft._engine"))
    monkeypatch.setitem(sys.modules, "bindcraft.cuda_trunk", types.ModuleType("bindcraft.cuda_trunk"))
    assert afm_backends.host_native_accel_detected("bindcraft2", "metal") == (False, "none")
    assert afm_backends.host_native_accel_detected("bindcraft2", "cuda") == (False, "none")

    # Generic __ariax_formers_explicit_api__ = 1 opts out across all 6 plugin roots.
    for root_name in ("bindcraft", "colabdesign", "boltz", "protein_mpnn_utils", "esm", "transformers"):
        root = types.ModuleType(root_name)
        root.__ariax_formers_explicit_api__ = 1
        monkeypatch.setitem(sys.modules, root_name, root)
        assert afm_env.package_uses_explicit_api(root_name) is True
        assert afm_backends.host_native_accel_detected(root_name, "cuda") == (True, "explicit_api")
        assert afm_backends.host_native_accel_detected(root_name, "metal") == (True, "explicit_api")

    # sitecustomize finder skips explicit-api packages before find_spec / _on_loaded.
    finder = afm_hook._AriaxAutoPatchFinder(
        triggers={
            "bindcraft.af.alphafold.model.modules_multimer": [("bindcraft2", None)],
            "colabdesign.af.alphafold.model.modules_multimer": [("colabdesign", None)],
            "boltz.model.layers.pairformer": [("boltz2", None)],
            "protein_mpnn_utils": [("mpnn", None)],
            "transformers.models.esmfold2.modeling_esmfold2_common": [("esmfold2", None)],
            "esm.models.esmc.layers": [("esmc", None)],
        },
        strict=False,
    )
    for mod_name in (
        "bindcraft.af.alphafold.model.modules_multimer",
        "colabdesign.af.alphafold.model.modules_multimer",
        "boltz.model.layers.pairformer",
        "protein_mpnn_utils",
        "transformers.models.esmfold2.modeling_esmfold2_common",
        "esm.models.esmc.layers",
    ):
        assert finder.find_spec(mod_name, None) is None, mod_name

    # Direct plugin opt-out on bindcraft2, colabdesign, and mpnn.
    from ariax_formers.plugins import bindcraft2, colabdesign, mpnn as mpnn_plugin

    assert bindcraft2.PLUGIN.patch().reason == "explicit_api"
    assert colabdesign.PLUGIN.patch().reason == "explicit_api"
    assert mpnn_plugin.PLUGIN.patch().reason == "explicit_api"


def test_zero_eager_jax_torch_on_import() -> None:
    code = (
        "import sys, ariax_formers\n"
        "for mod in ('jax', 'torch', 'numpy'):\n"
        "    assert mod not in sys.modules, f'eager import: {mod}'\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env={"PYTHONPATH": str(REPO_ROOT / "python"), "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"
