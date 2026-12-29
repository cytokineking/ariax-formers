# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU tests for the clean 2-tier Layer-2 architecture (no Layer-3 presets)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import ariax_formers as afm
from ariax_formers import cli
from ariax_formers import plugins as afm_plugins
from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import backends as afm_backends

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_default_layer2_triggers_and_exact_parity():
    static = afm_hook._STATIC_TRIGGER_NAMES
    assert "boltz_ph.model_utils" not in static
    assert "boltz_ph.pipeline" not in static
    assert "esmfold2_pipeline.design.plm" not in static
    assert "esmfold2_pipeline.esm_adapter.resident_blocks" not in static
    assert "esmfold2_pipeline.validation.protenix" not in static
    assert "functions.cuda_utils" not in static
    assert "bindcraft.af2" not in static
    assert "model_utils" not in static
    assert static["LigandMPNN.model_utils"] == ("mpnn",)
    assert static["protein_mpnn_utils"] == ("mpnn",)
    assert static["esm.layers.transformer_stack"] == ("esmc",)
    assert static["transformers.models.esmc.modeling_esmc"] == ("esmc",)
    assert static["transformers.models.esmfold2.modeling_esmfold2_common"] == ("esmfold2",)

    default_triggers = afm_hook._resolve_triggers(None)
    assert set(default_triggers.keys()) == set(static.keys())
    live_default = {k: tuple(n for n, _ in v) for k, v in afm_plugins.ordered_trigger_map().items()}
    assert live_default == static


def test_esm_layer2_plugins_patch_hf_esmc_and_esmfold2_classes(monkeypatch):
    from ariax_formers.plugins import esmc as esmc_plugin
    from ariax_formers.plugins import esmfold2 as esmfold2_plugin

    monkeypatch.setenv("AFM_BACKEND", "cuda")
    monkeypatch.delenv("AFM_DISABLE", raising=False)

    fake_esmc_mod = types.ModuleType("transformers.models.esmc.modeling_esmc")

    class _FakeTransformerStack:
        def forward(self, x):
            return x

    orig_ts_fwd = _FakeTransformerStack.forward
    fake_esmc_mod.TransformerStack = _FakeTransformerStack

    fake_ef2_mod = types.ModuleType("transformers.models.esmfold2.modeling_esmfold2_common")

    class _FakeFoldingTrunk:
        def forward(self, z):
            return z

    orig_ft_fwd = _FakeFoldingTrunk.forward
    fake_ef2_mod.FoldingTrunk = _FakeFoldingTrunk

    monkeypatch.setitem(sys.modules, "transformers", types.ModuleType("transformers"))
    monkeypatch.setitem(sys.modules, "transformers.models", types.ModuleType("transformers.models"))
    monkeypatch.setitem(sys.modules, "transformers.models.esmc", types.ModuleType("transformers.models.esmc"))
    monkeypatch.setitem(sys.modules, "transformers.models.esmc.modeling_esmc", fake_esmc_mod)
    monkeypatch.setitem(sys.modules, "transformers.models.esmfold2", types.ModuleType("transformers.models.esmfold2"))
    monkeypatch.setitem(sys.modules, "transformers.models.esmfold2.modeling_esmfold2_common", fake_ef2_mod)

    esmc_plugin.unpatch_esmc()
    esmfold2_plugin.unpatch_esmfold2()
    try:
        res_esmc = esmc_plugin.patch_esmc()
        assert res_esmc.active is True
        assert "transformers.models.esmc.modeling_esmc.TransformerStack.forward" in res_esmc.patched_symbols
        assert _FakeTransformerStack.forward is not orig_ts_fwd

        res_ef2 = esmfold2_plugin.patch_esmfold2()
        assert res_ef2.active is True
        assert "transformers.models.esmfold2.modeling_esmfold2_common.FoldingTrunk.forward" in res_ef2.patched_symbols
        assert _FakeFoldingTrunk.forward is not orig_ft_fwd
    finally:
        esmc_plugin.unpatch_esmc()
        esmfold2_plugin.unpatch_esmfold2()
    assert _FakeTransformerStack.forward is orig_ts_fwd
    assert _FakeFoldingTrunk.forward is orig_ft_fwd


def test_doctor_and_cli_no_presets(monkeypatch, capsys, tmp_path: Path):
    def _mock_probe():
        return {
            "platform": "linux",
            "machine": "x86_64",
            "jax_installed": True,
            "torch_installed": True,
            "disabled": False,
            "configured_backend": "auto",
            "configured_precision": "exact",
            "active_backend": "cuda",
            "accelerators": [
                {"kind": "cuda", "available": True, "name": "RTX PRO 6000", "arch": "sm_120", "version": "12.8", "details": "sm_120"},
                {"kind": "cpu", "available": True, "name": "CPU", "arch": "x86_64", "version": None, "details": "fallback"},
            ],
            "recommendations": [],
        }

    monkeypatch.setattr(afm_backends, "probe_accelerators", _mock_probe)
    sp = tmp_path / "site-packages"
    sp.mkdir()

    capsys.readouterr()
    assert cli.main(["doctor", "--json", "--site-packages", str(sp)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert "presets" not in data
    tools_by_name = {t["tool"]: t for t in data["tools"]}
    assert "freebindcraft" not in tools_by_name
    assert "protein-hunter" not in tools_by_name
    assert tools_by_name["esmfold2"]["layer"] == 2
    assert "opt_in_preset" not in tools_by_name["esmfold2"]

    capsys.readouterr()
    assert cli.main(["doctor", "--site-packages", str(sp)]) == 0
    text = capsys.readouterr().out
    assert "Layer-2 neural-network module acceleration" in text
    assert "Opt-In Pipeline Presets" not in text
    assert "--preset" not in text


def test_docs_style_and_links():
    guide = REPO_ROOT / "docs" / "PIPELINE_INTEGRATION_GUIDE.md"
    adv = REPO_ROOT / "docs" / "ADVANCED_USAGE.md"
    readme = REPO_ROOT / "README.md"
    assert guide.is_file()
    assert adv.is_file()
    guide_text = guide.read_text(encoding="utf-8")
    adv_text = adv.read_text(encoding="utf-8")
    readme_text = readme.read_text(encoding="utf-8")

    for name, text in (("guide", guide_text), ("advanced", adv_text), ("readme", readme_text)):
        low = text.lower()
        assert "clean-room" not in low, name
        for banned in ("track h8", "wave-3", "wave 3", "sprint", "/users/", "/home/", "--preset", "afm_preset"):
            assert banned not in low, (name, banned)
    assert "docs/PIPELINE_INTEGRATION_GUIDE.md" in readme_text
    assert "docs/ADVANCED_USAGE.md" in readme_text
    assert "--verify" in adv_text
    assert "get_dispatch_stats" in guide_text
    assert "AFM_VERIFY=1" in guide_text
    assert "atom_context_num" in guide_text
    assert "load_state_dict" in guide_text
