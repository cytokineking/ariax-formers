# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU tests for Wave 14.5 UX polish deliverables."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types

import pytest

import ariax_formers as afm
from ariax_formers import cli
from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.plugins import alphafold3 as af3_plugin

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = str(REPO_ROOT / "python")


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "AFM_DISABLE",
        "AFM_BACKEND",
        "AFM_PRECISION",
        "AFM_VERBOSE",
        "AFM_AUTO_PATCH",
        "AFM_AUTO_PATCH_STRICT",
    ):
        env.pop(key, None)
    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p]
    if PYTHON_DIR not in parts:
        parts.insert(0, PYTHON_DIR)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _load_pyproject_optional_deps() -> dict[str, list[str]]:
    raw = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import tomllib  # type: ignore[import-not-found]
    except ImportError:
        deps: dict[str, list[str]] = {}
        sec = re.search(r"\[project\.optional-dependencies\](.*?)(?:\n\[|\Z)", raw, re.DOTALL)
        assert sec is not None
        for m in re.finditer(r"^([A-Za-z0-9_-]+)\s*=\s*\[(.*?)\]", sec.group(1), re.MULTILINE | re.DOTALL):
            deps[m.group(1)] = re.findall(r'"([^"]+)"', m.group(2))
        return deps
    data = tomllib.loads(raw)
    return dict(data["project"]["optional-dependencies"])


def test_cli_activate_deactivate_primary_and_aliases(monkeypatch, capsys, tmp_path: Path):
    sp = tmp_path / "venv" / "site-packages"
    pth = sp / cli.AUTOLOAD_PTH_NAME

    # Primary activate (human output) clearly documents persistence, deactivate, and AFM_DISABLE=1.
    assert cli.main(["activate", "--site-packages", str(sp)]) == 0
    out_act = capsys.readouterr().out
    assert pth.is_file()
    pth_text = pth.read_text(encoding="utf-8")
    assert "ariax-formers activate/deactivate" in pth_text
    assert "AFM_DISABLE=1" in pth_text
    assert "persists in the active virtualenv" in out_act
    assert f"site-packages/{cli.AUTOLOAD_PTH_NAME}" in out_act
    assert "ariax-formers deactivate" in out_act
    assert "AFM_DISABLE=1" in out_act

    # Doctor human output shows deactivate when installed.
    assert cli.main(["doctor", "--site-packages", str(sp)]) == 0
    doc_on = capsys.readouterr().out
    assert "ariax-formers deactivate" in doc_on

    # Primary deactivate (human output) removes .pth and is idempotent.
    assert cli.main(["deactivate", "--site-packages", str(sp)]) == 0
    out_deact = capsys.readouterr().out
    assert not pth.exists()
    assert "deactivated" in out_deact
    assert cli.main(["deactivate", "--site-packages", str(sp)]) == 0
    assert "already deactivated" in capsys.readouterr().out

    # Doctor human output recommends activate when not installed.
    assert cli.main(["doctor", "--site-packages", str(sp)]) == 0
    doc_off = capsys.readouterr().out
    assert "ariax-formers activate" in doc_off

    # --json mode emits structured payloads without human banner.
    assert cli.main(["activate", "--site-packages", str(sp), "--json"]) == 0
    act_json = json.loads(capsys.readouterr().out)
    assert act_json["action"] == "activate"
    assert act_json["persistent"] is True
    assert act_json["bypass_env"] == "AFM_DISABLE=1"
    assert act_json["deactivate_command"].startswith("ariax-formers deactivate")
    assert pth.is_file()

    assert cli.main(["deactivate", "--site-packages", str(sp), "--json"]) == 0
    deact_json = json.loads(capsys.readouterr().out)
    assert deact_json["action"] == "deactivate"
    assert deact_json["removed"] is True
    assert not pth.exists()

    # Backward-compatible aliases `enable` / `disable` continue working identically.
    assert cli.main(["enable", "--site-packages", str(sp)]) == 0
    assert pth.is_file()
    out_en = capsys.readouterr().out
    assert "persists in the active virtualenv" in out_en
    assert "ariax-formers deactivate" in out_en
    assert "AFM_DISABLE=1" in out_en
    assert cli.main(["disable", "--site-packages", str(sp)]) == 0
    assert not pth.exists()

    # Help text promotes activate/deactivate and documents aliases + AFM_DISABLE=1.
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "activate" in help_text
    assert "deactivate" in help_text
    assert "AFM_DISABLE=1" in help_text
    assert help_text.index("activate") < help_text.index("doctor")

    # Inactive user site-packages error recommends `ariax-formers activate`.
    monkeypatch.setattr(cli.site, "ENABLE_USER_SITE", False)
    assert cli.main(["activate", "--user"]) == 1
    err = capsys.readouterr().err
    assert "ariax-formers activate" in err


def test_python_api_deactivate_unpatches_and_detaches_hooks(monkeypatch):
    assert "deactivate" in afm.__all__
    afm_hook.remove_lazy_hooks()

    class _FakePairFormerIteration:
        with_single = True

        def __call__(self, act, pair_mask, single_act=None, seq_mask=None):
            return ("stock", act, single_act)

    orig_call = _FakePairFormerIteration.__call__
    mod_modules = types.ModuleType("alphafold3.model.network.modules")
    mod_modules.PairFormerIteration = _FakePairFormerIteration
    monkeypatch.setitem(sys.modules, "alphafold3", types.ModuleType("alphafold3"))
    monkeypatch.setitem(sys.modules, "alphafold3.model", types.ModuleType("alphafold3.model"))
    monkeypatch.setitem(sys.modules, "alphafold3.model.network", types.ModuleType("alphafold3.model.network"))
    monkeypatch.setitem(sys.modules, "alphafold3.model.network.modules", mod_modules)

    for key in ("AFM_DISABLE", "AFM_BACKEND", "AFM_PRECISION", "AFM_AUTO_PATCH_STRICT", "AFM_VERBOSE"):
        monkeypatch.delenv(key, raising=False)

    af3_plugin.unpatch_alphafold3()
    try:
        res = afm.activate(backend="tpu", precision="exact", targets={"alphafold3"})
        assert res["alphafold3"].active is True
        assert _FakePairFormerIteration.__call__ is not orig_call
        assert any(isinstance(f, afm_hook._AriaxAutoPatchFinder) for f in sys.meta_path)

        deact = afm.deactivate()
        assert deact["removed_hooks"] >= 1
        assert deact["unpatched"]["alphafold3"].active is False
        assert _FakePairFormerIteration.__call__ is orig_call
        assert not any(isinstance(f, afm_hook._AriaxAutoPatchFinder) for f in sys.meta_path)
        assert "AFM_BACKEND" not in os.environ
        assert "AFM_PRECISION" not in os.environ

        # Idempotent second call.
        deact2 = afm.deactivate()
        assert deact2["removed_hooks"] == 0
        assert not any(isinstance(f, afm_hook._AriaxAutoPatchFinder) for f in sys.meta_path)

        # accelerated() context manager still cleanly restores prior state on exit.
        with pytest.raises(RuntimeError, match="unwind"):
            with afm.accelerated(backend="tpu", precision="exact", targets={"alphafold3"}):
                assert _FakePairFormerIteration.__call__ is not orig_call
                assert any(isinstance(f, afm_hook._AriaxAutoPatchFinder) for f in sys.meta_path)
                raise RuntimeError("unwind")
        assert _FakePairFormerIteration.__call__ is orig_call
        assert not any(isinstance(f, afm_hook._AriaxAutoPatchFinder) for f in sys.meta_path)
    finally:
        afm.deactivate()


def test_python_deactivate_zero_heavy_imports_subprocess():
    code = (
        "import json, sys; "
        "import ariax_formers as afm; "
        "r0 = afm.deactivate(); "
        "assert r0 == {'unpatched': {}, 'removed_hooks': 0}, r0; "
        "assert 'jax' not in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "assert 'numpy' not in sys.modules; "
        "assert 'ariax_formers.plugins' not in sys.modules; "
        "from ariax_formers._hook.sitecustomize import install_lazy_hooks; "
        "f = install_lazy_hooks(default_auto=True); "
        "assert f is not None; "
        "r1 = afm.deactivate(); "
        "assert r1['removed_hooks'] == 1, r1; "
        "assert not any(type(x).__name__ == '_AriaxAutoPatchFinder' for x in sys.meta_path); "
        "assert 'jax' not in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "assert 'numpy' not in sys.modules; "
        "assert 'ariax_formers.plugins' not in sys.modules; "
        "print(json.dumps({'ok': True}))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip()) == {"ok": True}


def test_python_deactivate_detaches_toplevel_sitecustomize_hook():
    hook_dir = str(REPO_ROOT / "python" / "ariax_formers" / "_hook")
    env = _clean_env()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([hook_dir, existing_pp]) if existing_pp else hook_dir
    env["AFM_AUTO_PATCH"] = "auto"

    code = (
        "import json, sys; "
        "assert 'sitecustomize' in sys.modules; "
        "assert any(type(x).__name__ == '_AriaxAutoPatchFinder' for x in sys.meta_path); "
        "import ariax_formers as afm; "
        "r = afm.deactivate(); "
        "assert r['removed_hooks'] >= 1, r; "
        "assert not any(type(x).__name__ == '_AriaxAutoPatchFinder' for x in sys.meta_path); "
        "assert 'jax' not in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "assert 'numpy' not in sys.modules; "
        "print(json.dumps({'ok': True, 'removed': r['removed_hooks']}))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip())
    assert payload["ok"] is True
    assert payload["removed"] >= 1


def test_pyproject_cuda_extra_does_not_pull_jax():
    extras = _load_pyproject_optional_deps()
    assert "cuda" in extras
    assert "jax-cuda" in extras
    assert "torch" in extras
    assert "metal" in extras
    assert "tpu" in extras

    assert all("jax" not in dep.lower() for dep in extras["cuda"]), extras["cuda"]
    assert all("jax" not in dep.lower() for dep in extras["torch"]), extras["torch"]
    assert any("jax[cuda12]" in dep.lower() for dep in extras["jax-cuda"]), extras["jax-cuda"]
    assert any("dm-haiku" in dep.lower() for dep in extras["jax-cuda"]), extras["jax-cuda"]


def test_readme_and_pipeline_guide_ux_wording():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    adv = (REPO_ROOT / "docs" / "ADVANCED_USAGE.md").read_text(encoding="utf-8")
    guide = (REPO_ROOT / "docs" / "PIPELINE_INTEGRATION_GUIDE.md").read_text(encoding="utf-8")

    # README Quickstart leads with plain `pip install ariax-formers` -> activate -> deactivate.
    qs_idx = readme.index("## Quickstart")
    plain_idx = readme.index("pip install ariax-formers", qs_idx)
    act_idx = readme.index("ariax-formers activate", qs_idx)
    deact_idx = readme.index("ariax-formers deactivate", qs_idx)
    assert plain_idx < act_idx < deact_idx
    assert "AFM_DISABLE=1" in readme[qs_idx:]
    assert "docs/ADVANCED_USAGE.md" in readme[qs_idx:]
    assert "docs/PIPELINE_INTEGRATION_GUIDE.md" in readme[qs_idx:]

    # Advanced Usage documents plain install before extras, plus multi-backend & wrapper CLIs.
    adv_plain = adv.index("pip install ariax-formers")
    adv_jax_cuda = adv.index('pip install "ariax-formers[jax-cuda]"')
    assert adv_plain < adv_jax_cuda
    assert "ariax-accel" in adv
    assert "[metal]" in adv
    assert "[tpu]" in adv

    # README highlights unmodified default usage; Pipeline Integration Guide documents eval/no_grad/BF16 & fail-open.
    assert "boltz predict" in readme
    assert "Protein-Hunter" in readme
    assert "fail-open" in readme.lower() or "fail open" in readme.lower()

    for token in (
        "boltz predict",
        "model.eval()",
        "torch.no_grad()",
        "torch.inference_mode()",
        "torch.autocast",
        "BF16",
        "Protein-Hunter",
        "ariax-formers activate",
        "ariax-formers deactivate",
        "conversion_stats(model)",
        "__ariax_formers_explicit_api__",
        "For AI Coding Agents",
    ):
        assert token in guide, f"PIPELINE_INTEGRATION_GUIDE.md missing {token!r}"
    assert "fail open" in guide.lower()
