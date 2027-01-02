# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Real end-to-end subprocess & disposable-venv tests for autopatch precedence (v1.1.3).

Exercises the real `ariax-formers activate/doctor/deactivate` CLI writing a real
`ariax_formers_autoload.pth` into a disposable virtualenv, real `ariax-accel --strict`,
real `AFM_AUTOLOAD=0` (including legacy v1.1.2 `.pth` files), real PyTorch
`model_a`/`model_b` `convert(verify=True)`/`unconvert()` coexistence, and real
installed upstream packages (Protenix, ColabDesign) when present in the environment.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import venv

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_PARENT = str(REPO_ROOT / "python")


def _clean_env(tmp_path: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in (
        "AFM_DISABLE",
        "AFM_AUTOLOAD",
        "AFM_AUTO_PATCH",
        "AFM_AUTO_PATCH_STRICT",
        "AFM_BACKEND",
        "AFM_PRECISION",
        "AFM_VERBOSE",
        "AFM_VERIFY",
        "AFM_NO_BANNER",
        "AFM_QUIET",
        "AFM_BANNER",
        "PYTHONPATH",
        "PYTHONUSERBASE",
    ):
        env.pop(k, None)
    env["TMPDIR"] = str(tmp_path)
    env["XDG_CACHE_HOME"] = str(tmp_path / "xdg_cache")
    env["AFM_NO_BANNER"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        env.update(extra)
    return env


def _make_disposable_pth_venv(
    tmp_path: Path,
    name: str,
    *,
    legacy_pth: bool = False,
) -> tuple[Path, Path]:
    """Create a disposable venv inheriting the current test interpreter's site-packages
    (read-only) with a real `ariax_formers_autoload.pth` pointing to this checkout."""
    venv_dir = tmp_path / f"venv_{name}"
    venv.EnvBuilder(system_site_packages=True, symlinks=True, with_pip=False).create(venv_dir)
    venv_py = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    sp = Path(
        subprocess.check_output(
            [str(venv_py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            text=True,
        ).strip()
    )
    parent_sp = Path(
        subprocess.check_output(
            [sys.executable, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            text=True,
        ).strip()
    )
    (sp / "00_checkout_ariax_formers.pth").write_text(
        f"import site, sys; site.addsitedir({str(parent_sp)!r}); sys.path.insert(0, {PKG_PARENT!r})\n",
        encoding="utf-8",
    )
    if legacy_pth:
        from ariax_formers import cli

        inner = cli._build_legacy_autoload_pth_inner(PKG_PARENT)
        content = "\n".join(cli._AUTOLOAD_PTH_HEADER_LINES) + f"\nimport os; exec({inner!r}, {{}})\n"
        (sp / cli.AUTOLOAD_PTH_NAME).write_text(content, encoding="utf-8")
    else:
        proc = subprocess.run(
            [str(venv_py), "-m", "ariax_formers", "activate", "--json"],
            env=_clean_env(tmp_path),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"activate failed:\n{proc.stdout}\n{proc.stderr}"
    return venv_py, sp


def _run_py(venv_py: Path, tmp_path: Path, code: str, *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [str(venv_py), "-c", code],
        env=_clean_env(tmp_path, extra_env),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc


def test_e2e_disposable_venv_cli_activate_autoload_and_legacy_pth(tmp_path: Path) -> None:
    """Real disposable venv CLI activate/doctor/deactivate + AFM_AUTOLOAD=0 (new & legacy v1.1.2 .pth)."""
    venv_py, sp = _make_disposable_pth_venv(tmp_path, "cli")
    pth_path = sp / "ariax_formers_autoload.pth"
    assert pth_path.is_file()

    # 1. doctor --json confirms real .pth is operational
    doc = subprocess.run(
        [str(venv_py), "-m", "ariax_formers", "doctor", "--json"],
        env=_clean_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert doc.returncode == 0, doc.stderr
    assert json.loads(doc.stdout)["autoloader"]["operational"] is True

    # 2. Fresh startup installs auto_pth finder with zero eager heavy imports
    _run_py(
        venv_py,
        tmp_path,
        "import sys; "
        "fs = [f for f in sys.meta_path if type(f).__name__ == '_AriaxAutoPatchFinder']; "
        "assert len(fs) == 1 and fs[0]._source == 'auto_pth', fs; "
        "assert 'torch' not in sys.modules and 'jax' not in sys.modules and 'numpy' not in sys.modules",
    )

    # 3. AFM_AUTOLOAD=0 suppresses real .pth without disabling explicit/native APIs
    _run_py(
        venv_py,
        tmp_path,
        "import sys; "
        "fs = [f for f in sys.meta_path if type(f).__name__ == '_AriaxAutoPatchFinder']; "
        "assert not fs, fs; "
        "import ariax_formers as afm; "
        "assert afm.core.env.autoload_enabled() is False; "
        "assert afm.core.env.native_trunk_enabled() is True",
        extra_env={"AFM_AUTOLOAD": "0"},
    )

    # 4. deactivate removes real .pth cleanly
    deact = subprocess.run(
        [str(venv_py), "-m", "ariax_formers", "deactivate", "--json"],
        env=_clean_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert deact.returncode == 0, deact.stderr
    assert json.loads(deact.stdout)["removed"] is True
    assert not pth_path.exists()

    # 5. Legacy v1.1.2 .pth obeys AFM_AUTOLOAD=0 even when AFM_AUTO_PATCH is set
    leg_py, leg_sp = _make_disposable_pth_venv(tmp_path, "legacy", legacy_pth=True)
    _run_py(
        leg_py,
        tmp_path,
        "import sys; "
        "fs = [f for f in sys.meta_path if type(f).__name__ == '_AriaxAutoPatchFinder']; "
        "assert not fs, fs",
        extra_env={"AFM_AUTOLOAD": "0", "AFM_AUTO_PATCH": "protenix"},
    )
    leg_deact = subprocess.run(
        [str(leg_py), "-m", "ariax_formers", "deactivate", "--json"],
        env=_clean_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert leg_deact.returncode == 0, leg_deact.stderr
    assert json.loads(leg_deact.stdout)["removed"] is True
    assert not (leg_sp / "ariax_formers_autoload.pth").exists()


def test_e2e_real_pth_strict_launcher_precision_and_af2_yield(tmp_path: Path) -> None:
    """Real .pth subprocess E2E: precision precedence, ariax-accel --strict exit 0, accelerated() rollback, & AF2 yield."""
    venv_py, sp = _make_disposable_pth_venv(tmp_path, "precedence")

    # Stage realistic importable upstream packages inside a temp site dir on disk
    # so real importlib loading + real .pth meta_path hooks fire end-to-end.
    pkg_dir = tmp_path / "fake_site"
    (pkg_dir / "protenix" / "model" / "modules").mkdir(parents=True)
    (pkg_dir / "protenix" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "protenix" / "model" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "protenix" / "model" / "modules" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "protenix" / "model" / "modules" / "pairformer.py").write_text(
        "class PairformerStack:\n    def forward(self, s, z, pair_mask=None): return s, z\n",
        encoding="utf-8",
    )
    (pkg_dir / "protenix" / "model" / "utils.py").write_text("FLAG = 1\n", encoding="utf-8")
    (pkg_dir / "colabdesign" / "af" / "alphafold" / "model").mkdir(parents=True)
    for rel in (
        "colabdesign/__init__.py",
        "colabdesign/af/__init__.py",
        "colabdesign/af/alphafold/__init__.py",
        "colabdesign/af/alphafold/model/__init__.py",
    ):
        (pkg_dir / rel).write_text("", encoding="utf-8")
    (pkg_dir / "colabdesign" / "af" / "alphafold" / "model" / "model.py").write_text(
        "class RunModel:\n    def __init__(self): pass\n    def predict(self, feat): return feat\n",
        encoding="utf-8",
    )
    (sp / "01_fake_site.pth").write_text(f"{str(pkg_dir)}\n", encoding="utf-8")

    # 1. Cold explicit patch_protenix(exact) before import under AFM_PRECISION=fast + real .pth
    _run_py(
        venv_py,
        tmp_path,
        "import ariax_formers as afm; from ariax_formers.plugins import protenix as px; "
        "r = afm.patch_protenix(precision_mode='exact', enable_frozen_bwd=False); "
        "assert r.active and px.PLUGIN.patch_source == 'explicit'; "
        "assert px.PLUGIN._precision_mode == 'exact' and px.PLUGIN._enable_frozen_bwd is False; "
        "import protenix.model.utils; "
        "assert px.PLUGIN._precision_mode == 'exact' and px.PLUGIN._enable_frozen_bwd is False",
        extra_env={"AFM_PRECISION": "fast"},
    )

    # 2. activate(precision='fast') -> explicit patch_protenix(exact) -> later trigger import preserves exact
    _run_py(
        venv_py,
        tmp_path,
        "import ariax_formers as afm; from ariax_formers.plugins import protenix as px; "
        "afm.activate(precision='fast'); "
        "afm.patch_protenix(precision_mode='exact', enable_frozen_bwd=False); "
        "import protenix.model.utils; "
        "assert px.PLUGIN._precision_mode == 'exact' and px.PLUGIN._enable_frozen_bwd is False",
    )

    # 3. Real ariax-accel --targets protenix --strict + cold explicit patch_protenix(exact) exits 0
    _run_py(
        venv_py,
        tmp_path,
        "from ariax_formers.cli import main_accel; "
        f"raise SystemExit(main_accel(['--targets', 'protenix', '--precision', 'fast', '--strict', '--', {str(venv_py)!r}, '-c', "
        "'import ariax_formers as afm; from ariax_formers.plugins import protenix as px; "
        "r = afm.patch_protenix(precision_mode=\"exact\"); assert r.active and px.PLUGIN._precision_mode == \"exact\"']))",
    )

    # 4. with afm.accelerated(): rollback preserves .pth auto_pth finder provenance
    _run_py(
        venv_py,
        tmp_path,
        "import sys, ariax_formers as afm\n"
        "with afm.accelerated(backend='cpu'): pass\n"
        "fs = [f for f in sys.meta_path if type(f).__name__ == '_AriaxAutoPatchFinder']\n"
        "assert len(fs) == 1 and fs[0]._source == 'auto_pth'\n"
        "afm.disable_autopatch('protenix')\n"
        "import protenix.model.modules.pairformer\n"
        "assert afm.get_status()['plugins']['protenix']['active'] is False\n",
    )

    # 5. AF2 real .pth yield: find_spec does NOT suppress, create_runtime() DOES suppress & preserves RunModel.predict
    _run_py(
        venv_py,
        tmp_path,
        "import importlib.util, ariax_formers as afm; from ariax_formers import af2; "
        "assert importlib.util.find_spec('ariax_formers.af2') is not None; "
        "_ = af2.metal_requested(); "
        "import colabdesign.af.alphafold.model.model as cd_m; "
        "assert afm.get_status()['plugins']['colabdesign']['active'] is True; "
        "custom = lambda self, feat: ('custom', feat); "
        "cd_m.RunModel.predict = custom; "
        "af2.create_runtime(reference=True); "
        "assert afm.get_status()['plugins']['colabdesign']['active'] is False; "
        "assert cd_m.RunModel.predict is custom",
    )


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("protenix") is None,
    reason="requires installed torch and protenix for live Protenix E2E",
)
def test_e2e_live_protenix_model_a_model_b_coexistence(tmp_path: Path) -> None:
    """Real Protenix PairformerStack in a disposable .pth venv: model_a (auto_pth) + model_b (convert + unconvert)."""
    venv_py, _sp = _make_disposable_pth_venv(tmp_path, "live_protenix")
    code = r"""
import copy, torch
import ariax_formers as afm
import ariax_formers.torch as afm_torch
from ariax_formers.core import patch_manager as pm
from protenix.model.modules.pairformer import PairformerStack

assert afm.get_status()["plugins"]["protenix"]["source"] == "auto_pth"
dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
torch.manual_seed(0)
base = PairformerStack(n_blocks=1, c_z=128, c_s=384, n_heads=16, dropout=0.0).to(device=dev, dtype=torch.float32).eval()
model_a = copy.deepcopy(base).eval()
model_b = copy.deepcopy(base).eval()

s = torch.randn(1, 16, 384, device=dev, dtype=torch.float32)
z = torch.randn(1, 16, 16, 128, device=dev, dtype=torch.float32)
mask = torch.ones(1, 16, 16, device=dev, dtype=torch.float32)

with torch.no_grad():
    model_a(s.clone(), z.clone(), mask)
    model_b(s.clone(), z.clone(), mask)
assert pm.get_instance_patch_source(model_a, "forward") == "auto_pth"
assert pm.get_instance_patch_source(model_b, "forward") == "auto_pth"

rep = afm_torch.convert(model_b, verify=True)
assert rep.total_converted == 1 and not rep.skipped
assert pm.get_instance_patch_owner(model_b, "forward") == "torch.convert"
assert pm.get_instance_patch_owner(model_a, "forward") == "protenix"

with torch.no_grad():
    model_b(s.clone(), z.clone(), mask)
if dev.type == "mps":
    cstats = afm_torch.conversion_stats(model_b)
    assert cstats["mps_kernel_hits"] >= 1, cstats

assert afm_torch.unconvert(model_b) >= 1
with torch.no_grad():
    model_b(s.clone(), z.clone(), mask)
assert pm.get_instance_patch_owner(model_b, "forward") is None
assert pm.get_instance_patch_owner(model_a, "forward") == "protenix"
"""
    _run_py(venv_py, tmp_path, code)
