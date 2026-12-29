"""Cross-backend isolation and hygiene test suite.

Verifies that:
  1. Importing ``ariax_formers`` (and ``metal`` / ``tpu`` when present) succeeds
     in a clean subprocess with ``CUDA_VISIBLE_DEVICES=""`` and ``jax`` / ``torch``
     blocked or trapped via ``sys.meta_path`` (zero eager accelerator imports or
     device probes).
  2. Zero ``bindcraft.*`` imports (static or dynamic) and zero denylisted
     campaign-runner filenames exist anywhere under ``python/ariax_formers/``.
  3. ``ariax-formers doctor`` (when available) exits 0 with zero accelerators present.
  4. ``trunk_ops._resolve_arch_id_opt`` uses ``trunk_build.arch_flags(cc)[0]``.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "python" / "ariax_formers"

CAMPAIGN_RUNNER_DENYLIST_FILES: frozenset[str] = frozenset({
    "_metal_batched_design.py",
    "_metal_batched_val.py",
    "_tpu_batched_design.py",
    "_tpu_val_batch.py",
    "_tpu_val_template.py",
    "_cuda_batched_val.py",
    "_cfaf2_validator.py",
    "_metal_alignment.py",
    "campaign.py",
    "campaign_filter.py",
    "campaign_log.py",
    "campaign_output.py",
    "trajectory.py",
    "trajectory_output.py",
    "design_workers.py",
    "design_identity.py",
    "desperation.py",
    "developability.py",
    "early_exit.py",
    "epitope_targeting.py",
    "filters.py",
    "loss.py",
    "MPNN_stage.py",
    "proteinmpnn.py",
    "protein.py",
    "protein_preparation.py",
    "prediction.py",
    "preflight.py",
    "parameter_sweep.py",
    "rank.py",
    "score.py",
    "selfcheck.py",
    "sequence_optimization.py",
    "settings.py",
    "target_schedule.py",
    "af2.py",
    "cli.py",
    "bindcraft.py",
    "bindcraft.ipynb",
    "bindcraft.slurm",
    "mol1_rank.py",
    "model_weights.py",
})


def _isolated_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = ""
    env["TPU_VISIBLE_CHIPS"] = ""
    existing_pp = env.get("PYTHONPATH", "")
    py_root = str(REPO_ROOT / "python")
    parts = [p for p in existing_pp.split(os.pathsep) if p and p != py_root]
    env["PYTHONPATH"] = os.pathsep.join([py_root, *parts])
    return env


def _run_isolated_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=_isolated_env(),
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        check=False,
    )



# ---------------------------------------------------------------------------
# 1. Subprocess zero-accelerator / lazy-import isolation tests
# ---------------------------------------------------------------------------

def test_import_ariax_formers_succeeds_without_jax_torch_or_accelerators():
    script = f"""
import importlib.abc, json, pathlib, sys

BLOCKED = {{"jax", "jaxlib", "jax_metal", "libtpu", "torch"}}
attempts = []

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in BLOCKED:
            attempts.append(fullname)
            raise ModuleNotFoundError(f"blocked accelerator framework import: {{fullname}}")
        return None

sys.meta_path.insert(0, _Blocker())
import ariax_formers as afm

expected = pathlib.Path({str(PKG_ROOT / "__init__.py")!r}).resolve()
actual = pathlib.Path(afm.__file__).resolve()
assert actual == expected, f"Imported wrong checkout: {{actual}} != {{expected}}"
status = afm.get_status()
assert status["version"] == afm.__version__
loaded = sorted(k for k in sys.modules if k.split(".", 1)[0] in BLOCKED)
torch_attempts = [m for m in attempts if m.split(".", 1)[0] == "torch"]
assert not torch_attempts, f"Forbidden eager torch import attempted: {{torch_attempts}}"
assert not loaded, f"Forbidden frameworks present in sys.modules: {{loaded}}"
print(json.dumps({{"ok": True, "attempts": attempts, "loaded": loaded}}))
"""
    proc = _run_isolated_python(script)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["loaded"] == []


def test_import_ariax_formers_never_attempts_jax_import():
    script = """
import importlib.abc, json, sys

BLOCKED = {"jax", "jaxlib", "jax_metal", "libtpu", "torch"}
attempts = []

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in BLOCKED:
            attempts.append(fullname)
            raise ModuleNotFoundError(f"blocked accelerator framework import: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())
import ariax_formers  # noqa: F401
assert not attempts, f"Forbidden eager imports attempted: {attempts}"
print(json.dumps({"ok": True}))
"""
    proc = _run_isolated_python(script)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_import_ariax_formers_never_calls_jax_devices_or_torch_cuda():
    script = """
import json, sys, types

calls = []

fake_jax = types.ModuleType("jax")
def _forbid_devices(*args, **kwargs):
    calls.append("jax.devices")
    raise AssertionError("jax.devices() must not be called on import")
fake_jax.devices = _forbid_devices

fake_torch = types.ModuleType("torch")
class _ForbidCuda:
    def __getattr__(self, name):
        calls.append(f"torch.cuda.{name}")
        raise AssertionError(f"torch.cuda.{name} must not be accessed on import")
fake_torch.cuda = _ForbidCuda()

sys.modules["jax"] = fake_jax
sys.modules["torch"] = fake_torch

import ariax_formers as afm
afm.get_status()
assert not calls, f"Forbidden accelerator probes triggered: {calls}"
print(json.dumps({"ok": True, "calls": calls}))
"""
    proc = _run_isolated_python(script)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    payload = json.loads(proc.stdout)
    assert payload == {"ok": True, "calls": []}


@pytest.mark.parametrize("backend", ("metal", "tpu"))
def test_import_backend_subpackage_is_lazy_without_jax_or_torch(backend: str):
    backend_dir = PKG_ROOT / backend
    if not backend_dir.is_dir():
        pytest.skip(f"ariax_formers.{backend} not yet merged on this branch")

    script = f"""
import importlib, importlib.abc, json, sys

BLOCKED = {{"jax", "jaxlib", "jax_metal", "libtpu", "torch"}}
attempts = []

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in BLOCKED:
            attempts.append(fullname)
            raise ModuleNotFoundError(f"blocked: {{fullname}}")
        return None

sys.meta_path.insert(0, _Blocker())
importlib.import_module("ariax_formers.{backend}")
loaded = sorted(k for k in sys.modules if k.split(".", 1)[0] in BLOCKED)
assert not attempts, f"ariax_formers.{backend} eagerly imported: {{attempts}}"
assert not loaded, f"ariax_formers.{backend} loaded: {{loaded}}"
print(json.dumps({{"ok": True, "backend": "{backend}"}}))
"""
    proc = _run_isolated_python(script)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert json.loads(proc.stdout)["ok"] is True


# ---------------------------------------------------------------------------
# 2. Static AST & filename hygiene across python/ariax_formers/
# ---------------------------------------------------------------------------

def test_zero_bindcraft_imports_under_ariax_formers_ast():
    violations: list[str] = []
    py_files = sorted(PKG_ROOT.rglob("*.py"))
    assert py_files, f"No Python files found under {PKG_ROOT}"

    for path in py_files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "bindcraft" or alias.name.startswith("bindcraft."):
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 0 and (mod == "bindcraft" or mod.startswith("bindcraft.")):
                    violations.append(f"{rel}:{node.lineno}: from {mod} import ...")
            elif isinstance(node, ast.Call):
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    func = node.func
                    is_dyn = (
                        (isinstance(func, ast.Attribute) and func.attr == "import_module")
                        or (isinstance(func, ast.Name) and func.id in ("import_module", "__import__"))
                    )
                    if is_dyn:
                        target = node.args[0].value
                        if target == "bindcraft" or target.startswith("bindcraft."):
                            violations.append(f"{rel}:{node.lineno}: dynamic import {target!r}")

    assert not violations, "Forbidden bindcraft imports found:\n  " + "\n  ".join(violations)


def test_zero_denylisted_campaign_runner_files_under_ariax_formers():
    denylist = CAMPAIGN_RUNNER_DENYLIST_FILES
    # Repo-owned top-level ariax_formers CLI is distinct from bindcraft/cli.py.
    repo_owned_exempt = {"python/ariax_formers/cli.py"}
    found: list[str] = []

    for path in sorted(PKG_ROOT.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in repo_owned_exempt:
            continue
        if path.name in denylist:
            found.append(rel)

    assert not found, "Denylisted campaign-runner files found under python/ariax_formers/:\n  " + "\n  ".join(found)


# ---------------------------------------------------------------------------
# 3. ariax-formers doctor CLI check
# ---------------------------------------------------------------------------

def test_cli_doctor_or_info_exits_zero_without_accelerators():
    script = """
import importlib.abc, inspect, json, sys

BLOCKED = {"jax", "jaxlib", "jax_metal", "libtpu", "torch"}
attempts = []

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in BLOCKED:
            attempts.append(fullname)
            raise ModuleNotFoundError(f"blocked: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())
from ariax_formers import cli

import_attempts = list(attempts)
import_torch_attempts = [m for m in import_attempts if m.split(".", 1)[0] == "torch"]
assert not import_torch_attempts, f"importing cli eagerly imported torch: {import_torch_attempts}"

src = inspect.getsource(cli.main_info)
has_doctor = "doctor" in src or hasattr(cli, "main_doctor")
if hasattr(cli, "main_doctor"):
    rc = cli.main_doctor([])
    mode = "main_doctor"
elif "doctor" in src:
    rc = cli.main_info(["doctor"])
    mode = "main_info_doctor"
else:
    rc = cli.main_info(["--json"])
    mode = "main_info_json_fallback"

loaded = sorted(k for k in sys.modules if k.split(".", 1)[0] in BLOCKED)
assert rc == 0, f"{mode} exited {rc}"
assert not loaded, f"{mode} loaded forbidden frameworks: {loaded}"
print(json.dumps({"ok": True, "mode": mode, "has_doctor": has_doctor, "loaded": loaded}))
"""
    proc = _run_isolated_python(script)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    json_line = proc.stdout.strip().splitlines()[-1]
    payload = json.loads(json_line)
    assert payload["ok"] is True


def test_trunk_ops_resolve_arch_id_opt_uses_arch_flags():
    """Guard against regression to nonexistent trunk_build.arch_tag_from_cc."""
    src = (PKG_ROOT / "jax" / "trunk_ops.py").read_text(encoding="utf-8")
    assert "arch_tag_from_cc" not in src
    assert "trunk_build.arch_flags(cc)[0]" in src
    from ariax_formers.jax import build as trunk_build

    for cc, expected in (((8, 0), 80), ((8, 6), 86), ((8, 9), 89), ((9, 0), 90), ((12, 0), 120)):
        tag = trunk_build.arch_flags(cc)[0]
        assert int(trunk_build.ARCH_IDS[tag]) == expected

