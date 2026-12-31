# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Tests for Track 1: Unified Multi-Backend Router & Zero-Patch UX."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types
from typing import Any

import pytest

import ariax_formers as afm
from ariax_formers import cli
from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import backends as afm_backends
from ariax_formers.plugins import _af2_common as af2_common
from ariax_formers.plugins import alphafold3 as af3_plugin
from ariax_formers.plugins import ordered_trigger_map

REPO_ROOT = Path(afm.__file__).resolve().parent.parent.parent
PYTHON_DIR = str(Path(afm.__file__).resolve().parent.parent)


@pytest.fixture(autouse=True)
def _isolate_afm_env_and_state(monkeypatch):
    """Ensure zero os.environ, hook, or backend-cache leaks between tests."""
    for key in (
        "AFM_DISABLE",
        "AFM_BACKEND",
        "AFM_PRECISION",
        "AFM_VERBOSE",
        "AFM_AUTO_PATCH",
        "AFM_AUTO_PATCH_STRICT",
    ):
        monkeypatch.delenv(key, raising=False)
    afm_backends.reset_backend_caches()
    afm_hook.remove_lazy_hooks()
    yield
    afm_backends.reset_backend_caches()
    afm_hook.remove_lazy_hooks()


def _clean_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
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
    if extra:
        env.update(extra)
    return env


def test_import_ariax_formers_zero_heavy_imports_and_fast():
    """Subprocess gate: import ariax_formers loads neither jax, torch, nor numpy."""
    code = (
        "import sys, time, json; "
        "t0 = time.perf_counter(); "
        "import ariax_formers; "
        "dt_ms = (time.perf_counter() - t0) * 1000.0; "
        "assert 'jax' not in sys.modules, 'jax imported eagerly'; "
        "assert 'torch' not in sys.modules, 'torch imported eagerly'; "
        "assert 'numpy' not in sys.modules, 'numpy imported eagerly'; "
        "assert 'ariax_formers.plugins' not in sys.modules, 'plugins imported eagerly'; "
        "import ariax_formers.core.backends; "
        "assert 'jax' not in sys.modules and 'torch' not in sys.modules; "
        "from ariax_formers._hook.sitecustomize import install_lazy_hooks; "
        "f = install_lazy_hooks(default_auto=True); "
        "assert f is not None; "
        "assert 'jax' not in sys.modules and 'torch' not in sys.modules and 'numpy' not in sys.modules; "
        "assert 'ariax_formers.plugins' not in sys.modules; "
        "print(json.dumps({'dt_ms': dt_ms}))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=_clean_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout.strip())
    assert info["dt_ms"] < 250.0, f"import ariax_formers took {info['dt_ms']:.1f}ms"


def test_import_plugins_does_not_import_jax_or_torch():
    """Even importing ariax_formers.plugins directly must not import jax or torch."""
    code = (
        "import sys; "
        "import ariax_formers.plugins; "
        "assert 'jax' not in sys.modules, 'jax imported by plugins'; "
        "assert 'torch' not in sys.modules, 'torch imported by plugins'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=_clean_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


def test_static_trigger_table_matches_live_ordered_trigger_map():
    live = {k: tuple(name for name, _ in v) for k, v in ordered_trigger_map().items()}
    assert afm_hook._STATIC_TRIGGER_NAMES == live


def test_enable_disable_pth_autoloader_and_kill_switch(tmp_path: Path, capsys):
    sp = tmp_path / "site-packages"
    rc = cli.main(["enable", "--site-packages", str(sp)])
    assert rc == 0
    pth = sp / cli.AUTOLOAD_PTH_NAME
    assert pth.is_file()
    lines = [ln for ln in pth.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) <= 5
    exec_lines = [ln for ln in lines if not ln.lstrip().startswith("#")]
    assert len(exec_lines) == 1
    assert exec_lines[0].startswith("import ")

    # Real CPython site.addsitedir executes the .pth and registers lazy finder without jax/torch.
    probe_enabled = (
        f"import site, sys; site.addsitedir({str(sp)!r}); "
        "names = [type(f).__name__ for f in sys.meta_path]; "
        "assert '_AriaxAutoPatchFinder' in names, names; "
        "assert 'jax' not in sys.modules and 'torch' not in sys.modules and 'numpy' not in sys.modules; "
        "assert 'ariax_formers.plugins' not in sys.modules; "
        "print('ENABLED_OK')"
    )
    proc_en = subprocess.run(
        [sys.executable, "-B", "-c", probe_enabled],
        env=_clean_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_en.stdout.strip() == "ENABLED_OK"

    # AFM_DISABLE=1 bypasses hook installation completely without importing ariax_formers.
    probe_disabled = (
        f"import site, sys; site.addsitedir({str(sp)!r}); "
        "names = [type(f).__name__ for f in sys.meta_path]; "
        "assert '_AriaxAutoPatchFinder' not in names, names; "
        "assert 'ariax_formers' not in sys.modules; "
        "print('BYPASS_OK')"
    )
    proc_dis = subprocess.run(
        [sys.executable, "-B", "-c", probe_disabled],
        env=_clean_subprocess_env({"AFM_DISABLE": "1"}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_dis.stdout.strip() == "BYPASS_OK"

    # Doctor detects enabled autoloader, then disable removes cleanly and is idempotent.
    capsys.readouterr()
    assert cli.main(["doctor", "--json", "--site-packages", str(sp)]) == 0
    doc_en = json.loads(capsys.readouterr().out)
    assert doc_en["autoloader"]["enabled"] is True
    assert str(pth) in doc_en["autoloader"]["paths"]

    assert cli.main(["disable", "--site-packages", str(sp)]) == 0
    assert not pth.exists()
    assert cli.main(["disable", "--site-packages", str(sp)]) == 0  # idempotent

    capsys.readouterr()
    assert cli.main(["doctor", "--json", "--site-packages", str(sp)]) == 0
    doc_dis = json.loads(capsys.readouterr().out)
    assert doc_dis["autoloader"]["enabled"] is False


def test_doctor_json_and_human_across_mocked_accelerators(monkeypatch, capsys, tmp_path: Path):
    sp = tmp_path / "sp"
    sp.mkdir()

    def _mock_probe(active: str, *, metal_avail: bool = False, cuda_avail: bool = False, tpu_avail: bool = False, recs=()):
        return {
            "platform": "darwin" if active == "metal" else "linux",
            "machine": "arm64" if active == "metal" else "x86_64",
            "jax_installed": True,
            "torch_installed": False,
            "disabled": False,
            "configured_backend": "auto",
            "configured_precision": "exact",
            "active_backend": active,
            "accelerators": [
                {"kind": "cuda", "available": cuda_avail, "name": "RTX 5090", "arch": "sm_120" if cuda_avail else None, "version": "12.8" if cuda_avail else None, "details": "sm_120, CUDA 12.8" if cuda_avail else "not detected"},
                {"kind": "metal", "available": metal_avail, "name": "Apple Silicon Metal", "arch": "arm64" if metal_avail else None, "version": "0.1.1" if metal_avail else None, "details": "Apple M4 Max" if metal_avail else "not macOS arm64"},
                {"kind": "tpu", "available": tpu_avail, "name": "TPU v6e", "arch": "TPU v6e" if tpu_avail else None, "version": "0.0.10" if tpu_avail else None, "details": "TPU v6e (8 chips)" if tpu_avail else "not detected"},
                {"kind": "cpu", "available": True, "name": "CPU", "arch": "arm64", "version": None, "details": "fallback (fail-open)"},
            ],
            "recommendations": list(recs),
        }

    expected_tools = {
        "colabfold",
        "colabdesign",
        "alphafold",
        "alphafold3",
        "bindcraft",
        "boltz",
        "boltzgen",
        "protenix",
        "openfold3",
        "esm",
        "esmfold2",
        "opendde",
    }

    monkeypatch.setattr(afm_backends, "_safe_find_spec", lambda name: name == "boltz")
    for mode, kwargs, recs in (
        ("cuda", {"cuda_avail": True}, ()),
        ("metal", {"metal_avail": True}, ()),
        ("tpu", {"tpu_avail": True}, ()),
        ("cpu", {}, ('pip install "ariax-formers[metal]"',)),
    ):
        monkeypatch.setattr(afm_backends, "probe_accelerators", lambda kw=kwargs, m=mode, r=recs: _mock_probe(m, recs=r, **kw))
        capsys.readouterr()
        assert cli.main(["doctor", "--json", "--site-packages", str(sp)]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["active_backend"] == mode
        assert {row["tool"] for row in payload["tools"]} == expected_tools

        capsys.readouterr()
        assert cli.main(["doctor", "--site-packages", str(sp)]) == 0
        text = capsys.readouterr().out
        assert "Accelerators:" in text
        assert "Upstream Tools:" in text
        if mode == "cpu":
            assert 'pip install "ariax-formers[metal]"' in text
            assert "graceful fail-open" in text


def test_doctor_live_probe_handles_mocked_metal_and_tpu_devices(monkeypatch):
    afm_backends.reset_backend_caches()
    fake_jax = types.ModuleType("jax")
    fake_jax.default_backend = lambda: "tpu"
    fake_jax.devices = lambda: [types.SimpleNamespace(platform="tpu", device_kind="TPU v5e", compute_capability=None)]
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    class _AvailTpu:
        name = "tpu"
        backend_name = "tpu"
        supports_coarse_trunk = False
        supports_fine_ops = True
        supported_precisions = ("exact",)

        def is_available(self) -> bool:
            return True

        def describe_hardware(self) -> dict[str, Any]:
            return {
                "backend": "tpu",
                "available": True,
                "eligible": True,
                "device": "TPU v5e",
                "details": "TPU v5e (1 chip)",
                "reason": "ok",
                "missing_extras": [],
                "capabilities": {"supports_fine_ops": True},
                "supported_precisions": ["exact"],
            }

    tpu_mod = types.ModuleType("ariax_formers.tpu.backend")
    tpu_mod.get_tpu_af2_backend = lambda: _AvailTpu()
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu.backend", tpu_mod)
    monkeypatch.setattr(afm_backends, "_dist_version", lambda *names: "0.1.0" if "metaljax" in names else None)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(afm_backends.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    monkeypatch.delenv("AFM_DISABLE", raising=False)

    probe = afm_backends.probe_accelerators()
    assert probe["active_backend"] == "tpu"
    tpu_row = next(r for r in probe["accelerators"] if r["kind"] == "tpu")
    assert tpu_row["available"] is True
    assert "TPU v5e" in tpu_row["details"]

    # Also test Apple Silicon arm64 recommendation when Metal adapter reports unavailable.
    fake_jax.default_backend = lambda: "cpu"
    fake_jax.devices = lambda: [types.SimpleNamespace(platform="cpu", device_kind="cpu", compute_capability=None)]
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu.backend", None)
    unavail_metal = types.ModuleType("ariax_formers.metal.backend")

    class _UnavailMetal:
        name = "metal"
        backend_name = "metal"
        supports_coarse_trunk = False
        supports_fine_ops = True
        supported_precisions = ("exact",)

        def is_available(self) -> bool:
            return False

        def describe_hardware(self) -> dict[str, Any]:
            return {
                "backend": "metal",
                "available": False,
                "eligible": False,
                "device": "none",
                "details": "metaljax not installed",
                "reason": "missing_metaljax",
                "missing_extras": ["metaljax"],
                "capabilities": {},
                "supported_precisions": ["exact"],
            }

    unavail_metal.get_metal_af2_backend = lambda: _UnavailMetal()
    monkeypatch.setitem(sys.modules, "ariax_formers.metal.backend", unavail_metal)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(afm_backends.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(afm_backends, "_dist_version", lambda *names: "0.1.1" if "jax-metal" in names else None)
    # Without PyTorch MPS, unavailable metaljax falls back to CPU and recommends [metal].
    monkeypatch.setattr(afm_backends, "_safe_find_spec", lambda name: name == "jax")
    probe_mac = afm_backends.probe_accelerators()
    assert probe_mac["active_backend"] == "cpu"
    metal_row = next(r for r in probe_mac["accelerators"] if r["kind"] == "metal")
    assert metal_row["available"] is False
    assert "metaljax" in metal_row["details"]
    assert any('pip install "ariax-formers[metal]"' in rec for rec in probe_mac["recommendations"])

    # With PyTorch MPS available (no JAX, no metaljax), Apple Silicon defaults ON to metal.
    fake_mps_torch = types.ModuleType("torch")
    fake_mps_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake_mps_torch)
    monkeypatch.setattr(afm_backends, "_safe_find_spec", lambda name: name in ("torch", "boltz"))
    monkeypatch.delenv("AFM_MPS", raising=False)
    monkeypatch.delenv("AFM_MPS_EXPERIMENTAL", raising=False)
    probe_mps = afm_backends.probe_accelerators()
    assert probe_mps["active_backend"] == "metal"
    mps_row = next(r for r in probe_mps["accelerators"] if r["kind"] == "metal")
    assert mps_row["available"] is True
    assert mps_row["capabilities"]["mps_enabled"] is True
    assert "PyTorch MPS ready" in mps_row["details"]
    assert probe_mps["recommendations"] == []
    tools_mps = {r["tool"]: r for r in afm_backends.discover_tools("metal", torch_mps_ready=True)}
    assert tools_mps["boltz"]["accelerated"] is True
    assert tools_mps["boltz"]["mode"] == "native Metal MPS"

    # Opt-out via AFM_MPS=0 or AFM_BACKEND=cpu cleanly disables MPS in doctor.
    monkeypatch.setenv("AFM_MPS", "0")
    probe_mps_off = afm_backends.probe_accelerators()
    assert probe_mps_off["active_backend"] == "cpu"
    monkeypatch.delenv("AFM_MPS", raising=False)
    monkeypatch.setenv("AFM_BACKEND", "cpu")
    probe_cpu_pin = afm_backends.probe_accelerators()
    assert probe_cpu_pin["active_backend"] == "cpu"
    monkeypatch.delenv("AFM_BACKEND", raising=False)


def test_ariax_accel_cli_env_propagation(capsys):
    rc = cli.accel_main(
        ["--backend", "metal", "--precision", "exact", "--strict", "--verbose", "--print-env"]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["AFM_BACKEND"] == "metal"
    assert out["AFM_PRECISION"] == "exact"
    assert out["AFM_AUTO_PATCH_STRICT"] == "1"
    assert out["AFM_VERBOSE"] == "1"
    assert out["AFM_AUTO_PATCH"] == "auto"

    # Execute real child Python via ariax-accel CLI wrapper (subprocess calls accel_main which execvpe's).
    child_code = (
        "import os, json; "
        "print(json.dumps({"
        "'AFM_BACKEND': os.environ.get('AFM_BACKEND'), "
        "'AFM_PRECISION': os.environ.get('AFM_PRECISION'), "
        "'AFM_VERBOSE': os.environ.get('AFM_VERBOSE'), "
        "'AFM_AUTO_PATCH': os.environ.get('AFM_AUTO_PATCH')"
        "}))"
    )
    wrapper = (
        "from ariax_formers.cli import accel_main; "
        f"raise SystemExit(accel_main(['--backend', 'metal', '--precision', 'exact', '--verbose', '--', {sys.executable!r}, '-c', {child_code!r}]))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", wrapper],
        env=_clean_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    child_env = json.loads(proc.stdout.strip())
    assert child_env == {
        "AFM_BACKEND": "metal",
        "AFM_PRECISION": "exact",
        "AFM_VERBOSE": "1",
        "AFM_AUTO_PATCH": "auto",
    }


def test_activate_accelerated_context_and_banner_dedup(monkeypatch, capsys):
    for key in ("AFM_DISABLE", "AFM_BACKEND", "AFM_PRECISION", "AFM_AUTO_PATCH_STRICT", "AFM_VERBOSE"):
        monkeypatch.delenv(key, raising=False)
    afm_backends.reset_activation_banners()
    afm_hook.remove_lazy_hooks()

    # Fake alphafold3 module to confirm patch + automatic unpatch on exit (even on exception).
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

    af3_plugin.unpatch_alphafold3()
    try:
        with pytest.raises(RuntimeError, match="boom"):
            with afm.accelerated(backend="metal", precision="exact", strict=False, verbose=True, targets={"alphafold3"}):
                assert os.environ["AFM_BACKEND"] == "metal"
                assert os.environ["AFM_PRECISION"] == "exact"
                assert os.environ["AFM_VERBOSE"] == "1"
                assert _FakePairFormerIteration.__call__ is not orig_call
                assert any(isinstance(f, afm_hook._AriaxAutoPatchFinder) for f in sys.meta_path)
                raise RuntimeError("boom")

        # Cleanly restored!
        assert "AFM_BACKEND" not in os.environ
        assert "AFM_PRECISION" not in os.environ
        assert "AFM_VERBOSE" not in os.environ
        assert "AFM_AUTO_PATCH_STRICT" not in os.environ
        assert _FakePairFormerIteration.__call__ is orig_call
        assert not any(isinstance(f, afm_hook._AriaxAutoPatchFinder) for f in sys.meta_path)

        # activate() is idempotent and respects AFM_DISABLE=1 (cleanly restored via monkeypatch).
        prev_b = os.environ.get("AFM_BACKEND")
        prev_p = os.environ.get("AFM_PRECISION")
        prev_v = os.environ.get("AFM_VERBOSE")
        prev_s = os.environ.get("AFM_AUTO_PATCH_STRICT")
        try:
            r1 = afm.activate(backend="tpu", precision="exact", strict=False, verbose=False, targets={"alphafold3"})
            r2 = afm.activate(backend="tpu", precision="exact", strict=False, verbose=False, targets={"alphafold3"})
            assert r1["alphafold3"].active is True
            assert r2["alphafold3"].active is True
            assert r2["alphafold3"].reason == "already_patched"
            st = afm.get_status()
            assert st["backend"] == "tpu"
            assert st["precision"] == "exact"
            assert st["verbose"] is False
        finally:
            for k, v in (
                ("AFM_BACKEND", prev_b),
                ("AFM_PRECISION", prev_p),
                ("AFM_VERBOSE", prev_v),
                ("AFM_AUTO_PATCH_STRICT", prev_s),
            ):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    finally:
        af3_plugin.unpatch_alphafold3()
        afm_hook.remove_lazy_hooks()

    monkeypatch.setenv("AFM_DISABLE", "1")
    assert afm.activate(backend="cuda", targets={"alphafold3"}) == {}
    assert _FakePairFormerIteration.__call__ is orig_call
    monkeypatch.delenv("AFM_DISABLE", raising=False)

    # Banner exact format & deduplication per (tool, backend).
    monkeypatch.setenv("AFM_VERBOSE", "1")
    afm_backends.reset_activation_banners()
    buf = io.StringIO()
    assert afm_backends.emit_activation_banner("ColabFold", "metal", "Apple M4 Max", stream=buf) is True
    assert afm_backends.emit_activation_banner("ColabFold", "metal", "Apple M4 Max", stream=buf) is False
    assert afm_backends.emit_activation_banner("colabfold", "METAL", "second", stream=buf) is False
    assert afm_backends.emit_activation_banner("ColabFold", "tpu", "TPU v6e", stream=buf) is True
    lines = buf.getvalue().strip().splitlines()
    assert lines == [
        "[ariax-formers] Active: ColabFold -> Metal (Apple M4 Max) | disable with AFM_DISABLE=1",
        "[ariax-formers] Active: ColabFold -> TPU (TPU v6e) | disable with AFM_DISABLE=1",
    ]


def test_prebuild_metal_tpu_cuda_and_cpu(monkeypatch, capsys, tmp_path: Path):
    # Pure-Python Metal backend readiness check without nvcc.
    class _ReadyMetal:
        name = "metal"
        supports_coarse_trunk = True
        supports_fine_ops = True

        def is_available(self) -> bool:
            return True

    fake_metal = types.ModuleType("ariax_formers.metal.backend")
    fake_metal.get_metal_af2_backend = lambda: _ReadyMetal()
    monkeypatch.setitem(sys.modules, "ariax_formers.metal.backend", fake_metal)
    monkeypatch.setattr(afm_backends, "_safe_find_spec", lambda _name: False)
    capsys.readouterr()
    assert cli.main(["prebuild", "--backend", "metal"]) == 0
    assert "pure-Python backend ready" in capsys.readouterr().out

    # CUDA explicit --arch calls build_trunk_libs with parsed compute capability.
    seen_calls: list[tuple[Any, bool]] = []
    fake_build = types.ModuleType("ariax_formers.jax.build")

    def _fake_build_trunk_libs(*, cc=None, force=False):
        seen_calls.append((cc, force))
        return tmp_path / "libafm_core.so", tmp_path / "libafm_jax_ffi.so"

    fake_build.build_trunk_libs = _fake_build_trunk_libs
    monkeypatch.setitem(sys.modules, "ariax_formers.jax.build", fake_build)
    if "ariax_formers.jax" in sys.modules:
        monkeypatch.setattr(sys.modules["ariax_formers.jax"], "build", fake_build, raising=False)
    assert cli.main(["prebuild", "--backend", "cuda", "--arch", "sm120a", "--force"]) == 0
    assert seen_calls == [((12, 0), True)]
    assert cli.main(["prebuild", "--backend", "cuda", "--arch", "9.0"]) == 0
    assert seen_calls[-1] == ((9, 0), False)

    # CPU fail-open without --arch.
    monkeypatch.setattr(afm_backends, "probe_accelerators", lambda: {"active_backend": "cpu"})
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    capsys.readouterr()
    assert cli.main(["prebuild"]) == 0
    assert "no CUDA GPU detected" in capsys.readouterr().out


def test_af2_router_coarse_vs_fine_backends_and_af3_alt_hooks(monkeypatch):
    afm_backends.reset_backend_caches()
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.setenv("AFM_VERBOSE", "1")

    class _MockMetalBackend:
        name = "metal"
        supports_coarse_trunk = True
        supports_fine_ops = True

        def is_available(self) -> bool:
            return True

        def is_native_enabled(self) -> bool:
            return True

        def is_aux_enabled(self) -> bool:
            return True

        def is_sm_enabled(self) -> bool:
            return True

        def is_cuda_backend(self) -> bool:
            return False

        def compute_capability(self) -> tuple[int, int]:
            return (0, 0)

        def is_supported_cc(self, cc: tuple[int, int]) -> bool:
            del cc
            return False

        def arch_id(self) -> int:
            return 1

        def device_id(self) -> object:
            return "metal:0"

        def device_summary(self) -> str:
            return "Apple M4 Max"

        def get_sublayer_ops(self) -> dict[str, Any]:
            return {
                "triangle_multiplication": lambda inst, orig, x: ("metal_tm", x),
                "remat": lambda fn: fn,
            }

        def get_af3_ops(self) -> dict[str, Any]:
            return {"PairformerIteration": lambda cname, inst, s, z, **_kw: (("metal_af3_s", cname, s), ("metal_af3_z", z))}

    class _MockTpuBackend:
        name = "tpu"
        supports_coarse_trunk = False
        supports_fine_ops = True

        def is_available(self) -> bool:
            return True

        def is_native_enabled(self) -> bool:
            return True

        def is_aux_enabled(self) -> bool:
            return True

        def is_sm_enabled(self) -> bool:
            return True

        def is_cuda_backend(self) -> bool:
            return False

        def compute_capability(self) -> tuple[int, int]:
            return (0, 0)

        def is_supported_cc(self, cc: tuple[int, int]) -> bool:
            del cc
            return False

        def arch_id(self) -> int:
            return 2

        def device_id(self) -> object:
            return "tpu:0"

        def device_summary(self) -> str:
            return "TPU v6e"

        def get_sublayer_ops(self) -> dict[str, Any]:
            return {
                "triangle_multiplication": lambda inst, orig, x: ("tpu_tm", x),
                "triangle_attention": lambda inst, orig, x: ("tpu_ta", x),
                "transition": lambda inst, orig, x: ("tpu_tr", x),
                "outer_product_mean": lambda inst, orig, x: ("tpu_opm", x),
                "invariant_point_attention": lambda inst, orig, x: ("tpu_ipa", x),
                "remat": _sentinel_remat,
            }

        def get_af3_ops(self) -> dict[str, Any]:
            return {"PairformerIteration": lambda cname, inst, s, z, **_kw: (("tpu_af3_s", cname, s), ("tpu_af3_z", z))}

    def _sentinel_remat(fn):
        return fn

    metal_mod = types.ModuleType("ariax_formers.metal.backend")
    metal_mod.get_metal_af2_backend = lambda: _MockMetalBackend()
    tpu_mod = types.ModuleType("ariax_formers.tpu.backend")
    tpu_mod.get_tpu_af2_backend = lambda: _MockTpuBackend()
    monkeypatch.setitem(sys.modules, "ariax_formers.metal.backend", metal_mod)
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu.backend", tpu_mod)

    # 1. Explicit AFM_BACKEND=metal selects Metal (supports coarse + fine!).
    monkeypatch.setenv("AFM_BACKEND", "metal")
    sel_m = af2_common.default_af2_backend()
    assert afm_backends.backend_name(sel_m) == "metal"
    assert afm_backends.backend_supports_coarse_trunk(sel_m) is True
    assert afm_backends.backend_device_supported(sel_m) == (True, "ok")

    # Verify _check_base_eligibility accepts Metal without requiring CUDA CC.
    fake_frame = types.SimpleNamespace(params_frozen=True)
    monkeypatch.setattr(af2_common, "_is_haiku_running_init", lambda: False)
    monkeypatch.setattr(af2_common, "get_current_haiku_frame", lambda: fake_frame)
    gc_bf16 = types.SimpleNamespace(bfloat16=True, use_cueq=False)
    ok_m, reason_m, _ = af2_common._check_base_eligibility(
        global_config=gc_bf16, backend=sel_m, stage="evo"
    )
    assert ok_m is True and reason_m == "ok"

    # 2. Explicit AFM_BACKEND=tpu selects TPU (fine only; coarse trunk cleanly declines).
    monkeypatch.setenv("AFM_BACKEND", "tpu")
    sel_t = af2_common.default_af2_backend()
    assert afm_backends.backend_name(sel_t) == "tpu"
    ok_t, reason_t, _ = af2_common._check_base_eligibility(
        global_config=gc_bf16, backend=sel_t, stage="evo"
    )
    assert ok_t is False and reason_t == "no_coarse_trunk_backend"
    assert af2_common.resolve_af2_sublayer_remat(sel_t) is _sentinel_remat

    # Test real Af2PatchPlugin fine sublayer seams on TPU backend!
    class _FakeTM:
        def __call__(self, x):
            return ("stock_tm", x)

    class _FakeIPA:
        def __call__(self, x):
            return ("stock_ipa", x)

    fake_mm = types.ModuleType("fake_af2_pkg.modules")
    fake_mm.TriangleMultiplication = _FakeTM
    fake_fm = types.ModuleType("fake_af2_pkg.folding")
    fake_fm.InvariantPointAttention = _FakeIPA
    monkeypatch.setitem(sys.modules, "fake_af2_pkg", types.ModuleType("fake_af2_pkg"))
    monkeypatch.setitem(sys.modules, "fake_af2_pkg.modules", fake_mm)
    monkeypatch.setitem(sys.modules, "fake_af2_pkg.folding", fake_fm)

    class _MiniAf2Plugin(af2_common.Af2PatchPlugin):
        name = "mini_af2"
        root_package = "fake_af2_pkg"
        module_names = ("fake_af2_pkg.modules",)
        folding_module_names = ("fake_af2_pkg.folding",)

    plugin = _MiniAf2Plugin()
    res = plugin.patch()
    assert res.active is True
    try:
        assert _FakeTM()("z") == ("tpu_tm", "z")
        assert _FakeIPA()("s") == ("tpu_ipa", "s")
        # Switching to CUDA mock with supports_fine_ops=False falls straight through to stock.
        class _CudaOnly(af2_common.Af2NativeBackend):
            def is_cuda_backend(self) -> bool:
                return True

            def compute_capability(self) -> tuple[int, int]:
                return (9, 0)

        with af2_common.override_af2_backend(_CudaOnly()):
            assert _FakeTM()("z") == ("stock_tm", "z")
            assert _FakeIPA()("s") == ("stock_ipa", "s")
        # Disabled kill switch bypasses fine hooks immediately.
        monkeypatch.setenv("AFM_DISABLE", "1")
        assert _FakeTM()("z") == ("stock_tm", "z")
        monkeypatch.delenv("AFM_DISABLE", raising=False)
    finally:
        plugin.unpatch()
    assert _FakeTM()("z") == ("stock_tm", "z")

    # 3. AlphaFold3 optional TPU/Metal hook consultation (falls back on CPU).
    class _FakeAF3PFI:
        with_single = True

        def __call__(self, act, pair_mask, single_act=None, seq_mask=None):
            return ("stock_af3", act, single_act)

    mod_af3 = types.ModuleType("alphafold3.model.network.modules")
    mod_af3.PairFormerIteration = _FakeAF3PFI
    monkeypatch.setitem(sys.modules, "alphafold3", types.ModuleType("alphafold3"))
    monkeypatch.setitem(sys.modules, "alphafold3.model", types.ModuleType("alphafold3.model"))
    monkeypatch.setitem(sys.modules, "alphafold3.model.network", types.ModuleType("alphafold3.model.network"))
    monkeypatch.setitem(sys.modules, "alphafold3.model.network.modules", mod_af3)

    saved_explicit = af3_plugin._AF3_FFI_EXPLICIT
    saved_backend = af3_plugin._AF3_FFI_BACKEND
    af3_plugin._AF3_FFI_EXPLICIT = False
    af3_plugin._AF3_FFI_BACKEND = None
    af3_plugin.unpatch_alphafold3()
    try:
        p = af3_plugin.patch_alphafold3()
        assert p.active is True
        monkeypatch.setenv("AFM_BACKEND", "tpu")
        assert _FakeAF3PFI()("z0", "pm0", "s0", "sm0") == (("tpu_af3_z", "z0"), ("tpu_af3_s", "PairformerIteration", "s0"))
        monkeypatch.setenv("AFM_BACKEND", "metal")
        assert _FakeAF3PFI()("z0", "pm0", "s0", "sm0") == (("metal_af3_z", "z0"), ("metal_af3_s", "PairformerIteration", "s0"))
        # Unavailable pinned backend falls back cleanly to stock upstream.
        monkeypatch.setitem(sys.modules, "ariax_formers.tpu.backend", None)
        monkeypatch.setenv("AFM_BACKEND", "tpu")
        assert af2_common.default_af2_backend() is afm_backends.DISABLED_BACKEND
        assert _FakeAF3PFI()("z0", "pm0", "s0", "sm0") == ("stock_af3", "z0", "s0")
    finally:
        af3_plugin.unpatch_alphafold3()
        af3_plugin._AF3_FFI_EXPLICIT = saved_explicit
        af3_plugin._AF3_FFI_BACKEND = saved_backend


def test_zero_bindcraft_imports_and_spdx_headers():
    forbidden = re.compile(r"^\s*(from\s+bindcraft\b|import\s+bindcraft\b)", re.MULTILINE)
    for rel in (
        "python/ariax_formers/core/backends.py",
        "python/ariax_formers/plugins/_af2_common.py",
        "python/ariax_formers/plugins/alphafold3.py",
        "python/ariax_formers/__init__.py",
        "python/ariax_formers/cli.py",
        "python/ariax_formers/_hook/sitecustomize.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert not forbidden.search(text), f"Forbidden bindcraft import in {rel}"
    for rel in (
        "python/ariax_formers/core/backends.py",
        "python/ariax_formers/plugins/alphafold3.py",
        "python/ariax_formers/__init__.py",
        "python/ariax_formers/cli.py",
        "python/ariax_formers/_hook/sitecustomize.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.2" in text, f"Missing SPDX header in {rel}"


# ---------------------------------------------------------------------------
# Audit regression tests (#1, #2, #5, #6, #11, #12, #13, #14, #15)
# ---------------------------------------------------------------------------


def test_audit_1_2_coarse_guards_with_minimal_non_cuda_adapters(monkeypatch):
    """Minimal TPU/Metal adapters lacking coarse methods never raise AttributeError."""

    class _MinimalTpuAdapter:
        name = "tpu"
        backend_name = "tpu"
        supports_coarse_trunk = False
        supports_fine_ops = True
        supported_precisions = ("exact",)

        def is_available(self) -> bool:
            return True

        def is_device_supported(self) -> tuple[bool, str]:
            return True, "ok"

        def get_sublayer_ops(self) -> dict[str, Any]:
            return {"transition": lambda inst, orig, x: ("tpu_trans", x)}

    class _BrokenCoarseMetalAdapter:
        name = "metal"
        backend_name = "metal"
        supports_coarse_trunk = True
        supports_fine_ops = False
        supported_precisions = ("exact",)

        def is_available(self) -> bool:
            return True

        def is_device_supported(self) -> tuple[bool, str]:
            return True, "ok"

        def is_native_enabled(self) -> bool:
            return True

        def is_aux_enabled(self) -> bool:
            return True

        def is_sm_enabled(self) -> bool:
            return True

    tpu_b = _MinimalTpuAdapter()
    fake_frame = types.SimpleNamespace(params_frozen=True)
    monkeypatch.setattr(af2_common, "_is_haiku_running_init", lambda: False)
    monkeypatch.setattr(af2_common, "get_current_haiku_frame", lambda: fake_frame)
    gc_bf16 = types.SimpleNamespace(bfloat16=True, use_cueq=False)

    # _check_base_eligibility checks supports_coarse_trunk BEFORE calling is_aux/is_sm/is_native.
    for stage in ("evo", "tmpl", "extra", "sm"):
        ok, reason, _ = af2_common._check_base_eligibility(
            global_config=gc_bf16, backend=tpu_b, stage=stage
        )
        assert ok is False and reason == "no_coarse_trunk_backend"

    assert af2_common.get_or_pack_model_slabs({"a": 1}, backend=tpu_b) is None
    assert af2_common.get_or_pack_pair_step_slabs({"a": 1}, backend=tpu_b) is None
    assert af2_common._safe_arch_id(tpu_b) == 0

    # Fine sublayer dispatch works even without is_native_enabled().
    handled, out = af2_common.dispatch_af2_sublayer_op(
        "transition", object(), lambda _s, x: ("stock", x), "z", backend=tpu_b
    )
    assert handled is True and out == ("tpu_trans", "z")

    # Metal-like coarse adapter missing arch_id() / pack_*_slab fails open cleanly.
    metal_b = _BrokenCoarseMetalAdapter()
    slabs = af2_common._pack_slabs_uncached(
        {"alphafold/alphafold_iteration/evoformer/evoformer_iteration/x": 1},
        backend=metal_b,
        strict=False,
    )
    assert slabs.arch_id == 0 and slabs.evo is None

    # RunModel.apply wrapper survives minimal TPU adapter cleanly.
    class _FakeRunModel:
        def __init__(self):
            self.config = types.SimpleNamespace(model=types.SimpleNamespace(global_config=gc_bf16))
            self.apply = lambda p, k, f: ("stock_apply", p)

    rm = _FakeRunModel()
    af2_common._ensure_run_model_apply_wrapped(rm, plugin_name="alphafold2", strict=False)
    try:
        with af2_common.override_af2_backend(tpu_b):
            assert rm.apply({"w": 1}, None, {}) == ("stock_apply", {"w": 1})
    finally:
        af2_common.restore_run_model_instances("alphafold2")


def test_audit_5_af3_never_registers_or_calls_cuda_ffi_when_non_cuda_pinned(monkeypatch):
    class _FakePFI:
        with_single = True

        def __call__(self, act, pair_mask, single_act=None, seq_mask=None):
            return ("stock_af3", act, single_act)

    mod_modules = types.ModuleType("alphafold3.model.network.modules")
    mod_modules.PairFormerIteration = _FakePFI
    monkeypatch.setitem(sys.modules, "alphafold3", types.ModuleType("alphafold3"))
    monkeypatch.setitem(sys.modules, "alphafold3.model", types.ModuleType("alphafold3.model"))
    monkeypatch.setitem(sys.modules, "alphafold3.model.network", types.ModuleType("alphafold3.model.network"))
    monkeypatch.setitem(sys.modules, "alphafold3.model.network.modules", mod_modules)

    cuda_calls: list[str] = []
    fake_pf_ops = types.ModuleType("ariax_formers.jax.pairformer_ops")
    fake_pf_ops.ensure_pairformer_ffi_registered = lambda: cuda_calls.append("register") or True
    fake_pf_ops.af3_ffi_backend = lambda *a, **kw: cuda_calls.append("call") or ("cuda_out",)
    monkeypatch.setitem(sys.modules, "ariax_formers.jax.pairformer_ops", fake_pf_ops)

    # Pinned TPU unavailable -> get_af3_backend_ops returns (None, {}), CUDA FFI untouched.
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu.backend", None)
    monkeypatch.setitem(sys.modules, "ariax_formers.metal.backend", None)

    saved_explicit = af3_plugin._AF3_FFI_EXPLICIT
    saved_backend = af3_plugin._AF3_FFI_BACKEND
    saved_reg = af3_plugin._AF3_FFI_REGISTERED
    af3_plugin.unpatch_alphafold3()
    try:
        for pinned in ("tpu", "metal"):
            monkeypatch.setenv("AFM_BACKEND", pinned)
            assert afm_backends.resolved_backend_allows_cuda() is False
            assert afm_backends.get_af3_backend_ops() == (None, {})
            af3_plugin._AF3_FFI_EXPLICIT = False
            af3_plugin._AF3_FFI_BACKEND = af3_plugin._lazy_af3_ffi_backend
            af3_plugin._AF3_FFI_REGISTERED = False
            assert af3_plugin.patch_alphafold3().active is True
            assert _FakePFI()("z", "pm", "s", "sm") == ("stock_af3", "z", "s")
            # Even with an explicitly injected CUDA FFI backend, pinning non-CUDA blocks it.
            af3_plugin.set_af3_ffi_backend(lambda *a, **kw: cuda_calls.append("explicit_cuda") or ("bad",))
            assert _FakePFI()("z", "pm", "s", "sm") == ("stock_af3", "z", "s")
            af3_plugin.unpatch_alphafold3()
        assert cuda_calls == []

        # When pinned TPU IS available and exports "dispatch" (or class name), use it and decline -> stock.
        class _DispatchTpu:
            name = "tpu"
            backend_name = "tpu"
            supports_coarse_trunk = False
            supports_fine_ops = True
            supported_precisions = ("exact",)

            def is_available(self) -> bool:
                return True

            def get_af3_ops(self) -> dict[str, Any]:
                return {
                    "dispatch": lambda cname, inst, s, z, **_kw: None
                    if s == "decline"
                    else (("tpu_disp_s", cname, s), ("tpu_disp_z", z))
                }

        tpu_mod = types.ModuleType("ariax_formers.tpu.backend")
        tpu_mod.get_tpu_af2_backend = lambda: _DispatchTpu()
        monkeypatch.setitem(sys.modules, "ariax_formers.tpu.backend", tpu_mod)
        monkeypatch.setenv("AFM_BACKEND", "tpu")
        af3_plugin._AF3_FFI_EXPLICIT = False
        af3_plugin._AF3_FFI_BACKEND = af3_plugin._lazy_af3_ffi_backend
        assert af3_plugin.patch_alphafold3().active is True
        assert _FakePFI()("z1", "pm", "s1", "sm") == (("tpu_disp_z", "z1"), ("tpu_disp_s", "PairformerIteration", "s1"))
        assert _FakePFI()("z1", "pm", "decline", "sm") == ("stock_af3", "z1", "decline")
        assert cuda_calls == []
    finally:
        af3_plugin.unpatch_alphafold3()
        af3_plugin._AF3_FFI_EXPLICIT = saved_explicit
        af3_plugin._AF3_FFI_BACKEND = saved_backend
        af3_plugin._AF3_FFI_REGISTERED = saved_reg


def test_audit_6_pyproject_declares_metaljax_and_doctor_trusts_adapter(monkeypatch):
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    metal_section = re.search(r"metal\s*=\s*\[(.*?)\]", pyproject_text, re.DOTALL)
    assert metal_section is not None
    body = metal_section.group(1)
    assert "metaljax" in body
    assert "jax-metal" not in body

    # Even if jax.devices() reports a Metal device, doctor MUST respect adapter rejection.
    fake_jax = types.ModuleType("jax")
    fake_jax.devices = lambda: [types.SimpleNamespace(platform="metal", device_kind="Apple M4 Max", compute_capability=None)]
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    class _RejectingMetal:
        name = "metal"
        backend_name = "metal"
        supports_coarse_trunk = False
        supports_fine_ops = True
        supported_precisions = ("exact",)

        def is_available(self) -> bool:
            return False

        def describe_hardware(self) -> dict[str, Any]:
            return {
                "backend": "metal",
                "available": False,
                "eligible": False,
                "device": "Apple M4 Max",
                "details": "missing metaljax_fbc_kernels_abi",
                "reason": "missing_abi",
                "missing_extras": ["metaljax"],
                "capabilities": {},
                "supported_precisions": ["exact"],
            }

    metal_mod = types.ModuleType("ariax_formers.metal.backend")
    metal_mod.get_metal_af2_backend = lambda: _RejectingMetal()
    monkeypatch.setitem(sys.modules, "ariax_formers.metal.backend", metal_mod)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(afm_backends.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(afm_backends, "_safe_find_spec", lambda name: name == "jax")

    probe = afm_backends.probe_accelerators()
    metal_row = next(r for r in probe["accelerators"] if r["kind"] == "metal")
    assert metal_row["available"] is False
    assert metal_row["reason"] == "missing_abi"
    assert "metaljax_fbc_kernels_abi" in metal_row["details"]


def test_audit_11_accelerated_restores_shared_classes_and_live_runmodel(monkeypatch):
    class _Transition:
        def __call__(self, x):
            return ("stock_trans", x)

    class _RunModel:
        def __init__(self):
            self.config = types.SimpleNamespace(
                model=types.SimpleNamespace(global_config=types.SimpleNamespace(bfloat16=True, use_cueq=False))
            )
            self.apply = lambda p, k, f: ("stock_apply", p)

    orig_trans = _Transition.__call__
    orig_rm_init = _RunModel.__init__

    mod_mm = types.ModuleType("alphafold.model.modules")
    mod_mm.Transition = _Transition
    mod_model = types.ModuleType("alphafold.model.model")
    mod_model.RunModel = _RunModel
    mod_cf_models = types.ModuleType("colabfold.alphafold.models")
    mod_cf_models.load_models_and_params = lambda *a, **kw: ("cf_load",)

    for name, mod in (
        ("alphafold", types.ModuleType("alphafold")),
        ("alphafold.model", types.ModuleType("alphafold.model")),
        ("alphafold.model.modules", mod_mm),
        ("alphafold.model.model", mod_model),
        ("colabfold", types.ModuleType("colabfold")),
        ("colabfold.alphafold", types.ModuleType("colabfold.alphafold")),
        ("colabfold.alphafold.models", mod_cf_models),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    from ariax_formers.plugins import unpatch_target

    unpatch_target("colabfold")
    unpatch_target("alphafold2")
    live_rm = None
    orig_live_apply = None
    try:
        with afm.accelerated(targets={"alphafold2", "colabfold"}) as res:
            assert res["alphafold2"].active is True
            assert res["colabfold"].active is True
            assert _Transition.__call__ is not orig_trans
            assert _RunModel.__init__ is not orig_rm_init
            live_rm = _RunModel()
            assert getattr(live_rm.apply, "_afm_tier1_wrapped", False) is True
            orig_live_apply = live_rm.apply.__wrapped__

        # After context exit, BOTH shared classes AND the live RunModel instance are restored verbatim!
        assert _Transition.__call__ is orig_trans
        assert _RunModel.__init__ is orig_rm_init
        assert live_rm is not None and not getattr(live_rm.apply, "_afm_tier1_wrapped", False)
        assert live_rm.apply is orig_live_apply

        # Also verify out-of-order manual unpatch restores exact original callable.
        assert afm.patch_alphafold2().active is True
        assert afm.patch_colabfold().active is True
        unpatch_target("alphafold2")
        unpatch_target("colabfold")
        assert _Transition.__call__ is orig_trans
        assert _RunModel.__init__ is orig_rm_init
    finally:
        unpatch_target("colabfold")
        unpatch_target("alphafold2")


def test_audit_12_strict_activate_rolls_back_on_failure(monkeypatch):
    class _Transition:
        def __call__(self, x):
            return ("stock", x)

    orig_trans = _Transition.__call__
    mod_mm = types.ModuleType("alphafold.model.modules")
    mod_mm.Transition = _Transition
    monkeypatch.setitem(sys.modules, "alphafold", types.ModuleType("alphafold"))
    monkeypatch.setitem(sys.modules, "alphafold.model", types.ModuleType("alphafold.model"))
    monkeypatch.setitem(sys.modules, "alphafold.model.modules", mod_mm)
    monkeypatch.setitem(sys.modules, "alphafold3", None)

    monkeypatch.setenv("AFM_BACKEND", "cuda")
    monkeypatch.setenv("AFM_PRECISION", "exact")
    with pytest.raises(RuntimeError, match="alphafold3"):
        afm.activate(
            backend="tpu",
            precision="exact",
            strict=True,
            verbose=True,
            targets={"alphafold2", "alphafold3"},
        )

    assert _Transition.__call__ is orig_trans
    assert afm.get_status()["plugins"]["alphafold2"]["active"] is False
    assert not any(isinstance(f, afm_hook._AriaxAutoPatchFinder) for f in sys.meta_path)
    assert os.environ["AFM_BACKEND"] == "cuda"
    assert os.environ["AFM_PRECISION"] == "exact"
    assert "AFM_VERBOSE" not in os.environ
    assert "AFM_AUTO_PATCH_STRICT" not in os.environ


def test_audit_13_defaults_inherit_env_cuda_only_filter_and_precision_check(monkeypatch):
    monkeypatch.setenv("AFM_BACKEND", "tpu")
    monkeypatch.setenv("AFM_PRECISION", "big")

    # Default None preserves existing env vars instead of overwriting with auto/exact.
    res = afm.activate(targets={"boltz2", "boltzgen", "protenix", "openfold3", "esmfold2", "hf_esmfold"})
    assert os.environ["AFM_BACKEND"] == "tpu"
    assert os.environ["AFM_PRECISION"] == "big"
    for name, pr in res.items():
        assert pr.active is False
        assert pr.reason == "cuda_only_plugin_on_tpu", name

    with afm.accelerated(targets={"boltz2"}) as ctx_res:
        assert os.environ["AFM_BACKEND"] == "tpu"
        assert os.environ["AFM_PRECISION"] == "big"
        assert ctx_res["boltz2"].active is False
        assert ctx_res["boltz2"].reason == "cuda_only_plugin_on_tpu"
    assert os.environ["AFM_BACKEND"] == "tpu"
    assert os.environ["AFM_PRECISION"] == "big"

    # Explicit CUDA-only target under strict=True raises on metal/tpu.
    with pytest.raises(RuntimeError, match="cuda_only_plugin_on_tpu"):
        afm.activate(backend="tpu", precision="exact", strict=True, targets={"boltz2"})
    assert os.environ["AFM_PRECISION"] == "big"

    # Unsupported precision on metal/tpu fails fast under strict=True and rolls back.
    with pytest.raises(ValueError, match="Unsupported precision 'big' for backend 'tpu'"):
        afm.activate(backend="tpu", precision="big", strict=True, targets={"alphafold2"})
    assert os.environ["AFM_PRECISION"] == "big"

    # Fine op dispatch declines cleanly under unsupported precision (fail-open when strict=False).
    class _TpuExactOnly:
        name = "tpu"
        backend_name = "tpu"
        supports_coarse_trunk = False
        supports_fine_ops = True
        supported_precisions = ("exact",)

        def is_available(self) -> bool:
            return True

        def get_sublayer_ops(self) -> dict[str, Any]:
            return {"transition": lambda inst, orig, x: ("tpu_trans", x)}

    handled, _ = af2_common.dispatch_af2_sublayer_op(
        "transition", object(), lambda _s, x: ("stock", x), "z", backend=_TpuExactOnly(), strict=False
    )
    assert handled is False
    with pytest.raises(ValueError, match="Unsupported precision 'big'"):
        af2_common.dispatch_af2_sublayer_op(
            "transition", object(), lambda _s, x: ("stock", x), "z", backend=_TpuExactOnly(), strict=True
        )


def test_audit_14_enable_user_rejects_inactive_and_doctor_distinguishes_operational(
    monkeypatch, capsys, tmp_path: Path
):
    # 1. Reject enable --user when site.ENABLE_USER_SITE is False.
    monkeypatch.setattr(cli.site, "ENABLE_USER_SITE", False)
    capsys.readouterr()
    rc = cli.main(["enable", "--user"])
    assert rc != 0
    assert "ENABLE_USER_SITE" in capsys.readouterr().err

    # 2. Doctor distinguishes installed vs operational and reports exact uninstall command.
    sp = tmp_path / "inactive_sp"
    assert cli.main(["enable", "--site-packages", str(sp)]) == 0
    capsys.readouterr()
    assert cli.main(["doctor", "--json", "--site-packages", str(sp)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["autoloader"]["installed"] is True
    assert doc["autoloader"]["enabled"] is True
    assert doc["autoloader"]["operational"] is False
    assert doc["autoloader"]["uninstall_commands"] == [f"ariax-formers disable --site-packages {sp.resolve()}"]

    # 3. Generated .pth embeds package parent dir so it works even without PYTHONPATH.
    clean_env = dict(os.environ)
    clean_env.pop("PYTHONPATH", None)
    clean_env.pop("AFM_DISABLE", None)
    probe = (
        f"import site, sys; site.addsitedir({str(sp)!r}); "
        "assert any(type(f).__name__ == '_AriaxAutoPatchFinder' for f in sys.meta_path); "
        "assert 'jax' not in sys.modules and 'torch' not in sys.modules and 'numpy' not in sys.modules; "
        "print('DISCOVERED_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "DISCOVERED_OK"

    # When directory IS on sys.path, doctor marks it operational.
    monkeypatch.setattr(cli, "sys", cli.sys)
    monkeypatch.setattr(sys, "path", [str(sp.resolve()), *sys.path])
    capsys.readouterr()
    assert cli.main(["doctor", "--json", "--site-packages", str(sp)]) == 0
    doc_op = json.loads(capsys.readouterr().out)
    assert doc_op["autoloader"]["operational"] is True


def test_audit_15_blanket_activate_never_imports_bindcraft(monkeypatch):
    for key in list(sys.modules):
        if key == "bindcraft" or key.startswith("bindcraft."):
            monkeypatch.delitem(sys.modules, key, raising=False)

    attempts: list[str] = []

    class _BindCraftBlocker:
        def find_spec(self, fullname, path, target=None):
            if fullname == "bindcraft" or fullname.startswith("bindcraft."):
                attempts.append(fullname)
                raise AssertionError(f"Unexpected bindcraft import attempt: {fullname}")
            return None

    blocker = _BindCraftBlocker()
    monkeypatch.setattr(sys, "meta_path", [blocker, *sys.meta_path])

    with afm.accelerated(backend="cuda", precision="exact", strict=False) as res:
        assert res["bindcraft2"].active is False
        assert res["bindcraft2"].reason == "bindcraft_not_loaded"
    assert af2_common.safe_import_module("bindcraft.af.alphafold.model.modules_multimer") is None
    assert attempts == []


# ---------------------------------------------------------------------------
# Re-audit regression tests (strict AF2 handoff, honest AF3, GC/unhashable,
# lazy hook rollback, direct plugin eligibility & boltz2 big, inert .pth)
# ---------------------------------------------------------------------------


def test_reaudit_strict_af2_hands_off_cleanly_to_fine_only_real_adapters(monkeypatch):
    """Fine-only real Metal/TPU adapters must NOT crash strict AF2 with no_coarse_trunk_backend."""
    from ariax_formers.metal.backend import MetalAf2Backend
    from ariax_formers.tpu.backend import TpuAf2Backend

    fake_frame = types.SimpleNamespace(params_frozen=True, params={"w": 1}, frame_id=1)
    monkeypatch.setattr(af2_common, "_is_haiku_running_init", lambda: False)
    monkeypatch.setattr(af2_common, "get_current_haiku_frame", lambda: fake_frame)
    monkeypatch.setattr(af2_common, "_in_outer_alphafold_scope", lambda: False)
    monkeypatch.setenv("AFM_AUTO_PATCH_STRICT", "1")
    gc_bf16 = types.SimpleNamespace(bfloat16=True, use_cueq=False)

    fine_hits: list[str] = []

    class _FakeTransition:
        global_config = gc_bf16
        config = types.SimpleNamespace()

        def __call__(self, act, mask, is_training=False):
            return ("stock_trans", act)

    class _FakeAlphaFold:
        global_config = gc_bf16
        config = types.SimpleNamespace()

        def __call__(self, batch, is_training=False, safe_key=None):
            return _FakeTransition()(batch["x"], batch["mask"], is_training=is_training)

    class _FakeEmbeddingsAndEvoformer:
        global_config = gc_bf16
        config = types.SimpleNamespace()

        def __call__(self, msa_act, pair_act, seq_mask, msa_mask, is_training=False, safe_key=None):
            return _FakeTransition()(msa_act, msa_mask, is_training=is_training)

    class _FakeArr:
        def __init__(self, shape):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = "bfloat16"

    for label, real_backend in (("metal", MetalAf2Backend()), ("tpu", TpuAf2Backend())):
        fine_hits.clear()
        assert real_backend.supports_coarse_trunk is False
        assert real_backend.supports_fine_ops is True

        monkeypatch.setattr(real_backend, "is_available", lambda: True)
        monkeypatch.setattr(
            real_backend,
            "get_sublayer_ops",
            lambda lbl=label: {
                "transition": lambda inst, orig, act, mask, **kw: (
                    fine_hits.append(lbl) or (f"{lbl}_fine_trans", act)
                )
            },
        )

        # Wrap coarse-handoff (AlphaFold tier2 + EmbeddingsAndEvoformer) and fine-op seams directly.
        af_wrapped = af2_common._wrap_alphafold_call(
            _FakeAlphaFold.__call__, plugin_name="alphafold2", strict=True
        )
        ee_wrapped = af2_common._wrap_embeddings_and_evoformer_call(
            _FakeEmbeddingsAndEvoformer.__call__, plugin_name="alphafold2", strict=True
        )
        trans_wrapped = af2_common._make_fine_sublayer_factory("transition")(
            _FakeTransition.__call__, plugin_name="alphafold2", strict=True
        )
        monkeypatch.setattr(_FakeTransition, "__call__", trans_wrapped)

        with af2_common.override_af2_backend(real_backend):
            out_af = af_wrapped(
                _FakeAlphaFold(),
                {"x": "t", "mask": "m"},
                is_training=False,
            )
            out_ee = ee_wrapped(
                _FakeEmbeddingsAndEvoformer(),
                _FakeArr((4, 8, 256)),
                _FakeArr((8, 8, 128)),
                _FakeArr((8,)),
                _FakeArr((4, 8)),
                is_training=False,
            )
        assert out_af == (f"{label}_fine_trans", "t")
        assert out_ee[0] == f"{label}_fine_trans"
        assert fine_hits == [label, label]

        # Restore before next iteration.
        monkeypatch.setattr(
            _FakeTransition,
            "__call__",
            lambda self, act, mask, is_training=False: ("stock_trans", act),
        )


def test_reaudit_honest_af3_doctor_and_strict_cuda_gating(monkeypatch):
    """Real Metal/TPU adapters advertise honest AF3 fallback; no CUDA bridge entry without CUDA."""
    from ariax_formers.metal.backend import MetalAf2Backend
    from ariax_formers.tpu.backend import TpuAf2Backend

    real_metal = MetalAf2Backend()
    real_tpu = TpuAf2Backend()
    assert real_metal.supports_af3_ops is False and real_metal.get_af3_ops() == {}
    assert real_tpu.supports_af3_ops is True and set(real_tpu.get_af3_ops()) >= {
        "PairformerStack",
        "PairformerIteration",
        "MsaModule",
        "dispatch",
    }

    monkeypatch.setattr(real_metal, "is_available", lambda: True)
    monkeypatch.setattr(real_tpu, "is_available", lambda: True)
    m_mod = types.ModuleType("ariax_formers.metal.backend")
    m_mod.get_metal_af2_backend = lambda: real_metal
    t_mod = types.ModuleType("ariax_formers.tpu.backend")
    t_mod.get_tpu_af2_backend = lambda: real_tpu
    monkeypatch.setitem(sys.modules, "ariax_formers.metal.backend", m_mod)
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu.backend", t_mod)

    monkeypatch.setattr(afm_backends, "_safe_find_spec", lambda name: name == "alphafold3")
    rows_metal = {r["tool"]: r for r in afm_backends.discover_tools("metal")}
    assert rows_metal["alphafold3"]["accelerated"] is False
    assert rows_metal["alphafold3"]["status"] == "graceful fail-open"
    assert "fallback" in rows_metal["alphafold3"]["mode"].lower()

    rows_tpu = {r["tool"]: r for r in afm_backends.discover_tools("tpu")}
    assert rows_tpu["alphafold3"]["accelerated"] is True
    assert rows_tpu["alphafold3"]["status"] == "accelerated"
    assert "tpu" in rows_tpu["alphafold3"]["mode"].lower()

    # With NO available accelerator (no Metal, no TPU, no CUDA), resolved_backend_allows_cuda()
    # MUST return False under both AFM_BACKEND=auto and unavailable AFM_BACKEND=cuda.
    class _UnavailCuda:
        name = "cuda"
        backend_name = "cuda"

        def is_available(self) -> bool:
            return False

    monkeypatch.setitem(sys.modules, "ariax_formers.metal.backend", None)
    monkeypatch.setitem(sys.modules, "ariax_formers.tpu.backend", None)
    monkeypatch.setattr(afm_backends, "_CUDA_BACKEND_FACTORY", lambda: _UnavailCuda())

    cuda_bridge_calls: list[str] = []
    fake_pf_ops = types.ModuleType("ariax_formers.jax.pairformer_ops")
    fake_pf_ops.ensure_pairformer_ffi_registered = lambda: cuda_bridge_calls.append("register") or True
    fake_pf_ops.build_af3_packed_slab = lambda *a, **kw: cuda_bridge_calls.append("pack") or None
    fake_pf_ops.af3_ffi_backend = lambda *a, **kw: cuda_bridge_calls.append("ffi") or ("bad",)
    monkeypatch.setitem(sys.modules, "ariax_formers.jax.pairformer_ops", fake_pf_ops)

    class _FakeAF3PFI:
        with_single = True

        def __call__(self, act, pair_mask, single_act=None, seq_mask=None):
            return ("stock_af3", act, single_act)

    mod_modules = types.ModuleType("alphafold3.model.network.modules")
    mod_modules.PairFormerIteration = _FakeAF3PFI
    monkeypatch.setitem(sys.modules, "alphafold3", types.ModuleType("alphafold3"))
    monkeypatch.setitem(sys.modules, "alphafold3.model", types.ModuleType("alphafold3.model"))
    monkeypatch.setitem(sys.modules, "alphafold3.model.network", types.ModuleType("alphafold3.model.network"))
    monkeypatch.setitem(sys.modules, "alphafold3.model.network.modules", mod_modules)

    saved_explicit = af3_plugin._AF3_FFI_EXPLICIT
    saved_backend = af3_plugin._AF3_FFI_BACKEND
    saved_reg = af3_plugin._AF3_FFI_REGISTERED
    af3_plugin.unpatch_alphafold3()
    try:
        for req in ("auto", "cuda"):
            monkeypatch.setenv("AFM_BACKEND", req)
            assert afm_backends.is_cuda_selected() is False
            assert afm_backends.resolved_backend_allows_cuda() is False
            af3_plugin._AF3_FFI_EXPLICIT = False
            af3_plugin._AF3_FFI_BACKEND = af3_plugin._lazy_af3_ffi_backend
            af3_plugin._AF3_FFI_REGISTERED = False
            assert af3_plugin.patch_alphafold3().active is True
            assert _FakeAF3PFI()("z", "pm", "s", "sm") == ("stock_af3", "z", "s")
            af3_plugin.unpatch_alphafold3()
        assert cuda_bridge_calls == []
    finally:
        af3_plugin.unpatch_alphafold3()
        af3_plugin._AF3_FFI_EXPLICIT = saved_explicit
        af3_plugin._AF3_FFI_BACKEND = saved_backend
        af3_plugin._AF3_FFI_REGISTERED = saved_reg


def test_reaudit_run_model_gc_and_unhashable_instances():
    """Patched hashable AND unhashable RunModel instances must GC BEFORE unpatch()."""
    import gc
    import weakref

    gc_bf16 = types.SimpleNamespace(bfloat16=True, use_cueq=False)

    class _HashableRM:
        def __init__(self, mode: str = "lambda_self"):
            self.config = types.SimpleNamespace(model=types.SimpleNamespace(global_config=gc_bf16))
            self.tag = mode
            if mode == "lambda_self":
                self.apply = lambda p, k, f: ("stock_self", self.tag, p)
            elif mode == "bound":
                self.apply = types.MethodType(self._bound_apply, self)
            # else: inherits class apply

        def _bound_apply(self, p, k, f):
            return ("bound", self.tag, p)

        def apply(self, p, k, f):
            return ("cls", self.tag, p)

    class _UnhashableRM(_HashableRM):
        __hash__ = None  # type: ignore[assignment]

        def __eq__(self, other):
            return self is other

    af2_common.restore_run_model_instances("gc_test")
    refs = []
    for cls in (_HashableRM, _UnhashableRM):
        for mode in ("lambda_self", "bound", "inherited"):
            inst = cls(mode)
            af2_common._ensure_run_model_apply_wrapped(inst, plugin_name="gc_test", strict=False)
            assert getattr(inst.apply, "_afm_tier1_wrapped", False) is True
            refs.append(weakref.ref(inst))
            del inst
    gc.collect()
    assert all(r() is None for r in refs), f"Leaked model instances: {[r() for r in refs if r() is not None]}"
    assert len(af2_common._WRAPPED_RUN_MODELS) == 0

    # Live unhashable instance restores verbatim on restore_run_model_instances().
    live = _UnhashableRM("bound")
    orig_apply = live.apply
    af2_common._ensure_run_model_apply_wrapped(live, plugin_name="gc_test", strict=False)
    assert getattr(live.apply, "_afm_tier1_wrapped", False) is True
    assert af2_common.restore_run_model_instances("gc_test") == 1
    assert not getattr(live.apply, "_afm_tier1_wrapped", False)
    assert live.apply == orig_apply


def test_reaudit_lazy_hook_cleanup_and_strict_rollback(monkeypatch, tmp_path: Path):
    """Lazy bindcraft2 & colabfold patches installed via meta_path must unwind cleanly."""
    from ariax_formers.plugins import unpatch_target

    # Build real importable fake modules on disk so sys.meta_path _PostImportLoader fires.
    pkg_root = tmp_path / "lazy_pkgs"
    (pkg_root / "bindcraft").mkdir(parents=True)
    (pkg_root / "bindcraft" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_root / "bindcraft" / "af" / "alphafold" / "model").mkdir(parents=True)
    (pkg_root / "bindcraft" / "af" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_root / "bindcraft" / "af" / "alphafold" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_root / "bindcraft" / "af" / "alphafold" / "model" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_root / "bindcraft" / "af" / "alphafold" / "model" / "modules_multimer.py").write_text(
        "class AlphaFold:\n"
        "    def __call__(self, *a, **kw):\n"
        "        return ('stock_bc', a)\n",
        encoding="utf-8",
    )
    (pkg_root / "colabfold" / "alphafold").mkdir(parents=True)
    (pkg_root / "colabfold" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_root / "colabfold" / "alphafold" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_root / "colabfold" / "alphafold" / "models.py").write_text(
        "def load_models_and_params(*a, **kw):\n"
        "    return ('stock_cf',)\n",
        encoding="utf-8",
    )
    (pkg_root / "alphafold" / "model").mkdir(parents=True)
    (pkg_root / "alphafold" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_root / "alphafold" / "model" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_root / "alphafold" / "model" / "modules.py").write_text(
        "class Transition:\n"
        "    def __call__(self, x):\n"
        "        return ('stock_tr', x)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(pkg_root))

    for mod_name in list(sys.modules):
        if mod_name in ("bindcraft", "colabfold", "alphafold") or mod_name.startswith(
            ("bindcraft.", "colabfold.", "alphafold.")
        ):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    unpatch_target("bindcraft2")
    unpatch_target("colabfold")
    unpatch_target("alphafold2")

    # (a) Lazy bindcraft2 imported INSIDE accelerated() must unpatch on exit.
    orig_bc_call = None
    bc_mod = None
    try:
        with afm.accelerated(backend="cuda", precision="exact", targets={"bindcraft2"}):
            import bindcraft.af.alphafold.model.modules_multimer as bc_mm  # type: ignore[import-not-found]

            bc_mod = bc_mm
            orig_bc_call = bc_mm.AlphaFold.__call__
            assert afm.get_status()["plugins"]["bindcraft2"]["active"] is True
        assert afm.get_status()["plugins"]["bindcraft2"]["active"] is False
        assert bc_mod is not None and orig_bc_call is not None
        assert bc_mod.AlphaFold.__call__ is not orig_bc_call
        assert bc_mod.AlphaFold.__call__(object()) == ("stock_bc", ())
    finally:
        unpatch_target("bindcraft2")

    # (b) Failing strict activate() must roll back a lazily installed ColabFold patch.
    # Pre-load colabfold.alphafold.models only via trigger: import alphafold.model.modules triggers colabfold.
    import importlib

    cf_models = importlib.import_module("colabfold.alphafold.models")
    orig_cf_load = cf_models.load_models_and_params
    monkeypatch.setitem(sys.modules, "alphafold3", None)
    unpatch_target("colabfold")
    unpatch_target("alphafold2")

    # Ensure a pre-existing lazy finder triggers colabfold right when alphafold.model.modules loads.
    afm_hook.remove_lazy_hooks()
    pre_finder = afm_hook.install_lazy_hooks(targets={"colabfold", "alphafold2"}, strict=True)
    assert pre_finder is not None
    try:
        with pytest.raises(RuntimeError, match="alphafold3"):
            afm.activate(
                backend="cuda",
                precision="exact",
                strict=True,
                targets={"alphafold2", "alphafold3"},
            )
        assert afm.get_status()["plugins"]["colabfold"]["active"] is False
        assert afm.get_status()["plugins"]["alphafold2"]["active"] is False
        assert cf_models.load_models_and_params is orig_cf_load
    finally:
        afm_hook.remove_lazy_hooks()
        unpatch_target("colabfold")
        unpatch_target("alphafold2")


def test_reaudit_direct_patch_eligibility_and_boltz2_big_precision(monkeypatch):
    """Direct patch_*() enforces backend eligibility; AFM_PRECISION=big maps to comp_storage."""
    from ariax_formers import plugins as afm_plugins
    from ariax_formers.plugins import boltz2 as boltz2_plugin

    mps_capable = (
        "boltz2",
        "boltzgen",
        "protenix",
        "openfold3",
        "esmfold2",
        "hf_esmfold",
        "mpnn",
        "sparse_models",
    )
    cuda_only: tuple[str, ...] = ()
    monkeypatch.setenv("AFM_PRECISION", "exact")
    monkeypatch.setenv("AFM_BACKEND", "metal")
    for name in mps_capable:
        assert afm_plugins.check_plugin_backend_eligibility(name, strict=True) is None

    for backend, blocked in (("metal", cuda_only), ("tpu", mps_capable)):
        monkeypatch.setenv("AFM_BACKEND", backend)
        expected_reason = f"cuda_only_plugin_on_{backend}"
        if backend == "tpu":
            assert boltz2_plugin.patch_boltz2().reason == expected_reason
            assert afm.patch_boltz2().reason == expected_reason
        results = afm_plugins.patch_all(set(blocked))
        for name in blocked:
            assert results[name].reason == expected_reason
            assert afm_plugins.patch_target(name).reason == expected_reason
            res = afm_plugins.get_plugin(name).patch()
            assert res.active is False and res.reason == expected_reason, (backend, name, res)
            with pytest.raises(RuntimeError, match=expected_reason):
                afm_plugins.get_plugin(name).patch(strict=True)

    # Under CUDA (mocked available), AFM_PRECISION=big translates to comp_storage (NOT exact),
    # and AFM_PRECISION=fast translates to fast_mxfp8.
    class _AvailCuda:
        name = "cuda"
        backend_name = "cuda"

        def is_available(self) -> bool:
            return True

    monkeypatch.setattr(afm_backends, "_CUDA_BACKEND_FACTORY", lambda: _AvailCuda())

    fake_pf_mod = types.ModuleType("boltz.model.layers.pairformer")

    class _FakePM:
        def forward(self, s, z):
            return s, z

    fake_pf_mod.PairformerModule = _FakePM
    monkeypatch.setitem(sys.modules, "boltz", types.ModuleType("boltz"))
    monkeypatch.setitem(sys.modules, "boltz.model", types.ModuleType("boltz.model"))
    monkeypatch.setitem(sys.modules, "boltz.model.layers", types.ModuleType("boltz.model.layers"))
    monkeypatch.setitem(sys.modules, "boltz.model.layers.pairformer", fake_pf_mod)

    boltz2_plugin.unpatch_boltz2()
    try:
        monkeypatch.setenv("AFM_BACKEND", "metal")
        assert boltz2_plugin.patch_boltz2(strict=True).active
        assert afm.patch_boltz2(strict=True).active
        assert afm_plugins.patch_all({"boltz2"})["boltz2"].active
        boltz2_plugin.unpatch_boltz2()

        monkeypatch.setenv("AFM_BACKEND", "cuda")
        monkeypatch.setenv("AFM_PRECISION", "big")
        r_big = afm.activate(backend="cuda", precision="big", targets={"boltz2"})
        assert r_big["boltz2"].active is True
        assert boltz2_plugin.PLUGIN._precision_mode == "comp_storage"
        boltz2_plugin.unpatch_boltz2()

        r_big_direct = boltz2_plugin.patch_boltz2()
        assert r_big_direct.active is True
        assert boltz2_plugin.PLUGIN._precision_mode == "comp_storage"
        boltz2_plugin.unpatch_boltz2()

        monkeypatch.setenv("AFM_PRECISION", "fast")
        r_fast_direct = afm.patch_boltz2()
        assert r_fast_direct.active is True
        assert boltz2_plugin.PLUGIN._precision_mode == "fast_mxfp8"
        boltz2_plugin.unpatch_boltz2()

        # Explicit precision_mode override still wins.
        r_exp = boltz2_plugin.patch_boltz2(precision_mode="exact")
        assert r_exp.active is True
        assert boltz2_plugin.PLUGIN._precision_mode == "exact"
    finally:
        boltz2_plugin.unpatch_boltz2()


def test_reaudit_doctor_inert_pth_detection(monkeypatch, capsys, tmp_path: Path):
    """doctor must mark inert .pth files as installed (NOT operational)."""
    sp = tmp_path / "active_sp"
    sp.mkdir()
    monkeypatch.setattr(sys, "path", [str(sp.resolve()), *sys.path])
    pth = sp / cli.AUTOLOAD_PTH_NAME

    inert_cases = [
        ("", "hook_missing_or_commented"),
        ("# commented out hook\n", "hook_missing_or_commented"),
        ("/some/dir\n", "hook_missing_or_commented"),
        ("import os\n", "hook_missing_install_call"),
        ("import os  # ariax_formers._hook.sitecustomize install_lazy_hooks\n", "hook_missing_install_call"),
        ("import (\n", "hook_syntax_error"),
        (cli._build_autoload_pth_content(tmp_path / "nonexistent_checkout"), "package_not_discoverable"),
    ]
    for content, expected_reason in inert_cases:
        pth.write_text(content, encoding="utf-8")
        capsys.readouterr()
        assert cli.main(["doctor", "--json", "--site-packages", str(sp)]) == 0
        doc = json.loads(capsys.readouterr().out)
        auto = doc["autoloader"]
        assert auto["installed"] is True, content
        assert auto["operational"] is False, (content, auto)
        assert auto["entries"][0]["reason"] == expected_reason, (content, auto)

    # Custom --site-packages pointing to user-site while ENABLE_USER_SITE=False must be NOT operational.
    fake_user_site = tmp_path / "user_sp"
    fake_user_site.mkdir()
    (fake_user_site / cli.AUTOLOAD_PTH_NAME).write_text(
        cli._build_autoload_pth_content(Path(afm.__file__).resolve().parent.parent),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli.site, "ENABLE_USER_SITE", False)
    monkeypatch.setattr(cli, "_user_site_path", lambda: fake_user_site.resolve())
    monkeypatch.setattr(sys, "path", [str(fake_user_site.resolve()), *sys.path])
    capsys.readouterr()
    assert cli.main(["doctor", "--json", "--site-packages", str(fake_user_site)]) == 0
    doc_u = json.loads(capsys.readouterr().out)
    assert doc_u["autoloader"]["installed"] is True
    assert doc_u["autoloader"]["operational"] is False
    assert doc_u["autoloader"]["entries"][0]["reason"] == "user_site_disabled"


def test_startup_banner_once_per_process_and_opt_outs(monkeypatch):
    for var in ("AFM_DISABLE", "AFM_NO_BANNER", "AFM_QUIET", "AFM_BANNER", "LOCAL_RANK", "RANK", "NO_COLOR"):
        monkeypatch.delenv(var, raising=False)
    afm_backends.reset_activation_banners()

    buf = io.StringIO()
    assert afm_backends.emit_startup_banner("cuda", "PyTorch sm120a", stream=buf) is False
    monkeypatch.setenv("AFM_BANNER", "1")
    assert afm_backends.emit_startup_banner("cuda", "PyTorch sm120a", stream=buf) is True
    assert afm_backends.emit_startup_banner("cuda", "second call", stream=buf) is False
    monkeypatch.delenv("AFM_BANNER", raising=False)
    out = buf.getvalue()
    assert "▄▀█ █▀█ █ ▄▀█ ▀▄▀ ▄▄ █▀▀ █▀█ █▀█ █▀▄▀█ █▀▀ █▀█ █▀" in out
    assert f"Powered by ariax-formers {afm.__version__}" in out
    assert "CUDA (PyTorch sm120a)" in out
    assert "AFM_NO_BANNER=1" in out
    assert "\033[" not in out  # non-TTY StringIO emits clean plain text

    # TTY emits ANSI color unless NO_COLOR or TERM=dumb is set.
    class _FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setenv("TERM", "xterm-256color")
    afm_backends.reset_activation_banners()
    tty = _FakeTTY()
    assert afm_backends.emit_startup_banner("metal", "Apple M5 Max", stream=tty) is True
    assert "\033[38;5;45m" in tty.getvalue()

    monkeypatch.setenv("TERM", "dumb")
    afm_backends.reset_activation_banners()
    tty_dumb = _FakeTTY()
    assert afm_backends.emit_startup_banner("metal", "Apple M5 Max", stream=tty_dumb) is True
    assert "\033[" not in tty_dumb.getvalue()
    monkeypatch.setenv("TERM", "xterm-256color")

    monkeypatch.setenv("NO_COLOR", "1")
    afm_backends.reset_activation_banners()
    tty2 = _FakeTTY()
    assert afm_backends.emit_startup_banner("metal", "Apple M5 Max", stream=tty2) is True
    assert "\033[" not in tty2.getvalue()
    monkeypatch.delenv("NO_COLOR", raising=False)

    # Opt-outs: AFM_NO_BANNER=1, AFM_QUIET=1, AFM_BANNER=0, non-zero LOCAL_RANK.
    for key, val in (
        ("AFM_NO_BANNER", "1"),
        ("AFM_QUIET", "1"),
        ("AFM_BANNER", "0"),
        ("LOCAL_RANK", "1"),
        ("AFM_DISABLE", "1"),
    ):
        afm_backends.reset_activation_banners()
        monkeypatch.setenv(key, val)
        b2 = io.StringIO()
        assert afm_backends.emit_startup_banner("cuda", "sm120a", stream=b2) is False
        assert b2.getvalue() == ""
        monkeypatch.delenv(key, raising=False)


def test_banner_device_polish_cuda_metal_tpu_and_compact_subtitle(monkeypatch, capsys):
    assert (
        afm_backends.format_cuda_device_detail("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "sm120a")
        == "RTX PRO 6000, sm_120a"
    )
    assert afm_backends.format_cuda_device_detail("NVIDIA H100 80GB HBM3", "sm_90a") == "H100 80GB HBM3, sm_90a"
    assert afm_backends.format_cuda_device_detail("NVIDIA GeForce RTX 5090", "sm120a") == "RTX 5090, sm_120a"
    assert afm_backends.format_cuda_device_detail("", "sm89") == "sm_89"

    from ariax_formers.metal import _apple as metal_apple
    from ariax_formers.metal import _metal_memory_policy as metal_mem
    from ariax_formers.metal.backend import MetalAf2Backend
    from ariax_formers.tpu import _tpu as tpu_mod
    from ariax_formers.tpu.backend import TpuAf2Backend

    monkeypatch.setattr(metal_apple, "_native_apple", lambda: True)
    monkeypatch.setattr(metal_mem, "_chip_name", lambda: "Apple M5 Max")
    mb = MetalAf2Backend()
    assert mb.device_summary() == "Apple M5 Max"
    assert afm_backends.backend_details(mb) == "Apple M5 Max"

    # Startup banner uses clean device summary only; verbose banner keeps stage detail.
    afm_backends.reset_activation_banners()
    monkeypatch.setenv("AFM_VERBOSE", "1")
    monkeypatch.setenv("AFM_BANNER", "1")
    monkeypatch.delenv("AFM_NO_BANNER", raising=False)
    af2_common._emit_af2_banner("bindcraft2", mb, "fine:triangle_multiplication")
    err = capsys.readouterr().err
    startup_sub = [line for line in err.splitlines() if line.startswith("Powered by ariax-formers")][0]
    assert "Metal (Apple M5 Max)" in startup_sub
    assert "MetalDevice" not in startup_sub
    assert "fine:triangle_multiplication" not in startup_sub
    assert len(startup_sub) <= 90
    assert "[ariax-formers] Active: bindcraft2 -> Metal (Apple M5 Max, fine:triangle_multiplication)" in err

    # TPU device_summary returns concise SKU without repeating "TPU".
    monkeypatch.setattr(tpu_mod, "tpu_accelerator_name", lambda env=None: "v6e-1")
    tb = TpuAf2Backend()
    assert tb.device_summary(env={}) == "v6e"
    assert afm_backends.backend_details(tb) == "v6e"


def test_metal_and_tpu_fine_sublayers_decline_extended_kwargs(monkeypatch):
    """P0 regression: extended kwargs (pre_delta, return_updated_act, fused_gate_post_op) must fail open."""
    from ariax_formers.metal import _apple as metal_apple
    from ariax_formers.metal import backend as metal_backend
    from ariax_formers.tpu import backend as tpu_backend

    monkeypatch.setattr(metal_apple, "is_metal_backend", lambda: True)
    monkeypatch.setattr(metal_backend, "_precision_ok_for_bf16", lambda: True)
    monkeypatch.setattr(tpu_backend, "_tpu_backend_env_eligible", lambda: True)

    inst = types.SimpleNamespace(
        config=types.SimpleNamespace(orientation="per_row", num_head=4),
        global_config=types.SimpleNamespace(subbatch_size=None, get=lambda k, d=None: d),
    )
    orig = lambda *a, **kw: ("orig_act", "orig_delta")
    dummy_act = object()
    dummy_mask = object()

    for ext_kw in (
        {"pre_delta": None, "return_updated_act": True},
        {"fused_gate_post_op": (object(), object(), 0.25, 0)},
        {"kv_perm": object()},
    ):
        assert metal_backend._metal_sublayer_trimul(inst, orig, dummy_act, dummy_mask, **ext_kw) is None
        assert metal_backend._metal_sublayer_triattn(inst, orig, dummy_act, dummy_mask, **ext_kw) is None
        assert metal_backend._metal_sublayer_transition(inst, orig, dummy_act, dummy_mask, **ext_kw) is None
        assert tpu_backend._tpu_sublayer_trimul(inst, orig, dummy_act, dummy_mask, **ext_kw) is None
        assert tpu_backend._tpu_sublayer_triattn(inst, orig, dummy_act, dummy_mask, **ext_kw) is None
        assert tpu_backend._tpu_sublayer_transition(inst, orig, dummy_act, dummy_mask, **ext_kw) is None

    # Extra positional args beyond stock AF2 signature must also decline cleanly.
    assert metal_backend._metal_sublayer_trimul(inst, orig, dummy_act, dummy_mask, False, "extra") is None
    assert tpu_backend._tpu_sublayer_trimul(inst, orig, dummy_act, dummy_mask, False, "extra") is None


def test_experimental_metal_log_filter(monkeypatch):
    import logging

    from ariax_formers.metal import _apple as metal_apple

    flt = metal_apple._EXPERIMENTAL_METAL_FILTER
    rec_exp = logging.LogRecord(
        "jax._src.xla_bridge",
        logging.WARNING,
        __file__,
        1,
        "Platform 'metal' is experimental and not all JAX functionality may be correctly supported!",
        (),
        None,
    )
    rec_real = logging.LogRecord(
        "jax._src.xla_bridge",
        logging.WARNING,
        __file__,
        2,
        "Actual JAX bridge failure",
        (),
        None,
    )
    assert flt.filter(rec_exp) is False
    assert flt.filter(rec_real) is True


