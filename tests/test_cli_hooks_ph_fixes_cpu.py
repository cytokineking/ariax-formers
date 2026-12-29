# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU tests for Track F3 fixes: prebuild, doctor readiness, OpenDDE plugin,
Protein-Hunter top-level hooks & AFM-5, multi-venv torch ext manifests, and AFM_VERBOSE summary."""
from __future__ import annotations

import atexit
from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from unittest import mock

import pytest

import ariax_formers as afm
from ariax_formers import cli
from ariax_formers import plugins as afm_plugins
from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import backends as afm_backends
from ariax_formers.core.patch_manager import PATCH_MANAGER
from ariax_formers.plugins import opendde as opendde_plugin
from ariax_formers.torch import build as torch_build

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = str(REPO_ROOT / "python")


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "AFM_DISABLE",
        "AFM_BACKEND",
        "AFM_PRECISION",
        "AFM_AUTO_PATCH",
        "AFM_AUTO_PATCH_STRICT",
        "AFM_VERBOSE",
        "AFM_VERIFY",
        "AFM_CORE_SO",
        "AFM_TORCH_EXT_SO",
        "NVCC",
    ):
        env.pop(key, None)
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != PYTHON_DIR]
    env["PYTHONPATH"] = os.pathsep.join([PYTHON_DIR, *parts])
    if extra:
        env.update(extra)
    return env


@pytest.fixture(autouse=True)
def _cleanup_plugins_and_hooks():
    yield
    opendde_plugin.unpatch_opendde()
    afm_hook.remove_lazy_hooks()
    afm_backends.reset_backend_caches()


# ---------------------------------------------------------------------------
# 1. cli.py _cmd_prebuild across torch-only / jax-only / both / neither venvs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("has_jax", "has_torch", "expect_core", "expect_jax", "expect_torch"),
    [
        (False, True, True, False, True),
        (True, False, True, True, False),
        (True, True, True, True, True),
        (False, False, True, False, False),
    ],
)
def test_prebuild_cuda_framework_matrix(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    has_jax: bool,
    has_torch: bool,
    expect_core: bool,
    expect_jax: bool,
    expect_torch: bool,
):
    calls: list[tuple[str, object]] = []
    core_so = tmp_path / "libariax_formers_core_sm120a_0123456789abcdef.so"
    ffi_so = tmp_path / "libariax_formers_jax_ffi_sm120a_0123456789abcdef.so"
    ext_so = tmp_path / "libariax_formers_torch_ext_sm120a_2_7_0_fedcba9876543210.so"

    fake_jax_build = types.ModuleType("ariax_formers.jax.build")

    def _build_core(*, cc=None, force=False):
        calls.append(("core", (cc, force)))
        core_so.write_bytes(b"core")
        return core_so

    def _build_ffi(*, cc=None, core_so_path=None, force=False):
        calls.append(("jax_ffi", (cc, core_so_path, force)))
        ffi_so.write_bytes(b"ffi")
        return ffi_so

    def _arch_flags(cc):
        assert cc == (12, 0)
        return "sm120a", []

    fake_jax_build.build_core_lib = _build_core
    fake_jax_build.build_jax_ffi_lib = _build_ffi
    fake_jax_build.arch_flags = _arch_flags

    fake_torch_build = types.ModuleType("ariax_formers.torch.build")
    fake_torch_build._CUDA_CC_MAP = {(12, 0): ("sm120a", 120)}

    def _build_ext(*, arch_tag=None, core_so_path=None, has_cuda=None, force=False):
        calls.append(("torch_ext", (arch_tag, core_so_path, has_cuda, force)))
        ext_so.write_bytes(b"ext")
        return ext_so

    fake_torch_build.build_torch_ext = _build_ext

    monkeypatch.setitem(sys.modules, "ariax_formers.jax.build", fake_jax_build)
    monkeypatch.setitem(sys.modules, "ariax_formers.torch.build", fake_torch_build)
    if "ariax_formers.jax" in sys.modules:
        monkeypatch.setattr(sys.modules["ariax_formers.jax"], "build", fake_jax_build, raising=False)
    if "ariax_formers.torch" in sys.modules:
        monkeypatch.setattr(sys.modules["ariax_formers.torch"], "build", fake_torch_build, raising=False)
    monkeypatch.setattr(
        afm_backends,
        "_safe_find_spec",
        lambda name: has_jax if name == "jax" else (has_torch if name == "torch" else False),
    )
    if has_torch:
        import torch as _real_torch
        monkeypatch.setattr(_real_torch.version, "cuda", "12.8", raising=False)

    capsys.readouterr()
    rc = cli.main(["prebuild", "--backend", "cuda", "--arch", "sm120a", "--force"])
    assert rc == 0
    out = capsys.readouterr().out
    kinds = [k for k, _ in calls]
    assert ("core" in kinds) is expect_core
    assert ("jax_ffi" in kinds) is expect_jax
    assert ("torch_ext" in kinds) is expect_torch
    assert f"core_so   : {core_so}" in out
    if expect_jax:
        assert f"jax_ffi   : {ffi_so}" in out
    else:
        assert "jax_ffi   : skipped (jax not installed)" in out
    if expect_torch:
        assert f"torch_ext : {ext_so}" in out
        ext_call = next(payload for k, payload in calls if k == "torch_ext")
        assert ext_call == ("sm120a", core_so, True, True)
    else:
        assert "torch_ext : skipped (torch not installed)" in out


def test_prebuild_cuda_failure_returns_nonzero(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path):
    core_so = tmp_path / "core.so"
    core_so.write_bytes(b"core")
    fake_jax_build = types.ModuleType("ariax_formers.jax.build")
    fake_jax_build.build_core_lib = lambda *, cc=None, force=False: core_so
    fake_jax_build.arch_flags = lambda _cc: ("sm120a", [])

    fake_torch_build = types.ModuleType("ariax_formers.torch.build")
    fake_torch_build._CUDA_CC_MAP = {(12, 0): ("sm120a", 120)}

    def _fail_ext(**_kw):
        raise RuntimeError("missing Python.h")

    fake_torch_build.build_torch_ext = _fail_ext
    monkeypatch.setitem(sys.modules, "ariax_formers.jax.build", fake_jax_build)
    monkeypatch.setitem(sys.modules, "ariax_formers.torch.build", fake_torch_build)
    if "ariax_formers.jax" in sys.modules:
        monkeypatch.setattr(sys.modules["ariax_formers.jax"], "build", fake_jax_build, raising=False)
    if "ariax_formers.torch" in sys.modules:
        monkeypatch.setattr(sys.modules["ariax_formers.torch"], "build", fake_torch_build, raising=False)
    monkeypatch.setattr(afm_backends, "_safe_find_spec", lambda name: name == "torch")
    import torch as _real_torch
    monkeypatch.setattr(_real_torch.version, "cuda", "12.8", raising=False)

    rc = cli.main(["prebuild", "--backend", "cuda", "--arch", "sm120a"])
    assert rc == 1
    assert "missing Python.h" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 2. core/backends.py doctor honesty & CUDA compiler readiness
# ---------------------------------------------------------------------------


def test_doctor_cuda_readiness_warns_missing_nvcc_and_python_h(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
):
    assert afm_backends._normalize_cuda_arch_tags("sm_120") == ("sm120a", "sm120")
    assert afm_backends._normalize_cuda_arch_tags("sm_90") == ("sm90a", "sm90")
    assert afm_backends._normalize_cuda_arch_tags("sm_89") == ("sm89",)

    monkeypatch.setenv("AFM_CACHE_DIR", str(tmp_path / "empty_cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty_xdg"))
    monkeypatch.delenv("AFM_CORE_SO", raising=False)
    monkeypatch.delenv("AFM_TORCH_EXT_SO", raising=False)
    monkeypatch.delenv("NVCC", raising=False)
    monkeypatch.setattr(afm_backends, "_find_nvcc_lightweight", lambda: None)

    empty_inc = tmp_path / "no_python_h"
    empty_inc.mkdir()

    class _FakeCudaBackend:
        name = "cuda"
        backend_name = "cuda"

        def is_available(self) -> bool:
            return True

        def describe_hardware(self) -> dict[str, object]:
            return {
                "backend": "cuda",
                "available": True,
                "eligible": True,
                "device": "NVIDIA GeForce RTX 5090",
                "details": "sm_120, CUDA 13.2",
                "reason": "ok",
                "missing_extras": [],
                "capabilities": {},
                "supported_precisions": ["exact", "fast", "big"],
            }

    monkeypatch.setattr(afm_backends, "_CUDA_BACKEND_FACTORY", lambda: _FakeCudaBackend())
    monkeypatch.setattr(afm_backends, "_probe_jax_devices", lambda: [])
    monkeypatch.setattr(afm_backends, "_safe_find_spec", lambda name: name == "torch")
    import torch as _real_torch
    monkeypatch.setattr(_real_torch.version, "cuda", "12.8", raising=False)
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda _idx=0: (12, 0),
        get_device_name=lambda _idx=0: "NVIDIA GeForce RTX 5090",
    )
    fake_torch.version = types.SimpleNamespace(cuda="13.2")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr("sysconfig.get_path", lambda key, *a, **kw: str(empty_inc) if key == "include" else None)

    probe = afm_backends.probe_accelerators()
    cuda_row = next(r for r in probe["accelerators"] if r["kind"] == "cuda")
    assert cuda_row["eligible"] is True
    assert cuda_row["available"] is False
    assert cuda_row["reason"] == "missing_nvcc_or_prebuilt_wheel"
    assert "needs nvcc >= 12.8 or prebuilt wheel" in cuda_row["details"]
    assert "missing Python.h (python3-dev)" in cuda_row["details"]
    assert "nvcc" in cuda_row["missing_extras"]
    assert "Python.h" in cuda_row["missing_extras"]
    assert any("nvcc" in rec for rec in probe["recommendations"])
    assert any("Python.h" in rec for rec in probe["recommendations"])

    # Verify CLI prints warnings and Recommended lines cleanly.
    sp = tmp_path / "sp"
    sp.mkdir()
    capsys.readouterr()
    assert cli.main(["doctor", "--site-packages", str(sp)]) == 0
    doc_out = capsys.readouterr().out
    assert "needs nvcc >= 12.8 or prebuilt wheel" in doc_out
    assert "missing Python.h (python3-dev)" in doc_out
    assert "Recommended:" in doc_out

    # Now create cached core + torch_ext .so for sm120a -> warnings vanish!
    cache_core = tmp_path / "empty_cache" / "cuda_trunk"
    cache_ext = tmp_path / "empty_cache" / "torch_ext"
    cache_core.mkdir(parents=True)
    cache_ext.mkdir(parents=True)
    (cache_core / "libariax_formers_core_sm120a_0123456789abcdef.so").write_bytes(b"c")
    (cache_ext / "libariax_formers_torch_ext_sm120a_2_7_0_fedcba9876543210.so").write_bytes(b"e")
    probe_ok = afm_backends.probe_accelerators()
    cuda_ok = next(r for r in probe_ok["accelerators"] if r["kind"] == "cuda")
    assert "needs nvcc" not in cuda_ok["details"]
    assert "Python.h" not in cuda_ok["details"]
    assert not any("nvcc" in rec or "Python.h" in rec for rec in probe_ok["recommendations"])


def test_find_nvcc_lightweight_discovers_site_packages_nvidia(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    fake_nvcc = tmp_path / "site" / "nvidia" / "cu13" / "bin" / "nvcc"
    fake_nvcc.parent.mkdir(parents=True)
    fake_nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.delenv("NVCC", raising=False)
    monkeypatch.setattr("shutil.which", lambda _cmd: None)
    monkeypatch.setattr("os.path.isfile", lambda p: Path(p) == fake_nvcc)
    monkeypatch.setattr("glob.glob", lambda pat: [str(fake_nvcc)] if "cu*" in pat else [])
    monkeypatch.setattr("site.getsitepackages", lambda: [str(tmp_path / "site")])
    monkeypatch.setattr("site.getusersitepackages", lambda: "")
    monkeypatch.setattr("sysconfig.get_paths", lambda: {})
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    assert afm_backends._find_nvcc_lightweight() == str(fake_nvcc)


# ---------------------------------------------------------------------------
# 3. OpenDDE Layer-2 plugin & sitecustomize triggers
# ---------------------------------------------------------------------------


def test_opendde_and_esmfold2_triggers_and_zero_eager_imports():
    assert "opendde" in afm.list_plugins()
    assert "opendde" in afm_backends.CUDA_ONLY_PLUGINS
    st = afm_plugins.status_report()
    assert st["opendde"]["layer"] == 2
    assert st["opendde"]["default_auto"] is True

    static = afm_hook._STATIC_TRIGGER_NAMES
    for mod in (
        "opendde.model.modules.pairformer",
        "opendde.model.modules.transformer",
        "opendde.model.opendde",
    ):
        assert static[mod] == ("opendde",)
    assert static["transformers.models.esmfold2.modeling_esmfold2"] == ("esmfold2",)

    # opendde.py itself must have ZERO top-level torch/jax/numpy imports, and importing
    # ariax_formers.plugins.opendde must never pull in torch or jax.
    import ast
    od_tree = ast.parse(
        (REPO_ROOT / "python" / "ariax_formers" / "plugins" / "opendde.py").read_text(encoding="utf-8")
    )
    for node in od_tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] not in ("torch", "jax", "numpy")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".", 1)[0] not in ("torch", "jax", "numpy")

    code = (
        "import sys\n"
        "import ariax_formers.plugins.opendde\n"
        "for m in ('torch', 'jax'):\n"
        "    assert m not in sys.modules, f'eager import: {m}'\n"
        "print('OK')\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], env=_clean_env(), capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"


def test_opendde_plugin_lazy_convert_explicit_api_training_and_unpatch(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    monkeypatch.delenv("AFM_DISABLE", raising=False)

    convert_calls: list[tuple[object, dict[str, object]]] = []
    unconvert_calls: list[object] = []

    fake_convert_mod = types.ModuleType("ariax_formers.torch.convert")

    def _fake_convert(inst, **kw):
        convert_calls.append((inst, kw))
        if isinstance(inst, _PairformerStack):
            # Simulate convert() installing an instance-level forward override.
            inst.forward = lambda x: ("native", x)
            return types.SimpleNamespace(total_converted=1)
        if isinstance(inst, _OpenDDE):
            # Simulate wrapper module whose child was converted (no instance override on wrapper itself).
            return types.SimpleNamespace(total_converted=1)
        return types.SimpleNamespace(total_converted=0)

    def _fake_unconvert(inst):
        unconvert_calls.append(inst)
        if "forward" in inst.__dict__:
            del inst.__dict__["forward"]
        return 1

    fake_convert_mod.convert = _fake_convert
    fake_convert_mod.unconvert = _fake_unconvert
    monkeypatch.setitem(sys.modules, "ariax_formers.torch.convert", fake_convert_mod)

    od_root = types.ModuleType("opendde")
    od_model = types.ModuleType("opendde.model")
    od_mods = types.ModuleType("opendde.model.modules")
    od_pf_mod = types.ModuleType("opendde.model.modules.pairformer")
    od_tf_mod = types.ModuleType("opendde.model.modules.transformer")
    od_main_mod = types.ModuleType("opendde.model.opendde")

    class _PairformerStack:
        training = False

        def forward(self, x):
            return ("orig_pf", x)

    class _MSAModule:
        training = False

        def forward(self, x):
            return ("orig_msa", x)

    class _TemplateEmbedder:
        training = False

        def forward(self, x):
            return ("orig_tmpl", x)

    class _DiffusionTransformer:
        training = False

        def forward(self, x):
            return ("orig_dt", x)

    class _OpenDDE:
        training = False

        def forward(self, x):
            return ("orig_wrap", x)

    od_pf_mod.PairformerStack = _PairformerStack
    od_pf_mod.MSAModule = _MSAModule
    od_pf_mod.TemplateEmbedder = _TemplateEmbedder
    od_tf_mod.DiffusionTransformer = _DiffusionTransformer
    od_main_mod.OpenDDE = _OpenDDE

    orig_pf_fwd = _PairformerStack.forward
    orig_od_fwd = _OpenDDE.forward

    for name, mod in (
        ("opendde", od_root),
        ("opendde.model", od_model),
        ("opendde.model.modules", od_mods),
        ("opendde.model.modules.pairformer", od_pf_mod),
        ("opendde.model.modules.transformer", od_tf_mod),
        ("opendde.model.opendde", od_main_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    res = opendde_plugin.patch_opendde()
    assert res.active is True
    assert len(res.patched_symbols) == 5

    # Training mode skips conversion, then eval mode converts once via convert(verify=False).
    pf = _PairformerStack()
    pf.training = True
    assert pf.forward("a") == ("orig_pf", "a")
    assert convert_calls == []
    pf.training = False
    assert pf.forward("b") == ("native", "b")
    assert len(convert_calls) == 1 and convert_calls[0][1]["verify"] is False
    assert pf.forward("c") == ("native", "c")
    assert len(convert_calls) == 1

    # Wrapper module does NOT infinitely recurse when convert() converts only children.
    wrap = _OpenDDE()
    assert wrap.forward("w") == ("orig_wrap", "w")
    assert len(convert_calls) == 2
    assert wrap.forward("w2") == ("orig_wrap", "w2")
    assert len(convert_calls) == 2

    # __ariax_formers_explicit_api__ opt-out bypasses conversion.
    od_root.__ariax_formers_explicit_api__ = True
    pf2 = _PairformerStack()
    assert pf2.forward("skip") == ("orig_pf", "skip")
    assert len(convert_calls) == 2
    del od_root.__ariax_formers_explicit_api__

    # Unpatch restores class forwards and calls unconvert on converted instances.
    un_res = opendde_plugin.unpatch_opendde()
    assert un_res.active is False
    assert _PairformerStack.forward is orig_pf_fwd
    assert _OpenDDE.forward is orig_od_fwd
    assert pf in unconvert_calls
    assert wrap in unconvert_calls

    # TPU backend reports cuda_only_plugin_on_tpu.
    monkeypatch.setenv("AFM_BACKEND", "tpu")
    res_tpu = opendde_plugin.patch_opendde()
    assert res_tpu.active is False
    assert res_tpu.reason == "cuda_only_plugin_on_tpu"


# ---------------------------------------------------------------------------
# 4. Protein-Hunter top-level triggers, guards, bindings, and AFM-5
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# 5. torch/build.py multi-venv manifest disambiguation (zero warning)
# ---------------------------------------------------------------------------


def test_torch_ext_manifest_disambiguates_multivenv_without_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    out_dir = tmp_path / "torch_ext"
    out_dir.mkdir()
    arch = "sm120a"
    core_digest = "0123456789abcdef"
    short_ver = "2_7_0"
    abi_tag = "torch:2.7.0+cu128|cxx11:1|cuda:12.8|py:3.12"

    dig_a = "aaaaaaaaaaaaaaaa"
    dig_b = "bbbbbbbbbbbbbbbb"
    so_a = out_dir / torch_build.torch_ext_filename(arch, short_ver, dig_a)
    so_b = out_dir / torch_build.torch_ext_filename(arch, short_ver, dig_b)
    so_a.write_bytes(b"a")
    so_b.write_bytes(b"b")

    torch_build.write_torch_ext_manifest(
        so_a,
        arch_tag=arch,
        full_digest=dig_a,
        core_digest=core_digest,
        short_torch_ver=short_ver,
        torch_abi_tag=abi_tag,
        env_prefix="/opt/venv-a",
    )
    torch_build.write_torch_ext_manifest(
        so_b,
        arch_tag=arch,
        full_digest=dig_b,
        core_digest=core_digest,
        short_torch_ver=short_ver,
        torch_abi_tag=abi_tag,
        env_prefix="/opt/venv-b",
    )

    m_a = json.loads(torch_build.torch_ext_manifest_path(so_a).read_text(encoding="utf-8"))
    assert m_a["python_tag"] == "3.12"
    assert m_a["torch_ver"] == "2.7.0+cu128"
    assert m_a["cuda_ver"] == "12.8"
    assert m_a["env_prefix"] == "/opt/venv-a"

    caplog.clear()
    with caplog.at_level("WARNING", logger="ariax_formers.torch.build"):
        assert (
            torch_build._find_torch_ext_via_manifest(
                arch,
                core_digest=core_digest,
                short_ver=short_ver,
                torch_abi_tag=abi_tag,
                out_dir=out_dir,
                env_prefix="/opt/venv-a",
            )
            == so_a
        )
        assert (
            torch_build._find_torch_ext_via_manifest(
                arch,
                core_digest=core_digest,
                short_ver=short_ver,
                torch_abi_tag=abi_tag,
                out_dir=out_dir,
                env_prefix="/opt/venv-b",
            )
            == so_b
        )
        assert (
            torch_build._find_torch_ext_via_manifest(
                arch,
                core_digest=core_digest,
                short_ver=short_ver,
                torch_abi_tag=abi_tag,
                out_dir=out_dir,
                env_prefix="/opt/venv-c",
            )
            is None
        )
    assert "Multiple cached torch ext manifests" not in caplog.text

    # Genuine collision inside the SAME env_prefix still warns clearly.
    dig_a2 = "cccccccccccccccc"
    so_a2 = out_dir / torch_build.torch_ext_filename(arch, short_ver, dig_a2)
    so_a2.write_bytes(b"a2")
    torch_build.write_torch_ext_manifest(
        so_a2,
        arch_tag=arch,
        full_digest=dig_a2,
        core_digest=core_digest,
        short_torch_ver=short_ver,
        torch_abi_tag=abi_tag,
        env_prefix="/opt/venv-a",
    )
    caplog.clear()
    with caplog.at_level("WARNING", logger="ariax_formers.torch.build"):
        assert (
            torch_build._find_torch_ext_via_manifest(
                arch,
                core_digest=core_digest,
                short_ver=short_ver,
                torch_abi_tag=abi_tag,
                out_dir=out_dir,
                env_prefix="/opt/venv-a",
            )
            is None
        )
    assert "Multiple cached torch ext manifests" in caplog.text


# ---------------------------------------------------------------------------
# 6. AFM_VERBOSE=1 atexit dispatch summary observability
# ---------------------------------------------------------------------------


def test_verbose_atexit_dispatch_summary():
    # Unset AFM_VERBOSE: no atexit registration, no output, no contract import.
    code_quiet = (
        "import sys; "
        "from ariax_formers._hook import sitecustomize as sc; "
        "sc.install_lazy_hooks(default_auto=True); "
        "assert sc._VERBOSE_ATEXIT_REGISTERED is False; "
        "assert 'ariax_formers.core.contract' not in sys.modules; "
    )
    p_quiet = subprocess.run(
        [sys.executable, "-B", "-c", code_quiet],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Dispatch summary:" not in p_quiet.stderr

    # AFM_VERBOSE=1 with contract NOT loaded: no output, zero eager contract import.
    code_no_contract = (
        "import sys; "
        "from ariax_formers._hook import sitecustomize as sc; "
        "sc.install_lazy_hooks(default_auto=True); "
        "assert sc._VERBOSE_ATEXIT_REGISTERED is True; "
        "assert 'ariax_formers.core.contract' not in sys.modules; "
    )
    p_nc = subprocess.run(
        [sys.executable, "-B", "-c", code_no_contract],
        env=_clean_env({"AFM_VERBOSE": "1"}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Dispatch summary:" not in p_nc.stderr

    # AFM_VERBOSE=1 with contract loaded but 0/0 counts: silent.
    code_zero = (
        "from ariax_formers._hook import sitecustomize as sc; "
        "sc.install_lazy_hooks(default_auto=True); "
        "from ariax_formers.core import contract; "
        "contract.reset_dispatch_stats(); "
    )
    p_zero = subprocess.run(
        [sys.executable, "-B", "-c", code_zero],
        env=_clean_env({"AFM_VERBOSE": "1"}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Dispatch summary:" not in p_zero.stderr

    # AFM_VERBOSE=1 with recorded dispatch & decline: concise one-line summary on stderr.
    code_active = (
        "from ariax_formers._hook import sitecustomize as sc; "
        "sc.install_lazy_hooks(default_auto=True); "
        "from ariax_formers.core import contract; "
        "contract.record_dispatch('opendde', 'pairformer', 'cuda'); "
        "contract.record_dispatch('opendde', 'pairformer', 'cuda'); "
        "contract.record_decline('opendde', 'msa', 'unsupported_shape'); "
    )
    p_act = subprocess.run(
        [sys.executable, "-B", "-c", code_active],
        env=_clean_env({"AFM_VERBOSE": "1"}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[ariax-formers] Dispatch summary: 2 dispatched, 1 declined [opendde=2/1]" in p_act.stderr

    # AFM_VERBOSE=1 + AFM_DISABLE=1: silent.
    p_dis = subprocess.run(
        [sys.executable, "-B", "-c", code_active],
        env=_clean_env({"AFM_VERBOSE": "1", "AFM_DISABLE": "1"}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Dispatch summary:" not in p_dis.stderr
