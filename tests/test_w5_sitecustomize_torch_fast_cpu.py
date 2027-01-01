# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU unit tests for fast pure-PyTorch auto-patch activation in sitecustomize.py."""
from __future__ import annotations

import os
from pathlib import Path
import platform
import subprocess
import sys
import types

import pytest

from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import backends as afm_backends

REPO_ROOT = Path(__file__).resolve().parents[1]

_TPU_CLEAR_VARS = (
    "PJRT_DEVICE",
    "JAX_PLATFORMS",
    "JAX_PLATFORM_NAME",
    "TPU_NAME",
    "TPU_ACCELERATOR_TYPE",
    "TPU_LIBRARY_PATH",
    "XRT_TPU_CONFIG",
    "TPU_VISIBLE_CHIPS",
)


def _make_recording_plugin(calls: list[str], name: str) -> types.SimpleNamespace:
    def _patch(*, strict: bool = False) -> types.SimpleNamespace:
        calls.append(f"{name}:strict={strict}")
        return types.SimpleNamespace(active=True)

    return types.SimpleNamespace(active=False, patch=_patch)


def _clear_hook_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "AFM_DISABLE",
        "AFM_AUTO_PATCH_STRICT",
        "AFM_MPS",
        "AFM_MPS_EXPERIMENTAL",
        "AFM_PRECISION",
        *_TPU_CLEAR_VARS,
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AFM_BACKEND", "auto")


@pytest.mark.parametrize("plugin_name", ["esmc", "esmfold2"])
def test_auto_direct_plugin_eligibility_skips_af2_probe(
    monkeypatch: pytest.MonkeyPatch, plugin_name: str
) -> None:
    from ariax_formers.plugins import check_plugin_backend_eligibility

    _clear_hook_env(monkeypatch)
    monkeypatch.setattr(os.path, "exists", lambda _p: False)

    def _unexpected_probe(**_kw):
        pytest.fail("PyTorch plugin eligibility probed AF2 without a TPU hint")

    monkeypatch.setattr(afm_backends, "select_af2_backend", _unexpected_probe)
    assert check_plugin_backend_eligibility(plugin_name) is None


@pytest.mark.parametrize(
    ("trigger", "plugin_name"),
    [
        ("transformers.models.esmc.modeling_esmc", "esmc"),
        ("transformers.models.esmfold2.modeling_esmfold2_common", "esmfold2"),
    ],
)
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    ("plat", "machine"),
    [
        ("linux", "x86_64"),
        ("darwin", "arm64"),
    ],
)
def test_auto_pure_torch_trigger_skips_af2_jax_backend_probe(
    monkeypatch: pytest.MonkeyPatch,
    trigger: str,
    plugin_name: str,
    strict: bool,
    plat: str,
    machine: str,
) -> None:
    _clear_hook_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", plat)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(os.path, "exists", lambda _p: False)

    def _boom_select(**_kw):
        raise AssertionError("must not probe AF2/JAX backend on pure-PyTorch trigger")

    def _boom_metal_prejax(**_kw):
        raise AssertionError("must not run Metal pre-JAX setup on pure-PyTorch trigger")

    monkeypatch.setattr(afm_backends, "select_af2_backend", _boom_select)
    monkeypatch.setattr(afm_hook, "_maybe_configure_metal_before_jax", _boom_metal_prejax)

    calls: list[str] = []
    plugin = _make_recording_plugin(calls, plugin_name)
    finder = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [(plugin_name, plugin)]},
        strict=strict,
    )
    finder._on_loaded(trigger)

    assert calls == [f"{plugin_name}:strict={strict}"]
    assert plugin_name in finder._applied


@pytest.mark.parametrize(
    ("trigger", "plugin_name"),
    [
        ("transformers.models.esmc.modeling_esmc", "esmc"),
        ("transformers.models.esmfold2.modeling_esmfold2_common", "esmfold2"),
    ],
)
def test_auto_pure_torch_trigger_never_imports_jax_or_af2_common_in_subprocess(
    trigger: str,
    plugin_name: str,
) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    env["AFM_BACKEND"] = "auto"
    for var in ("AFM_DISABLE", "AFM_PRECISION", "AFM_AUTO_PATCH_STRICT", *_TPU_CLEAR_VARS):
        env.pop(var, None)

    code = (
        "import sys, types\n"
        "from ariax_formers._hook import sitecustomize as afm_hook\n"
        "from ariax_formers.core import backends as afm_backends\n"
        "def _boom(**_kw):\n"
        "    raise AssertionError('must not probe AF2/JAX backend on pure-PyTorch trigger')\n"
        "afm_backends.select_af2_backend = _boom\n"
        "calls = []\n"
        "plugin = types.SimpleNamespace(\n"
        "    active=False,\n"
        "    patch=lambda strict=False: (calls.append((strict,)) or types.SimpleNamespace(active=True)),\n"
        ")\n"
        f"finder = afm_hook._AriaxAutoPatchFinder(triggers={{{trigger!r}: [({plugin_name!r}, plugin)]}}, strict=False)\n"
        f"finder._on_loaded({trigger!r})\n"
        "assert calls == [(False,)], calls\n"
        "for forbidden in ('jax', 'ariax_formers.plugins._af2_common', 'ariax_formers.metal.backend', 'ariax_formers.tpu.backend'):\n"
        "    assert forbidden not in sys.modules, f'unexpected import: {forbidden}'\n"
        "print('FAST_PURE_TORCH_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stdout.strip() == "FAST_PURE_TORCH_OK"


def test_auto_all_cuda_only_plugins_skip_probe_and_cuda_like_pjrt_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_hook_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(os.path, "exists", lambda _p: False)
    monkeypatch.setenv("PJRT_DEVICE", "CUDA")
    monkeypatch.setenv("TPU_NAME", "   ")

    def _boom_select(**_kw):
        raise AssertionError("must not probe AF2/JAX backend on pure-PyTorch trigger")

    monkeypatch.setattr(afm_backends, "select_af2_backend", _boom_select)

    for plugin_name in sorted(afm_backends.CUDA_ONLY_PLUGINS):
        calls: list[str] = []
        trig = f"synthetic.{plugin_name}.mod"
        finder = afm_hook._AriaxAutoPatchFinder(
            triggers={trig: [(plugin_name, _make_recording_plugin(calls, plugin_name))]},
            strict=False,
        )
        finder._on_loaded(trig)
        assert calls == [f"{plugin_name}:strict=False"]


@pytest.mark.parametrize(
    ("trigger", "plugin_name"),
    [
        ("colabdesign.af.model", "colabdesign"),
        ("alphafold.model.model", "alphafold2"),
        ("alphafold3.model.network.modules", "alphafold3"),
        ("mixed.af2.torch", "alphafold2"),
    ],
)
def test_auto_jax_and_mixed_triggers_still_call_select_af2_backend(
    monkeypatch: pytest.MonkeyPatch,
    trigger: str,
    plugin_name: str,
) -> None:
    _clear_hook_env(monkeypatch)
    monkeypatch.setattr(os.path, "exists", lambda _p: False)
    monkeypatch.setattr(afm_hook, "_maybe_configure_metal_before_jax", lambda **_kw: None)

    select_calls: list[str] = []

    def _fake_select(*, requested: str = "auto", cuda_fallback=None):
        del cuda_fallback
        select_calls.append(requested)
        return None

    monkeypatch.setattr(afm_backends, "select_af2_backend", _fake_select)

    calls: list[str] = []
    candidates = [(plugin_name, _make_recording_plugin(calls, plugin_name))]
    expected_calls = [f"{plugin_name}:strict=False"]
    if trigger == "mixed.af2.torch":
        candidates.append(("esmc", _make_recording_plugin(calls, "esmc")))
        expected_calls.append("esmc:strict=False")

    finder = afm_hook._AriaxAutoPatchFinder(triggers={trigger: candidates}, strict=False)
    finder._on_loaded(trigger)

    assert select_calls == ["auto"]
    assert calls == expected_calls


@pytest.mark.parametrize(
    ("env_key", "env_val"),
    [
        ("TPU_NAME", "afm-tpu-v5e"),
        ("PJRT_DEVICE", "TPU"),
        ("TPU_ACCELERATOR_TYPE", "v5e-8"),
        ("XRT_TPU_CONFIG", "localservice;0;localhost:8470"),
    ],
)
def test_auto_pure_torch_preserves_tpu_detection_when_tpu_hint_present(
    monkeypatch: pytest.MonkeyPatch,
    env_key: str,
    env_val: str,
) -> None:
    _clear_hook_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os.path, "exists", lambda _p: False)
    monkeypatch.setenv(env_key, env_val)

    select_calls: list[str] = []
    fake_tpu = types.SimpleNamespace(
        name="tpu",
        backend_name="tpu",
        supported_precisions=("exact",),
        is_available=lambda: True,
    )

    def _fake_select(*, requested: str = "auto", cuda_fallback=None):
        del cuda_fallback
        select_calls.append(requested)
        return fake_tpu

    monkeypatch.setattr(afm_backends, "select_af2_backend", _fake_select)

    calls: list[str] = []
    trigger = "transformers.models.esmc.modeling_esmc"
    finder = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmc", _make_recording_plugin(calls, "esmc"))]},
        strict=False,
    )
    finder._on_loaded(trigger)

    assert select_calls == ["auto"]
    assert calls == []
    assert "esmc" not in finder._applied


def test_precision_validation_and_macos_mps_auto_without_af2_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_hook_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setattr(os.path, "exists", lambda _p: False)
    monkeypatch.setattr(
        afm_backends,
        "select_af2_backend",
        lambda **_kw: (_ for _ in ()).throw(
            AssertionError("must not probe AF2/JAX backend on pure-PyTorch MPS auto")
        ),
    )
    monkeypatch.setattr(
        afm_hook,
        "_maybe_configure_metal_before_jax",
        lambda **_kw: (_ for _ in ()).throw(
            AssertionError("must not configure Metal pre-JAX on pure-PyTorch MPS auto")
        ),
    )

    trigger = "transformers.models.esmfold2.modeling_esmfold2_common"

    # exact and fast both succeed on Apple Silicon MPS auto.
    for prec in ("exact", "fast", "bf16", "fp32"):
        monkeypatch.setenv("AFM_PRECISION", prec)
        calls: list[str] = []
        finder = afm_hook._AriaxAutoPatchFinder(
            triggers={trigger: [("esmfold2", _make_recording_plugin(calls, "esmfold2"))]},
            strict=True,
        )
        finder._on_loaded(trigger)
        assert calls == ["esmfold2:strict=True"]

    # big is rejected by MPS ("exact", "fast").
    monkeypatch.setenv("AFM_PRECISION", "big")
    calls_big: list[str] = []
    f_soft_big = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmfold2", _make_recording_plugin(calls_big, "esmfold2"))]},
        strict=False,
    )
    f_soft_big._on_loaded(trigger)
    assert calls_big == []

    f_strict_big = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmfold2", _make_recording_plugin(calls_big, "esmfold2"))]},
        strict=True,
    )
    with pytest.raises(ValueError, match="big"):
        f_strict_big._on_loaded(trigger)
    assert calls_big == []

    # Invalid precision name is rejected before backend resolution.
    monkeypatch.setenv("AFM_PRECISION", "not_a_precision")
    calls_inv: list[str] = []
    f_soft_inv = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmfold2", _make_recording_plugin(calls_inv, "esmfold2"))]},
        strict=False,
    )
    f_soft_inv._on_loaded(trigger)
    assert calls_inv == []

    f_strict_inv = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmfold2", _make_recording_plugin(calls_inv, "esmfold2"))]},
        strict=True,
    )
    with pytest.raises(ValueError, match="AFM_PRECISION"):
        f_strict_inv._on_loaded(trigger)
    assert calls_inv == []

    # Opting out of MPS via AFM_MPS=0 disables standalone MPS classification (big allowed on CPU).
    monkeypatch.setenv("AFM_MPS", "0")
    monkeypatch.setenv("AFM_PRECISION", "big")
    calls_cpu: list[str] = []
    f_cpu = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmfold2", _make_recording_plugin(calls_cpu, "esmfold2"))]},
        strict=True,
    )
    f_cpu._on_loaded(trigger)
    assert calls_cpu == ["esmfold2:strict=True"]


@pytest.mark.parametrize(
    ("req_backend", "fake_ret", "expect_select", "expect_patched"),
    [
        ("cuda", None, [], True),
        (
            "metal",
            types.SimpleNamespace(
                name="metal",
                backend_name="metal",
                supported_precisions=("exact",),
                is_available=lambda: True,
            ),
            ["metal"],
            True,
        ),
        (
            "tpu",
            types.SimpleNamespace(
                name="tpu",
                backend_name="tpu",
                supported_precisions=("exact",),
                is_available=lambda: True,
            ),
            ["tpu"],
            False,
        ),
        ("cpu", None, ["cpu"], False),
    ],
)
def test_explicit_backends_preserve_behavior_on_pure_torch_triggers(
    monkeypatch: pytest.MonkeyPatch,
    req_backend: str,
    fake_ret,
    expect_select: list[str],
    expect_patched: bool,
) -> None:
    _clear_hook_env(monkeypatch)
    monkeypatch.setenv("AFM_BACKEND", req_backend)
    monkeypatch.setenv("AFM_PRECISION", "fast" if req_backend in ("cuda", "metal") else "exact")
    monkeypatch.setattr(afm_hook, "_maybe_configure_metal_before_jax", lambda **_kw: None)

    select_calls: list[str] = []

    def _fake_select(*, requested: str = "auto", cuda_fallback=None):
        del cuda_fallback
        select_calls.append(requested)
        return fake_ret

    monkeypatch.setattr(afm_backends, "select_af2_backend", _fake_select)

    calls: list[str] = []
    trigger = "transformers.models.esmc.modeling_esmc"
    finder = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmc", _make_recording_plugin(calls, "esmc"))]},
        strict=False,
    )
    finder._on_loaded(trigger)

    assert select_calls == expect_select
    assert calls == (["esmc:strict=False"] if expect_patched else [])


def test_linux_dev_accel0_triggers_tpu_backend_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hook_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os.path, "exists", lambda p: p == "/dev/accel0")
    assert afm_hook._has_tpu_runtime_hint() is True
    monkeypatch.setattr(sys, "platform", "darwin")
    assert afm_hook._has_tpu_runtime_hint() is False


@pytest.mark.parametrize(
    ("env_updates", "expected"),
    [
        ({"JAX_PLATFORMS": "tpu"}, True),
        ({"JAX_PLATFORMS": "cuda, TPU"}, True),
        ({"JAX_PLATFORM_NAME": "TPU"}, True),
        ({"JAX_PLATFORMS": "cpu", "JAX_PLATFORM_NAME": "tpu"}, False),
    ],
)
def test_jax_platform_selectors_route_tpu_hint(
    monkeypatch: pytest.MonkeyPatch,
    env_updates: dict[str, str],
    expected: bool,
) -> None:
    import glob

    _clear_hook_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os.path, "exists", lambda _p: False)
    monkeypatch.setattr(glob, "glob", lambda _p: [])
    for k, v in env_updates.items():
        monkeypatch.setenv(k, v)

    assert afm_hook._has_tpu_runtime_hint() is expected

    select_calls: list[str] = []
    fake_tpu = types.SimpleNamespace(
        name="tpu",
        backend_name="tpu",
        supported_precisions=("exact",),
        is_available=lambda: True,
    )

    def _fake_select(*, requested: str = "auto", cuda_fallback=None):
        del cuda_fallback
        select_calls.append(requested)
        return fake_tpu

    monkeypatch.setattr(afm_backends, "select_af2_backend", _fake_select)
    calls: list[str] = []
    trigger = "transformers.models.esmc.modeling_esmc"
    finder = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmc", _make_recording_plugin(calls, "esmc"))]},
        strict=False,
    )
    finder._on_loaded(trigger)

    if expected:
        assert select_calls == ["auto"]
        assert calls == []
    else:
        assert select_calls == []
        assert calls == ["esmc:strict=False"]


def test_linux_vfio_tpu_sysfs_hint_routes_to_select_af2_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins
    import glob
    import io

    _clear_hook_env(monkeypatch)
    monkeypatch.setattr(os.path, "exists", lambda _p: False)
    monkeypatch.setattr(
        glob,
        "glob",
        lambda pat: ["/sys/class/vfio-dev/vfio0"] if pat == "/sys/class/vfio-dev/vfio*" else [],
    )
    real_open = builtins.open
    fake_sysfs = {
        "/sys/class/vfio-dev/vfio0/device/vendor": "0x1ae0\n",
        "/sys/class/vfio-dev/vfio0/device/class": "0x120000\n",
    }

    def _fake_open(path, *args, **kwargs):
        if isinstance(path, str) and path in fake_sysfs:
            return io.StringIO(fake_sysfs[path])
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _fake_open)

    monkeypatch.setattr(sys, "platform", "linux")
    assert afm_hook._has_tpu_runtime_hint() is True

    select_calls: list[str] = []
    fake_tpu = types.SimpleNamespace(
        name="tpu",
        backend_name="tpu",
        supported_precisions=("exact",),
        is_available=lambda: True,
    )
    monkeypatch.setattr(
        afm_backends,
        "select_af2_backend",
        lambda *, requested="auto", cuda_fallback=None: (select_calls.append(requested) or fake_tpu),
    )
    calls: list[str] = []
    trigger = "transformers.models.esmc.modeling_esmc"
    finder = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmc", _make_recording_plugin(calls, "esmc"))]},
        strict=False,
    )
    finder._on_loaded(trigger)
    assert select_calls == ["auto"]
    assert calls == []

    # Non-TPU Google PCI class (e.g. gVNIC 0x020000) and non-Linux hosts must not match.
    fake_sysfs["/sys/class/vfio-dev/vfio0/device/class"] = "0x020000\n"
    assert afm_hook._has_tpu_runtime_hint() is False
    fake_sysfs["/sys/class/vfio-dev/vfio0/device/class"] = "0x120000\n"
    monkeypatch.setattr(sys, "platform", "darwin")
    assert afm_hook._has_tpu_runtime_hint() is False
