# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU unit tests for lazy-hook MPS fast precision and CLI Metal cache coverage."""
from __future__ import annotations

import builtins
import json
from pathlib import Path
import platform
import sys
import types

import pytest

from ariax_formers import cli
from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import backends as afm_backends


class _MetalExactOnlyBackend:
    name = "metal"
    backend_name = "metal"
    supported_precisions = ("exact",)
    supports_coarse_trunk = False
    supports_fine_ops = True

    def is_available(self) -> bool:
        return True


def _make_recording_plugin(calls: list[str], name: str) -> types.SimpleNamespace:
    def _patch(*, strict: bool = False) -> types.SimpleNamespace:
        calls.append(f"{name}:strict={strict}")
        return types.SimpleNamespace(active=True)

    return types.SimpleNamespace(active=False, patch=_patch)


def _setup_metal_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    backend: str,
    precision: str,
    mps_experimental: bool = False,
) -> list[str]:
    select_calls: list[str] = []

    def _fake_select(*, requested: str = "auto", cuda_fallback=None):
        del cuda_fallback
        select_calls.append(requested)
        return _MetalExactOnlyBackend()

    monkeypatch.setattr(afm_backends, "select_af2_backend", _fake_select)
    monkeypatch.setattr(afm_hook, "_maybe_configure_metal_before_jax", lambda **_kw: None)
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_AUTO_PATCH_STRICT", raising=False)
    monkeypatch.delenv("AFM_MPS", raising=False)
    monkeypatch.setenv("AFM_BACKEND", backend)
    monkeypatch.setenv("AFM_PRECISION", precision)
    if mps_experimental:
        monkeypatch.setenv("AFM_MPS_EXPERIMENTAL", "1")
    else:
        monkeypatch.delenv("AFM_MPS_EXPERIMENTAL", raising=False)
    return select_calls


@pytest.mark.parametrize(
    ("backend", "mps_experimental"),
    [
        ("metal", False),
        ("auto", False),
        ("auto", True),
    ],
)
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    ("plugin_name", "trigger"),
    [
        ("esmc", "esm.models.esmc.layers"),
        ("boltz2", "boltz.model.layers.pairformer"),
    ],
)
def test_lazy_hook_allows_mps_fast_precision_with_exact_only_metal_backend(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    mps_experimental: bool,
    strict: bool,
    plugin_name: str,
    trigger: str,
) -> None:
    select_calls = _setup_metal_env(
        monkeypatch,
        backend=backend,
        precision="fast",
        mps_experimental=mps_experimental,
    )
    monkeypatch.setattr(afm_hook, "_has_tpu_runtime_hint", lambda: False)
    calls: list[str] = []
    plugin = _make_recording_plugin(calls, plugin_name)
    finder = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [(plugin_name, plugin)]},
        strict=strict,
    )
    finder._on_loaded(trigger)
    assert calls == [f"{plugin_name}:strict={strict}"]
    assert plugin_name in finder._applied
    assert select_calls == (["metal"] if backend == "metal" else [])


@pytest.mark.parametrize(
    ("backend", "mps_experimental"),
    [
        ("metal", False),
        ("auto", True),
    ],
)
@pytest.mark.parametrize(
    ("plugin_name", "trigger"),
    [
        ("alphafold2", "alphafold.model.model"),
        ("alphafold3", "alphafold3.model.network.modules"),
    ],
)
def test_lazy_hook_rejects_jax_metal_fast_precision(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    mps_experimental: bool,
    plugin_name: str,
    trigger: str,
) -> None:
    _setup_metal_env(
        monkeypatch,
        backend=backend,
        precision="fast",
        mps_experimental=mps_experimental,
    )
    calls: list[str] = []
    plugin = _make_recording_plugin(calls, plugin_name)

    f_soft = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [(plugin_name, plugin)]},
        strict=False,
    )
    f_soft._on_loaded(trigger)
    assert calls == []
    assert plugin_name not in f_soft._applied

    f_strict = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [(plugin_name, plugin)]},
        strict=True,
    )
    with pytest.raises(ValueError, match="fast"):
        f_strict._on_loaded(trigger)
    assert calls == []


@pytest.mark.parametrize(
    ("backend", "mps_experimental"),
    [
        ("metal", False),
        ("auto", True),
    ],
)
def test_lazy_hook_mixed_jax_and_mps_candidates(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    mps_experimental: bool,
) -> None:
    _setup_metal_env(
        monkeypatch,
        backend=backend,
        precision="fast",
        mps_experimental=mps_experimental,
    )
    if backend == "metal":
        # Standalone MPS can be present without a selectable metaljax runtime.
        monkeypatch.setattr(afm_backends, "select_af2_backend", lambda **_kw: None)
    calls: list[str] = []
    jax_plugin = _make_recording_plugin(calls, "alphafold2")
    mps_plugin = _make_recording_plugin(calls, "esmc")
    trigger = "mixed.trigger"

    f_soft = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("alphafold2", jax_plugin), ("esmc", mps_plugin)]},
        strict=False,
    )
    f_soft._on_loaded(trigger)
    assert calls == ["esmc:strict=False"]
    assert "alphafold2" not in f_soft._applied
    assert "esmc" in f_soft._applied

    strict_calls: list[str] = []
    jax_strict = _make_recording_plugin(strict_calls, "alphafold2")
    mps_strict = _make_recording_plugin(strict_calls, "esmc")
    # Even with MPS first, a strict precision error must leave both unpatched.
    f_strict = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmc", mps_strict), ("alphafold2", jax_strict)]},
        strict=True,
    )
    with pytest.raises(ValueError, match="fast"):
        f_strict._on_loaded(trigger)
    assert strict_calls == []


def test_lazy_hook_rejects_big_on_mps_and_invalid_precision_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # MPS allows ("exact", "fast") on Metal, NOT "big".
    _setup_metal_env(monkeypatch, backend="metal", precision="big")
    calls: list[str] = []
    mps_plugin = _make_recording_plugin(calls, "esmc")
    trigger = "esm.models.esmc.layers"

    f_soft_big = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmc", mps_plugin)]},
        strict=False,
    )
    f_soft_big._on_loaded(trigger)
    assert calls == []

    f_strict_big = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmc", mps_plugin)]},
        strict=True,
    )
    with pytest.raises(ValueError, match="big"):
        f_strict_big._on_loaded(trigger)
    assert calls == []

    # Invalid precision name fails/raises cleanly for both MPS and JAX Metal plugins, and CPU.
    for backend, plugin_name, trig, sel_fn in (
        ("metal", "esmc", "esm.models.esmc.layers", lambda **_kw: _MetalExactOnlyBackend()),
        ("metal", "alphafold2", "alphafold.model.model", lambda **_kw: _MetalExactOnlyBackend()),
        ("auto", "esmc", "esm.models.esmc.layers", lambda **_kw: None),
    ):
        monkeypatch.setattr(afm_backends, "select_af2_backend", sel_fn)
        monkeypatch.setenv("AFM_BACKEND", backend)
        monkeypatch.setenv("AFM_PRECISION", "not_a_mode")
        inv_calls: list[str] = []
        inv_plugin = _make_recording_plugin(inv_calls, plugin_name)

        f_soft = afm_hook._AriaxAutoPatchFinder(
            triggers={trig: [(plugin_name, inv_plugin)]},
            strict=False,
        )
        f_soft._on_loaded(trig)
        assert inv_calls == []

        f_strict = afm_hook._AriaxAutoPatchFinder(
            triggers={trig: [(plugin_name, inv_plugin)]},
            strict=True,
        )
        with pytest.raises(ValueError, match="AFM_PRECISION"):
            f_strict._on_loaded(trig)
        assert inv_calls == []


def test_lazy_hook_standalone_mps_auto_rejects_big(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(afm_backends, "select_af2_backend", lambda **_kw: None)
    monkeypatch.setattr(afm_hook, "_maybe_configure_metal_before_jax", lambda **_kw: None)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_AUTO_PATCH_STRICT", raising=False)
    monkeypatch.delenv("AFM_MPS", raising=False)
    monkeypatch.delenv("AFM_MPS_EXPERIMENTAL", raising=False)
    monkeypatch.setenv("AFM_BACKEND", "auto")
    monkeypatch.setenv("AFM_PRECISION", "big")

    calls: list[str] = []
    mps_plugin = _make_recording_plugin(calls, "esmc")
    trigger = "esm.models.esmc.layers"

    # Default-ON standalone MPS on Apple Silicon rejects "big" without needing AFM_MPS_EXPERIMENTAL=1.
    f_soft = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmc", mps_plugin)]},
        strict=False,
    )
    f_soft._on_loaded(trigger)
    assert calls == []

    f_strict = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmc", mps_plugin)]},
        strict=True,
    )
    with pytest.raises(ValueError, match="big"):
        f_strict._on_loaded(trigger)
    assert calls == []

    monkeypatch.setenv("AFM_PRECISION", "fast")
    f_fast = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("esmc", mps_plugin)]},
        strict=True,
    )
    f_fast._on_loaded(trigger)
    assert calls == ["esmc:strict=True"]

    # Explicit opt-out via AFM_MPS=0 disables standalone MPS classification cleanly.
    monkeypatch.setenv("AFM_MPS", "0")
    assert afm_hook._is_standalone_mps_auto(afm_backends, "auto", "cpu", "esmc") is False
    monkeypatch.delenv("AFM_MPS", raising=False)
    monkeypatch.setenv("AFM_MPS_EXPERIMENTAL", "0")
    assert afm_hook._is_standalone_mps_auto(afm_backends, "auto", "cpu", "esmc") is False


@pytest.mark.parametrize("alias", ["bf16", "bfloat16", "fp32"])
@pytest.mark.parametrize("backend", ["metal", "tpu"])
def test_lazy_hook_preserves_backend_precision_aliases(
    monkeypatch: pytest.MonkeyPatch,
    alias: str,
    backend: str,
) -> None:
    exact_backend = types.SimpleNamespace(
        name=backend,
        backend_name=backend,
        supported_precisions=("exact",),
        is_available=lambda: True,
    )
    monkeypatch.setattr(afm_backends, "select_af2_backend", lambda **_kw: exact_backend)
    monkeypatch.setattr(afm_hook, "_maybe_configure_metal_before_jax", lambda **_kw: None)
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_AUTO_PATCH_STRICT", raising=False)
    monkeypatch.setenv("AFM_BACKEND", backend)
    monkeypatch.setenv("AFM_PRECISION", alias)

    calls: list[str] = []
    plugin = _make_recording_plugin(calls, "alphafold2")
    trigger = "alphafold.model.model"
    finder = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("alphafold2", plugin)]},
        strict=True,
    )
    finder._on_loaded(trigger)
    assert calls == ["alphafold2:strict=True"]


def test_lazy_hook_metal_import_error_falls_back_to_exact_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(afm_backends, "select_af2_backend", lambda **_kw: None)
    monkeypatch.setattr(afm_hook, "_maybe_configure_metal_before_jax", lambda **_kw: None)
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_AUTO_PATCH_STRICT", raising=False)
    monkeypatch.setenv("AFM_BACKEND", "metal")
    monkeypatch.setenv("AFM_PRECISION", "fast")

    real_import = builtins.__import__

    def _block_metal(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "ariax_formers.metal" or name.startswith("ariax_formers.metal."):
            raise ModuleNotFoundError("simulated missing metal module")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _block_metal)
    monkeypatch.delitem(sys.modules, "ariax_formers.metal", raising=False)

    target_obj, resolved = afm_hook._resolve_backend_target(afm_backends, "metal")
    assert resolved == "metal"
    assert target_obj.supported_precisions == ("exact",)

    calls: list[str] = []
    jax_plugin = _make_recording_plugin(calls, "alphafold2")
    mps_plugin = _make_recording_plugin(calls, "esmc")
    trigger = "mixed.trigger"

    f_soft = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("alphafold2", jax_plugin), ("esmc", mps_plugin)]},
        strict=False,
    )
    f_soft._on_loaded(trigger)
    assert calls == ["esmc:strict=False"]

    strict_calls: list[str] = []
    f_strict = afm_hook._AriaxAutoPatchFinder(
        triggers={trigger: [("alphafold2", _make_recording_plugin(strict_calls, "alphafold2"))]},
        strict=True,
    )
    with pytest.raises(ValueError, match="fast"):
        f_strict._on_loaded(trigger)
    assert strict_calls == []


def test_cli_cache_covers_jax_metal_ffi_metal_archives_and_nested_metal_mps(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "afm_cache"
    xdg_cache = tmp_path / "xdg_cache"
    slab_dir = tmp_path / "slabs"
    monkeypatch.setenv("AFM_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))
    monkeypatch.delenv("AFM_METAL_JAX_FFI_CACHE_DIR", raising=False)
    monkeypatch.delenv("AFM_METAL_ARCHIVE_DIR", raising=False)

    owned_files: list[Path] = []
    foreign_files: list[Path] = []

    def _add(rel: str, payload: bytes, *, owned: bool) -> Path:
        p = cache_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(payload)
        (owned_files if owned else foreign_files).append(p)
        return p

    # Pre-existing unrelated empty dirs must never be pruned.
    empty_top = cache_root / "metal_mps" / "user_empty_dir"
    empty_nested = cache_root / "metal_mps" / "m1_deadbeef" / "empty_sub"
    empty_top.mkdir(parents=True)
    empty_nested.mkdir(parents=True)

    # jax_metal_ffi artifacts + lock file + foreign/misplaced files.
    _add("jax_metal_ffi/0123456789abcdef/libariax_formers_core_metal.dylib", b"core" * 4, owned=True)
    _add("jax_metal_ffi/0123456789abcdef/libariax_formers_jax_metal_ffi.dylib", b"ffi1" * 5, owned=True)
    _add("jax_metal_ffi/.0123456789abcdef.lock", b"active-lock", owned=False)
    _add("jax_metal_ffi/.build-0123456789abcdef-tmp/libariax_formers_jax_metal_ffi.dylib", b"st", owned=True)
    _add("jax_metal_ffi/backup/libariax_formers_core_metal.dylib", b"keep-backup", owned=False)
    _add("jax_metal_ffi/keep_me.txt", b"preserve-ffi", owned=False)
    _add("jax_metal_ffi/unrelated.dylib", b"preserve-dylib", owned=False)
    _add("jax_metal_ffi/.other.lock", b"preserve-lock", owned=False)
    _add("jax_metal_ffi/other.o", b"preserve-object", owned=False)

    # metal_archives artifacts + foreign/nested files.
    digest64 = "a" * 64
    _add(f"metal_archives/{digest64}.metalarchive", b"arch" * 8, owned=True)
    _add(f"metal_archives/{digest64}.metalarchive.tmp.4321.0", b"tmp", owned=True)
    _add(f"metal_archives/backup/{digest64}.metalarchive", b"keep-nested", owned=False)
    _add("metal_archives/keep_me.txt", b"preserve-archive", owned=False)
    _add("metal_archives/user.metalarchive", b"preserve-archive", owned=False)

    # nested metal_mps artifacts (including modular kernels/ shaders) + lock + foreign files.
    _add("metal_mps/m1_deadbeef/libariax_formers_core_metal.dylib", b"mcore", owned=True)
    _add("metal_mps/m1_deadbeef/libariax_formers_torch_mps.so", b"mpso", owned=True)
    _add("metal_mps/m1_deadbeef/ariax_formers.metallib", b"mlib", owned=True)
    _add("metal_mps/m1_deadbeef/afm_metal_kernels.metal", b"msl", owned=True)
    _add("metal_mps/m1_deadbeef/afm_metal_kernels.air", b"air", owned=True)
    _add("metal_mps/m1_deadbeef/build_manifest.json", b"{}", owned=True)
    _add("metal_mps/m1_deadbeef/build_manifest.json.tmp", b"{", owned=True)
    _add("metal_mps/m1_deadbeef/.build.lock", b"", owned=False)
    _add("metal_mps/m1_deadbeef/kernels/afm_w8a16_m4.metal", b"w8m4", owned=True)
    _add("metal_mps/m1_deadbeef/kernels/nested/custom.metal", b"cust", owned=True)
    _add("metal_mps/m1_deadbeef/demo/kernels/handwritten.metal", b"keep-demo", owned=False)
    _add("metal_mps/projects/demo/kernels/handwritten.metal", b"keep-proj", owned=False)
    _add("metal_mps/m1_deadbeef/keep_me.txt", b"preserve-mps", owned=False)
    _add("metal_mps/m1_deadbeef/extra.metal", b"preserve-metal", owned=False)
    _add("metal_mps/m1_deadbeef/other.metallib", b"preserve-metallib", owned=False)
    _add("metal_mps/m1_cafebabe/kernels/only_owned.metal", b"only", owned=True)

    # obj artifacts: .o removed, .o.lock preserved.
    _add("obj/sm90a/kernel.o", b"obj", owned=True)
    _add("obj/sm90a/kernel.o.lock", b"active-obj-lock", owned=False)

    expected_bytes = sum(p.stat().st_size for p in owned_files)

    assert cli.main(["cache", "status", "--slab-dir", str(slab_dir), "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    kc = st["kernel_cache"]
    assert kc["subdirs"]["jax_metal_ffi"]["files"] == 3
    assert kc["subdirs"]["metal_archives"]["files"] == 2
    assert kc["subdirs"]["metal_mps"]["files"] == 10
    assert kc["subdirs"]["obj"]["files"] == 1
    assert kc["total_files"] == len(owned_files)
    assert kc["total_bytes"] == expected_bytes

    assert cli.main(["cache", "clear", "--slab-dir", str(slab_dir), "--json"]) == 0
    cl = json.loads(capsys.readouterr().out)
    assert cl["kernel_cache"]["removed_files"] == len(owned_files)
    assert cl["kernel_cache"]["freed_bytes"] == expected_bytes

    for p in owned_files:
        assert not p.exists(), f"Owned cache file was not removed: {p}"
    for p in foreign_files:
        assert p.is_file(), f"Foreign or lock file was wrongly removed: {p}"

    # Emptied touched subdirectories are pruned; unrelated empty dirs and non-empty dirs remain.
    assert not (cache_root / "jax_metal_ffi" / "0123456789abcdef").exists()
    assert not (cache_root / "jax_metal_ffi" / ".build-0123456789abcdef-tmp").exists()
    assert not (cache_root / "metal_mps" / "m1_deadbeef" / "kernels").exists()
    assert not (cache_root / "metal_mps" / "m1_cafebabe").exists()
    assert (cache_root / "metal_mps" / "m1_deadbeef").is_dir()
    assert empty_top.is_dir()
    assert empty_nested.is_dir()


def test_cli_cache_metal_mps_kernels_ancestor_does_not_match_foreign_metal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "kernels" / "afm_cache"
    monkeypatch.setenv("AFM_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    monkeypatch.delenv("AFM_METAL_JAX_FFI_CACHE_DIR", raising=False)
    monkeypatch.delenv("AFM_METAL_ARCHIVE_DIR", raising=False)

    foreign_metal = cache_root / "metal_mps" / "m1_abc" / "foreign.metal"
    foreign_metal.parent.mkdir(parents=True)
    foreign_metal.write_bytes(b"keep")
    owned_shader = cache_root / "metal_mps" / "m1_abc" / "kernels" / "afm_w8a16_sg.metal"
    owned_shader.parent.mkdir(parents=True)
    owned_shader.write_bytes(b"drop")
    external = tmp_path / "external"
    external.mkdir()
    external_lib = external / "libariax_formers_core_metal.dylib"
    external_lib.write_bytes(b"keep")
    (cache_root / "jax_metal_ffi").symlink_to(external, target_is_directory=True)
    # Nested symlinked directory under kernels/ must never be followed or deleted.
    ext_kernels = tmp_path / "ext_kernels"
    ext_kernels.mkdir()
    ext_shader = ext_kernels / "external.metal"
    ext_shader.write_bytes(b"keep-ext")
    (owned_shader.parent / "link_sub").symlink_to(ext_kernels, target_is_directory=True)

    st = cli._kernel_cache_stats()
    assert st["total_files"] == 1
    assert cli._clear_kernel_cache()["removed_files"] == 1
    assert not owned_shader.exists()
    assert foreign_metal.is_file()
    assert external_lib.is_file()
    assert ext_shader.is_file()


def test_cli_cache_rejects_symlink_root_and_respects_writer_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    digest64 = "b" * 64
    real_root = tmp_path / "real_root"
    (real_root / "metal_mps" / "m1_beef").mkdir(parents=True)
    real_mps = real_root / "metal_mps" / "m1_beef" / "libariax_formers_core_metal.dylib"
    real_mps.write_bytes(b"keep-root-symlink")
    symlink_root = tmp_path / "symlink_root"
    symlink_root.symlink_to(real_root, target_is_directory=True)

    xdg_cache = tmp_path / "xdg_cache"
    monkeypatch.setenv("AFM_CACHE_DIR", str(symlink_root))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))
    monkeypatch.delenv("AFM_METAL_JAX_FFI_CACHE_DIR", raising=False)
    monkeypatch.delenv("AFM_METAL_ARCHIVE_DIR", raising=False)

    assert cli._kernel_cache_stats()["total_files"] == 0
    assert cli._clear_kernel_cache()["removed_files"] == 0
    assert real_mps.is_file()

    # Writer env overrides work even when AFM_CACHE_DIR points at a missing directory.
    override_ffi = tmp_path / "custom_ffi"
    override_arch = tmp_path / "custom_archives"
    ffi_lib = override_ffi / "0123456789abcdef" / "libariax_formers_jax_metal_ffi.dylib"
    ffi_lib.parent.mkdir(parents=True)
    ffi_lib.write_bytes(b"ffi-ov")
    arch_file = override_arch / f"{digest64}.metalarchive"
    arch_file.parent.mkdir(parents=True)
    arch_file.write_bytes(b"arch-ov")
    monkeypatch.setenv("AFM_CACHE_DIR", str(tmp_path / "nonexistent_root"))
    monkeypatch.setenv("AFM_METAL_JAX_FFI_CACHE_DIR", str(override_ffi))
    monkeypatch.setenv("AFM_METAL_ARCHIVE_DIR", str(override_arch))

    st_ov = cli._kernel_cache_stats()
    assert st_ov["subdirs"]["jax_metal_ffi"]["files"] == 1
    assert st_ov["subdirs"]["metal_archives"]["files"] == 1
    assert st_ov["total_files"] == 2
    assert cli._clear_kernel_cache()["removed_files"] == 2
    assert not ffi_lib.exists()
    assert not arch_file.exists()

    # Without AFM_METAL_ARCHIVE_DIR, AFM_CACHE_DIR isolates metal_archives from XDG_CACHE_HOME.
    monkeypatch.delenv("AFM_METAL_ARCHIVE_DIR", raising=False)
    monkeypatch.delenv("AFM_METAL_JAX_FFI_CACHE_DIR", raising=False)
    afm_cache = tmp_path / "afm_cache"
    monkeypatch.setenv("AFM_CACHE_DIR", str(afm_cache))
    xdg_arch = xdg_cache / "ariax_formers" / "metal_archives" / f"{'c' * 64}.metalarchive"
    xdg_arch.parent.mkdir(parents=True)
    xdg_arch.write_bytes(b"xdg")
    afm_arch = afm_cache / "metal_archives" / f"{'d' * 64}.metalarchive"
    afm_arch.parent.mkdir(parents=True)
    afm_arch.write_bytes(b"afm")
    st_iso = cli._kernel_cache_stats()
    assert st_iso["subdirs"]["metal_archives"]["files"] == 1
    assert cli._clear_kernel_cache()["removed_files"] == 1
    assert not afm_arch.exists()
    assert xdg_arch.is_file()

    # With AFM_CACHE_DIR unset, XDG_CACHE_HOME/ariax_formers/metal_archives is cleared.
    monkeypatch.delenv("AFM_CACHE_DIR", raising=False)
    st_xdg = cli._kernel_cache_stats()
    assert st_xdg["subdirs"]["metal_archives"]["files"] == 1
    assert cli._clear_kernel_cache()["removed_files"] == 1
    assert not xdg_arch.exists()
