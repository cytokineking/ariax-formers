# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU unit tests for Wave 3 PartialCraft ``src.custom_design`` ColabDesign hooks."""
from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.plugins import colabdesign as cd_plugin
from ariax_formers.plugins import ordered_trigger_map


def _install_fake_mod(
    monkeypatch: pytest.MonkeyPatch,
    mod_name: str,
    **attrs: Any,
) -> types.ModuleType:
    parts = mod_name.split(".")
    for idx in range(1, len(parts)):
        pkg_name = ".".join(parts[:idx])
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, pkg_name, pkg)
    mod = types.ModuleType(mod_name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, mod_name, mod)
    return mod


def test_src_custom_design_triggers_and_hooks_registered() -> None:
    target_mod = "src.custom_design.colabdesign.af.model"
    assert target_mod in cd_plugin.PLUGIN.trigger_modules
    assert (
        target_mod,
        "mk_custom_af_model",
        "_get_model",
        "colabdesign_get_model",
    ) in cd_plugin.PLUGIN.extra_outer_hooks
    assert afm_hook._STATIC_TRIGGER_NAMES[target_mod] == ("colabdesign",)
    assert tuple(name for name, _ in ordered_trigger_map()[target_mod]) == ("colabdesign",)
    assert list(afm_hook._STATIC_TRIGGER_NAMES.keys()) == sorted(afm_hook._STATIC_TRIGGER_NAMES.keys())


def test_colabdesign_patch_unpatch_src_custom_design_and_absent_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    for name in list(sys.modules):
        if name == "src" or name.startswith(("src.", "custom_design", "colabdesign", "functions")):
            monkeypatch.delitem(sys.modules, name, raising=False)

    class _FakeAlphaFoldIteration:
        def __call__(self, *a: Any, **kw: Any) -> tuple[Any, ...]:
            return (a, kw)

    _install_fake_mod(
        monkeypatch,
        "colabdesign.af.alphafold.model.modules_multimer",
        AlphaFoldIteration=_FakeAlphaFoldIteration,
    )

    # 1. Absent src.custom_design: optional target skips cleanly with zero errors (even strict=True).
    cd_plugin.PLUGIN.unpatch()
    try:
        r_absent = cd_plugin.PLUGIN.patch(strict=True)
        assert r_absent.active is True
        assert r_absent.reason == "patched"
        assert not any("src.custom_design" in s for s in r_absent.patched_symbols)

        # 2. Late-imported src.custom_design.colabdesign.af.model is hooked cleanly on rescan.
        class _MkCustomAfModel:
            def _get_model(self, cfg: Any, callback: Any = None) -> tuple[Any, Any]:
                return (cfg, callback)

        orig_get_model = _MkCustomAfModel._get_model
        _install_fake_mod(
            monkeypatch,
            "src.custom_design.colabdesign.af.model",
            mk_custom_af_model=_MkCustomAfModel,
        )

        r_present = cd_plugin.PLUGIN.patch(strict=True)
        assert r_present.active is True
        assert r_present.reason == "patched"
        expected_sym = "src.custom_design.colabdesign.af.model.mk_custom_af_model._get_model"
        assert expected_sym in r_present.patched_symbols
        assert _MkCustomAfModel._get_model is not orig_get_model

        # Idempotent re-patch keeps wrapper stable without duplicating symbols.
        wrapped_once = _MkCustomAfModel._get_model
        r_again = cd_plugin.PLUGIN.patch(strict=True)
        assert r_again.active is True
        assert _MkCustomAfModel._get_model is wrapped_once
        assert r_again.patched_symbols.count(expected_sym) == 1
    finally:
        u_res = cd_plugin.PLUGIN.unpatch()

    assert u_res.active is False
    assert _MkCustomAfModel._get_model is orig_get_model


def test_explicit_api_ownership_scoped_to_src_custom_design(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in list(sys.modules):
        if name == "src" or name.startswith(("src.", "custom_design", "colabdesign", "functions")):
            monkeypatch.delitem(sys.modules, name, raising=False)

    # Clear any stray module with __ariax_formers_explicit_api_targets__ from other tests.
    for name, mod in list(sys.modules.items()):
        if mod is not None and afm_hook._safe_module_attr(
            mod, "__ariax_formers_explicit_api_targets__", None
        ):
            monkeypatch.delitem(sys.modules, name, raising=False)

    target_src_pc = "src.custom_design.colabdesign.af.model"
    target_legacy_pc = "custom_design.colabdesign.af.model"
    target_unrelated = "src.unrelated.model"

    # Generic "src" must never be mapped to functions.
    assert "src" not in afm_hook._EXPLICIT_API_HOST_PACKAGES
    assert afm_hook._EXPLICIT_API_HOST_PACKAGES["src.custom_design"] == ("functions",)

    # 1. Absent markers -> False across all paths.
    assert afm_hook._package_uses_explicit_api(target_src_pc) is False
    assert afm_hook._package_uses_explicit_api(target_legacy_pc) is False
    assert afm_hook._package_uses_explicit_api(target_unrelated) is False

    # 2. functions.__ariax_formers_explicit_api__ = 1 owns src.custom_design & custom_design,
    #    but does NOT own unrelated src.* packages.
    functions_mod = types.ModuleType("functions")
    functions_mod.__ariax_formers_explicit_api__ = 0
    monkeypatch.setitem(sys.modules, "functions", functions_mod)
    assert afm_hook._package_uses_explicit_api(target_src_pc) is False
    assert afm_hook._package_uses_explicit_api(target_legacy_pc) is False
    assert afm_hook._package_uses_explicit_api(target_unrelated) is False

    functions_mod.__ariax_formers_explicit_api__ = 1
    assert afm_hook._package_uses_explicit_api(target_src_pc) is True
    assert afm_hook._package_uses_explicit_api(target_legacy_pc) is True
    assert afm_hook._package_uses_explicit_api("colabdesign.af.model") is True
    assert afm_hook._package_uses_explicit_api(target_unrelated) is False
    assert afm_hook._package_uses_explicit_api("src.other_pkg.foo") is False

    finder = afm_hook._AriaxAutoPatchFinder(
        triggers={target_src_pc: [("colabdesign", None)]},
        strict=False,
    )
    assert finder.find_spec(target_src_pc, None) is None

    # 3. Direct src.custom_design.__ariax_formers_explicit_api__ = 1 (without functions).
    monkeypatch.delitem(sys.modules, "functions", raising=False)
    src_cd_pkg = types.ModuleType("src.custom_design")
    src_cd_pkg.__ariax_formers_explicit_api__ = 1
    monkeypatch.setitem(sys.modules, "src.custom_design", src_cd_pkg)
    assert afm_hook._package_uses_explicit_api(target_src_pc) is True
    assert afm_hook._package_uses_explicit_api(target_unrelated) is False
    assert finder.find_spec(target_src_pc, None) is None

    # 4. __ariax_formers_explicit_api_targets__ targeting 2-segment "src.custom_design".
    monkeypatch.delitem(sys.modules, "src.custom_design", raising=False)
    wrapper = types.ModuleType("w3_explicit_wrapper")
    wrapper.__ariax_formers_explicit_api_targets__ = ("src.custom_design",)
    monkeypatch.setitem(sys.modules, "w3_explicit_wrapper", wrapper)
    assert afm_hook._package_uses_explicit_api(target_src_pc) is True
    assert afm_hook._package_uses_explicit_api(target_unrelated) is False

    wrapper.__ariax_formers_explicit_api_targets__ = "src.custom_design"
    assert afm_hook._package_uses_explicit_api(target_src_pc) is True
    assert afm_hook._package_uses_explicit_api(target_unrelated) is False

    # 5. PEP 562 lazy modules under src / src.custom_design must never trigger __getattr__.
    monkeypatch.delitem(sys.modules, "w3_explicit_wrapper", raising=False)
    getattr_calls: list[str] = []
    lazy_src = types.ModuleType("src")
    lazy_src.__getattr__ = lambda name: (getattr_calls.append(f"src:{name}"), (_ for _ in ()).throw(AttributeError(name)))[1]  # type: ignore[attr-defined]
    lazy_src_cd = types.ModuleType("src.custom_design")
    lazy_src_cd.__getattr__ = lambda name: (getattr_calls.append(f"src.custom_design:{name}"), (_ for _ in ()).throw(AttributeError(name)))[1]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "src", lazy_src)
    monkeypatch.setitem(sys.modules, "src.custom_design", lazy_src_cd)
    assert afm_hook._package_uses_explicit_api(target_src_pc) is False
    assert getattr_calls == []


def test_auto_patch_rescan_respects_explicit_api_on_extra_outer_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit #2: auto-patch rescan via colabdesign must not patch opted-out src.custom_design."""
    for env_key in ("AFM_DISABLE", "AFM_BACKEND", "AFM_PRECISION", "AFM_AUTO_PATCH_STRICT"):
        monkeypatch.delenv(env_key, raising=False)

    for name in list(sys.modules):
        if name == "src" or name.startswith(("src.", "custom_design", "colabdesign", "functions")):
            monkeypatch.delitem(sys.modules, name, raising=False)
    for name, mod in list(sys.modules.items()):
        if mod is not None and afm_hook._safe_module_attr(
            mod, "__ariax_formers_explicit_api_targets__", None
        ):
            monkeypatch.delitem(sys.modules, name, raising=False)

    class _MkCustomAfModel:
        def _get_model(self, cfg: Any, callback: Any = None) -> tuple[Any, Any]:
            return (cfg, callback)

    class _MkAfModel:
        def _get_model(self, cfg: Any, callback: Any = None) -> tuple[Any, Any]:
            return (cfg, callback)

    class _FakeAlphaFoldIteration:
        def __call__(self, *a: Any, **kw: Any) -> tuple[Any, ...]:
            return (a, kw)

    orig_custom_get_model = _MkCustomAfModel._get_model
    orig_cd_get_model = _MkAfModel._get_model
    orig_af_iter_call = _FakeAlphaFoldIteration.__call__

    _install_fake_mod(
        monkeypatch,
        "src.custom_design.colabdesign.af.model",
        mk_custom_af_model=_MkCustomAfModel,
    )
    sys.modules["src.custom_design"].__ariax_formers_explicit_api__ = 1  # type: ignore[attr-defined]

    _install_fake_mod(
        monkeypatch,
        "colabdesign.af.model",
        mk_af_model=_MkAfModel,
    )
    _install_fake_mod(
        monkeypatch,
        "colabdesign.af.alphafold.model.modules_multimer",
        AlphaFoldIteration=_FakeAlphaFoldIteration,
    )

    finder = afm_hook._AriaxAutoPatchFinder(
        triggers={
            "src.custom_design.colabdesign.af.model": [("colabdesign", None)],
            "colabdesign.af.alphafold.model.modules_multimer": [("colabdesign", None)],
        },
        strict=True,
    )

    cd_plugin.PLUGIN.unpatch()
    try:
        assert afm_hook.is_auto_patch_active() is False

        # Direct load of opted-out module skips auto-patching completely.
        finder._on_loaded("src.custom_design.colabdesign.af.model")
        assert afm_hook.is_auto_patch_active() is False
        assert cd_plugin.PLUGIN.active is False
        assert _MkCustomAfModel._get_model is orig_custom_get_model

        # Subsequent load of colabdesign.af.alphafold.model.modules_multimer triggers
        # colabdesign auto-patch rescan, which MUST patch colabdesign hooks while
        # skipping the opted-out src.custom_design outer hook.
        finder._on_loaded("colabdesign.af.alphafold.model.modules_multimer")
        assert afm_hook.is_auto_patch_active() is False
        assert cd_plugin.PLUGIN.active is True
        assert _FakeAlphaFoldIteration.__call__ is not orig_af_iter_call
        assert _MkAfModel._get_model is not orig_cd_get_model
        assert _MkCustomAfModel._get_model is orig_custom_get_model

        # Manual patch() preserves full opt-in patching when explicit API is not set on colabdesign.
        manual_res = cd_plugin.PLUGIN.patch(strict=True)
        assert manual_res.active is True
        assert _MkCustomAfModel._get_model is not orig_custom_get_model
        assert (
            "src.custom_design.colabdesign.af.model.mk_custom_af_model._get_model"
            in manual_res.patched_symbols
        )
    finally:
        cd_plugin.PLUGIN.unpatch()

    assert _MkCustomAfModel._get_model is orig_custom_get_model
    assert _MkAfModel._get_model is orig_cd_get_model
    assert _FakeAlphaFoldIteration.__call__ is orig_af_iter_call
    assert afm_hook.is_auto_patch_active() is False
