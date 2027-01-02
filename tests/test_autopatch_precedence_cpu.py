# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Consolidated CPU tests: autopatch precedence, guards, opt-out, torch.convert transfer, and AF2 yield."""
from __future__ import annotations

import copy
import functools
import gc
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn

import ariax_formers as afm
from ariax_formers import af2, cli
from ariax_formers import plugins as afm_plugins
from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import backends as afm_backends
from ariax_formers.core import contract as afm_contract
from ariax_formers.core import env as afm_env
from ariax_formers.core import patch_manager as afm_pm
from ariax_formers.plugins import (
    PatchResult,
    _af2_common as af2_common,
    alphafold2 as af2_plugin,
    bindcraft2 as bc2_plugin,
    boltz2,
    boltzgen,
    colabdesign as cd_plugin,
    colabfold as cf_plugin,
    esmc,
    esmfold2,
    hf_esmfold,
    opendde as opendde_plugin,
    openfold3,
    protenix,
)
from ariax_formers.torch import ModelKind

conv_mod = importlib.import_module("ariax_formers.torch.convert")
PYTHON_DIR = str(Path(afm.__file__).resolve().parent.parent)
AF2_FAMILY = ("alphafold2", "colabfold", "colabdesign", "bindcraft2")
_ENV_VARS = (
    "AFM_DISABLE", "AFM_AUTOLOAD", "AFM_BACKEND", "AFM_PRECISION", "AFM_VERBOSE",
    "AFM_VERIFY", "AFM_FORCE_OVERRIDE", "AFM_AUTO_PATCH", "AFM_AUTO_PATCH_STRICT",
    "AFM_NATIVE_TRUNK", "JAX_PLATFORMS",
)
_FAKE_ROOTS = frozenset({
    "alphafold", "mber", "colabfold", "colabdesign", "custom_design", "bindcraft",
    "boltz", "protenix", "disco", "openfold3", "boltzgen", "esmfold2", "esm",
    "transformers", "opendde", "w1p1_exp_root", "w1p1_targets_holder",
    "w1p2_optout_holder", "w15_optout_pkg", "opt_holder_cd",
})
# name -> (module, primary_mod, cls_name, detect_attr, patch_fn, later_trigger)
_TORCH_SPECS: dict[str, tuple[Any, str, str, str, Any, str | None]] = {
    "boltz2": (boltz2, "boltz.model.layers.pairformer", "PairformerModule", "detect_boltz2_module", boltz2.patch_boltz2, "boltz.model.modules.affinity"),
    "protenix": (protenix, "protenix.model.modules.pairformer", "PairformerStack", "detect_protenix_module", protenix.patch_protenix, "protenix.model.utils"),
    "openfold3": (openfold3, "openfold3.core.model.latent.pairformer", "PairFormerStack", "detect_openfold3_module", openfold3.patch_openfold3, "openfold3.core.model.layers.msa"),
    "boltzgen": (boltzgen, "boltzgen.model.layers.pairformer", "PairformerModule", "detect_boltzgen_module", boltzgen.patch_boltzgen, None),
    "esmfold2": (esmfold2, "esmfold2.model.trunk", "PairTrunk", "detect_esmfold2_module", esmfold2.patch_esmfold2, "esm.models.esmfold2"),
    "esmc": (esmc, "esm.models.esmc.layers", "EsmcTransformerStack", "detect_esmc_module", esmc.patch_esmc, None),
    "hf_esmfold": (hf_esmfold, "transformers.models.esm.modeling_esmfold", "EsmFoldingTrunk", "detect_hf_esmfold_trunk", hf_esmfold.patch_hf_esmfold, None),
}
_PRECISION_TORCH = ("boltz2", "protenix", "openfold3", "esmfold2")
_CONVERT_TRANSFER_TORCH = ("boltz2", "protenix", "openfold3", "boltzgen", "esmfold2", "esmc")
_ALL_TORCH_PLUGINS = tuple(spec[0].PLUGIN for spec in _TORCH_SPECS.values())
_ALL_AF2_PLUGINS = (af2_plugin.PLUGIN, cf_plugin.PLUGIN, cd_plugin.PLUGIN, bc2_plugin.PLUGIN)


# ---------------------------------------------------------------------------
# Shared helpers, stubs & autouse fixture
# ---------------------------------------------------------------------------


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _ENV_VARS}
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != PYTHON_DIR]
    env["PYTHONPATH"] = os.pathsep.join([PYTHON_DIR, *parts])
    if extra:
        env.update(extra)
    return env


def _run_py(code: str, *, no_site: bool = False) -> subprocess.CompletedProcess[str]:
    flags = ["-S"] if no_site else []
    return subprocess.run(
        [sys.executable, "-B", *flags, "-c", code],
        env=_clean_env(), capture_output=True, text=True, check=False,
    )


class _DictModuleFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, modules: dict[str, types.ModuleType], on_exec: dict[str, Any] | None = None) -> None:
        self._modules, self._on_exec = modules, on_exec or {}

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in self._modules:
            return None
        return importlib.util.spec_from_loader(fullname, self, is_package=hasattr(self._modules[fullname], "__path__"))

    def create_module(self, spec: Any) -> Any:
        return self._modules[spec.name]

    def exec_module(self, module: Any) -> None:
        if callable(hook := self._on_exec.get(module.__name__)):
            hook(module)


def _make_mod(name: str, *, pkg: bool = False, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(name)
    if pkg:
        mod.__path__ = []  # type: ignore[attr-defined]
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def _build_mod_tree(*leaves: tuple[str, dict[str, Any]]) -> dict[str, types.ModuleType]:
    mods: dict[str, types.ModuleType] = {}
    for mod_name, attrs in leaves:
        parts = mod_name.split(".")
        for idx in range(1, len(parts)):
            pkg_name = ".".join(parts[:idx])
            mods.setdefault(pkg_name, _make_mod(pkg_name, pkg=True))
        mods[mod_name] = _make_mod(mod_name, **attrs)
    return mods


def _register_fake_modules(
    monkeypatch: pytest.MonkeyPatch, modules: dict[str, types.ModuleType],
    *, preload: bool = False, on_exec: dict[str, Any] | None = None,
) -> _DictModuleFinder:
    roots = {name.split(".", 1)[0] for name in modules}
    for existing in list(sys.modules):
        if existing in modules or existing.split(".", 1)[0] in roots:
            monkeypatch.delitem(sys.modules, existing, raising=False)
    finder = _DictModuleFinder(modules, on_exec=on_exec)
    # Keep the real hooks first, then prefer this scenario over earlier fakes and disk.
    finders = list(sys.meta_path)
    index = next(
        (i for i, f in enumerate(finders)
         if isinstance(f, _DictModuleFinder) or f is importlib.machinery.PathFinder),
        len(finders),
    )
    finders.insert(index, finder)
    monkeypatch.setattr(sys, "meta_path", finders)
    if preload:
        for name, mod in modules.items():
            monkeypatch.setitem(sys.modules, name, mod)
    return finder


def _install_fake_mod(monkeypatch: pytest.MonkeyPatch, mod_name: str, **attrs: Any) -> types.ModuleType:
    parts = mod_name.split(".")
    for idx in range(1, len(parts)):
        pkg_name = ".".join(parts[:idx])
        if pkg_name not in sys.modules:
            monkeypatch.setitem(sys.modules, pkg_name, _make_mod(pkg_name, pkg=True))
    mod = _make_mod(mod_name, **attrs)
    monkeypatch.setitem(sys.modules, mod_name, mod)
    return mod


def _clear_prefixes(monkeypatch: pytest.MonkeyPatch, *prefixes: str) -> None:
    for name in list(sys.modules):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            monkeypatch.delitem(sys.modules, name, raising=False)


def _install_auto_finder() -> Any:
    afm_hook.remove_lazy_hooks()
    finder = afm_hook.install_lazy_hooks(default_auto=True, source=afm_pm.PATCH_SOURCE_AUTO_PTH)
    assert finder is not None
    return finder


def _add_finder(triggers: dict[str, list[tuple[str, Any]]], *, strict: bool = False, source: str = "auto_pth") -> Any:
    finder = afm_hook._AriaxAutoPatchFinder(triggers=triggers, strict=strict, source=source)
    sys.meta_path.insert(0, finder)
    return finder


def _mk_stock_cls() -> type:
    class _Stock:
        def forward(self, x: Any) -> Any:
            return ("stock", x)

    return _Stock


def _mk_evo_cls(tag: str = "evo") -> type:
    class _Evo:
        def __call__(self, *a: Any, **kw: Any) -> Any:
            return (tag, a, kw)

    return _Evo


class _FakePairformer(nn.Module):
    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale), requires_grad=False)

    def forward(
        self, s: torch.Tensor, z: torch.Tensor | None = None,
        mask: torch.Tensor | None = None, pair_mask: torch.Tensor | None = None,
    ) -> Any:
        del mask, pair_mask
        return (s * self.scale, z * self.scale) if z is not None else s * self.scale


class _SpyPlugin(afm_plugins.UpstreamPlugin):
    def __init__(self, name: str, *, target_cls: type | None = None, events: list[str] | None = None) -> None:
        super().__init__()
        self.name, self.target_cls = name, target_cls
        self.events = events if events is not None else []
        self._enable_frozen_bwd, self._precision_mode = True, "exact"
        self._allow_inference_cache, self._enable_cudagraph = False, True
        self.patch_calls = self.unpatch_calls = 0
        self.on_patch: Any = None

    def patch(
        self, *, strict: bool = False, enable_frozen_bwd: bool = False,
        precision_mode: str = "fast", allow_inference_cache: bool = True, enable_cudagraph: bool = False,
    ) -> PatchResult:
        del strict
        self.patch_calls += 1
        self._enable_frozen_bwd, self._precision_mode = enable_frozen_bwd, precision_mode
        self._allow_inference_cache, self._enable_cudagraph = allow_inference_cache, enable_cudagraph
        if self.target_cls is not None and afm_pm.PATCH_MANAGER.get_owner(self.target_cls, "forward") is None:
            afm_pm.PATCH_MANAGER.patch_attr(
                self.target_cls, "forward", lambda _self, x: x,
                owner_plugin=self.name, source=afm_pm.current_patch_source(),
            )
        self._active = True
        self._mark_patch_source()
        self.events.append(f"patch:{self.name}:{self.patch_source}")
        if callable(self.on_patch):
            self.on_patch(self)
        return PatchResult(self.name, active=True, reason="patched")

    def unpatch(self) -> PatchResult:
        self.unpatch_calls += 1
        if self.target_cls is not None:
            afm_pm.PATCH_MANAGER.unpatch_plugin(self.name)
        self._active = False
        self._clear_patch_source()
        self.events.append(f"unpatch:{self.name}")
        return PatchResult(self.name, active=False, reason="unpatched")


def _stub_pairformer_runtime(
    monkeypatch: pytest.MonkeyPatch, plugin_mod: Any, plugin_name: str,
    seen: list[tuple[Any, str, bool, str | None]], *, detect_attr: str, track_auto_patched: bool = False,
) -> None:
    monkeypatch.setattr(plugin_mod, detect_attr, lambda inst: object())

    def _fake_patch_module(
        mod: Any, *, strict: bool = False, enable_frozen_bwd: bool = True,
        precision_mode: str = "exact", allow_inference_cache: bool = False, **_: Any,
    ) -> PatchResult:
        del strict, allow_inference_cache
        plugin_mod._ORIGINAL_INST_FORWARDS[mod] = plugin_mod._capture_orig_forward(mod)

        def _wrap(orig_attr: Any) -> Any:
            def _fwd(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
                seen.append((self, precision_mode, enable_frozen_bwd, afm_pm.get_instance_patch_source(self, "forward")))
                return (plugin_name, precision_mode, enable_frozen_bwd, orig_attr(self, x, *args, **kwargs))
            return _fwd

        ok = afm_pm.patch_instance_method(mod, "forward", _wrap, owner_plugin=plugin_name)
        if ok and track_auto_patched:
            with getattr(plugin_mod, "_WS_LOCK", None) or plugin_mod._STATE_LOCK:
                plugin_mod._AUTO_PATCHED_INSTANCES.add(mod)
        return PatchResult(plugin_name, active=ok, reason="patched" if ok else "conflict")

    monkeypatch.setattr(plugin_mod, "patch_module", _fake_patch_module)


def _install_synth_discovery(
    monkeypatch: pytest.MonkeyPatch, *, target_attr: str = "trunk",
    family: str = "pairformer", arg_style: str = "pairformer", require_attr: bool = False,
) -> None:
    arch = conv_mod.ArchitectureDescriptor(
        family=family, dialect="synthetic",
        model_kind=int(ModelKind.BOLTZ2) if hasattr(ModelKind, "BOLTZ2") else 0,
        n_blocks=1, C_z=8, C_s=8, H_tri=2, D_tri=4,
    ).with_fingerprint()

    def _discover(model: nn.Module) -> list[conv_mod._CandidateSpec]:
        if require_attr:
            mod: Any = model
            for part in target_attr.split("."):
                mod = getattr(mod, part)
            path = target_attr
        elif hasattr(model, target_attr):
            mod, path = getattr(model, target_attr), target_attr
        else:
            mod, path = model, ""
        return [conv_mod._CandidateSpec(
            path=path, mod=mod, arch=arch, detector="synthetic",
            extractor=lambda m: {"w": m.scale}, arg_style=arg_style, resolve_source="synthetic",
        )]

    monkeypatch.setattr(conv_mod, "_discover_bottom_up", _discover)
    monkeypatch.setattr(
        conv_mod, "_stage2_verify_candidate",
        lambda cand, **_kw: conv_mod.ConvertedModuleDescriptor(
            path=cand.path, module_type=type(cand.mod).__name__, arch=cand.arch, eligible=True,
            status="eligible", reason="ok", detector=cand.detector, meta_fx_verified=True,
            resolve_source=cand.resolve_source,
        ),
    )


def _patch_autopth_lazy_cls(
    cls: type, attr: str, *, owner: str, cls_hits: list[Any], inst_hits: list[Any],
    source: str = "auto_pth", install_inst_on_first: bool = True,
) -> Any:
    orig_box: list[Any] = []

    def _factory(orig_desc: Any) -> Any:
        orig_box.append(orig_desc)

        def _cls_wrapper(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
            cls_hits.append(self)
            if install_inst_on_first and not afm_pm.is_instance_method_patched(self, attr):
                afm_pm.patch_instance_method(
                    self, attr,
                    lambda orig: (lambda s_self, *a, **kw: (inst_hits.append(s_self), orig(s_self, *a, **kw))[1]),
                    owner_plugin=owner, source=source,
                )
            return orig_desc(self, *args, **kwargs)

        return _cls_wrapper

    with afm_pm.patch_source_scope(source):
        afm_pm.PATCH_MANAGER.patch_attr_with(cls, attr, _factory, owner_plugin=owner)
    return orig_box[0]


def _make_protenix_and_disco_mods() -> tuple[dict[str, types.ModuleType], type, type]:
    px_cls, disco_cls = _mk_stock_cls(), _mk_stock_cls()
    mods = _build_mod_tree(
        ("protenix.model.modules.pairformer", {"PairformerStack": px_cls}),
        ("protenix.metrics.rmsd", {"weighted_rigid_align": lambda *a: ("wra", a)}),
        ("disco.model.modules.pairformer", {"PairformerStack": disco_cls}),
    )
    return mods, px_cls, disco_cls


class _DummyAf2Plugin(af2_common.Af2PatchPlugin):
    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name


def _make_counting_factory(tag: str, log: list[str]):
    def _factory(orig_fn, *, plugin_name, strict, guard_key):
        del plugin_name, strict, guard_key
        return lambda self, x: (log.append(tag), (tag, orig_fn(self, x)))[1]
    return _factory


@pytest.fixture(autouse=True)
def _reset_all_state():
    # Intentionally omits monkeypatch so teardown runs AFTER monkeypatch restores any deleted modules.
    saved_env, saved_meta, saved_mods = dict(os.environ), list(sys.meta_path), dict(sys.modules)

    def _cleanup() -> None:
        for key in _ENV_VARS:
            os.environ.pop(key, None)
        afm.deactivate()
        for p in (*_ALL_TORCH_PLUGINS, *_ALL_AF2_PLUGINS):
            p.unpatch()
        opendde_plugin.unpatch_opendde()
        af2_common._SHARED_SYMBOL_STACKS.clear()
        af2_common._WRAPPED_RUN_MODELS.clear()
        afm_pm.unpatch_all_instance_methods()
        afm_pm.PATCH_MANAGER.unpatch_all()
        afm_contract.reset_dispatch_stats()
        afm_hook.reset_autopatch_suppression()
        afm_hook.remove_lazy_hooks()
        af2.__dict__.pop("try_run_native_evoformer_stack", None)
        sys.meta_path[:] = saved_meta
        for name in list(sys.modules):
            if name not in saved_mods and name.split(".", 1)[0] in _FAKE_ROOTS:
                sys.modules.pop(name, None)

    _cleanup()
    yield
    _cleanup()
    os.environ.clear()
    os.environ.update(saved_env)


# ===========================================================================
# 1. Core provenance, AFM_AUTOLOAD=0, cli.py .pth, disable_autopatch, guards
# ===========================================================================


def test_env_autoload_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    assert afm_env.autoload_enabled() is True
    for val in ("1", "true", "TRUE", "yes", "on", "maybe"):
        monkeypatch.setenv("AFM_AUTOLOAD", val)
        assert afm_env.autoload_enabled() is True, val
    for val in ("0", "false", "FALSE", "no", "off", " OFF "):
        monkeypatch.setenv("AFM_AUTOLOAD", val)
        assert afm_env.autoload_enabled() is False, val
    monkeypatch.setenv("AFM_AUTOLOAD", "1")
    monkeypatch.setenv("AFM_DISABLE", "1")
    assert afm_env.autoload_enabled() is False


def test_patch_manager_provenance_mro_and_rollback() -> None:
    assert afm_pm.patch_source_priority(None) == 0
    assert afm_pm.patch_source_priority("unknown") == 0
    assert (
        afm_pm.patch_source_priority(afm_pm.PATCH_SOURCE_AUTO_PTH)
        < afm_pm.patch_source_priority(afm_pm.PATCH_SOURCE_LAUNCHER)
        < afm_pm.patch_source_priority(afm_pm.PATCH_SOURCE_EXPLICIT)
    )
    assert afm_pm.higher_patch_source("auto_pth", "launcher_accel") == "launcher_accel"
    assert afm_pm.higher_patch_source("explicit", "auto_pth") == "explicit"
    assert afm_pm.higher_patch_source(None, "auto_pth") == "auto_pth"
    assert afm_pm.higher_patch_source(None, "unknown") == "explicit"

    assert afm_pm.in_patch_source_scope() is False and afm_pm.current_patch_source() == "explicit"
    with afm_pm.patch_source_scope("auto_pth"):
        assert afm_pm.in_patch_source_scope() is True and afm_pm.current_patch_source() == "auto_pth"
        with afm_pm.patch_source_scope("launcher_accel"):
            assert afm_pm.current_patch_source() == "launcher_accel"
        assert afm_pm.current_patch_source() == "auto_pth"
    assert afm_pm.in_patch_source_scope() is False
    with pytest.raises(ValueError, match="Invalid patch source"):
        with afm_pm.patch_source_scope("bogus"):
            pass

    mgr = afm_pm.PatchManager()

    class _Base:
        def fwd(self, x: int) -> tuple[str, int]:
            return ("stock", x)
        def aux(self, x: int) -> tuple[str, int]:
            return ("aux", x)

    class _Sub(_Base):
        pass

    class _Override(_Base):
        def fwd(self, x: int) -> tuple[str, int]:
            return ("own", x)

    orig_fwd = _Base.__dict__["fwd"]
    with afm_pm.patch_source_scope("auto_pth"):
        rec1 = mgr.patch_attr(_Base, "fwd", lambda self, x: ("p1", x), owner_plugin="plug_a")
    assert rec1.source == "auto_pth" and mgr.get_source(_Base, "fwd") == "auto_pth"
    assert mgr.get_plugin_source("plug_a") == "auto_pth" and mgr.get_plugin_source("missing") is None
    assert mgr.snapshot()[0]["source"] == "auto_pth"
    assert mgr.get_original_attr(_Base, "fwd") == (True, orig_fwd)
    assert mgr.get_original_attr(_Sub, "fwd") == (True, orig_fwd)
    assert mgr.get_original_attr(_Base, "aux") == (False, afm_pm._MISSING)
    assert mgr.get_original_attr(_Override, "fwd")[0] is False

    # Failed takeover transaction unwinds promoted record and leaves base patch live.
    with pytest.raises(RuntimeError, match="abort"):
        with mgr.transaction("plug_b"):
            mgr.patch_attr(_Sub, "fwd", lambda self, x: x, owner_plugin="plug_b", source="auto_pth")
            mgr.upgrade_plugin_source("plug_b", "explicit")
            assert mgr.get_original_attr(_Sub, "fwd") == (True, orig_fwd)
            raise RuntimeError("abort")
    assert mgr.get_owner(_Sub, "fwd") is None and mgr.get_plugin_source("plug_b") is None
    assert _Sub().fwd(2) == ("p1", 2)

    mgr.patch_attr(_Sub, "added_attr", "val", owner_plugin="plug_a", source="auto_pth")
    assert mgr.get_original_attr(_Sub, "added_attr") == (False, afm_pm._MISSING)
    assert mgr.upgrade_plugin_source("plug_a", "launcher_accel") == 2
    assert mgr.get_plugin_source("plug_a") == "launcher_accel"
    assert mgr.upgrade_plugin_source("plug_a", "auto_pth") == 0
    assert mgr.get_source(_Base, "fwd") == "launcher_accel"
    rec_up = mgr.patch_attr(_Base, "fwd", lambda self, x: ("ignored", x), owner_plugin="plug_a", allow_same_owner=True, source="explicit")
    assert rec_up.source == "explicit" and mgr.get_source(_Base, "fwd") == "explicit" and mgr.get_plugin_source("plug_a") == "explicit"
    assert mgr.unpatch_all() == 2 and _Base.__dict__["fwd"] is orig_fwd and not hasattr(_Sub, "added_attr")


def test_instance_takeover_source_scope_deepcopy_and_opt_out() -> None:
    class _Base:
        def __init__(self, scale: int = 1) -> None:
            self.scale = scale
        def forward(self, x: float) -> tuple[str, float]:
            return ("stock", self.scale * x)
        @classmethod
        def cls_op(cls, x: int) -> tuple[str, int]:
            return ("stock_cls", x)

    class _Sub(_Base):
        pass

    class _OverrideSub(_Base):
        def forward(self, x: float) -> tuple[str, float]:
            return ("override", self.scale * x)

    class _Unhashable(_Base):
        __hash__ = None

    orig_cls_fwd, pm = _Base.__dict__["forward"], afm_pm.PATCH_MANAGER
    pm.patch_attr(_Base, "forward", lambda self, x: ("cls_auto", x), owner_plugin="auto_plug", source="auto_pth")
    pm.patch_attr(_Base, "cls_op", classmethod(lambda cls, x: ("cls_cm", x)), owner_plugin="auto_plug", source="auto_pth")

    # Audit #7: direct call defaults to "explicit" even when same plugin owns base class.
    m_direct = _Sub()
    assert afm_pm.patch_instance_method(m_direct, "forward", lambda orig: orig, owner_plugin="auto_plug") is True
    assert afm_pm.get_instance_patch_source(m_direct, "forward") == "explicit"
    assert m_direct.__dict__["forward"].patch_source == "explicit"

    m_same = _Sub()
    with afm_pm.patch_source_scope("auto_pth"):
        assert afm_pm.patch_instance_method(m_same, "forward", lambda orig: (lambda self, x: ("inst_auto", orig(self, x))), owner_plugin="auto_plug") is True
    assert (afm_pm.get_instance_patch_owner(m_same, "forward"), afm_pm.get_instance_patch_source(m_same, "forward")) == ("auto_plug", "auto_pth")
    assert m_same.__dict__["forward"].patch_source == "auto_pth"

    with pytest.raises(afm_pm.PatchOwnershipError):
        afm_pm.patch_instance_method(m_same, "forward", lambda orig: orig, owner_plugin="auto_plug_2", source="auto_pth", allow_autopth_takeover=True)

    seen_origs: list[Any] = []
    assert afm_pm.patch_instance_method(
        m_same, "forward", lambda orig: (seen_origs.append(orig) or (lambda self, x: ("explicit", orig(self, x)))),
        owner_plugin="explicit_plug", source="explicit", allow_autopth_takeover=True,
    ) is True
    assert seen_origs == [orig_cls_fwd] and m_same.forward(2.0) == ("explicit", ("stock", 2.0))
    assert (afm_pm.get_instance_patch_owner(m_same, "forward"), afm_pm.get_instance_patch_source(m_same, "forward")) == ("explicit_plug", "explicit")
    assert copy.deepcopy(m_same).forward(3.0) == ("stock", 3.0)

    with pytest.raises(afm_pm.PatchOwnershipError):
        afm_pm.patch_instance_method(m_same, "forward", lambda orig: orig, owner_plugin="third_plug", source="explicit", allow_autopth_takeover=True)

    m_fresh, seen_fresh = _Sub(), []
    assert afm_pm.patch_instance_method(
        m_fresh, "forward", lambda orig: (seen_fresh.append(orig) or (lambda self, x: ("fresh_exp", orig(self, x)))),
        owner_plugin="explicit_plug", source="launcher_accel", allow_autopth_takeover=True,
    ) is True
    assert seen_fresh == [orig_cls_fwd] and m_fresh.forward(5.0) == ("fresh_exp", ("stock", 5.0))
    assert afm_pm.get_instance_patch_source(m_fresh, "forward") == "launcher_accel"

    m_auto = _Base()
    afm_pm.patch_instance_method(m_auto, "forward", lambda orig: (lambda self, x: ("auto_only", orig(self, x))), owner_plugin="explicit_plug", source="auto_pth")
    assert afm_pm.unpatch_instance_methods_by_source("explicit_plug", "auto_pth") == 1
    assert afm_pm.get_instance_patch_owner(m_auto, "forward") is None
    assert afm_pm.get_instance_patch_owner(m_same, "forward") == afm_pm.get_instance_patch_owner(m_fresh, "forward") == "explicit_plug"

    m_promoted = _Base()
    for src in ("auto_pth", "explicit"):
        afm_pm.patch_instance_method(m_promoted, "forward", lambda orig: orig, owner_plugin="auto_plug", source=src)
    assert afm_pm.unpatch_instance_methods_by_source("auto_plug", "auto_pth") == 0
    assert afm_pm.get_instance_patch_source(m_promoted, "forward") == "explicit"

    # Audit #10: deepcopy unwraps class & classmethod wrappers while respecting unmanaged subclass overrides.
    m_sub = _Sub(3)
    assert afm_pm.patch_instance_method(m_sub, "forward", lambda orig: (lambda self, x: ("inst", orig(self, x))), owner_plugin="plug_d", allow_autopth_takeover=False) is True
    assert afm_pm.patch_instance_method(m_sub, "cls_op", lambda orig: (lambda self, x: ("inst_cm", x)), owner_plugin="plug_d", allow_autopth_takeover=False) is True
    sub_copy = copy.deepcopy(m_sub)
    sub_copy.scale = 5
    assert sub_copy.forward(2) == ("stock", 10) and sub_copy.cls_op(4) == ("stock_cls", 4)

    m_ov = _OverrideSub(2)
    assert afm_pm.patch_instance_method(m_ov, "forward", lambda orig: (lambda self, x: ("inst_ov", orig(self, x))), owner_plugin="plug_ov", allow_autopth_takeover=False) is True
    ov_copy = copy.deepcopy(m_ov)
    ov_copy.scale = 4
    assert ov_copy.forward(3) == ("override", 12)

    m_unhash = _Unhashable()
    assert afm_pm.is_instance_autopatch_opted_out(m_unhash) is False
    afm_pm.mark_instance_autopatch_opted_out(m_unhash)
    assert afm_pm.is_instance_autopatch_opted_out(m_unhash) is True
    afm_pm.clear_instance_autopatch_opted_out(m_unhash)
    assert afm_pm.is_instance_autopatch_opted_out(m_unhash) is False
    afm_pm.mark_instance_autopatch_opted_out(123)
    assert afm_pm.is_instance_autopatch_opted_out(123) is False
    afm_pm.clear_instance_autopatch_opted_out(123)

    afm_pm.unpatch_all_instance_methods()
    pm.unpatch_plugin("auto_plug")
    assert _Base.__dict__["forward"] is orig_cls_fwd


def test_install_lazy_hooks_and_afm_autoload_zero(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    f_pth = afm_hook.install_lazy_hooks(default_auto=True)
    assert f_pth is not None and f_pth._source == "auto_pth"
    for src in ("launcher_accel", "explicit"):
        assert afm_hook.install_lazy_hooks(default_auto=True, source=src) is None and f_pth._source == src
    assert afm_hook.install_lazy_hooks(default_auto=True, source="auto_pth") is None
    assert afm_hook.install_lazy_hooks(targets={"boltz2"}, source="auto_pth") is None
    assert f_pth._source == "explicit" and [f for f in sys.meta_path if isinstance(f, afm_hook._AriaxAutoPatchFinder)] == [f_pth]

    afm_hook.remove_lazy_hooks()
    assert afm_hook.install_lazy_hooks(default_auto=True, source="auto_pth")._source == "auto_pth"
    f_narrow = afm_hook.install_lazy_hooks(targets={"boltz2"}, source="launcher_accel")
    assert f_narrow is not None and f_narrow._source == "launcher_accel"
    assert [f for f in sys.meta_path if isinstance(f, afm_hook._AriaxAutoPatchFinder)] == [f_narrow]
    with pytest.raises(ValueError, match="Invalid patch source"):
        afm_hook.install_lazy_hooks(default_auto=True, source="invalid_src")

    afm_hook.remove_lazy_hooks()
    monkeypatch.setenv("AFM_AUTO_PATCH", "auto")
    afm_hook._install_auto_patch()
    installed = [f for f in sys.meta_path if isinstance(f, afm_hook._AriaxAutoPatchFinder)]
    assert len(installed) == 1 and installed[0]._source == "launcher_accel"

    # AFM_AUTOLOAD=0 suppresses only auto_pth (and Audit #16 legacy default_auto=True w/ AFM_AUTO_PATCH).
    afm_hook.remove_lazy_hooks()
    monkeypatch.setenv("AFM_AUTOLOAD", "0")
    assert afm_hook.install_lazy_hooks(default_auto=True, source="auto_pth") is None
    assert afm_hook.install_lazy_hooks(default_auto=True) is None
    monkeypatch.setenv("AFM_AUTO_PATCH", "protenix")
    assert afm_hook.install_lazy_hooks(default_auto=True) is None
    monkeypatch.delenv("AFM_AUTO_PATCH", raising=False)

    for src, kw in (("launcher_accel", {"default_auto": True}), ("explicit", {"targets": {"boltz2"}})):
        f = afm_hook.install_lazy_hooks(source=src, **kw)
        assert f is not None and f._source == src
        afm_hook.remove_lazy_hooks()
    monkeypatch.setenv("AFM_DISABLE", "1")
    assert afm_hook.install_lazy_hooks(default_auto=True, source="launcher_accel") is None
    assert afm_hook.install_lazy_hooks(targets={"boltz2"}, source="explicit") is None
    monkeypatch.delenv("AFM_DISABLE", raising=False)

    monkeypatch.setenv("AFM_AUTO_PATCH", "protenix")
    monkeypatch.setenv("AFM_AUTOLOAD", "1")
    f_legacy = afm_hook.install_lazy_hooks(default_auto=True)
    assert f_legacy is not None and f_legacy._source == "auto_pth"

    sp = tmp_path / "pth_site"
    sp.mkdir()
    (sp / cli.AUTOLOAD_PTH_NAME).write_text(cli._build_autoload_pth_content(Path(PYTHON_DIR)), encoding="utf-8")
    code_pth = (
        f"import site, sys; site.addpackage({str(sp)!r}, {cli.AUTOLOAD_PTH_NAME!r}, set()); "
        "print(sum(1 for f in sys.meta_path if type(f).__name__ == '_AriaxAutoPatchFinder'))"
    )
    for val, expected in (("0", "0"), ("1", "1")):
        proc = subprocess.run([sys.executable, "-S", "-B", "-c", code_pth], env=_clean_env({"AFM_AUTOLOAD": val}), capture_output=True, text=True, check=True)
        assert proc.stdout.strip() == expected


def test_cli_pth_accepts_v113_and_legacy_v112_templates(tmp_path: Path) -> None:
    parent, header = "/opt/custom_afm/python", "\n".join(cli._AUTOLOAD_PTH_HEADER_LINES)
    templates = (
        (f"{header}\nimport os; exec({cli._build_autoload_pth_inner(None)!r}, {{}})\n", None),
        (f"{header}\nimport os; exec({cli._build_autoload_pth_inner(parent)!r}, {{}})\n", parent),
        (f"{header}\nimport os; exec({cli._build_legacy_autoload_pth_inner(None)!r}, {{}})\n", None),
        (f"{header}\nimport os; exec({cli._build_legacy_autoload_pth_inner(parent)!r}, {{}})\n", parent),
    )
    assert 'source="auto_pth"' in templates[0][0] and "AFM_AUTOLOAD" in templates[0][0]
    assert 'source="auto_pth"' not in templates[2][0]
    pth = tmp_path / cli.AUTOLOAD_PTH_NAME
    for txt, expected_parent in templates:
        assert cli._parse_managed_autoload_pth(txt) == (True, expected_parent, "ok")
        pth.write_text(txt, encoding="utf-8")
        assert cli._is_managed_autoload_pth(pth) is True
    bad = f"{header}\nimport os; os.system('echo hi')\n"
    assert cli._parse_managed_autoload_pth(bad)[0] is False
    pth.write_text(bad, encoding="utf-8")
    assert cli._is_managed_autoload_pth(pth) is False


def test_disable_autopatch_aliases_unpatch_and_mid_rescan_unwind(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert "disable_autopatch" in afm.__all__
    assert afm_hook._resolve_autopatch_targets("boltz") == {"boltz2"}
    assert afm_hook._resolve_autopatch_targets("af2") == set(AF2_FAMILY)
    assert afm_hook._resolve_autopatch_targets(["CHAI_LAB", "rf3", "disco", "CustomPkg"]) == {
        "chai1_eager", "rf3_rfd3", "protenix", "custompkg",
    }

    events: list[str] = []
    plug_auto, plug_exp = _SpyPlugin("boltz2", events=events), _SpyPlugin("protenix", events=events)
    monkeypatch.setitem(afm_plugins._REGISTRY, "boltz2", plug_auto)
    monkeypatch.setitem(afm_plugins._REGISTRY, "protenix", plug_exp)
    f_auto = _add_finder({"boltz.model.modules.trunkv2": [("boltz2", plug_auto)], "protenix.model.modules.pairformer": [("protenix", plug_exp)]})
    f_launch = _add_finder({"boltz.model.modules.trunkv2": [("boltz2", plug_auto)]}, source="launcher_accel")

    f_auto._on_loaded("boltz.model.modules.trunkv2")
    assert plug_auto.active and plug_auto.patch_source == "auto_pth" and ("boltz.model.modules.trunkv2", "boltz2") in f_auto._applied_triggers
    with afm_pm.patch_source_scope("explicit"):
        plug_exp.patch()
    assert plug_exp.active and plug_exp.patch_source == "explicit"

    monkeypatch.setenv("AFM_VERBOSE", "1")
    res = afm.disable_autopatch("boltz")
    assert "Yielded .pth autoloader" in capsys.readouterr().err
    assert res == {"suppressed_all": False, "suppressed_plugins": ["boltz2"], "unpatched": ["boltz2"]}
    assert not plug_auto.active and "boltz2" not in f_auto._applied and ("boltz.model.modules.trunkv2", "boltz2") not in f_auto._applied_triggers
    assert plug_exp.active and plug_exp.patch_source == "explicit"

    events.clear()
    assert f_auto.find_spec("boltz.model.modules.trunkv2", None) is None
    f_auto._on_loaded("boltz.model.modules.trunkv2")
    assert events == []
    f_launch._on_loaded("boltz.model.modules.trunkv2")
    assert events == ["patch:boltz2:launcher_accel"] and plug_auto.patch_source == "launcher_accel"

    res_all = afm.disable_autopatch()
    assert res_all["suppressed_all"] is True and res_all["unpatched"] == [] and plug_auto.active and plug_exp.active
    afm.deactivate()
    assert afm_hook.is_autopatch_suppressed("boltz2") is False and afm_hook._SUPPRESSED_AUTOPATCH_ALL is False
    assert afm_plugins.get_plugin("boltz2") is plug_auto

    # Audit #18: mid-rescan suppression unwinds in-flight auto_pth unless promoted to explicit.
    spy = _SpyPlugin("spy_mid")
    monkeypatch.setitem(afm_plugins._REGISTRY, "spy_mid", spy)
    spy.on_patch = lambda _s: afm_hook.suppress_autopatch(("spy_mid",), unpatch=False, reason="mid_rescan")
    f_mid = _add_finder({"fake.mid.mod": [("spy_mid", spy)]})
    f_mid._on_loaded("fake.mid.mod")
    assert (spy.patch_calls, spy.unpatch_calls, spy.active) == (1, 1, False)
    assert "spy_mid" not in f_mid._applied and ("fake.mid.mod", "spy_mid") not in f_mid._applied_triggers

    afm_hook.reset_autopatch_suppression()
    spy2 = _SpyPlugin("spy_mid_exp")
    monkeypatch.setitem(afm_plugins._REGISTRY, "spy_mid_exp", spy2)
    spy2.on_patch = lambda p: (afm_hook.suppress_autopatch(("spy_mid_exp",), unpatch=False, reason="mid_rescan"), p._mark_patch_source("explicit"))
    f_mid2 = _add_finder({"fake.mid.mod2": [("spy_mid_exp", spy2)]})
    f_mid2._on_loaded("fake.mid.mod2")
    assert (spy2.patch_calls, spy2.unpatch_calls, spy2.active) == (1, 0, True) and "spy_mid_exp" in f_mid2._applied


def test_audit6_accelerated_restores_finders_and_plugin_state(monkeypatch: pytest.MonkeyPatch) -> None:
    plug = _SpyPlugin("fake_accel_plug", target_cls=_mk_stock_cls())
    monkeypatch.setitem(afm_plugins._REGISTRY, "fake_accel_plug", plug)
    with afm_pm.patch_source_scope("auto_pth"):
        plug.patch(enable_frozen_bwd=False, precision_mode="fast", allow_inference_cache=True, enable_cudagraph=False)
    assert plug.patch_source == afm_pm.PATCH_MANAGER.get_plugin_source(plug.name) == "auto_pth"

    f_pth = afm_hook.install_lazy_hooks(default_auto=True, source="auto_pth")
    assert f_pth is not None and f_pth._source == "auto_pth"
    with pytest.raises(RuntimeError, match="boom"):
        with afm.accelerated():
            assert f_pth._source == "explicit"
            afm_plugins.patch_target("fake_accel_plug", enable_frozen_bwd=True, precision_mode="exact", allow_inference_cache=False, enable_cudagraph=True)
            assert plug.patch_source == "explicit" and plug._precision_mode == "exact"
            assert afm_pm.PATCH_MANAGER.get_plugin_source(plug.name) == "explicit"
            raise RuntimeError("boom")
    assert f_pth in sys.meta_path and f_pth._source == "auto_pth" and not f_pth._removed
    assert plug.active and plug.patch_source == "auto_pth" and afm_pm.PATCH_MANAGER.get_plugin_source("fake_accel_plug") == "auto_pth"
    assert (plug._enable_frozen_bwd, plug._precision_mode, plug._allow_inference_cache, plug._enable_cudagraph) == (False, "fast", True, False)

    afm_hook.remove_lazy_hooks()
    f_strict = afm_hook.install_lazy_hooks(targets={"boltz2"}, strict=True, source="auto_pth")
    assert f_strict is not None and f_strict._atexit_cb is not None
    with afm.accelerated(targets={"protenix"}):
        assert f_strict not in sys.meta_path and f_strict._removed is True
    assert f_strict in sys.meta_path and f_strict._source == "auto_pth" and not f_strict._removed and f_strict._atexit_cb is not None


def test_audit3_strict_launcher_credits_cold_explicit_plugin_install() -> None:
    proc_ok = _run_py(
        "import ariax_formers.plugins as p\n"
        "from ariax_formers._hook import sitecustomize as sc\n"
        "from ariax_formers.core.patch_manager import PATCH_MANAGER\n"
        "f = sc.install_lazy_hooks(targets={'protenix'}, strict=True, source='launcher_accel')\n"
        "plug = p.get_plugin('protenix')\n"
        "with PATCH_MANAGER.install_guard('protenix'):\n"
        "    f._on_loaded('protenix.model.modules.pairformer')\n"
        "    plug._active = True\n"
        "assert 'protenix' not in f._applied and plug.active is True\n"
    )
    assert proc_ok.returncode == 0, f"stderr:\n{proc_ok.stderr}\nstdout:\n{proc_ok.stdout}"
    proc_miss = _run_py(
        "import ariax_formers.plugins as p\n"
        "from ariax_formers._hook import sitecustomize as sc\n"
        "f = sc.install_lazy_hooks(targets={'protenix'}, strict=True, source='launcher_accel')\n"
        "assert f is not None and p.get_plugin('protenix').active is False\n"
    )
    assert proc_miss.returncode == 2 and "protenix" in proc_miss.stderr


def test_should_skip_candidate_module_and_install_guard_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "should_skip_candidate_module" in afm_plugins.__all__
    monkeypatch.setitem(sys.modules, "w1p1_exp_root", _make_mod("w1p1_exp_root", __ariax_formers_explicit_api__=True))
    assert afm_plugins.should_skip_candidate_module("w1p1_exp_root.sub") is True

    class _ExplicitCls:
        __ariax_formers_explicit_api__ = True

    assert afm_plugins.should_skip_candidate_module("w1p1_other.sub", target_cls=_ExplicitCls) is True
    monkeypatch.setitem(sys.modules, "w1p1_targets_holder", _make_mod("w1p1_targets_holder", __ariax_formers_explicit_api_targets__=("w1p1_target_only",)))
    assert afm_plugins.should_skip_candidate_module("w1p1_target_only.mod") is False
    auto_loc = afm_hook._get_auto_patch_local()
    auto_loc.depth = 1
    try:
        assert afm_plugins.should_skip_candidate_module("w1p1_target_only.mod") is True
        assert afm_plugins.should_skip_candidate_module("w1p1_unrelated.mod") is False
    finally:
        auto_loc.depth = 0

    guard_events: list[tuple[str, Any]] = []

    class _Phase2Plug(afm_plugins.UpstreamPlugin):
        name = "w1p1_p2_plug"
        def patch(self, *, strict: bool = False) -> PatchResult:
            del strict
            with afm_pm.PATCH_MANAGER.install_guard(self.name) as entered:
                guard_events.append(("outer", entered))
                if not entered:
                    return PatchResult(self.name, active=self.active, reason="already_installing")
                with afm_pm.PATCH_MANAGER.install_guard(self.name) as nested:
                    guard_events.append(("nested", nested))
                self._active = True
                self._mark_patch_source()
                guard_events.append(("source", self.patch_source))
                return PatchResult(self.name, active=True, reason="ok")
        def unpatch(self) -> PatchResult:
            self._active = False
            self._clear_patch_source()
            return PatchResult(self.name, active=False)

    p2 = _Phase2Plug()
    finder = afm_hook._AriaxAutoPatchFinder(triggers={"w1p1.trig": [("w1p1_p2_plug", p2)]}, strict=True, source="auto_pth")
    with afm_pm.PATCH_MANAGER.install_guard("w1p1_p2_plug") as held:
        assert held is True
        finder._on_loaded("w1p1.trig")
    assert guard_events == []
    finder._on_loaded("w1p1.trig")
    assert guard_events == [("outer", True), ("nested", False), ("source", "auto_pth")] and p2.patch_source == "auto_pth"
    st = afm_plugins.status_report()
    assert "source" in st["mpnn"] and st["mpnn"]["source"] is None


@pytest.mark.parametrize(
    "snippet",
    [
        "import ariax_formers as afm\nassert afm.disable_autopatch('boltz') == {'suppressed_all': False, 'suppressed_plugins': ['boltz2'], 'unpatched': []}\nassert 'ariax_formers.plugins' not in sys.modules\n",
        "import ariax_formers.af2 as af2\nassert af2.API_VERSION == 1 and isinstance(af2.metal_requested(), bool) and isinstance(af2.tpu_requested({}), bool)\n",
        "import ariax_formers.plugins._patch_helpers\n",
    ],
    ids=["disable_autopatch", "af2_import", "patch_helpers"],
)
def test_zero_heavy_imports_subprocess(snippet: str) -> None:
    proc = _run_py(
        "import importlib.abc, json, sys\nBLOCKED = {'jax', 'jaxlib', 'torch', 'numpy'}\nattempts = []\n"
        "class _Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.split('.', 1)[0] in BLOCKED:\n"
        "            attempts.append(name); raise ModuleNotFoundError(name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n" + snippet
        + "assert not attempts, attempts\nassert not (BLOCKED & set(sys.modules))\nprint(json.dumps({'ok': True}))\n",
        no_site=True,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert json.loads(proc.stdout)["ok"] is True


# ===========================================================================
# 2. Flagship PyTorch plugins precedence, guards, opt-out & ownership
# ===========================================================================


@pytest.mark.parametrize("name", _PRECISION_TORCH)
def test_torch_precision_upgrade_auto_then_explicit_refreshes_instances(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    plugin_mod, mod_name, cls_name, detect_attr, patch_fn, _ = _TORCH_SPECS[name]
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    monkeypatch.setenv("AFM_PRECISION", "fast")
    monkeypatch.setenv("AFM_VERBOSE", "1")
    _register_fake_modules(monkeypatch, _build_mod_tree((mod_name, {cls_name: _mk_stock_cls()})))
    seen: list[tuple[Any, str, bool, str | None]] = []
    _stub_pairformer_runtime(monkeypatch, plugin_mod, name, seen, detect_attr=detect_attr, track_auto_patched=True)
    _install_auto_finder()

    loaded = importlib.import_module(mod_name)
    assert (plugin_mod.PLUGIN.active, plugin_mod.PLUGIN.patch_source, plugin_mod.PLUGIN._precision_mode) == (True, "auto_pth", "fast_mxfp8")
    assert afm_pm.PATCH_MANAGER.get_plugin_source(name) == "auto_pth"
    inst = getattr(loaded, cls_name)()
    assert inst.forward("a") == (name, "fast_mxfp8", True, ("stock", "a")) and afm_pm.get_instance_patch_source(inst, "forward") == "auto_pth"

    assert patch_fn(precision_mode="exact").active is True
    assert (plugin_mod.PLUGIN._precision_mode, plugin_mod.PLUGIN.patch_source) == ("exact", "explicit")
    assert afm_pm.PATCH_MANAGER.get_plugin_source(name) == "explicit" and not afm_pm.is_instance_method_patched(inst, "forward")
    assert f"Upgraded {name} from auto_pth to explicit" in capsys.readouterr().err
    assert inst.forward("b") == (name, "exact", True, ("stock", "b")) and seen[-1] == (inst, "exact", True, "explicit")

    reloaded_cls = _mk_stock_cls()
    monkeypatch.setattr(loaded, cls_name, reloaded_cls)
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        plugin_mod.PLUGIN.patch()
    assert (plugin_mod.PLUGIN._precision_mode, plugin_mod.PLUGIN.patch_source) == ("exact", "explicit")
    reloaded = reloaded_cls()
    assert reloaded.forward("c") == (name, "exact", True, ("stock", "c")) and afm_pm.get_instance_patch_source(reloaded, "forward") == "explicit"


@pytest.mark.parametrize("name", _PRECISION_TORCH)
def test_torch_precision_cold_explicit_and_audit1_later_import(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    plugin_mod, mod_name, cls_name, detect_attr, patch_fn, later_trigger = _TORCH_SPECS[name]
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    monkeypatch.setenv("AFM_PRECISION", "fast")
    assert later_trigger is not None
    _register_fake_modules(monkeypatch, _build_mod_tree((mod_name, {cls_name: _mk_stock_cls()}), (later_trigger, {})))
    seen: list[tuple[Any, str, bool, str | None]] = []
    _stub_pairformer_runtime(monkeypatch, plugin_mod, name, seen, detect_attr=detect_attr, track_auto_patched=True)
    _install_auto_finder()

    assert patch_fn(precision_mode="exact").active is True
    assert (plugin_mod.PLUGIN._precision_mode, plugin_mod.PLUGIN.patch_source) == ("exact", "explicit")
    assert afm_pm.PATCH_MANAGER.get_plugin_source(name) == "explicit"
    with afm_pm.PATCH_MANAGER.install_guard(name) as entered:
        assert entered is True and patch_fn(precision_mode="fast").reason == "already_patched"
        with monkeypatch.context() as disabled:
            disabled.setenv("AFM_NATIVE_TRUNK", "0")
            assert patch_fn().reason == "disabled_by_env"
    assert plugin_mod.PLUGIN._precision_mode == "exact"

    plugin_mod.PLUGIN.unpatch()
    with afm_pm.PATCH_MANAGER.install_guard(name) as entered:
        assert entered is True
        with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
            r_mid = plugin_mod.PLUGIN.patch()
        assert (r_mid.active, r_mid.reason) == (False, "installing")
    assert patch_fn(precision_mode="exact").active is True
    inst = getattr(sys.modules[mod_name], cls_name)()
    assert inst.forward("c") == (name, "exact", True, ("stock", "c")) and afm_pm.get_instance_patch_source(inst, "forward") == "explicit"

    # Audit #1: activate(precision="fast") -> explicit(exact, enable_frozen_bwd=False) -> later trigger import.
    afm.deactivate()
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    _register_fake_modules(monkeypatch, _build_mod_tree((mod_name, {cls_name: _mk_stock_cls()}), (later_trigger, {})))
    afm.activate(precision="fast")
    assert patch_fn(precision_mode="exact", enable_frozen_bwd=False).active is True
    importlib.import_module(later_trigger)
    assert (plugin_mod.PLUGIN._precision_mode, plugin_mod.PLUGIN._enable_frozen_bwd) == ("exact", False)
    assert getattr(sys.modules[mod_name], cls_name)().forward("x") == (name, "exact", False, ("stock", "x"))
    assert seen[-1][1:] == ("exact", False, "explicit")


def test_hf_esmfold_precedence_rescan_and_config_refresh(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    monkeypatch.setenv("AFM_VERBOSE", "1")
    mod_name, trunk_cls = _TORCH_SPECS["hf_esmfold"][1], _mk_stock_cls()
    _register_fake_modules(monkeypatch, _build_mod_tree((mod_name, {"EsmFoldingTrunk": trunk_cls})))
    monkeypatch.setattr(hf_esmfold, "detect_hf_esmfold_trunk", lambda inst: object())
    recorded: list[tuple[bool, str | None]] = []

    def _fake_hf_patch(mod: Any, *, enable_cudagraph: bool = True, **_: Any) -> PatchResult:
        hf_esmfold._ORIGINAL_INST_FORWARDS[mod] = hf_esmfold._capture_orig_forward(mod)
        ok = afm_pm.patch_instance_method(
            mod, "forward",
            lambda orig: (lambda self, x: (recorded.append((enable_cudagraph, afm_pm.get_instance_patch_source(self, "forward"))), ("hf", enable_cudagraph, orig(self, x)))[1]),
            owner_plugin="hf_esmfold",
        )
        return PatchResult("hf_esmfold", active=ok, reason="patched")

    monkeypatch.setattr(hf_esmfold, "patch_module", _fake_hf_patch)
    _install_auto_finder()
    loaded = importlib.import_module(mod_name)
    assert (hf_esmfold.PLUGIN.active, hf_esmfold.PLUGIN.patch_source, hf_esmfold.PLUGIN._enable_cudagraph) == (True, "auto_pth", True)
    inst = loaded.EsmFoldingTrunk()
    assert inst.forward(1) == ("hf", True, ("stock", 1)) and afm_pm.get_instance_patch_source(inst, "forward") == "auto_pth"

    assert hf_esmfold.patch_hf_esmfold(enable_cudagraph=False).active is True
    assert (hf_esmfold.PLUGIN._enable_cudagraph, hf_esmfold.PLUGIN.patch_source) == (False, "explicit")
    assert not afm_pm.is_instance_method_patched(inst, "forward")
    assert "Upgraded hf_esmfold from auto_pth to explicit" in capsys.readouterr().err
    assert inst.forward(2) == ("hf", False, ("stock", 2)) and recorded[-1] == (False, "explicit")

    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        hf_esmfold.PLUGIN.patch(enable_cudagraph=True)
    assert (hf_esmfold.PLUGIN._enable_cudagraph, hf_esmfold.PLUGIN.patch_source) == (False, "explicit")

    afm.deactivate()
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    _register_fake_modules(monkeypatch, _build_mod_tree((mod_name, {"EsmFoldingTrunk": _mk_stock_cls()})))
    afm.activate(precision="fast")
    assert hf_esmfold.patch_hf_esmfold(enable_cudagraph=False).active is True
    importlib.import_module(mod_name)
    assert hf_esmfold.PLUGIN._enable_cudagraph is False

    afm.deactivate()
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_LAUNCHER):
        assert hf_esmfold.patch_hf_esmfold(enable_cudagraph=True).active is True
    inst2 = sys.modules[mod_name].EsmFoldingTrunk()
    assert inst2.forward(1) == ("hf", True, ("stock", 1)) and afm_pm.get_instance_patch_source(inst2, "forward") == "launcher_accel"
    res = hf_esmfold.patch_hf_esmfold(enable_cudagraph=False)
    assert (res.active, res.reason) == (True, "patched") and not afm_pm.is_instance_method_patched(inst2, "forward")
    assert inst2.forward(2) == ("hf", False, ("stock", 2)) and afm_pm.get_instance_patch_source(inst2, "forward") == "explicit"


def test_boltzgen_esmc_provenance_and_audit5_protenix_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    bg_mod, esmc_mod = _TORCH_SPECS["boltzgen"][1], _TORCH_SPECS["esmc"][1]
    _register_fake_modules(monkeypatch, _build_mod_tree((bg_mod, {"PairformerModule": _mk_stock_cls()}), (esmc_mod, {"EsmcTransformerStack": _mk_stock_cls()})))
    _install_auto_finder()
    importlib.import_module(bg_mod)
    importlib.import_module(esmc_mod)
    assert (boltzgen.PLUGIN.patch_source, esmc.PLUGIN.patch_source) == ("auto_pth", "auto_pth")
    boltzgen.patch_boltzgen()
    esmc.patch_esmc()
    assert (boltzgen.PLUGIN.patch_source, esmc.PLUGIN.patch_source) == ("explicit", "explicit")
    assert afm_pm.PATCH_MANAGER.get_plugin_source("boltzgen") == afm_pm.PATCH_MANAGER.get_plugin_source("esmc") == "explicit"

    # Audit #5: launcher -> explicit and explicit -> explicit refresh only lazy instances.
    px_cls = _mk_stock_cls()
    _register_fake_modules(monkeypatch, _build_mod_tree((_TORCH_SPECS["protenix"][1], {"PairformerStack": px_cls})), preload=True)
    _stub_pairformer_runtime(monkeypatch, protenix, "protenix", [], detect_attr="detect_protenix_module")
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_LAUNCHER):
        assert protenix.patch_protenix(precision_mode="fast_mxfp8").active is True
    lazy_inst, direct_inst, conv_inst = px_cls(), px_cls(), px_cls()
    assert lazy_inst.forward("a") == ("protenix", "fast_mxfp8", True, ("stock", "a")) and afm_pm.get_instance_patch_source(lazy_inst, "forward") == "launcher_accel"
    assert protenix.patch_module(direct_inst, precision_mode="fast_mxfp8").active is True and afm_pm.get_instance_patch_source(direct_inst, "forward") == "explicit"
    assert conv_inst.forward("k") == ("protenix", "fast_mxfp8", True, ("stock", "k"))
    assert afm_pm.unpatch_instance_method(conv_inst, "forward", "protenix") is True
    assert afm_pm.patch_instance_method(conv_inst, "forward", lambda orig: (lambda self, x: ("converted", x)), owner_plugin="torch.convert", source="explicit")

    res = protenix.patch_protenix(precision_mode="exact", enable_frozen_bwd=False)
    assert (res.active, res.reason) == (True, "patched") and not afm_pm.is_instance_method_patched(lazy_inst, "forward")
    assert afm_pm.is_instance_method_patched(direct_inst, "forward", owner_plugin="protenix") is True
    assert afm_pm.get_instance_patch_owner(conv_inst, "forward") == "torch.convert"
    assert lazy_inst.forward("b") == ("protenix", "exact", False, ("stock", "b")) and afm_pm.get_instance_patch_source(lazy_inst, "forward") == "explicit"
    res2 = protenix.patch_protenix(precision_mode="fast_mxfp8", enable_frozen_bwd=True)
    assert (res2.active, res2.reason) == (True, "patched") and not afm_pm.is_instance_method_patched(lazy_inst, "forward")
    assert afm_pm.is_instance_method_patched(direct_inst, "forward", owner_plugin="protenix") is True
    assert lazy_inst.forward("c") == ("protenix", "fast_mxfp8", True, ("stock", "c"))


def test_audit2_shared_esmfold_trigger_and_install_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    mod_name = _TORCH_SPECS["hf_esmfold"][1]
    ef2_spy, hf_spy = _SpyPlugin("esmfold2"), _SpyPlugin("hf_esmfold")
    monkeypatch.setitem(afm_plugins._REGISTRY, "esmfold2", ef2_spy)
    monkeypatch.setitem(afm_plugins._REGISTRY, "hf_esmfold", hf_spy)
    finder = _add_finder({mod_name: [("hf_esmfold", hf_spy), ("esmfold2", ef2_spy)]})
    with afm_pm.PATCH_MANAGER.install_guard("hf_esmfold") as entered:
        assert entered is True
        finder._on_loaded(mod_name)
    assert ef2_spy.patch_calls == 0 and (mod_name, "esmfold2") not in finder._applied_triggers
    finder._on_loaded(mod_name)
    assert ef2_spy.patch_calls == 1 and ef2_spy.active is True

    trunk_cls = _mk_stock_cls()
    _register_fake_modules(monkeypatch, _build_mod_tree((mod_name, {"EsmFoldingTrunk": trunk_cls})), preload=True)
    with afm_pm.PATCH_MANAGER.install_guard("hf_esmfold") as entered:
        assert entered is True and esmfold2.patch_esmfold2().active is False
        assert afm_pm.PATCH_MANAGER.get_owner(trunk_cls, "forward") is None
    assert esmfold2.patch_esmfold2().active is True and afm_pm.PATCH_MANAGER.get_owner(trunk_cls, "forward") == "esmfold2"


@pytest.mark.parametrize("name", tuple(_TORCH_SPECS))
def test_torch_unpatch_preserves_custom_and_torch_convert_forwards(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    plugin_mod, mod_name, cls_name, detect_attr, _, _ = _TORCH_SPECS[name]
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    model_cls = _mk_stock_cls()
    _register_fake_modules(monkeypatch, _build_mod_tree((mod_name, {cls_name: model_cls})), preload=True)
    monkeypatch.setattr(plugin_mod, detect_attr, lambda inst: object())
    if name == "esmc":
        monkeypatch.setattr(esmc, "_resolve_esmc_patch_target", lambda mod: mod)

    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        assert plugin_mod.PLUGIN.patch().active is True
    inst_custom = model_cls()
    plugin_mod._ORIGINAL_INST_FORWARDS[inst_custom] = plugin_mod._capture_orig_forward(inst_custom)
    assert afm_pm.patch_instance_method(inst_custom, "forward", lambda orig: (lambda self, x: (name, orig(self, x))), owner_plugin=name)
    if hasattr(plugin_mod, "_AUTO_PATCHED_INSTANCES"):
        plugin_mod._AUTO_PATCHED_INSTANCES.add(inst_custom)
    custom_fn = lambda x: ("custom", x)
    inst_custom.forward = custom_fn
    plugin_mod.unpatch_module(inst_custom)
    assert inst_custom.forward is custom_fn and inst_custom.forward(42) == ("custom", 42)
    plugin_mod._ORIGINAL_INST_FORWARDS[inst_custom] = ("del", None)
    if hasattr(plugin_mod, "_AUTO_PATCHED_INSTANCES"):
        plugin_mod._AUTO_PATCHED_INSTANCES.add(inst_custom)
    plugin_mod.PLUGIN.unpatch()
    assert inst_custom.forward is custom_fn and inst_custom.forward(99) == ("custom", 99)

    if name not in _CONVERT_TRANSFER_TORCH:
        return
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        assert plugin_mod.PLUGIN.patch().active is True
    inst_tc = model_cls()
    plugin_mod._ORIGINAL_INST_FORWARDS[inst_tc] = plugin_mod._capture_orig_forward(inst_tc)
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        assert afm_pm.patch_instance_method(inst_tc, "forward", lambda orig: (lambda self, x: ("plugin_auto", x)), owner_plugin=name)
    with getattr(plugin_mod, "_WS_LOCK", None) or plugin_mod._STATE_LOCK:
        plugin_mod._AUTO_PATCHED_INSTANCES.add(inst_tc)
    assert afm_pm.patch_instance_method(inst_tc, "forward", lambda orig: (lambda self, x: ("torch_convert", orig(self, x))), owner_plugin="torch.convert", source="explicit", allow_autopth_takeover=True)
    for fn, val in ((lambda: plugin_mod.unpatch_module(inst_tc), 5), (plugin_mod.PLUGIN.unpatch, 6)):
        fn()
        assert afm_pm.get_instance_patch_owner(inst_tc, "forward") == "torch.convert"
        assert inst_tc.forward(val) == ("torch_convert", ("stock", val))


def test_audit7_subclass_super_forward_preserves_auto_pth_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    base_cls = _mk_stock_cls()

    class _Fork(base_cls):  # type: ignore[valid-type,misc]
        def forward(self, x: Any) -> Any:
            return super().forward(x)

    _register_fake_modules(monkeypatch, _build_mod_tree((_TORCH_SPECS["protenix"][1], {"PairformerStack": base_cls})), preload=True)
    monkeypatch.setattr(protenix, "detect_protenix_module", lambda inst: types.SimpleNamespace(variant="v1", kind="pairformer", op_flags=0))
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        assert protenix.patch_protenix().active is True
    assert afm_pm.PATCH_MANAGER.get_source(base_cls, "forward") == "auto_pth"
    fork_inst, direct_inst = _Fork(), base_cls()
    assert fork_inst.forward("s") == ("stock", "s") and afm_pm.get_instance_patch_source(fork_inst, "forward") == "auto_pth"
    assert protenix.patch_module(direct_inst).active is True and afm_pm.get_instance_patch_source(direct_inst, "forward") == "explicit"


@pytest.mark.parametrize("case", ["protenix_off", "disco_off", "both_off", "targets_only"])
def test_protenix_and_disco_cross_package_opt_out(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    mods, px_cls, disco_cls = _make_protenix_and_disco_mods()
    if case == "both_off":
        mods["protenix"].__ariax_formers_explicit_api__ = mods["disco"].__ariax_formers_explicit_api__ = True  # type: ignore[attr-defined]
        _register_fake_modules(monkeypatch, mods, preload=True)
        res = protenix.patch_protenix(strict=True)
        assert (res.active, res.reason) == (False, "explicit_api")
        assert afm_pm.PATCH_MANAGER.get_owner(px_cls, "forward") is None and afm_pm.PATCH_MANAGER.get_owner(disco_cls, "forward") is None
        return
    if case == "targets_only":
        _register_fake_modules(monkeypatch, mods)
        monkeypatch.setitem(sys.modules, "w1p2_optout_holder", _make_mod("w1p2_optout_holder", __ariax_formers_explicit_api_targets__=("protenix",)))
        _install_auto_finder()
        importlib.import_module("disco.model.modules.pairformer")
        assert afm_pm.PATCH_MANAGER.get_owner(px_cls, "forward") is None and afm_pm.PATCH_MANAGER.get_owner(disco_cls, "forward") == "protenix"
        assert protenix.patch_protenix(precision_mode="exact").active is True
        assert afm_pm.PATCH_MANAGER.get_owner(px_cls, "forward") == "protenix"
        assert afm_pm.PATCH_MANAGER.get_source(px_cls, "forward") == afm_pm.PATCH_MANAGER.get_source(disco_cls, "forward") == "explicit"
        return
    off_pkg, on_mod, off_cls, on_cls, unseen_mod = (
        ("protenix", "disco.model.modules.pairformer", px_cls, disco_cls, "protenix.model.modules.pairformer")
        if case == "protenix_off"
        else ("disco", "protenix.model.modules.pairformer", disco_cls, px_cls, "disco.model.modules.pairformer")
    )
    mods[off_pkg].__ariax_formers_explicit_api__ = True  # type: ignore[attr-defined]
    _register_fake_modules(monkeypatch, mods)
    _install_auto_finder()
    importlib.import_module(off_pkg)
    importlib.import_module(on_mod)
    assert protenix.PLUGIN.active and afm_pm.PATCH_MANAGER.get_owner(off_cls, "forward") is None
    assert afm_pm.PATCH_MANAGER.get_owner(on_cls, "forward") == "protenix" and unseen_mod not in sys.modules
    if case == "protenix_off":
        assert afm_pm.PATCH_MANAGER.get_owner(mods["protenix.metrics.rmsd"], "weighted_rigid_align") is None
        assert "protenix.metrics.rmsd" not in sys.modules


def test_class_level_post_import_wra_and_inherited_receiver_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AFM_BACKEND", "cuda")

    class _OptedOutDiff:
        __ariax_formers_explicit_api__ = True
        def forward(self, x: Any) -> Any:
            return x

    mods = _build_mod_tree(("boltz.model.modules.transformers", {"DiffusionTransformer": _OptedOutDiff}), ("boltz.model.loss.diffusionv2", {"weighted_rigid_align": lambda *a: a}))
    _register_fake_modules(monkeypatch, mods, preload=True)
    assert boltz2.patch_boltz2(strict=True).active is True and afm_pm.PATCH_MANAGER.get_owner(_OptedOutDiff, "forward") is None
    assert afm_pm.PATCH_MANAGER.get_owner(mods["boltz.model.loss.diffusionv2"], "weighted_rigid_align") == "boltz2"
    boltz2.unpatch_boltz2()
    mods["boltz"].__ariax_formers_explicit_api__ = True  # type: ignore[attr-defined]
    res_opt = boltz2.patch_boltz2(strict=True)
    assert (res_opt.active, res_opt.reason) == (False, "explicit_api")
    assert afm_pm.PATCH_MANAGER.get_owner(mods["boltz.model.loss.diffusionv2"], "weighted_rigid_align") is None

    # Audit #19: post-import wra opt-out & inherited wrapper receiver opt-out.
    boltz2.unpatch_boltz2()
    wra_name = "boltz.model.loss.diffusionv2"
    wra_mods = _build_mod_tree((wra_name, {"weighted_rigid_align": lambda *a: ("wra", a)}))
    _register_fake_modules(
        monkeypatch, wra_mods,
        on_exec={wra_name: lambda m: setattr(m, "__ariax_formers_explicit_api__", 1)},
    )
    assert boltz2.patch_boltz2(strict=False).active is False
    assert sys.modules[wra_name] is wra_mods[wra_name]
    assert wra_mods[wra_name].__ariax_formers_explicit_api__ == 1
    assert afm_pm.PATCH_MANAGER.get_owner(wra_mods[wra_name], "weighted_rigid_align") is None

    base_cls = _mk_stock_cls()

    class _OptOutSub(base_cls):  # type: ignore[valid-type,misc]
        __ariax_formers_explicit_api__ = True

    class _OptOutPkgSub(base_cls):  # type: ignore[valid-type,misc]
        pass

    _OptOutPkgSub.__module__ = "w15_optout_pkg.sub"
    pf_mods = _build_mod_tree((_TORCH_SPECS["protenix"][1], {"PairformerStack": base_cls}), ("w15_optout_pkg.sub", {}))
    pf_mods["w15_optout_pkg"].__ariax_formers_explicit_api__ = True  # type: ignore[attr-defined]
    _register_fake_modules(monkeypatch, pf_mods, preload=True)
    _stub_pairformer_runtime(monkeypatch, protenix, "protenix", [], detect_attr="detect_protenix_module")
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        assert protenix.patch_protenix().active is True
    sub_attr, sub_pkg, base_inst = _OptOutSub(), _OptOutPkgSub(), base_cls()
    assert sub_attr.forward(1) == ("stock", 1) and not afm_pm.is_instance_method_patched(sub_attr, "forward")
    assert sub_pkg.forward(2) == ("stock", 2) and not afm_pm.is_instance_method_patched(sub_pkg, "forward")
    assert base_inst.forward(3) == ("protenix", "exact", True, ("stock", 3)) and afm_pm.is_instance_method_patched(base_inst, "forward", owner_plugin="protenix")


@pytest.mark.parametrize("name,mod_name", [("boltz2", "boltz.model.modules.transformers"), ("openfold3", "openfold3.core.model.layers.diffusion_transformer")])
def test_cls_diff_forward_skips_decline_when_owned_by_torch_convert(monkeypatch: pytest.MonkeyPatch, name: str, mod_name: str) -> None:
    plugin_mod, _, _, _, patch_fn, _ = _TORCH_SPECS[name]
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    diff_cls = _mk_stock_cls()
    _register_fake_modules(monkeypatch, _build_mod_tree((mod_name, {"DiffusionTransformer": diff_cls})), preload=True)
    monkeypatch.setattr(plugin_mod, "detect_diffusion_transformer_module", lambda *a, **k: None)
    assert patch_fn().active is True
    inst = diff_cls()
    assert afm_pm.patch_instance_method(inst, "forward", lambda orig: (lambda self, x: ("tc", x)), owner_plugin="torch.convert", source="explicit")
    afm_contract.reset_dispatch_stats()
    assert diff_cls.forward(inst, 7) == ("stock", 7) and afm_contract.get_dispatch_stats()["declines"] == {}


def test_audit11_esmfold2_stale_orig_and_audit15_hf_esm2_preservation(monkeypatch: pytest.MonkeyPatch) -> None:
    class _DummyTrunk(nn.Module):
        def forward(self, x: Any) -> Any:
            return ("stock", x)

    mod = _DummyTrunk()
    monkeypatch.setattr(esmfold2, "detect_esmfold2_module", lambda m: types.SimpleNamespace(variant="v1", op_flags=0))
    monkeypatch.setattr(esmfold2, "_unwrap_esmfold2_target", lambda m: m)
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        res1 = esmfold2.patch_module(mod)
    assert (res1.active, res1.reason) == (True, "patched_v1")
    assert afm_pm.patch_instance_method(mod, "forward", lambda orig: (lambda self, x: ("converted", x)), owner_plugin="torch.convert", source="explicit", allow_autopth_takeover=True)
    afm_pm.unpatch_instance_method(mod, "forward", "torch.convert")
    assert mod in esmfold2._ORIGINAL_INST_FORWARDS and not afm_pm.is_instance_method_patched(mod, "forward")
    res2 = esmfold2.patch_module(mod)
    assert (res2.active, res2.reason) == (True, "patched_v1") and afm_pm.is_instance_method_patched(mod, "forward", owner_plugin="esmfold2")

    trunk, enc = _mk_stock_cls()(), _mk_stock_cls()()
    hf_esmfold._ORIGINAL_INST_FORWARDS[enc] = hf_esmfold._capture_orig_forward(enc)
    hf_esmfold._ESM2_FAST_PLANS[enc] = object()  # type: ignore[assignment]
    assert afm_pm.patch_instance_method(enc, "forward", lambda orig: (lambda self, x: ("hf_esm2", orig(self, x))), owner_plugin="hf_esm2")
    hf_esmfold._ORIGINAL_INST_FORWARDS[trunk] = hf_esmfold._capture_orig_forward(trunk)
    hf_esmfold._AUTO_PATCHED_INSTANCES.add(trunk)
    assert afm_pm.patch_instance_method(trunk, "forward", lambda orig: (lambda self, x: ("hf_esmfold", orig(self, x))), owner_plugin="hf_esmfold")
    hf_esmfold.unpatch_hf_esmfold()
    assert trunk not in hf_esmfold._ORIGINAL_INST_FORWARDS and not afm_pm.is_instance_method_patched(trunk, "forward")
    assert enc in hf_esmfold._ORIGINAL_INST_FORWARDS and enc in hf_esmfold._ESM2_FAST_PLANS
    assert afm_pm.is_instance_method_patched(enc, "forward", owner_plugin="hf_esm2") and enc.forward(7) == ("hf_esm2", ("stock", 7))


@pytest.mark.parametrize("name", tuple(_TORCH_SPECS))
def test_autopatch_opted_out_instance_stays_stock_while_sibling_autopatches(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    plugin_mod, mod_name, cls_name, detect_attr, _, _ = _TORCH_SPECS[name]
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    model_cls = _mk_stock_cls()
    _register_fake_modules(monkeypatch, _build_mod_tree((mod_name, {cls_name: model_cls})), preload=True)
    monkeypatch.setattr(plugin_mod, detect_attr, lambda inst: object())
    monkeypatch.setattr(plugin_mod, "patch_module", lambda mod, **_: (
        plugin_mod._ORIGINAL_INST_FORWARDS.__setitem__(mod, plugin_mod._capture_orig_forward(mod)),
        PatchResult(name, active=afm_pm.patch_instance_method(mod, "forward", lambda orig: (lambda self, x: (name, orig(self, x))), owner_plugin=name), reason="patched"),
    )[1])
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        assert plugin_mod.PLUGIN.patch().active is True
    assert afm_pm.PATCH_MANAGER.get_source(model_cls, "forward") == "auto_pth"
    model_a, model_b = model_cls(), model_cls()
    afm_pm.mark_instance_autopatch_opted_out(model_b)
    assert model_a.forward(1) == (name, ("stock", 1)) and afm_pm.is_instance_method_patched(model_a, "forward", owner_plugin=name)
    assert model_b.forward(2) == ("stock", 2) and not afm_pm.is_instance_method_patched(model_b, "forward")


def test_boltz2_atom_diffusion_opted_out_and_audit20_replaced_class_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    patch_calls: list[Any] = []

    class _AtomDiff:
        def forward(self, x: Any) -> Any:
            return ("fwd", x)
        def sample(self, x: Any) -> Any:
            return ("sample", x)
        def preconditioned_network_forward(self, x: Any) -> Any:
            return ("precond", x)

    _register_fake_modules(monkeypatch, _build_mod_tree(("boltz.model.modules.diffusionv2", {"AtomDiffusion": _AtomDiff})), preload=True)
    monkeypatch.setattr(boltz2, "patch_atom_diffusion_module", lambda inst, **_: (patch_calls.append(inst) or PatchResult("boltz2", active=False, reason="stub")))
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        assert boltz2.patch_boltz2().active is True
    m_opt, m_ok = _AtomDiff(), _AtomDiff()
    afm_pm.mark_instance_autopatch_opted_out(m_opt)
    assert (m_opt.forward(1), m_opt.sample(2), m_opt.preconditioned_network_forward(3)) == (("fwd", 1), ("sample", 2), ("precond", 3))
    assert patch_calls == [] and m_ok.forward(1) == ("fwd", 1) and patch_calls == [m_ok]

    # Audit #20: replaced class is garbage-collected.
    old_cls = _mk_stock_cls()
    old_ref = weakref.ref(old_cls)
    pf_mod_name = _TORCH_SPECS["protenix"][1]
    pf_mods = _build_mod_tree((pf_mod_name, {"PairformerStack": old_cls}))
    _register_fake_modules(monkeypatch, pf_mods, preload=True)
    assert protenix.patch_protenix().active is True
    pf_mods[pf_mod_name].PairformerStack = _mk_stock_cls()  # type: ignore[attr-defined]
    del old_cls
    gc.collect()
    assert old_ref() is None


# ===========================================================================
# 3. torch.convert model-specific ownership transfer & isolation
# ===========================================================================


@pytest.mark.filterwarnings("ignore:.*frobenius_norm is deprecated:UserWarning")
@pytest.mark.parametrize("warmup_before_convert", [False, True])
def test_convert_coexistence_autopth_and_no_cls_forward_leak(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], warmup_before_convert: bool
) -> None:
    cls_hits: list[Any] = []
    inst_hits: list[Any] = []

    class _PF(_FakePairformer):
        pass

    orig_cls_fwd = _patch_autopth_lazy_cls(_PF, "forward", owner="boltz2", cls_hits=cls_hits, inst_hits=inst_hits)
    model_a, model_b = _PF(2.0).eval(), _PF(2.0).eval()
    s, z = torch.randn(1, 4, 8), torch.randn(1, 4, 4, 8)
    if warmup_before_convert:
        with torch.no_grad():
            model_a(s, z)
            model_b(s, z)
        assert afm_pm.get_instance_patch_source(model_a, "forward") == afm_pm.get_instance_patch_source(model_b, "forward") == "auto_pth"
        cls_hits.clear()
        inst_hits.clear()

    _install_synth_discovery(monkeypatch, arg_style="boltz2_pf")
    verify_hits: list[Any] = []
    orig_call_verify = conv_mod._call_orig_for_verify
    monkeypatch.setattr(conv_mod, "_call_orig_for_verify", lambda st, k, v: (verify_hits.append(st.mod_ref()), orig_call_verify(st, k, v))[1])
    fake_mps_dev = types.SimpleNamespace(type="mps", index=0)

    class _FakeMpsTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor) -> "_FakeMpsTensor":
            return data.as_subclass(cls)
        @property
        def device(self) -> Any:  # type: ignore[override]
            return fake_mps_dev
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return False
        def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            if (dev := kwargs.get("device")) is not None and getattr(dev, "type", None) == "mps":
                base = self.as_subclass(torch.Tensor)
                return _FakeMpsTensor(base.to(dtype=kwargs["dtype"]) if kwargs.get("dtype") is not None else base)
            return super().to(*args, **kwargs)

    from ariax_formers.metal import _mps_dispatch

    dispatch_hits: list[Any] = []
    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setattr(_mps_dispatch, "is_mps_native_available", lambda **_kw: True)
    monkeypatch.setattr(_mps_dispatch, "check_memory_fit", lambda _n: {"fits": True})
    monkeypatch.setattr(_mps_dispatch, "dispatch_converted_module", lambda _d, _k, m, inp, **_kw: (
        dispatch_hits.append(m),
        (_FakeMpsTensor(inp["s"].as_subclass(torch.Tensor) * m.scale), _FakeMpsTensor(inp["z"].as_subclass(torch.Tensor) * m.scale)),
    )[1])

    report = conv_mod.convert(model_b, verify=True, verbose=True)
    err = capsys.readouterr().err
    assert len(report.converted) == 1 and not report.skipped
    assert err.count("[ariax-formers] torch.convert took over auto_pth module") == 1
    assert ("instance" if warmup_before_convert else "class") in err and "boltz2" in err
    assert (afm_pm.get_instance_patch_owner(model_b, "forward"), afm_pm.get_instance_patch_source(model_b, "forward")) == ("torch.convert", "explicit")
    assert afm_pm.get_instance_patch_source(model_a, "forward") == ("auto_pth" if warmup_before_convert else None)
    assert afm_pm.get_instance_patch_owner(model_a, "forward") == ("boltz2" if warmup_before_convert else None)

    with torch.no_grad():
        out_sb, out_zb = model_b(_FakeMpsTensor(s), _FakeMpsTensor(z))
    assert torch.allclose(out_sb.as_subclass(torch.Tensor), s * 2.0) and torch.allclose(out_zb.as_subclass(torch.Tensor), z * 2.0)
    assert dispatch_hits == [model_b] and model_b not in cls_hits and model_b not in inst_hits
    state_b = conv_mod._CONVERT_STATE[model_b]
    assert state_b.get_orig_forward() is not None
    assert state_b.verify_status == "passed" and state_b.saved_orig_forward == ("bound_method", orig_cls_fwd)
    with torch.no_grad():
        v_s, v_z = conv_mod._call_orig_for_verify(state_b, "pairformer", {"s": s, "z": z})
    assert torch.allclose(v_s, s * 2.0) and torch.allclose(v_z, z * 2.0) and verify_hits == [model_b]

    mod_fp32, is_cloned = conv_mod._clone_module_fp32_non_mutating(model_b, state_b.saved_orig_forward)
    assert is_cloned is True
    with torch.no_grad():
        mod_fp32(s, z)
    model_b.train()
    model_b(s, z)
    model_b.eval()
    m_copy = copy.deepcopy(model_b)
    with torch.no_grad():
        m_copy(s, z)
    assert all(m not in cls_hits and m not in inst_hits for m in (model_b, mod_fp32, m_copy))

    with torch.no_grad():
        model_a(s, z)
    assert model_a in (inst_hits if warmup_before_convert else cls_hits) and afm_pm.get_instance_patch_source(model_a, "forward") == "auto_pth"
    assert afm_pm.get_instance_patch_owner(model_a, "forward") == "boltz2"
    assert conv_mod.unconvert(model_b) == 1 and "forward" not in model_b.__dict__
    assert afm_pm.is_instance_autopatch_opted_out(model_b) and not afm_pm.is_instance_autopatch_opted_out(model_a)
    assert len(conv_mod.convert(model_b, verify=True, verbose=False).converted) == 1 and not afm_pm.is_instance_autopatch_opted_out(model_b)
    assert conv_mod.unconvert(model_b) == 1


def test_convert_verbose_notice_and_boltzgen_transfer(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    class _PF(_FakePairformer):
        pass

    cls_hits: list[Any] = []
    _patch_autopth_lazy_cls(_PF, "forward", owner="boltz2", cls_hits=cls_hits, inst_hits=[])
    _install_synth_discovery(monkeypatch)
    m_silent = _PF().eval()
    conv_mod.convert(m_silent, verify=False, verbose=False)
    assert capsys.readouterr().err == "" and conv_mod.unconvert(m_silent) == 1
    monkeypatch.setenv("AFM_VERBOSE", "1")
    m_env = _PF().eval()
    conv_mod.convert(m_env, verify=False, verbose=False)
    assert capsys.readouterr().err.count("[ariax-formers] torch.convert took over auto_pth module") == 1 and conv_mod.unconvert(m_env) == 1

    _install_synth_discovery(monkeypatch, arg_style="bg_miniformer_noseq")
    m_auto, m_exp = _PF().eval(), _PF().eval()
    afm_pm.patch_instance_method(m_exp, "forward", lambda orig: (lambda self, *a, **kw: orig(self, *a, **kw)), owner_plugin="boltz2", source="explicit")
    assert len(conv_mod.convert(m_auto, verify=False).converted) == 1
    assert (afm_pm.get_instance_patch_owner(m_auto, "forward"), afm_pm.get_instance_patch_source(m_auto, "forward")) == ("torch.convert", "explicit")
    m_auto.train()
    m_auto(torch.randn(1, 4, 4, 8))
    assert m_auto not in cls_hits
    rep_exp = conv_mod.convert(m_exp, strict=False, verify=False)
    assert not rep_exp.converted and rep_exp.skipped[0].reason == "patch_ownership_conflict" and afm_pm.get_instance_patch_owner(m_exp, "forward") == "boltz2"
    assert conv_mod.unconvert(m_auto) == 1 and afm_pm.is_instance_autopatch_opted_out(m_auto) is True


@pytest.mark.parametrize("existing_source", ["explicit", "launcher_accel"])
def test_convert_refuses_to_steal_explicit_or_launcher(monkeypatch: pytest.MonkeyPatch, existing_source: str) -> None:
    class _PF(_FakePairformer):
        pass

    model_c = _PF().eval()
    afm_pm.patch_instance_method(model_c, "forward", lambda orig: (lambda self, s, z: orig(self, s, z)), owner_plugin="boltz2", source=existing_source)
    afm_pm.mark_instance_autopatch_opted_out(model_c)
    _install_synth_discovery(monkeypatch)
    rep = conv_mod.convert(model_c, strict=False, verify=False)
    assert not rep.converted and [item.reason for item in rep.skipped] == ["patch_ownership_conflict"]
    assert afm_pm.get_instance_patch_owner(model_c, "forward") == "boltz2"
    assert afm_pm.get_instance_patch_source(model_c, "forward") == existing_source and afm_pm.is_instance_autopatch_opted_out(model_c)
    with pytest.raises(afm_pm.PatchOwnershipError):
        conv_mod.convert(model_c, strict=True, verify=False)
    assert afm_pm.get_instance_patch_owner(model_c, "forward") == "boltz2"

    _patch_autopth_lazy_cls(_PF, "forward", owner="boltz2", cls_hits=[], inst_hits=[], source=existing_source)
    cold = _PF().eval()
    cold_report = conv_mod.convert(cold, strict=False, verify=False)
    assert not cold_report.converted and cold_report.skipped[0].reason == "patch_ownership_conflict"
    with pytest.raises(afm_pm.PatchOwnershipError):
        conv_mod.convert(cold, strict=True, verify=False)
    assert "forward" not in cold.__dict__
    cold(torch.zeros(1), torch.zeros(1))
    assert afm_pm.get_instance_patch_source(cold, "forward") == existing_source


@pytest.mark.parametrize("warmup_inst", [False, True])
def test_convert_parent_atom_diffusion_hoist_takeover_and_explicit_skip(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], warmup_inst: bool
) -> None:
    class _FakeDiffTx(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        def forward(self, a: torch.Tensor) -> torch.Tensor:
            return a * self.scale

    class _BaseAtomDiffusion(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.diff_tx = _FakeDiffTx()
        def forward(self, a: torch.Tensor) -> torch.Tensor:
            return self.diff_tx(a)
        def sample(self, a: torch.Tensor) -> torch.Tensor:
            return self.forward(a)

    class _SubAtomDiffusion(_BaseAtomDiffusion):
        pass

    class _FullModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.atom_diff = _SubAtomDiffusion()

    cls_fwd, inst_fwd, cls_smp, inst_smp = [], [], [], []
    _patch_autopth_lazy_cls(_BaseAtomDiffusion, "forward", owner="boltz2", cls_hits=cls_fwd, inst_hits=inst_fwd)
    _patch_autopth_lazy_cls(_BaseAtomDiffusion, "sample", owner="boltz2", cls_hits=cls_smp, inst_hits=inst_smp)
    _install_synth_discovery(monkeypatch, target_attr="atom_diff.diff_tx", family="diffusion_transformer", arg_style="diffusion", require_attr=True)

    model_a, model_b, x = _FullModel().eval(), _FullModel().eval(), torch.randn(1, 4, 8)
    if warmup_inst:
        with torch.no_grad():
            model_a.atom_diff.sample(x)
            model_b.atom_diff.sample(x)
        for lst in (cls_fwd, inst_fwd, cls_smp, inst_smp):
            lst.clear()

    assert len(conv_mod.convert(model_b, verify=False, verbose=True).converted) == 1
    assert capsys.readouterr().err.count("[ariax-formers] torch.convert took over auto_pth module atom_diff") == 1
    for attr in ("forward", "sample"):
        assert (afm_pm.get_instance_patch_owner(model_b.atom_diff, attr), afm_pm.get_instance_patch_source(model_b.atom_diff, attr)) == ("torch.convert.hoist", "explicit")
        assert afm_pm.get_instance_patch_source(model_a.atom_diff, attr) == ("auto_pth" if warmup_inst else None)
        assert afm_pm.get_instance_patch_owner(model_a.atom_diff, attr) == ("boltz2" if warmup_inst else None)
    with torch.no_grad():
        assert torch.allclose(model_b.atom_diff.sample(x), x)
        model_a.atom_diff.sample(x)
    assert all(model_b.atom_diff not in lst for lst in (cls_fwd, inst_fwd, cls_smp, inst_smp))
    assert model_a.atom_diff in (inst_smp if warmup_inst else cls_smp) and model_a.atom_diff in (inst_fwd if warmup_inst else cls_fwd)

    assert conv_mod.unconvert(model_b) == 2
    assert afm_pm.is_instance_autopatch_opted_out(model_b.atom_diff) and not afm_pm.is_instance_autopatch_opted_out(model_a.atom_diff)
    conv_mod.convert(model_b, verify=False)
    assert not afm_pm.is_instance_autopatch_opted_out(model_b.atom_diff)
    conv_mod.unconvert(model_b)

    afm_pm.PATCH_MANAGER.unpatch_plugin("boltz2")
    _patch_autopth_lazy_cls(_BaseAtomDiffusion, "forward", owner="boltz2", cls_hits=[], inst_hits=[], source="explicit", install_inst_on_first=False)
    m_exp = _FullModel().eval()
    conv_mod.convert(m_exp, verify=False)
    assert afm_pm.get_instance_patch_owner(m_exp.atom_diff, "forward") is None and afm_pm.get_instance_patch_owner(m_exp.atom_diff, "sample") is None
    conv_mod.unconvert(m_exp)


def test_convert_capture_true_orig_forward_variants() -> None:
    class _M(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    def _custom_bound(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    m1, m2 = _M(), _M()
    m1.forward = types.MethodType(_custom_bound, m1)  # type: ignore[method-assign]
    afm_pm.patch_instance_method(m1, "forward", lambda orig: orig, owner_plugin="boltz2", source="auto_pth")
    fwd1, saved1 = conv_mod._capture_true_orig_forward(m1)
    assert saved1 == ("bound_method", _custom_bound) and torch.equal(fwd1(torch.zeros(2)), torch.ones(2))

    custom_fn = lambda x: x + 2.0
    m2.forward = custom_fn  # type: ignore[method-assign]
    afm_pm.patch_instance_method(m2, "forward", lambda orig: (lambda _s, x: orig(x)), owner_plugin="boltz2", source="auto_pth")
    fwd2, saved2 = conv_mod._capture_true_orig_forward(m2)
    assert saved2 == ("attr", custom_fn) and torch.equal(fwd2(torch.zeros(2)), torch.full((2,), 2.0))

    class _MStatic(nn.Module):
        @staticmethod
        def forward(x: torch.Tensor) -> torch.Tensor:
            return x + 3.0

    class _MClass(nn.Module):
        @classmethod
        def forward(cls, x: torch.Tensor) -> torch.Tensor:
            del cls
            return x + 4.0

    orig_static, orig_class = _MStatic.__dict__["forward"].__func__, _MClass.__dict__["forward"].__func__
    _patch_autopth_lazy_cls(_MStatic, "forward", owner="boltz2", cls_hits=[], inst_hits=[], install_inst_on_first=False)
    _patch_autopth_lazy_cls(_MClass, "forward", owner="boltz2", cls_hits=[], inst_hits=[], install_inst_on_first=False)
    fwds, saveds = conv_mod._capture_true_orig_forward(_MStatic())
    fwdc, savedc = conv_mod._capture_true_orig_forward(_MClass())
    assert saveds == ("attr", orig_static) and torch.equal(fwds(torch.zeros(2)), torch.full((2,), 3.0))
    assert savedc[0] == "attr" and getattr(savedc[1], "__func__", None) is orig_class and torch.equal(fwdc(torch.zeros(2)), torch.full((2,), 4.0))


@pytest.mark.parametrize("plugin_source", ["explicit", "launcher_accel"])
def test_audit8_opendde_delegated_convert_and_external_conflict(monkeypatch: pytest.MonkeyPatch, plugin_source: str) -> None:
    cls_hits: list[Any] = []

    class PairformerStack(_FakePairformer):
        def __init__(self) -> None:
            super().__init__(2.0)
        def forward(self, s: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
            cls_hits.append(self)
            return s * self.scale, z * self.scale

    monkeypatch.setitem(sys.modules, "opendde.model.modules.pairformer", _make_mod("opendde.model.modules.pairformer", PairformerStack=PairformerStack))
    monkeypatch.setattr(opendde_plugin, "check_plugin_backend_eligibility", lambda *_a, **_kw: None)
    _install_synth_discovery(monkeypatch)
    with afm_pm.patch_source_scope(plugin_source):
        assert opendde_plugin.patch_opendde(strict=True).active is True
    assert afm_pm.PATCH_MANAGER.get_owner(PairformerStack, "forward") == "opendde"
    assert afm_pm.PATCH_MANAGER.get_source(PairformerStack, "forward") == plugin_source

    inst, ext_inst, s, z = PairformerStack().eval(), PairformerStack().eval(), torch.ones(1, 2, 8), torch.ones(1, 2, 2, 8)
    with torch.no_grad():
        os_, oz_ = inst(s, z)
    assert torch.allclose(os_, s * 2.0) and torch.allclose(oz_, z * 2.0) and inst in conv_mod._CONVERT_STATE
    assert afm_pm.get_instance_patch_owner(inst, "forward") == "torch.convert" and cls_hits == [inst]

    rep_ext = conv_mod.convert(ext_inst, strict=False, verify=False)
    assert not rep_ext.converted and rep_ext.skipped[0].reason == "patch_ownership_conflict" and ext_inst not in conv_mod._CONVERT_STATE
    with pytest.raises(afm_pm.PatchOwnershipError):
        conv_mod.convert(ext_inst, strict=True, verify=False)

    cls_hits.clear()
    assert conv_mod._CONVERT_STATE[inst].saved_orig_forward[0] == "bound_method"
    inst.train()
    with torch.no_grad():
        os2, oz2 = inst(s, z)
    assert torch.allclose(os2, s * 2.0) and torch.allclose(oz2, z * 2.0) and cls_hits == [inst]
    assert opendde_plugin.unpatch_opendde().active is False and inst not in conv_mod._CONVERT_STATE

    class _BoltzOwned(_FakePairformer):
        pass

    afm_pm.PATCH_MANAGER.patch_attr(_BoltzOwned, "forward", _BoltzOwned.forward, owner_plugin="boltz2", source="explicit")
    b_inst = _BoltzOwned().eval()
    denied = conv_mod.convert(b_inst, strict=False, verify=False)
    assert not denied.converted and [item.reason for item in denied.skipped] == ["patch_ownership_conflict"]
    assert b_inst not in conv_mod._CONVERT_STATE
    with pytest.raises(afm_pm.PatchOwnershipError):
        conv_mod.convert(b_inst, strict=True, verify=False)
    assert not conv_mod._is_delegated_from_owning_plugin("") and not conv_mod._is_delegated_from_owning_plugin("opendde")
    ns: dict[str, Any] = {"__name__": "ariax_formers.plugins.opendde", "conv_mod": conv_mod}
    exec("def _call(owner):\n    return conv_mod._is_delegated_from_owning_plugin(owner)\n", ns)
    assert ns["_call"]("opendde") is True and ns["_call"]("boltz2") is False


def test_audit9_clone_strips_child_bound_instance_patches_and_class_wrappers() -> None:
    live_hits, cls_hits, bound_owners = [], [], []

    class _ScaleChild(nn.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(val, dtype=torch.bfloat16), requires_grad=False)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.scale
        def sample(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.scale

    class _ClsChild(_ScaleChild):
        pass

    class _BoundChild(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bias = nn.Parameter(torch.tensor(5.0, dtype=torch.bfloat16), requires_grad=False)
            self.forward = types.MethodType(lambda sm, x: (bound_owners.append(sm), x + sm.bias)[1], self)  # type: ignore[method-assign]

    class _InstChild(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _Parent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.warm_child, self.cls_child, self.bound_child, self.inst_child = _ScaleChild(2.0), _ClsChild(3.0), _BoundChild(), _InstChild()
            self.inst_child.__dict__["forward"] = lambda x: x + 7.0
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.inst_child(self.bound_child(self.cls_child(self.warm_child(x))))
        def sample(self, x: torch.Tensor) -> torch.Tensor:
            return self.warm_child.sample(x)

    orig_cls_fwd = _ScaleChild.forward
    afm_pm.PATCH_MANAGER.patch_attr(_ClsChild, "forward", lambda self, x: (cls_hits.append(type(self).__name__), orig_cls_fwd(self, x) + 100.0)[1], owner_plugin="boltz2", source="auto_pth")
    parent = _Parent().eval()
    for target, attr, tag, owner, src, add, pass_self in (
        (parent.warm_child, "forward", "warm_fwd", "boltzgen", "auto_pth", 1000.0, True),
        (parent.warm_child, "sample", "warm_sample", "boltzgen", "auto_pth", 2000.0, True),
        (parent.bound_child, "forward", "bound_fwd", "boltzgen", "auto_pth", 3000.0, True),
        (parent.inst_child, "forward", "inst_fwd", "boltzgen", "auto_pth", 4000.0, False),
        (parent, "sample", "root_sample", "torch.convert.hoist", "explicit", 5000.0, True),
    ):
        afm_pm.patch_instance_method(target, attr, lambda orig, t=tag, a=add, ps=pass_self: (lambda self, x: (live_hits.append(t), (orig(self, x) if ps else orig(x)) + a)[1]), owner_plugin=owner, source=src)

    _, saved = conv_mod._capture_true_orig_forward(parent)
    clone, is_cloned = conv_mod._clone_module_fp32_non_mutating(parent, saved)
    assert is_cloned is True
    for sub in clone.modules():
        assert not any(isinstance(v, afm_pm._BoundInstancePatch) for v in sub.__dict__.values())
    assert (clone.warm_child.scale.dtype, clone.cls_child.scale.dtype, clone.bound_child.bias.dtype) == (torch.float32,) * 3
    assert parent.warm_child.scale.dtype == torch.bfloat16
    assert isinstance(parent.warm_child.__dict__["forward"], afm_pm._BoundInstancePatch) and isinstance(parent.__dict__["sample"], afm_pm._BoundInstancePatch)

    with torch.no_grad():
        parent.warm_child.scale.fill_(99.0)
        x = torch.tensor([1.0], dtype=torch.float32)
        assert torch.allclose(clone(x), torch.tensor([18.0])) and torch.allclose(clone.sample(x), torch.tensor([3.0]))
    assert live_hits == [] and cls_hits == [] and bound_owners == [clone.bound_child]


def test_audit12_unconvert_and_revert_opt_out_with_and_without_class_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    class _SWAChild(_FakePairformer):
        pass

    class _AtomDiffusion(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = _SWAChild()
        def forward(self, s: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.trunk(s, z)

    _install_synth_discovery(monkeypatch, target_attr="trunk", family="diffusion_transformer")
    parent = _AtomDiffusion().eval()
    assert afm_pm.PATCH_MANAGER.get_owner(_SWAChild, "forward") is None and afm_pm.PATCH_MANAGER.get_owner(_AtomDiffusion, "forward") is None
    assert len(conv_mod.convert(parent, verify=False).converted) == 1 and parent in conv_mod._PARENT_HOIST_STATE
    assert conv_mod.unconvert(parent) == 2 and afm_pm.is_instance_autopatch_opted_out(parent.trunk) and afm_pm.is_instance_autopatch_opted_out(parent)
    assert len(conv_mod.convert(parent, verify=False).converted) == 1
    assert not afm_pm.is_instance_autopatch_opted_out(parent.trunk) and not afm_pm.is_instance_autopatch_opted_out(parent)
    conv_mod._revert_state(conv_mod._CONVERT_STATE[parent.trunk], "verify_failed", {"reason": "verify_failed"})
    assert afm_pm.is_instance_autopatch_opted_out(parent.trunk) is True
    assert len(conv_mod.convert(parent, verify=False).converted) == 1 and not afm_pm.is_instance_autopatch_opted_out(parent.trunk)
    conv_mod.unconvert(parent)

    _patch_autopth_lazy_cls(_SWAChild, "forward", owner="boltz2", cls_hits=[], inst_hits=[])
    wrapped = _SWAChild().eval()
    conv_mod.convert(wrapped, verify=True)
    conv_mod._revert_state(conv_mod._CONVERT_STATE[wrapped], "numerical_mismatch", {"verify_mode": "direct"})
    assert afm_pm.get_instance_patch_owner(wrapped, "forward") is None and afm_pm.is_instance_autopatch_opted_out(wrapped) is True


# ===========================================================================
# 4. AF2 / JAX early yield, stack rebuild, provenance & cross-package opt-out
# ===========================================================================


def test_af2_read_only_probes_do_not_suppress_autopatch() -> None:
    finder = afm_hook.install_lazy_hooks(default_auto=True, source="auto_pth")
    assert finder is not None and finder._source == "auto_pth" and importlib.util.find_spec("ariax_formers.af2") is not None
    assert af2.API_VERSION == 1 and isinstance(af2.metal_requested(), bool) and isinstance(af2.tpu_requested({}), bool) and af2.Af2ModelBindings is not None
    assert all(not afm_hook.is_autopatch_suppressed(n) for n in (*AF2_FAMILY, "mpnn", "boltz2", "esmc"))


@pytest.mark.parametrize("entry_point", ["create_runtime", "prepare_host_slabs", "prepare_pair_step_host_slabs", "slab_trace_scope", "getattr_try_run"])
def test_af2_tier1_entrypoints_suppress_only_auto_pth_af2(monkeypatch: pytest.MonkeyPatch, entry_point: str) -> None:
    _clear_prefixes(monkeypatch, "alphafold", "mber", "colabfold", "colabdesign", "bindcraft")
    evo_cls = _mk_evo_cls()
    orig_evo = evo_cls.__call__
    _install_fake_mod(monkeypatch, "alphafold.model.modules_multimer", EvoformerIteration=evo_cls)
    mpnn_spy, boltz_spy = _SpyPlugin("mpnn"), _SpyPlugin("boltz2")
    monkeypatch.setitem(afm_plugins._REGISTRY, "mpnn", mpnn_spy)
    monkeypatch.setitem(afm_plugins._REGISTRY, "boltz2", boltz_spy)
    with afm_pm.patch_source_scope("auto_pth"):
        mpnn_spy.patch()
        boltz_spy.patch()
    finder = _add_finder({"alphafold.model.modules_multimer": [("alphafold2", af2_plugin.PLUGIN)], "protein_mpnn_utils": [("mpnn", mpnn_spy)], "boltz.model.modules.trunkv2": [("boltz2", boltz_spy)]})
    finder._on_loaded("alphafold.model.modules_multimer")
    assert af2_plugin.PLUGIN.active and af2_plugin.PLUGIN.patch_source == "auto_pth" and evo_cls.__call__ is not orig_evo

    if entry_point == "create_runtime":
        assert af2.create_runtime(reference=True).backend is None
    elif entry_point == "prepare_host_slabs":
        assert af2.prepare_host_slabs({}) == (False, None, None, None)
    elif entry_point == "prepare_pair_step_host_slabs":
        monkeypatch.setattr(af2_common, "get_or_pack_pair_step_slabs", lambda *a, **kw: "stub")
        assert af2.prepare_pair_step_host_slabs({}) == "stub"
    elif entry_point == "slab_trace_scope":
        with af2.slab_trace_scope(None) as scoped:
            assert scoped is None
    else:
        fake_trunk = _make_mod("ariax_formers.jax.trunk_ops", try_run_native_evoformer_stack=object())
        monkeypatch.setitem(sys.modules, "ariax_formers.jax.trunk_ops", fake_trunk)
        af2.__dict__.pop("try_run_native_evoformer_stack", None)
        ns = {"__name__": "ariax_formers.plugins._internal", "af2": af2}
        exec("native = af2.try_run_native_evoformer_stack", ns)
        assert ns["native"] is fake_trunk.try_run_native_evoformer_stack and af2_plugin.PLUGIN.active
        assert af2.try_run_native_evoformer_stack is fake_trunk.try_run_native_evoformer_stack

    assert all(afm_hook.is_autopatch_suppressed(n) for n in AF2_FAMILY)
    assert not af2_plugin.PLUGIN.active and af2_plugin.PLUGIN.patch_source is None and evo_cls.__call__ is orig_evo
    assert "alphafold2" not in finder._applied and ("alphafold.model.modules_multimer", "alphafold2") not in finder._applied_triggers
    assert all(not afm_hook.is_autopatch_suppressed(s.name) and s.active and s.patch_source == "auto_pth" for s in (mpnn_spy, boltz_spy))


def test_af2_yield_preserves_launcher_explicit_and_ignores_internal_callers(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_prefixes(monkeypatch, "alphafold", "colabfold", "colabdesign", "bindcraft")
    _install_fake_mod(monkeypatch, "alphafold.model.modules_multimer", EvoformerIteration=_mk_evo_cls())
    f_launch = afm_hook.install_lazy_hooks(targets={"alphafold2"}, source="launcher_accel")
    assert f_launch is not None
    f_launch._on_loaded("alphafold.model.modules_multimer")
    assert af2_plugin.PLUGIN.active and af2_plugin.PLUGIN.patch_source == "launcher_accel"
    af2.create_runtime(reference=True)
    assert af2_plugin.PLUGIN.active and af2_plugin.PLUGIN.patch_source == "launcher_accel"
    af2_plugin.PLUGIN.unpatch()
    f_launch._applied.clear()
    f_launch._applied_triggers.clear()
    f_launch._on_loaded("alphafold.model.modules_multimer")
    assert af2_plugin.PLUGIN.active and af2_plugin.PLUGIN.patch_source == "launcher_accel"

    af2_plugin.PLUGIN.unpatch()
    afm_hook.reset_autopatch_suppression()
    with afm_pm.patch_source_scope("explicit"):
        assert af2_plugin.PLUGIN.patch().active is True
    af2.create_runtime(reference=True)
    assert af2_plugin.PLUGIN.active and af2_plugin.PLUGIN.patch_source == "explicit"

    af2_plugin.PLUGIN.unpatch()
    afm_hook.remove_lazy_hooks()
    afm_hook.reset_autopatch_suppression()
    assert afm_hook.install_lazy_hooks(default_auto=True, source="auto_pth") is not None
    exec("af2.create_runtime(reference=True)\naf2.prepare_host_slabs({})\nwith af2.slab_trace_scope(None):\n    pass\n", {"__name__": "ariax_formers.plugins._fake_internal", "af2": af2})
    assert all(not afm_hook.is_autopatch_suppressed(n) for n in AF2_FAMILY)
    auto_loc = afm_hook._get_auto_patch_local()
    auto_loc.depth = 1
    try:
        af2.create_runtime(reference=True)
    finally:
        auto_loc.depth = 0
    assert all(not afm_hook.is_autopatch_suppressed(n) for n in AF2_FAMILY)

    top_calls: list[tuple[Any, bool, str]] = []
    monkeypatch.setitem(sys.modules, "sitecustomize", _make_mod("sitecustomize", _THIS_FILE=afm_hook._THIS_FILE, is_auto_patch_active=lambda: False, suppress_autopatch=lambda targets=None, *, unpatch=True, reason="": top_calls.append((targets, unpatch, reason))))
    af2.create_runtime(reference=True)
    assert top_calls == [(("af2",), True, "af2.create_runtime")] and all(afm_hook.is_autopatch_suppressed(n) for n in AF2_FAMILY)


def test_audit4_and_audit13_af2_teardown_and_stack_rebuild() -> None:
    class _Target:
        def __call__(self, x):
            return ("orig", x)

    orig_fn, log, ext = _Target.__call__, [], lambda self, x: ("pipeline", x)
    p = _DummyAf2Plugin("dummy_top")
    assert p._patch_method(_Target, "__call__", _make_counting_factory("p", log), symbol="t.__call__", strict=False)
    p._active = True
    _Target.__call__ = ext  # type: ignore[method-assign]
    p.unpatch()
    assert _Target.__call__ is ext

    p2 = _DummyAf2Plugin("dummy_fb")
    assert p2._patch_method(_Target, "__call__", _make_counting_factory("p2", log), symbol="t.__call__", strict=False)
    af2_common._SHARED_SYMBOL_STACKS.pop((id(_Target), "__call__"), None)
    _Target.__call__ = ext  # type: ignore[method-assign]
    p2.unpatch()
    assert _Target.__call__ is ext

    class _RM:
        def apply(self, x):
            return x
        def apply_fn(self, x):
            return x

    inst, inst2 = _RM(), _RM()
    orig1, w1, w_fn, ext_apply = (lambda x: x), (lambda x: x), (lambda x: x), (lambda x: ("ext", x))
    inst.apply, inst.apply_fn = w1, w_fn  # type: ignore[method-assign]
    af2_common._record_run_model_instance_attr(inst, "rm_plug", "apply", True, orig1, w1)
    af2_common._record_run_model_instance_attr(inst, "rm_plug", "apply_fn", True, orig1, w_fn)
    inst.apply = ext_apply  # type: ignore[method-assign]
    del inst.__dict__["apply_fn"]
    af2_common.restore_run_model_instances("rm_plug")
    assert inst.__dict__["apply"] is ext_apply and "apply_fn" not in inst.__dict__
    orig2, w2 = (lambda x: ("orig2", x)), (lambda x: ("w2", x))
    inst2.apply = w2  # type: ignore[method-assign]
    af2_common._record_run_model_instance_attr(inst2, "rm_plug2", "apply", True, orig2, w2)
    af2_common.restore_run_model_instances("rm_plug2")
    assert inst2.__dict__["apply"] is orig2

    _Target.__call__ = orig_fn  # type: ignore[method-assign]
    auto_p, exp_p = _DummyAf2Plugin("auto_lower"), _DummyAf2Plugin("exp_upper")
    assert auto_p._patch_method(_Target, "__call__", _make_counting_factory("auto", log), symbol="t.__call__", strict=False)
    assert exp_p._patch_method(_Target, "__call__", _make_counting_factory("exp", log), symbol="t.__call__", strict=False)
    t_inst = _Target()
    assert t_inst(1) == ("exp", ("auto", ("orig", 1))) and log == ["exp", "auto"]
    log.clear()
    auto_p.unpatch()
    assert t_inst(2) == ("exp", ("orig", 2)) and log == ["exp"]
    exp_p.unpatch()
    assert _Target.__call__ is orig_fn and t_inst(3) == ("orig", 3)

    auto_p2, exp_p2 = _DummyAf2Plugin("auto_lower2"), _DummyAf2Plugin("exp_upper2")
    assert auto_p2._patch_method(_Target, "__call__", _make_counting_factory("auto2", log), symbol="t.__call__", strict=False)
    assert exp_p2._patch_method(_Target, "__call__", _make_counting_factory("exp2", log), symbol="t.__call__", strict=False)
    _Target.__call__ = ext  # type: ignore[method-assign]
    auto_p2.unpatch()
    assert _Target.__call__ is ext
    exp_p2.unpatch()
    assert _Target.__call__ is ext


def test_audit14_explicit_reuse_promotes_auto_pth_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = _SpyPlugin("spy_gen", target_cls=_mk_stock_cls())
    monkeypatch.setitem(afm_plugins._REGISTRY, "spy_gen", spy)
    with afm_pm.patch_source_scope("auto_pth"):
        assert afm_plugins.patch_target("spy_gen").active is True
    assert spy.patch_source == afm_pm.PATCH_MANAGER.get_plugin_source("spy_gen") == "auto_pth"
    assert afm_plugins.patch_target("spy_gen").active is True
    assert spy.patch_source == afm_pm.PATCH_MANAGER.get_plugin_source("spy_gen") == "explicit"

    _clear_prefixes(monkeypatch, "alphafold", "mber", "colabfold")
    _install_fake_mod(monkeypatch, "alphafold.model.modules_multimer", EvoformerIteration=_mk_evo_cls())
    with afm_pm.patch_source_scope("auto_pth"):
        assert af2_plugin.PLUGIN.patch().active is True
    assert af2_plugin.PLUGIN.patch_source == "auto_pth"
    monkeypatch.setattr(af2_plugin.PLUGIN, "_colabfold_active", lambda: True)
    res_exp = af2_plugin.PLUGIN.patch()
    assert (res_exp.active, res_exp.reason, af2_plugin.PLUGIN.patch_source) == (True, "already_patched", "explicit")


def test_af2_cross_package_and_sibling_opt_outs_and_audit17(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_prefixes(monkeypatch, "alphafold", "mber", "colabfold", "colabdesign", "custom_design", "src")
    af_evo, mber_evo = _mk_evo_cls("af"), _mk_evo_cls("mber")

    class _Reexport:
        __module__ = "alphafold.model.modules_multimer"
        def __call__(self, x: Any) -> Any:
            return x

    orig_af, orig_mber, orig_re = af_evo.__call__, mber_evo.__call__, _Reexport.__call__
    _install_fake_mod(monkeypatch, "alphafold.model.modules_multimer", EvoformerIteration=af_evo)
    _install_fake_mod(monkeypatch, "mber.models.alphafold.model.modules_multimer", EvoformerIteration=mber_evo, AlphaFoldIteration=_Reexport)

    sys.modules["alphafold"].__ariax_formers_explicit_api__ = 1  # type: ignore[attr-defined]
    res_a = af2_plugin.PLUGIN.patch(strict=True)
    assert res_a.active and af_evo.__call__ is orig_af and mber_evo.__call__ is not orig_mber and _Reexport.__call__ is orig_re
    assert all(not s.startswith("alphafold.") for s in res_a.patched_symbols) and any(s.startswith("mber.") for s in res_a.patched_symbols)
    af2_plugin.PLUGIN.unpatch()

    sys.modules["alphafold"].__ariax_formers_explicit_api__ = 0  # type: ignore[attr-defined]
    sys.modules["mber"].__ariax_formers_explicit_api__ = 1  # type: ignore[attr-defined]
    res_b = af2_plugin.PLUGIN.patch(strict=True)
    assert res_b.active and mber_evo.__call__ is orig_mber and af_evo.__call__ is not orig_af
    assert all(not s.startswith("mber.") for s in res_b.patched_symbols) and any(s.startswith("alphafold.") for s in res_b.patched_symbols)
    af2_plugin.PLUGIN.unpatch()

    sys.modules["alphafold"].__ariax_formers_explicit_api__ = 1  # type: ignore[attr-defined]
    res_c = af2_plugin.PLUGIN.patch(strict=True)
    assert (res_c.active, res_c.reason) == (False, "explicit_api") and af_evo.__call__ is orig_af and mber_evo.__call__ is orig_mber

    _clear_prefixes(monkeypatch, "alphafold", "mber", "colabfold", "colabdesign", "custom_design")

    class _MkCustom:
        def _get_model(self, cfg):
            return ("orig_custom", cfg)

    orig_custom = _MkCustom._get_model
    _install_fake_mod(monkeypatch, "colabdesign")
    _install_fake_mod(monkeypatch, "custom_design.colabdesign.af.model", mk_custom_af_model=_MkCustom)
    sys.modules["custom_design"].__ariax_formers_explicit_api__ = 1  # type: ignore[attr-defined]
    res_cd = cd_plugin.PLUGIN.patch(strict=True)
    assert (res_cd.active, res_cd.reason) == (False, "explicit_api") and _MkCustom._get_model is orig_custom

    _install_fake_mod(monkeypatch, "colabfold")
    af_mod = _install_fake_mod(monkeypatch, "alphafold.model.modules_multimer", EvoformerIteration=_mk_evo_cls())
    orig_af_e = af_mod.EvoformerIteration.__call__
    sys.modules["alphafold"].__ariax_formers_explicit_api__ = 1  # type: ignore[attr-defined]
    res_cf = cf_plugin.PLUGIN.patch(strict=True)
    assert (res_cf.active, res_cf.reason) == (False, "explicit_api") and af_mod.EvoformerIteration.__call__ is orig_af_e

    _clear_prefixes(monkeypatch, "colabdesign", "custom_design", "colabfold", "alphafold")
    _install_fake_mod(monkeypatch, "custom_design.colabdesign.af.model", mk_custom_af_model=_MkCustom)
    _install_fake_mod(monkeypatch, "opt_holder_cd", __ariax_formers_explicit_api_targets__=("colabdesign",))
    finder = _add_finder({"custom_design.colabdesign.af.model": [("colabdesign", cd_plugin.PLUGIN)]})
    finder._on_loaded("custom_design.colabdesign.af.model")
    assert cd_plugin.PLUGIN.active is True and _MkCustom._get_model is not orig_custom
    cd_plugin.PLUGIN.unpatch()
    assert _MkCustom._get_model is orig_custom

    _install_fake_mod(monkeypatch, "alphafold.model.modules_multimer", EvoformerIteration=_mk_evo_cls())
    res_cf_miss = cf_plugin.PLUGIN.patch(strict=False)
    assert (res_cf_miss.active, res_cf_miss.reason) == (False, "package_not_installed")


def test_af2_recursive_pth_protection_for_explicit_bindcraft2_and_alphafold2(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_prefixes(monkeypatch, "bindcraft", "alphafold", "mber", "colabfold")
    hook_calls: list[str] = []
    bc_root = _make_mod("bindcraft", pkg=True)
    bc_sub = _make_mod("bindcraft.af.alphafold.model.modules_multimer", EvoformerIteration=_mk_evo_cls("bc"))
    af_root = _make_mod("alphafold", pkg=True)
    af_sub = _make_mod("alphafold.model.modules_multimer", EvoformerIteration=_mk_evo_cls("af"))
    finder = _add_finder({"bindcraft.af.alphafold.model.modules_multimer": [("bindcraft2", bc2_plugin.PLUGIN)], "alphafold.model.modules_multimer": [("alphafold2", af2_plugin.PLUGIN)]}, strict=True)
    real_import, real_find_spec = importlib.import_module, importlib.util.find_spec

    def _fake_find_spec(name: str, package: str | None = None):
        return types.SimpleNamespace(name="alphafold") if name == "alphafold" else (None if name in ("mber", "colabfold") else real_find_spec(name, package))

    def _fake_import(name: str, package: str | None = None):
        if name == "bindcraft":
            sys.modules["bindcraft"], sys.modules["bindcraft.af"], sys.modules["bindcraft.af.alphafold.model.modules_multimer"] = bc_root, _make_mod("bindcraft.af"), bc_sub
            hook_calls.append("bindcraft_hook")
            finder._on_loaded("bindcraft.af.alphafold.model.modules_multimer")
            return bc_root
        if name == "alphafold.model.modules_multimer":
            sys.modules["alphafold"], sys.modules["alphafold.model.modules_multimer"] = af_root, af_sub
            hook_calls.append("alphafold_hook")
            finder._on_loaded("alphafold.model.modules_multimer")
            return af_sub
        if name.startswith(("bindcraft.", "alphafold.", "mber.")):
            raise ModuleNotFoundError(name)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    assert afm.patch_bindcraft2(strict=True).active is True
    assert bc2_plugin.PLUGIN.patch_source == "explicit" and "bindcraft_hook" in hook_calls and "bindcraft2" not in finder._applied
    with afm_pm.PATCH_MANAGER.install_guard("alphafold2") as entered:
        assert entered is True
        reent = af2_plugin.PLUGIN.patch(strict=True)
        assert (reent.active, reent.reason) == (False, "installing")
    assert afm.patch_alphafold2(strict=True).active is True
    assert af2_plugin.PLUGIN.patch_source == "explicit" and "alphafold_hook" in hook_calls and "alphafold2" not in finder._applied


# ===========================================================================
# 5. Wave 3-A surgical autopatch polish regressions
# ===========================================================================


def test_w3_functools_wraps_decorator_preserved_on_fallback_restore() -> None:
    from ariax_formers.plugins._patch_helpers import can_fallback_restore_forward

    mod = _mk_stock_cls()()
    boltz2._ORIGINAL_INST_FORWARDS[mod] = boltz2._capture_orig_forward(mod)
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        assert afm_pm.patch_instance_method(
            mod, "forward", lambda orig: (lambda self, x: ("boltz2", orig(self, x))), owner_plugin="boltz2"
        )
    live_fwd = mod.forward

    @functools.wraps(live_fwd)
    def _pipeline_wrapped(x: Any) -> Any:
        return ("pipeline", live_fwd(x))

    assert getattr(_pipeline_wrapped, "_afm_owner_plugin", None) == "boltz2"
    mod.forward = _pipeline_wrapped
    assert can_fallback_restore_forward(mod, "boltz2") is False
    boltz2.unpatch_module(mod)
    assert mod.forward is _pipeline_wrapped and mod.forward(5) == ("pipeline", ("boltz2", ("stock", 5)))
    afm.disable_autopatch("boltz2")
    assert mod.forward is _pipeline_wrapped


@pytest.mark.parametrize("with_middle_wrapper", [False, True])
def test_w3_af2_interleaved_pipeline_method_preserved_on_unpatch(with_middle_wrapper: bool) -> None:
    class _RunModel:
        def predict(self, x: Any) -> Any:
            return ("orig", x)

    log: list[str] = []
    auto_p, exp_p = _DummyAf2Plugin("w3_af2_auto"), _DummyAf2Plugin("w3_cf_exp")
    assert auto_p._patch_method(_RunModel, "predict", _make_counting_factory("auto", log), symbol="rm.predict", strict=False)
    middle = _DummyAf2Plugin("w3_af2_middle")
    if with_middle_wrapper:
        assert middle._patch_method(_RunModel, "predict", _make_counting_factory("middle", log), symbol="rm.predict", strict=False)
    pipeline_fn = lambda self, x: ("pipeline", x)
    _RunModel.predict = pipeline_fn  # type: ignore[method-assign]
    assert exp_p._patch_method(_RunModel, "predict", _make_counting_factory("exp", log), symbol="rm.predict", strict=False)
    auto_p.unpatch()
    assert _RunModel().predict(1) == ("exp", ("pipeline", 1)) and log == ["exp"]
    exp_p.unpatch()
    middle.unpatch()
    assert _RunModel.predict is pipeline_fn and _RunModel().predict(2) == ("pipeline", 2)


def test_w3_clone_rebinds_deepcopied_child_method() -> None:
    class _Child(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                self.lin.weight.copy_(torch.eye(2))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    class _Miniformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.child = _Child()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.child(x)

    hits: list[Any] = []
    parent = _Miniformer().eval()
    orig_cls_fwd = _Child.forward
    parent.child.forward = types.MethodType(lambda sm, x: (hits.append(sm), orig_cls_fwd(sm, x))[1], parent.child)  # type: ignore[method-assign]
    assert afm_pm.patch_instance_method(
        parent.child, "forward", lambda orig: (lambda self, x: orig(self, x)), owner_plugin="boltzgen", source="auto_pth"
    )
    dc = copy.deepcopy(parent).to(dtype=torch.bfloat16).eval()
    assert isinstance(dc.child.__dict__["forward"], types.MethodType) and dc.child.__dict__["forward"].__self__ is dc.child
    _, saved = conv_mod._capture_true_orig_forward(dc)
    clone, is_cloned = conv_mod._clone_module_fp32_non_mutating(dc, saved)
    assert is_cloned is True and clone.child.__dict__["forward"].__self__ is clone.child
    assert dc.child.lin.weight.dtype == torch.bfloat16 and clone.child.lin.weight.dtype == torch.float32
    hits.clear()
    with torch.no_grad():
        out = clone(torch.ones(1, 2, dtype=torch.float32))
    assert out.dtype == torch.float32 and torch.allclose(out, torch.ones(1, 2)) and hits == [clone.child]


def test_w3_convert_raw_biohub_diffusion_sample_count() -> None:

    class _RawBiohubDiff(nn.Module):
        def forward(self, a, s_cond, z_bias, mask=None, beta=0.0, num_diffusion_samples=1):
            return ("biohub_orig", a.shape[0], num_diffusion_samples)

    raw_mod = _RawBiohubDiff().eval()
    arch = conv_mod.ArchitectureDescriptor(
        family="diffusion_transformer",
        dialect="biohub_esmfold2",
        model_kind=int(ModelKind.BOLTZ2) if hasattr(ModelKind, "BOLTZ2") else 0,
        n_blocks=1, C_z=4, C_s=4, C_s_cond=4, H_s=1, H_tri=1, D_tri=4,
    ).with_fingerprint()
    desc = conv_mod.ConvertedModuleDescriptor(
        path="", module_type="_RawBiohubDiff", arch=arch, eligible=True,
        status="eligible", reason="ok", detector="synthetic", meta_fx_verified=True,
        resolve_source="synthetic",
    )
    orig_tok = conv_mod._capture_true_orig_forward(raw_mod)[1]
    orig_fn = raw_mod.forward
    state = conv_mod._ConvertedModuleState(
        path="",
        mod_ref=weakref.ref(raw_mod),
        saved_orig_forward=orig_tok,
        orig_forward_ref=lambda: orig_fn,
        desc=desc,
        extractor=lambda m: {},
        arg_style="diffusion",
        slab_op_flags=0,
        cache=None,  # type: ignore[arg-type]
        report_ref=None,
        verify=False,
        enable_frozen_bwd=False,
        vram_tape_budget_gb="auto",
        compile_glue=False,
        verbose=False,
        orig_sig=importlib.import_module("inspect").signature(raw_mod.forward),
    )
    assert conv_mod._install_wrapper(state) is True
    with torch.no_grad():
        res_default = raw_mod(torch.zeros(2, 2, 4), torch.zeros(1, 2, 4), torch.zeros(1, 2, 2, 4))
        assert res_default == ("biohub_orig", 2, 1) and state.last_fallback_reason == "num_diffusion_samples_mismatch"
        res_bad = raw_mod(torch.zeros(4, 2, 4), torch.zeros(1, 2, 4), torch.zeros(1, 2, 2, 4), num_diffusion_samples=2)
        assert res_bad == ("biohub_orig", 4, 2) and state.last_fallback_reason == "num_diffusion_samples_mismatch"
        res_ok = raw_mod(torch.zeros(2, 2, 4), torch.zeros(1, 2, 4), torch.zeros(1, 2, 2, 4), num_diffusion_samples=2)
        assert res_ok == ("biohub_orig", 2, 2) and state.last_fallback_reason != "num_diffusion_samples_mismatch"


def test_w3_opendde_promotion_and_optout_not_reclaimed(monkeypatch: pytest.MonkeyPatch) -> None:
    class PairformerStack(_FakePairformer):
        def __init__(self) -> None:
            super().__init__(3.0)

        def forward(self, s: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
            return s * self.scale, z * self.scale

    monkeypatch.setitem(sys.modules, "opendde.model.modules.pairformer", _make_mod("opendde.model.modules.pairformer", PairformerStack=PairformerStack))
    monkeypatch.setattr(opendde_plugin, "check_plugin_backend_eligibility", lambda *_a, **_kw: None)
    _install_synth_discovery(monkeypatch)
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        assert opendde_plugin.PLUGIN.patch(strict=True).active is True
    assert opendde_plugin.PLUGIN.patch_source == "auto_pth"
    unconv_inst = PairformerStack().eval()
    afm_pm.mark_instance_autopatch_opted_out(unconv_inst)
    with torch.no_grad():
        os_, oz_ = unconv_inst(torch.ones(1, 2, 8), torch.ones(1, 2, 2, 8))
    assert torch.allclose(os_, torch.full((1, 2, 8), 3.0)) and torch.allclose(oz_, torch.full((1, 2, 2, 8), 3.0))
    assert unconv_inst not in opendde_plugin._SEEN_INSTANCES and unconv_inst not in opendde_plugin._CONVERTED_INSTANCES

    assert afm.patch_opendde(strict=True).active is True
    assert opendde_plugin.PLUGIN.patch_source == "explicit"
    assert afm_pm.PATCH_MANAGER.get_source(PairformerStack, "forward") == "explicit"
    afm.disable_autopatch("opendde")
    assert opendde_plugin.PLUGIN.active is True and afm_pm.PATCH_MANAGER.get_owner(PairformerStack, "forward") == "opendde"
    assert opendde_plugin.unpatch_opendde().active is False and opendde_plugin.PLUGIN.patch_source is None


def test_w3_hf_esmfold_direct_patch_module_survives_disable_autopatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    mod_name, trunk_cls = _TORCH_SPECS["hf_esmfold"][1], _mk_stock_cls()
    _register_fake_modules(monkeypatch, _build_mod_tree((mod_name, {"EsmFoldingTrunk": trunk_cls})), preload=True)
    monkeypatch.setattr(hf_esmfold, "detect_hf_esmfold_trunk", lambda inst: object())
    monkeypatch.setattr(hf_esmfold, "_patch_block", lambda blk, **_: PatchResult("hf_esmfold", active=True, reason="patched_block", patched_symbols=("blk.forward",)))

    exp_trunk = trunk_cls()
    exp_trunk.blocks = []
    assert hf_esmfold.patch_module(exp_trunk).active is True
    assert afm_pm.get_instance_patch_source(exp_trunk, "forward") == "explicit"
    assert exp_trunk not in hf_esmfold._AUTO_PATCHED_INSTANCES

    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        assert hf_esmfold.PLUGIN.patch().active is True
    auto_trunk = trunk_cls()
    auto_trunk.blocks = []
    monkeypatch.setattr(
        hf_esmfold,
        "patch_module",
        lambda mod, **_: (
            hf_esmfold._ORIGINAL_INST_FORWARDS.__setitem__(mod, hf_esmfold._capture_orig_forward(mod)),
            PatchResult("hf_esmfold", active=afm_pm.patch_instance_method(mod, "forward", lambda orig: (lambda self, x: ("auto", orig(self, x))), owner_plugin="hf_esmfold"), reason="patched"),
        )[1],
    )
    assert auto_trunk.forward(1) == ("auto", ("stock", 1))
    assert auto_trunk in hf_esmfold._AUTO_PATCHED_INSTANCES and afm_pm.get_instance_patch_source(auto_trunk, "forward") == "auto_pth"

    afm.disable_autopatch("hf_esmfold")
    assert hf_esmfold.PLUGIN.active is False
    assert not afm_pm.is_instance_method_patched(auto_trunk, "forward")
    assert afm_pm.is_instance_method_patched(exp_trunk, "forward", owner_plugin="hf_esmfold")
    assert afm_pm.get_instance_patch_source(exp_trunk, "forward") == "explicit"


@pytest.mark.parametrize("name", ["protenix", "boltz2"])
def test_w3_warm_autopth_direct_patch_module_promotes_to_explicit(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv("AFM_BACKEND", "cuda")

    class _FakePF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.ones(1), requires_grad=False)

        def forward(self, x: Any) -> Any:
            return ("stock", x)

    plugin, mod_name, cls_name, detect_attr, _, _ = _TORCH_SPECS[name]
    _register_fake_modules(monkeypatch, _build_mod_tree((mod_name, {cls_name: _FakePF})), preload=True)
    real_patch_module = plugin.patch_module
    _stub_pairformer_runtime(monkeypatch, plugin, name, [], detect_attr=detect_attr, track_auto_patched=True)
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        assert plugin.PLUGIN.patch().active is True
    inst = _FakePF()
    assert inst.forward(1) == (name, "exact", True, ("stock", 1))
    assert afm_pm.get_instance_patch_source(inst, "forward") == "auto_pth" and inst in plugin._AUTO_PATCHED_INSTANCES

    monkeypatch.setattr(plugin, "patch_module", real_patch_module)
    monkeypatch.setattr(
        plugin,
        detect_attr,
        lambda m: types.SimpleNamespace(variant="v1", kind="pairformer", op_flags=0),
    )
    res = plugin.patch_module(inst, precision_mode="comp_storage")
    assert res.active is True and inst not in plugin._AUTO_PATCHED_INSTANCES
    assert afm_pm.get_instance_patch_source(inst, "forward") == "explicit"

    _install_synth_discovery(monkeypatch)
    conv_rep = conv_mod.convert(inst, strict=False, verify=False)
    assert not conv_rep.converted and conv_rep.skipped[0].reason == "patch_ownership_conflict"
    afm.disable_autopatch(name)
    assert afm_pm.is_instance_method_patched(inst, "forward", owner_plugin=name)
    assert afm_pm.get_instance_patch_source(inst, "forward") == "explicit"


def test_w3_strict_launcher_credits_cold_explicit_patch_target_before_unpatch() -> None:
    proc = _run_py(
        "import sys, types\n"
        "import ariax_formers.plugins as p\n"
        "from ariax_formers._hook import sitecustomize as sc\n"
        "f = sc.install_lazy_hooks(targets={'protenix'}, strict=True, source='launcher_accel')\n"
        "plug = p.get_plugin('protenix')\n"
        "plug.patch = lambda *, strict=False, **kw: (setattr(plug, '_active', True), p.PatchResult('protenix', active=True, reason='patched'))[1]\n"
        "plug.unpatch = lambda: (setattr(plug, '_active', False), p.PatchResult('protenix', active=False, reason='unpatched'))[1]\n"
        "assert p.patch_target('protenix').active is True\n"
        "assert 'protenix' in f._applied\n"
        "assert p.unpatch_target('protenix').active is False\n"
        "assert plug.active is False and 'protenix' in f._applied\n"
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_w3_inherited_subclass_host_explicit_api_targets_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AFM_BACKEND", "cuda")
    base_cls = _mk_stock_cls()

    class _HostSub(base_cls):  # type: ignore[valid-type,misc]
        pass

    _HostSub.__module__ = "w3_host_pkg.sub"
    mods = _build_mod_tree((_TORCH_SPECS["protenix"][1], {"PairformerStack": base_cls}), ("w3_host_pkg.sub", {}))
    _register_fake_modules(monkeypatch, mods, preload=True)
    monkeypatch.setitem(sys.modules, "w3_host_holder", _make_mod("w3_host_holder", __ariax_formers_explicit_api_targets__=("w3_host_pkg",)))
    _stub_pairformer_runtime(monkeypatch, protenix, "protenix", [], detect_attr="detect_protenix_module")
    with afm_pm.patch_source_scope(afm_pm.PATCH_SOURCE_AUTO_PTH):
        assert protenix.patch_protenix().active is True
    assert afm_hook.is_auto_patch_active() is False
    sub_inst, base_inst = _HostSub(), base_cls()
    assert sub_inst.forward(1) == ("stock", 1) and not afm_pm.is_instance_method_patched(sub_inst, "forward")
    assert base_inst.forward(2) == ("protenix", "exact", True, ("stock", 2)) and afm_pm.is_instance_method_patched(base_inst, "forward", owner_plugin="protenix")
