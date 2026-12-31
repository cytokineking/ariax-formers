# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Track H1 tests: CallContract, PatchManager, hook protocol, Metal bootstrap, and CLI --strict."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import gc
import importlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any
import weakref

import pytest

import ariax_formers as afm
from ariax_formers import cli
from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import backends as afm_backends
from ariax_formers.core import contract as afm_contract
from ariax_formers.core import patch_manager as afm_pm

PYTHON_DIR = str(Path(afm.__file__).resolve().parent.parent)


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in (
        "AFM_DISABLE",
        "AFM_BACKEND",
        "AFM_PRECISION",
        "AFM_VERBOSE",
        "AFM_VERIFY",
        "AFM_FORCE_OVERRIDE",
        "AFM_AUTO_PATCH",
        "AFM_AUTO_PATCH_STRICT",
        "JAX_PLATFORMS",
    ):
        env.pop(k, None)
    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p]
    if PYTHON_DIR not in parts:
        parts.insert(0, PYTHON_DIR)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    if extra:
        env.update(extra)
    return env


@pytest.fixture(autouse=True)
def _reset_h1_state(monkeypatch):
    for k in (
        "AFM_DISABLE",
        "AFM_BACKEND",
        "AFM_PRECISION",
        "AFM_VERBOSE",
        "AFM_VERIFY",
        "AFM_FORCE_OVERRIDE",
        "AFM_AUTO_PATCH",
        "AFM_AUTO_PATCH_STRICT",
    ):
        monkeypatch.delenv(k, raising=False)
    afm_contract.reset_dispatch_stats()
    afm_backends.reset_backend_caches()
    afm_hook.remove_lazy_hooks()
    yield
    afm_contract.reset_dispatch_stats()
    afm_backends.reset_backend_caches()
    afm_hook.remove_lazy_hooks()


# ---------------------------------------------------------------------------
# Zero heavy imports invariant
# ---------------------------------------------------------------------------


def test_h1_modules_zero_heavy_imports():
    code = (
        "import importlib.abc, json, sys\n"
        "BLOCKED = {'jax', 'jaxlib', 'torch', 'numpy'}\n"
        "attempts = []\n"
        "class _Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.split('.', 1)[0] in BLOCKED:\n"
        "            attempts.append(name); raise ModuleNotFoundError(name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "import ariax_formers, ariax_formers.core.contract, ariax_formers.core.patch_manager, "
        "ariax_formers.core.backends, ariax_formers.cli, ariax_formers._hook.sitecustomize\n"
        "assert not attempts, attempts\n"
        "assert not (BLOCKED & set(sys.modules))\n"
        "print(json.dumps({'ok': True}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert json.loads(proc.stdout)["ok"] is True


# ---------------------------------------------------------------------------
# CallContract, strict binding, tracer/bool guards, verify_output_structure
# ---------------------------------------------------------------------------


class _ExplodingBoolTensor:
    shape = (2, 2)
    dtype = "float32"
    device = "cpu"

    def __bool__(self):
        raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")

    def __eq__(self, other):
        raise RuntimeError("Tensor __eq__ must not be called by contract matching")


class _FakeNumpyBool:
    ndim = 0
    shape = ()

    def __init__(self, v: bool) -> None:
        self._v = bool(v)

    def __bool__(self) -> bool:
        return self._v


_FakeNumpyBool.__name__ = "bool_"
_FakeNumpyBool.__module__ = "numpy"


class _FakeDuckTracer:
    def __bool__(self):
        raise RuntimeError("TracerBoolConversionError")


_FakeDuckTracer.__name__ = "DynamicJaxprTracer"
_FakeDuckTracer.__module__ = "jax._src.interpreters.partial_eval"


def test_static_bool_and_jax_tracer_guards(monkeypatch):
    assert afm_contract.static_bool_or_none(True) is True
    assert afm_contract.static_bool_or_none(False) is False
    assert afm_contract.static_bool_or_none(_FakeNumpyBool(True)) is True
    assert afm_contract.static_bool_or_none(_FakeNumpyBool(False)) is False
    assert afm_contract.static_bool_or_none(0) is None
    assert afm_contract.static_bool_or_none(1) is None
    assert afm_contract.static_bool_or_none(None) is None
    assert afm_contract.static_bool_or_none(_ExplodingBoolTensor()) is None
    assert afm_contract.static_bool_or_none(_FakeDuckTracer()) is None
    assert afm_contract.is_jax_tracer(_FakeDuckTracer()) is True
    assert afm_contract.is_jax_tracer(False) is False

    # Also detects isinstance(val, jax.core.Tracer) when jax is already loaded.
    class _BaseTracer:
        pass

    class _Sub(_BaseTracer):
        pass

    fake_jax = types.ModuleType("jax")
    fake_jax.core = types.SimpleNamespace(Tracer=_BaseTracer)
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    assert afm_contract.is_jax_tracer(_Sub()) is True


def test_call_contract_bind_strict_cases():
    contract = afm_contract.CallContract(
        name="af2_triattn",
        accepted_params={
            "s": ("s", "si", "act"),
            "seq_mask": ("single_mask", "si_mask", "seq_mask", "mask"),
        },
        noop_params={"chunk_size": afm_contract.any_value, "inplace_safe": afm_contract.one_of(False, True)},
        default_only_params={
            "is_training": False,
            "return_updated_act": False,
            "pre_delta": None,
            "fused_gate_post_op": None,
            "kv_perm": None,
            "multiplicity": 1,
            "_mask_trans": True,
        },
        allow_unknown_kwargs=False,
    )

    class _TC2TriAttn:
        def __call__(self, act, mask, kv_perm=None, is_training=False, **kwargs):
            return (act, mask, kv_perm, is_training, kwargs)

    inst = _TC2TriAttn()
    fn = _TC2TriAttn.__call__

    # Happy path with positional args and alias mapping.
    bound = afm_contract.bind_strict(fn, inst, ("A", "M"), {}, contract=contract)
    assert bound is not None
    assert bound.values == {"s": "A", "seq_mask": "M"}
    assert bound.explicit_names == frozenset({"act", "mask"})

    # TC2 kv_perm passed positionally at args[2] MUST decline!
    b_kv, r_kv = afm_contract.bind_strict_reason(fn, inst, ("A", "M", [1, 0]), {}, contract=contract)
    assert b_kv is None and r_kv == "non_default_param:kv_perm"

    # Traced bool in is_training MUST decline cleanly without raising TracerBoolConversionError!
    b_tr, r_tr = afm_contract.bind_strict_reason(
        fn, inst, ("A", "M"), {"is_training": _FakeDuckTracer()}, contract=contract
    )
    assert b_tr is None and r_tr == "non_default_param:is_training"

    # Exploding tensor passed for default_only param (via **kwargs) MUST decline cleanly!
    b_ten, r_ten = afm_contract.bind_strict_reason(
        fn, inst, ("A", "M"), {"pre_delta": _ExplodingBoolTensor()}, contract=contract
    )
    assert b_ten is None and r_ten == "non_default_kwarg:pre_delta"

    # bool True must NOT match multiplicity=1 (and 0 must NOT match is_training=False).
    assert afm_contract.bind_strict(fn, inst, ("A", "M"), {"is_training": 0}, contract=contract) is None
    assert afm_contract.bind_strict(fn, inst, ("A", "M"), {"multiplicity": True}, contract=contract) is None

    # Pass-through **kwargs rejection vs known noop kwarg acceptance.
    b_uk, r_uk = afm_contract.bind_strict_reason(
        fn, inst, ("A", "M"), {"mystery_flag": 1}, contract=contract
    )
    assert b_uk is None and r_uk == "unknown_kwarg:mystery_flag"

    b_ok_kw = afm_contract.bind_strict(
        fn, inst, ("A", "M"), {"chunk_size": 32, "inplace_safe": True}, contract=contract
    )
    assert b_ok_kw is not None
    assert b_ok_kw.noop_values == {"chunk_size": 32, "inplace_safe": True}

    # Extra positional args (*varargs) MUST decline.
    def _varargs_fn(self, act, mask, *extra):
        return (act, mask, extra)

    b_va, r_va = afm_contract.bind_strict_reason(
        _varargs_fn, inst, ("A", "M", "EXTRA"), {}, contract=contract
    )
    assert b_va is None and r_va == "extra_varargs:extra"

    # Unknown upstream param with non-inert default (True) MUST decline even when omitted!
    def _fork_non_inert(self, act, mask, enable_rope=True):
        return (act, mask, enable_rope)

    b_ni, r_ni = afm_contract.bind_strict_reason(
        _fork_non_inert, inst, ("A", "M"), {}, contract=contract
    )
    assert b_ni is None and r_ni == "unknown_param_non_inert_default:enable_rope"

    # Unknown upstream param with inert default (None / False) is OK when defaulted, declined if overridden!
    def _fork_inert(self, act, mask, extra_hook=None, debug_mode=False):
        return (act, mask, extra_hook, debug_mode)

    assert afm_contract.bind_strict(_fork_inert, inst, ("A", "M"), {}, contract=contract) is not None
    assert afm_contract.bind_strict(_fork_inert, inst, ("A", "M"), {"extra_hook": object()}, contract=contract) is None
    assert afm_contract.bind_strict(_fork_inert, inst, ("A", "M"), {"debug_mode": True}, contract=contract) is None

    # max_positional enforced.
    c_max = afm_contract.CallContract(name="max2", accepted_params={"s": ("act",)}, max_positional=1)
    assert afm_contract.bind_strict(_TC2TriAttn.__call__, inst, ("A", "M"), {}, contract=c_max) is None

    # allow_unknown_kwargs=True captures extra kwargs instead of declining.
    c_allow = afm_contract.CallContract(
        name="allow_kw",
        accepted_params={"s": ("act",), "seq_mask": ("mask",)},
        allow_unknown_kwargs=True,
    )
    b_allow = afm_contract.bind_strict(fn, inst, ("A", "M"), {"custom": 99}, contract=c_allow)
    assert b_allow is not None and b_allow.extra_kwargs == {"custom": 99}

    # Duplicate explicit aliases decline.
    b_dup, r_dup = afm_contract.bind_strict_reason(
        fn, inst, ("A", "M"), {"s": "A2"}, contract=contract
    )
    assert b_dup is None and r_dup == "duplicate_alias:s"

    # Non-weakrefable C builtin and uninspectable callable both fail closed cleanly.
    b_bi, _ = afm_contract.bind_strict_reason(dict.get, None, ({}, "k"), {}, contract=contract)
    assert b_bi is None

    b_un, r_un = afm_contract.bind_strict_reason(int, None, ("1",), {}, contract=contract)
    assert b_un is None and r_un == "signature_unavailable"


def test_verify_output_structure_and_dispatch_stats(monkeypatch):
    class _TorchLike:
        def __init__(self, shape, dtype="float32", device="cuda:0"):
            self.shape = shape
            self.dtype = dtype
            self.device = device

    class _JaxLike:
        def __init__(self, shape, dtype="bfloat16", dev="metal:0"):
            self.shape = shape
            self.dtype = dtype
            self._dev = dev

        def device(self):
            return self._dev

    @dataclass
    class _Out:
        x: Any
        aux: Any = None

    t1 = _TorchLike((2, 4))
    t2 = _TorchLike((2, 4))
    assert afm_contract.verify_output_structure(t1, t2) == (True, "ok")
    assert afm_contract.verify_output_structure((t1, "aux"), t1)[0] is False
    assert afm_contract.verify_output_structure((t1,), [t1])[0] is False
    assert afm_contract.verify_output_structure({"a": t1}, {"b": t1})[0] is False
    assert afm_contract.verify_output_structure(t1, _TorchLike((2, 5)))[0] is False
    assert afm_contract.verify_output_structure(t1, _TorchLike((2, 4), dtype="bfloat16"))[0] is False
    assert afm_contract.verify_output_structure(t1, _TorchLike((2, 4), device="cpu"))[0] is False
    assert afm_contract.verify_output_structure(_JaxLike((3,)), _JaxLike((3,))) == (True, "ok")
    assert afm_contract.verify_output_structure(_JaxLike((3,)), _JaxLike((3,), dev="cpu"))[0] is False
    assert afm_contract.verify_output_structure(_Out(t1, None), _Out(t2, None)) == (True, "ok")
    assert afm_contract.verify_output_structure(_Out(t1, None), _Out(t2, "extra"))[0] is False

    afm_contract.record_dispatch("boltz2", "pairformer", "cuda")
    afm_contract.record_dispatch("boltz2", "pairformer", "cuda")
    afm_contract.record_decline("boltz2", "pairformer", "non_default_param:kv_perm")
    stats = afm_contract.get_dispatch_stats()
    assert stats["total_dispatches"] == 2
    assert stats["total_declines"] == 1
    assert stats["dispatches"]["boltz2:pairformer:cuda"] == 2
    assert stats["declines"]["boltz2:pairformer:non_default_param:kv_perm"] == 1
    assert stats["by_plugin"]["boltz2"]["total_dispatches"] == 2

    assert afm_backends.verify_enabled() is False
    assert afm_contract.verify_enabled() is False
    monkeypatch.setenv("AFM_VERIFY", "1")
    assert afm_backends.verify_enabled() is True
    assert afm_contract.verify_enabled() is True

    assert afm_backends.host_native_accel_detected("custom_pkg", "metal") == (False, "none")
    monkeypatch.setenv("AFM_FORCE_OVERRIDE", "1")
    assert afm_backends.force_override_enabled() is True
    assert afm_backends.host_native_accel_detected("custom_pkg", "metal") == (False, "force_override")


# ---------------------------------------------------------------------------
# PatchManager & deepcopy/GC-safe instance patching
# ---------------------------------------------------------------------------


def test_patch_instance_method_deepcopy_and_gc_safety():
    class _ToyModule:
        def __init__(self, weight: float, bind_self: bool = False) -> None:
            self.weight = weight
            if bind_self:
                self.forward = self._custom_forward

        def _custom_forward(self, x: float) -> float:
            return x * self.weight + 100.0

        def forward(self, x: float) -> float:
            return x * self.weight

    class _UnhashableModule(_ToyModule):
        __hash__ = None  # type: ignore[assignment]

    try:
        # 1. Inherited class method: deepcopy runs copy's OWN weights, original stays patched.
        m1 = _ToyModule(weight=2.0)
        assert afm_pm.patch_instance_method(
            m1,
            "forward",
            lambda orig: (lambda self, x: ("patched", orig(self, x))),
            owner_plugin="demo_a",
        ) is True
        # Idempotent for same owner.
        assert afm_pm.patch_instance_method(
            m1,
            "forward",
            lambda orig: (lambda self, x: ("second", orig(self, x))),
            owner_plugin="demo_a",
        ) is False
        # Ownership collision raises in strict mode.
        with pytest.raises(afm_pm.PatchOwnershipError):
            afm_pm.patch_instance_method(
                m1,
                "forward",
                lambda orig: orig,
                owner_plugin="demo_b",
            )
        assert list(inspect.signature(m1.forward).parameters) == ["x"]
        assert m1.forward(3.0) == ("patched", 6.0)

        m_copy = copy.deepcopy(m1)
        m_copy.weight = 10.0
        # Copy MUST run stock forward with m_copy's OWN weight (NOT m1's weight=2.0)!
        assert m_copy.forward(3.0) == 30.0
        # Original MUST remain patched with weight=2.0.
        assert m1.forward(3.0) == ("patched", 6.0)

        # 2. Bound self method: deepcopy also rebinds cleanly to copy!
        m_bound = _ToyModule(weight=3.0, bind_self=True)
        assert afm_pm.patch_instance_method(
            m_bound,
            "forward",
            lambda orig: (lambda self, x: ("bound_patched", orig(self, x))),
            owner_plugin="demo_a",
        ) is True
        assert m_bound.forward(2.0) == ("bound_patched", 106.0)
        mb_copy = copy.deepcopy(m_bound)
        mb_copy.weight = 7.0
        assert mb_copy.forward(2.0) == 114.0

        # 3. Unhashable module: unpatch restores verbatim; external override is not clobbered.
        m_u = _UnhashableModule(weight=5.0)
        assert afm_pm.patch_instance_method(
            m_u,
            "forward",
            lambda orig: (lambda self, x: ("u_patched", orig(self, x))),
            owner_plugin="demo_u",
        ) is True
        assert afm_pm.is_instance_method_patched(m_u, "forward", owner_plugin="demo_u") is True
        assert afm_pm.unpatch_instance_method(m_u, "forward", "wrong_owner") is False
        assert afm_pm.unpatch_instance_method(m_u, "forward", "demo_u") is True
        assert "forward" not in m_u.__dict__
        assert m_u.forward(4.0) == 20.0

        # External overwrite preserved.
        afm_pm.patch_instance_method(
            m_u,
            "forward",
            lambda orig: (lambda self, x: ("u2", orig(self, x))),
            owner_plugin="demo_u",
        )
        user_fn = lambda x: ("user", x)
        m_u.forward = user_fn
        assert afm_pm.unpatch_instance_method(m_u, "forward", "demo_u") is False
        assert m_u.forward is user_fn

        # 4. P1-16: del patched_mod; gc.collect() MUST free patched_mod immediately!
        refs = []
        for cls, bind in ((_ToyModule, False), (_ToyModule, True), (_UnhashableModule, False), (_UnhashableModule, True)):
            obj = cls(weight=4.0, bind_self=bind)
            afm_pm.patch_instance_method(
                obj,
                "forward",
                lambda orig: (lambda self, x: orig(self, x) + 1.0),
                owner_plugin="gc_plugin",
            )
            refs.append(weakref.ref(obj))
            del obj
        gc.collect()
        assert all(r() is None for r in refs), f"Leaked patched instances: {[r() for r in refs if r() is not None]}"
        assert afm_pm.instance_patch_count("gc_plugin") == 0
    finally:
        afm_pm.unpatch_all_instance_methods()


def test_patch_manager_ownership_reentrancy_transaction_and_lifo():
    mgr = afm_pm.PatchManager()

    class _Base:
        def fwd(self, x):
            return ("base", x)

        @staticmethod
        def util(x):
            return ("util", x)

    class _Sub(_Base):
        pass

    orig_fwd = _Base.__dict__["fwd"]
    orig_util = _Base.__dict__["util"]

    # Reentrancy guard blocks recursive double-install.
    with mgr.install_guard("p1") as entered_outer:
        assert entered_outer is True
        with mgr.install_guard("p1") as entered_inner:
            assert entered_inner is False

    # Exclusive ownership across plugins.
    mgr.patch_attr(_Base, "fwd", lambda self, x: ("p1", x), owner_plugin="p1")
    with pytest.raises(afm_pm.PatchOwnershipError):
        mgr.patch_attr(_Base, "fwd", lambda self, x: ("p2", x), owner_plugin="p2")

    # Transactional rollback unwinds partial multi-symbol patches.
    with pytest.raises(RuntimeError, match="midway_boom"):
        with mgr.transaction("p2"):
            mgr.patch_attr(_Sub, "fwd", lambda self, x: ("sub_p2", x), owner_plugin="p2")
            mgr.patch_attr(_Base, "util", staticmethod(lambda x: ("util_p2", x)), owner_plugin="p2")
            raise RuntimeError("midway_boom")
    assert "fwd" not in _Sub.__dict__
    assert _Base.__dict__["util"] is orig_util
    assert mgr.get_owner(_Base, "fwd") == "p1"

    # Reverse installation order teardown & descriptor preservation.
    mgr.patch_attr(_Base, "util", staticmethod(lambda x: ("util_p2", x)), owner_plugin="p2")
    mgr.patch_attr(_Sub, "fwd", lambda self, x: ("sub_p2", x), owner_plugin="p2")
    assert mgr.unpatch_attr(_Base, "fwd", owner_plugin="p2") is False
    assert mgr.unpatch_all() == 3
    assert _Base.__dict__["fwd"] is orig_fwd
    assert _Base.__dict__["util"] is orig_util
    assert "fwd" not in _Sub.__dict__

    # Does not clobber externally replaced attributes on unpatch.
    mgr.patch_attr(_Base, "fwd", lambda self, x: ("p1_again", x), owner_plugin="p1")
    ext_fn = lambda self, x: ("ext", x)
    _Base.fwd = ext_fn
    assert mgr.unpatch_all() == 0
    assert _Base.fwd is ext_fn
    _Base.fwd = orig_fwd


# ---------------------------------------------------------------------------
# _PostImportLoader, P1-14 reentrancy/partial activation, P1-3 precision, P0-10 Metal bootstrap
# ---------------------------------------------------------------------------


def test_post_import_loader_supports_inspect_getsource_and_loader_attrs(tmp_path: Path, monkeypatch):
    pkg = tmp_path / "hook_src_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("PACKAGE_MARKER = 42\n", encoding="utf-8")
    (pkg / "mod_a.py").write_text(
        "def sample_fn(x):\n"
        "    return x + 1\n",
        encoding="utf-8",
    )
    (pkg / "data.txt").write_text("hello-resource", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    loaded_events: list[str] = []
    fake_plugin = types.SimpleNamespace(
        name="hook_src_plugin",
        active=False,
        patch=lambda strict=False: (loaded_events.append("patched") or types.SimpleNamespace(active=True)),
    )
    finder = afm_hook._AriaxAutoPatchFinder(
        triggers={
            "hook_src_pkg": [("hook_src_plugin", fake_plugin)],
            "hook_src_pkg.mod_a": [("hook_src_plugin", fake_plugin)],
        },
        strict=False,
    )
    sys.meta_path.insert(0, finder)
    try:
        mod_a = importlib.import_module("hook_src_pkg.mod_a")
        src = inspect.getsource(mod_a.sample_fn)
        assert "def sample_fn(x):" in src
        assert mod_a.__loader__.is_package("hook_src_pkg.mod_a") is False
        assert "def sample_fn" in (mod_a.__loader__.get_source("hook_src_pkg.mod_a") or "")
        assert mod_a.__loader__.get_code("hook_src_pkg.mod_a") is not None
        assert b"hello-resource" in mod_a.__loader__.get_data(str(pkg / "data.txt"))
        assert len(loaded_events) == 2
    finally:
        afm_hook.remove_lazy_hooks(finder)
        for k in ("hook_src_pkg", "hook_src_pkg.mod_a"):
            sys.modules.pop(k, None)


def test_hook_reentrancy_and_partial_activation_across_triggers():
    calls: list[str] = []

    class _PartialReentrantPlugin:
        def __init__(self) -> None:
            self.active = False

        def patch(self, *, strict: bool = False):
            del strict
            calls.append(f"patch_{len(calls) + 1}")
            if len(calls) == 1:
                # Reentrant call on same plugin must be skipped cleanly!
                finder._on_loaded("trig.one")
                finder._on_loaded("trig.two")
                self.active = True
            return types.SimpleNamespace(active=True)

    plugin = _PartialReentrantPlugin()
    finder = afm_hook._AriaxAutoPatchFinder(
        triggers={
            "trig.one": [("partial_plug", plugin)],
            "trig.two": [("partial_plug", plugin)],
        },
        strict=False,
    )
    finder._on_loaded("trig.one")
    assert calls == ["patch_1"], f"Reentrant install was not blocked: {calls}"

    # Later trigger #2 loads -> MUST run patch() again for partial activation!
    finder._on_loaded("trig.two")
    assert calls == ["patch_1", "patch_2"], f"Partial activation trigger #2 skipped: {calls}"

    # Repeated trigger #1 already succeeded -> skipped.
    finder._on_loaded("trig.one")
    assert calls == ["patch_1", "patch_2"]


def test_hook_validates_precision_under_auto_backend(monkeypatch):
    class _MetalExactOnly:
        name = "metal"
        backend_name = "metal"
        supported_precisions = ("exact",)
        supports_coarse_trunk = False
        supports_fine_ops = True

        def is_available(self) -> bool:
            return True

    metal_mod = types.ModuleType("ariax_formers.metal.backend")
    metal_mod.get_metal_af2_backend = lambda: _MetalExactOnly()
    monkeypatch.setitem(sys.modules, "ariax_formers.metal.backend", metal_mod)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(afm_backends.platform, "machine", lambda: "arm64")
    monkeypatch.setenv("AFM_BACKEND", "auto")
    monkeypatch.setenv("AFM_PRECISION", "fast")

    called: list[str] = []
    fake_plugin = types.SimpleNamespace(
        active=False,
        patch=lambda strict=False: (called.append("patched") or types.SimpleNamespace(active=True)),
    )

    # Non-strict declines silently without invoking plugin.patch().
    f_soft = afm_hook._AriaxAutoPatchFinder(
        triggers={"alphafold.model.modules": [("colabfold", fake_plugin)]},
        strict=False,
    )
    f_soft._on_loaded("alphafold.model.modules")
    assert called == []

    # Strict raises ValueError for unsupported AFM_PRECISION=fast on auto-resolved Metal.
    f_strict = afm_hook._AriaxAutoPatchFinder(
        triggers={"alphafold.model.modules": [("colabfold", fake_plugin)]},
        strict=True,
    )
    with pytest.raises(ValueError, match="fast"):
        f_strict._on_loaded("alphafold.model.modules")
    assert called == []


def test_configure_before_jax_wired_in_hook_cli_and_activate(monkeypatch):
    from ariax_formers.metal import _apple as metal_apple

    calls: list[str] = []

    def _fake_configure():
        calls.append("configured")
        os.environ["JAX_PLATFORMS"] = "metal,cpu"
        os.environ["MLX_MAX_OPS_PER_BUFFER"] = "100"

    monkeypatch.setattr(metal_apple, "configure_before_jax", _fake_configure)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delenv("MLX_MAX_OPS_PER_BUFFER", raising=False)
    monkeypatch.setenv("AFM_BACKEND", "metal")
    monkeypatch.delitem(sys.modules, "jax", raising=False)

    # 1. cli.build_accel_env populates env without leaking parent os.environ.
    env = cli.build_accel_env(base_env={}, backend="metal", targets="auto", verify=True)
    assert calls == ["configured"]
    assert env["JAX_PLATFORMS"] == "metal,cpu"
    assert env["MLX_MAX_OPS_PER_BUFFER"] == "100"
    assert env["AFM_VERIFY"] == "1"
    assert "JAX_PLATFORMS" not in os.environ
    assert "MLX_MAX_OPS_PER_BUFFER" not in os.environ

    # 2. install_lazy_hooks invokes configure_before_jax before JAX is imported.
    calls.clear()
    f = afm_hook.install_lazy_hooks(targets={"alphafold3"}, strict=False)
    assert f is not None
    assert calls == ["configured"]
    assert "jax" not in sys.modules
    afm_hook.remove_lazy_hooks(f)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delenv("MLX_MAX_OPS_PER_BUFFER", raising=False)

    # 3. afm.accelerated() invokes configure_before_jax and cleanly rolls back env!
    # (Both _run_activation and install_lazy_hooks invoke the idempotent configure_before_jax().)
    calls.clear()
    with afm.accelerated(backend="metal", precision="exact", targets={"alphafold3"}):
        assert len(calls) >= 1 and set(calls) == {"configured"}
        assert os.environ["JAX_PLATFORMS"] == "metal,cpu"
    assert "JAX_PLATFORMS" not in os.environ
    assert "MLX_MAX_OPS_PER_BUFFER" not in os.environ


def test_cli_verify_and_strict_enforcement(tmp_path: Path, capsys):
    # --verify reflected in --print-env.
    rc = cli.accel_main(["--verify", "--print-env"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["AFM_VERIFY"] == "1"

    # --strict fails immediately with exit code 2 on unknown target name.
    rc_bad = cli.accel_main(["--strict", "--targets", "no_such_plugin", "--print-env"])
    assert rc_bad == 2
    assert "no_such_plugin" in capsys.readouterr().err

    # --strict exits non-zero (2) when child exits without activating requested target.
    wrapper_miss = (
        "from ariax_formers.cli import accel_main; "
        f"raise SystemExit(accel_main(['--strict', '--targets', 'alphafold3', '--', {sys.executable!r}, '-B', '-c', 'print(\"ran\")']))"
    )
    proc_miss = subprocess.run(
        [sys.executable, "-B", "-c", wrapper_miss],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_miss.returncode == 2, f"stderr:\n{proc_miss.stderr}\nstdout:\n{proc_miss.stdout}"
    assert "did not activate" in proc_miss.stderr
    assert "alphafold3" in proc_miss.stderr

    # --strict exits 0 when the requested target DOES activate!
    pkg = tmp_path / "strict_af3"
    (pkg / "alphafold3" / "model" / "network").mkdir(parents=True)
    for rel in (
        "alphafold3/__init__.py",
        "alphafold3/model/__init__.py",
        "alphafold3/model/network/__init__.py",
    ):
        (pkg / rel).write_text("", encoding="utf-8")
    (pkg / "alphafold3/model/network/modules.py").write_text(
        "class PairFormerIteration:\n"
        "    with_single = True\n"
        "    def __call__(self, act, pair_mask, single_act=None, seq_mask=None):\n"
        "        return ('stock', act, single_act)\n",
        encoding="utf-8",
    )
    child_env = _clean_env()
    child_env["PYTHONPATH"] = os.pathsep.join([str(pkg), child_env["PYTHONPATH"]])
    wrapper_hit = (
        "from ariax_formers.cli import accel_main; "
        f"raise SystemExit(accel_main(['--strict', '--targets', 'alphafold3', '--', {sys.executable!r}, '-B', '-c', 'import alphafold3.model.network.modules; print(\"activated\")']))"
    )
    proc_hit = subprocess.run(
        [sys.executable, "-B", "-c", wrapper_hit],
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_hit.returncode == 0, f"stderr:\n{proc_hit.stderr}\nstdout:\n{proc_hit.stdout}"
    assert "activated" in proc_hit.stdout
