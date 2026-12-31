# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-GPU meta-device upstream contract tests for the 6 Wave 16-E plugins.

Verifies for every plugin (``rf3_rfd3``, ``rfd4_proteina``, ``mol1``, ``promera2``,
``bioemu2``, ``chai1_eager``):
  1. ZERO eager ``torch`` / ``jax`` / ``numpy`` imports at module load time.
  2. Clean, 100% reversible & idempotent ``patch()`` / ``unpatch()``.
  3. Exact ``__ariax_formers_explicit_api__ = 1`` opt-out.
  4. Metal eligibility and fail-open behavior for ``AFM_DISABLE=1`` and ``AFM_BACKEND=tpu``.
  5. ``training=True`` and live PyTorch hooks fail open with explicit non-empty reason.
  6. ZERO silent skips (every decline records a non-empty reason in dispatch stats).
  7. Meta-device dialect recognition (zero materialized weights, zero GPU).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn

from ariax_formers import plugins as afm_plugins
from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats

REPO_ROOT = Path(__file__).resolve().parents[2]

_PLUGIN_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("rf3_rfd3", "python/ariax_formers/plugins/rf3_rfd3.py", "rf3.model.layers.af3_diffusion_transformer", "DiffusionTransformer"),
    ("rfd4_proteina", "python/ariax_formers/plugins/rfd4_proteina.py", "rfproteina.nn.local_latents_transformer", "LocalLatentsTransformer"),
    ("mol1", "python/ariax_formers/plugins/mol1.py", "mol.model.modules.pairformer", "PairformerStack"),
    ("promera2", "python/ariax_formers/plugins/promera2.py", "promera2.model.transformers", "DiffusionTransformer"),
    ("bioemu2", "python/ariax_formers/plugins/bioemu2.py", "bioemu2.biomoa.modules.pairmixer", "PairMixerModule"),
    ("chai1_eager", "python/ariax_formers/plugins/chai1_eager.py", "chai_lab.chai1", "ModuleWrapper"),
)


@pytest.fixture(autouse=True)
def _restore_registry_and_env(monkeypatch: pytest.MonkeyPatch):
    saved_registry = dict(afm_plugins._REGISTRY)
    reset_dispatch_stats()
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    yield
    for name in ("rf3_rfd3", "rfd4_proteina", "mol1", "promera2", "bioemu2", "chai1_eager"):
        p = afm_plugins._REGISTRY.get(name)
        if p is not None:
            p.unpatch()
    afm_plugins._REGISTRY.clear()
    afm_plugins._REGISTRY.update(saved_registry)
    reset_dispatch_stats()


def _import_plugin(name: str) -> Any:
    import importlib

    mod = importlib.import_module(f"ariax_formers.plugins.{name}")
    # Ensure plugin stays registered across repeated tests even after teardown restores _REGISTRY.
    afm_plugins.register_plugin(mod.PLUGIN)
    return mod


def _make_meta_module(plugin_name: str) -> tuple[nn.Module, str]:
    with torch.device("meta"):
        if plugin_name == "rf3_rfd3":
            blk = nn.Module()
            blk.use_qk_norm = True
            blk.no_residual = True
            m = nn.Module()
            m.layers = nn.ModuleList([blk])
            return m, "dit_qknorm_nores"
        if plugin_name == "rfd4_proteina":
            blk = nn.Module()
            blk.rms_adaln = True
            m = nn.Module()
            m.layers = nn.ModuleList([blk])
            m.pair_proj_out = nn.Linear(384, 256)
            return m, "trunk_384_256"
        if plugin_name == "mol1":
            m = nn.Module()
            b1 = [nn.Module() for _ in range(8)]
            for b in b1:
                b.c_z = 448
                b.tri_mul_out = nn.Linear(448, 448)
            b2 = [nn.Module() for _ in range(40)]
            for b in b2:
                b.c_z = 320
                b.tri_mul_out = nn.Linear(320, 320)
                b.tri_att_start = nn.Linear(320, 320)
            m.layers = nn.ModuleList(b1 + b2)
            m.adapters = nn.ModuleDict({"8": nn.Linear(448, 320), "48": nn.Linear(320, 448)})
            return m, "heterogeneous_448_320_canonical"
        if plugin_name == "promera2":
            blk = nn.Module()
            blk.packed_projection = nn.Linear(16, 32)
            blk.head_dim = 48
            m = nn.Module()
            m.layers = nn.ModuleList([blk])
            return m, "token_dit_rope48"
        if plugin_name == "bioemu2":
            blk = nn.Module()
            blk.tri_mul_out = nn.Linear(256, 256)
            blk.tri_mul_in = nn.Linear(256, 256)
            m = nn.Module()
            m.layers = nn.ModuleList([blk])
            return m, "pairmixer_c256_skip_triattn"
        if plugin_name == "chai1_eager":
            blk = nn.Module()
            blk.parallel_pair = True
            blk.tri_mul_out = nn.Linear(256, 256)
            blk.tri_attn_out = nn.Linear(256, 256)
            m = nn.Module()
            m.pair_blocks = nn.ModuleList([blk])
            return m, "parallel_pair_c256"
    raise AssertionError(plugin_name)


def _detect_fn(mod: Any, name: str) -> Any:
    attr = {
        "rf3_rfd3": "detect_rf3_dialect",
        "rfd4_proteina": "detect_rfd4_dialect",
        "mol1": "detect_mol1_dialect",
        "promera2": "detect_promera2_dialect",
        "bioemu2": "detect_bioemu2_dialect",
        "chai1_eager": "detect_chai1_dialect",
    }[name]
    return getattr(mod, attr)


def _convert_fn(mod: Any, name: str) -> Any:
    attr = {
        "rf3_rfd3": "convert_rf3_module",
        "rfd4_proteina": "convert_rfd4_module",
        "mol1": "convert_mol1_split_trunk",
        "promera2": "convert_promera2_module",
        "bioemu2": "convert_bioemu2_module",
        "chai1_eager": "convert_chai1_module",
    }[name]
    return getattr(mod, attr)


@pytest.mark.parametrize("name,rel_path,_mod,_cls", _PLUGIN_SPECS)
def test_zero_eager_framework_imports(name: str, rel_path: str, _mod: str, _cls: str) -> None:
    file_path = str(REPO_ROOT / rel_path)
    py_root = str(REPO_ROOT / "python")
    code = f"""
import ast, importlib.abc, importlib.util, json, pathlib, sys, types

BLOCKED = {{"jax", "jaxlib", "jax_metal", "libtpu", "torch", "numpy"}}
src_path = pathlib.Path({file_path!r})
tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
for node in tree.body:
    if isinstance(node, ast.Import):
        for a in node.names:
            assert a.name.split(".", 1)[0] not in BLOCKED, f"top-level import {{a.name}}"
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        assert node.module.split(".", 1)[0] not in BLOCKED, f"top-level from {{node.module}}"

attempts = []
class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            attempts.append(fullname)
            raise ModuleNotFoundError(f"blocked: {{fullname}}")
        return None

sys.meta_path.insert(0, _Blocker())
plugins_pkg = types.ModuleType("ariax_formers.plugins")
plugins_pkg.__path__ = [str(pathlib.Path({py_root!r}) / "ariax_formers" / "plugins")]
class _PatchResult:
    def __init__(self, target, active, reason="", patched_symbols=()):
        self.target, self.active, self.reason, self.patched_symbols = target, active, reason, patched_symbols
class _UpstreamPlugin:
    def __init__(self):
        self._active = False
        self._patched_symbols = []
plugins_pkg.PatchResult = _PatchResult
plugins_pkg.UpstreamPlugin = _UpstreamPlugin
plugins_pkg.check_plugin_backend_eligibility = lambda *a, **kw: None
plugins_pkg.register_plugin = lambda p: p
sys.modules["ariax_formers.plugins"] = plugins_pkg

spec = importlib.util.spec_from_file_location("ariax_formers.plugins.{name}", src_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["ariax_formers.plugins.{name}"] = mod
spec.loader.exec_module(mod)
assert not attempts, f"eager imports attempted: {{attempts}}"
print(json.dumps({{"ok": True}}))
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = py_root
    proc = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{name} failed:\n{proc.stderr}\n{proc.stdout}"
    assert json.loads(proc.stdout)["ok"] is True


@pytest.mark.parametrize("name,_rel,fake_mod_name,fake_cls_name", _PLUGIN_SPECS)
def test_meta_dialect_patch_unpatch_optout_and_no_silent_skip(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    _rel: str,
    fake_mod_name: str,
    fake_cls_name: str,
) -> None:
    mod = _import_plugin(name)

    # 1. Meta-device dialect recognition (zero GPU, zero materialized storage).
    meta_inst, expected_dialect = _make_meta_module(name)
    assert _detect_fn(mod, name)(meta_inst) == expected_dialect

    # 2. Fake upstream module patch() -> idempotent re-patch() -> unpatch() exact restoration.
    parts = fake_mod_name.split(".")
    created: list[str] = []
    for idx in range(1, len(parts) + 1):
        sub = ".".join(parts[:idx])
        if sub not in sys.modules:
            m = types.ModuleType(sub)
            monkeypatch.setitem(sys.modules, sub, m)
            created.append(sub)
            if idx > 1:
                parent = sys.modules[".".join(parts[: idx - 1])]
                setattr(parent, parts[idx - 1], m)

    def _orig_forward(self, *args, **kwargs):
        return ("orig", args, kwargs)

    fake_cls = type(fake_cls_name, (nn.Module,), {"__module__": fake_mod_name, "forward": _orig_forward})
    setattr(sys.modules[fake_mod_name], fake_cls_name, fake_cls)
    orig_ref = fake_cls.forward

    r1 = mod.PLUGIN.patch()
    assert r1.active is True and r1.reason == "patched"
    assert fake_cls.forward is not orig_ref
    r2 = mod.PLUGIN.patch()
    assert r2.active is True and r2.reason == "already_patched"

    # 3. No silent skip when invoking an unrecognized / training / hooked instance.
    reset_dispatch_stats()
    inst = fake_cls()
    inst.train()
    assert inst(1, 2) == ("orig", (1, 2), {})
    stats = get_dispatch_stats()
    assert stats["total_declines"] >= 1
    assert all(k.split(":", 2)[-1].strip() != "" for k in stats["declines"])

    # 4. __ariax_formers_explicit_api__ = 1 opt-out honored cleanly.
    root_pkg = sys.modules[parts[0]]
    setattr(root_pkg, "__ariax_formers_explicit_api__", 1)
    reset_dispatch_stats()
    assert inst.eval()(3) == ("orig", (3,), {})
    assert any("explicit_api" in k for k in get_dispatch_stats()["declines"])
    delattr(root_pkg, "__ariax_formers_explicit_api__")

    # 5. Live hook fails open with non-empty reason.
    reset_dispatch_stats()
    h = inst.register_forward_hook(lambda _m, _i, o: o)
    meta_hook_inst, _ = _make_meta_module(name)
    hh = meta_hook_inst.register_forward_hook(lambda _m, _i, o: o)
    hr = _convert_fn(mod, name)(meta_hook_inst)
    assert hr.active is False and hr.reason == "live_hooks"
    hh.remove()
    h.remove()

    # 6. Full clean unpatch() restores exact original forward callable.
    ur = mod.PLUGIN.unpatch()
    assert ur.active is False and ur.reason == "unpatched"
    assert fake_cls.forward is orig_ref

    # 7. Metal allows the patch. The kill switch and TPU still block it.
    monkeypatch.setenv("AFM_DISABLE", "1")
    assert mod.PLUGIN.patch().reason == "disabled_by_env"
    monkeypatch.delenv("AFM_DISABLE")
    monkeypatch.setenv("AFM_BACKEND", "metal")
    assert mod.PLUGIN.patch(strict=True).active
    assert fake_cls.forward is not orig_ref
    mod.PLUGIN.unpatch()
    assert fake_cls.forward is orig_ref
    monkeypatch.setenv("AFM_BACKEND", "tpu")
    res_b = mod.PLUGIN.patch()
    assert res_b.active is False and res_b.reason == "cuda_only_plugin_on_tpu"
    del created
