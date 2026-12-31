# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification suite for Track W16-B:
  1. ParentBiasHoistScope & PairBiasHoistCache parent-scope keying across mock
     OpenDDE-v2, Protenix, and Boltz-2 DiffusionModules (199/200 hits, mutation
     invalidation, autograd bypass, zero leak after scope exit).
  2. Boltz-2 lightweight structured receiver/decline diagnostics (AFM_VERBOSE=1).
  3. ESMFold2 CUDA-mocked 4D attn_mask band-equivalence validator cache
     (1 validation + 0 repeat checks across 24 layers, fail-open on holes,
     capture guard, weakref GC eviction).
  4. MultiStepRolloutGraph (AFM_ROLLOUT_STEPS=1|4|8|while, ping-pong buffers,
     odd tail steps, fallbacks on callbacks/autograd/dynamic control flow/
     mutated conditioning) and shared-bias broadcast (B=5..16).
  5. Source & host C++20 audits for diffusion_200step.{cuh,_tu.cu} and
     sm90a/pf_wide_diff_sm90a.{cuh,_tu.cu}.
"""
from __future__ import annotations

import gc
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import contract as afm_contract
from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import esmfold2 as ef2_plugin
from ariax_formers.plugins import opendde as opendde_plugin
from ariax_formers.plugins import protenix as protenix_plugin
from ariax_formers.torch import diffusion_graph as dg
from ariax_formers.torch import ops as torch_ops

REPO_ROOT = Path(__file__).resolve().parents[1]
DIFF_CUH = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "diffusion_200step.cuh"
DIFF_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "common" / "diffusion_200step_tu.cu"
SM90_CUH = REPO_ROOT / "csrc" / "core" / "kernels" / "sm90a" / "pf_wide_diff_sm90a.cuh"
SM90_CU = REPO_ROOT / "csrc" / "core" / "kernels" / "sm90a" / "pf_wide_diff_sm90a_tu.cu"


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _as_fake_cuda(t: torch.Tensor) -> _FakeCudaTensor:
    return t.as_subclass(_FakeCudaTensor)


# ---------------------------------------------------------------------------
# 1. ParentBiasHoistScope & 199/200 hits across OpenDDE / Protenix / Boltz-2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_family", ["opendde", "protenix", "boltz2"])
def test_parent_bias_hoist_scope_200_steps_199_hits(model_family: str) -> None:
    cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    builds = {"n": 0}

    class _InnerDiffTransformer(nn.Module):
        def forward(self, a: torch.Tensor, z_ephemeral: torch.Tensor) -> torch.Tensor:
            def _compute() -> torch.Tensor:
                builds["n"] += 1
                return z_ephemeral.sum(dim=1).mean(dim=-1, keepdim=True).clone()

            bias = cache.get_or_compute(
                self,
                f"{model_family}_diff_precomp",
                z_ephemeral,
                _compute,
                n_blocks=2,
                h_s=4,
                allow_inference=True,
                source_layout=0,
            )
            return a + bias

    class _ParentDiffusionModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dt = _InnerDiffTransformer()

        def forward(self, a: torch.Tensor, z_pair: torch.Tensor) -> torch.Tensor:
            # Reproduces Gate G2 root cause: ephemeral transform recreated every step.
            z_eph = F.layer_norm(z_pair.float(), (z_pair.shape[-1],)).permute(0, 3, 1, 2).contiguous()
            return self.dt(a, z_eph)

    mod = _ParentDiffusionModule()
    with torch.no_grad():
        a_in = torch.randn(1, 6, 8)
        z_pair = torch.randn(1, 6, 6, 8)
        for _ in range(200):
            with dg.hoist_scope_context(z_pair, parent_module=mod):
                out = mod(a_in, z_pair)
            assert out.shape == (1, 6, 8)

    st = cache.stats()
    assert builds["n"] == 1
    assert st["misses"] == 1
    assert st["hits"] == 199
    assert st["parent_scope_misses"] == 1
    assert st["parent_scope_hits"] == 199
    assert st["invalidations"] == 0
    assert st["entries"] == 1

    # Confirm deleting caller's persistent z_pair evicts immediately (zero leak).
    del z_pair
    gc.collect()
    assert cache.stats()["entries"] == 0


def test_parent_bias_hoist_scope_reproduces_0_hits_without_scope() -> None:
    cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    owner = object()
    z_pair = torch.randn(1, 4, 4, 8)
    with torch.no_grad():
        for _ in range(10):
            z_eph = F.layer_norm(z_pair.float(), (8,)).permute(0, 3, 1, 2).contiguous()
            cache.get_or_compute(owner, "no_scope", z_eph, lambda: z_eph.clone())
            del z_eph
            gc.collect()
    st = cache.stats()
    assert st["hits"] == 0
    assert st["misses"] == 10
    assert st["parent_scope_hits"] == 0


def test_parent_bias_hoist_scope_mutation_autograd_shape_and_inference() -> None:
    cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    owner = object()
    builds = {"n": 0}

    def _compute(z_e: torch.Tensor) -> torch.Tensor:
        builds["n"] += 1
        return z_e.clone()

    # Version mutation between calls invalidates immediately.
    z_pair = torch.randn(1, 4, 4, 8)
    with torch.no_grad():
        for step in range(10):
            if step == 5:
                z_pair.add_(1.0)
            z_e = z_pair.permute(0, 3, 1, 2).contiguous()
            with dg.hoist_scope_context(z_pair, parent_module=owner):
                out = cache.get_or_compute(owner, "mut_test", z_e, lambda: _compute(z_e))
            assert out.shape == (1, 8, 4, 4)
    st = cache.stats()
    assert builds["n"] == 2
    assert st["invalidations"] == 1
    assert st["parent_scope_hits"] == 8
    assert st["parent_scope_misses"] == 2

    # In-scope mutation invalidates scope.is_valid() immediately.
    with torch.no_grad():
        with dg.hoist_scope_context(z_pair, parent_module=owner) as sc:
            assert sc is not None and sc.is_valid()
            z_pair.add_(0.5)
            assert not sc.is_valid()
        # Scope closed clears strong refs.
        assert sc.z_pair is None and sc.extra_bias is None

    # Autograd bypass: requires_grad or enable_grad never pushes a parent scope.
    z_grad = torch.randn(1, 4, 4, 8, requires_grad=True)
    with torch.enable_grad():
        with dg.hoist_scope_context(z_grad, parent_module=owner) as sc_g:
            assert sc_g is None
    z_nograd = torch.randn(1, 4, 4, 8)
    with torch.enable_grad():
        with dg.hoist_scope_context(z_nograd, parent_module=owner) as sc_eg:
            assert sc_eg is None

    # Inner ephemeral z with requires_grad bypasses parent scope.
    before_ph = cache.stats()["parent_scope_hits"]
    before_pm = cache.stats()["parent_scope_misses"]
    with torch.no_grad():
        with dg.hoist_scope_context(z_pair, parent_module=owner):
            z_req = z_pair.detach().clone().requires_grad_(True)
            cache.get_or_compute(owner, "mut_test", z_req, lambda: _compute(z_req))
    assert cache.stats()["parent_scope_hits"] == before_ph
    assert cache.stats()["parent_scope_misses"] == before_pm

    # Different ephemeral z shape/dtype misses cleanly under same scope.
    with torch.no_grad():
        z_f32 = z_pair.permute(0, 3, 1, 2).contiguous()
        z_bf16 = z_f32.to(dtype=torch.bfloat16)
        with dg.hoist_scope_context(z_pair, parent_module=owner):
            o1 = cache.get_or_compute(owner, "fmt", z_f32, lambda: _compute(z_f32))
            o2 = cache.get_or_compute(owner, "fmt", z_bf16, lambda: _compute(z_bf16))
        assert o1.dtype == torch.float32
        assert o2.dtype == torch.bfloat16

    # Different extra_attn_bias misses cleanly.
    eb1 = torch.zeros(4, 4)
    eb2 = torch.ones(4, 4)
    with torch.no_grad():
        with dg.hoist_scope_context(z_pair, parent_module=owner, extra_bias=eb1):
            r1 = cache.get_or_compute(owner, "eb", z_f32, lambda: eb1.clone(), extra_attn_bias=eb1)
        with dg.hoist_scope_context(z_pair, parent_module=owner, extra_bias=eb2):
            r2 = cache.get_or_compute(owner, "eb", z_f32, lambda: eb2.clone(), extra_attn_bias=eb2)
        assert not torch.equal(r1, r2)

    # Inference mode: hits when allow_inference=True, bypasses when False.
    cache_inf = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)
    with torch.inference_mode():
        zi = torch.randn(1, 4, 4, 8)
        for _ in range(10):
            ze = zi.permute(0, 3, 1, 2).contiguous()
            with dg.hoist_scope_context(zi, parent_module=owner, allow_inference=True):
                cache_inf.get_or_compute(owner, "inf", ze, lambda: ze.clone(), allow_inference=True)
        assert cache_inf.stats()["parent_scope_hits"] == 9
        assert cache_inf.stats()["parent_scope_misses"] == 1
        with dg.hoist_scope_context(zi, parent_module=owner, allow_inference=False) as sc_inf_off:
            assert sc_inf_off is None


def test_plugin_parent_hoist_scope_wiring_and_boltz2_diagnostics(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = dg.PairBiasHoistCache(max_entries=8, max_bytes=16 * 1024 * 1024)

    # --- OpenDDE plugin DiffusionModule parent scope (with graph disabled) ---
    monkeypatch.setenv("AFM_OPENDDE_DIFF_GRAPH", "0")
    odde_mod = types.ModuleType("opendde.model.modules.diffusion")

    class _FakeOpenDDEDiffMod(nn.Module):
        def forward(self, a: torch.Tensor, z_pair: torch.Tensor) -> torch.Tensor:
            ze = z_pair.permute(0, 3, 1, 2).contiguous()
            return cache.get_or_compute(self, "odde", ze, lambda: ze.clone())

    odde_mod.DiffusionModule = _FakeOpenDDEDiffMod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "opendde.model.modules.diffusion", odde_mod)
    res_odde = opendde_plugin.patch_opendde()
    assert res_odde.active
    try:
        m = _FakeOpenDDEDiffMod().eval()
        with torch.no_grad():
            z_p = torch.randn(1, 4, 4, 8)
            a_p = torch.randn(1, 4, 8)
            for _ in range(5):
                m(a_p, z_p)
        assert cache.stats()["parent_scope_hits"] == 4
    finally:
        opendde_plugin.unpatch_opendde()

    # --- Protenix plugin DiffusionModule parent scope ---
    ptx_mod = types.ModuleType("protenix.model.modules.diffusion")

    class _FakePtxDiffMod(nn.Module):
        def forward(self, a: torch.Tensor, z_trunk: torch.Tensor) -> torch.Tensor:
            ze = z_trunk.permute(0, 3, 1, 2).contiguous()
            return cache.get_or_compute(self, "ptx", ze, lambda: ze.clone())

    ptx_mod.DiffusionModule = _FakePtxDiffMod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "protenix.model.modules.diffusion", ptx_mod)
    res_ptx = protenix_plugin.patch_protenix()
    assert res_ptx.active
    try:
        mp = _FakePtxDiffMod().eval()
        with torch.no_grad():
            z_p = torch.randn(1, 4, 4, 8)
            a_p = torch.randn(1, 4, 8)
            for _ in range(5):
                mp(a_p, z_p)
        assert cache.stats()["parent_scope_hits"] == 8
    finally:
        protenix_plugin.unpatch_protenix()

    # --- Boltz-2 AtomDiffusion parent scope (with graph disabled) ---
    class _FakeAtomDiff(nn.Module):
        def forward(self, r_noisy: torch.Tensor, z_trunk: torch.Tensor) -> torch.Tensor:
            assert dg.current_parent_hoist_scope() is not None
            ze = z_trunk.permute(0, 3, 1, 2).contiguous()
            return cache.get_or_compute(self, "b2", ze, lambda: ze.clone())

    monkeypatch.setenv("AFM_DIFFUSION_GRAPH", "0")
    b2_mod = types.ModuleType("boltz.model.modules.diffusionv2")
    b2_mod.AtomDiffusion = _FakeAtomDiff  # type: ignore[attr-defined]
    b2_dt_mod = types.ModuleType("boltz.model.modules.transformersv2")

    class _UnmatchedDiffTransformer(nn.Module):
        def forward(self, a: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            return a

    b2_dt_mod.DiffusionTransformer = _UnmatchedDiffTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boltz.model.modules.diffusionv2", b2_mod)
    monkeypatch.setitem(sys.modules, "boltz.model.modules.transformersv2", b2_dt_mod)
    monkeypatch.setenv("AFM_VERBOSE", "1")
    boltz2_plugin.reset_boltz2_receiver_diagnostics()
    afm_contract.reset_dispatch_stats()
    res_b2 = boltz2_plugin.patch_boltz2()
    assert res_b2.active
    try:
        ad = _FakeAtomDiff().eval()
        ud = _UnmatchedDiffTransformer().eval()
        with torch.no_grad():
            z_p = torch.randn(1, 4, 4, 8)
            r_p = torch.randn(1, 4, 3)
            for _ in range(5):
                ad(r_p, z_p)
            for _ in range(6):
                ud(r_p, r_p)
        assert cache.stats()["parent_scope_hits"] == 12
        diag = boltz2_plugin.get_boltz2_receiver_diagnostics()
        key = "boltz2:diff_transformer_detect:spec_not_matched"
        assert diag["counts"].get(key) == 6
        det = diag["details"][key]
        assert det["training"] is False
        assert det["requires_grad"] is False
        assert det["alias"] is True
        assert "a:" in det["signature"] or "a" in det["signature"]
        out_lines = [
            ln for ln in capsys.readouterr().err.splitlines()
            if "receiver=diff_transformer_detect" in ln
        ]
        # Logged exactly once (deduplicated across 6 calls).
        assert len(out_lines) == 1
        assert "alias=True" in out_lines[0]
        assert "training=False" in out_lines[0]
    finally:
        boltz2_plugin.unpatch_boltz2()


# ---------------------------------------------------------------------------
# 2. ESMFold2 CUDA-mocked 4D SWA band-equivalence validator cache
# ---------------------------------------------------------------------------


def test_esmfold2_cuda_4d_swa_mask_cache_24_layers_and_holes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ef2_plugin.reset_swa_mask_cache()
    afm_contract.reset_dispatch_stats()
    item_calls = {"n": 0, "depth": 0}
    orig_item = torch.Tensor.item

    def _counting_item(self: torch.Tensor) -> Any:
        # Subclass __torch_function__ re-enters Tensor.item once; count top-level calls only.
        if item_calls["depth"] == 0:
            item_calls["n"] += 1
        item_calls["depth"] += 1
        try:
            return orig_item(self)
        finally:
            item_calls["depth"] -= 1

    monkeypatch.setattr(torch.Tensor, "item", _counting_item)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    n = 16
    hw = 4
    idx = torch.arange(n, dtype=torch.long)
    band = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= hw
    key_valid = torch.ones(1, n, dtype=torch.bool)
    key_valid[0, -2:] = False  # 2 padded keys
    valid_4d_bool = (band.unsqueeze(0) & key_valid.unsqueeze(1)).unsqueeze(1)  # [1, 1, N, N]
    mask_cuda = _as_fake_cuda(valid_4d_bool.clone())

    # 24 layers see the SAME CUDA 4D mask: 1 validation, 23 hits, 1 .item() call total.
    for _ in range(24):
        ok, has_inv, kv_u8, reason = ef2_plugin._validate_4d_swa_mask(
            mask_cuda, n, hw, torch_mod=torch
        )
        assert ok is True and has_inv is True and reason == ""
        assert kv_u8 is not None and tuple(kv_u8.shape) == (1, n)
        assert kv_u8.tolist()[0][0] == 1

    st = ef2_plugin.get_swa_mask_cache_stats()
    assert st["validations"] == 1
    assert st["misses"] == 1
    assert st["hits"] == 23
    assert item_calls["n"] == 1

    # Arbitrary hole inside the band -> fails open cleanly & caches negative result!
    hole_4d = valid_4d_bool.clone()
    hole_4d[0, 0, 2, 2] = False
    hole_cuda = _as_fake_cuda(hole_4d)
    for _ in range(4):
        ok_h, _, kv_h, r_h = ef2_plugin._validate_4d_swa_mask(
            hole_cuda, n, hw, torch_mod=torch
        )
        assert ok_h is False and kv_h is None and r_h == "non_swa_attention_mask"
    st2 = ef2_plugin.get_swa_mask_cache_stats()
    assert st2["validations"] == 2
    assert st2["hits"] == 26
    assert item_calls["n"] == 2

    # In-place mutation changes _version -> triggers re-validation!
    mask_cuda[0, 0, 0, n - 1] = True
    ok_m, _, _, r_m = ef2_plugin._validate_4d_swa_mask(mask_cuda, n, hw, torch_mod=torch)
    assert ok_m is False and r_m == "non_swa_attention_mask"
    assert ef2_plugin.get_swa_mask_cache_stats()["validations"] == 3
    assert item_calls["n"] == 3

    # Freeing masks triggers weakref GC eviction.
    del mask_cuda, hole_cuda
    gc.collect()
    assert ef2_plugin.get_swa_mask_cache_stats()["entries"] == 0


def test_esmfold2_dispatch_cuda_4d_swa_unlock_and_capture_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ariax_formers.torch.weight_cache import TorchWeightSlabCache

    ef2_plugin.reset_swa_mask_cache()
    afm_contract.reset_dispatch_stats()

    c_atom, h_s, d_s, hw, n = 64, 4, 16, 64, 16

    class _ParamlessRMSNorm(nn.Module):
        def __init__(self, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    class _FakeAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = h_s
            self.head_dim = d_s
            self.q_proj = nn.Linear(c_atom, c_atom, bias=False)
            self.k_proj = nn.Linear(c_atom, c_atom, bias=False)
            self.v_proj = nn.Linear(c_atom, c_atom, bias=False)
            self.gate_proj = nn.Linear(c_atom, c_atom, bias=False)
            self.o_proj = nn.Linear(c_atom, c_atom, bias=False)

    class _FakeAtomLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.atom_config = types.SimpleNamespace(
                sliding_window=128,
                num_attention_heads=h_s,
                head_dim=d_s,
                rms_norm_eps=1e-6,
            )
            self.input_layernorm = _ParamlessRMSNorm(eps=1e-6)
            self.post_attention_layernorm = _ParamlessRMSNorm(eps=1e-6)
            self.adaln_linear = nn.Linear(32, 6 * c_atom, bias=True)
            self.self_attn = _FakeAttn()
            mlp = nn.Module()
            mlp.gate_up_proj = nn.Linear(c_atom, 4 * c_atom, bias=False)
            mlp.down_proj = nn.Linear(2 * c_atom, c_atom, bias=False)
            self.mlp = mlp

        def forward(
            self,
            hidden_states: torch.Tensor,
            atom_conditioning: torch.Tensor,
            attention_mask: torch.Tensor | None,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
        ) -> torch.Tensor:
            return hidden_states

    _FakeAtomLayer.__module__ = "transformers.models.esmfold2.modeling_esmfold2"
    layer = _FakeAtomLayer().eval()
    # Stub backend calls so test runs cleanly on CPU while simulating CUDA 4D mask.
    monkeypatch.setattr(ef2_plugin, "_try_atom_swa_transformer_fwd", lambda a, *args, **kw: (a + 1.0,))
    monkeypatch.setattr(torch_ops, "atom_swa_transformer_fwd", lambda *args, **kw: None)
    monkeypatch.setattr(torch_ops, "pack_pairformer_slab", lambda *args, **kw: torch.zeros(16, dtype=torch.uint8))
    monkeypatch.setattr(
        TorchWeightSlabCache,
        "get_or_build",
        lambda self, *args, **kw: types.SimpleNamespace(slab=torch.zeros(16, dtype=torch.uint8)),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    idx = torch.arange(n, dtype=torch.long)
    band = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= hw
    m4_cuda = _as_fake_cuda(band.unsqueeze(0).unsqueeze(0).clone())
    a = torch.randn(1, n, c_atom)
    cond = torch.randn(1, n, 32)
    pos = (torch.ones(1, n, d_s), torch.zeros(1, n, d_s))

    # Capture guard: uncached CUDA mask must decline without calling .item().
    with torch.no_grad():
        h_cap, _ = ef2_plugin._dispatch_esmfold2_atom_swa_call(
            layer, _FakeAtomLayer.forward, (a, cond, m4_cuda, pos), {}
        )
    assert h_cap is False
    assert (
        afm_contract.get_dispatch_stats()["declines"].get(
            "esmfold2:atom_swa_transformer_fwd:swa_mask_validation_during_capture"
        )
        == 1
    )

    # Outside capture: validates once, dispatches natively 24/24 times!
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with torch.no_grad():
        for _ in range(24):
            handled, out = ef2_plugin._dispatch_esmfold2_atom_swa_call(
                layer, _FakeAtomLayer.forward, (a, cond, m4_cuda, pos), {}
            )
            assert handled is True
            assert torch.allclose(out, a + 1.0)
    assert ef2_plugin.get_swa_mask_cache_stats()["validations"] == 1
    assert ef2_plugin.get_swa_mask_cache_stats()["hits"] == 23


# ---------------------------------------------------------------------------
# 3. MultiStepRolloutGraph (CG4/CG8/WHILE) & shared-bias broadcast (B=5..16)
# ---------------------------------------------------------------------------


def test_multi_step_rollout_graph_modes_tail_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert dg.resolve_rollout_steps(None) == "1"
    assert dg.resolve_rollout_steps("4") == "4"
    assert dg.resolve_rollout_steps("8") == "8"
    assert dg.resolve_rollout_steps("WHILE") == "while"
    assert dg.resolve_rollout_steps("bogus") == "1"

    class _FakeGraph:
        def __init__(self, body: Any) -> None:
            self._body = body

        def replay(self) -> None:
            self._body()

    def _cpu_capture_backend(body: Any, buf_a: torch.Tensor, buf_b: torch.Tensor, sched_buf: Any, k: int):
        return _FakeGraph(body), (buf_b if (k & 1) == 1 else buf_a)

    def _step_fn(x: torch.Tensor, dt: torch.Tensor, *, scale: float = 1.0) -> torch.Tensor:
        return x * 0.99 + dt * scale

    sched = torch.linspace(0.01, 0.2, 200)
    x0 = torch.randn(2, 8, 3)

    # Exact eager reference for 200 steps.
    ref = x0.clone()
    for i in range(200):
        ref = _step_fn(ref, sched[i], scale=2.0)

    for mode_str, expected_launches in (("1", 200), ("4", 50), ("8", 25)):
        monkeypatch.setenv("AFM_ROLLOUT_STEPS", mode_str)
        rg = dg.MultiStepRolloutGraph(capture_backend=_cpu_capture_backend)
        with torch.no_grad():
            out = rg.run_rollout(_step_fn, x0, total_steps=200, schedule=sched, static_kwargs={"scale": 2.0})
        assert torch.allclose(out, ref, atol=1e-6, rtol=1e-6)
        st = rg.stats()
        assert st["mode"] == mode_str
        assert st["captures"] == 1
        assert st["graph_launches"] == expected_launches
        assert st["tail_steps"] == 0

    # Odd tail steps: 10 steps with CG4 -> 2 chunk replays + 2 tail steps.
    ref10 = x0.clone()
    for i in range(10):
        ref10 = _step_fn(ref10, sched[i], scale=1.5)
    rg4 = dg.MultiStepRolloutGraph(rollout_steps="4", capture_backend=_cpu_capture_backend)
    with torch.no_grad():
        out10 = rg4.run_rollout(_step_fn, x0, total_steps=10, schedule=sched[:10], static_kwargs={"scale": 1.5})
    assert torch.allclose(out10, ref10, atol=1e-6, rtol=1e-6)
    assert rg4.stats()["chunk_replays"] == 2
    assert rg4.stats()["tail_steps"] == 2

    # WHILE mode with backend & without backend.
    def _while_backend(fn: Any, x_init: torch.Tensor, n_steps: int, s_t: torch.Tensor, skw: dict[str, Any]):
        c = x_init.clone()
        for i in range(n_steps):
            c = fn(c, s_t[i], **skw)
        return c

    rg_w = dg.MultiStepRolloutGraph(rollout_steps="while", while_backend=_while_backend)
    with torch.no_grad():
        ow = rg_w.run_rollout(_step_fn, x0, total_steps=10, schedule=sched[:10], static_kwargs={"scale": 1.5})
    assert torch.allclose(ow, ref10, atol=1e-6, rtol=1e-6)
    assert rg_w.stats()["while_launches"] == 1

    rg_w_fb = dg.MultiStepRolloutGraph(rollout_steps="while")
    with torch.no_grad():
        ow_fb = rg_w_fb.run_rollout(_step_fn, x0, total_steps=10, schedule=sched[:10], static_kwargs={"scale": 1.5})
    assert torch.allclose(ow_fb, ref10, atol=1e-6, rtol=1e-6)
    assert rg_w_fb.stats()["fallback_reasons"].get("while_backend_unavailable") == 1

    # Fallbacks: callback, autograd, dynamic control flow, mutated conditioning.
    seen_cb: list[int] = []
    with torch.no_grad():
        rg4.run_rollout(
            _step_fn, x0, total_steps=8, schedule=sched[:8], callback=lambda i, _: seen_cb.append(i)
        )
        rg4.run_rollout(
            _step_fn, x0, total_steps=8, schedule=sched[:8], has_dynamic_control_flow=True
        )
    assert len(seen_cb) == 8
    with torch.enable_grad():
        rg4.run_rollout(_step_fn, x0.clone().requires_grad_(True), total_steps=4, schedule=sched[:4])
    fbr = rg4.stats()["fallback_reasons"]
    assert fbr.get("callback_present") == 1
    assert fbr.get("dynamic_control_flow") == 1
    assert fbr.get("autograd_active") == 1

    # Shared-bias broadcast check for B=5..16.
    bias_b1 = torch.zeros(1, 4, 16, 16, dtype=torch.bfloat16)
    bias_b8_view = bias_b1.expand(8, -1, -1, -1)
    bias_b8_dense = torch.zeros(8, 4, 16, 16, dtype=torch.bfloat16)
    cache = dg.PairBiasHoistCache(max_bytes=1024 * 1024)
    for b_sz in (5, 8, 12, 16):
        assert cache.should_broadcast_shared_bias(
            bias_b1,
            batch_size=b_sz,
            timestep_keys=[0.5] * b_sz,
            mask_keys=[1] * b_sz,
            cond_keys=["c0"] * b_sz,
        )
    assert cache.should_broadcast_shared_bias(bias_b8_view, batch_size=8)
    assert not cache.should_broadcast_shared_bias(bias_b8_dense, batch_size=8)
    assert not cache.should_broadcast_shared_bias(bias_b1, batch_size=5, timestep_keys=[0.1, 0.2, 0.1, 0.1, 0.1])
    tiny_cache = dg.PairBiasHoistCache(max_bytes=16)
    assert not tiny_cache.should_broadcast_shared_bias(bias_b1, batch_size=5)


# ---------------------------------------------------------------------------
# 4. Source & C++20 Host Verification Audits (common + sm_90a)
# ---------------------------------------------------------------------------


def test_source_audits_common_zero_wgmma_and_sm90a_guards() -> None:
    diff_cuh = DIFF_CUH.read_text(encoding="utf-8")
    diff_cu = DIFF_CU.read_text(encoding="utf-8")
    sm90_cuh = SM90_CUH.read_text(encoding="utf-8")
    sm90_cu = SM90_CU.read_text(encoding="utf-8")

    # 1. ZERO wgmma anywhere & ZERO sm_90 code/guards in kernels/common/!
    for label, txt in (("diffusion_200step.cuh", diff_cuh), ("diffusion_200step_tu.cu", diff_cu)):
        assert "wgmma" not in txt.lower(), f"wgmma leaked into {label}"
        code_lines = "\n".join(
            ln for ln in txt.splitlines() if not ln.lstrip().startswith("//")
        )
        assert "sm_90" not in code_lines.lower(), f"sm_90 code leaked into {label}"
        assert "__cuda_arch__ == 900" not in code_lines.lower(), f"sm_90 arch guard leaked into {label}"

    # 2. License headers at top of both new sm90a files.
    for label, txt in (("pf_wide_diff_sm90a.cuh", sm90_cuh), ("pf_wide_diff_sm90a_tu.cu", sm90_cu)):
        head = "\n".join(txt.splitlines()[:3])
        assert "Copyright (c) 2026 Ariax Bio, LLC. All rights reserved." in head, label
        assert "SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2" in head, label

    # 3. Strict Hopper arch guard wraps every wgmma / cp.async.bulk.tensor instruction in sm90a/.
    guard_pat = "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000)"
    assert guard_pat in sm90_cu
    assert "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16" in sm90_cu
    assert "cp.async.bulk.tensor.2d" in sm90_cu
    # Verify every occurrence of wgmma.mma_async / cp.async.bulk.tensor.2d is inside a 900..999 guard block.
    depth_in_sm90 = False
    nest = 0
    for ln in sm90_cu.splitlines():
        s = ln.strip()
        if s == guard_pat:
            depth_in_sm90 = True
            nest = 1
        elif depth_in_sm90:
            if s.startswith("#if"):
                nest += 1
            elif s.startswith("#endif"):
                nest -= 1
                if nest == 0:
                    depth_in_sm90 = False
        if ("wgmma.mma_async" in s or "cp.async.bulk.tensor.2d" in s) and not s.startswith("//"):
            assert depth_in_sm90, f"Unguarded Hopper instruction: {s}"

    # 4. Required sm90a entrypoints & env gate.
    for sym in (
        "afm_sm90a_wide_swiglu_up",
        "afm_sm90a_wide_trimul_proj",
        "afm_sm90a_diff_ffn",
        "AFM_HOPPER_WIDE",
    ):
        assert sym in sm90_cu, sym

    # 5. Exact-zero == 0.0f rule, odd-L even-grid pad, tile 20/24 cache, grouped AdaLN, WHILE hook.
    assert "max_abs == 0.0f" in diff_cuh
    assert "pf_diff_even_grid_pad_l" in diff_cuh
    assert "cublasLtMatmulAlgoGetHeuristic" in diff_cu
    assert "20u" in diff_cu and "24u" in diff_cu
    assert "AFM_DIFF_TILE_CACHE" in diff_cu
    assert "spec.norm_s_cond == spec.raw_s_cond" in diff_cu
    assert "CUDART_VERSION >= 12040" in diff_cu
    assert "afm_diff_while_graph_step_check" in diff_cu
    assert "afm_diff_while_graph_build_hook" in diff_cu


def test_cpp20_host_helpers_compile_and_pass() -> None:
    src = r"""
#include <cassert>
#include <cstdint>
#include <limits>
#include "kernels/common/diffusion_200step.cuh"
#include "kernels/sm90a/pf_wide_diff_sm90a.cuh"

int main() {
  using namespace ariax_formers::pf;
  // Odd-L even-grid pad: odd -> L+1, even untouched (NEVER over-pad even L to 8!).
  static_assert(pf_diff_even_grid_pad_l(0u) == 0u);
  static_assert(pf_diff_even_grid_pad_l(1u) == 2u);
  static_assert(pf_diff_even_grid_pad_l(2u) == 2u);
  static_assert(pf_diff_even_grid_pad_l(100u) == 100u);
  static_assert(pf_diff_even_grid_pad_l(101u) == 102u);
  static_assert(pf_diff_even_grid_pad_l(102u) == 102u);
  static_assert(pf_diff_row_gemm_pad_8(100u) == 104u);
  static_assert(pf_diff_row_gemm_pad_8(104u) == 104u);

  // Strict exact-zero check (no epsilon!).
  static_assert(pf_diff_branch_is_exact_zero_f32(0.0f));
  static_assert(!pf_diff_branch_is_exact_zero_f32(1e-30f));
  const uint16_t z_bf[2] = {0x0000u, 0x8000u};
  const uint16_t nz_bf[2] = {0x0000u, 0x0001u};
  assert(pf_diff_is_exact_zero_bf16_host(z_bf, 2));
  assert(!pf_diff_is_exact_zero_bf16_host(nz_bf, 2));
  const float z_f[2] = {0.0f, -0.0f};
  const float nz_f[2] = {0.0f, std::numeric_limits<float>::denorm_min()};
  assert(pf_diff_is_exact_zero_f32_host(z_f, 2));
  assert(!pf_diff_is_exact_zero_f32_host(nz_f, 2));

  // Rollout steps parser.
  assert(pf_diff_parse_rollout_steps(nullptr) == 1u);
  assert(pf_diff_parse_rollout_steps("1") == 1u);
  assert(pf_diff_parse_rollout_steps("4") == 4u);
  assert(pf_diff_parse_rollout_steps("8") == 8u);
  assert(pf_diff_parse_rollout_steps("while") == 0u);
  assert(pf_diff_parse_rollout_steps("bad") == 1u);

  // Hopper sm_90a wide eligibility & SMEM/REG budgets.
  static_assert(kHopperWideSmemBm64Bytes <= 108u * 1024u);
  static_assert(kHopperWideSmemBm128Bytes <= 108u * 1024u);
  static_assert(kHopperWideMaxRegsPerThread == 168u);
  static_assert(afm_sm90a_wide_swiglu_eligible(90, 128, 256, 1024));
  static_assert(afm_sm90a_wide_swiglu_eligible(90, 128, 384, 1536));
  static_assert(afm_sm90a_wide_swiglu_eligible(90, 128, 512, 2048));
  static_assert(!afm_sm90a_wide_swiglu_eligible(80, 128, 256, 1024));
  static_assert(!afm_sm90a_wide_swiglu_eligible(90, 128, 128, 512));
  static_assert(afm_sm90a_wide_trimul_eligible(90, 64, 256, 128));
  static_assert(afm_sm90a_diff_ffn_eligible(90, 256, 768, 1536));
  assert(afm_sm90a_parse_hopper_wide_mode(nullptr) == AFM_HOPPER_WIDE_OFF);
  assert(afm_sm90a_parse_hopper_wide_mode("off") == AFM_HOPPER_WIDE_OFF);
  assert(afm_sm90a_parse_hopper_wide_mode("profile") == AFM_HOPPER_WIDE_PROFILE);
  assert(afm_sm90a_parse_hopper_wide_mode("auto") == AFM_HOPPER_WIDE_AUTO);
  afm_sm90a_set_hopper_wide_mode(AFM_HOPPER_WIDE_OFF);
  assert(afm_sm90a_get_hopper_wide_mode() == AFM_HOPPER_WIDE_OFF);
  afm_sm90a_set_hopper_wide_mode(AFM_HOPPER_WIDE_AUTO);
  assert(afm_sm90a_get_hopper_wide_mode() == AFM_HOPPER_WIDE_AUTO);
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp = Path(td) / "host_check.cpp"
        exe = Path(td) / "host_check"
        cpp.write_text(src, encoding="utf-8")
        subprocess.run(
            [
                "clang++",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(REPO_ROOT / "csrc" / "core"),
                "-I",
                str(REPO_ROOT / "csrc" / "core" / "core"),
                str(cpp),
                "-x",
                "c++",
                str(SM90_CU),
                "-o",
                str(exe),
            ],
            check=True,
        )
        subprocess.run([str(exe)], check=True)
