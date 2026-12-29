# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU regression tests for unfrozen eval() acceleration under no_grad / inference_mode."""
from __future__ import annotations

import copy
import importlib
import importlib.util
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
from ariax_formers.plugins import (
    boltz2 as boltz2_plugin,
    boltzgen as boltzgen_plugin,
    openfold3 as of3_plugin,
    protenix as protenix_plugin,
)
afm_convert = importlib.import_module("ariax_formers.torch.convert")
from ariax_formers.torch.weight_cache import (
    GLOBAL_BOLTZGEN_TENSOR_CACHE,
    TorchWeightSlabCache,
)

_TESTS_DIR = Path(__file__).resolve().parent


def _load_test_mod(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, _TESTS_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_H4 = _load_test_mod("_afm_t_h4_helpers", "test_h4_torch_folding_cpu.py")
_W6B = _load_test_mod("_afm_t_w6b_helpers", "test_w6b_verify_and_boltzgen.py")


def _init_unfrozen(mod: nn.Module, seed: int = 13) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "bias" in name:
                p.zero_()
            elif "norm" in name or "ln" in name:
                p.fill_(1.0)
            else:
                std = 0.15 / math.sqrt(max(1, p.shape[-1]))
                p.copy_(torch.randn(p.shape, generator=g) * std)
            p.requires_grad_(True)
    return mod.eval()


def _plugin_hits(plugin_name: str) -> int:
    stats = get_dispatch_stats()
    return int(stats.get("by_plugin", {}).get(plugin_name, {}).get("total_dispatches", 0))


def _plugin_declines(plugin_name: str) -> dict[str, int]:
    stats = get_dispatch_stats()
    out: dict[str, int] = {}
    for k, v in stats.get("by_plugin", {}).get(plugin_name, {}).get("declines", {}).items():
        reason = k.split(":", 1)[1] if ":" in k else k
        out[reason] = out.get(reason, 0) + int(v)
    return out


class _DictMSAModule(nn.Module):
    def __init__(
        self,
        *,
        flavor: str,
        c_m: int = 16,
        c_z: int = 128,
        c_opm: int = 4,
        h_tri: int = 4,
        d_tri: int = 32,
        h_msa: int = 2,
        d_msa: int = 8,
        msa_in: int = 6,
        s_in: int = 8,
    ) -> None:
        super().__init__()
        self.flavor = flavor
        if flavor == "boltz2":
            self.msa_proj = nn.Linear(msa_in, c_m, bias=False)
            self.s_proj = nn.Linear(s_in, c_m, bias=False)
            self.subsample_msa = False
            self.layers = nn.ModuleList(
                [_H4._MSABlock(c_m=c_m, c_z=c_z, c_opm=c_opm, h_tri=h_tri, d_tri=d_tri, h_msa=h_msa, d_msa=d_msa, opm_first=True, bias_after=True)]
            )
        elif flavor == "protenix":
            self.linear_no_bias_m = nn.Linear(msa_in, c_m, bias=False)
            self.linear_no_bias_s = nn.Linear(s_in, c_m, bias=False)
            self.enable_msa_subsampling = False
            self.layers = nn.ModuleList(
                [_H4._MSABlock(c_m=c_m, c_z=c_z, c_opm=c_opm, h_tri=h_tri, d_tri=d_tri, h_msa=h_msa, d_msa=d_msa, opm_first=True, bias_after=True)]
            )
        else:
            self.linear_no_bias_m = nn.Linear(msa_in, c_m, bias=False)
            self.linear_no_bias_s = nn.Linear(s_in, c_m, bias=False)
            self.subsample_msa = False
            self.layers = nn.ModuleList(
                [_H4._MSABlock(c_m=c_m, c_z=c_z, c_opm=c_opm, h_tri=h_tri, d_tri=d_tri, h_msa=h_msa, d_msa=d_msa, opm_first=True, bias_after=True, end_no_transpose=True, of3_names=True)]
            )

    def _run_layers(self, m: torch.Tensor, z: torch.Tensor, mm: torch.Tensor, pm: torch.Tensor) -> torch.Tensor:
        for blk in self.layers:
            m, z = blk(m, z, mm, pm)
        return z

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self.flavor == "boltz2":
            z, emb, feats = args[0], args[1], args[2]
            m = self.msa_proj(feats["msa"].to(dtype=self.msa_proj.weight.dtype))
            m = m + self.s_proj(emb.to(dtype=self.s_proj.weight.dtype)).unsqueeze(-3)
            mm = feats["msa_mask"]
            pm = feats["pair_mask"]
            return self._run_layers(m, z, mm, pm)
        feats, z, emb = args[0], args[1], args[2]
        m = self.linear_no_bias_m(feats["msa"].to(dtype=self.linear_no_bias_m.weight.dtype))
        m = m + self.linear_no_bias_s(emb.to(dtype=self.linear_no_bias_s.weight.dtype)).unsqueeze(-3)
        mm = feats["msa_mask"]
        pm = feats["pair_mask"]
        return self._run_layers(m, z, mm, pm)


@pytest.mark.parametrize(
    "name,plugin,factory,patch_kw",
    [
        ("boltz2", boltz2_plugin, lambda: _init_unfrozen(_H4._B2Pairformer(1, 128, 64)), {}),
        ("boltzgen", boltzgen_plugin, lambda: _init_unfrozen(_H4._BGPairformer(1, 128, 64)), {}),
        ("protenix", protenix_plugin, lambda: _init_unfrozen(_H4._PXPairformer(1, 128, 64)), {}),
        ("openfold3", of3_plugin, lambda: _init_unfrozen(_H4._OF3PairFormerStack(1, 128, 64)), {"version_hint": "0.5.0"}),
    ],
)
def test_folding_plugins_unfrozen_eval_nograd_inference_grad_and_mutation(
    name: str, plugin: Any, factory: Any, patch_kw: dict[str, Any]
):
    torch.manual_seed(17)
    reset_dispatch_stats()
    mod = factory()
    assert not mod.training
    assert all(p.requires_grad for p in mod.parameters())
    ref_mod = copy.deepcopy(mod)

    s = torch.randn(1, 4, 64) * 0.2
    z = torch.randn(1, 4, 4, 128) * 0.2
    sm = torch.ones(1, 4)
    pm = torch.ones(1, 4, 4)
    with torch.no_grad():
        ref_s, ref_z = ref_mod(s, z, sm, pm)

    cache = TorchWeightSlabCache()
    assert plugin.patch_module(mod, cache=cache, **patch_kw).active
    try:
        # 1) torch.no_grad() accelerates and hits slab cache on 2nd call.
        with torch.no_grad():
            got_s1, got_z1 = mod(s, z, sm, pm)
            got_s2, got_z2 = mod(s, z, sm, pm)
        assert _plugin_hits(name) == 2
        assert cache.stats()["misses"] == 1 and cache.stats()["hits"] == 1
        assert torch.allclose(got_s1, ref_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_z1, ref_z, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_s2, ref_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_z2, ref_z, atol=1e-4, rtol=1e-4)

        # 2) torch.inference_mode() accelerates with exact parity.
        with torch.inference_mode():
            inf_s, inf_z = mod(s, z, sm, pm)
        assert _plugin_hits(name) == 3
        assert torch.allclose(inf_s, ref_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(inf_z, ref_z, atol=1e-4, rtol=1e-4)

        # 3) Mask with requires_grad=True accelerates under no_grad/inference_mode
        #    and fails open with mask_requires_grad when autograd is enabled (even if params frozen).
        pm_req = pm.clone().requires_grad_(True)
        with torch.no_grad():
            ms_ng, mz_ng = mod(s, z, sm, pm_req)
        assert _plugin_hits(name) == 4
        assert torch.allclose(ms_ng, ref_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(mz_ng, ref_z, atol=1e-4, rtol=1e-4)

        with torch.inference_mode():
            _ = mod(s, z, sm, pm_req)
        assert _plugin_hits(name) == 5

        # 4) Grad-enabled call MUST fail open with param_requires_grad and preserve .grad.
        target_p = mod.layers[0].transition_z.fc3.weight
        target_p.grad = None
        gs, gz = mod(s, z, sm, pm)
        assert _plugin_hits(name) == 5
        assert _plugin_declines(name).get("param_requires_grad", 0) == 1
        (gs.sum() + gz.sum()).backward()
        assert target_p.grad is not None and torch.isfinite(target_p.grad).all()
        target_p.grad = None

        # 5) Frozen params + mask.requires_grad=True under grad-enabled MUST fail open.
        for p in mod.parameters():
            p.requires_grad_(False)
        _ = mod(s, z, sm, pm_req)
        assert _plugin_hits(name) == 5
        assert _plugin_declines(name).get("mask_requires_grad", 0) == 1
        for p in mod.parameters():
            p.requires_grad_(True)

        # 6) In-place weight mutation between two no_grad() calls invalidates slab cache.
        with torch.no_grad():
            target_p.add_(0.25)
            ref_mod.layers[0].transition_z.fc3.weight.add_(0.25)
            mut_ref_s, mut_ref_z = ref_mod(s, z, sm, pm)
            mut_got_s, mut_got_z = mod(s, z, sm, pm)
        assert _plugin_hits(name) == 6
        assert cache.stats()["misses"] == 2
        assert not torch.allclose(mut_got_z, ref_z, atol=1e-4)
        assert torch.allclose(mut_got_s, mut_ref_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(mut_got_z, mut_ref_z, atol=1e-4, rtol=1e-4)
    finally:
        plugin.unpatch_module(mod)


@pytest.mark.parametrize(
    "name,plugin,patch_kw",
    [
        ("boltz2", boltz2_plugin, {}),
        ("protenix", protenix_plugin, {}),
        ("openfold3", of3_plugin, {"version_hint": "0.5.0"}),
    ],
)
def test_dict_msa_unfrozen_eval_nograd_inference_and_grad(
    name: str, plugin: Any, patch_kw: dict[str, Any]
):
    torch.manual_seed(23)
    reset_dispatch_stats()
    mod = _init_unfrozen(_DictMSAModule(flavor=name))
    assert not mod.training and all(p.requires_grad for p in mod.parameters())
    ref_mod = copy.deepcopy(mod)

    z = torch.randn(1, 4, 4, 128) * 0.2
    emb = torch.randn(1, 4, 8) * 0.2
    msa = torch.randn(1, 3, 4, 6) * 0.2
    mm = torch.ones(1, 3, 4)
    pm = torch.ones(1, 4, 4)
    feats = {"msa": msa, "msa_mask": mm, "pair_mask": pm}

    def _call(m: nn.Module, z_t: torch.Tensor, e_t: torch.Tensor, f_d: dict[str, torch.Tensor]) -> torch.Tensor:
        if name == "boltz2":
            return m(z_t, e_t, f_d)
        return m(f_d, z_t, e_t)

    with torch.no_grad():
        ref_z = _call(ref_mod, z, emb, feats)

    cache = TorchWeightSlabCache()
    assert plugin.patch_module(mod, cache=cache, **patch_kw).active
    try:
        z_req = z.clone().requires_grad_(True)
        e_req = emb.clone().requires_grad_(True)
        feats_req = {
            "msa": msa.clone().requires_grad_(True),
            "msa_mask": mm.clone().requires_grad_(True),
            "pair_mask": pm.clone().requires_grad_(True),
        }
        with torch.no_grad():
            got_z = _call(mod, z_req, e_req, feats_req)
        assert _plugin_hits(name) == 1
        assert torch.allclose(got_z, ref_z, atol=1e-4, rtol=1e-4)

        with torch.inference_mode():
            inf_z = _call(mod, z_req, e_req, feats_req)
        assert _plugin_hits(name) == 2
        assert torch.allclose(inf_z, ref_z, atol=1e-4, rtol=1e-4)

        # Autograd enabled MUST fail open with param_requires_grad and preserve .grad.
        w = mod.msa_proj.weight if name == "boltz2" else mod.linear_no_bias_m.weight
        w.grad = None
        gz = _call(mod, z, emb, feats)
        assert _plugin_hits(name) == 2
        assert _plugin_declines(name).get("param_requires_grad", 0) == 1
        gz.sum().backward()
        assert w.grad is not None and torch.isfinite(w.grad).all()
    finally:
        plugin.unpatch_module(mod)


def test_boltzgen_standalone_ops_unfrozen_eval_nograd_inference_and_grad():
    torch.manual_seed(29)
    reset_dispatch_stats()
    GLOBAL_BOLTZGEN_TENSOR_CACHE.clear()

    # 1. MiniTriangularUpdate
    mt = _init_unfrozen(_W6B._ExactMiniTriMul(dim=16))
    mt_ref = copy.deepcopy(mt)
    x = torch.randn(1, 4, 4, 16) * 0.2
    mask = torch.ones(1, 4, 4)
    with torch.no_grad():
        ref_mt = mt_ref(x, mask=mask)
    assert boltzgen_plugin.patch_boltzgen_mini_trimul(mt).active
    try:
        with torch.no_grad():
            got_mt = mt(x.clone().requires_grad_(True), mask=mask.clone().requires_grad_(True))
        assert _plugin_hits("boltzgen") == 1
        assert torch.allclose(got_mt, ref_mt, atol=1e-4, rtol=1e-4)
        with torch.inference_mode():
            inf_mt = mt(x, mask=mask)
        assert _plugin_hits("boltzgen") == 2
        assert torch.allclose(inf_mt, ref_mt, atol=1e-4, rtol=1e-4)

        # Autograd on -> fail open & preserve grad.
        mt.p_out.weight.grad = None
        g_mt = mt(x, mask=mask)
        assert _plugin_hits("boltzgen") == 2
        assert _plugin_declines("boltzgen").get("requires_grad", 0) == 1
        g_mt.sum().backward()
        assert mt.p_out.weight.grad is not None and torch.isfinite(mt.p_out.weight.grad).all()

        # In-place mutation invalidates tensor cache cleanly.
        with torch.no_grad():
            mt.p_out.weight.add_(0.2)
            mt_ref.p_out.weight.add_(0.2)
            mut_ref = mt_ref(x, mask=mask)
            mut_got = mt(x, mask=mask)
        assert _plugin_hits("boltzgen") == 3
        assert torch.allclose(mut_got, mut_ref, atol=1e-4, rtol=1e-4)
    finally:
        boltzgen_plugin.unpatch_module(mt)

    # 2. ConditionedTransitionBlock
    reset_dispatch_stats()
    ct = _init_unfrozen(_W6B._ExactCondTrans(dim_a=16, dim_s=16, mult=2))
    ct_ref = copy.deepcopy(ct)
    a = torch.randn(1, 4, 16) * 0.2
    s = torch.randn(1, 4, 16) * 0.2
    with torch.no_grad():
        ref_ct = ct_ref(a, s)
    assert boltzgen_plugin.patch_boltzgen_cond_trans(ct).active
    try:
        with torch.no_grad():
            got_ct = ct(a.clone().requires_grad_(True), s.clone().requires_grad_(True))
        assert _plugin_hits("boltzgen") == 1
        assert torch.allclose(got_ct, ref_ct, atol=1e-4, rtol=1e-4)
        with torch.inference_mode():
            inf_ct = ct(a, s)
        assert _plugin_hits("boltzgen") == 2
        assert torch.allclose(inf_ct, ref_ct, atol=1e-4, rtol=1e-4)

        ct.b_to_a.weight.grad = None
        g_ct = ct(a, s)
        assert _plugin_hits("boltzgen") == 2
        assert _plugin_declines("boltzgen").get("requires_grad", 0) == 1
        g_ct.sum().backward()
        assert ct.b_to_a.weight.grad is not None and torch.isfinite(ct.b_to_a.weight.grad).all()
    finally:
        boltzgen_plugin.unpatch_module(ct)

    # 3. MiniformerModule (and MiniformerNoSeqModule)
    reset_dispatch_stats()
    mf = _init_unfrozen(_W6B.MiniformerModule(c_s=16, c_z=16, num_heads=4, n_layers=1))
    mf_ref = copy.deepcopy(mf)
    z = torch.randn(1, 4, 4, 16) * 0.2
    sm = torch.ones(1, 4)
    pm = torch.ones(1, 4, 4)
    with torch.no_grad():
        ref_ms, ref_mz = mf_ref(s, z, mask=sm, pair_mask=pm)
    assert boltzgen_plugin.patch_boltzgen_miniformer(mf).active
    try:
        with torch.no_grad():
            got_ms, got_mz = mf(s.clone().requires_grad_(True), z.clone().requires_grad_(True), mask=sm, pair_mask=pm)
        assert _plugin_hits("boltzgen") == 1
        assert torch.allclose(got_ms, ref_ms, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_mz, ref_mz, atol=1e-4, rtol=1e-4)
        with torch.inference_mode():
            inf_ms, inf_mz = mf(s, z, mask=sm, pair_mask=pm)
        assert _plugin_hits("boltzgen") == 2
        assert torch.allclose(inf_ms, ref_ms, atol=1e-4, rtol=1e-4)
        assert torch.allclose(inf_mz, ref_mz, atol=1e-4, rtol=1e-4)

        w = mf.layers[0].transition_z.b_to_a.weight if hasattr(mf.layers[0].transition_z, "b_to_a") else next(mf.parameters())
        w.grad = None
        g_ms, g_mz = mf(s, z, mask=sm, pair_mask=pm)
        assert _plugin_hits("boltzgen") == 2
        assert _plugin_declines("boltzgen").get("requires_grad", 0) == 1
        (g_ms.sum() + g_mz.sum()).backward()
        assert w.grad is not None and torch.isfinite(w.grad).all()
    finally:
        boltzgen_plugin.unpatch_module(mf)


def test_torch_convert_unfrozen_eval_nograd_inference_grad_and_mutation():
    torch.manual_seed(31)
    # 1. Pairformer stack
    mod = _init_unfrozen(_H4._B2Pairformer(n_blocks=1, c_z=128, c_s=64))
    ref_mod = copy.deepcopy(mod)
    s = torch.randn(1, 4, 64) * 0.2
    z = torch.randn(1, 4, 4, 128) * 0.2
    with torch.no_grad():
        ref_s, ref_z = ref_mod(s, z)

    cache = TorchWeightSlabCache()
    rep = afm_convert.convert(mod, verify=True, cache=cache)
    assert rep.total_converted == 1
    assert rep.converted[0].arch.requires_grad_mode == "eval_nograd_only"
    state = afm_convert._CONVERT_STATE[mod]
    try:
        with torch.no_grad():
            got_s1, got_z1 = mod(s, z)
            got_s2, got_z2 = mod(s, z)
        assert rep.stats()["native_hits"] == 2
        assert cache.stats()["misses"] == 1
        assert state.frozen_plan_fast_hits >= 1
        assert torch.allclose(got_s1, ref_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_z1, ref_z, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_s2, ref_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_z2, ref_z, atol=1e-4, rtol=1e-4)

        with torch.inference_mode():
            inf_s, inf_z = mod(s, z)
        assert rep.stats()["native_hits"] == 3
        assert torch.allclose(inf_s, ref_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(inf_z, ref_z, atol=1e-4, rtol=1e-4)

        # Autograd enabled -> immediate fail-open with param_requires_grad & exact .grad.
        target_p = mod.layers[0].transition_z.fc3.weight
        target_p.grad = None
        gz_out_s, gz_out_z = mod(s, z)
        assert rep.stats()["native_hits"] == 3
        assert state.last_fallback_reason == "param_requires_grad"
        (gz_out_s.sum() + gz_out_z.sum()).backward()
        assert target_p.grad is not None and torch.isfinite(target_p.grad).all()
        target_p.grad = None

        # In-place mutation between two no_grad() calls invalidates slab cache cleanly.
        with torch.no_grad():
            target_p.add_(0.25)
            ref_mod.layers[0].transition_z.fc3.weight.add_(0.25)
            mut_ref_s, mut_ref_z = ref_mod(s, z)
            mut_got_s, mut_got_z = mod(s, z)
        assert rep.stats()["native_hits"] == 4
        assert cache.stats()["misses"] == 2
        assert not torch.allclose(mut_got_z, ref_z, atol=1e-4)
        assert torch.allclose(mut_got_s, mut_ref_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(mut_got_z, mut_ref_z, atol=1e-4, rtol=1e-4)
    finally:
        afm_convert.unconvert(mod)

    # 2. Training mode STILL rejects up-front.
    mod_tr = _init_unfrozen(_H4._B2Pairformer(n_blocks=1, c_z=128, c_s=64)).train()
    rep_tr = afm_convert.convert(mod_tr)
    assert rep_tr.total_converted == 0 and rep_tr.total_rejected == 1
    assert rep_tr.rejected[0].reason == "training_mode"
    assert rep_tr.rejected[0].arch.requires_grad_mode == "trainable_fail_open"

    # 3. Convert wrappers for BoltzGen ConditionedTransitionBlock & MiniTriangularUpdate.
    ct = _init_unfrozen(_W6B._ExactCondTrans(dim_a=16, dim_s=16, mult=2))
    ct_ref = copy.deepcopy(ct)
    a = torch.randn(1, 4, 16) * 0.2
    sc = torch.randn(1, 4, 16) * 0.2
    with torch.no_grad():
        ref_ct = ct_ref(a, sc)
    rep_ct = afm_convert.convert(ct, verify=True)
    assert rep_ct.total_converted == 1
    assert rep_ct.converted[0].arch.requires_grad_mode == "eval_nograd_only"
    st_ct = afm_convert._CONVERT_STATE[ct]
    try:
        with torch.no_grad():
            got_ct = ct(a.clone().requires_grad_(True), sc.clone().requires_grad_(True))
        assert rep_ct.stats()["native_hits"] == 1
        assert torch.allclose(got_ct, ref_ct, atol=1e-4, rtol=1e-4)
        with torch.inference_mode():
            inf_ct = ct(a, sc)
        assert rep_ct.stats()["native_hits"] == 2
        assert torch.allclose(inf_ct, ref_ct, atol=1e-4, rtol=1e-4)
        ct.b_to_a.weight.grad = None
        g_ct = ct(a, sc)
        assert st_ct.last_fallback_reason == "param_requires_grad"
        g_ct.sum().backward()
        assert ct.b_to_a.weight.grad is not None and torch.isfinite(ct.b_to_a.weight.grad).all()
    finally:
        afm_convert.unconvert(ct)

    mt = _init_unfrozen(_W6B._ExactMiniTriMul(dim=16))
    mt_ref = copy.deepcopy(mt)
    x = torch.randn(1, 4, 4, 16) * 0.2
    mask = torch.ones(1, 4, 4)
    with torch.no_grad():
        ref_mt = mt_ref(x, mask=mask)
    rep_mt = afm_convert.convert(mt, verify=True)
    assert rep_mt.total_converted == 1
    assert rep_mt.converted[0].arch.requires_grad_mode == "eval_nograd_only"
    st_mt = afm_convert._CONVERT_STATE[mt]
    try:
        with torch.no_grad():
            got_mt = mt(x.clone().requires_grad_(True), mask=mask.clone().requires_grad_(True))
        assert rep_mt.stats()["native_hits"] == 1
        assert torch.allclose(got_mt, ref_mt, atol=1e-4, rtol=1e-4)
        with torch.inference_mode():
            inf_mt = mt(x, mask=mask)
        assert rep_mt.stats()["native_hits"] == 2
        assert torch.allclose(inf_mt, ref_mt, atol=1e-4, rtol=1e-4)
        mt.p_out.weight.grad = None
        g_mt = mt(x, mask=mask)
        assert st_mt.last_fallback_reason == "param_requires_grad"
        g_mt.sum().backward()
        assert mt.p_out.weight.grad is not None and torch.isfinite(mt.p_out.weight.grad).all()
    finally:
        afm_convert.unconvert(mt)
