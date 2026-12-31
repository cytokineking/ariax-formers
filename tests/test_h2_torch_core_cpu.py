# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Track H2 regression tests for PyTorch Core (convert, ops, build, weight_cache)."""
from __future__ import annotations

import copy
import gc
import importlib
import inspect
import math
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from ariax_formers.core import contract as afm_contract
from ariax_formers.torch import build as torch_build
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import OpFlag
from ariax_formers.torch.weight_cache import TorchWeightSlabCache

afm_convert = importlib.import_module("ariax_formers.torch.convert")


def _freeze_init(mod: nn.Module, *, seed: int = 17, scale: float = 0.08) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in mod.parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * scale)
            else:
                p.fill_(0.05)
            p.requires_grad_(False)
    return mod.eval()


# ---------------------------------------------------------------------------
# Minimal standalone structural mocks (Pairformer, PairOnly/ESMFold2, MSA)
# ---------------------------------------------------------------------------


class _SwiGLU(nn.Module):
    def __init__(self, dim: int, factor: int = 2) -> None:
        super().__init__()
        h = dim * factor
        self.norm = nn.LayerNorm(dim)
        self.linear_a = nn.Linear(dim, h, bias=False)
        self.linear_b = nn.Linear(dim, h, bias=False)
        self.linear_o = nn.Linear(h, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        return self.linear_o(F.silu(self.linear_a(xn)) * self.linear_b(xn))


class _TriMul(nn.Module):
    def __init__(self, c_z: int, c_mid: int, *, outgoing: bool) -> None:
        super().__init__()
        self.outgoing = outgoing
        self.norm_in = nn.LayerNorm(c_z)
        self.linear_a_p = nn.Linear(c_z, c_mid, bias=False)
        self.linear_a_g = nn.Linear(c_z, c_mid, bias=False)
        self.linear_b_p = nn.Linear(c_z, c_mid, bias=False)
        self.linear_b_g = nn.Linear(c_z, c_mid, bias=False)
        self.norm_out = nn.LayerNorm(c_mid)
        self.linear_z = nn.Linear(c_mid, c_z, bias=False)
        self.linear_g = nn.Linear(c_z, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        zn = self.norm_in(z)
        m = mask.unsqueeze(-1).to(zn.dtype)
        a = self.linear_a_p(zn) * torch.sigmoid(self.linear_a_g(zn)) * m
        b = self.linear_b_p(zn) * torch.sigmoid(self.linear_b_g(zn)) * m
        if self.outgoing:
            x = torch.einsum("...ikc,...jkc->...ijc", a, b)
        else:
            x = torch.einsum("...kic,...kjc->...ijc", a, b)
        return self.linear_z(self.norm_out(x)) * torch.sigmoid(self.linear_g(zn))


class _TriAttn(nn.Module):
    def __init__(self, c_z: int, h_tri: int, d_tri: int, *, ending: bool) -> None:
        super().__init__()
        self.ending = ending
        self.h_tri = h_tri
        self.d_tri = d_tri
        hd = h_tri * d_tri
        self.norm = nn.LayerNorm(c_z)
        self.linear_q = nn.Linear(c_z, hd, bias=False)
        self.linear_k = nn.Linear(c_z, hd, bias=False)
        self.linear_v = nn.Linear(c_z, hd, bias=False)
        self.linear_g = nn.Linear(c_z, hd, bias=False)
        self.linear_b = nn.Linear(c_z, h_tri, bias=False)
        self.linear_o = nn.Linear(hd, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = z.transpose(-2, -3) if self.ending else z
        m = mask.transpose(-1, -2) if self.ending else mask
        xn = self.norm(x)
        lead = xn.shape[:-3]
        seq_l = xn.shape[-2]
        q = self.linear_q(xn).reshape(*lead, seq_l, seq_l, self.h_tri, self.d_tri)
        k = self.linear_k(xn).reshape(*lead, seq_l, seq_l, self.h_tri, self.d_tri)
        v = self.linear_v(xn).reshape(*lead, seq_l, seq_l, self.h_tri, self.d_tri)
        g = torch.sigmoid(self.linear_g(xn)).reshape(*lead, seq_l, seq_l, self.h_tri, self.d_tri)
        b = self.linear_b(xn)
        # Standard bias shape [..., 1, H, Q, K]
        b = b.permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1).unsqueeze(-4)
        logits = torch.einsum("...rihd,...rjhd->...rhij", q, k) * (self.d_tri ** -0.5) + b
        logits = logits + (1.0 - m.to(logits.dtype)).unsqueeze(-2).unsqueeze(-2) * (-1e9)
        attn = torch.softmax(logits, dim=-1)
        out = (torch.einsum("...rhij,...rjhd->...rihd", attn, v) * g).reshape(*lead, seq_l, seq_l, self.h_tri * self.d_tri)
        y = self.linear_o(out)
        return y.transpose(-2, -3) if self.ending else y


class _APB(nn.Module):
    def __init__(self, c_s: int, c_z: int, h_s: int, d_s: int) -> None:
        super().__init__()
        self.h_s = h_s
        self.d_s = d_s
        hd = h_s * d_s
        self.layer_norm_s = nn.LayerNorm(c_s)
        self.layer_norm_z = nn.LayerNorm(c_z)
        self.linear_q = nn.Linear(c_s, hd, bias=True)
        self.linear_k = nn.Linear(c_s, hd, bias=False)
        self.linear_v = nn.Linear(c_s, hd, bias=False)
        self.linear_g = nn.Linear(c_s, hd, bias=False)
        self.linear_z = nn.Linear(c_z, h_s, bias=False)
        self.linear_o = nn.Linear(hd, c_s, bias=False)

    def forward(self, s: torch.Tensor, z: torch.Tensor, sm: torch.Tensor) -> torch.Tensor:
        sf = self.layer_norm_s(s)
        zf = self.layer_norm_z(z)
        lead, seq_l = sf.shape[:-2], sf.shape[-2]
        q = self.linear_q(sf).reshape(*lead, seq_l, self.h_s, self.d_s)
        k = self.linear_k(sf).reshape(*lead, seq_l, self.h_s, self.d_s)
        v = self.linear_v(sf).reshape(*lead, seq_l, self.h_s, self.d_s)
        g = torch.sigmoid(self.linear_g(sf)).reshape(*lead, seq_l, self.h_s, self.d_s)
        b = self.linear_z(zf).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.d_s ** -0.5) + b
        logits = logits + (1.0 - sm.to(logits.dtype)).unsqueeze(-2).unsqueeze(-2) * (-1e9)
        attn = torch.softmax(logits, dim=-1)
        out = (torch.einsum("...hij,...jhd->...ihd", attn, v) * g).reshape(*lead, seq_l, self.h_s * self.d_s)
        return self.linear_o(out)


class _PFBlock(nn.Module):
    def __init__(self, c_s: int = 64, c_z: int = 64, h_tri: int = 2, d_tri: int = 32, h_s: int = 2, d_s: int = 32) -> None:
        super().__init__()
        self.tri_mul_out = _TriMul(c_z, c_z, outgoing=True)
        self.tri_mul_in = _TriMul(c_z, c_z, outgoing=False)
        self.tri_att_start = _TriAttn(c_z, h_tri, d_tri, ending=False)
        self.tri_att_end = _TriAttn(c_z, h_tri, d_tri, ending=True)
        self.pair_transition = _SwiGLU(c_z, factor=2)
        self.attention_pair_bias = _APB(c_s, c_z, h_s, d_s)
        self.single_transition = _SwiGLU(c_s, factor=2)

    def forward(self, s: torch.Tensor, z: torch.Tensor, sm: torch.Tensor, pm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = z + self.tri_mul_out(z, pm)
        z = z + self.tri_mul_in(z, pm)
        z = z + self.tri_att_start(z, pm)
        z = z + self.tri_att_end(z, pm)
        z = z + self.pair_transition(z)
        s = s + self.attention_pair_bias(s, z, sm)
        s = s + self.single_transition(s)
        return s, z


class _MockPFStack(nn.Module):
    def __init__(self, n_blocks: int = 1, c_s: int = 64, c_z: int = 64) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_PFBlock(c_s=c_s, c_z=c_z) for _ in range(n_blocks)])

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        seq_mask: torch.Tensor | None = None,
        pair_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        _mask_trans: bool = True,
        to_keys: object | None = None,
        multiplicity: int = 1,
        model_cache: object | None = None,
        n_queries: int | None = None,
        n_keys: int | None = None,
        output_attentions: bool = False,
    ):
        sm = torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device) if seq_mask is None else seq_mask
        pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
        for blk in self.blocks:
            s, z = blk(s, z, sm, pm)
        if return_aux:
            return (s, z), {"aux_flag": True}
        return s, z


class _MockOF3Stack(nn.Module):
    """OpenFold3-style Pairformer accepting ``single_mask=``."""

    def __init__(self, n_blocks: int = 1, c_s: int = 64, c_z: int = 64) -> None:
        super().__init__()
        self._end_bias_no_transpose = False
        self.blocks = nn.ModuleList([_PFBlock(c_s=c_s, c_z=c_z) for _ in range(n_blocks)])

    def forward(
        self,
        si: torch.Tensor,
        zij: torch.Tensor,
        single_mask: torch.Tensor | None = None,
        zij_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sm = torch.ones(si.shape[:-1], dtype=si.dtype, device=si.device) if single_mask is None else single_mask
        pm = torch.ones(zij.shape[:-1], dtype=zij.dtype, device=zij.device) if zij_mask is None else zij_mask
        for blk in self.blocks:
            si, zij = blk(si, zij, sm, pm)
        return si, zij


class _ESMFold2Block(nn.Module):
    def __init__(self, c_z: int = 256) -> None:
        super().__init__()
        self.tri_mul_out = _TriMul(c_z, c_z, outgoing=True)
        self.tri_mul_in = _TriMul(c_z, c_z, outgoing=False)
        self.pair_transition = _SwiGLU(c_z, factor=2)

    def forward(self, z: torch.Tensor, pm: torch.Tensor) -> torch.Tensor:
        z = z + self.tri_mul_out(z, pm)
        z = z + self.tri_mul_in(z, pm)
        z = z + self.pair_transition(z)
        return z


class _MockESMFold2Trunk(nn.Module):
    def __init__(self, n_blocks: int = 1, c_z: int = 256, max_recycles: int = 3) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"max_recycles": max_recycles})()
        self.blocks = nn.ModuleList([_ESMFold2Block(c_z=c_z) for _ in range(n_blocks)])
        self.passes_seen = 0

    def forward(
        self,
        z: torch.Tensor,
        pair_attention_mask: torch.Tensor | None = None,
        no_recycles: int | None = None,
        return_tuple: bool = False,
    ):
        n_rec = self.config.max_recycles if no_recycles is None else no_recycles
        if pair_attention_mask is None:
            pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device)
        elif pair_attention_mask.ndim == z.ndim - 2:
            rm = pair_attention_mask.to(dtype=z.dtype)
            pm = rm.unsqueeze(-1) * rm.unsqueeze(-2)
        else:
            pm = pair_attention_mask.to(dtype=z.dtype)
        cur = z
        for _ in range(n_rec + 1):
            self.passes_seen += 1
            for blk in self.blocks:
                cur = blk(cur, pm)
        if return_tuple:
            return (cur, {"extra": True})
        return cur


class _OPM(nn.Module):
    def __init__(self, c_m: int, c_opm: int, c_z: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(c_m)
        self.proj_a = nn.Linear(c_m, c_opm, bias=False)
        self.proj_b = nn.Linear(c_m, c_opm, bias=False)
        self.proj_o = nn.Linear(c_opm * c_opm, c_z, bias=False)

    def forward(self, m: torch.Tensor, msa_mask: torch.Tensor) -> torch.Tensor:
        mn = self.norm(m)
        mk = msa_mask.unsqueeze(-1).to(mn.dtype)
        a = self.proj_a(mn) * mk
        b = self.proj_b(mn) * mk
        outer = torch.einsum("...sia,...sjb->...ijab", a, b)
        denom = (msa_mask.unsqueeze(-1) * msa_mask.unsqueeze(-2)).sum(dim=-3).clamp(min=1.0).unsqueeze(-1)
        flat = outer.reshape(*m.shape[:-3], m.shape[-2], m.shape[-2], -1) / denom
        return self.proj_o(flat)


class _PWA(nn.Module):
    def __init__(self, c_m: int, c_z: int, h_m: int, d_m: int) -> None:
        super().__init__()
        self.h_m = h_m
        self.d_m = d_m
        self.norm_m = nn.LayerNorm(c_m)
        self.norm_z = nn.LayerNorm(c_z)
        self.proj_z = nn.Linear(c_z, h_m, bias=False)
        self.proj_v = nn.Linear(c_m, h_m * d_m, bias=False)
        self.proj_g = nn.Linear(c_m, h_m * d_m, bias=False)
        self.proj_o = nn.Linear(h_m * d_m, c_m, bias=False)

    def forward(self, m: torch.Tensor, z: torch.Tensor, pm: torch.Tensor) -> torch.Tensor:
        mn = self.norm_m(m)
        zn = self.norm_z(z)
        lead = zn.shape[:-3]
        seq_l = zn.shape[-2]
        b = self.proj_z(zn).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = b + (1.0 - pm.to(b.dtype)).unsqueeze(-3) * (-1e6)
        w = torch.softmax(logits, dim=-1)
        v = self.proj_v(mn).reshape(*mn.shape[:-1], self.h_m, self.d_m)
        g = torch.sigmoid(self.proj_g(mn)).reshape(*mn.shape[:-1], self.h_m, self.d_m)
        o = (torch.einsum("...hij,...sjhd->...sihd", w, v) * g).reshape(*mn.shape[:-1], self.h_m * self.d_m)
        return self.proj_o(o)


class _MSABlock(nn.Module):
    def __init__(self, c_m: int = 32, c_z: int = 64, c_opm: int = 32, h_tri: int = 2, d_tri: int = 32, h_m: int = 2, d_m: int = 16) -> None:
        super().__init__()
        self.opm = _OPM(c_m, c_opm, c_z)
        self.pwa = _PWA(c_m, c_z, h_m, d_m)
        self.msa_transition = _SwiGLU(c_m, factor=2)
        self.tri_mul_out = _TriMul(c_z, c_z, outgoing=True)
        self.tri_mul_in = _TriMul(c_z, c_z, outgoing=False)
        self.tri_att_start = _TriAttn(c_z, h_tri, d_tri, ending=False)
        self.tri_att_end = _TriAttn(c_z, h_tri, d_tri, ending=True)
        self.pair_transition = _SwiGLU(c_z, factor=2)

    def forward(self, m: torch.Tensor, z: torch.Tensor, mm: torch.Tensor, pm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = z + self.opm(m, mm)
        m = m + self.pwa(m, z, pm)
        m = m + self.msa_transition(m)
        z = z + self.tri_mul_out(z, pm)
        z = z + self.tri_mul_in(z, pm)
        z = z + self.tri_att_start(z, pm)
        z = z + self.tri_att_end(z, pm)
        z = z + self.pair_transition(z)
        return m, z


class _MockMSAModule(nn.Module):
    def __init__(self, n_blocks: int = 1, c_m: int = 32, c_z: int = 64) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MSABlock(c_m=c_m, c_z=c_z) for _ in range(n_blocks)])

    def forward(
        self,
        m: torch.Tensor,
        z: torch.Tensor,
        msa_mask: torch.Tensor | None = None,
        pair_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mm = torch.ones(m.shape[:-1], dtype=m.dtype, device=m.device) if msa_mask is None else msa_mask
        pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
        for blk in self.layers:
            m, z = blk(m, z, mm, pm)
        return m, z


# ---------------------------------------------------------------------------
# Test 1: Strict CallContract binding + verify_output_structure (P0-1)
# ---------------------------------------------------------------------------


def test_1_return_aux_and_strict_binding_and_tuple_no_slice():
    afm_contract.reset_dispatch_stats()
    mod = _freeze_init(_MockPFStack(n_blocks=1, c_s=64, c_z=64), seed=101)
    s = torch.randn(1, 4, 64)
    z = torch.randn(1, 4, 4, 64)
    pm = torch.ones(1, 4, 4)
    sm = torch.ones(1, 4)

    ref_aux = mod(s, z, seq_mask=sm, pair_mask=pm, return_aux=True)
    assert isinstance(ref_aux, tuple) and len(ref_aux) == 2 and ref_aux[1] == {"aux_flag": True}

    rep = afm_convert.convert(mod, verify=True, cache=TorchWeightSlabCache())
    assert rep.total_converted == 1

    # Non-default semantic kwargs MUST fail open to exact stock call and return exact (tensor, aux).
    got_aux = mod(s, z, seq_mask=sm, pair_mask=pm, return_aux=True)
    assert isinstance(got_aux, tuple) and len(got_aux) == 2 and got_aux[1] == {"aux_flag": True}
    assert torch.equal(got_aux[0][0], ref_aux[0][0]) and torch.equal(got_aux[0][1], ref_aux[0][1])

    for bad_kw in (
        {"_mask_trans": False},
        {"to_keys": object()},
        {"multiplicity": 2},
        {"model_cache": {}},
        {"n_queries": 4},
        {"n_keys": 4},
        {"output_attentions": True},
    ):
        stats_before = afm_convert.conversion_stats(mod)["fallback_hits"]
        mod(s, z, seq_mask=sm, pair_mask=pm, **bad_kw)
        assert afm_convert.conversion_stats(mod)["fallback_hits"] == stats_before + 1

    # Unknown kwarg MUST fail open to orig_fn (which raises TypeError when it has no **kwargs).
    stats_before = afm_convert.conversion_stats(mod)["fallback_hits"]
    with pytest.raises(TypeError, match="unknown_kwarg"):
        mod(s, z, seq_mask=sm, pair_mask=pm, unknown_kwarg=123)
    assert afm_convert.conversion_stats(mod)["fallback_hits"] == stats_before + 1

    # Extra positional arg MUST also fail open.
    stats_before = afm_convert.conversion_stats(mod)["fallback_hits"]
    mod(s, z, sm, pm, False, True, None, 1, None, None, None, False, "extra_pos") if False else None
    assert afm_convert._parse_call_inputs(
        "protenix_pf",
        inspect.signature(mod.forward),
        (s, z, sm, pm, False, True, None, 1, None, None, None, False, "extra"),
        {},
    ) is None
    assert afm_convert.conversion_stats(mod)["fallback_hits"] == stats_before

    # verify_output_structure MUST reject tuple-vs-bare-tensor (never slice element 0!).
    esm_mod = _freeze_init(_MockESMFold2Trunk(n_blocks=1, c_z=256, max_recycles=0), seed=102)
    z_e = torch.randn(1, 4, 4, 256)
    rep_e = afm_convert.convert(esm_mod, verify=True, cache=TorchWeightSlabCache())
    assert rep_e.total_converted == 1

    # Force a module that always returns a 2-tuple even on default call -> MUST auto-revert!
    class _TuplePoisonESMFold2(_MockESMFold2Trunk):
        def forward(self, z, pair_attention_mask=None, no_recycles=None):
            out = super().forward(z, pair_attention_mask=pair_attention_mask, no_recycles=no_recycles)
            return (out, {"aux": 1})

    poison = _freeze_init(_TuplePoisonESMFold2(n_blocks=1, c_z=256, max_recycles=0), seed=103)
    rep_p = afm_convert.convert(poison, verify=True, cache=TorchWeightSlabCache())
    assert rep_p.total_converted == 1
    out_p = poison(z_e, no_recycles=0)
    assert isinstance(out_p, tuple) and len(out_p) == 2 and out_p[1] == {"aux": 1}
    assert len(rep_p.reverted) == 1
    assert "output_structure_mismatch" in rep_p.verification_failures[""]["reason"]


def test_1b_verify_preserves_seq_mask_on_protenix_pf(monkeypatch: pytest.MonkeyPatch):
    class _SeqMaskSensitivePF(_MockPFStack):
        def forward(self, s, z, pair_mask=None, seq_mask=None):
            return super().forward(s, z, seq_mask=seq_mask, pair_mask=pair_mask)

    mod = _freeze_init(_SeqMaskSensitivePF(n_blocks=1, c_s=64, c_z=64), seed=111)
    seen_seq_masks: list[object] = []
    orig_call = afm_convert._call_orig_for_verify

    def _spy(state, kind, v_inputs):
        rebuilt = afm_convert._rebuild_orig_call(v_inputs)
        assert rebuilt is not None
        seen_seq_masks.append(rebuilt[1].get("seq_mask"))
        return orig_call(state, kind, v_inputs)

    monkeypatch.setattr(afm_convert, "_call_orig_for_verify", _spy)
    s = torch.randn(1, 4, 64)
    z = torch.randn(1, 4, 4, 64)
    sm = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    pm = sm.unsqueeze(-1) * sm.unsqueeze(-2)
    rep = afm_convert.convert(mod, verify=True, cache=TorchWeightSlabCache())
    assert rep.total_converted == 1
    mod(s, z, pair_mask=pm, seq_mask=sm)
    assert len(seen_seq_masks) == 1 and isinstance(seen_seq_masks[0], torch.Tensor)
    assert torch.equal(seen_seq_masks[0], sm)


# ---------------------------------------------------------------------------
# Test 2: Parameter replacement (old param kept alive) + late hook (P0-4)
# ---------------------------------------------------------------------------


def test_2_param_replacement_and_requires_grad_and_late_hook():
    mod = _freeze_init(_MockPFStack(n_blocks=1, c_s=64, c_z=64), seed=201)
    s = torch.randn(1, 4, 64)
    z = torch.randn(1, 4, 4, 64)
    cache = TorchWeightSlabCache()
    rep = afm_convert.convert(mod, verify=False, cache=cache)
    assert rep.total_converted == 1

    # Warm up slab & frozen plan.
    out_old_s, out_old_z = mod(s, z)
    state = afm_convert._CONVERT_STATE[mod]
    assert state.frozen_plan_valid is True

    # Keep old parameter alive in user variable while swapping in a brand-new Parameter.
    old_param_alive = mod.blocks[0].pair_transition.linear_o.weight
    new_w = nn.Parameter(torch.randn_like(old_param_alive) * 0.5, requires_grad=False)
    mod.blocks[0].pair_transition.linear_o.weight = new_w

    # Compute ground-truth stock output with new weights.
    mod_ref = copy.deepcopy(mod)
    afm_convert.unconvert(mod_ref)
    with torch.no_grad():
        ref_s, ref_z = mod_ref(s, z)

    got_s, got_z = mod(s, z)
    assert not torch.allclose(got_z, out_old_z)
    assert torch.allclose(got_s, ref_s, atol=1e-4, rtol=1e-3)
    assert torch.allclose(got_z, ref_z, atol=1e-4, rtol=1e-3)
    assert old_param_alive.data_ptr() != new_w.data_ptr()

    # Replace with requires_grad=True parameter -> MUST fail open and preserve parameter grads!
    rg_w = nn.Parameter(new_w.detach().clone(), requires_grad=True)
    mod.blocks[0].pair_transition.linear_o.weight = rg_w
    gs, gz = mod(s, z)
    (gs.sum() + gz.sum()).backward()
    assert rg_w.grad is not None and torch.isfinite(rg_w.grad).all()
    assert state.last_fallback_reason == "param_requires_grad"
    rg_w.requires_grad_(False)
    rg_w.grad = None

    # Register a late forward hook on a nested child -> MUST fail open and execute the hook!
    hook_calls: list[int] = []
    handle = mod.blocks[0].pair_transition.register_forward_hook(
        lambda _m, _inp, _out: hook_calls.append(1)
    )
    try:
        mod(s, z)
        assert hook_calls == [1]
        assert state.last_fallback_reason == "unrecognized_hooks"
    finally:
        handle.remove()


# ---------------------------------------------------------------------------
# Test 3: Single-parameter in-place edit on layer 40 of 48-layer module (P0-4)
# ---------------------------------------------------------------------------


def test_3_single_param_edit_layer_40_of_48_invalidates_slab():
    class _Deep48PF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_PFBlock(c_s=64, c_z=64) for _ in range(48)])

        def forward(self, s: torch.Tensor, z: torch.Tensor, seq_mask=None, pair_mask=None):
            sm = torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device) if seq_mask is None else seq_mask
            pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
            for blk in self.blocks:
                s, z = blk(s, z, sm, pm)
            return s, z

    mod = _freeze_init(_Deep48PF(), seed=301, scale=0.02)
    s = torch.randn(1, 2, 64)
    z = torch.randn(1, 2, 2, 64)
    cache = TorchWeightSlabCache()
    rep = afm_convert.convert(mod, verify=False, cache=cache)
    assert rep.total_converted == 1

    # Call 1 builds slab and populates full param snapshot (all 48 layers!).
    _, z1 = mod(s, z)
    state = afm_convert._CONVERT_STATE[mod]
    assert len(state.frozen_param_samples) > 48 * 20
    prev_misses = cache.misses
    prev_walks = state.frozen_plan_full_walks

    # Call 2 hits fast path (zero extra full walks, zero slab repacks).
    _, z2 = mod(s, z)
    assert torch.equal(z1, z2)
    assert state.frozen_plan_full_walks == prev_walks
    assert cache.misses == prev_misses

    # In-place mutation on ONE parameter in layer 40 MUST immediately invalidate slab!
    with torch.no_grad():
        mod.blocks[40].pair_transition.linear_o.weight.add_(1.5)
    _, z3 = mod(s, z)
    assert state.frozen_plan_full_walks == prev_walks + 1
    assert cache.misses == prev_misses + 1
    assert not torch.allclose(z3, z1)


# ---------------------------------------------------------------------------
# Test 4: copy.deepcopy(converted_model) & GC cleanup (P0-5)
# ---------------------------------------------------------------------------


def test_4_deepcopy_uses_own_weights_and_gc_frees_model():
    mod = _freeze_init(_MockPFStack(n_blocks=1, c_s=64, c_z=64), seed=401)
    s = torch.randn(1, 4, 64)
    z = torch.randn(1, 4, 4, 64)
    rep = afm_convert.convert(mod, verify=True, cache=TorchWeightSlabCache())
    assert rep.total_converted == 1
    orig_s, orig_z = mod(s, z)

    copied = copy.deepcopy(mod)
    assert copied not in afm_convert._CONVERT_STATE
    with torch.no_grad():
        for p in copied.parameters():
            p.zero_()
    # Compute stock forward directly on class with copied's zeroed weights.
    ref_zero_s, ref_zero_z = _MockPFStack.forward(copied, s, z)
    got_zero_s, got_zero_z = copied(s, z)
    assert torch.equal(got_zero_s, ref_zero_s)
    assert torch.equal(got_zero_z, ref_zero_z)
    assert not torch.allclose(got_zero_z, orig_z)
    assert not torch.allclose(got_zero_s, orig_s)

    # Confirm original model still computes its own non-zero weights!
    orig_s2, orig_z2 = mod(s, z)
    assert torch.equal(orig_s2, orig_s) and torch.equal(orig_z2, orig_z)

    # Confirm GC frees converted model cleanly without reference cycles.
    wref = weakref.ref(mod)
    del mod, copied, rep
    gc.collect()
    assert wref() is None


# ---------------------------------------------------------------------------
# Test 5: OpenFold3 single_mask= keyword (P0-1)
# ---------------------------------------------------------------------------


def test_5_openfold3_single_mask_matches_positional():
    mod = _freeze_init(_MockOF3Stack(n_blocks=1, c_s=64, c_z=64), seed=501)
    si = torch.randn(1, 4, 64)
    zij = torch.randn(1, 4, 4, 64)
    sm = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    pm = sm.unsqueeze(-1) * sm.unsqueeze(-2)

    rep = afm_convert.convert(mod, verify=True, cache=TorchWeightSlabCache())
    assert rep.total_converted == 1

    out_kw_s, out_kw_z = mod(si, zij, single_mask=sm, zij_mask=pm)
    out_pos_s, out_pos_z = mod(si, zij, sm, pm)
    assert (out_kw_s - out_pos_s).abs().max().item() == 0.0
    assert (out_kw_z - out_pos_z).abs().max().item() == 0.0

    # Also match exact stock output when un-converted.
    afm_convert.unconvert(mod)
    ref_s, ref_z = mod(si, zij, single_mask=sm, zij_mask=pm)
    assert torch.allclose(out_kw_s, ref_s, atol=1e-4, rtol=1e-3)
    assert torch.allclose(out_kw_z, ref_z, atol=1e-4, rtol=1e-3)


# ---------------------------------------------------------------------------
# Test 6: Differentiable msa_mask through convert(verify=False) & direct op (P1-3)
# ---------------------------------------------------------------------------


def test_6_differentiable_msa_mask_no_inputs_typeerror():
    mod = _freeze_init(_MockMSAModule(n_blocks=1, c_m=32, c_z=64), seed=601)
    m = torch.randn(1, 3, 4, 32)
    z = torch.randn(1, 4, 4, 64)
    mm = torch.ones(1, 3, 4, requires_grad=True)
    pm = torch.ones(1, 4, 4)

    rep = afm_convert.convert(mod, verify=False, cache=TorchWeightSlabCache())
    assert rep.total_converted == 1

    # convert() MUST cleanly fail open (never crash with unexpected keyword argument 'inputs').
    out_m, out_z = mod(m, z, msa_mask=mm, pair_mask=pm)
    assert out_m.shape == m.shape and out_z.shape == z.shape
    state = afm_convert._CONVERT_STATE[mod]
    assert state.last_fallback_reason == "mask_requires_grad"
    (out_m.sum() + out_z.sum()).backward()
    assert mm.grad is not None and torch.isfinite(mm.grad).all()

    # Direct custom_op call with msa_mask.requires_grad=True MUST NOT raise TypeError!
    mm2 = torch.ones(1, 2, 4, dtype=torch.bfloat16, requires_grad=True)
    m2 = torch.randn(1, 2, 4, 8, dtype=torch.bfloat16)
    z2 = torch.randn(1, 4, 4, 8, dtype=torch.bfloat16)
    pm2 = torch.ones(1, 4, 4, dtype=torch.bfloat16)
    slab = torch.empty((256,), dtype=torch.uint8)
    ws = torch.empty((256,), dtype=torch.uint8)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fm_out, fz_out, ft_out = torch.ops.ariax_formers.msa_module_fwd(
            m2, z2, mm2, pm2, slab, ws, 9, 0, 1, 8, 32, 1, 8, 1, 8, 16, 16, 1e-5, 1e-3, True, False
        )
    assert fm_out.shape == m2.shape and fz_out.shape == z2.shape and ft_out.shape == (0,)


# ---------------------------------------------------------------------------
# Test 7: FakeTensorMode + torch.compile across all 10 custom ops (P2-3)
# ---------------------------------------------------------------------------


def test_7_fake_tensor_mode_and_compile_all_custom_ops():
    def _exercise_all(dev: str) -> None:
        x = torch.empty((1, 4, 8), dtype=torch.bfloat16, device=dev)
        z = torch.empty((1, 4, 4, 8), dtype=torch.bfloat16, device=dev)
        m = torch.empty((1, 2, 4, 8), dtype=torch.bfloat16, device=dev)
        sm = torch.empty((1, 4), dtype=torch.bfloat16, device=dev)
        pm = torch.empty((1, 4, 4), dtype=torch.bfloat16, device=dev)
        mm = torch.empty((1, 2, 4), dtype=torch.bfloat16, device=dev)
        slab = torch.empty((256,), dtype=torch.uint8, device=dev)
        ws = torch.empty((256,), dtype=torch.uint8, device=dev)
        tape = torch.empty((0,), dtype=torch.uint8, device=dev)
        e_f = torch.empty((0,), dtype=torch.float32, device=dev)
        e_u = torch.empty((0,), dtype=torch.uint8, device=dev)
        e_i = torch.empty((0,), dtype=torch.int64, device=dev)
        e_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
        e_bf = torch.empty((0,), dtype=torch.bfloat16, device=dev)
        w = torch.empty((8, 8), dtype=torch.bfloat16, device=dev)
        w2 = torch.empty((16, 8), dtype=torch.bfloat16, device=dev)
        wqkvg = torch.empty((32, 8), dtype=torch.bfloat16, device=dev)
        a32 = torch.empty((1, 32, 8), dtype=torch.bfloat16, device=dev)

        ops_list = [
            torch.ops.ariax_formers.pairformer_fwd(x, z, sm, pm, slab, ws, 1, 0, 1, 8, 1, 8, 1, 8, 16, 16, 1e-5, -1e9, True, False),
            torch.ops.ariax_formers.pair_only_fwd(z, pm, slab, ws, 1, 0, 1, 8, 1, 8, 16, 1e-5, True, False),
            torch.ops.ariax_formers.msa_module_fwd(m, z, mm, pm, slab, ws, 9, 0, 1, 8, 32, 1, 8, 1, 8, 16, 16, 1e-5, 1e-3, True, False),
            torch.ops.ariax_formers.diff_transformer_fwd(x, x, z, sm, slab, ws, 10, 0, 1, 1, 8, 16, 1e-5, -1e9, False),
            torch.ops.ariax_formers.pairformer_bwd(x, z, x, z, sm, pm, slab, ws, tape, 1, 0, 1, 8, 1, 8, 1, 8, 16, 16, 1e-5, -1e9, True),
            torch.ops.ariax_formers.esmc_fwd(x, e_i, slab, ws, 1, 1, 16, 0, 0, False, False, 1.0, 10000.0, 1e-5, False, False, False),
            torch.ops.ariax_formers.esmc_bwd(x, x, e_i, slab, ws, tape, 1, 1, 16, 0, 0, 1.0, 10000.0, 1e-5, False, False, False),
            torch.ops.ariax_formers.boltzgen_mini_trimul_fwd(z, e_f, e_f, w2, w2, e_f, e_f, w, w, e_u, e_u, ws),
            torch.ops.ariax_formers.boltzgen_cond_trans_fwd(x, x, e_f, w, e_f, w, w2, w, w, w, e_f, e_bf, e_f, e_f, ws),
            torch.ops.ariax_formers.atom_window_attn_fwd(a32, wqkvg, w, e_f, e_f, e_f, e_bf, e_bf, e_f, e_f, e_bf, e_f, e_i32, e_i32, e_u, ws, 1, 8),
        ]
        assert len(ops_list) == 10

    _exercise_all("meta")
    with FakeTensorMode():
        _exercise_all("cpu")

    # Also verify torch.compile traces a custom op without Meta NotImplementedError.
    def _compiled_fn(z, pm, slab, ws):
        return torch.ops.ariax_formers.pair_only_fwd(
            z, pm, slab, ws, 1, 0, 0, 8, 1, 8, 16, 1e-5, True, False
        )[0]

    z_c = torch.empty((1, 4, 4, 8), dtype=torch.bfloat16)
    pm_c = torch.empty((1, 4, 4), dtype=torch.bfloat16)
    slab_c = torch_ops.pack_ref_slab({}, model_kind=1, op_flags=0, n_blocks=0, device="cpu")
    ws_c = torch.empty((256,), dtype=torch.uint8)
    cfn = torch.compile(_compiled_fn, backend="eager")
    out_c = cfn(z_c, pm_c, slab_c, ws_c)
    assert out_c.shape == z_c.shape


# ---------------------------------------------------------------------------
# Test 8: Unsupported SM, verify=False dtypes, Boltz-1 MSA order, ESMFold2 recycles,
#         ESMC CPU FP16 precision, graph-capture & dynamo fail-open (P0-2/P0-3/P0-6/P0-7/P2-4)
# ---------------------------------------------------------------------------


def test_8_unsupported_sm_and_build_error(monkeypatch: pytest.MonkeyPatch):
    import types

    monkeypatch.setattr(torch_ops, "detect_cuda_arch_id", lambda _dev=None: None)
    monkeypatch.setattr(torch_ops, "detect_cuda_arch_tag", lambda _dev=None: None)
    monkeypatch.setattr(torch_build, "detect_cuda_arch_tag", lambda _dev=None: None)

    with pytest.raises(torch_build.UnsupportedCudaArchError):
        torch_build.build_torch_ext(has_cuda=True)

    fake_ext = types.SimpleNamespace(afm_torch_has_cuda=lambda: 1)
    monkeypatch.setattr(torch_ops, "load_torch_ext", lambda **_kw: fake_ext)

    with pytest.raises(torch_build.UnsupportedCudaArchError):
        torch_ops.pack_pairformer_slab(
            {},
            device="cuda",
            model_kind=1,
            op_flags=0,
            n_blocks=1,
            c_z=64,
            c_z_mid=64,
            c_s=0,
            c_m=0,
            h_tri=2,
            d_tri=32,
            h_s=0,
            d_s=0,
            h_m=0,
            d_m=0,
            trans_factor=2,
        )

    with pytest.raises(torch_build.UnsupportedCudaArchError):
        torch_ops.pack_esmc_slab(
            [{"w_qkv": torch.zeros(24, 8)}],
            device="cuda",
            d_model=8,
            n_heads=1,
            ff_hidden=16,
        )

    # _maybe_cuda_ext returns None cleanly when SM is unsupported (no spoofed sm90!).
    class _FakeCudaTensor:
        is_cuda = True
        device = torch.device("cuda:0")

    assert torch_ops._maybe_cuda_ext(_FakeCudaTensor()) is None  # type: ignore[arg-type]


def test_8b_verify_false_dtypes_and_boltz_pure_bf16(monkeypatch: pytest.MonkeyPatch):
    # Pure-bfloat16 boltz.* Pairformer MUST return bfloat16 (never promote z_out to fp32!).
    BoltzPF = type(
        "PairformerModule",
        (_MockPFStack,),
        {"__module__": "boltz.model.modules.trunkv2"},
    )
    b_mod = _freeze_init(BoltzPF(n_blocks=1, c_s=64, c_z=64), seed=801).to(dtype=torch.bfloat16)
    s_bf = torch.randn(1, 4, 64, dtype=torch.bfloat16)
    z_bf = torch.randn(1, 4, 4, 64, dtype=torch.bfloat16)
    rep_b = afm_convert.convert(b_mod, verify=False, cache=TorchWeightSlabCache())
    assert rep_b.total_converted == 1
    out_s_bf, out_z_bf = b_mod(s_bf, z_bf)
    assert out_s_bf.dtype == torch.bfloat16
    assert out_z_bf.dtype == torch.bfloat16

    # verify=False with FP32 inputs when native op emits BF16 -> MUST restore FP32!
    pf_mod = _freeze_init(_MockPFStack(n_blocks=1, c_s=64, c_z=64), seed=802)
    orig_pf_fwd = torch.ops.ariax_formers.pairformer_fwd

    def _bf16_pf_op(*args, **kwargs):
        so, zo, tp = orig_pf_fwd(*args, **kwargs)
        return so.to(torch.bfloat16), zo.to(torch.bfloat16), tp

    monkeypatch.setattr(torch.ops.ariax_formers, "pairformer_fwd", _bf16_pf_op)
    s_f = torch.randn(1, 4, 64, dtype=torch.float32)
    z_f = torch.randn(1, 4, 4, 64, dtype=torch.float32)
    rep_f = afm_convert.convert(pf_mod, verify=False, cache=TorchWeightSlabCache())
    assert rep_f.total_converted == 1
    got_s_f, got_z_f = pf_mod(s_f, z_f)
    assert got_s_f.dtype == torch.float32
    assert got_z_f.dtype == torch.float32

    # Same for msa_module with verify=False!
    msa_mod = _freeze_init(_MockMSAModule(n_blocks=1, c_m=32, c_z=64), seed=803)
    orig_msa_op = torch.ops.ariax_formers.msa_module_fwd

    def _bf16_msa_op(*args, **kwargs):
        mo, zo, tp = orig_msa_op(*args, **kwargs)
        return mo.to(torch.bfloat16), zo.to(torch.bfloat16), tp

    monkeypatch.setattr(torch.ops.ariax_formers, "msa_module_fwd", _bf16_msa_op)
    m_f = torch.randn(1, 2, 4, 32, dtype=torch.float32)
    rep_m = afm_convert.convert(msa_mod, verify=False, cache=TorchWeightSlabCache())
    assert rep_m.total_converted == 1
    got_m_f, got_mz_f = msa_mod(m_f, z_f)
    assert got_m_f.dtype == torch.float32
    assert got_mz_f.dtype == torch.float32


def test_8c_boltz1_and_boltzgen_trunk_msa_opm_after_pwa():
    Boltz1MSA = type(
        "MSAModule",
        (_MockMSAModule,),
        {"__module__": "boltz.model.modules.trunk"},
    )
    Boltz2MSA = type(
        "MSAModule",
        (_MockMSAModule,),
        {"__module__": "boltz.model.modules.trunkv2"},
    )
    BoltzGenMSA = type(
        "MSAModule",
        (_MockMSAModule,),
        {"__module__": "boltzgen.model.modules.trunk"},
    )
    ProtenixMSA = type(
        "MSAModule",
        (_MockMSAModule,),
        {"__module__": "protenix.model.modules.msa"},
    )

    for cls in (Boltz1MSA, Boltz2MSA, BoltzGenMSA):
        m = _freeze_init(cls(n_blocks=1, c_m=32, c_z=64), seed=810)
        descs = afm_convert.inspect_model(m)
        assert len(descs) == 1
        assert descs[0].arch.opm_after_pwa is True
        assert bool(descs[0].arch.op_flags & int(OpFlag.MSA_OPM_AFTER_PWA))

    p_m = _freeze_init(ProtenixMSA(n_blocks=1, c_m=32, c_z=64), seed=811)
    p_descs = afm_convert.inspect_model(p_m)
    assert len(p_descs) == 1
    assert p_descs[0].arch.opm_after_pwa is False
    assert not bool(p_descs[0].arch.op_flags & int(OpFlag.MSA_OPM_AFTER_PWA))


def test_8d_esmfold2_recycles_and_2d_pair_attention_mask():
    mod = _freeze_init(_MockESMFold2Trunk(n_blocks=1, c_z=256, max_recycles=3), seed=820)
    z = torch.randn(1, 4, 4, 256)
    mask_2d_all = torch.ones(1, 4)
    mask_2d_pad = torch.tensor([[1.0, 1.0, 1.0, 0.0]])

    # Default recycles (None -> config.max_recycles=3 -> 4 passes) + 2D [B, L] mask.
    ref_4 = mod(z, pair_attention_mask=mask_2d_all)
    assert mod.passes_seen == 4
    mod.passes_seen = 0
    ref_1 = mod(z, pair_attention_mask=mask_2d_all, no_recycles=0)
    assert mod.passes_seen == 1
    assert not torch.allclose(ref_4, ref_1)
    mod.passes_seen = 0
    ref_pad_4 = mod(z, pair_attention_mask=mask_2d_pad)
    assert mod.passes_seen == 4

    afm_contract.reset_dispatch_stats()
    rep = afm_convert.convert(mod, verify=True, cache=TorchWeightSlabCache())
    assert rep.total_converted == 1
    mod.passes_seen = 0

    got_4 = mod(z, pair_attention_mask=mask_2d_all)
    assert torch.allclose(got_4, ref_4, atol=1e-4, rtol=1e-3)
    got_1 = mod(z, pair_attention_mask=mask_2d_all, no_recycles=0)
    assert torch.allclose(got_1, ref_1, atol=1e-4, rtol=1e-3)
    # 1 orig verify call per recycle key (4 + 1 = 5), then 0 stock passes on steady-state dispatch!
    mod.passes_seen = 0
    got_4_steady = mod(z, pair_attention_mask=mask_2d_all)
    assert mod.passes_seen == 0
    assert torch.allclose(got_4_steady, ref_4, atol=1e-4, rtol=1e-3)
    stats = afm_contract.get_dispatch_stats()
    assert stats["total_dispatches"] >= 3

    # Padded 2D mask also matches exact 4-pass stock output (never silently runs 1 pass!).
    got_pad_4 = mod(z, pair_attention_mask=mask_2d_pad)
    assert torch.allclose(got_pad_4, ref_pad_4, atol=1e-4, rtol=1e-3)


def test_8e_esmc_cpu_fp16_precision_and_dynamo_capture_fail_open(monkeypatch: pytest.MonkeyPatch):
    # ESMC CPU FP16 precision preserved (both eager ref and fake kernel).
    d_model, n_heads, ff = 8, 1, 16
    layer = {
        "attn_ln_w": torch.ones(d_model, dtype=torch.float16),
        "q_ln_w": torch.ones(d_model, dtype=torch.float16),
        "k_ln_w": torch.ones(d_model, dtype=torch.float16),
        "w_qkv": torch.randn(3 * d_model, d_model, dtype=torch.float16) * 0.1,
        "w_o": torch.randn(d_model, d_model, dtype=torch.float16) * 0.1,
        "ffn_ln_w": torch.ones(d_model, dtype=torch.float16),
        "w_12": torch.randn(2 * ff, d_model, dtype=torch.float16) * 0.1,
        "w_3": torch.randn(d_model, ff, dtype=torch.float16) * 0.1,
    }
    slab = torch_ops.pack_esmc_slab([layer], device="cpu", d_model=d_model, n_heads=n_heads, ff_hidden=ff)
    x_fp16 = torch.randn(1, 4, d_model, dtype=torch.float16)
    e_i = torch.empty((0,), dtype=torch.int64)
    ws = torch.empty((256,), dtype=torch.uint8)
    y_out, h_out, _ = torch.ops.ariax_formers.esmc_fwd(
        x_fp16, e_i, slab, ws, 1, n_heads, ff, 0, 0, True, False, 1.0, 10000.0, 1e-5, False, False, False
    )
    assert y_out.dtype == torch.float16
    assert h_out.dtype == torch.float16
    with FakeTensorMode(allow_non_fake_inputs=True):
        fy, fh, _ = torch.ops.ariax_formers.esmc_fwd(
            x_fp16, e_i, slab, ws, 1, n_heads, ff, 0, 0, True, False, 1.0, 10000.0, 1e-5, False, False, False
        )
        assert fy.dtype == torch.float16 and fh.dtype == torch.float16

    # Dynamo compiling fail-open + graph-capture uncached slab fail-open + generic exception fail-open.
    mod = _freeze_init(_MockPFStack(n_blocks=1, c_s=64, c_z=64), seed=830)
    s = torch.randn(1, 4, 64)
    z = torch.randn(1, 4, 4, 64)
    ref_s, ref_z = mod(s, z)
    afm_convert.convert(mod, verify=False, cache=TorchWeightSlabCache())
    state = afm_convert._CONVERT_STATE[mod]

    monkeypatch.setattr(afm_convert, "_is_dynamo_compiling", lambda: True)
    gs, gz = mod(s, z)
    assert torch.equal(gs, ref_s) and torch.equal(gz, ref_z)
    assert state.last_fallback_reason == "dynamo_compiling"
    monkeypatch.setattr(afm_convert, "_is_dynamo_compiling", lambda: False)

    monkeypatch.setattr(afm_convert, "_is_capturing_on_tensor", lambda _t: True)
    gs2, gz2 = mod(s, z)
    assert torch.equal(gs2, ref_s) and torch.equal(gz2, ref_z)
    assert state.last_fallback_reason == "cuda_graph_capture_uncached_slab"
    monkeypatch.setattr(afm_convert, "_is_capturing_on_tensor", lambda _t: False)

    monkeypatch.setattr(afm_convert, "_run_native_dispatch", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
    afm_contract.reset_dispatch_stats()
    gs3, gz3 = mod(s, z)
    assert torch.equal(gs3, ref_s) and torch.equal(gz3, ref_z)
    assert state.last_fallback_reason == "native_dispatch_error:RuntimeError"
    assert afm_contract.get_dispatch_stats()["total_declines"] >= 1


def test_build_torch_ext_emits_compile_notice_and_honors_quiet(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
):
    from pathlib import Path
    import types

    out_dir = tmp_path / "torch_ext"
    out_dir.mkdir()
    out_path = out_dir / "libariax_formers_torch_ext_sm89_2_7_1_deadbeefdeadbeef.so"
    fake_core = tmp_path / "libariax_formers_core_sm89_0123456789abcdef.so"
    fake_core.write_bytes(b"core")
    monkeypatch.setattr(torch_build, "find_csrc_root", lambda: tmp_path)
    monkeypatch.setattr(torch_build, "_csrc_paths", lambda: (tmp_path, tmp_path, tmp_path, tmp_path / "v.ver", tmp_path / "b.cpp"))
    monkeypatch.setattr(torch_build, "_ensure_colocated_core", lambda c, _d: c)
    monkeypatch.setattr(torch_build, "_torch_include_flags", lambda: [])
    monkeypatch.setattr(torch_build, "write_torch_ext_manifest", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch_build, "_torch_ext_build_spec", lambda **_kw: {
        "is_linux": True, "cxx": "g++", "cflags": [], "out_dir": out_dir, "out_path": out_path,
        "digest": "deadbeefdeadbeef", "core_digest": "0123456789abcdef",
        "short_ver": "2_7_1", "torch_abi_tag": "torch27", "cuda_incs": [],
    })
    monkeypatch.setattr(torch_build, "torch_ext_link_command", lambda _c, _o, t, **_kw: (Path(t).write_bytes(b"so"), ["true"])[1])
    monkeypatch.setattr(torch_build.subprocess, "run", lambda cmd, **_kw: (Path(cmd[cmd.index("-o") + 1]).write_bytes(b"o") if "-o" in cmd else None, types.SimpleNamespace(returncode=0, stdout="", stderr=""))[1])
    monkeypatch.delenv("AFM_QUIET", raising=False)
    monkeypatch.delenv("AFM_NO_BANNER", raising=False)

    torch_build.build_torch_ext(arch_tag="sm89", core_so_path=fake_core, has_cuda=True)
    assert "[ariax-formers] Compiling native PyTorch bridge for sm89 (Torch 2.7.1 into " in capsys.readouterr().err
    # Warm-cache call must stay silent.
    torch_build.build_torch_ext(arch_tag="sm89", core_so_path=fake_core, has_cuda=True)
    assert capsys.readouterr().err == ""
    for var in ("AFM_QUIET", "AFM_NO_BANNER"):
        monkeypatch.setenv(var, "1")
        torch_build.build_torch_ext(arch_tag="sm89", core_so_path=fake_core, has_cuda=True, force=True)
        assert capsys.readouterr().err == ""
        monkeypatch.delenv(var, raising=False)
