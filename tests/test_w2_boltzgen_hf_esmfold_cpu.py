# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Wave-2/3 CPU unit tests for BoltzGen, HF-ESMFold plugins & benchmark CLI."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import types
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.plugins import boltzgen as bg_plugin
from ariax_formers.plugins import hf_esmfold as hf_plugin
from ariax_formers.torch import OpFlag, TorchWeightSlabCache

# ---------------------------------------------------------------------------
# 2. BoltzGen plugin tests (real layout + all 3 verified quirk guards!)
# ---------------------------------------------------------------------------


class _BGTransition(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(dim, hidden, bias=False)
        self.fc3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = self.norm(x.float())
        return self.fc3(F.silu(self.fc1(xf)) * self.fc2(xf)).to(x.dtype)


class _BGTriMul(nn.Module):
    def __init__(self, dim: int, *, outgoing: bool) -> None:
        super().__init__()
        self.outgoing = outgoing
        self.norm_in = nn.LayerNorm(dim)
        self.p_in = nn.Linear(dim, 2 * dim, bias=False)
        self.g_in = nn.Linear(dim, 2 * dim, bias=False)
        self.norm_out = nn.LayerNorm(dim)
        self.p_out = nn.Linear(dim, dim, bias=False)
        self.g_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        xi = self.norm_in(x.float())
        gated = F.linear(xi, self.p_in.weight.float()) * torch.sigmoid(F.linear(xi, self.g_in.weight.float()))
        gated = gated * mask.float().unsqueeze(-1)
        a, b = torch.chunk(gated, 2, dim=-1)
        tri = torch.einsum("...ikc,...jkc->...ijc", a, b) if self.outgoing else torch.einsum("...kic,...kjc->...ijc", a, b)
        tri = F.layer_norm(tri, (tri.shape[-1],), self.norm_out.weight.float(), self.norm_out.bias.float(), self.norm_out.eps)
        return (F.linear(tri, self.p_out.weight.float()) * torch.sigmoid(F.linear(xi, self.g_out.weight.float()))).to(x.dtype)


class _BGTriAttn(nn.Module):
    def __init__(self, c_z: int, h: int, d: int, *, starting: bool) -> None:
        super().__init__()
        self.starting = starting
        self.h = h
        self.d = d
        self.layer_norm = nn.LayerNorm(c_z)
        self.linear = nn.Linear(c_z, h, bias=False)
        self.mha = nn.Module()
        self.mha.linear_q = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_k = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_v = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_g = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_o = nn.Linear(h * d, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        zw = z if self.starting else z.transpose(-3, -2)
        pm = mask.float() if self.starting else mask.float().transpose(-2, -1)
        zf = self.layer_norm(zw.float())
        lead, seq_len = zf.shape[:-3], zf.shape[-2]
        q = F.linear(zf, self.mha.linear_q.weight.float()).reshape(*lead, seq_len, seq_len, self.h, self.d)
        k = F.linear(zf, self.mha.linear_k.weight.float()).reshape(*lead, seq_len, seq_len, self.h, self.d)
        v = F.linear(zf, self.mha.linear_v.weight.float()).reshape(*lead, seq_len, seq_len, self.h, self.d)
        g = torch.sigmoid(F.linear(zf, self.mha.linear_g.weight.float())).reshape(*lead, seq_len, seq_len, self.h, self.d)
        b = F.linear(zf, self.linear.weight.float()).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (self.d ** -0.5) + b.unsqueeze(-4)
        logits = logits + (1.0 - pm.unsqueeze(-2).unsqueeze(-2)) * -1e9
        out = torch.einsum("...ihqk,...ikhd->...iqhd", torch.softmax(logits, dim=-1), v) * g
        out = F.linear(out.reshape(*lead, seq_len, seq_len, self.h * self.d), self.mha.linear_o.weight.float())
        return (out if self.starting else out.transpose(-3, -2)).to(z.dtype)


class _BGAttentionPairBias(nn.Module):
    def __init__(self, c_s: int, c_z: int, h: int, *, use_qk_norm: bool = False) -> None:
        super().__init__()
        self.h = h
        self.d = c_s // h
        self.use_qk_norm = use_qk_norm
        self.proj_q = nn.Linear(c_s, c_s, bias=True)
        self.proj_k = nn.Linear(c_s, c_s, bias=False)
        self.proj_v = nn.Linear(c_s, c_s, bias=False)
        self.proj_g = nn.Linear(c_s, c_s, bias=False)
        self.proj_z = nn.Sequential(nn.LayerNorm(c_z), nn.Linear(c_z, h, bias=False))
        self.proj_o = nn.Linear(c_s, c_s, bias=False)

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        lead, seq_len = s.shape[:-2], s.shape[-2]
        sf = s.float()
        q = F.linear(sf, self.proj_q.weight.float(), self.proj_q.bias.float()).reshape(*lead, seq_len, self.h, self.d)
        k = F.linear(sf, self.proj_k.weight.float()).reshape(*lead, seq_len, self.h, self.d)
        v = F.linear(sf, self.proj_v.weight.float()).reshape(*lead, seq_len, self.h, self.d)
        g = torch.sigmoid(F.linear(sf, self.proj_g.weight.float())).reshape(*lead, seq_len, self.h, self.d)
        zf = self.proj_z[0](z.float())
        b = F.linear(zf, self.proj_z[1].weight.float()).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.d ** -0.5) + b
        logits = logits + (1.0 - mask.float().unsqueeze(-2).unsqueeze(-2)) * -1e6
        out = torch.einsum("...hij,...jhd->...ihd", torch.softmax(logits, dim=-1), v) * g
        return F.linear(out.reshape(*lead, seq_len, self.h * self.d), self.proj_o.weight.float()).to(s.dtype)


class _BGPairformerLayer(nn.Module):
    def __init__(self, c_s: int, c_z: int, h_s: int = 2, h_tri: int = 2, d_tri: int = 8, post_layer_norm: bool = False, use_qk_norm: bool = False):
        super().__init__()
        self.post_layer_norm = post_layer_norm
        self.pre_norm_s = nn.LayerNorm(c_s)
        self.attention = _BGAttentionPairBias(c_s, c_z, h_s, use_qk_norm=use_qk_norm)
        self.tri_mul_out = _BGTriMul(c_z, outgoing=True)
        self.tri_mul_in = _BGTriMul(c_z, outgoing=False)
        self.tri_att_start = _BGTriAttn(c_z, h_tri, d_tri, starting=True)
        self.tri_att_end = _BGTriAttn(c_z, h_tri, d_tri, starting=False)
        self.transition_z = _BGTransition(c_z, c_z * 2)
        self.transition_s = _BGTransition(c_s, c_s * 2)
        self.s_post_norm = nn.LayerNorm(c_s) if post_layer_norm else nn.Identity()

    def forward(self, s, z, mask, pair_mask):
        z = z + self.tri_mul_out(z, pair_mask)
        z = z + self.tri_mul_in(z, pair_mask)
        z = z + self.tri_att_start(z, pair_mask)
        z = z + self.tri_att_end(z, pair_mask)
        z = z + self.transition_z(z)
        s = s + self.attention(self.pre_norm_s(s), z, mask)
        s = s + self.transition_s(s)
        s = self.s_post_norm(s)
        return s, z


class _BGPairformer(nn.Module):
    def __init__(self, c_s: int = 16, c_z: int = 16, post_layer_norm: bool = False, use_qk_norm: bool = False):
        super().__init__()
        self.post_layer_norm = post_layer_norm
        self.layers = nn.ModuleList([_BGPairformerLayer(c_s, c_z, post_layer_norm=post_layer_norm, use_qk_norm=use_qk_norm)])

    def forward(self, s, z, mask, pair_mask):
        for layer in self.layers:
            s, z = layer(s, z, mask, pair_mask)
        return s, z


def test_boltzgen_patch_numerical_and_unpatch():
    torch.manual_seed(7)
    mod = _BGPairformer(c_s=16, c_z=16, post_layer_norm=False).eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    s = torch.randn((1, 5, 16))
    z = torch.randn((1, 5, 5, 16))
    mask = torch.ones((1, 5))
    pair_mask = torch.ones((1, 5, 5))
    ref_s, ref_z = mod(s, z, mask, pair_mask)

    cache = TorchWeightSlabCache()
    res = bg_plugin.patch_module(mod, cache=cache)
    assert res.active is True and res.reason == "patched_pairformer"
    got_s, got_z = mod(s, z, mask, pair_mask)
    assert torch.allclose(got_s, ref_s, atol=1e-4, rtol=1e-4)
    assert torch.allclose(got_z, ref_z, atol=1e-4, rtol=1e-4)

    un = bg_plugin.unpatch_module(mod)
    assert un.active is False


def test_boltzgen_quirk_guards():
    # 1. s_post_norm non-Identity (post_layer_norm=True) must fail open cleanly.
    post_ln = _BGPairformer(post_layer_norm=True).eval()
    ok, reason = bg_plugin.check_boltzgen_compatibility(post_ln)
    assert ok is False and reason == "s_post_norm_not_identity"
    assert bg_plugin.patch_module(post_ln).active is False
    with pytest.raises(ValueError, match="s_post_norm_not_identity"):
        bg_plugin.patch_module(post_ln, strict=True)

    # Even if top-level flag is False, non-Identity s_post_norm on layer 0 rejects!
    sneaky = _BGPairformer(post_layer_norm=False).eval()
    sneaky.layers[0].s_post_norm = nn.LayerNorm(16)
    assert bg_plugin.check_boltzgen_compatibility(sneaky) == (False, "s_post_norm_not_identity")

    # 2. MiniTriangularUpdate / MiniformerModule / MiniformerNoSeqModule NEVER patched.
    class MiniTriangularUpdate(nn.Module):
        def __init__(self, dim: int = 16):
            super().__init__()
            self.norm_in = nn.LayerNorm(dim)
            self.p_in = nn.Linear(dim, dim, bias=False)
            self.g_in = nn.Linear(dim, dim, bias=False)
            self.norm_out = nn.LayerNorm(dim // 2)
            self.p_out = nn.Linear(dim // 2, dim, bias=False)
            self.g_out = nn.Linear(dim // 2, dim, bias=False)

    class MiniformerModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Module()])
            self.layers[0].triangular = MiniTriangularUpdate(16)

    mini = MiniformerModule().eval()
    assert bg_plugin.detect_boltzgen_module(mini) is None
    assert bg_plugin.patch_module(mini).reason == "miniformer_or_mini_trimul_unsupported"
    assert bg_plugin.patch_module(MiniTriangularUpdate(16)).active is False

    # 3. Double-gated lucidrains ConditionedTransitionBlock NEVER patched.
    class SwiGLU(nn.Module):
        def forward(self, x):
            a, b = x.chunk(2, dim=-1)
            return F.silu(a) * b

    class ConditionedTransitionBlock(nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.swish_gate = nn.Sequential(nn.Linear(d, d * 4, bias=False), SwiGLU())
            self.a_to_b = nn.Linear(d, d * 2, bias=False)
            self.b_to_a = nn.Linear(d * 2, d, bias=False)

    class DiffusionTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            blk = nn.Module()
            blk.transition = ConditionedTransitionBlock(16)
            self.layers = nn.ModuleList([blk])

    dt = DiffusionTransformer().eval()
    assert bg_plugin.detect_boltzgen_diffusion_module(dt) == (False, "boltzgen_double_gated_transition_unsupported")
    assert bg_plugin.patch_module(dt).reason == "boltzgen_double_gated_transition_unsupported"

    # 4. QK-norm APB rejected cleanly.
    qkn = _BGPairformer(use_qk_norm=True).eval()
    assert bg_plugin.check_boltzgen_compatibility(qkn) == (False, "apb_qk_norm_unsupported")


# ---------------------------------------------------------------------------
# 3. HF-ESMFold plugin tests (C_z=128, bias=1, ReLU + 3 CUDAGraph unblockers)
# ---------------------------------------------------------------------------


class _HFNoItemTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    def item(self):
        raise AssertionError("Zero-.item() contract violated in HF-ESMFold mask/residx handling!")


class _HFEsmFoldTriMul(nn.Module):
    def __init__(self, c_z: int = 128, *, outgoing: bool = True) -> None:
        super().__init__()
        self.outgoing = outgoing
        self.layer_norm_in = nn.LayerNorm(c_z)
        self.layer_norm_out = nn.LayerNorm(c_z)
        self.linear_a_p = nn.Linear(c_z, c_z, bias=True)
        self.linear_a_g = nn.Linear(c_z, c_z, bias=True)
        self.linear_b_p = nn.Linear(c_z, c_z, bias=True)
        self.linear_b_g = nn.Linear(c_z, c_z, bias=True)
        self.linear_g = nn.Linear(c_z, c_z, bias=True)
        self.linear_z = nn.Linear(c_z, c_z, bias=True)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        zf = self.layer_norm_in(z.float())
        a = self.linear_a_p(zf) * torch.sigmoid(self.linear_a_g(zf))
        b = self.linear_b_p(zf) * torch.sigmoid(self.linear_b_g(zf))
        if mask is not None:
            pm = mask.float().unsqueeze(-1)
            a, b = a * pm, b * pm
        tri = torch.einsum("...ikc,...jkc->...ijc", a, b) if self.outgoing else torch.einsum("...kic,...kjc->...ijc", a, b)
        tri = self.layer_norm_out(tri)
        return (self.linear_z(tri) * torch.sigmoid(self.linear_g(zf))).to(z.dtype)


class _HFEsmFoldTriAttn(nn.Module):
    def __init__(self, c_z: int = 128, h: int = 4, d: int = 32, *, starting: bool = True) -> None:
        super().__init__()
        self.starting = starting
        self.h = h
        self.d = d
        self.layer_norm = nn.LayerNorm(c_z)
        self.linear = nn.Linear(c_z, h, bias=False)
        self.mha = nn.Module()
        self.mha.linear_q = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_k = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_v = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_g = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_o = nn.Linear(h * d, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        zw = z if self.starting else z.transpose(-3, -2)
        pm = (torch.ones(z.shape[:-1]) if mask is None else mask.float())
        if not self.starting:
            pm = pm.transpose(-2, -1)
        zf = self.layer_norm(zw.float())
        lead, seq_len = zf.shape[:-3], zf.shape[-2]
        q = self.mha.linear_q(zf).reshape(*lead, seq_len, seq_len, self.h, self.d)
        k = self.mha.linear_k(zf).reshape(*lead, seq_len, seq_len, self.h, self.d)
        v = self.mha.linear_v(zf).reshape(*lead, seq_len, seq_len, self.h, self.d)
        g = torch.sigmoid(self.mha.linear_g(zf)).reshape(*lead, seq_len, seq_len, self.h, self.d)
        b = self.linear(zf).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (self.d ** -0.5) + b.unsqueeze(-4)
        logits = logits + (1.0 - pm.unsqueeze(-2).unsqueeze(-2)) * -1e9
        out = torch.einsum("...ihqk,...ikhd->...iqhd", torch.softmax(logits, dim=-1), v) * g
        out = self.mha.linear_o(out.reshape(*lead, seq_len, seq_len, self.h * self.d))
        return (out if self.starting else out.transpose(-3, -2)).to(z.dtype)


class EsmFoldResidueMLP(nn.Module):
    def __init__(self, dim: int = 128, inner: int = 512) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, inner), nn.ReLU(), nn.Linear(inner, dim), nn.Dropout(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class _HFEsmFoldBlock(nn.Module):
    def __init__(self, c_z: int = 128) -> None:
        super().__init__()
        self.tri_mul_out = _HFEsmFoldTriMul(c_z, outgoing=True)
        self.tri_mul_in = _HFEsmFoldTriMul(c_z, outgoing=False)
        self.tri_att_start = _HFEsmFoldTriAttn(c_z, h=4, d=32, starting=True)
        self.tri_att_end = _HFEsmFoldTriAttn(c_z, h=4, d=32, starting=False)
        self.mlp_pair = EsmFoldResidueMLP(c_z, c_z * 4)

    def forward(self, sequence_state: torch.Tensor, pairwise_state: torch.Tensor, mask: torch.Tensor | None = None):
        pm = None if mask is None else mask[:, :, None] * mask[:, None, :]
        z = pairwise_state
        z = z + self.tri_mul_out(z, mask=pm)
        z = z + self.tri_mul_in(z, mask=pm)
        z = z + self.tri_att_start(z, mask=pm)
        z = z + self.tri_att_end(z, mask=pm)
        z = self.mlp_pair(z)
        return sequence_state, z


class _HFEsmFoldTrunk(nn.Module):
    def __init__(self, c_z: int = 128) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(num_recycles=2)
        self.blocks = nn.ModuleList([_HFEsmFoldBlock(c_z)])
        self.seen_recycles: list[int] = []

    def forward(self, seq_feats, pair_feats, true_aa, residx, mask, no_recycles=None):
        self.seen_recycles.append(int(no_recycles))
        s, z = seq_feats, pair_feats
        for _ in range(int(no_recycles)):
            for blk in self.blocks:
                s, z = blk(s, z, mask=mask)
        return {"s_s": s, "s_z": z}


def test_hf_esmfold_patch_unpatch_and_unblockers(monkeypatch):
    torch.manual_seed(11)
    hf_plugin.reset_hf_esmfold_stats()
    trunk = _HFEsmFoldTrunk(c_z=128).eval()
    for p in trunk.parameters():
        p.requires_grad_(False)

    # Confirm ESMFold v1 spec (TRIMUL_HAS_BIAS=1, TRANS_SWIGLU=0) and reject C_z=256 (ESMFold2).
    spec = hf_plugin.detect_hf_esmfold_block(trunk.blocks[0])
    assert spec is not None
    assert spec.c_z == 128 and spec.h_tri == 4 and spec.d_tri == 32
    assert bool(spec.op_flags & int(OpFlag.TRIMUL_HAS_BIAS)) is True
    assert bool(spec.op_flags & int(OpFlag.TRANS_SWIGLU)) is False
    assert hf_plugin.detect_hf_esmfold_block(_HFEsmFoldBlock(c_z=256)) is None

    s = torch.randn((1, 4, 32))
    z = torch.randn((1, 4, 4, 128))
    mask = _HFNoItemTensor(torch.ones((1, 4)))
    residx = _HFNoItemTensor(torch.arange(4).unsqueeze(0))

    ref = trunk(s, z, None, residx, mask, no_recycles=2)

    cache = TorchWeightSlabCache()
    res = hf_plugin.patch_module(trunk, cache=cache)
    assert res.active is True and res.reason == "patched_trunk"

    got1 = trunk(s, z, None, residx, mask, no_recycles=2)
    got2 = trunk(s, z, None, residx, mask, no_recycles=2)
    assert torch.allclose(got1["s_z"], ref["s_z"], atol=1e-4, rtol=1e-4)
    assert torch.allclose(got2["s_z"], ref["s_z"], atol=1e-4, rtol=1e-4)

    # New L=5 triggers a second graph-cache entry keyed by L.
    s5 = torch.randn((1, 5, 32))
    z5 = torch.randn((1, 5, 5, 128))
    m5 = _HFNoItemTensor(torch.ones((1, 5)))
    _ = trunk(s5, z5, None, None, m5, no_recycles=2)
    st = hf_plugin.get_hf_esmfold_stats()
    assert st["graph_captures"] == 2 and st["graph_hits"] == 1
    assert st["pair_stack_calls"] == 6  # 3 calls * 2 recycles
    assert st["static_recycle_loops"] == 3
    assert st["zero_item_mask_builds"] > 0

    # Module-level patch_hf_esmfold / unpatch_hf_esmfold via mock sys.modules.
    hf_mod = types.ModuleType("transformers.models.esm.modeling_esmfold")
    hf_mod.EsmFoldingTrunk = _HFEsmFoldTrunk
    orig_cls_fwd = _HFEsmFoldTrunk.forward
    monkeypatch.setitem(sys.modules, "transformers", types.ModuleType("transformers"))
    monkeypatch.setitem(sys.modules, "transformers.models", types.ModuleType("transformers.models"))
    monkeypatch.setitem(sys.modules, "transformers.models.esm", types.ModuleType("transformers.models.esm"))
    monkeypatch.setitem(sys.modules, "transformers.models.esm.modeling_esmfold", hf_mod)
    assert hf_plugin.patch_hf_esmfold().active is True
    assert hf_plugin.unpatch_hf_esmfold().active is False
    assert _HFEsmFoldTrunk.forward is orig_cls_fwd

    assert hf_plugin.unpatch_module(trunk).active is False
