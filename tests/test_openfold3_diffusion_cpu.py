# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""OpenFold3 token diffusion: real projection names, sample axis and mask semantics."""

from __future__ import annotations

import sys
import types

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
from ariax_formers.plugins import boltz2, openfold3


_PATH = "openfold3.core.model.layers.diffusion_transformer"


class _AdaLN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm_a = nn.LayerNorm(16, elementwise_affine=False)
        self.layer_norm_s = nn.LayerNorm(8, bias=False)
        self.linear_g = nn.Linear(8, 16)
        self.linear_s = nn.Linear(8, 16, bias=False)

    def forward(self, a, s):
        sn = self.layer_norm_s(s)
        return self.layer_norm_a(a) * self.linear_g(sn).sigmoid() + self.linear_s(sn)


def _block():
    block = nn.Module()
    block.attention_pair_bias = att = nn.Module()
    att.use_ada_layer_norm = True
    att.inf = 1e9
    att.layer_norm_a = _AdaLN()
    att.linear_ada_out = nn.Linear(8, 16)
    att.layer_norm_z = nn.LayerNorm(8, bias=False)
    att.linear_z = nn.Linear(8, 2, bias=False)
    att.mha = mha = nn.Module()
    mha.no_heads, mha.c_hidden, mha.gating = 2, 8, True
    for name in "qkvgo":
        setattr(mha, "linear_" + name, nn.Linear(16, 16, bias=name == "q"))
    block.conditioned_transition = tr = nn.Module()
    tr.layer_norm = _AdaLN()
    tr.linear_g = nn.Linear(8, 16)
    tr.swiglu = nn.Module()
    tr.swiglu.linear_a = nn.Linear(16, 32, bias=False)
    tr.swiglu.linear_b = nn.Linear(16, 32, bias=False)
    tr.swiglu.swish = nn.SiLU()
    tr.linear_out = nn.Linear(32, 16, bias=False)
    return block


class _Stack(nn.Module):
    __module__ = _PATH

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_block(), _block()])

    def forward(
        self,
        a,
        s,
        z,
        mask=None,
        use_deepspeed_evo_attention=False,
        use_cueq_triangle_kernels=False,
        use_triton_triangle_kernels=False,
        use_lma=False,
        use_high_precision_attention=False,
        _mask_trans=True,
    ):
        for block in self.blocks:
            att, tr = block.attention_pair_bias, block.conditioned_transition
            h = att.layer_norm_a(a, s)
            mha = att.mha
            q, k, v = [
                proj(h).unflatten(-1, (2, 8)).transpose(-2, -3)
                for proj in (mha.linear_q, mha.linear_k, mha.linear_v)
            ]
            bias = att.linear_z(att.layer_norm_z(z)).movedim(-1, -3)
            if mask is not None:
                bias = bias + att.inf * (mask[..., None, None, :] - 1)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            out = out.transpose(-2, -3).flatten(-2) * mha.linear_g(h).sigmoid()
            a = a + mha.linear_o(out) * att.linear_ada_out(s).sigmoid()
            h = tr.layer_norm(a, s)
            ff = F.silu(tr.swiglu.linear_a(h)) * tr.swiglu.linear_b(h)
            update = tr.linear_out(ff) * tr.linear_g(s).sigmoid()
            a = a + (update * mask[..., None] if _mask_trans and mask is not None else update)
        return a


@pytest.fixture
def stack(monkeypatch):
    torch.manual_seed(31)
    fake = types.ModuleType(_PATH)
    fake.DiffusionTransformer = _Stack
    for path in openfold3.PLUGIN.trigger_modules:
        monkeypatch.setitem(sys.modules, path, fake if path == _PATH else types.ModuleType(path))
    reset_dispatch_stats()
    try:
        assert openfold3.patch_openfold3().active
        yield _Stack().eval()
    finally:
        openfold3.unpatch_openfold3()
        reset_dispatch_stats()


def _dispatches():
    return get_dispatch_stats()["dispatches"].get("openfold3:diff_transformer_fwd:cpu", 0)


@torch.no_grad()
def test_openfold3_diffusion_sample_axis_and_cache(stack):
    a, s, z = torch.randn(1, 3, 5, 16), torch.randn(1, 1, 5, 8), torch.randn(1, 1, 5, 5, 8)
    mask = torch.ones(1, 1, 5)
    orig = _Stack.forward.__wrapped__
    ref = orig(stack, a, s, z, mask)
    torch.testing.assert_close(stack(a=a, s=s, z=z, mask=mask, _mask_trans=True), ref)
    assert _dispatches() == 1
    for tensor in (z, stack.blocks[1].conditioned_transition.linear_g.bias):
        tensor.neg_()
        changed = orig(stack, a, s, z)
        assert not torch.allclose(ref, changed)
        torch.testing.assert_close(stack(a, s, z), changed)
        ref = changed
    assert _dispatches() == 3
    # Independent queries are not additional samples of the same pair tensor.
    batch = (a.expand(2, -1, -1, -1), s, torch.randn(2, 1, 5, 5, 8))
    torch.testing.assert_close(stack(*batch), orig(stack, *batch))
    assert _dispatches() == 3


@torch.no_grad()
def test_openfold3_diffusion_mask_trans_and_guards(stack):
    a, s, z = torch.randn(2, 5, 16), torch.randn(2, 5, 8), torch.randn(1, 5, 5, 8)
    mask = torch.ones(1, 5)
    orig = _Stack.forward.__wrapped__
    torch.testing.assert_close(stack(a, s, z, mask), orig(stack, a, s, z, mask))
    assert _dispatches() == 1
    mask[..., -1] = 0
    ref = orig(stack, a, s, z, mask)
    assert not torch.allclose(ref, orig(stack, a, s, z, mask, _mask_trans=False))
    torch.testing.assert_close(stack(a, s, z, mask), ref)
    assert _dispatches() == 1  # kernel does not mask transition updates
    torch.testing.assert_close(
        stack(a, s, z, mask, _mask_trans=False), orig(stack, a, s, z, mask, _mask_trans=False)
    )
    assert _dispatches() == 2
    for flag in (
        "use_high_precision_attention",
        "use_deepspeed_evo_attention",
        "use_lma",
        "use_cueq_triangle_kernels",
        "use_triton_triangle_kernels",
    ):
        torch.testing.assert_close(stack(a, s, z, **{flag: True}), orig(stack, a, s, z))
    heterogeneous = torch.cat((mask, torch.ones_like(mask)))
    for bad in (mask * 0.5, mask * 0, heterogeneous):
        torch.testing.assert_close(
            stack(a, s, z, bad, _mask_trans=False), orig(stack, a, s, z, bad, _mask_trans=False)
        )
    assert _dispatches() == 2


def test_openfold3_diffusion_rejects_incompatible_blocks():
    model = _Stack().eval()
    assert boltz2.detect_diffusion_transformer_module(model) is not None
    model.use_cross_attention = True
    assert boltz2.detect_diffusion_transformer_module(model) is None
    model.use_cross_attention = False
    tr = model.blocks[-1].conditioned_transition
    tr.layer_norm.layer_norm_a.eps = 1e-3
    assert boltz2.detect_diffusion_transformer_module(model) is None
    tr.layer_norm.layer_norm_a.eps = 1e-5
    tr.layer_norm.linear_s = nn.Linear(8, 16, bias=True)
    assert boltz2.detect_diffusion_transformer_module(model) is None


@pytest.mark.live
@pytest.mark.filterwarnings("ignore::DeprecationWarning:torch")
@pytest.mark.filterwarnings("ignore:invalid escape sequence:SyntaxWarning")
@torch.no_grad()
def test_installed_openfold3_diffusion():
    dt = pytest.importorskip(_PATH).DiffusionTransformer
    config = pytest.importorskip("openfold3.projects.of3_all_atom.config.model_config")
    cfg = dict(config.model_config.architecture.diffusion_module.diffusion_transformer)
    torch.manual_seed(32)
    model = dt(**dict(cfg, no_blocks=2)).eval()
    # Do not let zero-initialized AdaLN projections hide a swapped scale/shift.
    for param in model.parameters():
        if param.ndim == 2:
            param.normal_(std=0.02)
        elif not param.any():
            param.uniform_(-0.1, 0.1)
    a = torch.randn(1, 2, 7, cfg["c_a"])
    s = torch.randn(1, 1, 7, cfg["c_s"])
    z = torch.randn(1, 1, 7, 7, cfg["c_z"])
    with torch.inference_mode():
        mask = torch.ones(1, 1, 7)  # versionless: no cached all-valid result
    original = dt.forward
    reset_dispatch_stats()
    try:
        assert openfold3.patch_openfold3().active
        with torch.inference_mode():
            for pad, mask_trans, count in ((False, True, 1), (True, True, 1), (True, False, 2)):
                mask[..., -1] = int(not pad)
                kwargs = dict(a=a, s=s, z=z, mask=mask, _mask_trans=mask_trans)
                torch.testing.assert_close(model(**kwargs), original(model, **kwargs))
                assert _dispatches() == count
    finally:
        openfold3.unpatch_openfold3()
        reset_dispatch_stats()
    assert dt.forward is original and "forward" not in vars(model)
