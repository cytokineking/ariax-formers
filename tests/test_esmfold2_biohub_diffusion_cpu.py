# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Biohub esm 3.4.1.post1 token diffusion, without an esm or checkpoint dependency."""
from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from ariax_formers.plugins import esmfold2 as plugin
from ariax_formers.torch import ops
from ariax_formers.torch.diffusion_graph import PairBiasHoistCache


class _AdaptiveLayerNorm(nn.Module):
    def __init__(self, width, cond):
        super().__init__()
        self.d_model, self.d_cond, self.eps = width, cond, 1e-5
        self.s_scale = nn.Parameter(torch.randn(cond))
        self.s_gate = nn.Linear(cond, width)
        self.s_shift = nn.Linear(cond, width, bias=False)

    def forward(self, a, s):
        x = F.layer_norm(a, (self.d_model,), eps=self.eps)
        y = F.layer_norm(s, (self.d_cond,), self.s_scale, eps=self.eps)
        return self.s_gate(y).sigmoid() * x + self.s_shift(y)


class _TokenStack(nn.Module):
    def __init__(self, cond=96):
        super().__init__()
        self.attn_blocks = nn.ModuleList()
        self.transition_blocks = nn.ModuleList()
        for _ in range(2):
            attn = nn.Module()
            attn.d_model, attn.num_heads, attn.head_dim = 96, 2, 48
            attn.scale = attn.head_dim**-0.5
            attn._kernel_backend = "fused"
            attn.adaln = _AdaptiveLayerNorm(96, cond)
            attn.q_proj = nn.Linear(96, 96)
            attn.kv_proj = nn.Linear(96, 192, bias=False)
            attn.g_proj = nn.Linear(96, 96, bias=False)
            attn.out_proj = nn.Linear(96, 96, bias=False)
            attn.out_gate = nn.Linear(cond, 96)
            attn.pair_norm = nn.LayerNorm(16)
            nn.init.normal_(attn.pair_norm.bias)
            attn.pair_bias_proj = nn.Linear(16, 2, bias=False)
            self.attn_blocks.append(attn)
            tr = nn.Module()
            tr.adaln = _AdaptiveLayerNorm(96, cond)
            tr.lin_swish = nn.Linear(96, 384, bias=False)
            tr.lin_out = nn.Linear(192, 96, bias=False)
            tr.output_gate = nn.Linear(cond, 96)
            self.transition_blocks.append(tr)

    def forward(self, a, s, z, beta=0.0, attention_mask=None, num_diffusion_samples=1,
                return_intermediates=False):
        states = []
        for attn, tr in zip(self.attn_blocks, self.transition_blocks):
            x = attn.adaln(a, s)
            k, v = attn.kv_proj(x).chunk(2, -1)
            qkv = [u.unflatten(-1, (2, 48)).transpose(1, 2) for u in (attn.q_proj(x), k, v)]
            bias = attn.pair_bias_proj(attn.pair_norm(z)).movedim(-1, 1)
            if attention_mask is not None:
                bias = bias.masked_fill(~attention_mask.bool()[:, None, None, :], -1e6)
            bias = bias.repeat_interleave(num_diffusion_samples, 0)
            ctx = F.scaled_dot_product_attention(*qkv, attn_mask=bias).transpose(1, 2).flatten(2)
            a = a + attn.out_gate(s).sigmoid() * attn.out_proj(ctx * attn.g_proj(x).sigmoid())
            gate, up = tr.lin_swish(tr.adaln(a, s)).chunk(2, -1)
            a = a + tr.output_gate(s).sigmoid() * tr.lin_out(F.silu(gate) * up)
            if return_intermediates:
                states.append(a)
        return a, states


@pytest.mark.parametrize("samples,cond", [(1, 96), (3, 64)])
@torch.no_grad()
def test_functional_adaln_dispatch_and_pair_bias_cache(monkeypatch, samples, cond):
    torch.manual_seed(2026)
    mod = _TokenStack(cond).eval()
    a, s, z = torch.randn(samples, 7, 96), torch.randn(samples, 7, cond), torch.randn(1, 7, 7, 16)
    spec = plugin.detect_esmfold2_diff_module(mod)
    assert spec is not None and spec.dialect == "biohub" and not spec.precomputed_bias
    assert (spec.c_s_cond, spec.c_z, spec.h_s, spec.d_s) == (cond, 16, 2, 48)
    weights = plugin._extract_ef2_diff_tensors(mod, spec)
    for i, (attn, tr) in enumerate(zip(mod.attn_blocks, mod.transition_blocks)):
        for name, layer in (("apb", attn), ("ct", tr)):
            prefix = f"b{i}.{name}.adaln"
            assert weights[f"{prefix}.ln_s.w"] is layer.adaln.s_scale
            assert weights[f"{prefix}.gamma.w"] is layer.adaln.s_gate.weight
            assert weights[f"{prefix}.gamma.b"] is layer.adaln.s_gate.bias
            assert weights[f"{prefix}.beta.w"] is layer.adaln.s_shift.weight

    cache = PairBiasHoistCache(max_entries=4, max_bytes=1024 * 1024)
    monkeypatch.setattr(plugin, "_get_pair_bias_hoist_cache", lambda: cache)
    calls = []
    original = torch.ops.ariax_formers.diff_transformer_fwd

    def spy(*args):
        calls.append((args[2], ops.OpFlag(args[7])))
        return original(*args)

    monkeypatch.setattr(torch.ops.ariax_formers, "diff_transformer_fwd", spy)
    padded = torch.tensor([[True, False, True, True, True, False, False]])
    for step, mask in enumerate((None, torch.ones_like(padded), padded, padded, padded)):
        if step == 3:
            z.mul_(-1)
        if step == 4:
            mod.attn_blocks[1].pair_bias_proj.weight.mul_(-1)
        args = (a, s, z, 0.0, mask, samples)
        expected = mod(*args)
        handled, out = plugin._dispatch_esmfold2_diff_call(mod, type(mod).forward, args, {})
        assert handled and isinstance(out, tuple) and out[1] == []
        torch.testing.assert_close(out[0], expected[0])
        bias, flags = calls[-1]
        assert flags & ops.OpFlag.SINGLE_Q_BIAS
        assert flags & ops.OpFlag.SINGLE_PER_BLOCK_BIAS
        assert flags & ops.OpFlag.SINGLE_PRECOMPUTED_BIAS
        # Check the actual projected bias: a per-head constant cancels in softmax.
        for i, block in enumerate(mod.attn_blocks):
            ref = block.pair_bias_proj(block.pair_norm(z))[0].movedim(-1, 0)
            torch.testing.assert_close(bias[i], ref)
    assert len(calls) == 5 and cache.stats()["hits"] == 2


def test_functional_adaln_declines_incompatible_calls_and_blocks(monkeypatch):
    mod = _TokenStack().eval()
    a, s, z = torch.randn(1, 7, 96), torch.randn(1, 7, 96), torch.randn(1, 7, 7, 16)
    assert plugin.detect_esmfold2_diff_module(mod) is not None

    def decline(pair=z, **kw):
        assert plugin._dispatch_esmfold2_diff_call(
            mod, type(mod).forward, (a, s, pair), kw, _invoke_fallback=False
        ) == (False, None)

    decline()  # autograd is live
    with torch.no_grad():
        mod.train()
        decline()
        mod.eval()
        decline(beta=1.0)
        decline(beta=None)
        decline(num_diffusion_samples=2)
        decline(attention_mask=torch.ones(2, 7))
        decline(attention_mask=torch.zeros(1, 7))
        decline(attention_mask=torch.full((1, 7), 0.25))
        decline(pair=z[0])
        decline(pair=z.expand(2, -1, -1, -1))
        decline(pair=[torch.randn(2, 7, 7)] * 2)
        decline(pair=z.half())
        handled, out = plugin._dispatch_esmfold2_diff_call(
            mod, type(mod).forward, (a, s, z), {"return_intermediates": True}
        )
        assert not handled and len(out[1]) == 2
        monkeypatch.setattr(plugin, "_try_diff_precompute_biases", lambda *a, **kw: None)
        decline()  # raw diffusion slab cannot encode the affine pair norm

    attn, tr = mod.attn_blocks[-1], mod.transition_blocks[-1]
    for obj, name, bad in (
        (attn, "_kernel_backend", "cuequivariance"),
        (attn.pair_norm, "eps", 1e-3),
        (attn, "scale", 1.0),
        (attn, "kv_proj", nn.Linear(96, 192)),
        (tr.adaln, "s_scale", nn.Parameter(torch.ones(95))),
        (tr.adaln, "s_shift", nn.Linear(96, 96)),
        (tr, "lin_out", nn.Linear(192, 96)),
    ):
        with monkeypatch.context() as m:
            m.setattr(obj, name, bad)
            assert plugin.detect_esmfold2_diff_module(mod) is None
