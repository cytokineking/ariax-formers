# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Regression tests for Sprint-1 audit fixes in plugins & weight cache (CPU).

Covers:
  - P1-02: Never emit MASK_SEPARABLE_PADDED (bit 18) when seq_mask is not transported
           to CUDA (pair_only_fwd / msa_module_fwd, or missing/mismatched seq_mask).
  - P1-07: Protenix legacy (s, z, seq_mask, pair_mask) argument order and named binding.
  - P1-08: Default allow_inference_cache=False prevents stale packed weights on mutated
           versionless is_inference() tensors (1 -> 4), while normal parameters created
           outside inference_mode() still get 100% cache hits inside inference_mode().
  - P1-09: Structural bias presence flags survive zero-init patch -> nonzero load_state_dict.
  - P1-14: Weak-key instance forward registries do not retain patched modules via strong
           bound-method references; class and instance-bound forwards restore cleanly.
"""
from __future__ import annotations

import gc
import math
import types
import weakref
from typing import Any

import pytest

from ariax_formers.plugins import (
    boltz2 as boltz2_plugin,
    esmfold2 as esmfold2_plugin,
    openfold3 as of3_plugin,
    protenix as protenix_plugin,
)


def _require_torch():
    torch = pytest.importorskip("torch")
    from ariax_formers.torch import ops as torch_ops
    from ariax_formers.torch.ops import OpFlag
    from ariax_formers.torch.weight_cache import TorchWeightSlabCache

    return torch, torch.nn, torch.nn.functional, torch_ops, OpFlag, TorchWeightSlabCache


def _tag_tensor(t: Any, kind: str) -> Any:
    t._afm_mask_kind = kind
    return t


def _build_fixtures():
    torch, nn, F, torch_ops, OpFlag, TorchWeightSlabCache = _require_torch()

    class _LN(nn.Module):
        def __init__(self, c: int, eps: float = 1e-5):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(c))
            self.bias = nn.Parameter(torch.zeros(c))

        def forward(self, x):
            return F.layer_norm(
                x.float(), (x.shape[-1],), self.weight.float(), self.bias.float(), self.eps
            ).to(x.dtype)

    class _TriMul(nn.Module):
        def __init__(self, c_z: int, outgoing: bool, *, bias: bool = False):
            super().__init__()
            self.outgoing = outgoing
            self.layer_norm_in = _LN(c_z)
            self.layer_norm_out = _LN(c_z)
            self.linear_a_p = nn.Linear(c_z, c_z, bias=bias)
            self.linear_b_p = nn.Linear(c_z, c_z, bias=bias)
            self.linear_a_g = nn.Linear(c_z, c_z, bias=bias)
            self.linear_b_g = nn.Linear(c_z, c_z, bias=bias)
            self.linear_z = nn.Linear(c_z, c_z, bias=bias)
            self.linear_g = nn.Linear(c_z, c_z, bias=bias)
            if bias:
                for lin in (
                    self.linear_a_p,
                    self.linear_b_p,
                    self.linear_a_g,
                    self.linear_b_g,
                    self.linear_z,
                    self.linear_g,
                ):
                    nn.init.zeros_(lin.bias)

        def forward(self, z, mask):
            zf = self.layer_norm_in(z).float()
            pm = mask.float().unsqueeze(-1)
            a = F.linear(zf, self.linear_a_p.weight.float(), None if self.linear_a_p.bias is None else self.linear_a_p.bias.float())
            a = a * torch.sigmoid(F.linear(zf, self.linear_a_g.weight.float(), None if self.linear_a_g.bias is None else self.linear_a_g.bias.float())) * pm
            b = F.linear(zf, self.linear_b_p.weight.float(), None if self.linear_b_p.bias is None else self.linear_b_p.bias.float())
            b = b * torch.sigmoid(F.linear(zf, self.linear_b_g.weight.float(), None if self.linear_b_g.bias is None else self.linear_b_g.bias.float())) * pm
            tri = torch.einsum("...ikc,...jkc->...ijc", a, b) if self.outgoing else torch.einsum("...kic,...kjc->...ijc", a, b)
            tri = self.layer_norm_out(tri).float()
            out = F.linear(tri, self.linear_z.weight.float(), None if self.linear_z.bias is None else self.linear_z.bias.float())
            gate = torch.sigmoid(F.linear(zf, self.linear_g.weight.float(), None if self.linear_g.bias is None else self.linear_g.bias.float()))
            return (out * gate).to(z.dtype)

    class _TriAttn(nn.Module):
        def __init__(self, c_z: int, h: int, d: int, ending: bool, *, bias: bool = False):
            super().__init__()
            self.ending = ending
            self.h = h
            self.d = d
            self.layer_norm = _LN(c_z)
            self.linear = nn.Linear(c_z, h, bias=False)
            self.mha = nn.Module()
            self.mha.linear_q = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_k = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_v = nn.Linear(c_z, h * d, bias=False)
            self.mha.linear_g = nn.Linear(c_z, h * d, bias=bias)
            self.mha.linear_o = nn.Linear(h * d, c_z, bias=bias)
            if bias:
                nn.init.zeros_(self.mha.linear_g.bias)
                nn.init.zeros_(self.mha.linear_o.bias)

        def forward(self, z, mask):
            zw = z.transpose(-3, -2) if self.ending else z
            pm = mask.float().transpose(-2, -1) if self.ending else mask.float()
            zf = self.layer_norm(zw).float()
            lead = zf.shape[:-3]
            L = zf.shape[-2]
            q = F.linear(zf, self.mha.linear_q.weight.float()).reshape(*lead, L, L, self.h, self.d)
            k = F.linear(zf, self.mha.linear_k.weight.float()).reshape(*lead, L, L, self.h, self.d)
            v = F.linear(zf, self.mha.linear_v.weight.float()).reshape(*lead, L, L, self.h, self.d)
            g = torch.sigmoid(
                F.linear(zf, self.mha.linear_g.weight.float(), None if self.mha.linear_g.bias is None else self.mha.linear_g.bias.float())
            ).reshape(*lead, L, L, self.h, self.d)
            b = F.linear(zf, self.linear.weight.float()).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (1.0 / math.sqrt(self.d)) + b.unsqueeze(-4)
            logits = logits + (1.0 - pm.unsqueeze(-2).unsqueeze(-2)) * -1e9
            attn = torch.softmax(logits, dim=-1)
            out = (torch.einsum("...ihqk,...ikhd->...iqhd", attn, v) * g).reshape(*lead, L, L, self.h * self.d)
            out = F.linear(out, self.mha.linear_o.weight.float(), None if self.mha.linear_o.bias is None else self.mha.linear_o.bias.float())
            return (out.transpose(-3, -2) if self.ending else out).to(z.dtype)

    class _APB(nn.Module):
        def __init__(self, c_s: int, c_z: int, h: int, d: int, *, q_bias: bool = True, go_bias: bool = False):
            super().__init__()
            self.h = h
            self.d = d
            self.layernorm_a = _LN(c_s)
            self.layernorm_z = _LN(c_z)
            self.linear_nobias_z = nn.Linear(c_z, h, bias=False)
            self.attention = nn.Module()
            self.attention.linear_q = nn.Linear(c_s, h * d, bias=q_bias)
            self.attention.linear_k = nn.Linear(c_s, h * d, bias=False)
            self.attention.linear_v = nn.Linear(c_s, h * d, bias=False)
            self.attention.linear_g = nn.Linear(c_s, h * d, bias=go_bias)
            self.attention.linear_o = nn.Linear(h * d, c_s, bias=go_bias)
            if q_bias:
                nn.init.zeros_(self.attention.linear_q.bias)
            if go_bias:
                nn.init.zeros_(self.attention.linear_g.bias)
                nn.init.zeros_(self.attention.linear_o.bias)

        def forward(self, s, z, seq_mask):
            sf = self.layernorm_a(s).float()
            zf = self.layernorm_z(z).float()
            lead = sf.shape[:-2]
            L = sf.shape[-2]
            q = F.linear(sf, self.attention.linear_q.weight.float(), None if self.attention.linear_q.bias is None else self.attention.linear_q.bias.float()).reshape(*lead, L, self.h, self.d)
            k = F.linear(sf, self.attention.linear_k.weight.float()).reshape(*lead, L, self.h, self.d)
            v = F.linear(sf, self.attention.linear_v.weight.float()).reshape(*lead, L, self.h, self.d)
            g = torch.sigmoid(
                F.linear(sf, self.attention.linear_g.weight.float(), None if self.attention.linear_g.bias is None else self.attention.linear_g.bias.float())
            ).reshape(*lead, L, self.h, self.d)
            b = F.linear(zf, self.linear_nobias_z.weight.float()).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
            logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (1.0 / math.sqrt(self.d)) + b
            logits = logits + (1.0 - seq_mask.float().unsqueeze(-2).unsqueeze(-2)) * -1e9
            attn = torch.softmax(logits, dim=-1)
            out = (torch.einsum("...hij,...jhd->...ihd", attn, v) * g).reshape(*lead, L, self.h * self.d)
            return F.linear(out, self.attention.linear_o.weight.float(), None if self.attention.linear_o.bias is None else self.attention.linear_o.bias.float()).to(s.dtype)

    class _SwiGLU(nn.Module):
        def __init__(self, c: int, n: int = 2):
            super().__init__()
            self.layernorm1 = _LN(c)
            self.linear_no_bias_a = nn.Linear(c, n * c, bias=False)
            self.linear_no_bias_b = nn.Linear(c, n * c, bias=False)
            self.linear_no_bias = nn.Linear(n * c, c, bias=False)

        def forward(self, x):
            xf = self.layernorm1(x).float()
            return F.linear(
                F.silu(F.linear(xf, self.linear_no_bias_a.weight.float())) * F.linear(xf, self.linear_no_bias_b.weight.float()),
                self.linear_no_bias.weight.float(),
            ).to(x.dtype)

    class _PairformerBlock(nn.Module):
        def __init__(
            self,
            c_z: int = 128,
            c_s: int = 384,
            h_tri: int = 4,
            d_tri: int = 32,
            h_s: int = 16,
            d_s: int = 24,
            *,
            tm_bias: bool = False,
            ta_bias: bool = False,
            q_bias: bool = True,
            go_bias: bool = False,
        ):
            super().__init__()
            self.tri_mul_out = _TriMul(c_z, outgoing=True, bias=tm_bias)
            self.tri_mul_in = _TriMul(c_z, outgoing=False, bias=tm_bias)
            self.tri_att_start = _TriAttn(c_z, h_tri, d_tri, ending=False, bias=ta_bias)
            self.tri_att_end = _TriAttn(c_z, h_tri, d_tri, ending=True, bias=ta_bias)
            self.pair_transition = _SwiGLU(c_z, n=2)
            self.c_s = c_s
            if c_s > 0:
                self.attention_pair_bias = _APB(c_s, c_z, h_s, d_s, q_bias=q_bias, go_bias=go_bias)
                self.single_transition = _SwiGLU(c_s, n=2)

        def forward(self, s, z, seq_mask, pair_mask):
            z = z + self.tri_mul_out(z, pair_mask)
            z = z + self.tri_mul_in(z, pair_mask)
            z = z + self.tri_att_start(z, pair_mask)
            z = z + self.tri_att_end(z, pair_mask)
            z = z + self.pair_transition(z)
            if self.c_s > 0:
                s = s + self.attention_pair_bias(s, z, seq_mask)
                s = s + self.single_transition(s)
            return s, z

    class _Pairformer(nn.Module):
        def __init__(self, **kw):
            super().__init__()
            self.layers = nn.ModuleList([_PairformerBlock(**kw)])

        def forward(self, s, z, seq_mask, pair_mask):
            for blk in self.layers:
                s, z = blk(s, z, seq_mask, pair_mask)
            return s, z

    class _PairformerNoSeq(nn.Module):
        def __init__(self, c_z: int = 128, h_tri: int = 4, d_tri: int = 32):
            super().__init__()
            self.layers = nn.ModuleList([_PairformerBlock(c_z=c_z, c_s=0, h_tri=h_tri, d_tri=d_tri)])

        def forward(self, z, pair_mask=None):
            pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
            for blk in self.layers:
                _, z = blk(None, z, None, pm)
            return z

    class _MSAModule(nn.Module):
        def __init__(self, *, opm_lr_bias: bool = False, opm_out_bias: bool = False, tm_bias: bool = False, ta_bias: bool = False):
            super().__init__()
            blk = nn.Module()
            opm = nn.Module()
            opm.norm = _LN(64)
            opm.proj_a = nn.Linear(64, 8, bias=opm_lr_bias)
            opm.proj_b = nn.Linear(64, 8, bias=opm_lr_bias)
            opm.proj_o = nn.Linear(64, 128, bias=opm_out_bias)
            if opm_lr_bias:
                nn.init.zeros_(opm.proj_a.bias)
                nn.init.zeros_(opm.proj_b.bias)
            if opm_out_bias:
                nn.init.zeros_(opm.proj_o.bias)
            blk.outer_product_mean = opm
            pwa = nn.Module()
            pwa.norm_m = _LN(64)
            pwa.norm_z = _LN(128)
            pwa.proj_z = nn.Linear(128, 4, bias=False)
            pwa.proj_v = nn.Linear(64, 64, bias=False)
            pwa.proj_g = nn.Linear(64, 64, bias=False)
            pwa.proj_o = nn.Linear(64, 64, bias=False)
            blk.pair_weighted_averaging = pwa
            blk.msa_transition = _SwiGLU(64, n=2)
            blk.tri_mul_out = _TriMul(128, outgoing=True, bias=tm_bias)
            blk.tri_mul_in = _TriMul(128, outgoing=False, bias=tm_bias)
            blk.tri_att_start = _TriAttn(128, 4, 32, ending=False, bias=ta_bias)
            blk.tri_att_end = _TriAttn(128, 4, 32, ending=True, bias=ta_bias)
            blk.transition_z = _SwiGLU(128, n=2)
            self.layers = nn.ModuleList([blk])

        def forward(self, z, m, msa_mask=None, pair_mask=None):
            return z, m

    class _ProtenixMSAModule(_MSAModule):
        def forward(self, m, z, msa_mask=None, pair_mask=None):
            return m, z

    class _ESMFold2Trunk(nn.Module):
        def __init__(self, *, bias: bool = False):
            super().__init__()
            b = nn.Module()
            b.tri_mul_out = _TriMul(256, outgoing=True, bias=bias)
            b.tri_mul_in = _TriMul(256, outgoing=False, bias=bias)
            b.pair_transition = _SwiGLU(256, n=2)
            self.blocks = nn.ModuleList([b])

        def forward(self, pair, pair_attention_mask=None):
            if pair_attention_mask is None:
                pm = torch.ones(pair.shape[:-1], dtype=pair.dtype, device=pair.device)
            elif pair_attention_mask.ndim == pair.ndim - 2:
                rm = pair_attention_mask.to(pair.dtype)
                pm = rm.unsqueeze(-1) * rm.unsqueeze(-2)
            else:
                pm = pair_attention_mask.to(pair.dtype)
            z = pair
            for blk in self.blocks:
                z = z + blk.tri_mul_out(z, pm)
                z = z + blk.tri_mul_in(z, pm)
                z = z + blk.pair_transition(z)
            return z

    def _freeze(mod):
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
        return mod

    return locals()


def _install_op_spy(monkeypatch, torch, op_name: str, flags_idx: int, mask_idx: int | None = None):
    seen: list[tuple[int, Any]] = []
    orig_op = getattr(torch.ops.ariax_formers, op_name)
    in_spy = False

    def _spy(*args):
        nonlocal in_spy
        if not in_spy:
            mask_copy = None if mask_idx is None else args[mask_idx].detach().clone()
            seen.append((int(args[flags_idx]), mask_copy))
            in_spy = True
            try:
                return orig_op(*args)
            finally:
                in_spy = False
        return orig_op(*args)

    monkeypatch.setattr(torch.ops.ariax_formers, op_name, _spy)
    return seen


def test_p1_02_never_emits_separable_padded_without_seq_mask(monkeypatch):
    fx = _build_fixtures()
    torch, OpFlag, TorchWeightSlabCache = fx["torch"], fx["OpFlag"], fx["TorchWeightSlabCache"]
    bit_all = int(OpFlag.MASK_ALL_VALID)
    bit_sep = int(OpFlag.MASK_SEPARABLE_PADDED)

    sm_sep = _tag_tensor(torch.tensor([[1.0, 0.0]]), "separable_padded")
    pm_sep = _tag_tensor(torch.tensor([[[1.0, 0.0], [0.0, 0.0]]]), "separable_padded")
    sm_all = _tag_tensor(torch.ones(1, 2), "all_valid")
    pm_all = _tag_tensor(torch.ones(1, 2, 2), "all_valid")
    mm_sep = _tag_tensor(torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]), "separable_padded")

    # Unit checks on _resolve_op_mask_flags.
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_sep, has_seq_mask=False) == 0
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_sep, seq_mask=sm_sep, has_seq_mask=True, allow_separable_padded=False) == 0
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_sep, seq_mask=None, seq_mask_was_none=True, has_seq_mask=True) == 0
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_sep, seq_mask=sm_all, has_seq_mask=True) == 0
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_sep, seq_mask=sm_sep, msa_mask=mm_sep, has_seq_mask=True, has_msa_mask=True) == 0
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_sep, seq_mask=sm_sep, has_seq_mask=True) == bit_sep
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_all, seq_mask=sm_all, has_seq_mask=True) == bit_all
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=None, pair_mask_was_none=True, has_seq_mask=False) == bit_all

    # 1. ESMFold2 pair_only_fwd with tagged 1D seq_mask=[1, 0] and 2D pair_mask.
    torch.manual_seed(0)
    trunk = fx["_freeze"](fx["_ESMFold2Trunk"]())
    z256 = torch.randn(1, 2, 2, 256)
    ref_out = trunk(z256, sm_sep)
    seen_po = _install_op_spy(monkeypatch, torch, "pair_only_fwd", flags_idx=5, mask_idx=1)
    cache = TorchWeightSlabCache()
    assert esmfold2_plugin.patch_module(trunk, cache=cache).active
    got_sm_sep = trunk(z256, sm_sep)
    got_pm_sep = trunk(z256, pm_sep)
    got_all = trunk(z256, None)
    assert len(seen_po) == 3
    # Neither bit 17 nor bit 18 may be set when padded; full 2D mask [0,1]==0 must reach op.
    assert (seen_po[0][0] & (bit_all | bit_sep)) == 0
    assert (seen_po[1][0] & (bit_all | bit_sep)) == 0
    assert torch.equal(seen_po[0][1], pm_sep)
    assert torch.equal(seen_po[1][1], pm_sep)
    assert bool(seen_po[2][0] & bit_all) and not bool(seen_po[2][0] & bit_sep)
    torch.testing.assert_close(got_sm_sep[0, 0, 0], ref_out[0, 0, 0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got_pm_sep[0, 0, 0], ref_out[0, 0, 0], atol=1e-4, rtol=1e-4)
    esmfold2_plugin.unpatch_module(trunk)

    # 2. Boltz-2 PairformerNoSeq (pair_only_fwd).
    seen_po.clear()
    noseq = fx["_freeze"](fx["_PairformerNoSeq"]())
    z128 = torch.randn(1, 2, 2, 128)
    assert boltz2_plugin.patch_module(noseq, cache=cache).active
    _ = noseq(z128, pm_sep)
    assert len(seen_po) == 1
    assert (seen_po[0][0] & (bit_all | bit_sep)) == 0
    assert torch.equal(seen_po[0][1], pm_sep)
    boltz2_plugin.unpatch_module(noseq)

    # 3. Boltz-2 MSAModule and Protenix MSAModule (msa_module_fwd).
    seen_msa = _install_op_spy(monkeypatch, torch, "msa_module_fwd", flags_idx=7, mask_idx=3)
    m64 = torch.randn(1, 2, 2, 64)
    b2_msa = fx["_freeze"](fx["_MSAModule"]())
    px_msa = fx["_freeze"](fx["_ProtenixMSAModule"]())
    assert boltz2_plugin.patch_module(b2_msa, cache=cache).active
    assert protenix_plugin.patch_module(px_msa, cache=cache).active
    _ = b2_msa(z128, m64, mm_sep, pm_sep)
    _ = px_msa(m64, z128, mm_sep, pm_sep)
    assert len(seen_msa) == 2
    for flags_val, mask_val in seen_msa:
        assert (flags_val & (bit_all | bit_sep)) == 0
        assert torch.equal(mask_val, pm_sep)
    boltz2_plugin.unpatch_module(b2_msa)
    protenix_plugin.unpatch_module(px_msa)

    # 4. Pairformer (boltz2, protenix, openfold3): seq_mask=None with pm_sep must NOT set bit 18.
    seen_pf = _install_op_spy(monkeypatch, torch, "pairformer_fwd", flags_idx=7, mask_idx=3)
    s384 = torch.randn(1, 2, 384)
    for name, patch_fn, unpatch_fn in (
        ("boltz2", boltz2_plugin.patch_module, boltz2_plugin.unpatch_module),
        ("protenix", protenix_plugin.patch_module, protenix_plugin.unpatch_module),
        ("openfold3", lambda mod, **kw: of3_plugin.patch_module(mod, version_hint="0.5.0", **kw), of3_plugin.unpatch_module),
    ):
        pf = fx["_freeze"](fx["_Pairformer"]())
        assert patch_fn(pf, cache=cache).active, name
        _ = pf(s384, z128, None, pm_sep)
        _ = pf(s384, z128, sm_sep, pm_sep)
        unpatch_fn(pf)
    assert len(seen_pf) == 6
    for i in range(0, 6, 2):
        assert (seen_pf[i][0] & (bit_all | bit_sep)) == 0
        assert torch.equal(seen_pf[i][1], pm_sep)
        assert bool(seen_pf[i + 1][0] & bit_sep)


def test_p1_07_protenix_legacy_positional_seq_mask_then_pair_mask(monkeypatch):
    fx = _build_fixtures()
    torch, TorchWeightSlabCache = fx["torch"], fx["TorchWeightSlabCache"]
    torch.manual_seed(3)

    pf = fx["_freeze"](fx["_Pairformer"]())
    s = torch.randn(1, 3, 384)
    z = torch.randn(1, 3, 3, 128)
    sm = torch.tensor([[1.0, 1.0, 0.0]])
    pm = sm.unsqueeze(-1) * sm.unsqueeze(-2)
    ref_s, ref_z = pf(s, z, sm, pm)

    seen: list[tuple[Any, Any]] = []
    orig_op = torch.ops.ariax_formers.pairformer_fwd
    in_spy = False

    def _spy(*args):
        nonlocal in_spy
        if not in_spy:
            seen.append((args[2].detach().clone(), args[3].detach().clone()))
            in_spy = True
            try:
                return orig_op(*args)
            finally:
                in_spy = False
        return orig_op(*args)

    monkeypatch.setattr(torch.ops.ariax_formers, "pairformer_fwd", _spy)
    cache = TorchWeightSlabCache()
    assert protenix_plugin.patch_module(pf, cache=cache).active

    # Positional legacy (s, z, seq_mask, pair_mask).
    got_s, got_z = pf(s, z, sm, pm)
    assert len(seen) == 1
    assert torch.equal(seen[0][0], sm)
    assert torch.equal(seen[0][1], pm)
    torch.testing.assert_close(got_s, ref_s, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got_z, ref_z, atol=1e-4, rtol=1e-4)

    # Keyword order swapped.
    got_s_kw, got_z_kw = pf(s, z, pair_mask=pm, seq_mask=sm)
    assert len(seen) == 2
    assert torch.equal(seen[1][0], sm)
    assert torch.equal(seen[1][1], pm)
    torch.testing.assert_close(got_s_kw, ref_s, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got_z_kw, ref_z, atol=1e-4, rtol=1e-4)

    # Fallback path when signature binding returns None must ALSO keep args[2]=seq_mask, args[3]=pair_mask.
    monkeypatch.setattr(protenix_plugin, "_bind_forward_args", lambda *_a, **_kw: None)
    got_s_fb, got_z_fb = pf(s, z, sm, pm)
    assert len(seen) == 3
    assert torch.equal(seen[2][0], sm)
    assert torch.equal(seen[2][1], pm)
    torch.testing.assert_close(got_s_fb, ref_s, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got_z_fb, ref_z, atol=1e-4, rtol=1e-4)
    protenix_plugin.unpatch_module(pf)


def test_p1_08_normal_params_cache_in_inference_mode_and_versionless_inf_tensors_never_stale():
    fx = _build_fixtures()
    torch, nn, TorchWeightSlabCache = fx["torch"], fx["nn"], fx["TorchWeightSlabCache"]

    # 1. Normal models created OUTSIDE inference_mode() get 100% cache hits inside inference_mode()
    #    with default allow_inference_cache=False, and still repack on mutation & load_state_dict!
    def _make_cases():
        return (
            (
                "boltz2",
                fx["_freeze"](fx["_Pairformer"]()),
                boltz2_plugin.patch_module,
                boltz2_plugin.unpatch_module,
                lambda m: m(torch.randn(1, 2, 384), torch.randn(1, 2, 2, 128), torch.ones(1, 2), torch.ones(1, 2, 2)),
            ),
            (
                "protenix",
                fx["_freeze"](fx["_Pairformer"]()),
                protenix_plugin.patch_module,
                protenix_plugin.unpatch_module,
                lambda m: m(torch.randn(1, 2, 384), torch.randn(1, 2, 2, 128), torch.ones(1, 2), torch.ones(1, 2, 2)),
            ),
            (
                "openfold3",
                fx["_freeze"](fx["_Pairformer"]()),
                lambda m, **kw: of3_plugin.patch_module(m, version_hint="0.5.0", **kw),
                of3_plugin.unpatch_module,
                lambda m: m(torch.randn(1, 2, 384), torch.randn(1, 2, 2, 128), torch.ones(1, 2), torch.ones(1, 2, 2)),
            ),
            (
                "esmfold2",
                fx["_freeze"](fx["_ESMFold2Trunk"]()),
                esmfold2_plugin.patch_module,
                esmfold2_plugin.unpatch_module,
                lambda m: m(torch.randn(1, 2, 2, 256), None),
            ),
        )

    norm_cases = _make_cases()
    with torch.inference_mode():
        for name, mod, patch_fn, unpatch_fn, call_fn in norm_cases:
            assert not any(p.is_inference() for p in mod.parameters()), name
            cache = TorchWeightSlabCache()
            assert patch_fn(mod, cache=cache).active, name
            for _ in range(3):
                _ = call_fn(mod)
            st = cache.stats()
            assert st["misses"] == 1 and st["hits"] == 2 and st["inference_entries"] == 0, (name, st)
            # In-place mutation bumps _version even inside inference_mode() -> repacks!
            first_param = next(mod.parameters())
            first_param.add_(0.25)
            _ = call_fn(mod)
            assert cache.stats()["misses"] == 2, (name, cache.stats())
            # load_state_dict fires post-hook -> invalidates immediately!
            sd = {k: v.clone() for k, v in mod.state_dict().items()}
            mod.load_state_dict(sd)
            assert len(cache) == 0, name
            _ = call_fn(mod)
            assert cache.stats()["misses"] == 3, (name, cache.stats())
            unpatch_fn(mod)

    # 2. Truly versionless inference tensors created INSIDE inference_mode():
    #    Probe (1 -> 4) MUST NOT return stale packed weights by default.
    cache = TorchWeightSlabCache()
    with torch.inference_mode():
        lin = nn.Linear(4, 4, bias=False)
        lin.weight.fill_(1.0)
        ptr0 = lin.weight.data_ptr()
        e1 = cache.get_or_build(
            lin, list(lin.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
            model_kind=0, op_flags=0, builder=lambda: lin.weight.clone(),
        )
        lin.weight.fill_(4.0)
        assert lin.weight.data_ptr() == ptr0
        e2 = cache.get_or_build(
            lin, list(lin.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
            model_kind=0, op_flags=0, builder=lambda: lin.weight.clone(),
        )
        assert float(e1.slab[0, 0]) == 1.0
        assert float(e2.slab[0, 0]) == 4.0
        assert cache.stats()["inference_entries"] == 0

    # All 4 plugins default to allow_inference_cache=False (no stale slabs on 1 -> 4),
    # and honor explicit allow_inference_cache=True opt-in.
    with torch.inference_mode():
        for name, mod, patch_fn, unpatch_fn, call_fn in _make_cases():
            assert any(p.is_inference() for p in mod.parameters()), name
            cache = TorchWeightSlabCache()
            assert patch_fn(mod, cache=cache).active, name
            first_param = next(mod.parameters())
            first_param.fill_(1.0)
            torch.manual_seed(123)
            z_in = torch.randn(1, 2, 2, 256 if name == "esmfold2" else 128)
            s_in = torch.randn(1, 2, 384)
            sm = torch.ones(1, 2)
            pm = torch.ones(1, 2, 2)
            if name == "esmfold2":
                out1 = mod(z_in, pm)
                first_param.fill_(4.0)
                out2 = mod(z_in, pm)
            else:
                out1 = mod(s_in, z_in, sm, pm)[1]
                first_param.fill_(4.0)
                out2 = mod(s_in, z_in, sm, pm)[1]
            assert not torch.allclose(out1, out2), f"{name} returned stale packed weights!"
            st = cache.stats()
            assert st["misses"] == 2 and st["hits"] == 0 and st["inference_entries"] == 0, (name, st)
            unpatch_fn(mod)

            cache_opt = TorchWeightSlabCache()
            assert patch_fn(mod, cache=cache_opt, allow_inference_cache=True).active, name
            for _ in range(3):
                _ = call_fn(mod)
            st_opt = cache_opt.stats()
            assert st_opt["misses"] == 1 and st_opt["hits"] == 2 and st_opt["inference_entries"] == 1, (name, st_opt)
            unpatch_fn(mod)

    # Top-level patch_* functions expose allow_inference_cache=False by default.
    import inspect

    for fn in (
        boltz2_plugin.patch_boltz2,
        protenix_plugin.patch_protenix,
        of3_plugin.patch_openfold3,
        esmfold2_plugin.patch_esmfold2,
    ):
        param = inspect.signature(fn).parameters["allow_inference_cache"]
        assert param.default is False, (fn, param)


def test_p1_09_structural_bias_flags_survive_zero_init_then_load_state_dict():
    fx = _build_fixtures()
    torch, OpFlag, TorchWeightSlabCache = fx["torch"], fx["OpFlag"], fx["TorchWeightSlabCache"]
    torch.manual_seed(17)

    # 1. Pairformer with ALL bias=True parameters initialized strictly to zero.
    pf = fx["_freeze"](fx["_Pairformer"](tm_bias=True, ta_bias=True, q_bias=True, go_bias=True))
    spec = boltz2_plugin.detect_boltz2_module(pf)
    assert spec is not None
    for flag in (OpFlag.TRIMUL_HAS_BIAS, OpFlag.TRIATTN_HAS_BIAS, OpFlag.SINGLE_Q_BIAS, OpFlag.SINGLE_GO_BIAS):
        assert bool(spec.op_flags & int(flag)), f"Missing {flag.name} on zero-initialized bias params"

    # bias=False keeps those flags unset.
    pf_nobias = fx["_freeze"](fx["_Pairformer"](tm_bias=False, ta_bias=False, q_bias=False, go_bias=False))
    spec_nb = boltz2_plugin.detect_boltz2_module(pf_nobias)
    assert spec_nb is not None
    for flag in (OpFlag.TRIMUL_HAS_BIAS, OpFlag.TRIATTN_HAS_BIAS, OpFlag.SINGLE_Q_BIAS, OpFlag.SINGLE_GO_BIAS):
        assert not bool(spec_nb.op_flags & int(flag)), f"Unexpected {flag.name} on bias=False params"

    # Patch while biases are zero, run once, then load nonzero learned biases via load_state_dict.
    s = torch.randn(1, 2, 384)
    z = torch.randn(1, 2, 2, 128)
    sm = torch.ones(1, 2)
    pm = torch.ones(1, 2, 2)
    cache = TorchWeightSlabCache()
    assert boltz2_plugin.patch_module(pf, cache=cache).active
    zero_s, zero_z = pf(s, z, sm, pm)
    assert cache.stats()["misses"] == 1

    sd = {k: v.clone() for k, v in pf.state_dict().items()}
    for k in list(sd.keys()):
        if k.endswith(".bias") and any(tok in k for tok in ("linear_a_p", "linear_z", "linear_q", "linear_g", "linear_o")):
            sd[k] = torch.full_like(sd[k], 0.5)
    pf.load_state_dict(sd)
    assert len(cache) == 0

    got_s, got_z = pf(s, z, sm, pm)
    assert cache.stats()["misses"] == 2
    assert not torch.allclose(got_s, zero_s)
    assert not torch.allclose(got_z, zero_z)
    boltz2_plugin.unpatch_module(pf)
    ref_s, ref_z = pf(s, z, sm, pm)
    torch.testing.assert_close(got_s, ref_s, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got_z, ref_z, atol=1e-4, rtol=1e-4)

    # 2. MSAModule with zero-initialized OPM LR/OUT biases.
    msa = fx["_freeze"](fx["_MSAModule"](opm_lr_bias=True, opm_out_bias=True, tm_bias=True, ta_bias=True))
    mspec = boltz2_plugin.detect_boltz2_module(msa)
    assert mspec is not None
    for flag in (OpFlag.OPM_HAS_LR_BIAS, OpFlag.OPM_HAS_OUT_BIAS, OpFlag.TRIMUL_HAS_BIAS, OpFlag.TRIATTN_HAS_BIAS):
        assert bool(mspec.op_flags & int(flag)), f"Missing {flag.name} on zero-initialized MSA bias params"


def test_p1_14_weak_key_registries_do_not_leak_patched_modules():
    fx = _build_fixtures()
    torch, TorchWeightSlabCache = fx["torch"], fx["TorchWeightSlabCache"]

    cases = (
        (
            "boltz2",
            boltz2_plugin,
            lambda: fx["_freeze"](fx["_Pairformer"]()),
            boltz2_plugin.patch_module,
            boltz2_plugin.unpatch_module,
            lambda m: m(torch.randn(1, 2, 384), torch.randn(1, 2, 2, 128), torch.ones(1, 2), torch.ones(1, 2, 2)),
        ),
        (
            "protenix",
            protenix_plugin,
            lambda: fx["_freeze"](fx["_Pairformer"]()),
            protenix_plugin.patch_module,
            protenix_plugin.unpatch_module,
            lambda m: m(torch.randn(1, 2, 384), torch.randn(1, 2, 2, 128), torch.ones(1, 2), torch.ones(1, 2, 2)),
        ),
        (
            "openfold3",
            of3_plugin,
            lambda: fx["_freeze"](fx["_Pairformer"]()),
            lambda m, **kw: of3_plugin.patch_module(m, version_hint="0.5.0", **kw),
            of3_plugin.unpatch_module,
            lambda m: m(torch.randn(1, 2, 384), torch.randn(1, 2, 2, 128), torch.ones(1, 2), torch.ones(1, 2, 2)),
        ),
        (
            "esmfold2",
            esmfold2_plugin,
            lambda: fx["_freeze"](fx["_ESMFold2Trunk"]()),
            esmfold2_plugin.patch_module,
            esmfold2_plugin.unpatch_module,
            lambda m: m(torch.randn(1, 2, 2, 256), None),
        ),
    )

    for name, plugin_mod, make_mod, patch_fn, unpatch_fn, call_fn in cases:
        plugin_mod._ORIGINAL_INST_FORWARDS.clear()
        cache = TorchWeightSlabCache()

        # 1. Patched module dropped WITHOUT calling unpatch_module MUST be garbage-collected.
        mod = make_mod()
        wref = weakref.ref(mod)
        assert patch_fn(mod, cache=cache).active, name
        _ = call_fn(mod)
        assert len(plugin_mod._ORIGINAL_INST_FORWARDS) == 1
        assert len(cache) == 1
        del mod
        gc.collect()
        assert wref() is None, f"{name} leaked patched module via _ORIGINAL_INST_FORWARDS!"
        assert len(plugin_mod._ORIGINAL_INST_FORWARDS) == 0, name
        assert len(cache) == 0, name

        # 2. Class-inherited forward removes instance override on unpatch.
        mod_cls = make_mod()
        assert "forward" not in mod_cls.__dict__
        assert patch_fn(mod_cls, cache=cache).active
        assert "forward" in mod_cls.__dict__
        unpatch_fn(mod_cls)
        assert "forward" not in mod_cls.__dict__, f"{name} left stale forward in __dict__"

        # 3. Instance-bound method is restored as a bound method without leaking.
        mod_inst = make_mod()
        cls_fn = type(mod_inst).forward
        custom_calls: list[int] = []

        def _custom(self, *args, **kwargs):
            custom_calls.append(id(self))
            return cls_fn(self, *args, **kwargs)

        mod_inst.forward = types.MethodType(_custom, mod_inst)
        wref_inst = weakref.ref(mod_inst)
        assert patch_fn(mod_inst, cache=cache).active
        unpatch_fn(mod_inst)
        assert isinstance(mod_inst.__dict__["forward"], types.MethodType)
        assert mod_inst.__dict__["forward"].__func__ is _custom
        assert mod_inst.__dict__["forward"].__self__ is mod_inst
        _ = call_fn(mod_inst)
        assert custom_calls == [id(mod_inst)]
        del mod_inst
        gc.collect()
        assert wref_inst() is None, f"{name} leaked instance-bound module!"
