# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Phase 3A tests: thin PyTorch C++ bridge, custom ops, weight cache, graphs, and 5 plugins."""
from __future__ import annotations

import gc
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

import ariax_formers as afm
from ariax_formers.core.contract import get_dispatch_stats
from ariax_formers.core.paths import csrc_root
from ariax_formers.plugins import (
    alphafold3 as af3_plugin,
    boltz2 as boltz2_plugin,
    esmfold2 as esmfold2_plugin,
    openfold3 as of3_plugin,
    protenix as protenix_plugin,
)
from ariax_formers.torch import (
    AFM_PF_API_VERSION,
    ModelKind,
    OpFlag,
    TorchWeightSlabCache,
    build_torch_ext,
    capture_guard,
    capture_pairformer_graph,
    load_torch_ext,
    pack_ref_slab,
)


# ---------------------------------------------------------------------------
# Minimal realistic mock upstream modules (arbitrary names to prove structural discovery)
# ---------------------------------------------------------------------------


class _MockTriMul(nn.Module):
    def __init__(self, c_z: int, *, outgoing: bool, bias: bool = False, norm_bias: bool = True, swap_ab_in: bool = False):
        super().__init__()
        self.outgoing = outgoing
        self.swap_ab_in = swap_ab_in
        self.norm_in = nn.LayerNorm(c_z, bias=norm_bias)
        self.norm_out = nn.LayerNorm(c_z, bias=norm_bias)
        self.proj_a_in = nn.Linear(c_z, c_z, bias=bias)
        self.proj_a_gate = nn.Linear(c_z, c_z, bias=bias)
        self.proj_b_in = nn.Linear(c_z, c_z, bias=bias)
        self.proj_b_gate = nn.Linear(c_z, c_z, bias=bias)
        self.proj_out = nn.Linear(c_z, c_z, bias=bias)
        self.proj_out_gate = nn.Linear(c_z, c_z, bias=bias)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        zf = self.norm_in(z.float())
        a = F.linear(zf, self.proj_a_in.weight.float(), None if self.proj_a_in.bias is None else self.proj_a_in.bias.float())
        a = a * torch.sigmoid(F.linear(zf, self.proj_a_gate.weight.float(), None if self.proj_a_gate.bias is None else self.proj_a_gate.bias.float()))
        b = F.linear(zf, self.proj_b_in.weight.float(), None if self.proj_b_in.bias is None else self.proj_b_in.bias.float())
        b = b * torch.sigmoid(F.linear(zf, self.proj_b_gate.weight.float(), None if self.proj_b_gate.bias is None else self.proj_b_gate.bias.float()))
        pm = mask.float().unsqueeze(-1)
        a, b = a * pm, b * pm
        if self.outgoing:
            tri = torch.einsum("...ikc,...jkc->...ijc", a, b)
        elif self.swap_ab_in:
            tri = torch.einsum("...kjc,...kic->...ijc", a, b)
        else:
            tri = torch.einsum("...kic,...kjc->...ijc", a, b)
        tri = F.layer_norm(
            tri, (tri.shape[-1],),
            self.norm_out.weight.float(),
            None if self.norm_out.bias is None else self.norm_out.bias.float(),
            self.norm_out.eps,
        )
        out = F.linear(tri, self.proj_out.weight.float(), None if self.proj_out.bias is None else self.proj_out.bias.float())
        gate = torch.sigmoid(F.linear(zf, self.proj_out_gate.weight.float(), None if self.proj_out_gate.bias is None else self.proj_out_gate.bias.float()))
        return (out * gate).to(z.dtype)


class _MockTriAttn(nn.Module):
    def __init__(self, c_z: int, h: int, d: int, *, ending: bool, end_bias_no_transpose: bool = False, norm_bias: bool = True, bias: bool = False):
        super().__init__()
        self.h = h
        self.d = d
        self.ending = ending
        self.end_bias_no_transpose = end_bias_no_transpose
        self.layer_norm = nn.LayerNorm(c_z, bias=norm_bias)
        self.linear_q = nn.Linear(c_z, h * d, bias=bias)
        self.linear_k = nn.Linear(c_z, h * d, bias=bias)
        self.linear_v = nn.Linear(c_z, h * d, bias=bias)
        self.linear_g = nn.Linear(c_z, h * d, bias=bias)
        self.linear_b = nn.Linear(c_z, h, bias=bias)
        self.linear_o = nn.Linear(h * d, c_z, bias=bias)

    def _ln(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.float(), (x.shape[-1],),
            self.layer_norm.weight.float(),
            None if self.layer_norm.bias is None else self.layer_norm.bias.float(),
            self.layer_norm.eps,
        )

    def forward(self, z: torch.Tensor, mask: torch.Tensor, *, attn_mask_bias: float = -1e9) -> torch.Tensor:
        zw = z.transpose(-3, -2) if self.ending else z
        pm = mask.float().transpose(-2, -1) if self.ending else mask.float()
        zf = self._ln(zw)
        z_bias = self._ln(z) if (self.ending and self.end_bias_no_transpose) else zf
        lead = zf.shape[:-3]
        seq_len = zf.shape[-2]
        q = F.linear(zf, self.linear_q.weight.float()).reshape(*lead, seq_len, seq_len, self.h, self.d)
        k = F.linear(zf, self.linear_k.weight.float()).reshape(*lead, seq_len, seq_len, self.h, self.d)
        v = F.linear(zf, self.linear_v.weight.float()).reshape(*lead, seq_len, seq_len, self.h, self.d)
        g = torch.sigmoid(F.linear(zf, self.linear_g.weight.float())).reshape(*lead, seq_len, seq_len, self.h, self.d)
        b = F.linear(z_bias, self.linear_b.weight.float()).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) / math.sqrt(self.d) + b.unsqueeze(-4)
        logits = logits + (1.0 - pm.unsqueeze(-2).unsqueeze(-2)) * attn_mask_bias
        out = torch.einsum("...ihqk,...ikhd->...iqhd", torch.softmax(logits, dim=-1), v) * g
        out = F.linear(out.reshape(*lead, seq_len, seq_len, self.h * self.d), self.linear_o.weight.float())
        out = out.transpose(-3, -2) if self.ending else out
        return out.to(z.dtype)


class _MockSwiGLU(nn.Module):
    def __init__(self, c: int, hidden: int, *, norm_bias: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(c, bias=norm_bias)
        self.fc1 = nn.Linear(c, hidden, bias=False)
        self.fc2 = nn.Linear(c, hidden, bias=False)
        self.fc3 = nn.Linear(hidden, c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = F.layer_norm(
            x.float(), (x.shape[-1],),
            self.norm.weight.float(),
            None if self.norm.bias is None else self.norm.bias.float(),
            self.norm.eps,
        )
        a = F.linear(xf, self.fc1.weight.float())
        b = F.linear(xf, self.fc2.weight.float())
        return F.linear(F.silu(a) * b, self.fc3.weight.float()).to(x.dtype)


class _MockReLUTransition(nn.Module):
    def __init__(self, c: int, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.w1 = nn.Linear(c, hidden)
        self.w2 = nn.Linear(hidden, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.relu(self.w1(self.norm(x))))


class _MockAPB(nn.Module):
    def __init__(self, c_s: int, c_z: int, h_s: int, d_s: int, *, norm_bias: bool = True, q_bias: bool = True):
        super().__init__()
        self.h_s = h_s
        self.d_s = d_s
        self.norm_s = nn.LayerNorm(c_s, bias=norm_bias)
        self.norm_z = nn.LayerNorm(c_z, bias=norm_bias)
        self.proj_q = nn.Linear(c_s, h_s * d_s, bias=q_bias)
        self.proj_k = nn.Linear(c_s, h_s * d_s, bias=False)
        self.proj_v = nn.Linear(c_s, h_s * d_s, bias=False)
        self.proj_g = nn.Linear(c_s, h_s * d_s, bias=False)
        self.proj_z = nn.Linear(c_z, h_s, bias=False)
        self.proj_o = nn.Linear(h_s * d_s, c_s, bias=False)

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor, *, attn_mask_bias: float = -1e6) -> torch.Tensor:
        sf = F.layer_norm(s.float(), (s.shape[-1],), self.norm_s.weight.float(), None if self.norm_s.bias is None else self.norm_s.bias.float(), self.norm_s.eps)
        zf = F.layer_norm(z.float(), (z.shape[-1],), self.norm_z.weight.float(), None if self.norm_z.bias is None else self.norm_z.bias.float(), self.norm_z.eps)
        lead = sf.shape[:-2]
        seq_len = sf.shape[-2]
        q = F.linear(sf, self.proj_q.weight.float(), None if self.proj_q.bias is None else self.proj_q.bias.float()).reshape(*lead, seq_len, self.h_s, self.d_s)
        k = F.linear(sf, self.proj_k.weight.float()).reshape(*lead, seq_len, self.h_s, self.d_s)
        v = F.linear(sf, self.proj_v.weight.float()).reshape(*lead, seq_len, self.h_s, self.d_s)
        g = torch.sigmoid(F.linear(sf, self.proj_g.weight.float())).reshape(*lead, seq_len, self.h_s, self.d_s)
        bias = F.linear(zf, self.proj_z.weight.float()).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = torch.einsum("...ihd,...jhd->...hij", q, k) / math.sqrt(self.d_s) + bias
        logits = logits + (1.0 - mask.float().unsqueeze(-2).unsqueeze(-2)) * attn_mask_bias
        out = torch.einsum("...hij,...jhd->...ihd", torch.softmax(logits, dim=-1), v) * g
        return F.linear(out.reshape(*lead, seq_len, self.h_s * self.d_s), self.proj_o.weight.float()).to(s.dtype)


class _MockOPM(nn.Module):
    def __init__(self, c_m: int, c_z: int, c_opm: int = 8, *, out_bias: bool = True, bias_after_mean: bool = True):
        super().__init__()
        self.bias_after_mean = bias_after_mean
        self.norm = nn.LayerNorm(c_m)
        self.proj_a = nn.Linear(c_m, c_opm, bias=False)
        self.proj_b = nn.Linear(c_m, c_opm, bias=False)
        self.proj_o = nn.Linear(c_opm * c_opm, c_z, bias=out_bias)

    def forward(self, m: torch.Tensor, msa_mask: torch.Tensor) -> torch.Tensor:
        mf = F.layer_norm(m.float(), (m.shape[-1],), self.norm.weight.float(), self.norm.bias.float(), self.norm.eps)
        mm = msa_mask.float().unsqueeze(-1)
        a = F.linear(mf, self.proj_a.weight.float()) * mm
        b = F.linear(mf, self.proj_b.weight.float()) * mm
        lead = mf.shape[:-3]
        seq_len = mf.shape[-2]
        c_opm = a.shape[-1]
        outer = torch.einsum("...nic,...njd->...ijcd", a, b).reshape(*lead, seq_len, seq_len, c_opm * c_opm)
        norm = torch.einsum("...ni,...nj->...ij", msa_mask.float(), msa_mask.float()).unsqueeze(-1) + 1e-3
        bo = None if self.proj_o.bias is None else self.proj_o.bias.float()
        if self.bias_after_mean:
            out = F.linear(outer / norm, self.proj_o.weight.float(), bo)
        else:
            out = F.linear(outer, self.proj_o.weight.float(), bo) / norm
        return out.to(m.dtype)


class _MockPWA(nn.Module):
    def __init__(self, c_m: int, c_z: int, h_msa: int = 8, d_msa: int = 8):
        super().__init__()
        self.h_msa = h_msa
        self.d_msa = d_msa
        self.norm_m = nn.LayerNorm(c_m)
        self.norm_z = nn.LayerNorm(c_z)
        self.proj_z = nn.Linear(c_z, h_msa, bias=False)
        self.proj_v = nn.Linear(c_m, h_msa * d_msa, bias=False)
        self.proj_g = nn.Linear(c_m, h_msa * d_msa, bias=False)
        self.proj_o = nn.Linear(h_msa * d_msa, c_m, bias=False)

    def forward(self, m: torch.Tensor, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        mf = F.layer_norm(m.float(), (m.shape[-1],), self.norm_m.weight.float(), self.norm_m.bias.float(), self.norm_m.eps)
        zf = F.layer_norm(z.float(), (z.shape[-1],), self.norm_z.weight.float(), self.norm_z.bias.float(), self.norm_z.eps)
        lead = mf.shape[:-3]
        n_msa, seq_len = mf.shape[-3], mf.shape[-2]
        logits = F.linear(zf, self.proj_z.weight.float()).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        w = torch.softmax(logits + (1.0 - pair_mask.float().unsqueeze(-3)) * -1e9, dim=-1)
        v = F.linear(mf, self.proj_v.weight.float()).reshape(*lead, n_msa, seq_len, self.h_msa, self.d_msa)
        g = torch.sigmoid(F.linear(mf, self.proj_g.weight.float())).reshape(*lead, n_msa, seq_len, self.h_msa, self.d_msa)
        out = torch.einsum("...hij,...njhd->...nihd", w, v) * g
        return F.linear(out.reshape(*lead, n_msa, seq_len, self.h_msa * self.d_msa), self.proj_o.weight.float()).to(m.dtype)


class _ArbitraryPairformerBlock(nn.Module):
    def __init__(
        self, c_z: int, c_s: int, h_tri: int, d_tri: int, h_s: int, d_s: int,
        *, with_single: bool = True, end_bias_no_transpose: bool = False, attn_mask_bias: float = -1e6,
    ):
        super().__init__()
        self.with_single = with_single
        self.attn_mask_bias = attn_mask_bias
        self.tri_mul_out = _MockTriMul(c_z, outgoing=True)
        self.tri_mul_in = _MockTriMul(c_z, outgoing=False)
        self.tri_att_start = _MockTriAttn(c_z, h_tri, d_tri, ending=False)
        self.tri_att_end = _MockTriAttn(c_z, h_tri, d_tri, ending=True, end_bias_no_transpose=end_bias_no_transpose)
        self.transition_z = _MockSwiGLU(c_z, c_z * 4)
        if with_single:
            self.attention = _MockAPB(c_s, c_z, h_s, d_s)
            self.transition_s = _MockSwiGLU(c_s, c_s * 4)

    def forward(self, s: torch.Tensor | None, z: torch.Tensor, seq_mask: torch.Tensor | None, pair_mask: torch.Tensor):
        z = z + self.tri_mul_out(z, pair_mask)
        z = z + self.tri_mul_in(z, pair_mask)
        z = z + self.tri_att_start(z, pair_mask, attn_mask_bias=self.attn_mask_bias)
        z = z + self.tri_att_end(z, pair_mask, attn_mask_bias=self.attn_mask_bias)
        z = z + self.transition_z(z)
        if self.with_single and s is not None and seq_mask is not None:
            s = s + self.attention(s, z, seq_mask, attn_mask_bias=self.attn_mask_bias)
            s = s + self.transition_s(s)
        return s, z


class _ArbitraryPairformerTrunk(nn.Module):
    def __init__(self, n_blocks: int, c_z: int = 128, c_s: int = 384, h_tri: int = 4, d_tri: int = 32, h_s: int = 16, d_s: int = 24, *, with_single: bool = True, end_bias_no_transpose: bool = False, attn_mask_bias: float = -1e6, layer_attr: str = "layers"):
        super().__init__()
        self._with_single = with_single
        self._layer_attr = layer_attr
        ml = nn.ModuleList([
            _ArbitraryPairformerBlock(
                c_z, c_s, h_tri, d_tri, h_s, d_s,
                with_single=with_single, end_bias_no_transpose=end_bias_no_transpose,
                attn_mask_bias=attn_mask_bias,
            )
            for _ in range(n_blocks)
        ])
        setattr(self, layer_attr, ml)

    def forward(self, *args):
        layers = getattr(self, self._layer_attr)
        if self._with_single:
            s, z, seq_mask, pair_mask = args
            for blk in layers:
                s, z = blk(s, z, seq_mask, pair_mask)
            return s, z
        z, pair_mask = args
        for blk in layers:
            _, z = blk(None, z, None, pair_mask)
        return z


class _ArbitraryMSABlock(nn.Module):
    def __init__(self, c_m: int = 64, c_z: int = 128, h_tri: int = 4, d_tri: int = 32, c_opm: int = 4, h_msa: int = 8, d_msa: int = 8):
        super().__init__()
        self.outer_product_mean = _MockOPM(c_m, c_z, c_opm=c_opm)
        self.pair_weighted_averaging = _MockPWA(c_m, c_z, h_msa=h_msa, d_msa=d_msa)
        self.msa_transition = _MockSwiGLU(c_m, c_m * 4)
        self.tri_mul_out = _MockTriMul(c_z, outgoing=True)
        self.tri_mul_in = _MockTriMul(c_z, outgoing=False)
        self.tri_att_start = _MockTriAttn(c_z, h_tri, d_tri, ending=False)
        self.tri_att_end = _MockTriAttn(c_z, h_tri, d_tri, ending=True)
        self.transition_z = _MockSwiGLU(c_z, c_z * 4)

    def forward(self, z: torch.Tensor, m: torch.Tensor, msa_mask: torch.Tensor, pair_mask: torch.Tensor):
        z = z + self.outer_product_mean(m, msa_mask)
        m = m + self.pair_weighted_averaging(m, z, pair_mask)
        m = m + self.msa_transition(m)
        z = z + self.tri_mul_out(z, pair_mask)
        z = z + self.tri_mul_in(z, pair_mask)
        z = z + self.tri_att_start(z, pair_mask)
        z = z + self.tri_att_end(z, pair_mask)
        z = z + self.transition_z(z)
        return z, m


class _ArbitraryMSATrunk(nn.Module):
    def __init__(self, n_blocks: int = 4, c_m: int = 64, c_z: int = 128, h_tri: int = 4, d_tri: int = 32, c_opm: int = 4):
        super().__init__()
        self.layers = nn.ModuleList([_ArbitraryMSABlock(c_m, c_z, h_tri, d_tri, c_opm=c_opm) for _ in range(n_blocks)])

    def forward(self, z: torch.Tensor, m: torch.Tensor, msa_mask: torch.Tensor, pair_mask: torch.Tensor):
        for blk in self.layers:
            z, m = blk(z, m, msa_mask, pair_mask)
        return z, m


class _MockESMFold2Block(nn.Module):
    def __init__(self, c_z: int = 256):
        super().__init__()
        self.tri_mul_out = _MockTriMul(c_z, outgoing=True)
        self.tri_mul_in = _MockTriMul(c_z, outgoing=False)
        self.transition_z = _MockSwiGLU(c_z, c_z * 2)

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        z = z + self.tri_mul_out(z, pair_mask)
        z = z + self.tri_mul_in(z, pair_mask)
        z = z + self.transition_z(z)
        return z


class _MockESMFold2Trunk(nn.Module):
    def __init__(self, n_blocks: int, c_z: int = 256):
        super().__init__()
        self.layers = nn.ModuleList([_MockESMFold2Block(c_z) for _ in range(n_blocks)])

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        for blk in self.layers:
            z = blk(z, pair_mask)
        return z


class _MockESMFoldV1Block(nn.Module):
    """Negative fixture: ESMFold v1 (C_z=128, C_s=1024, ReLU, TriAttn present)."""

    def __init__(self):
        super().__init__()
        self.tri_mul_out = _MockTriMul(128, outgoing=True, bias=True)
        self.tri_mul_in = _MockTriMul(128, outgoing=False, bias=True)
        self.tri_att_start = _MockTriAttn(128, 4, 32, ending=False)
        self.tri_att_end = _MockTriAttn(128, 4, 32, ending=True)
        self.transition_z = _MockReLUTransition(128, 512)
        self.seq_attn = nn.Linear(1024, 1024)


def _make_pf_weights(c_z: int = 8, c_s: int = 8, h_tri: int = 2, d_tri: int = 4, h_s: int = 2, d_s: int = 4, *, with_single: bool = True, swiglu: bool = True, dtype=torch.float32) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(42)

    def r(*s):
        return torch.randn(*s, generator=g, dtype=dtype) * 0.1

    w: dict[str, torch.Tensor] = {}
    for side in ("tm_out", "tm_in"):
        p = f"b0.{side}"
        w[f"{p}.ln_in.w"] = torch.ones(c_z, dtype=dtype)
        w[f"{p}.ln_in.b"] = torch.zeros(c_z, dtype=dtype)
        w[f"{p}.ln_out.w"] = torch.ones(c_z, dtype=dtype)
        w[f"{p}.ln_out.b"] = torch.zeros(c_z, dtype=dtype)
        for k in ("pa", "pb", "ga", "gb", "o", "go"):
            w[f"{p}.{k}.w"] = r(c_z, c_z)
    for side in ("ta_start", "ta_end"):
        p = f"b0.{side}"
        w[f"{p}.ln.w"] = torch.ones(c_z, dtype=dtype)
        w[f"{p}.ln.b"] = torch.zeros(c_z, dtype=dtype)
        for k in ("q", "k", "v", "g"):
            w[f"{p}.{k}.w"] = r(h_tri * d_tri, c_z)
        w[f"{p}.b.w"] = r(h_tri, c_z)
        w[f"{p}.o.w"] = r(c_z, h_tri * d_tri)
    if swiglu:
        w["b0.tz.ln.w"] = torch.ones(c_z, dtype=dtype)
        w["b0.tz.ln.b"] = torch.zeros(c_z, dtype=dtype)
        w["b0.tz.a.w"] = r(c_z * 2, c_z)
        w["b0.tz.b.w"] = r(c_z * 2, c_z)
        w["b0.tz.o.w"] = r(c_z, c_z * 2)
    else:
        w["b0.tz.ln.w"] = torch.ones(c_z, dtype=dtype)
        w["b0.tz.ln.b"] = torch.zeros(c_z, dtype=dtype)
        w["b0.tz.w1.w"] = r(c_z * 2, c_z)
        w["b0.tz.w1.b"] = r(c_z * 2)
        w["b0.tz.w2.w"] = r(c_z, c_z * 2)
        w["b0.tz.w2.b"] = r(c_z)
    if with_single:
        p = "b0.apb"
        w[f"{p}.ln_s.w"] = torch.ones(c_s, dtype=dtype)
        w[f"{p}.ln_s.b"] = torch.zeros(c_s, dtype=dtype)
        w[f"{p}.ln_z.w"] = torch.ones(c_z, dtype=dtype)
        w[f"{p}.ln_z.b"] = torch.zeros(c_z, dtype=dtype)
        for k in ("q", "k", "v", "g"):
            w[f"{p}.{k}.w"] = r(h_s * d_s, c_s)
        w[f"{p}.q.b"] = r(h_s * d_s)
        w[f"{p}.z.w"] = r(h_s, c_z)
        w[f"{p}.o.w"] = r(c_s, h_s * d_s)
        w["b0.ts.ln.w"] = torch.ones(c_s, dtype=dtype)
        w["b0.ts.ln.b"] = torch.zeros(c_s, dtype=dtype)
        w["b0.ts.a.w"] = r(c_s * 2, c_s)
        w["b0.ts.b.w"] = r(c_s * 2, c_s)
        w["b0.ts.o.w"] = r(c_s, c_s * 2)
    return w


def _make_msa_weights(c_m: int = 8, c_z: int = 8, c_opm: int = 4, h_tri: int = 2, d_tri: int = 4, h_msa: int = 2, d_msa: int = 4) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(77)

    def r(*s):
        return torch.randn(*s, generator=g, dtype=torch.float32) * 0.1

    w = _make_pf_weights(c_z=c_z, c_s=8, h_tri=h_tri, d_tri=d_tri, with_single=False)
    w["b0.opm.ln.w"] = torch.ones(c_m)
    w["b0.opm.ln.b"] = torch.zeros(c_m)
    w["b0.opm.a.w"] = r(c_opm, c_m)
    w["b0.opm.b.w"] = r(c_opm, c_m)
    w["b0.opm.o.w"] = r(c_z, c_opm * c_opm)
    w["b0.opm.o.b"] = r(c_z) + 0.5
    w["b0.pwa.ln_m.w"] = torch.ones(c_m)
    w["b0.pwa.ln_m.b"] = torch.zeros(c_m)
    w["b0.pwa.ln_z.w"] = torch.ones(c_z)
    w["b0.pwa.ln_z.b"] = torch.zeros(c_z)
    w["b0.pwa.b.w"] = r(h_msa, c_z)
    w["b0.pwa.v.w"] = r(h_msa * d_msa, c_m)
    w["b0.pwa.g.w"] = r(h_msa * d_msa, c_m)
    w["b0.pwa.o.w"] = r(c_m, h_msa * d_msa)
    w["b0.tm.ln.w"] = torch.ones(c_m)
    w["b0.tm.ln.b"] = torch.zeros(c_m)
    w["b0.tm.a.w"] = r(c_m * 2, c_m)
    w["b0.tm.b.w"] = r(c_m * 2, c_m)
    w["b0.tm.o.w"] = r(c_m, c_m * 2)
    return w


def _make_diff_weights(c_a: int = 8, c_cond: int = 8, c_z: int = 8, h_s: int = 2, d_s: int = 4) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(99)

    def r(*s):
        return torch.randn(*s, generator=g, dtype=torch.float32) * 0.1

    w: dict[str, torch.Tensor] = {}
    p = "b0.apb"
    w[f"{p}.adaln.ln_s.w"] = torch.ones(c_cond)
    w[f"{p}.adaln.gamma.w"] = r(c_a, c_cond)
    w[f"{p}.adaln.gamma.b"] = r(c_a)
    w[f"{p}.adaln.beta.w"] = r(c_a, c_cond)
    for k in ("q", "k", "v", "g"):
        w[f"{p}.{k}.w"] = r(h_s * d_s, c_a)
    w[f"{p}.q.b"] = r(h_s * d_s)
    w[f"{p}.z.w"] = r(h_s, c_z)
    w[f"{p}.ln_z.w"] = torch.ones(c_z)
    w[f"{p}.o.w"] = r(c_a, h_s * d_s)
    w[f"{p}.og.w"] = r(c_a, c_cond)
    w[f"{p}.og.b"] = torch.full((c_a,), -2.0)

    c = "b0.ct"
    w[f"{c}.adaln.ln_s.w"] = torch.ones(c_cond)
    w[f"{c}.adaln.gamma.w"] = r(c_a, c_cond)
    w[f"{c}.adaln.gamma.b"] = r(c_a)
    w[f"{c}.adaln.beta.w"] = r(c_a, c_cond)
    w[f"{c}.a.w"] = r(c_a * 2, c_a)
    w[f"{c}.b.w"] = r(c_a * 2, c_a)
    w[f"{c}.o.w"] = r(c_a, c_a * 2)
    w[f"{c}.og.w"] = r(c_a, c_cond)
    w[f"{c}.og.b"] = torch.full((c_a,), -2.0)
    return w


# ---------------------------------------------------------------------------
# 1. Zero-CUDA C++ bridge invariants & CPU-stub compile/load test
# ---------------------------------------------------------------------------


def test_torch_bridge_source_invariants_and_contract_compile(tmp_path):
    torch_dir = csrc_root() / "torch_ext"
    core_dir = csrc_root() / "core"
    contract = (torch_dir / "afm_torch_contract.hpp").read_text(encoding="utf-8")
    assert '#include "abi/afm_pairformer_v2_api.h"' in contract
    assert "#else" not in contract, "afm_torch_contract.hpp must not duplicate C-ABI structs"

    bridge = (torch_dir / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    ver = (torch_dir / "afm_torch.ver").read_text(encoding="utf-8")
    # Strip C/C++ comments so docstrings explaining forbidden calls don't trigger false hits.
    code = re.sub(r"/\*.*?\*/", "", bridge, flags=re.DOTALL)
    code = re.sub(r"//.*", "", code)
    for forbidden in ("cudaMalloc", "cudaFree", "cublasCreate", "cublasGemm", "<<<", "__global__", "TORCH_LIBRARY"):
        assert forbidden not in code, f"Forbidden token {forbidden!r} in afm_torch_bridge.cpp"
    assert "afm_torch_*;" in ver and "PyInit_*;" in ver and "local:" in ver

    cc = shutil.which("clang") or shutil.which("gcc")
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cc and cxx

    c_src = tmp_path / "check_contract.c"
    c_src.write_text('#include "afm_torch_contract.hpp"\nint main(void) { return (int)afm_pf_api_version() * 0; }\n')
    subprocess.run(
        [cc, "-std=c11", "-x", "c", "-Wall", "-Wextra", "-Werror", f"-I{torch_dir}", f"-I{core_dir}", "-fsyntax-only", str(c_src)],
        check=True,
    )
    cpp_src = tmp_path / "check_contract.cpp"
    cpp_src.write_text('#include "afm_torch_contract.hpp"\nint main() { return (int)AFM_PF_API_VERSION - 1; }\n')
    subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{torch_dir}", f"-I{core_dir}", "-fsyntax-only", str(cpp_src)],
        check=True,
    )


def test_torch_bridge_cuda_branch_stub_compile(tmp_path):
    """Compile afm_torch_bridge.cpp with -DAFM_TORCH_HAS_CUDA=1 against minimal CUDA header stubs."""
    import sysconfig
    from torch.utils import cpp_extension

    stub_inc = tmp_path / "cuda_stub"
    (stub_inc / "c10" / "cuda").mkdir(parents=True)
    (stub_inc / "ATen" / "cuda").mkdir(parents=True)
    (stub_inc / "c10" / "cuda" / "CUDAGuard.h").write_text(
        """#pragma once
#include <c10/core/Device.h>
namespace c10::cuda {
struct CUDAGuard {
  explicit CUDAGuard(c10::DeviceIndex) {}
};
}
""",
        encoding="utf-8",
    )
    (stub_inc / "c10" / "cuda" / "CUDAStream.h").write_text(
        """#pragma once
#include <c10/core/Device.h>
namespace c10::cuda {
struct CUDAStream {
  void* stream() const { return nullptr; }
};
inline CUDAStream getCurrentCUDAStream(c10::DeviceIndex) { return CUDAStream{}; }
}
""",
        encoding="utf-8",
    )
    (stub_inc / "ATen" / "cuda" / "CUDAContext.h").write_text(
        """#pragma once
#include <c10/core/Device.h>
struct cudaDeviceProp {
  int major;
  int minor;
};
namespace at::cuda {
inline const cudaDeviceProp* getDeviceProperties(c10::DeviceIndex) {
  static constexpr cudaDeviceProp p{12, 0};
  return &p;
}
inline const cudaDeviceProp* getCurrentDeviceProperties() {
  static constexpr cudaDeviceProp p{12, 0};
  return &p;
}
}
""",
        encoding="utf-8",
    )

    torch_dir = csrc_root() / "torch_ext"
    core_dir = csrc_root() / "core"
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx
    cxx11 = int(getattr(getattr(torch, "_C", None), "_GLIBCXX_USE_CXX11_ABI", 1))
    cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-fPIC",
        "-fvisibility=hidden",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DAFM_TORCH_HAS_CUDA=1",
        f"-D_GLIBCXX_USE_CXX11_ABI={cxx11}",
        "-DTORCH_EXTENSION_NAME=ariax_formers_torch_ext_stub",
        f"-I{torch_dir}",
        f"-I{core_dir}",
        f"-I{stub_inc}",
    ]
    for inc in cpp_extension.include_paths(device_type="cpu"):
        cmd.extend(["-isystem", str(inc)])
    py_inc = sysconfig.get_path("include")
    if py_inc:
        cmd.extend(["-isystem", str(py_inc)])
    cmd.extend(["-c", str(torch_dir / "afm_torch_bridge.cpp"), "-o", str(tmp_path / "bridge_cuda_stub.o")])
    subprocess.run(cmd, check=True)


def test_op_flags_match_c_abi_exports_and_bias_detection():
    from ariax_formers.torch import get_native_pf_hit_counts, reset_native_pf_hit_counts

    api_h = (csrc_root() / "core" / "abi" / "afm_pairformer_v2_api.h").read_text(encoding="utf-8")
    defines = re.findall(r"#define\s+AFM_PF_OP_([A-Z0-9_]+)\s+\(1ULL\s*<<\s*(\d+)\)", api_h)
    assert len(defines) >= 16
    for name, shift in defines:
        assert int(getattr(OpFlag, name)) == (1 << int(shift)), f"Mismatch for OpFlag.{name}"
    assert int(OpFlag.SINGLE_PER_BLOCK_BIAS) == (1 << 16)

    for fn_name in ("patch_boltz2", "patch_protenix", "patch_openfold3", "patch_esmfold2", "patch_all"):
        assert callable(getattr(afm, fn_name))
        assert fn_name in afm.__all__

    reset_native_pf_hit_counts()
    assert all(v == 0 for v in get_native_pf_hit_counts().values())

    # Bias detection: bias-free leaves TRIMUL_HAS_BIAS/TRIATTN_HAS_BIAS/OPM_HAS_OUT_BIAS unset.
    pf_nobias = _ArbitraryPairformerTrunk(1, c_z=128, c_s=384, h_tri=4, d_tri=32, h_s=16, d_s=24).eval()
    sp_nobias = boltz2_plugin.detect_boltz2_module(pf_nobias)
    assert sp_nobias is not None
    assert not (sp_nobias.op_flags & int(OpFlag.TRIMUL_HAS_BIAS))
    assert not (sp_nobias.op_flags & int(OpFlag.TRIATTN_HAS_BIAS))

    # Nonzero biases set TRIMUL_HAS_BIAS, TRIATTN_HAS_BIAS, and OPM_HAS_OUT_BIAS.
    pf_bias = _ArbitraryPairformerTrunk(1, c_z=128, c_s=384, h_tri=4, d_tri=32, h_s=16, d_s=24).eval()
    pf_bias.layers[0].tri_mul_out = _MockTriMul(128, outgoing=True, bias=True)
    pf_bias.layers[0].tri_att_start = _MockTriAttn(128, 4, 32, ending=False, bias=True)
    with torch.no_grad():
        pf_bias.layers[0].tri_mul_out.proj_a_in.bias.fill_(0.25)
        pf_bias.layers[0].tri_att_start.linear_o.bias.fill_(0.125)
    sp_bias = boltz2_plugin.detect_boltz2_module(pf_bias)
    assert sp_bias is not None
    assert sp_bias.op_flags & int(OpFlag.TRIMUL_HAS_BIAS)
    assert sp_bias.op_flags & int(OpFlag.TRIATTN_HAS_BIAS)

    msa_bias = _ArbitraryMSATrunk(1, c_m=64, c_z=128, h_tri=4, d_tri=32, c_opm=4).eval()
    with torch.no_grad():
        msa_bias.layers[0].outer_product_mean.proj_o.bias.fill_(0.5)
    sp_msa = boltz2_plugin.detect_boltz2_module(msa_bias)
    assert sp_msa is not None and (sp_msa.op_flags & int(OpFlag.OPM_HAS_OUT_BIAS))


def test_pack_pairformer_slab_key_mapping_matches_c_abi():
    """Validate _map_block_to_pf_pack_dict keys/dtypes against afm_pairformer_v2_api.h."""
    from ariax_formers.torch.ops import _map_block_to_pf_pack_dict

    api_h = (csrc_root() / "core" / "abi" / "afm_pairformer_v2_api.h").read_text(encoding="utf-8")
    struct_fields: dict[str, set[str]] = {}
    for sname in (
        "AfmPfTriMulRaw",
        "AfmPfTriAttnRaw",
        "AfmPfTransRaw",
        "AfmPfSingleApbRaw",
        "AfmPfMsaOpmRaw",
        "AfmPfMsaPwaRaw",
    ):
        m = re.search(rf"typedef struct {sname}\s*\{{(.*?)\}}\s*{sname};", api_h, flags=re.S)
        assert m, f"Missing struct {sname}"
        fields = set(re.findall(r"\*\s*([a-zA-Z0-9_]+)\s*;", m.group(1)))
        struct_fields[sname] = fields

    sub_to_struct = {
        "tm_out": "AfmPfTriMulRaw",
        "tm_in": "AfmPfTriMulRaw",
        "ta_start": "AfmPfTriAttnRaw",
        "ta_end": "AfmPfTriAttnRaw",
        "pair_trans": "AfmPfTransRaw",
        "single_apb": "AfmPfSingleApbRaw",
        "single_trans": "AfmPfTransRaw",
        "msa_opm": "AfmPfMsaOpmRaw",
        "msa_pwa": "AfmPfMsaPwaRaw",
        "msa_trans": "AfmPfTransRaw",
    }

    w_pf = _make_pf_weights(c_z=8, c_s=8, h_tri=2, d_tri=4, h_s=2, d_s=4, with_single=True)
    w_msa = _make_msa_weights(c_m=8, c_z=8, c_opm=4, h_tri=2, d_tri=4, h_msa=2, d_msa=4)
    merged = {**w_pf, **w_msa}
    mapped = _map_block_to_pf_pack_dict(
        merged,
        0,
        device=torch.device("cpu"),
        op_flags=int(
            OpFlag.TRANS_SWIGLU
            | OpFlag.SINGLE_APB
            | OpFlag.SINGLE_Q_BIAS
            | OpFlag.TRIMUL_HAS_BIAS
            | OpFlag.TRIATTN_HAS_BIAS
            | OpFlag.OPM_HAS_LR_BIAS
            | OpFlag.OPM_HAS_OUT_BIAS
        ),
        c_z=8,
        c_z_mid=8,
        c_s=8,
        h_tri=2,
        d_tri=4,
        h_s=2,
        d_s=4,
        c_opm=4,
    )
    assert len(mapped) >= 60
    for key, t in mapped.items():
        sub, fld = key.split(".", 1)
        assert sub in sub_to_struct, f"Unexpected sublayer {sub}"
        assert fld in struct_fields[sub_to_struct[sub]], f"Key {key} missing from {sub_to_struct[sub]}"
        expected_dtype = (
            torch.bfloat16
            if (fld.endswith("_w") or fld in {"w_a", "w_b", "w_out", "w_1", "w_2"})
            else torch.float32
        )
        assert t.dtype == expected_dtype, f"Key {key}: expected {expected_dtype}, got {t.dtype}"
        assert t.is_contiguous()
    # P0 #2 regression: all 5 transition weight names must pack as BF16.
    for bf16_key in (
        "pair_trans.w_a",
        "pair_trans.w_b",
        "pair_trans.w_out",
        "single_trans.w_a",
        "single_trans.w_b",
        "single_trans.w_out",
        "msa_trans.w_a",
        "msa_trans.w_b",
        "msa_trans.w_out",
    ):
        assert mapped[bf16_key].dtype == torch.bfloat16, f"{bf16_key} must be BF16"
    w_relu = _make_pf_weights(c_z=8, c_s=8, h_tri=2, d_tri=4, h_s=2, d_s=4, with_single=False, swiglu=False)
    mapped_relu = _map_block_to_pf_pack_dict(
        w_relu, 0, device=torch.device("cpu"), op_flags=0,
        c_z=8, c_z_mid=8, c_s=0, h_tri=2, d_tri=4, h_s=0, d_s=0, c_opm=0,
    )
    assert mapped_relu["pair_trans.w_1"].dtype == torch.bfloat16
    assert mapped_relu["pair_trans.w_2"].dtype == torch.bfloat16
    assert mapped_relu["pair_trans.b_1"].dtype == torch.float32
    assert mapped_relu["pair_trans.b_2"].dtype == torch.float32
    # P1 #18 regression: diffusion b0.ct.* alias maps into single_trans.* with BF16 weights.
    w_diff = _make_diff_weights()
    mapped_diff = _map_block_to_pf_pack_dict(
        w_diff, 0, device=torch.device("cpu"),
        op_flags=int(OpFlag.SINGLE_ADALN | OpFlag.SINGLE_PRECOMPUTED_BIAS),
        c_z=8, c_z_mid=0, c_s=8, h_tri=0, d_tri=0, h_s=2, d_s=4, c_opm=0,
    )
    for k in (
        "single_trans.adaln_s_ln_scale",
        "single_trans.adaln_gamma_w",
        "single_trans.adaln_gamma_b",
        "single_trans.adaln_beta_w",
        "single_trans.w_a",
        "single_trans.w_b",
        "single_trans.w_out",
        "single_trans.og_w",
        "single_trans.og_b",
    ):
        assert k in mapped_diff, f"Missing diffusion ct->single_trans key {k}"
    assert mapped_diff["single_trans.w_a"].dtype == torch.bfloat16
    assert mapped_diff["single_trans.w_b"].dtype == torch.bfloat16
    assert mapped_diff["single_trans.w_out"].dtype == torch.bfloat16
    # Verify required zero-filled bias partners are materialized.
    for req in (
        "tm_out.left_p_b",
        "tm_out.out_g_b",
        "ta_start.g_b",
        "ta_end.o_b",
        "msa_opm.left_b",
        "msa_opm.right_b",
        "msa_opm.out_b",
    ):
        assert req in mapped, f"Missing required bias key {req}"


def test_torch_bridge_cpu_stub_builds_and_loads(monkeypatch, tmp_path):
    monkeypatch.setenv("AFM_CACHE_DIR", str(tmp_path))
    so_path = build_torch_ext(has_cuda=False)
    assert so_path.is_file()
    ext = load_torch_ext(allow_cpu_stub=True)
    assert ext is not None
    assert int(ext.afm_torch_api_version()) == AFM_PF_API_VERSION
    assert int(ext.afm_torch_has_cuda()) == 0
    with pytest.raises(RuntimeError, match="without AFM_TORCH_HAS_CUDA"):
        ext.afm_torch_query_sizes(
            int(ModelKind.BOLTZ2), 0, 8, 0, 1, 128, 128, 384, 0, 0, 0, 4, 32, 16, 24, 0, 0, 512, 1536, 0,
            1e-5, -1e6, 1e-3, True, False,
        )


# ---------------------------------------------------------------------------
# 2. Custom ops: opcheck, FakeTensor, torch.compile(fullgraph=True, eager), parity
# ---------------------------------------------------------------------------


def test_custom_ops_opcheck_faketensor_and_compile():
    torch.manual_seed(0)
    ws = torch.zeros((256,), dtype=torch.uint8)
    s = torch.randn(1, 4, 8)
    z = torch.randn(1, 4, 4, 8)
    seq_mask = torch.ones(1, 4)
    pair_mask = torch.ones(1, 4, 4)
    m = torch.randn(1, 3, 4, 8)
    msa_mask = torch.ones(1, 3, 4)
    a = torch.randn(1, 4, 8)
    s_cond = torch.randn(1, 4, 8)
    z_bias = torch.randn(1, 4, 4, 2)

    pf_flags = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB | OpFlag.SINGLE_Q_BIAS)
    pf_slab = pack_ref_slab(_make_pf_weights(), model_kind=int(ModelKind.BOLTZ2), op_flags=pf_flags, n_blocks=1)
    po_flags = int(OpFlag.TRANS_SWIGLU)
    po_slab = pack_ref_slab(_make_pf_weights(with_single=False), model_kind=int(ModelKind.ESMFOLD2), op_flags=po_flags, n_blocks=1)
    msa_flags = int(OpFlag.TRANS_SWIGLU | OpFlag.OPM_BIAS_AFTER_MEAN)
    msa_slab = pack_ref_slab(_make_msa_weights(), model_kind=int(ModelKind.MSA_PAIRFORMER), op_flags=msa_flags, n_blocks=1)
    diff_flags = int(OpFlag.SINGLE_ADALN | OpFlag.SINGLE_PRECOMPUTED_BIAS)
    diff_slab = pack_ref_slab(_make_diff_weights(), model_kind=int(ModelKind.DIFFUSION), op_flags=diff_flags, n_blocks=1)

    pf_args = (s, z, seq_mask, pair_mask, pf_slab, ws, int(ModelKind.BOLTZ2), pf_flags, 1, 8, 2, 4, 2, 4, 16, 16, 1e-5, -1e6, True, True)
    po_args = (z, pair_mask, po_slab, ws, int(ModelKind.ESMFOLD2), po_flags, 1, 8, 2, 4, 16, 1e-5, True, True)
    msa_args = (m, z, msa_mask, pair_mask, msa_slab, ws, int(ModelKind.MSA_PAIRFORMER), msa_flags, 1, 8, 4, 2, 4, 2, 4, 16, 16, 1e-5, 1e-3, True, True)
    diff_args = (a, s_cond, z_bias, seq_mask, diff_slab, ws, int(ModelKind.DIFFUSION), diff_flags, 1, 2, 4, 16, 1e-5, -1e9, True)

    opcheck_tests = ("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_static")
    torch.library.opcheck(torch.ops.ariax_formers.pairformer_fwd, pf_args, test_utils=opcheck_tests)
    torch.library.opcheck(torch.ops.ariax_formers.pair_only_fwd, po_args, test_utils=opcheck_tests)
    torch.library.opcheck(torch.ops.ariax_formers.msa_module_fwd, msa_args, test_utils=opcheck_tests)
    torch.library.opcheck(torch.ops.ariax_formers.diff_transformer_fwd, diff_args, test_utils=opcheck_tests)

    # FakeTensor mode: zero data reads, exact shapes/dtypes/devices.
    with FakeTensorMode() as mode:
        fs, fz, fsm, fpm = (mode.from_tensor(t) for t in (s, z, seq_mask, pair_mask))
        fslab, fws = mode.from_tensor(pf_slab), mode.from_tensor(ws)
        fo_s, fo_z, fo_t = torch.ops.ariax_formers.pairformer_fwd(
            fs, fz, fsm, fpm, fslab, fws, int(ModelKind.BOLTZ2), pf_flags, 1, 8, 2, 4, 2, 4, 16, 16, 1e-5, -1e6, True, True
        )
        assert fo_s.shape == s.shape and fo_z.shape == z.shape and fo_t.dtype == torch.uint8 and fo_t.shape == (64,)

    # torch.compile(fullgraph=True, backend="eager")
    def _compiled_all(s_, z_, sm_, pm_, m_, mm_, a_, sc_, zb_):
        so, zo, _ = torch.ops.ariax_formers.pairformer_fwd(
            s_, z_, sm_, pm_, pf_slab, ws, int(ModelKind.BOLTZ2), pf_flags, 1, 8, 2, 4, 2, 4, 16, 16, 1e-5, -1e6, True, False
        )
        po, _ = torch.ops.ariax_formers.pair_only_fwd(
            z_, pm_, po_slab, ws, int(ModelKind.ESMFOLD2), po_flags, 1, 8, 2, 4, 16, 1e-5, True, False
        )
        mo, mzo, _ = torch.ops.ariax_formers.msa_module_fwd(
            m_, z_, mm_, pm_, msa_slab, ws, int(ModelKind.MSA_PAIRFORMER), msa_flags, 1, 8, 4, 2, 4, 2, 4, 16, 16, 1e-5, 1e-3, True, False
        )
        ao, _ = torch.ops.ariax_formers.diff_transformer_fwd(
            a_, sc_, zb_, sm_, diff_slab, ws, int(ModelKind.DIFFUSION), diff_flags, 1, 2, 4, 16, 1e-5, -1e9, False
        )
        return so, zo, po, mo, mzo, ao

    compiled = torch.compile(_compiled_all, fullgraph=True, backend="eager")
    outs_c = compiled(s, z, seq_mask, pair_mask, m, msa_mask, a, s_cond, z_bias)
    outs_e = _compiled_all(s, z, seq_mask, pair_mask, m, msa_mask, a, s_cond, z_bias)
    for c, e in zip(outs_c, outs_e):
        torch.testing.assert_close(c, e, atol=0.0, rtol=0.0)


def test_abi_flag_semantics_and_autograd():
    torch.manual_seed(11)
    ws = torch.zeros((256,), dtype=torch.uint8)
    s = torch.randn(1, 4, 8, requires_grad=True)
    z = torch.randn(1, 4, 4, 8, requires_grad=True)
    seq_mask = torch.ones(1, 4)
    pair_mask = torch.ones(1, 4, 4)

    # 1. TRIMUL_IN_SWAP_AB alters asymmetric TriMul incoming output cleanly.
    w_po = _make_pf_weights(with_single=False)
    slab_std = pack_ref_slab(w_po, model_kind=int(ModelKind.BOLTZ2), op_flags=int(OpFlag.TRANS_SWIGLU), n_blocks=1)
    z_std, _ = torch.ops.ariax_formers.pair_only_fwd(
        z.detach(), pair_mask, slab_std, ws, int(ModelKind.BOLTZ2), int(OpFlag.TRANS_SWIGLU), 1, 8, 2, 4, 16, 1e-5, True, False
    )
    z_swp, _ = torch.ops.ariax_formers.pair_only_fwd(
        z.detach(), pair_mask, slab_std, ws, int(ModelKind.BOLTZ2), int(OpFlag.TRANS_SWIGLU | OpFlag.TRIMUL_IN_SWAP_AB), 1, 8, 2, 4, 16, 1e-5, True, False
    )
    assert not torch.allclose(z_std, z_swp, atol=1e-4)

    # 2. TRIATTN_END_BIAS_NO_TRANSPOSE alters ending TriAttn on asymmetric z.
    z_not, _ = torch.ops.ariax_formers.pair_only_fwd(
        z.detach(), pair_mask, slab_std, ws, int(ModelKind.OPENFOLD3), int(OpFlag.TRANS_SWIGLU | OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE), 1, 8, 2, 4, 16, 1e-5, True, False
    )
    assert not torch.allclose(z_std, z_not, atol=1e-4)

    # 3. OPM_BIAS_AFTER_MEAN: W(P/n)+b != (WP+b)/n when b != 0 and n > 1.
    w_msa = _make_msa_weights()
    slab_msa = pack_ref_slab(w_msa, model_kind=int(ModelKind.MSA_PAIRFORMER), op_flags=int(OpFlag.TRANS_SWIGLU), n_blocks=1)
    m = torch.randn(1, 4, 4, 8)
    mm = torch.ones(1, 4, 4)
    _, z_after, _ = torch.ops.ariax_formers.msa_module_fwd(
        m, z.detach(), mm, pair_mask, slab_msa, ws, int(ModelKind.MSA_PAIRFORMER),
        int(OpFlag.TRANS_SWIGLU | OpFlag.OPM_BIAS_AFTER_MEAN), 1, 8, 4, 2, 4, 2, 4, 16, 16, 1e-5, 1e-3, True, False
    )
    _, z_before, _ = torch.ops.ariax_formers.msa_module_fwd(
        m, z.detach(), mm, pair_mask, slab_msa, ws, int(ModelKind.MSA_PAIRFORMER),
        int(OpFlag.TRANS_SWIGLU), 1, 8, 4, 2, 4, 2, 4, 16, 16, 1e-5, 1e-3, True, False
    )
    assert (z_after - z_before).abs().max().item() > 0.1

    # 4. pairformer_fwd autograd produces finite matching input gradients; tape non-differentiable.
    w_pf = _make_pf_weights()
    pf_flags = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB | OpFlag.SINGLE_Q_BIAS)
    slab_pf = pack_ref_slab(w_pf, model_kind=int(ModelKind.BOLTZ2), op_flags=pf_flags, n_blocks=1)
    s_out, z_out, tape = torch.ops.ariax_formers.pairformer_fwd(
        s, z, seq_mask, pair_mask, slab_pf, ws, int(ModelKind.BOLTZ2), pf_flags, 1, 8, 2, 4, 2, 4, 16, 16, 1e-5, -1e6, True, True
    )
    assert not tape.requires_grad
    loss = (s_out.pow(2).sum() + z_out.pow(2).sum())
    loss.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all() and s.grad.abs().sum() > 0
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# 3. Weight cache invalidation & CUDA Graph capture guard
# ---------------------------------------------------------------------------


def test_weight_cache_invalidation_inference_mode_and_gc():
    cache = TorchWeightSlabCache()
    builds = 0

    def _build(mod: nn.Module) -> torch.Tensor:
        nonlocal builds
        builds += 1
        return mod.weight.detach().clone().view(torch.uint8).reshape(-1)

    mod = nn.Linear(4, 4, bias=False)
    e1 = cache.get_or_build(
        mod, list(mod.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
        model_kind=int(ModelKind.BOLTZ2), op_flags=0, builder=lambda: _build(mod),
    )
    e2 = cache.get_or_build(
        mod, list(mod.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
        model_kind=int(ModelKind.BOLTZ2), op_flags=0, builder=lambda: _build(mod),
    )
    assert e1 is e2 and builds == 1 and not e1.has_inference_tensors

    # In-place mutation bumps _version -> cache miss & repack!
    with torch.no_grad():
        mod.weight.add_(1.0)
    e3 = cache.get_or_build(
        mod, list(mod.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
        model_kind=int(ModelKind.BOLTZ2), op_flags=0, builder=lambda: _build(mod),
    )
    assert e3 is not e1 and builds == 2

    # load_state_dict fires post-hook -> invalidates cache immediately!
    sd = {k: v.clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(sd)
    assert len(cache) == 0
    _ = cache.get_or_build(
        mod, list(mod.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
        model_kind=int(ModelKind.BOLTZ2), op_flags=0, builder=lambda: _build(mod),
    )
    assert builds == 3

    # Explicit invalidate().
    assert cache.invalidate(mod) == 1
    assert len(cache) == 0

    # P1 #16 regression: op_flags MUST be part of the cache key (4 vs 68).
    e_f4 = cache.get_or_build(
        mod, list(mod.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
        model_kind=int(ModelKind.BOLTZ2), op_flags=4, builder=lambda: torch.full((4,), 4, dtype=torch.uint8),
    )
    e_f68 = cache.get_or_build(
        mod, list(mod.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
        model_kind=int(ModelKind.BOLTZ2), op_flags=68, builder=lambda: torch.full((4,), 68, dtype=torch.uint8),
    )
    assert e_f4 is not e_f68 and e_f4.op_flags == 4 and e_f68.op_flags == 68
    assert int(e_f4.slab[0].item()) == 4 and int(e_f68.slab[0].item()) == 68
    assert cache.invalidate(mod) == 2

    # P1 #16 regression: versionless inference-mode tensors bypass automatic caching by default
    # so in-place mutations (1.0 -> 2.0) NEVER return stale cached slabs!
    with torch.inference_mode():
        inf_mod = nn.Linear(4, 4, bias=False)
        inf_mod.weight.fill_(1.0)
        e_inf1 = cache.get_or_build(
            inf_mod, list(inf_mod.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
            model_kind=int(ModelKind.BOLTZ2), op_flags=0, builder=lambda: _build(inf_mod),
        )
        assert e_inf1.has_inference_tensors is True
        assert cache.stats()["inference_entries"] == 0
        inf_mod.weight.fill_(2.0)
        e_inf2 = cache.get_or_build(
            inf_mod, list(inf_mod.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
            model_kind=int(ModelKind.BOLTZ2), op_flags=0, builder=lambda: _build(inf_mod),
        )
        assert e_inf2 is not e_inf1
        assert float(e_inf2.slab.view(torch.float32)[0].item()) == 2.0
        assert cache.stats()["inference_entries"] == 0
        # Explicit opt-in immutable freeze still caches inference tensors.
        e_inf_opt = cache.get_or_build(
            inf_mod, list(inf_mod.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
            model_kind=int(ModelKind.BOLTZ2), op_flags=0, builder=lambda: _build(inf_mod),
            allow_inference_cache=True,
        )
        assert e_inf_opt.has_inference_tensors is True
        assert cache.stats()["inference_entries"] == 1
        assert cache.get_or_build(
            inf_mod, list(inf_mod.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
            model_kind=int(ModelKind.BOLTZ2), op_flags=0, builder=lambda: _build(inf_mod),
            allow_inference_cache=True,
        ) is e_inf_opt

    # Module GC auto-evicts both modules.
    del mod, inf_mod, e1, e2, e3, e_f4, e_f68, e_inf1, e_inf2, e_inf_opt
    gc.collect()
    assert len(cache) == 0


def test_graph_capture_helper_and_lazy_pack_guard():
    cache = TorchWeightSlabCache()
    mod = nn.Linear(4, 4, bias=False)
    calls = 0

    def _prepack():
        return cache.get_or_build(
            mod, list(mod.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
            model_kind=int(ModelKind.BOLTZ2), op_flags=0, builder=lambda: torch.zeros((32,), dtype=torch.uint8),
        ).slab

    def _run(x: torch.Tensor, slab: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        assert slab.dtype == torch.uint8 and ws.dtype == torch.uint8
        return x * 2.0

    x0 = torch.ones(2, 4)
    cg = capture_pairformer_graph(_run, (x0,), prepack_fn=_prepack, cublas_ws_bytes=256, warmup_iters=2, cache=cache)
    assert not cg.is_cuda_graph and cg.warmup_runs == 2 and calls == 3
    torch.testing.assert_close(cg.replay(torch.full((2, 4), 3.0)), torch.full((2, 4), 6.0))

    # Lazy packing inside capture_guard MUST raise RuntimeError!
    fresh_mod = nn.Linear(4, 4, bias=False)
    with capture_guard():
        with pytest.raises(RuntimeError, match="forbidden during CUDA Graph capture"):
            cache.get_or_build(
                fresh_mod, list(fresh_mod.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
                model_kind=int(ModelKind.BOLTZ2), op_flags=0, builder=lambda: torch.zeros((16,), dtype=torch.uint8),
            )


# ---------------------------------------------------------------------------
# 4. End-to-end mock-upstream PyTorch plugin tests + AlphaFold3 plugin tests
# ---------------------------------------------------------------------------


def test_boltz2_plugin_64_block_detection_noseq_msa_parity_and_failopen():
    # Canonical 64-block detection (no forward pass needed to verify structural metadata).
    pf64 = _ArbitraryPairformerTrunk(64, c_z=128, c_s=384, h_tri=4, d_tri=32, h_s=16, d_s=24).eval()
    spec64 = boltz2_plugin.detect_boltz2_module(pf64)
    assert spec64 is not None and spec64.kind == "pairformer" and spec64.is_canonical_depth and spec64.n_blocks == 64

    # Numerical parity on 2-block Boltz-2 Pairformer.
    pf = _ArbitraryPairformerTrunk(2, c_z=128, c_s=384, h_tri=4, d_tri=32, h_s=16, d_s=24).eval()
    for p in pf.parameters():
        p.requires_grad_(False)
    orig_sd_keys = list(pf.state_dict().keys())
    orig_param_ids = [id(p) for p in pf.parameters()]
    s = torch.randn(1, 3, 384)
    z = torch.randn(1, 3, 3, 128)
    sm = torch.ones(1, 3)
    pm = torch.ones(1, 3, 3)
    ref_s, ref_z = pf(s, z, sm, pm)

    res = boltz2_plugin.patch_module(pf)
    assert res.active and res.reason == "patched_pairformer"
    assert list(pf.state_dict().keys()) == orig_sd_keys
    assert [id(p) for p in pf.parameters()] == orig_param_ids
    got_s, got_z = pf(s, z, sm, pm)
    torch.testing.assert_close(got_s, ref_s, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got_z, ref_z, atol=1e-4, rtol=1e-4)

    # Fail-open when requires_grad=True on any parameter (no crash, exact original output).
    next(pf.parameters()).requires_grad_(True)
    fg_s, fg_z = pf(s, z, sm, pm)
    torch.testing.assert_close(fg_s, ref_s, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fg_z, ref_z, atol=1e-5, rtol=1e-5)
    assert not boltz2_plugin.unpatch_module(pf).active

    # PairformerNoSeqModule (C_s=0 affinity head).
    noseq = _ArbitraryPairformerTrunk(2, c_z=128, h_tri=4, d_tri=32, with_single=False).eval()
    for p in noseq.parameters():
        p.requires_grad_(False)
    spec_ns = boltz2_plugin.detect_boltz2_module(noseq)
    assert spec_ns is not None and spec_ns.kind == "pairformer_noseq" and spec_ns.c_s == 0
    ref_ns = noseq(z, pm)
    assert boltz2_plugin.patch_module(noseq).active
    torch.testing.assert_close(noseq(z, pm), ref_ns, atol=1e-4, rtol=1e-4)
    boltz2_plugin.unpatch_module(noseq)

    # MSAModule (4 blocks, C_m=64, C_z=128).
    msa = _ArbitraryMSATrunk(4, c_m=64, c_z=128, h_tri=4, d_tri=32, c_opm=4).eval()
    for p in msa.parameters():
        p.requires_grad_(False)
    spec_m = boltz2_plugin.detect_boltz2_module(msa)
    assert spec_m is not None and spec_m.kind == "msa" and spec_m.is_canonical_depth
    m_in = torch.randn(1, 3, 3, 64)
    mm = torch.ones(1, 3, 3)
    ref_mz, ref_mm = msa(z, m_in, mm, pm)
    assert boltz2_plugin.patch_module(msa).active
    got_mz, got_mm = msa(z, m_in, mm, pm)
    torch.testing.assert_close(got_mz, ref_mz, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got_mm, ref_mm, atol=1e-4, rtol=1e-4)
    boltz2_plugin.unpatch_module(msa)


def test_protenix_v1_and_v2_autodetect_and_parity():
    for c_z, h_tri, expected_variant, expected_kind in (
        (128, 4, "v1", int(ModelKind.PROTENIX_V1)),
        (256, 8, "v2", int(ModelKind.PROTENIX_V2)),
    ):
        pf = _ArbitraryPairformerTrunk(1, c_z=c_z, c_s=384, h_tri=h_tri, d_tri=32, h_s=16, d_s=24, attn_mask_bias=-1e9, layer_attr="blocks").eval()
        for p in pf.parameters():
            p.requires_grad_(False)
        spec = protenix_plugin.detect_protenix_module(pf)
        assert spec is not None and spec.variant == expected_variant and spec.model_kind == expected_kind
        s = torch.randn(1, 3, 384)
        z = torch.randn(1, 3, 3, c_z)
        pm = torch.ones(1, 3, 3)
        sm = torch.ones(1, 3)
        ref_s, ref_z = pf(s, z, sm, pm)
        assert protenix_plugin.patch_module(pf).active
        got_s, got_z = pf(s, z, pm, sm)
        torch.testing.assert_close(got_s, ref_s, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_z, ref_z, atol=1e-4, rtol=1e-4)
        protenix_plugin.unpatch_module(pf)


def test_openfold3_v045_vs_v050_detection_and_parity():
    pf_045 = _ArbitraryPairformerTrunk(1, c_z=128, c_s=384, h_tri=4, d_tri=32, h_s=16, d_s=24, end_bias_no_transpose=False, attn_mask_bias=-1e9, layer_attr="blocks").eval()
    pf_050 = _ArbitraryPairformerTrunk(1, c_z=128, c_s=384, h_tri=4, d_tri=32, h_s=16, d_s=24, end_bias_no_transpose=True, attn_mask_bias=-1e9, layer_attr="blocks").eval()
    pf_045._end_bias_no_transpose = False
    pf_050._end_bias_no_transpose = True
    for m in (pf_045, pf_050):
        for p in m.parameters():
            p.requires_grad_(False)

    sp45 = of3_plugin.detect_openfold3_module(pf_045)
    sp50 = of3_plugin.detect_openfold3_module(pf_050)
    assert sp45 is not None and sp45.variant == "v0.4.5" and not (sp45.op_flags & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE))
    assert sp50 is not None and sp50.variant == "v0.5.0" and (sp50.op_flags & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE))

    s = torch.randn(1, 3, 384)
    z = torch.randn(1, 3, 3, 128)
    sm, pm = torch.ones(1, 3), torch.ones(1, 3, 3)
    for mod, hint in ((pf_045, "0.4.5"), (pf_050, "0.5.0")):
        ref_s, ref_z = mod(s, z, sm, pm)
        assert of3_plugin.patch_module(mod, version_hint=hint).active
        got_s, got_z = mod(s, z, sm, pm)
        torch.testing.assert_close(got_s, ref_s, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_z, ref_z, atol=1e-4, rtol=1e-4)
        of3_plugin.unpatch_module(mod)


def test_esmfold2_full_fast_parity_and_rejects_esmfold_v1():
    # Reject ESMFold v1 (C_z=128, C_s=1024, ReLU, TriAttn present).
    v1_like = nn.Module()
    v1_like.layers = nn.ModuleList([_MockESMFoldV1Block()])
    assert esmfold2_plugin.detect_esmfold2_module(v1_like) is None
    assert not esmfold2_plugin.patch_module(v1_like).active

    # Reject C_z=128 even without TriAttn.
    wrong_cz = _MockESMFold2Trunk(2, c_z=128).eval()
    assert esmfold2_plugin.detect_esmfold2_module(wrong_cz) is None

    # Accept 48-block Full and 24-block Fast ESMFold2 trunks.
    assert esmfold2_plugin.detect_esmfold2_module(_MockESMFold2Trunk(48, c_z=256)).variant == "full"
    assert esmfold2_plugin.detect_esmfold2_module(_MockESMFold2Trunk(24, c_z=256)).variant == "fast"

    # Parity on 2-block ESMFold2 C_z=256 TriMul+SwiGLU pair trunk.
    trunk = _MockESMFold2Trunk(2, c_z=256).eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    spec = esmfold2_plugin.detect_esmfold2_module(trunk)
    assert spec is not None and (spec.op_flags & int(OpFlag.SKIP_TRIATTN)) and (spec.op_flags & int(OpFlag.TRANS_SWIGLU))
    z = torch.randn(1, 3, 3, 256)
    pm = torch.ones(1, 3, 3)
    ref_z = trunk(z, pm)
    assert esmfold2_plugin.patch_module(trunk).active
    torch.testing.assert_close(trunk(z, pm), ref_z, atol=1e-4, rtol=1e-4)
    esmfold2_plugin.unpatch_module(trunk)


def test_plugins_registry_and_alphafold3_mock_hook(monkeypatch):
    plugins = afm.list_plugins()
    for expected in ("alphafold2", "alphafold3", "bindcraft2", "boltz2", "colabdesign", "colabfold", "esmfold2", "mpnn", "openfold3", "protenix"):
        assert expected in plugins

    cfg = af3_plugin.build_af3_pairformer_config(seq_len=32, n_blocks=48)
    assert cfg["abi_version"] == 1 and cfg["model_kind"] == 1 and cfg["C_z"] == 128 and cfg["C_s"] == 384
    assert len(af3_plugin.AFM_PF_FFI_TARGETS) == 4

    # Mock alphafold3.model.network.modules.PairFormerIteration (Layer-2 boundary) to verify reversible hook.
    fake_mod = types.ModuleType("alphafold3.model.network.modules")
    fake_diff_mod = types.ModuleType("alphafold3.model.network.diffusion_transformer")

    class PairFormerIteration:
        with_single = True

        def __call__(self, act, pair_mask, single_act=None, seq_mask=None):
            return ("orig", act, pair_mask, single_act, seq_mask)

    orig_call = PairFormerIteration.__call__
    fake_mod.PairFormerIteration = PairFormerIteration
    fake_pkg = types.ModuleType("alphafold3")
    fake_pkg.__path__ = []  # type: ignore[attr-defined]
    fake_model = types.ModuleType("alphafold3.model")
    fake_model.__path__ = []  # type: ignore[attr-defined]
    fake_network = types.ModuleType("alphafold3.model.network")
    fake_network.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "alphafold3", fake_pkg)
    monkeypatch.setitem(sys.modules, "alphafold3.model", fake_model)
    monkeypatch.setitem(sys.modules, "alphafold3.model.network", fake_network)
    monkeypatch.setitem(sys.modules, "alphafold3.model.network.modules", fake_mod)
    monkeypatch.setitem(sys.modules, "alphafold3.model.network.diffusion_transformer", fake_diff_mod)

    res = af3_plugin.patch_alphafold3()
    assert res.active and "alphafold3.model.network.modules.PairFormerIteration.__call__" in res.patched_symbols
    inst = PairFormerIteration()
    # Fails open cleanly when no FFI backend is set.
    assert inst("z", "pm", "s") == ("orig", "z", "pm", "s", None)

    # Inject mock backend & bfloat16 tensors -> dispatches through FFI hook.
    seen_names: list[str] = []
    af3_plugin.set_af3_ffi_backend(lambda name, _inst, s, z, **_kw: (seen_names.append(name), (s, z))[1])
    try:
        sb = torch.zeros(2, 4, dtype=torch.bfloat16)
        zb = torch.zeros(2, 2, 4, dtype=torch.bfloat16)
        pmb = torch.ones(2, 2, dtype=torch.bfloat16)
        smb = torch.ones(2, dtype=torch.bfloat16)
        out = inst(zb, pmb, sb, smb)
        assert seen_names == ["PairformerIteration"]
        assert isinstance(out, tuple) and torch.equal(out[0], zb) and torch.equal(out[1], sb)
    finally:
        af3_plugin.set_af3_ffi_backend(None)

    assert not af3_plugin.unpatch_alphafold3().active
    assert PairFormerIteration.__call__ is orig_call


# ---------------------------------------------------------------------------
# 5. Option A+ audit regression tests (P0 #3, #4, #5; P1 #12, #13, #15, #16, #17, #18)
# ---------------------------------------------------------------------------


def test_linux_elf_link_command_links_libtorch_and_origin_first(tmp_path):
    from ariax_formers.torch.build import torch_ext_link_command

    core_so = tmp_path / "libariax_formers_core_sm120a_deadbeef.so"
    out_so = tmp_path / "out.so"
    ver = csrc_root() / "torch_ext" / "afm_torch.ver"

    cmd_cpu = torch_ext_link_command(
        "g++", ["bridge.o"], out_so, core_so_path=core_so, is_linux_elf=True, has_cuda=False, version_script=ver
    )
    assert any(a.startswith("-L") and str(tmp_path) not in a for a in cmd_cpu), f"Missing torch -L in {cmd_cpu}"
    origin_idx = cmd_cpu.index("-Wl,-rpath,$ORIGIN")
    torch_rpaths = [i for i, a in enumerate(cmd_cpu) if a.startswith("-Wl,-rpath,") and a != "-Wl,-rpath,$ORIGIN"]
    assert torch_rpaths and origin_idx < min(torch_rpaths)
    for lib in ("-ltorch_python", "-ltorch", "-ltorch_cpu", "-lc10"):
        assert lib in cmd_cpu, f"Missing {lib} in {cmd_cpu}"
    assert "-ltorch_cuda" not in cmd_cpu and "-lc10_cuda" not in cmd_cpu

    cmd_cuda = torch_ext_link_command(
        "g++", ["bridge.o"], out_so, core_so_path=core_so, is_linux_elf=True, has_cuda=True, version_script=ver
    )
    for lib in ("-ltorch_python", "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_cuda", "-lc10_cuda"):
        assert lib in cmd_cuda, f"Missing {lib} in {cmd_cuda}"


def test_weight_cache_native_stream_capture_check(monkeypatch):
    cache = TorchWeightSlabCache()
    fresh_mod = nn.Linear(4, 4, bias=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="forbidden during CUDA Graph capture"):
        cache.get_or_build(
            fresh_mod, list(fresh_mod.parameters()), device="cpu", arch_id=0, precision_policy="bf16",
            model_kind=int(ModelKind.BOLTZ2), op_flags=0, builder=lambda: torch.zeros((16,), dtype=torch.uint8),
        )


def test_weight_validation_copm_trans_factor_and_protenix_msa_kind(monkeypatch):
    from ariax_formers.torch import ops as torch_ops

    # P1 #12: Protenix v1 and v2 MSA modules MUST select ModelKind.MSA_PAIRFORMER (9).
    for c_z, h_tri, variant in ((128, 4, "v1"), (256, 8, "v2")):
        msa = _ArbitraryMSATrunk(2, c_m=64, c_z=c_z, h_tri=h_tri, d_tri=32, c_opm=32).eval()
        spec = protenix_plugin.detect_protenix_module(msa)
        assert spec is not None
        assert spec.kind == "msa" and spec.variant == variant
        assert spec.model_kind == int(ModelKind.MSA_PAIRFORMER) == 9

    # P0 #4: reject inconsistent transition expansion factors during detection.
    bad_pf = _ArbitraryPairformerTrunk(1, c_z=128, c_s=384, h_tri=4, d_tri=32, h_s=16, d_s=24).eval()
    bad_pf.layers[0].transition_z = _MockSwiGLU(128, 128 * 3)
    assert boltz2_plugin.detect_boltz2_module(bad_pf) is None
    assert protenix_plugin.detect_protenix_module(bad_pf) is None
    assert of3_plugin.detect_openfold3_module(bad_pf) is None

    mismatch_pf = _ArbitraryPairformerTrunk(1, c_z=128, c_s=384, h_tri=4, d_tri=32, h_s=16, d_s=24).eval()
    mismatch_pf.layers[0].transition_s = _MockSwiGLU(384, 384 * 2)  # pair is 4x, single is 2x
    assert boltz2_plugin.detect_boltz2_module(mismatch_pf) is None
    assert protenix_plugin.detect_protenix_module(mismatch_pf) is None
    assert of3_plugin.detect_openfold3_module(mismatch_pf) is None

    # P0 #4: native CUDA packing rejects c_opm != 32 and invalid trans_factor.
    fake_ext = types.SimpleNamespace(afm_torch_has_cuda=lambda: 1)
    monkeypatch.setattr(torch_ops, "load_torch_ext", lambda **kw: fake_ext)
    monkeypatch.setattr(torch.device, "type", property(lambda self: "cuda")) if False else None
    orig_device = torch.device

    class _FakeCudaDev:
        type = "cuda"

    monkeypatch.setattr(torch_ops, "torch", types.SimpleNamespace(**{**torch.__dict__, "device": lambda _d: _FakeCudaDev()}))
    with pytest.raises(ValueError, match="c_opm == 32"):
        torch_ops.pack_pairformer_slab(
            {}, device="cuda:0", model_kind=int(ModelKind.MSA_PAIRFORMER), op_flags=0,
            n_blocks=1, c_z=128, c_z_mid=128, c_s=0, c_m=64, h_tri=4, d_tri=32,
            h_s=0, d_s=0, h_m=8, d_m=8, trans_factor=4, c_opm=16,
        )
    with pytest.raises(ValueError, match="trans_factor must be 2 or 4"):
        torch_ops.pack_pairformer_slab(
            {}, device="cuda:0", model_kind=int(ModelKind.BOLTZ2), op_flags=0,
            n_blocks=1, c_z=128, c_z_mid=128, c_s=384, c_m=0, h_tri=4, d_tri=32,
            h_s=16, d_s=24, h_m=0, d_m=0, trans_factor=3,
        )
    del orig_device


def test_batched_b2_dispatch_and_fallback_across_torch_plugins():
    cache = TorchWeightSlabCache()
    # Boltz-2 Pairformer
    b2 = _ArbitraryPairformerTrunk(1, c_z=128, c_s=384, h_tri=4, d_tri=32, h_s=16, d_s=24).eval()
    for p in b2.parameters():
        p.requires_grad_(False)
    s2 = torch.randn(2, 3, 384)
    z2 = torch.randn(2, 3, 3, 128)
    sm2 = torch.ones(2, 3)
    pm2 = torch.ones(2, 3, 3)
    ref_s, ref_z = b2(s2, z2, sm2, pm2)
    assert boltz2_plugin.patch_module(b2, cache=cache).active
    got_s, got_z = b2(s2, z2, sm2, pm2)
    torch.testing.assert_close(got_s, ref_s, atol=0.0, rtol=0.0)
    torch.testing.assert_close(got_z, ref_z, atol=0.0, rtol=0.0)
    assert len(cache) == 0, "B=2 fail-open must not pack/cache a slab"
    boltz2_plugin.unpatch_module(b2)

    # Protenix Pairformer (forward takes s, z, pair_mask, seq_mask)
    class _ProtenixOrderedTrunk(_ArbitraryPairformerTrunk):
        def forward(self, s, z, pair_mask, seq_mask=None):
            sm_eff = torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device) if seq_mask is None else seq_mask
            return super().forward(s, z, sm_eff, pair_mask)

    px = _ProtenixOrderedTrunk(1, c_z=128, c_s=384, h_tri=4, d_tri=32, h_s=16, d_s=24, attn_mask_bias=-1e9, layer_attr="blocks").eval()
    for p in px.parameters():
        p.requires_grad_(False)
    ref_s, ref_z = px(s2, z2, pm2, sm2)
    assert protenix_plugin.patch_module(px, cache=cache).active
    got_s, got_z = px(s2, z2, pm2, sm2)
    torch.testing.assert_close(got_s, ref_s, atol=0.0, rtol=0.0)
    torch.testing.assert_close(got_z, ref_z, atol=0.0, rtol=0.0)
    assert len(cache) == 0
    protenix_plugin.unpatch_module(px)

    # OpenFold3 Pairformer
    of3 = _ArbitraryPairformerTrunk(1, c_z=128, c_s=384, h_tri=4, d_tri=32, h_s=16, d_s=24, attn_mask_bias=-1e9, layer_attr="blocks").eval()
    for p in of3.parameters():
        p.requires_grad_(False)
    ref_s, ref_z = of3(s2, z2, sm2, pm2)
    assert of3_plugin.patch_module(of3, version_hint="0.5.0", cache=cache).active
    got_s, got_z = of3(s2, z2, sm2, pm2)
    torch.testing.assert_close(got_s, ref_s, atol=0.0, rtol=0.0)
    torch.testing.assert_close(got_z, ref_z, atol=0.0, rtol=0.0)
    assert len(cache) == 0
    of3_plugin.unpatch_module(of3)

    # ESMFold2 supports B=2 and shares one packed slab across the batch.
    esm = _MockESMFold2Trunk(1, c_z=256).eval()
    for p in esm.parameters():
        p.requires_grad_(False)
    z2_e = torch.randn(2, 3, 3, 256)
    ref_e = esm(z2_e, pm2)
    assert esmfold2_plugin.patch_module(esm, cache=cache).active
    try:
        key = "esmfold2:pair_only_fwd:cpu"
        before = get_dispatch_stats()["dispatches"].get(key, 0)
        got_e = esm(z2_e, pm2)
        torch.testing.assert_close(got_e, ref_e)
        assert get_dispatch_stats()["dispatches"].get(key, 0) == before + 1
        assert len(cache) == 1
    finally:
        esmfold2_plugin.unpatch_module(esm)
    assert len(cache) == 0


def test_cuda_meta_tape_is_zero_cz_mid_forwarded_per_block_bias_and_ws_keying(monkeypatch):
    from ariax_formers.torch import ops as torch_ops

    # P1 #8 & #17: CUDA FakeTensor tape size is ALWAYS 0 bytes even when save_for_bwd=True.
    assert torch_ops._query_tape_bytes_meta(True, 4, is_cuda=True) == 0
    assert torch_ops._query_tape_bytes_meta(False, 4, is_cuda=True) == 0
    assert torch_ops._query_tape_bytes_meta(True, 4, is_cuda=False) == 256

    # P1 #13: c_z_mid is carried through custom op dispatch (including c_z_mid != c_z).
    captured: list[tuple[str, tuple]] = []

    class _MockExt:
        @staticmethod
        def afm_torch_has_cuda():
            return 1

        @staticmethod
        def afm_torch_pairformer_fwd(*args):
            captured.append(("pf", args))
            return args[0].clone(), args[1].clone(), torch.empty((0,), dtype=torch.uint8)

        @staticmethod
        def afm_torch_diff_transformer_fwd(*args):
            captured.append(("diff", args))
            return args[0].clone(), torch.empty((0,), dtype=torch.uint8)

    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: _MockExt())
    ws = torch.zeros((256,), dtype=torch.uint8)
    s = torch.randn(1, 4, 8)
    z = torch.randn(1, 4, 4, 16)
    sm = torch.ones(1, 4)
    pm = torch.ones(1, 4, 4)
    slab = torch.zeros((256,), dtype=torch.uint8)
    torch.ops.ariax_formers.pairformer_fwd(
        s, z, sm, pm, slab, ws, int(ModelKind.BOLTZ2), int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB),
        2, 8, 2, 8, 2, 4, 64, 32, 1e-5, -1e6, True, True,
    )
    assert captured[-1][0] == "pf"
    assert captured[-1][1][9] == 8, f"Expected c_z_mid=8 forwarded, got {captured[-1][1][9]}"

    # P1 #18: 4D [num_blocks, H_s, L, L] precomputed bias sets OpFlag.SINGLE_PER_BLOCK_BIAS.
    a = torch.randn(2, 4, 8)
    sc = torch.randn(2, 4, 8)
    pb_4d = torch.randn(2, 2, 4, 4)  # [num_blocks=2, H_s=2, L=4, L=4]
    diff_flags = int(OpFlag.SINGLE_ADALN | OpFlag.SINGLE_PRECOMPUTED_BIAS)
    torch.ops.ariax_formers.diff_transformer_fwd(
        a, sc, pb_4d, sm, slab, ws, int(ModelKind.DIFFUSION), diff_flags,
        2, 2, 4, 16, 1e-5, -1e9, False,
    )
    assert captured[-1][0] == "diff"
    assert captured[-1][1][7] & int(OpFlag.SINGLE_PER_BLOCK_BIAS)

    # P1 #18 CPU reference: per-block [num_blocks, H_s, L, L] uses distinct block slices.
    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: None)
    w0 = _make_diff_weights()
    w_all = dict(w0)
    for k, v in w0.items():
        w_all["b1." + k[3:]] = v.clone()
    d_slab = pack_ref_slab(w_all, model_kind=int(ModelKind.DIFFUSION), op_flags=diff_flags, n_blocks=2)
    torch.manual_seed(123)
    pb_diff = torch.stack([torch.zeros(2, 4, 4), torch.randn(2, 4, 4) * 3.0], dim=0)
    pb_zero = torch.stack([torch.zeros(2, 4, 4), torch.zeros(2, 4, 4)], dim=0)
    o_diff, _ = torch.ops.ariax_formers.diff_transformer_fwd(
        a, sc, pb_diff, sm, d_slab, ws, int(ModelKind.DIFFUSION), diff_flags, 2, 2, 4, 16, 1e-5, -1e9, False
    )
    o_zero, _ = torch.ops.ariax_formers.diff_transformer_fwd(
        a, sc, pb_zero, sm, d_slab, ws, int(ModelKind.DIFFUSION), diff_flags, 2, 2, 4, 16, 1e-5, -1e9, False
    )
    assert not torch.allclose(o_diff, o_zero, atol=1e-4)

    # P1 #15: plugin workspace cache is keyed by (dev_idx, stream_id) on CUDA.
    boltz2_plugin._WS_CACHE.clear()
    cur_stream = [111]

    class _FakeCudaDev:
        type = "cuda"
        index = 0

        def __eq__(self, other):
            return getattr(other, "type", None) == "cuda" and getattr(other, "index", None) == 0

    import ariax_formers.torch.graphs as afm_graphs

    allocs: list[int] = []
    monkeypatch.setattr(torch, "device", lambda _d: _FakeCudaDev())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _idx: types.SimpleNamespace(cuda_stream=cur_stream[0]))
    monkeypatch.setattr(afm_graphs, "allocate_cublas_workspace", lambda dev, nbytes=0: (allocs.append(nbytes), types.SimpleNamespace(device=dev, id=len(allocs)))[1])
    ws1 = boltz2_plugin._get_workspace("cuda:0")
    ws1_again = boltz2_plugin._get_workspace("cuda:0")
    cur_stream[0] = 222
    ws2 = boltz2_plugin._get_workspace("cuda:0")
    assert ws1 is ws1_again and ws1 is not ws2
    assert len(allocs) == 2 and all(n == afm_graphs.DEFAULT_CUBLAS_WS_BYTES for n in allocs)
    boltz2_plugin._WS_CACHE.clear()
