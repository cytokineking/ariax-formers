# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU regression suite for Track H4 PyTorch folding plugin hardening.

Covers:
  1. OpenFold3 single_mask= binding, _mask_trans=False decline, real MSAModuleStack
     (opm_first=True, layers[-1].msa_att_row=None, bare z return), unknown variant fail-open.
  2. copy.deepcopy safety + weakref GC across Boltz-2, BoltzGen, Protenix, OpenFold3.
  3. Non-binary mask (0.75) rejection and in-place mutated all_valid tag invalidation.
  4. Boltz-1 trunk.MSAModule & BoltzGen trunk.MSAModule set MSA_OPM_AFTER_PWA.
  5. DiffusionTransformer strict contracts (to_keys, multiplicity, model_cache,
     Protenix positional n_queries, OpenFold3 use_cross_attention/n_query,
     multi-sample heterogeneous seq_mask).
  6. BoltzGen PairformerModule mixed FP32 s + BF16 z cast-and-restore regime.
  7. Unsupported CUDA SM (detect_cuda_arch_id -> None), CUDA FP16/FP32 decline,
     invalid AFM_PRECISION warning fallback, capture guard, injected slab RuntimeError.
  8. All-blocks checks (post_layer_norm on block 3, refuse single+pair -> pair_only
     downgrade, lucidrains SwiGLU chunk swap, Protenix msa_configs, Boltz-2 subsample_msa).
"""
from __future__ import annotations

import copy
import gc
import importlib.metadata
import math
import sys
import types
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
from ariax_formers.plugins import (
    boltz2 as boltz2_plugin,
    boltzgen as boltzgen_plugin,
    openfold3 as of3_plugin,
    protenix as protenix_plugin,
)
from ariax_formers.torch import build as torch_build
from ariax_formers.torch.ops import OpFlag
from ariax_formers.torch.weight_cache import TorchWeightSlabCache


def _freeze_mod(mod: nn.Module, seed: int = 7) -> nn.Module:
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
            p.requires_grad_(False)
    return mod.eval()


class _TriMul(nn.Module):
    def __init__(self, c_z: int, c_mid: int, outgoing: bool) -> None:
        super().__init__()
        self.outgoing = outgoing
        self.norm_in = nn.LayerNorm(c_z)
        self.norm_out = nn.LayerNorm(c_mid)
        self.proj_a_in = nn.Linear(c_z, c_mid, bias=False)
        self.proj_a_gate = nn.Linear(c_z, c_mid, bias=False)
        self.proj_b_in = nn.Linear(c_z, c_mid, bias=False)
        self.proj_b_gate = nn.Linear(c_z, c_mid, bias=False)
        self.proj_out = nn.Linear(c_mid, c_z, bias=False)
        self.proj_out_gate = nn.Linear(c_z, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        zn = self.norm_in(z.float())
        m = mask.float().unsqueeze(-1)
        a = self.proj_a_in(zn) * torch.sigmoid(self.proj_a_gate(zn)) * m
        b = self.proj_b_in(zn) * torch.sigmoid(self.proj_b_gate(zn)) * m
        eq = "...ikc,...jkc->...ijc" if self.outgoing else "...kic,...kjc->...ijc"
        out = torch.einsum(eq, a, b)
        return (self.proj_out(self.norm_out(out)) * torch.sigmoid(self.proj_out_gate(zn))).to(z.dtype)


class _TriAttn(nn.Module):
    def __init__(self, c_z: int, h: int, d: int, ending: bool, *, end_no_transpose: bool = False) -> None:
        super().__init__()
        self.ending = ending
        self._end_bias_no_transpose = end_no_transpose
        self.h = h
        self.d = d
        self.layer_norm = nn.LayerNorm(c_z)
        self.linear_q = nn.Linear(c_z, h * d, bias=False)
        self.linear_k = nn.Linear(c_z, h * d, bias=False)
        self.linear_v = nn.Linear(c_z, h * d, bias=False)
        self.linear_g = nn.Linear(c_z, h * d, bias=False)
        self.linear_b = nn.Linear(c_z, h, bias=False)
        self.linear_o = nn.Linear(h * d, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor, attn_mask_bias: float = -1e9) -> torch.Tensor:
        if self.ending and self._end_bias_no_transpose:
            bias = self.linear_b(self.layer_norm(z.float()))
            zt = z.float().transpose(-3, -2)
            mt = mask.float().transpose(-2, -1)
            zf = self.layer_norm(zt)
        else:
            zt = z.float().transpose(-3, -2) if self.ending else z.float()
            mt = mask.float().transpose(-2, -1) if self.ending else mask.float()
            zf = self.layer_norm(zt)
            bias = self.linear_b(zf)
        lead, seq_len = zf.shape[:-3], zf.shape[-2]
        q = self.linear_q(zf).reshape(*lead, seq_len, seq_len, self.h, self.d)
        k = self.linear_k(zf).reshape(*lead, seq_len, seq_len, self.h, self.d)
        v = self.linear_v(zf).reshape(*lead, seq_len, seq_len, self.h, self.d)
        g = torch.sigmoid(self.linear_g(zf)).reshape(*lead, seq_len, seq_len, self.h, self.d)
        b = bias.permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (self.d ** -0.5)
        logits = logits + b.unsqueeze(-4) + (1.0 - mt.unsqueeze(-2).unsqueeze(-2)) * attn_mask_bias
        attn = torch.softmax(logits, dim=-1)
        out = (torch.einsum("...ihqk,...ikhd->...iqhd", attn, v) * g).reshape(*lead, seq_len, seq_len, self.h * self.d)
        out = self.linear_o(out)
        return (out.transpose(-3, -2) if self.ending else out).to(z.dtype)


class _APB(nn.Module):
    def __init__(self, c_s: int, c_z: int, h: int, d: int, *, q_bias: bool = True) -> None:
        super().__init__()
        self.h = h
        self.d = d
        self.norm_s = nn.LayerNorm(c_s)
        self.norm_z = nn.LayerNorm(c_z)
        self.proj_z = nn.Linear(c_z, h, bias=False)
        self.proj_q = nn.Linear(c_s, h * d, bias=q_bias)
        self.proj_k = nn.Linear(c_s, h * d, bias=False)
        self.proj_v = nn.Linear(c_s, h * d, bias=False)
        self.proj_g = nn.Linear(c_s, h * d, bias=False)
        self.proj_o = nn.Linear(h * d, c_s, bias=False)

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor, attn_mask_bias: float = -1e9) -> torch.Tensor:
        sf = self.norm_s(s.float())
        zf = self.norm_z(z.float())
        lead, seq_len = sf.shape[:-2], sf.shape[-2]
        q = self.proj_q(sf).reshape(*lead, seq_len, self.h, self.d)
        k = self.proj_k(sf).reshape(*lead, seq_len, self.h, self.d)
        v = self.proj_v(sf).reshape(*lead, seq_len, self.h, self.d)
        g = torch.sigmoid(self.proj_g(sf)).reshape(*lead, seq_len, self.h, self.d)
        b = self.proj_z(zf).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.d ** -0.5) + b
        logits = logits + (1.0 - mask.float().unsqueeze(-2).unsqueeze(-2)) * attn_mask_bias
        attn = torch.softmax(logits, dim=-1)
        out = (torch.einsum("...hij,...jhd->...ihd", attn, v) * g).reshape(*lead, seq_len, self.h * self.d)
        return self.proj_o(out).to(s.dtype)


class _SwiGLU3(nn.Module):
    def __init__(self, c: int, factor: int = 2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.fc1 = nn.Linear(c, c * factor, bias=False)
        self.fc2 = nn.Linear(c, c * factor, bias=False)
        self.fc3 = nn.Linear(c * factor, c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = self.norm(x.float())
        return self.fc3(F.silu(self.fc1(xf)) * self.fc2(xf)).to(x.dtype)


class _ReLU2(nn.Module):
    def __init__(self, c: int, factor: int = 2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.w1 = nn.Linear(c, c * factor, bias=False)
        self.w2 = nn.Linear(c * factor, c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.relu(self.w1(self.norm(x.float())))).to(x.dtype)


class _PFBlock(nn.Module):
    def __init__(
        self,
        c_z: int = 128,
        c_s: int = 64,
        h_tri: int = 4,
        d_tri: int = 32,
        h_s: int = 4,
        d_s: int = 16,
        *,
        end_no_transpose: bool = False,
        attn_mask_bias: float = -1e9,
    ) -> None:
        super().__init__()
        self.attn_mask_bias = attn_mask_bias
        self.tri_mul_out = _TriMul(c_z, c_z, True)
        self.tri_mul_in = _TriMul(c_z, c_z, False)
        self.tri_att_start = _TriAttn(c_z, h_tri, d_tri, False)
        self.tri_att_end = _TriAttn(c_z, h_tri, d_tri, True, end_no_transpose=end_no_transpose)
        self.transition_z = _SwiGLU3(c_z, 2)
        self.attention_pair_bias = _APB(c_s, c_z, h_s, d_s)
        self.transition_s = _SwiGLU3(c_s, 2)

    def forward(self, s: torch.Tensor, z: torch.Tensor, seq_mask: torch.Tensor, pair_mask: torch.Tensor):
        z = z + self.tri_mul_out(z, pair_mask)
        z = z + self.tri_mul_in(z, pair_mask)
        z = z + self.tri_att_start(z, pair_mask, attn_mask_bias=self.attn_mask_bias)
        z = z + self.tri_att_end(z, pair_mask, attn_mask_bias=self.attn_mask_bias)
        z = z + self.transition_z(z)
        s = s + self.attention_pair_bias(s, z, seq_mask, attn_mask_bias=self.attn_mask_bias)
        s = s + self.transition_s(s)
        return s, z


class _B2Pairformer(nn.Module):
    def __init__(self, n_blocks: int = 1, c_z: int = 128, c_s: int = 64) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_PFBlock(c_z=c_z, c_s=c_s, attn_mask_bias=-1e6) for _ in range(n_blocks)])

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor | None = None, pair_mask: torch.Tensor | None = None):
        sm = torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device) if mask is None else mask
        pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
        for blk in self.layers:
            s, z = blk(s, z, sm, pm)
        return s, z


class _BGPairformer(nn.Module):
    def __init__(self, n_blocks: int = 1, c_z: int = 128, c_s: int = 64) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_PFBlock(c_z=c_z, c_s=c_s, attn_mask_bias=-1e6) for _ in range(n_blocks)])

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor, pair_mask: torch.Tensor):
        for blk in self.layers:
            s, z = blk(s, z, mask, pair_mask)
        return s, z


class _PXPairformer(nn.Module):
    def __init__(self, n_blocks: int = 1, c_z: int = 128, c_s: int = 64) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_PFBlock(c_z=c_z, c_s=c_s, attn_mask_bias=-1e9) for _ in range(n_blocks)])

    def forward(self, s: torch.Tensor, z: torch.Tensor, seq_mask: torch.Tensor, pair_mask: torch.Tensor):
        for blk in self.layers:
            s, z = blk(s, z, seq_mask, pair_mask)
        return s, z


class _OF3PairFormerStack(nn.Module):
    def __init__(self, n_blocks: int = 1, c_z: int = 128, c_s: int = 64, *, end_no_transpose: bool = True) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_PFBlock(c_z=c_z, c_s=c_s, end_no_transpose=end_no_transpose, attn_mask_bias=-1e9) for _ in range(n_blocks)]
        )

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        single_mask: torch.Tensor | None = None,
        pair_mask: torch.Tensor | None = None,
        chunk_size: int | None = None,
        _mask_trans: bool = True,
    ):
        del chunk_size
        sm = torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device) if single_mask is None else single_mask
        pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
        if not _mask_trans:
            return s + 1.0, z + 1.0
        for blk in self.layers:
            s, z = blk(s, z, sm, pm)
        return s, z


class _OPM(nn.Module):
    def __init__(self, c_m: int, c_z: int, c_opm: int, *, bias_after: bool = False) -> None:
        super().__init__()
        self.bias_after = bias_after
        self.norm = nn.LayerNorm(c_m)
        self.proj_a = nn.Linear(c_m, c_opm, bias=False)
        self.proj_b = nn.Linear(c_m, c_opm, bias=False)
        self.proj_o = nn.Linear(c_opm * c_opm, c_z, bias=True)

    def forward(self, m: torch.Tensor, msa_mask: torch.Tensor) -> torch.Tensor:
        mf = self.norm(m.float())
        mm = msa_mask.float().unsqueeze(-1)
        a = self.proj_a(mf) * mm
        b = self.proj_b(mf) * mm
        lead, seq_len = mf.shape[:-3], mf.shape[-2]
        outer = torch.einsum("...nic,...njd->...ijcd", a, b).reshape(*lead, seq_len, seq_len, -1)
        denom = torch.einsum("...ni,...nj->...ij", msa_mask.float(), msa_mask.float()).unsqueeze(-1) + 1e-3
        out = self.proj_o(outer / denom) if self.bias_after else (self.proj_o(outer) / denom)
        return out.to(m.dtype)


class _PWA(nn.Module):
    def __init__(self, c_m: int, c_z: int, h: int, d: int) -> None:
        super().__init__()
        self.h = h
        self.d = d
        self.norm_m = nn.LayerNorm(c_m)
        self.norm_z = nn.LayerNorm(c_z)
        self.proj_v = nn.Linear(c_m, h * d, bias=False)
        self.proj_g = nn.Linear(c_m, h * d, bias=False)
        self.proj_z = nn.Linear(c_z, h, bias=False)
        self.proj_o = nn.Linear(h * d, c_m, bias=False)

    def forward(self, m: torch.Tensor, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        mf = self.norm_m(m.float())
        zf = self.norm_z(z.float())
        lead, n_msa, seq_len = mf.shape[:-3], mf.shape[-3], mf.shape[-2]
        v = self.proj_v(mf).reshape(*lead, n_msa, seq_len, self.h, self.d)
        g = torch.sigmoid(self.proj_g(mf)).reshape(*lead, n_msa, seq_len, self.h, self.d)
        b = self.proj_z(zf).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = b + (1.0 - pair_mask.float().unsqueeze(-3)) * -1e9
        w = torch.softmax(logits, dim=-1)
        out = (torch.einsum("...hij,...njhd->...nihd", w, v) * g).reshape(*lead, n_msa, seq_len, self.h * self.d)
        return self.proj_o(out).to(m.dtype)


class _MSABlock(nn.Module):
    def __init__(
        self,
        c_m: int = 16,
        c_z: int = 16,
        c_opm: int = 4,
        h_tri: int = 2,
        d_tri: int = 8,
        h_msa: int = 2,
        d_msa: int = 8,
        *,
        skip_m_update: bool = False,
        opm_first: bool = True,
        end_no_transpose: bool = False,
        bias_after: bool = False,
        of3_names: bool = False,
    ) -> None:
        super().__init__()
        self.opm_first = opm_first
        self.outer_product_mean = _OPM(c_m, c_z, c_opm, bias_after=bias_after)
        if skip_m_update:
            self.msa_att_row = None
            self.msa_transition = None
        else:
            pwa = _PWA(c_m, c_z, h_msa, d_msa)
            if of3_names:
                self.msa_att_row = pwa
            else:
                self.pair_weighted_averaging = pwa
            self.msa_transition = _SwiGLU3(c_m, 2)
        self.tri_mul_out = _TriMul(c_z, c_z, True)
        self.tri_mul_in = _TriMul(c_z, c_z, False)
        self.tri_att_start = _TriAttn(c_z, h_tri, d_tri, False)
        self.tri_att_end = _TriAttn(c_z, h_tri, d_tri, True, end_no_transpose=end_no_transpose)
        self.pair_transition = _SwiGLU3(c_z, 2)

    def forward(self, m: torch.Tensor, z: torch.Tensor, msa_mask: torch.Tensor, pair_mask: torch.Tensor):
        pwa = getattr(self, "msa_att_row", None) or getattr(self, "pair_weighted_averaging", None)
        if self.opm_first:
            z = z + self.outer_product_mean(m, msa_mask)
            if pwa is not None:
                m = m + pwa(m, z, pair_mask)
            if self.msa_transition is not None:
                m = m + self.msa_transition(m)
        else:
            if pwa is not None:
                m = m + pwa(m, z, pair_mask)
            if self.msa_transition is not None:
                m = m + self.msa_transition(m)
            z = z + self.outer_product_mean(m, msa_mask)
        z = z + self.tri_mul_out(z, pair_mask)
        z = z + self.tri_mul_in(z, pair_mask)
        z = z + self.tri_att_start(z, pair_mask, attn_mask_bias=-1e9)
        z = z + self.tri_att_end(z, pair_mask, attn_mask_bias=-1e9)
        z = z + self.pair_transition(z)
        return m, z


class _AdaLN(nn.Module):
    def __init__(self, c_s: int) -> None:
        super().__init__()
        self.ln_s = nn.LayerNorm(c_s, elementwise_affine=False)
        self.gamma = nn.Linear(c_s, c_s, bias=True)
        self.beta = nn.Linear(c_s, c_s, bias=False)

    def forward(self, a: torch.Tensor, s_cond: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.gamma(s_cond)) * self.ln_s(a) + self.beta(s_cond)


class _DiffAttn(nn.Module):
    def __init__(self, c_s: int, c_z: int, h_s: int, d_s: int) -> None:
        super().__init__()
        self.num_heads = h_s
        self.d_s = d_s
        self.adaln = _AdaLN(c_s)
        self.norm_z = nn.LayerNorm(c_z)
        self.proj_z = nn.Linear(c_z, h_s, bias=False)
        self.proj_q = nn.Linear(c_s, h_s * d_s, bias=False)
        self.proj_k = nn.Linear(c_s, h_s * d_s, bias=False)
        self.proj_v = nn.Linear(c_s, h_s * d_s, bias=False)
        self.proj_g = nn.Linear(c_s, h_s * d_s, bias=False)
        self.proj_o = nn.Linear(h_s * d_s, c_s, bias=False)
        self.og = nn.Linear(c_s, c_s, bias=True)

    def forward(self, a: torch.Tensor, s_cond: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.adaln(a, s_cond)
        lead, seq_len = x.shape[:-2], x.shape[-2]
        q = self.proj_q(x).reshape(*lead, seq_len, self.num_heads, self.d_s)
        k = self.proj_k(x).reshape(*lead, seq_len, self.num_heads, self.d_s)
        v = self.proj_v(x).reshape(*lead, seq_len, self.num_heads, self.d_s)
        g = torch.sigmoid(self.proj_g(x)).reshape(*lead, seq_len, self.num_heads, self.d_s)
        b = self.proj_z(self.norm_z(z)).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.d_s ** -0.5) + b
        logits = logits + (1.0 - mask.float().unsqueeze(-2).unsqueeze(-2)) * -1e9
        out = (torch.einsum("...hij,...jhd->...ihd", torch.softmax(logits, dim=-1), v) * g).reshape(
            *lead, seq_len, self.num_heads * self.d_s
        )
        return torch.sigmoid(self.og(s_cond)) * self.proj_o(out)


class _DiffTrans(nn.Module):
    def __init__(self, c_s: int) -> None:
        super().__init__()
        self.adaln = _AdaLN(c_s)
        self.norm = nn.LayerNorm(c_s)
        self.fc1 = nn.Linear(c_s, c_s * 2, bias=False)
        self.fc2 = nn.Linear(c_s, c_s * 2, bias=False)
        self.fc3 = nn.Linear(c_s * 2, c_s, bias=False)
        self.og = nn.Linear(c_s, c_s, bias=True)

    def forward(self, a: torch.Tensor, s_cond: torch.Tensor) -> torch.Tensor:
        x = self.norm(self.adaln(a, s_cond))
        return torch.sigmoid(self.og(s_cond)) * self.fc3(F.silu(self.fc1(x)) * self.fc2(x))


class _DiffBlock(nn.Module):
    def __init__(self, c_s: int = 16, c_z: int = 16, h_s: int = 2, d_s: int = 8) -> None:
        super().__init__()
        self.attention = _DiffAttn(c_s, c_z, h_s, d_s)
        self.transition = _DiffTrans(c_s)

    def forward(self, a: torch.Tensor, s_cond: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        a = a + self.attention(a, s_cond, z, mask)
        a = a + self.transition(a, s_cond)
        return a


class _MockDT(nn.Module):
    def __init__(self, c_s: int = 16, c_z: int = 16, h_s: int = 2, d_s: int = 8) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_DiffBlock(c_s, c_z, h_s, d_s)])

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        seq_mask: torch.Tensor | None = None,
        *,
        to_keys: Any = None,
        multiplicity: int = 1,
        model_cache: Any = None,
    ) -> torch.Tensor:
        if to_keys is not None or multiplicity != 1 or model_cache is not None:
            return a + 7.0
        sm = torch.ones((a.shape[-2],), dtype=a.dtype, device=a.device) if seq_mask is None else seq_mask
        if sm.ndim == 2 and sm.shape[0] == a.shape[0]:
            sm_eff = sm.unsqueeze(-2).unsqueeze(-2)
            out_list = []
            for b in range(a.shape[0]):
                out_list.append(self.layers[0](a[b : b + 1], s[b : b + 1], z[b : b + 1], sm[b : b + 1]))
            del sm_eff
            return torch.cat(out_list, dim=0)
        return self.layers[0](a, s, z, sm)


# ---------------------------------------------------------------------------
# 1. OpenFold3 single_mask=, _mask_trans=False, MSAModuleStack bare z, unknown variant
# ---------------------------------------------------------------------------


def test_openfold3_single_mask_mask_trans_msa_stack_and_unknown_variant(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(1)
    reset_dispatch_stats()
    mod = _freeze_mod(_OF3PairFormerStack(n_blocks=1, c_z=16, c_s=16, end_no_transpose=True))
    s = torch.randn(1, 5, 16)
    z = torch.randn(1, 5, 5, 16)
    single_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])
    pair_mask = single_mask.unsqueeze(-1) * single_mask.unsqueeze(-2)
    ref_s, ref_z = mod(s, z, single_mask=single_mask, pair_mask=pair_mask)
    ref_mt_s, ref_mt_z = mod(s, z, single_mask=single_mask, pair_mask=pair_mask, _mask_trans=False)

    assert of3_plugin.patch_module(mod, version_hint="0.5.0", cache=TorchWeightSlabCache()).active
    try:
        got_s, got_z = mod(s, z, single_mask=single_mask, pair_mask=pair_mask)
        got_pos_s, got_pos_z = mod(s, z, single_mask, pair_mask)
        assert torch.allclose(got_s, ref_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_z, ref_z, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_s, got_pos_s, atol=0.0, rtol=0.0)
        assert torch.allclose(got_z, got_pos_z, atol=0.0, rtol=0.0)

        # _mask_trans=False MUST decline cleanly to stock!
        mt_s, mt_z = mod(s, z, single_mask=single_mask, pair_mask=pair_mask, _mask_trans=False)
        assert torch.equal(mt_s, ref_mt_s)
        assert torch.equal(mt_z, ref_mt_z)
    finally:
        of3_plugin.unpatch_module(mod)

    # Real OpenFold3 MSAModuleStack: opm_first=True, layers[-1].msa_att_row=None, bare z return!
    class MSAModuleStack(nn.Module):
        __module__ = "openfold3.core.model.latent.msa_module"

        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList(
                [
                    _MSABlock(c_m=16, c_z=16, opm_first=True, end_no_transpose=True, of3_names=True),
                    _MSABlock(c_m=16, c_z=16, skip_m_update=True, opm_first=True, end_no_transpose=True, of3_names=True),
                ]
            )

        def forward(self, m: torch.Tensor, z: torch.Tensor, msa_mask: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
            for blk in self.layers:
                m, z = blk(m, z, msa_mask, pair_mask)
            return z

    msa = _freeze_mod(MSAModuleStack())
    m_in = torch.randn(1, 3, 4, 16)
    z_in = torch.randn(1, 4, 4, 16)
    mm = torch.ones(1, 3, 4)
    pm = torch.ones(1, 4, 4)
    ref_msa_z = msa(m_in, z_in, mm, pm)
    sp = of3_plugin.detect_openfold3_module(msa, version_hint="0.5.0")
    assert sp is not None and sp.kind == "msa" and sp.returns_bare_z is True
    assert bool(sp.op_flags & int(OpFlag.MSA_SKIP_LAST_M_UPDATE))
    assert not bool(sp.op_flags & int(OpFlag.MSA_OPM_AFTER_PWA))
    assert of3_plugin.patch_module(msa, version_hint="0.5.0", cache=TorchWeightSlabCache()).active
    try:
        got_msa_z = msa(m_in, z_in, mm, pm)
        assert isinstance(got_msa_z, torch.Tensor), f"Expected bare z tensor, got {type(got_msa_z)}"
        assert torch.allclose(got_msa_z, ref_msa_z, atol=1e-4, rtol=1e-4)
    finally:
        of3_plugin.unpatch_module(msa)

    # Unknown version/bias orientation (no hint, no attr, probe returns None, no source, no metadata) -> return None!
    monkeypatch.delenv("AFM_OPENFOLD3_VERSION", raising=False)
    monkeypatch.setattr(of3_plugin, "_probe_of3_end_bias_no_transpose_diag", lambda *a, **kw: {"result": None, "reason": "forced"})
    monkeypatch.setattr(of3_plugin, "_probe_of3_block_end_bias_diag", lambda *a, **kw: {"result": None, "reason": "forced"})
    monkeypatch.setattr(of3_plugin, "_infer_of3_variant_from_block_source", lambda *a, **kw: None)
    monkeypatch.setattr(of3_plugin, "_infer_of3_variant_from_source", lambda *a, **kw: None)

    def _no_pkg(_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError("openfold3")

    monkeypatch.setattr(importlib.metadata, "version", _no_pkg)
    monkeypatch.setitem(sys.modules, "openfold3", types.ModuleType("openfold3"))
    unk = _freeze_mod(_OF3PairFormerStack(n_blocks=1, c_z=16, c_s=16))
    delattr(unk.layers[0].tri_att_end, "_end_bias_no_transpose")
    var, flag, src = of3_plugin._resolve_of3_variant_with_source(unk, allow_probe=True)
    assert src == "unknown" and var == "unknown" and flag is False
    assert of3_plugin.detect_openfold3_module(unk) is None
    assert not of3_plugin.patch_module(unk).active


# ---------------------------------------------------------------------------
# 2. copy.deepcopy safety + weakref GC across all 4 plugins
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,plugin,factory,patch_kw",
    [
        ("boltz2", boltz2_plugin, lambda: _freeze_mod(_B2Pairformer(1, 128, 64)), {}),
        ("boltzgen", boltzgen_plugin, lambda: _freeze_mod(_BGPairformer(1, 128, 64)), {}),
        ("protenix", protenix_plugin, lambda: _freeze_mod(_PXPairformer(1, 128, 64)), {}),
        ("openfold3", of3_plugin, lambda: _freeze_mod(_OF3PairFormerStack(1, 128, 64)), {"version_hint": "0.5.0"}),
    ],
)
def test_deepcopy_runs_copy_own_weights_and_gc_clean(name: str, plugin: Any, factory: Any, patch_kw: dict[str, Any]):
    torch.manual_seed(3)
    mod = factory()
    wref = weakref.ref(mod)
    cache = TorchWeightSlabCache()
    assert plugin.patch_module(mod, cache=cache, **patch_kw).active, name

    s = torch.randn(1, 4, 64)
    z = torch.randn(1, 4, 4, 128)
    sm = torch.ones(1, 4)
    pm = torch.ones(1, 4, 4)
    orig_s, orig_z = mod(s, z, sm, pm)

    copied = copy.deepcopy(mod)
    with torch.no_grad():
        for p in copied.parameters():
            p.zero_()
    copy_s, copy_z = copied(s, z, sm, pm)
    # Zeroed copy weights MUST yield exact residual identity (s, z), NOT original's weights!
    assert torch.allclose(copy_s, s, atol=1e-6, rtol=0.0), f"{name} deepcopy executed original weights on s!"
    assert torch.allclose(copy_z, z, atol=1e-6, rtol=0.0), f"{name} deepcopy executed original weights on z!"
    assert not torch.allclose(orig_s, s, atol=1e-4)

    del mod, copied
    gc.collect()
    assert wref() is None, f"{name} leaked patched module!"


# ---------------------------------------------------------------------------
# 3. Non-binary mask (0.75) & in-place mutated _afm_mask_kind="all_valid"
# ---------------------------------------------------------------------------


def test_non_binary_and_mutated_all_valid_mask_integrity():
    torch.manual_seed(5)
    mod = _freeze_mod(_B2Pairformer(1, 128, 64))
    s = torch.randn(1, 4, 64)
    z = torch.randn(1, 4, 4, 128)
    sm_soft = torch.tensor([[1.0, 0.75, 1.0, 0.0]])
    pm_soft = sm_soft.unsqueeze(-1) * sm_soft.unsqueeze(-2)
    ref_soft_s, ref_soft_z = mod(s, z, sm_soft, pm_soft)

    sm_mut = torch.ones(1, 4)
    pm_mut = torch.ones(1, 4, 4)
    sm_mut._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
    pm_mut._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
    # Mutate in place AFTER tagging!
    sm_mut[0, 2] = 0.0
    pm_mut[0, 2, :] = 0.0
    pm_mut[0, :, 2] = 0.0
    ref_mut_s, ref_mut_z = mod(s, z, sm_mut, pm_mut)

    # Also test tag created via _tag_all_valid_mask at version > 0 then mutated in place.
    pm_tagged = torch.zeros(1, 4, 4)
    pm_tagged.fill_(1.0)
    boltz2_plugin._tag_all_valid_mask(pm_tagged)
    assert boltz2_plugin._get_bound_mask_tag(pm_tagged) == "all_valid"
    pm_tagged[0, 1, 2] = 0.0
    assert boltz2_plugin._get_bound_mask_tag(pm_tagged) is None
    ref_hole_s, ref_hole_z = mod(s, z, torch.ones(1, 4), pm_tagged)

    assert boltz2_plugin.patch_module(mod, cache=TorchWeightSlabCache()).active
    try:
        got_soft_s, got_soft_z = mod(s, z, sm_soft, pm_soft)
        assert torch.equal(got_soft_s, ref_soft_s)
        assert torch.equal(got_soft_z, ref_soft_z)

        got_mut_s, got_mut_z = mod(s, z, sm_mut, pm_mut)
        assert torch.allclose(got_mut_s, ref_mut_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_mut_z, ref_mut_z, atol=1e-4, rtol=1e-4)

        got_hole_s, got_hole_z = mod(s, z, torch.ones(1, 4), pm_tagged)
        assert torch.equal(got_hole_s, ref_hole_s)
        assert torch.equal(got_hole_z, ref_hole_z)
    finally:
        boltz2_plugin.unpatch_module(mod)


# ---------------------------------------------------------------------------
# 4. Boltz-1 & BoltzGen trunk.MSAModule MSA_OPM_AFTER_PWA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mod_path",
    [
        "boltz.model.modules.trunk",
        "boltz.model.modules.trunkv2",
        "boltzgen.model.modules.trunk",
    ],
)
def test_boltz_and_boltzgen_trunk_msa_sets_opm_after_pwa(mod_path: str):
    class _TrunkMSABase(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_MSABlock(c_m=16, c_z=16, opm_first=False, bias_after=True)])

    TrunkMSA = type("MSAModule", (_TrunkMSABase,), {"__module__": mod_path})
    m = _freeze_mod(TrunkMSA())
    sp = boltz2_plugin.detect_boltz2_module(m)
    assert sp is not None and sp.kind == "msa"
    assert bool(sp.op_flags & int(OpFlag.MSA_OPM_AFTER_PWA)), f"Missing MSA_OPM_AFTER_PWA for {mod_path}"


# ---------------------------------------------------------------------------
# 5. DiffusionTransformer strict contracts & multi-sample heterogeneous seq_mask
# ---------------------------------------------------------------------------


def test_diffusion_transformer_strict_contracts_and_multisample_mask(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(9)
    dt = _freeze_mod(_MockDT(c_s=16, c_z=16, h_s=2, d_s=8))
    a = torch.randn(3, 4, 16)
    sc = torch.randn(3, 4, 16)
    z = torch.randn(1, 4, 4, 16).expand(3, 4, 4, 16)

    class _PXDT(_MockDT):
        def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor, n_queries: int | None = None, n_keys: int | None = None):
            if n_queries is not None or n_keys is not None:
                return a + 9.0
            return super().forward(a, s, z)

    pxdt = _freeze_mod(_PXDT(c_s=16, c_z=16, h_s=2, d_s=8))
    orig_op = torch.ops.ariax_formers.diff_transformer_fwd
    op_hits = {"n": 0}
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "diff_transformer_fwd",
        lambda *args: (op_hits.__setitem__("n", op_hits["n"] + 1), orig_op(*args))[1],
    )

    assert boltz2_plugin.patch_diffusion_transformer_module(
        dt, plugin_name="boltz2", orig_registry=boltz2_plugin._ORIGINAL_INST_FORWARDS, cache=TorchWeightSlabCache()
    ).active
    assert boltz2_plugin.patch_diffusion_transformer_module(
        pxdt, plugin_name="protenix", orig_registry=protenix_plugin._ORIGINAL_INST_FORWARDS, cache=TorchWeightSlabCache()
    ).active
    try:
        # Boltz-1 to_keys / multiplicity=2 / model_cache={} all fail open!
        assert torch.equal(dt(a, sc, z, to_keys=torch.zeros(1)), a + 7.0)
        assert torch.equal(dt(a, sc, z, multiplicity=2), a + 7.0)
        assert torch.equal(dt(a, sc, z, model_cache={}), a + 7.0)
        assert op_hits["n"] == 0

        # Protenix positional n_queries=32 (arg 3!) and kwarg n_keys=16 fail open!
        assert torch.equal(pxdt(a, sc, z, 32), a + 9.0)
        assert torch.equal(pxdt(a, sc, z, n_keys=16), a + 9.0)
        assert op_hits["n"] == 0

        # Multi-sample heterogeneous seq_mask fails open cleanly without C++ crash!
        sm_het = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        ref_het = dt.__class__.forward(dt, a, sc, z, sm_het)
        got_het = dt(a, sc, z, sm_het)
        assert torch.equal(got_het, ref_het)
        assert op_hits["n"] == 0

        # Multi-sample homogeneous seq_mask dispatches cleanly (slicing seq_mask[:1])!
        sm_hom = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0]])
        _ = dt(a, sc, z, sm_hom)
        assert op_hits["n"] == 1
    finally:
        boltz2_plugin.unpatch_module(dt)
        protenix_plugin.unpatch_module(pxdt)

    # OpenFold3 use_cross_attention=True and apb.n_query=32 rejected during detection!
    dt_xa = _freeze_mod(_MockDT())
    dt_xa.layers[0].use_cross_attention = True
    assert boltz2_plugin.detect_diffusion_transformer_module(dt_xa) is None
    dt_nq = _freeze_mod(_MockDT())
    dt_nq.layers[0].attention.n_query = 32
    assert boltz2_plugin.detect_diffusion_transformer_module(dt_nq) is None


# ---------------------------------------------------------------------------
# 6. BoltzGen PairformerModule mixed FP32 s + BF16 z cast-and-restore
# ---------------------------------------------------------------------------


def test_boltzgen_pairformer_mixed_fp32_s_bf16_z_preserves_dtypes():
    torch.manual_seed(11)
    # Verify shared helper directly for CUDA regime (without needing physical GPU).
    s_f32 = torch.randn(1, 4, 64, dtype=torch.float32)
    z_bf16 = torch.randn(1, 4, 4, 128, dtype=torch.bfloat16)

    class _FakeCudaTensor:
        def __init__(self, dtype: Any) -> None:
            self.dtype = dtype
            self.is_cuda = True

        def to(self, *, dtype: Any) -> Any:
            return _FakeCudaTensor(dtype)

    ok_bg, (cs, cz), (os_dt, oz_dt), reason_bg = boltz2_plugin._prepare_cuda_bf16_inputs(
        (_FakeCudaTensor(torch.float32), _FakeCudaTensor(torch.bfloat16)),
        allow_mixed_s_fp32_z_bf16=True,
    )
    assert ok_bg and reason_bg == "ok"
    assert cs.dtype == torch.bfloat16 and cz.dtype == torch.bfloat16
    assert os_dt == torch.float32 and oz_dt == torch.bfloat16

    # Pure FP32 and FP16 on CUDA MUST be rejected cleanly by default.
    ok_f32, _, _, r_f32 = boltz2_plugin._prepare_cuda_bf16_inputs(
        (_FakeCudaTensor(torch.float32), _FakeCudaTensor(torch.float32)),
        allow_mixed_s_fp32_z_bf16=True,
    )
    assert not ok_f32 and r_f32 == "cuda_dtype_not_bf16"
    ok_f16, _, _, r_f16 = boltz2_plugin._prepare_cuda_bf16_inputs(
        (_FakeCudaTensor(torch.float16), _FakeCudaTensor(torch.bfloat16)),
        allow_mixed_s_fp32_z_bf16=True,
    )
    assert not ok_f16 and r_f16 == "cuda_fp16_unsupported"

    # End-to-end BoltzGen PairformerModule with FP32 s and BF16 z preserves output dtypes!
    bg = _freeze_mod(_BGPairformer(1, 128, 64))
    sm = torch.ones(1, 4, dtype=torch.float32)
    pm = torch.ones(1, 4, 4, dtype=torch.bfloat16)
    assert boltzgen_plugin.patch_module(bg, cache=TorchWeightSlabCache()).active
    try:
        out_s, out_z = bg(s_f32, z_bf16, sm, pm)
        assert out_s.dtype == torch.float32
        assert out_z.dtype == torch.bfloat16
    finally:
        boltzgen_plugin.unpatch_module(bg)


# ---------------------------------------------------------------------------
# 7. Unsupported CUDA SM, injected slab RuntimeError, invalid AFM_PRECISION
# ---------------------------------------------------------------------------


def test_unsupported_cuda_arch_slab_error_and_invalid_afm_precision(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(13)
    reset_dispatch_stats()

    # Unsupported CUDA SM (detect_cuda_arch_id -> None) MUST return None (never 90!).
    monkeypatch.setattr(torch_build, "detect_cuda_arch_id", lambda _dev=None: None)
    assert boltz2_plugin._resolve_cuda_arch_for_device(torch.device("cuda", 0)) is None

    # Invalid AFM_PRECISION warns and falls back to "exact" (unless strict=True).
    monkeypatch.setenv("AFM_PRECISION", "turbo_bogus")
    with pytest.warns(UserWarning, match="AFM_PRECISION"):
        assert boltz2_plugin._resolve_torch_plugin_precision_mode(None) == "exact"
    with pytest.raises(ValueError, match="AFM_PRECISION"):
        boltz2_plugin._resolve_torch_plugin_precision_mode(None, strict=True)
    monkeypatch.delenv("AFM_PRECISION", raising=False)

    # Injected slab-pack RuntimeError fails open cleanly to orig_forward!
    mod = _freeze_mod(_B2Pairformer(1, 128, 64))
    s = torch.randn(1, 4, 64)
    z = torch.randn(1, 4, 4, 128)
    sm = torch.ones(1, 4)
    pm = torch.ones(1, 4, 4)
    ref_s, ref_z = mod(s, z, sm, pm)

    class _ExplodingCache(TorchWeightSlabCache):
        def get_or_build(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("injected slab pack boom")

    assert boltz2_plugin.patch_module(mod, cache=_ExplodingCache()).active
    try:
        got_s, got_z = mod(s, z, sm, pm)
        assert torch.equal(got_s, ref_s)
        assert torch.equal(got_z, ref_z)
        stats = get_dispatch_stats()
        assert stats["declines"].get("boltz2:pairformer_fwd:dispatch_error:RuntimeError", 0) >= 1
    finally:
        boltz2_plugin.unpatch_module(mod)


# ---------------------------------------------------------------------------
# 8. All-blocks verification, refuse downgrade, SwiGLU swap, MSA sampling
# ---------------------------------------------------------------------------


def test_all_blocks_post_norm_refuse_downgrade_swiglu_and_msa_sampling(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(19)

    # Block 3 (index 2) having post_layer_norm=True MUST be rejected across ALL 4 plugins!
    for name, det_fn, factory, extra in (
        ("boltz2", boltz2_plugin.detect_boltz2_module, lambda: _B2Pairformer(3, 128, 64), {}),
        ("boltzgen", boltzgen_plugin.detect_boltzgen_module, lambda: _BGPairformer(3, 128, 64), {}),
        ("protenix", protenix_plugin.detect_protenix_module, lambda: _PXPairformer(3, 128, 64), {}),
        ("openfold3", of3_plugin.detect_openfold3_module, lambda: _OF3PairFormerStack(3, 128, 64), {"version_hint": "0.5.0"}),
    ):
        m = _freeze_mod(factory())
        assert det_fn(m, **extra) is not None, f"{name} baseline should detect"
        m.layers[2].post_layer_norm = True
        assert det_fn(m, **extra) is None, f"{name} failed to reject post_layer_norm on block 3"

    # Unrecognized single_transition (ReLU) MUST NOT downgrade single+pair stack to pair_only!
    bad_b2 = _freeze_mod(_B2Pairformer(1, 128, 64))
    bad_b2.layers[0].transition_s = _ReLU2(64, 2)
    assert boltz2_plugin.detect_boltz2_module(bad_b2) is None

    bad_bg = _freeze_mod(_BGPairformer(1, 128, 64))
    bad_bg.layers[0].transition_s = _ReLU2(64, 2)
    assert boltzgen_plugin.detect_boltzgen_module(bad_bg) is None

    bad_px = _freeze_mod(_PXPairformer(1, 128, 64))
    bad_px.layers[0].transition_s = _ReLU2(64, 2)
    assert protenix_plugin.detect_protenix_module(bad_px) is None

    # Lucidrains SwiGLU chunk order (x, gates = chunk(2); silu(gates) * x) swaps halves!
    class _LucidSwiGLUTrans(nn.Module):
        def __init__(self, c: int = 8) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(c)
            self.fc1 = nn.Linear(c, c * 4, bias=False)
            self.fc2 = nn.Linear(c * 2, c, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc1(self.norm(x))
            val, gates = h.chunk(2, dim=-1)
            return self.fc2(F.silu(gates) * val)

    lt = _LucidSwiGLUTrans(8)
    assert boltz2_plugin._detect_swiglu_fused_order(lt) == "value_first"
    dst: dict[str, torch.Tensor] = {}
    assert boltz2_plugin._extract_transition(dst, "t", lt) is True
    w_first, w_second = lt.fc1.weight.chunk(2, dim=0)
    assert torch.equal(dst["t.a.w"], w_second)
    assert torch.equal(dst["t.b.w"], w_first)

    # Boltz-2 subsample_msa=True declines cleanly even when n_msa <= num_subsampled_msa!
    class _B2MSA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.subsample_msa = True
            self.num_subsampled_msa = 100
            self.msa_proj = nn.Linear(7, 16, bias=False)
            self.s_proj = nn.Linear(12, 16, bias=False)
            self.layers = nn.ModuleList([_MSABlock(c_m=16, c_z=16, opm_first=False, bias_after=True)])

    b2m = _freeze_mod(_B2MSA())
    assert (
        boltz2_plugin._prepare_dict_msa_inputs(
            b2m,
            {
                "msa": torch.randint(0, 5, (1, 3, 4)),
                "has_deletion": torch.zeros(1, 3, 4),
                "deletion_value": torch.zeros(1, 3, 4),
            },
            torch.randn(1, 4, 4, 16),
            torch.randn(1, 4, 12),
            msa_proj_names=("msa_proj",),
            s_proj_names=("s_proj",),
        )
        is None
    )

    # Protenix msa_configs: unsupported strategy declines; valid topk delegates to upstream sampler!
    px_msa_mod = nn.Module()
    px_msa_mod.msa_configs = {"strategy": "mystery_algo", "train_cutoff": 8, "test_cutoff": 8, "train_lowerb": 1, "test_lowerb": 1}
    px_msa_mod.eval()
    feats = {
        "msa": torch.randint(0, 5, (1, 4, 4)),
        "has_deletion": torch.zeros(1, 4, 4),
        "deletion_value": torch.zeros(1, 4, 4),
    }
    res_bad, reason_bad = protenix_plugin._apply_or_decline_protenix_msa_configs(px_msa_mod, feats, 4)
    assert res_bad is None and reason_bad == "unsupported_msa_strategy"

    fake_utils = types.ModuleType("protenix.model.utils")
    sampler_calls = {"n": 0}

    def _fake_sampler(feat_dict: dict[str, Any], dim_dict: dict[str, int], cutoff: int, lower_bound: int, strategy: str):
        sampler_calls["n"] += 1
        assert cutoff == 2 and lower_bound == 2 and strategy == "topk"
        return {k: v.index_select(dim, torch.arange(2)) for k, dim in dim_dict.items() for v in (feat_dict[k],)}

    fake_utils.sample_msa_feature_dict_random_without_replacement = _fake_sampler  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "protenix.model.utils", fake_utils)
    px_msa_mod.msa_configs = {"strategy": "topk", "train_cutoff": 2, "test_cutoff": 2, "train_lowerb": 2, "test_lowerb": 2}
    res_ok, reason_ok = protenix_plugin._apply_or_decline_protenix_msa_configs(px_msa_mod, feats, 4)
    assert res_ok is not None and reason_ok == "ok" and sampler_calls["n"] == 1
    assert int(res_ok["msa"].shape[-2]) == 2
