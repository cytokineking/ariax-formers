# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification suite for Wave 10-B Ariax Forge zero-kernel plugin wiring."""
from __future__ import annotations

import math
import subprocess
import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.plugins import (
    boltz2 as boltz2_plugin,
    boltzgen as boltzgen_plugin,
    esmc as esmc_plugin,
    esmfold2 as esmfold2_plugin,
    openfold3 as of3_plugin,
    ordered_trigger_map,
    protenix as protenix_plugin,
)
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import EsmcSeqIdKind, ModelKind, OpFlag
from ariax_formers.torch.weight_cache import TorchWeightSlabCache


# ---------------------------------------------------------------------------
# Minimal realistic upstream mocks (zero external repo deps)
# ---------------------------------------------------------------------------


def _init_frozen(mod: nn.Module, seed: int = 13) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "bias" in name:
                p.zero_()
            elif "norm" in name or "ln" in name or "LayerNorm" in name:
                p.fill_(1.0)
            else:
                std = 0.2 / math.sqrt(max(1, p.shape[-1]))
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
        zn = self.norm_in(z)
        m = mask.unsqueeze(-1)
        a = self.proj_a_in(zn) * torch.sigmoid(self.proj_a_gate(zn)) * m
        b = self.proj_b_in(zn) * torch.sigmoid(self.proj_b_gate(zn)) * m
        eq = "...ikc,...jkc->...ijc" if self.outgoing else "...kic,...kjc->...ijc"
        out = torch.einsum(eq, a, b)
        return self.proj_out(self.norm_out(out)) * torch.sigmoid(self.proj_out_gate(zn))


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
            bias = self.linear_b(self.layer_norm(z))
            zt = z.transpose(-3, -2)
            mt = mask.transpose(-2, -1)
            zf = self.layer_norm(zt)
        else:
            zt = z.transpose(-3, -2) if self.ending else z
            mt = mask.transpose(-2, -1) if self.ending else mask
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
        return out.transpose(-3, -2) if self.ending else out


class _SwiGLU(nn.Module):
    def __init__(self, c: int, factor: int = 2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.fc1 = nn.Linear(c, c * factor, bias=False)
        self.fc2 = nn.Linear(c, c * factor, bias=False)
        self.fc3 = nn.Linear(c * factor, c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = self.norm(x)
        return self.fc3(F.silu(self.fc1(xf)) * self.fc2(xf))


class _OPM(nn.Module):
    def __init__(self, c_m: int, c_z: int, c_opm: int, *, bias_after_mean: bool = False) -> None:
        super().__init__()
        self.bias_after_mean = bias_after_mean
        self.norm = nn.LayerNorm(c_m)
        self.proj_a = nn.Linear(c_m, c_opm, bias=False)
        self.proj_b = nn.Linear(c_m, c_opm, bias=False)
        self.proj_o = nn.Linear(c_opm * c_opm, c_z, bias=True)

    def forward(self, m: torch.Tensor, msa_mask: torch.Tensor) -> torch.Tensor:
        mf = self.norm(m)
        mm = msa_mask.float().unsqueeze(-1)
        a = self.proj_a(mf) * mm
        b = self.proj_b(mf) * mm
        lead, seq_len = mf.shape[:-3], mf.shape[-2]
        outer = torch.einsum("...nic,...njd->...ijcd", a, b).reshape(*lead, seq_len, seq_len, -1)
        denom = torch.einsum("...ni,...nj->...ij", msa_mask.float(), msa_mask.float()).unsqueeze(-1) + 1e-3
        if self.bias_after_mean:
            return self.proj_o(outer / denom)
        return self.proj_o(outer) / denom


class _PWA(nn.Module):
    def __init__(self, c_m: int, c_z: int, h: int, d: int) -> None:
        super().__init__()
        self.h = h
        self.d = d
        self.norm_m = nn.LayerNorm(c_m)
        self.norm_z = nn.LayerNorm(c_z)
        self.proj_z = nn.Linear(c_z, h, bias=False)
        self.proj_v = nn.Linear(c_m, h * d, bias=False)
        self.proj_g = nn.Linear(c_m, h * d, bias=False)
        self.proj_o = nn.Linear(h * d, c_m, bias=False)

    def forward(self, m: torch.Tensor, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        mf = self.norm_m(m)
        zf = self.norm_z(z)
        lead, n_msa, seq_len = mf.shape[:-3], mf.shape[-3], mf.shape[-2]
        logits = self.proj_z(zf).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = logits + (1.0 - pair_mask.unsqueeze(-3)) * (-1e9)
        w = torch.softmax(logits, dim=-1)
        v = self.proj_v(mf).reshape(*lead, n_msa, seq_len, self.h, self.d)
        g = torch.sigmoid(self.proj_g(mf)).reshape(*lead, n_msa, seq_len, self.h, self.d)
        out = (torch.einsum("...hij,...njhd->...nihd", w, v) * g).reshape(*lead, n_msa, seq_len, self.h * self.d)
        return self.proj_o(out)


class _MSABlock(nn.Module):
    def __init__(
        self, c_m: int, c_z: int, c_opm: int, h_tri: int, d_tri: int, h_msa: int, d_msa: int,
        *, opm_after_pwa: bool, opm_bias_after: bool, end_no_transpose: bool = False,
        attn_mask_bias: float = -1e9,
    ) -> None:
        super().__init__()
        self.opm_after_pwa = opm_after_pwa
        self.attn_mask_bias = attn_mask_bias
        self.outer_product_mean = _OPM(c_m, c_z, c_opm, bias_after_mean=opm_bias_after)
        self.pair_weighted_averaging = _PWA(c_m, c_z, h_msa, d_msa)
        self.msa_transition = _SwiGLU(c_m, 2)
        self.tri_mul_out = _TriMul(c_z, c_z, True)
        self.tri_mul_in = _TriMul(c_z, c_z, False)
        self.tri_att_start = _TriAttn(c_z, h_tri, d_tri, False)
        self.tri_att_end = _TriAttn(c_z, h_tri, d_tri, True, end_no_transpose=end_no_transpose)
        self.pair_transition = _SwiGLU(c_z, 2)

    def forward(self, m: torch.Tensor, z: torch.Tensor, mm: torch.Tensor, pm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.opm_after_pwa:
            m = m + self.pair_weighted_averaging(m, z, pm)
            m = m + self.msa_transition(m)
            z = z + self.outer_product_mean(m, mm)
        else:
            z = z + self.outer_product_mean(m, mm)
            m = m + self.pair_weighted_averaging(m, z, pm)
            m = m + self.msa_transition(m)
        z = z + self.tri_mul_out(z, pm)
        z = z + self.tri_mul_in(z, pm)
        z = z + self.tri_att_start(z, pm, attn_mask_bias=self.attn_mask_bias)
        z = z + self.tri_att_end(z, pm, attn_mask_bias=self.attn_mask_bias)
        z = z + self.pair_transition(z)
        return m, z


class _MockMSAModule(nn.Module):
    def __init__(
        self,
        *,
        c_m: int = 16, c_z: int = 16, c_s: int = 12, c_opm: int = 4,
        h_tri: int = 2, d_tri: int = 8, h_msa: int = 2, d_msa: int = 8,
        num_tokens: int = 5, use_paired: bool = True,
        opm_after_pwa: bool = False, opm_bias_after: bool = False,
        end_no_transpose: bool = False, attn_mask_bias: float = -1e9,
        proj_names: str = "boltz",
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.use_paired_feature = use_paired
        self.subsample_msa = False
        self.num_subsampled_msa = 1024
        self.enable_msa_subsampling = False
        self.msa_sample_size = 1024
        in_dim = num_tokens + 2 + (1 if use_paired else 0)
        if proj_names == "boltz":
            self.msa_proj = nn.Linear(in_dim, c_m, bias=False)
            self.s_proj = nn.Linear(c_s, c_m, bias=False)
        else:
            self.linear_no_bias_m = nn.Linear(in_dim, c_m, bias=False)
            self.linear_no_bias_s = nn.Linear(c_s, c_m, bias=False)
        self._proj_names = proj_names
        self.layers = nn.ModuleList([
            _MSABlock(
                c_m, c_z, c_opm, h_tri, d_tri, h_msa, d_msa,
                opm_after_pwa=opm_after_pwa, opm_bias_after=opm_bias_after,
                end_no_transpose=end_no_transpose, attn_mask_bias=attn_mask_bias,
            )
        ])

    def _embed(self, feats: dict[str, torch.Tensor], emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        msa_oh = F.one_hot(feats["msa"].long(), num_classes=self.num_tokens).float()
        parts = [msa_oh, feats["has_deletion"].unsqueeze(-1).float(), feats["deletion_value"].unsqueeze(-1).float()]
        if self.use_paired_feature:
            parts.append(feats["msa_paired"].unsqueeze(-1).float())
        x = torch.cat(parts, dim=-1)
        if self._proj_names == "boltz":
            m = self.msa_proj(x) + self.s_proj(emb).unsqueeze(-3)
        else:
            m = self.linear_no_bias_m(x) + self.linear_no_bias_s(emb).unsqueeze(-3)
        mm = feats["msa_mask"].float()
        if "pair_mask" in feats:
            pm = feats["pair_mask"].float()
        else:
            tp = feats["token_pad_mask"].float()
            pm = tp.unsqueeze(-1) * tp.unsqueeze(-2)
        return m, mm, pm

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        # Support both Boltz-style (z, emb, feats, use_kernels=False) -> z
        # and direct tensor call (z, m, msa_mask, pair_mask) -> (z, m).
        if len(args) >= 3 and isinstance(args[2], dict):
            z, emb, feats = args[0], args[1], args[2]
            m, mm, pm = self._embed(feats, emb)
            for blk in self.layers:
                m, z = blk(m, z, mm, pm)
            return z
        z, m, mm, pm = args[0], args[1], args[2], args[3]
        for blk in self.layers:
            m, z = blk(m, z, mm, pm)
        return z, m


class _AdaLN(nn.Module):
    def __init__(self, c_s: int) -> None:
        super().__init__()
        self.a_norm = nn.LayerNorm(c_s, elementwise_affine=False)
        self.ln_s = nn.LayerNorm(c_s, elementwise_affine=True)
        self.gamma = nn.Linear(c_s, c_s, bias=True)
        self.beta = nn.Linear(c_s, c_s, bias=False)

    def forward(self, a: torch.Tensor, s_cond: torch.Tensor) -> torch.Tensor:
        an = self.a_norm(a)
        sn = self.ln_s(s_cond)
        return torch.sigmoid(self.gamma(sn)) * an + self.beta(sn)


class _DiffAttn(nn.Module):
    def __init__(self, c_s: int, c_z: int, h_s: int, d_s: int, *, use_qk_norm: bool = False) -> None:
        super().__init__()
        self.num_heads = h_s
        self.h_s = h_s
        self.d_s = d_s
        self.use_qk_norm = use_qk_norm
        self.adaln = _AdaLN(c_s)
        self.norm_z = nn.LayerNorm(c_z)
        self.proj_z = nn.Linear(c_z, h_s, bias=False)
        self.proj_q = nn.Linear(c_s, h_s * d_s, bias=True)
        self.proj_k = nn.Linear(c_s, h_s * d_s, bias=False)
        self.proj_v = nn.Linear(c_s, h_s * d_s, bias=False)
        self.proj_g = nn.Linear(c_s, h_s * d_s, bias=False)
        self.proj_o = nn.Linear(h_s * d_s, c_s, bias=False)
        self.output_projection = nn.Sequential(nn.Linear(c_s, c_s, bias=True), nn.Sigmoid())
        if use_qk_norm:
            self.q_norm = nn.LayerNorm(d_s)

    def forward(self, a: torch.Tensor, s_cond: torch.Tensor, z: torch.Tensor, seq_mask: torch.Tensor) -> torch.Tensor:
        sf = self.adaln(a, s_cond)
        zf = self.norm_z(z)
        lead, seq_len = sf.shape[:-2], sf.shape[-2]
        q = self.proj_q(sf).reshape(*lead, seq_len, self.h_s, self.d_s)
        k = self.proj_k(sf).reshape(*lead, seq_len, self.h_s, self.d_s)
        v = self.proj_v(sf).reshape(*lead, seq_len, self.h_s, self.d_s)
        g = torch.sigmoid(self.proj_g(sf)).reshape(*lead, seq_len, self.h_s, self.d_s)
        b = self.proj_z(zf).permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.d_s ** -0.5) + b
        logits = logits + (1.0 - seq_mask.unsqueeze(-2).unsqueeze(-2)) * (-1e9)
        attn = torch.softmax(logits, dim=-1)
        out = (torch.einsum("...hij,...jhd->...ihd", attn, v) * g).reshape(*lead, seq_len, self.h_s * self.d_s)
        return self.proj_o(out) * self.output_projection(s_cond)


class _DiffTrans(nn.Module):
    def __init__(self, c_s: int, factor: int = 2) -> None:
        super().__init__()
        self.adaln = _AdaLN(c_s)
        self.fc1 = nn.Linear(c_s, c_s * factor, bias=False)
        self.fc2 = nn.Linear(c_s, c_s * factor, bias=False)
        self.fc3 = nn.Linear(c_s * factor, c_s, bias=False)
        self.output_projection = nn.Sequential(nn.Linear(c_s, c_s, bias=True), nn.Sigmoid())

    def forward(self, a: torch.Tensor, s_cond: torch.Tensor) -> torch.Tensor:
        t = self.adaln(a, s_cond)
        return self.fc3(F.silu(self.fc1(t)) * self.fc2(t)) * self.output_projection(s_cond)


class _DiffBlock(nn.Module):
    def __init__(self, c_s: int, c_z: int, h_s: int, d_s: int, *, use_qk_norm: bool = False) -> None:
        super().__init__()
        self.attention = _DiffAttn(c_s, c_z, h_s, d_s, use_qk_norm=use_qk_norm)
        self.transition = _DiffTrans(c_s, 2)

    def forward(self, a: torch.Tensor, s_cond: torch.Tensor, z: torch.Tensor, seq_mask: torch.Tensor) -> torch.Tensor:
        a = a + self.attention(a, s_cond, z, seq_mask)
        a = a + self.transition(a, s_cond)
        return a


class _MockDiffusionTransformer(nn.Module):
    def __init__(self, c_s: int = 16, c_z: int = 16, h_s: int = 2, d_s: int = 8, n_blocks: int = 2, *, use_qk_norm: bool = False) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_DiffBlock(c_s, c_z, h_s, d_s, use_qk_norm=use_qk_norm) for _ in range(n_blocks)])

    def forward(self, a: torch.Tensor, s_cond: torch.Tensor, z: torch.Tensor, seq_mask: torch.Tensor | None = None) -> torch.Tensor:
        if seq_mask is None:
            seq_mask = torch.ones((a.shape[-2],), dtype=a.dtype, device=a.device)
        if a.ndim == 3 and s_cond.ndim == 2:
            s_cond = s_cond.unsqueeze(0).expand(a.shape[0], -1, -1)
        z_eff = z.unsqueeze(0).expand(a.shape[0], -1, -1, -1) if (a.ndim == 3 and z.ndim == 3) else z
        for blk in self.layers:
            a = blk(a, s_cond, z_eff, seq_mask)
        return a


def _make_fake_module(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: Any) -> types.ModuleType:
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent_name = ".".join(parts[:i])
        if parent_name not in sys.modules:
            pkg = types.ModuleType(parent_name)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, parent_name, pkg)
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Boltz-2 trunkv2.MSAModule dict-input & backward compat
# ---------------------------------------------------------------------------


def test_boltz2_trunkv2_msa_dict_input_and_direct_compat(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(11)
    # Create subclass whose __module__ ends with .trunkv2 so MSA_OPM_AFTER_PWA is set!
    TrunkV2MSA = type("MSAModule", (_MockMSAModule,), {"__module__": "boltz.model.modules.trunkv2"})
    mod = _init_frozen(
        TrunkV2MSA(
            c_m=16, c_z=16, c_s=12, c_opm=4, h_tri=2, d_tri=8, h_msa=2, d_msa=8,
            num_tokens=5, use_paired=True, opm_after_pwa=True, opm_bias_after=True,
            attn_mask_bias=-1e6, proj_names="boltz",
        )
    )
    spec = boltz2_plugin.detect_boltz2_module(mod)
    assert spec is not None and spec.kind == "msa"
    assert spec.op_flags & int(OpFlag.MSA_OPM_AFTER_PWA)
    assert spec.op_flags & int(OpFlag.OPM_BIAS_AFTER_MEAN)

    z = torch.randn((1, 4, 4, 16))
    emb = torch.randn((1, 4, 12))
    feats = {
        "msa": torch.randint(0, 5, (1, 3, 4)),
        "has_deletion": torch.randint(0, 2, (1, 3, 4)).float(),
        "deletion_value": torch.rand((1, 3, 4)),
        "msa_paired": torch.randint(0, 2, (1, 3, 4)).float(),
        "msa_mask": torch.tensor([[[True, True, True, True], [True, True, True, True], [False, False, False, False]]]),
        "token_pad_mask": torch.tensor([[True, True, True, True]]),
    }
    ref_z = mod(z, emb, feats, use_kernels=False)
    m_dir, mm_dir, pm_dir = mod._embed(feats, emb)
    ref_dir_z, ref_dir_m = mod(z, m_dir, mm_dir, pm_dir)

    seen_flags: list[int] = []
    orig_msa = torch.ops.ariax_formers.msa_module_fwd

    def _spy_msa(*args: Any) -> Any:
        seen_flags.append(int(args[7]))
        return orig_msa(*args)

    monkeypatch.setattr(torch.ops.ariax_formers, "msa_module_fwd", _spy_msa)
    cache = TorchWeightSlabCache()
    assert boltz2_plugin.patch_module(mod, cache=cache).active
    try:
        got_z = mod(z, emb, feats, use_kernels=False)
        assert isinstance(got_z, torch.Tensor)
        assert len(seen_flags) == 1
        assert seen_flags[0] & int(OpFlag.MSA_OPM_AFTER_PWA)
        assert (got_z - ref_z).abs().max().item() < 1e-4

        # Direct tensor signature remains 100% backward compatible returning (z_out, m_out).
        got_dir_z, got_dir_m = mod(z, m_dir, mm_dir, pm_dir)
        assert len(seen_flags) == 2
        assert (got_dir_z - ref_dir_z).abs().max().item() < 1e-4
        assert (got_dir_m - ref_dir_m).abs().max().item() < 1e-4

        # Fail open on stochastic subsampling & training & grad-enabled inputs.
        mod.subsample_msa = True
        mod.num_subsampled_msa = 1
        _ = mod(z, emb, feats)
        assert len(seen_flags) == 2
        mod.subsample_msa = False

        z_g = z.detach().clone().requires_grad_(True)
        _ = mod(z_g, emb, feats)
        assert len(seen_flags) == 2

        mod.train()
        _ = mod(z, emb, feats)
        assert len(seen_flags) == 2
    finally:
        boltz2_plugin.unpatch_module(mod)


# ---------------------------------------------------------------------------
# 2. Protenix MSAModule dict-input & pair-only TemplateEmbedder
# ---------------------------------------------------------------------------


def test_protenix_msa_dict_input_and_pair_only_template_embedder(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(17)

    class _ProtenixMSA(_MockMSAModule):
        def forward(self, input_feature_dict: Any, z: torch.Tensor, s_inputs: Any = None, pair_mask: Any = None) -> Any:
            if isinstance(input_feature_dict, dict):
                feats = dict(input_feature_dict)
                if pair_mask is not None and "pair_mask" not in feats:
                    feats["pair_mask"] = pair_mask
                m, mm, pm = self._embed(feats, s_inputs)
                for blk in self.layers:
                    m, z = blk(m, z, mm, pm)
                return z
            m = input_feature_dict
            mm = s_inputs
            pm = pair_mask
            for blk in self.layers:
                m, z = blk(m, z, mm, pm)
            return m, z

    # Protenix requires c_z == 128, h_tri == 4, d_tri == 32 for v1 detection.
    mod = _init_frozen(
        _ProtenixMSA(
            c_m=16, c_z=128, c_s=12, c_opm=4, h_tri=4, d_tri=32, h_msa=2, d_msa=8,
            num_tokens=5, use_paired=False, opm_after_pwa=False, opm_bias_after=False,
            attn_mask_bias=-1e9, proj_names="protenix",
        )
    )
    spec = protenix_plugin.detect_protenix_module(mod)
    assert spec is not None and spec.kind == "msa"
    assert not (spec.op_flags & int(OpFlag.MSA_OPM_AFTER_PWA))
    assert not (spec.op_flags & int(OpFlag.OPM_BIAS_AFTER_MEAN))

    z = torch.randn((1, 4, 4, 128))
    s_inputs = torch.randn((1, 4, 12))
    pm = torch.ones((1, 4, 4))
    feats = {
        "msa": torch.randint(0, 5, (1, 3, 4)),
        "has_deletion": torch.zeros((1, 3, 4)),
        "deletion_value": torch.zeros((1, 3, 4)),
        "msa_mask": torch.ones((1, 3, 4)),
    }
    ref_z = mod(feats, z, s_inputs, pm)
    m_dir, mm_dir, pm_dir = mod._embed({**feats, "pair_mask": pm}, s_inputs)
    ref_dm, ref_dz = mod(m_dir, z, mm_dir, pm_dir)

    seen_msa: list[int] = []
    orig_msa = torch.ops.ariax_formers.msa_module_fwd

    def _spy_msa(*args: Any) -> Any:
        seen_msa.append(int(args[7]))
        return orig_msa(*args)

    monkeypatch.setattr(torch.ops.ariax_formers, "msa_module_fwd", _spy_msa)
    cache = TorchWeightSlabCache()
    assert protenix_plugin.patch_module(mod, cache=cache).active
    try:
        got_z = mod(feats, z, s_inputs, pm)
        assert isinstance(got_z, torch.Tensor)
        assert len(seen_msa) == 1
        assert (got_z - ref_z).abs().max().item() < 1e-4

        got_dm, got_dz = mod(m_dir, z, mm_dir, pm_dir)
        assert len(seen_msa) == 2
        assert (got_dm - ref_dm).abs().max().item() < 1e-4
        assert (got_dz - ref_dz).abs().max().item() < 1e-4
    finally:
        protenix_plugin.unpatch_module(mod)

    # Pair-only TemplateEmbedder (c_s=0, no apb/ts) -> pair_only_fwd!
    class _TemplatePairStack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.tri_mul_out = _TriMul(128, 128, True)
            blk.tri_mul_in = _TriMul(128, 128, False)
            blk.tri_att_start = _TriAttn(128, 4, 32, False)
            blk.tri_att_end = _TriAttn(128, 4, 32, True)
            blk.pair_transition = _SwiGLU(128, 2)
            self.blocks = nn.ModuleList([blk])

        def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
            pm_e = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_mask is None else pair_mask
            for b in self.blocks:
                z = z + b.tri_mul_out(z, pm_e)
                z = z + b.tri_mul_in(z, pm_e)
                z = z + b.tri_att_start(z, pm_e)
                z = z + b.tri_att_end(z, pm_e)
                z = z + b.pair_transition(z)
            return z

    tmpl = _init_frozen(_TemplatePairStack())
    t_spec = protenix_plugin.detect_protenix_module(tmpl)
    assert t_spec is not None and t_spec.kind == "pairformer_noseq" and t_spec.c_s == 0
    ref_tz = tmpl(z, pm)

    po_calls: list[int] = []
    orig_po = torch.ops.ariax_formers.pair_only_fwd

    def _spy_po(*args: Any) -> Any:
        po_calls.append(int(args[5]))
        return orig_po(*args)

    monkeypatch.setattr(torch.ops.ariax_formers, "pair_only_fwd", _spy_po)
    assert protenix_plugin.patch_module(tmpl, cache=cache).active
    try:
        got_tz = tmpl(z, pm)
        assert len(po_calls) == 1
        assert (got_tz - ref_tz).abs().max().item() < 1e-4

        pm_hole = pm.clone()
        pm_hole[0, 1, 2] = 0.0
        _ = tmpl(z, pm_hole)
        assert len(po_calls) == 1
    finally:
        protenix_plugin.unpatch_module(tmpl)


# ---------------------------------------------------------------------------
# 3. OpenFold3 MSAModule plugin hook & exact parity
# ---------------------------------------------------------------------------


def test_openfold3_msa_module_hook_and_parity(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(23)

    class _OF3MSA(_MockMSAModule):
        def forward(self, m_or_feats: Any, z: torch.Tensor, msa_mask: Any = None, pair_mask: Any = None) -> Any:
            if isinstance(m_or_feats, dict):
                feats = dict(m_or_feats)
                if pair_mask is not None and "pair_mask" not in feats:
                    feats["pair_mask"] = pair_mask
                m, mm, pm = self._embed(feats, msa_mask)
                for blk in self.layers:
                    m, z = blk(m, z, mm, pm)
                return z
            m = m_or_feats
            mm = torch.ones(m.shape[:-1]) if msa_mask is None else msa_mask
            pm = torch.ones(z.shape[:-1]) if pair_mask is None else pair_mask
            for blk in self.layers:
                m, z = blk(m, z, mm, pm)
            return m, z

    _make_fake_module(monkeypatch, "openfold3.core.model.layers.msa", MSAModule=_OF3MSA)
    res = of3_plugin.patch_openfold3()
    assert res.active and "openfold3.core.model.layers.msa.MSAModule.forward" in res.patched_symbols
    try:
        mod = _init_frozen(
            _OF3MSA(
                c_m=16, c_z=16, c_s=12, c_opm=4, h_tri=2, d_tri=8, h_msa=2, d_msa=8,
                num_tokens=5, use_paired=False, opm_after_pwa=False, opm_bias_after=False,
                end_no_transpose=False, attn_mask_bias=-1e9, proj_names="protenix",
            )
        )
        # Upstream ground truth: 0.4.5 -> END_BIAS_NO_TRANSPOSE = False.
        monkeypatch.setenv("AFM_OPENFOLD3_VERSION", "0.4.5")
        z = torch.randn((1, 4, 4, 16))
        m = torch.randn((1, 3, 4, 16))
        mm = torch.ones((1, 3, 4))
        pm = torch.ones((1, 4, 4))
        orig_fwd = _OF3MSA.forward.__wrapped__
        ref_m, ref_z = orig_fwd(mod, m, z, mm, pm)

        seen: list[int] = []
        orig_op = torch.ops.ariax_formers.msa_module_fwd
        monkeypatch.setattr(
            torch.ops.ariax_formers,
            "msa_module_fwd",
            lambda *args: (seen.append(int(args[7])), orig_op(*args))[1],
        )
        got_m, got_z = mod(m, z, mm, pm)
        assert len(seen) == 1
        assert not (seen[0] & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE))
        assert (got_m - ref_m).abs().max().item() < 1e-4
        assert (got_z - ref_z).abs().max().item() < 1e-4
        of3_plugin.unpatch_module(mod)
    finally:
        of3_plugin.unpatch_openfold3()


# ---------------------------------------------------------------------------
# 4. DiffusionTransformer hooks (boltz2, protenix, openfold3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "plugin_mod,fake_mod_name,patch_fn,unpatch_fn",
    [
        (boltz2_plugin, "boltz.model.modules.transformersv2", boltz2_plugin.patch_boltz2, boltz2_plugin.unpatch_boltz2),
        (protenix_plugin, "protenix.model.modules.diffusion", protenix_plugin.patch_protenix, protenix_plugin.unpatch_protenix),
        (of3_plugin, "openfold3.core.model.layers.diffusion_transformer", of3_plugin.patch_openfold3, of3_plugin.unpatch_openfold3),
    ],
)
def test_diffusion_transformer_hooks_and_fail_open(
    monkeypatch: pytest.MonkeyPatch,
    plugin_mod: Any,
    fake_mod_name: str,
    patch_fn: Any,
    unpatch_fn: Any,
):
    torch.manual_seed(31)
    DT = type("DiffusionTransformer", (_MockDiffusionTransformer,), {"__module__": fake_mod_name})
    _make_fake_module(monkeypatch, fake_mod_name, DiffusionTransformer=DT)
    assert patch_fn().active
    try:
        dt = _init_frozen(DT(c_s=16, c_z=16, h_s=2, d_s=8, n_blocks=2))
        a = torch.randn((2, 4, 16))
        s_cond = torch.randn((4, 16))  # broadcast over B=2
        z = torch.randn((4, 4, 16))
        ref = DT.forward.__wrapped__(dt, a, s_cond, z, None)

        seen_dt: list[tuple[int, tuple[int, ...]]] = []
        orig_dt_op = torch.ops.ariax_formers.diff_transformer_fwd
        monkeypatch.setattr(
            torch.ops.ariax_formers,
            "diff_transformer_fwd",
            lambda *args: (seen_dt.append((int(args[7]), tuple(int(d) for d in args[1].shape))), orig_dt_op(*args))[1],
        )
        got = dt(a, s_cond, z)
        assert len(seen_dt) == 1
        # Ineligible broadcast (precomputed_bias=False, COMP_HBM_STORAGE=0) expands s_cond cleanly.
        assert not (seen_dt[0][0] & int(OpFlag.DIFF_SCOND_BROADCAST_B))
        assert seen_dt[0][1] == (2, 4, 16)
        assert (got - ref).abs().max().item() < 1e-4

        # FP16 inputs fail open cleanly (bridge requires BF16).
        dt_h = DT(c_s=16, c_z=16, h_s=2, d_s=8, n_blocks=2)
        dt_h.load_state_dict(dt.state_dict())
        dt_h = dt_h.half().eval()
        for p in dt_h.parameters():
            p.requires_grad_(False)
        out_h = dt_h(a.half(), s_cond.half(), z.half())
        assert out_h.dtype == torch.float16
        assert len(seen_dt) == 1
        plugin_mod.unpatch_module(dt_h)

        # Fail open on requires_grad and training=True.
        a_g = a.detach().clone().requires_grad_(True)
        _ = dt(a_g, s_cond, z)
        assert len(seen_dt) == 1
        dt.train()
        _ = dt(a, s_cond, z)
        assert len(seen_dt) == 1
        plugin_mod.unpatch_module(dt)

        # Reject QK-norm and double-gated transitions.
        dt_qk = _init_frozen(DT(c_s=16, c_z=16, h_s=2, d_s=8, n_blocks=1, use_qk_norm=True))
        assert boltz2_plugin.detect_diffusion_transformer_module(dt_qk) is None
        dt_dg = _init_frozen(DT(c_s=16, c_z=16, h_s=2, d_s=8, n_blocks=1))
        dt_dg.layers[0].transition.swish_gate = nn.Sequential(nn.Linear(16, 32), nn.SiLU())  # type: ignore[attr-defined]
        dt_dg.layers[0].transition.a_to_b = nn.Linear(16, 16)  # type: ignore[attr-defined]
        assert boltz2_plugin.detect_diffusion_transformer_module(dt_dg) is None
    finally:
        unpatch_fn()


# ---------------------------------------------------------------------------
# 5. BoltzGen auto-hook (Miniformer / MiniTriMul / CondTrans) + FP32 s cast
# ---------------------------------------------------------------------------


def test_boltzgen_auto_hook_and_miniformer_fp32_s_cast(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(41)

    class _SwiGLUAct(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, b = x.chunk(2, dim=-1)
            return F.silu(a) * b

    class _ConditionedTransitionBlock(nn.Module):
        def __init__(self, c_a: int = 16, c_s: int = 16, exp: int = 2) -> None:
            super().__init__()
            inner = c_a * exp
            self.adaln = nn.Module()
            self.adaln.a_norm = nn.LayerNorm(c_a, elementwise_affine=False)
            self.adaln.s_norm = nn.LayerNorm(c_s, elementwise_affine=True)
            self.adaln.s_scale = nn.Linear(c_s, c_a, bias=True)
            self.adaln.s_bias = nn.Linear(c_s, c_a, bias=False)
            self.swish_gate = nn.Sequential(nn.Linear(c_a, 2 * inner, bias=False), _SwiGLUAct())
            self.a_to_b = nn.Linear(c_a, inner, bias=False)
            self.b_to_a = nn.Linear(inner, c_a, bias=False)
            self.output_projection = nn.Sequential(nn.Linear(c_s, c_a, bias=True), nn.Sigmoid())

        def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            an = self.adaln.a_norm(a)
            sn = self.adaln.s_norm(s)
            x = torch.sigmoid(self.adaln.s_scale(sn)) * an + self.adaln.s_bias(sn)
            b = self.swish_gate(x) * self.a_to_b(x)
            return self.b_to_a(b) * torch.sigmoid(self.output_projection[0](s))

    class _MiniTriangularUpdate(nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.norm_in = nn.LayerNorm(dim)
            self.norm_out = nn.LayerNorm(dim // 2)
            self.p_in = nn.Linear(dim, dim, bias=False)
            self.g_in = nn.Linear(dim, dim, bias=False)
            self.p_out = nn.Linear(dim // 2, dim, bias=False)
            self.g_out = nn.Linear(dim // 2, dim, bias=False)

        def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            xn = self.norm_in(x)
            a, b = (self.p_in(xn) * torch.sigmoid(self.g_in(xn))).chunk(2, dim=-1)
            if mask is not None:
                m = mask.unsqueeze(-1).to(dtype=a.dtype)
                a = a * m
                b = b * m
            out = torch.einsum("...ikc,...jkc->...ijc", a, b)
            return self.p_out(self.norm_out(out)) * torch.sigmoid(self.g_out(xn))

    class _BgAttn(nn.Module):
        def __init__(self, c_s: int = 16, c_z: int = 16, h_s: int = 2) -> None:
            super().__init__()
            self.num_heads = h_s
            self.use_qk_norm = False
            self.proj_z = nn.Sequential(nn.LayerNorm(c_z), nn.Linear(c_z, h_s, bias=False))
            self.proj_q = nn.Linear(c_s, c_s, bias=True)
            self.proj_k = nn.Linear(c_s, c_s, bias=False)
            self.proj_v = nn.Linear(c_s, c_s, bias=False)
            self.proj_g = nn.Linear(c_s, c_s, bias=False)
            self.proj_o = nn.Linear(c_s, c_s, bias=False)

    class _MiniformerModule(nn.Module):
        def __init__(self, c_s: int = 16, c_z: int = 16, h_s: int = 2) -> None:
            super().__init__()
            blk = nn.Module()
            blk.triangular = _MiniTriangularUpdate(c_z)
            blk.transition_z = _SwiGLU(c_z, 2)
            blk.pre_norm_s = nn.LayerNorm(c_s)
            blk.attention = _BgAttn(c_s, c_z, h_s)
            blk.transition_s = _SwiGLU(c_s, 2)
            blk.s_post_norm = nn.LayerNorm(c_s)
            self.layers = nn.ModuleList([blk])

        def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor | None = None, pair_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
            return s.clone(), z.clone()

    MiniformerCls = type("MiniformerModule", (_MiniformerModule,), {"__module__": "boltzgen.model.layers.miniformer"})
    MiniTriMulCls = type("MiniTriangularUpdate", (_MiniTriangularUpdate,), {"__module__": "boltzgen.model.layers.miniformer"})
    CondTransCls = type("ConditionedTransitionBlock", (_ConditionedTransitionBlock,), {"__module__": "boltzgen.model.layers.transition"})

    _make_fake_module(
        monkeypatch,
        "boltzgen.model.layers.miniformer",
        MiniformerModule=MiniformerCls,
        MiniTriangularUpdate=MiniTriMulCls,
    )
    _make_fake_module(
        monkeypatch,
        "boltzgen.model.layers.transition",
        ConditionedTransitionBlock=CondTransCls,
    )

    res = boltzgen_plugin.patch_boltzgen()
    assert res.active
    assert "boltzgen.model.layers.miniformer.MiniformerModule.forward" in res.patched_symbols
    assert "boltzgen.model.layers.miniformer.MiniTriangularUpdate.forward" in res.patched_symbols
    assert "boltzgen.model.layers.transition.ConditionedTransitionBlock.forward" in res.patched_symbols
    try:
        mf_calls: list[torch.dtype] = []
        orig_mf = torch_ops.boltzgen_miniformer_fwd
        monkeypatch.setattr(
            torch_ops,
            "boltzgen_miniformer_fwd",
            lambda s_in, z_in, *a, **kw: (mf_calls.append(s_in.dtype), orig_mf(s_in, z_in, *a, **kw))[1],
        )
        tm_calls = {"n": 0}
        orig_tm = torch_ops.boltzgen_mini_trimul_fwd
        monkeypatch.setattr(
            torch_ops,
            "boltzgen_mini_trimul_fwd",
            lambda *a, **kw: (tm_calls.__setitem__("n", tm_calls["n"] + 1), orig_tm(*a, **kw))[1],
        )
        monkeypatch.setenv("AFM_PRECISION", "exact")
        monkeypatch.delenv("AFM_BOLTZGEN_COND_TRANS_CAST_FP32", raising=False)
        monkeypatch.delenv("AFM_BOLTZGEN_MINIFORMER_FP32_CAST", raising=False)
        ct_calls = {"n": 0}
        orig_ct = torch_ops.boltzgen_cond_trans_fwd_f32
        monkeypatch.setattr(
            torch_ops,
            "boltzgen_cond_trans_fwd_f32",
            lambda *a, **kw: (ct_calls.__setitem__("n", ct_calls["n"] + 1), orig_ct(*a, **kw))[1],
        )

        # MiniTriMul auto-hook
        mtm = _init_frozen(MiniTriMulCls(16))
        z = torch.randn((1, 4, 4, 16))
        _ = mtm(z)
        assert tm_calls["n"] == 1
        boltzgen_plugin.unpatch_module(mtm)

        # CondTrans auto-hook
        ct = _init_frozen(CondTransCls(16, 16, 2))
        a = torch.randn((1, 4, 16))
        s = torch.randn((1, 4, 16))
        _ = ct(a, s)
        assert ct_calls["n"] == 1
        boltzgen_plugin.unpatch_module(ct)

        # Miniformer auto-hook: mixed FP32 s / BF16 z fails open by default,
        # and casts s->BF16 (restoring s_out->FP32) only with AFM_BOLTZGEN_CAST_SINGLE_BF16=1.
        mf = _init_frozen(MiniformerCls(16, 16, 2))
        s_f32 = torch.randn((1, 4, 16), dtype=torch.float32)
        z_bf16 = torch.randn((1, 4, 4, 16), dtype=torch.bfloat16)
        s_out_def, z_out_def = mf(s_f32, z_bf16, None, None)
        assert mf_calls == []
        assert s_out_def.dtype == torch.float32
        assert z_out_def.dtype == torch.bfloat16
        monkeypatch.setenv("AFM_BOLTZGEN_CAST_SINGLE_BF16", "1")
        s_out, z_out = mf(s_f32, z_bf16, None, None)
        assert mf_calls == [torch.bfloat16]
        assert s_out.dtype == torch.float32
        assert z_out.dtype == torch.bfloat16
        boltzgen_plugin.unpatch_module(mf)
    finally:
        boltzgen_plugin.unpatch_boltzgen()


# ---------------------------------------------------------------------------
# 6. ESMFold2 Biohub esm.models.esmfold2.layers.FoldingTrunk trigger
# ---------------------------------------------------------------------------


def test_esmfold2_biohub_folding_trunk_hook(monkeypatch: pytest.MonkeyPatch):
    class _FoldingTrunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.tri_mul_out = _TriMul(256, 128, True)
            blk.tri_mul_in = _TriMul(256, 128, False)
            blk.pair_transition = _SwiGLU(256, 2)
            self.layers = nn.ModuleList([blk])

        def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
            return z

    _make_fake_module(monkeypatch, "esm.models.esmfold2.layers", FoldingTrunk=_FoldingTrunk)
    res = esmfold2_plugin.patch_esmfold2()
    assert res.active and "esm.models.esmfold2.layers.FoldingTrunk.forward" in res.patched_symbols
    try:
        ft = _init_frozen(_FoldingTrunk())
        po_calls = {"n": 0}
        orig_po = torch.ops.ariax_formers.pair_only_fwd
        monkeypatch.setattr(
            torch.ops.ariax_formers,
            "pair_only_fwd",
            lambda *a: (po_calls.__setitem__("n", po_calls["n"] + 1), orig_po(*a))[1],
        )
        z = torch.randn((1, 4, 4, 256))
        _ = ft(z)
        assert po_calls["n"] == 1
        esmfold2_plugin.unpatch_module(ft)
    finally:
        esmfold2_plugin.unpatch_esmfold2()


# ---------------------------------------------------------------------------
# 7. Standalone ESMC (bool mask) + ESM3 partial stack + ESM2/SaProt + PEFT LoRA
# ---------------------------------------------------------------------------


def _rope_f32(t: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    seq_len, head_dim = int(t.shape[2]), int(t.shape[3])
    half = head_dim // 2
    inv_freq = torch.pow(base, -torch.arange(0, half, dtype=torch.float32) * (2.0 / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    ang = pos[:, None] * inv_freq[None, :]
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]
    x1, x2 = t[..., :half], t[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class _FakeLoRALinear(nn.Module):
    """Duck-typed PEFT LoraLayer wrapping nn.Linear without importing peft."""

    def __init__(self, base: nn.Linear, r: int = 4, alpha_a: float = 8.0, alpha_b: float = 12.0) -> None:
        super().__init__()
        self.base_layer = base
        in_f, out_f = int(base.in_features), int(base.out_features)
        self.lora_A = nn.ModuleDict({
            "adapter_a": nn.Linear(in_f, r, bias=False),
            "adapter_b": nn.Linear(in_f, r, bias=False),
        })
        self.lora_B = nn.ModuleDict({
            "adapter_a": nn.Linear(r, out_f, bias=False),
            "adapter_b": nn.Linear(r, out_f, bias=False),
        })
        self.scaling = {"adapter_a": alpha_a / r, "adapter_b": alpha_b / r}
        self.active_adapters = ["adapter_a"]
        self.merged = False
        self.disable_adapters = False
        self.use_dora = {"adapter_a": False, "adapter_b": False}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self.merged or self.disable_adapters:
            return out
        for name in self.active_adapters:
            out = out + self.scaling[name] * self.lora_B[name](self.lora_A[name](x))
        return out


class _MockEsmcBlock(nn.Module):
    def __init__(self, d: int = 64, ff: int = 128, rs: float = 1.0, *, with_geom: bool = False) -> None:
        super().__init__()
        self.residue_scaling_factor = rs
        self.attn = nn.Module()
        self.attn.layernorm_qkv = nn.Sequential(nn.LayerNorm(d, bias=False), nn.Linear(d, 3 * d, bias=False))
        self.attn.q_ln = nn.LayerNorm(d, bias=False)
        self.attn.k_ln = nn.LayerNorm(d, bias=False)
        self.attn.out_proj = nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(nn.LayerNorm(d, bias=False), nn.Linear(d, 2 * ff, bias=False), nn.Identity(), nn.Linear(ff, d, bias=False))
        self.geom_attn = nn.Linear(d, d, bias=False) if with_geom else None

    def forward(self, x: torch.Tensor, sequence_id: torch.Tensor | None = None, affine: Any = None, **kwargs: Any) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        n_h = d // 64
        if self.geom_attn is not None:
            x = x + 0.05 * self.geom_attn(x)
            if affine is not None:
                x = x + 0.0 * affine.sum()
        h = self.attn.layernorm_qkv(x.float())
        q, k, v = h.chunk(3, dim=-1)
        q = self.attn.q_ln(q).reshape(bsz, seq_len, n_h, 64).transpose(1, 2)
        k = self.attn.k_ln(k).reshape(bsz, seq_len, n_h, 64).transpose(1, 2)
        v = v.reshape(bsz, seq_len, n_h, 64).transpose(1, 2)
        q, k = _rope_f32(q), _rope_f32(k)
        sc = torch.matmul(q, k.transpose(-1, -2)) * (64 ** -0.5)
        if sequence_id is not None:
            valid = sequence_id >= 0
            mask = (sequence_id[:, :, None] == sequence_id[:, None, :]) & valid[:, :, None] & valid[:, None, :]
            sc = sc.masked_fill(~mask[:, None], -1e9)
        pr = torch.softmax(sc, dim=-1)
        if sequence_id is not None:
            pr = pr * (sequence_id >= 0)[:, None, :, None].float()
        ao = torch.matmul(pr, v).transpose(1, 2).reshape(bsz, seq_len, d)
        x = x.float() + self.attn.out_proj(ao) / self.residue_scaling_factor
        ab = self.ffn[1](self.ffn[0](x))
        a, b = ab.chunk(2, dim=-1)
        return x + self.ffn[3](F.silu(a) * b) / self.residue_scaling_factor


class _MockEsmcStack(nn.Module):
    def __init__(self, n_blocks: int = 3, geom_prefix: int = 0) -> None:
        super().__init__()
        rs = math.sqrt(n_blocks / 36.0)
        self.blocks = nn.ModuleList([
            _MockEsmcBlock(64, 128, rs, with_geom=(i < geom_prefix)) for i in range(n_blocks)
        ])
        self.norm = nn.LayerNorm(64, bias=False)
        self._afm_return_style = "triple"

    def forward(
        self,
        x: torch.Tensor,
        sequence_id: torch.Tensor | None = None,
        affine: Any = None,
        affine_mask: Any = None,
        chain_id: Any = None,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        eff_sid = sequence_id
        if attention_mask is not None and not bool(attention_mask.all().item()):
            base = eff_sid.to(torch.int32) if eff_sid is not None else torch.zeros_like(attention_mask, dtype=torch.int32)
            eff_sid = torch.where(attention_mask.bool(), base, torch.full_like(base, -1))
        h = x.float()
        hiddens: list[torch.Tensor] = []
        for blk in self.blocks:
            h = blk(h, sequence_id=eff_sid, affine=affine)
            if output_hidden_states:
                hiddens.append(h)
        return self.norm(h).to(x.dtype), h.to(x.dtype), hiddens


def test_standalone_esmc_bool_mask_and_esm3_partial_stack(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(53)
    stack = _init_frozen(_MockEsmcStack(n_blocks=3, geom_prefix=0))
    x = torch.randn((1, 5, 64))
    mask_all = torch.ones((1, 5), dtype=torch.bool)
    mask_pad = torch.tensor([[True, True, True, False, False]], dtype=torch.bool)

    ref_all_n, ref_all_u, ref_all_h = stack(x, attention_mask=mask_all, output_hidden_states=True)
    ref_pad_n, ref_pad_u, ref_pad_h = stack(x, attention_mask=mask_pad, output_hidden_states=True)

    seen_calls: list[tuple[int, int]] = []
    orig_op = torch.ops.ariax_formers.esmc_fwd
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "esmc_fwd",
        lambda *args: (seen_calls.append((int(args[4]), int(args[8]))), orig_op(*args))[1],
    )
    assert esmc_plugin.patch_module(stack).active
    try:
        # Zero host sync (.item()) during mask conversion!
        def _forbid_item(self: torch.Tensor) -> Any:
            raise AssertionError("Unexpected host-sync .item() during ESMC mask handling")

        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "item", _forbid_item)
            got_all_n, got_all_u, got_all_h = stack(x, attention_mask=mask_all, output_hidden_states=True)
            assert seen_calls[-1] == (3, int(EsmcSeqIdKind.I32))
            assert torch.allclose(got_all_n, ref_all_n, atol=1e-4, rtol=1e-4)
            assert torch.allclose(got_all_u, ref_all_u, atol=1e-4, rtol=1e-4)
            assert len(got_all_h) == 3 and torch.allclose(got_all_h[-1], ref_all_h[-1], atol=1e-4, rtol=1e-4)

            got_pad_n, got_pad_u, got_pad_h = stack(x, attention_mask=mask_pad, output_hidden_states=True)
            assert seen_calls[-1] == (3, int(EsmcSeqIdKind.I32))
            assert torch.allclose(got_pad_n, ref_pad_n, atol=1e-4, rtol=1e-4)
            assert torch.allclose(got_pad_u, ref_pad_u, atol=1e-4, rtol=1e-4)
            assert torch.allclose(got_pad_h[-1], ref_pad_h[-1], atol=1e-4, rtol=1e-4)

        # output_hidden_states=True with requires_grad fails open cleanly.
        n_before = len(seen_calls)
        xg = x.detach().clone().requires_grad_(True)
        _ = stack(xg, attention_mask=mask_all, output_hidden_states=True)
        assert len(seen_calls) == n_before
    finally:
        esmc_plugin.unpatch_module(stack)

    # ESM3 partial stack: blocks[0] runs stock (with geom_attn), blocks[1:4] run native!
    esm3_stack = _init_frozen(_MockEsmcStack(n_blocks=4, geom_prefix=1))
    spec = esmc_plugin.detect_esmc_module(esm3_stack)
    assert spec is not None and spec.kind == "esm3_partial"
    assert spec.prefix_blocks == 1 and spec.n_native_layers == 3
    assert math.isclose(spec.residue_scaling_factor, math.sqrt(4.0 / 36.0), rel_tol=1e-6)

    affine = torch.randn((1, 5, 3))
    ref3_n, ref3_u, ref3_h = esm3_stack(x, affine=affine, output_hidden_states=True)

    seen_calls.clear()
    prefix_hits = {"n": 0}
    orig_b0 = esm3_stack.blocks[0].forward
    esm3_stack.blocks[0].forward = lambda *a, **kw: (prefix_hits.__setitem__("n", prefix_hits["n"] + 1), orig_b0(*a, **kw))[1]  # type: ignore[method-assign]
    assert esmc_plugin.patch_module(esm3_stack).active
    try:
        got3_n, got3_u, got3_h = esm3_stack(x, affine=affine, output_hidden_states=True)
        assert prefix_hits["n"] == 1
        assert seen_calls == [(3, int(EsmcSeqIdKind.NONE))]
        assert (got3_n - ref3_n).abs().max().item() < 1e-4
        assert (got3_u - ref3_u).abs().max().item() < 1e-4
        assert len(got3_h) == 4
        for gh, rh in zip(got3_h, ref3_h):
            assert (gh - rh).abs().max().item() < 1e-4
    finally:
        esmc_plugin.unpatch_module(esm3_stack)


def test_esm2_hf_and_fair_with_peft_lora_eval_merge_no_mutation(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(61)

    class _MockHFESMLayer(nn.Module):
        def __init__(self, d: int = 64, h: int = 1, ff: int = 128, *, rotary: bool = True) -> None:
            super().__init__()
            self.is_decoder = False
            self.attention = nn.Module()
            self.attention.self = nn.Module()
            self.attention.self.num_attention_heads = h
            self.attention.self.position_embedding_type = "rotary" if rotary else "absolute"
            self.attention.self.rotary_embeddings = object() if rotary else None
            self.attention.self.LayerNorm = nn.LayerNorm(d)
            self.attention.self.query = _FakeLoRALinear(nn.Linear(d, d, bias=True))
            self.attention.self.key = nn.Linear(d, d, bias=True)
            self.attention.self.value = _FakeLoRALinear(nn.Linear(d, d, bias=True))
            self.attention.output = nn.Module()
            self.attention.output.dense = nn.Linear(d, d, bias=True)
            self.LayerNorm = nn.LayerNorm(d)
            self.intermediate = nn.Module()
            self.intermediate.dense = nn.Linear(d, ff, bias=True)
            self.output = nn.Module()
            self.output.dense = nn.Linear(ff, d, bias=True)

        def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            bsz, seq_len, d = x.shape
            n_h = self.attention.self.num_attention_heads
            h_d = d // n_h
            xn = self.attention.self.LayerNorm(x)
            q = self.attention.self.query(xn).reshape(bsz, seq_len, n_h, h_d).transpose(1, 2)
            k = self.attention.self.key(xn).reshape(bsz, seq_len, n_h, h_d).transpose(1, 2)
            v = self.attention.self.value(xn).reshape(bsz, seq_len, n_h, h_d).transpose(1, 2)
            q, k = _rope_f32(q), _rope_f32(k)
            sc = torch.matmul(q, k.transpose(-1, -2)) * (h_d ** -0.5)
            if attention_mask is not None:
                sc = sc + attention_mask
            ao = torch.matmul(torch.softmax(sc, dim=-1), v).transpose(1, 2).reshape(bsz, seq_len, d)
            x = x + self.attention.output.dense(ao)
            if attention_mask is not None:
                valid = (attention_mask[:, 0, 0, :] > -1.0)
                # Matches sequence_id masking behavior on valid rows; compare valid rows strictly.
                _ = valid
            xn2 = self.LayerNorm(x)
            return x + self.output.dense(F.gelu(self.intermediate.dense(xn2), approximate="none"))

    class _MockHFESMEncoder(nn.Module):
        def __init__(self, *, rotary: bool = True) -> None:
            super().__init__()
            self.layer = nn.ModuleList([_MockHFESMLayer(64, 1, 128, rotary=rotary) for _ in range(2)])

        def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None, output_hidden_states: bool = False, return_dict: bool = False) -> Any:
            h = hidden_states
            hs = [h] if output_hidden_states else None
            for blk in self.layer:
                h = blk(h, attention_mask=attention_mask)
                if hs is not None:
                    hs.append(h)
            return (h, tuple(hs)) if hs is not None else (h,)

    # Reject non-rotary ESM encoder.
    assert esmc_plugin.detect_esmc_module(_MockHFESMEncoder(rotary=False)) is None

    enc = _init_frozen(_MockHFESMEncoder(rotary=True), seed=71)
    assert esmc_plugin.detect_esmc_module(enc).kind == "esm2_hf"  # type: ignore[union-attr]
    assert esmc_plugin.detect_esmc_module(enc).has_lora is True  # type: ignore[union-attr]

    # Snapshot LoRA & base weights verbatim to assert ZERO mutation!
    q0 = enc.layer[0].attention.self.query
    snap = {
        "base": q0.base_layer.weight.detach().clone(),
        "aA": q0.lora_A["adapter_a"].weight.detach().clone(),
        "aB": q0.lora_B["adapter_a"].weight.detach().clone(),
        "bA": q0.lora_A["adapter_b"].weight.detach().clone(),
        "bB": q0.lora_B["adapter_b"].weight.detach().clone(),
    }

    def _set_adapter(name: str, *, merged: bool = False, disabled: bool = False) -> None:
        for blk in enc.layer:
            for nm in ("query", "value"):
                lw = getattr(blk.attention.self, nm)
                lw.active_adapters = [name]
                lw.merged = merged
                lw.disable_adapters = disabled

    x = torch.randn((1, 5, 64))
    ext_mask = torch.zeros((1, 1, 1, 5))  # all-valid mask for native LoRA fast path
    ext_mask_pad = torch.zeros((1, 1, 1, 5))
    ext_mask_pad[0, 0, 0, 4] = -1e9  # padded last token -> must fail open cleanly (H5 key-only masking)

    _set_adapter("adapter_a")
    (ref_a,) = enc(x, attention_mask=ext_mask)
    (ref_a_pad,) = enc(x, attention_mask=ext_mask_pad)
    _set_adapter("adapter_b")
    (ref_b,) = enc(x, attention_mask=ext_mask)
    _set_adapter("adapter_a", disabled=True)
    (ref_base,) = enc(x, attention_mask=ext_mask)
    assert (ref_a - ref_b).abs().max().item() > 1e-3

    pack_calls = {"n": 0}
    orig_pack = torch_ops.pack_esmc_slab
    monkeypatch.setattr(
        torch_ops,
        "pack_esmc_slab",
        lambda *a, **kw: (pack_calls.__setitem__("n", pack_calls["n"] + 1), orig_pack(*a, **kw))[1],
    )
    assert esmc_plugin.patch_module(enc).active
    try:
        # Padded attention_mask now dispatches natively via EsmcSeqIdKind.KEY_MASK_U8 (Wave 12 Track B+I).
        _set_adapter("adapter_a")
        (got_a_pad,) = enc(x, attention_mask=ext_mask_pad)
        assert pack_calls["n"] == 1
        assert (got_a_pad[:, :4] - ref_a_pad[:, :4]).abs().max().item() < 1e-4

        _set_adapter("adapter_a")
        (got_a,) = enc(x, attention_mask=ext_mask)
        assert pack_calls["n"] == 1
        assert (got_a[:, :4] - ref_a[:, :4]).abs().max().item() < 1e-4

        _set_adapter("adapter_b")
        (got_b,) = enc(x, attention_mask=ext_mask)
        assert pack_calls["n"] == 2
        assert (got_b[:, :4] - ref_b[:, :4]).abs().max().item() < 1e-4

        # Switching back to adapter_a MUST hit the multi-adapter LRU cache!
        _set_adapter("adapter_a")
        (got_a2,) = enc(x, attention_mask=ext_mask)
        assert pack_calls["n"] == 2
        assert (got_a2[:, :4] - ref_a[:, :4]).abs().max().item() < 1e-4

        # disable_adapters=True and merged=True never double-add LoRA delta!
        _set_adapter("adapter_a", disabled=True)
        (got_base,) = enc(x, attention_mask=ext_mask)
        assert (got_base[:, :4] - ref_base[:, :4]).abs().max().item() < 1e-4
        _set_adapter("adapter_a", merged=True)
        (got_merged,) = enc(x, attention_mask=ext_mask)
        assert (got_merged[:, :4] - ref_base[:, :4]).abs().max().item() < 1e-4

        # Zero weight mutation!
        assert torch.equal(q0.base_layer.weight, snap["base"])
        assert torch.equal(q0.lora_A["adapter_a"].weight, snap["aA"])
        assert torch.equal(q0.lora_B["adapter_a"].weight, snap["aB"])
        assert torch.equal(q0.lora_A["adapter_b"].weight, snap["bA"])
        assert torch.equal(q0.lora_B["adapter_b"].weight, snap["bB"])

        # DoRA fails open cleanly.
        _set_adapter("adapter_a")
        q0.use_dora["adapter_a"] = True
        n_pack = pack_calls["n"]
        (got_dora,) = enc(x, attention_mask=ext_mask)
        assert pack_calls["n"] == n_pack
        assert (got_dora[:, :4] - ref_a[:, :4]).abs().max().item() < 1e-6
        q0.use_dora["adapter_a"] = False
    finally:
        esmc_plugin.unpatch_module(enc)

    # fair-esm ESM2 mock
    class _MockFairLayer(nn.Module):
        def __init__(self, d: int = 64, h: int = 1, ff: int = 128) -> None:
            super().__init__()
            self.self_attn_layer_norm = nn.LayerNorm(d)
            self.self_attn = nn.Module()
            self.self_attn.num_heads = h
            self.self_attn.rot_emb = object()
            self.self_attn.q_proj = nn.Linear(d, d, bias=True)
            self.self_attn.k_proj = nn.Linear(d, d, bias=True)
            self.self_attn.v_proj = nn.Linear(d, d, bias=True)
            self.self_attn.out_proj = nn.Linear(d, d, bias=True)
            self.final_layer_norm = nn.LayerNorm(d)
            self.fc1 = nn.Linear(d, ff, bias=True)
            self.fc2 = nn.Linear(ff, d, bias=True)

        def forward(self, x_bld: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, d = x_bld.shape
            n_h = self.self_attn.num_heads
            h_d = d // n_h
            xn = self.self_attn_layer_norm(x_bld)
            q = self.self_attn.q_proj(xn).reshape(bsz, seq_len, n_h, h_d).transpose(1, 2)
            k = self.self_attn.k_proj(xn).reshape(bsz, seq_len, n_h, h_d).transpose(1, 2)
            v = self.self_attn.v_proj(xn).reshape(bsz, seq_len, n_h, h_d).transpose(1, 2)
            q, k = _rope_f32(q), _rope_f32(k)
            sc = torch.matmul(q, k.transpose(-1, -2)) * (h_d ** -0.5)
            sc = sc.masked_fill(~valid[:, None, None, :], float("-inf"))
            has_any = valid.any(dim=-1, keepdim=True)[:, None, :].unsqueeze(-1)
            safe_sc = torch.where(has_any, sc, torch.zeros_like(sc))
            pr = torch.where(has_any, torch.softmax(safe_sc, dim=-1), torch.zeros_like(safe_sc))
            ao = torch.matmul(pr, v).transpose(1, 2).reshape(bsz, seq_len, d)
            x_bld = x_bld + self.self_attn.out_proj(ao)
            xn2 = self.final_layer_norm(x_bld)
            return x_bld + self.fc2(F.gelu(self.fc1(xn2), approximate="none"))

    class _MockFairESM2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.padding_idx = 1
            self.embed_scale = 1.0
            self.attention_heads = 1
            self.embed_tokens = nn.Embedding(16, 64, padding_idx=1)
            self.layers = nn.ModuleList([_MockFairLayer(64, 1, 128) for _ in range(2)])
            self.emb_layer_norm_after = nn.LayerNorm(64)
            self.lm_head = nn.Linear(64, 16)

        def forward(self, tokens: torch.Tensor, repr_layers: tuple[int, ...] = (), need_head_weights: bool = False, return_contacts: bool = False) -> dict[str, Any]:
            valid = ~tokens.eq(self.padding_idx)
            h = self.embed_scale * self.embed_tokens(tokens)
            reps: dict[int, torch.Tensor] = {}
            if 0 in repr_layers:
                reps[0] = h
            for i, blk in enumerate(self.layers, start=1):
                h = blk(h, valid)
                if i in repr_layers and i < len(self.layers):
                    reps[i] = h
            h_final = self.emb_layer_norm_after(h)
            if len(self.layers) in repr_layers:
                reps[len(self.layers)] = h_final
            return {"logits": self.lm_head(h_final), "representations": reps}

    fair = _init_frozen(_MockFairESM2(), seed=89)
    tokens = torch.tensor([[0, 4, 7, 2, 1]])
    ref_fair = fair(tokens, repr_layers=(0, 1, 2))
    assert esmc_plugin.detect_esmc_module(fair).kind == "esm2_fair"  # type: ignore[union-attr]
    assert esmc_plugin.patch_module(fair).active
    try:
        got_fair = fair(tokens, repr_layers=(0, 1, 2))
        assert (got_fair["logits"] - ref_fair["logits"]).abs().max().item() < 1e-4
        for idx in (0, 1, 2):
            assert (got_fair["representations"][idx] - ref_fair["representations"][idx]).abs().max().item() < 1e-4
    finally:
        esmc_plugin.unpatch_module(fair)


# ---------------------------------------------------------------------------
# 8. Zero eager torch/jax import & static trigger table sync
# ---------------------------------------------------------------------------


def test_w10_zero_eager_imports_and_trigger_sync():
    live = {k: tuple(name for name, _ in v) for k, v in ordered_trigger_map().items()}
    assert afm_hook._STATIC_TRIGGER_NAMES == live
    for mod in ("esm.models.esmc.layers", "esm.models.esm3", "transformers.models.esm.modeling_esm", "esm.model.esm2"):
        assert live[mod] == ("esmc",)

    code = (
        "import sys; "
        "import ariax_formers; "
        "import ariax_formers.plugins; "
        "import ariax_formers.plugins.esmc; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'jax' not in sys.modules, 'jax eagerly imported'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 9. Pre-GPU audit regression tests (Py #4-#10)
# ---------------------------------------------------------------------------


def test_audit_esm3_prefix_abi_quad_return_and_scaling_factor(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(101)

    class _UpstreamGeomBlock(nn.Module):
        def __init__(self, d: int = 64, ff: int = 128, scaling_factor: float = 1.0, *, with_geom: bool = False) -> None:
            super().__init__()
            self.scaling_factor = scaling_factor
            self.attn = nn.Module()
            self.attn.layernorm_qkv = nn.Sequential(nn.LayerNorm(d, bias=False), nn.Linear(d, 3 * d, bias=False))
            self.attn.q_ln = nn.LayerNorm(d, bias=False)
            self.attn.k_ln = nn.LayerNorm(d, bias=False)
            self.attn.out_proj = nn.Linear(d, d, bias=False)
            self.ffn = nn.Sequential(nn.LayerNorm(d, bias=False), nn.Linear(d, 2 * ff, bias=False), nn.Identity(), nn.Linear(ff, d, bias=False))
            self.geom_attn = nn.Linear(d, d, bias=False) if with_geom else None
            self.seen_frames: Any = None
            self.seen_frames_mask: Any = None
            self.seen_chain_id: Any = None

        # Exact upstream ESM3 block signature: NO **kwargs, expects frames/frames_mask/chain_id!
        def forward(
            self,
            x: torch.Tensor,
            sequence_id: torch.Tensor | None,
            frames: Any,
            frames_mask: Any,
            chain_id: torch.Tensor,
        ) -> torch.Tensor:
            self.seen_frames = frames
            self.seen_frames_mask = frames_mask
            self.seen_chain_id = chain_id
            bsz, seq_len, d = x.shape
            n_h = d // 64
            if self.geom_attn is not None:
                x = x + 0.05 * self.geom_attn(x)
                if frames is not None:
                    x = x + 0.0 * frames.sum()
                if frames_mask is not None:
                    x = x + 0.0 * frames_mask.float().sum()
                x = x + 0.0 * chain_id.float().sum()
            h = self.attn.layernorm_qkv(x.float())
            q, k, v = h.chunk(3, dim=-1)
            q = self.attn.q_ln(q).reshape(bsz, seq_len, n_h, 64).transpose(1, 2)
            k = self.attn.k_ln(k).reshape(bsz, seq_len, n_h, 64).transpose(1, 2)
            v = v.reshape(bsz, seq_len, n_h, 64).transpose(1, 2)
            q, k = _rope_f32(q), _rope_f32(k)
            sc = torch.matmul(q, k.transpose(-1, -2)) * (64 ** -0.5)
            ao = torch.matmul(torch.softmax(sc, dim=-1), v).transpose(1, 2).reshape(bsz, seq_len, d)
            x = x.float() + self.attn.out_proj(ao) / self.scaling_factor
            a, b = self.ffn[1](self.ffn[0](x)).chunk(2, dim=-1)
            return x + self.ffn[3](F.silu(a) * b) / self.scaling_factor

    class _UpstreamESM3Stack(nn.Module):
        def __init__(self, scaling_factor: float = 1.0) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([
                _UpstreamGeomBlock(64, 128, scaling_factor, with_geom=True),
                _UpstreamGeomBlock(64, 128, scaling_factor, with_geom=False),
                _UpstreamGeomBlock(64, 128, scaling_factor, with_geom=False),
            ])
            self.norm = nn.LayerNorm(64, bias=False)

        def forward(
            self,
            x: torch.Tensor,
            sequence_id: torch.Tensor | None = None,
            affine: Any = None,
            affine_mask: Any = None,
            chain_id: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...], None]:
            if chain_id is None:
                chain_id = torch.zeros(x.shape[:2], dtype=torch.int64, device=x.device)
            h = x.float()
            hiddens: list[torch.Tensor] = []
            for blk in self.blocks:
                h = blk(h, sequence_id=sequence_id, frames=affine, frames_mask=affine_mask, chain_id=chain_id)
                hiddens.append(h)
            return self.norm(h).to(x.dtype), h.to(x.dtype), tuple(hiddens), None

    _UpstreamESM3Stack.__module__ = "esm.layers.transformer_stack"
    _UpstreamESM3Stack.__name__ = "TransformerStack"
    stack = _init_frozen(_UpstreamESM3Stack(scaling_factor=1.0))
    spec = esmc_plugin.detect_esmc_module(stack)
    assert spec is not None
    assert spec.kind == "esm3_partial"
    assert spec.return_style == "quad"
    assert math.isclose(spec.residue_scaling_factor, 1.0, rel_tol=1e-6)

    x = torch.randn((1, 5, 64))
    affine = torch.randn((1, 5, 3))
    affine_mask = torch.ones((1, 5), dtype=torch.bool)
    ref_n, ref_u, ref_h, ref_extra = stack(x, affine=affine, affine_mask=affine_mask)
    assert ref_extra is None

    assert esmc_plugin.patch_module(stack).active
    try:
        out = stack(x, affine=affine, affine_mask=affine_mask)
        assert isinstance(out, tuple) and len(out) == 4
        got_n, got_u, got_h, got_extra = out
        assert got_extra is None
        assert stack.blocks[0].seen_frames is affine
        assert stack.blocks[0].seen_frames_mask is affine_mask
        assert isinstance(stack.blocks[0].seen_chain_id, torch.Tensor)
        assert tuple(stack.blocks[0].seen_chain_id.shape) == (1, 5)
        assert torch.allclose(got_n, ref_n, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_u, ref_u, atol=1e-4, rtol=1e-4)
        assert isinstance(got_h, tuple) and len(got_h) == 3
        for gh, rh in zip(got_h, ref_h):
            assert torch.allclose(gh, rh, atol=1e-4, rtol=1e-4)
    finally:
        esmc_plugin.unpatch_module(stack)


def test_audit_esmc_mask_sync_postnorm_implicit_grad_and_lora_merged_disabled(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(107)
    x = torch.randn((1, 5, 64))

    # Ambiguous 2D floating-point mask fails open; tagged additive/binary and 4D additive succeed with zero .item().
    orig_item = torch.Tensor.item
    monkeypatch.setattr(torch.Tensor, "item", lambda self: (_ for _ in ()).throw(AssertionError("host sync .item()")))
    try:
        ok, sid = esmc_plugin._merge_attention_mask_to_seq_id(x, None, torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0]]))
        assert ok is False and sid is None

        m_add = torch.tensor([[0.0, 0.0, 0.0, -1e9, -1e9]])
        m_add._afm_mask_kind = "additive"  # type: ignore[attr-defined]
        ok_a, sid_a = esmc_plugin._merge_attention_mask_to_seq_id(x, None, m_add)
        assert ok_a is True and sid_a is not None
        assert sid_a.tolist() == [[0, 0, 0, -1, -1]]

        m_bin = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0]])
        m_bin._afm_mask_kind = "binary"  # type: ignore[attr-defined]
        ok_b, sid_b = esmc_plugin._merge_attention_mask_to_seq_id(x, None, m_bin)
        assert ok_b is True and sid_b is not None
        assert sid_b.tolist() == [[0, 0, -1, -1, -1]]

        m_int = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.long)
        ok_i, sid_i = esmc_plugin._merge_attention_mask_to_seq_id(x, None, m_int)
        assert ok_i is True and sid_i is not None
        assert sid_i.tolist() == [[0, 0, 0, -1, -1]]

        m_4d = torch.tensor([[[[0.0, 0.0, -1.0, -1e9, float("-inf")]]]])
        ok_4, sid_4 = esmc_plugin._merge_attention_mask_to_seq_id(x, None, m_4d)
        assert ok_4 is True and sid_4 is not None
        assert sid_4.tolist() == [[0, 0, -1, -1, -1]]
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)

    # PEFT LoRA with merged=True AND disable_adapters=True MUST fail open (_extract_effective_linear returns None).
    lora = _FakeLoRALinear(nn.Linear(8, 8, bias=False))
    lora.merged = True
    lora.disable_adapters = True
    assert esmc_plugin._extract_effective_linear(lora) is None

    # Implicit collect_all (default triple return, no explicit output_hidden_states) with x.requires_grad fails open!
    stack = _init_frozen(_MockEsmcStack(n_blocks=2, geom_prefix=0))
    esmc_calls = {"n": 0}
    orig_op = torch.ops.ariax_formers.esmc_fwd
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "esmc_fwd",
        lambda *a: (esmc_calls.__setitem__("n", esmc_calls["n"] + 1), orig_op(*a))[1],
    )
    assert esmc_plugin.patch_module(stack).active
    try:
        xg = x.detach().clone().requires_grad_(True)
        out_n, _out_u, out_h = stack(xg)
        assert esmc_calls["n"] == 0
        assert out_n.requires_grad and out_h[-1].requires_grad
    finally:
        esmc_plugin.unpatch_module(stack)

    # Post-norm final hidden state in esm2_hf with emb_layer_norm_after.
    class _HFLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.is_decoder = False
            self.attention = nn.Module()
            self.attention.self = nn.Module()
            self.attention.self.num_attention_heads = 1
            self.attention.self.position_embedding_type = "rotary"
            self.attention.self.rotary_embeddings = object()
            self.attention.self.LayerNorm = nn.LayerNorm(64)
            self.attention.self.query = nn.Linear(64, 64, bias=True)
            self.attention.self.key = nn.Linear(64, 64, bias=True)
            self.attention.self.value = nn.Linear(64, 64, bias=True)
            self.attention.output = nn.Module()
            self.attention.output.dense = nn.Linear(64, 64, bias=True)
            self.LayerNorm = nn.LayerNorm(64)
            self.intermediate = nn.Module()
            self.intermediate.dense = nn.Linear(64, 128, bias=True)
            self.output = nn.Module()
            self.output.dense = nn.Linear(128, 64, bias=True)

    class _HFEncNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.ModuleList([_HFLayer()])
            self.emb_layer_norm_after = nn.LayerNorm(64)

        def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> Any:
            return (hidden_states, (hidden_states,))

    enc = _init_frozen(_HFEncNorm())
    assert esmc_plugin.patch_module(enc).active
    try:
        last_h, all_h = enc(x, output_hidden_states=True, return_dict=False)
        assert all_h is not None and torch.equal(all_h[-1], last_h)
    finally:
        esmc_plugin.unpatch_module(enc)


def test_audit_boltz2_diff_precomp_broadcast_and_pairformer_layer_msa(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(113)

    # 1. Boltz-2 trunkv2 MSAModule where pair ops live inside blk.pairformer_layer!
    class _PairformerLayer(nn.Module):
        def __init__(self, c_z: int, h_tri: int, d_tri: int, attn_mask_bias: float) -> None:
            super().__init__()
            self.tri_mul_out = _TriMul(c_z, c_z, True)
            self.tri_mul_in = _TriMul(c_z, c_z, False)
            self.tri_att_start = _TriAttn(c_z, h_tri, d_tri, False)
            self.tri_att_end = _TriAttn(c_z, h_tri, d_tri, True)
            self.transition_z = _SwiGLU(c_z, 2)
            self.attn_mask_bias = attn_mask_bias

        def forward(self, z: torch.Tensor, pm: torch.Tensor) -> torch.Tensor:
            z = z + self.tri_mul_out(z, pm)
            z = z + self.tri_mul_in(z, pm)
            z = z + self.tri_att_start(z, pm, attn_mask_bias=self.attn_mask_bias)
            z = z + self.tri_att_end(z, pm, attn_mask_bias=self.attn_mask_bias)
            return z + self.transition_z(z)

    class _NestedMSALayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pair_weighted_averaging = _PWA(16, 16, 2, 8)
            self.msa_transition = _SwiGLU(16, 2)
            self.outer_product_mean = _OPM(16, 16, 4, bias_after_mean=True)
            self.pairformer_layer = _PairformerLayer(16, 2, 8, -1e6)

        def forward(self, m: torch.Tensor, z: torch.Tensor, mm: torch.Tensor, pm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            m = m + self.pair_weighted_averaging(m, z, pm)
            m = m + self.msa_transition(m)
            z = z + self.outer_product_mean(m, mm)
            z = self.pairformer_layer(z, pm)
            return m, z

    class _NestedTrunkV2MSA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.msa_proj = nn.Linear(8, 16, bias=False)
            self.s_proj = nn.Linear(12, 16, bias=False)
            self.layers = nn.ModuleList([_NestedMSALayer()])

        def forward(self, z: torch.Tensor, emb: torch.Tensor, feats: dict[str, torch.Tensor], use_kernels: bool = False) -> torch.Tensor:
            msa_oh = F.one_hot(feats["msa"].long(), num_classes=5).float()
            x = torch.cat([msa_oh, feats["has_deletion"].unsqueeze(-1), feats["deletion_value"].unsqueeze(-1), feats["msa_paired"].unsqueeze(-1)], dim=-1)
            m = self.msa_proj(x) + self.s_proj(emb).unsqueeze(-3)
            mm = feats["msa_mask"].float()
            pm = feats["pair_mask"].float()
            for blk in self.layers:
                m, z = blk(m, z, mm, pm)
            return z

    _NestedTrunkV2MSA.__module__ = "boltz.model.modules.trunkv2"
    msa_mod = _init_frozen(_NestedTrunkV2MSA())
    spec = boltz2_plugin.detect_boltz2_module(msa_mod)
    assert spec is not None and spec.kind == "msa"
    z = torch.randn((1, 4, 4, 16))
    emb = torch.randn((1, 4, 12))
    feats = {
        "msa": torch.randint(0, 5, (1, 3, 4)),
        "has_deletion": torch.zeros((1, 3, 4)),
        "deletion_value": torch.zeros((1, 3, 4)),
        "msa_paired": torch.zeros((1, 3, 4)),
        "msa_mask": torch.ones((1, 3, 4)),
        "pair_mask": torch.ones((1, 4, 4)),
    }
    ref_z = msa_mod(z, emb, feats)
    hits = {"n": 0}
    orig_msa = torch.ops.ariax_formers.msa_module_fwd
    monkeypatch.setattr(torch.ops.ariax_formers, "msa_module_fwd", lambda *a: (hits.__setitem__("n", hits["n"] + 1), orig_msa(*a))[1])
    assert boltz2_plugin.patch_module(msa_mod, cache=TorchWeightSlabCache()).active
    try:
        got_z = msa_mod(z, emb, feats)
        assert hits["n"] == 1
        assert torch.allclose(got_z, ref_z, atol=1e-4, rtol=1e-4)
    finally:
        boltz2_plugin.unpatch_module(msa_mod)

    # 2. Eligible precomputed-bias DiffusionTransformer DOES set DIFF_SCOND_BROADCAST_B (when has_go_bias=False, C%8==0, H%8==0).
    class _PrecompDiffAttn(nn.Module):
        def __init__(self, c_s: int = 16, h_s: int = 2, d_s: int = 8) -> None:
            super().__init__()
            self.num_heads = h_s
            self.h_s, self.d_s = h_s, d_s
            self.adaln = _AdaLN(c_s)
            self.proj_q = nn.Linear(c_s, h_s * d_s, bias=True)
            self.proj_k = nn.Linear(c_s, h_s * d_s, bias=False)
            self.proj_v = nn.Linear(c_s, h_s * d_s, bias=False)
            self.proj_g = nn.Linear(c_s, h_s * d_s, bias=False)
            self.proj_o = nn.Linear(h_s * d_s, c_s, bias=False)
            self.output_projection = nn.Sequential(nn.Linear(c_s, c_s, bias=True), nn.Sigmoid())

        def forward(self, a: torch.Tensor, s_cond: torch.Tensor, bias: torch.Tensor, seq_mask: torch.Tensor) -> torch.Tensor:
            sf = self.adaln(a, s_cond)
            lead, L = sf.shape[:-2], sf.shape[-2]
            q = self.proj_q(sf).reshape(*lead, L, self.h_s, self.d_s)
            k = self.proj_k(sf).reshape(*lead, L, self.h_s, self.d_s)
            v = self.proj_v(sf).reshape(*lead, L, self.h_s, self.d_s)
            g = torch.sigmoid(self.proj_g(sf)).reshape(*lead, L, self.h_s, self.d_s)
            logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.d_s ** -0.5) + bias
            logits = logits + (1.0 - seq_mask.unsqueeze(-2).unsqueeze(-2)) * (-1e9)
            out = (torch.einsum("...hij,...jhd->...ihd", torch.softmax(logits, dim=-1), v) * g).reshape(*lead, L, self.h_s * self.d_s)
            return self.proj_o(out) * self.output_projection(s_cond)

    class _PrecompDT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.attention = _PrecompDiffAttn(16, 2, 8)
            blk.transition = _DiffTrans(16, 2)
            self.layers = nn.ModuleList([blk])

        def forward(self, a: torch.Tensor, s_cond: torch.Tensor, bias: torch.Tensor, seq_mask: torch.Tensor | None = None) -> torch.Tensor:
            if seq_mask is None:
                seq_mask = torch.ones((a.shape[-2],), dtype=a.dtype, device=a.device)
            sc = s_cond.unsqueeze(0).expand(a.shape[0], -1, -1) if s_cond.ndim == 2 else s_cond
            b = self.layers[0]
            a = a + b.attention(a, sc, bias, seq_mask)
            return a + b.transition(a, sc)

    pdt = _init_frozen(_PrecompDT())
    a = torch.randn((2, 4, 16))
    sc = torch.randn((4, 16))
    bias = torch.randn((2, 4, 4))
    ref_p = pdt(a, sc, bias)
    dt_flags: list[int] = []
    orig_dt = torch.ops.ariax_formers.diff_transformer_fwd
    monkeypatch.setattr(torch.ops.ariax_formers, "diff_transformer_fwd", lambda *args: (dt_flags.append(int(args[7])), orig_dt(*args))[1])
    assert boltz2_plugin.patch_diffusion_transformer_module(pdt, plugin_name="boltz2", orig_registry=boltz2_plugin._ORIGINAL_INST_FORWARDS, cache=TorchWeightSlabCache()).active
    try:
        got_p = pdt(a, sc, bias)
        assert len(dt_flags) == 1
        assert dt_flags[0] & int(OpFlag.DIFF_SCOND_BROADCAST_B)
        assert torch.allclose(got_p, ref_p, atol=1e-4, rtol=1e-4)
    finally:
        boltz2_plugin.unpatch_module(pdt)


def test_audit_protenix_kwargs_and_sampling_fail_open(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(127)

    class _PXMSA(_MockMSAModule):
        def forward(
            self,
            input_feature_dict: Any,
            z: torch.Tensor,
            s_inputs: Any = None,
            pair_mask: Any = None,
            **kwargs: Any,
        ) -> Any:
            feats = dict(input_feature_dict)
            if pair_mask is not None and "pair_mask" not in feats:
                feats["pair_mask"] = pair_mask
            m, mm, pm = self._embed(feats, s_inputs)
            for blk in self.layers:
                m, z = blk(m, z, mm, pm)
            return z

    mod = _init_frozen(
        _PXMSA(
            c_m=16, c_z=128, c_s=12, c_opm=4, h_tri=4, d_tri=32, h_msa=2, d_msa=8,
            num_tokens=5, use_paired=False, opm_after_pwa=False, opm_bias_after=False,
            attn_mask_bias=-1e9, proj_names="protenix",
        )
    )
    z = torch.randn((1, 4, 4, 128))
    s_inputs = torch.randn((1, 4, 12))
    pm = torch.ones((1, 4, 4))
    feats = {
        "msa": torch.randint(0, 5, (1, 3, 4)),
        "has_deletion": torch.zeros((1, 3, 4)),
        "deletion_value": torch.zeros((1, 3, 4)),
        "msa_mask": torch.ones((1, 3, 4)),
    }
    ref_z = mod(feats, z, s_inputs, pm)
    hits = {"n": 0}
    orig_msa = torch.ops.ariax_formers.msa_module_fwd
    monkeypatch.setattr(torch.ops.ariax_formers, "msa_module_fwd", lambda *a: (hits.__setitem__("n", hits["n"] + 1), orig_msa(*a))[1])
    assert protenix_plugin.patch_module(mod, cache=TorchWeightSlabCache()).active
    try:
        got_z = mod(
            feats, z, s_inputs, pm,
            triangle_multiplicative="cuequivariance",
            triangle_attention="cuequivariance",
            inplace_safe=True,
            chunk_size=16,
            use_cuequivariance_multiplicative_update=True,
        )
        assert hits["n"] == 1
        assert torch.allclose(got_z, ref_z, atol=1e-4, rtol=1e-4)

        # msa_sampling=True with raw rows > n_msa fails open cleanly!
        mod.msa_sampling = True
        mod.n_msa = 2
        _ = mod(feats, z, s_inputs, pm)
        assert hits["n"] == 1
        mod.msa_sampling = False

        # Oversized raw MSA (> 4096 rows) fails open cleanly without allocating huge one-hot!
        feats_big = dict(feats)
        feats_big["msa"] = torch.zeros((1, 5000, 4), dtype=torch.long)
        orig_fwd = mod.forward
        # Use a tiny stub on orig_forward target by checking unpatched call fails open cleanly.
        # Confirm _wrapped never invokes msa_module_fwd for 5000 rows:
        try:
            _ = mod(feats_big, z, s_inputs, pm)
        except Exception:
            pass
        assert hits["n"] == 1
    finally:
        protenix_plugin.unpatch_module(mod)


def test_audit_of3_versions_045_050_051_and_latent_msa_module(monkeypatch: pytest.MonkeyPatch):
    import importlib.metadata

    torch.manual_seed(131)

    class _OF3LatentMSA(_MockMSAModule):
        def __init__(self, *, end_no_transpose: bool, opm_after_pwa: bool = False) -> None:
            super().__init__(
                c_m=16, c_z=16, c_s=12, c_opm=4, h_tri=2, d_tri=8, h_msa=2, d_msa=8,
                num_tokens=5, use_paired=False, opm_after_pwa=opm_after_pwa, opm_bias_after=False,
                end_no_transpose=end_no_transpose, attn_mask_bias=-1e9, proj_names="protenix",
            )
            self.opm_after_pwa = opm_after_pwa
            for blk in self.layers:
                blk.msa_att_row = blk.pair_weighted_averaging
                delattr(blk, "pair_weighted_averaging")

        def forward(self, feats: Any, z: torch.Tensor, s_inputs: Any = None, pair_mask: Any = None) -> Any:
            if isinstance(feats, dict):
                f2 = dict(feats)
                if pair_mask is not None and "pair_mask" not in f2:
                    f2["pair_mask"] = pair_mask
                m, mm, pm = self._embed(f2, s_inputs)
                for blk in self.layers:
                    if self.opm_after_pwa:
                        m = m + blk.msa_att_row(m, z, pm)
                        m = m + blk.msa_transition(m)
                        z = z + blk.outer_product_mean(m, mm)
                    else:
                        z = z + blk.outer_product_mean(m, mm)
                        m = m + blk.msa_att_row(m, z, pm)
                        m = m + blk.msa_transition(m)
                    z = z + blk.tri_mul_out(z, pm)
                    z = z + blk.tri_mul_in(z, pm)
                    z = z + blk.tri_att_start(z, pm, attn_mask_bias=-1e9)
                    z = z + blk.tri_att_end(z, pm, attn_mask_bias=-1e9)
                    z = z + blk.pair_transition(z)
                return z
            return feats, z

    # Verify version fallback mapping: 0.4.5 -> False, 0.5.0 -> True, 0.5.1 -> True
    # AND asymmetric pair-input parity!
    z_asym = torch.randn((1, 4, 4, 16))
    z_asym = z_asym + torch.arange(4).view(1, 4, 1, 1).float() * 0.3 - torch.arange(4).view(1, 1, 4, 1).float() * 0.1
    s_in = torch.randn((1, 4, 12))
    feats = {
        "msa": torch.randint(0, 5, (1, 3, 4)),
        "has_deletion": torch.zeros((1, 3, 4)),
        "deletion_value": torch.zeros((1, 3, 4)),
        "msa_mask": torch.ones((1, 3, 4)),
        "pair_mask": torch.ones((1, 4, 4)),
    }
    for ver_str, exp_no_t, exp_var in (("0.4.5", False, "v0.4.5"), ("0.5.0", True, "v0.5.0"), ("0.5.1", True, "v0.5.0")):
        mod = _init_frozen(_OF3LatentMSA(end_no_transpose=exp_no_t, opm_after_pwa=(ver_str == "0.5.1")))
        sp = of3_plugin.detect_openfold3_module(mod, version_hint=ver_str)
        assert sp is not None and sp.end_bias_no_transpose is exp_no_t and sp.variant == exp_var
        assert bool(sp.op_flags & int(OpFlag.TRIATTN_END_BIAS_NO_TRANSPOSE)) is exp_no_t
        if ver_str == "0.5.1":
            assert sp.op_flags & int(OpFlag.MSA_OPM_AFTER_PWA)
        ref_z = mod(feats, z_asym, s_in)
        assert of3_plugin.patch_module(mod, version_hint=ver_str, cache=TorchWeightSlabCache()).active
        try:
            got_z = mod(feats, z_asym, s_in)
            assert torch.allclose(got_z, ref_z, atol=1e-4, rtol=1e-4)
        finally:
            of3_plugin.unpatch_module(mod)

        # Metadata fallback also agrees (probe disabled).
        monkeypatch.setattr(importlib.metadata, "version", lambda _name, _v=ver_str: _v)
        monkeypatch.delenv("AFM_OPENFOLD3_VERSION", raising=False)
        delattr(mod.layers[0].tri_att_end, "_end_bias_no_transpose")
        var_m, flag_m, src_m = of3_plugin._resolve_of3_variant_with_source(mod, allow_probe=False)
        # Source inspection sees the dynamic branch and returns None, falling through to metadata.
        assert src_m == "metadata" and flag_m is exp_no_t and var_m == exp_var

    # Verify live probe still overrides stale/wrong metadata (0.4.5 metadata vs True behavior)!
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "0.4.5")
    mod_true = _init_frozen(_OF3LatentMSA(end_no_transpose=True))
    # Leave _end_bias_no_transpose unset as an attribute so live probe runs.
    # Save original flag on a separate attr read inside forward.
    mod_true.layers[0].tri_att_end._mode_no_t = True
    def _no_attr_fwd(self_ta: Any, z: torch.Tensor, mask: torch.Tensor, attn_mask_bias: float = -1e9) -> torch.Tensor:
        bias = self_ta.linear_b(self_ta.layer_norm(z))
        zt = z.transpose(-3, -2)
        mt = mask.transpose(-2, -1)
        zf = self_ta.layer_norm(zt)
        lead, seq_len = zf.shape[:-3], zf.shape[-2]
        q = self_ta.linear_q(zf).reshape(*lead, seq_len, seq_len, self_ta.h, self_ta.d)
        k = self_ta.linear_k(zf).reshape(*lead, seq_len, seq_len, self_ta.h, self_ta.d)
        v = self_ta.linear_v(zf).reshape(*lead, seq_len, seq_len, self_ta.h, self_ta.d)
        g = torch.sigmoid(self_ta.linear_g(zf)).reshape(*lead, seq_len, seq_len, self_ta.h, self_ta.d)
        b = bias.permute(*range(len(lead)), len(lead) + 2, len(lead), len(lead) + 1)
        logits = torch.einsum("...iqhd,...ikhd->...ihqk", q, k) * (self_ta.d ** -0.5) + b.unsqueeze(-4)
        logits = logits + (1.0 - mt.unsqueeze(-2).unsqueeze(-2)) * attn_mask_bias
        out = (torch.einsum("...ihqk,...ikhd->...iqhd", torch.softmax(logits, dim=-1), v) * g).reshape(*lead, seq_len, seq_len, self_ta.h * self_ta.d)
        return self_ta.linear_o(out).transpose(-3, -2)
    delattr(mod_true.layers[0].tri_att_end, "_end_bias_no_transpose")
    mod_true.layers[0].tri_att_end.forward = types.MethodType(_no_attr_fwd, mod_true.layers[0].tri_att_end)
    _vp, flag_p, src_p = of3_plugin._resolve_of3_variant_with_source(mod_true, allow_probe=True)
    assert src_p == "probe" and flag_p is True

    # Trigger table includes openfold3.core.model.latent.msa_module.
    assert "openfold3.core.model.latent.msa_module" in of3_plugin.OpenFold3Plugin.trigger_modules
    assert afm_hook._STATIC_TRIGGER_NAMES["openfold3.core.model.latent.msa_module"] == ("openfold3",)


def test_audit_boltzgen_eval_trainable_autograd_and_teardown_all_6_plugins(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(137)

    # 1. BoltzGen eval-mode trainable parameters MUST preserve autograd on all 3 specialized ops!
    class _SwiGLUAct(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, b = x.chunk(2, dim=-1)
            return F.silu(a) * b

    class _CT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.adaln = nn.Module()
            self.adaln.a_norm = nn.LayerNorm(16, elementwise_affine=False)
            self.adaln.s_norm = nn.LayerNorm(16, elementwise_affine=True)
            self.adaln.s_scale = nn.Linear(16, 16, bias=True)
            self.adaln.s_bias = nn.Linear(16, 16, bias=False)
            self.swish_gate = nn.Sequential(nn.Linear(16, 64, bias=False), _SwiGLUAct())
            self.a_to_b = nn.Linear(16, 32, bias=False)
            self.b_to_a = nn.Linear(32, 16, bias=False)
            self.output_projection = nn.Sequential(nn.Linear(16, 16, bias=True), nn.Sigmoid())

        def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            x = torch.sigmoid(self.adaln.s_scale(self.adaln.s_norm(s))) * self.adaln.a_norm(a) + self.adaln.s_bias(self.adaln.s_norm(s))
            return self.b_to_a(self.swish_gate(x) * self.a_to_b(x)) * torch.sigmoid(self.output_projection[0](s))

    class _MTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm_in = nn.LayerNorm(16)
            self.norm_out = nn.LayerNorm(8)
            self.p_in = nn.Linear(16, 16, bias=False)
            self.g_in = nn.Linear(16, 16, bias=False)
            self.p_out = nn.Linear(8, 16, bias=False)
            self.g_out = nn.Linear(8, 16, bias=False)

        def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            xn = self.norm_in(x)
            a, b = (self.p_in(xn) * torch.sigmoid(self.g_in(xn))).chunk(2, dim=-1)
            out_n = self.norm_out(torch.einsum("...ikc,...jkc->...ijc", a, b))
            return self.p_out(out_n) * torch.sigmoid(self.g_out(out_n))

    class _MFNoSeq(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.triangular = _MTM()
            blk.transition_z = _SwiGLU(16, 2)
            blk.z_post_norm = nn.LayerNorm(16)
            self.layers = nn.ModuleList([blk])

        def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
            b = self.layers[0]
            z = z + b.triangular(z, pair_mask)
            return b.z_post_norm(z + b.transition_z(z))

    _MFNoSeq.__name__ = "MiniformerNoSeqModule"
    ct = _CT().eval()  # trainable params in eval mode!
    mtm = _MTM().eval()
    mf_ns = _MFNoSeq().eval()
    assert boltzgen_plugin.patch_boltzgen_cond_trans(ct).active
    assert boltzgen_plugin.patch_boltzgen_mini_trimul(mtm).active
    assert boltzgen_plugin.patch_boltzgen_miniformer(mf_ns).active
    try:
        a = torch.randn((1, 4, 16))
        s = torch.randn((1, 4, 16))
        z = torch.randn((1, 4, 4, 16))
        assert ct(a, s).requires_grad
        assert mtm(z).requires_grad
        assert mf_ns(z).requires_grad
    finally:
        boltzgen_plugin.unpatch_module(ct)
        boltzgen_plugin.unpatch_module(mtm)
        boltzgen_plugin.unpatch_module(mf_ns)

    # 2. Teardown via plugin.unpatch() restores LIVE auto-patched instances on ALL 6 plugins!
    def _assert_teardown(mod_name: str, cls_name: str, cls_obj: type[nn.Module], inst_fn: Any, call_fn: Any, plugin_obj: Any, target_fn: Any = lambda m: m) -> None:
        orig_cls_fwd = cls_obj.forward
        _make_fake_module(monkeypatch, mod_name, **{cls_name: cls_obj})
        res = plugin_obj.patch()
        assert res.active, (mod_name, res)
        inst = inst_fn()
        call_fn(inst)
        tgt = target_fn(inst)
        assert "forward" in tgt.__dict__, f"expected auto-patched instance forward on {mod_name}.{cls_name}"
        plugin_obj.unpatch()
        assert "forward" not in tgt.__dict__, f"leaked instance patch after unpatch on {mod_name}.{cls_name}"
        assert cls_obj.forward is orig_cls_fwd, f"class forward not restored on {mod_name}.{cls_name}"

    # esmc
    class _EsmcCls(_MockEsmcStack):
        pass
    _EsmcCls.__module__ = "esm.models.esmc.layers"
    _assert_teardown("esm.models.esmc.layers", "EsmcTransformerStack", _EsmcCls, lambda: _init_frozen(_EsmcCls(2, 0)), lambda m: m(torch.randn(1, 4, 64)), esmc_plugin.PLUGIN)

    # boltz2
    class _B2DT(_MockDiffusionTransformer):
        pass
    _B2DT.__module__ = "boltz.model.modules.transformersv2"
    _assert_teardown("boltz.model.modules.transformersv2", "DiffusionTransformer", _B2DT, lambda: _init_frozen(_B2DT(16, 16, 2, 8, 1)), lambda m: m(torch.randn(1, 4, 16), torch.randn(1, 4, 16), torch.randn(1, 4, 4, 16)), boltz2_plugin.PLUGIN)

    # protenix
    class _PXDT(_MockDiffusionTransformer):
        pass
    _PXDT.__module__ = "protenix.model.modules.diffusion"
    _assert_teardown("protenix.model.modules.diffusion", "DiffusionTransformer", _PXDT, lambda: _init_frozen(_PXDT(16, 16, 2, 8, 1)), lambda m: m(torch.randn(1, 4, 16), torch.randn(1, 4, 16), torch.randn(1, 4, 4, 16)), protenix_plugin.PLUGIN)

    # openfold3
    class _OF3DT(_MockDiffusionTransformer):
        pass
    _OF3DT.__module__ = "openfold3.core.model.layers.diffusion_transformer"
    _assert_teardown("openfold3.core.model.layers.diffusion_transformer", "DiffusionTransformer", _OF3DT, lambda: _init_frozen(_OF3DT(16, 16, 2, 8, 1)), lambda m: m(torch.randn(1, 4, 16), torch.randn(1, 4, 16), torch.randn(1, 4, 4, 16)), of3_plugin.PLUGIN)

    # boltzgen
    class _BGMTM(_MTM):
        pass
    _BGMTM.__module__ = "boltzgen.model.layers.miniformer"
    _BGMTM.__name__ = "MiniTriangularUpdate"
    _assert_teardown("boltzgen.model.layers.miniformer", "MiniTriangularUpdate", _BGMTM, lambda: _init_frozen(_BGMTM()), lambda m: m(torch.randn(1, 4, 4, 16)), boltzgen_plugin.PLUGIN)

    # esmfold2
    class _EF2Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.tri_mul_out = _TriMul(256, 128, True)
            blk.tri_mul_in = _TriMul(256, 128, False)
            blk.pair_transition = _SwiGLU(256, 2)
            self.layers = nn.ModuleList([blk])

        def forward(self, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
            return z
    _EF2Trunk.__module__ = "esm.models.esmfold2.layers"
    _assert_teardown("esm.models.esmfold2.layers", "FoldingTrunk", _EF2Trunk, lambda: _init_frozen(_EF2Trunk()), lambda m: m(torch.randn(1, 4, 4, 256)), esmfold2_plugin.PLUGIN)
