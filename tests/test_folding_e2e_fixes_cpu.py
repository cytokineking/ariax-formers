# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU regression tests for real-world E2E folding plugin & convert fixes:
  1. P0-BOLTZ2-MSA: real boltz==2.2.1 MSAModule PWA ``proj_m`` + nested ``pairformer_layer`` + dict feats.
  2. P0-BOLTZ2-ACC: real boltz==2.2.1 PairformerModule FP32 ``s`` return dtype + ``AFM_BOLTZ2_FP32_SEQ=1``.
  3. P1-PROTENIX-DIFFUSION: ``protenix.model.modules.transformer.DiffusionTransformer`` detection,
     ``SINGLE_Q_BIAS`` parity, ``c_a != c_s`` & ``cross_attention_mode=True`` rejection.
  4. P1-BOLTZGEN: real ``boltzgen.model.layers.triangular.MiniTriangularUpdate`` hook,
     ``AFM_BOLTZGEN_COND_TRANS_CAST_FP32`` opt-in default-off guard, double-gated DT fail-open.
  5. P1-OPENDDE-CONVERT & PROMERA2: OpenDDE dict-MSA (``OPM_AFTER_PWA``, ``mask=None``, returns ``z``),
     template ``pairformer_stack`` (``s=None``, 3D ``z``, returns ``(None, z)``),
     ``structural_token_refiner`` fail-open on non-None ``extra_attn_bias``,
     OpenDDE ``DiffusionTransformer`` rejection reasons, and ProMera-2 trunk/MSA/Diffusion handling.
"""
from __future__ import annotations

import copy
import importlib
import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import boltzgen as boltzgen_plugin
from ariax_formers.plugins import protenix as protenix_plugin
afm_convert = importlib.import_module("ariax_formers.torch.convert")
from ariax_formers.torch.ops import OpFlag
from ariax_formers.torch.weight_cache import TorchWeightSlabCache


def _init_frozen(mod: nn.Module, seed: int = 19) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "bias" in name:
                p.zero_()
            elif "norm" in name or "ln" in name:
                p.fill_(1.0)
            else:
                p.copy_(torch.randn(p.shape, generator=g) * (0.2 / max(1.0, p.shape[-1] ** 0.5)))
            p.requires_grad_(False)
    return mod.eval()


def _make_fake_module(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: Any) -> types.ModuleType:
    parts = name.split(".")
    for i in range(1, len(parts)):
        pkg = ".".join(parts[:i])
        if pkg not in sys.modules:
            monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


class _SwiGLUFused(nn.Module):
    def __init__(self, dim: int, mult: int = 2) -> None:
        super().__init__()
        h = dim * mult
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 2 * h, bias=False)
        self.fc2 = nn.Linear(h, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        a, b = self.fc1(xn).chunk(2, dim=-1)
        return self.fc2(F.silu(a) * b)


class _BoltzTriMul(nn.Module):
    def __init__(self, c_z: int, c_mid: int, outgoing: bool) -> None:
        super().__init__()
        self.outgoing = outgoing
        self.norm_in = nn.LayerNorm(c_z)
        self.norm_out = nn.LayerNorm(c_mid)
        self.p_in = nn.Linear(c_z, 2 * c_mid, bias=False)
        self.g_in = nn.Linear(c_z, 2 * c_mid, bias=False)
        self.p_out = nn.Linear(c_mid, c_z, bias=False)
        self.g_out = nn.Linear(c_mid, c_z, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        xn = self.norm_in(x)
        a, b = (self.p_in(xn) * torch.sigmoid(self.g_in(xn))).chunk(2, dim=-1)
        if mask is not None:
            m = mask.unsqueeze(-1).to(xn.dtype)
            a = a * m
            b = b * m
        if self.outgoing:
            z = torch.einsum("...ikc,...jkc->...ijc", a, b)
        else:
            z = torch.einsum("...kic,...kjc->...ijc", a, b)
        return self.p_out(self.norm_out(z)) * torch.sigmoid(self.g_out(xn))


class _BoltzTriAttn(nn.Module):
    def __init__(self, c_z: int, h: int, d: int, ending: bool) -> None:
        super().__init__()
        self.ending = ending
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

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.ending:
            x = x.transpose(-3, -2)
            mask = mask.transpose(-2, -1) if mask is not None else None
        xn = self.layer_norm(x)
        q = self.mha.linear_q(xn).reshape(*xn.shape[:-1], self.h, self.d)
        k = self.mha.linear_k(xn).reshape(*xn.shape[:-1], self.h, self.d)
        v = self.mha.linear_v(xn).reshape(*xn.shape[:-1], self.h, self.d)
        g = torch.sigmoid(self.mha.linear_g(xn)).reshape(*xn.shape[:-1], self.h, self.d)
        b = self.linear(xn)
        logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.d ** -0.5)
        logits = logits + b.movedim(-1, -3).unsqueeze(-4)
        if mask is not None:
            logits = logits + (1.0 - mask.unsqueeze(-2).unsqueeze(-2)) * (-1e6)
        attn = torch.softmax(logits, dim=-1)
        out = (torch.einsum("...hij,...jhd->...ihd", attn, v) * g).reshape(*xn.shape[:-1], self.h * self.d)
        out = self.mha.linear_o(out)
        if self.ending:
            out = out.transpose(-3, -2)
        return out


# ---------------------------------------------------------------------------
# 1. P0-BOLTZ2-MSA: real boltz==2.2.1 proj_m + pairformer_layer + dict feats
# ---------------------------------------------------------------------------


class _Boltz2RealPWA(nn.Module):
    """Exact boltz==2.2.1 PairWeightedAveraging using self.proj_m (NOT proj_v)."""

    def __init__(self, c_m: int, c_z: int, h: int, d: int) -> None:
        super().__init__()
        self.h, self.d = h, d
        self.norm_m = nn.LayerNorm(c_m)
        self.norm_z = nn.LayerNorm(c_z)
        self.proj_m = nn.Linear(c_m, h * d, bias=False)
        self.proj_g = nn.Linear(c_m, h * d, bias=False)
        self.proj_z = nn.Linear(c_z, h, bias=False)
        self.proj_o = nn.Linear(h * d, c_m, bias=False)

    def forward(self, m: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mn = self.norm_m(m)
        v = self.proj_m(mn).reshape(*mn.shape[:-1], self.h, self.d)
        g = torch.sigmoid(self.proj_g(mn)).reshape(*mn.shape[:-1], self.h, self.d)
        b = self.proj_z(self.norm_z(z)).movedim(-1, -3)
        b = b + (1.0 - mask.unsqueeze(-3)) * (-1e6)
        w = torch.softmax(b, dim=-1)
        wv = torch.einsum("...hij,...mjhd->...mihd", w, v)
        return self.proj_o((g * wv).reshape(*mn.shape[:-1], self.h * self.d))


class _Boltz2RealOPM(nn.Module):
    def __init__(self, c_m: int, c_z: int, c_opm: int) -> None:
        super().__init__()
        self.c_opm = c_opm
        self.norm = nn.LayerNorm(c_m)
        self.proj_a = nn.Linear(c_m, c_opm, bias=False)
        self.proj_b = nn.Linear(c_m, c_opm, bias=False)
        self.proj_o = nn.Linear(c_opm * c_opm, c_z, bias=True)

    def forward(self, m: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mn = self.norm(m)
        mm = mask.unsqueeze(-1)
        a = self.proj_a(mn) * mm
        b = self.proj_b(mn) * mm
        outer = torch.einsum("...mia,...mjb->...ijab", a, b).reshape(*m.shape[:-3], m.shape[-2], m.shape[-2], self.c_opm * self.c_opm)
        denom = torch.einsum("...mi,...mj->...ij", mask, mask).clamp(min=1.0).unsqueeze(-1)
        return self.proj_o(outer / denom)


def test_boltz2_real_msa_proj_m_detection_patch_and_convert(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(101)

    class _PairformerNoSeqLayer(nn.Module):
        def __init__(self, c_z: int, h_tri: int, d_tri: int) -> None:
            super().__init__()
            self.tri_mul_out = _BoltzTriMul(c_z, c_z, True)
            self.tri_mul_in = _BoltzTriMul(c_z, c_z, False)
            self.tri_att_start = _BoltzTriAttn(c_z, h_tri, d_tri, False)
            self.tri_att_end = _BoltzTriAttn(c_z, h_tri, d_tri, True)
            self.transition_z = _SwiGLUFused(c_z, 2)

        def forward(self, z: torch.Tensor, pm: torch.Tensor) -> torch.Tensor:
            z = z + self.tri_mul_out(z, pm)
            z = z + self.tri_mul_in(z, pm)
            z = z + self.tri_att_start(z, pm)
            z = z + self.tri_att_end(z, pm)
            return z + self.transition_z(z)

    class _MSALayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pair_weighted_averaging = _Boltz2RealPWA(16, 16, 2, 8)
            self.msa_transition = _SwiGLUFused(16, 2)
            self.outer_product_mean = _Boltz2RealOPM(16, 16, 4)
            self.pairformer_layer = _PairformerNoSeqLayer(16, 2, 8)

        def forward(self, m: torch.Tensor, z: torch.Tensor, mm: torch.Tensor, pm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            m = m + self.pair_weighted_averaging(m, z, pm)
            m = m + self.msa_transition(m)
            z = z + self.outer_product_mean(m, mm)
            z = self.pairformer_layer(z, pm)
            return m, z

    class _RealBoltz2MSA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.msa_proj = nn.Linear(7, 16, bias=False)
            self.s_proj = nn.Linear(12, 16, bias=False)
            self.use_paired_feature = True
            self.subsample_msa = False
            self.layers = nn.ModuleList([_MSALayer(), _MSALayer()])

        def forward(self, z: torch.Tensor, emb: torch.Tensor, feats: dict[str, torch.Tensor], use_kernels: bool = False) -> torch.Tensor:
            del use_kernels
            oh = F.one_hot(feats["msa"].long(), num_classes=4).float()
            x = torch.cat(
                [oh, feats["has_deletion"].unsqueeze(-1), feats["deletion_value"].unsqueeze(-1), feats["msa_paired"].unsqueeze(-1)],
                dim=-1,
            )
            m = self.msa_proj(x) + self.s_proj(emb).unsqueeze(-3)
            mm = feats["msa_mask"].float()
            tp = feats["token_pad_mask"].float()
            pm = tp.unsqueeze(-1) * tp.unsqueeze(-2)
            for blk in self.layers:
                m, z = blk(m, z, mm, pm)
            return z

    _RealBoltz2MSA.__module__ = "boltz.model.modules.trunkv2"
    mod = _init_frozen(_RealBoltz2MSA(), seed=7)
    assert hasattr(mod.layers[0].pair_weighted_averaging, "proj_m")
    assert not hasattr(mod.layers[0].pair_weighted_averaging, "proj_v")

    spec = boltz2_plugin.detect_boltz2_module(mod)
    assert spec is not None and spec.kind == "msa"
    assert spec.h_msa == 2 and spec.d_msa == 8
    assert bool(spec.op_flags & int(OpFlag.MSA_OPM_AFTER_PWA))
    assert bool(spec.op_flags & int(OpFlag.OPM_BIAS_AFTER_MEAN))

    z = torch.randn(1, 5, 5, 16) * 0.2
    emb = torch.randn(1, 5, 12) * 0.2
    feats = {
        "msa": torch.randint(0, 4, (1, 3, 5)),
        "has_deletion": torch.zeros(1, 3, 5),
        "deletion_value": torch.zeros(1, 3, 5),
        "msa_paired": torch.zeros(1, 3, 5),
        "msa_mask": torch.ones(1, 3, 5),
        "token_pad_mask": torch.ones(1, 5),
    }
    ref_z = mod(z, emb, feats)

    hits = {"n": 0}
    orig_op = torch.ops.ariax_formers.msa_module_fwd
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "msa_module_fwd",
        lambda *a: (hits.__setitem__("n", hits["n"] + 1), orig_op(*a))[1],
    )
    assert boltz2_plugin.patch_module(mod, cache=TorchWeightSlabCache()).active
    try:
        got_z = mod(z, emb, feats, use_kernels=False)
        assert hits["n"] == 1
        assert torch.allclose(got_z, ref_z, atol=1e-4, rtol=1e-4)
    finally:
        boltz2_plugin.unpatch_module(mod)


# ---------------------------------------------------------------------------
# 2. P0-BOLTZ2-ACC: FP32 s return dtype + AFM_BOLTZ2_FP32_SEQ=1
# ---------------------------------------------------------------------------


def test_boltz2_pairformer_fp32_seq_return_dtype_and_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(102)

    class _B2APB(nn.Module):
        def __init__(self, c_s: int, c_z: int, h: int, d: int) -> None:
            super().__init__()
            self.h, self.d = h, d
            self.proj_q = nn.Linear(c_s, h * d, bias=True)
            self.proj_k = nn.Linear(c_s, h * d, bias=False)
            self.proj_v = nn.Linear(c_s, h * d, bias=False)
            self.proj_g = nn.Linear(c_s, h * d, bias=False)
            self.proj_o = nn.Linear(h * d, c_s, bias=False)
            self.proj_z = nn.Sequential(nn.LayerNorm(c_z), nn.Linear(c_z, h, bias=False))

        def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor, k_in: torch.Tensor) -> torch.Tensor:
            q = self.proj_q(s).reshape(*s.shape[:-1], self.h, self.d)
            k = self.proj_k(k_in).reshape(*k_in.shape[:-1], self.h, self.d)
            v = self.proj_v(k_in).reshape(*k_in.shape[:-1], self.h, self.d)
            g = torch.sigmoid(self.proj_g(s)).reshape(*s.shape[:-1], self.h, self.d)
            b = self.proj_z(z).movedim(-1, -3)
            logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.d ** -0.5) + b
            logits = logits + (1.0 - mask.unsqueeze(-2).unsqueeze(-2)) * (-1e6)
            out = (torch.einsum("...hij,...jhd->...ihd", torch.softmax(logits, dim=-1), v) * g).reshape(*s.shape[:-1], self.h * self.d)
            return self.proj_o(out)

    class _B2PFLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tri_mul_out = _BoltzTriMul(16, 16, True)
            self.tri_mul_in = _BoltzTriMul(16, 16, False)
            self.tri_att_start = _BoltzTriAttn(16, 2, 8, False)
            self.tri_att_end = _BoltzTriAttn(16, 2, 8, True)
            self.transition_z = _SwiGLUFused(16, 2)
            self.pre_norm_s = nn.LayerNorm(16)
            self.attention = _B2APB(16, 16, 2, 8)
            self.transition_s = _SwiGLUFused(16, 2)
            self.s_post_norm = nn.Identity()

        def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor, pair_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = z + self.tri_mul_out(z, pair_mask)
            z = z + self.tri_mul_in(z, pair_mask)
            z = z + self.tri_att_start(z, pair_mask)
            z = z + self.tri_att_end(z, pair_mask)
            z = z + self.transition_z(z)
            with torch.autocast(device_type=z.device.type, enabled=False):
                sn = self.pre_norm_s(s.float())
                s = s.float() + self.attention(s=sn, z=z.float(), mask=mask.float(), k_in=sn)
                s = s + self.transition_s(s)
                s = self.s_post_norm(s)
            return s, z

    class _RealBoltz2PF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_B2PFLayer(), _B2PFLayer()])

        def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor, pair_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            for blk in self.layers:
                s, z = blk(s, z, mask, pair_mask)
            return s, z

    _RealBoltz2PF.__module__ = "boltz.model.layers.pairformer"
    mod = _init_frozen(_RealBoltz2PF(), seed=11)
    s_bf16 = (torch.randn(1, 5, 16) * 0.2).to(torch.bfloat16)
    z_bf16 = (torch.randn(1, 5, 5, 16) * 0.2).to(torch.bfloat16)
    sm = torch.ones(1, 5)
    pm = torch.ones(1, 5, 5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ref_s, ref_z = mod(s_bf16, z_bf16, sm, pm)
    assert ref_s.dtype == torch.float32 and ref_z.dtype == torch.bfloat16

    # Default mode (AFM_BOLTZ2_FP32_SEQ=0): returns s in FP32 matching upstream, passes AFM_VERIFY=1!
    monkeypatch.setenv("AFM_BOLTZ2_FP32_SEQ", "0")
    monkeypatch.setenv("AFM_VERIFY", "1")
    cache0 = TorchWeightSlabCache()
    assert boltz2_plugin.patch_module(mod, cache=cache0).active
    try:
        reset_dispatch_stats()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            got_s0, got_z0 = mod(s_bf16, z_bf16, sm, pm)
        assert got_s0.dtype == torch.float32
        assert got_z0.dtype == torch.bfloat16
        assert get_dispatch_stats()["total_dispatches"] == 1
        assert get_dispatch_stats()["total_declines"] == 0
    finally:
        boltz2_plugin.unpatch_module(mod)

    # Exact FP32 sequence mode (AFM_BOLTZ2_FP32_SEQ=1): runs 1-block pair_only_fwd per block + FP32 seq stack.
    monkeypatch.setenv("AFM_BOLTZ2_FP32_SEQ", "1")
    po_hits = {"n": 0}
    orig_po = torch.ops.ariax_formers.pair_only_fwd
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "pair_only_fwd",
        lambda *a: (po_hits.__setitem__("n", po_hits["n"] + 1), orig_po(*a))[1],
    )
    cache1 = TorchWeightSlabCache()
    assert boltz2_plugin.patch_module(mod, cache=cache1).active
    try:
        s_f32 = s_bf16.float()
        z_f32 = z_bf16.float()
        boltz2_plugin.unpatch_module(mod)
        ref_sf, ref_zf = mod(s_f32, z_f32, sm, pm)
        assert boltz2_plugin.patch_module(mod, cache=cache1).active
        got_s1, got_z1 = mod(s_f32, z_f32, sm, pm)
        assert po_hits["n"] == 2  # 2 blocks
        assert got_s1.dtype == torch.float32 and got_z1.dtype == torch.float32
        assert torch.allclose(got_s1, ref_sf, atol=1e-4, rtol=1e-4)
        assert torch.allclose(got_z1, ref_zf, atol=1e-4, rtol=1e-4)
        st1 = cache1.stats()
        assert st1["misses"] == 2 and st1["hits"] == 0
        # 2nd call reuses per-block slabs cleanly.
        got_s2, got_z2 = mod(s_f32, z_f32, sm, pm)
        assert po_hits["n"] == 4
        st2 = cache1.stats()
        assert st2["misses"] == 2 and st2["hits"] == 2
        assert torch.allclose(got_s2, ref_sf, atol=1e-4, rtol=1e-4)
        # Also verify BF16 input returns FP32 s and BF16 z!
        with torch.autocast("cpu", dtype=torch.bfloat16):
            got_sb, got_zb = mod(s_bf16, z_bf16, sm, pm)
        assert got_sb.dtype == torch.float32 and got_zb.dtype == torch.bfloat16
    finally:
        boltz2_plugin.unpatch_module(mod)


# ---------------------------------------------------------------------------
# 3. P1-PROTENIX-DIFFUSION: real protenix.model.modules.transformer layout
# ---------------------------------------------------------------------------


class _PxAdaptiveLayerNorm(nn.Module):
    def __init__(self, c_a: int, c_s: int) -> None:
        super().__init__()
        self.layernorm_a = nn.LayerNorm(c_a, elementwise_affine=False)
        self.layernorm_s = nn.LayerNorm(c_s, bias=False)
        self.linear_s = nn.Linear(c_s, c_a, bias=True)
        self.linear_nobias_s = nn.Linear(c_s, c_a, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a = self.layernorm_a(a)
        s = self.layernorm_s(s)
        return torch.sigmoid(self.linear_s(s)) * a + self.linear_nobias_s(s)


class _PxAttention(nn.Module):
    def __init__(self, c_a: int, n_heads: int) -> None:
        super().__init__()
        self.num_heads = n_heads
        self.c_hidden = c_a // n_heads
        self.linear_q = nn.Linear(c_a, c_a, bias=True)
        self.linear_k = nn.Linear(c_a, c_a, bias=False)
        self.linear_v = nn.Linear(c_a, c_a, bias=False)
        self.linear_g = nn.Linear(c_a, c_a, bias=False)
        self.linear_o = nn.Linear(c_a, c_a, bias=False)

    def forward(self, q_x: torch.Tensor, kv_x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        lead, n, _ = q_x.shape[:-2], q_x.shape[-2], q_x.shape[-1]
        q = self.linear_q(q_x).reshape(*lead, n, self.num_heads, self.c_hidden)
        k = self.linear_k(kv_x).reshape(*lead, n, self.num_heads, self.c_hidden)
        v = self.linear_v(kv_x).reshape(*lead, n, self.num_heads, self.c_hidden)
        g = torch.sigmoid(self.linear_g(q_x)).reshape(*lead, n, self.num_heads, self.c_hidden)
        logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.c_hidden ** -0.5) + bias
        out = (torch.einsum("...hij,...jhd->...ihd", torch.softmax(logits, dim=-1), v) * g).reshape(*lead, n, self.num_heads * self.c_hidden)
        return self.linear_o(out)


class _PxAPB(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, n_heads: int, cross_attention_mode: bool = False) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.cross_attention_mode = cross_attention_mode
        self.layernorm_a = _PxAdaptiveLayerNorm(c_a, c_s)
        self.attention = _PxAttention(c_a, n_heads)
        self.layernorm_z = nn.LayerNorm(c_z, bias=False)
        self.linear_nobias_z = nn.Linear(c_z, n_heads, bias=False)
        self.linear_a_last = nn.Linear(c_s, c_a, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        a = self.layernorm_a(a, s)
        bias = self.linear_nobias_z(self.layernorm_z(z)).movedim(-1, -3)
        a = self.attention(a, a, bias)
        return torch.sigmoid(self.linear_a_last(s)) * a


class _PxCondTrans(nn.Module):
    def __init__(self, c_a: int, c_s: int, n: int = 2) -> None:
        super().__init__()
        self.adaln = _PxAdaptiveLayerNorm(c_a, c_s)
        self.linear_nobias_a1 = nn.Linear(c_a, n * c_a, bias=False)
        self.linear_nobias_a2 = nn.Linear(c_a, n * c_a, bias=False)
        self.linear_nobias_b = nn.Linear(n * c_a, c_a, bias=False)
        self.linear_s = nn.Linear(c_s, c_a, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a = self.adaln(a, s)
        b = F.silu(self.linear_nobias_a1(a)) * self.linear_nobias_a2(a)
        return torch.sigmoid(self.linear_s(s)) * self.linear_nobias_b(b)


class _PxDiffBlock(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_z: int, n_heads: int, cross_attention_mode: bool = False) -> None:
        super().__init__()
        self.attention_pair_bias = _PxAPB(c_a, c_s, c_z, n_heads, cross_attention_mode=cross_attention_mode)
        self.conditioned_transition_block = _PxCondTrans(c_a, c_s, n=2)

    def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        a = a + self.attention_pair_bias(a, s, z)
        return a + self.conditioned_transition_block(a, s)


class _PxDiffTransformer(nn.Module):
    def __init__(self, c_a: int = 16, c_s: int = 16, c_z: int = 16, n_heads: int = 2, n_blocks: int = 2, cross_attention_mode: bool = False) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_PxDiffBlock(c_a, c_s, c_z, n_heads, cross_attention_mode=cross_attention_mode) for _ in range(n_blocks)])

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        n_queries: int | None = None,
        n_keys: int | None = None,
        inplace_safe: bool = False,
        chunk_size: int | None = None,
        enable_efficient_fusion: bool = False,
    ) -> torch.Tensor:
        del n_queries, n_keys, inplace_safe, chunk_size, enable_efficient_fusion
        for blk in self.blocks:
            a = blk(a, s, z)
        return a


def test_protenix_transformer_diffusion_detection_qbias_parity_and_rejections(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(103)
    DT = type("DiffusionTransformer", (_PxDiffTransformer,), {"__module__": "protenix.model.modules.transformer"})
    _make_fake_module(monkeypatch, "protenix.model.modules.transformer", DiffusionTransformer=DT)
    assert protenix_plugin.patch_protenix().active
    try:
        dt = _init_frozen(DT(c_a=16, c_s=16, c_z=16, n_heads=2, n_blocks=2), seed=23)
        # Set NONZERO q.bias to prove SINGLE_Q_BIAS is wired and NOT silently dropped!
        with torch.no_grad():
            for blk in dt.blocks:
                blk.attention_pair_bias.attention.linear_q.bias.fill_(0.5)
        spec = boltz2_plugin.detect_diffusion_transformer_module(dt, attn_mask_bias=-1e9)
        assert spec is not None and spec.has_q_bias is True and spec.has_go_bias is False

        a = torch.randn(1, 5, 16) * 0.2
        s = torch.randn(1, 5, 16) * 0.2
        z = torch.randn(1, 5, 5, 16) * 0.2
        ref = DT.forward.__wrapped__(dt, a, s, z)

        seen_flags: list[int] = []
        orig_dt = torch.ops.ariax_formers.diff_transformer_fwd
        monkeypatch.setattr(
            torch.ops.ariax_formers,
            "diff_transformer_fwd",
            lambda *args: (seen_flags.append(int(args[7])), orig_dt(*args))[1],
        )
        got = dt(a, s, z, n_queries=None, n_keys=None, enable_efficient_fusion=True)
        assert len(seen_flags) == 1
        assert bool(seen_flags[0] & int(OpFlag.SINGLE_Q_BIAS))
        assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)

        # Wave 11: c_a != c_s asymmetric AdaLN is now accepted by detector (rejected here only for c_s=16 < min native).
        dt_asym = _init_frozen(DT(c_a=16, c_s=8, c_z=16, n_heads=2, n_blocks=1))
        spec_asym = boltz2_plugin.detect_diffusion_transformer_module(dt_asym)
        assert spec_asym is not None and spec_asym.c_s == 16 and spec_asym.c_s_cond == 8
        rep_asym = afm_convert.convert(dt_asym, verify=True, cache=TorchWeightSlabCache())
        assert not any(d.reason == "diffusion_adaln_dim_mismatch" for d in rep_asym.rejected)
        assert any(d.reason == "unsupported_c_s_16" for d in rep_asym.rejected)
        # Supported native C_s=128, c_a=128, c_s_cond=64 converts end-to-end!
        dt_asym_ok = _init_frozen(DT(c_a=128, c_s=64, c_z=64, n_heads=4, n_blocks=1))
        rep_asym_ok = afm_convert.convert(dt_asym_ok, verify=True, cache=TorchWeightSlabCache())
        assert rep_asym_ok.total_converted == 1
        afm_convert.unconvert(dt_asym_ok)

        # cross_attention_mode=True must reject cleanly.
        dt_xattn = _init_frozen(DT(c_a=16, c_s=16, c_z=16, n_heads=2, n_blocks=1, cross_attention_mode=True))
        assert boltz2_plugin.detect_diffusion_transformer_module(dt_xattn) is None
        rep_xattn = afm_convert.convert(dt_xattn, verify=True, cache=TorchWeightSlabCache())
        assert rep_xattn.total_converted == 0
        assert any(d.reason == "diffusion_cross_attention_unsupported" for d in rep_xattn.rejected)

        # Nonzero ln_s.bias must reject cleanly in detect_diffusion_transformer_module.
        dt_lnb = _init_frozen(DT(c_a=16, c_s=16, c_z=16, n_heads=2, n_blocks=1))
        dt_lnb.blocks[0].attention_pair_bias.layernorm_a.layernorm_s = nn.LayerNorm(16, bias=True)
        with torch.no_grad():
            dt_lnb.blocks[0].attention_pair_bias.layernorm_a.layernorm_s.bias.fill_(0.25)
        assert boltz2_plugin.detect_diffusion_transformer_module(dt_lnb) is None
    finally:
        protenix_plugin.unpatch_protenix()


# ---------------------------------------------------------------------------
# 4. P1-BOLTZGEN: real boltzgen.model.layers.triangular + opt-in FP32 guard
# ---------------------------------------------------------------------------


def test_boltzgen_triangular_hook_and_cond_trans_fp32_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(104)

    class _MiniTriangularUpdate(nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.norm_in = nn.LayerNorm(dim)
            self.p_in = nn.Linear(dim, dim, bias=False)
            self.g_in = nn.Linear(dim, dim, bias=False)
            self.norm_out = nn.LayerNorm(dim // 2)
            self.p_out = nn.Linear(dim // 2, dim, bias=False)
            self.g_out = nn.Linear(dim // 2, dim, bias=False)

        def forward(self, x: torch.Tensor, mask: torch.Tensor, *, use_kernels: bool = False) -> torch.Tensor:
            del use_kernels
            xn = self.norm_in(x)
            px = (self.p_in(xn) * torch.sigmoid(self.g_in(xn))) * mask.unsqueeze(-1)
            a1, b1, a2, b2 = px.chunk(4, dim=-1)
            y = self.norm_out(torch.cat((torch.einsum("bikd,bjkd->bijd", a1, b1), torch.einsum("bkid,bkjd->bijd", a2, b2)), dim=-1))
            return self.p_out(y) * torch.sigmoid(self.g_out(y))

    _MiniTriangularUpdate.__name__ = "MiniTriangularUpdate"
    _MiniTriangularUpdate.__module__ = "boltzgen.model.layers.triangular"
    _make_fake_module(monkeypatch, "boltzgen.model.layers.triangular", MiniTriangularUpdate=_MiniTriangularUpdate)

    class _DoubleGatedDT(nn.Module):
        def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            return a + s

    _DoubleGatedDT.__name__ = "DiffusionTransformer"
    _DoubleGatedDT.__module__ = "boltzgen.model.modules.transformers"
    _make_fake_module(monkeypatch, "boltzgen.model.modules.transformers", DiffusionTransformer=_DoubleGatedDT)

    res = boltzgen_plugin.patch_boltzgen()
    assert res.active
    assert "boltzgen.model.layers.triangular.MiniTriangularUpdate.forward" in res.patched_symbols
    try:
        mtm = _init_frozen(_MiniTriangularUpdate(16), seed=43)
        x = torch.randn(1, 5, 5, 16) * 0.2
        pm = torch.ones(1, 5, 5)
        ref = _MiniTriangularUpdate.forward.__wrapped__(mtm, x, pm)
        reset_dispatch_stats()
        got = mtm(x, pm, use_kernels=False)
        assert "forward" in mtm.__dict__
        assert get_dispatch_stats()["by_plugin"]["boltzgen"]["dispatches"].get("boltzgen_mini_trimul_fwd:cpu", 0) == 1
        assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)

        # Wave 11: FP32->BF16 cast helper defaults ON (aligned with bf16_denoiser_enabled());
        # explicit AFM_BOLTZGEN_COND_TRANS_CAST_FP32=0 or AFM_DIFF_STRICT_FP32=1 opts out.
        monkeypatch.delenv("AFM_BOLTZGEN_COND_TRANS_CAST_FP32", raising=False)
        monkeypatch.delenv("AFM_DIFF_STRICT_FP32", raising=False)
        assert boltzgen_plugin._boltzgen_cond_trans_cast_fp32_enabled() is True
        monkeypatch.setenv("AFM_DIFF_STRICT_FP32", "1")
        assert boltzgen_plugin._boltzgen_cond_trans_cast_fp32_enabled() is False
        monkeypatch.delenv("AFM_DIFF_STRICT_FP32", raising=False)
        monkeypatch.setenv("AFM_BOLTZGEN_COND_TRANS_CAST_FP32", "0")
        assert boltzgen_plugin._boltzgen_cond_trans_cast_fp32_enabled() is False
        monkeypatch.setenv("AFM_BOLTZGEN_COND_TRANS_CAST_FP32", "1")
        assert boltzgen_plugin._boltzgen_cond_trans_cast_fp32_enabled() is True

        # Double-gated DiffusionTransformer stays fail-open.
        dt = _DoubleGatedDT()
        t = torch.randn(1, 4, 8)
        assert torch.equal(dt(t, t), t + t)
        assert "forward" not in dt.__dict__
    finally:
        boltzgen_plugin.unpatch_boltzgen()


# ---------------------------------------------------------------------------
# 5. P1-OPENDDE-CONVERT & PROMERA2
# ---------------------------------------------------------------------------


class _OpenDDETransition(nn.Module):
    def __init__(self, c_in: int, n: int = 2) -> None:
        super().__init__()
        self.layernorm1 = nn.LayerNorm(c_in, bias=False)
        self.linear_no_bias_a = nn.Linear(c_in, c_in * n, bias=False)
        self.linear_no_bias_b = nn.Linear(c_in, c_in * n, bias=False)
        self.linear_no_bias = nn.Linear(c_in * n, c_in, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.layernorm1(x)
        return self.linear_no_bias(F.silu(self.linear_no_bias_a(xn)) * self.linear_no_bias_b(xn))


class _OpenDDETriMul(nn.Module):
    def __init__(self, c_z: int, c_hidden: int, outgoing: bool) -> None:
        super().__init__()
        self.outgoing = outgoing
        self.layer_norm_in = nn.LayerNorm(c_z, bias=False)
        self.layer_norm_out = nn.LayerNorm(c_hidden, bias=False)
        self.linear_a_p = nn.Linear(c_z, c_hidden, bias=False)
        self.linear_a_g = nn.Linear(c_z, c_hidden, bias=False)
        self.linear_b_p = nn.Linear(c_z, c_hidden, bias=False)
        self.linear_b_g = nn.Linear(c_z, c_hidden, bias=False)
        self.linear_z = nn.Linear(c_hidden, c_z, bias=False)
        self.linear_g = nn.Linear(c_z, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        zn = self.layer_norm_in(z)
        m = mask.unsqueeze(-1).to(zn.dtype)
        a = self.linear_a_p(zn) * torch.sigmoid(self.linear_a_g(zn)) * m
        b = self.linear_b_p(zn) * torch.sigmoid(self.linear_b_g(zn)) * m
        if self.outgoing:
            out = torch.einsum("...ikc,...jkc->...ijc", a, b)
        else:
            out = torch.einsum("...kic,...kjc->...ijc", a, b)
        return self.linear_z(self.layer_norm_out(out)) * torch.sigmoid(self.linear_g(zn))


class _OpenDDETriAttn(nn.Module):
    def __init__(self, c_z: int, h: int, d: int, ending: bool) -> None:
        super().__init__()
        self.ending = ending
        self.h, self.d = h, d
        self.layer_norm = nn.LayerNorm(c_z, bias=False)
        self.linear_b = nn.Linear(c_z, h, bias=False)
        self.mha = nn.Module()
        self.mha.linear_q = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_k = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_v = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_g = nn.Linear(c_z, h * d, bias=False)
        self.mha.linear_o = nn.Linear(h * d, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.ending:
            z = z.transpose(-3, -2)
            mask = mask.transpose(-2, -1)
        zn = self.layer_norm(z)
        q = self.mha.linear_q(zn).reshape(*zn.shape[:-1], self.h, self.d)
        k = self.mha.linear_k(zn).reshape(*zn.shape[:-1], self.h, self.d)
        v = self.mha.linear_v(zn).reshape(*zn.shape[:-1], self.h, self.d)
        g = torch.sigmoid(self.mha.linear_g(zn)).reshape(*zn.shape[:-1], self.h, self.d)
        b = self.linear_b(zn).movedim(-1, -3).unsqueeze(-4)
        logits = torch.einsum("...ihd,...jhd->...hij", q, k) * (self.d ** -0.5) + b
        logits = logits + (1.0 - mask.unsqueeze(-2).unsqueeze(-2)) * (-1e9)
        out = (torch.einsum("...hij,...jhd->...ihd", torch.softmax(logits, dim=-1), v) * g).reshape(*zn.shape[:-1], self.h * self.d)
        out = self.mha.linear_o(out)
        return out.transpose(-3, -2) if self.ending else out


class _OpenDDEPairformerBlock(nn.Module):
    def __init__(self, c_z: int = 16, c_s: int = 0, h_tri: int = 2, d_tri: int = 8) -> None:
        super().__init__()
        self.c_s = c_s
        self.tri_mul_out = _OpenDDETriMul(c_z, c_z, True)
        self.tri_mul_in = _OpenDDETriMul(c_z, c_z, False)
        self.tri_att_start = _OpenDDETriAttn(c_z, h_tri, d_tri, False)
        self.tri_att_end = _OpenDDETriAttn(c_z, h_tri, d_tri, True)
        self.pair_transition = _OpenDDETransition(c_z, n=2)
        if c_s > 0:
            self.attention_pair_bias = nn.Module()
            self.attention_pair_bias.layernorm_a = nn.LayerNorm(c_s, bias=False)
            self.attention_pair_bias.attention = _PxAttention(c_s, 2)
            self.attention_pair_bias.layernorm_z = nn.LayerNorm(c_z, bias=False)
            self.attention_pair_bias.linear_nobias_z = nn.Linear(c_z, 2, bias=False)
            self.single_transition = _OpenDDETransition(c_s, n=2)

    def forward(
        self,
        s: torch.Tensor | None,
        z: torch.Tensor,
        pair_mask: torch.Tensor,
        extra_attn_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        z = z + self.tri_mul_out(z, pair_mask)
        z = z + self.tri_mul_in(z, pair_mask)
        z = z + self.tri_att_start(z, pair_mask)
        z = z + self.tri_att_end(z, pair_mask)
        z = z + self.pair_transition(z)
        if self.c_s > 0 and s is not None:
            apb = self.attention_pair_bias
            bias = apb.linear_nobias_z(apb.layernorm_z(z)).movedim(-1, -3)
            if extra_attn_bias is not None:
                bias = bias + extra_attn_bias
            sn = apb.layernorm_a(s)
            s = s + apb.attention(sn, sn, bias)
            s = s + self.single_transition(s)
        return s, z


def test_opendde_msa_template_paironly_refiner_and_diffusion_convert(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(105)

    # 1. OpenDDE dict-input MSAModule (OPM_AFTER_PWA, bias_after_mean=False, mask=None, returns z tensor only).
    class _OpenDDEPWA(nn.Module):
        def __init__(self, c_m: int, c_z: int, h: int, d: int) -> None:
            super().__init__()
            self.h, self.d = h, d
            self.layernorm_m = nn.LayerNorm(c_m, bias=False)
            self.linear_no_bias_mv = nn.Linear(c_m, h * d, bias=False)
            self.layernorm_z = nn.LayerNorm(c_z, bias=False)
            self.linear_no_bias_z = nn.Linear(c_z, h, bias=False)
            self.linear_no_bias_mg = nn.Linear(c_m, h * d, bias=False)
            self.linear_no_bias_out = nn.Linear(h * d, c_m, bias=False)

        def forward(self, m: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            mn = self.layernorm_m(m)
            v = self.linear_no_bias_mv(mn).reshape(*mn.shape[:-1], self.h, self.d)
            g = torch.sigmoid(self.linear_no_bias_mg(mn)).reshape(*mn.shape[:-1], self.h, self.d)
            b = self.linear_no_bias_z(self.layernorm_z(z)).movedim(-1, -3)
            w = torch.softmax(b, dim=-1)
            wv = torch.einsum("...hij,...mjhd->...mihd", w, v)
            return self.linear_no_bias_out((g * wv).reshape(*mn.shape[:-1], self.h * self.d))

    class _OpenDDEOPM(nn.Module):
        def __init__(self, c_m: int, c_z: int, c_opm: int) -> None:
            super().__init__()
            self.c_opm = c_opm
            self.layer_norm = nn.LayerNorm(c_m, bias=False)
            self.linear_1 = nn.Linear(c_m, c_opm, bias=False)
            self.linear_2 = nn.Linear(c_m, c_opm, bias=False)
            self.linear_out = nn.Linear(c_opm * c_opm, c_z, bias=True)

        def forward(self, m: torch.Tensor, chunk_size: int | None = None) -> torch.Tensor:
            del chunk_size
            mn = self.layer_norm(m)
            a = self.linear_1(mn)
            b = self.linear_2(mn)
            outer = torch.einsum("...mia,...mjb->...ijab", a, b).reshape(*m.shape[:-3], m.shape[-2], m.shape[-2], self.c_opm * self.c_opm)
            return self.linear_out(outer / float(m.shape[-3]))

    class _OpenDDEMSABlock(nn.Module):
        def __init__(self, is_last: bool) -> None:
            super().__init__()
            self.is_last_block = is_last
            self.msa_stack = nn.Module()
            self.msa_stack.msa_pair_weighted_averaging = _OpenDDEPWA(64, 128, 8, 32)
            self.msa_stack.transition_m = _OpenDDETransition(64, n=2)
            self.outer_product_mean_msa = _OpenDDEOPM(64, 128, 32)
            self.pair_stack = _OpenDDEPairformerBlock(128, c_s=0, h_tri=4, d_tri=32)

        def forward(self, m: torch.Tensor, z: torch.Tensor, pair_mask: torch.Tensor, chunk_size: int | None = None) -> tuple[torch.Tensor | None, torch.Tensor]:
            m = m + self.msa_stack.msa_pair_weighted_averaging(m, z)
            m = m + self.msa_stack.transition_m(m)
            z = z + self.outer_product_mean_msa(m, chunk_size=chunk_size)
            _, z = self.pair_stack(s=None, z=z, pair_mask=pair_mask)
            return (None, z) if self.is_last_block else (m, z)

    class _OpenDDEMSAModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear_no_bias_m = nn.Linear(6, 64, bias=False)
            self.linear_no_bias_s = nn.Linear(12, 64, bias=False)
            self.blocks = nn.ModuleList([_OpenDDEMSABlock(False), _OpenDDEMSABlock(True)])
            self.prep_calls = 0

        def _prepare_msa_sample(self, input_feature_dict: dict[str, Any], s_inputs: torch.Tensor) -> torch.Tensor:
            self.prep_calls += 1
            msa = F.one_hot(input_feature_dict["msa"].long(), num_classes=4).float()
            x = torch.cat([msa, input_feature_dict["has_deletion"].unsqueeze(-1), input_feature_dict["deletion_value"].unsqueeze(-1)], dim=-1)
            return self.linear_no_bias_m(x) + self.linear_no_bias_s(s_inputs)

        def forward(
            self,
            input_feature_dict: dict[str, Any],
            z: torch.Tensor,
            s_inputs: torch.Tensor,
            pair_mask: torch.Tensor,
            triangle_multiplicative: str = "torch",
            triangle_attention: str = "torch",
            chunk_size: int | None = None,
        ) -> torch.Tensor:
            del triangle_multiplicative, triangle_attention
            m = self._prepare_msa_sample(input_feature_dict, s_inputs)
            for blk in self.blocks:
                m, z = blk(m, z, pair_mask=pair_mask, chunk_size=chunk_size)
            return z

    _OpenDDEMSAModule.__module__ = "opendde.model.modules.pairformer"
    msa_mod = _init_frozen(_OpenDDEMSAModule(), seed=31)
    feat_d = {
        "msa": torch.randint(0, 4, (3, 5)),
        "has_deletion": torch.zeros(3, 5),
        "deletion_value": torch.zeros(3, 5),
        # Deliberately include zeros in msa_mask to verify OpenDDE mask=None OPM semantics!
        "msa_mask": torch.tensor([[1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.float32),
    }
    z_msa = torch.randn(5, 5, 128) * 0.2
    s_inp = torch.randn(5, 12) * 0.2
    pm_msa = torch.ones(5, 5)
    ref_msa_z = msa_mod(feat_d, z_msa, s_inp, pair_mask=pm_msa)
    msa_mod.prep_calls = 0

    rep_msa = afm_convert.convert(msa_mod, verify=True, cache=TorchWeightSlabCache())
    assert rep_msa.total_converted == 1
    assert rep_msa.converted[0].arch.opm_after_pwa is True
    assert rep_msa.converted[0].arch.opm_bias_after_mean is False
    try:
        got_msa_z = msa_mod(feat_d, z_msa, s_inp, pair_mask=pm_msa)
        assert msa_mod.prep_calls == 1  # single subsample, no double randperm!
        assert isinstance(got_msa_z, torch.Tensor)
        assert torch.allclose(got_msa_z, ref_msa_z, atol=1e-4, rtol=1e-4)
        st = afm_convert.conversion_stats(msa_mod)
        assert st["native_hits"] >= 1 and st["fallback_hits"] == 0
    finally:
        afm_convert.unconvert(msa_mod)

    # 2. OpenDDE template_embedder.pairformer_stack (c_s=0, s=None, 3D v, returns (None, z)).
    class _OpenDDEPairformerStack(nn.Module):
        def __init__(self, c_s: int) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_OpenDDEPairformerBlock(128, c_s=c_s, h_tri=4, d_tri=32)])

        def forward(
            self,
            s: torch.Tensor | None,
            z: torch.Tensor,
            pair_mask: torch.Tensor,
            triangle_multiplicative: str = "torch",
            triangle_attention: str = "torch",
            chunk_size: int | None = None,
            extra_attn_bias: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor | None, torch.Tensor]:
            del triangle_multiplicative, triangle_attention, chunk_size
            for blk in self.blocks:
                s, z = blk(s, z, pair_mask=pair_mask, extra_attn_bias=extra_attn_bias)
            return s, z

    _OpenDDEPairformerStack.__module__ = "opendde.model.modules.pairformer"
    tmpl_pf = _init_frozen(_OpenDDEPairformerStack(c_s=0), seed=37)
    v3d = torch.randn(5, 5, 128) * 0.2
    pm2d = torch.ones(5, 5)
    ref_s_t, ref_z_t = tmpl_pf(s=None, z=v3d, pair_mask=pm2d)
    assert ref_s_t is None
    rep_tmpl = afm_convert.convert(tmpl_pf, verify=True, cache=TorchWeightSlabCache())
    assert rep_tmpl.total_converted == 1
    try:
        got_s_t, got_z_t = tmpl_pf(s=None, z=v3d, pair_mask=pm2d)
        assert got_s_t is None
        assert torch.allclose(got_z_t, ref_z_t, atol=1e-4, rtol=1e-4)
        st_t = afm_convert.conversion_stats(tmpl_pf)
        assert st_t["native_hits"] >= 1 and st_t["fallback_hits"] == 0
        # Passing non-None s to pair_only MUST fail open!
        _ = tmpl_pf(s=torch.zeros(5, 16), z=v3d, pair_mask=pm2d)
        assert afm_convert.conversion_stats(tmpl_pf)["fallback_hits"] == 1
    finally:
        afm_convert.unconvert(tmpl_pf)

    # 3. OpenDDE structural_token_refiner with non-None extra_attn_bias MUST fail open!
    refiner = _init_frozen(_OpenDDEPairformerStack(c_s=64), seed=41)
    s_ref = torch.randn(1, 5, 64) * 0.2
    z_ref = torch.randn(1, 5, 5, 128) * 0.2
    pm_ref = torch.ones(1, 5, 5)
    extra_bias = torch.randn(1, 2, 5, 5) * 0.1
    exp_s, exp_z = refiner(s_ref, z_ref, pm_ref, extra_attn_bias=extra_bias)
    rep_ref = afm_convert.convert(refiner, verify=True, cache=TorchWeightSlabCache())
    assert rep_ref.total_converted == 1
    try:
        got_rs, got_rz = refiner(s_ref, z_ref, pm_ref, extra_attn_bias=extra_bias)
        assert torch.allclose(got_rs, exp_s, atol=1e-5)
        assert torch.allclose(got_rz, exp_z, atol=1e-5)
        assert afm_convert.conversion_stats(refiner)["fallback_hits"] == 1
    finally:
        afm_convert.unconvert(refiner)

    # 4. OpenDDE DiffusionTransformer: Wave 11 accepts asymmetric AdaLN (c_s=16 rejects only on unsupported_c_s_16); cross-attention rejects cleanly.
    _ODDEDT = type("DiffusionTransformer", (_PxDiffTransformer,), {"__module__": "opendde.model.modules.transformer"})
    rep_odd_asym = afm_convert.convert(_init_frozen(_ODDEDT(c_a=16, c_s=8, c_z=16, n_heads=2, n_blocks=1)), verify=True)
    assert not any(d.reason == "diffusion_adaln_dim_mismatch" for d in rep_odd_asym.rejected)
    assert any(d.reason == "unsupported_c_s_16" for d in rep_odd_asym.rejected)
    odd_asym_ok = _init_frozen(_ODDEDT(c_a=128, c_s=64, c_z=64, n_heads=4, n_blocks=1))
    rep_odd_ok = afm_convert.convert(odd_asym_ok, verify=True)
    assert rep_odd_ok.total_converted == 1
    afm_convert.unconvert(odd_asym_ok)
    rep_odd_xa = afm_convert.convert(_init_frozen(_ODDEDT(c_a=16, c_s=16, c_z=16, n_heads=2, n_blocks=1, cross_attention_mode=True)), verify=True)
    assert any(d.reason == "diffusion_cross_attention_unsupported" for d in rep_odd_xa.rejected)


def test_promera2_pairformer_converts_and_msa_rope_diffusion_reject_cleanly() -> None:
    torch.manual_seed(106)

    class _ProMera2Transition(nn.Module):
        def __init__(self, dim: int, hidden: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc12 = nn.Linear(dim, 2 * hidden, bias=False)
            self.fc3 = nn.Linear(hidden, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            activation, multiplier = self.fc12(self.norm(x)).chunk(2, dim=-1)
            return self.fc3(F.silu(activation) * multiplier)

    class _ProMera2PFLayer(nn.Module):
        def __init__(self, c_z: int = 16) -> None:
            super().__init__()
            self.tri_mul_out = _BoltzTriMul(c_z, c_z, True)
            self.tri_mul_in = _BoltzTriMul(c_z, c_z, False)
            self.transition_z = _ProMera2Transition(c_z, 2 * c_z)

        def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
            z = z + self.tri_mul_out(z, pair_mask)
            z = z + self.tri_mul_in(z, pair_mask)
            return z + self.transition_z(z)

    class _ProMera2PF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_ProMera2PFLayer(128)])

        def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                z = layer(z, pair_mask)
            return z

    _ProMera2PF.__module__ = "promera2.model.trunk"
    pf = _init_frozen(_ProMera2PF(), seed=53)
    z = torch.randn(1, 5, 5, 128) * 0.2
    pm = torch.ones(1, 5, 5)
    ref_z = pf(z, pm)
    rep_pf = afm_convert.convert(pf, verify=True, cache=TorchWeightSlabCache())
    assert rep_pf.total_converted == 1
    assert bool(rep_pf.converted[0].arch.op_flags & int(OpFlag.SKIP_TRIATTN))
    assert bool(rep_pf.converted[0].arch.op_flags & int(OpFlag.TRANS_SWIGLU))
    try:
        got_z = pf(z, pm)
        assert torch.allclose(got_z, ref_z, atol=1e-4, rtol=1e-4)
        assert afm_convert.conversion_stats(pf)["native_hits"] >= 1
    finally:
        afm_convert.unconvert(pf)

    # ProMera-2 MSAModule (z_transition + proj_m + checkpoint_wrapper, NO TriAttn) -> clean rejection.
    class _CkptWrap(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self._checkpoint_wrapped_module = inner

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return self._checkpoint_wrapped_module(*args, **kwargs)

    class _ProMera2MSALayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pair_weighted_averaging = _Boltz2RealPWA(16, 16, 2, 8)
            self.msa_transition = _SwiGLUFused(16, 2)
            self.outer_product_mean = _Boltz2RealOPM(16, 16, 4)
            self.tri_mul_out = _BoltzTriMul(16, 16, True)
            self.tri_mul_in = _BoltzTriMul(16, 16, False)
            self.z_transition = _SwiGLUFused(16, 2)

    class _ProMera2MSA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_CkptWrap(_ProMera2MSALayer())])

        def forward(self, z: torch.Tensor, emb: torch.Tensor, feats: dict[str, Any]) -> torch.Tensor:
            del emb, feats
            return z

    _ProMera2MSA.__module__ = "promera2.model.trunk"
    rep_msa = afm_convert.convert(_init_frozen(_ProMera2MSA()), verify=True)
    assert rep_msa.total_converted == 0
    assert any(d.reason == "msa_missing_tri_attn_unsupported" for d in rep_msa.rejected)

    # ProMera-2 DiffusionTransformer (takes rope) -> clean rejection.
    class _ProMera2DT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.attention = nn.Module()
            blk.transition = nn.Module()
            self.layers = nn.ModuleList([_CkptWrap(blk)])

        def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor, rope: Any, multiplicity: int = 1, model_cache: Any = None) -> torch.Tensor:
            del s, z, mask, rope, multiplicity, model_cache
            return a

    _ProMera2DT.__name__ = "DiffusionTransformer"
    _ProMera2DT.__module__ = "promera2.model.transformers"
    rep_dt = afm_convert.convert(_init_frozen(_ProMera2DT()), verify=True)
    assert rep_dt.total_converted == 0
    assert any(d.reason == "diffusion_rope_unsupported" for d in rep_dt.rejected)
