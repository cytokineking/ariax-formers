# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Comprehensive CPU parity + fail-open suite for all Wave 2 Layer-2 adapters.

Covers:
  1. Mol-1 ``PairformerStack`` (heterogeneous C_z=448 SKIP_TRIATTN -> C_z=320 Pairformer)
  2. ProMera-2 ``PairformerModule`` (C_z=256 SKIP_TRIATTN, packed gate-first fc12/fc3)
  3. BioEmu2 ``PairMixerModule`` (C_z=256 SKIP_TRIATTN, B=1 & B=5, range & precision guards)
  4. Biohub ESMFold 2.1 ``DiffusionTransformer`` & ``SWAAtomTransformer``
  5. IgFold ``lucidrains`` ``InvariantPointAttention`` (fwd + bwd parity, mask guards)
  6. AlphaFold 3 Haiku (``PairFormerIteration``, ``EvoformerIteration``, ``Transformer``)
  7. BoltzGen ``MSAModule`` (``miniformer_blocks=False`` + ``precomputed`` + declines)
  8. DISCO ``PairformerStack``, ``DiffusionTransformer``, and ``AtomTransformer``
"""
from __future__ import annotations

import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import backends as afm_backends
from ariax_formers.core.contract import get_dispatch_stats, reset_dispatch_stats
from ariax_formers.plugins import (
    alphafold3 as af3_plugin,
    bioemu2 as bioemu2_plugin,
    boltzgen as bg_plugin,
    esmfold2 as ef2_plugin,
    ipa_models as ipa_plugin,
    mol1 as mol1_plugin,
    promera2 as promera2_plugin,
    protenix as px_plugin,
)


def _freeze(mod: nn.Module) -> nn.Module:
    return mod.eval().requires_grad_(False)


def _install_module_tree(
    monkeypatch: pytest.MonkeyPatch,
    fullname: str,
    attrs: dict[str, Any] | None = None,
) -> types.ModuleType:
    parts = fullname.split(".")
    parent: types.ModuleType | None = None
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        mod = sys.modules.get(name)
        if mod is None or not isinstance(mod, types.ModuleType):
            mod = types.ModuleType(name)
            monkeypatch.setitem(sys.modules, name, mod)
        if parent is not None:
            monkeypatch.setattr(parent, parts[i - 1], mod, raising=False)
        parent = mod
    assert parent is not None
    if attrs:
        for k, v in attrs.items():
            monkeypatch.setattr(parent, k, v, raising=False)
    return parent


def _random_so3(batch: int, seq_len: int, gen: torch.Generator) -> torch.Tensor:
    q = torch.randn(batch, seq_len, 4, generator=gen, dtype=torch.float32)
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    w, x, y, z = q.unbind(-1)
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - w * z)
    r02 = 2 * (x * z + w * y)
    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - w * x)
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, tol: float = 1e-4, msg: str = "") -> None:
    assert actual.shape == expected.shape, f"{msg} shape mismatch {actual.shape} != {expected.shape}"
    assert torch.isfinite(actual).all(), f"{msg} non-finite actual"
    assert torch.isfinite(expected).all(), f"{msg} non-finite expected"
    diff = (actual.float() - expected.float()).abs().max().item()
    assert diff <= tol, f"{msg} max_abs={diff:.3e} > {tol:.3e}"


# ---------------------------------------------------------------------------
# Shared faithful PyTorch building blocks for CPU parity checks
# ---------------------------------------------------------------------------


class _FusedTriMul(nn.Module):
    """Boltz/BoltzGen/ProMera-2/BioEmu2 fused TriMul (p_in/g_in/p_out/g_out)."""

    def __init__(
        self,
        c_z: int,
        c_mid: int,
        direction: str,
        *,
        bias: bool = False,
        norm_bias: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.direction = direction
        self.mode = direction
        self.norm_in = nn.LayerNorm(c_z, bias=norm_bias, eps=eps)
        self.norm_out = nn.LayerNorm(c_mid, bias=norm_bias, eps=eps)
        self.p_in = nn.Linear(c_z, 2 * c_mid, bias=bias)
        self.g_in = nn.Linear(c_z, 2 * c_mid, bias=bias)
        self.p_out = nn.Linear(c_mid, c_z, bias=bias)
        self.g_out = nn.Linear(c_z, c_z, bias=bias)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm_in(z)
        g_out = torch.sigmoid(self.g_out(x))
        p = self.p_in(x) * torch.sigmoid(self.g_in(x))
        if mask is not None:
            p = p * mask.unsqueeze(-1).to(dtype=p.dtype)
        a, b = p.chunk(2, dim=-1)
        if self.direction == "outgoing":
            y = torch.einsum("...ikc,...jkc->...ijc", a, b)
        else:
            y = torch.einsum("...kic,...kjc->...ijc", a, b)
        return g_out * self.p_out(self.norm_out(y))


class _SplitTriMul(nn.Module):
    """Protenix/Mol-1/DISCO split TriMul."""

    def __init__(self, c_z: int, c_mid: int, outgoing: bool, *, eps: float = 1e-5) -> None:
        super().__init__()
        self.outgoing = outgoing
        self.layer_norm_in = nn.LayerNorm(c_z, eps=eps)
        self.layer_norm_out = nn.LayerNorm(c_mid, eps=eps)
        self.linear_a_p = nn.Linear(c_z, c_mid, bias=False)
        self.linear_a_g = nn.Linear(c_z, c_mid, bias=False)
        self.linear_b_p = nn.Linear(c_z, c_mid, bias=False)
        self.linear_b_g = nn.Linear(c_z, c_mid, bias=False)
        self.linear_g = nn.Linear(c_z, c_z, bias=False)
        self.linear_z = nn.Linear(c_mid, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.layer_norm_in(z)
        g_out = torch.sigmoid(self.linear_g(x))
        a = self.linear_a_p(x) * torch.sigmoid(self.linear_a_g(x))
        b = self.linear_b_p(x) * torch.sigmoid(self.linear_b_g(x))
        if mask is not None:
            m = mask.unsqueeze(-1).to(dtype=a.dtype)
            a = a * m
            b = b * m
        if self.outgoing:
            y = torch.einsum("...ikc,...jkc->...ijc", a, b)
        else:
            y = torch.einsum("...kic,...kjc->...ijc", a, b)
        return g_out * self.linear_z(self.layer_norm_out(y))


class _TriAttn(nn.Module):
    def __init__(
        self,
        c_z: int,
        h_tri: int,
        d_tri: int,
        *,
        starting: bool,
        eps: float = 1e-5,
        mask_bias: float = -1e9,
    ) -> None:
        super().__init__()
        self.starting = starting
        self._transpose = not starting
        self.no_heads = h_tri
        self.c_hidden = d_tri
        self.mask_bias = mask_bias
        hd = h_tri * d_tri
        self.layer_norm = nn.LayerNorm(c_z, eps=eps)
        self.linear = nn.Linear(c_z, h_tri, bias=False)
        self.linear_q = nn.Linear(c_z, hd, bias=False)
        self.linear_k = nn.Linear(c_z, hd, bias=False)
        self.linear_v = nn.Linear(c_z, hd, bias=False)
        self.linear_g = nn.Linear(c_z, hd, bias=False)
        self.linear_o = nn.Linear(hd, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.layer_norm(z)
        if self._transpose:
            x = x.transpose(-3, -2)
        b_sz = x.shape[:-3]
        n = x.shape[-2]
        h, d = self.no_heads, self.c_hidden
        q = self.linear_q(x).view(*b_sz, n, n, h, d).transpose(-3, -2)
        k = self.linear_k(x).view(*b_sz, n, n, h, d).transpose(-3, -2)
        v = self.linear_v(x).view(*b_sz, n, n, h, d).transpose(-3, -2)
        g = torch.sigmoid(self.linear_g(x)).view(*b_sz, n, n, h, d).transpose(-3, -2)
        bias = self.linear(x).permute(*range(len(b_sz)), -1, -3, -2).unsqueeze(-4)
        logits = torch.einsum("...ihqd,...ihkd->...ihqk", q, k) * (d ** -0.5) + bias
        if mask is not None:
            m = mask.transpose(-2, -1) if self._transpose else mask
            logits = logits + (1.0 - m.to(dtype=logits.dtype)).unsqueeze(-2).unsqueeze(-2) * self.mask_bias
        attn = torch.softmax(logits.float(), dim=-1).to(dtype=v.dtype)
        out = torch.einsum("...ihqk,...ihkd->...ihqd", attn, v) * g
        out = out.transpose(-3, -2).contiguous().view(*b_sz, n, n, h * d)
        out = self.linear_o(out)
        if self._transpose:
            out = out.transpose(-3, -2)
        return out


class _SwiGLUTransition(nn.Module):
    def __init__(
        self,
        c_in: int,
        hidden: int,
        *,
        norm_bias: bool = True,
        eps: float = 1e-5,
        packed: bool = False,
        protenix_names: bool = False,
    ) -> None:
        super().__init__()
        self.packed_projection = packed
        self.use_norm = True
        ln = nn.LayerNorm(c_in, bias=norm_bias, eps=eps)
        if protenix_names:
            self.layernorm1 = ln
            self.linear_no_bias_a = nn.Linear(c_in, hidden, bias=False)
            self.linear_no_bias_b = nn.Linear(c_in, hidden, bias=False)
            self.linear_no_bias = nn.Linear(hidden, c_in, bias=False)
        else:
            self.norm = ln
            if packed:
                self.fc12 = nn.Linear(c_in, 2 * hidden, bias=False)
            else:
                self.fc1 = nn.Linear(c_in, hidden, bias=False)
                self.fc2 = nn.Linear(c_in, hidden, bias=False)
            self.fc3 = nn.Linear(hidden, c_in, bias=False)
        self._protenix_names = protenix_names

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._protenix_names:
            h = self.layernorm1(x)
            return self.linear_no_bias(F.silu(self.linear_no_bias_a(h)) * self.linear_no_bias_b(h))
        h = self.norm(x)
        if self.packed_projection:
            act, mul = self.fc12(h).chunk(2, dim=-1)
            return self.fc3(F.silu(act) * mul)
        return self.fc3(F.silu(self.fc1(h)) * self.fc2(h))


class _PairAPB(nn.Module):
    def __init__(self, c_s: int, c_z: int, h_s: int, *, q_bias: bool = True, eps: float = 1e-5) -> None:
        super().__init__()
        self.has_s = False
        self.cross_attention_mode = False
        self.n_heads = h_s
        self.d_head = c_s // h_s
        self.layernorm_a = nn.LayerNorm(c_s, eps=eps)
        self.layernorm_z = nn.LayerNorm(c_z, eps=eps)
        self.linear_nobias_z = nn.Linear(c_z, h_s, bias=False)
        self.linear_q = nn.Linear(c_s, c_s, bias=q_bias)
        self.linear_k = nn.Linear(c_s, c_s, bias=False)
        self.linear_v = nn.Linear(c_s, c_s, bias=False)
        self.linear_g = nn.Linear(c_s, c_s, bias=False)
        self.linear_o = nn.Linear(c_s, c_s, bias=False)

    def forward(self, a: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h, d = self.n_heads, self.d_head
        lead = a.shape[:-2]
        n = a.shape[-2]
        x = self.layernorm_a(a)
        q = self.linear_q(x).view(*lead, n, h, d).transpose(-3, -2)
        k = self.linear_k(x).view(*lead, n, h, d).transpose(-3, -2)
        v = self.linear_v(x).view(*lead, n, h, d).transpose(-3, -2)
        g = torch.sigmoid(self.linear_g(x)).view(*lead, n, h, d).transpose(-3, -2)
        bias = self.linear_nobias_z(self.layernorm_z(z)).permute(*range(len(lead)), -1, -3, -2)
        logits = torch.einsum("...hqd,...hkd->...hqk", q, k) * (d ** -0.5) + bias
        attn = torch.softmax(logits.float(), dim=-1).to(dtype=v.dtype)
        out = (torch.einsum("...hqk,...hkd->...hqd", attn, v) * g).transpose(-3, -2).contiguous().view(*lead, n, h * d)
        return self.linear_o(out)


# ---------------------------------------------------------------------------
# 1. Mol-1 PairformerStack (heterogeneous 448 SKIP_TRIATTN -> 320 Pairformer)
# ---------------------------------------------------------------------------


def test_mol1_split_trunk_parity_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(101)
    afm_backends.reset_backend_caches()

    class _PairMixerBlock(nn.Module):
        def __init__(self, c_z: int = 448, c_mid: int = 64) -> None:
            super().__init__()
            self.tri_mul_out = _SplitTriMul(c_z, c_mid, outgoing=True)
            self.tri_mul_in = _SplitTriMul(c_z, c_mid, outgoing=False)
            self.pair_transition = _SwiGLUTransition(c_z, 2 * c_z, protenix_names=True)

        def forward(self, s: torch.Tensor | None, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> tuple[torch.Tensor | None, torch.Tensor]:
            z = z + self.tri_mul_out(z, pair_mask)
            z = z + self.tri_mul_in(z, pair_mask)
            z = z + self.pair_transition(z)
            return s, z

    class _PairformerBlock(nn.Module):
        def __init__(self, c_z: int = 320, c_s: int = 64, c_mid: int = 64, h_tri: int = 2, d_tri: int = 16, h_s: int = 4) -> None:
            super().__init__()
            self.tri_mul_out = _SplitTriMul(c_z, c_mid, outgoing=True)
            self.tri_mul_in = _SplitTriMul(c_z, c_mid, outgoing=False)
            self.tri_att_start = _TriAttn(c_z, h_tri, d_tri, starting=True)
            # Upstream Mol-1 sets tri_att_end.starting=True (must still be accepted).
            self.tri_att_end = _TriAttn(c_z, h_tri, d_tri, starting=False)
            self.tri_att_end.starting = True
            self.pair_transition = _SwiGLUTransition(c_z, 2 * c_z, protenix_names=True)
            self.attention_pair_bias = _PairAPB(c_s, c_z, h_s, q_bias=True)
            self.single_transition = _SwiGLUTransition(c_s, 2 * c_s, protenix_names=True)

        def forward(self, s: torch.Tensor | None, z: torch.Tensor, pair_mask: torch.Tensor | None = None) -> tuple[torch.Tensor | None, torch.Tensor]:
            z = z + self.tri_mul_out(z, pair_mask)
            z = z + self.tri_mul_in(z, pair_mask)
            z = z + self.tri_att_start(z, pair_mask)
            z = z + self.tri_att_end(z, pair_mask)
            z = z + self.pair_transition(z)
            if s is not None:
                s = s + self.attention_pair_bias(s, z)
                s = s + self.single_transition(s)
            return s, z

    class _PairformerWidthAdapter(nn.Module):
        def __init__(self, in_z: int, out_z: int) -> None:
            super().__init__()
            self.pair_adapter = nn.Linear(in_z, out_z, bias=False)

        def forward(self, s: torch.Tensor | None, z: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
            return s, self.pair_adapter(z)

    class _Mol1PairformerStack(nn.Module):
        def __init__(self, with_single: bool = True, bad_adapter: bool = False) -> None:
            super().__init__()
            if with_single:
                self.blocks = nn.ModuleList([_PairMixerBlock(448, 64), _PairformerBlock(320, 64, 64)])
            else:
                # Stage 2 pair-only variant (c_s=0).
                b2 = _PairformerBlock(320, 64, 64)
                del b2.attention_pair_bias
                del b2.single_transition

                def _b2_fwd(
                    s: torch.Tensor | None,
                    z: torch.Tensor,
                    pair_mask: torch.Tensor | None = None,
                    _b: nn.Module = b2,
                ) -> tuple[torch.Tensor | None, torch.Tensor]:
                    z = z + _b.tri_mul_out(z, pair_mask)
                    z = z + _b.tri_mul_in(z, pair_mask)
                    z = z + _b.tri_att_start(z, pair_mask)
                    z = z + _b.tri_att_end(z, pair_mask)
                    z = z + _b.pair_transition(z)
                    return s, z

                b2.forward = _b2_fwd  # type: ignore[method-assign]
                self.blocks = nn.ModuleList([_PairMixerBlock(448, 64), b2])
            if bad_adapter:
                self.adapters = nn.ModuleDict({"before_block_1": _PairformerWidthAdapter(448, 320), "unexpected_mid": _PairformerWidthAdapter(320, 320)})
            else:
                self.adapters = nn.ModuleDict(
                    {
                        "before_block_1": _PairformerWidthAdapter(448, 320),
                        "after_blocks": _PairformerWidthAdapter(320, 448),
                    }
                )

        def forward(
            self,
            s: torch.Tensor | None,
            z: torch.Tensor,
            pair_mask: torch.Tensor | None = None,
            triangle_multiplicative: str = "torch",
            triangle_attention: str = "torch",
            inplace_safe: bool = False,
            chunk_size: int | None = None,
            pairmixer_transition_chunk_size: int | None = None,
            pairformer_transition_chunk_size: int | None = None,
        ) -> tuple[torch.Tensor | None, torch.Tensor]:
            del triangle_multiplicative, triangle_attention, inplace_safe, chunk_size
            del pairmixer_transition_chunk_size, pairformer_transition_chunk_size
            s, z = self.blocks[0](s, z, pair_mask=pair_mask)
            s, z = self.adapters["before_block_1"](s, z)
            s, z = self.blocks[1](s, z, pair_mask=pair_mask)
            s, z = self.adapters["after_blocks"](s, z)
            return s, z

    # Use slightly smaller custom-patched module? Note: real mol1 checks c_s in {128..} only on CUDA; CPU accepts 64.
    _install_module_tree(monkeypatch, "mol.model.modules.pairformer", {"PairformerStack": _Mol1PairformerStack})
    mol1_plugin.unpatch_mol1()
    try:
        m = _freeze(_Mol1PairformerStack(with_single=True))
        # High-magnitude FP32 single track near 300,000.
        s = torch.randn(1, 4, 64, dtype=torch.float32) * 0.5 + 300_000.0
        z = torch.randn(1, 4, 4, 448, dtype=torch.float32) * 0.05
        pm = torch.ones(1, 4, 4, dtype=torch.float32)

        with torch.no_grad():
            ref_s, ref_z = m(s, z, pair_mask=pm)

        res = mol1_plugin.patch_mol1()
        assert res.active is True
        reset_dispatch_stats()
        with torch.no_grad():
            # Pass all 6 Protenix kwargs.
            got_s, got_z = m(
                s,
                z,
                pair_mask=pm,
                triangle_multiplicative="torch",
                triangle_attention="torch",
                inplace_safe=False,
                chunk_size=16,
                pairmixer_transition_chunk_size=8,
                pairformer_transition_chunk_size=8,
            )
        stats = get_dispatch_stats()
        assert stats["total_dispatches"] == 1
        assert got_s is not None and ref_s is not None
        # At magnitude 300,000, 1 FP32 ULP is 2^(18-23) = 0.03125; assert tight relative parity (2 ULPs ~= 2.1e-7).
        assert torch.allclose(got_s.float(), ref_s.float(), rtol=1e-6, atol=1e-4), (
            f"mol1 s@300k max_abs={(got_s - ref_s).abs().max().item():.3e}"
        )
        _assert_close(got_z, ref_z, tol=1e-4, msg="mol1 z@300k")

        # c_s=0 + pair_mask=None.
        m_noseq = _freeze(_Mol1PairformerStack(with_single=False))
        mol1_plugin.unpatch_mol1()
        with torch.no_grad():
            _, ref_z_ns = m_noseq(None, z, pair_mask=None)
        mol1_plugin.patch_mol1()
        reset_dispatch_stats()
        with torch.no_grad():
            got_s_ns, got_z_ns = m_noseq(None, z, pair_mask=None)
        assert got_s_ns is None
        assert get_dispatch_stats()["total_dispatches"] == 1
        _assert_close(got_z_ns, ref_z_ns, tol=1e-4, msg="mol1 noseq pair_mask=None")

        # Padded mask falls back to exact FP32 split-trunk (still valid output).
        pm_pad = pm.clone()
        pm_pad[:, -1, :] = 0
        pm_pad[:, :, -1] = 0
        with torch.no_grad():
            got_s_pad, got_z_pad = m(s, z, pair_mask=pm_pad)
        assert torch.isfinite(got_s_pad).all() and torch.isfinite(got_z_pad).all()

        # Explicit declines: deepspeed, unknown kwarg, bad adapter, incompatible autocast.
        reset_dispatch_stats()
        with torch.no_grad():
            m(s, z, pair_mask=pm, triangle_attention="deepspeed")
        assert any("deepspeed" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()

        reset_dispatch_stats()
        with torch.no_grad(), pytest.raises(TypeError, match="bogus_kw"):
            m(s, z, pair_mask=pm, bogus_kw=1)
        assert any("unsupported_signature" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()

        # Unknown "before_block_1" style extra adapter rejected cleanly.
        m_bad_ad = _freeze(_Mol1PairformerStack(with_single=True, bad_adapter=True))
        plan_bad, reason_bad = mol1_plugin.detect_mol1_split_trunk(m_bad_ad)
        assert plan_bad is None and "unknown_mid_stack_adapter" in reason_bad

        # Incompatible CPU BF16 autocast declines cleanly.
        reset_dispatch_stats()
        with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            m(s, z, pair_mask=pm)
        assert any("incompatible_autocast" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
    finally:
        mol1_plugin.unpatch_mol1()


# ---------------------------------------------------------------------------
# 2. ProMera-2 PairformerModule (C_z=256 SKIP_TRIATTN, packed fc12/fc3)
# ---------------------------------------------------------------------------


def test_promera2_pairformer_parity_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(202)
    afm_backends.reset_backend_caches()

    class _PM2Layer(nn.Module):
        def __init__(self, c_z: int = 256, c_mid: int = 64) -> None:
            super().__init__()
            self.fused_residual = True
            self.tri_mul_out = _FusedTriMul(c_z, c_mid, "outgoing")
            self.tri_mul_in = _FusedTriMul(c_z, c_mid, "incoming")
            self.transition_z = _SwiGLUTransition(c_z, 2 * c_z, packed=True)

        def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
            z = z + self.tri_mul_out(z, pair_mask)
            z = z + self.tri_mul_in(z, pair_mask)
            return z + self.transition_z(z)

    class _PM2Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bf16_state = True
            self.layers = nn.ModuleList([_PM2Layer(256, 64)])

        def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                z = layer(z, pair_mask)
            return z

    # ProMera v1 module must explicitly decline.
    _V1Trunk = type("PairformerModule", (_PM2Trunk,), {"__module__": "promera.model.trunk"})

    _install_module_tree(monkeypatch, "promera2.model.trunk", {"PairformerModule": _PM2Trunk})
    _install_module_tree(monkeypatch, "promera.model.trunk", {"PairformerModule": _V1Trunk})
    promera2_plugin.unpatch_promera2()
    try:
        m = _freeze(_PM2Trunk())
        z = torch.randn(1, 4, 4, 256, dtype=torch.float32) * 0.05
        pm_all = torch.ones(1, 4, 4, dtype=torch.float32)
        pm_pad = pm_all.clone()
        pm_pad[:, -1, :] = 0
        pm_pad[:, :, -1] = 0
        pm_hole = pm_all.clone()
        pm_hole[:, 1, 2] = 0

        with torch.no_grad():
            ref_all = m(z, pm_all)
            ref_pad = m(z, pm_pad)

        res = promera2_plugin.patch_promera2()
        assert res.active is True

        for tag, mask, ref in (("all_valid", pm_all, ref_all), ("separable_pad", pm_pad, ref_pad)):
            reset_dispatch_stats()
            with torch.no_grad():
                got = m(z, mask)
            assert get_dispatch_stats()["total_dispatches"] == 1, f"{tag}: {get_dispatch_stats()}"
            _assert_close(got, ref, tol=1e-4, msg=f"promera2 {tag}")

        # Hole mask declines cleanly.
        reset_dispatch_stats()
        with torch.no_grad():
            m(z, pm_hole)
        assert any("unsupported_pair_mask" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()

        # promera v1 declines cleanly.
        m_v1 = _freeze(_V1Trunk())
        reset_dispatch_stats()
        with torch.no_grad():
            m_v1(z, pm_all)
        assert any("promera_v1" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
    finally:
        promera2_plugin.unpatch_promera2()


# ---------------------------------------------------------------------------
# 3. BioEmu2 PairMixerModule (C_z=256 SKIP_TRIATTN, B=1 & B=5, guards)
# ---------------------------------------------------------------------------


def test_bioemu2_pairmixer_parity_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(303)
    afm_backends.reset_backend_caches()

    class _CueqTiledTriMul(_FusedTriMul):
        def __init__(self, c_z: int, c_mid: int, mode: str, precision: Any = 3, variant: str = "cueq_tiled") -> None:
            super().__init__(c_z, c_mid, mode)
            self._matmul_precision = precision
            self.trimul_variant = variant

    class _BioEmu2Layer(nn.Module):
        def __init__(self, c_z: int = 256, c_mid: int = 64, precision: Any = 3, variant: str = "cueq_tiled", use_norm: bool = True) -> None:
            super().__init__()
            self.tri_mul_out = _CueqTiledTriMul(c_z, c_mid, "outgoing", precision=precision, variant=variant)
            self.tri_mul_in = _CueqTiledTriMul(c_z, c_mid, "incoming", precision=precision, variant=variant)
            self.transition_z = _SwiGLUTransition(c_z, 2 * c_z, packed=False)
            self.transition_z.use_norm = use_norm

        def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
            z = z + self.tri_mul_out(z, pair_mask)
            z = z + self.tri_mul_in(z, pair_mask)
            return z + self.transition_z(z)

    class _PairMixerModule(nn.Module):
        def __init__(self, **kw: Any) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_BioEmu2Layer(**kw)])

        def forward(self, s: torch.Tensor | None, z: torch.Tensor, pair_mask: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
            for layer in self.layers:
                z = layer(z, pair_mask)
            return s, z

    _install_module_tree(monkeypatch, "bioemu2.biomoa.modules.pairmixer", {"PairMixerModule": _PairMixerModule})
    bioemu2_plugin.unpatch_bioemu2()
    try:
        m = _freeze(_PairMixerModule(precision=3, variant="cueq_tiled"))
        s1 = torch.randn(1, 4, 32)
        z1 = torch.randn(1, 4, 4, 256) * 0.05
        pm1 = torch.ones(1, 4, 4)

        s5 = torch.randn(5, 4, 32)
        z5 = torch.randn(5, 4, 4, 256) * 0.05
        pm5 = torch.ones(5, 4, 4)
        pm5[1, -1, :] = 0
        pm5[1, :, -1] = 0
        pm5[4, 3, :] = 0
        pm5[4, :, 3] = 0

        with torch.no_grad():
            _, ref1 = m(s1, z1, pm1)
            _, ref5 = m(s5, z5, pm5)

        res = bioemu2_plugin.patch_bioemu2()
        assert res.active is True

        for tag, s_in, z_in, pm_in, ref_z in (("B=1", s1, z1, pm1, ref1), ("B=5", s5, z5, pm5, ref5)):
            reset_dispatch_stats()
            with torch.no_grad():
                out_s, out_z = m(s_in, z_in, pm_in)
            assert out_s is s_in, f"{tag}: s identity broken"
            assert get_dispatch_stats()["total_dispatches"] == 1, f"{tag}: {get_dispatch_stats()}"
            _assert_close(out_z, ref_z, tol=1e-4, msg=f"bioemu2 {tag}")

        # Decline B=3 and 130,000 range guard.
        reset_dispatch_stats()
        with torch.no_grad():
            m(torch.randn(3, 4, 32), torch.randn(3, 4, 4, 256) * 0.05, torch.ones(3, 4, 4))
        assert any("unsupported_batch_size:3" in k for k in get_dispatch_stats()["declines"])

        reset_dispatch_stats()
        with torch.no_grad():
            m(s1, z1 + 130_000.0, pm1)
        assert any("range_guard_fp32_required" in k for k in get_dispatch_stats()["declines"])

        # Decline tf32, int(1), int(2), Tiled+None, unknown trimul_variant, use_norm=False.
        bad_configs = [
            {"precision": "tf32"},
            {"precision": 1},
            {"precision": 2},
            {"precision": None},
            {"variant": "flash_unknown"},
            {"use_norm": False},
        ]
        for cfg in bad_configs:
            m_bad = _freeze(_PairMixerModule(**cfg))
            reset_dispatch_stats()
            with torch.no_grad():
                m_bad(s1, z1, pm1)
            assert get_dispatch_stats()["total_dispatches"] == 0, f"Unexpected dispatch for {cfg}"
            assert get_dispatch_stats()["total_declines"] >= 1, f"No decline recorded for {cfg}"
    finally:
        bioemu2_plugin.unpatch_bioemu2()


# ---------------------------------------------------------------------------
# 4. Biohub ESMFold 2.1 DiffusionTransformer & SWAAtomTransformer
# ---------------------------------------------------------------------------


class _BiohubAdaLN(nn.Module):
    def __init__(self, d_model: int, d_cond: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_cond = d_cond
        self.eps = eps
        # Non-unit randomized 1D s_scale ensures tests catch dropped scale bugs.
        self.s_scale = nn.Parameter(torch.randn(d_cond) * 0.3 + 1.2)
        self.s_gate = nn.Linear(d_cond, d_model, bias=True)
        self.s_shift = nn.Linear(d_cond, d_model, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a_n = F.layer_norm(a, (self.d_model,), None, None, self.eps)
        s_n = F.layer_norm(s, (self.d_cond,), self.s_scale, None, self.eps)
        return torch.sigmoid(self.s_gate(s_n)) * a_n + self.s_shift(s_n)


class _BiohubAPB(nn.Module):
    def __init__(self, d_model: int, d_pair: int, num_heads: int, d_cond: int, *, pair_bias_flag: bool = False) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.adaln = _BiohubAdaLN(d_model, d_cond)
        self.pair_norm = nn.LayerNorm(d_pair, elementwise_affine=True, bias=pair_bias_flag, eps=1e-5)
        self.pair_bias_proj = nn.Linear(d_pair, num_heads, bias=False)
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_gate = nn.Linear(d_cond, d_model, bias=True)

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        beta: float = 0.0,
        num_diffusion_samples: int = 1,
        inference_cache: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        del beta, inference_cache
        bsz, n, _ = a.shape
        if s.shape[0] == 1 and bsz > 1:
            s = s.expand(bsz, -1, -1)
        if z.shape[0] == 1 and bsz > 1:
            z = z.expand(bsz, -1, -1, -1)
        x = self.adaln(a, s)
        h, d = self.num_heads, self.head_dim
        q = self.q_proj(x).view(bsz, n, h, d).transpose(1, 2)
        k, v = self.kv_proj(x).view(bsz, n, 2, h, d).permute(2, 0, 3, 1, 4).unbind(0)
        g = torch.sigmoid(self.g_proj(x)).view(bsz, n, h, d).transpose(1, 2)
        bias = self.pair_bias_proj(self.pair_norm(z)).permute(0, 3, 1, 2)
        logits = torch.einsum("bhid,bhjd->bhij", q, k) * (d ** -0.5) + bias
        if attention_mask is not None:
            m = attention_mask
            if m.shape[0] == 1 and num_diffusion_samples > 1:
                m = m.expand(bsz, -1)
            logits = logits.masked_fill(~m.bool().unsqueeze(1).unsqueeze(2), -1e9)
        attn = torch.softmax(logits.float(), dim=-1).to(dtype=v.dtype)
        out = (torch.einsum("bhij,bhjd->bhid", attn, v) * g).transpose(1, 2).contiguous().view(bsz, n, h * d)
        return torch.sigmoid(self.out_gate(s)) * self.out_proj(out)


class _BiohubCondTrans(nn.Module):
    def __init__(self, d_model: int, d_cond: int, mult: int = 2) -> None:
        super().__init__()
        self.adaln = _BiohubAdaLN(d_model, d_cond)
        self.lin_swish = nn.Linear(d_model, 2 * mult * d_model, bias=False)
        self.lin_out = nn.Linear(mult * d_model, d_model, bias=False)
        self.output_gate = nn.Linear(d_cond, d_model, bias=True)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        if s.shape[0] == 1 and a.shape[0] > 1:
            s = s.expand(a.shape[0], -1, -1)
        x = self.adaln(a, s)
        g, v = self.lin_swish(x).chunk(2, dim=-1)
        return torch.sigmoid(self.output_gate(s)) * self.lin_out(F.silu(g) * v)


class _BiohubDiffTransformer(nn.Module):
    def __init__(self, d_model: int = 32, d_pair: int = 16, num_heads: int = 4, d_cond: int = 24, pair_bias_flag: bool = False) -> None:
        super().__init__()
        self.attn_blocks = nn.ModuleList([_BiohubAPB(d_model, d_pair, num_heads, d_cond, pair_bias_flag=pair_bias_flag)])
        self.transition_blocks = nn.ModuleList([_BiohubCondTrans(d_model, d_cond)])

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        beta: float = 0.0,
        num_diffusion_samples: int = 1,
        return_intermediates: bool = False,
        inference_cache: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        for ab, tb in zip(self.attn_blocks, self.transition_blocks):
            a = a + ab(a, s, z, attention_mask=attention_mask, beta=beta, num_diffusion_samples=num_diffusion_samples, inference_cache=inference_cache)
            a = a + tb(a, s)
        return a, ([] if not return_intermediates else [a])


def _biohub_rot_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _biohub_apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    ro_dim = cos.shape[-1] * 2
    c = cos.unsqueeze(2).repeat(1, 1, 1, 2)
    s = sin.unsqueeze(2).repeat(1, 1, 1, 2)
    return torch.cat([x[..., :ro_dim] * c + _biohub_rot_half(x[..., :ro_dim]) * s, x[..., ro_dim:]], dim=-1)


class _BiohubSWAAtomBlock(nn.Module):
    def __init__(self, d_atom: int = 32, n_heads: int = 4, half_window: int = 2, st_h: int = 64) -> None:
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_atom, elementwise_affine=False)
        self.ffn_norm = nn.RMSNorm(d_atom, elementwise_affine=False)
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d_atom, 6 * d_atom, bias=False))
        attn = nn.Module()
        attn.n_heads = n_heads
        attn.head_dim = d_atom // n_heads
        attn.scale = (d_atom // n_heads) ** -0.5
        attn.half_window = half_window
        attn.Wqkv = nn.Linear(d_atom, 3 * d_atom, bias=False)
        attn.gate_proj = nn.Linear(d_atom, d_atom, bias=False)
        attn.out_proj = nn.Linear(d_atom, d_atom, bias=False)
        self.attn = attn
        ffn = nn.Module()
        ffn.w_up = nn.Linear(d_atom, 2 * st_h, bias=False)
        ffn.w_down = nn.Linear(st_h, d_atom, bias=False)
        self.ffn = ffn

    def forward(self, x: torch.Tensor, c_l: torch.Tensor, attention_params: tuple[Any, ...]) -> torch.Tensor:
        mod = self.adaln_modulation(c_l)
        if mod.ndim == 2:
            mod = mod.unsqueeze(1)
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.chunk(6, dim=-1)
        xn = F.rms_norm(x, (x.shape[-1],)) * (1.0 + scale_a) + shift_a
        bsz, n, _ = xn.shape
        h, d = self.attn.n_heads, self.attn.head_dim
        q, k, v = self.attn.Wqkv(xn).view(bsz, n, 3, h, d).permute(2, 0, 1, 3, 4).unbind(0)
        q = F.rms_norm(q, (d,))
        k = F.rms_norm(k, (d,))
        cos, sin = attention_params[0], attention_params[1]
        q = _biohub_apply_rope(q, cos, sin)
        k = _biohub_apply_rope(k, cos, sin)
        input_dtype = q.dtype
        if q.dtype not in (torch.float16, torch.bfloat16):
            q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
        idx = torch.arange(n, device=x.device)
        allowed = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= self.attn.half_window
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=allowed.unsqueeze(0).unsqueeze(1), scale=self.attn.scale,
        ).transpose(1, 2).to(input_dtype).reshape(bsz, n, -1)
        out = self.attn.out_proj(out * torch.sigmoid(self.attn.gate_proj(xn)))
        x = x + gate_a * out
        xn2 = F.rms_norm(x, (x.shape[-1],)) * (1.0 + scale_f) + shift_f
        g, u = self.ffn.w_up(xn2).chunk(2, dim=-1)
        return x + gate_f * self.ffn.w_down(F.silu(g) * u)


class _BiohubSWAAtomTransformer(nn.Module):
    def __init__(self, d_atom: int = 32, n_heads: int = 4, half_window: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_BiohubSWAAtomBlock(d_atom, n_heads, half_window)])

    def forward(
        self,
        q_l: torch.Tensor,
        c_l: torch.Tensor,
        attention_params: tuple[Any, ...],
        return_intermediates: bool = False,
        inference_cache: dict[str, Any] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        del inference_cache
        for blk in self.blocks:
            q_l = blk(q_l, c_l, attention_params)
        return (q_l, [q_l]) if return_intermediates else q_l


def test_biohub_esmfold2_diff_and_swa_parity_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(404)
    afm_backends.reset_backend_caches()

    # --- DiffusionTransformer ---
    dt = _freeze(_BiohubDiffTransformer(d_model=32, d_pair=16, num_heads=4, d_cond=24))
    a1 = torch.randn(1, 5, 32)
    a2 = torch.randn(2, 5, 32)
    s1 = torch.randn(1, 5, 24)
    z1 = torch.randn(1, 5, 5, 16)
    mask = torch.tensor([[True, True, True, True, False]])
    benign_cache = {"unrelated": 42}

    with torch.no_grad():
        ref1, _ = dt(a1, s1, z1, attention_mask=mask)
        ref2, _ = dt(a2, s1, z1, attention_mask=mask, num_diffusion_samples=2, inference_cache=benign_cache)

    reset_dispatch_stats()
    with torch.no_grad():
        handled1, out1 = ef2_plugin._dispatch_esmfold2_diff_call(
            dt, type(dt).forward, (a1, s1, z1), {"attention_mask": mask, "inference_cache": benign_cache}
        )
    assert handled1 is True and isinstance(out1, tuple) and len(out1) == 2 and out1[1] == []
    assert benign_cache == {"unrelated": 42}
    _assert_close(out1[0], ref1, tol=1e-4, msg="biohub dt S=1")

    reset_dispatch_stats()
    with torch.no_grad():
        handled2, out2 = ef2_plugin._dispatch_esmfold2_diff_call(
            dt, type(dt).forward, (a2, s1, z1), {"attention_mask": mask, "num_diffusion_samples": 2}
        )
    assert handled2 is True and isinstance(out2, tuple) and out2[1] == []
    _assert_close(out2[0], ref2, tol=1e-4, msg="biohub dt S=2")

    # Declines: pair_bias_rows, non-Mapping cache, non-zero beta, return_intermediates=True, batched_z, non-zero pair_norm.bias.
    for kw, expect in (
        ({"inference_cache": {"pair_bias_rows": []}}, "inference_cache"),
        ({"inference_cache": "not_a_mapping"}, "inference_cache"),
        ({"beta": 0.25}, "beta"),
        ({"return_intermediates": True}, "return_intermediates"),
    ):
        reset_dispatch_stats()
        with torch.no_grad():
            h, _ = ef2_plugin._dispatch_esmfold2_diff_call(dt, type(dt).forward, (a1, s1, z1), kw)
        assert h is False and any(expect in k for k in get_dispatch_stats()["declines"]), (kw, get_dispatch_stats())

    reset_dispatch_stats()
    with torch.no_grad():
        h_bz, _ = ef2_plugin._dispatch_esmfold2_diff_call(
            dt, type(dt).forward, (a2, s1, torch.randn(2, 5, 5, 16)), {"num_diffusion_samples": 2}
        )
    assert h_bz is False and any("batched_z" in k for k in get_dispatch_stats()["declines"])

    dt_pnb = _freeze(_BiohubDiffTransformer(d_model=32, d_pair=16, num_heads=4, d_cond=24, pair_bias_flag=True))
    dt_pnb.attn_blocks[0].pair_norm.bias.data.fill_(0.5)
    reset_dispatch_stats()
    with torch.no_grad():
        h_pnb, _ = ef2_plugin._dispatch_esmfold2_diff_call(dt_pnb, type(dt_pnb).forward, (a1, s1, z1), {})
    assert h_pnb is False and get_dispatch_stats()["total_declines"] >= 1

    # --- SWAAtomTransformer (real Biohub half_window=64) ---
    swa_fp32 = _freeze(_BiohubSWAAtomTransformer(d_atom=32, n_heads=4, half_window=64))
    q_l_fp32 = torch.randn(2, 6, 32)
    c_l3_fp32 = torch.randn(2, 6, 32)
    theta_fp32 = torch.randn(2, 6, 4)
    cos_fp32, sin_fp32 = theta_fp32.cos(), theta_fp32.sin()
    with torch.no_grad():
        ref_fp32 = swa_fp32(q_l_fp32, c_l3_fp32, (cos_fp32, sin_fp32))
    reset_dispatch_stats()
    with torch.no_grad():
        h_fp32, out_fp32 = ef2_plugin._dispatch_esmfold2_atom_swa_call(
            swa_fp32, type(swa_fp32).forward, (q_l_fp32, c_l3_fp32, (cos_fp32, sin_fp32)), {}, _invoke_fallback=True
        )
    assert h_fp32 is False
    assert any("biohub_swa_fp32_qkv_bf16_cast_mismatch" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
    _assert_close(out_fp32, ref_fp32, tol=0.0, msg="biohub swa fp32 decline exact fallback")

    swa = _freeze(_BiohubSWAAtomTransformer(d_atom=32, n_heads=4, half_window=64)).to(dtype=torch.bfloat16)
    q_l = q_l_fp32.to(dtype=torch.bfloat16)
    c_l3 = c_l3_fp32.to(dtype=torch.bfloat16)
    c_l2 = torch.randn(2, 32, dtype=torch.bfloat16)
    cos = cos_fp32.to(dtype=torch.bfloat16)
    sin = sin_fp32.to(dtype=torch.bfloat16)
    idx_unpad = torch.arange(12, dtype=torch.int64)
    cu_unpad = torch.tensor([0, 6, 12], dtype=torch.int32)

    with torch.no_grad():
        ref_2t = swa(q_l, c_l3, (cos, sin))
        ref_5t = swa(q_l, c_l3, (cos, sin, idx_unpad, cu_unpad, 6))
        ref_2d = swa(q_l, c_l2, (cos, sin))

    for tag, cl, ap, ref in (
        ("2-tuple", c_l3, (cos, sin), ref_2t),
        ("5-tuple unpadded", c_l3, (cos, sin, idx_unpad, cu_unpad, 6), ref_5t),
        ("2D c_l", c_l2, (cos, sin), ref_2d),
    ):
        reset_dispatch_stats()
        with torch.no_grad():
            h_swa, out_swa = ef2_plugin._dispatch_esmfold2_atom_swa_call(
                swa, type(swa).forward, (q_l, cl, ap), {}, _invoke_fallback=False
            )
        assert h_swa is True, f"{tag}: {get_dispatch_stats()}"
        assert out_swa.dtype == torch.bfloat16 and ref.dtype == torch.bfloat16
        assert torch.isfinite(out_swa).all()
        diff = (out_swa.float() - ref.float())
        max_abs = diff.abs().max().item()
        rel_l2 = (diff.norm() / ref.float().norm().clamp(min=1e-6)).item()
        assert rel_l2 < 1e-2 and max_abs < 5e-2, f"biohub swa bf16 {tag}: rel_l2={rel_l2:.3e} max_abs={max_abs:.3e}"

    # With six atoms per row, the second valid prefix must start at index 6.
    # arange(10) starts it at 5, which belongs to the first row's padding.
    idx_pad = torch.arange(10, dtype=torch.int64)
    cu_pad = torch.tensor([0, 5, 10], dtype=torch.int32)
    for tag, ap, kw, expect in (
        ("nonprefix_5tuple", (cos, sin, idx_pad, cu_pad, 5), {}, "swa_nonprefix_varlen_unsupported"),
        ("return_intermediates", (cos, sin), {"return_intermediates": True}, "return_intermediates"),
        ("pair_bias_rows", (cos, sin), {"inference_cache": {"pair_bias_rows": []}}, "inference_cache"),
        ("partial_rope", (cos[..., :2], sin[..., :2]), {}, "invalid_position_embeddings"),
    ):
        reset_dispatch_stats()
        with torch.no_grad():
            h_bad, _ = ef2_plugin._dispatch_esmfold2_atom_swa_call(
                swa, type(swa).forward, (q_l, c_l3, ap), kw, _invoke_fallback=False
            )
        assert h_bad is False, f"expected decline for {tag}"
        assert any(expect in k for k in get_dispatch_stats()["declines"]), (tag, get_dispatch_stats())


# ---------------------------------------------------------------------------
# 5. IgFold lucidrains InvariantPointAttention (fwd + bwd parity + guards)
# ---------------------------------------------------------------------------


class Rearrange(nn.Module):
    """Minimal einops.layers.torch.Rearrange equivalent without requiring einops."""

    def __init__(self, pattern: str) -> None:
        super().__init__()
        self.pattern = pattern
        self.axes_lengths: dict[str, int] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 3, 1, 2).reshape(x.shape[0] * x.shape[3], x.shape[1], x.shape[2])


class _IgFoldLucidrainsIPA(nn.Module):
    """Exact replica of Graylab/IgFold IPABlock.InvariantPointAttention."""

    def __init__(
        self,
        *,
        dim: int = 16,
        heads: int = 3,
        scalar_key_dim: int = 5,
        scalar_value_dim: int = 7,
        point_key_dim: int = 2,
        point_value_dim: int = 3,
        pairwise_repr_dim: int = 6,
        require_pairwise_repr: bool = True,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.heads = heads
        self.require_pairwise_repr = require_pairwise_repr
        num_attn_logits = 3 if require_pairwise_repr else 2
        self.scalar_attn_logits_scale = (num_attn_logits * scalar_key_dim) ** -0.5
        self.to_scalar_q = nn.Linear(dim, scalar_key_dim * heads, bias=False)
        self.to_scalar_k = nn.Linear(dim, scalar_key_dim * heads, bias=False)
        self.to_scalar_v = nn.Linear(dim, scalar_value_dim * heads, bias=False)
        self.point_weights = nn.Parameter(torch.randn(heads) * 0.4)
        self.point_attn_logits_scale = ((num_attn_logits * point_key_dim) * (9 / 2)) ** -0.5
        self.to_point_q = nn.Linear(dim, point_key_dim * heads * 3, bias=False)
        self.to_point_k = nn.Linear(dim, point_key_dim * heads * 3, bias=False)
        self.to_point_v = nn.Linear(dim, point_value_dim * heads * 3, bias=False)
        p_dim = pairwise_repr_dim if require_pairwise_repr else 0
        if require_pairwise_repr:
            self.pairwise_attn_logits_scale = num_attn_logits ** -0.5
            self.to_pairwise_attn_bias = nn.Sequential(
                nn.Linear(p_dim, heads), Rearrange("b ... h -> (b h) ...")
            )
        self.to_out = nn.Linear(heads * (scalar_value_dim + p_dim + point_value_dim * 4), dim)

    def forward(
        self,
        single_repr: torch.Tensor,
        pairwise_repr: torch.Tensor | None = None,
        *,
        rotations: torch.Tensor,
        translations: torch.Tensor,
        mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, _ = single_repr.shape
        h = self.heads
        qs = self.to_scalar_q(single_repr).view(b, n, h, -1).transpose(1, 2).reshape(b * h, n, -1)
        ks = self.to_scalar_k(single_repr).view(b, n, h, -1).transpose(1, 2).reshape(b * h, n, -1)
        vs = self.to_scalar_v(single_repr).view(b, n, h, -1).transpose(1, 2).reshape(b * h, n, -1)
        qp = self.to_point_q(single_repr).view(b, n, h, -1, 3).transpose(1, 2).reshape(b * h, n, -1, 3)
        kp = self.to_point_k(single_repr).view(b, n, h, -1, 3).transpose(1, 2).reshape(b * h, n, -1, 3)
        vp = self.to_point_v(single_repr).view(b, n, h, -1, 3).transpose(1, 2).reshape(b * h, n, -1, 3)
        r = rotations.unsqueeze(1).expand(b, h, n, 3, 3).reshape(b * h, n, 3, 3)
        t = translations.unsqueeze(1).expand(b, h, n, 3).reshape(b * h, n, 1, 3)
        qp = torch.einsum("bndc,bncr->bndr", qp, r) + t
        kp = torch.einsum("bndc,bncr->bndr", kp, r) + t
        vp = torch.einsum("bndc,bncr->bndr", vp, r) + t
        logits = torch.einsum("bid,bjd->bij", qs, ks) * self.scalar_attn_logits_scale
        diff = qp.unsqueeze(2) - kp.unsqueeze(1)
        pw = F.softplus(self.point_weights).view(1, h, 1, 1, 1).expand(b, h, 1, 1, 1).reshape(b * h, 1, 1, 1)
        logits = logits - 0.5 * ((diff ** 2).sum(-2) * pw * self.point_attn_logits_scale).sum(-1)
        if self.require_pairwise_repr:
            assert pairwise_repr is not None
            logits = logits + self.to_pairwise_attn_bias(pairwise_repr) * self.pairwise_attn_logits_scale
        if mask is not None:
            m2 = (mask.unsqueeze(-1) * mask.unsqueeze(-2)).unsqueeze(1).expand(b, h, n, n).reshape(b * h, n, n)
            logits = logits.masked_fill(~m2, -torch.finfo(logits.dtype).max)
        if key_padding_mask is not None:
            km = key_padding_mask.unsqueeze(1).unsqueeze(2).expand(b, h, n, n).reshape(b * h, n, n)
            logits = logits.masked_fill(~km, float("-inf"))
        attn = logits.softmax(dim=-1)
        out_s = torch.einsum("bij,bjd->bid", attn, vs).view(b, h, n, -1).transpose(1, 2).reshape(b, n, -1)
        out_p = torch.einsum("bij,bjdc->bidc", attn, vp)
        out_p = torch.einsum("bndc,bncr->bndr", out_p - t, r.transpose(-1, -2))
        out_pn = torch.sqrt((out_p ** 2).sum(-1) + self.eps).view(b, h, n, -1).transpose(1, 2).reshape(b, n, -1)
        out_p = out_p.view(b, h, n, -1, 3).transpose(1, 2).reshape(b, n, -1)
        parts = [out_s, out_p, out_pn]
        if self.require_pairwise_repr:
            assert pairwise_repr is not None
            op = torch.einsum("bhij,bijd->bhid", attn.view(b, h, n, n), pairwise_repr).transpose(1, 2).reshape(b, n, -1)
            parts.append(op)
        return self.to_out(torch.cat(parts, dim=-1))


def test_igfold_lucidrains_fwd_bwd_parity_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(505)
    gen = torch.Generator().manual_seed(505)
    b, n, dim, p_dim = 2, 5, 16, 6
    rot = _random_so3(b, n, gen)
    trans = torch.randn(b, n, 3, generator=gen) * 3.0
    kpm = torch.tensor([[True, True, True, False, False], [True, True, True, True, False]])
    all_true = torch.ones(b, n, dtype=torch.bool)

    for req_pair in (True, False):
        for use_mask, use_kpm in ((False, False), (False, True), (True, True)):
            mod = _IgFoldLucidrainsIPA(dim=dim, pairwise_repr_dim=p_dim, require_pairwise_repr=req_pair)
            assert ipa_plugin.detect_ipa_dialect(mod) == "igfold_lucidrains"
            s_ref = torch.randn(b, n, dim, generator=gen, requires_grad=True)
            z_ref = torch.randn(b, n, n, p_dim, generator=gen, requires_grad=True) if req_pair else None
            r_ref = rot.clone().requires_grad_(True)
            t_ref = trans.clone().requires_grad_(True)
            kw_ref: dict[str, Any] = {"rotations": r_ref, "translations": t_ref}
            if use_mask:
                kw_ref["mask"] = all_true
            if use_kpm:
                kw_ref["key_padding_mask"] = kpm
            y_ref = mod(s_ref, z_ref, **kw_ref)
            grad_y = torch.randn_like(y_ref)
            y_ref.backward(grad_y)
            ref_grads = {
                "s": s_ref.grad.detach().clone(),
                "r": r_ref.grad.detach().clone(),
                "t": t_ref.grad.detach().clone(),
                "z": z_ref.grad.detach().clone() if z_ref is not None else None,
                "pw": mod.point_weights.grad.detach().clone(),
            }

            mod.zero_grad(set_to_none=True)
            s_ad = s_ref.detach().clone().requires_grad_(True)
            z_ad = z_ref.detach().clone().requires_grad_(True) if req_pair else None
            r_ad = rot.clone().requires_grad_(True)
            t_ad = trans.clone().requires_grad_(True)
            kw_ad: dict[str, Any] = {"rotations": r_ad, "translations": t_ad}
            if use_mask:
                kw_ad["mask"] = all_true
            if use_kpm:
                kw_ad["key_padding_mask"] = kpm
            plan = ipa_plugin._prepare_ipa_dispatch(mod, "auto", "auto", False, (s_ad, z_ad), kw_ad)
            assert plan is not None and plan["dialect"] == "igfold_lucidrains"
            y_ad = ipa_plugin._run_ipa_plan(mod, plan)
            _assert_close(y_ad, y_ref.detach(), tol=1e-5, msg=f"igfold fwd pair={req_pair} m={use_mask} kpm={use_kpm}")
            y_ad.backward(grad_y)
            _assert_close(s_ad.grad, ref_grads["s"], tol=1e-4, msg="igfold grad s")
            _assert_close(r_ad.grad, ref_grads["r"], tol=1e-4, msg="igfold grad r")
            _assert_close(t_ad.grad, ref_grads["t"], tol=1e-4, msg="igfold grad t")
            _assert_close(mod.point_weights.grad, ref_grads["pw"], tol=1e-4, msg="igfold grad pw")
            if z_ad is not None:
                _assert_close(z_ad.grad, ref_grads["z"], tol=1e-4, msg="igfold grad z")

    # Declines: padded mask & all-False key_padding_mask row.
    mod = _IgFoldLucidrainsIPA(dim=dim, pairwise_repr_dim=p_dim, require_pairwise_repr=True)
    s = torch.randn(b, n, dim)
    z = torch.randn(b, n, n, p_dim)
    dec: list[str] = []
    padded_m = torch.tensor([[True, True, True, True, False], [True, True, True, True, True]])
    assert ipa_plugin._prepare_ipa_dispatch(mod, "auto", "auto", False, (s, z), {"rotations": rot, "translations": trans, "mask": padded_m}, decline_out=dec) is None
    assert "igfold_padded_mask_uniform_row_mismatch" in dec

    dec2: list[str] = []
    empty_kpm = kpm.clone()
    empty_kpm[1] = False
    assert ipa_plugin._prepare_ipa_dispatch(mod, "auto", "auto", False, (s, z), {"rotations": rot, "translations": trans, "key_padding_mask": empty_kpm}, decline_out=dec2) is None
    assert "igfold_empty_key_padding_mask" in dec2

    # Real bioemu & ImmuneBuilder shapes remain declined.
    for attrs in (
        ("dropout", "fc_out", "pair_bias", "pair_value", "point_key", "point_query", "point_value", "scalar_key", "scalar_query", "scalar_value", "trained_point_weight"),
        ("final_linear", "point_weight", "to_scalar_edge_attention_bias", "to_scalar_qkv", "to_vector_qk", "to_vector_v"),
    ):
        stub = nn.Module()
        for attr in attrs:
            setattr(stub, attr, nn.Identity())
        stub.forward = lambda *_a, **_kw: None  # type: ignore[method-assign]
        assert ipa_plugin.detect_ipa_dialect(stub) is None


# ---------------------------------------------------------------------------
# 6. AlphaFold 3 Haiku rewrite (PairFormerIteration, EvoformerIteration, Transformer)
# ---------------------------------------------------------------------------


def test_alphafold3_haiku_wave2_adapters_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    saved = (af3_plugin._AF3_FFI_EXPLICIT, af3_plugin._AF3_FFI_BACKEND, af3_plugin._AF3_FFI_REGISTERED)
    af3_plugin.unpatch_alphafold3()

    class _PFI:
        def __init__(self, with_single: bool = True, bfloat16: str = "all") -> None:
            self.with_single = with_single
            self.global_config = types.SimpleNamespace(bfloat16=bfloat16)

        def __call__(self, act, pair_mask, single_act=None, seq_mask=None):
            return (act, single_act) if self.with_single else act

    class _EvoIter:
        def __init__(self, op_flags: int = 0) -> None:
            self.global_config = types.SimpleNamespace(bfloat16="all")
            self._afm_cfg = {"op_flags": op_flags}

        def __call__(self, activations, masks):
            return {"msa": ("stock_m", activations["msa"]), "pair": ("stock_p", activations["pair"])}

    class _Evoformer:
        def __call__(self, batch, prev, target_feat, key):
            return {"stock_evo": True}

    class _Transformer:
        def __init__(self, num_blocks: int = 4, super_block_size: int = 2) -> None:
            self.global_config = types.SimpleNamespace(bfloat16="all")
            self.config = types.SimpleNamespace(num_blocks=num_blocks, super_block_size=super_block_size)

        def __call__(self, act, mask, single_cond, pair_cond):
            return ("stock_tr", act, mask, single_cond, pair_cond)

    orig_evoformer_call = _Evoformer.__call__
    tpu_seen: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class _MockTpu:
        name = "tpu"
        backend_name = "tpu"
        supports_coarse_trunk = False
        supports_fine_ops = True
        supports_af3_ops = True
        supported_precisions = ("exact",)

        def is_available(self) -> bool:
            return True

        def device_summary(self) -> str:
            return "v6e"

        def get_af3_ops(self) -> dict[str, Any]:
            def _disp(cname: str, inst: Any, *args: Any, **kw: Any) -> Any:
                tpu_seen.append((cname, args, dict(kw)))
                if cname == "PairformerIteration":
                    return (None if args[0] is None else ("s_out", args[0]), ("z_out", args[1]))
                if cname == "MsaModule":
                    return (("m_out", args[0]), ("z_out", args[1]))
                return f"a_out:{args[0]}:{kw.get('seq_mask')}:{kw.get('z_in')}"

            return {"dispatch": _disp}

    monkeypatch.setitem(sys.modules, "ariax_formers.tpu.backend", types.SimpleNamespace(get_tpu_af2_backend=lambda: _MockTpu()))
    monkeypatch.setenv("AFM_BACKEND", "tpu")
    _install_module_tree(monkeypatch, "alphafold3.model.network.modules", {"PairFormerIteration": _PFI, "EvoformerIteration": _EvoIter})
    _install_module_tree(monkeypatch, "alphafold3.model.network.evoformer", {"Evoformer": _Evoformer})

    try:
        # Patch before diffusion_transformer is imported, then verify incremental patch on late import.
        r1 = af3_plugin.patch_alphafold3()
        assert r1.active is True
        assert _Evoformer.__call__ is orig_evoformer_call

        _install_module_tree(monkeypatch, "alphafold3.model.network.diffusion_transformer", {"Transformer": _Transformer})
        r2 = af3_plugin.patch_alphafold3()
        assert r2.active is True
        assert "alphafold3.model.network.diffusion_transformer.Transformer.__call__" in r2.patched_symbols
        assert _Evoformer.__call__ is orig_evoformer_call

        # PairFormerIteration with_single=True -> pair-first (z_out, s_out).
        assert _PFI(with_single=True)("Z", "PM", "S", "SM") == (("z_out", "Z"), ("s_out", "S"))
        # PairFormerIteration with_single=False -> z_out only.
        assert _PFI(with_single=False)("Z", "PM") == ("z_out", "Z")
        # GlobalConfig.bfloat16 != "all" declines.
        reset_dispatch_stats()
        assert _PFI(with_single=True, bfloat16="none")("Z", "PM", "S", "SM") == ("Z", "S")
        assert any("non_bfloat16_config" in k for k in get_dispatch_stats()["declines"])

        # EvoformerIteration dict in/out + OPM ordering mismatch decline.
        af3_ok_evo_flags = (
            af3_plugin.AFM_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE
            | af3_plugin.AFM_PF_FLAG_OPM_HAS_OUT_BIAS
        )
        assert _EvoIter(op_flags=af3_ok_evo_flags)({"msa": "M", "pair": "Z"}, {"msa": "MM", "pair": "PM"}) == {
            "msa": ("m_out", "M"),
            "pair": ("z_out", "Z"),
        }
        reset_dispatch_stats()
        bad_evo = _EvoIter(op_flags=af3_plugin.AFM_PF_FLAG_MSA_OPM_AFTER_PWA)
        assert bad_evo({"msa": "M", "pair": "Z"}, {"msa": "MM", "pair": "PM"})["msa"] == ("stock_m", "M")
        assert any("opm_after_pwa_mismatch" in k for k in get_dispatch_stats()["declines"])

        # Transformer maps mask -> seq_mask and pair_cond -> z_in.
        assert _Transformer(4, 2)("A", "SM", "SC", "PC") == "a_out:A:SM:PC"
        # pair_cond=None and invalid super_block_size decline.
        reset_dispatch_stats()
        assert _Transformer(4, 2)("A", "SM", "SC", None)[0] == "stock_tr"
        assert any("missing_pair_cond" in k for k in get_dispatch_stats()["declines"])
        reset_dispatch_stats()
        assert _Transformer(5, 2)("A", "SM", "SC", "PC")[0] == "stock_tr"
        assert any("invalid_super_block_size" in k for k in get_dispatch_stats()["declines"])

        # build_af3_pairformer_config sets verified AF3 flags (OPM_BIAS_AFTER_MEAN=0, MSA_OPM_AFTER_PWA=0).
        cfg = af3_plugin.build_af3_pairformer_config(seq_len=32, n_blocks=4)
        fl = cfg["op_flags"]
        assert fl & af3_plugin.AFM_PF_FLAG_TRANS_SWIGLU
        assert fl & af3_plugin.AFM_PF_FLAG_SINGLE_APB
        assert fl & af3_plugin.AFM_PF_FLAG_SINGLE_Q_BIAS
        assert fl & af3_plugin.AFM_PF_FLAG_TRIMUL_IN_SWAP_AB
        assert not (fl & af3_plugin.AFM_PF_FLAG_OPM_BIAS_AFTER_MEAN)
        assert not (fl & af3_plugin.AFM_PF_FLAG_MSA_OPM_AFTER_PWA)

        # Clean unpatch restores everything.
        af3_plugin.unpatch_alphafold3()
        assert _PFI(with_single=True)("Z", "PM", "S", "SM") == ("Z", "S")
        assert _Transformer(4, 2)("A", "SM", "SC", "PC")[0] == "stock_tr"
    finally:
        af3_plugin.unpatch_alphafold3()
        af3_plugin._AF3_FFI_EXPLICIT, af3_plugin._AF3_FFI_BACKEND, af3_plugin._AF3_FFI_REGISTERED = saved


# ---------------------------------------------------------------------------
# 7. BoltzGen MSAModule (miniformer_blocks=False + precomputed + declines)
# ---------------------------------------------------------------------------


class _BoltzGenOPM(nn.Module):
    def __init__(self, c_in: int, c_hidden: int, c_out: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(c_in)
        self.proj_a = nn.Linear(c_in, c_hidden, bias=False)
        self.proj_b = nn.Linear(c_in, c_hidden, bias=False)
        self.proj_o = nn.Linear(c_hidden * c_hidden, c_out, bias=True)

    def forward(self, m: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.norm(m)
        mf = mask.unsqueeze(-1).to(dtype=x.dtype)
        a = self.proj_a(x) * mf
        b = self.proj_b(x) * mf
        outer = torch.einsum("bsic,bsjd->bijcd", a, b).reshape(m.shape[0], m.shape[2], m.shape[2], -1)
        denom = torch.einsum("bsi,bsj->bij", mask.float(), mask.float()).clamp(min=1.0).unsqueeze(-1)
        return self.proj_o((outer.float() / denom).to(dtype=m.dtype))


class _BoltzGenPWA(nn.Module):
    def __init__(self, c_m: int, c_z: int, num_heads: int, c_hidden: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.c_hidden = c_hidden
        self.norm_m = nn.LayerNorm(c_m)
        self.norm_z = nn.LayerNorm(c_z)
        self.proj_v = nn.Linear(c_m, num_heads * c_hidden, bias=False)
        self.proj_g = nn.Linear(c_m, num_heads * c_hidden, bias=False)
        self.proj_z = nn.Linear(c_z, num_heads, bias=False)
        self.proj_o = nn.Linear(num_heads * c_hidden, c_m, bias=False)

    def forward(self, m: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, s, n, _ = m.shape
        h, d = self.num_heads, self.c_hidden
        mn = self.norm_m(m)
        v = self.proj_v(mn).view(b, s, n, h, d)
        g = torch.sigmoid(self.proj_g(mn)).view(b, s, n, h, d)
        logits = self.proj_z(self.norm_z(z)).permute(0, 3, 1, 2)
        logits = logits + (1.0 - mask.to(dtype=logits.dtype)).unsqueeze(1) * (-1e6)
        w = torch.softmax(logits.float(), dim=-1).to(dtype=v.dtype)
        out = torch.einsum("bhij,bsjhd->bsihd", w, v) * g
        return self.proj_o(out.reshape(b, s, n, h * d))


class _BoltzGenMSALayer(nn.Module):
    def __init__(self, c_m: int = 16, c_z: int = 32, c_mid: int = 32, h_tri: int = 2, d_tri: int = 8, c_opm: int = 4, h_msa: int = 2, d_msa: int = 8, miniformer: bool = False) -> None:
        super().__init__()
        self.pair_weighted_averaging = _BoltzGenPWA(c_m, c_z, h_msa, d_msa)
        self.msa_transition = _SwiGLUTransition(c_m, 2 * c_m, packed=False)
        self.outer_product_mean = _BoltzGenOPM(c_m, c_opm, c_z)
        pf = nn.Module()
        pf.z_post_norm = nn.Identity()
        pf.s_post_norm = nn.Identity()
        pf.tri_mul_out = _FusedTriMul(c_z, c_mid, "outgoing")
        pf.tri_mul_in = _FusedTriMul(c_z, c_mid, "incoming")
        pf.tri_att_start = _TriAttn(c_z, h_tri, d_tri, starting=True, mask_bias=-1e6)
        pf.tri_att_end = _TriAttn(c_z, h_tri, d_tri, starting=False, mask_bias=-1e6)
        pf.transition_z = _SwiGLUTransition(c_z, 2 * c_z, packed=False)
        if miniformer:
            pf.triangular = nn.Identity()
        self.pairformer_layer = pf

    def forward(self, z: torch.Tensor, m: torch.Tensor, token_mask: torch.Tensor, msa_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = m + self.pair_weighted_averaging(m, z, token_mask)
        m = m + self.msa_transition(m)
        z = z + self.outer_product_mean(m, msa_mask)
        pf = self.pairformer_layer
        z = z + pf.tri_mul_out(z, token_mask)
        z = z + pf.tri_mul_in(z, token_mask)
        z = z + pf.tri_att_start(z, token_mask)
        z = z + pf.tri_att_end(z, token_mask)
        z = z + pf.transition_z(z)
        return z, m


class _BoltzGenMSAModule(nn.Module):
    def __init__(
        self,
        c_m: int = 16,
        c_z: int = 32,
        c_emb: int = 12,
        use_paired: bool = False,
        miniformer_blocks: bool = False,
        num_tokens: int = 4,
    ) -> None:
        super().__init__()
        self.use_paired_feature = use_paired
        self.subsample_msa = False
        self.msa_blocks = 1
        self.num_tokens = num_tokens
        msa_in = num_tokens + 2 + (1 if use_paired else 0)
        self.msa_proj = nn.Linear(msa_in, c_m, bias=False)
        self.s_proj = nn.Linear(c_emb, c_m, bias=False)
        self.layers = nn.ModuleList([_BoltzGenMSALayer(c_m=c_m, c_z=c_z, miniformer=miniformer_blocks)])

    def forward(
        self,
        z: torch.Tensor,
        emb: torch.Tensor,
        feats: dict[str, torch.Tensor],
        precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if precomputed is not None:
            m, token_mask, msa_mask = precomputed
        else:
            msa_raw = feats["msa"]
            if not msa_raw.is_floating_point():
                msa_oh = F.one_hot(msa_raw.long(), num_classes=self.num_tokens).to(dtype=self.msa_proj.weight.dtype)
            else:
                msa_oh = msa_raw.to(dtype=self.msa_proj.weight.dtype)
            parts = [
                msa_oh,
                feats["has_deletion"].unsqueeze(-1).to(dtype=msa_oh.dtype),
                feats["deletion_value"].unsqueeze(-1).to(dtype=msa_oh.dtype),
            ]
            if self.use_paired_feature:
                parts.append(feats["msa_paired"].unsqueeze(-1).to(dtype=msa_oh.dtype))
            m = self.msa_proj(torch.cat(parts, dim=-1)) + self.s_proj(emb).unsqueeze(1)
            tp = feats["token_pad_mask"].float()
            token_mask = tp.unsqueeze(-1) * tp.unsqueeze(-2)
            msa_mask = feats["msa_mask"].float()
        for layer in self.layers:
            z, m = layer(z, m, token_mask, msa_mask)
        return z


def test_boltzgen_msa_parity_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(606)
    afm_backends.reset_backend_caches()

    _install_module_tree(monkeypatch, "boltzgen.model.modules.trunk", {"MSAModule": _BoltzGenMSAModule})
    bg_plugin.unpatch_boltzgen()
    orig_bg_fwd = _BoltzGenMSAModule.forward
    try:
        b, s_msa, n, c_z, c_m, c_emb = 1, 3, 4, 32, 16, 12
        z = torch.randn(b, n, n, c_z) * 0.05
        emb = torch.randn(b, n, c_emb) * 0.1
        for paired in (False, True):
            # Always unpatch BEFORE computing reference so iteration 2 never compares adapter against itself.
            bg_plugin.unpatch_boltzgen()
            assert _BoltzGenMSAModule.forward is orig_bg_fwd
            mod = _freeze(_BoltzGenMSAModule(c_m=c_m, c_z=c_z, c_emb=c_emb, use_paired=paired))
            feats: dict[str, torch.Tensor] = {
                "msa": torch.randint(0, 4, (b, s_msa, n), dtype=torch.long),
                "has_deletion": torch.rand(b, s_msa, n),
                "deletion_value": torch.rand(b, s_msa, n),
                "msa_mask": torch.ones(b, s_msa, n),
                "token_pad_mask": torch.ones(b, n),
            }
            if paired:
                feats["msa_paired"] = torch.randint(0, 2, (b, s_msa, n)).float()
            m_pre = torch.randn(b, s_msa, n, c_m) * 0.1
            tm_pre = torch.ones(b, n, n)
            mm_pre = torch.ones(b, s_msa, n)
            with torch.no_grad():
                ref_dict = mod(z, emb, feats)
                ref_pre = mod(z, emb, feats, precomputed=(m_pre, tm_pre, mm_pre))

            res = bg_plugin.patch_boltzgen()
            assert res.active is True
            reset_dispatch_stats()
            with torch.no_grad():
                got_dict = mod(z, emb, feats)
            assert get_dispatch_stats()["total_dispatches"] == 1
            _assert_close(got_dict, ref_dict, tol=1e-4, msg=f"boltzgen msa dict paired={paired}")

            reset_dispatch_stats()
            with torch.no_grad():
                got_pre = mod(z, emb, feats, precomputed=(m_pre, tm_pre, mm_pre))
            assert get_dispatch_stats()["total_dispatches"] == 1
            _assert_close(got_pre, ref_pre, tol=1e-4, msg=f"boltzgen msa precomputed paired={paired}")

        # Explicit declines: miniformer_blocks=True, malformed precomputed, zero mask_sum.
        mod_mf = _freeze(_BoltzGenMSAModule(miniformer_blocks=True))
        ok_mf, reason_mf = bg_plugin.check_boltzgen_msa_compatibility(mod_mf)
        assert ok_mf is False and reason_mf == "miniformer_blocks_in_msa_unsupported"

        mod_ok = _freeze(_BoltzGenMSAModule())
        feats_ok = {
            "msa": torch.randint(0, 4, (b, s_msa, n), dtype=torch.long),
            "has_deletion": torch.rand(b, s_msa, n),
            "deletion_value": torch.rand(b, s_msa, n),
            "msa_mask": torch.ones(b, s_msa, n),
            "token_pad_mask": torch.ones(b, n),
        }
        reset_dispatch_stats()
        with torch.no_grad(), pytest.raises(ValueError, match="not enough values to unpack"):
            mod_ok(z, emb, feats_ok, precomputed=(torch.randn(b, s_msa, n, c_m), torch.ones(b, n, n)))  # type: ignore[arg-type]
        assert any("invalid_precomputed" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()

        mm_zero = torch.ones(b, s_msa, n)
        mm_zero[:, :, 0] = 0.0
        reset_dispatch_stats()
        with torch.no_grad():
            mod_ok(z, emb, feats_ok, precomputed=(torch.randn(b, s_msa, n, c_m), torch.ones(b, n, n), mm_zero))
        assert any("opm_zero_mask_sum_unsupported" in k for k in get_dispatch_stats()["declines"])
    finally:
        bg_plugin.unpatch_boltzgen()


# ---------------------------------------------------------------------------
# 8. DISCO PairformerStack, DiffusionTransformer, AtomTransformer
# ---------------------------------------------------------------------------


def test_disco_adapters_parity_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(707)
    afm_backends.reset_backend_caches()

    class _DiscoPFBlock(nn.Module):
        def __init__(self, c_z: int = 128, c_s: int = 384, c_mid: int = 64, h_tri: int = 4, d_tri: int = 32, h_s: int = 16) -> None:
            super().__init__()
            self.tri_mul_out = _SplitTriMul(c_z, c_mid, outgoing=True)
            self.tri_mul_in = _SplitTriMul(c_z, c_mid, outgoing=False)
            self.tri_att_start = _TriAttn(c_z, h_tri, d_tri, starting=True)
            self.tri_att_end = _TriAttn(c_z, h_tri, d_tri, starting=False)
            self.pair_transition = _SwiGLUTransition(c_z, 2 * c_z, protenix_names=True)
            self.attention_pair_bias = _PairAPB(c_s, c_z, h_s, q_bias=True)
            self.single_transition = _SwiGLUTransition(c_s, 2 * c_s, protenix_names=True)

        def forward(self, s: torch.Tensor, z: torch.Tensor, pair_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
            z = z + self.tri_mul_out(z, pair_mask)
            z = z + self.tri_mul_in(z, pair_mask)
            z = z + self.tri_att_start(z, pair_mask)
            z = z + self.tri_att_end(z, pair_mask)
            z = z + self.pair_transition(z)
            s = s + self.attention_pair_bias(s, z)
            s = s + self.single_transition(s)
            return s, z

    class _DiscoPairformerStack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_DiscoPFBlock()])

        def forward(
            self,
            s: torch.Tensor,
            z: torch.Tensor,
            pair_mask: torch.Tensor | None,
            use_memory_efficient_kernel: bool = False,
            use_deepspeed_evo_attention: bool = False,
            use_lma: bool = False,
            inplace_safe: bool = False,
            chunk_size: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del use_memory_efficient_kernel, use_deepspeed_evo_attention, use_lma, inplace_safe, chunk_size
            for blk in self.blocks:
                s, z = blk(s, z, pair_mask)
            return s, z

    class _DiscoAdaLN(nn.Module):
        def __init__(self, c_a: int, c_s: int) -> None:
            super().__init__()
            self.layernorm_a = nn.LayerNorm(c_a, elementwise_affine=False, eps=1e-5)
            self.layernorm_s = nn.LayerNorm(c_s, elementwise_affine=True, bias=False, eps=1e-5)
            self.linear_s = nn.Linear(c_s, c_a, bias=True)
            self.linear_nobias_s = nn.Linear(c_s, c_a, bias=False)

        def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            sn = self.layernorm_s(s)
            return torch.sigmoid(self.linear_s(sn)) * self.layernorm_a(a) + self.linear_nobias_s(sn)

    class _DiscoDiffBlock(nn.Module):
        def __init__(self, c_a: int, c_s: int, c_z: int, n_heads: int) -> None:
            super().__init__()
            self.n_heads = n_heads
            apb = nn.Module()
            apb.has_s = True
            apb.n_heads = n_heads
            apb.adaln = _DiscoAdaLN(c_a, c_s)
            apb.layernorm_z = nn.LayerNorm(c_z, bias=False, eps=1e-5)
            apb.linear_nobias_z = nn.Linear(c_z, n_heads, bias=False)
            attn = nn.Module()
            attn.no_heads = n_heads
            attn.c_hidden = c_a // n_heads
            attn.linear_q = nn.Linear(c_a, c_a, bias=True)
            attn.linear_k = nn.Linear(c_a, c_a, bias=False)
            attn.linear_v = nn.Linear(c_a, c_a, bias=False)
            attn.linear_g = nn.Linear(c_a, c_a, bias=False)
            attn.linear_o = nn.Linear(c_a, c_a, bias=False)
            apb.attention = attn
            apb.linear_a_last = nn.Linear(c_s, c_a, bias=True)
            self.attention_pair_bias = apb
            ct = nn.Module()
            ct.adaln = _DiscoAdaLN(c_a, c_s)
            ct.linear_nobias_a1 = nn.Linear(c_a, 2 * c_a, bias=False)
            ct.linear_nobias_a2 = nn.Linear(c_a, 2 * c_a, bias=False)
            ct.linear_nobias_b = nn.Linear(2 * c_a, c_a, bias=False)
            ct.linear_s = nn.Linear(c_s, c_a, bias=True)
            self.conditioned_transition_block = ct

        def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            apb = self.attention_pair_bias
            at = apb.attention
            h = apb.adaln(a, s)
            bsz, n, _ = h.shape
            nh, dh = at.no_heads, at.c_hidden
            q = at.linear_q(h).view(bsz, n, nh, dh).transpose(1, 2)
            k = at.linear_k(h).view(bsz, n, nh, dh).transpose(1, 2)
            v = at.linear_v(h).view(bsz, n, nh, dh).transpose(1, 2)
            g = torch.sigmoid(at.linear_g(h)).view(bsz, n, nh, dh).transpose(1, 2)
            bias = apb.linear_nobias_z(apb.layernorm_z(z)).permute(0, 3, 1, 2)
            w = torch.softmax((torch.einsum("bhid,bhjd->bhij", q, k) * (dh ** -0.5) + bias).float(), dim=-1).to(dtype=v.dtype)
            ao = at.linear_o((torch.einsum("bhij,bhjd->bhid", w, v) * g).transpose(1, 2).reshape(bsz, n, nh * dh))
            a = a + torch.sigmoid(apb.linear_a_last(s)) * ao
            ct = self.conditioned_transition_block
            hc = ct.adaln(a, s)
            a = a + torch.sigmoid(ct.linear_s(s)) * ct.linear_nobias_b(F.silu(ct.linear_nobias_a1(hc)) * ct.linear_nobias_a2(hc))
            return a, s, z

    class _DiscoDiffTransformer(nn.Module):
        def __init__(self, c_a: int = 32, c_s: int = 24, c_z: int = 16, n_blocks: int = 1, n_heads: int = 4) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_DiscoDiffBlock(c_a, c_s, c_z, n_heads) for _ in range(n_blocks)])

        def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor, n_queries: int | None = None, n_keys: int | None = None, inplace_safe: bool = False, chunk_size: int | None = None) -> torch.Tensor:
            del n_queries, n_keys, inplace_safe, chunk_size
            for blk in self.blocks:
                a, s, z = blk(a, s, z)
            return a

    class _DiscoAtomTransformer(nn.Module):
        def __init__(self, c_atom: int = 32, c_atompair: int = 16, n_blocks: int = 1, n_heads: int = 4, n_queries: int = 32, n_keys: int = 128) -> None:
            super().__init__()
            self.n_queries = n_queries
            self.n_keys = n_keys
            self.diffusion_transformer = _DiscoDiffTransformer(c_atom, c_atom, c_atompair, n_blocks, n_heads)

        def forward(self, q: torch.Tensor, c: torch.Tensor, p: torch.Tensor, inplace_safe: bool = False, chunk_size: int | None = None) -> torch.Tensor:
            del inplace_safe, chunk_size
            # Reference 32x128 local window self-attention (exact match for atom_transformer_fwd, kv_mode="none").
            bsz, n_atoms, c_a = q.shape
            n_blk = n_atoms // self.n_queries
            x = q
            for blk in self.diffusion_transformer.blocks:
                apb = blk.attention_pair_bias
                at = apb.attention
                nh, dh = at.no_heads, at.c_hidden
                h = apb.adaln(x, c)
                q_all = at.linear_q(h).view(bsz, n_atoms, nh, dh)
                g_all = torch.sigmoid(at.linear_g(h)).view(bsz, n_atoms, nh, dh)
                k_all = at.linear_k(h).view(bsz, n_atoms, nh, dh)
                v_all = at.linear_v(h).view(bsz, n_atoms, nh, dh)
                # Match DISCO rearrange_qk_to_dense_trunk: pad_left=(n_keys-n_queries)//2, OOB keys masked to -inf.
                bias = apb.linear_nobias_z(apb.layernorm_z(p)).permute(0, 1, 4, 2, 3)
                pad_left = (self.n_keys - self.n_queries) // 2
                k_arange = torch.arange(self.n_keys, device=q.device, dtype=torch.long)
                out_chunks = []
                for w in range(n_blk):
                    ks = w * self.n_queries - pad_left
                    k_idx = k_arange + ks
                    k_valid = (k_idx >= 0) & (k_idx < n_atoms)
                    k_safe = k_idx.clamp(0, n_atoms - 1)
                    q_w = q_all[:, w * self.n_queries : (w + 1) * self.n_queries]
                    g_w = g_all[:, w * self.n_queries : (w + 1) * self.n_queries]
                    k_w = k_all[:, k_safe]
                    v_w = v_all[:, k_safe]
                    logits_w = (torch.einsum("bqhd,bkhd->bhqk", q_w, k_w) * (dh ** -0.5) + bias[:, w]).masked_fill(
                        ~k_valid.view(1, 1, 1, self.n_keys), float("-inf")
                    )
                    w_attn = torch.softmax(logits_w.float(), dim=-1).to(dtype=v_w.dtype)
                    out_chunks.append((torch.einsum("bhqk,bkhd->bqhd", w_attn, v_w) * g_w).reshape(bsz, self.n_queries, c_a))
                ao = torch.cat(out_chunks, dim=1)
                x = x + torch.sigmoid(apb.linear_a_last(c)) * at.linear_o(ao)
                ct = blk.conditioned_transition_block
                hc = ct.adaln(x, c)
                x = x + torch.sigmoid(ct.linear_s(c)) * ct.linear_nobias_b(F.silu(ct.linear_nobias_a1(hc)) * ct.linear_nobias_a2(hc))
            return x

    _install_module_tree(monkeypatch, "disco.model.modules.pairformer", {"PairformerStack": _DiscoPairformerStack})
    _install_module_tree(monkeypatch, "disco.model.modules.transformer", {"DiffusionTransformer": _DiscoDiffTransformer, "AtomTransformer": _DiscoAtomTransformer})
    px_plugin.unpatch_protenix()
    orig_pf_fwd = _DiscoPairformerStack.forward
    try:
        pf = _freeze(_DiscoPairformerStack())
        dt = _freeze(_DiscoDiffTransformer())
        at = _freeze(_DiscoAtomTransformer())
        s_pf = torch.randn(1, 4, 384) * 0.05
        z_pf = torch.randn(1, 4, 4, 128) * 0.05
        pm = torch.ones(1, 4, 4)
        a_dt = torch.randn(1, 4, 32)
        s_dt = torch.randn(1, 4, 24)
        z_dt = torch.randn(1, 4, 4, 16)
        q_at = torch.randn(1, 128, 32)
        c_at = torch.randn(1, 128, 32)
        p_at = torch.randn(1, 4, 32, 128, 16)

        with torch.no_grad():
            ref_s_m, ref_z_m = pf(s_pf, z_pf, pm)
            ref_s_n, ref_z_n = pf(s_pf, z_pf, None)
            ref_dt = dt(a_dt, s_dt, z_dt)
            ref_at = at(q_at, c_at, p_at)

        res = px_plugin.patch_protenix()
        assert res.active is True

        # PairformerStack with mask & pair_mask=None.
        for tag, pm_arg, rs, rz in (("masked", pm, ref_s_m, ref_z_m), ("pair_mask=None", None, ref_s_n, ref_z_n)):
            reset_dispatch_stats()
            with torch.no_grad():
                gs, gz = pf(s_pf, z_pf, pm_arg)
            assert get_dispatch_stats()["total_dispatches"] == 1, f"disco pf {tag}: {get_dispatch_stats()}"
            _assert_close(gs, rs, tol=1e-4, msg=f"disco pf {tag} s")
            _assert_close(gz, rz, tol=1e-4, msg=f"disco pf {tag} z")

        # DiffusionTransformer & AtomTransformer (default_kv_mode="none").
        reset_dispatch_stats()
        with torch.no_grad():
            got_dt = dt(a_dt, s_dt, z_dt)
        assert get_dispatch_stats()["total_dispatches"] == 1, get_dispatch_stats()
        _assert_close(got_dt, ref_dt, tol=1e-4, msg="disco dt")

        reset_dispatch_stats()
        with torch.no_grad():
            got_at = at(q_at, c_at, p_at)
        assert get_dispatch_stats()["total_dispatches"] == 1, get_dispatch_stats()
        _assert_close(got_at, ref_at, tol=1e-4, msg="disco at")

        # Declines on use_deepspeed_evo_attention=True & use_lma=True.
        for bad_kw in ({"use_deepspeed_evo_attention": True}, {"use_lma": True}):
            reset_dispatch_stats()
            with torch.no_grad():
                pf(s_pf, z_pf, pm, **bad_kw)
            assert get_dispatch_stats()["total_dispatches"] == 0
            assert get_dispatch_stats()["total_declines"] >= 1

        px_plugin.unpatch_protenix()
        assert _DiscoPairformerStack.forward is orig_pf_fwd
    finally:
        px_plugin.unpatch_protenix()


# ---------------------------------------------------------------------------
# 9. Wave 2.5 Audit Regression Suite (Findings #1 through #19)
# ---------------------------------------------------------------------------


def _make_mol1_stack_cls(*, require_pair_mask: bool = False, record_kw: list[dict[str, Any]] | None = None):
    class _PMBlk(nn.Module):
        def __init__(self, c_z: int = 448, c_mid: int = 64) -> None:
            super().__init__()
            self.tri_mul_out = _SplitTriMul(c_z, c_mid, outgoing=True)
            self.tri_mul_in = _SplitTriMul(c_z, c_mid, outgoing=False)
            self.pair_transition = _SwiGLUTransition(c_z, 2 * c_z, protenix_names=True)

        def forward(
            self,
            s: torch.Tensor | None,
            z: torch.Tensor,
            pair_mask: torch.Tensor | None = None,
            **kw: Any,
        ) -> tuple[torch.Tensor | None, torch.Tensor]:
            if record_kw is not None:
                record_kw.append({"stage": 1, "pair_mask": pair_mask, **kw})
            z = z + self.tri_mul_out(z, pair_mask)
            z = z + self.tri_mul_in(z, pair_mask)
            z = z + self.pair_transition(z)
            return s, z

    class _PMBlkReqPM(_PMBlk):
        def forward(  # type: ignore[override]
            self,
            s: torch.Tensor | None,
            z: torch.Tensor,
            pair_mask: torch.Tensor | None,
        ) -> tuple[torch.Tensor | None, torch.Tensor]:
            if record_kw is not None:
                record_kw.append({"stage": 1, "pair_mask": pair_mask})
            z = z + self.tri_mul_out(z, pair_mask)
            z = z + self.tri_mul_in(z, pair_mask)
            z = z + self.pair_transition(z)
            return s, z

    class _PFBlk(nn.Module):
        def __init__(self, c_z: int = 320, c_s: int = 64, c_mid: int = 64, h_tri: int = 2, d_tri: int = 16, h_s: int = 4, with_single: bool = True) -> None:
            super().__init__()
            self.tri_mul_out = _SplitTriMul(c_z, c_mid, outgoing=True)
            self.tri_mul_in = _SplitTriMul(c_z, c_mid, outgoing=False)
            self.tri_att_start = _TriAttn(c_z, h_tri, d_tri, starting=True)
            self.tri_att_end = _TriAttn(c_z, h_tri, d_tri, starting=False)
            self.tri_att_end.starting = True
            self.pair_transition = _SwiGLUTransition(c_z, 2 * c_z, protenix_names=True)
            self.with_single = with_single
            if with_single:
                self.attention_pair_bias = _PairAPB(c_s, c_z, h_s, q_bias=True)
                self.single_transition = _SwiGLUTransition(c_s, 2 * c_s, protenix_names=True)

        def forward(
            self,
            s: torch.Tensor | None,
            z: torch.Tensor,
            pair_mask: torch.Tensor | None = None,
            **kw: Any,
        ) -> tuple[torch.Tensor | None, torch.Tensor]:
            if record_kw is not None:
                record_kw.append({"stage": 2, "pair_mask": pair_mask, **kw})
            z = z + self.tri_mul_out(z, pair_mask)
            z = z + self.tri_mul_in(z, pair_mask)
            z = z + self.tri_att_start(z, pair_mask)
            z = z + self.tri_att_end(z, pair_mask)
            z = z + self.pair_transition(z)
            if self.with_single and s is not None:
                s = s + self.attention_pair_bias(s, z)
                s = s + self.single_transition(s)
            return s, z

    class _PFBlkReqPM(_PFBlk):
        def forward(  # type: ignore[override]
            self,
            s: torch.Tensor | None,
            z: torch.Tensor,
            pair_mask: torch.Tensor | None,
        ) -> tuple[torch.Tensor | None, torch.Tensor]:
            if record_kw is not None:
                record_kw.append({"stage": 2, "pair_mask": pair_mask})
            z = z + self.tri_mul_out(z, pair_mask)
            z = z + self.tri_mul_in(z, pair_mask)
            z = z + self.tri_att_start(z, pair_mask)
            z = z + self.tri_att_end(z, pair_mask)
            z = z + self.pair_transition(z)
            if self.with_single and s is not None:
                s = s + self.attention_pair_bias(s, z)
                s = s + self.single_transition(s)
            return s, z

    class _WidthAdapter(nn.Module):
        def __init__(self, in_z: int, out_z: int) -> None:
            super().__init__()
            self.pair_adapter = nn.Linear(in_z, out_z, bias=False)

        def forward(self, s: torch.Tensor | None, z: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
            return s, self.pair_adapter(z)

    class _Stack(nn.Module):
        def __init__(self, with_single: bool = True) -> None:
            super().__init__()
            b1 = _PMBlkReqPM(448, 64) if require_pair_mask else _PMBlk(448, 64)
            b2 = _PFBlkReqPM(320, 64, 64, with_single=with_single) if require_pair_mask else _PFBlk(320, 64, 64, with_single=with_single)
            self.blocks = nn.ModuleList([b1, b2])
            self.adapters = nn.ModuleDict(
                {
                    "before_block_1": _WidthAdapter(448, 320),
                    "after_blocks": _WidthAdapter(320, 448),
                }
            )

        def forward(
            self,
            s: torch.Tensor | None,
            z: torch.Tensor,
            pair_mask: torch.Tensor | None = None,
            triangle_multiplicative: str = "torch",
            triangle_attention: str = "torch",
            inplace_safe: bool = False,
            chunk_size: int | None = None,
            pairmixer_transition_chunk_size: int | None = None,
            pairformer_transition_chunk_size: int | None = None,
        ) -> tuple[torch.Tensor | None, torch.Tensor]:
            bkw: dict[str, Any] = {
                "triangle_multiplicative": triangle_multiplicative,
                "triangle_attention": triangle_attention,
                "inplace_safe": inplace_safe,
                "chunk_size": chunk_size,
            }
            if record_kw is not None:
                record_kw.append(
                    {
                        "stage": "orig_stack",
                        "pair_mask": pair_mask,
                        **bkw,
                        "pairmixer_transition_chunk_size": pairmixer_transition_chunk_size,
                        "pairformer_transition_chunk_size": pairformer_transition_chunk_size,
                    }
                )
            if require_pair_mask:
                s, z = self.blocks[0](s, z, pair_mask=pair_mask)
                s, z = self.adapters["before_block_1"](s, z)
                s, z = self.blocks[1](s, z, pair_mask=pair_mask)
            else:
                s, z = self.blocks[0](s, z, pair_mask=pair_mask, pair_transition_chunk_size=pairmixer_transition_chunk_size, **bkw)
                s, z = self.adapters["before_block_1"](s, z)
                s, z = self.blocks[1](s, z, pair_mask=pair_mask, pair_transition_chunk_size=pairformer_transition_chunk_size, **bkw)
            s, z = self.adapters["after_blocks"](s, z)
            return s, z

    return _Stack


def _assert_no_cache_or_hooks(root: nn.Module, label: str) -> None:
    from ariax_formers.torch.weight_cache import (
        GLOBAL_BOLTZGEN_TENSOR_CACHE,
        GLOBAL_TORCH_SLAB_CACHE,
    )

    for sub in root.modules():
        assert sub not in GLOBAL_TORCH_SLAB_CACHE._store, f"{label}: slab entry left on {type(sub).__name__}"
        assert sub not in GLOBAL_BOLTZGEN_TENSOR_CACHE._store, f"{label}: bg tensor entry left on {type(sub).__name__}"
        assert not getattr(sub, "_load_state_dict_pre_hooks", None), (
            f"{label}: _load_state_dict_pre_hooks left on {type(sub).__name__}"
        )
        assert not getattr(sub, "_load_state_dict_post_hooks", None), (
            f"{label}: _load_state_dict_post_hooks left on {type(sub).__name__}"
        )


def test_reg_01_mol1_fallback_mask_and_bf16_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(2501)
    afm_backends.reset_backend_caches()
    seen: list[dict[str, Any]] = []
    stack_cls = _make_mol1_stack_cls(require_pair_mask=True, record_kw=seen)
    _install_module_tree(monkeypatch, "mol.model.modules.pairformer", {"PairformerStack": stack_cls})
    mol1_plugin.unpatch_mol1()
    try:
        # c_s=0 + eval() + grad enabled + required pair_mask=None must NOT raise TypeError.
        m_ns = _freeze(stack_cls(with_single=False))
        z_grad = (torch.randn(1, 4, 4, 448, dtype=torch.float32) * 0.05).requires_grad_(True)
        with torch.no_grad():
            _, ref_ns = m_ns(None, z_grad.detach(), pair_mask=None)
        res = mol1_plugin.patch_mol1()
        assert res.active is True
        seen.clear()
        out_s, out_z = m_ns(None, z_grad, pair_mask=None)
        assert out_s is None
        _assert_close(out_z.detach(), ref_ns, tol=1e-5, msg="reg01 mol1 noseq grad pair_mask=None")

        # BF16 weights + BF16 inputs + padded mask must NOT raise mixed-dtype LayerNorm RuntimeError.
        m_bf16 = _freeze(stack_cls(with_single=True)).to(dtype=torch.bfloat16)
        s_bf = (torch.randn(1, 4, 64) * 0.1).to(dtype=torch.bfloat16)
        z_bf = (torch.randn(1, 4, 4, 448) * 0.05).to(dtype=torch.bfloat16)
        pm_pad = torch.ones(1, 4, 4, dtype=torch.bfloat16)
        pm_pad[:, -1, :] = 0
        pm_pad[:, :, -1] = 0
        mol1_plugin.unpatch_mol1()
        with torch.no_grad():
            ref_s_bf, ref_z_bf = m_bf16(s_bf, z_bf, pair_mask=pm_pad)
        mol1_plugin.patch_mol1()
        with torch.no_grad():
            got_s_bf, got_z_bf = m_bf16(s_bf, z_bf, pair_mask=pm_pad)
        assert got_s_bf is not None and got_s_bf.dtype == torch.bfloat16
        assert got_z_bf.dtype == torch.bfloat16
        _assert_close(got_s_bf, ref_s_bf, tol=5e-2, msg="reg01 mol1 bf16 padded s")
        _assert_close(got_z_bf, ref_z_bf, tol=5e-2, msg="reg01 mol1 bf16 padded z")
    finally:
        mol1_plugin.unpatch_mol1()


def test_reg_02_mol1_cueq_short_seq_decline_and_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(2502)
    afm_backends.reset_backend_caches()
    seen: list[dict[str, Any]] = []
    stack_cls = _make_mol1_stack_cls(record_kw=seen)
    _install_module_tree(monkeypatch, "mol.model.modules.pairformer", {"PairformerStack": stack_cls})
    mol1_plugin.unpatch_mol1()
    try:
        m = _freeze(stack_cls(with_single=True))
        res = mol1_plugin.patch_mol1()
        assert res.active is True
        for seq_len in (3, 16):
            s = torch.randn(1, seq_len, 64) * 0.05
            z = torch.randn(1, seq_len, seq_len, 448) * 0.05
            pm = torch.ones(1, seq_len, seq_len)
            seen.clear()
            reset_dispatch_stats()
            with torch.no_grad():
                m(
                    s,
                    z,
                    pair_mask=pm,
                    triangle_multiplicative="cuequivariance",
                    triangle_attention="cuequivariance",
                    inplace_safe=True,
                    chunk_size=4,
                    pairmixer_transition_chunk_size=8,
                    pairformer_transition_chunk_size=12,
                )
            st = get_dispatch_stats()
            assert st["total_dispatches"] == 0
            assert any("cueq_triattn_short_seq_unscaled_q" in k for k in st["declines"]), (seq_len, st)
            assert seen and seen[0]["stage"] == "orig_stack"
            assert seen[0]["triangle_multiplicative"] == "cuequivariance"
            assert seen[0]["triangle_attention"] == "cuequivariance"
            assert seen[0]["inplace_safe"] is True
            assert seen[0]["chunk_size"] == 4
            assert seen[0]["pairmixer_transition_chunk_size"] == 8
            assert seen[0]["pairformer_transition_chunk_size"] == 12
    finally:
        mol1_plugin.unpatch_mol1()


def test_reg_03_biohub_rank3_pair_bias_decline() -> None:
    torch.manual_seed(2503)
    afm_backends.reset_backend_caches()

    # Case A: B=L=C_z=8 with rank-3 z [8, 8, 8] (projected pair_bias_proj present).
    class _BiohubDTProjR3(_BiohubDiffTransformer):
        def forward(  # type: ignore[override]
            self,
            a: torch.Tensor,
            s: torch.Tensor,
            z: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            beta: float = 0.0,
            num_diffusion_samples: int = 1,
            return_intermediates: bool = False,
            inference_cache: dict[str, Any] | None = None,
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            del attention_mask, beta, num_diffusion_samples, inference_cache
            return a + z.mean(dim=-1, keepdim=True).expand_as(a), ([] if not return_intermediates else [a])

    dt_a = _freeze(_BiohubDTProjR3(d_model=16, d_pair=8, num_heads=4, d_cond=16))
    a_a = torch.randn(8, 8, 16)
    s_a = torch.randn(8, 8, 16)
    z_a = torch.randn(8, 8, 8)
    with torch.no_grad():
        ref_a = dt_a(a_a, s_a, z_a)
    reset_dispatch_stats()
    with torch.no_grad():
        h_a, out_a = ef2_plugin._dispatch_esmfold2_diff_call(
            dt_a, type(dt_a).forward, (a_a, s_a, z_a), {}, _invoke_fallback=True
        )
    assert h_a is False
    assert any("biohub_rank3_pair_bias_unsupported" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
    _assert_close(out_a[0], ref_a[0], tol=0.0, msg="reg03 biohub rank3 B=L=C_z=8")

    # Case B: d_pair=0 (precomputed_bias=True), B=H=4, L=7 with rank-3 z [4, 7, 7].
    class _BiohubDTNoPair(_BiohubDiffTransformer):
        def __init__(self) -> None:
            super().__init__(d_model=16, d_pair=8, num_heads=4, d_cond=16)
            del self.attn_blocks[0].pair_bias_proj
            del self.attn_blocks[0].pair_norm

        def forward(  # type: ignore[override]
            self,
            a: torch.Tensor,
            s: torch.Tensor,
            z: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            beta: float = 0.0,
            num_diffusion_samples: int = 1,
            return_intermediates: bool = False,
            inference_cache: dict[str, Any] | None = None,
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            del attention_mask, beta, num_diffusion_samples, inference_cache
            return a + z.mean(dim=-1, keepdim=True).expand_as(a), ([] if not return_intermediates else [a])

    dt_b = _freeze(_BiohubDTNoPair())
    a_b = torch.randn(4, 7, 16)
    s_b = torch.randn(4, 7, 16)
    z_b = torch.randn(4, 7, 7)
    with torch.no_grad():
        ref_b = dt_b(a_b, s_b, z_b)
    reset_dispatch_stats()
    with torch.no_grad():
        h_b, out_b = ef2_plugin._dispatch_esmfold2_diff_call(
            dt_b, type(dt_b).forward, (a_b, s_b, z_b), {}, _invoke_fallback=True
        )
    assert h_b is False
    assert any("biohub_rank3_pair_bias_unsupported" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
    _assert_close(out_b[0], ref_b[0], tol=0.0, msg="reg03 biohub rank3 d_pair=0")


def test_reg_04_boltzgen_msa_bf16_residual_decline(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(2504)
    afm_backends.reset_backend_caches()

    class _BGMSAFP32Residual(_BoltzGenMSAModule):
        # Upstream BoltzGen keeps the residual stream in FP32 even when BF16 z or BF16 autocast is passed.
        def forward(
            self,
            z: torch.Tensor,
            emb: torch.Tensor,
            feats: dict[str, torch.Tensor],
            precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        ) -> torch.Tensor:
            z_fp = z.float()
            pre_fp = (precomputed[0].float(), precomputed[1].float(), precomputed[2].float()) if precomputed is not None else None
            return super().forward(z_fp, emb.float(), feats, precomputed=pre_fp)

    _install_module_tree(monkeypatch, "boltzgen.model.modules.trunk", {"MSAModule": _BGMSAFP32Residual})
    bg_plugin.unpatch_boltzgen()
    try:
        b, s_msa, n, c_z, c_m, c_emb = 1, 3, 4, 32, 16, 12
        mod = _freeze(_BGMSAFP32Residual(c_m=c_m, c_z=c_z, c_emb=c_emb))
        z_f32 = torch.randn(b, n, n, c_z, dtype=torch.float32) * 0.05
        z_bf = z_f32.to(dtype=torch.bfloat16)
        emb = torch.randn(b, n, c_emb) * 0.1
        feats = {
            "msa": torch.randint(0, 4, (b, s_msa, n), dtype=torch.long),
            "has_deletion": torch.rand(b, s_msa, n),
            "deletion_value": torch.rand(b, s_msa, n),
            "msa_mask": torch.ones(b, s_msa, n),
            "token_pad_mask": torch.ones(b, n),
        }
        m_pre_f32 = torch.randn(b, s_msa, n, c_m, dtype=torch.float32) * 0.1
        m_pre_bf = m_pre_f32.to(dtype=torch.bfloat16)
        tm_pre = torch.ones(b, n, n)
        mm_pre = torch.ones(b, s_msa, n)

        with torch.no_grad():
            ref_dict_bf = mod(z_bf, emb, feats)
            ref_pre_bf = mod(z_bf, emb, feats, precomputed=(m_pre_bf, tm_pre, mm_pre))
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                ref_dict_ac = mod(z_f32, emb, feats)
                ref_pre_ac = mod(z_f32, emb, feats, precomputed=(m_pre_f32, tm_pre, mm_pre))
        assert ref_dict_bf.dtype == torch.float32 and ref_pre_bf.dtype == torch.float32

        res = bg_plugin.patch_boltzgen()
        assert res.active is True
        for tag, call_fn, ref_out in (
            ("dict_bf16_z", lambda: mod(z_bf, emb, feats), ref_dict_bf),
            ("pre_bf16_z", lambda: mod(z_bf, emb, feats, precomputed=(m_pre_bf, tm_pre, mm_pre)), ref_pre_bf),
        ):
            reset_dispatch_stats()
            with torch.no_grad():
                got = call_fn()
            st = get_dispatch_stats()
            assert st["total_dispatches"] == 0, (tag, st)
            assert any("msa_reduced_precision_fp32_residual_mismatch" in k for k in st["declines"]), (tag, st)
            assert got.dtype == torch.float32
            _assert_close(got, ref_out, tol=0.0, msg=f"reg04 {tag}")

        for tag, call_fn, ref_out in (
            ("dict_bf16_autocast", lambda: mod(z_f32, emb, feats), ref_dict_ac),
            ("pre_bf16_autocast", lambda: mod(z_f32, emb, feats, precomputed=(m_pre_f32, tm_pre, mm_pre)), ref_pre_ac),
        ):
            reset_dispatch_stats()
            with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                got = call_fn()
            st = get_dispatch_stats()
            assert st["total_dispatches"] == 0, (tag, st)
            assert any("msa_reduced_precision_fp32_residual_mismatch" in k for k in st["declines"]), (tag, st)
            _assert_close(got, ref_out, tol=0.0, msg=f"reg04 {tag}")
    finally:
        bg_plugin.unpatch_boltzgen()


def test_reg_05_16_bioemu2_cuda_fp32_and_cueq_none_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(2505)
    afm_backends.reset_backend_caches()

    class TriangleMultiplicationCueq(_FusedTriMul):
        def __init__(self, c_z: int, c_mid: int, mode: str, precision: Any = None, variant: str = "cueq") -> None:
            super().__init__(c_z, c_mid, mode)
            self._matmul_precision = precision
            self.trimul_variant = variant

    class _BioEmu2CueqLayer(nn.Module):
        def __init__(self, c_z: int = 256, c_mid: int = 64, precision: Any = None) -> None:
            super().__init__()
            self.tri_mul_out = TriangleMultiplicationCueq(c_z, c_mid, "outgoing", precision=precision)
            self.tri_mul_in = TriangleMultiplicationCueq(c_z, c_mid, "incoming", precision=precision)
            self.transition_z = _SwiGLUTransition(c_z, 2 * c_z, packed=False)
            self.transition_z.use_norm = True

        def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
            z = z + self.tri_mul_out(z, pair_mask)
            z = z + self.tri_mul_in(z, pair_mask)
            return z + self.transition_z(z)

    class _BioEmu2PairMixer(nn.Module):
        def __init__(self, precision: Any = None) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_BioEmu2CueqLayer(256, 64, precision=precision)])

        def forward(self, s: torch.Tensor | None, z: torch.Tensor, pair_mask: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
            for layer in self.layers:
                z = layer(z, pair_mask)
            return s, z

    # #5: Simulated CUDA FP32 residual (z=16385.0) declines before _prepare_cuda_bf16_inputs.
    class _SimCudaFP32(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    from ariax_formers.plugins import boltz2 as _b2

    prep_called: list[int] = []

    def _fail_prep(*_a: Any, **_kw: Any):
        prep_called.append(1)
        raise AssertionError("_prepare_cuda_bf16_inputs must not be called for CUDA FP32 residual")

    monkeypatch.setattr(_b2, "_prepare_cuda_bf16_inputs", _fail_prep)
    _install_module_tree(monkeypatch, "bioemu2.biomoa.modules.pairmixer", {"PairMixerModule": _BioEmu2PairMixer})
    bioemu2_plugin.unpatch_bioemu2()
    try:
        m_ieee = _freeze(_BioEmu2PairMixer(precision="ieee"))
        z_base = torch.full((1, 4, 4, 256), 16385.0, dtype=torch.float32)
        z_sim_cuda = torch.Tensor._make_subclass(_SimCudaFP32, z_base, False)
        pm = torch.ones(1, 4, 4, dtype=torch.float32)
        res = bioemu2_plugin.patch_bioemu2()
        assert res.active is True
        reset_dispatch_stats()
        with torch.no_grad():
            out_s, out_z = m_ieee(None, z_sim_cuda, pm)
        assert out_s is None and prep_called == []
        assert any("cuda_fp32_residual_unsupported" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
        assert torch.isfinite(out_z).all()

        # #16: Non-tiled TriangleMultiplicationCueq with matmul_precision=None (remapped "tf32") declines; "ieee" dispatches.
        m_none = _freeze(_BioEmu2PairMixer(precision=None))
        z_cpu = torch.randn(1, 4, 4, 256) * 0.05
        reset_dispatch_stats()
        with torch.no_grad():
            m_none(None, z_cpu, pm)
        st_none = get_dispatch_stats()
        assert st_none["total_dispatches"] == 0, st_none
        assert any("unsupported_trimul_matmul_precision:cueq_default_tf32" in k for k in st_none["declines"]), st_none

        reset_dispatch_stats()
        with torch.no_grad():
            m_ieee(None, z_cpu, pm)
        st_ieee = get_dispatch_stats()
        assert st_ieee["total_dispatches"] == 1, st_ieee
    finally:
        bioemu2_plugin.unpatch_bioemu2()


def test_reg_06_07_igfold_bf16_geometry_and_live_hooks() -> None:
    torch.manual_seed(2506)

    # #6: BF16 geometry (translation=256, local_pt=1) declines and returns exact upstream 0.0.
    mod_bf = _IgFoldLucidrainsIPA(dim=16, heads=1, scalar_key_dim=4, scalar_value_dim=4, point_key_dim=1, point_value_dim=1, pairwise_repr_dim=4)
    mod_bf = _freeze(mod_bf).to(dtype=torch.bfloat16)
    with torch.no_grad():
        for lin in (mod_bf.to_scalar_q, mod_bf.to_scalar_k, mod_bf.to_scalar_v, mod_bf.to_point_q, mod_bf.to_point_k, mod_bf.to_pairwise_attn_bias[0]):
            lin.weight.zero_()
            if lin.bias is not None:
                lin.bias.zero_()
        mod_bf.to_point_v.weight.zero_()
        mod_bf.to_point_v.weight[0, 0] = 1.0  # local x = 1.0 when s[0]=1
        mod_bf.to_out.weight.zero_()
        mod_bf.to_out.bias.zero_()
        # point_v occupies channels [scalar_value_dim : scalar_value_dim + 3] = [4:7]
        mod_bf.to_out.weight[0, 4] = 1.0
    s_bf = torch.zeros(1, 1, 16, dtype=torch.bfloat16)
    s_bf[0, 0, 0] = 1.0
    z_bf = torch.zeros(1, 1, 1, 4, dtype=torch.bfloat16)
    rot_bf = torch.eye(3, dtype=torch.bfloat16).view(1, 1, 3, 3)
    trans_bf = torch.tensor([[[256.0, 0.0, 0.0]]], dtype=torch.bfloat16)
    with torch.no_grad():
        ref_bf = mod_bf(s_bf, z_bf, rotations=rot_bf, translations=trans_bf)
    assert ref_bf[0, 0, 0].item() == 0.0, ref_bf
    dec_bf: list[str] = []
    plan_bf = ipa_plugin._prepare_ipa_dispatch(
        mod_bf, "auto", "auto", False, (s_bf, z_bf), {"rotations": rot_bf, "translations": trans_bf}, decline_out=dec_bf
    )
    assert plan_bf is None and "igfold_low_precision_geometry_unsupported" in dec_bf

    # #7: Live forward hook on Sequential & full_backward_pre hook on Rearrange both decline, and hook fires.
    gen = torch.Generator().manual_seed(2507)
    mod_h = _IgFoldLucidrainsIPA(dim=16, pairwise_repr_dim=6, require_pairwise_repr=True)
    s_h = torch.randn(2, 4, 16, generator=gen)
    z_h = torch.randn(2, 4, 4, 6, generator=gen)
    rot_h = _random_so3(2, 4, gen)
    trans_h = torch.randn(2, 4, 3, generator=gen)

    hook_hits: list[str] = []
    h_fwd = mod_h.to_pairwise_attn_bias.register_forward_hook(lambda _m, _inp, out: (hook_hits.append("seq_fwd"), torch.zeros_like(out))[1])
    try:
        dec_fwd: list[str] = []
        assert ipa_plugin._prepare_ipa_dispatch(
            mod_h, "auto", "auto", False, (s_h, z_h), {"rotations": rot_h, "translations": trans_h}, decline_out=dec_fwd
        ) is None
        assert "igfold_live_pair_bias_hooks" in dec_fwd
        with torch.no_grad():
            ref_hooked = mod_h(s_h, z_h, rotations=rot_h, translations=trans_h)
        assert hook_hits == ["seq_fwd"]
        hook_hits.clear()
        res_patch = ipa_plugin.patch_ipa_module(mod_h)
        assert res_patch.active is True, res_patch
        try:
            with torch.no_grad():
                got_hooked = mod_h(s_h, z_h, rotations=rot_h, translations=trans_h)
            assert hook_hits == ["seq_fwd"]
            _assert_close(got_hooked, ref_hooked, tol=0.0, msg="reg07 live seq hook")
        finally:
            ipa_plugin.unpatch_ipa_module(mod_h)
    finally:
        h_fwd.remove()

    rearrange_mod = mod_h.to_pairwise_attn_bias[1]
    h_bwd = rearrange_mod.register_full_backward_pre_hook(lambda _m, go: go)
    try:
        dec_bwd: list[str] = []
        assert ipa_plugin._prepare_ipa_dispatch(
            mod_h, "auto", "auto", False, (s_h, z_h), {"rotations": rot_h, "translations": trans_h}, decline_out=dec_bwd
        ) is None
        assert "igfold_live_pair_bias_hooks" in dec_bwd
    finally:
        h_bwd.remove()


def test_reg_08_09_10_14_15_alphafold3_flags_masks_and_prepacked(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    saved = (af3_plugin._AF3_FFI_EXPLICIT, af3_plugin._AF3_FFI_BACKEND, af3_plugin._AF3_FFI_REGISTERED)
    af3_plugin.unpatch_alphafold3()

    # #8: build_af3_pairformer_config sets bit 7 always, bit 14 iff c_opm > 0 or c_m > 0,
    # and model_kind=AFM_PF_MODEL_MSA_PAIRFORMER (9) iff c_m > 0.
    for c_opm, c_m, expect_bit14, expect_kind in (
        (0, 0, False, af3_plugin.AFM_PF_MODEL_AF3),
        (32, 0, True, af3_plugin.AFM_PF_MODEL_AF3),
        (0, 64, True, af3_plugin.AFM_PF_MODEL_MSA_PAIRFORMER),
        (32, 64, True, af3_plugin.AFM_PF_MODEL_MSA_PAIRFORMER),
    ):
        cfg_built = af3_plugin.build_af3_pairformer_config(seq_len=16, n_blocks=2, c_opm=c_opm, c_m=c_m)
        fl = cfg_built["op_flags"]
        assert fl & af3_plugin.AFM_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE
        assert bool(fl & af3_plugin.AFM_PF_FLAG_OPM_HAS_OUT_BIAS) is expect_bit14
        assert cfg_built["model_kind"] == expect_kind

    ok_evo_flags = af3_plugin.AFM_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE | af3_plugin.AFM_PF_FLAG_OPM_HAS_OUT_BIAS

    class _PFI:
        def __init__(self, with_single: bool = True, op_flags: int | None = None) -> None:
            self.with_single = with_single
            self.global_config = types.SimpleNamespace(bfloat16="all")
            if op_flags is not None:
                self._afm_cfg = {"op_flags": op_flags}

        def __call__(self, act, pair_mask, single_act=None, seq_mask=None):
            return ("stock_pf", act, single_act) if self.with_single else ("stock_pf", act)

    class _EvoIter:
        def __init__(self, *, cfg: Any = None, slab: Any = None) -> None:
            self.global_config = types.SimpleNamespace(bfloat16="all")
            if cfg is not None:
                self._afm_cfg = cfg
            if slab is not None:
                self._afm_packed_slab = slab

        def __call__(self, activations, masks):
            return {"msa": ("stock_m", activations["msa"]), "pair": ("stock_p", activations["pair"])}

    class _Transformer:
        def __init__(self, num_blocks: int = 4, super_block_size: int = 2) -> None:
            self.global_config = types.SimpleNamespace(bfloat16="all")
            self.config = types.SimpleNamespace(num_blocks=num_blocks, super_block_size=super_block_size)

        def __call__(self, act, mask, single_cond, pair_cond):
            return ("stock_tr", act, mask, single_cond, pair_cond)

    backend_calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def _stub_backend(cname: str, inst: Any, *args: Any, **kw: Any) -> Any:
        backend_calls.append((cname, args, dict(kw)))
        if cname == "PairformerIteration":
            return (args[0], args[1])
        if cname == "MsaModule":
            return (args[0], args[1])
        # Transformer: expect 3D [B, L, C] and return same shape.
        act = args[0]
        assert act.ndim == 3, f"expected 3D act, got {act.shape}"
        return act + 1.0

    _install_module_tree(monkeypatch, "alphafold3.model.network.modules", {"PairFormerIteration": _PFI, "EvoformerIteration": _EvoIter})
    _install_module_tree(monkeypatch, "alphafold3.model.network.diffusion_transformer", {"Transformer": _Transformer})
    monkeypatch.setattr(af3_plugin.afm_backends, "resolved_backend_allows_cuda", lambda **_kw: True)
    monkeypatch.setattr(af3_plugin.afm_backends, "get_af3_backend_ops", lambda **_kw: (None, {}))
    monkeypatch.setattr(af3_plugin, "_ensure_af3_ffi_backend", lambda: _stub_backend)

    try:
        af3_plugin.patch_alphafold3()
        af3_plugin.set_af3_ffi_backend(_stub_backend)

        # #8: Missing bit 7 or bit 14 declines.
        m_bf = torch.zeros((2, 2, 4), dtype=torch.bfloat16)
        z_bf = torch.zeros((2, 2, 4), dtype=torch.bfloat16)
        pm_bf = torch.ones((2, 2), dtype=torch.float32)
        mm_bf = torch.ones((2, 2), dtype=torch.float32)

        reset_dispatch_stats()
        _PFI(with_single=False, op_flags=0)(z_bf, pm_bf)
        assert any("triattn_end_bias_transpose_mismatch" in k for k in get_dispatch_stats()["declines"])
        reset_dispatch_stats()
        _EvoIter(cfg={"op_flags": af3_plugin.AFM_PF_FLAG_OPM_HAS_OUT_BIAS})({"msa": m_bf, "pair": z_bf}, {"msa": mm_bf, "pair": pm_bf})
        assert any("triattn_end_bias_transpose_mismatch" in k for k in get_dispatch_stats()["declines"])
        reset_dispatch_stats()
        _EvoIter(cfg={"op_flags": af3_plugin.AFM_PF_FLAG_TRIATTN_END_BIAS_NO_TRANSPOSE})({"msa": m_bf, "pair": z_bf}, {"msa": mm_bf, "pair": pm_bf})
        assert any("opm_missing_out_bias_flag" in k for k in get_dispatch_stats()["declines"])
        # #8: Missing op_flags or op_flags=None explicitly declines.
        for missing_cfg in ({"L": 2}, {"op_flags": None}):
            pf_miss = _PFI(with_single=False)
            pf_miss._afm_cfg = missing_cfg
            reset_dispatch_stats()
            assert pf_miss(z_bf, pm_bf)[0] == "stock_pf"
            assert any("missing_op_flags" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
            reset_dispatch_stats()
            out_miss = _EvoIter(cfg=missing_cfg)({"msa": m_bf, "pair": z_bf}, {"msa": mm_bf, "pair": pm_bf})
            assert out_miss["msa"][0] == "stock_m"
            assert any("missing_op_flags" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()

        # #9: _afm_packed_slab.cfg (dict & object) and np.uint64 flags cannot bypass validation.
        for bad_slab in (
            {"cfg": {"op_flags": ok_evo_flags | af3_plugin.AFM_PF_FLAG_MSA_OPM_AFTER_PWA}},
            types.SimpleNamespace(cfg=types.SimpleNamespace(op_flags=np.uint64(ok_evo_flags | (1 << 20)))),
        ):
            reset_dispatch_stats()
            out_bad = _EvoIter(slab=bad_slab)({"msa": m_bf, "pair": z_bf}, {"msa": mm_bf, "pair": pm_bf})
            assert out_bad["msa"][0] == "stock_m"
            assert any("opm_after_pwa_mismatch" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
        # #9: Detached inst._afm_cfg (without inst._afm_blocks) CANNOT shadow incompatible _afm_packed_slab.
        for bad_flag, expect_reason in (
            (af3_plugin.AFM_PF_FLAG_MSA_OPM_AFTER_PWA, "opm_after_pwa_mismatch"),
            (af3_plugin.AFM_PF_FLAG_OPM_BIAS_AFTER_MEAN, "opm_bias_after_mean_mismatch"),
        ):
            reset_dispatch_stats()
            shadowed = _EvoIter(
                cfg={"op_flags": ok_evo_flags},
                slab={"cfg": {"op_flags": ok_evo_flags | bad_flag}},
            )
            out_sh = shadowed({"msa": m_bf, "pair": z_bf}, {"msa": mm_bf, "pair": pm_bf})
            assert out_sh["msa"][0] == "stock_m"
            assert any(expect_reason in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
        reset_dispatch_stats()
        no_cfg_slab = _EvoIter(cfg={"op_flags": ok_evo_flags}, slab=types.SimpleNamespace(cfg=None))
        assert no_cfg_slab({"msa": m_bf, "pair": z_bf}, {"msa": mm_bf, "pair": pm_bf})["msa"][0] == "stock_m"
        assert any("missing_op_flags" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
        reset_dispatch_stats()
        _EvoIter(cfg={"op_flags": np.uint64(ok_evo_flags | af3_plugin.AFM_PF_FLAG_OPM_BIAS_AFTER_MEAN)})(
            {"msa": m_bf, "pair": z_bf}, {"msa": mm_bf, "pair": pm_bf}
        )
        assert any("opm_bias_after_mean_mismatch" in k for k in get_dispatch_stats()["declines"])
        reset_dispatch_stats()
        out_u64_ok = _EvoIter(cfg={"op_flags": np.uint64(ok_evo_flags)})({"msa": m_bf, "pair": z_bf}, {"msa": mm_bf, "pair": pm_bf})
        assert out_u64_ok["msa"] is m_bf and out_u64_ok["pair"] is z_bf

        # #10: Nonuniform AND column-uniform-with-inactive msa_mask decline; all-valid dispatches.
        evo_ok = _EvoIter(cfg={"op_flags": ok_evo_flags})
        reset_dispatch_stats()
        mm_nonuni = np.array([[1.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        out_nu = evo_ok({"msa": m_bf, "pair": z_bf}, {"msa": mm_nonuni, "pair": pm_bf})
        assert out_nu["msa"][0] == "stock_m"
        assert any("nonuniform_msa_mask_unsupported" in k for k in get_dispatch_stats()["declines"])
        reset_dispatch_stats()
        mm_uni = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        out_uni = evo_ok({"msa": m_bf, "pair": z_bf}, {"msa": mm_uni, "pair": pm_bf})
        assert out_uni["msa"][0] == "stock_m"
        assert any("masked_msa_residual_unsupported" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
        reset_dispatch_stats()
        mm_all = np.ones((2, 2), dtype=np.float32)
        out_all = evo_ok({"msa": m_bf, "pair": z_bf}, {"msa": mm_all, "pair": pm_bf})
        assert out_all["msa"] is m_bf and out_all["pair"] is z_bf

        # #14 & N1: Transformer 2D [L, C] with all-valid mask expands to [1, L, C] and squeezes back to [L, C];
        # rank mismatch, nonuniform 2D mask, and any inactive entry in 1D/2D mask decline.
        tr = _Transformer(4, 2)
        a_2d = torch.zeros((3, 8), dtype=torch.bfloat16)
        sc_2d = torch.zeros((3, 8), dtype=torch.bfloat16)
        m_1d = torch.ones((3,), dtype=torch.float32)
        pc_3d = torch.zeros((3, 3, 4), dtype=torch.bfloat16)
        backend_calls.clear()
        out_2d = tr(a_2d, m_1d, sc_2d, pc_3d)
        assert out_2d.shape == (3, 8) and torch.allclose(out_2d.float(), torch.ones_like(out_2d.float()))
        assert backend_calls[-1][1][0].shape == (1, 3, 8)

        reset_dispatch_stats()
        m_1d_masked = np.array([1.0, 0.0, 1.0], dtype=np.float32)
        assert tr(a_2d, m_1d_masked, sc_2d, pc_3d)[0] == "stock_tr"
        assert any("masked_transformer_residual_unsupported" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()

        a_3d = torch.zeros((2, 3, 8), dtype=torch.bfloat16)
        sc_3d = torch.zeros((2, 3, 8), dtype=torch.bfloat16)
        reset_dispatch_stats()
        assert tr(a_3d, m_1d, sc_3d, pc_3d)[0] == "stock_tr"
        assert any("mask_rank_mismatch" in k for k in get_dispatch_stats()["declines"])

        m_2d_nu = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        reset_dispatch_stats()
        assert tr(a_3d, m_2d_nu, sc_3d, pc_3d)[0] == "stock_tr"
        assert any("batched_mask_unsupported" in k for k in get_dispatch_stats()["declines"])

        m_2d_uni_masked = np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]], dtype=np.float32)
        reset_dispatch_stats()
        assert tr(a_3d, m_2d_uni_masked, sc_3d, pc_3d)[0] == "stock_tr"
        assert any("masked_transformer_residual_unsupported" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()

        # #15: Default backend (not explicit) + stock Haiku instance without slab/blocks declines with missing_prepacked_weights
        # without calling ensure_af3_packed_slab or backend.
        af3_plugin._AF3_FFI_EXPLICIT = False
        af3_plugin._AF3_FFI_BACKEND = _stub_backend
        pack_called: list[int] = []
        monkeypatch.setattr(
            af3_plugin,
            "ensure_af3_packed_slab",
            lambda *_a, **_kw: (pack_called.append(1), (_ for _ in ()).throw(AssertionError("should not pack"))),
        )
        backend_calls.clear()
        reset_dispatch_stats()
        out_stock = _PFI(with_single=False)(z_bf, pm_bf)
        assert out_stock[0] == "stock_pf" and out_stock[1] is z_bf
        assert pack_called == [] and backend_calls == []
        assert any("missing_prepacked_weights" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
    finally:
        af3_plugin.unpatch_alphafold3()
        af3_plugin._AF3_FFI_EXPLICIT, af3_plugin._AF3_FFI_BACKEND, af3_plugin._AF3_FFI_REGISTERED = saved


def test_reg_11_verify_failure_single_exec_and_cache_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    import ariax_formers.torch.ops as _ops  # noqa: F401
    from ariax_formers.core.contract import reset_verify_cache

    torch.manual_seed(2511)
    monkeypatch.setenv("AFM_VERIFY", "1")
    reset_verify_cache()
    afm_backends.reset_backend_caches()

    # 1. Mol-1: wrong pair_only_fwd output shape -> each stage executes exactly once on call 1 & call 2.
    seen_mol1: list[dict[str, Any]] = []
    stack_cls = _make_mol1_stack_cls(record_kw=seen_mol1)
    _install_module_tree(monkeypatch, "mol.model.modules.pairformer", {"PairformerStack": stack_cls})
    orig_pair_only = torch.ops.ariax_formers.pair_only_fwd
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "pair_only_fwd",
        lambda z, *_a, **_kw: (torch.zeros(1, 2, 2, z.shape[-1], dtype=z.dtype), None),
    )
    mol1_plugin.unpatch_mol1()
    try:
        m = _freeze(stack_cls(with_single=False))
        z = torch.randn(1, 4, 4, 448) * 0.05
        pm = torch.ones(1, 4, 4)
        mol1_plugin.patch_mol1()
        seen_mol1.clear()
        with torch.no_grad():
            m(None, z, pair_mask=pm)
        assert sum(1 for x in seen_mol1 if x["stage"] == 1) == 1
        assert sum(1 for x in seen_mol1 if x["stage"] == 2) == 1
        seen_mol1.clear()
        with torch.no_grad():
            m(None, z, pair_mask=pm)
        assert sum(1 for x in seen_mol1 if x["stage"] == 1) == 1
        assert sum(1 for x in seen_mol1 if x["stage"] == 2) == 1
    finally:
        monkeypatch.setattr(torch.ops.ariax_formers, "pair_only_fwd", orig_pair_only)
        mol1_plugin.unpatch_mol1()
        reset_verify_cache()

    # 2. Biohub DiffusionTransformer: kwarg & positional inference_cache={} stay empty and orig_fn runs once per call.
    dt_calls: list[Any] = []

    class _CountingDT(_BiohubDiffTransformer):
        def forward(self, a, s, z, attention_mask=None, beta=0.0, num_diffusion_samples=1, return_intermediates=False, inference_cache=None):
            dt_calls.append(inference_cache)
            if inference_cache is not None:
                inference_cache["mutated"] = True
            return super().forward(a, s, z, attention_mask=attention_mask, beta=beta, num_diffusion_samples=num_diffusion_samples, return_intermediates=return_intermediates, inference_cache=inference_cache)

    # 3. Biohub SWAAtomTransformer (BF16): kwarg & positional inference_cache={} stay empty and orig_fn runs once per call.
    swa_calls: list[Any] = []

    class _CountingSWA(_BiohubSWAAtomTransformer):
        def forward(self, q_l, c_l, attention_params, return_intermediates=False, inference_cache=None):
            swa_calls.append(inference_cache)
            if inference_cache is not None:
                inference_cache["mutated"] = True
            return super().forward(q_l, c_l, attention_params, return_intermediates=return_intermediates, inference_cache=inference_cache)

    _install_module_tree(
        monkeypatch,
        "esm.models.esmfold2.layers",
        {
            "DiffusionTransformer": _CountingDT,
            "SWAAtomTransformer": _CountingSWA,
        },
    )
    orig_dt_op = torch.ops.ariax_formers.diff_transformer_fwd
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "diff_transformer_fwd",
        lambda a, *_a, **_kw: (torch.zeros(a.shape[0], 1, a.shape[-1], dtype=a.dtype), None),
    )
    monkeypatch.setattr(
        ef2_plugin,
        "_try_atom_swa_transformer_fwd",
        lambda a_in, *_a, **_kw: torch.zeros(a_in.shape[0], 1, a_in.shape[-1], dtype=a_in.dtype),
    )
    ef2_plugin.unpatch_esmfold2()
    try:
        assert ef2_plugin.patch_esmfold2().active is True
        for mode in ("kwarg", "positional"):
            reset_verify_cache()
            dt = _freeze(_CountingDT(d_model=32, d_pair=16, num_heads=4, d_cond=24))
            a1 = torch.randn(1, 5, 32)
            s1 = torch.randn(1, 5, 24)
            z1 = torch.randn(1, 5, 5, 16)
            caller_cache: dict[str, Any] = {}
            for call_idx in (1, 2):
                dt_calls.clear()
                with torch.no_grad():
                    if mode == "kwarg":
                        out = dt(a1, s1, z1, inference_cache=caller_cache)
                    else:
                        out = dt(a1, s1, z1, None, 0.0, 1, False, caller_cache)
                assert isinstance(out, tuple) and out[0].shape == a1.shape
                assert len(dt_calls) == 1, f"DT {mode} call {call_idx}: {len(dt_calls)}"
                if call_idx == 1:
                    assert caller_cache == {}, f"DT {mode} call 1 mutated caller cache: {caller_cache}"

        for mode in ("kwarg", "positional"):
            reset_verify_cache()
            swa = _freeze(_CountingSWA(d_atom=32, n_heads=4, half_window=64)).to(dtype=torch.bfloat16)
            q_l = torch.randn(2, 6, 32, dtype=torch.bfloat16)
            c_l = torch.randn(2, 6, 32, dtype=torch.bfloat16)
            th = torch.randn(2, 6, 4, dtype=torch.bfloat16)
            ap = (th.cos(), th.sin())
            caller_cache = {}
            for call_idx in (1, 2):
                swa_calls.clear()
                with torch.no_grad():
                    if mode == "kwarg":
                        out = swa(q_l, c_l, ap, inference_cache=caller_cache)
                    else:
                        out = swa(q_l, c_l, ap, False, caller_cache)
                assert isinstance(out, torch.Tensor) and out.shape == q_l.shape
                assert len(swa_calls) == 1, f"SWA {mode} call {call_idx}: {len(swa_calls)}"
                if call_idx == 1:
                    assert caller_cache == {}, f"SWA {mode} call 1 mutated caller cache: {caller_cache}"

        # #11: SWA stateful descendant hook on adaln_modulation fires ONCE and declines;
        # cached verify mismatch skips m_mod completely before running orig_fn.
        reset_verify_cache()
        swa_hooked = _freeze(_CountingSWA(d_atom=32, n_heads=4, half_window=64)).to(dtype=torch.bfloat16)
        q_h = torch.randn(2, 6, 32, dtype=torch.bfloat16)
        c_h = torch.randn(2, 6, 32, dtype=torch.bfloat16)
        th_h = torch.randn(2, 6, 4, dtype=torch.bfloat16)
        ap_h = (th_h.cos(), th_h.sin())
        hook_calls: list[int] = []
        mod_sub = swa_hooked.blocks[0].adaln_modulation
        h_mod = mod_sub.register_forward_hook(
            lambda _m, _inp, out: (hook_calls.append(1), out + (0.25 if len(hook_calls) == 1 else 0.0))[1]
        )
        try:
            reset_dispatch_stats()
            with torch.no_grad():
                out_h1 = swa_hooked(q_h, c_h, ap_h)
            assert len(hook_calls) == 1, f"expected 1 adaln hook call, got {len(hook_calls)}"
            assert any("descendant_hook" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
            hook_calls.clear()
            with torch.no_grad():
                out_h2 = swa_hooked(q_h, c_h, ap_h)
            assert len(hook_calls) == 1, f"expected 1 adaln hook call on call 2, got {len(hook_calls)}"
            _assert_close(out_h1, out_h2, tol=0.0, msg="reg11 swa stateful hook parity")
        finally:
            h_mod.remove()

        reset_verify_cache()
        swa_cached = _freeze(_CountingSWA(d_atom=32, n_heads=4, half_window=64)).to(dtype=torch.bfloat16)
        mod_c = swa_cached.blocks[0].adaln_modulation
        orig_mod_fwd = mod_c.forward
        mod_calls: list[int] = []

        def _counting_mod_fwd(*a: Any, **kw: Any) -> Any:
            mod_calls.append(1)
            return orig_mod_fwd(*a, **kw)

        mod_c.forward = _counting_mod_fwd  # type: ignore[method-assign]
        try:
            with torch.no_grad():
                swa_cached(q_h, c_h, ap_h)  # populates verify_mismatch_cached
            mod_calls.clear()
            swa_calls.clear()
            reset_dispatch_stats()
            with torch.no_grad():
                swa_cached(q_h, c_h, ap_h)
            assert len(swa_calls) == 1
            assert len(mod_calls) == 1, f"cached verify failure ran adaln_modulation {len(mod_calls)} times"
            assert any("verify_mismatch_cached" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
        finally:
            del mod_c.forward
    finally:
        ef2_plugin.unpatch_esmfold2()
        monkeypatch.setattr(torch.ops.ariax_formers, "diff_transformer_fwd", orig_dt_op)
        reset_verify_cache()


def test_reg_12_unpatch_clears_slabs_and_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(2512)
    afm_backends.reset_backend_caches()

    # 1. Mol-1
    mol1_cls = _make_mol1_stack_cls()
    _install_module_tree(monkeypatch, "mol.model.modules.pairformer", {"PairformerStack": mol1_cls})
    mol1_plugin.unpatch_mol1()
    m_mol1 = _freeze(mol1_cls(with_single=True))
    assert mol1_plugin.patch_mol1().active is True
    with torch.no_grad():
        m_mol1(torch.randn(1, 4, 64) * 0.05, torch.randn(1, 4, 4, 448) * 0.05, pair_mask=torch.ones(1, 4, 4))
    mol1_plugin.unpatch_mol1()
    _assert_no_cache_or_hooks(m_mol1, "mol1")

    # 2. ProMera-2
    class _PM2Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fused_residual = True
            self.tri_mul_out = _FusedTriMul(256, 64, "outgoing")
            self.tri_mul_in = _FusedTriMul(256, 64, "incoming")
            self.transition_z = _SwiGLUTransition(256, 512, packed=True)

        def forward(self, z, pm):
            z = z + self.tri_mul_out(z, pm)
            z = z + self.tri_mul_in(z, pm)
            return z + self.transition_z(z)

    class _PM2Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bf16_state = True
            self.layers = nn.ModuleList([_PM2Layer()])

        def forward(self, z, pm):
            for lyr in self.layers:
                z = lyr(z, pm)
            return z

    _install_module_tree(monkeypatch, "promera2.model.trunk", {"PairformerModule": _PM2Trunk})
    promera2_plugin.unpatch_promera2()
    m_pm2 = _freeze(_PM2Trunk())
    assert promera2_plugin.patch_promera2().active is True
    with torch.no_grad():
        m_pm2(torch.randn(1, 4, 4, 256) * 0.05, torch.ones(1, 4, 4))
    promera2_plugin.unpatch_promera2()
    _assert_no_cache_or_hooks(m_pm2, "promera2")

    # 3. BioEmu2
    class _CueqTiled(_FusedTriMul):
        def __init__(self, c_z: int, c_mid: int, mode: str) -> None:
            super().__init__(c_z, c_mid, mode)
            self._matmul_precision = 3
            self.trimul_variant = "cueq_tiled"

    class _BE2Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tri_mul_out = _CueqTiled(256, 64, "outgoing")
            self.tri_mul_in = _CueqTiled(256, 64, "incoming")
            self.transition_z = _SwiGLUTransition(256, 512, packed=False)
            self.transition_z.use_norm = True

        def forward(self, z, pm):
            z = z + self.tri_mul_out(z, pm)
            z = z + self.tri_mul_in(z, pm)
            return z + self.transition_z(z)

    class _BE2Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_BE2Layer()])

        def forward(self, s, z, pm):
            for lyr in self.layers:
                z = lyr(z, pm)
            return s, z

    _install_module_tree(monkeypatch, "bioemu2.biomoa.modules.pairmixer", {"PairMixerModule": _BE2Trunk})
    bioemu2_plugin.unpatch_bioemu2()
    m_be2 = _freeze(_BE2Trunk())
    assert bioemu2_plugin.patch_bioemu2().active is True
    with torch.no_grad():
        m_be2(None, torch.randn(1, 4, 4, 256) * 0.05, torch.ones(1, 4, 4))
    bioemu2_plugin.unpatch_bioemu2()
    _assert_no_cache_or_hooks(m_be2, "bioemu2")

    # 4. Biohub ESMFold2 (DiffusionTransformer & SWAAtomTransformer via direct class dispatch)
    _install_module_tree(
        monkeypatch,
        "esm.models.esmfold2.layers",
        {
            "DiffusionTransformer": _BiohubDiffTransformer,
            "SWAAtomTransformer": _BiohubSWAAtomTransformer,
        },
    )
    ef2_plugin.unpatch_esmfold2()
    dt = _freeze(_BiohubDiffTransformer(d_model=32, d_pair=16, num_heads=4, d_cond=24))
    swa = _freeze(_BiohubSWAAtomTransformer(d_atom=32, n_heads=4, half_window=64)).to(dtype=torch.bfloat16)
    res_ef2 = ef2_plugin.patch_esmfold2()
    assert res_ef2.active is True
    with torch.no_grad():
        dt(torch.randn(1, 5, 32), torch.randn(1, 5, 24), torch.randn(1, 5, 5, 16))
        th = torch.randn(2, 6, 4, dtype=torch.bfloat16)
        swa(torch.randn(2, 6, 32, dtype=torch.bfloat16), torch.randn(2, 6, 32, dtype=torch.bfloat16), (th.cos(), th.sin()))
    ef2_plugin.unpatch_esmfold2()
    _assert_no_cache_or_hooks(dt, "biohub_dt")
    _assert_no_cache_or_hooks(swa, "biohub_swa")

    # 4b. ESMFold2 custom cache replacement (#12): second patch_module(cache=B) must NOT leak cache A.
    from collections import OrderedDict
    from ariax_formers.plugins import boltz2 as _b2
    from ariax_formers.torch.weight_cache import TorchWeightSlabCache

    class _EF2TriMul(nn.Module):
        def __init__(self, c_z: int = 256, outgoing: bool = True) -> None:
            super().__init__()
            self.outgoing = outgoing
            self.norm_in = nn.LayerNorm(c_z)
            self.linear_a_p = nn.Linear(c_z, c_z, bias=False)
            self.linear_a_g = nn.Linear(c_z, c_z, bias=False)
            self.linear_b_p = nn.Linear(c_z, c_z, bias=False)
            self.linear_b_g = nn.Linear(c_z, c_z, bias=False)
            self.norm_out = nn.LayerNorm(c_z)
            self.linear_z = nn.Linear(c_z, c_z, bias=False)
            self.linear_g = nn.Linear(c_z, c_z, bias=False)

        def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            zn = self.norm_in(z)
            m = mask.unsqueeze(-1).to(zn.dtype)
            a = self.linear_a_p(zn) * torch.sigmoid(self.linear_a_g(zn)) * m
            b = self.linear_b_p(zn) * torch.sigmoid(self.linear_b_g(zn)) * m
            eq = "...ikc,...jkc->...ijc" if self.outgoing else "...kic,...kjc->...ijc"
            return self.linear_z(self.norm_out(torch.einsum(eq, a, b))) * torch.sigmoid(self.linear_g(zn))

    class _EF2SwiGLU(nn.Module):
        def __init__(self, dim: int = 256, factor: int = 2) -> None:
            super().__init__()
            h = dim * factor
            self.norm = nn.LayerNorm(dim)
            self.linear_a = nn.Linear(dim, h, bias=False)
            self.linear_b = nn.Linear(dim, h, bias=False)
            self.linear_o = nn.Linear(h, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xn = self.norm(x)
            return self.linear_o(torch.nn.functional.silu(self.linear_a(xn)) * self.linear_b(xn))

    class _EF2Blk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tri_mul_out = _EF2TriMul(256, outgoing=True)
            self.tri_mul_in = _EF2TriMul(256, outgoing=False)
            self.pair_transition = _EF2SwiGLU(256, factor=2)

        def forward(self, z, pm):
            z = z + self.tri_mul_out(z, pm)
            z = z + self.tri_mul_in(z, pm)
            return z + self.pair_transition(z)

    class _EF2Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_EF2Blk()])

        def forward(self, z, pair_attention_mask=None):
            pm = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device) if pair_attention_mask is None else pair_attention_mask
            for blk in self.blocks:
                z = blk(z, pm)
            return z

    m_ef2 = _freeze(_EF2Trunk())
    cache_a = TorchWeightSlabCache()
    cache_b = TorchWeightSlabCache()
    assert ef2_plugin.patch_module(m_ef2, cache=cache_a).active is True
    try:
        with torch.no_grad():
            m_ef2(torch.randn(1, 4, 4, 256) * 0.05, torch.ones(1, 4, 4))
        assert m_ef2 in cache_a._store
        r_dup = ef2_plugin.patch_module(m_ef2, cache=cache_b)
        assert r_dup.active is True and r_dup.reason == "already_patched"
    finally:
        ef2_plugin.unpatch_module(m_ef2)
    assert m_ef2 not in cache_a._store, "ef2 custom cache A leaked packed slab"
    assert m_ef2 not in cache_b._store, "ef2 custom cache B retained entry"
    _assert_no_cache_or_hooks(m_ef2, "ef2_custom_cache")

    # 5. BoltzGen (MSAModule)
    _install_module_tree(monkeypatch, "boltzgen.model.modules.trunk", {"MSAModule": _BoltzGenMSAModule})
    bg_plugin.unpatch_boltzgen()
    m_bg = _freeze(_BoltzGenMSAModule())
    assert bg_plugin.patch_boltzgen().active is True
    with torch.no_grad():
        m_bg(
            torch.randn(1, 4, 4, 32) * 0.05,
            torch.randn(1, 4, 12) * 0.1,
            {
                "msa": torch.randint(0, 4, (1, 3, 4), dtype=torch.long),
                "has_deletion": torch.rand(1, 3, 4),
                "deletion_value": torch.rand(1, 3, 4),
                "msa_mask": torch.ones(1, 3, 4),
                "token_pad_mask": torch.ones(1, 4),
            },
        )
    bg_plugin.unpatch_boltzgen()
    _assert_no_cache_or_hooks(m_bg, "boltzgen_msa")

    # 6. DISCO (PairformerStack, DiffusionTransformer, AtomTransformer)
    class _DiscoPFBlk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tri_mul_out = _SplitTriMul(128, 64, outgoing=True)
            self.tri_mul_in = _SplitTriMul(128, 64, outgoing=False)
            self.tri_att_start = _TriAttn(128, 4, 32, starting=True)
            self.tri_att_end = _TriAttn(128, 4, 32, starting=False)
            self.pair_transition = _SwiGLUTransition(128, 256, protenix_names=True)
            self.attention_pair_bias = _PairAPB(384, 128, 16, q_bias=True)
            self.single_transition = _SwiGLUTransition(384, 768, protenix_names=True)

        def forward(self, s, z, pm):
            z = z + self.tri_mul_out(z, pm)
            z = z + self.tri_mul_in(z, pm)
            z = z + self.tri_att_start(z, pm)
            z = z + self.tri_att_end(z, pm)
            z = z + self.pair_transition(z)
            s = s + self.attention_pair_bias(s, z)
            s = s + self.single_transition(s)
            return s, z

    class _DiscoPF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_DiscoPFBlk()])

        def forward(self, s, z, pair_mask, use_memory_efficient_kernel=False, use_deepspeed_evo_attention=False, use_lma=False, inplace_safe=False, chunk_size=None):
            del use_memory_efficient_kernel, use_deepspeed_evo_attention, use_lma, inplace_safe, chunk_size
            for blk in self.blocks:
                s, z = blk(s, z, pair_mask)
            return s, z

    class _DiscoAda(nn.Module):
        def __init__(self, c_a: int, c_s: int) -> None:
            super().__init__()
            self.layernorm_a = nn.LayerNorm(c_a, elementwise_affine=False, eps=1e-5)
            self.layernorm_s = nn.LayerNorm(c_s, elementwise_affine=True, bias=False, eps=1e-5)
            self.linear_s = nn.Linear(c_s, c_a, bias=True)
            self.linear_nobias_s = nn.Linear(c_s, c_a, bias=False)

        def forward(self, a, s):
            sn = self.layernorm_s(s)
            return torch.sigmoid(self.linear_s(sn)) * self.layernorm_a(a) + self.linear_nobias_s(sn)

    class _DiscoDTBlk(nn.Module):
        def __init__(self, c_a: int, c_s: int, c_z: int, n_heads: int) -> None:
            super().__init__()
            self.n_heads = n_heads
            apb = nn.Module()
            apb.has_s = True
            apb.n_heads = n_heads
            apb.adaln = _DiscoAda(c_a, c_s)
            apb.layernorm_z = nn.LayerNorm(c_z, bias=False, eps=1e-5)
            apb.linear_nobias_z = nn.Linear(c_z, n_heads, bias=False)
            attn = nn.Module()
            attn.no_heads = n_heads
            attn.c_hidden = c_a // n_heads
            attn.linear_q = nn.Linear(c_a, c_a, bias=True)
            attn.linear_k = nn.Linear(c_a, c_a, bias=False)
            attn.linear_v = nn.Linear(c_a, c_a, bias=False)
            attn.linear_g = nn.Linear(c_a, c_a, bias=False)
            attn.linear_o = nn.Linear(c_a, c_a, bias=False)
            apb.attention = attn
            apb.linear_a_last = nn.Linear(c_s, c_a, bias=True)
            self.attention_pair_bias = apb
            ct = nn.Module()
            ct.adaln = _DiscoAda(c_a, c_s)
            ct.linear_nobias_a1 = nn.Linear(c_a, 2 * c_a, bias=False)
            ct.linear_nobias_a2 = nn.Linear(c_a, 2 * c_a, bias=False)
            ct.linear_nobias_b = nn.Linear(2 * c_a, c_a, bias=False)
            ct.linear_s = nn.Linear(c_s, c_a, bias=True)
            self.conditioned_transition_block = ct

        def forward(self, a, s, z):
            return a, s, z

    class _DiscoDT(nn.Module):
        def __init__(self, c_a: int = 32, c_s: int = 24, c_z: int = 16, n_heads: int = 4) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_DiscoDTBlk(c_a, c_s, c_z, n_heads)])

        def forward(self, a, s, z, n_queries=None, n_keys=None, inplace_safe=False, chunk_size=None):
            del n_queries, n_keys, inplace_safe, chunk_size
            return a

    class _DiscoAT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_queries = 32
            self.n_keys = 128
            self.diffusion_transformer = _DiscoDT(32, 32, 16, 4)

        def forward(self, q, c, p, inplace_safe=False, chunk_size=None):
            del c, p, inplace_safe, chunk_size
            return q

    _install_module_tree(monkeypatch, "disco.model.modules.pairformer", {"PairformerStack": _DiscoPF})
    _install_module_tree(monkeypatch, "disco.model.modules.transformer", {"DiffusionTransformer": _DiscoDT, "AtomTransformer": _DiscoAT})
    px_plugin.unpatch_protenix()
    d_pf, d_dt, d_at = _freeze(_DiscoPF()), _freeze(_DiscoDT()), _freeze(_DiscoAT())
    assert px_plugin.patch_protenix().active is True
    with torch.no_grad():
        d_pf(torch.randn(1, 4, 384) * 0.05, torch.randn(1, 4, 4, 128) * 0.05, torch.ones(1, 4, 4))
        d_dt(torch.randn(1, 4, 32), torch.randn(1, 4, 24), torch.randn(1, 4, 4, 16))
        d_at(torch.randn(1, 128, 32), torch.randn(1, 128, 32), torch.randn(1, 4, 32, 128, 16))
    with _b2._DIFF_PROJ_SLAB_LOCK:
        _b2._DIFF_PROJ_SLAB_CACHE[d_dt] = OrderedDict([(("sentinel",), (object(), 0))])
    assert d_dt in _b2._DIFF_PROJ_SLAB_CACHE
    px_plugin.unpatch_protenix()
    assert d_dt not in _b2._DIFF_PROJ_SLAB_CACHE, "disco _DIFF_PROJ_SLAB_CACHE entry leaked"
    _assert_no_cache_or_hooks(d_pf, "disco_pf")
    _assert_no_cache_or_hooks(d_dt, "disco_dt")
    _assert_no_cache_or_hooks(d_at, "disco_at")


def test_reg_17_boltzgen_inference_mode_all_valid_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.plugins import boltz2 as _b2

    torch.manual_seed(2517)
    afm_backends.reset_backend_caches()
    _install_module_tree(monkeypatch, "boltzgen.model.modules.trunk", {"MSAModule": _BoltzGenMSAModule})
    bg_plugin.unpatch_boltzgen()
    try:
        b, s_msa, n, c_z, c_m, c_emb = 1, 3, 4, 32, 16, 12
        mod = _freeze(_BoltzGenMSAModule(c_m=c_m, c_z=c_z, c_emb=c_emb))
        z = torch.randn(b, n, n, c_z) * 0.05
        emb = torch.randn(b, n, c_emb) * 0.1
        with torch.inference_mode():
            mm_inf = torch.ones(b, s_msa, n)
            tm_inf = torch.ones(b, n)
            feats = {
                "msa": torch.randint(0, 4, (b, s_msa, n), dtype=torch.long),
                "has_deletion": torch.rand(b, s_msa, n),
                "deletion_value": torch.rand(b, s_msa, n),
                "msa_mask": mm_inf,
                "token_pad_mask": tm_inf,
            }
            assert _b2._classify_single_mask_all_valid(mm_inf) is None
            assert _b2._scan_single_mask_uncached(mm_inf) == "all_valid"
            assert bg_plugin._classify_boltzgen_msa_mask(mm_inf, capturing=False) == "all_valid"
            assert bg_plugin._classify_boltzgen_msa_mask(mm_inf, capturing=True) is None
            ref = mod(z, emb, feats)
        res = bg_plugin.patch_boltzgen()
        assert res.active is True
        reset_dispatch_stats()
        with torch.inference_mode():
            got = mod(z, emb, feats)
        st = get_dispatch_stats()
        assert st["total_dispatches"] == 1 and st["total_declines"] == 0, st
        _assert_close(got, ref, tol=1e-4, msg="reg17 boltzgen inference_mode all_valid")

        # #4 + #17: CUDA BF16 and FP32 remain honestly declined until an FP32-residual CUDA kernel exists.
        class _SimCudaTensor(torch.Tensor):
            @property
            def is_cuda(self) -> bool:
                return True

        mod_bf16 = _freeze(_BoltzGenMSAModule(c_m=c_m, c_z=c_z, c_emb=c_emb)).to(dtype=torch.bfloat16)
        z_cuda_bf16 = torch.Tensor._make_subclass(_SimCudaTensor, z.to(torch.bfloat16), False)
        reset_dispatch_stats()
        with torch.inference_mode():
            mod_bf16(z_cuda_bf16, emb.to(torch.bfloat16), feats)
        assert any("msa_reduced_precision_fp32_residual_mismatch" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()

        z_cuda_fp32 = torch.Tensor._make_subclass(_SimCudaTensor, z, False)
        reset_dispatch_stats()
        with torch.inference_mode():
            mod(z_cuda_fp32, emb, feats)
        st_fp32 = get_dispatch_stats()
        assert st_fp32["total_dispatches"] == 0 and st_fp32["total_declines"] >= 1, st_fp32
    finally:
        bg_plugin.unpatch_boltzgen()


def test_reg_18_mol1_graph_capture_no_item(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.torch.weight_cache import pop_capture_guard, push_capture_guard

    torch.manual_seed(2518)
    afm_backends.reset_backend_caches()
    stack_cls = _make_mol1_stack_cls()
    _install_module_tree(monkeypatch, "mol.model.modules.pairformer", {"PairformerStack": stack_cls})
    mol1_plugin.unpatch_mol1()
    orig_item = torch.Tensor.item
    item_calls: list[int] = []

    def _forbid_item(self: torch.Tensor):
        item_calls.append(1)
        raise AssertionError(".item() must not be called during graph capture")

    try:
        m = _freeze(stack_cls(with_single=True)).to(dtype=torch.bfloat16)
        s_bf = (torch.randn(1, 4, 64) * 0.05).to(dtype=torch.bfloat16)
        z_bf = (torch.randn(1, 4, 4, 448) * 0.05).to(dtype=torch.bfloat16)
        pm = torch.ones(1, 4, 4, dtype=torch.bfloat16)
        assert mol1_plugin.patch_mol1().active is True

        # 1. push_capture_guard()
        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
        push_capture_guard()
        try:
            reset_dispatch_stats()
            with torch.no_grad():
                m(s_bf, z_bf, pair_mask=pm)
        finally:
            pop_capture_guard()
            monkeypatch.setattr(torch.Tensor, "item", orig_item)
        assert item_calls == []
        assert any("cuda_graph_capture" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()

        # 2. Mocked CUDA stream capture
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
        try:
            reset_dispatch_stats()
            with torch.no_grad():
                m(s_bf, z_bf, pair_mask=pm)
        finally:
            monkeypatch.setattr(torch.Tensor, "item", orig_item)
        assert item_calls == []
        assert any("cuda_graph_capture" in k for k in get_dispatch_stats()["declines"]), get_dispatch_stats()
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)
        mol1_plugin.unpatch_mol1()
