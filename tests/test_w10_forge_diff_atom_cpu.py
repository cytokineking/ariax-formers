# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 10-A CPU unit tests: AtomWindowAttn bridge/op, DiffusionTransformer convert(), ProteinHunter hooks."""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.torch.convert import convert, inspect_model, unconvert
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import CUBLAS_WS_BYTES, ModelKind, NormKind, OpFlag
from ariax_formers.torch.weight_cache import TorchWeightSlabCache

REPO_ROOT = Path(__file__).resolve().parent.parent
CSRC_ROOT = REPO_ROOT / "csrc"
TORCH_EXT_DIR = CSRC_ROOT / "torch_ext"
CORE_DIR = CSRC_ROOT / "core"


# ---------------------------------------------------------------------------
# Helpers: synthetic single-gated DiffusionTransformer modules
# ---------------------------------------------------------------------------


class _AdaLN(nn.Module):
    def __init__(self, c_s: int, eps: float = 1e-5, *, beta_bias: bool = False) -> None:
        super().__init__()
        self.ln_a = nn.LayerNorm(c_s, eps=eps, elementwise_affine=False)
        self.ln_s = nn.LayerNorm(c_s, eps=eps, bias=False)
        self.gamma = nn.Linear(c_s, c_s, bias=True)
        self.beta = nn.Linear(c_s, c_s, bias=beta_bias)

    def forward(self, a: torch.Tensor, s_cond: torch.Tensor) -> torch.Tensor:
        a_norm = self.ln_a(a)
        s_norm = self.ln_s(s_cond)
        return torch.sigmoid(self.gamma(s_norm)) * a_norm + self.beta(s_norm)


class _DiffAPB(nn.Module):
    def __init__(
        self,
        c_s: int,
        h_s: int,
        c_z: int = 0,
        *,
        precomputed_bias: bool = False,
        q_bias: bool = False,
        go_bias: bool = False,
        eps: float = 1e-5,
        attn_mask_bias: float = -1e9,
        use_qk_norm: bool = False,
    ) -> None:
        super().__init__()
        assert c_s % h_s == 0
        self.num_heads = h_s
        self.d_s = c_s // h_s
        self.precomputed_bias = precomputed_bias
        self.attn_mask_bias = float(attn_mask_bias)
        self.use_qk_norm = use_qk_norm
        self.adaln = _AdaLN(c_s, eps=eps)
        self.proj_q = nn.Linear(c_s, c_s, bias=q_bias)
        self.proj_k = nn.Linear(c_s, c_s, bias=False)
        self.proj_v = nn.Linear(c_s, c_s, bias=False)
        self.proj_g = nn.Linear(c_s, c_s, bias=go_bias)
        self.proj_o = nn.Linear(c_s, c_s, bias=go_bias)
        if not precomputed_bias:
            self.norm_z = nn.LayerNorm(c_z, eps=eps, bias=False)
            self.proj_z = nn.Linear(c_z, h_s, bias=False)
        self.og = nn.Linear(c_s, c_s, bias=True)
        if use_qk_norm:
            self.q_norm = nn.LayerNorm(self.d_s)
            self.k_norm = nn.LayerNorm(self.d_s)

    def forward(
        self,
        a: torch.Tensor,
        s_cond: torch.Tensor,
        z_or_bias: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if s_cond.ndim == 2:
            s_cond = s_cond.unsqueeze(0).expand(a.shape[0], -1, -1)
        elif s_cond.shape[0] == 1 and a.shape[0] > 1:
            s_cond = s_cond.expand(a.shape[0], -1, -1)
        h = self.adaln(a, s_cond)
        bsz, seq_len, _ = h.shape
        q = self.proj_q(h).reshape(bsz, seq_len, self.num_heads, self.d_s)
        k = self.proj_k(h).reshape(bsz, seq_len, self.num_heads, self.d_s)
        v = self.proj_v(h).reshape(bsz, seq_len, self.num_heads, self.d_s)
        g = torch.sigmoid(self.proj_g(h)).reshape(bsz, seq_len, self.num_heads, self.d_s)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.precomputed_bias:
            bias = z_or_bias
            if bias.ndim == 4 and bias.shape[0] == 1:
                bias = bias[0]
        else:
            zf = self.norm_z(z_or_bias)
            bias = self.proj_z(zf)
            if zf.ndim == 3:
                bias = bias.permute(2, 0, 1)  # [H, L, L]
            else:
                bias = bias.permute(0, 3, 1, 2)  # [B/1, H, L, L]
        logits = torch.einsum("bihd,bjhd->bhij", q.float(), k.float()) * (1.0 / math.sqrt(float(self.d_s))) + bias.float()
        if mask is not None:
            sm = mask.float()
            logits = logits + (1.0 - sm.unsqueeze(-2).unsqueeze(-2)) * self.attn_mask_bias
        probs = torch.softmax(logits, dim=-1)
        out = torch.einsum("bhij,bjhd->bihd", probs, v.float()).to(a.dtype) * g
        out = self.proj_o(out.reshape(bsz, seq_len, -1))
        return out * torch.sigmoid(self.og(s_cond))


class _DiffSwiGLU(nn.Module):
    def __init__(self, c_s: int, trans_factor: int = 2, eps: float = 1e-5) -> None:
        super().__init__()
        hidden = c_s * trans_factor
        self.adaln = _AdaLN(c_s, eps=eps)
        self.fc1 = nn.Linear(c_s, hidden, bias=False)
        self.fc2 = nn.Linear(c_s, hidden, bias=False)
        self.fc3 = nn.Linear(hidden, c_s, bias=False)
        self.og = nn.Linear(c_s, c_s, bias=True)

    def forward(self, a: torch.Tensor, s_cond: torch.Tensor) -> torch.Tensor:
        if s_cond.ndim == 2:
            s_cond = s_cond.unsqueeze(0).expand(a.shape[0], -1, -1)
        elif s_cond.shape[0] == 1 and a.shape[0] > 1:
            s_cond = s_cond.expand(a.shape[0], -1, -1)
        h = self.adaln(a, s_cond)
        out = self.fc3(F.silu(self.fc1(h)) * self.fc2(h))
        return out * torch.sigmoid(self.og(s_cond))


class _DiffBlock(nn.Module):
    def __init__(
        self,
        c_s: int,
        h_s: int,
        c_z: int = 0,
        *,
        trans_factor: int = 2,
        precomputed_bias: bool = False,
        q_bias: bool = False,
        go_bias: bool = False,
        attn_mask_bias: float = -1e9,
        use_qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.attention = _DiffAPB(
            c_s, h_s, c_z,
            precomputed_bias=precomputed_bias,
            q_bias=q_bias,
            go_bias=go_bias,
            attn_mask_bias=attn_mask_bias,
            use_qk_norm=use_qk_norm,
        )
        self.transition = _DiffSwiGLU(c_s, trans_factor=trans_factor)

    def forward(
        self,
        a: torch.Tensor,
        s_cond: torch.Tensor,
        z_or_bias: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        a = a + self.attention(a, s_cond, z_or_bias, mask=mask)
        a = a + self.transition(a, s_cond)
        return a


class _DiffTransformerBase(nn.Module):
    def __init__(
        self,
        *,
        n_blocks: int = 2,
        c_s: int = 128,
        h_s: int = 4,
        c_z: int = 64,
        trans_factor: int = 2,
        precomputed_bias: bool = False,
        q_bias: bool = False,
        go_bias: bool = False,
        attn_mask_bias: float = -1e9,
        use_qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.precomputed_bias = precomputed_bias
        self.layers = nn.ModuleList(
            [
                _DiffBlock(
                    c_s, h_s, 0 if precomputed_bias else c_z,
                    trans_factor=trans_factor,
                    precomputed_bias=precomputed_bias,
                    q_bias=q_bias,
                    go_bias=go_bias,
                    attn_mask_bias=attn_mask_bias,
                    use_qk_norm=use_qk_norm,
                )
                for _ in range(n_blocks)
            ]
        )


def _make_diff_cls(module_name: str, cls_name: str, sig_style: str):
    if sig_style == "bias_kw":
        class _DT(_DiffTransformerBase):
            def forward(
                self,
                a: torch.Tensor,
                s: torch.Tensor,
                bias: torch.Tensor,
                mask: torch.Tensor | None = None,
            ) -> torch.Tensor:
                for i, blk in enumerate(self.layers):
                    blk_b = bias[i] if (bias.ndim == 4 and bias.shape[0] == len(self.layers)) else bias
                    a = blk(a, s, blk_b, mask=mask)
                return a
    else:
        class _DT(_DiffTransformerBase):
            def forward(
                self,
                a: torch.Tensor,
                s: torch.Tensor,
                z: torch.Tensor,
                mask: torch.Tensor | None = None,
                pair_mask: torch.Tensor | None = None,
            ) -> torch.Tensor:
                _ = pair_mask
                for blk in self.layers:
                    a = blk(a, s, z, mask=mask)
                return a

    _DT.__module__ = module_name
    _DT.__name__ = cls_name
    _DT.__qualname__ = cls_name
    return _DT


def _init_frozen(mod: nn.Module, seed: int = 7, scale: float = 0.08) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "ln" in name or "norm" in name:
                p.copy_(torch.ones_like(p) + 0.05 * torch.randn(p.shape, generator=g, dtype=p.dtype))
            else:
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)
            p.requires_grad_(False)


def _independent_atom_window_ref(
    a_in: torch.Tensor,
    w_qkvg: torch.Tensor,
    o_w: torch.Tensor,
    *,
    h_heads: int,
    d_head: int,
    bias: torch.Tensor | None = None,
    z_atom: torch.Tensor | None = None,
    z_proj_w: torch.Tensor | None = None,
    z_proj_b: torch.Tensor | None = None,
    ln_z_s: torch.Tensor | None = None,
    ln_z_b: torch.Tensor | None = None,
    norm_z_kind: int = 0,
    q_b: torch.Tensor | None = None,
    g_b: torch.Tensor | None = None,
    o_b: torch.Tensor | None = None,
    q_window_start: torch.Tensor | None = None,
    k_window_start: torch.Tensor | None = None,
    atom_mask_u8: torch.Tensor | None = None,
    clamp_k_window: bool = False,
    has_gate: bool = True,
    scale_override: float = 0.0,
    eps_z: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, n_atoms, _ = a_in.shape
    eff_w = bias.shape[0] if bias is not None else z_atom.shape[0]
    if bias is None:
        assert z_atom is not None and z_proj_w is not None
        zf = z_atom.float()
        if norm_z_kind == 0:
            zf = F.layer_norm(zf, (zf.shape[-1],), weight=ln_z_s, bias=ln_z_b, eps=eps_z)
        elif norm_z_kind == 1:
            zf = zf * torch.rsqrt((zf * zf).mean(dim=-1, keepdim=True) + eps_z)
            if ln_z_s is not None:
                zf = zf * ln_z_s
            if ln_z_b is not None:
                zf = zf + ln_z_b
        bias_f = F.linear(zf, z_proj_w.float(), z_proj_b.float() if z_proj_b is not None else None).permute(0, 3, 1, 2)
    else:
        bias_f = bias.float()

    q, k, v, g = F.linear(a_in.float(), w_qkvg.float()).chunk(4, dim=-1)
    if q_b is not None:
        q = q + q_b.float()
    if g_b is not None:
        g = g + g_b.float()
    q = q.view(bsz, n_atoms, h_heads, d_head)
    k = k.view(bsz, n_atoms, h_heads, d_head)
    v = v.view(bsz, n_atoms, h_heads, d_head)
    g = g.view(bsz, n_atoms, h_heads, d_head)

    scale = scale_override if scale_override > 0.0 else (1.0 / math.sqrt(float(d_head)))
    flt_max = float(torch.finfo(torch.float32).max)
    o_attn = torch.zeros(bsz, n_atoms, h_heads, d_head)
    lse = torch.full((bsz, h_heads, n_atoms), -flt_max)
    for w in range(eff_w):
        qs = int(q_window_start[w]) if q_window_start is not None else w * 32
        if k_window_start is not None:
            ks = int(k_window_start[w])
        else:
            ks = w * 32 - 48
            if clamp_k_window:
                ks = min(max(0, ks), max(0, n_atoms - 128))
        for qr in range(32):
            qi = qs + qr
            if not (0 <= qi < n_atoms):
                continue
            valid_ks = []
            valid_kcs = []
            for kc in range(128):
                ki = ks + kc
                if 0 <= ki < n_atoms and (atom_mask_u8 is None or int(atom_mask_u8[ki]) != 0):
                    valid_ks.append(ki)
                    valid_kcs.append(kc)
            if not valid_ks:
                o_attn[:, qi] = 0.0
                lse[:, :, qi] = -flt_max
                continue
            kb = k[:, valid_ks]  # [B, K, H, D]
            vb = v[:, valid_ks]
            bb = bias_f[w, :, qr, valid_kcs].unsqueeze(0)  # [1, H, K]
            sc = torch.einsum("bhd,bkhd->bhk", q[:, qi], kb) * scale + bb
            m = sc.amax(dim=-1, keepdim=True)
            ex = torch.exp(sc - m)
            den = ex.sum(dim=-1, keepdim=True)
            ow = torch.einsum("bhk,bkhd->bhd", ex / den, vb)
            if has_gate:
                ow = ow * torch.sigmoid(g[:, qi])
            o_attn[:, qi] = ow
            lse[:, :, qi] = (m + torch.log(den)).squeeze(-1)
    a_out = F.linear(o_attn.reshape(bsz, n_atoms, h_heads * d_head), o_w.float(), o_b.float() if o_b is not None else None)
    return a_out, bias_f, lse


# ---------------------------------------------------------------------------
# 1. AtomWindowAttn op, CPU ref, FakeTensor, autograd, and C++20 syntax checks
# ---------------------------------------------------------------------------


def test_atom_window_attn_ref_bias_and_z_proj_parity():
    g = torch.Generator().manual_seed(123)
    bsz, n_atoms, c_atom, h_heads, d_head, c_ap = 2, 45, 32, 4, 8, 16
    hd = h_heads * d_head
    eff_w = (n_atoms + 31) // 32

    a_in = torch.randn(bsz, n_atoms, c_atom, generator=g) * 0.3
    w_qkvg = torch.randn(4 * hd, c_atom, generator=g) * 0.2
    o_w = torch.randn(c_atom, hd, generator=g) * 0.2
    q_b = torch.randn(hd, generator=g) * 0.1
    g_b = torch.randn(hd, generator=g) * 0.1
    o_b = torch.randn(c_atom, generator=g) * 0.1
    bias = torch.randn(eff_w, h_heads, 32, 128, generator=g) * 0.2
    mask = torch.ones(n_atoms, dtype=torch.uint8)
    mask[3::7] = 0
    ws = torch.empty((0,), dtype=torch.uint8)
    empty_f = torch.empty((0,), dtype=torch.float32)
    empty_t = torch.empty((0,), dtype=torch.float32)
    empty_i = torch.empty((0,), dtype=torch.int32)

    # 1) Precomputed bias, masked, default centered vs clamped windows, with/without gate.
    for clamp in (False, True):
        for has_gate in (True, False):
            scale_ov = 0.0 if has_gate else 0.25
            got_a, got_b, got_lse = torch.ops.ariax_formers.atom_window_attn_fwd(
                a_in, w_qkvg, o_w, q_b, g_b, o_b, empty_t, bias,
                empty_f, empty_f, empty_t, empty_f, empty_i, empty_i, mask, ws,
                h_heads, d_head, 0, 0, True, False, clamp, has_gate, 0,
                1e-5, scale_ov, -1e9, 0, True, True,
            )
            ref_a, ref_b, ref_lse = _independent_atom_window_ref(
                a_in, w_qkvg, o_w, h_heads=h_heads, d_head=d_head, bias=bias,
                q_b=q_b, g_b=g_b, o_b=o_b, atom_mask_u8=mask,
                clamp_k_window=clamp, has_gate=has_gate, scale_override=scale_ov,
            )
            assert torch.allclose(got_a, ref_a, atol=1e-5, rtol=1e-5)
            assert torch.allclose(got_b, ref_b, atol=1e-5, rtol=1e-5)
            assert torch.allclose(got_lse, ref_lse, atol=1e-5, rtol=1e-5)

    # 2) Explicit q_window_start / k_window_start + all-masked window.
    q_ws = torch.tensor([0, 20], dtype=torch.int32)
    k_ws = torch.tensor([0, 200], dtype=torch.int32)  # window 1 entirely OOB -> zeros & -FLT_MAX
    got_a, got_b, got_lse = torch.ops.ariax_formers.atom_window_attn_fwd(
        a_in, w_qkvg, o_w, empty_f, empty_f, empty_f, empty_t, bias,
        empty_f, empty_f, empty_t, empty_f, q_ws, k_ws, torch.empty((0,), dtype=torch.uint8), ws,
        h_heads, d_head, eff_w, 0, True, False, False, True, 0,
        1e-5, 0.0, -1e9, 0, False, True,
    )
    ref_a, _, ref_lse = _independent_atom_window_ref(
        a_in, w_qkvg, o_w, h_heads=h_heads, d_head=d_head, bias=bias,
        q_window_start=q_ws, k_window_start=k_ws,
    )
    assert got_b.numel() == 0
    assert torch.allclose(got_a, ref_a, atol=1e-5, rtol=1e-5)
    assert torch.allclose(got_lse, ref_lse, atol=1e-5, rtol=1e-5)
    # Atoms 20..44 were overwritten by all-OOB window 1 -> exact zero output & -FLT_MAX LSE.
    assert torch.equal(got_a[:, 20:], torch.zeros_like(got_a[:, 20:]))
    assert torch.all(got_lse[:, :, 20:] == -torch.finfo(torch.float32).max)

    # 3) Fused z_atom_in -> bias projection for LN (0), RMS (1), and IDENTITY (2).
    z_atom = torch.randn(eff_w, 32, 128, c_ap, generator=g) * 0.3
    z_proj_w = torch.randn(h_heads, c_ap, generator=g) * 0.2
    z_proj_b = torch.randn(h_heads, generator=g) * 0.05
    ln_z_s = torch.ones(c_ap) + 0.1 * torch.randn(c_ap, generator=g)
    ln_z_b = 0.05 * torch.randn(c_ap, generator=g)
    for nk, use_off in ((0, True), (1, False), (2, False)):
        got_a, got_b, got_lse = torch.ops.ariax_formers.atom_window_attn_fwd(
            a_in, w_qkvg, o_w, empty_f, empty_f, empty_f, z_atom, empty_t,
            ln_z_s, ln_z_b if use_off else empty_f, z_proj_w, z_proj_b,
            empty_i, empty_i, torch.empty((0,), dtype=torch.uint8), ws,
            h_heads, d_head, 0, nk, True, use_off, False, True, 0,
            1e-5, 0.0, -1e9, 0, True, True,
        )
        ref_a, ref_b, ref_lse = _independent_atom_window_ref(
            a_in, w_qkvg, o_w, h_heads=h_heads, d_head=d_head,
            z_atom=z_atom, z_proj_w=z_proj_w, z_proj_b=z_proj_b,
            ln_z_s=ln_z_s, ln_z_b=ln_z_b if use_off else None, norm_z_kind=nk,
        )
        assert torch.allclose(got_a, ref_a, atol=1e-5, rtol=1e-5)
        assert torch.allclose(got_b, ref_b, atol=1e-5, rtol=1e-5)
        assert torch.allclose(got_lse, ref_lse, atol=1e-5, rtol=1e-5)


def test_atom_window_attn_faketensor_and_autograd_contract():
    bsz, n_atoms, c_atom, h_heads, d_head = 3, 70, 64, 4, 16
    hd = h_heads * d_head
    eff_w = (n_atoms + 31) // 32
    with FakeTensorMode():
        empty_f = torch.empty((0,), dtype=torch.float32)
        empty_i = torch.empty((0,), dtype=torch.int32)
        empty_u8 = torch.empty((0,), dtype=torch.uint8)
        empty_bf = torch.empty((0,), dtype=torch.bfloat16)
        a_in = torch.empty((bsz, n_atoms, c_atom), dtype=torch.bfloat16)
        w_qkvg = torch.empty((4 * hd, c_atom), dtype=torch.bfloat16)
        o_w = torch.empty((c_atom, hd), dtype=torch.bfloat16)
        bias = torch.empty((eff_w, h_heads, 32, 128), dtype=torch.bfloat16)
        ws = torch.empty((CUBLAS_WS_BYTES,), dtype=torch.uint8)
        o1, b1, l1 = torch.ops.ariax_formers.atom_window_attn_fwd(
            a_in, w_qkvg, o_w, empty_f, empty_f, empty_f, empty_bf, bias,
            empty_f, empty_f, empty_bf, empty_f, empty_i, empty_i, empty_u8, ws,
            h_heads, d_head, 0, 0, True, False, False, True, 0,
            1e-5, 0.0, -1e9, 0, False, False,
        )
        assert tuple(o1.shape) == (bsz, n_atoms, c_atom) and o1.dtype == torch.bfloat16
        assert b1.numel() == 0 and l1.numel() == 0

        o2, b2, l2 = torch.ops.ariax_formers.atom_window_attn_fwd(
            a_in, w_qkvg, o_w, empty_f, empty_f, empty_f, empty_bf, bias,
            empty_f, empty_f, empty_bf, empty_f, empty_i, empty_i, empty_u8, ws,
            h_heads, d_head, 0, 0, True, False, False, True, 0,
            1e-5, 0.0, -1e9, 0, True, True,
        )
        assert tuple(o2.shape) == (bsz, n_atoms, c_atom)
        assert tuple(b2.shape) == (eff_w, h_heads, 32, 128) and b2.dtype == torch.bfloat16
        assert tuple(l2.shape) == (bsz, h_heads, n_atoms) and l2.dtype == torch.float32

    # Autograd backward raises NotImplementedError (matching diff_transformer_fwd).
    empty_f = torch.empty((0,), dtype=torch.float32)
    empty_i = torch.empty((0,), dtype=torch.int32)
    empty_u8 = torch.empty((0,), dtype=torch.uint8)
    a_req = torch.randn(1, 16, 16, requires_grad=True)
    w_q = torch.randn(4 * 16, 16) * 0.05
    w_o = torch.randn(16, 16) * 0.05
    b_t = torch.zeros(1, 2, 32, 128)
    out, sb, sl = torch.ops.ariax_formers.atom_window_attn_fwd(
        a_req, w_q, w_o, empty_f, empty_f, empty_f, torch.empty((0,)), b_t,
        empty_f, empty_f, torch.empty((0,)), empty_f, empty_i, empty_i, empty_u8, empty_u8,
        2, 8, 0, 0, True, False, False, True, 0,
        1e-5, 0.0, -1e9, 0, True, True,
    )
    assert not sb.requires_grad and not sl.requires_grad
    with pytest.raises(NotImplementedError, match="atom_window_attn_fwd"):
        out.sum().backward()

    assert "atom_window_attn_fwd" in torch_ops.__all__


def test_afm_torch_bridge_atom_window_cpp20_werror_and_schema(tmp_path: Path):
    bridge_path = TORCH_EXT_DIR / "afm_torch_bridge.cpp"
    src = bridge_path.read_text(encoding="utf-8")
    code = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    code = re.sub(r"//.*", "", code)
    for forbidden in ("cudaMalloc", "cudaFree", "cublasCreate", "cublasGemm", "<<<", "__global__", "TORCH_LIBRARY"):
        assert forbidden not in code, f"Forbidden token {forbidden!r} in afm_torch_bridge.cpp"
    assert "dlsym(" in code and "afm_pf_atom_window_attn_fwd" in code
    assert '"afm_torch_atom_window_attn_fwd"' in code
    assert "py_atom_window_attn_fwd" in code

    # Verify pybind11 arg names match ops.py schema verbatim.
    schema = torch._C._jit_get_schemas_for_operator("ariax_formers::atom_window_attn_fwd")[0]
    schema_names = [arg.name for arg in schema.arguments]
    pybind_block = src[src.index('"afm_torch_atom_window_attn_fwd"'):]
    pybind_block = pybind_block[:pybind_block.index(");")]
    pybind_names = re.findall(r'py::arg\("([^"]+)"\)', pybind_block)
    assert pybind_names == schema_names

    # Compile CPU-stub and CUDA-stub modes under C++20 -Wall -Wextra -Werror.
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None
    import sysconfig
    from torch.utils import cpp_extension

    stub_inc = tmp_path / "cuda_stub"
    (stub_inc / "ATen" / "cuda").mkdir(parents=True)
    (stub_inc / "c10" / "cuda").mkdir(parents=True)
    (stub_inc / "cuda_runtime.h").write_text(
        "struct cudaDeviceProp { int major; int minor; };\n"
        "using cudaStream_t = void*;\n",
        encoding="utf-8",
    )
    (stub_inc / "ATen" / "cuda" / "CUDAContext.h").write_text(
        "#include <cuda_runtime.h>\n"
        "#include <c10/core/Device.h>\n"
        "namespace at::cuda {\n"
        "inline cudaDeviceProp* getDeviceProperties(c10::DeviceIndex) { static cudaDeviceProp p{9, 0}; return &p; }\n"
        "inline cudaDeviceProp* getCurrentDeviceProperties() { static cudaDeviceProp p{9, 0}; return &p; }\n"
        "}\n",
        encoding="utf-8",
    )
    (stub_inc / "c10" / "cuda" / "CUDAGuard.h").write_text(
        "#include <c10/core/Device.h>\n"
        "namespace c10::cuda { struct CUDAGuard { explicit CUDAGuard(c10::DeviceIndex) {} }; }\n",
        encoding="utf-8",
    )
    (stub_inc / "c10" / "cuda" / "CUDAStream.h").write_text(
        "#include <c10/core/Device.h>\n"
        "namespace c10::cuda {\n"
        "struct CUDAStream { void* stream() const { return nullptr; } };\n"
        "inline CUDAStream getCurrentCUDAStream(c10::DeviceIndex = -1) { return {}; }\n"
        "}\n",
        encoding="utf-8",
    )

    cxx11 = int(getattr(getattr(torch, "_C", None), "_GLIBCXX_USE_CXX11_ABI", 1))
    base_cmd = [
        cxx, "-std=c++20", "-O0", "-fPIC", "-Wall", "-Wextra", "-Werror",
        f"-D_GLIBCXX_USE_CXX11_ABI={cxx11}",
        "-DTORCH_EXTENSION_NAME=afm_w10_syntax_test",
        f"-I{TORCH_EXT_DIR}",
        f"-I{CORE_DIR}",
    ]
    for inc in cpp_extension.include_paths(device_type="cpu"):
        base_cmd.extend(["-isystem", str(inc)])
    py_inc = sysconfig.get_path("include")
    if py_inc:
        base_cmd.extend(["-isystem", str(py_inc)])

    for label, extra in (
        ("cpu_stub", []),
        ("cuda_stub", ["-DAFM_TORCH_HAS_CUDA=1", f"-I{stub_inc}"]),
    ):
        proc = subprocess.run(
            [*base_cmd, *extra, "-fsyntax-only", str(bridge_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"afm_torch_bridge.cpp ({label}) failed:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. DiffusionTransformer convert() unlock & fail-open safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mod_name", "dialect", "precomp", "sig_style", "q_bias", "bsz", "bcast_s", "per_blk_bias"),
    [
        ("boltz.model.modules.transformersv2", "boltz2", False, "z_kw", False, 1, False, False),
        ("protenix.model.modules.transformer", "protenix", False, "z_kw", True, 1, False, False),
        ("openfold3.core.model.layers.diffusion", "openfold3", False, "z_kw", True, 5, True, False),
        ("transformers.models.esmfold2.diff", "esmfold2", True, "bias_kw", False, 1, False, False),
        ("transformers.models.esmfold2.diff", "esmfold2", True, "bias_kw", False, 5, True, False),
        ("transformers.models.esmfold2.diff", "esmfold2", True, "bias_kw", False, 5, False, True),
    ],
)
def test_convert_diffusion_transformer_dialects_verify_and_step_changes(
    mod_name: str,
    dialect: str,
    precomp: bool,
    sig_style: str,
    q_bias: bool,
    bsz: int,
    bcast_s: bool,
    per_blk_bias: bool,
):
    cls = _make_diff_cls(mod_name, "DiffusionTransformer", sig_style)
    c_s, h_s, c_z, n_blk, seq_len = 128, 4, 64, 2, 10
    mask_bias = -1e6 if dialect == "boltz2" else -1e9
    mod = cls(
        n_blocks=n_blk, c_s=c_s, h_s=h_s, c_z=c_z,
        trans_factor=2, precomputed_bias=precomp, q_bias=q_bias,
        attn_mask_bias=mask_bias,
    ).eval()
    _init_frozen(mod, seed=17 + bsz)

    g = torch.Generator().manual_seed(33 + bsz)
    a1 = torch.randn(bsz, seq_len, c_s, generator=g) * 0.2
    a2 = torch.randn(bsz, seq_len, c_s, generator=g) * 0.2
    s_shape = (1, seq_len, c_s) if bcast_s else (bsz, seq_len, c_s)
    s1 = torch.randn(*s_shape, generator=g) * 0.2
    s2 = torch.randn(*s_shape, generator=g) * 0.2
    if precomp:
        zb = torch.randn(n_blk if per_blk_bias else h_s, *([h_s] if per_blk_bias else []), seq_len, seq_len, generator=g) * 0.15
    else:
        zb = torch.randn(1, seq_len, seq_len, c_z, generator=g) * 0.15
    mask = torch.ones(seq_len)
    mask[-2:] = 0.0

    ref1 = mod(a1, s1, zb, mask=mask)
    ref2 = mod(a2, s2, zb, mask=mask)

    cache = TorchWeightSlabCache()
    rep = convert(mod, mode="inference", verify=True, cache=cache)
    assert rep.total_converted == 1, rep.to_dict()
    desc = rep.converted[0]
    assert desc.arch.family == "diffusion_transformer"
    assert desc.arch.dialect == dialect
    assert desc.arch.model_kind == int(ModelKind.DIFFUSION)
    assert bool(desc.arch.op_flags & int(OpFlag.SINGLE_ADALN))
    assert bool(desc.arch.op_flags & int(OpFlag.SINGLE_PRECOMPUTED_BIAS)) == precomp

    got1 = mod(a1, s1, zb, mask=mask)
    got2 = mod(a2, s2, zb, mask=mask)
    assert torch.allclose(got1, ref1, atol=1e-4, rtol=1e-4)
    assert torch.allclose(got2, ref2, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(got1, got2)
    assert len(rep.reverted) == 0
    assert cache.stats()["misses"] == 1
    assert len(cache) == 1
    assert rep.stats()["native_hits"] >= 2

    # Unconvert restores original forward cleanly.
    assert unconvert(mod) == 1
    assert "forward" not in mod.__dict__
    assert torch.allclose(mod(a1, s1, zb, mask=mask), ref1, atol=1e-6)


def test_convert_diffusion_transformer_fail_open_and_rejections():
    cls = _make_diff_cls("boltz.model.modules.transformersv2", "DiffusionTransformer", "z_kw")

    # 1. Runtime input.requires_grad=True fails open cleanly (diffusion is forward-only).
    mod = cls(n_blocks=1, c_s=128, h_s=4, c_z=64, trans_factor=2).eval()
    _init_frozen(mod, seed=91)
    rep = convert(mod, verify=True)
    assert rep.total_converted == 1
    a = torch.randn(2, 8, 128, requires_grad=True)
    s = torch.randn(2, 8, 128)
    z = torch.randn(1, 8, 8, 64)
    out = mod(a, s, z)
    assert out.requires_grad
    assert rep.stats()["fallback_hits"] == 1
    # Also non-None pair_mask fails open cleanly.
    pm = torch.ones(8, 8)
    out_pm = mod(a.detach(), s, z, pair_mask=pm)
    assert torch.isfinite(out_pm).all()
    assert rep.stats()["fallback_hits"] == 2
    unconvert(mod)

    # 2. Eval module with param.requires_grad=True wraps as eval_nograd_only
    #    (accelerates in no_grad/inference_mode, fails open with autograd on);
    #    training=True still fails open at convert time.
    m_grad = cls(n_blocks=1, c_s=128, h_s=4, c_z=64, trans_factor=2).eval()
    r_g = convert(m_grad)
    assert r_g.total_converted == 1
    assert r_g.converted[0].arch.requires_grad_mode == "eval_nograd_only"
    try:
        with torch.no_grad():
            _ = m_grad(a.detach(), s, z)
        assert r_g.stats()["native_hits"] == 1
        out_g = m_grad(a.detach(), s, z)
        assert out_g.requires_grad
        assert r_g.stats()["fallback_hits"] == 1
    finally:
        unconvert(m_grad)

    m_tr = cls(n_blocks=1, c_s=128, h_s=4, c_z=64, trans_factor=2).train()
    _init_frozen(m_tr, seed=92)
    r_tr = convert(m_tr)
    assert r_tr.total_converted == 0 and r_tr.rejected[0].status == "fail_open"
    assert r_tr.rejected[0].reason == "training_mode"

    # 3. Wave 11: use_qk_norm converts cleanly with DIFF_QK_NORM (1<<32).
    m_qk = cls(n_blocks=1, c_s=128, h_s=4, c_z=64, trans_factor=2, use_qk_norm=True).eval()
    _init_frozen(m_qk, seed=93)
    r_qk = convert(m_qk)
    assert r_qk.total_converted == 1
    assert bool(r_qk.converted[0].arch.op_flags & (1 << 32))
    unconvert(m_qk)

    # 4. Unsupported C_s=64 rejected cleanly.
    m_c64 = cls(n_blocks=1, c_s=64, h_s=4, c_z=64, trans_factor=2).eval()
    _init_frozen(m_c64, seed=94)
    r_c64 = convert(m_c64)
    assert r_c64.total_converted == 0 and r_c64.rejected[0].reason == "unsupported_c_s_64"

    # 5. Double-gated BoltzGen DiffusionTransformer MUST remain rejected.
    class _DoubleGateTrans(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            self.adaln = _AdaLN(d)
            self.p1 = nn.Linear(d, d * 2, bias=False)
            self.p2 = nn.Linear(d, d * 2, bias=False)
            self.p3 = nn.Linear(d, d * 2, bias=False)
            self.po = nn.Linear(d * 2, d, bias=False)

        def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            h = self.adaln(a, s)
            return self.po((F.silu(self.p1(h)) * self.p2(h)) * self.p3(h))

    class _BGBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = _DiffAPB(128, 4, 64)
            self.transition = _DoubleGateTrans(128)

    class _BGDiff(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_BGBlock()])

        def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            return a

    _BGDiff.__name__ = "DiffusionTransformer"
    bg_diff = _BGDiff().eval()
    _init_frozen(bg_diff, seed=95)
    descs = inspect_model(bg_diff)
    assert len(descs) == 1
    assert descs[0].eligible is False
    assert descs[0].reason == "boltzgen_double_gated_transition_unsupported"


# ---------------------------------------------------------------------------
# 3. Protein-Hunter diffusion & atom_window_attn hooks
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# 4. Zero eager torch / jax import on `import ariax_formers`
# ---------------------------------------------------------------------------


def test_zero_eager_torch_jax_import():
    script = f"""
import importlib.abc, pathlib, sys
BLOCKED = {{"jax", "jaxlib", "jax_metal", "libtpu", "torch"}}
attempts = []
class _B(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            attempts.append(fullname)
            raise ModuleNotFoundError(fullname)
        return None
sys.meta_path.insert(0, _B())
import ariax_formers
import ariax_formers.plugins.boltz2
assert not attempts, f"Unexpected eager accelerator imports: {{attempts}}"
assert pathlib.Path(ariax_formers.__file__).resolve() == pathlib.Path({str(REPO_ROOT / 'python' / 'ariax_formers' / '__init__.py')!r}).resolve()
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        env={"PYTHONPATH": str(REPO_ROOT / "python"), "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 5. Pre-GPU Audit Regression Tests (W10-Fix-BridgeConvert)
# ---------------------------------------------------------------------------


def test_atom_window_attn_partial_and_custom_q_routes_to_fallback(monkeypatch: pytest.MonkeyPatch):
    g = torch.Generator().manual_seed(2026)
    bsz, n_atoms, c_atom, h_heads, d_head = 2, 64, 32, 4, 8
    hd = h_heads * d_head
    a_in = torch.randn(bsz, n_atoms, c_atom, generator=g).to(torch.bfloat16)
    w_qkvg = (torch.randn(4 * hd, c_atom, generator=g) * 0.1).to(torch.bfloat16)
    o_w = (torch.randn(c_atom, hd, generator=g) * 0.1).to(torch.bfloat16)
    empty_f = torch.empty((0,), dtype=torch.float32)
    empty_bf = torch.empty((0,), dtype=torch.bfloat16)
    empty_i = torch.empty((0,), dtype=torch.int32)
    empty_u8 = torch.empty((0,), dtype=torch.uint8)
    ws = torch.empty((CUBLAS_WS_BYTES,), dtype=torch.uint8)

    native_calls: list[int] = []

    class _FakeExt:
        def afm_torch_atom_window_attn_fwd(self, *args):
            native_calls.append(int(args[18]))  # w_windows
            raise AssertionError("native_should_not_run_for_partial_or_custom_q")

    monkeypatch.setattr(torch_ops, "_maybe_cuda_ext", lambda _t: _FakeExt())

    # 1) Partial coverage: N_atoms=64, W=1 MUST bypass native and run deterministic fallback.
    bias_w1 = (torch.randn(1, h_heads, 32, 128, generator=g) * 0.1).to(torch.bfloat16)
    got_a, _, got_lse = torch.ops.ariax_formers.atom_window_attn_fwd(
        a_in, w_qkvg, o_w, empty_f, empty_f, empty_f, empty_bf, bias_w1,
        empty_f, empty_f, empty_bf, empty_f, empty_i, empty_i, empty_u8, ws,
        h_heads, d_head, 1, 0, True, False, False, True, 0,
        1e-5, 0.0, -1e9, 0, False, True,
    )
    assert native_calls == []
    ref_a, _, ref_lse = _independent_atom_window_ref(
        a_in.float(), w_qkvg.float(), o_w.float(), h_heads=h_heads, d_head=d_head, bias=bias_w1.float(),
    )
    assert torch.allclose(got_a.float(), ref_a, atol=2e-2, rtol=2e-2)
    assert torch.allclose(got_lse, ref_lse, atol=2e-2, rtol=2e-2)
    # Uncovered rows 32..63 must be exact zero output and -FLT_MAX LSE (never uninitialized).
    assert torch.equal(got_a[:, 32:], torch.zeros_like(got_a[:, 32:]))
    assert torch.all(got_lse[:, :, 32:] == -torch.finfo(torch.float32).max)

    # 2) Custom overlapping q_window_start=[0, 0] with W=2 MUST bypass native (zero CTA race).
    bias_w2 = (torch.randn(2, h_heads, 32, 128, generator=g) * 0.1).to(torch.bfloat16)
    q_ws = torch.tensor([0, 0], dtype=torch.int32)
    got_a2, _, got_lse2 = torch.ops.ariax_formers.atom_window_attn_fwd(
        a_in, w_qkvg, o_w, empty_f, empty_f, empty_f, empty_bf, bias_w2,
        empty_f, empty_f, empty_bf, empty_f, q_ws, empty_i, empty_u8, ws,
        h_heads, d_head, 2, 0, True, False, False, True, 0,
        1e-5, 0.0, -1e9, 0, False, True,
    )
    assert native_calls == []
    ref_a2, _, ref_lse2 = _independent_atom_window_ref(
        a_in.float(), w_qkvg.float(), o_w.float(), h_heads=h_heads, d_head=d_head,
        bias=bias_w2.float(), q_window_start=q_ws,
    )
    assert torch.allclose(got_a2.float(), ref_a2, atol=2e-2, rtol=2e-2)
    assert torch.allclose(got_lse2, ref_lse2, atol=2e-2, rtol=2e-2)

    # 3) Standard complete disjoint windows (q_window_start empty, w_windows in {0, 2}) DO hit native.
    for w_arg in (0, 2):
        with pytest.raises(AssertionError, match="native_should_not_run"):
            torch.ops.ariax_formers.atom_window_attn_fwd(
                a_in, w_qkvg, o_w, empty_f, empty_f, empty_f, empty_bf, bias_w2,
                empty_f, empty_f, empty_bf, empty_f, empty_i, empty_i, empty_u8, ws,
                h_heads, d_head, w_arg, 0, True, False, False, True, 0,
                1e-5, 0.0, -1e9, 0, False, False,
            )
    assert native_calls == [0, 2]


def test_atom_window_attn_ref_nan_masked_v_and_k_rows():
    g = torch.Generator().manual_seed(77)
    bsz, n_atoms, c_atom, h_heads, d_head = 2, 48, 16, 2, 8
    hd = h_heads * d_head
    eff_w = (n_atoms + 31) // 32
    a_clean = torch.randn(bsz, n_atoms, c_atom, generator=g) * 0.2
    w_qkvg = torch.randn(4 * hd, c_atom, generator=g) * 0.2
    o_w = torch.randn(c_atom, hd, generator=g) * 0.2
    bias_clean = torch.randn(eff_w, h_heads, 32, 128, generator=g) * 0.2
    mask = torch.ones(n_atoms, dtype=torch.uint8)
    masked_idx = [1, 5, 19, 33, 47]
    mask[masked_idx] = 0

    a_nan = a_clean.clone()
    a_nan[:, masked_idx, :] = float("nan")
    bias_nan = bias_clean.clone()
    # Poison masked K positions inside window 0 (ks=-48 -> ki = kc - 48).
    for kc in range(128):
        ki = kc - 48
        if not (0 <= ki < n_atoms and int(mask[ki]) != 0):
            bias_nan[0, :, :, kc] = float("nan")

    empty_f = torch.empty((0,), dtype=torch.float32)
    empty_t = torch.empty((0,), dtype=torch.float32)
    empty_i = torch.empty((0,), dtype=torch.int32)
    empty_u8 = torch.empty((0,), dtype=torch.uint8)

    got_a, _, got_lse = torch.ops.ariax_formers.atom_window_attn_fwd(
        a_nan, w_qkvg, o_w, empty_f, empty_f, empty_f, empty_t, bias_nan,
        empty_f, empty_f, empty_t, empty_f, empty_i, empty_i, mask, empty_u8,
        h_heads, d_head, 0, 0, True, False, False, True, 0,
        1e-5, 0.0, -1e9, 0, False, True,
    )
    ref_a, _, ref_lse = _independent_atom_window_ref(
        a_clean, w_qkvg, o_w, h_heads=h_heads, d_head=d_head,
        bias=bias_clean, atom_mask_u8=mask,
    )
    valid_pos = mask != 0
    assert torch.isfinite(got_a[:, valid_pos]).all()
    assert torch.isfinite(got_lse[:, :, valid_pos]).all()
    assert torch.allclose(got_a[:, valid_pos], ref_a[:, valid_pos], atol=1e-5, rtol=1e-5)
    assert torch.allclose(got_lse[:, :, valid_pos], ref_lse[:, :, valid_pos], atol=1e-5, rtol=1e-5)


def test_afm_torch_bridge_atom_window_host_bounds_exec(tmp_path: Path):
    bridge_src = (TORCH_EXT_DIR / "afm_torch_bridge.cpp").read_text(encoding="utf-8")
    assert "args.q_window_start = nullptr;" in bridge_src
    assert "validate_atom_window_bounds(" in bridge_src

    # Extract the exact pure C++ helper block from afm_torch_bridge.cpp and execute boundary cases.
    start = bridge_src.index("inline bool checked_align256_u64(")
    end = bridge_src.index("inline uint32_t resolve_arch_id(")
    helpers_cpp = bridge_src[start:end]

    driver_cpp = tmp_path / "atom_bounds_test.cpp"
    driver_cpp.write_text(
        "#include <algorithm>\n"
        "#include <cassert>\n"
        "#include <cstdint>\n"
        "#include <iostream>\n"
        "#include <limits>\n"
        "constexpr uint64_t AFM_PF_MAX_BATCH = 64;\n"
        "constexpr uint64_t kSlabAlignmentBytes = 256;\n"
        + helpers_cpp
        + """
int main() {
  uint64_t out = 0;
  assert(checked_align256_u64(1ULL, &out) && out == 256ULL);
  assert(!checked_align256_u64(std::numeric_limits<uint64_t>::max() - 10ULL, &out));

  int64_t eff_w = 0, hd = 0;
  uint64_t scratch = 0;
  auto chk = [&](int64_t b, int64_t n, int64_t c, int64_t h, int64_t d, int64_t w,
                 bool has_q, bool has_bias, int64_t cap, bool e4m3) -> const char* {
    return validate_atom_window_bounds(
        b, n, c, h, d, w, has_q, has_bias, cap, e4m3, &eff_w, &hd, &scratch);
  };

  // Valid complete disjoint windows.
  assert(chk(2, 64, 64, 4, 32, 0, false, true, 0, false) == nullptr && eff_w == 2 && hd == 128);
  assert(chk(2, 64, 64, 4, 32, 2, false, false, 16, true) == nullptr && eff_w == 2 && hd == 128);
  // Partial / excess window coverage rejected.
  assert(chk(2, 64, 64, 4, 32, 1, false, true, 0, false) != nullptr);
  assert(chk(2, 64, 64, 4, 32, 3, false, true, 0, false) != nullptr);
  assert(chk(2, 64, 64, 4, 32, -1, false, true, 0, false) != nullptr);
  // Custom q_window_start rejected (overlapping CTA race guard).
  assert(chk(2, 64, 64, 4, 32, 2, true, true, 0, false) != nullptr);
  // Overflow & narrowing guards.
  constexpr int64_t kI32Max = std::numeric_limits<int32_t>::max();
  assert(chk(1, std::numeric_limits<int64_t>::max(), 16, 4, 8, 0, false, true, 0, false) != nullptr);
  assert(chk(1, kI32Max + 1, 16, 4, 8, 0, false, true, 0, false) != nullptr);
  assert(chk(2, 1100000000LL, 16, 4, 8, 0, false, true, 0, false) != nullptr);
  assert(chk(1, 32, kI32Max + 1, 4, 8, 0, false, true, 0, false) != nullptr);
  assert(chk(1, 32, 16, 65536, 8, 0, false, true, 0, false) != nullptr);
  assert(chk(1, 32, 16, 4, 65, 0, false, true, 0, false) != nullptr);
  assert(chk(1, 32, 16, 4, 8, 0, false, false, 0, false) != nullptr);
  assert(chk(1, 32, 16, 4, 8, 0, false, false, kI32Max + 1, false) != nullptr);
  assert(chk(65, 32, 16, 4, 8, 0, false, true, 0, false) != nullptr);
  assert(chk(1, 32, 16, 65535, 64, 0, false, true, 0, false) == nullptr);
  std::cout << "OK\\n";
  return 0;
}
""",
        encoding="utf-8",
    )
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None
    exe = tmp_path / "atom_bounds_test"
    comp = subprocess.run(
        [cxx, "-std=c++20", "-O0", "-Wall", "-Wextra", "-Werror", str(driver_cpp), "-o", str(exe)],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0 and "OK" in run.stdout, run.stderr


def test_convert_diffusion_verify_extras_keys_and_tuple_rejection():
    import importlib
    conv_mod = importlib.import_module("ariax_formers.torch.convert")

    # 1) Unconsumed non-None kwargs (e.g. pair_bias_cache, custom_flag) and extra positional args
    # MUST fail open BEFORE verification-cache lookup. (use_kernels is explicitly an allowed noop in diffusion.)
    class _CacheAwareDiff(_DiffTransformerBase):
        def forward(
            self,
            a: torch.Tensor,
            s: torch.Tensor,
            bias: torch.Tensor,
            mask: torch.Tensor | None = None,
            pair_bias_cache: dict | None = None,
            custom_flag: bool | None = None,
            use_kernels: bool = False,
        ) -> torch.Tensor:
            _ = use_kernels
            if pair_bias_cache is not None:
                return a + 7.0
            if custom_flag is not None:
                return a - 3.0
            for i, blk in enumerate(self.layers):
                blk_b = bias[i] if (bias.ndim == 4 and bias.shape[0] == len(self.layers)) else bias
                a = blk(a, s, blk_b, mask=mask)
            return a

    _CacheAwareDiff.__module__ = "transformers.models.esmfold2.diff"
    _CacheAwareDiff.__name__ = "DiffusionTransformer"
    mod = _CacheAwareDiff(n_blocks=2, c_s=128, h_s=4, precomputed_bias=True).eval()
    _init_frozen(mod, seed=101)
    rep = convert(mod, mode="inference", verify=True)
    assert rep.total_converted == 1
    state = conv_mod._CONVERT_STATE[mod]

    a = torch.randn(2, 8, 128) * 0.1
    s = torch.randn(2, 8, 128) * 0.1
    b_shared_3d = torch.randn(4, 8, 8) * 0.1
    b_shared_4d = b_shared_3d.unsqueeze(0)
    b_per_blk = torch.randn(2, 4, 8, 8) * 0.1

    # Baseline verified call with shared 3D bias.
    got0 = mod(a, s, b_shared_3d)
    assert len(state.verified_keys) == 1
    hits_after_0 = rep.stats()["native_hits"]

    # Passing non-None pair_bias_cache or custom_flag MUST fail open and return orig semantics.
    got_cache = mod(a, s, b_shared_3d, pair_bias_cache={"k": b_shared_3d})
    assert torch.equal(got_cache, a + 7.0)
    got_cf = mod(a, s, b_shared_3d, custom_flag=True)
    assert torch.equal(got_cf, a - 3.0)
    assert rep.stats()["native_hits"] == hits_after_0
    assert rep.stats()["fallback_hits"] == 2

    # Passing explicit None for pair_bias_cache still succeeds natively.
    got_none = mod(a, s, b_shared_3d, pair_bias_cache=None)
    assert torch.allclose(got_none, got0, atol=1e-5)
    assert rep.stats()["native_hits"] > hits_after_0
    # Allowed noop use_kernels=True also succeeds natively.
    hits_before_uk = rep.stats()["native_hits"]
    got_uk = mod(a, s, b_shared_3d, use_kernels=True)
    assert torch.allclose(got_uk, got0, atol=1e-5)
    assert rep.stats()["native_hits"] > hits_before_uk

    # Verify cache key separation across bias layouts & s_cond broadcast modes.
    # (explicit pair_bias_cache=None has its own verified key under strict contract keying.)
    base_keys = len(state.verified_keys)
    mod(a, s, b_shared_4d)
    assert len(state.verified_keys) == base_keys + 1
    mod(a, s, b_per_blk)
    assert len(state.verified_keys) == base_keys + 2
    mod(a, s[:1], b_shared_3d)
    assert len(state.verified_keys) == base_keys + 3
    mod(a, s[0], b_shared_3d)
    assert len(state.verified_keys) == base_keys + 4
    unconvert(mod)

    # 2) Unannotated extra positional args (> 4) fail open cleanly.
    class _VarArgDiff(_DiffTransformerBase):
        def forward(self, *args, **kwargs):
            if len(args) > 4:
                return args[0] + 5.0
            a, s, bias = args[0], args[1], args[2]
            for blk in self.layers:
                a = blk(a, s, bias)
            return a

    _VarArgDiff.__module__ = "transformers.models.esmfold2.diff"
    _VarArgDiff.__name__ = "DiffusionTransformer"
    mv = _VarArgDiff(n_blocks=1, c_s=128, h_s=4, precomputed_bias=True).eval()
    _init_frozen(mv, seed=102)
    rv = convert(mv, mode="inference", verify=True)
    assert rv.total_converted == 1
    out_extra = mv(a, s, b_shared_3d, None, "extra_pos")
    assert torch.equal(out_extra, a + 5.0)
    assert rv.stats()["fallback_hits"] == 1
    unconvert(mv)

    # 3) Tuple-returning diffusion module reverts cleanly on verify=True (never strips element 0).
    class _TupleDiff(_DiffTransformerBase):
        def forward(self, a: torch.Tensor, s: torch.Tensor, bias: torch.Tensor):
            for blk in self.layers:
                a = blk(a, s, bias)
            return a, {"aux": 1}

    _TupleDiff.__module__ = "transformers.models.esmfold2.diff"
    _TupleDiff.__name__ = "DiffusionTransformer"
    mt = _TupleDiff(n_blocks=1, c_s=128, h_s=4, precomputed_bias=True).eval()
    _init_frozen(mt, seed=103)
    rt = convert(mt, mode="inference", verify=True)
    assert rt.total_converted == 1
    out_t = mt(a, s, b_shared_3d)
    assert isinstance(out_t, tuple) and len(out_t) == 2 and out_t[1] == {"aux": 1}
    assert len(rt.reverted) == 1
    assert rt.reverted[0].reason.startswith("output_structure_mismatch:")
    assert "tuple vs Tensor" in rt.reverted[0].reason

    # 4) Tuple return annotation rejected at Stage 2 even with verify=False.
    class _TupleAnnotDiff(_DiffTransformerBase):
        def forward(self, a: torch.Tensor, s: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            for blk in self.layers:
                a = blk(a, s, bias)
            return a, a

    _TupleAnnotDiff.__module__ = "transformers.models.esmfold2.diff"
    _TupleAnnotDiff.__name__ = "DiffusionTransformer"
    mta = _TupleAnnotDiff(n_blocks=1, c_s=128, h_s=4, precomputed_bias=True).eval()
    _init_frozen(mta, seed=104)
    rta = convert(mta, mode="inference", verify=False)
    assert rta.total_converted == 0
    assert rta.rejected[0].reason == "diffusion_tuple_return_unsupported"


def test_convert_diffusion_live_3d_z_batched_a_scond_bcast_and_slice():
    import importlib
    conv_mod = importlib.import_module("ariax_formers.torch.convert")

    cls = _make_diff_cls("boltz.model.modules.transformersv2", "DiffusionTransformer", "z_kw")
    mod = cls(n_blocks=2, c_s=128, h_s=4, c_z=64, trans_factor=2, attn_mask_bias=-1e6).eval()
    _init_frozen(mod, seed=111)

    g = torch.Generator().manual_seed(112)
    a = torch.randn(3, 10, 128, generator=g) * 0.15
    s_b1 = torch.randn(1, 10, 128, generator=g) * 0.15
    s_2d = s_b1[0]
    z_3d = torch.randn(10, 10, 64, generator=g) * 0.15
    mask = torch.ones(10)
    mask[-1] = 0.0

    ref_b1 = mod(a, s_b1, z_3d, mask=mask)
    ref_2d = mod(a, s_2d, z_3d, mask=mask)
    rep = convert(mod, mode="inference", verify=True)
    assert rep.total_converted == 1
    got_b1 = mod(a, s_b1, z_3d, mask=mask)
    got_2d = mod(a, s_2d, z_3d, mask=mask)
    assert torch.allclose(got_b1, ref_b1, atol=1e-4, rtol=1e-4)
    assert torch.allclose(got_2d, ref_2d, atol=1e-4, rtol=1e-4)
    assert len(rep.reverted) == 0
    unconvert(mod)

    # _slice_verify_inputs with L=128, C_z=128, precomp_bias=False must slice spatial axes.
    sliced, was_sliced = conv_mod._slice_verify_inputs(
        "diffusion",
        {
            "a": torch.zeros(2, 128, 128),
            "s_cond": torch.zeros(1, 128, 128),
            "z_bias": torch.zeros(128, 128, 128),
            "seq_mask": torch.ones(128),
        },
        max_seq_len=64,
        slice_seq_len=64,
        precomp_bias=False,
    )
    assert was_sliced is True
    assert tuple(sliced["z_bias"].shape) == (64, 64, 128)

    # DIFF_SCOND_BROADCAST_B eligibility mirrors pairformer_engine.cpp:2907-2917.
    arch_ok = rep.converted[0].arch
    base_live = int(OpFlag.SINGLE_ADALN | OpFlag.TRANS_SWIGLU)
    assert not conv_mod._diff_scond_bcast_eligible(arch_ok, base_live)
    assert conv_mod._diff_scond_bcast_eligible(arch_ok, base_live | int(OpFlag.COMP_HBM_STORAGE))
    assert not conv_mod._diff_scond_bcast_eligible(
        arch_ok, base_live | int(OpFlag.COMP_HBM_STORAGE | OpFlag.SINGLE_GO_BIAS)
    )
    assert not conv_mod._diff_scond_bcast_eligible(
        arch_ok, int(OpFlag.TRANS_SWIGLU | OpFlag.COMP_HBM_STORAGE)
    )
    assert conv_mod._diff_scond_bcast_eligible(arch_ok, base_live | int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
    assert not conv_mod._diff_scond_bcast_eligible(
        arch_ok, base_live | int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_GO_BIAS)
    )
    assert not conv_mod._diff_scond_bcast_eligible(
        arch_ok, base_live | int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_TRANS_FP32)
    )


def test_convert_diffusion_upstream_dialects():
    # 1) Boltz-2 packed depth/head bias cleanly rejected (both block-level and stack-level).
    class _PackedAPB(_DiffAPB):
        def __init__(self, c_s: int, h_s: int, c_z: int, n_blk: int) -> None:
            super().__init__(c_s, h_s, c_z, precomputed_bias=False)
            self.proj_z = nn.Linear(c_z, h_s * n_blk, bias=False)

    class _PackedBoltzBlock(nn.Module):
        def __init__(self, c_s: int, h_s: int, c_z: int, n_blk: int) -> None:
            super().__init__()
            self.attention = _PackedAPB(c_s, h_s, c_z, n_blk)
            self.transition = _DiffSwiGLU(c_s, trans_factor=2)

    class _PackedBoltzDiff(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_PackedBoltzBlock(128, 4, 64, 2) for _ in range(2)])

        def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            return a

    _PackedBoltzDiff.__module__ = "boltz.model.modules.transformersv2"
    _PackedBoltzDiff.__name__ = "DiffusionTransformer"
    m_packed = _PackedBoltzDiff().eval()
    _init_frozen(m_packed, seed=121)
    r_packed = convert(m_packed, mode="inference", verify=True)
    assert r_packed.total_converted == 0
    assert r_packed.rejected[0].reason == "diffusion_packed_depth_head_bias_unsupported"

    class _StackPackedBoltz(_DiffTransformerBase):
        def __init__(self) -> None:
            super().__init__(n_blocks=2, c_s=128, h_s=4, precomputed_bias=True)
            self.pair_bias_proj = nn.Linear(64, 8, bias=False)

        def forward(self, a: torch.Tensor, s: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
            return a

    _StackPackedBoltz.__module__ = "boltz.model.modules.transformersv2"
    _StackPackedBoltz.__name__ = "DiffusionTransformer"
    m_sp = _StackPackedBoltz().eval()
    _init_frozen(m_sp, seed=122)
    r_sp = convert(m_sp, mode="inference", verify=True)
    assert r_sp.total_converted == 0
    assert r_sp.rejected[0].reason == "diffusion_packed_depth_head_bias_unsupported"

    # 2) Protenix nested attention_pair_bias.attention + a_ada_ln / c_ada_ln (c_s == c_a accepted, != rejected).
    class _PtxAdaLN(nn.Module):
        def __init__(self, c_a: int, c_s: int, eps: float = 1e-5) -> None:
            super().__init__()
            self.layernorm_a = nn.LayerNorm(c_a, eps=eps, elementwise_affine=False)
            self.layernorm_s = nn.LayerNorm(c_s, eps=eps, bias=False)
            self.linear_s = nn.Linear(c_s, c_a, bias=True)
            self.linear_nobias_s = nn.Linear(c_s, c_a, bias=False)

        def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            sn = self.layernorm_s(s)
            return torch.sigmoid(self.linear_s(sn)) * self.layernorm_a(a) + self.linear_nobias_s(sn)

    class _PtxInnerAttn(nn.Module):
        def __init__(self, c_a: int, h_s: int, c_z: int) -> None:
            super().__init__()
            self.num_heads = h_s
            self.d_s = c_a // h_s
            self.linear_q = nn.Linear(c_a, c_a, bias=True)
            self.linear_k = nn.Linear(c_a, c_a, bias=False)
            self.linear_v = nn.Linear(c_a, c_a, bias=False)
            self.linear_g = nn.Linear(c_a, c_a, bias=False)
            self.linear_o = nn.Linear(c_a, c_a, bias=False)
            self.layernorm_z = nn.LayerNorm(c_z, eps=1e-5, bias=False)
            self.linear_nobias_z = nn.Linear(c_z, h_s, bias=False)

    class _PtxAPB(nn.Module):
        def __init__(self, c_a: int, c_s: int, h_s: int, c_z: int) -> None:
            super().__init__()
            self.a_ada_ln = _PtxAdaLN(c_a, c_s)
            self.attention = _PtxInnerAttn(c_a, h_s, c_z)
            self.output_projection_linear = nn.Linear(c_s, c_a, bias=True)

        def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            h = self.a_ada_ln(a, s)
            att = self.attention
            bsz, seq_len, _ = h.shape
            q = att.linear_q(h).reshape(bsz, seq_len, att.num_heads, att.d_s)
            k = att.linear_k(h).reshape(bsz, seq_len, att.num_heads, att.d_s)
            v = att.linear_v(h).reshape(bsz, seq_len, att.num_heads, att.d_s)
            g = torch.sigmoid(att.linear_g(h)).reshape(bsz, seq_len, att.num_heads, att.d_s)
            bias = att.linear_nobias_z(att.layernorm_z(z)).movedim(-1, -3)
            logits = torch.einsum("bihd,bjhd->bhij", q.float(), k.float()) * (1.0 / math.sqrt(float(att.d_s))) + bias.float()
            out = torch.einsum("bhij,bjhd->bihd", torch.softmax(logits, dim=-1), v.float()).to(a.dtype) * g
            return att.linear_o(out.reshape(bsz, seq_len, -1)) * torch.sigmoid(self.output_projection_linear(s))

    class _PtxTrans(nn.Module):
        def __init__(self, c_a: int, c_s: int) -> None:
            super().__init__()
            self.c_ada_ln = _PtxAdaLN(c_a, c_s)
            self.linear_nobias_a1 = nn.Linear(c_a, c_a * 2, bias=False)
            self.linear_nobias_a2 = nn.Linear(c_a, c_a * 2, bias=False)
            self.linear_nobias_b = nn.Linear(c_a * 2, c_a, bias=False)
            self.output_projection_linear = nn.Linear(c_s, c_a, bias=True)

        def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            h = self.c_ada_ln(a, s)
            out = self.linear_nobias_b(F.silu(self.linear_nobias_a1(h)) * self.linear_nobias_a2(h))
            return out * torch.sigmoid(self.output_projection_linear(s))

    class _PtxBlock(nn.Module):
        def __init__(self, c_a: int, c_s: int) -> None:
            super().__init__()
            self.attention_pair_bias = _PtxAPB(c_a, c_s, 4, 64)
            self.conditioned_transition_block = _PtxTrans(c_a, c_s)

        def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            a = a + self.attention_pair_bias(a, s, z)
            a = a + self.conditioned_transition_block(a, s)
            return a

    class _PtxDiff(nn.Module):
        def __init__(self, c_a: int = 128, c_s: int = 128) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_PtxBlock(c_a, c_s) for _ in range(2)])

        def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            for blk in self.layers:
                a = blk(a, s, z)
            return a

    _PtxDiff.__module__ = "protenix.model.modules.transformer"
    _PtxDiff.__name__ = "DiffusionTransformer"

    ptx_ok = _PtxDiff(128, 128).eval()
    _init_frozen(ptx_ok, seed=131)
    a_ptx = torch.randn(2, 8, 128) * 0.1
    s_ptx = torch.randn(2, 8, 128) * 0.1
    z_ptx = torch.randn(8, 8, 64) * 0.1
    ref_ptx = ptx_ok(a_ptx, s_ptx, z_ptx)
    rep_ptx = convert(ptx_ok, mode="inference", verify=True)
    assert rep_ptx.total_converted == 1
    assert torch.allclose(ptx_ok(a_ptx, s_ptx, z_ptx), ref_ptx, atol=1e-4, rtol=1e-4)
    unconvert(ptx_ok)

    # Asymmetric AdaLN (c_a=128, c_s_cond=256) is now accepted natively in Wave 11.
    ptx_asym = _PtxDiff(128, 256).eval()
    _init_frozen(ptx_asym, seed=132)
    s_asym = torch.randn(2, 8, 256) * 0.1
    ref_pa = ptx_asym(a_ptx, s_asym, z_ptx)
    from ariax_formers.plugins import boltz2 as _b2_plugin

    spec_pa = _b2_plugin.detect_diffusion_transformer_module(ptx_asym)
    assert spec_pa is not None
    assert spec_pa.c_s == 128 and spec_pa.c_s_cond == 256
    res_pa = _b2_plugin.patch_diffusion_transformer_module(
        ptx_asym,
        plugin_name="protenix",
        orig_registry={},
        cache=TorchWeightSlabCache(),
    )
    assert res_pa.active
    assert torch.allclose(ptx_asym(a_ptx, s_asym, z_ptx), ref_pa, atol=1e-4, rtol=1e-4)
    _b2_plugin.unpatch_module(ptx_asym)

    # Genuinely malformed projection (linear_s.in_features != layernorm_s dim) must still reject cleanly.
    ptx_bad = _PtxDiff(128, 256).eval()
    ptx_bad.layers[0].attention_pair_bias.a_ada_ln.linear_s = nn.Linear(192, 128, bias=True)
    _init_frozen(ptx_bad, seed=133)
    assert _b2_plugin.detect_diffusion_transformer_module(ptx_bad) is None
    rep_bad = convert(ptx_bad, mode="inference", verify=True)
    assert rep_bad.total_converted == 0
    assert rep_bad.rejected[0].reason == "diffusion_adaln_dim_mismatch"

    # 3) OpenFold3 stack-level pair norm: matching eps + bias=False accepted, bad cases rejected.
    class _OF3StackNormDiff(nn.Module):
        def __init__(self, *, bias: bool = False, z_eps: float = 1e-5, blk_norm: bool = False) -> None:
            super().__init__()
            self.layer_norm_z = nn.LayerNorm(64, eps=z_eps, bias=bias)
            self.layers = nn.ModuleList([])
            for _ in range(2):
                blk = _DiffBlock(128, 4, 64, precomputed_bias=False)
                if not blk_norm:
                    del blk.attention.norm_z
                self.layers.append(blk)

        def forward(self, a: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            zn = self.layer_norm_z(z)
            for blk in self.layers:
                apb = blk.attention
                h = apb.adaln(a, s)
                bsz, seq_len, _ = h.shape
                q = apb.proj_q(h).reshape(bsz, seq_len, apb.num_heads, apb.d_s)
                k = apb.proj_k(h).reshape(bsz, seq_len, apb.num_heads, apb.d_s)
                v = apb.proj_v(h).reshape(bsz, seq_len, apb.num_heads, apb.d_s)
                g = torch.sigmoid(apb.proj_g(h)).reshape(bsz, seq_len, apb.num_heads, apb.d_s)
                b_ij = apb.proj_z(zn).movedim(-1, -3)
                logits = torch.einsum("bihd,bjhd->bhij", q.float(), k.float()) * (1.0 / math.sqrt(float(apb.d_s))) + b_ij.float()
                out = torch.einsum("bhij,bjhd->bihd", torch.softmax(logits, dim=-1), v.float()).to(a.dtype) * g
                a = a + apb.proj_o(out.reshape(bsz, seq_len, -1)) * torch.sigmoid(apb.og(s))
                a = a + blk.transition(a, s)
            return a

    _OF3StackNormDiff.__module__ = "openfold3.core.model.layers.diffusion_transformer"
    _OF3StackNormDiff.__name__ = "DiffusionTransformer"

    of3_ok = _OF3StackNormDiff(bias=False, z_eps=1e-5, blk_norm=False).eval()
    _init_frozen(of3_ok, seed=141)
    ref_of3 = of3_ok(a_ptx, s_ptx, z_ptx)
    rep_of3 = convert(of3_ok, mode="inference", verify=True)
    assert rep_of3.total_converted == 1
    assert torch.allclose(of3_ok(a_ptx, s_ptx, z_ptx), ref_of3, atol=1e-4, rtol=1e-4)
    unconvert(of3_ok)

    of3_bias = _OF3StackNormDiff(bias=True, z_eps=1e-5, blk_norm=False).eval()
    _init_frozen(of3_bias, seed=142)
    assert convert(of3_bias).rejected[0].reason == "diffusion_stack_ln_z_bias_unsupported"

    of3_eps = _OF3StackNormDiff(bias=False, z_eps=1e-6, blk_norm=False).eval()
    _init_frozen(of3_eps, seed=143)
    assert convert(of3_eps).rejected[0].reason == "diffusion_stack_ln_z_eps_mismatch"

    of3_dbl = _OF3StackNormDiff(bias=False, z_eps=1e-5, blk_norm=True).eval()
    _init_frozen(of3_dbl, seed=144)
    assert convert(of3_dbl).rejected[0].reason == "diffusion_double_pair_norm_unsupported"
