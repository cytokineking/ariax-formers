# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 2 Track w2-esmc-mps (Gap 1B.1): offline CPU tests for ESMC post-LN +
post-final-LN ``LanguageModelShim`` streaming combine & ``TransformerStack`` wiring.

Performs ZERO Metal/MPS/GPU initialization and zero live dylib builds.
"""
from __future__ import annotations

import math
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ariax_formers.core import backends as afm_backends
from ariax_formers.core import contract as afm_contract
from ariax_formers.metal import _mps_dispatch as mps_dispatch
from ariax_formers.plugins import esmc as esmc_plugin
from ariax_formers.plugins import esmfold2 as ef2_plugin


_FAKE_MPS_DEV = types.SimpleNamespace(type="mps", index=0)


class _FakeMpsTensor(torch.Tensor):
    """CPU-backed Tensor subclass reporting ``device.type == 'mps'``."""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _FakeMpsTensor:
        return data.as_subclass(cls)

    @property
    def device(self) -> Any:  # type: ignore[override]
        return _FAKE_MPS_DEV

    def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        dev = kwargs.get("device")
        if dev is _FAKE_MPS_DEV or getattr(dev, "type", None) == "mps":
            kw = dict(kwargs)
            kw.pop("device", None)
            dt = kw.pop("dtype", None)
            base = self.as_subclass(torch.Tensor)
            out = base.to(dtype=dt) if dt is not None else base
            return _FakeMpsTensor(out)
        if args and (args[0] is _FAKE_MPS_DEV or getattr(args[0], "type", None) == "mps"):
            dt = args[1] if len(args) > 1 else kwargs.get("dtype")
            base = self.as_subclass(torch.Tensor)
            out = base.to(dtype=dt) if dt is not None else base
            return _FakeMpsTensor(out)
        return super().to(*args, **kwargs)


def _fake_mps(t: torch.Tensor) -> _FakeMpsTensor:
    return _FakeMpsTensor(t)


def _make_esmc_layers(n_layers: int, c_dim: int, n_heads: int, head_dim: int, h_ff: int) -> list[dict[str, torch.Tensor]]:
    hd = n_heads * head_dim
    layers: list[dict[str, torch.Tensor]] = []
    for _ in range(n_layers):
        layers.append({
            "attn_ln_g": 1.0 + 0.1 * torch.randn(c_dim),
            "attn_ln_b": 0.1 * torch.randn(c_dim),
            "w_qkv": 0.1 * torch.randn(3 * hd, c_dim),
            "b_qkv": 0.05 * torch.randn(3 * hd),
            "q_norm_g": 1.0 + 0.1 * torch.randn(hd),
            "k_norm_g": 1.0 + 0.1 * torch.randn(hd),
            "w_o": 0.1 * torch.randn(c_dim, hd),
            "b_o": 0.05 * torch.randn(c_dim),
            "ffn_ln_g": 1.0 + 0.1 * torch.randn(c_dim),
            "ffn_ln_b": 0.1 * torch.randn(c_dim),
            "w_gate": 0.1 * torch.randn(h_ff, c_dim),
            "w_val": 0.1 * torch.randn(h_ff, c_dim),
            "w_down": 0.1 * torch.randn(c_dim, h_ff),
            "b_down_or_2": 0.05 * torch.randn(c_dim),
        })
    return layers


def _stock_esmc_all_hiddens(
    x: torch.Tensor,
    layers: list[dict[str, torch.Tensor]],
    *,
    n_heads: int,
    head_dim: int,
    final_ln_g: torch.Tensor | None,
    final_ln_b: torch.Tensor | None,
    seq_id_i32: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Independent stock PyTorch ESM-C stack returning ``(x_final, [h_0..h_L])`` where ``h_L`` is post-final-LN."""
    bsz, seq_len, c_dim = x.shape
    hd = n_heads * head_dim
    cos_b, sin_b = mps_dispatch._build_rope_cos_sin(seq_len, head_dim, 10000.0, x.device)
    inv_s = 1.0 / math.sqrt(float(head_dim))

    def _rope(t: torch.Tensor) -> torch.Tensor:
        cs = cos_b.unsqueeze(0).unsqueeze(2)
        sn = sin_b.unsqueeze(0).unsqueeze(2)
        t0, t1 = t[..., : head_dim // 2], t[..., head_dim // 2 :]
        return torch.cat((t0 * cs - t1 * sn, t0 * sn + t1 * cs), dim=-1)

    h_cur = x.float()
    hiddens = [h_cur]
    for lw in layers:
        xn = F.layer_norm(h_cur, (c_dim,), lw["attn_ln_g"].float(), lw["attn_ln_b"].float(), eps)
        qkv = F.linear(xn, lw["w_qkv"].float(), lw["b_qkv"].float())
        q, k, v = qkv.split(hd, dim=-1)
        q = F.layer_norm(q, (hd,), lw["q_norm_g"].float(), None, eps).reshape(bsz, seq_len, n_heads, head_dim)
        k = F.layer_norm(k, (hd,), lw["k_norm_g"].float(), None, eps).reshape(bsz, seq_len, n_heads, head_dim)
        v = v.reshape(bsz, seq_len, n_heads, head_dim)
        q, k = _rope(q), _rope(k)
        sc = torch.matmul(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3).transpose(-1, -2)) * inv_s
        if seq_id_i32 is not None:
            qi = seq_id_i32.unsqueeze(2)
            ki = seq_id_i32.unsqueeze(1)
            valid = (qi >= 0) & (ki >= 0) & (qi == ki)
            sc = sc.masked_fill((~valid).unsqueeze(1), float("-inf"))
        all_bad = (torch.isinf(sc) & (sc < 0)).all(dim=-1, keepdim=True)
        sc_safe = torch.where(all_bad, torch.zeros_like(sc), sc)
        p = torch.softmax(sc_safe, dim=-1)
        p = torch.where(all_bad, torch.zeros_like(p), p)
        ao = torch.matmul(p, v.permute(0, 2, 1, 3)).permute(0, 2, 1, 3).reshape(bsz, seq_len, hd)
        h_cur = h_cur + F.linear(ao, lw["w_o"].float(), lw["b_o"].float())
        fn = F.layer_norm(h_cur, (c_dim,), lw["ffn_ln_g"].float(), lw["ffn_ln_b"].float(), eps)
        act = F.silu(F.linear(fn, lw["w_gate"].float())) * F.linear(fn, lw["w_val"].float())
        h_cur = h_cur + F.linear(act, lw["w_down"].float(), lw["b_down_or_2"].float())
        hiddens.append(h_cur)

    if final_ln_g is not None:
        h_final = F.layer_norm(
            h_cur,
            (c_dim,),
            final_ln_g.float(),
            final_ln_b.float() if final_ln_b is not None else None,
            eps,
        )
        hiddens[-1] = h_final
        return h_final, hiddens
    return h_cur, hiddens


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.reshape(-1).double(), b.reshape(-1).double(), dim=0).item())


@pytest.mark.parametrize("with_comb_bias", [True, False])
@pytest.mark.parametrize("with_final_bias", [True, False])
def test_esmc_stack_ref_post_ln_post_final_ln_matches_shim_linear(
    with_comb_bias: bool,
    with_final_bias: bool,
) -> None:
    """Streaming post-LN + post-final-LN combine commutes exactly with LanguageModelShim linear projection."""
    torch.manual_seed(202701)
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 2, 7, 2, 64, 256, 3
    c_dim = n_heads * head_dim
    x = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32) * 0.7 + 0.3
    layers = _make_esmc_layers(n_layers, c_dim, n_heads, head_dim, h_ff)
    fln_g = 1.0 + 0.25 * torch.randn(c_dim)
    fln_b = (0.3 * torch.randn(c_dim)) if with_final_bias else None
    cln_g = 1.2 + 0.4 * torch.randn(c_dim)
    cln_b = (0.5 + 0.3 * torch.randn(c_dim)) if with_comb_bias else None
    comb_eps = 1e-4

    raw_w = torch.tensor([0.7, -0.3, 0.2, 1.1], dtype=torch.float32)
    alpha = torch.softmax(raw_w, dim=0)
    w_proj = torch.randn(96, c_dim) * 0.2
    b_proj = torch.randn(96) * 0.1

    ref_final, hiddens_post_final = _stock_esmc_all_hiddens(
        x, layers, n_heads=n_heads, head_dim=head_dim, final_ln_g=fln_g, final_ln_b=fln_b
    )
    u_stock = torch.zeros(bsz, seq_len, 96, dtype=torch.float32)
    for i, hi in enumerate(hiddens_post_final):
        ln_hi = F.layer_norm(hi.float(), (c_dim,), cln_g.float(), cln_b.float() if cln_b is not None else None, comb_eps)
        u_stock = u_stock + alpha[i] * F.linear(ln_hi, w_proj, b_proj)

    out_stream, s_comb_stream = mps_dispatch._esmc_stack_ref(
        x,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        final_ln_g=fln_g,
        final_ln_b=fln_b,
        s_combine_weights=alpha,
        combine_ln_g=cln_g,
        combine_ln_b=cln_b,
        combine_ln_eps=comb_eps,
        combine_post_final_ln=True,
    )
    assert s_comb_stream is not None
    assert torch.allclose(out_stream, ref_final, atol=1e-5, rtol=1e-5)
    u_stream = F.linear(s_comb_stream, w_proj, b_proj)
    assert _cosine_sim(u_stream, u_stock) >= 0.999999
    assert float((u_stream - u_stock).abs().max().item()) < 1e-5

    # Raw pre-LN / pre-final-LN combine must NOT match the post-LN + post-final-LN shim output.
    _, s_comb_raw = mps_dispatch._esmc_stack_ref(
        x,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        final_ln_g=fln_g,
        final_ln_b=fln_b,
        s_combine_weights=alpha,
    )
    assert s_comb_raw is not None
    u_raw = F.linear(s_comb_raw, w_proj, b_proj)
    assert float((u_raw - u_stock).abs().max().item()) > 1e-2


def test_esmc_stack_ref_combine_ln_edge_cases() -> None:
    """Zero weights skip LN cleanly; combine_ln_b without combine_ln_g raises; flags toggle independently."""
    torch.manual_seed(42)
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 1, 5, 1, 64, 128, 2
    c_dim = n_heads * head_dim
    x = torch.randn(bsz, seq_len, c_dim)
    layers = _make_esmc_layers(n_layers, c_dim, n_heads, head_dim, h_ff)
    fln_g = 1.0 + 0.3 * torch.randn(c_dim)
    fln_b = 0.2 * torch.randn(c_dim)
    cln_g = 0.9 + 0.3 * torch.randn(c_dim)
    cln_b = -0.4 + 0.2 * torch.randn(c_dim)

    with pytest.raises(ValueError, match="combine_ln_b requires combine_ln_g"):
        mps_dispatch._esmc_stack_ref(
            x, layers, n_heads=n_heads, head_dim=head_dim, combine_ln_b=cln_b
        )

    # w0 = 0 and w_last = 0 -> only layer 1 (post-cln, pre-final-ln) contributes.
    cw_mid = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
    _, s_mid = mps_dispatch._esmc_stack_ref(
        x,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        final_ln_g=fln_g,
        final_ln_b=fln_b,
        s_combine_weights=cw_mid,
        combine_ln_g=cln_g,
        combine_ln_b=cln_b,
        combine_post_final_ln=True,
    )
    _, hiddens_no_fln = _stock_esmc_all_hiddens(
        x, layers, n_heads=n_heads, head_dim=head_dim, final_ln_g=None, final_ln_b=None
    )
    exp_mid = F.layer_norm(hiddens_no_fln[1].float(), (c_dim,), cln_g, cln_b, 1e-5)
    assert s_mid is not None and torch.allclose(s_mid, exp_mid, atol=1e-5, rtol=1e-5)

    # post_final_ln=True with combine_ln_g=None uses raw h_0, raw h_1, post-final-ln h_2.
    alpha = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float32)
    _, s_pfln_only = mps_dispatch._esmc_stack_ref(
        x,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        final_ln_g=fln_g,
        final_ln_b=fln_b,
        s_combine_weights=alpha,
        combine_post_final_ln=True,
    )
    _, hiddens_fln = _stock_esmc_all_hiddens(
        x, layers, n_heads=n_heads, head_dim=head_dim, final_ln_g=fln_g, final_ln_b=fln_b
    )
    exp_pfln_only = alpha[0] * hiddens_fln[0] + alpha[1] * hiddens_fln[1] + alpha[2] * hiddens_fln[2]
    assert s_pfln_only is not None and torch.allclose(s_pfln_only, exp_pfln_only, atol=1e-5, rtol=1e-5)

    # combine_ln_g with post_final_ln=False uses pre-final-ln h_2.
    _, s_cln_only = mps_dispatch._esmc_stack_ref(
        x,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        final_ln_g=fln_g,
        final_ln_b=fln_b,
        s_combine_weights=alpha,
        combine_ln_g=cln_g,
        combine_ln_b=cln_b,
        combine_post_final_ln=False,
    )
    exp_cln_only = sum(
        alpha[i] * F.layer_norm(hiddens_no_fln[i].float(), (c_dim,), cln_g, cln_b, 1e-5)
        for i in range(3)
    )
    assert s_cln_only is not None and torch.allclose(s_cln_only, exp_cln_only, atol=1e-5, rtol=1e-5)
    assert float((s_cln_only - exp_pfln_only).abs().max().item()) > 1e-2


def test_esmc_stack_ref_multichain_seqid_and_unmapped_zero_fill() -> None:
    """Multi-chain seq_id_i32 isolation + unmapped zero-fill LN(0) == ln_bias equivalence."""
    torch.manual_seed(777)
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 2, 7, 2, 64, 256, 2
    c_dim = n_heads * head_dim
    x = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)
    seq_id = torch.tensor(
        [
            [0, 0, 1, 1, 1, -1, -1],
            [0, 0, 0, -1, 1, 1, 1],
        ],
        dtype=torch.int32,
    )
    layers = _make_esmc_layers(n_layers, c_dim, n_heads, head_dim, h_ff)
    fln_g = 1.0 + 0.1 * torch.randn(c_dim)
    fln_b = 0.05 * torch.randn(c_dim)
    cln_g = 1.1 + 0.3 * torch.randn(c_dim)
    cln_b = -0.25 + 0.4 * torch.randn(c_dim)
    alpha = torch.softmax(torch.tensor([0.3, -0.2, 0.9]), dim=0)

    # Zero-fill unmapped positions as LanguageModelShim does before LN/projection.
    mapped = seq_id >= 0
    _, s_comb = mps_dispatch._esmc_stack_ref(
        x,
        layers,
        seq_id_i32=seq_id,
        n_heads=n_heads,
        head_dim=head_dim,
        final_ln_g=fln_g,
        final_ln_b=fln_b,
        s_combine_weights=alpha,
        combine_ln_g=cln_g,
        combine_ln_b=cln_b,
        combine_post_final_ln=True,
    )
    _, hiddens = _stock_esmc_all_hiddens(
        x,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        final_ln_g=fln_g,
        final_ln_b=fln_b,
        seq_id_i32=seq_id,
    )
    assert s_comb is not None
    # Mapped rows match exact post-LN + post-final-LN shim sum across multi-chain attention.
    ref_comb_mapped = torch.zeros_like(x)
    for i, hi in enumerate(hiddens):
        hi_z = torch.where(mapped.unsqueeze(-1), hi, torch.zeros_like(hi))
        ref_comb_mapped = ref_comb_mapped + alpha[i] * F.layer_norm(hi_z.float(), (c_dim,), cln_g, cln_b, 1e-5)
    assert torch.allclose(s_comb[mapped], ref_comb_mapped[mapped], atol=1e-5, rtol=1e-5)
    # Unmapped zero-filled slots satisfy sum_i alpha_i * LN(0) == cln_b.
    ln_zero = F.layer_norm(torch.zeros(c_dim), (c_dim,), cln_g, cln_b, 1e-5)
    assert torch.allclose(ln_zero, cln_b, atol=1e-6, rtol=1e-6)
    assert torch.allclose(ref_comb_mapped[~mapped], cln_b.expand_as(ref_comb_mapped[~mapped]), atol=1e-6, rtol=1e-6)


def test_mps_dispatch_esmc_stack_fwd_arg_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    """19-arg pre-rebuild extensions stay compatible when unused; 23-arg extensions receive combine_ln args."""
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 1, 4, 2, 64, 256, 2
    c_dim = n_heads * head_dim
    x = _fake_mps(torch.randn(bsz, seq_len, c_dim))
    cos_b = _fake_mps(torch.ones(seq_len, head_dim // 2, dtype=torch.float32))
    sin_b = _fake_mps(torch.zeros(seq_len, head_dim // 2, dtype=torch.float32))
    layers = _make_esmc_layers(n_layers, c_dim, n_heads, head_dim, h_ff)
    cln_g = _fake_mps(torch.ones(c_dim, dtype=torch.float16))
    cln_b = _fake_mps(torch.zeros(c_dim, dtype=torch.float16))
    fln_g = _fake_mps(torch.ones(c_dim, dtype=torch.float32))
    alpha = _fake_mps(torch.tensor([0.2, 0.3, 0.5], dtype=torch.float32))

    cast_calls: list[tuple[str, torch.dtype]] = []

    def _fake_cast_w(t: Any, dev: Any, target_dt: Any, **_kw: Any) -> Any:
        cast_calls.append((str(_kw.get("name", "")), target_dt))
        base = t.as_subclass(torch.Tensor) if isinstance(t, _FakeMpsTensor) else t
        return _fake_mps(base.to(dtype=target_dt))

    monkeypatch.setattr(mps_dispatch, "_mps_cast_w", _fake_cast_w)

    recorded_19: list[tuple[Any, ...]] = []

    def _old_ext_fn(
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9,
        a10, a11, a12, a13, a14, a15, a16, a17, a18,
    ):
        recorded_19.append((a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18))
        return a0, torch.zeros_like(a0.as_subclass(torch.Tensor))

    monkeypatch.setattr(mps_dispatch, "_get_ext", lambda **_kw: types.SimpleNamespace(esmc_stack_fwd=_old_ext_fn))
    assert mps_dispatch.esmc_stack_supports_combine_ln() is False
    mps_dispatch.esmc_stack_fwd(
        x, layers, n_heads=n_heads, head_dim=head_dim,
        cos_buf=cos_b, sin_buf=sin_b,
        final_ln_g=fln_g, s_combine_weights=alpha,
    )
    assert len(recorded_19) == 1 and len(recorded_19[0]) == 19

    # Calling with combine_ln_g against 19-arg stub falls back cleanly to _esmc_stack_ref without TypeError.
    _, sc_fb = mps_dispatch.esmc_stack_fwd(
        x,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        cos_buf=cos_b,
        sin_buf=sin_b,
        final_ln_g=fln_g,
        s_combine_weights=alpha,
        combine_ln_g=cln_g,
        combine_ln_b=cln_b,
        combine_post_final_ln=True,
    )
    assert sc_fb is not None and len(recorded_19) == 1

    recorded_23: list[tuple[Any, ...]] = []

    def _new_ext_fn(
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9,
        a10, a11, a12, a13, a14, a15, a16, a17, a18,
        combine_ln_g=None, combine_ln_b=None, combine_ln_eps=0.0, combine_post_final_ln=False,
    ):
        recorded_23.append((
            a0, a1, a2, a3, a4, a5, a6, a7, a8, a9,
            a10, a11, a12, a13, a14, a15, a16, a17, a18,
            combine_ln_g, combine_ln_b, combine_ln_eps, combine_post_final_ln,
        ))
        return a0, torch.full_like(a0.as_subclass(torch.Tensor), 2.0)

    cast_calls.clear()
    monkeypatch.setattr(mps_dispatch, "_get_ext", lambda **_kw: types.SimpleNamespace(esmc_stack_fwd=_new_ext_fn))
    assert mps_dispatch.esmc_stack_supports_combine_ln() is True
    _out23, sc23 = mps_dispatch.esmc_stack_fwd(
        x,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        cos_buf=cos_b,
        sin_buf=sin_b,
        final_ln_g=fln_g,
        s_combine_weights=alpha,
        combine_ln_g=cln_g,
        combine_ln_b=cln_b,
        combine_ln_eps=1e-4,
        combine_post_final_ln=True,
    )
    assert sc23 is not None and len(recorded_23) == 1 and len(recorded_23[0]) == 23
    assert recorded_23[0][19].dtype == torch.float32
    assert recorded_23[0][20].dtype == torch.float32
    assert recorded_23[0][21] == pytest.approx(1e-4)
    assert recorded_23[0][22] is True
    assert ("combine_ln.w", torch.float32) in cast_calls
    assert ("combine_ln.b", torch.float32) in cast_calls


class _CountingLayerNorm(nn.LayerNorm):
    def __init__(self, dim: int, *, bias: bool = True) -> None:
        super().__init__(dim, bias=bias)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return super().forward(x)


class _SwiGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return F.silu(a) * b


class _StackAttn(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.n_heads = d_model // 64
        self.layernorm_qkv = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 3 * d_model, bias=False))
        self.q_ln = nn.LayerNorm(d_model, bias=False)
        self.k_ln = nn.LayerNorm(d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)


class _StackBlk(nn.Module):
    def __init__(self, d_model: int, ff_h: int) -> None:
        super().__init__()
        self.attn = _StackAttn(d_model)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 2 * ff_h, bias=False),
            _SwiGLU(),
            nn.Linear(ff_h, d_model, bias=False),
        )


class _FakeTransformerStack(nn.Module):
    def __init__(self, *, return_style: str = "quad", affine_norm: bool = True) -> None:
        super().__init__()
        self._afm_return_style = return_style
        self.blocks = nn.ModuleList([_StackBlk(128, 256), _StackBlk(128, 256)])
        self.norm = _CountingLayerNorm(128, bias=True) if affine_norm else nn.LayerNorm(128, elementwise_affine=False)
        self.orig_calls = 0

    def forward(
        self,
        x: Any,
        sequence_id: Any = None,
        attention_mask: Any = None,
        layers_to_collect: Any = None,
        output_hidden_states: Any = None,
    ) -> Any:
        self.orig_calls += 1
        base = x.as_subclass(torch.Tensor) if isinstance(x, _FakeMpsTensor) else x
        if self._afm_return_style == "quad":
            return base, base, ("orig",), None
        if self._afm_return_style == "triple":
            return base, base, ["orig"]
        return base, ["orig"]


class _HfAttn(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.head_dim = 64
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.LayerNorm(d_model, bias=False)
        self.k_norm = nn.LayerNorm(d_model, bias=False)


class _HfMlp(nn.Module):
    def __init__(self, d_model: int, ff_h: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, ff_h, bias=False)
        self.up_proj = nn.Linear(d_model, ff_h, bias=False)
        self.down_proj = nn.Linear(ff_h, d_model, bias=False)


class _HfBlk(nn.Module):
    def __init__(self, d_model: int, ff_h: int) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d_model)
        self.post_attention_layernorm = nn.LayerNorm(d_model)
        self.self_attn = _HfAttn(d_model)
        self.mlp = _HfMlp(d_model, ff_h)


class _FakeMpsEmb(nn.Embedding):
    def forward(self, input_ids: torch.Tensor) -> Any:
        return _fake_mps(super().forward(input_ids))


class _FakeHfEsmcModel(nn.Module):
    __module__ = "transformers.models.esmc.modeling_esmc"

    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = _FakeMpsEmb(16, 128)
        self.embed_tokens._parameters["weight"] = _fake_mps(self.embed_tokens._parameters["weight"].detach())
        self.layers = nn.ModuleList([_HfBlk(128, 256), _HfBlk(128, 256)])
        self.norm = _CountingLayerNorm(128, bias=True)
        self.config = types.SimpleNamespace(
            return_dict=True,
            output_hidden_states=False,
            output_attentions=False,
            is_decoder=False,
        )
        self.orig_calls = 0

    def forward(
        self,
        input_ids: Any = None,
        attention_mask: Any = None,
        sequence_id: Any = None,
        position_ids: Any = None,
        output_hidden_states: Any = None,
        output_attentions: Any = None,
        use_cache: Any = None,
        return_dict: Any = None,
    ) -> Any:
        self.orig_calls += 1
        x = torch.zeros((int(input_ids.shape[0]), int(input_ids.shape[1]), 128), dtype=torch.float32)
        return esmc_plugin._FallbackBaseModelOutput(last_hidden_state=x, hidden_states=("orig",) if output_hidden_states else None)


def _enable_mps_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.setenv("AFM_BACKEND", "metal")
    monkeypatch.setattr(afm_backends, "configured_backend", lambda: "metal")
    monkeypatch.setattr(afm_backends, "is_mps_torch_routing_enabled", lambda **_kw: True)
    afm_contract.reset_dispatch_stats()


@pytest.mark.parametrize("style", ["quad", "triple", "pair"])
def test_transformer_stack_shim_combine_wiring_and_no_double_ln(
    monkeypatch: pytest.MonkeyPatch,
    style: str,
) -> None:
    """TransformerStack forwards post-LN + final_ln into esmc_stack_fwd once and returns s_comb in exact slot."""
    _enable_mps_routing(monkeypatch)
    mod = _FakeTransformerStack(return_style=style).eval()
    pr = esmc_plugin.patch_module(mod)
    assert pr.active is True

    calls: list[dict[str, Any]] = []
    s_comb_sentinel = torch.full((1, 4, 128), 7.25, dtype=torch.float32)
    x_tail_sentinel = torch.full((1, 4, 128), 1.5, dtype=torch.float32)

    def _fake_fwd(x_in, layers, **kw):
        calls.append({"n_layers": len(layers), **kw})
        return x_tail_sentinel, s_comb_sentinel

    monkeypatch.setattr(mps_dispatch, "esmc_stack_supports_combine_ln", lambda: True)
    monkeypatch.setattr(mps_dispatch, "esmc_stack_fwd", _fake_fwd)

    cw = _fake_mps(torch.tensor([0.2, 0.5, 0.3], dtype=torch.float32))
    cln_w = torch.linspace(0.8, 1.2, 128)
    cln_b = torch.linspace(-0.1, 0.1, 128)
    x = _fake_mps(torch.randn(1, 4, 128))

    try:
        with torch.no_grad(), esmc_plugin.esmc_shim_combine_context(
            cw,
            apply_softmax=True,
            ln_weight=cln_w,
            ln_bias=cln_b,
            ln_eps=1e-4,
            post_final_ln=True,
        ):
            out = mod(x, layers_to_collect=[0, 1], output_hidden_states=True)
    finally:
        esmc_plugin.unpatch_module(mod)

    assert len(calls) == 1
    assert mod.orig_calls == 0
    c = calls[0]
    eff_cw = torch.softmax(cw, dim=0)
    assert c["combine_ln_g"] is cln_w
    assert c["combine_ln_b"] is cln_b
    assert c["combine_ln_eps"] == pytest.approx(1e-4)

    if style == "pair":
        assert mod.norm.calls == 0  # final_ln ran inside Metal; NOT double-applied in Python.
        assert torch.allclose(c["s_combine_weights"], eff_cw, atol=1e-6)
        assert c["combine_post_final_ln"] is True
        assert c["final_ln_g"] is mod.norm.weight
        assert c["final_ln_b"] is mod.norm.bias
        assert isinstance(out, tuple) and len(out) == 2
        assert out[0] is x_tail_sentinel and out[1] == [s_comb_sentinel]
    else:
        # quad/triple must preserve pre-final-LN x_unnormed, so final_ln is deferred once to Python.
        assert mod.norm.calls == 1
        exp_cw_metal = eff_cw.clone()
        exp_cw_metal[-1] = 0.0
        assert torch.allclose(c["s_combine_weights"], exp_cw_metal, atol=1e-6)
        assert c["combine_post_final_ln"] is False
        assert c.get("final_ln_g") is None
        assert c.get("final_ln_b") is None
        exp_normed = F.layer_norm(x_tail_sentinel.float(), (128,), mod.norm.weight, mod.norm.bias, mod.norm.eps)
        exp_comb = s_comb_sentinel.float() + eff_cw[-1].float() * F.layer_norm(
            exp_normed.float(), (128,), cln_w.float(), cln_b.float(), 1e-4
        )
        if style == "quad":
            assert isinstance(out, tuple) and len(out) == 4
            assert torch.allclose(out[0], exp_normed, atol=1e-6)
            assert out[1] is x_tail_sentinel
            assert isinstance(out[2], tuple) and len(out[2]) == 1 and out[3] is None
            assert torch.allclose(out[2][0], exp_comb, atol=1e-6)
        else:
            assert isinstance(out, tuple) and len(out) == 3
            assert torch.allclose(out[0], exp_normed, atol=1e-6)
            assert out[1] is x_tail_sentinel
            assert isinstance(out[2], list) and len(out[2]) == 1
            assert torch.allclose(out[2][0], exp_comb, atol=1e-6)

    stats = afm_contract.get_dispatch_stats()
    assert stats["dispatches"].get("esmc:esmc:mps", 0) == 1


def test_hf_esmc_model_shim_combine_wiring_and_no_double_ln(monkeypatch: pytest.MonkeyPatch) -> None:
    """hf_esmc_model wires esmc_shim_combine_context without double-applying norm and honors return_dict."""
    _enable_mps_routing(monkeypatch)
    mod = _FakeHfEsmcModel().eval()
    pr = esmc_plugin.patch_module(mod)
    assert pr.active is True

    calls: list[dict[str, Any]] = []
    s_comb_sentinel = torch.full((1, 4, 128), 5.5, dtype=torch.float32)
    x_tail_sentinel = torch.full((1, 4, 128), 0.75, dtype=torch.float32)

    def _fake_fwd(x_in, layers, **kw):
        calls.append({"n_layers": len(layers), **kw})
        return x_tail_sentinel, s_comb_sentinel

    monkeypatch.setattr(mps_dispatch, "esmc_stack_supports_combine_ln", lambda: True)
    monkeypatch.setattr(mps_dispatch, "esmc_stack_fwd", _fake_fwd)

    cw = _fake_mps(torch.tensor([0.1, 0.2, 0.7], dtype=torch.float32))
    cln_w = torch.ones(128)
    cln_b = torch.zeros(128)
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    try:
        with torch.no_grad(), esmc_plugin.esmc_shim_combine_context(
            cw,
            apply_softmax=True,
            ln_weight=cln_w,
            ln_bias=cln_b,
            ln_eps=1e-5,
            post_final_ln=True,
        ):
            out_dict = mod(input_ids=ids, output_hidden_states=True, return_dict=True)
            out_tup = mod(input_ids=ids, output_hidden_states=True, return_dict=False)
    finally:
        esmc_plugin.unpatch_module(mod)

    assert len(calls) == 2
    assert mod.orig_calls == 0
    assert mod.norm.calls == 0
    assert out_dict.last_hidden_state is x_tail_sentinel
    assert out_dict.hidden_states == (s_comb_sentinel,)
    assert out_tup == (x_tail_sentinel, (s_comb_sentinel,))
    for c in calls:
        assert c["combine_ln_g"] is cln_w
        assert c["combine_ln_b"] is cln_b
        assert c["combine_post_final_ln"] is True
        assert c["final_ln_g"] is mod.norm.weight
        assert c["final_ln_b"] is mod.norm.bias

    stats = afm_contract.get_dispatch_stats()
    assert stats["dispatches"].get("esmc:hf_esmc_model:mps", 0) == 2


def test_shim_combine_fail_open_without_ref_escape(monkeypatch: pytest.MonkeyPatch) -> None:
    """When native ext lacks combine-LN args or norm lacks affine weight, fail open to orig_forward."""
    _enable_mps_routing(monkeypatch)
    mod = _FakeTransformerStack(return_style="quad").eval()
    esmc_plugin.patch_module(mod)

    def _boom_ref(*_a, **_kw):
        raise AssertionError("_esmc_stack_ref must NEVER be called silently from plugins/esmc.py")

    monkeypatch.setattr(mps_dispatch, "esmc_stack_supports_combine_ln", lambda: False)
    monkeypatch.setattr(mps_dispatch, "_esmc_stack_ref", _boom_ref)

    cw = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float32)
    cln_w = torch.ones(128)
    x = _fake_mps(torch.randn(1, 4, 128))
    try:
        with torch.no_grad(), esmc_plugin.esmc_shim_combine_context(
            cw, ln_weight=cln_w, post_final_ln=True
        ):
            out = mod(x)
        assert out[2] == ("orig",)
        assert mod.orig_calls == 1
        assert esmc_plugin.current_esmc_shim_combine_request() is None
    finally:
        esmc_plugin.unpatch_module(mod)

    # Non-affine norm with post_final_ln=True also declines cleanly.
    mod_na = _FakeTransformerStack(return_style="quad", affine_norm=False).eval()
    esmc_plugin.patch_module(mod_na)
    monkeypatch.setattr(mps_dispatch, "esmc_stack_supports_combine_ln", lambda: True)
    try:
        with torch.no_grad(), esmc_plugin.esmc_shim_combine_context(
            cw, ln_weight=cln_w, post_final_ln=True
        ):
            out_na = mod_na(x)
        assert out_na[2] == ("orig",)
        assert mod_na.orig_calls == 1
    finally:
        esmc_plugin.unpatch_module(mod_na)

    # Exception inside context still pops TLS cleanly; esmfold2 fallback remains intact.
    with pytest.raises(RuntimeError, match="boom"):
        with esmc_plugin.esmc_shim_combine_context(cw, ln_weight=cln_w):
            assert esmc_plugin.current_esmc_shim_combine_request() is not None
            raise RuntimeError("boom")
    assert esmc_plugin.current_esmc_shim_combine_request() is None

    with ef2_plugin.esmc_combine_context(cw, apply_softmax=True):
        req = esmc_plugin._resolve_esmc_combine_request(mod)
        assert req is not None
        assert req["weights"] is cw
        assert req["apply_softmax"] is True
        assert req["ln_weight"] is None
        assert req["post_final_ln"] is False


class _SimpleRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.linspace(0.8, 1.3, dim))
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms * self.weight.float()).to(dtype=x.dtype)


def test_audit3_esmc_stack_ref_combine_weights_autograd_with_zero_slot() -> None:
    """Audit #3: _esmc_stack_ref preserves exact autograd for s_combine_weights including zero slots."""
    torch.manual_seed(202703)
    bsz, seq_len, n_heads, head_dim, h_ff, n_layers = 2, 5, 2, 64, 256, 3
    c_dim = n_heads * head_dim
    x = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)
    layers = _make_esmc_layers(n_layers, c_dim, n_heads, head_dim, h_ff)
    fln_g = 1.0 + 0.2 * torch.randn(c_dim)
    fln_b = 0.1 * torch.randn(c_dim)
    cln_g = 0.9 + 0.3 * torch.randn(c_dim)
    cln_b = -0.2 + 0.2 * torch.randn(c_dim)
    grad_probe = torch.randn(bsz, seq_len, c_dim, dtype=torch.float32)

    cw_ref = torch.tensor([0.0, 0.3, 0.0, 0.8], dtype=torch.float32, requires_grad=True)
    cw_got = cw_ref.detach().clone().requires_grad_(True)

    _, hiddens = _stock_esmc_all_hiddens(
        x, layers, n_heads=n_heads, head_dim=head_dim, final_ln_g=fln_g, final_ln_b=fln_b
    )
    sc_ref = sum(
        cw_ref[i] * F.layer_norm(hi.float(), (c_dim,), cln_g, cln_b, 1e-4)
        for i, hi in enumerate(hiddens)
    )
    (sc_ref * grad_probe).sum().backward()

    _, sc_got = mps_dispatch._esmc_stack_ref(
        x,
        layers,
        n_heads=n_heads,
        head_dim=head_dim,
        final_ln_g=fln_g,
        final_ln_b=fln_b,
        s_combine_weights=cw_got,
        combine_ln_g=cln_g,
        combine_ln_b=cln_b,
        combine_ln_eps=1e-4,
        combine_post_final_ln=True,
    )
    assert sc_got is not None
    (sc_got * grad_probe).sum().backward()

    assert cw_got.grad is not None and torch.isfinite(cw_got.grad).all()
    assert float(cw_got.grad[0].abs().item()) > 0.0
    assert float(cw_got.grad[2].abs().item()) > 0.0
    assert torch.allclose(cw_got.grad, cw_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("style", ["quad", "triple"])
def test_audit4_transformer_stack_preserves_unnormed_ones_vs_normed_zeros(
    monkeypatch: pytest.MonkeyPatch,
    style: str,
) -> None:
    """Audit #4: quad/triple keep distinct x_unnormed (ones) vs x_normed (zeros) with exact post-final-LN s_comb."""
    _enable_mps_routing(monkeypatch)
    mod = _FakeTransformerStack(return_style=style).eval()
    with torch.no_grad():
        mod.norm.weight.fill_(1.0)
        mod.norm.bias.zero_()
    esmc_plugin.patch_module(mod)

    calls: list[dict[str, Any]] = []
    h0 = torch.randn(1, 4, 128)
    h1 = torch.randn(1, 4, 128)
    h2_unnormed = torch.ones(1, 4, 128, dtype=torch.float32)
    cln_w = torch.linspace(0.7, 1.3, 128)
    cln_b = torch.linspace(-0.2, 0.3, 128)
    cw_raw = torch.tensor([0.2, -0.4, 1.1], dtype=torch.float32)
    alpha = torch.softmax(cw_raw, dim=0)

    def _fake_fwd(x_in, layers, **kw):
        calls.append(dict(kw))
        cw_m = kw["s_combine_weights"].as_subclass(torch.Tensor)
        sc_partial = (
            cw_m[0] * F.layer_norm(h0, (128,), kw["combine_ln_g"], kw["combine_ln_b"], kw["combine_ln_eps"])
            + cw_m[1] * F.layer_norm(h1, (128,), kw["combine_ln_g"], kw["combine_ln_b"], kw["combine_ln_eps"])
        )
        return _fake_mps(h2_unnormed.clone()), _fake_mps(sc_partial)

    monkeypatch.setattr(mps_dispatch, "esmc_stack_supports_combine_ln", lambda: True)
    monkeypatch.setattr(mps_dispatch, "esmc_stack_fwd", _fake_fwd)

    try:
        with torch.no_grad(), esmc_plugin.esmc_shim_combine_context(
            _fake_mps(cw_raw),
            apply_softmax=True,
            ln_weight=cln_w,
            ln_bias=cln_b,
            ln_eps=1e-4,
            post_final_ln=True,
        ):
            out = mod(_fake_mps(h0))
    finally:
        esmc_plugin.unpatch_module(mod)

    assert len(calls) == 1 and mod.orig_calls == 0 and mod.norm.calls == 1
    assert calls[0].get("final_ln_g") is None
    assert calls[0]["combine_post_final_ln"] is False
    assert float(calls[0]["s_combine_weights"][-1].item()) == 0.0

    exp_normed = torch.zeros_like(h2_unnormed)
    exp_comb = (
        alpha[0] * F.layer_norm(h0, (128,), cln_w, cln_b, 1e-4)
        + alpha[1] * F.layer_norm(h1, (128,), cln_w, cln_b, 1e-4)
        + alpha[2] * F.layer_norm(exp_normed, (128,), cln_w, cln_b, 1e-4)
    )
    assert torch.allclose(out[0], exp_normed, atol=1e-6)
    assert torch.allclose(out[1], h2_unnormed, atol=1e-6)
    assert float((out[1] - out[0]).abs().min().item()) == pytest.approx(1.0)
    got_comb = out[2][0]
    assert torch.allclose(got_comb, exp_comb, atol=1e-5)


@pytest.mark.parametrize("norm_kind", ["mismatched_eps_ln", "rmsnorm"])
def test_audit5_defers_non_matching_final_norm_in_pair_and_hf_model(
    monkeypatch: pytest.MonkeyPatch,
    norm_kind: str,
) -> None:
    """Audit #5: mismatched-eps LayerNorm and custom RMSNorm are never mis-fused with spec.ln_eps."""
    torch.manual_seed(202705)
    _enable_mps_routing(monkeypatch)
    mod_pair = _FakeTransformerStack(return_style="pair").eval()
    mod_hf = _FakeHfEsmcModel().eval()
    if norm_kind == "mismatched_eps_ln":
        norm_p: nn.Module = nn.LayerNorm(128, eps=1e-3)
        norm_h: nn.Module = nn.LayerNorm(128, eps=1e-3)
        with torch.no_grad():
            norm_p.weight.copy_(torch.linspace(0.8, 1.2, 128))
            norm_p.bias.copy_(torch.linspace(-0.1, 0.2, 128))
            norm_h.weight.copy_(norm_p.weight)
            norm_h.bias.copy_(norm_p.bias)
    else:
        norm_p = _SimpleRMSNorm(128, eps=1e-5)
        norm_h = _SimpleRMSNorm(128, eps=1e-5)
    mod_pair.norm = norm_p  # type: ignore[assignment]
    mod_hf.norm = norm_h  # type: ignore[assignment]

    esmc_plugin.patch_module(mod_pair)
    esmc_plugin.patch_module(mod_hf)

    h0 = torch.randn(1, 4, 128) * 1e-2
    h1 = torch.randn(1, 4, 128) * 1e-2
    h2_unnormed = torch.randn(1, 4, 128) * 1e-2
    cln_w = torch.linspace(0.7, 1.4, 128)
    cln_b = torch.linspace(-0.3, 0.2, 128)
    cw_raw = torch.tensor([0.2, 0.1, 1.5], dtype=torch.float32)
    alpha = torch.softmax(cw_raw, dim=0)
    calls: list[dict[str, Any]] = []

    def _fake_fwd(x_in, layers, **kw):
        calls.append(dict(kw))
        cw_m = kw["s_combine_weights"].as_subclass(torch.Tensor)
        sc_partial = (
            cw_m[0] * F.layer_norm(h0, (128,), kw["combine_ln_g"], kw["combine_ln_b"], kw["combine_ln_eps"])
            + cw_m[1] * F.layer_norm(h1, (128,), kw["combine_ln_g"], kw["combine_ln_b"], kw["combine_ln_eps"])
        )
        return _fake_mps(h2_unnormed.clone()), _fake_mps(sc_partial)

    monkeypatch.setattr(mps_dispatch, "esmc_stack_supports_combine_ln", lambda: True)
    monkeypatch.setattr(mps_dispatch, "esmc_stack_fwd", _fake_fwd)

    exp_normed = norm_p(h2_unnormed)
    if norm_kind == "rmsnorm":
        norm_p.calls = 0  # type: ignore[attr-defined]
    exp_comb = (
        alpha[0] * F.layer_norm(h0, (128,), cln_w, cln_b, 1e-5)
        + alpha[1] * F.layer_norm(h1, (128,), cln_w, cln_b, 1e-5)
        + alpha[2] * F.layer_norm(exp_normed.float(), (128,), cln_w, cln_b, 1e-5)
    )
    wrong_fused = F.layer_norm(h2_unnormed, (128,), norm_p.weight, getattr(norm_p, "bias", None), 1e-5)
    assert float((exp_normed - wrong_fused).abs().max().item()) > 1e-2

    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    try:
        with torch.no_grad(), esmc_plugin.esmc_shim_combine_context(
            _fake_mps(cw_raw),
            apply_softmax=True,
            ln_weight=cln_w,
            ln_bias=cln_b,
            ln_eps=1e-5,
            post_final_ln=True,
        ):
            out_pair = mod_pair(_fake_mps(h0))
            out_hf = mod_hf(input_ids=ids, output_hidden_states=True, return_dict=True)
    finally:
        esmc_plugin.unpatch_module(mod_pair)
        esmc_plugin.unpatch_module(mod_hf)

    assert len(calls) == 2
    for c in calls:
        assert c.get("final_ln_g") is None
        assert c["combine_post_final_ln"] is False
        assert float(c["s_combine_weights"][-1].item()) == 0.0
    assert float((out_pair[0] - exp_normed).abs().max().item()) < 1e-5
    assert float((out_pair[1][0] - exp_comb).abs().max().item()) < 1e-5
    assert float((out_hf.last_hidden_state - exp_normed).abs().max().item()) < 1e-5
    assert float((out_hf.hidden_states[0] - exp_comb).abs().max().item()) < 1e-5
    if norm_kind == "rmsnorm":
        assert norm_p.calls == 1  # type: ignore[attr-defined]
        assert norm_h.calls == 1  # type: ignore[attr-defined]


def test_audit6_afm_verify_combine_passes_and_isolates_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit #6: AFM_VERIFY=1 validates combined outputs via dedicated keys without poisoning ordinary dispatch."""
    torch.manual_seed(202706)
    _enable_mps_routing(monkeypatch)
    monkeypatch.setenv("AFM_VERIFY", "1")
    afm_contract.reset_verify_cache()

    h0 = torch.randn(1, 4, 128)
    h1 = torch.randn(1, 4, 128)
    h2 = torch.randn(1, 4, 128)
    cln_w = torch.linspace(0.8, 1.2, 128)
    cln_b = torch.linspace(-0.1, 0.1, 128)
    cw_raw = torch.tensor([0.3, 0.2, 0.5], dtype=torch.float32)
    alpha = torch.softmax(cw_raw, dim=0)

    class _VerifiableStack(_FakeTransformerStack):
        def __init__(self, *, style: str, stock_hiddens: tuple[torch.Tensor, ...]) -> None:
            super().__init__(return_style=style)
            self._stock_hiddens = stock_hiddens

        def forward(
            self,
            x: Any,
            sequence_id: Any = None,
            attention_mask: Any = None,
            layers_to_collect: Any = None,
            output_hidden_states: Any = None,
        ) -> Any:
            self.orig_calls += 1
            h_n = _fake_mps(self.norm(h2))
            hs = tuple(_fake_mps(t) for t in self._stock_hiddens)
            if self._afm_return_style == "quad":
                hs_out = () if output_hidden_states is False else hs
                return h_n, _fake_mps(h2), hs_out, None
            hs_out_l = [] if output_hidden_states is False else list(hs)
            return h_n, hs_out_l

    class _VerifiableHf(_FakeHfEsmcModel):
        def __init__(self, *, stock_hiddens: tuple[torch.Tensor, ...]) -> None:
            super().__init__()
            self._stock_hiddens = stock_hiddens

        def forward(
            self,
            input_ids: Any = None,
            attention_mask: Any = None,
            sequence_id: Any = None,
            position_ids: Any = None,
            output_hidden_states: Any = None,
            output_attentions: Any = None,
            use_cache: Any = None,
            return_dict: Any = None,
        ) -> Any:
            self.orig_calls += 1
            h_n = _fake_mps(self.norm(h2))
            hs = tuple(_fake_mps(t) for t in self._stock_hiddens) if output_hidden_states else None
            if return_dict is False:
                return (h_n, hs) if output_hidden_states else (h_n,)
            return esmc_plugin._FallbackBaseModelOutput(last_hidden_state=h_n, hidden_states=hs)

    def _fake_fwd(x_in, layers, **kw):
        h_last = F.layer_norm(h2, (128,), kw["final_ln_g"], kw["final_ln_b"], 1e-5) if kw.get("final_ln_g") is not None else h2
        cw_raw_m = kw.get("s_combine_weights")
        if cw_raw_m is None:
            return _fake_mps(h_last.clone()), None
        cw_m = cw_raw_m.as_subclass(torch.Tensor)
        sc = (
            cw_m[0] * F.layer_norm(h0, (128,), kw["combine_ln_g"], kw["combine_ln_b"], kw["combine_ln_eps"])
            + cw_m[1] * F.layer_norm(h1, (128,), kw["combine_ln_g"], kw["combine_ln_b"], kw["combine_ln_eps"])
            + cw_m[2] * F.layer_norm(h_last, (128,), kw["combine_ln_g"], kw["combine_ln_b"], kw["combine_ln_eps"])
        )
        return _fake_mps(h_last.clone()), _fake_mps(sc)

    monkeypatch.setattr(mps_dispatch, "esmc_stack_supports_combine_ln", lambda: True)
    monkeypatch.setattr(mps_dispatch, "esmc_stack_fwd", _fake_fwd)

    # Passing case: exact N+1 hidden states on quad, pair, and hf_esmc_model.
    h2_post = F.layer_norm(h2, (128,), _FakeTransformerStack().norm.weight, _FakeTransformerStack().norm.bias, 1e-5)
    mod_quad = _VerifiableStack(style="quad", stock_hiddens=(h0, h1, h2_post)).eval()
    mod_pair = _VerifiableStack(style="pair", stock_hiddens=(h0, h1, h2_post)).eval()
    mod_hf = _VerifiableHf(stock_hiddens=(h0, h1, h2_post)).eval()
    for m in (mod_quad, mod_pair, mod_hf):
        with torch.no_grad():
            m.norm.weight.fill_(1.0)
            m.norm.bias.zero_()
        esmc_plugin.patch_module(m)

    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    try:
        with torch.no_grad(), esmc_plugin.esmc_shim_combine_context(
            _fake_mps(cw_raw),
            apply_softmax=True,
            ln_weight=cln_w,
            ln_bias=cln_b,
            ln_eps=1e-5,
            post_final_ln=True,
        ):
            out_q = mod_quad(_fake_mps(h0))
            out_p = mod_pair(_fake_mps(h0))
            out_h = mod_hf(input_ids=ids, output_hidden_states=True, return_dict=True)
    finally:
        for m in (mod_quad, mod_pair, mod_hf):
            esmc_plugin.unpatch_module(m)

    assert not afm_contract.is_verify_declined("esmc", "esmc_combine", mod_quad)
    assert not afm_contract.is_verify_declined("esmc", "esmc_combine", mod_pair)
    assert not afm_contract.is_verify_declined("esmc", "hf_esmc_model_combine", mod_hf)
    exp_sc = (
        alpha[0] * F.layer_norm(h0, (128,), cln_w, cln_b, 1e-5)
        + alpha[1] * F.layer_norm(h1, (128,), cln_w, cln_b, 1e-5)
        + alpha[2] * F.layer_norm(h2_post, (128,), cln_w, cln_b, 1e-5)
    )
    assert torch.allclose(out_q[2][0], exp_sc, atol=1e-5)
    assert torch.allclose(out_p[1][0], exp_sc, atol=1e-5)
    assert torch.allclose(out_h.hidden_states[0], exp_sc, atol=1e-5)

    # Failing case: stock returns fewer hidden states than len(eff_cw) -> fails cleanly without poisoning ordinary key.
    mod_short = _VerifiableStack(style="pair", stock_hiddens=(h0, h1)).eval()
    esmc_plugin.patch_module(mod_short)
    try:
        with torch.no_grad(), esmc_plugin.esmc_shim_combine_context(
            _fake_mps(cw_raw),
            apply_softmax=True,
            ln_weight=cln_w,
            ln_bias=cln_b,
            ln_eps=1e-5,
            post_final_ln=True,
        ):
            out_short = mod_short(_fake_mps(h0))
        assert afm_contract.is_verify_declined("esmc", "esmc_combine", mod_short)
        assert not afm_contract.is_verify_declined("esmc", "esmc", mod_short)
        assert len(out_short[1]) == 2
        # Subsequent ordinary call still dispatches to MPS cleanly.
        before = afm_contract.get_dispatch_stats()["dispatches"].get("esmc:esmc:mps", 0)
        with torch.no_grad():
            mod_short(_fake_mps(h0), output_hidden_states=False)
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmc:esmc:mps", 0) == before + 1
        assert not afm_contract.is_verify_declined("esmc", "esmc", mod_short)
    finally:
        esmc_plugin.unpatch_module(mod_short)

    mod_hf_short = _VerifiableHf(stock_hiddens=(h0, h1)).eval()
    esmc_plugin.patch_module(mod_hf_short)
    try:
        with torch.no_grad(), esmc_plugin.esmc_shim_combine_context(
            _fake_mps(cw_raw),
            apply_softmax=True,
            ln_weight=cln_w,
            ln_bias=cln_b,
            ln_eps=1e-5,
            post_final_ln=True,
        ):
            out_hf_short = mod_hf_short(input_ids=ids, output_hidden_states=True, return_dict=True)
        assert afm_contract.is_verify_declined("esmc", "hf_esmc_model_combine", mod_hf_short)
        assert not afm_contract.is_verify_declined("esmc", "hf_esmc_model", mod_hf_short)
        assert len(out_hf_short.hidden_states) == 2
        before_hf = afm_contract.get_dispatch_stats()["dispatches"].get("esmc:hf_esmc_model:mps", 0)
        with torch.no_grad():
            mod_hf_short(input_ids=ids, output_hidden_states=False, return_dict=True)
        assert afm_contract.get_dispatch_stats()["dispatches"].get("esmc:hf_esmc_model:mps", 0) == before_hf + 1
        assert not afm_contract.is_verify_declined("esmc", "hf_esmc_model", mod_hf_short)
    finally:
        esmc_plugin.unpatch_module(mod_hf_short)

    afm_contract.reset_verify_cache()
